"""Refit a candidate classification head; preserve the active checkpoint.

Use only train/validation data for fitting and candidate selection. Exclude exact
pixel duplicates found in test; patient identities are unavailable, so this is
an internal experiment, not evidence of clinical generalization.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from app.ml.image_model import load_checkpoint, load_class_mapping, save_checkpoint
from app.ml.transforms import get_transforms, load_oriented_rgb


def pixel_hash(path):
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert('RGB')
        return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def main():
    torch.set_num_threads(4)
    output = ROOT/'models/candidates/head-refit'
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = load_checkpoint(ROOT/'models/convnext_skin_best.pth', device)
    mapping = load_class_mapping(ROOT/'models/class_mapping.json')
    names = {v:k for k,v in mapping.items()}
    dataset = ImageFolder(ROOT/'data/raw_images/train', transform=get_transforms('val'), loader=load_oriented_rgb)
    test = ImageFolder(ROOT/'data/raw_images/test')
    test_hashes = {pixel_hash(p) for p,_ in test.samples}
    groups = {}
    for i,(p,label) in enumerate(dataset.samples):
        groups.setdefault(pixel_hash(p), []).append((i,p,label))
    retained, conflicts = [], []
    duplicate_count, overlap_count = 0, 0
    for digest, samples in groups.items():
        if digest in test_hashes:
            overlap_count += len(samples)
            continue
        if len({label for _,_,label in samples}) > 1:
            conflicts.append([{'path':p,'class':dataset.classes[label]} for _,p,label in samples])
            continue
        retained.append(samples[0][0])
        duplicate_count += len(samples)-1
    retained.sort()
    (output/'conflicting_labels.json').write_text(json.dumps(conflicts,indent=2))
    labels = np.array([names[dataset.classes[dataset.samples[i][1]]] for i in retained])
    train_idx, val_idx = train_test_split(np.arange(len(retained)), stratify=labels, test_size=.2, random_state=42)
    print(f'Unique train pool={len(retained)}, removed duplicates={duplicate_count}, test overlaps={overlap_count}', flush=True)
    features = []
    model.eval()
    for images,_ in DataLoader(Subset(dataset, retained),batch_size=16,shuffle=False):
        with torch.inference_mode():
            _, embedding = model(images.to(device))
            features.append(model.classifier[0](embedding).cpu().numpy())
        print(f'Encoded {sum(len(x) for x in features)}/{len(retained)}',flush=True)
    X = np.concatenate(features)
    head = model.classifier[-1]
    baseline = (X[val_idx] @ head.weight.detach().cpu().numpy().T + head.bias.detach().cpu().numpy()).argmax(1)
    baseline_f1 = f1_score(labels[val_idx], baseline, average='macro', zero_division=0)
    candidates=[]
    best=None
    for c in (.01, .1, 1.):
        fit=LogisticRegression(C=c,class_weight='balanced',max_iter=500,random_state=42)
        fit.fit(X[train_idx],labels[train_idx])
        score=f1_score(labels[val_idx],fit.predict(X[val_idx]),average='macro',zero_division=0)
        candidates.append({'C':c,'validation_macro_f1':score})
        print(candidates[-1],flush=True)
        if best is None or score>best[0]: best=(score,fit)
    score,fit=best
    if list(fit.classes_) != list(range(model.num_classes)):
        raise ValueError('Training split does not contain every checkpoint class')
    with torch.no_grad():
        head.weight.copy_(torch.tensor(fit.coef_,dtype=head.weight.dtype,device=device))
        head.bias.copy_(torch.tensor(fit.intercept_,dtype=head.bias.dtype,device=device))
    metadata={
        'method':'Frozen existing backbone; balanced multinomial logistic head',
        'baseline_validation_macro_f1':baseline_f1,'candidate_validation_macro_f1':score,
        'validation_candidates':candidates, 'seed':42,
        'class_mapping':mapping, 'num_classes':model.num_classes,
        'conflicting_label_groups_excluded':len(conflicts),
        'duplicates_removed':duplicate_count,'test_overlaps_removed':overlap_count,
        'train_samples':len(train_idx),'validation_samples':len(val_idx),
        'calibrated':False,
        'limitations':'Existing backbone training split provenance is unknown. Validation is internal, not independent. No patient-level groups. Missing Bullous Disease training class.'
    }
    model.to('cpu')
    save_checkpoint(model,output/'convnext_skin_best.pth',metadata)
    (output/'class_mapping.json').write_text(json.dumps(mapping,indent=2))
    (output/'training_report.json').write_text(json.dumps(metadata,indent=2))
    (output/'split_manifest.json').write_text(json.dumps({
        'train':[str(Path(dataset.samples[retained[i]][0]).relative_to(ROOT)) for i in train_idx],
        'validation':[str(Path(dataset.samples[retained[i]][0]).relative_to(ROOT)) for i in val_idx],
    },indent=2))
    print(json.dumps(metadata,indent=2))

if __name__=='__main__': main()
