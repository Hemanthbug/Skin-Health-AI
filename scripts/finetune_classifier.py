"""End-to-end fine-tune of a fresh ImageNet backbone on the audited manifest split.

Reuses the exact train/validation/test split written by benchmark_classifiers.py so
results compare directly with the linear-probe benchmark and the deployed model.
The epoch is selected on validation macro F1 only; the test split is scored once,
after selection. Nothing here changes the deployed model.

    venv/bin/python scripts/finetune_classifier.py
"""
import argparse, hashlib, json, math, random, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts'))
from app.ml.research_classifier import ResearchClassifier, FullImage, load_candidate  # noqa: E402
from app.ml.transforms import load_oriented_rgb  # noqa: E402
from benchmark_classifiers import Images, metrics  # noqa: E402  (exact evaluation preprocessing)

NORM = T.Normalize((.485, .456, .406), (.229, .224, .225))
SCALE = 16.0


def load_cached(rows):
    """Load each image once, verify its pixel hash, keep a padded 256px copy in memory."""
    pad = FullImage(256); out = []
    for r in rows:
        image = load_oriented_rgb(ROOT / 'data/raw_images' / r['split'] / r['file'])
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if digest != r['pixel_sha256']:
            raise ValueError(f"Image changed since the manifest was built: {r['file']}")
        out.append(pad(image))
    return out


class Cached(Dataset):
    def __init__(self, images, labels, tf): self.images, self.labels, self.tf = images, labels, tf
    def __len__(self): return len(self.images)
    def __getitem__(self, i): return self.tf(self.images[i]), self.labels[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', type=Path, default=ROOT / 'models/candidates/fresh-backbones-v1/split.json')
    ap.add_argument('--backbone', default='convnext_tiny.in12k_ft_in1k')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42, help='training randomness only; the data split is fixed')
    ap.add_argument('--ham-mel', action='store_true',
                    help='add all HAM10000 melanoma images to TRAINING only (melanoma/moles class)')
    ap.add_argument('--ham-nv', type=int, default=0,
                    help='also add this many HAM10000 nevus images (one per lesion) to training only')
    ap.add_argument('--output', type=Path, default=ROOT / 'models/candidates/finetune-convnext-v1')
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

    split = json.loads(a.split.read_text())
    train, val, test = split['train'], split['validation'], split['test']
    classes = sorted({r['label'] for r in train}); idx = {c: i for i, c in enumerate(classes)}
    y_tr = [idx[r['label']] for r in train]; y_va = [idx[r['label']] for r in val]
    print(f'train {len(train)} val {len(val)} test {len(test)} classes {len(classes)} device {device}', flush=True)

    t0 = time.time(); tr_img = load_cached(train); va_img = load_cached(val)
    print(f'cached images in {time.time()-t0:.0f}s', flush=True)

    # Optional extra training data. Validation and test stay Dermnet-only, so the
    # epoch choice and test score are comparable with runs that don't use HAM10000.
    ham_added = {'mel': 0, 'nv': 0}
    if a.ham_mel or a.ham_nv:
        import csv
        ham = ROOT / 'data/external/ham10000'
        meta = list(csv.DictReader(open(ham / 'HAM10000_metadata.tab'), delimiter='\t'))
        target = idx['Melanoma Skin Cancer Nevi and Moles']
        picks = [m for m in meta if a.ham_mel and m['dx'] == 'mel']
        if a.ham_nv:
            rng = random.Random(a.seed); first = {}
            for m in meta:
                if m['dx'] == 'nv': first.setdefault(m['lesion_id'], m)
            picks += rng.sample(sorted(first.values(), key=lambda m: m['image_id']), a.ham_nv)
        pad = FullImage(256)
        for m in picks:
            tr_img.append(pad(load_oriented_rgb(ham / 'images' / f"{m['image_id']}.jpg")))
            y_tr.append(target); ham_added[m['dx']] += 1
        print(f'added HAM10000 to training: {ham_added}', flush=True)

    aug = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
                     T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
                     T.ColorJitter(0.15, 0.15, 0.1, 0.02), T.ToTensor(), NORM])
    ev = T.Compose([T.Resize(224), T.ToTensor(), NORM])
    tr_loader = DataLoader(Cached(tr_img, y_tr, aug), batch_size=32, shuffle=True, drop_last=True)
    va_loader = DataLoader(Cached(va_img, y_va, ev), batch_size=64)

    # Square-root inverse-frequency weights: softens imbalance without letting
    # three-image classes dominate the loss.
    counts = Counter(y_tr)
    w = torch.tensor([1 / math.sqrt(counts[i]) for i in range(len(classes))], dtype=torch.float32)
    w = w / w.mean()
    loss_fn = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=0.1)

    model = ResearchClassifier(a.backbone, len(classes), pretrained=True, scale=SCALE).to(device)
    opt = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': 1e-4},
                             {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=0.05)
    total = a.epochs * len(tr_loader); warm = len(tr_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    history, best = [], None
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); run = 0.0
        for x, y in tr_loader:
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run += loss.item()
        model.eval(); pred = []
        with torch.inference_mode():
            for x, _ in va_loader:
                pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
        f1 = f1_score(y_va, pred, labels=list(range(len(classes))), average='macro', zero_division=0)
        acc = float(np.mean(np.array(pred) == np.array(y_va)))
        rec = {'epoch': ep, 'train_loss': run / len(tr_loader), 'val_macro_f1': f1, 'val_accuracy': acc, 'seconds': time.time() - t0}
        history.append(rec); print(rec, flush=True)
        if best is None or f1 > best['val_macro_f1']:
            best = rec
            torch.save({'format': 'research-classifier-v2', 'backbone': a.backbone, 'classes': classes, 'scale': SCALE,
                        'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'preprocessing': 'EXIF RGB; full-image padded 224; ImageNet normalization; L2 features x scale',
                        'calibrated': False, 'selected_on': 'validation macro F1', 'epoch': ep}, a.output / 'best.pt')

    # Test is scored once, with the exact research_transform used by the benchmark.
    model, classes = load_candidate(a.output / 'best.pt'); model = model.to(device)
    pred = []
    with torch.inference_mode():
        for images in DataLoader(Images(test), batch_size=32):
            pred.extend(classes[i] for i in model(images.to(device)).argmax(1).cpu().tolist())
    report = {'backbone': a.backbone, 'seed': a.seed, 'ham_added': ham_added, 'selected': best, 'history': history,
              'train_count': len(train), 'validation_count': len(val), 'test_count': len(test),
              'test': metrics([r['label'] for r in test], pred), 'promoted': False,
              'unsupported_test_classes': sorted({r['label'] for r in test} - set(classes)),
              'limitations': ['Unreviewed folder labels', 'No patient-group metadata',
                              'Development benchmark, not a pristine test', 'Scores uncalibrated',
                              'Single seed; small classes make per-class results noisy']}
    (a.output / 'report.json').write_text(json.dumps(report, indent=2))
    print('Selected epoch', best['epoch'], 'val macro F1', round(best['val_macro_f1'], 4), flush=True)
    print('Test accuracy:', report['test']['accuracy'], 'macro F1:', report['test']['macro_f1'], flush=True)


if __name__ == '__main__':
    main()
