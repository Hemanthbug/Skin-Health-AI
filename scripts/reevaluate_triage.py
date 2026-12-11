"""Re-evaluate saved v2/v3 checkpoints at corrected validation-only thresholds.
Does not retrain, alter checkpoints, or promote a model into the application.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.ml.image_model import ConvNeXtSkinClassifier
from app.ml.transforms import get_transforms
from finetune_triage_noweight import Triage, metrics, predict, DEVICE, TONE
from triage_thresholds import select_threshold


def evaluate():
    ham = ROOT / 'data/external/ham10000'
    rows = list(csv.DictReader(open(ham / 'HAM10000_metadata.tab'), delimiter='\t'))
    rows = [r for r in rows if (ham/'images'/f"{r['image_id']}.jpg").exists()]
    paths = [ham/'images'/f"{r['image_id']}.jpg" for r in rows]
    labels = np.array([int(r['dx'] in {'mel','bcc','akiec'}) for r in rows])
    groups = np.array([r['lesion_id'] for r in rows])
    trv, test = next(GroupShuffleSplit(1, test_size=.2, random_state=42).split(paths, labels, groups))
    trr, var = next(GroupShuffleSplit(1, test_size=.125, random_state=42).split(trv, labels[trv], groups[trv]))
    validation, train = trv[var], trv[trr]
    assert not set(groups[validation]) & set(groups[test])
    assert not set(groups[train]) & (set(groups[validation]) | set(groups[test]))
    ddi = ROOT/'data/external/ddi'
    ddi_rows = list(csv.DictReader(open(ddi/'ddi_metadata.csv')))
    yd = np.array([int(r['malignant'].lower() == 'true') for r in ddi_rows])
    tones = np.array([TONE[r['skin_tone']] for r in ddi_rows])
    transform = get_transforms('inference')
    val_loader = DataLoader(Triage([(paths[i], int(labels[i])) for i in validation], transform), batch_size=32)
    test_loader = DataLoader(Triage([(paths[i], int(labels[i])) for i in test], transform), batch_size=32)
    ddi_loader = DataLoader(Triage([(ddi/'images'/r['DDI_file'], int(y)) for r,y in zip(ddi_rows,yd)],transform),batch_size=32)
    output = {'selection_rule':'Largest threshold achieving >=90% sensitivity on HAM validation only',
        'retrained':False, 'promoted':False,
        'limitations':[
            'Re-evaluates the saved epoch, not every historical epoch; the earlier threshold bug also affected epoch selection.',
            'DDI has been evaluated repeatedly during development and is now a benchmark, not a pristine final test.',
            'DDI malignant labels and HAM mel/bcc/akiec labels are dataset proxies, not a clinical urgency standard.',
            'HAM is dermoscopy; clinical-photo performance is reported separately. No clinical triage validation is established.',
            'Threshold selection does not calibrate probability scores.'
        ], 'models':{}}
    for name, relative in [('v2','models/candidates/triage-v2/triage_v2.pt'),('v3','models/candidates/triage-v3-noweight/triage_v3.pt')]:
        path = ROOT/relative
        state = torch.load(path,map_location='cpu')
        model = ConvNeXtSkinClassifier(num_classes=2,pretrained=False)
        model.load_state_dict(state['state_dict']);model.to(DEVICE).eval()
        pv = predict(model,val_loader)
        threshold = select_threshold(labels[validation],pv,.9)
        print(f'{name}: threshold selected from validation: {threshold:.6f}',flush=True)
        pt, pd = predict(model,test_loader), predict(model,ddi_loader)
        result={'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'checkpoint':relative,'stored_threshold':float(state['threshold']), 'corrected_threshold':threshold,
            'validation_ham':metrics(labels[validation],pv,threshold),
            'test_ham_lesion_split':metrics(labels[test],pt,threshold),
            'external_ddi_all':metrics(yd,pd,threshold),
            'external_ddi_by_tone':{t:metrics(yd[tones==t],pd[tones==t],threshold) for t in TONE.values()}}
        output['models'][name]=result
        np.savez_compressed(ROOT/f'outputs/reports/triage_{name}_reevaluation_scores.npz',validation_scores=pv, validation_labels=labels[validation], test_scores=pt,test_labels=labels[test],ddi_scores=pd,ddi_labels=yd,ddi_tones=tones)
        (ROOT/'outputs/reports/triage_threshold_audit.json').write_text(json.dumps(output,indent=2))
        print(json.dumps(result,indent=2),flush=True)
        del model
        if DEVICE.type=='mps': torch.mps.empty_cache()

if __name__=='__main__': evaluate()
