"""First fairness check: current classifier on DDI, grouped by skin tone.

Urgent (triage) score = P(Actinic Keratosis/BCC/malignant) + P(Melanoma/Nevi class).
DDI label: malignant=true -> urgent. Run from project root:
    venv/bin/python scripts/ddi_fairness.py
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.ml.model_loader import load_image_model, get_image_model, get_class_mapping  # noqa: E402
from app.ml.transforms import get_transforms  # noqa: E402

URGENT_NAMES = {'Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions',
                'Melanoma Skin Cancer Nevi and Moles'}
TONE = {'12': 'I-II (light)', '34': 'III-IV (medium)', '56': 'V-VI (dark)'}


def main():
    load_image_model(str(ROOT / 'models/candidates/head-refit/convnext_skin_best.pth'),
                     str(ROOT / 'models/candidates/head-refit/class_mapping.json'))
    model, cmap = get_image_model(), get_class_mapping()
    urgent_idx = [i for i, n in cmap.items() if n in URGENT_NAMES]
    tf = get_transforms('inference')
    device = next(model.parameters()).device
    model.eval()
    rows = list(csv.DictReader(open(ROOT / 'data/external/ddi/ddi_metadata.csv')))
    stats = defaultdict(lambda: defaultdict(int))
    # malignant diseases the 19-class model has no class for
    out_of_scope = {'kaposi-sarcoma', 'leukemia-cutis', 'metastatic-carcinoma', 'mycosis-fungoides',
                    'subcutaneous-t-cell-lymphoma', 'blastic-plasmacytoid-dendritic-cell-neoplasm',
                    'sebaceous-carcinoma'}
    for r in rows:
        img = Image.open(ROOT / 'data/external/ddi/images' / r['DDI_file']).convert('RGB')
        with torch.no_grad():
            logits, _ = model(tf(img).unsqueeze(0).to(device))
            p = torch.softmax(logits, dim=1)[0].cpu()
        score = float(sum(p[i] for i in urgent_idx))
        pred_urgent = score >= 0.5
        true_urgent = r['malignant'] == 'true'
        for key in ('all', TONE[r['skin_tone']]):
            s = stats[key]
            s['n'] += 1
            s['malignant'] += true_urgent
            s['tp'] += pred_urgent and true_urgent
            s['fn'] += (not pred_urgent) and true_urgent
            s['fp'] += pred_urgent and (not true_urgent)
            s['tn'] += (not pred_urgent) and (not true_urgent)
        if true_urgent and r['disease'] not in out_of_scope:
            for key in ('in_scope', TONE[r['skin_tone']] + ' in_scope'):
                s = stats[key]
                s['n'] += 1; s['malignant'] += 1
                s['tp'] += pred_urgent; s['fn'] += (not pred_urgent)
    summary = {}
    for k, s in stats.items():
        summary[k] = {
            'images': s['n'],
            'malignant': s['malignant'],
            'sensitivity': round(s['tp'] / max(1, s['tp'] + s['fn']), 3),
            'specificity': round(s['tn'] / max(1, s['tn'] + s['fp']), 3) if s['tn'] + s['fp'] else None,
            'accuracy': round((s['tp'] + s['tn']) / max(1, s['n']), 3) if 'tn' in s else None,
        }
    out = ROOT / 'outputs/reports/ddi_fairness.json'
    out.write_text(json.dumps({'model': 'models/candidates/head-refit', 'urgent_classes': sorted(cmap[i] for i in urgent_idx),
                               'threshold': 0.5, 'results': summary,
                               'note': 'Sensitivity on in_scope excludes malignant diseases outside the 19 classes.'}, indent=1))
    for k in sorted(summary):
        print(k, summary[k])


if __name__ == '__main__':
    main()
