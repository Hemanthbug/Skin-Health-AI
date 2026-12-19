"""Melanoma check on DDI clinical photos (never used for training or model selection).

Reports how often each group lands in the 'Melanoma Skin Cancer Nevi and Moles' class:
melanoma (should be high), moles (also in that class), and everything else (should be low).
    venv/bin/python scripts/eval_melanoma_ddi.py --checkpoint models/candidates/<run>/best.pt
    (an ensemble manifest, models/candidates/<ensemble>/ensemble.json, also works)
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.ml.research_classifier import load_candidate, research_transform, is_ensemble_manifest, load_ensemble  # noqa: E402
from app.ml.transforms import load_oriented_rgb  # noqa: E402
from app.recommendation.safety import melanoma_safety_alert  # noqa: E402

MEL_CLASS = 'Melanoma Skin Cancer Nevi and Moles'
MELANOMA = {'melanoma', 'melanoma-acral-lentiginous', 'melanoma-in-situ', 'nodular-melanoma-(nm)'}
MOLES = {'melanocytic-nevi', 'dysplastic-nevus', 'blue-nevus'}
TONE = {'12': 'I-II', '34': 'III-IV', '56': 'V-VI'}


class DDI(Dataset):
    def __init__(self, rows): self.rows, self.tf = rows, research_transform()
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        return self.tf(load_oriented_rgb(ROOT / 'data/external/ddi/images' / self.rows[i]['DDI_file']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    a = ap.parse_args()
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if is_ensemble_manifest(a.checkpoint):
        models, classes, _ = load_ensemble(a.checkpoint)
    else:
        model, classes = load_candidate(a.checkpoint); models = [model]
    models = [m.to(device) for m in models]
    mel = classes.index(MEL_CLASS)
    rows = list(csv.DictReader(open(ROOT / 'data/external/ddi/ddi_metadata.csv')))
    hits, probs, alerts = [], [], []
    with torch.inference_mode():
        for x in DataLoader(DDI(rows), batch_size=32):
            p = torch.stack([torch.softmax(m(x.to(device)), 1) for m in models]).mean(0).cpu()
            hits += (p.argmax(1) == mel).tolist(); probs += p[:, mel].tolist()
            alerts += [melanoma_safety_alert([{'class_name': c, 'confidence': float(v)} for c, v in zip(classes, row)])['triggered']
                       for row in p]
    groups = defaultdict(list)
    for r, h, pr, al in zip(rows, hits, probs, alerts):
        g = 'melanoma' if r['disease'] in MELANOMA else 'moles' if r['disease'] in MOLES else 'other'
        groups[g].append((h, pr, al))
        if g == 'melanoma':
            groups[f"melanoma, skin {TONE[r['skin_tone']]}"].append((h, pr, al))
    out = {g: {'images': len(v), 'predicted_melanoma_class': sum(h for h, _, _ in v),
               'rate': round(sum(h for h, _, _ in v) / len(v), 3),
               'safety_alert': sum(a for _, _, a in v),
               'mean_melanoma_class_score': round(sum(p for _, p, _ in v) / len(v), 3)}
           for g, v in sorted(groups.items())}
    report = {'checkpoint': str(a.checkpoint), 'results': out}
    (a.checkpoint.parent / 'ddi_melanoma.json').write_text(json.dumps(report, indent=2))
    for g, v in out.items():
        print(f"{g:22s} top answer {v['predicted_melanoma_class']:3d}/{v['images']:3d} ({v['rate']:.0%})  "
              f"safety alert {v['safety_alert']:3d}/{v['images']:3d}  mean score {v['mean_melanoma_class_score']:.2f}")


if __name__ == '__main__':
    main()
