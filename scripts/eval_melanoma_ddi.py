"""Melanoma check on DDI clinical photos (never used for training or model selection).

Reports how often each group lands in the 'Melanoma Skin Cancer Nevi and Moles' class:
melanoma (should be high), moles (also in that class), and everything else (should be low).
    venv/bin/python scripts/eval_melanoma_ddi.py --checkpoint models/candidates/<run>/best.pt
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.ml.research_classifier import load_candidate, research_transform  # noqa: E402
from app.ml.transforms import load_oriented_rgb  # noqa: E402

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
    model, classes = load_candidate(a.checkpoint); model = model.to(device)
    mel = classes.index(MEL_CLASS)
    rows = list(csv.DictReader(open(ROOT / 'data/external/ddi/ddi_metadata.csv')))
    hits, probs = [], []
    with torch.inference_mode():
        for x in DataLoader(DDI(rows), batch_size=32):
            p = torch.softmax(model(x.to(device)), 1).cpu()
            hits += (p.argmax(1) == mel).tolist(); probs += p[:, mel].tolist()
    groups = defaultdict(list)
    for r, h, pr in zip(rows, hits, probs):
        g = 'melanoma' if r['disease'] in MELANOMA else 'moles' if r['disease'] in MOLES else 'other'
        groups[g].append((h, pr))
        if g == 'melanoma':
            groups[f"melanoma, skin {TONE[r['skin_tone']]}"].append((h, pr))
    out = {g: {'images': len(v), 'predicted_melanoma_class': sum(h for h, _ in v),
               'rate': round(sum(h for h, _ in v) / len(v), 3),
               'mean_melanoma_class_score': round(sum(p for _, p in v) / len(v), 3)}
           for g, v in sorted(groups.items())}
    report = {'checkpoint': str(a.checkpoint), 'results': out}
    (a.checkpoint.parent / 'ddi_melanoma.json').write_text(json.dumps(report, indent=2))
    for g, v in out.items():
        print(f"{g:22s} {v['predicted_melanoma_class']:3d}/{v['images']:3d} ({v['rate']:.0%})  mean score {v['mean_melanoma_class_score']:.2f}")


if __name__ == '__main__':
    main()
