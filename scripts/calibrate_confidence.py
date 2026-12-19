"""Choose the score at which the app calls a result "likely", and write confidence.json.

The threshold is the lowest top-1 score at which **validation** accuracy (among the
photos the model answers) reaches --target, while still answering at least
--min-coverage of photos. The test split is then scored once, only for reporting.
    venv/bin/python scripts/calibrate_confidence.py --checkpoint models/candidates/<run>/best.pt

With --fitz, the Fitzpatrick17k validation split joins the Dermnet validation split for
choosing the threshold, and test results are reported for each source and combined.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
FITZ = ROOT / 'data/external/fitzpatrick17k'
sys.path.insert(0, str(ROOT / 'backend'))
from app.ml import model_loader as ml  # noqa: E402
from app.ml.transforms import load_oriented_rgb  # noqa: E402


def scores(rows):
    model, mapping, device, tf = ml.get_image_model(), ml.get_class_mapping(), ml.get_device(), ml.get_inference_transform()
    index = {v: k for k, v in mapping.items()}
    out = []
    with torch.inference_mode():
        for r in rows:
            image = load_oriented_rgb(FITZ / 'images' / r['file'] if 'tone' in r
                                      else ROOT / 'data/raw_images' / r['split'] / r['file'])
            if hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest() != r['pixel_sha256']:
                raise ValueError(f"Image changed: {r['file']}")
            p = torch.softmax(model(tf(image).unsqueeze(0).to(device))[0], 1)[0].cpu()
            out.append((float(p.max()), int(p.argmax()) == index.get(r['label'], -1)))
    return out


def at(results, t):
    answered = [ok for s, ok in results if s >= t]
    return {'coverage': round(len(answered) / len(results), 4),
            'accuracy': round(sum(answered) / len(answered), 4) if answered else None,
            'answered': len(answered), 'images': len(results)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--class-mapping', type=Path, default=ROOT / 'models/candidates/head-refit/class_mapping.json',
                    help='only used by legacy checkpoints without an embedded class list')
    ap.add_argument('--split', type=Path, default=ROOT / 'models/candidates/fresh-backbones-v1/split.json')
    ap.add_argument('--target', type=float, default=0.90)
    ap.add_argument('--min-coverage', type=float, default=0.10)
    ap.add_argument('--fitz', action='store_true', help='also use the Fitzpatrick17k validation/test splits')
    a = ap.parse_args()
    if not ml.load_image_model(str(a.checkpoint), str(a.class_mapping)):
        sys.exit('could not load checkpoint')
    split = json.loads(a.split.read_text())
    fitz = json.loads((FITZ / 'split.json').read_text()) if a.fitz else {'validation': [], 'test': []}
    val = scores(split['validation'] + fitz['validation'])
    threshold = None
    for t in sorted({s for s, _ in val}):
        r = at(val, t)
        if r['coverage'] < a.min_coverage:
            break
        if r['accuracy'] >= a.target:
            threshold = round(t, 4); break
    if threshold is None:
        sys.exit(f'no threshold reaches {a.target:.0%} validation accuracy with >= {a.min_coverage:.0%} coverage')
    # Test is scored once, reported, never used to choose.
    d_test, f_test = scores(split['test']), scores(fitz['test'])
    test = at(d_test + f_test, threshold)
    policy = {'checkpoint_sha16': ml.get_model_info()['version'], 'threshold': threshold,
              'target_accuracy': a.target, 'chosen_on': 'validation', 'split': str(a.split.relative_to(ROOT)),
              'fitzpatrick17k': a.fitz, 'validation': at(val, threshold), 'test': test}
    if a.fitz:
        policy['test_by_source'] = {'dermnet': at(d_test, threshold), 'fitzpatrick17k': at(f_test, threshold)}
    (a.checkpoint.parent / 'confidence.json').write_text(json.dumps(policy, indent=2))
    print(json.dumps(policy, indent=2))


if __name__ == '__main__':
    main()
