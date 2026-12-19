"""Compare pretrained backbones with a linear probe before choosing one to fine-tune.

Each backbone's pretrained features stay frozen; a logistic-regression head is trained on
top. The regularization strength C is chosen on validation only. Every backbone sees the
same images, the same full-image padding to 224 px, and its own pretraining normalization.

Scores reported per backbone:
  - in-source:    train on Dermnet + Fitzpatrick17k train -> Dermnet test, Fitzpatrick17k test
                  (overall and by skin type)
  - cross-source: train on Dermnet only  -> Fitzpatrick17k test
                  train on Fitzpatrick17k only -> Dermnet test (classes both datasets have)
Cross-source is the closest thing we have to "photos from somewhere new".

    venv/bin/python -I scripts/compare_backbones.py
"""
import argparse, json, sys, time, warnings
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
FITZ = ROOT / 'data/external/fitzpatrick17k'
DERM = ROOT / 'models/candidates/fresh-backbones-v1/split.json'
CACHE = ROOT / 'outputs/cache/probe_images_224.npy'
MELANOMA = 'Melanoma Skin Cancer Nevi and Moles'

BACKBONES = {
    'convnext_tiny.in12k_ft_in1k': {},            # current model family (baseline)
    'convnextv2_tiny.fcmae_ft_in22k_in1k': {},
    'convnextv2_base.fcmae_ft_in22k_in1k': {},
    'vit_small_patch14_dinov2.lvd142m': {'img_size': 224},
    'vit_base_patch14_dinov2.lvd142m': {'img_size': 224},
    'eva02_base_patch14_224.mim_in22k': {},
}


def path(r):
    return FITZ / 'images' / r['file'] if 'tone' in r else ROOT / 'data/raw_images' / r['split'] / r['file']


def load_rows():
    d, f = json.loads(DERM.read_text()), json.loads((FITZ / 'split.json').read_text())
    parts = {'d_train': d['train'], 'd_val': d['validation'], 'd_test': d['test'],
             'f_train': f['train'], 'f_val': f['validation'], 'f_test': f['test']}
    rows, index = [], {}
    for k, v in parts.items():
        index[k] = np.arange(len(rows), len(rows) + len(v)); rows += v
    return rows, index


def image_cache(rows):
    """All images padded to 224 px once, stored as uint8 on disk and memory-mapped."""
    if CACHE.exists():
        arr = np.load(CACHE, mmap_mode='r')
        if len(arr) == len(rows):
            return arr
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(CACHE, mode='w+', dtype=np.uint8, shape=(len(rows), 224, 224, 3))
    for i, r in enumerate(rows):
        with Image.open(path(r)) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            arr[i] = np.asarray(ImageOps.pad(im, (224, 224), method=Image.Resampling.BICUBIC, color=(124, 116, 104)))
        if i % 2000 == 0: print(f'  cached {i}/{len(rows)}', flush=True)
    arr.flush(); return np.load(CACHE, mmap_mode='r')


def features(name, kw, images, device):
    model = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(device).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg['mean'], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std'], device=device).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for s in range(0, len(images), 64):
            x = torch.from_numpy(np.ascontiguousarray(images[s:s + 64])).to(device).permute(0, 3, 1, 2).float() / 255
            f = model((x - mean) / std)
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    del model
    if device.type == 'mps': torch.mps.empty_cache()
    return np.concatenate(out), cfg


def probe(X, y, Xv, yv):
    """Pick C on validation macro F1; return the fitted head."""
    best = None
    for c in (1.0, 4.0, 16.0):
        m = LogisticRegression(C=c, class_weight='balanced', max_iter=3000)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); m.fit(X, y)
        s = f1_score(yv, m.predict(Xv), average='macro', zero_division=0)
        if best is None or s > best[0]: best = (s, c, m)
    return best


def score(truth, pred):
    return {'accuracy': round(accuracy_score(truth, pred), 4),
            'macro_f1': round(f1_score(truth, pred, average='macro', zero_division=0), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--only', nargs='*', help='subset of backbone names')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/reports/backbone_probe.json')
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    rows, ix = load_rows()
    labels = np.array([r['label'] for r in rows]); tones = np.array([r.get('tone', '') for r in rows])
    t0 = time.time(); images = image_cache(rows); print(f'images ready in {time.time()-t0:.0f}s ({len(rows)})', flush=True)
    results = json.loads(a.output.read_text()) if a.output.exists() else {}
    fitz_classes = set(labels[ix['f_train']])

    for name, kw in BACKBONES.items():
        if a.only and name not in a.only: continue
        t0 = time.time(); F, cfg = features(name, kw, images, device)
        r = {'feature_seconds': round(time.time() - t0), 'width': F.shape[1], 'normalization': [cfg['mean'], cfg['std']]}
        cat = lambda *ks: np.concatenate([ix[k] for k in ks])

        # In-source: both datasets
        tr, va = cat('d_train', 'f_train'), cat('d_val', 'f_val')
        s, c, m = probe(F[tr], labels[tr], F[va], labels[va]); r['C'] = c; r['val_macro_f1'] = round(s, 4)
        pd_, pf = m.predict(F[ix['d_test']]), m.predict(F[ix['f_test']])
        r['dermnet_test'] = score(labels[ix['d_test']], pd_)
        r['fitz_test'] = score(labels[ix['f_test']], pf)
        ft = labels[ix['f_test']]; tt = tones[ix['f_test']]
        for tone in ('I-II', 'III-IV', 'V-VI'):
            k = tt == tone; mel = k & (ft == MELANOMA)
            r[f'fitz_{tone}'] = {**score(ft[k], pf[k]), 'melanoma_found': f'{int((pf[mel] == MELANOMA).sum())}/{int(mel.sum())}'}

        # Cross-source: Dermnet only -> Fitzpatrick17k test
        _, _, m = probe(F[ix['d_train']], labels[ix['d_train']], F[ix['d_val']], labels[ix['d_val']])
        r['cross_dermnet_to_fitz'] = score(ft, m.predict(F[ix['f_test']]))
        # Cross-source: Fitzpatrick17k only -> Dermnet test, classes Fitzpatrick17k has
        _, _, m = probe(F[ix['f_train']], labels[ix['f_train']], F[ix['f_val']], labels[ix['f_val']])
        keep = np.array([l in fitz_classes for l in labels[ix['d_test']]])
        r['cross_fitz_to_dermnet'] = score(labels[ix['d_test']][keep], m.predict(F[ix['d_test']][keep]))
        r['cross_fitz_to_dermnet']['images'] = int(keep.sum())

        results[name] = r; print(name, json.dumps(r), flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(results, indent=2))

    print('\nbackbone | dermnet acc | fitz acc | V-VI acc | cross D->F | cross F->D')
    for n, r in results.items():
        print(f"{n} | {r['dermnet_test']['accuracy']:.3f} | {r['fitz_test']['accuracy']:.3f} | "
              f"{r['fitz_V-VI']['accuracy']:.3f} | {r['cross_dermnet_to_fitz']['accuracy']:.3f} | "
              f"{r['cross_fitz_to_dermnet']['accuracy']:.3f}")


if __name__ == '__main__':
    sys.exit(main())
