"""Rebuild the triage head: urgent (mel, bcc, akiec) vs routine (nv, bkl, df, vasc).

- Train/val/test split grouped by lesion_id (no lesion in two splits).
- Features: frozen ConvNeXt encoder (candidate checkpoint) -> logistic head, class-balanced.
- Threshold chosen on validation so urgent sensitivity >= TARGET_SENS.
- External check: DDI clinical photos, reported per skin tone. DDI is never used for training.
Writes models/candidates/triage-v1/ and outputs/reports/triage_v1_eval.json.
Run from project root: venv/bin/python scripts/train_triage.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
import joblib
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.ml.model_loader import load_image_model, get_image_model  # noqa: E402
from app.ml.transforms import get_transforms  # noqa: E402

TARGET_SENS = 0.90
URGENT_DX = {'mel', 'bcc', 'akiec'}
HAM = ROOT / 'data/external/ham10000'
DDI = ROOT / 'data/external/ddi'
CACHE = ROOT / 'outputs/cache/triage_v1_features.npz'
OUT_DIR = ROOT / 'models/candidates/triage-v1'
REPORT = ROOT / 'outputs/reports/triage_v1_eval.json'
TONE = {'12': 'I-II (light)', '34': 'III-IV (medium)', '56': 'V-VI (dark)'}


def embed(paths, model, tf, device):
    feats = []
    batch = []
    def flush():
        if batch:
            with torch.no_grad():
                _, emb = model(torch.stack(batch).to(device))
            feats.append(emb.cpu().numpy())
            batch.clear()
    for p in paths:
        batch.append(tf(Image.open(p).convert('RGB')))
        if len(batch) == 32:
            flush()
    flush()
    return np.concatenate(feats)


def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {'n': int(len(y)), 'urgent': int(y.sum()),
            'sensitivity': round(tp / max(1, tp + fn), 3),
            'specificity': round(tn / max(1, tn + fp), 3) if tn + fp else None,
            'accuracy': round((tp + tn) / max(1, len(y)), 3)}


def main():
    load_image_model(str(ROOT / 'models/candidates/head-refit/convnext_skin_best.pth'),
                     str(ROOT / 'models/candidates/head-refit/class_mapping.json'))
    model = get_image_model(); model.eval()
    device = next(model.parameters()).device
    tf = get_transforms('inference')

    meta = list(csv.DictReader(open(HAM / 'HAM10000_metadata.tab'), delimiter='\t'))
    meta = [m for m in meta if (HAM / 'images' / f"{m['image_id']}.jpg").exists()]
    ham_paths = [HAM / 'images' / f"{m['image_id']}.jpg" for m in meta]
    y_ham = np.array([1 if m['dx'] in URGENT_DX else 0 for m in meta])
    groups = np.array([m['lesion_id'] for m in meta])
    dx = np.array([m['dx'] for m in meta])

    ddi = [r for r in csv.DictReader(open(DDI / 'ddi_metadata.csv'))]
    ddi_paths = [DDI / 'images' / r['DDI_file'] for r in ddi]
    y_ddi = np.array([1 if r['malignant'] == 'true' else 0 for r in ddi])
    tone = np.array([TONE[r['skin_tone']] for r in ddi])

    if CACHE.exists():
        c = np.load(CACHE)
        X_ham, X_ddi = c['ham'], c['ddi']
    else:
        print('extracting HAM features', len(ham_paths))
        X_ham = embed(ham_paths, model, tf, device)
        X_ddi = embed(ddi_paths, model, tf, device)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, ham=X_ham, ddi=X_ddi)

    # lesion-grouped splits: 70% train / 10% val / 20% test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    trv, te = next(gss.split(X_ham, y_ham, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=42)
    tr_rel, va_rel = next(gss2.split(X_ham[trv], y_ham[trv], groups[trv]))
    tr, va = trv[tr_rel], trv[va_rel]
    assert not set(groups[tr]) & set(groups[te]) and not set(groups[va]) & set(groups[te])

    clf = LogisticRegression(C=0.1, class_weight='balanced', max_iter=3000)
    clf.fit(X_ham[tr], y_ham[tr])
    p_va = clf.predict_proba(X_ham[va])[:, 1]
    # smallest threshold reaching the target sensitivity on validation (maximises specificity)
    cands = np.unique(p_va[y_ham[va] == 1])
    thr = None
    for t in np.sort(cands):
        if (p_va[y_ham[va] == 1] >= t).mean() >= TARGET_SENS:
            thr = float(t)
        else:
            break
    thr = thr if thr is not None else 0.5

    p_te = clf.predict_proba(X_ham[te])[:, 1]
    p_ddi = clf.predict_proba(X_ddi)[:, 1]
    res = {'threshold': round(thr, 4), 'target_sensitivity': TARGET_SENS,
           'validation_ham': metrics(y_ham[va], (p_va >= thr).astype(int)),
           'test_ham_lesion_split': metrics(y_ham[te], (p_te >= thr).astype(int)),
           'test_ham_by_dx_recall': {d: round(float((p_te[dx[te] == d] >= thr).mean()), 3)
                                     for d in ['mel', 'bcc', 'akiec', 'nv', 'bkl', 'df', 'vasc']},
           'external_ddi_all': metrics(y_ddi, (p_ddi >= thr).astype(int)),
           'external_ddi_by_tone': {t: metrics(y_ddi[tone == t], (p_ddi[tone == t] >= thr).astype(int))
                                    for t in TONE.values()}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({'clf': clf, 'threshold': thr}, OUT_DIR / 'triage_head.joblib')
    (OUT_DIR / 'README.md').write_text(
        '# triage-v1 (candidate, not active)\n\n'
        'Logistic head on frozen ConvNeXt features. Urgent = mel, bcc, akiec (HAM10000). '
        f'Threshold {thr:.4f} set on lesion-grouped validation for sensitivity >= {TARGET_SENS}. '
        'Not connected to the app.\n')
    REPORT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
