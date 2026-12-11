"""Fine-tune ConvNeXt for triage (urgent vs routine) on HAM10000 + clean Dermnet train.

Labels: urgent = mel, bcc, akiec (HAM10000); Dermnet 'Actinic Keratosis ... Malignant' class.
Dermnet 'Melanoma / Nevi and Moles' is excluded (mixes benign and malignant).
Held out: HAM10000 lesion-grouped test, DDI (never used for training or threshold).
Threshold chosen on HAM validation for sensitivity >= 0.90.
Variant: NO class-balanced sampling (experiment v3).
"""
import csv, json, sys, time, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.ml.image_model import ConvNeXtSkinClassifier, EMBEDDING_DIM  # noqa: E402
from app.ml.transforms import get_transforms  # noqa: E402

SEED = 42
EPOCHS = 4
BATCH = 32
TARGET_SENS = 0.90
URGENT_DX = {'mel', 'bcc', 'akiec'}
DERM_URGENT = 'Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions'
DERM_EXCLUDE = 'Melanoma Skin Cancer Nevi and Moles'
HAM = ROOT / 'data/external/ham10000'
DDI = ROOT / 'data/external/ddi'
OUT_DIR = ROOT / 'models/candidates/triage-v3-noweight'
REPORT = ROOT / 'outputs/reports/triage_v3_eval.json'
TONE = {'12': 'I-II (light)', '34': 'III-IV (medium)', '56': 'V-VI (dark)'}

torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


class Triage(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, y = self.items[i]
        return self.tf(Image.open(path).convert('RGB')), y


def load_model():
    m = ConvNeXtSkinClassifier(num_classes=19, pretrained=False)
    ck = torch.load(ROOT / 'models/candidates/head-refit/convnext_skin_best.pth', map_location='cpu')
    state = ck.get('model_state_dict', ck.get('state_dict', ck)) if isinstance(ck, dict) else ck
    m.load_state_dict(state, strict=True)
    # new triage head (2 outputs)
    m.classifier = nn.Sequential(nn.LayerNorm(EMBEDDING_DIM), nn.Dropout(0.3), nn.Linear(EMBEDDING_DIM, 2))
    m.num_classes = 2
    # freeze stem and first two stages; fine-tune last two stages + head
    for p in m.backbone.parameters():
        p.requires_grad = False
    for stage in list(m.backbone.stages)[2:]:
        for p in stage.parameters():
            p.requires_grad = True
    return m.to(DEVICE)


def forward_logits(m, x):
    logits, _ = m(x)
    return logits


def predict(m, loader):
    m.eval(); out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(torch.softmax(forward_logits(m, x.to(DEVICE)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {'n': int(len(y)), 'urgent': int(y.sum()),
            'sensitivity': round(tp / max(1, tp + fn), 3),
            'specificity': round(tn / max(1, tn + fp), 3) if tn + fp else None,
            'accuracy': round((tp + tn) / max(1, len(y)), 3)}


def main():
    # --- data ---
    meta = [m for m in csv.DictReader(open(HAM / 'HAM10000_metadata.tab'), delimiter='\t')
            if (HAM / 'images' / f"{m['image_id']}.jpg").exists()]
    y_all = np.array([1 if m['dx'] in URGENT_DX else 0 for m in meta])
    groups = np.array([m['lesion_id'] for m in meta])
    paths = [HAM / 'images' / f"{m['image_id']}.jpg" for m in meta]
    trv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(paths, y_all, groups))
    tr_r, va_r = next(GroupShuffleSplit(1, test_size=0.125, random_state=42).split(trv, y_all[trv], groups[trv]))
    tr, va = trv[tr_r], trv[va_r]
    ham_train = [(paths[i], int(y_all[i])) for i in tr]
    ham_val = [(paths[i], int(y_all[i])) for i in va]
    ham_test = [(paths[i], int(y_all[i])) for i in te]

    derm = json.load(open(ROOT / 'data/cleaned_v2/manifest.json'))
    derm_train = []
    class_map = json.load(open(ROOT / 'models/candidates/head-refit/class_mapping.json'))
    for x in derm:
        if x['split'] != 'train' or x['status'] != 'kept':
            continue
        if x['class'] == DERM_EXCLUDE:
            continue
        derm_train.append((ROOT / x['file'], 1 if x['class'] == DERM_URGENT else 0))
    ddi_rows = list(csv.DictReader(open(DDI / 'ddi_metadata.csv')))
    ddi_items = [(DDI / 'images' / r['DDI_file'], 1 if r['malignant'] == 'true' else 0) for r in ddi_rows]
    ddi_tone = [TONE[r['skin_tone']] for r in ddi_rows]

    train_items = ham_train + derm_train
    n_pos = sum(y for _, y in train_items); n_neg = len(train_items) - n_pos
    print(f'train {len(train_items)} (urgent {n_pos}, routine {n_neg}); val {len(ham_val)}; ham test {len(ham_test)}; ddi {len(ddi_items)}', flush=True)

    # class-balanced sampler + mild augmentation for dermoscopy and clinical photos
    w = [1.0 / (n_pos if y else n_neg) for _, y in train_items]
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(train_items), replacement=True)
    aug = T.Compose([T.Resize(256), T.RandomCrop(224), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                     T.RandomRotation(15), T.ColorJitter(0.1, 0.1, 0.1, 0.02),
                     T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ev = get_transforms('inference')
    tr_loader = DataLoader(Triage(train_items, aug), batch_size=BATCH, shuffle=True, num_workers=0)  # no class balancing
    va_loader = DataLoader(Triage(ham_val, ev), batch_size=64)

    m = load_model()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': [p for n, p in m.named_parameters() if p.requires_grad and n.startswith('backbone')], 'lr': 5e-5},
        {'params': m.classifier.parameters(), 'lr': 5e-4}], weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(tr_loader))

    best = None
    for ep in range(EPOCHS):
        m.train(); t0 = time.time(); tot = 0.0
        for i, (x, y) in enumerate(tr_loader):
            logits = forward_logits(m, x.to(DEVICE))
            loss = loss_fn(logits, y.to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
            if i % 50 == 0:
                print(f'ep {ep} step {i}/{len(tr_loader)} loss {loss.item():.3f}', flush=True)
        p_va = predict(m, va_loader)
        yv = np.array([y for _, y in ham_val])
        # Largest validation threshold meeting the sensitivity constraint.
        from triage_thresholds import select_threshold
        thr = select_threshold(yv, p_va, TARGET_SENS)
        score = metrics(yv, p_va, thr)['specificity'] or 0
        print(f'epoch {ep} done in {time.time()-t0:.0f}s, val@thr {thr:.3f}: {metrics(yv, p_va, thr)}', flush=True)
        if best is None or score > best[0]:
            best = (score, ep, thr, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[3])
    thr = best[2]
    print('selected epoch', best[1], 'threshold', thr, flush=True)

    # --- evaluation ---
    p_va = predict(m, va_loader)
    p_te = predict(m, DataLoader(Triage(ham_test, ev), batch_size=64))
    p_ddi = predict(m, DataLoader(Triage(ddi_items, ev), batch_size=64))
    yv = np.array([y for _, y in ham_val]); yt = np.array([y for _, y in ham_test]); yd = np.array([y for _, y in ddi_items])
    tone = np.array(ddi_tone)
    res = {'threshold': round(thr, 4), 'selected_epoch': best[1], 'epochs': EPOCHS,
           'train_counts': {'urgent': n_pos, 'routine': n_neg},
           'validation_ham': metrics(yv, p_va, thr),
           'test_ham_lesion_split': metrics(yt, p_te, thr),
           'external_ddi_all': metrics(yd, p_ddi, thr),
           'external_ddi_by_tone': {t: metrics(yd[tone == t], p_ddi[tone == t], thr) for t in TONE.values()}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': m.state_dict(), 'threshold': thr, 'classes': ['routine', 'urgent']}, OUT_DIR / 'triage_v3.pt')
    REPORT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    main()
