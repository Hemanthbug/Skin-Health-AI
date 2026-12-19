"""Prepare Fitzpatrick17k as extra training data for the 19-class classifier.

Steps:
  1. Copy the images into data/external/fitzpatrick17k/images/ (git-ignored).
  2. Map Fitzpatrick17k disease names to our 19 classes (LABEL_MAP below).
     Names that don't fit one class clearly are left out, not guessed.
  3. Drop images the dataset's own quality review marked "3 Wrongly labelled".
  4. Find duplicates with a perceptual hash (dHash, 256 bits):
       - near-copies inside Fitzpatrick17k are grouped and kept in ONE split;
       - any Fitzpatrick17k image that copies one of our Dermnet images is dropped,
         so our existing validation and test photos can't leak into training.
  5. Split groups 70/15/15 into train/validation/test, balanced by class AND
     skin type (Fitzpatrick I-II, III-IV, V-VI, unknown).

Research use only: the images stay on this computer and are never committed.

    venv/bin/python -I scripts/prepare_fitzpatrick.py --source ~/Downloads/data/finalfitz17k
"""
import argparse, csv, hashlib, json, random, shutil, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
FITZ = ROOT / 'data/external/fitzpatrick17k'
DERMNET_SPLIT = ROOT / 'models/candidates/fresh-backbones-v1/split.json'
# dHash bits (of 256) that may differ for two images to count as copies. Checked by eye
# on Fitzpatrick17k vs Dermnet: every pair at <= 13 was the same photo (often re-coloured
# or re-cropped); the first different photos appeared at 16. A 64-bit hash was too coarse:
# at 3-4 bits it matched unrelated photos.
NEAR = 14

# Fitzpatrick17k name -> our class. Placement follows where the same disease already
# sits in our Dermnet folders (e.g. seborrheic dermatitis is filed under Psoriasis,
# erythema multiforme under Vasculitis) so the two datasets agree.
LABEL_MAP = {
    'Acne and Rosacea Photos': [
        'acne vulgaris', 'acne', 'rosacea', 'rhinophyma', 'perioral dermatitis', 'hidradenitis'],
    'Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions': [
        'squamous cell carcinoma', 'basal cell carcinoma', 'solid cystic basal cell carcinoma',
        'basal cell carcinoma morpheiform', 'actinic keratosis'],
    'Cellulitis Impetigo and other Bacterial Infections': ['folliculitis'],
    'Eczema Photos': ['eczema', 'dyshidrotic eczema', 'lichen simplex', 'neurodermatitis'],
    'Exanthems and Drug Eruptions': ['drug eruption', 'fixed eruptions'],
    'Light Diseases and Disorders of Pigmentation': [
        'photodermatoses', 'vitiligo', 'sun damaged skin', 'porphyria'],
    'Lupus and other Connective Tissue diseases': [
        'lupus erythematosus', 'lupus subacute', 'scleroderma', 'dermatomyositis'],
    'Melanoma Skin Cancer Nevi and Moles': [
        'melanoma', 'malignant melanoma', 'superficial spreading melanoma ssm', 'lentigo maligna',
        'nevocytic nevus', 'congenital nevus', 'halo nevus'],
    'Poison Ivy Photos and other Contact Dermatitis': ['allergic contact dermatitis'],
    'Psoriasis pictures Lichen Planus and related diseases': [
        'psoriasis', 'pustular psoriasis', 'lichen planus', 'pityriasis rosea',
        'pityriasis rubra pilaris', 'seborrheic dermatitis', 'pityriasis lichenoides chronica'],
    'Seborrheic Keratoses and other Benign Tumors': [
        'seborrheic keratosis', 'dermatofibroma', 'syringoma', 'pilar cyst', 'epidermal nevus',
        'keloid', 'pilomatricoma'],
    'Systemic Disease': [
        'sarcoidosis', 'neurofibromatosis', 'tuberous sclerosis', 'xanthomas', 'acanthosis nigricans',
        'necrobiosis lipoidica', 'lichen amyloidosis', 'acrodermatitis enteropathica'],
    'Urticaria Hives': ['urticaria'],
    'Vascular Tumors': [
        'pyogenic granuloma', 'granuloma pyogenic', 'telangiectases', 'port wine stain', 'lymphangioma'],
    'Vasculitis Photos': ['erythema multiforme', 'stevens johnson syndrome', 'erythema elevatum diutinum'],
}
NAME_TO_CLASS = {name: cls for cls, names in LABEL_MAP.items() for name in names}
TONE = {1: 'I-II', 2: 'I-II', 3: 'III-IV', 4: 'III-IV', 5: 'V-VI', 6: 'V-VI'}


def fingerprint(path):
    """Pixel SHA-256 (same recipe as our manifests) and a 256-bit dHash (4 x uint64)."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            sha = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            g = np.asarray(im.convert('L').resize((17, 16), Image.Resampling.LANCZOS), dtype=np.int16)
    except Exception as e:  # unreadable file
        return str(path), None, None, repr(e)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return str(path), sha, [int(w) for w in np.packbits(bits).view('>u8')], None


def fingerprints(paths, workers=8):
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fingerprint, paths, chunksize=64))


def near_pairs(a, b, same=False):
    """Index pairs (i, j) whose dHashes differ in <= NEAR bits."""
    a = np.array(a, dtype=np.uint64); b = np.array(b, dtype=np.uint64); out = []
    for s in range(0, len(a), 512):
        d = sum(np.bitwise_count(a[s:s + 512, k][:, None] ^ b[None, :, k]) for k in range(a.shape[1]))
        for i, j in zip(*np.nonzero(d <= NEAR)):
            i += s
            if not same or i < j:
                out.append((int(i), int(j)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True, help='folder with the downloaded <md5>.jpg files')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()

    images = FITZ / 'images'; images.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(FITZ / 'fitzpatrick17k.csv')))
    copied = 0
    for r in rows:
        src, dst = a.source / f"{r['md5hash']}.jpg", images / f"{r['md5hash']}.jpg"
        if not dst.exists():
            shutil.copy2(src, dst); copied += 1
    print(f'copied {copied} new images ({len(rows)} listed)', flush=True)

    counts = Counter()
    keep = []
    for r in rows:
        cls = NAME_TO_CLASS.get(r['label'])
        if cls is None: counts['not mapped'] += 1; continue
        if r['qc'].startswith('3'): counts['marked wrongly labelled'] += 1; continue
        keep.append({'file': f"{r['md5hash']}.jpg", 'label': cls, 'fitz_label': r['label'],
                     'fitzpatrick': int(r['fitzpatrick_scale']),
                     'tone': TONE.get(int(r['fitzpatrick_scale']), 'unknown')})
    print(f'mapped {len(keep)} images; left out: {dict(counts)}', flush=True)

    fp = fingerprints([images / r['file'] for r in keep])
    for r, (_, sha, dh, err) in zip(keep, fp):
        r['pixel_sha256'], r['dhash'], r['error'] = sha, dh, err
    bad = [r for r in keep if r['error']]
    keep = [r for r in keep if not r['error']]
    counts['unreadable'] = len(bad)

    # Drop copies of any Dermnet image (train, validation or test).
    derm = json.loads(DERMNET_SPLIT.read_text())
    derm_rows = derm['train'] + derm['validation'] + derm['test']
    dfp = fingerprints([ROOT / 'data/raw_images' / r['split'] / r['file'] for r in derm_rows])
    derm_sha = {sha for _, sha, _, _ in dfp}
    hits = {i for i, _ in near_pairs([r['dhash'] for r in keep], [d for _, _, d, _ in dfp])}
    hits |= {i for i, r in enumerate(keep) if r['pixel_sha256'] in derm_sha}
    counts['copy of a Dermnet image'] = len(hits)
    keep = [r for i, r in enumerate(keep) if i not in hits]

    # Group near-copies inside Fitzpatrick17k (union-find) so a group never spans splits.
    parent = list(range(len(keep)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    pairs = near_pairs([r['dhash'] for r in keep], [r['dhash'] for r in keep], same=True)
    for i, j in pairs:
        parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(keep)):
        groups[find(i)].append(keep[i])
    # Copies with different labels can't both be right: drop the whole group.
    conflicted = [g for g in groups.values() if len({r['label'] for r in g}) > 1]
    counts['near-copies with conflicting labels'] = sum(len(g) for g in conflicted)
    groups = [g for g in groups.values() if len({r['label'] for r in g}) == 1]
    print(f'{len(pairs)} near-copy pairs; {len(groups)} groups; excluded so far: {dict(counts)}', flush=True)

    # Stratified group split by (class, skin type).
    rng = random.Random(a.seed)
    strata = defaultdict(list)
    for g in groups:
        strata[(g[0]['label'], g[0]['tone'])].append(g)
    split = {'train': [], 'validation': [], 'test': []}
    for key in sorted(strata):
        gs = strata[key]; rng.shuffle(gs)
        total = sum(len(g) for g in gs); seen = 0
        for g in gs:
            frac = seen / total
            part = 'train' if frac < 0.70 else 'validation' if frac < 0.85 else 'test'
            for r in g:
                split[part].append({k: r[k] for k in ('file', 'label', 'fitz_label', 'fitzpatrick', 'tone', 'pixel_sha256')})
            seen += len(g)

    summary = {
        'source': 'Fitzpatrick17k (Groh et al. 2021), research use only',
        'near_copy_bits': NEAR, 'seed': a.seed, 'excluded': dict(counts),
        'counts': {k: len(v) for k, v in split.items()},
        'per_class': {p: dict(Counter(r['label'] for r in v)) for p, v in split.items()},
        'per_tone': {p: dict(Counter(r['tone'] for r in v)) for p, v in split.items()},
        'label_map': LABEL_MAP,
    }
    (FITZ / 'split.json').write_text(json.dumps({**split, 'summary': summary}, indent=2))
    print(json.dumps({k: summary[k] for k in ('excluded', 'counts', 'per_tone')}, indent=2))
    for cls in sorted(LABEL_MAP):
        print(f"{summary['per_class']['train'].get(cls, 0):5d} {summary['per_class']['validation'].get(cls, 0):4d} "
              f"{summary['per_class']['test'].get(cls, 0):4d}  {cls}")


if __name__ == '__main__':
    sys.exit(main())
