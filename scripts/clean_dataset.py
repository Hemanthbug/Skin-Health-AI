"""Create data/cleaned_v1 from raw_images: inpaint censor bars, hold conflict groups.

Raw images are never modified. Run from the project root:
    venv/bin/python scripts/clean_dataset.py
"""
import json, shutil
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw_images'
OUT = ROOT / 'data/cleaned_v1'
REPORT = ROOT / 'outputs/reports/data_audit.json'


def bar_mask(bgr):
    """Mask of solid near-black rectangles (censor bars), in full-resolution coords."""
    h0, w0 = bgr.shape[:2]
    scale = 256 / max(h0, w0)
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    solid = small.max(axis=2) < 25
    lab, _ = ndimage.label(solid)
    mask_small = np.zeros(solid.shape, np.uint8)
    H, W = solid.shape
    for sl in ndimage.find_objects(lab):
        h = sl[0].stop - sl[0].start; w = sl[1].stop - sl[1].start
        if h < 6 or w < 6:
            continue
        area = (lab[sl] > 0).sum()
        frac = (h * w) / (H * W)
        if area / (h * w) > 0.9 and 0.005 <= frac <= 0.25:
            mask_small[sl] = 255
    if not mask_small.any():
        return None
    mask = cv2.resize(mask_small, (w0, h0), interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(mask, np.ones((5, 5), np.uint8))


def main():
    audit = json.loads(REPORT.read_text())
    conflict = {g['path'] for grp in audit['conflict_groups'] for g in grp}
    manifest = []
    for row in audit['images']:
        src = Path(row['path'])
        rel = src.relative_to(RAW)
        dst = OUT / rel.with_suffix('.jpg')
        dst.parent.mkdir(parents=True, exist_ok=True)
        status = 'kept'
        if row['path'] in conflict:
            status = 'held_conflict_review'
        img = cv2.imread(str(src))
        if img is None:
            continue
        mask = bar_mask(img)
        if mask is not None:
            img = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
            status += '+bar_inpainted'
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        manifest.append({'file': str(dst.relative_to(ROOT)), 'split': row['split'],
                         'class': row['class'], 'source': str(rel), 'status': status})
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    kept = sum(m['status'].startswith('kept') for m in manifest)
    inpainted = sum('inpainted' in m['status'] for m in manifest)
    held = sum('held' in m['status'] for m in manifest)
    print(f'written={len(manifest)} kept={kept} bar_inpainted={inpainted} held_for_review={held}')


if __name__ == '__main__':
    main()
