"""Audit raw image structure and pixels without changing source data or labels."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def prepare(raw):
    rows = []
    for split in ('train', 'test'):
        folder = raw / split
        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() not in EXTENSIONS: continue
            relative = path.relative_to(folder)
            reasons = []
            if len(relative.parts) != 2: reasons.append('ambiguous_nested_path')
            row = dict(split=split, file=relative.as_posix(), label=relative.parts[0],
                       pixel_sha256=None, reasons=reasons)
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert('RGB')
                    row['pixel_sha256'] = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
            except (OSError, ValueError):
                reasons.append('unreadable_image')
            rows.append(row)
    # Ambiguous paths never influence the labels of otherwise unambiguous copies.
    groups = defaultdict(list)
    for row in rows:
        if not row['reasons']: groups[row['pixel_sha256']].append(row)
    for group in groups.values():
        if len({r['label'] for r in group}) > 1:
            for row in group: row['reasons'].append('conflicting_labels')
            continue
        has_test = any(r['split'] == 'test' for r in group)
        kept = set()
        for row in group:
            if row['split'] == 'train' and has_test:
                row['reasons'].append('overlap_with_test')
            elif row['split'] in kept:
                row['reasons'].append('duplicate_within_split')
            else: kept.add(row['split'])
    return rows


def main():
    rows = prepare(ROOT/'data/raw_images')
    output = ROOT/'outputs/reports/dataset-review'
    output.mkdir(parents=True, exist_ok=True)
    (output/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (output/'review.csv').open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=['split','file','label','reason','reviewer','confirmed_label','notes'])
        writer.writeheader()
        for row in rows:
            if row['reasons']:
                writer.writerow({k:row[k] for k in ('split','file','label')} | {'reason':'; '.join(row['reasons'])})
    summary = {
        'total':len(rows), 'eligible':sum(not r['reasons'] for r in rows),
        'hold_reasons':dict(Counter(reason for r in rows for reason in r['reasons'])),
        'eligible_by_split':dict(Counter(r['split'] for r in rows if not r['reasons'])),
        'training_class_counts':dict(sorted(Counter(r['label'] for r in rows if r['split']=='train' and not r['reasons']).items(),key=lambda p:p[1])),
        'limitations':'Eligibility is structural only, not clinical label validation or permission to train. Exact pixels do not detect near-duplicates or shared patients. No original files were modified.',
    }
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__': main()
