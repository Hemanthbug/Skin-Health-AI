"""Build a local error-review queue from a completed, name-aligned evaluation.

Folder labels are provisional. This audit never trains or promotes a model.
Image-level records stay under ignored outputs/; no image data is published.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def summarize(rows):
    errors = [r for r in rows if r['expected'] != r['predicted']]
    high = [r for r in rows if r['score'] >= .8]
    pairs = Counter((r['expected'], r['predicted']) for r in errors)
    return {
        'samples': len(rows), 'incorrect': len(errors),
        'score_80plus_samples': len(high),
        'score_80plus_incorrect': sum(r['expected'] != r['predicted'] for r in high),
        'confusion_pairs': [{'expected': a, 'predicted': b, 'count': n}
                            for (a, b), n in pairs.most_common(15)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, default=ROOT/'outputs/reports/current_model_audit_evaluation.json')
    args = parser.parse_args()
    evaluation = json.loads(args.evaluation.read_text())
    checkpoint = Path(evaluation['checkpoint'])
    if not checkpoint.is_absolute(): checkpoint = ROOT / checkpoint
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != evaluation['checkpoint_sha256']:
        raise ValueError('Evaluation does not match the checkpoint currently on disk')
    rows = evaluation['predictions']
    result = summarize(rows)
    result['checkpoint_sha256'] = evaluation['checkpoint_sha256']
    result['unsupported_classes'] = evaluation['unsupported_classes']
    result['accuracy'] = evaluation['accuracy_all_classes']
    result['macro_f1'] = evaluation['macro_f1_all_classes']
    split_file = ROOT/'models/candidates/head-refit/split_manifest.json'
    split = json.loads(split_file.read_text())
    counts = Counter(Path(p).parent.name for p in split['train'])
    result['head_training_counts'] = dict(sorted(counts.items(), key=lambda item:item[1]))
    root = Path(evaluation['test_directory'])
    queue = []
    fractions = []
    oriented = 0
    for row in rows:
        path = root/row['file']
        with Image.open(path) as im:
            oriented += im.getexif().get(274, 1) != 1
            w, h = ImageOps.exif_transpose(im).size
        # Approximation before integer rounding: retained area after shortest-side resize.
        retained = (224/256)**2 * min(w,h)/max(w,h)
        fractions.append(retained)
        if row['expected'] != row['predicted']:
            queue.append({**row, 'crop_area_retained_fraction': round(retained,4),
                          'review_status':'unreviewed', 'reviewer_label':'', 'review_notes':''})
    result['nontrivial_exif_orientation_images'] = oriented
    result['images_retaining_less_than_half_area'] = sum(v < .5 for v in fractions)
    result['limitations'] = [
        'Folder labels are not independently confirmed diagnoses.',
        'Existing backbone provenance is unknown; this is not an independent clinical test.',
        'Review queue is ordered by incorrect model score, not medical severity.',
        'Crop area does not establish whether the lesion was excluded; lesion masks are unavailable.',
        'No patient identities or verified skin-tone labels exist for this test folder.',
        'Do not tune thresholds or choose a new model using this error-review test set.',
    ]
    destination = ROOT/'outputs/reports/model-error-audit'
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (destination/'review_queue.csv').open('w',newline='') as f:
        fields=['file','expected','predicted','score','crop_area_retained_fraction','review_status','reviewer_label','review_notes']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerows(sorted(queue,key=lambda row:row['score'],reverse=True))
    print(json.dumps({k:v for k,v in result.items() if k not in ('confusion_pairs','head_training_counts')},indent=2))


if __name__ == '__main__': main()
