# Dataset structure review — December 11, 2026

## Important correction to earlier evaluations

The raw test folder contains 204 images under
`Atopic Dermatitis Photos/Acne and Rosacea Photos/`. ImageFolder recursively
assigns the outer Atopic Dermatitis label to these images. Therefore the previous
897-image benchmark has ambiguous folder labels and its dominant confusion must
not be interpreted as a clinical model failure without this qualification.

The new preparation script excludes nested paths from eligibility without
assigning another label. They remain in place for review. It then checks exact
EXIF-oriented RGB pixels for label conflicts and duplicate leakage among the
remaining unambiguous paths. Removing nested copies before grouping avoids
letting their ambiguous outer label invalidate correctly structured copies.

## Current preparation results

The script inspected 3,506 source images and selected 2,276 training and 682 test
records as structurally eligible. It held 204 nested-path images, 76 images with
conflicting labels, 215 training/test overlaps and 53 within-split duplicates.
These categories are disjoint under this script's ordered rules; they are not
an exhaustive count of every problem each image could have.

Only three Urticaria Hives images and eleven Vasculitis images remain in the
eligible training pool. There is still no Bullous Disease output class in the
current model. These data gaps are not resolved by preparation.

## Evaluation on the eligible test manifest

The existing model was rerun, not retrained. On 682 eligible test records:
accuracy is 51.17%, macro F1 is 0.3307. Of 169 scores at or above 0.80, 45 disagree
with the folder label. Bullous Disease remains included in the denominator even
though the model cannot predict it.

This is a changed evaluation population, not evidence of an accuracy improvement
from training. The original backbone may have seen these images. Exact duplicate
removal cannot establish patient separation or remove near-duplicates. All
labels still require appropriate review; this is not clinical validation.

## Reproduce and review

```bash
venv/bin/python scripts/prepare_review_dataset.py
venv/bin/python scripts/evaluate_model.py \
  --checkpoint models/candidates/head-refit/convnext_skin_best.pth \
  --mapping models/candidates/head-refit/class_mapping.json \
  --manifest outputs/reports/dataset-review/manifest.json \
  --output outputs/reports/dataset-review/evaluation.json
```

The preparation script writes `manifest.json`, `summary.json`, and `review.csv`
under ignored `outputs/reports/dataset-review/`. Reviewers can fill in their name,
confirmed label and notes in the CSV. No source files are copied, relabelled,
inpainted or deleted. Re-running preparation regenerates these files; save human
review work under a separate filename before re-running it.

Evaluation checks the selected images' pixel hashes and labels against the
manifest, and records the manifest fingerprint. A changed file or label requires
regenerating and reviewing the manifest. The older broad raw-folder evaluation
is retained as historical evidence, not overwritten.

The earlier `clean_dataset.py` is a legacy inpainting experiment; it is not used
by this preparation workflow. Do not remove privacy censoring to manufacture
training data. This review uses original images without inpainting.

## Before retraining

Review the flagged labels and permissions with the data owner and a qualified
reviewer. Obtain authorized clinical images for sparse and unsupported classes.
Define a patient-separated development split and reserve an untouched test set.
Do not feed the audited test errors back into training and then claim independent
test performance. No training run or active-model replacement is part of this
change.
