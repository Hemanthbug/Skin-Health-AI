# Active classifier error audit — December 11, 2026

> Dataset correction: the original 897-image test folder includes 204 images
> inside an ambiguous nested class directory. See [the dataset review](DATASET_REVIEW.md)
> before interpreting the historical metrics or class confusions below.

The active refitted 19-class classifier was evaluated again on the 897-image
local test folder. Its SHA-256 is
`a8eab4b8dcda09e40cd6fee9109c8d0a62d087a066117277d07734526d3feb2f`.
This is a repeatedly inspected engineering benchmark, not an independent clinical
evaluation. Folder labels are provisional; patient-level independence is unknown.

## Findings

- 542 predictions disagree with the folder labels. Accuracy is 39.58%; macro F1
  across all test classes is 0.2852.
- Of 213 predictions with a model score at least 0.80, 86 are incorrect. A high
  model score cannot be used as a diagnosis or permission to choose treatment.
- Bullous Disease appears in the test folder but is absent from the classifier's
  output classes. It cannot be predicted by this checkpoint.
- The recorded head-fitting split has only two Urticaria Hives examples and nine
  Vasculitis examples. Reweighting cannot create missing visual diversity.
- The most frequent error is Atopic Dermatitis being labelled Acne and Rosacea
  (118 images). This requires source-label and image review; it does not prove
  that either class is medically wrong.
- 111 images retain less than half their area after the current resize/center
  crop, approximately before pixel rounding. Without lesion masks this does not
  establish that lesions were excluded. Do not infer localisation accuracy from
  Grad-CAM: it is class activation, not a segmentation boundary.

## Fix completed

Evaluation previously used ImageFolder's default loader without EXIF correction,
while API preprocessing corrects orientation. Evaluation and future head-refit
loading now apply the same orientation correction. A regression checks equality
between evaluation and API tensors for a rotated phone image. Evaluation also
rejects a mapping that disagrees with a checkpoint's embedded label order.

None of these 897 images has nontrivial EXIF orientation, so this fix does not
improve this benchmark's accuracy. No new model was trained or activated.

## Local review artifacts

```bash
venv/bin/python scripts/evaluate_model.py \
  --checkpoint models/candidates/head-refit/convnext_skin_best.pth \
  --mapping models/candidates/head-refit/class_mapping.json \
  --output outputs/reports/current_model_audit_evaluation.json
venv/bin/python scripts/audit_model_errors.py
```

The audit verifies the checkpoint fingerprint and writes a summary and
`outputs/reports/model-error-audit/review_queue.csv`. The queue contains incorrect
predictions ordered by model score, with blank reviewer-label and note fields.
That order is not clinical severity. Image-level records remain local and ignored
by Git; only this aggregate report and code are shared.

## Next model work

1. Have qualified reviewers check labels for the dominant confusion and sparse
   classes; record provenance and permitted uses of the source data.
2. Define which conditions the product supports. Collect authorized clinical
   images for underrepresented classes and reserve patient-separated evaluation
   data. A missing class cannot be repaired by changing its display name.
3. Compare full-area versus center-crop preprocessing on a separate development
   validation set before retraining. Do not change the deployed preprocessing
   solely because some test images are wide or tall.
4. Select model candidates and any calibration on validation data, then evaluate
   once on an untouched clinical test set. DDI is already a development benchmark;
   repeated evaluation there cannot serve as final independent validation.

Diagnosis-based medicine selection remains unsupported by this model. Symptom
questions can improve the product workflow, but simply adding them to the screen
will not make this image-only classifier use them.
