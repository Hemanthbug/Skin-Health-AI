# Model and explanation audit — December 10, 2026

> **Superseded model.** This audit describes the December 10 model. The current default is the
> ConvNeXt + DINOv2 ensemble trained with Fitzpatrick17k; see the latest section of
> [the classifier benchmark](CLASSIFIER_BENCHMARK.md) for its results and limitations.

> Dataset correction: the original 897-image test folder includes 204 images
> inside an ambiguous nested class directory. See [the dataset review](DATASET_REVIEW.md)
> before interpreting the historical metrics or class confusions below.

The active local model is a research classifier, not a diagnostic system. Its output scores are uncalibrated. A high score is not evidence that a condition is present.

## Active artifacts

- Original checkpoint: `models/convnext_skin_best.pth` (preserved).
- Active candidate: `models/candidates/head-refit/convnext_skin_best.pth`.
- Active mapping: `models/candidates/head-refit/class_mapping.json`.
- The root `.env` selects the candidate. To restore the original, set `MODEL_PATH=models/convnext_skin_best.pth` and `CLASS_MAPPING_PATH=models/class_mapping.json`, then restart `./start.sh`.
- Every new analysis saves a checkpoint fingerprint. Historical scores remain unchanged. Heatmap regeneration refuses a different model version.

## What changed

The original 19-class encoder is frozen. A balanced multinomial logistic classification head is fitted on its normalized embeddings. Regularization is selected using a stratified 20% internal validation split, seed 42. The best setting is C=0.1. Test labels are not used to fit the head or choose regularization.

Before fitting, exact decoded-image duplicates are grouped. The experiment excludes 30 groups with conflicting labels, 48 duplicate training images, and 227 training images present in the test folders. The retained split contains 1,817 training and 455 validation images. Conflicting examples are listed in `models/candidates/head-refit/conflicting_labels.json`; split paths are recorded in `split_manifest.json`.

The original encoder's training provenance is incomplete. It may have seen images in these validation or test splits. Removing duplicates from head fitting does not undo earlier backbone exposure. There are no patient identifiers for a patient-level split, and folder labels have not been clinically reviewed. These results are internal engineering measurements only.

## Evaluation

Evaluation converts test folder labels to names before comparing them with model outputs. Independent ImageFolder integer labels are not comparable: the test data contains an extra Bullous Disease class absent from training. The old saved classification report used a shifted label order and is not a valid baseline.

| Local test-folder metric | Original | Refit head |
| --- | ---: | ---: |
| Accuracy, all 897 images | 12.04% | 39.58% |
| Macro F1, all 20 test classes | 0.1118 | 0.2852 |

Bullous Disease is counted in all-class metrics but cannot be predicted by this 19-class model. Some classes have extremely small training sets. The candidate is better on this benchmark but remains unsuitable for clinical deployment.

The screenshot source matches `data/raw_images/test/Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions/actinic-cheilitis-sq-cell-lip-9.jpg`. The original model produced the melanoma category (score 0.4324). The candidate produced the dataset's actinic-keratosis/carcinoma category (score 0.5147). This checks consistency with a dataset label; it does not establish a medical diagnosis.

## Explainability corrections

Grad-CAM now overlays the exact normalized input reconstructed after preprocessing. Previously, a map computed on a 256-resize/224-center-crop was stretched onto an uncropped image. New results show both the exact model input and aligned activation. EXIF orientation is applied before preprocessing. Activation is coarse (7 × 7 before interpolation); it is not a lesion detector or segmentation mask.

Environmental SHAP is unavailable. The previous random-label surrogate did not query the image classifier, so its feature attributions were not explanations of that classifier. Historical views no longer regenerate random bars or display the misleading saved plots. Weather remains separate optional context. Predictions no longer retrieve an arbitrary user's latest environmental record.

Video scores now average full frame probability distributions. Agreement between repeated uncertain frames no longer becomes a 100% model score.

## Reproduce

Run from the project root with the installed Python environment:

```bash
venv/bin/python scripts/evaluate_model.py
venv/bin/python scripts/improve_model.py
venv/bin/python scripts/evaluate_model.py --checkpoint models/candidates/head-refit/convnext_skin_best.pth --mapping models/candidates/head-refit/class_mapping.json --output outputs/reports/candidate_evaluation.json
PYTHONPATH=backend venv/bin/python -m pytest backend/tests -q
venv/bin/python scripts/smoke_test_video.py
npm run build --prefix frontend
```

The refit script writes candidate artifacts, never the original checkpoint. The full fine-tuning script now checks train/test class compatibility, derives output dimensions from training labels, embeds label order in checkpoints, and avoids applying class weights on top of a balanced sampler. It intentionally stops on this dataset's missing Bullous Disease training class.

## Next model work

Resolve conflicting labels with qualified reviewers; obtain sufficient examples for rare/missing classes; collect patient/source groups for independent splits; audit near-duplicates and subgroup performance; then fine-tune the encoder on the cleaned dataset. Fit and assess calibration on separate data. Lesion localization needs annotated lesion regions and localization evaluation, not merely a different heatmap color or target layer.
