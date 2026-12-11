# Classifier benchmark — December 11, 2026

All three models are scored on the same 682-image audited test manifest
(`outputs/reports/dataset-review/manifest.json`), with folder labels as the reference.
Model and epoch choices used validation data only; the test split was scored once.

| Model | Training | Test accuracy | Test macro F1 |
| --- | --- | ---: | ---: |
| Active model (`models/candidates/head-refit`) | Original encoder + refit head | 51.2% | 0.331 |
| `fresh-backbones-v1` | Frozen ImageNet ConvNeXt-Tiny, linear head | 51.9% | 0.318 |
| `finetune-convnext-v1` | ImageNet ConvNeXt-Tiny fine-tuned end to end | **65.8%** | **0.414** |

Fine-tuning setup (`scripts/finetune_classifier.py`): `convnext_tiny.in12k_ft_in1k`,
1,817 training and 455 validation images (the split saved by
`scripts/benchmark_classifiers.py`), full image padded to 224 px, random crops/flips/
rotation/colour jitter, square-root inverse-frequency class weights, label smoothing 0.1,
AdamW with cosine schedule, 15 epochs on Apple MPS (~1 min/epoch). The best validation
macro F1 (0.636) was at the 9th epoch.

## Repeat runs (same split, different training seeds)

| Seed | Best epoch (validation) | Validation macro F1 | Test accuracy | Test macro F1 | Melanoma test recall (5 images) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 9 | 0.636 | 65.8% | 0.414 | 1 of 5 |
| 7 | 8 | 0.611 | 68.8% | 0.423 | 2 of 5 |
| 123 | 8 | 0.620 | 69.1% | 0.424 | 0 of 5 |
| **Mean** | | | **67.9%** | **0.420** | |

Every run beats the active model (51.2%, 0.331), so the gain is not a lucky seed.
Melanoma stays weak in every run, so it is a data problem, not run-to-run noise.
The switch points at seed 42 because it has the best **validation** score; picking
the seed with the best test score would leak the test set into model selection.

## Per-class test F1, seed 42 (classes with 5+ test images)

| Class | Test images | Active | Fine-tuned |
| --- | ---: | ---: | ---: |
| Acne and Rosacea | 230 | 0.65 | 0.82 |
| Actinic Keratosis / BCC / malignant | 120 | 0.70 | 0.80 |
| Warts / Molluscum / viral | 49 | 0.56 | 0.65 |
| Tinea / fungal | 40 | 0.31 | 0.63 |
| Vascular Tumors | 37 | 0.39 | 0.51 |
| Seborrheic Keratoses / benign tumors | 31 | 0.48 | 0.63 |
| Pigmentation disorders | 28 | 0.17 | 0.42 |
| Systemic Disease | 27 | 0.43 | 0.54 |
| Lupus / connective tissue | 25 | 0.41 | 0.70 |
| Psoriasis / Lichen Planus | 23 | 0.35 | 0.53 |
| Atopic Dermatitis | 23 | 0.53 | 0.64 |
| Cellulitis / Impetigo / bacterial | 14 | 0.19 | 0.37 |
| Poison Ivy / contact dermatitis | 13 | 0.31 | 0.38 |
| Exanthems / drug eruptions | 6 | 0.18 | 0.27 |
| **Melanoma / Nevi and Moles** | 5 | 0.50 | **0.20** |
| **Herpes / HPV / STDs** | 5 | 0.46 | **0.00** |

## How to read this

- The fine-tuned model is better on 14 of 16 classes with 5+ test images.
- **It is worse on Melanoma and Herpes.** Each has only five test images, so the numbers
  are noisy, but melanoma is the highest-stakes class and needs more data before any
  deployment decision.
- Classes with 1–3 test images (Urticaria, Bullous, Vasculitis, Eczema) cannot be judged.
  Bullous Disease has no training images and cannot be predicted.
- The fine-tuned model starts from ImageNet weights and never saw the test images. The
  active model's original encoder has unknown provenance and may have, so the real gap
  may be larger than shown.
- Labels are unreviewed folder names, there is one seed, no patient grouping, and scores
  are uncalibrated. This is a development benchmark, not clinical validation.

## Status

The app can run `finetune-convnext-v1` behind a switch; **the default is still the
active model** because of the melanoma regression. Weights stay local in
`models/candidates/finetune-convnext-v1/` (git-ignored).

To try it, set this in the root `.env` and restart `./start.sh`:

```bash
MODEL_PATH=models/candidates/finetune-convnext-v1/best.pt
```

To switch back, restore `MODEL_PATH=models/candidates/head-refit/convnext_skin_best.pth`.

The loader detects the `research-classifier-v1/v2` format, uses the class list stored in
the checkpoint (so `CLASS_MAPPING_PATH` is ignored for it), and switches image, video and
heatmap-regeneration preprocessing to full-image padding. Grad-CAM uses the same ConvNeXt
layer. Saved results keep the model version that produced them.

## Reproduce

```bash
venv/bin/python scripts/prepare_review_dataset.py
venv/bin/python scripts/benchmark_classifiers.py      # writes the split + linear-probe baseline
venv/bin/python scripts/finetune_classifier.py         # end-to-end fine-tune on that split
```
