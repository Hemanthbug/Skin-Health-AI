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

## Melanoma experiment: adding HAM10000 to training (December 11, 2026)

Same settings as seed 42, plus 1,113 HAM10000 melanoma and 500 HAM10000 mole images
(one per lesion) added to **training only**, labelled as the melanoma/moles class.
Validation and test stay Dermnet-only. Melanoma was then checked on DDI clinical photos,
which no model has trained on or been selected with (`scripts/eval_melanoma_ddi.py`).

| DDI clinical photos put in the melanoma/moles class | Seed 42 (no HAM) | + HAM10000 |
| --- | ---: | ---: |
| Melanoma (21) | 0 (0%) | 4 (19%) |
| — skin I–II / III–IV / V–VI (7 each) | 0 / 0 / 0 | 2 / 1 / 1 |
| Moles (141) | 0 (0%) | 15 (11%) |
| Other conditions — false alarms (494) | 5 (1%) | 24 (5%) |

| Dermnet audited test (682) | Seed 42 | + HAM10000 |
| --- | ---: | ---: |
| Accuracy | 65.8% | 68.0% |
| Macro F1 | 0.414 | 0.412 |
| Melanoma recall (5 images) | 1 of 5 | 0 of 5 |

**Verdict: not promoted.** Dermatoscope images moved melanoma detection on clinical
photos from 0 to 4 of 21, but it still misses about four in five, false alarms rose
five-fold, and Dermnet melanoma recall did not improve. The groups are tiny (7 melanomas
per skin tone), so only the direction is meaningful. The domain gap between dermatoscope
close-ups and clinical/phone photos is the limiting factor; clinical melanoma photos
(Fitzpatrick17k, or open-licensed ISIC clinical images) are needed.

Reproduce:

```bash
venv/bin/python scripts/finetune_classifier.py --seed 42 --ham-mel --ham-nv 500 \
  --output models/candidates/finetune-convnext-ham-mel-v1
venv/bin/python scripts/eval_melanoma_ddi.py --checkpoint models/candidates/finetune-convnext-ham-mel-v1/best.pt
```

## Melanoma safety rule in the app (`melanoma-check-v1`)

Code: `backend/app/recommendation/safety.py`; UI: `frontend/src/components/SafetyAlert.jsx`.

Because the classifier misses most clinical melanomas, every result runs a two-part safety rule:

1. **Model trigger.** The alert fires if the "Melanoma Skin Cancer Nevi and Moles" class is ranked in the top 3, or if its score is at least 10%. It uses every class score, not only the displayed top 3. When it fires, the results page shows a red "Have this spot checked for skin cancer" banner above the predictions and hides the medicine examples.
2. **Warning signs the user ticks.** These are always shown: new spot, changing, ABCD, itching/bleeding, ugly duckling, and nail/palm/sole/mouth spots (relevant for darker skin). Ticking any one gives the same alert. The answers stay in the browser and go into the saved report only.

Settings were chosen on the Dermnet **validation** split. They were then checked once on DDI with the active model (`head-refit`):

| Rule | Val melanoma class (5) | Val other (450) | DDI melanoma (21) | DDI moles (141) | DDI other (494) |
|---|---:|---:|---:|---:|---:|
| Top-1 only (old behaviour) | 4 | 1 | 0 | 2 | 2 |
| **Top-3 or score ≥ 10% (v1)** | 4 | 4 | **2** | 6 | 11 (2%) |
| Score ≥ 2% | 4 | 8 | 3 | 10 | 17 |

On clinical photos, no score threshold catches many melanomas. That is why the warning-sign checklist is always shown and the alert text never says a spot is safe. The fine-tuned candidate gives similar numbers under the top-3 rule: 2/21 DDI melanomas, with 20/494 false alarms.

Previously saved analyses only stored the top 3, so their alert is rebuilt from those scores. New analyses store the alert built from all class scores.

## Bigger backbones, five-model ensemble and "likely / not sure" answers

Two more fine-tuning runs were trained on the same split with the same recipe: ConvNeXt-Small (`convnext_small.in12k_ft_in1k`) and ConvNeXt-Base (`convnext_base.fb_in22k_ft_in1k`).

| Model | Validation acc | Test acc | Test macro F1 |
|---|---:|---:|---:|
| Active legacy model (`head-refit`) | — | 51.2% | 0.331 |
| ConvNeXt-Tiny, three seeds (mean) | 73.0% | 67.9% | 0.420 |
| ConvNeXt-Small | 75.2% | 69.5% | 0.446 |
| ConvNeXt-Base | 71.9% | 67.0% | 0.456 |
| **Ensemble of all five** (`models/candidates/ensemble-v1/ensemble.json`) | **78.2%** | **74.2%** | **0.530** |

For the ensemble, the right answer is in the top 3 for 86.5% of test photos, and it gets 2 of 5 Dermnet test melanomas right (single runs got 0–2).

**Choosing the ensemble.** All 31 subsets were compared on validation. The best ones were within about 2 points of each other, which is inside the noise for 455 images, so all five members are used rather than the luckiest subset. The test set was scored once, after the choice.

**Tested confidence level** (`scripts/calibrate_confidence.py`, threshold chosen on validation):

| | Score threshold | Photos answered "likely" | Accuracy on those |
|---|---:|---:|---:|
| Validation | 42.4% | 70.3% | 90.3% |
| **Test (scored once)** | 42.4% | **60.7%** | **90.8%** |

All other photos are shown as "Not sure", with the model's guesses still listed.

**Melanoma safety rule with the ensemble.** It flags 5/5 validation melanoma-class images, with 10/450 false alarms. On DDI it flags 3/21 melanomas (light / medium / dark skin: 1 / 0 / 2), 9/141 moles and 14/494 other conditions. The warning-sign checklist stays essential.

**Speed (Apple MPS).** A prediction takes about 0.07 s and Grad-CAM about 1.4 s.

### Reproducing on another machine

Weights are not in git. Train the five members, then calibrate:

```bash
for s in 42 7 123; do venv/bin/python scripts/finetune_classifier.py --seed $s \
  --output models/candidates/finetune-convnext-v1$([ $s = 42 ] || echo -seed$s); done
venv/bin/python scripts/finetune_classifier.py --backbone convnext_small.in12k_ft_in1k --output models/candidates/finetune-convnext-small-v1
venv/bin/python scripts/finetune_classifier.py --backbone convnext_base.fb_in22k_ft_in1k --output models/candidates/finetune-convnext-base-v1
# write models/candidates/ensemble-v1/ensemble.json (format research-ensemble-v1, member paths), then:
venv/bin/python scripts/calibrate_confidence.py --checkpoint models/candidates/ensemble-v1/ensemble.json
# .env: MODEL_PATH=models/candidates/ensemble-v1/ensemble.json
```

Retrained weights produce a new hash, so `confidence.json` must be regenerated. A stale file is ignored and every result then shows as "Unconfirmed".

**Known weak spots.** Eczema and atopic dermatitis are often confused with each other: they are largely the same condition but separate classes. The grab-bag classes ("Systemic Disease", "Exanthems and Drug Eruptions") are also weak, and so are clinical melanomas.

## Fitzpatrick17k, DINOv2 and the current default ensemble — December 19, 2026

**Result.** The app now runs `models/candidates/ensemble-fitz-v1/ensemble.json`: ConvNeXt-Tiny and DINOv2-Base, both fine-tuned on Dermnet + Fitzpatrick17k, averaged. On Dermnet it matches the old five-model ensemble (73.5% vs 74.2%). On photos from other sources it is far better: 72.4% vs 22.3% on the Fitzpatrick17k test split, and it finds 18 of 21 DDI melanomas instead of 3.

### Why the old ensemble had to change

The old five-model ensemble scored 74.2% on the Dermnet test split but only **22.3% on Fitzpatrick17k** (I–II 22.1%, III–IV 22.2%, V–VI 22.5%). It had learned Dermnet's photo style, not skin disease in general. More varied training data was the fix; a bigger model of the same kind was not (ConvNeXt Tiny/Small/Base were within 3 points of each other).

### Fitzpatrick17k preparation (`scripts/prepare_fitzpatrick.py`)

- 89 of the 114 Fitzpatrick17k disease names are mapped to 15 of our 19 classes (`LABEL_MAP` in the script). Each disease goes to the class where our Dermnet folders already file it. Names that don't clearly belong to one class (infestations, genodermatoses, lymphoma, bullous disease) are left out, not guessed. **The mapping needs clinician review.**
- 11 images marked "wrongly labelled" by the dataset's own review are dropped.
- Duplicates are found with a 256-bit perceptual hash (dHash). Checked by eye: every pair within 13 bits was the same photo, the first different photos appeared at 16, so the cut-off is 14. A 64-bit hash was too coarse (unrelated photos at 3–4 bits).
- 134 Fitzpatrick17k images that copy a Dermnet image are dropped, so no Dermnet validation or test photo leaks into training. Near-copies inside Fitzpatrick17k stay in one split; 4 copies with conflicting labels are dropped.
- Split 70/15/15 by group, balanced by class and skin type: **7,579 train · 1,622 validation · 1,590 test**.

Training adds the Fitzpatrick17k train split to the Dermnet train split (9,396 images). The Dermnet and Fitzpatrick17k validation splits are combined for choosing the epoch. Both test splits are scored once, after selection.

### Choosing a backbone (`scripts/compare_backbones.py`)

Frozen features plus a logistic-regression head, same images for every backbone. "Cross-source" trains on one dataset and tests on the other.

| Backbone | Dermnet test | Fitz test | Fitz V–VI | Cross: Dermnet→Fitz | Cross: Fitz→Dermnet | Weights licence |
|---|---:|---:|---:|---:|---:|---|
| ConvNeXt-Tiny (previous) | 45.6% | 45.9% | 51.7% | 17.2% | 24.5% | Apache-2.0 |
| ConvNeXt V2 Tiny | 47.4% | 47.7% | 57.4% | 16.2% | 30.0% | CC-BY-NC-4.0 |
| ConvNeXt V2 Base | 52.0% | 53.4% | 62.7% | 19.3% | 31.3% | CC-BY-NC-4.0 |
| DINOv2 Small | 43.1% | 43.6% | 51.7% | 14.2% | 41.4% | Apache-2.0 |
| **DINOv2 Base** | 49.1% | 50.7% | 56.9% | 17.2% | **43.3%** | **Apache-2.0** |
| EVA-02 Base | 45.3% | 49.8% | 58.9% | 17.9% | 43.0% | MIT |

ConvNeXt V2 Base scored highest on the in-source tests, but its weights are non-commercial only. DINOv2 Base was chosen: free for any use, and best when tested on a source it never saw.

### Fine-tuning DINOv2

Two settings that work for ConvNeXt broke DINOv2:

1. **Stochastic depth (`--drop-path 0.1`).** In training mode it scrambled DINOv2's class-token features: the same head scored a loss of 3.27 in training mode against 1.78 in evaluation mode, before any update. With it off, both read 1.78.
2. **Starting from a random head.** Large early gradients damaged the pretrained features before the head learned. The fix is linear probe, then fine-tune: `--lp-init` fits the head on frozen features first.

Final recipe: `--lp-init --backbone-lr 1e-5 --head-lr 1e-4 --clip-grad 1.0 --drop-path 0 --grad-checkpointing`, 12 epochs, about 23 minutes per epoch on Apple MPS. The best validation macro F1 (0.651) was at epoch 11.

### Results (test splits scored once)

| | ConvNeXt-Tiny + Fitz | DINOv2-Base + Fitz | **Ensemble of both (default)** | Old five-model ensemble |
|---|---:|---:|---:|---:|
| Dermnet test accuracy (682) | 69.8% | 70.7% | **73.5%** | 74.2% |
| Dermnet test macro F1 | 0.473 | 0.495 | **0.497** | 0.530 |
| Fitzpatrick17k test accuracy (1,590) | 68.6% | 69.9% | **72.4%** | 22.3% |
| Skin type I–II (773) | 60.7% | 64.4% | **65.7%** | 22.1% |
| Skin type III–IV (568) | 75.9% | 74.5% | **78.5%** | 22.2% |
| Skin type V–VI (209) | 78.0% | 77.0% | **79.9%** | 22.5% |

The Fitzpatrick17k test photos come from the same websites as its training photos, so its numbers are likely optimistic. Skin type I–II scores lowest; the class mix differs by skin type, and this has not yet been separated from a true skin-tone effect.

**Tested confidence level** (threshold 42.83%, chosen on the combined validation split):

| | Photos answered "likely" | Accuracy on those |
|---|---:|---:|
| Validation | 64.7% | 90.0% |
| **Test, Dermnet** | **65.8%** | **91.3%** |
| **Test, Fitzpatrick17k** | **66.5%** | **89.4%** |

**Melanoma** (`scripts/eval_melanoma_ddi.py`; the safety rule fires if melanoma is in the top 3 or scores ≥ 10%):

| | Old five-model ensemble | Default ensemble |
|---|---:|---:|
| DDI melanomas, safety alert | 3/21 | **18/21** |
| — skin I–II / III–IV / V–VI | 1/7 · 0/7 · 2/7 | **6/7 · 6/7 · 6/7** |
| DDI melanomas, top answer | 0/21 | 13/21 |
| DDI other conditions, safety alert | 14/494 (3%) | 306/494 (62%) |
| Fitzpatrick17k test melanoma-class photos, safety alert | 40/119 | **108/119** |
| Other test photos (Dermnet + Fitz), safety alert | 41/2,148 (2%) | 86/2,148 (4%) |

DDI is made of close-ups of skin growths that look like moles, so the false-alarm rate there (62%) is a worst case. On ordinary test photos the rule fires on 4% of non-melanoma photos.

**App checks.** All 157 backend tests pass. An end-to-end run on a copy of the database loaded the ensemble ("Ensemble: ConvNeXt-Tiny + DINOv2-Base", calibrated), returned a prediction with the safety alert, and served the Grad-CAM image only through a signed link. Grad-CAM uses the ConvNeXt member (7×7 map); a DINOv2-only model uses the last block's attention input (16×16).

### Reproduce

```bash
venv/bin/python -I scripts/prepare_fitzpatrick.py --source <folder with the Fitzpatrick17k images>
venv/bin/python -I scripts/compare_backbones.py
venv/bin/python -I scripts/finetune_classifier.py --fitz --output models/candidates/finetune-convnext-fitz-v1
venv/bin/python -I scripts/finetune_classifier.py --fitz --backbone vit_base_patch14_dinov2.lvd142m \
  --lp-init --backbone-lr 1e-5 --head-lr 1e-4 --clip-grad 1.0 --grad-checkpointing --epochs 12 \
  --output models/candidates/finetune-dinov2-base-fitz-v1
# models/candidates/ensemble-fitz-v1/ensemble.json lists both best.pt files (ConvNeXt first), then:
venv/bin/python -I scripts/calibrate_confidence.py --checkpoint models/candidates/ensemble-fitz-v1/ensemble.json --fitz
venv/bin/python -I scripts/eval_melanoma_ddi.py --checkpoint models/candidates/ensemble-fitz-v1/ensemble.json
# .env: MODEL_PATH=models/candidates/ensemble-fitz-v1/ensemble.json
```

To roll back, set `MODEL_PATH=models/candidates/ensemble-v1/ensemble.json` and restart.

**Still open.** Clinician review of the label mapping; a test set from a source not used in training (for example SCIN); one or two more members per backbone; recalibrating per skin type.
