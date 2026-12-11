# Triage status — 2026-12-10

## Application behavior

The product displays possible conditions and uncalibrated class scores again, labelled as experimental model output rather than diagnoses. History, comparisons and exports include unconfirmed model suggestions. Disease-table risk labels remain disabled, and high model scores cannot establish clinical urgency. The large triage banner has been replaced with a compact uncertainty notice. A manually browsed US medicine library provides two sourced OTC label examples with packaging artwork, not automatic medicine selection or prescriptions. Saved historical results receive current guidance without rewriting their stored research predictions. Raw prediction fields remain available in the research API. Grad-CAM is optional research context, not lesion detection.

## Completed experiment

V3 (no class balancing) finished four epochs. Neither v2 nor v3 is promoted. The active research classifier is unchanged.

The original training scripts chose the smallest positive validation score as their threshold. The corrected rule chooses the largest threshold achieving at least 90% empirical sensitivity on HAM validation. Future training scripts use this rule. The audit re-evaluates saved checkpoints only; it does not retrain or correct historical epoch selection. Original evaluation reports and checkpoint thresholds are preserved.

| Saved checkpoint | Corrected threshold | HAM test sensitivity / specificity | DDI sensitivity / specificity |
|---|---:|---:|---:|
| v2 | 0.479124 | 90.3% / 71.7% | 37.4% / 83.9% |
| v3 | 0.066579 | 92.1% / 71.1% | 51.5% / 75.9% |

DDI sensitivity by skin tone:

| Group | v2 | v3 |
|---|---:|---:|
| I-II (light) | 40.8% | 46.9% |
| III-IV (medium) | 39.2% | 59.5% |
| V-VI (dark) | 31.2% | 43.8% |

These clinical-photo sensitivities are insufficient for automated reassurance or urgency decisions. Threshold selection is not probability calibration. HAM is dermoscopy; HAM and DDI labels are dataset proxies, not a validated clinical urgency standard. DDI has been evaluated repeatedly during development and must now be treated as a benchmark, not an untouched final test.

Reproduce: `python scripts/reevaluate_triage.py` (use the project Python environment). Machine-readable results and checkpoint hashes: `outputs/reports/triage_threshold_audit.json`.

## Verification

The preceding backend run passed 109 tests. After restoring condition rankings, all 14 frontend tests and the production build pass. Server-render checks confirm that predictions display and the medicine library starts with no drug selected. Regression coverage includes historical low-risk results, high-confidence results, exports, and validation-only threshold selection. The restarted local app and authenticated history/result endpoints were checked.

## Remaining model work

Use representative clinical photos, independently reviewed task labels and patient-separated evaluation; reserve an untouched clinical test set. Evaluate sensitivity and specificity by skin tone with uncertainty estimates. Calibrate scores on separate validation data only if probability outputs are needed. No new model is activated by this change.
