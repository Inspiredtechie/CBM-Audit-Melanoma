# Auditor Validation Report

## Validation-only result

Independent re-evaluation of the selected checkpoint used 1,458 validation rows and did not load test labels.

| Metric | Result |
|---|---:|
| Accuracy | 0.753086 |
| Balanced accuracy | 0.772900 |
| Macro-F1 | 0.724657 |
| Weighted-F1 | 0.773781 |
| Melanoma sensitivity | 0.691781 |
| Melanoma specificity | 0.868140 |

## Per-class results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| MEL | 0.368613 | 0.691781 | 0.480952 | 146 |
| NV | 0.957286 | 0.776758 | 0.857625 | 981 |
| BCC | 0.728395 | 0.921875 | 0.813793 | 64 |
| AKIEC | 0.637681 | 0.666667 | 0.651852 | 66 |
| BKL | 0.512077 | 0.619883 | 0.560847 | 171 |
| VASC | 0.933333 | 0.933333 | 0.933333 | 15 |
| DF | 0.750000 | 0.800000 | 0.774194 | 15 |

One-vs-rest AUC: MEL 0.872452, NV 0.942240, BCC 0.994071, AKIEC 0.914239, BKL 0.889143, VASC 0.999908, DF 0.996997.

The melanoma false-negative count was 45. The melanoma false-positive count was 173. The minority VASC and DF results are based on 15 validation samples each and are therefore unstable.

Artifacts:

- `outputs/independent_auditor_phase3/efficientnet_b0_20261122T132840Z_seed43/validation_evaluation/validation_metrics.json`
- `outputs/independent_auditor_phase3/efficientnet_b0_20261122T132840Z_seed43/validation_evaluation/confusion_matrix.png`

These are validation results, not independent test performance.
