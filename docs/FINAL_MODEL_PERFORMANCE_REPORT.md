# Final Model Performance Report

## CBM historical evidence

The authoritative CBM evidence remains the existing final and Phase 14 reports. The historical feature-aligned CBM validation accuracy was 0.5714 and macro-F1 0.4259. Historical saved test evidence includes test accuracy 66.08% and test macro-F1 47.19%, but this result is historical and the test independence/case status has not been re-established.

The melanoma validation sensitivity was 0.5574 and specificity 0.8169. Concept and calibration results remain selection-conditioned and were not rerun in Phase 5.

## Auditor

Phase 3 validation-only EfficientNet-B0 evidence:

- Accuracy: 0.753086
- Balanced accuracy: 0.772900
- Macro-F1: 0.724657
- Weighted-F1: 0.773781
- Melanoma sensitivity: 0.691781
- Melanoma specificity: 0.868140

Per-class validation results and the confusion matrix are recorded in `AUDITOR_VALIDATION_REPORT.md`.

## Cross-system

Real Phase 4 controlled smoke evidence demonstrated `both_success` and an actual taxonomy mismatch. No collection of real authorized unlabeled or labelled cases supports aggregate agreement-rate claims.

Synthetic unit tests demonstrate classification logic only and must not be reported as model performance.
