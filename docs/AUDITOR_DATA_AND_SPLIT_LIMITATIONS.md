# Auditor Data and Split Limitations

The existing 10,015-row HAM10000 manifest is preserved. Partition counts are 7,119 train, 1,458 validation, and 1,438 test. No lesion ID crosses partitions.

The test partition is protected and was not loaded during training or benchmark selection.

The Phase 2.2.1 clearance status remains unresolved for:

- 60 very-high-similarity HAM10000/Derm7pt candidate pairs
- 209 unresolved internal similarity pairs
- 121 unresolved different-lesion internal candidates
- exact local dataset acquisition and custodian terms

Therefore this is a provisional-development auditor, not a fully cross-dataset-independent or independently benchmarked model.
