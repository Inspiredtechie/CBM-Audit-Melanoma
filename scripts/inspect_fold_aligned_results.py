
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "fold_aligned_diagnosis"

print("=" * 72)
print("FOLD-ALIGNED DIAGNOSIS EXPERIMENT AUDIT")
print("Validation artifacts only; no model training or test-set access.")
print("=" * 72)


def show_json(path):
    print(f"\n--- {path.relative_to(ROOT)} ---")
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    print(json.dumps(obj, indent=2))
    return obj


config = show_json(OUT / "experiment_config.json")
report = show_json(OUT / "experiment_report.json")

comparison_path = OUT / "validation_comparison.csv"
comparison = pd.read_csv(comparison_path)

print("\n--- VALIDATION COMPARISON CSV ---")
print("Columns:", comparison.columns.tolist())
print(comparison.to_string(index=False))

history_path = OUT / "training_history.csv"
history = pd.read_csv(history_path)

print("\n--- TRAINING HISTORY ---")
print("Columns:", history.columns.tolist())
print("Rows:", len(history))
print(history.tail(10).to_string(index=False))

print("\n--- PER-FOLD CLASSIFICATION REPORTS ---")

fold_reports = []

for fold in range(1, 6):
    fold_dir = OUT / f"fold_{fold}"
    report_path = fold_dir / "classification_report.json"
    cm_path = fold_dir / "confusion_matrix.csv"
    pred_path = fold_dir / "validation_predictions.csv"

    with report_path.open("r", encoding="utf-8") as f:
        fold_report = json.load(f)

    print(f"\nFold {fold} classification report:")
    print(json.dumps(fold_report, indent=2))
    fold_reports.append(fold_report)

    print(f"Fold {fold} confusion matrix:")
    print(pd.read_csv(cm_path).to_string(index=False))

    pred = pd.read_csv(pred_path)
    print(f"Fold {fold} prediction rows: {len(pred)}")
    print("Prediction columns:", pred.columns.tolist())

    # Check common prediction/label columns when available.
    label_candidates = [
        c for c in pred.columns
        if c.lower() in {"true_label", "true_class", "y_true", "label", "target"}
    ]
    pred_candidates = [
        c for c in pred.columns
        if c.lower() in {
            "predicted_label", "predicted_class", "y_pred", "prediction"
        }
    ]

    if label_candidates and pred_candidates:
        y_true = pred[label_candidates[0]]
        y_pred = pred[pred_candidates[0]]
        print("Missing true labels:", int(y_true.isna().sum()))
        print("Missing predictions:", int(y_pred.isna().sum()))
        print("Distinct true labels:", y_true.nunique())
        print("Distinct predicted labels:", y_pred.nunique())

print("\n--- VALIDATION FEATURE ARCHIVES ---")

for fold in range(1, 6):
    path = OUT / f"validation_features_fold_{fold}.npz"

    with np.load(path, allow_pickle=False) as data:
        print(f"\nFold {fold}:")
        for key in data.files:
            arr = data[key]
            print(
                f"  {key}: shape={arr.shape}, dtype={arr.dtype}, "
                f"finite={bool(np.isfinite(arr).all()) if np.issubdtype(arr.dtype, np.number) else 'n/a'}"
            )

print("\n--- AUDIT COMPLETE ---")
print("Please review the configuration and report for any test-set references.")
