"""Enrich saved candidate reports with frozen v1 comparisons and review flags."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "research_system_v1"
    / "run_20261025T102137_137403Z_oof_ensemble_v2"
)
ORIGINAL_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "research_system_v1"
    / "run_20261024T200115_309824Z"
)
REVIEW_FLAG_CODES = {
    "model_disagreement",
    "low_cbm_confidence",
    "low_auditor_confidence",
    "low_concept_confidence",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config_path = run_dir / "experiment_config.json"
    report_path = run_dir / "validation_report.json"
    records_path = run_dir / "validation_audit_records.json"
    table_path = run_dir / "validation_predictions_and_flags.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = json.loads(records_path.read_text(encoding="utf-8"))
    table = pd.read_csv(table_path)
    original_report = json.loads(
        (ORIGINAL_RUN / "validation_report.json").read_text(encoding="utf-8")
    )
    if config.get("deployment_mode") != "cross_fitted_fold_ensemble":
        raise ValueError("Refusing to finalize a run that is not a cross-fitted ensemble.")
    if report["protocol"].get("training_features_are_in_sample") is not False:
        raise ValueError("Refusing to finalize a report without the OOF protocol marker.")
    if len(records) != len(table) or table["case_id"].tolist() != [
        row["case_id"] for row in records
    ]:
        raise ValueError("Prediction CSV and saved audit record IDs do not match.")

    metrics = report["diagnosis_validation_metrics"]
    candidate_metrics = metrics.pop("feature_aligned_cbm_v1", None)
    if candidate_metrics is None:
        candidate_metrics = metrics.get("cross_fitted_fold_ensemble_cbm_v2")
    if candidate_metrics is None:
        raise ValueError("Candidate CBM validation metrics are missing.")
    metrics["cross_fitted_fold_ensemble_cbm_v2"] = candidate_metrics
    metrics["feature_aligned_cbm_v1"] = original_report[
        "diagnosis_validation_metrics"
    ]["feature_aligned_cbm_v1"]

    audit = report["auditor_comparison"]
    audit["cbm_and_auditor_both_correct_count"] = int(
        sum(
            bool(row["agreement"]["cbm_correct"])
            and bool(row["agreement"]["auditor_correct"])
            for row in records
        )
    )
    audit["cbm_and_auditor_both_wrong_count"] = int(
        sum(
            not bool(row["agreement"]["cbm_correct"])
            and not bool(row["agreement"]["auditor_correct"])
            for row in records
        )
    )
    report["protocol"]["deployment_mode"] = config["deployment_mode"]
    report["report_enrichment"] = (
        "Candidate model metrics were retained unchanged. The preserved v1 CBM "
        "metric table and joint auditor correctness counts were added from the "
        "original saved v1 report and candidate case-level validation records; "
        "no model inference, training, or threshold selection was performed."
    )

    table["review_flagged"] = [
        any(flag["code"] in REVIEW_FLAG_CODES for flag in row.get("flags", []))
        for row in records
    ]
    table["review_flag_codes"] = [
        json.dumps([flag["code"] for flag in row.get("flags", [])])
        for row in records
    ]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    table.to_csv(table_path, index=False)
    print(
        json.dumps(
            {
                "run_id": config["run_id"],
                "candidate_metrics_preserved": True,
                "original_v1_metrics_included": True,
                "case_record_count": len(records),
                "review_flag_csv_columns": ["review_flagged", "review_flag_codes"],
                "training_or_inference_performed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
