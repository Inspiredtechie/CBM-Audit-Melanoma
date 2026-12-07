"""Recompute saved validation and review-flag metrics without retraining."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_research_system_v1 as system


DEFAULT_RUN = (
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


def numeric_indices(path: Path) -> np.ndarray:
    values = pd.read_csv(path, header=None).iloc[:, 0]
    return (
        pd.to_numeric(values, errors="coerce")
        .dropna()
        .astype(np.int64)
        .to_numpy()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--dataset-root", type=Path, default=system.DEFAULT_DATASET_ROOT)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    required = (
        run_dir / "validation_report.json",
        run_dir / "validation_audit_records.json",
        run_dir / "validation_predictions_and_flags.csv",
        PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required validation evidence is missing: {path}")

    report = json.loads(required[0].read_text(encoding="utf-8"))
    records = json.loads(required[1].read_text(encoding="utf-8"))
    table = pd.read_csv(required[2])
    metadata = pd.read_csv(required[3])
    train_indices = numeric_indices(dataset_root / "meta" / "train_indexes.csv")
    valid_indices = numeric_indices(dataset_root / "meta" / "valid_indexes.csv")
    if len(valid_indices) != 203 or len(np.unique(valid_indices)) != 203:
        raise ValueError("The current validation index file is not 203 unique rows.")
    if set(train_indices) & set(valid_indices):
        raise ValueError("Training and validation metadata indices overlap.")
    if len(records) != 203 or len(table) != 203:
        raise ValueError("Saved validation outputs do not contain exactly 203 cases.")
    if metadata["case_num"].duplicated().any():
        raise ValueError("Verified metadata contains duplicate case numbers.")

    record_ids = [
        int(str(record["case_id"]).removeprefix("metadata_row_"))
        for record in records
    ]
    if record_ids != valid_indices.tolist():
        raise ValueError("Saved audit records do not match validation split order.")
    if table["case_id"].tolist() != [record["case_id"] for record in records]:
        raise ValueError("Prediction CSV case order does not match audit records.")
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("Saved validation record IDs are not unique.")
    if not np.array_equal(
        metadata.iloc[valid_indices]["diagnosis_5class"].astype(str).to_numpy(),
        np.asarray([record["true_diagnosis"] for record in records]),
    ):
        raise ValueError("Saved validation truths differ from verified metadata.")

    valid_metadata = metadata.iloc[valid_indices]
    train_metadata = metadata.iloc[train_indices]
    if set(valid_metadata["case_num"]) & set(train_metadata["case_num"]):
        raise ValueError("A case number overlaps the training and validation partitions.")
    if valid_metadata["image_path"].isna().any():
        raise ValueError("A validation dermoscopic image path is missing.")
    image_paths = [Path(path) for path in valid_metadata["image_path"]]
    if not all(path.is_file() for path in image_paths):
        raise FileNotFoundError("One or more validation dermoscopic images are unavailable.")
    if len({path.resolve() for path in image_paths}) != len(image_paths):
        raise ValueError("Validation dermoscopic image paths are not unique.")

    truths = []
    cbm_predictions = []
    auditor_predictions = []
    baseline_predictions = []
    review_flags = []
    correct_flagged = 0
    for position, record in enumerate(records):
        truth = record["true_diagnosis"]
        row_truth = system.CLASS_NAMES.index(truth)
        truths.append(row_truth)
        predictions = {}
        for model_key, table_key in (
            ("cbm", "cbm"),
            ("independent_auditor", "auditor"),
            ("baseline_comparator", "baseline"),
        ):
            probabilities = record[model_key]["probabilities"]
            if list(probabilities) != system.CLASS_NAMES:
                raise ValueError(f"{model_key} class order differs from the frozen order.")
            vector = np.asarray(
                [probabilities[name] for name in system.CLASS_NAMES], dtype=np.float64
            )
            if (
                not np.isfinite(vector).all()
                or not np.isclose(vector.sum(), 1.0, atol=1e-5)
                or np.any(vector < 0)
                or np.any(vector > 1)
            ):
                raise ValueError(f"{model_key} has an invalid probability vector.")
            prediction = system.CLASS_NAMES[int(vector.argmax())]
            if prediction != record[model_key]["predicted_class"]:
                raise ValueError(f"{model_key} prediction disagrees with its probabilities.")
            if record_ids[position] != int(record["case_id"].split("_")[-1]):
                raise ValueError("A model output is not mapped to its case index.")
            csv_probability_columns = {
                "cbm": "cbm",
                "independent_auditor": "auditor",
                "baseline_comparator": "baseline",
            }
            csv_model = csv_probability_columns[model_key]
            for name, value in zip(system.CLASS_NAMES, vector):
                column = f"{csv_model}_probability_{name}"
                if abs(float(table.loc[position, column]) - float(value)) > 1e-6:
                    raise ValueError(f"CSV/JSON probability mismatch: {column}.")
            predictions[table_key] = prediction
        if record["true_diagnosis"] != table.loc[position, "true_diagnosis"]:
            raise ValueError("Prediction CSV diagnosis label does not match JSON.")
        cbm_predictions.append(system.CLASS_NAMES.index(predictions["cbm"]))
        auditor_predictions.append(
            system.CLASS_NAMES.index(predictions["auditor"])
        )
        baseline_predictions.append(
            system.CLASS_NAMES.index(predictions["baseline"])
        )
        flags = record.get("flags", [])
        flagged = any(flag["code"] in REVIEW_FLAG_CODES for flag in flags)
        review_flags.append(flagged)
        if flagged and predictions["cbm"] == truth:
            correct_flagged += 1
        if bool(table.loc[position, "cbm_auditor_agree"]) != (
            predictions["cbm"] == predictions["auditor"]
        ):
            raise ValueError("Prediction CSV agreement flag disagrees with JSON.")

    summary = system.summarize_disagreement_detection(
        np.asarray(truths),
        np.asarray(cbm_predictions),
        np.asarray(auditor_predictions),
        review_flags=np.asarray(review_flags),
    )
    flagged_count = summary["review_flagged_case_count"]
    summary["flagged_cases_where_cbm_was_correct"] = correct_flagged
    summary["flagged_cases_where_cbm_was_wrong"] = flagged_count - correct_flagged
    summary["fraction_of_flagged_cases_where_cbm_was_correct"] = (
        correct_flagged / flagged_count if flagged_count else None
    )
    summary["fraction_of_flagged_cases_where_cbm_was_wrong"] = (
        (flagged_count - correct_flagged) / flagged_count if flagged_count else None
    )
    summary["provenance_checks"] = {
        "validation_case_count": len(records),
        "unique_metadata_indices": len(set(record_ids)),
        "all_records_match_validation_indices_in_order": True,
        "all_labels_match_verified_metadata": True,
        "all_validation_dermoscopic_images_exist": True,
        "unique_validation_dermoscopic_images": len(set(image_paths)),
        "train_validation_case_number_overlap": 0,
        "excluded_or_invalid_saved_cases": 0,
        "all_three_models_have_complete_probabilities_for_all_cases": True,
        "class_order": system.CLASS_NAMES,
        "metric_scope": (
            "Selection-conditioned validation results; no test split read by this audit."
        ),
    }
    summary["melanoma_subgroup"] = {}
    labels_array = np.asarray(truths)
    cbm_array = np.asarray(cbm_predictions)
    auditor_array = np.asarray(auditor_predictions)
    flagged_array = np.asarray(review_flags)
    melanoma_id = system.CLASS_NAMES.index("Melanoma")
    melanoma_mask = labels_array == melanoma_id
    for subset_name, subset_mask in (
        ("all_melanoma", melanoma_mask),
        ("auditor_agrees", melanoma_mask & (cbm_array == auditor_array)),
        ("auditor_disagrees", melanoma_mask & (cbm_array != auditor_array)),
        ("combined_review_flag", melanoma_mask & flagged_array),
    ):
        count = int(subset_mask.sum())
        correct = int(np.sum(subset_mask & (cbm_array == labels_array)))
        summary["melanoma_subgroup"][subset_name] = {
            "case_count": count,
            "cbm_correct_count": correct,
            "cbm_accuracy": correct / count if count else None,
            "cbm_melanoma_recall_count": int(
                np.sum(subset_mask & (cbm_array == melanoma_id))
            ),
        }

    expected_cases = report["protocol"]["validation_cases"]
    if expected_cases != len(records):
        raise ValueError("Saved report validation case count differs from case records.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
