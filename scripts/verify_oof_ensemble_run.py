"""Verify a saved cross-fitted CBM run without fitting or loading test data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import run_research_system_v1 as system

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "research_system_v1"
    / "run_20261025T102137_137403Z_oof_ensemble_v2"
)
CORE_REVIEW_FLAGS = {
    "model_disagreement",
    "low_cbm_confidence",
    "low_auditor_confidence",
    "low_concept_confidence",
}


def read_numeric_indices(path: Path) -> np.ndarray:
    values = pd.read_csv(path, header=None).iloc[:, 0]
    return (
        pd.to_numeric(values, errors="coerce")
        .dropna()
        .astype(np.int64)
        .to_numpy()
    )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def metrics_for_records(records: list[dict], model_name: str) -> dict:
    truth = np.asarray(
        [system.CLASS_NAMES.index(record["true_diagnosis"]) for record in records]
    )
    probabilities = np.asarray(
        [
            [
                record[model_name]["probabilities"][class_name]
                for class_name in system.CLASS_NAMES
            ]
            for record in records
        ],
        dtype=np.float64,
    )
    require(np.isfinite(probabilities).all(), f"{model_name} has non-finite probabilities.")
    require(np.all(probabilities >= 0) and np.all(probabilities <= 1),
            f"{model_name} has out-of-range probabilities.")
    require(
        np.allclose(probabilities.sum(axis=1), 1, atol=1e-5),
        f"{model_name} has a probability vector that does not sum to 1.",
    )
    predictions = probabilities.argmax(axis=1)
    saved_predictions = [
        system.CLASS_NAMES.index(record[model_name]["predicted_class"])
        for record in records
    ]
    require(
        np.array_equal(predictions, saved_predictions),
        f"{model_name} predictions do not match probability argmax.",
    )
    return {
        "sample_count": int(len(records)),
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(
            f1_score(
                truth,
                predictions,
                labels=np.arange(len(system.CLASS_NAMES)),
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            truth, predictions, labels=np.arange(len(system.CLASS_NAMES))
        ).tolist(),
        "class_order": system.CLASS_NAMES,
        "melanoma_recall": float(
            np.sum((truth == system.CLASS_NAMES.index("Melanoma")) & (predictions == system.CLASS_NAMES.index("Melanoma")))
            / max(1, np.sum(truth == system.CLASS_NAMES.index("Melanoma")))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--dataset-root", type=Path, default=system.DEFAULT_DATASET_ROOT)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    dataset_root = args.dataset_root.resolve()

    config = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    report = json.loads((run_dir / "validation_report.json").read_text(encoding="utf-8"))
    head = system.torch.load(
        run_dir / "aligned_diagnosis_head.pth", map_location="cpu", weights_only=True
    )
    metadata = pd.read_csv(PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv")
    require(
        config.get("deployment_mode") == "cross_fitted_fold_ensemble",
        "Run configuration is not a cross-fitted fold ensemble.",
    )
    require(
        report["protocol"]["test_data_accessed"] is False
        and config["historical_test_data_accessed"] is False,
        "Candidate run does not declare a train/validation-only boundary.",
    )
    require(config["diagnosis_order"] == system.CLASS_NAMES, "Diagnosis order changed.")
    require(config["concept_order"] == system.CONCEPTS, "Concept order changed.")

    train_indices = read_numeric_indices(dataset_root / "meta" / "train_indexes.csv")
    valid_indices = read_numeric_indices(dataset_root / "meta" / "valid_indexes.csv")
    train_set, valid_set = set(train_indices), set(valid_indices)
    require(not train_set & valid_set, "Train/validation metadata indices overlap.")
    require(
        config["training_metadata_indices"] == train_indices.tolist(),
        "Saved training metadata indices differ from the current train split.",
    )
    require(
        config["validation_metadata_indices"] == valid_indices.tolist(),
        "Saved validation metadata indices differ from the current validation split.",
    )
    train_frame = metadata.iloc[train_indices]
    valid_frame = metadata.iloc[valid_indices]
    require(
        not set(train_frame["case_num"]) & set(valid_frame["case_num"]),
        "A case number overlaps train and validation.",
    )

    assignment = pd.read_csv(run_dir / "fold_assignments.csv")
    manifest = pd.read_csv(run_dir / "training_case_manifest.csv")
    require(
        assignment["metadata_index"].tolist() == train_indices.tolist(),
        "Fold assignment rows do not match training split order.",
    )
    require(
        assignment["metadata_index"].tolist() == manifest["metadata_index"].tolist()
        and assignment["fold"].tolist() == manifest["fold"].tolist(),
        "Fold assignment and training manifest differ.",
    )
    require(
        set(assignment["metadata_index"]) == train_set,
        "Fold assignment does not cover all training metadata rows.",
    )
    require(
        assignment["oof_assignment_count"].eq(1).all(),
        "A training case does not have exactly one OOF assignment.",
    )
    require(
        np.array_equal(
            assignment["case_num"].to_numpy(),
            train_frame["case_num"].to_numpy(),
        ),
        "Fold assignment case numbers do not match verified metadata.",
    )
    fold_values = sorted(assignment["fold"].unique().tolist())
    require(fold_values == list(range(1, 6)), "Expected five non-empty fold IDs.")

    fold_hashes = []
    fold_assignment_counts = {}
    validation_group_set = set(valid_frame["case_num"])
    for fold in fold_values:
        log_path = run_dir / "concept_folds" / f"fold_{fold}_log.json"
        log = json.loads(log_path.read_text(encoding="utf-8"))
        heldout = set(log["heldout_metadata_indices"])
        fold_train = set(log["train_metadata_indices"])
        expected_heldout = set(
            assignment.loc[assignment["fold"] == fold, "metadata_index"]
        )
        require(heldout == expected_heldout, f"Fold {fold} held-out rows mismatch.")
        require(fold_train | heldout == train_set, f"Fold {fold} omits training rows.")
        require(not fold_train & heldout, f"Fold {fold} trains on its held-out rows.")
        require(not fold_train & valid_set, f"Fold {fold} includes validation rows.")
        heldout_groups = set(log["heldout_case_numbers"])
        train_groups = set(log["train_case_numbers"])
        require(not heldout_groups & train_groups, f"Case leakage in fold {fold}.")
        require(not train_groups & validation_group_set, f"Validation case leakage in fold {fold}.")
        checkpoint_path = run_dir / "concept_folds" / f"concept_fold_{fold}.pth"
        actual_hash = system.sha256_file(checkpoint_path)
        require(
            actual_hash == log["checkpoint_sha256"],
            f"Fold {fold} checkpoint hash does not match its log.",
        )
        config_entry = next(
            entry for entry in config["concept_fold_checkpoints"] if entry["fold"] == fold
        )
        require(config_entry["sha256"] == actual_hash, f"Fold {fold} config hash mismatch.")
        fold_hashes.append(actual_hash)
        fold_assignment_counts[str(fold)] = {
            "train_rows": len(fold_train),
            "heldout_rows": len(heldout),
            "case_groups_disjoint": True,
            "validation_rows_excluded": True,
        }
    require(
        head["concept_fold_checkpoint_hashes"] == fold_hashes,
        "Diagnosis head does not reference the saved fold checkpoint hashes.",
    )

    with np.load(run_dir / "train_validation_features.npz", allow_pickle=False) as archive:
        diagnosis_to_index = {
            name: int(class_index)
            for class_index, name in config["class_mappings"]["diagnosis"].items()
        }
        expected_train_labels = np.asarray(
            [
                diagnosis_to_index[name]
                for name in train_frame["diagnosis_5class"].astype(str)
            ],
            dtype=np.int64,
        )
        expected_valid_labels = np.asarray(
            [
                diagnosis_to_index[name]
                for name in valid_frame["diagnosis_5class"].astype(str)
            ],
            dtype=np.int64,
        )
        require(list(archive["concepts"]) == system.CONCEPTS, "Feature archive concept order changed.")
        require(archive["features"].shape == (len(train_indices), 19), "OOF training features have an invalid shape.")
        require(
            archive["valid_fold_features"].shape == (5, len(valid_indices), 19),
            "Validation fold-feature tensor has an invalid shape.",
        )
        require(
            np.array_equal(archive["train_labels"], expected_train_labels),
            "Feature archive training labels differ from verified metadata.",
        )
        require(
            np.array_equal(archive["valid_labels"], expected_valid_labels),
            "Feature archive validation labels differ from verified metadata.",
        )
        require(
            np.array_equal(archive["train_metadata_indices"], train_indices),
            "Feature archive training row order changed.",
        )
        require(
            np.array_equal(archive["valid_metadata_indices"], valid_indices),
            "Feature archive validation row order changed.",
        )
        require(
            np.array_equal(archive["fold_assignments"], assignment["fold"].to_numpy()),
            "Feature archive fold assignments differ from the manifest.",
        )
        fold_features = archive["valid_fold_features"].copy()
        train_features = archive["features"].copy()
    require(np.isfinite(train_features).all(), "OOF training features contain non-finite values.")
    require(np.isfinite(fold_features).all(), "Validation fold features contain non-finite values.")
    offset = 0
    for concept in system.CONCEPTS:
        width = report["protocol"]["concept_dimensions"][concept]
        require(
            np.allclose(
                train_features[:, offset : offset + width].sum(axis=1),
                1,
                atol=1e-5,
            ),
            f"OOF concept block is not normalized: {concept}.",
        )
        offset += width

    records = json.loads(
        (run_dir / "validation_audit_records.json").read_text(encoding="utf-8")
    )
    original_run = (
        PROJECT_ROOT
        / "outputs"
        / "research_system_v1"
        / "run_20261024T200115_309824Z"
    )
    original_records = json.loads(
        (original_run / "validation_audit_records.json").read_text(encoding="utf-8")
    )
    expected_ids = [f"metadata_row_{index}" for index in valid_indices]
    require(
        [row["case_id"] for row in records] == expected_ids,
        "Candidate validation records do not match validation split order.",
    )
    require(
        [row["case_id"] for row in original_records] == expected_ids,
        "Original v1 validation records do not match the same split order.",
    )
    require(
        [row["true_diagnosis"] for row in records]
        == [row["true_diagnosis"] for row in original_records]
        == valid_frame["diagnosis_5class"].astype(str).tolist(),
        "Candidate validation labels differ from the v1 run or verified metadata.",
    )
    require(
        all(
            Path(image_path).is_file()
            for image_path in valid_frame["image_path"].tolist()
        ),
        "At least one validation dermoscopic image is missing.",
    )
    original_report = json.loads(
        (original_run / "validation_report.json").read_text(encoding="utf-8")
    )
    metric_sources = {
        "cross_fitted_fold_ensemble_cbm_v2": (
            records,
            "cbm",
            report["diagnosis_validation_metrics"].get(
                "cross_fitted_fold_ensemble_cbm_v2",
                report["diagnosis_validation_metrics"].get("feature_aligned_cbm_v1"),
            ),
        ),
        "feature_aligned_cbm_v1": (
            original_records,
            "cbm",
            original_report["diagnosis_validation_metrics"]["feature_aligned_cbm_v1"],
        ),
        "image_only_resnet18_baseline": (
            records,
            "baseline_comparator",
            report["diagnosis_validation_metrics"]["image_only_resnet18_baseline"],
        ),
        "independent_efficientnet_b0_auditor": (
            records,
            "independent_auditor",
            report["diagnosis_validation_metrics"][
                "independent_efficientnet_b0_auditor"
            ],
        ),
    }
    independently_recomputed = {}
    for report_key, (source_records, record_key, saved) in metric_sources.items():
        metric = metrics_for_records(source_records, record_key)
        require(saved is not None, f"Saved metric table is missing {report_key}.")
        require(abs(metric["accuracy"] - saved["accuracy"]) < 1e-10,
                f"Saved {report_key} accuracy does not match the case records.")
        require(abs(metric["macro_f1"] - saved["macro_f1"]) < 1e-10,
                f"Saved {report_key} macro-F1 does not match the case records.")
        require(metric["confusion_matrix"] == saved["confusion_matrix"],
                f"Saved {report_key} confusion matrix does not match case records.")
        independently_recomputed[report_key] = metric

    require(
        np.allclose(
            [
                records[i]["baseline_comparator"]["probabilities"][name]
                for i in range(len(records))
                for name in system.CLASS_NAMES
            ],
            [
                original_records[i]["baseline_comparator"]["probabilities"][name]
                for i in range(len(records))
                for name in system.CLASS_NAMES
            ],
            atol=1e-7,
        ),
        "Frozen ResNet baseline validation probabilities differ from v1.",
    )
    require(
        np.allclose(
            [
                records[i]["independent_auditor"]["probabilities"][name]
                for i in range(len(records))
                for name in system.CLASS_NAMES
            ],
            [
                original_records[i]["independent_auditor"]["probabilities"][name]
                for i in range(len(records))
                for name in system.CLASS_NAMES
            ],
            atol=1e-7,
        ),
        "Frozen auditor validation probabilities differ from v1.",
    )

    truth = np.asarray(
        [system.CLASS_NAMES.index(row["true_diagnosis"]) for row in records]
    )
    cbm_predictions = np.asarray(
        [system.CLASS_NAMES.index(row["cbm"]["predicted_class"]) for row in records]
    )
    auditor_predictions = np.asarray(
        [
            system.CLASS_NAMES.index(row["independent_auditor"]["predicted_class"])
            for row in records
        ]
    )
    review_flags = np.asarray(
        [
            any(flag["code"] in CORE_REVIEW_FLAGS for flag in row.get("flags", []))
            for row in records
        ],
        dtype=bool,
    )
    review_summary = system.summarize_disagreement_detection(
        truth,
        cbm_predictions,
        auditor_predictions,
        review_flags=review_flags,
    )
    flagged_correct = int(np.sum(review_flags & (cbm_predictions == truth)))
    flagged_wrong = int(np.sum(review_flags & (cbm_predictions != truth)))
    review_summary["flagged_cases_where_cbm_was_correct"] = flagged_correct
    review_summary["flagged_cases_where_cbm_was_wrong"] = flagged_wrong
    melanoma_mask = truth == system.CLASS_NAMES.index("Melanoma")
    melanoma_results = {}
    for name, mask in (
        ("all_melanoma", melanoma_mask),
        ("auditor_agrees", melanoma_mask & (cbm_predictions == auditor_predictions)),
        ("auditor_disagrees", melanoma_mask & (cbm_predictions != auditor_predictions)),
        ("combined_review_flag", melanoma_mask & review_flags),
    ):
        count = int(mask.sum())
        correct = int(np.sum(mask & (cbm_predictions == truth)))
        melanoma_results[name] = {
            "case_count": count,
            "cbm_correct_count": correct,
            "cbm_accuracy": correct / count if count else None,
        }

    print(
        json.dumps(
            {
                "run_id": config["run_id"],
                "device": config["device"],
                "fold_assignments": fold_assignment_counts,
                "fold_checkpoint_hashes_verified": len(fold_hashes),
                "diagnosis_head_fold_hashes_match": True,
                "validation_cases": len(records),
                "validation_ids_labels_images_match_metadata_and_v1": True,
                "test_split_accessed": False,
                "frozen_baseline_and_auditor_outputs_match_v1": True,
                "independently_recomputed_validation_metrics": independently_recomputed,
                "disagreement_and_review_flag_metrics": review_summary,
                "melanoma_validation_subgroups": melanoma_results,
                "feature_compatibility": report["protocol"]["compatibility_assessment"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
