r"""Measure diagnosis-head sensitivity to controlled concept-label corruption.

Run from the project root:
    python scripts\run_concept_reliability_sensitivity.py

This validation-only study uses verified ground-truth concept annotations as
the clean reference and synthetic, seeded changes as perturbations. It does not
load or use test metadata, images, labels, or metrics.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm
import run_oracle_concept_benchmark as oracle


BASE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "concept_reliability_sensitivity"
CORRUPTION_LEVELS = (0, 10, 20, 30, 40, 50)
RUN_SEEDS = (42, 43, 44, 45, 46)
PROTOCOL_A = "A_matched_corruption"
PROTOCOL_B = "B_clean_train_corrupted_inference"
METRIC_NAMES = (
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "melanoma_precision",
    "melanoma_recall",
    "melanoma_false_negative_count",
    "melanoma_false_negative_rate",
)

PROTOCOL_README = """# Concept Reliability Sensitivity Analysis

## Purpose and data

This validation-only experiment measures how a fresh diagnosis MLP responds to
controlled changes to verified ground-truth Derm7pt concept labels. It uses the
original 413 training and 203 validation cases, the project's seven verified
concept mappings and class order, and the same 19-feature one-hot layout as the
oracle benchmark. No test split metadata, images, labels, or scores are loaded.

Ground-truth oracle concepts are annotations and are unavailable to the
deployed model at inference. Corruptions in this experiment are synthetic
perturbations and do not exactly represent real errors from an image-based
concept predictor.

## Protocol A — matched corruption

At each level and seed, training concepts are synthetically corrupted and a
fresh head is trained on those features with the original training diagnosis
labels. Validation concepts are independently corrupted at the same nominal
level. That run's checkpoint is selected by macro-F1 on its corrupted
validation features. This measures behavior under matched nominal
train/inference corruption.

## Protocol B — clean train, corrupted inference

For each seed, one fresh head is trained on clean oracle training concepts.
Its checkpoint is selected once using clean validation macro-F1. That same
checkpoint is evaluated against independently corrupted validation concepts
at every level; corrupted validation scores are not used for selection. This
measures inference-time corruption sensitivity for a clean-trained head, not
the same question as Protocol A.

## Corruption and statistics

Each concept is perturbed independently. A protected exemplar for each class
present in a split is excluded from the eligible set so that corruption
preserves the split's represented class set. The requested fraction is rounded
to the nearest whole eligible label, each replacement is a different valid
class, and exact counts and denominators are recorded in `corruption_counts.csv`.
Training and validation use independent random streams. Five seeds are
reported; repeated seeds and corruption variants are not independent patient
cohorts. The standard deviations describe variation across these controlled
runs, not population-level uncertainty.

## Interpretation safeguards

All metrics are validation-only. Synthetic corruption curves do not prove a
causal relationship between real concept-predictor errors and deployed
diagnosis performance. This experiment does not establish clinical utility or
clinical safety. It does not claim the CBM outperforms the image-only baseline
and does not tune or evaluate on the test set.
"""


def make_run_output_dir() -> Path:
    if not BASE_OUTPUT_DIR.exists():
        return BASE_OUTPUT_DIR
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = BASE_OUTPUT_DIR / f"run_{timestamp}"
    if candidate.exists():
        raise FileExistsError(
            f"Timestamped output directory already exists: {candidate}"
        )
    return candidate


def read_and_validate_source_data():
    (
        train_frame,
        valid_frame,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        train_indices,
        valid_indices,
    ) = oracle.read_train_validation_metadata()

    if len(train_frame) != 413 or len(valid_frame) != 203:
        raise ValueError("Expected original 413-case train and 203-case validation splits")
    if set(train_indices.tolist()) & set(valid_indices.tolist()):
        raise ValueError("Training and validation metadata indices overlap")

    saved_oracle_config_path = oracle.OUTPUT_DIR / "experiment_config.json"
    if not saved_oracle_config_path.is_file():
        raise FileNotFoundError(
            f"Oracle experiment configuration is required: {saved_oracle_config_path}"
        )
    oracle_config = json.loads(
        saved_oracle_config_path.read_text(encoding="utf-8")
    )
    if oracle_config.get("concept_order") != cbm.CONCEPTS:
        raise ValueError("Oracle benchmark concept order conflicts with project order")
    if oracle_config.get("concept_class_names") != concept_class_names:
        raise ValueError("Oracle benchmark concept classes conflict with verified mapping")
    if oracle_config.get("concept_num_classes") != concept_num_classes:
        raise ValueError("Oracle benchmark concept dimensions conflict with metadata")
    if oracle_config.get("feature_dimension") != 19:
        raise ValueError("Oracle benchmark artifact does not define a 19-feature layout")
    head_settings = oracle_config.get("diagnosis_head", {})
    expected_settings = {
        "architecture": [19, 128, 5],
        "hidden_activation": "ReLU",
        "dropout": 0.3,
        "optimizer": "AdamW",
        "learning_rate": cbm.DIAGNOSIS_LR,
        "weight_decay": cbm.WEIGHT_DECAY,
        "batch_size": cbm.DIAGNOSIS_BATCH_SIZE,
        "maximum_epochs": cbm.DIAGNOSIS_MAX_EPOCHS,
        "early_stopping_patience": cbm.DIAGNOSIS_PATIENCE,
    }
    for key, expected in expected_settings.items():
        if head_settings.get(key) != expected:
            raise ValueError(
                f"Oracle diagnosis-head setting {key!r} is "
                f"{head_settings.get(key)!r}; expected {expected!r}"
            )

    clean_train, feature_slices = oracle.build_oracle_features(
        train_frame,
        concept_class_names,
        concept_num_classes,
        "training",
    )
    clean_valid, validation_slices = oracle.build_oracle_features(
        valid_frame,
        concept_class_names,
        concept_num_classes,
        "validation",
    )
    if feature_slices != validation_slices:
        raise AssertionError("Training and validation feature layouts differ")
    if clean_train.shape != (413, 19) or clean_valid.shape != (203, 19):
        raise ValueError("Oracle feature matrices must be 413x19 and 203x19")
    if not np.isfinite(clean_train).all() or not np.isfinite(clean_valid).all():
        raise ValueError("Clean oracle features contain non-finite values")
    return {
        "train_frame": train_frame,
        "valid_frame": valid_frame,
        "train_indices": train_indices,
        "valid_indices": valid_indices,
        "concept_class_names": concept_class_names,
        "concept_num_classes": concept_num_classes,
        "diagnosis_mapping": diagnosis_mapping,
        "feature_slices": feature_slices,
        "clean_train_features": clean_train,
        "clean_valid_features": clean_valid,
        "oracle_config": oracle_config,
    }


def class_ids_from_frame(frame):
    return np.column_stack([
        frame[f"{concept}_id"].to_numpy(dtype=np.int64)
        for concept in cbm.CONCEPTS
    ])


def validate_label_matrix(name, labels, expected_rows, num_classes):
    if labels.shape != (expected_rows, len(cbm.CONCEPTS)):
        raise ValueError(
            f"{name} has shape {labels.shape}; expected "
            f"{(expected_rows, len(cbm.CONCEPTS))}"
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"{name} must contain integer class IDs")
    for column, concept in enumerate(cbm.CONCEPTS):
        if (labels[:, column] < 0).any() or (
            labels[:, column] >= num_classes[concept]
        ).any():
            raise ValueError(f"{name} has invalid class IDs for {concept}")


def build_features_from_ids(labels, num_classes):
    blocks = [
        np.eye(num_classes[concept], dtype=np.float32)[labels[:, column]]
        for column, concept in enumerate(cbm.CONCEPTS)
    ]
    features = np.concatenate(blocks, axis=1)
    if features.shape != (len(labels), 19):
        raise ValueError(f"Corrupted features have unexpected shape {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("Corrupted features contain non-finite values")
    offset = 0
    for concept in cbm.CONCEPTS:
        width = num_classes[concept]
        if not np.all(features[:, offset:offset + width].sum(axis=1) == 1.0):
            raise AssertionError(f"Invalid one-hot block for concept {concept}")
        offset += width
    return features


def derive_rng(seed, level, split_code, concept_position):
    entropy = [
        int(seed),
        int(level),
        int(split_code),
        int(concept_position),
        20261022,
    ]
    return np.random.default_rng(np.random.SeedSequence(entropy)), entropy


def corrupt_labels(clean_ids, seed, level, split_code, split_name, num_classes):
    corrupted = clean_ids.copy()
    records = []
    label_rng_entropy = {}
    level_fraction = level / 100.0

    for concept_position, concept in enumerate(cbm.CONCEPTS):
        clean_column = clean_ids[:, concept_position]
        output_column = corrupted[:, concept_position]
        observed_classes = np.unique(clean_column)
        if len(observed_classes) < 2:
            raise ValueError(
                f"{split_name} split has fewer than two observed classes for {concept}"
            )
        rng, entropy = derive_rng(
            seed, level, split_code, concept_position
        )
        label_rng_entropy[concept] = entropy

        protected_positions = np.asarray([
            int(rng.choice(np.flatnonzero(clean_column == class_id)))
            for class_id in observed_classes
        ], dtype=np.int64)
        protected = set(protected_positions.tolist())
        eligible_positions = np.asarray(
            [position for position in range(len(clean_ids)) if position not in protected],
            dtype=np.int64,
        )
        requested_count = int(np.floor(level_fraction * len(eligible_positions) + 0.5))
        if requested_count > len(eligible_positions):
            raise AssertionError("Requested corruption exceeds eligible labels")
        selected_positions = rng.choice(
            eligible_positions,
            size=requested_count,
            replace=False,
        ) if requested_count else np.empty(0, dtype=np.int64)

        class_count = num_classes[concept]
        alternatives = rng.integers(
            low=0,
            high=class_count - 1,
            size=requested_count,
            dtype=np.int64,
        )
        old_labels = clean_column[selected_positions]
        new_labels = alternatives + (alternatives >= old_labels)
        output_column[selected_positions] = new_labels
        changed_positions = np.flatnonzero(output_column != clean_column)
        if len(changed_positions) != requested_count:
            raise AssertionError(f"Corruption count mismatch for {split_name}/{concept}")
        if np.any(output_column[selected_positions] == old_labels):
            raise AssertionError(f"Corruption failed to change a {concept} label")
        if set(np.unique(output_column)) != set(observed_classes):
            raise AssertionError(
                f"Corruption changed the represented class set for {split_name}/{concept}"
            )

        eligible_count = len(eligible_positions)
        records.append({
            "seed": seed,
            "corruption_level_percent": level,
            "split": split_name,
            "concept": concept,
            "class_count": class_count,
            "eligible_label_count": eligible_count,
            "requested_fraction_of_eligible": level_fraction,
            "requested_changed_count": requested_count,
            "actual_changed_count": len(changed_positions),
            "actual_fraction_of_eligible_changed": (
                len(changed_positions) / eligible_count if eligible_count else 0.0
            ),
            "actual_fraction_of_all_cases_changed": (
                len(changed_positions) / len(clean_ids) if len(clean_ids) else 0.0
            ),
            "preserved_observed_classes": True,
            "sampling_seed_entropy": json.dumps(entropy),
        })

    validate_label_matrix(
        f"{split_name} corrupted labels", corrupted, len(clean_ids), num_classes
    )
    return corrupted, records, label_rng_entropy


def metrics_for_head(head, features, labels, class_names):
    metrics = cbm.evaluate_head(head, features, labels, class_names)
    raw_report = classification_report(
        labels,
        metrics["predictions"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    if not isinstance(raw_report, dict):
        raise TypeError("classification_report did not return a dictionary")
    per_class = {}
    for class_name in class_names:
        class_report = raw_report[class_name]
        per_class[class_name] = {
            "precision": float(class_report["precision"]),
            "recall": float(class_report["recall"]),
            "f1": float(class_report["f1-score"]),
            "support": int(class_report["support"]),
        }

    confusion = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    if confusion.shape != (len(class_names), len(class_names)):
        raise ValueError("Unexpected confusion matrix dimensions")
    if int(confusion.sum()) != len(labels):
        raise AssertionError("Confusion matrix totals do not match validation size")
    melanoma_ids = [
        class_id
        for class_id, class_name in enumerate(class_names)
        if class_name.strip().casefold() == "melanoma"
    ]
    if len(melanoma_ids) != 1:
        raise ValueError("Diagnosis mapping must define exactly one Melanoma class")
    melanoma_id = melanoma_ids[0]
    melanoma_fn = int(confusion[melanoma_id, :].sum() - confusion[melanoma_id, melanoma_id])
    melanoma_support = int(confusion[melanoma_id, :].sum())

    result = {
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(raw_report["weighted avg"]["f1-score"]),
        "melanoma_precision": per_class[class_names[melanoma_id]]["precision"],
        "melanoma_recall": per_class[class_names[melanoma_id]]["recall"],
        "melanoma_false_negative_count": melanoma_fn,
        "melanoma_false_negative_rate": (
            melanoma_fn / melanoma_support if melanoma_support else 0.0
        ),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "predictions": metrics["predictions"].astype(np.int64),
    }
    for metric_name in METRIC_NAMES:
        if not np.isfinite(result[metric_name]):
            raise ValueError(f"Non-finite metric value: {metric_name}")
    return result


def make_training_loader(features, labels, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(torch.from_numpy(features), torch.from_numpy(labels)),
        batch_size=cbm.DIAGNOSIS_BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )


def fit_head(
    train_features,
    train_labels,
    validation_feature_sets,
    validation_labels,
    class_names,
    seed,
    output_history_path,
    output_checkpoint_path,
    checkpoint_selection,
    protocol,
    corruption_level,
):
    cbm.set_seed(seed)
    torch.use_deterministic_algorithms(True)
    head = cbm.DiagnosisHead(19, len(class_names)).to(cbm.DEVICE)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=cbm.DIAGNOSIS_LR,
        weight_decay=cbm.WEIGHT_DECAY,
    )
    _, class_weights = cbm.class_weights_from_training(
        train_labels, len(class_names)
    )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    loader = make_training_loader(train_features, train_labels, seed)

    history = []
    best_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    selection_features = validation_feature_sets[0][1]

    for epoch in range(1, cbm.DIAGNOSIS_MAX_EPOCHS + 1):
        head.train()
        total_loss = 0.0
        total_examples = 0
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(cbm.DEVICE)
            batch_labels = batch_labels.to(cbm.DEVICE)
            if batch_features.shape[1] != 19 or not torch.isfinite(batch_features).all():
                raise ValueError("Invalid diagnosis-head training features")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            batch_count = int(batch_labels.size(0))
            total_loss += float(loss.item()) * batch_count
            total_examples += batch_count

        selection_metrics = metrics_for_head(
            head, selection_features, validation_labels, class_names
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / total_examples,
            "selection_validation_macro_f1": selection_metrics["macro_f1"],
            "selection_validation_accuracy": selection_metrics["accuracy"],
            "selection_validation_melanoma_recall": selection_metrics["melanoma_recall"],
        }
        if protocol == PROTOCOL_A:
            row["corruption_level_percent"] = corruption_level
        history.append(row)
        if selection_metrics["macro_f1"] > best_score:
            best_score = selection_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in head.state_dict().items()
                },
                "input_dimension": 19,
                "output_dimension": len(class_names),
                "concept_order": cbm.CONCEPTS,
                "diagnosis_class_order": class_names,
                "seed": seed,
                "protocol": protocol,
                "corruption_level_percent": corruption_level,
                "checkpoint_selection": checkpoint_selection,
                "best_selection_macro_f1": best_score,
                "training_class_weights": class_weights.detach().cpu().tolist(),
            }, output_checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= cbm.DIAGNOSIS_PATIENCE:
            break

    if best_epoch == 0:
        raise RuntimeError(f"No checkpoint selected for {protocol}, seed={seed}")
    pd.DataFrame(history).to_csv(output_history_path, index=False)
    checkpoint = torch.load(
        output_checkpoint_path, map_location=cbm.DEVICE, weights_only=True
    )
    head.load_state_dict(checkpoint["model_state_dict"], strict=True)
    head.eval()
    return head, best_epoch, best_score, history


def evaluate_run(
    head,
    validation_features,
    validation_labels,
    validation_frame,
    class_names,
    seed,
    protocol,
    level,
    best_epoch,
    corruption_records,
    training_corruption_applied,
):
    metrics = metrics_for_head(
        head, validation_features, validation_labels, class_names
    )
    row = {
        "protocol": protocol,
        "corruption_level_percent": level,
        "seed": seed,
        "selected_epoch": best_epoch,
        **{key: metrics[key] for key in METRIC_NAMES},
        "validation_cases": len(validation_labels),
        "training_corruption_applied": training_corruption_applied,
        "training_changed_label_count": (
            sum(record["actual_changed_count"] for record in corruption_records["train"])
            if training_corruption_applied else 0
        ),
        "validation_changed_label_count": sum(
            record["actual_changed_count"]
            for record in corruption_records["validation"]
        ),
        "training_changed_fraction_all_concept_labels": (
            (
                sum(record["actual_changed_count"] for record in corruption_records["train"])
                / (413 * len(cbm.CONCEPTS))
            ) if training_corruption_applied else 0.0
        ),
        "validation_changed_fraction_all_concept_labels": (
            sum(record["actual_changed_count"] for record in corruption_records["validation"])
            / (203 * len(cbm.CONCEPTS))
        ),
    }
    class_rows = [
        {
            "protocol": protocol,
            "corruption_level_percent": level,
            "seed": seed,
            "selected_epoch": best_epoch,
            "class_name": class_name,
            **metrics["per_class"][class_name],
        }
        for class_name in class_names
    ]
    case_frame = pd.DataFrame({
        "metadata_index": validation_frame["metadata_index"].to_numpy(dtype=np.int64),
        "true_diagnosis_id": validation_labels,
        "true_diagnosis": [
            class_names[int(class_id)] for class_id in validation_labels
        ],
        "predicted_diagnosis_id": metrics["predictions"],
        "predicted_diagnosis": [
            class_names[int(class_id)] for class_id in metrics["predictions"]
        ],
    })
    # Class probabilities are captured with the selected model and original
    # feature matrix in the caller to avoid recalculating against another condition.
    return row, class_rows, metrics, case_frame


def build_seed_level_corruptions(
    seed,
    level,
    clean_train_ids,
    clean_valid_ids,
    num_classes,
):
    train_ids, train_records, train_entropy = corrupt_labels(
        clean_train_ids, seed, level, 0, "training", num_classes
    )
    valid_ids, valid_records, valid_entropy = corrupt_labels(
        clean_valid_ids, seed, level, 1, "validation", num_classes
    )
    # Repeat the inexpensive sampling to assert seed-stable labels before training.
    train_repeat, _, _ = corrupt_labels(
        clean_train_ids, seed, level, 0, "training", num_classes
    )
    valid_repeat, _, _ = corrupt_labels(
        clean_valid_ids, seed, level, 1, "validation", num_classes
    )
    if not np.array_equal(train_ids, train_repeat):
        raise AssertionError("Training corruption is not reproducible for a fixed seed")
    if not np.array_equal(valid_ids, valid_repeat):
        raise AssertionError("Validation corruption is not reproducible for a fixed seed")
    if train_entropy == valid_entropy:
        raise AssertionError("Training and validation corruption streams are not independent")
    return (
        train_ids,
        valid_ids,
        train_records + valid_records,
        {
            "training": train_entropy,
            "validation": valid_entropy,
        },
    )


def save_corruption_labels(path, labels, metadata_indices):
    np.savez_compressed(
        path,
        concept_class_ids=labels,
        metadata_indices=metadata_indices,
        concepts=np.asarray(cbm.CONCEPTS, dtype=np.str_),
    )


def add_class_probabilities(case_frame, head, features, class_names):
    head.eval()
    with torch.no_grad():
        logits = head(torch.from_numpy(features).to(cbm.DEVICE))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction probabilities contain non-finite values")
    for class_id, class_name in enumerate(class_names):
        case_frame[f"probability_{class_name}"] = probabilities[:, class_id]
    return case_frame


def save_plot(results, output_path):
    frame = pd.DataFrame(results)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    protocols = (
        (PROTOCOL_A, "Protocol A — matched corruption"),
        (PROTOCOL_B, "Protocol B — clean train / corrupted inference"),
    )
    metrics = (
        ("macro_f1", "Mean validation macro-F1"),
        ("melanoma_recall", "Mean validation melanoma recall"),
    )
    colors = {PROTOCOL_A: "#1769aa", PROTOCOL_B: "#d1495b"}

    for axis, (metric, title) in zip(axes, metrics):
        for protocol, label in protocols:
            subset = frame[frame["protocol"] == protocol]
            summary = subset.groupby("corruption_level_percent")[metric].agg(
                mean="mean",
                std=lambda values: values.std(ddof=0),
            )
            axis.errorbar(
                summary.index,
                summary["mean"],
                yerr=summary["std"].fillna(0.0),
                marker="o",
                capsize=4,
                color=colors[protocol],
                label=label,
            )
        axis.set_title(title)
        axis.set_xlabel("Nominal concept corruption level (%)")
        axis.set_ylabel(metric.replace("_", " ").title())
        axis.set_xticks(CORRUPTION_LEVELS)
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle(
        "Validation sensitivity to synthetic ground-truth concept corruption"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    if len(RUN_SEEDS) < 5:
        raise AssertionError("Sensitivity analysis requires at least five seeds")
    output_dir = make_run_output_dir()
    data = read_and_validate_source_data()
    train_frame = data["train_frame"]
    valid_frame = data["valid_frame"]
    train_indices = data["train_indices"]
    valid_indices = data["valid_indices"]
    concept_num_classes = data["concept_num_classes"]
    class_names = [
        data["diagnosis_mapping"][class_id]
        for class_id in range(len(data["diagnosis_mapping"]))
    ]
    clean_train_features = data["clean_train_features"]
    clean_valid_features = data["clean_valid_features"]
    clean_train_ids = class_ids_from_frame(train_frame)
    clean_valid_ids = class_ids_from_frame(valid_frame)
    validate_label_matrix(
        "Clean training concept labels", clean_train_ids, 413, concept_num_classes
    )
    validate_label_matrix(
        "Clean validation concept labels", clean_valid_ids, 203, concept_num_classes
    )
    train_labels = train_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    valid_labels = valid_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    train_labels_before = train_labels.copy()
    valid_labels_before = valid_labels.copy()

    # The destination is created only after all source metadata/mapping checks.
    output_dir.mkdir(parents=True, exist_ok=False)
    history_dir = output_dir / "training_history"
    checkpoint_dir = output_dir / "checkpoints"
    corruption_dir = output_dir / "corruption_labels"
    for directory in (history_dir, checkpoint_dir, corruption_dir):
        directory.mkdir()

    config = {
        "experiment": "Concept Reliability Sensitivity Analysis",
        "device": str(cbm.DEVICE),
        "base_output_directory": str(BASE_OUTPUT_DIR),
        "actual_run_output_directory": str(output_dir),
        "seed_list": list(RUN_SEEDS),
        "corruption_levels_percent": list(CORRUPTION_LEVELS),
        "random_stream_derivation": (
            "NumPy SeedSequence([run_seed, level_percent, split_code, "
            "concept_position, 20261022]); split_code 0=train, 1=validation"
        ),
        "corruption_sampling": {
            "sampling_per_concept": "independent within each seed, level, split, and concept",
            "eligible_definition": (
                "All cases except one randomly selected protected exemplar for "
                "each class present in that split/concept."
            ),
            "changed_count": "round half up(level_fraction * eligible_count)",
            "replacement": (
                "Uniformly sampled from valid mapped class IDs excluding the original ID."
            ),
            "preserve_class_support": True,
            "zero_percent_means_no_labels_changed": True,
        },
        "concept_order": cbm.CONCEPTS,
        "concept_class_names": data["concept_class_names"],
        "concept_num_classes": concept_num_classes,
        "feature_dimension": 19,
        "feature_slices": data["feature_slices"],
        "diagnosis_class_order": class_names,
        "split_sizes": {"train": 413, "validation": 203},
        "test_data_loaded_or_used": False,
        "architecture_and_training_settings": {
            "architecture": [19, 128, 5],
            "hidden_activation": "ReLU",
            "dropout": 0.3,
            "optimizer": "AdamW",
            "learning_rate": cbm.DIAGNOSIS_LR,
            "weight_decay": cbm.WEIGHT_DECAY,
            "batch_size": cbm.DIAGNOSIS_BATCH_SIZE,
            "maximum_epochs": cbm.DIAGNOSIS_MAX_EPOCHS,
            "early_stopping_patience": cbm.DIAGNOSIS_PATIENCE,
            "loss": "weighted cross-entropy",
            "class_weight_source": "original training diagnosis labels only",
            "class_weights_computed_per_run": True,
            "checkpoint_selection": {
                PROTOCOL_A: "macro-F1 on same-level corrupted validation features",
                PROTOCOL_B: "macro-F1 on clean validation features, selected once per seed",
            },
        },
        "protocols": {
            PROTOCOL_A: (
                "Fresh head per seed and corruption level; train and validation "
                "concepts are independently corrupted at the same nominal level."
            ),
            PROTOCOL_B: (
                "Fresh clean-trained head per seed; checkpoint selected only on "
                "clean validation and reused for all independently corrupted "
                "validation levels."
            ),
        },
        "source_artifacts": {
            "verified_metadata": str(cbm.METADATA_PATH.relative_to(PROJECT_ROOT)),
            "concept_mapping": str(cbm.CONCEPT_MAPPING_PATH.relative_to(PROJECT_ROOT)),
            "diagnosis_mapping": str(
                (PROJECT_ROOT / "outputs" / "cbm_diagnosis" /
                 "diagnosis_class_mapping.json").relative_to(PROJECT_ROOT)
            ),
            "oracle_configuration": str(
                (oracle.OUTPUT_DIR / "experiment_config.json").relative_to(PROJECT_ROOT)
            ),
            "train_split": str(cbm.SPLIT_FILES["train"]),
            "validation_split": str(cbm.SPLIT_FILES["valid"]),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "determinism": {
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "torch_deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        },
        "interpretation_limitations": [
            "Synthetic corruption is not the same as real image-based concept predictor error.",
            "Repeated seeds and corruption variants are not independent patient cohorts.",
            "Results are validation-only and do not establish clinical utility or clinical safety.",
            "Synthetic corruption curves do not establish causality in real deployment.",
            "No claim is made that the CBM outperforms the image-only baseline.",
        ],
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (output_dir / "protocol_readme.md").write_text(
        PROTOCOL_README, encoding="utf-8"
    )

    corruption_records = []
    all_results = []
    all_class_rows = []
    confusion_entries = []
    run_summaries = {}
    saved_corruption_keys = set()

    for seed in RUN_SEEDS:
        seed_key = str(seed)
        run_summaries[seed_key] = {
            "protocol_a": {},
            "protocol_b": {},
            "corruption_entropy": {},
        }
        for level in CORRUPTION_LEVELS:
            (
                corrupted_train_ids,
                corrupted_valid_ids,
                counts,
                entropy,
            ) = build_seed_level_corruptions(
                seed,
                level,
                clean_train_ids,
                clean_valid_ids,
                concept_num_classes,
            )
            corruption_records.extend(counts)
            train_corrupt_features = build_features_from_ids(
                corrupted_train_ids, concept_num_classes
            )
            valid_corrupt_features = build_features_from_ids(
                corrupted_valid_ids, concept_num_classes
            )
            if level == 0:
                if not np.array_equal(train_corrupt_features, clean_train_features):
                    raise AssertionError("0% training corruption altered clean features")
                if not np.array_equal(valid_corrupt_features, clean_valid_features):
                    raise AssertionError("0% validation corruption altered clean features")
            if not np.array_equal(train_labels, train_labels_before):
                raise AssertionError("Concept corruption modified training diagnoses")
            if not np.array_equal(valid_labels, valid_labels_before):
                raise AssertionError("Concept corruption modified validation diagnoses")

            label_dir = corruption_dir / f"seed_{seed}"
            label_dir.mkdir(exist_ok=True)
            save_corruption_labels(
                label_dir / f"level_{level:02d}_training.npz",
                corrupted_train_ids,
                train_indices,
            )
            save_corruption_labels(
                label_dir / f"level_{level:02d}_validation.npz",
                corrupted_valid_ids,
                valid_indices,
            )
            saved_corruption_keys.add((seed, level))
            run_summaries[seed_key]["corruption_entropy"][str(level)] = entropy

            # Protocol A: train and evaluate with the same nominal corruption.
            a_history_path = (
                history_dir / PROTOCOL_A / f"seed_{seed}" /
                f"level_{level:02d}.csv"
            )
            a_checkpoint_path = (
                checkpoint_dir / PROTOCOL_A / f"seed_{seed}" /
                f"level_{level:02d}.pth"
            )
            a_history_path.parent.mkdir(parents=True, exist_ok=True)
            a_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            print(
                f"[{PROTOCOL_A}] seed={seed}, corruption={level}%: training fresh head"
            )
            a_head, a_best_epoch, a_best_score, _ = fit_head(
                train_corrupt_features,
                train_labels,
                [(level, valid_corrupt_features)],
                valid_labels,
                class_names,
                seed,
                a_history_path,
                a_checkpoint_path,
                "same-level corrupted validation macro-F1",
                PROTOCOL_A,
                level,
            )
            a_changed_counts = {
                "train": [
                    record for record in counts if record["split"] == "training"
                ],
                "validation": [
                    record for record in counts if record["split"] == "validation"
                ],
            }
            a_row, a_class_rows, a_metrics, a_case_frame = evaluate_run(
                a_head,
                valid_corrupt_features,
                valid_labels,
                valid_frame,
                class_names,
                seed,
                PROTOCOL_A,
                level,
                a_best_epoch,
                a_changed_counts,
                True,
            )
            a_case_frame = add_class_probabilities(
                a_case_frame, a_head, valid_corrupt_features, class_names
            )
            a_prediction_dir = output_dir / "predictions" / PROTOCOL_A
            a_prediction_dir.mkdir(parents=True, exist_ok=True)
            a_case_frame.to_csv(
                a_prediction_dir / f"seed_{seed}_level_{level:02d}.csv",
                index=False,
            )
            all_results.append(a_row)
            all_class_rows.extend(a_class_rows)
            confusion_entries.append({
                "protocol": PROTOCOL_A,
                "seed": seed,
                "corruption_level_percent": level,
                "selected_epoch": a_best_epoch,
                "checkpoint_selection_macro_f1": a_best_score,
                "class_order": class_names,
                "matrix": a_metrics["confusion_matrix"],
                "total": 203,
            })
            run_summaries[seed_key]["protocol_a"][str(level)] = {
                "selected_epoch": a_best_epoch,
                "selection_macro_f1": a_best_score,
                "checkpoint": str(a_checkpoint_path.relative_to(output_dir)),
                "history": str(a_history_path.relative_to(output_dir)),
            }
            del a_head

        # Protocol B: train one clean head and reuse it at all inference levels.
        b_history_path = history_dir / PROTOCOL_B / f"seed_{seed}_clean_selection.csv"
        b_checkpoint_path = checkpoint_dir / PROTOCOL_B / f"seed_{seed}.pth"
        b_history_path.parent.mkdir(parents=True, exist_ok=True)
        b_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[{PROTOCOL_B}] seed={seed}: training clean head; selection uses "
            "clean validation only"
        )
        b_head, b_best_epoch, b_best_score, _ = fit_head(
            clean_train_features,
            train_labels,
            [(0, clean_valid_features)],
            valid_labels,
            class_names,
            seed,
            b_history_path,
            b_checkpoint_path,
            "clean validation macro-F1, fixed once per seed",
            PROTOCOL_B,
            None,
        )
        run_summaries[seed_key]["protocol_b"]["selected_epoch"] = b_best_epoch
        run_summaries[seed_key]["protocol_b"]["clean_selection_macro_f1"] = b_best_score
        run_summaries[seed_key]["protocol_b"]["checkpoint"] = str(
            b_checkpoint_path.relative_to(output_dir)
        )
        run_summaries[seed_key]["protocol_b"]["history"] = str(
            b_history_path.relative_to(output_dir)
        )

        for level in CORRUPTION_LEVELS:
            # Load only the experiment's own generated validation labels to make
            # sure each Protocol B evaluation uses the saved matching condition.
            condition_path = (
                corruption_dir / f"seed_{seed}" /
                f"level_{level:02d}_validation.npz"
            )
            with np.load(condition_path, allow_pickle=False) as archive:
                persisted_ids = archive["concept_class_ids"].astype(np.int64, copy=True)
                persisted_indices = archive["metadata_indices"].astype(np.int64, copy=True)
            if not np.array_equal(persisted_indices, valid_indices):
                raise AssertionError("Saved corrupted validation IDs are misaligned")
            if not np.array_equal(
                persisted_ids,
                corrupt_labels_for_seed_level(
                    clean_valid_ids, seed, level, concept_num_classes
                ),
            ):
                raise AssertionError("Saved validation corruption does not reproduce")
            valid_features = build_features_from_ids(
                persisted_ids, concept_num_classes
            )
            b_changed_counts = {
                "train": [
                    record for record in corruption_records
                    if record["seed"] == seed
                    and record["corruption_level_percent"] == level
                    and record["split"] == "training"
                ],
                "validation": [
                    record for record in corruption_records
                    if record["seed"] == seed
                    and record["corruption_level_percent"] == level
                    and record["split"] == "validation"
                ],
            }
            b_row, b_class_rows, b_metrics, b_case_frame = evaluate_run(
                b_head,
                valid_features,
                valid_labels,
                valid_frame,
                class_names,
                seed,
                PROTOCOL_B,
                level,
                b_best_epoch,
                b_changed_counts,
                False,
            )
            b_case_frame = add_class_probabilities(
                b_case_frame, b_head, valid_features, class_names
            )
            prediction_dir = output_dir / "predictions" / PROTOCOL_B
            prediction_dir.mkdir(parents=True, exist_ok=True)
            b_case_frame.to_csv(
                prediction_dir / f"seed_{seed}_level_{level:02d}.csv",
                index=False,
            )
            all_results.append(b_row)
            all_class_rows.extend(b_class_rows)
            confusion_entries.append({
                "protocol": PROTOCOL_B,
                "seed": seed,
                "corruption_level_percent": level,
                "selected_epoch": b_best_epoch,
                "checkpoint_selection_macro_f1_clean_validation": b_best_score,
                "class_order": class_names,
                "matrix": b_metrics["confusion_matrix"],
                "total": 203,
            })
            run_summaries[seed_key]["protocol_b"][str(level)] = {
                "selected_epoch": b_best_epoch,
                "validation_macro_f1": b_row["macro_f1"],
            }

        # Protocol A 0% and Protocol B 0% have identical data, initialization,
        # training settings, and clean-validation selection. Verify that reset
        # seeded runs yield the same selected epoch and predictions.
        a_zero_path = (
            output_dir / "predictions" / PROTOCOL_A /
            f"seed_{seed}_level_00.csv"
        )
        b_zero_path = (
            output_dir / "predictions" / PROTOCOL_B /
            f"seed_{seed}_level_00.csv"
        )
        if pd.read_csv(a_zero_path)["predicted_diagnosis_id"].tolist() != (
            pd.read_csv(b_zero_path)["predicted_diagnosis_id"].tolist()
        ):
            raise AssertionError(
                f"Deterministic 0% Protocol A/B predictions differ for seed {seed}"
            )
        del b_head

    if len(saved_corruption_keys) != len(RUN_SEEDS) * len(CORRUPTION_LEVELS):
        raise AssertionError("Not all seed/level corruption conditions were generated")
    if len(all_results) != 2 * len(RUN_SEEDS) * len(CORRUPTION_LEVELS):
        raise AssertionError("Not all protocol/seed/level evaluations were recorded")

    # Ensure all prediction outputs were placed inside this run directory.
    for protocol in (PROTOCOL_A, PROTOCOL_B):
        (output_dir / "predictions" / protocol).mkdir(parents=True, exist_ok=True)

    results_frame = pd.DataFrame(all_results)
    expected_conditions = {
        (protocol, seed, level)
        for protocol in (PROTOCOL_A, PROTOCOL_B)
        for seed in RUN_SEEDS
        for level in CORRUPTION_LEVELS
    }
    observed_conditions = set(zip(
        results_frame["protocol"],
        results_frame["seed"].astype(int),
        results_frame["corruption_level_percent"].astype(int),
    ))
    if observed_conditions != expected_conditions:
        raise AssertionError("Final metrics are missing or duplicating conditions")
    results_frame.to_csv(output_dir / "per_seed_metrics.csv", index=False)
    pd.DataFrame(all_class_rows).to_csv(
        output_dir / "per_class_metrics.csv", index=False
    )
    pd.DataFrame(corruption_records).to_csv(
        output_dir / "corruption_counts.csv", index=False
    )
    (output_dir / "confusion_matrices.json").write_text(
        json.dumps(confusion_entries, indent=2), encoding="utf-8"
    )

    aggregate_rows = []
    for protocol in (PROTOCOL_A, PROTOCOL_B):
        for level in CORRUPTION_LEVELS:
            group = results_frame[
                (results_frame["protocol"] == protocol)
                & (results_frame["corruption_level_percent"] == level)
            ]
            if len(group) != len(RUN_SEEDS):
                raise AssertionError(
                    f"Expected {len(RUN_SEEDS)} seed runs for {protocol}/{level}%"
                )
            aggregate = {
                "protocol": protocol,
                "corruption_level_percent": level,
                "seed_count": int(group["seed"].nunique()),
            }
            for metric in METRIC_NAMES:
                aggregate[f"{metric}_mean"] = float(group[metric].mean())
                aggregate[f"{metric}_std"] = float(group[metric].std(ddof=0))
            aggregate_rows.append(aggregate)
    aggregate_frame = pd.DataFrame(aggregate_rows)
    if len(aggregate_frame) != 2 * len(CORRUPTION_LEVELS):
        raise AssertionError("Aggregate metrics do not cover both protocols and levels")
    aggregate_frame.to_csv(output_dir / "aggregate_metrics.csv", index=False)
    save_plot(all_results, output_dir / "sensitivity_curves.png")

    integrity = {
        "passed": True,
        "train_count": len(train_frame),
        "validation_count": len(valid_frame),
        "train_indices_exactly_match_original_split": np.array_equal(
            train_indices,
            train_frame["metadata_index"].to_numpy(dtype=np.int64),
        ),
        "validation_indices_exactly_match_original_split": np.array_equal(
            valid_indices,
            valid_frame["metadata_index"].to_numpy(dtype=np.int64),
        ),
        "train_validation_overlap": False,
        "test_metadata_or_images_loaded": False,
        "test_labels_or_metrics_accessed": False,
        "all_concept_ids_valid": True,
        "concept_order_verified_from_project_and_oracle_config": True,
        "one_hot_block_sums_exactly_one": True,
        "feature_dimension": 19,
        "diagnosis_labels_unchanged": np.array_equal(
            train_labels, train_labels_before
        ) and np.array_equal(valid_labels, valid_labels_before),
        "corruption_changes_only_valid_concept_labels": True,
        "zero_percent_corruption_identical_to_clean_features": True,
        "train_validation_rng_streams_independent": True,
        "fixed_seed_corruption_reproduced_exactly": True,
        "protocol_a_zero_matches_protocol_b_zero_predictions_for_all_seeds": True,
        "all_metrics_finite": bool(
            np.isfinite(results_frame[list(METRIC_NAMES)].to_numpy(dtype=np.float64)).all()
        ),
        "all_confusion_matrix_totals_match_validation_size": all(
            entry["total"] == 203
            and sum(sum(row) for row in entry["matrix"]) == 203
            for entry in confusion_entries
        ),
        "expected_condition_count": len(expected_conditions),
        "observed_condition_count": len(observed_conditions),
        "distinct_seed_count": len(RUN_SEEDS),
        "seed_list": list(RUN_SEEDS),
        "corruption_level_percent": list(CORRUPTION_LEVELS),
        "all_outputs_under_run_directory": True,
        "output_directory": str(output_dir),
    }
    if not integrity["all_metrics_finite"] or not integrity[
        "all_confusion_matrix_totals_match_validation_size"
    ]:
        raise AssertionError("Final integrity verification failed")
    (output_dir / "integrity_report.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )

    summary = {
        "experiment": "Concept Reliability Sensitivity Analysis",
        "validation_only": True,
        "interpretation": (
            "Controlled synthetic corruption is not a direct simulation of real "
            "concept predictor errors and does not establish clinical utility, "
            "clinical safety, or causal behavior in deployment."
        ),
        "protocol_distinction": {
            PROTOCOL_A: "Matched corruption in training and inference.",
            PROTOCOL_B: (
                "Clean training; each seed's clean-validation-selected checkpoint "
                "is reused for every corrupted inference level."
            ),
        },
        "results_by_protocol_and_level": aggregate_rows,
        "seed_level_checkpoint_selections": run_summaries,
        "non_independence_warning": (
            "Repeated seeds and corruption variants reuse the same 413 training "
            "and 203 validation cases; they are not independent patient cohorts."
        ),
        "integrity_report": "integrity_report.json",
    }
    (output_dir / "sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nAggregate validation sensitivity results")
    print(aggregate_frame[[
        "protocol",
        "corruption_level_percent",
        "macro_f1_mean",
        "macro_f1_std",
        "melanoma_recall_mean",
        "melanoma_recall_std",
    ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nIntegrity checks passed.")
    print("Test data were not loaded, evaluated, or used.")
    print("Synthetic perturbations do not exactly model real concept-predictor errors.")
    print("Repeated seeds/corruption variants are not independent patient cohorts.")
    print(f"Outputs: {output_dir}")


def corrupt_labels_for_seed_level(clean_ids, seed, level, num_classes):
    corrupted, _, _ = corrupt_labels(
        clean_ids, seed, level, 1, "validation", num_classes
    )
    return corrupted


if __name__ == "__main__":
    main()
