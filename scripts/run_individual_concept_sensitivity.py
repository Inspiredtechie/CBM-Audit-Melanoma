"""Run individual-concept corruption and validation reliability experiments.

Run from the project root:
    python scripts\run_individual_concept_sensitivity.py

The study uses only the verified 413-case training split and 203-case
validation split. It never reads the test split, images, labels, or metrics.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm
import run_oracle_concept_benchmark as oracle
import run_concept_reliability_sensitivity as reliability


BASE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "individual_concept_sensitivity"
RUN_SEEDS = (42, 43, 44, 45, 46)
CORRUPTION_LEVELS = (0, 10, 20, 30, 40, 50)
PROTOCOL_A = "A1_matched_corruption"
PROTOCOL_B = "A2_clean_train_corrupted_inference"
PREDICTOR_CHECKPOINT = (
    PROJECT_ROOT / "outputs" / "concept_predictor" / "best_concept_predictor.pth"
)
METRIC_NAMES = (
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "melanoma_precision",
    "melanoma_recall",
    "melanoma_false_negative_count",
    "melanoma_false_negative_rate",
)

README = """# Individual Concept Sensitivity and Reliability Analysis

## Data and model protocol

This validation-only experiment uses the verified 413-case training and
203-case validation splits, ground-truth concept labels, and unchanged
diagnosis labels. It reuses the verified seven-concept order and 19-feature
one-hot layout, oracle diagnosis-head training settings, and seeded corruption
procedure from the completed concept-reliability experiment. The deployed
concept predictor is separately evaluated on the validation images using the
project's saved checkpoint and evaluation preprocessing.

## A1 — matched corruption

For each concept, corruption level, and seed, only that concept's one-hot
block is changed independently in training and validation. A fresh diagnosis
head is fitted to corrupted training concepts and original diagnosis labels.
Its checkpoint is selected using macro-F1 on the same-level corrupted
validation inputs.

## A2 — clean train / corrupted inference

For each concept and seed, a fresh head is fitted on clean oracle training
concepts. Its checkpoint is selected once on clean validation macro-F1 and is
then held fixed for every inference corruption level for that concept and
seed. Corrupted validation performance is not used for epoch selection.

## Reliability, uncertainty, and interpretation

Actual concept-predictor metrics are measured from its saved checkpoint and
validation inference; they are reported separately from synthetic corruption.
A synthetic corruption percentage is not an estimate of the predictor's real
error rate. Oracle concepts are ground-truth annotations and are unavailable
to a deployed model at inference. Rankings are conditional on this dataset,
model, intervention, and evaluation protocol; they are not clinical feature
importance claims and do not establish causal effects in deployment.

Repeated seeds and corruption variants are not independent patient cohorts.
All reported diagnosis results are validation-only. This study does not
establish clinical utility or safety and does not claim superiority over an
image-only baseline. No test data are loaded, scored, or used.
"""


def make_run_output_dir() -> Path:
    if not BASE_OUTPUT_DIR.exists():
        return BASE_OUTPUT_DIR
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = BASE_OUTPUT_DIR / f"run_{timestamp}"
    if candidate.exists():
        raise FileExistsError(f"Timestamped output directory already exists: {candidate}")
    return candidate


def make_corruption(
    clean_ids: np.ndarray,
    concept_position: int,
    seed: int,
    level: int,
    split_code: int,
    split_name: str,
    concept: str,
    num_classes: int,
) -> tuple[np.ndarray, dict[str, object], list[int]]:
    """Corrupt one concept only, protecting one exemplar per observed class."""
    result = clean_ids.copy()
    original = clean_ids[:, concept_position]
    classes = np.unique(original)
    if len(classes) < 2:
        raise ValueError(f"{split_name}/{concept} has fewer than two observed classes")

    entropy = [int(seed), int(level), int(split_code), int(concept_position), 20261022]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    protected = {
        int(rng.choice(np.flatnonzero(original == class_id)))
        for class_id in classes
    }
    eligible = np.asarray(
        [index for index in range(len(original)) if index not in protected],
        dtype=np.int64,
    )
    requested = int(np.floor((level / 100.0) * len(eligible) + 0.5))
    chosen = (
        rng.choice(eligible, size=requested, replace=False)
        if requested
        else np.empty(0, dtype=np.int64)
    )
    alternatives = rng.integers(0, num_classes - 1, size=requested, dtype=np.int64)
    replacements = alternatives + (alternatives >= original[chosen])
    result[chosen, concept_position] = replacements

    changed = np.flatnonzero(result[:, concept_position] != original)
    if len(changed) != requested:
        raise AssertionError(f"Changed count mismatch for {split_name}/{concept}")
    if np.any(result[chosen, concept_position] == original[chosen]):
        raise AssertionError(f"Corruption did not change labels for {split_name}/{concept}")
    if not np.array_equal(
        np.delete(result, concept_position, axis=1),
        np.delete(clean_ids, concept_position, axis=1),
    ):
        raise AssertionError(f"Corruption changed another concept for {split_name}/{concept}")
    if set(np.unique(result[:, concept_position])) != set(classes):
        raise AssertionError(f"Corruption changed observed classes for {split_name}/{concept}")

    record = {
        "concept": concept,
        "seed": seed,
        "corruption_level_percent": level,
        "split": split_name,
        "class_count": num_classes,
        "eligible_label_count": int(len(eligible)),
        "requested_changed_count": requested,
        "actual_changed_count": int(len(changed)),
        "actual_fraction_of_eligible_changed": (
            float(len(changed) / len(eligible)) if len(eligible) else 0.0
        ),
        "actual_fraction_of_split_changed": float(len(changed) / len(original)),
        "preserved_observed_classes": True,
        "rng_entropy": entropy,
    }
    return result, record, entropy


def validate_one_hot(features: np.ndarray, num_classes: dict[str, int], name: str) -> None:
    if features.ndim != 2 or features.shape[1] != 19:
        raise ValueError(f"{name} must have 19 features; got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError(f"{name} contains non-finite values")
    offset = 0
    for concept in cbm.CONCEPTS:
        width = num_classes[concept]
        if not np.all(features[:, offset:offset + width].sum(axis=1) == 1.0):
            raise AssertionError(f"{name} has invalid one-hot block for {concept}")
        offset += width
    if offset != 19:
        raise AssertionError(f"{name} concept blocks total {offset}, not 19")


def probabilities_for_head(head, features: np.ndarray) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        logits = head(torch.from_numpy(features).to(cbm.DEVICE))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("Diagnosis-head probabilities contain non-finite values")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError("Diagnosis class probabilities do not sum to one")
    return probabilities


def save_diagnosis_evaluation(
    head: torch.nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    frame: pd.DataFrame,
    diagnosis_classes: list[str],
    protocol: str,
    concept: str,
    level: int,
    seed: int,
    selected_epoch: int,
    output_dir: Path,
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, object]]:
    metrics = reliability.metrics_for_head(head, features, labels, diagnosis_classes)
    probs = probabilities_for_head(head, features)
    report = cast(dict[str, Any], classification_report(
        labels,
        metrics["predictions"],
        labels=list(range(len(diagnosis_classes))),
        target_names=diagnosis_classes,
        output_dict=True,
        zero_division=0,
    ))
    cm = confusion_matrix(labels, metrics["predictions"], labels=list(range(len(diagnosis_classes))))
    if int(cm.sum()) != len(labels):
        raise AssertionError("Confusion matrix total differs from validation size")
    melanoma_id = next(
        index for index, name in enumerate(diagnosis_classes)
        if name.casefold() == "melanoma"
    )
    summary: dict[str, object] = {
        "protocol": protocol,
        "concept": concept,
        "corruption_level_percent": level,
        "seed": seed,
        "selected_epoch": selected_epoch,
        "validation_cases": len(labels),
        **{name: metrics[name] for name in METRIC_NAMES},
    }
    class_rows = [
        {
            "protocol": protocol,
            "concept": concept,
            "corruption_level_percent": level,
            "seed": seed,
            "class_name": name,
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in diagnosis_classes
    ]
    predictions = np.asarray(metrics["predictions"], dtype=np.int64)
    case_output = pd.DataFrame({
        "metadata_index": frame["metadata_index"].to_numpy(dtype=np.int64),
        "true_diagnosis_id": labels,
        "true_diagnosis": [diagnosis_classes[int(value)] for value in labels],
        "predicted_diagnosis_id": predictions,
        "predicted_diagnosis": [diagnosis_classes[int(value)] for value in predictions],
    })
    for class_id, class_name in enumerate(diagnosis_classes):
        case_output[f"probability_{class_name}"] = probs[:, class_id]

    prediction_dir = output_dir / "predictions" / protocol / concept / f"seed_{seed}"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    case_output.to_csv(prediction_dir / f"level_{level:02d}.csv", index=False)
    confusion_entry = {
        "protocol": protocol,
        "concept": concept,
        "corruption_level_percent": level,
        "seed": seed,
        "selected_epoch": selected_epoch,
        "class_order": diagnosis_classes,
        "matrix": cm.tolist(),
        "total": int(cm.sum()),
        "melanoma_class_id": melanoma_id,
    }
    return summary, class_rows, confusion_entry


def evaluate_concept_predictor(
    source: dict[str, object],
    output_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    checkpoint_path = PREDICTOR_CHECKPOINT
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Saved concept-predictor checkpoint is missing: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required = {"model_state_dict", "concepts", "class_names", "num_classes"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"Unexpected concept-predictor checkpoint fields: {checkpoint_path}")

    names = cast(dict[str, list[str]], source["concept_class_names"])
    counts = cast(dict[str, int], source["concept_num_classes"])
    if checkpoint["concepts"] != cbm.CONCEPTS:
        raise ValueError("Predictor checkpoint concept order disagrees with project order")
    if checkpoint["class_names"] != names or checkpoint["num_classes"] != counts:
        raise ValueError("Predictor checkpoint concept mapping or dimensions disagree with metadata")

    valid_frame = cast(pd.DataFrame, source["valid_frame"]).copy()
    valid_frame["resolved_image_path"] = [
        str(cbm.resolve_image_path(row)) for _, row in valid_frame.iterrows()
    ]
    if len(valid_frame) != 203:
        raise AssertionError("Concept predictor inference must use exactly 203 validation images")
    model = cbm.SevenConceptResNet18(counts, pretrained=False).to(cbm.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    dataset = cbm.Derm7ptConceptDataset(valid_frame, cbm.eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=cbm.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    truth: dict[str, list[int]] = {concept: [] for concept in cbm.CONCEPTS}
    predictions: dict[str, list[int]] = {concept: [] for concept in cbm.CONCEPTS}
    probabilities: dict[str, list[list[float]]] = {concept: [] for concept in cbm.CONCEPTS}
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(cbm.DEVICE))
            for concept in cbm.CONCEPTS:
                probs = torch.softmax(logits[concept], dim=1).cpu().numpy()
                predicted = probs.argmax(axis=1)
                truth[concept].extend(labels[concept].numpy().astype(int).tolist())
                predictions[concept].extend(predicted.astype(int).tolist())
                probabilities[concept].extend(probs.astype(float).tolist())

    quality_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    confusion_entries: dict[str, object] = {}
    prediction_frame = pd.DataFrame({
        "metadata_index": valid_frame["metadata_index"].to_numpy(dtype=np.int64),
    })
    for concept in cbm.CONCEPTS:
        class_names = names[concept]
        y_true = np.asarray(truth[concept], dtype=np.int64)
        y_pred = np.asarray(predictions[concept], dtype=np.int64)
        proba = np.asarray(probabilities[concept], dtype=np.float64)
        labels = list(range(counts[concept]))
        report = cast(dict[str, Any], classification_report(
            y_true, y_pred, labels=labels, target_names=class_names,
            output_dict=True, zero_division=0,
        ))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        if len(y_true) != 203 or int(cm.sum()) != 203:
            raise AssertionError(f"Validation concept count mismatch for {concept}")
        quality_rows.append({
            "concept": concept,
            "validation_cases": len(y_true),
            "accuracy": float(report["accuracy"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "ground_truth_class_distribution": json.dumps(
                {class_names[index]: int((y_true == index).sum()) for index in labels}
            ),
            "predicted_class_distribution": json.dumps(
                {class_names[index]: int((y_pred == index).sum()) for index in labels}
            ),
        })
        for class_id, class_name in enumerate(class_names):
            class_rows.append({
                "concept": concept,
                "class_id": class_id,
                "class_name": class_name,
                "precision": float(report[class_name]["precision"]),
                "recall": float(report[class_name]["recall"]),
                "f1": float(report[class_name]["f1-score"]),
                "support": int(report[class_name]["support"]),
            })
            prediction_frame[f"{concept}_true_id"] = y_true
            prediction_frame[f"{concept}_predicted_id"] = y_pred
            prediction_frame[f"{concept}_probability_{class_id}"] = proba[:, class_id]
        confusion_entries[concept] = {
            "class_order": class_names,
            "matrix": cm.tolist(),
            "total": int(cm.sum()),
            "validation_cases": 203,
        }

    prediction_frame.to_csv(output_dir / "concept_predictor_validation_predictions.csv", index=False)
    return quality_rows, class_rows, confusion_entries


def build_plot(aggregate: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
    specifications = [
        (0, 0, PROTOCOL_A, "macro_f1", "A1 · Matched corruption — macro-F1"),
        (0, 1, PROTOCOL_B, "macro_f1", "A2 · Clean train / corrupted inference — macro-F1"),
        (1, 0, PROTOCOL_A, "melanoma_recall", "A1 · Matched corruption — melanoma recall"),
        (1, 1, PROTOCOL_B, "melanoma_recall", "A2 · Clean train / corrupted inference — melanoma recall"),
    ]
    colors = matplotlib.colormaps["tab10"](
        np.linspace(0, 1, len(cbm.CONCEPTS))
    )
    for row, col, protocol, metric, title in specifications:
        axis = axes[row, col]
        subset = aggregate[aggregate["protocol"] == protocol]
        for color, concept in zip(colors, cbm.CONCEPTS):
            selected = subset[subset["concept"] == concept].sort_values(
                "corruption_level_percent"
            )
            axis.errorbar(
                selected["corruption_level_percent"],
                selected[f"{metric}_mean"],
                yerr=selected[f"{metric}_std"],
                marker="o",
                capsize=3,
                linewidth=1.5,
                label=concept.replace("_", " "),
                color=color,
            )
        axis.set_title(title)
        axis.set_xlabel("Corrupted concept labels (%)")
        axis.set_ylabel(metric.replace("_", " ").title())
        axis.set_xticks(CORRUPTION_LEVELS)
        axis.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        "Individual-concept corruption sensitivity (validation only)\n"
        "Error bars show standard deviation across five seeds",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    output_dir = make_run_output_dir()
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {output_dir}")
    print(f"Device: {cbm.DEVICE}")
    source = reliability.read_and_validate_source_data()
    train_frame = source["train_frame"]
    valid_frame = source["valid_frame"]
    train_indices = source["train_indices"]
    valid_indices = source["valid_indices"]
    concept_names = source["concept_class_names"]
    concept_counts = source["concept_num_classes"]
    diagnosis_mapping = source["diagnosis_mapping"]
    diagnosis_classes = [
        diagnosis_mapping[class_id] for class_id in range(len(diagnosis_mapping))
    ]

    if len(train_frame) != 413 or len(valid_frame) != 203:
        raise ValueError("Verified splits do not match the required 413/203 sizes")
    if set(train_indices.tolist()) & set(valid_indices.tolist()):
        raise ValueError("Training and validation metadata indices overlap")
    for split_name, frame, expected in (
        ("training", train_frame, train_indices),
        ("validation", valid_frame, valid_indices),
    ):
        if not np.array_equal(
            frame["metadata_index"].to_numpy(dtype=np.int64), expected
        ):
            raise ValueError(f"{split_name} metadata rows do not align with original split")

    clean_train_ids = reliability.class_ids_from_frame(train_frame)
    clean_valid_ids = reliability.class_ids_from_frame(valid_frame)
    reliability.validate_label_matrix(
        "clean training concepts", clean_train_ids, 413, concept_counts
    )
    reliability.validate_label_matrix(
        "clean validation concepts", clean_valid_ids, 203, concept_counts
    )
    clean_train, slices = oracle.build_oracle_features(
        train_frame, concept_names, concept_counts, "training"
    )
    clean_valid, valid_slices = oracle.build_oracle_features(
        valid_frame, concept_names, concept_counts, "validation"
    )
    if slices != valid_slices:
        raise AssertionError("Train and validation feature layouts differ")
    validate_one_hot(clean_train, concept_counts, "clean training features")
    validate_one_hot(clean_valid, concept_counts, "clean validation features")
    train_labels = train_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    valid_labels = valid_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    train_labels_before = train_labels.copy()
    valid_labels_before = valid_labels.copy()
    if not np.isfinite(train_labels).all() or not np.isfinite(valid_labels).all():
        raise ValueError("Diagnosis labels contain non-finite values")

    existing_integrity = json.loads(
        (reliability.BASE_OUTPUT_DIR / "integrity_report.json").read_text(encoding="utf-8")
    )
    if existing_integrity.get("passed") is not True:
        raise ValueError("Completed concept-reliability experiment did not pass integrity")

    history_root = output_dir / "training_history"
    checkpoint_root = output_dir / "checkpoints"
    corruption_root = output_dir / "corruption_labels"
    for folder in (history_root, checkpoint_root, corruption_root):
        folder.mkdir(parents=True, exist_ok=True)

    quality_rows, predictor_class_rows, predictor_confusions = evaluate_concept_predictor(
        source, output_dir
    )
    pd.DataFrame(quality_rows).to_csv(
        output_dir / "concept_prediction_quality.csv", index=False
    )
    pd.DataFrame(predictor_class_rows).to_csv(
        output_dir / "concept_per_class_metrics.csv", index=False
    )

    config = {
        "experiment": "Individual Concept Sensitivity and Reliability Analysis",
        "validation_only": True,
        "device": str(cbm.DEVICE),
        "seeds": list(RUN_SEEDS),
        "corruption_levels_percent": list(CORRUPTION_LEVELS),
        "concept_order": cbm.CONCEPTS,
        "concept_class_names": concept_names,
        "concept_num_classes": concept_counts,
        "feature_dimension": 19,
        "feature_slices": slices,
        "diagnosis_class_order": diagnosis_classes,
        "split_sizes": {"training": 413, "validation": 203},
        "training_protocols": {
            PROTOCOL_A: (
                "One fresh diagnosis head per concept/seed/level; train concepts "
                "and validation concept of only that concept are independently "
                "corrupted at the same level; select by same-level validation macro-F1."
            ),
            PROTOCOL_B: (
                "One fresh clean-trained head per concept/seed; select once on "
                "clean-validation macro-F1 and reuse the fixed head at all inference "
                "corruption levels."
            ),
        },
        "corruption_sampling": {
            "sampling": "one independently seeded generator per seed/level/split/concept",
            "seed_entropy": "[run_seed, level_percent, split_code, concept_position, 20261022]",
            "split_code": {"training": 0, "validation": 1},
            "eligible_cases": "all except one randomly protected exemplar per observed class",
            "changed_count": "round half up(level * eligible_count)",
            "replacement": "uniform valid class other than original class",
            "preserve_observed_class_support": True,
        },
        "diagnosis_head_settings": cast(
            dict[str, Any], source["oracle_config"]
        )["diagnosis_head"],
        "checkpoint_selection": {
            PROTOCOL_A: "macro-F1 on same-level corrupted validation features",
            PROTOCOL_B: "macro-F1 on clean validation features once per concept and seed",
        },
        "actual_concept_predictor": {
            "checkpoint": str(PREDICTOR_CHECKPOINT.relative_to(PROJECT_ROOT)),
            "validation_transform": "project cbm.eval_transform: 224x224 resize, tensor, ImageNet normalization",
            "prediction_procedure": "model.eval(), torch.no_grad(), per-head softmax",
            "test_data_loaded_or_used": False,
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
            "completed_reliability_integrity": str(
                (reliability.BASE_OUTPUT_DIR / "integrity_report.json").relative_to(PROJECT_ROOT)
            ),
            "training_split": str(cbm.SPLIT_FILES["train"]),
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
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "torch_deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        },
        "test_data_loaded_or_used": False,
        "output_directory": str(output_dir),
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (output_dir / "protocol_readme.md").write_text(README, encoding="utf-8")

    all_rows: list[dict[str, object]] = []
    all_class_rows: list[dict[str, object]] = []
    confusion_entries: list[dict[str, object]] = []
    corruption_records: list[dict[str, object]] = []
    training_count = 0
    expected_training_runs = len(cbm.CONCEPTS) * len(RUN_SEEDS) * (
        len(CORRUPTION_LEVELS) + 1
    )
    saved_condition_keys: set[tuple[str, str, int, int]] = set()
    prediction_cache: dict[tuple[str, str, int, int], np.ndarray] = {}

    for concept_position, concept in enumerate(cbm.CONCEPTS):
        for seed in RUN_SEEDS:
            print(f"[{concept}] seed={seed}: preparing paired corruption conditions")
            b_train_history = history_root / PROTOCOL_B / concept / f"seed_{seed}.csv"
            b_checkpoint = checkpoint_root / PROTOCOL_B / concept / f"seed_{seed}.pth"
            b_train_history.parent.mkdir(parents=True, exist_ok=True)
            b_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            b_head, b_epoch, _, _ = reliability.fit_head(
                clean_train,
                train_labels,
                [(0, clean_valid)],
                valid_labels,
                diagnosis_classes,
                seed,
                b_train_history,
                b_checkpoint,
                "clean validation macro-F1, selected once and held fixed",
                PROTOCOL_B,
                0,
            )
            training_count += 1

            for level in CORRUPTION_LEVELS:
                train_corrupted_ids, train_record, train_entropy = make_corruption(
                    clean_train_ids,
                    concept_position,
                    seed,
                    level,
                    0,
                    "training",
                    concept,
                    concept_counts[concept],
                )
                valid_corrupted_ids, valid_record, valid_entropy = make_corruption(
                    clean_valid_ids,
                    concept_position,
                    seed,
                    level,
                    1,
                    "validation",
                    concept,
                    concept_counts[concept],
                )
                if train_entropy == valid_entropy:
                    raise AssertionError("Training and validation RNG streams collided")
                # Recompute to verify seed-stable corruption.
                train_repeat, _, _ = make_corruption(
                    clean_train_ids, concept_position, seed, level, 0,
                    "training", concept, concept_counts[concept],
                )
                valid_repeat, _, _ = make_corruption(
                    clean_valid_ids, concept_position, seed, level, 1,
                    "validation", concept, concept_counts[concept],
                )
                if not np.array_equal(train_corrupted_ids, train_repeat) or not np.array_equal(
                    valid_corrupted_ids, valid_repeat
                ):
                    raise AssertionError("Fixed-seed corruption did not reproduce")
                corruption_records.extend([train_record, valid_record])

                train_features = reliability.build_features_from_ids(
                    train_corrupted_ids, concept_counts
                )
                valid_features = reliability.build_features_from_ids(
                    valid_corrupted_ids, concept_counts
                )
                validate_one_hot(train_features, concept_counts, f"{concept} train {level}%")
                validate_one_hot(valid_features, concept_counts, f"{concept} validation {level}%")
                expected_train_ids = clean_train_ids.copy()
                expected_valid_ids = clean_valid_ids.copy()
                expected_train_ids[:, concept_position] = train_corrupted_ids[:, concept_position]
                expected_valid_ids[:, concept_position] = valid_corrupted_ids[:, concept_position]
                if not np.array_equal(train_corrupted_ids, expected_train_ids) or not np.array_equal(
                    valid_corrupted_ids, expected_valid_ids
                ):
                    raise AssertionError("Individual corruption changed more than its selected block")
                if level == 0 and (
                    not np.array_equal(train_features, clean_train)
                    or not np.array_equal(valid_features, clean_valid)
                ):
                    raise AssertionError("0% corruption differs from clean oracle features")
                if not np.array_equal(train_labels, train_labels_before) or not np.array_equal(
                    valid_labels, valid_labels_before
                ):
                    raise AssertionError("Diagnosis labels changed during concept corruption")

                corruption_dir = corruption_root / concept / f"seed_{seed}"
                corruption_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    corruption_dir / f"level_{level:02d}_training.npz",
                    concept_class_ids=train_corrupted_ids,
                    metadata_indices=train_indices,
                    concepts=np.asarray(cbm.CONCEPTS, dtype=np.str_),
                )
                np.savez_compressed(
                    corruption_dir / f"level_{level:02d}_validation.npz",
                    concept_class_ids=valid_corrupted_ids,
                    metadata_indices=valid_indices,
                    concepts=np.asarray(cbm.CONCEPTS, dtype=np.str_),
                )

                # A2 evaluates the same clean-selected checkpoint at every level.
                b_summary, b_classes, b_confusion = save_diagnosis_evaluation(
                    b_head, valid_features, valid_labels, valid_frame,
                    diagnosis_classes, PROTOCOL_B, concept, level, seed, b_epoch, output_dir,
                )
                all_rows.append(b_summary)
                all_class_rows.extend(b_classes)
                confusion_entries.append(b_confusion)
                prediction_cache[(PROTOCOL_B, concept, seed, level)] = np.asarray(
                    b_summary["macro_f1"], dtype=np.float64
                )
                saved_condition_keys.add((PROTOCOL_B, concept, seed, level))

                # A1 fits a new diagnosis head for each concept/level/seed.
                a_history = (
                    history_root / PROTOCOL_A / concept / f"seed_{seed}" /
                    f"level_{level:02d}.csv"
                )
                a_checkpoint = (
                    checkpoint_root / PROTOCOL_A / concept / f"seed_{seed}" /
                    f"level_{level:02d}.pth"
                )
                a_history.parent.mkdir(parents=True, exist_ok=True)
                a_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                print(
                    f"[{PROTOCOL_A}] concept={concept}, seed={seed}, level={level}% "
                    f"({training_count + 1}/{expected_training_runs})"
                )
                a_head, a_epoch, _, _ = reliability.fit_head(
                    train_features,
                    train_labels,
                    [(level, valid_features)],
                    valid_labels,
                    diagnosis_classes,
                    seed,
                    a_history,
                    a_checkpoint,
                    "same-level corrupted validation macro-F1",
                    PROTOCOL_A,
                    level,
                )
                training_count += 1
                a_summary, a_classes, a_confusion = save_diagnosis_evaluation(
                    a_head, valid_features, valid_labels, valid_frame,
                    diagnosis_classes, PROTOCOL_A, concept, level, seed, a_epoch, output_dir,
                )
                all_rows.append(a_summary)
                all_class_rows.extend(a_classes)
                confusion_entries.append(a_confusion)
                prediction_cache[(PROTOCOL_A, concept, seed, level)] = np.asarray(
                    a_summary["macro_f1"], dtype=np.float64
                )
                saved_condition_keys.add((PROTOCOL_A, concept, seed, level))

            # Exact 0% paired run controls for this concept/seed.
            a_path = (
                output_dir / "predictions" / PROTOCOL_A / concept / f"seed_{seed}" / "level_00.csv"
            )
            b_path = (
                output_dir / "predictions" / PROTOCOL_B / concept / f"seed_{seed}" / "level_00.csv"
            )
            if not np.array_equal(
                pd.read_csv(a_path)["predicted_diagnosis_id"].to_numpy(),
                pd.read_csv(b_path)["predicted_diagnosis_id"].to_numpy(),
            ):
                raise AssertionError(f"A1/A2 clean predictions differ for {concept}, seed {seed}")
            del b_head

    expected_count = 2 * len(cbm.CONCEPTS) * len(RUN_SEEDS) * len(CORRUPTION_LEVELS)
    if len(all_rows) != expected_count or len(saved_condition_keys) != expected_count:
        raise AssertionError(
            f"Expected {expected_count} unique conditions, got {len(all_rows)}"
        )
    if training_count != expected_training_runs:
        raise AssertionError(
            f"Expected {expected_training_runs} trained heads, got {training_count}"
        )

    result_frame = pd.DataFrame(all_rows)
    expected_keys = {
        (protocol, concept, seed, level)
        for protocol in (PROTOCOL_A, PROTOCOL_B)
        for concept in cbm.CONCEPTS
        for seed in RUN_SEEDS
        for level in CORRUPTION_LEVELS
    }
    observed_keys = set(zip(
        result_frame["protocol"],
        result_frame["concept"],
        result_frame["seed"].astype(int),
        result_frame["corruption_level_percent"].astype(int),
    ))
    if observed_keys != expected_keys:
        raise AssertionError("Final metrics have missing or duplicated conditions")
    if not np.isfinite(result_frame[list(METRIC_NAMES)].to_numpy(dtype=np.float64)).all():
        raise AssertionError("Final metric table contains non-finite values")

    result_frame.to_csv(output_dir / "per_seed_metrics.csv", index=False)
    pd.DataFrame(all_class_rows).to_csv(output_dir / "per_class_metrics.csv", index=False)
    pd.DataFrame(corruption_records).to_csv(output_dir / "corruption_counts.csv", index=False)
    (output_dir / "confusion_matrices.json").write_text(
        json.dumps({
            "diagnosis": confusion_entries,
            "concept_predictor": predictor_confusions,
        }, indent=2),
        encoding="utf-8",
    )

    aggregate_rows: list[dict[str, object]] = []
    for protocol in (PROTOCOL_A, PROTOCOL_B):
        for concept in cbm.CONCEPTS:
            for level in CORRUPTION_LEVELS:
                subset = result_frame[
                    (result_frame["protocol"] == protocol)
                    & (result_frame["concept"] == concept)
                    & (result_frame["corruption_level_percent"] == level)
                ]
                if len(subset) != len(RUN_SEEDS):
                    raise AssertionError(f"Incomplete aggregate for {protocol}/{concept}/{level}")
                row: dict[str, object] = {
                    "protocol": protocol,
                    "concept": concept,
                    "corruption_level_percent": level,
                    "seed_count": int(subset["seed"].nunique()),
                }
                for metric in METRIC_NAMES:
                    row[f"{metric}_mean"] = float(subset[metric].mean())
                    row[f"{metric}_std"] = float(subset[metric].std(ddof=0))
                aggregate_rows.append(row)
    aggregate_frame = pd.DataFrame(aggregate_rows)
    aggregate_frame.to_csv(output_dir / "aggregate_metrics.csv", index=False)

    baseline_metrics = result_frame[
        result_frame["corruption_level_percent"] == 0
    ][["protocol", "concept", "seed", *METRIC_NAMES]].rename(
        columns={metric: f"clean_{metric}" for metric in METRIC_NAMES}
    )
    relative_frame = result_frame.merge(
        baseline_metrics, on=["protocol", "concept", "seed"], validate="many_to_one"
    )
    for metric in METRIC_NAMES:
        relative_frame[f"delta_{metric}"] = (
            relative_frame[metric] - relative_frame[f"clean_{metric}"]
        )
    relative_frame.to_csv(output_dir / "relative_to_clean.csv", index=False)

    ranking_rows: list[dict[str, object]] = []
    degraded = relative_frame[relative_frame["corruption_level_percent"] > 0].copy()
    degraded["macro_f1_degradation"] = -degraded["delta_macro_f1"]
    for protocol in (PROTOCOL_A, PROTOCOL_B):
        protocol_degraded = degraded[degraded["protocol"] == protocol]
        means = protocol_degraded.groupby("concept")["macro_f1_degradation"].mean()
        ordered = means.sort_values(ascending=False)
        for rank, (concept, average_drop) in enumerate(ordered.items(), start=1):
            group = protocol_degraded[protocol_degraded["concept"] == concept]
            at_fifty = group[group["corruption_level_percent"] == 50]
            ranking_rows.append({
                "protocol": protocol,
                "rank": rank,
                "concept": concept,
                "mean_macro_f1_degradation_across_10_to_50_percent": float(average_drop),
                "std_macro_f1_degradation_across_seed_level_runs": float(
                    group["macro_f1_degradation"].std(ddof=0)
                ),
                "mean_macro_f1_degradation_at_50_percent": float(
                    at_fifty["macro_f1_degradation"].mean()
                ),
                "std_macro_f1_degradation_at_50_percent": float(
                    at_fifty["macro_f1_degradation"].std(ddof=0)
                ),
                "interpretation": (
                    "Conditional on this validation set, diagnosis head, corruption "
                    "mechanism, and protocol; not clinical feature importance."
                ),
            })
    ranking_frame = pd.DataFrame(ranking_rows)
    ranking_frame.to_csv(output_dir / "concept_sensitivity_ranking.csv", index=False)
    build_plot(aggregate_frame, output_dir / "individual_concept_sensitivity.png")

    count_frame = pd.DataFrame(corruption_records)
    if len(count_frame) != len(cbm.CONCEPTS) * len(RUN_SEEDS) * len(CORRUPTION_LEVELS) * 2:
        raise AssertionError("Corruption count records do not cover all concept/split/seed/levels")
    if (count_frame[count_frame["corruption_level_percent"] == 0]["actual_changed_count"] != 0).any():
        raise AssertionError("0% corruption changed one or more labels")
    if not np.array_equal(train_labels, train_labels_before) or not np.array_equal(
        valid_labels, valid_labels_before
    ):
        raise AssertionError("Diagnosis targets changed")
    if any(entry["total"] != 203 for entry in confusion_entries):
        raise AssertionError("A diagnosis confusion matrix total does not equal 203")

    integrity = {
        "passed": True,
        "training_cases": 413,
        "validation_cases": 203,
        "train_metadata_indices_match_original_split": True,
        "validation_metadata_indices_match_original_split": True,
        "train_validation_overlap": False,
        "verified_concept_order": cbm.CONCEPTS,
        "concept_feature_dimension": 19,
        "one_hot_blocks_valid": True,
        "only_selected_concept_block_corrupted": True,
        "all_corrupted_labels_valid_and_different": True,
        "zero_corruption_exactly_matches_clean_features": True,
        "training_and_validation_corruptions_use_independent_streams": True,
        "fixed_seed_corruption_reproducible": True,
        "diagnosis_labels_unchanged": True,
        "all_expected_protocol_concept_seed_level_conditions_present": len(observed_keys) == expected_count,
        "unique_training_runs": training_count,
        "expected_training_runs": expected_training_runs,
        "all_metrics_finite": True,
        "all_confusion_matrices_total_203": True,
        "actual_concept_predictor_evaluated_on_validation_only": True,
        "predictor_validation_case_count": len(valid_frame),
        "test_images_or_labels_loaded_or_used": False,
        "existing_artifacts_modified": False,
        "destination": str(output_dir),
    }
    (output_dir / "integrity_report.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    summary = {
        "experiment": "Individual Concept Sensitivity and Reliability Analysis",
        "validation_only": True,
        "integrity_passed": True,
        "run_directory": str(output_dir),
        "trained_head_count": training_count,
        "condition_count": expected_count,
        "concept_prediction_quality": quality_rows,
        "sensitivity_ranking": ranking_rows,
        "limitations": [
            "Oracle concepts are not available to a deployed model at inference.",
            "Synthetic corruption is not equivalent to actual concept predictor errors.",
            "Importance rankings are conditional on the dataset, model, intervention, and protocol.",
            "These rankings are not clinical feature importance claims.",
            "The study does not establish clinical utility, clinical safety, or superiority over an image-only baseline.",
        ],
    }
    (output_dir / "sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nIndividual concept sensitivity experiment completed.")
    print(f"Output: {output_dir}")
    print("Integrity: passed; only original training and validation data were used.")
    print("Concept predictor ground-truth comparison: validation inference completed.")
    print("No test images or labels were loaded or used.")
    print("\nActual validation concept prediction quality:")
    print(pd.DataFrame(quality_rows)[["concept", "accuracy", "macro_f1"]].to_string(index=False))
    print("\nConcept ranking (smaller rank number indicates larger average macro-F1 degradation):")
    print(ranking_frame[[
        "protocol", "rank", "concept",
        "mean_macro_f1_degradation_across_10_to_50_percent",
        "std_macro_f1_degradation_across_seed_level_runs",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
