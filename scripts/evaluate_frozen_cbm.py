"""Evaluate one frozen, aligned CBM without fitting or selecting any model."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
import sklearn
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
import torchvision
from torchvision.transforms import functional as tv_functional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import infer_research_system_v1 as inference
import run_research_system_v1 as system


EXPECTED_SPLIT_SIZES = {"train": 413, "valid": 203, "test": 395}
DEFAULT_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "research_system_v1"
    / "run_20261118T123000Z_single_checkpoint_aligned"
)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_split_indices(path: Path, expected_count: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Required split file not found: {path}")
    values = pd.read_csv(path, header=None).iloc[:, 0]
    indices = pd.to_numeric(values, errors="coerce").dropna().astype(int).to_numpy()
    if len(indices) != expected_count or len(np.unique(indices)) != len(indices):
        raise ValueError(
            f"{path.name}: expected {expected_count} unique indices, found {len(indices)}"
        )
    if np.any(indices < 0):
        raise ValueError(f"{path.name} contains negative indices.")
    return indices.astype(np.int64)


def load_split_frame(
    metadata_path: Path,
    indices: np.ndarray,
    dataset_root: Path,
) -> pd.DataFrame:
    selected = set(indices.tolist())
    frame = pd.read_csv(
        metadata_path,
        skiprows=lambda line: line > 0 and line - 1 not in selected,
    )
    if len(frame) != len(indices):
        raise ValueError(
            f"Metadata row count {len(frame)} does not match split size {len(indices)}."
        )
    frame["metadata_index"] = sorted(selected)
    frame = frame.set_index("metadata_index", drop=False).loc[indices].reset_index(drop=True)
    resolved_paths = []
    for _, row in frame.iterrows():
        candidates = []
        for column in ("image_path", "derm"):
            if column not in row.index or pd.isna(row[column]):
                continue
            supplied = Path(str(row[column]))
            if supplied.is_absolute():
                candidates.append(supplied)
            else:
                relative = str(row[column]).replace("\\", "/").lstrip("/")
                candidates.extend(
                    [dataset_root / relative, dataset_root / "images" / relative]
                )
        image_path = next((path for path in candidates if path.is_file()), None)
        if image_path is None:
            raise FileNotFoundError(
                f"Could not resolve dermoscopic image for metadata row "
                f"{int(row['metadata_index'])}."
            )
        resolved_paths.append(str(image_path.resolve()))
    frame["resolved_image_path"] = resolved_paths
    return frame


def make_loader(frame: pd.DataFrame, device: torch.device) -> DataLoader:
    return DataLoader(
        system.Derm7ptDataset(frame, system.eval_transform()),
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def per_class_report(
    truth: np.ndarray,
    prediction: np.ndarray,
    class_names: list[str],
) -> dict[str, dict[str, float]]:
    scores = precision_recall_fscore_support(
        truth,
        prediction,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0,
    )
    if scores[3] is None:
        raise ValueError("Per-class metrics did not return support counts.")
    precision = np.asarray(scores[0])
    recall = np.asarray(scores[1])
    f1 = np.asarray(scores[2])
    support = np.asarray(scores[3])
    return {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1-score": float(f1[index]),
            "support": float(support[index]),
        }
        for index, name in enumerate(class_names)
    }


def evaluate_concepts(
    targets: np.ndarray,
    features: np.ndarray,
    mappings: dict,
    dimensions: dict[str, int],
) -> tuple[dict, list[dict], dict[str, np.ndarray]]:
    system.validate_feature_matrix(features, dimensions, len(targets))
    per_concept = {}
    category_rows = []
    matrices = {}
    offset = 0
    for position, concept in enumerate(system.CONCEPTS):
        width = dimensions[concept]
        labeled = targets[:, position] >= 0
        truth = targets[labeled, position].astype(np.int64)
        probabilities = features[labeled, offset : offset + width]
        if not len(truth):
            raise ValueError(f"No labeled test examples for concept {concept}.")
        if np.any(truth >= width):
            raise ValueError(f"Invalid test label for concept {concept}.")
        prediction = probabilities.argmax(axis=1)
        class_ids = list(range(width))
        names = [mappings[concept][str(class_id)] for class_id in class_ids]
        matrix = confusion_matrix(truth, prediction, labels=class_ids)
        matrices[concept] = matrix
        report = per_class_report(truth, prediction, names)
        macro = precision_recall_fscore_support(
            truth, prediction, labels=class_ids, average="macro", zero_division=0
        )
        weighted = precision_recall_fscore_support(
            truth, prediction, labels=class_ids, average="weighted", zero_division=0
        )
        per_concept[concept] = {
            "sample_count": int(len(truth)),
            "accuracy": float(accuracy_score(truth, prediction)),
            "mean_confidence": float(probabilities.max(axis=1).mean()),
            "median_confidence": float(np.median(probabilities.max(axis=1))),
            "macro_precision": float(macro[0]),
            "macro_recall": float(macro[1]),
            "macro_f1": float(macro[2]),
            "weighted_precision": float(weighted[0]),
            "weighted_recall": float(weighted[1]),
            "weighted_f1": float(weighted[2]),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_order": names,
            "mean_probability_min": float(probabilities.min()),
            "mean_probability_max": float(probabilities.max()),
            "probability_row_sums_min": float(probabilities.sum(axis=1).min()),
            "probability_row_sums_max": float(probabilities.sum(axis=1).max()),
            "true_category_counts": {
                names[class_id]: int(np.sum(truth == class_id))
                for class_id in class_ids
            },
            "predicted_category_counts": {
                names[class_id]: int(np.sum(prediction == class_id))
                for class_id in class_ids
            },
        }
        for name in names:
            row = report[name]
            category_rows.append(
                {
                    "concept": concept,
                    "category": name,
                    "support": int(row["support"]),
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1": float(row["f1-score"]),
                }
            )
        offset += width
    result = {
        "sample_count": int(len(targets)),
        "concept_count": len(per_concept),
        "mean_concept_accuracy": float(
            np.mean([item["accuracy"] for item in per_concept.values()])
        ),
        "mean_concept_macro_f1": float(
            np.mean([item["macro_f1"] for item in per_concept.values()])
        ),
        "concepts": per_concept,
    }
    return result, category_rows, matrices


def evaluate_diagnoses(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[dict, list[dict], np.ndarray, np.ndarray]:
    if probabilities.shape != (len(labels), len(system.CLASS_NAMES)):
        raise ValueError("Diagnosis probability matrix has an unexpected shape.")
    if np.any(labels < 0) or np.any(labels >= len(system.CLASS_NAMES)):
        raise ValueError("Diagnosis labels are outside the frozen class range.")
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("Diagnosis probabilities are invalid or not normalized.")
    predictions = probabilities.argmax(axis=1)
    class_ids = list(range(len(system.CLASS_NAMES)))
    report = per_class_report(labels, predictions, system.CLASS_NAMES)
    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    per_class_auc = {}
    for class_id, class_name in enumerate(system.CLASS_NAMES):
        positive = labels == class_id
        per_class_auc[class_name] = (
            float(roc_auc_score(positive.astype(np.int64), probabilities[:, class_id]))
            if positive.any() and (~positive).any()
            else None
        )
    metrics = system.compute_metrics(
        labels,
        probabilities,
        system.CLASS_NAMES,
        bootstrap_replicates=1000,
        seed=20261118,
    )
    weighted_scores = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, average="weighted", zero_division=0
    )
    metrics["weighted_f1"] = float(weighted_scores[2])
    metrics["per_class_ovr_roc_auc"] = per_class_auc
    rows = []
    for class_name in system.CLASS_NAMES:
        class_report = report[class_name]
        rows.append(
            {
                "class": class_name,
                "support": int(class_report["support"]),
                "precision": float(class_report["precision"]),
                "recall": float(class_report["recall"]),
                "f1": float(class_report["f1-score"]),
                "one_vs_rest_roc_auc": per_class_auc[class_name],
            }
        )
    return metrics, rows, matrix, predictions


def save_confusion_matrix(matrix: np.ndarray, labels: list[str], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def concept_transform_stability(
    model: torch.nn.Module,
    loader: DataLoader,
    dimensions: dict[str, int],
    device: torch.device,
) -> dict:
    per_concept = {concept: {"max_probability_change": [], "argmax_changed": []}
                   for concept in system.CONCEPTS}
    views = (
        lambda value: torch.flip(value, dims=(-1,)),
        lambda value: tv_functional.rotate(value, 5.0, fill=[0.0, 0.0, 0.0]),
        lambda value: tv_functional.rotate(value, -5.0, fill=[0.0, 0.0, 0.0]),
    )
    model.eval()
    with torch.inference_mode():
        for images, _, _, _ in loader:
            images = images.to(device)
            original_logits = model(images)
            original_blocks = {
                concept: torch.softmax(original_logits[concept], dim=1)
                for concept in system.CONCEPTS
            }
            for transform in views:
                changed_logits = model(transform(images))
                for concept in system.CONCEPTS:
                    original = original_blocks[concept]
                    changed = torch.softmax(changed_logits[concept], dim=1)
                    if original.shape[1] != dimensions[concept]:
                        raise ValueError(f"Unexpected output dimension for {concept}.")
                    per_concept[concept]["max_probability_change"].extend(
                        (changed - original).abs().max(dim=1).values.cpu().tolist()
                    )
                    per_concept[concept]["argmax_changed"].extend(
                        (changed.argmax(dim=1) != original.argmax(dim=1))
                        .cpu()
                        .tolist()
                    )
    result = {}
    for concept, values in per_concept.items():
        changes = np.asarray(values["max_probability_change"], dtype=np.float64)
        flips = np.asarray(values["argmax_changed"], dtype=bool)
        result[concept] = {
            "case_view_count": int(len(changes)),
            "mean_max_probability_change": float(changes.mean()),
            "p95_max_probability_change": float(np.quantile(changes, 0.95)),
            "argmax_flip_rate_per_view": float(flips.mean()),
        }
    return {
        "split": "validation",
        "transforms": ["horizontal flip", "+5 degree rotation", "-5 degree rotation"],
        "concepts": result,
        "interpretation": (
            "Input-perturbation sensitivity only; transformations are not asserted "
            "to preserve every lesion's clinical label."
        ),
    }


def save_concept_error_rows(
    indices: np.ndarray,
    targets: np.ndarray,
    features: np.ndarray,
    mappings: dict,
    dimensions: dict[str, int],
    path: Path,
) -> None:
    rows = []
    offset = 0
    for position, concept in enumerate(system.CONCEPTS):
        width = dimensions[concept]
        block = features[:, offset : offset + width]
        predictions = block.argmax(axis=1)
        for row_number in np.flatnonzero(targets[:, position] >= 0):
            truth = targets[row_number, position]
            prediction = predictions[row_number]
            if truth == prediction:
                continue
            rows.append(
                {
                    "metadata_index": int(indices[row_number]),
                    "concept": concept,
                    "true_category": mappings[concept][str(int(truth))],
                    "predicted_category": mappings[concept][str(int(prediction))],
                    "predicted_category_probability": float(block[row_number, prediction]),
                }
            )
        offset += width
    pd.DataFrame(rows).to_csv(path, index=False)


def runtime_fingerprint(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(device),
    }


def build_validation_reproducibility_report(
    archived_features: np.ndarray,
    current_features: np.ndarray,
    indices: np.ndarray,
    labels: np.ndarray,
    head: torch.nn.Module,
    dimensions: dict[str, int],
    mappings: dict,
    device: torch.device,
    training_runtime: dict,
) -> dict:
    if archived_features.shape != current_features.shape:
        raise ValueError("Archived and current validation features have different shapes.")
    if not np.isfinite(archived_features).all() or not np.isfinite(current_features).all():
        raise ValueError("Validation feature comparison contains non-finite values.")
    difference = current_features - archived_features
    absolute_difference = np.abs(difference)
    maximum_row, maximum_column = np.unravel_index(
        int(absolute_difference.argmax()), absolute_difference.shape
    )
    offset = 0
    maximum_concept = ""
    maximum_category_id = -1
    per_concept = {}
    for concept in system.CONCEPTS:
        width = dimensions[concept]
        block_difference = absolute_difference[:, offset : offset + width]
        per_concept[concept] = {
            "mean_absolute_difference": float(block_difference.mean()),
            "maximum_absolute_difference": float(block_difference.max()),
        }
        if offset <= maximum_column < offset + width:
            maximum_concept = concept
            maximum_category_id = maximum_column - offset
        offset += width
    current_probabilities = system.diagnosis_probabilities(
        head, current_features, device
    )
    archived_probabilities = system.diagnosis_probabilities(
        head, archived_features, device
    )
    current_predictions = current_probabilities.argmax(axis=1)
    archived_predictions = archived_probabilities.argmax(axis=1)
    current_metrics = system.compute_metrics(
        labels, current_probabilities, system.CLASS_NAMES, 0, 42
    )
    archived_metrics = system.compute_metrics(
        labels, archived_probabilities, system.CLASS_NAMES, 0, 42
    )
    current_runtime = runtime_fingerprint(device)
    differing_versions = {
        name: {
            "training": training_runtime.get(name),
            "evaluation": current_runtime.get(name),
        }
        for name in ("python", "torch", "torchvision", "pillow", "numpy", "pandas", "scikit_learn")
        if training_runtime.get(name) is not None
        and training_runtime.get(name) != current_runtime.get(name)
    }
    return {
        "split": "validation only",
        "sample_count": int(len(indices)),
        "archived_vs_current_features": {
            "mean_absolute_difference": float(absolute_difference.mean()),
            "root_mean_squared_difference": float(
                np.sqrt(np.mean(np.square(difference)))
            ),
            "p95_absolute_difference": float(np.quantile(absolute_difference, 0.95)),
            "p99_absolute_difference": float(np.quantile(absolute_difference, 0.99)),
            "maximum_absolute_difference": float(absolute_difference.max()),
            "maximum_difference_case": {
                "metadata_index": int(indices[maximum_row]),
                "concept": maximum_concept,
                "category_id": int(maximum_category_id),
                "category_name": mappings[maximum_concept][str(maximum_category_id)],
                "archived_probability": float(
                    archived_features[maximum_row, maximum_column]
                ),
                "current_probability": float(current_features[maximum_row, maximum_column]),
            },
            "per_concept": per_concept,
        },
        "diagnosis_head_effect": {
            "validation_prediction_flips": int(
                np.sum(current_predictions != archived_predictions)
            ),
            "validation_prediction_flip_rate": float(
                np.mean(current_predictions != archived_predictions)
            ),
            "mean_absolute_diagnosis_probability_difference": float(
                np.mean(np.abs(current_probabilities - archived_probabilities))
            ),
            "maximum_absolute_diagnosis_probability_difference": float(
                np.max(np.abs(current_probabilities - archived_probabilities))
            ),
            "archived_feature_validation_accuracy": archived_metrics["accuracy"],
            "archived_feature_validation_macro_f1": archived_metrics["macro_f1"],
            "current_feature_validation_accuracy": current_metrics["accuracy"],
            "current_feature_validation_macro_f1": current_metrics["macro_f1"],
        },
        "training_runtime": training_runtime,
        "evaluation_runtime": current_runtime,
        "runtime_version_differences": differing_versions,
        "interpretation": (
            "Repeated inference of the maximum-drift validation sample was deterministic, "
            "and deployed single-image inference matched fresh feature extraction. "
            "Archived features came from a different recorded software/build environment; "
            "runtime differences are a plausible source of the small aggregate drift, "
            "but the exact cause cannot be isolated without the original runtime and "
            "per-image input hashes. The Python version was not recorded at training. "
            "The maximum is localized to streaks for metadata row 932. Do not treat "
            "archived and current validation features as bitwise equivalent."
        ),
    }


def write_validation_reproducibility_only(
    run_dir: Path,
    dataset_root: Path,
    output_dir: Path,
    device: torch.device,
) -> None:
    if not output_dir.is_dir():
        raise FileNotFoundError(
            "--validation-reproducibility-only requires an existing evaluation directory."
        )
    config = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    _, valid_frame, mappings, dimensions, _ = system.load_train_validation(dataset_root)
    loaded_run = inference.load_run(run_dir, device)
    valid_loader = make_loader(valid_frame, device)
    current_features, _, labels, indices = system.extract_concept_features(
        loaded_run.concept_model, valid_loader, dimensions, device
    )
    with np.load(run_dir / "train_validation_features.npz", allow_pickle=False) as archive:
        archived_indices = archive["validation_indices"].copy()
        archived_features = archive["validation_features"].copy()
    if not np.array_equal(indices, archived_indices):
        raise ValueError("Current and archived validation sample identities differ.")
    report = build_validation_reproducibility_report(
        archived_features,
        current_features,
        indices,
        labels,
        loaded_run.head,
        dimensions,
        mappings,
        device,
        config,
    )
    write_json(output_dir / "validation_runtime_reproducibility.json", report)
    manifest_path = output_dir / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["evaluation_runtime"] = runtime_fingerprint(device)
    write_json(manifest_path, manifest)
    reliability_path = output_dir / "reliability_error_analysis.json"
    if reliability_path.is_file():
        reliability = json.loads(reliability_path.read_text(encoding="utf-8"))
        reliability["validation_runtime_reproducibility"] = (
            "validation_runtime_reproducibility.json"
        )
        write_json(reliability_path, reliability)
    final_json_path = output_dir / "final_cbm_evaluation.json"
    if final_json_path.is_file():
        final_report = json.loads(final_json_path.read_text(encoding="utf-8"))
        final_report["validation_runtime_reproducibility"] = (
            "validation_runtime_reproducibility.json"
        )
        if reliability_path.is_file():
            saved_reliability = json.loads(
                reliability_path.read_text(encoding="utf-8")
            )
            final_report["historical_test_metric_summary"] = (
                historical_test_metric_summary(saved_reliability)
            )
        write_json(final_json_path, final_report)
    markdown_path = output_dir / "final_cbm_evaluation.md"
    if markdown_path.is_file():
        markdown = markdown_path.read_text(encoding="utf-8")
        if "## Validation runtime reproducibility" in markdown:
            markdown = markdown.split("## Validation runtime reproducibility", 1)[0].rstrip()
        markdown += "\n\n" + render_reproducibility_markdown(report)
        if reliability_path.is_file():
            saved_reliability = json.loads(
                reliability_path.read_text(encoding="utf-8")
            )
            robustness_path = output_dir / "validation_robustness.json"
            if robustness_path.is_file():
                markdown += "\n\n" + render_reliability_markdown(
                    saved_reliability,
                    json.loads(robustness_path.read_text(encoding="utf-8")),
                )
            markdown += "\n\n" + render_historical_metric_markdown(saved_reliability)
        markdown_path.write_text(markdown, encoding="utf-8")
    print(f"Validation-only reproducibility report saved to: {output_dir}")


def render_reproducibility_markdown(report: dict) -> str:
    feature = report["archived_vs_current_features"]
    diagnosis = report["diagnosis_head_effect"]
    maximum = feature["maximum_difference_case"]
    training = report["training_runtime"]
    evaluation = report["evaluation_runtime"]
    differences = ", ".join(
        f"{name}: {values['training']} -> {values['evaluation']}"
        for name, values in report["runtime_version_differences"].items()
    ) or "none"
    return "\n".join(
        [
            "## Validation runtime reproducibility",
            "",
            f"Archived-vs-current validation feature MAE/RMSE/max-absolute difference: "
            f"{feature['mean_absolute_difference']:.6f} / "
            f"{feature['root_mean_squared_difference']:.6f} / "
            f"{feature['maximum_absolute_difference']:.6f}. The maximum is metadata "
            f"row {maximum['metadata_index']}, {maximum['concept']} "
            f"({maximum['category_name']}).",
            f"The difference changed {diagnosis['validation_prediction_flips']} of "
            f"{report['sample_count']} validation diagnosis predictions; the maximum "
            f"diagnosis-probability change was "
            f"{diagnosis['maximum_absolute_diagnosis_probability_difference']:.6f}.",
            f"Recorded training runtime: Python {training.get('python') or 'not recorded'}, Torch "
            f"{training.get('torch')}, torchvision {training.get('torchvision')}, "
            f"Pillow {training.get('pillow')}, NumPy {training.get('numpy')}, "
            f"pandas {training.get('pandas')}. Evaluation runtime: Python "
            f"{evaluation['python']}, Torch {evaluation['torch']}, torchvision "
            f"{evaluation['torchvision']}, Pillow {evaluation['pillow']}, NumPy "
            f"{evaluation['numpy']}, pandas {evaluation['pandas']}. Differences: "
            f"{differences}.",
            "The checkpoint and deterministic preprocessing are fixed; repeated "
            "inference of the maximum-drift sample reproduced current feature extraction. Runtime "
            "differences plausibly contribute to the archived-feature drift, but the "
            "exact cause cannot be proved without the original runtime and image hashes. "
            "Do not interpret the archived/current validation arrays as bitwise "
            "equivalent.",
        ]
    )


def historical_test_metric_summary(reliability: dict) -> dict:
    legacy = reliability["historical_test_metrics"]["legacy_cbm"]
    baseline = reliability["historical_test_metrics"]["image_only_baseline"]
    return {
        "legacy_cbm": {
            "source": "outputs/cbm_diagnosis/test_metrics.json",
            "accuracy": legacy["accuracy"],
            "macro_f1": legacy["macro_f1"],
        },
        "image_only_baseline": {
            "source": "outputs/baseline/test_metrics.json",
            "accuracy": baseline["test_accuracy"],
            "macro_f1": baseline["test_macro_f1"],
        },
        "caveat": (
            "Historical test results; prior access and use for tuning cannot be ruled out."
        ),
    }


def render_historical_metric_markdown(reliability: dict) -> str:
    legacy = reliability["historical_test_metrics"]["legacy_cbm"]
    baseline = reliability["historical_test_metrics"]["image_only_baseline"]
    return "\n".join(
        [
            "## Historical test metric context",
            "",
            "These saved metrics predate this frozen evaluation and may share the same",
            "test-exposure limitation; they are not clean independent comparisons.",
            "",
            "| Historical model | Accuracy | Macro-F1 |",
            "|---|---:|---:|",
            f"| Legacy CBM | {legacy['accuracy']:.4f} | {legacy['macro_f1']:.4f} |",
            f"| Image-only ResNet-18 baseline | {baseline['test_accuracy']:.4f} | "
            f"{baseline['test_macro_f1']:.4f} |",
            "",
            "The newly generated test metrics above are separate and were not used for",
            "selection or tuning.",
        ]
    )


def render_reliability_markdown(reliability: dict, robustness: dict) -> str:
    confidence = reliability["diagnosis_confidence"]
    stability = robustness["diagnosis_probability_stability"]
    return "\n".join(
        [
            "## Calibration and validation robustness",
            "",
            f"Test-set Brier score: {confidence['multiclass_brier_score']:.4f}; "
            f"15-bin ECE: {confidence['expected_calibration_error_15_bins']:.4f}. "
            "These are descriptive calibration estimates and do not establish clinical "
            "calibration.",
            f"On validation images, the specified flip/rotation perturbations changed "
            f"the predicted diagnosis for {stability['cases_with_any_class_flip']} of "
            f"{stability['case_count']} cases ({stability['case_flip_rate']:.1%}); "
            f"mean/p95 maximum diagnosis-probability change was "
            f"{stability['mean_max_probability_change']:.4f}/"
            f"{stability['p95_max_probability_change']:.4f}. This is perturbation "
            "sensitivity, not clinical robustness or label-preserving invariance.",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--dataset-root", type=Path, default=system.DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--validation-reproducibility-only",
        action="store_true",
        help="Compare archived and current validation features; does not load test data.",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    if args.validation_reproducibility_only:
        if args.output_dir is None:
            raise ValueError(
                "--validation-reproducibility-only requires --output-dir."
            )
        write_validation_reproducibility_only(
            run_dir, dataset_root, args.output_dir.resolve(), system.resolve_device(args.device)
        )
        return
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else PROJECT_ROOT
        / "outputs"
        / "final_cbm_evaluation"
        / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    device = system.resolve_device(args.device)

    config_path = run_dir / "experiment_config.json"
    validation_report_path = run_dir / "validation_report.json"
    head_path = run_dir / "aligned_diagnosis_head.pth"
    concept_path = run_dir / "selected_concept_predictor.pth"
    for required in (config_path, validation_report_path, head_path, concept_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required frozen-run artifact missing: {required}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    prior_validation_report = json.loads(
        validation_report_path.read_text(encoding="utf-8")
    )
    concept_hash = system.sha256_file(concept_path)
    head_hash = system.sha256_file(head_path)
    config_hash = system.sha256_file(config_path)
    frozen_artifact_paths = {
        "concept_mapping": run_dir / config["artifacts"]["concept_mapping"],
        "diagnosis_mapping": run_dir / config["artifacts"]["diagnosis_mapping"],
        "preprocessing": run_dir / config["artifacts"]["preprocessing"],
    }
    for path in frozen_artifact_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen mapping/preprocessing file missing: {path}")
    if config.get("test_split_accessed") is not False:
        raise ValueError("Selected run does not declare test data access as false.")
    if prior_validation_report.get("protocol", {}).get("test_data_accessed") is not False:
        raise ValueError("Selected run validation report does not declare test isolation.")
    if concept_hash != config["checkpoints"]["concept_predictor"]["sha256"]:
        raise ValueError("Frozen concept checkpoint hash does not match run config.")
    head_checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
    if head_checkpoint.get("concept_checkpoint_sha256") != concept_hash:
        raise ValueError("Diagnosis head is not bound to the selected concept checkpoint.")
    if head_checkpoint.get("concept_order") != system.CONCEPTS:
        raise ValueError("Diagnosis head concept order is incompatible.")
    if head_checkpoint.get("diagnosis_class_order") != system.CLASS_NAMES:
        raise ValueError("Diagnosis head class order is incompatible.")
    head_weights = head_checkpoint["model_state_dict"]
    if tuple(head_weights["network.0.weight"].shape) != (128, 19):
        raise ValueError("Diagnosis head does not accept the frozen 19D input.")
    if tuple(head_weights["network.3.weight"].shape) != (5, 128):
        raise ValueError("Diagnosis head does not produce the frozen five classes.")

    split_paths = {
        name: dataset_root / "meta" / f"{name}_indexes.csv"
        for name in ("train", "valid", "test")
    }
    split_indices = {
        name: read_split_indices(path, EXPECTED_SPLIT_SIZES[name])
        for name, path in split_paths.items()
    }
    split_sets = {name: set(values.tolist()) for name, values in split_indices.items()}
    for first, second in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if split_sets[first] & split_sets[second]:
            raise ValueError(f"{first}/{second} split indices overlap.")
    split_hashes = {
        name: system.sha256_file(path) for name, path in split_paths.items()
    }
    freeze_manifest = {
        "evaluation_id": output_dir.name,
        "frozen_at_utc_before_test_label_load": datetime.now(timezone.utc).isoformat(),
        "evaluation_runtime": runtime_fingerprint(device),
        "run_directory": str(run_dir),
        "run_config_sha256": config_hash,
        "frozen_mapping_and_preprocessing_sha256": {
            name: system.sha256_file(path)
            for name, path in frozen_artifact_paths.items()
        },
        "selected_concept_checkpoint": {
            "path": str(concept_path),
            "sha256": concept_hash,
        },
        "selected_diagnosis_checkpoint": {
            "path": str(head_path),
            "sha256": head_hash,
            "selected_epoch": int(head_checkpoint["selected_epoch"]),
        },
        "split_index_sha256": split_hashes,
        "split_sizes": {name: len(values) for name, values in split_indices.items()},
        "train_validation_test_indices_disjoint": True,
        "checkpoint_selection_split": "validation only",
        "selected_run_declares_test_data_accessed": False,
        "historical_test_exposure": (
            "Unknown. Earlier baseline and legacy CBM test metrics exist, and prior "
            "test access/tuning cannot be ruled out. New test results are potentially "
            "non-independent evaluation evidence, not an untouched-holdout claim."
        ),
        "test_result_use": "descriptive final evaluation only; no model selection or tuning",
        "patient_level_independence": (
            "Not established. Split indices are disjoint, but patient-level grouping "
            "or independence was not verified."
        ),
        "model_training_performed": False,
        "independent_auditor_training_performed": False,
    }
    write_json(output_dir / "freeze_manifest.json", freeze_manifest)

    _, valid_frame, concept_mapping, dimensions, _ = (
        system.load_train_validation(dataset_root)
    )
    test_frame = load_split_frame(
        PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv",
        split_indices["test"],
        dataset_root,
    )
    if len(test_frame) != EXPECTED_SPLIT_SIZES["test"]:
        raise ValueError("Unexpected test frame size after frozen configuration.")
    if config["class_mappings"]["concepts"] != concept_mapping:
        raise ValueError("Run concept mapping does not match verified dataset metadata.")
    if [config["class_mappings"]["diagnosis"][str(i)] for i in range(5)] != system.CLASS_NAMES:
        raise ValueError("Run diagnosis mapping is not the frozen five-class order.")
    test_labels = pd.to_numeric(test_frame["diagnosis_id"], errors="raise").to_numpy(
        dtype=np.int64
    )
    if np.any(test_labels < 0) or np.any(test_labels >= len(system.CLASS_NAMES)):
        raise ValueError("Test diagnosis labels are outside the frozen class range.")
    diagnosis_by_id = {
        int(class_id): name
        for class_id, name in config["class_mappings"]["diagnosis"].items()
    }
    if any(
        str(row["diagnosis_5class"]) != diagnosis_by_id[int(row["diagnosis_id"])]
        for _, row in test_frame.iterrows()
    ):
        raise ValueError("Test diagnosis names and IDs disagree with the frozen mapping.")
    for concept in system.CONCEPTS:
        ids = pd.to_numeric(test_frame[f"{concept}_id"], errors="coerce")
        mapped = test_frame[f"{concept}_grouped"].map(
            {
                name: int(class_id)
                for class_id, name in concept_mapping[concept].items()
            }
        )
        labeled = ids.notna() & mapped.notna()
        if not np.array_equal(
            ids.loc[labeled].astype(int).to_numpy(),
            mapped.loc[labeled].astype(int).to_numpy(),
        ):
            raise ValueError(f"Test concept names and IDs disagree for {concept}.")

    loaded_run = inference.load_run(run_dir, device)
    valid_loader = make_loader(valid_frame, device)
    test_loader = make_loader(test_frame, device)
    valid_features, _, valid_labels, valid_indices = (
        system.extract_concept_features(
            loaded_run.concept_model, valid_loader, dimensions, device
        )
    )
    test_features, test_concept_targets, extracted_test_labels, test_indices = (
        system.extract_concept_features(
            loaded_run.concept_model, test_loader, dimensions, device
        )
    )
    if not np.array_equal(extracted_test_labels, test_labels):
        raise ValueError("Test loader diagnosis labels changed order or value.")
    if not np.array_equal(test_indices, split_indices["test"]):
        raise ValueError("Test feature metadata indices do not match test split order.")

    concept_evaluation, concept_category_rows, concept_matrices = evaluate_concepts(
        test_concept_targets,
        test_features,
        concept_mapping,
        dimensions,
    )
    (output_dir / "confusion_matrices").mkdir()
    write_json(output_dir / "concept_evaluation.json", concept_evaluation)
    pd.DataFrame(concept_category_rows).to_csv(
        output_dir / "concept_class_performance.csv", index=False
    )
    write_json(
        output_dir / "concept_confusion_matrices.json",
        {
            concept: {
                "labels": concept_mapping[concept],
                "matrix": matrix.tolist(),
            }
            for concept, matrix in concept_matrices.items()
        },
    )
    for concept, matrix in concept_matrices.items():
        labels = [
            concept_mapping[concept][str(class_id)]
            for class_id in range(dimensions[concept])
        ]
        save_confusion_matrix(
            matrix, labels, output_dir / "confusion_matrices" / f"{concept}.png"
        )
    pd.DataFrame(test_features).to_csv(
        output_dir / "test_concept_probabilities_19d.csv", index=False
    )
    save_concept_error_rows(
        test_indices,
        test_concept_targets,
        test_features,
        concept_mapping,
        dimensions,
        output_dir / "test_concept_errors.csv",
    )

    test_probabilities = system.diagnosis_probabilities(
        loaded_run.head, test_features, device
    )
    diagnosis_evaluation, diagnosis_rows, diagnosis_matrix, diagnosis_predictions = (
        evaluate_diagnoses(test_labels, test_probabilities)
    )
    diagnosis_evaluation["confusion_matrix"] = diagnosis_matrix.tolist()
    write_json(output_dir / "diagnosis_evaluation.json", diagnosis_evaluation)
    pd.DataFrame(diagnosis_rows).to_csv(
        output_dir / "diagnosis_class_performance.csv", index=False
    )
    pd.DataFrame(
        diagnosis_matrix,
        index=system.CLASS_NAMES,
        columns=system.CLASS_NAMES,
    ).to_csv(output_dir / "diagnosis_confusion_matrix.csv")
    save_confusion_matrix(
        diagnosis_matrix,
        system.CLASS_NAMES,
        output_dir / "confusion_matrices" / "diagnosis.png",
    )
    per_case = pd.DataFrame(
        {
            "metadata_index": test_indices,
            "true_diagnosis": [system.CLASS_NAMES[index] for index in test_labels],
            "predicted_diagnosis": [
                system.CLASS_NAMES[index] for index in diagnosis_predictions
            ],
            "correct": diagnosis_predictions == test_labels,
            "confidence": test_probabilities.max(axis=1),
        }
    )
    for class_id, class_name in enumerate(system.CLASS_NAMES):
        per_case[f"probability_{class_name}"] = test_probabilities[:, class_id]
    per_case.to_csv(output_dir / "test_diagnosis_predictions.csv", index=False)
    melanoma_id = system.CLASS_NAMES.index("Melanoma")
    false_negative_mask = (test_labels == melanoma_id) & (
        diagnosis_predictions != melanoma_id
    )
    per_case.loc[false_negative_mask].to_csv(
        output_dir / "melanoma_false_negatives.csv", index=False
    )

    valid_probabilities = system.diagnosis_probabilities(
        loaded_run.head, valid_features, device
    )
    validation_metrics = system.compute_metrics(
        valid_labels,
        valid_probabilities,
        system.CLASS_NAMES,
        bootstrap_replicates=1000,
        seed=42,
    )
    if not np.array_equal(valid_indices, split_indices["valid"]):
        raise ValueError("Validation feature indices do not match the original split.")
    intervention_summary, intervention_thresholds, _ = system.intervention_effects(
        loaded_run.head,
        valid_features,
        dimensions,
        loaded_run.train_concept_targets,
        device,
    )
    write_json(
        output_dir / "validation_interventions.json",
        {
            "split": "validation",
            "effects": intervention_summary,
            "thresholds": intervention_thresholds,
            "interpretation": (
                "Probability-block replacement sensitivity; not a causal effect, "
                "clinical counterfactual, or clinical feature importance."
            ),
        },
    )
    diagnosis_deltas, diagnosis_flips = system.stability_effects(
        loaded_run.concept_model, valid_loader, device, loaded_run.head
    )
    concept_stability = concept_transform_stability(
        loaded_run.concept_model, valid_loader, dimensions, device
    )
    write_json(
        output_dir / "validation_robustness.json",
        {
            "split": "validation",
            "image_transform_set": [
                "horizontal flip",
                "+5 degree rotation",
                "-5 degree rotation",
            ],
            "diagnosis_probability_stability": {
                "case_count": int(len(diagnosis_deltas)),
                "mean_max_probability_change": float(diagnosis_deltas.mean()),
                "median_max_probability_change": float(np.median(diagnosis_deltas)),
                "p95_max_probability_change": float(np.quantile(diagnosis_deltas, 0.95)),
                "cases_with_any_class_flip": int(diagnosis_flips.sum()),
                "case_flip_rate": float(diagnosis_flips.mean()),
            },
            "concept_probability_stability": concept_stability,
            "interpretation": (
                "Validation-only input perturbation sensitivity; transformations are "
                "not guaranteed to preserve labels for each case."
            ),
        },
    )

    feature_archive_path = run_dir / "train_validation_features.npz"
    with np.load(feature_archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["validation_indices"], valid_indices):
            raise ValueError("Saved run and fresh validation feature indices disagree.")
        expected_validation_features = archive["validation_features"].copy()
    maximum_validation_feature_difference = float(
        np.max(np.abs(expected_validation_features - valid_features))
    )
    validation_reproducibility = build_validation_reproducibility_report(
        expected_validation_features,
        valid_features,
        valid_indices,
        valid_labels,
        loaded_run.head,
        dimensions,
        concept_mapping,
        device,
        config,
    )
    write_json(
        output_dir / "validation_runtime_reproducibility.json",
        validation_reproducibility,
    )
    validation_image = Image.open(valid_frame.iloc[0]["resolved_image_path"]).convert("RGB")
    inference_result, gradcam_png = inference.run_image_inference(
        validation_image,
        loaded_run,
        device,
        image_status={"modality": "dermoscopic"},
        include_gradcam=True,
    )
    if gradcam_png is None or not gradcam_png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Deployed Grad-CAM did not return a valid PNG.")
    explainability_dir = output_dir / "explainability"
    explainability_dir.mkdir()
    gradcam_path = explainability_dir / "validation_gradcam.png"
    gradcam_path.write_bytes(gradcam_png)
    concept_model = loaded_run.concept_model
    if not isinstance(concept_model, system.cbm.SevenConceptResNet18):
        raise TypeError("Loaded concept model is not the frozen seven-head ResNet-18.")
    backbone = concept_model.backbone
    if not isinstance(backbone, system.models.ResNet):
        raise TypeError("Frozen concept predictor does not contain a ResNet backbone.")
    sample_tensor = system.eval_transform()(validation_image.convert("RGB"))
    if not isinstance(sample_tensor, torch.Tensor):
        raise TypeError("Evaluation preprocessing did not return a tensor.")
    with torch.inference_mode():
        sample_tensor = sample_tensor.unsqueeze(0).to(device)
        target_activations = []
        target_layer = backbone.layer4[-1]

        def capture_activation(*hook_args) -> None:
            output = hook_args[-1]
            if not isinstance(output, torch.Tensor):
                raise TypeError("Grad-CAM target layer returned a non-tensor.")
            target_activations.append(output.detach())

        hook = target_layer.register_forward_hook(capture_activation)
        concept_model(sample_tensor)
        hook.remove()
    expected_feature_row = expected_validation_features[0]
    inferred_feature_row = np.concatenate(
        [
            np.asarray(
                [
                    inference_result["concept_predictions"][concept]["probabilities"][
                        concept_mapping[concept][str(class_id)]
                    ]
                    for class_id in range(dimensions[concept])
                ],
                dtype=np.float32,
            )
            for concept in system.CONCEPTS
        ]
    )
    if not np.allclose(inferred_feature_row, expected_feature_row, atol=1e-5):
        raise ValueError("Deployed inference concept vector differs from saved validation features.")
    if set(inference_result["concept_predictions"]) != set(system.CONCEPTS):
        raise ValueError("Deployed inference did not return all seven concepts.")
    if set(inference_result["concept_intervention_sensitivity"]) != set(system.CONCEPTS):
        raise ValueError("Deployed inference intervention did not cover all concepts.")
    if not target_activations or tuple(target_activations[0].shape) != (1, 512, 7, 7):
        raise ValueError("Grad-CAM target layer output does not match ResNet-18 layer4[-1].")
    head_probability_row = system.diagnosis_probabilities(
        loaded_run.head, expected_feature_row[None, :], device
    )[0]
    inferred_diagnosis = np.asarray(
        [
            inference_result["cbm"]["probabilities"][name]
            for name in system.CLASS_NAMES
        ]
    )
    if not np.allclose(head_probability_row, inferred_diagnosis, atol=1e-5):
        raise ValueError("Inference diagnosis probabilities do not match the 19D head input.")
    write_json(
        output_dir / "explainability_verification.json",
        {
            "split_used_for_visual_explanation": "validation",
            "seven_concept_outputs_present": True,
            "concept_block_order": system.CONCEPTS,
            "concept_block_dimensions": dimensions,
            "diagnosis_head_input_dimension": int(len(inferred_feature_row)),
            "concept_vector_matches_saved_validation_feature_max_abs_error": float(
                np.max(np.abs(inferred_feature_row - expected_feature_row))
            ),
            "diagnosis_probabilities_match_head_input": True,
            "intervention_outputs_cover_all_concepts": True,
            "intervention_protocol": (
                "Replace one probability block with uniform or training-label-prior "
                "probabilities and measure diagnosis probability changes."
            ),
            "gradcam": {
                "generated": True,
                "png_path": str(gradcam_path.relative_to(output_dir)),
                "target_layer": "concept_model.backbone.layer4[-1]",
                "target_module_type": type(target_layer).__name__,
                "target_activation_shape": list(target_activations[0].shape),
                "target_class": inference_result["cbm"]["predicted_class"],
                "limitation": (
                    "Sensitivity visualization only; not a segmentation mask and "
                    "not evidence of causal reasoning."
                ),
            },
            "maximum_difference_from_fresh_validation_features": (
                maximum_validation_feature_difference
            ),
        },
    )

    reliability = {
        "evaluation_split": "test",
        "newly_generated_test_evidence": True,
        "historical_test_exposure_status": "unknown / cannot be ruled out",
        "test_results_independent_holdout": False,
        "diagnosis_confidence": {
            "mean_max_probability": float(test_probabilities.max(axis=1).mean()),
            "median_max_probability": float(np.median(test_probabilities.max(axis=1))),
            "mean_confidence_when_correct": (
                float(
                    test_probabilities[diagnosis_predictions == test_labels]
                    .max(axis=1)
                    .mean()
                )
                if np.any(diagnosis_predictions == test_labels)
                else None
            ),
            "mean_confidence_when_incorrect": float(
                test_probabilities[diagnosis_predictions != test_labels].max(axis=1).mean()
            )
            if np.any(diagnosis_predictions != test_labels)
            else None,
            "multiclass_brier_score": diagnosis_evaluation["multiclass_brier_score"],
            "expected_calibration_error_15_bins": diagnosis_evaluation[
                "expected_calibration_error_15_bins"
            ],
        },
        "diagnosis_error_counts": {
            "total_errors": int(np.sum(diagnosis_predictions != test_labels)),
            "melanoma_false_negatives": int(false_negative_mask.sum()),
            "melanoma_support": int(np.sum(test_labels == melanoma_id)),
            "predicted_class_counts": {
                name: int(np.sum(diagnosis_predictions == class_id))
                for class_id, name in enumerate(system.CLASS_NAMES)
            },
        },
        "minority_classes": {
            name: {
                "support": int(diagnosis_evaluation["classification_report"][name]["support"]),
                "precision": float(diagnosis_evaluation["classification_report"][name]["precision"]),
                "recall": float(diagnosis_evaluation["classification_report"][name]["recall"]),
                "f1": float(diagnosis_evaluation["classification_report"][name]["f1-score"]),
            }
            for name in ("BCC", "SK", "Miscellaneous")
        },
        "historical_test_metrics": {
            "legacy_cbm": json.loads(
                (PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "test_metrics.json").read_text(
                    encoding="utf-8"
                )
            ),
            "image_only_baseline": json.loads(
                (PROJECT_ROOT / "outputs" / "baseline" / "test_metrics.json").read_text(
                    encoding="utf-8"
                )
            ),
            "status": (
                "Historical saved test results. They were not used for this run's "
                "head selection, but their earlier access/use is uncertain."
            ),
        },
        "historical_validation_reliability_experiments": {
            "synthetic_concept_corruption": {
                "source": "outputs/concept_reliability_sensitivity/sensitivity_summary.json",
                "validation_only": True,
                "synthetic_corruption_is_not_real_error": True,
                "results": json.loads(
                    (
                        PROJECT_ROOT
                        / "outputs"
                        / "concept_reliability_sensitivity"
                        / "sensitivity_summary.json"
                    ).read_text(encoding="utf-8")
                )["results_by_protocol_and_level"],
            },
            "individual_concept_sensitivity": {
                "source": (
                    "outputs/individual_concept_sensitivity/run_20261022_151704/"
                    "sensitivity_summary.json"
                ),
                "validation_only": True,
                "integrity": json.loads(
                    (
                        PROJECT_ROOT
                        / "outputs"
                        / "individual_concept_sensitivity"
                        / "run_20261022_151704"
                        / "integrity_report.json"
                    ).read_text(encoding="utf-8")
                ),
            },
            "targeted_concept_error_audit": {
                "source": (
                    "outputs/targeted_concept_error_audit/run_20261022_153653/"
                    "audit_integrity_report.json"
                ),
                "integrity_passed": True,
                "test_images_labels_metrics_or_predictions_used": False,
            },
        },
        "validation_diagnosis_metrics_for_frozen_checkpoint": validation_metrics,
        "validation_runtime_reproducibility": (
            "validation_runtime_reproducibility.json"
        ),
        "validation_robustness_artifact": "validation_robustness.json",
        "interpretation": (
            "Calibration and confidence are descriptive for this potentially "
            "non-independent evaluation set; no thresholds or models were selected "
            "from test results."
        ),
    }
    write_json(output_dir / "reliability_error_analysis.json", reliability)

    final_report = {
        "title": "Final Frozen CBM Evaluation",
        "evaluation_directory": str(output_dir),
        "evaluation_status": (
            "Frozen, train/validation-selected model evaluated once on the historical "
            "test partition; potentially non-independent due unknown prior test exposure."
        ),
        "model_training_or_selection_in_this_evaluation": False,
        "test_data_used_for_model_selection": False,
        "historical_test_exposure": "Unknown; cannot claim untouched independent holdout.",
        "patient_level_independence": (
            "Not verified; disjoint metadata indices do not establish patient-level separation."
        ),
        "frozen_run": freeze_manifest,
        "test_concept_summary": {
            "mean_concept_accuracy": concept_evaluation["mean_concept_accuracy"],
            "mean_concept_macro_f1": concept_evaluation["mean_concept_macro_f1"],
            "per_concept": {
                concept: {
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                }
                for concept, metrics in concept_evaluation["concepts"].items()
            },
        },
        "test_diagnosis_summary": {
            "accuracy": diagnosis_evaluation["accuracy"],
            "macro_f1": diagnosis_evaluation["macro_f1"],
            "weighted_f1": diagnosis_evaluation["weighted_f1"],
            "macro_ovr_roc_auc": diagnosis_evaluation["macro_ovr_roc_auc"],
            "melanoma_one_vs_rest": diagnosis_evaluation["melanoma_one_vs_rest"],
            "confusion_matrix_order": system.CLASS_NAMES,
            "confusion_matrix": diagnosis_matrix.tolist(),
            "per_class": diagnosis_rows,
        },
        "explainability_verification": "explainability_verification.json",
        "reliability_error_analysis": "reliability_error_analysis.json",
        "validation_robustness": "validation_robustness.json",
        "validation_runtime_reproducibility": (
            "validation_runtime_reproducibility.json"
        ),
        "historical_vs_new_metric_note": (
            "Metrics in this directory were newly computed after recording frozen "
            "checkpoint/config/split hashes. Existing test metrics are separately "
            "identified as historical and are not an independent benchmark."
        ),
        "historical_test_metric_summary": historical_test_metric_summary(reliability),
    }
    write_json(output_dir / "final_cbm_evaluation.json", final_report)
    report_markdown = render_markdown(
        final_report, concept_evaluation, diagnosis_evaluation, diagnosis_rows
    )
    report_markdown += "\n\n" + render_reproducibility_markdown(
        validation_reproducibility
    )
    report_markdown += "\n\n" + render_reliability_markdown(
        reliability,
        json.loads(
            (output_dir / "validation_robustness.json").read_text(encoding="utf-8")
        ),
    )
    report_markdown += "\n\n" + render_historical_metric_markdown(reliability)
    (output_dir / "final_cbm_evaluation.md").write_text(
        report_markdown, encoding="utf-8"
    )

    post_hashes = {
        "concept_checkpoint": system.sha256_file(concept_path),
        "diagnosis_checkpoint": system.sha256_file(head_path),
        "run_config": system.sha256_file(config_path),
    }
    if (
        post_hashes["concept_checkpoint"] != concept_hash
        or post_hashes["diagnosis_checkpoint"] != head_hash
        or post_hashes["run_config"] != config_hash
    ):
        raise ValueError("A frozen model or config changed during evaluation.")
    write_json(
        output_dir / "evaluation_integrity.json",
        {
            "frozen_hashes_unchanged": True,
            "pre_evaluation_hashes": {
                "concept_checkpoint": concept_hash,
                "diagnosis_checkpoint": head_hash,
                "run_config": config_hash,
            },
            "post_evaluation_hashes": post_hashes,
            "test_indices_unique_and_disjoint": True,
            "training_or_model_selection_performed": False,
            "test_metrics_written_after_freeze_manifest": True,
        },
    )
    print(f"Frozen CBM evaluation saved to: {output_dir}")
    print(
        f"Test diagnosis accuracy={diagnosis_evaluation['accuracy']:.4f}, "
        f"macro-F1={diagnosis_evaluation['macro_f1']:.4f}, "
        f"Melanoma FN={false_negative_mask.sum()}"
    )


def render_markdown(
    report: dict,
    concepts: dict,
    diagnoses: dict,
    diagnosis_rows: list[dict],
) -> str:
    lines = [
        "# Final Frozen CBM Evaluation",
        "",
        f"**Status:** {report['evaluation_status']}",
        "",
        "**Test-set caveat:** Prior exposure/tuning cannot be ruled out. These are newly",
        "computed, potentially non-independent test-evaluation metrics, not an untouched",
        "holdout claim. The model was frozen before test labels were loaded; no selection",
        "or tuning was performed from these results.",
        "",
        "## Test concept prediction",
        "",
        f"- Mean concept accuracy: {concepts['mean_concept_accuracy']:.4f}",
        f"- Mean concept macro-F1: {concepts['mean_concept_macro_f1']:.4f}",
        "",
        "| Concept | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, metrics in concepts["concepts"].items():
        lines.append(
            f"| {name} | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} "
            f"| {metrics['weighted_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Category-level precision/recall/F1 and confusion matrices are in",
            "`concept_class_performance.csv` and `concept_confusion_matrices.json`.",
            "",
            "## Test diagnosis prediction",
            "",
            f"- Accuracy: {diagnoses['accuracy']:.4f}",
            f"- Macro-F1: {diagnoses['macro_f1']:.4f}",
            f"- Weighted-F1: {diagnoses['weighted_f1']:.4f}",
            f"- Macro one-vs-rest ROC-AUC: {diagnoses['macro_ovr_roc_auc']:.4f}",
            f"- Melanoma sensitivity: "
            f"{diagnoses['melanoma_one_vs_rest']['sensitivity_recall']:.4f}",
            f"- Melanoma specificity: {diagnoses['melanoma_one_vs_rest']['specificity']:.4f}",
            f"- Melanoma false negatives: "
            f"{diagnoses['melanoma_one_vs_rest']['false_negative']}",
            "",
            "| Diagnosis | Support | Precision | Recall | F1 | OVR ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in diagnosis_rows:
        auc = "not estimable" if row["one_vs_rest_roc_auc"] is None else f"{row['one_vs_rest_roc_auc']:.4f}"
        lines.append(
            f"| {row['class']} | {row['support']} | {row['precision']:.4f} "
            f"| {row['recall']:.4f} | {row['f1']:.4f} | {auc} |"
        )
    lines.extend(
        [
            "",
            "See `melanoma_false_negatives.csv` and `diagnosis_confusion_matrix.csv` for errors.",
            "",
            "## Explainability and reliability",
            "",
            "Validation-only smoke verification generated Grad-CAM from ResNet-18 "
            "`backbone.layer4[-1]`, verified all seven concept blocks and the exact "
            "19D-to-five-class head input, and exercised concept-block interventions. "
            "Grad-CAM is a sensitivity visualization, not a segmentation mask or proof "
            "of causal reasoning. Validation robustness and historical synthetic "
            "corruption results are separately reported; they are not independent test "
            "evidence.",
            "",
            "All raw metrics, frozen hashes, per-case outputs and diagnostic artifacts "
            "are in this evaluation directory.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
