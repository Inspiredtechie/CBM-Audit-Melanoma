"""Train and validate a feature-aligned five-class CBM and audit model.

This runner reads only the official training and validation rows and images.
It never opens the test split index, test images, labels, predictions, or
historical test metrics. New artifacts are written to a fresh run directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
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
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms
from torchvision.transforms import functional as tv_functional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm


CLASS_NAMES = ["BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"]
CONCEPTS = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]
EXPECTED_SIZES = {"train": 413, "valid": 203}
IMAGE_SIZE = 224
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent / "Datasets" / "Derm7pt"
METADATA_PATH = PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv"
CONCEPT_MAPPING_PATH = (
    PROJECT_ROOT / "outputs" / "concept_predictor" / "concept_class_mapping.json"
)
DIAGNOSIS_MAPPING_PATH = (
    PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "diagnosis_class_mapping.json"
)
CONCEPT_CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs" / "concept_predictor" / "best_concept_predictor.pth"
)
BASELINE_CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs" / "baseline" / "best_resnet18_baseline.pth"
)
AUDITOR_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "backbone_comparison"
    / "efficientnet_b0"
    / "best_efficientnet_b0_validation.pth"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def read_indices(path: Path, expected_count: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Required split file not found: {path}")
    values = pd.read_csv(path, header=None).iloc[:, 0]
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(int)
    indices = numeric.to_numpy(dtype=np.int64)
    if len(indices) != expected_count:
        raise ValueError(
            f"{path.name}: expected {expected_count} train/validation indices, "
            f"found {len(indices)}"
        )
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"{path.name} contains duplicate indices.")
    if np.any(indices < 0):
        raise ValueError(f"{path.name} contains negative indices.")
    return indices


def load_train_validation(
    dataset_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict, dict]:
    """Read only source metadata rows in the original train and validation sets."""
    train_indices = read_indices(
        dataset_root / "meta" / "train_indexes.csv", EXPECTED_SIZES["train"]
    )
    valid_indices = read_indices(
        dataset_root / "meta" / "valid_indexes.csv", EXPECTED_SIZES["valid"]
    )
    if set(train_indices) & set(valid_indices):
        raise ValueError("Training and validation split indices overlap.")

    selected_indices = set(train_indices.tolist()) | set(valid_indices.tolist())
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Verified metadata not found: {METADATA_PATH}")
    metadata = pd.read_csv(
        METADATA_PATH,
        skiprows=lambda row_number: (
            row_number > 0 and row_number - 1 not in selected_indices
        ),
    )
    if len(metadata) != len(selected_indices):
        raise ValueError(
            f"Expected {len(selected_indices)} train/validation rows, "
            f"found {len(metadata)}"
        )
    metadata["metadata_index"] = sorted(selected_indices)
    metadata = metadata.set_index("metadata_index", drop=False)

    mapping = json.loads(CONCEPT_MAPPING_PATH.read_text(encoding="utf-8"))
    diagnosis_mapping_raw = json.loads(
        DIAGNOSIS_MAPPING_PATH.read_text(encoding="utf-8")
    )
    diagnosis_mapping = {
        int(class_id): str(name) for class_id, name in diagnosis_mapping_raw.items()
    }
    if [diagnosis_mapping[index] for index in range(len(diagnosis_mapping))] != CLASS_NAMES:
        raise ValueError("Saved diagnosis mapping does not match the five-class order.")
    if list(mapping) != CONCEPTS:
        raise ValueError("Saved concept mapping order does not match the frozen order.")

    concept_num_classes: dict[str, int] = {}
    for concept in CONCEPTS:
        id_to_name = mapping[concept]
        expected_ids = [str(index) for index in range(len(id_to_name))]
        if list(id_to_name) != expected_ids:
            raise ValueError(f"{concept} class IDs are not ordered from zero.")
        concept_num_classes[concept] = len(id_to_name)
        grouped_column = f"{concept}_grouped"
        id_column = f"{concept}_id"
        if grouped_column not in metadata or id_column not in metadata:
            raise ValueError(f"Metadata lacks grouped labels or IDs for {concept}.")
        name_to_id = {
            name: int(class_id) for class_id, name in id_to_name.items()
        }
        observed_names = set(metadata[grouped_column].dropna().astype(str))
        unknown = observed_names - set(name_to_id)
        if unknown:
            raise ValueError(f"Unknown grouped labels for {concept}: {sorted(unknown)}")
        observed_ids = metadata[id_column].dropna().astype(int)
        if not observed_ids.isin(range(len(id_to_name))).all():
            raise ValueError(f"Invalid class IDs in {id_column}.")
        mapped = metadata[grouped_column].map(name_to_id)
        valid_pairs = mapped.notna() & metadata[id_column].notna()
        if not np.array_equal(
            mapped.loc[valid_pairs].astype(int).to_numpy(),
            metadata.loc[valid_pairs, id_column].astype(int).to_numpy(),
        ):
            raise ValueError(f"{concept} grouped names and IDs disagree.")

    if sum(concept_num_classes.values()) != 19:
        raise ValueError("Saved concept mapping must define exactly 19 features.")
    for name, indices in (("train", train_indices), ("valid", valid_indices)):
        frame = metadata.loc[indices].copy().reset_index(drop=True)
        frame["metadata_index"] = indices
        if frame["diagnosis_id"].isna().any() or frame["diagnosis_5class"].isna().any():
            raise ValueError(f"{name} split has missing diagnosis labels.")
        expected_ids = frame["diagnosis_5class"].map(
            {label: index for index, label in enumerate(CLASS_NAMES)}
        )
        if expected_ids.isna().any() or not np.array_equal(
            expected_ids.astype(int).to_numpy(),
            frame["diagnosis_id"].astype(int).to_numpy(),
        ):
            raise ValueError(f"{name} diagnosis labels/IDs disagree.")
        resolved_paths = []
        for _, row in frame.iterrows():
            stored_path = Path(str(row.get("image_path", "")))
            candidates = [stored_path] if stored_path.is_absolute() else []
            relative = str(row.get("derm", "")).strip().replace("\\", "/")
            if relative:
                candidates.extend(
                    [
                        dataset_root / "images" / relative,
                        dataset_root / relative,
                    ]
                )
            existing = next((candidate for candidate in candidates if candidate.is_file()), None)
            if existing is None:
                raise FileNotFoundError(
                    f"Could not resolve {name} image for metadata row "
                    f"{int(row['metadata_index'])}"
                )
            resolved_paths.append(str(existing.resolve()))
        frame["resolved_image_path"] = resolved_paths
        if name == "train":
            train_frame = frame
        else:
            valid_frame = frame

    return train_frame, valid_frame, mapping, concept_num_classes, diagnosis_mapping


class Derm7ptDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["resolved_image_path"]) as source:
            image = self.transform(source.convert("RGB"))
        concept_targets = []
        for concept in CONCEPTS:
            value = row[f"{concept}_id"]
            concept_targets.append(-1 if pd.isna(value) else int(value))
        return (
            image,
            int(row["diagnosis_id"]),
            torch.tensor(concept_targets, dtype=torch.long),
            int(row["metadata_index"]),
        )


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )


def validate_feature_matrix(
    features: np.ndarray,
    concept_num_classes: dict[str, int],
    expected_rows: int | None = None,
) -> None:
    if features.ndim != 2 or features.shape[1] != 19:
        raise ValueError(f"Expected [N,19] concept features; found {features.shape}.")
    if expected_rows is not None and features.shape[0] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} feature rows, found {features.shape[0]}."
        )
    if not np.isfinite(features).all():
        raise ValueError("Concept feature matrix contains NaN or infinity.")
    offset = 0
    for concept in CONCEPTS:
        width = concept_num_classes[concept]
        block = features[:, offset : offset + width]
        if block.shape[1] != width:
            raise ValueError(f"Wrong probability block width for {concept}.")
        if np.any(block < 0) or np.any(block > 1):
            raise ValueError(f"Invalid probability range for {concept}.")
        if not np.allclose(block.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError(f"Probability block for {concept} is not normalized.")
        offset += width
    if offset != features.shape[1]:
        raise ValueError("Concept block ordering/dimensions do not total 19.")


@torch.inference_mode()
def extract_concept_features(
    model: nn.Module,
    loader: DataLoader,
    concept_num_classes: dict[str, int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    feature_batches, target_batches, diagnosis_batches, index_batches = [], [], [], []
    for images, diagnosis, concept_targets, metadata_indices in loader:
        outputs = model(images.to(device))
        if list(outputs) != CONCEPTS:
            raise ValueError("Concept model returned heads in an unexpected order.")
        blocks = []
        for concept in CONCEPTS:
            logits = outputs[concept]
            width = concept_num_classes[concept]
            if logits.ndim != 2 or logits.shape[1] != width:
                raise ValueError(f"Invalid output shape for concept {concept}.")
            block = torch.softmax(logits, dim=1)
            if not torch.isfinite(block).all() or not torch.allclose(
                block.sum(dim=1),
                torch.ones(block.shape[0], device=device),
                atol=1e-5,
            ):
                raise ValueError(f"Invalid probability block for {concept}.")
            blocks.append(block)
        features = torch.cat(blocks, dim=1).cpu().numpy().astype(np.float32)
        feature_batches.append(features)
        target_batches.append(concept_targets.numpy())
        diagnosis_batches.append(diagnosis.numpy().astype(np.int64))
        index_batches.append(metadata_indices.numpy().astype(np.int64))
    if not feature_batches:
        raise ValueError("Cannot extract features from an empty split.")
    features = np.concatenate(feature_batches)
    validate_feature_matrix(features, concept_num_classes, sum(map(len, feature_batches)))
    return (
        features,
        np.concatenate(target_batches),
        np.concatenate(diagnosis_batches),
        np.concatenate(index_batches),
    )


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    class_count = len(class_names)
    if probabilities.shape != (len(labels), class_count):
        raise ValueError("Prediction matrix does not match labels/class order.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction probabilities contain NaN or infinity.")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Prediction probabilities are outside [0,1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Diagnosis probability rows do not sum to one.")
    predictions = probabilities.argmax(axis=1)
    labels_order = list(range(class_count))
    report = classification_report(
        labels,
        predictions,
        labels=labels_order,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=labels_order)
    result = {
        "sample_count": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, labels=labels_order, average="macro", zero_division=0)
        ),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": class_names,
        "multiclass_brier_score": float(
            np.mean(np.sum((probabilities - np.eye(class_count)[labels]) ** 2, axis=1))
        ),
        "expected_calibration_error_15_bins": expected_calibration_error(
            labels, probabilities, bins=15
        ),
    }
    try:
        result["macro_ovr_roc_auc"] = float(
            roc_auc_score(
                labels,
                probabilities,
                labels=labels_order,
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError as error:
        result["macro_ovr_roc_auc"] = None
        result["roc_auc_note"] = str(error)

    melanoma_index = class_names.index("Melanoma")
    positive = labels == melanoma_index
    predicted_positive = predictions == melanoma_index
    true_positive = int(np.sum(positive & predicted_positive))
    false_positive = int(np.sum(~positive & predicted_positive))
    true_negative = int(np.sum(~positive & ~predicted_positive))
    false_negative = int(np.sum(positive & ~predicted_positive))
    result["melanoma_one_vs_rest"] = {
        "positive_class": "Melanoma",
        "positive_count": int(positive.sum()),
        "negative_count": int((~positive).sum()),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "sensitivity_recall": safe_divide(true_positive, true_positive + false_negative),
        "specificity": safe_divide(true_negative, true_negative + false_positive),
        "precision": safe_divide(true_positive, true_positive + false_positive),
    }
    result["bootstrap_95_percent_ci"] = bootstrap_metrics(
        labels, predictions, bootstrap_replicates, seed, class_count, melanoma_index
    )
    return result


def safe_divide(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 15,
) -> float:
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if mask.any():
            accuracy = float(np.mean(predictions[mask] == labels[mask]))
            mean_confidence = float(np.mean(confidence[mask]))
            error += float(mask.mean()) * abs(accuracy - mean_confidence)
    return float(error)


def bootstrap_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    replicates: int,
    seed: int,
    class_count: int,
    melanoma_index: int,
) -> dict:
    if replicates <= 0:
        return {}
    rng = np.random.default_rng(seed)
    values = {"accuracy": [], "macro_f1": [], "melanoma_sensitivity": [], "melanoma_specificity": []}
    for _ in range(replicates):
        indices = rng.integers(0, len(labels), size=len(labels))
        sampled_labels = labels[indices]
        sampled_predictions = predictions[indices]
        values["accuracy"].append(float(accuracy_score(sampled_labels, sampled_predictions)))
        values["macro_f1"].append(
            float(
                f1_score(
                    sampled_labels,
                    sampled_predictions,
                    labels=list(range(class_count)),
                    average="macro",
                    zero_division=0,
                )
            )
        )
        positive = sampled_labels == melanoma_index
        predicted_positive = sampled_predictions == melanoma_index
        tp = int(np.sum(positive & predicted_positive))
        fn = int(np.sum(positive & ~predicted_positive))
        tn = int(np.sum(~positive & ~predicted_positive))
        fp = int(np.sum(~positive & predicted_positive))
        if tp + fn:
            values["melanoma_sensitivity"].append(tp / (tp + fn))
        if tn + fp:
            values["melanoma_specificity"].append(tn / (tn + fp))
    return {
        name: [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ]
        for name, samples in values.items()
        if samples
    }


def summarize_disagreement_detection(
    true_labels: np.ndarray,
    cbm_predictions: np.ndarray,
    auditor_predictions: np.ndarray,
    review_flags: np.ndarray | None = None,
) -> dict:
    true_labels = np.asarray(true_labels)
    cbm_predictions = np.asarray(cbm_predictions)
    auditor_predictions = np.asarray(auditor_predictions)
    if (
        true_labels.ndim != 1
        or cbm_predictions.shape != true_labels.shape
        or auditor_predictions.shape != true_labels.shape
    ):
        raise ValueError("Truth, CBM, and auditor labels must be matching 1D arrays.")
    if not len(true_labels):
        raise ValueError("At least one labelled case is required.")
    if review_flags is None:
        review_flags = cbm_predictions != auditor_predictions
    else:
        review_flags = np.asarray(review_flags, dtype=bool)
        if review_flags.shape != true_labels.shape:
            raise ValueError("Review flags must match the labelled case array.")

    cbm_errors = cbm_predictions != true_labels
    disagreement = cbm_predictions != auditor_predictions
    agreement = ~disagreement
    disagreement_errors = cbm_errors & disagreement
    agreement_errors = cbm_errors & agreement
    error_count = int(cbm_errors.sum())
    disagreement_count = int(disagreement.sum())
    agreement_count = int(agreement.sum())
    review_count = int(review_flags.sum())
    unreviewed_count = int((~review_flags).sum())
    reviewed_errors = int((cbm_errors & review_flags).sum())
    unreviewed_errors = int((cbm_errors & ~review_flags).sum())

    return {
        "sample_count": int(len(true_labels)),
        "cbm_error_count": error_count,
        "agreement_count": agreement_count,
        "disagreement_count": disagreement_count,
        "cbm_error_rate_when_models_agree": (
            float(agreement_errors.sum() / agreement_count)
            if agreement_count
            else None
        ),
        "cbm_error_rate_when_models_disagree": (
            float(disagreement_errors.sum() / disagreement_count)
            if disagreement_count
            else None
        ),
        "cbm_error_detection_sensitivity_of_disagreement": (
            float(disagreement_errors.sum() / error_count) if error_count else None
        ),
        "cbm_error_precision_among_disagreements": (
            float(disagreement_errors.sum() / disagreement_count)
            if disagreement_count
            else None
        ),
        "disagreement_referral_coverage": float(disagreement_count / len(true_labels)),
        "remaining_cbm_error_rate_when_models_agree": (
            float(agreement_errors.sum() / agreement_count)
            if agreement_count
            else None
        ),
        "review_flagged_case_count": review_count,
        "review_flag_coverage": float(review_count / len(true_labels)),
        "cbm_error_rate_in_review_flagged_cases": (
            float(reviewed_errors / review_count) if review_count else None
        ),
        "cbm_errors_captured_by_review_flags": (
            float(reviewed_errors / error_count) if error_count else None
        ),
        "remaining_cbm_error_rate_when_unflagged": (
            float(unreviewed_errors / unreviewed_count)
            if unreviewed_count
            else None
        ),
        "interpretation": (
            "Descriptive, selection-conditioned validation statistics. Disagreement "
            "is a review flag, not a determination of which model is correct."
        ),
    }


def concept_metrics(
    concept_targets: np.ndarray,
    features: np.ndarray,
    concept_mapping: dict,
    concept_num_classes: dict[str, int],
) -> dict:
    validate_feature_matrix(features, concept_num_classes, len(concept_targets))
    result = {}
    offset = 0
    for concept_position, concept in enumerate(CONCEPTS):
        width = concept_num_classes[concept]
        target = concept_targets[:, concept_position]
        present = target >= 0
        if not present.any():
            result[concept] = {"status": "no_labeled_validation_examples"}
            offset += width
            continue
        truth = target[present]
        predicted = features[present, offset : offset + width].argmax(axis=1)
        names = [concept_mapping[concept][str(index)] for index in range(width)]
        result[concept] = {
            "sample_count": int(present.sum()),
            "missing_label_count": int((~present).sum()),
            "accuracy": float(accuracy_score(truth, predicted)),
            "macro_f1": float(
                f1_score(truth, predicted, labels=list(range(width)), average="macro", zero_division=0)
            ),
            "classification_report": classification_report(
                truth,
                predicted,
                labels=list(range(width)),
                target_names=names,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                truth, predicted, labels=list(range(width))
            ).tolist(),
            "confusion_matrix_order": names,
            "category_support": {
                names[class_id]: int(np.sum(truth == class_id))
                for class_id in range(width)
            },
        }
        offset += width
    return result


def summarize_concept_feature_distributions(
    train_features: np.ndarray,
    validation_features: np.ndarray,
    concept_num_classes: dict[str, int],
    concept_mapping: dict,
) -> dict:
    validate_feature_matrix(train_features, concept_num_classes)
    validate_feature_matrix(validation_features, concept_num_classes)
    summaries = {}
    offset = 0
    for concept in CONCEPTS:
        width = concept_num_classes[concept]
        train_block = train_features[:, offset : offset + width]
        valid_block = validation_features[:, offset : offset + width]
        train_entropy = -np.sum(
            train_block * np.log(np.clip(train_block, 1e-12, 1.0)), axis=1
        )
        valid_entropy = -np.sum(
            valid_block * np.log(np.clip(valid_block, 1e-12, 1.0)), axis=1
        )
        names = [concept_mapping[concept][str(index)] for index in range(width)]
        summaries[concept] = {
            "train_case_count": int(len(train_block)),
            "validation_case_count": int(len(valid_block)),
            "train_mean_probability_by_category": {
                names[index]: float(train_block[:, index].mean())
                for index in range(width)
            },
            "validation_mean_probability_by_category": {
                names[index]: float(valid_block[:, index].mean())
                for index in range(width)
            },
            "mean_absolute_category_probability_mean_difference": float(
                np.abs(train_block.mean(axis=0) - valid_block.mean(axis=0)).mean()
            ),
            "train_mean_max_probability": float(train_block.max(axis=1).mean()),
            "validation_mean_max_probability": float(valid_block.max(axis=1).mean()),
            "validation_minus_train_mean_max_probability": float(
                valid_block.max(axis=1).mean() - train_block.max(axis=1).mean()
            ),
            "train_mean_entropy_nats": float(train_entropy.mean()),
            "validation_mean_entropy_nats": float(valid_entropy.mean()),
            "train_predicted_category_counts": {
                names[index]: int(np.sum(train_block.argmax(axis=1) == index))
                for index in range(width)
            },
            "validation_predicted_category_counts": {
                names[index]: int(np.sum(valid_block.argmax(axis=1) == index))
                for index in range(width)
            },
        }
        offset += width
    return {
        "protocol": (
            "Descriptive comparison of deterministic evaluation-transform "
            "probabilities from the exact selected concept checkpoint used by "
            "both diagnosis-head training and inference."
        ),
        "train_features_are_in_sample": True,
        "same_checkpoint_and_transform": True,
        "concepts": summaries,
        "interpretation": (
            "Differences compare two cohorts and do not estimate causal effects "
            "or establish equivalence. Small shifts do not rule out overfitting."
        ),
    }


def create_run_dir(requested: Path | None) -> Path:
    if requested is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        requested = PROJECT_ROOT / "outputs" / "research_system_v1" / f"run_{stamp}"
    if requested.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment directory: {requested}")
    requested.mkdir(parents=True, exist_ok=False)
    return requested.resolve()


def load_frozen_models(
    concept_mapping: dict,
    concept_num_classes: dict[str, int],
    device: torch.device,
    auditor_checkpoint_path: Path | None = None,
    concept_checkpoint_path: Path | None = None,
) -> tuple[nn.Module, nn.Module, nn.Module, dict]:
    selected_auditor_path = (
        auditor_checkpoint_path or AUDITOR_CHECKPOINT_PATH
    ).resolve()
    selected_concept_path = (
        concept_checkpoint_path or CONCEPT_CHECKPOINT_PATH
    ).resolve()
    for path in (
        selected_concept_path,
        BASELINE_CHECKPOINT_PATH,
        selected_auditor_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen checkpoint not found: {path}")
    concept_checkpoint = torch.load(
        selected_concept_path, map_location="cpu", weights_only=True
    )
    if concept_checkpoint.get("concepts") != CONCEPTS:
        raise ValueError("Concept checkpoint order does not match the specification.")
    if concept_checkpoint.get("num_classes") != concept_num_classes:
        raise ValueError("Concept checkpoint class dimensions mismatch metadata.")
    expected_class_names = {
        concept: [concept_mapping[concept][str(index)] for index in range(concept_num_classes[concept])]
        for concept in CONCEPTS
    }
    if concept_checkpoint.get("class_names") != expected_class_names:
        raise ValueError("Concept checkpoint category ordering mismatch.")
    concept_model = cbm.SevenConceptResNet18(concept_num_classes, pretrained=False)
    concept_model.load_state_dict(concept_checkpoint["model_state_dict"], strict=True)
    concept_model.to(device).eval()

    baseline_checkpoint = torch.load(
        BASELINE_CHECKPOINT_PATH, map_location="cpu", weights_only=True
    )
    if baseline_checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError("Baseline checkpoint diagnosis order is incompatible.")
    baseline_model = models.resnet18(weights=None)
    baseline_model.fc = nn.Linear(baseline_model.fc.in_features, len(CLASS_NAMES))
    baseline_model.load_state_dict(baseline_checkpoint["model_state_dict"], strict=True)
    baseline_model.to(device).eval()

    auditor_checkpoint = torch.load(
        selected_auditor_path, map_location="cpu", weights_only=True
    )
    if auditor_checkpoint.get("architecture") != "efficientnet_b0":
        raise ValueError("Auditor checkpoint architecture is not EfficientNet-B0.")
    if auditor_checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError("Auditor checkpoint diagnosis order is incompatible.")
    auditor_model = models.efficientnet_b0(weights=None)
    auditor_model.classifier[1] = nn.Linear(
        auditor_model.classifier[1].in_features, len(CLASS_NAMES)
    )
    auditor_model.load_state_dict(auditor_checkpoint["model_state_dict"], strict=True)
    auditor_model.to(device).eval()

    checkpoint_summary = {
        "concept_predictor": {
            "path": (
                str(selected_concept_path.relative_to(PROJECT_ROOT))
                if selected_concept_path.is_relative_to(PROJECT_ROOT)
                else str(selected_concept_path)
            ),
            "sha256": sha256_file(selected_concept_path),
            "epoch": int(concept_checkpoint["epoch"]),
            "seed": int(concept_checkpoint["seed"]),
        },
        "image_only_baseline": {
            "path": str(BASELINE_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(BASELINE_CHECKPOINT_PATH),
            "epoch": int(baseline_checkpoint["epoch"]),
            "seed": int(baseline_checkpoint["seed"]),
        },
        "independent_auditor": {
            "path": (
                str(selected_auditor_path.relative_to(PROJECT_ROOT))
                if selected_auditor_path.is_relative_to(PROJECT_ROOT)
                else str(selected_auditor_path)
            ),
            "sha256": sha256_file(selected_auditor_path),
            "architecture": "EfficientNet-B0",
            "epoch": int(auditor_checkpoint["epoch"]),
            "seed": int(auditor_checkpoint["seed"]),
            "best_validation_macro_f1_at_training": float(
                auditor_checkpoint["best_valid_macro_f1"]
            ),
            "provenance": (
                "Versioned image-only EfficientNet-B0 checkpoint selected for this inference run."
            ),
        },
    }
    return concept_model, baseline_model, auditor_model, checkpoint_summary


@torch.inference_mode()
def predict_image_model(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_batches, labels_batches, indices_batches = [], [], []
    for images, labels, _, indices in loader:
        logits = model(images.to(device))
        probabilities = torch.softmax(logits, dim=1)
        if not torch.isfinite(probabilities).all() or not torch.allclose(
            probabilities.sum(1), torch.ones(len(probabilities), device=device), atol=1e-5
        ):
            raise ValueError("Image classifier produced invalid probabilities.")
        logits_batches.append(probabilities.cpu().numpy().astype(np.float32))
        labels_batches.append(labels.numpy().astype(np.int64))
        indices_batches.append(indices.numpy().astype(np.int64))
    return (
        np.concatenate(logits_batches),
        np.concatenate(labels_batches),
        np.concatenate(indices_batches),
    )


def diagnosis_probabilities(
    head: nn.Module, features: np.ndarray, device: torch.device
) -> np.ndarray:
    head.eval()
    with torch.inference_mode():
        logits = head(torch.from_numpy(features).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
    if probabilities.shape != (len(features), len(CLASS_NAMES)):
        raise ValueError("Diagnosis head produced an incompatible output shape.")
    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-5
    ):
        raise ValueError("Diagnosis head produced invalid class probabilities.")
    return probabilities


def weighted_cross_entropy_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Training split lacks a diagnosis class: {counts.tolist()}")
    return len(labels) / (len(CLASS_NAMES) * counts)


def fit_aligned_diagnosis_head(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    valid_features: np.ndarray,
    valid_labels: np.ndarray,
    concept_num_classes: dict[str, int],
    run_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
) -> tuple[nn.Module, dict, list[dict]]:
    validate_feature_matrix(train_features, concept_num_classes, len(train_labels))
    validate_feature_matrix(valid_features, concept_num_classes, len(valid_labels))
    if not np.isfinite(train_labels).all() or not np.isfinite(valid_labels).all():
        raise ValueError("Diagnosis targets contain invalid values.")

    class_weights = weighted_cross_entropy_weights(train_labels)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    model = cbm.DiagnosisHead(19, len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_features),
            torch.from_numpy(train_labels.astype(np.int64)),
        ),
        batch_size=32,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    history = []
    checkpoint_path = run_dir / "aligned_diagnosis_head.pth"
    feature_protocol = (
        "The same frozen selected ResNet-18 concept checkpoint, eval transform, "
        "concept ordering, and probability blocks generate both train and validation "
        "features. Training rows are in-sample outputs of that checkpoint, not OOF."
    )

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            if features.shape[1] != 19:
                raise ValueError("Diagnosis trainer received a non-19D feature.")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            total_count += len(labels)
        train_probabilities = diagnosis_probabilities(model, train_features, device)
        valid_probabilities = diagnosis_probabilities(model, valid_features, device)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_count,
            "train_accuracy": float(
                accuracy_score(train_labels, train_probabilities.argmax(axis=1))
            ),
            "train_macro_f1": float(
                f1_score(
                    train_labels,
                    train_probabilities.argmax(axis=1),
                    labels=list(range(len(CLASS_NAMES))),
                    average="macro",
                    zero_division=0,
                )
            ),
            "valid_accuracy": float(
                accuracy_score(valid_labels, valid_probabilities.argmax(axis=1))
            ),
            "valid_macro_f1": float(
                f1_score(
                    valid_labels,
                    valid_probabilities.argmax(axis=1),
                    labels=list(range(len(CLASS_NAMES))),
                    average="macro",
                    zero_division=0,
                )
            ),
        }
        history.append(record)
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        if record["valid_macro_f1"] > best_score:
            best_score = record["valid_macro_f1"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": [19, 128, 5],
                    "hidden_activation": "ReLU",
                    "dropout": 0.3,
                    "concept_order": CONCEPTS,
                    "concept_num_classes": concept_num_classes,
                    "diagnosis_class_order": CLASS_NAMES,
                    "feature_protocol": feature_protocol,
                    "training_features_are_in_sample": True,
                    "concept_checkpoint_sha256": sha256_file(CONCEPT_CHECKPOINT_PATH),
                    "selected_epoch": epoch,
                    "seed": seed,
                    "best_validation_macro_f1": best_score,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        print(
            f"Epoch {epoch:03d}: train_loss={record['train_loss']:.4f}, "
            f"validation_macro_f1={record['valid_macro_f1']:.4f}"
        )
        if stale_epochs >= patience:
            break

    if best_epoch == 0:
        raise RuntimeError("No validation-selected diagnosis checkpoint was saved.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["concept_order"] != CONCEPTS:
        raise ValueError("Saved diagnosis checkpoint concept order mismatch.")
    if checkpoint["diagnosis_class_order"] != CLASS_NAMES:
        raise ValueError("Saved diagnosis checkpoint class order mismatch.")
    if checkpoint["feature_protocol"] != feature_protocol:
        raise ValueError("Saved diagnosis checkpoint feature protocol mismatch.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint, history


@torch.inference_mode()
def intervention_effects(
    head: nn.Module,
    features: np.ndarray,
    concept_num_classes: dict[str, int],
    train_targets: np.ndarray,
    device: torch.device,
) -> tuple[list[dict], dict, np.ndarray]:
    base_probabilities = diagnosis_probabilities(head, features, device)
    effects: list[dict] = []
    thresholds: dict = {}
    per_case_maximum = np.zeros(len(features), dtype=np.float32)
    offset = 0
    for position, concept in enumerate(CONCEPTS):
        width = concept_num_classes[concept]
        block = features[:, offset : offset + width]
        observed = train_targets[:, position]
        observed = observed[observed >= 0]
        if not len(observed):
            raise ValueError(f"No training concept labels to form prior for {concept}.")
        prior = np.bincount(observed, minlength=width).astype(np.float32)
        prior /= prior.sum()
        replacements = {
            "uniform": np.full(width, 1.0 / width, dtype=np.float32),
            "training_label_prior": prior,
        }
        intervention_rows = []
        maximum_effect = np.zeros(len(features), dtype=np.float32)
        for name, replacement in replacements.items():
            changed = features.copy()
            changed[:, offset : offset + width] = replacement
            changed_probabilities = diagnosis_probabilities(head, changed, device)
            max_delta = np.max(np.abs(changed_probabilities - base_probabilities), axis=1)
            l1_delta = np.sum(np.abs(changed_probabilities - base_probabilities), axis=1)
            prediction_changed = (
                changed_probabilities.argmax(axis=1) != base_probabilities.argmax(axis=1)
            )
            maximum_effect = np.maximum(maximum_effect, max_delta)
            intervention_rows.append(
                {
                    "replacement": name,
                    "replacement_probabilities": replacement.tolist(),
                    "mean_max_probability_change": float(max_delta.mean()),
                    "p95_max_probability_change": float(np.quantile(max_delta, 0.95)),
                    "mean_l1_probability_change": float(l1_delta.mean()),
                    "diagnosis_flip_count": int(prediction_changed.sum()),
                    "diagnosis_flip_rate": float(prediction_changed.mean()),
                }
            )
        threshold = float(np.quantile(maximum_effect, 0.95))
        thresholds[concept] = {
            "high_sensitivity_threshold": threshold,
            "derivation": "95th percentile of max-probability intervention effects on validation cases",
        }
        per_case_maximum = np.maximum(per_case_maximum, maximum_effect)
        effects.append(
            {
                "concept": concept,
                "validation_case_count": int(len(features)),
                "interpretation": (
                    "Model sensitivity to specified probability-block replacements; "
                    "not a clinical counterfactual or causal effect."
                ),
                "interventions": intervention_rows,
            }
        )
        offset += width
    return effects, thresholds, per_case_maximum


@torch.inference_mode()
def stability_effects(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cbm_head: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure max probability change for horizontal flip and +/-5 degree rotations."""
    model.eval()
    if cbm_head is not None:
        cbm_head.eval()
    deltas, flips = [], []
    for images, _, _, _ in loader:
        images = images.to(device)
        if cbm_head is None:
            original = torch.softmax(model(images), dim=1)
        else:
            outputs = model(images)
            blocks = [torch.softmax(outputs[name], dim=1) for name in CONCEPTS]
            original_features = torch.cat(blocks, dim=1)
            original = torch.softmax(cbm_head(original_features), dim=1)
        per_batch_delta = torch.zeros(len(images), device=device)
        per_batch_flip = torch.zeros(len(images), dtype=torch.bool, device=device)
        for transformed in (
            torch.flip(images, dims=(-1,)),
            tv_functional.rotate(images, 5.0, fill=0.0),
            tv_functional.rotate(images, -5.0, fill=0.0),
        ):
            if cbm_head is None:
                changed = torch.softmax(model(transformed), dim=1)
            else:
                outputs = model(transformed)
                changed_features = torch.cat(
                    [torch.softmax(outputs[name], dim=1) for name in CONCEPTS], dim=1
                )
                changed = torch.softmax(cbm_head(changed_features), dim=1)
            per_batch_delta = torch.maximum(
                per_batch_delta, torch.max(torch.abs(changed - original), dim=1).values
            )
            per_batch_flip |= changed.argmax(1) != original.argmax(1)
        deltas.extend(per_batch_delta.cpu().numpy().tolist())
        flips.extend(per_batch_flip.cpu().numpy().tolist())
    return np.asarray(deltas, dtype=np.float32), np.asarray(flips, dtype=bool)


def save_gradcam_examples(
    concept_model: nn.Module,
    head: nn.Module,
    valid_frame: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
    device: torch.device,
    output_dir: Path,
) -> list[str]:
    layer = concept_model.backbone.layer4[-1]
    saved: list[str] = []
    for desired_correct in (True, False):
        predictions = probabilities.argmax(axis=1)
        indices = np.flatnonzero((predictions == labels) == desired_correct)[:3]
        for index in indices:
            row = valid_frame.iloc[int(index)]
            with Image.open(row["resolved_image_path"]) as source:
                original = source.convert("RGB")
                image_tensor = eval_transform()(original).unsqueeze(0).to(device)
            activations = []

            def capture(_module, _inputs, output):
                output.retain_grad()
                activations.append(output)

            hook = layer.register_forward_hook(capture)
            concept_model.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            try:
                concept_logits = concept_model(image_tensor)
                probabilities_by_concept = [
                    torch.softmax(concept_logits[name], dim=1) for name in CONCEPTS
                ]
                diagnosis_logits = head(torch.cat(probabilities_by_concept, dim=1))
                target_class = int(predictions[index])
                gradient = torch.autograd.grad(
                    diagnosis_logits[0, target_class], activations[0]
                )[0]
            finally:
                hook.remove()
            activation = activations[0].detach()
            weights = gradient.detach().mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = torch.nn.functional.interpolate(
                cam,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            cam = cam.cpu().numpy()
            maximum = float(cam.max())
            if maximum > 0:
                cam = cam / maximum
            resized = original.resize((IMAGE_SIZE, IMAGE_SIZE))
            filename = (
                f"{'correct' if desired_correct else 'incorrect'}_"
                f"row_{int(row['metadata_index'])}_gradcam.png"
            )
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.imshow(resized)
            ax.imshow(cam, cmap="jet", alpha=0.38, vmin=0, vmax=1)
            ax.set_title(
                f"CBM Grad-CAM sensitivity; true={CLASS_NAMES[int(labels[index])]}, "
                f"pred={CLASS_NAMES[target_class]}"
            )
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=140)
            plt.close(fig)
            saved.append(filename)
    return saved


def build_audit_records(
    valid_frame: pd.DataFrame,
    labels: np.ndarray,
    concept_features: np.ndarray,
    concept_targets: np.ndarray,
    concept_mapping: dict,
    concept_num_classes: dict[str, int],
    cbm_probabilities: np.ndarray,
    auditor_probabilities: np.ndarray,
    baseline_probabilities: np.ndarray,
    confidence_thresholds: dict,
    intervention_maximum: np.ndarray,
    intervention_thresholds: dict,
    cbm_stability: np.ndarray,
    auditor_stability: np.ndarray,
    stability_thresholds: dict,
    validation_weaknesses: dict,
) -> list[dict]:
    records = []
    offset = 0
    concept_blocks = {}
    for concept in CONCEPTS:
        width = concept_num_classes[concept]
        concept_blocks[concept] = concept_features[:, offset : offset + width]
        offset += width
    for index, row in valid_frame.iterrows():
        cbm_index = int(cbm_probabilities[index].argmax())
        auditor_index = int(auditor_probabilities[index].argmax())
        baseline_index = int(baseline_probabilities[index].argmax())
        flags = []
        if cbm_index != auditor_index:
            flags.append(
                {
                    "code": "model_disagreement",
                    "reason": "CBM and EfficientNet-B0 auditor predict different classes.",
                }
            )
        if cbm_probabilities[index].max() <= confidence_thresholds["cbm"]:
            flags.append(
                {
                    "code": "low_cbm_confidence",
                    "reason": "Maximum softmax probability is at or below the train-derived 10th percentile.",
                }
            )
        if auditor_probabilities[index].max() <= confidence_thresholds["auditor"]:
            flags.append(
                {
                    "code": "low_auditor_confidence",
                    "reason": "Maximum softmax probability is at or below the train-derived 10th percentile.",
                }
            )
        if intervention_maximum[index] >= intervention_thresholds["global"]:
            flags.append(
                {
                    "code": "high_concept_intervention_sensitivity",
                    "reason": "A specified concept-block intervention reaches the validation-derived 95th percentile.",
                }
            )
        if cbm_stability[index] >= stability_thresholds["cbm"]:
            flags.append(
                {
                    "code": "cbm_perturbation_instability",
                    "reason": "CBM probability change reaches the train-derived 95th percentile under predefined geometric perturbations.",
                }
            )
        if auditor_stability[index] >= stability_thresholds["auditor"]:
            flags.append(
                {
                    "code": "auditor_perturbation_instability",
                    "reason": "Auditor probability change reaches the train-derived 95th percentile under predefined geometric perturbations.",
                }
            )
        for model_name, class_recalls in validation_weaknesses.items():
            relevant_classes = {CLASS_NAMES[int(labels[index])]}
            if model_name == "cbm":
                relevant_classes.add(CLASS_NAMES[cbm_index])
            elif model_name == "auditor":
                relevant_classes.add(CLASS_NAMES[auditor_index])
            weak_classes = [
                name for name in relevant_classes
                if class_recalls.get(name, 1.0) < 0.50
            ]
            if weak_classes:
                flags.append(
                    {
                        "code": f"known_{model_name}_validation_class_weakness",
                        "classes": sorted(weak_classes),
                        "reason": (
                            "The model's validation recall for this true or predicted "
                            "class was below the predeclared 0.50 review threshold."
                        ),
                    }
                )
        concept_results = {}
        for concept_position, concept in enumerate(CONCEPTS):
            block = concept_blocks[concept][index]
            predicted_id = int(block.argmax())
            predicted_name = concept_mapping[concept][str(predicted_id)]
            training_support = confidence_thresholds["concept_training_support"][concept]
            label_support = training_support[predicted_name]
            concept_entry = {
                "predicted_label": predicted_name,
                "predicted_class_probability": float(block[predicted_id]),
                "max_probability": float(block.max()),
                "probabilities": {
                    concept_mapping[concept][str(class_id)]: float(block[class_id])
                    for class_id in range(len(block))
                },
                "validation_truth": (
                    None
                    if concept_targets[index, concept_position] < 0
                    else concept_mapping[concept][str(int(concept_targets[index, concept_position]))]
                ),
                "training_support_for_predicted_category": int(label_support),
            }
            concept_results[concept] = concept_entry
            if block.max() <= confidence_thresholds["concept"][concept]:
                flags.append(
                    {
                        "code": "low_concept_confidence",
                        "concept": concept,
                        "reason": "Maximum concept softmax is at or below its train-derived 10th percentile.",
                    }
                )
            if label_support < 10:
                flags.append(
                    {
                        "code": "low_training_support_for_predicted_concept",
                        "concept": concept,
                        "reason": "Predicted category has fewer than 10 labeled training examples.",
                    }
                )

        records.append(
            {
                "case_id": f"metadata_row_{int(row['metadata_index'])}",
                "true_diagnosis": CLASS_NAMES[int(labels[index])],
                "cbm": {
                    "predicted_class": CLASS_NAMES[cbm_index],
                    "probabilities": {
                        name: float(cbm_probabilities[index, class_id])
                        for class_id, name in enumerate(CLASS_NAMES)
                    },
                    "entropy_nats": float(
                        -np.sum(
                            cbm_probabilities[index]
                            * np.log(np.clip(cbm_probabilities[index], 1e-12, 1))
                        )
                    ),
                },
                "independent_auditor": {
                    "model": "EfficientNet-B0",
                    "predicted_class": CLASS_NAMES[auditor_index],
                    "probabilities": {
                        name: float(auditor_probabilities[index, class_id])
                        for class_id, name in enumerate(CLASS_NAMES)
                    },
                    "entropy_nats": float(
                        -np.sum(
                            auditor_probabilities[index]
                            * np.log(np.clip(auditor_probabilities[index], 1e-12, 1))
                        )
                    ),
                },
                "baseline_comparator": {
                    "predicted_class": CLASS_NAMES[baseline_index],
                    "probabilities": {
                        name: float(baseline_probabilities[index, class_id])
                        for class_id, name in enumerate(CLASS_NAMES)
                    },
                },
                "agreement": {
                    "cbm_and_auditor_agree": cbm_index == auditor_index,
                    "cbm_correct": cbm_index == int(labels[index]),
                    "auditor_correct": auditor_index == int(labels[index]),
                },
                "concepts": concept_results,
                "measurements": {
                    "max_probability_change_under_concept_intervention": float(
                        intervention_maximum[index]
                    ),
                    "max_probability_change_under_geometric_perturbation": float(
                        cbm_stability[index]
                    ),
                    "auditor_max_probability_change_under_geometric_perturbation": float(
                        auditor_stability[index]
                    ),
                },
                "flags": flags,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.bootstrap_replicates < 0:
        parser.error("epochs/patience must be positive and bootstrap count non-negative")

    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    train_frame, valid_frame, concept_mapping, concept_num_classes, diagnosis_mapping = (
        load_train_validation(args.dataset_root.resolve())
    )
    if len(train_frame) != EXPECTED_SIZES["train"] or len(valid_frame) != EXPECTED_SIZES["valid"]:
        raise ValueError("Unexpected official train/validation sizes.")

    run_dir = create_run_dir(args.output_dir)
    selected_concept_checkpoint = run_dir / "selected_concept_predictor.pth"
    concept_training_history_source = (
        CONCEPT_CHECKPOINT_PATH.parent / "training_history.csv"
    )
    if not concept_training_history_source.is_file():
        raise FileNotFoundError(
            "Selected concept predictor training history is missing: "
            f"{concept_training_history_source}"
        )
    shutil.copy2(CONCEPT_CHECKPOINT_PATH, selected_concept_checkpoint)
    shutil.copy2(
        concept_training_history_source,
        run_dir / "concept_training_history.csv",
    )
    (run_dir / "concept_class_mapping.json").write_text(
        json.dumps(concept_mapping, indent=2), encoding="utf-8"
    )
    (run_dir / "diagnosis_class_mapping.json").write_text(
        json.dumps(diagnosis_mapping, indent=2), encoding="utf-8"
    )
    preprocessing = {
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "color_mode": "RGB",
        "resize": "Resize((224,224))",
        "normalization_mean": IMAGE_MEAN,
        "normalization_std": IMAGE_STD,
        "concept_feature_transform": "deterministic evaluation transform",
        "training_augmentation_used_for_diagnosis_head_features": False,
    }
    (run_dir / "preprocessing.json").write_text(
        json.dumps(preprocessing, indent=2), encoding="utf-8"
    )
    eval_transformer = eval_transform()
    train_loader = DataLoader(
        Derm7ptDataset(train_frame, eval_transformer),
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        Derm7ptDataset(valid_frame, eval_transformer),
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    concept_model, baseline_model, auditor_model, checkpoint_summary = load_frozen_models(
        concept_mapping,
        concept_num_classes,
        device,
        concept_checkpoint_path=selected_concept_checkpoint,
    )

    train_features, train_concept_targets, train_labels, train_indices = (
        extract_concept_features(
            concept_model, train_loader, concept_num_classes, device
        )
    )
    valid_features, valid_concept_targets, valid_labels, valid_indices = (
        extract_concept_features(
            concept_model, valid_loader, concept_num_classes, device
        )
    )
    if not np.array_equal(train_indices, train_frame["metadata_index"].to_numpy()):
        raise ValueError("Train feature metadata order is inconsistent.")
    if not np.array_equal(valid_indices, valid_frame["metadata_index"].to_numpy()):
        raise ValueError("Validation feature metadata order is inconsistent.")
    np.savez_compressed(
        run_dir / "train_validation_features.npz",
        train_features=train_features,
        train_indices=train_indices,
        train_labels=train_labels,
        train_concept_targets=train_concept_targets,
        validation_features=valid_features,
        validation_indices=valid_indices,
        validation_labels=valid_labels,
        validation_concept_targets=valid_concept_targets,
        concepts=np.asarray(CONCEPTS),
        diagnosis_classes=np.asarray(CLASS_NAMES),
    )

    head, head_checkpoint, history = fit_aligned_diagnosis_head(
        train_features,
        train_labels,
        valid_features,
        valid_labels,
        concept_num_classes,
        run_dir,
        device,
        args.seed,
        args.epochs,
        args.patience,
    )
    cbm_valid_probabilities = diagnosis_probabilities(head, valid_features, device)
    baseline_valid_probabilities, baseline_labels, baseline_indices = predict_image_model(
        baseline_model, valid_loader, device
    )
    auditor_valid_probabilities, auditor_labels, auditor_indices = predict_image_model(
        auditor_model, valid_loader, device
    )
    if not (
        np.array_equal(valid_labels, baseline_labels)
        and np.array_equal(valid_labels, auditor_labels)
        and np.array_equal(valid_indices, baseline_indices)
        and np.array_equal(valid_indices, auditor_indices)
    ):
        raise ValueError("Models were not evaluated on the identical validation cohort.")

    concept_report = concept_metrics(
        valid_concept_targets, valid_features, concept_mapping, concept_num_classes
    )
    representation_summary = summarize_concept_feature_distributions(
        train_features,
        valid_features,
        concept_num_classes,
        concept_mapping,
    )
    baseline_metrics = compute_metrics(
        valid_labels, baseline_valid_probabilities, CLASS_NAMES,
        args.bootstrap_replicates, args.seed,
    )
    cbm_metrics = compute_metrics(
        valid_labels, cbm_valid_probabilities, CLASS_NAMES,
        args.bootstrap_replicates, args.seed + 1,
    )
    auditor_metrics = compute_metrics(
        valid_labels, auditor_valid_probabilities, CLASS_NAMES,
        args.bootstrap_replicates, args.seed + 2,
    )
    validation_weaknesses = {
        "cbm": {
            name: float(cbm_metrics["classification_report"][name]["recall"])
            for name in CLASS_NAMES
        },
        "auditor": {
            name: float(auditor_metrics["classification_report"][name]["recall"])
            for name in CLASS_NAMES
        },
        "baseline": {
            name: float(baseline_metrics["classification_report"][name]["recall"])
            for name in CLASS_NAMES
        },
    }

    offsets = {}
    offset = 0
    for concept in CONCEPTS:
        offsets[concept] = {"start": offset, "end": offset + concept_num_classes[concept]}
        offset += concept_num_classes[concept]
    train_supports = {}
    for concept_position, concept in enumerate(CONCEPTS):
        width = concept_num_classes[concept]
        labels_for_concept = train_concept_targets[:, concept_position]
        labels_for_concept = labels_for_concept[labels_for_concept >= 0]
        names = [concept_mapping[concept][str(i)] for i in range(width)]
        train_supports[concept] = {
            names[class_id]: int(np.sum(labels_for_concept == class_id))
            for class_id in range(width)
        }

    def max_probability(model, probabilities):
        return probabilities.max(axis=1)

    baseline_train_probabilities, _, _ = predict_image_model(
        baseline_model, train_loader, device
    )
    auditor_train_probabilities, _, _ = predict_image_model(
        auditor_model, train_loader, device
    )
    cbm_train_probabilities = diagnosis_probabilities(head, train_features, device)
    concept_confidence_thresholds = {}
    concept_offset = 0
    train_concept_confidence = {}
    for concept in CONCEPTS:
        width = concept_num_classes[concept]
        train_concept_confidence[concept] = train_features[
            :, concept_offset : concept_offset + width
        ].max(axis=1)
        concept_confidence_thresholds[concept] = float(
            np.quantile(train_concept_confidence[concept], 0.10)
        )
        concept_offset += width
    confidence_thresholds = {
        "cbm": float(np.quantile(max_probability(head, cbm_train_probabilities), 0.10)),
        "auditor": float(np.quantile(auditor_train_probabilities.max(axis=1), 0.10)),
        "baseline": float(np.quantile(baseline_train_probabilities.max(axis=1), 0.10)),
        "concept": concept_confidence_thresholds,
        "concept_training_support": train_supports,
        "derivation": (
            "10th percentile of maximum softmax confidence on training images/features; "
            "a review flag heuristic, not a medical threshold."
        ),
    }
    intervention_summary, intervention_thresholds, intervention_maximum = (
        intervention_effects(
            head,
            valid_features,
            concept_num_classes,
            train_concept_targets,
            device,
        )
    )
    cbm_train_stability, _ = stability_effects(
        concept_model, train_loader, device, head
    )
    auditor_train_stability, _ = stability_effects(
        auditor_model, train_loader, device
    )
    cbm_valid_stability, cbm_valid_perturbation_flips = stability_effects(
        concept_model, valid_loader, device, head
    )
    auditor_valid_stability, auditor_valid_perturbation_flips = stability_effects(
        auditor_model, valid_loader, device
    )
    stability_thresholds = {
        "cbm": float(np.quantile(cbm_train_stability, 0.95)),
        "auditor": float(np.quantile(auditor_train_stability, 0.95)),
        "derivation": (
            "95th percentile of max class-probability change on training images under "
            "horizontal flip and +/-5 degree rotation."
        ),
    }
    per_case_records = build_audit_records(
        valid_frame=valid_frame,
        labels=valid_labels,
        concept_features=valid_features,
        concept_targets=valid_concept_targets,
        concept_mapping=concept_mapping,
        concept_num_classes=concept_num_classes,
        cbm_probabilities=cbm_valid_probabilities,
        auditor_probabilities=auditor_valid_probabilities,
        baseline_probabilities=baseline_valid_probabilities,
        confidence_thresholds=confidence_thresholds,
        intervention_maximum=intervention_maximum,
        intervention_thresholds={
            "global": float(np.quantile(intervention_maximum, 0.95))
        },
        cbm_stability=cbm_valid_stability,
        auditor_stability=auditor_valid_stability,
        stability_thresholds=stability_thresholds,
        validation_weaknesses=validation_weaknesses,
    )
    for index, record in enumerate(per_case_records):
        record["measurements"]["cbm_prediction_changed_under_perturbation"] = bool(
            cbm_valid_perturbation_flips[index]
        )
        record["measurements"]["auditor_prediction_changed_under_perturbation"] = bool(
            auditor_valid_perturbation_flips[index]
        )

    agreement = cbm_valid_probabilities.argmax(1) == auditor_valid_probabilities.argmax(1)
    class_disagreement = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        rows = valid_labels == class_id
        class_disagreement[class_name] = {
            "true_case_count": int(rows.sum()),
            "disagreement_count": int((~agreement[rows]).sum()),
            "disagreement_rate": (
                float((~agreement[rows]).mean()) if rows.any() else None
            ),
        }
    audit_summary = {
        "validation_case_count": int(len(valid_labels)),
        "cbm_auditor_agreement_rate": float(agreement.mean()),
        "cbm_auditor_disagreement_count": int((~agreement).sum()),
        "classwise_disagreement": class_disagreement,
        "cbm_and_auditor_both_correct_count": int(
            np.sum(
                (cbm_valid_probabilities.argmax(1) == valid_labels)
                & (auditor_valid_probabilities.argmax(1) == valid_labels)
            )
        ),
        "cbm_and_auditor_both_wrong_count": int(
            np.sum(
                (cbm_valid_probabilities.argmax(1) != valid_labels)
                & (auditor_valid_probabilities.argmax(1) != valid_labels)
            )
        ),
        "perturbation_flip_counts": {
            "cbm": int(cbm_valid_perturbation_flips.sum()),
            "auditor": int(auditor_valid_perturbation_flips.sum()),
        },
        "validation_class_recall_below_0_50": {
            model_name: [
                name for name, recall in recalls.items() if recall < 0.50
            ]
            for model_name, recalls in validation_weaknesses.items()
        },
        "class_weakness_flag_threshold": 0.50,
        "limitations": [
            "Agreement is not proof of correctness; models share data, labels, and domain biases.",
            "The validation cohort selected the CBM diagnosis checkpoint; validation metrics and intervention thresholds are exploratory and selection-conditioned.",
            "The selected concept predictor was fit on training labels; diagnosis-head training features are in-sample, not unbiased OOF.",
            "The independent EfficientNet-B0 auditor was trained separately but uses the same training cohort and labels.",
            "Confidence and stability thresholds are heuristic review flags, not validated medical decision boundaries.",
            "Geometric perturbation sensitivity is not proof of label invariance for each lesion.",
            "No test split or historical test-derived artifact was read by this runner.",
        ],
    }
    audit_summary["disagreement_error_detection"] = (
        summarize_disagreement_detection(
            valid_labels,
            cbm_valid_probabilities.argmax(axis=1),
            auditor_valid_probabilities.argmax(axis=1),
            review_flags=np.asarray(
                [
                    any(
                        flag["code"]
                        in {
                            "model_disagreement",
                            "low_cbm_confidence",
                            "low_auditor_confidence",
                            "low_concept_confidence",
                        }
                        for flag in record["flags"]
                    )
                    for record in per_case_records
                ],
                dtype=bool,
            ),
        )
    )
    model_reports = {
        "image_only_resnet18_baseline": baseline_metrics,
        "feature_aligned_cbm_v1": cbm_metrics,
        "independent_efficientnet_b0_auditor": auditor_metrics,
    }
    validation_report = {
        "status": "validation-only exploratory evaluation",
        "protocol": {
            "train_cases": int(len(train_frame)),
            "validation_cases": int(len(valid_frame)),
            "test_data_accessed": False,
            "diagnosis_classes": CLASS_NAMES,
            "concept_order": CONCEPTS,
            "concept_dimensions": concept_num_classes,
            "concept_feature_slices": offsets,
            "preprocessing": {
                "resize": [IMAGE_SIZE, IMAGE_SIZE],
                "normalization_mean": IMAGE_MEAN,
                "normalization_std": IMAGE_STD,
                "training_features_use_eval_transform_for_alignment": True,
            },
            "concept_checkpoint": {
                "path": "selected_concept_predictor.pth",
                "sha256": checkpoint_summary["concept_predictor"]["sha256"],
                "selected_epoch": checkpoint_summary["concept_predictor"]["epoch"],
                "selected_using": "original validation mean concept macro-F1",
                "training_history": "concept_training_history.csv",
            },
            "feature_distribution_summary": (
                "validation_report.json:concept_representation_distribution"
            ),
            "cbm_feature_generation": (
                "One frozen selected ResNet-18 concept checkpoint generates "
                "both train and validation probability features."
            ),
            "training_feature_provenance": (
                "In-sample predictions on the 413 training cases. Explicitly not OOF; "
                "not an unbiased estimate of concept generalization."
            ),
            "auditor_provenance": checkpoint_summary["independent_auditor"],
            "threshold_derivation": {
                "low_confidence": confidence_thresholds["derivation"],
                "low_concept_support": (
                    "Fewer than 10 labeled training examples in predicted concept category."
                ),
                "intervention_sensitivity": (
                    "Validation 95th percentile of per-case maximum diagnosis probability "
                    "change across uniform and train-label-prior replacement."
                ),
                "perturbation_instability": stability_thresholds["derivation"],
                "validation_class_weakness": (
                    "A validation recall below 0.50 for the true or model-predicted "
                    "class; exploratory and selection-conditioned."
                ),
            },
            "uncertainty_note": (
                "Bootstrap intervals resample validation cases and are descriptive; "
                "they do not account for training/selection uncertainty."
            ),
        },
        "checkpoints": checkpoint_summary,
        "concept_validation_metrics": concept_report,
        "concept_representation_distribution": representation_summary,
        "diagnosis_validation_metrics": model_reports,
        "auditor_comparison": audit_summary,
        "confidence_thresholds": confidence_thresholds,
        "stability_thresholds": stability_thresholds,
        "intervention_sensitivity_thresholds": intervention_thresholds,
        "intervention_summary": intervention_summary,
        "baseline_vs_cbm_comparison": {
            "validation_cohort_match": True,
            "accuracy_difference_cbm_minus_baseline": (
                cbm_metrics["accuracy"] - baseline_metrics["accuracy"]
            ),
            "macro_f1_difference_cbm_minus_baseline": (
                cbm_metrics["macro_f1"] - baseline_metrics["macro_f1"]
            ),
            "melanoma_sensitivity_difference_cbm_minus_baseline": (
                cbm_metrics["melanoma_one_vs_rest"]["sensitivity_recall"]
                - baseline_metrics["melanoma_one_vs_rest"]["sensitivity_recall"]
            ),
            "interpretation": (
                "Same validation rows and mappings; performance differences do not "
                "establish superiority or clinical utility."
            ),
        },
    }
    (run_dir / "validation_report.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8"
    )
    (run_dir / "validation_audit_records.json").write_text(
        json.dumps(per_case_records, indent=2), encoding="utf-8"
    )
    (run_dir / "intervention_sensitivity.json").write_text(
        json.dumps(intervention_summary, indent=2), encoding="utf-8"
    )
    flattened = []
    for record in per_case_records:
        flat = {
            "case_id": record["case_id"],
            "true_diagnosis": record["true_diagnosis"],
            "cbm_prediction": record["cbm"]["predicted_class"],
            "auditor_prediction": record["independent_auditor"]["predicted_class"],
            "baseline_prediction": record["baseline_comparator"]["predicted_class"],
            "cbm_auditor_agree": record["agreement"]["cbm_and_auditor_agree"],
            "cbm_entropy_nats": record["cbm"]["entropy_nats"],
            "cbm_stability_max_probability_change": record["measurements"][
                "max_probability_change_under_geometric_perturbation"
            ],
            "auditor_stability_max_probability_change": record["measurements"][
                "auditor_max_probability_change_under_geometric_perturbation"
            ],
            "audit_flags": "|".join(flag["code"] for flag in record["flags"]),
        }
        for name in CLASS_NAMES:
            flat[f"cbm_probability_{name}"] = record["cbm"]["probabilities"][name]
            flat[f"auditor_probability_{name}"] = record["independent_auditor"]["probabilities"][name]
            flat[f"baseline_probability_{name}"] = record["baseline_comparator"]["probabilities"][name]
        flattened.append(flat)
    pd.DataFrame(flattened).to_csv(
        run_dir / "validation_predictions_and_flags.csv", index=False
    )
    pd.DataFrame(
        {
            "metadata_index": train_indices,
            "feature_protocol": "selected checkpoint in-sample, not OOF",
            "training_diagnosis": [CLASS_NAMES[label] for label in train_labels],
        }
    ).to_csv(run_dir / "training_case_manifest.csv", index=False)
    if not args.no_gradcam:
        filenames = save_gradcam_examples(
            concept_model,
            head,
            valid_frame,
            valid_labels,
            cbm_valid_probabilities,
            device,
            run_dir,
        )
        validation_report["gradcam_visualizations"] = filenames
        (run_dir / "validation_report.json").write_text(
            json.dumps(validation_report, indent=2), encoding="utf-8"
        )
    run_configuration = {
        "run_directory": str(run_dir),
        "seed": args.seed,
        "device": str(device),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "dataset_root": str(args.dataset_root.resolve()),
        "metadata": str(METADATA_PATH.relative_to(PROJECT_ROOT)),
        "train_split": str((args.dataset_root / "meta" / "train_indexes.csv").resolve()),
        "validation_split": str((args.dataset_root / "meta" / "valid_indexes.csv").resolve()),
        "test_split_accessed": False,
        "head_training": {
            "epochs_maximum": args.epochs,
            "early_stopping_patience": args.patience,
            "selected_epoch": int(head_checkpoint["selected_epoch"]),
            "best_validation_macro_f1": float(
                head_checkpoint["best_validation_macro_f1"]
            ),
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 32,
            "class_weights": dict(
                zip(CLASS_NAMES, weighted_cross_entropy_weights(train_labels).tolist())
            ),
        },
        "class_mappings": {
            "diagnosis": diagnosis_mapping,
            "concepts": concept_mapping,
        },
        "checkpoints": checkpoint_summary,
        "artifacts": {
            "concept_checkpoint": "selected_concept_predictor.pth",
            "concept_training_history": "concept_training_history.csv",
            "concept_mapping": "concept_class_mapping.json",
            "diagnosis_mapping": "diagnosis_class_mapping.json",
            "preprocessing": "preprocessing.json",
            "diagnosis_head": "aligned_diagnosis_head.pth",
            "training_history": "training_history.csv",
            "validation_report": "validation_report.json",
            "per_case_audit": "validation_audit_records.json",
            "feature_archive": "train_validation_features.npz",
        },
    }
    (run_dir / "experiment_config.json").write_text(
        json.dumps(run_configuration, indent=2), encoding="utf-8"
    )
    print(f"\nSaved versioned experiment outputs to {run_dir}")
    print(
        f"CBM validation accuracy={cbm_metrics['accuracy']:.4f}, "
        f"macro-F1={cbm_metrics['macro_f1']:.4f}; "
        f"auditor agreement={audit_summary['cbm_auditor_agreement_rate']:.4f}"
    )


if __name__ == "__main__":
    main()
