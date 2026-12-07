"""Validation-only reliability audit for the frozen Derm7pt CBM."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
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
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as vision_functional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm
import run_oracle_concept_benchmark as oracle


BASE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "concept_explanation_reliability"
SEED = 42
BATCH_SIZE = 16
NUM_WORKERS = 0
TRANSFORMATIONS = {
    "horizontal_flip": {"kind": "horizontal_flip", "degrees": 0},
    "rotate_plus_5_degrees": {"kind": "rotate", "degrees": 5},
    "rotate_minus_5_degrees": {"kind": "rotate", "degrees": -5},
}
CAM_LAYER_NAME = "concept_predictor.backbone.layer4[-1]"
CAM_TOP_FRACTION = 0.20


IMPLEMENTATION_PLAN = """# Implementation Plan

1. Load only the original training and validation rows through the existing
   split-aware metadata helper; verify the 413/203 identities, labels, image
   paths, class mappings, and 19-feature order.
2. Strictly load the frozen concept predictor and CBM diagnosis head. Measure
   validation concept agreement, per-class metrics, confusion matrices, and
   multiclass Brier scores from predicted concept probabilities.
3. Intervene on one probability block at a time with a uniform distribution
   and a training-label-only marginal prior; record per-case and per-class
   diagnosis probability/prediction changes without updating model weights.
4. Compare frozen CBM predictions and diagnosis-target Grad-CAM maps on
   validation images and predefined horizontal-flip / +/-5-degree transforms;
   inverse-align maps before stability metrics.
5. Summarize diagnosis correctness, concept errors/confidence, and melanoma
   false-negative versus true-positive associations. Save timestamped evidence,
   hashes, versions, configurations, visual examples, and limitations.

All results are descriptive validation analyses. Historical test exposure is
unknown. No test split index, image, label, prediction, or metric is accessed.
"""

LIMITATIONS = """# Limitations

- This is a research-prototype audit on the fixed 203-case validation split,
  not clinical validation, a safety assessment, or an estimate of deployment
  performance.
- Historical exposure of the nominal test split before the frozen evaluation
  is unknown. This audit does not inspect or resolve that provenance question.
- Derm7pt provides image-level concept labels here, not pixel-level concept
  regions. Concept agreement measures classification only, not localization.
- The repository had no pre-existing Grad-CAM implementation. This run uses
  gradients of the frozen CBM diagnosis logit through the concept predictor's
  final ResNet stage. It is a model-sensitivity visualization, not proof of
  clinical concept presence, causal reasoning, or faithful human explanation.
- Horizontal flips and +/-5-degree rotations are predefined mild geometric
  perturbations. Their label preservation is an assumption, not guaranteed for
  every lesion; no claim is made that all dermoscopic concepts are invariant.
- Uniform and training-prior concept vectors may be out of distribution for
  the CBM. Intervention effects measure sensitivity to those specified inputs,
  not medical causality or clinical importance.
- Melanoma false-negative associations are exploratory, descriptive, and
  potentially affected by small class counts and multiple comparisons. No
  causal or inferential claim is made.
- The train-derived concept prior uses training concept labels only. Validation
  labels are used only for evaluation and grouping, never for fitting models or
  computing the intervention prior.
"""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_equal(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[key], second[key]) for key in first
    )


def make_run_output_dir() -> Path:
    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir = BASE_OUTPUT_DIR / timestamp
    run_dir.mkdir(exist_ok=False)
    return run_dir


def validate_source():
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
        raise ValueError("Expected original train/validation counts of 413/203")
    if not np.array_equal(
        train_frame["metadata_index"].to_numpy(dtype=np.int64), train_indices
    ):
        raise AssertionError("Training metadata rows differ from original split order")
    if not np.array_equal(
        valid_frame["metadata_index"].to_numpy(dtype=np.int64), valid_indices
    ):
        raise AssertionError("Validation metadata rows differ from original split order")
    if set(train_indices) & set(valid_indices):
        raise ValueError("Training and validation split indices overlap")

    feature_slices = {}
    offset = 0
    for concept in cbm.CONCEPTS:
        width = concept_num_classes[concept]
        feature_slices[concept] = {
            "start": offset,
            "end": offset + width,
            "class_names": concept_class_names[concept],
        }
        offset += width
    if offset != 19:
        raise ValueError(f"Verified concept heads total {offset}, expected 19 features")

    diagnosis_class_names = [
        diagnosis_mapping[class_id] for class_id in range(len(diagnosis_mapping))
    ]
    if diagnosis_class_names != ["BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"]:
        raise ValueError("Verified diagnosis class order differs from frozen project order")

    valid_frame = valid_frame.copy()
    valid_frame["resolved_image_path"] = [
        str(cbm.resolve_image_path(row)) for _, row in valid_frame.iterrows()
    ]
    missing_images = [
        path for path in valid_frame["resolved_image_path"] if not Path(path).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} validation images are missing; "
            f"examples: {missing_images[:3]}"
        )

    for concept in cbm.CONCEPTS:
        grouped_column = f"{concept}_grouped"
        id_column = f"{concept}_id"
        if valid_frame[grouped_column].isna().any() or valid_frame[id_column].isna().any():
            raise ValueError(f"Validation labels are missing for {concept}")
        label_to_id = {
            name: class_id
            for class_id, name in enumerate(concept_class_names[concept])
        }
        mapped = valid_frame[grouped_column].map(label_to_id)
        if mapped.isna().any() or not np.array_equal(
            mapped.to_numpy(dtype=np.int64),
            valid_frame[id_column].to_numpy(dtype=np.int64),
        ):
            raise ValueError(f"Validation concept labels/IDs disagree for {concept}")

    if valid_frame["diagnosis_5class"].isna().any() or valid_frame["diagnosis_id"].isna().any():
        raise ValueError("Validation diagnosis labels or IDs are missing")
    expected_diagnosis_ids = valid_frame["diagnosis_5class"].map(
        {name: class_id for class_id, name in diagnosis_mapping.items()}
    )
    if expected_diagnosis_ids.isna().any() or not np.array_equal(
        expected_diagnosis_ids.to_numpy(dtype=np.int64),
        valid_frame["diagnosis_id"].to_numpy(dtype=np.int64),
    ):
        raise ValueError("Validation diagnosis names/IDs disagree with verified mapping")

    return {
        "train_frame": train_frame,
        "valid_frame": valid_frame,
        "train_indices": train_indices,
        "valid_indices": valid_indices,
        "concept_class_names": concept_class_names,
        "concept_num_classes": concept_num_classes,
        "diagnosis_mapping": diagnosis_mapping,
        "diagnosis_class_names": diagnosis_class_names,
        "feature_slices": feature_slices,
    }


def load_frozen_models(source):
    concept_path = cbm.CONCEPT_CHECKPOINT_PATH
    head_path = cbm.OUTPUT_DIR / "best_cbm_diagnosis_head.pth"
    mapping_path = cbm.CONCEPT_MAPPING_PATH
    diagnosis_mapping_path = cbm.OUTPUT_DIR / "diagnosis_class_mapping.json"
    for path in (concept_path, head_path, mapping_path, diagnosis_mapping_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen audit artifact is missing: {path}")

    concept_mapping_artifact = json.loads(mapping_path.read_text(encoding="utf-8"))
    expected_concept_mapping = {
        concept: {
            str(class_id): label
            for class_id, label in enumerate(source["concept_class_names"][concept])
        }
        for concept in cbm.CONCEPTS
    }
    if concept_mapping_artifact != expected_concept_mapping:
        raise ValueError("Saved concept mapping differs from verified metadata")
    diagnosis_mapping_artifact = json.loads(
        diagnosis_mapping_path.read_text(encoding="utf-8")
    )
    expected_diagnosis_mapping = {
        str(class_id): name
        for class_id, name in enumerate(source["diagnosis_class_names"])
    }
    if diagnosis_mapping_artifact != expected_diagnosis_mapping:
        raise ValueError("Saved diagnosis mapping differs from verified metadata")

    concept_checkpoint = torch.load(
        f=concept_path, map_location="cpu", weights_only=True
    )
    diagnosis_checkpoint = torch.load(
        f=head_path, map_location="cpu", weights_only=True
    )
    if not isinstance(concept_checkpoint, dict) or not isinstance(diagnosis_checkpoint, dict):
        raise ValueError("Frozen checkpoints must contain dictionaries")

    expected_num_classes = source["concept_num_classes"]
    if concept_checkpoint.get("concepts") != cbm.CONCEPTS:
        raise ValueError("Concept checkpoint order does not match verified order")
    if concept_checkpoint.get("class_names") != source["concept_class_names"]:
        raise ValueError("Concept checkpoint class mapping mismatch")
    if concept_checkpoint.get("num_classes") != expected_num_classes:
        raise ValueError("Concept checkpoint output dimensions mismatch")
    if diagnosis_checkpoint.get("input_dimension") != 19:
        raise ValueError("CBM diagnosis checkpoint does not declare 19 inputs")
    if diagnosis_checkpoint.get("output_dimension") != len(source["diagnosis_class_names"]):
        raise ValueError("CBM diagnosis checkpoint output dimension mismatch")
    if diagnosis_checkpoint.get("concept_order") != cbm.CONCEPTS:
        raise ValueError("CBM diagnosis checkpoint concept order mismatch")
    if diagnosis_checkpoint.get("concept_num_classes") != expected_num_classes:
        raise ValueError("CBM diagnosis checkpoint concept dimensions mismatch")
    if diagnosis_checkpoint.get("diagnosis_mapping") != expected_diagnosis_mapping:
        raise ValueError("CBM diagnosis checkpoint class mapping mismatch")

    concept_model = cbm.SevenConceptResNet18(
        expected_num_classes, pretrained=False
    )
    diagnosis_head = cbm.DiagnosisHead(
        19, len(source["diagnosis_class_names"])
    )
    concept_model.load_state_dict(concept_checkpoint["model_state_dict"], strict=True)
    diagnosis_head.load_state_dict(
        diagnosis_checkpoint["model_state_dict"], strict=True
    )
    concept_model = concept_model.to(cbm.DEVICE).eval()
    diagnosis_head = diagnosis_head.to(cbm.DEVICE).eval()
    for parameter in concept_model.parameters():
        parameter.requires_grad_(False)
    for parameter in diagnosis_head.parameters():
        parameter.requires_grad_(False)

    return {
        "concept_model": concept_model,
        "diagnosis_head": diagnosis_head,
        "concept_checkpoint": concept_checkpoint,
        "diagnosis_checkpoint": diagnosis_checkpoint,
        "checkpoint_paths": {
            "concept_predictor": concept_path,
            "cbm_diagnosis_head": head_path,
        },
    }


class ValidationDataset(Dataset):
    def __init__(self, frame, transform_name="identity"):
        self.frame = frame.reset_index(drop=True)
        self.transform_name = transform_name

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["resolved_image_path"]) as source:
            image = source.convert("RGB").resize(
                (224, 224), resample=Image.Resampling.BILINEAR
            )
            image_tensor = vision_functional.to_tensor(image)
            transform = TRANSFORMATIONS.get(self.transform_name)
            if transform is not None:
                if transform["kind"] == "horizontal_flip":
                    image_tensor = vision_functional.hflip(image_tensor)
                elif transform["kind"] == "rotate":
                    image_tensor = vision_functional.rotate(
                        image_tensor,
                        angle=transform["degrees"],
                        interpolation=InterpolationMode.BILINEAR,
                        expand=False,
                        fill=[0.0, 0.0, 0.0],
                    )
                else:
                    raise ValueError(f"Unsupported transform: {transform}")
            image_tensor = vision_functional.normalize(
                image_tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )

        concept_labels = torch.tensor(
            [int(row[f"{concept}_id"]) for concept in cbm.CONCEPTS],
            dtype=torch.long,
        )
        return (
            image_tensor,
            concept_labels,
            torch.tensor(int(row["diagnosis_id"]), dtype=torch.long),
            int(row["metadata_index"]),
        )


def model_probabilities(concept_model, diagnosis_head, images):
    logits = concept_model(images)
    concept_blocks = [
        torch.softmax(logits[concept], dim=1) for concept in cbm.CONCEPTS
    ]
    concept_features = torch.cat(concept_blocks, dim=1)
    if concept_features.shape[1] != 19:
        raise ValueError(f"Expected 19 concept probabilities, got {concept_features.shape[1]}")
    diagnosis_logits = diagnosis_head(concept_features)
    diagnosis_probabilities = torch.softmax(diagnosis_logits, dim=1)
    if not torch.isfinite(concept_features).all() or not torch.isfinite(diagnosis_probabilities).all():
        raise ValueError("Model produced NaN/Inf probabilities")
    return concept_features, diagnosis_logits, diagnosis_probabilities


def compute_cam_batch(concept_model, diagnosis_head, images, target_classes):
    activations = []
    gradients = []

    def capture_activation(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda gradient: gradients.append(gradient))

    target_layer = concept_model.backbone.layer4[-1]
    handle = target_layer.register_forward_hook(capture_activation)
    try:
        images = images.to(cbm.DEVICE).detach().requires_grad_(True)
        concept_features, diagnosis_logits, diagnosis_probabilities = model_probabilities(
            concept_model, diagnosis_head, images
        )
        if target_classes is None:
            target_classes = diagnosis_probabilities.detach().argmax(dim=1)
        selected_scores = diagnosis_logits.gather(
            1, target_classes.to(cbm.DEVICE).view(-1, 1)
        ).sum()
        concept_model.zero_grad(set_to_none=True)
        diagnosis_head.zero_grad(set_to_none=True)
        selected_scores.backward()
        if len(activations) != 1 or len(gradients) != 1:
            raise RuntimeError("Grad-CAM hooks did not capture exactly one tensor pair")
        activations_tensor = activations[0]
        gradients_tensor = gradients[0]
        channel_weights = gradients_tensor.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((channel_weights * activations_tensor).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        minimum = cam.amin(dim=(2, 3), keepdim=True)
        maximum = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - minimum) / (maximum - minimum).clamp_min(1e-8)
        if not torch.isfinite(cam).all():
            raise ValueError("Grad-CAM map contains NaN/Inf values")
        return (
            concept_features.detach().cpu().numpy().astype(np.float32),
            diagnosis_probabilities.detach().cpu().numpy().astype(np.float32),
            cam[:, 0].detach().cpu().numpy().astype(np.float32),
        )
    finally:
        handle.remove()


def collect_validation_outputs(source, models):
    dataset = ValidationDataset(source["valid_frame"])
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=cbm.DEVICE.type == "cuda",
    )
    concept_features = []
    diagnosis_probabilities = []
    concept_labels = []
    diagnosis_labels = []
    metadata_indices = []
    cams = []
    offset = 0

    for images, batch_concepts, batch_diagnoses, batch_indices in loader:
        if not np.array_equal(
            batch_indices.numpy(),
            source["valid_indices"][offset:offset + len(batch_indices)],
        ):
            raise AssertionError("Inference batch contains a non-validation or reordered case")
        batch_features, batch_probs, batch_cams = compute_cam_batch(
            models["concept_model"], models["diagnosis_head"], images, None
        )
        concept_features.append(batch_features)
        diagnosis_probabilities.append(batch_probs)
        concept_labels.append(batch_concepts.numpy().astype(np.int64))
        diagnosis_labels.append(batch_diagnoses.numpy().astype(np.int64))
        metadata_indices.extend(batch_indices.numpy().astype(np.int64).tolist())
        cams.append(batch_cams)
        offset += len(batch_indices)

    features = np.concatenate(concept_features)
    diagnosis_probs = np.concatenate(diagnosis_probabilities)
    y_concepts = np.concatenate(concept_labels)
    y_diagnosis = np.concatenate(diagnosis_labels)
    cam_maps = np.concatenate(cams)
    metadata_indices = np.asarray(metadata_indices, dtype=np.int64)
    if len(metadata_indices) != 203 or not np.array_equal(
        metadata_indices, source["valid_indices"]
    ):
        raise AssertionError("Audit outputs must contain exactly the original validation cases")
    if features.shape != (203, 19) or diagnosis_probs.shape != (203, 5):
        raise ValueError("Unexpected validation prediction tensor dimensions")
    if y_concepts.shape != (203, len(cbm.CONCEPTS)) or cam_maps.shape != (203, 224, 224):
        raise ValueError("Unexpected validation label or Grad-CAM dimensions")
    if not all(np.isfinite(array).all() for array in (features, diagnosis_probs, cam_maps)):
        raise ValueError("Validation outputs contain NaN/Inf")
    return {
        "features": features,
        "diagnosis_probabilities": diagnosis_probs,
        "concept_labels": y_concepts,
        "diagnosis_labels": y_diagnosis,
        "metadata_indices": metadata_indices,
        "cam_maps": cam_maps,
    }


def multiclass_brier_score(probabilities, labels, class_count):
    one_hot = np.eye(class_count, dtype=np.float64)[labels]
    return float(np.square(probabilities.astype(np.float64) - one_hot).sum(axis=1).mean())


def normalized_entropy(probabilities):
    class_count = probabilities.shape[1]
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1
    )
    return entropy / np.log(class_count) if class_count > 1 else np.zeros(len(probabilities))


def build_concept_metrics(source, outputs, run_dir):
    rows = []
    aggregate = {"accuracy": [], "macro_f1": [], "brier_score": []}
    prediction_table = pd.DataFrame({
        "metadata_index": outputs["metadata_indices"],
        "true_diagnosis_id": outputs["diagnosis_labels"],
    })

    for position, concept in enumerate(cbm.CONCEPTS):
        bounds = source["feature_slices"][concept]
        probabilities = outputs["features"][:, bounds["start"]:bounds["end"]]
        labels = outputs["concept_labels"][:, position]
        class_names = source["concept_class_names"][concept]
        class_ids = list(range(len(class_names)))
        predictions = probabilities.argmax(axis=1)
        matrix = confusion_matrix(labels, predictions, labels=class_ids)
        report = cast(dict[str, Any], classification_report(
            labels,
            predictions,
            labels=class_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ))
        accuracy = float(accuracy_score(labels, predictions))
        macro_f1 = float(report["macro avg"]["f1-score"])
        brier = multiclass_brier_score(probabilities, labels, len(class_names))
        class_metrics = {
            name: {
                "support": int(report[name]["support"]),
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
            }
            for name in class_names
        }
        rows.append({
            "concept": concept,
            "validation_support": len(labels),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "multiclass_brier_score_sum_over_classes": brier,
            "brier_convention": "mean over samples of sum across classes (p-one_hot)^2; lower is better",
            "ground_truth_class_distribution": json.dumps({
                name: int((labels == class_id).sum())
                for class_id, name in enumerate(class_names)
            }, sort_keys=True),
            "predicted_class_distribution": json.dumps({
                name: int((predictions == class_id).sum())
                for class_id, name in enumerate(class_names)
            }, sort_keys=True),
            "per_class_metrics": json.dumps(class_metrics, sort_keys=True),
            "performance_type": "image-level concept classification; not localization",
        })
        aggregate["accuracy"].append(accuracy)
        aggregate["macro_f1"].append(macro_f1)
        aggregate["brier_score"].append(brier)

        pd.DataFrame(
            matrix,
            index=[f"true_{name}" for name in class_names],
            columns=[f"predicted_{name}" for name in class_names],
        ).to_csv(run_dir / "concept_confusion_matrices" / f"{concept}.csv")

        prediction_table[f"{concept}_true_id"] = labels
        prediction_table[f"{concept}_predicted_id"] = predictions
        prediction_table[f"{concept}_max_probability"] = probabilities.max(axis=1)
        prediction_table[f"{concept}_true_label_probability"] = probabilities[
            np.arange(len(labels)), labels
        ]
        prediction_table[f"{concept}_normalized_entropy"] = normalized_entropy(probabilities)
        for class_id, class_name in enumerate(class_names):
            prediction_table[f"{concept}_probability_{class_id}_{class_name}"] = probabilities[:, class_id]

    rows.append({
        "concept": "unweighted_mean_across_7_concepts",
        "validation_support": 203,
        "accuracy": float(np.mean(aggregate["accuracy"])),
        "macro_f1": float(np.mean(aggregate["macro_f1"])),
        "weighted_f1": np.nan,
        "multiclass_brier_score_sum_over_classes": float(np.mean(aggregate["brier_score"])),
        "brier_convention": "unweighted mean of the seven concept-specific multiclass Brier scores",
        "ground_truth_class_distribution": "",
        "predicted_class_distribution": "",
        "per_class_metrics": "",
        "performance_type": "descriptive macro-average across concepts; not a pooled patient metric",
    })
    prediction_table["predicted_diagnosis_id"] = outputs["diagnosis_probabilities"].argmax(axis=1)
    prediction_table["diagnosis_correct"] = (
        prediction_table["predicted_diagnosis_id"].to_numpy()
        == outputs["diagnosis_labels"]
    )
    for class_id, class_name in enumerate(source["diagnosis_class_names"]):
        prediction_table[f"diagnosis_probability_{class_name}"] = outputs[
            "diagnosis_probabilities"
        ][:, class_id]
    prediction_table.to_csv(run_dir / "validation_predictions.csv", index=False)
    return pd.DataFrame(rows), prediction_table


def save_diagnosis_metrics(source, outputs, run_dir):
    labels = outputs["diagnosis_labels"]
    probabilities = outputs["diagnosis_probabilities"]
    predictions = probabilities.argmax(axis=1)
    class_names = source["diagnosis_class_names"]
    class_ids = list(range(len(class_names)))
    report = cast(dict[str, Any], classification_report(
        labels,
        predictions,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    ))
    confusion = confusion_matrix(labels, predictions, labels=class_ids)
    melanoma_name = "Melanoma"
    metrics = {
        "validation_support": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
        "melanoma_recall": float(report[melanoma_name]["recall"]),
        "confusion_matrix": confusion.tolist(),
        "class_order": class_names,
    }
    (run_dir / "diagnosis_validation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        confusion,
        index=[f"true_{name}" for name in class_names],
        columns=[f"predicted_{name}" for name in class_names],
    ).to_csv(run_dir / "diagnosis_confusion_matrix.csv")
    return metrics


def compare_saved_validation_metrics(diagnosis_metrics, run_dir):
    saved_path = cbm.OUTPUT_DIR / "validation_metrics.json"
    if not saved_path.is_file():
        comparison = {
            "saved_metrics_file": str(saved_path.relative_to(PROJECT_ROOT)),
            "available": False,
            "note": "No saved validation metric artifact was found.",
        }
    else:
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        metric_comparisons = {}
        for metric in ("accuracy", "macro_f1", "melanoma_recall"):
            if metric in saved:
                current = diagnosis_metrics[metric]
                metric_comparisons[metric] = {
                    "saved": float(saved[metric]),
                    "recomputed": float(current),
                    "absolute_difference": float(abs(float(saved[metric]) - current)),
                    "matches_within_1e-8": bool(np.isclose(saved[metric], current, atol=1e-8, rtol=0)),
                }
        class_f1_comparisons = {}
        saved_classes = saved.get("per_class", {})
        for class_name, current in diagnosis_metrics["per_class"].items():
            if class_name in saved_classes:
                saved_f1 = saved_classes[class_name].get(
                    "f1-score", saved_classes[class_name].get("f1")
                )
                if saved_f1 is not None:
                    class_f1_comparisons[class_name] = {
                        "saved": float(saved_f1),
                        "recomputed": float(current["f1"]),
                        "matches_within_1e-8": bool(np.isclose(saved_f1, current["f1"], atol=1e-8, rtol=0)),
                    }
        comparison = {
            "saved_metrics_file": str(saved_path.relative_to(PROJECT_ROOT)),
            "available": True,
            "metrics": metric_comparisons,
            "per_class_f1": class_f1_comparisons,
            "all_compared_values_match": bool(
                all(value["matches_within_1e-8"] for value in metric_comparisons.values())
                and all(value["matches_within_1e-8"] for value in class_f1_comparisons.values())
            ),
            "interpretation": "Fresh predictions from the strictly loaded and hash-recorded frozen checkpoints are the audit source of truth. A mismatch means the existing report/checkpoint pairing requires provenance review; no model selection or tuning was performed.",
        }
    (run_dir / "saved_validation_metrics_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    return comparison


def run_interventions(source, outputs, run_dir):
    features = outputs["features"]
    true_diagnoses = outputs["diagnosis_labels"]
    class_names = source["diagnosis_class_names"]
    melanoma_id = class_names.index("Melanoma")
    original_probs = outputs["diagnosis_probabilities"]
    original_predictions = original_probs.argmax(axis=1)
    train_frame = source["train_frame"]
    case_rows = []
    for concept in cbm.CONCEPTS:
        bounds = source["feature_slices"][concept]
        width = bounds["end"] - bounds["start"]
        train_ids = train_frame[f"{concept}_id"].to_numpy(dtype=np.int64)
        class_counts = np.bincount(train_ids, minlength=width)
        if np.any(class_counts == 0):
            raise ValueError(f"Training prior is undefined for concept {concept}")
        train_prior = class_counts.astype(np.float64) / class_counts.sum()
        interventions = {
            "uniform": np.full(width, 1.0 / width, dtype=np.float32),
            "training_label_prior": train_prior.astype(np.float32),
        }
        for intervention_name, replacement in interventions.items():
            intervened_features = features.copy()
            intervened_features[:, bounds["start"]:bounds["end"]] = replacement
            if not np.isfinite(intervened_features).all():
                raise ValueError("Intervention created NaN/Inf feature values")
            with torch.no_grad():
                logits = models_head = source["diagnosis_head"](
                    torch.from_numpy(intervened_features).to(cbm.DEVICE)
                )
                intervened_probs = torch.softmax(logits, dim=1).cpu().numpy()
            if not np.isfinite(intervened_probs).all():
                raise ValueError("Intervention produced NaN/Inf diagnosis probabilities")
            intervened_predictions = intervened_probs.argmax(axis=1)
            for index in range(len(true_diagnoses)):
                original_class = int(original_predictions[index])
                true_class = int(true_diagnoses[index])
                case_rows.append({
                    "metadata_index": int(outputs["metadata_indices"][index]),
                    "concept": concept,
                    "intervention": intervention_name,
                    "true_diagnosis": class_names[true_class],
                    "original_predicted_diagnosis": class_names[original_class],
                    "intervened_predicted_diagnosis": class_names[int(intervened_predictions[index])],
                    "prediction_changed": bool(intervened_predictions[index] != original_class),
                    "melanoma_probability_before": float(original_probs[index, melanoma_id]),
                    "melanoma_probability_after": float(intervened_probs[index, melanoma_id]),
                    "melanoma_probability_delta": float(intervened_probs[index, melanoma_id] - original_probs[index, melanoma_id]),
                    "original_predicted_class_probability_before": float(original_probs[index, original_class]),
                    "original_predicted_class_probability_after": float(intervened_probs[index, original_class]),
                    "original_predicted_class_probability_delta": float(intervened_probs[index, original_class] - original_probs[index, original_class]),
                    "ground_truth_diagnosis_probability_before": float(original_probs[index, true_class]),
                    "ground_truth_diagnosis_probability_after": float(intervened_probs[index, true_class]),
                    "ground_truth_diagnosis_probability_delta": float(intervened_probs[index, true_class] - original_probs[index, true_class]),
                    "replacement_probability_vector": json.dumps(replacement.astype(float).tolist()),
                })

    case_results = pd.DataFrame(case_rows)
    case_results.to_csv(run_dir / "concept_intervention_case_results.csv", index=False)
    summary = case_results.groupby(
        ["concept", "intervention", "true_diagnosis"], sort=False
    ).agg(
        sample_support=("metadata_index", "count"),
        prediction_flip_rate=("prediction_changed", "mean"),
        mean_melanoma_probability_delta=("melanoma_probability_delta", "mean"),
        mean_absolute_melanoma_probability_delta=("melanoma_probability_delta", lambda values: float(np.abs(values).mean())),
        mean_original_class_probability_delta=("original_predicted_class_probability_delta", "mean"),
        mean_ground_truth_probability_delta=("ground_truth_diagnosis_probability_delta", "mean"),
    ).reset_index()
    summary.to_csv(run_dir / "concept_intervention_results.csv", index=False)
    return case_results, summary


def inverse_align_cams(cams, transform_name):
    tensor = torch.from_numpy(cams).unsqueeze(1)
    transform = TRANSFORMATIONS[transform_name]
    if transform["kind"] == "horizontal_flip":
        aligned = vision_functional.hflip(tensor)
    else:
        aligned = vision_functional.rotate(
            tensor,
            angle=-transform["degrees"],
            interpolation=InterpolationMode.BILINEAR,
            expand=False,
            fill=[0.0],
        )
    return aligned[:, 0].numpy()


def top_fraction_iou(first, second, fraction=CAM_TOP_FRACTION):
    first_flat = first.ravel()
    second_flat = second.ravel()
    count = max(1, int(np.ceil(len(first_flat) * fraction)))
    first_indices = np.argpartition(first_flat, -count)[-count:]
    second_indices = np.argpartition(second_flat, -count)[-count:]
    intersection = len(np.intersect1d(first_indices, second_indices, assume_unique=False))
    union = 2 * count - intersection
    return float(intersection / union) if union else 1.0


def spearman_correlation(first, second):
    first_rank = pd.Series(first.ravel()).rank(method="average").to_numpy()
    second_rank = pd.Series(second.ravel()).rank(method="average").to_numpy()
    if np.std(first_rank) == 0 or np.std(second_rank) == 0:
        return 0.0
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def run_stability(source, models, outputs, run_dir):
    rows = []
    original_predictions = outputs["diagnosis_probabilities"].argmax(axis=1)
    original_correct = original_predictions == outputs["diagnosis_labels"]
    original_cams = outputs["cam_maps"]
    for transform_name in TRANSFORMATIONS:
        dataset = ValidationDataset(source["valid_frame"], transform_name)
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=cbm.DEVICE.type == "cuda",
        )
        transformed_probs = []
        transformed_cams = []
        observed_indices = []
        offset = 0
        for images, _concept_labels, _diagnosis_labels, batch_indices in loader:
            if not np.array_equal(
                batch_indices.numpy(),
                source["valid_indices"][offset:offset + len(batch_indices)],
            ):
                raise AssertionError("Transformed inference contains non-validation cases")
            targets = torch.from_numpy(
                original_predictions[offset:offset + len(batch_indices)]
            )
            _features, probs, cams = compute_cam_batch(
                models["concept_model"], models["diagnosis_head"], images, targets
            )
            transformed_probs.append(probs)
            transformed_cams.append(cams)
            observed_indices.extend(batch_indices.numpy().astype(np.int64).tolist())
            offset += len(batch_indices)

        transformed_probs = np.concatenate(transformed_probs)
        transformed_cams = inverse_align_cams(
            np.concatenate(transformed_cams), transform_name
        )
        if not np.array_equal(np.asarray(observed_indices), source["valid_indices"]):
            raise AssertionError("Stability outputs do not match validation split order")
        transformed_predictions = transformed_probs.argmax(axis=1)
        for index in range(len(original_predictions)):
            rows.append({
                "metadata_index": int(outputs["metadata_indices"][index]),
                "transformation": transform_name,
                "true_diagnosis": source["diagnosis_class_names"][int(outputs["diagnosis_labels"][index])],
                "original_prediction": source["diagnosis_class_names"][int(original_predictions[index])],
                "transformed_prediction": source["diagnosis_class_names"][int(transformed_predictions[index])],
                "original_prediction_correct": bool(original_correct[index]),
                "prediction_stable": bool(transformed_predictions[index] == original_predictions[index]),
                "transformed_prediction_correct": bool(transformed_predictions[index] == outputs["diagnosis_labels"][index]),
                "original_target_class_probability": float(outputs["diagnosis_probabilities"][index, original_predictions[index]]),
                "transformed_target_class_probability": float(transformed_probs[index, original_predictions[index]]),
                "target_class_probability_delta": float(transformed_probs[index, original_predictions[index]] - outputs["diagnosis_probabilities"][index, original_predictions[index]]),
                "cam_spearman_rank_correlation": spearman_correlation(
                    original_cams[index][::2, ::2], transformed_cams[index][::2, ::2]
                ),
                "cam_top_20_percent_iou": top_fraction_iou(
                    original_cams[index][::2, ::2], transformed_cams[index][::2, ::2]
                ),
            })

    stability = pd.DataFrame(rows)
    stability.to_csv(run_dir / "explanation_stability.csv", index=False)
    summary = stability.groupby(
        ["transformation", "original_prediction_correct"], sort=False
    ).agg(
        sample_support=("metadata_index", "count"),
        diagnosis_prediction_stability=("prediction_stable", "mean"),
        transformed_accuracy=("transformed_prediction_correct", "mean"),
        mean_cam_spearman=("cam_spearman_rank_correlation", "mean"),
        mean_cam_top_20_percent_iou=("cam_top_20_percent_iou", "mean"),
        mean_target_probability_delta=("target_class_probability_delta", "mean"),
    ).reset_index()
    summary.to_csv(run_dir / "explanation_stability_summary.csv", index=False)
    return stability, summary


def build_error_analysis(source, outputs, prediction_table):
    concept_predictions = np.column_stack([
        prediction_table[f"{concept}_predicted_id"].to_numpy(dtype=np.int64)
        for concept in cbm.CONCEPTS
    ])
    concept_correct = concept_predictions == outputs["concept_labels"]
    diagnosis_predictions = outputs["diagnosis_probabilities"].argmax(axis=1)
    diagnosis_correct = diagnosis_predictions == outputs["diagnosis_labels"]
    melanoma_id = source["diagnosis_class_names"].index("Melanoma")
    melanoma_cases = outputs["diagnosis_labels"] == melanoma_id
    melanoma_false_negative = melanoma_cases & (diagnosis_predictions != melanoma_id)
    melanoma_true_positive = melanoma_cases & (diagnosis_predictions == melanoma_id)

    rows = []
    for concept_position, concept in enumerate(cbm.CONCEPTS):
        feature = source["feature_slices"][concept]
        probabilities = outputs["features"][:, feature["start"]:feature["end"]]
        confidence = probabilities.max(axis=1)
        true_probability = probabilities[
            np.arange(len(probabilities)), outputs["concept_labels"][:, concept_position]
        ]
        entropy = normalized_entropy(probabilities)

        for group_name, group_mask in (
            ("diagnosis_correct", diagnosis_correct),
            ("diagnosis_incorrect", ~diagnosis_correct),
        ):
            if group_mask.any():
                rows.append({
                    "analysis": "concept behavior by diagnosis correctness",
                    "group": group_name,
                    "concept": concept,
                    "sample_support": int(group_mask.sum()),
                    "concept_error_rate": float((~concept_correct[group_mask, concept_position]).mean()),
                    "mean_predicted_class_confidence": float(confidence[group_mask].mean()),
                    "mean_true_class_probability": float(true_probability[group_mask].mean()),
                    "mean_normalized_entropy": float(entropy[group_mask].mean()),
                    "diagnosis_accuracy": float(diagnosis_correct[group_mask].mean()),
                    "exploratory_risk_difference": np.nan,
                })

        for group_name, group_mask in (
            ("concept_prediction_correct", concept_correct[:, concept_position]),
            ("concept_prediction_incorrect", ~concept_correct[:, concept_position]),
        ):
            if group_mask.any():
                rows.append({
                    "analysis": "diagnosis behavior by concept correctness",
                    "group": group_name,
                    "concept": concept,
                    "sample_support": int(group_mask.sum()),
                    "concept_error_rate": float((~concept_correct[group_mask, concept_position]).mean()),
                    "mean_predicted_class_confidence": float(confidence[group_mask].mean()),
                    "mean_true_class_probability": float(true_probability[group_mask].mean()),
                    "mean_normalized_entropy": float(entropy[group_mask].mean()),
                    "diagnosis_accuracy": float(diagnosis_correct[group_mask].mean()),
                    "exploratory_risk_difference": np.nan,
                })

        melanoma_group_rates = {}
        for group_name, group_mask in (
            ("melanoma_false_negative", melanoma_false_negative),
            ("melanoma_true_positive", melanoma_true_positive),
        ):
            if group_mask.any():
                error_rate = float((~concept_correct[group_mask, concept_position]).mean())
                melanoma_group_rates[group_name] = error_rate
                rows.append({
                    "analysis": "concept errors among melanoma cases",
                    "group": group_name,
                    "concept": concept,
                    "sample_support": int(group_mask.sum()),
                    "concept_error_rate": error_rate,
                    "mean_predicted_class_confidence": float(confidence[group_mask].mean()),
                    "mean_true_class_probability": float(true_probability[group_mask].mean()),
                    "mean_normalized_entropy": float(entropy[group_mask].mean()),
                    "diagnosis_accuracy": float(diagnosis_correct[group_mask].mean()),
                    "exploratory_risk_difference": np.nan,
                })
        if set(melanoma_group_rates) == {"melanoma_false_negative", "melanoma_true_positive"}:
            rows.append({
                "analysis": "exploratory concept-error association with melanoma FN",
                "group": "FN error-rate minus TP error-rate",
                "concept": concept,
                "sample_support": int(melanoma_false_negative.sum() + melanoma_true_positive.sum()),
                "concept_error_rate": np.nan,
                "mean_predicted_class_confidence": np.nan,
                "mean_true_class_probability": np.nan,
                "mean_normalized_entropy": np.nan,
                "diagnosis_accuracy": np.nan,
                "exploratory_risk_difference": melanoma_group_rates["melanoma_false_negative"] - melanoma_group_rates["melanoma_true_positive"],
            })

    return pd.DataFrame(rows), {
        "diagnosis_correct_count": int(diagnosis_correct.sum()),
        "diagnosis_incorrect_count": int((~diagnosis_correct).sum()),
        "melanoma_validation_support": int(melanoma_cases.sum()),
        "melanoma_false_negative_count": int(melanoma_false_negative.sum()),
        "melanoma_true_positive_count": int(melanoma_true_positive.sum()),
    }


def save_visual_samples(source, outputs, run_dir):
    visual_dir = run_dir / "validation_visualizations"
    visual_dir.mkdir(exist_ok=True)
    predictions = outputs["diagnosis_probabilities"].argmax(axis=1)
    correct = predictions == outputs["diagnosis_labels"]
    selected = []
    for is_correct, group_name in ((True, "correct"), (False, "incorrect")):
        indices = np.flatnonzero(correct == is_correct)[:3]
        selected.extend((int(index), group_name) for index in indices)

    diagnosis_names = source["diagnosis_class_names"]
    for index, group_name in selected:
        row = source["valid_frame"].iloc[index]
        with Image.open(row["resolved_image_path"]) as source_image:
            image = source_image.convert("RGB").resize(
                (224, 224), resample=Image.Resampling.BILINEAR
            )
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(image)
        axes[0].set_title("Validation image")
        axes[1].imshow(image)
        axes[1].imshow(outputs["cam_maps"][index], cmap="magma", alpha=0.42, vmin=0, vmax=1)
        axes[1].set_title("CBM diagnosis Grad-CAM sensitivity")
        for axis in axes:
            axis.axis("off")
        true_name = diagnosis_names[int(outputs["diagnosis_labels"][index])]
        predicted_name = diagnosis_names[int(predictions[index])]
        fig.suptitle(
            f"Validation case {int(outputs['metadata_indices'][index])}: "
            f"true={true_name}; predicted={predicted_name}; {group_name}"
        )
        fig.tight_layout()
        figure_path = visual_dir / (
            f"case_{int(outputs['metadata_indices'][index])}_{group_name}_gradcam.png"
        )
        fig.savefig(figure_path, dpi=140, bbox_inches="tight")
        plt.close(fig)

    return [path.name for path in sorted(visual_dir.glob("*.png"))]


def markdown_table(frame, columns, numeric_columns=()):
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [header, separator]
    for _, record in frame[columns].iterrows():
        cells = []
        for column in columns:
            value = record[column]
            if pd.isna(value):
                cells.append("NA")
            elif column in numeric_columns:
                cells.append(f"{float(value):.3f}")
            else:
                cells.append(str(value).replace("|", "\\|"))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_summary(run_dir, concept_metrics, intervention_summary, stability_summary, diagnosis_metrics, metrics_comparison, error_counts, visual_names):
    concept_rows = concept_metrics[concept_metrics["concept"] != "unweighted_mean_across_7_concepts"]
    concept_table = markdown_table(
        concept_rows,
        ["concept", "accuracy", "macro_f1", "weighted_f1", "multiclass_brier_score_sum_over_classes"],
        ["accuracy", "macro_f1", "weighted_f1", "multiclass_brier_score_sum_over_classes"],
    )
    aggregate = concept_metrics[
        concept_metrics["concept"] == "unweighted_mean_across_7_concepts"
    ].iloc[0]
    if not intervention_summary.empty:
        intervention_grouped = intervention_summary.groupby(
            ["concept", "intervention"], sort=False
        ).agg(
            validation_cases=("sample_support", "sum"),
            mean_prediction_flip_rate=("prediction_flip_rate", "mean"),
            mean_melanoma_probability_delta=("mean_melanoma_probability_delta", "mean"),
        ).reset_index()
        intervention_table = markdown_table(
            intervention_grouped,
            ["concept", "intervention", "validation_cases", "mean_prediction_flip_rate", "mean_melanoma_probability_delta"],
            ["validation_cases", "mean_prediction_flip_rate", "mean_melanoma_probability_delta"],
        )
    else:
        intervention_table = "No intervention results were generated."
    if not stability_summary.empty:
        stability_table = markdown_table(
            stability_summary,
            ["transformation", "original_prediction_correct", "sample_support", "diagnosis_prediction_stability", "transformed_accuracy", "mean_cam_spearman", "mean_cam_top_20_percent_iou", "mean_target_probability_delta"],
            ["sample_support", "diagnosis_prediction_stability", "transformed_accuracy", "mean_cam_spearman", "mean_cam_top_20_percent_iou", "mean_target_probability_delta"],
        )
    else:
        stability_table = "No stability results were generated."
    summary = f"""# Concept Explanation Reliability Audit

## Scope

This timestamped audit uses the original 203-case validation split only. The
original 413 training cases are referenced only to calculate concept-label
priors for the specified intervention. No test split indices, metadata rows,
images, labels, predictions, or metrics were opened or used.

Historical exposure of the nominal test split is **unknown**. These results
must not be described as coming from an untouched test set.

## Concept agreement

Agreement is image-level concept classification against verified labels. The
multiclass Brier score is the per-case sum of squared probability errors across
classes, averaged over validation cases (lower is better). Per-class support,
precision, recall, F1, class distributions, and confusion matrices are saved
alongside these summaries.

{concept_table}

Unweighted mean across seven concept tasks: accuracy
{aggregate['accuracy']:.3f}, macro-F1 {aggregate['macro_f1']:.3f}, and
multiclass Brier {aggregate['multiclass_brier_score_sum_over_classes']:.3f}.
This is a macro-average across tasks, not a pooled patient-level score.
These metrics do not measure image-region localization.

## Concept interventions

The CBM diagnosis head received only its original 19 predicted concept
probabilities. One concept block at a time was replaced by either a uniform
distribution or the empirical class prior computed from the 413 training
concept annotations. The following table reports mean per-class-group
prediction flips and melanoma-probability changes; detailed per-case changes
and group-by-true-diagnosis results are in `concept_intervention_case_results.csv`
and `concept_intervention_results.csv`.

{intervention_table}

These interventions measure dependence under specified perturbations. Uniform
and marginal-prior vectors may be out of distribution and do not demonstrate
medical causality or clinical importance.

## Stability and error-conditioned findings

Predictions and CBM Grad-CAM maps were compared under predefined horizontal
flip and +/-5-degree image rotations. Rotated maps were inverse-rotated before
comparison. CAM rank correlation is Spearman correlation over downsampled map
pixels; saliency overlap is IoU of each map's exact top 20% pixels. Prediction
stability is reported separately. Correct/incorrect groups refer to the
untransformed validation prediction.

{stability_table}

Diagnosis counts: {error_counts['diagnosis_correct_count']} correct and
{error_counts['diagnosis_incorrect_count']} incorrect. Among
{error_counts['melanoma_validation_support']} melanoma validation cases,
{error_counts['melanoma_false_negative_count']} were false negatives and
{error_counts['melanoma_true_positive_count']} were true positives. Concept
error rates, confidence, uncertainty, and FN-versus-TP error-rate differences
are in `error_conditioned_analysis.csv`; these are exploratory associations.

Overall validation diagnosis accuracy is {diagnosis_metrics['accuracy']:.3f},
macro-F1 is {diagnosis_metrics['macro_f1']:.3f}, and melanoma recall is
{diagnosis_metrics['melanoma_recall']:.3f}. The per-class report and confusion
matrix are saved in `diagnosis_validation_metrics.json` and
`diagnosis_confusion_matrix.csv`.

The previously saved validation metrics artifact
`{metrics_comparison['saved_metrics_file']}` matches the fresh inference on all
compared values: **{metrics_comparison.get('all_compared_values_match', False)}**.
See `saved_validation_metrics_comparison.json` for per-metric details. The
hash-recorded frozen checkpoints and fresh validation predictions are used for
this audit; any disagreement with historical metrics requires provenance
review.

## Visualization

Saved validation-only examples (correctness is explicit in each filename and
title): {', '.join(visual_names) if visual_names else 'none'}.
The overlays are Grad-CAM sensitivity maps, not segmentation masks, clinical
annotations, or evidence that a concept is present in the highlighted region.

## Interpretation

This is a research-prototype reliability audit, not a clinically validated
diagnostic system. Concept labels are image-level. No causal, safety, clinical
utility, or superiority claim is supported. Review `limitations.md` and
`run_metadata.json` before interpreting any metric.
"""
    (run_dir / "audit_summary.md").write_text(summary, encoding="utf-8")


def main():
    set_seed(SEED)
    run_dir = make_run_output_dir()
    (run_dir / "implementation_plan.md").write_text(
        IMPLEMENTATION_PLAN, encoding="utf-8"
    )
    (run_dir / "limitations.md").write_text(LIMITATIONS, encoding="utf-8")
    (run_dir / "concept_confusion_matrices").mkdir()

    source = validate_source()
    frozen_models = load_frozen_models(source)
    initial_concept_state = {
        key: tensor.detach().cpu().clone()
        for key, tensor in frozen_models["concept_model"].state_dict().items()
    }
    initial_head_state = {
        key: tensor.detach().cpu().clone()
        for key, tensor in frozen_models["diagnosis_head"].state_dict().items()
    }

    config = {
        "audit": "Concept Explanation Reliability Audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "device": str(cbm.DEVICE),
        "validation_only": True,
        "train_split_cases_for_prior_only": len(source["train_frame"]),
        "validation_cases": len(source["valid_frame"]),
        "validation_metadata_indices_sha256": hashlib.sha256(
            source["valid_indices"].astype(np.int64).tobytes()
        ).hexdigest(),
        "test_data_not_accessed": True,
        "historical_test_exposure": "unknown",
        "concept_order": cbm.CONCEPTS,
        "concept_class_names": source["concept_class_names"],
        "concept_num_classes": source["concept_num_classes"],
        "concept_feature_slices": source["feature_slices"],
        "diagnosis_class_order": source["diagnosis_class_names"],
        "diagnosis_input_dimension": 19,
        "transformations": TRANSFORMATIONS,
        "cam_method": "Grad-CAM of frozen CBM diagnosis logit through concept predictor ResNet-18 layer4[-1]",
        "cam_layer": CAM_LAYER_NAME,
        "cam_target": "original untransformed CBM predicted diagnosis class, held fixed across each transformed comparison",
        "cam_stability": {
            "spearman_resolution": "112x112 map pixels",
            "top_saliency_fraction": CAM_TOP_FRACTION,
            "iou_definition": "intersection-over-union of each map's exact top 20 percent pixels",
            "inverse_alignment": "horizontal flip reversed; rotations inverse-rotated with bilinear interpolation before comparison",
        },
        "interventions": {
            "uniform": "replace one concept probability block with 1/K per class",
            "training_label_prior": "replace one concept block with empirical class frequencies from training concept IDs only",
        },
        "checkpoints": {
            "concept_predictor": {
                "path": str(frozen_models["checkpoint_paths"]["concept_predictor"].relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(frozen_models["checkpoint_paths"]["concept_predictor"]),
            },
            "cbm_diagnosis_head": {
                "path": str(frozen_models["checkpoint_paths"]["cbm_diagnosis_head"].relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(frozen_models["checkpoint_paths"]["cbm_diagnosis_head"]),
            },
        },
        "strict_state_dict_load": True,
        "model_weights_updated": False,
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "torchvision": torchvision.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "excluded_cases": [],
        "excluded_case_count": 0,
        "official_split_source": "run_oracle_concept_benchmark.read_train_validation_metadata; reads original train and validation split indices only",
    }

    outputs = collect_validation_outputs(source, frozen_models)
    concept_metrics, prediction_table = build_concept_metrics(source, outputs, run_dir)
    concept_metrics.to_csv(run_dir / "concept_metrics.csv", index=False)
    diagnosis_metrics = save_diagnosis_metrics(source, outputs, run_dir)
    metrics_comparison = compare_saved_validation_metrics(diagnosis_metrics, run_dir)
    intervention_cases, intervention_summary = run_interventions(
        {**source, "diagnosis_head": frozen_models["diagnosis_head"]},
        outputs,
        run_dir,
    )
    stability, stability_summary = run_stability(
        source, frozen_models, outputs, run_dir
    )
    error_table, error_counts = build_error_analysis(source, outputs, prediction_table)
    error_table.to_csv(run_dir / "error_conditioned_analysis.csv", index=False)
    visual_names = save_visual_samples(source, outputs, run_dir)

    if not state_dict_equal(
        initial_concept_state,
        {key: value.detach().cpu() for key, value in frozen_models["concept_model"].state_dict().items()},
    ):
        raise AssertionError("Concept predictor parameters changed during audit")
    if not state_dict_equal(
        initial_head_state,
        {key: value.detach().cpu() for key, value in frozen_models["diagnosis_head"].state_dict().items()},
    ):
        raise AssertionError("Diagnosis head parameters changed during audit")

    config["integrity_checks"] = {
        "validation_case_count_exact": len(outputs["metadata_indices"]) == 203,
        "validation_indices_match_official_split": bool(np.array_equal(outputs["metadata_indices"], source["valid_indices"])),
        "concept_probabilities_finite": bool(np.isfinite(outputs["features"]).all()),
        "diagnosis_probabilities_finite": bool(np.isfinite(outputs["diagnosis_probabilities"]).all()),
        "concept_block_probability_sums_valid": all(
            np.allclose(
                outputs["features"][:, bounds["start"]:bounds["end"]].sum(axis=1),
                1.0,
                atol=1e-5,
            )
            for bounds in source["feature_slices"].values()
        ),
        "interventions_did_not_change_parameters": True,
        "gradcam_did_not_change_parameters": True,
        "test_data_not_accessed": True,
    }
    if not all(config["integrity_checks"].values()):
        raise AssertionError("One or more CBM audit integrity checks failed")

    config["error_conditioned_counts"] = error_counts
    config["intervention_case_rows"] = len(intervention_cases)
    config["stability_case_rows"] = len(stability)
    config["visualization_files"] = visual_names
    config["run_output_relative_path"] = str(run_dir.relative_to(PROJECT_ROOT))
    (run_dir / "run_metadata.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )
    write_summary(
        run_dir,
        concept_metrics,
        intervention_summary,
        stability_summary,
        diagnosis_metrics,
        metrics_comparison,
        error_counts,
        visual_names,
    )
    print(f"Validation-only audit complete: {run_dir}")
    print(f"Diagnosis errors: {error_counts['diagnosis_incorrect_count']}/203")
    print(
        "Melanoma false negatives: "
        f"{error_counts['melanoma_false_negative_count']}/"
        f"{error_counts['melanoma_validation_support']}"
    )


if __name__ == "__main__":
    main()