"""Train and compare a versioned, image-only EfficientNet-B0 auditor candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT.parent / "Datasets" / "Derm7pt"
METADATA_PATH = PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "independent_auditor"
V1_RUN = PROJECT_ROOT / "outputs" / "research_system_v1" / "run_20261024T200115_309824Z"
V2_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "research_system_v1"
    / "run_20261025T102137_137403Z_oof_ensemble_v2"
)
CLASS_NAMES = ["BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
DIAGNOSIS_GROUPS = {
    "basal cell carcinoma": "BCC",
    "blue nevus": "Nevus",
    "clark nevus": "Nevus",
    "combined nevus": "Nevus",
    "congenital nevus": "Nevus",
    "dermal nevus": "Nevus",
    "recurrent nevus": "Nevus",
    "reed or spitz nevus": "Nevus",
    "melanoma": "Melanoma",
    "melanoma (in situ)": "Melanoma",
    "melanoma (less than 0.76 mm)": "Melanoma",
    "melanoma (0.76 to 1.5 mm)": "Melanoma",
    "melanoma (more than 1.5 mm)": "Melanoma",
    "melanoma metastasis": "Melanoma",
    "dermatofibroma": "Miscellaneous",
    "lentigo": "Miscellaneous",
    "melanosis": "Miscellaneous",
    "miscellaneous": "Miscellaneous",
    "vascular lesion": "Miscellaneous",
    "seborrheic keratosis": "SK",
}
SPLIT_SIZES = {"train": 413, "valid": 203}
IMAGE_SIZE = 224
BATCH_SIZE = 16
MAX_EPOCHS = 20
PATIENCE = 6
SEED = 43
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
CLASSIFIER_FLAGS = {
    "model_disagreement",
    "low_cbm_confidence",
    "low_auditor_confidence",
    "low_concept_confidence",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_split_indices(dataset_root: Path) -> dict[str, list[int]]:
    indices = {}
    for split_name in ("train", "valid"):
        split_path = dataset_root / "meta" / f"{split_name}_indexes.csv"
        if not split_path.is_file():
            raise FileNotFoundError(f"Required {split_name} split file not found: {split_path}")
        values = pd.read_csv(split_path).iloc[:, 0]
        parsed = pd.to_numeric(values, errors="raise").astype(int).tolist()
        if len(parsed) != SPLIT_SIZES[split_name] or len(set(parsed)) != len(parsed):
            raise ValueError(f"{split_name} split has an unexpected size or duplicate indices.")
        if any(index < 0 for index in parsed):
            raise ValueError(f"{split_name} split contains a negative metadata index.")
        indices[split_name] = parsed
    if set(indices["train"]) & set(indices["valid"]):
        raise ValueError("Training and validation split indices overlap.")
    return indices


def load_train_validation(
    dataset_root: Path = DATASET_ROOT, metadata_path: Path = METADATA_PATH
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read only verified metadata rows selected by train/validation indices."""
    indices = read_split_indices(dataset_root)
    selected = set(indices["train"]) | set(indices["valid"])
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Verified metadata not found: {metadata_path}")
    metadata = pd.read_csv(
        metadata_path,
        skiprows=lambda row_number: row_number > 0 and row_number - 1 not in selected,
    )
    if len(metadata) != len(selected):
        raise ValueError(
            f"Expected {len(selected)} selected metadata rows, found {len(metadata)}."
        )
    metadata.index = sorted(selected)
    required = {
        "diagnosis",
        "diagnosis_5class",
        "diagnosis_id",
        "case_num",
        "derm",
        "image_path",
    }
    missing_columns = required - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"Verified metadata is missing columns: {sorted(missing_columns)}")

    if metadata[["diagnosis", "diagnosis_5class", "diagnosis_id"]].isna().any().any():
        raise ValueError("Missing diagnosis labels in selected train/validation metadata.")
    raw_labels = metadata["diagnosis"].astype(str).str.strip().str.lower()
    if raw_labels.eq("").any() or metadata["diagnosis_5class"].astype(str).str.strip().eq("").any():
        raise ValueError("Missing diagnosis labels in selected train/validation metadata.")
    mapped_labels = raw_labels.map(DIAGNOSIS_GROUPS)
    if mapped_labels.isna().any():
        unknown = sorted(raw_labels.loc[mapped_labels.isna()].unique())
        raise ValueError(f"Unsupported ground-truth diagnoses in selected rows: {unknown}")
    verified_labels = metadata["diagnosis_5class"].astype(str)
    if not np.array_equal(mapped_labels.to_numpy(), verified_labels.to_numpy()):
        raise ValueError("Raw diagnosis labels do not match verified five-class labels.")
    expected_ids = verified_labels.map(CLASS_TO_ID)
    observed_ids = pd.to_numeric(metadata["diagnosis_id"], errors="raise").astype(int)
    if expected_ids.isna().any() or not np.array_equal(
        expected_ids.to_numpy(dtype=np.int64), observed_ids.to_numpy(dtype=np.int64)
    ):
        raise ValueError("Diagnosis labels and class IDs do not match the fixed class order.")

    resolved_paths = []
    for metadata_index, row in metadata.iterrows():
        derm_relative = str(row["derm"]).strip().replace("\\", "/")
        if not derm_relative:
            raise ValueError(f"Missing dermoscopic image reference for metadata row {metadata_index}.")
        derm_path = (dataset_root / "images" / derm_relative).resolve()
        saved_path = Path(str(row["image_path"])).resolve()
        if not derm_path.is_file():
            raise FileNotFoundError(
                f"Dermoscopic image not found for metadata row {metadata_index}: {derm_path}"
            )
        if not saved_path.is_file() or saved_path != derm_path:
            raise ValueError(
                f"Verified image_path does not resolve to the derm column for row {metadata_index}."
            )
        try:
            with Image.open(derm_path) as image:
                image.convert("RGB").load()
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Unreadable dermoscopic image for metadata row {metadata_index}: {derm_path}"
            ) from error
        resolved_paths.append(str(derm_path))
    metadata["resolved_image_path"] = resolved_paths

    split_frames = {}
    for split_name, split_indices in indices.items():
        frame = metadata.loc[split_indices].copy()
        frame["metadata_index"] = split_indices
        frame["diagnosis_id"] = observed_ids.loc[split_indices].to_numpy(dtype=np.int64)
        frame.reset_index(drop=True, inplace=True)
        split_frames[split_name] = frame

    train_cases = set(split_frames["train"]["case_num"].astype(str))
    valid_cases = set(split_frames["valid"]["case_num"].astype(str))
    if train_cases & valid_cases:
        raise ValueError("A Derm7pt case group appears in both train and validation.")
    split_hashes = {
        name: [
            hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in frame["resolved_image_path"]
        ]
        for name, frame in split_frames.items()
    }
    train_hashes = set(split_hashes["train"])
    valid_hashes = set(split_hashes["valid"])
    if train_hashes & valid_hashes:
        raise ValueError("Identical dermoscopic image bytes occur across train and validation.")

    patient_id_rows = int(metadata["case_id"].notna().sum()) if "case_id" in metadata else 0
    audit = {
        "train_rows": len(split_frames["train"]),
        "validation_rows": len(split_frames["valid"]),
        "metadata_rows_loaded": len(metadata),
        "diagnosis_mapping": {str(index): name for index, name in enumerate(CLASS_NAMES)},
        "train_class_counts": class_counts(split_frames["train"]),
        "validation_class_counts": class_counts(split_frames["valid"]),
        "train_duplicate_image_hash_groups": sum(
            count > 1 for count in Counter(split_hashes["train"]).values()
        ),
        "validation_duplicate_image_hash_groups": sum(
            count > 1 for count in Counter(split_hashes["valid"]).values()
        ),
        "train_validation_case_num_overlap": 0,
        "train_validation_identical_image_hashes": 0,
        "patient_identifier_column": "case_id" if "case_id" in metadata else None,
        "patient_identifier_nonempty_rows": patient_id_rows,
        "patient_level_independence_established": patient_id_rows == len(metadata),
        "excluded_cases": [],
        "historical_test_data_accessed": False,
    }
    return split_frames["train"], split_frames["valid"], audit


def class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["diagnosis_5class"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    return {name: int(counts[name]) for name in CLASS_NAMES}


class DermoscopicDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["resolved_image_path"]) as source:
            image = self.transform(source.convert("RGB"))
        return (
            image,
            int(row["diagnosis_id"]),
            int(row["metadata_index"]),
        )


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))
    return model


def summarize_classification(
    labels: np.ndarray, predictions: np.ndarray, case_ids: list[int]
) -> dict:
    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(CLASS_NAMES))))
    melanoma_id = CLASS_TO_ID["Melanoma"]
    false_negative_indices = [
        int(case_ids[index])
        for index, (truth, prediction) in enumerate(zip(labels, predictions))
        if truth == melanoma_id and prediction != melanoma_id
    ]
    return {
        "sample_count": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=list(range(len(CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        ),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "confusion_matrix": matrix.tolist(),
        "melanoma_false_negative_count": len(false_negative_indices),
        "melanoma_false_negative_metadata_indices": false_negative_indices,
    }


def case_index(record: dict) -> int:
    if "metadata_index" in record:
        return int(record["metadata_index"])
    match = re.fullmatch(r"metadata_row_(\d+)", str(record.get("case_id", "")))
    if match is None:
        raise ValueError(f"Validation record has no parseable metadata index: {record.get('case_id')}")
    return int(match.group(1))


def error_detection_metrics(
    labels: np.ndarray,
    cbm_predictions: np.ndarray,
    auditor_predictions: np.ndarray,
    flagged: np.ndarray,
) -> dict:
    cbm_correct = cbm_predictions == labels
    auditor_correct = auditor_predictions == labels
    cbm_errors = ~cbm_correct
    error_count = int(cbm_errors.sum())
    flagged_count = int(flagged.sum())
    detected_errors = int((flagged & cbm_errors).sum())
    correctly_flagged = int((flagged & cbm_correct).sum())
    return {
        "cbm_error_count": error_count,
        "disagreement_flagged_cbm_errors": int(
            ((cbm_predictions != auditor_predictions) & cbm_errors).sum()
        ),
        "flagged_cbm_errors": detected_errors,
        "error_detection_recall": (
            detected_errors / error_count if error_count else None
        ),
        "flag_precision": detected_errors / flagged_count if flagged_count else None,
        "false_alarm_rate_among_correct_cbm_cases": (
            correctly_flagged / int(cbm_correct.sum()) if cbm_correct.any() else None
        ),
        "missed_error_rate": (
            (error_count - detected_errors) / error_count if error_count else None
        ),
        "both_models_agree_and_both_wrong_count": int(
            ((cbm_predictions == auditor_predictions) & cbm_errors & ~auditor_correct).sum()
        ),
        "disagreement_count": int((cbm_predictions != auditor_predictions).sum()),
        "disagreement_rate": float((cbm_predictions != auditor_predictions).mean()),
        "review_flag_count": flagged_count,
    }


def load_records(path: Path) -> dict[int, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required validation records not found: {path}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    records = {case_index(row): row for row in rows}
    if len(records) != len(rows):
        raise ValueError(f"Duplicate validation cases found in {path}.")
    return records


def compare_validation_models(
    run_dir: Path, candidate_predictions: pd.DataFrame, auditor_hash: str
) -> tuple[dict, pd.DataFrame]:
    v1_records = load_records(V1_RUN / "validation_audit_records.json")
    v2_records = load_records(V2_RUN / "validation_audit_records.json")
    candidate = candidate_predictions.set_index("metadata_index")
    case_sets = (set(v1_records), set(v2_records), set(candidate.index))
    if not (case_sets[0] == case_sets[1] == case_sets[2]):
        raise ValueError("v1, v2, and auditor validation case IDs are not identical.")
    case_ids = sorted(case_sets[0])
    labels = np.asarray(
        [CLASS_TO_ID[v2_records[case_id]["true_diagnosis"]] for case_id in case_ids],
        dtype=np.int64,
    )
    rows = []
    predictions_by_model: dict[str, np.ndarray] = {}
    for model_name, records in (("v1_cbm", v1_records), ("v2_cbm", v2_records)):
        for case_id in case_ids:
            if records[case_id]["true_diagnosis"] != v2_records[case_id]["true_diagnosis"]:
                raise ValueError("Validation ground-truth labels differ between saved runs.")
        predictions = np.asarray(
            [
                CLASS_TO_ID[records[case_id]["cbm"]["predicted_class"]]
                for case_id in case_ids
            ],
            dtype=np.int64,
        )
        predictions_by_model[model_name] = predictions
    predictions_by_model["resnet18_baseline"] = np.asarray(
        [
            CLASS_TO_ID[v2_records[case_id]["baseline_comparator"]["predicted_class"]]
            for case_id in case_ids
        ],
        dtype=np.int64,
    )
    predictions_by_model["existing_efficientnet_b0"] = np.asarray(
        [
            CLASS_TO_ID[v2_records[case_id]["independent_auditor"]["predicted_class"]]
            for case_id in case_ids
        ],
        dtype=np.int64,
    )
    predictions_by_model["phase16_efficientnet_b0"] = np.asarray(
        [int(candidate.loc[case_id, "predicted_id"]) for case_id in case_ids],
        dtype=np.int64,
    )
    metrics = {
        name: summarize_classification(labels, predictions, case_ids)
        for name, predictions in predictions_by_model.items()
    }
    old_auditor = predictions_by_model["existing_efficientnet_b0"]
    new_auditor = predictions_by_model["phase16_efficientnet_b0"]
    review_flags = np.asarray(
        [
            any(flag.get("code") in CLASSIFIER_FLAGS for flag in v2_records[case_id].get("flags", []))
            for case_id in case_ids
        ],
        dtype=bool,
    )
    detection = {
        "cbm_v2_vs_existing_auditor_disagreement": error_detection_metrics(
            labels,
            predictions_by_model["v2_cbm"],
            old_auditor,
            predictions_by_model["v2_cbm"] != old_auditor,
        ),
        "cbm_v2_vs_phase16_auditor_disagreement": error_detection_metrics(
            labels,
            predictions_by_model["v2_cbm"],
            new_auditor,
            predictions_by_model["v2_cbm"] != new_auditor,
        ),
        "existing_combined_review_rule": error_detection_metrics(
            labels,
            predictions_by_model["v2_cbm"],
            old_auditor,
            review_flags,
        ),
        "existing_combined_review_rule_definition": sorted(CLASSIFIER_FLAGS),
    }
    for index, case_id in enumerate(case_ids):
        v2 = v2_records[case_id]
        rows.append(
            {
                "metadata_index": case_id,
                "true_diagnosis": CLASS_NAMES[labels[index]],
                "cbm_v1_prediction": CLASS_NAMES[predictions_by_model["v1_cbm"][index]],
                "cbm_v2_prediction": CLASS_NAMES[predictions_by_model["v2_cbm"][index]],
                "resnet18_prediction": CLASS_NAMES[predictions_by_model["resnet18_baseline"][index]],
                "existing_auditor_prediction": CLASS_NAMES[old_auditor[index]],
                "phase16_auditor_prediction": CLASS_NAMES[new_auditor[index]],
                "cbm_v2_correct": bool(predictions_by_model["v2_cbm"][index] == labels[index]),
                "existing_auditor_correct": bool(old_auditor[index] == labels[index]),
                "phase16_auditor_correct": bool(new_auditor[index] == labels[index]),
                "existing_auditor_disagrees": bool(
                    predictions_by_model["v2_cbm"][index] != old_auditor[index]
                ),
                "phase16_auditor_disagrees": bool(
                    predictions_by_model["v2_cbm"][index] != new_auditor[index]
                ),
                "existing_combined_review_flag": bool(review_flags[index]),
                "phase16_auditor_checkpoint_sha256": auditor_hash,
                "existing_review_flag_codes": json.dumps(
                    [flag.get("code") for flag in v2.get("flags", [])]
                ),
            }
        )
    v2_config = json.loads((V2_RUN / "experiment_config.json").read_text(encoding="utf-8"))
    v1_config = json.loads((V1_RUN / "experiment_config.json").read_text(encoding="utf-8"))
    report = {
        "status": "validation-only exploratory comparison; selection-conditioned",
        "validation_case_count": len(case_ids),
        "validation_metadata_indices": case_ids,
        "class_order": CLASS_NAMES,
        "identical_case_ids_and_labels_verified": True,
        "models": metrics,
        "auditor_error_detection": detection,
        "checkpoint_artifacts": {
            "existing_auditor": v2_config["checkpoints"]["independent_auditor"],
            "phase16_auditor": {
                "path": str(
                    (run_dir.resolve() / "best_efficientnet_b0_validation.pth").relative_to(
                        PROJECT_ROOT
                    )
                ),
                "sha256": auditor_hash,
            },
            "resnet18_baseline": v2_config["checkpoints"]["image_only_baseline"],
            "cbm_v1": {
                "run": V1_RUN.name,
                "diagnosis_head_sha256": sha256_file(V1_RUN / "aligned_diagnosis_head.pth"),
                "auditor_reference": v1_config["checkpoints"]["independent_auditor"],
            },
            "cbm_v2": {
                "run": V2_RUN.name,
                "diagnosis_head_sha256": sha256_file(V2_RUN / "aligned_diagnosis_head.pth"),
                "auditor_reference": v2_config["checkpoints"]["independent_auditor"],
            },
        },
        "limitations": [
            "All metrics use the same 203 validation cases but were used for model/checkpoint selection.",
            "These results do not provide an unbiased estimate of generalization.",
            "The auditor disagreement flag does not establish which model is correct.",
            "No confidence threshold was tuned for the Phase 16 auditor.",
            "No historical test data was accessed by this Phase 16 comparison.",
        ],
    }
    return {"classification": report, "error_detection": detection}, pd.DataFrame(rows)


def train_candidate(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    run_dir: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, dict, float]:
    seed_everything(SEED)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    train_loader = DataLoader(
        DermoscopicDataset(train_frame, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(SEED),
    )
    valid_loader = DataLoader(
        DermoscopicDataset(valid_frame, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    counts = train_frame["diagnosis_id"].value_counts().reindex(
        range(len(CLASS_NAMES)), fill_value=0
    )
    if (counts == 0).any():
        raise ValueError("Every diagnosis class must be present in training.")
    class_weights = len(train_frame) / (len(CLASS_NAMES) * counts.to_numpy(dtype=np.float64))
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    model = build_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    checkpoint_path = run_dir / "best_efficientnet_b0_validation.pth"
    history = []
    best_f1 = -1.0
    best_epoch = 0
    no_improvement = 0
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_labels, train_predictions = [], []
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(labels)
            train_labels.extend(labels.detach().cpu().tolist())
            train_predictions.extend(logits.detach().argmax(1).cpu().tolist())
        train_loss /= len(train_frame)

        model.eval()
        valid_loss = 0.0
        valid_labels, valid_predictions, valid_indices = [], [], []
        with torch.inference_mode():
            for images, labels, indices in valid_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                valid_loss += float(criterion(logits, labels)) * len(labels)
                valid_labels.extend(labels.cpu().tolist())
                valid_predictions.extend(logits.argmax(1).cpu().tolist())
                valid_indices.extend(indices.tolist())
        valid_loss /= len(valid_frame)
        valid_macro_f1 = float(
            f1_score(
                valid_labels,
                valid_predictions,
                labels=list(range(len(CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        )
        train_macro_f1 = float(
            f1_score(
                train_labels,
                train_predictions,
                labels=list(range(len(CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        )
        scheduler.step(valid_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_macro_f1": train_macro_f1,
                "valid_loss": valid_loss,
                "valid_accuracy": float(accuracy_score(valid_labels, valid_predictions)),
                "valid_macro_f1": valid_macro_f1,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS}: "
            f"train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} "
            f"valid_macro_f1={valid_macro_f1:.4f}"
        )
        if valid_macro_f1 > best_f1:
            best_f1 = valid_macro_f1
            best_epoch = epoch
            no_improvement = 0
            torch.save(
                {
                    "architecture": "efficientnet_b0",
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "epoch": epoch,
                    "seed": SEED,
                    "image_size": IMAGE_SIZE,
                    "class_weights": class_weights.tolist(),
                    "best_valid_macro_f1": best_f1,
                },
                checkpoint_path,
            )
        else:
            no_improvement += 1
        if no_improvement >= PATIENCE:
            break
    elapsed = time.perf_counter() - started

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    predictions = []
    with torch.inference_mode():
        for images, labels, indices in valid_loader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            for label, index, scores in zip(labels.tolist(), indices.tolist(), probabilities):
                predictions.append(
                    {
                        "metadata_index": int(index),
                        "case_id": f"metadata_row_{index}",
                        "true_id": int(label),
                        "true_diagnosis": CLASS_NAMES[int(label)],
                        "predicted_id": int(scores.argmax()),
                        "predicted_class": CLASS_NAMES[int(scores.argmax())],
                        **{
                            f"probability_{name}": float(scores[class_id])
                            for class_id, name in enumerate(CLASS_NAMES)
                        },
                    }
                )
    predictions_frame = pd.DataFrame(predictions).sort_values("metadata_index")
    labels = predictions_frame["true_id"].to_numpy(dtype=np.int64)
    preds = predictions_frame["predicted_id"].to_numpy(dtype=np.int64)
    metrics = summarize_classification(
        labels, preds, predictions_frame["metadata_index"].astype(int).tolist()
    )
    predictions_frame.to_csv(run_dir / "validation_predictions.csv", index=False)
    return predictions_frame, {
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "validation_metrics": metrics,
        "elapsed_seconds": elapsed,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }, elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", help="Unique versioned output directory name.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("Run ID may contain only letters, digits, dots, underscores, and hyphens.")
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    device_name = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(device_name)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("Estimated training time: approximately 2 minutes based on the prior GPU run.")
    train_frame, valid_frame, dataset_audit = load_train_validation()
    train_frame[["metadata_index", "case_num", "diagnosis_5class"]].assign(
        split="train"
    ).to_csv(run_dir / "train_case_manifest.csv", index=False)
    valid_frame[["metadata_index", "case_num", "diagnosis_5class"]].assign(
        split="valid"
    ).to_csv(run_dir / "validation_case_manifest.csv", index=False)
    seed_everything(SEED)
    start = datetime.now(timezone.utc)
    candidate_predictions, candidate_summary, elapsed = train_candidate(
        train_frame, valid_frame, run_dir, device
    )
    comparison, comparison_cases = compare_validation_models(
        run_dir, candidate_predictions, candidate_summary["checkpoint_sha256"]
    )
    comparison["classification"]["phase16_auditor"] = candidate_summary["validation_metrics"]
    (run_dir / "comparative_evaluation.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    comparison_cases.to_csv(run_dir / "comparative_validation_cases.csv", index=False)
    training_config = {
        "architecture": "EfficientNet-B0",
        "input": "RGB dermoscopic image only; resolved from metadata derm column",
        "target": "ground-truth diagnosis_5class and verified diagnosis_id",
        "class_order": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "training_augmentation": ["random horizontal flip p=0.5", "random rotation +/-10 degrees"],
        "validation_augmentation": [],
        "pretrained_weights": "torchvision EfficientNet_B0_Weights.DEFAULT",
        "loss": "weighted CrossEntropyLoss; inverse-frequency N/(K*n_class) weights from training cases only",
        "optimizer": {"name": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "min", "monitor": "validation loss", "factor": 0.5, "patience": 2, "minimum_learning_rate": 1e-6},
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping": {"monitor": "validation macro-F1", "patience": PATIENCE, "checkpoint_selection": "maximum validation macro-F1"},
        "seed": SEED,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dataset": dataset_audit,
        "training_counts": class_counts(train_frame),
        "validation_counts": class_counts(valid_frame),
        "class_weights": {
            name: float(
                len(train_frame)
                / (
                    len(CLASS_NAMES)
                    * int(
                        train_frame["diagnosis_id"]
                        .value_counts()
                        .reindex(range(len(CLASS_NAMES)), fill_value=0)
                        .iloc[class_id]
                    )
                )
            )
            for class_id, name in enumerate(CLASS_NAMES)
        },
        "candidate": candidate_summary,
        "comparison_metrics_are_selection_conditioned": True,
        "historical_test_data_accessed": False,
        "started_at_utc": start.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "actual_elapsed_seconds": elapsed,
        "estimated_training_minutes_before_run": 2.0,
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(training_config, indent=2), encoding="utf-8"
    )
    print(f"Run directory: {run_dir}")
    print(f"Checkpoint SHA-256: {candidate_summary['checkpoint_sha256']}")
    print(f"Validation macro-F1: {candidate_summary['validation_metrics']['macro_f1']:.4f}")
    print(f"Elapsed seconds: {elapsed:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
