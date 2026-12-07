r"""Train a new diagnosis head on OOF features and evaluate each fold model.

Run from the project root:
    python scripts\run_fold_aligned_diagnosis_experiment.py

This experiment uses only the original training and validation splits. It does
not load or evaluate test images or labels and writes only to
outputs\fold_aligned_diagnosis\.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset
import torchvision

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "fold_aligned_diagnosis"
FOLD_MODEL_DIR = PROJECT_ROOT / "outputs" / "crossfitted_validation" / "fold_models"
OOF_PATH = PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "oof_concept_probabilities.npz"
FOLD_ASSIGNMENTS_PATH = (
    PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "oof_fold_assignments.csv"
)
DIAGNOSIS_MAPPING_PATH = (
    PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "diagnosis_class_mapping.json"
)

HISTORICAL_RESULTS = {
    "historical_original_head_selected_concept_checkpoint": {
        "accuracy": 0.581281,
        "macro_f1": 0.426913,
        "melanoma_recall": 0.459016,
    },
    "historical_original_head_five_fold_averaged_concept_probabilities": {
        "accuracy": 0.571429,
        "macro_f1": 0.389286,
        "melanoma_recall": 0.508197,
    },
}


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")


def load_train_validation_frames():
    """Load train/validation metadata rows only; test labels are never parsed."""
    require_file(cbm.METADATA_PATH, "Verified metadata")
    train_indices = cbm.read_split_indices(
        cbm.SPLIT_FILES["train"], cbm.EXPECTED_SPLIT_SIZES["train"]
    )
    valid_indices = cbm.read_split_indices(
        cbm.SPLIT_FILES["valid"], cbm.EXPECTED_SPLIT_SIZES["valid"]
    )
    train_index_set = set(int(index) for index in train_indices)
    valid_index_set = set(int(index) for index in valid_indices)
    if train_index_set & valid_index_set:
        raise ValueError("Training and validation metadata indices overlap")
    if len(train_indices) != 413 or len(valid_indices) != 203:
        raise ValueError("Expected the original 413 training and 203 validation cases")

    included_indices = train_index_set | valid_index_set
    metadata = pd.read_csv(
        cbm.METADATA_PATH,
        skiprows=lambda row_number: (
            row_number > 0 and row_number - 1 not in included_indices
        ),
    )
    if len(metadata) != len(included_indices):
        raise ValueError(
            f"Expected {len(included_indices)} train/validation metadata rows, "
            f"found {len(metadata)}"
        )
    metadata["metadata_index"] = sorted(included_indices)
    metadata = metadata.set_index("metadata_index", drop=False)

    required_columns = ["image_path", "derm", "diagnosis_5class", "diagnosis_id"]
    for concept in cbm.CONCEPTS:
        required_columns.extend([f"{concept}_grouped", f"{concept}_id"])
    missing = sorted(set(required_columns) - set(metadata.columns))
    if missing:
        raise ValueError(f"Verified metadata is missing columns: {missing}")

    concept_class_names, concept_num_classes = cbm.derive_concept_mappings(metadata)
    derived_diagnosis_mapping = cbm.derive_diagnosis_mapping(metadata)
    if len(concept_class_names) != 7:
        raise ValueError("Verified metadata must define exactly seven concepts")
    feature_dim = sum(concept_num_classes.values())
    if feature_dim != 19:
        raise ValueError(f"Verified concept mappings define {feature_dim} features, not 19")

    require_file(DIAGNOSIS_MAPPING_PATH, "Diagnosis class mapping")
    saved_mapping = json.loads(DIAGNOSIS_MAPPING_PATH.read_text(encoding="utf-8"))
    normalized_mapping = {
        int(class_id): str(class_name)
        for class_id, class_name in saved_mapping.items()
    }
    if normalized_mapping != derived_diagnosis_mapping:
        raise ValueError(
            "Diagnosis mapping does not agree with verified train/validation metadata"
        )
    diagnosis_mapping = normalized_mapping
    require_file(cbm.CONCEPT_MAPPING_PATH, "Concept class mapping")
    saved_concept_mapping = json.loads(
        cbm.CONCEPT_MAPPING_PATH.read_text(encoding="utf-8")
    )
    expected_concept_mapping = {
        concept: {
            str(class_id): class_name
            for class_id, class_name in enumerate(class_names)
        }
        for concept, class_names in concept_class_names.items()
    }
    if saved_concept_mapping != expected_concept_mapping:
        raise ValueError(
            "Concept mappings do not agree with verified train/validation metadata"
        )

    for concept in cbm.CONCEPTS:
        column = f"{concept}_id"
        metadata[column] = pd.to_numeric(metadata[column], errors="raise").astype(int)
        if not metadata[column].between(0, concept_num_classes[concept] - 1).all():
            raise ValueError(f"Invalid concept IDs in verified metadata column {column}")
        train_classes = set(metadata.loc[train_indices, column].unique())
        valid_classes = set(metadata.loc[valid_indices, column].unique())
        unseen_classes = valid_classes - train_classes
        if unseen_classes:
            raise ValueError(
                f"Validation has unseen {concept} classes: {sorted(unseen_classes)}"
            )
    metadata["diagnosis_id"] = pd.to_numeric(
        metadata["diagnosis_id"], errors="raise"
    ).astype(int)

    train_frame = metadata.loc[train_indices].copy().reset_index(drop=True)
    valid_frame = metadata.loc[valid_indices].copy().reset_index(drop=True)
    valid_frame["resolved_image_path"] = [
        str(cbm.resolve_image_path(row)) for _, row in valid_frame.iterrows()
    ]
    if not all(Path(path).is_file() for path in valid_frame["resolved_image_path"]):
        raise FileNotFoundError("A validation image could not be resolved")
    return (
        train_frame,
        valid_frame,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        train_indices.astype(np.int64),
        valid_indices.astype(np.int64),
        feature_dim,
    )


def check_probability_features(name, features, expected_rows, feature_dim, num_classes):
    if features.shape != (expected_rows, feature_dim):
        raise ValueError(
            f"{name} has shape {features.shape}; expected {(expected_rows, feature_dim)}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"{name} contains NaN or infinity")
    if (features < -1e-6).any() or (features > 1.0 + 1e-6).any():
        raise ValueError(f"{name} contains probabilities outside [0, 1]")
    offset = 0
    for concept in cbm.CONCEPTS:
        width = num_classes[concept]
        block = features[:, offset:offset + width]
        if not np.allclose(block.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(
                f"{name} probability block does not sum to one for {concept}"
            )
        offset += width


def load_and_validate_oof(train_indices, concept_num_classes):
    require_file(OOF_PATH, "OOF concept probability artifact")
    require_file(FOLD_ASSIGNMENTS_PATH, "OOF fold assignments")
    fold_frame = pd.read_csv(FOLD_ASSIGNMENTS_PATH)
    required_columns = {"metadata_index", "fold", "oof_assignment_count"}
    missing_columns = required_columns - set(fold_frame.columns)
    if missing_columns:
        raise ValueError(
            f"OOF fold assignment CSV is missing columns: {sorted(missing_columns)}"
        )
    if fold_frame["metadata_index"].duplicated().any():
        raise ValueError("OOF fold assignment CSV contains duplicate training cases")
    assignment_indices = pd.to_numeric(
        fold_frame["metadata_index"], errors="raise"
    ).to_numpy(dtype=np.int64)
    if set(assignment_indices) != set(train_indices):
        raise ValueError("OOF assignment metadata indices do not match training split")
    assignment_counts = pd.to_numeric(
        fold_frame["oof_assignment_count"], errors="raise"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(assignment_counts).all() or not np.all(assignment_counts == 1):
        raise ValueError("Every training case must have exactly one OOF assignment")

    fold_values = pd.to_numeric(fold_frame["fold"], errors="raise").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(fold_values).all() or not np.equal(
        fold_values, np.floor(fold_values)
    ).all():
        raise ValueError("Fold IDs must be finite integers")
    assignment_frame = fold_frame.assign(
        metadata_index=assignment_indices,
        fold=fold_values.astype(np.int64),
    )
    fold_assignments = (
        assignment_frame.set_index("metadata_index")["fold"]
        .loc[train_indices]
        .to_numpy(dtype=np.int64)
    )
    if set(fold_assignments) != set(range(1, cbm.N_FOLDS + 1)):
        raise ValueError("OOF assignments must contain fold IDs 1 through 5")

    with np.load(OOF_PATH, allow_pickle=False) as archive:
        required_keys = {"features", "metadata_indices", "fold_assignments", "concepts"}
        missing = required_keys - set(archive.files)
        if missing:
            raise ValueError(f"OOF archive is missing keys: {sorted(missing)}")
        features = archive["features"].astype(np.float32, copy=True)
        metadata_indices = archive["metadata_indices"].astype(np.int64, copy=True)
        archive_folds = archive["fold_assignments"].astype(np.int64, copy=True)
        concepts = archive["concepts"].tolist()

    if features.shape != (413, 19):
        raise ValueError(f"OOF feature matrix must be 413 x 19, found {features.shape}")
    if not np.array_equal(metadata_indices, train_indices):
        raise ValueError(
            "OOF metadata indices/order do not align with the original training split"
        )
    if not np.array_equal(archive_folds, fold_assignments):
        raise ValueError(
            "OOF archive fold assignments disagree with oof_fold_assignments.csv"
        )
    if concepts != cbm.CONCEPTS:
        raise ValueError("OOF concept ordering does not match the project concept order")

    counts = np.bincount(fold_assignments, minlength=cbm.N_FOLDS + 1)[1:]
    if counts.sum() != 413 or np.any(counts == 0):
        raise AssertionError("Five folds must partition all 413 training cases")
    check_probability_features("OOF features", features, 413, 19, concept_num_classes)
    return features, fold_assignments


def load_fold_checkpoints(train_indices, fold_assignments, class_names, num_classes):
    checkpoints = []
    training_indices = set(int(index) for index in train_indices)
    for fold_number in range(1, cbm.N_FOLDS + 1):
        checkpoint_path = FOLD_MODEL_DIR / f"fold_{fold_number}_concept_model.pth"
        require_file(checkpoint_path, f"Fold {fold_number} concept checkpoint")
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Fold {fold_number} checkpoint is not a dictionary")
        if not {"model_state_dict", "fold_metadata"}.issubset(checkpoint):
            raise ValueError(
                f"Fold {fold_number} checkpoint must contain model_state_dict "
                "and fold_metadata"
            )
        metadata = checkpoint["fold_metadata"]
        required_metadata = {
            "fold",
            "seed",
            "epochs",
            "train_count",
            "heldout_count",
            "train_metadata_indices",
            "heldout_metadata_indices",
            "concept_order",
            "class_names",
            "num_classes",
        }
        missing = required_metadata - set(metadata)
        if missing:
            raise ValueError(
                f"Fold {fold_number} metadata is missing fields: {sorted(missing)}"
            )
        if int(metadata["fold"]) != fold_number:
            raise ValueError(f"Fold number mismatch in checkpoint {checkpoint_path}")
        if int(metadata["seed"]) != cbm.SEED + fold_number:
            raise ValueError(f"Unexpected seed in fold {fold_number} checkpoint")
        if int(metadata["epochs"]) != cbm.OOF_CONCEPT_EPOCHS:
            raise ValueError(f"Unexpected epoch count in fold {fold_number} checkpoint")
        if metadata["concept_order"] != cbm.CONCEPTS:
            raise ValueError(f"Concept ordering mismatch in fold {fold_number}")
        if metadata["class_names"] != class_names:
            raise ValueError(f"Concept class names mismatch in fold {fold_number}")
        if metadata["num_classes"] != num_classes:
            raise ValueError(f"Concept output dimensions mismatch in fold {fold_number}")

        expected_heldout = {
            int(train_indices[position])
            for position in np.flatnonzero(fold_assignments == fold_number)
        }
        expected_train = training_indices - expected_heldout
        saved_heldout = set(int(index) for index in metadata["heldout_metadata_indices"])
        saved_train = set(int(index) for index in metadata["train_metadata_indices"])
        if saved_heldout != expected_heldout:
            raise ValueError(
                f"Fold {fold_number} heldout indices disagree with persisted assignments"
            )
        if saved_train != expected_train or saved_train & saved_heldout:
            raise ValueError(
                f"Fold {fold_number} training indices disagree with persisted assignments"
            )
        if int(metadata["train_count"]) != len(expected_train):
            raise ValueError(f"Incorrect training count in fold {fold_number} metadata")
        if int(metadata["heldout_count"]) != len(expected_heldout):
            raise ValueError(f"Incorrect heldout count in fold {fold_number} metadata")

        model = cbm.SevenConceptResNet18(num_classes, pretrained=False)
        try:
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        except RuntimeError as exc:
            raise ValueError(
                f"Fold {fold_number} model state is incompatible with SevenConceptResNet18"
            ) from exc
        checkpoints.append((checkpoint_path, checkpoint))
        del model
    return checkpoints


def generate_validation_features(
    valid_frame,
    valid_indices,
    checkpoints,
    num_classes,
    feature_dim,
):
    dataset = cbm.Derm7ptConceptDataset(valid_frame, cbm.eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=cbm.BATCH_SIZE,
        shuffle=False,
        num_workers=cbm.NUM_WORKERS,
        pin_memory=cbm.DEVICE.type == "cuda",
    )
    outputs = []
    for fold_number, (_, checkpoint) in enumerate(checkpoints, start=1):
        print(f"Generating validation features with fold model {fold_number}/5...")
        model = cbm.SevenConceptResNet18(num_classes, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model = model.to(cbm.DEVICE)
        features = cbm.concept_probabilities(
            model, loader, num_classes, feature_dim
        )
        check_probability_features(
            f"Fold {fold_number} validation features",
            features,
            len(valid_frame),
            feature_dim,
            num_classes,
        )
        feature_path = OUTPUT_DIR / f"validation_features_fold_{fold_number}.npz"
        np.savez_compressed(
            feature_path,
            features=features,
            metadata_indices=valid_indices,
            concepts=np.asarray(cbm.CONCEPTS),
        )
        outputs.append(features)
        del model
        if cbm.DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    return outputs


def evaluate_fold(head, features, labels, class_names):
    metrics = cbm.evaluate_head(head, features, labels, class_names)
    melanoma_name = metrics["melanoma_class"]
    per_class = metrics["per_class"]
    report = classification_report(
        labels,
        metrics["predictions"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    result = {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class": per_class,
        "melanoma_precision": float(per_class[melanoma_name]["precision"]),
        "melanoma_recall": metrics["melanoma_recall"],
        "confusion_matrix": metrics["confusion_matrix"],
        "classification_report": report,
        "predicted_class_distribution": {
            class_name: int(np.count_nonzero(metrics["predictions"] == class_id))
            for class_id, class_name in enumerate(class_names)
        },
        "predictions": metrics["predictions"],
    }
    return result


def write_fold_evaluation(
    fold_number,
    result,
    features,
    valid_frame,
    labels,
    head,
    class_names,
):
    fold_dir = OUTPUT_DIR / f"fold_{fold_number}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    predictions = result["predictions"]
    head.eval()
    with torch.no_grad():
        logits = head(torch.from_numpy(features).to(cbm.DEVICE))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    if not np.array_equal(predictions, probabilities.argmax(axis=1)):
        raise AssertionError("Saved class predictions disagree with probabilities")

    per_case = pd.DataFrame({
        "metadata_index": valid_frame["metadata_index"].to_numpy(dtype=np.int64),
        "true_class_id": labels,
        "true_class": [class_names[int(class_id)] for class_id in labels],
        "predicted_class_id": predictions,
        "predicted_class": [class_names[int(class_id)] for class_id in predictions],
    })
    for class_id, class_name in enumerate(class_names):
        per_case[f"probability_{class_name}"] = probabilities[:, class_id]
    per_case.to_csv(fold_dir / "validation_predictions.csv", index=False)

    report_without_predictions = {
        key: value for key, value in result.items() if key != "predictions"
    }
    (fold_dir / "classification_report.json").write_text(
        json.dumps(report_without_predictions, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        result["confusion_matrix"],
        index=class_names,
        columns=class_names,
    ).to_csv(fold_dir / "confusion_matrix.csv")


def main():
    print(f"Device: {cbm.DEVICE}")
    (
        train_frame,
        valid_frame,
        class_names,
        num_classes,
        diagnosis_mapping,
        train_indices,
        valid_indices,
        feature_dim,
    ) = load_train_validation_frames()
    if len(valid_frame) != 203:
        raise ValueError(f"Validation split must contain 203 cases, found {len(valid_frame)}")
    if set(train_indices) & set(valid_indices):
        raise ValueError("Training and validation metadata indices overlap")
    diagnosis_class_names = [
        diagnosis_mapping[class_id] for class_id in range(len(diagnosis_mapping))
    ]
    if len(diagnosis_class_names) != 5:
        raise ValueError("Diagnosis class mapping must define five classes")

    oof_features, fold_assignments = load_and_validate_oof(
        train_indices, num_classes
    )
    checkpoints = load_fold_checkpoints(
        train_indices, fold_assignments, class_names, num_classes
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    validation_features = generate_validation_features(
        valid_frame,
        valid_indices,
        checkpoints,
        num_classes,
        feature_dim,
    )
    train_labels = train_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    validation_labels = valid_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    if set(np.unique(train_labels)) != set(range(len(diagnosis_class_names))):
        raise ValueError("Training diagnosis labels do not cover all mapped classes")
    if not set(np.unique(validation_labels)).issubset(
        set(range(len(diagnosis_class_names)))
    ):
        raise ValueError("Validation diagnosis labels are outside the verified class order")

    train_counts, class_weights = cbm.class_weights_from_training(
        train_labels, len(diagnosis_class_names)
    )
    cbm.set_seed(cbm.SEED)
    diagnosis_head = cbm.DiagnosisHead(
        feature_dim, len(diagnosis_class_names)
    ).to(cbm.DEVICE)
    optimizer = torch.optim.AdamW(
        diagnosis_head.parameters(),
        lr=cbm.DIAGNOSIS_LR,
        weight_decay=cbm.WEIGHT_DECAY,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(oof_features),
            torch.from_numpy(train_labels),
        ),
        batch_size=cbm.DIAGNOSIS_BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(cbm.SEED),
        num_workers=0,
    )

    historical_rows = [
        {
            "experiment": name,
            "result_type": "historical_reference",
            "fold": "",
            "accuracy": values["accuracy"],
            "macro_f1": values["macro_f1"],
            "melanoma_precision": "",
            "melanoma_recall": values["melanoma_recall"],
        }
        for name, values in HISTORICAL_RESULTS.items()
    ]
    config = {
        "experiment": "fold-aligned diagnosis head",
        "seed": cbm.SEED,
        "device": str(cbm.DEVICE),
        "fold_count": cbm.N_FOLDS,
        "training_cases": len(train_frame),
        "validation_cases": len(valid_frame),
        "concept_order": cbm.CONCEPTS,
        "concept_class_names": class_names,
        "concept_num_classes": num_classes,
        "concept_feature_dimension": feature_dim,
        "diagnosis_class_order": diagnosis_class_names,
        "input_artifacts": {
            "verified_metadata": str(cbm.METADATA_PATH.relative_to(PROJECT_ROOT)),
            "training_split": str(cbm.SPLIT_FILES["train"]),
            "validation_split": str(cbm.SPLIT_FILES["valid"]),
            "oof_features": str(OOF_PATH.relative_to(PROJECT_ROOT)),
            "oof_fold_assignments": str(FOLD_ASSIGNMENTS_PATH.relative_to(PROJECT_ROOT)),
            "diagnosis_mapping": str(DIAGNOSIS_MAPPING_PATH.relative_to(PROJECT_ROOT)),
            "fold_checkpoints": [
                str(path.relative_to(PROJECT_ROOT)) for path, _ in checkpoints
            ],
        },
        "diagnosis_head": {
            "architecture": [feature_dim, 128, len(diagnosis_class_names)],
            "hidden_activation": "ReLU",
            "dropout": 0.3,
            "optimizer": "AdamW",
            "learning_rate": cbm.DIAGNOSIS_LR,
            "weight_decay": cbm.WEIGHT_DECAY,
            "batch_size": cbm.DIAGNOSIS_BATCH_SIZE,
            "maximum_epochs": cbm.DIAGNOSIS_MAX_EPOCHS,
            "early_stopping_patience": cbm.DIAGNOSIS_PATIENCE,
            "loss": "weighted cross-entropy",
            "training_features": "existing OOF feature matrix",
            "class_weight_source": "original training diagnosis labels only",
            "training_class_counts": {
                diagnosis_class_names[class_id]: int(train_counts[class_id])
                for class_id in range(len(diagnosis_class_names))
            },
            "training_class_weights": class_weights.detach().cpu().tolist(),
            "initialization": "fresh DiagnosisHead after set_seed(42); no checkpoint initialization",
        },
        "preprocessing": {
            "image_size": cbm.IMAGE_SIZE,
            "evaluation_transform": (
                "Resize((224,224)), ToTensor(), Normalize(mean=[0.485,0.456,0.406], "
                "std=[0.229,0.224,0.225])"
            ),
        },
        "selection": {
            "metric": "arithmetic mean macro-F1 across five fold-specific validation feature matrices",
            "maximize": True,
            "minimum_improvement": "strictly greater than prior best",
            "test_used": False,
        },
        "historical_results": HISTORICAL_RESULTS,
        "test_images_or_labels_used": False,
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    history = []
    best_mean_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = OUTPUT_DIR / "best_fold_aligned_diagnosis_head.pth"
    for epoch in range(1, cbm.DIAGNOSIS_MAX_EPOCHS + 1):
        diagnosis_head.train()
        total_loss = 0.0
        total_examples = 0
        for features, labels in train_loader:
            features = features.to(cbm.DEVICE)
            labels = labels.to(cbm.DEVICE)
            if features.shape[1] != feature_dim:
                raise ValueError("Diagnosis head received unexpected OOF feature dimension")
            if not torch.isfinite(features).all():
                raise ValueError("Diagnosis head received non-finite OOF features")
            optimizer.zero_grad(set_to_none=True)
            logits = diagnosis_head(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

        fold_metrics = [
            evaluate_fold(
                diagnosis_head,
                features,
                validation_labels,
                diagnosis_class_names,
            )
            for features in validation_features
        ]
        fold_macro_f1 = [metrics["macro_f1"] for metrics in fold_metrics]
        mean_macro_f1 = float(np.mean(fold_macro_f1))
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_examples,
            "mean_validation_macro_f1": mean_macro_f1,
            "std_validation_macro_f1": float(np.std(fold_macro_f1, ddof=0)),
        }
        for fold_number, metrics in enumerate(fold_metrics, start=1):
            record[f"fold_{fold_number}_validation_macro_f1"] = metrics["macro_f1"]
        history.append(record)
        pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
        print(
            f"Diagnosis epoch {epoch}/{cbm.DIAGNOSIS_MAX_EPOCHS}: "
            f"train_loss={record['train_loss']:.4f}, "
            f"mean_fold_macro_f1={mean_macro_f1:.4f}"
        )

        if mean_macro_f1 > best_mean_macro_f1:
            best_mean_macro_f1 = mean_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": diagnosis_head.state_dict(),
                "input_dimension": feature_dim,
                "output_dimension": len(diagnosis_class_names),
                "concept_order": cbm.CONCEPTS,
                "concept_num_classes": num_classes,
                "diagnosis_mapping": {
                    str(class_id): diagnosis_mapping[class_id]
                    for class_id in range(len(diagnosis_class_names))
                },
                "seed": cbm.SEED,
                "selection_metric": config["selection"]["metric"],
                "best_mean_validation_macro_f1": best_mean_macro_f1,
            }, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= cbm.DIAGNOSIS_PATIENCE:
            print(f"Early stopping; best diagnosis-head epoch: {best_epoch}")
            break

    if best_epoch == 0:
        raise RuntimeError("No diagnosis-head checkpoint was selected")
    best_checkpoint = torch.load(
        checkpoint_path, map_location=cbm.DEVICE, weights_only=True
    )
    diagnosis_head.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
    diagnosis_head.eval()

    fold_reports = {}
    comparison_rows = list(historical_rows)
    numeric_fold_metrics = {
        "accuracy": [],
        "macro_f1": [],
        "melanoma_precision": [],
        "melanoma_recall": [],
    }
    per_class_metric_names = ("precision", "recall", "f1-score")
    for class_name in diagnosis_class_names:
        for metric_name in per_class_metric_names:
            numeric_fold_metrics[f"{class_name}_{metric_name}"] = []
    for fold_number, features in enumerate(validation_features, start=1):
        result = evaluate_fold(
            diagnosis_head,
            features,
            validation_labels,
            diagnosis_class_names,
        )
        fold_reports[f"fold_{fold_number}"] = {
            key: value for key, value in result.items() if key != "predictions"
        }
        write_fold_evaluation(
            fold_number,
            result,
            features,
            valid_frame,
            validation_labels,
            diagnosis_head,
            diagnosis_class_names,
        )
        for metric in numeric_fold_metrics:
            if metric in result:
                numeric_fold_metrics[metric].append(result[metric])
        for class_name in diagnosis_class_names:
            for metric_name in per_class_metric_names:
                key = f"{class_name}_{metric_name}"
                numeric_fold_metrics[key].append(
                    result["per_class"][class_name][metric_name]
                )
        comparison_row = {
            "experiment": "new_oof_trained_head_fold_specific_validation",
            "result_type": "fold_specific",
            "fold": fold_number,
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "melanoma_precision": result["melanoma_precision"],
            "melanoma_recall": result["melanoma_recall"],
        }
        comparison_row.update({
            f"{class_name}_{metric_name}": result["per_class"][class_name][metric_name]
            for class_name in diagnosis_class_names
            for metric_name in per_class_metric_names
        })
        comparison_rows.append(comparison_row)

    for result_type, statistic in (
        ("mean_across_folds", np.mean),
        ("std_across_folds_population", lambda values: np.std(values, ddof=0)),
    ):
        comparison_rows.append({
            "experiment": "new_oof_trained_head_fold_specific_validation",
            "result_type": result_type,
            "fold": "",
            **{
                metric: float(statistic(values))
                for metric, values in numeric_fold_metrics.items()
            },
        })
    pd.DataFrame(comparison_rows).to_csv(
        OUTPUT_DIR / "validation_comparison.csv", index=False
    )

    report = {
        "objective": (
            "Investigate whether using the same OOF-trained diagnosis head with "
            "each fold model's validation concept probabilities changes validation performance."
        ),
        "interpretation": (
            "This is a controlled validation experiment and does not establish "
            "superiority. The five fold models were trained on overlapping subsets "
            "of the original training cases and are not independent external evaluations."
        ),
        "selected_epoch": best_epoch,
        "best_mean_validation_macro_f1": best_mean_macro_f1,
        "selection_metric_mean_is": "arithmetic mean of five fold-specific macro-F1 scores",
        "historical_results": HISTORICAL_RESULTS,
        "fold_specific_validation_results": fold_reports,
        "across_fold_summary": {
            metric: {
                "mean": float(np.mean(values)),
                "standard_deviation_population": float(np.std(values, ddof=0)),
            }
            for metric, values in numeric_fold_metrics.items()
        },
        "predicted_class_distribution_across_folds": {
            class_name: {
                "mean": float(np.mean([
                    fold_reports[f"fold_{fold_number}"][
                        "predicted_class_distribution"
                    ][class_name]
                    for fold_number in range(1, cbm.N_FOLDS + 1)
                ])),
                "standard_deviation_population": float(np.std([
                    fold_reports[f"fold_{fold_number}"][
                        "predicted_class_distribution"
                    ][class_name]
                    for fold_number in range(1, cbm.N_FOLDS + 1)
                ], ddof=0)),
            }
            for class_name in diagnosis_class_names
        },
        "checks": {
            "oof_shape": [int(oof_features.shape[0]), int(oof_features.shape[1])],
            "oof_indices_match_training_split": True,
            "each_training_case_has_exactly_one_oof_assignment": True,
            "all_five_fold_checkpoints_validated": True,
            "validation_case_count": len(valid_frame),
            "train_validation_index_overlap": False,
            "all_oof_and_validation_concept_probability_blocks_sum_to_one": True,
            "test_images_or_labels_used": False,
            "original_head_checkpoint_used_for_initialization": False,
            "fold_validation_matrices_averaged": False,
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "outputs": [
            "experiment_config.json",
            "training_history.csv",
            "best_fold_aligned_diagnosis_head.pth",
            "validation_features_fold_1.npz through validation_features_fold_5.npz",
            "validation_comparison.csv",
            "fold_1/ through fold_5/ classification_report.json, confusion_matrix.csv, validation_predictions.csv",
        ],
    }
    (OUTPUT_DIR / "experiment_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nMean validation results across the five fold models:")
    for metric, values in numeric_fold_metrics.items():
        print(
            f"  {metric}: mean={np.mean(values):.6f}, "
            f"std={np.std(values, ddof=0):.6f}"
        )
    print("Test images and labels were not used.")
    print(f"Experiment outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
