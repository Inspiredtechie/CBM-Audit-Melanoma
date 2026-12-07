r"""Compare the original validation features with a five-fold concept ensemble.

Run from the project root:
    python scripts\run_crossfitted_validation_experiment.py

The experiment reads only training and validation rows/images. It writes all
new artifacts under outputs\crossfitted_validation\ and never replaces the
existing OOF probabilities or model checkpoints.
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
import torchvision
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

# Ensure sibling-script imports work when launched from the project root.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm  # Reuse verified project model/data helpers.


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "crossfitted_validation"
FOLD_MODEL_DIR = OUTPUT_DIR / "fold_models"
OOF_PATH = PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "oof_concept_probabilities.npz"
FOLD_ASSIGNMENTS_PATH = (
    PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "oof_fold_assignments.csv"
)
DIAGNOSIS_HEAD_PATH = (
    PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "best_cbm_diagnosis_head.pth"
)
DIAGNOSIS_MAPPING_PATH = (
    PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "diagnosis_class_mapping.json"
)
REPRODUCIBILITY_TOLERANCE = 1e-4


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")


def load_train_validation_data():
    """Load verified train/validation rows without reading test metadata rows."""
    for path, description in (
        (cbm.METADATA_PATH, "Verified metadata"),
        (cbm.CONCEPT_CHECKPOINT_PATH, "Selected concept checkpoint"),
        (cbm.CONCEPT_MAPPING_PATH, "Concept mapping artifact"),
        (DIAGNOSIS_HEAD_PATH, "Diagnosis head checkpoint"),
        (DIAGNOSIS_MAPPING_PATH, "Diagnosis mapping artifact"),
        (OOF_PATH, "Original OOF probability artifact"),
        (FOLD_ASSIGNMENTS_PATH, "Original OOF fold assignments"),
    ):
        require_file(path, description)

    split_indices = {
        name: cbm.read_split_indices(path, cbm.EXPECTED_SPLIT_SIZES[name])
        for name, path in cbm.SPLIT_FILES.items()
    }
    for first_name, first_indices in split_indices.items():
        for second_name, second_indices in split_indices.items():
            if first_name < second_name and set(first_indices) & set(second_indices):
                raise ValueError(f"Original {first_name}/{second_name} splits overlap")

    all_indices = np.concatenate(list(split_indices.values()))
    if len(all_indices) != 1011 or set(all_indices) != set(range(1011)):
        raise ValueError("Original 413/203/395 splits do not partition indices 0..1010")

    selected_indices = set(split_indices["train"]) | set(split_indices["valid"])
    # pandas' callable skiprows is applied before parsing row contents. Test rows
    # are excluded rather than loaded and then discarded.
    metadata = pd.read_csv(
        cbm.METADATA_PATH,
        skiprows=lambda row_number: (
            row_number > 0 and row_number - 1 not in selected_indices
        ),
    )
    expected_rows = len(selected_indices)
    if len(metadata) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} train/validation metadata rows, found {len(metadata)}"
        )

    required_columns = ["image_path", "derm", "diagnosis_5class", "diagnosis_id"]
    for concept in cbm.CONCEPTS:
        required_columns.extend([f"{concept}_grouped", f"{concept}_id"])
    missing_columns = sorted(set(required_columns) - set(metadata.columns))
    if missing_columns:
        raise ValueError(f"Verified metadata is missing columns: {missing_columns}")

    # Rows are read in source order, so their original metadata row IDs are
    # recoverable from the selected set sorted by CSV position.
    metadata["metadata_index"] = sorted(selected_indices)
    metadata = metadata.set_index("metadata_index", drop=False)

    concept_class_names, concept_num_classes = cbm.derive_concept_mappings(metadata)
    diagnosis_mapping = cbm.derive_diagnosis_mapping(metadata)

    expected_concept_mapping = {
        concept: {
            str(class_id): label
            for class_id, label in enumerate(concept_class_names[concept])
        }
        for concept in cbm.CONCEPTS
    }
    saved_concept_mapping = json.loads(
        cbm.CONCEPT_MAPPING_PATH.read_text(encoding="utf-8")
    )
    if saved_concept_mapping != expected_concept_mapping:
        raise ValueError(
            "Train/validation metadata concept mappings do not match "
            "concept_class_mapping.json"
        )

    saved_diagnosis_mapping = json.loads(
        DIAGNOSIS_MAPPING_PATH.read_text(encoding="utf-8")
    )
    normalized_diagnosis_mapping = {
        int(class_id): str(class_name)
        for class_id, class_name in saved_diagnosis_mapping.items()
    }
    if normalized_diagnosis_mapping != diagnosis_mapping:
        raise ValueError(
            "Train/validation metadata diagnosis mapping does not match "
            "diagnosis_class_mapping.json"
        )

    for concept in cbm.CONCEPTS:
        column = f"{concept}_id"
        metadata[column] = pd.to_numeric(metadata[column], errors="raise").astype(int)
        if not metadata[column].between(0, concept_num_classes[concept] - 1).all():
            raise ValueError(f"Invalid concept IDs in {column}")
        train_ids = set(metadata.loc[split_indices["train"], column].unique())
        validation_ids = set(metadata.loc[split_indices["valid"], column].unique())
        if validation_ids - train_ids:
            raise ValueError(
                f"Validation has unseen {concept} classes: "
                f"{sorted(validation_ids - train_ids)}"
            )

    metadata["diagnosis_id"] = pd.to_numeric(
        metadata["diagnosis_id"], errors="raise"
    ).astype(int)

    splits = {}
    for name in ("train", "valid"):
        frame = metadata.loc[split_indices[name]].copy().reset_index(drop=True)
        frame["resolved_image_path"] = [
            str(cbm.resolve_image_path(row)) for _, row in frame.iterrows()
        ]
        splits[name] = frame

    concept_checkpoint = torch.load(
        cbm.CONCEPT_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    required_concept_keys = {
        "model_state_dict", "epoch", "concepts", "class_names", "num_classes"
    }
    missing_concept_keys = required_concept_keys - set(concept_checkpoint)
    if missing_concept_keys:
        raise ValueError(
            "Selected concept checkpoint is missing fields: "
            f"{sorted(missing_concept_keys)}"
        )
    if concept_checkpoint["concepts"] != cbm.CONCEPTS:
        raise ValueError("Selected concept checkpoint concept order does not match")
    if concept_checkpoint["class_names"] != concept_class_names:
        raise ValueError("Selected concept checkpoint class names do not match metadata")
    if concept_checkpoint["num_classes"] != concept_num_classes:
        raise ValueError("Selected concept checkpoint output sizes do not match metadata")

    diagnosis_checkpoint = torch.load(
        DIAGNOSIS_HEAD_PATH,
        map_location="cpu",
        weights_only=True,
    )
    required_diagnosis_keys = {
        "epoch",
        "model_state_dict",
        "input_dimension",
        "output_dimension",
        "concept_order",
        "concept_num_classes",
        "diagnosis_mapping",
    }
    missing_diagnosis_keys = required_diagnosis_keys - set(diagnosis_checkpoint)
    if missing_diagnosis_keys:
        raise ValueError(
            "Diagnosis checkpoint is missing fields: "
            f"{sorted(missing_diagnosis_keys)}"
        )
    if diagnosis_checkpoint["concept_order"] != cbm.CONCEPTS:
        raise ValueError("Diagnosis checkpoint concept ordering does not match")
    if diagnosis_checkpoint["concept_num_classes"] != concept_num_classes:
        raise ValueError("Diagnosis checkpoint concept mappings do not match")
    if int(diagnosis_checkpoint["input_dimension"]) != 19:
        raise ValueError("Diagnosis checkpoint input dimension must be 19")
    diagnosis_class_names = [
        diagnosis_mapping[class_id] for class_id in range(len(diagnosis_mapping))
    ]
    if int(diagnosis_checkpoint["output_dimension"]) != len(diagnosis_class_names):
        raise ValueError("Diagnosis checkpoint output dimension does not match mapping")
    checkpoint_mapping = {
        int(class_id): str(class_name)
        for class_id, class_name in diagnosis_checkpoint["diagnosis_mapping"].items()
    }
    if checkpoint_mapping != diagnosis_mapping:
        raise ValueError("Diagnosis checkpoint class order does not match verified mapping")
    if len(splits["train"]) != 413 or len(splits["valid"]) != 203:
        raise ValueError("Expected the original 413/203 training/validation split")

    return (
        splits,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        diagnosis_checkpoint,
        concept_checkpoint,
        split_indices,
    )


def load_and_validate_original_oof(train_frame, num_classes):
    expected_indices = train_frame["metadata_index"].to_numpy(dtype=np.int64)
    assignment_frame = pd.read_csv(FOLD_ASSIGNMENTS_PATH)
    required_columns = {"metadata_index", "fold", "oof_assignment_count"}
    missing = required_columns - set(assignment_frame.columns)
    if missing:
        raise ValueError(f"Fold assignment CSV is missing columns: {sorted(missing)}")
    if assignment_frame["metadata_index"].duplicated().any():
        raise ValueError("Duplicate metadata indices in fold assignment CSV")
    if set(assignment_frame["metadata_index"].astype(int)) != set(expected_indices):
        raise ValueError("Fold assignment metadata indices do not match training split")
    if not (assignment_frame["oof_assignment_count"].astype(int) == 1).all():
        raise ValueError("Original fold CSV contains a non-unit OOF assignment count")
    assignment_by_index = assignment_frame.set_index("metadata_index")["fold"]
    fold_assignments = assignment_by_index.loc[expected_indices].to_numpy(dtype=np.int64)
    if set(fold_assignments) != set(range(1, cbm.N_FOLDS + 1)):
        raise ValueError("Original fold assignments must contain folds 1 through 5")

    # Verify the persisted mapping agrees with the original seeded KFold protocol.
    kfold_assignments = np.full(len(train_frame), -1, dtype=np.int64)
    splitter = KFold(n_splits=cbm.N_FOLDS, shuffle=True, random_state=cbm.SEED)
    for fold_number, (_, heldout_positions) in enumerate(
        splitter.split(np.arange(len(train_frame))), start=1
    ):
        kfold_assignments[heldout_positions] = fold_number
    if not np.array_equal(fold_assignments, kfold_assignments):
        raise ValueError(
            "Persisted fold assignments do not match KFold(seed=42, shuffle=True) "
            "in original training-split order"
        )

    with np.load(OOF_PATH, allow_pickle=False) as archive:
        required_keys = {"features", "metadata_indices", "fold_assignments", "concepts"}
        missing = required_keys - set(archive.files)
        if missing:
            raise ValueError(f"Original OOF archive is missing keys: {sorted(missing)}")
        original_features = archive["features"].astype(np.float32, copy=True)
        oof_indices = archive["metadata_indices"].astype(np.int64, copy=True)
        archive_folds = archive["fold_assignments"].astype(np.int64, copy=True)
        saved_concepts = archive["concepts"].tolist()

    if saved_concepts != cbm.CONCEPTS:
        raise ValueError("Original OOF artifact concept order does not match")
    if not np.array_equal(oof_indices, expected_indices):
        raise ValueError("Original OOF metadata index order differs from training split")
    if not np.array_equal(archive_folds, fold_assignments):
        raise ValueError("OOF archive fold assignments disagree with fold assignment CSV")

    feature_dim = sum(num_classes.values())
    if original_features.shape != (len(train_frame), feature_dim):
        raise ValueError(
            f"Original OOF features have shape {original_features.shape}; "
            f"expected {(len(train_frame), feature_dim)}"
        )
    if not np.isfinite(original_features).all():
        raise ValueError("Original OOF feature matrix contains NaN or infinity")

    offset = 0
    for concept in cbm.CONCEPTS:
        width = num_classes[concept]
        block = original_features[:, offset:offset + width]
        if (block < -1e-6).any() or (block > 1.0 + 1e-6).any():
            raise ValueError(f"Original OOF probabilities are invalid for {concept}")
        if not np.allclose(block.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(f"Original OOF probabilities do not sum to one: {concept}")
        offset += width

    counts = np.bincount(fold_assignments, minlength=cbm.N_FOLDS + 1)[1:]
    expected_fold_sizes = [len(indices) for _, indices in splitter.split(np.arange(len(train_frame)))]
    if counts.tolist() != expected_fold_sizes:
        raise AssertionError(
            f"Fold sizes {counts.tolist()} differ from seeded KFold {expected_fold_sizes}"
        )
    return original_features, fold_assignments, feature_dim


def make_eval_loader(frame):
    dataset = cbm.Derm7ptConceptDataset(frame, cbm.eval_transform)
    return DataLoader(
        dataset,
        batch_size=cbm.BATCH_SIZE,
        shuffle=False,
        num_workers=cbm.NUM_WORKERS,
        pin_memory=cbm.DEVICE.type == "cuda",
    )


def train_fold_and_predict(
    fold_number,
    train_frame,
    heldout_frame,
    valid_loader,
    class_names,
    num_classes,
    feature_dim,
):
    """Mirror cbm.train_oof_concept_model while persisting the trained state."""
    fold_seed = cbm.SEED + fold_number
    cbm.set_seed(fold_seed)
    train_dataset = cbm.Derm7ptConceptDataset(train_frame, cbm.train_transform)
    heldout_dataset = cbm.Derm7ptConceptDataset(heldout_frame, cbm.eval_transform)
    generator = torch.Generator().manual_seed(fold_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cbm.BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=cbm.NUM_WORKERS,
        pin_memory=cbm.DEVICE.type == "cuda",
    )
    heldout_loader = DataLoader(
        heldout_dataset,
        batch_size=cbm.BATCH_SIZE,
        shuffle=False,
        num_workers=cbm.NUM_WORKERS,
        pin_memory=cbm.DEVICE.type == "cuda",
    )

    model = cbm.SevenConceptResNet18(num_classes, pretrained=True).to(cbm.DEVICE)
    criteria = cbm.make_fold_criterion(train_frame, num_classes)
    backbone_parameters = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": cbm.BACKBONE_LR},
            {"params": model.heads.parameters(), "lr": cbm.CONCEPT_HEAD_LR},
        ],
        weight_decay=cbm.WEIGHT_DECAY,
    )

    history = []
    for epoch in range(1, cbm.OOF_CONCEPT_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for images, labels in train_loader:
            images = images.to(cbm.DEVICE, non_blocking=cbm.DEVICE.type == "cuda")
            labels = {
                concept: labels[concept].to(
                    cbm.DEVICE, non_blocking=cbm.DEVICE.type == "cuda"
                )
                for concept in cbm.CONCEPTS
            }
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = torch.stack([
                criteria[concept](logits[concept], labels[concept])
                for concept in cbm.CONCEPTS
            ]).mean()
            loss.backward()
            optimizer.step()
            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size
        epoch_loss = total_loss / total_examples
        history.append({
            "fold": fold_number,
            "epoch": epoch,
            "train_loss": epoch_loss,
        })
        print(
            f"Fold {fold_number}/{cbm.N_FOLDS}, epoch "
            f"{epoch}/{cbm.OOF_CONCEPT_EPOCHS}: train_loss={epoch_loss:.4f}"
        )

    model_path = FOLD_MODEL_DIR / f"fold_{fold_number}_concept_model.pth"
    state_dict = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    fold_metadata = {
        "fold": fold_number,
        "seed": fold_seed,
        "epochs": cbm.OOF_CONCEPT_EPOCHS,
        "train_count": len(train_frame),
        "heldout_count": len(heldout_frame),
        "train_metadata_indices": train_frame["metadata_index"].astype(int).tolist(),
        "heldout_metadata_indices": heldout_frame["metadata_index"].astype(int).tolist(),
        "concept_order": cbm.CONCEPTS,
        "class_names": class_names,
        "num_classes": num_classes,
        "training_config": {
            "optimizer": "AdamW",
            "backbone_learning_rate": cbm.BACKBONE_LR,
            "concept_head_learning_rate": cbm.CONCEPT_HEAD_LR,
            "weight_decay": cbm.WEIGHT_DECAY,
            "batch_size": cbm.BATCH_SIZE,
            "loss": "mean of seven class-weighted cross-entropy losses",
            "training_transform": (
                "Resize(224,224), RandomHorizontalFlip(p=0.5), "
                "RandomRotation(10 degrees), ImageNet normalization"
            ),
        },
    }
    torch.save({
        "model_state_dict": state_dict,
        "fold_metadata": fold_metadata,
    }, model_path)
    pd.DataFrame(history).to_csv(
        FOLD_MODEL_DIR / f"fold_{fold_number}_training_history.csv",
        index=False,
    )

    heldout_features = cbm.concept_probabilities(
        model, heldout_loader, num_classes, feature_dim
    )
    valid_features = cbm.concept_probabilities(
        model, valid_loader, num_classes, feature_dim
    )
    if heldout_features.shape != (len(heldout_frame), feature_dim):
        raise ValueError(f"Fold {fold_number} returned an unexpected OOF feature shape")
    if valid_features.shape != (len(valid_loader.dataset), feature_dim):
        raise ValueError(f"Fold {fold_number} returned an unexpected validation shape")

    del model
    if cbm.DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return heldout_features, valid_features


def validate_probability_matrix(name, values, rows, columns, num_classes):
    if values.shape != (rows, columns):
        raise ValueError(f"{name} has shape {values.shape}, expected {(rows, columns)}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinity")
    if (values < -1e-6).any() or (values > 1.0 + 1e-6).any():
        raise ValueError(f"{name} contains values outside [0, 1]")
    offset = 0
    for concept in cbm.CONCEPTS:
        width = num_classes[concept]
        if not np.allclose(values[:, offset:offset + width].sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(f"{name} probability block does not sum to one: {concept}")
        offset += width


def evaluate_experiment(
    features,
    labels,
    validation_frame,
    diagnosis_head,
    diagnosis_class_names,
):
    metrics = cbm.evaluate_head(
        diagnosis_head,
        features,
        labels,
        diagnosis_class_names,
    )
    diagnosis_head.eval()
    with torch.no_grad():
        logits = diagnosis_head(torch.from_numpy(features).to(cbm.DEVICE))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    predictions = metrics["predictions"]
    if not np.array_equal(predictions, probabilities.argmax(axis=1)):
        raise AssertionError("Diagnosis predictions and saved probabilities disagree")

    prediction_distribution = {
        class_name: int(np.count_nonzero(predictions == class_id))
        for class_id, class_name in enumerate(diagnosis_class_names)
    }
    case_predictions = pd.DataFrame({
        "metadata_index": validation_frame["metadata_index"].to_numpy(dtype=np.int64),
        "true_class_id": labels,
        "true_class": [diagnosis_class_names[index] for index in labels],
        "predicted_class_id": predictions,
        "predicted_class": [
            diagnosis_class_names[index] for index in predictions
        ],
    })
    for class_id, class_name in enumerate(diagnosis_class_names):
        case_predictions[f"probability_{class_name}"] = probabilities[:, class_id]

    report = {
        "validation_accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "melanoma_class": metrics["melanoma_class"],
        "melanoma_recall": metrics["melanoma_recall"],
        "confusion_matrix": metrics["confusion_matrix"],
        "diagnosis_class_order": diagnosis_class_names,
        "predicted_class_distribution": prediction_distribution,
        "validation_case_count": int(len(labels)),
    }
    return report, case_predictions


def main():
    print(f"Device: {cbm.DEVICE}")
    print(f"Output directory: {OUTPUT_DIR}")
    (
        splits,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        diagnosis_checkpoint,
        concept_checkpoint,
        split_indices,
    ) = load_train_validation_data()

    train_frame = splits["train"]
    valid_frame = splits["valid"]
    expected_indices = train_frame["metadata_index"].to_numpy(dtype=np.int64)
    valid_labels = valid_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    diagnosis_class_names = [
        diagnosis_mapping[class_id] for class_id in range(len(diagnosis_mapping))
    ]
    if set(np.unique(valid_labels)) - set(range(len(diagnosis_class_names))):
        raise ValueError("Validation diagnosis labels are outside the saved class order")

    original_oof, fold_assignments, feature_dim = load_and_validate_original_oof(
        train_frame, concept_num_classes
    )
    if feature_dim != int(diagnosis_checkpoint["input_dimension"]):
        raise ValueError("OOF feature dimension does not match diagnosis checkpoint")
    if feature_dim != 19:
        raise ValueError(f"Expected the existing 19-feature CBM input, found {feature_dim}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FOLD_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    valid_loader = make_eval_loader(valid_frame)
    regenerated_oof = np.full_like(original_oof, np.nan, dtype=np.float32)
    assignment_counts = np.zeros(len(train_frame), dtype=np.int8)
    fold_validation_features = []

    for fold_number in range(1, cbm.N_FOLDS + 1):
        heldout_positions = np.flatnonzero(fold_assignments == fold_number)
        train_positions = np.flatnonzero(fold_assignments != fold_number)
        if len(heldout_positions) + len(train_positions) != len(train_frame):
            raise AssertionError(f"Fold {fold_number} does not partition training rows")
        heldout_frame = train_frame.iloc[heldout_positions].reset_index(drop=True)
        fold_train_frame = train_frame.iloc[train_positions].reset_index(drop=True)
        heldout_indices = set(heldout_frame["metadata_index"].astype(int))
        fold_train_indices = set(fold_train_frame["metadata_index"].astype(int))
        if heldout_indices & fold_train_indices:
            raise AssertionError(f"Fold {fold_number} train and heldout cases overlap")
        if heldout_indices | fold_train_indices != set(expected_indices):
            raise AssertionError(f"Fold {fold_number} does not cover the train split")
        if set(fold_train_indices) & set(split_indices["valid"]):
            raise AssertionError(f"Fold {fold_number} training includes validation cases")

        print(
            f"\nTraining fold {fold_number}/{cbm.N_FOLDS}: "
            f"{len(fold_train_frame)} train, {len(heldout_frame)} heldout; "
            f"seed={cbm.SEED + fold_number}"
        )
        heldout_features, valid_features = train_fold_and_predict(
            fold_number,
            fold_train_frame,
            heldout_frame,
            valid_loader,
            concept_class_names,
            concept_num_classes,
            feature_dim,
        )
        regenerated_oof[heldout_positions] = heldout_features
        assignment_counts[heldout_positions] += 1
        fold_validation_features.append(valid_features)

    if not np.all(assignment_counts == 1):
        raise AssertionError("Every training case must have exactly one OOF prediction")
    if not np.isfinite(regenerated_oof).all():
        raise AssertionError("Regenerated OOF feature matrix has missing/non-finite values")

    validate_probability_matrix(
        "Regenerated OOF probabilities",
        regenerated_oof,
        len(train_frame),
        feature_dim,
        concept_num_classes,
    )
    oof_difference = regenerated_oof.astype(np.float64) - original_oof.astype(np.float64)
    overall_mae = float(np.abs(oof_difference).mean())
    overall_rmse = float(np.sqrt(np.mean(oof_difference ** 2)))
    row_mae = np.abs(oof_difference).mean(axis=1)
    row_rmse = np.sqrt(np.mean(oof_difference ** 2, axis=1))
    pd.DataFrame({
        "metadata_index": expected_indices,
        "fold": fold_assignments,
        "mean_absolute_probability_difference": row_mae,
        "root_mean_squared_probability_difference": row_rmse,
    }).to_csv(OUTPUT_DIR / "oof_reproducibility_by_case.csv", index=False)

    reproducibility_checks = {
        "persisted_fold_assignments_match_seeded_kfold": True,
        "fold_assignments_match_original_npz": True,
        "fold_seeds": [cbm.SEED + fold for fold in range(1, cbm.N_FOLDS + 1)],
        "epochs_per_fold": cbm.OOF_CONCEPT_EPOCHS,
        "training_transform_reused": True,
        "pretrained_resnet18_initialization_reused": True,
        "class_weighted_loss_reused": True,
        "optimizer_and_learning_rates_reused": True,
        "original_oof_artifact_modified": False,
        "mae_tolerance": REPRODUCIBILITY_TOLERANCE,
        "within_tolerance": overall_mae <= REPRODUCIBILITY_TOLERANCE,
        "mean_absolute_probability_difference": overall_mae,
        "root_mean_squared_probability_difference": overall_rmse,
        "maximum_absolute_probability_difference": float(np.abs(oof_difference).max()),
        "investigation_note": (
            "Fold IDs, seeds, epoch count, transforms, model initialization, "
            "class-weighting and optimizer settings are explicitly checked/reused. "
            "If the numerical difference exceeds tolerance, compare CUDA/cuDNN, "
            "PyTorch/torchvision versions and cached ImageNet weights with the "
            "environment used to create the original OOF artifact."
        ),
    }
    if not reproducibility_checks["within_tolerance"]:
        print(
            "WARNING: regenerated OOF probabilities differ from the saved artifact "
            f"(MAE={overall_mae:.6g}, RMSE={overall_rmse:.6g}). "
            "The original artifact has not been changed; review the reproducibility "
            "details in experiment_report.json."
        )
    else:
        print(
            "OOF reproducibility check: "
            f"MAE={overall_mae:.8f}, RMSE={overall_rmse:.8f}"
        )

    selected_valid_dataset = cbm.Derm7ptConceptDataset(valid_frame, cbm.eval_transform)
    selected_valid_loader = DataLoader(
        selected_valid_dataset,
        batch_size=cbm.BATCH_SIZE,
        shuffle=False,
        num_workers=cbm.NUM_WORKERS,
        pin_memory=cbm.DEVICE.type == "cuda",
    )
    selected_model = cbm.SevenConceptResNet18(concept_num_classes, pretrained=False)
    selected_model.load_state_dict(
        concept_checkpoint["model_state_dict"], strict=True
    )
    selected_model = selected_model.to(cbm.DEVICE)
    experiment_a_features = cbm.concept_probabilities(
        selected_model,
        selected_valid_loader,
        concept_num_classes,
        feature_dim,
    )
    del selected_model
    if cbm.DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    experiment_b_features = np.mean(
        np.stack(fold_validation_features, axis=0), axis=0
    ).astype(np.float32)
    validate_probability_matrix(
        "Experiment A validation probabilities",
        experiment_a_features,
        len(valid_frame),
        feature_dim,
        concept_num_classes,
    )
    validate_probability_matrix(
        "Experiment B ensemble validation probabilities",
        experiment_b_features,
        len(valid_frame),
        feature_dim,
        concept_num_classes,
    )

    diagnosis_head = cbm.DiagnosisHead(
        feature_dim, len(diagnosis_class_names)
    ).to(cbm.DEVICE)
    diagnosis_head.load_state_dict(diagnosis_checkpoint["model_state_dict"], strict=True)
    print("\nEvaluating the unchanged diagnosis head on validation...")
    experiment_a_report, experiment_a_cases = evaluate_experiment(
        experiment_a_features,
        valid_labels,
        valid_frame,
        diagnosis_head,
        diagnosis_class_names,
    )
    experiment_b_report, experiment_b_cases = evaluate_experiment(
        experiment_b_features,
        valid_labels,
        valid_frame,
        diagnosis_head,
        diagnosis_class_names,
    )
    experiment_a_cases.to_csv(
        OUTPUT_DIR / "experiment_a_validation_predictions.csv", index=False
    )
    experiment_b_cases.to_csv(
        OUTPUT_DIR / "experiment_b_validation_predictions.csv", index=False
    )

    comparison = pd.DataFrame([
        {
            "experiment": "A_existing_selected_concept_checkpoint",
            "validation_accuracy": experiment_a_report["validation_accuracy"],
            "macro_f1": experiment_a_report["macro_f1"],
            "melanoma_recall": experiment_a_report["melanoma_recall"],
            **{
                f"predicted_{class_name}": count
                for class_name, count in experiment_a_report[
                    "predicted_class_distribution"
                ].items()
            },
        },
        {
            "experiment": "B_five_fold_concept_probability_ensemble",
            "validation_accuracy": experiment_b_report["validation_accuracy"],
            "macro_f1": experiment_b_report["macro_f1"],
            "melanoma_recall": experiment_b_report["melanoma_recall"],
            **{
                f"predicted_{class_name}": count
                for class_name, count in experiment_b_report[
                    "predicted_class_distribution"
                ].items()
            },
        },
    ])
    comparison.to_csv(OUTPUT_DIR / "validation_comparison.csv", index=False)

    report = {
        "purpose": (
            "Controlled validation comparison of the existing selected concept "
            "checkpoint against a five-fold concept-predictor probability ensemble."
        ),
        "interpretation": (
            "This validation comparison is not proof of superiority and does not "
            "use a retrained or tuned diagnosis head."
        ),
        "device": str(cbm.DEVICE),
        "random_seeds": {
            "base_seed": cbm.SEED,
            "fold_seeds": reproducibility_checks["fold_seeds"],
        },
        "configuration": {
            "fold_count": cbm.N_FOLDS,
            "epochs_per_fold": cbm.OOF_CONCEPT_EPOCHS,
            "fold_assignment_source": str(
                FOLD_ASSIGNMENTS_PATH.relative_to(PROJECT_ROOT)
            ),
            "heldout_fold_sizes": {
                str(fold): int(np.count_nonzero(fold_assignments == fold))
                for fold in range(1, cbm.N_FOLDS + 1)
            },
            "training_cases_per_fold_model": {
                str(fold): int(np.count_nonzero(fold_assignments != fold))
                for fold in range(1, cbm.N_FOLDS + 1)
            },
            "batch_size": cbm.BATCH_SIZE,
            "backbone_learning_rate": cbm.BACKBONE_LR,
            "concept_head_learning_rate": cbm.CONCEPT_HEAD_LR,
            "weight_decay": cbm.WEIGHT_DECAY,
            "optimizer": "AdamW",
            "pretrained_backbone_weights": str(cbm.ResNet18_Weights.DEFAULT),
            "loss": "mean of seven class-weighted cross-entropy losses",
            "training_transform": (
                "Resize(224,224), RandomHorizontalFlip(p=0.5), "
                "RandomRotation(10 degrees), ImageNet normalization"
            ),
            "evaluation_transform": "Resize(224,224), ToTensor, ImageNet normalization",
            "concept_order": cbm.CONCEPTS,
            "concept_class_names": concept_class_names,
            "concept_feature_dimension": feature_dim,
            "diagnosis_class_order": diagnosis_class_names,
            "selected_concept_checkpoint": str(
                cbm.CONCEPT_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)
            ),
            "selected_concept_checkpoint_epoch": int(concept_checkpoint["epoch"]),
            "diagnosis_head_checkpoint": str(
                DIAGNOSIS_HEAD_PATH.relative_to(PROJECT_ROOT)
            ),
            "diagnosis_head_checkpoint_epoch": int(diagnosis_checkpoint["epoch"]),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "original_split_sizes": {"train": 413, "valid": 203, "test": 395},
            "test_images_or_labels_used": False,
            "diagnosis_head_retrained_or_tuned": False,
        },
        "oof_reproducibility": reproducibility_checks,
        "experiments": {
            "A_existing_selected_concept_checkpoint": experiment_a_report,
            "B_five_fold_concept_probability_ensemble": experiment_b_report,
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "output_files": [
            "fold_models/fold_1_concept_model.pth through fold_5_concept_model.pth",
            "fold_models/fold_1_training_history.csv through fold_5_training_history.csv",
            "oof_reproducibility_by_case.csv",
            "validation_comparison.csv",
            "experiment_a_validation_predictions.csv",
            "experiment_b_validation_predictions.csv",
            "experiment_report.json",
        ],
    }
    (OUTPUT_DIR / "experiment_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nValidation comparison")
    print(comparison.to_string(index=False))
    print(f"\nExperiment complete. Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
