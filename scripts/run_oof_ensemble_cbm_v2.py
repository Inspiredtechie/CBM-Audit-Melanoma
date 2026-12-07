"""Train a leakage-safe OOF-feature CBM with a matching fold-model deployment ensemble.

This runner reads only the original training and validation splits. It creates
a unique new run directory and never reads the historical test split.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from torchvision.transforms import functional as tv_functional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_research_system_v1 as system
import train_cbm_diagnosis as legacy_cbm


FOLD_COUNT = 5
SEED = 42
CONCEPT_EPOCHS = 14
HEAD_EPOCHS = 100
HEAD_PATIENCE = 12
BATCH_SIZE = 32


def default_run_directory() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return PROJECT_ROOT / "outputs" / "research_system_v1" / (
        f"run_{timestamp}_oof_ensemble_v2"
    )


def seed_everything(seed: int) -> None:
    system.set_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_loader(frame: pd.DataFrame, transform, *, shuffle: bool = False, seed: int = SEED):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        system.Derm7ptDataset(frame, transform),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


@torch.inference_mode()
def extract_features(model, loader, dimensions, device):
    features = []
    targets = []
    diagnosis = []
    indices = []
    model.eval()
    for images, labels, concept_targets, metadata_indices in loader:
        outputs = model(images.to(device, non_blocking=device.type == "cuda"))
        if list(outputs) != system.CONCEPTS:
            raise ValueError("Concept model returned heads in an unexpected order.")
        blocks = [torch.softmax(outputs[name], dim=1) for name in system.CONCEPTS]
        for name, block in zip(system.CONCEPTS, blocks):
            if block.shape[1] != dimensions[name]:
                raise ValueError(f"Incorrect probability dimension for {name}.")
        values = torch.cat(blocks, dim=1).cpu().numpy().astype(np.float32)
        system.validate_feature_matrix(values, dimensions, len(images))
        features.append(values)
        targets.append(concept_targets.numpy())
        diagnosis.append(labels.numpy().astype(np.int64))
        indices.append(metadata_indices.numpy().astype(np.int64))
    if not features:
        raise ValueError("Cannot extract features from an empty split.")
    return (
        np.concatenate(features),
        np.concatenate(targets),
        np.concatenate(diagnosis),
        np.concatenate(indices),
    )


@torch.inference_mode()
def extract_transformed_features(model, loader, dimensions, device):
    transformed_batches = [[], [], []]
    model.eval()
    for images, _, _, _ in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        views = (
            torch.flip(images, dims=(-1,)),
            tv_functional.rotate(images, 5.0, fill=0.0),
            tv_functional.rotate(images, -5.0, fill=0.0),
        )
        for view_index, view in enumerate(views):
            outputs = model(view)
            blocks = [torch.softmax(outputs[name], dim=1) for name in system.CONCEPTS]
            values = torch.cat(blocks, dim=1).cpu().numpy().astype(np.float32)
            system.validate_feature_matrix(values, dimensions, len(images))
            transformed_batches[view_index].append(values)
    return [
        np.concatenate(batches, axis=0) for batches in transformed_batches
    ]


def fold_loss_weights(frame: pd.DataFrame, dimensions: dict[str, int], device):
    weights = {}
    for concept in system.CONCEPTS:
        targets = pd.to_numeric(frame[f"{concept}_id"], errors="coerce")
        targets = targets.dropna().astype(int).to_numpy()
        counts = np.bincount(targets, minlength=dimensions[concept]).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError(
                f"Concept fold training data lacks a {concept} category: "
                f"{counts.astype(int).tolist()}"
            )
        class_weights = 1.0 / np.sqrt(counts)
        class_weights /= class_weights.mean()
        weights[concept] = torch.tensor(
            class_weights, dtype=torch.float32, device=device
        )
    return weights


def train_fold(
    fold_number: int,
    fold_train: pd.DataFrame,
    fold_heldout: pd.DataFrame,
    validation: pd.DataFrame,
    dimensions: dict[str, int],
    device: torch.device,
    fold_dir: Path,
    concept_mapping: dict,
):
    seed = SEED + fold_number
    seed_everything(seed)
    train_loader = make_loader(
        fold_train, legacy_cbm.train_transform, shuffle=True, seed=seed
    )
    heldout_loader = make_loader(fold_heldout, system.eval_transform())
    validation_loader = make_loader(validation, system.eval_transform())
    model = legacy_cbm.SevenConceptResNet18(dimensions, pretrained=True).to(device)
    weights = fold_loss_weights(fold_train, dimensions, device)
    criteria = {
        concept: nn.CrossEntropyLoss(
            weight=weights[concept], ignore_index=-1
        )
        for concept in system.CONCEPTS
    }
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    parameter
                    for parameter in model.backbone.parameters()
                    if parameter.requires_grad
                ],
                "lr": legacy_cbm.BACKBONE_LR,
            },
            {"params": model.heads.parameters(), "lr": legacy_cbm.CONCEPT_HEAD_LR},
        ],
        weight_decay=legacy_cbm.WEIGHT_DECAY,
    )
    history = []
    for epoch in range(1, CONCEPT_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for images, _, concept_targets, _ in train_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            concept_targets = concept_targets.to(
                device, non_blocking=device.type == "cuda"
            )
            outputs = model(images)
            losses = []
            for position, concept in enumerate(system.CONCEPTS):
                target = concept_targets[:, position]
                present = target >= 0
                if present.any():
                    losses.append(
                        criteria[concept](outputs[concept][present], target[present])
                    )
            if not losses:
                raise ValueError("A training batch has no observed concept labels.")
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(images)
            total_count += len(images)
        history.append(
            {
                "fold": fold_number,
                "epoch": epoch,
                "train_loss": total_loss / total_count,
            }
        )
        print(
            f"Concept fold {fold_number}/{FOLD_COUNT}, epoch "
            f"{epoch}/{CONCEPT_EPOCHS}: train_loss={history[-1]['train_loss']:.4f}"
        )

    heldout_features, heldout_targets, heldout_labels, heldout_indices = (
        extract_features(model, heldout_loader, dimensions, device)
    )
    validation_features, _, validation_labels, validation_indices = extract_features(
        model, validation_loader, dimensions, device
    )
    heldout_perturbations = extract_transformed_features(
        model, heldout_loader, dimensions, device
    )

    checkpoint_path = fold_dir / f"concept_fold_{fold_number}.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "concept_order": system.CONCEPTS,
            "concept_num_classes": dimensions,
            "concept_mapping": concept_mapping,
            "fold": fold_number,
            "seed": seed,
            "epochs": CONCEPT_EPOCHS,
            "train_metadata_indices": fold_train["metadata_index"].astype(int).tolist(),
            "heldout_metadata_indices": fold_heldout["metadata_index"].astype(int).tolist(),
            "case_grouping_column": "case_num",
            "training_protocol": "fixed-epoch, case-grouped out-of-fold concept model",
        },
        checkpoint_path,
    )
    fold_log = {
        "fold": fold_number,
        "seed": seed,
        "train_count": len(fold_train),
        "heldout_count": len(fold_heldout),
        "train_metadata_indices": fold_train["metadata_index"].astype(int).tolist(),
        "heldout_metadata_indices": fold_heldout["metadata_index"].astype(int).tolist(),
        "train_case_numbers": fold_train["case_num"].astype(int).tolist(),
        "heldout_case_numbers": fold_heldout["case_num"].astype(int).tolist(),
        "epochs": CONCEPT_EPOCHS,
        "training_history": history,
        "checkpoint": str(checkpoint_path.name),
        "checkpoint_sha256": system.sha256_file(checkpoint_path),
        "model_selection": "fixed epoch count; no fold-specific validation selection",
    }
    (fold_dir / f"fold_{fold_number}_log.json").write_text(
        json.dumps(fold_log, indent=2), encoding="utf-8"
    )
    pd.DataFrame(history).to_csv(
        fold_dir / f"fold_{fold_number}_training_history.csv", index=False
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return (
        heldout_features,
        heldout_targets,
        heldout_labels,
        heldout_indices,
        validation_features,
        validation_labels,
        validation_indices,
        heldout_perturbations,
        fold_log,
    )


def branch_probabilities(head: nn.Module, features: np.ndarray, device):
    with torch.inference_mode():
        tensor = torch.from_numpy(features).to(device)
        return torch.softmax(head(tensor), dim=1).cpu().numpy().astype(np.float32)


def ensemble_probabilities(head: nn.Module, fold_features: np.ndarray, device):
    if fold_features.ndim != 3:
        raise ValueError("Fold features must have shape [fold, case, feature].")
    probabilities = [
        branch_probabilities(head, fold_features[fold], device)
        for fold in range(fold_features.shape[0])
    ]
    return np.mean(probabilities, axis=0).astype(np.float32)


def class_weighted_loss(labels: np.ndarray, device):
    counts = np.bincount(labels, minlength=len(system.CLASS_NAMES)).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Training split lacks diagnosis classes: {counts.tolist()}")
    weights = len(labels) / (len(system.CLASS_NAMES) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_case_grouped_folds(
    train_frame: pd.DataFrame, labels: np.ndarray, grouping_column: str
):
    groups = train_frame[grouping_column].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=FOLD_COUNT, shuffle=True, random_state=SEED
    )
    folds = list(splitter.split(train_frame, labels, groups))
    if len(folds) != FOLD_COUNT:
        raise AssertionError("Unexpected cross-fitting fold count.")
    for fold_number, (training_positions, heldout_positions) in enumerate(
        folds, start=1
    ):
        training_groups = set(groups[training_positions])
        heldout_groups = set(groups[heldout_positions])
        if training_groups & heldout_groups:
            raise ValueError(f"Case group overlaps in cross-fit fold {fold_number}.")
    heldout_counts = np.zeros(len(train_frame), dtype=np.int8)
    for _, heldout_positions in folds:
        heldout_counts[heldout_positions] += 1
    if not np.all(heldout_counts == 1):
        raise ValueError("Every training case must be held out exactly once.")
    return folds


def fit_head(
    train_features,
    train_labels,
    validation_fold_features,
    validation_labels,
    run_dir,
    device,
    fold_hashes,
):
    model = legacy_cbm.DiagnosisHead(19, len(system.CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weighted_loss(train_labels, device))
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(train_features),
            torch.from_numpy(train_labels.astype(np.int64)),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    history = []
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = run_dir / "aligned_diagnosis_head.pth"
    for epoch in range(1, HEAD_EPOCHS + 1):
        model.train()
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        train_predictions = branch_probabilities(model, train_features, device)
        valid_predictions = ensemble_probabilities(
            model, validation_fold_features, device
        )
        valid_macro_f1 = float(
            f1_score(
                validation_labels,
                valid_predictions.argmax(axis=1),
                labels=list(range(len(system.CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        )
        history.append(
            {
                "epoch": epoch,
                "train_accuracy": float(
                    (train_predictions.argmax(axis=1) == train_labels).mean()
                ),
                "train_macro_f1": float(
                    f1_score(
                        train_labels,
                        train_predictions.argmax(axis=1),
                        labels=list(range(len(system.CLASS_NAMES))),
                        average="macro",
                        zero_division=0,
                    )
                ),
                "validation_accuracy": float(
                    (valid_predictions.argmax(axis=1) == validation_labels).mean()
                ),
                "validation_macro_f1": valid_macro_f1,
            }
        )
        print(
            f"Diagnosis-head epoch {epoch}/{HEAD_EPOCHS}: "
            f"validation_macro_f1={valid_macro_f1:.4f}"
        )
        if valid_macro_f1 > best_score:
            best_score = valid_macro_f1
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "architecture": [19, 128, 5],
                    "hidden_activation": "ReLU",
                    "dropout": 0.3,
                    "concept_order": system.CONCEPTS,
                    "concept_num_classes": None,
                    "diagnosis_class_order": system.CLASS_NAMES,
                    "feature_protocol": (
                        "OOF train features from five case-grouped concept models; "
                        "deployment averages five fold-specific CBM probability vectors."
                    ),
                    "concept_fold_checkpoint_hashes": fold_hashes,
                    "training_features_are_in_sample": False,
                    "selected_epoch": epoch,
                    "seed": SEED,
                    "best_validation_macro_f1": best_score,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= HEAD_PATIENCE:
            break
    if best_epoch == 0:
        raise RuntimeError("No cross-fitted diagnosis-head checkpoint was selected.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    return model, checkpoint, history


def intervention_effects_for_features(
    head, features, dimensions, train_targets, concept_mapping, device
):
    base = branch_probabilities(head, features, device)
    thresholds = {}
    train_support = {}
    effects_by_concept = {}
    offset = 0
    for position, concept in enumerate(system.CONCEPTS):
        width = dimensions[concept]
        observed = train_targets[:, position]
        present = observed[observed >= 0]
        prior = np.bincount(present, minlength=width).astype(np.float32)
        if prior.sum() == 0:
            raise ValueError(f"No training labels found for concept {concept}.")
        prior /= prior.sum()
        train_support[concept] = {
            concept_mapping[concept][str(i)]: int((present == i).sum())
            for i in range(width)
        }
        effects = []
        for replacement in (
            np.full(width, 1.0 / width, dtype=np.float32),
            prior,
        ):
            changed = features.copy()
            changed[:, offset : offset + width] = replacement
            changed_probs = branch_probabilities(head, changed, device)
            effects.extend(np.max(np.abs(changed_probs - base), axis=1).tolist())
        thresholds[concept] = float(np.quantile(effects, 0.95))
        effects_by_concept[concept] = effects
        offset += width
    return thresholds, train_support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=system.DEFAULT_DATASET_ROOT,
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    args = parser.parse_args()
    device = system.resolve_device(args.device)
    output_dir = args.output_dir.resolve() if args.output_dir else default_run_directory()
    run_dir = system.create_run_dir(output_dir)
    fold_dir = run_dir / "concept_folds"
    fold_dir.mkdir()
    print(f"Run: {run_dir}")
    print(f"Device: {device}")

    train_frame, valid_frame, concept_mapping, dimensions, diagnosis_mapping = (
        system.load_train_validation(args.dataset_root.resolve())
    )
    if "case_num" not in train_frame or "case_num" not in valid_frame:
        raise ValueError("Case-number grouping is required for leakage-safe folds.")
    patient_columns = [
        column
        for column in train_frame.columns
        if "patient" in column.casefold()
        and train_frame[column].notna().all()
    ]
    grouping_column = patient_columns[0] if patient_columns else "case_num"
    if train_frame[grouping_column].isna().any() or valid_frame[grouping_column].isna().any():
        raise ValueError(f"Grouping column {grouping_column} contains missing values.")
    if set(train_frame[grouping_column]) & set(valid_frame[grouping_column]):
        raise ValueError("Training and validation groups overlap.")
    train_labels = train_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    valid_labels = valid_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    folds = make_case_grouped_folds(train_frame, train_labels, grouping_column)

    oof_features = np.full((len(train_frame), 19), np.nan, dtype=np.float32)
    oof_targets = np.full(
        (len(train_frame), len(system.CONCEPTS)), -1, dtype=np.int64
    )
    oof_labels = np.full(len(train_frame), -1, dtype=np.int64)
    oof_indices = np.full(len(train_frame), -1, dtype=np.int64)
    oof_fold_assignments = np.zeros(len(train_frame), dtype=np.int8)
    oof_augmented = np.full((3, len(train_frame), 19), np.nan, dtype=np.float32)
    validation_fold_features = []
    fold_records = []
    for fold_number, (train_positions, heldout_positions) in enumerate(folds, start=1):
        fold_train = train_frame.iloc[train_positions].reset_index(drop=True)
        fold_heldout = train_frame.iloc[heldout_positions].reset_index(drop=True)
        if set(fold_train[grouping_column]) & set(fold_heldout[grouping_column]):
            raise AssertionError(f"Fold {fold_number} contains a group overlap.")
        result = train_fold(
            fold_number,
            fold_train,
            fold_heldout,
            valid_frame,
            dimensions,
            device,
            fold_dir,
            concept_mapping,
        )
        (
            features,
            targets,
            labels,
            indices,
            valid_features,
            valid_fold_labels,
            valid_indices,
            augmented,
            fold_log,
        ) = result
        if not np.array_equal(labels, train_labels[heldout_positions]):
            raise AssertionError(f"Fold {fold_number} held-out diagnosis order mismatch.")
        if not np.array_equal(
            indices,
            train_frame.iloc[heldout_positions]["metadata_index"].to_numpy(dtype=np.int64),
        ):
            raise AssertionError(f"Fold {fold_number} held-out index order mismatch.")
        if not np.array_equal(valid_fold_labels, valid_labels):
            raise AssertionError("Validation diagnosis order changed across folds.")
        if not np.array_equal(
            valid_indices, valid_frame["metadata_index"].to_numpy(dtype=np.int64)
        ):
            raise AssertionError("Validation metadata order changed across folds.")
        oof_features[heldout_positions] = features
        oof_targets[heldout_positions] = targets
        oof_labels[heldout_positions] = labels
        oof_indices[heldout_positions] = indices
        oof_fold_assignments[heldout_positions] = fold_number
        for view_index, transformed in enumerate(augmented):
            oof_augmented[view_index, heldout_positions] = transformed
        validation_fold_features.append(valid_features)
        fold_records.append(fold_log)

    if (
        not np.isfinite(oof_features).all()
        or np.any(oof_fold_assignments == 0)
        or np.any(oof_indices < 0)
    ):
        raise ValueError("OOF generation did not assign every train case exactly once.")
    if len(np.unique(oof_indices)) != len(train_frame):
        raise ValueError("OOF metadata indices are not unique.")
    validation_fold_features = np.stack(validation_fold_features).astype(np.float32)
    validation_features = validation_fold_features.mean(axis=0)
    system.validate_feature_matrix(oof_features, dimensions, len(train_frame))
    system.validate_feature_matrix(validation_features, dimensions, len(valid_frame))

    train_loader = make_loader(train_frame, system.eval_transform())
    validation_loader = make_loader(valid_frame, system.eval_transform())
    _, baseline, auditor, frozen_checkpoints = system.load_frozen_models(
        concept_mapping, dimensions, device
    )
    baseline_train, train_labels_check, train_indices = system.predict_image_model(
        baseline, train_loader, device
    )
    baseline_valid, valid_labels_check, valid_indices = system.predict_image_model(
        baseline, validation_loader, device
    )
    auditor_train, auditor_train_labels, auditor_train_indices = (
        system.predict_image_model(auditor, train_loader, device)
    )
    auditor_valid, auditor_valid_labels, auditor_valid_indices = (
        system.predict_image_model(auditor, validation_loader, device)
    )
    expected_train_indices = train_frame["metadata_index"].to_numpy(dtype=np.int64)
    expected_valid_indices = valid_frame["metadata_index"].to_numpy(dtype=np.int64)
    if not (
        np.array_equal(train_labels_check, train_labels)
        and np.array_equal(auditor_train_labels, train_labels)
        and np.array_equal(train_indices, expected_train_indices)
        and np.array_equal(auditor_train_indices, expected_train_indices)
        and np.array_equal(valid_labels_check, valid_labels)
        and np.array_equal(auditor_valid_labels, valid_labels)
        and np.array_equal(valid_indices, expected_valid_indices)
        and np.array_equal(auditor_valid_indices, expected_valid_indices)
    ):
        raise ValueError("Baseline/auditor inference did not match the split rows.")

    fold_hashes = [record["checkpoint_sha256"] for record in fold_records]
    head, head_checkpoint, head_history = fit_head(
        oof_features,
        train_labels,
        validation_fold_features,
        valid_labels,
        run_dir,
        device,
        fold_hashes,
    )
    head_checkpoint["concept_num_classes"] = dimensions
    torch.save(head_checkpoint, run_dir / "aligned_diagnosis_head.pth")

    cbm_train = branch_probabilities(head, oof_features, device)
    cbm_valid_branches = np.stack(
        [
            branch_probabilities(head, validation_fold_features[fold], device)
            for fold in range(FOLD_COUNT)
        ]
    )
    cbm_valid = cbm_valid_branches.mean(axis=0)
    dimension_mapping = dimensions
    cbm_train_stability = np.zeros(len(train_frame), dtype=np.float32)
    base_train_probabilities = cbm_train
    for transformed in oof_augmented:
        cbm_train_stability = np.maximum(
            cbm_train_stability,
            np.max(
                np.abs(branch_probabilities(head, transformed, device) - base_train_probabilities),
                axis=1,
            ),
        )
    stability_thresholds = {
        "cbm": float(np.quantile(cbm_train_stability, 0.95)),
        "auditor": float(
            json.loads(
                (
                    PROJECT_ROOT
                    / "outputs"
                    / "research_system_v1"
                    / "run_20261024T200115_309824Z"
                    / "validation_report.json"
                ).read_text(encoding="utf-8")
            )["stability_thresholds"]["auditor"]
        ),
        "derivation": (
            "CBM: 95th percentile of OOF training-case maximum probability change "
            "under horizontal flip and +/-5 degree rotations. Auditor: inherited from "
            "the same frozen auditor's original train-derived threshold."
        ),
    }

    old_run = (
        PROJECT_ROOT
        / "outputs"
        / "research_system_v1"
        / "run_20261024T200115_309824Z"
    )
    old_report = json.loads(
        (old_run / "validation_report.json").read_text(encoding="utf-8")
    )
    old_config = json.loads(
        (old_run / "experiment_config.json").read_text(encoding="utf-8")
    )
    if frozen_checkpoints["independent_auditor"]["sha256"] != old_config["checkpoints"][
        "independent_auditor"
    ]["sha256"]:
        raise ValueError("Frozen auditor differs from the comparison run.")
    if frozen_checkpoints["image_only_baseline"]["sha256"] != old_config["checkpoints"][
        "image_only_baseline"
    ]["sha256"]:
        raise ValueError("Frozen baseline differs from the comparison run.")

    concept_thresholds = {}
    concept_support = {}
    offset = 0
    for concept in system.CONCEPTS:
        width = dimensions[concept]
        block = oof_features[:, offset : offset + width]
        concept_thresholds[concept] = float(np.quantile(block.max(axis=1), 0.10))
        observed = oof_targets[:, system.CONCEPTS.index(concept)]
        observed = observed[observed >= 0]
        concept_support[concept] = {
            concept_mapping[concept][str(i)]: int((observed == i).sum())
            for i in range(width)
        }
        offset += width
    intervention_thresholds, _ = intervention_effects_for_features(
        head, oof_features, dimensions, oof_targets, concept_mapping, device
    )
    confidence_thresholds = {
        "cbm": float(np.quantile(cbm_train.max(axis=1), 0.10)),
        "auditor": old_report["confidence_thresholds"]["auditor"],
        "baseline": old_report["confidence_thresholds"]["baseline"],
        "concept": concept_thresholds,
        "concept_training_support": concept_support,
        "derivation": (
            "CBM and concepts: 10th percentile of maximum softmax probability on "
            "out-of-fold training features. Baseline and auditor thresholds are reused "
            "only after frozen-checkpoint hash verification."
        ),
    }

    cbm_metrics = system.compute_metrics(
        valid_labels, cbm_valid, system.CLASS_NAMES, args.bootstrap_replicates, SEED
    )
    baseline_metrics = system.compute_metrics(
        valid_labels,
        baseline_valid,
        system.CLASS_NAMES,
        args.bootstrap_replicates,
        SEED,
    )
    auditor_metrics = system.compute_metrics(
        valid_labels,
        auditor_valid,
        system.CLASS_NAMES,
        args.bootstrap_replicates,
        SEED,
    )
    valid_targets = np.stack(
        [
            pd.to_numeric(valid_frame[f"{concept}_id"], errors="coerce")
            .fillna(-1)
            .to_numpy(dtype=np.int64)
            for concept in system.CONCEPTS
        ],
        axis=1,
    )
    concept_report = system.concept_metrics(
        valid_targets, validation_features, concept_mapping, dimensions
    )
    validation_weaknesses = {
        model_name: {
            class_name: class_values["recall"]
            for class_name, class_values in metrics["classification_report"].items()
            if class_name in system.CLASS_NAMES
        }
        for model_name, metrics in (
            ("cbm", cbm_metrics),
            ("auditor", auditor_metrics),
            ("baseline", baseline_metrics),
        )
    }
    weakness_list = {
        name: [
            class_name
            for class_name, recall in values.items()
            if recall < 0.50
        ]
        for name, values in validation_weaknesses.items()
    }

    validation_records = []
    review_flags = []
    concept_offset_slices = {}
    offset = 0
    for concept in system.CONCEPTS:
        concept_offset_slices[concept] = slice(offset, offset + dimensions[concept])
        offset += dimensions[concept]
    for row_index, row in valid_frame.iterrows():
        cbm_id = int(cbm_valid[row_index].argmax())
        auditor_id = int(auditor_valid[row_index].argmax())
        flags = []
        if cbm_id != auditor_id:
            flags.append({"code": "model_disagreement"})
        if cbm_valid[row_index].max() <= confidence_thresholds["cbm"]:
            flags.append({"code": "low_cbm_confidence"})
        if auditor_valid[row_index].max() <= confidence_thresholds["auditor"]:
            flags.append({"code": "low_auditor_confidence"})
        concepts = {}
        for concept in system.CONCEPTS:
            block = validation_features[row_index, concept_offset_slices[concept]]
            label_index = int(block.argmax())
            label = concept_mapping[concept][str(label_index)]
            if block.max() <= confidence_thresholds["concept"][concept]:
                flags.append({"code": "low_concept_confidence", "concept": concept})
            concepts[concept] = {
                "predicted_label": label,
                "max_probability": float(block.max()),
                "confidence_threshold": confidence_thresholds["concept"][concept],
                "confidence_status": (
                    "LOW_HEURISTIC_CONFIDENCE"
                    if block.max() <= confidence_thresholds["concept"][concept]
                    else "ABOVE_TRAINING_REFERENCE"
                ),
                "probabilities": {
                    concept_mapping[concept][str(i)]: float(block[i])
                    for i in range(len(block))
                },
                "training_support_for_predicted_category": concept_support[concept][label],
                "validation_truth": (
                    concept_mapping[concept][str(int(valid_targets[row_index, system.CONCEPTS.index(concept)]))]
                    if valid_targets[row_index, system.CONCEPTS.index(concept)] >= 0
                    else None
                ),
            }
        for model_name, predicted_class in (
            ("cbm", system.CLASS_NAMES[cbm_id]),
            ("auditor", system.CLASS_NAMES[auditor_id]),
        ):
            relevant = {system.CLASS_NAMES[int(valid_labels[row_index])], predicted_class}
            if model_name == "auditor":
                relevant = {system.CLASS_NAMES[int(valid_labels[row_index])], predicted_class}
            weak = sorted(name for name in relevant if validation_weaknesses[model_name].get(name, 1.0) < 0.50)
            if weak:
                flags.append(
                    {
                        "code": f"known_{model_name}_validation_class_weakness",
                        "classes": weak,
                    }
                )
        review_flags.append(
            any(
                flag["code"]
                in {
                    "model_disagreement",
                    "low_cbm_confidence",
                    "low_auditor_confidence",
                    "low_concept_confidence",
                }
                for flag in flags
            )
        )
        validation_records.append(
            {
                "case_id": f"metadata_row_{int(row['metadata_index'])}",
                "metadata_index": int(row["metadata_index"]),
                "case_num": int(row["case_num"]),
                "true_diagnosis": system.CLASS_NAMES[int(valid_labels[row_index])],
                "cbm": {
                    "predicted_class": system.CLASS_NAMES[cbm_id],
                    "probabilities": dict(zip(system.CLASS_NAMES, cbm_valid[row_index].tolist())),
                },
                "independent_auditor": {
                    "predicted_class": system.CLASS_NAMES[auditor_id],
                    "probabilities": dict(zip(system.CLASS_NAMES, auditor_valid[row_index].tolist())),
                },
                "baseline_comparator": {
                    "predicted_class": system.CLASS_NAMES[int(baseline_valid[row_index].argmax())],
                    "probabilities": dict(zip(system.CLASS_NAMES, baseline_valid[row_index].tolist())),
                },
                "agreement": {
                    "cbm_and_auditor_agree": cbm_id == auditor_id,
                    "cbm_correct": cbm_id == int(valid_labels[row_index]),
                    "auditor_correct": auditor_id == int(valid_labels[row_index]),
                },
                "concepts": concepts,
                "flags": flags,
            }
        )
    audit_error_metrics = system.summarize_disagreement_detection(
        valid_labels,
        cbm_valid.argmax(axis=1),
        auditor_valid.argmax(axis=1),
        review_flags=np.asarray(review_flags, dtype=bool),
    )

    fold_variation = {}
    offset = 0
    for concept in system.CONCEPTS:
        width = dimensions[concept]
        blocks = validation_fold_features[:, :, offset : offset + width]
        fold_variation[concept] = {
            "mean_probability_standard_deviation_across_folds": float(
                blocks.std(axis=0).mean()
            ),
            "mean_case_maximum_probability_range_across_folds": float(
                blocks.max(axis=2).std(axis=0).mean()
            ),
            "fold_feature_argmax_agreement_rate": float(
                np.mean(
                    [
                        np.mean(
                            np.argmax(blocks[fold], axis=1)
                            == np.argmax(blocks[(fold + 1) % FOLD_COUNT], axis=1)
                        )
                        for fold in range(FOLD_COUNT)
                    ]
                )
            ),
        }
        offset += width
    old_feature_audit = json.loads(
        (
            PROJECT_ROOT
            / "outputs"
            / "oof_inference_audit"
            / "audit_report.json"
        ).read_text(encoding="utf-8")
    )

    report = {
        "status": "cross-fitted fold-ensemble validation; exploratory and selection-conditioned",
        "protocol": {
            "train_cases": len(train_frame),
            "validation_cases": len(valid_frame),
            "test_data_accessed": False,
            "diagnosis_classes": system.CLASS_NAMES,
            "concept_order": system.CONCEPTS,
            "concept_dimensions": dimensions,
            "preprocessing": {
                "resize": [system.IMAGE_SIZE, system.IMAGE_SIZE],
                "normalization_mean": system.IMAGE_MEAN,
                "normalization_std": system.IMAGE_STD,
            },
            "training_feature_provenance": (
                "Each training case has one OOF concept feature vector from its "
                "assigned case-grouped fold model, which was trained without that case."
            ),
            "deployment_feature_provenance": (
                "Apply each of the five fold concept models to the input, pass each "
                "resulting 19D vector through the same diagnosis head, and average the "
                "five five-class probability vectors. No ground-truth concepts are used."
            ),
            "compatibility_assessment": {
                "single_full_training_checkpoint_oof_vs_selected_feature_mae": old_feature_audit[
                    "overall_mean_absolute_probability_difference"
                ],
                "single_full_training_checkpoint_oof_vs_selected_feature_rmse": old_feature_audit[
                    "overall_root_mean_squared_probability_difference"
                ],
                "single_full_training_checkpoint_oof_vs_selected_argmax_agreement": old_feature_audit[
                    "overall_argmax_agreement_rate_across_concept_heads"
                ],
                "new_deployment_uses_oof_fold_checkpoint_family": True,
                "validation_cases_excluded_from_all_fold_concept_training": True,
                "validation_fold_feature_variation": fold_variation,
                "note": (
                    "The original OOF/full-training-checkpoint mismatch is not used for "
                    "this deployment path. OOF training features come from the same "
                    "saved fold checkpoints used as inference branches. Training uses "
                    "one held-out branch per case; deployment averages branch diagnosis "
                    "probabilities. Fold variation and validation cohort shift remain "
                    "measurable limitations."
                ),
            },
            "case_grouping": {
                "grouping_column": grouping_column,
                "patient_identifier_available": bool(patient_columns),
                "train_validation_group_overlap": 0,
                "paired_clinic_and_dermoscopic_images": (
                    "Kept within one metadata case group; only the derm column is "
                    "resolved for model inputs."
                ),
                "limitation": (
                    "No patient identifier was available; case-level rather than "
                    "patient-level independence is established."
                ),
            },
            "validation_selection": (
                "Diagnosis-head epoch selected on validation macro-F1. The source "
                "concept predictor epoch basis and other frozen checkpoints were also "
                "validation-selected. Results are selection-conditioned."
            ),
            "training_features_are_in_sample": False,
        },
        "diagnosis_validation_metrics": {
            "cross_fitted_fold_ensemble_cbm_v2": cbm_metrics,
            "feature_aligned_cbm_v1": old_report["diagnosis_validation_metrics"][
                "feature_aligned_cbm_v1"
            ],
            "image_only_resnet18_baseline": baseline_metrics,
            "independent_efficientnet_b0_auditor": auditor_metrics,
        },
        "concept_validation_metrics": concept_report,
        "auditor_comparison": {
            "validation_case_count": len(valid_labels),
            "cbm_auditor_agreement_rate": float(
                np.mean(cbm_valid.argmax(1) == auditor_valid.argmax(1))
            ),
            "cbm_auditor_disagreement_count": int(
                np.sum(cbm_valid.argmax(1) != auditor_valid.argmax(1))
            ),
            "cbm_and_auditor_both_correct_count": int(
                np.sum(
                    (cbm_valid.argmax(1) == valid_labels)
                    & (auditor_valid.argmax(1) == valid_labels)
                )
            ),
            "cbm_and_auditor_both_wrong_count": int(
                np.sum(
                    (cbm_valid.argmax(1) != valid_labels)
                    & (auditor_valid.argmax(1) != valid_labels)
                )
            ),
            "validation_class_recall_below_0_50": weakness_list,
            "disagreement_error_detection": audit_error_metrics,
            "limitations": [
                "Auditor agreement is not proof of correctness.",
                "Validation results are selection-conditioned.",
                "The auditor shares training data and labels and is not ground truth.",
            ],
        },
        "confidence_thresholds": confidence_thresholds,
        "stability_thresholds": stability_thresholds,
        "intervention_sensitivity_thresholds": {
            concept: {
                "high_sensitivity_threshold": intervention_thresholds[concept],
                "derivation": "95th percentile of training OOF concept-block replacement effects.",
            }
            for concept in system.CONCEPTS
        },
        "baseline_vs_cbm_comparison": {
            "validation_cohort_match": True,
            "accuracy_difference_cbm_minus_baseline": (
                cbm_metrics["accuracy"] - baseline_metrics["accuracy"]
            ),
            "macro_f1_difference_cbm_minus_baseline": (
                cbm_metrics["macro_f1"] - baseline_metrics["macro_f1"]
            ),
            "interpretation": (
                "Same validation cases and labels. Differences do not establish "
                "superiority or clinical utility."
            ),
        },
        "run_metadata": {
            "selected_head_epoch": int(head_checkpoint["selected_epoch"]),
            "best_validation_macro_f1": float(head_checkpoint["best_validation_macro_f1"]),
            "concept_fold_count": FOLD_COUNT,
            "concept_epochs_per_fold": CONCEPT_EPOCHS,
            "seed": SEED,
            "device": str(device),
        },
    }

    config = {
        "run_id": run_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "device": str(device),
        "deployment_mode": "cross_fitted_fold_ensemble",
        "fold_count": FOLD_COUNT,
        "fold_grouping_column": grouping_column,
        "fold_assignment_seed": SEED,
        "fold_epochs": CONCEPT_EPOCHS,
        "class_mappings": {
            "diagnosis": {str(i): name for i, name in enumerate(system.CLASS_NAMES)},
            "concepts": concept_mapping,
        },
        "concept_order": system.CONCEPTS,
        "diagnosis_order": system.CLASS_NAMES,
        "training_metadata_indices": train_frame["metadata_index"].astype(int).tolist(),
        "validation_metadata_indices": valid_frame["metadata_index"].astype(int).tolist(),
        "checkpoint_selection": "validation macro-F1 for diagnosis head",
        "checkpoints": frozen_checkpoints,
        "concept_fold_checkpoints": [
            {
                "path": str(Path("concept_folds") / f"concept_fold_{record['fold']}.pth"),
                "sha256": record["checkpoint_sha256"],
                "fold": record["fold"],
                "seed": record["seed"],
                "epochs": record["epochs"],
            }
            for record in fold_records
        ],
        "historical_test_data_accessed": False,
        "source_concept_checkpoint_epoch_basis": CONCEPT_EPOCHS,
        "source_concept_checkpoint_hash": frozen_checkpoints["concept_predictor"]["sha256"],
        "fold_logs": [str(Path("concept_folds") / f"fold_{i}_log.json") for i in range(1, FOLD_COUNT + 1)],
    }
    (run_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (run_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (run_dir / "validation_audit_records.json").write_text(
        json.dumps(validation_records, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "metadata_index": train_frame["metadata_index"].to_numpy(dtype=np.int64),
            "case_num": train_frame["case_num"].to_numpy(dtype=np.int64),
            "diagnosis": [system.CLASS_NAMES[int(label)] for label in train_labels],
            "fold": oof_fold_assignments,
            "oof_assignment_count": np.ones(len(train_frame), dtype=np.int8),
            "derm_image_path": train_frame["resolved_image_path"].astype(str),
        }
    ).to_csv(run_dir / "fold_assignments.csv", index=False)
    pd.DataFrame(
        {
            "metadata_index": train_frame["metadata_index"].to_numpy(dtype=np.int64),
            "case_num": train_frame["case_num"].to_numpy(dtype=np.int64),
            "diagnosis": [system.CLASS_NAMES[int(label)] for label in train_labels],
            "fold": oof_fold_assignments,
            "derm_image_path": train_frame["resolved_image_path"].astype(str),
        }
    ).to_csv(run_dir / "training_case_manifest.csv", index=False)
    validation_table = pd.DataFrame(
        {
            "case_id": [record["case_id"] for record in validation_records],
            "true_diagnosis": [record["true_diagnosis"] for record in validation_records],
            "cbm_prediction": [record["cbm"]["predicted_class"] for record in validation_records],
            "auditor_prediction": [record["independent_auditor"]["predicted_class"] for record in validation_records],
            "baseline_prediction": [record["baseline_comparator"]["predicted_class"] for record in validation_records],
            "cbm_auditor_agree": [record["agreement"]["cbm_and_auditor_agree"] for record in validation_records],
            "review_flagged": [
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
                for record in validation_records
            ],
            "review_flag_codes": [
                json.dumps([flag["code"] for flag in record["flags"]])
                for record in validation_records
            ],
        }
    )
    for model_key, record_key in (
        ("cbm", "cbm"),
        ("auditor", "independent_auditor"),
        ("baseline", "baseline_comparator"),
    ):
        for class_name in system.CLASS_NAMES:
            validation_table[f"{model_key}_probability_{class_name}"] = [
                record[record_key]["probabilities"][class_name]
                for record in validation_records
            ]
    validation_table.to_csv(run_dir / "validation_predictions_and_flags.csv", index=False)
    np.savez_compressed(
        run_dir / "train_validation_features.npz",
        features=oof_features,
        train_features=oof_features,
        valid_features=validation_features,
        valid_fold_features=validation_fold_features,
        train_labels=train_labels,
        valid_labels=valid_labels,
        train_metadata_indices=expected_train_indices,
        valid_metadata_indices=expected_valid_indices,
        train_concept_targets=oof_targets,
        valid_concept_targets=valid_targets,
        concepts=np.asarray(system.CONCEPTS),
        fold_assignments=oof_fold_assignments,
        train_augmented_features=oof_augmented,
    )
    pd.DataFrame(head_history).to_csv(run_dir / "training_history.csv", index=False)
    print(f"Saved cross-fitted run: {run_dir}")
    print(
        json.dumps(
            {
                "primary_cbm_accuracy": cbm_metrics["accuracy"],
                "primary_cbm_macro_f1": cbm_metrics["macro_f1"],
                "baseline_accuracy": baseline_metrics["accuracy"],
                "baseline_macro_f1": baseline_metrics["macro_f1"],
                "auditor_accuracy": auditor_metrics["accuracy"],
                "auditor_macro_f1": auditor_metrics["macro_f1"],
                "selected_epoch": head_checkpoint["selected_epoch"],
                "disagreement_error_detection": audit_error_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
