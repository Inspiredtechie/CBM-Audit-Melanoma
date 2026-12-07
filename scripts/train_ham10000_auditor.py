from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from independent_auditor.dataset import (
    CLASS_NAMES,
    Ham10000Dataset,
    validate_manifest,
)
from independent_auditor.models import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "outputs" / "ham10000_dataset_audit" / "ham10000_split_manifest.csv"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "independent_auditor_phase3"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def melanoma_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    mel_id = CLASS_NAMES.index("mel")
    binary_true = labels == mel_id
    binary_pred = predictions == mel_id
    tp = int(np.sum(binary_true & binary_pred))
    fn = int(np.sum(binary_true & ~binary_pred))
    fp = int(np.sum(~binary_true & binary_pred))
    tn = int(np.sum(~binary_true & ~binary_pred))
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "melanoma_sensitivity": float(sensitivity),
        "melanoma_specificity": float(specificity),
        "melanoma_tp": tp,
        "melanoma_fn": fn,
        "melanoma_fp": fp,
        "melanoma_tn": tn,
    }


def evaluate(model, loader, criterion, device):
    model.eval()
    all_labels = []
    all_predictions = []
    all_probabilities = []
    total_loss = 0.0
    with torch.inference_mode():
        for inputs, labels, _ in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * inputs.shape[0]
            probabilities = torch.softmax(logits, dim=1)
            all_probabilities.append(probabilities.cpu().numpy())
            all_predictions.append(probabilities.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    labels_array = np.concatenate(all_labels)
    predictions_array = np.concatenate(all_predictions)
    probabilities_array = np.concatenate(all_probabilities)
    report = classification_report(
        labels_array,
        predictions_array,
        labels=list(range(7)),
        target_names=list(CLASS_NAMES),
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "loss": total_loss / len(labels_array),
        "accuracy": float((labels_array == predictions_array).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels_array, predictions_array)),
        "macro_f1": float(f1_score(labels_array, predictions_array, average="macro")),
        "weighted_f1": float(f1_score(labels_array, predictions_array, average="weighted")),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(labels_array, predictions_array, labels=list(range(7))).tolist(),
    }
    metrics.update(melanoma_metrics(labels_array, predictions_array))
    return metrics, labels_array, predictions_array, probabilities_array


def freeze_backbone(model, architecture: str) -> None:
    if architecture == "resnet50":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
    elif architecture == "efficientnet_b0":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True


def train(args):
    seed_everything(args.seed)
    selected, audit = validate_manifest(args.manifest, ("train", "validation"))
    train_dataset = Ham10000Dataset(selected, "train", training=True)
    valid_dataset = Ham10000Dataset(selected, "validation", training=False)

    class_counts = np.bincount(
        train_dataset.frame["label_id"].to_numpy(dtype=np.int64),
        minlength=7,
    )
    weights = class_counts.sum() / (7.0 * np.maximum(class_counts, 1))

    run_id = f"{args.architecture}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_seed{args.seed}"
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    model = build_model(args.architecture, pretrained=True, num_classes=7)
    device = torch.device(args.device)
    model.to(device)

    if args.freeze_epochs > 0:
        freeze_backbone(model, args.architecture)

    if args.weighted_sampling:
        sample_weights = torch.as_tensor(
            [weights[int(label)] for label in train_dataset.frame["label_id"]],
            dtype=torch.double,
        )
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    if args.loss == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.lr_patience
    )

    history = []
    best_macro_f1 = -1.0
    best_state = None
    best_metrics = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1 and args.freeze_epochs > 0:
            for parameter in model.parameters():
                parameter.requires_grad = True

        model.train()
        train_loss = 0.0
        sample_count = 0
        for inputs, labels, _ in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss += float(loss.item()) * inputs.shape[0]
            sample_count += inputs.shape[0]

        metrics, _, _, _ = evaluate(model, valid_loader, criterion, device)
        scheduler.step(metrics["macro_f1"])
        record = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss / sample_count,
            **metrics,
        }
        history.append(record)
        improved = metrics["macro_f1"] > best_macro_f1
        if improved:
            best_macro_f1 = metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = copy.deepcopy(metrics)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        print(
            f"epoch={epoch} train_loss={record['train_loss']:.5f} "
            f"val_loss={metrics['loss']:.5f} val_macro_f1={metrics['macro_f1']:.5f} "
            f"balanced_acc={metrics['balanced_accuracy']:.5f}"
        )
        if epochs_without_improvement >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    best_checkpoint = run_dir / "best_checkpoint.pth"
    torch.save({
        "model_state_dict": best_state,
        "config": {
            "run_id": run_id,
            "architecture": args.architecture,
            "pretrained": True,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "loss": args.loss,
            "weighted_sampling": args.weighted_sampling,
            "freeze_epochs": args.freeze_epochs,
            "image_size": 224,
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
            "class_names": list(CLASS_NAMES),
        },
        "best_validation_metrics": best_metrics,
    }, best_checkpoint)

    final_checkpoint = run_dir / "final_checkpoint.pth"
    torch.save({
        "model_state_dict": copy.deepcopy(model.state_dict()),
        "config": {
            "run_id": run_id,
            "architecture": args.architecture,
            "seed": args.seed,
            "class_names": list(CLASS_NAMES),
        },
    }, final_checkpoint)

    with (run_dir / "training_history.json").open("w", encoding="utf-8") as output:
        json.dump(history, output, indent=2)
    metadata = {
        "run_id": run_id,
        "architecture": args.architecture,
        "dataset_audit": audit,
        "class_counts_training": {
            name: int(class_counts[index]) for index, name in enumerate(CLASS_NAMES)
        },
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": getattr(__import__("torchvision"), "__version__", "unknown"),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "best_checkpoint": str(best_checkpoint),
        "final_checkpoint": str(final_checkpoint),
        "test_partition_loaded": False,
    }
    with (run_dir / "run_metadata.json").open("w", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2)
    print(f"run_dir={run_dir}")
    print(f"best_macro_f1={best_macro_f1:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=["resnet50", "efficientnet_b0", "convnext_tiny"], default="efficientnet_b0")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--weighted-sampling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loss", choices=["weighted_ce", "ce"], default="weighted_ce")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
