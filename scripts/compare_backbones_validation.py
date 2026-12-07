from pathlib import Path
import random
import time
import json

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import accuracy_score, f1_score, classification_report

# ============================================================
# Controlled image-only backbone comparison.
# Validation only: this script NEVER loads/evaluates the test set.
# It does not overwrite the existing outputs\baseline checkpoint.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT.parent / "Datasets" / "Derm7pt"
METADATA_FILE = PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "backbone_comparison"

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16
MAX_EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0  # Safe on Windows
PATIENCE = 6

CLASS_NAMES = ["BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"]
EXPECTED_SIZES = {"train": 413, "valid": 203}
SPLIT_FILES = {
    "train": DATA_ROOT / "meta" / "train_indexes.csv",
    "valid": DATA_ROOT / "meta" / "valid_indexes.csv",
}
ARCHITECTURES = ["resnet18", "resnet50", "efficientnet_b0", "densenet121"]

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class Derm7ptDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(str(row["image_path"])) as source:
            image = source.convert("RGB")
        return self.transform(image), int(row["diagnosis_id"])

def build_model(architecture, num_classes):
    if architecture == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif architecture == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    return model

def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss, total_count = 0.0, 0
    labels_all, preds_all = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        count = labels.size(0)
        total_loss += loss.item() * count
        total_count += count
        labels_all.extend(labels.detach().cpu().tolist())
        preds_all.extend(logits.argmax(1).detach().cpu().tolist())

    return {
        "loss": total_loss / max(total_count, 1),
        "accuracy": accuracy_score(labels_all, preds_all),
        "macro_f1": f1_score(
            labels_all, preds_all,
            labels=list(range(len(CLASS_NAMES))),
            average="macro", zero_division=0
        ),
        "labels": labels_all,
        "predictions": preds_all,
    }

def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("DERM7PT BACKBONE COMPARISON — VALIDATION ONLY")
    print("=" * 72)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    print("Output:", OUTPUT_ROOT)

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(f"Verified metadata not found: {METADATA_FILE}")
    split_indices = {}
    for split_name, split_file in SPLIT_FILES.items():
        if not split_file.is_file():
            raise FileNotFoundError(split_file)
        table = pd.read_csv(split_file)
        indices = table.iloc[:, 0].astype(int).tolist()
        if len(indices) != EXPECTED_SIZES[split_name]:
            raise ValueError(f"{split_name}: expected {EXPECTED_SIZES[split_name]}, found {len(indices)}")
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate indices in {split_name} split.")
        if min(indices) < 0:
            raise ValueError(f"Negative index in {split_name} split.")
        split_indices[split_name] = indices

    selected_indices = set().union(*split_indices.values())
    meta = pd.read_csv(
        METADATA_FILE,
        skiprows=lambda row_number: (
            row_number > 0 and row_number - 1 not in selected_indices
        ),
    )
    if len(meta) != len(selected_indices):
        raise ValueError(
            "Selected train/validation indices do not resolve to unique metadata rows."
        )
    meta.index = sorted(selected_indices)

    required = {"image_path", "diagnosis_5class", "diagnosis_id"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {sorted(missing)}")
    if not meta["diagnosis_5class"].isin(CLASS_NAMES).all():
        raise ValueError("Unexpected diagnosis label found in train/validation metadata.")
    expected_ids = meta["diagnosis_5class"].map(
        {name: i for i, name in enumerate(CLASS_NAMES)}
    )
    if not np.array_equal(
        meta["diagnosis_id"].astype(int).to_numpy(), expected_ids.astype(int).to_numpy()
    ):
        raise ValueError("diagnosis_id does not match CLASS_NAMES order.")
    missing_images = [
        p for p in meta["image_path"].astype(str) if not Path(p).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} train/validation image paths missing; "
            f"examples: {missing_images[:5]}"
        )
    splits = {
        split_name: meta.loc[indices].copy()
        for split_name, indices in split_indices.items()
    }

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = Derm7ptDataset(splits["train"], train_transform)
    valid_ds = Derm7ptDataset(splits["valid"], eval_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    train_counts = splits["train"]["diagnosis_id"].value_counts().reindex(
        range(len(CLASS_NAMES)), fill_value=0
    ).sort_index()
    if (train_counts == 0).any():
        raise ValueError("At least one class is missing from training data.")
    class_weights = len(splits["train"]) / (len(CLASS_NAMES) * train_counts.to_numpy(dtype=float))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    print("\nTrain class counts:", dict(zip(CLASS_NAMES, train_counts.tolist())))
    print("Validation cases:", len(splits["valid"]))
    print("Architectures:", ", ".join(ARCHITECTURES))
    print("No test metrics will be computed.\n")

    summary_rows = []
    for architecture in ARCHITECTURES:
        print("\n" + "#" * 72)
        print("STARTING:", architecture)
        print("#" * 72)
        seed_everything(SEED)  # Same seed for each architecture.
        run_dir = OUTPUT_ROOT / architecture
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = run_dir / f"best_{architecture}_validation.pth"
        history_path = run_dir / "training_history.csv"
        if checkpoint_path.exists():
            print("Existing experiment checkpoint detected; skipping to avoid overwrite:")
            print(checkpoint_path)
            # If a prior run has a summary file, recover its best score.
            prior_history = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
            if not prior_history.empty:
                best_row = prior_history.loc[prior_history["valid_macro_f1"].idxmax()]
                summary_rows.append({
                    "architecture": architecture,
                    "best_epoch": int(best_row["epoch"]),
                    "best_valid_macro_f1": float(best_row["valid_macro_f1"]),
                    "best_valid_accuracy": float(best_row["valid_accuracy"]),
                    "checkpoint": str(checkpoint_path),
                    "status": "recovered_existing_run",
                })
            else:
                print("No training history found; remove/rename this experiment folder only if you intend to rerun it.")
            continue

        model = build_model(architecture, len(CLASS_NAMES)).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

        best_valid_f1 = -1.0
        best_valid_accuracy = 0.0
        best_epoch = 0
        epochs_without_improvement = 0
        history = []
        start_time = time.time()

        for epoch in range(1, MAX_EPOCHS + 1):
            train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, True)
            valid_metrics = run_epoch(model, valid_loader, criterion, optimizer, device, False)
            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "valid_loss": valid_metrics["loss"],
                "valid_accuracy": valid_metrics["accuracy"],
                "valid_macro_f1": valid_metrics["macro_f1"],
            }
            history.append(record)
            pd.DataFrame(history).to_csv(history_path, index=False)

            print(
                f"{architecture} | Epoch {epoch:02d}/{MAX_EPOCHS} | "
                f"train loss={record['train_loss']:.4f} | "
                f"valid loss={record['valid_loss']:.4f} | "
                f"valid acc={record['valid_accuracy']:.4f} | "
                f"valid macro-F1={record['valid_macro_f1']:.4f}"
            )

            if valid_metrics["macro_f1"] > best_valid_f1:
                best_valid_f1 = valid_metrics["macro_f1"]
                best_valid_accuracy = valid_metrics["accuracy"]
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save({
                    "architecture": architecture,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "class_weights": class_weights.tolist(),
                    "seed": SEED,
                    "image_size": IMAGE_SIZE,
                    "best_valid_macro_f1": best_valid_f1,
                }, checkpoint_path)
                # Save validation report for the selected checkpoint's epoch.
                report = classification_report(
                    valid_metrics["labels"],
                    valid_metrics["predictions"],
                    labels=list(range(len(CLASS_NAMES))),
                    target_names=CLASS_NAMES,
                    output_dict=True,
                    zero_division=0,
                )
                with open(run_dir / "best_epoch_validation_report.json", "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2)
                print("  -> Saved best validation checkpoint")
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:
                print(f"Early stopping: no validation macro-F1 improvement for {PATIENCE} epochs.")
                break

        elapsed = time.time() - start_time
        summary_rows.append({
            "architecture": architecture,
            "best_epoch": best_epoch,
            "best_valid_macro_f1": best_valid_f1,
            "best_valid_accuracy": best_valid_accuracy,
            "checkpoint": str(checkpoint_path),
            "elapsed_minutes": round(elapsed / 60, 2),
            "status": "completed",
        })
        pd.DataFrame(summary_rows).to_csv(OUTPUT_ROOT / "comparison_summary.csv", index=False)
        print(f"Finished {architecture}; best validation macro-F1={best_valid_f1:.4f}")

    if summary_rows:
        summary = pd.DataFrame(summary_rows).sort_values("best_valid_macro_f1", ascending=False)
        summary.to_csv(OUTPUT_ROOT / "comparison_summary.csv", index=False)
        print("\n" + "=" * 72)
        print("VALIDATION-ONLY COMPARISON SUMMARY")
        print("=" * 72)
        print(summary[["architecture", "best_epoch", "best_valid_macro_f1", "best_valid_accuracy", "status"]].to_string(index=False))
        print("\nSaved:", OUTPUT_ROOT / "comparison_summary.csv")
    else:
        print("No completed/recovered runs were found.")

if __name__ == "__main__":
    main()
