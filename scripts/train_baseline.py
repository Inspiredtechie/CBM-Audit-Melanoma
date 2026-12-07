
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models, transforms

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT.parent / "Datasets" / "Derm7pt"

METADATA_FILE = PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baseline"

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16
MAX_EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0  # Safe default for Windows

CLASS_NAMES = [
    "BCC",
    "Nevus",
    "Melanoma",
    "Miscellaneous",
    "SK",
]

SPLIT_FILES = {
    "train": DATA_ROOT / "meta" / "train_indexes.csv",
    "valid": DATA_ROOT / "meta" / "valid_indexes.csv",
    "test": DATA_ROOT / "meta" / "test_indexes.csv",
}

EXPECTED_SIZES = {
    "train": 413,
    "valid": 203,
    "test": 395,
}

CONCEPT_COLUMNS = [
    "pigment_network_grouped",
    "streaks_grouped",
    "pigmentation_grouped",
    "regression_structures_grouped",
    "dots_and_globules_grouped",
    "blue_whitish_veil_grouped",
    "vascular_structures_grouped",
]


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("IMAGE-ONLY RESNET-18 BASELINE")
print("=" * 60)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2,
        ),
        "GB",
    )


# ============================================================
# 3. LOAD AND VALIDATE METADATA
# ============================================================

if not METADATA_FILE.is_file():
    raise FileNotFoundError(
        f"Verified metadata not found: {METADATA_FILE}"
    )

meta = pd.read_csv(METADATA_FILE)

required_columns = {
    "image_path",
    "diagnosis_5class",
    "diagnosis_id",
    *CONCEPT_COLUMNS,
}

missing_columns = required_columns - set(meta.columns)

if missing_columns:
    raise ValueError(
        f"Metadata is missing columns: {sorted(missing_columns)}"
    )

if len(meta) != 1011:
    raise ValueError(f"Expected 1011 cases; found {len(meta)}")

if meta["image_path"].isna().any():
    raise ValueError("Metadata contains empty image paths.")

if not meta["diagnosis_5class"].isin(CLASS_NAMES).all():
    raise ValueError("Unexpected diagnosis group in metadata.")

expected_ids = meta["diagnosis_5class"].map(
    {name: i for i, name in enumerate(CLASS_NAMES)}
)

if not np.array_equal(
    meta["diagnosis_id"].astype(int).to_numpy(),
    expected_ids.astype(int).to_numpy(),
):
    raise ValueError(
        "diagnosis_id does not match the required class order."
    )

# Confirm all concept annotations are populated.
for column in CONCEPT_COLUMNS:
    if meta[column].isna().any():
        raise ValueError(
            f"Missing annotations in {column}"
        )

# Confirm all image paths still exist.
missing_images = [
    str(p)
    for p in meta["image_path"]
    if not Path(str(p)).is_file()
]

if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} image files are missing. "
        f"Examples: {missing_images[:5]}"
    )

print("Metadata validated:", len(meta), "cases")
print("Images verified:", len(meta))


# ============================================================
# 4. LOAD ORIGINAL SPLITS
# ============================================================

splits = {}
all_indices = []

for split_name, split_file in SPLIT_FILES.items():
    if not split_file.is_file():
        raise FileNotFoundError(split_file)

    split_table = pd.read_csv(split_file)

    if split_table.empty:
        raise ValueError(f"{split_name} split is empty.")

    indices = split_table.iloc[:, 0].astype(int).tolist()

    if min(indices) < 0 or max(indices) >= len(meta):
        raise ValueError(
            f"Invalid metadata row index in {split_name}"
        )

    if len(indices) != len(set(indices)):
        raise ValueError(
            f"Duplicate indices within {split_name}"
        )

    if len(indices) != EXPECTED_SIZES[split_name]:
        raise ValueError(
            f"{split_name}: expected {EXPECTED_SIZES[split_name]}, "
            f"found {len(indices)}"
        )

    splits[split_name] = meta.iloc[indices].copy()
    all_indices.extend(indices)

if len(all_indices) != len(set(all_indices)):
    raise ValueError("Train/validation/test indices overlap.")

if set(all_indices) != set(range(len(meta))):
    raise ValueError(
        "The three splits do not cover all metadata rows."
    )

for name, frame in splits.items():
    print(f"\n{name.upper()}: {len(frame)} cases")
    print(
        frame["diagnosis_5class"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .to_dict()
    )


# ============================================================
# 5. IMAGE TRANSFORMS
# ============================================================

# ImageNet normalization for the pretrained ResNet-18.
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std),
])


# ============================================================
# 6. DATASET
# ============================================================

class Derm7ptDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.frame = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = str(row["image_path"])

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image = self.transform(image)
        label = int(row["diagnosis_id"])

        # Only the image and diagnosis are returned.
        # Clinical concepts are deliberately not model inputs.
        return image, label


train_dataset = Derm7ptDataset(
    splits["train"], train_transform
)
valid_dataset = Derm7ptDataset(
    splits["valid"], eval_transform
)
test_dataset = Derm7ptDataset(
    splits["test"], eval_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)

# Verify one batch before training.
sample_images, sample_labels = next(iter(train_loader))

print("\nBatch image shape:", tuple(sample_images.shape))
print("Batch label shape:", tuple(sample_labels.shape))
print("Batch label IDs:", sample_labels.tolist())

assert sample_images.shape[1:] == (3, IMAGE_SIZE, IMAGE_SIZE)


# ============================================================
# 7. MODEL AND CLASS-WEIGHTED LOSS
# ============================================================

# Downloads pretrained ImageNet weights on the first run if
# they are not already cached. Requires internet access.
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASS_NAMES),
)

model = model.to(DEVICE)

# Calculate class weights from TRAINING DATA ONLY.
train_counts = (
    splits["train"]["diagnosis_id"]
    .value_counts()
    .reindex(range(len(CLASS_NAMES)), fill_value=0)
    .sort_index()
)

if (train_counts == 0).any():
    raise ValueError(
        "At least one diagnosis class has no training examples."
    )

class_weights = len(splits["train"]) / (
    len(CLASS_NAMES) * train_counts.to_numpy(dtype=float)
)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE,
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

print("\nClass counts:", train_counts.to_dict())
print("Class weights:", class_weights.tolist())


# ============================================================
# 8. TRAINING AND EVALUATION HELPERS
# ============================================================

def run_epoch(loader, training):
    model.train(training)

    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_predictions = []

    for images, labels in loader:
        images = images.to(
            DEVICE,
            non_blocking=(DEVICE.type == "cuda"),
        )
        labels = labels.to(
            DEVICE,
            non_blocking=(DEVICE.type == "cuda"),
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predictions = logits.argmax(dim=1)

        all_labels.extend(labels.detach().cpu().tolist())
        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

    average_loss = total_loss / total_samples
    accuracy = accuracy_score(
        all_labels, all_predictions
    )
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0,
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


# ============================================================
# 9. TRAIN; SELECT CHECKPOINT USING VALIDATION ONLY
# ============================================================

best_valid_f1 = -1.0
best_epoch = None
history = []

checkpoint_path = OUTPUT_DIR / "best_resnet18_baseline.pth"

for epoch in range(1, MAX_EPOCHS + 1):
    train_metrics = run_epoch(train_loader, training=True)

    # Validation is used for model selection, never gradient updates.
    valid_metrics = run_epoch(valid_loader, training=False)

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

    print(
        f"\nEpoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train loss {train_metrics['loss']:.4f} | "
        f"Train acc {train_metrics['accuracy']:.4f} | "
        f"Train macro-F1 {train_metrics['macro_f1']:.4f} | "
        f"Valid loss {valid_metrics['loss']:.4f} | "
        f"Valid acc {valid_metrics['accuracy']:.4f} | "
        f"Valid macro-F1 {valid_metrics['macro_f1']:.4f}"
    )

    # Save the best checkpoint based on validation macro-F1.
    if valid_metrics["macro_f1"] > best_valid_f1:
        best_valid_f1 = valid_metrics["macro_f1"]
        best_epoch = epoch

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "class_weights": class_weights.tolist(),
                "seed": SEED,
                "image_size": IMAGE_SIZE,
                "best_valid_macro_f1": best_valid_f1,
            },
            checkpoint_path,
        )

        print("  -> Saved best validation checkpoint")

    # Keep an interim log if the run is interrupted.
    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False,
    )

print("\nTraining complete.")
print("Best epoch:", best_epoch)
print("Best validation macro-F1:", best_valid_f1)


# ============================================================
# 10. FINAL TEST EVALUATION — ONCE
# ============================================================

# Restore the selected checkpoint before touching test metrics.
checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

test_labels = []
test_predictions = []
test_loss_total = 0.0
test_samples = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        test_loss_total += loss.item() * batch_size
        test_samples += batch_size

        predictions = logits.argmax(dim=1)

        test_labels.extend(labels.cpu().tolist())
        test_predictions.extend(predictions.cpu().tolist())

test_results = {
    "selected_epoch": int(best_epoch),
    "best_validation_macro_f1": float(best_valid_f1),
    "test_loss": float(test_loss_total / test_samples),
    "test_accuracy": float(
        accuracy_score(test_labels, test_predictions)
    ),
    "test_macro_f1": float(
        f1_score(
            test_labels,
            test_predictions,
            labels=list(range(len(CLASS_NAMES))),
            average="macro",
            zero_division=0,
        )
    ),
}

report = classification_report(
    test_labels,
    test_predictions,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

cm = confusion_matrix(
    test_labels,
    test_predictions,
    labels=list(range(len(CLASS_NAMES))),
)

with open(OUTPUT_DIR / "test_metrics.json", "w") as f:
    json.dump(test_results, f, indent=2)

with open(
    OUTPUT_DIR / "test_classification_report.json", "w"
) as f:
    json.dump(report, f, indent=2)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
).to_csv(OUTPUT_DIR / "test_confusion_matrix.csv")

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)
print(json.dumps(test_results, indent=2))
print("\nPer-class test report:")
print(
    classification_report(
        test_labels,
        test_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)

print("\nConfusion matrix (rows=true, columns=predicted):")
print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES))

print("\nOutputs saved in:", OUTPUT_DIR)
