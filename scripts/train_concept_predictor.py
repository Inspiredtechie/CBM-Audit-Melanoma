from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 7
NUM_WORKERS = 0                 # Safe default for Windows
IMAGE_SIZE = 224
WEIGHT_DECAY = 1e-4

BACKBONE_LR = 1e-5
HEAD_LR = 1e-3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT.parent / "Datasets" / "Derm7pt"

METADATA_PATH = (
    PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "concept_predictor"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_FILES = {
    "train": DATASET_ROOT / "meta" / "train_indexes.csv",
    "valid": DATASET_ROOT / "meta" / "valid_indexes.csv",
    "test": DATASET_ROOT / "meta" / "test_indexes.csv",
}

CONCEPTS = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility without forcing deterministic CUDA kernels.
    torch.backends.cudnn.benchmark = True


set_seed()

print(f"Device: {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("GPU unavailable; training will use the CPU.")


# ============================================================
# 3. LOAD VERIFIED METADATA
# ============================================================

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_PATH}"
    )

metadata = pd.read_csv(METADATA_PATH)

print(f"Metadata rows: {len(metadata)}")
print(f"Metadata columns: {metadata.columns.tolist()}")

required_columns = ["derm"]

for concept in CONCEPTS:
    required_columns.extend([
        f"{concept}_grouped",
        f"{concept}_id",
    ])

missing_columns = [
    col for col in required_columns
    if col not in metadata.columns
]

# image_path is preferred when available; derm is the fallback.
if "image_path" not in metadata.columns and "derm" not in metadata.columns:
    missing_columns.append("image_path or derm")

if missing_columns:
    raise ValueError(
        f"Required metadata columns are missing: {missing_columns}"
    )


# ============================================================
# 4. VERIFY GROUPED LABELS AND CLASS IDS
# ============================================================

CLASS_NAMES = {}
NUM_CLASSES = {}

for concept in CONCEPTS:
    grouped_col = f"{concept}_grouped"
    id_col = f"{concept}_id"

    if metadata[grouped_col].isna().any():
        raise ValueError(
            f"Missing grouped labels in {grouped_col}"
        )

    if metadata[id_col].isna().any():
        raise ValueError(
            f"Missing class IDs in {id_col}"
        )

    metadata[id_col] = pd.to_numeric(
        metadata[id_col], errors="raise"
    ).astype(int)

    # Each grouped label must map to exactly one ID.
    label_id_pairs = metadata[
        [grouped_col, id_col]
    ].drop_duplicates()

    ids_per_label = label_id_pairs.groupby(
        grouped_col
    )[id_col].nunique()

    if (ids_per_label > 1).any():
        raise ValueError(
            f"{concept}: a grouped label maps to multiple IDs:\n"
            f"{ids_per_label[ids_per_label > 1]}"
        )

    labels_per_id = label_id_pairs.groupby(
        id_col
    )[grouped_col].nunique()

    if (labels_per_id > 1).any():
        raise ValueError(
            f"{concept}: an ID maps to multiple grouped labels:\n"
            f"{labels_per_id[labels_per_id > 1]}"
        )

    id_to_label = {
        int(row[id_col]): str(row[grouped_col])
        for _, row in label_id_pairs.iterrows()
    }

    expected_ids = list(range(len(id_to_label)))
    actual_ids = sorted(id_to_label.keys())

    if actual_ids != expected_ids:
        raise ValueError(
            f"{concept}: IDs must be contiguous from 0. "
            f"Found {actual_ids}. Check the verified metadata."
        )

    CLASS_NAMES[concept] = [
        id_to_label[i] for i in expected_ids
    ]
    NUM_CLASSES[concept] = len(expected_ids)

    print(f"\n{concept}")
    print(f"  Classes: {CLASS_NAMES[concept]}")
    print(f"  Number of classes: {NUM_CLASSES[concept]}")


# ============================================================
# 5. LOAD ORIGINAL TRAIN / VALIDATION / TEST SPLITS
# ============================================================

def read_split_indices(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {csv_path}"
        )

    values = pd.read_csv(
        csv_path, header=None
    ).iloc[:, 0]

    indices = pd.to_numeric(
        values, errors="coerce"
    ).dropna().astype(int).to_numpy()

    if len(indices) == 0:
        raise ValueError(
            f"No valid indices found in {csv_path}"
        )

    if len(np.unique(indices)) != len(indices):
        raise ValueError(
            f"Duplicate indices found in {csv_path}"
        )

    if indices.min() < 0 or indices.max() >= len(metadata):
        raise IndexError(
            f"Indices in {csv_path} are outside metadata bounds."
        )

    return indices


split_indices = {
    name: read_split_indices(path)
    for name, path in SPLIT_FILES.items()
}

# Prevent accidental overlap between splits.
for first_name, first_indices in split_indices.items():
    for second_name, second_indices in split_indices.items():
        if first_name >= second_name:
            continue

        overlap = set(first_indices).intersection(
            set(second_indices)
        )

        if overlap:
            raise ValueError(
                f"Split leakage: {first_name} and {second_name} "
                f"share {len(overlap)} metadata indices."
            )

splits = {
    name: metadata.iloc[indices].copy().reset_index(drop=True)
    for name, indices in split_indices.items()
}

print("\nSplit sizes:")
for name, frame in splits.items():
    print(f"  {name}: {len(frame)}")


# ============================================================
# 6. CHECK CLASS COVERAGE AND PRINT VERIFIED MAPPINGS
# ============================================================

for concept in CONCEPTS:
    grouped_col = f"{concept}_grouped"
    id_col = f"{concept}_id"

    train_ids = set(
        splits["train"][id_col].astype(int).unique()
    )

    for split_name, frame in splits.items():
        split_ids = set(frame[id_col].astype(int).unique())
        unseen_ids = split_ids - train_ids

        if unseen_ids:
            raise ValueError(
                f"{concept}: {split_name} contains class IDs "
                f"{sorted(unseen_ids)} absent from training. "
                "Inspect the split and metadata before training."
            )

    print(f"\nVerified mapping: {concept}")
    for class_id, label in enumerate(CLASS_NAMES[concept]):
        print(f"  {class_id}: {label}")

print("\nRegression-structure audit:")
for split_name, frame in splits.items():
    print(f"\n{split_name.upper()}")
    print(
        frame["regression_structures_grouped"]
        .value_counts(dropna=False)
        .to_string()
    )


# ============================================================
# 7. RESOLVE IMAGE PATHS
# ============================================================

def resolve_image_path(row):
    candidates = []

    # Prefer the previously verified image_path if present.
    if "image_path" in row.index and pd.notna(row["image_path"]):
        supplied = Path(str(row["image_path"]))
        candidates.append(supplied)

        if not supplied.is_absolute():
            candidates.extend([
                DATASET_ROOT / supplied,
                DATASET_ROOT / "images" / supplied,
            ])

    # Fallback to the original Derm7pt relative derm path.
    if "derm" in row.index and pd.notna(row["derm"]):
        supplied = Path(str(row["derm"]))
        candidates.append(supplied)

        if not supplied.is_absolute():
            candidates.extend([
                DATASET_ROOT / supplied,
                DATASET_ROOT / "images" / supplied,
            ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not resolve image path. "
        f"image_path={row.get('image_path', None)!r}, "
        f"derm={row.get('derm', None)!r}"
    )


for split_name, frame in splits.items():
    resolved_paths = []

    for _, row in frame.iterrows():
        resolved_paths.append(str(resolve_image_path(row)))

    frame["resolved_image_path"] = resolved_paths

    missing = [
        path for path in resolved_paths
        if not Path(path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{split_name}: {len(missing)} images are missing."
        )

    print(
        f"{split_name.upper()}: "
        f"{len(resolved_paths)} image paths resolved."
    )


# ============================================================
# 8. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# 9. DATASET
# ============================================================

class Derm7ptConceptDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]

        image_path = row["resolved_image_path"]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = self.transform(image)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load image: {image_path}"
            ) from exc

        labels = {}

        for concept in CONCEPTS:
            labels[concept] = torch.tensor(
                int(row[f"{concept}_id"]),
                dtype=torch.long,
            )

        return image, labels


datasets = {
    "train": Derm7ptConceptDataset(
        splits["train"], train_transform
    ),
    "valid": Derm7ptConceptDataset(
        splits["valid"], eval_transform
    ),
    "test": Derm7ptConceptDataset(
        splits["test"], eval_transform
    ),
}

loaders = {
    "train": DataLoader(
        datasets["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    ),
    "valid": DataLoader(
        datasets["valid"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    ),
    "test": DataLoader(
        datasets["test"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    ),
}


# ============================================================
# 10. SHARED RESNET-18 WITH SEVEN CONCEPT HEADS
# ============================================================

class SevenConceptResNet18(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # Uses ImageNet pretrained weights.
        backbone = models.resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone

        # Freeze the pretrained backbone initially.
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        # Fine-tune the last residual block.
        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True

        self.heads = nn.ModuleDict({
            concept: nn.Sequential(
                nn.Dropout(p=0.25),
                nn.Linear(feature_dim, num_classes[concept]),
            )
            for concept in CONCEPTS
        })

    def forward(self, images):
        features = self.backbone(images)

        return {
            concept: head(features)
            for concept, head in self.heads.items()
        }


model = SevenConceptResNet18(NUM_CLASSES).to(DEVICE)


# ============================================================
# 11. CLASS-WEIGHTED LOSS
# ============================================================

criterion = {}

for concept in CONCEPTS:
    id_col = f"{concept}_id"

    counts = (
        splits["train"][id_col]
        .astype(int)
        .value_counts()
        .reindex(
            range(NUM_CLASSES[concept]),
            fill_value=0,
        )
        .to_numpy(dtype=np.float64)
    )

    if np.any(counts == 0):
        raise ValueError(
            f"{concept} has a class with zero training examples."
        )

    # Inverse-square-root weighting reduces majority-class dominance.
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()

    criterion[concept] = nn.CrossEntropyLoss(
        weight=torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE,
        )
    )

    print(
        f"\nTraining counts for {concept}: "
        f"{counts.astype(int).tolist()}"
    )


# ============================================================
# 12. OPTIMIZER
# ============================================================

backbone_parameters = [
    parameter
    for parameter in model.backbone.parameters()
    if parameter.requires_grad
]

head_parameters = list(model.heads.parameters())

optimizer = torch.optim.AdamW(
    [
        {
            "params": backbone_parameters,
            "lr": BACKBONE_LR,
        },
        {
            "params": head_parameters,
            "lr": HEAD_LR,
        },
    ],
    weight_decay=WEIGHT_DECAY,
)


# ============================================================
# 13. TRAINING / EVALUATION FOR ONE EPOCH
# ============================================================

def run_epoch(loader, training):
    model.train(training)

    total_loss = 0.0
    total_examples = 0

    y_true = {concept: [] for concept in CONCEPTS}
    y_pred = {concept: [] for concept in CONCEPTS}

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, labels in loader:
            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            labels = {
                concept: labels[concept].to(
                    DEVICE,
                    non_blocking=True,
                )
                for concept in CONCEPTS
            }

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            losses = [
                criterion[concept](
                    logits[concept],
                    labels[concept],
                )
                for concept in CONCEPTS
            ]

            loss = torch.stack(losses).mean()

            if training:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

            for concept in CONCEPTS:
                predictions = logits[concept].argmax(dim=1)

                y_true[concept].extend(
                    labels[concept].detach().cpu().numpy().tolist()
                )
                y_pred[concept].extend(
                    predictions.detach().cpu().numpy().tolist()
                )

    metrics = {
        "loss": total_loss / max(total_examples, 1)
    }

    concept_f1_values = []
    concept_accuracy_values = []

    for concept in CONCEPTS:
        true_values = y_true[concept]
        predicted_values = y_pred[concept]

        macro_f1 = f1_score(
            true_values,
            predicted_values,
            labels=list(range(NUM_CLASSES[concept])),
            average="macro",
            zero_division=0,
        )

        accuracy = accuracy_score(
            true_values,
            predicted_values,
        )

        metrics[f"{concept}_macro_f1"] = float(macro_f1)
        metrics[f"{concept}_accuracy"] = float(accuracy)

        concept_f1_values.append(macro_f1)
        concept_accuracy_values.append(accuracy)

    metrics["mean_macro_f1"] = float(
        np.mean(concept_f1_values)
    )

    metrics["mean_accuracy"] = float(
        np.mean(concept_accuracy_values)
    )

    return metrics


# ============================================================
# 14. TRAIN AND SELECT BY VALIDATION MACRO-F1
# ============================================================

best_valid_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0

history = []

checkpoint_path = (
    OUTPUT_DIR / "best_concept_predictor.pth"
)

print("\nStarting seven-concept training...")

for epoch in range(1, EPOCHS + 1):
    train_metrics = run_epoch(
        loaders["train"],
        training=True,
    )

    valid_metrics = run_epoch(
        loaders["valid"],
        training=False,
    )

    record = {"epoch": epoch}

    record.update({
        f"train_{key}": value
        for key, value in train_metrics.items()
    })

    record.update({
        f"valid_{key}": value
        for key, value in valid_metrics.items()
    })

    history.append(record)

    print(
        f"\nEpoch {epoch:02d}/{EPOCHS}"
        f" | Train loss: {train_metrics['loss']:.4f}"
        f" | Valid loss: {valid_metrics['loss']:.4f}"
        f" | Train mean concept macro-F1: "
        f"{train_metrics['mean_macro_f1']:.4f}"
        f" | Valid mean concept macro-F1: "
        f"{valid_metrics['mean_macro_f1']:.4f}"
    )

    for concept in CONCEPTS:
        print(
            f"  {concept}: "
            f"valid macro-F1="
            f"{valid_metrics[f'{concept}_macro_f1']:.4f}, "
            f"valid accuracy="
            f"{valid_metrics[f'{concept}_accuracy']:.4f}"
        )

    current_valid_f1 = valid_metrics["mean_macro_f1"]

    if current_valid_f1 > best_valid_f1:
        best_valid_f1 = current_valid_f1
        best_epoch = epoch
        epochs_without_improvement = 0

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_valid_mean_macro_f1": best_valid_f1,
            "concepts": CONCEPTS,
            "class_names": CLASS_NAMES,
            "num_classes": NUM_CLASSES,
            "image_size": IMAGE_SIZE,
            "seed": SEED,
        }

        torch.save(checkpoint, checkpoint_path)

        print(f"  Saved best checkpoint: {checkpoint_path}")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(
            f"\nEarly stopping after {epoch} epochs. "
            f"Best epoch: {best_epoch}"
        )
        break


# ============================================================
# 15. SAVE TRAINING HISTORY AND CLASS MAPPING
# ============================================================

history_path = OUTPUT_DIR / "training_history.csv"

pd.DataFrame(history).to_csv(
    history_path,
    index=False,
)

mapping_path = OUTPUT_DIR / "concept_class_mapping.json"

with open(mapping_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            concept: {
                str(class_id): label
                for class_id, label in enumerate(
                    CLASS_NAMES[concept]
                )
            }
            for concept in CONCEPTS
        },
        file,
        indent=2,
        ensure_ascii=False,
    )

summary_path = OUTPUT_DIR / "best_validation_metrics.json"

best_record = next(
    record for record in history
    if record["epoch"] == best_epoch
)

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "best_epoch": best_epoch,
            "best_valid_mean_macro_f1": best_valid_f1,
            "validation_metrics": {
                key.removeprefix("valid_"): value
                for key, value in best_record.items()
                if key.startswith("valid_")
            },
            "class_names": CLASS_NAMES,
            "num_classes": NUM_CLASSES,
        },
        file,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# 16. FINAL TEST EVALUATION
# ============================================================
# Test is evaluated only after model selection is complete.
# Do not use test metrics to tune this model.

print("\nLoading best validation checkpoint...")

best_checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False,
)

model.load_state_dict(
    best_checkpoint["model_state_dict"]
)

test_metrics = run_epoch(
    loaders["test"],
    training=False,
)

print("\nFinal test metrics")
print("-------------------")

for key, value in test_metrics.items():
    print(f"{key}: {value:.4f}")

test_summary_path = OUTPUT_DIR / "test_metrics.json"

with open(test_summary_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "selected_epoch": best_epoch,
            "test_metrics": test_metrics,
            "note": (
                "Report these as test results for the selected "
                "checkpoint. Do not use this test split for tuning."
            ),
        },
        file,
        indent=2,
    )


# ============================================================
# 17. FINISHED
# ============================================================

print("\nTraining completed.")
print(f"Best epoch: {best_epoch}")
print(f"Best validation mean macro-F1: {best_valid_f1:.4f}")
print(f"Checkpoint: {checkpoint_path}")
print(f"Training history: {history_path}")
print(f"Class mapping: {mapping_path}")
print(f"Validation summary: {summary_path}")
print(f"Test summary: {test_summary_path}")
