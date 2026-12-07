from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import KFold


SEED = 42
N_FOLDS = 5
BATCH_SIZE = 32
DIAGNOSIS_BATCH_SIZE = 32
OOF_CONCEPT_EPOCHS = 14
DIAGNOSIS_MAX_EPOCHS = 100
DIAGNOSIS_PATIENCE = 12
IMAGE_SIZE = 224
WEIGHT_DECAY = 1e-4
BACKBONE_LR = 1e-5
CONCEPT_HEAD_LR = 1e-3
DIAGNOSIS_LR = 1e-3
NUM_WORKERS = 0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT.parent / "Datasets" / "Derm7pt"
METADATA_PATH = PROJECT_ROOT / "outputs" / "derm7pt_verified_metadata.csv"
CONCEPT_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "concept_predictor"
    / "best_concept_predictor.pth"
)
CONCEPT_MAPPING_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "concept_predictor"
    / "concept_class_mapping.json"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cbm_diagnosis"
FOLD_LOG_DIR = OUTPUT_DIR / "fold_logs"

SPLIT_FILES = {
    "train": DATASET_ROOT / "meta" / "train_indexes.csv",
    "valid": DATASET_ROOT / "meta" / "valid_indexes.csv",
    "test": DATASET_ROOT / "meta" / "test_indexes.csv",
}
EXPECTED_SPLIT_SIZES = {"train": 413, "valid": 203, "test": 395}

CONCEPTS = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_image_path(row):
    candidates = []
    for column in ("image_path", "derm"):
        if column not in row.index or pd.isna(row[column]):
            continue
        supplied = Path(str(row[column]))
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
        "Could not resolve image path: "
        f"image_path={row.get('image_path', None)!r}, "
        f"derm={row.get('derm', None)!r}"
    )


def read_split_indices(path, expected_size):
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")

    values = pd.read_csv(path, header=None).iloc[:, 0]
    indices = pd.to_numeric(values, errors="coerce").dropna().astype(int)
    result = indices.to_numpy()

    if len(result) != expected_size:
        raise ValueError(
            f"{path.name}: expected {expected_size} indices, found {len(result)}"
        )
    if len(np.unique(result)) != len(result):
        raise ValueError(f"Duplicate metadata indices in {path}")

    return result


def derive_concept_mappings(metadata):
    class_names = {}
    num_classes = {}

    for concept in CONCEPTS:
        grouped_column = f"{concept}_grouped"
        id_column = f"{concept}_id"
        pairs = metadata[[grouped_column, id_column]].drop_duplicates()

        if pairs.isna().any().any():
            raise ValueError(f"Missing labels or IDs for {concept}")

        ids_per_label = pairs.groupby(grouped_column)[id_column].nunique()
        labels_per_id = pairs.groupby(id_column)[grouped_column].nunique()
        if (ids_per_label > 1).any() or (labels_per_id > 1).any():
            raise ValueError(f"Inconsistent verified mapping for {concept}")

        id_to_label = {
            int(row[id_column]): str(row[grouped_column])
            for _, row in pairs.iterrows()
        }
        expected_ids = list(range(len(id_to_label)))
        if sorted(id_to_label) != expected_ids:
            raise ValueError(
                f"{concept} IDs must be contiguous from zero; found {sorted(id_to_label)}"
            )

        class_names[concept] = [id_to_label[class_id] for class_id in expected_ids]
        num_classes[concept] = len(expected_ids)

    return class_names, num_classes


def derive_diagnosis_mapping(metadata):
    pairs = metadata[["diagnosis_id", "diagnosis_5class"]].drop_duplicates()
    if pairs.isna().any().any():
        raise ValueError("Missing verified diagnosis labels or IDs")

    ids_per_label = pairs.groupby("diagnosis_5class")["diagnosis_id"].nunique()
    labels_per_id = pairs.groupby("diagnosis_id")["diagnosis_5class"].nunique()
    if (ids_per_label > 1).any() or (labels_per_id > 1).any():
        raise ValueError("Diagnosis labels and IDs do not form a one-to-one mapping")

    id_to_name = {
        int(row["diagnosis_id"]): str(row["diagnosis_5class"])
        for _, row in pairs.iterrows()
    }
    if sorted(id_to_name) != list(range(len(id_to_name))) or len(id_to_name) != 5:
        raise ValueError(f"Expected five contiguous diagnosis IDs; found {id_to_name}")

    expected_ids = metadata["diagnosis_5class"].map(
        {name: class_id for class_id, name in id_to_name.items()}
    )
    actual_ids = pd.to_numeric(metadata["diagnosis_id"], errors="raise").astype(int)
    if not np.array_equal(expected_ids.to_numpy(), actual_ids.to_numpy()):
        raise ValueError("diagnosis_id disagrees with the verified class mapping")

    return id_to_name


def load_and_validate_project():
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Verified metadata not found: {METADATA_PATH}")
    if not CONCEPT_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Selected concept checkpoint not found: {CONCEPT_CHECKPOINT_PATH}"
        )
    if not CONCEPT_MAPPING_PATH.is_file():
        raise FileNotFoundError(
            f"Concept mapping artifact not found: {CONCEPT_MAPPING_PATH}"
        )

    metadata = pd.read_csv(METADATA_PATH)
    required_columns = ["image_path", "derm", "diagnosis_5class", "diagnosis_id"]
    for concept in CONCEPTS:
        required_columns.extend([f"{concept}_grouped", f"{concept}_id"])
    missing = sorted(set(required_columns) - set(metadata.columns))
    if missing:
        raise ValueError(f"Verified metadata is missing columns: {missing}")

    concept_class_names, concept_num_classes = derive_concept_mappings(metadata)
    diagnosis_mapping = derive_diagnosis_mapping(metadata)
    saved_concept_mapping = json.loads(CONCEPT_MAPPING_PATH.read_text(encoding="utf-8"))
    expected_concept_mapping = {
        concept: {
            str(class_id): label
            for class_id, label in enumerate(concept_class_names[concept])
        }
        for concept in CONCEPTS
    }
    if saved_concept_mapping != expected_concept_mapping:
        raise ValueError(
            "Metadata concept labels do not match concept_class_mapping.json"
        )

    metadata = metadata.copy()
    for concept in CONCEPTS:
        column = f"{concept}_id"
        metadata[column] = pd.to_numeric(metadata[column], errors="raise").astype(int)
        if not metadata[column].between(0, concept_num_classes[concept] - 1).all():
            raise ValueError(f"Invalid concept IDs in {column}")
    metadata["diagnosis_id"] = pd.to_numeric(
        metadata["diagnosis_id"], errors="raise"
    ).astype(int)

    split_indices = {
        name: read_split_indices(path, EXPECTED_SPLIT_SIZES[name])
        for name, path in SPLIT_FILES.items()
    }
    for first_name, first_indices in split_indices.items():
        for second_name, second_indices in split_indices.items():
            if first_name < second_name and set(first_indices) & set(second_indices):
                raise ValueError(f"Original {first_name}/{second_name} splits overlap")

    all_indices = np.concatenate(list(split_indices.values()))
    if len(metadata) != 1011 or set(all_indices) != set(range(len(metadata))):
        raise ValueError("Original splits no longer partition the 1,011 metadata rows")

    splits = {}
    for name, indices in split_indices.items():
        frame = metadata.iloc[indices].copy().reset_index(drop=True)
        frame["metadata_index"] = indices
        frame["resolved_image_path"] = [
            str(resolve_image_path(row)) for _, row in frame.iterrows()
        ]
        if not all(Path(path).is_file() for path in frame["resolved_image_path"]):
            raise FileNotFoundError(f"An image in the {name} split cannot be resolved")
        splits[name] = frame

    for concept in CONCEPTS:
        column = f"{concept}_id"
        if splits["train"][column].isna().any():
            raise ValueError(f"Missing training concept labels in {column}")
        train_ids = set(splits["train"][column].unique())
        for name, frame in splits.items():
            unseen = set(frame[column].unique()) - train_ids
            if unseen:
                raise ValueError(f"{name} has unseen {concept} classes: {sorted(unseen)}")

    checkpoint = torch.load(
        CONCEPT_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    required_checkpoint_keys = {
        "model_state_dict", "epoch", "concepts", "class_names", "num_classes"
    }
    missing_checkpoint_keys = required_checkpoint_keys - set(checkpoint)
    if missing_checkpoint_keys:
        raise ValueError(
            "Concept checkpoint is missing required fields: "
            f"{sorted(missing_checkpoint_keys)}"
        )
    if checkpoint["concepts"] != CONCEPTS:
        raise ValueError("Selected concept checkpoint concept order does not match")
    if checkpoint["class_names"] != concept_class_names:
        raise ValueError("Selected concept checkpoint class names do not match metadata")
    if checkpoint["num_classes"] != concept_num_classes:
        raise ValueError("Selected concept checkpoint output sizes do not match metadata")

    return (
        splits,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        checkpoint,
    )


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
            with Image.open(image_path) as source:
                image = self.transform(source.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Failed to load image: {image_path}") from exc

        labels = {
            concept: torch.tensor(int(row[f"{concept}_id"]), dtype=torch.long)
            for concept in CONCEPTS
        }
        return image, labels


class SevenConceptResNet18(nn.Module):
    """Architecture copied structurally from train_concept_predictor.py."""

    def __init__(self, num_classes, pretrained):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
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


class DiagnosisHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, output_dim),
        )

    def forward(self, concept_probabilities):
        if concept_probabilities.ndim != 2:
            raise ValueError("Diagnosis head expects a 2D concept-probability tensor")
        return self.network(concept_probabilities)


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


def check_finite(name, values):
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values found in {name}")


def concept_probabilities(model, loader, num_classes, expected_dim):
    model.eval()
    batches = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(DEVICE))
            blocks = [
                torch.softmax(logits[concept], dim=1)
                for concept in CONCEPTS
            ]
            probabilities = torch.cat(blocks, dim=1)
            if probabilities.shape[1] != expected_dim:
                raise ValueError(
                    f"Expected {expected_dim} concept probabilities, "
                    f"received {probabilities.shape[1]}"
                )
            if not torch.isfinite(probabilities).all():
                raise ValueError("Concept predictor produced NaN/Inf probabilities")
            for concept, block in zip(CONCEPTS, blocks):
                if block.shape[1] != num_classes[concept]:
                    raise ValueError(f"Incorrect output dimension for {concept}")
                if not torch.allclose(
                    block.sum(dim=1),
                    torch.ones(block.shape[0], device=block.device),
                    atol=1e-5,
                ):
                    raise ValueError(f"Probabilities for {concept} do not sum to one")
            batches.append(probabilities.cpu().numpy().astype(np.float32))

    if not batches:
        return np.empty((0, expected_dim), dtype=np.float32)
    return np.concatenate(batches, axis=0)


def make_fold_criterion(frame, num_classes):
    criteria = {}
    for concept in CONCEPTS:
        counts = (
            frame[f"{concept}_id"]
            .value_counts()
            .reindex(range(num_classes[concept]), fill_value=0)
            .to_numpy(dtype=np.float64)
        )
        if np.any(counts == 0):
            raise ValueError(
                f"OOF fold training portion lacks classes for {concept}: "
                f"{counts.astype(int).tolist()}"
            )
        weights = 1.0 / np.sqrt(counts)
        weights /= weights.mean()
        criteria[concept] = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE)
        )
    return criteria


def train_oof_concept_model(
    fold_number,
    train_frame,
    heldout_frame,
    num_classes,
    expected_feature_dim,
):
    fold_seed = SEED + fold_number
    set_seed(fold_seed)
    train_dataset = Derm7ptConceptDataset(train_frame, train_transform)
    heldout_dataset = Derm7ptConceptDataset(heldout_frame, eval_transform)
    generator = torch.Generator().manual_seed(fold_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    heldout_loader = DataLoader(
        heldout_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    model = SevenConceptResNet18(num_classes, pretrained=True).to(DEVICE)
    criteria = make_fold_criterion(train_frame, num_classes)
    backbone_parameters = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": BACKBONE_LR},
            {"params": model.heads.parameters(), "lr": CONCEPT_HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    fold_history = []
    for epoch in range(1, OOF_CONCEPT_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=DEVICE.type == "cuda")
            labels = {
                concept: labels[concept].to(
                    DEVICE, non_blocking=DEVICE.type == "cuda"
                )
                for concept in CONCEPTS
            }
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = torch.stack([
                criteria[concept](logits[concept], labels[concept])
                for concept in CONCEPTS
            ]).mean()
            loss.backward()
            optimizer.step()
            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

        fold_history.append({
            "fold": fold_number,
            "epoch": epoch,
            "train_loss": total_loss / total_examples,
        })
        print(
            f"Fold {fold_number}/{N_FOLDS}, epoch "
            f"{epoch}/{OOF_CONCEPT_EPOCHS}: "
            f"train_loss={fold_history[-1]['train_loss']:.4f}"
        )

    probabilities = concept_probabilities(
        model, heldout_loader, num_classes, expected_feature_dim
    )
    if probabilities.shape != (len(heldout_frame), expected_feature_dim):
        raise ValueError(
            f"Fold {fold_number} returned unexpected OOF shape "
            f"{probabilities.shape}"
        )

    history_path = FOLD_LOG_DIR / f"fold_{fold_number}_training_history.csv"
    pd.DataFrame(fold_history).to_csv(history_path, index=False)
    fold_log = {
        "fold": fold_number,
        "seed": fold_seed,
        "train_count": len(train_frame),
        "heldout_count": len(heldout_frame),
        "epochs": OOF_CONCEPT_EPOCHS,
        "concept_probability_dimension": expected_feature_dim,
        "training_history": str(history_path.relative_to(PROJECT_ROOT)),
        "selection": "fixed epoch count from existing selected concept checkpoint; no fold validation selection",
    }
    (FOLD_LOG_DIR / f"fold_{fold_number}_log.json").write_text(
        json.dumps(fold_log, indent=2), encoding="utf-8"
    )
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return probabilities


def generate_oof_features(train_frame, num_classes, expected_feature_dim):
    splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_features = np.full(
        (len(train_frame), expected_feature_dim), np.nan, dtype=np.float32
    )
    assignment_counts = np.zeros(len(train_frame), dtype=np.int8)
    fold_assignments = np.full(len(train_frame), -1, dtype=np.int8)

    for fold_number, (fold_train_indices, heldout_indices) in enumerate(
        splitter.split(np.arange(len(train_frame))), start=1
    ):
        fold_train_frame = train_frame.iloc[fold_train_indices].reset_index(drop=True)
        heldout_frame = train_frame.iloc[heldout_indices].reset_index(drop=True)
        probabilities = train_oof_concept_model(
            fold_number,
            fold_train_frame,
            heldout_frame,
            num_classes,
            expected_feature_dim,
        )
        oof_features[heldout_indices] = probabilities
        assignment_counts[heldout_indices] += 1
        fold_assignments[heldout_indices] = fold_number

    if not np.all(assignment_counts == 1):
        raise AssertionError(
            "Each training case must receive exactly one OOF probability vector"
        )
    if np.any(fold_assignments < 1):
        raise AssertionError("At least one training case has no fold assignment")
    check_finite("OOF concept features", oof_features)
    if oof_features.shape != (len(train_frame), expected_feature_dim):
        raise AssertionError("OOF concept feature matrix has an incorrect shape")

    return oof_features, fold_assignments


def class_weights_from_training(labels, n_classes):
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Diagnosis training class is missing: {counts.tolist()}")
    weights = len(labels) / (n_classes * counts)
    return counts.astype(int), torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def evaluate_head(model, features, labels, class_names):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(DEVICE))
        if logits.shape != (len(labels), len(class_names)):
            raise ValueError(f"Unexpected diagnosis logits shape: {tuple(logits.shape)}")
        if not torch.isfinite(logits).all():
            raise ValueError("Diagnosis head produced NaN/Inf logits")
        predictions = logits.argmax(dim=1).cpu().numpy()

    class_ids = list(range(len(class_names)))
    report = classification_report(
        labels,
        predictions,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    melanoma_ids = [
        class_id
        for class_id, name in enumerate(class_names)
        if name.strip().casefold() == "melanoma"
    ]
    if len(melanoma_ids) != 1:
        raise ValueError("Verified diagnosis mapping must contain one Melanoma class")
    melanoma_name = class_names[melanoma_ids[0]]

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(
            labels,
            predictions,
            labels=class_ids,
            average="macro",
            zero_division=0,
        )),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1-score": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
        "melanoma_class": melanoma_name,
        "melanoma_recall": float(report[melanoma_name]["recall"]),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "predictions": predictions,
    }


def save_metrics(path, metrics, selected_epoch=None):
    result = {key: value for key, value in metrics.items() if key != "predictions"}
    if selected_epoch is not None:
        result["selected_epoch"] = int(selected_epoch)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FOLD_LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE}")

    (
        splits,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        concept_checkpoint,
    ) = load_and_validate_project()
    diagnosis_class_names = [
        diagnosis_mapping[class_id]
        for class_id in range(len(diagnosis_mapping))
    ]
    concept_offsets = {}
    feature_dim = 0
    for concept in CONCEPTS:
        concept_offsets[concept] = {
            "start": feature_dim,
            "end": feature_dim + concept_num_classes[concept],
            "classes": concept_class_names[concept],
        }
        feature_dim += concept_num_classes[concept]

    if feature_dim != sum(concept_num_classes.values()):
        raise AssertionError("Concept feature dimension must be derived from head outputs")
    print("Split sizes:", {name: len(frame) for name, frame in splits.items()})
    print("Diagnosis mapping:", diagnosis_mapping)
    print("Concept probability dimension:", feature_dim)

    config = {
        "seed": SEED,
        "device": str(DEVICE),
        "protocol": "five-fold out-of-fold concept probabilities for diagnosis-head training",
        "concept_prediction_mode": "OOF for train; selected original train-split checkpoint for validation and test",
        "oof_fold_count": N_FOLDS,
        "oof_fold_seed": SEED,
        "oof_fold_seeds": [SEED + fold for fold in range(1, N_FOLDS + 1)],
        "oof_concept_epochs": OOF_CONCEPT_EPOCHS,
        "oof_epoch_basis": "epoch recorded in the existing selected concept checkpoint; fixed for every fold without fold validation selection",
        "selected_concept_checkpoint": str(
            CONCEPT_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)
        ),
        "selected_concept_checkpoint_epoch": int(concept_checkpoint["epoch"]),
        "concept_order": CONCEPTS,
        "concept_num_classes": concept_num_classes,
        "concept_feature_slices": concept_offsets,
        "diagnosis_mapping": {
            str(class_id): diagnosis_mapping[class_id]
            for class_id in range(len(diagnosis_mapping))
        },
        "concept_probability_input_dimension": feature_dim,
        "diagnosis_head": {
            "layers": [feature_dim, 128, len(diagnosis_class_names)],
            "hidden_activation": "ReLU",
            "dropout": 0.3,
            "optimizer": "AdamW",
            "learning_rate": DIAGNOSIS_LR,
            "weight_decay": WEIGHT_DECAY,
            "max_epochs": DIAGNOSIS_MAX_EPOCHS,
            "early_stopping_patience": DIAGNOSIS_PATIENCE,
            "selection_metric": "validation macro-F1",
            "class_weight_source": "training diagnosis labels only",
        },
        "preprocessing": {
            "image_size": IMAGE_SIZE,
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
            "training_augmentation": ["horizontal flip p=0.5", "rotation +/-10 degrees"],
        },
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "test_used_for_model_selection": False,
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "diagnosis_class_mapping.json").write_text(
        json.dumps(config["diagnosis_mapping"], indent=2), encoding="utf-8"
    )

    train_labels = splits["train"]["diagnosis_id"].to_numpy(dtype=np.int64)
    valid_labels = splits["valid"]["diagnosis_id"].to_numpy(dtype=np.int64)
    test_labels = splits["test"]["diagnosis_id"].to_numpy(dtype=np.int64)
    n_diagnosis_classes = len(diagnosis_class_names)
    if set(np.unique(train_labels)) != set(range(n_diagnosis_classes)):
        raise ValueError("Training split does not contain every diagnosis class")

    oof_features, fold_assignments = generate_oof_features(
        splits["train"], concept_num_classes, feature_dim
    )
    np.savez_compressed(
        OUTPUT_DIR / "oof_concept_probabilities.npz",
        features=oof_features,
        metadata_indices=splits["train"]["metadata_index"].to_numpy(dtype=np.int64),
        fold_assignments=fold_assignments,
        concepts=np.asarray(CONCEPTS),
    )
    pd.DataFrame({
        "metadata_index": splits["train"]["metadata_index"].to_numpy(dtype=np.int64),
        "fold": fold_assignments,
        "oof_assignment_count": np.ones(len(fold_assignments), dtype=np.int8),
    }).to_csv(OUTPUT_DIR / "oof_fold_assignments.csv", index=False)

    train_counts, class_weights = class_weights_from_training(
        train_labels, n_diagnosis_classes
    )
    config["diagnosis_train_class_counts"] = {
        diagnosis_class_names[class_id]: int(train_counts[class_id])
        for class_id in range(n_diagnosis_classes)
    }
    config["diagnosis_train_class_weights"] = class_weights.cpu().tolist()
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    set_seed(SEED)
    diagnosis_head = DiagnosisHead(feature_dim, n_diagnosis_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(
        diagnosis_head.parameters(),
        lr=DIAGNOSIS_LR,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(oof_features),
            torch.from_numpy(train_labels),
        ),
        batch_size=DIAGNOSIS_BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
    )

    valid_dataset = Derm7ptConceptDataset(splits["valid"], eval_transform)
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    concept_model = SevenConceptResNet18(concept_num_classes, pretrained=False)
    concept_model.load_state_dict(concept_checkpoint["model_state_dict"], strict=True)
    concept_model = concept_model.to(DEVICE)
    valid_features = concept_probabilities(
        concept_model, valid_loader, concept_num_classes, feature_dim
    )
    del concept_model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    best_valid_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = OUTPUT_DIR / "best_cbm_diagnosis_head.pth"

    for epoch in range(1, DIAGNOSIS_MAX_EPOCHS + 1):
        diagnosis_head.train()
        total_loss = 0.0
        total_examples = 0
        for features, labels in train_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)
            if features.shape[1] != feature_dim:
                raise ValueError("Diagnosis head received an unexpected feature dimension")
            if not torch.isfinite(features).all():
                raise ValueError("Diagnosis head received NaN/Inf features")
            optimizer.zero_grad(set_to_none=True)
            logits = diagnosis_head(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

        validation = evaluate_head(
            diagnosis_head, valid_features, valid_labels, diagnosis_class_names
        )
        train_loss = total_loss / total_examples
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_accuracy": validation["accuracy"],
            "valid_macro_f1": validation["macro_f1"],
            "valid_melanoma_recall": validation["melanoma_recall"],
        }
        history.append(record)
        pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
        print(
            f"Diagnosis epoch {epoch}/{DIAGNOSIS_MAX_EPOCHS}: "
            f"train_loss={train_loss:.4f}, "
            f"valid_macro_f1={validation['macro_f1']:.4f}"
        )

        if validation["macro_f1"] > best_valid_f1:
            best_valid_f1 = validation["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": diagnosis_head.state_dict(),
                "input_dimension": feature_dim,
                "output_dimension": n_diagnosis_classes,
                "concept_order": CONCEPTS,
                "concept_num_classes": concept_num_classes,
                "diagnosis_mapping": config["diagnosis_mapping"],
                "seed": SEED,
                "prediction_mode": "five-fold OOF train features; selected concept checkpoint for validation/test",
                "best_validation_macro_f1": best_valid_f1,
            }, checkpoint_path)
            save_metrics(
                OUTPUT_DIR / "validation_metrics.json",
                validation,
                selected_epoch=epoch,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= DIAGNOSIS_PATIENCE:
            print(f"Early stopping; best diagnosis-head epoch: {best_epoch}")
            break

    if best_epoch == 0:
        raise RuntimeError("No diagnosis-head checkpoint was selected")

    selected_checkpoint = torch.load(
        checkpoint_path, map_location=DEVICE, weights_only=True
    )
    diagnosis_head.load_state_dict(selected_checkpoint["model_state_dict"], strict=True)
    diagnosis_head.eval()

    # The final held-out test data is first used after validation-only selection.
    test_dataset = Derm7ptConceptDataset(splits["test"], eval_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    selected_concept_model = SevenConceptResNet18(
        concept_num_classes, pretrained=False
    )
    selected_concept_model.load_state_dict(
        concept_checkpoint["model_state_dict"], strict=True
    )
    selected_concept_model = selected_concept_model.to(DEVICE)
    test_features = concept_probabilities(
        selected_concept_model, test_loader, concept_num_classes, feature_dim
    )
    del selected_concept_model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    test_metrics = evaluate_head(
        diagnosis_head, test_features, test_labels, diagnosis_class_names
    )
    save_metrics(
        OUTPUT_DIR / "test_metrics.json",
        test_metrics,
        selected_epoch=best_epoch,
    )
    pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=diagnosis_class_names,
        columns=diagnosis_class_names,
    ).to_csv(OUTPUT_DIR / "test_confusion_matrix.csv")
    (OUTPUT_DIR / "test_classification_report.txt").write_text(
        classification_report(
            test_labels,
            test_metrics["predictions"],
            labels=list(range(n_diagnosis_classes)),
            target_names=diagnosis_class_names,
            zero_division=0,
        ),
        encoding="utf-8",
    )

    print("Selected diagnosis-head epoch:", best_epoch)
    print("Test accuracy:", test_metrics["accuracy"])
    print("Test macro-F1:", test_metrics["macro_f1"])
    print(
        f"Test {test_metrics['melanoma_class']} recall: "
        f"{test_metrics['melanoma_recall']:.4f}"
    )
    print("Outputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()