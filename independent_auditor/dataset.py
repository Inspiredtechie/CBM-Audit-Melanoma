from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


CLASS_NAMES = ("mel", "nv", "bcc", "akiec", "bkl", "vasc", "df")
CLASS_DISPLAY_NAMES = (
    "Melanoma",
    "Melanocytic nevi",
    "Basal cell carcinoma",
    "Actinic keratoses / intraepithelial carcinoma",
    "Benign keratosis",
    "Vascular lesion",
    "Dermatofibroma",
)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preprocess(training: bool = False) -> transforms.Compose:
    if training:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_manifest(
    manifest_path: Path,
    allowed_partitions: tuple[str, ...] = ("train", "validation"),
) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(manifest_path)
    required = {"image_id", "lesion_id", "dx", "image_path", "partition"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Manifest contains missing required values.")
    if frame["image_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate image IDs.")

    valid_labels = set(CLASS_NAMES)
    invalid_labels = sorted(set(frame["dx"].astype(str).str.lower()) - valid_labels)
    if invalid_labels:
        raise ValueError(f"Manifest contains invalid diagnostic labels: {invalid_labels}")

    selected = frame.loc[frame["partition"].isin(allowed_partitions)].copy()
    if "test" in set(frame["partition"]):
        test_rows = frame.loc[frame["partition"] == "test"]
        if len(test_rows) == 0:
            raise ValueError("Test partition is declared but empty.")

    for row in selected.itertuples(index=False):
        image_path = Path(str(row.image_path))
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image: {image_path}")
        try:
            with Image.open(image_path) as image:
                image.convert("RGB").load()
        except (OSError, ValueError) as error:
            raise ValueError(f"Unreadable image: {image_path}") from error

    counts = selected["partition"].value_counts().to_dict()
    lesion_sets = {
        partition: set(selected.loc[selected["partition"] == partition, "lesion_id"].astype(str))
        for partition in allowed_partitions
    }
    overlap = set.intersection(*(lesion_sets[name] for name in allowed_partitions))
    if overlap:
        raise ValueError(f"Lesion overlap found in selected partitions: {len(overlap)}")

    selected["label_id"] = selected["dx"].str.lower().map(CLASS_TO_ID)
    selected["resolved_image_path"] = selected["image_path"].astype(str)
    audit = {
        "manifest_sha256": sha256_file(manifest_path),
        "selected_row_count": len(selected),
        "selected_partition_counts": counts,
        "class_counts": selected["dx"].str.lower().value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict(),
        "test_rows_present_but_not_loaded": int(
            len(frame.loc[frame["partition"].isin(("test",))])
        ),
        "lesion_overlap_within_selected_partitions": 0,
    }
    return selected.reset_index(drop=True), audit


class Ham10000Dataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        partition: Literal["train", "validation"],
        training: bool = False,
    ) -> None:
        if partition not in ("train", "validation"):
            raise ValueError("Only train and validation partitions are supported.")
        self.frame = frame.loc[frame["partition"] == partition].reset_index(drop=True)
        self.transform = preprocess(training=training)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["resolved_image_path"]) as image:
            rgb = image.convert("RGB")
        return self.transform(rgb), int(row["label_id"]), str(row["image_id"])
