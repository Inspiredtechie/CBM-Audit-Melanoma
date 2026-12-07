from pathlib import Path
import random

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

ROOT = Path(
    Path(__file__).resolve().parents[2] / "Datasets" / "Derm7pt"
)

SEED = 42
IMAGE_SIZE = (224, 224)

# -------------------------------
# 1. Load metadata
# -------------------------------
meta = pd.read_csv(ROOT / "meta" / "meta.csv")

assert len(meta) == 1011, f"Unexpected case count: {len(meta)}"
assert "derm" in meta.columns, "Missing derm image column"

# -------------------------------
# 2. Diagnosis mapping
# -------------------------------
diagnosis_groups = {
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

diagnosis_groups = {
    k.casefold(): v for k, v in diagnosis_groups.items()
}

meta["diagnosis_5class"] = (
    meta["diagnosis"].astype(str).str.strip().str.casefold()
    .map(diagnosis_groups)
)

if meta["diagnosis_5class"].isna().any():
    bad = meta.loc[
        meta["diagnosis_5class"].isna(), "diagnosis"
    ].unique()
    raise ValueError(f"Unmapped diagnosis labels: {bad}")

diagnosis_names = [
    "BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"
]
diagnosis_to_id = {
    name: i for i, name in enumerate(diagnosis_names)
}
meta["diagnosis_id"] = meta["diagnosis_5class"].map(
    diagnosis_to_id
)

# -------------------------------
# 3. Group the seven concepts
# -------------------------------
concept_maps = {
    "pigment_network": {
        "absent": "absent",
        "typical": "typical",
        "atypical": "atypical",
    },
    "streaks": {
        "absent": "absent",
        "regular": "regular",
        "irregular": "irregular",
    },
    "pigmentation": {
        "absent": "absent",
        "diffuse regular": "regular",
        "localized regular": "regular",
        "diffuse irregular": "irregular",
        "localized irregular": "irregular",
    },
    "regression_structures": {
        "absent": "absent",
        "blue areas": "present",
        "white areas": "present",
        "combinations": "present",
    },
    "dots_and_globules": {
        "absent": "absent",
        "regular": "regular",
        "irregular": "irregular",
    },
    "blue_whitish_veil": {
        "absent": "absent",
        "present": "present",
    },
    "vascular_structures": {
        "absent": "absent",
        "arborizing": "regular",
        "comma": "regular",
        "hairpin": "regular",
        "within regression": "regular",
        "wreath": "regular",
        "dotted": "irregular",
        "linear irregular": "irregular",
    },
}

concept_classes = {}

for column, mapping in concept_maps.items():
    raw = meta[column].astype(str).str.strip().str.casefold()
    normalized_mapping = {
        k.casefold(): v for k, v in mapping.items()
    }

    grouped = raw.map(normalized_mapping)

    if grouped.isna().any():
        bad = raw[grouped.isna()].unique()
        raise ValueError(
            f"Unmapped values in {column}: {bad}"
        )

    meta[column + "_grouped"] = grouped
    classes = list(dict.fromkeys(mapping.values()))
    concept_classes[column] = classes

    # Integer labels, with a fixed class order.
    class_to_id = {name: i for i, name in enumerate(classes)}
    meta[column + "_id"] = grouped.map(class_to_id)

# -------------------------------
# 4. Resolve dermoscopic image path
# -------------------------------
def resolve_image_path(value):
    if pd.isna(value) or not str(value).strip():
        raise FileNotFoundError("Empty derm image path")

    # Metadata paths such as NEL/Nel026.jpg are relative
    # to the Derm7pt/images directory.
    relative_path = str(value).strip().replace("\\", "/")

    image_root = ROOT / "images"
    candidate = image_root / Path(relative_path)

    if candidate.is_file():
        return candidate

    raise FileNotFoundError(
        f"Image not found: {candidate}"
    )

# Resolve every dermoscopic image.
resolved_paths = []
errors = []

for row_index, value in enumerate(meta["derm"]):
    try:
        resolved_paths.append(str(resolve_image_path(value)))
    except Exception as exc:
        resolved_paths.append(None)
        errors.append((row_index, value, str(exc)))

meta["image_path"] = resolved_paths

print("Total cases:", len(meta))
print("Resolved derm images:", meta["image_path"].notna().sum())
print("Unresolved paths:", len(errors))

if errors:
    print("First path errors:")
    for item in errors[:10]:
        print(item)
    raise RuntimeError("Fix unresolved paths before training.")

# -------------------------------
# 5. Verify all images can be opened
# -------------------------------
bad_images = []

for i, path in enumerate(meta["image_path"]):
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as exc:
        bad_images.append((i, path, str(exc)))

print("Unreadable/corrupt images:", len(bad_images))

if bad_images:
    for item in bad_images[:10]:
        print(item)
    raise RuntimeError("Fix corrupt images before training.")

# -------------------------------
# 6. Read the original splits
# -------------------------------
split_files = {
    "TRAIN": "train_indexes.csv",
    "VALID": "valid_indexes.csv",
    "TEST": "test_indexes.csv",
}

splits = {}

for name, filename in split_files.items():
    index_df = pd.read_csv(ROOT / "meta" / filename)

    # Split files contain zero-based metadata row positions.
    indexes = index_df.iloc[:, 0].astype(int).tolist()
    split_df = meta.iloc[indexes].copy()

    splits[name] = split_df
    print(f"{name}: {len(split_df)} cases")

assert [len(splits[x]) for x in ("TRAIN", "VALID", "TEST")] == [
    413, 203, 395
]

# -------------------------------
# 7. Display eight deterministic examples
# -------------------------------
random.seed(SEED)
examples = random.sample(
    list(splits["TRAIN"].index), 8
)

fig, axes = plt.subplots(2, 4, figsize=(16, 9))
axes = axes.flatten()

for ax, idx in zip(axes, examples):
    row = meta.loc[idx]

    with Image.open(row["image_path"]) as img:
        img = img.convert("RGB")
        img.thumbnail(IMAGE_SIZE)
        ax.imshow(img)

    concept_text = "\n".join(
        f"{col}: {row[col + '_grouped']}"
        for col in concept_maps
    )

    ax.set_title(
        f"Diagnosis: {row['diagnosis_5class']}\n"
        f"Case: {row['case_num']}\n{concept_text}",
        fontsize=7
    )
    ax.axis("off")

plt.tight_layout()
plt.show()

# -------------------------------
# 8. Save verified metadata
# -------------------------------
output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

meta.to_csv(
    output_dir / "derm7pt_verified_metadata.csv",
    index=False
)

print("\nSUCCESS: data-loader checks completed.")
print("Verified metadata saved to outputs/")
