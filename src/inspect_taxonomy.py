
from pathlib import Path
import pandas as pd

ROOT = Path(
    Path(__file__).resolve().parents[2] / "Datasets" / "Derm7pt"
)

meta = pd.read_csv(ROOT / "meta" / "meta.csv")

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

meta["diagnosis_5class"] = meta["diagnosis"].map(diagnosis_groups)

if meta["diagnosis_5class"].isna().any():
    missing = meta.loc[
        meta["diagnosis_5class"].isna(), "diagnosis"
    ].unique()
    raise ValueError(f"Unmapped diagnoses: {missing}")

split_files = {
    "train": "train_indexes.csv",
    "valid": "valid_indexes.csv",
    "test": "test_indexes.csv",
}

for split_name, filename in split_files.items():
    indexes = pd.read_csv(
        ROOT / "meta" / filename
    )["indexes"].astype(int)

    split = meta.iloc[indexes.to_list()]

    print(f"\n{'=' * 50}")
    print(f"{split_name.upper()} — {len(split)} cases")
    print(
        split["diagnosis_5class"]
        .value_counts()
        .reindex(
            ["BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"],
            fill_value=0
        )
        .to_string()
    )

print("\nOverall grouped distribution:")
print(meta["diagnosis_5class"].value_counts().to_string())
