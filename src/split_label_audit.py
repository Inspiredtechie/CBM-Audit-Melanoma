
from pathlib import Path
import pandas as pd

ROOT = Path(
    Path(__file__).resolve().parents[2] / "Datasets" / "Derm7pt"
)

meta = pd.read_csv(ROOT / "meta" / "meta.csv")

split_files = {
    "train": "train_indexes.csv",
    "valid": "valid_indexes.csv",
    "test": "test_indexes.csv",
}

concept_cols = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]

for split_name, filename in split_files.items():
    indexes = pd.read_csv(ROOT / "meta" / filename)["indexes"].astype(int)

    # The supplied index files refer to zero-based DataFrame row positions.
    split = meta.iloc[indexes.to_list()].copy()

    print("\n" + "=" * 72)
    print(f"{split_name.upper()} — {len(split)} cases")

    print("\nDiagnosis distribution:")
    print(split["diagnosis"].value_counts().sort_index().to_string())

    for col in concept_cols:
        print(f"\n{col}:")
        print(
            split[col]
            .value_counts(dropna=False)
            .sort_index()
            .to_string()
        )

    print("\nMissing target values:")
    print(
        split[["diagnosis"] + concept_cols]
        .isna()
        .sum()
        .to_string()
    )

print("\nAudit complete. No source files were modified.")
