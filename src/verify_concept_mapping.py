
from pathlib import Path
import pandas as pd

ROOT = Path(
    Path(__file__).resolve().parents[2] / "Datasets" / "Derm7pt"
)

meta = pd.read_csv(ROOT / "meta" / "meta.csv")

# Match the grouping convention in the original Derm7pt preprocessing code.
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

split_files = {
    "TRAIN": "train_indexes.csv",
    "VALID": "valid_indexes.csv",
    "TEST": "test_indexes.csv",
}

# Map labels and fail loudly if any raw label is unexpected.
for column, mapping in concept_maps.items():
    observed = set(meta[column].dropna().unique())
    unmapped = observed - set(mapping)

    if meta[column].isna().any() or unmapped:
        raise ValueError(
            f"{column}: missing or unmapped labels. "
            f"Missing values: {meta[column].isna().sum()}, "
            f"unmapped: {sorted(unmapped)}"
        )

    meta[column + "_grouped"] = meta[column].map(mapping)

print("All seven concept mappings passed validation.")

for split_name, filename in split_files.items():
    indexes = pd.read_csv(ROOT / "meta" / filename).iloc[:, 0]
    split = meta.iloc[indexes.astype(int).tolist()]

    print(f"\n{'=' * 16} {split_name} {'=' * 16}")
    print(f"Cases: {len(split)}")

    for column in concept_maps:
        grouped_col = column + "_grouped"
        print(f"\n{column}:")
        print(
            split[grouped_col]
            .value_counts()
            .reindex(
                list(dict.fromkeys(concept_maps[column].values())),
                fill_value=0,
            )
        )
