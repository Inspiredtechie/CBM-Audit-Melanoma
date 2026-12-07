
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "Datasets" / "Derm7pt"

META_DIR = ROOT / "meta"
IMAGE_DIR = ROOT / "images"

CONCEPT_COLS = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]

REQUIRED_COLS = [
    "diagnosis", "derm", "clinic", *CONCEPT_COLS
]

def section(title):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")

def main():
    meta_path = META_DIR / "meta.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")

    df = pd.read_csv(meta_path)
    print("Metadata rows:", len(df))
    print("Metadata columns:", len(df.columns))
    print("Columns:", df.columns.tolist())

    missing_cols = sorted(set(REQUIRED_COLS) - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Diagnosis distribution
    section("DIAGNOSIS DISTRIBUTION")
    print(df["diagnosis"].value_counts(dropna=False).to_string())

    # Keep original concept labels intact; inspect before encoding.
    section("CONCEPT LABEL DISTRIBUTIONS")
    for col in CONCEPT_COLS:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).to_string())

    section("MISSING VALUES")
    missing = df[REQUIRED_COLS].isna().sum()
    print(missing.to_string())

    # Split indexes are row positions, not case_num values.
    split_names = ["train", "valid", "test"]
    split_indices = {}
    split_sets = {}

    section("OFFICIAL SPLIT INTEGRITY")
    for name in split_names:
        path = META_DIR / f"{name}_indexes.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")

        split_df = pd.read_csv(path)
        if "indexes" not in split_df.columns:
            raise ValueError(f"'indexes' column missing from {path}")

        idx = pd.to_numeric(
            split_df["indexes"], errors="raise"
        ).astype(int).tolist()

        split_indices[name] = idx
        split_sets[name] = set(idx)

        duplicates = len(idx) - len(set(idx))
        out_of_bounds = [i for i in idx if i < 0 or i >= len(df)]

        print(
            f"{name}: n={len(idx)}, unique={len(set(idx))}, "
            f"duplicate entries={duplicates}, "
            f"out-of-bounds={len(out_of_bounds)}"
        )
        if out_of_bounds:
            print("  Example invalid indexes:", out_of_bounds[:10])

    for i, left in enumerate(split_names):
        for right in split_names[i + 1:]:
            overlap = split_sets[left] & split_sets[right]
            print(f"{left}/{right} overlap: {len(overlap)}")
            if overlap:
                print("  Example overlapping indexes:", sorted(overlap)[:10])

    all_indices = set().union(*split_sets.values())
    expected = set(range(len(df)))

    print("Unique indexes across splits:", len(all_indices))
    print("Metadata rows not covered:", len(expected - all_indices))
    print("Indexes outside metadata:", len(all_indices - expected))

    # Validate image paths without opening every image.
    section("IMAGE PATH CHECK")
    for col in ["derm", "clinic"]:
        values = df[col]
        missing_refs = values.isna().sum()
        paths = [
            IMAGE_DIR / str(value)
            if pd.notna(value) else None
            for value in values
        ]
        absent = [
            str(values.iloc[i])
            for i, path in enumerate(paths)
            if path is not None and not path.is_file()
        ]

        valid_refs = values.dropna().astype(str)
        repeated_refs = int(valid_refs.duplicated().sum())

        print(f"\n{col}:")
        print("  Missing metadata references:", int(missing_refs))
        print("  Referenced files not found:", len(absent))
        print("  Repeated non-null path entries:", repeated_refs)
        if absent:
            print("  Examples:", absent[:10])

    # IDs may be absent or unsuitable as patient identifiers.
    section("IDENTIFIER CHECK")
    for col in ["case_num", "case_id"]:
        if col not in df.columns:
            continue
        print(f"\n{col}:")
        print("  Missing:", int(df[col].isna().sum()))
        print("  Unique non-null values:", int(df[col].nunique()))
        print("  Duplicate non-null entries:",
              int(df[col].dropna().duplicated().sum()))

    # Report modality counts, but do not infer patient identity from paths.
    section("AUDIT SUMMARY")
    print("Derm7pt root:", ROOT)
    print("Image directory exists:", IMAGE_DIR.is_dir())
    print("Metadata row positions range: 0 to", len(df) - 1)
    print("No labels or image files were modified.")

if __name__ == "__main__":
    main()
