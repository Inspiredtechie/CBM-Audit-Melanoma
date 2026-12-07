
from pathlib import Path
import pandas as pd

# Run from the project root. Change this if your dataset is elsewhere.
DATA_ROOT = Path(__file__).resolve().parents[2] / "Datasets"
MAX_FILES_TO_SHOW = 30

if not DATA_ROOT.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATA_ROOT.resolve()}"
    )

print(f"Dataset root: {DATA_ROOT.resolve()}")

files = [p for p in DATA_ROOT.rglob("*") if p.is_file()]
print(f"\nTotal files: {len(files)}")

for path in files[:MAX_FILES_TO_SHOW]:
    print(path.relative_to(DATA_ROOT))

if len(files) > MAX_FILES_TO_SHOW:
    print(f"... and {len(files) - MAX_FILES_TO_SHOW} more")

csv_files = sorted(DATA_ROOT.rglob("*.csv"))

print(f"\nCSV files found: {len(csv_files)}")

for path in csv_files:
    print(f"\n{'=' * 60}")
    print(f"File: {path.relative_to(DATA_ROOT)}")

    try:
        df = pd.read_csv(path, nrows=5)
        print("Columns:", df.columns.tolist())
        print("Preview:")
        print(df.to_string(index=False, max_cols=12))
    except Exception as exc:
        print(f"Could not inspect CSV: {exc}")
