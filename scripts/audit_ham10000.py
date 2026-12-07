from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
HAM_ROOT = ROOT.parent / "Datasets" / "HAM10000"
DERM_ROOT = ROOT.parent / "Datasets" / "Derm7pt"
OUT = ROOT / "outputs" / "ham10000_dataset_audit"
CLASSES = ["mel", "nv", "bcc", "akiec", "bkl", "vasc", "df"]


def dhash(path: Path) -> int | None:
    try:
        with Image.open(path) as image:
            image = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            pixels = list(image.getdata())
        value = 0
        for row in range(8):
            for col in range(8):
                value = (value << 1) | int(pixels[row * 9 + col] < pixels[row * 9 + col + 1])
        return value
    except Exception:
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 4) if d else 0.0


def distribution(items: list[str]) -> dict[str, dict[str, int | float]]:
    counts = Counter(items)
    total = len(items)
    return {name: {"count": counts[name], "percent": pct(counts[name], total)} for name in CLASSES}


def find_near_duplicates(records: list[dict], threshold: int = 5) -> list[dict]:
    matches = []
    for i, left in enumerate(records):
        if left["dhash"] is None:
            continue
        for right in records[i + 1 :]:
            if right["dhash"] is None:
                continue
            distance = hamming(left["dhash"], right["dhash"])
            if distance <= threshold:
                matches.append({
                    "image_id_1": left["image_id"],
                    "image_id_2": right["image_id"],
                    "lesion_id_1": left["lesion_id"],
                    "lesion_id_2": right["lesion_id"],
                    "hamming_distance": distance,
                    "same_lesion": left["lesion_id"] == right["lesion_id"],
                })
    return matches


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metadata_path = HAM_ROOT / "HAM10000_metadata.csv"
    metadata = pd.read_csv(metadata_path, dtype=str)

    required = ["lesion_id", "image_id", "dx"]
    missing_columns = [column for column in required if column not in metadata.columns]
    if missing_columns:
        raise RuntimeError(f"Missing required columns: {missing_columns}")

    metadata["lesion_id"] = metadata["lesion_id"].fillna("").str.strip()
    metadata["image_id"] = metadata["image_id"].fillna("").str.strip()
    metadata["dx"] = metadata["dx"].fillna("").str.strip().str.lower()

    image_paths: dict[str, list[Path]] = defaultdict(list)
    all_images = []
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        all_images.extend(path for path in HAM_ROOT.rglob(suffix))
    all_images = sorted(set(all_images))

    for path in all_images:
        image_paths[path.stem.upper()].append(path)

    duplicate_physical_names = {
        image_id: [str(path) for path in paths]
        for image_id, paths in image_paths.items()
        if len(paths) > 1
    }

    records = []
    missing_image_ids = []
    for row in metadata.to_dict("records"):
        image_id = row["image_id"]
        paths = image_paths.get(image_id.upper(), [])
        record = {
            "image_id": image_id,
            "lesion_id": row["lesion_id"],
            "dx": row["dx"],
            "dx_type": row.get("dx_type", ""),
            "age": row.get("age", ""),
            "sex": row.get("sex", ""),
            "localization": row.get("localization", ""),
            "image_path": str(paths[0]) if len(paths) == 1 else "",
            "image_file_count": len(paths),
        }
        records.append(record)
        if not paths:
            missing_image_ids.append(image_id)

    metadata_image_ids = set(metadata["image_id"].str.upper())
    orphan_image_ids = sorted(
        image_id for image_id in image_paths if image_id not in metadata_image_ids
    )

    duplicate_metadata_ids = (
        metadata[metadata["image_id"].duplicated(keep=False)]
        .sort_values("image_id")
        .to_dict("records")
    )
    missing_labels = int(metadata["dx"].eq("").sum())
    invalid_labels = sorted(set(metadata["dx"]) - set(CLASSES) - {""})

    lesion_counts = metadata.groupby("lesion_id", dropna=False).size()
    lesion_distribution = {
        str(count): int((lesion_counts == count).sum())
        for count in sorted(lesion_counts.unique())
    }

    exact_hashes: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record["image_path"]:
            try:
                digest = sha256(Path(record["image_path"]))
                exact_hashes[digest].append(record["image_id"])
                record["sha256"] = digest
                record["dhash"] = dhash(Path(record["image_path"]))
            except Exception:
                record["sha256"] = ""
                record["dhash"] = None
        else:
            record["sha256"] = ""
            record["dhash"] = None

    duplicate_hash_groups = [
        {"sha256": digest, "image_ids": ids}
        for digest, ids in exact_hashes.items()
        if len(ids) > 1
    ]
    near_duplicates = find_near_duplicates(records)

    lesion_dx_conflicts = []
    for lesion_id, group in metadata.groupby("lesion_id"):
        labels = sorted(set(group["dx"]))
        if len(labels) > 1:
            lesion_dx_conflicts.append({"lesion_id": lesion_id, "diagnoses": labels})

    split_records = pd.DataFrame(records)
    split_records = split_records[split_records["image_path"] != ""].copy()
    lesion_label = split_records.groupby("lesion_id")["dx"].first()
    groups = split_records["lesion_id"].unique().tolist()
    random.seed(20261118)
    # First reserve test lesions, then split remaining lesions into train and validation.
    sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=20261118)
    X = split_records[["image_id"]].to_numpy()
    y = split_records["dx"].to_numpy()
    groups_array = split_records["lesion_id"].to_numpy()
    test_idx = next(sgkf_test.split(X, y, groups_array))[1]
    test_ids = set(split_records.iloc[test_idx]["lesion_id"].tolist())

    trainval = split_records[~split_records["lesion_id"].isin(test_ids)].copy()
    sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=20261118)
    val_idx = next(sgkf_val.split(
        trainval[["image_id"]].to_numpy(),
        trainval["dx"].to_numpy(),
        trainval["lesion_id"].to_numpy(),
    ))[1]
    val_lesions = set(trainval.iloc[val_idx]["lesion_id"].tolist())
    split_records["partition"] = split_records["lesion_id"].map(
        lambda lesion_id: "test" if lesion_id in test_ids else ("validation" if lesion_id in val_lesions else "train")
    )

    partition_summary = {}
    partition_dist_images = {}
    partition_dist_lesions = {}
    for partition in ("train", "validation", "test"):
        part = split_records[split_records["partition"] == partition]
        partition_summary[partition] = {
            "images": int(len(part)),
            "lesions": int(part["lesion_id"].nunique()),
            "image_percent": pct(len(part), len(split_records)),
            "lesion_percent": pct(part["lesion_id"].nunique(), split_records["lesion_id"].nunique()),
        }
        partition_dist_images[partition] = distribution(part["dx"].tolist())
        partition_dist_lesions[partition] = distribution(
            part.drop_duplicates("lesion_id")["dx"].tolist()
        )

    overlap = {"exact_image_id": [], "exact_sha256": [], "near_duplicate": []}
    if DERM_ROOT.exists():
        derm_meta = DERM_ROOT / "meta" / "meta.csv"
        derm_stems = set()
        derm_hashes: dict[str, list[str]] = defaultdict(list)
        derm_dhashes: list[tuple[str, int]] = []
        if derm_meta.exists():
            derm_df = pd.read_csv(derm_meta)
            for column in derm_df.columns:
                if "case" in column.lower() or "image" in column.lower():
                    for value in derm_df[column].dropna().astype(str):
                        derm_stems.update([value.strip(), value.strip().upper()])

        derm_paths = []
        for suffix in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            derm_paths.extend(DERM_ROOT.rglob(suffix))
        for path in sorted(set(derm_paths)):
            stem = path.stem
            derm_stems.update([stem, stem.upper()])
            try:
                digest = sha256(path)
                derm_hashes[digest].append(str(path))
                value = dhash(path)
                if value is not None:
                    derm_dhashes.append((str(path), value))
            except Exception:
                pass

        overlap["exact_image_id"] = sorted(
            image_id for image_id in metadata_image_ids
            if image_id in derm_stems or image_id.lower() in {x.lower() for x in derm_stems}
        )
        for record in records:
            if record["sha256"]:
                paths = derm_hashes.get(record["sha256"], [])
                if paths:
                    overlap["exact_sha256"].append({
                        "ham_image_id": record["image_id"],
                        "derm7pt_paths": paths,
                    })
                if record["dhash"] is not None:
                    for derm_path, value in derm_dhashes:
                        distance = hamming(record["dhash"], value)
                        if distance <= 5:
                            overlap["near_duplicate"].append({
                                "ham_image_id": record["image_id"],
                                "derm7pt_path": derm_path,
                                "hamming_distance": distance,
                            })

    inventory = {
        "metadata_path": str(metadata_path),
        "ham_root": str(HAM_ROOT),
        "derm7pt_root": str(DERM_ROOT),
        "metadata_records": int(len(metadata)),
        "unique_metadata_image_ids": int(metadata["image_id"].nunique()),
        "physical_image_files": int(len(all_images)),
        "unique_physical_image_stems": int(len(image_paths)),
        "missing_image_files": int(len(missing_image_ids)),
        "missing_image_ids": missing_image_ids,
        "orphan_image_files": int(len(orphan_image_ids)),
        "orphan_image_ids": orphan_image_ids,
        "missing_labels": missing_labels,
        "invalid_labels": invalid_labels,
        "duplicate_metadata_records": int(len(duplicate_metadata_ids)),
        "duplicate_metadata_image_ids": sorted(set(row["image_id"] for row in duplicate_metadata_ids)),
        "unique_lesion_ids": int(metadata["lesion_id"].replace("", pd.NA).nunique()),
        "missing_lesion_ids": int(metadata["lesion_id"].eq("").sum()),
        "lesions_with_conflicting_diagnoses": len(lesion_dx_conflicts),
        "lesion_conflicts": lesion_dx_conflicts,
        "class_distribution_images": distribution(metadata["dx"].tolist()),
        "lesion_distribution": lesion_distribution,
        "duplicate_physical_image_stems": duplicate_physical_names,
        "exact_duplicate_image_groups": duplicate_hash_groups,
        "near_duplicate_pairs": near_duplicates,
        "near_duplicate_pair_count": len(near_duplicates),
    }

    (OUT / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    split_records.drop(columns=["dhash"], inplace=True)
    split_records.to_csv(OUT / "ham10000_split_manifest.csv", index=False)

    pd.DataFrame([
        {"diagnosis": label, **values}
        for label, values in distribution(metadata["dx"].tolist()).items()
    ]).to_csv(OUT / "class_distribution.csv", index=False)
    pd.DataFrame([
        {"images_per_lesion": count, "lesion_count": number}
        for count, number in lesion_distribution.items()
    ]).to_csv(OUT / "lesion_distribution.csv", index=False)
    pd.DataFrame([
        {"issue": "missing_image", "image_id": image_id}
        for image_id in missing_image_ids
    ] + [
        {"issue": "missing_label", "image_id": row["image_id"]}
        for row in metadata[metadata["dx"].eq("")].to_dict("records")
    ] + [
        {"issue": "invalid_label", "image_id": row["image_id"], "value": row["dx"]}
        for row in metadata[metadata["dx"].isin(invalid_labels)].to_dict("records")
    ]).to_csv(OUT / "missing_data_report.csv", index=False)
    pd.DataFrame(duplicate_hash_groups).to_csv(OUT / "exact_duplicate_report.csv", index=False)
    pd.DataFrame(near_duplicates).to_csv(OUT / "near_duplicate_report.csv", index=False)

    report = {
        "inventory": inventory,
        "partition_summary": partition_summary,
        "partition_class_distribution_images": partition_dist_images,
        "partition_class_distribution_lesions": partition_dist_lesions,
        "derm7pt_overlap": overlap,
        "split_method": "Two-stage StratifiedGroupKFold by lesion_id: 7 folds reserve test (~1/7), then 6 folds split validation (~1/6 of remaining) and train.",
        "split_random_seed": 20261118,
    }
    (OUT / "split_and_overlap_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({
        "metadata_records": len(metadata),
        "physical_image_files": len(all_images),
        "missing_images": len(missing_image_ids),
        "unique_lesions": metadata["lesion_id"].replace("", pd.NA).nunique(),
        "partitions": partition_summary,
        "near_duplicate_pairs": len(near_duplicates),
        "derm7pt_exact_ids": len(overlap["exact_image_id"]),
        "derm7pt_exact_hashes": len(overlap["exact_sha256"]),
        "derm7pt_near_duplicates": len(overlap["near_duplicate"]),
        "output": str(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
