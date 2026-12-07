from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CONCEPT_COLUMNS = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent.parent / "Datasets"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "outputs" / "dataset_audit" / "provenance_leakage_audit.json"
PERCEPTUAL_DISTANCE_LIMIT = 8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dct_basis(size: int = 32, coefficients: int = 8) -> np.ndarray:
    positions = np.arange(size, dtype=np.float32)
    frequencies = np.arange(coefficients, dtype=np.float32)[:, None]
    basis = np.cos(np.pi * (2 * positions + 1) * frequencies / (2 * size))
    basis[0] *= np.sqrt(1.0 / size)
    basis[1:] *= np.sqrt(2.0 / size)
    return basis


_PHASH_BASIS = _dct_basis()


def perceptual_hash(image: Image.Image) -> str:
    pixels = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    low_frequency = _PHASH_BASIS @ pixels @ _PHASH_BASIS.T
    coefficients = low_frequency.flatten()[1:]
    median = float(np.median(coefficients))
    value = 0
    for bit in coefficients > median:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _normalise_relative(value: str) -> str:
    return str(value).replace("\\", "/").strip("/").casefold()


def _read_split_assignments(dataset_root: Path, metadata_length: int):
    assignments: dict[int, str] = {}
    split_counts = {}
    for name in ("train", "valid", "test"):
        path = dataset_root / "meta" / f"{name}_indexes.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required Derm7pt split file not found: {path}")
        table = pd.read_csv(path)
        if table.empty:
            raise ValueError(f"Derm7pt split file is empty: {path}")
        column = "indexes" if "indexes" in table.columns else table.columns[0]
        values = pd.to_numeric(table[column], errors="raise").astype(int).tolist()
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate row indices in Derm7pt split: {path}")
        invalid = [value for value in values if value < 0 or value >= metadata_length]
        if invalid:
            raise ValueError(f"Out-of-range row indices in {path}: {invalid[:5]}")
        for value in values:
            if value in assignments:
                raise ValueError(
                    f"Derm7pt metadata row {value} appears in multiple split files."
                )
            assignments[value] = name
        split_counts[name] = len(values)
    return assignments, split_counts


def _inventory_derm7pt(root: Path):
    metadata_path = root / "meta" / "meta.csv"
    metadata = pd.read_csv(metadata_path)
    required = {"diagnosis", "clinic", "derm", "case_num", "case_id", *CONCEPT_COLUMNS}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(f"Derm7pt metadata is missing columns: {missing}")

    assignments, split_counts = _read_split_assignments(root, len(metadata))
    if set(assignments) != set(range(len(metadata))):
        missing_rows = sorted(set(range(len(metadata))) - set(assignments))
        raise ValueError(
            "Derm7pt train/valid/test files do not partition metadata rows; "
            f"unassigned row count={len(missing_rows)}."
        )

    records: dict[str, dict] = {}
    reference_count = 0
    resolved_counts = Counter()
    for row_index, row in metadata.iterrows():
        labels = {"diagnosis": str(row["diagnosis"])}
        labels.update({column: str(row[column]) for column in CONCEPT_COLUMNS})
        split = assignments[int(row_index)]
        for modality in ("clinic", "derm"):
            reference = row[modality]
            if pd.isna(reference):
                continue
            path = root / "images" / Path(str(reference))
            reference_count += 1
            if not path.is_file():
                raise FileNotFoundError(
                    f"Derm7pt metadata image reference cannot be resolved: {reference!r}"
                )
            key = _normalise_relative(path.relative_to(root).as_posix())
            entry = records.setdefault(
                key,
                {
                    "path": path,
                    "relative_path": path.relative_to(root).as_posix(),
                    "split_memberships": set(),
                    "modalities": set(),
                    "metadata_records": [],
                    "metadata_rows": set(),
                },
            )
            entry["split_memberships"].add(split)
            entry["modalities"].add(modality)
            entry["metadata_rows"].add(int(row_index))
            entry["metadata_records"].append(
                {
                    "split": split,
                    "modality": modality,
                    "labels": labels,
                }
            )
            resolved_counts[modality] += 1

    case_num_unique = int(metadata["case_num"].nunique(dropna=True))
    case_id_nonnull = int(metadata["case_id"].notna().sum())
    case_id_unique = int(metadata["case_id"].nunique(dropna=True))
    case_id_duplicate_values = int(
        metadata.loc[metadata["case_id"].notna(), "case_id"].duplicated().sum()
    )
    split_by_case = defaultdict(set)
    for row_index, row in metadata.iterrows():
        split_by_case[str(row["case_num"])].add(assignments[int(row_index)])
    cross_split_cases = sum(len(splits) > 1 for splits in split_by_case.values())
    duplicate_case_nums = int(metadata["case_num"].duplicated().sum())

    return list(records.values()), {
        "metadata_file": "meta/meta.csv",
        "metadata_rows": int(len(metadata)),
        "image_references": reference_count,
        "resolved_image_references_by_modality": dict(resolved_counts),
        "unique_case_num_count": case_num_unique,
        "duplicate_case_num_rows": duplicate_case_nums,
        "case_id_non_null_count": case_id_nonnull,
        "case_id_unique_non_null_count": case_id_unique,
        "case_id_duplicate_non_null_count": case_id_duplicate_values,
        "patient_identifier_available_for_all_cases": False,
        "split_counts": split_counts,
        "metadata_rows_by_split": split_counts,
        "case_num_cross_split_count": cross_split_cases,
        "concept_label_columns": CONCEPT_COLUMNS,
        "concept_missing_values": {
            column: int(metadata[column].isna().sum()) for column in CONCEPT_COLUMNS
        },
        "diagnosis_missing_values": int(metadata["diagnosis"].isna().sum()),
        "case_id_values_included": False,
    }


def _inventory_ham10000(root: Path):
    metadata_path = root / "HAM10000_metadata.csv"
    metadata = pd.read_csv(metadata_path)
    required = {"image_id", "lesion_id", "dx"}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(f"HAM10000 metadata is missing columns: {missing}")

    paths_by_stem = defaultdict(list)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            paths_by_stem[path.stem.casefold()].append(path)

    records = []
    seen_ids = set()
    for _, row in metadata.iterrows():
        image_id = str(row["image_id"])
        key = image_id.casefold()
        if key in seen_ids:
            raise ValueError(f"Repeated HAM10000 image_id in metadata: {image_id}")
        seen_ids.add(key)
        candidates = paths_by_stem.get(key, [])
        if len(candidates) != 1:
            raise ValueError(
                f"HAM10000 image_id {image_id} resolves to {len(candidates)} files."
            )
        records.append(
            {
                "path": candidates[0],
                "relative_path": candidates[0].relative_to(root).as_posix(),
                "split_memberships": set(),
                "labels": {"diagnosis": str(row["dx"])},
                "modalities": {"dermoscopic"},
                "metadata_rows": set(),
            }
        )

    lesions = metadata.groupby("lesion_id", dropna=False).size()
    multiple_image_lesions = int((lesions > 1).sum())
    return records, {
        "metadata_file": "HAM10000_metadata.csv",
        "metadata_rows": int(len(metadata)),
        "unique_image_id_count": int(metadata["image_id"].nunique()),
        "unique_lesion_id_count": int(metadata["lesion_id"].nunique()),
        "lesions_with_multiple_images": multiple_image_lesions,
        "max_images_per_lesion": int(lesions.max()),
        "patient_identifier_column_present": "patient_id" in metadata.columns,
        "split_assignments_present": False,
        "split_counts": {},
        "diagnosis_counts": {
            str(key): int(value)
            for key, value in metadata["dx"].value_counts(dropna=False).sort_index().items()
        },
        "diagnosis_type_counts": {
            str(key): int(value)
            for key, value in metadata["dx_type"].value_counts(dropna=False).sort_index().items()
        }
        if "dx_type" in metadata.columns
        else {},
        "concept_label_columns": [],
        "lesion_identifiers_included": False,
    }


def _inventory_isic(root: Path):
    records = []
    class_counts = defaultdict(Counter)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative_parts = path.relative_to(root).parts
        split_position = next(
            (index for index, part in enumerate(relative_parts) if part in {"Train", "Test"}),
            None,
        )
        split = relative_parts[split_position] if split_position is not None else None
        label = (
            relative_parts[split_position + 1]
            if split_position is not None and len(relative_parts) > split_position + 2
            else None
        )
        if split in {"Train", "Test"} and label is not None:
            class_counts[split][label] += 1
        else:
            split = None
            label = None
        records.append(
            {
                "path": path,
                "relative_path": path.relative_to(root).as_posix(),
                "split_memberships": {split} if split else set(),
                "labels": {"diagnosis_folder": label} if label else {},
                "modalities": {"dermoscopic"},
                "metadata_rows": set(),
            }
        )

    return records, {
        "folder_name": root.name,
        "metadata_file": None,
        "release_identity": "unverified; directory label is not treated as an official release identifier",
        "split_counts": {
            split: int(sum(counts.values()))
            for split, counts in sorted(class_counts.items())
        },
        "class_counts_by_split": {
            split: {label: int(count) for label, count in sorted(counts.items())}
            for split, counts in sorted(class_counts.items())
        },
        "patient_or_lesion_identifier_columns": [],
        "concept_label_columns": [],
        "licensing_sidecars_found": [],
    }


def _image_manifest_record(dataset: str, root: Path, record: dict):
    path = record["path"]
    with Image.open(path) as image:
        width, height = image.size
        phash = perceptual_hash(image)
        image_format = image.format
        canonical_rgb = image.convert("RGB").tobytes()
    pixel_digest = hashlib.sha256()
    pixel_digest.update(f"{width}x{height}:".encode("ascii"))
    pixel_digest.update(canonical_rgb)
    result = {
        "dataset": dataset,
        "relative_path": record["relative_path"],
        "width": int(width),
        "height": int(height),
        "format": image_format,
        "byte_size": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "decoded_rgb_pixel_sha256": pixel_digest.hexdigest(),
        "phash64": phash,
        "split_memberships": sorted(record["split_memberships"]),
        "labels": record.get("labels", {}),
        "modalities": sorted(record["modalities"]),
        "metadata_record_count": len(record["metadata_rows"]),
    }
    if "metadata_records" in record:
        result["metadata_records"] = record["metadata_records"]
    return result


def _partition_hash(hash_value: int, start: int, width: int) -> int:
    return (hash_value >> start) & ((1 << width) - 1)


def _perceptual_candidates(records: list[dict], max_distance: int = PERCEPTUAL_DISTANCE_LIMIT):
    by_hash = defaultdict(list)
    for index, record in enumerate(records):
        by_hash[int(record["phash64"], 16)].append(index)
    unique_hashes = sorted(by_hash)
    partitions = max_distance + 1
    base_width, remainder = divmod(64, partitions)
    chunks = []
    position = 0
    for chunk_index in range(partitions):
        width = base_width + (1 if chunk_index < remainder else 0)
        chunks.append((position, width))
        position += width

    candidate_hash_pairs = set()
    for start, width in chunks:
        buckets = defaultdict(list)
        for value in unique_hashes:
            buckets[_partition_hash(value, start, width)].append(value)
        for values in buckets.values():
            if len(values) < 2:
                continue
            for left, right in itertools.combinations(values, 2):
                candidate_hash_pairs.add((left, right))

    pairs = []
    for indices in by_hash.values():
        if len(indices) > 1:
            pairs.extend((left, right, 0) for left, right in itertools.combinations(indices, 2))
    for left_hash, right_hash in sorted(candidate_hash_pairs):
        distance = (left_hash ^ right_hash).bit_count()
        if distance > max_distance:
            continue
        for left_index in by_hash[left_hash]:
            for right_index in by_hash[right_hash]:
                pairs.append((left_index, right_index, distance))
    return pairs


def _duplicate_groups(records: list[dict], key: str):
    groups = defaultdict(list)
    for record in records:
        groups[record[key]].append(record)
    return [group for group in groups.values() if len(group) > 1]


def _group_output(group: list[dict], distance: int | None = None):
    result = {
        "members": [
            {
                "dataset": record["dataset"],
                "relative_path": record["relative_path"],
                "sha256": record["sha256"],
                "decoded_rgb_pixel_sha256": record["decoded_rgb_pixel_sha256"],
                "phash64": record["phash64"],
                "split_memberships": record["split_memberships"],
                "labels": record.get("labels", {}),
            }
            for record in group
        ]
    }
    if distance is not None:
        result["max_candidate_edge_hamming_distance"] = distance
        result["evidence_class"] = (
            "probable_visual_match" if distance <= 4 else "possible_visual_match_review_required"
        )
    return result


def _make_exact_hash_groups(records: list[dict]):
    groups = _duplicate_groups(records, "sha256")
    results = []
    for group in groups:
        results.append(_group_output(group))
    return results


def _make_phash_groups(records: list[dict]):
    edges = [
        (left, right, distance)
        for left, right, distance in _perceptual_candidates(records)
        if records[left]["decoded_rgb_pixel_sha256"]
        != records[right]["decoded_rgb_pixel_sha256"]
    ]
    adjacency = defaultdict(set)
    edge_distances = {}
    for left, right, distance in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
        edge_distances[(min(left, right), max(left, right))] = distance

    seen = set()
    results = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        stack = [start]
        component = []
        seen.add(start)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        group = [records[index] for index in sorted(component)]
        maximum_edge = max(
            edge_distances[(min(left, right), max(left, right))]
            for left in component
            for right in adjacency[left]
            if right in component
        )
        output = _group_output(group, maximum_edge)
        output["pairwise_candidate_edges"] = sum(len(adjacency[index]) for index in component) // 2
        member_index = {global_index: local_index for local_index, global_index in enumerate(sorted(component))}
        output["candidate_edges"] = [
            {
                "left_member_index": member_index[left],
                "right_member_index": member_index[right],
                "hamming_distance": distance,
            }
            for (left, right), distance in sorted(edge_distances.items())
            if left in member_index and right in member_index
        ]
        results.append(output)
    return results


def _split_pair_summaries(groups: list[dict]):
    summary = Counter()
    examples = defaultdict(list)
    for group in groups:
        members = group["members"]
        edges = group.get("candidate_edges")
        member_pairs = (
            ((members[edge["left_member_index"]], members[edge["right_member_index"]]) for edge in edges)
            if edges is not None
            else itertools.combinations(members, 2)
        )
        for left, right in member_pairs:
            left_splits = left["split_memberships"]
            right_splits = right["split_memberships"]
            for left_split in left_splits:
                for right_split in right_splits:
                    if left_split != right_split:
                        split_pair = tuple(sorted((left_split, right_split)))
                        split_pair_name = f"{split_pair[0]}/{split_pair[1]}"
                        summary[split_pair_name] += 1
                        if len(examples[split_pair_name]) < 30:
                            examples[split_pair_name].append(
                                {
                                    "left": {
                                        "dataset": left["dataset"],
                                        "relative_path": left["relative_path"],
                                        "split": left_split,
                                    },
                                    "right": {
                                        "dataset": right["dataset"],
                                        "relative_path": right["relative_path"],
                                        "split": right_split,
                                    },
                                    "evidence_class": group.get(
                                        "evidence_class", "byte_identical_file"
                                    ),
                                    "max_candidate_edge_hamming_distance": group.get(
                                        "max_candidate_edge_hamming_distance", 0
                                    ),
                                }
                            )
    return {
        "pair_counts_by_cross_split": dict(summary),
        "examples_capped_at_30_per_pair": dict(examples),
    }


def _filename_stem_matches(records_by_dataset):
    by_dataset_stem = {}
    for dataset, records in records_by_dataset.items():
        index = defaultdict(list)
        for record in records:
            index[Path(record["relative_path"]).stem.casefold()].append(record)
        by_dataset_stem[dataset] = index

    left_index = by_dataset_stem["HAM10000"]
    right_index = by_dataset_stem["ISIC"]
    matches = []
    distance_counts = Counter()
    pixel_equal_count = 0
    sha_equal_count = 0
    for stem in sorted(set(left_index) & set(right_index)):
        for left in left_index[stem]:
            for right in right_index[stem]:
                distance = hamming_distance(left["phash64"], right["phash64"])
                pixels_equal = (
                    left["decoded_rgb_pixel_sha256"]
                    == right["decoded_rgb_pixel_sha256"]
                )
                bytes_equal = left["sha256"] == right["sha256"]
                pixel_equal_count += pixels_equal
                sha_equal_count += bytes_equal
                distance_counts[
                    "0" if distance == 0 else "1-4" if distance <= 4 else "5-8" if distance <= 8 else ">8"
                ] += 1
                matches.append(
                    {
                        "filename_stem": stem,
                        "HAM10000_relative_path": left["relative_path"],
                        "ISIC_relative_path": right["relative_path"],
                        "sha256_equal": bytes_equal,
                        "decoded_rgb_pixels_equal": pixels_equal,
                        "phash_hamming_distance": distance,
                        "interpretation": (
                            "verified_decoded_pixel_match" if pixels_equal else
                            "probable_visual_match" if distance <= 4 else
                            "possible_visual_match_review_required" if distance <= 8 else
                            "stem_match_only_visual_match_not_confirmed"
                        ),
                    }
                )
    return {
        "shared_filename_stem_count": len(set(left_index) & set(right_index)),
        "shared_filename_stem_pair_count": len(matches),
        "byte_identical_pair_count": sha_equal_count,
        "decoded_rgb_pixel_identical_pair_count": pixel_equal_count,
        "perceptual_distance_counts": dict(distance_counts),
        "matches": matches,
        "filename_stem_is_not_treated_as_image_or_patient_identity": True,
    }


def _visual_similarity_review(groups, dataset_roots):
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return {
            "status": "NOT_RUN",
            "reason": "scikit-image is not installed; pHash candidates remain unreviewed.",
            "cross_split_candidate_pair_count": 0,
            "pairs": [],
        }

    seen_pairs = set()
    pairs = []
    image_cache = {}
    for group in groups:
        members = group["members"]
        for edge in group["candidate_edges"]:
            left = members[edge["left_member_index"]]
            right = members[edge["right_member_index"]]
            is_cross_dataset = left["dataset"] != right["dataset"]
            is_cross_split = (
                left["dataset"] == right["dataset"]
                and bool(left["split_memberships"])
                and bool(right["split_memberships"])
                and set(left["split_memberships"]) != set(right["split_memberships"])
            )
            labels_differ = (
                left["dataset"] == right["dataset"] == "ISIC"
                and left["labels"].get("diagnosis_folder")
                != right["labels"].get("diagnosis_folder")
            )
            if not (is_cross_dataset or is_cross_split or labels_differ):
                continue
            pair_key = tuple(
                sorted(
                    (
                        (left["dataset"], left["relative_path"]),
                        (right["dataset"], right["relative_path"]),
                    )
                )
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            pixels = []
            for member in (left, right):
                cache_key = (member["dataset"], member["relative_path"])
                if cache_key not in image_cache:
                    image_path = dataset_roots[member["dataset"]] / member["relative_path"]
                    with Image.open(image_path) as image:
                        grayscale = image.convert("L").resize(
                            (256, 256), Image.Resampling.LANCZOS
                        )
                        image_cache[cache_key] = np.asarray(grayscale, dtype=np.uint8)
                pixels.append(image_cache[cache_key])
            score = float(
                structural_similarity(pixels[0], pixels[1], data_range=255)
            )
            category = (
                "cross_dataset"
                if is_cross_dataset
                else "same_dataset_cross_split"
                if is_cross_split
                else "ISIC_cross_class_same_split"
            )
            dataset_pair = "+".join(sorted((left["dataset"], right["dataset"])))
            pairs.append(
                {
                    "category": category,
                    "dataset_pair": dataset_pair,
                    "left_relative_path": left["relative_path"],
                    "left_dataset": left["dataset"],
                    "left_split": left["split_memberships"],
                    "left_label": left["labels"],
                    "right_relative_path": right["relative_path"],
                    "right_dataset": right["dataset"],
                    "right_split": right["split_memberships"],
                    "right_label": right["labels"],
                    "phash_hamming_distance": edge["hamming_distance"],
                    "grayscale_ssim_256": score,
                }
            )

    by_category = defaultdict(list)
    for pair in pairs:
        by_category[f"{pair['category']}:{pair['dataset_pair']}"].append(pair)
    category_summaries = {}
    for category, category_pairs in sorted(by_category.items()):
        scores = [pair["grayscale_ssim_256"] for pair in category_pairs]
        category_summaries[category] = {
            "candidate_pair_count": len(category_pairs),
            "ssim_at_least_0_95_count": sum(score >= 0.95 for score in scores),
            "ssim_at_least_0_80_count": sum(score >= 0.80 for score in scores),
            "ssim_below_0_80_count": sum(score < 0.80 for score in scores),
            "minimum_ssim": min(scores) if scores else None,
            "median_ssim": float(np.median(scores)) if scores else None,
            "maximum_ssim": max(scores) if scores else None,
            "hamming_distance_counts": {
                str(distance): sum(
                    pair["phash_hamming_distance"] == distance
                    for pair in category_pairs
                )
                for distance in sorted(
                    {pair["phash_hamming_distance"] for pair in category_pairs}
                )
            },
        }
    return {
        "status": "COMPLETED",
        "method": "scikit-image structural_similarity on grayscale 256x256 Lanczos-resized images; this is a visual similarity measure, not identity or patient evidence",
        "categories": category_summaries,
        "likely_visual_match_pairs_ssim_at_least_0_80": [
            pair for pair in pairs if pair["grayscale_ssim_256"] >= 0.80
        ],
        "pairs": pairs,
    }


def _license_evidence(dataset_root: Path, dataset: str):
    candidates = []
    for path in dataset_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".html", ".pdf"}:
            if any(token in path.name.casefold() for token in ("readme", "license", "licence", "terms", "citation")):
                candidates.append(path)
    archive_name = {"HAM10000": "HAM10000.zip", "ISIC": "ISIC.zip"}.get(dataset)
    archive_candidates = (
        [
            dataset_root.parent / archive_name,
            dataset_root.parent.parent / archive_name,
        ]
        if archive_name
        else []
    )
    archive_path = next((path for path in archive_candidates if path.is_file()), None)
    archive_evidence = None
    if archive_path is not None and archive_path.is_file():
        try:
            with ZipFile(archive_path) as archive:
                members = archive.namelist()
        except BadZipFile:
            members = []
            archive_evidence = {
                "relative_path": archive_path.name,
                "byte_size": archive_path.stat().st_size,
                "valid_zip_central_directory": False,
            }
        if archive_evidence is None:
            sidecars = [
                name
                for name in members
                if Path(name).suffix.lower() in {".txt", ".md", ".pdf", ".csv", ".json"}
                or any(
                    token in Path(name).name.casefold()
                    for token in ("readme", "license", "licence", "terms", "citation")
                )
            ]
            archive_evidence = {
                "relative_path": archive_path.name,
                "byte_size": archive_path.stat().st_size,
                "valid_zip_central_directory": True,
                "member_count": len(members),
                "provenance_or_license_sidecar_members": sidecars,
            }
    if dataset == "Derm7pt":
        readme = dataset_root / "README.txt"
        evidence = readme.read_text(encoding="utf-8", errors="replace") if readme.is_file() else ""
        return {
            "sidecars": [path.relative_to(dataset_root).as_posix() for path in candidates],
            "readme_excerpt": evidence[:2500],
            "archive_evidence": archive_evidence,
            "status": "local README explicitly states academic research use, non-redistribution, rights holder, and CC BY-NC-ND 4.0",
        }
    return {
        "sidecars": [path.relative_to(dataset_root).as_posix() for path in candidates],
        "archive_evidence": archive_evidence,
        "status": "no local licensing/terms evidence found in extracted dataset directory",
    }


def build_audit(dataset_root: Path):
    derm_root = dataset_root / "Derm7pt"
    ham_root = dataset_root / "HAM10000"
    isic_parent = dataset_root / "ISIC"
    isic_candidates = [path for path in isic_parent.iterdir() if path.is_dir()]
    if not isic_candidates:
        raise FileNotFoundError(f"No extracted ISIC-named image collection under {isic_parent}")
    isic_root = isic_candidates[0] if len(isic_candidates) == 1 else isic_parent

    for root in (derm_root, ham_root, isic_root):
        if not root.is_dir():
            raise FileNotFoundError(f"Required dataset directory not found: {root}")

    derm_records, derm_meta = _inventory_derm7pt(derm_root)
    ham_records, ham_meta = _inventory_ham10000(ham_root)
    isic_records, isic_meta = _inventory_isic(isic_root)
    all_records = [
        _image_manifest_record(name, root, record)
        for name, root, records in (
            ("Derm7pt", derm_root, derm_records),
            ("HAM10000", ham_root, ham_records),
            ("ISIC", isic_root, isic_records),
        )
        for record in records
    ]
    manifest_index = defaultdict(list)
    for record in all_records:
        manifest_index[record["dataset"]].append(record)

    exact_groups = _make_exact_hash_groups(all_records)
    pixel_groups = [
        _group_output(group)
        for group in _duplicate_groups(all_records, "decoded_rgb_pixel_sha256")
    ]
    perceptual_groups = _make_phash_groups(all_records)
    exact_split_findings = _split_pair_summaries(exact_groups)
    pixel_split_findings = _split_pair_summaries(pixel_groups)
    perceptual_split_findings = _split_pair_summaries(perceptual_groups)
    shared_stems = _filename_stem_matches(manifest_index)

    exact_group_counts = Counter()
    for group in exact_groups:
        datasets = sorted({member["dataset"] for member in group["members"]})
        exact_group_counts["+".join(datasets)] += 1
    pixel_group_counts = Counter()
    for group in pixel_groups:
        datasets = sorted({member["dataset"] for member in group["members"]})
        pixel_group_counts["+".join(datasets)] += 1
    visual_group_counts = Counter()
    for group in perceptual_groups:
        datasets = sorted({member["dataset"] for member in group["members"]})
        visual_group_counts["+".join(datasets)] += 1

    isic_exact_groups = [
        group for group in pixel_groups
        if all(member["dataset"] == "ISIC" for member in group["members"])
    ]
    isic_cross_class_groups = 0
    isic_train_test_groups = 0
    for group in isic_exact_groups:
        labels = {
            member["labels"].get("diagnosis_folder")
            for member in group["members"]
        }
        splits = {
            split
            for member in group["members"]
            for split in member["split_memberships"]
        }
        isic_cross_class_groups += len(labels) > 1
        isic_train_test_groups += {"Train", "Test"}.issubset(splits)
    visual_review = _visual_similarity_review(
        perceptual_groups,
        {"Derm7pt": derm_root, "HAM10000": ham_root, "ISIC": isic_root},
    )

    datasets = {}
    for name, root, metadata_summary in (
        ("Derm7pt", derm_root, derm_meta),
        ("HAM10000", ham_root, ham_meta),
        ("ISIC", isic_root, isic_meta),
    ):
        evidence = _license_evidence(root, name)
        label_counts = defaultdict(Counter)
        for record in manifest_index[name]:
            if record["labels"]:
                for key, value in record["labels"].items():
                    label_counts[key][value] += 1
            for metadata_record in record.get("metadata_records", []):
                for key, value in metadata_record["labels"].items():
                    label_counts[key][value] += 1
        datasets[name] = {
            "root_relative_to_dataset_parent": root.name,
            "image_file_count": len(manifest_index[name]),
            "image_inventory": manifest_index[name],
            "metadata_summary": metadata_summary,
            "label_counts": {
                key: dict(sorted(counts.items())) for key, counts in sorted(label_counts.items())
            },
            "licensing_evidence": evidence,
        }

    return {
        "audit_date": date.today().isoformat(),
        "method": {
            "scope": "extracted local image files only; no downloads, source-image writes, model execution, or restricted reviewer mappings",
            "image_extensions": sorted(IMAGE_EXTENSIONS),
            "sha256": "SHA-256 over original file bytes",
            "decoded_rgb_pixel_sha256": "SHA-256 over width, height, and canonical decoded RGB pixel bytes; exact pixel identity does not establish patient identity",
            "perceptual_hash": "64-bit DCT pHash computed from 32x32 grayscale Lanczos resize; candidate threshold <=8 Hamming bits",
            "perceptual_candidate_interpretation": {
                "0-4": "probable visual match requiring review; not proof of same patient or lesion",
                "5-8": "possible visual match requiring review; not proof of same patient or lesion",
                "greater_than_8": "not reported as a perceptual candidate",
            },
            "filename_stem_policy": "filename stems are recorded only as a separate identifier-overlap signal and never treated as proof of image identity",
            "identifier_policy": "raw lesion_id and case_id values are not emitted; aggregate counts and source-relative image paths are retained",
        },
        "datasets": datasets,
        "duplicate_analysis": {
            "exact_byte_identical_group_count": len(exact_groups),
            "exact_groups_by_dataset_membership": dict(exact_group_counts),
            "exact_byte_identical_groups": exact_groups,
            "exact_decoded_rgb_pixel_group_count": len(pixel_groups),
            "decoded_pixel_groups_by_dataset_membership": dict(pixel_group_counts),
            "exact_decoded_rgb_pixel_groups": pixel_groups,
            "isic_exact_pixel_duplicate_group_count": len(isic_exact_groups),
            "isic_exact_pixel_cross_class_group_count": int(isic_cross_class_groups),
            "isic_exact_pixel_train_test_group_count": int(isic_train_test_groups),
            "perceptual_candidate_group_count": len(perceptual_groups),
            "perceptual_groups_by_dataset_membership": dict(visual_group_counts),
            "perceptual_candidate_groups": perceptual_groups,
            "HAM10000_ISIC_shared_filename_stems": shared_stems,
            "exact_split_leakage": exact_split_findings,
            "exact_decoded_pixel_split_leakage": pixel_split_findings,
            "perceptual_candidate_split_leakage": perceptual_split_findings,
        },
        "visual_similarity_review": {
            "perceptual_candidate_review": visual_review,
            "interpretation": "SSIM below 0.80 does not support a likely visual duplicate under this comparison; pHash candidates remain heuristic and do not establish patient identity.",
        },
        "provenance_findings": {
            "Derm7pt": {
                "source_evidence": "local Derm7pt README calls this the 7-point criteria dataset and links derm.cs.sfu.ca and the derm7pt code repository",
                "release_identity": "Derm7pt as stated by the local README; no independent release checksum or exact edition recorded",
                "license_evidence": "local README states academic research use, no redistribution, rights retained by Dr. Giuseppe Argenziano, and CC BY-NC-ND 4.0",
                "split_evidence": "local meta/train_indexes.csv, valid_indexes.csv, and test_indexes.csv; row-position partitions checked by this audit",
            },
            "HAM10000": {
                "source_evidence": "local folder name, HAM10000_metadata.csv, and ISIC-style image IDs; no source manifest or citation/license sidecar found in extracted folder",
                "release_identity": "probable HAM10000 based on local name and metadata schema; provenance chain and exact release not independently verified",
                "license_evidence": "unresolved; no local terms or license sidecar found",
                "split_evidence": "no train/validation/test assignment found in local extracted files; image part directories are not treated as data splits",
            },
            "ISIC": {
                "source_evidence": "local folder name and class-folder organization only; no official release/version identifier or source manifest found",
                "release_identity": "unresolved; not assumed to be a specific official ISIC release",
                "license_evidence": "unresolved; no local terms or license sidecar found",
                "split_evidence": "Train/Test folder names recorded as local assignments; no external split manifest found",
            },
        },
        "limitations": [
            "A visual or byte-level image match does not establish patient identity.",
            "HAM10000 lesion identifiers are dataset-local and do not provide patient identity or cross-dataset linkage.",
            "Derm7pt case_num is a row/case identifier, not confirmed patient identity; case_id is sparse.",
            "The ISIC-named collection has no patient or lesion metadata locally, so patient-level split leakage cannot be assessed.",
            "Near-duplicate findings depend on the chosen pHash algorithm and threshold and require review.",
            "No restricted reviewer-to-case mapping or other private reviewer mapping was read or emitted.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Read-only provenance, image duplicate, and split-leakage audit for local skin-image datasets."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing audit result at --output.",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Audit output already exists: {args.output}. "
            "Choose another --output or pass --overwrite explicitly."
        )
    audit = build_audit(args.dataset_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote read-only dataset audit: {args.output}")
    for name, result in audit["datasets"].items():
        print(f"{name}: {result['image_file_count']} image files")
    duplicates = audit["duplicate_analysis"]
    print("Exact byte-identical groups:", duplicates["exact_byte_identical_group_count"])
    print("Perceptual candidate groups:", duplicates["perceptual_candidate_group_count"])
    print(
        "Shared HAM10000/ISIC filename stems:",
        duplicates["HAM10000_ISIC_shared_filename_stems"]["shared_filename_stem_pair_count"],
    )


if __name__ == "__main__":
    main()
