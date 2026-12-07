from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity as ssim


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
HAM_ROOT = PROJECT / "Datasets" / "HAM10000"
DERM_ROOT = PROJECT / "Datasets" / "Derm7pt"
PHASE21 = ROOT / "outputs" / "ham10000_dataset_audit"
OUT = ROOT / "outputs" / "phase_2_2"
OUT.mkdir(parents=True, exist_ok=True)

VALID = {"mel", "nv", "bcc", "akiec", "bkl", "vasc", "df"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: Path) -> int | None:
    try:
        im = Image.open(path).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.uint8)
        v = 0
        for row in range(8):
            for col in range(8):
                v = (v << 1) | int(a[row, col] < a[row, col + 1])
        return v
    except Exception:
        return None


def phash(path: Path) -> int | None:
    try:
        im = Image.open(path).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
        dct = cv_dct_1d(cv_dct_1d(a).T).T
        low = dct[:8, :8]
        median = np.median(low[1:].ravel())
        v = 0
        for row in range(8):
            for col in range(8):
                v = (v << 1) | int(low[row, col] > median)
        return v
    except Exception:
        return None


def cv_dct_1d(a: np.ndarray) -> np.ndarray:
    n = a.shape[1]
    x = np.arange(n)
    k = np.arange(n)
    basis = np.cos(np.pi / n * (x + 0.5)[None, :] * k[:, None])
    return a @ basis.T


def hamming(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return None
    return (a ^ b).bit_count()


def gray128(path: Path) -> np.ndarray | None:
    try:
        im = Image.open(path).convert("L").resize((128, 128), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32)
    except Exception:
        return None


def find_image(image_id: str, metadata_to_path: dict[str, Path]) -> Path | None:
    return metadata_to_path.get(image_id.upper())


def contact_sheet(rows: list[dict], title: str, path: Path, left_key: str, right_key: str,
                  path_left_key: str = "path_a", path_right_key: str = "path_b",
                  max_items: int = 40) -> None:
    selected = rows[:max_items]
    if not selected:
        return
    cols = 4
    rows_count = math.ceil(len(selected) / cols)
    cell_w, cell_h = 260, 290
    sheet = Image.new("RGB", (cols * cell_w, rows_count * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(selected):
        x = (i % cols) * cell_w
        y = (i // cols) * cell_h
        for offset, (key, pkey) in enumerate(((left_key, path_left_key), (right_key, path_right_key)), start=0):
            try:
                image_path = Path(row[pkey])
                im = Image.open(image_path).convert("RGB")
                im.thumbnail((118, 220))
                sx = x + 5 + offset * 125
                sheet.paste(im, (sx, y + 40))
            except Exception:
                pass
            draw.text((x + 5 + offset * 125, y + 5), str(row.get(key, ""))[:22], fill="black")
        draw.text((x + 5, y + 265),
                  f"SSIM={row.get('ssim') if row.get('ssim') is not None else 'N/A'} "
                  f"pH={row.get('phash_hamming') if row.get('phash_hamming') is not None else 'N/A'}",
                  fill="black")
    sheet.save(path)


def build_ham_index(metadata: pd.DataFrame) -> tuple[dict[str, Path], dict[str, dict]]:
    image_map: dict[str, Path] = {}
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        for path in HAM_ROOT.rglob(suffix):
            image_map[path.stem.upper()] = path
    info = metadata.set_index(metadata["image_id"].str.upper()).to_dict("index")
    return image_map, info


def main() -> None:
    start = time.time()
    metadata_path = HAM_ROOT / "HAM10000_metadata.csv"
    metadata = pd.read_csv(metadata_path, dtype=str)
    manifest = pd.read_csv(PHASE21 / "ham10000_split_manifest.csv", dtype=str)

    image_map, ham_info = build_ham_index(metadata)
    phashes: dict[str, int | None] = {}
    dhashes: dict[str, int | None] = {}
    hashes: dict[str, str] = {}
    gray: dict[str, np.ndarray | None] = {}

    for image_id in metadata["image_id"].astype(str):
        key = image_id.upper()
        path = find_image(key, image_map)
        if path is not None:
            hashes[key] = sha256(path)
            phashes[key] = phash(path)
            dhashes[key] = dhash(path)
            gray[key] = gray128(path)

    # Exact duplicate groups and internal candidate classification.
    exact_groups: dict[str, list[str]] = defaultdict(list)
    for image_id, digest in hashes.items():
        exact_groups[digest].append(image_id)
    exact_ids = {iid for ids in exact_groups.values() if len(ids) > 1 for iid in ids}

    internal_source = pd.read_csv(PHASE21 / "near_duplicate_report.csv")
    internal_rows = []
    uncertain_ids = set()
    confirmed_crosslesion = []
    for _, cand in internal_source.iterrows():
        a = str(cand["image_id_1"]).upper()
        b = str(cand["image_id_2"]).upper()
        pa, pb = find_image(a, image_map), find_image(b, image_map)
        la = str(ham_info[a]["lesion_id"]) if a in ham_info else ""
        lb = str(ham_info[b]["lesion_id"]) if b in ham_info else ""
        sha_a = hashes.get(a, "")
        sha_b = hashes.get(b, "")
        ph = hamming(phashes.get(a), phashes.get(b))
        dh = hamming(dhashes.get(a), dhashes.get(b))
        ssim_score = None
        if sha_a and sha_a == sha_b:
            compute_ssim = True
        else:
            compute_ssim = la == lb or (ph is not None and ph <= 12)
        if compute_ssim and gray.get(a) is not None and gray.get(b) is not None:
            ssim_score = round(float(ssim(gray[a], gray[b], data_range=255.0)), 6)

        if sha_a and sha_a == sha_b:
            classification = "Exact duplicate"
            confidence = "verified"
            action = "Keep because same lesion" if la == lb else "Create corrected split; do not remove automatically"
        elif ssim_score is not None and ssim_score >= 0.98 and (ph is not None and ph <= 3):
            classification = "Near duplicate or transformed copy"
            confidence = "high"
            action = "Keep because same lesion" if la == lb else "Escalate for cross-lesion leakage review"
        elif la == lb:
            if ssim_score is not None and ssim_score >= 0.90:
                classification = "Same lesion, different photograph"
                confidence = "high"
            else:
                classification = "Uncertain — requires manual review"
                confidence = "candidate"
            action = "No deletion; group remains lesion-level"
        elif ssim_score is not None and ssim_score >= 0.85:
            classification = "Uncertain — requires manual review"
            confidence = "candidate"
            action = "Manual visual review"
        else:
            classification = "Similar-looking but distinct lesion"
            confidence = "false-positive-leaning"
            action = "No action"

        if classification.startswith("Uncertain"):
            uncertain_ids.update([a, b])
        if la != lb and classification in ("Exact duplicate", "Near duplicate or transformed copy"):
            confirmed_crosslesion.append((a, b))

        with_img = {
            "image_a_filename": pa.name if pa else f"{a}.jpg",
            "image_b_filename": pb.name if pb else f"{b}.jpg",
            "sha256_a": sha_a,
            "sha256_b": sha_b,
            "lesion_id_a": la,
            "lesion_id_b": lb,
            "dx_a": str(ham_info[a]["dx"]) if a in ham_info else "",
            "dx_b": str(ham_info[b]["dx"]) if b in ham_info else "",
            "dhash_hamming": dh,
            "phash_hamming": ph,
            "ssim": ssim_score,
            "candidate_classification": classification,
            "confidence_or_verification_status": confidence,
            "recommended_action": action,
            "path_a": str(pa) if pa else "",
            "path_b": str(pb) if pb else "",
        }
        internal_rows.append(with_img)

    internal_report = pd.DataFrame(internal_rows)
    if not internal_report.empty:
        internal_report.to_csv(OUT / "HAM10000_DUPLICATE_INVESTIGATION.csv", index=False)
        uncertain = internal_report[internal_report["candidate_classification"].str.startswith("Uncertain")]
        confirmed = internal_report[internal_report["candidate_classification"].isin(
            ["Exact duplicate", "Near duplicate or transformed copy"]
        )]
        contact_sheet(uncertain.to_dict("records"), "uncertain", OUT / "uncertain_internal_contact_sheet.jpg",
                      "lesion_id_a", "lesion_id_b")
        contact_sheet(confirmed.to_dict("records"), "confirmed", OUT / "confirmed_internal_contact_sheet.jpg",
                      "image_a_filename", "image_b_filename")

    # Derm7pt partitions and dermoscopic image index.
    derm_meta = pd.read_csv(DERM_ROOT / "meta" / "meta.csv")
    train_cases = set(pd.read_csv(DERM_ROOT / "meta" / "train_indexes.csv")["indexes"].astype(int))
    valid_cases = set(pd.read_csv(DERM_ROOT / "meta" / "valid_indexes.csv")["indexes"].astype(int))
    test_cases = set(pd.read_csv(DERM_ROOT / "meta" / "test_indexes.csv")["indexes"].astype(int))

    def derm_partition(case_num: int) -> str:
        if case_num in train_cases:
            return "train"
        if case_num in valid_cases:
            return "validation"
        if case_num in test_cases:
            return "test"
        return "unassigned"

    derm_paths: dict[str, Path] = {}
    derm_case: dict[str, int] = {}
    for _, row in derm_meta.iterrows():
        case_num = int(row["case_num"])
        for column in ("clinic", "derm"):
            rel = str(row[column]).strip() if pd.notna(row[column]) else ""
            if rel:
                candidate = DERM_ROOT / "images" / rel
                if candidate.exists():
                    derm_paths[candidate.name.upper()] = candidate
                    derm_case[candidate.name.upper()] = case_num

    derm_hashes: dict[str, str] = {name: sha256(path) for name, path in derm_paths.items()}
    derm_phashes: dict[str, int | None] = {name: phash(path) for name, path in derm_paths.items()}
    derm_gray: dict[str, np.ndarray | None] = {name: gray128(path) for name, path in derm_paths.items()}

    cross_overlap = json.loads((PHASE21 / "split_and_overlap_audit.json").read_text(encoding="utf-8"))["derm7pt_overlap"]
    cross_pairs = {(r["ham_image_id"].upper(), Path(r["derm7pt_path"]).name.upper())
                   for r in cross_overlap["near_duplicate"]}
    cross_rows = []
    for ham_id, derm_name in sorted(cross_pairs):
        pa = find_image(ham_id, image_map)
        pb = derm_paths.get(derm_name)
        if pb is None:
            candidates = [p for name, p in derm_paths.items() if name == derm_name]
            pb = candidates[0] if candidates else None
        sha_a = hashes.get(ham_id, "")
        sha_b = derm_hashes.get(derm_name, sha256(pb) if pb else "")
        ph = hamming(phashes.get(ham_id), derm_phashes.get(derm_name))
        ssim_score = None
        compute_ssim = (sha_a and sha_a == sha_b) or (ph is not None and ph <= 12)
        if compute_ssim and gray.get(ham_id) is not None and pb is not None:
            gb = derm_gray.get(derm_name)
            if gb is None:
                gb = gray128(pb)
            if gb is not None:
                ssim_score = round(float(ssim(gray[ham_id], gb, data_range=255.0)), 6)

        filename_match = pb is not None and pa is not None and pa.name.upper() == pb.name.upper()
        if filename_match or (sha_a and sha_a == sha_b):
            classification = "Confirmed identical image"
            verification = "verified"
        elif ssim_score is not None and ssim_score >= 0.98 and ph is not None and ph <= 3:
            classification = "Confirmed transformed copy"
            verification = "high"
        elif ssim_score is not None and ssim_score >= 0.90:
            classification = "Potential same-lesion image"
            verification = "candidate"
        elif ssim_score is not None and ssim_score < 0.85:
            classification = "False positive"
            verification = "screening-failure"
        else:
            classification = "Uncertain"
            verification = "candidate"

        case_num = derm_case.get(derm_name)
        partition = derm_partition(case_num) if case_num is not None else "identifier-unavailable"
        ham_partition = str(manifest.loc[manifest["image_id"].str.upper() == ham_id, "partition"].iloc[0]) if (
            ham_id in set(manifest["image_id"].str.upper())
        ) else "identifier-unavailable"
        cross_rows.append({
            "ham_filename": pa.name if pa else f"{ham_id}.jpg",
            "derm7pt_filename": pb.name if pb else derm_name,
            "ham_image_id": ham_id,
            "derm7pt_case_num": case_num if case_num is not None else "",
            "filename_match": filename_match,
            "sha256_ham": sha_a,
            "sha256_derm7pt": sha_b,
            "phash_hamming": ph,
            "ssim": ssim_score,
            "classification": classification,
            "verification_status": verification,
            "ham_partition": ham_partition,
            "derm7pt_partition": partition,
            "path_ham": str(pa) if pa else "",
            "path_derm7pt": str(pb) if pb else "",
        })

    cross_report = pd.DataFrame(cross_rows)
    cross_report.to_csv(OUT / "HAM10000_DERM7PT_OVERLAP_REPORT.csv", index=False)
    cross_uncertain = cross_report[cross_report["classification"].isin(
        ["Potential same-lesion image", "Uncertain"]
    )]
    cross_confirmed = cross_report[cross_report["classification"].isin(
        ["Confirmed identical image", "Confirmed transformed copy"]
    )]
    contact_sheet(cross_uncertain.to_dict("records"), "uncertain cross", OUT / "uncertain_cross_dataset_contact_sheet.jpg",
                  "ham_image_id", "derm7pt_filename",
                  "path_ham", "path_derm7pt")
    contact_sheet(cross_confirmed.to_dict("records"), "confirmed cross", OUT / "confirmed_cross_dataset_contact_sheet.jpg",
                  "ham_image_id", "derm7pt_filename",
                  "path_ham", "path_derm7pt")

    # Split and integrity verification.
    split_lesions = manifest.groupby("lesion_id")["partition"].nunique()
    cross_partition_lesions = int(split_lesions.gt(1).sum())
    missing_files = int(sum(not find_image(str(i).upper(), image_map) for i in manifest["image_id"]))
    invalid_labels = sorted(set(manifest["dx"].dropna().str.lower()) - VALID)
    missing_labels = int(manifest["dx"].isna().sum() + manifest["dx"].eq("").sum())
    duplicate_image_ids = int(manifest["image_id"].duplicated().sum())
    distributions = manifest.groupby(["partition", "dx"]).size().to_dict()
    integrity = {
        "metadata_records": int(len(metadata)),
        "manifest_records": int(len(manifest)),
        "missing_files": missing_files,
        "duplicate_image_ids": duplicate_image_ids,
        "missing_labels": missing_labels,
        "invalid_labels": invalid_labels,
        "lesion_ids_across_partitions": cross_partition_lesions,
        "partition_distributions": {f"{p}|{d}": n for (p, d), n in distributions.items()},
        "exact_duplicate_ids": len(exact_ids),
        "exact_duplicate_groups": [
            ids for ids in exact_groups.values() if len(ids) > 1
        ],
    }
    (OUT / "integrity_checks.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")

    # SHA-256 manifest for metadata and split files.
    for name in (metadata_path, PHASE21 / "ham10000_split_manifest.csv"):
        (OUT / f"{name.name}.sha256.txt").write_text(
            f"{sha256(name)}  {name}\n", encoding="utf-8"
        )

    confirmed_internal = int((internal_report["candidate_classification"] == "Exact duplicate").sum()) if not internal_report.empty else 0
    manual_internal = int(internal_report["candidate_classification"].str.startswith("Uncertain").sum()) if not internal_report.empty else 0
    manual_cross = int(cross_report["classification"].isin(["Potential same-lesion image", "Uncertain"]).sum())
    confirmed_cross = int(cross_report["classification"].isin(
        ["Confirmed identical image", "Confirmed transformed copy"]
    ).sum())

    if cross_partition_lesions or missing_files or missing_labels or invalid_labels or duplicate_image_ids:
        readiness = "C. NOT READY"
    elif confirmed_cross:
        readiness = "C. NOT READY"
    elif confirmed_internal or manual_internal or manual_cross:
        readiness = "B. CONDITIONALLY READY"
    else:
        readiness = "A. READY FOR INDEPENDENT AUDITOR TRAINING"

    summary = {
        "status": readiness,
        "confirmed_internal_duplicate_count": confirmed_internal,
        "confirmed_cross_dataset_overlap_count": confirmed_cross,
        "manual_review_candidate_count": manual_internal + manual_cross,
        "internal_uncertain_candidate_count": manual_internal,
        "cross_dataset_uncertain_candidate_count": manual_cross,
        "integrity": integrity,
        "execution_seconds": round(time.time() - start, 2),
    }
    (OUT / "phase22_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
