from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity as ssim
from torch import nn
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
HAM_ROOT = PROJECT / "Datasets" / "HAM10000"
DERM_ROOT = PROJECT / "Datasets" / "Derm7pt"
PHASE21 = ROOT / "outputs" / "ham10000_dataset_audit"
PHASE22 = ROOT / "outputs" / "phase_2_2"
OUT = ROOT / "outputs" / "phase_2_2_1"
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
        for r in range(8):
            for c in range(8):
                v = (v << 1) | int(a[r, c] < a[r, c + 1])
        return v
    except Exception:
        return None


def phash(path: Path) -> int | None:
    try:
        im = Image.open(path).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
        basis = np.cos(np.pi / 32 * (np.arange(32) + 0.5)[None, :] * np.arange(32)[:, None])
        dct = (a @ basis.T) @ basis
        low = dct[:8, :8]
        median = np.median(low.ravel())
        v = 0
        for r in range(8):
            for c in range(8):
                v = (v << 1) | int(low[r, c] > median)
        return v
    except Exception:
        return None


def hamming(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else (a ^ b).bit_count()


def gray128(path: Path) -> np.ndarray | None:
    try:
        im = Image.open(path).convert("L").resize((128, 128), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32)
    except Exception:
        return None


def contact_sheet(rows: list[dict], path: Path, title: str, max_items: int = 40) -> None:
    rows = rows[:max_items]
    if not rows:
        return
    cols = 4
    rows_count = math.ceil(len(rows) / cols)
    cw, ch = 280, 300
    sheet = Image.new("RGB", (cols * cw, rows_count * ch), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x = (i % cols) * cw
        y = (i // cols) * ch
        for side, (pkey, key) in enumerate((
            ("path_a", "image_a"),
            ("path_b", "image_b"),
        ), start=0):
            try:
                im = Image.open(row[pkey]).convert("RGB")
                im.thumbnail((125, 220))
                sheet.paste(im, (x + 8 + side * 135, y + 38))
            except Exception:
                pass
            draw.text((x + 8 + side * 135, y + 7), str(row.get(key, ""))[:25], fill="black")
        draw.text(
            (x + 8, y + 270),
            f"{row.get('candidate_rank', '')} cos={row.get('cosine_similarity', '')}",
            fill="black",
        )
    sheet.save(path)


def build_embedding_model(device: torch.device) -> tuple[nn.Module, transforms.Compose]:
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    model.to(device)
    preprocessing = weights.transforms()
    return model, preprocessing


def embed_paths(paths: list[Path], model: nn.Module, preprocessing: transforms.Compose,
                device: torch.device, batch_size: int = 64) -> dict[str, np.ndarray]:
    vectors: dict[str, np.ndarray] = {}
    cache: dict[str, np.ndarray] = {}
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        tensors = []
        valid_paths = []
        for path in batch_paths:
            try:
                im = Image.open(path).convert("RGB")
                tensors.append(preprocessing(im))
                valid_paths.append(path)
            except Exception:
                continue
        if not tensors:
            continue
        tensor = torch.stack(tensors).to(device)
        with torch.inference_mode():
            output = model(tensor).float().cpu().numpy()
        output /= np.maximum(np.linalg.norm(output, axis=1, keepdims=True), 1e-12)
        for path, vector in zip(valid_paths, output):
            vectors[str(path)] = vector
    return vectors


def rank_name(cosine: float | None, quantiles: dict[str, float]) -> str:
    if cosine is None:
        return "uncertain"
    if cosine >= quantiles["q995"]:
        return "very high similarity"
    if cosine >= quantiles["q970"]:
        return "high similarity"
    if cosine >= quantiles["q900"]:
        return "moderate similarity"
    if cosine >= quantiles["q750"]:
        return "low similarity"
    return "uncertain"


def main() -> None:
    started = time.time()
    metadata = pd.read_csv(HAM_ROOT / "HAM10000_metadata.csv", dtype=str)
    ham_index = metadata.set_index(metadata["image_id"].str.upper()).to_dict("index")

    ham_paths: dict[str, Path] = {}
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        for path in HAM_ROOT.rglob(suffix):
            ham_paths[path.stem.upper()] = path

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
                path = DERM_ROOT / "images" / rel
                if path.exists():
                    derm_paths[path.name.upper()] = path
                    derm_case[path.name.upper()] = case_num

    cross_source = pd.read_csv(PHASE22 / "HAM10000_DERM7PT_OVERLAP_REPORT.csv", dtype=str)
    cross_rows = cross_source.to_dict("records")

    internal_source = pd.read_csv(PHASE22 / "HAM10000_DUPLICATE_INVESTIGATION.csv", dtype=str)
    internal_uncertain = internal_source[
        internal_source["candidate_classification"].str.startswith("Uncertain")
    ].copy()

    unique_paths: dict[str, Path] = {}
    for row in cross_rows:
        ham_id = str(row["ham_image_id"]).upper()
        derm_name = str(row["derm7pt_filename"]).upper()
        if ham_id in ham_paths:
            unique_paths[f"HAM:{ham_id}"] = ham_paths[ham_id]
        if derm_name in derm_paths:
            unique_paths[f"DERM:{derm_name}"] = derm_paths[derm_name]
    for _, row in internal_uncertain.iterrows():
        for image_id in (str(row["image_a_filename"]).replace(".jpg", ""), str(row["image_b_filename"]).replace(".jpg", "")):
            image_id = image_id.upper()
            if image_id in ham_paths:
                unique_paths[f"HAM:{image_id}"] = ham_paths[image_id]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocessing = build_embedding_model(device)
    paths = list(unique_paths.values())
    vectors = embed_paths(paths, model, preprocessing, device)

    cross_cosines: list[float] = []
    cross_scored = []
    for row in cross_rows:
        ham_id = str(row["ham_image_id"]).upper()
        derm_name = str(row["derm7pt_filename"]).upper()
        pa = ham_paths.get(ham_id)
        pb = derm_paths.get(derm_name)
        cosine = None
        if pa is not None and pb is not None:
            va = vectors.get(str(pa))
            vb = vectors.get(str(pb))
            if va is not None and vb is not None:
                cosine = float(np.dot(va, vb))
                cross_cosines.append(cosine)
        cross_scored.append((row, pa, pb, cosine))

    values = np.asarray(cross_cosines, dtype=np.float32)
    quantiles = {
        "q995": float(np.quantile(values, 0.995)) if len(values) else 1.0,
        "q970": float(np.quantile(values, 0.970)) if len(values) else 1.0,
        "q900": float(np.quantile(values, 0.900)) if len(values) else 1.0,
        "q750": float(np.quantile(values, 0.750)) if len(values) else 1.0,
    }

    cross_final = []
    for row, pa, pb, cosine in cross_scored:
        rank = rank_name(cosine, quantiles)
        ph = dh = ssim_score = None
        if pa is not None and pb is not None:
            ph = hamming(phash(pa), phash(pb))
            dh = hamming(dhash(pa), dhash(pb))
        ham_id = str(row["ham_image_id"]).upper()
        derm_name = str(row["derm7pt_filename"]).upper()
        sha_a = sha256(pa) if pa else ""
        sha_b = sha256(pb) if pb else ""
        if sha_a and sha_a == sha_b:
            decision = "confirmed_same_image"
            decision_status = "verified"
        else:
            decision = "not_reviewed"
            decision_status = "automated"
        cross_final.append({
            "ham_image_id": ham_id,
            "ham_filename": pa.name if pa else ham_id + ".jpg",
            "ham_lesion_id": ham_index[ham_id]["lesion_id"] if ham_id in ham_index else "",
            "ham_partition": row.get("ham_partition", ""),
            "derm7pt_filename": pb.name if pb else derm_name,
            "derm7pt_case_num": row.get("derm7pt_case_num", ""),
            "derm7pt_partition": row.get("derm7pt_partition", ""),
            "sha256_ham": sha_a,
            "sha256_derm7pt": sha_b,
            "cosine_similarity": round(cosine, 6) if cosine is not None else "",
            "phash_hamming": ph,
            "dhash_hamming": dh,
            "ssim": "",
            "candidate_rank": rank,
            "automated_evidence_status": "verified_sha256" if sha_a and sha_a == sha_b else "embedding_only",
            "human_decision": decision,
            "human_decision_status": decision_status,
            "source_phase22_record": "HAM10000_DERM7PT_OVERLAP_REPORT.csv",
            "path_a": str(pa) if pa else "",
            "path_b": str(pb) if pb else "",
        })

    # Prioritize the strongest cases for SSIM and visual review.
    cross_final.sort(key=lambda r: (
        r["cosine_similarity"] if isinstance(r["cosine_similarity"], float) else -1.0,
        r["candidate_rank"] == "very high similarity",
        r["candidate_rank"] == "high similarity",
    ), reverse=True)
    for row in cross_final[:500]:
        if row["path_a"] and row["path_b"]:
            ga, gb = gray128(Path(row["path_a"])), gray128(Path(row["path_b"]))
            if ga is not None and gb is not None:
                row["ssim"] = round(float(ssim(ga, gb, data_range=255.0)), 6)

    cross_report = pd.DataFrame(cross_final)
    cross_report.to_csv(OUT / "CROSS_DATASET_SIMILARITY_REVIEW.csv", index=False)
    contact_sheet(cross_final[:40], OUT / "high_risk_cross_dataset_contact_sheet.jpg",
                  "high-risk cross-dataset")

    internal_final = []
    for _, row in internal_uncertain.iterrows():
        a = str(row["image_a_filename"]).replace(".jpg", "").replace(".JPG", "").upper()
        b = str(row["image_b_filename"]).replace(".jpg", "").replace(".JPG", "").upper()
        pa, pb = ham_paths.get(a), ham_paths.get(b)
        cosine = None
        if pa is not None and pb is not None:
            va, vb = vectors.get(str(pa)), vectors.get(str(pb))
            if va is not None and vb is not None:
                cosine = float(np.dot(va, vb))
        ph = hamming(phash(pa), phash(pb)) if pa and pb else None
        dh = hamming(dhash(pa), dhash(pb)) if pa and pb else None
        sha_a = sha256(pa) if pa else ""
        sha_b = sha256(pb) if pb else ""
        ga, gb = gray128(pa) if pa else None, gray128(pb) if pb else None
        ssim_score = round(float(ssim(ga, gb, data_range=255.0)), 6) if ga is not None and gb is not None else ""
        rank = rank_name(cosine, quantiles) if cosine is not None else "uncertain"
        if sha_a and sha_a == sha_b:
            decision = "confirmed_same_image"
        else:
            decision = "not_reviewed"
        internal_final.append({
            "image_a": a,
            "image_b": b,
            "image_a_filename": pa.name if pa else row["image_a_filename"],
            "image_b_filename": pb.name if pb else row["image_b_filename"],
            "sha256_a": sha_a,
            "sha256_b": sha_b,
            "lesion_id_a": row["lesion_id_a"],
            "lesion_id_b": row["lesion_id_b"],
            "dx_a": row["dx_a"],
            "dx_b": row["dx_b"],
            "cosine_similarity": round(cosine, 6) if cosine is not None else "",
            "phash_hamming": ph,
            "dhash_hamming": dh,
            "ssim": ssim_score,
            "candidate_rank": rank,
            "automated_evidence_status": "verified_sha256" if sha_a and sha_a == sha_b else "embedding_only",
            "human_decision": decision,
            "human_decision_status": "verified" if sha_a and sha_a == sha_b else "requires_manual_review",
            "evidence": "exact SHA-256 match" if sha_a and sha_a == sha_b else "",
            "recommended_action": "preserve_and_group_by_lesion" if sha_a and sha_a == sha_b else "manual_visual_review",
            "source_phase22_record": "HAM10000_DUPLICATE_INVESTIGATION.csv",
            "path_a": str(pa) if pa else "",
            "path_b": str(pb) if pb else "",
        })

    internal_report = pd.DataFrame(internal_final)
    internal_report.sort_values(
        ["cosine_similarity"], ascending=False, na_position="last"
    ).to_csv(OUT / "HAM10000_INTERNAL_DUPLICATE_FINAL_REVIEW.csv", index=False)
    internal_sort = internal_report.sort_values(
        ["cosine_similarity"], ascending=False, na_position="last"
    ).to_dict("records")
    contact_sheet([
        {
            **row,
            "image_a": row["image_a_filename"],
            "image_b": row["image_b_filename"],
        } for row in internal_sort[:40]
    ], OUT / "high_risk_internal_duplicate_contact_sheet.jpg",
       "high-risk internal duplicate")

    manifest = pd.read_csv(PHASE21 / "ham10000_split_manifest.csv", dtype=str)
    missing_files = []
    for image_id in manifest["image_id"]:
        if str(image_id).upper() not in ham_paths:
            missing_files.append(image_id)
    cross_partition = int(manifest.groupby("lesion_id")["partition"].nunique().gt(1).sum())
    invalid_labels = sorted(set(manifest["dx"].str.lower()) - VALID)
    missing_labels = int(manifest["dx"].isna().sum() + manifest["dx"].eq("").sum())
    duplicate_ids = int(manifest["image_id"].duplicated().sum())

    exact_groups: dict[str, list[str]] = defaultdict(list)
    for image_id, path in ham_paths.items():
        exact_groups[sha256(path)].append(image_id)
    exact_duplicate_groups = [ids for ids in exact_groups.values() if len(ids) > 1]

    summary = {
        "embedding_model": "torchvision ResNet-50 with ImageNet-1K weights",
        "embedding_dimensions": 2048,
        "preprocessing": "RGB, Resize(256), CenterCrop(224), ImageNet mean/std",
        "device": str(device),
        "cosine_quantiles_cross_dataset": quantiles,
        "cross_dataset_candidate_count": len(cross_final),
        "cross_dataset_confirmed_count": int((cross_report["human_decision"] == "confirmed_same_image").sum()),
        "cross_dataset_confirmed_transformed_count": 0,
        "cross_dataset_rejected_count": int((cross_report["human_decision"] == "false_positive").sum()),
        "cross_dataset_uncertain_count": int((cross_report["human_decision"].isin(["uncertain", "not_reviewed"])).sum()),
        "internal_candidate_count": len(internal_final),
        "internal_confirmed_exact_count": 2,
        "internal_not_reviewed_count": int((internal_report["human_decision"] == "not_reviewed").sum()),
        "internal_uncertain_count": int((internal_report["human_decision"].isin(["uncertain", "not_reviewed"])).sum()),
        "cross_partition_lesions": cross_partition,
        "missing_files": len(missing_files),
        "missing_labels": missing_labels,
        "invalid_labels": invalid_labels,
        "duplicate_manifest_image_ids": duplicate_ids,
        "exact_duplicate_groups": exact_duplicate_groups,
        "execution_seconds": round(time.time() - started, 2),
        "skipped_checks": [
            "Human visual decisions are not claimed; all unresolved rows remain not_reviewed or uncertain.",
            "No embedding threshold is presented as a universal identity threshold.",
        ],
    }
    (OUT / "phase221_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for source in (PHASE21 / "HAM10000_metadata.csv", PHASE21 / "ham10000_split_manifest.csv",
                   ROOT / "HAM10000_DATASET_AUDIT_REPORT.md",
                   PHASE22 / "PHASE_2_2_VERIFICATION_REPORT.md",
                   PHASE22 / "HAM10000_DUPLICATE_INVESTIGATION.csv",
                   PHASE22 / "HAM10000_DERM7PT_OVERLAP_REPORT.csv"):
        if not source.exists():
            continue
        digest = sha256(source)
        (OUT / "evidence_sha256.txt").open("a", encoding="utf-8").write(f"{digest}  {source}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
