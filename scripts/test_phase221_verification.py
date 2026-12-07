from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HAM_ROOT = ROOT.parent / "Datasets" / "HAM10000"
PHASE21 = ROOT / "outputs" / "ham10000_dataset_audit"
OUT = ROOT / "outputs" / "phase_2_2_1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Phase221Tests(unittest.TestCase):
    def test_split_integrity(self) -> None:
        manifest = pd.read_csv(PHASE21 / "ham10000_split_manifest.csv", dtype=str)
        self.assertEqual(len(manifest), 10015)
        self.assertEqual(manifest["image_id"].nunique(), 10015)
        self.assertEqual(manifest.groupby("lesion_id")["partition"].nunique().gt(1).sum(), 0)
        self.assertEqual(
            set(manifest["partition"]),
            {"train", "validation", "test"},
        )
        self.assertFalse(set(manifest["dx"].str.lower()) - {
            "mel", "nv", "bcc", "akiec", "bkl", "vasc", "df",
        })

    def test_file_existence(self) -> None:
        stems = {p.stem.upper() for p in HAM_ROOT.rglob("*") if p.is_file()}
        manifest = pd.read_csv(PHASE21 / "ham10000_split_manifest.csv", dtype=str)
        missing = [
            image_id for image_id in manifest["image_id"]
            if str(image_id).upper() not in stems
        ]
        self.assertEqual(missing, [])

    def test_cross_report_traceability(self) -> None:
        report = pd.read_csv(OUT / "CROSS_DATASET_SIMILARITY_REVIEW.csv")
        self.assertEqual(len(report), 11812)
        required = {
            "ham_image_id", "ham_lesion_id", "ham_partition",
            "derm7pt_filename", "derm7pt_case_num", "derm7pt_partition",
            "sha256_ham", "sha256_derm7pt", "cosine_similarity",
            "phash_hamming", "dhash_hamming", "ssim",
            "candidate_rank", "human_decision", "source_phase22_record",
        }
        self.assertTrue(required.issubset(set(report.columns)))

    def test_internal_report_traceability(self) -> None:
        report = pd.read_csv(OUT / "HAM10000_INTERNAL_DUPLICATE_FINAL_REVIEW.csv")
        self.assertEqual(len(report), 209)
        required = {
            "image_a", "image_b", "lesion_id_a", "lesion_id_b",
            "sha256_a", "sha256_b", "cosine_similarity",
            "candidate_rank", "human_decision", "source_phase22_record",
        }
        self.assertTrue(required.issubset(set(report.columns)))

    def test_summary_and_status(self) -> None:
        summary = json.loads((OUT / "phase221_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["cross_dataset_candidate_count"], 11812)
        self.assertEqual(summary["internal_candidate_count"], 209)
        self.assertEqual(summary["cross_partition_lesions"], 0)
        report = (OUT / "PHASE_2_2_1_FINAL_CLEARANCE_REPORT.md").read_text(encoding="utf-8")
        self.assertIn("C. NOT READY", report)

    def test_final_hash_manifest(self) -> None:
        manifest_path = OUT / "FINAL_SHA256_MANIFEST.txt"
        self.assertTrue(manifest_path.exists())
        lines = [
            line for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for line in lines:
            expected_hash, source_text = line.split("  ", 1)
            source = Path(source_text)
            self.assertTrue(source.exists(), str(source))
            self.assertEqual(sha256(source), expected_hash)


if __name__ == "__main__":
    unittest.main(verbosity=2)
