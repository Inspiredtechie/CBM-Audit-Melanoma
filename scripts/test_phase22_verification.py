from __future__ import annotations

import json
import hashlib
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HAM_ROOT = ROOT.parent / "Datasets" / "HAM10000"
PHASE21 = ROOT / "outputs" / "ham10000_dataset_audit"
OUT = ROOT / "outputs" / "phase_2_2"


class Phase22VerificationTests(unittest.TestCase):
    def test_original_and_manifest_counts_match(self) -> None:
        metadata = pd.read_csv(HAM_ROOT / "HAM10000_metadata.csv", dtype=str)
        manifest = pd.read_csv(PHASE21 / "ham10000_split_manifest.csv", dtype=str)
        self.assertEqual(len(metadata), 10015)
        self.assertEqual(len(manifest), 10015)
        self.assertEqual(metadata["image_id"].nunique(), 10015)
        self.assertEqual(manifest["image_id"].nunique(), 10015)

    def test_split_has_no_lesion_crossover(self) -> None:
        manifest = pd.read_csv(PHASE21 / "ham10000_split_manifest.csv", dtype=str)
        partition_count = manifest.groupby("lesion_id")["partition"].nunique()
        self.assertEqual(int(partition_count.gt(1).sum()), 0)
        self.assertEqual(set(manifest["partition"]), {"train", "validation", "test"})

    def test_labels_and_files_exist(self) -> None:
        valid = {"mel", "nv", "bcc", "akiec", "bkl", "vasc", "df"}
        manifest = pd.read_csv(PHASE21 / "ham10000_split_manifest.csv", dtype=str)
        self.assertFalse(set(manifest["dx"].str.lower()) - valid)
        stems = {path.stem.upper() for path in HAM_ROOT.rglob("*") if path.is_file()}
        missing = [
            image_id for image_id in manifest["image_id"]
            if str(image_id).upper() not in stems
        ]
        self.assertEqual(missing, [])

    def test_phase22_reports_exist_and_status_is_documented(self) -> None:
        required = [
            "HAM10000_DUPLICATE_INVESTIGATION.csv",
            "HAM10000_DERM7PT_OVERLAP_REPORT.csv",
            "integrity_checks.json",
            "phase22_summary.json",
        ]
        for name in required:
            self.assertTrue((OUT / name).exists(), name)
        summary = json.loads((OUT / "phase22_summary.json").read_text(encoding="utf-8"))
        self.assertIn(summary["status"], {
            "A. READY FOR INDEPENDENT AUDITOR TRAINING",
            "B. CONDITIONALLY READY",
            "C. NOT READY",
        })

    def test_exact_duplicate_pairs_are_same_lesion(self) -> None:
        report = pd.read_csv(OUT / "HAM10000_DUPLICATE_INVESTIGATION.csv")
        exact = report[report["candidate_classification"] == "Exact duplicate"]
        self.assertTrue(exact.empty or (exact["lesion_id_a"] == exact["lesion_id_b"]).all())

    def test_cross_dataset_report_is_partition_aware(self) -> None:
        report = pd.read_csv(OUT / "HAM10000_DERM7PT_OVERLAP_REPORT.csv")
        self.assertIn("ham_partition", report.columns)
        self.assertIn("derm7pt_partition", report.columns)
        self.assertIn("sha256_ham", report.columns)

    def test_hash_manifests_match(self) -> None:
        files = [
            (HAM_ROOT / "HAM10000_metadata.csv", OUT / "HAM10000_metadata.csv.sha256.txt"),
            (PHASE21 / "ham10000_split_manifest.csv", OUT / "ham10000_split_manifest.csv.sha256.txt"),
        ]
        for path, manifest in files:
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            recorded = manifest.read_text(encoding="utf-8").split()[0]
            self.assertEqual(recorded, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
