import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from scripts import infer_research_system_v1 as inference
from scripts import train_independent_auditor_v2 as auditor


PHASE16_RUN = (
    auditor.OUTPUT_ROOT / "run_20261025T120500Z_phase16_auditor_v2"
)
DEMO_IMAGE = (
    auditor.PROJECT_ROOT.parent
    / "Datasets"
    / "Derm7pt"
    / "images"
    / "NFL"
    / "Nfl068.jpg"
)


class IndependentAuditorV2Tests(unittest.TestCase):
    def make_dataset(self, root: Path) -> Path:
        metadata_rows = []
        diagnoses = [
            ("basal cell carcinoma", "BCC", 0),
            ("clark nevus", "Nevus", 1),
            ("melanoma", "Melanoma", 2),
        ]
        for index, (raw_diagnosis, label, class_id) in enumerate(diagnoses):
            image_name = f"derm_{index}.jpg"
            image_path = root / "images" / "set" / image_name
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (80, 80), color=(index * 50, index * 60, index * 70)).save(
                image_path, format="JPEG"
            )
            metadata_rows.append(
                {
                    "case_num": index + 1,
                    "diagnosis": raw_diagnosis,
                    "diagnosis_5class": label,
                    "diagnosis_id": class_id,
                    "case_id": "",
                    "derm": f"set/{image_name}",
                    "image_path": str(image_path.resolve()),
                }
            )
        meta_path = root / "verified.csv"
        pd.DataFrame(metadata_rows).to_csv(meta_path, index=False)
        (root / "meta").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"indexes": [0, 1]}).to_csv(
            root / "meta" / "train_indexes.csv", index=False
        )
        pd.DataFrame({"indexes": [2]}).to_csv(
            root / "meta" / "valid_indexes.csv", index=False
        )
        return meta_path

    def test_loads_only_train_and_validation_without_test_split_file(self):
        with tempfile.TemporaryDirectory(prefix="auditor-v2-data-") as temporary:
            root = Path(temporary)
            metadata_path = self.make_dataset(root)
            with patch.object(auditor, "SPLIT_SIZES", {"train": 2, "valid": 1}):
                train, valid, audit = auditor.load_train_validation(root, metadata_path)

        self.assertEqual(len(train), 2)
        self.assertEqual(len(valid), 1)
        self.assertEqual(audit["metadata_rows_loaded"], 3)
        self.assertFalse(audit["historical_test_data_accessed"])
        self.assertFalse(audit["patient_level_independence_established"])
        self.assertEqual(train["diagnosis_5class"].tolist(), ["BCC", "Nevus"])
        self.assertEqual(valid["diagnosis_5class"].tolist(), ["Melanoma"])

    def test_rejects_raw_diagnosis_mapping_mismatch(self):
        with tempfile.TemporaryDirectory(prefix="auditor-v2-invalid-label-") as temporary:
            root = Path(temporary)
            metadata_path = self.make_dataset(root)
            frame = pd.read_csv(metadata_path)
            frame.loc[0, "diagnosis_5class"] = "Melanoma"
            frame.to_csv(metadata_path, index=False)
            with patch.object(auditor, "SPLIT_SIZES", {"train": 2, "valid": 1}):
                with self.assertRaisesRegex(ValueError, "Raw diagnosis labels"):
                    auditor.load_train_validation(root, metadata_path)

    def test_rejects_missing_diagnosis_label(self):
        with tempfile.TemporaryDirectory(prefix="auditor-v2-missing-label-") as temporary:
            root = Path(temporary)
            metadata_path = self.make_dataset(root)
            frame = pd.read_csv(metadata_path)
            frame.loc[0, "diagnosis"] = ""
            frame.to_csv(metadata_path, index=False)
            with patch.object(auditor, "SPLIT_SIZES", {"train": 2, "valid": 1}):
                with self.assertRaisesRegex(ValueError, "Missing diagnosis labels"):
                    auditor.load_train_validation(root, metadata_path)

    def test_metrics_report_per_class_confusion_and_melanoma_false_negatives(self):
        metrics = auditor.summarize_classification(
            np.asarray([0, 1, 2, 2]),
            np.asarray([0, 1, 1, 2]),
            [5, 6, 7, 8],
        )
        self.assertEqual(metrics["sample_count"], 4)
        self.assertEqual(metrics["confusion_matrix"][2][1], 1)
        self.assertEqual(metrics["melanoma_false_negative_metadata_indices"], [7])
        self.assertEqual(metrics["per_class"]["Melanoma"]["support"], 2)

    def test_disagreement_metrics_do_not_assume_auditor_is_correct(self):
        result = auditor.error_detection_metrics(
            labels=np.asarray([0, 1, 2, 3]),
            cbm_predictions=np.asarray([1, 1, 2, 4]),
            auditor_predictions=np.asarray([0, 2, 2, 3]),
            flagged=np.asarray([True, True, False, True]),
        )
        self.assertEqual(result["cbm_error_count"], 2)
        self.assertEqual(result["flagged_cbm_errors"], 2)
        self.assertEqual(result["error_detection_recall"], 1.0)
        self.assertEqual(result["flag_precision"], 2 / 3)
        self.assertEqual(result["false_alarm_rate_among_correct_cbm_cases"], 0.5)
        self.assertEqual(result["both_models_agree_and_both_wrong_count"], 0)

    def test_model_outputs_five_class_logits(self):
        model = auditor.build_model(pretrained=False)
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, auditor.IMAGE_SIZE, auditor.IMAGE_SIZE))
        self.assertEqual(tuple(output.shape), (1, 5))

    @unittest.skipUnless(
        PHASE16_RUN.is_dir() and DEMO_IMAGE.is_file(),
        "Phase 16 checkpoint and local dermoscopic sample are required.",
    )
    def test_alternate_checkpoint_cpu_inference_reports_hash_without_labels(self):
        checkpoint = PHASE16_RUN / "best_efficientnet_b0_validation.pth"
        loaded = inference.load_run(
            auditor.V2_RUN, torch.device("cpu"), auditor_checkpoint_path=checkpoint
        )
        image, image_status = inference.decode_image_upload(
            DEMO_IMAGE.name, DEMO_IMAGE.read_bytes()
        )
        image_status["modality"] = "dermoscopic"
        result, _ = inference.run_image_inference(
            image,
            loaded,
            torch.device("cpu"),
            image_status=image_status,
            include_gradcam=False,
        )
        selected = result["model_artifacts"]["frozen_checkpoints"]["independent_auditor"]
        self.assertEqual(selected["sha256"], auditor.sha256_file(checkpoint))
        self.assertTrue(result["model_artifacts"]["auditor_checkpoint_override"])
        self.assertIsNone(result["ground_truth"])
        self.assertFalse(result["audit_comparison"]["auditor_validation_thresholds_valid"])
        self.assertNotIn(
            "low_auditor_confidence", {flag["code"] for flag in result["flags"]}
        )

    @unittest.skipUnless(
        (auditor.V1_RUN / "validation_audit_records.json").is_file()
        and (auditor.V2_RUN / "validation_audit_records.json").is_file(),
        "Saved v1 and v2 validation records are required.",
    )
    def test_comparative_evaluation_uses_identical_validation_cases(self):
        records = auditor.load_records(auditor.V2_RUN / "validation_audit_records.json")
        candidate = pd.DataFrame(
            [
                {
                    "metadata_index": case_id,
                    "predicted_id": auditor.CLASS_TO_ID[
                        record["independent_auditor"]["predicted_class"]
                    ],
                }
                for case_id, record in records.items()
            ]
        )
        report, cases = auditor.compare_validation_models(
            auditor.OUTPUT_ROOT / "comparison_test",
            candidate,
            "0" * 64,
        )
        self.assertEqual(len(cases), 203)
        self.assertTrue(
            report["classification"]["identical_case_ids_and_labels_verified"]
        )
        self.assertIn("v1_cbm", report["classification"]["models"])
        self.assertIn("phase16_efficientnet_b0", report["classification"]["models"])
        self.assertEqual(
            report["error_detection"]["existing_combined_review_rule"]["review_flag_count"],
            153,
        )

    @unittest.skipUnless(
        PHASE16_RUN.is_dir(),
        "Phase 16 candidate output is required.",
    )
    def test_rejects_checkpoint_hash_mismatch(self):
        with tempfile.TemporaryDirectory(
            prefix="auditor-corrupt-", dir=auditor.PROJECT_ROOT
        ) as temporary:
            candidate_dir = Path(temporary)
            checkpoint = candidate_dir / "candidate.pth"
            shutil.copy2(
                PHASE16_RUN / "best_efficientnet_b0_validation.pth", checkpoint
            )
            (candidate_dir / "run_metadata.json").write_text(
                json.dumps({"candidate": {"checkpoint_sha256": "0" * 64}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                inference.load_run(
                    auditor.V2_RUN,
                    torch.device("cpu"),
                    auditor_checkpoint_path=checkpoint,
                )


if __name__ == "__main__":
    unittest.main()
