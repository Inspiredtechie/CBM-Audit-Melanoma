import json
import tempfile
import unittest
from pathlib import Path

from cross_system_verification.reporting import (
    append_case_history,
    case_history_record,
    dashboard_statistics,
    generate_case_report_json,
)


def sample_result(status="agreement", cbm_status="success", auditor_status="success"):
    cbm_prediction = {
        "diagnosis": {
            "predicted_class": "Melanoma",
            "confidence": 0.82,
            "probabilities": {"Melanoma": 0.82, "Nevus": 0.10, "BCC": 0.08},
        }
    } if cbm_status == "success" else None
    auditor_prediction = {
        "predicted_class": "MEL",
        "class_probabilities": {"MEL": 0.76, "NV": 0.09, "BCC": 0.05},
    } if auditor_status == "success" else None
    return {
        "image_id": "sha256-only",
        "execution": {"status": "both_success", "completed_at": "2026-11-22T00:00:00Z"},
        "image": {"filename": "image.png", "sha256": "abc", "original_size": [224, 224]},
        "cbm": {"status": cbm_status, "prediction": cbm_prediction},
        "auditor": {
            "status": auditor_status,
            "prediction": auditor_prediction,
            "model_identity": {"checkpoint_hash": "auditor-hash"},
        },
        "verification": {"status": status, "narrative": "Test narrative"},
    }


class Phase4ReportingTests(unittest.TestCase):
    def test_dashboard_counts_actual_results(self):
        stats = dashboard_statistics([
            sample_result("agreement"),
            sample_result("disagreement"),
            sample_result("taxonomy_mismatch"),
            sample_result("incomplete", "success", "failed"),
        ])
        self.assertEqual(stats["total_processed_cases"], 4)
        self.assertEqual(stats["direct_agreement_cases"], 1)
        self.assertEqual(stats["direct_disagreement_cases"], 1)
        self.assertEqual(stats["taxonomy_mismatch_cases"], 1)
        self.assertEqual(stats["incomplete_inferences"], 1)
        self.assertEqual(stats["successful_cbm_inferences"], 4)
        self.assertEqual(stats["successful_auditor_inferences"], 3)

    def test_history_record_does_not_store_image_bytes(self):
        record = case_history_record(sample_result())
        self.assertEqual(record["image_id"], "sha256-only")
        self.assertTrue(record["no_uploaded_image_content"])
        self.assertNotIn("image_bytes", record)

    def test_history_append_is_persistent_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "history.json"
            append_case_history(path, case_history_record(sample_result()))
            append_case_history(path, case_history_record(sample_result("disagreement")))
            records = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(records), 2)

    def test_export_report_contains_assessment_and_limitations(self):
        result = sample_result()
        result["assessment"] = {
            "schema_version": 1,
            "image_id": "sha256-only",
            "created_at": "2026-11-22T00:00:00Z",
            "image": {"sha256": "abc"},
            "assessment_state": "direct_agreement",
            "cbm": {"diagnosis": "Melanoma"},
            "auditor": {"diagnosis": "MEL"},
            "verification": {"status": "agreement"},
        }
        report = generate_case_report_json(result["assessment"])
        parsed = json.loads(report)
        self.assertEqual(parsed["assessment_state"], "direct_agreement")
        self.assertTrue(parsed["limitations"])


if __name__ == "__main__":
    unittest.main()
