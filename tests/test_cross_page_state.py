import hashlib
import io
from pathlib import Path
import unittest

from PIL import Image

from app.assessment_state import (
    ACTIVE_ASSESSMENT_KEY,
    append_history,
    new_assessment,
    restore_assessment,
    should_run_inference,
    store_inference_result,
    store_verification,
)
from cross_system_verification.assessment import build_unified_assessment
from cross_system_verification.orchestrator import IndependentInferenceOrchestrator
from cross_system_verification.reporting import case_history_record
from cross_system_verification.verification import verify_orchestrated_result


def image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (96, 96), color=(120, 80, 70)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeCBM:
    def __init__(self):
        self.calls = 0

    def predict(self, raw, filename=None, modality=None):
        self.calls += 1
        return {
            "model": {"model_version": "test-cbm"},
            "diagnosis": {
                "predicted_class": "Melanoma",
                "confidence": 0.82,
                "probabilities": {
                    "BCC": 0.08,
                    "Nevus": 0.10,
                    "Melanoma": 0.82,
                    "Miscellaneous": 0.0,
                    "SK": 0.0,
                },
            },
            "concepts": {
                "example_concept": {
                    "predicted_class": "present",
                    "confidence": 0.8,
                    "probabilities": {"absent": 0.2, "present": 0.8},
                }
            },
            "concept_probability_vector": [0.8] * 19,
        }


class FakeAuditor:
    def __init__(self, fails=False):
        self.calls = 0
        self.fails = fails

    def predict(self, raw):
        self.calls += 1
        if self.fails:
            raise RuntimeError("auditor unavailable")
        return {
            "predicted_class": "MEL",
            "class_probabilities": {
                "MEL": 0.76,
                "NV": 0.09,
                "BCC": 0.05,
                "AKIEC": 0.02,
                "BKL": 0.03,
                "VASC": 0.02,
                "DF": 0.03,
            },
            "model_name": "test-auditor",
            "model_version": "test-v1",
            "checkpoint_hash": "test-hash",
        }


class CrossPageStateTests(unittest.TestCase):
    def setUp(self):
        self.raw = image_bytes()
        self.image_id = hashlib.sha256(self.raw).hexdigest()
        self.state = {
            ACTIVE_ASSESSMENT_KEY: new_assessment(
                self.image_id,
                self.raw,
                {"filename": "sample.png", "original_size": [96, 96]},
            )
        }

    def test_analysis_stores_both_independent_outputs_and_prevents_navigation_rerun(self):
        cbm = FakeCBM()
        auditor = FakeAuditor()
        result = IndependentInferenceOrchestrator(cbm, auditor).run(
            self.raw,
            image_id=self.image_id,
            filename="sample.png",
        )
        active = store_inference_result(self.state, self.image_id, result)
        append_history(self.state, active)

        self.assertEqual(active["cbm"]["status"], "success")
        self.assertEqual(active["auditor"]["status"], "success")
        self.assertEqual(len(active["cbm"]["prediction"]["concept_probability_vector"]), 19)
        self.assertFalse(should_run_inference(active, self.image_id))
        self.assertEqual(cbm.calls, 1)
        self.assertEqual(auditor.calls, 1)

        verification = verify_orchestrated_result(active)
        assessment = build_unified_assessment(active, verification)
        store_verification(self.state, self.image_id, verification, assessment)
        self.assertEqual(verification["status"], "agreement")
        self.assertEqual(cbm.calls, 1)
        self.assertEqual(auditor.calls, 1)
        self.assertEqual(self.state[ACTIVE_ASSESSMENT_KEY]["image_bytes"], self.raw)

    def test_new_image_replaces_active_case_and_clears_old_verification(self):
        active = self.state[ACTIVE_ASSESSMENT_KEY]
        active["verification"] = {"status": "agreement"}
        new_raw = image_bytes() + b"new"
        new_id = hashlib.sha256(new_raw).hexdigest()
        replacement = new_assessment(new_id, new_raw, {"filename": "new.png"})
        self.state[ACTIVE_ASSESSMENT_KEY] = replacement

        self.assertEqual(self.state[ACTIVE_ASSESSMENT_KEY]["image_id"], new_id)
        self.assertIsNone(self.state[ACTIVE_ASSESSMENT_KEY]["verification"])
        self.assertTrue(should_run_inference(replacement, new_id))

    def test_same_image_reupload_starts_a_distinct_assessment(self):
        first = self.state[ACTIVE_ASSESSMENT_KEY]
        first["verification"] = {"status": "agreement"}
        append_history(self.state, first)
        second = new_assessment(
            self.image_id,
            self.raw,
            {"filename": "sample.png", "original_size": [96, 96]},
        )
        self.state[ACTIVE_ASSESSMENT_KEY] = second
        append_history(self.state, second)

        self.assertNotEqual(first["assessment_id"], second["assessment_id"])
        self.assertIsNone(second["verification"])
        self.assertEqual(len(self.state["phase4_history"]), 2)

    def test_partial_model_failure_does_not_create_comparison(self):
        cbm = FakeCBM()
        auditor = FakeAuditor(fails=True)
        result = IndependentInferenceOrchestrator(cbm, auditor).run(
            self.raw,
            image_id=self.image_id,
            filename="sample.png",
        )
        store_inference_result(self.state, self.image_id, result)
        verification = verify_orchestrated_result(result)

        self.assertEqual(result["execution"]["status"], "partial_success")
        self.assertEqual(verification["status"], "incomplete")
        self.assertIsNone(verification["probability_comparison"])
        self.assertEqual(result["cbm"]["status"], "success")
        self.assertEqual(result["auditor"]["status"], "failed")

    def test_saved_result_restores_without_image_and_keeps_model_outputs(self):
        result = IndependentInferenceOrchestrator(FakeCBM(), FakeAuditor()).run(
            self.raw,
            image_id=self.image_id,
            filename="sample.png",
        )
        result["verification"] = verify_orchestrated_result(result)
        result["assessment"] = build_unified_assessment(
            result, result["verification"]
        )
        record = case_history_record(result)
        restored = restore_assessment({}, record)

        self.assertIsNone(restored["image_bytes"])
        self.assertEqual(restored["cbm"]["status"], "success")
        self.assertEqual(restored["auditor"]["status"], "success")
        self.assertEqual(restored["verification"]["status"], "agreement")

    def test_verification_page_has_no_uploader_and_missing_state_has_navigation(self):
        from streamlit.testing.v1 import AppTest

        app_path = (
            Path(__file__).resolve().parents[1]
            / "app"
            / "streamlit_app.py"
        )
        app = AppTest.from_file(str(app_path), default_timeout=60).run()
        app.radio[0].set_value("Cross-System Verification").run()

        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.get("file_uploader")), 0)
        self.assertTrue(
            any(
                "No image assessment is available" in item.value
                for item in app.info
            )
        )
        self.assertTrue(
            any(button.label == "Go to Image Analysis" for button in app.button)
        )

    def test_verification_page_reuses_active_outputs_without_an_uploader(self):
        from streamlit.testing.v1 import AppTest

        app_path = (
            Path(__file__).resolve().parents[1]
            / "app"
            / "streamlit_app.py"
        )
        app = AppTest.from_file(str(app_path), default_timeout=60).run()
        active = {
            "image_id": self.image_id,
            "assessment_id": "test-assessment-id",
            "image_bytes": None,
            "image_metadata": {"filename": "sample.png"},
            "execution": {"status": "both_success"},
            "cbm": {
                "status": "success",
                "prediction": {
                    "diagnosis": {
                        "predicted_class": "Melanoma",
                        "confidence": 0.82,
                        "probabilities": {
                            "BCC": 0.08,
                            "Nevus": 0.1,
                            "Melanoma": 0.82,
                            "Miscellaneous": 0.0,
                            "SK": 0.0,
                        },
                    },
                    "concepts": {},
                    "concept_probability_vector": [0.8] * 19,
                },
            },
            "auditor": {
                "status": "success",
                "prediction": {
                    "predicted_class": "mel",
                    "class_probabilities": {
                        "mel": 0.76,
                        "nv": 0.09,
                        "bcc": 0.05,
                        "akiec": 0.02,
                        "bkl": 0.03,
                        "vasc": 0.02,
                        "df": 0.03,
                    },
                },
            },
            "verification": None,
            "assessment": None,
            "explanations": {"cbm": None, "auditor": None},
        }
        app.session_state[ACTIVE_ASSESSMENT_KEY] = active
        app.session_state["phase4_history"] = [active]
        app.radio[0].set_value("Saved Evaluation").run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.get("file_uploader")), 0)
        app.radio[0].set_value("Cross-System Verification").run()

        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.get("file_uploader")), 0)
        self.assertTrue(
            any(button.label == "Verify existing model outputs" for button in app.button)
        )
        self.assertTrue(
            any(metric.label == "Predicted diagnosis" for metric in app.metric)
        )
        self.assertIn(
            "MEL",
            [metric.value for metric in app.metric if metric.label == "Predicted diagnosis"],
        )
        self.assertTrue(
            any("Raw model label: mel" == caption.value for caption in app.caption)
        )
        app.radio[0].set_value("Analysis History").run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(app.session_state[ACTIVE_ASSESSMENT_KEY]["image_id"], self.image_id)


if __name__ == "__main__":
    unittest.main()
