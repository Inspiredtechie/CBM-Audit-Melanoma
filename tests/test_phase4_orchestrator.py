from dataclasses import dataclass
from pathlib import Path
import io
import tempfile
import unittest

from PIL import Image

from cross_system_verification.orchestrator import (
    IndependentInferenceOrchestrator,
    validate_original_image,
)


@dataclass
class CBMResult:
    def to_dict(self):
        return {
            "model": {"model_version": "CBM-test", "concept_checkpoint_sha256": "cbm-hash"},
            "diagnosis": {"predicted_class": "Melanoma", "confidence": 0.82, "probabilities": {
                "BCC": 0.08, "Nevus": 0.10, "Melanoma": 0.82, "Miscellaneous": 0.00, "SK": 0.00
            }},
        }


class FakeCBM:
    def predict(self, raw, filename=None, modality=None):
        Image.open(io.BytesIO(raw)).convert("RGB").load()
        return CBMResult()


class FakeAuditor:
    def predict(self, raw):
        Image.open(io.BytesIO(raw)).convert("RGB").load()
        return {
            "predicted_class": "MEL",
            "class_probabilities": {
                "MEL": 0.76, "NV": 0.09, "BCC": 0.05, "AKIEC": 0.02,
                "BKL": 0.03, "VASC": 0.02, "DF": 0.03,
            },
            "model_name": "Auditor-test",
            "model_version": "test-v1",
            "checkpoint_hash": "auditor-hash",
        }


class Phase4OrchestratorTests(unittest.TestCase):
    def make_image(self, root: Path) -> Path:
        path = root / "sample.png"
        Image.new("RGB", (224, 224), color=(120, 80, 70)).save(path)
        return path

    def test_both_models_receive_same_original_bytes_independently(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self.make_image(Path(temporary))
            raw, metadata = validate_original_image(path)
            orchestrator = IndependentInferenceOrchestrator(FakeCBM(), FakeAuditor())
            result = orchestrator.run(path, image_id="case-1")
        self.assertEqual(result["execution"]["status"], "both_success")
        self.assertEqual(result["image"]["sha256"], metadata["sha256"])
        self.assertEqual(result["cbm"]["prediction"]["diagnosis"]["probabilities"]["Melanoma"], 0.82)
        self.assertEqual(result["auditor"]["prediction"]["class_probabilities"]["MEL"], 0.76)

    def test_missing_inference_is_recorded_not_fabricated(self):
        class FailingAuditor:
            def predict(self, raw):
                raise RuntimeError("auditor unavailable")

        with tempfile.TemporaryDirectory() as temporary:
            path = self.make_image(Path(temporary))
            result = IndependentInferenceOrchestrator(FakeCBM(), FailingAuditor()).run(path)
        self.assertEqual(result["execution"]["status"], "partial_success")
        self.assertEqual(result["auditor"]["status"], "failed")
        self.assertIsNone(result["auditor"]["prediction"])

    def test_invalid_image_is_not_sent_to_models(self):
        orchestrator = IndependentInferenceOrchestrator(FakeCBM(), FakeAuditor())
        result = orchestrator.run("missing.jpg")
        self.assertEqual(result["execution"]["status"], "invalid_image")
        self.assertEqual(result["cbm"]["status"], "not_started")
        self.assertEqual(result["auditor"]["status"], "not_started")


if __name__ == "__main__":
    unittest.main()
