import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from cbm_inference import CBMInference
from cbm_inference.api import PACKAGE_DIR, _resolve_checkpoint, sha256_file


class CBMInferencePackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inference = CBMInference(device="cpu")
        cls.image = Image.new("RGB", (96, 80), color=(112, 82, 64))

    def test_frozen_checkpoints_match_configuration_and_bound_head(self):
        config = self.inference.config
        checkpoints = config["checkpoints"]
        concept_path = PACKAGE_DIR / checkpoints["concept_predictor"]["path"]
        diagnosis_path = PACKAGE_DIR / checkpoints["diagnosis_head"]["path"]
        self.assertEqual(
            sha256_file(concept_path), checkpoints["concept_predictor"]["sha256"]
        )
        self.assertEqual(
            sha256_file(diagnosis_path), checkpoints["diagnosis_head"]["sha256"]
        )
        self.assertEqual(
            checkpoints["diagnosis_head"]["concept_predictor_sha256"],
            checkpoints["concept_predictor"]["sha256"],
        )
        self.assertEqual(self.inference.device.type, "cpu")

    def test_preprocessing_matches_frozen_tensor_contract(self):
        tensor, metadata = self.inference.preprocess(self.image)

        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(metadata["original_size"], [96, 80])
        self.assertEqual(metadata["color_mode"], "RGB")
        expected = torch.tensor(
            [
                (112 / 255 - 0.485) / 0.229,
                (82 / 255 - 0.456) / 0.224,
                (64 / 255 - 0.406) / 0.225,
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(tensor[:, 100, 100], expected, atol=1e-5, rtol=0)

    def test_prediction_schema_dimensions_and_probabilities(self):
        result = self.inference.predict(self.image)
        output = result.to_dict()

        concepts = self.inference.concept_order
        diagnosis_order = self.inference.diagnosis_order
        self.assertEqual(list(result.concepts), concepts)
        self.assertEqual(len(result.concept_probability_vector), 19)
        self.assertEqual(list(result.diagnosis.probabilities), diagnosis_order)
        self.assertIn(result.diagnosis.predicted_class, diagnosis_order)
        self.assertEqual(output["model"]["device"], "cpu")
        self.assertEqual(output["input"]["modality"], "dermoscopic")
        self.assertEqual(output["preprocessing"]["resize"], [224, 224])
        self.assertEqual(
            json.loads(json.dumps(output))["diagnosis"]["predicted_class"],
            result.diagnosis.predicted_class,
        )
        for concept in concepts:
            prediction = result.concepts[concept]
            self.assertIn(
                prediction.predicted_class, self.inference.config["concept_mappings"][concept].values()
            )
            self.assertAlmostEqual(sum(prediction.probabilities.values()), 1.0, places=5)
            self.assertAlmostEqual(
                prediction.confidence, max(prediction.probabilities.values()), places=6
            )
        self.assertAlmostEqual(sum(result.diagnosis.probabilities.values()), 1.0, places=5)
        self.assertAlmostEqual(
            result.diagnosis.confidence,
            max(result.diagnosis.probabilities.values()),
            places=6,
        )

    def test_repeated_cpu_inference_is_deterministic(self):
        first = self.inference.predict(self.image).to_dict()
        second = self.inference.predict(self.image).to_dict()
        self.assertEqual(first, second)

    def test_accepts_encoded_png_and_filesystem_path(self):
        buffer = io.BytesIO()
        self.image.save(buffer, format="PNG")
        encoded = buffer.getvalue()
        from_bytes = self.inference.predict(encoded, filename="sample.png")
        self.assertEqual(from_bytes.input["format"], "PNG")

        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "sample.png"
            image_path.write_bytes(encoded)
            from_path = self.inference.predict(image_path)
        self.assertEqual(from_path.diagnosis.probabilities, from_bytes.diagnosis.probabilities)

    def test_rejects_bad_bytes_unsupported_extension_small_and_non_dermoscopic(self):
        with self.assertRaisesRegex(ValueError, "could not be decoded"):
            self.inference.predict(b"not an image", filename="bad.png")
        with self.assertRaisesRegex(ValueError, "Unsupported image format"):
            self.inference.predict(b"not an image", filename="bad.gif")
        unsupported_pil = Image.new("RGB", (96, 80))
        unsupported_pil.format = "BMP"
        with self.assertRaisesRegex(ValueError, "Unsupported image format"):
            self.inference.predict(unsupported_pil)
        with self.assertRaisesRegex(ValueError, "at least 64"):
            self.inference.predict(Image.new("RGB", (32, 80)))
        with self.assertRaisesRegex(ValueError, "dermoscopic images only"):
            self.inference.predict(self.image, modality="clinical")

    def test_checkpoint_hash_mismatch_fails_before_loading(self):
        entry = dict(self.inference.config["checkpoints"]["concept_predictor"])
        entry["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            _resolve_checkpoint(self.inference.config_path, entry)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available.")
    def test_cuda_inference_when_available(self):
        inference = CBMInference(device="cuda")
        result = inference.predict(self.image)
        self.assertEqual(result.model["device"], str(inference.device))
        self.assertAlmostEqual(sum(result.diagnosis.probabilities.values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
