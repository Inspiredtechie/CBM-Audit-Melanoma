import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
import pandas as pd

from independent_auditor.dataset import (
    CLASS_NAMES,
    CLASS_TO_ID,
    Ham10000Dataset,
    validate_manifest,
)
from independent_auditor.gradcam import GradCAM
from independent_auditor.inference import IndependentAuditorInference
from independent_auditor.models import build_model, target_layer


class Phase3AuditorTests(unittest.TestCase):
    def make_manifest(self, root: Path) -> Path:
        rows = []
        for index, label in enumerate(CLASS_NAMES):
            image_path = root / f"{label}.jpg"
            Image.new("RGB", (80, 80), color=(index * 30, 80, 120)).save(image_path)
            rows.append({
                "image_id": f"ISIC_{index}",
                "lesion_id": f"HAM_{index}",
                "dx": label,
                "image_path": str(image_path),
                "partition": "train" if index < 5 else "validation",
            })
        manifest = root / "manifest.csv"
        pd.DataFrame(rows).to_csv(manifest, index=False)
        return manifest

    def test_dataset_mapping_and_split_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self.make_manifest(root)
            selected, audit = validate_manifest(manifest)
            train = Ham10000Dataset(selected, "train", training=True)
            validation = Ham10000Dataset(selected, "validation", training=False)
            self.assertEqual(len(train), 5)
            self.assertEqual(len(validation), 2)
            self.assertEqual(set(train.frame["dx"]), set(CLASS_NAMES[:5]))
            self.assertEqual(audit["selected_partition_counts"], {"train": 5, "validation": 2})
            image, label, image_id = train[0]
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertEqual(label, CLASS_TO_ID[CLASS_NAMES[0]])
            self.assertEqual(image_id, "ISIC_0")

    def test_model_outputs_seven_logits(self):
        model = build_model("efficientnet_b0", pretrained=False)
        with torch.inference_mode():
            logits = model(torch.zeros(1, 3, 224, 224))
        self.assertEqual(tuple(logits.shape), (1, 7))

    def test_gradcam_target_validation(self):
        model = build_model("efficientnet_b0", pretrained=False)
        model.eval()
        gradcam = GradCAM(model, target_layer(model, "efficientnet_b0"))
        tensor = torch.zeros(1, 3, 224, 224, requires_grad=True)
        heatmap, target = gradcam.generate(tensor, target_class=3)
        self.assertEqual(heatmap.shape, (224, 224))
        self.assertEqual(target, 3)
        with self.assertRaisesRegex(ValueError, "outside"):
            gradcam.generate(tensor, target_class=7)

    def test_invalid_checkpoint_and_image_handling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            missing = root / "missing.pth"
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint"):
                IndependentAuditorInference(missing)
            bad_image = root / "bad.jpg"
            bad_image.write_text("not an image", encoding="utf-8")
            checkpoint = root / "dummy.pth"
            model = build_model("efficientnet_b0", pretrained=False)
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": {"architecture": "efficientnet_b0", "run_id": "test"},
            }, checkpoint)
            inference = IndependentAuditorInference(checkpoint, device="cpu")
            with self.assertRaisesRegex(ValueError, "readable"):
                inference.predict(bad_image)
            image = root / "valid.jpg"
            Image.new("RGB", (64, 64), color=(100, 100, 100)).save(image)
            result = inference.predict(image)
            self.assertEqual(len(result["class_probabilities"]), 7)
            self.assertAlmostEqual(sum(result["class_probabilities"].values()), 1.0, places=5)
            self.assertIn(result["predicted_class"], CLASS_NAMES)


if __name__ == "__main__":
    unittest.main()
