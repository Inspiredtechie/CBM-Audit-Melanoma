import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from scripts import infer_research_system_v1 as inference
from scripts import run_research_system_v1 as research_system


RUN_DIRECTORY = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "research_system_v1"
    / "run_20261024T200115_309824Z"
)
DEMO_IMAGE = (
    Path(__file__).resolve().parents[2]
    / "Datasets"
    / "Derm7pt"
    / "images"
    / "NFL"
    / "Nfl068.jpg"
)
RUNS_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "research_system_v1"


def json_value(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


ENSEMBLE_RUN_DIRECTORIES = [
    directory
    for directory in RUNS_ROOT.iterdir()
    if directory.is_dir()
    and (directory / "experiment_config.json").is_file()
    and json_value(directory / "experiment_config.json").get("deployment_mode")
    == "cross_fitted_fold_ensemble"
    and (directory / "validation_report.json").is_file()
]
ENSEMBLE_RUN_DIRECTORY = (
    sorted(ENSEMBLE_RUN_DIRECTORIES, key=lambda path: path.name, reverse=True)[0]
    if ENSEMBLE_RUN_DIRECTORIES
    else RUNS_ROOT / "missing-cross-fitted-run"
)
SNAPSHOT_CONCEPT_RUN_DIRECTORIES = [
    directory
    for directory in RUNS_ROOT.iterdir()
    if directory.is_dir()
    and (directory / "experiment_config.json").is_file()
    and json_value(directory / "experiment_config.json")
    .get("artifacts", {})
    .get("concept_checkpoint")
    and (directory / "validation_report.json").is_file()
]
SNAPSHOT_CONCEPT_RUN_DIRECTORY = (
    sorted(SNAPSHOT_CONCEPT_RUN_DIRECTORIES, key=lambda path: path.name, reverse=True)[0]
    if SNAPSHOT_CONCEPT_RUN_DIRECTORIES
    else RUNS_ROOT / "missing-snapshot-concept-run"
)


class ResearchDemoTests(unittest.TestCase):
    def test_streamlit_interface_renders_without_errors(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"),
            default_timeout=60,
        ).run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(
            app.title[0].value, "Melanoma Concept Bottleneck Research Prototype"
        )
        self.assertIn("Overview", app.radio[0].options)
        self.assertIn("Image Analysis", app.radio[0].options)
        self.assertIn("Cross-System Verification", app.radio[0].options)
        self.assertIn("Analysis History", app.radio[0].options)
        app.radio[0].set_value("Image Analysis").run()
        self.assertEqual(len(app.get("file_uploader")), 1)

    def test_rejects_unsupported_and_invalid_image_uploads(self):
        with self.assertRaisesRegex(ValueError, "JPEG, PNG, or WebP"):
            inference.decode_image_upload("lesion.gif", b"not an image")
        with self.assertRaisesRegex(ValueError, "could not be decoded"):
            inference.decode_image_upload("lesion.jpg", b"not an image")

        buffer = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buffer, format="PNG")
        with self.assertRaisesRegex(ValueError, "at least 64"):
            inference.decode_image_upload("small.png", buffer.getvalue())

    def test_missing_versioned_run_reports_missing_artifacts(self):
        with self.assertRaisesRegex(FileNotFoundError, "Required versioned-run artifact missing"):
            inference.load_run(Path("missing-versioned-run"), torch.device("cpu"))

    def test_missing_model_checkpoint_reports_exact_path(self):
        missing_checkpoint = Path("missing-concept-checkpoint.pth")
        with patch.object(
            research_system, "CONCEPT_CHECKPOINT_PATH", missing_checkpoint
        ):
            with self.assertRaisesRegex(FileNotFoundError, str(missing_checkpoint)):
                research_system.load_frozen_models({}, {}, torch.device("cpu"))

    @unittest.skipUnless(
        SNAPSHOT_CONCEPT_RUN_DIRECTORIES,
        "A versioned run with a run-local concept checkpoint is required.",
    )
    def test_run_local_concept_checkpoint_is_used_without_global_copy(self):
        with patch.object(
            research_system,
            "CONCEPT_CHECKPOINT_PATH",
            Path("missing-global-concept-checkpoint.pth"),
        ):
            loaded = inference.load_run(
                SNAPSHOT_CONCEPT_RUN_DIRECTORY, torch.device("cpu")
            )

        self.assertEqual(loaded.deployment_mode, "single_checkpoint")
        self.assertEqual(
            loaded.config["checkpoints"]["concept_predictor"]["sha256"],
            research_system.sha256_file(
                SNAPSHOT_CONCEPT_RUN_DIRECTORY / "selected_concept_predictor.pth"
            ),
        )
        _, valid_frame, _, _, _ = research_system.load_train_validation(
            research_system.DEFAULT_DATASET_ROOT
        )
        with np.load(
            SNAPSHOT_CONCEPT_RUN_DIRECTORY / "train_validation_features.npz",
            allow_pickle=False,
        ) as archive:
            expected_indices = archive["validation_indices"]
            matching_position = int(
                np.flatnonzero(
                    expected_indices
                    == int(valid_frame.iloc[0]["metadata_index"])
                )[0]
            )
            expected_features = archive["validation_features"][
                matching_position : matching_position + 1
            ].copy()
        with Image.open(valid_frame.iloc[0]["resolved_image_path"]) as source:
            image = source.convert("RGB")
        result, _ = inference.run_image_inference(
            image,
            loaded,
            torch.device("cpu"),
            image_status={"modality": "dermoscopic"},
            include_gradcam=False,
        )

        concept_mapping = loaded.concept_mapping
        actual_features = np.concatenate(
            [
                np.asarray(
                    [
                        result["concept_predictions"][concept]["probabilities"][
                            concept_mapping[concept][str(class_id)]
                        ]
                        for class_id in range(loaded.concept_num_classes[concept])
                    ],
                    dtype=np.float32,
                )
                for concept in research_system.CONCEPTS
            ]
        )[None, :]
        np.testing.assert_allclose(actual_features, expected_features, atol=1e-6)
        expected_diagnosis = research_system.diagnosis_probabilities(
            loaded.head, expected_features, torch.device("cpu")
        )[0]
        actual_diagnosis = np.asarray(
            [
                result["cbm"]["probabilities"][name]
                for name in research_system.CLASS_NAMES
            ]
        )
        np.testing.assert_allclose(actual_diagnosis, expected_diagnosis, atol=1e-6)

    def test_inference_requires_confirmed_dermoscopic_modality(self):
        image = Image.new("RGB", (64, 64))
        with self.assertRaisesRegex(ValueError, "dermoscopic images only"):
            inference.run_image_inference(image, None, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "clinical photographs are unsupported"):
            inference.run_image_inference(
                image,
                None,
                torch.device("cpu"),
                image_status={"modality": "clinical"},
            )

    @unittest.skipUnless(
        RUN_DIRECTORY.is_dir() and DEMO_IMAGE.is_file(),
        "Local Derm7pt sample and versioned model artifacts are unavailable.",
    )
    def test_local_image_completes_full_pipeline_and_generates_expected_result(self):
        image_bytes = DEMO_IMAGE.read_bytes()
        image, image_status = inference.decode_image_upload(
            DEMO_IMAGE.name, image_bytes
        )
        image_status["modality"] = "dermoscopic"
        image_status["source_path"] = str(DEMO_IMAGE.resolve())
        loaded = inference.load_run(RUN_DIRECTORY, torch.device("cpu"))
        result, gradcam = inference.run_image_inference(
            image,
            loaded,
            torch.device("cpu"),
            image_status=image_status,
            include_gradcam=True,
        )

        self.assertEqual(image_status["format"], "JPEG")
        self.assertEqual(image_status["preprocessed_size"], [224, 224])
        self.assertEqual(set(result["concept_predictions"]), set(inference.system.CONCEPTS))
        self.assertEqual(
            set(result["cbm"]["probabilities"]), set(inference.system.CLASS_NAMES)
        )
        self.assertEqual(
            set(result["independent_auditor"]["probabilities"]),
            set(inference.system.CLASS_NAMES),
        )
        for model_name in ("cbm", "independent_auditor", "baseline_comparator"):
            probabilities = result[model_name]["probabilities"].values()
            self.assertAlmostEqual(sum(probabilities), 1.0, places=5)
        self.assertIn("flags", result)
        self.assertIn("entropy_nats", result["cbm"])
        self.assertEqual(result["input"]["modality"], "dermoscopic")
        self.assertEqual(
            len(result["model_artifacts"]["diagnosis_head"]["sha256"]), 64
        )
        self.assertEqual(result["primary_result"]["predicted_class"], result["cbm"]["predicted_class"])
        self.assertEqual(
            result["audit_comparison"]["cbm_and_auditor_agree"],
            result["cbm"]["predicted_class"] == result["independent_auditor"]["predicted_class"],
        )
        self.assertEqual(
            set(result["concept_intervention_sensitivity"]),
            set(inference.system.CONCEPTS),
        )
        self.assertTrue(
            all(
                concept["confidence_status"]
                in {"LOW_HEURISTIC_CONFIDENCE", "ABOVE_TRAINING_REFERENCE"}
                for concept in result["concept_predictions"].values()
            )
        )
        self.assertTrue(gradcam.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(result["ground_truth"], None)
        self.assertIn("not a medical diagnosis", result["research_only_notice"])

    @unittest.skipUnless(
        ENSEMBLE_RUN_DIRECTORIES and DEMO_IMAGE.is_file(),
        "A complete cross-fitted run and local Derm7pt sample are required.",
    )
    def test_cross_fitted_ensemble_completes_full_image_inference(self):
        image, image_status = inference.decode_image_upload(
            DEMO_IMAGE.name, DEMO_IMAGE.read_bytes()
        )
        image_status["modality"] = "dermoscopic"
        loaded = inference.load_run(
            ENSEMBLE_RUN_DIRECTORY, torch.device("cpu")
        )
        self.assertEqual(loaded.deployment_mode, "cross_fitted_fold_ensemble")
        self.assertEqual(len(loaded.concept_models), 5)
        result, gradcam = inference.run_image_inference(
            image,
            loaded,
            torch.device("cpu"),
            image_status=image_status,
            include_gradcam=True,
        )
        self.assertEqual(set(result["concept_predictions"]), set(inference.system.CONCEPTS))
        self.assertEqual(set(result["cbm"]["probabilities"]), set(inference.system.CLASS_NAMES))
        self.assertEqual(result["primary_result"]["predicted_class"], result["cbm"]["predicted_class"])
        self.assertEqual(result["ground_truth"], None)
        self.assertTrue(gradcam.startswith(b"\x89PNG\r\n\x1a\n"))

    @unittest.skipUnless(
        ENSEMBLE_RUN_DIRECTORIES,
        "A complete cross-fitted run is required to test missing fold artifacts.",
    )
    def test_missing_cross_fitted_fold_checkpoint_fails_explicitly(self):
        with tempfile.TemporaryDirectory(prefix="cbm-missing-fold-test-") as temp:
            temporary_run = Path(temp)
            for name in (
                "experiment_config.json",
                "validation_report.json",
                "aligned_diagnosis_head.pth",
            ):
                shutil.copy2(ENSEMBLE_RUN_DIRECTORY / name, temporary_run / name)
            config_path = temporary_run / "experiment_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["concept_fold_checkpoints"][0]["path"] = (
                "concept_folds/missing_fold_checkpoint.pth"
            )
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                FileNotFoundError, "Required concept-fold checkpoint not found"
            ):
                inference.load_run(temporary_run, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
