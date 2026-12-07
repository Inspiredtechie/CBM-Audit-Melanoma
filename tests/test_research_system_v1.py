import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import run_research_system_v1 as system


class ResearchSystemV1Tests(unittest.TestCase):
    def test_validate_feature_matrix_checks_each_probability_block(self):
        features = np.zeros((2, 19), dtype=np.float32)
        offset = 0
        for concept in system.CONCEPTS:
            width = {"regression_structures": 2, "blue_whitish_veil": 2}.get(
                concept, 3
            )
            features[:, offset : offset + width] = 1.0 / width
            offset += width

        system.validate_feature_matrix(
            features,
            {
                "pigment_network": 3,
                "streaks": 3,
                "pigmentation": 3,
                "regression_structures": 2,
                "dots_and_globules": 3,
                "blue_whitish_veil": 2,
                "vascular_structures": 3,
            },
            expected_rows=2,
        )

        features[0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "not normalized"):
            system.validate_feature_matrix(
                features,
                {
                    "pigment_network": 3,
                    "streaks": 3,
                    "pigmentation": 3,
                    "regression_structures": 2,
                    "dots_and_globules": 3,
                    "blue_whitish_veil": 2,
                    "vascular_structures": 3,
                },
            )

    def test_compute_metrics_reports_five_class_and_melanoma_ovr(self):
        labels = np.arange(5, dtype=np.int64)
        probabilities = np.eye(5, dtype=np.float32) * 0.8 + 0.04
        report = system.compute_metrics(
            labels,
            probabilities,
            system.CLASS_NAMES,
            bootstrap_replicates=20,
            seed=7,
        )

        self.assertEqual(report["sample_count"], 5)
        self.assertEqual(report["confusion_matrix_order"], system.CLASS_NAMES)
        self.assertEqual(report["melanoma_one_vs_rest"]["positive_count"], 1)
        self.assertEqual(report["melanoma_one_vs_rest"]["sensitivity_recall"], 1.0)
        self.assertIn("macro_f1", report["bootstrap_95_percent_ci"])
        self.assertAlmostEqual(report["multiclass_brier_score"], 0.032)

    def test_concept_metrics_reports_support_and_missing_labels(self):
        mapping = {
            concept: {
                str(class_id): f"class_{class_id}"
                for class_id in range(
                    {"regression_structures": 2, "blue_whitish_veil": 2}.get(
                        concept, 3
                    )
                )
            }
            for concept in system.CONCEPTS
        }
        dimensions = {
            concept: len(mapping[concept]) for concept in system.CONCEPTS
        }
        features = np.zeros((2, 19), dtype=np.float32)
        targets = np.zeros((2, 7), dtype=np.int64)
        offset = 0
        for concept in system.CONCEPTS:
            width = dimensions[concept]
            features[:, offset] = 1.0
            offset += width
        targets[1, 0] = -1

        metrics = system.concept_metrics(targets, features, mapping, dimensions)

        self.assertEqual(metrics["pigment_network"]["sample_count"], 1)
        self.assertEqual(metrics["pigment_network"]["missing_label_count"], 1)
        self.assertEqual(
            metrics["pigment_network"]["category_support"]["class_0"], 1
        )

    def test_feature_distribution_summary_compares_probability_blocks(self):
        dimensions = {
            "pigment_network": 3,
            "streaks": 3,
            "pigmentation": 3,
            "regression_structures": 2,
            "dots_and_globules": 3,
            "blue_whitish_veil": 2,
            "vascular_structures": 3,
        }
        mapping = {
            concept: {
                str(index): f"class_{index}"
                for index in range(width)
            }
            for concept, width in dimensions.items()
        }
        train = np.zeros((2, 19), dtype=np.float32)
        validation = np.zeros((1, 19), dtype=np.float32)
        offset = 0
        for width in dimensions.values():
            train[:, offset] = 1.0
            validation[:, offset + width - 1] = 1.0
            offset += width

        summary = system.summarize_concept_feature_distributions(
            train, validation, dimensions, mapping
        )

        self.assertTrue(summary["same_checkpoint_and_transform"])
        self.assertTrue(summary["train_features_are_in_sample"])
        self.assertAlmostEqual(
            summary["concepts"]["pigment_network"][
                "mean_absolute_category_probability_mean_difference"
            ],
            2 / 3,
        )
        self.assertEqual(
            summary["concepts"]["pigment_network"][
                "validation_predicted_category_counts"
            ]["class_2"],
            1,
        )

    def test_disagreement_summary_measures_actual_cbm_errors(self):
        summary = system.summarize_disagreement_detection(
            np.array([0, 1, 2, 2, 2]),
            np.array([0, 0, 1, 1, 2]),
            np.array([0, 0, 2, 2, 0]),
            review_flags=np.array([False, True, True, False, True]),
        )

        self.assertEqual(summary["agreement_count"], 2)
        self.assertEqual(summary["disagreement_count"], 3)
        self.assertAlmostEqual(summary["cbm_error_rate_when_models_agree"], 0.5)
        self.assertAlmostEqual(
            summary["cbm_error_rate_when_models_disagree"], 2 / 3
        )
        self.assertAlmostEqual(
            summary["cbm_error_detection_sensitivity_of_disagreement"], 2 / 3
        )
        self.assertAlmostEqual(
            summary["cbm_error_precision_among_disagreements"], 2 / 3
        )
        self.assertEqual(summary["review_flagged_case_count"], 3)
        self.assertAlmostEqual(summary["review_flag_coverage"], 0.6)
        self.assertAlmostEqual(summary["cbm_errors_captured_by_review_flags"], 2 / 3)
        self.assertAlmostEqual(
            summary["remaining_cbm_error_rate_when_unflagged"], 0.5
        )

    def test_disagreement_summary_rejects_mismatched_labels(self):
        with self.assertRaisesRegex(ValueError, "matching 1D arrays"):
            system.summarize_disagreement_detection(
                np.array([0, 1]), np.array([0]), np.array([1, 1])
            )

    def test_oof_fold_assignment_keeps_case_groups_together(self):
        from scripts import run_oof_ensemble_cbm_v2 as oof_runner

        labels = np.tile(np.arange(5), 10)
        groups = np.repeat(np.arange(10), 5)
        frame = pd.DataFrame({"case_num": groups})
        folds = oof_runner.make_case_grouped_folds(frame, labels, "case_num")
        heldout_counts = np.zeros(len(frame), dtype=np.int8)
        for train_positions, heldout_positions in folds:
            self.assertFalse(
                set(groups[train_positions]) & set(groups[heldout_positions])
            )
            heldout_counts[heldout_positions] += 1
        np.testing.assert_array_equal(heldout_counts, np.ones(len(frame), dtype=np.int8))

    def test_dataset_loader_resolves_dermoscopic_path_not_clinic_path(self):
        concept_categories = {
            "pigment_network": ["absent", "typical", "atypical"],
            "streaks": ["absent", "regular", "irregular"],
            "pigmentation": ["absent", "regular", "irregular"],
            "regression_structures": ["absent", "present"],
            "dots_and_globules": ["absent", "regular", "irregular"],
            "blue_whitish_veil": ["absent", "present"],
            "vascular_structures": ["absent", "regular", "irregular"],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "meta").mkdir()
            (root / "images" / "Clinic").mkdir(parents=True)
            (root / "images" / "Derm").mkdir(parents=True)
            for name in ("clinic.jpg", "dermoscopy.jpg"):
                path = (
                    root / "images" / ("Clinic" if name == "clinic.jpg" else "Derm") / name
                )
                path.write_bytes(b"local test fixture")
            (root / "meta" / "train_indexes.csv").write_text("0\n")
            (root / "meta" / "valid_indexes.csv").write_text("1\n")
            metadata_path = root / "verified.csv"
            rows = []
            for index in range(2):
                row = {
                    "diagnosis_5class": system.CLASS_NAMES[2],
                    "diagnosis_id": 2,
                    "image_path": "Clinic/clinic.jpg",
                    "derm": "Derm/dermoscopy.jpg",
                }
                for concept, categories in concept_categories.items():
                    row[f"{concept}_grouped"] = categories[0]
                    row[f"{concept}_id"] = 0
                rows.append(row)
            pd.DataFrame(rows).to_csv(metadata_path, index=False)
            concept_mapping_path = root / "concepts.json"
            concept_mapping_path.write_text(
                json.dumps(
                    {
                        concept: {
                            str(index): category
                            for index, category in enumerate(categories)
                        }
                        for concept, categories in concept_categories.items()
                    }
                )
            )
            diagnosis_mapping_path = root / "diagnosis.json"
            diagnosis_mapping_path.write_text(
                json.dumps(
                    {
                        str(index): name
                        for index, name in enumerate(system.CLASS_NAMES)
                    }
                )
            )

            with (
                patch.object(system, "METADATA_PATH", metadata_path),
                patch.object(system, "CONCEPT_MAPPING_PATH", concept_mapping_path),
                patch.object(system, "DIAGNOSIS_MAPPING_PATH", diagnosis_mapping_path),
                patch.object(system, "EXPECTED_SIZES", {"train": 1, "valid": 1}),
            ):
                train, _, _, _, _ = system.load_train_validation(root)

            self.assertEqual(
                Path(train.loc[0, "resolved_image_path"]),
                (root / "images" / "Derm" / "dermoscopy.jpg").resolve(),
            )

    def test_run_directory_refuses_to_overwrite(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temporary_directory:
            existing = Path(temporary_directory) / "existing"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                system.create_run_dir(existing)


if __name__ == "__main__":
    unittest.main()
