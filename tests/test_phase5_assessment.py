import unittest

from cross_system_verification.assessment import build_unified_assessment


class Phase5AssessmentTests(unittest.TestCase):
    def sample(self, verification_status="agreement"):
        return {
            "image_id": "sha256-only",
            "image": {"filename": "case.png", "sha256": "abc"},
            "cbm": {
                "status": "success",
                "prediction": {
                    "diagnosis": {
                        "predicted_class": "Melanoma",
                        "confidence": 0.82,
                        "probabilities": {"BCC": 0.08, "Nevus": 0.10, "Melanoma": 0.82},
                    },
                    "concepts": {
                        "pigment_network": {
                            "predicted_class": "atypical",
                            "confidence": 0.6,
                            "probabilities": {"absent": 0.2, "typical": 0.2, "atypical": 0.6},
                        }
                    },
                    "concept_probability_vector": [0.1] * 19,
                    "model": {"model_version": "CBM-test"},
                },
            },
            "auditor": {
                "status": "success",
                "prediction": {
                    "predicted_class": "MEL",
                    "class_probabilities": {"MEL": 0.76, "NV": 0.24},
                    "model_name": "Auditor-test",
                    "checkpoint_hash": "auditor-hash",
                },
            },
        }

    def test_builds_unified_success_assessment(self):
        assessment = build_unified_assessment(
            self.sample(),
            {"status": "agreement", "narrative": "Test"},
        )
        self.assertEqual(assessment["assessment_state"], "direct_agreement")
        self.assertEqual(assessment["cbm"]["diagnosis"], "Melanoma")
        self.assertEqual(assessment["auditor"]["diagnosis"], "MEL")
        self.assertEqual(len(assessment["cbm"]["concept_probability_vector"]), 19)

    def test_partial_inference_never_fabricates_missing_model(self):
        orchestrated = self.sample()
        orchestrated["auditor"]["status"] = "failed"
        orchestrated["auditor"]["prediction"] = None
        assessment = build_unified_assessment(
            orchestrated,
            {"status": "incomplete", "narrative": "Missing"},
        )
        self.assertEqual(assessment["assessment_state"], "partial_inference")
        self.assertIsNone(assessment["auditor"]["diagnosis"])

    def test_unmatched_result_is_mismatch_not_agreement(self):
        assessment = build_unified_assessment(
            self.sample(),
            {"status": "taxonomy_mismatch", "narrative": "Mismatch"},
        )
        self.assertEqual(assessment["assessment_state"], "taxonomy_mismatch")


if __name__ == "__main__":
    unittest.main()
