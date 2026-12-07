import unittest

import torch

from scripts import local_inference_demo as demo


class LocalInferenceDemoTests(unittest.TestCase):
    def test_probability_vector_has_expected_order_and_dimension(self):
        logits = {
            concept: torch.arange(class_count, dtype=torch.float32).unsqueeze(0) + index
            for index, (concept, class_count) in enumerate(demo.EXPECTED_NUM_CLASSES.items())
        }

        features = demo.build_concept_probability_vector(logits)

        self.assertEqual(tuple(features.shape), (1, 19))
        start = 0
        for concept in demo.CONCEPTS:
            class_count = demo.EXPECTED_NUM_CLASSES[concept]
            expected = torch.softmax(logits[concept], dim=1)[0]
            actual = features[0, start : start + class_count]
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual.sum(), torch.tensor(1.0), atol=1e-5, rtol=0)
            start += class_count
        self.assertEqual(start, demo.BOTTLENECK_DIMENSION)

    def test_probability_vector_rejects_wrong_head_order(self):
        logits = {
            concept: torch.zeros(1, class_count)
            for concept, class_count in demo.EXPECTED_NUM_CLASSES.items()
        }
        reordered = dict(reversed(list(logits.items())))

        with self.assertRaisesRegex(ValueError, "saved concept order"):
            demo.build_concept_probability_vector(reordered)

    def test_probability_vector_rejects_wrong_head_dimension(self):
        logits = {
            concept: torch.zeros(1, class_count)
            for concept, class_count in demo.EXPECTED_NUM_CLASSES.items()
        }
        logits["pigment_network"] = torch.zeros(1, 2)

        with self.assertRaisesRegex(ValueError, "pigment_network"):
            demo.build_concept_probability_vector(logits)

    def test_diagnosis_head_accepts_only_nineteen_features(self):
        model = demo.DiagnosisHead(demo.BOTTLENECK_DIMENSION, len(demo.DIAGNOSIS_NAMES))
        self.assertEqual(tuple(model(torch.zeros(1, 19)).shape), (1, 5))

        with self.assertRaisesRegex(ValueError, "exactly 19"):
            model(torch.zeros(1, 20))


if __name__ == "__main__":
    unittest.main()
