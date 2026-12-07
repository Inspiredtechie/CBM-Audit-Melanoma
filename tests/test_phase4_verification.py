import unittest

from cross_system_verification.compatibility import normalize_diagnostic_label
from cross_system_verification.verification import (
    confidence_summary,
    probability_metrics,
    verify_orchestrated_result,
)


def orchestrated(cbm_class="Melanoma", auditor_class="MEL", cbm_conf=0.82, auditor_conf=0.76):
    cbm_probs = {"BCC": 0.08, "Nevus": 0.10, "Melanoma": 0.05,
                 "Miscellaneous": 0.00, "SK": 0.00}
    cbm_probability_name = {
        "BCC": "BCC",
        "NV": "Nevus",
        "MEL": "Melanoma",
        "MISC": "Miscellaneous",
        "SK": "SK",
    }.get(normalize_diagnostic_label("cbm", cbm_class))
    if cbm_probability_name:
        cbm_probs[cbm_probability_name] = cbm_conf
    cbm_remaining = 1.0 - cbm_conf
    cbm_other_names = [
        name for name in cbm_probs if name != cbm_probability_name
    ]
    cbm_other_total = sum(cbm_probs[name] for name in cbm_other_names)
    if cbm_probability_name and cbm_other_total > 0:
        cbm_probs = {
            name: (
                cbm_remaining * cbm_probs[name] / cbm_other_total
                if name in cbm_other_names
                else cbm_probs[name]
            )
            for name in cbm_probs
        }
    elif cbm_probability_name is None:
        cbm_total = sum(cbm_probs.values())
        cbm_probs = {name: value / cbm_total for name, value in cbm_probs.items()}
    auditor_probs = {"MEL": 0.05, "NV": 0.09, "BCC": 0.05, "AKIEC": 0.02,
                     "BKL": 0.03, "VASC": 0.02, "DF": 0.03}
    auditor_probability_name = normalize_diagnostic_label("auditor", auditor_class)
    if auditor_probability_name in auditor_probs:
        auditor_probs[auditor_probability_name] = auditor_conf
    auditor_remaining = 1.0 - auditor_conf
    auditor_other_names = [
        name for name in auditor_probs if name != auditor_probability_name
    ]
    auditor_other_total = sum(auditor_probs[name] for name in auditor_other_names)
    if auditor_probability_name in auditor_probs and auditor_other_total > 0:
        auditor_probs = {
            name: (
                auditor_remaining * auditor_probs[name] / auditor_other_total
                if name in auditor_other_names
                else auditor_probs[name]
            )
            for name in auditor_probs
        }
    elif auditor_probability_name not in auditor_probs:
        auditor_total = sum(auditor_probs.values())
        auditor_probs = {
            name: value / auditor_total for name, value in auditor_probs.items()
        }
    return {
        "cbm": {"status": "success", "prediction": {
            "diagnosis": {"predicted_class": cbm_class, "probabilities": cbm_probs}
        }},
        "auditor": {"status": "success", "prediction": {
            "predicted_class": auditor_class,
            "class_probabilities": auditor_probs,
        }},
    }


class Phase4VerificationTests(unittest.TestCase):
    def test_agreement(self):
        result = verify_orchestrated_result(orchestrated())
        self.assertEqual(result["status"], "agreement")
        self.assertEqual(result["matched_class"], "MEL")
        self.assertEqual(result["cbm_canonical_class"], "MEL")
        self.assertEqual(result["auditor_canonical_class"], "MEL")
        self.assertIn("compatible melanoma categories", result["narrative"])
        self.assertIn("agree under the configured compatibility mapping", result["narrative"])

    def test_supported_alias_pairs_agree(self):
        cases = [
            ("Melanoma", "mel", "MEL"),
            ("Melanoma", "MEL", "MEL"),
            ("Melanoma", "melanoma", "MEL"),
            ("Nevus", "NV", "NV"),
            ("BCC", "bcc", "BCC"),
            ("  melanoma  ", " MEL ", "MEL"),
        ]
        for cbm_label, auditor_label, canonical in cases:
            with self.subTest(cbm=cbm_label, auditor=auditor_label):
                result = verify_orchestrated_result(
                    orchestrated(cbm_label, auditor_label)
                )
                self.assertEqual(result["status"], "agreement")
                self.assertEqual(result["matched_class"], canonical)
                self.assertEqual(result["cbm_matched_class"], cbm_label)
                self.assertEqual(result["auditor_matched_class"], auditor_label)

    def test_lowercase_auditor_labels_and_probabilities_match_cbm(self):
        prediction = orchestrated("Melanoma", "mel")
        prediction["auditor"]["prediction"]["class_probabilities"] = {
            label.lower(): value
            for label, value in prediction["auditor"]["prediction"][
                "class_probabilities"
            ].items()
        }

        result = verify_orchestrated_result(prediction)

        self.assertEqual(result["status"], "agreement")
        self.assertEqual(result["auditor_canonical_class"], "MEL")
        self.assertAlmostEqual(
            result["probability_comparison"]["auditor_conditional"]["Melanoma"],
            prediction["auditor"]["prediction"]["class_probabilities"]["mel"]
            / sum(
                prediction["auditor"]["prediction"]["class_probabilities"][key]
                for key in ("bcc", "nv", "mel")
            ),
        )
        self.assertAlmostEqual(
            result["auditor_confidence"]["predicted_probability"],
            prediction["auditor"]["prediction"]["class_probabilities"]["mel"],
        )
        self.assertEqual(
            prediction["auditor"]["prediction"]["predicted_class"],
            "mel",
        )

    def test_melanoma_vs_nevus_is_disagreement(self):
        result = verify_orchestrated_result(orchestrated("Melanoma", "NV"))
        self.assertEqual(result["status"], "disagreement")
        self.assertEqual(result["cbm_canonical_class"], "MEL")
        self.assertEqual(result["auditor_canonical_class"], "NV")

    def test_disagreement(self):
        result = verify_orchestrated_result(orchestrated("Nevus", "MEL"))
        self.assertEqual(result["status"], "disagreement")

    def test_taxonomy_mismatch(self):
        result = verify_orchestrated_result(orchestrated("SK", "BKL"))
        self.assertEqual(result["status"], "taxonomy_mismatch")
        self.assertIn("no explicitly supported direct equivalence", result["narrative"])

    def test_miscellaneous_and_unmatched_auditor_class_remain_mismatch(self):
        for unmatched in ("AKIEC", "VASC", "DF"):
            with self.subTest(auditor=unmatched):
                result = verify_orchestrated_result(
                    orchestrated("Miscellaneous", unmatched)
                )
                self.assertEqual(result["status"], "taxonomy_mismatch")

    def test_unknown_labels_are_unsupported_not_fuzzy_matched(self):
        result = verify_orchestrated_result(
            orchestrated("Melanoma-like", "melanoma-ish")
        )
        self.assertEqual(result["status"], "taxonomy_mismatch")
        self.assertIsNone(result["cbm_canonical_class"])
        self.assertIsNone(result["auditor_canonical_class"])

    def test_missing_inference(self):
        result = verify_orchestrated_result({
            "cbm": {"status": "success", "prediction": {}},
            "auditor": {"status": "failed", "prediction": None},
        })
        self.assertEqual(result["status"], "incomplete")

    def test_probability_comparison_is_restricted_and_valid(self):
        result = probability_metrics(
            {"BCC": 0.2, "Nevus": 0.3, "Melanoma": 0.5, "Miscellaneous": 0.0, "SK": 0.0},
            {"bcc": 0.2, "nv": 0.3, "mel": 0.5, "akiec": 0.0, "bkl": 0.0, "vasc": 0.0, "df": 0.0},
        )
        self.assertTrue(result["restricted"])
        self.assertAlmostEqual(sum(result["cbm_conditional"].values()), 1.0)
        self.assertAlmostEqual(result["cosine_similarity"], 1.0)
        self.assertIn("renormalized over", result["interpretation"])

    def test_low_confidence_is_uncertain(self):
        result = verify_orchestrated_result(orchestrated("Melanoma", "MEL", 0.40, 0.40))
        self.assertEqual(result["status"], "uncertain")


if __name__ == "__main__":
    unittest.main()
