import unittest

from cross_system_verification.compatibility import (
    conditional_shared_distribution,
    direct_prediction_agreement,
    load_compatibility,
    matched_pair,
    normalize_diagnostic_label,
    unmatched_prediction,
)


class Phase4CompatibilityTests(unittest.TestCase):
    def test_versioned_mapping(self):
        config = load_compatibility()
        self.assertEqual(config["schema_version"], 1)
        self.assertEqual(
            config["direct_mappings"],
            {"BCC": "BCC", "Nevus": "NV", "Melanoma": "MEL"},
        )

    def test_direct_mappings(self):
        self.assertEqual(matched_pair("BCC", "BCC"), "BCC")
        self.assertEqual(matched_pair("Nevus", "NV"), "NV")
        self.assertEqual(matched_pair("Melanoma", "MEL"), "MEL")

    def test_explicit_label_normalization(self):
        cases = [
            ("cbm", " Melanoma ", "MEL"),
            ("cbm", "NEVUS", "NV"),
            ("cbm", "bcc", "BCC"),
            ("cbm", "sk", "SK"),
            ("cbm", " Miscellaneous ", "MISC"),
            ("auditor", "mel", "MEL"),
            ("auditor", "MEL", "MEL"),
            ("auditor", "nv", "NV"),
            ("auditor", "bcc", "BCC"),
            ("auditor", "BKL", "BKL"),
            ("auditor", "akiec", "AKIEC"),
            ("auditor", "VASC", "VASC"),
            ("auditor", "df", "DF"),
            ("auditor", "Melanoma", "MEL"),
            ("auditor", "  mystery ", None),
        ]
        for system, raw, expected in cases:
            with self.subTest(system=system, raw=raw):
                self.assertEqual(normalize_diagnostic_label(system, raw), expected)

    def test_no_false_sk_bkl_mapping(self):
        self.assertIsNone(matched_pair("SK", "BKL"))
        self.assertIsNone(direct_prediction_agreement("SK", "BKL"))
        result = unmatched_prediction("SK", "BKL")
        self.assertFalse(result["directly_matched"])

    def test_conditional_distributions(self):
        cbm = conditional_shared_distribution(
            {"BCC": 0.2, "Nevus": 0.3, "Melanoma": 0.5, "Miscellaneous": 0.0, "SK": 0.0},
            "cbm",
        )
        auditor = conditional_shared_distribution(
            {"bcc": 0.2, " nv ": 0.3, "mel": 0.5, "AKIEC": 0.0, "BKL": 0.0, "VASC": 0.0, "DF": 0.0},
            "auditor",
        )
        self.assertAlmostEqual(sum(cbm.values()), 1.0)
        self.assertEqual(cbm, auditor)

    def test_missing_shared_probability_is_not_fabricated_as_zero(self):
        with self.assertRaisesRegex(ValueError, "missing shared classes"):
            conditional_shared_distribution(
                {"BCC": 0.2, "Melanoma": 0.8},
                "cbm",
            )

    def test_unknown_system_class_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown cbm"):
            unmatched_prediction("Unknown", "MEL")


if __name__ == "__main__":
    unittest.main()
