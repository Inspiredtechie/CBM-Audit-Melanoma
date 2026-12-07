import unittest

from PIL import Image

from scripts import audit_dataset_provenance as audit


class DatasetProvenanceAuditTests(unittest.TestCase):
    def test_perceptual_hash_is_stable_for_same_visual_content(self):
        image = Image.new("RGB", (40, 40), color=(130, 45, 72))

        first = audit.perceptual_hash(image)
        second = audit.perceptual_hash(image.copy())

        self.assertEqual(first, second)
        self.assertEqual(len(first), 16)
        self.assertEqual(audit.hamming_distance(first, second), 0)

    def test_hamming_distance_counts_changed_bits(self):
        self.assertEqual(audit.hamming_distance("0000000000000000", "000000000000000f"), 4)

    def test_perceptual_candidates_include_same_hash_distinct_files(self):
        records = [
            {"phash64": "0123456789abcdef"},
            {"phash64": "0123456789abcdef"},
        ]

        self.assertEqual(audit._perceptual_candidates(records), [(0, 1, 0)])

    def test_split_summary_uses_candidate_edges_not_transitive_group_members(self):
        group = {
            "members": [
                {"dataset": "ISIC", "relative_path": "Train/a/x.jpg", "split_memberships": ["Train"]},
                {"dataset": "ISIC", "relative_path": "Train/b/y.jpg", "split_memberships": ["Train"]},
                {"dataset": "ISIC", "relative_path": "Test/a/z.jpg", "split_memberships": ["Test"]},
            ],
            "candidate_edges": [
                {"left_member_index": 0, "right_member_index": 1, "hamming_distance": 2},
                {"left_member_index": 1, "right_member_index": 2, "hamming_distance": 3},
            ],
            "evidence_class": "probable_visual_match",
            "max_candidate_edge_hamming_distance": 3,
        }

        result = audit._split_pair_summaries([group])

        self.assertEqual(result["pair_counts_by_cross_split"], {"Test/Train": 1})
        self.assertEqual(len(result["examples_capped_at_30_per_pair"]["Test/Train"]), 1)


if __name__ == "__main__":
    unittest.main()
