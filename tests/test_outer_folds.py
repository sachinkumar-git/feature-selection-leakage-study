"""The shared outer-fold manifest: determinism, completeness and reuse.
"""

import csv
import unittest

import numpy as np

from helpers import ROOT
from experiment_config import DEFAULT_CONFIG, make_outer_splits, outer_split_manifest_rows, validate_outer_splits


class OuterFoldManifestTests(unittest.TestCase):
    def _saved_manifest_splits(self):
        with (ROOT / "configs" / "outer_fold_manifest.csv").open(
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            rows = list(csv.DictReader(manifest_file))

        for row_number, row in enumerate(rows, start=1):
            self.assertEqual(int(row["seed"]), DEFAULT_CONFIG.seed)
            self.assertEqual(
                int(row["outer_splits"]),
                DEFAULT_CONFIG.outer_splits,
            )
            self.assertEqual(
                int(row["outer_repeats"]),
                DEFAULT_CONFIG.outer_repeats,
            )
            self.assertEqual(int(row["global_fold"]), row_number)

        return [
            (
                np.fromstring(row["train_indices"], sep=";", dtype=int),
                np.fromstring(row["test_indices"], sep=";", dtype=int),
            )
            for row in rows
        ]

    def test_shared_outer_splits_are_deterministic_and_matched(self):
        labels = np.array([0, 0, 0, 1, 1, 1] * 2)
        first = make_outer_splits(labels)
        second = make_outer_splits(labels)

        self.assertEqual(len(first), DEFAULT_CONFIG.outer_splits * DEFAULT_CONFIG.outer_repeats)
        for (train_a, test_a), (train_b, test_b) in zip(first, second):
            np.testing.assert_array_equal(train_a, train_b)
            np.testing.assert_array_equal(test_a, test_b)

        manifest_rows = outer_split_manifest_rows(labels)
        self.assertEqual(len(manifest_rows), len(first))
        self.assertEqual(
            manifest_rows[0]["test_indices"],
            ";".join(map(str, first[0][1])),
        )
        validate_outer_splits(labels, first)

    def test_saved_manifest_is_complete_and_disjoint(self):
        manifest_splits = self._saved_manifest_splits()

        self.assertEqual(len(manifest_splits), 15)
        test_counts = np.zeros(72, dtype=int)
        for train_idx, test_idx in manifest_splits:
            self.assertEqual(len(train_idx), 48)
            self.assertEqual(len(test_idx), 24)
            self.assertEqual(len(np.unique(train_idx)), len(train_idx))
            self.assertEqual(len(np.unique(test_idx)), len(test_idx))
            self.assertEqual(np.intersect1d(train_idx, test_idx).size, 0)
            np.testing.assert_array_equal(
                np.sort(np.concatenate([train_idx, test_idx])),
                np.arange(72),
            )
            test_counts[test_idx] += 1

        np.testing.assert_array_equal(
            test_counts,
            np.full(72, DEFAULT_CONFIG.outer_repeats),
        )

    def test_saved_manifest_can_be_reused_by_both_models(self):
        splits_for_id3 = self._saved_manifest_splits()
        splits_for_knn = self._saved_manifest_splits()

        for id3_split, knn_split in zip(splits_for_id3, splits_for_knn):
            np.testing.assert_array_equal(id3_split[0], knn_split[0])
            np.testing.assert_array_equal(id3_split[1], knn_split[1])


if __name__ == "__main__":
    unittest.main()
