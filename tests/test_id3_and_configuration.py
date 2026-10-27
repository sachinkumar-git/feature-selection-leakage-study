"""ID3 entropy, information gain and tree construction; import safety.
"""

import hashlib
import unittest

import numpy as np

from helpers import ROOT
import run_id3_experiment as id3


class Id3CoreTests(unittest.TestCase):
    def test_entropy_and_information_gain(self):
        self.assertAlmostEqual(id3.calculate_entropy([]), 0.0)
        self.assertAlmostEqual(
            id3.calculate_entropy([0, 0, 1, 1]),
            1.0,
        )
        self.assertAlmostEqual(
            id3.calculate_information_gain(
                np.array([0, 0, 1, 1]),
                np.array([0, 0, 1, 1]),
            ),
            1.0,
        )
        self.assertAlmostEqual(
            id3.calculate_information_gain(
                np.array([0, 0, 1, 1]),
                np.array([1, 1, 1, 1]),
            ),
            0.0,
        )

    def test_pure_node_is_leaf(self):
        tree = id3.build_id3_tree(
            np.array([[0], [1], [0]]),
            np.array([1, 1, 1]),
            np.array(["feature"]),
        )
        self.assertEqual(tree, {"leaf": 1})

    def test_empty_labels_raise_and_exhausted_features_use_majority(self):
        with self.assertRaises(ValueError):
            id3.build_id3_tree(
                np.empty((0, 1), dtype=int),
                np.array([], dtype=int),
                np.array(["feature"]),
            )

        tree = id3.build_id3_tree(
            np.empty((4, 0), dtype=int),
            np.array([0, 0, 1, 1]),
            np.array([], dtype=object),
        )
        self.assertEqual(tree, {"leaf": 0})

    def test_depth_and_minimum_sample_thresholds_stop_splitting(self):
        X = np.array([[0], [0], [1], [1]])
        y = np.array([0, 0, 1, 1])
        names = np.array(["feature"])

        depth_limited = id3.build_id3_tree(
            X,
            y,
            names,
            max_depth=0,
        )
        min_sample_limited = id3.build_id3_tree(
            X,
            y,
            names,
            min_samples_split=5,
        )

        self.assertEqual(depth_limited, {"leaf": 0})
        self.assertEqual(min_sample_limited, {"leaf": 0})

    def test_tree_and_predictions_are_deterministic(self):
        X = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
        y = np.array([0, 0, 1, 1])
        names = np.array(["first", "second"])

        tree_a = id3.build_id3_tree(X, y, names)
        tree_b = id3.build_id3_tree(X, y, names)

        self.assertEqual(tree_a, tree_b)
        np.testing.assert_array_equal(
            id3.predict_batch(tree_a, X, names),
            y,
        )


class ImportSafetyTests(unittest.TestCase):
    def test_import_does_not_modify_existing_result_files(self):
        result_files = sorted((ROOT / "results" / "tables").glob("*.csv"))
        before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in result_files
        }

        self.assertTrue(callable(id3.main))
        self.assertTrue(callable(id3.build_id3_tree))

        after = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in result_files
        }
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
