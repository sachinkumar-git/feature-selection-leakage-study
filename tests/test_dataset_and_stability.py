"""Dataset validation and the pairwise stability metrics (Jaccard, Kuncheva).
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from helpers import synthetic_frame
from leukemia_data import load_processed_dataset, validate_expression_frame
from stability_metrics import jaccard_similarity, kuncheva_index, pairwise_stability, selection_frequency


class DatasetValidationTests(unittest.TestCase):
    def test_valid_frame_summary(self):
        summary = validate_expression_frame(synthetic_frame())
        self.assertEqual(summary["n_samples"], 8)
        self.assertEqual(summary["n_features"], 4)
        self.assertEqual(summary["class_counts"], {"ALL": 5, "AML": 3})
        self.assertEqual(summary["missing_values"], 0)

    def test_missing_predictors_are_counted_not_rejected(self):
        frame = synthetic_frame()
        frame.iloc[0, 0] = np.nan
        frame.iloc[3, 2] = np.nan
        self.assertEqual(validate_expression_frame(frame)["missing_values"], 2)

    def test_invalid_inputs_raise(self):
        cases = {}
        frame = synthetic_frame()
        cases["no target"] = frame.drop(columns="target")
        frame = synthetic_frame()
        frame.loc[0, "target"] = None
        cases["missing label"] = frame
        frame = synthetic_frame()
        frame.iloc[1, 1] = np.inf
        cases["infinite"] = frame
        frame = synthetic_frame()
        frame["a"] = frame["a"].astype(str)
        cases["non-numeric"] = frame
        frame = synthetic_frame()
        frame.columns = ["a", "a", "c", "d", "target"]
        cases["duplicate names"] = frame
        frame = synthetic_frame()
        frame["target"] = "ALL"
        cases["one class"] = frame
        for name, bad in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    validate_expression_frame(bad)

    def test_loader_rejects_unpublished_shape_and_missing_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "fixture.csv"
            synthetic_frame().to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_processed_dataset(path)
            X, y, names, classes, _ = load_processed_dataset(
                path, expect_published_shape=False,
            )
            self.assertEqual(X.shape, (8, 4))
            np.testing.assert_array_equal(classes, ["ALL", "AML"])
            np.testing.assert_array_equal(y, [0] * 5 + [1] * 3)
            with self.assertRaises(FileNotFoundError):
                load_processed_dataset(Path(temp_dir) / "absent.csv")


class StabilityMetricTests(unittest.TestCase):
    def test_jaccard(self):
        self.assertEqual(jaccard_similarity({"a", "b"}, {"a", "b"}), 1.0)
        self.assertEqual(jaccard_similarity({"a", "b"}, {"c", "d"}), 0.0)
        self.assertAlmostEqual(jaccard_similarity("abc", "bcd"), 2 / 4)
        self.assertEqual(jaccard_similarity(set(), set()), 1.0)

    def test_kuncheva_known_values(self):
        # n = 10, k = 2: identical -> 1, disjoint -> (0*10 - 4) / (2*8).
        self.assertAlmostEqual(kuncheva_index("ab", "ab", 10), 1.0)
        self.assertAlmostEqual(kuncheva_index("ab", "cd", 10), -0.25)
        # r = 1: (10 - 4) / 16.
        self.assertAlmostEqual(kuncheva_index("ab", "ac", 10), 6 / 16)
        # r = 9, k = 10, n = 100.
        a = set(range(10))
        b = set(range(9)) | {99}
        self.assertAlmostEqual(kuncheva_index(a, b, 100), (9 * 100 - 100) / (10 * 90))

    def test_kuncheva_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            kuncheva_index("ab", "abc", 10)
        with self.assertRaises(ValueError):
            kuncheva_index("ab", "ab", 2)
        with self.assertRaises(ValueError):
            kuncheva_index("", "", 10)

    def test_pairwise_and_frequency(self):
        sets = [{"a", "b"}, {"a", "c"}, {"a", "b"}]
        rows = pairwise_stability(sets, 10)
        self.assertEqual(len(rows), 3)
        self.assertEqual([(r["set_i"], r["set_j"]) for r in rows],
                         [(1, 2), (1, 3), (2, 3)])
        self.assertEqual(rows[1]["jaccard"], 1.0)
        self.assertEqual(selection_frequency(sets), {"a": 3, "b": 2, "c": 1})


if __name__ == "__main__":
    unittest.main()
