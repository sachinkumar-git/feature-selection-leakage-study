"""Nogueira, Sechidis and Brown (2018) stability estimator and its variance.
"""

from itertools import combinations
import unittest

import numpy as np

import helpers  # noqa: F401
from nogueira_stability import nogueira_stability, nogueira_summary, nogueira_variance, selection_matrix
from stability_metrics import kuncheva_index


class NogueiraStabilityTests(unittest.TestCase):
    def test_identical_sets_have_stability_one_and_zero_variance(self):
        Z = selection_matrix([["a", "b"]] * 4, list("abcdef"))
        self.assertAlmostEqual(nogueira_stability(Z), 1.0)
        self.assertAlmostEqual(nogueira_variance(Z), 0.0)

    def test_hand_computed_value(self):
        # p_f = 0.5 for all four features, k_bar = 2, d = 4, M = 2:
        # 1 - (2 * 0.25) / 0.25 = -1.
        Z = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
        self.assertAlmostEqual(nogueira_stability(Z), -1.0)

    def test_equal_sizes_reduce_to_mean_pairwise_kuncheva(self):
        rng = np.random.default_rng(5)
        d = 30
        sets = [set(rng.choice(d, size=6, replace=False).tolist()) for _ in range(7)]
        expected = np.mean([kuncheva_index(a, b, d) for a, b in combinations(sets, 2)])
        Z = selection_matrix(sets, list(range(d)))
        self.assertAlmostEqual(nogueira_stability(Z), expected, places=12)

    def test_variable_sizes_are_supported(self):
        sets = [{0, 1, 2}, {0, 1}, {0, 1, 2, 3}, {0}]
        Z = selection_matrix(sets, list(range(10)))
        summary = nogueira_summary(Z)
        self.assertTrue(np.isfinite(summary["nogueira"]))
        self.assertAlmostEqual(summary["mean_set_size"], 2.5)
        self.assertLessEqual(summary["nogueira_ci_low_nominal"], summary["nogueira"])
        self.assertGreaterEqual(summary["nogueira_variance"], 0.0)
        with self.assertRaises(ValueError):
            kuncheva_index({0, 1, 2}, {0, 1}, 10)

    def test_variance_matches_reference_loop(self):
        rng = np.random.default_rng(11)
        Z = (rng.random((8, 25)) < 0.3).astype(int)
        M, d = Z.shape
        p, k = Z.mean(axis=0), Z.sum(axis=1)
        k_bar = k.mean()
        denominator = (k_bar / d) * (1 - k_bar / d)
        phi = nogueira_stability(Z)
        values = [(1 / denominator) * (np.mean(Z[i] * p) - k[i] * k_bar / d**2
                                       + (phi / 2) * (2 * k[i] * k_bar / d**2
                                                      - k[i] / d - k_bar / d + 1))
                  for i in range(M)]
        expected = 4 / M**2 * np.sum((np.array(values) - np.mean(values)) ** 2)
        self.assertAlmostEqual(nogueira_variance(Z), expected, places=12)

    def test_undefined_and_invalid_inputs(self):
        self.assertTrue(np.isnan(nogueira_stability(np.zeros((3, 5)))))
        self.assertTrue(np.isnan(nogueira_stability(np.ones((3, 5)))))
        with self.assertRaises(ValueError):
            nogueira_stability(np.ones((1, 5)))
        with self.assertRaises(ValueError):
            nogueira_stability(np.full((2, 3), 0.5))
        with self.assertRaises(ValueError):
            selection_matrix([["z"]], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
