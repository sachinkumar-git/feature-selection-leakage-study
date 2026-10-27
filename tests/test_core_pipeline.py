"""Metrics, classifiers and the core analysis statistics (synthetic fixtures only).
"""

import unittest

from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

import helpers  # noqa: F401
import analyze_core_results as core
import run_baseline_experiment as baseline
import run_id3_experiment as id3


class MetricAndClassifierTests(unittest.TestCase):
    def test_macro_f1_and_balanced_accuracy_by_hand(self):
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 1, 0])
        # Class 0: precision 3/4, recall 3/4, F1 0.75.
        # Class 1: precision 1/2, recall 1/2, F1 0.5.
        self.assertAlmostEqual(
            f1_score(y_true, y_pred, average="macro"), (0.75 + 0.5) / 2)
        self.assertAlmostEqual(
            balanced_accuracy_score(y_true, y_pred), (0.75 + 0.5) / 2)

    def test_knn_three_neighbours_majority_and_distance_ties(self):
        X_train = np.array([[0.0], [0.1], [0.2], [5.0], [5.1]])
        y_train = np.array([0, 0, 1, 1, 1])
        model = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)
        self.assertEqual(model.predict([[0.05]])[0], 0)
        # Equidistant training points: the result is deterministic.
        X_tie = np.array([[-1.0], [1.0], [-2.0], [2.0]])
        y_tie = np.array([0, 1, 0, 1])
        tie_model = KNeighborsClassifier(n_neighbors=3).fit(X_tie, y_tie)
        first = tie_model.predict([[0.0]])
        for _ in range(5):
            np.testing.assert_array_equal(tie_model.predict([[0.0]]), first)

    def test_id3_recovers_known_rule_and_handles_unseen_values(self):
        # Label is 1 exactly when f0 == 1 and f1 == 1 (feature f2 is noise).
        X = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 0], [1, 1, 1],
                      [0, 0, 1], [0, 1, 0], [1, 0, 1], [1, 1, 0]])
        y = (X[:, 0] & X[:, 1]).astype(int)
        names = np.array(["f0", "f1", "f2"])
        tree = id3.build_id3_tree(X, y, names, max_depth=5, min_samples_split=2)
        np.testing.assert_array_equal(id3.predict_batch(tree, X, names), y)
        self.assertIn(tree["feature"], {"f0", "f1"})
        # Unseen category 2 at the root falls back to the node majority (0).
        self.assertEqual(id3.predict_one(tree, np.array([2, 2, 2]), names), 0)

    def test_id3_feature_ties_choose_first_feature(self):
        X = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        y = np.array([0, 0, 1, 1])
        tree = id3.build_id3_tree(X, y, np.array(["first", "second"]))
        self.assertEqual(tree["feature"], "first")

    def test_discretizer_is_fitted_on_training_rows_only(self):
        rng = np.random.default_rng(1)
        X_train = rng.normal(size=(30, 2))
        X_test = rng.normal(loc=50.0, size=(10, 2))
        fitted = id3.make_discretizer().fit(X_train)
        reference = id3.make_discretizer().fit(X_train)
        for a, b in zip(fitted.bin_edges_, reference.bin_edges_):
            np.testing.assert_allclose(a, b)
        self.assertTrue(np.all(fitted.transform(X_test) == 2))
        self.assertEqual(fitted.quantile_method, "averaged_inverted_cdf")

    def test_baseline_helpers_use_training_rows_only(self):
        rng = np.random.default_rng(2)
        X_train = np.vstack([rng.normal(0, 1, (12, 6)), rng.normal(4, 1, (12, 6))])
        y_train = np.array([0] * 12 + [1] * 12)
        X_test = np.vstack([rng.normal(0, 1, (4, 6)), rng.normal(4, 1, (4, 6))])
        names = np.array([f"g{i}" for i in range(6)])
        id3_pred = baseline.fit_predict_id3_all_features(
            X_train, X_test, y_train, names)
        knn_pred = baseline.fit_predict_knn_all_features(X_train, X_test, y_train)
        expected = np.array([0] * 4 + [1] * 4)
        np.testing.assert_array_equal(knn_pred, expected)
        self.assertGreaterEqual((id3_pred == expected).mean(), 0.75)
        # Predictions for one test row do not depend on other test rows.
        single = baseline.fit_predict_knn_all_features(X_train, X_test[:1], y_train)
        self.assertEqual(single[0], knn_pred[0])


class CoreAnalysisTests(unittest.TestCase):
    def test_holm_adjustment(self):
        adjusted = core.holm([0.01, 0.04, 0.03, np.nan])
        np.testing.assert_allclose(adjusted[:3], [0.03, 0.06, 0.06])
        self.assertTrue(np.isnan(adjusted[3]))

    def test_corrected_resampled_t(self):
        diff = np.array([0.1, 0.0, 0.2, 0.1, 0.05])
        t_value, p_value = core.corrected_resampled_t(diff, n_train=48, n_test=24)
        expected = diff.mean() / np.sqrt((1 / 5 + 0.5) * diff.var(ddof=1))
        self.assertAlmostEqual(t_value, expected)
        # The correction makes the test more conservative than a paired t.
        naive = diff.mean() / np.sqrt(diff.var(ddof=1) / 5)
        self.assertLess(abs(t_value), abs(naive))
        self.assertTrue(0 < p_value < 1)
        self.assertTrue(all(np.isnan(core.corrected_resampled_t(np.zeros(5)))))


if __name__ == "__main__":
    unittest.main()
