"""Novelty sweeps: selector isolation, fold identity, label/sample handling, and
fold-for-fold reproduction of the published Golub results (Table I)."""

import unittest

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

import helpers
from leakage_study.experiments import novelty
from leakage_study.folds import make_outer_splits
from leakage_study.models.knn import preprocess_fold
from leakage_study.paths import CORE_DIR, TABLES_DIR

CFG = novelty.load_config()


class RecordingSelector(SelectKBest):
    """SelectKBest that keeps a copy of every matrix and label vector it is fitted on."""

    calls = []

    def fit(self, X, y):
        RecordingSelector.calls.append((np.array(X, copy=True), np.array(y, copy=True)))
        return super().fit(X, y)


def recording_factory(name, k, seed):
    return RecordingSelector(score_func=f_classif, k=k)


class SelectorIsolationTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = helpers.synthetic_problem(seed=3, n=30, d=40)
        self.splits = novelty.outer_splits(self.y, CFG, cv_seed=42)

    def test_selection_rows(self):
        for train_idx, test_idx in self.splits:
            safe = novelty.selection_rows("safe", train_idx, len(self.y))
            np.testing.assert_array_equal(safe, train_idx)
            self.assertEqual(np.intersect1d(safe, test_idx).size, 0)
            np.testing.assert_array_equal(novelty.selection_rows("leaky", train_idx, len(self.y)),
                                          np.arange(len(self.y)))

    def test_selector_inputs_for_both_classifiers(self):
        for classifier in ("ID3", "k-NN"):
            for train_idx, test_idx in self.splits[:3]:
                RecordingSelector.calls = []
                novelty.evaluate_fold(self.X, self.y, train_idx, test_idx, classifier,
                                      "ANOVA", 5, CFG, selector_factory=recording_factory)
                (X_safe, y_safe), (X_leaky, y_leaky) = RecordingSelector.calls
                if classifier == "k-NN":
                    X_train_view, _, X_all_view, _, _ = preprocess_fold(
                        self.X[train_idx], self.X[test_idx], self.X)
                else:  # no missing values: imputation is the identity
                    X_train_view, X_all_view = self.X[train_idx], self.X
                # Safe: exactly the training rows and their labels, no test row.
                np.testing.assert_array_equal(y_safe, self.y[train_idx])
                np.testing.assert_allclose(X_safe, X_train_view)
                for row in X_all_view[test_idx]:
                    self.assertFalse(np.any(np.all(np.isclose(X_safe, row), axis=1)))
                # Leaky: every row and every label.
                self.assertEqual(len(y_leaky), len(self.y))
                np.testing.assert_array_equal(y_leaky, self.y)
                np.testing.assert_allclose(X_leaky, X_all_view)


class FoldAndLevelTests(unittest.TestCase):
    def test_folds_complete_and_shared(self):
        X, y = helpers.synthetic_problem(seed=1, n=30, d=10)
        splits = novelty.outer_splits(y, CFG, cv_seed=42)
        self.assertEqual(len(splits), CFG["outer_splits"] * CFG["outer_repeats"])
        counts = np.zeros(len(y), int)
        for train_idx, test_idx in splits:
            self.assertEqual(np.intersect1d(train_idx, test_idx).size, 0)
            counts[test_idx] += 1
        self.assertTrue(np.all(counts == CFG["outer_repeats"]))
        # Rep 0 uses the published fold generator and seed.
        for (a, b), (c, d) in zip(splits, make_outer_splits(y)):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)

    def test_label_corruption(self):
        y = np.array([0] * 40 + [1] * 22)
        np.testing.assert_array_equal(novelty.corrupt_labels(y, "real", 1), y)
        for level, n_flip in (("flip10", 6), ("flip30", 19)):
            z = novelty.corrupt_labels(y, level, 1000)
            self.assertEqual(int((z != y).sum()), n_flip)
            np.testing.assert_array_equal(z, novelty.corrupt_labels(y, level, 1000))
        s = novelty.corrupt_labels(y, "shuffled", 1000)
        self.assertEqual(s.sum(), y.sum())
        self.assertFalse(np.array_equal(s, y))

    def test_stratified_subsample(self):
        y = np.array([0] * 47 + [1] * 25)
        for n in (20, 30, 40, 50):
            rows = novelty.stratified_subsample(y, n, 2000, 4)
            self.assertEqual(len(rows), n)
            self.assertEqual(len(np.unique(rows)), n)
            self.assertGreaterEqual(np.bincount(y[rows]).min(), 4)
            self.assertLessEqual(abs(y[rows].sum() - round(n * 25 / 72)), 1)
        np.testing.assert_array_equal(novelty.stratified_subsample(y, 72, 0, 4), np.arange(72))


@unittest.skipUnless(helpers.DATA_AVAILABLE, "Golub dataset not available locally")
class GolubRegressionTests(unittest.TestCase):
    """Rep 0, real labels, full n, k = 50 must equal the saved core results."""

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = novelty.load_dataset("golub")
        cls.saved = pd.read_csv(CORE_DIR / "core_fold_results.csv")
        cls.splits = novelty.outer_splits(cls.y, CFG, CFG["cv_seed_base"])

    def check(self, classifier, selector, selected_file, selected_name):
        saved = self.saved[(self.saved.classifier == classifier)
                           & (self.saved.selector == selector)]
        genes = pd.read_csv(TABLES_DIR / selected_file)
        genes = genes[genes.selector == selected_name]
        means = {"safe": [], "leaky": []}
        for g, (train_idx, test_idx) in enumerate(self.splits, 1):
            r = novelty.evaluate_fold(self.X, self.y, train_idx, test_idx,
                                      classifier, selector, 50, CFG)
            for mode in ("safe", "leaky"):
                expected = saved[(saved.condition == mode) & (saved.global_fold == g)]
                self.assertEqual(len(expected), 1)
                self.assertAlmostEqual(r[mode], expected.macro_f1.iloc[0], places=12,
                                       msg=f"{classifier} {selector} {mode} fold {g}")
                names = ";".join(f"gene_{i + 1:04d}" for i in r[f"{mode}_idx"])
                saved_names = genes[(genes.selection_mode == mode)
                                    & (genes.global_fold == g)].selected_genes.iloc[0]
                self.assertEqual(names, saved_names, f"{classifier} {mode} fold {g} genes")
                means[mode].append(r[mode])
        return {m: float(np.mean(v)) for m, v in means.items()}

    def test_id3_anova(self):
        m = self.check("ID3", "ANOVA", "shared_3x5_id3_selected_features.csv", "ANOVA")
        self.assertEqual((round(m["safe"], 3), round(m["leaky"], 3)), (0.871, 0.880))

    def test_knn_anova(self):
        m = self.check("k-NN", "ANOVA", "shared_3x5_knn_phase6_corrected_selected_features.csv",
                       "anova")
        self.assertEqual((round(m["safe"], 3), round(m["leaky"], 3)), (0.954, 0.960))


if __name__ == "__main__":
    unittest.main()
