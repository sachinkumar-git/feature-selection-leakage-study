"""Outer-test isolation of consensus selection, inference helpers and real-data checks.

Tests in ``ConsensusRealDataTests`` need the local processed dataset and are
skipped without it.
"""

import json
import unittest

import numpy as np

from helpers import DATA_AVAILABLE, ROOT, synthetic_problem
from analyze_consensus_results import corrected_interval
from experiment_config import load_outer_split_manifest
from leukemia_data import load_processed_dataset
import consensus_selection as cs
import run_consensus_experiment as runner


class OuterTestIsolationTests(unittest.TestCase):
    CONFIG = {"inner_splits": 5, "k_grid": [3, 6], "tau_grid": [0.6, 1.0]}

    def _fold(self, X, y, train, test):
        names = np.array([f"g{i}" for i in range(X.shape[1])], dtype=object)
        return runner.run_fold(1, train, test, X, y, names, self.CONFIG)

    def test_selectors_only_see_inner_training_rows(self):
        X, y = synthetic_problem()
        train = np.arange(0, 30, 1)[np.arange(30) % 3 != 0]
        X_train, y_train = X[train], y[train]
        splits = cs.make_inner_splits(y_train, 5, seed=2)
        seen = []

        def spy(features, labels, selector, seed):
            seen.append(len(labels))
            return cs.score_features(features, labels, selector, seed)

        for space in ("unscaled", "scaled"):
            cs.inner_ranks(X_train, y_train, "ANOVA", space, splits, 42, score_func=spy)
        self.assertEqual(seen, [len(t) for t, _ in splits] * 2)

        # The inner manifest written by the runner never contains a test row.
        test = np.setdiff1d(np.arange(30), train)
        out = self._fold(X, y, train, test)
        for row in out["inner_splits"]:
            inner = set(map(int, row["inner_train_indices"].split(";")))
            validation = set(map(int, row["inner_validation_indices"].split(";")))
            self.assertFalse((inner | validation) & set(test))
            self.assertEqual(inner | validation, set(train))

    def test_outer_test_data_cannot_change_selection(self):
        X, y = synthetic_problem()
        test = np.arange(0, 30, 3)
        train = np.setdiff1d(np.arange(30), test)
        original = self._fold(X, y, train, test)

        y_changed = y.copy()
        y_changed[test] = 1 - y_changed[test]
        X_changed = X.copy()
        X_changed[test] = np.random.default_rng(9).normal(size=(len(test), X.shape[1])) * 50
        changed_labels = self._fold(X, y_changed, train, test)
        changed_both = self._fold(X_changed, y_changed, train, test)

        for other in (changed_labels, changed_both):
            for key in ("sets", "inner_sets", "inner_splits"):
                self.assertEqual(original[key], other[key])
        # Predictions depend on test features, never on test labels.
        self.assertEqual(
            [r["predicted_label"] for r in original["predictions"]],
            [r["predicted_label"] for r in changed_labels["predictions"]],
        )

    def test_runner_refuses_core_output_directory(self):
        with self.assertRaises(ValueError):
            runner.run_experiment(output_dir=runner.CORE_DIR, max_folds=1)
        with self.assertRaises(ValueError):
            runner.run_experiment(output_dir=runner.CORE_DIR / "sub", max_folds=1)


class ConsensusInferenceTests(unittest.TestCase):
    def test_corrected_interval_is_wider_than_naive(self):
        diff = np.array([0.02, -0.01, 0.0, 0.03, 0.01, -0.02, 0.0, 0.04,
                         0.01, 0.0, -0.01, 0.02, 0.0, 0.01, 0.0])
        low, high = corrected_interval(diff, 0.05)
        self.assertAlmostEqual((low + high) / 2, diff.mean())
        naive = 2.145 * diff.std(ddof=1) / np.sqrt(len(diff))
        self.assertGreater(high - low, 2 * naive)

    def test_config_is_prespecified_and_consistent(self):
        config = runner.load_consensus_config()
        self.assertEqual(config["primary"], {"k": 50, "tau": 0.6})
        self.assertEqual(config["k_grid"], [10, 25, 50, 100])
        self.assertEqual(config["tau_grid"], [0.4, 0.6, 0.8, 1.0])


@unittest.skipUnless(DATA_AVAILABLE, "processed leukemia dataset not available")
class ConsensusRealDataTests(unittest.TestCase):
    def test_standard_top50_anova_matches_core_selection(self):
        import pandas as pd

        X, y, names, _, _ = load_processed_dataset()
        splits = load_outer_split_manifest(runner.MANIFEST_FILE, y)
        core = pd.read_csv(ROOT / "results" / "core" / "core_id3_selected_features.csv")
        core = core[(core["selector"] == "ANOVA") & (core["selection_mode"] == "safe")]
        for number in (1, 8, 15):
            train, _ = splits[number - 1]
            transform = cs.fit_preprocessing(X[train], "unscaled")
            ranks = cs.rank_scores(cs.score_features(
                transform(X[train]), y[train], "ANOVA", 42))
            expected = core[core["global_fold"] == number]["selected_genes"].iloc[0]
            self.assertEqual(";".join(names[cs.top_k(ranks, 50)]), expected)

    def test_saved_run_reproduces_baseline_and_left_core_unchanged(self):
        manifest_path = ROOT / "results" / "consensus" / "run_manifest.json"
        if not manifest_path.exists():
            self.skipTest("consensus experiment has not been run")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(manifest["baseline_reproduction"]["reproduces_core_baseline"])
        self.assertTrue(manifest["core_outputs_unchanged"])
        self.assertEqual(manifest["outer_folds_run"], 15)


if __name__ == "__main__":
    unittest.main()
