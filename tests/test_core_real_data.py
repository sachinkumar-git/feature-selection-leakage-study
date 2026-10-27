"""Core pipeline checks on the local processed dataset (skipped without it).
"""

import tempfile
import unittest

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
import pandas as pd

from helpers import DATA_AVAILABLE, ROOT
from leukemia_data import load_processed_dataset
import run_baseline_experiment as baseline


@unittest.skipUnless(DATA_AVAILABLE, "authorized local dataset not present")
class RealDataIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.names, cls.classes, cls.summary = load_processed_dataset()
        from experiment_config import load_outer_split_manifest
        cls.splits = load_outer_split_manifest(
            ROOT / "configs" / "outer_fold_manifest.csv", cls.y)

    def test_published_dimensions_and_labels(self):
        self.assertEqual(self.X.shape, (72, 7128))
        self.assertEqual(self.summary["class_counts"], {"ALL": 47, "AML": 25})
        self.assertEqual(self.summary["missing_values"], 0)
        self.assertEqual(self.summary["duplicate_samples"], 0)
        self.assertNotIn("target", set(self.names))

    def test_saved_id3_safe_and_leaky_sets_match_their_label_sources(self):
        saved = pd.read_csv(
            ROOT / "results" / "tables" / "shared_3x5_id3_selected_features.csv")
        saved = saved[saved["selector"] == "ANOVA"]
        for fold in (1, 7):
            train_idx, _ = self.splits[fold - 1]
            imputer = SimpleImputer(strategy="median").fit(self.X[train_idx])
            safe = SelectKBest(f_classif, k=50).fit(
                imputer.transform(self.X[train_idx]), self.y[train_idx])
            leaky = SelectKBest(f_classif, k=50).fit(
                imputer.transform(self.X), self.y)
            rows = saved[saved["global_fold"] == fold].set_index("selection_mode")
            self.assertEqual(
                rows.loc["safe", "selected_genes"].split(";"),
                list(self.names[safe.get_support(indices=True)]))
            self.assertEqual(
                rows.loc["leaky", "selected_genes"].split(";"),
                list(self.names[leaky.get_support(indices=True)]))
            self.assertNotEqual(
                rows.loc["safe", "selected_genes"],
                rows.loc["leaky", "selected_genes"])

    def test_baseline_fold_is_reproducible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            first = baseline.run_baseline(
                output_dir=temp_dir, output_stem="a", max_folds=1)
            second = baseline.run_baseline(
                output_dir=temp_dir, output_stem="b", max_folds=1)
            for key in ("predictions", "confusion"):
                self.assertEqual(first[key].read_bytes(), second[key].read_bytes())


if __name__ == "__main__":
    unittest.main()
