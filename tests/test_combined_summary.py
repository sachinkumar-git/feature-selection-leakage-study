"""Combined summary built from the saved core and consensus runs.

Skipped when the saved runs' summary inputs are absent.
"""

from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from helpers import ROOT
import summarize_all_experiments as summary


RESULTS_AVAILABLE = all(
    (ROOT / "results" / name / f).exists()
    for name, files in (("core", summary.CORE_INPUTS),
                        ("consensus", summary.CONSENSUS_INPUTS))
    for f in files
)


@unittest.skipUnless(RESULTS_AVAILABLE, "saved core and consensus runs not available")
class CombinedSummaryIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.result = summary.build_summary(output_dir=cls.tmp / "combined")
        cls.inputs = summary.load_inputs()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_saved_runs_are_intact_and_consistent(self):
        for name in ("core", "consensus"):
            self.assertEqual(self.result["integrity"][name]["mismatches"], [])
        self.assertTrue(all(self.result["consistency_checks"].values()))

    def test_performance_rows_copy_the_saved_values(self):
        performance = pd.read_csv(self.tmp / "combined" / "combined_performance.csv")
        self.assertEqual(len(performance), 16)
        core = self.inputs["core"]["core_performance_summary"].set_index(
            ["classifier", "selector", "condition"])
        consensus = self.inputs["consensus"]["consensus_performance_summary"]
        consensus = consensus[consensus["is_primary"]].set_index(["classifier", "selector"])
        for _, row in performance.iterrows():
            if row["condition"] == "consensus":
                source = consensus.loc[(row["classifier"], row["selector"])]
            elif row["condition"] == "baseline":
                source = core.loc[(row["classifier"], "none", "baseline")]
            else:
                source = core.loc[(row["classifier"], row["selector"], row["condition"])]
            for metric in ("macro_f1_mean", "balanced_accuracy_mean"):
                self.assertAlmostEqual(row[metric], source[metric], places=12)
        leaky = performance[performance["condition"] == "leaky"]
        self.assertTrue(leaky["stability_nogueira"].isna().all())
        self.assertTrue((leaky["distinct_sets_15_folds"] == 1).all())

    def test_contrasts_keep_each_experiments_statistics(self):
        contrasts = pd.read_csv(self.tmp / "combined" / "combined_contrasts.csv")
        self.assertEqual(contrasts.groupby(["experiment", "family"]).size().to_dict(),
                         {("consensus", "primary"): 8, ("core", "leakage"): 8,
                          ("core", "selection_vs_baseline"): 8})
        core = self.inputs["core"]["core_paired_contrasts"]
        merged = contrasts[contrasts["experiment"] == "core"].merge(
            core, on=["family", "classifier", "selector", "metric"], suffixes=("", "_src"))
        self.assertEqual(len(merged), 16)
        self.assertTrue(np.allclose(merged["mean_difference"], merged["mean_difference_src"]))
        self.assertTrue(np.allclose(merged["holm_p"], merged["holm_p_src"], equal_nan=True))
        self.assertTrue((contrasts["holm_significant_at_0.05"]
                         == (contrasts["holm_p"] < 0.05)).all())

    def test_report_states_separate_families_and_no_significance(self):
        text = (self.tmp / "combined" / "combined_summary.md").read_text(encoding="utf-8")
        self.assertIn("Holm-adjusted separately", text)
        n_significant = int(pd.read_csv(self.tmp / "combined" / "combined_contrasts.csv")
                            ["holm_significant_at_0.05"].sum())
        self.assertIn(f"Holm-adjusted p < 0.05: {n_significant} of 24", text)
        self.assertIn("not shown to be generally better", text)

    def test_rebuild_is_idempotent(self):
        again = summary.build_summary(output_dir=self.tmp / "combined")
        self.assertEqual(set(again["files"].values()), {"unchanged"})

    def test_altered_baseline_fails_consistency(self):
        inputs = summary.load_inputs()
        folds = inputs["consensus"]["consensus_fold_results"]
        index = folds.index[(folds["method"] == "standard") & (folds["k"] == 50)][0]
        folds.loc[index, "macro_f1"] -= 0.01
        self.assertFalse(summary.consistency_checks(inputs)
                         ["identical_safe_top50_fold_metrics"])

    def test_summary_builds_without_patient_level_files(self):
        copy = self.tmp / "consensus_public"
        shutil.copytree(ROOT / "results" / "consensus", copy)
        (copy / "consensus_predictions.csv").unlink(missing_ok=True)
        result = summary.build_summary(consensus_dir=copy,
                                       output_dir=self.tmp / "combined_public")
        self.assertIn("consensus_predictions.csv",
                      result["integrity"]["consensus"]["missing"])
        self.assertEqual(result["integrity"]["consensus"]["mismatches"], [])
        original = pd.read_csv(self.tmp / "combined" / "combined_performance.csv")
        public = pd.read_csv(self.tmp / "combined_public" / "combined_performance.csv")
        pd.testing.assert_frame_equal(original.drop(columns="source"),
                                      public.drop(columns="source"))

    def test_tampered_consensus_copy_is_detected(self):
        copy = self.tmp / "consensus_copy"
        shutil.copytree(ROOT / "results" / "consensus", copy)
        self.assertEqual(summary.verify_consensus_outputs(copy)["mismatches"], [])
        with (copy / "consensus_fold_results.csv").open("a", encoding="utf-8") as handle:
            handle.write("\n")
        self.assertEqual(summary.verify_consensus_outputs(copy)["mismatches"],
                         ["consensus_fold_results.csv"])


if __name__ == "__main__":
    unittest.main()
