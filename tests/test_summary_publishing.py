"""Consensus core-directory guard, registered-baseline check and summary publishing.
"""

from pathlib import Path
import shutil
import tempfile
import unittest

import pandas as pd

import helpers  # noqa: F401
import summarize_all_experiments as summary


class ConsensusCoreDirectoryTests(unittest.TestCase):
    def test_consensus_never_writes_into_its_core_directory(self):
        import run_consensus_experiment

        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp) / "core"
            for output in (core, core / "consensus"):
                with self.assertRaises(ValueError):
                    run_consensus_experiment.run_experiment(
                        output_dir=output, core_dir=core, max_folds=1)

    def test_registered_baseline_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            registered, fresh = Path(tmp) / "registered", Path(tmp) / "fresh"
            registered.mkdir()
            fresh.mkdir()
            frame = pd.DataFrame({
                "classifier": ["ID3", "ID3"], "selector": ["ANOVA", "ANOVA"],
                "condition": ["safe", "leaky"], "global_fold": [1, 1],
                "macro_f1": [0.9, 0.95], "balanced_accuracy": [0.9, 0.95]})
            frame.to_csv(registered / "core_fold_results.csv", index=False)
            self.assertEqual(summary.registered_baseline_check(registered, registered),
                             "not applicable (this is the registered run)")
            self.assertEqual(summary.registered_baseline_check(fresh, Path(tmp) / "none"),
                             "not available")
            frame.iloc[::-1].to_csv(fresh / "core_fold_results.csv", index=False)
            self.assertEqual(summary.registered_baseline_check(fresh, registered),
                             "identical")
            frame.assign(macro_f1=[0.9, 0.94]).to_csv(
                fresh / "core_fold_results.csv", index=False)
            self.assertEqual(summary.registered_baseline_check(fresh, registered),
                             "DIFFERS")


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.staging, self.destination = self.tmp / "stage", self.tmp / "dest"
        (self.staging / "figures").mkdir(parents=True)
        # Exact bytes: write_text would emit CRLF on Windows.
        (self.staging / "a.csv").write_bytes(b"x\n1\n")
        (self.staging / "figures" / "b.png").write_bytes(b"png")

    def test_crlf_checkout_of_identical_text_is_unchanged(self):
        summary._publish(self.staging, self.destination, overwrite=False)
        target = self.destination / "a.csv"
        target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
        status = summary._publish(self.staging, self.destination, overwrite=False)
        self.assertEqual(status["a.csv"], "unchanged")
        (self.destination / "figures" / "b.png").write_bytes(b"pn\r\ng")
        with self.assertRaises(FileExistsError):
            summary._publish(self.staging, self.destination, overwrite=False)

    def test_created_unchanged_and_refused(self):
        status = summary._publish(self.staging, self.destination, overwrite=False)
        self.assertEqual(set(status.values()), {"created"})
        status = summary._publish(self.staging, self.destination, overwrite=False)
        self.assertEqual(set(status.values()), {"unchanged"})
        (self.staging / "a.csv").write_text("x\n2\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            summary._publish(self.staging, self.destination, overwrite=False)
        self.assertEqual((self.destination / "a.csv").read_text(encoding="utf-8"), "x\n1\n")
        status = summary._publish(self.staging, self.destination, overwrite=True)
        self.assertEqual(status["a.csv"], "replaced")
        self.assertEqual((self.destination / "a.csv").read_text(encoding="utf-8"), "x\n2\n")


if __name__ == "__main__":
    unittest.main()
