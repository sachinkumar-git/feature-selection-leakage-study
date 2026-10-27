"""Unified runner: run states, no-overwrite rules and module sequencing.

The two experiment entry points are replaced with stubs, so no experiment
is executed.
"""

from pathlib import Path
from unittest import mock
import json
import shutil
import tempfile
import unittest

from helpers import fake_consensus_run, fake_core_run, file_hash
import run_all_experiments as run_all


class RunnerStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_run_state(self):
        self.assertEqual(run_all.run_state(self.tmp / "missing"), "absent")
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertEqual(run_all.run_state(empty), "absent")
        (empty / "partial.csv").write_text("x", encoding="utf-8")
        self.assertEqual(run_all.run_state(empty), "partial")
        (empty / "run_manifest.json").write_text("{}", encoding="utf-8")
        self.assertEqual(run_all.run_state(empty), "complete")

    def test_output_root_outside_repository_is_rejected(self):
        with self.assertRaises(ValueError):
            run_all.run_all(output_root=self.tmp, modules=("core",))

    def _patched_root(self):
        """Treat the temporary directory as the repository root."""

        return mock.patch.multiple(
            run_all, PROJECT_ROOT=self.tmp,
            REGISTERED_CORE=self.tmp / "registered" / "core")

    def test_partial_output_directory_is_never_written(self):
        partial = self.tmp / "out" / "core"
        partial.mkdir(parents=True)
        marker = partial / "core_id3_results.csv"
        marker.write_text("original", encoding="utf-8")
        with self._patched_root(), \
                mock.patch.object(run_all.run_core_experiments, "main") as core:
            with self.assertRaises(FileExistsError):
                run_all.run_all(self.tmp / "out", modules=("core",))
        core.assert_not_called()
        self.assertEqual(marker.read_text(encoding="utf-8"), "original")
        self.assertEqual(sorted(p.name for p in partial.iterdir()), [marker.name])

    def test_complete_runs_are_verified_and_preserved(self):
        root = self.tmp / "out"
        fake_core_run(root / "core", self.tmp)
        fake_consensus_run(root / "consensus")
        before = {p: file_hash(p) for p in root.rglob("*") if p.is_file()}
        with self._patched_root(), \
                mock.patch.object(run_all.run_core_experiments, "main") as core, \
                mock.patch.object(run_all.run_consensus_experiment,
                                  "run_experiment") as consensus:
            report = run_all.run_all(root, modules=("core", "consensus"))
        core.assert_not_called()
        consensus.assert_not_called()
        self.assertEqual(report["modules"]["core"]["action"], "preserved existing outputs")
        self.assertEqual(report["modules"]["consensus"]["verified"]["mismatches"], [])
        self.assertEqual(before, {p: file_hash(p) for p in root.rglob("*") if p.is_file()})

    def test_absent_recorded_files_are_reported_not_fatal(self):
        root = self.tmp / "out"
        fake_consensus_run(root / "consensus")
        extra = root / "consensus" / "consensus_predictions.csv"
        extra.write_text("p\n1\n", encoding="utf-8")
        manifest_path = root / "consensus" / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["outputs"][extra.name] = file_hash(extra)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        extra.unlink()
        with self._patched_root():
            report = run_all.run_all(root, modules=("consensus",))
        verified = report["modules"]["consensus"]["verified"]
        self.assertEqual(verified["missing"], [extra.name])
        self.assertEqual(verified["mismatches"], [])
        self.assertEqual(verified["checked"], 1)

    def test_tampered_complete_run_stops_the_runner(self):
        root = self.tmp / "out"
        fake_consensus_run(root / "consensus")
        (root / "consensus" / "consensus_fold_results.csv").write_text(
            "a\n2\n", encoding="utf-8")
        with self._patched_root():
            with self.assertRaises(RuntimeError):
                run_all.run_all(root, modules=("consensus",))

    def test_absent_modules_run_in_order_into_the_output_root(self):
        root = self.tmp / "out"
        calls = []

        def core_main(arguments):
            calls.append(("core", arguments))
            fake_core_run(Path(arguments[arguments.index("--output-dir") + 1]), self.tmp)
            return 0

        def consensus_run(output_dir, core_dir):
            calls.append(("consensus", output_dir, core_dir))
            fake_consensus_run(Path(output_dir))

        with self._patched_root(), \
                mock.patch.object(run_all.run_core_experiments, "main", core_main), \
                mock.patch.object(run_all.run_consensus_experiment,
                                  "run_experiment", consensus_run):
            report = run_all.run_all(root, modules=("core", "consensus"))
        self.assertEqual([call[0] for call in calls], ["core", "consensus"])
        arguments = calls[0][1]
        for flag, expected in (("--output-dir", root / "core"),
                               ("--figure-dir", root / "core" / "figures"),
                               ("--paper-dir", root / "core" / "paper_generated")):
            self.assertEqual(Path(arguments[arguments.index(flag) + 1]), expected)
        self.assertEqual(Path(calls[1][1]), root / "consensus")
        # The consensus baseline is the core run of the same output root.
        self.assertEqual(Path(calls[1][2]), root / "core")
        self.assertEqual(report["modules"]["core"]["action"], "ran")
        self.assertEqual(report["modules"]["consensus"]["action"], "ran")

    def test_consensus_requires_the_core_run_of_the_same_root(self):
        # A completed registered run does not substitute for the root's own.
        fake_core_run(self.tmp / "registered" / "core", self.tmp)
        with self._patched_root(), \
                mock.patch.object(run_all.run_consensus_experiment,
                                  "run_experiment") as consensus:
            with self.assertRaises(FileNotFoundError):
                run_all.run_all(self.tmp / "out", modules=("consensus",))
        consensus.assert_not_called()

    def test_core_runner_accepts_figure_and_paper_directories(self):
        import run_core_experiments

        class Parsed(Exception):
            pass

        # Argument parsing succeeds, then the run stops before any work.
        with mock.patch.object(run_core_experiments, "verify_raw_file",
                               side_effect=Parsed), \
                mock.patch.object(run_core_experiments.RAW_FILE.__class__, "exists",
                                  return_value=True):
            with self.assertRaises(Parsed):
                run_core_experiments.main([
                    "--output-dir", str(self.tmp / "core"),
                    "--figure-dir", str(self.tmp / "figures"),
                    "--paper-dir", str(self.tmp / "paper")])
        self.assertFalse((self.tmp / "core").exists())


if __name__ == "__main__":
    unittest.main()
