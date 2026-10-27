"""Compatibility of the command-line entry points with the ``leakage_study`` package.

The scripts in ``src/`` are thin entry points over the package. These tests
check that their historical names still resolve to the package objects, that
every command-line script answers ``--help``, and that dependencies point
from the scripts to the package, never the reverse.
"""

import ast
import importlib
import os
import subprocess
import sys
import unittest

from helpers import ROOT

SRC = ROOT / "src"
SCRIPTS = sorted(path.stem for path in SRC.glob("*.py"))
# Scripts with a command-line interface (``prepare_leukemia`` takes no
# arguments and would write the processed file, so it is not invoked here).
CLI_SCRIPTS = [
    "analyze_consensus_results", "analyze_core_results", "analyze_phase7_results",
    "compare_leakage", "download_leukemia", "plot_research_results",
    "run_all_experiments", "run_baseline_experiment", "run_consensus_experiment",
    "run_core_experiments", "run_id3_experiment", "run_stability_experiment",
    "summarize_all_experiments",
]
# (script, name, package module): the script's name must be the package object.
SAME_OBJECTS = [
    ("run_id3_experiment", "build_id3_tree", "leakage_study.models.id3"),
    ("run_id3_experiment", "make_discretizer", "leakage_study.models.id3"),
    ("compare_leakage", "preprocess_fold", "leakage_study.models.knn"),
    ("compare_leakage", "run_experiment", "leakage_study.experiments.knn_leakage"),
    ("run_baseline_experiment", "run_baseline", "leakage_study.experiments.baseline"),
    ("run_stability_experiment", "run_stability", "leakage_study.experiments.stability"),
    ("run_consensus_experiment", "run_fold", "leakage_study.experiments.consensus_folds"),
    ("run_consensus_experiment", "run_experiment", "leakage_study.experiments.consensus_run"),
    ("consensus_selection", "build_consensus", "leakage_study.selection.consensus"),
    ("nogueira_stability", "nogueira_stability", "leakage_study.stability.nogueira"),
    ("stability_metrics", "kuncheva_index", "leakage_study.stability.pairwise"),
    ("experiment_config", "load_outer_split_manifest", "leakage_study.folds"),
    ("leukemia_data", "load_processed_dataset", "leakage_study.data.loading"),
    ("analyze_core_results", "corrected_resampled_t", "leakage_study.statistics"),
    ("analyze_consensus_results", "latex_fragments", "leakage_study.analysis.consensus_latex"),
    ("summarize_all_experiments", "build_summary", "leakage_study.analysis.combined_pipeline"),
    ("analyze_phase7_results", "run_analysis", "leakage_study.analysis.phase7_pipeline"),
    ("plot_research_results", "plot_all", "leakage_study.analysis.phase7_plots"),
]


class EntryPointTests(unittest.TestCase):
    def test_every_exported_name_resolves(self):
        for script in SCRIPTS:
            module = importlib.import_module(script)
            for name in getattr(module, "__all__", []):
                self.assertTrue(hasattr(module, name), f"{script}.{name}")

    def test_historical_names_are_the_package_objects(self):
        for script, name, package_module in SAME_OBJECTS:
            self.assertIs(getattr(importlib.import_module(script), name),
                          getattr(importlib.import_module(package_module), name),
                          f"{script}.{name}")

    def test_every_command_line_script_answers_help(self):
        env = {**os.environ, "PYTHONPATH": str(SRC)}
        processes = {
            script: subprocess.Popen([sys.executable, str(SRC / f"{script}.py"), "--help"],
                                     cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
            for script in CLI_SCRIPTS
        }
        for script, process in processes.items():
            stdout, stderr = process.communicate(timeout=300)
            self.assertEqual(process.returncode, 0, f"{script}: {stderr}")
            self.assertIn("usage:", stdout, script)

    def test_package_never_imports_an_entry_point(self):
        for path in (SRC / "leakage_study").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.split(".")[0]]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name, SCRIPTS, f"{path.name} imports {name}")


if __name__ == "__main__":
    unittest.main()
