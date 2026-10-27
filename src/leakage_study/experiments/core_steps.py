"""Resumable steps of the core study and their comparison with canonical tables.

A step is skipped when its outputs exist and its fingerprint (shared
configuration, dataset hash and the hashes of the source files that
implement it) is unchanged. Partially written steps have no record and are
rerun.
"""

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from leakage_study.analysis.core_pipeline import run_analysis
from leakage_study.config import DEFAULT_CONFIG
from leakage_study.experiments import baseline, id3_run, knn_leakage, stability
from leakage_study.experiments.records import stem_paths
from leakage_study.paths import PROJECT_ROOT, SRC_DIR
from leakage_study.provenance import normalized_hash

STEP_FILE = "steps.json"
_SHARED = ["config", "folds", "data/loading", "experiments/records"]
# Source files (relative to src/leakage_study) whose hashes enter each fingerprint.
STEP_SOURCES = {
    "id3": _SHARED + ["models/id3", "selection/univariate", "experiments/id3_leakage",
                      "experiments/id3_report", "experiments/id3_run"],
    "knn": _SHARED + ["models/knn", "selection/univariate", "experiments/knn_leakage"],
    "baseline": _SHARED + ["models/id3", "models/knn", "experiments/baseline"],
    "stability": _SHARED + ["selection/univariate", "stability/pairwise",
                            "experiments/stability"],
    "analysis": ["statistics", "stability/pairwise", "analysis/core_inputs",
                 "analysis/core_tables", "analysis/core_figures", "analysis/core_latex",
                 "analysis/core_pipeline"],
}
MODEL_SUFFIXES = ["results", "summary", "selected_features", "predictions",
                  "confusion_matrices"]


def fingerprint(step: str, sources: list[str], dataset_hash: str) -> str:
    """Hash of the step name, shared configuration, dataset and source files."""

    digest = hashlib.sha256()
    digest.update(step.encode())
    digest.update(json.dumps(asdict(DEFAULT_CONFIG), sort_keys=True).encode())
    digest.update(dataset_hash.encode())
    for name in sorted(sources):
        digest.update(normalized_hash(SRC_DIR / "leakage_study" / f"{name}.py").encode())
    return digest.hexdigest()


class StepRunner:
    """Run named steps, recording fingerprints and output hashes in ``steps.json``."""

    def __init__(self, output_dir: Path, dataset_hash: str, force: bool):
        self.output_dir = output_dir
        self.dataset_hash = dataset_hash
        self.force = force
        self.record_path = output_dir / STEP_FILE
        self.records = (json.loads(self.record_path.read_text(encoding="utf-8"))
                        if self.record_path.exists() else {})

    def run(self, step, outputs, function):
        """Run ``function`` unless ``step`` is complete with an unchanged fingerprint."""

        step_fingerprint = fingerprint(step, STEP_SOURCES[step], self.dataset_hash)
        record = self.records.get(step)
        complete = (record is not None and record["fingerprint"] == step_fingerprint
                    and all(Path(path).exists() for path in outputs))
        if complete and not self.force:
            print(f"[skip] {step}: outputs complete and fingerprint unchanged")
            return record
        print(f"[run ] {step}")
        self.records.pop(step, None)
        self._save()
        start = time.perf_counter()
        function()
        missing = [str(path) for path in outputs if not Path(path).exists()]
        if missing:
            raise RuntimeError(f"Step {step} did not create: {missing}")
        self.records[step] = {
            "fingerprint": step_fingerprint,
            "seconds": round(time.perf_counter() - start, 2),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "outputs": {str(Path(path).relative_to(PROJECT_ROOT)): normalized_hash(Path(path))
                        for path in outputs},
        }
        self._save()
        return self.records[step]

    def _save(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.record_path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")


def _files(output_dir, stem, suffixes):
    return list(stem_paths(output_dir, stem, suffixes).values())


def run_core_steps(runner: StepRunner, output_dir: Path, figure_dir: Path, paper_dir) -> None:
    """ID3, k-NN, baseline and stability experiments, then the core analysis."""

    runner.run("id3", _files(output_dir, "core_id3", MODEL_SUFFIXES),
               lambda: id3_run.run_experiment(output_stem="core_id3", output_dir=output_dir))
    runner.run("knn", _files(output_dir, "core_knn", MODEL_SUFFIXES),
               lambda: knn_leakage.run_experiment(output_stem="core_knn", output_dir=output_dir))
    runner.run("baseline", _files(output_dir, "core_baseline",
                                  ["results", "predictions", "confusion_matrices"]),
               lambda: baseline.run_baseline(output_dir=output_dir, output_stem="core_baseline"))
    runner.run("stability", _files(output_dir, "core_stability", [
                   "selected_sets", "pairwise", "summary", "selection_frequency"]),
               lambda: stability.run_stability(output_dir=output_dir,
                                               output_stem="core_stability"))
    analysis_outputs = (
        _files(output_dir, "core", ["fold_results", "performance_summary",
                                    "paired_contrasts", "selection_consistency"])
        + [figure_dir / f"core_{name}.png"
           for name in ("performance", "leakage_differences", "stability")]
        + ([paper_dir / name for name in ("table_performance.tex", "table_leakage.tex",
                                          "table_stability.tex", "numbers.tex")]
           if paper_dir else []))
    # The analysis is cheap and depends on every upstream output, so it is
    # always regenerated.
    runner.records.pop("analysis", None)
    runner.run("analysis", analysis_outputs, lambda: run_analysis(
        inputs={key: output_dir / f"core_{key}"
                for key in ("id3", "knn", "baseline", "stability")},
        output_dir=output_dir, figure_dir=figure_dir, paper_dir=paper_dir))
