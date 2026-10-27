"""Run the consensus feature-selection experiment on the shared outer folds.

For each of the 15 outer folds of ``configs/outer_fold_manifest.csv``:

1. the outer training partition is split into 5 stratified inner folds;
2. for each pipeline (ID3: imputed, unscaled; k-NN: imputed, standardized)
   and selector (ANOVA, MI), preprocessing and the selector are fitted on
   every inner-training subset and the top-k ranks are recorded;
3. consensus subsets are built for every (k, tau) in the pre-specified grid;
   standard top-k subsets are fitted on the full outer training partition
   (k = 50 reproduces the core leakage-safe baseline);
4. preprocessing and the classifier are refitted on the outer training
   partition with each subset and evaluated once on the outer test fold.

The outer test partition is passed only to the final transform and predict
calls. The configuration in ``configs/consensus_experiment_config.json`` was
fixed before the first run; no (k, tau) is chosen from outer-test results.

Outputs go to ``results/consensus/``; ``results/core/`` is read only.
"""

import json
import os
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from leakage_study.analysis.consensus_pipeline import run_analysis
from leakage_study.config import DEFAULT_CONFIG
from leakage_study.data.download import verify_raw_file
from leakage_study.data.loading import load_processed_dataset
from leakage_study.experiments.consensus_baseline import check_baseline_reproduction
from leakage_study.experiments.consensus_folds import run_fold
from leakage_study.experiments.consensus_manifest import dataset_record, source_revision
from leakage_study.folds import load_outer_split_manifest
from leakage_study.paths import (
    CONSENSUS_CONFIG_FILE, CONSENSUS_DIR, CORE_DIR, MANIFEST_FILE, PROJECT_ROOT, SRC_DIR)
from leakage_study.provenance import hash_directory, normalized_hash, package_versions

OUTPUT_FILES = {
    "results": "consensus_fold_results.csv",
    "sets": "consensus_selected_sets.csv",
    "inner_sets": "consensus_inner_selected_sets.csv",
    "predictions": "consensus_predictions.csv",
    "inner_splits": "consensus_inner_split_manifest.csv",
}


def load_consensus_config(path: Path = CONSENSUS_CONFIG_FILE) -> dict:
    """Read the pre-specified configuration and check its internal consistency."""

    config = json.loads(Path(path).read_text(encoding="utf-8"))
    primary = config["primary"]
    if primary["k"] not in config["k_grid"] or primary["tau"] not in config["tau_grid"]:
        raise ValueError("The primary configuration must lie in the grid.")
    if DEFAULT_CONFIG.selected_features not in config["k_grid"]:
        raise ValueError("The grid must contain the baseline k.")
    return config


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix() if PROJECT_ROOT in path.parents else str(path)


def run_experiment(output_dir=CONSENSUS_DIR, config_file=CONSENSUS_CONFIG_FILE,
                   max_folds=None, n_jobs=None, core_dir=CORE_DIR):
    """Run the experiment; ``core_dir`` holds the core run used as baseline.

    The default is the registered ``results/core`` run. A fresh run under
    another output root passes its own core directory, so the baseline check
    and the paired differences use outputs of the same run.
    """

    output_dir = Path(output_dir).resolve()
    core_dir = Path(core_dir).resolve()
    protected = {CORE_DIR.resolve(), core_dir}
    if any(output_dir == d or d in output_dir.parents for d in protected):
        raise ValueError("The consensus experiment must not write into a core "
                         "output directory.")
    config = load_consensus_config(config_file)
    n_jobs = config["n_jobs"] if n_jobs is None else n_jobs
    start = time.perf_counter()
    core_before = {d: hash_directory(d) for d in protected}

    raw_hash = verify_raw_file()
    X, y, gene_names, class_names, data_summary = load_processed_dataset()
    splits = load_outer_split_manifest(MANIFEST_FILE, y)
    if max_folds is not None:
        splits = splits[:max_folds]

    # Worker processes import the project modules from src/.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(SRC_DIR), os.environ.get("PYTHONPATH")]))
    folds = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_fold)(number, train, test, X, y, gene_names, config)
        for number, (train, test) in enumerate(splits, start=1))
    frames = {name: pd.DataFrame([row for fold in folds for row in fold[name]])
              for name in folds[0]}

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, filename in OUTPUT_FILES.items():
        frames[name].to_csv(output_dir / filename, index=False, lineterminator="\n")

    full_run = max_folds is None
    reproduction = (check_baseline_reproduction(frames["results"], frames["sets"],
                                                frames["predictions"], core_dir=core_dir)
                    if full_run else {"skipped": "partial run"})
    analysis_paths = run_analysis(output_dir, config, core_dir=core_dir) if full_run else {}
    core_after = {d: hash_directory(d) for d in protected}

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "runtime_seconds": round(time.perf_counter() - start, 1),
        "source_revision": source_revision(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(
            ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib")),
        "n_jobs": n_jobs,
        "shared_config": asdict(DEFAULT_CONFIG),
        "consensus_config": config,
        "consensus_config_sha256_lf": normalized_hash(config_file),
        "dataset": dataset_record(raw_hash, class_names, data_summary),
        "outer_fold_manifest_sha256_lf": normalized_hash(MANIFEST_FILE),
        "outer_folds_run": len(splits),
        "baseline_core_dir": _relative(core_dir),
        "baseline_reproduction": reproduction,
        "core_outputs_unchanged": core_before == core_after,
        "outputs": {
            Path(path).relative_to(output_dir).as_posix(): normalized_hash(path)
            for path in [output_dir / f for f in OUTPUT_FILES.values()]
            + [Path(p) for p in analysis_paths.values()]
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"baseline_reproduction": reproduction,
                      "core_outputs_unchanged": manifest["core_outputs_unchanged"]},
                     indent=2))
    return frames, manifest
