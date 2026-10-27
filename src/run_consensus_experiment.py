"""Run the consensus feature-selection experiment (command-line entry point).

Implemented in ``leakage_study.experiments.consensus_*``; this module keeps
the historical names importable as ``run_consensus_experiment``.
"""

import argparse
import sys
from pathlib import Path

from leakage_study.experiments import consensus_run
from leakage_study.experiments.consensus_baseline import check_baseline_reproduction
from leakage_study.experiments.consensus_folds import condition_id, predict, run_fold
from leakage_study.experiments.consensus_manifest import SOURCE_FILES
from leakage_study.experiments.consensus_run import (
    OUTPUT_FILES, load_consensus_config, run_experiment)
from leakage_study.paths import (
    CONSENSUS_CONFIG_FILE, CONSENSUS_DIR, CORE_DIR, MANIFEST_FILE, PROJECT_ROOT, SRC_DIR)
from leakage_study.provenance import normalized_hash

__all__ = [
    "CONFIG_FILE", "CORE_DIR", "MANIFEST_FILE", "OUTPUT_DIR", "OUTPUT_FILES",
    "PROJECT_ROOT", "SOURCE_FILES", "SRC_DIR", "check_baseline_reproduction",
    "condition_id", "load_consensus_config", "main", "normalized_hash", "predict",
    "run_experiment", "run_fold",
]

CONFIG_FILE = CONSENSUS_CONFIG_FILE
OUTPUT_DIR = CONSENSUS_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description=consensus_run.__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-folds", type=int, default=None,
                        help="Run only the first N outer folds (smoke test).")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--core-dir", type=Path, default=CORE_DIR,
                        help="Core run used as the baseline (default: results/core).")
    args = parser.parse_args(argv)
    run_experiment(args.output_dir, max_folds=args.max_folds, n_jobs=args.n_jobs,
                   core_dir=args.core_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
