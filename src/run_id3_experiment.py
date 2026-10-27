"""Run the shared ID3 leakage comparison (command-line entry point).

The tree is implemented in ``leakage_study.models.id3`` and the experiment in
``leakage_study.experiments.id3_leakage``; this module keeps the historical
constants and function names importable as ``run_id3_experiment``.
"""

import argparse
from pathlib import Path

from leakage_study.config import DEFAULT_CONFIG
from leakage_study.experiments.id3_leakage import (
    SELECTORS, create_selector, fit_predict, run_folds, select_features, write_outputs)
from leakage_study.experiments.id3_report import check_implementation, print_summary
from leakage_study.experiments.id3_run import DEFAULT_STEM, run_experiment
from leakage_study.models.id3 import (
    build_id3_tree, calculate_entropy, calculate_information_gain, majority_class,
    make_discretizer, predict_batch, predict_one)
from leakage_study.paths import MANIFEST_FILE, PROCESSED_FILE, PROJECT_ROOT, TABLES_DIR

__all__ = [
    "CONFUSION_FILE", "DATA_FILE", "FEATURE_SELECTION_FILE", "MANIFEST_FILE", "MAX_DEPTH",
    "MIN_SAMPLES_SPLIT", "N_BINS", "N_FEATURES", "N_REPEATS", "N_SPLITS", "OUTPUT_DIR",
    "PREDICTIONS_FILE", "PROJECT_ROOT", "RESULTS_FILE", "SEED", "SELECTORS",
    "SUMMARY_FILE", "build_id3_tree", "calculate_entropy", "calculate_information_gain",
    "check_implementation", "create_selector", "fit_predict", "main", "majority_class",
    "make_discretizer", "predict_batch", "predict_one", "print_summary", "run_experiment",
    "run_folds", "select_features", "write_outputs",
]

DATA_FILE = PROCESSED_FILE
OUTPUT_DIR = TABLES_DIR
RESULTS_FILE = OUTPUT_DIR / "shared_3x5_id3_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "shared_3x5_id3_summary.csv"
FEATURE_SELECTION_FILE = OUTPUT_DIR / "shared_3x5_id3_selected_features.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "shared_3x5_id3_predictions.csv"
CONFUSION_FILE = OUTPUT_DIR / "shared_3x5_id3_confusion_matrices.csv"
SEED = DEFAULT_CONFIG.seed
N_SPLITS = DEFAULT_CONFIG.outer_splits
N_REPEATS = DEFAULT_CONFIG.outer_repeats
N_FEATURES = DEFAULT_CONFIG.selected_features
N_BINS = DEFAULT_CONFIG.discretization_bins
MAX_DEPTH = DEFAULT_CONFIG.id3_max_depth
MIN_SAMPLES_SPLIT = DEFAULT_CONFIG.id3_min_samples_split


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the shared ID3 leakage comparison.")
    parser.add_argument("--max-folds", type=int, default=None,
                        help="Run only the first N manifest folds for a smoke test.")
    parser.add_argument("--output-stem", default=DEFAULT_STEM,
                        help="Stem for generated result files.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Directory for generated result files.")
    args = parser.parse_args(argv)
    run_experiment(max_folds=args.max_folds, output_stem=args.output_stem,
                   output_dir=args.output_dir, data_file=DATA_FILE)


if __name__ == "__main__":
    main()
