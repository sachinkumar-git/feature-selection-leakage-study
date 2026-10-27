"""Run the shared fixed-configuration k-NN leakage comparison (command-line entry point).

The pipeline is implemented in ``leakage_study.models.knn`` and the
experiment in ``leakage_study.experiments.knn_leakage``. This module keeps
the historical names importable as ``compare_leakage``.
"""

import argparse
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier

from leakage_study.config import DEFAULT_CONFIG
from leakage_study.experiments.knn_leakage import DEFAULT_STEM, SELECTORS, run_experiment
from leakage_study.models import knn as _knn
from leakage_study.models.knn import make_knn_classifier, preprocess_fold
from leakage_study.paths import MANIFEST_FILE, PROCESSED_FILE, PROJECT_ROOT, TABLES_DIR
from leakage_study.selection.univariate import make_selector as _make_selector

__all__ = [
    "KNeighborsClassifier", "K_FEATURES", "SEED", "SELECTORS", "fit_knn_condition",
    "main", "make_knn_classifier", "make_selector", "preprocess_fold", "run_experiment",
    "DATA_FILE", "MANIFEST_FILE", "OUTPUT_DIR", "PROJECT_ROOT",
]

DATA_FILE = PROCESSED_FILE
OUTPUT_DIR = TABLES_DIR
SEED = DEFAULT_CONFIG.seed
K_FEATURES = DEFAULT_CONFIG.selected_features


def make_selector(method):
    """ANOVA ("anova") or MI ("mutual_information") selector of ``K_FEATURES``."""

    return _make_selector(method, K_FEATURES, SEED)


def fit_knn_condition(X_train_scaled, X_test_scaled, y_train, selection_features,
                      selection_labels, method):
    """Select features, then fit k-NN using training observations only.

    Uses this module's ``make_selector`` and ``make_knn_classifier``, looked up
    at call time, so either can be replaced to observe the pipeline.
    """

    return _knn.fit_knn_condition(
        X_train_scaled, X_test_scaled, y_train, selection_features, selection_labels,
        method, selector_factory=make_selector, classifier_factory=make_knn_classifier)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the shared k-NN leakage comparison.")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--output-stem", default=DEFAULT_STEM)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    run_experiment(max_folds=args.max_folds, output_stem=args.output_stem,
                   output_dir=args.output_dir)


if __name__ == "__main__":
    main()
