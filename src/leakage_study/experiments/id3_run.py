"""Run the ID3 leakage experiment end to end: data, self-check, folds, outputs."""

import numpy as np

from leakage_study.config import DEFAULT_CONFIG
from leakage_study.data.loading import load_processed_dataset
from leakage_study.experiments.id3_leakage import N_FEATURES, run_folds, write_outputs
from leakage_study.experiments.id3_report import banner, check_implementation, print_summary
from leakage_study.folds import load_outer_split_manifest
from leakage_study.paths import MANIFEST_FILE, PROCESSED_FILE, TABLES_DIR

DEFAULT_STEM = "shared_3x5_id3"


def run_experiment(max_folds=None, output_stem=DEFAULT_STEM, output_dir=TABLES_DIR,
                   data_file=PROCESSED_FILE):
    """Validate the data, check the tree, evaluate all folds and write the tables.

    Returns the output paths keyed ``results``, ``summary``,
    ``selected_features``, ``predictions`` and ``confusion_matrices``.
    """

    if max_folds is not None and max_folds < 1:
        raise ValueError("--max-folds must be positive.")
    X, y, gene_names, _, _ = load_processed_dataset(data_file, expect_published_shape=False)
    n_splits = DEFAULT_CONFIG.outer_splits
    if not 1 <= N_FEATURES <= X.shape[1]:
        raise ValueError("N_FEATURES must be between 1 and the total number of genes.")
    if n_splits < 2:
        raise ValueError("N_SPLITS must be at least 2.")
    if np.bincount(y).min() < n_splits:
        raise ValueError("Each class must have at least N_SPLITS patients.")

    banner("ID3-STYLE TREE: FEATURE-SELECTION LEAKAGE EXPERIMENT", leading_newline=False)
    print(f"Dataset: {data_file.name}")
    print(f"Patients: {X.shape[0]}")
    print(f"Genes: {X.shape[1]}")
    print(f"Classes: {len(np.unique(y))}")
    print(f"Selected features: {N_FEATURES}")
    print(f"Discretization bins: {DEFAULT_CONFIG.discretization_bins}")
    print(f"Maximum tree depth: {DEFAULT_CONFIG.id3_max_depth}")
    print(f"Cross-validation: {n_splits} folds x {DEFAULT_CONFIG.outer_repeats} repeats")
    check_implementation()

    splits = load_outer_split_manifest(MANIFEST_FILE, y)
    if max_folds is not None:
        splits = splits[:max_folds]
    banner("RUNNING THE EXPERIMENT")
    tables = run_folds(X, y, gene_names, splits)
    paths, summary = write_outputs(tables, output_dir, output_stem)
    print_summary(summary, paths)
    return paths
