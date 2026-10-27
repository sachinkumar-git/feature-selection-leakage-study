"""k-NN leakage experiment: leakage-safe vs. deliberately leaky top-k selection.

In every shared outer fold, imputation and standardization are fitted on the
training rows. The selector is fitted on the training rows (safe) or on all
samples including the held-out labels (leaky); the classifier always uses the
training rows only.
"""

import time
from pathlib import Path

from leakage_study.config import fold_position
from leakage_study.data.loading import load_processed_dataset
from leakage_study.experiments.records import (
    confusion_counts, prediction_rows, score, stem_paths, summarize_by_selection, write_csv)
from leakage_study.folds import load_outer_split_manifest
from leakage_study.models.knn import fit_knn_condition, preprocess_fold
from leakage_study.paths import MANIFEST_FILE, PROCESSED_FILE, TABLES_DIR

SELECTORS = ["anova", "mutual_information"]
DEFAULT_STEM = "shared_3x5_knn_phase6_corrected"


def run_experiment(max_folds=None, output_stem=DEFAULT_STEM,
                   output_dir=TABLES_DIR) -> dict[str, Path]:
    """Run both conditions for both selectors and write the five result tables.

    Returns the paths keyed ``results``, ``summary``, ``selected``,
    ``predictions`` and ``confusion``.
    """

    if max_folds is not None and max_folds < 1:
        raise ValueError("max_folds must be positive.")
    X, y, gene_names, _, _ = load_processed_dataset(
        PROCESSED_FILE, expect_published_shape=False)
    splits = load_outer_split_manifest(MANIFEST_FILE, y)
    if max_folds is not None:
        splits = splits[:max_folds]

    results, selected, predictions_out, confusion = [], [], [], []
    for method in SELECTORS:
        for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
            repeat, fold = fold_position(fold_number)
            y_train, y_test = y[train_idx], y[test_idx]
            X_train_scaled, X_test_scaled, X_all_scaled, _, _ = preprocess_fold(
                X[train_idx], X[test_idx], X)

            conditions = []
            for mode, selection_features, selection_labels in (
                    ("safe", X_train_scaled, y_train), ("leaky", X_all_scaled, y)):
                start = time.perf_counter()
                predictions, indices = fit_knn_condition(
                    X_train_scaled, X_test_scaled, y_train,
                    selection_features, selection_labels, method)
                conditions.append((mode, predictions, indices,
                                   time.perf_counter() - start))

            for mode, predictions, indices, elapsed in conditions:
                key = {"dataset": "Leukemia", "model": "k-NN", "selector": method,
                       "selection_mode": mode, "repeat": repeat, "fold": fold,
                       "global_fold": fold_number}
                results.append({
                    **key, "n_train": len(train_idx), "n_test": len(test_idx),
                    "features_selected": len(indices), **score(y_test, predictions),
                    "fit_predict_seconds": elapsed,
                })
                selected.append({
                    **key, "selected_genes": ";".join(gene_names[indices].astype(str))})
                predictions_out.extend(prediction_rows(key, test_idx, y_test, predictions))
                confusion.append({**key, **confusion_counts(y_test, predictions)})
            print(f"{method} fold {fold_number}/{len(splits)} complete")

    paths = stem_paths(output_dir, output_stem, ["results", "summary", "selected_features",
                                                 "predictions", "confusion_matrices"])
    output_paths = {"results": paths["results"], "summary": paths["summary"],
                    "selected": paths["selected_features"],
                    "predictions": paths["predictions"],
                    "confusion": paths["confusion_matrices"]}
    results_frame = write_csv(results, output_paths["results"])
    write_csv(selected, output_paths["selected"])
    write_csv(predictions_out, output_paths["predictions"])
    write_csv(confusion, output_paths["confusion"])
    write_csv(summarize_by_selection(results_frame), output_paths["summary"])

    print("\nSaved shared k-NN files:")
    for path in output_paths.values():
        print(path)
    return output_paths
