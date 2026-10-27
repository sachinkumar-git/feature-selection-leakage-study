"""Run the no-feature-selection baseline on the shared outer folds.

Both classifiers receive all 7,128 features. Every data-dependent step
(median imputation, k-NN standardization, ID3 quantile discretization) is
fitted on the training fold only. There is no selection step, so there is no
leaky counterpart to this condition.
"""

import time
import warnings
from pathlib import Path

from sklearn.impute import SimpleImputer

from leakage_study.config import DEFAULT_CONFIG, fold_position
from leakage_study.data.loading import load_processed_dataset
from leakage_study.experiments.records import (
    confusion_counts, prediction_rows, score, stem_paths, write_csv)
from leakage_study.folds import load_outer_split_manifest
from leakage_study.models.id3 import build_id3_tree, make_discretizer, predict_batch
from leakage_study.models.knn import make_knn_classifier, preprocess_fold
from leakage_study.paths import MANIFEST_FILE, PROCESSED_FILE, TABLES_DIR

DEFAULT_STEM = "shared_3x5_baseline"


def fit_predict_id3_all_features(X_train, X_test, y_train, feature_names):
    """Impute, discretize, and fit ID3 using training observations only."""

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    # As in the ID3 leakage experiment, sklearn's notice that near-constant
    # features keep fewer than three bins is silenced; the merge is expected.
    discretizer = make_discretizer()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        X_train_discrete = discretizer.fit_transform(X_train_imputed).astype(int)
        X_test_discrete = discretizer.transform(X_test_imputed).astype(int)

    tree = build_id3_tree(X_train_discrete, y_train, feature_names,
                          max_depth=DEFAULT_CONFIG.id3_max_depth,
                          min_samples_split=DEFAULT_CONFIG.id3_min_samples_split)
    return predict_batch(tree, X_test_discrete, feature_names)


def fit_predict_knn_all_features(X_train, X_test, y_train):
    """Impute, standardize, and fit k-NN using training observations only."""

    X_train_scaled, X_test_scaled, _, _, _ = preprocess_fold(X_train, X_test, X_test)
    classifier = make_knn_classifier()
    classifier.fit(X_train_scaled, y_train)
    return classifier.predict(X_test_scaled)


def run_baseline(data_file=PROCESSED_FILE, manifest_file=MANIFEST_FILE,
                 output_dir=TABLES_DIR, output_stem=DEFAULT_STEM,
                 max_folds=None) -> dict[str, Path]:
    """Evaluate both classifiers on all features; write results, predictions, confusion."""

    X, y, feature_names, _, _ = load_processed_dataset(data_file)
    splits = load_outer_split_manifest(manifest_file, y)
    if max_folds is not None:
        if max_folds < 1:
            raise ValueError("max_folds must be positive.")
        splits = splits[:max_folds]

    results, predictions_out, confusion_out = [], [], []
    for global_fold, (train_idx, test_idx) in enumerate(splits, start=1):
        repeat, fold = fold_position(global_fold)
        y_train, y_test = y[train_idx], y[test_idx]

        for classifier in ("ID3", "k-NN"):
            start = time.perf_counter()
            if classifier == "ID3":
                predictions = fit_predict_id3_all_features(
                    X[train_idx], X[test_idx], y_train, feature_names)
            else:
                predictions = fit_predict_knn_all_features(X[train_idx], X[test_idx], y_train)
            elapsed = time.perf_counter() - start

            key = {"dataset": "Leukemia", "classifier": classifier, "selector": "none",
                   "selection_mode": "none", "repeat": repeat, "fold": fold,
                   "global_fold": global_fold}
            results.append({
                **key, "features_selected": X.shape[1], "n_train": len(train_idx),
                "n_test": len(test_idx), **score(y_test, predictions),
                "fit_predict_seconds": elapsed,
            })
            confusion_out.append({**key, **confusion_counts(y_test, predictions)})
            predictions_out.extend(prediction_rows(key, test_idx, y_test, predictions))
            print(f"{classifier} fold {global_fold}/{len(splits)}: "
                  f"Macro-F1={results[-1]['macro_f1']:.4f}, "
                  f"BA={results[-1]['balanced_accuracy']:.4f}")

    paths = stem_paths(output_dir, output_stem,
                       ["results", "predictions", "confusion_matrices"])
    write_csv(results, paths["results"])
    write_csv(predictions_out, paths["predictions"])
    write_csv(confusion_out, paths["confusion_matrices"])
    return {"results": paths["results"], "predictions": paths["predictions"],
            "confusion": paths["confusion_matrices"]}
