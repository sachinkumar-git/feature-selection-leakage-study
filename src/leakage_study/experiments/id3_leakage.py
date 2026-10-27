"""ID3 leakage experiment: leakage-safe vs. deliberately leaky top-k selection.

Median imputation and the quantile discretizer are always fitted on the
training rows. The selector is fitted on the training rows (safe) or on all
samples including the held-out labels (leaky, a diagnostic control only);
the tree is always trained on the training rows.
"""

import warnings

from sklearn.impute import SimpleImputer

from leakage_study.config import DEFAULT_CONFIG, fold_position
from leakage_study.experiments.records import (
    confusion_counts, prediction_rows, score, stem_paths, summarize_by_selection, write_csv)
from leakage_study.models.id3 import (
    MAX_DEPTH, MIN_SAMPLES_SPLIT, build_id3_tree, make_discretizer, predict_batch)
from leakage_study.selection.univariate import make_selector

SELECTORS = ["ANOVA", "MI"]
MODES = ["safe", "leaky"]
N_FEATURES = DEFAULT_CONFIG.selected_features
SEED = DEFAULT_CONFIG.seed
TABLES = ["results", "summary", "selected_features", "predictions", "confusion_matrices"]


def create_selector(selector_name: str):
    """Create an ANOVA or mutual-information selector of ``N_FEATURES`` features."""

    if selector_name not in SELECTORS:
        raise ValueError(f"Unknown selector: {selector_name}")
    return make_selector(selector_name, N_FEATURES, SEED)


def select_features(selector_name, mode, X_train, X_test, X_all, y_train, y, gene_names):
    """Selected training/test columns and names for one condition.

    ``X_train``, ``X_test`` and ``X_all`` are imputed with training-fold
    medians. Only the leaky condition fits the selector on ``X_all`` and the
    full label vector ``y``, including the held-out labels.
    """

    selector = create_selector(selector_name)
    if mode == "safe":
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)
        return X_train_selected, X_test_selected, gene_names[selector.get_support(indices=True)]
    selector.fit(X_all, y)
    selected_indices = selector.get_support(indices=True)
    return (X_train[:, selected_indices], X_test[:, selected_indices],
            gene_names[selected_indices])


def fit_predict(X_train_selected, X_test_selected, y_train, selected_names):
    """Discretize on the training rows, grow the tree, and predict the test rows."""

    discretizer = make_discretizer()
    with warnings.catch_warnings():
        # Near-constant features keep fewer than three bins; the merge is expected.
        warnings.filterwarnings("ignore", category=UserWarning)
        X_train_discrete = discretizer.fit_transform(X_train_selected)
        X_test_discrete = discretizer.transform(X_test_selected)
    tree = build_id3_tree(X_train_discrete.astype(int), y_train, selected_names,
                          max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT)
    return predict_batch(tree, X_test_discrete.astype(int), selected_names)


def run_folds(X, y, gene_names, splits) -> dict[str, list[dict]]:
    """Evaluate every selector and mode on every split; return the table rows."""

    tables = {name: [] for name in ("results", "selected_features", "predictions",
                                    "confusion_matrices")}
    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        repeat, fold = fold_position(fold_number)
        print(f"\nRepeat {repeat}/{DEFAULT_CONFIG.outer_repeats}, "
              f"Fold {fold}/{DEFAULT_CONFIG.outer_splits}")
        y_train, y_test = y[train_idx], y[test_idx]

        # Imputation is fitted on the training fold only; transforming all
        # samples with it does not fit anything on the test samples.
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X[train_idx])
        X_test = imputer.transform(X[test_idx])
        X_all = imputer.transform(X)

        for selector_name in SELECTORS:
            for mode in MODES:
                print(f"  Selector={selector_name}, mode={mode}")
                X_train_selected, X_test_selected, names = select_features(
                    selector_name, mode, X_train, X_test, X_all, y_train, y, gene_names)
                predictions = fit_predict(X_train_selected, X_test_selected, y_train, names)
                metrics = score(y_test, predictions)

                key = {"dataset": "Leukemia", "selector": selector_name,
                       "selection_mode": mode, "repeat": repeat, "fold": fold,
                       "global_fold": fold_number}
                tables["results"].append({
                    "dataset": "Leukemia", "classifier": "Custom ID3-style",
                    **{k: v for k, v in key.items() if k != "dataset"},
                    "features_selected": len(names), "n_train": len(train_idx),
                    "n_test": len(test_idx), **metrics,
                })
                tables["selected_features"].append(
                    {**key, "selected_genes": ";".join(names.astype(str))})
                tables["predictions"].extend(
                    prediction_rows(key, test_idx, y_test, predictions))
                tables["confusion_matrices"].append(
                    {**key, **confusion_counts(y_test, predictions)})
                print(f"    Macro-F1: {metrics['macro_f1']:.4f} | "
                      f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    return tables


def write_outputs(tables, output_dir, output_stem):
    """Write the four fold-level tables and the summary; return ``(paths, summary)``."""

    paths = stem_paths(output_dir, output_stem, TABLES)
    results = write_csv(tables["results"], paths["results"])
    for name in ("selected_features", "predictions", "confusion_matrices"):
        write_csv(tables[name], paths[name])
    print(f"Feature selection records saved to: {paths['selected_features']}")
    summary = write_csv(summarize_by_selection(results), paths["summary"])
    return paths, summary
