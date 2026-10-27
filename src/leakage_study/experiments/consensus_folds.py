"""Evaluate every consensus and standard top-k condition on one outer fold.

Only the outer training partition reaches the inner splits, the selectors and
the consensus subsets; the outer test rows are used solely for the final
transform and prediction.
"""

import warnings

import numpy as np

from leakage_study.config import DEFAULT_CONFIG, fold_position
from leakage_study.experiments.records import prediction_rows, score
from leakage_study.models import id3, knn
from leakage_study.selection.consensus import (
    SELECTORS, SPACES, build_consensus, fit_preprocessing, inner_ranks,
    make_inner_splits, rank_scores, score_features, top_k)


def condition_id(method: str, k: int, tau: float) -> str:
    """``standard_k50`` or ``consensus_k50_t0.6`` style condition label."""

    return f"standard_k{k}" if method == "standard" else f"consensus_k{k}_t{tau:.1f}"


def predict(classifier, X_train_p, X_test_p, y_train, indices, gene_names):
    """Refit the classifier on the outer training partition and predict."""

    if classifier == "ID3":
        # As in the ID3 leakage experiment: training-fold quantile discretizer.
        discretizer = id3.make_discretizer()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            train = discretizer.fit_transform(X_train_p[:, indices]).astype(int)
            test = discretizer.transform(X_test_p[:, indices]).astype(int)
        names = gene_names[indices]
        tree = id3.build_id3_tree(train, y_train, names,
                                  max_depth=DEFAULT_CONFIG.id3_max_depth,
                                  min_samples_split=DEFAULT_CONFIG.id3_min_samples_split)
        return id3.predict_batch(tree, test, names)
    model = knn.make_knn_classifier()
    model.fit(X_train_p[:, indices], y_train)
    return model.predict(X_test_p[:, indices])


def _inner_split_rows(keys, train_idx, inner):
    return [{**keys, "inner_fold": number,
             "inner_train_indices": ";".join(map(str, train_idx[inner_train])),
             "inner_validation_indices": ";".join(map(str, train_idx[inner_val])),
             "inner_train_size": len(inner_train)}
            for number, (inner_train, inner_val) in enumerate(inner, start=1)]


def run_fold(global_fold, train_idx, test_idx, X, y, gene_names, config):
    """Evaluate every condition on one outer fold; return record lists."""

    seed = DEFAULT_CONFIG.seed
    repeat, fold = fold_position(global_fold)
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    keys = {"repeat": repeat, "fold": fold, "global_fold": global_fold}

    inner = make_inner_splits(y_train, config["inner_splits"], seed + global_fold)
    out = {name: [] for name in ("results", "sets", "inner_sets", "predictions")}
    out["inner_splits"] = _inner_split_rows(keys, train_idx, inner)

    for classifier, space in SPACES.items():
        # Final-model preprocessing: fitted on the outer training partition.
        transform = fit_preprocessing(X_train, space)
        X_train_p, X_test_p = transform(X_train), transform(X_test)
        for selector in SELECTORS:
            full = rank_scores(score_features(X_train_p, y_train, selector, seed))
            ranks = inner_ranks(X_train, y_train, selector, space, inner, seed)
            for k in config["k_grid"]:
                for number, (inner_train, _) in enumerate(inner, start=1):
                    out["inner_sets"].append({
                        **keys, "classifier": classifier, "selector": selector,
                        "k": k, "inner_fold": number, "n_inner_train": len(inner_train),
                        "selected_genes": ";".join(gene_names[top_k(ranks[number - 1], k)]),
                    })
                conditions = [("standard", np.nan, top_k(full, k), None)]
                for tau in config["tau_grid"]:
                    subset = build_consensus(ranks, k, tau)
                    conditions.append(("consensus", tau, subset.indices, subset))

                for method, tau, indices, subset in conditions:
                    predictions = predict(classifier, X_train_p, X_test_p,
                                          y_train, indices, gene_names)
                    meta = {**keys, "classifier": classifier, "selector": selector,
                            "method": method, "k": k, "tau": tau,
                            "condition": condition_id(method, k, tau)}
                    out["results"].append({
                        **meta, "n_train": len(train_idx), "n_test": len(test_idx),
                        "n_features": len(indices),
                        "required_count": subset.required if subset else np.nan,
                        "max_inner_count": subset.max_count if subset else np.nan,
                        "fallback_used": bool(subset.fallback_used) if subset else False,
                        **score(y_test, predictions),
                    })
                    out["sets"].append({
                        **meta, "n_features": len(indices),
                        "selected_genes": ";".join(gene_names[indices]),
                        "inner_counts": (";".join(map(str, subset.counts[indices]))
                                         if subset else ""),
                    })
                    out["predictions"].extend(
                        prediction_rows(meta, test_idx, y_test, predictions))
    return out
