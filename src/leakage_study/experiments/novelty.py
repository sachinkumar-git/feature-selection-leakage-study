"""When does feature-selection leakage matter? Signal, sample-size and k sweeps.

Each *cell* is (dataset, classifier, selector, experiment, level, rep). One cell
runs a full repeated stratified CV (``outer_splits`` x ``outer_repeats``, seed
``cv_seed_base + rep``). In every fold, the safe and leaky conditions share
the same train/test indices and the same training-fold preprocessing. They
differ only in the rows the selector is fitted on:

* safe:  the training rows and their labels;
* leaky: every row of the (sub)sample and every label, held-out ones included.

The classifier is always fitted on the training rows only. Inflation is
``macro-F1(leaky) - macro-F1(safe)`` on the same fold.

Experiments:

* ``signal``: labels corrupted once on the whole dataset *before* CV
  (``flip10``/``flip30`` flip that fraction of labels; ``shuffled`` permutes
  them). Both conditions use, and are scored against, the corrupted labels.
* ``sample_size``: a stratified subsample of n rows; both conditions see only
  that subsample.
* ``feature_count``: real labels, k in ``feature_counts``.

The pipelines reuse the existing building blocks (``preprocess_fold``,
``fit_knn_condition``, ``make_selector``, ``build_id3_tree``) with explicit
arguments, so the shared modules and their saved results are unchanged.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import KBinsDiscretizer

from leakage_study.data.loading import load_processed_dataset
from leakage_study.models.id3 import build_id3_tree, predict_batch
from leakage_study.models.knn import fit_knn_condition, preprocess_fold
from leakage_study.paths import CONFIGS_DIR, PROCESSED_FILE, PROJECT_ROOT
from leakage_study.selection.univariate import make_selector

CONFIG_FILE = CONFIGS_DIR / "novelty_experiment_config.json"
DATASET_FILES = {
    "golub": PROCESSED_FILE,
    "colon": PROJECT_ROOT / "data" / "processed" / "colon.csv",
    "prostate": PROJECT_ROOT / "data" / "processed" / "prostate.csv",
}
MODES = ("safe", "leaky")


def load_config(path: Path = CONFIG_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    """``X`` (float) and ``y`` (0 = majority class) of a named dataset."""

    if name == "golub":
        X, y, _, _, _ = load_processed_dataset(DATASET_FILES["golub"])
        return X, y.astype(int)
    frame = pd.read_csv(DATASET_FILES[name])
    y = frame.pop("label").to_numpy(dtype=int)
    return frame.to_numpy(dtype=float), y


# --------------------------------------------------------------------- levels
def corrupt_labels(y: np.ndarray, level: str, seed: int) -> np.ndarray:
    """Labels for a signal level; corruption happens once, before any CV."""

    y = np.asarray(y).copy()
    if level == "real":
        return y
    rng = np.random.default_rng(seed)
    if level == "shuffled":
        return rng.permutation(y)
    if level.startswith("flip"):
        fraction = int(level[4:]) / 100
        flip = rng.choice(len(y), size=int(round(fraction * len(y))), replace=False)
        y[flip] = 1 - y[flip]
        return y
    raise ValueError(f"Unknown signal level: {level}")


def stratified_subsample(y: np.ndarray, n: int, seed: int, min_per_class: int) -> np.ndarray:
    """Sorted row indices of a class-proportional subsample of size ``n``."""

    y = np.asarray(y)
    if n >= len(y):
        return np.arange(len(y))
    classes, counts = np.unique(y, return_counts=True)
    minority = classes[np.argmin(counts)]
    n_minority = int(round(n * counts.min() / len(y)))
    n_minority = min(max(n_minority, min_per_class), counts.min(), n - min_per_class)
    take = {minority: n_minority, classes[classes != minority][0]: n - n_minority}
    rng = np.random.default_rng(seed)
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), size=take[c], replace=False)
                           for c in classes])
    return np.sort(rows)


def outer_splits(y: np.ndarray, cfg: dict, cv_seed: int):
    splitter = RepeatedStratifiedKFold(n_splits=cfg["outer_splits"],
                                       n_repeats=cfg["outer_repeats"], random_state=cv_seed)
    return list(splitter.split(np.zeros((len(y), 1)), y))


# ------------------------------------------------------------------ one fold
def selection_rows(mode: str, train_idx: np.ndarray, n_rows: int) -> np.ndarray:
    """Rows whose features and labels the selector may see."""

    if mode == "safe":
        return np.asarray(train_idx)
    if mode == "leaky":
        return np.arange(n_rows)
    raise ValueError(f"Unknown mode: {mode}")


def _macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def evaluate_fold(X, y, train_idx, test_idx, classifier, selector, k, cfg,
                  selector_factory=None) -> dict:
    """Macro-F1 and selected column indices of both conditions on one fold.

    ``selector_factory(selector, k, seed)`` can be replaced in tests to record
    exactly what the selector is fitted on.
    """

    factory = selector_factory or (lambda name, kk, seed: make_selector(name, kk, seed))
    y_train, y_test = y[train_idx], y[test_idx]
    out = {}

    if classifier == "ID3":
        # Imputation is fitted on the training rows (as in id3_leakage.py).
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X[train_idx])
        X_test = imputer.transform(X[test_idx])
        X_all = imputer.transform(X)
        names = np.array([f"f{i}" for i in range(X.shape[1])], dtype=object)
        for mode in MODES:
            rows = selection_rows(mode, train_idx, len(y))
            sel = factory(selector, k, cfg["seed"])
            sel.fit(X_all[rows] if mode == "leaky" else X_train, y[rows])
            idx = sel.get_support(indices=True)
            discretizer = KBinsDiscretizer(
                n_bins=cfg["discretization_bins"], encode="ordinal", strategy="quantile",
                quantile_method="averaged_inverted_cdf")
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                D_train = discretizer.fit_transform(X_train[:, idx]).astype(int)
                D_test = discretizer.transform(X_test[:, idx]).astype(int)
            tree = build_id3_tree(D_train, y_train, names[idx],
                                  max_depth=cfg["id3_max_depth"],
                                  min_samples_split=cfg["id3_min_samples_split"])
            pred = predict_batch(tree, D_test, names[idx])
            out[mode] = (_macro_f1(y_test, pred), idx)

    elif classifier == "k-NN":
        X_train_s, X_test_s, X_all_s, _, _ = preprocess_fold(X[train_idx], X[test_idx], X)
        for mode in MODES:
            rows = selection_rows(mode, train_idx, len(y))
            features = X_all_s[rows] if mode == "leaky" else X_train_s
            pred, idx = fit_knn_condition(
                X_train_s, X_test_s, y_train, features, y[rows], selector,
                selector_factory=lambda name: factory(name, k, cfg["seed"]),
                classifier_factory=lambda: KNeighborsClassifier(
                    n_neighbors=cfg["knn_neighbors"]))
            out[mode] = (_macro_f1(y_test, pred), idx)
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    return {"safe": out["safe"][0], "leaky": out["leaky"][0],
            "safe_idx": out["safe"][1], "leaky_idx": out["leaky"][1]}


# ------------------------------------------------------------------ one cell
def prepare_cell(X, y, experiment, level, rep, cfg):
    """``(X, y, k)`` actually used by a cell, after corruption/subsampling."""

    k = cfg["selected_features"]
    if experiment == "signal":
        y = corrupt_labels(y, level, cfg["corruption_seed_base"] + rep)
    elif experiment == "sample_size":
        if level != "full":
            rows = stratified_subsample(y, int(level), cfg["subsample_seed_base"] + rep,
                                        cfg["min_per_class"])
            X, y = X[rows], y[rows]
    elif experiment == "feature_count":
        k = int(level)
    else:
        raise ValueError(f"Unknown experiment: {experiment}")
    if np.bincount(y, minlength=2).min() < max(cfg["min_per_class"], cfg["outer_splits"]):
        raise ValueError(f"Too few samples per class for {experiment}={level}.")
    return X, y, k


def run_cell(X, y, dataset, classifier, selector, experiment, level, rep, cfg) -> list[dict]:
    Xc, yc, k = prepare_cell(X, y, experiment, level, rep, cfg)
    rows = []
    for g, (train_idx, test_idx) in enumerate(outer_splits(yc, cfg, cfg["cv_seed_base"] + rep), 1):
        r = evaluate_fold(Xc, yc, train_idx, test_idx, classifier, selector, k, cfg)
        rows.append({"dataset": dataset, "classifier": classifier, "selector": selector,
                     "experiment": experiment, "level": str(level), "rep": rep,
                     "global_fold": g, "n": len(yc), "k": k, "n_train": len(train_idx),
                     "n_test": len(test_idx), "safe": r["safe"], "leaky": r["leaky"],
                     "inflation": r["leaky"] - r["safe"]})
    return rows


def experiment_levels(cfg) -> list[tuple[str, str]]:
    return ([("signal", lv) for lv in cfg["signal_levels"]]
            + [("sample_size", str(n)) for n in cfg["sample_sizes"]]
            + [("feature_count", str(k)) for k in cfg["feature_counts"]])


def cell_list(cfg, reps: int, datasets=None) -> list[tuple]:
    cells = []
    for dataset in datasets or cfg["datasets"]:
        for classifier in cfg["classifiers"]:
            for experiment, level in experiment_levels(cfg):
                selectors = list(cfg["selectors"])
                if dataset in cfg["mi_datasets"] and experiment in cfg["mi_experiments"]:
                    selectors.append("MI")
                for selector in selectors:
                    for rep in range(reps):
                        cells.append((dataset, classifier, selector, experiment, level, rep))
    return cells


# ---------------------------------------------------------------- summaries
def rep_table(folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "classifier", "selector", "experiment", "level", "rep"]
    out = folds.groupby(keys, sort=False)[["safe", "leaky", "inflation", "n", "k"]].mean()
    return out.reset_index()


def bootstrap_ci(values, resamples, seed, level):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def summary_table(reps: pd.DataFrame, cfg) -> pd.DataFrame:
    keys = ["dataset", "classifier", "selector", "experiment", "level"]
    rows = []
    boot = (cfg["bootstrap_resamples"], cfg["bootstrap_seed"], cfg["ci_level"])
    for key, g in reps.groupby(keys, sort=False):
        row = {**dict(zip(keys, key)), "reps": len(g), "n": g["n"].iloc[0], "k": g["k"].iloc[0]}
        for col in ("safe", "leaky", "inflation"):
            lo, hi = bootstrap_ci(g[col], *boot)
            row.update({f"{col}_mean": g[col].mean(), f"{col}_sd": g[col].std(ddof=1),
                        f"{col}_ci_low": lo, f"{col}_ci_high": hi})
        row["ci_crosses_zero"] = bool(row["inflation_ci_low"] <= 0 <= row["inflation_ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)
