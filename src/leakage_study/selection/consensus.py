"""Consensus feature selection built from inner-training resamples.

Within one outer training partition the patients are split into ``M``
stratified inner folds. For every inner fold the preprocessing and the
univariate selector are fitted on the inner-training patients only, and the
top-k features are recorded. A feature enters the consensus subset when it
appears in at least ``ceil(tau * M)`` of the ``M`` inner top-k sets, so the
subset size varies and can exceed ``k`` when ``tau <= 0.5``.

The functions here receive only the outer training partition; the outer test
patients cannot influence inner splits, scores, ranks, or consensus subsets.
The inner validation patients are not used: inner resampling serves only to
perturb the selector, and no configuration is tuned.

Empty-set fallback (fixed before the first run): when no feature reaches the
threshold, keep the features whose inner selection count equals the largest
count observed; if more than ``k`` such features exist, keep the ``k`` with the
smallest mean inner rank, breaking ties by the lower column index.
"""

import math
from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SELECTORS = ("ANOVA", "MI")
# Selection space of each classifier's pipeline in the core study.
SPACES = {"ID3": "unscaled", "k-NN": "scaled"}


def fit_preprocessing(X_fit: np.ndarray, space: str):
    """Fit median imputation (and standardization) on ``X_fit`` only."""

    if space not in ("unscaled", "scaled"):
        raise ValueError(f"Unknown selection space: {space}")
    steps = [SimpleImputer(strategy="median").fit(X_fit)]
    if space == "scaled":
        steps.append(StandardScaler().fit(steps[0].transform(X_fit)))

    def transform(X: np.ndarray) -> np.ndarray:
        for step in steps:
            X = step.transform(X)
        return X

    return transform


def score_features(X: np.ndarray, y: np.ndarray, selector: str, seed: int):
    """Univariate scores used by the core pipelines' ``SelectKBest``."""

    if selector == "ANOVA":
        return f_classif(X, y)[0]
    if selector == "MI":
        return mutual_info_classif(X, y, random_state=seed)
    raise ValueError(f"Unknown selector: {selector}")


def rank_scores(scores) -> np.ndarray:
    """Return 0-based ranks (0 = best) with ``SelectKBest`` tie-breaking.

    ``SelectKBest`` keeps the last ``k`` positions of a stable ascending sort
    with NaN mapped to the smallest float, so ties favour the higher column
    index. Reversing that sort gives the same top-k set for every ``k``.
    """

    scores = np.array(scores, dtype=float)
    scores[np.isnan(scores)] = np.finfo(scores.dtype).min
    order = np.argsort(scores, kind="mergesort")[::-1]
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(len(scores))
    return ranks


def top_k(ranks: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the ``k`` best-ranked features, ascending."""

    if not 1 <= k <= len(ranks):
        raise ValueError("k must be between 1 and the number of features.")
    return np.flatnonzero(ranks < k)


def required_count(tau: float, n_sets: int) -> int:
    """Smallest selection count meeting ``count / n_sets >= tau``.

    The tolerance keeps ``0.6 * 5 = 3.0000000000000004`` at 3, not 4.
    """

    if not 0 < tau <= 1:
        raise ValueError("tau must be in (0, 1].")
    if n_sets < 1:
        raise ValueError("n_sets must be positive.")
    return max(1, math.ceil(tau * n_sets - 1e-9))


def make_inner_splits(y_train: np.ndarray, n_splits: int, seed: int):
    """Stratified inner folds as positions within the outer training set."""

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    placeholder = np.zeros((len(y_train), 1))
    return list(splitter.split(placeholder, y_train))


def inner_ranks(
    X_train: np.ndarray,
    y_train: np.ndarray,
    selector: str,
    space: str,
    inner_splits,
    seed: int,
    score_func=score_features,
) -> np.ndarray:
    """``M x d`` ranks, each fitted on one inner-training subset only."""

    rows = []
    for inner_train, _ in inner_splits:
        X_inner = X_train[inner_train]
        transform = fit_preprocessing(X_inner, space)
        rows.append(rank_scores(
            score_func(transform(X_inner), y_train[inner_train], selector, seed)
        ))
    return np.vstack(rows)


@dataclass(frozen=True)
class ConsensusSubset:
    indices: np.ndarray  # ascending column indices
    counts: np.ndarray  # inner selection count of every candidate feature
    required: int
    max_count: int
    fallback_used: bool


def build_consensus(ranks: np.ndarray, k: int, tau: float) -> ConsensusSubset:
    """Consensus subset of the inner top-k sets encoded by ``ranks``."""

    ranks = np.asarray(ranks)
    if ranks.ndim != 2:
        raise ValueError("ranks must be an M x d matrix.")
    n_sets = ranks.shape[0]
    counts = (ranks < k).sum(axis=0)
    if not 1 <= k <= ranks.shape[1]:
        raise ValueError("k must be between 1 and the number of features.")
    required = required_count(tau, n_sets)
    max_count = int(counts.max())
    indices = np.flatnonzero(counts >= required)
    fallback_used = indices.size == 0
    if fallback_used:
        candidates = np.flatnonzero(counts == max_count)
        if candidates.size > k:
            mean_rank = ranks[:, candidates].mean(axis=0)
            order = np.lexsort((candidates, mean_rank))
            candidates = np.sort(candidates[order[:k]])
        indices = candidates
    return ConsensusSubset(indices, counts, required, max_count, fallback_used)
