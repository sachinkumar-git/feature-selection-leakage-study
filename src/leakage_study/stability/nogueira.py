"""Nogueira, Sechidis and Brown (2018) feature-selection stability estimator.

For ``M`` selected subsets of a universe of ``d`` features, encoded as a
binary ``M x d`` matrix ``Z``, the estimator is

    phi = 1 - mean_f(s_f^2) / ((k_bar / d) * (1 - k_bar / d)),

where ``s_f^2 = M / (M - 1) * p_f * (1 - p_f)`` is the unbiased variance of
the selection indicator of feature ``f``, ``p_f`` its selection frequency and
``k_bar`` the mean subset size. Unlike Kuncheva's index it is defined for
subsets of different sizes; for subsets of equal size it equals the mean
pairwise Kuncheva index. It is undefined when ``k_bar`` is 0 or ``d``.

The variance estimator and normal confidence interval follow the reference
implementation accompanying the paper and assume that the ``M`` subsets come
from independent resamples. Subsets selected on overlapping training sets
(for example repeated cross-validation folds) violate that assumption, so the
interval is nominal.
"""

from typing import Iterable, Sequence

import numpy as np
from scipy import stats


def selection_matrix(
    feature_sets: Sequence[Iterable],
    universe: Sequence,
) -> np.ndarray:
    """Return the binary ``M x d`` matrix of ``feature_sets`` over ``universe``."""

    position = {feature: index for index, feature in enumerate(universe)}
    if len(position) != len(universe):
        raise ValueError("The feature universe contains duplicates.")
    matrix = np.zeros((len(feature_sets), len(universe)), dtype=bool)
    for row, features in enumerate(feature_sets):
        for feature in features:
            if feature not in position:
                raise ValueError(f"Feature {feature!r} is not in the universe.")
            matrix[row, position[feature]] = True
    return matrix


def _checked(Z) -> tuple[np.ndarray, int, int, float]:
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2:
        raise ValueError("Z must be a two-dimensional selection matrix.")
    if not np.isin(Z, (0.0, 1.0)).all():
        raise ValueError("Z must be binary.")
    M, d = Z.shape
    if M < 2:
        raise ValueError("At least two feature sets are required.")
    return Z, M, d, float(Z.sum(axis=1).mean())


def nogueira_stability(Z) -> float:
    """Nogueira's stability estimate; NaN when ``k_bar`` is 0 or ``d``."""

    Z, M, d, k_bar = _checked(Z)
    if not 0 < k_bar < d:
        return float("nan")
    p = Z.mean(axis=0)
    denominator = (k_bar / d) * (1 - k_bar / d)
    return float(1 - (M / (M - 1)) * np.mean(p * (1 - p)) / denominator)


def nogueira_variance(Z) -> float:
    """Asymptotic variance of the estimate (independent resamples assumed)."""

    Z, M, d, k_bar = _checked(Z)
    if not 0 < k_bar < d:
        return float("nan")
    p = Z.mean(axis=0)
    k = Z.sum(axis=1)
    denominator = (k_bar / d) * (1 - k_bar / d)
    phi = nogueira_stability(Z)
    contributions = (1 / denominator) * (
        (Z @ p) / d
        - k * k_bar / d**2
        + (phi / 2) * (2 * k * k_bar / d**2 - k / d - k_bar / d + 1)
    )
    return float((4 / M**2) * np.sum((contributions - contributions.mean()) ** 2))


def nogueira_summary(Z, alpha: float = 0.05) -> dict[str, float]:
    """Estimate, variance, and nominal ``1 - alpha`` normal interval."""

    Z_checked, M, d, k_bar = _checked(Z)
    phi = nogueira_stability(Z_checked)
    variance = nogueira_variance(Z_checked)
    half_width = stats.norm.ppf(1 - alpha / 2) * np.sqrt(variance)
    return {
        "nogueira": phi,
        "nogueira_variance": variance,
        "nogueira_ci_low_nominal": phi - half_width,
        "nogueira_ci_high_nominal": phi + half_width,
        "sets": M,
        "candidate_features": d,
        "mean_set_size": k_bar,
    }
