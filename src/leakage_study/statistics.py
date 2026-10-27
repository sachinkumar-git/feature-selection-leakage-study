"""Paired fold-difference statistics shared by the analyses.

Repeated cross-validation folds share training samples, so an ordinary paired
t-test is anti-conservative. The Nadeau-Bengio correction inflates the
variance by ``1/J + n_test/n_train``; it approximates the dependence and the
resulting p-values and intervals are reported as approximate.
"""

import numpy as np
from scipy import stats

# Outer training and test sizes of the shared 3-fold manifest.
N_TRAIN, N_TEST = 48, 24


def corrected_resampled_t(differences, n_train=N_TRAIN, n_test=N_TEST):
    """Nadeau-Bengio corrected resampled t-test (two-sided)."""

    differences = np.asarray(differences, dtype=float)
    j = len(differences)
    variance = differences.var(ddof=1)
    if j < 2 or variance == 0:
        return float("nan"), float("nan")
    t_value = differences.mean() / np.sqrt((1 / j + n_test / n_train) * variance)
    p_value = 2 * stats.t.sf(abs(t_value), df=j - 1)
    return float(t_value), float(p_value)


def holm(p_values) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan)
    valid = np.flatnonzero(~np.isnan(p_values))
    order = valid[np.argsort(p_values[valid])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def corrected_interval(differences, alpha, n_train=N_TRAIN, n_test=N_TEST):
    """Nadeau-Bengio corrected t interval for the mean paired difference."""

    differences = np.asarray(differences, dtype=float)
    j = len(differences)
    se = np.sqrt((1 / j + n_test / n_train) * differences.var(ddof=1))
    half = stats.t.ppf(1 - alpha / 2, df=j - 1) * se
    return differences.mean() - half, differences.mean() + half
