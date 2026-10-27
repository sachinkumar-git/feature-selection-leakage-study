"""Descriptive paired-difference summaries of the phase 7 analysis.

The bootstrap intervals resample the 15 paired fold rows and are not
inferential confidence intervals: repeated-CV folds are dependent.
"""

import numpy as np
import pandas as pd

INTERVAL_NOTE = (
    "Descriptive percentile bootstrap over paired fold rows; "
    "repeated-CV dependence prevents inferential interpretation."
)


def _bootstrap_interval(
    differences: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
) -> tuple[float, float]:
    samples = rng.choice(
        differences,
        size=(resamples, len(differences)),
        replace=True,
    )
    means = samples.mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _difference_summary_no_bootstrap(differences: np.ndarray) -> dict[str, object]:
    return {
        "n_paired_folds": len(differences),
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "difference_std": float(np.std(differences, ddof=1)),
        "positive_folds": int(np.sum(differences > 0)),
        "zero_folds": int(np.sum(differences == 0)),
        "negative_folds": int(np.sum(differences < 0)),
    }


def _metric_value(row: pd.Series, metric: str) -> float:
    return float(row["macro_f1"] if metric == "Macro-F1" else row["balanced_accuracy"])
