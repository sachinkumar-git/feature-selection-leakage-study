"""Compatibility module: Nogueira et al. (2018) stability estimator.

Implemented in ``leakage_study.stability.nogueira``.
"""

from leakage_study.stability.nogueira import (
    nogueira_stability,
    nogueira_summary,
    nogueira_variance,
    selection_matrix,
)

__all__ = ["nogueira_stability", "nogueira_summary", "nogueira_variance",
           "selection_matrix"]
