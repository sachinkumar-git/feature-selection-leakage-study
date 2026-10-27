"""Compatibility module: consensus feature selection from inner-training resamples.

Implemented in ``leakage_study.selection.consensus``.
"""

from leakage_study.selection.consensus import (
    SELECTORS,
    SPACES,
    ConsensusSubset,
    build_consensus,
    fit_preprocessing,
    inner_ranks,
    make_inner_splits,
    rank_scores,
    required_count,
    score_features,
    top_k,
)

__all__ = [
    "SELECTORS", "SPACES", "ConsensusSubset", "build_consensus", "fit_preprocessing",
    "inner_ranks", "make_inner_splits", "rank_scores", "required_count",
    "score_features", "top_k",
]
