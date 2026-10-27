"""Compatibility module: Jaccard similarity and Kuncheva's index.

Implemented in ``leakage_study.stability.pairwise``.
"""

from leakage_study.stability.pairwise import (
    jaccard_similarity,
    kuncheva_index,
    pairwise_stability,
    selection_frequency,
    summarize,
)

__all__ = ["jaccard_similarity", "kuncheva_index", "pairwise_stability",
           "selection_frequency", "summarize"]
