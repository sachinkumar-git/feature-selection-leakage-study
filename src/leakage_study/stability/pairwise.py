"""Feature-set stability measures: Jaccard similarity and Kuncheva's index."""

from itertools import combinations
from typing import Iterable, Sequence

import numpy as np


def jaccard_similarity(set_a: Iterable, set_b: Iterable) -> float:
    """|A & B| / |A | B|; two empty sets are defined as identical (1.0)."""

    set_a, set_b = set(set_a), set(set_b)
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def kuncheva_index(set_a: Iterable, set_b: Iterable, n_features: int) -> float:
    """Kuncheva (2007) consistency index for two equal-size subsets.

    KI = (r * n - k^2) / (k * (n - k)), where r = |A & B|, k = |A| = |B| and
    n is the size of the candidate-feature universe. The index corrects the
    overlap for the amount expected by chance and is only defined for
    0 < k < n and equal subset sizes.
    """

    set_a, set_b = set(set_a), set(set_b)
    k = len(set_a)
    if len(set_b) != k:
        raise ValueError("Kuncheva's index requires equal subset sizes.")
    if not 0 < k < n_features:
        raise ValueError("Kuncheva's index requires 0 < k < n_features.")
    r = len(set_a & set_b)
    return (r * n_features - k * k) / (k * (n_features - k))


def pairwise_stability(
    feature_sets: Sequence[Iterable],
    n_features: int,
) -> list[dict[str, float]]:
    """Return Jaccard and Kuncheva values for every unordered pair of sets."""

    sets = [set(item) for item in feature_sets]
    rows = []
    for i, j in combinations(range(len(sets)), 2):
        rows.append({
            "set_i": i + 1,
            "set_j": j + 1,
            "intersection": len(sets[i] & sets[j]),
            "jaccard": jaccard_similarity(sets[i], sets[j]),
            "kuncheva": kuncheva_index(sets[i], sets[j], n_features),
        })
    return rows


def selection_frequency(feature_sets: Sequence[Iterable]) -> dict[str, int]:
    """Count in how many sets each feature was selected."""

    counts: dict[str, int] = {}
    for item in feature_sets:
        for feature in set(item):
            counts[feature] = counts.get(feature, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))))


def summarize(values: Sequence[float]) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        "min": float(values.min()),
        "max": float(values.max()),
    }
