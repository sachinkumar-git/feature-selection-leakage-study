"""Stability of the final (outer) and inner feature sets of every condition.

Nogueira's estimator handles variable set sizes; its interval assumes
independent resamples and is nominal here. Kuncheva's index is reported only
where all sets have equal size.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from leakage_study.analysis.consensus_inputs import CONDITION_KEYS
from leakage_study.stability.nogueira import nogueira_stability, nogueira_summary, selection_matrix
from leakage_study.stability.pairwise import jaccard_similarity, kuncheva_index


def _split(genes) -> list[str]:
    return [] if pd.isna(genes) or genes == "" else str(genes).split(";")


def outer_stability(sets: pd.DataFrame, universe) -> pd.DataFrame:
    rows = []
    for key, group in sets.groupby(CONDITION_KEYS, dropna=False):
        group = group.sort_values("global_fold")
        feature_sets = [_split(g) for g in group["selected_genes"]]
        repeats = group["repeat"].to_numpy()
        Z = selection_matrix(feature_sets, universe)
        sizes = Z.sum(axis=1)
        jaccard_same, jaccard_diff = [], []
        for i, j in combinations(range(len(feature_sets)), 2):
            value = jaccard_similarity(feature_sets[i], feature_sets[j])
            (jaccard_same if repeats[i] == repeats[j] else jaccard_diff).append(value)
        equal_size = len(set(sizes)) == 1
        kuncheva = (np.mean([kuncheva_index(a, b, len(universe))
                             for a, b in combinations(feature_sets, 2)])
                    if equal_size else np.nan)
        frequency = Z.sum(axis=0)
        rows.append({
            **dict(zip(CONDITION_KEYS, key)),
            **nogueira_summary(Z),
            "set_size_min": int(sizes.min()), "set_size_max": int(sizes.max()),
            "jaccard_mean": float(np.mean(jaccard_same + jaccard_diff)),
            "jaccard_same_repeat_mean": float(np.mean(jaccard_same)),
            "jaccard_different_repeat_mean": float(np.mean(jaccard_diff)),
            "kuncheva_mean": kuncheva,
            "kuncheva_valid": equal_size,
            "features_ever_selected": int((frequency > 0).sum()),
            "features_in_every_set": int((frequency == len(feature_sets)).sum()),
        })
    frame = pd.DataFrame(rows)
    baseline = frame[(frame["method"] == "standard") & (frame["k"] == 50)].set_index(
        ["classifier", "selector"])["nogueira"]
    frame["nogueira_minus_baseline"] = frame["nogueira"] - frame.set_index(
        ["classifier", "selector"]).index.map(baseline).to_numpy()
    return frame.sort_values(["classifier", "selector", "method", "k", "tau"],
                             ignore_index=True)


def inner_stability(inner_sets: pd.DataFrame, universe) -> pd.DataFrame:
    rows = []
    for (classifier, selector, k), group in inner_sets.groupby(
            ["classifier", "selector", "k"]):
        per_fold = [
            nogueira_stability(selection_matrix(
                [_split(g) for g in fold["selected_genes"]], universe))
            for _, fold in group.groupby("global_fold")
        ]
        rows.append({
            "classifier": classifier, "selector": selector, "k": k,
            "outer_folds": len(per_fold), "inner_sets_per_fold": int(
                group.groupby("global_fold").size().iloc[0]),
            "nogueira_mean": float(np.mean(per_fold)),
            "nogueira_std": float(np.std(per_fold, ddof=1)),
            "nogueira_min": float(np.min(per_fold)),
            "nogueira_max": float(np.max(per_fold)),
        })
    return pd.DataFrame(rows)
