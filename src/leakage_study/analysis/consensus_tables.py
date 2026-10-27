"""Consensus performance summary and paired differences against the baseline.

Paired differences use the corrected resampled t statistic with Holm
adjustment within each pre-specified family (primary, sensitivity,
reference_standard_topk); Bonferroni intervals and the descriptive
material-degradation rule are reported for the primary family only.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from leakage_study.analysis.consensus_inputs import CONDITION_KEYS
from leakage_study.statistics import corrected_interval, corrected_resampled_t, holm

METRICS = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy"}


def _pooled_oof(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, group in predictions.groupby(CONDITION_KEYS[:2] + ["condition", "repeat"]):
        if group["patient_index"].nunique() != len(group):
            raise ValueError(f"Duplicate out-of-fold predictions in {name}.")
        rows.append({
            "classifier": name[0], "selector": name[1], "condition": name[2],
            "macro_f1": f1_score(group["true_label"], group["predicted_label"],
                                 average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(
                group["true_label"], group["predicted_label"]),
        })
    return (pd.DataFrame(rows).groupby(["classifier", "selector", "condition"])
            .mean().add_suffix("_pooled_oof_mean"))


def performance_summary(results, predictions, config) -> pd.DataFrame:
    grouped = results.groupby(CONDITION_KEYS, dropna=False)
    summary = grouped.agg(
        folds=("macro_f1", "size"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        features_mean=("n_features", "mean"), features_std=("n_features", "std"),
        features_min=("n_features", "min"), features_max=("n_features", "max"),
        fallback_folds=("fallback_used", "sum"),
    ).reset_index()
    summary = summary.join(_pooled_oof(predictions),
                           on=["classifier", "selector", "condition"])
    primary = config["primary"]
    summary["is_primary"] = ((summary["method"] == "consensus")
                             & (summary["k"] == primary["k"])
                             & np.isclose(summary["tau"], primary["tau"]))
    summary["is_baseline"] = (summary["method"] == "standard") & (summary["k"] == 50)
    return summary.sort_values(["classifier", "selector", "method", "k", "tau"],
                               ignore_index=True)


def paired_differences(results, baseline, config) -> pd.DataFrame:
    inference = config["inference"]
    alpha = inference["alpha"]
    primary = config["primary"]
    rows = []
    for key, group in results.groupby(CONDITION_KEYS, dropna=False):
        meta = dict(zip(CONDITION_KEYS, key))
        if meta["method"] == "standard" and meta["k"] == 50:
            continue
        group = group.sort_values("global_fold")
        base = baseline.loc[(meta["classifier"], meta["selector"])]
        base = base.loc[group["global_fold"]]
        if meta["method"] == "standard":
            families = ["reference_standard_topk"]
        else:
            families = ["sensitivity"]
            if meta["k"] == primary["k"] and np.isclose(meta["tau"], primary["tau"]):
                families.insert(0, "primary")
        for metric, label in METRICS.items():
            diff = group[metric].to_numpy() - base[metric].to_numpy()
            t_value, p_value = corrected_resampled_t(diff)
            low, high = corrected_interval(diff, alpha)
            for family in families:
                rows.append({
                    "family": family, **meta, "metric": label,
                    "folds": len(diff),
                    "mean_difference": diff.mean(),
                    "sd_difference": diff.std(ddof=1),
                    "median_difference": float(np.median(diff)),
                    "folds_positive": int((diff > 1e-12).sum()),
                    "folds_zero": int((np.abs(diff) <= 1e-12).sum()),
                    "folds_negative": int((diff < -1e-12).sum()),
                    "mean_features": group["n_features"].mean(),
                    "mean_feature_difference": group["n_features"].mean() - 50,
                    "corrected_t": t_value,
                    "corrected_p": p_value,
                    "ci_low": low, "ci_high": high,
                })
    frame = pd.DataFrame(rows)
    frame["holm_p"] = np.nan
    for family, index in frame.groupby("family").groups.items():
        frame.loc[index, "holm_p"] = holm(frame.loc[index, "corrected_p"])
    frame["family_size"] = frame.groupby("family")["family"].transform("size")

    # Simultaneous (Bonferroni) intervals and the descriptive margin rule
    # are reported for the primary family only.
    margin = inference["material_degradation_margin"]
    primary_rows = frame["family"] == "primary"
    n_primary = int(primary_rows.sum())
    for index in frame.index[primary_rows]:
        row = frame.loc[index]
        group = results[(results["condition"] == row["condition"])
                        & (results["classifier"] == row["classifier"])
                        & (results["selector"] == row["selector"])].sort_values("global_fold")
        metric = {v: k for k, v in METRICS.items()}[row["metric"]]
        base = baseline.loc[(row["classifier"], row["selector"])].loc[group["global_fold"]]
        diff = group[metric].to_numpy() - base[metric].to_numpy()
        low, high = corrected_interval(diff, alpha / n_primary)
        frame.loc[index, "ci_low_bonferroni"] = low
        frame.loc[index, "ci_high_bonferroni"] = high
        frame.loc[index, "degradation_beyond_margin_not_ruled_out"] = bool(low < -margin)
    order = {"primary": 0, "sensitivity": 1, "reference_standard_topk": 2}
    return frame.sort_values(
        ["family", "classifier", "selector", "k", "tau", "metric"],
        key=lambda s: s.map(order) if s.name == "family" else s,
        ignore_index=True)
