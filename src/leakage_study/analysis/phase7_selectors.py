"""Phase 7 MI-minus-ANOVA differences of the leakage effect per classifier."""

import numpy as np
import pandas as pd

from leakage_study.analysis.phase7_inputs import (
    CLASSIFIER_ORDER, FOLD_METRICS, METRICS, SELECTOR_ORDER)
from leakage_study.analysis.phase7_stats import (
    INTERVAL_NOTE, _bootstrap_interval, _difference_summary_no_bootstrap, _metric_value)


def _selector_rows(
    leakage: pd.DataFrame,
    rng: np.random.Generator,
    resamples: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for classifier in CLASSIFIER_ORDER:
        frame = leakage[leakage["classifier"] == classifier]
        for metric in METRICS:
            differences_by_selector = {}
            for selector in SELECTOR_ORDER:
                subset = frame[frame["selector"] == selector]
                safe = subset[subset["selection_mode"] == "safe"].set_index(
                    "global_fold"
                )
                leaky = subset[subset["selection_mode"] == "leaky"].set_index(
                    "global_fold"
                )
                differences_by_selector[selector] = {
                    fold: _metric_value(leaky.loc[fold], metric)
                    - _metric_value(safe.loc[fold], metric)
                    for fold in sorted(set(safe.index) & set(leaky.index))
                }
            folds = sorted(
                set(differences_by_selector["ANOVA"])
                & set(differences_by_selector["MI"])
            )
            anova = np.array([differences_by_selector["ANOVA"][f] for f in folds])
            mi = np.array([differences_by_selector["MI"][f] for f in folds])
            differences = mi - anova
            interval_low, interval_high = _bootstrap_interval(
                differences, rng, resamples
            )
            for fold, anova_value, mi_value, difference in zip(
                folds, anova, mi, differences
            ):
                row = frame[frame["global_fold"] == fold].iloc[0]
                rows.append(
                    {
                        "classifier": classifier,
                        "repeat": int(row["repeat"]),
                        "fold": int(row["fold"]),
                        "global_fold": int(fold),
                        "metric": metric,
                        "anova_leakage_difference": float(anova_value),
                        "mi_leakage_difference": float(mi_value),
                        "mi_minus_anova": float(difference),
                        "difference_definition": (
                            "MI_leakage_difference_minus_ANOVA_leakage_difference"
                        ),
                        "bootstrap_95_percentile_low": interval_low,
                        "bootstrap_95_percentile_high": interval_high,
                    }
                )
            stats = _difference_summary_no_bootstrap(differences)
            summaries.append(
                {
                    "classifier": classifier,
                    "metric": metric,
                    "n_paired_folds": stats["n_paired_folds"],
                    "anova_leakage_mean": float(np.mean(anova)),
                    "mi_leakage_mean": float(np.mean(mi)),
                    "mi_minus_anova_mean_difference": stats["mean_difference"],
                    "mi_minus_anova_median_difference": stats["median_difference"],
                    "difference_std": stats["difference_std"],
                    "bootstrap_95_percentile_low": interval_low,
                    "bootstrap_95_percentile_high": interval_high,
                    "mi_higher_folds": stats["positive_folds"],
                    "equal_folds": stats["zero_folds"],
                    "mi_lower_folds": stats["negative_folds"],
                    "difference_definition": (
                        "MI_leakage_difference_minus_ANOVA_leakage_difference"
                    ),
                    "interval_note": INTERVAL_NOTE,
                }
            )
    columns = [
        "classifier",
        "metric",
        "n_paired_folds",
        "anova_leakage_mean",
        "mi_leakage_mean",
        "mi_minus_anova_mean_difference",
        "mi_minus_anova_median_difference",
        "difference_std",
        "bootstrap_95_percentile_low",
        "bootstrap_95_percentile_high",
        "mi_higher_folds",
        "equal_folds",
        "mi_lower_folds",
        "difference_definition",
        "interval_note",
    ]
    rows_frame = pd.DataFrame(rows)
    rows_frame["metric"] = pd.Categorical(
        rows_frame["metric"], categories=FOLD_METRICS, ordered=True
    )
    rows_frame = rows_frame.sort_values(
        ["classifier", "metric", "global_fold"]
    ).reset_index(drop=True)
    rows_frame["metric"] = rows_frame["metric"].astype(str)
    summary_frame = pd.DataFrame(summaries)[columns]
    summary_frame["metric"] = pd.Categorical(
        summary_frame["metric"], categories=METRICS, ordered=True
    )
    summary_frame = summary_frame.sort_values(
        ["classifier", "metric"]
    ).reset_index(drop=True)
    summary_frame["metric"] = summary_frame["metric"].astype(str)
    return rows_frame, summary_frame
