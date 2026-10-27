"""Phase 7 leaky-minus-safe differences per classifier, selector and metric."""

import numpy as np
import pandas as pd

from leakage_study.analysis.phase7_inputs import FOLD_METRICS, METRICS, SELECTOR_ORDER
from leakage_study.analysis.phase7_stats import (
    INTERVAL_NOTE, _bootstrap_interval, _difference_summary_no_bootstrap, _metric_value)


def _paired_rows(
    id3: pd.DataFrame,
    knn: pd.DataFrame,
    rng: np.random.Generator,
    resamples: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for classifier, frame in (("ID3", id3), ("k-NN", knn)):
        for selector in SELECTOR_ORDER:
            subset = frame[frame["selector"] == selector]
            for metric in METRICS:
                safe = subset[subset["selection_mode"] == "safe"].set_index(
                    "global_fold"
                )
                leaky = subset[subset["selection_mode"] == "leaky"].set_index(
                    "global_fold"
                )
                folds = sorted(set(safe.index) & set(leaky.index))
                differences = np.array(
                    [
                        _metric_value(leaky.loc[fold], metric)
                        - _metric_value(safe.loc[fold], metric)
                        for fold in folds
                    ]
                )
                interval_low, interval_high = _bootstrap_interval(
                    differences, rng, resamples
                )
                for fold in folds:
                    safe_row = safe.loc[fold]
                    leaky_row = leaky.loc[fold]
                    rows.append(
                        {
                            "classifier": classifier,
                            "selector": selector,
                            "selector_key": safe_row["selector_key"],
                            "repeat": int(safe_row["repeat"]),
                            "fold": int(safe_row["fold"]),
                            "global_fold": int(fold),
                            "metric": metric,
                            "safe_value": _metric_value(safe_row, metric),
                            "leaky_value": _metric_value(leaky_row, metric),
                            "leaky_minus_safe": float(
                                _metric_value(leaky_row, metric)
                                - _metric_value(safe_row, metric)
                            ),
                            "difference_definition": "leaky_minus_safe",
                            "bootstrap_95_percentile_low": interval_low,
                            "bootstrap_95_percentile_high": interval_high,
                        }
                    )
                summary = _difference_summary_no_bootstrap(differences)
                summary["bootstrap_95_percentile_low"] = interval_low
                summary["bootstrap_95_percentile_high"] = interval_high
                summary.update(
                    {
                        "classifier": classifier,
                        "selector": selector,
                        "selector_key": safe_row["selector_key"],
                        "metric": metric,
                        "safe_mean": float(
                            np.mean(
                                [
                                    _metric_value(safe.loc[fold], metric)
                                    for fold in folds
                                ]
                            )
                        ),
                        "leaky_mean": float(
                            np.mean(
                                [
                                    _metric_value(leaky.loc[fold], metric)
                                    for fold in folds
                                ]
                            )
                        ),
                        "difference_definition": "leaky_minus_safe",
                        "interval_note": INTERVAL_NOTE,
                    }
                )
                summaries.append(summary)

    # _difference_summary above would consume a second bootstrap stream. The
    # saved Phase 7 stream consumes exactly one interval per comparison, so
    # correct the output by calculating descriptive fields directly.
    summary_columns = [
        "classifier",
        "selector",
        "selector_key",
        "metric",
        "n_paired_folds",
        "safe_mean",
        "leaky_mean",
        "mean_difference",
        "median_difference",
        "difference_std",
        "bootstrap_95_percentile_low",
        "bootstrap_95_percentile_high",
        "positive_folds",
        "zero_folds",
        "negative_folds",
        "difference_definition",
        "interval_note",
    ]
    rows_frame = pd.DataFrame(rows)
    rows_frame["metric"] = pd.Categorical(
        rows_frame["metric"], categories=FOLD_METRICS, ordered=True
    )
    rows_frame = rows_frame.sort_values(
        ["classifier", "selector", "metric", "global_fold"]
    ).reset_index(drop=True)
    rows_frame["metric"] = rows_frame["metric"].astype(str)
    summary_frame = pd.DataFrame(summaries)[summary_columns]
    summary_frame["metric"] = pd.Categorical(
        summary_frame["metric"], categories=METRICS, ordered=True
    )
    summary_frame = summary_frame.sort_values(
        ["classifier", "selector", "metric"]
    ).reset_index(drop=True)
    summary_frame["metric"] = summary_frame["metric"].astype(str)
    return rows_frame, summary_frame
