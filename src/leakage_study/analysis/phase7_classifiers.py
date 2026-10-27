"""Phase 7 safe-condition k-NN-minus-ID3 differences per selector and metric."""

import numpy as np
import pandas as pd

from leakage_study.analysis.phase7_inputs import FOLD_METRICS, METRICS, SELECTOR_ORDER
from leakage_study.analysis.phase7_stats import (
    INTERVAL_NOTE, _bootstrap_interval, _difference_summary_no_bootstrap, _metric_value)


def _model_rows(
    id3: pd.DataFrame,
    knn: pd.DataFrame,
    rng: np.random.Generator,
    resamples: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for selector in SELECTOR_ORDER:
        id3_safe = id3[
            (id3["selector"] == selector) & (id3["selection_mode"] == "safe")
        ].set_index("global_fold")
        knn_safe = knn[
            (knn["selector"] == selector) & (knn["selection_mode"] == "safe")
        ].set_index("global_fold")
        for metric in METRICS:
            folds = sorted(set(id3_safe.index) & set(knn_safe.index))
            differences = np.array(
                [
                    _metric_value(knn_safe.loc[fold], metric)
                    - _metric_value(id3_safe.loc[fold], metric)
                    for fold in folds
                ]
            )
            interval_low, interval_high = _bootstrap_interval(
                differences, rng, resamples
            )
            for fold in folds:
                rows.append(
                    {
                        "selector": selector,
                        "selector_key": id3_safe.loc[fold]["selector_key"],
                        "repeat": int(id3_safe.loc[fold]["repeat"]),
                        "fold": int(id3_safe.loc[fold]["fold"]),
                        "global_fold": int(fold),
                        "metric": metric,
                        "id3_safe_value": _metric_value(id3_safe.loc[fold], metric),
                        "knn_safe_value": _metric_value(knn_safe.loc[fold], metric),
                        "knn_minus_id3": float(differences[folds.index(fold)]),
                        "difference_definition": "kNN_safe_minus_ID3_safe",
                        "bootstrap_95_percentile_low": interval_low,
                        "bootstrap_95_percentile_high": interval_high,
                    }
                )
            stats = _difference_summary_no_bootstrap(differences)
            stats.update(
                {
                    "selector": selector,
                    "selector_key": id3_safe.iloc[0]["selector_key"],
                    "metric": metric,
                    "id3_safe_mean": float(
                        np.mean([_metric_value(id3_safe.loc[f], metric) for f in folds])
                    ),
                    "knn_safe_mean": float(
                        np.mean([_metric_value(knn_safe.loc[f], metric) for f in folds])
                    ),
                    "difference_definition": "kNN_safe_minus_ID3_safe",
                    "interval_note": INTERVAL_NOTE,
                    "bootstrap_95_percentile_low": interval_low,
                    "bootstrap_95_percentile_high": interval_high,
                    "knn_higher_folds": stats.pop("positive_folds"),
                    "equal_folds": stats.pop("zero_folds"),
                    "knn_lower_folds": stats.pop("negative_folds"),
                }
            )
            summaries.append(stats)
    columns = [
        "selector",
        "selector_key",
        "metric",
        "n_paired_folds",
        "id3_safe_mean",
        "knn_safe_mean",
        "mean_difference",
        "median_difference",
        "difference_std",
        "bootstrap_95_percentile_low",
        "bootstrap_95_percentile_high",
        "knn_higher_folds",
        "equal_folds",
        "knn_lower_folds",
        "difference_definition",
        "interval_note",
    ]
    rows_frame = pd.DataFrame(rows)
    rows_frame["metric"] = pd.Categorical(
        rows_frame["metric"], categories=FOLD_METRICS, ordered=True
    )
    rows_frame = rows_frame.sort_values(
        ["selector", "metric", "global_fold"]
    ).reset_index(drop=True)
    rows_frame["metric"] = rows_frame["metric"].astype(str)
    summary_frame = pd.DataFrame(summaries)[columns]
    summary_frame["metric"] = pd.Categorical(
        summary_frame["metric"], categories=METRICS, ordered=True
    )
    summary_frame = summary_frame.sort_values(
        ["selector", "metric"]
    ).reset_index(drop=True)
    summary_frame["metric"] = summary_frame["metric"].astype(str)
    return rows_frame, summary_frame
