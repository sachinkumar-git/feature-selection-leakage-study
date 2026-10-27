"""Core summary tables: performance, paired contrasts and selection consistency.

* Performance: fold-level mean/SD/min/max over the 15 shared outer folds,
  plus the "pooled OOF" mean, i.e. the metric computed on the 72 out-of-fold
  predictions of each repeat, averaged over 5 repeats.
* Paired contrasts: leaky-minus-safe and safe-minus-baseline per fold, with
  the Nadeau-Bengio corrected resampled t statistic and Holm adjustment
  within each contrast family (approximate; see ``leakage_study.statistics``).
* Selection consistency: agreement between the selected sets of the two
  runners and the number of distinct leaky sets.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from leakage_study.analysis.core_inputs import METRICS, _canonical
from leakage_study.stability.pairwise import jaccard_similarity
from leakage_study.statistics import corrected_resampled_t, holm


def pooled_oof(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, group in predictions.groupby(
        ["classifier", "selector", "condition", "repeat"]
    ):
        if group["patient_index"].nunique() != len(group):
            raise ValueError(f"Duplicate out-of-fold predictions in {name}.")
        rows.append({
            **dict(zip(["classifier", "selector", "condition", "repeat"], name)),
            "macro_f1": f1_score(group["true_label"], group["predicted_label"],
                                 average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(
                group["true_label"], group["predicted_label"]),
        })
    return pd.DataFrame(rows)


def performance_summary(results, predictions) -> pd.DataFrame:
    pooled = pooled_oof(predictions)
    rows = []
    order = [("ID3", "none", "baseline"), ("k-NN", "none", "baseline")] + [
        (c, s, m) for c in ("ID3", "k-NN") for s in ("ANOVA", "MI")
        for m in ("safe", "leaky")
    ]
    for classifier, selector, condition in order:
        mask = ((results["classifier"] == classifier)
                & (results["selector"] == selector)
                & (results["condition"] == condition))
        pmask = ((pooled["classifier"] == classifier)
                 & (pooled["selector"] == selector)
                 & (pooled["condition"] == condition))
        row = {"classifier": classifier, "selector": selector,
               "condition": condition, "folds": int(mask.sum())}
        for metric in METRICS:
            values = results.loc[mask, metric]
            repeat_means = results.loc[mask].groupby("repeat")[metric].mean()
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=1)
            row[f"{metric}_min"] = values.min()
            row[f"{metric}_max"] = values.max()
            row[f"{metric}_repeat_mean_std"] = repeat_means.std(ddof=1)
            row[f"{metric}_pooled_oof_mean"] = pooled.loc[pmask, metric].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def paired_contrasts(results: pd.DataFrame) -> pd.DataFrame:
    indexed = results.set_index(
        ["classifier", "selector", "condition", "global_fold"]
    ).sort_index()
    rows = []
    for family, (minuend, subtrahend) in (
        ("leakage", ("leaky", "safe")),
        ("selection_vs_baseline", ("safe", "baseline")),
    ):
        for classifier in ("ID3", "k-NN"):
            for selector in ("ANOVA", "MI"):
                for metric, label in METRICS.items():
                    upper = indexed.loc[(classifier, selector, minuend), metric]
                    lower_selector = "none" if subtrahend == "baseline" else selector
                    lower = indexed.loc[(classifier, lower_selector, subtrahend), metric]
                    diff = (upper - lower.values).to_numpy()
                    t_value, p_value = corrected_resampled_t(diff)
                    rows.append({
                        "family": family,
                        "contrast": f"{minuend} - {subtrahend}",
                        "classifier": classifier,
                        "selector": selector,
                        "metric": label,
                        "folds": len(diff),
                        "mean_difference": diff.mean(),
                        "sd_difference": diff.std(ddof=1),
                        "median_difference": float(np.median(diff)),
                        "folds_positive": int((diff > 1e-12).sum()),
                        "folds_zero": int((np.abs(diff) <= 1e-12).sum()),
                        "folds_negative": int((diff < -1e-12).sum()),
                        "corrected_t": t_value,
                        "corrected_p": p_value,
                    })
    frame = pd.DataFrame(rows)
    frame["holm_p"] = np.nan
    for family, index in frame.groupby("family").groups.items():
        frame.loc[index, "holm_p"] = holm(frame.loc[index, "corrected_p"])
    return frame


def selection_consistency(inputs: dict[str, Path]) -> pd.DataFrame:
    id3 = _canonical(
        pd.read_csv(f"{inputs['id3']}_selected_features.csv"), "ID3")
    knn = _canonical(
        pd.read_csv(f"{inputs['knn']}_selected_features.csv"), "k-NN")
    stability = pd.read_csv(f"{inputs['stability']}_selected_sets.csv")
    stability = stability[stability["protocol"] == "shared_3x5_k50"]
    rows = []
    for selector in ("ANOVA", "MI"):
        for condition in ("safe", "leaky"):
            a = id3[(id3["selector"] == selector) & (id3["condition"] == condition)]
            b = knn[(knn["selector"] == selector) & (knn["condition"] == condition)]
            a = a.set_index("global_fold")["selected_genes"].str.split(";")
            b = b.set_index("global_fold")["selected_genes"].str.split(";")
            jac = [jaccard_similarity(a[f], b[f]) for f in a.index]
            row = {
                "selector": selector,
                "condition": condition,
                "folds": len(jac),
                "id3_vs_knn_identical_folds": int(sum(np.isclose(jac, 1.0))),
                "id3_vs_knn_mean_jaccard": float(np.mean(jac)),
                "distinct_sets_id3": a.map(lambda s: tuple(sorted(s))).nunique(),
                "distinct_sets_knn": b.map(lambda s: tuple(sorted(s))).nunique(),
            }
            if condition == "safe":
                s = stability[stability["selector"] == selector]
                s = s.set_index("resample")["selected_features"].str.split(";")
                row["stability_vs_id3_identical_folds"] = int(sum(
                    set(s[f]) == set(a[f]) for f in a.index))
                # Overlap of each fold's safe set with that fold's leaky set.
                leaky = id3[(id3["selector"] == selector)
                            & (id3["condition"] == "leaky")]
                leaky = leaky.set_index("global_fold")["selected_genes"].str.split(";")
                shared = [len(set(a[f]) & set(leaky[f])) for f in a.index]
                row["safe_vs_leaky_mean_jaccard"] = float(np.mean(
                    [jaccard_similarity(a[f], leaky[f]) for f in a.index]))
                row["safe_vs_leaky_mean_shared"] = float(np.mean(shared))
                row["safe_vs_leaky_min_shared"] = int(min(shared))
                row["safe_vs_leaky_max_shared"] = int(max(shared))
            rows.append(row)
    return pd.DataFrame(rows)
