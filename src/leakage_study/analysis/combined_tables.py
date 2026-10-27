"""Side-by-side condition table and each experiment's own paired statistics.

Statistics are copied from each experiment's tables; Holm adjustments stay
within each experiment's families and no new test is run.
"""

import numpy as np
import pandas as pd

from leakage_study.analysis.combined_inputs import _primary_mask

CLASSIFIERS = ("ID3", "k-NN")
SELECTORS = ("ANOVA", "MI")
N_FEATURES_TOTAL = 7128
CONDITION_LABELS = {
    "baseline": "No selection (all 7,128)",
    "safe": "Leakage-safe top-50",
    "leaky": "Deliberately leaky top-50",
    "consensus": "Consensus k=50, τ=0.6 (primary)",
}


def combined_performance(inputs: dict) -> pd.DataFrame:
    core, cons = inputs["core"], inputs["consensus"]
    where = inputs["locations"]
    config = cons["run_manifest"]["consensus_config"]
    perf = core["core_performance_summary"].set_index(["classifier", "selector", "condition"])
    stability = core["core_stability_summary"]
    stability = stability[stability["protocol"] == "shared_3x5_k50"].set_index("selector")
    consistency = core["core_selection_consistency"].set_index(["selector", "condition"])
    cons_perf = cons["consensus_performance_summary"]
    cons_perf = cons_perf[_primary_mask(cons_perf, config)].set_index(["classifier", "selector"])
    cons_stab = cons["consensus_stability_outer"]
    cons_stab = cons_stab[_primary_mask(cons_stab, config)].set_index(["classifier", "selector"])
    sets = cons["consensus_selected_sets"]
    sets = sets[_primary_mask(sets, config)]

    columns = ["macro_f1_mean", "macro_f1_std", "macro_f1_pooled_oof_mean",
               "balanced_accuracy_mean", "balanced_accuracy_std",
               "balanced_accuracy_pooled_oof_mean"]
    rows = []
    for classifier in CLASSIFIERS:
        base = perf.loc[(classifier, "none", "baseline")]
        for selector in SELECTORS:
            common = {"classifier": classifier, "selector": selector}
            rows.append({
                **common, "condition": "baseline", "experiment": "core",
                **{c: base[c] for c in columns},
                "features_mean": N_FEATURES_TOTAL,
                "stability_nogueira": np.nan, "stability_jaccard": np.nan,
                "distinct_sets_15_folds": 1,
                "source": f"{where['core']}/core_performance_summary.csv",
            })
            column = "distinct_sets_id3" if classifier == "ID3" else "distinct_sets_knn"
            for condition in ("safe", "leaky"):
                row = perf.loc[(classifier, selector, condition)]
                rows.append({
                    **common, "condition": condition, "experiment": "core",
                    **{c: row[c] for c in columns},
                    "features_mean": 50,
                    # Kuncheva's mean equals Nogueira's estimator for
                    # equal-size sets. The leaky selector sees all 72
                    # patients in every fold, so its sets are identical by
                    # construction and its stability is not informative.
                    "stability_nogueira": (stability.loc[selector, "kuncheva_mean"]
                                           if condition == "safe" else np.nan),
                    "stability_jaccard": (stability.loc[selector, "jaccard_mean"]
                                          if condition == "safe" else np.nan),
                    "distinct_sets_15_folds": int(consistency.loc[(selector, condition), column]),
                    "source": f"{where['core']}/core_performance_summary.csv",
                })
            row = cons_perf.loc[(classifier, selector)]
            chosen = sets[(sets["classifier"] == classifier) & (sets["selector"] == selector)]
            rows.append({
                **common, "condition": "consensus", "experiment": "consensus",
                **{c: row[c] for c in columns},
                "features_mean": row["features_mean"],
                "stability_nogueira": cons_stab.loc[(classifier, selector), "nogueira"],
                "stability_jaccard": cons_stab.loc[(classifier, selector), "jaccard_mean"],
                "distinct_sets_15_folds": int(chosen["selected_genes"].nunique()),
                "source": f"{where['consensus']}/consensus_performance_summary.csv",
            })
    frame = pd.DataFrame(rows)
    frame.insert(3, "condition_label", frame["condition"].map(CONDITION_LABELS))
    return frame


def combined_contrasts(inputs: dict) -> pd.DataFrame:
    core, cons = inputs["core"], inputs["consensus"]
    shared = ["classifier", "selector", "metric", "folds", "mean_difference",
              "folds_positive", "folds_zero", "folds_negative",
              "corrected_t", "corrected_p", "holm_p"]
    frames = []
    contrasts = core["core_paired_contrasts"].copy()
    contrasts["family_size"] = contrasts.groupby("family")["family"].transform("size")
    contrasts["experiment"] = "core"
    contrasts["source"] = f"{inputs['locations']['core']}/core_paired_contrasts.csv"
    frames.append(contrasts[["experiment", "family", "contrast", *shared,
                             "family_size", "source"]])
    differences = cons["consensus_paired_differences"]
    primary = differences[differences["family"] == "primary"].copy()
    primary["experiment"] = "consensus"
    primary["contrast"] = "consensus (k=50, tau=0.6) - safe top-50"
    primary["source"] = (f"{inputs['locations']['consensus']}"
                         "/consensus_paired_differences.csv")
    frames.append(primary[["experiment", "family", "contrast", *shared,
                           "family_size", "ci_low_bonferroni", "ci_high_bonferroni",
                           "source"]])
    frame = pd.concat(frames, ignore_index=True)
    frame["holm_significant_at_0.05"] = frame["holm_p"] < 0.05
    return frame
