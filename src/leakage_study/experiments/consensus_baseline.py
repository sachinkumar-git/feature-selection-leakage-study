"""Check that the consensus run's standard top-50 reproduces the core baseline.

At k = 50 the standard (non-consensus) condition is the leakage-safe pipeline
of the core study, so its fold metrics, selected sets and predictions must
equal the core run used as baseline.
"""

import numpy as np
import pandas as pd

from leakage_study.config import DEFAULT_CONFIG
from leakage_study.paths import CORE_DIR


def check_baseline_reproduction(results, sets, predictions, core_dir=CORE_DIR):
    """Compare the standard top-50 conditions with the core safe outputs."""

    names = {"anova": "ANOVA", "mutual_information": "MI"}
    k = DEFAULT_CONFIG.selected_features
    mine = results[(results["method"] == "standard") & (results["k"] == k)]
    core = pd.read_csv(core_dir / "core_fold_results.csv")
    core = core[core["condition"] == "safe"]
    merged = mine.merge(core, on=["classifier", "selector", "global_fold"],
                        suffixes=("", "_core"))
    report = {
        "fold_rows_matched": int(len(merged)),
        "metrics_equal": bool(
            len(merged) == len(mine) == 60
            and np.allclose(merged["macro_f1"], merged["macro_f1_core"], rtol=0, atol=1e-12)
            and np.allclose(merged["balanced_accuracy"],
                            merged["balanced_accuracy_core"], rtol=0, atol=1e-12)
        ),
    }
    mine_sets = sets[(sets["method"] == "standard") & (sets["k"] == k)]
    equal_sets = True
    for classifier, stem in (("ID3", "core_id3"), ("k-NN", "core_knn")):
        frame = pd.read_csv(core_dir / f"{stem}_selected_features.csv")
        frame = frame[frame["selection_mode"] == "safe"].replace({"selector": names})
        joined = mine_sets[mine_sets["classifier"] == classifier].merge(
            frame, on=["selector", "global_fold"], suffixes=("", "_core"))
        equal_sets &= len(joined) == 30 and bool(
            (joined["selected_genes"] == joined["selected_genes_core"]).all())
    report["selected_sets_equal"] = bool(equal_sets)

    mine_pred = predictions[(predictions["method"] == "standard")
                            & (predictions["k"] == k)]
    equal_predictions = True
    for classifier, stem in (("ID3", "core_id3"), ("k-NN", "core_knn")):
        frame = pd.read_csv(core_dir / f"{stem}_predictions.csv")
        frame = frame[frame["selection_mode"] == "safe"].replace({"selector": names})
        joined = mine_pred[mine_pred["classifier"] == classifier].merge(
            frame, on=["selector", "global_fold", "patient_index"],
            suffixes=("", "_core"))
        equal_predictions &= len(joined) == 2 * 15 * 24 and bool(
            (joined["predicted_label"] == joined["predicted_label_core"]).all())
    report["predictions_equal"] = bool(equal_predictions)
    report["reproduces_core_baseline"] = all(
        report[key] for key in ("metrics_equal", "selected_sets_equal",
                                "predictions_equal"))
    return report
