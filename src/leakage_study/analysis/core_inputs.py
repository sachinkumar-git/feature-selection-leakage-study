"""Load and validate the saved fold results and predictions of the core study.

Every fold metric is recomputed from the saved predictions; any mismatch,
missing fold or out-of-range value stops the analysis.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from leakage_study.paths import CORE_DIR

DEFAULT_INPUTS = {
    "id3": CORE_DIR / "core_id3",
    "knn": CORE_DIR / "core_knn",
    "baseline": CORE_DIR / "core_baseline",
    "stability": CORE_DIR / "core_stability",
}
SELECTOR_NAMES = {
    "ANOVA": "ANOVA",
    "anova": "ANOVA",
    "MI": "MI",
    "mutual_information": "MI",
    "none": "none",
}
METRICS = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy"}
N_TEST = 24
EXPECTED_FOLDS = 15


def _canonical(frame: pd.DataFrame, classifier: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["classifier"] = classifier
    frame["selector"] = frame["selector"].map(SELECTOR_NAMES)
    if frame["selector"].isna().any():
        raise ValueError(f"Unknown selector label in {classifier} results.")
    frame["condition"] = frame["selection_mode"].replace({"none": "baseline"})
    return frame


def load_inputs(inputs: dict[str, Path]):
    """Return canonical fold results and predictions for all conditions."""

    results, predictions = [], []
    for key, classifier in (("id3", "ID3"), ("knn", "k-NN")):
        stem = Path(inputs[key])
        results.append(_canonical(pd.read_csv(f"{stem}_results.csv"), classifier))
        predictions.append(
            _canonical(pd.read_csv(f"{stem}_predictions.csv"), classifier)
        )
    stem = Path(inputs["baseline"])
    base = pd.read_csv(f"{stem}_results.csv")
    base_pred = pd.read_csv(f"{stem}_predictions.csv")
    for classifier in ("ID3", "k-NN"):
        results.append(_canonical(base[base["classifier"] == classifier], classifier))
        predictions.append(
            _canonical(base_pred[base_pred["classifier"] == classifier], classifier)
        )

    keep = ["classifier", "selector", "condition", "repeat", "fold", "global_fold"]
    results = pd.concat(
        [r[keep + ["macro_f1", "balanced_accuracy"]] for r in results],
        ignore_index=True,
    )
    predictions = pd.concat(
        [p[keep + ["patient_index", "true_label", "predicted_label"]] for p in predictions],
        ignore_index=True,
    )
    validate_results(results, predictions)
    return results, predictions


def validate_results(results: pd.DataFrame, predictions: pd.DataFrame) -> None:
    groups = results.groupby(["classifier", "selector", "condition"])
    if groups.ngroups != 10:
        raise ValueError(f"Expected 10 conditions, found {groups.ngroups}.")
    for name, group in groups:
        if sorted(group["global_fold"]) != list(range(1, EXPECTED_FOLDS + 1)):
            raise ValueError(f"{name} does not contain folds 1-{EXPECTED_FOLDS}.")
    for column in METRICS:
        if not results[column].between(0, 1).all():
            raise ValueError(f"{column} outside [0, 1].")

    # Metrics recomputed from predictions must equal the saved fold metrics.
    for name, group in predictions.groupby(
        ["classifier", "selector", "condition", "global_fold"]
    ):
        saved = results.set_index(
            ["classifier", "selector", "condition", "global_fold"]
        ).loc[name]
        f1 = f1_score(group["true_label"], group["predicted_label"],
                      average="macro", zero_division=0)
        ba = balanced_accuracy_score(group["true_label"], group["predicted_label"])
        if not (np.isclose(f1, saved["macro_f1"])
                and np.isclose(ba, saved["balanced_accuracy"])):
            raise ValueError(f"Prediction-derived metric mismatch for {name}.")
        if len(group) != N_TEST:
            raise ValueError(f"{name} has {len(group)} predictions, not {N_TEST}.")
