"""Inputs of the earlier (phase 7) descriptive analysis of the canonical tables.

The canonical ``shared_3x5`` fold results of both classifiers are read,
mapped to common selector names and checked against the 3x5 protocol.
"""

from pathlib import Path
from typing import Iterable

import pandas as pd

from leakage_study.paths import TABLES_DIR

FIGURES_DIR = TABLES_DIR / "figures"
DEFAULT_ID3_RESULTS = TABLES_DIR / "shared_3x5_id3_results.csv"
DEFAULT_ID3_SUMMARY = TABLES_DIR / "shared_3x5_id3_summary.csv"
DEFAULT_KNN_RESULTS = TABLES_DIR / "shared_3x5_knn_phase6_corrected_results.csv"
DEFAULT_KNN_SUMMARY = TABLES_DIR / "shared_3x5_knn_phase6_corrected_summary.csv"
METRICS = ["Macro-F1", "Balanced accuracy"]
FOLD_METRICS = ["Balanced accuracy", "Macro-F1"]
SELECTOR_ORDER = ["ANOVA", "MI"]
CLASSIFIER_ORDER = ["ID3", "k-NN"]


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")


def _require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    description: str,
) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(
            f"{description} is missing required columns: {', '.join(missing)}"
        )


def _canonicalize_results(
    frame: pd.DataFrame,
    classifier: str,
) -> pd.DataFrame:
    if classifier == "ID3":
        _require_columns(
            frame,
            {
                "selector",
                "selection_mode",
                "repeat",
                "fold",
                "global_fold",
                "features_selected",
                "n_train",
                "n_test",
                "macro_f1",
                "balanced_accuracy",
            },
            "ID3 results",
        )
        selector_map = {"ANOVA": "ANOVA", "MI": "MI"}
        canonical = frame.copy()
        canonical["selector"] = canonical["selector"].map(selector_map)
    elif classifier == "k-NN":
        _require_columns(
            frame,
            {
                "selector",
                "selection_mode",
                "repeat",
                "fold",
                "global_fold",
                "features_selected",
                "n_train",
                "n_test",
                "macro_f1",
                "balanced_accuracy",
            },
            "corrected k-NN results",
        )
        selector_map = {
            "anova": "ANOVA",
            "mutual_information": "MI",
        }
        canonical = frame.copy()
        canonical["selector"] = canonical["selector"].map(selector_map)
    else:
        raise ValueError(f"Unsupported classifier: {classifier}")

    if canonical["selector"].isna().any():
        bad = sorted(frame.loc[canonical["selector"].isna(), "selector"].unique())
        raise ValueError(
            f"{classifier} results contain unknown selector values: {bad}"
        )

    canonical["classifier"] = classifier
    canonical["selector_key"] = canonical["selector"].map(
        {"ANOVA": "anova", "MI": "mutual_information"}
    )
    canonical["metric_values"] = list(
        zip(canonical["macro_f1"], canonical["balanced_accuracy"])
    )
    return canonical
