"""Validated inputs of the phase 7 figures (paired, model and stability tables)."""

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from leakage_study.analysis.phase7_inputs import _require_columns
from leakage_study.paths import TABLES_DIR

PHASE7_PAIRED = TABLES_DIR / "phase7_paired_differences.csv"
PHASE7_MODEL = TABLES_DIR / "phase7_model_comparison.csv"
FEATURE_STABILITY = TABLES_DIR / "feature_stability.csv"
EXPECTED_CLASSIFIERS = ["ID3", "k-NN"]
EXPECTED_SELECTORS = ["ANOVA", "MI"]
EXPECTED_METRICS = ["Macro-F1", "Balanced accuracy"]
_INTERVAL = {"global_fold", "bootstrap_95_percentile_low", "bootstrap_95_percentile_high"}


def _require_no_missing(frame: pd.DataFrame, columns: Iterable[str], description: str) -> None:
    missing = [column for column in columns if frame[column].isna().any()]
    if missing:
        raise ValueError(f"{description} contains missing values in: {', '.join(missing)}")


def _validate_numeric(frame: pd.DataFrame, columns: Iterable[str], description: str) -> None:
    for column in columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"{description} column '{column}' must be numeric.")


def _load(path: Path, description: str, required: set, text_columns: set) -> pd.DataFrame:
    """Read a table and require its columns, no missing values and numeric data."""

    frame = pd.read_csv(path)
    _require_columns(frame, required, description)
    _require_no_missing(frame, required, description)
    _validate_numeric(frame, required - text_columns, description)
    return frame


def load_phase7_paired_results(path: Path = PHASE7_PAIRED) -> pd.DataFrame:
    """Load and validate the shared 3x5 paired leakage results."""

    if not path.is_file():
        raise FileNotFoundError(f"Phase 7 paired results not found: {path}")
    frame = _load(path, "Phase 7 paired results",
                  _INTERVAL | {"classifier", "selector", "repeat", "fold", "metric",
                               "safe_value", "leaky_value", "leaky_minus_safe"},
                  {"classifier", "selector", "metric"})
    if set(frame["classifier"]) != set(EXPECTED_CLASSIFIERS):
        raise ValueError("Phase 7 paired results must contain ID3 and k-NN.")
    if set(frame["selector"]) != set(EXPECTED_SELECTORS):
        raise ValueError("Phase 7 paired results must contain ANOVA and MI.")
    if set(frame["metric"]) != set(EXPECTED_METRICS):
        raise ValueError("Phase 7 paired results must contain Macro-F1 and balanced accuracy.")
    if frame["global_fold"].nunique() != 15:
        raise ValueError("Phase 7 paired results must contain 15 outer folds.")
    if not frame["safe_value"].between(0, 1).all():
        raise ValueError("Safe metric values must be between 0 and 1.")
    if not frame["leaky_value"].between(0, 1).all():
        raise ValueError("Leaky metric values must be between 0 and 1.")
    if not np.allclose(frame["leaky_value"] - frame["safe_value"], frame["leaky_minus_safe"]):
        raise ValueError("Leaky-minus-safe values do not match source metrics.")
    return frame


def load_phase7_model_results(path: Path = PHASE7_MODEL) -> pd.DataFrame:
    """Load and validate the shared 3x5 safe model-comparison results."""

    if not path.is_file():
        raise FileNotFoundError(f"Phase 7 model results not found: {path}")
    frame = _load(path, "Phase 7 model comparison",
                  _INTERVAL | {"selector", "repeat", "fold", "metric", "id3_safe_value",
                               "knn_safe_value", "knn_minus_id3"},
                  {"selector", "metric"})
    if set(frame["selector"]) != set(EXPECTED_SELECTORS):
        raise ValueError("Phase 7 model comparison must contain ANOVA and MI.")
    if set(frame["metric"]) != set(EXPECTED_METRICS):
        raise ValueError("Phase 7 model comparison must contain Macro-F1 and balanced accuracy.")
    if frame["global_fold"].nunique() != 15:
        raise ValueError("Phase 7 model comparison must contain 15 outer folds.")
    if not frame["id3_safe_value"].between(0, 1).all():
        raise ValueError("ID3 metric values must be between 0 and 1.")
    if not frame["knn_safe_value"].between(0, 1).all():
        raise ValueError("k-NN metric values must be between 0 and 1.")
    if not np.allclose(frame["knn_safe_value"] - frame["id3_safe_value"], frame["knn_minus_id3"]):
        raise ValueError("k-NN-minus-ID3 values do not match source metrics.")
    return frame


def load_feature_stability(path: Path = FEATURE_STABILITY) -> pd.DataFrame:
    """Load and validate the standalone feature-stability measurements."""

    if not path.is_file():
        raise FileNotFoundError(f"Feature stability results not found: {path}")
    frame = _load(path, "Feature stability results",
                  {"selector", "repeats", "features_per_repeat", "number_of_pairs",
                   "mean_jaccard", "std_jaccard"},
                  {"selector"})
    if set(frame["selector"]) != {"anova", "mutual_information"}:
        raise ValueError("Feature stability results must contain ANOVA and mutual information.")
    if not frame["mean_jaccard"].between(0, 1).all():
        raise ValueError("Mean Jaccard values must be between 0 and 1.")
    if (frame["std_jaccard"] < 0).any():
        raise ValueError("Jaccard standard deviations cannot be negative.")
    return frame


def _summarize(frame, keys, column, description) -> pd.DataFrame:
    grouped = frame.groupby(keys, sort=False).agg(
        mean_difference=(column, "mean"),
        interval_low=("bootstrap_95_percentile_low", "first"),
        interval_high=("bootstrap_95_percentile_high", "first"),
        n_folds=("global_fold", "nunique"),
    ).reset_index()
    if (grouped["n_folds"] != 15).any():
        raise ValueError(f"Each {description} must have 15 paired folds.")
    return grouped


def summarize_leakage(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate paired leakage differences while preserving source intervals."""

    grouped = _summarize(frame, ["classifier", "selector", "metric"], "leaky_minus_safe",
                         "leakage comparison")
    if (grouped["interval_high"] < grouped["interval_low"]).any():
        raise ValueError("Leakage interval bounds are not ordered.")
    return grouped


def summarize_model_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate safe k-NN-minus-ID3 differences with source intervals."""

    grouped = _summarize(frame, ["selector", "metric"], "knn_minus_id3", "model comparison")
    if (grouped["interval_high"] < grouped["interval_low"]).any():
        raise ValueError("Model-comparison interval bounds are not ordered.")
    return grouped
