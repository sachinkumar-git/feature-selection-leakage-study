"""Checks of the canonical fold results and summaries against the 3x5 protocol."""

import numpy as np
import pandas as pd

from leakage_study.analysis.phase7_inputs import SELECTOR_ORDER, _require_columns


def validate_model_results(frame: pd.DataFrame, classifier: str) -> None:
    """Validate the shared 3x5 fold-level result contract."""

    expected_keys = {
        (selector, mode, fold)
        for selector in SELECTOR_ORDER
        for mode in ("safe", "leaky")
        for fold in range(1, 16)
    }
    actual_keys = set(
        zip(frame["selector"], frame["selection_mode"], frame["global_fold"])
    )
    if actual_keys != expected_keys:
        raise ValueError(
            f"{classifier} results must contain exactly 60 unique "
            "selector/mode/global_fold rows."
        )
    if frame[["selector", "selection_mode", "global_fold"]].duplicated().any():
        raise ValueError(f"{classifier} results contain duplicate fold rows.")
    if not frame["repeat"].between(1, 5).all():
        raise ValueError(f"{classifier} repeat values must be in 1..5.")
    if not frame["fold"].between(1, 3).all():
        raise ValueError(f"{classifier} fold values must be in 1..3.")
    if not frame["n_train"].eq(48).all() or not frame["n_test"].eq(24).all():
        raise ValueError(f"{classifier} results must use 48/24 train/test rows.")
    if not frame["features_selected"].eq(50).all():
        raise ValueError(f"{classifier} results must select exactly 50 features.")
    for column in ("macro_f1", "balanced_accuracy"):
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
            raise ValueError(f"{classifier} {column} values must be finite in [0, 1].")

    metadata = frame[
        ["global_fold", "repeat", "fold", "n_train", "n_test"]
    ].drop_duplicates()
    if len(metadata) != 15:
        raise ValueError(f"{classifier} has inconsistent fold metadata.")
    expected_metadata = pd.DataFrame(
        {
            "global_fold": np.arange(1, 16),
            "repeat": np.repeat(np.arange(1, 6), 3),
            "fold": np.tile(np.arange(1, 4), 5),
            "n_train": 48,
            "n_test": 24,
        }
    )
    merged = expected_metadata.merge(
        metadata,
        on=["global_fold", "repeat", "fold", "n_train", "n_test"],
        how="outer",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError(f"{classifier} fold metadata does not match 3x5 protocol.")


def validate_source_summary(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    classifier: str,
) -> None:
    """Check the model's existing summary against its fold-level results."""

    _require_columns(
        summary,
        {
            "selector",
            "selection_mode",
            "folds",
            "macro_f1_mean",
            "macro_f1_std",
            "balanced_accuracy_mean",
            "balanced_accuracy_std",
        },
        f"{classifier} summary",
    )
    expected = (
        results.groupby(["selector", "selection_mode"], sort=True)
        .agg(
            folds=("macro_f1", "count"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
        )
        .reset_index()
    )
    actual = summary.copy()
    actual["selector"] = actual["selector"].replace(
        {"anova": "ANOVA", "mutual_information": "MI"}
    )
    actual = actual[
        [
            "selector",
            "selection_mode",
            "folds",
            "macro_f1_mean",
            "macro_f1_std",
            "balanced_accuracy_mean",
            "balanced_accuracy_std",
        ]
    ].sort_values(["selector", "selection_mode"]).reset_index(drop=True)
    expected = expected.sort_values(["selector", "selection_mode"]).reset_index(
        drop=True
    )
    if not np.allclose(
        actual.iloc[:, 2:].to_numpy(dtype=float),
        expected.iloc[:, 2:].to_numpy(dtype=float),
        rtol=0,
        atol=1e-14,
    ):
        raise ValueError(f"{classifier} summary does not match fold-level results.")
