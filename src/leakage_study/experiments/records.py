"""Fold-level scores and CSV tables shared by the leakage and baseline runners.

Each runner builds its own row keys, so every output keeps its historical
column order; these helpers only fill in the shared fields.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def score(y_test, predictions) -> dict[str, float]:
    """Macro-F1 (zero_division=0) and balanced accuracy of one held-out fold."""

    return {
        "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
    }


def confusion_counts(y_test, predictions) -> dict[str, int]:
    """Binary confusion-matrix cells with labels ordered (0, 1)."""

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {"true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp)}


def prediction_rows(key: dict, test_idx, y_test, predictions) -> list[dict]:
    """One row per held-out sample: ``key`` plus index, true and predicted label."""

    return [
        {**key, "patient_index": int(patient), "true_label": int(true_label),
         "predicted_label": int(predicted)}
        for patient, true_label, predicted in zip(test_idx, y_test, predictions)
    ]


def summarize_by_selection(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD of both metrics per selector and selection mode."""

    return results.groupby(["selector", "selection_mode"], as_index=False).agg(
        folds=("macro_f1", "size"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
    )


def write_csv(rows, path: Path) -> pd.DataFrame:
    """Write rows (or a frame) without index and with LF line endings."""

    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return frame


def stem_paths(output_dir, stem: str, suffixes) -> dict[str, Path]:
    """``{suffix: output_dir / f"{stem}_{suffix}.csv"}`` for each suffix."""

    return {suffix: Path(output_dir) / f"{stem}_{suffix}.csv" for suffix in suffixes}
