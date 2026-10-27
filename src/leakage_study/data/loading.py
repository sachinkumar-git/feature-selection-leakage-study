"""Loading and validation helpers for the processed leukemia matrix."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from leakage_study.paths import PROCESSED_FILE

TARGET_COLUMN = "target"
EXPECTED_SHAPE = (72, 7128)
EXPECTED_CLASS_COUNTS = {"ALL": 47, "AML": 25}


def validate_expression_frame(
    frame: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> dict[str, object]:
    """Validate a samples-by-features frame and return a summary record.

    Missing predictor values are allowed (the pipelines impute them inside
    each training fold) but are counted. Infinite values, non-numeric
    predictors, missing labels, duplicate feature names, and single-class
    targets raise ``ValueError``.
    """

    if target_column not in frame.columns:
        raise ValueError(f"The dataset must contain a '{target_column}' column.")
    if frame.columns.duplicated().any():
        duplicated = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names: {duplicated[:5]}")

    labels = frame[target_column]
    if labels.isna().any():
        raise ValueError("The target column contains missing labels.")

    features = frame.drop(columns=target_column)
    if features.shape[1] == 0:
        raise ValueError("The dataset contains no predictor columns.")
    non_numeric = [
        column for column in features.columns
        if not pd.api.types.is_numeric_dtype(features[column])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric predictor columns: {non_numeric[:5]}")

    values = features.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Predictors contain infinite values.")

    class_counts = labels.astype(str).value_counts().sort_index()
    if len(class_counts) < 2:
        raise ValueError("At least two classes are required.")

    unique_counts = features.nunique(dropna=True)
    return {
        "n_samples": int(features.shape[0]),
        "n_features": int(features.shape[1]),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "missing_values": int(np.isnan(values).sum()),
        "duplicate_samples": int(features.duplicated().sum()),
        "duplicate_feature_vectors": int(features.T.duplicated().sum()),
        "constant_features": int((unique_counts <= 1).sum()),
        "value_min": float(np.nanmin(values)),
        "value_max": float(np.nanmax(values)),
    }


def load_processed_dataset(
    path: str | Path = PROCESSED_FILE,
    expect_published_shape: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return ``X, y, feature_names, class_names, summary``.

    With ``expect_published_shape`` the loader also checks the 72 x 7,128
    matrix and 47/25 class split documented for the Stanford CASI file.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}\n"
            "Run `python src/download_leukemia.py` and then "
            "`python src/prepare_leukemia.py`."
        )
    frame = pd.read_csv(path)
    summary = validate_expression_frame(frame)

    if expect_published_shape:
        shape = (summary["n_samples"], summary["n_features"])
        if shape != EXPECTED_SHAPE:
            raise ValueError(f"Expected shape {EXPECTED_SHAPE}, found {shape}.")
        if summary["class_counts"] != EXPECTED_CLASS_COUNTS:
            raise ValueError(
                f"Expected classes {EXPECTED_CLASS_COUNTS}, "
                f"found {summary['class_counts']}."
            )

    encoder = LabelEncoder()
    y = encoder.fit_transform(frame[TARGET_COLUMN].astype(str).to_numpy())
    features = frame.drop(columns=TARGET_COLUMN)
    return (
        features.to_numpy(dtype=float),
        y,
        features.columns.to_numpy(),
        encoder.classes_,
        summary,
    )
