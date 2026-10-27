"""Convert the raw Stanford CASI matrix into the processed samples x genes CSV."""

from pathlib import Path

import numpy as np
import pandas as pd

from leakage_study.paths import PROCESSED_FILE, RAW_FILE

OUTPUT_FILE = PROCESSED_FILE

# SHA-256 of the processed file written with "\n" line endings, as recorded
# in README.md (Data).
EXPECTED_PROCESSED_SHA256 = (
    "21ea525a9a66b19945d2f7d2788c9d83373eaafd4ffdafe00a3f959a6b677fce"
)


def _check(condition: bool, message: str) -> None:
    # Explicit errors, unlike ``assert``, are not removed by ``python -O``.
    if not condition:
        raise ValueError(message)


def prepare(raw_file=RAW_FILE, output_file=OUTPUT_FILE) -> pd.DataFrame:
    """Write ``gene_0001`` ... ``gene_7128`` plus ``target`` and return the frame."""

    # Read the file without treating its first row as column headers.
    raw = pd.read_csv(raw_file, header=None)

    # The first row contains the class label for each patient.
    labels = raw.iloc[0].astype(str).str.strip().to_numpy()

    # Remaining rows contain gene-expression measurements, as samples x genes.
    expression = raw.iloc[1:].apply(pd.to_numeric, errors="raise")
    X = expression.T.copy()

    # Reproducible positional names; these are not verified biological identifiers.
    X.columns = [f"gene_{i:04d}" for i in range(1, X.shape[1] + 1)]
    X["target"] = labels

    _check(X.shape[0] == 72, f"Expected 72 samples, got {X.shape[0]}")
    _check(X.shape[1] == 7129, f"Expected 7128 genes + target, got {X.shape[1]}")
    _check(X["target"].notna().all(), "Class labels contain missing values.")
    _check(set(X["target"].unique()) == {"ALL", "AML"},
           "Class labels must be exactly ALL and AML.")
    _check(not X.isna().any().any(), "The prepared matrix contains missing values.")
    _check(np.isfinite(X.drop(columns="target").to_numpy()).all(),
           "Expression values must be finite.")

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    # Fixed line endings keep the file hash identical across platforms.
    X.to_csv(output_file, index=False, lineterminator="\n")
    return X


def main() -> None:
    X = prepare()

    print("=" * 55)
    print("LEUKEMIA DATASET PREPARED")
    print("=" * 55)
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Samples: {X.shape[0]}")
    print(f"Genes: {X.shape[1] - 1}")
    print("\nClass distribution:")
    print(X["target"].value_counts())
    print("\nMissing values:", X.isna().sum().sum())
    print("All expression values finite:",
          np.isfinite(X.drop(columns="target").to_numpy()).all())
    print("\nFirst five samples:")
    print(X.iloc[:5, :6].to_string(index=False))
