"""Regenerate the Phase 7 paired analysis from saved fold-level results.

The analysis is intentionally descriptive. The bootstrap intervals resample
the 15 paired fold rows and are not inferential confidence intervals.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from leakage_study.analysis.phase7_classifiers import _model_rows
from leakage_study.analysis.phase7_figures import _write_figures
from leakage_study.analysis.phase7_inputs import (
    DEFAULT_ID3_RESULTS, DEFAULT_ID3_SUMMARY, DEFAULT_KNN_RESULTS, DEFAULT_KNN_SUMMARY,
    FIGURES_DIR, _canonicalize_results, require_file)
from leakage_study.analysis.phase7_leakage import _paired_rows
from leakage_study.analysis.phase7_selectors import _selector_rows
from leakage_study.analysis.phase7_validation import (
    validate_model_results, validate_source_summary)
from leakage_study.paths import MANIFEST_FILE, TABLES_DIR

BOOTSTRAP_RESAMPLES = 20_000
BOOTSTRAP_SEED = 2_026_1024


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def run_analysis(
    *,
    id3_results: Path = DEFAULT_ID3_RESULTS,
    id3_summary: Path = DEFAULT_ID3_SUMMARY,
    knn_results: Path = DEFAULT_KNN_RESULTS,
    knn_summary: Path = DEFAULT_KNN_SUMMARY,
    output_dir: Path = TABLES_DIR,
    figure_dir: Path = FIGURES_DIR,
    manifest_file: Path = MANIFEST_FILE,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    overwrite: bool = False,
    manifest_path: Path | None = None,
) -> dict[str, object]:
    """Run the maintained Phase 7 analysis and return generated paths."""

    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive.")
    for path, description in (
        (id3_results, "ID3 results"),
        (id3_summary, "ID3 summary"),
        (knn_results, "corrected Phase 6 k-NN results"),
        (knn_summary, "corrected Phase 6 k-NN summary"),
        (manifest_file, "outer-fold manifest"),
    ):
        require_file(path, description)
    if "phase6_corrected" not in knn_results.name:
        raise ValueError(
            "The k-NN input must be the corrected Phase 6 file; "
            f"received {knn_results.name}."
        )

    output_paths = [
        output_dir / name
        for name in (
            "phase7_paired_differences.csv",
            "phase7_paired_differences_summary.csv",
            "phase7_model_comparison.csv",
            "phase7_model_comparison_summary.csv",
            "phase7_selector_comparison.csv",
            "phase7_selector_comparison_summary.csv",
        )
    ]
    figure_paths = [
        figure_dir / name
        for name in (
            "phase7_safe_leaky_performance.png",
            "phase7_fold_leakage_differences.png",
            "phase7_safe_classifier_differences.png",
        )
    ]
    if not overwrite:
        existing = [path for path in output_paths + figure_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing Phase 7 artifacts. "
                "Back them up and rerun with --overwrite. Existing: "
                + ", ".join(map(str, existing))
            )

    id3_raw = pd.read_csv(id3_results)
    knn_raw = pd.read_csv(knn_results)
    id3 = _canonicalize_results(id3_raw, "ID3")
    knn = _canonicalize_results(knn_raw, "k-NN")
    validate_model_results(id3, "ID3")
    validate_model_results(knn, "corrected k-NN")
    validate_source_summary(id3, pd.read_csv(id3_summary), "ID3")
    validate_source_summary(knn, pd.read_csv(knn_summary), "corrected k-NN")
    fold_columns = ["global_fold", "repeat", "fold", "n_train", "n_test"]
    id3_folds = set(map(tuple, id3[fold_columns].drop_duplicates().to_numpy()))
    knn_folds = set(map(tuple, knn[fold_columns].drop_duplicates().to_numpy()))
    if id3_folds != knn_folds:
        raise ValueError("ID3 and corrected k-NN fold metadata do not match.")

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(bootstrap_seed)
    leakage_input = pd.concat([id3, knn], ignore_index=True)
    # The three builders share one generator; their order fixes the intervals.
    leakage, leakage_summary = _paired_rows(id3, knn, rng, bootstrap_resamples)
    model, model_summary = _model_rows(id3, knn, rng, bootstrap_resamples)
    selector, selector_summary = _selector_rows(leakage_input, rng, bootstrap_resamples)
    _write_frame(leakage, output_paths[0])
    _write_frame(leakage_summary, output_paths[1])
    _write_frame(model, output_paths[2])
    _write_frame(model_summary, output_paths[3])
    _write_frame(selector, output_paths[4])
    _write_frame(selector_summary, output_paths[5])
    generated_figures = _write_figures(leakage_input, leakage, model, figure_dir)
    return {
        "tables": output_paths,
        "figures": generated_figures,
        "inputs": [id3_results, id3_summary, knn_results, knn_summary, manifest_file],
    }
