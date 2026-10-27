"""Regenerate the phase 7 descriptive analysis from saved fold results (entry point).

Implemented in ``leakage_study.analysis.phase7_*``. The bootstrap intervals
resample the 15 paired fold rows and are not inferential confidence
intervals. This module keeps the historical names importable as
``analyze_phase7_results``.
"""

import argparse
import sys
from pathlib import Path

from leakage_study.analysis.phase7_classifiers import _model_rows
from leakage_study.analysis.phase7_figures import _write_figures
from leakage_study.analysis.phase7_inputs import (
    CLASSIFIER_ORDER, DEFAULT_ID3_RESULTS, DEFAULT_ID3_SUMMARY, DEFAULT_KNN_RESULTS,
    DEFAULT_KNN_SUMMARY, FIGURES_DIR, FOLD_METRICS, METRICS, SELECTOR_ORDER,
    _canonicalize_results, _require_columns, require_file)
from leakage_study.analysis.phase7_leakage import _paired_rows
from leakage_study.analysis.phase7_manifest import _package_versions, write_manifest
from leakage_study.analysis.phase7_pipeline import (
    BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, _write_frame, run_analysis)
from leakage_study.analysis.phase7_selectors import _selector_rows
from leakage_study.analysis.phase7_stats import (
    INTERVAL_NOTE, _bootstrap_interval, _difference_summary_no_bootstrap, _metric_value)
from leakage_study.analysis.phase7_validation import (
    validate_model_results, validate_source_summary)
from leakage_study.paths import MANIFEST_FILE, PROJECT_ROOT, TABLES_DIR
from leakage_study.provenance import sha256_file

__all__ = [
    "BOOTSTRAP_RESAMPLES", "BOOTSTRAP_SEED", "CLASSIFIER_ORDER", "DEFAULT_ID3_RESULTS",
    "DEFAULT_ID3_SUMMARY", "DEFAULT_KNN_RESULTS", "DEFAULT_KNN_SUMMARY", "FIGURES_DIR",
    "FOLD_METRICS", "INTERVAL_NOTE", "MANIFEST_FILE", "METRICS", "PROJECT_ROOT",
    "SELECTOR_ORDER", "TABLES_DIR", "_bootstrap_interval", "_canonicalize_results",
    "_difference_summary_no_bootstrap", "_metric_value", "_model_rows",
    "_package_versions", "_paired_rows", "_require_columns", "_selector_rows",
    "_write_figures", "_write_frame", "main", "parse_args", "require_file",
    "run_analysis", "sha256_file", "validate_model_results", "validate_source_summary",
    "write_manifest",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate descriptive Phase 7 analysis artifacts."
    )
    parser.add_argument("--id3-results", type=Path, default=DEFAULT_ID3_RESULTS)
    parser.add_argument("--id3-summary", type=Path, default=DEFAULT_ID3_SUMMARY)
    parser.add_argument("--knn-results", type=Path, default=DEFAULT_KNN_RESULTS)
    parser.add_argument("--knn-summary", type=Path, default=DEFAULT_KNN_SUMMARY)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_FILE)
    parser.add_argument("--output-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=PROJECT_ROOT / "results" / "tables" / "phase7_reproducibility_manifest.json",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing Phase 7 tables and figures.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    generated = run_analysis(
        id3_results=args.id3_results,
        id3_summary=args.id3_summary,
        knn_results=args.knn_results,
        knn_summary=args.knn_summary,
        output_dir=args.output_dir,
        figure_dir=args.figure_dir,
        manifest_file=args.manifest,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        overwrite=args.overwrite,
    )
    manifest_outputs = generated["tables"] + generated["figures"]
    write_manifest(
        args.manifest_output,
        [sys.executable, *sys.argv],
        generated["inputs"],
        manifest_outputs,
        args.bootstrap_seed,
        args.bootstrap_resamples,
    )
    print("Generated Phase 7 tables:")
    for path in generated["tables"]:
        print(f"  {path}")
    print("Generated Phase 7 figures:")
    for path in generated["figures"]:
        print(f"  {path}")
    print(f"Reproducibility manifest: {args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
