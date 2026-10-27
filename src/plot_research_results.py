"""Create reproducible figures from verified research result tables (entry point).

Implemented in ``leakage_study.analysis.phase7_plot_inputs`` and
``phase7_plots``; this module keeps the historical names importable as
``plot_research_results``.
"""

import argparse
from pathlib import Path

from leakage_study.analysis.phase7_inputs import FIGURES_DIR, _require_columns
from leakage_study.analysis.phase7_plot_inputs import (
    EXPECTED_CLASSIFIERS, EXPECTED_METRICS, EXPECTED_SELECTORS, FEATURE_STABILITY,
    PHASE7_MODEL, PHASE7_PAIRED, _require_no_missing, _validate_numeric,
    load_feature_stability, load_phase7_model_results, load_phase7_paired_results,
    summarize_leakage, summarize_model_comparison)
from leakage_study.analysis.phase7_plots import (
    _plot_interval_bars, _save_figure, plot_all, plot_feature_stability,
    plot_leakage_comparison, plot_model_comparison)
from leakage_study.paths import PROJECT_ROOT, TABLES_DIR

__all__ = [
    "EXPECTED_CLASSIFIERS", "EXPECTED_METRICS", "EXPECTED_SELECTORS", "FEATURE_STABILITY",
    "FIGURES_DIR", "PHASE7_MODEL", "PHASE7_PAIRED", "PROJECT_ROOT", "TABLES_DIR",
    "_plot_interval_bars", "_require_columns", "_require_no_missing", "_save_figure",
    "_validate_numeric", "load_feature_stability", "load_phase7_model_results",
    "load_phase7_paired_results", "main", "plot_all", "plot_feature_stability",
    "plot_leakage_comparison", "plot_model_comparison", "summarize_leakage",
    "summarize_model_comparison",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot supported research results without rerunning experiments.")
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR,
                        help="Directory for generated figures.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing figures with the same names.")
    args = parser.parse_args()
    for path in plot_all(args.output_dir, args.overwrite):
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
