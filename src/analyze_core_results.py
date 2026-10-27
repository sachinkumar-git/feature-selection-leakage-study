"""Build the core study's tables and figures from saved outputs (entry point).

Implemented in ``leakage_study.analysis.core_*``; this module keeps the
historical names importable as ``analyze_core_results``.
"""

import argparse
import json
from pathlib import Path

from leakage_study.analysis import core_pipeline
from leakage_study.analysis.core_figures import (
    COLORS, _style, plot_leakage_differences, plot_performance, plot_stability)
from leakage_study.analysis.core_inputs import (
    DEFAULT_INPUTS, EXPECTED_FOLDS, METRICS, N_TEST, SELECTOR_NAMES, _canonical,
    load_inputs, validate_results)
from leakage_study.analysis.core_latex import _f, _p, _signed, write_latex
from leakage_study.analysis.core_pipeline import run_analysis
from leakage_study.analysis.core_tables import (
    paired_contrasts, performance_summary, pooled_oof, selection_consistency)
from leakage_study.paths import CORE_DIR, FIGURES_DIR, PROJECT_ROOT
from leakage_study.statistics import N_TRAIN, corrected_resampled_t, holm

__all__ = [
    "COLORS", "CORE_DIR", "DEFAULT_INPUTS", "EXPECTED_FOLDS", "FIGURES_DIR", "METRICS",
    "N_TEST", "N_TRAIN", "PROJECT_ROOT", "SELECTOR_NAMES", "_canonical", "_f", "_p",
    "_signed", "_style", "corrected_resampled_t", "holm", "load_inputs", "main",
    "paired_contrasts", "performance_summary", "plot_leakage_differences",
    "plot_performance", "plot_stability", "pooled_oof", "run_analysis",
    "selection_consistency", "validate_results", "write_latex",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=core_pipeline.__doc__)
    for key, default in DEFAULT_INPUTS.items():
        parser.add_argument(f"--{key}-stem", type=Path, default=default)
    parser.add_argument("--output-dir", type=Path, default=CORE_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--paper-dir", type=Path, default=None,
                        help="Also write LaTeX table fragments and number macros.")
    parser.add_argument("--output-stem", default="core")
    args = parser.parse_args(argv)
    paths = run_analysis(
        inputs={key: getattr(args, f"{key}_stem") for key in DEFAULT_INPUTS},
        output_dir=args.output_dir, figure_dir=args.figure_dir,
        paper_dir=args.paper_dir, output_stem=args.output_stem)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
