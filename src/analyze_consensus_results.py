"""Build the consensus experiment's tables and figures from saved outputs (entry point).

Implemented in ``leakage_study.analysis.consensus_*``; this module keeps the
historical names importable as ``analyze_consensus_results``.
"""

import argparse
import json
from pathlib import Path

from leakage_study.analysis import consensus_pipeline
from leakage_study.analysis.consensus_figures import (
    INK, STANDARD_COLOR, TAU_COLORS, _curve_plot, _legend, _panels, _style,
    plot_primary_differences)
from leakage_study.analysis.consensus_inputs import (
    CLASSIFIERS, CONDITION_KEYS, N_FOLDS, N_TEST, SELECTORS, load_baseline, load_outputs,
    validate_outputs)
from leakage_study.analysis.consensus_latex import latex_fragments
from leakage_study.analysis.consensus_pipeline import CONFIG_FILE, OUTPUT_DIR, run_analysis
from leakage_study.analysis.consensus_stability import _split, inner_stability, outer_stability
from leakage_study.analysis.consensus_tables import (
    METRICS, _pooled_oof, paired_differences, performance_summary)
from leakage_study.paths import CORE_DIR, PROJECT_ROOT
from leakage_study.statistics import N_TRAIN, corrected_interval

__all__ = [
    "CLASSIFIERS", "CONDITION_KEYS", "CONFIG_FILE", "CORE_DIR", "INK", "METRICS",
    "N_FOLDS", "N_TEST", "N_TRAIN", "OUTPUT_DIR", "PROJECT_ROOT", "SELECTORS",
    "STANDARD_COLOR", "TAU_COLORS", "_curve_plot", "_legend", "_panels", "_pooled_oof",
    "_split", "_style", "corrected_interval", "inner_stability", "latex_fragments",
    "load_baseline", "load_outputs", "main", "outer_stability", "paired_differences",
    "performance_summary", "plot_primary_differences", "run_analysis", "validate_outputs",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=consensus_pipeline.__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps({k: str(v) for k, v in run_analysis(args.output_dir).items()},
                     indent=2))


if __name__ == "__main__":
    main()
