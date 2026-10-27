"""Combined summary of the core leakage study and the consensus experiment (entry point).

Implemented in ``leakage_study.analysis.combined_*``; this module keeps the
historical names importable as ``summarize_all_experiments``.
"""

import argparse
import json
from pathlib import Path

from leakage_study.analysis import combined_pipeline
from leakage_study.analysis.combined_figure import CONDITION_COLORS, plot_combined
from leakage_study.analysis.combined_inputs import (
    CONSENSUS_INPUTS, CORE_INPUTS, _primary_mask, load_inputs)
from leakage_study.analysis.combined_integrity import (
    _check, _relative, consistency_checks, registered_baseline_check,
    verify_consensus_outputs, verify_core_outputs)
from leakage_study.analysis.combined_pipeline import _publish, build_summary, generator_hash
from leakage_study.analysis.combined_report import _fmt, _p, _revision, write_report
from leakage_study.analysis.combined_tables import (
    CLASSIFIERS, CONDITION_LABELS, N_FEATURES_TOTAL, SELECTORS, combined_contrasts,
    combined_performance)
from leakage_study.paths import COMBINED_DIR, CONSENSUS_DIR, CORE_DIR, PROJECT_ROOT
from leakage_study.provenance import normalized_hash

__all__ = [
    "CLASSIFIERS", "COMBINED_DIR", "CONDITION_COLORS", "CONDITION_LABELS",
    "CONSENSUS_DIR", "CONSENSUS_INPUTS", "CORE_DIR", "CORE_INPUTS", "N_FEATURES_TOTAL",
    "PROJECT_ROOT", "SELECTORS", "_check", "_fmt", "_p", "_primary_mask", "_publish",
    "_relative", "_revision", "build_summary", "combined_contrasts",
    "combined_performance", "consistency_checks", "generator_hash", "load_inputs", "main",
    "normalized_hash", "plot_combined", "registered_baseline_check",
    "verify_consensus_outputs", "verify_core_outputs", "write_report",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=combined_pipeline.__doc__)
    parser.add_argument("--core-dir", type=Path, default=CORE_DIR)
    parser.add_argument("--consensus-dir", type=Path, default=CONSENSUS_DIR)
    parser.add_argument("--output-dir", type=Path, default=COMBINED_DIR)
    parser.add_argument("--overwrite-summary", action="store_true")
    args = parser.parse_args(argv)
    result = build_summary(args.core_dir, args.consensus_dir, args.output_dir,
                           args.overwrite_summary)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
