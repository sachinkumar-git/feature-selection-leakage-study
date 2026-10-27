"""Saved outputs of both experiments that the combined summary reads."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from leakage_study.analysis.combined_integrity import _relative
from leakage_study.paths import CONSENSUS_DIR, CORE_DIR

CORE_INPUTS = ["core_performance_summary.csv", "core_paired_contrasts.csv",
               "core_stability_summary.csv", "core_selection_consistency.csv",
               "core_fold_results.csv", "run_manifest.json", "steps.json"]
CONSENSUS_INPUTS = ["consensus_performance_summary.csv",
                    "consensus_paired_differences.csv",
                    "consensus_stability_outer.csv",
                    "consensus_selected_sets.csv",
                    "consensus_fold_results.csv", "run_manifest.json"]


def load_inputs(core_dir=CORE_DIR, consensus_dir=CONSENSUS_DIR) -> dict:
    core_dir, consensus_dir = Path(core_dir), Path(consensus_dir)
    missing = [str(d / f) for d, files in ((core_dir, CORE_INPUTS),
                                           (consensus_dir, CONSENSUS_INPUTS))
               for f in files if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing experiment outputs: {missing}")
    read = lambda d, f: (json.loads((d / f).read_text(encoding="utf-8"))  # noqa: E731
                         if f.endswith(".json") else pd.read_csv(d / f))
    return {
        "core": {f.rsplit(".", 1)[0]: read(core_dir, f) for f in CORE_INPUTS},
        "consensus": {f.rsplit(".", 1)[0]: read(consensus_dir, f)
                      for f in CONSENSUS_INPUTS},
        "locations": {"core": _relative(core_dir), "consensus": _relative(consensus_dir)},
    }


def _primary_mask(frame: pd.DataFrame, config: dict) -> pd.Series:
    return ((frame["method"] == "consensus")
            & (frame["k"] == config["primary"]["k"])
            & np.isclose(frame["tau"], config["primary"]["tau"]))
