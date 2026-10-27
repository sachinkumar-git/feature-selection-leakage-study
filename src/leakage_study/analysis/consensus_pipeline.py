"""Tables and figures for the consensus feature-selection experiment.

All values are computed from the saved fold-level outputs in
``results/consensus`` and the read-only core baseline in ``results/core``:

* ``consensus_performance_summary.csv``: per condition, fold-level mean/SD of
  Macro-F1 and balanced accuracy over the 15 outer folds, pooled out-of-fold
  means, feature-count summaries, and the number of empty-set fallbacks.
* ``consensus_paired_differences.csv``: per-fold paired differences against
  the standard leakage-safe top-50 baseline with the Nadeau-Bengio corrected
  resampled t statistic (as in the core analysis) and Holm adjustment within
  each pre-specified family (primary, sensitivity, reference_standard_topk).
  The correction is a heuristic for the dependence between repeated-CV folds,
  so p-values and intervals are approximate.
* ``consensus_stability_outer.csv``: stability of the 15 final feature sets
  of each condition (Nogueira estimate with nominal interval, Jaccard, and
  Kuncheva only where all sets have equal size).
* ``consensus_stability_inner.csv``: stability of the 5 inner top-k sets
  within each outer fold, averaged over folds (base-selector variability).
"""

import json
from pathlib import Path

import pandas as pd

from leakage_study.analysis.consensus_figures import _curve_plot, plot_primary_differences
from leakage_study.analysis.consensus_inputs import (
    CONDITION_KEYS, load_baseline, load_outputs, validate_outputs)
from leakage_study.analysis.consensus_stability import inner_stability, outer_stability
from leakage_study.analysis.consensus_tables import paired_differences, performance_summary
from leakage_study.paths import (
    CONSENSUS_CONFIG_FILE, CONSENSUS_DIR, CORE_DIR, MANIFEST_FILE, PROCESSED_FILE)

OUTPUT_DIR = CONSENSUS_DIR
CONFIG_FILE = CONSENSUS_CONFIG_FILE


def run_analysis(output_dir=OUTPUT_DIR, config=None, core_dir=CORE_DIR,
                 manifest_file=MANIFEST_FILE,
                 universe=None):
    output_dir = Path(output_dir)
    if config is None:
        config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    outputs = load_outputs(output_dir)
    validate_outputs(outputs, config, manifest_file)
    if universe is None:
        universe = pd.read_csv(PROCESSED_FILE, nrows=0).drop(
            columns="target").columns.tolist()
    results = outputs["fold_results"]
    baseline = load_baseline(core_dir)

    summary = performance_summary(results, outputs["predictions"], config)
    differences = paired_differences(results, baseline, config)
    stability = outer_stability(outputs["selected_sets"], universe)
    stability_inner = inner_stability(outputs["inner_selected_sets"], universe)
    # Stability depends only on the selection space, so ID3 and k-NN rows
    # describe the unscaled and standardized pipelines respectively.
    summary = summary.merge(
        stability[CONDITION_KEYS + ["nogueira", "jaccard_mean"]],
        on=CONDITION_KEYS, how="left")

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": output_dir / "consensus_performance_summary.csv",
        "differences": output_dir / "consensus_paired_differences.csv",
        "stability_outer": output_dir / "consensus_stability_outer.csv",
        "stability_inner": output_dir / "consensus_stability_inner.csv",
        "fig_f1": figure_dir / "consensus_macro_f1_vs_features.png",
        "fig_ba": figure_dir / "consensus_balanced_accuracy_vs_features.png",
        "fig_stability": figure_dir / "consensus_stability_vs_features.png",
        "fig_f1_stability": figure_dir / "consensus_macro_f1_vs_stability.png",
        "fig_primary": figure_dir / "consensus_primary_paired_differences.png",
    }
    for key, frame in (("summary", summary), ("differences", differences),
                       ("stability_outer", stability),
                       ("stability_inner", stability_inner)):
        frame.to_csv(paths[key], index=False, lineterminator="\n")
    _curve_plot(summary, "macro_f1_mean", "Mean outer-fold Macro-F1",
                paths["fig_f1"], config)
    _curve_plot(summary, "balanced_accuracy_mean", "Mean outer-fold balanced accuracy",
                paths["fig_ba"], config)
    _curve_plot(summary, "nogueira", "Nogueira stability (15 outer sets)",
                paths["fig_stability"], config)
    _curve_plot(summary, "macro_f1_mean", "Mean outer-fold Macro-F1",
                paths["fig_f1_stability"], config, x_column="nogueira")
    plot_primary_differences(results, baseline, config, paths["fig_primary"])
    return paths
