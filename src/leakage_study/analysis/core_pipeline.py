"""Combine baseline, safe, leaky, and stability outputs into core tables.

All values are computed from saved fold-level rows and prediction files:

* ``core_performance_summary.csv``: fold-level mean/SD/min/max over the 15
  shared outer folds, plus the "pooled OOF" mean, i.e. the metric computed on
  the 72 out-of-fold predictions of each repeat, averaged over 5 repeats.
* ``core_paired_contrasts.csv``: per-fold paired differences for
  leaky-minus-safe and safe-minus-baseline contrasts. Because repeated-CV
  folds share patients, an ordinary paired t-test is anti-conservative. The
  table therefore reports the Nadeau-Bengio corrected resampled t statistic
  (variance inflated by 1/J + n_test/n_train, J = 15) with Holm adjustment
  within each contrast family. The correction is a heuristic for dependence,
  not an exact test, and the p-values are reported as approximate.
* ``core_selection_consistency.csv``: agreement between selected sets of the
  two runners and the number of distinct leaky sets.

Figures are written to ``figures/``, the assets of ``conference_paper.tex``.
LaTeX table fragments and number macros are written only when a paper
directory is given; ``tests/test_conference_paper.py`` uses them to check that
the manuscript matches the saved results.
"""

from pathlib import Path

import pandas as pd

from leakage_study.analysis.core_figures import (
    plot_leakage_differences, plot_performance, plot_stability)
from leakage_study.analysis.core_inputs import DEFAULT_INPUTS, load_inputs
from leakage_study.analysis.core_latex import write_latex
from leakage_study.analysis.core_tables import (
    paired_contrasts, performance_summary, selection_consistency)
from leakage_study.paths import CORE_DIR, FIGURES_DIR


def run_analysis(inputs=None, output_dir=CORE_DIR, figure_dir=FIGURES_DIR,
                 paper_dir=None, output_stem="core"):
    inputs = {**DEFAULT_INPUTS, **(inputs or {})}
    results, predictions = load_inputs(inputs)
    summary = performance_summary(results, predictions)
    contrasts = paired_contrasts(results)
    consistency = selection_consistency(inputs)
    stability = pd.read_csv(f"{inputs['stability']}_summary.csv")
    pairs = pd.read_csv(f"{inputs['stability']}_pairwise.csv")

    output_dir, figure_dir = Path(output_dir), Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "fold_results": output_dir / f"{output_stem}_fold_results.csv",
        "summary": output_dir / f"{output_stem}_performance_summary.csv",
        "contrasts": output_dir / f"{output_stem}_paired_contrasts.csv",
        "consistency": output_dir / f"{output_stem}_selection_consistency.csv",
        "fig_performance": figure_dir / f"{output_stem}_performance.png",
        "fig_leakage": figure_dir / f"{output_stem}_leakage_differences.png",
        "fig_stability": figure_dir / f"{output_stem}_stability.png",
    }
    results.to_csv(paths["fold_results"], index=False, lineterminator="\n")
    summary.to_csv(paths["summary"], index=False, lineterminator="\n")
    contrasts.to_csv(paths["contrasts"], index=False, lineterminator="\n")
    consistency.to_csv(paths["consistency"], index=False, lineterminator="\n")
    plot_performance(results, paths["fig_performance"])
    plot_leakage_differences(results, paths["fig_leakage"])
    plot_stability(pairs, paths["fig_stability"])
    if paper_dir is not None:
        write_latex(summary, contrasts, stability, consistency, Path(paper_dir))
    return paths
