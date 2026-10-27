"""Phase 7 figures: leakage effect, classifier difference and selection stability.

Bars are means of paired fold differences; error bars are the descriptive
percentile bootstrap intervals stored with the phase 7 tables.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from leakage_study.analysis.phase7_inputs import FIGURES_DIR  # noqa: E402
from leakage_study.analysis.phase7_plot_inputs import (  # noqa: E402
    EXPECTED_CLASSIFIERS, EXPECTED_METRICS, EXPECTED_SELECTORS, load_feature_stability,
    load_phase7_model_results, load_phase7_paired_results, summarize_leakage,
    summarize_model_comparison)


def _save_figure(figure: plt.Figure, path: Path, overwrite: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Figure already exists: {path}. Use --overwrite to replace it.")
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return path


def _plot_interval_bars(axis, labels, values, lows, highs, color) -> None:
    errors = np.vstack([values - lows, highs - values])
    if np.any(errors < -1e-12):
        raise ValueError("An interval does not contain its plotted mean.")
    axis.bar(np.arange(len(labels)), values, yerr=np.maximum(errors, 0), capsize=4,
             color=color, edgecolor="black", linewidth=0.6)
    axis.set_xticks(np.arange(len(labels)), labels)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.grid(axis="y", alpha=0.25)


def _finish(figure, title, note, path, overwrite, top=0.94) -> Path:
    """Add the optional title and the footnote, lay out, and save."""

    if title:
        figure.suptitle(title, fontsize=13)
    figure.text(0.5, 0.01, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.06, 1, top))
    return _save_figure(figure, path, overwrite)


def plot_leakage_comparison(frame: pd.DataFrame, output_dir: Path = FIGURES_DIR,
                            overwrite: bool = False) -> Path:
    """Plot descriptive leaky-minus-safe effects for the shared protocol."""

    summary = summarize_leakage(frame)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for axis, metric in zip(axes, EXPECTED_METRICS):
        selected = summary[summary["metric"] == metric]
        selected = selected.set_index(["classifier", "selector"]).loc[
            [(classifier, selector) for classifier in EXPECTED_CLASSIFIERS
             for selector in EXPECTED_SELECTORS]].reset_index()
        metric_labels = [f"{row.classifier}\n{row.selector}" for row in selected.itertuples()]
        _plot_interval_bars(axis, metric_labels, selected["mean_difference"].to_numpy(),
                            selected["interval_low"].to_numpy(),
                            selected["interval_high"].to_numpy(), "#c44e52")
        axis.set_title(metric)
        axis.set_xlabel("Classifier and selector")
        axis.set_ylabel("Leaky minus safe score")
    return _finish(
        figure, "Feature-selection leakage effect under the shared 3×5 protocol",
        "Bars are mean paired differences across 15 folds; error bars are "
        "descriptive percentile bootstrap intervals, not inferential CIs.",
        output_dir / "leakage_comparison.png", overwrite)


def plot_model_comparison(frame: pd.DataFrame, output_dir: Path = FIGURES_DIR,
                          overwrite: bool = False) -> Path:
    """Plot safe k-NN-minus-ID3 differences under the shared protocol."""

    summary = summarize_model_comparison(frame)
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 4.8), sharey=True)
    for axis, metric in zip(axes, EXPECTED_METRICS):
        selected = summary[summary["metric"] == metric].set_index(
            "selector").loc[EXPECTED_SELECTORS].reset_index()
        _plot_interval_bars(axis, EXPECTED_SELECTORS, selected["mean_difference"].to_numpy(),
                            selected["interval_low"].to_numpy(),
                            selected["interval_high"].to_numpy(), "#4c72b0")
        axis.set_title(metric)
        axis.set_xlabel("Feature selector")
        axis.set_ylabel("Safe k-NN minus safe ID3")
    return _finish(
        figure, "Safe-condition classifier differences under the shared 3×5 protocol",
        "Positive values favor k-NN; intervals are descriptive percentile "
        "bootstrap summaries over paired folds.",
        output_dir / "model_comparison.png", overwrite)


def plot_feature_stability(frame: pd.DataFrame, output_dir: Path = FIGURES_DIR,
                           overwrite: bool = False) -> Path:
    """Plot mean pairwise Jaccard stability for each selector."""

    selected = frame.set_index("selector").loc[["anova", "mutual_information"]].reset_index()
    figure, axis = plt.subplots(figsize=(6.5, 4.8))
    axis.bar(["ANOVA", "Mutual information"], selected["mean_jaccard"],
             yerr=selected["std_jaccard"], capsize=4, color="#55a868",
             edgecolor="black", linewidth=0.6)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean pairwise Jaccard similarity")
    axis.set_xlabel("Feature selector")
    axis.set_title("Feature-selection stability")
    axis.grid(axis="y", alpha=0.25)
    return _finish(
        figure, None,
        "Bars show mean Jaccard similarity; error bars show the reported "
        "standard deviation across feature-set pairs.",
        output_dir / "feature_stability.png", overwrite, top=0.96)


def plot_all(output_dir: Path = FIGURES_DIR, overwrite: bool = False) -> list[Path]:
    """Validate source tables and create all supported figures."""

    paired = load_phase7_paired_results()
    model = load_phase7_model_results()
    stability = load_feature_stability()
    return [
        plot_leakage_comparison(paired, output_dir, overwrite),
        plot_model_comparison(model, output_dir, overwrite),
        plot_feature_stability(stability, output_dir, overwrite),
    ]
