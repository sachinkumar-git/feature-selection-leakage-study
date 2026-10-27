"""Consensus figures: performance and stability versus feature count."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from leakage_study.analysis.consensus_inputs import CLASSIFIERS, SELECTORS  # noqa: E402
from leakage_study.analysis.consensus_tables import METRICS  # noqa: E402

# Ordinal blue ramp for tau (reference palette steps 250/400/550/700),
# the core study's neutral for standard top-k, ink for the baseline.
TAU_COLORS = {0.4: "#86b6ef", 0.6: "#3987e5", 0.8: "#1c5cab", 1.0: "#0d366b"}
STANDARD_COLOR = "#8a8984"
INK = "#0b0b0b"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def _panels():
    return [(c, s) for c in CLASSIFIERS for s in SELECTORS]


def _legend(fig, config):
    handles = [plt.Line2D([], [], color=STANDARD_COLOR, marker="o", linewidth=2,
                          markersize=5, label="Standard top-k")]
    handles += [plt.Line2D([], [], color=TAU_COLORS[t], marker="o", linewidth=2,
                           markersize=5, label=f"Consensus, τ={t:.1f}")
                for t in config["tau_grid"]]
    handles += [plt.Line2D([], [], color=INK, marker="o", markerfacecolor="none",
                           linestyle="none", markersize=11, label="Baseline (top-50)"),
                plt.Line2D([], [], color=INK, marker="*", linestyle="none",
                           markersize=10, label="Primary (k=50, τ=0.6)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.01))


def _curve_plot(summary, y_column, y_label, path, config, x_column="features_mean"):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True, sharey=True)
    for ax, (classifier, selector) in zip(axes.ravel(), _panels()):
        panel = summary[(summary["classifier"] == classifier)
                        & (summary["selector"] == selector)]
        standard = panel[panel["method"] == "standard"].sort_values("k")
        ax.plot(standard[x_column], standard[y_column], color=STANDARD_COLOR,
                marker="o", markersize=5, linewidth=2)
        for tau in config["tau_grid"]:
            line = panel[(panel["method"] == "consensus")
                         & np.isclose(panel["tau"], tau)].sort_values("k")
            ax.plot(line[x_column], line[y_column], color=TAU_COLORS[tau],
                    marker="o", markersize=5, linewidth=2)
        base = panel[panel["is_baseline"]].iloc[0]
        ax.scatter(base[x_column], base[y_column], s=120, facecolors="none",
                   edgecolors=INK, linewidths=1.2, zorder=5)
        best = panel[panel["is_primary"]].iloc[0]
        ax.scatter(best[x_column], best[y_column], s=90, marker="*", color=INK,
                   zorder=6)
        if x_column == "features_mean":
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 25, 50, 100])
            ax.set_xticklabels(["5", "10", "25", "50", "100"])
        ax.set_title(f"{classifier}, {selector}", fontsize=9)
        _style(ax)
    x_label = ("Mean features used (log scale)" if x_column == "features_mean"
               else "Nogueira stability (15 outer sets)")
    for ax in axes[1]:
        ax.set_xlabel(x_label, fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(y_label, fontsize=8.5)
    _legend(fig, config)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_primary_differences(results, baseline, config, path):
    primary = config["primary"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    rng = np.random.default_rng(2)
    for ax, (metric, label) in zip(axes, METRICS.items()):
        for x, (classifier, selector) in enumerate(_panels()):
            group = results[(results["classifier"] == classifier)
                            & (results["selector"] == selector)
                            & (results["method"] == "consensus")
                            & (results["k"] == primary["k"])
                            & np.isclose(results["tau"], primary["tau"])
                            ].sort_values("global_fold")
            base = baseline.loc[(classifier, selector)].loc[group["global_fold"]]
            diff = group[metric].to_numpy() - base[metric].to_numpy()
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(diff)), diff, s=12,
                       color=TAU_COLORS[primary["tau"]], alpha=0.6, linewidths=0)
            ax.plot([x - 0.2, x + 0.2], [diff.mean()] * 2, color=INK,
                    linewidth=2, solid_capstyle="round")
        ax.axhline(0, color="#52514e", linewidth=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{c}\n{s}" for c, s in _panels()], fontsize=7.5)
        ax.set_title(f"{label}: consensus − baseline", fontsize=9)
        _style(ax)
    axes[0].set_ylabel("Paired outer-fold difference", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
