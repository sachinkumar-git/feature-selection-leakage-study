"""Figures of the core study: performance, leakage differences, stability."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from leakage_study.analysis.core_inputs import METRICS  # noqa: E402

# Reference categorical slots 1-2 and a neutral for the baseline.
COLORS = {"baseline": "#8a8984", "safe": "#2a78d6", "leaky": "#eb6834"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_performance(results: pd.DataFrame, path: Path) -> None:
    groups = [("ID3", "none", "baseline")] + [
        ("ID3", s, m) for s in ("ANOVA", "MI") for m in ("safe", "leaky")
    ] + [("k-NN", "none", "baseline")] + [
        ("k-NN", s, m) for s in ("ANOVA", "MI") for m in ("safe", "leaky")
    ]
    labels = ["ID3\nall", "ID3\nANOVA", "", "ID3\nMI", "",
              "k-NN\nall", "k-NN\nANOVA", "", "k-NN\nMI", ""]
    positions = [0, 1.2, 1.6, 2.6, 3.0, 4.4, 5.6, 6.0, 7.0, 7.4]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for x, (c, s, m) in zip(positions, groups):
            values = results[(results["classifier"] == c)
                             & (results["selector"] == s)
                             & (results["condition"] == m)][metric].to_numpy()
            jitter = rng.uniform(-0.08, 0.08, len(values))
            ax.scatter(x + jitter, values, s=10, color=COLORS[m], alpha=0.45,
                       linewidths=0)
            ax.plot([x - 0.15, x + 0.15], [values.mean()] * 2,
                    color=COLORS[m], linewidth=2.2, solid_capstyle="round")
        ax.set_xticks([0, 1.4, 2.8, 4.4, 5.8, 7.2])
        ax.set_xticklabels([l for l in labels if l], fontsize=7.5)
        ax.set_title(title, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("Outer-fold score (15 folds)", fontsize=8.5)
    handles = [plt.Line2D([], [], color=COLORS[m], marker="o", linewidth=2,
                          markersize=4, label=label)
               for m, label in (("baseline", "No selection"),
                                ("safe", "Leakage-safe"),
                                ("leaky", "Deliberately leaky"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_leakage_differences(results, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    combos = [(c, s) for c in ("ID3", "k-NN") for s in ("ANOVA", "MI")]
    indexed = results.set_index(
        ["classifier", "selector", "condition", "global_fold"]
    ).sort_index()
    rng = np.random.default_rng(1)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for x, (c, s) in enumerate(combos):
            diff = (indexed.loc[(c, s, "leaky"), metric].to_numpy()
                    - indexed.loc[(c, s, "safe"), metric].to_numpy())
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(diff)), diff, s=10,
                       color=COLORS["leaky"], alpha=0.5, linewidths=0)
            ax.plot([x - 0.2, x + 0.2], [diff.mean()] * 2, color="#0b0b0b",
                    linewidth=2, solid_capstyle="round")
        ax.axhline(0, color="#52514e", linewidth=0.8)
        ax.set_xticks(range(len(combos)))
        ax.set_xticklabels([f"{c}\n{s}" for c, s in combos], fontsize=7.5)
        ax.set_title(f"{title}: leaky - safe", fontsize=9)
        _style(ax)
    axes[0].set_ylabel("Paired fold difference", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_stability(pairs: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    protocols = [("shared_3x5_k50", "CV 3x5\nk=50"),
                 ("subsample_20x75_k100", "Sub 20x75%\nk=100")]
    for ax, measure, title in ((axes[0], "jaccard", "Jaccard similarity"),
                               (axes[1], "kuncheva", "Kuncheva index")):
        data, ticks = [], []
        for protocol, plabel in protocols:
            for selector in ("ANOVA", "MI"):
                data.append(pairs[(pairs["protocol"] == protocol)
                                  & (pairs["selector"] == selector)][measure])
                ticks.append(f"{selector}\n{plabel}")
        box = ax.boxplot(data, widths=0.5, patch_artist=True,
                         medianprops={"color": "#0b0b0b", "linewidth": 1.5})
        for patch, color in zip(box["boxes"], ["#2a78d6", "#1baf7a"] * 2):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(ticks, fontsize=7)
        ax.set_title(f"Pairwise {title}", fontsize=9)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
