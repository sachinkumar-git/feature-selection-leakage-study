"""Per-fold scores of the no-selection, safe, leaky and consensus conditions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from leakage_study.analysis.combined_inputs import _primary_mask  # noqa: E402
from leakage_study.analysis.combined_tables import (  # noqa: E402
    CLASSIFIERS, CONDITION_LABELS, SELECTORS)
from leakage_study.analysis.core_figures import COLORS, _style  # noqa: E402
from leakage_study.analysis.core_inputs import METRICS  # noqa: E402

# Reference categorical slot 3 for the consensus condition; the other
# condition colors come from the core analysis.
CONDITION_COLORS = {**COLORS, "consensus": "#1baf7a"}


def plot_combined(inputs: dict, path: Path) -> None:
    """Per-fold scores of the four conditions with their means."""

    core, cons = inputs["core"], inputs["consensus"]
    config = cons["run_manifest"]["consensus_config"]
    folds = core["core_fold_results"]
    consensus = cons["consensus_fold_results"]
    consensus = consensus[_primary_mask(consensus, config)]
    conditions = ("baseline", "safe", "leaky", "consensus")
    groups = [(c, s) for c in CLASSIFIERS for s in SELECTORS]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    rng = np.random.default_rng(3)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for g, (classifier, selector) in enumerate(groups):
            for c, condition in enumerate(conditions):
                if condition == "baseline":
                    mask = (folds["classifier"] == classifier) & (folds["condition"] == "baseline")
                    values = folds.loc[mask, metric].to_numpy()
                elif condition == "consensus":
                    mask = ((consensus["classifier"] == classifier)
                            & (consensus["selector"] == selector))
                    values = consensus.loc[mask, metric].to_numpy()
                else:
                    mask = ((folds["classifier"] == classifier)
                            & (folds["selector"] == selector)
                            & (folds["condition"] == condition))
                    values = folds.loc[mask, metric].to_numpy()
                x = g * 1.25 + c * 0.24
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(values)), values, s=8,
                           color=CONDITION_COLORS[condition], alpha=0.4, linewidths=0)
                ax.plot([x - 0.09, x + 0.09], [values.mean()] * 2,
                        color=CONDITION_COLORS[condition], linewidth=2.2,
                        solid_capstyle="round")
        ax.set_xticks([g * 1.25 + 0.36 for g in range(len(groups))])
        ax.set_xticklabels([f"{c}\n{s}" for c, s in groups], fontsize=7.5)
        ax.set_title(title, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("Outer-fold score (15 shared folds)", fontsize=8.5)
    handles = [plt.Line2D([], [], color=CONDITION_COLORS[c], marker="o", linewidth=2,
                          markersize=4, label=CONDITION_LABELS[c]) for c in conditions]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
