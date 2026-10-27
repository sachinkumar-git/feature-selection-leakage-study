"""Phase 7 figures: safe/leaky performance and fold-level differences."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from leakage_study.analysis.phase7_inputs import SELECTOR_ORDER  # noqa: E402


def _write_figures(
    results: pd.DataFrame,
    leakage: pd.DataFrame,
    model: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    safe_leaky = results.groupby(
        ["classifier", "selector", "selection_mode"], sort=False
    )[["macro_f1", "balanced_accuracy"]].mean().reset_index()
    labels = [
        f"{row.classifier}\n{row.selector}"
        for row in safe_leaky[
            ["classifier", "selector"]
        ].drop_duplicates().itertuples()
    ]
    x = np.arange(len(labels))
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, column, title in zip(
        axes,
        ["macro_f1", "balanced_accuracy"],
        ["Macro-F1", "Balanced accuracy"],
    ):
        for offset, mode in enumerate(["safe", "leaky"]):
            values = []
            for classifier, selector in [
                ("ID3", "ANOVA"),
                ("ID3", "MI"),
                ("k-NN", "ANOVA"),
                ("k-NN", "MI"),
            ]:
                values.append(
                    safe_leaky[
                        (safe_leaky.classifier == classifier)
                        & (safe_leaky.selector == selector)
                        & (safe_leaky.selection_mode == mode)
                    ][column].iloc[0]
                )
            axis.bar(x + (offset - 0.5) * width, values, width, label=mode)
        axis.set_title(title)
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("Mean test-fold score")
        axis.set_xticks(x, labels)
        axis.legend()
    path = output_dir / "phase7_safe_leaky_performance.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)

    fig, axis = plt.subplots(figsize=(12, 5), constrained_layout=True)
    for index, (classifier, selector) in enumerate(
        [
            ("ID3", "ANOVA"),
            ("ID3", "MI"),
            ("k-NN", "ANOVA"),
            ("k-NN", "MI"),
        ]
    ):
        subset = leakage[
            (leakage.classifier == classifier)
            & (leakage.selector == selector)
            & (leakage.metric == "Macro-F1")
        ].sort_values("global_fold")
        axis.plot(
            subset.global_fold,
            subset.leaky_minus_safe,
            marker="o",
            linewidth=1,
            label=f"{classifier} + {selector}",
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_title("Fold-level leakage differences (leaky minus safe)")
    axis.set_xlabel("Shared outer fold")
    axis.set_ylabel("Macro-F1 difference")
    axis.legend(ncol=2)
    path = output_dir / "phase7_fold_leakage_differences.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    model_macro = model[model.metric == "Macro-F1"]
    for index, selector in enumerate(SELECTOR_ORDER):
        subset = model_macro[model_macro.selector == selector].sort_values(
            "global_fold"
        )
        axis.plot(
            subset.global_fold,
            subset.knn_minus_id3,
            marker="o",
            linewidth=1,
            label=selector,
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_title("Safe-condition classifier differences (k-NN minus ID3)")
    axis.set_xlabel("Shared outer fold")
    axis.set_ylabel("Macro-F1 difference")
    axis.legend()
    path = output_dir / "phase7_safe_classifier_differences.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)
    return paths
