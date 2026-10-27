"""Manuscript table and number macros for the primary consensus configuration."""

import pandas as pd


def latex_fragments(summary, differences, stability, config) -> dict[str, str]:
    """Primary-configuration table and number macros for the manuscript.

    Built from the saved summary, paired-difference and outer-stability
    tables; ``tests/test_conference_paper.py`` checks that
    ``conference_paper.tex`` contains exactly these fragments.
    """

    def signed(value):
        # Math mode so negative values get a minus sign, not a hyphen.
        return f"${value:+.3f}$"

    rows = differences[differences["family"] == "primary"].sort_values(
        ["classifier", "selector", "metric"], ascending=[True, True, False])
    lines = [r"\begin{tabular}{lllccccc}", r"\toprule",
             r"Clf. & Sel. & Metric & Feat. & Mean $\Delta$ & +/0/$-$ & "
             r"CI$_{\mathrm{Bonf}}$ & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for _, row in rows.iterrows():
        metric = "F1" if row["metric"] == "Macro-F1" else "BA"
        holm_p = "--" if pd.isna(row["holm_p"]) else f"{row['holm_p']:.3f}"
        interval = (f"$[{row['ci_low_bonferroni']:+.3f}, "
                    f"{row['ci_high_bonferroni']:+.3f}]$")
        lines.append(
            f"{row['classifier']} & {row['selector']} & {metric} & "
            f"{row['mean_features']:.1f} & {signed(row['mean_difference'])} & "
            f"{row['folds_positive']}/{row['folds_zero']}/{row['folds_negative']} & "
            f"{interval} & {holm_p} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]

    primary = config["primary"]
    outer = stability[stability["classifier"] == "ID3"].set_index("condition")
    consensus_id = f"consensus_k{primary['k']}_t{primary['tau']:.1f}"
    macros = []
    for selector in ("ANOVA", "MI"):
        selected = outer[outer["selector"] == selector]
        features = summary[(summary["selector"] == selector)
                           & summary["is_primary"]]["features_mean"].iloc[0]
        for name, value in (
                ("Feat", f"{features:.1f}"),
                ("Stab", f"{selected.loc[consensus_id, 'nogueira']:.3f}"),
                ("BaseStab", f"{selected.loc['standard_k50', 'nogueira']:.3f}"),
                ("TopTwentyFiveStab", f"{selected.loc['standard_k25', 'nogueira']:.3f}")):
            macros.append(f"\\newcommand{{\\Cons{selector}{name}}}{{{value}}}")
    macros += [
        f"\\newcommand{{\\ConsMaxDelta}}{{{signed(rows['mean_difference'].max())}}}",
        f"\\newcommand{{\\ConsLowestCI}}{{{signed(rows['ci_low_bonferroni'].min())}}}",
        f"\\newcommand{{\\ConsFallbacks}}"
        f"{{{int(summary.loc[summary['method'] == 'consensus', 'fallback_folds'].sum())}}}",
    ]
    return {"table": "\n".join(lines), "macros": "\n".join(macros)}
