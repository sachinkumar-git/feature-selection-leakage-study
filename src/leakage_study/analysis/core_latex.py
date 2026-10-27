"""LaTeX tables and number macros of the core study.

Written only on request (``--paper-dir``); the manuscript consistency test
regenerates them from the saved results and compares them with the paper.
"""

from pathlib import Path

import numpy as np


def _f(value, digits=3):
    return f"{value:.{digits}f}"


def _signed(value, digits=3):
    return f"{value:+.{digits}f}"


def _p(value):
    if np.isnan(value):
        return "--"
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def write_latex(summary, contrasts, stability, consistency, path_dir: Path) -> None:
    path_dir.mkdir(parents=True, exist_ok=True)
    label = {"baseline": "None (all 7,128)", "safe": "Safe", "leaky": "Leaky"}

    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Clf. & Selection & \multicolumn{2}{c}{Macro-F1} & "
             r"\multicolumn{2}{c}{Bal. acc.} \\",
             r" & & Mean (SD) & OOF & Mean (SD) & OOF \\", r"\midrule"]
    for _, row in summary.iterrows():
        sel = label[row["condition"]] if row["selector"] == "none" else (
            f"{row['selector']}, {label[row['condition']].lower()}")
        lines.append(
            f"{row['classifier']} & {sel} & "
            f"{_f(row['macro_f1_mean'])} ({_f(row['macro_f1_std'])}) & "
            f"{_f(row['macro_f1_pooled_oof_mean'])} & "
            f"{_f(row['balanced_accuracy_mean'])} "
            f"({_f(row['balanced_accuracy_std'])}) & "
            f"{_f(row['balanced_accuracy_pooled_oof_mean'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (path_dir / "table_performance.tex").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")

    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Clf. & Sel. & Metric & Mean $\Delta$ & +/0/$-$ & "
             r"$t_{c}$ & $p_{c}$ & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for _, row in contrasts[contrasts["family"] == "leakage"].iterrows():
        metric = "F1" if row["metric"] == "Macro-F1" else "BA"
        t_text = "--" if np.isnan(row["corrected_t"]) else _f(row["corrected_t"], 2)
        lines.append(
            f"{row['classifier']} & {row['selector']} & {metric} & "
            f"{_signed(row['mean_difference'])} & "
            f"{row['folds_positive']}/{row['folds_zero']}/{row['folds_negative']} & "
            f"{t_text} & {_p(row['corrected_p'])} & {_p(row['holm_p'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (path_dir / "table_leakage.tex").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8")

    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Protocol & Sel. & Pairs & Jaccard & Kuncheva & In all sets \\",
             r"\midrule"]
    names = {"shared_3x5_k50": "CV 3$\\times$5, $k$=50",
             "subsample_20x75_k100": "20$\\times$75\\%, $k$=100"}
    for _, row in stability.iterrows():
        lines.append(
            f"{names[row['protocol']]} & {row['selector']} & {row['pairs']} & "
            f"{_f(row['jaccard_mean'])} ({_f(row['jaccard_std'])}) & "
            f"{_f(row['kuncheva_mean'])} ({_f(row['kuncheva_std'])}) & "
            f"{row['features_in_every_set']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (path_dir / "table_stability.tex").write_text("\n".join(lines) + "\n",
                                                  encoding="utf-8")

    # Number macros used in the running text, e.g. \LeakIDTHREEMIfone.
    macros = []
    token = {"ID3": "IDTHREE", "k-NN": "KNN", "ANOVA": "ANOVA", "MI": "MI",
             "Macro-F1": "fone", "Balanced accuracy": "ba"}
    for _, row in contrasts.iterrows():
        prefix = "Leak" if row["family"] == "leakage" else "Sel"
        name = (prefix + token[row["classifier"]] + token[row["selector"]]
                + token[row["metric"]])
        macros.append(f"\\newcommand{{\\{name}}}{{{_signed(row['mean_difference'])}}}")
        macros.append(f"\\newcommand{{\\{name}Pos}}{{{row['folds_positive']}}}")
        macros.append(f"\\newcommand{{\\{name}Neg}}{{{row['folds_negative']}}}")
        macros.append(f"\\newcommand{{\\{name}Holm}}{{{_p(row['holm_p'])}}}")
    for _, row in summary.iterrows():
        name = ("Perf" + token[row["classifier"]]
                + {"none": "NONE", "ANOVA": "ANOVA", "MI": "MI"}[row["selector"]]
                + row["condition"].upper())
        macros.append(f"\\newcommand{{\\{name}fone}}{{{_f(row['macro_f1_mean'])}}}")
        macros.append(f"\\newcommand{{\\{name}ba}}{{{_f(row['balanced_accuracy_mean'])}}}")
    for _, row in stability.iterrows():
        name = ("Stab" + ("CV" if row["protocol"].startswith("shared") else "SUB")
                + row["selector"])
        macros.append(f"\\newcommand{{\\{name}J}}{{{_f(row['jaccard_mean'])}}}")
        macros.append(f"\\newcommand{{\\{name}K}}{{{_f(row['kuncheva_mean'])}}}")
        macros.append(f"\\newcommand{{\\{name}All}}{{{row['features_in_every_set']}}}")
        macros.append(f"\\newcommand{{\\{name}Ever}}{{{row['features_ever_selected']}}}")
    for _, row in consistency[consistency["condition"] == "safe"].iterrows():
        name = "Overlap" + row["selector"]
        macros.append(f"\\newcommand{{\\{name}Mean}}{{{row['safe_vs_leaky_mean_shared']:.1f}}}")
        macros.append(f"\\newcommand{{\\{name}Min}}{{{int(row['safe_vs_leaky_min_shared'])}}}")
        macros.append(f"\\newcommand{{\\{name}Max}}{{{int(row['safe_vs_leaky_max_shared'])}}}")
    (path_dir / "numbers.tex").write_text(
        "% Generated by src/analyze_core_results.py; do not edit by hand.\n"
        + "\n".join(macros) + "\n", encoding="utf-8")
