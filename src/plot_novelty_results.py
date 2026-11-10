"""Figures A-C and a Markdown table file from saved novelty-sweep outputs.

Reads ``novelty_summary.csv`` from ``--input-dir`` (default results/novelty)
and writes, at 300 dpi in PNG and PDF, under ``<input-dir>/figures``:

* ``figA_signal``: safe vs leaky macro-F1 per signal level;
* ``figB_sample_size``: inflation vs n;
* ``figC_feature_count``: inflation vs k.

There is one panel per dataset, stacked for an IEEE single column (3.5 in).
Error bars are percentile-bootstrap 95% CIs across reps. Repeated-CV folds are
dependent, so the intervals are descriptive. Also writes
``novelty_summary_tables.md`` with every cell; cells whose inflation CI
contains 0 are marked with ``*``.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from leakage_study.paths import RESULTS_DIR  # noqa: E402

DATASETS = [("golub", "Golub leukemia"), ("colon", "Alon colon"),
            ("prostate", "Singh prostate")]
COLORS = {"ID3": "#0072B2", "k-NN": "#D55E00"}   # Okabe-Ito; validated CVD-safe
MARKERS = {"ID3": "o", "k-NN": "s"}
SIGNAL = [("real", "real"), ("flip10", "10% flip"), ("flip30", "30% flip"),
          ("shuffled", "shuffled")]
SIGNAL_TABLE = {"real": "real labels", "flip10": "10% flipped",
                "flip30": "30% flipped", "shuffled": "shuffled"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def _panels(height=5.4):
    fig, axes = plt.subplots(3, 1, figsize=(3.5, height), sharex=True)
    return fig, axes


def _save(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _err(sub, col):
    return np.vstack([sub[f"{col}_mean"] - sub[f"{col}_ci_low"],
                      sub[f"{col}_ci_high"] - sub[f"{col}_mean"]])


def fig_signal(s: pd.DataFrame, out_dir: Path):
    fig, axes = _panels()
    x = np.arange(len(SIGNAL))
    for ax, (ds, title) in zip(axes, DATASETS):
        for j, clf in enumerate(COLORS):
            sub = (s[(s.dataset == ds) & (s.classifier == clf) & (s.experiment == "signal")]
                   .set_index("level").loc[[lv for lv, _ in SIGNAL]].reset_index())
            off = (j - 0.5) * 0.12
            for cond, ls, face in (("safe", "-", COLORS[clf]), ("leaky", "--", "white")):
                ax.errorbar(x + off, sub[f"{cond}_mean"], yerr=_err(sub, cond), color=COLORS[clf],
                            ls=ls, marker=MARKERS[clf], ms=4.5, mfc=face, mew=1.0, capsize=2,
                            elinewidth=0.8, label=f"{clf} {cond}")
        ax.axhline(0.5, color="0.6", lw=0.7, ls=":", zorder=0)
        ax.set_ylim(0.35, 1.02)
        ax.set_ylabel("Macro-F1")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="0.9", lw=0.5)
    axes[-1].set_xticks(x, [lab for _, lab in SIGNAL])
    axes[-1].set_xlabel("Label signal (corrupted once, before CV)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(0.55, 1.0),
               frameon=False, handlelength=2.6)
    fig.tight_layout(h_pad=0.6)
    _save(fig, out_dir, "figA_signal")


def _inflation_fig(s, experiment, xvals_fn, xlabel, stem, out_dir, logx=False):
    fig, axes = _panels()
    for ax, (ds, title) in zip(axes, DATASETS):
        lo_all, hi_all = [], []
        for j, clf in enumerate(COLORS):
            sub = s[(s.dataset == ds) & (s.classifier == clf) & (s.experiment == experiment)]
            sub = sub.assign(x=xvals_fn(sub)).sort_values("x")
            x = sub.x.to_numpy(float)
            x = x * (1 + (j - 0.5) * 0.05) if logx else x + (j - 0.5) * 1.2
            ax.errorbar(x, sub.inflation_mean, yerr=_err(sub, "inflation"), color=COLORS[clf],
                        marker=MARKERS[clf], ms=4.5, capsize=2, elinewidth=0.8, label=clf)
            lo_all += list(sub.inflation_ci_low)
            hi_all += list(sub.inflation_ci_high)
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set_ylabel("Inflation\n(leaky − safe)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_ylim(min(-0.01, min(lo_all) - 0.01), max(hi_all) + 0.02)
    if logx:
        axes[-1].set_xscale("log")
        ticks = sorted(s[s.experiment == experiment].k.unique())
        axes[-1].set_xticks(ticks, [str(int(t)) for t in ticks])
        axes[-1].minorticks_off()
    axes[-1].set_xlabel(xlabel)
    axes[0].legend(loc="upper right", frameon=False)
    return fig, axes


def fig_sample_size(s, out_dir):
    fig, axes = _inflation_fig(s, "sample_size", lambda d: d.n.astype(float),
                               "Sample size n (last point per panel = full dataset)",
                               "figB_sample_size", out_dir)
    axes[-1].set_xticks([20, 30, 40, 50, 62, 72, 102])
    _save(fig, out_dir, "figB_sample_size")


def fig_feature_count(s, out_dir):
    fig, _ = _inflation_fig(s, "feature_count", lambda d: d.k.astype(float),
                            "Number of selected features k (real labels, full n)",
                            "figC_feature_count", out_dir, logx=True)
    _save(fig, out_dir, "figC_feature_count")


def fig_overview(s, out_dir):
    """Two-column (7.16 in) overview: row 1 = Fig A content, row 2 = Fig B content."""

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.7), sharey="row")
    x = np.arange(len(SIGNAL))
    for col, (ds, title) in enumerate(DATASETS):
        ax = axes[0, col]
        for j, clf in enumerate(COLORS):
            sub = (s[(s.dataset == ds) & (s.classifier == clf) & (s.experiment == "signal")]
                   .set_index("level").loc[[lv for lv, _ in SIGNAL]].reset_index())
            off = (j - 0.5) * 0.12
            for cond, ls, face in (("safe", "-", COLORS[clf]), ("leaky", "--", "white")):
                ax.errorbar(x + off, sub[f"{cond}_mean"], yerr=_err(sub, cond),
                            color=COLORS[clf], ls=ls, marker=MARKERS[clf], ms=4, mfc=face,
                            mew=1.0, capsize=1.5, elinewidth=0.7, label=f"{clf} {cond}")
        ax.axhline(0.5, color="0.6", lw=0.7, ls=":", zorder=0)
        ax.set_ylim(0.4, 1.0)
        ax.set_xticks(x, [lab for _, lab in SIGNAL])
        ax.set_title(title)
        ax.grid(axis="y", color="0.9", lw=0.5)

        ax = axes[1, col]
        for j, clf in enumerate(COLORS):
            sub = s[(s.dataset == ds) & (s.classifier == clf) & (s.experiment == "sample_size")]
            sub = sub.assign(x=sub.n.astype(float)).sort_values("x")
            ax.errorbar(sub.x + (j - 0.5) * 1.2, sub.inflation_mean, yerr=_err(sub, "inflation"),
                        color=COLORS[clf], marker=MARKERS[clf], ms=4, capsize=1.5,
                        elinewidth=0.7, label=clf)
        ax.axhline(0, color="0.4", lw=0.7)
        full = int(s[(s.dataset == ds) & (s.experiment == "sample_size")
                     & (s.level == "full")].n.iloc[0])
        ax.set_xticks([20, 30, 40, 50, full])
        ax.set_xlabel("Sample size $n$")
        ax.grid(axis="y", color="0.9", lw=0.5)
    axes[0, 0].set_ylabel("Macro-F1")
    axes[1, 0].set_ylabel("Inflation (leaky − safe)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               frameon=False, handlelength=2.6)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    _save(fig, out_dir, "fig_overview_twocolumn")


def markdown_tables(s: pd.DataFrame, path: Path):
    lines = ["# Novelty sweep: every cell", "",
             "Values are the mean across reps of the per-rep macro-F1 (15 folds each). "
             "Inflation = leaky − safe on the same folds. [lo, hi] = 95% percentile "
             "bootstrap CI across reps (descriptive; repeated-CV folds are dependent). "
             "`*` = CI contains 0.", ""]
    order = {"signal": [lv for lv, _ in SIGNAL], "sample_size": ["20", "30", "40", "50", "full"],
             "feature_count": ["10", "25", "50", "100"]}
    for exp, levels in order.items():
        lines += [f"## {exp}", "",
                  "| dataset | classifier | level | n | k | reps | safe | leaky | inflation [95% CI] |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for ds, _ in DATASETS:
            for clf in COLORS:
                sub = s[(s.dataset == ds) & (s.classifier == clf) & (s.experiment == exp)]
                for lv in levels:
                    r = sub[sub.level == lv]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    flag = " *" if r.ci_crosses_zero else ""
                    lines.append(
                        f"| {ds} | {clf} | {SIGNAL_TABLE.get(lv, lv)} | {int(r.n)} | {int(r.k)} | "
                        f"{int(r.reps)} | {r.safe_mean:.3f} | {r.leaky_mean:.3f} | "
                        f"{r.inflation_mean:+.3f} [{r.inflation_ci_low:+.3f}, "
                        f"{r.inflation_ci_high:+.3f}]{flag} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=RESULTS_DIR / "novelty")
    args = p.parse_args(argv)
    s = pd.read_csv(args.input_dir / "novelty_summary.csv", dtype={"level": str})
    s = s[s.selector == "ANOVA"]
    out = args.input_dir / "figures"
    fig_signal(s, out)
    fig_sample_size(s, out)
    fig_feature_count(s, out)
    fig_overview(s, out)
    tables = s.copy()
    check = args.input_dir / "novelty_check_summary.csv"
    markdown_tables(tables, args.input_dir / "novelty_summary_tables.md")
    if check.exists():
        c = pd.read_csv(check, dtype={"level": str})
        with (args.input_dir / "novelty_summary_tables.md").open("a", encoding="utf-8") as f:
            f.write("\n## Larger-rep checks\n\n| dataset | classifier | experiment | level | "
                    "reps | safe | leaky | inflation [95% CI] |\n|---|---|---|---|---|---|---|---|\n")
            for _, r in c.iterrows():
                f.write(f"| {r.dataset} | {r.classifier} | {r.experiment} | {r.level} | "
                        f"{int(r.reps)} | {r.safe_mean:.3f} | {r.leaky_mean:.3f} | "
                        f"{r.inflation_mean:+.3f} [{r.inflation_ci_low:+.3f}, "
                        f"{r.inflation_ci_high:+.3f}]{' *' if r.ci_crosses_zero else ''} |\n")
    print(f"Figures A-C written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
