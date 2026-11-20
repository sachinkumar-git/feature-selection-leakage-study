"""Build demo/data.js from the committed result CSVs.

The demo UI is a static page that must open straight from disk (file://),
so it cannot fetch CSVs at runtime. This script turns the published results
into one JavaScript file. It uses only the standard library.

Usage (from the repository root):
    python demo/build_data.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "data.js"

# Outer folds are 3-fold CV on n = 72, so n_test / n_train = 24 / 48.
TEST_TRAIN_RATIO = 24 / 48


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def r3(x: float) -> float:
    return round(float(x), 4)


def t_two_sided_p(t: float, df: int) -> float:
    """Two-sided Student-t p-value via Simpson integration of the pdf."""
    t = abs(t)
    if t == 0:
        return 1.0
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))

    def pdf(x: float) -> float:
        return c * (1 + x * x / df) ** (-(df + 1) / 2)

    steps = 2000
    h = t / steps
    total = pdf(0) + pdf(t)
    for i in range(1, steps):
        total += (4 if i % 2 else 2) * pdf(i * h)
    area = total * h / 3  # integral from 0 to t
    return max(0.0, min(1.0, 1 - 2 * area))


def core() -> dict:
    folds: dict[str, list[float]] = defaultdict(lambda: [0.0] * 15)
    for row in read(RESULTS / "core" / "core_fold_results.csv"):
        key = f"{row['classifier']}|{row['selector']}|{row['condition']}"
        folds[key][int(row["global_fold"]) - 1] = r3(row["macro_f1"])

    contrasts = []
    for row in read(RESULTS / "core" / "core_paired_contrasts.csv"):
        if row["family"] != "leakage" or row["metric"] != "Macro-F1":
            continue
        mean = float(row["mean_difference"])
        sd = float(row["sd_difference"])
        n = int(row["folds"])
        naive_t = mean / (sd / math.sqrt(n)) if sd else 0.0
        contrasts.append(
            {
                "classifier": row["classifier"],
                "selector": row["selector"],
                "mean": r3(mean),
                "sd": r3(sd),
                "pos": int(row["folds_positive"]),
                "zero": int(row["folds_zero"]),
                "neg": int(row["folds_negative"]),
                "naiveT": r3(naive_t),
                "naiveP": r3(t_two_sided_p(naive_t, n - 1)),
                "correctedT": r3(row["corrected_t"]),
                "correctedP": r3(row["corrected_p"]),
                "holmP": r3(row["holm_p"]),
            }
        )

    stability = [
        {
            "selector": row["selector"],
            "jaccard": r3(row["jaccard_mean"]),
            "kuncheva": r3(row["kuncheva_mean"]),
            "ever": int(row["features_ever_selected"]),
            "always": int(row["features_in_every_set"]),
        }
        for row in read(RESULTS / "core" / "core_stability_summary.csv")
        if row["protocol"] == "shared_3x5_k50"
    ]

    sets: dict[str, list[list[str]]] = defaultdict(list)
    for row in read(RESULTS / "core" / "core_stability_selected_sets.csv"):
        if row["protocol"] == "shared_3x5_k50":
            sets[row["selector"]].append(row["selected_features"].split(";"))

    return {
        "folds": dict(folds),
        "contrasts": contrasts,
        "stability": stability,
        "selectedSets": dict(sets),
        "testTrainRatio": TEST_TRAIN_RATIO,
    }


def consensus() -> dict:
    grid = []
    for row in read(RESULTS / "consensus" / "consensus_performance_summary.csv"):
        grid.append(
            {
                "classifier": row["classifier"],
                "selector": row["selector"],
                "method": row["method"],
                "k": int(row["k"]),
                "tau": float(row["tau"]) if row["tau"] else None,
                "f1": r3(row["macro_f1_mean"]),
                "bacc": r3(row["balanced_accuracy_mean"]),
                "features": round(float(row["features_mean"]), 1),
                "nogueira": r3(row["nogueira"]),
                "primary": row["is_primary"] == "True",
                "baseline": row["is_baseline"] == "True",
            }
        )
    diffs = [
        {
            "classifier": row["classifier"],
            "selector": row["selector"],
            "mean": r3(row["mean_difference"]),
            "lo": r3(row["ci_low_bonferroni"]),
            "hi": r3(row["ci_high_bonferroni"]),
            "holmP": r3(row["holm_p"]) if row["holm_p"] else None,
            "features": round(float(row["mean_features"]), 1),
        }
        for row in read(RESULTS / "consensus" / "consensus_paired_differences.csv")
        if row["family"] == "primary" and row["metric"] == "Macro-F1"
    ]
    return {"grid": grid, "primary": diffs}


def novelty() -> list[dict]:
    rows = []
    for row in read(RESULTS / "novelty" / "novelty_summary.csv"):
        rows.append(
            {
                "dataset": row["dataset"],
                "classifier": row["classifier"],
                "experiment": row["experiment"],
                "level": row["level"],
                "n": int(float(row["n"])),
                "k": int(float(row["k"])),
                "safe": r3(row["safe_mean"]),
                "leaky": r3(row["leaky_mean"]),
                "inf": r3(row["inflation_mean"]),
                "lo": r3(row["inflation_ci_low"]),
                "hi": r3(row["inflation_ci_high"]),
            }
        )
    return rows


def main() -> None:
    data = {"core": core(), "consensus": consensus(), "novelty": novelty()}
    payload = json.dumps(data, separators=(",", ":"))
    OUT.write_text(
        "// Generated by demo/build_data.py from results/. Do not edit by hand.\n"
        f"window.STUDY = {payload};\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({len(payload):,} bytes)")


if __name__ == "__main__":
    main()
