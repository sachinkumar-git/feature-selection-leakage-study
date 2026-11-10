"""Run the novelty sweeps (signal, sample size, feature count) on all datasets.

Writes to ``--output-dir`` (default ``results/novelty``):

* ``novelty_fold_results.csv``: one row per cell and outer fold;
* ``novelty_rep_results.csv``: fold means per rep (the unit of the summary);
* ``novelty_summary.csv``: mean, SD and percentile-bootstrap CI across reps;
* ``run_manifest.json``: config, data hashes, versions, runtime.

The script refuses to write into a non-empty directory. Shuffled-label safe
macro-F1 must fall inside ``chance_band`` for every dataset and classifier.
If any does not, the outputs are kept for inspection, a STOP message is
printed and the exit code is 2.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

import plot_novelty_results

from leakage_study.experiments import novelty
from leakage_study.paths import PROJECT_ROOT, RESULTS_DIR
from leakage_study.provenance import git, package_versions, sha256_file

DEFAULT_DIR = RESULTS_DIR / "novelty"


def _run(cell, data, cfg):
    dataset, classifier, selector, experiment, level, rep = cell
    X, y = data[dataset]
    return novelty.run_cell(X, y, dataset, classifier, selector, experiment, level, rep, cfg)


def chance_check(summary: pd.DataFrame, band) -> pd.DataFrame:
    s = summary[(summary.experiment == "signal") & (summary.level == "shuffled")].copy()
    s["in_band"] = s.safe_mean.between(*band)
    return s[["dataset", "classifier", "selector", "safe_mean", "leaky_mean",
              "inflation_mean", "in_band"]]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reps", type=int, default=None, help="Outer reps (default: config 'reps').")
    p.add_argument("--quick", action="store_true", help="Use config 'quick_reps'.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args(argv)

    cfg = novelty.load_config()
    reps = args.reps or (cfg["quick_reps"] if args.quick else cfg["reps"])
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        print(f"Refusing to write into non-empty {out}.")
        return 1
    out.mkdir(parents=True, exist_ok=True)

    datasets = args.datasets or cfg["datasets"]
    data = {d: novelty.load_dataset(d) for d in datasets}
    for d, (X, y) in data.items():
        print(f"{d}: X={X.shape} label0={int((y == 0).sum())} label1={int((y == 1).sum())}")
    cells = novelty.cell_list(cfg, reps, datasets)
    # Larger-rep checks of selected cells: reps beyond the main run only.
    extra = [(c["dataset"], c["classifier"], c["selector"], c["experiment"], c["level"], r)
             for c in cfg.get("extra_checks", []) if c["dataset"] in datasets
             for r in range(reps, c["reps"])]
    print(f"{len(cells)} cells + {len(extra)} check cells x "
          f"{cfg['outer_splits'] * cfg['outer_repeats']} folds, reps={reps}")

    start = time.perf_counter()
    results = Parallel(n_jobs=args.n_jobs, batch_size=1)(
        delayed(_run)(cell, data, cfg) for cell in cells + extra)
    elapsed = time.perf_counter() - start

    all_folds = pd.DataFrame([row for rows in results for row in rows])
    folds = all_folds[all_folds.rep < reps].reset_index(drop=True)
    if extra:
        keys = ["dataset", "classifier", "selector", "experiment", "level"]
        wanted = pd.DataFrame([dict(zip(keys, c[:5])) for c in extra]).drop_duplicates()
        check_reps = novelty.rep_table(all_folds.merge(wanted, on=keys))
        check_reps.to_csv(out / "novelty_check_rep_results.csv", index=False,
                          lineterminator="\n")
        novelty.summary_table(check_reps, cfg).to_csv(
            out / "novelty_check_summary.csv", index=False, lineterminator="\n")
    rep_frame = novelty.rep_table(folds)
    summary = novelty.summary_table(rep_frame, cfg)
    folds.to_csv(out / "novelty_fold_results.csv", index=False, lineterminator="\n")
    rep_frame.to_csv(out / "novelty_rep_results.csv", index=False, lineterminator="\n")
    summary.to_csv(out / "novelty_summary.csv", index=False, lineterminator="\n")

    # Fold integrity: every cell has the full fold set, safe/leaky on each row.
    per_cell = folds.groupby(["dataset", "classifier", "selector", "experiment",
                              "level", "rep"]).global_fold.nunique()
    n_folds = cfg["outer_splits"] * cfg["outer_repeats"]
    assert (per_cell == n_folds).all(), "Some cell is missing folds."

    check = chance_check(summary, cfg["chance_band"])
    manifest = {
        "reps": reps, "cells": len(cells), "folds_per_cell": n_folds,
        "runtime_seconds": round(elapsed, 1), "config": cfg,
        "dataset_sha256": {d: sha256_file(novelty.DATASET_FILES[d]) for d in datasets},
        "git_revision": git("rev-parse", "HEAD"),
        "packages": package_versions(["numpy", "pandas", "scikit-learn", "joblib",
                                      "matplotlib"]),
        "chance_check_passed": bool(check.in_band.all()),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8")

    print(f"Runtime {elapsed:.0f}s. Fold integrity OK ({n_folds} folds/cell). "
          f"Wrote {out.relative_to(PROJECT_ROOT)}")
    print("\nShuffled-label sanity check (band "
          f"{cfg['chance_band']}):\n{check.round(3).to_string(index=False)}")
    if not check.in_band.all():
        print("\nSTOP: safe macro-F1 under shuffled labels is outside the chance band.")
        return 2
    plot_novelty_results.main(["--input-dir", str(out)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
