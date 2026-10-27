"""Run the core leakage study, the consensus experiment, and the combined summary.

The two experiments remain separate modules; this runner only sequences them:

1. ``core``: ``run_core_experiments.py`` (safe, leaky, no-selection, stability);
2. ``consensus``: ``run_consensus_experiment.py`` (inner-fold consensus
   selection on the same outer folds);
3. ``summary``: ``summarize_all_experiments.py`` (combined tables, figure and
   report from the saved outputs of 1 and 2).

Existing results are never overwritten. A module whose output directory holds
a completed run (``run_manifest.json``) is verified against its recorded
hashes and skipped. A directory with outputs but no manifest is treated as an
interrupted run, and the runner stops instead of writing into it. To rerun
everything, pass a new ``--output-root`` inside the repository; core figures
and LaTeX fragments then go under that root, never to the manuscript's
``figures/``.

The consensus experiment validates its baseline on, and computes its paired
differences against, the core run in the same output root, so a fresh run is
self-contained. The registered ``results/core/`` run is never modified; when a
different root is used, the summary also reports whether the fresh core fold
metrics are identical to the registered ones.

Recorded output files that are absent (patient-level predictions are not
distributed with the public repository) are listed as missing; any present
file whose content differs from its recorded hash stops the runner.
"""

import argparse
import json
import sys
from pathlib import Path

import run_consensus_experiment
import run_core_experiments
import summarize_all_experiments
from leakage_study.paths import CORE_DIR, PROJECT_ROOT, RESULTS_DIR

DEFAULT_ROOT = RESULTS_DIR
REGISTERED_CORE = CORE_DIR
MODULES = ("core", "consensus", "summary")


def module_paths(root: Path) -> dict[str, Path]:
    root = Path(root)
    return {
        "core": root / "core",
        "consensus": root / "consensus",
        "summary": root / "combined",
        "core_figures": root / "core" / "figures",
        "core_paper": root / "core" / "paper_generated",
    }


def run_state(directory: Path) -> str:
    """``complete``, ``absent`` (missing or empty) or ``partial``."""

    directory = Path(directory)
    if (directory / "run_manifest.json").exists():
        return "complete"
    if not directory.exists() or not any(directory.iterdir()):
        return "absent"
    return "partial"


def _verify(module: str, directory: Path) -> dict:
    if module == "core":
        result = summarize_all_experiments.verify_core_outputs(directory, PROJECT_ROOT)
    else:
        result = summarize_all_experiments.verify_consensus_outputs(directory)
    if result["mismatches"]:
        raise RuntimeError(
            f"Existing {module} outputs in {directory} differ from their recorded "
            f"hashes: {result['mismatches']}. They were not modified; inspect them "
            "or rerun into a new --output-root.")
    return result


def run_all(output_root=DEFAULT_ROOT, modules=MODULES, download=False,
            overwrite_summary=False) -> dict:
    root = Path(output_root).resolve()
    if root != PROJECT_ROOT and PROJECT_ROOT not in root.parents:
        # The core runner records output paths relative to the repository.
        raise ValueError("--output-root must be inside the repository.")
    paths = module_paths(root)
    report = {"output_root": str(root), "modules": {}}

    for module in ("core", "consensus"):
        if module not in modules:
            continue
        directory = paths[module]
        state = run_state(directory)
        if state == "partial":
            raise FileExistsError(
                f"{directory} contains outputs but no run_manifest.json (an "
                "interrupted or foreign run). Nothing was overwritten; move it "
                "aside or choose a new --output-root.")
        if state == "complete":
            verified = _verify(module, directory)
            report["modules"][module] = {"action": "preserved existing outputs",
                                         "verified": verified}
            print(f"[keep] {module}: {verified['checked']} files match their recorded "
                  f"hashes in {directory}; {len(verified['missing'])} recorded "
                  "files not present")
            continue

        print(f"[run ] {module} -> {directory}")
        if module == "core":
            arguments = ["--output-dir", str(directory),
                         "--figure-dir", str(paths["core_figures"]),
                         "--paper-dir", str(paths["core_paper"])]
            if download:
                arguments.append("--download")
            run_core_experiments.main(arguments)
        else:
            # The baseline is the core run of this same output root.
            if run_state(paths["core"]) != "complete":
                raise FileNotFoundError(
                    f"The consensus baseline requires a completed core run in "
                    f"{paths['core']}; run the core module first.")
            _verify("core", paths["core"])
            run_consensus_experiment.run_experiment(output_dir=directory,
                                                    core_dir=paths["core"])
        report["modules"][module] = {"action": "ran", "verified": _verify(module, directory)}

    if "summary" in modules:
        print(f"[run ] summary -> {paths['summary']}")
        report["modules"]["summary"] = summarize_all_experiments.build_summary(
            core_dir=paths["core"], consensus_dir=paths["consensus"],
            output_dir=paths["summary"], overwrite=overwrite_summary,
            project_root=PROJECT_ROOT, registered_core_dir=REGISTERED_CORE)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT,
                        help="Root holding core/, consensus/ and combined/ "
                             "(default: results/).")
    parser.add_argument("--only", choices=MODULES, action="append", default=None,
                        help="Run only the named module(s); repeatable.")
    parser.add_argument("--download", action="store_true",
                        help="Download the raw dataset if it is absent.")
    parser.add_argument("--overwrite-summary", action="store_true",
                        help="Allow replacing combined summary files whose "
                             "content changed.")
    args = parser.parse_args(argv)
    report = run_all(args.output_root, tuple(args.only or MODULES), args.download,
                     args.overwrite_summary)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
