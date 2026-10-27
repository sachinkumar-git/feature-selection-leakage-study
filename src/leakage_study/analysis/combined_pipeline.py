"""Combined summary of the core leakage study and the consensus experiment.

The two experiments stay separate research modules with their own
configurations, statistical families, and limitations. This module only
reads their saved outputs:

* ``results/core/``: no-selection baseline, leakage-safe top-50 and
  deliberately leaky top-50 conditions (core leakage study);
* ``results/consensus/``: the pre-specified primary consensus configuration
  (k = 50, tau = 0.6) compared with the same leakage-safe top-50 baseline.

Before anything is summarized, the recorded output hashes of both runs
(``results/core/steps.json`` and ``results/consensus/run_manifest.json``) are
checked, together with cross-experiment consistency: the same processed
dataset and outer-fold manifest, and identical leakage-safe baseline metrics
in both experiments. A file that differs from its recorded hash stops the
summary; a recorded file that is absent (patient-level predictions are not
distributed with the public repository) is reported as missing.

Statistical results are copied from each experiment's own tables. Holm
adjustments were made within each experiment's families; no adjustment
across experiments is implied, and no new test is run here.

Outputs (``results/combined/``): ``combined_performance.csv``,
``combined_contrasts.csv``, ``combined_summary.md``,
``combined_inputs.json`` and ``figures/combined_performance.png``. Existing
files are never replaced with different content unless ``overwrite=True``.
"""

import filecmp
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from leakage_study.analysis.combined_figure import plot_combined
from leakage_study.analysis.combined_inputs import CONSENSUS_INPUTS, CORE_INPUTS, load_inputs
from leakage_study.analysis.combined_integrity import (
    consistency_checks, registered_baseline_check, verify_consensus_outputs,
    verify_core_outputs)
from leakage_study.analysis.combined_report import write_report
from leakage_study.analysis.combined_tables import combined_contrasts, combined_performance
from leakage_study.paths import COMBINED_DIR, CONSENSUS_DIR, CORE_DIR, PROJECT_ROOT
from leakage_study.provenance import normalized_hash

GENERATOR_MODULES = ["combined_integrity", "combined_inputs", "combined_tables",
                     "combined_figure", "combined_report", "combined_pipeline"]


def generator_hash() -> str:
    """One SHA-256 over the normalized hashes of the combined-summary modules."""

    here = Path(__file__).parent
    digests = "".join(normalized_hash(here / f"{name}.py") for name in GENERATOR_MODULES)
    return hashlib.sha256(digests.encode()).hexdigest()


def _publish(staging: Path, destination: Path, overwrite: bool) -> dict:
    """Copy staged files; refuse to replace different content silently."""

    def same(a: Path, b: Path) -> bool:
        # Text may be checked out with CRLF (core.autocrlf), so text files are
        # compared with LF-normalized content, as the recorded hashes are.
        if a.suffix == ".png":
            return filecmp.cmp(a, b, shallow=False)
        return normalized_hash(a) == normalized_hash(b)

    staged = sorted(p.relative_to(staging) for p in staging.rglob("*") if p.is_file())
    changed = [r for r in staged if (destination / r).exists()
               and not same(staging / r, destination / r)]
    if changed and not overwrite:
        raise FileExistsError(
            "Combined summary files differ from the existing ones and were not "
            f"replaced: {[str(r) for r in changed]}. Re-run with overwrite=True "
            "(--overwrite-summary) to replace them.")
    status = {}
    for relative in staged:
        target = destination / relative
        status[relative.as_posix()] = ("replaced" if relative in changed else
                                       "unchanged" if target.exists() else "created")
        if status[relative.as_posix()] != "unchanged":
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staging / relative, target)
    return status


def build_summary(core_dir=CORE_DIR, consensus_dir=CONSENSUS_DIR,
                  output_dir=COMBINED_DIR, overwrite=False,
                  project_root=PROJECT_ROOT, registered_core_dir=CORE_DIR) -> dict:
    """Verify both experiments, then write the combined outputs.

    The written files depend only on the summarized outputs, not on which
    undistributed files happen to be present, so a fresh clone rebuilds them
    identically. Integrity details are returned to the caller.
    """

    integrity = {"core": verify_core_outputs(core_dir, project_root),
                 "consensus": verify_consensus_outputs(consensus_dir)}
    for name, result in integrity.items():
        if result["mismatches"]:
            raise RuntimeError(
                f"{name} outputs differ from their recorded hashes: "
                f"{result['mismatches']}")
    inputs = load_inputs(core_dir, consensus_dir)
    checks = consistency_checks(inputs)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"Cross-experiment consistency checks failed: {failed}")

    registered = registered_baseline_check(core_dir, registered_core_dir)
    performance = combined_performance(inputs)
    contrasts = combined_contrasts(inputs)
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        (staging / "figures").mkdir()
        performance.to_csv(staging / "combined_performance.csv", index=False,
                           lineterminator="\n")
        contrasts.to_csv(staging / "combined_contrasts.csv", index=False,
                         lineterminator="\n")
        write_report(inputs, performance, contrasts, checks, registered,
                     staging / "combined_summary.md")
        plot_combined(inputs, staging / "figures" / "combined_performance.png")
        where = inputs["locations"]
        record = {
            "consistency_checks": checks,
            "core_fold_metrics_vs_registered_results_core": registered,
            "inputs_sha256_lf": {
                **{f"{where['core']}/{f}": normalized_hash(Path(core_dir) / f)
                   for f in CORE_INPUTS},
                **{f"{where['consensus']}/{f}": normalized_hash(Path(consensus_dir) / f)
                   for f in CONSENSUS_INPUTS},
            },
            "generator_sha256_lf": generator_hash(),
        }
        (staging / "combined_inputs.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8", newline="\n")
        status = _publish(staging, Path(output_dir), overwrite)
    return {"files": status, "integrity": integrity, "consistency_checks": checks,
            "core_fold_metrics_vs_registered_results_core": registered}
