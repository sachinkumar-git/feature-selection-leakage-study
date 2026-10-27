"""Integrity and consistency checks before the two experiments are combined.

Recorded output hashes are compared with the files on disk: a present file
with different content is a mismatch, an absent one (undistributed
per-patient predictions) is reported as missing. Cross-experiment checks
require the same data, folds and configuration, and an identical baseline.
"""

import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from leakage_study.analysis.core_inputs import METRICS
from leakage_study.paths import CONSENSUS_DIR, CORE_DIR, PROJECT_ROOT
from leakage_study.provenance import normalized_hash

SELECTORS = ("ANOVA", "MI")


def _check(path: Path, expected: str, label: str, result: dict) -> None:
    if not path.exists():
        result["missing"].append(label)
    else:
        result["checked"] += 1
        if normalized_hash(path) != expected:
            result["mismatches"].append(label)


def _relative(path, project_root=PROJECT_ROOT) -> str:
    path, project_root = Path(path).resolve(), Path(project_root).resolve()
    return (path.relative_to(project_root).as_posix()
            if project_root in path.parents else str(path))


def registered_baseline_check(core_dir, registered_dir=CORE_DIR) -> str:
    """Compare a fresh core run's fold metrics with the registered run."""

    if Path(core_dir).resolve() == Path(registered_dir).resolve():
        return "not applicable (this is the registered run)"
    registered = Path(registered_dir) / "core_fold_results.csv"
    if not registered.exists():
        return "not available"
    fresh = pd.read_csv(Path(core_dir) / "core_fold_results.csv")
    expected = pd.read_csv(registered)
    keys = ["classifier", "selector", "condition", "global_fold"]
    fresh, expected = (f.sort_values(keys).reset_index(drop=True)
                       for f in (fresh, expected))
    same = (fresh[keys].equals(expected[keys]) and all(
        np.allclose(fresh[m], expected[m], rtol=0, atol=1e-12) for m in METRICS))
    return "identical" if same else "DIFFERS"


def verify_core_outputs(core_dir=CORE_DIR, project_root=PROJECT_ROOT) -> dict:
    """Compare every output recorded in ``steps.json`` with its hash."""

    records = json.loads((Path(core_dir) / "steps.json").read_text(encoding="utf-8"))
    result = {"checked": 0, "missing": [], "mismatches": []}
    for step, record in records.items():
        for relative, expected in record["outputs"].items():
            path = Path(project_root).joinpath(*PureWindowsPath(relative).parts)
            _check(path, expected, f"{step}: {relative}", result)
    return result


def verify_consensus_outputs(consensus_dir=CONSENSUS_DIR) -> dict:
    """Compare every output recorded in the consensus run manifest."""

    manifest = json.loads(
        (Path(consensus_dir) / "run_manifest.json").read_text(encoding="utf-8"))
    result = {"checked": 0, "missing": [], "mismatches": []}
    for relative, expected in manifest["outputs"].items():
        _check(Path(consensus_dir) / relative, expected, relative, result)
    return result


def consistency_checks(inputs: dict) -> dict:
    """Cross-experiment checks; every value must be True."""

    core, cons = inputs["core"], inputs["consensus"]
    core_manifest, cons_manifest = core["run_manifest"], cons["run_manifest"]
    safe = core["core_fold_results"]
    safe = safe[safe["condition"] == "safe"].set_index(
        ["classifier", "selector", "global_fold"]).sort_index()
    standard = cons["consensus_fold_results"]
    standard = standard[(standard["method"] == "standard") & (standard["k"] == 50)]
    standard = standard.set_index(["classifier", "selector", "global_fold"]).sort_index()
    same_baseline = (
        safe.index.equals(standard.index)
        and all(np.allclose(safe[m], standard[m], rtol=0, atol=1e-12) for m in METRICS)
    )
    stability = core["core_stability_summary"]
    stability = stability[stability["protocol"] == "shared_3x5_k50"].set_index("selector")
    outer = cons["consensus_stability_outer"]
    outer = outer[(outer["classifier"] == "ID3") & (outer["condition"] == "standard_k50")]
    same_stability = all(
        np.isclose(stability.loc[s, "kuncheva_mean"],
                   outer.set_index("selector").loc[s, "nogueira"], rtol=0, atol=1e-12)
        for s in SELECTORS)
    return {
        "same_processed_dataset": core_manifest["dataset"]["processed_sha256_lf"]
        == cons_manifest["dataset"]["processed_sha256_lf"],
        "same_outer_fold_manifest": core_manifest["outer_fold_manifest_sha256_lf"]
        == cons_manifest["outer_fold_manifest_sha256_lf"],
        "same_shared_config": core_manifest["config"] == cons_manifest["shared_config"],
        "consensus_run_reproduced_core_baseline": bool(
            cons_manifest["baseline_reproduction"].get("reproduces_core_baseline")),
        "identical_safe_top50_fold_metrics": bool(same_baseline),
        "safe_top50_stability_matches": bool(same_stability),
    }
