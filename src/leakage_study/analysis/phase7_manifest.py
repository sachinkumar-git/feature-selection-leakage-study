"""Reproducibility manifest of a phase 7 analysis run."""

import json
import platform
import sys
from pathlib import Path
from typing import Iterable

from leakage_study.analysis.phase7_stats import INTERVAL_NOTE
from leakage_study.provenance import package_versions, sha256_file


def _package_versions() -> dict[str, str]:
    return package_versions(["numpy", "pandas", "matplotlib", "scikit-learn", "scipy"])


def write_manifest(
    path: Path,
    command: list[str],
    inputs: Iterable[Path],
    outputs: Iterable[Path],
    bootstrap_seed: int,
    bootstrap_resamples: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": command,
        "python": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
        "interval_note": INTERVAL_NOTE,
        "inputs": [
            {"path": str(item), "sha256": sha256_file(item)}
            for item in inputs
        ],
        "outputs": [
            {"path": str(item), "sha256": sha256_file(item)}
            for item in outputs
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
