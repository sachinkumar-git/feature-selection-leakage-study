"""Shared test setup: the import path, data availability and synthetic fixtures.

Importing this module puts ``src/`` on ``sys.path``; test modules import it
before any project module. Synthetic fixtures are test inputs only, never
research results.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from leakage_study.paths import PROCESSED_FILE  # noqa: E402
from leakage_study.selection.consensus import rank_scores  # noqa: E402

# Tests that need the local, unpublished dataset are skipped without it.
DATA_AVAILABLE = PROCESSED_FILE.exists()


def file_hash(path: Path) -> str:
    """SHA-256 with CRLF normalized to LF, as recorded in the run manifests."""

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def synthetic_frame() -> pd.DataFrame:
    """Eight samples, four features and an ALL/AML target."""

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(8, 4)), columns=list("abcd"))
    frame["target"] = ["ALL"] * 5 + ["AML"] * 3
    return frame


def synthetic_problem(seed=0, n=30, d=40):
    """Synthetic two-class matrix with five informative columns."""

    rng = np.random.default_rng(seed)
    y = np.array([0] * 18 + [1] * (n - 18))
    X = rng.normal(size=(n, d))
    X[:, :5] += 1.5 * y[:, None]
    return X, y


def ranks_from_sets(sets, n_features):
    """Rank matrix whose top-len(set) entries are exactly ``sets``."""

    rows = []
    for chosen in sets:
        scores = np.zeros(n_features)
        scores[list(chosen)] = 1.0 + np.arange(len(chosen))[::-1]
        rows.append(rank_scores(scores))
    return np.vstack(rows)


def fake_core_run(directory: Path, project_root: Path) -> None:
    """Write a minimal completed core run (synthetic, not research output)."""

    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "core_fold_results.csv"
    output.write_text("a\n1\n", encoding="utf-8")
    relative = str(output.relative_to(project_root)).replace("/", "\\")
    (directory / "steps.json").write_text(json.dumps(
        {"id3": {"outputs": {relative: file_hash(output)}}}), encoding="utf-8")
    (directory / "run_manifest.json").write_text("{}", encoding="utf-8")


def fake_consensus_run(directory: Path) -> None:
    """Write a minimal completed consensus run (synthetic, not research output)."""

    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "consensus_fold_results.csv"
    output.write_text("a\n1\n", encoding="utf-8")
    (directory / "run_manifest.json").write_text(json.dumps(
        {"outputs": {output.name: file_hash(output)}}), encoding="utf-8")
