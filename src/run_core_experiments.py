"""Run the complete core study with one command.

Steps (each resumable):

1. verify (or, with ``--download``, fetch) the Stanford CASI raw file;
2. prepare and hash-check the processed matrix;
3. ID3 safe/leaky experiment on the 15 shared folds;
4. k-NN safe/leaky experiment on the same folds;
5. no-feature-selection baseline for both classifiers;
6. separate feature-stability experiment;
7. core analysis (tables, figures, and optionally LaTeX table fragments);
8. comparison against the committed canonical result files;
9. run manifest with configuration, environment, hashes, and Git commit.

A completed step is skipped when its outputs exist and its recorded
fingerprint (configuration, dataset hash, and source-file hashes) is
unchanged. Partially written steps have no record and are rerun. Use
``--force`` to rerun every step.
"""

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from leakage_study.config import DEFAULT_CONFIG
from leakage_study.data.download import RAW_FILE, SOURCE_URL, download, verify_raw_file
from leakage_study.data.loading import load_processed_dataset
from leakage_study.data.prepare import EXPECTED_PROCESSED_SHA256, prepare
from leakage_study.experiments.core_canonical import (
    CANONICAL_DIR, CANONICAL_STEMS, compare_with_canonical)
from leakage_study.experiments.core_steps import (
    STEP_FILE, STEP_SOURCES, StepRunner, fingerprint, run_core_steps)
from leakage_study.paths import (
    CORE_DIR, FIGURES_DIR, MANIFEST_FILE, PROCESSED_FILE, PROJECT_ROOT, SRC_DIR)
from leakage_study.provenance import git, normalized_hash, package_versions, sha256_file

# Implemented in leakage_study.experiments.core_steps and core_canonical;
# main() stays here so that the command-line behaviour is defined in one place.
__all__ = [
    "CANONICAL_DIR", "CANONICAL_STEMS", "DEFAULT_OUTPUT_DIR", "PROJECT_ROOT", "RAW_FILE",
    "SRC_DIR", "STEP_FILE", "STEP_SOURCES", "StepRunner", "compare_with_canonical",
    "fingerprint", "main", "verify_raw_file",
]

DEFAULT_OUTPUT_DIR = CORE_DIR


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--download", action="store_true",
                        help="Download the raw file if it is absent.")
    parser.add_argument("--figure-dir", type=Path, default=FIGURES_DIR,
                        help="Directory for the core figures.")
    parser.add_argument("--paper-dir", type=Path, default=None,
                        help="Directory for the generated LaTeX fragments "
                             "(not written unless given).")
    parser.add_argument("--force", action="store_true",
                        help="Rerun every step even when outputs exist.")
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()

    # 1-2. Data.
    if not RAW_FILE.exists() and args.download:
        download()
    raw_hash = verify_raw_file()
    if (not PROCESSED_FILE.exists()
            or normalized_hash(PROCESSED_FILE) != EXPECTED_PROCESSED_SHA256):
        prepare()
    processed_hash = normalized_hash(PROCESSED_FILE)
    if processed_hash != EXPECTED_PROCESSED_SHA256:
        raise ValueError("Processed dataset hash differs from the recorded value.")
    _, _, _, _, data_summary = load_processed_dataset()

    # 3-7. Experiments and analysis.
    runner = StepRunner(output_dir, raw_hash, args.force)
    run_core_steps(runner, output_dir, args.figure_dir.resolve(),
                   args.paper_dir.resolve() if args.paper_dir else None)

    # 8-9. Canonical comparison and run manifest.
    reproduction = compare_with_canonical(output_dir)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "git_commit": git("rev-parse", "HEAD"),
        "git_worktree_dirty": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(("numpy", "pandas", "scikit-learn", "scipy",
                                      "matplotlib")),
        "config": asdict(DEFAULT_CONFIG),
        "dataset": {
            "source_url": SOURCE_URL,
            "raw_sha256": raw_hash,
            "raw_sha256_recomputed": sha256_file(RAW_FILE),
            "processed_sha256_lf": processed_hash,
            **data_summary,
        },
        "outer_fold_manifest_sha256_lf": normalized_hash(MANIFEST_FILE),
        "steps": runner.records,
        "reproduces_committed_canonical_files": reproduction,
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nRun manifest: {manifest_path}")
    print(json.dumps(reproduction, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
