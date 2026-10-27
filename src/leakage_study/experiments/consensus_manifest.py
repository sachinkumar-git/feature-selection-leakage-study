"""Provenance records written into the consensus run manifest."""

from leakage_study.data.download import SOURCE_URL
from leakage_study.paths import PROCESSED_FILE, SRC_DIR
from leakage_study.provenance import git, normalized_hash

# Code that produces the consensus outputs; hashed into the run manifest
# (paths relative to src/).
SOURCE_FILES = [
    f"leakage_study/{name}.py" for name in (
        "config", "folds", "statistics", "data/loading", "models/id3", "models/knn",
        "selection/univariate", "selection/consensus", "stability/pairwise",
        "stability/nogueira", "experiments/records", "experiments/consensus_folds",
        "experiments/consensus_baseline", "experiments/consensus_manifest",
        "experiments/consensus_run", "analysis/core_inputs", "analysis/consensus_inputs",
        "analysis/consensus_tables", "analysis/consensus_stability",
        "analysis/consensus_figures", "analysis/consensus_pipeline")
]


def source_revision() -> dict:
    """Git commit, worktree state and the hashes of ``SOURCE_FILES``."""

    dirty = bool(git("status", "--porcelain"))
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_worktree_dirty": dirty,
        "note": ("uncommitted changes were present; the source hashes "
                 "identify the exact code that produced these outputs"
                 if dirty else "clean worktree at the recorded commit"),
        "source_sha256_lf": {name: normalized_hash(SRC_DIR / name) for name in SOURCE_FILES},
    }


def dataset_record(raw_hash: str, class_names, data_summary: dict) -> dict:
    """Source URL, raw and processed hashes, class names and the data summary."""

    return {
        "source_url": SOURCE_URL,
        "raw_sha256": raw_hash,
        "processed_sha256_lf": normalized_hash(PROCESSED_FILE),
        "class_names": [str(name) for name in class_names],
        **data_summary,
    }
