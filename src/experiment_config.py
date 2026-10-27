"""Compatibility module: shared configuration and outer-fold utilities.

Implemented in ``leakage_study.config`` and ``leakage_study.folds``.
"""

from leakage_study.config import DEFAULT_CONFIG, SharedExperimentConfig, fold_position
from leakage_study.folds import (
    load_outer_split_manifest,
    make_outer_splits,
    outer_split_manifest_rows,
    validate_outer_splits,
)

__all__ = [
    "DEFAULT_CONFIG", "SharedExperimentConfig", "fold_position",
    "load_outer_split_manifest", "make_outer_splits",
    "outer_split_manifest_rows", "validate_outer_splits",
]
