"""Compatibility module: loading and validation of the processed leukemia matrix.

Implemented in ``leakage_study.data.loading``.
"""

from leakage_study.data.loading import (
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SHAPE,
    PROCESSED_FILE,
    TARGET_COLUMN,
    load_processed_dataset,
    validate_expression_frame,
)

__all__ = [
    "EXPECTED_CLASS_COUNTS", "EXPECTED_SHAPE", "PROCESSED_FILE", "TARGET_COLUMN",
    "load_processed_dataset", "validate_expression_frame",
]
