"""Build data/processed/leukemia.csv from the raw matrix (command-line entry point).

Implemented in ``leakage_study.data.prepare``.
"""

from leakage_study.data.prepare import (
    EXPECTED_PROCESSED_SHA256,
    OUTPUT_FILE,
    RAW_FILE,
    main,
    prepare,
)

__all__ = ["EXPECTED_PROCESSED_SHA256", "OUTPUT_FILE", "RAW_FILE", "main", "prepare"]

if __name__ == "__main__":
    main()
