"""Download and verify the Stanford CASI leukemia matrix (command-line entry point).

Implemented in ``leakage_study.data.download``. Run from the repository root:
``python src/download_leukemia.py [--verify-only]``.
"""

import sys

from leakage_study.data.download import (
    EXPECTED_BYTES,
    EXPECTED_SHA256,
    RAW_FILE,
    SOURCE_PAGE,
    SOURCE_URL,
    download,
    main,
    sha256_file,
    verify_raw_file,
)

__all__ = ["EXPECTED_BYTES", "EXPECTED_SHA256", "RAW_FILE", "SOURCE_PAGE",
           "SOURCE_URL", "download", "main", "sha256_file", "verify_raw_file"]

if __name__ == "__main__":
    sys.exit(main())
