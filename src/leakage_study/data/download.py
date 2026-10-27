"""Download and verify the Stanford CASI leukemia matrix used by this study.

The file is fetched into the git-ignored ``data/raw`` directory for local
research use only. It is never committed or redistributed by this project;
see the Data section of ``README.md`` for the
unresolved redistribution terms.
"""

import argparse
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from leakage_study.paths import RAW_FILE
from leakage_study.provenance import sha256_file

SOURCE_PAGE = "https://hastie.su.domains/CASI_files/DATA/leukemia.html"
SOURCE_URL = "https://hastie.su.domains/CASI_files/DATA/leukemia_big.csv"

# Recorded in README.md (Data).
EXPECTED_SHA256 = (
    "35e84928da625da0787efb31a451dedbdf390e821a94ef74b7b7ab6cab9466d4"
)
EXPECTED_BYTES = 6_364_027


def verify_raw_file(path: Path = RAW_FILE) -> str:
    """Raise if the raw file is absent or differs from the recorded bytes."""

    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {path}\n"
            "Run `python src/download_leukemia.py` or place the authorized "
            "Stanford CASI file there manually."
        )
    digest = sha256_file(path)
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {EXPECTED_SHA256}, "
            f"found {digest}. Do not use this file for the reported study."
        )
    return digest


def download(destination: Path = RAW_FILE, timeout: float = 120.0) -> str:
    """Download to a temporary file, verify it, then move it into place."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "leukemia_big.csv"
        with urllib.request.urlopen(SOURCE_URL, timeout=timeout) as response:
            with temp_path.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        size = temp_path.stat().st_size
        if size != EXPECTED_BYTES:
            raise ValueError(
                f"Downloaded {size} bytes; expected {EXPECTED_BYTES}."
            )
        digest = verify_raw_file(temp_path)
        shutil.move(str(temp_path), destination)
    return digest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing local file; never download.",
    )
    args = parser.parse_args(argv)

    if RAW_FILE.exists():
        digest = verify_raw_file(RAW_FILE)
        print(f"Verified existing file {RAW_FILE} (SHA-256 {digest}).")
        return 0
    if args.verify_only:
        verify_raw_file(RAW_FILE)
        return 1

    print(f"Downloading {SOURCE_URL}")
    print(f"Source description: {SOURCE_PAGE}")
    digest = download(RAW_FILE)
    print(f"Saved and verified {RAW_FILE} (SHA-256 {digest}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
