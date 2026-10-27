"""File hashes, Git revision and package versions recorded in run manifests."""

import hashlib
import subprocess
from importlib import metadata
from pathlib import Path

from leakage_study.paths import PROJECT_ROOT


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's exact bytes, read in 1 MiB blocks."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_hash(path: Path) -> str:
    """SHA-256 of a text file with CRLF normalized to LF.

    Recorded output hashes use this form so that a checkout with CRLF line
    endings verifies against hashes written on any platform.
    """

    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def hash_directory(directory: Path) -> dict[str, str]:
    """Normalized hashes of the files directly inside ``directory``."""

    return {path.name: normalized_hash(path)
            for path in sorted(Path(directory).glob("*")) if path.is_file()}


def git(*args: str) -> str | None:
    """Output of a Git command in the repository, or None if it fails."""

    try:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions(names) -> dict[str, str | None]:
    """Installed versions of ``names`` in the given order; None if absent."""

    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
