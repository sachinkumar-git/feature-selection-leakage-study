"""Download, verify and convert the two additional public microarray datasets.

Datasets (see data/DATASETS.md for citations and provenance):

* ``colon``    -- Alon et al. (1999), Dettling-preprocessed, 62 x 2000,
                  40 tumor / 22 normal.
* ``prostate`` -- Singh et al. (2002), original Broad/Whitehead ``.res`` file,
                  102 x 12600, 52 tumor / 50 normal.

Raw files go to ``data/raw/<dataset>/`` and CSVs to
``data/processed/<dataset>.csv``. Rows are samples, columns are features,
and the last column is ``label``. Labels are 0/1 with the majority class
coded 0. SHA-256 hashes of every raw file and CSV are written to
``data/dataset_hashes.json``.

The script is self-contained (standard library + numpy + pandas). It stops
with a non-zero exit code on any failed download, hash mismatch, or failed
shape/class check. It never substitutes another dataset.

Usage::

    python data/download_datasets.py            # download if absent, verify, convert
    python data/download_datasets.py --verify-only
"""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
HASH_FILE = DATA_DIR / "dataset_hashes.json"

CMU = "https://stat.cmu.edu/~jiashun/Research/software/GenomicsData"

# SHA-256 of the raw files as served on 2026-11-10. A mismatch stops the script.
DATASETS = {
    "colon": {
        "source_page": f"{CMU}/Colon/",
        "files": {
            "colon.x.txt": "db0b206fea6d90c55d87a901dd44004121e0d4ad1e3a9377f14836d8f33492b9",
            "colon.y.txt": "dd0f36f9cb28925abea9c11c5d9ebe1ff2b4c573257738527c92a1ece75fd559",
        },
        "expected_shape": (62, 2000),
        # Class name -> count; the class with the larger count is coded 0.
        "expected_counts": {"tumor": 40, "normal": 22},
    },
    "prostate": {
        "source_page": f"{CMU}/Prostate/",
        "files": {
            "Prostate_TN_final0701_allmeanScale_res.txt":
                "0e0cb1fe4b23e2935503ea92b1c574731b97042dadbae905917998cf7ba60edd",
            "Prostate_normal_matrix.txt":
                "503198f18739c846b6c54c03bd13dc26218267cc51c70e557178f5be1adadb6a",
            "Prostate_tumor_matrix.txt":
                "33f9a2c873e812e9f9ac9c65735dcaacfecc91bad07d1664e9351b4bad89bd28",
        },
        "expected_shape": (102, 12600),
        "expected_counts": {"tumor": 52, "normal": 50},
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str, spec: dict, verify_only: bool) -> Path:
    """Ensure every raw file of ``name`` exists and matches its pinned hash."""

    directory = RAW_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected in spec["files"].items():
        target = directory / filename
        if not target.exists():
            if verify_only:
                raise FileNotFoundError(f"{target} is missing (--verify-only).")
            url = spec["source_page"] + filename
            print(f"  downloading {url}")
            request = urllib.request.Request(
                url, headers={"User-Agent": "feature-selection-leakage-study/1.0"})
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir) / filename
                for attempt in range(1, 4):
                    try:
                        with urllib.request.urlopen(request, timeout=120) as response, \
                                temp_path.open("wb") as handle:
                            shutil.copyfileobj(response, handle)
                        break
                    except Exception as error:  # report exactly what failed
                        print(f"    attempt {attempt}/3 failed: {error!r}")
                        if attempt == 3:
                            raise RuntimeError(
                                f"Download failed for {url}: {error!r}") from error
                shutil.move(str(temp_path), target)
        digest = sha256_file(target)
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch for {target}: expected {expected}, "
                             f"found {digest}. The source may have changed; stopping.")
        print(f"  ok  {filename}  sha256={digest}")
    return directory


def parse_colon(directory: Path):
    """2000 x 62 genes-by-samples matrix and a 0/1 vector (Dettling coding)."""

    X = np.loadtxt(directory / "colon.x.txt").T          # -> 62 x 2000
    y_raw = np.loadtxt(directory / "colon.y.txt").astype(int)
    if X.shape[0] != len(y_raw):
        raise ValueError(f"colon: {X.shape[0]} samples but {len(y_raw)} labels.")
    # The file does not name the classes. Alon et al. report 40 tumor and
    # 22 normal; the class codes are identified by their counts and the
    # check below fails if they do not match exactly.
    codes, counts = np.unique(y_raw, return_counts=True)
    count_of = dict(zip(codes.tolist(), counts.tolist()))
    if sorted(count_of.values()) != [22, 40]:
        raise ValueError(f"colon: unexpected class counts {count_of}.")
    tumor_code = max(count_of, key=count_of.get)
    names = np.where(y_raw == tumor_code, "tumor", "normal")
    return X, names, None


def parse_prostate(directory: Path):
    """Parse the Broad ``.res`` file: value/call column pairs per sample.

    Line 1: ``Description, Accession, <sample>, '', <sample>, '' ...``;
    line 2: scale factors; line 3: number of probes; then one row per probe.
    Only the numeric value columns are kept (the P/A/M calls are dropped).
    """

    path = directory / "Prostate_TN_final0701_allmeanScale_res.txt"
    lines = path.read_text(encoding="latin-1").splitlines()
    header = lines[0].split("\t")
    sample_columns = [i for i in range(2, len(header)) if header[i].strip()]
    samples = [header[i].strip() for i in sample_columns]
    n_probes = int(lines[2].strip())
    rows = [line.split("\t") for line in lines[3:] if line.strip()]
    if len(rows) != n_probes:
        raise ValueError(f"prostate: header says {n_probes} probes, found {len(rows)}.")
    probes = [row[1] for row in rows]
    values = np.array([[float(row[i]) for i in sample_columns] for row in rows])
    X = values.T                                          # -> samples x probes
    names = np.array(["normal" if s.endswith("normal") else
                      "tumor" if s.endswith("tumor") else "?" for s in samples])
    if (names == "?").any():
        raise ValueError(f"prostate: unrecognised sample names {samples[:5]}...")

    # Cross-check against the separately distributed class matrices.
    normal = np.loadtxt(directory / "Prostate_normal_matrix.txt").T
    tumor = np.loadtxt(directory / "Prostate_tumor_matrix.txt").T
    if not (np.array_equal(X[names == "normal"], normal)
            and np.array_equal(X[names == "tumor"], tumor)):
        raise ValueError("prostate: .res values differ from the normal/tumor matrices.")
    print("  cross-check: .res values identical to Prostate_normal/tumor_matrix.txt")
    return X, names, probes


def check_and_write(name: str, spec: dict, X, class_names, feature_ids) -> dict:
    shape = X.shape
    class_names = np.asarray([str(c) for c in class_names])
    counts = {str(c): int((class_names == c).sum()) for c in sorted(set(class_names))}
    n_nan = int(np.isnan(X).sum())
    n_inf = int(np.isinf(X).sum())
    n_const = int((np.nanmax(X, axis=0) == np.nanmin(X, axis=0)).sum())
    n_dup_samples = int(pd.DataFrame(X).duplicated().sum())
    print(f"  shape (samples x features): {shape}   expected {spec['expected_shape']}")
    print(f"  class counts: {counts}   expected {spec['expected_counts']}")
    print(f"  NaN={n_nan}  inf={n_inf}  constant_columns={n_const}  "
          f"duplicate_samples={n_dup_samples}  "
          f"min={np.nanmin(X):.4g}  max={np.nanmax(X):.4g}")
    if shape != spec["expected_shape"]:
        raise ValueError(f"{name}: shape {shape} != {spec['expected_shape']}.")
    if counts != dict(sorted(spec["expected_counts"].items())):
        raise ValueError(f"{name}: class counts {counts} != {spec['expected_counts']}.")
    if n_nan or n_inf:
        raise ValueError(f"{name}: matrix contains NaN or inf values.")

    majority = max(counts, key=counts.get)
    label = (class_names != majority).astype(int)
    mapping = {majority: 0, next(c for c in counts if c != majority): 1}
    print(f"  label coding (majority = 0): {mapping}   "
          f"label counts: {{0: {int((label == 0).sum())}, 1: {int((label == 1).sum())}}}")

    columns = [f"gene_{i:05d}" for i in range(1, shape[1] + 1)]
    frame = pd.DataFrame(X, columns=columns)
    frame["label"] = label
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = PROCESSED_DIR / f"{name}.csv"
    frame.to_csv(csv_path, index=False, lineterminator="\n", float_format="%.10g")
    if feature_ids is not None:
        pd.DataFrame({"column": columns, "probe_id": feature_ids}).to_csv(
            PROCESSED_DIR / f"{name}_features.csv", index=False, lineterminator="\n")

    # Round-trip check: the CSV reloads to exactly the same matrix and labels.
    back = pd.read_csv(csv_path)
    if not (np.allclose(back[columns].to_numpy(), X, rtol=1e-9, atol=0)
            and np.array_equal(back["label"].to_numpy(), label)):
        raise ValueError(f"{name}: CSV round-trip mismatch.")
    csv_hash = sha256_file(csv_path)
    print(f"  wrote {csv_path.relative_to(DATA_DIR.parent)}  sha256={csv_hash}")
    return {"csv": str(csv_path.relative_to(DATA_DIR.parent)).replace("\\", "/"),
            "csv_sha256": csv_hash, "shape": list(shape), "class_counts": counts,
            "label_mapping": mapping, "nan": n_nan, "inf": n_inf,
            "constant_columns": n_const, "duplicate_samples": n_dup_samples}


PARSERS = {"colon": parse_colon, "prostate": parse_prostate}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-only", action="store_true",
                        help="Never download; only verify and (re)convert local files.")
    args = parser.parse_args(argv)

    record = {}
    for name, spec in DATASETS.items():
        print(f"\n== {name}  ({spec['source_page']})")
        directory = fetch(name, spec, args.verify_only)
        X, class_names, feature_ids = PARSERS[name](directory)
        info = check_and_write(name, spec, X, class_names, feature_ids)
        info["source_page"] = spec["source_page"]
        info["raw_sha256"] = {f: sha256_file(directory / f) for f in spec["files"]}
        record[name] = info

    HASH_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\nHashes written to {HASH_FILE.relative_to(DATA_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
