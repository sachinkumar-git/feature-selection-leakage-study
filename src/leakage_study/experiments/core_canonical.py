"""Compare a core run's fold-level files with the canonical shared_3x5 tables.

A canonical file that is absent (for example an undistributed prediction
file) is reported as ``None`` rather than as a mismatch.
"""

from pathlib import Path

import pandas as pd

from leakage_study.paths import TABLES_DIR
from leakage_study.provenance import normalized_hash as _normalized_hash

CANONICAL_DIR = TABLES_DIR
CANONICAL_STEMS = {"core_id3": "shared_3x5_id3", "core_knn": "shared_3x5_knn_phase6_corrected"}


def compare_with_canonical(output_dir: Path) -> dict[str, dict[str, bool]]:
    """Byte-compare (after LF normalization) fold-level files to canonical."""

    report = {}
    for stem, canonical in CANONICAL_STEMS.items():
        report[stem] = {}
        for suffix in ("results", "selected_features", "predictions",
                       "confusion_matrices"):
            new = output_dir / f"{stem}_{suffix}.csv"
            old = CANONICAL_DIR / f"{canonical}_{suffix}.csv"
            if not old.exists():
                report[stem][suffix] = None
                continue
            if suffix == "results":
                # Runtime columns legitimately differ between runs.
                a = pd.read_csv(new).drop(columns="fit_predict_seconds", errors="ignore")
                b = pd.read_csv(old).drop(columns="fit_predict_seconds", errors="ignore")
                report[stem][suffix] = bool(a.equals(b))
            else:
                report[stem][suffix] = _normalized_hash(new) == _normalized_hash(old)

    # The historical 20 x 75% (k=100) stability table stored only summaries.
    historical = CANONICAL_DIR / "feature_stability.csv"
    if historical.exists():
        old = pd.read_csv(historical).set_index("selector")
        new = pd.read_csv(output_dir / "core_stability_summary.csv")
        new = new[new["protocol"] == "subsample_20x75_k100"].set_index("selector")
        names = {"anova": "ANOVA", "mutual_information": "MI"}
        report["core_stability_subsample_20x75_k100"] = {
            "mean_and_sd_jaccard": all(
                abs(old.loc[key, "mean_jaccard"] - new.loc[value, "jaccard_mean"]) < 1e-12
                and abs(old.loc[key, "std_jaccard"] - new.loc[value, "jaccard_std"]) < 1e-12
                for key, value in names.items()
            ),
        }
    return report
