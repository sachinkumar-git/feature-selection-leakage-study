"""Run the no-feature-selection baseline on the shared outer folds (entry point).

Implemented in ``leakage_study.experiments.baseline``.
"""

import argparse
from pathlib import Path

from leakage_study.experiments import baseline
from leakage_study.experiments.baseline import (
    DEFAULT_STEM,
    fit_predict_id3_all_features,
    fit_predict_knn_all_features,
    run_baseline,
)
from leakage_study.paths import MANIFEST_FILE, PROJECT_ROOT, TABLES_DIR

__all__ = ["MANIFEST_FILE", "OUTPUT_DIR", "PROJECT_ROOT", "fit_predict_id3_all_features",
           "fit_predict_knn_all_features", "main", "run_baseline"]

OUTPUT_DIR = TABLES_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description=baseline.__doc__)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--output-stem", default=DEFAULT_STEM)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    for path in run_baseline(output_dir=args.output_dir, output_stem=args.output_stem,
                             max_folds=args.max_folds).values():
        print(path)


if __name__ == "__main__":
    main()
