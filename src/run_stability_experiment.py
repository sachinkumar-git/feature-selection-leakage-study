"""Run the separate feature-selection stability experiment (command-line entry point).

Implemented in ``leakage_study.experiments.stability``; see that module for
the two resampling protocols.
"""

import argparse
from pathlib import Path

import pandas as pd

from leakage_study.experiments import stability
from leakage_study.experiments.stability import (
    PROTOCOLS,
    SELECTORS,
    protocol_training_sets,
    run_stability,
    select_on_training,
)
from leakage_study.paths import MANIFEST_FILE, PROJECT_ROOT, TABLES_DIR
from leakage_study.selection.univariate import make_selector

__all__ = ["MANIFEST_FILE", "OUTPUT_DIR", "PROJECT_ROOT", "PROTOCOLS", "SELECTORS",
           "main", "make_selector", "protocol_training_sets", "run_stability",
           "select_on_training"]

OUTPUT_DIR = TABLES_DIR


def main(argv=None):
    parser = argparse.ArgumentParser(description=stability.__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output-stem", default="stability")
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append", default=None)
    args = parser.parse_args(argv)
    paths = run_stability(output_dir=args.output_dir, output_stem=args.output_stem,
                          protocols=args.protocol or PROTOCOLS)
    print(pd.read_csv(paths["summary"]).to_string(index=False))


if __name__ == "__main__":
    main()
