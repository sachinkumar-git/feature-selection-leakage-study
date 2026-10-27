"""Load and validate the saved consensus outputs and the core baseline.

Validation recomputes every fold metric from the saved predictions and
checks that no inner split contains an outer-test patient.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from leakage_study.paths import CORE_DIR

CLASSIFIERS = ("ID3", "k-NN")
SELECTORS = ("ANOVA", "MI")
N_TEST, N_FOLDS = 24, 15
CONDITION_KEYS = ["classifier", "selector", "method", "k", "tau", "condition"]


def load_outputs(output_dir: Path):
    output_dir = Path(output_dir)
    read = lambda name: pd.read_csv(output_dir / f"consensus_{name}.csv")  # noqa: E731
    return {name: read(name) for name in ("fold_results", "selected_sets",
                                          "inner_selected_sets", "predictions",
                                          "inner_split_manifest")}


def validate_outputs(outputs, config, manifest_file=None) -> None:
    """Check completeness, metric recomputation, and outer-test isolation."""

    results, predictions = outputs["fold_results"], outputs["predictions"]
    n_conditions = len(config["k_grid"]) * (1 + len(config["tau_grid"]))
    groups = results.groupby(["classifier", "selector", "condition"])
    if groups.ngroups != len(CLASSIFIERS) * len(SELECTORS) * n_conditions:
        raise ValueError(f"Unexpected number of conditions: {groups.ngroups}.")
    for name, group in groups:
        if sorted(group["global_fold"]) != list(range(1, N_FOLDS + 1)):
            raise ValueError(f"{name} does not contain folds 1-{N_FOLDS}.")
    if (results["n_features"] < 1).any():
        raise ValueError("A condition used an empty feature set.")

    saved = results.set_index(["classifier", "selector", "condition", "global_fold"])
    for name, group in predictions.groupby(
            ["classifier", "selector", "condition", "global_fold"]):
        if len(group) != N_TEST:
            raise ValueError(f"{name} has {len(group)} predictions.")
        f1 = f1_score(group["true_label"], group["predicted_label"],
                      average="macro", zero_division=0)
        ba = balanced_accuracy_score(group["true_label"], group["predicted_label"])
        if not (np.isclose(f1, saved.loc[name, "macro_f1"])
                and np.isclose(ba, saved.loc[name, "balanced_accuracy"])):
            raise ValueError(f"Prediction-derived metric mismatch for {name}.")

    # Inner patients must come from the outer training partition only.
    if manifest_file is not None:
        outer = pd.read_csv(manifest_file).set_index("global_fold")
        for _, row in outputs["inner_split_manifest"].iterrows():
            test = set(map(int, outer.loc[row["global_fold"], "test_indices"].split(";")))
            train = set(map(int, outer.loc[row["global_fold"], "train_indices"].split(";")))
            inner = set(map(int, row["inner_train_indices"].split(";")))
            validation = set(map(int, row["inner_validation_indices"].split(";")))
            if inner & test or validation & test or not (inner | validation) == train:
                raise ValueError(f"Inner split leaks outer-test patients: {row['global_fold']}.")


def load_baseline(core_dir: Path = CORE_DIR) -> pd.DataFrame:
    core = pd.read_csv(Path(core_dir) / "core_fold_results.csv")
    return core[core["condition"] == "safe"].set_index(
        ["classifier", "selector", "global_fold"]).sort_index()
