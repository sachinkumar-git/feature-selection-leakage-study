"""Console output of the ID3 leakage experiment: self-check and summaries."""

import numpy as np
import pandas as pd

from leakage_study.experiments.id3_leakage import SELECTORS
from leakage_study.models.id3 import (
    build_id3_tree, calculate_entropy, calculate_information_gain, predict_batch)

RULE = "=" * 70


def banner(title: str, leading_newline: bool = True) -> None:
    print(("\n" if leading_newline else "") + RULE)
    print(title)
    print(RULE)


def check_implementation() -> None:
    """Print entropy and gain sanity values and require a perfect toy tree."""

    banner("TESTING THE ID3 IMPLEMENTATION")
    print(f"Balanced-class entropy: {calculate_entropy(['ALL', 'ALL', 'AML', 'AML']):.4f}")
    print(f"Pure-class entropy: {calculate_entropy(['ALL', 'ALL', 'ALL', 'ALL']):.4f}")
    perfect_gain = calculate_information_gain(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]))
    print(f"Perfect-split information gain: {perfect_gain:.4f}")

    X_toy = np.array([[0], [0], [1], [1]])
    y_toy = np.array([0, 0, 1, 1])
    toy_features = np.array(["toy_gene"])
    toy_predictions = predict_batch(build_id3_tree(X_toy, y_toy, toy_features),
                                    X_toy, toy_features)
    print("Toy predictions:", toy_predictions.tolist())
    print("Actual labels:", y_toy.tolist())
    if not np.array_equal(toy_predictions, y_toy):
        raise RuntimeError("The toy test failed. Check the ID3 implementation.")
    print("Toy test passed.")


def inflation_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Descriptive leaky-minus-safe mean differences per selector (no test)."""

    rows = []
    for selector_name in SELECTORS:
        selected = summary[summary["selector"] == selector_name]
        safe_rows = selected[selected["selection_mode"] == "safe"]
        leaky_rows = selected[selected["selection_mode"] == "leaky"]
        if len(safe_rows) == 1 and len(leaky_rows) == 1:
            safe, leaky = safe_rows.iloc[0], leaky_rows.iloc[0]
            rows.append({
                "selector": selector_name,
                "macro_f1_safe": safe["macro_f1_mean"],
                "macro_f1_leaky": leaky["macro_f1_mean"],
                "macro_f1_difference": leaky["macro_f1_mean"] - safe["macro_f1_mean"],
                "balanced_accuracy_safe": safe["balanced_accuracy_mean"],
                "balanced_accuracy_leaky": leaky["balanced_accuracy_mean"],
                "balanced_accuracy_difference": (
                    leaky["balanced_accuracy_mean"] - safe["balanced_accuracy_mean"]),
            })
    return pd.DataFrame(rows)


def print_summary(summary: pd.DataFrame, paths: dict) -> None:
    """Print the per-condition summary, the inflation table and the file list."""

    def fmt(value):
        return f"{value:.4f}"

    banner("ID3 EXPERIMENT SUMMARY")
    print(summary.to_string(index=False, float_format=fmt))

    banner("DESCRIPTIVE PERFORMANCE-INFLATION COMPARISON")
    inflation = inflation_table(summary)
    if not inflation.empty:
        print(inflation.to_string(index=False, float_format=fmt))
        print("\nA positive difference means the leaky procedure "
              "reported a higher mean score.")
        print("These differences are descriptive and do not "
              "establish statistical significance.")

    banner("FILES SAVED")
    print(f"Fold-level results:\n{paths['results']}")
    print(f"\nSummary results:\n{paths['summary']}")
    print(f"\nPredictions:\n{paths['predictions']}")
    print(f"\nConfusion matrices:\n{paths['confusion_matrices']}")
    print("\nExperiment completed successfully.")
