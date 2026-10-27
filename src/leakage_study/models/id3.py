"""ID3-style decision tree on discretized features.

Splits use information gain (Shannon entropy, base 2), one branch per observed
category, and never reuse a feature on the same path. Growth stops at a pure
node, at ``max_depth``, below ``min_samples_split`` samples, when no features
remain, or when the best gain is at most 1e-12. Ties in gain go to the first
candidate column; leaf ties go to the class encountered first.
"""

import math
from collections import Counter

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer

from leakage_study.config import DEFAULT_CONFIG

N_BINS = DEFAULT_CONFIG.discretization_bins
MAX_DEPTH = DEFAULT_CONFIG.id3_max_depth
MIN_SAMPLES_SPLIT = DEFAULT_CONFIG.id3_min_samples_split


def calculate_entropy(y) -> float:
    """Calculate Shannon entropy for a collection of class labels."""

    y = np.asarray(y)
    if len(y) == 0:
        return 0.0
    counts = Counter(y)
    total = len(y)
    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return float(entropy)


def calculate_information_gain(y, feature_values) -> float:
    """Calculate information gain for one categorical feature."""

    y = np.asarray(y)
    feature_values = np.asarray(feature_values)
    if len(y) != len(feature_values):
        raise ValueError("Labels and feature values must have equal lengths.")
    if len(y) == 0:
        return 0.0
    parent_entropy = calculate_entropy(y)
    weighted_child_entropy = 0.0
    total_samples = len(y)
    for value in np.unique(feature_values):
        child_labels = y[feature_values == value]
        proportion = len(child_labels) / total_samples
        weighted_child_entropy += proportion * calculate_entropy(child_labels)
    information_gain = parent_entropy - weighted_child_entropy
    return max(0.0, float(information_gain))


def majority_class(y):
    """Return the most frequent class.

    Counter.most_common() resolves ties according to the order in which
    classes appear.
    """

    if len(y) == 0:
        raise ValueError("Cannot calculate the majority class of empty labels.")
    return Counter(y).most_common(1)[0][0]


def build_id3_tree(X, y, feature_names, depth=0, max_depth=MAX_DEPTH,
                   min_samples_split=MIN_SAMPLES_SPLIT) -> dict:
    """Build a depth-limited ID3-style decision tree.

    X must contain categorical integer features. A node is either
    ``{"leaf": label}`` or ``{"feature", "majority", "gain", "branches"}``.
    """

    X = np.asarray(X)
    y = np.asarray(y)
    feature_names = np.asarray(feature_names, dtype=object)
    if len(y) == 0:
        raise ValueError("Cannot build a tree from an empty dataset.")
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional matrix.")
    if X.shape[0] != len(y):
        raise ValueError("X and y must contain the same number of samples.")
    if X.shape[1] != len(feature_names):
        raise ValueError("The number of feature names must match X.")

    if len(np.unique(y)) == 1:
        return {"leaf": y[0]}
    if depth >= max_depth or len(y) < min_samples_split or X.shape[1] == 0:
        return {"leaf": majority_class(y)}

    gains = np.array([calculate_information_gain(y, X[:, feature_index])
                      for feature_index in range(X.shape[1])])
    best_index = int(np.argmax(gains))
    best_gain = float(gains[best_index])
    # Avoid splitting when no meaningful gain is available.
    if best_gain <= 1e-12:
        return {"leaf": majority_class(y)}

    tree = {"feature": feature_names[best_index], "majority": majority_class(y),
            "gain": best_gain, "branches": {}}
    # Remove the selected feature before growing child nodes.
    remaining_features = np.delete(feature_names, best_index)
    remaining_X = np.delete(X, best_index, axis=1)
    for value in np.unique(X[:, best_index]):
        mask = X[:, best_index] == value
        child_tree = build_id3_tree(
            remaining_X[mask], y[mask], remaining_features, depth=depth + 1,
            max_depth=max_depth, min_samples_split=min_samples_split)
        # Convert NumPy scalar values to ordinary Python scalars.
        branch_value = value.item() if hasattr(value, "item") else value
        tree["branches"][branch_value] = child_tree
    return tree


def predict_one(tree: dict, sample, feature_names):
    """Predict the class of one sample."""

    if "leaf" in tree:
        return tree["leaf"]
    feature_names = list(feature_names)
    feature_index = feature_names.index(tree["feature"])
    feature_value = sample[feature_index]
    if feature_value in tree["branches"]:
        return predict_one(
            tree["branches"][feature_value],
            np.delete(np.asarray(sample), feature_index),
            np.delete(np.asarray(feature_names, dtype=object), feature_index),
        )
    # Handle a category that was not observed during training.
    return tree["majority"]


def predict_batch(tree: dict, X, feature_names) -> np.ndarray:
    """Predict the classes of multiple samples."""

    return np.asarray([predict_one(tree, sample, feature_names) for sample in X])


def make_discretizer() -> KBinsDiscretizer:
    """Create the training-fold quantile discretizer used before ID3.

    The quantile method is pinned because scikit-learn changed its default in
    version 1.7; the saved results use "averaged_inverted_cdf".
    """

    return KBinsDiscretizer(n_bins=N_BINS, encode="ordinal", strategy="quantile",
                            quantile_method="averaged_inverted_cdf")
