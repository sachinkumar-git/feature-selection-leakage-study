"""Fixed settings shared by every experiment (configs/shared_experiment_config.json)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SharedExperimentConfig:
    """Configuration for the matched ID3/k-NN outer evaluation."""

    seed: int = 42
    outer_splits: int = 3
    outer_repeats: int = 5
    selected_features: int = 50
    discretization_bins: int = 3
    id3_max_depth: int = 5
    id3_min_samples_split: int = 4
    knn_neighbors: int = 3


DEFAULT_CONFIG = SharedExperimentConfig()


def fold_position(global_fold: int, config: SharedExperimentConfig = DEFAULT_CONFIG):
    """``(repeat, fold)`` of a 1-based global outer-fold number."""

    repeat = (global_fold - 1) // config.outer_splits + 1
    fold = (global_fold - 1) % config.outer_splits + 1
    return repeat, fold
