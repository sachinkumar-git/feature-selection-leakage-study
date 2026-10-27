"""Separate feature-selection stability experiment.

Two documented resampling protocols are evaluated independently:

``shared_3x5_k50`` (primary)
    The 15 training sets of the shared outer-fold manifest (48 patients
    each), 50 selected features. These are exactly the training sets on which
    the leakage-safe selectors of the performance experiment were fitted, so
    the stability values describe the selected sets used there. Training sets
    from the same repeat share 24 patients; sets from different repeats
    overlap by a variable amount. Pairs are therefore dependent.

``subsample_20x75_k100`` (historical design)
    20 stratified 75% training subsamples (54 patients each, seed 42) with
    100 selected features, as in the earlier ``feature_stability.csv``.

Selectors are fitted on median-imputed, unscaled training data only. ANOVA
rankings are invariant to the per-feature standardization used before k-NN;
mutual-information estimates can differ slightly after scaling, which is
recorded by the consistency check in the core analysis.
"""

from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit

from leakage_study.config import DEFAULT_CONFIG, fold_position
from leakage_study.data.loading import load_processed_dataset
from leakage_study.experiments.records import stem_paths, write_csv
from leakage_study.folds import load_outer_split_manifest
from leakage_study.paths import MANIFEST_FILE, PROCESSED_FILE, TABLES_DIR
from leakage_study.selection.univariate import make_selector
from leakage_study.stability.pairwise import pairwise_stability, selection_frequency, summarize

SELECTORS = ["ANOVA", "MI"]
PROTOCOLS = ["shared_3x5_k50", "subsample_20x75_k100"]


def select_on_training(X_train, y_train, feature_names, selector_name, k):
    """Feature names chosen by ``selector_name`` on median-imputed training rows."""

    imputed = SimpleImputer(strategy="median").fit_transform(X_train)
    selector = make_selector(selector_name, k).fit(imputed, y_train)
    return list(feature_names[selector.get_support(indices=True)])


def protocol_training_sets(protocol: str, y: np.ndarray, manifest_file: Path):
    """Return ``(k, [(resample, repeat, train_idx), ...])`` for a protocol."""

    if protocol == "shared_3x5_k50":
        splits = load_outer_split_manifest(manifest_file, y)
        return DEFAULT_CONFIG.selected_features, [
            (number, fold_position(number)[0], train)
            for number, (train, _) in enumerate(splits, start=1)
        ]
    if protocol == "subsample_20x75_k100":
        splitter = StratifiedShuffleSplit(n_splits=20, test_size=0.25,
                                          random_state=DEFAULT_CONFIG.seed)
        placeholder = np.zeros((len(y), 1))
        return 100, [(number, number, train) for number, (train, _)
                     in enumerate(splitter.split(placeholder, y), start=1)]
    raise ValueError(f"Unknown stability protocol: {protocol}")


def _stability_rows(protocol, selector_name, k, selected_sets, repeats, n_train, n_features):
    """Pairwise, frequency and summary rows for one protocol and selector."""

    labels = {"protocol": protocol, "selector": selector_name}
    pairs = pairwise_stability(selected_sets, n_features)
    pair_rows = [{**labels, **pair,
                  "same_repeat": repeats[pair["set_i"]] == repeats[pair["set_j"]]}
                 for pair in pairs]
    frequency = selection_frequency(selected_sets)
    frequency_rows = [{**labels, "feature": feature, "times_selected": count,
                       "fraction_selected": count / len(selected_sets)}
                      for feature, count in frequency.items()]
    jaccard = summarize([pair["jaccard"] for pair in pairs])
    kuncheva = summarize([pair["kuncheva"] for pair in pairs])
    summary_row = {
        **labels, "resamples": len(selected_sets), "n_train": n_train,
        "features_per_set": k, "candidate_features": n_features, "pairs": len(pairs),
        **{f"jaccard_{key}": value for key, value in jaccard.items()},
        **{f"kuncheva_{key}": value for key, value in kuncheva.items()},
        "features_ever_selected": len(frequency),
        "features_in_every_set": sum(1 for count in frequency.values()
                                     if count == len(selected_sets)),
    }
    return pair_rows, frequency_rows, summary_row


def run_stability(data_file=PROCESSED_FILE, manifest_file=MANIFEST_FILE,
                  output_dir=TABLES_DIR, output_stem="stability", protocols=PROTOCOLS):
    """Run the protocols; write selected sets, pairwise values, summary and frequencies."""

    X, y, feature_names, _, _ = load_processed_dataset(data_file)
    n_features = X.shape[1]
    set_rows, pair_rows, summary_rows, frequency_rows = [], [], [], []
    for protocol in protocols:
        k, training_sets = protocol_training_sets(protocol, y, manifest_file)
        repeats = {number: repeat for number, repeat, _ in training_sets}
        for selector_name in SELECTORS:
            selected_sets = []
            for number, repeat, train_idx in training_sets:
                selected = select_on_training(
                    X[train_idx], y[train_idx], feature_names, selector_name, k)
                selected_sets.append(selected)
                set_rows.append({
                    "protocol": protocol, "selector": selector_name, "resample": number,
                    "repeat": repeat, "n_train": len(train_idx),
                    "selected_features": ";".join(map(str, selected)),
                })
                print(f"{protocol} {selector_name} resample {number} done")
            pairs, frequencies, summary = _stability_rows(
                protocol, selector_name, k, selected_sets, repeats,
                len(training_sets[0][2]), n_features)
            pair_rows.extend(pairs)
            frequency_rows.extend(frequencies)
            summary_rows.append(summary)

    paths = stem_paths(output_dir, output_stem,
                       ["selected_sets", "pairwise", "summary", "selection_frequency"])
    paths = {"sets": paths["selected_sets"], "pairs": paths["pairwise"],
             "summary": paths["summary"], "frequency": paths["selection_frequency"]}
    for key, rows in (("sets", set_rows), ("pairs", pair_rows),
                      ("summary", summary_rows), ("frequency", frequency_rows)):
        write_csv(rows, paths[key])
    return paths
