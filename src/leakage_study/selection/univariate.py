"""ANOVA F-test and mutual-information top-k filter selectors."""

from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif

from leakage_study.config import DEFAULT_CONFIG

# The ID3 runner historically names the selectors "ANOVA"/"MI" and the k-NN
# runner "anova"/"mutual_information"; both spellings select the same method.
ANOVA_NAMES = {"ANOVA", "anova"}
MI_NAMES = {"MI", "mutual_information"}


def make_selector(name: str, k: int = DEFAULT_CONFIG.selected_features,
                  seed: int = DEFAULT_CONFIG.seed) -> SelectKBest:
    """Unfitted ``SelectKBest`` keeping the ``k`` best features by ``name``.

    Mutual information uses scikit-learn's nearest-neighbor estimator with a
    fixed ``random_state`` so that repeated fits give identical rankings.
    """

    if name in ANOVA_NAMES:
        return SelectKBest(score_func=f_classif, k=k)
    if name in MI_NAMES:
        return SelectKBest(
            score_func=lambda features, labels: mutual_info_classif(
                features, labels, random_state=seed),
            k=k,
        )
    raise ValueError(f"Unknown selector: {name}")
