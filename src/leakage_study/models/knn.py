"""k-NN pipeline: training-fold imputation and standardization, top-k selection, 3-NN."""

from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from leakage_study.config import DEFAULT_CONFIG
from leakage_study.selection.univariate import make_selector


def make_knn_classifier() -> KNeighborsClassifier:
    """Create the classifier shared by both selection conditions."""

    return KNeighborsClassifier(n_neighbors=DEFAULT_CONFIG.knn_neighbors)


def preprocess_fold(X_train, X_test, X_all):
    """Fit preprocessing on training data and transform all fold views.

    Returns ``(X_train_scaled, X_test_scaled, X_all_scaled, imputer, scaler)``.
    ``X_all`` is only transformed, never used for fitting.
    """

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    X_all_imputed = imputer.transform(X_all)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)
    X_all_scaled = scaler.transform(X_all_imputed)
    return X_train_scaled, X_test_scaled, X_all_scaled, imputer, scaler


def fit_knn_condition(X_train_scaled, X_test_scaled, y_train, selection_features,
                      selection_labels, method, selector_factory=make_selector,
                      classifier_factory=make_knn_classifier):
    """Select features, then fit k-NN using training observations only.

    The selector is fitted on ``selection_features``/``selection_labels``:
    the training fold in the safe condition, every sample in the leaky one.
    The classifier always sees the training rows only. The factories can be
    replaced to observe what each step receives.
    """

    selector = selector_factory(method)
    selector.fit(selection_features, selection_labels)
    selected_indices = selector.get_support(indices=True)

    classifier = classifier_factory()
    classifier.fit(X_train_scaled[:, selected_indices], y_train)
    predictions = classifier.predict(X_test_scaled[:, selected_indices])
    return predictions, selected_indices
