"""k-NN pipeline: safe and leaky conditions differ only in the selection labels.
"""

import unittest

import numpy as np

import helpers  # noqa: F401
from experiment_config import DEFAULT_CONFIG
import compare_leakage as knn


class KnnConditionTests(unittest.TestCase):
    def test_knn_conditions_differ_only_in_selection_labels(self):
        X_train = np.array(
            [[0.0, 0.0], [0.1, 1.0], [1.0, 0.0], [1.1, 1.0]],
        )
        X_test = np.array([[0.2, 0.0], [0.9, 1.0]])
        X_all = np.vstack([X_train, X_test])
        y_train = np.array([0, 0, 1, 1])
        y_all = np.concatenate([y_train, [1, 0]])
        (
            X_train_scaled,
            X_test_scaled,
            X_all_scaled,
            _imputer,
            _scaler,
        ) = knn.preprocess_fold(X_train, X_test, X_all)

        selector_labels = []
        classifier_fit_rows = []
        classifier_predict_rows = []

        class RecordingSelector:
            def fit(self, features, labels):
                selector_labels.append(np.array(labels, copy=True))
                self._indices = np.array([0])
                return self

            def get_support(self, indices=False):
                if indices:
                    return self._indices
                return np.array([True, False])

        class RecordingClassifier:
            def fit(self, features, labels):
                classifier_fit_rows.append((features.copy(), labels.copy()))
                return self

            def predict(self, features):
                classifier_predict_rows.append(features.copy())
                return np.zeros(features.shape[0], dtype=int)

        original_selector_factory = knn.make_selector
        original_classifier_factory = knn.make_knn_classifier
        knn.make_selector = lambda method: RecordingSelector()
        knn.make_knn_classifier = lambda: RecordingClassifier()
        try:
            safe_predictions, safe_indices = knn.fit_knn_condition(
                X_train_scaled,
                X_test_scaled,
                y_train,
                X_train_scaled,
                y_train,
                "anova",
            )
            leaky_predictions, leaky_indices = knn.fit_knn_condition(
                X_train_scaled,
                X_test_scaled,
                y_train,
                X_all_scaled,
                y_all,
                "anova",
            )
        finally:
            knn.make_selector = original_selector_factory
            knn.make_knn_classifier = original_classifier_factory

        np.testing.assert_array_equal(selector_labels[0], y_train)
        np.testing.assert_array_equal(selector_labels[1], y_all)
        np.testing.assert_array_equal(safe_indices, leaky_indices)
        self.assertEqual(len(safe_predictions), len(X_test))
        self.assertEqual(len(leaky_predictions), len(X_test))
        self.assertEqual(len(classifier_fit_rows), 2)
        self.assertTrue(
            all(len(labels) == len(y_train) for _, labels in classifier_fit_rows)
        )
        self.assertTrue(
            all(
                len(features) == len(X_test)
                for features in classifier_predict_rows
            )
        )

    def test_knn_classifier_settings_are_shared_without_second_scaler(self):
        classifier = knn.make_knn_classifier()

        self.assertIsInstance(classifier, knn.KNeighborsClassifier)
        self.assertEqual(
            classifier.n_neighbors,
            DEFAULT_CONFIG.knn_neighbors,
        )
        self.assertEqual(knn.K_FEATURES, DEFAULT_CONFIG.selected_features)


if __name__ == "__main__":
    unittest.main()
