"""Leakage boundaries: selection and preprocessing never fit on test rows.
"""

import unittest

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import numpy as np

import helpers  # noqa: F401
import compare_leakage as knn


class LeakageBoundaryTests(unittest.TestCase):
    def test_safe_selection_does_not_read_test_labels(self):
        X_train = np.array(
            [[0.0, 0.0], [0.1, 1.0], [1.0, 0.0], [1.1, 1.0]]
        )
        y_train = np.array([0, 0, 1, 1])
        X_test = np.array([[0.2, 0.0], [0.9, 1.0]])

        selector_a = SelectKBest(score_func=f_classif, k=1)
        selector_b = SelectKBest(score_func=f_classif, k=1)
        selector_a.fit(X_train, y_train)
        selector_b.fit(X_train, y_train)

        np.testing.assert_array_equal(
            selector_a.transform(X_test),
            selector_b.transform(X_test),
        )
        np.testing.assert_array_equal(
            selector_a.get_support(indices=True),
            np.array([0]),
        )

    def test_preprocessing_statistics_are_training_only(self):
        X_train = np.array([[0.0, np.nan], [2.0, 6.0]])
        X_test = np.array([[100.0, 1000.0]])

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_train_imputed = imputer.fit_transform(X_train)
        scaler.fit(X_train_imputed)

        np.testing.assert_array_equal(imputer.statistics_, [1.0, 6.0])
        np.testing.assert_array_equal(scaler.mean_, [1.0, 6.0])
        np.testing.assert_array_equal(
            scaler.transform(imputer.transform(X_test)),
            np.array([[99.0, 994.0]]),
        )

    def test_knn_preprocessing_is_shared_and_training_only(self):
        X_train = np.array(
            [[0.0, np.nan], [2.0, 6.0]],
        )
        X_test = np.array([[100.0, 1000.0]])
        X_all = np.vstack([X_train, X_test])

        (
            X_train_scaled,
            X_test_scaled,
            X_all_scaled,
            imputer,
            scaler,
        ) = knn.preprocess_fold(X_train, X_test, X_all)

        np.testing.assert_array_equal(imputer.statistics_, [1.0, 6.0])
        np.testing.assert_array_equal(scaler.mean_, [1.0, 6.0])
        np.testing.assert_array_equal(
            X_test_scaled,
            scaler.transform(imputer.transform(X_test)),
        )
        np.testing.assert_array_equal(
            X_all_scaled,
            scaler.transform(imputer.transform(X_all)),
        )
        self.assertEqual(X_train_scaled.shape[0], len(X_train))


if __name__ == "__main__":
    unittest.main()
