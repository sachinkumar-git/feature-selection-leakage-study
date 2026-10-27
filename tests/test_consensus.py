"""Consensus construction, deterministic selection and the empty-set fallback.

Synthetic fixtures are test inputs only, never research results.
"""

import unittest

from sklearn.feature_selection import SelectKBest
import numpy as np

from helpers import ranks_from_sets, synthetic_problem
import consensus_selection as cs


class ConsensusConstructionTests(unittest.TestCase):
    def test_required_counts_for_the_grid(self):
        self.assertEqual([cs.required_count(t, 5) for t in (0.4, 0.6, 0.8, 1.0)],
                         [2, 3, 4, 5])
        for tau in (0.0, -0.1, 1.01):
            with self.assertRaises(ValueError):
                cs.required_count(tau, 5)

    def test_threshold_counts_inner_sets(self):
        sets = [{0, 1, 2}, {0, 1, 3}, {0, 2, 4}, {0, 1, 5}, {0, 6, 7}]
        ranks = ranks_from_sets(sets, 10)
        subset = cs.build_consensus(ranks, k=3, tau=0.6)
        self.assertEqual(subset.indices.tolist(), [0, 1])
        self.assertEqual(subset.counts[:3].tolist(), [5, 3, 2])
        self.assertEqual(subset.required, 3)
        self.assertFalse(subset.fallback_used)
        self.assertEqual(cs.build_consensus(ranks, 3, 1.0).indices.tolist(), [0])
        self.assertEqual(cs.build_consensus(ranks, 3, 0.4).indices.tolist(), [0, 1, 2])

    def test_size_is_variable_and_may_exceed_k(self):
        sets = [{0, 1}, {0, 2}, {1, 2}, {3, 4}, {3, 4}]
        subset = cs.build_consensus(ranks_from_sets(sets, 6), k=2, tau=0.4)
        self.assertEqual(subset.indices.tolist(), [0, 1, 2, 3, 4])
        self.assertGreater(len(subset.indices), 2)

    def test_higher_threshold_gives_nested_subsets(self):
        rng = np.random.default_rng(3)
        ranks = np.vstack([cs.rank_scores(rng.normal(size=60)) for _ in range(5)])
        for k in (5, 10, 20):
            previous = None
            for tau in (0.4, 0.6, 0.8, 1.0):
                current = set(cs.build_consensus(ranks, k, tau).indices)
                if previous is not None and current:
                    self.assertLessEqual(current, previous)
                previous = current

    def test_invalid_inputs_raise(self):
        ranks = ranks_from_sets([{0}, {1}], 4)
        with self.assertRaises(ValueError):
            cs.build_consensus(ranks, k=0, tau=0.6)
        with self.assertRaises(ValueError):
            cs.build_consensus(ranks[0], k=1, tau=0.6)


class DeterministicSelectionTests(unittest.TestCase):
    def test_top_k_matches_select_k_best_with_ties_and_nan(self):
        rng = np.random.default_rng(1)
        scores = rng.integers(0, 6, size=50).astype(float)  # many ties
        scores[[3, 17]] = np.nan
        ranks = cs.rank_scores(scores)
        for k in (1, 5, 10, 25, 49):
            selector = SelectKBest(lambda X, y: scores, k=k).fit(
                np.zeros((4, 50)), [0, 1, 0, 1])
            np.testing.assert_array_equal(
                cs.top_k(ranks, k), selector.get_support(indices=True))

    def test_ranks_are_a_permutation_and_reproducible(self):
        scores = np.array([0.5, 0.5, 2.0, -1.0, 0.5])
        ranks = cs.rank_scores(scores)
        self.assertEqual(sorted(ranks.tolist()), list(range(5)))
        # Ties favour the higher column index, as in SelectKBest.
        self.assertEqual(ranks.tolist(), [3, 2, 0, 4, 1])
        np.testing.assert_array_equal(ranks, cs.rank_scores(scores))

    def test_inner_splits_are_deterministic_stratified_partitions(self):
        _, y = synthetic_problem()
        first = cs.make_inner_splits(y, 5, seed=43)
        second = cs.make_inner_splits(y, 5, seed=43)
        validation = np.concatenate([val for _, val in first])
        self.assertEqual(sorted(validation.tolist()), list(range(len(y))))
        for (a_train, a_val), (b_train, b_val) in zip(first, second):
            np.testing.assert_array_equal(a_train, b_train)
            np.testing.assert_array_equal(a_val, b_val)
            self.assertFalse(set(a_train) & set(a_val))
            self.assertIn(int(y[a_val].sum()), (2, 3))

    def test_inner_ranks_are_reproducible_for_both_selectors(self):
        X, y = synthetic_problem()
        splits = cs.make_inner_splits(y, 5, seed=7)
        for selector in cs.SELECTORS:
            for space in ("unscaled", "scaled"):
                first = cs.inner_ranks(X, y, selector, space, splits, seed=42)
                second = cs.inner_ranks(X, y, selector, space, splits, seed=42)
                np.testing.assert_array_equal(first, second)
                self.assertEqual(first.shape, (5, X.shape[1]))


class EmptySetFallbackTests(unittest.TestCase):
    def test_disjoint_sets_trigger_the_fallback_truncated_to_k(self):
        sets = [{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}]
        ranks = ranks_from_sets(sets, 12)
        subset = cs.build_consensus(ranks, k=2, tau=1.0)
        self.assertTrue(subset.fallback_used)
        self.assertEqual(subset.max_count, 1)
        self.assertEqual(len(subset.indices), 2)
        # Ten features tie on count 1; each was rank 0 or 1 in its own set
        # and low elsewhere, so the smallest mean ranks are the rank-0
        # features. Equal mean ranks fall back to the lower column index.
        mean_rank = ranks[:, :10].mean(axis=0)
        expected = sorted(np.lexsort((np.arange(10), mean_rank))[:2].tolist())
        self.assertEqual(subset.indices.tolist(), expected)
        np.testing.assert_array_equal(subset.indices,
                                      cs.build_consensus(ranks, 2, 1.0).indices)

    def test_fallback_keeps_all_features_at_the_maximum_count(self):
        sets = [{0, 1, 2}, {0, 1, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}]
        subset = cs.build_consensus(ranks_from_sets(sets, 15), k=3, tau=0.8)
        self.assertTrue(subset.fallback_used)
        self.assertEqual(subset.max_count, 2)
        self.assertEqual(subset.indices.tolist(), [0, 1])

    def test_no_fallback_when_threshold_is_met(self):
        sets = [{0, 1}] * 5
        subset = cs.build_consensus(ranks_from_sets(sets, 4), k=2, tau=1.0)
        self.assertFalse(subset.fallback_used)
        self.assertEqual(subset.indices.tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
