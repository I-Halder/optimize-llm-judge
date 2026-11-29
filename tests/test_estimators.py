import math
import unittest

import numpy as np

from optimize_llm_judge.estimators import (
    _soft_conditioned_row,
    _soft_shared,
    hard_rank_weights,
    pass_at_k,
    subset_expectation,
)

TEMPS = [0.0, 1e-3, 0.05, 0.3, 1.0, 7.0, 1e4, math.inf]


def _scores(rng, kind, shape):
    if kind == 0:
        return rng.integers(0, 11, shape).astype(float)  # integer judge scores with ties
    if kind == 1:
        return rng.normal(0, 3, shape)  # continuous
    return np.round(rng.normal(0, 1, shape), 1) * 50  # wide range with ties


class TestExactMatchesBruteForce(unittest.TestCase):
    def test_random_pools_all_regimes(self):
        rng = np.random.default_rng(0)
        worst = 0.0
        for trial in range(45):
            K = int(rng.integers(1, 10))
            s = _scores(rng, trial % 3, (3, K))
            v = rng.random((3, K))
            v[:, ::2] = np.round(v[:, ::2])
            ks = list(range(1, K + 1))
            for T in TEMPS:
                e = subset_expectation(v, s, T, ks)
                b = subset_expectation(v, s, T, ks, method="brute")
                worst = max(worst, float(np.max(np.abs(e - b))))
        self.assertLess(worst, 1e-9)

    def test_both_soft_paths(self):
        rng = np.random.default_rng(1)
        for _ in range(25):
            K = int(rng.integers(2, 9))
            z = rng.normal(0, 4, K)
            v = rng.random(K)
            b = subset_expectation(v[None], z[None], 1.0, range(1, K + 1), method="brute")[0]
            np.testing.assert_allclose(_soft_shared(v[None], z[None], K)[0], b, atol=1e-9)
            np.testing.assert_allclose(_soft_conditioned_row(v, z, K), b, atol=1e-9)

    def test_extreme_logit_range(self):
        # range ~ 1e4 forces the conditioned path; check against brute force
        v = np.array([[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.3]])
        s = np.array([[0.0, 1.0, 2.0, 2.0, 5.0, 9.0, 9.5]])
        for T in [1e-3, 2e-3, 0.01]:
            e = subset_expectation(v, s, T, range(1, 8))
            b = subset_expectation(v, s, T, range(1, 8), method="brute")
            np.testing.assert_allclose(e, b, atol=1e-9)


class TestIdentities(unittest.TestCase):
    def test_oracle_equals_pass_at_k(self):
        rng = np.random.default_rng(2)
        K = 20
        V = (rng.random((60, K)) < rng.random((60, 1))).astype(float)
        o = subset_expectation(V, V, 0.0, range(1, K + 1))
        p = pass_at_k(V.sum(1), K, range(1, K + 1))
        np.testing.assert_allclose(o, p, atol=1e-12)

    def test_k1_is_mean_and_kK_is_full_softmax(self):
        rng = np.random.default_rng(3)
        v = rng.random((5, 12))
        s = rng.integers(0, 11, (5, 12)).astype(float)
        for T in [0.0, 0.5, 2.0]:
            e = subset_expectation(v, s, T, [1, 12])
            np.testing.assert_allclose(e[:, 0], v.mean(1), atol=1e-12)
            if T == 0:
                m = s == s.max(1, keepdims=True)
                full = (v * m).sum(1) / m.sum(1)
            else:
                w = np.exp((s - s.max(1, keepdims=True)) / T)
                full = (w * v).sum(1) / w.sum(1)
            np.testing.assert_allclose(e[:, 1], full, atol=1e-10)

    def test_uniform_is_constant(self):
        rng = np.random.default_rng(4)
        v = rng.random((4, 9))
        e = subset_expectation(v, None, None, range(1, 10))
        np.testing.assert_allclose(e, np.repeat(v.mean(1, keepdims=True), 9, 1), atol=1e-14)
        e2 = subset_expectation(v, rng.random((4, 9)), math.inf, range(1, 10))
        np.testing.assert_allclose(e, e2, atol=1e-14)

    def test_rank_weights_sum_to_one(self):
        W = hard_rank_weights(17, range(1, 18))
        np.testing.assert_allclose(W.sum(1), 1.0, atol=1e-12)
        self.assertTrue(np.all(W >= 0))

    def test_oracle_error_non_increasing(self):
        rng = np.random.default_rng(5)
        v = rng.random((30, 16))
        o = subset_expectation(v, v, 0.0, range(1, 17))
        self.assertTrue(np.all(np.diff(o, axis=1) >= -1e-12))

    def test_monte_carlo_agrees(self):
        rng = np.random.default_rng(6)
        v = (rng.random((3, 14)) < 0.5).astype(float)
        s = rng.integers(0, 11, (3, 14)).astype(float)
        for T in [0.0, 0.7]:
            e = subset_expectation(v, s, T, [2, 5, 9])
            m = subset_expectation(v, s, T, [2, 5, 9], method="mc", n_samples=20000, seed=1)
            self.assertLess(float(np.max(np.abs(e - m))), 0.02)

    def test_scale_invariance_of_temperature(self):
        rng = np.random.default_rng(7)
        v, s = rng.random((4, 10)), rng.normal(size=(4, 10))
        a = subset_expectation(v, s, 0.4, range(1, 11))
        b = subset_expectation(v, 3.0 * s + 2.0, 1.2, range(1, 11))
        np.testing.assert_allclose(a, b, atol=1e-10)


class TestMissingAndValidation(unittest.TestCase):
    def test_nan_marks_missing_answers(self):
        rng = np.random.default_rng(8)
        v = rng.random((3, 8))
        s = rng.integers(0, 11, (3, 8)).astype(float)
        v[0, 5:] = np.nan
        s[1, 0] = np.nan
        e = subset_expectation(v, s, 0.5, range(1, 9))
        self.assertTrue(np.isnan(e[0, 5:]).all())
        b0 = subset_expectation(v[:1, :5], s[:1, :5], 0.5, range(1, 6), method="brute")
        np.testing.assert_allclose(e[0, :5], b0[0], atol=1e-9)
        b1 = subset_expectation(v[1:2, 1:], s[1:2, 1:], 0.5, range(1, 8), method="brute")
        np.testing.assert_allclose(e[1, :7], b1[0], atol=1e-9)

    def test_invalid_inputs(self):
        v = np.array([[0.2, 0.9]])
        with self.assertRaises(ValueError):
            subset_expectation(v, v, -1.0, [1])
        with self.assertRaises(ValueError):
            subset_expectation(v, v, 1.0, [0])
        with self.assertRaises(ValueError):
            subset_expectation(np.array([[1.5, 0.0]]), v, 1.0, [1])
        with self.assertRaises(ValueError):
            subset_expectation(v, v, 1.0, [1], method="nope")
        with self.assertRaises(ValueError):
            subset_expectation(v, v, None, [1])

    def test_k_larger_than_pool_gives_nan(self):
        e = subset_expectation(np.array([[1.0, 0.0]]), np.array([[1.0, 2.0]]), 0.0, [1, 2, 3])
        self.assertTrue(math.isnan(e[0, 2]))


if __name__ == "__main__":
    unittest.main()
