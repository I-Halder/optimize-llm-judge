import math
import unittest

import numpy as np

from optimize_llm_judge.analysis import error_curve, oracle_curve, paired_difference, random_curve, simplex_grid, temperature_sweep, tune
from optimize_llm_judge.data import ScoreTable
from optimize_llm_judge.estimators import subset_expectation
from optimize_llm_judge.selection import expected_gold, normalize_weights
from optimize_llm_judge.simulate import synthetic_table


class TestSelectionRules(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.v = (rng.random((20, 10)) < 0.5).astype(float)
        self.s1 = rng.integers(0, 11, (20, 10)).astype(float)
        self.s2 = rng.normal(0, 2, (20, 10))
        self.ks = [1, 3, 6, 10]

    def test_mixture_is_linear_in_weights(self):
        e1 = expected_gold(self.v, [self.s1], 0.5, self.ks)
        e2 = expected_gold(self.v, [self.s2], 2.0, self.ks)
        for lam in (0.0, 0.3, 0.75, 1.0):
            mix = expected_gold(self.v, [self.s1, self.s2], [0.5, 2.0], self.ks, weights=[lam, 1 - lam]) if 0 < lam < 1 else None
            if mix is not None:
                np.testing.assert_allclose(mix, lam * e1 + (1 - lam) * e2, atol=1e-12)

    def test_product_common_T_is_softmax_of_weighted_average(self):
        w = [0.25, 0.75]
        prod = expected_gold(self.v, [self.s1, self.s2], 0.8, self.ks, weights=w, combine="product")
        ref = subset_expectation(self.v, 0.25 * self.s1 + 0.75 * self.s2, 0.8, self.ks)
        np.testing.assert_allclose(prod, ref, atol=1e-12)
        hard = expected_gold(self.v, [self.s1, self.s2], 0.0, self.ks, weights=w, combine="product")
        np.testing.assert_allclose(hard, subset_expectation(self.v, 0.25 * self.s1 + 0.75 * self.s2, 0.0, self.ks), atol=1e-12)

    def test_product_only_ratios_matter(self):
        a = expected_gold(self.v, [self.s1, self.s2], [0.5, 2.0], self.ks, weights=[1, 1], combine="product")
        z = 0.5 * self.s1 / 0.5 + 0.5 * self.s2 / 2.0
        np.testing.assert_allclose(a, subset_expectation(self.v, z, 1.0, self.ks), atol=1e-12)
        # lambda = (1/4, 3/4), T = (0.5, 1.5) and lambda = (1/2, 1/2), T = (1, 1) give the same lambda_j / T_j
        c = expected_gold(self.v, [self.s1, self.s2], [0.5, 1.5], self.ks, weights=[1, 3], combine="product")
        d = expected_gold(self.v, [self.s1, self.s2], [1.0, 1.0], self.ks, weights=[1, 1], combine="product")
        np.testing.assert_allclose(c, d, atol=1e-10)

    def test_product_rejects_mixed_zero_temperature(self):
        with self.assertRaises(ValueError):
            expected_gold(self.v, [self.s1, self.s2], [0.0, 1.0], self.ks, combine="product")

    def test_reduces_to_the_delta_definition(self):
        # one judge, binary gold, all K answers: delta = -sum_i softmax(r/T)_i v_i
        T = 2.0
        K = self.v.shape[1]
        w = np.exp((self.s1 - self.s1.max(1, keepdims=True)) / T)
        delta_ref = -np.mean((w * self.v).sum(1) / w.sum(1))
        e = expected_gold(self.v, [self.s1], T, [K])
        self.assertAlmostEqual(-float(np.mean(e)), delta_ref, places=10)

    def test_no_judges_is_uniform(self):
        e = expected_gold(self.v, [], None, self.ks)
        np.testing.assert_allclose(e, np.repeat(self.v.mean(1, keepdims=True), len(self.ks), 1))

    def test_weights_validation(self):
        np.testing.assert_allclose(normalize_weights(None, 4), 0.25)
        np.testing.assert_allclose(normalize_weights([2, 6], 2), [0.25, 0.75])
        for bad in ([1, -1], [0, 0], [1, 2, 3]):
            with self.assertRaises(ValueError):
                normalize_weights(bad, 2)


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.t = synthetic_table(120, 16, seed=3)

    def test_curve_statistics(self):
        c = error_curve(self.t, "aligned", 0.0, [1, 4, 16])
        per_q = 1.0 - subset_expectation(self.t.gold, self.t.scores["aligned"], 0.0, [1, 4, 16])
        np.testing.assert_allclose(c.mean, per_q.mean(0))
        np.testing.assert_allclose(c.se, per_q.std(0, ddof=1) / math.sqrt(120))
        np.testing.assert_allclose(c.delta, c.mean - 1)
        self.assertEqual(c.to_records()[0]["k"], 1)

    def test_oracle_bounds_judges_at_T0(self):
        o = oracle_curve(self.t, [1, 2, 8, 16])
        for j in self.t.judges:
            c = error_curve(self.t, j, 0.0, [1, 2, 8, 16])
            self.assertTrue(np.all(o.mean <= c.mean + 1e-12))
        r = random_curve(self.t, [1, 16])
        self.assertAlmostEqual(r.mean[0], r.mean[1])
        self.assertAlmostEqual(r.mean[0], o.mean[0])

    def test_sweep_and_best(self):
        sw = temperature_sweep(self.t, "hackable", [0.0, 0.5, math.inf], [1, 2, 4, 8, 16])
        self.assertEqual(sw.per_question.shape, (3, 120, 5))
        b = sw.best()
        self.assertAlmostEqual(b["error"], float(np.nanmin(sw.mean)))
        b1 = sw.best(one_se=True)
        self.assertLessEqual(b1["k"], b["k"])
        np.testing.assert_allclose(sw.curve(math.inf).mean, sw.curve(math.inf).mean[0])

    def test_tune_mixture_is_a_vertex_and_holdout(self):
        tr = tune(self.t, ["aligned", "hackable"], k=[1, 2, 4, 8, 16], T_grid=[0.0, 1.0], weight_step=0.5, holdout=0.4, seed=1)
        self.assertIn(tuple(tr.best["weights"]), [(1.0, 0.0), (0.0, 1.0)])
        self.assertEqual(tr.settings["n_holdout_questions"] + tr.settings["n_tune_questions"], 120)
        self.assertIn("best", tr.holdout)
        best_single = min(r["error"] for r in tr.table if r["weights"] in ((1.0, 0.0), (0.0, 1.0)))
        self.assertAlmostEqual(tr.best["error"], best_single)

    def test_tune_product(self):
        tr = tune(self.t, ["aligned", "hackable"], k=[1, 4, 16], T_grid=[0.0, 1.0], combine="product", weight_step=0.5)
        self.assertEqual(len(tr.table), 3 * 2 * 3)
        self.assertEqual(tr.best["combine"], "product")

    def test_paired_difference(self):
        a = error_curve(self.t, "aligned", 0.0, [1, 8])
        b = error_curve(self.t, "hackable", 0.0, [1, 8])
        d = paired_difference(a, b)
        np.testing.assert_allclose(d["diff"], a.mean - b.mean, atol=1e-12)
        self.assertAlmostEqual(float(d["diff"][0]), 0.0, places=12)

    def test_simplex_grid(self):
        self.assertEqual(len(simplex_grid(3, 0.25)), 15)
        self.assertEqual(simplex_grid(1, 0.5), [(1.0,)])
        with self.assertRaises(ValueError):
            simplex_grid(2, 0.3)

    def test_k_validation(self):
        with self.assertRaises(ValueError):
            error_curve(self.t, "aligned", 0.0, [17])

    def test_lower_is_better_orientation(self):
        t2 = ScoreTable(self.t.gold, {"neg": -self.t.scores["aligned"]}, lower_is_better=["neg"])
        a = error_curve(self.t, "aligned", 0.5, [1, 4])
        b = error_curve(t2, "neg", 0.5, [1, 4])
        np.testing.assert_allclose(a.mean, b.mean, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
