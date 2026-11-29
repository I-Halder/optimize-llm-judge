"""One pool of K answers per question vs independent batches of k answers.

The package estimates best-of-k quantities from a single pool of K i.i.d. answers by averaging over all
subsets of size k. These tests check that the estimate has the same expectation as drawing a fresh,
independent batch of k answers for every k: the exact value for independent batches is computed by
enumerating batch compositions of a discrete population (with tied judge scores, tied scores with
different gold values, and a fractional gold value), and compared with the package's estimate averaged
over many simulated pools.
"""
from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from optimize_llm_judge import ScoreTable, error_curve, oracle_curve

# population of answer types: (score of judge a, score of judge b, gold value, probability)
TYPES = np.array([
    [0.0, 1.0, 0.0, 0.30],
    [1.0, 0.0, 1.0, 0.20],
    [1.0, 2.0, 0.0, 0.15],  # ties type 1 on judge a
    [2.0, 2.0, 1.0, 0.10],  # ties type 2 on judge b
    [2.0, 0.0, 0.5, 0.15],  # ties type 3 on judge a, fractional gold
    [0.0, 1.0, 1.0, 0.10],  # same scores as type 0, different gold
])
SA, SB, V, P = TYPES.T
K = 12
KS = [1, 2, 3, 4, 6, 8, 12]


def compositions(k, m):
    """All (n_1..n_m) with sum k."""
    for cuts in itertools.combinations(range(k + m - 1), m - 1):
        prev, out = -1, []
        for c in cuts + (k + m - 1,):
            out.append(c - prev - 1)
            prev = c
        yield np.array(out)


def softmax_weights(scores, n, T):
    """Per-answer selection probability for each type present in a batch with type counts n."""
    present = n > 0
    if T == 0:
        top = scores[present].max()
        w = np.where(present & (scores == top), 1.0, 0.0)
    elif math.isinf(T):
        w = present.astype(float)
    else:
        z = np.where(present, scores / T, -np.inf)
        w = np.exp(z - z[present].max())
    return w / float(np.sum(n * w))


def exact_expected_gold(k, rule):
    """E[gold of the selected answer] for an independent batch of k answers from the population."""
    total = 0.0
    for n in compositions(k, len(P)):
        prob = math.factorial(k) / math.prod(math.factorial(int(x)) for x in n) * float(np.prod(P ** n))
        total += prob * float(np.sum(n * rule(n) * V))
    return total


def simulate_pools(R, seed):
    rng = np.random.default_rng(seed)
    t = rng.choice(len(P), size=(R, K), p=P)
    return ScoreTable.from_arrays(V[t], {"a": SA[t], "b": SB[t]})


class TestPoolMatchesIndependentBatches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = simulate_pools(3000, seed=12345)

    def check(self, curve, rule, label):
        for i, k in enumerate(curve.k):
            exact = 1.0 - exact_expected_gold(int(k), rule)
            est, se = float(curve.mean[i]), float(curve.se[i])
            self.assertLess(abs(est - exact), 4.5 * se + 1e-12,
                            f"{label} k={k}: pooled {est:.5f} vs independent {exact:.5f} (se {se:.5f})")

    def test_oracle_is_pass_at_k(self):
        rule = lambda n: softmax_weights(V, n, 0.0)  # noqa: E731
        self.check(oracle_curve(self.table, KS), rule, "oracle")

    def test_single_judge_temperatures(self):
        for T in (0.0, 0.5, 2.0, math.inf):
            rule = lambda n, T=T: softmax_weights(SA, n, T)  # noqa: E731
            self.check(error_curve(self.table, "a", T, KS), rule, f"judge a, T={T}")

    def test_mixture_of_judges(self):
        w = {"a": 0.3, "b": 0.7}
        T = {"a": 0.0, "b": 2.0}
        rule = lambda n: w["a"] * softmax_weights(SA, n, T["a"]) + w["b"] * softmax_weights(SB, n, T["b"])  # noqa: E731
        self.check(error_curve(self.table, ["a", "b"], T, KS, weights=w, combine="mixture"), rule, "mixture")

    def test_product_of_judges(self):
        w = {"a": 0.6, "b": 0.4}
        rule = lambda n: softmax_weights(w["a"] * SA + w["b"] * SB, n, 0.5)  # noqa: E731
        self.check(error_curve(self.table, ["a", "b"], 0.5, KS, weights=w, combine="product"), rule, "product")

    def test_power_against_with_replacement_estimator(self):
        """The comparison can fail: resampling the pool with replacement, a common shortcut, is rejected at every k >= 2."""
        c = (self.table.gold == 1.0).sum(1)
        p1 = float(P[V == 1.0].sum())
        for k in KS[1:]:
            truth = 1.0 - (1.0 - p1) ** k  # P(an independent batch of k has an answer with gold 1)
            plug_in = 1.0 - (1.0 - c / K) ** k
            subset = np.array([1.0 if K - ci < k else 1.0 - math.comb(K - int(ci), k) / math.comb(K, k) for ci in c])
            se = lambda x: x.std(ddof=1) / math.sqrt(len(x))  # noqa: E731
            self.assertLess((plug_in.mean() - truth) / se(plug_in), -4.5, f"with replacement not detected at k={k}")
            self.assertLess(abs(subset.mean() - truth) / se(subset), 4.5, f"subset average at k={k}")

    def test_enumeration_matches_direct_sampling(self):
        """The exact reference itself, against brute-force independent batches."""
        rng = np.random.default_rng(7)
        for k, T in ((3, 0.0), (8, 0.5)):
            t = rng.choice(len(P), size=(40000, k), p=P)
            vals = []
            for row in t:
                n = np.bincount(row, minlength=len(P))
                vals.append(float(np.sum(n * softmax_weights(SA, n, T) * V)))
            vals = np.array(vals)
            exact = exact_expected_gold(k, lambda n, T=T: softmax_weights(SA, n, T))
            self.assertLess(abs(vals.mean() - exact), 4.5 * vals.std() / math.sqrt(len(vals)))


if __name__ == "__main__":
    unittest.main()
