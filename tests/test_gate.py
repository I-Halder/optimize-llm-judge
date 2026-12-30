"""First-pass quality gates: closed forms, limits, unbiasedness, tuning and the CLI."""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optimize_llm_judge import ScoreTable, error_curve, gate_curve, oracle_curve, random_curve, tune_gate
from optimize_llm_judge.simulate import synthetic_table

INF = math.inf


def brute_force(v, key, passes, k, fallback):
    """Run the gate on every order of one pool; return the mean (error, no-pass indicator, attempts)."""
    err = nop = att = 0.0
    orders = list(itertools.permutations(range(len(v))))
    for order in orders:
        first = order[:k]
        hit = next((j for j, a in enumerate(first) if passes[a]), None)
        if hit is not None:
            err += 1 - v[first[hit]]
            att += hit + 1
            continue
        nop += 1
        att += k
        if fallback == "best":
            top = max(key[a] for a in first)
            err += np.mean([1 - v[a] for a in first if key[a] == top])
    n = len(orders)
    return err / n, nop / n, att / n


def random_table(rng, Q=3, K=5, lower=False):
    gold = rng.choice([0.0, 0.5, 1.0, 1.0], size=(Q, K))       # graded gold
    raw = rng.choice([1.0, 2.0, 3.0, 4.0], size=(Q, K))        # many ties
    raw[rng.random((Q, K)) < 0.15] = np.nan                     # failed judgements
    sizes = rng.integers(3, K + 1, size=Q)
    for q in range(Q):
        gold[q, sizes[q]:] = np.nan                             # unequal pools
    return ScoreTable(gold, {"j": raw}, lower_is_better=["j"] if lower else []), sizes


class ClosedFormsMatchBruteForce(unittest.TestCase):
    def test_every_order_of_small_pools(self):
        rng = np.random.default_rng(0)
        for trial in range(12):
            lower = bool(trial % 2)
            table, sizes = random_table(rng, lower=lower)
            orient = -table.scores["j"] if lower else table.scores["j"]
            fill = np.nanmin(orient)  # missing="min": an unscored answer gets the lowest observed score
            ks = list(range(1, int(sizes.min()) + 1))
            for tau in (-INF, 2.0, 3.0, INF):
                t_or = -tau if lower else tau
                for fallback in ("escalate", "best"):
                    g = gate_curve(table, "j", tau, ks, fallback=fallback)
                    for q in range(table.Q):
                        n = sizes[q]
                        v, o = table.gold[q, :n], orient[q, :n]
                        scored = ~np.isnan(o)
                        key = np.where(scored, o, fill)
                        passes = scored & (np.where(scored, o, -INF) >= t_or)
                        for i, k in enumerate(ks):
                            want = brute_force(v, key, passes, k, fallback)
                            got = (g.per_question["error"][q, i], g.per_question["no_pass"][q, i], g.per_question["attempts"][q, i])
                            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12,
                                                       err_msg=f"trial={trial} tau={tau} fallback={fallback} q={q} k={k}")

    def test_unscored_attempts_never_pass(self):
        gold = np.array([[1.0, 0.0, 1.0, 1.0]])
        table = ScoreTable(gold, {"j": np.full((1, 4), np.nan)})
        for tau in (-INF, 0.0, INF):
            g = gate_curve(table, "j", tau, [1, 2, 4])
            np.testing.assert_allclose(g.no_pass, 1.0)
            np.testing.assert_allclose(g.error, 0.0)


class Limits(unittest.TestCase):
    def setUp(self):
        self.table = synthetic_table(60, 8, seed=3)
        self.ks = list(range(1, 9))

    def test_infinite_threshold_with_best_fallback_is_best_of_k(self):
        g = gate_curve(self.table, "aligned", INF, self.ks, fallback="best")
        c = error_curve(self.table, "aligned", T=0, k=self.ks)
        np.testing.assert_allclose(g.per_question["error"], c.per_question, rtol=0, atol=1e-12)
        np.testing.assert_allclose(g.attempts, self.ks)
        np.testing.assert_allclose(g.no_pass, 1.0)

    def test_infinite_threshold_with_escalation_escalates_everything(self):
        g = gate_curve(self.table, "aligned", INF, self.ks)
        np.testing.assert_allclose(g.error, 0.0)
        np.testing.assert_allclose(g.no_pass, 1.0)
        np.testing.assert_allclose(g.attempts, self.ks)

    def test_minus_infinite_threshold_accepts_the_first_attempt(self):
        r = random_curve(self.table, self.ks)
        for fallback in ("escalate", "best"):
            g = gate_curve(self.table, "hackable", -INF, self.ks, fallback=fallback)
            np.testing.assert_allclose(g.per_question["error"], r.per_question, rtol=0, atol=1e-12)
            np.testing.assert_allclose(g.attempts, 1.0)
            np.testing.assert_allclose(g.no_pass, 0.0)

    def test_gold_judge_at_threshold_one_gives_one_minus_pass_at_k(self):
        t = ScoreTable(self.table.gold, {"gold_copy": self.table.gold.copy()})
        g = gate_curve(t, "gold_copy", 1.0, self.ks)
        o = oracle_curve(t, self.ks)  # binary gold: 1 - pass@k
        np.testing.assert_allclose(g.per_question["no_pass"], o.per_question, rtol=0, atol=1e-12)

    def test_lower_is_better_mirrors_higher_is_better(self):
        s = self.table.scores["aligned"]
        a = ScoreTable(self.table.gold, {"j": s})
        b = ScoreTable(self.table.gold, {"j": -s}, lower_is_better=["j"])
        for tau in (3.0, 5.0, 7.5):
            for fallback in ("escalate", "best"):
                ga = gate_curve(a, "j", tau, self.ks, fallback=fallback)
                gb = gate_curve(b, "j", -tau, self.ks, fallback=fallback)
                for m in ("error", "no_pass", "attempts"):
                    np.testing.assert_allclose(ga.per_question[m], gb.per_question[m], rtol=0, atol=1e-12)

    def test_accepted_error_is_the_share_of_wrong_answers_among_accepted_ones(self):
        g = gate_curve(self.table, "aligned", 6.0, self.ks)
        want = g.per_question["accepted_wrong"].mean(axis=0) / (1 - g.per_question["no_pass"].mean(axis=0))
        np.testing.assert_allclose(g.accepted_error, want, rtol=1e-12)
        rec = g.at(4)
        self.assertEqual(rec["k"], 4)
        self.assertAlmostEqual(rec["error"], float(g.error[3]))


# population of attempt types: (judge score, gold value, probability); ties in score, a fractional gold value
TYPES = np.array([
    [0.0, 0.0, 0.25],
    [1.0, 1.0, 0.20],
    [1.0, 0.0, 0.15],
    [2.0, 1.0, 0.10],
    [2.0, 0.5, 0.15],
    [3.0, 0.0, 0.15],
])
S, V, P = TYPES.T


def exact_targets(tau, k):
    """Error with each fallback, no-pass probability and mean attempts for k fresh attempts."""
    passes = S >= tau
    pi = P[passes].sum()
    no_pass = (1 - pi) ** k
    attempts = sum((1 - pi) ** j for j in range(k))
    wrong_given_pass = (P[passes] * (1 - V[passes])).sum() / pi if pi > 0 else 0.0
    accepted_wrong = (1 - no_pass) * wrong_given_pass
    fails = np.flatnonzero(~passes)
    fallback = 0.0
    for counts in itertools.product(range(k + 1), repeat=len(fails)):
        if sum(counts) != k:
            continue
        n = np.array(counts)
        prob = math.factorial(k) / np.prod([math.factorial(c) for c in counts]) * np.prod(P[fails] ** n)
        present = n > 0
        top = S[fails][present].max()
        at_top = present & (S[fails] == top)
        fallback += prob * (1 - (n[at_top] * V[fails][at_top]).sum() / n[at_top].sum())
    return {"escalate": accepted_wrong, "best": accepted_wrong + fallback, "no_pass": no_pass, "attempts": attempts}


class UnbiasedForFreshAttempts(unittest.TestCase):
    def test_pool_estimates_match_the_exact_values(self):
        rng = np.random.default_rng(1)
        Q, K = 4000, 6
        types = rng.choice(len(TYPES), size=(Q, K), p=P)
        table = ScoreTable(V[types], {"j": S[types]})
        for tau in (1.0, 2.0, 3.0):
            for fallback in ("escalate", "best"):
                g = gate_curve(table, "j", tau, [1, 2, 4, 6], fallback=fallback)
                for i, k in enumerate([1, 2, 4, 6]):
                    want = exact_targets(tau, k)
                    for m, target in (("error", want[fallback]), ("no_pass", want["no_pass"]), ("attempts", want["attempts"])):
                        mean, se = getattr(g, m)[i], getattr(g, f"{m}_se")[i]
                        self.assertLess(abs(mean - target), 4 * se + 1e-12, f"{m} tau={tau} {fallback} k={k}")


class Tuning(unittest.TestCase):
    def setUp(self):
        self.table = synthetic_table(200, 8, seed=5)

    def test_grid_counts_only_distinct_tuning_scores(self):
        table = synthetic_table(20, 4, seed=0)
        with self.assertNoLogs("optimize_llm_judge.gate", level="INFO"):
            result = tune_gate(table, "aligned", fallback="best", holdout=0.5)
        self.assertEqual(result.settings["n_distinct_scores"], 40)
        self.assertFalse(result.settings["grid_thinned"])

    def test_explicit_thresholds_skip_grid_sampling(self):
        with self.assertNoLogs("optimize_llm_judge.gate", level="INFO"):
            result = tune_gate(self.table, "aligned", fallback="best", thresholds=range(55))
        self.assertEqual(result.settings["thresholds"], list(range(55)))
        self.assertNotIn("n_distinct_scores", result.settings)
        self.assertNotIn("grid_thinned", result.settings)

    def test_choice_is_the_best_feasible_setting_and_one_se_is_cheaper(self):
        res = tune_gate(self.table, "aligned", max_escalation=0.2, max_attempts=3)
        feasible = [r for r in res.table if r["no_pass"] <= 0.2 + 1e-12 and r["attempts"] <= 3 + 1e-12]
        self.assertAlmostEqual(res.best["error"], min(r["error"] for r in feasible), places=12)
        self.assertLessEqual(res.best["no_pass"], 0.2 + 1e-12)
        self.assertLessEqual(res.best["attempts"], 3 + 1e-12)
        self.assertLessEqual(res.one_se["error"], res.best["error"] + res.best["error_se"] + 1e-12)
        self.assertLessEqual(res.one_se["attempts"], res.best["attempts"] + 1e-12)

    def test_costs_trade_errors_against_attempts(self):
        free = tune_gate(self.table, "aligned", fallback="best")
        costly = tune_gate(self.table, "aligned", fallback="best", cost_per_attempt=0.05)
        self.assertLessEqual(costly.best["attempts"], free.best["attempts"])
        self.assertGreaterEqual(costly.best["error"], free.best["error"] - 1e-12)

    def test_constraints_that_no_setting_meets_raise(self):
        with self.assertRaisesRegex(ValueError, "no setting meets"):
            tune_gate(self.table, "aligned", thresholds=[INF], max_escalation=0.5)
        with self.assertRaisesRegex(ValueError, "max_escalation or cost_per_escalation"):
            tune_gate(self.table, "aligned")
        with self.assertRaisesRegex(ValueError, "fallback"):
            tune_gate(self.table, "aligned", fallback="retry", max_escalation=0.1)
        with self.assertRaises(KeyError):
            gate_curve(self.table, "nope", 1.0)

    def test_holdout_re_evaluates_the_choice_with_baselines(self):
        res = tune_gate(self.table, "aligned", max_escalation=0.15, holdout=0.3, seed=2)
        self.assertEqual(set(res.holdout), {"best", "one_se", "one_attempt", "best_of_k"})
        self.assertEqual(res.settings["n_tune_questions"] + res.settings["n_holdout_questions"], 200)
        self.assertEqual(res.holdout["best_of_k"]["k"], res.best["k"])
        self.assertAlmostEqual(res.holdout["best_of_k"]["attempts"], res.best["k"])
        self.assertAlmostEqual(res.holdout["one_attempt"]["attempts"], 1.0)
        self.assertLess(res.holdout["best"]["error"], res.holdout["one_attempt"]["error"])

    def test_frontier_is_not_dominated(self):
        res = tune_gate(self.table, "hackable", max_escalation=0.3)
        front = res.frontier()
        xs = [r["no_pass"] for r in front]
        ys = [r["error"] for r in front]
        self.assertEqual(xs, sorted(xs))
        self.assertTrue(all(b < a for a, b in zip(ys, ys[1:])))
        for r in res.table:  # every setting is matched or beaten on both axes by a frontier setting
            self.assertTrue(any(f["no_pass"] <= r["no_pass"] + 1e-12 and f["error"] <= r["error"] + 1e-12 for f in front))
        for f in front:  # and no setting beats a frontier setting on both axes
            self.assertFalse(any(r["no_pass"] < f["no_pass"] - 1e-12 and r["error"] < f["error"] - 1e-12 for r in res.table))


class GateCommand(unittest.TestCase):
    def run_cli(self, argv):
        from optimize_llm_judge.cli import main

        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = main(argv)
        return code, out.getvalue()

    def test_reports_only_thinned_grids(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d, "scores.jsonl"))
            for n in (50, 51):
                with self.subTest(n=n):
                    scores = (np.arange(52) % n).reshape(13, 4)
                    table = ScoreTable((scores >= 25).astype(float), {"j": scores.astype(float)})
                    table.to_jsonl(path)
                    capture = self.assertLogs if n > 50 else self.assertNoLogs
                    with capture("optimize_llm_judge.gate", level="INFO") as logs:
                        code, out = self.run_cli(["gate", path, "--judge", "j", "--fallback", "best", "--json"])
                    self.assertEqual(code, 0)
                    settings = json.loads(out[out.index("{"):])["settings"]
                    self.assertEqual(settings["n_distinct_scores"], n)
                    self.assertEqual(settings["grid_thinned"], n > 50)
                    self.assertIn("thresholds tried=52", out)
                    if n > 50:
                        self.assertEqual(len(logs.records), 1)
                        self.assertIn("from 51 distinct scores", out)
                        self.assertIn("--thresholds", out)
                    else:
                        self.assertNotIn("distinct scores", out)

    def test_writes_the_grid_the_summary_and_the_plot(self):
        import matplotlib

        matplotlib.use("Agg")
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                synthetic_table(80, 8, seed=0).to_jsonl("scores.jsonl")
                code, out = self.run_cli(["gate", "scores.jsonl", "--judge", "aligned", "--max-escalation", "0.2",
                                          "--holdout", "0.3", "--out", "gate", "--json"])
                self.assertEqual(code, 0)
                self.assertIn("chosen: threshold=", out)
                self.assertIn("one attempt, no gate", out)
                for name in ("gate_grid.csv", "gate_summary.json", "gate_tradeoff.png"):
                    self.assertTrue(Path("gate", name).exists(), name)
                summary = json.loads(Path("gate/gate_summary.json").read_text())
                self.assertLessEqual(summary["best"]["no_pass"], 0.2 + 1e-12)
                code, out = self.run_cli(["gate", "scores.jsonl", "--judge", "aligned", "--fallback", "best", "--max-attempts", "2"])
                self.assertEqual(code, 0)
                self.assertIn("fell back to the best attempt", out)
                code, _ = self.run_cli(["gate", "scores.jsonl", "--judge", "nope", "--max-escalation", "0.1"])
                self.assertEqual(code, 2)
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
