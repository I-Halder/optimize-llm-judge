"""The DSPy adapter. Tests that need DSPy run when it is installed (``pip install -e ".[dspy]"``)."""
from __future__ import annotations

import ast
import itertools
import math
import os
import re
import unittest
from pathlib import Path

import numpy as np

from optimize_llm_judge.gate import gate_curve
from optimize_llm_judge.integrations.dspy import _literal, _short_threshold, recommend_best_of_n
from optimize_llm_judge.simulate import synthetic_table

try:
    import dspy
    from dspy.utils import DummyLM
except ImportError:  # optional dependency
    if os.environ.get("OLJ_REQUIRE_DSPY"):  # set by the CI job "integrations", so these tests cannot be skipped silently
        raise
    dspy = None

README = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")


class Recommendation(unittest.TestCase):
    def test_recommends_a_bestofn_line_within_the_limits(self):
        table = synthetic_table(150, 8, seed=2)
        rec = recommend_best_of_n(table, judge="aligned", max_n=6, max_attempts=2.5, holdout=0.3)
        self.assertRegex(rec.code(), r"^dspy\.BestOfN\(module, N=\d+, reward_fn=reward_fn, threshold=[^)]+\)$")
        self.assertLessEqual(rec.N, 6)
        self.assertLessEqual(rec.estimate["attempts"], 2.5 + 1e-12)
        self.assertIn("held out", str(rec))
        self.assertEqual(rec.tune.settings["fallback"], "best")
        cheap = recommend_best_of_n(table, judge="aligned", max_n=6, rule="one_se")
        best = recommend_best_of_n(table, judge="aligned", max_n=6)
        self.assertLessEqual(cheap.estimate["attempts"], best.estimate["attempts"] + 1e-12)
        with self.assertRaises(ValueError):
            recommend_best_of_n(table, judge="aligned", rule="median")

    def test_short_threshold_preserves_each_gate_estimate(self):
        table = synthetic_table(400, 16, seed=0)
        rec = recommend_best_of_n(table, judge="aligned", max_n=8)
        original = rec.tune.best["threshold"]
        self.assertIn("threshold=9.632)", rec.code())
        self.assertLess(len(str(rec.threshold)), len(str(original)))
        before = gate_curve(table, "aligned", original, fallback="best")
        after = gate_curve(table, "aligned", rec.threshold, fallback="best")
        for metric, values in before.per_question.items():
            np.testing.assert_array_equal(values, after.per_question[metric])

    def test_short_threshold_excludes_the_lower_bound(self):
        rewards = np.array([-1.3, -1.23456, np.nan])
        self.assertEqual(_short_threshold(-1.23456, rewards), -1.24)
        for threshold in (math.inf, -math.inf, -1.3):
            self.assertEqual(_short_threshold(threshold, rewards), threshold)

    def test_threshold_literals_are_valid_python(self):
        self.assertEqual(_literal(math.inf), 'float("inf")')
        self.assertEqual(_literal(-math.inf), 'float("-inf")')
        self.assertEqual(_literal(0.75), "0.75")
        for t in (math.inf, -math.inf, 0.75, 7.0):
            self.assertEqual(eval(_literal(t)), t)  # noqa: S307 - literals produced above

    def test_readme_block_is_valid_python_using_the_adapter(self):
        (block,) = [b for b in re.findall(r"```python\n(.*?)```", README, flags=re.S) if "import dspy" in b]
        tree = ast.parse(block)
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "optimize_llm_judge.integrations.dspy"
                    for a in n.names}
        self.assertEqual(imported, {"collect_attempts", "recommend_best_of_n"})


K = 4
# POOL[q][j] = (reward, gold) of attempt j of example q; ties in reward, graded gold
POOL = {
    "q0": [(0.9, 1.0), (0.4, 0.0), (0.9, 0.0), (0.2, 1.0)],
    "q1": [(0.1, 0.0), (0.1, 1.0), (0.5, 0.5), (0.7, 0.0)],
    "q2": [(0.3, 1.0), (0.8, 1.0), (0.6, 0.0), (0.3, 0.0)],
    "q3": [(0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (0.95, 1.0)],
}
ORDERS = list(itertools.permutations(range(K)))


@unittest.skipIf(dspy is None, "needs dspy")
class AgainstDSPy(unittest.TestCase):
    """Run dspy.BestOfN itself on every order of a fixed pool and compare with the estimate."""

    def setUp(self):
        calls = self.calls = {"n": 0, "fail": set()}

        class PoolProgram(dspy.Module):
            """Rollout id r returns attempt ORDERS[r // K][r % K]; BestOfN sets the rollout id on the LM."""

            def __init__(self):
                super().__init__()
                self.predict = dspy.Predict("question -> answer")

            def forward(self, question):
                calls["n"] += 1
                rid = self.predict.lm.kwargs["rollout_id"]
                if rid in calls["fail"]:
                    raise RuntimeError("simulated failure")
                j = ORDERS[rid // K][rid % K]
                reward, gold = POOL[question][j]
                return dspy.Prediction(answer=f"{question}-{j}", reward=reward, gold=gold)

        self.program = PoolProgram()
        self.lm = DummyLM([{"answer": "unused"}])
        self.devset = [dspy.Example(question=q).with_inputs("question") for q in POOL]
        self.reward_fn = lambda args, pred: pred.reward
        self.metric = lambda example, pred, trace=None: pred.gold

    def collect(self, **kw):
        from optimize_llm_judge.integrations.dspy import collect_attempts

        with dspy.context(lm=self.lm):
            return collect_attempts(self.program, self.devset, self.reward_fn, self.metric, n=K, **kw)

    def test_estimate_equals_bestofn_averaged_over_all_orders(self):
        from optimize_llm_judge import gate_curve

        table = self.collect()  # rollout ids 0..K-1 give the pool in its listed order
        np.testing.assert_allclose(table.scores["reward"], [[r for r, _ in POOL[q]] for q in POOL])
        np.testing.assert_allclose(table.gold, [[g for _, g in POOL[q]] for q in POOL])
        for tau in (-math.inf, 0.5, 0.9, math.inf):
            est = gate_curve(table, "reward", tau, range(1, K + 1), fallback="best")
            for i, n_attempts in enumerate(range(1, K + 1)):
                errors, attempts = [], []
                for o in range(len(ORDERS)):
                    for ex in self.devset:
                        self.calls["n"] = 0
                        with dspy.context(lm=self.lm.copy(rollout_id=o * K)):
                            best_of_n = dspy.BestOfN(self.program, N=n_attempts, reward_fn=self.reward_fn, threshold=tau)
                            pred = best_of_n(**ex.inputs())
                        errors.append(1 - pred.gold)
                        attempts.append(self.calls["n"])
                self.assertAlmostEqual(np.mean(errors), est.error[i], places=12, msg=f"tau={tau} N={n_attempts}")
                self.assertAlmostEqual(np.mean(attempts), est.attempts[i], places=12, msg=f"tau={tau} N={n_attempts}")

    def test_failed_attempts_are_wrong_and_never_pass(self):
        self.calls["fail"] = {1, 2}
        with self.assertLogs("optimize_llm_judge.integrations.dspy", level="WARNING") as cm:
            table = self.collect()
        self.assertIn("8 of 16 attempts failed", "\n".join(cm.output))
        self.assertEqual(table.meta["failed_attempts"], 2 * len(POOL))
        self.assertTrue(np.isnan(table.scores["reward"][:, 1:3]).all())
        np.testing.assert_allclose(table.gold[:, 1:3], 0.0)

    def test_threads_give_the_same_table(self):
        a, b = self.collect(), self.collect(num_threads=4)
        np.testing.assert_allclose(a.gold, b.gold)
        np.testing.assert_allclose(a.scores["reward"], b.scores["reward"])

    def test_old_dspy_is_refused(self):
        version = dspy.__version__
        try:
            dspy.__version__ = "3.0.2"
            with self.assertRaisesRegex(RuntimeError, "too old"):
                self.collect()
        finally:
            dspy.__version__ = version


if __name__ == "__main__":
    unittest.main()
