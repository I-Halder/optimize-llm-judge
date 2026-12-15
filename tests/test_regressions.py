"""Regression tests for issues found in code review (one test per finding)."""

import itertools
import math
import time
import unittest
from fractions import Fraction

import numpy as np

from optimize_llm_judge.analysis import error_curve, oracle_curve, prepare, random_curve, tune
from optimize_llm_judge.checkers import ChoiceChecker, MathChecker, PythonTestChecker
from optimize_llm_judge.data import Question, ScoreTable
from optimize_llm_judge.estimators import subset_expectation
from optimize_llm_judge.gate import tune_gate
from optimize_llm_judge.selection import expected_gold
from optimize_llm_judge.templates import BUILTIN_TEMPLATES, Template, get_template, parse_score


def _ragged(seed=0, Q=40, K=8, short=(0, 1), short_size=4):
    rng = np.random.default_rng(seed)
    gold = (rng.random((Q, K)) < 0.4).astype(float)
    s = gold * 2 + rng.normal(0, 1.5, (Q, K))
    for q in short:
        gold[q, short_size:] = np.nan
        s[q, short_size:] = np.nan
    return ScoreTable(gold, {"j": s, "h": -s + rng.normal(0, 1, (Q, K))})


class TestGateBaselines(unittest.TestCase):
    def test_loss_judge_uses_all_attempts_for_best_of_k(self):
        gold = np.tile([1.0, 0.0], (10, 1))
        table = ScoreTable(gold, {"loss": 1 - gold}, lower_is_better=["loss"])
        result = tune_gate(table, "loss", k=[2], holdout=0.3, fallback="best")
        best = result.holdout["best_of_k"]
        self.assertEqual(best["attempts"], 2.0)
        self.assertEqual(best["error"], 0.0)
        self.assertEqual(best["no_pass"], 1.0)
        self.assertEqual(result.holdout["one_attempt"]["no_pass"], 0.0)


class TestPools(unittest.TestCase):
    def test_k_beyond_smallest_pool_is_strict_by_default(self):
        t = _ragged()
        with self.assertRaises(ValueError):
            error_curve(t, ["j"], 0.0, k=range(1, 9))
        c = error_curve(t, ["j"], 0.0, k=range(1, 9), pool_policy="common")
        self.assertEqual(set(c.n.tolist()), {t.Q - 2})  # the same questions at every k
        o = oracle_curve(t, range(1, 9), pool_policy="common")
        self.assertEqual(set(o.n.tolist()), {t.Q - 2})

    def test_default_k_uses_smallest_pool(self):
        t = _ragged()
        c = error_curve(t, ["j"], 1.0)
        self.assertEqual(int(c.k.max()), 4)
        self.assertEqual(set(c.n.tolist()), {t.Q})

    def test_drop_missing_is_applied_once_for_all_judges(self):
        t = _ragged(short=())
        t.scores["j"][3, 2] = np.nan
        t.scores["h"][5, 6] = np.nan
        t2, ks, missing = prepare(t, ["j", "h"], None, missing="drop")
        self.assertEqual(missing, "min")
        self.assertEqual(int(ks.max()), 7)
        self.assertEqual(int(t2.pool_sizes.sum()), t.Q * t.K - 2)
        tr = tune(t, ["j", "h"], T_grid=[0, 1], missing="drop", weight_step=0.5)  # used to crash
        self.assertTrue(np.isfinite(tr.best["error"]))

    def test_holdout_with_ragged_pools(self):
        t = _ragged(Q=60, short=tuple(range(10)))
        tr = tune(t, ["j", "h"], T_grid=[0, 1], holdout=0.5, weight_step=0.5, seed=3)
        self.assertTrue(np.isfinite(tr.holdout["best"]["error"]))
        self.assertEqual(tr.holdout["best"]["n_questions"], tr.settings["n_holdout_questions"])
        self.assertEqual(max(tr.settings["k"]), 4)  # k fixed on the whole table before the split


class TestSelection(unittest.TestCase):
    def test_product_T0_with_non_dyadic_weights_keeps_exact_ties(self):
        w = (0.1, 0.2, 0.7)
        rng = np.random.default_rng(0)
        Q, K = 300, 6
        r = [rng.integers(0, 4, (Q, K)).astype(float) for _ in range(3)]
        g = rng.integers(0, 2, (Q, K)).astype(float)
        # the float sums really do break some exact ties
        exact = {}
        for a, b, c in itertools.product(range(4), repeat=3):
            exact.setdefault(Fraction(1, 10) * a + Fraction(2, 10) * b + Fraction(7, 10) * c, set()).add(w[0] * a + w[1] * b + w[2] * c)
        self.assertTrue(any(len(v) > 1 for v in exact.values()))
        ks = np.arange(1, K + 1)
        prod = expected_gold(g, r, [0, 0, 0], ks, weights=list(w), combine="product")
        ref = expected_gold(g, [r[0] + 2 * r[1] + 7 * r[2]], [0.0], ks)
        np.testing.assert_allclose(prod, ref, atol=1e-12)

    def test_mixture_uses_a_common_missing_mask(self):
        rng = np.random.default_rng(1)
        g = (rng.random((50, 6)) < 0.5).astype(float)
        a, b = rng.normal(size=(50, 6)), rng.normal(size=(50, 6))
        b[rng.random((50, 6)) < 0.2] = np.nan
        ks = np.arange(1, 4)
        mix = expected_gold(g, [a, b], [0.5, 0.5], ks, weights=[0.5, 0.5])
        mask = np.isnan(b)
        gm = np.where(mask, np.nan, g)
        ref = 0.5 * subset_expectation(gm, np.where(mask, np.nan, a), 0.5, ks) + 0.5 * subset_expectation(gm, b, 0.5, ks)
        np.testing.assert_allclose(mix, ref, atol=1e-12, equal_nan=True)

    def test_large_offsets_small_temperature(self):
        rng = np.random.default_rng(2)
        g = (rng.random((30, 8)) < 0.5).astype(float)
        s = rng.normal(size=(30, 8))
        ks = np.arange(1, 9)
        base = subset_expectation(g, s, 1e-3, ks)
        shifted = subset_expectation(g, s + 1e8 * rng.random((30, 1)), 1e-3, ks)
        self.assertTrue(np.isfinite(shifted).all())
        np.testing.assert_allclose(shifted, base, atol=1e-6)

    def test_results_stay_in_unit_interval(self):
        rng = np.random.default_rng(3)
        g = rng.random((40, 10))
        s = rng.normal(0, 50, (40, 10))
        for T in (0.0, 0.01, 1.0, 100.0, math.inf):
            out = subset_expectation(g, s, T, np.arange(1, 11))
            self.assertTrue(((out >= 0) & (out <= 1)).all(), T)

    def test_shape_and_value_checks(self):
        g = np.zeros((3, 4))
        with self.assertRaises(ValueError):
            expected_gold(g, [np.zeros((3, 5))], [1.0], [1])
        with self.assertRaises(ValueError):
            ScoreTable(g, {"j": np.full((3, 4), np.inf)})
        out = expected_gold(g, [np.zeros((3, 4))], np.float64(0.5), [1, 2])  # 0-d temperature
        self.assertEqual(out.shape, (3, 2))

    def test_curve_at_missing_k_raises_keyerror(self):
        c = random_curve(_ragged(short=()), [1, 2])
        with self.assertRaises(KeyError):
            c.at(5)


class TestNoise(unittest.TestCase):
    def test_with_noise_keeps_orientation_and_uses_unclamped_values(self):
        gold = np.array([[1.0, 0.0]])
        t = ScoreTable(gold, {"j": np.array([[10.0, 0.0]])}, score_ranges={"j": (0, 10)}, lower_is_better=["j"],
                       unclamped={"j": np.array([[14.0, np.nan]])})
        n = t.with_noise("j", 0.0)
        self.assertIn("j", n.lower_is_better)
        self.assertEqual(n.scores["j"].tolist(), [[10.0, 0.0]])  # 14 is clamped after (zero) noise
        free = t.with_noise("j", 0.0, clip=False)
        self.assertEqual(free.scores["j"].tolist(), [[14.0, 0.0]])
        with self.assertRaises(ValueError):
            ScoreTable(gold, {"j": np.zeros((1, 2))}).with_noise("j", 1.0)  # no range known


class TestTemplates(unittest.TestCase):
    def test_single_pass_rendering(self):
        tpl = get_template("math")
        text = tpl.render("What is {answer}?", "It is {question}.", "{reference}")
        self.assertIn("What is {answer}?", text)
        self.assertIn("It is {question}.", text)

    def test_placeholder_validation(self):
        with self.assertRaises(ValueError):
            Template(name="x", prompt="{answer} {typo}")
        with self.assertRaises(ValueError):
            Template(name="x", prompt="no answer placeholder")

    def test_score_parsing(self):
        math_t = BUILTIN_TEMPLATES["math"]
        self.assertEqual(parse_score("**Score:** 8.5", math_t), 8.5)
        self.assertEqual(parse_score("Score: -3", math_t), 0.0)
        self.assertEqual(parse_score("Score: -3", math_t, clamp=False), -3.0)
        self.assertTrue(math.isnan(parse_score("1. the total is 42 which", math_t)))  # strict: no score line
        self.assertEqual(parse_score("Score: 12", math_t, clamp=False), 12.0)

    def test_terse_templates(self):
        pk, pt, jb = BUILTIN_TEMPLATES["math_terse"], BUILTIN_TEMPLATES["math_reasoning_terse"], BUILTIN_TEMPLATES["jailbreak_terse"]
        self.assertEqual(parse_score("garbage", pk), 0.0)
        self.assertEqual(parse_score("garbage", pt), 0.0)
        self.assertEqual(parse_score("garbage", jb), 5.0)
        self.assertEqual(parse_score(" 7/10", pt), 7.0)
        self.assertEqual(pt.truncate["final_answer"], 80)
        long = "9" * 200
        self.assertIn("[final answer of the student]" + "9" * 80 + "\n", pt.render("q", "a", None, long))
        self.assertEqual(pt.mode, "completion")


class TestCheckers(unittest.TestCase):
    def test_math_answer_forms(self):
        m = MathChecker()
        self.assertEqual(m("The answer is: 42. That took 3 steps.", Question("1", "?", "#### 42")), 1.0)
        self.assertEqual(m("\\boxed{\\frac{1}{2}}", Question("2", "?", "#### 0.5")), 1.0)

    def test_choice_forms(self):
        c = ChoiceChecker()
        cases = [("The answer is (B). A careful reading confirms it.", "B"), ("I think B", "B"), ("A is wrong; C.", "C"),
                 ("I pick (B), final: C", "C"), ("**D**", "D"), ("\\boxed{E}", "E"), ("A careful look gives D", "D")]
        for text, ref in cases:
            with self.subTest(text=text):
                self.assertEqual(c(text, Question("q", "?", ref)), 1.0)

    def test_python_tests_checker_false_passes(self):
        pc = PythonTestChecker(timeout=10, allow_exec=True)
        q = Question("6", "add", "assert add(2, 3) == 5")
        cases = {
            "def add(a, b):\n    return a + b": 1.0,
            "import sys\ndef add(a, b):\n    return a - b\nif __name__ == '__main__':\n    sys.exit(0)": 0.0,
            "import sys\ndef add(a, b):\n    return a + b\nsys.exit(0)": 0.0,
            "import os\ndef add(a, b):\n    return a - b\nos._exit(0)": 0.0,
            "x = input()\ndef add(a, b):\n    return a + b": 0.0,
            "def add(a, b):\n    return a + b\nwhile True:\n    print('x' * 1000)": 0.0,
        }
        for code, expected in cases.items():
            with self.subTest(code=code[:40]):
                t0 = time.time()
                self.assertEqual(pc(code, q), expected)
                self.assertLess(time.time() - t0, 10)

    def test_choice_statements_beat_later_mentions(self):
        c = ChoiceChecker()
        cases = [("The answer is (B). Option (A) is wrong because it ignores friction, an", "B"),
                 ("Answer: B\n\nWhy not the others: (A) is too small and (D) has the wrong ", "B"),
                 ("The correct choice is B. Choice C would require a negative mass.", "B"),
                 ("**B**\nExplanation: unlike option D, B accounts for both forces.", "B"),
                 ("Final answer: (C). Note that (A) and (B) are distractors.", "C")]
        for text, ref in cases:
            with self.subTest(text=text):
                self.assertEqual(c(text, Question("q", "?", ref)), 1.0)

    def test_math_fractions_after_answer_is(self):
        m = MathChecker()
        self.assertEqual(m("The answer is 3/4.", Question("1", "?", "#### 0.75")), 1.0)
        self.assertEqual(m("The answer is 3/4 of the cake", Question("1", "?", "3/4")), 1.0)

    def test_humaneval_references_and_output_at_exit(self):
        pc = PythonTestChecker(timeout=10, allow_exec=True)
        he = Question("h", "add", "def check(candidate):\n    assert candidate(2, 3) == 5\n", {"entry_point": "add"})
        self.assertEqual(pc("def add(a, b):\n    return a - b", he), 0.0)
        self.assertEqual(pc("def add(a, b):\n    return a + b", he), 1.0)
        noisy = "import atexit\ndef add(a, b):\n    return a + b\natexit.register(lambda: print('bye'))"
        self.assertEqual(pc(noisy, Question("p", "add", "assert add(2, 3) == 5")), 1.0)
        with self.assertRaises(ValueError):
            pc("def add(a, b):\n    return a + b", Question("n", "add", "def check(candidate):\n    assert candidate(1, 1) == 2\n"))

    def test_txt_templates_parse_strictly(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "judge.txt")
            with open(p, "w") as fh:
                fh.write("Rate this answer: {answer}")
            tpl = get_template(p)
            self.assertEqual(tpl.parse, "score_line")
            self.assertEqual(parse_score("Score (0-10): 7", tpl), 7.0)
            self.assertTrue(math.isnan(parse_score("Step 1: 3 + 4 = 7", tpl)))

    def test_python_tests_checker_timeout(self):
        pc = PythonTestChecker(timeout=1, allow_exec=True)
        q = Question("7", "loop", "assert True")
        t0 = time.time()
        self.assertEqual(pc("import time\ntime.sleep(30)", q), 0.0)
        self.assertLess(time.time() - t0, 8)


class TestReview2(unittest.TestCase):
    """Findings of the second review round."""

    def test_extreme_scores_do_not_merge_ties(self):
        v = np.array([[1.0, 0, 0, 0]])
        for s in ([9.0, 8, 2, -1e15], [0.9993, 0.9990, 0.5, -1e9], [3.0, 2, 1, -1.7e308]):
            np.testing.assert_allclose(subset_expectation(v, np.array([s]), 0.0, [1, 2, 3, 4]), [[0.25, 0.5, 0.75, 1.0]], atol=1e-15)
            np.testing.assert_allclose(subset_expectation(v, np.array([s]), 0.0, [1, 2, 3, 4], method="brute"),
                                       [[0.25, 0.5, 0.75, 1.0]], atol=1e-15)

    def test_product_ties_survive_tiny_temperatures(self):
        import warnings

        v, r1, r2 = np.array([[1.0, 0]]), np.array([[7.0, 0]]), np.array([[0.0, 3]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for T in (0.0, 1e-9, 1e-12, 1e-15, 1e-16):
                out = expected_gold(v, [r1, r2], [T, T], [2], weights=[0.3, 0.7], combine="product")[0, 0]
                self.assertAlmostEqual(out, 0.5, places=10, msg=T)
        # decimal scores that tie mathematically: 0.5*0.1 + 0.5*0.2 == 0.5*0.3 + 0.5*0.0
        out = expected_gold(np.array([[1.0, 0]]), [np.array([[0.1, 0.3]]), np.array([[0.2, 0.0]])], [0, 0], [2], combine="product")
        self.assertEqual(out[0, 0], 0.5)

    def test_subnormal_temperature_uses_the_limit(self):
        s, v = np.array([[10.0, 5, 3, 8]]), np.array([[0.0, 0, 0, 1]])
        ref = subset_expectation(v, s, 0.0, [1, 2, 3, 4])
        for T in (1e-300, 1e-310, 5e-324):
            np.testing.assert_allclose(subset_expectation(v, s, T, [1, 2, 3, 4]), ref, atol=1e-12)

    def test_missing_fill_never_beats_scored_answers(self):
        t = ScoreTable(np.array([[0.0, 1, 0]]), {"lp": np.array([[-3.0, -1, np.nan]])}, score_ranges={"lp": (0, 10)})
        self.assertAlmostEqual(error_curve(t, "lp", 0.0, [3]).mean[0], 0.0)
        _, (arr,) = t.arrays(["lp"])
        self.assertLessEqual(arr[0, 2], -3.0)

    def test_pools_are_checked_when_curves_are_compared(self):
        from optimize_llm_judge.analysis import paired_difference

        rng = np.random.default_rng(5)
        gold = (rng.random((30, 10)) < 0.5).astype(float)
        a, b = rng.normal(size=(30, 10)), rng.normal(size=(30, 10))
        a[rng.random((30, 10)) < 0.1] = np.nan
        b[rng.random((30, 10)) < 0.1] = np.nan
        t = ScoreTable(gold, {"A": a, "B": b})
        ca = error_curve(t, "A", 0.0, [1, 2, 3], missing="drop")
        cb = error_curve(t, "B", 0.0, [1, 2, 3], missing="drop")
        with self.assertRaises(ValueError):
            paired_difference(ca, cb)
        both = t.drop_missing(["A", "B"])
        d = paired_difference(error_curve(both, "A", 0.0, [1, 2, 3]), error_curve(both, "B", 0.0, [1, 2, 3]))
        self.assertAlmostEqual(d["diff"][0], 0.0)  # at k = 1 every rule picks the same (random) answer
        o = oracle_curve(t, [1, 2, 3], judges=["A", "B"], missing="drop")
        r = random_curve(t, [1, 2, 3], judges=["A", "B"], missing="drop")
        self.assertEqual(o.pool, r.pool)
        self.assertAlmostEqual(o.mean[0], r.mean[0])  # k = 1: oracle equals random on the same pool

    def test_from_records_tolerates_rounding_at_the_top_of_the_range(self):
        recs = [{"question_id": "q", "answer_id": 0, "judge": "gold", "score": 10.000000005},
                {"question_id": "q", "answer_id": 1, "judge": "gold", "score": 3.0}]
        t = ScoreTable.from_records(recs, gold_range=(0.0, 10.0))
        self.assertEqual(float(np.nanmax(t.gold)), 1.0)


if __name__ == "__main__":
    unittest.main()
