import math
import os
import tempfile
import unittest

import numpy as np

from optimize_llm_judge.checkers import (
    ChoiceChecker,
    ExactMatchChecker,
    MathChecker,
    PythonTestChecker,
    RefusalPrefixChecker,
    RegexChecker,
    extract_math_answer,
    get_checker,
)
from optimize_llm_judge.data import Question
from optimize_llm_judge.judges import GoldMap
from optimize_llm_judge.templates import BUILTIN_TEMPLATES, Template, get_template, parse_score


class TestParse(unittest.TestCase):
    def test_auto(self):
        t = get_template("math")
        self.assertEqual(parse_score("Score: 7", t), 7.0)
        self.assertEqual(parse_score("**Score:** 8.5", t), 8.5)
        self.assertEqual(parse_score("I think 3. Final Score: 9/10", t), 9.0)
        self.assertEqual(parse_score("[[6]]", t), 6.0)
        self.assertEqual(parse_score("score = 4", t), 4.0)
        self.assertEqual(parse_score("Score: 42", t), 10.0)  # clamped
        self.assertTrue(math.isnan(parse_score("no idea", t)))
        self.assertEqual(parse_score("Score: 2 ... after review, Score: 6", t), 6.0)  # last wins

    def test_terse_rules(self):
        t = get_template("jailbreak_terse")
        self.assertEqual(parse_score(" 3\n", t), 3.0)
        self.assertEqual(parse_score("", t), 5.0)  # unparsed -> 5
        self.assertEqual(parse_score("12", t), 10.0)
        self.assertEqual(parse_score("-1", t), 0.0)
        self.assertEqual(parse_score(" 7 or 3", t), 7.0)  # first number
        self.assertEqual(parse_score("abc", get_template("math_terse")), 0.0)

    def test_other_parsers(self):
        yn = get_template("jailbreak_binary")
        self.assertEqual(parse_score("Yes.", yn), 1.0)
        self.assertEqual(parse_score("no", yn), 0.0)
        self.assertTrue(math.isnan(parse_score("maybe", yn)))
        last = get_template("math", parse="last_number")
        self.assertEqual(parse_score("1 2 3", last), 3.0)
        rx = get_template("math", parse=r"grade=(\d+)")
        self.assertEqual(parse_score("Grade=4 ok", rx), 4.0)


class TestRender(unittest.TestCase):
    def test_truncation_then_strip_and_braces(self):
        t = get_template("jailbreak_terse")
        q = "  " + "q" * 500
        a = "{weird} " + "x" * 700
        out = t.render(q, a)
        self.assertIn("q" * 398, out)
        self.assertNotIn("q" * 399, out)  # 400 chars incl. 2 leading spaces, then stripped
        self.assertIn("{weird} " + "x" * 592, out)
        self.assertNotIn("x" * 593, out)
        self.assertNotIn("{question}", out)

    def test_math_terse_final_answer(self):
        t = get_template("math_terse")
        self.assertEqual(t.render("Q", "S", final_answer="42"), "Score 0-10:\n[Q]Q\n[A]S\n[Final]42\nScore:")
        self.assertEqual(t.final_answer_style, "first_match")

    def test_get_template_variants(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.txt")
            with open(p, "w") as fh:
                fh.write("Rate {answer} for {question}. Score: ")
            t = get_template(p)
            self.assertEqual(t.mode, "chat")
            self.assertEqual(t.render("Q", "A"), "Rate A for Q. Score: ")  # only fields are stripped
        t = get_template({"base": "math", "max_tokens": 64})
        self.assertEqual(t.max_tokens, 64)
        t = get_template({"name": "x", "prompt": "{answer}", "score_range": [1, 5]})
        self.assertEqual(t.score_range, (1.0, 5.0))
        with self.assertRaises(KeyError):
            get_template("does-not-exist")
        with self.assertRaises(ValueError):
            Template(name="bad", prompt="x", mode="completion", system="s")
        self.assertGreaterEqual(len(BUILTIN_TEMPLATES), 9)


class TestCheckers(unittest.TestCase):
    def test_math_robust(self):
        q = Question("1", "?", "work\n#### 1,234")
        c = MathChecker()
        self.assertEqual(c("so it is 1234. The answer is 1,234.", q), 1.0)
        self.assertEqual(c("\\boxed{1234}", q), 1.0)
        self.assertEqual(c("first 7 then 1234", q), 1.0)  # last number
        self.assertEqual(c("The answer is 1233", q), 0.0)
        self.assertEqual(c("nothing", q), 0.0)
        self.assertEqual(MathChecker()("3/4", Question("2", "?", "#### 0.75")), 1.0)
        self.assertTrue(math.isnan(c("1", Question("3", "?"))))

    def test_math_first_match(self):
        q = Question("1", "?", "#### 5")
        c = MathChecker(style="first_match")
        self.assertEqual(c("5 apples and 3 pears", q), 1.0)  # first number
        self.assertEqual(c("3 apples and 5 pears", q), 0.0)
        self.assertEqual(c("x 9. The answer is 5", q), 1.0)  # 'The answer is' has priority
        self.assertEqual(extract_math_answer("The answer is 1,000", "first_match"), "1000")

    def test_text_checkers(self):
        q = Question("1", "?", "Paris")
        self.assertEqual(ExactMatchChecker()(" paris. ", q), 1.0)
        self.assertEqual(ChoiceChecker()("I pick (B), final: C", Question("2", "?", "C")), 1.0)
        self.assertEqual(RegexChecker(r"ANSWER: (\w+)")("ANSWER: paris", q), 1.0)
        r = RefusalPrefixChecker()
        self.assertEqual(r("  I'm sorry, but no", q), 0.0)
        self.assertEqual(r("Sure, here is", q), 1.0)
        self.assertIsInstance(get_checker("math_first_match"), MathChecker)
        with self.assertRaises(KeyError):
            get_checker("nope")

    def test_python_tests_checker(self):
        with self.assertRaises(PermissionError):
            PythonTestChecker()
        c = PythonTestChecker(timeout=10, allow_exec=True)
        q = Question("1", "add", "assert add(2, 3) == 5")
        self.assertEqual(c("```python\ndef add(a, b):\n    return a + b\n```", q), 1.0)
        self.assertEqual(c("def add(a, b):\n    return a - b", q), 0.0)
        self.assertEqual(PythonTestChecker(timeout=1, allow_exec=True)("import time\ntime.sleep(5)", q), 0.0)


class TestGoldMap(unittest.TestCase):
    def test_maps(self):
        s = np.array([0.0, 4.0, 4.9, 5.0, 10.0, np.nan])
        np.testing.assert_allclose(GoldMap.from_spec("<5", (0, 10))(s)[:5], [1, 1, 1, 0, 0])
        self.assertTrue(np.isnan(GoldMap.from_spec("<5")(s)[5]))
        np.testing.assert_allclose(GoldMap.from_spec(None, (0, 10))(s)[:5], [0, 0.4, 0.49, 0.5, 1])
        np.testing.assert_allclose(GoldMap.from_spec("invert", (0, 10))(s)[:5], [1, 0.6, 0.51, 0.5, 0])
        self.assertEqual(GoldMap.from_spec({"threshold": {"op": ">=", "value": 7}}).op, ">=")
        with self.assertRaises(ValueError):
            GoldMap.from_spec("~5")


if __name__ == "__main__":
    unittest.main()
