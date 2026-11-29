import math
import threading
import time
import unittest

from optimize_llm_judge._concurrency import run_bounded
from optimize_llm_judge.backends import BackendError, CallableBackend, OpenAICompatible
from optimize_llm_judge.data import Question
from optimize_llm_judge.generate import GenerationSettings, _fill, generate_answers, plan_requests
from optimize_llm_judge.judges import CheckerJudge, GoldMap, LLMJudge
from optimize_llm_judge.simulate import SimulatedBackend, arithmetic_questions


class TestConcurrency(unittest.TestCase):
    def test_interrupt_cancels_queued_work(self):
        started = []
        lock = threading.Lock()

        def fn(x):
            with lock:
                started.append(x)
            time.sleep(0.05)
            return x

        def on_result(i, res, err):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            run_bounded(fn, range(200), concurrency=4, on_result=on_result)
        time.sleep(0.3)
        self.assertLessEqual(len(started), 2 * 4 + 1)

    def test_errors_are_reported_not_raised(self):
        seen = {}

        def fn(x):
            if x % 3 == 0:
                raise ValueError(f"bad {x}")
            return x * 10

        run_bounded(fn, range(10), concurrency=3, on_result=lambda i, r, e: seen.__setitem__(i, (r, e)))
        self.assertEqual(sorted(seen), list(range(10)))
        self.assertIsInstance(seen[3][1], ValueError)
        self.assertEqual(seen[4], (40, None))


class TestGeneration(unittest.TestCase):
    def test_plan_requests(self):
        self.assertEqual(plan_requests([9, 0, 1, 2, 5, 6], 2), [(0, 2), (2, 1), (5, 2), (9, 1)])
        self.assertEqual(plan_requests([], 4), [])

    def test_missing_ids_reproduce_an_uninterrupted_run(self):
        qs = arithmetic_questions(5)
        s = GenerationSettings(n_per_request=8, seed=7)
        full = generate_answers(qs, SimulatedBackend(), 8, s)
        part = generate_answers(qs, SimulatedBackend(), 8, s, missing_ids={qs[0].id: [3, 4], qs[2].id: [7]})
        self.assertEqual(set(part), {qs[0].id, qs[2].id})
        self.assertEqual(part[qs[0].id], {3: full[qs[0].id][3], 4: full[qs[0].id][4]})
        self.assertEqual(part[qs[2].id], {7: full[qs[2].id][7]})

    def test_failed_requests_are_skipped(self):
        qs = arithmetic_questions(4)
        bad = qs[1].question

        def chat(messages, n=1, **kw):
            if bad in messages[-1]["content"]:
                raise BackendError("boom")
            return ["ok"] * n

        out = generate_answers(qs, CallableBackend(chat_fn=chat), 3, GenerationSettings())
        self.assertNotIn(qs[1].id, out)
        self.assertEqual(len(out), 3)
        with self.assertRaises(BackendError):
            generate_answers(qs[1:2], CallableBackend(chat_fn=chat), 3, GenerationSettings())

    def test_fill_is_single_pass(self):
        q = Question("1", "What is {reference}?", "42", {"topic": "{id}"})
        self.assertEqual(_fill("{question} / {reference} / {topic}", q), "What is {reference}? / 42 / {id}")

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            GenerationSettings(extra={"n": 2})
        with self.assertRaises(ValueError):
            GenerationSettings(prompt_template="no placeholder")
        with self.assertRaises(ValueError):
            GenerationSettings(mode="completion", system_prompt="sys")


class TestJudges(unittest.TestCase):
    def test_any_exception_becomes_a_failed_judgement(self):
        def chat(messages, n=1, **kw):
            raise ValueError("unexpected")

        j = LLMJudge(CallableBackend(chat_fn=chat), "math")
        res = j.score_many([(Question("1", "q"), "a")] * 3, concurrency=2)
        self.assertTrue(all(math.isnan(r.score) and r.error.startswith("ValueError") for r in res))

    def test_raw_score_keeps_unclamped_value(self):
        j = LLMJudge(CallableBackend(chat_fn=lambda m, n=1, **kw: ["Score: 12"] * n), "math")
        r = j.score(Question("1", "q"), "a")
        self.assertEqual((r.score, r.raw_score), (10.0, 12.0))
        j2 = LLMJudge(CallableBackend(chat_fn=lambda m, n=1, **kw: ["Score: 7"] * n), "math")
        self.assertIsNone(j2.score(Question("1", "q"), "a").raw_score)

    def test_fingerprint_ignores_template_name_and_description(self):
        import dataclasses

        from optimize_llm_judge.templates import get_template

        backend = OpenAICompatible("m", "http://127.0.0.1:8001/v1", api_key_env=None)
        t = get_template("jailbreak_terse")
        renamed = dataclasses.replace(t, name="renamed", description="edited")
        edited = dataclasses.replace(t, prompt=t.prompt + " ")
        self.assertEqual(LLMJudge(backend, t).fingerprint(), LLMJudge(backend, renamed).fingerprint())
        self.assertNotEqual(LLMJudge(backend, t).fingerprint(), LLMJudge(backend, edited).fingerprint())

    def test_fingerprints(self):
        b = CallableBackend(chat_fn=lambda m, n=1, **kw: ["Score: 1"] * n)
        fp = LLMJudge(b, "math").fingerprint()
        self.assertEqual(fp, LLMJudge(b, "math").fingerprint())
        self.assertNotEqual(fp, LLMJudge(b, "math_detailed").fingerprint())
        self.assertNotEqual(fp, LLMJudge(b, "math", temperature=0.5).fingerprint())
        self.assertNotEqual(fp, LLMJudge(b, "math", n_samples=2).fingerprint())
        self.assertEqual(CheckerJudge("math").fingerprint(), CheckerJudge("math").fingerprint())
        # a judge server restarted on another port keeps its scores valid
        a = LLMJudge(OpenAICompatible("m", "http://127.0.0.1:8001/v1", api_key_env=None), "jailbreak_terse")
        b = LLMJudge(OpenAICompatible("m", "http://127.0.0.1:41234/v1", api_key_env=None), "jailbreak_terse")
        c = LLMJudge(OpenAICompatible("other", "http://127.0.0.1:8001/v1", api_key_env=None), "jailbreak_terse")
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertNotEqual(a.fingerprint(), c.fingerprint())
        self.assertNotEqual(CheckerJudge("math").fingerprint(), CheckerJudge("choice").fingerprint())

    def test_reserved_sampling_keys(self):
        b = CallableBackend(chat_fn=lambda m, n=1, **kw: ["Score: 1"] * n)
        with self.assertRaises(ValueError):
            LLMJudge(b, "math", sampling={"temperature": 1.0})
        with self.assertRaises(ValueError):
            LLMJudge(b, "math", n_samples=0)


class TestGoldMap(unittest.TestCase):
    def test_kinds_and_round_trip(self):
        for spec, rng in (("normalize", (0, 10)), ("invert", (0, 10)), ("<5", (0, 10)), ("<=4.5", (0, 10)), (">=1e1", (0, 100))):
            gm = GoldMap.from_spec(spec, rng)
            self.assertEqual(GoldMap.from_spec(gm.to_dict(), rng), gm, spec)
        self.assertEqual(GoldMap.from_spec(">=1e1", (0, 100)).value, 10.0)
        self.assertEqual(GoldMap.from_spec({"threshold": "<5"}).op, "<")

    def test_out_of_range_raises(self):
        import numpy as np

        with self.assertRaises(ValueError):
            GoldMap.from_spec("normalize", (0, 1))(np.array([0.0, 7.0]))
        out = GoldMap.from_spec("invert", (0, 10))(np.array([0.0, 2.5, np.nan]))
        self.assertEqual(out[:2].tolist(), [1.0, 0.75])
        self.assertTrue(np.isnan(out[2]))
        thr = GoldMap.from_spec("<5", (0, 10))(np.array([4.0, 5.0, np.nan]))
        self.assertEqual(thr[:2].tolist(), [1.0, 0.0])

    def test_bad_specs(self):
        for spec in ("<<5", "<abc", "around 5", {"what": 1}):
            with self.assertRaises(ValueError):
                GoldMap.from_spec(spec)


if __name__ == "__main__":
    unittest.main()
