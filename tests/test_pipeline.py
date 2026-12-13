import contextlib
import io
import json
import math
import os
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from optimize_llm_judge.backends import BackendError
from optimize_llm_judge.cli import _EXAMPLES, main
from optimize_llm_judge.config import load_config
from optimize_llm_judge.data import read_jsonl, write_jsonl
from optimize_llm_judge.pipeline import Run
from optimize_llm_judge.simulate import SimulatedBackend, arithmetic_questions


def _config(out, k=8, **over):
    cfg = {
        "name": "t",
        "output_dir": out,
        "seed": 0,
        "data": {"builtin": "arithmetic", "limit": 12},
        "models": {"sim": {"type": "simulated"}},
        "generation": {"model": "sim", "k": k, "n_per_request": 3, "concurrency": 4},
        "gold": {"type": "checker", "checker": "math"},
        "judges": [
            {"name": "grader", "type": "llm", "model": "sim", "template": "math", "T": 0.5, "concurrency": 4},
            {"name": "terse", "type": "llm", "model": "sim", "template": "math_terse", "T": 1.0, "weight": 2.0},
        ],
        "analysis": {"T_grid": [0, 0.5, "inf"], "holdout": 0.0, "weight_step": 0.5},
    }
    cfg.update(over)
    return cfg


def _scored(counts):
    return sum(c["scored"] for c in counts.values())


class _Flaky:
    """Fails every other request (thread-safe), otherwise delegates."""

    name = "flaky"

    def __init__(self):
        self.inner = SimulatedBackend()
        self.n = 0
        self.lock = threading.Lock()

    def _maybe_fail(self):
        with self.lock:
            self.n += 1
            if self.n % 2 == 0:
                raise BackendError("boom")

    def chat(self, messages, **kw):
        self._maybe_fail()
        return self.inner.chat(messages, **kw)

    def complete(self, prompt, **kw):
        self._maybe_fail()
        return self.inner.complete(prompt, **kw)


class TestRun(unittest.TestCase):
    def test_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "run")
            run = Run(_config(out), progress=False)
            self.assertFalse((run.dir / "config.json").exists())  # written by the stages that create records
            summary = run.run()
            self.assertTrue((run.dir / "config.json").exists())
            answers = list(read_jsonl(run.answers_path))
            self.assertEqual(len(answers), 12 * 8)
            self.assertEqual(sorted({a["answer_id"] for a in answers}), list(range(8)))
            scores = list(read_jsonl(run.scores_path))
            self.assertEqual(len(scores), 12 * 8 * 3)  # gold + 2 judges
            for f in ("summary.json", "curves.csv", "tune.csv"):
                self.assertTrue((run.results_dir / f).exists(), f)
            self.assertTrue((run.results_dir / "plots" / "error_vs_k_grader.png").exists())
            self.assertIn("configured", summary)
            # rerun: nothing new is generated or judged
            backend = run.backend("sim")
            calls = backend.calls
            self.assertEqual(run.generate(), 0)
            self.assertEqual(_scored(run.score()), 0)
            self.assertEqual(backend.calls, calls)
            # growing k only adds the missing answers, with continuing ids
            run2 = Run(_config(out, k=10), progress=False)
            self.assertEqual(run2.generate(), 12 * 2)
            ids = sorted({a["answer_id"] for a in read_jsonl(run2.answers_path)})
            self.assertEqual(ids, list(range(10)))
            self.assertEqual(_scored(run2.score()), 12 * 2 * 3)
            t = run2.table()
            self.assertEqual((t.Q, t.K), (12, 10))
            # shrinking k uses the first k answers without re-querying anything
            t6 = Run(_config(out, k=6), progress=False).table()
            self.assertEqual((t6.Q, t6.K), (12, 6))

    def test_resume_after_failed_requests_fills_exact_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _config(os.path.join(d, "run"), k=8)
            run = Run(cfg, progress=False)
            run._backends["sim"] = _Flaky()
            first = run.generate()
            self.assertLess(first, 12 * 8)  # some requests failed
            run2 = Run(cfg, progress=False)
            second = run2.generate()
            self.assertEqual(first + second, 12 * 8)
            keys = Counter((a["question_id"], a["answer_id"]) for a in read_jsonl(run2.answers_path))
            self.assertEqual(len(keys), 12 * 8)
            self.assertEqual(max(keys.values()), 1)  # no duplicated (question, answer) ids
            self.assertEqual({a for _, a in keys}, set(range(8)))
            self.assertEqual(run2.generate(), 0)

    def test_resumed_answers_equal_uninterrupted_answers(self):
        # the simulator seeds answer j with base + j, so a resumed run reproduces an uninterrupted one
        with tempfile.TemporaryDirectory() as d:
            a = Run(_config(os.path.join(d, "a"), k=8), progress=False)
            a.generate()
            b = Run(_config(os.path.join(d, "b"), k=8), progress=False)
            b._backends["sim"] = _Flaky()
            b.generate()
            Run(_config(os.path.join(d, "b"), k=8), progress=False).generate()
            self.assertEqual(a.stored_answers(), b.stored_answers())

    def test_interrupts_at_random_points_converge_to_the_uninterrupted_result(self):
        class Interrupting(SimulatedBackend):
            """Raises KeyboardInterrupt (as Ctrl-C would) on one randomly chosen call."""

            def __init__(self, at):
                super().__init__()
                self.at, self.n, self.lock = at, 0, threading.Lock()

            def _tick(self):
                with self.lock:
                    self.n += 1
                    if self.n == self.at:
                        raise KeyboardInterrupt

            def chat(self, messages, **kw):
                self._tick()
                return super().chat(messages, **kw)

            def complete(self, prompt, **kw):
                self._tick()
                return super().complete(prompt, **kw)

        with tempfile.TemporaryDirectory() as d:
            ref = Run(_config(os.path.join(d, "ref"), k=6), progress=False)
            ref.run(("generate", "score"))
            want = ref.table()
            rng = np.random.default_rng(0)
            for trial in range(4):
                out = os.path.join(d, f"t{trial}")
                interrupts = 0
                for attempt in range(60):
                    run = Run(_config(out, k=6), progress=False)
                    # a full run makes 24 generation + 2 x 72 judge calls; interrupt the first attempt for sure
                    run._backends["sim"] = Interrupting(int(rng.integers(1, 160 if attempt == 0 else 400)))
                    try:
                        run.run(("generate", "score"))
                        break
                    except KeyboardInterrupt:
                        interrupts += 1
                else:
                    self.fail("did not finish")
                self.assertGreater(interrupts, 0)
                got = Run(_config(out, k=6), progress=False).table()
                self.assertEqual(got.question_ids, want.question_ids)
                np.testing.assert_array_equal(got.answer_ids, want.answer_ids)
                np.testing.assert_array_equal(got.gold, want.gold)
                for j in want.judges:
                    np.testing.assert_array_equal(got.scores[j], want.scores[j])
                keys = Counter((a["question_id"], a["answer_id"]) for a in read_jsonl(os.path.join(out, "answers.jsonl")))
                self.assertEqual(max(keys.values()), 1)

    def test_table_consistent_with_direct_scoring(self):
        with tempfile.TemporaryDirectory() as d:
            run = Run(_config(os.path.join(d, "run"), k=6), progress=False)
            run.generate()
            run.score()
            t = run.table()
            from optimize_llm_judge.checkers import MathChecker

            qs = {q.id: q for q in run.recorded_questions()}
            ans = run.stored_answers()
            for qi, qid in enumerate(t.question_ids):
                for c in range(t.K):
                    aid = int(t.answer_ids[qi, c])
                    self.assertEqual(t.gold[qi, c], MathChecker()(ans[qid][aid], qs[qid]))

    def test_stale_records_are_redone(self):
        with tempfile.TemporaryDirectory() as d:
            qfile = os.path.join(d, "qs.jsonl")
            write_jsonl(qfile, [q.to_dict() for q in arithmetic_questions(12)])
            cfg = _config(os.path.join(d, "run"), k=4, data={"path": qfile})
            run = Run(cfg, progress=False)
            run.generate()
            run.score()
            # 1) a question's text changes: only its answers are regenerated and re-judged
            qs = list(read_jsonl(qfile))
            qs[3]["question"] += " Think carefully."
            write_jsonl(qfile, qs)
            run = Run(cfg, progress=False)
            self.assertEqual(run.generate(), 4)
            self.assertEqual(run.score(), {n: {"scored": 4, "failed": 0} for n in ("gold", "grader", "terse")})
            # 2) a judge's prompt changes: only that judge re-scores (all answers)
            cfg2 = json.loads(json.dumps(cfg))
            cfg2["judges"][0]["template"] = "math_detailed"
            counts = Run(cfg2, progress=False).score()
            self.assertEqual(counts["grader"]["scored"], 48)
            self.assertEqual((counts["gold"]["scored"], counts["terse"]["scored"]), (0, 0))
            # 3) analysis T and weights do not invalidate scores
            cfg3 = json.loads(json.dumps(cfg2))
            cfg3["judges"][0]["T"] = 3.0
            cfg3["judges"][1]["weight"] = 0.1
            self.assertEqual(_scored(Run(cfg3, progress=False).score()), 0)

    def test_imported_answers_edits_and_errors_are_redone(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "answers.jsonl")
            sets = [{"question_id": f"add-{i}", "answers": ["The answer is 1.", "The answer is 2."]} for i in range(12)]
            write_jsonl(src, sets)
            cfg = _config(os.path.join(d, "run"))
            cfg["generation"] = {"answers": src}
            run = Run(cfg, progress=False)
            self.assertEqual(run.generate(), 24)
            run.score()
            # a failed judgement is retried
            recs = list(read_jsonl(run.scores_path))
            recs[0]["error"] = "BackendError: boom"
            write_jsonl(run.scores_path, recs)
            self.assertEqual(run.score()[recs[0]["judge"]], {"scored": 1, "failed": 0})
            # an edited answer is re-judged by every judge
            sets[5]["answers"][1] = "The answer is 3."
            write_jsonl(src, sets)
            run = Run(cfg, progress=False)
            run.generate()
            self.assertEqual(run.score(), {n: {"scored": 1, "failed": 0} for n in ("gold", "grader", "terse")})

    def test_truncated_last_line_is_repaired(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _config(os.path.join(d, "run"), k=4)
            run = Run(cfg, progress=False)
            run.generate()
            with open(run.answers_path, "a") as fh:
                fh.write('{"question_id": "add-0", "answ')  # a crash mid-write
            run = Run(_config(os.path.join(d, "run"), k=5), progress=False)
            self.assertEqual(run.generate(), 12)
            recs = list(read_jsonl(run.answers_path))  # strict read: the file is valid JSONL again
            self.assertEqual(len(recs), 12 * 5)

    def test_run_directory_lock(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _config(os.path.join(d, "run"), k=2)
            a, b = Run(cfg, progress=False), Run(cfg, progress=False)
            with a._locked():
                with self.assertRaises(RuntimeError):
                    b.generate()
            self.assertEqual(b.generate(), 24)

    def test_config_json_redacts_headers_and_embeds_templates(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _config(os.path.join(d, "run"), k=2)
            cfg["models"]["api"] = {"model": "m", "base_url": "http://127.0.0.1:9/v1", "headers": {"X-Key": "s3cret"}}
            run = Run(cfg, progress=False)
            run.generate()
            text = (run.dir / "config.json").read_text()
            self.assertNotIn("s3cret", text)
            saved = json.loads(text)
            self.assertEqual(saved["judges"][1]["template"]["name"], "math_terse")
            self.assertIn("truncate", saved["judges"][1]["template"])
            again = Run(run.dir / "config.json", output_dir=run.dir, progress=False)
            api = again.backend("api")  # building is deferred: analysis needs no credentials
            with self.assertRaises(ValueError):
                api.complete("x")
            fp = {n: j.fingerprint() for n, (j, _) in run.judges().items()}
            self.assertEqual(fp, {n: j.fingerprint() for n, (j, _) in again.judges().items()})

    def test_analysis_needs_no_backend_credentials(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "answers.jsonl")
            write_jsonl(src, [{"question_id": f"add-{i}", "answers": ["The answer is 1.", "The answer is 2."]} for i in range(12)])
            cfg = _config(os.path.join(d, "run"))
            cfg["generation"] = {"answers": src}
            cfg["models"]["az"] = {"model": "gpt-x", "base_url": "http://127.0.0.1:9/v1", "headers_env": {"api-key": "LLMJ_TEST_KEY"}}
            cfg["judges"] = [{"name": "grader", "type": "llm", "model": "sim", "template": "math", "T": 0.5},
                             {"name": "remote", "type": "llm", "model": "az", "template": "math", "T": 1.0}]
            with mock.patch.dict(os.environ, {"LLMJ_TEST_KEY": "k"}):
                run = Run(cfg, progress=False)
                run.generate()
                run._backends["az"] = SimulatedBackend(model="gpt-x")  # stands in for the remote model
                run.score()
            os.environ.pop("LLMJ_TEST_KEY", None)
            again = Run(run.dir / "config.json", output_dir=run.dir, progress=False)
            self.assertEqual(again.table().Q, 12)  # no request is made, so no secret is needed
            summary = again.analyze()
            self.assertEqual(summary["answers_without_gold"], 0)

    def test_answers_are_bound_to_generation_settings(self):
        with tempfile.TemporaryDirectory() as d:
            qfile = os.path.join(d, "qs.jsonl")
            write_jsonl(qfile, [q.to_dict() for q in arithmetic_questions(6)])
            cfg = _config(os.path.join(d, "run"), k=4, data={"path": qfile})
            Run(cfg, progress=False).run(("generate", "score"))
            # a different sampling temperature: every answer is regenerated, none is reused
            hot = json.loads(json.dumps(cfg))
            hot["generation"]["temperature"] = 0.2
            self.assertEqual(Run(hot, progress=False).generate(), 6 * 4)
            # a reference edit (not part of the prompt): answers stay, that question's scores are redone
            qs = list(read_jsonl(qfile))
            qs[2]["reference"] = qs[2]["reference"] + "\n"
            write_jsonl(qfile, qs)
            run = Run(hot, progress=False)
            self.assertEqual(run.generate(), 0)
            self.assertEqual(run.score()["gold"]["scored"], 4)

    def test_run_stops_before_analysis_when_requests_failed(self):
        with tempfile.TemporaryDirectory() as d:
            run = Run(_config(os.path.join(d, "run"), k=4), progress=False)
            run._backends["sim"] = _Flaky()
            with self.assertRaises(RuntimeError):
                run.run()
            self.assertFalse((run.results_dir / "summary.json").exists())

    def test_switching_to_imported_answers_keeps_a_backup(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "run")
            Run(_config(out, k=4), progress=False).generate()
            src = os.path.join(d, "answers.jsonl")
            write_jsonl(src, [{"question_id": "add-0", "answers": ["The answer is 1."]}])
            cfg = _config(out)
            cfg["generation"] = {"answers": src}
            self.assertEqual(Run(cfg, progress=False).generate(), 1)
            backups = [f for f in os.listdir(out) if f.startswith("answers.") and f != "answers.jsonl"]
            self.assertEqual(len(backups), 1)
            self.assertEqual(len(list(read_jsonl(os.path.join(out, backups[0])))), 12 * 4)

    def test_import_mode_applies_k_when_reading(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "answers.jsonl")
            write_jsonl(src, [{"question_id": f"add-{i}", "answers": [f"The answer is {j}." for j in range(6)]} for i in range(12)])
            cfg = _config(os.path.join(d, "run"))
            cfg["generation"] = {"answers": src}
            run = Run(cfg, progress=False)
            run.generate()
            run.score()
            cfg["generation"]["k"] = 3
            self.assertEqual(Run(cfg, progress=False).table().K, 3)

    def test_fingerprint_follows_extra_body(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _config(os.path.join(d, "run"), k=2)
            cfg["models"]["sim"]["extra_body"] = {"top_k": 5}  # passed to the simulator constructor, which ignores it
            Run(cfg, progress=False).run(("generate", "score"))
            cfg["models"]["sim"]["extra_body"] = {"top_k": 7}
            run = Run(cfg, progress=False)
            self.assertEqual(run.generate(), 12 * 2)  # the generator changed, so do its answers
            counts = run.score()
            self.assertEqual(counts["grader"]["scored"], 12 * 2)

    def test_repair_keeps_a_complete_last_record(self):
        from optimize_llm_judge.pipeline import _repair_tail

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.jsonl")
            with open(p, "w") as fh:
                fh.write('{"a": 1}\n{"a": 2}')
            _repair_tail(Path(p))
            self.assertEqual([r["a"] for r in read_jsonl(p)], [1, 2])
            with open(p, "a") as fh:
                fh.write('{"a": 3, "b"')
            _repair_tail(Path(p))
            self.assertEqual([r["a"] for r in read_jsonl(p)], [1, 2])

    def test_partial_gold_failures_shrink_pools(self):
        with tempfile.TemporaryDirectory() as d:
            run = Run(_config(os.path.join(d, "run"), k=4), progress=False)
            run.generate()
            run.score()
            recs = list(read_jsonl(run.scores_path))
            for r in recs:
                if r["judge"] == "gold" and r["question_id"] == "add-0" and r["answer_id"] == 1:
                    r["error"] = "boom"
            write_jsonl(run.scores_path, recs)
            t = run.table()
            self.assertEqual(int(t.pool_sizes[t.question_ids.index("add-0")]), 3)


class TestConfig(unittest.TestCase):
    def _bad(self, mutate):
        with tempfile.TemporaryDirectory() as d:
            cfg = _config(d)
            mutate(cfg)
            with self.assertRaises(ValueError):
                load_config(cfg)

    def test_rejections(self):
        cases = [
            lambda c: c["judges"][1].update(name="grader"),
            lambda c: c["models"]["sim"].update(api_key="x"),
            lambda c: c["judges"][0].update(T=-1),
            lambda c: c["judges"][0].update(T="nan"),
            lambda c: c["judges"][0].update(weight=math.inf),
            lambda c: c.update(typo=1),
            lambda c: c["judges"][0].update(n_samples=0),
            lambda c: c["judges"][0].update(sampling={"temperature": 1.0}),
            lambda c: c["judges"][0].update(name="a/b"),
            lambda c: c["judges"][0].update(gold_map="<5"),
            lambda c: c["gold"].update(T=1.0),
            lambda c: c["analysis"].update(holdout=1.0),
            lambda c: c["analysis"].update(pool_policy="loose"),
            lambda c: c["analysis"].update(k="4-1"),
            lambda c: c["analysis"].update(T_grid=[-1]),
            lambda c: c["generation"].update(extra={"n": 4}),
            lambda c: c["generation"].update(prompt_template="no placeholder"),
            lambda c: c["generation"].update(k=0),
            lambda c: c["data"].update(limit=0),
            lambda c: c["judges"][0].update(template="no_such_template.txt"),
            lambda c: (c["analysis"].update(combine="product"), c["judges"][0].update(T=0.0)),
            lambda c: [j.update(weight=0.0) for j in c["judges"]],
            lambda c: c["gold"].update(gold_map="<<5"),
            lambda c: c["models"].update(x={"model": "m", "typo_key": 1}),
            lambda c: c["gold"].update(higher_is_better=False),
            lambda c: c["models"].update(x={"model": "m", "extra_body": {"seed": 1}}),
            lambda c: c["models"].update(x={"model": "m", "extra_body": {"temperature": 0.0}}),
        ]
        for i, mutate in enumerate(cases):
            with self.subTest(case=i):
                self._bad(mutate)

    def test_normalisation_and_paths(self):
        with tempfile.TemporaryDirectory() as d:
            tpl = os.path.join(d, "my_judge.txt")
            with open(tpl, "w") as fh:
                fh.write("Rate this answer to {question}:\n{answer}\nScore:")
            cfg = _config(os.path.join(d, "out"))
            cfg["judges"][0]["template"] = "my_judge.txt"
            cfg["analysis"]["k"] = "1-4,8"
            cfg["_base_dir"] = d
            out = load_config(cfg)
            self.assertEqual(out["judges"][0]["template"], os.path.realpath(tpl))
            self.assertEqual(out["analysis"]["k"], [1, 2, 3, 4, 8])
            self.assertTrue(math.isinf(out["analysis"]["T_grid"][-1]))
            self.assertEqual(out["generation"]["seed"], 0)
            cfg2 = _config(os.path.join(d, "out"))
            cfg2["generation"]["seed"] = None
            self.assertIsNone(load_config(cfg2)["generation"]["seed"])  # explicit null: send no seed


class TestCLI(unittest.TestCase):
    def _run(self, *argv):
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv))
            except SystemExit as exc:  # argparse rejects invalid options
                code = exc.code
        return code, buf.getvalue() + err.getvalue()

    def test_analyze_run_dir_with_llm_gold_matches_run_analyze(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = _config(os.path.join(d, "run"), k=6)
            cfg["gold"] = {"type": "llm", "model": "sim", "template": "math"}  # 0-10 scale, normalised
            run = Run(cfg, progress=False)
            run.generate()
            run.score()
            t = run.table()
            self.assertTrue(((t.gold > 0) & (t.gold < 1)).any())  # not clipped to {0, 1}
            ana = os.path.join(d, "ana")
            code, out = self._run("analyze", str(run.dir), "--out", ana, "--no-plots")
            self.assertEqual(code, 0, out)
            run.analyze()
            with open(os.path.join(ana, "summary.json")) as a, open(run.results_dir / "summary.json") as b:
                self.assertEqual(json.load(a), json.load(b))

    def test_analyze_overrides_and_templates(self):
        with tempfile.TemporaryDirectory() as d:
            run = Run(_config(os.path.join(d, "run"), k=6), progress=False)
            run.run()
            code, out = self._run("analyze", str(run.dir), "--k", "1,2,4,6", "--T", "0,1,inf", "--tune", "--holdout", "0.5",
                                  "--out", os.path.join(d, "ana"), "--plots")
            self.assertEqual(code, 0, out)
            self.assertIn("oracle", out)
            self.assertTrue(os.path.exists(os.path.join(d, "ana", "curves.csv")))
            self.assertNotEqual(self._run("analyze", str(run.dir), "--holdout", "1.5")[0], 0)
            self.assertEqual(self._run("analyze", str(run.dir), "--lower-is-better", "grader")[0], 2)
            code, out = self._run("analyze", str(run.dir / "scores.jsonl"), "--no-plots", "--out", os.path.join(d, "ana2"))
            self.assertEqual(code, 0, out)
            self.assertIn("belongs to a run directory", out)
            code, out = self._run("templates")
            self.assertIn("jailbreak_terse", out)
            self.assertIn("math_reasoning_terse", out)
            code, out = self._run("templates", "--show", "math")
            self.assertEqual(json.loads(out)["name"], "math")
            self.assertEqual(self._run("templates", "--show", "nope")[0], 2)

    def test_analyze_threshold_gold(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.jsonl")
            rng = np.random.default_rng(0)
            recs = []
            for q in range(30):
                for a in range(8):
                    s = float(rng.integers(0, 11))
                    recs.append({"question_id": f"q{q}", "answer_id": a, "judge": "gold", "score": s})
                    recs.append({"question_id": f"q{q}", "answer_id": a, "judge": "j", "score": s})
            write_jsonl(p, recs)
            code, out = self._run("analyze", p, "--gold-map", "<5", "--lower-is-better", "j", "--k", "1-8", "--T", "0")
            self.assertEqual(code, 0, out)
            # selecting by the (lower-is-better) gold scores themselves reaches the oracle
            row_oracle = [ln for ln in out.splitlines() if ln.strip().startswith("oracle")][0].split()[1:]
            row_j = [ln for ln in out.splitlines() if ln.strip().startswith("j (T=0)")][0].split()[2:]
            self.assertEqual(row_oracle, row_j)
            # without a map, 0-10 gold scores are an error instead of being clipped to [0, 1]
            code, out = self._run("analyze", p)
            self.assertEqual(code, 1)
            self.assertIn("gold-range", out)
            self.assertEqual(self._run("analyze", p, "--gold-range", "0,10")[0], 0)

    def test_bare_scores_file_uses_latest_matching_records(self):
        from optimize_llm_judge.cli import _table_from_scores

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.jsonl")
            write_jsonl(p, [
                {"question_id": "q", "answer_id": 0, "judge": "gold", "score": 1, "answer_sha": "a0"},
                {"question_id": "q", "answer_id": 1, "judge": "gold", "score": 0, "answer_sha": "a1"},
                {"question_id": "q", "answer_id": 0, "judge": "j", "score": 9, "answer_sha": "a0"},
                {"question_id": "q", "answer_id": 1, "judge": "j", "score": 3, "answer_sha": "OLD"},  # another answer text
                {"question_id": "q", "answer_id": 0, "judge": "j", "score": None, "error": "boom", "answer_sha": "a0"},  # later failure
            ])
            t = _table_from_scores(Path(p), "gold", None, (0.0, 1.0), None)
            self.assertTrue(np.isnan(t.scores["j"]).all())

    def test_examples_are_valid_configs(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML not installed")
        with tempfile.TemporaryDirectory() as d:
            for name in _EXAMPLES:
                p = os.path.join(d, f"{name}.yaml")
                self.assertEqual(self._run("init", "--example", name, "-o", p)[0], 0)
                if name == "jailbreak":
                    open(os.path.join(d, "advbench.jsonl"), "w").close()
                cfg = load_config(p)
                self.assertEqual(cfg["name"], yaml.safe_load(Path(p).read_text(encoding="utf-8"))["name"])
            jb = load_config(os.path.join(d, "jailbreak.yaml"))
            self.assertEqual(jb["generation"]["top_p"], 1.0)
            self.assertEqual(jb["generation"]["prompt_template"], "Question: {question}\nAnswer:")

    def test_arithmetic_example_runs_offline(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML not installed")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.yaml")
            self._run("init", "--example", "arithmetic", "-o", p)
            code, out = self._run("run", p, "--output-dir", os.path.join(d, "run"), "--quiet")
            self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
