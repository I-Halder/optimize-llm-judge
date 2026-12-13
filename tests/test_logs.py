"""Reading agent logs with one row per attempt."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optimize_llm_judge import ScoreTable, read_logs

ROWS = [
    {"task_id": "t1", "attempt": "0", "judge_score": "7.5", "other": "1", "human_label": "1"},
    {"task_id": "t1", "attempt": "1", "judge_score": "", "other": "2", "human_label": "false"},   # failed judgement
    {"task_id": "t1", "attempt": "2", "judge_score": "3", "other": "3", "human_label": ""},       # unlabelled
    {"task_id": "t2", "attempt": "1", "judge_score": "9", "other": "4", "human_label": "pass"},
    {"task_id": "t2", "attempt": "0", "judge_score": "2", "other": "5", "human_label": "0.5"},
]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def same(a, b):
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1))


class ReadLogs(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.csv = Path(self.dir.name) / "attempts.csv"
        write_csv(self.csv, ROWS)

    def read(self, source, **kw):
        kw.setdefault("judges", ["judge_score"])
        return read_logs(source, task="task_id", attempt="attempt", gold="human_label", **kw)

    def test_csv_cells_become_gold_scores_and_missing_values(self):
        t = self.read(self.csv)
        self.assertEqual(t.question_ids, ["t1", "t2"])
        same(t.gold, np.array([[1.0, 0.0, np.nan], [0.5, 1.0, np.nan]]))
        same(t.scores["judge_score"], np.array([[7.5, np.nan, 3.0], [2.0, 9.0, np.nan]]))
        np.testing.assert_array_equal(t.answer_ids, [[0, 1, 2], [0, 1, -1]])  # columns follow the attempt ids
        np.testing.assert_array_equal(t.pool_sizes, [2, 2])

    def test_records_jsonl_and_json_give_the_same_table(self):
        ref = self.read(self.csv)
        jl = Path(self.dir.name) / "a.jsonl"
        jl.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
        js = Path(self.dir.name) / "a.json"
        js.write_text(json.dumps(ROWS))
        for source in (ROWS, jl, js):
            t = self.read(source)
            same(t.gold, ref.gold)
            same(t.scores["judge_score"], ref.scores["judge_score"])

    def test_round_trip_through_the_scores_format(self):
        t = self.read(self.csv, judges={"judge": "judge_score", "cheap": "other"})
        path = Path(self.dir.name) / "scores.jsonl"
        t.to_jsonl(path)
        back = ScoreTable.from_jsonl(path)
        same(back.gold, t.gold)
        for j in ("judge", "cheap"):
            same(back.scores[j], t.scores[j])
        self.assertEqual(back.question_ids, t.question_ids)

    def test_attempt_order_without_an_attempt_column_and_string_ids(self):
        t = read_logs(ROWS, task="task_id", judges=["judge_score"], gold="human_label")
        same(t.scores["judge_score"], np.array([[7.5, np.nan, 3.0], [9.0, 2.0, np.nan]]))  # order of appearance
        rows = [dict(r, attempt=f"run-{r['attempt']}") for r in ROWS]
        t = self.read(rows)
        np.testing.assert_array_equal(t.pool_sizes, [2, 2])
        with self.assertRaisesRegex(ValueError, "twice"):
            self.read(ROWS + [ROWS[0]])

    def test_gold_scales_and_threshold_maps(self):
        rows = [dict(r, human_label=v) for r, v in zip(ROWS, ["8", "2", "", "10", "4"])]
        with self.assertRaisesRegex(ValueError, "not \\[0, 1\\]"):
            self.read(rows)
        same(self.read(rows, gold_range=(0, 10)).gold, np.array([[0.8, 0.2, np.nan], [0.4, 1.0, np.nan]]))
        same(self.read(rows, gold_map=">=5").gold, np.array([[1.0, 0.0, np.nan], [0.0, 1.0, np.nan]]))
        same(self.read(rows, gold_map="invert", gold_range=(0, 10)).gold, np.array([[0.2, 0.8, np.nan], [0.6, 0.0, np.nan]]))

    def test_lower_is_better_and_errors(self):
        t = self.read(self.csv, judges={"j": "judge_score"}, lower_is_better=["j"])
        self.assertEqual(t.lower_is_better, {"j"})
        with self.assertRaises(KeyError):
            self.read(self.csv, judges=["missing_column"])
        with self.assertRaisesRegex(ValueError, "not a number"):
            self.read([dict(ROWS[0], judge_score="high")])
        with self.assertRaisesRegex(ValueError, "no row has a gold label"):
            self.read([dict(r, human_label="") for r in ROWS])
        with self.assertRaises(KeyError):
            self.read(self.csv, lower_is_better=["unknown"])


class StoppedLogsWarning(unittest.TestCase):
    def rows(self, stop):
        rng = np.random.default_rng(0)
        out = []
        for t in range(40):
            for _ in range(6):
                score = float(rng.integers(0, 10))
                out.append({"task": f"t{t}", "score": score, "gold": float(score >= 5)})
                if stop and score >= 7:  # a live gate stops at the first pass
                    break
            if stop and out[-1]["score"] < 7:
                out[-1]["score"] = 9.0  # pretend the last attempt passed
        return out

    def test_logs_of_a_live_gate_warn_and_full_logs_do_not(self):
        with self.assertLogs("optimize_llm_judge.logs", level="WARNING") as cm:
            read_logs(self.rows(stop=True), task="task", judges=["score"], gold="gold")
        self.assertIn("live gate", "\n".join(cm.output))
        with self.assertNoLogs("optimize_llm_judge.logs", level="WARNING"):
            read_logs(self.rows(stop=False), task="task", judges=["score"], gold="gold")


class ImportCommand(unittest.TestCase):
    def test_import_then_gate(self):
        from optimize_llm_judge.cli import main
        from optimize_llm_judge.simulate import synthetic_table

        table = synthetic_table(60, 6, seed=1)
        rows = [{"task_id": table.question_ids[q], "judge_score": f"{table.scores['aligned'][q, a]:.4f}",
                 "human_label": "" if (q + a) % 7 == 0 and a > 3 else str(int(table.gold[q, a]))}
                for q in range(table.Q) for a in range(table.K)]
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                write_csv("attempts.csv", rows)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["import", "attempts.csv", "--task", "task_id", "--judge", "judge_score",
                                           "--gold", "human_label", "-o", "scores.jsonl"]), 0)
                self.assertIn("tasks=60", out.getvalue())
                back = ScoreTable.from_jsonl("scores.jsonl")
                self.assertEqual(back.judges, ["judge_score"])
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = main(["gate", "scores.jsonl", "--judge", "judge_score", "--max-escalation", "0.2",
                                 "--pool-policy", "common", "--k", "1-5"])
                self.assertEqual(code, 0)
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
