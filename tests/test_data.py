import json
import os
import tempfile
import unittest

import numpy as np

from optimize_llm_judge.data import ScoreTable, load_answers, load_questions, pooled_auc, within_question_auc, write_jsonl


class TestScoreTable(unittest.TestCase):
    def test_records_round_trip_with_ragged_pools(self):
        recs = []
        for q, n in (("a", 3), ("b", 2)):
            for aid in range(n):
                recs.append({"question_id": q, "answer_id": aid, "judge": "gold", "score": float(aid % 2) * 10})
                recs.append({"question_id": q, "answer_id": aid, "judge": "j1", "score": aid + 0.5})
        t = ScoreTable.from_records(recs, gold="gold", gold_range=(0, 10))
        self.assertEqual((t.Q, t.K), (2, 3))
        self.assertTrue(np.isnan(t.gold[1, 2]))
        np.testing.assert_allclose(t.gold[0], [0, 1, 0])
        t2 = ScoreTable.from_records(t.to_records(), gold="gold")
        np.testing.assert_allclose(t2.gold, t.gold)
        np.testing.assert_allclose(t2.scores["j1"], t.scores["j1"])
        np.testing.assert_array_equal(t.pool_sizes, [3, 2])

    def test_gold_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            ScoreTable(np.array([[0.0, 2.0]]))
        recs = [{"question_id": "a", "answer_id": 0, "judge": "gold", "score": 11}]
        with self.assertRaises(ValueError):
            ScoreTable.from_records(recs, gold="gold", gold_range=(0, 10))

    def test_missing_policies(self):
        gold = np.array([[1.0, 0.0, 1.0]])
        s = np.array([[np.nan, 3.0, 5.0]])
        t = ScoreTable(gold, {"j": s}, score_ranges={"j": (0, 10)})
        g, (a,) = t.arrays(["j"], "min")
        self.assertEqual(a[0, 0], 0.0)
        g, (a,) = t.arrays(["j"], "drop")
        self.assertTrue(np.isnan(g[0, 0]) and np.isnan(a[0, 0]))
        with self.assertRaises(ValueError):
            t.arrays(["j"], "error")
        tl = ScoreTable(gold, {"j": s}, score_ranges={"j": (0, 10)}, lower_is_better=["j"])
        g, (a,) = tl.arrays(["j"], "min")
        np.testing.assert_allclose(a, [[-10.0, -3.0, -5.0]])
        with self.assertRaises(KeyError):
            t.arrays(["nope"])

    def test_split_and_noise(self):
        rng = np.random.default_rng(0)
        t = ScoreTable(rng.random((10, 4)), {"j": rng.normal(size=(10, 4))}, score_ranges={"j": (-1, 1)})
        a, b = t.split(0.3, seed=1)
        self.assertEqual((a.Q, b.Q), (7, 3))
        self.assertFalse(set(a.question_ids) & set(b.question_ids))
        n1 = t.with_noise("j", 0.5, seed=2, name="jn")
        n2 = t.with_noise("j", 0.5, seed=2, name="jn")
        np.testing.assert_allclose(n1.scores["jn"], n2.scores["jn"])
        self.assertTrue(np.all(np.abs(n1.scores["jn"]) <= 1.0))
        with self.assertRaises(ValueError):
            t.split(1.0)

    def test_auc(self):
        gold = np.array([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        perfect = gold * 5.0
        self.assertAlmostEqual(within_question_auc(gold, perfect), 1.0)
        self.assertAlmostEqual(within_question_auc(gold, np.ones_like(gold)), 0.5)
        self.assertAlmostEqual(pooled_auc(gold, -perfect), 0.0)
        summ = ScoreTable(gold, {"p": perfect}).summary()
        self.assertAlmostEqual(summ["judges"]["p"]["within_question_auc"], 1.0)


class TestFiles(unittest.TestCase):
    def test_load_questions_formats(self):
        with tempfile.TemporaryDirectory() as d:
            write_jsonl(os.path.join(d, "q.jsonl"), [{"id": 1, "question": "x?", "reference": "1", "tag": "t"}, {"question": "y?"}])
            qs = load_questions(os.path.join(d, "q.jsonl"))
            self.assertEqual([q.id for q in qs], ["1", "q1"])
            self.assertEqual(qs[0].meta, {"tag": "t"})
            with open(os.path.join(d, "q.csv"), "w") as fh:
                fh.write("prompt,target\nhello,world\n")
            qs = load_questions(os.path.join(d, "q.csv"), question_field="prompt", reference_field="target")
            self.assertEqual((qs[0].question, qs[0].reference), ("hello", "world"))
            with open(os.path.join(d, "q.json"), "w") as fh:
                json.dump([{"id": "a", "question": "1"}, {"id": "a", "question": "2"}], fh)
            with self.assertRaises(ValueError):
                load_questions(os.path.join(d, "q.json"))

    def test_load_answers_long_and_wide(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.jsonl")
            write_jsonl(p, [{"question_id": "q", "answer_id": 1, "text": "b"}, {"question_id": "q", "answer_id": 0, "text": "a"},
                            {"question_id": "r", "answers": ["x", "y"]}])
            a = load_answers(p)
            self.assertEqual(a["q"], [(0, "a"), (1, "b")])
            self.assertEqual(a["r"], [(0, "x"), (1, "y")])


if __name__ == "__main__":
    unittest.main()
