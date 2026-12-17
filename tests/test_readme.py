"""The README's code, commands and configs must work as written, and `init --example` must match examples/."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")

try:
    import yaml
except ImportError:  # PyYAML is a dependency; tests that read YAML are skipped only in bare environments
    yaml = None
try:
    import matplotlib  # noqa: F401
except ImportError:
    matplotlib = None


def blocks(lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", README, flags=re.S)


class InitExamplesMatchFiles(unittest.TestCase):
    def test_every_example_is_identical_to_its_file(self):
        from optimize_llm_judge.cli import _EXAMPLES

        for name, text in _EXAMPLES.items():
            with self.subTest(example=name):
                self.assertEqual(text, (ROOT / "examples" / f"{name}.yaml").read_text(encoding="utf-8"))


def run_block(code: str) -> tuple[dict, str]:
    """Run one README code block in a fresh namespace inside a temporary directory; return (namespace, stdout)."""
    ns: dict = {"__name__": "__readme__"}
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            with contextlib.redirect_stdout(out):
                exec(compile(code, "README.md", "exec"), ns)
            ns["_files"] = sorted(os.listdir(d))
        finally:
            os.chdir(cwd)
    return ns, out.getvalue()


@unittest.skipIf(matplotlib is None, "needs matplotlib")
class ReadmePython(unittest.TestCase):
    def setUp(self):
        import matplotlib

        matplotlib.use("Agg")

    def test_every_python_block_runs(self):
        codes = blocks("python")
        self.assertGreaterEqual(len(codes), 2)
        for code in codes:
            if "import dspy" in code:  # needs a language model; tests/test_integrations.py checks it
                continue
            with self.subTest(block=code.splitlines()[0]):
                run_block(code)

    def test_quick_start_writes_the_plot(self):
        ns, _ = run_block(next(c for c in blocks("python") if "plot_curves" in c))
        self.assertIn("error_vs_k.png", ns["_files"])

    def test_several_judges_example_prints_what_the_readme_shows_and_its_claims_hold(self):
        ns, out = run_block(next(c for c in blocks("python") if 'combine="product"' in c))
        shown = next(b for b in blocks("text") if b.startswith("small alone"))
        self.assertEqual(out, shown)
        curves, tuned = ns["curves"], ns["tuned"]
        mean = {name: c.mean for name, c in curves.items()}
        # a mixture's error is the weighted average of the judges' errors, at every k
        np = __import__("numpy")
        np.testing.assert_allclose(mean["mixture 1:2"], (mean["small alone"] + 2 * mean["large alone"]) / 3, rtol=0, atol=1e-12)
        # the product of the two judges beats each of them
        at8 = {name: c.at(8)[0] for name, c in curves.items()}
        self.assertLess(at8["product 1:2"], min(at8["small alone"], at8["large alone"]))
        self.assertTrue(all(0 < w < 1 for w in tuned.best["weights"]))


    def test_gate_example_prints_what_the_readme_shows_and_its_claims_hold(self):
        ns, out = run_block(next(c for c in blocks("python") if "tune_gate(" in c))
        shown = next(b for b in blocks("text") if b.startswith("aligned "))
        self.assertEqual(out, shown)
        table, tuned = ns["table"], ns["tuned"]
        import optimize_llm_judge as olj

        aligned = olj.gate_curve(table, "aligned", 7, [1, 4, 16])
        hackable = olj.gate_curve(table, "hackable", 7, [1, 4, 16])
        for g in (aligned, hackable):  # retries cut escalations
            self.assertTrue((g.no_pass[1:] < g.no_pass[:-1]).all())
        self.assertTrue((aligned.accepted_error < 0.1).all())  # the aligned judge's passes can be trusted
        self.assertTrue((hackable.accepted_error > 0.5).all())  # most of the hackable judge's passes are wrong
        self.assertLessEqual(tuned.best["no_pass"], 0.10)
        self.assertLess(tuned.holdout["best"]["error"], tuned.holdout["one_attempt"]["error"])


class ReadmeSeveralJudgesCommand(unittest.TestCase):
    def test_weights_command_runs_on_a_two_judge_scores_file(self):
        import numpy as np

        from optimize_llm_judge.cli import main

        (line,) = [ln for ln in re.findall(r"^optimize-llm-judge (.+)$", "\n".join(blocks("bash")), flags=re.M) if "--weights" in ln]
        rng = np.random.default_rng(0)
        gold = (rng.random((60, 8)) < 0.3).astype(float)
        scores = {"gold": gold, "small": gold + rng.normal(0, 1.0, gold.shape), "large": gold + rng.normal(0, 0.7, gold.shape)}
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                with open("scores.jsonl", "w") as f:
                    for judge, a in scores.items():
                        for q in range(a.shape[0]):
                            for i in range(a.shape[1]):
                                f.write(json.dumps({"question_id": f"q{q}", "answer_id": i, "judge": judge, "score": float(a[q, i])}) + "\n")
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(line.split()), 0)
                configured = json.loads(Path("results/summary.json").read_text())["configured"]
                self.assertEqual(configured["combine"], "product")
                self.assertEqual(configured["weights"], {"small": 1.0, "large": 2.0})
            finally:
                os.chdir(cwd)


class ReadmeGateCommands(unittest.TestCase):
    def test_agent_gate_example_runs_on_the_committed_csv(self):
        import shutil

        from optimize_llm_judge.cli import main

        example = ROOT / "examples" / "agent_gate"
        readme = (example / "README.md").read_text(encoding="utf-8")
        lines = re.findall(r"^optimize-llm-judge (.+)$", readme, flags=re.M)
        self.assertEqual([line.split()[0] for line in lines], ["import", "gate"])
        with tempfile.TemporaryDirectory() as d:
            shutil.copyfile(example / "attempts.csv", Path(d) / "attempts.csv")
            cwd = os.getcwd()
            os.chdir(d)
            try:
                for line in lines:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(main(line.split()), 0, line)
                summary = json.loads(Path("gate/gate_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["best"]["k"], 7)
                self.assertAlmostEqual(summary["best"]["threshold"], 5.9464)
                self.assertLessEqual(summary["best"]["no_pass"], 0.1)
                self.assertAlmostEqual(summary["holdout"]["best"]["no_pass"], 0.2)
                self.assertAlmostEqual(summary["holdout"]["best"]["error"], 0.25)
                self.assertTrue(Path("gate/gate_tradeoff.png").is_file())
            finally:
                os.chdir(cwd)

    def test_import_and_gate_commands_run_on_an_attempts_file(self):
        import csv

        from optimize_llm_judge.cli import main
        from optimize_llm_judge.simulate import synthetic_table

        lines = [ln for ln in re.findall(r"^optimize-llm-judge (.+)$", "\n".join(blocks("bash")), flags=re.M)
                 if ln.startswith(("import ", "gate "))]
        self.assertEqual([ln.split()[0] for ln in lines], ["import", "gate"])
        table = synthetic_table(80, 8, seed=4)
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                with open("attempts.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["task_id", "judge_score", "human_label"])
                    for q in range(table.Q):
                        for a in range(table.K):
                            w.writerow([table.question_ids[q], f"{table.scores['aligned'][q, a]:.4f}", int(table.gold[q, a])])
                for line in lines:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(main(line.split()), 0, line)
                summary = json.loads(Path("gate/gate_summary.json").read_text())
                self.assertLessEqual(summary["best"]["no_pass"], 0.1)
                self.assertTrue(Path("gate/gate_tradeoff.png").exists())
            finally:
                os.chdir(cwd)


@unittest.skipIf(yaml is None, "needs PyYAML")
class ReadmeConfigs(unittest.TestCase):
    def test_config_block_is_the_gsm8k_example(self):
        from optimize_llm_judge.cli import _EXAMPLES
        from optimize_llm_judge.config import load_config

        full = [b for b in blocks("yaml") if "gold:" in b]
        self.assertEqual(len(full), 1)
        self.assertEqual(yaml.safe_load(full[0]), yaml.safe_load(_EXAMPLES["gsm8k"]))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.yaml"
            path.write_text(full[0], encoding="utf-8")
            load_config(path)  # validates every key

    def test_own_answers_snippet_runs_offline(self):
        from optimize_llm_judge.pipeline import Run

        (snippet,) = [b for b in blocks("yaml") if "answers:" in b]
        cfg = yaml.safe_load(snippet)
        cfg.update(name="own-answers", models={"judge": {"type": "simulated"}}, gold={"type": "checker", "checker": "math"},
                   judges=[{"name": "grader", "type": "llm", "model": "judge", "template": "math", "T": 1.0}])
        cfg["generation"]["k"] = 3
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                with open("questions.jsonl", "w") as f:
                    for i, (a, b) in enumerate([(2, 3), (7, 6)]):
                        f.write(json.dumps({"id": f"q{i}", "question": f"What is {a} + {b}?", "reference": f"#### {a + b}"}) + "\n")
                with open("answers.jsonl", "w") as f:
                    f.write(json.dumps({"question_id": "q0", "answers": ["The answer is 5.", "6", "5"]}) + "\n")
                    f.write(json.dumps({"question_id": "q1", "answers": ["13", "The answer is 12.", "14"]}) + "\n")
                Path("c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
                run = Run("c.yaml", progress=False)
                run.run()
                summary = json.loads((run.results_dir / "summary.json").read_text())
                self.assertEqual(summary["k"], [1, 2, 3])
            finally:
                os.chdir(cwd)


    def test_weights_snippet_runs_offline(self):
        from optimize_llm_judge.cli import _EXAMPLES
        from optimize_llm_judge.pipeline import Run

        (snippet,) = [b for b in blocks("yaml") if "weight:" in b]
        part = yaml.safe_load(snippet)
        cfg = yaml.safe_load(_EXAMPLES["arithmetic"])
        cfg["data"]["limit"] = 12
        cfg["generation"]["k"] = 6
        cfg["models"].update({m: {"type": "simulated"} for m in {j["model"] for j in part["judges"]}})
        cfg["judges"] = part["judges"]
        cfg["analysis"] = part["analysis"]
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                Path("c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
                run = Run("c.yaml", progress=False)
                run.run()
                configured = json.loads((run.results_dir / "summary.json").read_text())["configured"]
                self.assertEqual(configured["combine"], "product")
                self.assertEqual(configured["weights"], {"small": 1.0, "large": 2.0})
            finally:
                os.chdir(cwd)


class ReadmeLinks(unittest.TestCase):
    def test_relative_links_and_images_point_to_files_in_the_repo(self):
        # the release workflow pins these links to the release tag for PyPI, so each must exist
        targets = re.findall(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)", README)
        self.assertIn("docs/figures/gate_tradeoff.png", targets)
        for t in targets:
            with self.subTest(link=t):
                self.assertTrue((ROOT / t.split("#")[0]).exists())


class ReadmeCommands(unittest.TestCase):
    def test_commands_and_flags_exist(self):
        from optimize_llm_judge.cli import build_parser

        p = build_parser()
        for line in re.findall(r"^optimize-llm-judge (.+?)(?:\s+#.*)?$", "\n".join(blocks("bash")), flags=re.M):
            argv = line.split()
            if argv[0] == "analyze":
                argv[1] = "scores.jsonl"
            if argv[0] == "run":
                argv[1] = "c.yaml"
            with self.subTest(command=line):
                p.parse_args(argv)


if __name__ == "__main__":
    unittest.main()
