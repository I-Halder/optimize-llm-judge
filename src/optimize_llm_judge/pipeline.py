"""End-to-end runs: questions -> answers -> judge scores -> analysis.

A run directory holds append-only JSONL files, so an interrupted run resumes
where it stopped and changing the analysis never re-queries a model::

    <output_dir>/
      config.json      resolved configuration: absolute paths, judge templates
                       embedded, header values redacted
      questions.jsonl  the questions, fixed by the generate stage
      answers.jsonl    {"question_id", "answer_id", "gen_sha", "question_sha", "text"}
      scores.jsonl     {"question_id", "answer_id", "judge", "judge_fp", "question_sha",
                        "answer_sha", "score", "raw_score", "raw", "error"}
      results/         summary.json, curves.csv, tune.csv, plots/*.png

Records are bound to what they describe: a generated answer counts only
while its generation settings and rendered prompt are unchanged
(``gen_sha``; an imported answer while its question is unchanged), and a
score counts only while
the question, the answer text (``answer_sha``) and the judge's configuration
(``judge_fp``: template, model, sampling) are unchanged. Editing a question,
an answer file or a judge therefore re-does exactly the affected work.
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import math
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import DEFAULT_T_GRID, error_curve, oracle_curve, prepare, random_curve, temperature_sweep, tune
from .backends import make_backend
from .config import REDACTED, RESERVED_GOLD_NAME, load_config, resolved_config  # noqa: F401  (re-exported for the CLI)
from .data import Question, ScoreTable, load_answers, load_questions, read_jsonl, text_sha, write_jsonl
from .datasets import load_builtin
from .generate import GenerationSettings, generate_answers, render_generation_input
from .judges import CheckerJudge, GoldMap, Judge, LLMJudge

__all__ = ["Run", "analyze_table"]

log = logging.getLogger(__name__)
_RAW_CHARS = 2000
# model settings that do not change what the model generates
_TRANSPORT_KEYS = {"base_url", "timeout", "max_retries", "api_key_env", "headers", "headers_env", "supports_n", "max_tokens_field"}


class _Progress:
    def __init__(self, total: int, label: str, enabled: bool = True):
        self.total, self.label, self.done = total, label, 0
        self.enabled = enabled and total > 0
        self.tty = sys.stderr.isatty()
        self._t0 = time.time()
        self._last = 0.0

    def __call__(self, n: int = 1) -> None:
        self.done += n
        now = time.time()
        if not self.enabled or (now - self._last < (2.0 if self.tty else 30.0) and self.done < self.total):
            return
        self._last = now
        rate = self.done / max(now - self._t0, 1e-9)
        msg = f"[{self.label}] {self.done}/{self.total} ({rate:.1f}/s)"
        if self.tty:
            print("\r" + msg, end="\n" if self.done >= self.total else "", file=sys.stderr, flush=True)
        else:
            print(msg, file=sys.stderr, flush=True)


def _repair_tail(path: Path) -> None:
    """Drop a partial last line (left by a crash) so appends stay valid JSONL."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return
        size = fh.seek(0, os.SEEK_END)
        fh.seek(max(0, size - (1 << 20)))
        tail = fh.read().rsplit(b"\n", 1)[-1]
        try:
            json.loads(tail)
        except ValueError:
            pass
        else:  # a complete record that only lacks its newline
            fh.seek(0, os.SEEK_END)
            fh.write(b"\n")
            return
        pos, chunk = size, 65536
        while pos > 0:
            start = max(0, pos - chunk)
            fh.seek(start)
            buf = fh.read(pos - start)
            i = buf.rfind(b"\n")
            if i >= 0:
                fh.truncate(start + i + 1)
                log.warning("%s: removed a truncated last line (%d bytes)", path, size - (start + i + 1))
                return
            pos = start
        fh.truncate(0)
        log.warning("%s: removed a truncated record", path)


class _LazyBackend:
    """A backend that is built on its first request.

    Analysing a run never sends a request, so it needs no credentials (an
    unset ``headers_env`` variable, or headers redacted in ``config.json``,
    only matter for the generate and score stages).
    """

    def __init__(self, factory, model: str, extra_body: Mapping[str, Any] | None = None, max_tokens_field: str = "auto"):
        self._factory = factory
        self._real = None
        self.model = model
        self.name = model
        self.extra_body = dict(extra_body or {})
        self.max_tokens_field = max_tokens_field

    def _get(self):
        if self._real is None:
            self._real = self._factory()
        return self._real

    def chat(self, *args, **kwargs):
        return self._get().chat(*args, **kwargs)

    def complete(self, *args, **kwargs):
        return self._get().complete(*args, **kwargs)

    def ping(self, *args, **kwargs):
        ping = getattr(self._get(), "ping", None)
        if callable(ping):
            ping(*args, **kwargs)

    def __getattr__(self, name):  # anything else (e.g. base_url, supports_n) lives on the real backend
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._get(), name)


class Run:
    """A configured experiment backed by a run directory.

    >>> run = Run("examples/arithmetic.yaml")        # doctest: +SKIP
    >>> run.run()                                     # generate, score, analyze

    The ``score`` and ``analyze`` stages use the questions recorded by the
    ``generate`` stage in ``questions.jsonl``.
    """

    def __init__(self, config: str | Path | Mapping[str, Any], output_dir: str | Path | None = None, progress: bool = True):
        self.config = load_config(config)
        out = Path(output_dir or self.config.get("output_dir") or Path("runs") / self.config["name"]).expanduser()
        self.dir = out if out.is_absolute() else (Path.cwd() / out)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.progress = progress
        self._backends: dict[str, Any] = {}
        self._judges: dict[str, tuple[Judge, Mapping[str, Any]]] | None = None
        self._pinged: set[int] = set()
        self.last_missing_answers = 0

    def _write_config(self) -> None:
        """Record the resolved configuration next to the records it produced.

        Called under the run lock by the stages that write records (``generate``
        and ``score``), so every run directory holding answers or scores also
        holds the configuration that made them, even if the run stops before
        analysis. It is deliberately not written when a ``Run`` is constructed:
        opening an existing directory to read or analyse it (possibly with
        another configuration) must not overwrite that directory's record.
        """
        text = json.dumps(_jsonable(resolved_config(self.config)), indent=2)
        path = self.dir / "config.json"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)

    # -- paths ---------------------------------------------------------------
    @property
    def questions_path(self) -> Path:
        return self.dir / "questions.jsonl"

    @property
    def answers_path(self) -> Path:
        return self.dir / "answers.jsonl"

    @property
    def scores_path(self) -> Path:
        return self.dir / "scores.jsonl"

    @property
    def results_dir(self) -> Path:
        return self.dir / "results"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Exclusive lock on the run directory while a stage writes to it."""
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows
            yield
            return
        fh = open(self.dir / ".lock", "a+")
        try:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"{self.dir} is in use by another optimize-llm-judge process") from None
            except OSError as exc:  # file systems without flock support
                log.warning("cannot lock %s (%s); make sure only one process writes to it", self.dir, exc)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()

    # -- building blocks -----------------------------------------------------
    def backend(self, name: str):
        """The backend of ``models.<name>``, built on its first request."""
        if name not in self._backends:
            spec = dict(self.config["models"][name])

            def build(spec=spec):
                if REDACTED in (spec.get("headers") or {}).values():
                    raise ValueError(
                        f"models.{name}.headers were redacted in this run's config.json; run generation and scoring "
                        "from the original config (and keep secrets in headers_env)"
                    )
                return make_backend(spec)

            model = spec.get("model") or spec.get("name") or ("simulated" if spec.get("type") == "simulated" else name)
            self._backends[name] = _LazyBackend(build, str(model), spec.get("extra_body"), spec.get("max_tokens_field", "auto"))
        return self._backends[name]

    def _preflight(self, backend: Any) -> None:
        if id(backend) in self._pinged:
            return
        ping = getattr(backend, "ping", None)
        if callable(ping):
            ping()
        self._pinged.add(id(backend))

    def questions(self) -> list[Question]:
        """Questions from the configured data source."""
        d = self.config["data"]
        if d.get("builtin"):
            return load_builtin(d["builtin"], split=d.get("split", "test"), limit=d.get("limit"), cache_dir=d.get("cache_dir"),
                                seed=self.config["seed"])
        return load_questions(
            d["path"],
            id_field=d.get("id_field", "id"),
            question_field=d.get("question_field", "question"),
            reference_field=d.get("reference_field", "reference"),
            limit=d.get("limit"),
            shuffle=bool(d.get("shuffle", False)),
            seed=self.config["seed"],
        )

    def recorded_questions(self) -> list[Question]:
        """The questions fixed by the generate stage (``questions.jsonl``)."""
        if not self.questions_path.exists():
            raise RuntimeError(f"{self.questions_path} does not exist; run the 'generate' stage first")
        return [Question.from_dict(r, i) for i, r in enumerate(read_jsonl(self.questions_path))]

    def judge(self, spec: Mapping[str, Any], name: str) -> Judge:
        hib = bool(spec.get("higher_is_better", True))
        if spec.get("type", "llm") == "checker":
            opts = dict(spec.get("options") or {})
            if spec.get("allow_exec"):
                opts["allow_exec"] = True
            ck = spec["checker"]
            if opts:
                ck = {"checker": ck, **opts} if isinstance(ck, str) else {**ck, **opts}
            return CheckerJudge(ck, name=name, higher_is_better=hib)
        return LLMJudge(
            self.backend(spec["model"]),
            spec.get("template", "math"),
            name=name,
            temperature=spec.get("temperature", 0.0),
            max_tokens=spec.get("max_tokens"),
            n_samples=int(spec.get("n_samples", 1)),
            seed=spec.get("seed"),
            higher_is_better=hib,
            sampling=spec.get("sampling"),
        )

    def judges(self) -> dict[str, tuple[Judge, Mapping[str, Any]]]:
        """``{name: (judge, spec)}``; the gold judge is named ``"gold"``."""
        if self._judges is None:
            out = {RESERVED_GOLD_NAME: (self.judge(self.config["gold"], RESERVED_GOLD_NAME), self.config["gold"])}
            for spec in self.config["judges"]:
                out[spec["name"]] = (self.judge(spec, spec["name"]), spec)
            self._judges = out
        return self._judges

    def gold_map(self) -> GoldMap:
        judge, spec = self.judges()[RESERVED_GOLD_NAME]
        return GoldMap.from_spec(spec.get("gold_map"), judge.score_range)

    def generation_settings(self) -> GenerationSettings | None:
        """The sampling settings of the generate stage (``None`` when answers are imported)."""
        g = self.config["generation"]
        if g.get("answers"):
            return None
        return GenerationSettings(
            mode=g["mode"], prompt_template=g["prompt_template"], system_prompt=g.get("system_prompt"),
            temperature=g.get("temperature"), top_p=g.get("top_p"), max_tokens=g.get("max_tokens"), stop=g.get("stop"),
            n_per_request=g["n_per_request"], seed=g.get("seed"), extra=dict(g.get("extra") or {}),
        )

    def generation_shas(self, questions: Sequence[Question]) -> dict[str, str]:
        """Per question, a fingerprint of everything that shapes its generated answers:
        the generator (model settings except transport), the sampling settings
        and the rendered prompt (``{}`` when answers are imported)."""
        settings = self.generation_settings()
        if settings is None:
            return {}
        g = self.config["generation"]
        model = {k: v for k, v in self.config["models"][g["model"]].items() if k not in _TRANSPORT_KEYS}
        base = json.dumps({"model": model, "mode": settings.mode, "system_prompt": settings.system_prompt,
                           "temperature": settings.temperature, "top_p": settings.top_p, "max_tokens": settings.max_tokens,
                           "stop": settings.stop, "extra": settings.extra}, sort_keys=True, default=str)
        return {q.id: text_sha(base + "\x1f" + json.dumps(render_generation_input(q, settings), sort_keys=True)) for q in questions}

    # -- stored records ------------------------------------------------------
    def stored_answers(self, questions: Sequence[Question] | None = None) -> dict[str, dict[int, str]]:
        """Valid stored answers ``{question_id: {answer_id: text}}``.

        A generated answer counts only while its generation fingerprint
        (:meth:`generation_shas`) is unchanged; an imported answer while its
        question is unchanged. For a repeated ``(question_id, answer_id)`` the
        first valid record wins. With ``generation.k`` set, a pool holds ids
        below ``k`` (generated) or the first ``k`` ids (imported).
        """
        qs = self.recorded_questions() if questions is None else questions
        gen = self.generation_shas(qs)
        sha = gen or {q.id: q.sha for q in qs}
        field = "gen_sha" if gen else "question_sha"
        out: dict[str, dict[int, str]] = {}
        stale = 0
        if self.answers_path.exists():
            for rec in read_jsonl(self.answers_path, tolerate_truncated_last_line=True):
                qid = str(rec.get("question_id"))
                if qid not in sha:
                    continue
                if rec.get(field) != sha[qid]:
                    stale += 1
                    continue
                out.setdefault(qid, {}).setdefault(int(rec["answer_id"]), str(rec.get("text", "")))
        if stale:
            log.info("%s: ignored %d answers generated with other settings or for edited questions", self.answers_path, stale)
        k = (self.config.get("generation") or {}).get("k")
        if k is not None:
            if gen:
                out = {q: {a: t for a, t in items.items() if a < k} for q, items in out.items()}
            else:
                out = {q: dict(sorted(items.items())[: int(k)]) for q, items in out.items()}
        return out

    def valid_scores(self) -> dict[tuple[str, int, str], dict]:
        """Score records that count: ``{(question_id, answer_id, judge): record}``.

        For every current answer and judge, the latest successful judgement by
        the judge's current configuration. ``record["score"]`` is the judge's
        own (unmapped) score; the gold mapping is applied by :meth:`table`.
        """
        qs = self.recorded_questions()
        return self._valid_scores(qs, self.stored_answers(qs))

    def _valid_scores(self, questions: Sequence[Question], answers: Mapping[str, Mapping[int, str]]) -> dict[tuple[str, int, str], dict]:
        """Latest successful record per ``(question_id, answer_id, judge)`` that
        matches the current question, answer text and judge configuration."""
        fps = {name: j.fingerprint() for name, (j, _) in self.judges().items()}
        qsha = {q.id: q.sha for q in questions}
        sha = {(q, a): text_sha(t) for q, items in answers.items() for a, t in items.items()}
        out: dict[tuple[str, int, str], dict] = {}
        if self.scores_path.exists():
            for r in read_jsonl(self.scores_path, tolerate_truncated_last_line=True):
                name = str(r.get("judge"))
                key = (str(r.get("question_id")), int(r.get("answer_id", -1)))
                if r.get("error") or name not in fps or key not in sha:
                    continue
                if r.get("judge_fp") != fps[name] or r.get("answer_sha") != sha[key] or r.get("question_sha") != qsha.get(key[0]):
                    continue
                out[(key[0], key[1], name)] = r
        return out

    # -- stages --------------------------------------------------------------
    def generate(self) -> int:
        """Import or generate answers; returns the number of answers written."""
        qs = self.questions()
        g = self.config["generation"]
        self.last_missing_answers = 0
        with self._locked():
            self._write_config()
            write_jsonl(self.questions_path, [q.to_dict() for q in qs])
            if g.get("answers"):
                return self._import_answers(qs, g)
            k = int(g["k"])
            have = self.stored_answers(qs)
            missing = {q.id: [i for i in range(k) if i not in have.get(q.id, {})] for q in qs}
            need = sum(len(v) for v in missing.values())
            if need == 0:
                return 0
            backend = self.backend(g["model"])
            self._preflight(backend)
            settings = self.generation_settings()
            gen = self.generation_shas(qs)
            sha = {q.id: q.sha for q in qs}
            written = 0
            prog = _Progress(need, "generate", self.progress)
            _repair_tail(self.answers_path)
            with open(self.answers_path, "a", encoding="utf-8") as fh:

                def save(qid: str, start: int, texts: list[str]) -> None:
                    nonlocal written
                    for j, t in enumerate(texts):
                        fh.write(json.dumps({"question_id": qid, "answer_id": start + j, "gen_sha": gen[qid],
                                             "question_sha": sha[qid], "text": t}) + "\n")
                    fh.flush()
                    written += len(texts)

                generate_answers(qs, backend, k, settings, missing_ids=missing, concurrency=g["concurrency"], on_answers=save, progress=prog)
            self.last_missing_answers = need - written
            if written < need:
                log.warning("%d of %d answers are still missing (failed requests); rerun the generate stage to fill them", need - written, need)
            return written

    def _import_answers(self, qs: Sequence[Question], g: Mapping[str, Any]) -> int:
        src = load_answers(g["answers"])
        k = g.get("k")
        known = {q.id for q in qs}
        recs = []
        for q in qs:
            items = src.get(q.id, [])
            if k is not None:
                items = items[: int(k)]
            recs.extend({"question_id": q.id, "answer_id": aid, "question_sha": q.sha, "text": t} for aid, t in items)
        if self.answers_path.exists():  # never silently delete answers the import does not contain
            keep = {(r["question_id"], int(r["answer_id"]), r["text"]) for r in recs}
            old = list(read_jsonl(self.answers_path, tolerate_truncated_last_line=True))
            lost = [r for r in old if (str(r.get("question_id")), int(r.get("answer_id", -1)), str(r.get("text", ""))) not in keep]
            if lost:
                backup = self.answers_path.with_name(f"answers.{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
                os.replace(self.answers_path, backup)
                log.warning("moved %d stored answers that the import does not contain to %s", len(lost), backup)
        tmp = self.answers_path.with_suffix(".jsonl.tmp")
        write_jsonl(tmp, recs)
        os.replace(tmp, self.answers_path)
        n_missing = len(known - set(src))
        n_unknown = len(set(src) - known)
        if n_missing:
            log.warning("%d of %d questions have no imported answers", n_missing, len(qs))
        if n_unknown:
            log.warning("%d answer sets refer to unknown question ids and were skipped", n_unknown)
        return len(recs)

    def score(self, judges: Sequence[str] | None = None) -> dict[str, dict[str, int]]:
        """Score every stored answer with every judge, skipping valid stored scores.

        Returns ``{judge: {"scored": n_ok, "failed": n_failed}}`` for this call.
        """
        qs = self.recorded_questions()
        qmap = {q.id: q for q in qs}
        answers = self.stored_answers(qs)
        specs = self.judges()
        if judges is not None:
            unknown = set(judges) - set(specs)
            if unknown:
                raise ValueError(f"unknown judge(s) {sorted(unknown)}; configured: {sorted(specs)}")
        counts: dict[str, dict[str, int]] = {}
        with self._locked():
            self._write_config()
            done = self._valid_scores(qs, answers)
            _repair_tail(self.scores_path)
            with open(self.scores_path, "a", encoding="utf-8") as fh:
                for name, (judge, spec) in specs.items():
                    if judges is not None and name not in judges:
                        continue
                    todo = [(qid, aid, text) for qid in qmap if qid in answers for aid, text in sorted(answers[qid].items())
                            if (qid, aid, name) not in done]
                    c = counts[name] = {"scored": 0, "failed": 0}
                    if not todo:
                        continue
                    if isinstance(judge, LLMJudge):
                        self._preflight(judge.backend)
                    fp = judge.fingerprint()
                    prog = _Progress(len(todo), f"judge:{name}", self.progress)

                    def save(i: int, res, _todo=todo, _name=name, _fp=fp, _c=c) -> None:
                        qid, aid, text = _todo[i]
                        ok = res.error is None
                        score = res.score if (res.score is not None and math.isfinite(res.score)) else None
                        rec = {"question_id": qid, "answer_id": aid, "judge": _name, "judge_fp": _fp,
                               "question_sha": qmap[qid].sha, "answer_sha": text_sha(text),
                               "score": score, "raw_score": res.raw_score, "raw": (res.raw or "")[:_RAW_CHARS], "error": res.error}
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        _c["scored" if ok else "failed"] += 1

                    judge.score_many([(qmap[qid], text) for qid, _, text in todo], concurrency=int(spec.get("concurrency", 8)),
                                     on_result=save, progress=prog)
                    if c["failed"]:
                        log.warning("judge %s: %d of %d judgements failed; rerun the score stage to retry them", name, c["failed"], len(todo))
        return counts

    def table(self, gold_map: GoldMap | None = None) -> ScoreTable:
        """The run's score table (gold mapped to [0, 1]); missing scores are NaN.

        ``gold_map`` overrides the configured mapping of the gold judge's scores.
        """
        qs = self.recorded_questions()
        answers = self.stored_answers(qs)
        specs = self.judges()
        valid = self._valid_scores(qs, answers)
        if not any(name == RESERVED_GOLD_NAME for (_, _, name) in valid):
            raise RuntimeError("no gold scores stored for the current answers and gold judge; run the 'score' stage first")
        gmap = gold_map if gold_map is not None else self.gold_map()
        present = [q.id for q in qs if answers.get(q.id)]
        recs = []
        for qid in present:
            for aid in sorted(answers[qid]):
                for name in specs:
                    r = valid.get((qid, aid, name)) or {}
                    recs.append({"question_id": qid, "answer_id": aid, "judge": name, "score": r.get("score"),
                                 "raw_score": r.get("raw_score")})
        gold_idx = [i for i, r in enumerate(recs) if r["judge"] == RESERVED_GOLD_NAME and r["score"] is not None]
        mapped = gmap(np.array([recs[i]["score"] for i in gold_idx], dtype=float))
        for i, v in zip(gold_idx, mapped):
            recs[i]["score"] = None if math.isnan(v) else float(v)
        n_no_gold = sum(1 for r in recs if r["judge"] == RESERVED_GOLD_NAME and r["score"] is None)
        if n_no_gold:
            log.warning("%d answers have no gold score (failed or unparseable) and are left out of the pools", n_no_gold)
        ranges = {n: j.score_range for n, (j, _) in specs.items() if n != RESERVED_GOLD_NAME}
        lower = [n for n, (j, _) in specs.items() if n != RESERVED_GOLD_NAME and not j.higher_is_better]
        table = ScoreTable.from_records(recs, gold=RESERVED_GOLD_NAME, gold_range=(0.0, 1.0), score_ranges=ranges,
                                        question_ids=present, lower_is_better=lower)
        table.meta["answers_without_gold"] = int(n_no_gold)
        table.meta["questions_without_answers"] = int(len(qs) - len(present))
        return table

    def analyze(self) -> dict[str, Any]:
        """Curves, sweeps, tuning and plots; written to ``results/``."""
        return analyze_table(self.table(), self.config["judges"], self.config["analysis"], self.results_dir, seed=self.config["seed"])

    def run(self, stages: Sequence[str] = ("generate", "score", "analyze")) -> dict[str, Any] | None:
        bad = set(stages) - {"generate", "score", "analyze"}
        if bad:
            raise ValueError(f"unknown stage(s) {sorted(bad)}")
        out = None
        problems = []
        if "generate" in stages:
            self.generate()
            if self.last_missing_answers:
                problems.append(f"{self.last_missing_answers} answers could not be generated")
        if "score" in stages:
            failed = sum(c["failed"] for c in self.score().values())
            if failed:
                problems.append(f"{failed} judgements failed")
        if problems and "analyze" in stages:
            raise RuntimeError("; ".join(problems) + ". Rerun to retry them (finished work is kept), or run the analyze "
                               "stage on its own to analyse the complete records.")
        if "analyze" in stages:
            out = self.analyze()
        return out


def analyze_table(
    table: ScoreTable,
    judges: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    *,
    seed: int = 0,
    curves_out: list | None = None,
) -> dict[str, Any]:
    """Oracle/random references, a temperature sweep per judge, the configured
    combination, and tuning; optionally written to ``out_dir``.

    ``judges`` are ``{"name", "T", "weight"}`` mappings. The missing-score and
    pool-size policies are applied once, so every curve uses the same questions,
    pools and ``k`` values. If ``curves_out`` is a list, the computed
    :class:`~optimize_llm_judge.analysis.Curve` objects are appended to it.
    """
    ana = dict(analysis or {})
    meta = dict(table.meta)
    names = [str(j["name"]) for j in judges]
    unknown = [n for n in names if n not in table.judges]
    if unknown:
        raise ValueError(f"judges {unknown} have no scores in the table (available: {table.judges})")
    method = ana.get("method", "exact")
    combine = ana.get("combine", "mixture")
    T_grid = ana.get("T_grid") or list(DEFAULT_T_GRID)
    table, ks, missing = prepare(table, names, ana.get("k"), missing=ana.get("missing", "min"), pool_policy=ana.get("pool_policy", "strict"))
    curves = [oracle_curve(table, ks), random_curve(table, ks)]
    sweeps = {j: temperature_sweep(table, [j], T_grid, ks, missing=missing, method=method) for j in names}
    for sw in sweeps.values():
        curves.extend(sw.curves())
    configured = None
    if names:
        configured = error_curve(table, names, {str(s["name"]): float(s.get("T", 1.0)) for s in judges}, ks,
                                 weights={str(s["name"]): float(s.get("weight", 1.0)) for s in judges}, combine=combine,
                                 missing=missing, method=method, name="configured")
        curves.append(configured)
    if curves_out is not None:
        curves_out.extend(curves)
    summary: dict[str, Any] = {"table": table.summary(), "k": [int(x) for x in ks], "oracle": curves[0].best(), "random": curves[1].best()}
    for key in ("answers_without_gold", "questions_without_answers"):
        if key in meta:
            summary[key] = meta[key]
    if configured is not None:
        summary["configured"] = {"T": {s["name"]: s.get("T", 1.0) for s in judges}, "weights": {s["name"]: s.get("weight", 1.0) for s in judges},
                                 "combine": combine, "best": configured.best(), "best_one_se": configured.best(one_se=True)}
    summary["per_judge_best"] = {j: sweeps[j].best() for j in names}
    tr = None
    if names and ana.get("tune", True):
        tr = tune(table, names, k=ks, T_grid=T_grid, combine=combine, weight_step=float(ana.get("weight_step", 0.25)),
                  cost_per_sample=float(ana.get("cost_per_sample", 0.0)), holdout=float(ana.get("holdout", 0.0)),
                  seed=int(seed), missing=missing, method=method)
        summary["tune"] = tr.to_dict()
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / "curves.csv", [r for c in curves for r in c.to_records()])
        if tr is not None:
            _write_csv(out / "tune.csv", tr.table)
        (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
        if ana.get("plots", True):
            _plots(out / "plots", curves, sweeps, configured)
    return summary


def _plots(pdir: Path, curves, sweeps, configured) -> None:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    from .plotting import plot_curves, plot_heatmap, plot_sweep

    pdir.mkdir(parents=True, exist_ok=True)
    refs = curves[:2]
    for j, sw in sweeps.items():
        for fname, (fig, _) in ((f"error_vs_k_{j}.png", plot_curves(sw.curves(), reference=refs, title=f"{j}: error vs k")),
                                (f"error_vs_T_{j}.png", plot_sweep(sw, title=f"{j}: error vs T")),
                                (f"heatmap_{j}.png", plot_heatmap(sw, title=f"{j}: error over (T, k)"))):
            fig.savefig(pdir / fname, dpi=150)
            plt.close(fig)
    if configured is not None:
        fig, _ = plot_curves([configured], reference=refs, mark_best=True, title="configured selection")
        fig.savefig(pdir / "configured.png", dpi=150)
        plt.close(fig)


def _jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return "inf" if math.isinf(v) and v > 0 else ("-inf" if math.isinf(v) else (None if math.isnan(v) else v))
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for key in r:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        if not keys:
            return
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(_jsonable(v)) if isinstance(v, (list, tuple, dict)) else _jsonable(v)) for k, v in r.items()})
