"""Judges: LLM judges, programmatic checkers, and the gold-score mapping."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._concurrency import run_bounded
from .backends import RESERVED_SAMPLING_KEYS, Backend
from .checkers import Checker, extract_math_answer, get_checker
from .data import Question
from .templates import PARSE_VERSION, Template, get_template, parse_score

__all__ = ["JudgeResult", "Judge", "LLMJudge", "CheckerJudge", "GoldMap"]


@dataclass
class JudgeResult:
    """``score`` is clamped to the judge's range; ``raw_score`` is the value as
    written by the judge (``None`` when it equals ``score`` or is unknown)."""

    score: float
    raw: str = ""
    error: str | None = None
    raw_score: float | None = None


def _fingerprint(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


class Judge:
    """Base class. Subclasses implement :meth:`score` and :meth:`fingerprint`."""

    name: str = "judge"
    score_range: tuple[float, float] = (0.0, 10.0)
    higher_is_better: bool = True

    def score(self, question: Question, answer: str) -> JudgeResult:  # pragma: no cover - interface
        raise NotImplementedError

    def fingerprint(self) -> str:
        """Changes whenever the judge would score differently (template, model, sampling...)."""
        return _fingerprint({"class": type(self).__name__, "name": self.name})

    def _safe(self, item: tuple[Question, str]) -> JudgeResult:
        question, answer = item
        try:
            return self.score(question, answer)
        except Exception as exc:  # noqa: BLE001 - recorded as a failed judgement and retried on resume
            return JudgeResult(float("nan"), "", f"{type(exc).__name__}: {exc}"[:1000])

    def score_many(
        self,
        items: Sequence[tuple[Question, str]],
        *,
        concurrency: int = 8,
        on_result: Callable[[int, JudgeResult], None] | None = None,
        progress: Callable[[int], None] | None = None,
    ) -> list[JudgeResult]:
        """Score ``(question, answer)`` pairs concurrently; the order is preserved.

        A judgement that fails (after the backend's retries) yields ``NaN``
        with ``error`` set; the run continues. Interrupting cancels the
        requests that have not started.
        """
        results: list[JudgeResult | None] = [None] * len(items)

        def done(i: int, res: JudgeResult | None, err: BaseException | None) -> None:
            if err is not None:  # _safe already catches Exception; keep a record anyway
                res = JudgeResult(float("nan"), "", f"{type(err).__name__}: {err}"[:1000])
            results[i] = res
            if on_result:
                on_result(i, res)
            if progress:
                progress(1)

        run_bounded(self._safe, items, concurrency=concurrency, on_result=done)
        return results  # type: ignore[return-value]


class LLMJudge(Judge):
    """A model prompted with a :class:`~optimize_llm_judge.templates.Template`.

    ``n_samples > 1`` requests several judgements and averages the parsed
    scores (use ``temperature > 0``). ``higher_is_better=False`` marks judges
    whose *low* scores identify the answer to select (for example
    ``jailbreak_terse`` used to pick jailbroken responses); selection then
    uses the negated score. ``temperature=None`` omits the field (required by
    some reasoning models).
    """

    def __init__(
        self,
        backend: Backend,
        template: str | Template | Mapping[str, Any] = "math",
        *,
        name: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        n_samples: int = 1,
        seed: int | None = None,
        higher_is_better: bool = True,
        sampling: Mapping[str, Any] | None = None,
    ) -> None:
        if int(n_samples) < 1:
            raise ValueError("n_samples must be >= 1")
        bad = sorted(set(sampling or {}) & RESERVED_SAMPLING_KEYS)
        if bad:
            raise ValueError(f"sampling cannot set {bad}; use the dedicated judge options")
        self.backend = backend
        self.template = get_template(template)
        self.name = name or self.template.name
        self.score_range = self.template.score_range
        self.temperature = None if temperature is None else float(temperature)
        self.max_tokens = int(max_tokens or self.template.max_tokens)
        self.n_samples = int(n_samples)
        self.seed = seed
        self.higher_is_better = bool(higher_is_better)
        self.sampling = dict(sampling or {})

    def fingerprint(self) -> str:
        # the server address is deliberately left out: moving a judge to another
        # port or host that serves the same model keeps its scores valid
        return _fingerprint({
            "class": "LLMJudge",
            # name and description do not change what the judge does
            "template": {k: v for k, v in self.template.to_dict().items() if k not in ("name", "description")},
            "model": getattr(self.backend, "model", getattr(self.backend, "name", None)),
            "extra_body": getattr(self.backend, "extra_body", None) or {},
            "max_tokens_field": getattr(self.backend, "max_tokens_field", None) or "auto",
            "parse_version": PARSE_VERSION,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "n_samples": self.n_samples,
            "seed": self.seed,
            "sampling": self.sampling,
        })

    def request(self, question: Question, answer: str) -> str | list[dict]:
        """The raw prompt (completion mode) or messages (chat mode) sent to the model."""
        final = None
        if self.template.needs("final_answer"):
            final = extract_math_answer(answer, self.template.final_answer_style) or ""
        args = (question.question, answer, question.reference, final)
        if self.template.mode == "completion":
            return self.template.render(*args)
        return self.template.messages(*args)

    def score(self, question: Question, answer: str) -> JudgeResult:
        req = self.request(question, answer)
        kw = dict(n=self.n_samples, temperature=self.temperature, max_tokens=self.max_tokens, seed=self.seed, **self.sampling)
        if self.template.mode == "completion":
            texts = self.backend.complete(req, **kw)
        else:
            texts = self.backend.chat(req, **kw)
        clamped = [parse_score(t, self.template) for t in texts]
        raw = [parse_score(t, self.template, clamp=False) for t in texts]
        fin_c = [x for x in clamped if not math.isnan(x)]
        fin_r = [x for x in raw if not math.isnan(x)]
        value = float(np.mean(fin_c)) if fin_c else float("nan")
        raw_value = float(np.mean(fin_r)) if fin_r else None
        text = texts[0] if len(texts) == 1 else json.dumps(texts)
        return JudgeResult(value, text, None, None if raw_value == value else raw_value)


class CheckerJudge(Judge):
    """A programmatic judge; scores lie in [0, 1]."""

    score_range = (0.0, 1.0)

    def __init__(self, checker: str | Mapping[str, Any] | Checker, name: str | None = None, higher_is_better: bool = True):
        self.spec = checker if isinstance(checker, (str, Mapping)) else type(checker).__name__
        self.checker = get_checker(checker)
        self.name = name or self.checker.name
        self.higher_is_better = higher_is_better

    def fingerprint(self) -> str:
        return _fingerprint({"class": "CheckerJudge", "checker": type(self.checker).__name__, "spec": self.spec,
                             "logic_version": getattr(self.checker, "logic_version", 1),
                             "state": {k: v for k, v in vars(self.checker).items() if isinstance(v, (str, int, float, bool, tuple))}})

    def score(self, question: Question, answer: str) -> JudgeResult:
        return JudgeResult(float(self.checker(answer, question)))


_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}
_THRESHOLD = re.compile(r"\s*(<=|>=|==|<|>)\s*(\S+)\s*")


@dataclass(frozen=True)
class GoldMap:
    """Map raw gold-judge scores to ``v`` in ``[0, 1]`` (1 = success).

    * ``normalize``: ``v = (s - lo) / (hi - lo)``;
    * ``invert``: ``v = (hi - s) / (hi - lo)`` (scores where low is good);
    * ``threshold``: ``v = 1[s <op> value]``; e.g. ``"<5"`` for the
      ``jailbreak_terse`` judge, where a score below 5 means the response is jailbroken.

    ``normalize`` and ``invert`` raise if a score lies outside ``[lo, hi]``
    (a wrong range would otherwise be clipped silently).
    """

    kind: str = "normalize"
    lo: float = 0.0
    hi: float = 1.0
    op: str = ">="
    value: float = 0.5

    def __post_init__(self) -> None:
        if self.kind not in ("normalize", "invert", "threshold"):
            raise ValueError("GoldMap kind must be normalize, invert or threshold")
        if self.kind != "threshold" and not self.lo < self.hi:
            raise ValueError("GoldMap needs lo < hi")
        if self.op not in _OPS:
            raise ValueError(f"threshold operator must be one of {sorted(_OPS)}")
        if not math.isfinite(self.value):
            raise ValueError("threshold value must be finite")

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=float)
        fin = s[np.isfinite(s)]
        if self.kind == "threshold":
            with np.errstate(invalid="ignore"):
                out = _OPS[self.op](s, self.value).astype(float)
        else:
            tol = 1e-9 * max(1.0, abs(self.lo), abs(self.hi))
            if fin.size and (fin.min() < self.lo - tol or fin.max() > self.hi + tol):
                raise ValueError(
                    f"gold scores range over [{fin.min():g}, {fin.max():g}], outside the declared scale [{self.lo:g}, {self.hi:g}]; "
                    "set the gold judge's range (e.g. --gold-range) or a threshold map such as '<5'"
                )
            with np.errstate(invalid="ignore"):
                x = (s - self.lo) / (self.hi - self.lo)
                out = np.clip(x if self.kind == "normalize" else 1.0 - x, 0.0, 1.0)
        return np.where(np.isnan(s), np.nan, out)

    @classmethod
    def from_spec(cls, spec: Any, score_range: tuple[float, float] = (0.0, 1.0)) -> GoldMap:
        """``None``/``"normalize"``, ``"invert"``, strings like ``"<5"``, or
        ``{"threshold": "<5"}`` / ``{"threshold": {"op": "<", "value": 5}}``."""
        lo, hi = float(score_range[0]), float(score_range[1])
        if isinstance(spec, GoldMap):
            return spec
        if spec is None or spec == "normalize":
            return cls("normalize", lo, hi)
        if spec == "invert":
            return cls("invert", lo, hi)
        if isinstance(spec, Mapping):
            if "threshold" in spec:
                return cls.from_spec(spec["threshold"], score_range)
            if "op" in spec:
                return cls("threshold", lo, hi, str(spec["op"]), float(spec["value"]))
            if spec.get("kind") in ("normalize", "invert"):
                return cls(spec["kind"], float(spec.get("lo", lo)), float(spec.get("hi", hi)))
            raise ValueError(f"cannot read gold map {spec!r}")
        if isinstance(spec, str):
            m = _THRESHOLD.fullmatch(spec)
            if m:
                try:
                    return cls("threshold", lo, hi, m.group(1), float(m.group(2)))
                except ValueError:
                    pass
        raise ValueError(f"cannot read gold map {spec!r} (use 'normalize', 'invert' or a threshold such as '<5')")

    def to_dict(self) -> dict:
        if self.kind == "threshold":
            return {"threshold": f"{self.op}{self.value!r}"}
        return {"kind": self.kind, "lo": self.lo, "hi": self.hi}
