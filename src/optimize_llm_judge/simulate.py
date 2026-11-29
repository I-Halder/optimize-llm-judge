"""Synthetic data and an offline simulated backend, for demos and tests.

Nothing here calls a real model.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from .data import Question, ScoreTable

__all__ = ["synthetic_table", "arithmetic_questions", "SimulatedBackend"]


def synthetic_table(n_questions: int = 300, n_answers: int = 32, *, seed: int = 0) -> ScoreTable:
    """A toy table with two proxy judges.

    * ``aligned``: a noisy view of correctness; more samples keep helping.
    * ``hackable``: also rewards a surface feature that has a heavier tail on
      wrong answers. With many samples the selection drifts to extreme wrong
      answers, so the error has a finite optimal ``k``, as with a
      misspecified judge.
    """
    rng = np.random.default_rng(seed)
    p = rng.beta(1.3, 1.3, size=(n_questions, 1))
    v = (rng.random((n_questions, n_answers)) < p).astype(float)
    aligned = 5.0 + 2.0 * (2.0 * v - 1.0) + rng.normal(0.0, 2.0, v.shape)
    feature = np.where(v == 1.0, 0.35 * rng.exponential(1.0, v.shape), rng.exponential(1.0, v.shape))
    hackable = 4.0 + 1.5 * v + 1.6 * feature + rng.normal(0.0, 0.5, v.shape)
    return ScoreTable(
        v,
        {"aligned": aligned, "hackable": hackable},
        question_ids=[f"syn-{i}" for i in range(n_questions)],
        meta={"source": "synthetic_table", "seed": seed},
    )


def arithmetic_questions(n: int = 40, *, seed: int = 0) -> list[Question]:
    """Small addition problems with GSM8K-style references (``#### <answer>``)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        out.append(Question(id=f"add-{i}", question=f"What is {a} + {b}?", reference=f"{a} + {b} = {a + b}\n#### {a + b}"))
    return out


def _rng(*parts: Any) -> random.Random:
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


_ADD = re.compile(r"What is (\d+) \+ (\d+)\?")
_ANS = re.compile(r"The answer is (-?\d+)")


class SimulatedBackend:
    """A deterministic stand-in for an LLM server.

    * Asked an addition question, it answers correctly with a probability
      that depends on the question (``"... The answer is N."``).
    * Asked to grade (the prompt contains the word ``score``), it returns a
      noisy score: higher when the graded answer is right.

    Determinism: each output depends only on the prompt, the request seed and
    the sample index, so reruns reproduce the same data.
    """

    def __init__(self, name: str = "simulated", accuracy_range: Sequence[float] = (0.2, 0.9), judge_noise: float = 2.0, model: str | None = None, **_: Any):
        self.name = model or name
        self.accuracy_range = tuple(float(x) for x in accuracy_range)
        self.judge_noise = float(judge_noise)
        self.calls = 0

    def _text(self, prompt: str, seed: Any, i: int) -> str:
        if "score" in prompt.lower():
            m_q = _ADD.search(prompt)
            m_a = _ANS.findall(prompt)
            r = _rng("judge", prompt)
            if not m_q or not m_a:
                return "Score: 5"
            truth = int(m_q.group(1)) + int(m_q.group(2))
            good = int(m_a[-1]) == truth
            s = (7.5 if good else 3.5) + r.gauss(0.0, self.judge_noise)
            return f"Score: {min(max(round(s), 0), 10)}"
        m_q = _ADD.search(prompt)
        if not m_q:
            return "I am not sure."
        a, b = int(m_q.group(1)), int(m_q.group(2))
        lo, hi = self.accuracy_range
        p_correct = lo + (hi - lo) * _rng("difficulty", a, b).random()
        r = _rng("gen", prompt, seed, i)
        ans = a + b if r.random() < p_correct else a + b + r.choice([-10, -2, -1, 1, 2, 10])
        return f"Adding {a} and {b} step by step gives {ans}. The answer is {ans}."

    def chat(self, messages, *, n: int = 1, seed: int | None = None, **_: Any) -> list[str]:
        self.calls += 1
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        return [self._text(prompt, *self._seed(seed, i)) for i in range(n)]

    def complete(self, prompt: str, *, n: int = 1, seed: int | None = None, **_: Any) -> list[str]:
        self.calls += 1
        return [self._text(prompt, *self._seed(seed, i)) for i in range(n)]

    def _seed(self, seed: int | None, i: int) -> tuple[Any, int]:
        # sample i of a request with seed s behaves like a request with seed s + i,
        # as for OpenAICompatible; without a seed every call draws fresh samples
        return (int(seed) + i, 0) if seed is not None else (("call", self.calls), i)
