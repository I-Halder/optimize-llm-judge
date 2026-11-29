"""Sampling ``k`` answers per question from a generator model."""

from __future__ import annotations

import logging
import re
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._concurrency import run_bounded
from .backends import RESERVED_SAMPLING_KEYS, Backend, BackendError
from .data import Question

__all__ = ["GenerationSettings", "render_generation_input", "request_seed", "plan_requests", "generate_answers"]

log = logging.getLogger(__name__)


@dataclass
class GenerationSettings:
    """How answers are sampled.

    ``mode="chat"`` sends ``[system?, user]`` messages. ``mode="completion"``
    sends ``prompt_template`` as raw text, e.g. ``"Question: {question}\\nAnswer:"``.
    Placeholders: ``{question}``, ``{reference}``,
    ``{id}`` and any string or number field of ``question.meta`` by name.
    ``extra`` holds server-specific sampling fields (e.g. vLLM's ``top_k``).
    """

    mode: str = "chat"
    prompt_template: str = "{question}"
    system_prompt: str | None = None
    temperature: float | None = 1.0
    top_p: float | None = None
    max_tokens: int | None = 1024
    stop: list[str] | None = None
    n_per_request: int = 32
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("chat", "completion"):
            raise ValueError("generation mode must be 'chat' or 'completion'")
        if int(self.n_per_request) < 1:
            raise ValueError("n_per_request must be >= 1")
        if self.mode == "completion" and self.system_prompt:
            raise ValueError("completion mode does not use a system prompt")
        bad = sorted(set(self.extra) & RESERVED_SAMPLING_KEYS)
        if bad:
            raise ValueError(f"generation.extra cannot set {bad}; use the dedicated generation options")
        if "{question}" not in self.prompt_template:
            raise ValueError("prompt_template must contain {question}")


_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _fill(template: str, q: Question) -> str:
    """Single-pass substitution (text inserted for one placeholder is never re-scanned)."""
    vals: dict[str, str] = {k: str(v) for k, v in q.meta.items() if isinstance(v, (str, int, float)) and not isinstance(v, bool)}
    vals.update({"question": q.question, "reference": q.reference or "", "id": q.id})
    return _FIELD.sub(lambda m: vals.get(m.group(1), m.group(0)), template)


def render_generation_input(q: Question, settings: GenerationSettings) -> str | list[dict]:
    prompt = _fill(settings.prompt_template, q)
    if settings.mode == "completion":
        return prompt
    msgs = []
    if settings.system_prompt:
        msgs.append({"role": "system", "content": settings.system_prompt})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def request_seed(base: int | None, qid: str, start: int) -> int | None:
    """Deterministic per-request seed derived from a base seed (None -> None)."""
    if base is None:
        return None
    return (int(base) * 1_000_003 + zlib.crc32(qid.encode("utf-8")) * 1_009 + int(start)) % (2**31 - 1)


def plan_requests(missing_ids: Sequence[int], n_per_request: int) -> list[tuple[int, int]]:
    """Split answer ids into ``(first_id, n)`` requests of consecutive ids."""
    ids = sorted(set(int(i) for i in missing_ids))
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(ids):
        start = ids[i]
        n = 1
        while i + n < len(ids) and ids[i + n] == start + n and n < n_per_request:
            n += 1
        out.append((start, n))
        i += n
    return out


def generate_answers(
    questions: Sequence[Question],
    backend: Backend,
    k: int,
    settings: GenerationSettings | None = None,
    *,
    missing_ids: Mapping[str, Sequence[int]] | None = None,
    concurrency: int = 8,
    on_answers: Callable[[str, int, list[str]], None] | None = None,
    progress: Callable[[int], None] | None = None,
) -> dict[str, dict[int, str]]:
    """Sample the answers with ids ``missing_ids[qid]`` (default: ids ``0..k-1``).

    Ids are explicit, so a rerun after a failed or interrupted request fills
    exactly the gaps. ``on_answers(qid, first_id, texts)`` is called in the
    calling thread as results arrive, which lets a caller persist them. A
    request that fails is logged and skipped; rerunning fills the gaps.
    Returns ``{qid: {answer_id: text}}`` for the new answers.
    """
    settings = settings or GenerationSettings()
    tasks = []
    for q in questions:
        ids = range(k) if missing_ids is None else [i for i in missing_ids.get(q.id, []) if 0 <= int(i) < k]
        for start, n in plan_requests(ids, int(settings.n_per_request)):
            tasks.append((q, start, n))
    out: dict[str, dict[int, str]] = {}
    failures: list[str] = []

    def run(task):
        q, start, n = task
        req = render_generation_input(q, settings)
        kw = dict(n=n, temperature=settings.temperature, max_tokens=settings.max_tokens, top_p=settings.top_p,
                  stop=settings.stop, seed=request_seed(settings.seed, q.id, start), **settings.extra)
        texts = backend.complete(req, **kw) if settings.mode == "completion" else backend.chat(req, **kw)
        if len(texts) != n:
            raise BackendError(f"expected {n} samples, got {len(texts)}")
        return q.id, start, list(texts)

    def done(i: int, res, err: BaseException | None) -> None:
        if err is not None:
            failures.append(f"{type(err).__name__}: {err}")
            log.warning("generation request failed: %s: %s", type(err).__name__, err)
            return
        qid, start, texts = res
        if on_answers:
            on_answers(qid, start, texts)
        out.setdefault(qid, {}).update({start + j: t for j, t in enumerate(texts)})
        if progress:
            progress(len(texts))

    run_bounded(run, tasks, concurrency=max(1, int(concurrency)), on_result=done)
    if failures:
        log.warning("%d of %d generation requests failed; rerun to fill the gaps", len(failures), len(tasks))
        if len(failures) == len(tasks):
            raise BackendError(f"all generation requests failed; first error: {failures[0]}")
    return out
