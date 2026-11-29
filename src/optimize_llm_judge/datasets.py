"""Built-in question sets."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

from .data import Question, read_jsonl
from .simulate import arithmetic_questions

__all__ = ["load_builtin", "gsm8k"]

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"


def _cache_dir(cache_dir: str | os.PathLike | None) -> Path:
    base = Path(cache_dir) if cache_dir else Path(os.environ.get("OPTIMIZE_LLM_JUDGE_CACHE", Path.home() / ".cache" / "optimize_llm_judge"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def gsm8k(split: str = "test", *, limit: int | None = None, cache_dir: str | None = None) -> list[Question]:
    """GSM8K (Cobbe et al., 2021) from the official repository; cached locally.

    The reference keeps the full solution, which ends with ``#### <answer>``.
    """
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    path = _cache_dir(cache_dir) / f"gsm8k_{split}.jsonl"
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(GSM8K_URL.format(split=split), timeout=120) as resp:
            tmp.write_bytes(resp.read())
        tmp.replace(path)
    qs = [Question(id=f"gsm8k-{split}-{i}", question=r["question"], reference=r["answer"]) for i, r in enumerate(read_jsonl(path))]
    return qs[:limit] if limit else qs


def load_builtin(name: str, *, split: str = "test", limit: int | None = None, cache_dir: str | None = None, seed: int = 0) -> list[Question]:
    if name == "gsm8k":
        return gsm8k(split, limit=limit, cache_dir=cache_dir)
    if name == "arithmetic":
        return arithmetic_questions(limit or 40, seed=seed)
    raise KeyError(f"unknown built-in dataset {name!r} (available: gsm8k, arithmetic)")
