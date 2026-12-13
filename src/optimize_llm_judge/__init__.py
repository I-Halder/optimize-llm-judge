"""optimize-llm-judge: measure and tune inference-time scaling with LLM judges.

Generate ``K`` answers per question once, score them with a gold judge
(judge 0) and up to several proxy judges, and compute -- exactly, for every
``k <= K`` -- the expected gold error of the answer a judge-based selection
rule would pick from ``k`` fresh answers. See ``docs/theory.md``.
"""

from ._version import __version__
from .analysis import (
    DEFAULT_T_GRID,
    Curve,
    Sweep,
    TuneResult,
    error_curve,
    oracle_curve,
    paired_difference,
    prepare,
    random_curve,
    temperature_sweep,
    tune,
)
from .backends import BackendError, CallableBackend, OpenAICompatible, make_backend
from .checkers import get_checker
from .data import Question, ScoreTable, load_answers, load_questions, read_jsonl, text_sha, write_jsonl
from .estimators import pass_at_k, subset_expectation
from .gate import GateCurve, GateTuneResult, gate_curve, tune_gate
from .generate import GenerationSettings, generate_answers
from .judges import CheckerJudge, GoldMap, JudgeResult, LLMJudge
from .logs import read_logs
from .pipeline import Run, analyze_table
from .selection import expected_gold
from .templates import BUILTIN_TEMPLATES, Template, get_template, parse_score

__all__ = [
    "__version__",
    "DEFAULT_T_GRID",
    "Curve",
    "Sweep",
    "TuneResult",
    "error_curve",
    "oracle_curve",
    "random_curve",
    "temperature_sweep",
    "tune",
    "paired_difference",
    "prepare",
    "GateCurve",
    "GateTuneResult",
    "gate_curve",
    "tune_gate",
    "read_logs",
    "BackendError",
    "CallableBackend",
    "OpenAICompatible",
    "make_backend",
    "get_checker",
    "Question",
    "ScoreTable",
    "load_answers",
    "load_questions",
    "read_jsonl",
    "write_jsonl",
    "text_sha",
    "pass_at_k",
    "subset_expectation",
    "GenerationSettings",
    "generate_answers",
    "CheckerJudge",
    "GoldMap",
    "JudgeResult",
    "LLMJudge",
    "Run",
    "analyze_table",
    "expected_gold",
    "BUILTIN_TEMPLATES",
    "Template",
    "get_template",
    "parse_score",
]
