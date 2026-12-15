"""Choose ``N`` and ``threshold`` for ``dspy.BestOfN`` from a development set (experimental).

``dspy.BestOfN(module, N, reward_fn, threshold)`` runs ``module`` up to ``N``
times. It returns the first prediction whose reward is at least
``threshold``, or else the prediction with the highest reward. That is a
first-pass gate with ``fallback="best"`` (see :mod:`optimize_llm_judge.gate`).

* :func:`collect_attempts` runs the module ``n`` times on each development
  example, the way ``BestOfN`` does: a deep copy of the module per attempt,
  with the LM copied as ``lm.copy(rollout_id=start + i, temperature=1.0)``.
  It records the reward (the proxy judge, named ``"reward"``) and your
  metric (the gold judge) of every attempt.
* :func:`recommend_best_of_n` then chooses ``N`` and ``threshold``.

An attempt that raises (in the module or in ``reward_fn``) uses up one of the
``N`` attempts and is never returned, as in ``BestOfN``. It is recorded with
gold 0 and no reward.

This needs dspy >= 3.0.3; earlier versions gave each attempt a different
temperature. It does not apply to ``dspy.Refine``. Refine feeds advice from
one attempt into the next, so its attempts are not independent draws.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Any

import numpy as np

from ..data import ScoreTable
from ..gate import GateTuneResult, tune_gate

__all__ = ["collect_attempts", "recommend_best_of_n", "BestOfNRecommendation"]

log = logging.getLogger(__name__)


def _gold(value: Any) -> float:
    if hasattr(value, "score"):  # metrics that return dspy.Prediction(score=..., feedback=...)
        value = value.score
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"metric returned {value!r}; it must return a bool or a number in [0, 1]")
    return v


def _version(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def collect_attempts(
    module: Any,
    devset: Iterable[Any],
    reward_fn: Callable[[dict, Any], float],
    metric: Callable[..., Any],
    n: int = 8,
    *,
    start: int = 0,
    num_threads: int = 1,
    judge: str = "reward",
) -> ScoreTable:
    """Run ``module`` ``n`` times per example and score every attempt.

    ``reward_fn(inputs, prediction)`` is the reward you would pass to
    ``dspy.BestOfN``. ``metric(example, prediction)`` is the gold standard
    (a bool or a number in ``[0, 1]``, for example the metric you evaluate
    the program with). Returns a :class:`ScoreTable` with one row per example
    and one column per attempt; ``answer_ids`` are the rollout ids.
    """
    import dspy

    if _version(getattr(dspy, "__version__", "0")) < (3, 0, 3):
        raise RuntimeError(f"dspy {dspy.__version__} is too old: before 3.0.3, dspy.BestOfN gave each attempt a different "
                           "temperature, so its attempts are not identically distributed. Upgrade with pip install -U dspy")
    if n < 1:
        raise ValueError("n must be >= 1")
    examples = list(devset)
    if not examples:
        raise ValueError("devset is empty")
    lm = module.get_lm() or dspy.settings.lm
    if lm is None:
        raise ValueError("no language model configured; call dspy.configure(lm=...) or module.set_lm(...)")

    def run(job: tuple[int, int]) -> tuple[float, float, bool]:
        i, rid = job
        ex = examples[i]
        kwargs = ex.inputs().toDict() if hasattr(ex, "inputs") else dict(ex)
        mod = module.deepcopy()
        mod.set_lm(lm.copy(rollout_id=rid, temperature=1.0))
        try:
            with dspy.context(trace=[]):
                pred = mod(**kwargs)
                reward = float(reward_fn(kwargs, pred))
        except Exception as exc:  # BestOfN treats any failure as a failed attempt
            log.warning("example %d, rollout %d failed: %s", i, rid, exc)
            return 0.0, math.nan, True
        if not math.isfinite(reward):
            log.warning("example %d, rollout %d: reward %r is not finite; recorded as missing", i, rid, reward)
            reward = math.nan
        return _gold(metric(ex, pred)), reward, False

    jobs = [(i, start + a) for i in range(len(examples)) for a in range(n)]
    if num_threads > 1:
        from dspy.utils.parallelizer import ParallelExecutor

        results = ParallelExecutor(num_threads=num_threads, disable_progress_bar=True).execute(run, jobs)
        if any(r is None for r in results):
            raise RuntimeError("some attempts did not finish; rerun with num_threads=1 to see the error")
    else:
        results = [run(j) for j in jobs]
    out = np.array(results, dtype=float).reshape(len(examples), n, 3)
    failed = int(out[:, :, 2].sum())
    if failed:
        log.warning("%d of %d attempts failed; they count as wrong attempts that never pass", failed, out.shape[0] * n)
    aid = np.broadcast_to(start + np.arange(n), (len(examples), n)).copy()
    meta = {"source": "dspy", "n": n, "start": start, "failed_attempts": failed}
    return ScoreTable(out[:, :, 0], {judge: out[:, :, 1]}, question_ids=[f"example-{i}" for i in range(len(examples))],
                      answer_ids=aid, meta=meta)


def _short_threshold(threshold: float, rewards: np.ndarray) -> float:
    """Round down without admitting a previously rejected reward."""
    if not math.isfinite(threshold) or threshold.is_integer():
        return threshold
    lower = np.max(rewards[rewards < threshold], initial=-math.inf)
    if not math.isfinite(lower):
        return threshold
    value = Decimal(str(threshold))
    for places in range(-value.as_tuple().exponent):
        candidate = float(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_FLOOR))
        if lower < candidate <= threshold and len(repr(candidate)) < len(repr(threshold)):
            return candidate
    return threshold


def _literal(t: float) -> str:
    if math.isinf(t):
        return 'float("inf")' if t > 0 else 'float("-inf")'
    return repr(float(t))


@dataclass
class BestOfNRecommendation:
    """The chosen ``N`` and ``threshold``, with estimates on the tuning and held-out examples."""

    N: int
    threshold: float
    estimate: dict[str, Any]
    holdout: dict[str, Any] | None
    tune: GateTuneResult

    def code(self, module: str = "module", reward_fn: str = "reward_fn") -> str:
        """The ``dspy.BestOfN`` call to paste into your program."""
        return f"dspy.BestOfN({module}, N={self.N}, reward_fn={reward_fn}, threshold={_literal(self.threshold)})"

    def __str__(self) -> str:
        e = self.estimate
        lines = [self.code(),
                 f"  error {e['error']:.3f} +- {e['error_se']:.3f}, mean attempts {e['attempts']:.2f}, "
                 f"no attempt passes in {e['no_pass']:.1%} of tasks (tuning examples)"]
        if self.holdout:
            h, one = self.holdout["best"], self.holdout["one_attempt"]
            lines.append(f"  held out: error {h['error']:.3f} +- {h['error_se']:.3f}, mean attempts {h['attempts']:.2f}; "
                         f"one attempt without BestOfN: error {one['error']:.3f}")
        if self.N == 1:
            lines.append("  BestOfN does not help here; use the module alone")
        return "\n".join(lines)


def recommend_best_of_n(
    table: ScoreTable,
    *,
    judge: str = "reward",
    max_n: int | None = None,
    max_attempts: float | None = None,
    cost_per_attempt: float = 0.0,
    holdout: float = 0.0,
    seed: int = 0,
    rule: str = "best",
) -> BestOfNRecommendation:
    """Choose ``N`` (at most ``max_n``) and ``threshold`` for ``dspy.BestOfN``.

    Minimises the error of the returned prediction, plus ``cost_per_attempt``
    times the expected number of attempts, subject to ``max_attempts``.
    ``rule="one_se"`` takes the cheapest setting within one standard error of
    the best instead. ``holdout`` re-evaluates the choice on a share of the
    examples that tuning did not see.
    """
    if rule not in ("best", "one_se"):
        raise ValueError("rule must be 'best' or 'one_se'")
    kmax = int(table.pool_sizes.min()) if max_n is None else int(max_n)
    res = tune_gate(table, judge, fallback="best", k=range(1, kmax + 1), max_attempts=max_attempts,
                    cost_per_attempt=cost_per_attempt, holdout=holdout, seed=seed)
    pick = res.best if rule == "best" else res.one_se
    hold = None
    if res.holdout is not None:
        hold = dict(res.holdout)
        hold["best"] = res.holdout[rule]
    threshold = float(pick["threshold"])
    if judge not in table.lower_is_better:
        threshold = _short_threshold(threshold, table.scores[judge])
    return BestOfNRecommendation(int(pick["k"]), threshold, pick, hold, res)
