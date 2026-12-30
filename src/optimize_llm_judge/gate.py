"""Quality gates: accept an attempt the judge passes, retry, or fall back.

A deployed agent often works one attempt at a time. A judge scores each
attempt. The first attempt whose score reaches a threshold ``tau`` is
accepted. After ``k`` attempts without a pass, the task is either escalated
to a person (``fallback="escalate"``) or answered with the best-scored of the
failed attempts (``fallback="best"``, which is what ``dspy.BestOfN`` does).

From one logged pool of ``n`` independent attempts per task, every quantity
is computed exactly for every budget ``k <= n``, as an average over all
orders of the pool. With ``p`` attempts in the pool that pass:

    P(no pass)        = C(n - p, k) / C(n, k)
    P(shipped, wrong) = (1 - P(no pass)) * mean of (1 - v) over the passing attempts
    E[attempts]       = sum_{j=0}^{k-1} C(n - p, j) / C(n, j)

With ``fallback="best"`` the error also contains
``P(no pass) * (1 - U_k)``, where ``U_k`` is the best-of-k estimate over the
failing attempts. Each per-task value is an unbiased estimate of the value for
``k`` fresh attempts (see ``docs/theory.md``, section 7). As for the error
curves, results are averaged over tasks and come with standard errors across
tasks.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .analysis import _pool_id, _stats, prepare
from .data import ScoreTable
from .estimators import subset_expectation

__all__ = ["FALLBACKS", "GateCurve", "GateTuneResult", "gate_curve", "tune_gate"]

FALLBACKS = ("escalate", "best")
INF = float("inf")
_METRICS = ("error", "no_pass", "attempts", "accepted_wrong")
log = logging.getLogger(__name__)


def _fmt(t: float) -> str:
    return ("inf" if t > 0 else "-inf") if math.isinf(t) else f"{t:g}"


@dataclass
class GateCurve:
    """A gate with a fixed judge, threshold and fallback, as a function of the budget ``k``.

    ``per_question[m]`` has shape ``(Q, len(k))`` for each metric ``m``:

    * ``error``: probability that the returned answer is wrong (expected gold
      error). With ``fallback="escalate"`` escalated tasks return nothing and
      count as not wrong, so this is the rate of wrong answers shipped.
    * ``no_pass``: probability that none of the ``k`` attempts passes (the
      task is escalated, or answered by the best failed attempt).
    * ``attempts``: expected number of attempts used.
    * ``accepted_wrong``: probability that an attempt passes and is wrong.
    """

    name: str
    k: np.ndarray
    per_question: dict[str, np.ndarray]
    config: dict[str, Any] = field(default_factory=dict)
    question_ids: tuple[str, ...] = ()
    pool: str = ""

    def _mean(self, m: str) -> np.ndarray:
        return _stats(self.per_question[m])[0]

    def _se(self, m: str) -> np.ndarray:
        return _stats(self.per_question[m])[1]

    @property
    def error(self) -> np.ndarray:
        return self._mean("error")

    @property
    def error_se(self) -> np.ndarray:
        return self._se("error")

    @property
    def no_pass(self) -> np.ndarray:
        return self._mean("no_pass")

    @property
    def no_pass_se(self) -> np.ndarray:
        return self._se("no_pass")

    @property
    def attempts(self) -> np.ndarray:
        return self._mean("attempts")

    @property
    def attempts_se(self) -> np.ndarray:
        return self._se("attempts")

    @property
    def accepted_error(self) -> np.ndarray:
        """Share of wrong answers among accepted (passing) attempts: a ratio of means over tasks."""
        acc = 1.0 - self.no_pass
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(acc > 0, self._mean("accepted_wrong") / acc, np.nan)

    @property
    def n(self) -> np.ndarray:
        return _stats(self.per_question["error"])[3]

    def _index(self, k: int) -> int:
        hit = np.flatnonzero(self.k == k)
        if hit.size == 0:
            raise KeyError(f"k={k} is not on this curve (k = {self.k.min()}..{self.k.max()})")
        return int(hit[0])

    def at(self, k: int) -> dict[str, Any]:
        return self.to_records()[self._index(k)]

    def to_records(self) -> list[dict[str, Any]]:
        cols = {m: (self._mean(m), self._se(m)) for m in ("error", "no_pass", "attempts")}
        acc, n = self.accepted_error, self.n
        out = []
        for i, kk in enumerate(self.k):
            rec: dict[str, Any] = {"judge": self.config.get("judge"), "threshold": self.config.get("threshold"),
                                   "fallback": self.config.get("fallback"), "k": int(kk)}
            for m, (mean, se) in cols.items():
                rec[m], rec[f"{m}_se"] = float(mean[i]), float(se[i])
            rec["accepted_error"] = float(acc[i])
            rec["n_questions"] = int(n[i])
            out.append(rec)
        return out


def _check(fallback: str) -> None:
    if fallback not in FALLBACKS:
        raise ValueError(f"fallback must be one of {FALLBACKS}")


def _oriented(table: ScoreTable, judge: str, missing: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gold, selection-oriented scores (higher = better, holes filled per ``missing``) and the scored mask."""
    if judge not in table.scores:
        raise KeyError(f"unknown judge {judge!r}; available: {table.judges}")
    gold, (s,) = table.arrays([judge], missing)
    scored = ~np.isnan(table.scores[judge]) & ~np.isnan(gold)
    return gold, s, scored


def _per_question(gold: np.ndarray, s: np.ndarray, scored: np.ndarray, tau: float, ks: np.ndarray,
                  fallback: str) -> dict[str, np.ndarray]:
    """Per-task gate metrics, shape ``(Q, len(ks))``; ``tau`` is on the oriented scale.

    An answer passes if it has a judge score ``>= tau``; an answer whose
    judgement failed never passes (it can still be the fallback answer).
    """
    present = ~np.isnan(gold)
    with np.errstate(invalid="ignore"):
        passed = scored & (s >= tau)
    n = present.sum(axis=1).astype(float)
    p = passed.sum(axis=1).astype(float)
    a = n - p  # failing answers per task
    kmax = int(ks.max())
    if (n < kmax).any():
        raise ValueError("k exceeds a task's pool; call prepare() first")
    i = np.arange(kmax, dtype=float)
    # r[:, j] = C(a, j) / C(n, j): the probability that the first j attempts all fail
    fac = np.clip((a[:, None] - i[None, :]) / (n[:, None] - i[None, :]), 0.0, 1.0)
    r = np.concatenate([np.ones((n.size, 1)), np.cumprod(fac, axis=1)], axis=1)
    no_pass = r[:, ks]
    attempts = np.cumsum(r, axis=1)[:, ks - 1]
    wrong = np.where(passed, 1.0 - np.nan_to_num(gold), 0.0).sum(axis=1)
    wrong_rate = np.divide(wrong, p, out=np.zeros_like(p), where=p > 0)
    accepted_wrong = (1.0 - no_pass) * wrong_rate[:, None]
    error = accepted_wrong.copy()
    if fallback == "best":
        fail_gold = np.where(passed, np.nan, gold)
        fail_s = np.where(passed | np.isnan(gold), np.nan, s)
        u = subset_expectation(fail_gold, fail_s, 0.0, ks)  # NaN where k exceeds the failing pool; then no_pass = 0
        error += np.where(no_pass > 0, no_pass * (1.0 - np.nan_to_num(u, nan=1.0)), 0.0)
    return {"error": error, "no_pass": no_pass, "attempts": attempts, "accepted_wrong": accepted_wrong}


def gate_curve(
    table: ScoreTable,
    judge: str,
    threshold: float,
    k: int | Iterable[int] | None = None,
    *,
    fallback: str = "escalate",
    missing: str = "min",
    pool_policy: str = "strict",
    name: str | None = None,
) -> GateCurve:
    """Error, escalation rate and expected attempts of a first-pass gate, for each budget ``k``.

    An attempt passes if the judge's score is ``>= threshold`` (``<=`` for a
    judge in ``table.lower_is_better``). For higher-is-better scores, ``-inf``
    accepts the first scored attempt and ``inf`` rejects all attempts. Reverse
    these signs for lower-is-better scores. Rejecting every attempt with
    ``fallback="best"`` gives plain best-of-k at ``T = 0``. ``k``, ``missing`` and ``pool_policy``
    are as in :func:`optimize_llm_judge.error_curve`.

    The pool must hold independent attempts that were all scored, including
    attempts after the first pass. Logs of a live gate, which stop at the
    first pass, do not qualify.
    """
    _check(fallback)
    threshold = float(threshold)
    if math.isnan(threshold):
        raise ValueError("threshold must be a number (inf and -inf are allowed)")
    table, ks, missing = prepare(table, [judge], k, missing=missing, pool_policy=pool_policy)
    gold, s, scored = _oriented(table, judge, missing)
    tau = -threshold if judge in table.lower_is_better else threshold
    per_q = _per_question(gold, s, scored, tau, ks, fallback)
    cfg = {"judge": judge, "threshold": threshold, "fallback": fallback}
    nm = name or f"{judge} >= {_fmt(threshold)} ({fallback})"
    return GateCurve(nm, ks, per_q, cfg, tuple(table.question_ids), _pool_id(table))


def _threshold_grid(table: ScoreTable, judge: str, max_thresholds: int) -> tuple[list[float], int, bool]:
    raw = table.scores[judge][~np.isnan(table.gold)]
    vals = np.unique(raw[np.isfinite(raw)])
    n_distinct = int(vals.size)
    thinned = n_distinct > max_thresholds
    if thinned:
        vals = vals[np.unique(np.round(np.linspace(0, n_distinct - 1, max_thresholds)).astype(int))]
    return [-INF, *(float(v) for v in vals), INF], n_distinct, thinned


@dataclass
class GateTuneResult:
    """Outcome of :func:`tune_gate`. ``table`` lists every evaluated (threshold, k)."""

    best: dict[str, Any]
    one_se: dict[str, Any]
    holdout: dict[str, Any] | None
    table: list[dict[str, Any]]
    settings: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"best": self.best, "one_se": self.one_se, "holdout": self.holdout, "settings": self.settings}

    def frontier(self) -> list[dict[str, Any]]:
        """Settings not beaten on both error and cost: escalation rate (``fallback="escalate"``) or attempts."""
        x = "no_pass" if self.settings["fallback"] == "escalate" else "attempts"
        full = max(r["n_questions"] for r in self.table)
        rows = sorted((r for r in self.table if r["n_questions"] == full and np.isfinite(r["error"])),
                      key=lambda r: (r[x], r["error"]))
        out, low = [], INF
        for r in rows:
            if r["error"] < low - 1e-12:
                out.append(r)
                low = r["error"]
        return out


def tune_gate(
    table: ScoreTable,
    judge: str,
    *,
    fallback: str = "escalate",
    k: int | Iterable[int] | None = None,
    thresholds: Sequence[float] | None = None,
    max_escalation: float | None = None,
    max_attempts: float | None = None,
    cost_per_attempt: float = 0.0,
    cost_per_escalation: float = 0.0,
    holdout: float = 0.0,
    seed: int = 0,
    missing: str = "min",
    pool_policy: str = "strict",
    max_thresholds: int = 50,
) -> GateTuneResult:
    """Choose the threshold and the attempt budget ``k`` of a first-pass gate.

    The objective is ``error + cost_per_attempt * attempts + cost_per_escalation * no_pass``,
    minimised over the settings that meet the constraints:

    * ``max_escalation``: the largest acceptable share of tasks where no
      attempt passes (with ``fallback="escalate"``, the share sent to a person);
    * ``max_attempts``: the largest acceptable expected number of attempts.

    With ``fallback="escalate"`` an escalation limit or cost is required:
    otherwise escalating every task would be optimal. Constraints are applied
    to estimates on the tuning questions.

    ``thresholds`` defaults to the observed judge scores (at most
    ``max_thresholds`` of them) plus ``-inf`` and ``inf``. ``one_se`` is the
    cheapest setting (fewest expected attempts, then smallest ``k``) whose
    error is within one standard error of the best. ``holdout`` sets a share
    of the questions aside; the chosen settings are re-evaluated on it,
    together with two baselines: one attempt without a gate, and best-of-k
    without a threshold at the chosen ``k``.
    """
    _check(fallback)
    if fallback == "escalate" and max_escalation is None and cost_per_escalation <= 0:
        raise ValueError("with fallback='escalate', set max_escalation or cost_per_escalation; "
                         "otherwise escalating every task is optimal")
    if max_escalation is not None and not 0 <= max_escalation <= 1:
        raise ValueError("max_escalation must be in [0, 1]")
    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if min(cost_per_attempt, cost_per_escalation) < 0:
        raise ValueError("costs must be >= 0")
    if not 0 <= holdout < 1:
        raise ValueError("holdout must be in [0, 1)")
    if max_thresholds < 1:
        raise ValueError("max_thresholds must be >= 1")
    table, ks, missing = prepare(table, [judge], k, missing=missing, pool_policy=pool_policy)
    if judge not in table.scores:
        raise KeyError(f"unknown judge {judge!r}; available: {table.judges}")
    tune_tbl, test_tbl = (table.split(holdout, seed) if holdout > 0 else (table, None))
    grid_info = {}
    if thresholds is not None:
        grid = sorted({float(t) for t in thresholds})
    else:
        grid, n_distinct, thinned = _threshold_grid(tune_tbl, judge, max_thresholds)
        grid_info = {"n_distinct_scores": n_distinct, "grid_thinned": thinned}
        if thinned:
            log.info("Thinned the threshold grid for %r from %d distinct scores to %d scores", judge, n_distinct, max_thresholds)
    if not grid or any(math.isnan(t) for t in grid):
        raise ValueError("thresholds must be numbers (inf and -inf are allowed)")
    gold, s, scored = _oriented(tune_tbl, judge, missing)
    flip = judge in tune_tbl.lower_is_better
    rows: list[dict[str, Any]] = []
    for t in grid:
        per_q = _per_question(gold, s, scored, -t if flip else t, ks, fallback)
        curve = GateCurve("", ks, per_q, {"judge": judge, "threshold": t, "fallback": fallback})
        rows.extend(curve.to_records())
    full = max(r["n_questions"] for r in rows)
    ok = [r for r in rows if r["n_questions"] == full and np.isfinite(r["error"])]
    feasible = [r for r in ok
                if (max_escalation is None or r["no_pass"] <= max_escalation + 1e-12)
                and (max_attempts is None or r["attempts"] <= max_attempts + 1e-12)]
    if not feasible:
        least = min(ok, key=lambda r: (r["no_pass"], r["attempts"]))
        raise ValueError(
            f"no setting meets the constraints (max_escalation={max_escalation}, max_attempts={max_attempts}); "
            f"the lowest no-pass rate on the grid is {least['no_pass']:.4f} (threshold={_fmt(least['threshold'])}, "
            f"k={least['k']}, attempts={least['attempts']:.2f}). Loosen a constraint or allow larger k.")

    def objective(r: dict[str, Any]) -> float:
        return r["error"] + cost_per_attempt * r["attempts"] + cost_per_escalation * r["no_pass"]

    best = min(feasible, key=lambda r: (objective(r), r["attempts"], r["k"]))
    thr = best["error"] + (best["error_se"] if np.isfinite(best["error_se"]) else 0.0)
    one = min((r for r in feasible if r["error"] <= thr + 1e-12), key=lambda r: (r["attempts"], r["k"], r["error"]))
    hold = None
    if test_tbl is not None:
        hold = {}
        for tag, cfg in (("best", best), ("one_se", one)):
            g = gate_curve(test_tbl, judge, cfg["threshold"], [cfg["k"]], fallback=fallback, missing=missing)
            hold[tag] = g.to_records()[0]
        accept_all = INF if judge in table.lower_is_better else -INF
        one_attempt = gate_curve(test_tbl, judge, accept_all, [1], fallback=fallback, missing=missing)
        hold["one_attempt"] = one_attempt.to_records()[0]
        bok = gate_curve(test_tbl, judge, -accept_all, [best["k"]], fallback="best", missing=missing)
        hold["best_of_k"] = bok.to_records()[0]
    settings = {"judge": judge, "fallback": fallback, "k": [int(x) for x in ks], "thresholds": grid,
                **grid_info,
                "max_escalation": max_escalation, "max_attempts": max_attempts, "cost_per_attempt": cost_per_attempt,
                "cost_per_escalation": cost_per_escalation, "holdout": holdout, "seed": seed, "missing": missing,
                "pool_policy": pool_policy, "n_tune_questions": tune_tbl.Q,
                "n_holdout_questions": 0 if test_tbl is None else test_tbl.Q}
    return GateTuneResult(best, one, hold, rows, settings)
