"""Error curves, temperature sweeps and tuning.

All results are per question first and aggregated second, so every number
comes with a standard error across questions (questions are independent):

    error(k)  = mean_x eps_x(k),   SE = sd_x(eps_x(k)) / sqrt(N),

where ``eps_x(k) = 1 - U_k(x)`` is the expected gold error of the selected
answer for question ``x`` (see :mod:`optimize_llm_judge.estimators`), and
``delta = error - 1``. ``Curve.sd`` is the spread of the per-question expected
errors; it is smaller than the spread of single-batch outcomes (see ``Curve.sd``).

Every curve at every ``k`` is computed on the same questions. If a requested
``k`` exceeds some question's pool, ``pool_policy="strict"`` (default)
raises; ``pool_policy="common"`` keeps only the questions with at least
``max(k)`` answers, for every ``k``, and warns.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .data import ScoreTable
from .estimators import subset_expectation
from .selection import COMBINE_MODES, expected_gold, normalize_weights

__all__ = [
    "DEFAULT_T_GRID",
    "Curve",
    "Sweep",
    "TuneResult",
    "prepare",
    "error_curve",
    "oracle_curve",
    "random_curve",
    "temperature_sweep",
    "tune",
    "paired_difference",
    "simplex_grid",
]

log = logging.getLogger(__name__)

INF = float("inf")
DEFAULT_T_GRID: tuple[float, ...] = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, INF)
POOL_POLICIES = ("strict", "common")


def _as_ks(k: int | Iterable[int]) -> np.ndarray:
    ks = np.unique(np.atleast_1d(np.asarray([k] if np.ndim(k) == 0 else list(k), dtype=int)))
    if ks.size == 0:
        raise ValueError("k must contain at least one value")
    if (ks < 1).any():
        raise ValueError("k values must be >= 1")
    return ks


def prepare(
    table: ScoreTable,
    judges: Sequence[str] = (),
    k: int | Iterable[int] | None = None,
    *,
    missing: str = "min",
    pool_policy: str = "strict",
) -> tuple[ScoreTable, np.ndarray, str]:
    """Apply the missing-score and pool-size policies; return ``(table, k, missing)``.

    * ``missing="drop"`` removes, once, every answer that any listed judge
      failed to score (so all curves share one pool); the returned ``missing``
      is then ``"min"`` (nothing left to fill).
    * Questions without any gold-scored answer are excluded.
    * ``k=None`` means ``1..(smallest pool)``. An explicit ``k`` larger than
      some pool raises under ``pool_policy="strict"``; under ``"common"``
      those questions are excluded for every ``k``.
    """
    if missing not in ("min", "drop", "error"):
        raise ValueError("missing must be 'min', 'drop' or 'error'")
    if pool_policy not in POOL_POLICIES:
        raise ValueError(f"pool_policy must be one of {POOL_POLICIES}")
    if missing == "drop" and judges:
        table = table.drop_missing(judges)
        missing = "min"
    sizes = table.pool_sizes
    if (sizes == 0).any():
        n0 = int((sizes == 0).sum())
        if n0 == table.Q:
            raise ValueError("no question has an answer with a gold score")
        log.warning("%d question(s) have no gold-scored answer and are excluded", n0)
        table = table.subset(np.flatnonzero(sizes > 0))
        sizes = table.pool_sizes
    if k is None:
        return table, np.arange(1, int(sizes.min()) + 1), missing
    ks = _as_ks(k)
    kmax = int(ks.max())
    short = sizes < kmax
    if short.any():
        if pool_policy == "strict":
            raise ValueError(
                f"k={kmax} exceeds the pool of {int(short.sum())} of {table.Q} questions (smallest pool: {int(sizes.min())}). "
                f"Use k <= {int(sizes.min())}, or pool_policy='common' to drop those questions from every k."
            )
        if short.all():
            raise ValueError(f"no question has {kmax} answers")
        log.warning("pool_policy='common': excluding %d of %d questions with fewer than %d answers", int(short.sum()), table.Q, kmax)
        table = table.subset(np.flatnonzero(~short))
    return table, ks, missing


def _stats(per_q: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """mean, SE, SD (ddof=1) and count of finite values along ``axis``."""
    n = np.sum(np.isfinite(per_q), axis=axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(per_q, axis=axis)
        sd = np.nanstd(per_q, axis=axis, ddof=1)
    sd = np.where(n > 1, sd, np.nan)
    se = sd / np.sqrt(np.maximum(n, 1))
    return mean, se, sd, n


def _fmt_T(t: float) -> str:
    return "inf" if math.isinf(t) else f"{t:g}"


def _pool_id(table: ScoreTable) -> str:
    """Fingerprint of the questions and of the answers that enter the pools."""
    h = hashlib.sha1()
    h.update("\x1f".join(table.question_ids).encode("utf-8"))
    h.update(np.ascontiguousarray(np.where(np.isnan(table.gold), -1, table.answer_ids)).tobytes())
    return h.hexdigest()[:16]


@dataclass
class Curve:
    """Error of one selection rule as a function of ``k``."""

    name: str
    k: np.ndarray
    per_question: np.ndarray  # (Q, nk) expected gold error per question
    config: dict[str, Any] = field(default_factory=dict)
    question_ids: tuple[str, ...] = ()
    pool: str = ""  # fingerprint of the answer pools the curve was computed on

    @property
    def mean(self) -> np.ndarray:
        return _stats(self.per_question)[0]

    @property
    def se(self) -> np.ndarray:
        return _stats(self.per_question)[1]

    @property
    def sd(self) -> np.ndarray:
        """Standard deviation across questions (ddof=1) of the per-question expected error.

        This is *not* the spread of single-batch outcomes, i.e. the standard
        deviation over prompts of the outcome of one fresh batch of
        ``k`` answers, which also contains the sampling noise of that batch and
        is larger (for binary outcomes it is ``sqrt(e (1 - e))`` with ``e`` the
        mean error). ``Curve.sd`` averages that noise out over all subsets.
        """
        return _stats(self.per_question)[2]

    @property
    def n(self) -> np.ndarray:
        return _stats(self.per_question)[3]

    @property
    def delta(self) -> np.ndarray:
        """``delta = -E[sum_i q_i v_i] = error - 1``."""
        return self.mean - 1.0

    def _index(self, k: int) -> int:
        hit = np.flatnonzero(self.k == k)
        if hit.size == 0:
            raise KeyError(f"k={k} is not on this curve (k = {self.k.min()}..{self.k.max()})")
        return int(hit[0])

    def at(self, k: int) -> tuple[float, float]:
        i = self._index(k)
        return float(self.mean[i]), float(self.se[i])

    def best(self, cost_per_sample: float = 0.0, one_se: bool = False) -> dict[str, Any]:
        """The ``k`` minimising ``error + cost_per_sample * k``.

        Only ``k`` evaluated on all questions are eligible. With
        ``one_se=True`` return the smallest ``k`` whose error is within one
        standard error of the minimum (a cheaper choice the data cannot
        distinguish from the best).
        """
        mean, se, _, n = _stats(self.per_question)
        ok = (n == n.max()) & np.isfinite(mean)
        if not ok.any():
            raise ValueError("no k has a finite error")
        obj = np.where(ok, mean + cost_per_sample * self.k, np.inf)
        i = int(np.argmin(obj))
        if one_se:
            thr = mean[i] + (se[i] if np.isfinite(se[i]) else 0.0)
            cand = np.flatnonzero(ok & (mean <= thr))
            i = int(cand[np.argmin(self.k[cand])])
        return {"k": int(self.k[i]), "error": float(mean[i]), "se": float(se[i]), "n_questions": int(n[i]), **self.config}

    def to_records(self) -> list[dict[str, Any]]:
        mean, se, sd, n = _stats(self.per_question)
        cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.config.items()}
        return [
            {"curve": self.name, "k": int(k), "error": float(m), "se": float(s), "sd": float(d), "delta": float(m - 1.0),
             "n_questions": int(c), **cfg}
            for k, m, s, d, c in zip(self.k, mean, se, sd, n)
        ]


def _label(judges: Sequence[str], T: Sequence[float], w: np.ndarray, combine: str) -> str:
    if len(judges) == 1:
        return f"{judges[0]} (T={_fmt_T(T[0])})"
    parts = ", ".join(f"{j}:{wi:.2g}@T={_fmt_T(t)}" for j, t, wi in zip(judges, T, w))
    return f"{combine}[{parts}]"


def _temps(T: float | Sequence[float] | Mapping[str, float], judges: Sequence[str]) -> list[float]:
    if isinstance(T, Mapping):
        return [float(T[j]) for j in judges]
    if np.ndim(T) == 0:
        return [float(T)] * len(judges)
    out = [float(t) for t in T]
    if len(out) != len(judges):
        raise ValueError(f"got {len(out)} temperatures for {len(judges)} judges")
    return out


def _weights(weights, judges: Sequence[str]) -> np.ndarray:
    if isinstance(weights, Mapping):
        weights = [float(weights[j]) for j in judges]
    return normalize_weights(weights, len(judges))


def error_curve(
    table: ScoreTable,
    judges: Sequence[str] | str | None = None,
    T: float | Sequence[float] | Mapping[str, float] = 1.0,
    k: int | Iterable[int] | None = None,
    *,
    weights: Sequence[float] | Mapping[str, float] | None = None,
    combine: str = "mixture",
    missing: str = "min",
    pool_policy: str = "strict",
    method: str = "exact",
    name: str | None = None,
) -> Curve:
    """Expected gold error of judge-based selection, for each ``k``.

    ``judges`` are proxy-judge names in ``table`` (default: all). ``T`` is a
    common temperature or one per judge; ``weights`` are the judge weights
    (default equal). ``combine`` is ``"mixture"`` or ``"product"`` (see
    :mod:`optimize_llm_judge.selection`).
    """
    if isinstance(judges, str):
        judges = [judges]
    judges = list(table.judges if judges is None else judges)
    if not judges:
        return random_curve(table, k, pool_policy=pool_policy)
    if combine not in COMBINE_MODES:
        raise ValueError(f"combine must be one of {COMBINE_MODES}")
    table, ks, missing = prepare(table, judges, k, missing=missing, pool_policy=pool_policy)
    Ts = _temps(T, judges)
    w = _weights(weights, judges)
    gold, scores = table.arrays(judges, missing)
    eg = expected_gold(gold, scores, Ts, ks, weights=w, combine=combine, method=method)
    cfg = {"judges": tuple(judges), "T": tuple(Ts), "weights": tuple(float(x) for x in w), "combine": combine}
    return Curve(name or _label(judges, Ts, w, combine), ks, 1.0 - eg, cfg, tuple(table.question_ids), _pool_id(table))


def oracle_curve(
    table: ScoreTable,
    k: int | Iterable[int] | None = None,
    T: float = 0.0,
    *,
    judges: Sequence[str] = (),
    missing: str = "min",
    pool_policy: str = "strict",
) -> Curve:
    """Selection by the gold judge itself (``T = 0``: best-of-k with the gold
    score; for binary gold this is ``1 - pass@k``). A lower bound on the
    error of every judge configuration at every ``k`` on the same pools.

    Pass the same ``judges`` and ``missing="drop"`` as the curves it is
    compared with, so that it is computed on the same answer pools.
    """
    table, ks, _ = prepare(table, judges, k, missing=missing, pool_policy=pool_policy)
    eg = subset_expectation(table.gold, table.gold, T, ks)
    cfg = {"judges": ("gold",), "T": (float(T),), "weights": (1.0,), "combine": "oracle"}
    return Curve("oracle", ks, 1.0 - eg, cfg, tuple(table.question_ids), _pool_id(table))


def random_curve(
    table: ScoreTable,
    k: int | Iterable[int] | None = None,
    *,
    judges: Sequence[str] = (),
    missing: str = "min",
    pool_policy: str = "strict",
) -> Curve:
    """Uniform selection (no judge): the error does not depend on ``k``.
    ``judges``/``missing`` as for :func:`oracle_curve`."""
    table, ks, _ = prepare(table, judges, k, missing=missing, pool_policy=pool_policy)
    eg = subset_expectation(table.gold, None, None, ks)
    cfg = {"judges": (), "T": (), "weights": (), "combine": "random"}
    return Curve("random", ks, 1.0 - eg, cfg, tuple(table.question_ids), _pool_id(table))


@dataclass
class Sweep:
    """Error over a grid of (common) temperatures and ``k``."""

    name: str
    T: np.ndarray
    k: np.ndarray
    per_question: np.ndarray  # (nT, Q, nk)
    config: dict[str, Any] = field(default_factory=dict)
    question_ids: tuple[str, ...] = ()
    pool: str = ""

    @property
    def mean(self) -> np.ndarray:
        return _stats(self.per_question, axis=1)[0]

    @property
    def se(self) -> np.ndarray:
        return _stats(self.per_question, axis=1)[1]

    @property
    def n(self) -> np.ndarray:
        return _stats(self.per_question, axis=1)[3]

    def curve(self, T: float) -> Curve:
        hit = np.flatnonzero(self.T == float(T))
        if hit.size == 0:
            raise KeyError(f"T={T} is not on this sweep ({[_fmt_T(t) for t in self.T]})")
        i = int(hit[0])
        cfg = dict(self.config, T=(float(T),) * len(self.config.get("judges", (1,))))
        return Curve(f"{self.name} (T={_fmt_T(float(T))})", self.k, self.per_question[i], cfg, self.question_ids, self.pool)

    def curves(self) -> list[Curve]:
        return [self.curve(t) for t in self.T]

    def best(self, cost_per_sample: float = 0.0, one_se: bool = False) -> dict[str, Any]:
        mean, se, _, n = _stats(self.per_question, axis=1)
        ok = (n == n.max()) & np.isfinite(mean)
        if not ok.any():
            raise ValueError("no (T, k) has a finite error")
        obj = np.where(ok, mean + cost_per_sample * self.k[None, :], np.inf)
        i, j = np.unravel_index(int(np.argmin(obj)), obj.shape)
        if one_se:
            thr = mean[i, j] + (se[i, j] if np.isfinite(se[i, j]) else 0.0)
            cand = np.argwhere(ok & (mean <= thr))
            kmin = min(self.k[c[1]] for c in cand)
            cand = [c for c in cand if self.k[c[1]] == kmin]
            i, j = min(cand, key=lambda c: mean[c[0], c[1]])
        return {"T": float(self.T[i]), "k": int(self.k[j]), "error": float(mean[i, j]), "se": float(se[i, j]),
                "n_questions": int(n[i, j]), **self.config}

    def to_records(self) -> list[dict[str, Any]]:
        recs = []
        for t in self.T:
            recs.extend(self.curve(t).to_records())
        return recs


def temperature_sweep(
    table: ScoreTable,
    judges: Sequence[str] | str | None = None,
    T_grid: Sequence[float] = DEFAULT_T_GRID,
    k: int | Iterable[int] | None = None,
    *,
    weights: Sequence[float] | Mapping[str, float] | None = None,
    combine: str = "mixture",
    missing: str = "min",
    pool_policy: str = "strict",
    method: str = "exact",
    name: str | None = None,
) -> Sweep:
    """Error for each temperature in ``T_grid`` (used for every listed judge)."""
    if isinstance(judges, str):
        judges = [judges]
    judges = list(table.judges if judges is None else judges)
    if not judges:
        raise ValueError("a temperature sweep needs at least one judge")
    table, ks, missing = prepare(table, judges, k, missing=missing, pool_policy=pool_policy)
    T_arr = np.asarray(sorted({float(t) for t in T_grid}), dtype=float)
    if T_arr.size == 0 or np.isnan(T_arr).any() or (T_arr < 0).any():
        raise ValueError("T_grid must contain temperatures in [0, inf]")
    gold, scores = table.arrays(judges, missing)
    w = _weights(weights, judges)
    cube = np.stack([1.0 - expected_gold(gold, scores, t, ks, weights=w, combine=combine, method=method) for t in T_arr])
    nm = name or (judges[0] if len(judges) == 1 else f"{combine}[{', '.join(judges)}]")
    cfg = {"judges": tuple(judges), "weights": tuple(float(x) for x in w), "combine": combine}
    return Sweep(nm, T_arr, ks, cube, cfg, tuple(table.question_ids), _pool_id(table))


def simplex_grid(J: int, step: float) -> list[tuple[float, ...]]:
    """All weight vectors with entries in multiples of ``step`` summing to 1."""
    if J == 1:
        return [(1.0,)]
    m = int(round(1.0 / step))
    if m < 1 or not math.isclose(m * step, 1.0, rel_tol=1e-9):
        raise ValueError("weight_step must divide 1 (e.g. 0.5, 0.25, 0.1)")
    pts = [c for c in itertools.product(range(m + 1), repeat=J) if sum(c) == m]
    return [tuple(x / m for x in c) for c in pts]


@dataclass
class TuneResult:
    """Outcome of :func:`tune`. ``table`` lists every evaluated configuration."""

    best: dict[str, Any]
    one_se: dict[str, Any]
    holdout: dict[str, Any] | None
    table: list[dict[str, Any]]
    sweeps: dict[str, Sweep]
    settings: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"best": self.best, "one_se": self.one_se, "holdout": self.holdout, "settings": self.settings}


def _select(rows: list[dict[str, Any]], cost: float, one_se: bool) -> dict[str, Any]:
    full = max(r["n_questions"] for r in rows)
    rows = [r for r in rows if r["n_questions"] == full and np.isfinite(r["error"])]
    if not rows:
        raise ValueError("no configuration has a finite error on all questions")
    obj = np.array([r["error"] + cost * r["k"] for r in rows])
    i = int(np.argmin(obj))
    if not one_se:
        return rows[i]
    thr = rows[i]["error"] + (rows[i]["se"] if np.isfinite(rows[i]["se"]) else 0.0)
    cand = [r for r in rows if r["error"] <= thr]
    kmin = min(r["k"] for r in cand)
    return min((r for r in cand if r["k"] == kmin), key=lambda r: r["error"])


def tune(
    table: ScoreTable,
    judges: Sequence[str] | None = None,
    *,
    k: int | Iterable[int] | None = None,
    T_grid: Sequence[float] = DEFAULT_T_GRID,
    combine: str = "mixture",
    weight_step: float = 0.25,
    cost_per_sample: float = 0.0,
    holdout: float = 0.0,
    seed: int = 0,
    missing: str = "min",
    pool_policy: str = "strict",
    method: str = "exact",
) -> TuneResult:
    """Choose ``k``, the temperatures and the judge weights.

    ``combine="mixture"``: the error is ``sum_j lambda_j err_j(T_j, k)``, so for
    each ``k`` the best ``T_j`` is chosen per judge and weights on the simplex
    grid are evaluated with those temperatures. This is exactly optimal over
    the grid; the optimum always puts all weight on one judge.

    ``combine="product"``: only ``lambda_j / T_j`` matters, so the search runs
    over weights on the simplex grid and one common temperature in
    ``T_grid`` (``T = 0`` is best-of-k on the weighted average score).

    The objective is ``error + cost_per_sample * k``. ``holdout`` (a fraction
    of questions) is set aside before tuning; the chosen configurations are
    re-evaluated on it, which removes the optimism of picking the minimum on
    the same questions. The ``k`` range is fixed on the whole table first, so
    both parts are evaluated at the same ``k``.
    """
    judges = list(table.judges if judges is None else judges)
    if not judges:
        raise ValueError("tuning needs at least one proxy judge")
    if combine not in COMBINE_MODES:
        raise ValueError(f"combine must be one of {COMBINE_MODES}")
    if not 0 <= holdout < 1:
        raise ValueError("holdout must be in [0, 1)")
    table, ks, missing = prepare(table, judges, k, missing=missing, pool_policy=pool_policy)
    tune_tbl, test_tbl = (table.split(holdout, seed) if holdout > 0 else (table, None))
    T_arr = np.asarray(sorted({float(t) for t in T_grid}), dtype=float)
    rows: list[dict[str, Any]] = []
    sweeps: dict[str, Sweep] = {}
    if combine == "mixture":
        for j in judges:
            sweeps[j] = temperature_sweep(tune_tbl, [j], T_arr, ks, missing=missing, method=method)
        best_T_idx = {}
        for j in judges:
            m = np.where(np.isfinite(sweeps[j].mean), sweeps[j].mean, np.inf)
            best_T_idx[j] = np.argmin(m, axis=0)  # (nk,)
        for lam in simplex_grid(len(judges), weight_step):
            for col, kk in enumerate(ks):
                per_q = sum(w_j * sweeps[j].per_question[best_T_idx[j][col], :, col] for w_j, j in zip(lam, judges) if w_j > 0)
                m, s, _, n = _stats(per_q[:, None])
                Ts = tuple(float(T_arr[best_T_idx[j][col]]) for j in judges)
                rows.append({"combine": "mixture", "judges": tuple(judges), "weights": lam, "T": Ts, "k": int(kk),
                             "error": float(m[0]), "se": float(s[0]), "n_questions": int(n[0])})
    else:
        for lam in simplex_grid(len(judges), weight_step):
            active = [j for j, w_j in zip(judges, lam) if w_j > 0]
            w = [w_j for w_j in lam if w_j > 0]
            sw = temperature_sweep(tune_tbl, active, T_arr, ks, weights=w, combine="product", missing=missing, method=method)
            sweeps[f"product{lam}"] = sw
            mean, se, _, n = _stats(sw.per_question, axis=1)
            for i, t in enumerate(T_arr):
                for col, kk in enumerate(ks):
                    rows.append({"combine": "product", "judges": tuple(judges), "weights": lam, "T": (float(t),) * len(judges),
                                 "k": int(kk), "error": float(mean[i, col]), "se": float(se[i, col]), "n_questions": int(n[i, col])})
    best = _select(rows, cost_per_sample, one_se=False)
    one = _select(rows, cost_per_sample, one_se=True)
    hold = None
    if test_tbl is not None:
        hold = {}
        for tag, cfg in (("best", best), ("one_se", one)):
            curve = error_curve(test_tbl, list(cfg["judges"]), list(cfg["T"]), [cfg["k"]], weights=list(cfg["weights"]),
                                combine=cfg["combine"], missing=missing, method=method)
            hold[tag] = {"k": cfg["k"], "error": float(curve.mean[0]), "se": float(curve.se[0]), "n_questions": int(curve.n[0])}
        base = random_curve(test_tbl, [1])
        hold["k1_baseline"] = {"error": float(base.mean[0]), "se": float(base.se[0]), "n_questions": int(base.n[0])}
    settings = {"combine": combine, "T_grid": [float(t) for t in T_arr], "weight_step": weight_step, "k": [int(x) for x in ks],
                "cost_per_sample": cost_per_sample, "holdout": holdout, "seed": seed, "missing": missing, "pool_policy": pool_policy,
                "n_tune_questions": tune_tbl.Q, "n_holdout_questions": 0 if test_tbl is None else test_tbl.Q}
    return TuneResult(best, one, hold, rows, sweeps, settings)


def paired_difference(a: Curve, b: Curve) -> dict[str, np.ndarray]:
    """``a - b`` per ``k`` with a paired standard error (same questions and pools)."""
    if a.per_question.shape != b.per_question.shape or not np.array_equal(a.k, b.k):
        raise ValueError("curves must share questions and k values")
    if a.question_ids and b.question_ids and a.question_ids != b.question_ids:
        raise ValueError("curves were computed on different questions")
    if a.pool and b.pool and a.pool != b.pool:
        raise ValueError(
            "curves were computed on different answer pools (e.g. missing='drop' with different judges); "
            "compute both on table.drop_missing(<all judges>) or pass the same judges and missing='drop'"
        )
    m, s, _, n = _stats(a.per_question - b.per_question)
    return {"k": a.k, "diff": m, "se": s, "n": n}
