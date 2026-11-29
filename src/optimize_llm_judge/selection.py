"""Selection rules that combine one or more proxy judges.

For one question with answers ``y_1..y_k``, judge ``j`` (temperature ``T_j``)
selects answer ``i`` with probability

    q_i^(j) = exp(r_j(y_i) / T_j) / sum_l exp(r_j(y_l) / T_j)

(``T_j = 0``: best-of-k with evenly split ties; ``T_j = inf``: uniform).
Judge weights ``lambda_j >= 0`` are normalised to sum to one.

* ``combine="mixture"`` (default): ``q_i = sum_j lambda_j q_i^(j)``.
  The expected gold score is then *linear* in ``lambda``; for fixed ``k``
  and temperatures the best weights put all mass on one judge.
* ``combine="product"``: ``q_i ~ exp(sum_j lambda_j r_j(y_i) / T_j)``
  (log-linear pooling). Only the ratios ``lambda_j / T_j`` matter. When every
  ``T_j`` equals a common ``T`` this is a softmax of the weighted average
  score at temperature ``T``, and ``T = 0`` means best-of-k on that average.
  A combination can beat every single judge.

An answer counts as missing (``NaN``) for every component when the gold score
or the score of any judge with ``lambda_j > 0`` is missing, so all components
are evaluated on the same pool.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence
from fractions import Fraction

import numpy as np

from .estimators import subset_expectation

__all__ = ["COMBINE_MODES", "normalize_weights", "expected_gold"]

COMBINE_MODES = ("mixture", "product")


def normalize_weights(weights: Sequence[float] | None, J: int) -> np.ndarray:
    if J < 1:
        raise ValueError("at least one judge is required")
    if weights is None:
        return np.full(J, 1.0 / J)
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != J:
        raise ValueError(f"got {w.size} weights for {J} judges")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    return w / w.sum()


def _temps(T: float | Sequence[float], J: int) -> list[float]:
    if np.ndim(T) == 0:
        return [float(T)] * J
    out = [float(t) for t in np.asarray(T, dtype=float).ravel()]
    if len(out) != J:
        raise ValueError(f"got {len(out)} temperatures for {J} judges")
    return out


def _row_max(a: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmax(a, axis=1, keepdims=True)
    return np.where(np.isnan(m), 0.0, m)


def expected_gold(
    gold: np.ndarray,
    scores: Sequence[np.ndarray],
    T: float | Sequence[float] | None,
    k: int | Iterable[int],
    *,
    weights: Sequence[float] | None = None,
    combine: str = "mixture",
    method: str = "exact",
    n_samples: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Expected gold score ``E[sum_i q_i v_i]`` per question, shape ``(Q, len(k))``.

    With no judges (``scores == []``) the selection is uniform.
    """
    gold = np.asarray(gold, dtype=float)
    if gold.ndim == 1:
        gold = gold[None, :]
    arrs = []
    for s in scores:
        a = np.asarray(s, dtype=float)
        if a.ndim == 1:
            a = a[None, :]
        if a.shape != gold.shape:
            raise ValueError(f"judge scores have shape {a.shape}, gold scores {gold.shape}")
        arrs.append(a)
    J = len(arrs)
    if J == 0:
        return subset_expectation(gold, None, None, k, method=method, n_samples=n_samples, seed=seed)
    if combine not in COMBINE_MODES:
        raise ValueError(f"combine must be one of {COMBINE_MODES}")
    lam = normalize_weights(weights, J)
    Ts = _temps(T, J)
    if any(math.isnan(t) or t < 0 for t in Ts):
        raise ValueError("temperatures must be in [0, inf]")
    active = [j for j in range(J) if lam[j] > 0]
    mask = np.isnan(gold)
    for j in active:
        mask = mask | np.isnan(arrs[j])
    g = np.where(mask, np.nan, gold)
    kw = dict(method=method, n_samples=n_samples, seed=seed)
    if combine == "mixture":
        total = None
        for j in active:
            part = lam[j] * subset_expectation(g, np.where(mask, np.nan, arrs[j]), Ts[j], k, **kw)
            total = part if total is None else total + part
        return total
    # product (log-linear) pooling
    use = [j for j in active if not math.isinf(Ts[j])]
    if not use:
        return subset_expectation(g, np.where(mask, np.nan, 0.0), math.inf, k, **kw)
    temps = {Ts[j] for j in use}
    if len(temps) > 1 and any(Ts[j] == 0 for j in use):
        raise ValueError(
            "product pooling with T_j = 0 for some judges and T_j > 0 for others is not defined; "
            "use a common temperature or positive temperatures"
        )
    lam_u = [float(lam[j]) for j in use]
    arr_u = [np.where(mask, np.nan, arrs[j]) for j in use]
    if temps == {0.0}:  # best-of-k on the weighted average score: rank it exactly
        return subset_expectation(g, _exact_ranks(arr_u, lam_u, mask), 0.0, k, **kw)
    # each judge is shifted by its own row maximum (a per-row constant changes no softmax)
    shifted = [a - _row_max(a) for a in arr_u]
    if len(temps) == 1:  # common temperature: softmax of the weighted average score
        (t_common,) = temps
        z = _weighted_sum(shifted, lam_u)
        scale = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 0.0
        if t_common < 1e-9 * max(1.0, scale):
            warnings.warn(f"T={t_common:g} is below the resolution of the combined scores; using its T -> 0 limit "
                          "(best-of-k on the weighted average score)", RuntimeWarning, stacklevel=2)
            return subset_expectation(g, _exact_ranks(arr_u, lam_u, mask), 0.0, k, **kw)
        return subset_expectation(g, z, t_common, k, **kw)
    z = sum(lam_u[i] * shifted[i] / Ts[j] for i, j in enumerate(use))
    return subset_expectation(g, z, 1.0, k, **kw)


def _rational(w: float) -> Fraction:
    """A weight as a fraction: the simplest one within 1e-12 (0.1 -> 1/10, 0.333.. -> 1/3), else exact."""
    f = Fraction(w).limit_denominator(10**6)
    return f if abs(float(f) - w) <= 1e-12 * abs(w) else Fraction(w)


def _weighted_sum(arrays: Sequence[np.ndarray], lam: Sequence[float]) -> np.ndarray:
    """``sum_j lam_j a_j``; with small rational weights computed as ``(sum_j c_j a_j) / D`` for
    integers ``c_j``, which is exact for integer or dyadic scores, so equal combinations stay equal."""
    fr = [_rational(w) for w in lam]
    D = math.lcm(*(f.denominator for f in fr))
    if D <= 10**6:
        num = sum(float(f * D) * a for f, a in zip(fr, arrays))
        return num / D
    return sum(w * a for w, a in zip(lam, arrays))


def _exact_ranks(arrays: Sequence[np.ndarray], lam: Sequence[float], mask: np.ndarray) -> np.ndarray:
    """Dense ranks of ``sum_j lam_j a_j`` per row, computed exactly.

    Each score is read as its shortest decimal representation (``7.3`` is
    73/10) and each weight as a fraction (:func:`_rational`), so combinations
    that are mathematically equal tie exactly. ``NaN`` where ``mask`` is set.
    """
    Q, K = mask.shape
    out = np.full((Q, K), np.nan)
    fr = [_rational(w) for w in lam]
    D = math.lcm(*(f.denominator for f in fr))
    finite = [a[~mask] for a in arrays]
    if D <= 10**6 and all(np.all(x == np.round(x)) and (x.size == 0 or np.max(np.abs(x)) < 2**31) for x in finite):
        # integer scores: the integer combination sum_j c_j a_j is exact in float64
        z = sum(float(f * D) * a for f, a in zip(fr, arrays))
        for q in range(Q):
            idx = np.flatnonzero(~mask[q])
            if idx.size:
                _, out[q, idx] = np.unique(z[q, idx], return_inverse=True)
        return out
    cache: dict[float, Fraction] = {}

    def as_fraction(x: float) -> Fraction:
        f = cache.get(x)
        if f is None:
            f = cache[x] = Fraction(repr(x))
        return f

    for q in range(Q):
        idx = np.flatnonzero(~mask[q])
        if not idx.size:
            continue
        vals = [sum((w * as_fraction(float(a[q, i])) for w, a in zip(fr, arrays)), Fraction(0)) for i in idx]
        rank = {v: r for r, v in enumerate(sorted(set(vals)))}
        out[q, idx] = [rank[v] for v in vals]
    return out
