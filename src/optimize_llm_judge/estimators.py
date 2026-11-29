"""Estimators of the expected gold score of a judge-selected answer.

Setting (one question)
----------------------
A pool holds ``K`` answers drawn i.i.d. from the generator.

* ``v[a]`` in ``[0, 1]`` is the gold score of answer ``a`` (1 = fully correct).
* ``s[a]`` is the selection score of answer ``a`` (a judge score, or a combined
  logit), and ``T`` in ``[0, inf]`` is the selection temperature.

For a subset ``S`` of the pool with ``|S| = k`` the selection distribution is

* ``0 < T < inf``: ``q_a = exp(s_a / T) / sum_{b in S} exp(s_b / T)``;
* ``T = 0``: best-of-k, ``q_a = 1[s_a = max_S s] / #{b in S : s_b = max_S s}``
  (tied maxima share the probability evenly);
* ``T = inf``: uniform, ``q_a = 1 / k``.

For each ``k <= K`` the estimator is the U-statistic

    U_k = C(K, k)^{-1} * sum_{|S| = k} sum_{a in S} q_a^S v_a ,

the average over *all* size-``k`` subsets of the pool. The answers are i.i.d.
and the kernel is symmetric, so ``E[U_k]`` equals the expected gold score of
the answer selected from ``k`` fresh answers, for every ``k <= K``.

Exact evaluation
----------------
* ``T = 0``: the answer at rank ``i`` (descending score, 1-based) is selected
  from a random ``k``-subset with probability ``C(K - i, k - 1) / C(K, k)``.
  Tied answers share the average of their ranks' probabilities; this equals
  uniform tie-breaking.
* ``0 < T < inf``: write ``w_a = exp((s_a - max s) / T)`` and use
  ``1 / W = int_R exp(u - W e^u) du``. Then

      sum_{|S|=k} (sum_{a in S} w_a v_a) / W_S
          = int_R e^u  sum_{|S|=k} (sum_{a in S} w_a v_a) prod_{b in S} x_b(u) du

  with ``x_b(u) = exp(-e^u w_b)``. The subset sum inside the integral is
  computed by a recursion over answers whose terms are all non-negative. The
  integral uses the trapezoidal rule in ``u``; for this integrand the error
  decays like ``exp(-pi^2 / h)``. Questions with a very wide logit range are
  split into bands separated by gaps larger than ``40 + log K``; a band whose
  own range is still wide uses the identity conditioned on the
  highest-scoring member of the subset, which keeps every weight in ``(0, 1]``.
* Ties at ``T = 0`` are detected by exact equality of the selection scores.
  Combined scores of several judges are formed exactly before they get here
  (see :mod:`optimize_llm_judge.selection`), so equal combinations stay equal.
* A softmax whose logits overflow (a temperature far below the score
  differences) is evaluated by its ``T -> 0`` limit, the best-of-k rule.
"""

from __future__ import annotations

import itertools
import math
from typing import Iterable, Sequence

import numpy as np

__all__ = ["hard_rank_weights", "subset_expectation", "pass_at_k"]

# Quadrature constants (see module docstring). Absolute errors are ~1e-11.
_H = 1.0 / 3.0  # trapezoid step in u
_TAIL = 30.0  # truncation: neglected mass <= exp(-_TAIL)
_SHARED_MAX_RANGE = 200.0  # logit range above which the conditioned method is used
_NEGLIGIBLE_GAP = 40.0  # logit gap (plus log K) beyond which an answer is negligible
_CHUNK_ELEMS = 4_000_000  # max elements of one DP array chunk


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _as_k_array(k: int | Iterable[int]) -> np.ndarray:
    if np.isscalar(k):
        ks = np.array([int(k)])
    else:
        ks = np.asarray(list(k), dtype=int)
    if ks.size == 0:
        raise ValueError("k must contain at least one value")
    if (ks < 1).any():
        raise ValueError("k values must be >= 1")
    return ks


def _log_comb(n: int, r: int) -> float:
    if r < 0 or r > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)


def hard_rank_weights(K: int, ks: Sequence[int]) -> np.ndarray:
    """Probability that the answer at rank ``i`` wins best-of-``k``.

    Returns ``W`` with shape ``(len(ks), K)`` and
    ``W[j, i - 1] = C(K - i, k_j - 1) / C(K, k_j)`` (a zero row when
    ``k_j > K``). Each row sums to one when ``k_j <= K``.
    """
    ks = np.asarray(ks, dtype=int)
    W = np.zeros((ks.size, K))
    for j, k in enumerate(ks):
        if k > K or K == 0:
            continue
        w = np.empty(K)
        w[0] = k / K
        for i in range(1, K):  # i is the 0-based index of rank i + 1
            # C(K-i-1, k-1) / C(K-i, k-1) = (K - i - k + 1) / (K - i)
            w[i] = w[i - 1] * max(K - i - k + 1, 0) / (K - i)
        W[j] = w
    return W


def pass_at_k(n_correct: np.ndarray, K: int, ks: Sequence[int]) -> np.ndarray:
    """Unbiased pass@k (Chen et al., 2021) from ``n_correct`` of ``K`` samples.

    For binary gold scores this equals the oracle estimator (gold-selected,
    ``T = 0``); it is used as a cross-check.
    """
    n_correct = np.asarray(n_correct).ravel()
    out = np.empty((n_correct.size, len(ks)))
    for j, k in enumerate(ks):
        for q, c in enumerate(n_correct):
            if K - c < k:
                out[q, j] = 1.0
            else:
                out[q, j] = 1.0 - math.exp(_log_comb(K - int(c), k) - _log_comb(K, k))
    return out


# ----------------------------------------------------------------------------
# T = 0 (best-of-k with even tie-splitting)
# ----------------------------------------------------------------------------
def _hard(v: np.ndarray, s: np.ndarray, ks: np.ndarray) -> np.ndarray:
    Q, K = v.shape
    order = np.argsort(-s, axis=1, kind="stable")
    s_sorted = np.take_along_axis(s, order, axis=1)
    v_sorted = np.take_along_axis(v, order, axis=1)
    new_group = np.ones((Q, K), dtype=bool)
    new_group[:, 1:] = s_sorted[:, 1:] != s_sorted[:, :-1]
    gid = np.cumsum(new_group, axis=1) - 1  # group index within the row
    flat = (np.arange(Q)[:, None] * K + gid).ravel()
    counts = np.bincount(flat, minlength=Q * K)
    W = hard_rank_weights(K, ks)
    out = np.empty((Q, ks.size))
    for j in range(ks.size):
        wsum = np.bincount(flat, weights=np.broadcast_to(W[j], (Q, K)).ravel(), minlength=Q * K)
        wbar = (wsum[flat] / counts[flat]).reshape(Q, K)
        out[:, j] = (wbar * v_sorted).sum(axis=1)
    return out


# ----------------------------------------------------------------------------
# 0 < T < inf, shared u-grid (moderate logit range)
# ----------------------------------------------------------------------------
def _n_nodes(u_lo: float, u_hi: float) -> int:
    return int(math.ceil((u_hi - u_lo) / _H)) + 1


def _soft_shared(v: np.ndarray, z: np.ndarray, kmax: int) -> np.ndarray:
    """U_k for k = 1..kmax; rows must have a logit range <= _SHARED_MAX_RANGE."""
    Q, K = v.shape
    logw = z - z.max(axis=1, keepdims=True)  # <= 0
    w = np.exp(logw)
    rng = -logw.min(axis=1)
    out = np.empty((Q, kmax))
    u_lo = -math.log(kmax) - _TAIL
    order = np.argsort(rng, kind="stable")  # similar ranges share a chunk
    m_cap = _n_nodes(u_lo, math.log(_TAIL) + float(rng.max()))
    rows_per_chunk = max(1, _CHUNK_ELEMS // (m_cap * (kmax + 1)))
    for start in range(0, Q, rows_per_chunk):
        rows = order[start : start + rows_per_chunk]
        u_hi = math.log(_TAIL) + float(rng[rows].max())
        M = _n_nodes(u_lo, u_hi)
        eu = np.exp(u_lo + _H * np.arange(M))  # (M,)
        wc, vc = w[rows], v[rows]
        E = np.zeros((rows.size, M, kmax + 1))
        F = np.zeros((rows.size, M, kmax + 1))
        E[:, :, 0] = 1.0
        for n in range(K):
            xb = np.exp(-eu[None, :] * wc[:, n : n + 1])  # (rows, M)
            cb = (wc[:, n] * vc[:, n])[:, None] * xb
            jm = min(n + 1, kmax)
            j = np.arange(1, jm + 1)
            a = (n + 1 - j) / (n + 1.0)
            b = j / (n + 1.0)
            E_prev = E[:, :, j - 1]  # copy (fancy indexing) of the old values
            F[:, :, j] = a * F[:, :, j] + b * (xb[..., None] * F[:, :, j - 1] + cb[..., None] * E_prev)
            E[:, :, j] = a * E[:, :, j] + b * (xb[..., None] * E_prev)
        out[rows] = _H * np.einsum("rmk,m->rk", F[:, :, 1:], eu)
    return out


# ----------------------------------------------------------------------------
# 0 < T < inf, conditioned on the top member of the subset (any logit range)
# ----------------------------------------------------------------------------
def _soft_conditioned_row(v: np.ndarray, z: np.ndarray, kmax: int) -> np.ndarray:
    """U_k for k = 1..kmax for one question; robust to any logit range."""
    K = v.size
    order = np.argsort(-z, kind="stable")
    z = z[order]
    v = v[order]
    u_lo = -math.log(kmax) - _TAIL
    M = _n_nodes(u_lo, math.log(_TAIL))
    eu = np.exp(u_lo + _H * np.arange(M))
    kern = _H * eu * np.exp(-eu)  # quadrature weight x the top member's factor
    lcK = np.array([_log_comb(K, k) for k in range(kmax + 1)])
    total = np.zeros(kmax)
    gap_cut = _NEGLIGIBLE_GAP + math.log(K)
    for p in range(K):
        below = np.arange(p + 1, K)
        rel = below[(z[p] - z[below]) <= gap_cut]
        n_r = rel.size
        n_neg = below.size - n_r
        jcap = min(n_r, kmax - 1)
        E = np.zeros((M, jcap + 1))
        F = np.zeros((M, jcap + 1))
        E[:, 0] = 1.0
        rho = np.exp(z[rel] - z[p])  # in (0, 1]
        for n in range(n_r):
            jm = min(n + 1, jcap)
            if jm < 1:
                break
            xb = np.exp(-eu * rho[n])
            cb = rho[n] * v[rel[n]] * xb
            j = np.arange(1, jm + 1)
            a = (n + 1 - j) / (n + 1.0)
            b = j / (n + 1.0)
            E_prev = E[:, j - 1]
            F[:, j] = a * F[:, j] + b * (xb[:, None] * F[:, j - 1] + cb[:, None] * E_prev)
            E[:, j] = a * E[:, j] + b * (xb[:, None] * E_prev)
        integ = kern @ (v[p] * E + F)  # (jcap + 1,): integral of each i-term
        lc_r = np.array([_log_comb(n_r, i) for i in range(jcap + 1)])
        for k in range(1, kmax + 1):
            acc = 0.0
            for i in range(jcap + 1):
                m = k - 1 - i  # negligible members in the subset
                if m < 0 or m > n_neg:
                    continue
                acc += math.exp(lc_r[i] + _log_comb(n_neg, m) - lcK[k]) * integ[i]
            total[k - 1] += acc
    return total


def _soft_banded_row(v: np.ndarray, z: np.ndarray, kmax: int) -> np.ndarray:
    """U_k for one question with a wide logit range.

    Sorted logits are split into bands wherever two neighbours are more than
    ``40 + log K`` apart. Members of a lower band then carry less than
    ``exp(-40)`` of the weight of any subset that contains a higher band, so a
    subset's selection is decided by its highest band. Each band is solved on
    its own (shared grid if its range is moderate, conditioned method
    otherwise) and the bands are combined with hypergeometric weights.
    """
    K = v.size
    order = np.argsort(-z, kind="stable")
    z, v = z[order], v[order]
    cuts = np.flatnonzero((z[:-1] - z[1:]) > _NEGLIGIBLE_GAP + math.log(K)) + 1
    bounds = [0, *cuts.tolist(), K]
    lcK = [_log_comb(K, k) for k in range(kmax + 1)]
    total = np.zeros(kmax)
    for b in range(len(bounds) - 1):
        a0, a1 = bounds[b], bounds[b + 1]
        nB, n_below = a1 - a0, K - a1
        iB = min(nB, kmax)
        vB, zB = v[a0:a1], z[a0:a1]
        if nB == 1:
            UB = np.array([vB[0]])
        elif zB[0] - zB[-1] <= _SHARED_MAX_RANGE:
            UB = _soft_shared(vB[None, :], zB[None, :], iB)[0]
        else:
            UB = _soft_conditioned_row(vB, zB, iB)
        for k in range(1, kmax + 1):
            acc = 0.0
            for i in range(1, min(iB, k) + 1):
                m = k - i
                if m > n_below:
                    continue
                acc += math.exp(_log_comb(nB, i) + _log_comb(n_below, m) - lcK[k]) * UB[i - 1]
            total[k - 1] += acc
    return total


def _soft(v: np.ndarray, z: np.ndarray, ks: np.ndarray) -> np.ndarray:
    Q, K = v.shape
    kmax = int(ks.max())
    rng = z.max(axis=1) - z.min(axis=1)
    full = np.full((Q, kmax), np.nan)
    shared = rng <= _SHARED_MAX_RANGE
    if shared.any():
        full[shared] = _soft_shared(v[shared], z[shared], kmax)
    for q in np.flatnonzero(~shared):
        full[q] = _soft_banded_row(v[q], z[q], kmax)
    # U_k is a convex combination of the pool's gold scores: remove quadrature overshoot
    full = np.clip(full, v.min(axis=1, keepdims=True), v.max(axis=1, keepdims=True))
    return full[:, ks - 1]


# ----------------------------------------------------------------------------
# Monte Carlo and brute force (reference implementations)
# ----------------------------------------------------------------------------
def _mc(v, s, T, ks, n_samples, seed):
    rng = np.random.default_rng(seed)
    Q, K = v.shape
    out = np.zeros((Q, ks.size))
    for q in range(Q):
        perms = np.argsort(rng.random((n_samples, K)), axis=1)
        vp, sp = v[q][perms], s[q][perms]
        for j, k in enumerate(ks):
            sk, vk = sp[:, :k], vp[:, :k]
            if T == 0:
                is_max = sk == sk.max(axis=1, keepdims=True)
                out[q, j] = np.mean((vk * is_max).sum(1) / is_max.sum(1))
            elif math.isinf(T):
                out[q, j] = vk.mean()
            else:
                w = np.exp((sk - sk.max(axis=1, keepdims=True)) / T)
                out[q, j] = np.mean((w * vk).sum(1) / w.sum(1))
    return out


def _brute(v, s, T, ks):
    Q, K = v.shape
    out = np.zeros((Q, ks.size))
    for q in range(Q):
        for j, k in enumerate(ks):
            acc, cnt = 0.0, 0
            for S in itertools.combinations(range(K), int(k)):
                ss, vv = s[q, list(S)], v[q, list(S)]
                if T == 0:
                    m = ss == ss.max()
                    acc += vv[m].mean()
                elif math.isinf(T):
                    acc += vv.mean()
                else:
                    w = np.exp((ss - ss.max()) / T)
                    acc += (w * vv).sum() / w.sum()
                cnt += 1
            out[q, j] = acc / cnt
    return out


# ----------------------------------------------------------------------------
# public entry point
# ----------------------------------------------------------------------------
def subset_expectation(
    v: np.ndarray,
    s: np.ndarray | None,
    T: float | None,
    k: int | Iterable[int],
    *,
    method: str = "exact",
    n_samples: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Expected gold score of the selected answer, averaged over k-subsets.

    Parameters
    ----------
    v : array (Q, K)
        Gold scores in [0, 1]. ``NaN`` marks a missing answer.
    s : array (Q, K) or None
        Selection scores; ``NaN`` marks a missing answer. ``None`` selects
        uniformly (the same as ``T = inf``).
    T : float
        Selection temperature in ``[0, inf]``. Ignored when ``s`` is None.
    k : int or iterable of int
        Subset sizes. Entries larger than a question's pool size give ``NaN``.
    method : {"exact", "mc", "brute"}
        ``"exact"`` (default) is deterministic and accurate to ~1e-10.
        ``"mc"`` averages ``n_samples`` random subsets per question.
        ``"brute"`` enumerates all subsets (small pools only; for testing).

    Returns
    -------
    array (Q, len(k)) with ``U_k`` for each question and each requested ``k``.
    """
    v = np.asarray(v, dtype=float)
    if v.ndim == 1:
        v = v[None, :]
    if v.ndim != 2:
        raise ValueError("gold scores must be a 1-D or 2-D array")
    if s is None:
        s_arr = np.zeros_like(v)
        T_eff = math.inf
    else:
        s_arr = np.asarray(s, dtype=float)
        if s_arr.ndim == 1:
            s_arr = s_arr[None, :]
        if s_arr.shape != v.shape:
            raise ValueError(f"selection scores have shape {s_arr.shape}, gold scores {v.shape}")
        if np.isinf(s_arr).any():
            raise ValueError("selection scores must be finite (use NaN to mark a missing answer)")
        if T is None:
            raise ValueError("T is required when selection scores are given")
        T_eff = float(T)
    if math.isnan(T_eff) or T_eff < 0:
        raise ValueError(f"temperature must be in [0, inf], got {T}")
    if method not in ("exact", "mc", "brute"):
        raise ValueError(f"unknown method {method!r}")
    finite = ~np.isnan(v)
    if np.any((v[finite] < 0) | (v[finite] > 1)):
        raise ValueError("gold scores must lie in [0, 1] (NaN marks a missing answer)")
    ks = _as_k_array(k)
    Q = v.shape[0]
    out = np.full((Q, ks.size), np.nan)
    valid = ~(np.isnan(v) | np.isnan(s_arr))
    counts = valid.sum(axis=1)
    for c in np.unique(counts):
        if c == 0:
            continue
        rows = np.flatnonzero(counts == c)
        idx = np.argsort(~valid[rows], axis=1, kind="stable")[:, :c]  # valid first
        vc = np.take_along_axis(v[rows], idx, axis=1)
        sc = np.take_along_axis(s_arr[rows], idx, axis=1)
        ok = ks <= c
        if not ok.any():
            continue
        kk = ks[ok]
        if method == "brute":
            res = _brute(vc, sc, T_eff, kk)
        elif method == "mc":
            res = _mc(vc, sc, T_eff, kk, n_samples, seed)
        elif math.isinf(T_eff):
            res = np.repeat(vc.mean(axis=1, keepdims=True), kk.size, axis=1)
        elif T_eff == 0:
            res = _hard(vc, sc, kk)
        else:  # subtract the row maximum first: exact by shift invariance, no precision loss
            with np.errstate(over="ignore"):
                z = (sc - sc.max(axis=1, keepdims=True)) / T_eff
            over = np.isinf(z).any(axis=1)  # T far below the score gaps: its T -> 0 limit is best-of-k
            res = np.empty((rows.size, kk.size))
            if (~over).any():
                res[~over] = _soft(vc[~over], z[~over], kk)
            if over.any():
                res[over] = _hard(vc[over], sc[over], kk)
        block = np.full((rows.size, ks.size), np.nan)
        block[:, ok] = res
        out[rows] = block
    return out
