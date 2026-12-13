"""Plots of error against ``k``, temperature and judge weights (matplotlib)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence

import numpy as np

from .analysis import Curve, Sweep, error_curve
from .data import ScoreTable

__all__ = ["plot_curves", "plot_sweep", "plot_heatmap", "plot_weights", "plot_gate"]

YLABEL = r"error $\varepsilon = 1 + \delta$"


def _axes(ax=None, figsize=(6.0, 4.0)):
    if ax is None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure
    return fig, ax


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_curves(
    curves: Curve | Sequence[Curve],
    ax=None,
    *,
    se: bool = True,
    logx: bool = True,
    title: str | None = None,
    ylabel: str = YLABEL,
    mark_best: bool = False,
    reference: Sequence[Curve] = (),
):
    """Error against ``k`` with +-1 SE bands. ``reference`` curves (e.g. the
    oracle and random baselines) are drawn as dashed grey lines."""
    if isinstance(curves, Curve):
        curves = [curves]
    pools = {c.pool for c in [*curves, *reference] if c.pool}
    if len(pools) > 1:
        warnings.warn("the plotted curves were computed on different answer pools (e.g. missing='drop' with "
                      "different judges), so they are not directly comparable", RuntimeWarning, stacklevel=2)
    fig, ax = _axes(ax)
    for c in reference:
        ax.plot(c.k, c.mean, ls="--", lw=1.2, color="0.45" if c.name == "oracle" else "0.7", label=c.name)
    for c in curves:
        m, s = c.mean, c.se
        (line,) = ax.plot(c.k, m, marker="o", ms=3, lw=1.6, label=c.name)
        if se:
            ax.fill_between(c.k, m - s, m + s, color=line.get_color(), alpha=0.18, lw=0)
        if mark_best:
            b = c.best()
            ax.plot([b["k"]], [b["error"]], marker="*", ms=11, color=line.get_color(), mec="k", mew=0.5, zorder=5)
    if logx and max(int(c.k.max()) for c in curves) > 2:
        ax.set_xscale("log", base=2)
    ax.set_xlabel("k (answers per question)")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    _clean(ax)
    return fig, ax


def _T_axis(T: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Place temperatures on a log axis; T = 0 and T = inf go one decade beyond."""
    finite = T[(T > 0) & np.isfinite(T)]
    lo = math.log10(finite.min()) if finite.size else 0.0
    hi = math.log10(finite.max()) if finite.size else 0.0
    pos, lab = [], []
    for t in T:
        if t == 0:
            pos.append(lo - 1.0)
            lab.append("0")
        elif math.isinf(t):
            pos.append(hi + 1.0)
            lab.append(r"$\infty$")
        else:
            pos.append(math.log10(t))
            lab.append(f"{t:g}")
    return np.asarray(pos), lab


def plot_sweep(sweep: Sweep, ax=None, *, k_values: Iterable[int] | None = None, se: bool = True, title: str | None = None):
    """Error against the selection temperature, one line per ``k``."""
    fig, ax = _axes(ax)
    pos, lab = _T_axis(sweep.T)
    ks = list(sweep.k) if k_values is None else [k for k in k_values if k in set(sweep.k)]
    if k_values is None and len(ks) > 6:  # a readable subset: 1, 2, 4, ... and the largest k
        pw = [k for k in ks if (k & (k - 1)) == 0]
        ks = sorted(set(pw[-5:] + [ks[-1]]))
    mean, sem = sweep.mean, sweep.se
    for k in ks:
        j = int(np.flatnonzero(sweep.k == k)[0])
        (line,) = ax.plot(pos, mean[:, j], marker="o", ms=3, lw=1.5, label=f"k={k}")
        if se:
            ax.fill_between(pos, mean[:, j] - sem[:, j], mean[:, j] + sem[:, j], color=line.get_color(), alpha=0.15, lw=0)
    ax.set_xticks(pos)
    ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel("selection temperature T")
    ax.set_ylabel(YLABEL)
    ax.set_title(title or sweep.name)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    _clean(ax)
    return fig, ax


def plot_heatmap(sweep: Sweep, ax=None, *, cmap: str = "viridis", title: str | None = None):
    """Mean error over the (temperature, k) grid; the minimum is marked."""
    fig, ax = _axes(ax, figsize=(6.4, 4.0))
    mean = sweep.mean
    im = ax.imshow(mean, aspect="auto", origin="lower", cmap=cmap)
    _, lab = _T_axis(sweep.T)
    ax.set_yticks(range(len(sweep.T)))
    ax.set_yticklabels(lab, fontsize=8)
    step = max(1, len(sweep.k) // 10)
    ax.set_xticks(range(0, len(sweep.k), step))
    ax.set_xticklabels([str(k) for k in sweep.k[::step]], fontsize=8)
    i, j = np.unravel_index(int(np.nanargmin(mean)), mean.shape)
    ax.plot([j], [i], marker="*", ms=12, color="white", mec="k", mew=0.6)
    ax.set_xlabel("k")
    ax.set_ylabel("T")
    ax.set_title(title or sweep.name)
    fig.colorbar(im, ax=ax, label="error")
    return fig, ax


def plot_weights(
    table: ScoreTable,
    judges: Sequence[str],
    T: float | Sequence[float],
    k: int | Sequence[int],
    *,
    combine: str = "mixture",
    n_points: int = 21,
    missing: str = "min",
    ax=None,
):
    """Error against the weight of the first of two judges, at fixed ``k`` and ``T``."""
    if len(judges) != 2:
        raise ValueError("plot_weights needs exactly two judges")
    ks = [k] if np.isscalar(k) else list(k)
    lam = np.linspace(0.0, 1.0, n_points)
    errs = np.empty((n_points, len(ks)))
    ses = np.empty_like(errs)
    for i, l1 in enumerate(lam):
        w = [l1, 1.0 - l1]
        if l1 == 0.0:
            c = error_curve(table, [judges[1]], [T] if np.isscalar(T) else [T[1]], ks, combine=combine, missing=missing)
        elif l1 == 1.0:
            c = error_curve(table, [judges[0]], [T] if np.isscalar(T) else [T[0]], ks, combine=combine, missing=missing)
        else:
            c = error_curve(table, list(judges), T, ks, weights=w, combine=combine, missing=missing)
        errs[i], ses[i] = c.mean, c.se
    fig, ax = _axes(ax)
    for j, kk in enumerate(ks):
        (line,) = ax.plot(lam, errs[:, j], marker="o", ms=3, label=f"k={kk}")
        ax.fill_between(lam, errs[:, j] - ses[:, j], errs[:, j] + ses[:, j], color=line.get_color(), alpha=0.15, lw=0)
    ax.set_xlabel(f"weight of {judges[0]}  (1 - weight of {judges[1]})")
    ax.set_ylabel(YLABEL)
    ax.set_title(f"{combine} of {judges[0]} and {judges[1]}")
    ax.legend(frameon=False, fontsize=8)
    _clean(ax)
    return fig, ax


def plot_gate(result, ax=None, *, title: str | None = None):
    """Error against cost for every gate setting that :func:`tune_gate` evaluated.

    The cost is the share of tasks escalated (``fallback="escalate"``) or the
    expected number of attempts (``fallback="best"``). Points are coloured by
    the attempt budget ``k``; the line is the frontier of settings that no
    other setting beats on both axes, and the star is the chosen setting.
    """
    esc = result.settings["fallback"] == "escalate"
    x = "no_pass" if esc else "attempts"
    full = max(r["n_questions"] for r in result.table)
    rows = [r for r in result.table if r["n_questions"] == full and np.isfinite(r["error"])]
    fig, ax = _axes(ax)
    pts = ax.scatter([r[x] for r in rows], [r["error"] for r in rows], c=[r["k"] for r in rows], s=9, cmap="viridis",
                     alpha=0.55, lw=0)
    front = result.frontier()
    ax.plot([r[x] for r in front], [r["error"] for r in front], color="0.25", lw=1.3, label="frontier")
    limit = result.settings["max_escalation"] if esc else result.settings["max_attempts"]
    if limit is not None:
        ax.axvline(limit, color="0.5", ls="--", lw=1.0, label="limit")
    b = result.best
    thr = ("inf" if b["threshold"] > 0 else "-inf") if math.isinf(b["threshold"]) else f"{b['threshold']:.3g}"
    ax.scatter([b[x]], [b["error"]], marker="*", s=160, color="C3", zorder=3, label=f"chosen: threshold {thr}, k={b['k']}")
    fig.colorbar(pts, ax=ax).set_label("attempt budget k")
    ax.set_xlabel("share of tasks escalated" if esc else "expected attempts per task")
    ax.set_ylabel("wrong answers shipped" if esc else "error of the returned answer")
    if title:
        ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    _clean(ax)
    return fig, ax
