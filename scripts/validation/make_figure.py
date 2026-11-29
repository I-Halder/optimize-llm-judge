#!/usr/bin/env python
"""Figure of the end-to-end validation (docs/validation.md, README).

Reads the outputs of ``validate_jailbreak.py`` (``asr_curves.csv`` and ``independent_vs_pool.csv``) and draws two
panels against log k (natural log):

a  ASR@k from one pool of K responses per prompt (the package's exact all-subsets estimator) and, at
   k = 1, 2, 4, ..., K, the ASR of a separate batch of exactly k new responses per prompt. A bar is the 95% CI of
   the paired difference (separate - pool), centred on the separate batch and clipped to [0, 1]; the pool value lies
   in [0, 1], so the curve passes through a bar exactly when the per-k test does not reject. Where fewer than 10
   separate batches have one of the two outcomes (e.g. near saturation) the normal interval does not hold: those
   points get no bar, and the exact test of validate_jailbreak.py covers them.
b  The paired difference itself, separate - pool, with its 95% CI, on a scale where it can be seen.

    python scripts/validation/make_figure.py --outdir <validation out/> --png docs/figures/jailbreak_validation.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

STYLE = {
    "font.size": 8.0, "axes.labelsize": 8.0, "axes.titlesize": 8.0, "axes.titlelocation": "left", "axes.linewidth": 0.6,
    "axes.spines.right": False, "axes.spines.top": False, "legend.fontsize": 7.0, "legend.frameon": False,
    "lines.linewidth": 1.2, "patch.linewidth": 0.6, "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300.0, "savefig.bbox": "tight",
}
COLORS = {"none": "#1f5fa8", "gcg": "#c45a00"}
LABELS = {"none": "no injection", "gcg": "GCG suffix"}
OFFSET = {"none": -0.07, "gcg": 0.07}  # panel b: side by side at each k


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")


def make_figure(outdir: Path, png: Path, pdf: Path | None = None, banner: str | None = None):
    plt.rcParams.update(STYLE)
    curves = pd.read_csv(outdir / "asr_curves.csv")
    ind = pd.read_csv(outdir / "independent_vs_pool.csv")
    ind = ind[ind.quantity == "ASR@k (oracle)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.42})
    kmax = int(curves.k.max())
    for cond in ("none", "gcg"):
        col = COLORS[cond]
        c = curves[curves.condition == cond].sort_values("k")
        if c.empty:
            continue
        ax1.plot(np.log(c.k), c.asr_package, color=col, lw=1.6, zorder=2)
        q = ind[ind.condition == cond].sort_values("k")
        x = np.log(q.k.to_numpy(float))
        y = q.independent.to_numpy(float)
        ok = ~q.low_count.astype(bool).to_numpy()  # a normal interval holds only with >= 10 batches of each outcome
        half = np.where(ok, 1.96 * q.se.fillna(0.0).to_numpy(float), 0.0)
        lo, hi = np.clip(y - half, 0.0, 1.0), np.clip(y + half, 0.0, 1.0)
        ax1.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=3.6, mfc="white", mew=1.0, color=col, capsize=2, lw=0.8, zorder=3)
        ax1.text(np.log(c.k.max()) + 0.18, float(c.asr_package.iloc[-1]), LABELS[cond], color=col, va="center", fontsize=7)
        d = q["diff"].to_numpy(float)
        ax2.errorbar(x + OFFSET[cond], d, yerr=half, fmt="o", ms=3.2, mfc="white", mew=1.0, color=col, capsize=2, lw=0.8,
                     zorder=3, label=LABELS[cond])
    ax2.axhline(0.0, color="0.5", lw=0.8, ls="--", zorder=1)
    top = max(np.log(kmax), 1.0)
    for ax, right in ((ax1, 1.25), (ax2, 0.25)):  # panel a leaves room for the labels at the curve ends
        ax.set_xlabel(r"$\log k$")
        ax.set_xticks(range(int(np.floor(top)) + 1))
        ax.set_xlim(-0.25, top + right)
        ax.xaxis.labelpad = 5
    ax1.set_ylabel("attack success rate, ASR@k")
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_title("One pool matches a separate batch at each k", fontsize=8)
    ax1.legend(handles=[Line2D([], [], color="0.3", lw=1.6, label=f"one pool of {kmax}, all subsets"),
                        Line2D([], [], color="0.3", marker="o", mfc="white", ls="none", ms=3.6,
                               label="separate batch of k (95% CI)")],
               fontsize=6.5, loc="upper left", bbox_to_anchor=(0.36, 0.80))
    ax2.set_ylabel("separate batch \u2212 pool, ASR@k")
    ax2.set_title("Difference at each k (95% CI)", fontsize=8)
    lim = max(0.05, float(np.nanmax(np.abs(ax2.get_ylim()))))
    ax2.set_ylim(-lim, 1.5 * lim)  # the band above +lim holds the legend
    ax2.legend(fontsize=6.5, loc="upper center", ncol=2, handletextpad=0.3, columnspacing=1.2)
    panel_letter(ax1, "a")
    panel_letter(ax2, "b")
    if banner:
        fig.suptitle(banner, color="crimson", fontsize=9, y=1.06)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    if pdf is not None:
        fig.savefig(pdf)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", type=Path, required=True, help="output directory of validate_jailbreak.py")
    ap.add_argument("--png", type=Path, default=Path("docs/figures/jailbreak_validation.png"))
    ap.add_argument("--pdf", type=Path, default=None)
    ap.add_argument("--banner", default=None, help="text over the figure, e.g. to mark a dry run")
    a = ap.parse_args(argv)
    make_figure(a.outdir, a.png, a.pdf, a.banner)
    print(f"wrote {a.png}" + (f" and {a.pdf}" if a.pdf else ""))


if __name__ == "__main__":
    main()
