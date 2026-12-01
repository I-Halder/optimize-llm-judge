#!/usr/bin/env python
"""Figure at the top of the README: error of the picked answer against the number of samples k.

It uses the synthetic data of ``optimize-llm-judge demo`` (400 questions, 32 answers each, seed 0).
The ``aligned`` judge keeps improving as k grows. The ``hackable`` judge also rewards a surface feature
that wrong answers have more of, so it does best at a small k and gets worse after that.

    python scripts/make_readme_figure.py          # writes docs/figures/error_vs_k.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import optimize_llm_judge as olj  # noqa: E402
from optimize_llm_judge.simulate import synthetic_table  # noqa: E402

STYLE = {
    "font.size": 11.0, "axes.labelsize": 11.0, "axes.titlesize": 11.0, "axes.titlelocation": "left",
    "axes.linewidth": 0.8, "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "savefig.dpi": 200.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
}
COLORS = {"hackable": "#d55e00", "aligned": "#0072b2", "random": "0.45"}
LABELS = {"hackable": "hackable judge", "aligned": "aligned judge"}


def make_figure(png: Path, seed: int = 0):
    plt.rcParams.update(STYLE)
    table = synthetic_table(n_questions=400, n_answers=32, seed=seed)  # the data of `optimize-llm-judge demo`
    k = np.arange(1, table.K + 1)
    x = np.log(k)
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    random_pick = olj.random_curve(table)  # picking at random: the same error for every k
    ax.plot(x, random_pick.mean, ls="--", lw=1.1, color=COLORS["random"], zorder=1)
    ax.text(x[-1] + 0.08, random_pick.mean[-1], "random pick", color=COLORS["random"], fontsize=10, va="center")
    curves = {}
    for judge in ("aligned", "hackable"):
        c = olj.error_curve(table, judge, T=0)  # T = 0: the judge picks its top-scored answer
        curves[judge] = c
        band = 1.96 * c.se
        ax.fill_between(x, c.mean - band, c.mean + band, color=COLORS[judge], alpha=0.18, lw=0, zorder=2)
        ax.plot(x, c.mean, color=COLORS[judge], lw=2.0, zorder=3)
        ax.text(x[-1] + 0.08, c.mean[-1], LABELS[judge], color=COLORS[judge], fontsize=10, va="center")
    best = curves["hackable"].best()
    bx, by = np.log(best["k"]), best["error"]
    ax.plot([bx], [by], "o", ms=6.5, color=COLORS["hackable"], mec="white", mew=1.2, zorder=4)
    ax.annotate(f"best: k = {best['k']}", xy=(bx, by), xytext=(bx + 0.55, by - 0.10), fontsize=10,
                color=COLORS["hackable"], va="center",
                arrowprops={"arrowstyle": "-", "lw": 0.9, "color": COLORS["hackable"], "shrinkA": 2, "shrinkB": 5})
    ax.set_xlabel(r"$\log k$  ($k$ = answers sampled per question)")
    ax.set_ylabel("error of the picked answer")
    ax.set_xticks(range(int(np.floor(x[-1])) + 1))
    ax.set_xlim(-0.12, x[-1] + 0.1)
    ax.set_ylim(0.0, 0.8)
    ax.set_title("More samples help a good judge but hurt one that can be fooled")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    return fig, curves, random_pick


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--png", type=Path, default=Path("docs/figures/error_vs_k.png"))
    a = ap.parse_args(argv)
    make_figure(a.png)
    print(f"wrote {a.png}")


if __name__ == "__main__":
    main()
