"""Figure 1 of the paper: the loss after one step of gradient descent against the number of samples N.

  python plot_figure1.py [output folder]            (default: figures/)

Reads results/onestep_results.json and writes figure1.pdf and figure1.png. One panel for each (m, beta): rows
m = 50, 100, 200, columns beta = 0.6, 1, 2. One curve for each n; every point is the average of Loss(theta^(1)) over
the 20 runs. Both axes are logarithmic and shared by all panels.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config as cf

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(cf.HERE, "figures")
STYLE = {
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "lines.linewidth": 1.0, "lines.markersize": 3.0,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "errorbar.capsize": 1.5,
    "mathtext.fontset": "dejavusans",
}
MARKERS = ["o", "s", "^", "D", "v", "P"]                                       # one per value of n
N_LIST = cf.NS_SHOWN                                                           # sample sizes 400, 800, ..., 204800


def main():
    with open(os.path.join(cf.RDIR, "onestep_results.json")) as f:
        results = json.load(f)                          # key "m|mu|n|N" -> {"Lc": [loss of every run], ...}
    plt.rcParams.update(STYLE)
    colors = [plt.cm.viridis(x) for x in np.linspace(0.88, 0.02, len(cf.NS_HIDDEN))]      # light to dark with n
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.6), sharex=True, sharey=True)
    lo, hi = np.inf, -np.inf
    for i, m in enumerate(cf.MS):
        for j, mu in enumerate(cf.MUS_ONESTEP):
            ax = axes[i, j]
            for ci, n in enumerate(cf.NS_HIDDEN):
                vals = np.array([results[f"{m}|{mu}|{n}|{N}"]["Lc"] for N in N_LIST])     # sample sizes x runs
                mean = vals.mean(1)                                                      # average over the runs
                ax.plot(N_LIST, mean, color=colors[ci], marker=MARKERS[ci], ms=2.8, lw=1.0, label=f"$n = {n}$")
                lo, hi = min(lo, mean.min()), max(hi, mean.max())
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(f"$m = {m}$,  $\\beta = {2 * mu:g}$", pad=3)                     # beta = 2 mu
            ax.set_xticks(N_LIST)
            ax.set_xticklabels([str(N) for N in N_LIST], rotation=45, ha="right", rotation_mode="anchor", fontsize=5.5)
            ax.tick_params(axis="x", which="minor", bottom=False)
            if i == 2:
                ax.set_xlabel("$N$")
            if j == 0:
                ax.set_ylabel("$\\mathrm{Loss}(\\theta^{(1)})$")
    for ax in axes.flat:
        ax.set_ylim(lo / 2.0, hi * 2.0)
    handles = [Line2D([], [], color=colors[ci], marker=MARKERS[ci], ms=3, lw=1.0, label=f"$n = {n}$")
               for ci, n in enumerate(cf.NS_HIDDEN)]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.8, w_pad=0.6)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "figure1.pdf"))
    fig.savefig(os.path.join(OUT, "figure1.png"), dpi=260)
    plt.close(fig)
    print("written:", os.path.join(OUT, "figure1.pdf"), "and .png")


if __name__ == "__main__":
    main()
