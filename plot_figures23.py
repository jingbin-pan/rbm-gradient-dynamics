"""Figures 2 and 3 of the paper: the loss at every step of coordinate natural gradient descent.

  python plot_figures23.py [output folder]            (default: figures/)

Reads results/cngd_results.json and writes figure2.pdf/.png and figure3.pdf/.png.
  Figure 2   the 9 x 9 lattice; rows N = 1000, 2000, 4000; columns beta = 0.22, 0.44, 0.66
  Figure 3   N = 2000; rows m = 49, 100, 144 (L = 7, 10, 12); columns beta = 0.22, 0.44, 0.66
In every panel the x-axis is t / k, with one curve for each n = k^3: the average of Loss(theta^(t)) over the 5 runs
at every step t = 0, ..., T = 3k, with markers at the multiples of k / 2. The y-axis is logarithmic and shared by
the nine panels of a figure.

Also prints the average loss at t = 0 and at t = T for every curve. A figure is drawn only if each of its curves has
exactly 5 complete runs.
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
MARKERS = ["o", "s", "^", "D", "v"]                                            # one per value of k


def beta(mu):
    """The inverse temperature beta = 2 mu, as text."""
    return f"{2 * mu:g}"


# rows: the values of the row parameter; cell: the key "L|mu|k|N" of a curve in the merged results
FIGURES = [
    dict(name="figure2", rows=cf.NS_FIG2, cell=lambda N, mu, k: f"{cf.L_FIG2}|{mu}|{k}|{N}",
         title=lambda N, mu: f"$N = {N}$,  $\\beta = {beta(mu)}$", label=lambda N: f"N = {N}"),
    dict(name="figure3", rows=cf.LS_FIG3, cell=lambda L, mu, k: f"{L}|{mu}|{k}|{cf.N_FIG3}",
         title=lambda L, mu: f"$m = {L * L}$,  $\\beta = {beta(mu)}$", label=lambda L: f"L = {L:2d} (m = {L * L:3d})"),
]


def complete_runs(results, spec, row, mu, k):
    """The runs of a curve that have all T + 1 = 3k + 1 steps, each as the list of its per-step records."""
    runs = results.get(spec["cell"](row, mu, k), {}).get("hist", [])
    return [h for h in runs if len(h) == cf.S_PARAM * k + 1]


def draw(spec, results):
    rows, ks, name = spec["rows"], cf.KS, spec["name"]
    missing = [f"  {spec['label'](row)}, mu = {mu}, n = {k ** 3}: {len(complete_runs(results, spec, row, mu, k))} "
               f"complete runs of {cf.TRIALS_CNGD}"
               for row in rows for mu in cf.MUS_CNGD for k in ks
               if len(complete_runs(results, spec, row, mu, k)) != cf.TRIALS_CNGD]
    if missing:
        print(f"{name}: not drawn, {len(missing)} curves do not have their {cf.TRIALS_CNGD} complete runs:")
        print("\n".join(missing))
        return False
    colors = [plt.cm.viridis(x) for x in np.linspace(0.88, 0.02, 5)][:len(ks)]            # light to dark with n
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.6), sharex=True, sharey=True)
    lo, hi, table = np.inf, -np.inf, {}
    for i, row in enumerate(rows):
        for j, mu in enumerate(cf.MUS_CNGD):
            ax = axes[i, j]
            for ci, k in enumerate(ks):
                T = cf.S_PARAM * k
                runs = complete_runs(results, spec, row, mu, k)
                vals = np.array([[r["Lc"] for r in h] for h in runs])                     # runs x (T + 1)
                x = np.arange(T + 1) / k
                pts = np.arange(0, T + 1, k // 2)
                g = vals.mean(0)                                                          # average over the runs
                ax.plot(x, g, color=colors[ci], lw=1.0, zorder=2)
                ax.plot(x[pts], g[pts], color=colors[ci], ls="none", marker=MARKERS[ci], ms=3.2, zorder=3)
                lo, hi = min(lo, g.min()), max(hi, g.max())
                table[row, mu, k] = (g[0], g[-1])
            ax.set_yscale("log")
            ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
            ax.set_xticklabels(["0", "", "1", "", "2", "", "3"])
            ax.set_title(spec["title"](row, mu), pad=3)
            if i == 2:
                ax.set_xlabel("$t / k$")
            if j == 0:
                ax.set_ylabel("$\\mathrm{Loss}(\\theta^{(t)})$")
    for ax in axes.flat:
        ax.set_ylim(lo / 1.5, hi * 1.5)
    handles = [Line2D([], [], color=colors[ci], marker=MARKERS[ci], ms=3.2, lw=1.0, label=f"$n = {k ** 3}$ ($k = {k}$)")
               for ci, k in enumerate(ks)]
    fig.legend(handles=handles, loc="lower center", ncol=len(ks), bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.8, w_pad=0.6)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=260)
    plt.close(fig)
    print(f"{name}: average of the loss over the {cf.TRIALS_CNGD} runs, at t = 0 -> at t = T")
    for row in rows:
        for mu in cf.MUS_CNGD:
            print(f"  {spec['label'](row)}, beta = {beta(mu)}:  "
                  + "   ".join(f"n = {k ** 3}: {table[row, mu, k][0]:.3g} -> {table[row, mu, k][1]:.3g}" for k in ks))
    return True


def main():
    with open(os.path.join(cf.RDIR, "cngd_results.json")) as f:
        results = json.load(f)                          # key "L|mu|k|N" -> {"hist": [records of every run], ...}
    plt.rcParams.update(STYLE)
    os.makedirs(OUT, exist_ok=True)
    drawn = [draw(spec, results) for spec in FIGURES]
    if any(drawn):
        print("written to", os.path.abspath(OUT))
    if not all(drawn):
        sys.exit(1)


if __name__ == "__main__":
    main()
