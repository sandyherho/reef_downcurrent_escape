"""Figure 5: two exits of opposite character.

(a) Probability that a diver swimming along the wall (S3) escapes in
the full model, against its race number Pi from the reduced model, for
all releases of the swimmer-number and gas sweep; with and without the
drag coupling of swimming and sinking. (b) Escape probability of each
(Phi, S) cell: full model against the fraction of releases with
Pi < 1. (c) Fraction of release points whose outcome changes under a
shift delta, for the vertical-feedback strategies (S1, S2) and the
sideways ones (S3, S5). (d) Uncertainty exponent against the time step,
for on/off and smooth control rules.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.diagnostics import wilson  # noqa: E402
from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import GOOD, STRATEGIES  # noqa: E402
from reef_downcurrent_escape.plotting import (C, STRAT_COLORS,  # noqa: E402
                                              STRAT_LABEL, legend_below,
                                              panel_label, style)

EDGES = np.array([0.0, 0.25, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05,
                  1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0])


def binned(Pi, esc):
    """Escape fraction in bins of the race number, with Wilson bounds."""
    rows = []
    zero = Pi == 0
    if zero.any():
        k, m = esc[zero].sum(), zero.sum()
        rows.append((0.0, k / m, *wilson(k, m), m))
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        sel = (Pi > a) & (Pi <= b) & ~zero
        if sel.sum() >= 20:
            k, m = esc[sel].sum(), sel.sum()
            rows.append((np.median(Pi[sel]), k / m, *wilson(k, m), m))
    return np.array(rows)


def main():
    style()
    rc = load_cache("race")
    ph = load_cache("phase")
    rb = load_cache("robustness")
    esc = np.isin(ph["code"][:, :, 3], GOOD)          # (phi, S, n)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2),
                            gridspec_kw=dict(hspace=0.78, wspace=0.36))

    # (a) collapse onto the race number
    ax = axs[0, 0]
    acc = {}
    for key, col, mk, lab in (("Pi", C["blue"], "o", "drag-coupled race"),
                              ("Pi_uncoupled", C["grey"], "s",
                               "uncoupled race")):
        Pi = rc[key].ravel()
        e = esc.ravel()
        acc[key] = np.mean((Pi < 1) == e)
        r = binned(Pi, e)
        err = [r[:, 1] - r[:, 2], r[:, 3] - r[:, 1]]
        ax.errorbar(r[:, 0], r[:, 1], yerr=err, fmt=mk + "-", color=col,
                    ms=3, lw=0.9, capsize=1.5,
                    mfc="w" if key != "Pi" else col,
                    label="%s (rule $\\Pi<1$ right for %.1f%%)"
                    % (lab, 100 * acc[key]))
        write_csv("fig05_collapse_" + key, ["Pi_median", "P_escape",
                                            "lo95", "hi95", "n"], r)
    ax.axvline(1.0, color="k", lw=0.6, ls=":", label=r"$\Pi=1$")
    ax.set_xlim(-0.08, 3.0)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"race number $\Pi=t_{\rm side}/t_{\rm deep}$")
    ax.set_ylabel(r"$P_{\rm escape}$, full model (S3)")
    legend_below(ax, y=-0.25, ncol=1, fontsize=6,
                 title="%d divers, 48 settings of $\\Phi$ and $S$"
                 % esc.size)
    panel_label(ax, "a")

    # (b) cell-wise prediction
    ax = axs[0, 1]
    pred = (rc["Pi"] < 1).mean(axis=-1)
    full = esc.mean(axis=-1)
    predu = (rc["Pi_uncoupled"] < 1).mean(axis=-1)
    ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":", label="1:1")
    ax.plot(predu.ravel(), full.ravel(), "s", ms=3, mfc="w",
            mec=C["grey"], mew=0.7,
            label="uncoupled, max error %.2f" % np.abs(predu - full).max())
    ax.plot(pred.ravel(), full.ravel(), "o", ms=3, color=C["blue"],
            label="drag-coupled, max error %.2f" % np.abs(pred - full).max())
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"fraction with $\Pi<1$, reduced model")
    ax.set_ylabel(r"$P_{\rm escape}$, full model (S3)")
    legend_below(ax, y=-0.25, ncol=1, fontsize=6,
                 title=r"one point per setting of $\Phi$ and $S$")
    panel_label(ax, "b")
    write_csv("fig05_cells", ["phi", "S_L", "P_full", "P_reduced",
                              "P_reduced_uncoupled"],
              [(a, b, full[i, j], pred[i, j], predu[i, j])
               for i, a in enumerate(rc["phis"])
               for j, b in enumerate(rc["Ss"])])

    # (c) uncertainty fraction at the production step, on/off rules
    ax = axs[1, 0]
    d = rb["deltas"]
    i0 = int(np.argmin(np.abs(rb["dts"] - 0.1)))
    rows = []
    for s in rb["strategies"]:
        f = rb["f_%d_%d_0" % (s, i0)]
        a = float(rb["alpha_%d_%d_0" % (s, i0)])
        ok = f > 0
        ax.loglog(d[ok], f[ok], "o-", color=STRAT_COLORS[int(s)], ms=3,
                  label=r"%s, $\alpha=%.2f$" % (STRAT_LABEL[int(s)], a))
        rows += [(STRATEGIES[int(s)][0], dd, ff) for dd, ff in zip(d, f)]
    ax.loglog(d, 0.09 * d, "k:", lw=0.7, label=r"slope 1 (smooth boundary)")
    ax.set_xlabel(r"shift of the release point $\delta$ (m)")
    ax.set_ylabel(r"uncertain fraction $f(\delta)$")
    legend_below(ax, y=-0.25, ncol=2, fontsize=6)
    panel_label(ax, "c")
    write_csv("fig05_uncertainty", ["strategy", "delta_m", "fraction"],
              rows)

    # (d) exponent against the time step and controller
    ax = axs[1, 1]
    dts = rb["dts"]
    rows = []
    for s in rb["strategies"]:
        s = int(s)
        for j, ls, mk in ((0, "-", "o"), (1, "--", "s")):
            al = [float(rb["alpha_%d_%d_%d" % (s, i, j)])
                  for i in range(len(dts))]
            ax.semilogx(dts, al, ls=ls, marker=mk, ms=3,
                        color=STRAT_COLORS[s], mfc="w" if j else None)
            rows += [(STRATEGIES[s][0], j, dt, a) for dt, a in zip(dts, al)]
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_ylim(0.2, 1.3)
    ax.set_xticks(dts)
    ax.set_xticklabels(["%g" % v for v in dts])
    ax.minorticks_off()
    ax.set_xlabel(r"time step $\Delta t$ (s)")
    ax.set_ylabel(r"uncertainty exponent $\alpha$")
    handles = [Line2D([], [], color=STRAT_COLORS[int(s)], lw=1.2,
                      label=STRAT_LABEL[int(s)]) for s in rb["strategies"]]
    handles += [Line2D([], [], color="k", ls="-", marker="o", ms=3,
                       label="on/off rules"),
                Line2D([], [], color="k", ls="--", marker="s", ms=3,
                       mfc="w", label="smooth rules")]
    legend_below(ax, handles=handles, y=-0.25, ncol=2, fontsize=6)
    panel_label(ax, "d")
    write_csv("fig05_alpha", ["strategy", "smooth", "dt_s", "alpha"], rows)

    save_figure(fig, "fig05_two_exits")
    plt.close(fig)


if __name__ == "__main__":
    main()
