"""Figure 10: delayed buoyancy control in the nonlinear model.

(a) Growth rates of small departures from the neutral depth in the full
diver model (still water, PD compensator law) against linear theory.
(b) Porpoising beyond the Hopf boundary at the baseline delay: depth
amplitude of the limit cycle in the full model against harmonic balance
of quadratic drag. (c) Depth after a 0.5 m kick under a stable PD law,
a PD law beyond the Hopf boundary and the threshold rule of strategy S2.
(d) Largest departures from the neutral depth from which each law
returns to rest within the usual limits. (e, f) The PD law in the
downcurrent: escape and strict-escape probabilities of S5 over the
scaled gains, with the linear stability boundary.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import GOOD  # noqa: E402
from reef_downcurrent_escape.plotting import (C, OUT_COLORS,  # noqa: E402
                                              OUT_SHORT, legend_below,
                                              panel_label, style)

TAU_COLORS = {1.0: C["sky"], 3.0: C["blue"], 6.0: C["orange"],
              9.0: C["red"]}


def main():
    style()
    hv = load_cache("hover")
    st = load_cache("stability")
    pm = load_cache("pd_map")
    fig = plt.figure(figsize=(7.2, 9.4))
    gs = fig.add_gridspec(3, 2, hspace=0.95, wspace=0.42)

    # (a) small kicks
    ax = fig.add_subplot(gs[0, 0])
    kr = hv["kick_rates"]
    lo, hi = kr[:, 3:5].min() * 1.1, kr[:, 3:5].max() * 1.1
    ax.plot([lo, hi], [lo, hi], "k:", lw=0.7)
    for tau, col in TAU_COLORS.items():
        sel = kr[:, 0] == tau
        ax.plot(kr[sel, 3], kr[sel, 4], "o", ms=3.5, color=col,
                label=r"$\tau=%g$ s" % tau)
    ax.axhline(0, color="grey", lw=0.4)
    ax.axvline(0, color="grey", lw=0.4)
    ax.set_xlabel(r"linear theory (s$^{-1}$)")
    ax.set_ylabel(r"full model, kick of 0.1 mm (s$^{-1}$)")
    err = np.abs(kr[:, 4] - kr[:, 3])
    legend_below(ax, y=-0.27, ncol=4, fontsize=6,
                 title="growth rate; median difference %.4f s$^{-1}$"
                 % np.median(err))
    panel_label(ax, "a")
    write_csv("fig10_kick_rates", ["tau_s", "P", "D", "linear", "full"],
              kr)

    # (b) porpoising amplitude across the Hopf boundary
    ax = fig.add_subplot(gs[0, 1])
    P = hv["hopf_P"]
    ax.plot(P, hv["amp_hb"], "-", color=C["blue"], lw=1.2,
            label="harmonic balance")
    ax.plot(P, hv["amp_sim"], "o", ms=3.5, mfc="w", color=C["red"],
            label="full model")
    ax.set_xlabel(r"depth gain $P$ (speed gain $D=%.2f$)"
                  % float(hv["hopf_D"]))
    ax.set_ylabel("porpoising amplitude (m)")
    legend_below(ax, y=-0.27, ncol=2, fontsize=6,
                 title=r"$\tau=3$ s, still water")
    panel_label(ax, "b")
    write_csv("fig10_porpoising", ["P", "D", "amp_full_m", "amp_hb_m",
                                   "period_full_s", "period_hb_s"],
              np.column_stack([P, np.full(P.size, float(hv["hopf_D"])),
                               hv["amp_sim"], hv["amp_hb"], hv["per_sim"],
                               hv["per_hb"]]))

    # (c) depth records after a 0.5 m kick
    ax = fig.add_subplot(gs[1, 0])
    t = hv["trace_t"]
    g = hv["trace_gains"]
    rows = []
    for name, col, lab in (
            ("pd_best", C["blue"], "PD, fastest decay ($P=%.2f$, $D=%.2f$)"
             % tuple(g[0])),
            ("pd_hopf", C["orange"], "PD beyond Hopf ($P=%.1f$, $D=%.2f$)"
             % tuple(g[1])),
            ("threshold", C["purple"], "threshold rule of S2")):
        z = hv["trace_z_" + name]
        ax.plot(t, z, color=col, lw=1.1, label=lab)
        rows += [(name, a, b) for a, b in zip(t[::5], z[::5])]
    ax.invert_yaxis()
    ax.set_ylim(60, 8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(r"depth $z$ (m)")
    legend_below(ax, y=-0.27, ncol=1, fontsize=6,
                 title=r"$\tau=3$ s; threshold rule out of gas at "
                 "%.0f s, %.0f m" % (
                     float(hv["trace_texit_threshold"]),
                     np.nanmax(hv["trace_z_threshold"])))
    panel_label(ax, "c")
    write_csv("fig10_traces", ["law", "t_s", "z_m"], rows)

    # (d) recoverable kicks
    ax = fig.add_subplot(gs[1, 1])
    k = hv["kicks"]
    rows = []
    for yy, name, lab in ((1, "pd", "PD law, fastest decay"),
                          (0, "threshold", "threshold rule (S2)")):
        code = hv["kick_code_" + name]
        ok = hv["kick_ok_" + name]
        col = [C["green"] if o else OUT_COLORS[c] for o, c in
               zip(ok, code)]
        ax.scatter(k, np.full(k.size, yy), c=col, s=22, marker="s",
                   edgecolors="k", linewidths=0.3)
        rows += [(name, kk, int(c), int(o)) for kk, c, o in
                 zip(k, code, ok)]
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.6)
    tk = [-6, -3, -1, 0, 1, 3, 10, 24]
    ax.set_xticks(tk)
    ax.set_xticklabels([str(v) for v in tk])
    ax.minorticks_off()
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["threshold", "PD"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("initial departure below neutral depth (m)")
    present = sorted({int(c) for n in ("pd", "threshold")
                      for c, o in zip(hv["kick_code_" + n],
                                      hv["kick_ok_" + n]) if not o})
    handles = [Line2D([], [], marker="s", ls="", color=C["green"],
                      mec="k", mew=0.3, label="back to rest")]
    handles += [Line2D([], [], marker="s", ls="", color=OUT_COLORS[c],
                       mec="k", mew=0.3,
                       label=OUT_SHORT[c] if c else "still moving")
                for c in present]
    legend_below(ax, handles=handles, y=-0.27, ncol=3, fontsize=6,
                 title=r"$\tau=3$ s, still water, 600 s, usual limits")
    panel_label(ax, "d")
    write_csv("fig10_kicks", ["law", "kick_m", "code", "rest"], rows)

    # (e, f) PD law in the downcurrent
    i3 = int(np.argmin(np.abs(st["taus"] - 3.0)))
    bP, bD = st["bP_%d" % i3], st["bD_%d" % i3]
    kk = np.argmax((bP < 1) & (np.arange(bP.size) > 5))
    rows = []
    for j, (key, lab, ref) in enumerate((
            ("esc", r"$P_{\rm escape}$ of S5", None),
            ("strict", r"strict escape of S5", None))):
        ax = fig.add_subplot(gs[2, j])
        if key == "esc":
            Z = pm["P_5"][:, :, list(GOOD)].sum(-1)
            thr = float(pm["P_thr_5"][list(GOOD)].sum())
        else:
            Z = pm["strict_5"]
            thr = float(pm["strict_thr_5"])
        im = ax.pcolormesh(pm["Ps"], pm["Ds"], Z, cmap="viridis",
                           vmin=0, vmax=1 if key == "esc" else
                           max(0.3, Z.max()), shading="nearest")
        ax.plot(bP[:kk + 1], bD[:kk + 1], "w-", lw=1.2)
        ax.plot([1, 1], [bD[0], bD[kk]], "w-", lw=1.2)
        ax.set_xlim(pm["Ps"][0] - 0.25, pm["Ps"][-1] + 0.25)
        ax.set_ylim(pm["Ds"][0] - 0.25, pm["Ds"][-1] + 0.25)
        ax.set_xlabel(r"depth gain $P$")
        ax.set_ylabel(r"speed gain $D$")
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
        cb.ax.tick_params(labelsize=6)
        handles = [Line2D([], [], color="0.6", lw=1.2,
                          label=r"white: linear stability boundary, "
                          r"$\tau=3$ s")]
        legend_below(ax, handles=handles, y=-0.27, ncol=1, fontsize=6,
                     title="%s; threshold rule %.3f" % (lab, thr))
        panel_label(ax, "ef"[j])
        rows += [(key, P_, D_, Z[a, b]) for a, D_ in enumerate(pm["Ds"])
                 for b, P_ in enumerate(pm["Ps"])]
    write_csv("fig10_pd_map", ["quantity", "P", "D", "S5_value"], rows)

    save_figure(fig, "fig10_hover")
    plt.close(fig)


if __name__ == "__main__":
    main()
