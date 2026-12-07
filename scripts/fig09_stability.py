"""Figure 9: linear stability of delayed buoyancy control.

(a) Stability chart at the baseline delay (3 s): decay rate of the
slowest mode over the scaled gains P (depth) and D (vertical speed),
with the D-subdivision boundaries and the gains of fastest decay; the
axis D = 0 is the speed-only law of strategy S2. (b) Whole stable
regions at four delays, on log axes. (c) Area of the stable region against the
delay, from the D-subdivision boundary and from the spectral charts,
with the critical delay 2^(1/2) T_B. (d) Fastest attainable decay rate
of the PD law, and the best that proportional-only control (D = 0)
achieves with three levels of linear damping g. (e) Growth rates from
semi-discretization and from direct integration against spectral
collocation, for 120 random gains at three delays.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.plotting import (C, legend_below,  # noqa: E402
                                              panel_label, style)

TAU_COLORS = [C["sky"], C["blue"], C["orange"], C["red"]]


def stable_arc(P, D):
    """Part of the Hopf curve that bounds the stable region."""
    k = np.argmax((P < 1) & (np.arange(P.size) > 5))
    return P[:k + 1], D[:k + 1]


def main():
    style()
    st = load_cache("stability")
    Ps, Ds, taus = st["Ps"], st["Ds"], st["taus"]
    om = float(st["omega_B"])
    tau_c = float(st["tau_c"])
    fig = plt.figure(figsize=(7.2, 9.2))
    gs = fig.add_gridspec(3, 2, hspace=0.9, wspace=0.55)

    # (a) chart at 3 s
    ax = fig.add_subplot(gs[0, 0])
    i3 = int(np.argmin(np.abs(taus - 3.0)))
    ch = st["chart_%d" % i3]
    lim = np.nanmax(np.abs(np.clip(ch, -0.2, 0.2)))
    pc = ax.pcolormesh(Ps, Ds, np.clip(ch, -0.2, 0.2), cmap="RdBu_r",
                       norm=TwoSlopeNorm(0.0, -lim, lim), shading="auto",
                       rasterized=True)
    ax.contour(Ps, Ds, ch, levels=[0.0], colors="k", linewidths=0.8)
    best = st["best"]
    j3 = int(np.argmin(np.abs(st["t_area"] - 3.0)))
    ax.plot(best[j3, 0], best[j3, 1], "*", color=C["yellow"], mec="k",
            ms=9, mew=0.6, zorder=5)
    ax.axhline(0.0, color=C["purple"], lw=3, clip_on=False, zorder=6)
    ax.set_xlim(Ps[0], Ps[-1])
    ax.set_ylim(Ds[0], Ds[-1])
    ax.set_xlabel(r"depth gain $P=\beta K_p/\kappa$")
    ax.set_ylabel(r"speed gain $D=\beta K_d\omega_B/\kappa$")
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"growth rate of slowest mode (s$^{-1}$)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    handles = [Line2D([], [], color="k", lw=0.8,
                      label="stability boundary"),
               Line2D([], [], color=C["yellow"], marker="*", mec="k",
                      ls="", ms=8, label="fastest decay, %.3f s$^{-1}$"
                      % best[j3, 2]),
               Line2D([], [], color=C["purple"], lw=2.5,
                      label="speed-only law of S2 ($D=0$)")]
    legend_below(ax, handles=handles, y=-0.27, ncol=1, fontsize=6,
                 title=r"delay $\tau=3$ s; blue stable, red unstable")
    panel_label(ax, "a")

    # (b) boundaries at four delays (log axes so that all fit)
    ax = fig.add_subplot(gs[0, 1])
    rows = []
    for i, tau in enumerate(taus):
        P, D = stable_arc(st["bP_%d" % i], st["bD_%d" % i])
        Pc = np.r_[P, 1.0, P[0]]
        Dc = np.r_[D, D[-1], D[0]]
        ax.fill(Pc, Dc, color=TAU_COLORS[i], alpha=0.15, lw=0)
        ax.plot(Pc, Dc, color=TAU_COLORS[i], lw=1.2,
                label=r"$\tau=%g$ s" % tau)
        rows += [(tau, p, d) for p, d in zip(P[::200], D[::200])]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 50)
    ax.set_ylim(0.08, 20)
    ax.set_xlabel(r"depth gain $P$")
    ax.set_ylabel(r"speed gain $D$")
    legend_below(ax, y=-0.27, ncol=4, fontsize=6,
                 title="whole stable regions (D-subdivision)")
    panel_label(ax, "b")
    write_csv("fig09_boundaries", ["tau_s", "P", "D"], rows)

    # (c) stable area against the delay
    ax = fig.add_subplot(gs[1, 0])
    t = st["t_area"]
    ax.plot(t, st["area_poly"], "-", color=C["blue"], lw=1.2,
            label="D-subdivision boundary")
    ax.plot(t, st["area_grid"], "o", color=C["orange"], ms=3, mfc="w",
            label="spectral charts (81 x 81 grid)")
    ax.set_ylim(0, 12.5)
    ax.axvline(tau_c, color="k", ls=":", lw=0.8,
               label=r"$\tau_c=\sqrt{2}\,T_B=%.1f$ s" % tau_c)
    ax.axvline(3.0, color="grey", ls="--", lw=0.6,
               label="baseline delay")
    ax.set_xlabel(r"delay $\tau$ (s)")
    ax.set_ylabel(r"stable area in $0\leq P, D\leq 4$")
    ax.set_xlim(0, 12)
    legend_below(ax, y=-0.27, ncol=2, fontsize=6)
    panel_label(ax, "c")
    write_csv("fig09_area", ["tau_s", "area_boundary", "area_grid",
                             "P_best", "D_best", "rate_best_per_s",
                             "Kp_best_L_per_m", "Kd_best_L_per_mps"],
              np.column_stack([t, st["area_poly"], st["area_grid"],
                               best]))

    # (d) best decay and proportional-only control
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(t, best[:, 2], "-", color=C["blue"], lw=1.4,
            label="best PD law")
    for k, (g, ls) in enumerate(zip(st["p_only_g"], (":", "--", "-."))):
        ax.plot(t, st["p_only"][k], ls=ls, color=C["purple"], lw=1.1,
                label=r"best speed-only law, $g=%g$" % g)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(tau_c, color="k", ls=":", lw=0.8)
    ax.axhline(om, color=C["red"], lw=0.8, ls=(0, (1, 1)),
               label=r"no control, $\omega_B=%.3f$ s$^{-1}$" % om)
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.45, 0.2)
    ax.set_xlabel(r"delay $\tau$ (s)")
    ax.set_ylabel(r"growth rate of slowest mode (s$^{-1}$)")
    legend_below(ax, y=-0.27, ncol=2, fontsize=6)
    panel_label(ax, "d")
    write_csv("fig09_p_only", ["tau_s"] + ["rate_g%g" % g for g in
                                           st["p_only_g"]],
              np.column_stack([t, st["p_only"].T]))

    # (e) solver agreement
    ax = fig.add_subplot(gs[2, 0])
    sv = st["solvers"]
    ax.plot([-0.2, 0.15], [-0.2, 0.15], "k:", lw=0.7, label="1:1")
    e_sd = np.abs(sv[:, 4] - sv[:, 3]).max()
    e_di = np.abs(sv[:, 5] - sv[:, 3]).max()
    ax.plot(sv[:, 3], sv[:, 5], "s", ms=5, mfc="w", color=C["orange"],
            label="direct integration, max diff. %.1e s$^{-1}$" % e_di)
    ax.plot(sv[:, 3], sv[:, 4], "o", ms=2, color=C["blue"],
            label="semi-discretization, max diff. %.1e s$^{-1}$" % e_sd)
    ax.set_xlabel(r"spectral collocation (s$^{-1}$)")
    ax.set_ylabel(r"growth rate (s$^{-1}$)")
    legend_below(ax, y=-0.27, ncol=1, fontsize=6,
                 title="%d random gains at $\\tau$ = 1, 3, 9 s" % len(sv))
    panel_label(ax, "e")
    write_csv("fig09_solvers", ["tau_s", "P", "D", "spectral",
                                "semi_discretization", "direct",
                                "residual"], sv)

    # (f) spectral convergence
    ax = fig.add_subplot(gs[2, 1])
    err = np.maximum(st["conv_err"], 1e-16)
    ax.semilogy(st["conv_N"], err, "o-", color=C["blue"], ms=3,
                label="spectral collocation")
    ax.set_xlabel("collocation points $N$")
    ax.set_ylabel("error of rightmost root (scaled)")
    legend_below(ax, y=-0.27, ncol=1, fontsize=6,
                 title=r"$P=1.5$, $D=1$, $\tau=3$ s")
    panel_label(ax, "f")
    write_csv("fig09_convergence", ["N", "error"],
              np.column_stack([st["conv_N"], st["conv_err"]]))

    save_figure(fig, "fig09_stability")
    plt.close(fig)


if __name__ == "__main__":
    main()
