"""Figure 2: transport structure of the water.

(a) Forward finite-time Lyapunov exponent (FTLE) at phase 0 with the
stable manifold of the surface trajectory. (b) Backward FTLE with the
unstable manifold of the bottom trajectory. (c) Both manifolds near the
cell boundary, their primary intersection points and the lobe between
them. (d) Fraction of water parcels still in the wall cell against
time.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import theory as th  # noqa: E402
from reef_downcurrent_escape.diagnostics import survival  # noqa: E402
from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import Config  # noqa: E402
from reef_downcurrent_escape.plotting import (C, FTLE_CMAP,  # noqa: E402
                                              legend_below, panel_label,
                                              style)


def main():
    style()
    cfg = Config()
    f = load_cache("flow")
    x, z = f["x"], f["z"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8),
                            gridspec_kw=dict(hspace=0.62, wspace=0.42))
    vmax = np.percentile(np.r_[f["ftle_fw_0"].ravel(),
                               f["ftle_bw_0"].ravel()], 99.5)
    for ax, key, man, col, lab, name in (
            (axs[0, 0], "ftle_fw_0", ("sx_0", "sz_0"), C["red"], "a",
             ("forward FTLE", "stable manifold (surface)")),
            (axs[0, 1], "ftle_bw_0", ("ux_0", "uz_0"), C["green"], "b",
             ("backward FTLE", "unstable manifold (bottom)"))):
        pc = ax.pcolormesh(x, z, f[key], cmap=FTLE_CMAP, vmin=0, vmax=vmax,
                           shading="auto", rasterized=True)
        ax.plot(f[man[0]], f[man[1]], color=col, lw=0.6, label=name[1])
        ax.set_xlim(0, 2 * cfg.D)
        ax.set_ylim(cfg.D, 0)
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"depth $z$ (m)")
        cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05)
        cb.set_label(name[0] + r" $\sigma$ (s$^{-1}$)")
        legend_below(ax, y=-0.22, ncol=1)
        panel_label(ax, lab)

    ax = axs[1, 0]
    ax.plot(f["sx_0"], f["sz_0"], color=C["red"], lw=0.8,
            label="stable (surface)")
    ax.plot(f["ux_0"], f["uz_0"], color=C["green"], lw=0.8,
            label="unstable (bottom)")
    if "lobe_x_0" in f:
        ax.fill(f["lobe_x_0"], f["lobe_z_0"], color=C["orange"],
                alpha=0.45, lw=0, label="lobe")
    p = f["pips_0"]
    ax.plot(p[:, 2], p[:, 3], "o", ms=3.5, mfc="w", mec="k", mew=0.7,
            label="primary pips")
    ax.set_xlim(cfg.D - 9, cfg.D + 9)
    ax.set_ylim(cfg.D, 0)
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"depth $z$ (m)")
    mu = th.lobe_area(cfg.eps, cfg.omega_hat, cfg.D)
    num = f["area_num"][np.argmin(np.abs(f["eps"] - cfg.eps))]
    leg = legend_below(ax, y=-0.22, ncol=2, title=r"lobe area %.1f m$^2$ "
                       r"(Melnikov %.1f m$^2$)" % (num, mu))
    leg.get_title().set_fontsize(6.5)
    panel_label(ax, "c")

    ax = axs[1, 1]
    t = f["t_out"]
    tg = np.geomspace(0.25 * cfg.period, float(f["t_end"]), 300)
    P = survival(t, tg)
    ax.loglog(tg / cfg.period, P, color="k", label="water parcels")
    ref = (tg >= 3 * cfg.period) & (tg <= 30 * cfg.period)
    i0 = np.where(ref)[0][0]
    ax.loglog(tg[ref] / cfg.period, 1.6 * P[i0] * (tg[ref] / tg[i0]) ** -1,
              color=C["red"], ls="--", label=r"slope $-1$ (guide)")
    trapped = np.isinf(t).mean()
    ax.set_xlabel(r"time / pulsation period $T$")
    ax.set_ylabel("fraction still in the wall cell")
    leg = legend_below(ax, y=-0.22, ncol=2,
                       title="%.1f%% still inside after %d periods"
                       % (100 * trapped,
                          round(float(f["t_end"]) / cfg.period)))
    leg.get_title().set_fontsize(6.5)
    panel_label(ax, "d")
    write_csv("fig02_residence", ["t_s", "fraction"],
              zip(tg[::4], P[::4]))

    save_figure(fig, "fig02_flow")
    plt.close(fig)


if __name__ == "__main__":
    main()
