"""Figure 1: the model.

(a) The pulsed two-cell circulation against the wall at phase 0:
speed and streamlines, the release region and the depth limits.
(b) Net sinking force of Boyle's law against depth for six amounts of
compressible gas, with the full fin thrust and the drag of the peak
current. (c) Speed at which a passive diver sinks through still water.
(d) Lobe area and exchange rate between the cells against the
pulsation frequency (Melnikov theory).
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import theory as th  # noqa: E402
from reef_downcurrent_escape.flow import (streamfunction,  # noqa: E402
                                          velocity_2d)
from reef_downcurrent_escape.io import save_figure, write_csv  # noqa: E402
from reef_downcurrent_escape.params import (PHASE_S, REL_X, REL_Z,  # noqa
                                            RHO, Config)
from reef_downcurrent_escape.plotting import (C, SEA, legend_below,  # noqa
                                              panel_label, style)


def main():
    style()
    cfg = Config()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0),
                            gridspec_kw=dict(hspace=0.75, wspace=0.5))

    # (a) flow at phase 0
    ax = axs[0, 0]
    x = np.linspace(0, 2 * cfg.D, 361)
    z = np.linspace(0, 42, 253)
    X, Z = np.meshgrid(x, z)
    u, w = velocity_2d(cfg, X, Z, 0.0)
    sp = np.hypot(u, w)
    pc = ax.pcolormesh(x, z, sp, cmap=SEA.reversed(), vmin=0,
                       vmax=1.3 * cfg.U0, shading="auto", rasterized=True)
    psi = streamfunction(cfg, X, Z, 0.0)
    lev = np.linspace(-0.95, 0.95, 14) * cfg.U0 * cfg.D / np.pi
    ax.contour(x, z, psi, levels=lev, colors="k", linewidths=0.45)
    ax.axvline(cfg.D, color="w", lw=0.6, ls=":")
    for zz in (cfg.z_safe, cfg.z_max):
        ax.axhline(zz, color=C["red"], lw=0.8, ls="--")
    ax.add_patch(Rectangle((REL_X[0], REL_Z[0]), REL_X[1] - REL_X[0],
                           REL_Z[1] - REL_Z[0], fill=False, ec=C["yellow"],
                           lw=1.0))
    h_a = [Line2D([], [], color="k", lw=0.6, label="streamlines"),
           Line2D([], [], color="grey", lw=0.8, ls=":",
                  label=r"cell boundary $x=D$"),
           Line2D([], [], color=C["red"], lw=0.8, ls="--",
                  label=r"$z_{\rm safe}$, $z_{\max}$"),
           Patch(fc="none", ec=C["yellow"], label="release region"),
           Patch(color="#6b4f3a", label="reef wall")]
    ax.add_patch(Rectangle((-4, 0), 4, 42, color="#6b4f3a", clip_on=False,
                           zorder=3))
    ax.set_xlim(-4, 2 * cfg.D)
    ax.set_ylim(42, 0)
    ax.set_xlabel(r"distance from the wall $x$ (m)")
    ax.set_ylabel(r"depth $z$ (m)")
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"speed $|\mathbf{u}|$ (m s$^{-1}$)")
    legend_below(ax, handles=h_a, y=-0.25, ncol=3)
    panel_label(ax, "a")

    # (b) net sinking force
    ax = axs[0, 1]
    zz = np.linspace(0, 45, 300)
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(PHASE_S)))
    rows = []
    for S, c in zip(PHASE_S, cols):
        B = th.net_sinking_force(zz, S, cfg.z_neutral)
        ax.plot(B, zz, color=c, label=r"$S=%g$ L" % S,
                lw=1.6 if S == cfg.S else 0.9)
        rows += [(S, a, b) for a, b in zip(zz[::10], B[::10])]
    T = cfg.thrust
    Dr = 0.5 * RHO * cfg.CdA * cfg.U0 ** 2
    ax.axvline(T, color="k", lw=0.8, ls="--", label=r"fin thrust $T$")
    ax.axvline(Dr, color=C["blue"], lw=0.8, ls=":",
               label=r"drag at $U_0$")
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_ylim(45, 0)
    ax.set_xlabel(r"net sinking force $B$ (N)")
    ax.set_ylabel(r"depth $z$ (m)")
    legend_below(ax, y=-0.25, ncol=4)
    panel_label(ax, "b")
    write_csv("fig01_buoyancy", ["S_L", "z_m", "B_N"], rows)

    # (c) still-water sinking speed
    ax = axs[1, 0]
    for S, c in zip(PHASE_S, cols):
        B = th.net_sinking_force(zz, S, cfg.z_neutral)
        ws = np.sign(B) * th.terminal_speed(B, cfg.CdA)
        ax.plot(ws, zz, color=c, lw=1.6 if S == cfg.S else 0.9,
                label=r"$S=%g$ L" % S)
    ax.axvline(cfg.V_swim, color="k", lw=0.8, ls="--",
               label=r"$V_{\rm swim}$")
    ax.axvline(cfg.U0, color=C["blue"], lw=0.8, ls=":", label=r"$U_0$")
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_ylim(45, 0)
    ax.set_xlabel(r"still-water sinking speed (m s$^{-1}$)")
    ax.set_ylabel(r"depth $z$ (m)")
    tau = 1 / th.boyle_growth_rate(cfg.z_neutral, cfg.S, cfg.m_eff)
    leg = legend_below(ax, y=-0.25, ncol=4,
                       title=r"Boyle e-folding time at $z_n$: %.1f s" % tau)
    leg.get_title().set_fontsize(6.5)
    panel_label(ax, "c")

    # (d) Melnikov exchange
    ax = axs[1, 1]
    om = np.linspace(0.05, 12, 400)
    mu = th.lobe_area(1.0, om)
    rate = om * mu / (2 * np.pi)
    ax.plot(om, mu, color=C["blue"], label=r"lobe area $\mu/(\epsilon D^2)$")
    ax.plot(om, rate, color=C["red"],
            label=r"exchange rate $\mu/(\epsilon D^2 \hat{T})$")
    o_star = th.optimal_omega()
    ax.axvline(o_star, color=C["red"], lw=0.6, ls=":",
               label=r"fastest exchange $\hat\Omega^*=%.2f$" % o_star)
    ax.axvline(cfg.omega_hat, color="k", lw=0.8, ls="--",
               label=r"baseline $\hat\Omega=%.2f$" % cfg.omega_hat)
    ax.set_xlabel(r"pulsation frequency $\hat\Omega=\omega D/U_0$")
    ax.set_ylabel("per unit pulsation amplitude")
    ax.set_ylim(0, 2.1)
    legend_below(ax, y=-0.25, ncol=2)
    panel_label(ax, "d")
    write_csv("fig01_melnikov", ["omega_hat", "lobe_area", "rate"],
              zip(om[::5], mu[::5], rate[::5]))

    save_figure(fig, "fig01_model")
    plt.close(fig)


if __name__ == "__main__":
    main()
