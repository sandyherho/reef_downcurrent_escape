"""Figure 12: the realistic sea.

(a) Downflow next to the reef with the log-law boundary layer, as a
fraction of the downflow without it. (b) Vertical velocity of one
realization of the realistic sea at one instant, with the streamlines
of the idealized cells. (c) The pulsation: sinusoid and three
realizations of the irregular pulsing. (d, e) Escape and strict-escape
probabilities of every strategy in the idealized sea and with each
realistic layer. (f) Race rule computed from the idealized mean flow
against escapes of S3 in the realistic sea, for every swimmer number
and gas volume. (g) Share of the outcome uncertainty resolved by the
release position against turbulence intensity. (h) Uncertainty
exponents in calm and turbulent water (pairs of releases in the same
sea state).
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape import flow  # noqa: E402
from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import (GOOD, STRATEGIES,  # noqa: E402
                                            Config)
from reef_downcurrent_escape.plotting import (C, STRAT_COLORS,  # noqa: E402
                                              STRAT_LABEL, legend_below,
                                              panel_label, style)

RUNG_LABEL = {"ideal": "idealized", "wall": "+ reef boundary layer",
              "pulse": "+ irregular pulsing", "turb": "+ turbulence 15%",
              "all": "all three"}
RUNG_COLOR = {"ideal": C["grey"], "wall": C["green"], "pulse": C["yellow"],
              "turb": C["sky"], "all": C["blue"]}


def main():
    style()
    cfg = Config()
    real = cfg.realistic()
    lad = load_cache("ladder")
    rr = load_cache("race_real")
    rc = load_cache("race")
    inf = load_cache("info")
    ta = load_cache("turb_alpha")
    fig = plt.figure(figsize=(7.2, 12.4))
    gs = fig.add_gridspec(4, 2, hspace=0.95, wspace=0.42)

    # (a) near-wall downflow
    ax = fig.add_subplot(gs[0, 0])
    x = np.geomspace(0.05, 8.0, 400)
    t = np.zeros_like(x)
    z = np.full_like(x, 10.0)
    w0 = flow.gradients_2d(real, x, z, t)["w"]
    w1 = flow.realistic_gradients(real.with_(turb_I=0.0, pulse_bw=0.0),
                                  x, z, t, None)["w"]
    ax.semilogx(x, w1 / w0, color=C["blue"], lw=1.4,
                label=r"log law, $z_0=%g$ m, $\delta=%g$ m"
                % (real.bl_z0, real.bl_delta))
    ax.axhline(1.0, color=C["grey"], lw=1.0, ls="--", label="idealized")
    ax.axvline(0.3, color=C["red"], lw=0.8, ls=":",
               label="diver against the reef (0.3 m)")
    ax.set_xlabel("distance from the reef face (m)")
    ax.set_ylabel("downflow / downflow without\nboundary layer")
    ax.set_ylim(0, 1.15)
    legend_below(ax, y=-0.27, ncol=1, fontsize=6, title="z = 10 m")
    panel_label(ax, "a")
    write_csv("fig12_wall_profile", ["x_m", "ratio"],
              np.column_stack([x, w1 / w0]))

    # (b) one realization of the realistic sea
    ax = fig.add_subplot(gs[0, 1])
    xs = np.linspace(0.05, 2 * cfg.D, 241)
    zs = np.linspace(0.0, 1.3 * cfg.D, 157)
    Xg, Zg = np.meshgrid(xs, zs)
    sea = flow.make_sea(real, 1)
    sea_g = {k: np.broadcast_to(v[0], Xg.shape + v.shape[1:])
             for k, v in sea.items()}
    d = flow.realistic_gradients(real, Xg, Zg, np.full(Xg.shape, 20.0),
                                 sea_g)
    pc = ax.pcolormesh(xs, zs, d["w"], cmap="RdBu_r",
                       norm=TwoSlopeNorm(0, -1.2, 1.2), shading="auto",
                       rasterized=True)
    psi = flow.streamfunction(cfg, Xg, Zg, 20.0)
    ax.contour(xs, zs, psi, levels=np.linspace(-9, 9, 13), colors="k",
               linewidths=0.4)
    ax.set_ylim(zs[-1], 0)
    ax.set_xlabel("distance from the reef (m)")
    ax.set_ylabel("depth (m)")
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"vertical velocity, down $>0$ (m s$^{-1}$)",
                 fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    from matplotlib.lines import Line2D
    legend_below(ax, handles=[Line2D([], [], color="k", lw=0.6,
                                     label="streamlines, idealized")],
                 y=-0.27, ncol=1, fontsize=6,
                 title="realistic sea, one realization, t = 20 s")
    panel_label(ax, "b")

    # (c) pulsation
    ax = fig.add_subplot(gs[1, 0])
    tt = np.linspace(0, 480, 1500)
    a0, _ = flow.pulsation(cfg, tt, None)
    ax.plot(tt, a0, color=C["grey"], lw=1.4, label="sinusoid")
    sea3 = flow.make_sea(real, 3)
    rows = [("sinusoid", tv, av) for tv, av in zip(tt[::10], a0[::10])]
    for i, col in enumerate((C["blue"], C["orange"], C["green"])):
        si = {k: np.broadcast_to(v[i], tt.shape + v.shape[1:])
              for k, v in sea3.items() if k.startswith("p_")}
        ai, _ = flow.pulsation(real, tt, si)
        ax.plot(tt, ai, color=col, lw=0.9,
                label="irregular, realization %d" % (i + 1))
        rows += [("r%d" % (i + 1), tv, av) for tv, av in
                 zip(tt[::10], ai[::10])]
    ax.set_xlabel("time (s)")
    ax.set_ylabel(r"pulsation $a(t)$")
    legend_below(ax, y=-0.27, ncol=2, fontsize=6,
                 title="relative bandwidth %g" % real.pulse_bw)
    panel_label(ax, "c")
    write_csv("fig12_pulsation", ["series", "t_s", "a"], rows)

    # (d, e) realism ladder
    rungs = [str(r) for r in lad["rungs"]]
    strat = list(STRATEGIES)
    width = 0.16
    rows = []
    for j, (key, lab) in enumerate((("P", r"$P_{\rm escape}$"),
                                    ("strict", "strict escape"))):
        ax = fig.add_subplot(gs[1 + j, 1] if j == 0 else gs[2, 0])
        for k, rg in enumerate(rungs):
            vals = []
            for s in strat:
                if key == "P":
                    v = float(lad["P_%s_%d" % (rg, s)][list(GOOD)].sum())
                else:
                    v = float(lad["strict_%s_%d" % (rg, s)])
                vals.append(v)
                rows.append((key, rg, STRATEGIES[s][0], v))
            ax.bar(np.arange(len(strat)) + (k - 2) * width, vals, width,
                   color=RUNG_COLOR[rg], label=RUNG_LABEL[rg])
        ax.set_xticks(np.arange(len(strat)))
        ax.set_xticklabels([STRATEGIES[s][0] for s in strat])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(lab)
        legend_below(ax, y=-0.2, ncol=3, fontsize=6,
                     title="4000 divers per bar, same releases")
        panel_label(ax, "de"[j])
    write_csv("fig12_ladder", ["quantity", "sea", "strategy", "value"],
              rows)

    # (f) race rule against the realistic sea
    ax = fig.add_subplot(gs[2, 1])
    Pi = rc["Pi"]
    esc = np.isin(rr["code"], GOOD)
    pred = (Pi < 1).mean(-1).ravel()
    full = esc.mean(-1).ravel()
    acc = ((Pi < 1) == esc).mean()
    ax.plot([0, 1], [0, 1], "k:", lw=0.7, label="1:1")
    ax.plot(pred, full, "o", ms=3.5, color=C["blue"],
            label="realistic sea; rule right for %.1f%% of divers"
            % (100 * acc))
    ax.set_xlabel(r"fraction with $\Pi<1$ (idealized mean flow)")
    ax.set_ylabel(r"$P_{\rm escape}$ of S3, realistic sea")
    legend_below(ax, y=-0.27, ncol=1, fontsize=6,
                 title="48 swimmer numbers and gas volumes, 500 divers "
                 "each")
    panel_label(ax, "f")
    write_csv("fig12_race_real", ["P_rule", "P_realistic"],
              np.column_stack([pred, full]))

    # (g) position information against turbulence
    ax = fig.add_subplot(gs[3, 0])
    lev = inf["levels"]
    rows = []
    for s in inf["strategies"]:
        s = int(s)
        R = np.array([float(inf["R_%g_%d" % (I_, s)]) for I_ in lev])
        ax.plot(100 * lev, R, "o-", ms=3.5, color=STRAT_COLORS[s],
                label=STRAT_LABEL[s])
        rows += [(STRATEGIES[s][0], I_, r_) for I_, r_ in zip(lev, R)]
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("turbulence intensity (% of peak current)")
    ax.set_ylabel("share of outcome uncertainty\nresolved by position")
    legend_below(ax, y=-0.27, ncol=2, fontsize=6,
                 title="300 positions x 24 sea states each")
    panel_label(ax, "g")
    write_csv("fig12_information", ["strategy", "turb_I", "R"], rows)

    # (h) exponents calm and turbulent
    ax = fig.add_subplot(gs[3, 1])
    strat_i = [int(s) for s in inf["strategies"]]
    xx = np.arange(len(strat_i))
    ac = [float(ta["calm_alpha_%d" % s]) for s in strat_i]
    at = [float(ta["turb_alpha_%d" % s]) for s in strat_i]
    ax.bar(xx - 0.18, ac, 0.34, color=C["grey"], label="calm (no "
           "turbulence)")
    ax.bar(xx + 0.18, at, 0.34, color=C["sky"],
           label="turbulence %g%%" % (100 * float(ta["I"])))
    ax.axhline(1.0, color="k", ls=":", lw=0.7, label="smooth boundary")
    ax.set_xticks(xx)
    ax.set_xticklabels([STRATEGIES[s][0] for s in strat_i])
    ax.set_ylabel(r"uncertainty exponent $\alpha$")
    ax.set_ylim(0, 1.4)
    legend_below(ax, y=-0.2, ncol=2, fontsize=6,
                 title="pairs in the same sea state; boundary layer on")
    panel_label(ax, "h")
    write_csv("fig12_alpha", ["strategy", "alpha_calm", "alpha_turb"],
              [(STRATEGIES[s][0], a, b)
               for s, a, b in zip(strat_i, ac, at)])

    save_figure(fig, "fig12_realism")
    plt.close(fig)


if __name__ == "__main__":
    main()
