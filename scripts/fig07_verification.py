"""Figure 7: verification.

(a) Error of the diver integrator against the time step, for a passive
and a finning diver, against a run with a step of 1/128 s. (b) Area of
the primary lobe from the computed manifolds against the Melnikov
prediction, over the pulsation amplitude. (c) Departure of the Jacobian
of the one-period tracer map from 1 (area preservation). (d) Outcome
and strict-escape probabilities of the six strategies for three time
steps.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import (GOOD, STRATEGIES,  # noqa
                                            Config)
from reef_downcurrent_escape.plotting import (C, STRAT_COLORS,  # noqa
                                              legend_below, panel_label,
                                              style)


def main():
    style()
    cfg = Config()
    v = load_cache("verification")
    f = load_cache("flow")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8),
                            gridspec_kw=dict(hspace=0.75, wspace=0.34))

    ax = axs[0, 0]
    d = v["dts"]
    ax.loglog(d, v["err_0"], "o-", color=STRAT_COLORS[0], ms=3.5,
              label="S0 passive")
    ax.loglog(d, v["err_3"], "s-", color=STRAT_COLORS[3], ms=3.5,
              label="S3 finning")
    ax.loglog(d, 0.8 * v["err_0"][0] * (d / d[0]) ** 4, "k--", lw=0.8,
              label="slope 4")
    ax.set_xlabel(r"time step $\Delta t$ (s)")
    ax.set_ylabel("max position error after 40 s (m)")
    legend_below(ax, y=-0.27, ncol=3)
    panel_label(ax, "a")

    ax = axs[0, 1]
    e = f["eps"]
    ax.loglog(e, f["area_mel"], "-", color="k", lw=1.0,
              label=r"Melnikov $2\epsilon\,{\rm sech}(\hat\Omega/2)D^2$")
    ax.loglog(e, f["area_num"], "o", color=C["orange"], ms=3.5,
              label="manifolds")
    ax.set_xlabel(r"pulsation amplitude $\epsilon$")
    ax.set_ylabel(r"lobe area $\mu$ (m$^2$)")
    ins = ax.inset_axes([0.6, 0.12, 0.36, 0.32])
    rel = np.abs(f["area_num"] / f["area_mel"] - 1)
    ins.loglog(e, rel, "o-", color=C["orange"], ms=2)
    ins.loglog(e, rel[-1] * (e / e[-1]) ** 2, "k--", lw=0.6)
    ins.set_ylabel("rel. diff.", fontsize=5, labelpad=1)
    ins.tick_params(labelsize=5)
    legend_below(ax, y=-0.27, ncol=1)
    panel_label(ax, "b")

    ax = axs[1, 0]
    da = v["dts_area"]
    ax.loglog(da, v["det_err"], "o-", color=C["blue"], ms=3.5,
              label=r"$\max|\det J-1|$")
    ax.loglog(da, v["det_err"][0] * (da / da[0]) ** 4, "k--", lw=0.8,
              label="slope 4")
    from matplotlib.ticker import FixedLocator, NullFormatter
    ax.xaxis.set_major_locator(FixedLocator(list(da)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(["%g" % d_ for d_ in da])
    ax.set_xlabel(r"tracer time step $\Delta t$ (s)")
    ax.set_ylabel("area error of the period map")
    legend_below(ax, y=-0.27, ncol=2)
    panel_label(ax, "c")

    ax = axs[1, 1]
    P = v["P_dt"]
    dts = v["dts_p"]
    good = P[:, :, list(GOOD)].sum(-1)
    Ps = v["Pstrict_dt"]
    w = 0.25
    for i, dt in enumerate(dts):
        xs = np.arange(len(STRATEGIES)) + (i - 1) * w
        ax.bar(xs, good[i], width=w, color=plt.cm.Greys(0.35 + 0.25 * i),
               ec="k", lw=0.3, label=r"any escape, $\Delta t=%g$ s" % dt)
        ax.plot(xs, Ps[i], "D", ms=2.8, mfc=plt.cm.Blues(0.4 + 0.25 * i),
                mec="k", mew=0.4, ls="",
                label=r"strict escape, $\Delta t=%g$ s" % dt)
    ax.set_xticks(list(STRATEGIES))
    ax.set_xticklabels([STRATEGIES[s][0] for s in STRATEGIES])
    ax.set_ylabel("probability (6000 divers)")
    ax.set_ylim(0, 1.05)
    chg = np.abs(good - good[-1]).max(axis=1)
    chs = np.abs(Ps - Ps[-1]).max(axis=1)
    leg = legend_below(ax, y=-0.2, ncol=2,
                       title=r"largest change from $\Delta t=%g$ s" % dts[-1]
                       + "\nany escape %.3f (%g s), %.3f (%g s); strict "
                       "%.3f, %.3f" % (chg[0], dts[0], chg[1], dts[1],
                                       chs[0], chs[1]))
    leg.get_title().set_fontsize(6)
    panel_label(ax, "d")

    save_figure(fig, "fig07_verification")
    plt.close(fig)
    write_csv("fig07_integrator", ["dt_s", "err_passive_m",
                                   "err_finning_m"],
              zip(d, v["err_0"], v["err_3"]))
    write_csv("fig07_lobes", ["eps", "area_manifolds_m2",
                              "area_melnikov_m2"],
              zip(e, f["area_num"], f["area_mel"]))
    write_csv("fig07_area", ["dt_s", "max_det_error"],
              zip(da, v["det_err"]))
    write_csv("fig07_outcomes_dt", ["dt_s"] + ["P_escape_" +
                                               STRATEGIES[s][0]
                                               for s in STRATEGIES]
              + ["P_strict_" + STRATEGIES[s][0] for s in STRATEGIES],
              [(dt,) + tuple(good[i]) + tuple(Ps[i])
               for i, dt in enumerate(dts)])


if __name__ == "__main__":
    main()
