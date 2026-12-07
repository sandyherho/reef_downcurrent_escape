"""Figure 11: transient-chaos metrics.

(a) Distribution of the finite-time Lyapunov exponents of the divers
(twin trajectories, smooth control rules). (b) Survival of exit times,
with exponential fits over the tail, and survival of water parcels in
the wall cell. (c) Uncertainty exponent against the Kantz-Grassberger
estimate kappa / lambda. (d) Layering of the basins by vertical
reversals: among release pairs a distance delta apart, the fraction
whose numbers of vertical reversals differ, for pairs with different
outcomes and for pairs with the same outcome.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.diagnostics import survival  # noqa: E402
from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import STRATEGIES  # noqa: E402
from reef_downcurrent_escape.plotting import (C, STRAT_COLORS,  # noqa: E402
                                              STRAT_LABEL, legend_below,
                                              panel_label, style)


def main():
    style()
    ch = load_cache("chaos")
    wc = load_cache("water_chaos")
    rb = load_cache("robustness")
    strat = [int(s) for s in ch["strategies"]]
    i0 = int(np.argmin(np.abs(rb["dts"] - 0.1)))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4),
                            gridspec_kw=dict(hspace=0.85, wspace=0.38))

    # (a) FTLE distributions
    ax = axs[0, 0]
    rows = []
    for s in strat:
        lam = np.sort(ch["lam_%d" % s][np.isfinite(ch["lam_%d" % s])])
        ax.plot(lam, np.arange(1, lam.size + 1) / lam.size,
                color=STRAT_COLORS[s], lw=1.2,
                label=r"%s, median %.4f s$^{-1}$" % (STRAT_LABEL[s],
                                                     np.median(lam)))
        rows += [(STRATEGIES[s][0], q, np.quantile(lam, q))
                 for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(r"finite-time Lyapunov exponent $\lambda$ (s$^{-1}$)")
    ax.set_ylabel("cumulative fraction of divers")
    legend_below(ax, y=-0.27, ncol=1, fontsize=6)
    panel_label(ax, "a")
    write_csv("fig11_ftle_quantiles", ["strategy", "quantile",
                                       "lambda_per_s"], rows)

    # (b) survival of exit times
    ax = axs[0, 1]
    tg = np.linspace(0, 600, 601)
    rows = []
    for s in strat:
        tex = ch["t_exit_%d" % s]
        P = survival(tex, tg)
        ax.semilogy(tg, np.where(P > 0, P, np.nan), color=STRAT_COLORS[s],
                    lw=1.1, label=STRAT_LABEL[s])
        q0, q1 = ch["window_%d" % s]
        k = float(ch["kappa_%d" % s])
        rows.append((STRATEGIES[s][0], k, q0, q1))
        if not np.isfinite(k):
            continue
        t_fit = np.linspace(q0, q1, 20)
        P0 = survival(tex, np.array([q0]))[0]
        ax.semilogy(t_fit, P0 * np.exp(-k * (t_fit - q0)), "k:", lw=0.8)
    to = wc["t_out"]
    Pw = survival(to[np.isfinite(to)], tg)
    Pw = Pw * np.isfinite(to).mean() + (~np.isfinite(to)).mean()
    ax.semilogy(tg, Pw, color=C["sky"], lw=1.6, ls="--",
                label="water in wall cell")
    ax.set_xlim(0, 600)
    ax.set_ylim(1e-3, 1.05)
    ax.set_xlabel("time since release (s)")
    ax.set_ylabel("fraction still inside")
    legend_below(ax, y=-0.27, ncol=2, fontsize=6,
                 title="dotted: exponential fits giving $\\kappa$")
    panel_label(ax, "b")
    write_csv("fig11_escape_rates", ["strategy", "kappa_per_s", "t_lo_s",
                                     "t_hi_s"], rows)

    # (c) Kantz-Grassberger check
    ax = axs[1, 0]
    rows = []
    for s in strat:
        a = float(rb["alpha_%d_%d_1" % (s, i0)])
        lam = float(ch["lam_long_%d" % s])
        k = float(ch["kappa_%d" % s])
        kg = k / lam if lam > 0 else np.nan
        if np.isfinite(kg):
            ax.plot(kg, a, "o", ms=5, color=STRAT_COLORS[s],
                    label="%s, $\\kappa/\\lambda$ = %.2f" % (
                        STRAT_LABEL[s], kg))
        else:
            ax.axhline(a, color=STRAT_COLORS[s], lw=1.0, ls="--",
                       label="%s, $\\alpha$ = %.2f; no exponential tail"
                       % (STRAT_LABEL[s], a))
        rows.append((STRATEGIES[s][0], a, k, lam, kg))
    kw = float(wc["kappa"]) / float(wc["lam_saddle"])
    ax.axvline(kw, color=C["sky"], lw=1.2, ls="-.",
               label=r"water in wall cell, $\kappa/\lambda$ = %.2f" % kw)
    ax.plot([0.1, 1.3], [0.1, 1.3], "k:", lw=0.7,
            label=r"$\alpha=\kappa/\lambda$ (hyperbolic saddle)")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 100)
    ax.set_ylim(0.0, 1.3)
    ax.set_xlabel(r"$\kappa/\lambda$ (long-lived divers)")
    ax.set_ylabel(r"uncertainty exponent $\alpha$ (smooth rules)")
    legend_below(ax, y=-0.27, ncol=1, fontsize=6)
    panel_label(ax, "c")
    write_csv("fig11_kantz_grassberger", ["strategy", "alpha", "kappa",
                                          "lambda_long", "kappa_over_lambda"],
              rows)

    # (d) reversal layering
    ax = axs[1, 1]
    deltas = ch["deltas"]
    jd = int(np.argmin(np.abs(deltas - 0.1)))
    x = np.arange(len(strat))
    rows = []
    for k, s in enumerate(strat):
        L = ch["layer_%d" % s]
        ax.bar(k - 0.18, L[jd, 1], 0.34, color=STRAT_COLORS[s])
        ax.bar(k + 0.18, L[jd, 2], 0.34, color=STRAT_COLORS[s], alpha=0.3,
               hatch="///", edgecolor=STRAT_COLORS[s], lw=0)
        for j, d in enumerate(deltas):
            if j != jd and np.isfinite(L[j, 1]):
                ax.plot(k - 0.18, L[j, 1], "k.", ms=3)
            rows.append((STRATEGIES[s][0], d, int(L[j, 0]), L[j, 1],
                         L[j, 2]))
        ax.text(k - 0.18, 1.02, "n=%d" % L[jd, 0], ha="center",
                fontsize=5.5)
    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGIES[s][0] for s in strat])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("fraction with different numbers\nof vertical reversals")
    from matplotlib.patches import Patch
    handles = [Patch(color="grey", label="pairs with different outcomes"),
               Patch(facecolor="grey", alpha=0.3, hatch="///",
                     label="pairs with the same outcome"),
               plt.Line2D([], [], color="k", marker=".", ls="",
                          label=r"other $\delta$ (0.03, 0.3 m)")]
    legend_below(ax, handles=handles, y=-0.2, ncol=2, fontsize=6,
                 title=r"release pairs $\delta = 0.1$ m apart")
    panel_label(ax, "d")
    write_csv("fig11_layering", ["strategy", "delta_m", "n_uncertain",
                                 "frac_diff_uncertain",
                                 "frac_diff_certain"], rows)

    save_figure(fig, "fig11_chaos")
    plt.close(fig)


if __name__ == "__main__":
    main()
