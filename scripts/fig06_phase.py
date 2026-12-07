"""Figure 6: which strategy works, over swimmer and Boyle numbers.

Top row: any escape; bottom row: strict escape (no deeper than 18 m,
no ascent faster than 10 m/min over more than 3 m, at least 42 bar
left in a 12 L cylinder).

(a, d) Strategy with the largest probability for each swimmer number
Phi = V_swim / U0 and compressible gas S (Boyle number on the right
axis). Strategies within 0.01 of the largest probability count as
tied; among them the one with the shortest median time to escape is
shown; "none" marks cells where no strategy reaches 5%. (b, e) That
largest probability. (c, f) Probability of each strategy against Phi
at the baseline gas volume, with 95% Wilson intervals.
"""

import os
import sys
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.diagnostics import wilson  # noqa: E402
from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import (GOOD, STRATEGIES,  # noqa
                                            Config)
from reef_downcurrent_escape.plotting import (STRAT_COLORS,  # noqa: E402
                                              STRAT_LABEL, STRAT_LS,
                                              legend_below, panel_label,
                                              style)


def best_strategy(prob, t_exit, ok):
    """Best strategy per cell, ties broken by median time to escape."""
    pbest = prob.max(axis=-1)
    t = np.where(ok, t_exit, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tmed = np.nanmedian(t, axis=-1)
    tmed = np.where(np.isfinite(tmed), tmed, np.inf)
    tied = prob >= pbest[..., None] - 0.01
    return np.where(tied, tmed, np.inf).argmin(axis=-1), pbest


def draw_row(fig, axs, cfg, phis, Ss, prob, best, pbest, n, labels, name):
    """One row of the figure for one escape criterion."""
    ax = axs[0]
    none = pbest < 0.05
    cmap = ListedColormap(["#e0e0e0"] + [STRAT_COLORS[s]
                                         for s in STRATEGIES])
    ax.pcolormesh(phis, Ss, np.where(none, -1, best).T, cmap=cmap,
                  vmin=-1.5, vmax=len(STRATEGIES) - 0.5, shading="nearest")
    for i, ph in enumerate(phis):
        for j, S in enumerate(Ss):
            ax.text(ph, S, "none" if none[i, j] else
                    STRATEGIES[best[i, j]][0], ha="center", va="center",
                    fontsize=5.5, color="k" if none[i, j] else "w")
    ax.set_xlabel(r"swimmer number $\Phi=V_{\rm swim}/U_0$")
    ax.set_ylabel("compressible gas $S$ (L)\n1 L lifts 1 kg at the surface")
    sec = ax.secondary_yaxis("right", functions=(
        lambda s: s * cfg.bo / cfg.S, lambda b: b * cfg.S / cfg.bo))
    sec.set_ylabel(r"Boyle number $\mathrm{Bo}$")
    used = sorted(set(best[~none].ravel()))
    handles = [Patch(color=STRAT_COLORS[s], label=STRAT_LABEL[s])
               for s in used]
    if none.any():
        handles.append(Patch(color="#e0e0e0", label="none above 5%"))
    leg = legend_below(ax, handles=handles, y=-0.3, ncol=2, fontsize=5.5,
                       title="best strategy, " + name)
    leg.get_title().set_fontsize(6)
    panel_label(ax, labels[0], x=-0.3)

    ax = axs[1]
    pc = ax.pcolormesh(phis, Ss, pbest.T, cmap="viridis", vmin=0, vmax=1,
                       shading="nearest")
    ax.contour(phis, Ss, pbest.T, levels=[0.5], colors="w",
               linewidths=0.8, linestyles="--")
    ax.contour(phis, Ss, pbest.T, levels=[0.9], colors="w",
               linewidths=0.8)
    ax.set_xlabel(r"$\Phi$")
    ax.set_ylabel(r"$S$ (L)")
    cb = fig.colorbar(pc, ax=ax, pad=0.03, fraction=0.06)
    cb.set_label("probability")
    handles = [Line2D([], [], color="k", lw=0.8, ls="--", label="0.5"),
               Line2D([], [], color="k", lw=0.8, label="0.9")]
    leg = legend_below(ax, handles=handles, y=-0.3, ncol=2, fontsize=5.5,
                       title="probability of the best strategy, " + name)
    leg.get_title().set_fontsize(6)
    panel_label(ax, labels[1], x=-0.3)

    ax = axs[2]
    j0 = int(np.argmin(np.abs(Ss - cfg.S)))
    for s in STRATEGIES:
        y = prob[:, j0, s]
        lo, hi = wilson(y * n, n)
        ax.fill_between(phis, lo, hi, color=STRAT_COLORS[s], alpha=0.2,
                        lw=0)
        ax.plot(phis, y, color=STRAT_COLORS[s], ls=STRAT_LS[s], marker="o",
                ms=2.5, label=STRAT_LABEL[s])
    ax.axvline(cfg.phi, color="grey", lw=0.5, ls=":")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"$\Phi$")
    ax.set_ylabel("probability")
    leg = legend_below(ax, y=-0.3, ncol=2, fontsize=5.5,
                       title=r"%s, $S=%g$ L" % (name, Ss[j0]))
    leg.get_title().set_fontsize(6)
    panel_label(ax, labels[2], x=-0.3)
    return none


def main():
    style()
    cfg = Config()
    p = load_cache("phase")
    phis, Ss, code = p["phis"], p["Ss"], p["code"]
    n = code.shape[-1]
    esc = np.isin(code, GOOD)
    strict = p["strict"]
    good = esc.mean(axis=-1)                     # (phi, S, strategy)
    gstr = strict.mean(axis=-1)
    best, pbest = best_strategy(good, p["t_exit"], esc)
    best_s, pbest_s = best_strategy(gstr, p["t_exit"], strict)
    bo = cfg.bo * Ss / cfg.S

    fig, axs = plt.subplots(2, 3, figsize=(7.4, 6.4),
                            gridspec_kw=dict(wspace=0.85, hspace=1.05))
    none = draw_row(fig, axs[0], cfg, phis, Ss, good, best, pbest, n,
                    "abc", "any escape")
    none_s = draw_row(fig, axs[1], cfg, phis, Ss, gstr, best_s, pbest_s, n,
                      "def", "strict escape")
    save_figure(fig, "fig06_phase")
    plt.close(fig)
    rows = []
    for i, ph in enumerate(phis):
        for j, S in enumerate(Ss):
            rows.append((ph, S, bo[j],
                         "none" if none[i, j] else STRATEGIES[best[i, j]][0],
                         pbest[i, j],
                         "none" if none_s[i, j] else
                         STRATEGIES[best_s[i, j]][0], pbest_s[i, j])
                        + tuple(good[i, j]) + tuple(gstr[i, j]))
    write_csv("fig06_phase", ["phi", "S_L", "Bo", "best", "P_best",
                              "best_strict", "P_best_strict"]
              + ["P_escape_" + STRATEGIES[s][0] for s in STRATEGIES]
              + ["P_strict_" + STRATEGIES[s][0] for s in STRATEGIES], rows)


if __name__ == "__main__":
    main()
