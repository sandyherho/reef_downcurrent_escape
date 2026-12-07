"""Figure 8: sensitivity to the control delay and to the reaction time.

(a) Escape probability of the feedback strategies (S1, S2, S5) against
the control delay, with 95% Wilson intervals; open symbols give the
strict-escape probability. (b) Uncertainty exponent of S1 and S2 with
smooth control rules against the control delay, with one standard
error from binomial resampling of the uncertain fractions. (c) Escape
probability of all six strategies against the reaction time. (d)
Accuracy of the race rule (Pi < 1) for the sideways strategy at the
baseline swimmer number and gas volume, against the reaction time.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.diagnostics import (fit_power_law,  # noqa
                                                 wilson)
from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import GOOD, STRATEGIES  # noqa: E402
from reef_downcurrent_escape.plotting import (C, STRAT_COLORS,  # noqa: E402
                                              STRAT_LABEL, legend_below,
                                              panel_label, style)

N_OUT = 4000      # releases per outcome estimate (delay_sweep, react_sweep)
N_ALPHA = 1500    # release points per uncertainty exponent
N_RACE = 500      # releases for the race-rule accuracy
N_BOOT = 400


def alpha_se(deltas, f, n=N_ALPHA, nboot=N_BOOT, seed=0):
    """Standard error of the exponent from binomial resampling."""
    rng = np.random.default_rng(seed)
    a = [fit_power_law(deltas, rng.binomial(n, f) / n)[0]
         for _ in range(nboot)]
    return float(np.nanstd(a))


def bars(p, lo, hi):
    """Non-negative error-bar lengths."""
    return [np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)]


def p_escape(P):
    return float(np.asarray(P)[list(GOOD)].sum())


def main():
    style()
    dl = load_cache("delays")
    rt = load_cache("reacts")
    delays, reacts = dl["delays"], rt["reacts"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2),
                            gridspec_kw=dict(hspace=0.78, wspace=0.36))

    # (a) escape against the control delay
    ax = axs[0, 0]
    rows = []
    for s in (1, 2, 5):
        p = np.array([p_escape(dl["P_%d_%d" % (s, i)])
                      for i in range(len(delays))])
        ps = np.array([float(dl["Pstrict_%d_%d" % (s, i)])
                       for i in range(len(delays))])
        lo, hi = wilson(np.round(p * N_OUT), N_OUT)
        ax.errorbar(delays, p, yerr=bars(p, lo, hi), fmt="o-", ms=3,
                    lw=0.9, capsize=1.5, color=STRAT_COLORS[s],
                    label=STRAT_LABEL[s])
        ax.plot(delays, ps, "o--", ms=3, mfc="w", lw=0.8,
                color=STRAT_COLORS[s])
        rows += [(STRATEGIES[s][0], d, a, b) for d, a, b in
                 zip(delays, p, ps)]
    ax.axvline(3.0, color="k", lw=0.6, ls=":")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"control delay $t_{\rm delay}$ (s)")
    ax.set_ylabel(r"$P_{\rm escape}$")
    handles = [Line2D([], [], color=STRAT_COLORS[s], marker="o", ms=3,
                      label=STRAT_LABEL[s]) for s in (1, 2, 5)]
    handles += [Line2D([], [], color="k", marker="o", ms=3, label="escape"),
                Line2D([], [], color="k", ls="--", marker="o", ms=3,
                       mfc="w", label="strict escape"),
                Line2D([], [], color="k", ls=":", lw=0.6,
                       label="baseline delay")]
    legend_below(ax, handles=handles, y=-0.25, ncol=2, fontsize=6)
    panel_label(ax, "a")
    write_csv("fig08_delay_escape", ["strategy", "t_delay_s", "P_escape",
                                     "P_strict"], rows)

    # (b) exponent against the control delay
    ax = axs[0, 1]
    rows = []
    for s in (1, 2):
        al = np.array([float(dl["alpha_%d_%d" % (s, i)])
                       for i in range(len(delays))])
        se = np.array([alpha_se(dl["deltas"], dl["f_%d_%d" % (s, i)],
                                seed=10 * s + i)
                       for i in range(len(delays))])
        ax.errorbar(delays, al, yerr=se, fmt="s-", ms=3, lw=0.9,
                    capsize=1.5, color=STRAT_COLORS[s], mfc="w",
                    label=r"%s, mean $\alpha=%.2f$" % (STRAT_LABEL[s],
                                                       al.mean()))
        rows += [(STRATEGIES[s][0], d, a, e) for d, a, e in
                 zip(delays, al, se)]
    ax.axhline(1.0, color="k", lw=0.6, ls=":",
               label=r"smooth boundary, $\alpha=1$")
    ax.set_ylim(0.0, 1.3)
    ax.set_xlabel(r"control delay $t_{\rm delay}$ (s)")
    ax.set_ylabel(r"uncertainty exponent $\alpha$ (smooth rules)")
    legend_below(ax, y=-0.25, ncol=1, fontsize=6)
    panel_label(ax, "b")
    write_csv("fig08_delay_alpha", ["strategy", "t_delay_s", "alpha",
                                    "se"], rows)

    # (c) escape against the reaction time
    ax = axs[1, 0]
    rows = []
    for s in STRATEGIES:
        p = np.array([p_escape(rt["P_%d_%d" % (s, i)])
                      for i in range(len(reacts))])
        ax.plot(reacts, p, "o-", ms=3, lw=0.9, color=STRAT_COLORS[s],
                label=STRAT_LABEL[s])
        rows += [(STRATEGIES[s][0], r, a) for r, a in zip(reacts, p)]
    ax.axvline(5.0, color="k", lw=0.6, ls=":", label="baseline reaction")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"reaction time $t_{\rm react}$ (s)")
    ax.set_ylabel(r"$P_{\rm escape}$")
    legend_below(ax, y=-0.25, ncol=2, fontsize=6)
    panel_label(ax, "c")
    write_csv("fig08_react_escape", ["strategy", "t_react_s",
                                     "P_escape"], rows)

    # (d) race accuracy against the reaction time
    ax = axs[1, 1]
    acc = np.array([float(rt["race_acc_%d" % i]) for i in range(len(reacts))])
    pred = np.array([float(rt["race_pred_%d" % i])
                     for i in range(len(reacts))])
    full = np.array([float(rt["race_full_%d" % i])
                     for i in range(len(reacts))])
    lo, hi = wilson(np.round(acc * N_RACE), N_RACE)
    ax.errorbar(reacts, acc, yerr=bars(acc, lo, hi), fmt="o-", ms=3,
                lw=0.9, capsize=1.5, color=C["blue"],
                label=r"rule $\Pi<1$ right")
    ax.plot(reacts, full, "s-", ms=3, lw=0.8, color=STRAT_COLORS[3],
            label=r"$P_{\rm escape}$, full model (S3)")
    ax.plot(reacts, pred, "s--", ms=3, lw=0.8, mfc="w",
            color=STRAT_COLORS[3], label=r"fraction with $\Pi<1$")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"reaction time $t_{\rm react}$ (s)")
    ax.set_ylabel("fraction of divers")
    legend_below(ax, y=-0.25, ncol=2, fontsize=6,
                 title=r"%d divers at $\Phi=0.8$, $S=12$ L" % N_RACE)
    panel_label(ax, "d")
    write_csv("fig08_react_race", ["t_react_s", "accuracy", "P_full",
                                   "P_reduced"],
              list(zip(reacts, acc, full, pred)))

    save_figure(fig, "fig08_delays")
    plt.close(fig)


if __name__ == "__main__":
    main()
