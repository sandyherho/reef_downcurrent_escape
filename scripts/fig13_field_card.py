"""Figure 13: field card for divers, in the realistic sea.

(a) What happens to 4000 divers who choose each strategy after a 5 s
reaction: safe arrival (strict escape), escape that ends too deep, too
fast or too low on gas, carried too deep, rapid ascent. (b) Escape and
safe arrival against the reaction time. (c) Gas used until the outcome,
in bar on a 12 L cylinder (median and 90th percentile). (d) Depth at
which escapes end (median) and deepest point reached (median).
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
from reef_downcurrent_escape.params import (DEEP, GOOD, RAPID,  # noqa: E402
                                            STRATEGIES, Config)
from reef_downcurrent_escape.plotting import (C, STRAT_COLORS,  # noqa: E402
                                              STRAT_LABEL, legend_below,
                                              panel_label, style)

SHOW = (1, 3, 5, 2, 4, 0)       # strategies, best first


def main():
    style()
    cfg = Config()
    fc = load_cache("field")
    reacts = fc["reacts"]
    i5 = int(np.argmin(np.abs(reacts - cfg.t_react)))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6),
                            gridspec_kw=dict(hspace=0.85, wspace=0.45))

    # (a) outcome breakdown
    ax = axs[0, 0]
    cats = (("safe arrival", C["green"]),
            ("out, but deep, fast or low gas", C["yellow"]),
            ("carried too deep", C["red"]),
            ("rapid ascent", C["orange"]),
            ("other", C["grey"]))
    rows = []
    for k, s in enumerate(SHOW):
        P = fc["P_%d_%d" % (i5, s)]
        safe = float(fc["strict_%d_%d" % (i5, s)])
        esc = float(P[list(GOOD)].sum())
        parts = [safe, esc - safe, float(P[DEEP]), float(P[RAPID])]
        parts.append(max(0.0, 1 - sum(parts)))
        left = 0.0
        for (lab, col), v in zip(cats, parts):
            ax.barh(k, v, left=left, color=col, height=0.7,
                    label=lab if k == 0 else None)
            if v > 0.08:
                ax.text(left + v / 2, k, "%.0f" % (100 * v), ha="center",
                        va="center", fontsize=6)
            left += v
        rows.append((STRATEGIES[s][0], *parts))
    ax.set_yticks(range(len(SHOW)))
    ax.set_yticklabels([STRAT_LABEL[s] for s in SHOW], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of divers (numbers in %)")
    legend_below(ax, y=-0.22, ncol=2, fontsize=6,
                 title="realistic sea, reaction after %g s" % reacts[i5])
    panel_label(ax, "a")
    write_csv("fig13_outcomes", ["strategy", "safe", "out_not_safe",
                                 "too_deep", "rapid", "other"], rows)

    # (b) hesitation
    ax = axs[0, 1]
    rows = []
    for s in (1, 3, 5):
        e = [float(fc["P_%d_%d" % (i, s)][list(GOOD)].sum())
             for i in range(len(reacts))]
        sf = [float(fc["strict_%d_%d" % (i, s)]) for i in range(len(reacts))]
        ax.plot(reacts, e, "o-", ms=3.5, color=STRAT_COLORS[s],
                label=STRAT_LABEL[s])
        ax.plot(reacts, sf, "o--", ms=3.5, mfc="w", color=STRAT_COLORS[s])
        rows += [(STRATEGIES[s][0], r, a, b) for r, a, b in
                 zip(reacts, e, sf)]
    from matplotlib.lines import Line2D
    h, _ = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="k", marker="o", ms=3, label="escape"),
          Line2D([], [], color="k", ls="--", marker="o", ms=3, mfc="w",
                 label="safe arrival")]
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("time before acting (s)")
    ax.set_ylabel("share of divers")
    legend_below(ax, handles=h, y=-0.22, ncol=2, fontsize=6)
    panel_label(ax, "b")
    write_csv("fig13_hesitation", ["strategy", "t_react_s", "escape",
                                   "safe"], rows)

    # (c) gas used
    ax = axs[1, 0]
    rows = []
    for k, s in enumerate(SHOW):
        med, p90 = fc["bar_used_%d_%d" % (i5, s)]
        ax.barh(k, med, color=STRAT_COLORS[s], height=0.6)
        ax.plot([med, p90], [k, k], color="k", lw=0.8)
        ax.plot(p90, k, "k|", ms=6)
        rows.append((STRATEGIES[s][0], med, p90))
    ax.set_yticks(range(len(SHOW)))
    ax.set_yticklabels([STRAT_LABEL[s] for s in SHOW], fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(cfg.to_bar(cfg.gas0 - cfg.gas_strict), color=C["red"],
               ls=":", lw=0.8)
    ax.set_xlabel("gas used until the outcome (bar, 12 L cylinder)")
    legend_below(ax, handles=[
        Line2D([], [], color="grey", lw=5, label="median"),
        Line2D([], [], color="k", marker="|", label="90th percentile"),
        Line2D([], [], color=C["red"], ls=":", label="start %.0f bar "
               "minus %.0f bar reserve" % (cfg.to_bar(cfg.gas0),
                                           cfg.to_bar(cfg.gas_strict)))],
        y=-0.22, ncol=2, fontsize=6)
    panel_label(ax, "c")
    write_csv("fig13_gas_bar", ["strategy", "median_bar", "p90_bar"], rows)

    # (d) depths
    ax = axs[1, 1]
    rows = []
    for k, s in enumerate(SHOW):
        ze = float(fc["z_exit_%d_%d" % (i5, s)])
        zm = float(fc["z_max_%d_%d" % (i5, s)])
        ax.plot([zm], [k], "v", color=STRAT_COLORS[s], ms=6)
        if np.isfinite(ze):
            ax.plot([ze], [k], "o", color=STRAT_COLORS[s], ms=5, mfc="w")
        rows.append((STRATEGIES[s][0], ze, zm))
    ax.axvline(cfg.z_strict, color=C["green"], ls="--", lw=0.8)
    ax.axvline(cfg.z_max, color=C["red"], ls=":", lw=0.8)
    ax.set_yticks(range(len(SHOW)))
    ax.set_yticklabels([STRAT_LABEL[s] for s in SHOW], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 45)
    ax.set_xlabel("depth (m)")
    legend_below(ax, handles=[
        Line2D([], [], color="k", marker="o", mfc="w", ls="",
               label="where escapes end (median)"),
        Line2D([], [], color="k", marker="v", ls="",
               label="deepest point (median)"),
        Line2D([], [], color=C["green"], ls="--", label="18 m, safe"),
        Line2D([], [], color=C["red"], ls=":", label="40 m, too deep")],
        y=-0.22, ncol=2, fontsize=6)
    panel_label(ax, "d")
    write_csv("fig13_depths", ["strategy", "exit_depth_m", "max_depth_m"],
              rows)

    save_figure(fig, "fig13_field_card")
    plt.close(fig)


if __name__ == "__main__":
    main()
