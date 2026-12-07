"""Figure 3: divers in the downcurrent.

(a) Paths of one diver released on the wall face, under each of the
six strategies; the end symbol marks the outcome. (b) Depth of the same
divers against time. (c) Outcomes of 20 000 random releases per
strategy with the baseline compressible gas; hatching marks the strict
escapes (no deeper than 18 m, no ascent faster than 10 m/min over more
than 3 m, at least 42 bar left). (d) The same divers with no
compressible gas, which removes Boyle feedback.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from reef_downcurrent_escape.io import (load_cache, save_figure,  # noqa
                                        write_csv)
from reef_downcurrent_escape.params import (OUTCOMES, STRATEGIES,  # noqa
                                            Config)
from reef_downcurrent_escape.plotting import (OUT_COLORS, OUT_SHORT,  # noqa
                                              STRAT_COLORS, STRAT_LABEL,
                                              STRAT_LS, legend_below,
                                              panel_label, style)

EXAMPLE = 7       # index of the example release among the tracked divers
MARK = {0: "s", 1: "^", 2: "P", 3: ">", 4: "v", 5: "x", 6: "D"}


def pick_example(e, n):
    """A tracked release whose outcome differs most between strategies."""
    best, k_best = -1, 0
    for k in range(n):
        codes = [int(e["code_%d" % s][k]) for s in STRATEGIES]
        score = len(set(codes))
        if score > best:
            best, k_best = score, k
    return k_best


def main():
    style()
    cfg = Config()
    e = load_cache("ensembles")
    n_track = e["track_0"].shape[2]
    k = pick_example(e, n_track)
    t = e["t_track"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2),
                            gridspec_kw=dict(hspace=0.62, wspace=0.42))

    ax, bx = axs[0, 0], axs[0, 1]
    for s in STRATEGIES:
        tr = e["track_%d" % s][:, :, k]
        ok = np.isfinite(tr[:, 0])
        c = int(e["code_%d" % s][k])
        ax.plot(tr[ok, 0], tr[ok, 2], color=STRAT_COLORS[s],
                ls=STRAT_LS[s], lw=1.0, label=STRAT_LABEL[s])
        j = np.where(ok)[0][-1]
        ax.plot(tr[j, 0], tr[j, 2], MARK[c], color=STRAT_COLORS[s], ms=4)
        bx.plot(t[ok], tr[ok, 2], color=STRAT_COLORS[s], ls=STRAT_LS[s],
                lw=1.0)
        bx.plot(t[j], tr[j, 2], MARK[c], color=STRAT_COLORS[s], ms=4)
    tr0 = e["track_0"][0, :, k]
    for a in (ax, bx):
        a.axhline(cfg.z_safe, color="grey", lw=0.6, ls="--")
        a.axhline(cfg.z_max, color="grey", lw=0.6, ls="--")
        a.set_ylim(cfg.z_max + 2, 0)
        a.set_ylabel(r"depth $z$ (m)")
    ax.plot(tr0[0], tr0[2], "o", mfc="w", mec="k", ms=4)
    ax.set_xlim(0, 2 * cfg.D)
    ax.axvline(cfg.D, color="grey", lw=0.5, ls=":")
    ax.set_xlabel(r"distance from the wall $x$ (m)")
    bx.set_xlabel(r"time since release $t$ (s)")
    legend_below(ax, y=-0.25, ncol=3, fontsize=6)
    handles = [plt.Line2D([], [], ls="", marker=MARK[c], color="k", ms=4,
                          label=OUT_SHORT[c]) for c in range(1, 7)]
    bx.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5,
              -0.25), ncol=3, fontsize=6, frameon=False)
    panel_label(ax, "a")
    panel_label(bx, "b")

    rows = []
    for ax, tag, lab, title in ((axs[1, 0], "", "c", "with Boyle feedback, "
                                 r"$S=%g$ L" % cfg.S),
                                (axs[1, 1], "nb_", "d",
                                 "without compressible gas, $S=0$")):
        for s in STRATEGIES:
            c = e["code_%s%d" % (tag, s)]
            p = np.bincount(c, minlength=len(OUTCOMES)) / c.size
            left = 0.0
            for o in (1, 2, 3, 0, 6, 5, 4):
                ax.barh(s, p[o], left=left, color=OUT_COLORS[o],
                        height=0.7, ec="w", lw=0.3)
                if p[o] > 0.09:
                    ax.text(left + p[o] / 2, s, "%.0f" % (100 * p[o]),
                            ha="center", va="center", fontsize=6,
                            color="w" if o in (4, 5) else "k")
                left += p[o]
            ps = e["strict_%s%d" % (tag, s)].mean()
            ax.barh(s, ps, left=0.0, height=0.7, fc="none", ec="k", lw=0.6,
                    hatch="//////")
            rows.append([title, STRATEGIES[s][0]] + list(p) + [ps])
        ax.set_yticks(list(STRATEGIES))
        ax.set_yticklabels([STRAT_LABEL[s] for s in STRATEGIES]
                           if lab == "c" else [STRATEGIES[s][0]
                                               for s in STRATEGIES],
                           fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("fraction of divers")
        handles = [Patch(color=OUT_COLORS[o], label=OUT_SHORT[o])
                   for o in (1, 2, 3, 0, 6, 5, 4)]
        handles.append(Patch(fc="none", ec="k", hatch="//////",
                             label="strict escape"))
        leg = ax.legend(handles=handles, loc="upper center",
                        bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=6,
                        frameon=False, title=title, handlelength=1.2,
                        columnspacing=0.9)
        leg.get_title().set_fontsize(6.5)
        panel_label(ax, lab, x=-0.42 if lab == "c" else -0.12)
    header = ["case", "strategy"] + [OUTCOMES[o] for o in OUTCOMES] + [
        "strict escape"]
    write_csv("fig03_outcomes", header, rows)

    save_figure(fig, "fig03_divers")
    plt.close(fig)


if __name__ == "__main__":
    main()
