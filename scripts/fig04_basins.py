"""Figure 4: exit basins.

Outcome of every release point of the plane y = 0 (pulsation phase 0,
diver moving with the water) for the six strategies, with the basin
entropy S_b, the boundary basin entropy S_bb and the uncertainty
exponent alpha of each map.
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
from reef_downcurrent_escape.plotting import (OUT_CMAP, OUT_COLORS,  # noqa
                                              OUT_SHORT, STRAT_LABEL,
                                              panel_label, style)


def main():
    style()
    cfg = Config()
    b = load_cache("basins")
    u = load_cache("uncertainty")
    x, z = b["x"], b["z"]
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 9.4), sharex=True,
                            sharey=True,
                            gridspec_kw=dict(hspace=0.62, wspace=0.12))
    rows = []
    for s, ax, lab in zip(STRATEGIES, axs.ravel(), "abcdef"):
        c = b["code_%d" % s]
        ax.pcolormesh(x, z, c, cmap=OUT_CMAP, vmin=-0.5, vmax=6.5,
                      shading="auto", rasterized=True)
        ax.axvline(cfg.D, color="w", lw=0.4, ls=":")
        ax.set_ylim(z[-1], z[0])
        ax.tick_params(labelbottom=True)
        Sb, Sbb, al = float(b["Sb_%d" % s]), float(b["Sbb_%d" % s]), \
            float(u["alpha_%d" % s])
        share = np.bincount(c.ravel(), minlength=7) / c.size
        handles = [Patch(color=OUT_COLORS[o], label=OUT_SHORT[o])
                   for o in range(7) if share[o] > 0]
        leg = ax.legend(handles=handles, loc="upper center",
                        bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=6,
                        frameon=False, handlelength=1.2, columnspacing=1.0,
                        title="%s;  " % STRAT_LABEL[s]
                        + r"$S_b=%.3f$, $S_{bb}=%.2f$, $\alpha=%.2f$"
                        % (Sb, Sbb, al))
        leg.get_title().set_fontsize(6.8)
        panel_label(ax, lab, x=-0.1)
        rows.append((STRATEGIES[s][0], Sb, Sbb, float(b["fb_%d" % s]), al)
                    + tuple(share))
    for ax in axs[:, 0]:
        ax.set_ylabel(r"release depth $z_0$ (m)")
    for ax in axs.ravel():
        ax.set_xlabel(r"release distance from the wall $x_0$ (m)",
                      fontsize=7)
    save_figure(fig, "fig04_basins")
    plt.close(fig)
    write_csv("fig04_basins", ["strategy", "S_b", "S_bb",
                               "boundary_box_fraction", "alpha"]
              + ["share_" + OUTCOMES[o].replace(" ", "_") for o in
                 OUTCOMES], rows)
    write_csv("fig04_uncertainty", ["strategy", "delta_m", "fraction"],
              [(STRATEGIES[s][0], d, f) for s in STRATEGIES
               for d, f in zip(u["deltas"], u["f_%d" % s])])


if __name__ == "__main__":
    main()
