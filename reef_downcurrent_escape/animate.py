"""Animations: water exchange, the six strategies, and one diver.

Everything drawn from data comes from the model: water parcels are
advected by the model flow, divers are integrated with the model
equations, outcome colors are the model outcomes, and the streamlines
are contours of the model streamfunction. The reef wall (rock texture
and corals), the light shafts, the surface shimmer, the exhaled
bubbles and the shape of the diver symbol are decorative and play no
part in the computation; the bubbles are drawn rising at a fixed speed
from the diver's position.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa
import matplotlib.patheffects as pe  # noqa: E402

from .diver import initial_state, simulate  # noqa: E402
from .flow import rk4_tracers, streamfunction  # noqa: E402
from .params import (OUTCOMES, STRATEGIES, Config)  # noqa: E402
from .plotting import (BG, DIM, GOLD, OUT_NIGHT, OUT_SHORT,  # noqa: E402
                       PANEL, TEXT, night_style, render)

WATER = LinearSegmentedColormap.from_list(
    "water", ["#0a4f7a", "#063a5e", "#042a47", "#031d33", "#021324",
              "#010a15"])
ROCK = LinearSegmentedColormap.from_list(
    "rock", ["#1a120c", "#33251a", "#4d3a2a", "#6b5641", "#85735e"])
CORAL = ["#ff7f6e", "#ffb347", "#f06292", "#ba68c8", "#4dd0e1", "#ffd54f",
         "#81c784"]
GLOW = [pe.withStroke(linewidth=3, foreground=BG)]


def _fractal(shape, seed, smallest=2.0, largest=40.0, aniso=1.0):
    """Zero-mean fractal texture scaled to [-1, 1] (decorative only)."""
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.fftfreq(shape[1])[None, :]
    K = np.sqrt(kx ** 2 + (aniso * ky) ** 2)
    spec = np.where(K > 0, K, 1.0) ** -1.6
    spec *= np.exp(-(K * smallest) ** 2) * (1 - np.exp(-(K * largest) ** 2))
    spec[0, 0] = 0.0
    f = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=shape)) * spec))
    return f / np.abs(f).max()


class Scene:
    """Decorative ocean backdrop with a reef wall on the left."""

    def __init__(self, cfg, x_max, z_max, wall=5.0, seed=3):
        self.cfg, self.x_max, self.z_max, self.wall = cfg, x_max, z_max, wall
        nz, nx = 400, 600
        zz = np.linspace(0, 1, nz)[:, None]
        xx = np.linspace(0, 1, nx)[None, :]
        base = WATER(zz * np.ones_like(xx))[..., :3]
        rays = np.zeros((nz, nx))
        rng = np.random.default_rng(seed)
        for _ in range(9):
            x0, w, sl = rng.uniform(0.1, 1.0), rng.uniform(0.01, 0.04), \
                rng.uniform(-0.25, -0.05)
            rays += np.exp(-((xx - x0 - sl * zz) / w) ** 2) * \
                np.exp(-zz / 0.35) * rng.uniform(0.3, 1.0)
        base += 0.10 * rays[..., None] * np.array([0.6, 0.9, 1.0])
        self.bg = np.clip(base, 0, 1)
        # Reef wall: rock texture with a ragged face and corals.
        nzw, nxw = 400, 60
        tex = _fractal((nzw, nxw), seed + 1, smallest=1.5, largest=25)
        self.rock = ROCK(0.5 + 0.45 * tex)
        face = 0.6 * _fractal((nzw, 1), seed + 2, smallest=3,
                              largest=60)[:, 0]
        xw = np.linspace(-wall, 0, nxw)[None, :]
        zf = np.linspace(0, z_max, nzw)[:, None]
        edge = -0.9 + face[:, None]
        alpha = np.clip((edge - xw) * 3 + 1, 0, 1)
        shade = 0.55 + 0.45 * np.clip(-xw / wall, 0, 1)
        self.rock[..., :3] *= (1 - 0.6 * (1 - shade))[..., None] * \
            np.exp(-zf / (3 * z_max))[..., None] ** 0.4
        self.rock[..., 3] = alpha
        k = 34
        self.corals = (rng.uniform(-0.75 * wall, -1.1, k),
                       rng.uniform(0.5, z_max - 1, k),
                       rng.uniform(5, 22, k),
                       [CORAL[i % len(CORAL)] for i in rng.permutation(k)])

    def draw(self, ax):
        """Backdrop, wall and corals on an axes in metres."""
        ax.imshow(self.bg, extent=[-self.wall, self.x_max, self.z_max, 0],
                  aspect="auto", zorder=0, interpolation="bilinear")
        ax.imshow(self.rock, extent=[-self.wall, 0, self.z_max, 0],
                  aspect="auto", zorder=5, interpolation="bilinear")
        x, z, s, c = self.corals
        ax.scatter(x, z, s=s, c=c, alpha=0.5, lw=0, zorder=6,
                   marker="h")
        ax.scatter(x + 0.3, z - 0.3, s=np.array(s) * 0.25, c="w",
                   alpha=0.25, lw=0, zorder=6)
        ax.axhline(0, color="#bfe9ff", lw=1.2, alpha=0.8, zorder=7)
        ax.set_xlim(-self.wall, self.x_max)
        ax.set_ylim(self.z_max, -0.6)


def _depth_lines(ax, cfg, label):
    """Dashed safety-stop and depth-limit lines; returns a legend handle."""
    for zz in (cfg.z_safe, cfg.z_max):
        ax.axhline(zz, color="#ff8a65", lw=0.7, ls=(0, (4, 4)), alpha=0.7,
                   zorder=7)
    return plt.Line2D([], [], color="#ff8a65", lw=1.0, ls=(0, (4, 4)),
                      label=label)


def _streamlines(ax, cfg, t, x_max, z_max, coll=None):
    x = np.linspace(0, min(x_max, 2 * cfg.D), 160)
    z = np.linspace(0, z_max, 110)
    X, Z = np.meshgrid(x, z)
    psi = streamfunction(cfg, X, Z, t)
    lev = np.linspace(-0.9, 0.9, 12) * cfg.U0 * cfg.D / np.pi
    if coll is not None:
        coll.remove()
    return ax.contour(x, z, psi, levels=lev, colors="#9fdcff",
                      linewidths=0.5, alpha=0.22, zorder=2)


# ------------------------------------------------------------ water
def water_exchange(name="anim01_water_exchange", periods=3.0, n=5000,
                   fps=24):
    """Water parcels of the two cells mixing through the lobes."""
    night_style()
    cfg = Config()
    rng = np.random.default_rng(1)
    x = rng.uniform(0.3, 2 * cfg.D - 0.3, n)
    z = rng.uniform(0.3, cfg.D - 0.3, n)
    wall_cell = x < cfg.D
    col = np.where(wall_cell[:, None], np.array(to_rgba("#5ee7ff")),
                   np.array(to_rgba("#ffb454")))
    dt_f = 1.0
    nfr = int(periods * cfg.period / dt_f)
    n_trail = 4
    hist = [(x.copy(), z.copy())]

    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_axes([0.07, 0.16, 0.88, 0.66])
    scene = Scene(cfg, 2 * cfg.D, cfg.D + 1)
    scene.draw(ax)
    h_depth = _depth_lines(ax, cfg, "%g m safety-stop band" % cfg.z_safe)
    ax.set_ylim(cfg.D + 1, -0.6)
    ax.set_xlabel(r"distance from the wall $x$ (m)")
    ax.set_ylabel(r"depth $z$ (m)")
    lc = LineCollection([], linewidths=1.0, zorder=9)
    ax.add_collection(lc)
    pts = ax.scatter(x, z, s=1.6, c=col, lw=0, zorder=10)
    fig.text(0.07, 0.94, "Water trading places through lobes",
             fontsize=19, color=TEXT, weight="bold")
    fig.text(0.07, 0.895, r"Pulsed downcurrent at a reef wall, "
             r"$U_0=%g$ m s$^{-1}$, $\epsilon=%g$, $T=%g$ s: parcels "
             r"start in the wall cell (cyan) or the offshore cell (amber)"
             % (cfg.U0, cfg.eps, cfg.period), fontsize=11, color=DIM)
    dot = dict(ls="", marker="o", ms=8)
    handles = [
        plt.Line2D([], [], color="#5ee7ff",
                   label="water that starts in the wall cell", **dot),
        plt.Line2D([], [], color="#ffb454",
                   label="water that starts in the offshore cell", **dot),
        plt.Line2D([], [], color="#9fdcff", lw=1.2, alpha=0.6,
                   label="streamlines (instantaneous)"), h_depth]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=10.5,
               frameon=False, bbox_to_anchor=(0.5, 0.005), labelcolor=TEXT)
    clock = ax.text(0.99, 1.02, "", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=11, color=TEXT)
    frac = ax.text(0.01, 1.02, "", transform=ax.transAxes, ha="left",
                   va="bottom", fontsize=11, color="#5ee7ff")
    state = dict(x=x, z=z, t=0.0, cs=_streamlines(ax, cfg, 0.0, 2 * cfg.D,
                                                  cfg.D))

    def frame(k):
        while len(hist) <= k:
            t0 = (len(hist) - 1) * dt_f
            xn, zn = rk4_tracers(cfg, state["x"], state["z"], t0,
                                 t0 + dt_f, 0.5)
            state["x"], state["z"] = xn, zn
            hist.append((xn.copy(), zn.copy()))
        xk, zk = hist[k]
        pts.set_offsets(np.column_stack([xk, zk]))
        segs, cols = [], []
        for j in range(1, n_trail):
            if k - j < 0:
                break
            xa, za = hist[k - j]
            xb, zb = hist[k - j + 1]
            segs.append(np.stack([np.column_stack([xa, za]),
                                  np.column_stack([xb, zb])], axis=1))
            c = col.copy()
            c[:, 3] = 0.35 * (1 - j / n_trail)
            cols.append(c)
        if segs:
            lc.set_segments(np.concatenate(segs))
            lc.set_color(np.concatenate(cols))
        t = k * dt_f
        state["cs"] = _streamlines(ax, cfg, t, 2 * cfg.D, cfg.D,
                                   state["cs"])
        clock.set_text(r"$t=%5.0f$ s   (%.2f periods)"
                       % (t, t / cfg.period))
        mix = np.mean(xk[wall_cell] > cfg.D)
        frac.set_text("wall-cell water now offshore: %4.1f%%" % (100 * mix))
        return pts,

    render(fig, frame, nfr, name, fps=fps)
    plt.close(fig)


# ------------------------------------------------------------ divers
def _ensemble_subset(cfg, n, seed, t_show, record_s):
    """Tracks of ``n`` divers drawn from the cached 20 000-diver ensemble.

    The same divers are used for every strategy. Their outcomes are
    recomputed and checked against the cache, so what the animation
    shows is part of the ensemble behind the statistics.
    """
    from .io import load_cache
    e = load_cache("ensembles")
    Y0, t0 = e["Y0"], e["t0"]
    N = t0.size
    idx = np.sort(np.random.default_rng(seed).choice(N, n, replace=False))
    rec = int(round(record_s / cfg.dt))
    out = {}
    for s in STRATEGIES:
        r = simulate(cfg, Y0[:, idx], t0[idx], s, record=rec, t_max=t_show)
        full = simulate(cfg, Y0[:, idx], t0[idx], s)
        if not np.array_equal(full["code"], e["code_%d" % s][idx]):
            raise RuntimeError("subset outcomes differ from the cache; "
                               "rerun compute_ensembles.py")
        out[s] = (r["track"], full["code"], full["t_exit"],
                  e["code_%d" % s], e["strict_%d" % s])
    return out, N


def _outcome_bar(ax, y, shares, h=0.32):
    """One stacked bar of outcome shares at height ``y``; returns patches."""
    order = (1, 2, 3, 0, 6, 5, 4)
    left, bars = 0.0, []
    for o in order:
        b = ax.barh(y, shares[o], left=left, height=h, color=OUT_NIGHT[o],
                    lw=0)[0]
        bars.append((o, b))
        left += shares[o]
    return bars


def strategies(name="anim02_strategies", n=240, t_show=360.0, fps=24):
    """Divers from the 20 000-diver ensemble under the six strategies.

    Each panel shows the same ``n`` divers, drawn at random from the
    ensemble of ``compute_ensembles.py``, colored by their final
    outcome. The bar in each panel compares the outcome shares of the
    whole ensemble (top, with the 95% Wilson interval of the escape
    probability) with those of the divers shown that have already
    reached their outcome (bottom, filling as the run proceeds).
    """
    from .diagnostics import wilson
    night_style()
    cfg = Config()
    step = 0.75
    tracks, N = _ensemble_subset(cfg, n, 5, t_show, record_s=step)
    nfr = int(t_show / step) + 1
    x_max, z_max = 2 * cfg.D, cfg.z_max + 2
    fig = plt.figure(figsize=(12.8, 8.4))
    fig.text(0.04, 0.962, "Six ways out of a downcurrent", fontsize=19,
             color=TEXT, weight="bold")
    fig.text(0.04, 0.905, "%d of the %s divers of the ensemble, released "
             "on the wall face at 6 to 14 m; color = how each one ends.\n"
             "Under each panel: outcome shares of the whole ensemble (top "
             "bar) and of the divers shown so far (bottom bar)."
             % (n, format(N, ",").replace(",", " ")),
             fontsize=10, color=DIM, linespacing=1.4)
    axs, pts, lcs, live = [], [], [], []
    for i, s in enumerate(STRATEGIES):
        r, c = divmod(i, 3)
        x0 = 0.05 + c * 0.315
        yb = 0.615 - r * 0.415
        ax = fig.add_axes([x0, yb, 0.29, 0.24])
        Scene(cfg, x_max, z_max, wall=4.0, seed=3 + i).draw(ax)
        for zz in (cfg.z_safe, cfg.z_max):
            ax.axhline(zz, color="#ff8a65", lw=0.6, ls=(0, (4, 4)),
                       alpha=0.7, zorder=7)
        ax.set_title(STRATEGIES[s][0] + "  " + STRATEGIES[s][1],
                     loc="left", fontsize=11.5, color=TEXT, pad=3)
        ax.tick_params(labelsize=8)
        ax.set_xlabel(r"$x$ (m)", fontsize=8.5, labelpad=0)
        if c == 0:
            ax.set_ylabel(r"depth $z$ (m)", fontsize=9)
        code = tracks[s][1]
        cols = np.array([to_rgba(OUT_NIGHT[k]) for k in code])
        lc = LineCollection([], linewidths=0.8, zorder=9)
        ax.add_collection(lc)
        p = ax.scatter([], [], s=12, lw=0.4, edgecolors="w", zorder=10)
        # Statistics: ensemble bar and live bar of the divers shown.
        bx = fig.add_axes([x0 + 0.06, yb - 0.085, 0.23, 0.03])
        bx.set_facecolor(PANEL)
        for sp in bx.spines.values():
            sp.set_visible(False)
        bx.set_xlim(0, 1)
        bx.set_ylim(-0.5, 1.5)
        bx.set_xticks([])
        bx.set_yticks([])
        ens = tracks[s][3]
        k_esc = np.isin(ens, (1, 2, 3)).sum()
        lo, hi = wilson(k_esc, ens.size)
        _outcome_bar(bx, 1.0, np.bincount(ens, minlength=7) / ens.size)
        lb = _outcome_bar(bx, 0.0, np.zeros(7))
        strict = tracks[s][4]
        bx.text(-0.02, 1.0, "all %s" % format(ens.size, ",").replace(
            ",", " "), fontsize=7.5, color=DIM, va="center", ha="right")
        bx.text(-0.02, 0.0, "shown", fontsize=7.5, color=DIM,
                va="center", ha="right")
        fig.text(x0, yb - 0.095, "all: escape %.2f%% [%.2f, %.2f]; strict "
                 "escape %.2f%%" % (100 * k_esc / ens.size, 100 * lo,
                                    100 * hi, 100 * strict.mean()),
                 fontsize=8, color=TEXT, va="top", ha="left")
        lt = fig.text(x0, yb - 0.118, "", fontsize=8, color=TEXT,
                      va="top", ha="left")
        axs.append(ax)
        pts.append((p, cols))
        lcs.append(lc)
        live.append((lb, lt))
    handles = [plt.Line2D([], [], ls="", marker="o", ms=7,
                          color=OUT_NIGHT[k], label=OUT_SHORT[k])
               for k in (1, 2, 3, 4, 5, 6)]
    handles.append(plt.Line2D([], [], color="#ff8a65", lw=1.0,
                              ls=(0, (4, 4)), label="5 m and 40 m"))
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, 0.0),
               labelcolor=TEXT)
    clock = fig.text(0.96, 0.962, "", ha="right", fontsize=13, color=TEXT)
    n_trail = 12

    def frame(k):
        for s, ax in zip(STRATEGIES, axs):
            tr, code, t_exit = tracks[s][:3]
            kk = min(k, tr.shape[0] - 1)
            xk, zk = tr[kk, 0], tr[kk, 2]
            ok_now = np.isfinite(xk)
            p, cols = pts[s]
            p.set_offsets(np.column_stack([xk[ok_now], zk[ok_now]]))
            p.set_color(cols[ok_now])
            segs, cc = [], []
            for j in range(1, n_trail):
                a, b = kk - j, kk - j + 1
                if a < 0:
                    break
                ok = np.isfinite(tr[a, 0]) & np.isfinite(tr[b, 0])
                segs.append(np.stack([
                    np.column_stack([tr[a, 0, ok], tr[a, 2, ok]]),
                    np.column_stack([tr[b, 0, ok], tr[b, 2, ok]])], axis=1))
                c = cols[ok].copy()
                c[:, 3] = 0.55 * (1 - j / n_trail)
                cc.append(c)
            if segs:
                lcs[s].set_segments(np.concatenate(segs))
                lcs[s].set_color(np.concatenate(cc))
            done = t_exit <= k * step
            share = np.bincount(code[done], minlength=7) / len(code)
            lb, lt = live[s]
            left = 0.0
            for o, bar in lb:
                bar.set_x(left)
                bar.set_width(share[o])
                left += share[o]
            good = np.isin(code[done], (1, 2, 3)).sum()
            lt.set_text("shown: %d escaped of %d resolved"
                        % (good, done.sum()))
        clock.set_text(r"$t=%5.1f$ s since release" % (k * step))
        return []

    render(fig, frame, nfr, name, fps=fps)
    plt.close(fig)


def _diver_glyph(ax, color):
    """A small diver symbol: body, head, tank and fins (decorative)."""
    body, = ax.plot([], [], color=color, lw=4.2, solid_capstyle="round",
                    zorder=12)
    tank, = ax.plot([], [], color="#d0d6dc", lw=2.6,
                    solid_capstyle="round", zorder=11)
    head = ax.scatter([], [], s=34, color=color, zorder=13, lw=0)
    fin, = ax.plot([], [], color="#1b1b1b", lw=2.2, zorder=12)
    return body, tank, head, fin


def _place_glyph(g, x, z, vx, vz, size=1.6):
    body, tank, head, fin = g
    ang = np.arctan2(vz, vx) if np.hypot(vx, vz) > 0.05 else 0.0
    ex, ez = np.cos(ang), np.sin(ang)
    nx, nz = -ez, ex
    hx, hz = x + 0.5 * size * ex, z + 0.5 * size * ez
    tx, tz = x - 0.5 * size * ex, z - 0.5 * size * ez
    body.set_data([tx, hx], [tz, hz])
    tank.set_data([tx + 0.25 * nx, hx - 0.3 * ex + 0.25 * nx],
                  [tz + 0.25 * nz, hz - 0.3 * ez + 0.25 * nz])
    head.set_offsets([[hx + 0.2 * ex, hz + 0.2 * ez]])
    fx, fz = tx - 0.5 * size * ex, tz - 0.5 * size * ez
    fin.set_data([tx, fx + 0.3 * nx, fx - 0.3 * nx, tx],
                 [tz, fz + 0.3 * nz, fz - 0.3 * nz, tz])


def one_diver(name="anim03_one_diver", fps=24, t_show=240.0, x0=3.0,
              z0=10.0):
    """One diver, six choices: paths in the wall plane and depth gauge."""
    night_style()
    cfg = Config()
    rec = int(round(0.5 / cfg.dt))
    runs = {}
    for s in STRATEGIES:
        Y0 = initial_state(cfg, x0, 1.0, z0, 0.0)
        r = simulate(cfg, Y0, 0.0, s, record=rec, t_max=t_show)
        full = simulate(cfg, Y0, 0.0, s)
        runs[s] = (r["track"][:, :, 0], int(full["code"][0]),
                   float(full["t_exit"][0]), float(full["gas"][0]))
    nfr = int(t_show / 0.5) + 1
    fig = plt.figure(figsize=(12.8, 7.2))
    fig.text(0.05, 0.94, "One diver, six choices", fontsize=19, color=TEXT,
             weight="bold")
    fig.text(0.05, 0.91, r"Released at $x_0=%g$ m from the wall, "
             r"$z_0=%g$ m deep, as the downcurrent pulls; colored lines "
             r"are the six strategies" % (x0, z0), fontsize=11, color=DIM)
    fig.text(0.05, 0.875, "S3 and S5 swim along the wall, out of the "
             "plane shown; their paths here are the in-plane part.",
             fontsize=9.5, color=DIM)
    ax = fig.add_axes([0.05, 0.22, 0.55, 0.61])
    Scene(cfg, 2 * cfg.D, cfg.z_max + 2, wall=4.0, seed=9).draw(ax)
    h_depth = _depth_lines(ax, cfg, "")
    cs = _streamlines(ax, cfg, 0.0, 2 * cfg.D, cfg.z_max + 2)
    ax.set_xlabel(r"distance from the wall $x$ (m)")
    ax.set_ylabel(r"depth $z$ (m)")
    gx = fig.add_axes([0.67, 0.22, 0.3, 0.61])
    gx.set_facecolor("#03101f")
    gx.set_xlim(0, t_show)
    gx.set_ylim(cfg.z_max + 2, 0)
    gx.axhline(cfg.z_safe, color="#ff8a65", lw=0.7, ls=(0, (4, 4)))
    gx.axhline(cfg.z_max, color="#ff8a65", lw=0.7, ls=(0, (4, 4)))
    gx.set_xlabel(r"time $t$ (s)")
    gx.set_ylabel(r"depth $z$ (m)")
    night = {0: "#cfd8dc", 1: "#ff7043", 2: "#ce93d8", 3: "#69f0ae",
             4: "#ffca28", 5: "#4fc3f7"}
    lines, glyphs, gl, labs, bub = {}, {}, {}, {}, {}
    rng = np.random.default_rng(0)
    for i, s in enumerate(STRATEGIES):
        c = night[s]
        lines[s], = ax.plot([], [], color=c, lw=1.4, alpha=0.9, zorder=9)
        glyphs[s] = _diver_glyph(ax, c)
        gl[s], = gx.plot([], [], color=c, lw=1.5)
        bub[s] = (ax.scatter([], [], s=6, facecolors="none",
                             edgecolors="#e0f7ff", lw=0.6, alpha=0.7,
                             zorder=8), rng.uniform(0, 1, 12))
    width = 38
    handles = [plt.Line2D([], [], color=night[s], lw=2.2,
                          label=" " * width) for s in STRATEGIES]
    h_depth.set_label("%g m safety stop, %g m limit"
                      % (cfg.z_safe, cfg.z_max))
    leg = fig.legend(handles=handles + [h_depth], loc="lower center",
                     ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005),
                     handlelength=1.6, columnspacing=1.2,
                     prop=dict(family="DejaVu Sans Mono", size=9.5))
    for txt, s in zip(leg.get_texts(), STRATEGIES):
        txt.set_color(night[s])
        labs[s] = txt
    leg.get_texts()[-1].set_color(TEXT)
    short = {0: "passive", 1: "swim up", 2: "BCD only", 3: "along wall",
             4: "offshore", 5: "wall + BCD"}
    done_txt = {0: "unresolved", 1: "escaped up", 2: "escaped sideways",
                3: "escaped offshore", 4: "too deep", 5: "rapid ascent",
                6: "out of gas"}
    tt = np.arange(nfr) * 0.5

    def frame(k):
        nonlocal cs
        t = k * 0.5
        cs = _streamlines(ax, cfg, t, 2 * cfg.D, cfg.z_max + 2, cs)
        for s in STRATEGIES:
            tr, code, t_exit, gas = runs[s]
            kk = min(k, tr.shape[0] - 1)
            ok = np.isfinite(tr[:kk + 1, 0])
            lines[s].set_data(tr[:kk + 1, 0][ok], tr[:kk + 1, 2][ok])
            gl[s].set_data(tt[:kk + 1][ok], tr[:kk + 1, 2][ok])
            j = np.where(ok)[0][-1]
            _place_glyph(glyphs[s], tr[j, 0], tr[j, 2], tr[j, 3],
                         tr[j, 5])
            sc, ph = bub[s]
            if t < t_exit:
                age = (t / 4.0 + ph) % 1.0
                bx = tr[j, 0] + 0.6 * np.sin(6 * ph + t)
                bz = tr[j, 2] - 0.7 - 6.0 * age
                sc.set_offsets(np.column_stack([bx, np.maximum(bz, 0)]))
            else:
                sc.set_offsets(np.zeros((0, 2)))
            bar = cfg.to_bar(tr[j, 7])
            status = ("%s, %.0f bar" % (done_txt[code], cfg.to_bar(gas))
                      if t >= t_exit else
                      "%4.1f m, %3.0f bar" % (tr[j, 2], bar))
            labs[s].set_text(("%s %s: %s" % (STRATEGIES[s][0], short[s],
                                             status)).ljust(width))
        return []

    render(fig, frame, nfr, name, fps=fps)
    plt.close(fig)
