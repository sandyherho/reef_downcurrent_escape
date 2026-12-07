"""Figure style, colors and the animation encoder."""

import os
import subprocess

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# Okabe-Ito colors.
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
         purple="#CC79A7", sky="#56B4E9", yellow="#F0E442", black="#000000",
         grey="#7f7f7f")

# Strategies S0 ... S5.
STRAT_COLORS = {0: "#4d4d4d", 1: C["red"], 2: C["purple"], 3: C["green"],
                4: C["orange"], 5: C["blue"]}
STRAT_LS = {0: ":", 1: "-", 2: "--", 3: "-", 4: "-.", 5: "-"}
STRAT_LABEL = {0: "S0 passive", 1: "S1 swim up", 2: "S2 compensator",
               3: "S3 along wall", 4: "S4 offshore",
               5: "S5 along wall + comp."}

# Outcomes 0 ... 6: escapes in greens and blues, harm in warm colors.
OUT_COLORS = ["#bdbdbd",   # unresolved
              "#56B4E9",   # escaped upward
              "#009E73",   # escaped along the wall
              "#7fc97f",   # escaped offshore
              "#3b1f5e",   # too deep
              "#D55E00",   # rapid ascent
              "#F0E442"]   # out of gas
OUT_CMAP = ListedColormap(OUT_COLORS)
OUT_SHORT = ["unresolved", "up", "along wall", "offshore", "too deep",
             "rapid ascent", "out of gas"]

# Night palette of the animations.
BG = "#020814"
PANEL = "#03101f"
TEXT = "#e6f1fb"
DIM = "#8aa3bd"
GOLD = "#f5c451"
OUT_NIGHT = ["#9aa7b5", "#7fdcff", "#45f0a8", "#b8f5a0", "#a66cff",
             "#ff6a3d", "#ffe45c"]

# Water: deep blue to turquoise, for speed and FTLE.
SEA = LinearSegmentedColormap.from_list(
    "sea", ["#020814", "#04203f", "#0b4a78", "#1683a6", "#3fc1c9",
            "#b6f0e8", "#ffffff"])
FTLE_CMAP = LinearSegmentedColormap.from_list(
    "ftle", ["#ffffff", "#c6dbef", "#6baed6", "#2171b5", "#08306b",
             "#041634"])


def style():
    """Apply the journal figure style."""
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7,
        "legend.frameon": False,
        "lines.linewidth": 1.1,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })


def night_style():
    """Style of the animations (dark background)."""
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 11,
        "axes.edgecolor": DIM,
        "axes.labelcolor": TEXT,
        "xtick.color": DIM,
        "ytick.color": DIM,
        "text.color": TEXT,
        "axes.linewidth": 0.6,
        "savefig.facecolor": BG,
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
    })


def panel_label(ax, s, x=-0.12, y=1.03):
    """Bold panel label, such as (a), in axes coordinates."""
    ax.text(x, y, "(%s)" % s, transform=ax.transAxes, fontweight="bold",
            fontsize=9, va="bottom", ha="left")


def legend_below(ax, y=-0.24, ncol=2, **kw):
    """Legend centered under an axes, outside its frame."""
    opts = dict(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
                frameon=False, fontsize=6.5, handlelength=2.0,
                columnspacing=1.4, handletextpad=0.5, borderaxespad=0.0)
    opts.update(kw)
    return ax.legend(**opts)


def depth_axis(ax, D=None):
    """Depth increasing downward, with the sea surface on top."""
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_ylabel(r"depth $z$ (m)")


def save_animation(anim, mp4_path, gif_path, fps=24, gif_fps=12,
                   gif_width=720):
    """Write an MP4 with FFmpeg and a palette-optimized GIF from it."""
    anim.save(mp4_path, fps=fps, dpi=100,
              savefig_kwargs={"facecolor": BG},
              extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p",
                          "-preset", "veryfast", "-crf", "20"])
    vf = ("fps=%d,scale=%d:-1:flags=lanczos,split[s0][s1];"
          "[s0]palettegen=max_colors=192[p];[s1][p]paletteuse="
          "dither=bayer:bayer_scale=4" % (gif_fps, gif_width))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4_path,
                    "-vf", vf, gif_path], check=True)


def render(fig, frame, n_frames, name, fps=24, gif_fps=12, gif_width=720):
    """Encode an animation, or preview a few frames as PNG.

    If the environment variable ``REEF_PREVIEW`` holds comma-separated
    frame numbers, only those frames are drawn and saved as
    ``outputs/animations/<name>_<frame>.png``.
    """
    from matplotlib.animation import FuncAnimation

    from .io import path
    sel = os.environ.get("REEF_PREVIEW")
    if sel:
        for k in sorted(int(s) for s in sel.split(",")):
            frame(k)
            fig.savefig(path("animations", "%s_%04d.png" % (name, k)),
                        dpi=100, facecolor=fig.get_facecolor())
        return
    anim = FuncAnimation(fig, frame, frames=n_frames, blit=False)
    save_animation(anim, path("animations", name + ".mp4"),
                   path("animations", name + ".gif"), fps=fps,
                   gif_fps=gif_fps, gif_width=gif_width)


def outcome_shares(codes, n_out=7):
    """Fractions of each outcome in an array of exit codes."""
    c = np.asarray(codes).ravel()
    return np.bincount(c, minlength=n_out) / max(c.size, 1)
