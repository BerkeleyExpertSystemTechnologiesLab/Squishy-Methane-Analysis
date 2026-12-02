"""Typography, accessible colors and the scope label for exploratory figures."""

import matplotlib as mpl


EXPLORATORY = "EXPLORATORY – not pre-registered"
FONT = "DejaVu Sans"
COLORS = {
    "paper": "#F7F9FB",
    "ink": "#172637",
    "muted": "#526577",
    "dark": "#0B1421",
    "panel": "#111E2D",
    "light": "#EDF5FC",
    "soft": "#AABCD0",
    "grid": "#314457",
    "fixed": "#0072B2",
    "fixed_light": "#56B4E9",
    "adaptive": "#B65B00",
    "adaptive_light": "#FFBC51",
    "reserve": "#885DA6",
    "advantage": "#008866",
    "disadvantage": "#AD548C",
    "hardware": "#4C6D84",
}
PLUME_CMAP = "inferno"
AGE_CMAP = "cividis"
BAND_LABEL = "Adaptive lower error"
REVERSE_BAND_LABEL = "Fixed lower error"


def apply_style(*, dark=False):
    backdrop = COLORS["dark" if dark else "paper"]
    foreground = COLORS["light" if dark else "ink"]
    secondary = COLORS["soft" if dark else "muted"]
    mpl.rcParams.update({
        "font.family": FONT,
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "figure.facecolor": backdrop,
        "axes.facecolor": backdrop,
        "savefig.facecolor": backdrop,
        "text.color": foreground,
        "axes.labelcolor": foreground,
        "axes.edgecolor": secondary,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": secondary,
        "ytick.color": secondary,
        "grid.color": COLORS["grid"] if dark else "#DDE5EC",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "lines.linewidth": 2.1,
        "savefig.dpi": 165,
    })


def stamp(fig, *, dark=False):
    fig.text(0.986, 0.012, EXPLORATORY, ha="right", va="bottom",
             fontsize=7.2, color=COLORS["soft" if dark else "muted"])
