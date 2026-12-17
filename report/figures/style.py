"""Shared figure style for the report (publication look, readable when printed)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA", "blue_light": "#C9DAF0",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B", "green_dark": "#2E7D4F",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "grey": "#767676", "dark": "#272727",
    "teal": "#42949E", "violet": "#9A4D8E", "orange": "#D9822B", "gold": "#E3B505",
}
# Gesture colours match the RGB LED on the boards (shake red, circle green, flicks orange/purple).
GESTURE = {"idle": "#8C8C8C", "shake": "#B64342", "circle": "#2E7D4F",
           "flick_up": "#D9822B", "flick_down": "#9A4D8E", "everyday": "#8C8C8C"}
MODE = {"edge": PALETTE["blue_main"], "cloud": PALETTE["orange"], "hybrid": PALETTE["teal"]}
LABEL = {"idle": "idle", "shake": "shake", "circle": "circle",
         "flick_up": "flick up", "flick_down": "flick down"}
ORDER = ["shake", "circle", "flick_up", "flick_down", "idle"]


def apply(font=9):
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": font, "axes.titlesize": font + 1, "axes.labelsize": font,
        "xtick.labelsize": font - 0.5, "ytick.labelsize": font - 0.5, "legend.fontsize": font - 0.5,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
        "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "figure.dpi": 150, "savefig.dpi": 300,
    })


def save(fig, path):
    """Save as vector PDF (for LaTeX) and PNG (for README and checking)."""
    fig.savefig(path + ".pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path + ".png", bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close(fig)


def panel_label(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 2,
            fontweight="bold", va="bottom", ha="left")
