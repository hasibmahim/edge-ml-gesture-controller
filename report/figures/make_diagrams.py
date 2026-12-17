"""Architecture and message-flow diagrams for the report (vector, matplotlib).

Usage:  python report/figures/make_diagrams.py
"""

import os
import sys

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style  # noqa: E402
from style import PALETTE, plt  # noqa: E402

EDGE, CLOUD, GREY, DARK = PALETTE["blue_main"], PALETTE["orange"], "#6E6E6E", PALETTE["dark"]
LAYER_BG = {"sense": "#EEF3FA", "net": "#F3F3F3", "data": "#FBF4EA"}


def box(ax, x, y, w, h, title, body="", edge=DARK, face="white", lw=0.9, tsize=7.6, bsize=6.4, dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=face, ec=edge, lw=lw,
                       ls=(0, (3, 2)) if dashed else "-", mutation_aspect=1)
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=DARK)
        ax.text(x + w / 2, y + h - 0.052, body, ha="center", va="top", fontsize=bsize, color="#333333",
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=DARK)


def arrow(ax, a, b, color=DARK, lw=1.0, ls="-", head=6):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw,
                                 ls=ls, shrinkA=1, shrinkB=1))


def lab(ax, x, y, s, c):
    ax.text(x, y, s, fontsize=6.0, color=c, ha="center", va="center", linespacing=1.1,
            bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.95))


def architecture():
    fig = plt.figure(figsize=(7.2, 4.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1.67)
    ax.set_ylim(-0.075, 1)
    ax.axis("off")

    layers = [(0.01, 0.52, "sense", "1  Sensing and device layer", "Pico W #1 (gesture1) + TKJ HAT, held in the hand"),
              (0.61, 0.39, "net", "2  Network layer", "Wi-Fi 2.4 GHz hotspot, MQTT 3.1.1"),
              (1.08, 0.58, "data", "3  Data management and application layer", "laptop, Docker Compose")]
    for x, w, key, t, sub in layers:
        ax.add_patch(FancyBboxPatch((x, 0.02), w, 0.895, boxstyle="round,pad=0,rounding_size=0.015",
                                    fc=LAYER_BG[key], ec="#C9C9C9", lw=0.8))
        ax.text(x + 0.012, 0.985, t, fontsize=8.6, fontweight="bold", color=DARK, va="top")
        ax.text(x + 0.012, 0.947, sub, fontsize=6.6, color="#555555", va="top", style="italic")

    # sensing layer (boxes x 0.035-0.505)
    box(ax, 0.035, 0.765, 0.47, 0.115, "ICM-42670 6-axis IMU", "I²C 0x69 · 50 Hz · accel ±8 g · gyro ±1000 °/s")
    box(ax, 0.035, 0.575, 0.47, 0.15, "Motion-triggered segmenter",
        "|ω| > 60 °/s opens a 1.5 s window\n75 samples × 6 axes\n0.2 s pre-trigger, 0.3 s cooldown")
    box(ax, 0.035, 0.395, 0.27, 0.14, "Features + tree",
        "40 features (38 ms)\ndepth-5 tree, 9 leaves\n1.1 kB code, 69 µs", edge=EDGE, lw=1.5)
    box(ax, 0.325, 0.395, 0.18, 0.14, "SW2 button", "edge ⇄ cloud\n(or over MQTT)")
    box(ax, 0.035, 0.215, 0.47, 0.14, "Application logic",
        "acts if confidence ≥ 0.6\ntimes every window on the Pico\npublishes event, command, metrics")
    box(ax, 0.035, 0.04, 0.47, 0.135, "Local feedback (works offline)", "OLED 128×64 · RGB LED colour\nbuzzer beep")
    arrow(ax, (0.27, 0.765), (0.27, 0.725))
    arrow(ax, (0.17, 0.575), (0.17, 0.535), color=EDGE, lw=1.4)
    arrow(ax, (0.17, 0.395), (0.17, 0.355), color=EDGE, lw=1.4)
    arrow(ax, (0.415, 0.395), (0.415, 0.355))
    arrow(ax, (0.27, 0.215), (0.27, 0.175))

    # network layer (x 0.635-0.975)
    box(ax, 0.635, 0.215, 0.34, 0.665, "Mosquitto broker",
        "eclipse-mosquitto:2, port 1883\n\nTopics (dev = gesture1)\n"
        "gesture/dev/event\ngesture/dev/raw\ngesture/dev/label\n"
        "gesture/dev/metrics\ngesture/dev/mode\ngesture/dev/status\n"
        "iot/pico2/command\niot/pico2/telemetry\n\n"
        "status: retained + Last Will\n\nlocal network only:\nno TLS, no password (limitation)", tsize=8, bsize=6.4)
    box(ax, 0.635, 0.04, 0.34, 0.125, "Pico W #2 (lamp)",
        "flicks: Pico LED on / off\nRGB LED flashes the gesture colour")
    arrow(ax, (0.805, 0.215), (0.805, 0.165), color=EDGE, lw=1.4)

    # data layer (x 1.105-1.635)
    box(ax, 1.105, 0.765, 0.53, 0.115, "Cloud classifier (Python)",
        "same features.py + model.py as the Pico", edge=CLOUD, lw=1.5)
    box(ax, 1.105, 0.555, 0.16, 0.16, "Node-RED", "parse JSON,\ntag device,\nmode, gesture")
    box(ax, 1.29, 0.555, 0.16, 0.16, "InfluxDB 2.7", "gestures\nmetrics\ndevice_status")
    box(ax, 1.475, 0.555, 0.16, 0.16, "Grafana 11", "6-panel\ndashboard")
    box(ax, 1.105, 0.36, 0.53, 0.145, "Web console (pc/web_ui.py)",
        "live gesture, raw window, 40 features\nmode switch · lamp toggle · per-mode summary")
    box(ax, 1.105, 0.2, 0.53, 0.11, "Evaluation session (pc/session.py)", "labelled windows → results/live/*.csv")
    box(ax, 1.105, 0.04, 0.53, 0.115, "Training (offline, PC)",
        "capture.py → train.py → export_tree.py → model.py", dashed=True)
    arrow(ax, (1.265, 0.635), (1.29, 0.635), color=GREY)
    arrow(ax, (1.45, 0.635), (1.475, 0.635), color=GREY)

    # flows between layers: horizontal arrows through the gaps
    arrow(ax, (0.505, 0.65), (0.635, 0.65), color=CLOUD, lw=1.4, ls=(0, (4, 2)))
    lab(ax, 0.57, 0.695, "raw\n903 B", CLOUD)
    arrow(ax, (0.505, 0.31), (0.635, 0.31), color=EDGE, lw=1.4)
    lab(ax, 0.57, 0.355, "event\n≈ 70 B", EDGE)
    arrow(ax, (0.635, 0.25), (0.505, 0.25), color=CLOUD, lw=1.4, ls=(0, (4, 2)))
    lab(ax, 0.57, 0.205, "label\n≈ 40 B", CLOUD)
    arrow(ax, (0.975, 0.84), (1.105, 0.84), color=CLOUD, lw=1.4, ls=(0, (4, 2)))
    lab(ax, 1.04, 0.865, "raw", CLOUD)
    arrow(ax, (1.105, 0.79), (0.975, 0.79), color=CLOUD, lw=1.4, ls=(0, (4, 2)))
    lab(ax, 1.04, 0.765, "label", CLOUD)
    arrow(ax, (0.975, 0.635), (1.105, 0.635), color=GREY, lw=1.1)
    lab(ax, 1.04, 0.66, "#", GREY)
    arrow(ax, (0.975, 0.455), (1.105, 0.455), color=GREY, lw=1.1)
    lab(ax, 1.04, 0.48, "#", GREY)
    arrow(ax, (1.105, 0.41), (0.975, 0.41), color=GREY, lw=1.1)
    lab(ax, 1.04, 0.385, "mode", GREY)
    arrow(ax, (0.975, 0.255), (1.105, 0.255), color=GREY, lw=1.1)
    lab(ax, 1.04, 0.28, "metrics", GREY)

    for i, (c, ls, t) in enumerate(((EDGE, "-", "edge path: the Pico classifies and sends the result"),
                                    (CLOUD, (0, (4, 2)), "cloud path: the Pico sends the raw window"),
                                    (GREY, "-", "storage, dashboard, control (# = all topics)"))):
        x0 = 0.03 + i * 0.56
        ax.plot([x0, x0 + 0.05], [-0.04, -0.04], color=c, lw=1.6, ls=ls)
        ax.text(x0 + 0.06, -0.04, t, fontsize=6.3, va="center", color=DARK)
    style.save(fig, os.path.join(HERE, "fig_architecture"))


if __name__ == "__main__":
    style.apply()
    architecture()
