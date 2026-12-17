"""Make every data figure in the report from the CSV files in data/ and results/.

Usage:  python report/figures/make_figures.py
Each figure is written as <name>.pdf (for LaTeX) and <name>.png next to this file.
"""

import csv
import glob
import json
import os
import random
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import style  # noqa: E402
from style import GESTURE, LABEL, MODE, ORDER, PALETTE, plt  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = HERE
N, RATE, PRE = 75, 50, 10


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


TRAIN = [os.path.join(ROOT, "data", n) for n in ("m1_s2.csv", "m1_s3.csv")]  # the training sessions


def n_train():
    return sum(1 for p in TRAIN for line in open(p) if line.strip())


def load_windows(paths):
    by = {}
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.reader(f):
                if r:
                    by.setdefault(r[1], []).append(np.array(r[2:], dtype=float).reshape(6, N))
    return by


# ---------------------------------------------------------------- gestures
def fig_gestures():
    data = load_windows(TRAIN)
    t = (np.arange(N) - PRE) / RATE
    fig, axes = plt.subplots(2, 5, figsize=(7.1, 3.2), sharex=True, sharey="row")
    axis_col = [PALETTE["blue_main"], PALETTE["red_strong"], PALETTE["green_dark"]]
    for j, cls in enumerate(ORDER):
        w = np.stack(data[cls])
        ax = axes[0, j]
        for k in range(3):
            med = np.median(w[:, k], axis=0)
            q1, q3 = np.percentile(w[:, k], [25, 75], axis=0)
            ax.fill_between(t, q1, q3, color=axis_col[k], alpha=0.18, lw=0)
            ax.plot(t, med, color=axis_col[k], lw=1.1)
        # Rotation speed |w|: the quantity the onset gate uses. Median and IQR, plus 5 single windows.
        ax = axes[1, j]
        mag = np.sqrt((w[:, 3:] ** 2).sum(axis=1))
        for i in np.linspace(0, len(mag) - 1, min(5, len(mag))).astype(int):
            ax.plot(t, mag[i], color=GESTURE[cls], lw=0.5, alpha=0.35)
        q1, med, q3 = np.percentile(mag, [25, 50, 75], axis=0)
        ax.fill_between(t, q1, q3, color=GESTURE[cls], alpha=0.25, lw=0)
        ax.plot(t, med, color=GESTURE[cls], lw=1.4)
        ax.axhline(60, color=PALETTE["dark"], lw=0.7, ls=(0, (3, 2)))
        for ax in axes[:, j]:
            ax.axvline(0, color=PALETTE["grey"], lw=0.7, ls=(0, (2, 2)))
        axes[0, j].set_title("%s (n=%d)" % (LABEL[cls], len(data[cls])), color=GESTURE[cls], loc="center")
    axes[0, 0].set_ylabel("Acceleration (g)")
    axes[1, 0].set_ylabel("Rotation speed |ω| (°/s)")
    axes[1, 0].set_ylim(0, 520)
    for ax in axes[1]:
        ax.set_xlabel("Time from onset (s)")
        ax.set_xticks([0, 0.5, 1.0])
    axes[1, 4].text(1.28, 75, "onset gate 60 °/s", fontsize=6.5, color=PALETTE["dark"], ha="right", va="bottom")
    axes[0, 0].text(-0.17, 1.9, "x", color=axis_col[0], fontsize=8, fontweight="bold")
    axes[0, 0].text(0.05, 1.9, "y", color=axis_col[1], fontsize=8, fontweight="bold")
    axes[0, 0].text(0.27, 1.9, "z", color=axis_col[2], fontsize=8, fontweight="bold")
    axes[0, 0].set_ylim(-2.6, 2.6)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.6)
    style.save(fig, os.path.join(OUT, "fig_gestures"))


# ---------------------------------------------------------------- depth and baselines
def fig_depth():
    depth = read_csv(os.path.join(RES, "depth_results.csv"))
    base = read_csv(os.path.join(RES, "baselines.csv"))
    bench = {int(r["depth"]): r for r in read_csv(os.path.join(RES, "bench.csv"))}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.35, 1]})

    names = ["majority\nclass", "rotation\nthreshold"] + ["tree d=%s" % r["depth"] for r in depth]
    f1 = [float(base[0]["macro_f1"]), float(base[1]["macro_f1"])] + [float(r["macro_f1"]) for r in depth]
    acc = [float(base[0]["accuracy"]), float(base[1]["accuracy"])] + [float(r["accuracy"]) for r in depth]
    x = np.arange(len(names))
    cols = [PALETTE["neutral"], PALETTE["red_2"]] + [PALETTE["blue_light"], PALETTE["blue_main"], PALETTE["blue_secondary"]]
    bw = 0.38
    b1 = a.bar(x - bw / 2, acc, bw, color=cols, edgecolor=PALETTE["dark"], lw=0.6, alpha=0.55, hatch="///")
    b2 = a.bar(x + bw / 2, f1, bw, color=cols, edgecolor=PALETTE["dark"], lw=0.6)
    for bars in (b1, b2):
        for r in bars:
            a.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015, "%.2f" % r.get_height(),
                   ha="center", va="bottom", fontsize=6.8)
    a.axhline(0.80, color=PALETTE["red_strong"], lw=0.9, ls=(0, (4, 2)))
    a.set_xticks(x, names)
    a.set_ylim(0, 1.12)
    n = n_train()
    a.set_ylabel("Score (5-fold CV, n=%d)" % n)
    a.set_title("Recognition quality", loc="left")
    usable = plt.Line2D([], [], color=PALETTE["red_strong"], lw=0.9, ls=(0, (4, 2)))
    a.legend([b1[3], b2[3], usable], ["accuracy", "macro-F1", "usable (F1 0.80)"], loc="upper left",
             bbox_to_anchor=(0.0, 1.03), ncol=3, handlelength=1.2, fontsize=7, columnspacing=1.0)
    style.panel_label(a, "a", x=-0.13)

    ds = [int(r["depth"]) for r in depth]
    code = [int(r["code_bytes"]) for r in depth]
    us = [1000 * float(bench[d]["infer_ms"]) for d in ds]
    xb = np.arange(len(ds))
    bars = b.bar(xb, us, 0.55, color=[PALETTE["blue_light"], PALETTE["blue_main"], PALETTE["blue_secondary"]],
                 edgecolor=PALETTE["dark"], lw=0.6)
    for r, c, d in zip(bars, code, ds):
        b.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, "%.0f µs\n%d B code" % (r.get_height(), c),
               ha="center", va="bottom", fontsize=7)
    b.set_xticks(xb, ["depth %d" % d for d in ds])
    b.set_ylim(0, max(us) * 1.55)
    b.set_ylabel("Tree inference on Pico (µs)")
    feat = float(bench[5]["feature_ms"])
    b.set_title("Cost on the RP2040 (125 MHz)", loc="left")
    b.text(1.0, max(us) * 1.42, "feature extraction: %.1f ms\n(≈ %d× the tree)" % (feat, round(feat / (us[1] / 1000))),
           ha="center", fontsize=7, color=PALETTE["dark"])
    leaves = {int(r["depth"]): int(r["leaves"]) for r in depth}
    if leaves.get(8) == leaves.get(5):
        b.text(2.0, 6, "same %d-leaf\ntree as d=5" % leaves[8], ha="center", va="bottom", fontsize=6.5, color="white")
    style.panel_label(b, "b", x=-0.2)
    fig.tight_layout(pad=0.4, w_pad=1.6)
    style.save(fig, os.path.join(OUT, "fig_depth"))


# ---------------------------------------------------------------- live session
def live_rows():
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, "live", "*_windows.csv"))):
        rows += read_csv(p)
    return rows


def boot_ci(v, stat=statistics.median, n=4000, seed=1):
    rng = random.Random(seed)
    reps = sorted(stat([v[rng.randrange(len(v))] for _ in v]) for _ in range(n))
    return reps[int(0.025 * n)], reps[int(0.975 * n)]


def fig_live():
    rows = [r for r in live_rows() if r["block"] and r["block"] != "everyday"]
    if not rows:
        print("no live session data yet: skipping live figures")
        return
    modes = [m for m in ("edge", "cloud") if any(r["mode"] == m for r in rows)]

    # confusion matrices, row-normalised, counts written in the cells
    fig, axes = plt.subplots(1, len(modes), figsize=(3.3 * len(modes), 3.0))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, modes):
        r = [x for x in rows if x["mode"] == m and x["g"]]
        cm = np.zeros((5, 5), int)
        for x in r:
            if x["true"] in ORDER and x["g"] in ORDER:
                cm[ORDER.index(x["true"]), ORDER.index(x["g"])] += 1
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues" if m == "edge" else "Oranges", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.55 else PALETTE["dark"])
        ax.set_xticks(range(5), [LABEL[c] for c in ORDER], rotation=35, ha="right")
        ax.set_yticks(range(5), [LABEL[c] for c in ORDER])
        acc = np.trace(cm) / max(cm.sum(), 1)
        ax.set_title("%s mode: %.0f%% of %d windows" % (m, 100 * acc, cm.sum()), loc="left", color=MODE[m])
        ax.set_xlabel("Predicted")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Asked to do")
    fig.tight_layout(pad=0.4, w_pad=1.5)
    style.save(fig, os.path.join(OUT, "fig_live_confusion"))

    # latency and bytes
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    lat = {m: [float(x["lat_ms"]) for x in rows if x["mode"] == m and x["lat_ms"] and float(x["lat_ms"]) >= 0]
           for m in modes}
    rng = np.random.default_rng(3)
    for i, m in enumerate(modes):
        v = np.array(lat[m])
        y = i + rng.uniform(-0.18, 0.18, len(v))
        a.scatter(v, y, s=7, color=MODE[m], alpha=0.45, lw=0)
        med = np.median(v)
        lo, hi = boot_ci(list(v))
        p95 = np.percentile(v, 95)
        a.plot([lo, hi], [i + 0.32, i + 0.32], color=MODE[m], lw=2.2)
        a.plot([med, med], [i + 0.24, i + 0.40], color=PALETTE["dark"], lw=1.2)
        a.text(max(max(w) for w in lat.values()) * 1.04, i, "median %.0f ms\n[%.0f–%.0f]\np95 %.0f ms" % (med, lo, hi, p95),
               va="center", fontsize=7, color=MODE[m])
    a.set_yticks(range(len(modes)), modes)
    a.set_ylim(-0.6, len(modes) - 0.3)
    a.set_xlim(0, max(max(v) for v in lat.values()) * 1.45)
    a.set_xlabel("Window ready → label known on the Pico (ms)")
    a.set_title("Latency (dots: windows; bar: 95% CI of median)", loc="left")
    style.panel_label(a, "a", x=-0.1)

    byt = {m: [int(x["bytes"]) for x in rows if x["mode"] == m] for m in modes}
    xs = np.arange(len(modes))
    bars = b.bar(xs, [np.mean(byt[m]) for m in modes], 0.55, color=[MODE[m] for m in modes],
                 edgecolor=PALETTE["dark"], lw=0.6)
    for r, m in zip(bars, modes):
        b.text(r.get_x() + r.get_width() / 2, r.get_height() * 1.02, "%.0f B" % r.get_height(),
               ha="center", va="bottom", fontsize=8)
    b.set_xticks(xs, modes)
    b.set_ylim(0, max(np.mean(byt[m]) for m in modes) * 1.25)
    b.set_ylabel("Bytes on air per window")
    b.set_title("Traffic", loc="left")
    if "edge" in byt and "cloud" in byt:
        ratio = np.mean(byt["edge"]) / np.mean(byt["cloud"])
        b.text(0.5, max(np.mean(byt[m]) for m in modes) * 1.13, "edge / cloud = %.2f\n(rule: ≤ 0.10)" % ratio,
               ha="center", fontsize=7)
    style.panel_label(b, "b", x=-0.3)
    fig.tight_layout(pad=0.4, w_pad=1.6)
    style.save(fig, os.path.join(OUT, "fig_live_latency_bytes"))


def summary():
    """Numbers for the report tables, printed and saved to results/live/summary.json."""
    rows = live_rows()
    out = {}
    if not rows:
        return out
    for m in ("edge", "cloud"):
        r = [x for x in rows if x["mode"] == m and x["block"] != "everyday"]
        if not r:
            continue
        ok = [x for x in r if x["g"]]
        lat = [float(x["lat_ms"]) for x in r if x["lat_ms"] and float(x["lat_ms"]) >= 0]
        correct = [x for x in ok if x["g"] == x["true"]]
        from sklearn.metrics import f1_score
        f1 = f1_score([x["true"] for x in ok], [x["g"] for x in ok], labels=ORDER, average="macro", zero_division=0)
        gest = [x for x in ok if x["true"] != "idle"]
        out[m] = {"windows": len(r), "answered": len(ok), "lost": len(r) - len(ok),
                  "accuracy": len(correct) / max(len(ok), 1), "macro_f1": f1,
                  "gesture_recall": sum(x["g"] == x["true"] for x in gest) / max(len(gest), 1),
                  "lat_median": statistics.median(lat), "lat_ci": boot_ci(lat),
                  "lat_p95": float(np.percentile(lat, 95)), "lat_max": max(lat),
                  "bytes_mean": statistics.mean(int(x["bytes"]) for x in r)}
    ev = [x for x in rows if x["block"] == "everyday"]
    if ev:
        notes = [json.load(open(p)) for p in glob.glob(os.path.join(RES, "live", "*_notes.json"))]
        mins = sum((b["end"] - b["start"]) / 60 for n in notes for b in n["blocks"] if b["block"] == "everyday")
        false = [x for x in ev if x["g"] not in ("idle", "", None) and float(x["conf"] or 0) >= 0.6]
        out["everyday"] = {"minutes": mins, "windows": len(ev), "false_gestures": len(false),
                           "false_per_min": len(false) / max(mins, 1e-9)}
    if "edge" in out and "cloud" in out:
        e = [float(x["lat_ms"]) for x in rows if x["mode"] == "edge" and x["block"] != "everyday" and float(x["lat_ms"] or -1) >= 0]
        c = [float(x["lat_ms"]) for x in rows if x["mode"] == "cloud" and float(x["lat_ms"] or -1) >= 0]
        rng = random.Random(7)
        diffs = sorted(statistics.median([c[rng.randrange(len(c))] for _ in c]) -
                       statistics.median([e[rng.randrange(len(e))] for _ in e]) for _ in range(4000))
        out["diff_ci"] = (diffs[100], diffs[3899])
        out["bytes_ratio"] = out["edge"]["bytes_mean"] / out["cloud"]["bytes_mean"]
    raw = os.path.join(ROOT, "data", "live_m1.csv")
    out["raw_windows"] = sum(1 for line in open(raw) if line.strip()) if os.path.exists(raw) else 0
    notes = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "live", "*_notes.json")))]
    off = [n["offline"] for n in notes if "offline" in n]
    if off:
        out["offline"] = off[-1]
    print(json.dumps(out, indent=1, default=float))
    with open(os.path.join(RES, "live", "summary.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    return out


def write_numbers(s):
    """report/numbers.tex: every live number used in the text, as LaTeX macros."""
    s = s or {}
    q = "[?]"

    def g(*keys, fmt="%.0f", scale=1.0):
        v = s
        for k in keys:
            if not isinstance(v, dict) or k not in v:
                return q
            v = v[k]
        if isinstance(v, (list, tuple)):
            return q
        return fmt % (v * scale) if isinstance(v, (int, float)) else str(v)

    m = {
        "EdgeBytes": g("edge", "bytes_mean"), "CloudBytes": g("cloud", "bytes_mean"),
        "BytesRatio": g("bytes_ratio", fmt="%.3f"),
        "EdgeLatMed": g("edge", "lat_median"), "CloudLatMed": g("cloud", "lat_median"),
        "EdgeLatPnf": g("edge", "lat_p95"), "CloudLatPnf": g("cloud", "lat_p95"),
        "CloudLatMax": g("cloud", "lat_max"),
        "EdgeAcc": g("edge", "accuracy", scale=100), "CloudAcc": g("cloud", "accuracy", scale=100),
        "EdgeFone": g("edge", "macro_f1", fmt="%.2f"), "CloudFone": g("cloud", "macro_f1", fmt="%.2f"),
        "EdgeWin": g("edge", "windows"), "CloudWin": g("cloud", "windows"), "CloudLost": g("cloud", "lost"),
        "EverydayMin": g("everyday", "minutes"), "EverydayWin": g("everyday", "windows"),
        "EverydayFalse": g("everyday", "false_gestures"),
        "FalsePerMin": g("everyday", "false_per_min", fmt="%.1f"),
        "OfflineEdge": g("offline", "edge_feedback_of_10"), "OfflineCloud": g("offline", "cloud_feedback_of_10"),
        "LiveRawWindows": g("raw_windows"),
    }
    for k in ("edge", "cloud"):
        ci = s.get(k, {}).get("lat_ci")
        m[k.capitalize() + "LatLo"], m[k.capitalize() + "LatHi"] = (("%.0f" % ci[0], "%.0f" % ci[1]) if ci else (q, q))
    gru = os.path.join(RES, "gru_results.csv")
    g_rows = read_csv(gru) if os.path.exists(gru) else []
    g_ok = g_rows and int(float(g_rows[0].get("recordings", 0))) == n_train()
    m["GruAcc"] = "%.3f" % float(g_rows[0]["cv_accuracy"]) if g_ok else "{[?]}"
    m["GruFone"] = "%.3f" % float(g_rows[0]["cv_macro_f1"]) if g_ok else "{[?]}"
    d = s.get("diff_ci")
    m["DiffLo"], m["DiffHi"] = ("%.0f" % d[0], "%.0f" % d[1]) if d else (q, q)
    rec = (s.get("offline") or {}).get("reconnect_s") or {}
    m["ReconnectS"] = "%.0f" % max(rec.values()) if rec else q
    path = os.path.join(ROOT, "report", "numbers.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("% Generated by report/figures/make_figures.py from results/. Do not edit by hand.\n")
        for k, v in m.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v.replace("%", "\\%")))
        f.write("\\input{results_text}\n")
    print("wrote", path)


if __name__ == "__main__":
    style.apply()
    fig_gestures()
    fig_depth()
    fig_live()
    write_numbers(summary())
    print("figures in", OUT)
