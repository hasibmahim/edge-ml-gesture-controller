"""Web console for the Edge-ML Gesture Controller (group 13).

Shows what the Pico publishes over MQTT: last gesture, mode, the last raw window
(cloud mode only), the 40 features, the metrics log and a summary per mode. It can
switch the Pico's mode and send on/off to the second Pico.

It also has a SIMULATOR for demos without hardware: synthetic gestures run through
the real features.py, model.py and cloud_classifier.py on this PC. Simulated rows are
marked source = "sim". They are never included in the summary table or the CSV
export, and their timing is PC time, not Pico or network time. Do not use them as
evaluation data in the report.

Usage:
  python pc/web_ui.py [--port 8080] [--broker localhost] [--device gesture1]
The page is served on this PC only (127.0.0.1). Use --host 0.0.0.0 to open it to
the local network, for example to a phone. There is no login, so only do that on a
network you trust.
"""

import argparse
import collections
import csv
import importlib.util
import io
import json
import math
import os
import random
import statistics
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PICO = os.path.join(ROOT, "pico")
RESULTS_DIR = os.path.join(ROOT, "results")            # real results from train.py
SYNTH_DIR = os.path.join(RESULTS_DIR, "synthetic_demo")  # results of the made-up bootstrap data
sys.path[:0] = [PICO, HERE]

import features  # noqa: E402
import cloud_classifier  # noqa: E402
import main as pico_main  # noqa: E402


def _gauss(t, c, w):
    return math.exp(-((t - c) / w) ** 2)


def synth_window(label, rng=None, amp=1.0, speed=1.0, noisy=False):
    rng = rng or random.Random()
    n, fs = features.WINDOW, features.SAMPLE_RATE_HZ
    w = [[0.0] * n for _ in range(6)]
    c = rng.uniform(0.55, 0.95)
    phase = rng.uniform(0, 2 * math.pi)
    noise_a = 0.12 if noisy else 0.03
    noise_g = 14.0 if noisy else 3.0
    for i in range(n):
        t = i / fs
        ax, ay, az, gx, gy, gz = 0.0, 0.0, 1.0, 0.0, 0.0, 0.0
        if label == "idle":
            ax = 0.2 * math.sin(2 * math.pi * 0.5 * t + phase)
            gy = 90 * amp * math.sin(2 * math.pi * 0.6 * t + phase)
        elif label == "shake":
            env = _gauss(t, 0.75, 0.45)
            ax = 1.5 * amp * env * math.sin(2 * math.pi * 5 * speed * t + phase)
            gz = 300 * amp * env * math.cos(2 * math.pi * 5 * speed * t + phase)
        elif label == "circle":
            ax = 0.8 * amp * math.sin(2 * math.pi * speed * t + phase)
            ay = 0.8 * amp * math.cos(2 * math.pi * speed * t + phase)
            gx = 120 * amp * math.cos(2 * math.pi * speed * t + phase)
            gy = -120 * amp * math.sin(2 * math.pi * speed * t + phase)
        else:
            s = 1 if label == "flick_up" else -1
            gx = s * amp * (400 * _gauss(t, c, 0.08 / speed) - 150 * _gauss(t, c + 0.2, 0.1))
            az = 1 + s * amp * (1.2 * _gauss(t, c, 0.08) - 0.6 * _gauss(t, c + 0.15, 0.08))
        vals = (ax, ay, az, gx, gy, gz)
        for k in range(6):
            w[k][i] = round(vals[k] + rng.gauss(0, noise_a if k < 3 else noise_g), 4)
    return w


def ensure_default_model():
    model_path = os.path.join(PICO, "model.py")
    if not os.path.exists(model_path):
        try:
            import train
            import capture

            tmp_data = tempfile.mkdtemp(prefix="gesture-bootstrap-")
            rng = random.Random(42)
            paths = []
            for p in ("member1", "member2", "member3"):
                amp, speed = rng.uniform(0.82, 1.18), rng.uniform(0.88, 1.12)
                p_csv = os.path.join(tmp_data, f"{p}.csv")
                with open(p_csv, "w", newline="") as f:
                    seq = 0
                    for lbl in features.CLASSES:
                        for _ in range(30):
                            w = synth_window(lbl, rng, amp, speed)
                            values = ",".join("%.3f" % x for axis in w for x in axis)
                            line = "G,%s,%d,%s" % (lbl, seq, values)
                            f.write(capture.to_csv_row(line, p)[1])
                            seq += 1
                paths.append(p_csv)
            train.run(paths, 5, SYNTH_DIR, model_path)
            with open(model_path) as f:
                code = f.read()
            with open(model_path, "w") as f:
                f.write("# SYNTHETIC PLACEHOLDER: trained on made-up gestures by web_ui.py, not on real\n"
                        "# recordings. Replace it by running pc/train.py on the group's data.\n" + code)
        except Exception:
            code = (
                "# SYNTHETIC PLACEHOLDER: hand-written rules, not a trained model.\n"
                "CLASSES = ('circle', 'flick_down', 'flick_up', 'idle', 'shake')\n"
                "N_FEATURES = 40\n\n"
                "def predict(x):\n"
                "    if x[34] > 6: return 4, 0.96\n"
                "    if abs(x[1]) > 0.35 and abs(x[7]) > 0.35: return 0, 0.94\n"
                "    if x[21] > 180 or x[20] < -180:\n"
                "        return (2, 0.95) if x[23] < 0 else (1, 0.95)\n"
                "    return 3, 0.92\n"
            )
            with open(model_path, "w") as f:
                f.write(code)
    spec = importlib.util.spec_from_file_location("gesture_model", model_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(model_path, "r") as f:
        code_str = f.read()
    return mod, code_str


class HubState:
    def __init__(self, device="gesture1", broker_host="localhost", broker_port=1883):
        self.lock = threading.Lock()
        self.device = device
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.mqtt_connected = False
        self.pico_online = False
        self.mode = "edge"
        self.hybrid_threshold = 0.85
        self.lamp_on = False
        self.seq = 0
        self.model, self.model_code = ensure_default_model()
        # Nothing is shown until the board (or the simulator) sends something.
        self.last_window = None
        self.last_features = None
        self.last_window_t = None
        self.last_window_src = None
        self.last_gesture = None
        self.last_result = None
        self.last_result_t = None
        self.counts = collections.Counter()
        self.lamp_online = False
        self.lamp_temp = None
        self.lamp_led = False
        self.history = collections.deque(maxlen=400)
        self.mqtt_client = None
        self._start_mqtt()

    def _start_mqtt(self):
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            return

        def on_connect(c, userdata, flags, reason, props):
            with self.lock:
                self.mqtt_connected = True
            c.subscribe("gesture/+/event")
            c.subscribe("gesture/+/metrics")
            c.subscribe("gesture/+/raw")
            c.subscribe("gesture/+/status")
            c.subscribe("iot/+/command")
            c.subscribe("iot/+/status")
            c.subscribe("iot/+/telemetry")

        def on_disconnect(c, userdata, flags, reason, props):
            with self.lock:
                self.mqtt_connected = False

        def on_message(c, userdata, msg):
            topic = msg.topic
            payload = msg.payload
            with self.lock:
                if topic.startswith("iot/") and topic.endswith("/status"):
                    self.lamp_online = payload.decode("utf-8", "replace").strip() == "online"
                elif topic.startswith("iot/") and topic.endswith("/telemetry"):
                    try:
                        d = json.loads(payload.decode("utf-8"))
                        self.lamp_online = True
                        self.lamp_temp = d.get("temperature_c")
                        self.lamp_led = bool(d.get("led"))
                    except Exception:
                        pass
                elif topic.endswith("/status"):
                    self.pico_online = payload.decode("utf-8", "replace").strip() == "online"
                elif topic.endswith("/command"):
                    cmd = payload.decode("utf-8", "replace").strip().lower()
                    self.lamp_on = self.lamp_led = cmd == "on"
                elif topic.endswith("/raw"):
                    try:
                        _seq, w = cloud_classifier.unpack_window(payload)
                        self.last_window = w
                        self.last_features = [round(x, 4) for x in features.extract(w)]
                        self.last_window_t, self.last_window_src = time.time(), "hw"
                    except Exception:
                        pass
                elif topic.endswith("/metrics"):
                    try:
                        m = json.loads(payload.decode("utf-8"))
                        m["ts"] = time.strftime("%H:%M:%S")
                        m["source"] = "hw"
                        m["routed"] = "cloud-wan" if m.get("bytes", 0) > 200 else "on-device"
                        self.mode = m.get("mode", self.mode)
                        self.history.appendleft(m)
                        self._note_result(m)
                    except Exception:
                        pass

        def runner():
            try:
                c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="group13-console")
                c.on_connect = on_connect
                c.on_disconnect = on_disconnect
                c.on_message = on_message
                self.mqtt_client = c
                c.connect_async(self.broker_host, self.broker_port, keepalive=30)
                c.loop_forever()
            except Exception:
                pass

        threading.Thread(target=runner, daemon=True).start()

    def _note_result(self, m):
        # caller holds the lock
        self.last_result, self.last_result_t = m, time.time()
        if m.get("g") and m.get("source") == "hw":   # simulated rows are never counted
            self.counts[m["g"]] += 1
            if m["g"] != "idle":
                self.last_gesture = m

    def set_mode(self, mode):
        if mode not in ("edge", "hybrid", "cloud"):
            return
        with self.lock:
            self.mode = mode
            if self.mqtt_client and self.mqtt_connected:
                # retained, like session.py, so the board gets it back after a reconnect
                self.mqtt_client.publish(f"gesture/{self.device}/mode", mode, qos=1, retain=True)

    def set_lamp(self, state):
        with self.lock:
            self.lamp_on = self.lamp_led = bool(state)
            if self.mqtt_client and self.mqtt_connected:
                self.mqtt_client.publish("iot/pico2/command", "on" if self.lamp_on else "off", qos=1)

    def simulate_gesture(self, label, force_mode=None, wan_drop=False, ambiguous=False):
        with self.lock:
            mode = force_mode or self.mode
            self.seq = (self.seq + 1) & 0xFFFF
            w = synth_window(label, noisy=ambiguous)
            t0 = time.perf_counter()
            feats = features.extract(w)
            idx, conf = self.model.predict(feats)
            pred_name = self.model.CLASSES[idx]
            # PC compute time only. It says nothing about the Pico or the network.
            dt_edge_ms = (time.perf_counter() - t0) * 1000.0

            offloaded = False
            if mode == "edge":
                routed = "on-device"
                lat_ms = round(dt_edge_ms, 2)
                if pred_name != "idle" and conf >= 0.6:
                    ev = json.dumps({"g": pred_name, "conf": conf, "mode": "edge"})
                    nbytes = len(ev) + len(f"gesture/{self.device}/event")
                else:
                    nbytes = 0
                error = None
            elif mode == "hybrid":
                if conf >= self.hybrid_threshold:
                    routed = "on-device"
                    lat_ms = round(dt_edge_ms, 2)
                    if pred_name != "idle" and conf >= 0.6:
                        ev = json.dumps({"g": pred_name, "conf": conf, "mode": "hybrid"})
                        nbytes = len(ev) + len(f"gesture/{self.device}/event")
                    else:
                        nbytes = 0
                    error = None
                else:
                    offloaded = True
                    routed = "cloud-offload"
            else:
                offloaded = True
                routed = "cloud-wan"

            if offloaded:
                packed = pico_main.pack_window(self.seq, w)
                up_bytes = len(packed) + len(f"gesture/{self.device}/raw")
                if wan_drop:
                    lat_ms = -1.0
                    nbytes = up_bytes
                    pred_name = None
                    conf = 0.0
                    error = "timeout"
                else:
                    reply = cloud_classifier.classify(self.model, packed)
                    down_bytes = len(reply) + len(f"gesture/{self.device}/label")
                    nbytes = up_bytes + down_bytes
                    _seq, name, conf = reply.split(",")
                    pred_name, conf = name, float(conf)
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    error = None

            if pred_name == "flick_up" and conf >= 0.6:
                self.lamp_on = True
            elif pred_name == "flick_down" and conf >= 0.6:
                self.lamp_on = False

            rec = {
                "seq": self.seq,
                "mode": mode,
                "routed": routed,
                "g": pred_name,
                "true_g": label,
                "conf": round(float(conf), 3),
                "lat_ms": lat_ms,
                "bytes": nbytes,
                "error": error,
                "ts": time.strftime("%H:%M:%S"),
                "source": "sim",
            }
            self.last_window = w
            self.last_features = [round(x, 4) for x in feats]
            self.last_window_t, self.last_window_src = time.time(), "sim"
            self.history.appendleft(rec)
            self._note_result(rec)
            return rec

    def run_benchmark_suite(self):
        rng = random.Random(99)
        for m in ("edge", "hybrid", "cloud"):
            for lbl in features.CLASSES:
                for i in range(4):
                    # one noisier window per class, so the demo is not all clean gestures
                    amb = (i == 3 and lbl != "idle" and rng.random() < 0.8)
                    self.simulate_gesture(lbl, force_mode=m, ambiguous=amb)

    def load_session(self, paths, raw_csv=None):
        """Put saved board rows (results/live/*_windows.csv from session.py) back into the log,
        so the console shows a finished evaluation. These are real board measurements."""
        rows = []
        for p in paths:
            with open(p, newline="") as f:
                rows += [r for r in csv.DictReader(f) if r.get("block") != "everyday"]
        rows.sort(key=lambda r: float(r["time"]))
        with self.lock:
            for r in rows:
                m = {"seq": int(r["seq"] or 0), "mode": r["mode"], "g": r["g"] or None,
                     "conf": float(r["conf"] or 0), "lat_ms": float(r["lat_ms"] or -1),
                     "bytes": int(r["bytes"] or 0), "error": r.get("error") or None,
                     "ts": time.strftime("%H:%M:%S", time.localtime(float(r["time"]))), "source": "hw"}
                m["routed"] = "cloud-wan" if m["bytes"] > 200 else "on-device"
                self.history.appendleft(m)
                self._note_result(m)
            self.last_result_t = float(rows[-1]["time"]) if rows else None
            if raw_csv and os.path.exists(raw_csv):
                with open(raw_csv, newline="") as f:
                    last = [r for r in csv.reader(f) if r][-1]
                n = features.WINDOW
                vals = [float(x) for x in last[2:]]
                self.last_window = [vals[k * n:(k + 1) * n] for k in range(6)]
                self.last_features = [round(x, 4) for x in features.extract(self.last_window)]
                self.last_window_t, self.last_window_src = os.path.getmtime(raw_csv), "hw"
        return len(rows)

    def clear_history(self):
        with self.lock:
            self.history.clear()

    def summary_stats(self, source="hw"):
        out = {}
        for m in ("edge", "hybrid", "cloud"):
            rows = [r for r in self.history if r.get("mode") == m and r.get("source") == source]
            if not rows:
                out[m] = {
                    "windows": 0, "lost": 0, "offloaded": 0, "offload_pct": 0.0,
                    "bytes_per_win": 0.0, "total_bytes": 0, "p5_ms": 0.0,
                    "p25_ms": 0.0, "median_ms": 0.0, "p75_ms": 0.0, "p95_ms": 0.0, "lats": []
                }
                continue
            ok = [r for r in rows if r.get("lat_ms", -1) >= 0]
            off = [r for r in rows if r.get("routed") in ("cloud-offload", "cloud-wan")]
            lats = sorted(float(r["lat_ms"]) for r in ok)
            total_b = sum(int(r.get("bytes", 0)) for r in rows)

            def pct(p):
                if not lats:
                    return 0.0
                idx = min(len(lats) - 1, max(0, int(round(p * (len(lats) - 1)))))
                return round(lats[idx], 2)

            out[m] = {
                "windows": len(rows),
                "lost": len(rows) - len(ok),
                "offload_pct": round(100.0 * len(off) / len(rows), 1),
                "bytes_per_win": round(total_b / len(rows), 1),
                "total_bytes": total_b,
                "p5_ms": pct(0.05),
                "p25_ms": pct(0.25),
                "median_ms": round(statistics.median(lats), 2) if lats else 0.0,
                "p75_ms": pct(0.75),
                "p95_ms": pct(0.95),
                "lats": lats,
            }
        return out

    def data_inventory(self):
        data_dir = os.path.join(ROOT, "data")
        inv = []
        if not os.path.isdir(data_dir):
            return inv
        for fn in sorted(os.listdir(data_dir)):
            if not fn.endswith(".csv") or fn.startswith("live_"):   # live_* = held-out evaluation windows
                continue
            fpath = os.path.join(data_dir, fn)
            counts = {c: 0 for c in features.CLASSES}
            person = os.path.splitext(fn)[0]
            try:
                with open(fpath, newline="") as f:
                    for row in csv.reader(f):
                        if len(row) >= 2 and row[1] in counts:
                            person = row[0] or person
                            counts[row[1]] += 1
            except Exception:
                continue
            inv.append({
                "file": fn,
                "person": person,
                "counts": counts,
                "total": sum(counts.values()),
            })
        return inv

    def export_csv(self):
        with self.lock:
            buf = io.StringIO()
            fields = ["ts", "seq", "mode", "routed", "g", "conf", "lat_ms", "bytes", "error", "source"]
            w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in reversed(self.history):
                if r.get("source") == "hw":
                    w.writerow(r)
            return buf.getvalue()

    @staticmethod
    def read_csv(name):
        path = os.path.join(RESULTS_DIR, name)
        if not os.path.exists(path):
            return []
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def read_bench(self):
        return {r["depth"]: r for r in self.read_csv("bench.csv")}

    def model_info(self):
        # from the header export_tree.py writes, e.g. "# Depth 5, 14 leaves. Trained on 310 recordings ..."
        import re
        m = re.search(r"Depth (\d+), (\d+) leaves\. Trained on (\d+) recordings", self.model_code or "")
        return {"depth": int(m.group(1)), "leaves": int(m.group(2)), "windows": int(m.group(3))} if m else {}

    def snapshot(self):
        with self.lock:
            depth_rows = []
            is_synthetic_results = False
            depth_csv = os.path.join(RESULTS_DIR, "depth_results.csv")
            synth_csv = os.path.join(SYNTH_DIR, "depth_results.csv")
            if os.path.exists(depth_csv):
                with open(depth_csv, newline="") as f:
                    depth_rows = list(csv.DictReader(f))
            elif os.path.exists(synth_csv):
                with open(synth_csv, newline="") as f:
                    depth_rows = list(csv.DictReader(f))
                is_synthetic_results = True

            baselines = []
            base_csv = os.path.join(RESULTS_DIR, "baselines.csv")
            if os.path.exists(base_csv):
                with open(base_csv, newline="") as f:
                    baselines = list(csv.DictReader(f))

            per_person = []
            pp_csv = os.path.join(RESULTS_DIR, "per_person.csv")
            if os.path.exists(pp_csv):
                with open(pp_csv, newline="") as f:
                    per_person = list(csv.DictReader(f))

            return {
                "device": self.device,
                "broker": f"{self.broker_host}:{self.broker_port}",
                "mqtt_connected": self.mqtt_connected,
                "pico_online": self.pico_online,
                "mode": self.mode,
                "hybrid_threshold": self.hybrid_threshold,
                "lamp_on": self.lamp_on,
                "last_gesture": self.last_gesture,
                "last_window": self.last_window,
                "feature_names": features.FEATURE_NAMES,
                "last_features": self.last_features,
                "history": list(self.history)[:45],
                "summary": self.summary_stats("hw"),
                "sim_summary": self.summary_stats("sim"),
                "depth_results": depth_rows,
                "is_synthetic_results": is_synthetic_results,
                "baselines": baselines,
                "per_person": per_person,
                "data_inventory": self.data_inventory(),
                "last_result": self.last_result,
                "last_result_age": (time.time() - self.last_result_t) if self.last_result_t else None,
                "last_window_age": (time.time() - self.last_window_t) if self.last_window_t else None,
                "last_window_src": self.last_window_src,
                "counts": dict(self.counts),
                "lamp_online": self.lamp_online,
                "lamp_temp": self.lamp_temp,
                "lamp_led": self.lamp_led,
                "model_info": self.model_info(),
                "bench": self.read_bench(),
                "cross_session": self.read_csv("cross_session.csv"),
                "model_code": self.model_code,
            }


PAGE_FILE = os.path.join(HERE, "web_ui_page.html")
with open(PAGE_FILE, encoding="utf-8") as _f:
    HTML_PAGE = _f.read()


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, status=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                with open(PAGE_FILE, "rb") as f:   # read each time, so page edits show on reload
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/state":
                self._send_json(hub.snapshot())
            elif path == "/api/export.csv":
                csv_bytes = hub.export_csv().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="group13_hw_metrics.csv"')
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.end_headers()
                self.wfile.write(csv_bytes)
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            if path == "/api/mode":
                hub.set_mode(data.get("mode", "edge"))
                self._send_json({"ok": True})
            elif path == "/api/lamp":
                hub.set_lamp(data.get("on", False))
                self._send_json({"ok": True})
            elif path == "/api/simulate":
                rec = hub.simulate_gesture(
                    data.get("label", "shake"),
                    force_mode=data.get("mode"),
                    wan_drop=bool(data.get("wan_drop", False)),
                    ambiguous=bool(data.get("ambiguous", False)),
                )
                self._send_json(rec)
            elif path == "/api/benchmark":
                hub.run_benchmark_suite()
                self._send_json({"ok": True})
            elif path == "/api/clear":
                hub.clear_history()
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "not found"}, 404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Gesture project web console (group 13)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens it to the local network (no login)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--device", default="gesture1")
    ap.add_argument("--load", nargs="*", default=None,
                    help="show saved sessions, e.g. results/live/*_windows.csv (real board rows)")
    ap.add_argument("--raw", default=None, help="raw-window CSV whose last window is plotted, e.g. data/live_m1.csv")
    args = ap.parse_args()

    hub = HubState(device=args.device, broker_host=args.broker, broker_port=args.mqtt_port)
    if args.load:
        import glob
        paths = sorted(p for pat in args.load for p in glob.glob(pat))
        print("loaded %d saved board rows from %d files" % (hub.load_session(paths, args.raw), len(paths)))
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(hub))
    print(f"Group 13 web console on http://localhost:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()


if __name__ == "__main__":
    main()
