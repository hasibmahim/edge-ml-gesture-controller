"""Guided evaluation session with the real boards (plan section 7).

Walks one person through every test in the terminal and labels each window with the
gesture the person was asked to do, so live accuracy can be computed per mode:

  1. Edge vs cloud: N of each gesture plus N ordinary "idle" movements, in each mode.
  2. Wi-Fi off: does every gesture still give local feedback (edge) or not (cloud)?
     Then how long the board takes to come back online.
  3. Everyday use: M minutes of normal activity in edge mode, counting false gestures.

Writes
  results/live/<session>_windows.csv  one row per classified window (true label, mode,
                                       predicted label, confidence, latency, bytes)
  results/live/<session>_notes.json   Wi-Fi-off answers, reconnect time, block timing
  data/live_<person>.csv              raw windows from the cloud-mode blocks with their
                                       true label, in the same format as data/m1.csv

Needs pc/cloud_classifier.py running for the cloud blocks.
Usage:  python pc/session.py --person m1 [--reps 20] [--minutes 10] [--skip offline]
"""

import argparse
import collections
import csv
import json
import os
import sys
import threading
import time

import paho.mqtt.client as mqtt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from cloud_classifier import unpack_window  # noqa: E402

CLASSES = ["shake", "circle", "flick_up", "flick_down", "idle"]
HOW = {
    "shake": "shake the case left-right a few times",
    "circle": "draw one circle in the air",
    "flick_up": "one quick flick of the wrist upwards",
    "flick_down": "one quick flick of the wrist downwards",
    "idle": "ordinary movements that are NOT gestures (pick up the case, turn it slowly, put it down)",
}
FIELDS = ["time", "session", "block", "mode", "true", "seq", "g", "conf", "lat_ms", "bytes", "error"]


class Session:
    def __init__(self, args):
        self.a = args
        self.raw_count = {}
        self.name = time.strftime("%Y%m%d_%H%M%S") + "_" + args.person
        live = os.path.join(ROOT, "results", "live")
        os.makedirs(live, exist_ok=True)
        self.f = open(os.path.join(live, self.name + "_windows.csv"), "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS, extrasaction="ignore")
        self.w.writeheader()
        self.raw_path = os.path.join(ROOT, "data", "live_%s.csv" % args.person)
        self.notes = {"session": self.name, "person": args.person, "reps": args.reps, "blocks": []}
        self.notes_path = os.path.join(live, self.name + "_notes.json")
        self.lock = threading.Lock()
        self.block = self.true = self.mode = None
        self.count = collections.Counter()
        self.status = {}
        self.status_event = threading.Event()
        dev = args.device
        self.t_mode = "gesture/%s/mode" % dev
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="eval-session")
        c.on_connect = self.on_connect
        c.on_message = self.on_message
        c.connect(args.broker, args.port)
        c.loop_start()
        self.c = c

    # --- MQTT ---
    def on_connect(self, c, userdata, flags, reason, props):
        for t in ("gesture/+/metrics", "gesture/+/raw", "gesture/+/status"):
            c.subscribe(t)

    def on_message(self, c, userdata, msg):
        kind = msg.topic.rsplit("/", 1)[-1]
        with self.lock:
            if kind == "status":
                self.status[msg.topic] = (msg.payload.decode(errors="replace"), time.time())
                self.status_event.set()
                return
            if self.true is None:
                return
            if kind == "raw":
                try:
                    _, window = unpack_window(msg.payload)
                except Exception:
                    return
                values = ",".join("%.3f" % x for axis in window for x in axis)
                self.raw_count[self.true] = self.raw_count.get(self.true, 0) + 1
                with open(self.raw_path, "a", encoding="ascii") as f:
                    f.write("%s,%s,%s\n" % (self.a.person, self.true, values))
                return
            row = json.loads(msg.payload)
            row.update(time=round(time.time(), 3), session=self.name, block=self.block, true=self.true)
            self.w.writerow(row)
            self.f.flush()
            self.count[self.block] += 1
            n = self.count[self.block]
        lat = row.get("lat_ms")
        mark = "ok" if row.get("g") == self.true or (self.true in ("idle", "everyday") and row.get("g") == "idle") else "--"
        print("   %2d  %-10s -> %-10s conf %.2f  %s  %s" % (
            n, row.get("true"), row.get("g"), float(row.get("conf") or 0),
            ("%d ms" % lat) if lat is not None and lat >= 0 else row.get("error", "lost"), mark))

    # --- helpers ---
    def set_mode(self, mode):
        # retained, so a board that drops off and reconnects gets the mode again
        self.c.publish(self.t_mode, mode, qos=1, retain=True)
        self.mode = mode
        time.sleep(1.0)

    def start(self, block, true):
        with self.lock:
            self.block, self.true = block, true
        return time.time()

    def stop(self, t0):
        with self.lock:
            n = self.count[self.block]
            self.notes["blocks"].append({"block": self.block, "true": self.true, "mode": self.mode,
                                         "start": round(t0, 3), "end": round(time.time(), 3), "windows": n})
            self.block = self.true = None
        self.save_notes()
        return n

    def save_notes(self):
        with open(self.notes_path, "w") as f:
            json.dump(self.notes, f, indent=2)

    @staticmethod
    def ask(prompt):
        return input(prompt).strip()

    # --- the three tests ---
    def edge_vs_cloud(self):
        print("\n=== Test 1: edge vs cloud, %d of each gesture per mode ===" % self.a.reps)
        print("Wait for the beep / OLED after each one before the next. Pause about 2 s between them.")
        for mode in self.a.modes:
            self.set_mode(mode)
            print("\n--- Mode: %s (the OLED shows 'mode: %s') ---" % (mode.upper(), mode))
            for cls in self.a.classes:
                self.ask("\nNext: %d x %s  (%s).\nPress Enter, then start." % (self.a.reps, cls.upper(), HOW[cls]))
                t0 = self.start("%s_%s" % (mode, cls), cls)
                self.ask("   ... doing %s in %s mode. Press Enter when you have done %d.\n" % (cls, mode, self.a.reps))
                n = self.stop(t0)
                print("   block done: %d windows logged, %d raw windows saved for training" % (n, self.raw_count.pop(cls, 0)))

    def offline(self):
        print("\n=== Test 2: Wi-Fi off ===")
        self.set_mode("edge")
        self.ask("The board is in EDGE mode. Turn OFF the iPhone hotspot now, wait 10 s, press Enter.")
        self.ask("Do 10 gestures of any kind (mix them). Watch the OLED, LED and buzzer. Press Enter when done.")
        edge_ok = self.ask("How many of the 10 gave local feedback (gesture name on the OLED + beep)? ")
        self.ask("Press SW2 once on the gesture board (it switches to CLOUD mode locally). Press Enter.")
        self.ask("Do 10 gestures again. Press Enter when done.")
        cloud_ok = self.ask("How many of the 10 gave feedback now? ")
        self.ask("Press SW2 again (back to EDGE). Then turn the hotspot ON and press Enter at the same moment.")
        self.status_event.clear()
        t_on = time.time()
        online = None
        print("   waiting up to 120 s for the boards to come back ...")
        deadline = t_on + 120
        seen = {}
        while time.time() < deadline and len(seen) < 2:
            self.status_event.wait(1.0)
            self.status_event.clear()
            with self.lock:
                for topic, (state, t) in self.status.items():
                    if state == "online" and t > t_on and topic not in seen:
                        seen[topic] = round(t - t_on, 1)
                        print("   %s online after %.1f s" % (topic, t - t_on))
        if seen:
            online = seen
        self.notes["offline"] = {"edge_feedback_of_10": edge_ok, "cloud_feedback_of_10": cloud_ok,
                                 "reconnect_s": online}
        self.save_notes()

    def everyday(self):
        m = self.a.minutes
        print("\n=== Test 3: %d minutes of everyday use (false gestures) ===" % m)
        self.set_mode("edge")
        self.ask("Keep the case in your hand or pocket and do normal things (type, walk, drink, talk with "
                 "your hands) for %d minutes. Do NOT do gestures. Press Enter to start the timer." % m)
        t0 = self.start("everyday", "everyday")
        end = t0 + 60 * m
        try:
            while time.time() < end:
                left = int(end - time.time())
                print("\r   %d:%02d left, %d windows so far   " % (left // 60, left % 60, self.count["everyday"]),
                      end="", flush=True)
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n   stopped early")
        print()
        n = self.stop(t0)
        print("   %d windows during everyday use" % n)

    def run(self):
        print("Session", self.name, "- broker", self.a.broker)
        skip = set(self.a.skip)
        if "modes" not in skip:
            self.edge_vs_cloud()
        if "offline" not in skip:
            self.offline()
        if "everyday" not in skip:
            self.everyday()
        self.set_mode("edge")
        self.f.close()
        print("\nSaved:\n  ", self.f.name, "\n  ", self.notes_path, "\n  ", self.raw_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--broker", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--device", default="gesture1")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--minutes", type=int, default=10)
    ap.add_argument("--modes", nargs="+", default=["edge", "cloud"], choices=["edge", "cloud"],
                    help="cloud mode also saves every raw window with its label (training data)")
    ap.add_argument("--classes", nargs="+", default=list(CLASSES), choices=list(CLASSES),
                    help="which gestures to do, e.g. to restart after a problem")
    ap.add_argument("--skip", nargs="*", default=[], choices=["modes", "offline", "everyday"])
    Session(ap.parse_args()).run()


if __name__ == "__main__":
    main()
