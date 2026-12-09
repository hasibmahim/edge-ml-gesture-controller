"""Pretend to be the gesture Pico: send what it sends after recognising a gesture.

Usage:  python pc/fake_gesture.py shake [--broker 127.0.0.1]

Publishes the event to gesture/<device>/event (the lamp flashes the gesture's
colour) and the gesture's command from ACTIONS in pico/config.example.py
(flicks switch the lamp's LED, shake and circle flip its red LED).
Use it to test the lamp and the dashboard without the gesture board.
Needs: pip install paho-mqtt
"""

import argparse
import json
import os
import runpy

import paho.mqtt.client as mqtt

HERE = os.path.dirname(os.path.abspath(__file__))
GESTURES = ("shake", "circle", "flick_up", "flick_down")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gesture", choices=GESTURES)
    ap.add_argument("--broker", default="127.0.0.1")
    ap.add_argument("--device", default="fake")
    args = ap.parse_args()
    actions = runpy.run_path(os.path.join(HERE, "..", "pico", "config.example.py"))["ACTIONS"]

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.connect(args.broker, 1883)
    c.loop_start()
    event = json.dumps({"g": args.gesture, "conf": 1.0, "mode": "edge"})
    c.publish("gesture/%s/event" % args.device, event, qos=1).wait_for_publish()
    print("event   gesture/%s/event  %s" % (args.device, event))
    if args.gesture in actions:
        topic, payload = actions[args.gesture]
        c.publish(topic, payload, qos=1).wait_for_publish()
        print("command %s  %s" % (topic, payload))
    c.loop_stop()
    c.disconnect()


if __name__ == "__main__":
    main()
