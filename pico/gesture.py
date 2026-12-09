# Simple on-device gesture app: no Wi-Fi, no MQTT.
#
# The motion-triggered Segmenter cuts a 1.5 s window when the board starts
# moving, features.extract() turns it into 40 numbers, and the tree in model.py
# names the gesture. The OLED shows the action and the buzzer beeps.
#
# Idle handling: a window whose peak rotation stays below MOTION_MIN_DPS is
# treated as idle no matter what the tree says, so a slow hand movement does
# not need an idle training recording to be ignored. A true idle (holding the
# board still) never triggers a window at all.

import math
import time

import features
import hat
import model

CONF_MIN = 0.55          # below this the tree's answer is not trusted
MOTION_MIN_DPS = 90.0    # peak rotation that counts as a real gesture

COLOURS = {"shake": (255, 0, 0), "circle": (0, 255, 0),
           "flick_up": (255, 160, 0), "flick_down": (160, 0, 255)}


def peak_rotation(window):
    gx, gy, gz = window[3], window[4], window[5]
    return max(math.sqrt(gx[i] * gx[i] + gy[i] * gy[i] + gz[i] * gz[i])
               for i in range(len(gx)))


def show_idle(display, rgb, peak):
    rgb.set(0, 0, 0)
    display.show("IDLE", "no gesture", "%.0f dps" % peak)


def handle(window, display, rgb, buzzer):
    peak = peak_rotation(window)
    if peak < MOTION_MIN_DPS:
        show_idle(display, rgb, peak)
        return

    idx, conf = model.predict(features.extract(window))
    name = model.CLASSES[idx]
    if name == "idle" or conf < CONF_MIN:
        show_idle(display, rgb, peak)
        return

    display.show(name.replace("_", " ").upper(), "confidence %d%%" % int(conf * 100),
                 "%.0f dps" % peak)
    rgb.set(*COLOURS.get(name, (255, 255, 255)))
    buzzer.beep(2000, 60)


def run():
    i2c = hat.make_i2c()
    imu = hat.ICM42670(i2c, odr_hz=features.SAMPLE_RATE_HZ)
    display = hat.Display(i2c)
    rgb = hat.RGBLed()
    buzzer = hat.Buzzer()
    seg = features.Segmenter()

    display.show("GESTURES", "ready", "move the board")
    period_us = 1_000_000 // features.SAMPLE_RATE_HZ
    t = time.ticks_us()
    while True:
        try:
            sample = imu.read()
        except OSError:
            # Loose HAT: skip the sample and keep the app alive.
            t = time.ticks_us()
            time.sleep_ms(10)
            continue

        window = seg.push(sample)
        if window is not None:
            handle(window, display, rgb, buzzer)

        t = time.ticks_add(t, period_us)
        wait = time.ticks_diff(t, time.ticks_us())
        if wait > 0:
            time.sleep_us(wait)
        else:
            t = time.ticks_us()  # fell behind (classification): resync


if __name__ == "__main__":
    run()
