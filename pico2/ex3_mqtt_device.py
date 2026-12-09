# Exercises 3 and 4: publish sensor data over MQTT and obey LED commands.
# Needs umqtt.simple: on the Pico, run `import mip; mip.install("umqtt.simple")` once online.
from binascii import hexlify
from machine import PWM, Pin, unique_id
from umqtt.simple import MQTTClient
import json
import time
import config
import sensors
import wifi

led = Pin("LED", Pin.OUT)
# Red LED on the TKJ HAT (next to R8), GPIO 14, active high. Harmless on a Pico without the HAT.
red = Pin(14, Pin.OUT, value=0)
# RGB LED on the TKJ HAT, GPIO 18/19/20, common anode (low = on). It flashes the
# colour of each gesture the controller reports on gesture/<device>/event.
_rgb = []
for _p in (18, 19, 20):
    _pwm = PWM(Pin(_p))
    _pwm.freq(1000)
    _pwm.duty_u16(65535)
    _rgb.append(_pwm)
GESTURE_COLOURS = {"shake": (255, 0, 0), "circle": (0, 255, 0),
                   "flick_up": (255, 160, 0), "flick_down": (160, 0, 255)}
FLASH_MS = 1500
_flash_until = None

TELEMETRY = ("iot/%s/telemetry" % config.DEVICE_NAME).encode()
STATUS = ("iot/%s/status" % config.DEVICE_NAME).encode()
COMMAND = ("iot/%s/command" % config.DEVICE_NAME).encode()
EVENTS = b"gesture/+/event"
MAX_BACKOFF_S = 30


def set_rgb(r, g, b):
    for pwm, v in zip(_rgb, (r, g, b)):
        pwm.duty_u16(65535 - v * 257)


def flash(gesture):
    """Light the RGB LED in the gesture's colour; rgb_tick() turns it off after FLASH_MS."""
    global _flash_until
    colour = GESTURE_COLOURS.get(gesture)
    if colour is None:
        return
    print("Flash", gesture, colour)
    set_rgb(*colour)
    _flash_until = time.ticks_add(time.ticks_ms(), FLASH_MS)


def rgb_tick():
    global _flash_until
    if _flash_until is not None and time.ticks_diff(time.ticks_ms(), _flash_until) >= 0:
        set_rgb(0, 0, 0)
        _flash_until = None


def on_message(topic, msg):
    # Check the topic too: some brokers can deliver messages we did not subscribe to.
    if topic.startswith(b"gesture/") and topic.endswith(b"/event"):
        try:
            flash(json.loads(msg).get("g"))
        except (ValueError, AttributeError):
            print("Bad event:", msg)
    elif topic != COMMAND:
        print("Ignored message on", topic)
    elif msg == b"on":
        led.value(1)
    elif msg == b"off":
        led.value(0)
    elif msg == b"red":
        # Shake and circle send this: each one flips the red LED
        red.value(1 - red.value())
    elif msg == b"red_on":
        red.value(1)
    elif msg == b"red_off":
        red.value(0)
    else:
        print("Unknown command:", msg)


def connect_mqtt():
    client = MQTTClient(
        b"pico-" + hexlify(unique_id()),
        config.MQTT_BROKER,
        port=config.MQTT_PORT,
        user=config.MQTT_USER,
        password=config.MQTT_PASSWORD,
        # A publish counts as activity, so the keep-alive must outlast the interval.
        keepalive=max(60, config.PUBLISH_INTERVAL_S * 2),
    )
    client.set_callback(on_message)
    # Retained, so anyone subscribing later still sees that the device is offline.
    client.set_last_will(STATUS, b"offline", retain=True, qos=1)
    client.connect()
    client.publish(STATUS, b"online", retain=True, qos=1)
    client.subscribe(COMMAND, qos=1)
    client.subscribe(EVENTS)
    return client


def telemetry():
    data = {"device": config.DEVICE_NAME, "room": config.ROOM, "led": led.value(), "red": red.value()}
    data.update(sensors.read())
    return json.dumps(data).encode()


def close(client):
    try:
        client.sock.close()
    except Exception:
        pass


def main():
    interval_ms = config.PUBLISH_INTERVAL_S * 1000
    client = None
    backoff = 1
    last_publish = 0

    while True:
        try:
            if client is None:
                print("IP:", wifi.connect(config.WIFI_SSID, config.WIFI_PASSWORD))
                client = connect_mqtt()
                print("MQTT connected")
                backoff = 1
                last_publish = time.ticks_add(time.ticks_ms(), -interval_ms)

            client.check_msg()
            rgb_tick()
            if time.ticks_diff(time.ticks_ms(), last_publish) >= interval_ms:
                client.publish(TELEMETRY, telemetry())
                last_publish = time.ticks_ms()
            time.sleep_ms(50)
        except Exception as e:
            # Wi-Fi or broker dropped: back off, then rebuild the connection.
            print("Connection lost:", e)
            if client is not None:
                close(client)
                client = None
            time.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF_S)


if __name__ == "__main__":
    main()
