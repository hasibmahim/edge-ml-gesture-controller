# Network benchmark on the Pico W: plain MQTT (1883) vs MQTT over TLS (8883).
# For each, it measures the connect time, the RAM the connection takes, and the round
# trip of a message through the broker (publish to a topic the board itself subscribes
# to) for a small payload (70 B, like an edge event) and a large one (903 B, like a
# cloud raw window). Run with main.py stopped:  mpremote run pico/net_bench.py
# Needs config.py with MQTT_BROKER, MQTT_TLS_PORT, MQTT_TLS_USER, MQTT_TLS_PASSWORD and
# MQTT_CA_FILE (the broker's CA certificate in DER form, copied to the Pico).

import gc
import time

import network

import config
from umqtt.simple import MQTTClient

SIZES = (70, 903)
N = 50
TIMEOUT_MS = 3000


def wifi():
    w = network.WLAN(network.STA_IF)
    w.active(True)
    if not w.isconnected():
        w.connect(config.WIFI_SSID, config.WIFI_PASSWORD)
        t = time.ticks_ms()
        while not w.isconnected() and time.ticks_diff(time.ticks_ms(), t) < 20000:
            time.sleep_ms(100)
    return w.isconnected()


def tls_context():
    import ssl
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with open(config.MQTT_CA_FILE, "rb") as f:
        ctx.load_verify_locations(cadata=f.read())
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def run(label, port, tls):
    gc.collect()
    free0 = gc.mem_free()
    got = [None]
    user = config.MQTT_TLS_USER if tls else None
    pw = config.MQTT_TLS_PASSWORD if tls else None
    c = MQTTClient("bench-" + label, config.MQTT_BROKER, port=port, user=user, password=pw,
                   keepalive=60, ssl=tls_context() if tls else None)
    c.set_callback(lambda t, m: got.__setitem__(0, m))
    t0 = time.ticks_ms()
    c.connect()
    conn_ms = time.ticks_diff(time.ticks_ms(), t0)
    gc.collect()
    ram = free0 - gc.mem_free()
    topic = b"bench/" + label.encode()
    c.subscribe(topic)
    print("conn,%s,%d,%d" % (label, conn_ms, ram))
    for size in SIZES:
        payload = bytearray(size)
        lost = 0
        for i in range(N):
            payload[0] = i & 0xFF
            got[0] = None
            t = time.ticks_us()
            c.publish(topic, payload)
            while got[0] is None:
                c.check_msg()
                if time.ticks_diff(time.ticks_us(), t) > TIMEOUT_MS * 1000:
                    break
            if got[0] is None:
                lost += 1
                print("rtt,%s,%d,%d,-1" % (label, size, i))
            else:
                print("rtt,%s,%d,%d,%.2f" % (label, size, i, time.ticks_diff(time.ticks_us(), t) / 1000))
            time.sleep_ms(50)
    c.disconnect()


def main():
    if not wifi():
        print("no wifi")
        return
    print("kind,mode,size_or_conn_ms,i_or_ram,rtt_ms")
    for rep in range(3):  # repeat connect to get a few connect times
        run("plain", config.MQTT_PORT, False)
        run("tls", config.MQTT_TLS_PORT, True)


main()
