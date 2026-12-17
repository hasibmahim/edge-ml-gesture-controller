"""Point both Picos at a new Wi-Fi network and broker.

Updates WIFI_SSID, WIFI_PASSWORD and MQTT_BROKER in config.py on every connected
Pico (and in the matching local pico/ or pico2/ config.py), then resets the boards.
The password is typed in this terminal and never printed or written anywhere else.

Usage (laptop already on the network the boards should join):
  python pc/set_wifi.py                      # SSID and broker IP taken from this laptop
  python pc/set_wifi.py --ssid "iPhone (2)" --broker 172.20.10.2 --ports COM7 COM8
"""

import argparse
import getpass
import os
import re
import socket
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def current_ssid():
    try:
        out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True,
                             text=True, errors="replace").stdout
        m = re.search(r"^\s+SSID\s+:\s(.+)$", out, re.M)
        return m.group(1).strip() if m else None
    except OSError:
        return None


def current_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))   # no packet is sent; picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def pico_ports():
    from serial.tools import list_ports
    return [p.device for p in list_ports.comports() if p.vid == 0x2E8A]


def mp(port, *args):
    r = subprocess.run([sys.executable, "-m", "mpremote", "connect", port, *args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{port}: mpremote {' '.join(args[:2])} failed: {r.stderr.strip()[:200]}")
    return r.stdout


def set_value(text, key, value):
    line = f"{key} = {value!r}"
    pat = re.compile(rf"^{key}\s*=.*$", re.M)
    return pat.sub(line, text, count=1) if pat.search(text) else text.rstrip() + "\n" + line + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssid", default=current_ssid())
    ap.add_argument("--broker", default=current_ip())
    ap.add_argument("--ports", nargs="*", default=None)
    a = ap.parse_args()
    if not a.ssid or not a.broker:
        sys.exit("Could not detect SSID or IP; pass --ssid and --broker.")
    ports = a.ports or pico_ports()
    if not ports:
        sys.exit("No Pico found on USB.")
    print(f"Network: {a.ssid!r}   broker: {a.broker}   boards: {', '.join(ports)}")
    pw = getpass.getpass(f"Wi-Fi password for {a.ssid!r} (not shown): ")
    if not pw:
        sys.exit("Empty password, nothing changed.")

    for port in ports:
        fd, tmp = tempfile.mkstemp(suffix=".py")
        os.close(fd)
        try:
            mp(port, "fs", "cp", ":config.py", tmp)
            with open(tmp, encoding="utf-8") as f:
                text = f.read()
            text = set_value(text, "WIFI_SSID", a.ssid)
            text = set_value(text, "WIFI_PASSWORD", pw)
            text = set_value(text, "MQTT_BROKER", a.broker)
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            mp(port, "fs", "cp", tmp, ":config.py")
            dev = re.search(r'^DEVICE_NAME\s*=\s*["\'](.+?)["\']', text, re.M)
            dev = dev.group(1) if dev else "?"
            local = os.path.join(ROOT, "pico2" if dev.startswith("pico2") else "pico", "config.py")
            with open(local, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            mp(port, "reset")
            print(f"{port}: {dev} updated and reset (local copy: {os.path.relpath(local, ROOT)})")
        finally:
            os.remove(tmp)


if __name__ == "__main__":
    main()
