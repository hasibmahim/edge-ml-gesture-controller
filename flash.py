#!/usr/bin/env python3
"""Flash a Pico W + TKJ HAT.

Two apps can be installed:

    collect  the data collector (default)
    gesture  the trained gesture model, which shows the action on the OLED and
             beeps the buzzer

Either way it copies the shared files, installs a main.py that starts the app on
boot, resets the board and checks that it comes up.

Usage:
    python flash.py                     # flash the data collector
    python flash.py --app gesture       # flash the trained gesture app
    python flash.py --port COM5         # pick the serial port yourself
    python flash.py --no-verify         # skip the post-flash serial check

Needs: mpremote (installed automatically if missing) and pyserial (optional,
only used for the verification step).
"""

import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PICO_DIR = HERE / "pico"

# Files every app needs: (local path, name on the device)
COMMON_FILES = [
    (PICO_DIR / "hat.py", "hat.py"),
    (PICO_DIR / "features.py", "features.py"),
]

APPS = {
    "collect": {
        "description": "data collector",
        "files": [(PICO_DIR / "collect.py", "collect.py")],
        "banner": "COLLECT READY",
        "boot": """\
# Boot launcher: start the data-collection program automatically.
# Interrupt with Ctrl-C in the REPL to get a prompt back.
import collect

print("COLLECT READY - SW2 chooses label, SW1 records")
collect.main()
""",
    },
    "gesture": {
        "description": "gesture app",
        "files": [
            (PICO_DIR / "gesture.py", "gesture.py"),
            (PICO_DIR / "model.py", "model.py"),
        ],
        "banner": "GESTURE READY",
        "boot": """\
# Boot launcher: start the gesture app automatically.
# Interrupt with Ctrl-C in the REPL to get a prompt back.
import gesture

print("GESTURE READY - move the board")
gesture.run()
""",
    },
    "mqtt": {
        "description": "gesture app with Wi-Fi/MQTT",
        "files": [
            (PICO_DIR / "model.py", "model.py"),
            (PICO_DIR / "net.py", "net.py"),
            (PICO_DIR / "config.py", "config.py"),
            # main.py is the app itself; it runs on boot, so no launcher is needed.
            (PICO_DIR / "main.py", "main.py"),
        ],
        "dirs": ["umqtt"],
        "banner": "GESTURE MQTT READY",
        "boot": None,
    },
}

SSD1306_URL = (
    "https://raw.githubusercontent.com/micropython/micropython-lib/master/"
    "micropython/drivers/display/ssd1306/ssd1306.py"
)

UMQTT_SIMPLE_URL = (
    "https://raw.githubusercontent.com/micropython/micropython-lib/master/"
    "micropython/umqtt.simple/umqtt/simple.py"
)


def run(cmd, capture=True, quiet=False):
    """Run a command, printing it first. Raises SystemExit with its output on failure."""
    if not quiet:
        print("+", " ".join(str(c) for c in cmd))
    result = subprocess.run(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        text=True,
    )
    if capture and result.stdout and not quiet:
        print(result.stdout.rstrip())
    if result.returncode != 0:
        raise SystemExit("Command failed: %s" % " ".join(str(c) for c in cmd))
    return result.stdout or ""


def mpremote_command():
    """Find mpremote, installing it with pip if necessary."""
    if importlib.util.find_spec("mpremote") is not None:
        return [sys.executable, "-m", "mpremote"]

    exe = shutil.which("mpremote")
    if exe:
        return [exe]

    print("mpremote is not installed; installing it with pip...")
    for extra in ([], ["--user"]):
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", *extra, "mpremote"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode == 0:
            break
    else:
        print(result.stdout)
        raise SystemExit(
            "Could not install mpremote. Run: %s -m pip install mpremote"
            % sys.executable
        )

    if importlib.util.find_spec("mpremote") is not None:
        return [sys.executable, "-m", "mpremote"]
    exe = shutil.which("mpremote")
    if exe:
        return [exe]
    raise SystemExit("mpremote was installed but cannot be found.")


def find_port(mp):
    """Return the serial port of a connected MicroPython board."""
    try:
        listing = run([*mp, "connect", "list"], quiet=True)
    except SystemExit:
        raise SystemExit(
            "No MicroPython board found. Plug in the Pico W and try again, "
            "or pass --port."
        )

    candidates = []
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        device, _serial, ids = parts[0], parts[1], parts[2]
        if not (device.startswith("/dev/") or device.upper().startswith("COM")):
            continue
        if "2e8a" in ids or "micropython" in line.lower():
            candidates.append(device)

    if not candidates:
        raise SystemExit(
            "No MicroPython board found. Plug in the Pico W and try again, "
            "or pass --port."
        )
    if len(candidates) > 1:
        raise SystemExit(
            "More than one board found: %s\nPick one with --port."
            % ", ".join(candidates)
        )
    return candidates[0]


def get_ssd1306(cache_dir):
    """Return a local copy of the SSD1306 driver, downloading it if needed."""
    target = cache_dir / "ssd1306.py"
    if target.exists():
        return target

    print("Downloading the SSD1306 OLED driver...")
    try:
        with urllib.request.urlopen(SSD1306_URL, timeout=30) as response:
            data = response.read()
    except Exception as exc:  # noqa: BLE001 - any network error is a warning here
        print("WARNING: could not download ssd1306.py (%s)." % exc)
        print("         The OLED will stay blank and the label prints over serial instead,")
        print("         but data collection still works.")
        return None

    if b"SSD1306" not in data:
        print("WARNING: downloaded file does not look like the SSD1306 driver; skipping it.")
        return None
    target.write_bytes(data)
    return target


def get_umqtt(cache_dir):
    """Return a local umqtt package, downloading umqtt.simple if needed."""
    target = cache_dir / "umqtt"
    target.mkdir(parents=True, exist_ok=True)
    simple = target / "simple.py"
    init = target / "__init__.py"
    if not init.exists():
        init.write_text("", encoding="ascii")
    if simple.exists():
        return target

    print("Downloading umqtt.simple...")
    try:
        with urllib.request.urlopen(UMQTT_SIMPLE_URL, timeout=30) as response:
            data = response.read()
    except Exception as exc:  # noqa: BLE001 - this app needs MQTT
        raise SystemExit("Could not download umqtt.simple: %s" % exc)
    if b"class MQTTClient" not in data:
        raise SystemExit("Downloaded umqtt/simple.py does not look right")
    simple.write_bytes(data)
    return target


def ensure_remote_dir(mp, port, name):
    """Create a directory on the Pico, ignoring 'already exists'."""
    try:
        run([*mp, "connect", port, "fs", "mkdir", ":" + name], quiet=True)
    except SystemExit:
        pass


def flash(mp, port, ssd1306, files, boot_text):
    """Copy everything and reset the board in one mpremote invocation."""
    cmd = [*mp, "connect", port]
    for source in files:
        destination = ":" + source[1]
        cmd += ["fs", "cp", str(source[0]), destination, "+"]

    if ssd1306 is not None:
        cmd += ["fs", "cp", str(ssd1306), ":ssd1306.py", "+"]

    if boot_text is not None:
        with tempfile.TemporaryDirectory() as tmp:
            boot = Path(tmp) / "main.py"
            boot.write_text(boot_text, encoding="ascii")
            cmd += ["fs", "cp", str(boot), ":main.py", "+", "reset"]
            run(cmd)
    else:
        cmd += ["reset"]
        run(cmd)


def verify(port, banner):
    """Open the serial port, reset, and wait for the boot banner."""
    try:
        import serial
    except ImportError:
        print("pyserial is not installed, skipping the boot check.")
        print("Install it with: %s -m pip install pyserial" % sys.executable)
        return

    # A reset can briefly re-enumerate the USB device, so retry the open.
    last_error = None
    for _attempt in range(5):
        try:
            with serial.Serial(port, 115200, timeout=0.2) as link:
                time.sleep(0.3)
                link.write(b"\x03")  # Ctrl-C: stop anything that is still running
                time.sleep(0.3)
                link.write(b"\x04")  # Ctrl-D: soft reset, which runs main.py
                output = b""
                deadline = time.time() + 6
                while time.time() < deadline:
                    output += link.read(256)
                    if banner.encode() in output:
                        print("Pico booted OK:", banner)
                        return
                break
        except Exception as exc:  # noqa: BLE001 - retry while USB settles
            last_error = exc
            time.sleep(0.5)
    else:
        print("Could not verify over %s: %s" % (port, last_error))
        return

    text = output.decode("utf-8", "replace").strip()
    print("WARNING: did not see %r in the serial output." % banner)
    if text:
        print("Last output from the Pico:")
        print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", choices=sorted(APPS), default="collect",
                        help="which app to install (default: collect)")
    parser.add_argument("--port", help="serial port, e.g. /dev/ttyACM0 or COM5")
    parser.add_argument("--no-verify", action="store_true",
                        help="do not check the boot banner after flashing")
    args = parser.parse_args()

    app = APPS[args.app]
    files = COMMON_FILES + app["files"]
    for path, _name in files:
        if not path.is_file():
            raise SystemExit("Missing file: %s" % path)

    mp = mpremote_command()
    port = args.port or find_port(mp)
    print("Flashing the %s to %s" % (app["description"], port))

    cache_dir = Path(tempfile.gettempdir()) / "edge-ml-gesture-flash"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.app == "mqtt":
        umqtt = get_umqtt(cache_dir)
        files += [
            (umqtt / "simple.py", "umqtt/simple.py"),
            (umqtt / "__init__.py", "umqtt/__init__.py"),
        ]
        for name in app.get("dirs", []):
            ensure_remote_dir(mp, port, name)
    ssd1306 = get_ssd1306(cache_dir)

    flash(mp, port, ssd1306, files, app["boot"])
    time.sleep(0.5)  # let the USB device settle after the reset

    if not args.no_verify:
        verify(port, app["banner"])

    print()
    print("Done. The Pico is running the %s." % app["description"])
    if args.app == "gesture":
        print("  Move the board: the OLED shows the action and the buzzer beeps.")
    elif args.app == "mqtt":
        print("  Config: pico/config.py (Wi-Fi + broker)")
        print("  Topics: gesture/gesture1/event, gesture/gesture1/metrics, iot/pico2/command")
        print("  The Pico prints 'MQTT connected' once the broker link is up.")
    else:
        print("  SW2: choose label    SW1: record")
        print("On the PC: python pc/capture.py --port %s --person m1 --out data/m1.csv"
              % port)


if __name__ == "__main__":
    main()
