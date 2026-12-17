# Edge-ML Gesture Controller (group 13)

A Pico W with the TKJ HAT recognises gestures (shake, circle, flick up, flick down) with a decision tree running on the device. It sends MQTT commands and compares on-device ("edge") with server ("cloud") classification. The team outline and workflow are in [PROJECT_PLAN.md](PROJECT_PLAN.md). The plan we hand in is [plan/plan-group13.tex](plan/plan-group13.tex).

**Status (17 Dec 2026):** done and evaluated on the real boards. Report: [`report/main.pdf`](report/main.pdf) (source `report/main.tex`, built with `report/build.ps1`). Demo video (about 5 min): [OneDrive folder, University of Oulu](https://unioulu-my.sharepoint.com/:f:/r/personal/msyedami26_univ_yo_oulu_fi/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fmsyedami26%5Funiv%5Fyo%5Foulu%5Ffi%2FDocuments%2FIoT2026%20Group13%20Demo%20Video&share=cgqQ8HU6h6DvT6KJyH3FfY25EgUCRkGqhqb%5F9ppgRAVy%5FRVNAA).

| Result (one person, live session) | Edge | Cloud |
|---|---|---|
| Bytes per window | 53 | 1015 |
| Median latency, window to label (ms) | 38 | 384 |
| Live accuracy / macro-F1 | 83% / 0.83 | 95% / 0.95 (circle block repeated, see report) |
| Feedback with Wi-Fi off | 10 of 10 | 0 of 10 |

Deployed model: decision tree depth 5, 14 leaves, 1.7 kB, 71 µs on the Pico (features 38 ms), 0.876 macro-F1 in 5-fold CV on 310 windows from two sessions, about 0.8 when trained on one session and tested on the other. Everyday use: 0.7 false gestures per minute (all flick down). Weak points are in the report: one person only, and cloud latency varied from about 40 ms to 400 ms on the same hotspot.

---

## System Architecture & Visuals

### 1. Three-Layer System Architecture
![System Architecture](plan/architecture.png)

### 2. Group 13 Hardware (Pico WH + TKJ HAT in Handheld Case) & Pin Mapping
![Hardware Overview and Pin Mapping](docs/figures/hardware_overview.png)

### 3. 5-Class IMU Gesture Signatures & Motion-Triggered Segmentation (1.50 s Window)
![Gesture Waveforms](docs/figures/gesture_waveforms.png)

### 4. Edge vs. Cloud Protocol Sequence & Bandwidth Breakdown
```mermaid
sequenceDiagram
    autonumber
    participant IMU as ICM-42670 (50 Hz)
    participant P1 as Pico W 1 (Controller)
    participant B as Mosquitto Broker
    participant CC as Cloud Classifier (PC)
    participant P2 as Pico W 2 (Actuator)
    participant NR as Node-RED / InfluxDB / Grafana

    IMU->>P1: 75 samples × 6 axes (1.5 s window on |ω| > 60°/s)
    alt Edge Mode (On-Device Tree)
        P1->>P1: Extract 40 features + predict(x) (~1–5 ms)
        P1->>B: gesture/<dev>/event (~70 B JSON, only if gesture != idle)
        P1->>B: iot/pico2/command ("on" / "off" on flick_up / flick_down)
        B->>P2: Toggle LED
    else Cloud Mode (Raw Window Offload)
        P1->>B: gesture/<dev>/raw (903 B binary int16)
        B->>CC: Forward raw window
        CC->>CC: Unpack + extract 40 features + predict(x)
        CC->>B: gesture/<dev>/label ("seq,label,conf" ~38 B)
        B->>P1: Deliver label reply
        P1->>B: gesture/<dev>/event (~70 B JSON, if gesture != idle)
    end
    P1->>B: gesture/<dev>/metrics (seq, mode, g, conf, lat_ms, bytes)
    B->>NR: Store gestures & metrics -> Grafana dashboard
```

![Edge vs Cloud Traffic and Baselines](docs/figures/edge_vs_cloud_comparison.png)

### 5. MQTT topics

A topic is the name of the channel a message is published on. Devices never talk to each other directly: each one publishes to the broker (Mosquitto, started from `stack/`), and the broker passes every message on to the devices that subscribed to that topic. In a subscription `+` matches one level (`gesture/+/event` = events from any board) and `#` matches everything below.

`<dev>` is `DEVICE_NAME` in the gesture board's `config.py` (`gesture1` by default).

| Topic | From → to | Message |
|---|---|---|
| `gesture/<dev>/event` | gesture board → lamp, Node-RED | `{"g": "shake", "conf": 0.93, "mode": "edge"}`, one per recognised gesture (never idle) |
| `gesture/<dev>/raw` | gesture board → `pc/cloud_classifier.py` | raw sensor window, cloud mode only |
| `gesture/<dev>/label` | `pc/cloud_classifier.py` → gesture board | `"seq,label,conf"` |
| `gesture/<dev>/metrics` | gesture board → Node-RED, `pc/eval_logger.py` | `{"seq", "mode", "g", "conf", "lat_ms", "bytes"}` per classified window |
| `gesture/<dev>/mode` | anyone → gesture board | `edge`, `cloud` or `hybrid` |
| `gesture/<dev>/status` | gesture board | `online` / `offline` (retained, Last Will) |
| `iot/pico2/command` | gesture board → lamp | `on`, `off` (see the table below) |
| `iot/pico2/telemetry` | lamp | `{"led": 1, "temperature_c": ...}` every 10 s |
| `iot/pico2/status` | lamp | `online` / `offline` (retained, Last Will) |

What the lamp (second Pico with a TKJ HAT) does for each gesture:

| Gesture | Command (`ACTIONS` in `pico/config.example.py`) | Lamp |
|---|---|---|
| flick_up | `on` | Pico LED on, RGB flashes orange |
| flick_down | `off` | Pico LED off, RGB flashes purple |
| shake | none | RGB flashes red |
| circle | none | RGB flashes green |

Test the lamp without the gesture board: `python pc/fake_gesture.py shake` sends exactly what the board sends after a shake. Watch all traffic: `docker exec stack-mosquitto-1 mosquitto_sub -t "#" -v`.

---

## Files

| File | Runs on | What it does |
|---|---|---|
| `pico/hat.py` | Pico | TKJ HAT drivers: ICM-42670 IMU, RGB LED, buzzer, buttons, OLED. MicroPython port based on the TKJHAT SDK (cite it). |
| `pico/features.py` | Pico and PC | Feature extraction (40 numbers per window) and the `Segmenter` that cuts a window when a movement starts. One shared file, so training and the device compute the same thing. |
| `pico/collect.py` | Pico | Data collection: SW2 picks the label, SW1 arms the recorder |
| `pico/main.py` | Pico | The gesture app: edge/cloud mode (SW2 or MQTT), outputs, MQTT events, metrics. Hybrid mode (MQTT only) is an extra. |
| `pico/net.py` | Pico | Wi-Fi + MQTT that reconnects in the background without stopping gesture recognition |
| `pico/bench.py` | Pico | Times feature extraction and each tree depth on the device |
| `pico/config.example.py` | Pico | Copy to `config.py` and fill in |
| `pc/capture.py` | PC | Saves recordings from USB serial to `data/<person>.csv` |
| `pc/train.py` | PC | Compares depths 3/5/8 (leave-one-person-out), saves confusion matrices, per-person results and two baselines, writes `pico/model.py` |
| `pc/export_tree.py` | PC | Turns the scikit-learn tree into plain MicroPython `if/else` code (our own exporter) |
| `pc/cloud_classifier.py` | PC | Cloud mode: classifies raw windows with the same model and replies |
| `pc/eval_logger.py` | PC | Logs the Pico's metrics to CSV during evaluation runs |
| `pc/plots.py` | PC | Summary table with bootstrap confidence intervals, and plots for the report |
| `pc/fake_gesture.py` | PC | Pretends to be the gesture board: sends one gesture's event and lamp command, to test the lamp and dashboard |
| `pc/web_ui.py` + `pc/web_ui_page.html` | PC | Web console: board and lamp status, last result (IDLE included), last raw window, the 40 features, edge vs cloud summary, model and training data, mode switch, lamp on/off. `--load "results/live/*_windows.csv"` reloads a saved session. Its simulator is for demos only: simulated rows are tagged SIM and never enter the summary or the CSV export. |
| `pc/session.py` | PC | Guided live evaluation: edge and cloud blocks with known labels, Wi-Fi off test, everyday use. Writes `results/live/`; in cloud mode it also saves raw windows to `data/live_<person>.csv` (held-out, not for training) |
| `pc/tune.py` | PC | Repeated stratified CV over tree depth and leaf size |
| `pc/train_gru.py` | PC | Bidirectional GRU reference on raw windows (PC only, not deployed) |
| `stack/` | Docker | Mosquitto broker, Node-RED flow (`nodered/flows.json`), InfluxDB v2 and provisioned Grafana dashboard (`grafana/dashboards/gesture_controller.json`) |
| `docs/index.html` | Docs | GitHub Pages project website and print-to-PDF report template |
| `PROJECT_PLAN.md` | Docs | Team outline and workflow: steps, who does what, timeline, open decisions |
| `tests/test_project.py` | PC | 25 tests with fake hardware, stack validation, plus a real MQTT broker test |

## Setup

**PC:**
```bash
pip install numpy scikit-learn matplotlib paho-mqtt pyserial
```

**Pico W:**
1. Flash MicroPython for the Pico W and mount the HAT.
2. Install the two libraries from the Pico's REPL (with Wi-Fi connected):
   ```python
   import mip; mip.install("umqtt.simple"); mip.install("ssd1306")
   ```
3. Copy `hat.py`, `features.py`, `net.py`, `main.py` and your `config.py` to the Pico.

**First check (week 1):** in the REPL, check that the IMU and display respond on the Pico W:
```python
import hat; i = hat.make_i2c(); print(i.scan())   # expect 16, 60, 64, 105 (0x10, 0x3C, 0x40, 0x69)
imu = hat.ICM42670(i); print(imu.read())          # flat on the table: az near 1.0, gyro near 0
```

## Workflow

1. **Collect data.** Each member records about 50 of each gesture, including "idle": ordinary movements that are not gestures.
   - Run `collect.py` on the Pico, close Thonny, then on the PC:
     ```bash
     python pc/capture.py --port COM5 --person m1 --out data/m1.csv
     ```
   - Hold and move the board the same way each time, and agree on that in the group.
2. **Train:**
   ```bash
   python pc/train.py "data/*.csv" --depth 5
   ```
   This writes `pico/model.py`, plus `results/depth_results.csv`, `results/per_person.csv`, `results/baselines.csv`, `results/confusion_depth*.png` and `results/model_d*.py`.
3. **Run the app.** Copy `model.py` to the Pico. `main.py` starts on boot.
4. **Second device:** a second Pico running the code in `pico2/` (see its README) turns its LED on and off with flick up and flick down (see `ACTIONS` in the config), and flashes its HAT's RGB LED in the colour of every gesture.
5. **Evaluate:**
   ```bash
   python pc/cloud_classifier.py --broker localhost
   python pc/session.py --person m1 --reps 20 --minutes 10
   ```
   - The script asks for 20 of each gesture in edge mode, then in cloud mode, then runs the Wi-Fi off test and 10 minutes of everyday use.
   - Copy `results/model_d*.py` to the Pico, run `bench.py`, and save its CSV output as `results/bench.csv`.
   - Make the figures and `report/numbers.tex`:
     ```bash
     python report/figures/make_figures.py
     ```
6. **Tests:**
   ```bash
   python tests/test_project.py
   ```

## Design notes for the report and demo

- **Motion-triggered windows.** A window starts 0.2 s before the rotation speed passes 60 deg/s, and is classified once it is complete (1.5 s). Collection and the live app use the same `Segmenter`, so the training windows line up like the live ones. A plain sliding window was tried first: in the tests it classified half-finished shakes as "circle".
- **Same model in both modes.** The cloud classifier imports the same `features.py` and `model.py`, so edge vs cloud compares only *where* the work happens, not the accuracy.
- **What is measured.** Latency runs from "window complete" to "label known on the Pico", timed with `ticks_ms` on the Pico, so no clock synchronisation is needed. Bytes are MQTT payload plus topic for every message a window causes: the event in edge mode; the raw window, the label reply and the event in cloud mode. The metrics messages and the command to the second Pico are not counted. While a reply is pending, the Pico checks for it every 2 ms.
- **Raw window size.** 6 axes × 75 samples × 2 bytes + 3 header bytes = 903 bytes, sent as int16 in mg and 0.1 deg/s. Edge mode sends about 70 bytes, and only when a gesture is recognised. Cloud mode sends and receives about 1,030 bytes for a gesture and about 960 for an idle movement.
- **Sensor ranges.** The IMU is set to ±8 g and ±1000 deg/s, wider than the SDK default (±4 g, ±250 deg/s), because shakes and flicks would clip.
- **Known limits.**
  - Feature extraction on the Pico may take long enough to delay one sample. The loop resyncs; `bench.py` measures it.
  - umqtt.simple sends at QoS 0 here. MQTT connect can block briefly when the broker is unreachable.
  - umqtt.simple does not notice a lost access point (a publish only fills a buffer). Both boards therefore check `wlan.isconnected()` in their main loop; without it they never reconnected after the hotspot came back (found in the Wi-Fi off test).
  - TLS (`MQTT_SSL` in the config) is written but not tested on hardware.
  - Hybrid mode only helps if the server runs a bigger tree: `python pc/cloud_classifier.py --model results/model_d8.py`.
- **Credits.** The TKJHAT SDK (MIT, University of Oulu, Raisul Islam and Iván Sánchez Milara) is the reference for pins and IMU registers. scikit-learn, umqtt.simple and the ssd1306 driver are libraries. The application logic, features, exporter and evaluation are ours.
