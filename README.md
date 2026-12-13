# AWARE - AI-driven smart traffic management

Graduation project, Computer and Communications Engineering, Mansoura University.

Fixed-timer traffic lights ignore what is actually on the road. AWARE watches each lane
with a camera, counts vehicles with YOLOv8, adapts the green time to the traffic, gives
priority to ambulances, and records red-light violations.

> **Status:** working two-lane prototype on a physical mock-up. The vision side is being
> moved from a laptop to a Raspberry Pi 5 (see [Roadmap](#roadmap)). Nothing here has
> been validated on a real road.

## How it works

Current prototype:

```
ESP32-CAM x2 --Wi-Fi (MJPEG, port 81)--> Laptop (python/main.py, YOLOv8)
                                              |
                                  HTTP POST /update  (counts, emergency)
                                              v
                                    ESP32 controller --> traffic LEDs + 2 LCDs
                                              ^
                                  LM393 sound sensor (siren)
```

Planned target (in progress):

```
ESP32-CAM x2 --Wi-Fi 2.4GHz--> Raspberry Pi 5 (YOLO) --USB Serial--> ESP32 controller
                                  |-> SQLite -> Dashboard
                                  |-> mail queue -> Gmail (violation photos)
```

The ESP32 controller stays responsible for the lights. If the vision side goes quiet it
falls back to a fixed 15 s green per lane, so the intersection never freezes.

Modes on the controller: **AI** (green time grows with the vehicle count, bounded 5-60 s),
**Fallback** (no data for 10 s), **Emergency** (siren detected by the sound sensor *and*
a red-dominant vehicle seen by the camera -> that lane gets green for 20 s).

What `python/main.py` does per frame: vehicle counting, red-light violation snapshots,
ambulance guess by red colour ratio, low-light enhancement (CLAHE), wrong-way, stalled
vehicle / possible accident, and pedestrian-on-crosswalk alerts. The last four are
experimental and their zones/thresholds are still being tuned.

## Repository layout

| Path | What it is |
|---|---|
| `python/main.py` | Vision pipeline (YOLOv8 tracking + rules + sending to the ESP32) |
| `python/yolov8n.pt` | YOLOv8-nano weights (pre-trained, COCO) |
| `firmware/CameraWebServer/` | ESP32-CAM (AI-Thinker) firmware: `/capture` on port 80, `/stream` on port 81 |
| `firmware/traffic_esp32/` | Controller firmware: lights, LCDs, sound sensor, `/update` and `/status` |
| `docs/` | Papers and photos of the mock-up |

## Setup

### 1. Firmware (Arduino IDE, ESP32 board package)

Each sketch needs its own `secrets.h` (git-ignored) with your Wi-Fi settings:

```
cp firmware/CameraWebServer/secrets.h.example firmware/CameraWebServer/secrets.h
cp firmware/traffic_esp32/secrets.h.example   firmware/traffic_esp32/secrets.h
```

Edit both files (SSID, password, gateway). The ESP32 only works on 2.4 GHz Wi-Fi.

- **Cameras:** board AI-Thinker ESP32-CAM, PSRAM enabled. Before flashing the second
  camera set `CAM_ID` to `"cam2"` and `STATIC_IP` to `192.168.1.102` in `CameraWebServer.ino`.
- **Controller:** needs the `ArduinoJson` and `LiquidCrystal_I2C` libraries.
- Each camera stream accepts **one client at a time**. Do not leave a browser tab open on
  `:81/stream` while the vision program runs.
- Quick camera check: open `http://<camera-ip>/capture` (the root URL has no page).

Default addresses used in the sketches: controller `192.168.1.100`, cameras `.101` / `.102`.

### 2. Vision pipeline

```
cd python
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Camera URLs and the controller address are constants at the top of `main.py`
(`CAM1_URL`, `CAM2_URL`, `ESP32_URL`) and still point to the old `192.168.137.x`
hotspot network - change them to your network. If a camera is offline the program
falls back to `lane1.mp4` / `lane2.mp4` in the working directory when they exist.
Violation snapshots are written to `python/dataset/` (git-ignored). Press `Q` to quit.

### Controller API

- `POST /update` with `{"lane1": 5, "lane2": 3, "emergency": false, "ambulance_lane": 0}`
- `GET /status` -> mode, light state per lane, counts, siren flag

There is no authentication yet - use it only on a trusted network.

## Roadmap

0. Repository cleanup (this step)
1. Run the model on the Raspberry Pi 5 with one camera, measure FPS/RAM/temperature
2. Two cameras, one tracker per camera
3. ESP32 over USB serial, signal-safety fixes, heartbeat + fallback
4. Violation and ambulance rules tuned on the mock-up
5. SQLite storage and a web dashboard
6. Violation photos by email
7. Autostart, long-run tests, updated paper

## Docs

- `docs/research-paper.pdf` - project paper
- `docs/AWARE_Paper.docx` - earlier draft; it still describes YOLOv5 and a USB serial
  link and does not match the current code. It is being updated.
