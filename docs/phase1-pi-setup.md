# Phase 1: one camera and the model on the Raspberry Pi 5

Goal: detection runs on the Pi with a live camera, and you have a table of FPS / RAM / temperature.

## 1. Flash and connect
1. Raspberry Pi Imager -> Raspberry Pi OS **64-bit** (Lite is enough; Desktop uses more RAM).
2. In the Imager's settings: hostname `aware`, user/password, your **2.4/5 GHz Wi-Fi**, and enable **SSH**.
3. Use the official 27 W power supply and an active cooler or fan. Without them the Pi throttles.
4. From the laptop: `ssh <user>@aware.local` (or the IP from the router page).
5. `sudo apt update && sudo apt full-upgrade -y && sudo reboot`

## 2. Install
```bash
sudo apt install -y git python3-venv python3-dev libgl1 libglib2.0-0
git clone https://github.com/mohamedalbadrawy/AWARE-project.git
cd AWARE-project && git checkout phase-1-pi-benchmark   # until it is merged
cd python
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
`pip install ultralytics` pulls PyTorch; it is large, so use a good SD card and wait.

## 3. Camera check
Flash `firmware/CameraWebServer` to the ESP32-CAM (copy `secrets.h.example` to `secrets.h` first), then from the Pi:
```bash
curl -s -o test.jpg http://192.168.1.101/capture && ls -l test.jpg
python -c "import cv2; c=cv2.VideoCapture('http://192.168.1.101:81/stream'); print(c.read()[0])"   # True
```
Only one client can use `/stream` at a time, so close the browser tab first.
No camera yet? Use a recorded video of the model: `--source test.mp4`.

## 4. Benchmark
In a second SSH window run `watch -n 2 vcgencmd measure_temp` if you want to see the temperature live.
```bash
python tools/benchmark.py --source http://192.168.1.101:81/stream
```
It tests PyTorch and NCNN at imgsz 640, 416 and 320 (200 frames each, 20 s rest between runs) and appends to `benchmark_results.csv`.
Also run it once with a **video file** so the network is not part of the measurement.

## 5. Done when
- [ ] `/capture` and `/stream` work from the Pi
- [ ] The table is filled (copy it into the roadmap / paper)
- [ ] `throttled` is `0x0` in every row
- [ ] NCNN at your chosen imgsz gives enough FPS for the model-car speed, and counting still looks right on a real frame
