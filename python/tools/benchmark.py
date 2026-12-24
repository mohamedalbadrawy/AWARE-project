"""Phase 1 benchmark: YOLOv8n speed / RAM / temperature on the Raspberry Pi 5.

Examples (run from the python/ folder, inside the venv):
    python tools/benchmark.py --source http://192.168.1.101:81/stream
    python tools/benchmark.py --source test.mp4 --imgsz 640 416 320 --formats pt ncnn

Writes results to benchmark_results.csv (appended) and prints a table.
"""
import argparse
import csv
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import cv2
import psutil
from ultralytics import YOLO

# COCO ids: person, car, motorcycle, bus, truck
CLASSES = [0, 2, 3, 5, 7]


def cpu_temp_c():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return float("nan")


def throttled():
    """Raw value of `vcgencmd get_throttled`; 0x0 means no throttling happened."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return out.strip().split("=")[-1]
    except (OSError, subprocess.SubprocessError):
        return "n/a"


def open_source(src):
    return cv2.VideoCapture(int(src) if src.isdigit() else src)


def read_frame(cap, src):
    ok, frame = cap.read()
    if not ok and Path(src).is_file():  # loop local video files
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    return frame if ok else None


def load_model(weights, fmt, imgsz):
    if fmt == "pt":
        return YOLO(weights)
    stem = Path(weights).stem
    target = Path(f"{stem}_{imgsz}_ncnn_model")
    if not target.exists():
        exported = Path(YOLO(weights).export(format="ncnn", imgsz=imgsz))
        shutil.move(str(exported), str(target))
    return YOLO(str(target), task="detect")


def run_one(args, fmt, imgsz):
    model = load_model(args.weights, fmt, imgsz)
    cap = open_source(args.source)
    proc = psutil.Process()
    lat, rss, temps = [], [], []

    for i in range(args.warmup + args.frames):
        frame = read_frame(cap, args.source)
        if frame is None:
            print("  could not read a frame, stopping early")
            break
        t0 = time.perf_counter()
        model.predict(frame, imgsz=imgsz, classes=CLASSES, conf=args.conf, verbose=False)
        dt = time.perf_counter() - t0
        if i >= args.warmup:
            lat.append(dt)
            if i % 20 == 0:
                rss.append(proc.memory_info().rss / 1e6)
                temps.append(cpu_temp_c())
    cap.release()
    if not lat:
        return None

    lat_sorted = sorted(lat)
    return {
        "format": fmt,
        "imgsz": imgsz,
        "frames": len(lat),
        "fps": round(1 / statistics.mean(lat), 2),
        "latency_ms_avg": round(statistics.mean(lat) * 1000, 1),
        "latency_ms_p95": round(lat_sorted[int(len(lat) * 0.95) - 1] * 1000, 1),
        "proc_rss_mb": round(max(rss), 0),
        "system_ram_used_mb": round((psutil.virtual_memory().total - psutil.virtual_memory().available) / 1e6, 0),
        "swap_used_mb": round(psutil.swap_memory().used / 1e6, 0),
        "temp_c_max": round(max(temps), 1),
        "throttled": throttled(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="camera URL, video file, or webcam index")
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--imgsz", type=int, nargs="+", default=[640, 416, 320])
    p.add_argument("--formats", nargs="+", default=["pt", "ncnn"], choices=["pt", "ncnn"])
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--cooldown", type=int, default=20, help="seconds to rest between runs")
    p.add_argument("--out", default="benchmark_results.csv")
    args = p.parse_args()

    rows = []
    for fmt in args.formats:
        for sz in args.imgsz:
            print(f"== {fmt} @ {sz} ==")
            row = run_one(args, fmt, sz)
            if row:
                print("  ", row)
                rows.append(row)
            time.sleep(args.cooldown)  # let the Pi cool between runs

    if rows:
        new = not Path(args.out).exists()
        with open(args.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
