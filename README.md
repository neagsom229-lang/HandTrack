# Retrolens — real-time object/person counting + hand portal filters

Retrolens now does two things at once:

1. **Counting mode** — YOLO11 + ByteTrack on a genuine 1080p camera stream, with *in-frame now*, *total unique by track ID*, and optional virtual **line/zone** in/out counts. A large **PERSON** counter is always on screen.
2. **Portal mode** — the original 11 hand-gesture filters, unchanged: make a tilted 4-point window with your thumb/index fingertips on two hands and the effect is applied only inside it.

The two modes can run together (`--mode both`, default) or independently.

---

## Features

- 1920x1080 @ 30/60 FPS MJPG capture with real-value readback and 1080p → 720p → default fallback
- Windows `CAP_DSHOW`/`CAP_MSMF`, Linux `CAP_V4L2`, macOS `CAP_AVFOUNDATION`
- Automatic camera reconnect on read failure
- YOLO11n/s/m (or custom weights), auto device CUDA > MPS > CPU, FP16 on CUDA
- Built-in ByteTrack, `min-hits` rule against ID flicker, per-class counters
- Mouse-drawn count line (`l`) and count zone (`z`)
- Three-thread pipeline: capture → inference → render; oldest frames dropped, display never blocks
- MediaPipe hands only in portal mode; segmenter only for GALAXY, at reduced resolution
- Live FPS, capture FPS, inference latency, dropped-frame HUD
- CSV/JSONL count logging, screenshot key, ONNX/TensorRT/OpenVINO export
- Video-file validation against manually counted ground truth, plus a 30-second benchmark

---

## Project structure

```text
python-handtrack/
├── main.py                    # entry point / CLI / keyboard controls
├── config.py                  # dataclasses + argparse
├── camera.py                  # 1080p capture, backend selection, fallback, reconnect
├── detector.py                # YOLO11 wrapper, device/FP16, export
├── counting/
│   ├── __init__.py
│   ├── tracker.py             # stable IDs / hit counts / synthetic IDs
│   └── counter.py             # in-frame, total unique, line/zone, CSV/JSONL log
├── gestures.py                # MediaPipe hands + low-res segmenter + portal geometry
├── filters.py                 # the 11 original filters + dynamic galaxy background
├── hud.py                     # boxes, count HUD, portal overlay, mouse line/zone
├── pipeline.py                # threaded capture → inference → render
├── benchmark.py               # 30-second FPS/latency report
├── validate_video.py          # video counting vs ground truth
├── tests/
│   ├── test_counter.py
│   ├── test_filters.py
│   └── sample_ground_truth.json
├── hand_landmarker.task       # existing MediaPipe hand model
├── selfie_segmenter.tflite    # existing MediaPipe segmenter model
├── requirements.txt
└── README.md
```

---

## Install (Windows, venv) — exact commands

Open **Command Prompt** in the project folder (or paste the first line):

```bat
cd /d "D:\Project\from Github\Hand-Trace\python-handtrack"
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python **3.11 or 3.12** is required (the pinned PyTorch/torchvision wheels do not support Python 3.14). If `py -3.12` is unavailable, install 3.12 from python.org and use `python -m venv venv`.

**Always activate the venv before using `python`**, or call `venv\Scripts\python.exe` directly. If you see `ModuleNotFoundError: No module named numpy / cv2 / pytest`, your shell is using the system Python (e.g. `C:\Python314\python.exe`) instead of the venv — run `venv\Scripts\activate` first. `run.bat` does this for you: `run.bat --camera 0 --mode counting`.

For a CUDA GPU, install the matching PyTorch wheels from <https://pytorch.org/get-started/locally/> instead of the two `torch` lines in `requirements.txt` (keep the same versions). CUDA is auto-detected; nothing else needs changing.

Linux/macOS:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py --camera 0
```

The first run of counting mode downloads `yolo11n.pt` automatically (~5 MB). Existing `hand_landmarker.task` and `selfie_segmenter.tflite` files are used as-is.

---

## Run

```bat
REM Both features, 1080p webcam 0 (default)
python main.py

REM Explicit camera, 60 FPS request, faster small model
python main.py --camera 0 --fps 60 --model yolo11n --imgsz 640

REM Counting only, headless, log every frame
python main.py --source 0 --mode counting --no-display --log counts.csv

REM Different camera index / model / classes
python main.py --camera 1 --model yolo11s --classes person,car,bottle --conf 0.55

REM Validate a video clip without a webcam
python main.py --source video.mp4 --mode counting --no-display --log video_counts.csv
```

`--source` accepts either a camera index (`0`, `1`) or a video path (`video.mp4`). A video source is processed once and the app exits at end-of-file.

### Keyboard controls

| Key | Action |
|-----|--------|
| `q` | quit |
| `m` | cycle mode: counting → portal → both |
| `c` | toggle counting on/off |
| `r` | reset all counts and track IDs |
| `+` / `=` , `-` / `_` | raise/lower confidence by 0.05 |
| `[` , `]` | lower/raise IoU by 0.05 |
| `f` | next portal filter (gesture also works) |
| `s` | save screenshot to `screenshots/` |
| `l` | arm virtual count **line** — click two points |
| `z` | arm virtual count **zone** — click two opposite corners |

Gesture control is preserved: bring both index fingertips together, or touch thumb and pinky on one hand, to advance the filter.

### CLI reference

`--camera`, `--source`, `--width`, `--height`, `--fps`, `--fourcc`, `--model` (`yolo11n|s|m|l|x`), `--weights`/`--engine`, `--imgsz`, `--conf`, `--iou`, `--classes` (`all` for every COCO class), `--device` (`auto|cuda|mps|cpu`), `--fp16`/`--no-fp16`, `--max-accuracy`, `--tracker`, `--mode`, `--min-hits`, `--line`, `--zone`, `--log`, `--log-format`, `--log-interval`, `--screenshot-dir`, `--hand-model`, `--seg-model`, `--seg-imgsz`, `--export`, `--no-display`, `--duration`, `--show`, `-v/--verbose`.

Run `python main.py --help` for the full list with defaults.

### Model export

```bat
python main.py --export onnx --model yolo11s --imgsz 640
python main.py --engine yolo11s.onnx --mode counting
```

TensorRT needs a CUDA GPU; OpenVINO needs `pip install openvino nncf`. Exported models have no native ByteTrack IDs, so `counting/tracker.py` falls back to nearest-centroid identity association.

---

## How counting works

- **In frame now** — number of detections of that class on the current frame.
- **Total unique** — each tracker ID is added once, and only after it has been seen at least `--min-hits` frames; this suppresses flicker from brief false detections.
- **Line/zone in-out** — the centroid's side of the line (or presence inside the rectangle) is compared frame-to-frame; a crossing must also intersect the drawn segment, so distant objects don't count. **IN** = crossing from the right side of the directed line (first click → second click) to its left side; draw the two clicks in the opposite order to swap IN/OUT.
- **PERSON** — read directly from the COCO `person` class; always shown large.

Counts can be wrong with heavy occlusion, dense crowds, very small/distant objects, low light, motion blur or ID switches. Helpful settings: higher `--imgsz` (960/1080), a larger model (`yolo11s`/`yolo11m`), `--max-accuracy`, better lighting, a count line away from overlaps, and a slightly higher `--min-hits`. A counted line should be placed where people cross one at a time.

---

## Benchmark

```bat
python benchmark.py --source 0 --model yolo11n --imgsz 640 --duration 30
python benchmark.py --source video.mp4 --model yolo11s --imgsz 960 --duration 30
```

Prints average/min **capture FPS**, **display FPS** and average/min/p95/max latency (ms) for inference, hand tracking and render, plus dropped frames. Full data is written to `benchmark_report.json`. Benchmarks run headless by default; add `--show` to include window rendering.

---

## Validate against a sample video

1. Edit `tests/sample_ground_truth.json` with numbers **you counted by hand** in your clip:
   - `in_frame_peak` — most objects of that class visible at one time
   - `total_unique` — distinct objects seen during the whole clip
   - `line`/`zone` — in/out crossings of your drawn line/zone
2. Run:

```bat
python validate_video.py --source video.mp4 --gt tests/sample_ground_truth.json --model yolo11s --imgsz 960 --conf 0.5 --min-hits 3
```

It prints PASS/FAIL per metric and writes `validation_report.json`. Exit code is 0 only when all checks pass.

Unit tests (no camera required):

```bat
python -m pytest tests -q
```

---

## Tuning table

Expectations are indicative; actual numbers depend on CPU/GPU, camera driver, resolution and Python build.

| Hardware | Model | imgsz | Expected inference | Display FPS expectation | Notes |
|----------|-------|-------|--------------------|-------------------------|-------|
| RTX 3060 / 4060 | `yolo11n` | 640 | 5–10 ms | 60 (camera-limited) | FP16 on by default |
| RTX 3060 / 4060 | `yolo11s` | 640 | 10–18 ms | 45–60 | good accuracy/speed balance |
| RTX 3060 / 4060 | `yolo11m` + `--max-accuracy` | 1088 | 40–70 ms | 15–25 | highest accuracy |
| GTX 1650 / RTX 2060 | `yolo11n` | 640 | 12–20 ms | 30–50 | use `--no-fp16` if unstable |
| CPU, 8+ cores (i7/Ryzen 7) | `yolo11n` | 640 | 45–80 ms | 12–20 | start here on CPU |
| CPU, 8+ cores | `yolo11n` | 416 | 25–45 ms | 20–30 | faster, fewer small objects |
| CPU, 8+ cores | `yolo11s` | 640 | 90–160 ms | 6–12 | use only when accuracy matters |
| Apple M1/M2 (MPS) | `yolo11n` | 640 | 25–45 ms | 20–35 | MPS FP16 disabled automatically |

Portal mode adds ~2–6 ms for hand landmarks and ~3–10 ms for GALAXY segmentation (at `--seg-imgsz 256`). The display FPS is capped by the camera's real FPS; use the HUD/benchmark inference latency to judge headroom.

---

## Troubleshooting

- **"Could not open camera/video source"** — try `--camera 1`, close other apps using the camera, or check device permissions. On Windows, DSHOW is tried first, then MSMF.
- **Camera opens at 640x480** — some webcams/drivers refuse MJPG at 1080p. The app logs the real values and tries 720p automatically; a USB 2.0 cable or a camera with MJPG support usually fixes it.
- **Low FPS** — lower `--imgsz`, use `--model yolo11n`, run `--mode counting` only, and check `--no-display` for headless throughput.
- **Counts jump / duplicate IDs** — increase `--min-hits`, raise `--conf`, improve lighting, or use a count line.
- **GALAXY does nothing** — ensure `selfie_segmenter.tflite` is present next to `main.py` and switch to that filter with `f` or the gesture.
- **MediaPipe errors** — the app keeps running without portal mode; check the model files and MediaPipe version (`pip show mediapipe`).
- **CUDA/TensorRT export fails** — verify driver/CUDA compatibility; ONNX is the portable fallback.

---

## Design notes

- Frames are mirrored once at capture, then reused through a pool; colour conversion happens once per frame, and filters touch only the portal ROI.
- Queues hold at most one frame; stale frames are dropped rather than queued, so latency stays bounded.
- Camera failure bursts trigger a rate-limited reconnect; empty detections are a normal, safe state everywhere.
- MediaPipe timestamps come from `time.monotonic()` with a strict `+1 ms` guarantee (never `time.time_ns()`).
