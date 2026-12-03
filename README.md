# Retrolens — counting + hand portal, desktop and web

Retrolens counts people and objects from a webcam or video with YOLO11 +
ByteTrack, and keeps the original 11 hand-gesture portal filters. Windows
title: **Retrolens**.

There are **two modes**:

- **Desktop** (`python main.py`) — local webcam/video, OpenCV window, hand portal filters.
- **Web** (`uvicorn server.app:app`) — AWS servers have no webcam, so the browser captures the camera with `getUserMedia` and streams 640 px JPEG frames over WebSocket to the server. The server reuses the same `Detector` and `counting` modules; `detector.py` and `counting/` have no `cv2.VideoCapture`, `imshow`, desktop threads or keyboard dependencies.

Architecture:

```
Desktop:  camera thread -> inference -> render -> imshow (main thread)
Web:      browser getUserMedia -> 640px JPEG @12fps -> WS /ws
          -> per-session inbox(maxsize=1) -> shared fair YOLO worker
          -> JSON {boxes(normalized), counts, infer_ms} -> browser overlay
```

## Web quick start (local)

```bat
pip install -r requirements-server.txt
REM Generate strong secrets (required: AUTH_PASSWORD and TOKEN_SECRET must be >=16 chars)
python -c "import secrets; print(secrets.token_hex(24))"  REM copy output -> AUTH_PASSWORD
python -c "import secrets; print(secrets.token_hex(32))"  REM copy output -> TOKEN_SECRET
set AUTH_PASSWORD=<paste-generated-password>
set TOKEN_SECRET=<paste-generated-token-secret>
set API_KEY=<paste-or-generate-script-key>
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --ws-max-size 4194304
REM open http://127.0.0.1:8000/ and log in with AUTH_PASSWORD
```

## Web quick start (ngrok)

```bat
REM Start server on loopback, then expose with ngrok
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --ws-max-size 4194304
ngrok http 8000
REM Open the ngrok https URL in browser and log in
```

If behind a trusted proxy chain, set `TRUSTED_PROXY_IPS` (comma-separated) so rate limiting uses the correct client IP. Default trusts loopback only.

## Required env vars

| Var | Required | Notes |
|---|---|---|
| `AUTH_PASSWORD` | yes | >=16 chars, not a known default |
| `TOKEN_SECRET` | yes | >=16 chars, not a known default |
| `API_KEY` | for scripts | Used by scripts via `X-API-Key`; never in URL |
| `TRUSTED_PROXY_IPS` | when proxied | Comma-separated trusted proxy IPs; default `127.0.0.1,::1,localhost` |

Other env settings: `TOKEN_TTL`, `CORS_ORIGINS`, `MAX_SESSIONS`, `RATE_LIMIT_PER_MIN`, `MAX_FRAME_BYTES`, `MODEL_WEIGHTS`, `DEVICE`, `IMGSZ`, `CONF`, `IOU`, `MIN_HITS`, `CLASSES`.

Endpoints: `/` static client, `POST /auth/token` (password -> signed token), `/health`, `/metrics`, `/ws` binary JPEG in / JSON out.

## Web hotkeys

| Key | Action | Notes |
|---|---|---|
| Tab | Menu open/close | |
| H | Hints on/off | |
| Q | Disconnect | Confirmation dialog |
| M | Mode | Shows "Portal/Both unavailable on web; mode remains COUNTING" |
| R | Reset counts | |
| + / - | Confidence | Server-confirmed, debounced |
| [ / ] | IoU | Server-confirmed, debounced |
| L | Draw line | Drag; throttled updates + final send |
| Z | Draw zone | Click points; close near first point |
| S | Screenshot | Browser-side PNG; if stopped shows message; on iPhone if opened in tab long-press/Share |
| W | Fullscreen | Fullscreen API or pseudo-fullscreen fallback; does not rely on Esc |
| P | Pause/Resume | P only (Space not used) |
| Menu: Camera | Flip Front/Back | Defaults to back camera (`facingMode: environment`), switchable while running |
| Menu/Wheel/Pinch: Zoom + Pan | Zoom in/out/reset, drag/pinch pan | Digital crop (1x-4x); capture+overlay stay aligned for better small/off-center target detection |
| Tap target | Lock/follow object | Tap a box to lock target; auto-pan follows when zoomed; Esc unlocks |
| Esc | Close menu/cancel draw | |

Hotkeys are ignored while typing in inputs. The Q disconnect confirmation uses a native modal dialog (blocks input while open).

## Web vs local differences

- **Tracking/counting**: Web uses per-session centroid ByteTracker with velocity+Hungarian/greedy assignment and upstream IDs stripped for isolation; local desktop uses Ultralytics tracker (`persist=True`). Counts/IDs can differ in complex crossings/occlusions.
- **Portal**: Portal/Both unavailable on web server (counting only).
- **Quality values**: Web HUD shows web values: imgsz (server), infer ms (server), rtt ms (client), jpeg KB, recv fps (client). No stride governor.

## Known limits

- Long pause (>=3s) clears tracks but keeps totals; the same person can get a new track ID and Total unique may increase by 1 after min_hits. IDs are monotonic per session (never reused).
- Low-FPS/low-light cameras can produce unstable detection/counting; camera mode probing is hardware/driver dependent.
- Browser WebSocket/control limits apply; final line send has bounded retries but extreme spam can be rate-limited.
- iPhone fullscreen may use pseudo-fullscreen fallback when Fullscreen API is unavailable.


The shared worker uses a single FIFO ready queue: each session has one pending frame (maxsize-1 inbox), so sessions are served strictly oldest-waiting-first. JPEG decode and inference run in thread pools, never on the asyncio loop.

Deployment: `Dockerfile` (CUDA), `Dockerfile.cpu`, `docker-compose.yml`, `.dockerignore`, and the full EC2 + ALB/ACM/Route53 + cost/teardown guide in `deploy/aws/README.md`.

Tests: `python -m pytest tests -q` (desktop + server tests).

## Quick start (Windows venv)

```bat
cd /d "D:\Project\from Github\Hand-Trace\python-handtrack"
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python main.py --camera 0 --mode counting
python main.py --camera 0 --mode both          # counting + hand portal
python main.py --source video.mp4 --no-display # video / validation
python main.py --list-cameras                   # enumerate cameras
python main.py --selftest --source video.mp4 --frames 120
python benchmark.py --source 0 --duration 30
python -m pytest tests -q
```

Python 3.11/3.12 is required (pinned torch wheels do not support 3.14).

## What the display does

Overlays are drawn on the native camera frame, then one function
(`render.fit_letterbox`) places it into the window canvas with correct aspect
ratio, centred letterboxing and interpolation chosen by scale. This is the fix
for the old "thin strip at the bottom of a black window" bug. `imshow`,
`waitKey` and mouse callbacks run on the main thread; the render thread only
draws into a maxsize-1 queue.

- Top-left compact card: **PERSON** now, total unique, coloured class rows, line in/out, quality level.
- Top-right pill: LIVE dot, display FPS, inference ms, device, real camera size (`(camera max)` when 1080p is unavailable).
- Bottom: one thin hint bar, toggle with `H`.
- Right: a hamburger button (or `Tab`) opens one collapsible, word-labelled menu.

## UI controls

| Input | Action |
|-------|--------|
| `Tab` / hamburger | open/close the side menu |
| `H` | show/hide the hint bar |
| `Q` or window X | quit |
| `M` | cycle Counting → Portal → Both (also three Mode buttons) |
| `R` | reset counts |
| `+` / `-` | confidence (also menu Confidence -/+) |
| `[` / `]` | IoU (also menu IoU -/+) |
| `L` | draw a count line (two clicks) |
| `Z` | draw a count zone (two clicks) |
| `F` | next portal filter |
| `S` | screenshot |
| `W` | fullscreen |
| menu **Pause / Resume** | freeze/resume detection |

Menu groups: **Mode** (Counting / Portal / Both), **Detection** (Confidence -/+, IoU -/+), **Counting** (Draw line, Draw zone, Reset counts, Pause), **View** (Next filter, Screenshot, Fullscreen, Close menu), Quit.

## Performance

- CPU defaults: `yolo11n` at `--imgsz 480`, detector every 2nd frame
  (`--frame-skip`), tracker carries boxes in between. An adaptive governor
  raises/lowers the stride when inference exceeds the frame budget; the current
  level appears in the HUD.
- Hand tracking runs only in portal/both modes; the segmenter only for GALAXY,
  at `--seg-imgsz` and upscaled.
- On CPU, ONNX export is benchmarked once against PyTorch when the optional
  `onnx onnxruntime` extras are installed; the winner is cached in `models/`.
  Use `--no-auto-export` to disable.
- Startup prints detected hardware. If `nvidia-smi` finds a GPU but
  `torch.cuda` is False, it prints the CUDA wheel install command and continues
  on CPU.

## Camera

First start probes DSHOW/MSMF × MJPG/YUY2 × 1080p/720p/480p, warms up the
stream, measures FPS and caches the best mode in `camera_profile.json`; later
starts are fast. Use `--reprobe` to redo it. 1080p is **not faked**: if the
camera refuses it, the app uses the real maximum (e.g. `1280x720 (camera max)`)
and says so in the HUD and log.

## Self-test and tests

```
python main.py --selftest --source video.mp4 --frames 120
python -m pytest tests -q
```

The self-test runs the whole pipeline headless, writes five rendered PNGs into
`selftest_out/`, prints FPS/latency/dropped frames and exits non-zero if the
video region is degenerate or covers <70% of a sane canvas.

## Tuning

| Hardware | Model | imgsz | frame-skip | Expectation |
|----------|-------|-------|------------|-------------|
| CPU 8+ cores | yolo11n | 480 | 2 | best starting point |
| CPU, more accuracy | yolo11s | 640 | 2 | slower, better small objects |
| Intel CPU + OpenVINO extras | exported model | 480 | 1-2 | often faster than PyTorch |
| CUDA GPU | yolo11s | 640 | 1 | FP16 automatic, 45-60 FPS |
| CUDA GPU, max accuracy | yolo11m | 1080 | 1 | `--max-accuracy` |

Occlusion, crowds, distant/small objects, low light and ID switches still
cause counting errors. Raise `--imgsz`, use a larger model, improve lighting,
place the count line where objects cross one at a time, and raise `--min-hits`.

## CLI highlights

`--camera`, `--source`, `--width`, `--height`, `--fps`, `--fourcc`, `--model`, `--weights`/`--engine`, `--imgsz`, `--frame-skip`, `--conf`, `--iou`, `--classes`, `--device`, `--mode`, `--min-hits`, `--line`, `--zone`, `--log`, `--log-format`, `--export`, `--no-auto-export`, `--reprobe`, `--list-cameras`, `--selftest`, `--frames`, `--no-display`, `--window-size`, `--window-scale`, `--fullscreen`, `--duration`, `-v`.
