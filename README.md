# Retrolens

Retrolens is a real-time people/object counting and hand-gesture portal application with two runtime modes:

- **Desktop (local)**: OpenCV window, local webcam/video, counting + hand portal filters.
- **Web (server + browser)**: browser captures camera via `getUserMedia`, streams JPEG frames over WebSocket, and receives server-side detection/counting results for overlay rendering.

The web path reuses the same detection/counting core while keeping session state isolated per client.

## Highlights

### Web
- Live browser camera streaming (WebSocket, JPEG frames)
- Per-session tracker/counts/settings isolation
- Server-confirmed settings (conf/IoU/mode/line/zone/pause)
- Line and zone counting with normalized geometry
- Pause/resume with safe track handling
- Camera flip (front/back), digital zoom (1x-4x), drag/pan, pinch zoom
- Tap-to-lock target with auto-follow (when zoomed)
- Screenshot (PNG with overlays), fullscreen, quality HUD
- Reconnect with backoff and settings restore

### Desktop
- YOLO11 + ByteTrack counting
- 11 hand-gesture portal filters (portal/both modes)
- Native OpenCV UI, menu, keyboard controls, screenshots
- Camera probing/profile cache and performance governor

## Architecture

```text
Desktop:
  camera thread -> inference -> render -> imshow (main thread)

Web:
  browser getUserMedia -> JPEG frames (WS /ws)
    -> per-session inbox (maxsize=1) -> shared fair YOLO worker
    -> JSON {boxes, counts, settings, quality} -> browser overlay
```

Key design points:
- Per-session `ByteTracker`/counter on server; upstream tracker IDs are not trusted across sessions.
- Control messages are validated, rate-limited, and require auth.
- JPEG decode/inference run in thread pools; asyncio loop stays responsive.

## Quick Start

### Prerequisites
- Python 3.11 or 3.12 recommended (pinned torch wheels may not support newer versions)
- Windows venv example below; Linux/macOS commands are similar

### Desktop (local)

```bat
cd /d "D:\Project\from Github\Hand-Trace\python-handtrack"
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python main.py --camera 0 --mode counting
python main.py --camera 0 --mode both
python main.py --source video.mp4 --no-display
python main.py --list-cameras
```

### Web (local)

```bat
pip install -r requirements-server.txt

REM Generate strong secrets (required: >=16 chars)
python -c "import secrets; print(secrets.token_hex(24))"  REM AUTH_PASSWORD
python -c "import secrets; print(secrets.token_hex(32))"  REM TOKEN_SECRET

set AUTH_PASSWORD=<paste-generated-password>
set TOKEN_SECRET=<paste-generated-token-secret>
set API_KEY=<paste-script-key>

python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --ws-max-size 4194304
REM Open http://127.0.0.1:8000 and log in
```

### Web (ngrok)

```bat
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --ws-max-size 4194304
ngrok http 8000
REM Open the ngrok HTTPS URL and log in
```

If behind a trusted proxy chain, set `TRUSTED_PROXY_IPS` (comma-separated). Default trusts loopback only.

## Environment Variables

| Variable | Required | Purpose |
|---|---|---|
| `AUTH_PASSWORD` | Yes (web) | Browser login password (>=16 chars, not default) |
| `TOKEN_SECRET` | Yes (web) | Signed token secret (>=16 chars, not default) |
| `API_KEY` | For scripts | Script auth via `X-API-Key` header (never in URL) |
| `TRUSTED_PROXY_IPS` | When proxied | Trusted proxy IPs for client IP/rate limiting |
| `TOKEN_TTL` | No | Token lifetime |
| `CORS_ORIGINS` | No | Allowed CORS origins |
| `MAX_SESSIONS` | No | Max concurrent sessions |
| `RATE_LIMIT_PER_MIN` | No | Login/control rate limits |
| `MAX_FRAME_BYTES` | No | Max incoming frame size |
| `MODEL_WEIGHTS` | No | YOLO weights path |
| `DEVICE` | No | `cpu` / CUDA device |
| `IMGSZ` | No | Inference image size |
| `CONF` / `IOU` | No | Detection thresholds |
| `MIN_HITS` | No | Track confirmation hits |
| `CLASSES` | No | Class filter list |

## Web Controls

| Control | Action | Notes |
|---|---|---|
| `Tab` | Menu open/close | |
| `H` | Hints on/off | |
| `Q` | Disconnect | Confirmation dialog |
| `M` | Mode | Web currently supports `COUNTING`; Portal/Both unavailable |
| `R` | Reset counts | |
| `+ / -` | Confidence | Server-confirmed, debounced |
| `[ / ]` | IoU | Server-confirmed, debounced |
| `L` | Draw line | Drag; throttled updates + final send |
| `Z` | Draw zone | Click points; close near first point |
| `S` | Screenshot | Browser-side PNG with overlays |
| `W` | Fullscreen | Fullscreen API or pseudo-fullscreen fallback |
| `P` | Pause/Resume | P only (Space not used) |
| `Esc` | Close menu/cancel draw/unlock target | |
| Menu: Camera | Front/Back flip | Default back camera (`facingMode: environment`) |
| Menu/Wheel/Pinch: Zoom + Pan | 1x-4x digital crop | Capture + overlay aligned; better small/off-center targets |
| Tap target | Lock/follow | Tap box to lock; auto-pan when zoomed; Esc/tap empty unlock |

Hotkeys are ignored while typing in inputs.

## Web API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web UI |
| `/auth/token` | POST | Password -> signed token |
| `/health` | GET | Health/status |
| `/metrics` | GET | Runtime metrics |
| `/ws` | WS | Binary JPEG in / JSON results out |

## Deployment

### Docker / AWS
- `Dockerfile` (CUDA), `Dockerfile.cpu`, `docker-compose.yml`
- Full AWS guide: `deploy/aws/README.md`
- Verified CPU + ngrok redeploy flow and checklist:
  - `deploy/aws/README.md` (section 3b)
  - `deploy/aws/checklist.md`
  - `deploy/aws/redeploy-cpu-ngrok.sh`

### Current CPU/ngrok invariants (verified flow)
- CPU compose maps host `8001 -> container 8000`
- ngrok must forward to host `8001`
- Preserve `/opt/retrolens/.env` during redeploy
- Use `DOCKER_BUILDKIT=0` if compose buildx is too old on host

## Testing

```bat
REM All tests (desktop + server, excluding browser tests by default config)
python -m pytest tests -q

REM Browser tests (Playwright + Chromium required)
python -m pytest tests/test_browser.py -v
```

Notes:
- Browser tests cover login, reconnect, settings, line/zone/pause, screenshot/fullscreen/hotkeys, zoom/pan.
- One known flaky timing test may appear intermittently: `test_browser_phase3_pause_line_zone` (passes in isolation).

## Performance & Tuning

- CPU baseline: `yolo11n`, `IMGSZ=480`, frame skip / adaptive stride
- GPU: FP16/CUDA when available (desktop or CUDA Docker deployment)
- For web, tune `IMGSZ`, `CONF`, `IOU`, and network quality (JPEG size/latency)
- Use zoom/pan to improve small/distant target detection

## Known Limitations

- **Web tracking parity:** web uses session-isolated centroid ByteTracker; local desktop uses Ultralytics tracker (`persist=True`). IDs/counts can differ in occlusion/crowd scenarios.
- **Portal on web:** Portal/Both modes are unavailable on web (counting only).
- **Long pause behavior:** long pause (>=3s) clears tracks but keeps totals; same person may get a new ID and Total unique may increase by 1 after `min_hits`. IDs are monotonic per session.
- **Camera quality:** low light / low FPS cameras reduce detection stability.
- **Flaky browser test:** `test_browser_phase3_pause_line_zone` can fail on timing; passes in isolation.

## Project Structure (high level)

```text
server/          FastAPI + WS server, auth, validation, per-session state
web/             Browser UI (HTML/CSS/JS)
counting/        Tracker/counter logic
detector.py      YOLO detection/tracking wrapper
pipeline.py      Desktop pipeline
tests/           Unit, protocol, browser tests
deploy/aws/      AWS deployment docs/scripts
```

## License / Notes

- Keep `.env` and secrets out of git.
- Model weights and runtime artifacts may be large; avoid committing generated tarballs/blobs.
