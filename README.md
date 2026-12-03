# Retrolens

> Real-time people/object counting and hand-gesture portal platform for **desktop** and **web**.

Retrolens combines YOLO11 detection, tracking/counting, and a browser-based live workflow so teams can run counting sessions from a local camera or a phone/browser connected to a server.

---

## Table of Contents

- [Overview](#overview)
- [Core Capabilities](#core-capabilities)
- [System Workflow](#system-workflow)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Web Controls](#web-controls)
- [API Reference](#api-reference)
- [Deployment Workflow](#deployment-workflow)
- [Testing](#testing)
- [Performance Tuning](#performance-tuning)
- [Known Limitations](#known-limitations)
- [Project Structure](#project-structure)

---

## Overview

| Mode | Best for | Runtime | Notes |
|---|---|---|---|
| **Desktop** | Local camera/video analysis, portal effects | `python main.py` | OpenCV UI, counting + portal/both |
| **Web** | Phone/browser camera with remote server inference | `uvicorn server.app:app` | Browser streams JPEG frames over WebSocket; server returns boxes/counts/settings |

**Current web focus:** reliable counting workflow, per-session isolation, server-confirmed controls, and mobile-friendly camera tools (flip/zoom/pan/target lock).

---

## Core Capabilities

### Web Experience
- **Live camera streaming:** browser `getUserMedia` -> WebSocket JPEG frames -> live overlay.
- **Per-session isolation:** tracker, counts, and settings are scoped to each session.
- **Server-confirmed controls:** confidence, IoU, mode, line, zone, pause are validated and confirmed by server.
- **Counting tools:** draggable line, polygon zone, reset, pause/resume.
- **Mobile targeting tools:** front/back camera flip, 1x-4x digital zoom, drag pan, pinch zoom, tap-to-lock target with auto-follow.
- **Operator utilities:** screenshot (PNG with overlays), fullscreen, quality HUD, reconnect with backoff/settings restore.

### Desktop Experience
- **Detection + tracking:** YOLO11 + ByteTrack counting.
- **Portal mode:** 11 hand-gesture portal filters (portal/both).
- **Local UI controls:** menu, hotkeys, screenshot/fullscreen, camera probing/profile cache.
- **Performance management:** adaptive stride/governor and hardware-aware defaults.

---

## System Workflow

### Web Counting Workflow

```mermaid
flowchart LR
    A[User opens web app] --> B[Login / token auth]
    B --> C[Start camera stream]
    C --> D[Browser sends JPEG frames over WS]
    D --> E[Server validates + queues per session]
    E --> F[YOLO inference + per-session tracker/counter]
    F --> G[JSON result: boxes/counts/settings/quality]
    G --> H[Browser overlay + HUD update]
    H --> I{Operator action}
    I -->|Draw line/zone| J[Server validates geometry]
    I -->|Adjust conf/IoU/pause| K[Server confirms settings]
    I -->|Zoom/pan/lock target| L[Client crop/view update]
    J --> D
    K --> D
    L --> D
```

### Operator Workflow (Recommended)

1. **Login** and start camera (back camera default on mobile).
2. **Frame the target** using zoom/pan; flip camera if needed.
3. **Draw line or zone** where action occurs.
4. **Tune thresholds** (`Conf`, `IoU`) based on scene quality.
5. **Lock target** when following a specific object/person.
6. **Use pause/screenshot** for review, evidence, or adjustments.
7. **Monitor HUD** (infer ms, RTT, JPEG size, recv FPS) for quality/performance.

---

## Architecture

```mermaid
flowchart TB
    subgraph Browser
        U[Camera / UI Controls]
        O[Overlay + HUD]
    end
    subgraph Server
        WS[FastAPI WS /ws]
        Q[Per-session inbox maxsize=1]
        W[Shared inference worker]
        T[Per-session ByteTracker + Counter]
    end
    U -->|JPEG frames + control messages| WS
    WS --> Q --> W --> T --> WS
    WS -->|boxes/counts/settings/quality| O
```

**Design principles**
- **Isolation first:** no shared tracker state across sessions.
- **Server authority:** settings/geometry validated and confirmed server-side.
- **Responsive loop:** decode/inference off asyncio loop; bounded queues.
- **Safe controls:** auth required, message validation, rate limiting.

---

## Quick Start

### 1) Desktop (Local)

```bat
cd /d "D:\Project\from Github\Hand-Trace\python-handtrack"
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python main.py --camera 0 --mode counting
python main.py --camera 0 --mode both
python main.py --source video.mp4 --no-display
```

### 2) Web (Local)

```bat
pip install -r requirements-server.txt

REM Generate strong secrets (>=16 chars)
python -c "import secrets; print(secrets.token_hex(24))"  REM AUTH_PASSWORD
python -c "import secrets; print(secrets.token_hex(32))"  REM TOKEN_SECRET

set AUTH_PASSWORD=<paste-generated-password>
set TOKEN_SECRET=<paste-generated-token-secret>
set API_KEY=<paste-script-key>

python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --ws-max-size 4194304
```

Open `http://127.0.0.1:8000`, log in, and start the camera.

### 3) Web (ngrok)

```bat
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --ws-max-size 4194304
ngrok http 8000
```

Open the ngrok HTTPS URL and log in.

---

## Configuration

### Required Web Environment Variables

| Variable | Required | Description |
|---|---|---|
| `AUTH_PASSWORD` | Yes | Browser login password (>=16 chars) |
| `TOKEN_SECRET` | Yes | Token signing secret (>=16 chars) |
| `API_KEY` | For scripts | Script auth via `X-API-Key` header (never URL) |
| `TRUSTED_PROXY_IPS` | When proxied | Trusted proxy IPs for client IP/rate limiting |

### Optional Runtime Variables

`TOKEN_TTL`, `CORS_ORIGINS`, `MAX_SESSIONS`, `RATE_LIMIT_PER_MIN`, `MAX_FRAME_BYTES`, `MODEL_WEIGHTS`, `DEVICE`, `IMGSZ`, `CONF`, `IOU`, `MIN_HITS`, `CLASSES`

---

## Web Controls

| Control | Action | Notes |
|---|---|---|
| `Tab` | Open/close menu | |
| `H` | Toggle hints | |
| `Q` | Disconnect | Confirmation dialog |
| `M` | Mode | Web: `COUNTING` only (Portal/Both unavailable) |
| `R` | Reset counts | |
| `+ / -` | Confidence | Server-confirmed, debounced |
| `[ / ]` | IoU | Server-confirmed, debounced |
| `L` | Draw line | Drag; throttled + final send |
| `Z` | Draw zone | Click points; close near first point |
| `S` | Screenshot | PNG with overlays |
| `W` | Fullscreen | Fullscreen API or pseudo-fullscreen fallback |
| `P` | Pause/Resume | P only |
| `Esc` | Close/cancel/unlock | Menu, draw, or locked target |
| Menu: Camera | Front/Back | Default back camera on mobile |
| Menu/Wheel/Pinch | Zoom + Pan | 1x-4x digital crop, aligned capture/overlay |
| Tap box | Lock/follow target | Auto-pan follows when zoomed |

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web UI |
| `/auth/token` | POST | Exchange password for signed token |
| `/health` | GET | Health/status |
| `/metrics` | GET | Runtime metrics |
| `/ws` | WS | Binary JPEG in, JSON results out |

---

## Deployment Workflow

### Docker / AWS

- `Dockerfile` (CUDA), `Dockerfile.cpu`, `docker-compose.yml`
- AWS guide: `deploy/aws/README.md`
- CPU + ngrok verified flow: `deploy/aws/README.md` (3b), `deploy/aws/checklist.md`, `deploy/aws/redeploy-cpu-ngrok.sh`

### Verified CPU + ngrok Flow

```mermaid
flowchart LR
    A[Local: git pull main] --> B[Package tar.gz with excludes]
    B --> C[SCP to EC2 /tmp/retrolens.tar.gz]
    C --> D[Verify /opt/retrolens/.env exists]
    D --> E[Extract with --exclude=.env]
    E --> F[Docker compose build/up cpu profile]
    F --> G[Health check :8001/health]
    G --> H[Verify ngrok forwards to 8001]
    H --> I[External /health OK]
```

**Invariants**
- CPU compose: host `8001 -> container 8000`
- ngrok must forward to `8001`
- Preserve `.env` on deploy
- If buildx too old: `DOCKER_BUILDKIT=0`

---

## Testing

```bat
REM Unit/server/protocol tests
python -m pytest tests -q

REM Browser E2E tests (Playwright + Chromium)
python -m pytest tests/test_browser.py -v
```

**Coverage includes:** auth/token flow, settings validation, per-session isolation, line/zone/pause, reconnect, screenshot/fullscreen/hotkeys, zoom/pan, target lock behaviors.

---

## Performance Tuning

| Area | Recommendation |
|---|---|
| CPU inference | Start with `yolo11n`, `IMGSZ=480`, tune conf/IoU |
| GPU inference | Use CUDA build/FP16 where available |
| Web latency | Reduce JPEG size / imgsz, improve network, monitor HUD |
| Counting quality | Use zoom/pan, place line/zone carefully, improve lighting |
| Stability | Keep one pending frame per session; avoid control spam |

---

## Known Limitations

- **Web vs desktop tracking parity:** web uses session-isolated centroid ByteTracker; desktop uses Ultralytics tracker (`persist=True`). IDs/counts can differ in occlusion/crowds.
- **Web mode scope:** Portal/Both unavailable on web (counting only).
- **Long pause behavior:** pause >=3s clears tracks but keeps totals; same person may get a new ID and Total unique may increase by 1 after `min_hits`. IDs are monotonic per session.
- **Camera/environment:** low light / low FPS reduces detection stability.
- **Flaky test:** `test_browser_phase3_pause_line_zone` may fail on timing; passes in isolation.

---

## Project Structure

```text
server/          FastAPI server, WS, auth, validation, session state
web/             Browser UI (HTML/CSS/JS)
counting/        Tracker/counter logic
detector.py      YOLO detection/tracking wrapper
pipeline.py      Desktop pipeline
tests/           Unit, protocol, browser tests
deploy/aws/      AWS deployment docs/scripts
```

---

## Operational Notes

- Never commit `.env`, secrets, or generated tarballs/artifacts.
- For public exposure, prefer managed ingress (ALB/CloudFront + TLS + WAF) over ad-hoc tunnels.
- Monitor `/health` and `/metrics`; add alerts for availability and error spikes.
