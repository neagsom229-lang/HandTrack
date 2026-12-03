"""Web-hostable Retrolens counting service.

Browser frames are decoded and inferred in dedicated thread pools; the asyncio
loop only moves JSON around. A single FIFO "ready" queue gives strict
oldest-waiting-first service across sessions (each session has at most one
pending frame), so no client can starve another.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import secrets
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import CountingConfig, DetectorConfig, parse_classes
from counting import ByteTracker, CountingEngine
from detector import Detection, Detector
from server.auth import LoginLimiter, TokenManager

LOGGER = logging.getLogger("retrolens.server")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@dataclass
class Settings:
    """Server configuration from environment variables."""

    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", "retrolens"))
    cors_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()
    ))
    max_sessions: int = field(default_factory=lambda: int(os.getenv("MAX_SESSIONS", "8")))
    rate_limit: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MIN", "600")))
    max_frame_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_FRAME_BYTES", "2_000_000")))
    weights: str = field(default_factory=lambda: os.getenv("MODEL_WEIGHTS", "yolo11n.pt"))
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))
    imgsz: int = field(default_factory=lambda: int(os.getenv("IMGSZ", "480")))
    conf: float = field(default_factory=lambda: float(os.getenv("CONF", "0.5")))
    iou: float = field(default_factory=lambda: float(os.getenv("IOU", "0.5")))
    min_hits: int = field(default_factory=lambda: int(os.getenv("MIN_HITS", "3")))
    classes: tuple[str, ...] | None = field(default_factory=lambda: parse_classes(
        os.getenv("CLASSES", "person,car,bottle,cup,chair")
    ))

    def detector_config(self) -> DetectorConfig:
        """Shared detector config."""
        return DetectorConfig(
            weights=self.weights, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            classes=self.classes, device=self.device,
        )

    def counting_config(self) -> CountingConfig:
        """Per-session counter config."""
        return CountingConfig(min_hits=self.min_hits)


def default_session_settings() -> dict[str, Any]:
    return {
        "mode": "counting",
        "conf": float(getattr(settings, "conf", 0.5)),
        "iou": float(getattr(settings, "iou", 0.5)),
        "paused": False,
        "filter": "MONO",
        "quality": f"1/1 @ {int(getattr(settings, 'imgsz', 480))}",
        "imgsz": int(getattr(settings, "imgsz", 480)),
        "settings_version": 0,
        "portal_available": False,
        "line_norm": None,
        "zone_norm": None,
    }


PAUSE_TRACK_TTL_S = 3.0


@dataclass
class Session:
    """One browser connection: inbox, tracker, counters and auth state."""

    sid: str
    ip: str
    websocket: WebSocket
    inbox: asyncio.Queue[tuple[int, bytes, float]] = field(default_factory=lambda: asyncio.Queue(maxsize=1))
    tracker: ByteTracker = field(default_factory=ByteTracker)
    counter: CountingEngine = field(default_factory=CountingEngine)
    lock: threading.Lock = field(default_factory=threading.Lock)
    notified: bool = False
    authenticated: bool = False
    created: float = field(default_factory=time.monotonic)
    last_frame_id: int = 0
    frame_size: tuple[int, int] = (0, 0)
    closed: bool = False
    control_times: deque[float] = field(default_factory=deque)
    settings: dict[str, Any] = field(default_factory=default_session_settings)
    last_boxes: list[dict[str, Any]] = field(default_factory=list)
    last_counts: dict[str, Any] = field(default_factory=dict)
    paused_at: float | None = None


class Metrics:
    """Process counters for /metrics."""

    def __init__(self) -> None:
        self.processed = 0
        self.dropped = 0
        self.infer_ms = 0.0
        self.wait_ms = 0.0
        self.max_wait_ms = 0.0
        self.timestamps: deque[float] = deque(maxlen=300)
        self._cpu = 0.0
        self._resource_cache: tuple[float, float, float | None] = (0.0, 0.0, None)

    def record(self, latency_ms: float, queue_wait_ms: float) -> None:
        """Record one completed job."""
        self.processed += 1
        self.timestamps.append(time.monotonic())
        self.infer_ms = latency_ms if self.infer_ms == 0 else self.infer_ms * 0.9 + latency_ms * 0.1
        self.wait_ms = queue_wait_ms if self.wait_ms == 0 else self.wait_ms * 0.9 + queue_wait_ms * 0.1
        self.max_wait_ms = max(self.max_wait_ms, queue_wait_ms)

    @property
    def fps(self) -> float:
        """Frames/sec over the recent window."""
        if len(self.timestamps) < 2:
            return 0.0
        newest = self.timestamps[-1]
        recent = [stamp for stamp in self.timestamps if newest - stamp <= 5.0]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0

    def to_dict(self, active: int, detector: Detector | None, queue_depth: int) -> dict[str, Any]:
        """JSON-safe metrics snapshot."""
        now = time.monotonic()
        cached_at, cpu, gpu = self._resource_cache
        if now - cached_at > 2.0:
            try:
                cpu = float(psutil_cpu())
                gpu = gpu_utilization()
            except Exception:
                gpu = None
            self._resource_cache = (now, cpu, gpu)
        self._cpu = cpu
        return {
            "fps": round(self.fps, 2),
            "avg_infer_ms": round(self.infer_ms, 2),
            "avg_queue_wait_ms": round(self.wait_ms, 2),
            "max_queue_wait_ms": round(self.max_wait_ms, 2),
            "queue_depth": queue_depth,
            "frames_processed": self.processed,
            "frames_dropped": self.dropped,
            "active_sessions": active,
            "device": detector.device if detector else "unknown",
            "imgsz": detector.cfg.imgsz if detector else 0,
            "server_cpu_percent": round(self._cpu, 1),
            "gpu_percent": gpu,
        }


def psutil_cpu() -> float:
    """Server process CPU percentage (sampled over 100 ms)."""
    import psutil

    return psutil.cpu_percent(interval=0.1)


def gpu_utilization() -> float | None:
    """GPU utilisation via nvidia-smi, or None on CPU-only hosts."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
        )
        values = [float(line.strip()) for line in result.stdout.splitlines() if line.strip()]
        return max(values) if values else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def decode_frame(data: bytes) -> np.ndarray | None:
    """Decode a JPEG payload (runs in the decode pool, never on the loop)."""
    if len(data) < 4 or data[:3] != b"\xff\xd8\xff":
        return None
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return frame if frame is not None and frame.size else None


def session_settings_snapshot(session: Session) -> dict[str, Any]:
    with session.lock:
        return dict(session.settings)


def build_payload(
    session: Session, frame_id: int, frame: np.ndarray, detections: list[Detection],
    infer_ms: float, queue_wait_ms: float, jpeg_bytes: int = 0,
) -> dict[str, Any]:
    """Build the JSON response with normalised boxes and counts."""
    height, width = frame.shape[:2]
    with session.lock:
        old_size = session.frame_size
        session.frame_size = (width, height)
        if old_size != (width, height):
            line_norm = session.settings.get("line_norm")
            zone_norm = session.settings.get("zone_norm")
            if line_norm and len(line_norm) == 4:
                session.counter.set_line(tuple(
                    int(round(float(v) * (width if i % 2 == 0 else height)))
                    for i, v in enumerate(line_norm)
                ))  # type: ignore[arg-type]
            if zone_norm and isinstance(zone_norm, list):
                px_pts = [(int(round(float(x) * width)), int(round(float(y) * height))) for x, y in zone_norm]
                session.counter.set_zone(px_pts)
        # Ignore upstream tracker IDs on server: persist=False resets them per frame.
        # Session ByteTracker assigns stable per-session IDs via centroid association.
        tracking_detections = [replace(d, track_id=None) for d in detections]
        objects = session.tracker.update(tracking_detections, frame.shape, frame_id)
        snapshot = session.counter.update(
            objects, frame_id,
            datetime.now().astimezone().isoformat(timespec="milliseconds"),
            time.monotonic(),
        )
        settings = dict(session.settings)
    boxes = []
    for detection, obj in zip(detections, objects):
        x1, y1, x2, y2 = detection.xyxy
        boxes.append({
            "id": int(obj.track_id),
            "cls": detection.class_name,
            "conf": round(float(detection.confidence), 4),
            "xyxy_normalized": [
                round(min(1.0, max(0.0, x1 / width)), 5),
                round(min(1.0, max(0.0, y1 / height)), 5),
                round(min(1.0, max(0.0, x2 / width)), 5),
                round(min(1.0, max(0.0, y2 / height)), 5),
            ],
        })
    payload = {
        "frame_id": frame_id,
        "boxes": boxes,
        "counts": {
            "now": dict(snapshot.in_frame),
            "total_unique": dict(snapshot.total_unique),
            "line_in": snapshot.line_in,
            "line_out": snapshot.line_out,
            "zone_in": snapshot.zone_in,
            "zone_out": snapshot.zone_out,
        },
        "infer_ms": round(float(infer_ms), 2),
        "queue_wait_ms": round(float(queue_wait_ms), 2),
        "settings_version": int(settings.get("settings_version", 0)),
        "settings": settings,
        "paused": bool(settings.get("paused", False)),
        "quality": {
            "imgsz": int(settings.get("imgsz", 480)),
            "jpeg_bytes": int(jpeg_bytes),
            "infer_ms": round(float(infer_ms), 2),
            "queue_wait_ms": round(float(queue_wait_ms), 2),
        },
    }
    session.last_boxes = boxes
    session.last_counts = dict(payload["counts"])
    return payload


settings = Settings()
metrics = Metrics()
tokens = TokenManager()  # raises at import if secrets are missing/weak
login_limiter = LoginLimiter()


def reset_auth_state() -> None:
    """Clear login throttling state (test helper)."""
    login_limiter.reset()


SECURITY_HEADERS = {
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data: blob:; media-src 'self' blob:; "
        "connect-src 'self' ws://* wss://*; object-src 'none'; "
        "base-uri 'self'; frame-ancestors 'none'"
    ),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model, warm it up, start pools and the single fair worker."""
    detector: Detector | None = getattr(app.state, "detector", None)
    if detector is None:
        detector = Detector(settings.detector_config())
        detector.load()
        app.state.detector = detector
        app.state.owned_detector = True
    loop = asyncio.get_running_loop()
    decode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="decode")
    infer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
    app.state.decode_pool = decode_pool
    app.state.infer_pool = infer_pool
    app.state.ready = asyncio.Queue()
    dummy = np.zeros((detector.cfg.imgsz, detector.cfg.imgsz, 3), dtype=np.uint8)
    try:
        await loop.run_in_executor(infer_pool, detector.track, dummy)
    except Exception:
        LOGGER.debug("Warm-up inference failed; continuing", exc_info=True)
    LOGGER.info("Detector ready on %s (imgsz=%d)", detector.device, detector.cfg.imgsz)
    worker = asyncio.create_task(inference_worker(app))
    app.state.worker = worker
    try:
        yield
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass
        decode_pool.shutdown(wait=False, cancel_futures=True)
        infer_pool.shutdown(wait=False, cancel_futures=True)
        if getattr(app.state, "owned_detector", False):
            detector.close()


app = FastAPI(title="Retrolens Counting Service", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Add hardening headers to every HTTP response (including errors)."""
    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value
    return response


if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

app.state.detector = None
app.state.sessions = {}
app.state.metrics = metrics
app.state.settings = settings
app.state.owned_detector = False
app.state.ready = asyncio.Queue()
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    """Serve the zero-build web client."""
    return FileResponse(WEB_DIR / "index.html")


@app.head("/")
async def index_head() -> FileResponse:
    """Health-check friendly HEAD for platform probes."""
    return FileResponse(WEB_DIR / "index.html")


@app.post("/auth/token")
async def auth_token(request: Request) -> JSONResponse:
    """Exchange the server password for a short-lived signed token.

    Passwords and tokens are deliberately never logged. Five attempts per IP
    per minute are allowed, then login backs off exponentially.
    """
    ip = client_ip(request)
    allowed, retry_after = login_limiter.check(ip)
    if not allowed:
        return JSONResponse(
            {"error": "too_many_attempts", "retry_after": round(retry_after, 1)},
            status_code=429, headers={"Retry-After": str(int(retry_after) + 1)},
        )
    try:
        body = await request.json()
    except ValueError:
        login_limiter.record(ip, success=False)
        return JSONResponse({"error": "invalid_json"}, status_code=400)
    supplied = str(body.get("password", ""))
    if secrets.compare_digest(supplied, tokens.password):
        login_limiter.record(ip, success=True)
        token, ttl = tokens.issue()
        return JSONResponse({"token": token, "expires_in": ttl})
    login_limiter.record(ip, success=False)
    return JSONResponse({"error": "invalid_password"}, status_code=401)


@app.get("/health")
async def health() -> JSONResponse:
    """Liveness probe."""
    detector: Detector | None = app.state.detector
    return JSONResponse({"status": "ok", "device": detector.device if detector else "loading"})


@app.get("/metrics")
async def http_metrics() -> JSONResponse:
    """Live FPS, latency, wait time and resource usage."""
    data = await asyncio.to_thread(
        metrics.to_dict, len(app.state.sessions), app.state.detector, app.state.ready.qsize()
    )
    return JSONResponse(data)


TRUSTED_PROXY_IPS = {
    ip.strip() for ip in os.getenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1,localhost").split(",") if ip.strip()
}


def _is_trusted_proxy(peer: str) -> bool:
    # Trust only explicitly configured proxies (default: loopback/ngrok local agent).
    return peer in TRUSTED_PROXY_IPS


def client_ip(scope) -> str:
    """Client IP, trusting XFF only from trusted proxies (local ngrok/loopback)."""
    client = getattr(scope, "client", None)
    peer = client.host if client else ""
    headers = getattr(scope, "headers", None)
    forwarded = headers.get("x-forwarded-for") if headers else None
    if forwarded and _is_trusted_proxy(peer):
        # Walk right-to-left; ignore entries that are trusted proxies (proxy-added chain).
        ips = [ip.strip() for ip in forwarded.split(",") if ip.strip()]
        for ip in reversed(ips):
            if not _is_trusted_proxy(ip):
                return ip
        # All entries trusted: don't trust client-written leftmost; use direct peer.
        return peer or "unknown"
    return peer or "unknown"


def rate_limited(ip: str, hits: dict[str, deque[float]]) -> bool:
    """Per-IP sliding-window rate limit."""
    now = time.monotonic()
    window = hits.setdefault(ip, deque())
    while window and now - window[0] > 60.0:
        window.popleft()
    if len(window) >= settings.rate_limit:
        return True
    window.append(now)
    return False


async def inference_worker(application: FastAPI) -> None:
    """Serve ready sessions strictly FIFO: oldest waiting frame first."""
    loop = asyncio.get_running_loop()
    ready: asyncio.Queue[str] = application.state.ready
    detector: Detector = application.state.detector
    decode_pool: ThreadPoolExecutor = application.state.decode_pool
    infer_pool: ThreadPoolExecutor = application.state.infer_pool
    while True:
        sid = await ready.get()
        session: Session | None = application.state.sessions.get(sid)
        if session is None or session.closed:
            continue
        session.notified = False  # allow the next frame to enqueue immediately
        try:
            frame_id, data, enqueued = session.inbox.get_nowait()
        except asyncio.QueueEmpty:
            continue
        wait_ms = (time.monotonic() - enqueued) * 1000.0
        frame = await loop.run_in_executor(decode_pool, decode_frame, data)
        if frame is None:
            await send_error(session, frame_id, "invalid_frame")
            continue
        try:
            settings_snap = session_settings_snapshot(session)
            if settings_snap.get("paused"):
                # Paused: drop without inference/count update.
                snap = settings_snap
                payload = {
                    "frame_id": frame_id,
                    "boxes": list(session.last_boxes),
                    "counts": dict(session.last_counts) or {"now": {}, "total_unique": {}, "line_in": 0, "line_out": 0, "zone_in": 0, "zone_out": 0},
                    "infer_ms": 0.0,
                    "queue_wait_ms": round(float(wait_ms), 2),
                    "settings_version": int(snap.get("settings_version", 0)),
                    "settings": snap,
                    "paused": True,
                    "quality": {"imgsz": int(snap.get("imgsz", 480)), "jpeg_bytes": len(data), "infer_ms": 0.0, "queue_wait_ms": round(float(wait_ms), 2)},
                }
                await session.websocket.send_json(payload)
                session.last_frame_id = frame_id
                continue
            detections, latency = await loop.run_in_executor(
                infer_pool,
                lambda f=frame, c=settings_snap["conf"], i=settings_snap["iou"], s=settings_snap["imgsz"]: detector.track(
                    f, conf=c, iou=i, imgsz=s, persist=False
                ),
            )
            payload = await loop.run_in_executor(
                decode_pool, build_payload, session, frame_id, frame, detections, latency, wait_ms, len(data)
            )
            metrics.record(latency, wait_ms)
            await session.websocket.send_json(payload)
            session.last_frame_id = frame_id
        except (WebSocketDisconnect, RuntimeError, OSError) as exc:
            LOGGER.debug("Session %s send failed: %s", session.sid, exc)
            session.closed = True
        except Exception:
            LOGGER.exception("Inference failed for session %s", session.sid)


async def send_error(session: Session, frame_id: int, code: str) -> None:
    """Report a rejected frame without killing the session."""
    metrics.dropped += 1
    try:
        await session.websocket.send_json({"frame_id": frame_id, "error": code})
    except Exception:  # pragma: no cover
        session.closed = True


MAX_CONTROL_BYTES = 4096


def _reject_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return any(_reject_nonfinite(v) for v in value)
    if isinstance(value, dict):
        return any(_reject_nonfinite(k) or _reject_nonfinite(v) for k, v in value.items())
    return False


def _valid_normalized_line(coords: Any) -> bool:
    if not (
        isinstance(coords, list)
        and len(coords) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in coords)
        and all(0.0 <= float(v) <= 1.0 for v in coords)
    ):
        return False
    x1, y1, x2, y2 = [float(v) for v in coords]
    # Endpoints distinct with a minimum length.
    return math.hypot(x2 - x1, y2 - y1) >= 0.01


def _valid_normalized_zone(points: Any) -> bool:
    if not isinstance(points, list) or not (3 <= len(points) <= 8):
        return False
    pts = []
    for p in points:
        if not (isinstance(p, list) and len(p) == 2):
            return False
        x, y = p
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool)):
            return False
        xf, yf = float(x), float(y)
        if not (math.isfinite(xf) and math.isfinite(yf) and 0.0 <= xf <= 1.0 and 0.0 <= yf <= 1.0):
            return False
        pts.append((xf, yf))
    # No duplicate points
    if len(set((round(x, 6), round(y, 6)) for x, y in pts)) != len(pts):
        return False
    # Min area (shoelace)
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    if abs(area) * 0.5 < 1e-4:
        return False
    # Non-self-intersecting
    def _ccw(a, b, c):
        return (c[1]-a[1])*(b[0]-a[0]) > (b[1]-a[1])*(c[0]-a[0])
    def _seg_inter(a,b,c,d):
        return _ccw(a,c,d) != _ccw(b,c,d) and _ccw(a,b,c) != _ccw(a,b,d)
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i+1) % n]
        for j in range(i+1, n):
            c, d = pts[j], pts[(j+1) % n]
            # skip adjacent edges and shared endpoints
            if i == j or (i+1) % n == j or (j+1) % n == i:
                continue
            if _seg_inter(a,b,c,d):
                return False
    return True


def _control_rate_limited(session: Session, limit: int = 60, window_s: float = 10.0) -> bool:
    now = time.monotonic()
    q = session.control_times
    while q and now - q[0] > window_s:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


def _bump_settings_version(session: Session) -> None:
    session.settings["settings_version"] = int(session.settings.get("settings_version", 0)) + 1


def _apply_settings_patch(session: Session, patch: Any) -> tuple[bool, str | None]:
    if not isinstance(patch, dict):
        return False, "invalid_setting"
    with session.lock:
        for key, value in patch.items():
            if key == "conf":
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                    return False, "invalid_setting"
                session.settings["conf"] = float(np.clip(float(value), 0.01, 0.99))
            elif key == "iou":
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                    return False, "invalid_setting"
                session.settings["iou"] = float(np.clip(float(value), 0.01, 0.99))
            elif key == "mode":
                if value not in {"counting", "portal", "both"}:
                    return False, "invalid_setting"
                if value != "counting" and not session.settings.get("portal_available"):
                    return False, "portal_unavailable"
                session.settings["mode"] = value
            elif key == "paused":
                if not isinstance(value, bool):
                    return False, "invalid_setting"
                was_paused = bool(session.settings.get("paused", False))
                session.settings["paused"] = value
                if value and not was_paused:
                    session.paused_at = time.monotonic()
                elif (not value) and was_paused:
                    paused_for = time.monotonic() - (session.paused_at or time.monotonic())
                    session.paused_at = None
                    if paused_for >= PAUSE_TRACK_TTL_S:
                        # Long pause: clear tracks but keep totals.
                        session.tracker.reset()
                        session.counter._hits.clear()
                        session.counter._prev_side.clear()
                        session.counter._prev_inside.clear()
                        session.counter._last_point.clear()
                    else:
                        # Short pause: keep IDs/counts, clear velocities and crossing state.
                        for obj in session.tracker._objects.values():
                            obj.velocity = (0.0, 0.0)
                        session.counter._prev_side.clear()
                        session.counter._prev_inside.clear()
                        session.counter._last_point.clear()
            elif key == "imgsz":
                if not isinstance(value, int) or isinstance(value, bool) or value not in {360, 480, 640}:
                    return False, "invalid_setting"
                session.settings["imgsz"] = value
                session.settings["quality"] = f"1/1 @ {value}"
            else:
                return False, "unknown_setting"
        _bump_settings_version(session)
    return True, None


async def handle_control(session: Session, text: str) -> bool:
    """Apply a JSON control message. Returns True when authenticated."""
    if len(text.encode("utf-8", errors="ignore")) > MAX_CONTROL_BYTES:
        await send_error(session, -1, "message_too_large")
        return session.authenticated
    if _control_rate_limited(session):
        await send_error(session, -1, "control_rate_limited")
        return session.authenticated
    try:
        command = json.loads(text)
    except ValueError:
        await send_error(session, -1, "invalid_command")
        return session.authenticated
    if not isinstance(command, dict) or _reject_nonfinite(command):
        await send_error(session, -1, "invalid_command")
        return session.authenticated

    if command.get("cmd") == "auth":
        if tokens.validate(command.get("token")):
            session.authenticated = True
            await session.websocket.send_json({"ack": "auth", "settings": session_settings_snapshot(session)})
        else:
            await session.websocket.close(code=4401, reason="invalid token")
        return session.authenticated
    if not session.authenticated:
        await session.websocket.close(code=4401, reason="unauthenticated")
        return False

    action = command.get("cmd")
    if not isinstance(action, str) or not action:
        await send_error(session, -1, "invalid_command")
        return True

    if action == "set_line":
        coords = command.get("line")
        if not _valid_normalized_line(coords):
            await send_error(session, -1, "invalid_command")
            return True
        norm = [round(float(v), 6) for v in coords]
        width, height = session.frame_size
        with session.lock:
            session.settings["line_norm"] = norm
            _bump_settings_version(session)
            if width > 0 and height > 0:
                session.counter.set_line(tuple(
                    int(round(float(value) * (width if index % 2 == 0 else height)))
                    for index, value in enumerate(norm)
                ))  # type: ignore[arg-type]
            else:
                session.counter.set_line(None)
                session.counter._prev_side.clear()
    elif action == "clear_line":
        with session.lock:
            session.settings["line_norm"] = None
            _bump_settings_version(session)
            session.counter.set_line(None)
    elif action == "set_zone":
        points = command.get("zone")
        if not _valid_normalized_zone(points):
            await send_error(session, -1, "invalid_command")
            return True
        norm = [[round(float(p[0]), 6), round(float(p[1]), 6)] for p in points]
        width, height = session.frame_size
        with session.lock:
            session.settings["zone_norm"] = norm
            _bump_settings_version(session)
            if width > 0 and height > 0:
                px_pts = [(int(round(float(x) * width)), int(round(float(y) * height))) for x, y in norm]
                session.counter.set_zone(px_pts)
            else:
                session.counter.set_zone(None)
                session.counter._prev_inside.clear()
    elif action == "clear_zone":
        with session.lock:
            session.settings["zone_norm"] = None
            _bump_settings_version(session)
            session.counter.set_zone(None)
    elif action == "reset":
        with session.lock:
            session.counter.reset()
            session.tracker.reset()
    elif action in {"conf_down", "conf_up", "iou_down", "iou_up"}:
        key = "conf" if action.startswith("conf") else "iou"
        delta = -0.05 if action.endswith("down") else 0.05
        ok, err = _apply_settings_patch(session, {key: float(session.settings.get(key, 0.5)) + delta})
        if not ok:
            await send_error(session, -1, err or "invalid_setting")
            return True
    elif action in {"set", "set_settings"}:
        ok, err = _apply_settings_patch(session, command.get("settings"))
        if not ok:
            await send_error(session, -1, err or "invalid_setting")
            return True
    elif action in {"ping", "get_state"}:
        pass
    else:
        await send_error(session, -1, "unknown_command")
        return True
    try:
        await session.websocket.send_json({"ack": action, "settings": session_settings_snapshot(session)})
    except Exception:  # pragma: no cover
        session.closed = True
    return True


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Binary JPEG in, JSON detections/counts out."""
    offered = list(websocket.scope.get("subprotocols", []))
    token_protocol = next((value for value in offered if tokens.validate(value)), None)
    header_key = websocket.headers.get("x-api-key") or ""
    authenticated = token_protocol is not None or secrets.compare_digest(header_key, settings.api_key)
    if not authenticated and not offered:
        await websocket.close(code=4401, reason="authentication required")
        return

    ip = client_ip(websocket)
    hits: dict[str, deque[float]] = getattr(app.state, "rate_hits", None)
    if hits is None:
        hits = {}
        app.state.rate_hits = hits
    if rate_limited(ip, hits):
        await websocket.close(code=4429, reason="rate limit")
        return
    if len(app.state.sessions) >= settings.max_sessions:
        raise HTTPException(
            status_code=503,
            detail=f"maximum active sessions ({settings.max_sessions}) reached; try again later",
        )

    await websocket.accept(
        subprotocol=token_protocol,
        headers=[(name.lower().encode("ascii"), value.encode("ascii"))
                 for name, value in SECURITY_HEADERS.items()],
    )
    sid = secrets.token_hex(6)
    session = Session(
        sid=sid, ip=ip, websocket=websocket,
        tracker=ByteTracker(), counter=CountingEngine(settings.counting_config()),
        authenticated=authenticated,
    )
    app.state.sessions[sid] = session
    LOGGER.info("Session %s connected from %s", sid, ip)
    try:
        while not session.closed:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            text = message.get("text")
            if text is not None:
                await handle_control(session, text)
                continue
            if not session.authenticated:
                await websocket.close(code=4401, reason="unauthenticated")
                break
            data = message.get("bytes")
            if data is None:
                continue
            if rate_limited(ip, hits):
                await send_error(session, -1, "rate_limited")
                continue
            if len(data) > settings.max_frame_bytes:
                await send_error(session, -1, "frame_too_large")
                continue
            if data[:3] != b"\xff\xd8\xff":
                await send_error(session, -1, "invalid_frame")
                continue
            session.last_frame_id += 1
            if session.settings.get("paused"):
                # Dropped on arrival: no queue, no inference worker time.
                snap = session_settings_snapshot(session)
                try:
                    await session.websocket.send_json({
                        "frame_id": session.last_frame_id,
                        "boxes": list(session.last_boxes),
                        "counts": dict(session.last_counts) or {"now": {}, "total_unique": {}, "line_in": 0, "line_out": 0, "zone_in": 0, "zone_out": 0},
                        "infer_ms": 0.0,
                        "queue_wait_ms": 0.0,
                        "settings_version": int(snap.get("settings_version", 0)),
                        "settings": snap,
                        "paused": True,
                        "quality": {"imgsz": int(snap.get("imgsz", 480)), "jpeg_bytes": len(data), "infer_ms": 0.0, "queue_wait_ms": 0.0},
                    })
                except Exception:
                    session.closed = True
                continue
            if session.inbox.full():
                try:
                    session.inbox.get_nowait()
                    metrics.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            await session.inbox.put((session.last_frame_id, data, time.monotonic()))
            if not session.notified:
                session.notified = True
                await app.state.ready.put(sid)
    except WebSocketDisconnect:
        LOGGER.info("Session %s disconnected", sid)
    finally:
        session.closed = True
        app.state.sessions.pop(sid, None)
