"""OpenCV camera capture with a probed, cached best-mode profile.

The first start probes DSHOW/MSMF x MJPG/YUY2 x 1080p/720p/480p, warms up the
stream and measures real FPS. The winning mode is cached in
``camera_profile.json`` so later starts open instantly. Video files bypass the
probe entirely.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import CameraConfig

LOGGER = logging.getLogger(__name__)
_LOW_FPS_SESSION_CACHE: dict[str, dict] = {}
PROFILE_PATH = Path(__file__).resolve().parent / "camera_profile.json"


class CameraError(RuntimeError):
    """Raised when no camera backend/mode can be opened."""


def fourcc_int(code: str) -> int:
    """Convert a fourcc string to the integer OpenCV expects."""
    return int(cv2.VideoWriter.fourcc(*code[:4]))


def fourcc_str(value: int) -> str:
    """Convert an OpenCV fourcc integer back to a readable string."""
    return "".join(chr((int(value) >> (8 * i)) & 0xFF) for i in range(4))


def _preferred_backends() -> list[int | None]:
    """Backend preferences for this platform."""
    system = platform.system()
    if system == "Windows":
        candidates = (getattr(cv2, "CAP_DSHOW", None), getattr(cv2, "CAP_MSMF", None), None)
    elif system == "Linux":
        candidates = (getattr(cv2, "CAP_V4L2", None), None)
    elif system == "Darwin":
        candidates = (getattr(cv2, "CAP_AVFOUNDATION", None), None)
    else:
        candidates = (None,)
    return [backend for backend in candidates if backend is not None]


class Camera:
    """Defensive wrapper around :class:`cv2.VideoCapture` with mode probing."""

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self._source: str | int = int(cfg.source) if not cfg.is_file else cfg.source
        self.cap: cv2.VideoCapture | None = None
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.fourcc = ""
        self.backend: int | None = None
        self.profile: dict[str, Any] | None = None
        self.measured_fps = 0.0
        self.eof = False
        self.frames_read = 0
        self._pending: np.ndarray | None = None
        self._failures = 0
        self._last_reconnect = 0.0
        self._candidates = self._build_candidates()

    # -- probing ---------------------------------------------------------
    def _build_candidates(self) -> list[tuple[int | None, str, int, int, int]]:
        """All backend x codec x resolution combinations to try."""
        if self.cfg.is_file:
            return [(None, self.cfg.fourcc, 0, 0, 0)]
        out: list[tuple[int | None, str, int, int, int]] = []
        # Prefer MJPG first for live cameras, then YUY2 fallback.
        preferred_codecs = ("MJPG", "YUY2")
        if self.cfg.fourcc and self.cfg.fourcc.upper() not in preferred_codecs:
            preferred_codecs = (self.cfg.fourcc.upper(),) + preferred_codecs
        for backend in _preferred_backends():
            for code in dict.fromkeys(preferred_codecs):
                for width, height in ((self.cfg.width, self.cfg.height), (1280, 720), (640, 480)):
                    out.append((backend, code, width, height, self.cfg.fps))
        return out

    @staticmethod
    def _load_profile(source: str) -> dict[str, Any] | None:
        """Read the cached camera profile if it matches this source."""
        try:
            data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if str(data.get("source")) == str(source):
            return data
        return None

    @staticmethod
    def _save_profile(source: str, profile: dict[str, Any]) -> None:
        """Cache the winning camera mode."""
        try:
            PROFILE_PATH.write_text(
                json.dumps({"source": str(source), **profile}, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            LOGGER.debug("Could not cache camera profile: %s", exc)

    def _make_capture(self, backend: int | None) -> cv2.VideoCapture | None:
        """Construct a capture, tolerating unsupported backends."""
        try:
            return (
                cv2.VideoCapture(self._source, backend)
                if backend is not None else cv2.VideoCapture(self._source)
            )
        except cv2.error as exc:  # pragma: no cover
            LOGGER.debug("Backend %s could not be constructed: %s", backend, exc)
            return None

    @staticmethod
    def _configure(
        cap: cv2.VideoCapture, code: str, width: int, height: int, fps: int, is_file: bool
    ) -> None:
        """Set FOURCC first, then size/FPS, then the small capture buffer."""
        if is_file:
            return
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_int(code))
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, float(fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    @staticmethod
    def _warmup_and_measure(cap: cv2.VideoCapture, warmup: int = 5, seconds: float = 0.5) -> tuple[bool, float]:
        """Discard warm-up frames, then measure sustained FPS."""
        for _ in range(warmup):
            ok, frame = cap.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                return False, 0.0
        started = time.perf_counter()
        count = 0
        while time.perf_counter() - started < seconds and count < 90:
            ok, frame = cap.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                break
            count += 1
        elapsed = time.perf_counter() - started
        return count > 0, count / elapsed if elapsed > 0 else 0.0

    def _probe(self) -> dict[str, Any] | None:
        """Find the highest-resolution mode sustaining >= 25 FPS."""
        LOGGER.info("Probing camera modes (first start only)...")
        viable: list[dict[str, Any]] = []
        seen: set[tuple[int | None, str, int, int]] = set()
        deadline = time.monotonic() + 12.0
        for backend, code, width, height, fps in self._candidates:
            if time.monotonic() > deadline:
                LOGGER.warning("Camera probe time budget reached; using modes found so far (probe incomplete)")
                break
            key = (backend, code, width, height)
            if key in seen:
                continue
            seen.add(key)
            cap = self._make_capture(backend)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue
            self._configure(cap, code, width, height, fps, self.cfg.is_file)
            ok, measured = self._warmup_and_measure(cap)
            rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            rf = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            cap.release()
            if not ok or rw <= 0 or rh <= 0 or measured < 5.0:
                continue
            if width and (rw < int(width * 0.9) or rh < int(height * 0.9)):
                continue
            viable.append({
                "backend": int(backend) if backend is not None else None,
                "fourcc": code, "width": rw, "height": rh, "fps": rf,
                "measured_fps": round(measured, 1),
                "actual_fourcc": fourcc_str(raw_fourcc).strip(),
            })
        if not viable:
            return None
        good = [mode for mode in viable if mode["measured_fps"] >= 25.0]
        if good:
            best = max(good, key=lambda mode: (mode["width"] * mode["height"], mode["measured_fps"]))
        else:
            # Never cache a broken 1 FPS mode: prefer the fastest usable one.
            best = max(viable, key=lambda mode: (mode["measured_fps"], mode["width"] * mode["height"]))
        LOGGER.info(
            "Camera probe: %d modes, selected %dx%d %s @ %.1f measured FPS%s",
            len(viable), best["width"], best["height"], best["fourcc"],
            best["measured_fps"], "" if good else " (no mode reached 25 FPS)",
        )
        return best

    def _open_profile(self, profile: dict[str, Any]) -> bool:
        """Open a known-good mode and warm it up."""
        backend = profile.get("backend")
        backend = int(backend) if backend is not None else None
        cap = self._make_capture(backend)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return False
        code = str(profile.get("fourcc", self.cfg.fourcc))
        width = int(profile.get("width", 0))
        height = int(profile.get("height", 0))
        fps = int(profile.get("fps", self.cfg.fps) or self.cfg.fps)
        self._configure(cap, code, width, height, fps, self.cfg.is_file)
        requested_fourcc = code
        readback_fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC) or 0)).strip() or code
        LOGGER.info("Camera configure: requested fourcc=%s readback fourcc=%s %dx%d", requested_fourcc, readback_fourcc, width, height)
        ok, measured = self._warmup_and_measure(cap)
        if not ok:
            LOGGER.warning("Camera profile open failed warmup: requested fourcc=%s readback fourcc=%s measured=%.1f", requested_fourcc, readback_fourcc, measured)
            cap.release()
            return False
        self.cap = cap
        self.backend = backend
        self.profile = profile
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
        raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        self.fourcc = fourcc_str(raw_fourcc).strip() or code
        self.measured_fps = measured
        ok, frame = cap.read()
        self._pending = frame if ok and frame is not None else None
        LOGGER.info(
            "Camera opened: %dx%d %s backend=%s fps=%.1f measured=%.1f (requested %dx%d)",
            self.width, self.height, self.fourcc, backend, self.fps, measured,
            self.cfg.width, self.cfg.height,
        )
        if not self.cfg.is_file and (self.width < self.cfg.width or self.height < self.cfg.height):
            LOGGER.warning(
                "Requested %dx%d but camera reported %dx%d for this mode (last probed/opened, not a full hardware max) - using real values",
                self.cfg.width, self.cfg.height, self.width, self.height,
            )
        return True

    def _open_legacy(self) -> bool:
        """Fast known-good path: DSHOW/MSMF, MJPG/YUY2 at 720p or default."""
        options = [
            (getattr(cv2, "CAP_DSHOW", None), "MJPG", 1280, 720),
            (getattr(cv2, "CAP_DSHOW", None), "YUY2", 1280, 720),
            (getattr(cv2, "CAP_MSMF", None), "MJPG", 1280, 720),
            (getattr(cv2, "CAP_MSMF", None), "YUY2", 1280, 720),
            (None, "MJPG", 1280, 720),
        ]
        for backend, code, width, height in options:
            cap = self._make_capture(backend)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue
            self._configure(cap, code, width, height, self.cfg.fps, False)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                continue
            self.cap = cap
            self.backend = backend
            self.width, self.height = frame.shape[1], frame.shape[0]
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or self.cfg.fps)
            self.fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC) or 0)).strip() or code
            self.measured_fps = self.fps
            self._pending = frame
            LOGGER.info("Camera opened (legacy path): %dx%d %s backend=%s fps=%.1f",
                        self.width, self.height, self.fourcc, backend, self.fps)
            self.profile = {
                "backend": int(backend) if backend is not None else None,
                "fourcc": code, "width": self.width, "height": self.height,
                "fps": int(self.fps or self.cfg.fps), "measured_fps": float(self.fps or 0),
            }
            self._save_profile(str(self._source), self.profile)
            if self.width < self.cfg.width or self.height < self.cfg.height:
                LOGGER.warning("Camera reported %dx%d for this mode (last probed/opened, not a full hardware max) - using real values",
                               self.width, self.height)
            return True
        return False

    # -- public API -------------------------------------------------------
    def open(self) -> bool:
        """Open the stream, using a cached profile when available."""
        if self.cfg.is_file:
            backend, code, width, height, fps = self._candidates[0]
            cap = self._make_capture(backend)
            if cap is None or not cap.isOpened():
                raise CameraError(f"Could not open video file {self.cfg.source!r}")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise CameraError(f"Could not read from video file {self.cfg.source!r}")
            self.cap = cap
            self.width, self.height = frame.shape[1], frame.shape[0]
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.fourcc = fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC) or 0)).strip()
            self._pending = frame
            LOGGER.info("Video opened: %dx%d fps=%.1f", self.width, self.height, self.fps)
            return True

        if not self.cfg.reprobe:
            cached = self._load_profile(str(self._source))
            if cached is not None and float(cached.get("measured_fps", 0)) >= 20.0:
                if self._open_profile(cached):
                    return True
            low = _LOW_FPS_SESSION_CACHE.get(str(self._source))
            if low is not None and not self.cfg.reprobe:
                LOGGER.warning("Low-FPS probe already seen this session for %s (%.1f FPS, %s); skipping reprobe. Use --reprobe to rescan.",
                               self._source, float(low.get("measured_fps", 0)), low.get("fourcc"))
                if self._open_profile(low):
                    return True
                if self._open_legacy():
                    return True
                raise CameraError(f"Could not open camera {self.cfg.source!r} using session-cached low-FPS profile or legacy fallback.")
        profile = self._probe()
        if profile is not None:
            new_fps = float(profile.get("measured_fps", 0))
            cached = self._load_profile(str(self._source))
            cached_fps = float(cached.get("measured_fps", 0)) if cached else 0.0
            if new_fps >= 20.0:
                # Never overwrite a good profile with a slower one.
                if cached is None or cached_fps < 20.0 or new_fps >= cached_fps:
                    self._save_profile(str(self._source), profile)
                else:
                    LOGGER.info("Keeping cached camera profile (%.1f FPS) over slower probe (%.1f FPS)", cached_fps, new_fps)
                if self._open_profile(profile):
                    return True
                LOGGER.warning("Probe selected %s %dx%d @ %.1f measured FPS but open_profile failed; falling back to legacy", profile.get("fourcc"), profile.get("width"), profile.get("height"), new_fps)
            else:
                # Session-only: do not disk-cache low-FPS results.
                _LOW_FPS_SESSION_CACHE[str(self._source)] = profile
                LOGGER.warning("Camera probe found no mode >=20 FPS (best %s %dx%d @ %.1f measured FPS). Session-only cache; use --reprobe to rescan.",
                               profile.get("fourcc"), profile.get("width"), profile.get("height"), new_fps)
                if self._open_profile(profile):
                    return True
        if self._open_legacy():
            return True
        raise CameraError(
            f"Could not open camera {self.cfg.source!r}. Check the index, permissions "
            "and that no other application holds the device."
        )

    @property
    def opened(self) -> bool:
        """Whether the capture handle is usable."""
        return self.cap is not None and self.cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return ``(success, frame)`` without raising on bad frames."""
        if self._pending is not None:
            frame, self._pending = self._pending, None
            self.frames_read += 1
            return True, frame
        if not self.opened:
            if self.eof or not self._reconnect():
                return False, None
        try:
            ok, frame = self.cap.read()  # type: ignore[union-attr]
        except cv2.error as exc:
            LOGGER.warning("cv2 read error: %s", exc)
            ok, frame = False, None
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            self._failures += 1
            if self.cfg.is_file:
                self.eof = True
                LOGGER.info("Video reached end-of-file after %d frames", self.frames_read)
                return False, None
            if self._failures >= self.cfg.max_failures:
                self._failures = 0
                self._reconnect()
            return False, None
        self._failures = 0
        self.frames_read += 1
        return True, frame

    def _reconnect(self) -> bool:
        """Rate-limited reopen after a burst of failed reads."""
        now = time.monotonic()
        if now - self._last_reconnect < self.cfg.max_reconnect_wait:
            return False
        self._last_reconnect = now
        LOGGER.warning("Camera read failed repeatedly — reconnecting")
        self.release()
        if self.profile is not None and self._open_profile(self.profile):
            self.eof = False
            return True
        profile = self._probe()
        if profile is not None and self._open_profile(profile):
            self.eof = False
            return True
        return False

    def release(self) -> None:
        """Release the capture handle (idempotent)."""
        self._pending = None
        if self.cap is not None:
            try:
                self.cap.release()
            except cv2.error:  # pragma: no cover
                pass
            self.cap = None


def list_cameras(max_index: int = 8) -> None:
    """Log indexes that open and their negotiated resolution/FPS."""
    for index in range(max_index):
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            LOGGER.info(
                "camera %d: %dx%d fps=%.1f", index, frame.shape[1], frame.shape[0],
                float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            )
        cap.release()
