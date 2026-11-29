"""Robust OpenCV camera/video capture.

Requests a real 1080p@30/60 MJPG stream, reads the *actual* negotiated values
back from the driver, falls back 1080p -> 720p -> driver default, and can
reconnect after a dropped camera.
"""

from __future__ import annotations

import logging
import platform
import time
from typing import Any

import cv2
import numpy as np

from config import CameraConfig

LOGGER = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when no camera backend can be opened."""


class Camera:
    """Thin, defensive wrapper around :class:`cv2.VideoCapture`."""

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.cap: cv2.VideoCapture | None = None
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.fourcc = ""
        self.eof = False
        self.frames_read = 0
        self._pending: np.ndarray | None = None
        self._failures = 0
        self._last_reconnect = 0.0
        self._candidate_idx = 0
        self._backends = self._choose_backends()
        self._candidates = self._build_candidates()

    # -- setup ---------------------------------------------------------
    def _choose_backends(self) -> list[int | None]:
        """Platform-preferred backends, with a generic fallback."""
        system = platform.system()
        if self.cfg.is_file:
            return [None]  # let OpenCV pick a demuxer for video files
        if system == "Windows":
            dshow = getattr(cv2, "CAP_DSHOW", None)
            msmf = getattr(cv2, "CAP_MSMF", None)
            return [b for b in (dshow, msmf, None) if b is not None]
        if system == "Linux":
            v4l2 = getattr(cv2, "CAP_V4L2", None)
            return [b for b in (v4l2, None) if b is not None]
        if system == "Darwin":
            av = getattr(cv2, "CAP_AVFOUNDATION", None)
            return [b for b in (av, None) if b is not None]
        return [None]

    def _build_candidates(self) -> list[tuple[int | None, int | None, int | None]]:
        """1080p -> 720p -> driver default."""
        out: list[tuple[int | None, int | None, int | None]] = []
        if self.cfg.is_file:
            return [(None, None, None)]
        out.append((self.cfg.width, self.cfg.height, self.cfg.fps))
        fallback = (1280, 720, self.cfg.fps)
        if fallback[:2] != (self.cfg.width, self.cfg.height):
            out.append(fallback)
        out.append((None, None, None))
        return out

    @staticmethod
    def _fourcc_int(code: str) -> int:
        return int(cv2.VideoWriter.fourcc(*code[:4]))

    def _make_capture(self, backend: int | None) -> cv2.VideoCapture | None:
        try:
            return cv2.VideoCapture(self.cfg.source, backend) if backend is not None else cv2.VideoCapture(self.cfg.source)
        except cv2.error as exc:  # pragma: no cover - backend specific
            LOGGER.debug("Backend %s could not be constructed: %s", backend, exc)
            return None

    def _open_candidate(
        self, width: int | None, height: int | None, fps: int | None
    ) -> bool:
        """Try one resolution candidate across all preferred backends."""
        for backend in self._backends:
            cap = self._make_capture(backend)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue

            if not self.cfg.is_file:
                # Codec first: DSHOW honours MJPG much better when it is set
                # before width/height/fps.
                cap.set(cv2.CAP_PROP_FOURCC, self._fourcc_int(self.cfg.fourcc))
                if width:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                if height:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                if fps:
                    cap.set(cv2.CAP_PROP_FPS, float(fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, self.cfg.buffer_size)

            ok, frame = cap.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                LOGGER.debug("Backend %s opened but returned no frame", backend)
                cap.release()
                continue

            rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            rf = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if rw <= 0 or rh <= 0:
                rh, rw = frame.shape[:2]

            if (
                not self.cfg.is_file
                and width
                and height
                and (rw < int(width * 0.9) or rh < int(height * 0.9))
            ):
                LOGGER.warning(
                    "Backend %s refused %dx%d (got %dx%d); trying next fallback",
                    backend, width, height, rw, rh,
                )
                cap.release()
                continue

            self.cap = cap
            self.width, self.height, self.fps = rw, rh, rf
            raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            self.fourcc = "".join(
                chr((raw_fourcc >> (8 * i)) & 0xFF) for i in range(4)
            ) if raw_fourcc else self.cfg.fourcc
            self._pending = frame
            LOGGER.info(
                "Camera opened: backend=%s source=%s real=%dx%d fps=%s fourcc=%s",
                backend, self.cfg.source, rw, rh,
                f"{rf:.1f}" if rf else "unknown", self.fourcc.strip() or "unknown",
            )
            if not self.cfg.is_file and (rw, rh) != (self.cfg.width, self.cfg.height):
                LOGGER.warning(
                    "Requested %dx%d but camera negotiated %dx%d — using real values",
                    self.cfg.width, self.cfg.height, rw, rh,
                )
            return True
        return False

    # -- public API -----------------------------------------------------
    def open(self) -> bool:
        """Open the stream using the fallback chain. Returns True on success."""
        for idx, candidate in enumerate(self._candidates):
            if self._open_candidate(*candidate):
                self._candidate_idx = idx
                self.eof = False
                return True
        raise CameraError(
            f"Could not open camera/video source {self.cfg.source!r}. "
            "Check the index, permissions and that no other app holds the camera."
        )

    @property
    def opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return ``(success, frame)``. Never raises on a bad frame."""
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
                LOGGER.info("Video source reached end-of-file after %d frames", self.frames_read)
                return False, None
            if self._failures >= self.cfg.max_failures:
                self._failures = 0
                self._reconnect()
            return False, None

        self._failures = 0
        self.frames_read += 1
        return True, frame

    def _reconnect(self) -> bool:
        """Reopen the stream after a burst of failed reads (rate limited)."""
        now = time.monotonic()
        if now - self._last_reconnect < self.cfg.max_reconnect_wait:
            return False
        self._last_reconnect = now
        LOGGER.warning("Camera read failed repeatedly — reconnecting to %s", self.cfg.source)
        self.release()
        for offset in range(len(self._candidates)):
            idx = (self._candidate_idx + offset) % len(self._candidates)
            if self._open_candidate(*self._candidates[idx]):
                self._candidate_idx = idx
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
