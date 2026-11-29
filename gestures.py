"""MediaPipe hand landmarks, portal geometry and the reduced-res segmenter.

MediaPipe is imported lazily so ``--mode counting`` never pays for it.
All timestamps come from :class:`MonotonicClock`, which guarantees the strict
increase that MediaPipe VIDEO mode requires.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import PortalConfig, resolve_asset

LOGGER = logging.getLogger(__name__)


class MonotonicClock:
    """Thread-safe, strictly increasing millisecond timestamps."""

    def __init__(self) -> None:
        self._last = -1
        self._lock = threading.Lock()

    def next_ms(self) -> int:
        """Next timestamp, never less than ``previous + 1``."""
        with self._lock:
            now = int(time.monotonic() * 1000)
            self._last = max(now, self._last + 1)
            return self._last


@dataclass
class PortalGeometry:
    """The 4-point portal and its clipped bounding rectangle."""

    quad: np.ndarray | None = None  # shape (4, 2), int32
    tips: list[tuple[int, int]] = field(default_factory=list)
    bbox: tuple[int, int, int, int] | None = None  # x, y, w, h

    @property
    def valid(self) -> bool:
        return self.quad is not None and self.bbox is not None and self.bbox[2] > 0 and self.bbox[3] > 0


@dataclass
class GestureResult:
    """Output of one MediaPipe pass."""

    portal: PortalGeometry = field(default_factory=PortalGeometry)
    filter_changed: bool = False
    mask_person: np.ndarray | None = None


class HandProcessor:
    """Hand landmarker + optional background segmenter for the GALAXY filter."""

    def __init__(self, cfg: PortalConfig) -> None:
        self.cfg = cfg
        self.clock = MonotonicClock()
        self.landmarker = None
        self.segmenter = None
        self.available = False
        self._mp = None
        self._latched = False
        self._load()

    # -- setup ----------------------------------------------------------
    def _load(self) -> None:
        """Create the MediaPipe tasks; leave the app usable if they are absent."""
        try:
            import mediapipe as mp
        except ImportError:
            LOGGER.warning("MediaPipe is not installed — portal mode is disabled")
            return
        self._mp = mp

        hand_path = resolve_asset(self.cfg.hand_model)
        if not hand_path.is_file():
            LOGGER.warning("Hand model not found: %s — portal mode is disabled", hand_path)
            return

        try:
            tasks = mp.tasks
            base = tasks.BaseOptions(model_asset_path=str(hand_path))
            options = tasks.vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=tasks.vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=self.cfg.min_confidence,
                min_hand_presence_confidence=self.cfg.min_confidence,
                min_tracking_confidence=self.cfg.min_confidence,
            )
            self.landmarker = tasks.vision.HandLandmarker.create_from_options(options)
            self.available = True
            LOGGER.info("Hand landmarker loaded from %s", hand_path)
        except Exception as exc:
            LOGGER.warning("Could not create hand landmarker: %s", exc)
            return

        seg_path = resolve_asset(self.cfg.seg_model)
        if not seg_path.is_file():
            LOGGER.warning("Segmenter model not found: %s — GALAXY will be skipped", seg_path)
            return
        try:
            options = tasks.vision.ImageSegmenterOptions(
                base_options=tasks.BaseOptions(model_asset_path=str(seg_path)),
                running_mode=tasks.vision.RunningMode.VIDEO,
                output_category_mask=True,
            )
            self.segmenter = tasks.vision.ImageSegmenter.create_from_options(options)
            LOGGER.info("Segmenter loaded from %s (input side=%d)", seg_path, self.cfg.seg_imgsz)
        except Exception as exc:
            LOGGER.warning("Could not create segmenter: %s", exc)

    # -- processing ------------------------------------------------------
    def process(self, rgb: np.ndarray, want_mask: bool = False) -> GestureResult:
        """Run hand tracking on an RGB frame; optionally segment at low res."""
        result = GestureResult()
        if not self.available or self.landmarker is None:
            return result

        height, width = rgb.shape[:2]
        try:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            hands = self.landmarker.detect_for_video(mp_image, self.clock.next_ms())
            landmarks = hands.hand_landmarks or []
            points: list[tuple[int, int]] = []
            change = False

            # Original gesture: both index tips close together.
            if len(landmarks) >= 2:
                a, b = landmarks[0][8], landmarks[1][8]
                p0 = (int(a.x * width), int(a.y * height))
                p1 = (int(b.x * width), int(b.y * height))
                if math.hypot(p0[0] - p1[0], p0[1] - p1[1]) < 40:
                    change = True

            # Original (and only) filter-switch gesture: thumb + pinky.
            for hand in landmarks:
                thumb, pinky = hand[4], hand[20]
                tx, ty = int(thumb.x * width), int(thumb.y * height)
                px, py = int(pinky.x * width), int(pinky.y * height)
                if math.hypot(tx - px, ty - py) < 40:
                    change = True
                for idx in (4, 8):
                    lm = hand[idx]
                    points.append((int(lm.x * width), int(lm.y * height)))

            result.filter_changed = change and not self._latched
            self._latched = change
            result.portal = self._portal_geometry(points, width, height)

            if want_mask and self.segmenter is not None:
                result.mask_person = self._segment(rgb, height, width)
        except Exception as exc:
            LOGGER.exception("MediaPipe processing failed on a frame: %s", exc)
        return result

    @staticmethod
    def _portal_geometry(
        points: list[tuple[int, int]], width: int, height: int
    ) -> PortalGeometry:
        """Rebuild the original 4-point tilted portal from thumb/index tips."""
        geometry = PortalGeometry(tips=list(points))
        if len(points) != 4:
            return geometry
        ordered = sorted(points, key=lambda p: p[1])
        top, bottom = ordered[:2], ordered[2:]
        top.sort(key=lambda p: p[0])
        bottom.sort(key=lambda p: p[0])
        quad = np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.int32)

        x, y, bw, bh = cv2.boundingRect(quad)
        x, y = max(0, x), max(0, y)
        bw, bh = min(width - x, bw), min(height - y, bh)
        if bw > 0 and bh > 0:
            geometry.quad = quad
            geometry.bbox = (x, y, bw, bh)
        return geometry

    def _segment(self, rgb: np.ndarray, height: int, width: int) -> np.ndarray | None:
        """Run the segmenter at reduced resolution and upscale its mask."""
        limit = max(64, self.cfg.seg_imgsz)
        scale = min(1.0, limit / max(height, width))
        small = (
            cv2.resize(rgb, (max(1, int(width * scale)), max(1, int(height * scale))),
                       interpolation=cv2.INTER_AREA)
            if scale < 1.0 else rgb
        )
        try:
            image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(small),
            )
            segmented = self.segmenter.segment_for_video(image, self.clock.next_ms())
            mask = segmented.category_mask
            if mask is None:
                return None
            view = mask.numpy_view()
            if view.shape[:2] != (height, width):
                view = cv2.resize(view, (width, height), interpolation=cv2.INTER_NEAREST)
            return np.ascontiguousarray(view)
        except Exception as exc:
            LOGGER.exception("Segmentation failed on a frame: %s", exc)
            return None

    def close(self) -> None:
        """Close MediaPipe resources (best effort)."""
        for attr in ("landmarker", "segmenter"):
            obj = getattr(self, attr)
            if obj is not None:
                try:
                    obj.close()
                except Exception:  # pragma: no cover
                    pass
                setattr(self, attr, None)
