"""The original eleven visual filters, unchanged in behaviour.

Filters are applied only to a portal ROI.  The galaxy background is generated
from the *real* frame size instead of a hard-coded 1920x1080 canvas.
"""

from __future__ import annotations

import numpy as np
import cv2

FILTER_NAMES = (
    "MONO", "DUAL-TONE", "PIXELATE", "INVERT", "SEPIA", "BLUR",
    "THERMAL", "SKETCH", "GLITCH", "NEON", "GALAXY",
)


def generate_galaxy_background(
    width: int, height: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Create a star-field background sized to the incoming frame."""
    width, height = max(1, int(width)), max(1, int(height))
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    bg[:] = (30, 10, 40)  # space purple
    random = rng if rng is not None else np.random
    for _ in range(800):
        sx, sy = random.randint(0, width), random.randint(0, height)
        bg[sy, sx] = (255, 255, 255)
    for _ in range(100):
        sx, sy = random.randint(0, width), random.randint(0, height)
        cv2.circle(
            bg, (sx, sy), random.randint(2, 6),
            (random.randint(150, 255), random.randint(100, 255), 255), -1,
        )
    return bg


class GalaxyBackground:
    """Cache one star field per frame size (regenerate only on resolution change)."""

    def __init__(self) -> None:
        self._key: tuple[int, int] | None = None
        self._bg: np.ndarray | None = None

    def get(self, width: int, height: int) -> np.ndarray:
        """Return a background of exactly ``(height, width)``."""
        key = (int(width), int(height))
        if self._bg is None or key != self._key:
            self._bg = generate_galaxy_background(*key)
            self._key = key
        return self._bg


def apply_filter(
    roi: np.ndarray,
    filter_name: str,
    x: int = 0,
    y: int = 0,
    mask_person: np.ndarray | None = None,
    frame_galaxy: np.ndarray | None = None,
) -> np.ndarray:
    """Apply one filter to an ROI; falls back to ``roi`` for unknown names."""
    if filter_name == "MONO":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if filter_name == "INVERT":
        return cv2.bitwise_not(roi)

    if filter_name == "BLUR":
        return cv2.GaussianBlur(roi, (25, 25), 0)

    if filter_name == "SEPIA":
        kernel = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ])
        return np.clip(cv2.transform(roi, kernel), 0, 255).astype(np.uint8)

    if filter_name == "DUAL-TONE":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, mask_c = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        filtered = np.zeros_like(roi)
        filtered[mask_c == 255] = [0, 165, 255]  # orange
        filtered[mask_c == 0] = [147, 20, 255]   # pink
        return filtered

    if filter_name == "PIXELATE":
        height, width = roi.shape[:2]
        if height > 10 and width > 10:
            small = cv2.resize(roi, (width // 10, height // 10), interpolation=cv2.INTER_LINEAR)
            return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
        return roi

    if filter_name == "THERMAL":
        return cv2.applyColorMap(roi, cv2.COLORMAP_JET)

    if filter_name == "SKETCH":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    if filter_name == "GLITCH":
        height, width = roi.shape[:2]
        shift = max(5, width // 20)
        glitch = roi.copy()
        if width > shift:
            glitch[:, :-shift, 2] = roi[:, shift:, 2]
            glitch[:, shift:, 0] = roi[:, :-shift, 0]
        return glitch

    if filter_name == "NEON":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        edges_bgr[np.where((edges_bgr == [255, 255, 255]).all(axis=2))] = [255, 255, 0]
        return cv2.dilate(edges_bgr, np.ones((3, 3), np.uint8), iterations=1)

    if filter_name == "GALAXY" and mask_person is not None and frame_galaxy is not None:
        bh, bw = roi.shape[:2]
        roi_mask = mask_person[y:y + bh, x:x + bw]
        roi_galaxy = frame_galaxy[y:y + bh, x:x + bw]
        if roi_mask.shape[:2] == (bh, bw) and roi_galaxy.shape[:2] == (bh, bw):
            filtered = roi.copy()
            background = roi_mask == 0
            filtered[background] = roi_galaxy[background]
            return filtered

    return roi
