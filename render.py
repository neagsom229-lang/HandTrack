"""Single source of truth for placing a camera frame into a display canvas.

The old display path let OpenCV scale a native-resolution frame into a window
whose size was set from the desktop work area, while mouse mapping separately
queried ``getWindowImageRect``. When those geometries disagree (Windows DPI
scaling, user resize, fullscreen), the image lands in the wrong destination
rectangle — the reported thin strip at the bottom of a mostly black window.

Here every display goes through :func:`fit_letterbox`: one scale for both axes,
centred placement, correct interpolation, and hard guards for degenerate sizes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoRegion:
    """Where the video lives inside the display canvas."""

    x: int
    y: int
    width: int
    height: int

    def area_fraction(self, canvas_w: int, canvas_h: int) -> float:
        """Fraction of the canvas occupied by the video."""
        if canvas_w <= 0 or canvas_h <= 0:
            return 0.0
        return (self.width * self.height) / float(canvas_w * canvas_h)


@dataclass(frozen=True)
class RenderedView:
    """A canvas plus the rectangle its video occupies."""

    canvas: np.ndarray
    region: VideoRegion


def fit_letterbox(
    frame: np.ndarray | None, canvas_width: int | None, canvas_height: int | None
) -> RenderedView:
    """Letterbox *frame* into a ``(canvas_height, canvas_width)`` BGR canvas.

    Degenerate/non-positive canvas sizes fall back to the frame's own size.
    Shrinking uses ``INTER_AREA`` (no aliasing); enlarging uses ``INTER_LINEAR``.
    """
    if frame is None or not hasattr(frame, "shape") or frame.size == 0:
        blank = np.zeros((1, 1, 3), dtype=np.uint8)
        return RenderedView(blank, VideoRegion(0, 0, 1, 1))

    frame_h, frame_w = frame.shape[:2]
    if frame_h <= 0 or frame_w <= 0:
        blank = np.zeros((1, 1, 3), dtype=np.uint8)
        return RenderedView(blank, VideoRegion(0, 0, 1, 1))

    try:
        cw = int(canvas_width) if canvas_width is not None else 0
        ch = int(canvas_height) if canvas_height is not None else 0
    except (TypeError, ValueError):
        cw = ch = 0
    if cw < 2 or ch < 2:
        cw, ch = frame_w, frame_h

    scale = min(cw / float(frame_w), ch / float(frame_h))
    out_w = max(1, min(cw, int(round(frame_w * scale))))
    out_h = max(1, min(ch, int(round(frame_h * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (out_w, out_h), interpolation=interpolation)

    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
    x = (cw - out_w) // 2
    y = (ch - out_h) // 2
    canvas[y:y + out_h, x:x + out_w] = resized
    region = VideoRegion(x, y, out_w, out_h)

    LOGGER.debug(
        "render: frame=%s canvas=%s region=(%d,%d,%d,%d) scale=%.4f area=%.1f%%",
        (frame_h, frame_w), (ch, cw), x, y, out_w, out_h, scale,
        100.0 * region.area_fraction(cw, ch),
    )
    return RenderedView(canvas, region)


def map_window_to_frame(
    x: int,
    y: int,
    region: VideoRegion,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Map a canvas/window point to original frame coordinates."""
    if region.width <= 0 or region.height <= 0 or frame_width <= 0 or frame_height <= 0:
        return 0, 0
    fx = (x - region.x) * frame_width / float(region.width)
    fy = (y - region.y) * frame_height / float(region.height)
    return (
        int(min(frame_width - 1, max(0, round(fx)))),
        int(min(frame_height - 1, max(0, round(fy)))),
    )


def map_frame_to_window(
    x: int, y: int, region: VideoRegion, frame_width: int, frame_height: int
) -> tuple[int, int]:
    """Inverse of :func:`map_window_to_frame` (used by round-trip tests)."""
    if frame_width <= 0 or frame_height <= 0:
        return region.x, region.y
    return (
        int(round(region.x + x * region.width / float(frame_width))),
        int(round(region.y + y * region.height / float(frame_height))),
    )
