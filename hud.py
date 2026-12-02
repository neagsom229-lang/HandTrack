"""Compact, modern overlays drawn on the native-resolution frame.

Each panel blends alpha only over its own small ROI. Layout helpers expose the
panel rectangles so tests can assert they stay inside the frame and never
overlap one another.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import Rect, Line
from counting.counter import CountSnapshot
from detector import Detection
from filters import FILTER_NAMES, apply_filter
from gestures import PortalGeometry

# Colour-blind friendly palette (Okabe-Ito inspired, stored as BGR).
PERSON_COLOR = (0, 158, 230)
CLASS_COLORS = (
    PERSON_COLOR, (0, 114, 178), (0, 158, 115), (86, 180, 233),
    (240, 228, 66), (0, 205, 145), (213, 94, 0), (204, 121, 167),
)


def overlay_scale(frame: np.ndarray) -> float:
    """Overlay scale from frame height, tuned so panels stay under ~15% area."""
    height = frame.shape[0] if frame is not None and len(frame.shape) >= 2 else 720
    return float(max(0.6, min(1.5, height / 720.0)))


def _px(value: float, scale: float) -> int:
    return max(1, int(round(value * scale)))


def _thickness(value: int, scale: float) -> int:
    return max(1, int(round(value * scale)))


def _alpha_panel(frame: np.ndarray, rect: Rect, color: tuple[int, int, int], alpha: float = 0.72) -> None:
    """Blend a semi-transparent rounded panel over a small ROI only."""
    x1, y1, x2, y2 = rect
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    radius = min(h, w) // 6
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (radius, 0), (w - radius - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (w - 1, h - radius - 1), 255, -1)
    for cx, cy in ((radius, radius), (w - radius - 1, radius),
                   (radius, h - radius - 1), (w - radius - 1, h - radius - 1)):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    blended = cv2.addWeighted(roi, 1.0 - alpha, np.full_like(roi, color), alpha, 0.0)
    roi[mask > 0] = blended[mask > 0]
    cv2.polylines(roi, [np.array([
        (radius, 0), (w - radius - 1, 0), (w - 1, radius), (w - 1, h - radius - 1),
        (w - radius - 1, h - 1), (radius, h - 1), (0, h - radius - 1), (0, radius),
    ], dtype=np.int32)], True, (110, 110, 135), 1)


def _put_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    font: int,
    font_scale: float,
    color: tuple[int, int, int],
    thickness: int,
    outlined: bool = False,
) -> None:
    """Draw text, optionally with a thin dark outline for bright scenes."""
    if outlined:
        cv2.putText(frame, text, org, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, font_scale, color, thickness, cv2.LINE_AA)


@dataclass
class HudStats:
    """Live performance/config values shown in the HUD."""

    display_fps: float = 0.0
    capture_fps: float = 0.0
    infer_ms: float = 0.0
    portal_ms: float = 0.0
    render_ms: float = 0.0
    dropped: int = 0
    frames: int = 0
    mode: str = "both"
    filter_name: str = FILTER_NAMES[0]
    conf: float = 0.5
    iou: float = 0.5
    model: str = ""
    imgsz: int = 640
    device: str = ""
    resolution: str = ""
    camera_max: bool = False
    quality: str = "high"

    def lines(self) -> list[str]:
        """Compact performance/config lines (kept for logs/benchmark)."""
        return [
            f"FPS {self.display_fps:5.1f} | CAP {self.capture_fps:5.1f} | DROP {self.dropped}",
            f"INFER {self.infer_ms:6.1f}ms | HAND {self.portal_ms:5.1f}ms | DRAW {self.render_ms:4.1f}ms",
            f"{self.mode.upper()} | {self.filter_name} | conf {self.conf:.2f} iou {self.iou:.2f}",
            f"{self.model} imgsz{self.imgsz} {self.device} {self.resolution}",
        ]


def stats_card_rect(frame: np.ndarray, scale: float | None = None) -> Rect:
    """Top-left stats card rectangle."""
    scale = overlay_scale(frame) if scale is None else scale
    w, h = _px(300, scale), _px(205, scale)
    return (_px(10, scale), _px(10, scale), _px(10, scale) + w, _px(10, scale) + h)


def status_pill_rect(frame: np.ndarray, scale: float | None = None) -> Rect:
    """Top-right status pill rectangle."""
    scale = overlay_scale(frame) if scale is None else scale
    w, h = _px(275, scale), _px(38, scale)
    x2 = frame.shape[1] - _px(10, scale)
    return (x2 - w, _px(10, scale), x2, _px(10, scale) + h)


def hint_bar_rect(frame: np.ndarray, scale: float | None = None) -> Rect:
    """Single thin bottom hint bar rectangle."""
    scale = overlay_scale(frame) if scale is None else scale
    h = _px(22, scale)
    y2 = frame.shape[0]
    return (0, y2 - h, frame.shape[1], y2)


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    person_color: tuple[int, int, int] = PERSON_COLOR,
    scale: float = 1.0,
) -> None:
    """Thin class-coloured boxes with a small filled label background."""
    scale = max(0.5, min(2.0, scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.42 * scale
    for detection in detections:
        name = detection.class_name
        color = person_color if name == "person" else CLASS_COLORS[detection.class_id % len(CLASS_COLORS)]
        x1, y1, x2, y2 = (int(v) for v in detection.xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, _thickness(1, scale))

        label = name
        if detection.track_id is not None and detection.track_id >= 0:
            label += f" #{detection.track_id}"
        label += f" {detection.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        pad = _px(3, scale)
        ty = y1 - pad if y1 > th + pad + 2 else y1 + th + pad
        cv2.rectangle(frame, (x1, ty - th - baseline), (x1 + tw + 2 * pad, ty + baseline), color, -1)
        cv2.putText(frame, label, (x1 + pad, ty), font, font_scale, (10, 10, 14), 1, cv2.LINE_AA)


def draw_stats_card(
    frame: np.ndarray, counts: CountSnapshot, stats: HudStats, scale: float | None = None
) -> None:
    """Big PERSON count, total unique, small class rows and line/zone counts."""
    scale = overlay_scale(frame) if scale is None else scale
    rect = stats_card_rect(frame, scale)
    _alpha_panel(frame, rect, (18, 18, 26))
    x1, y1, _, _ = rect
    pad = _px(10, scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    ty = y1 + _px(20, scale)
    cv2.putText(frame, "RETROLENS  /  LIVE COUNT", (x1 + pad, ty), font,
                0.36 * scale, (205, 215, 230), 1, cv2.LINE_AA)

    ty += _px(25, scale)
    cv2.putText(frame, "PERSON", (x1 + pad, ty), font, 0.40 * scale, PERSON_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{counts.person_now:3d}", (x1 + _px(150, scale), ty + _px(8, scale)),
                cv2.FONT_HERSHEY_DUPLEX, 1.0 * scale, PERSON_COLOR, _thickness(2, scale), cv2.LINE_AA)
    ty += _px(22, scale)
    cv2.putText(frame, f"Total unique   {counts.person_total:3d}", (x1 + pad, ty), font,
                0.36 * scale, (235, 235, 235), 1, cv2.LINE_AA)

    ty += _px(18, scale)
    ranked = sorted(
        ((name, counts.in_frame.get(name, 0), total)
         for name, total in counts.total_unique.items() if name != "person"),
        key=lambda row: row[2], reverse=True,
    )[:4]
    for index, (name, now, total) in enumerate(ranked):
        color = CLASS_COLORS[(index + 1) % len(CLASS_COLORS)]
        cy = ty + index * _px(16, scale)
        cv2.circle(frame, (x1 + pad + _px(3, scale), cy - _px(4, scale)), _px(3, scale), color, -1)
        cv2.putText(frame, f"{name:<10} {now:2d} / {total:2d}", (x1 + pad + _px(11, scale), cy),
                    font, 0.32 * scale, (210, 220, 230), 1, cv2.LINE_AA)

    base = ty + max(len(ranked), 1) * _px(16, scale) + _px(4, scale)
    if counts.line_in or counts.line_out:
        cv2.putText(frame, f"LINE  IN {counts.line_in}  OUT {counts.line_out}",
                    (x1 + pad, base), font, 0.32 * scale, (0, 200, 255), 1, cv2.LINE_AA)
        base += _px(15, scale)
    cv2.putText(frame, f"QUALITY {stats.quality}  {stats.mode.upper()}",
                (x1 + pad, base), font, 0.30 * scale, (170, 185, 200), 1, cv2.LINE_AA)


def draw_status_pill(
    frame: np.ndarray, stats: HudStats, scale: float | None = None
) -> None:
    """Top-right LIVE pill with FPS, latency, device and real camera size."""
    scale = overlay_scale(frame) if scale is None else scale
    rect = status_pill_rect(frame, scale)
    _alpha_panel(frame, rect, (18, 18, 26))
    x1, y1, _, _ = rect
    pad = _px(9, scale)
    cy = y1 + rect[3] - y1 - _px(9, scale)
    cv2.circle(frame, (x1 + pad, cy - _px(4, scale)), _px(4, scale), (0, 230, 90), -1)
    resolution = stats.resolution + (" (camera max)" if stats.camera_max else "")
    text = (f"LIVE  {stats.display_fps:.0f}fps  {stats.infer_ms:.0f}ms  "
            f"{stats.device.upper()}  {resolution}")
    font = cv2.FONT_HERSHEY_SIMPLEX
    max_w = rect[2] - rect[0] - 2 * pad
    font_scale = 0.34 * scale
    (tw, _), _ = cv2.getTextSize(text, font, font_scale, 1)
    if tw > max_w:
        font_scale *= max_w / float(tw)
        text = (f"LIVE  {stats.display_fps:.0f}fps  {stats.infer_ms:.0f}ms  "
                f"{stats.device.upper()}  {stats.resolution}")
    cv2.putText(frame, text, (x1 + pad + _px(10, scale), cy), font,
                font_scale, (235, 240, 245), 1, cv2.LINE_AA)


def draw_hint_bar(
    frame: np.ndarray, text: str, scale: float | None = None
) -> None:
    """One thin bottom line; toggled with H."""
    scale = overlay_scale(frame) if scale is None else scale
    rect = hint_bar_rect(frame, scale)
    _alpha_panel(frame, rect, (16, 16, 22), alpha=0.80)
    cv2.putText(frame, text, (_px(10, scale), rect[3] - _px(5, scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30 * scale, (200, 212, 225), 1, cv2.LINE_AA)


# Backward-compatible names used by earlier pipeline/tests.
def draw_counting_hud(
    frame: np.ndarray, counts: CountSnapshot, stats: HudStats, scale: float = 1.0
) -> None:
    """Draw the stats card (compatibility wrapper)."""
    draw_stats_card(frame, counts, stats, scale)


def draw_status_bar(
    frame: np.ndarray, stats: HudStats, mode: str = "both", scale: float = 1.0
) -> None:
    """Draw the status pill (compatibility wrapper)."""
    draw_status_pill(frame, stats, scale)


def draw_portal_overlay(
    frame: np.ndarray,
    portal: PortalGeometry,
    filter_name: str,
    mask_person: np.ndarray | None,
    galaxy_bg: np.ndarray,
    scale: float = 1.0,
) -> None:
    """Draw the original portal effect, filter ROI and glow particles."""
    scale = max(0.5, min(2.0, scale))
    stroke = _thickness(2, scale)
    for point in portal.tips:
        cv2.circle(frame, point, _px(8, scale), (255, 255, 0), cv2.FILLED)

    if portal.valid and portal.quad is not None and portal.bbox is not None:
        x, y, bw, bh = portal.bbox
        roi = frame[y:y + bh, x:x + bw].copy()
        filtered = apply_filter(roi, filter_name, x, y, mask_person, galaxy_bg)
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask, [portal.quad - [x, y]], 255)
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        frame[y:y + bh, x:x + bw] = np.where(mask_3ch == 255, filtered, roi)
        cv2.polylines(frame, [portal.quad], True, (255, 255, 255), stroke)
        jitter = _px(15, scale)
        for i in range(4):
            p1, p2 = portal.quad[i], portal.quad[(i + 1) % 4]
            for _ in range(5):
                alpha = np.random.random()
                px = int(p1[0] * alpha + p2[0] * (1 - alpha)) + np.random.randint(-jitter, jitter)
                py = int(p1[1] * alpha + p2[1] * (1 - alpha)) + np.random.randint(-jitter, jitter)
                cv2.circle(frame, (px, py), _px(np.random.randint(1, 4), scale), (0, 255, 255), -1)
        top = min(portal.quad[:2], key=lambda p: p[1])
        cv2.putText(frame, f"PORTAL: {filter_name}",
                    (int(top[0]), int(top[1]) - _px(10, scale)),
                    cv2.FONT_HERSHEY_PLAIN, 1.2 * scale, (255, 255, 255), stroke)


class MouseLineEditor:
    """Draw a count line (two clicks) or zone (two clicks) with the mouse."""

    def __init__(self, line: Line | None = None, zone: Rect | None = None) -> None:
        self.line = line
        self.zone = zone
        self.kind: str | None = None
        self._pending: tuple[int, int] | None = None
        self.changed = False

    def arm(self, kind: str) -> None:
        """Start a two-click drawing operation: ``'line'`` or ``'zone'``."""
        self.kind = kind
        self._pending = None

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        """OpenCV mouse callback."""
        if event != cv2.EVENT_LBUTTONDOWN or self.kind is None:
            return
        if self._pending is None:
            self._pending = (x, y)
            return
        rect = (self._pending[0], self._pending[1], x, y)
        if self.kind == "line":
            self.line = rect
        else:
            self.zone = rect
        self._pending, self.kind = None, None
        self.changed = True

    def consume_changed(self) -> bool:
        """Read-and-clear the change flag."""
        changed, self.changed = self.changed, False
        return changed

    def draw(self, frame: np.ndarray, scale: float = 1.0) -> None:
        """Render the configured line/zone and any pending first click."""
        scale = overlay_scale(frame) if scale == 1.0 else scale
        if self.line:
            x1, y1, x2, y2 = self.line
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), _thickness(2, scale))
            cv2.circle(frame, (x1, y1), _px(5, scale), (0, 0, 255), -1)
            cv2.circle(frame, (x2, y2), _px(5, scale), (0, 0, 255), -1)
            cv2.putText(frame, "IN", (x1, max(_px(14, scale), y1 - _px(8, scale))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40 * scale, (0, 0, 255), 1)
            cv2.putText(frame, "OUT", (x2, max(_px(14, scale), y2 - _px(8, scale))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40 * scale, (255, 255, 255), 1)
        if self.zone:
            x1, y1, x2, y2 = self.zone
            cv2.rectangle(frame, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)),
                          (0, 255, 255), _thickness(2, scale))
        if self._pending is not None:
            cv2.circle(frame, self._pending, _px(6, scale), (0, 255, 255), -1)
        if self.kind:
            cv2.putText(frame, f"Click second point to set {self.kind.upper()}",
                        (_px(10, scale), frame.shape[0] - _px(30, scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (0, 255, 255), 1)
