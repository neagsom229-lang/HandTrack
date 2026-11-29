"""On-frame overlays: boxes, count HUD, portal effect and mouse-drawn line/zone."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from config import Rect, Line
from counting.counter import CountSnapshot
from detector import Detection
from filters import FILTER_NAMES, apply_filter
from gestures import PortalGeometry

COLORS = (
    (0, 255, 0), (0, 165, 255), (255, 128, 0), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (128, 128, 255), (0, 200, 120),
)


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

    def lines(self) -> list[str]:
        """Compact performance/config lines."""
        return [
            f"FPS {self.display_fps:5.1f} | CAP {self.capture_fps:5.1f} | DROP {self.dropped}",
            f"INFER {self.infer_ms:6.1f}ms | HAND {self.portal_ms:5.1f}ms | DRAW {self.render_ms:4.1f}ms",
            f"{self.mode.upper()} | {self.filter_name} | conf {self.conf:.2f} iou {self.iou:.2f}",
            f"{self.model} imgsz{self.imgsz} {self.device} {self.resolution}",
        ]


def draw_detections(
    frame: np.ndarray, detections: list[Detection], person_color: tuple[int, int, int] = (0, 255, 0)
) -> None:
    """Draw boxes, class labels, confidence and track IDs in-place."""
    for detection in detections:
        name = detection.class_name
        color = person_color if name == "person" else COLORS[detection.class_id % len(COLORS)]
        x1, y1, x2, y2 = (int(v) for v in detection.xyxy)
        thickness = 3 if name == "person" else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = f"{name} {detection.confidence:.2f}"
        if detection.track_id is not None and detection.track_id >= 0:
            label += f" #{detection.track_id}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = y1 - 6 if y1 > th + 8 else y1 + th + 6
        cv2.rectangle(frame, (x1, ty - th - baseline), (x1 + tw + 6, ty + baseline), color, -1)
        cv2.putText(frame, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def draw_counting_hud(frame: np.ndarray, counts: CountSnapshot, stats: HudStats) -> None:
    """Draw the prominent person counter and the per-class/statistics panel."""
    x, y = 10, 10
    lines = [
        "RETROLENS  /  LIVE COUNT",
        f"PERSON NOW      {counts.person_now:4d}",
        f"PERSON UNIQUE   {counts.person_total:4d}",
        f"LINE  IN {counts.line_in:3d}  OUT {counts.line_out:3d}",
        f"ZONE  IN {counts.zone_in:3d}  OUT {counts.zone_out:3d}",
        f"TRACKS {counts.active_tracks:3d}",
    ]
    ranked = sorted(counts.total_unique.items(), key=lambda kv: kv[1], reverse=True)[:6]
    for name, total in ranked:
        lines.append(f"  {name[:14]:<14} {counts.in_frame.get(name, 0):3d} / {total:3d}")
    lines.extend(["", *stats.lines()])

    scale, small = 0.55, 0.42
    height = 22 + len(lines) * 18
    width = 400
    cv2.rectangle(frame, (x - 6, y - 6), (x + width, y + height), (18, 18, 22), -1)
    cv2.rectangle(frame, (x - 6, y - 6), (x + width, y + height), (90, 90, 110), 1)

    for i, line in enumerate(lines):
        cy = y + 16 + i * 18
        if i in (1, 2):
            cv2.putText(frame, line, (x, cy + 4), cv2.FONT_HERSHEY_DUPLEX, 0.85,
                        (0, 255, 255) if i == 1 else (0, 255, 0), 2, cv2.LINE_AA)
        else:
            color = (235, 235, 235) if i == 0 else (200, 210, 220)
            cv2.putText(frame, line, (x, cy), cv2.FONT_HERSHEY_SIMPLEX,
                        scale if i < 6 else small, color, 1, cv2.LINE_AA)


def draw_portal_overlay(
    frame: np.ndarray,
    portal: PortalGeometry,
    filter_name: str,
    mask_person: np.ndarray | None,
    galaxy_bg: np.ndarray,
) -> None:
    """Draw the original portal effect, filter ROI and glow particles."""
    for point in portal.tips:
        cv2.circle(frame, point, 8, (255, 255, 0), cv2.FILLED)

    if portal.valid and portal.quad is not None and portal.bbox is not None:
        x, y, bw, bh = portal.bbox
        roi = frame[y:y + bh, x:x + bw].copy()
        filtered = apply_filter(roi, filter_name, x, y, mask_person, galaxy_bg)

        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask, [portal.quad - [x, y]], 255)
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        frame[y:y + bh, x:x + bw] = np.where(mask_3ch == 255, filtered, roi)

        cv2.polylines(frame, [portal.quad], True, (255, 255, 255), 2)
        for i in range(4):
            p1, p2 = portal.quad[i], portal.quad[(i + 1) % 4]
            for _ in range(5):
                alpha = np.random.random()
                px = int(p1[0] * alpha + p2[0] * (1 - alpha)) + np.random.randint(-15, 15)
                py = int(p1[1] * alpha + p2[1] * (1 - alpha)) + np.random.randint(-15, 15)
                cv2.circle(frame, (px, py), np.random.randint(1, 4), (0, 255, 255), -1)

        top = min(portal.quad[:2], key=lambda p: p[1])
        cv2.putText(frame, f"PORTAL: {filter_name}", (int(top[0]), int(top[1]) - 10),
                    cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 255, 255), 2)

    cv2.putText(frame, "Ganti Filter: Jempol & Kelingking", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Filter Aktif: {filter_name}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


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
        start = self._pending
        rect = (start[0], start[1], x, y)
        if self.kind == "line":
            self.line = rect
        else:
            self.zone = rect
        self._pending, self.kind = None, None
        self.changed = True

    def consume_changed(self) -> bool:
        """Read-and-clear the change flag, so the counter can be updated once."""
        changed, self.changed = self.changed, False
        return changed

    def draw(self, frame: np.ndarray) -> None:
        """Render the configured line/zone and any pending first click."""
        if self.line:
            x1, y1, x2, y2 = self.line
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.circle(frame, (x1, y1), 6, (0, 0, 255), -1)
            cv2.circle(frame, (x2, y2), 6, (0, 0, 255), -1)
            cv2.putText(frame, "IN", (x1, max(16, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)
            cv2.putText(frame, "OUT", (x2, max(16, y2 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
        if self.zone:
            x1, y1, x2, y2 = self.zone
            cv2.rectangle(frame, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)),
                          (0, 255, 255), 2)
        if self._pending is not None:
            cv2.circle(frame, self._pending, 7, (0, 255, 255), -1)
        if self.kind:
            cv2.putText(frame, f"Click second point to set {self.kind.upper()}",
                        (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
