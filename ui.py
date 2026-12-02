"""One collapsible, word-labelled side menu for touch/mouse control.

Collapsed state is a small hamburger button under the status pill. Expanding it
shows grouped, readable actions (Mode / Detection / Counting / View) with the
current values. No more column of cryptic single letters.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from hud import HudStats, _alpha_panel, overlay_scale

Rect = tuple[int, int, int, int]


@dataclass(frozen=True)
class MenuItem:
    """One labelled menu row: action id, text, group."""

    action: str
    label: str
    group: str


ITEMS: tuple[MenuItem, ...] = (
    MenuItem("mode_counting", "Mode: Counting", "Mode"),
    MenuItem("mode_portal", "Mode: Portal", "Mode"),
    MenuItem("mode_both", "Mode: Both", "Mode"),
    MenuItem("conf_down", "Confidence  -", "Detection"),
    MenuItem("conf_up", "Confidence  +", "Detection"),
    MenuItem("iou_down", "IoU  -", "Detection"),
    MenuItem("iou_up", "IoU  +", "Detection"),
    MenuItem("draw_line", "Draw line", "Counting"),
    MenuItem("draw_zone", "Draw zone", "Counting"),
    MenuItem("reset_counts", "Reset counts", "Counting"),
    MenuItem("pause", "Pause / Resume", "Counting"),
    MenuItem("filter_next", "Next filter", "View"),
    MenuItem("screenshot", "Screenshot", "View"),
    MenuItem("fullscreen", "Fullscreen", "View"),
    MenuItem("menu", "Close menu", "View"),
    MenuItem("quit", "Quit", "View"),
)

GROUPS = ("Mode", "Detection", "Counting", "View")


def hamburger_rect(frame: np.ndarray, scale: float | None = None) -> Rect:
    """Small hamburger button below the status pill."""
    scale = overlay_scale(frame) if scale is None else scale
    w, h = 34, 26
    x2 = frame.shape[1] - int(round(10 * scale))
    y1 = int(round(54 * scale))
    return (x2 - int(round(w * scale)), y1, x2, y1 + int(round(h * scale)))


def panel_rect(frame: np.ndarray, scale: float | None = None) -> Rect:
    """Expanded menu rectangle (right edge, below the status pill)."""
    scale = overlay_scale(frame) if scale is None else scale
    x2 = frame.shape[1] - int(round(10 * scale))
    w = int(round(250 * scale))
    y1 = int(round(54 * scale))
    hint = int(round(22 * scale))
    h = min(int(round(360 * scale)), max(int(round(150 * scale)),
                                          frame.shape[0] - y1 - hint - int(round(8 * scale))))
    return (x2 - w, y1, x2, y1 + h)


class ControlPanel:
    """Renders and hit-tests the collapsible menu."""

    def __init__(self, expanded: bool = False) -> None:
        self.expanded = expanded
        self.hover: str | None = None
        self._rects: dict[str, Rect] = {}
        self._key: tuple[int, int, float, bool] | None = None

    def layout(self, frame: np.ndarray, scale: float | None = None) -> dict[str, Rect]:
        """Compute the current clickable rectangles."""
        scale = overlay_scale(frame) if scale is None else scale
        key = (frame.shape[1], frame.shape[0], scale, self.expanded)
        if self._key == key:
            return self._rects

        rects: dict[str, Rect] = {}
        if self.expanded:
            x1, y1, x2, y2 = panel_rect(frame, scale)
            row_h = int(round(21 * scale))
            header_h = int(round(14 * scale))
            gap = int(round(3 * scale))
            cy = y1 + int(round(8 * scale))
            columns: dict[str, int] = {}
            group_rows: dict[str, int] = {}
            current = ""
            for item in ITEMS:
                if item.group != current:
                    if current:
                        cy += group_rows[current] * (row_h + gap)
                    current = item.group
                    columns[current] = 0
                    group_rows[current] = 0
                    cy += header_h
                is_mode = current == "Mode"
                count = columns[current]
                columns[current] = count + 1
                per_row = 3 if is_mode else 2
                col, row = count % per_row, count // per_row
                group_rows[current] = max(group_rows[current], row + 1)
                inner_w = (x2 - x1 - gap * (per_row + 1)) // per_row
                bx = x1 + gap + col * (inner_w + gap)
                bw = inner_w
                by = cy + row * (row_h + gap)
                if by + row_h > y2:
                    break
                rects[item.action] = (bx, by, bx + bw, by + row_h)
            rects["menu"] = (x2 - int(round(28 * scale)), y1 + int(round(3 * scale)),
                             x2 - int(round(3 * scale)), y1 + int(round(21 * scale)))
        else:
            rects["menu"] = hamburger_rect(frame, scale)
        self._rects, self._key = rects, key
        return rects

    def toggle(self) -> None:
        """Open/close the menu."""
        self.expanded = not self.expanded
        self._key = None

    def draw(
        self,
        frame: np.ndarray,
        stats: HudStats,
        mode: str,
        filter_name: str,
        scale: float = 1.0,
    ) -> None:
        """Draw the hamburger or the expanded grouped menu."""
        scale = overlay_scale(frame) if scale == 1.0 else scale
        rects = self.layout(frame, scale)
        font = cv2.FONT_HERSHEY_SIMPLEX
        if not self.expanded:
            x1, y1, x2, y2 = rects["menu"]
            _alpha_panel(frame, (x1, y1, x2, y2), (22, 22, 30), alpha=0.75)
            for i in range(3):
                yy = y1 + int(round((6 + i * 5) * scale))
                cv2.line(frame, (x1 + int(round(7 * scale)), yy),
                         (x2 - int(round(7 * scale)), yy), (220, 230, 240), 1)
            return

        px1, py1, px2, py2 = panel_rect(frame, scale)
        _alpha_panel(frame, (px1, py1, px2, py2), (16, 16, 24), alpha=0.82)
        cv2.putText(frame, "MENU", (px1 + int(round(10 * scale)), py1 + int(round(15 * scale))),
                    font, 0.36 * scale, (255, 255, 255), 1, cv2.LINE_AA)

        last_group = ""
        for item in ITEMS:
            rect = rects.get(item.action)
            if rect is None:
                continue
            if item.group != last_group:
                last_group = item.group
                cv2.putText(frame, item.group.upper(),
                            (px1 + int(round(10 * scale)), rect[1] - int(round(2 * scale))),
                            font, 0.28 * scale, (120, 200, 255), 1, cv2.LINE_AA)
            x1, y1, x2, y2 = rect
            hovered = self.hover == item.action
            _alpha_panel(frame, rect, (45, 45, 65) if hovered else (30, 30, 42), alpha=0.9)
            label = item.label
            if item.action.startswith("conf"):
                label = f"Conf {stats.conf:.2f} {'-' if item.action.endswith('down') else '+'}"
            elif item.action.startswith("iou"):
                label = f"IoU {stats.iou:.2f} {'-' if item.action.endswith('down') else '+'}"
            elif item.action.startswith("mode_"):
                label = item.label.split(": ")[1]
            (tw, th), _ = cv2.getTextSize(label, font, 0.30 * scale, 1)
            cv2.putText(frame, label,
                        (x1 + max(2, (x2 - x1 - tw) // 2), y1 + (y2 - y1 + th) // 2),
                        font, 0.30 * scale,
                        (255, 255, 255) if hovered else (215, 225, 235), 1, cv2.LINE_AA)

    def on_mouse(self, event: int, x: int, y: int, frame: np.ndarray, scale: float) -> str | None:
        """Return the clicked action id, or ``None``; track hover on move."""
        rects = self.layout(frame, scale)
        hit: str | None = None
        for action, (x1, y1, x2, y2) in rects.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                hit = action
                break
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover = hit
            return None
        if event == cv2.EVENT_LBUTTONDOWN:
            return hit
        return None
