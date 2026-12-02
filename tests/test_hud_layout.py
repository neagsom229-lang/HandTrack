"""HUD/menu layout: panels stay inside the frame and never overlap."""

import numpy as np

from hud import HudStats, hint_bar_rect, status_pill_rect, stats_card_rect
from render import fit_letterbox, map_frame_to_window, map_window_to_frame
from ui import ControlPanel, panel_rect

FRAME_SIZES = ((640, 360), (1280, 720), (1920, 1080))


def overlaps(a, b) -> bool:
    """True when two inclusive rectangles intersect."""
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def inside(rect, frame) -> bool:
    """True when a rectangle is fully inside the frame."""
    x1, y1, x2, y2 = rect
    return 0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]


def test_panels_inside_and_non_overlapping():
    for width, height in FRAME_SIZES:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        stats = HudStats()
        panel = ControlPanel(expanded=True)
        panel.layout(frame)
        rects = {
            "stats": stats_card_rect(frame),
            "pill": status_pill_rect(frame),
            "menu": panel_rect(frame),
            "hints": hint_bar_rect(frame),
        }
        for name, rect in rects.items():
            assert inside(rect, frame), f"{name} outside {width}x{height}: {rect}"
        names = list(rects)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                assert not overlaps(rects[first], rects[second]), (
                    f"{first} overlaps {second} at {width}x{height}"
                )
        assert panel.expanded


def test_menu_buttons_inside_frame():
    for width, height in FRAME_SIZES:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        for expanded in (False, True):
            panel = ControlPanel(expanded=expanded)
            buttons = panel.layout(frame)
            assert buttons
            for action, rect in buttons.items():
                assert inside(rect, frame), f"{action} outside frame: {rect}"
                cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
                assert inside((cx, cy, cx + 1, cy + 1), frame)


def test_click_mapping_round_trip():
    for width, height in FRAME_SIZES:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        for canvas_w, canvas_h in FRAME_SIZES:
            view = fit_letterbox(frame, canvas_w, canvas_h)
            for fx, fy in ((0, 0), (width // 2, height // 2), (width - 1, height - 1)):
                wx, wy = map_frame_to_window(fx, fy, view.region, width, height)
                bx, by = map_window_to_frame(wx, wy, view.region, width, height)
                assert abs(bx - fx) <= 1 and abs(by - fy) <= 1
