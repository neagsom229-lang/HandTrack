"""Render tests: letterbox geometry, aspect, coverage and corner markers.

These exercise the same :func:`fit_letterbox` used by the main display loop.
"""

import cv2
import numpy as np

from render import fit_letterbox, map_frame_to_window, map_window_to_frame

SIZES = ((1910, 1020), (1920, 1080), (800, 600), (400, 900), (1, 1), (0, 0))


def synthetic_frame() -> np.ndarray:
    """1280x720 gradient with unmistakable corner markers and a centre circle."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x in range(1280):
        frame[:, x, 0] = int(30 + 180 * x / 1279)
    for y in range(720):
        frame[y, :, 1] = int(30 + 160 * y / 719)
    frame[:30, :30] = (0, 0, 255)          # top-left: red
    frame[:30, -30:] = (0, 255, 0)         # top-right: green
    frame[-30:, :30] = (255, 0, 0)         # bottom-left: blue
    frame[-30:, -30:] = (0, 255, 255)      # bottom-right: yellow
    cv2.circle(frame, (640, 360), 90, (255, 255, 255), -1)
    return frame


def dominant(patch: np.ndarray) -> tuple[int, int, int]:
    """Mean colour of a small patch, as ints."""
    return tuple(int(v) for v in patch.reshape(-1, 3).mean(axis=0))


def test_fit_letterbox_all_sizes():
    frame = synthetic_frame()
    frame_h, frame_w = frame.shape[:2]
    for canvas_w, canvas_h in SIZES:
        view = fit_letterbox(frame, canvas_w, canvas_h)
        canvas, region = view.canvas, view.region
        assert canvas is not None and canvas.ndim == 3 and canvas.shape[2] == 3
        assert canvas.dtype == np.uint8
        assert region.width > 0 and region.height > 0

        expected_w = canvas_w if canvas_w >= 2 else frame_w
        expected_h = canvas_h if canvas_h >= 2 else frame_h
        assert canvas.shape[:2] == (expected_h, expected_w)
        assert region.x >= 0 and region.y >= 0
        assert region.x + region.width <= expected_w
        assert region.y + region.height <= expected_h

        if canvas_w >= 100 and canvas_h >= 100:
            source_ratio = frame_w / frame_h
            region_ratio = region.width / region.height
            assert abs(region_ratio - source_ratio) / source_ratio < 0.01
        if canvas_w >= 600 and canvas_h >= 600:
            assert region.area_fraction(expected_w, expected_h) >= 0.70

        if canvas_w >= 600 and canvas_h >= 600:
            inset = max(2, min(region.width, region.height) // 40)
            tl = dominant(canvas[region.y + 2:region.y + 2 + inset,
                                 region.x + 2:region.x + 2 + inset])
            tr = dominant(canvas[region.y + 2:region.y + 2 + inset,
                                 region.x + region.width - 2 - inset:region.x + region.width - 2])
            bl = dominant(canvas[region.y + region.height - 2 - inset:region.y + region.height - 2,
                                 region.x + 2:region.x + 2 + inset])
            br = dominant(canvas[region.y + region.height - 2 - inset:region.y + region.height - 2,
                                 region.x + region.width - 2 - inset:region.x + region.width - 2])
            assert tl[2] > tl[1] and tl[2] > tl[0], tl       # red
            assert tr[1] > tr[2] and tr[1] > tr[0], tr       # green
            assert bl[0] > bl[1] and bl[0] > bl[2], bl       # blue
            assert br[1] > br[0] and br[2] > br[0], br       # yellow


def test_degenerate_inputs_do_not_raise():
    for value in (None, 0, -5, 1):
        view = fit_letterbox(None, value, value)
        assert view.canvas.dtype == np.uint8
        assert view.region.width >= 1 and view.region.height >= 1
    frame = synthetic_frame()
    assert fit_letterbox(frame, None, None).canvas.shape == frame.shape


def test_mouse_mapping_round_trip():
    frame = synthetic_frame()
    view = fit_letterbox(frame, 1910, 1020)
    for fx, fy in ((0, 0), (640, 360), (1279, 719), (100, 500)):
        wx, wy = map_frame_to_window(fx, fy, view.region, frame.shape[1], frame.shape[0])
        bx, by = map_window_to_frame(wx, wy, view.region, frame.shape[1], frame.shape[0])
        assert abs(bx - fx) <= 1 and abs(by - fy) <= 1
