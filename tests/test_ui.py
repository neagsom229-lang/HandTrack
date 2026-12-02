"""Tests for the collapsible word-labelled menu and click dispatch."""

import cv2
import numpy as np

from config import AppConfig
from pipeline import Pipeline
from render import fit_letterbox
from ui import ITEMS, ControlPanel


def test_menu_items_are_hittable():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    panel = ControlPanel(expanded=True)
    rects = panel.layout(frame)
    assert set(rects) == {item.action for item in ITEMS}
    for action, (x1, y1, x2, y2) in rects.items():
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        assert panel.on_mouse(cv2.EVENT_LBUTTONDOWN, cx, cy, frame, 1.0) == action


def test_menu_toggles_with_tab():
    cfg = AppConfig()
    cfg.mode = "counting"
    cfg.display = False
    pipeline = Pipeline(cfg)
    assert not pipeline.panel.expanded
    pipeline._handle_key(9)
    assert pipeline.panel.expanded
    pipeline._handle_key(9)
    assert not pipeline.panel.expanded


def test_menu_click_dispatches_action(monkeypatch):
    cfg = AppConfig()
    cfg.mode = "counting"
    cfg.display = False
    pipeline = Pipeline(cfg)
    pipeline.camera.width, pipeline.camera.height = 1280, 720
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda name: (0, 0, 1280, 720))
    received: list[str] = []
    monkeypatch.setattr(pipeline, "_handle_action", lambda action: received.append(action))

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline._canvas_size = (1280, 720)
    pipeline._last_region = fit_letterbox(frame, 1280, 720).region
    pipeline.panel.expanded = True
    rects = pipeline.panel.layout(frame)
    x1, y1, x2, y2 = rects["reset_counts"]
    pipeline._on_mouse(cv2.EVENT_LBUTTONDOWN, (x1 + x2) // 2, (y1 + y2) // 2, 0, None)
    assert received == ["reset_counts"]
