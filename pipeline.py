"""Three-stage threaded pipeline: capture -> inference -> render/display.

Each hand-off uses a size-1 queue that drops *old* frames, so the display never
blocks on inference. Frame buffers are recycled through a small pool.
"""

from __future__ import annotations

import logging
import platform
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from camera import Camera, CameraError
from config import AppConfig
from counting import ByteTracker, CountingEngine, CountSnapshot, TrackedObject
from detector import Detection, Detector, DetectorError
from gestures import GestureResult, HandProcessor
from hud import (
    HudStats, MouseLineEditor, draw_detections, draw_hint_bar,
    draw_portal_overlay, draw_stats_card, draw_status_pill, overlay_scale,
)
from filters import FILTER_NAMES, GalaxyBackground
from render import (
    VideoRegion, fit_letterbox, map_frame_to_window, map_window_to_frame,
)
from ui import ControlPanel

LOGGER = logging.getLogger(__name__)
WINDOW_NAME = "Retrolens"
MODES = ("counting", "portal", "both")
HINT_TEXT = "Tab menu   H hints   Q quit   M mode   R reset   +/- conf   [/] IoU   L line   Z zone   S save   W fullscreen"


def overlay_scale_like(frame_height: int) -> float:
    """Overlay scale for a known frame height (mirrors hud.overlay_scale)."""
    return float(max(0.6, min(1.5, max(1, frame_height) / 720.0)))


def _screen_work_area() -> tuple[int, int] | None:
    """Usable desktop size (taskbar excluded) on Windows, else ``None``."""
    if platform.system() != "Windows":
        return None
    try:
        import ctypes

        class Rect(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long),
            ]

        rect = Rect()
        # SPI_GETWORKAREA = 0x0030
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
            return max(1, rect.right - rect.left), max(1, rect.bottom - rect.top)
    except Exception:  # pragma: no cover - platform dependent
        pass
    return None


@dataclass
class FramePacket:
    """One captured frame plus bookkeeping."""

    frame: np.ndarray
    index: int
    ts: float  # time.monotonic()
    capture_fps: float


@dataclass
class StageResult:
    """Inference output paired with the exact frame it was computed on."""

    packet: FramePacket
    detections: list[Detection] = field(default_factory=list)
    objects: list[TrackedObject] = field(default_factory=list)
    snapshot: CountSnapshot = field(default_factory=CountSnapshot)
    gesture: GestureResult = field(default_factory=GestureResult)
    infer_ms: float = 0.0
    portal_ms: float = 0.0


class BufferPool:
    """Recycle equally shaped uint8 buffers; allocate only when the pool is dry."""

    def __init__(self) -> None:
        self._buffers: queue.Queue[np.ndarray] = queue.Queue()

    def acquire(self, shape: tuple[int, ...]) -> np.ndarray:
        """Get a ``(shape)`` buffer (new ones are uninitialised)."""
        try:
            buffer = self._buffers.get_nowait()
        except queue.Empty:
            return np.empty(shape, dtype=np.uint8)
        if buffer.shape != tuple(shape):
            return np.empty(shape, dtype=np.uint8)
        return buffer

    def release(self, buffer: np.ndarray) -> None:
        """Return a buffer to the pool."""
        try:
            self._buffers.put_nowait(buffer)
        except Exception:  # pragma: no cover
            pass


class Pipeline:
    """Owns the camera, models, counters, threads and display."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.stop_event = threading.Event()
        self.input_exhausted = threading.Event()  # video EOF, not a user quit
        self.infer_done = threading.Event()
        self.render_done = threading.Event()
        self.done_event = threading.Event()
        self._state_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.mode = cfg.mode
        self.counting_enabled = cfg.counting_enabled
        self.portal_enabled = cfg.portal_enabled
        self.filter_index = 0
        self.dropped_capture = 0
        self.dropped_display = 0

        self.camera = Camera(cfg.camera)
        self.detector: Detector | None = Detector(cfg.detector) if cfg.counting_enabled else None
        self.hands: HandProcessor | None = HandProcessor(cfg.portal) if cfg.portal_enabled else None
        self.tracker = ByteTracker()
        self.counter = CountingEngine(cfg.counting)
        self.galaxy = GalaxyBackground()
        self.editor = MouseLineEditor(cfg.counting.line, cfg.counting.zone)
        self.panel = ControlPanel()
        self.stats = HudStats(
            mode=self.mode,
            filter_name=FILTER_NAMES[0],
            conf=cfg.detector.conf,
            iou=cfg.detector.iou,
            model=cfg.detector.weights_path,
            imgsz=cfg.detector.imgsz,
        )

        # Live cameras keep only the newest frame; video files queue more so
        # validation counts every frame instead of dropping most of them.
        if cfg.camera.is_file:
            queue_size = cfg.frames if cfg.frames > 0 else 0  # 0 = unbounded for full-video validation
        else:
            queue_size = 1
        self.frame_q: queue.Queue[FramePacket | None] = queue.Queue(maxsize=queue_size)
        self.display_q: queue.Queue[StageResult | None] = queue.Queue(maxsize=queue_size)
        self.gui_q: queue.Queue[StageResult | None] = queue.Queue(maxsize=1)
        self.pool = BufferPool()
        self._render_times: deque[float] = deque(maxlen=60)
        self.record_samples = False
        self.samples: dict[str, list[float]] = {
            key: [] for key in ("capture", "infer", "portal", "render", "display")
        }
        self.logger = None
        if cfg.counting.log_path:
            from counting.counter import CountLogger

            self.logger = CountLogger(cfg.counting.log_path, cfg.counting.log_format)
            self.counter.enable_log(self.logger)

        self._threads: list[threading.Thread] = []
        self._capture_fps = 0.0
        self._last_capture_ts: float | None = None
        self._last_display_ts: float | None = None
        self._started = False
        self._shutdown_done = False
        self.ui_scale = 1.0
        self._fullscreen = cfg.fullscreen
        self.show_hints = cfg.show_hints
        self.paused = False
        self._last_region: VideoRegion | None = None
        self._canvas_size: tuple[int, int] = (0, 0)
        self._inference_stride = max(1, cfg.detector.frame_skip)
        self._last_detections: list[Detection] = []
        self._latency_ema = 0.0
        self._governor_since = time.monotonic()
        self.quality_level = "high"
        self.preview_frames: list[np.ndarray] = []
        self.record_snapshots = False
        self.snapshots: list[CountSnapshot] = []

    # -- properties ------------------------------------------------------
    @property
    def filter_name(self) -> str:
        """Currently active portal filter (read under the state lock)."""
        with self._state_lock:
            return FILTER_NAMES[self.filter_index % len(FILTER_NAMES)]

    def _state(self) -> tuple[str, bool, bool, str]:
        with self._state_lock:
            return self.mode, self.counting_enabled, self.portal_enabled, FILTER_NAMES[
                self.filter_index % len(FILTER_NAMES)
            ]

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "Pipeline":
        """Open devices, load models and launch the three worker threads."""
        if self._started:
            return self
        self.camera.open()
        self.stats.resolution = f"{self.camera.width}x{self.camera.height}"
        self.stats.camera_max = (
            not self.camera.cfg.is_file
            and (self.camera.width < self.camera.cfg.width
                 or self.camera.height < self.camera.cfg.height)
        )
        # Overlay scale is derived from frame height by hud.overlay_scale().
        self.ui_scale = overlay_scale_like(self.camera.height)
        if self.detector is not None:
            try:
                self.detector.load()
            except DetectorError:
                self.camera.release()
                raise
            self.stats.device = self.detector.device
            self.stats.imgsz = (
                int(np.ceil(max(self.camera.height, self.camera.width) / 32.0) * 32)
                if self.cfg.detector.max_accuracy else self.cfg.detector.imgsz
            )
        self.counter.set_line(self.editor.line)
        self.counter.set_zone(self.editor.zone)

        # The window itself is created on the main thread in run() — Windows
        # requires imshow/waitKey/mouse callbacks to stay on that thread.
        self._threads = [
            threading.Thread(target=self._capture_loop, name="capture", daemon=True),
            threading.Thread(target=self._infer_loop, name="inference", daemon=True),
            threading.Thread(target=self._render_loop, name="render", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        self._started = True
        LOGGER.info("Pipeline started (mode=%s, display=%s)", self.mode, self.cfg.display)
        return self

    def run(self, timeout: float | None = None) -> None:
        """Start workers, display on the main thread, then shut down."""
        self.start()
        limit = timeout if timeout is not None else (self.cfg.duration or None)
        deadline = time.monotonic() + limit if limit else None
        try:
            if self.cfg.display:
                # Windows requires the GUI calls on the main thread.
                cv2.namedWindow(
                    WINDOW_NAME,
                    cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0),
                )
                self._setup_window_size()
                cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
                self._display_loop(deadline)
            else:
                while not (self.done_event.is_set() or self.stop_event.is_set()):
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    if (
                        self.input_exhausted.is_set()
                        and self.render_done.is_set()
                        and self.display_q.empty()
                    ):
                        break
                    time.sleep(0.05)
        except KeyboardInterrupt:
            LOGGER.info("Interrupted by user")
        finally:
            self.shutdown()

    def _setup_window_size(self) -> None:
        """Auto-fit the window to the desktop (or use an explicit WxH)."""
        if self._fullscreen:
            try:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            except cv2.error as exc:
                LOGGER.warning("Could not enter fullscreen: %s", exc)
            return
        frame_w, frame_h = max(1, self.camera.width), max(1, self.camera.height)
        if self.cfg.window_size:
            width, height = self.cfg.window_size
        else:
            screen = _screen_work_area()
            if screen:
                screen_w, screen_h = screen
                factor = min(
                    screen_w * self.cfg.window_scale / frame_w,
                    screen_h * self.cfg.window_scale / frame_h,
                )
            else:
                factor = self.cfg.window_scale
            width, height = int(frame_w * factor), int(frame_h * factor)
        width, height = max(320, width), max(240, height)
        try:
            cv2.resizeWindow(WINDOW_NAME, width, height)
        except cv2.error as exc:  # some GUI backends ignore resizing
            LOGGER.warning("Could not resize window: %s", exc)
        LOGGER.info("Display window: %dx%d (frame %dx%d, ui scale %.2f)",
                    width, height, frame_w, frame_h, self.ui_scale)

    def _display_loop(self, deadline: float | None) -> None:
        """Main-thread GUI loop: show the newest drawn frame and read keys."""
        try:
            while True:
                if self.stop_event.is_set():
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if (
                    self.input_exhausted.is_set()
                    and self.render_done.is_set()
                    and self.gui_q.empty()
                ):
                    break
                try:
                    result = self.gui_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if result is None:
                    continue
                frame = result.packet.frame
                try:
                    # Ask the window for its *client* size; invalid values
                    # (minimised / just-created / fullscreen transition) fall
                    # back to the frame size. fit_letterbox owns all scaling.
                    try:
                        rect = cv2.getWindowImageRect(WINDOW_NAME)
                        canvas_w, canvas_h = int(rect[2]), int(rect[3])
                    except cv2.error:
                        canvas_w, canvas_h = 0, 0
                    if canvas_w < 8 or canvas_h < 8:
                        canvas_w, canvas_h = frame.shape[1], frame.shape[0]
                    self._canvas_size = (canvas_w, canvas_h)
                    view = fit_letterbox(frame, canvas_w, canvas_h)
                    self._last_region = view.region
                    LOGGER.debug(
                        "display: frame=%s window_rect=%s canvas=%s region=%s",
                        frame.shape, tuple(rect) if 'rect' in locals() else None,
                        view.canvas.shape, view.region,
                    )
                    cv2.imshow(WINDOW_NAME, view.canvas)
                    self._last_frame = frame  # valid until returned to the pool
                    # Detect the window's X button: waitKey() alone never
                    # reports it, so the app must quit on user close only.
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        LOGGER.info("Window closed by user")
                        self.stop_event.set()
                    self._handle_key(cv2.waitKey(1) & 0xFF)
                except cv2.error as exc:
                    LOGGER.exception("Display call failed: %s", exc)
                    self.stop_event.set()
                finally:
                    self.pool.release(frame)
        finally:
            self.done_event.set()

    def shutdown(self) -> None:
        """Signal stop, join threads and release all resources (idempotent)."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self.stop_event.set()
        capture_thread: threading.Thread | None = None
        for thread in self._threads:
            # Inference may be in the middle of a slow first YOLO pass; the
            # render thread can be stuck in a GUI call on headless machines.
            timeout = 15.0 if thread.name == "inference" else 3.0
            thread.join(timeout=timeout)
            if thread.is_alive():
                LOGGER.warning("Thread %s did not stop in time", thread.name)
            if thread.name == "capture":
                capture_thread = thread
        # Releasing a capture while another thread is inside read() can
        # deadlock some backends. Only release once capture has exited.
        if capture_thread is None or not capture_thread.is_alive():
            self.camera.release()
        else:
            LOGGER.warning("Capture still blocked; skipping explicit release (OS will reclaim it)")
        if self.hands is not None:
            self.hands.close()
        if self.detector is not None:
            self.detector.close()
        if self.logger is not None:
            self.logger.close()
        if self.cfg.display:
            # destroyAllWindows() can block forever without an interactive
            # desktop; run it in a daemon thread so the process always exits.
            def _destroy() -> None:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

            cleanup = threading.Thread(target=_destroy, name="gui-cleanup", daemon=True)
            cleanup.start()
            cleanup.join(timeout=2.0)
        LOGGER.info(
            "Pipeline stopped: %d frames, %d dropped",
            self.stats.frames, self.dropped_capture + self.dropped_display,
        )

    # -- queues ----------------------------------------------------------
    @staticmethod
    def _put_latest(
        target: queue.Queue[Any], item: Any, on_drop: Any
    ) -> None:
        """Put an item, evicting the oldest entry when the queue is full."""
        try:
            target.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            old = target.get_nowait()
        except queue.Empty:
            old = None
        if old is not None:
            on_drop(old)
        target.put_nowait(item)

    # -- stage threads ----------------------------------------------------
    def _capture_loop(self) -> None:
        """Read frames and mirror them before handing them off."""
        index = 0
        try:
            while not self.stop_event.is_set():
                ok, raw = self.camera.read()
                if not ok:
                    if self.camera.eof:
                        LOGGER.info("Source exhausted — draining remaining frames")
                        self.input_exhausted.set()
                        break
                    time.sleep(0.01)
                    continue

                now = time.monotonic()
                if self._last_capture_ts is not None:
                    delta = now - self._last_capture_ts
                    if delta > 0:
                        instant = 1.0 / delta
                        self._capture_fps = (
                            instant if self._capture_fps <= 0 else self._capture_fps * 0.9 + instant * 0.1
                        )
                self._last_capture_ts = now

                buffer = self.pool.acquire(raw.shape)
                cv2.flip(raw, 1, dst=buffer)
                packet = FramePacket(buffer, index, now, self._capture_fps)
                index += 1
                self._put_latest(
                    self.frame_q, packet,
                    lambda old: (self.pool.release(old.frame), self._inc_dropped("capture")),
                )
        except Exception:
            LOGGER.exception("Capture thread crashed")
            self.stop_event.set()
        finally:
            self.input_exhausted.set()

    def _inc_dropped(self, stage: str) -> None:
        if stage == "capture":
            self.dropped_capture += 1
        else:
            self.dropped_display += 1

    def _infer_loop(self) -> None:
        """Run YOLO/ByteTrack and MediaPipe on the newest frame."""
        try:
            while True:
                if self.stop_event.is_set():
                    break
                if self.input_exhausted.is_set() and self.frame_q.empty():
                    break
                try:
                    packet = self.frame_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if packet is None:
                    continue
                try:
                    result = self._process(packet)
                    self._put_latest(
                        self.display_q, result,
                        lambda old: (self.pool.release(old.packet.frame), self._inc_dropped("display")),
                    )
                except Exception:
                    LOGGER.exception("Inference failed on frame %d", packet.index)
                    self.pool.release(packet.frame)
        except Exception:
            LOGGER.exception("Inference thread crashed")
            self.stop_event.set()
        finally:
            self.infer_done.set()

    def _process(self, packet: FramePacket) -> StageResult:
        """One inference pass (kept separate so benchmark can time stages)."""
        mode, counting, portal, filter_name = self._state()
        result = StageResult(packet=packet)

        if counting and self.detector is not None:
            if self.paused:
                detections, infer_ms = [], 0.0
            elif packet.index % self._inference_stride == 0:
                detections, infer_ms = self.detector.track(packet.frame)
                self._last_detections = detections
            else:
                # ByteTrack IDs are carried by our tracker between detector
                # runs; reusing the last boxes keeps counts live every frame.
                detections, infer_ms = self._last_detections, 0.0
            objects = self.tracker.update(detections, packet.frame.shape, packet.index)
            now_iso = datetime.now().astimezone().isoformat(timespec="milliseconds")
            result.detections = detections
            result.objects = objects
            result.infer_ms = infer_ms
            result.snapshot = self.counter.update(
                objects, packet.index, now_iso, time.monotonic()
            )
            self._govern_quality(infer_ms)

        if portal and self.hands is not None and self.hands.available:
            started = time.perf_counter()
            rgb = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2RGB)
            result.gesture = self.hands.process(rgb, want_mask=filter_name == "GALAXY")
            result.portal_ms = (time.perf_counter() - started) * 1000.0
            if result.gesture.filter_changed:
                with self._state_lock:
                    self.filter_index = (self.filter_index + 1) % len(FILTER_NAMES)
                self.stats.filter_name = self.filter_name
        return result

    def _govern_quality(self, infer_ms: float) -> None:
        """Step the detector stride up/down to stay inside the frame budget."""
        if infer_ms > 0:
            self._latency_ema = (
                infer_ms if self._latency_ema <= 0 else self._latency_ema * 0.9 + infer_ms * 0.1
            )
        now = time.monotonic()
        if now - self._governor_since < 2.0:
            return
        self._governor_since = now
        if self._latency_ema > 33.0 and self._inference_stride < 5:
            self._inference_stride += 1
            LOGGER.info("Quality governor: stride -> %d (%.1f ms)",
                        self._inference_stride, self._latency_ema)
        elif self._latency_ema < 18.0 and self._inference_stride > 1:
            self._inference_stride -= 1
            LOGGER.info("Quality governor: stride -> %d (%.1f ms)",
                        self._inference_stride, self._latency_ema)
        self.quality_level = f"1/{self._inference_stride} @ {self.cfg.detector.imgsz}"

    def _render_loop(self) -> None:
        """Draw overlays and hand frames to the main-thread GUI loop."""
        try:
            while True:
                if self.stop_event.is_set():
                    break
                if (
                    self.input_exhausted.is_set()
                    and self.infer_done.is_set()
                    and self.display_q.empty()
                ):
                    break
                try:
                    result = self.display_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if result is None:
                    continue
                frame = result.packet.frame
                started = time.perf_counter()
                try:
                    self._render_frame(result, frame)
                    if self.cfg.display:
                        self._put_latest(
                            self.gui_q, result,
                            lambda old: (self.pool.release(old.packet.frame),
                                         self._inc_dropped("display")),
                        )
                    else:
                        self.pool.release(frame)
                except Exception:
                    LOGGER.exception("Render failed on frame %d", result.packet.index)
                    self.pool.release(frame)
                finally:
                    render_ms = (time.perf_counter() - started) * 1000.0
                    self._update_stats(result, render_ms)
        except Exception:
            LOGGER.exception("Render thread crashed")
            self.stop_event.set()
        finally:
            self.render_done.set()

    def _render_frame(self, result: StageResult, frame: np.ndarray) -> None:
        """Draw overlays only; imshow/waitKey live on the main thread."""
        mode, counting, portal, filter_name = self._state()

        if self.editor.consume_changed():
            self.counter.set_line(self.editor.line)
            self.counter.set_zone(self.editor.zone)

        if not self.cfg.display and not self.cfg.selftest:
            return

        self.stats.quality = self.quality_level
        if counting:
            draw_detections(frame, result.detections, scale=self.ui_scale)
            draw_stats_card(frame, result.snapshot, self.stats, scale=self.ui_scale)
        if portal and self.hands is not None:
            draw_portal_overlay(
                frame, result.gesture.portal, filter_name,
                result.gesture.mask_person, self.galaxy.get(frame.shape[1], frame.shape[0]),
                scale=self.ui_scale,
            )
        self.editor.draw(frame, scale=self.ui_scale)
        draw_status_pill(frame, self.stats, scale=self.ui_scale)
        if self.show_hints:
            draw_hint_bar(frame, HINT_TEXT, scale=self.ui_scale)
        self.panel.draw(frame, self.stats, mode, filter_name, scale=self.ui_scale)
        if self.cfg.selftest and len(self.preview_frames) < 5:
            self.preview_frames.append(frame.copy())

    def _update_stats(self, result: StageResult, render_ms: float) -> None:
        """Refresh FPS/latency counters and optional benchmark samples."""
        now = time.monotonic()
        self._render_times.append(now)
        display_fps = 0.0
        if len(self._render_times) > 1:
            span = self._render_times[-1] - self._render_times[0]
            if span > 0:
                display_fps = (len(self._render_times) - 1) / span

        display_delta = now - self._last_display_ts if self._last_display_ts is not None else 0.0
        capture_delta = (
            result.packet.ts - self._previous_packet_ts
            if getattr(self, "_previous_packet_ts", None) is not None else 0.0
        )
        self._last_display_ts = now
        self._previous_packet_ts = result.packet.ts

        with self._stats_lock:
            self.stats.display_fps = display_fps
            self.stats.capture_fps = self._capture_fps
            self.stats.infer_ms = result.infer_ms
            self.stats.portal_ms = result.portal_ms
            self.stats.render_ms = render_ms
            self.stats.dropped = self.dropped_capture + self.dropped_display
            self.stats.frames += 1
            self.stats.mode = self.mode
            self.stats.filter_name = self.filter_name
            if self.cfg.frames > 0 and self.stats.frames >= self.cfg.frames:
                self.stop_event.set()

        if self.record_snapshots:
            self.snapshots.append(result.snapshot)
        if self.record_samples:
            self.samples["infer"].append(result.infer_ms)
            self.samples["portal"].append(result.portal_ms)
            self.samples["render"].append(render_ms)
            if display_delta > 0:
                self.samples["display"].append(display_delta)
            if capture_delta > 0:
                self.samples["capture"].append(capture_delta)

    # -- input -----------------------------------------------------------
    @staticmethod
    def _map_point(
        x: int, y: int, display_w: int, display_h: int, frame_w: int, frame_h: int
    ) -> tuple[int, int]:
        """Convert resized-window/touch coordinates to frame coordinates."""
        frame_w, frame_h = max(1, frame_w), max(1, frame_h)
        display_w, display_h = max(1, display_w), max(1, display_h)
        return (
            int(min(frame_w - 1, max(0, x * frame_w / display_w))),
            int(min(frame_h - 1, max(0, y * frame_h / display_h))),
        )

    @staticmethod
    def _map_to_window(
        x: int, y: int, region: VideoRegion, frame_w: int, frame_h: int
    ) -> tuple[int, int]:
        """Inverse mapping used by round-trip tests."""
        return map_frame_to_window(x, y, region, frame_w, frame_h)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        """Map window/touch coordinates to frame coordinates, then dispatch."""
        frame_w, frame_h = max(1, self.camera.width), max(1, self.camera.height)
        canvas_w, canvas_h = self._canvas_size
        if canvas_w <= 0 or canvas_h <= 0:
            canvas_w, canvas_h = frame_w, frame_h
        if self._last_region is not None:
            fx, fy = map_window_to_frame(x, y, self._last_region, frame_w, frame_h)
        else:
            fx, fy = self._map_point(x, y, canvas_w, canvas_h, frame_w, frame_h)

        from types import SimpleNamespace

        shape_view = SimpleNamespace(shape=(frame_h, frame_w, 3))
        action = self.panel.on_mouse(event, fx, fy, shape_view, self.ui_scale)
        if action is not None:
            self._handle_action(action)
        else:
            self.editor.on_mouse(event, fx, fy, flags, param)

    def _toggle_fullscreen(self) -> None:
        """Toggle fullscreen from the main thread."""
        self._fullscreen = not self._fullscreen
        try:
            cv2.setWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL,
            )
        except cv2.error as exc:
            LOGGER.warning("Could not toggle fullscreen: %s", exc)
        LOGGER.info("Fullscreen: %s", "ON" if self._fullscreen else "OFF")

    def _handle_action(self, action: str) -> None:
        """Dispatch a click from the side menu (main thread)."""
        if action == "quit":
            LOGGER.info("Quit requested from menu")
            self.stop_event.set()
        elif action.startswith("mode_"):
            with self._state_lock:
                self.mode = action.removeprefix("mode_")
                self.counting_enabled = self.mode in {"counting", "both"}
                self.portal_enabled = self.mode in {"portal", "both"}
            LOGGER.info("Mode: %s", self.mode)
        elif action == "conf_down" or action == "conf_up":
            delta = -0.05 if action.endswith("down") else 0.05
            value = self.detector.set_conf(self.cfg.detector.conf + delta) if self.detector else 0.0
            self.stats.conf = value
            LOGGER.info("Confidence: %.2f", value)
        elif action == "iou_down" or action == "iou_up":
            delta = -0.05 if action.endswith("down") else 0.05
            value = self.detector.set_iou(self.cfg.detector.iou + delta) if self.detector else 0.0
            self.stats.iou = value
            LOGGER.info("IoU: %.2f", value)
        elif action == "draw_line":
            self.editor.arm("line")
        elif action == "draw_zone":
            self.editor.arm("zone")
        elif action == "reset_counts":
            self.counter.reset()
            self.tracker.reset()
        elif action == "pause":
            self.paused = not self.paused
            LOGGER.info("Detection %s", "PAUSED" if self.paused else "RESUMED")
        elif action == "filter_next":
            with self._state_lock:
                self.filter_index = (self.filter_index + 1) % len(FILTER_NAMES)
            LOGGER.info("Filter: %s", self.filter_name)
        elif action == "screenshot":
            self._save_screenshot()
        elif action == "fullscreen":
            self._toggle_fullscreen()
        elif action == "menu":
            self.panel.toggle()

    def _handle_key(self, key: int) -> None:
        """Keyboard controls; all GUI effects run on the calling (main) thread."""
        if key in (255, 0):
            return
        if key == 9:  # Tab
            self.panel.toggle()
            return
        char = chr(key).lower()
        if char == "h":
            self.show_hints = not self.show_hints
            LOGGER.info("Hints %s", "ON" if self.show_hints else "OFF")
        elif char == "q":
            LOGGER.info("Quit requested")
            self.stop_event.set()
        elif char == "m":
            with self._state_lock:
                self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
                self.counting_enabled = self.mode in {"counting", "both"}
                self.portal_enabled = self.mode in {"portal", "both"}
            LOGGER.info("Mode: %s", self.mode)
        elif char == "c":
            with self._state_lock:
                self.counting_enabled = not self.counting_enabled
            LOGGER.info("Counting %s", "ON" if self.counting_enabled else "OFF")
        elif char == "r":
            self.counter.reset()
            self.tracker.reset()
        elif char in ("+", "="):
            value = self.detector.set_conf(self.cfg.detector.conf + 0.05) if self.detector else 0.0
            self.stats.conf = value
            LOGGER.info("Confidence: %.2f", value)
        elif char in ("-", "_"):
            value = self.detector.set_conf(self.cfg.detector.conf - 0.05) if self.detector else 0.0
            self.stats.conf = value
            LOGGER.info("Confidence: %.2f", value)
        elif char in ("[", "{"):
            value = self.detector.set_iou(self.cfg.detector.iou - 0.05) if self.detector else 0.0
            self.stats.iou = value
            LOGGER.info("IoU: %.2f", value)
        elif char in ("]", "}"):
            value = self.detector.set_iou(self.cfg.detector.iou + 0.05) if self.detector else 0.0
            self.stats.iou = value
            LOGGER.info("IoU: %.2f", value)
        elif char == "f":
            with self._state_lock:
                self.filter_index = (self.filter_index + 1) % len(FILTER_NAMES)
            LOGGER.info("Filter: %s", self.filter_name)
        elif char == "l":
            self.editor.arm("line")
        elif char == "z":
            self.editor.arm("zone")
        elif char == "s":
            self._save_screenshot()
        elif char == "x":
            self.editor.line = None
            self.editor.zone = None
            self.counter.set_line(None)
            self.counter.set_zone(None)
            LOGGER.info("Count line and zone cleared")
        elif char == "w":
            self._toggle_fullscreen()

    def _save_screenshot(self) -> None:
        """Write the current frame to the screenshot directory."""
        folder = Path(self.cfg.counting.screenshot_dir).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"retrolens_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        try:
            # The frame is still on screen; grab it back from the window is
            # unreliable, so the caller passes it via _last_frame below.
            frame = getattr(self, "_last_frame", None)
            if frame is not None and cv2.imwrite(str(path), frame):
                LOGGER.info("Screenshot saved: %s", path)
        except cv2.error as exc:
            LOGGER.warning("Could not save screenshot: %s", exc)

    def final_counts(self) -> CountSnapshot:
        """Return the last computed counts (used by validate_video.py)."""
        return self.counter.snapshot
