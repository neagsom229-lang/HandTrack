"""Three-stage threaded pipeline: capture -> inference -> render/display.

Each hand-off uses a size-1 queue that drops *old* frames, so the display never
blocks on inference. Frame buffers are recycled through a small pool.
"""

from __future__ import annotations

import logging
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
from hud import HudStats, MouseLineEditor, draw_counting_hud, draw_detections, draw_portal_overlay
from filters import FILTER_NAMES, GalaxyBackground

LOGGER = logging.getLogger(__name__)
WINDOW_NAME = "RETROLENS Pake Python"
MODES = ("counting", "portal", "both")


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
        queue_size = 64 if cfg.camera.is_file else 1
        self.frame_q: queue.Queue[FramePacket | None] = queue.Queue(maxsize=queue_size)
        self.display_q: queue.Queue[StageResult | None] = queue.Queue(maxsize=queue_size)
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

        if self.cfg.display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(WINDOW_NAME, self.editor.on_mouse)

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
        """Start, wait until stop / drained EOF / timeout, then shut down."""
        self.start()
        limit = timeout if timeout is not None else (self.cfg.duration or None)
        deadline = time.monotonic() + limit if limit else None
        try:
            while not (self.done_event.is_set() or self.stop_event.is_set()):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
        except KeyboardInterrupt:
            LOGGER.info("Interrupted by user")
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Signal stop, join threads and release all resources (idempotent)."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self.stop_event.set()
        for thread in self._threads:
            thread.join(timeout=15.0)
            if thread.is_alive():
                LOGGER.warning("Thread %s did not stop in time", thread.name)
        self.camera.release()
        if self.hands is not None:
            self.hands.close()
        if self.detector is not None:
            self.detector.close()
        if self.logger is not None:
            self.logger.close()
        if self.cfg.display:
            cv2.destroyAllWindows()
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
            detections, infer_ms = self.detector.track(packet.frame)
            objects = self.tracker.update(detections, packet.frame.shape, packet.index)
            now_iso = datetime.now().astimezone().isoformat(timespec="milliseconds")
            result.detections = detections
            result.objects = objects
            result.infer_ms = infer_ms
            result.snapshot = self.counter.update(
                objects, packet.index, now_iso, time.monotonic()
            )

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

    def _render_loop(self) -> None:
        """Draw, display and handle keys; never waits for inference."""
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
                except Exception:
                    LOGGER.exception("Render failed on frame %d", result.packet.index)
                finally:
                    render_ms = (time.perf_counter() - started) * 1000.0
                    self._update_stats(result, render_ms)
                    self.pool.release(frame)
        except Exception:
            LOGGER.exception("Render thread crashed")
            self.stop_event.set()
        finally:
            self.done_event.set()

    def _render_frame(self, result: StageResult, frame: np.ndarray) -> None:
        """Draw overlays and process one keyboard event."""
        mode, counting, portal, filter_name = self._state()

        if self.editor.consume_changed():
            self.counter.set_line(self.editor.line)
            self.counter.set_zone(self.editor.zone)

        if not self.cfg.display:
            return

        if counting:
            draw_detections(frame, result.detections)
            draw_counting_hud(frame, result.snapshot, self.stats)
        if portal and self.hands is not None:
            draw_portal_overlay(
                frame, result.gesture.portal, filter_name,
                result.gesture.mask_person, self.galaxy.get(frame.shape[1], frame.shape[0]),
            )
        self.editor.draw(frame)
        cv2.imshow(WINDOW_NAME, frame)
        self._last_frame = frame  # valid until this buffer is returned to the pool
        self._handle_key(cv2.waitKey(1) & 0xFF)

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

        if self.record_samples:
            self.samples["infer"].append(result.infer_ms)
            self.samples["portal"].append(result.portal_ms)
            self.samples["render"].append(render_ms)
            if display_delta > 0:
                self.samples["display"].append(display_delta)
            if capture_delta > 0:
                self.samples["capture"].append(capture_delta)

    # -- input -----------------------------------------------------------
    def _handle_key(self, key: int) -> None:
        """Keyboard: q quit, m mode, c counting, r reset, +/- conf, [/] IoU, s shot."""
        if key == 255 or key == 0:
            return
        char = chr(key).lower()
        if char == "q":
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
