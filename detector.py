"""YOLO11 detection + built-in ByteTrack tracking.

Inference runs at ``imgsz`` (default 640) via Ultralytics' internal letterbox;
results are returned in *display-frame* coordinates, so boxes line up with the
1080p image.  ``--max-accuracy`` raises the inference size to the native frame
size instead.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from config import DetectorConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """One tracked detection, in display-frame pixel coordinates."""

    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


class DetectorError(RuntimeError):
    """Raised when the detector cannot be loaded or exported."""


class Detector:
    """Ultralytics YOLO11 wrapper with stable IDs and latency measurement."""

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.model: Any | None = None
        self.device = "cpu"
        self.fp16 = False
        self.class_ids: list[int] | None = None
        self.native_imgsz: int | None = None
        self.last_latency_ms = 0.0
        self._lock = threading.Lock()

    # -- setup ---------------------------------------------------------
    @staticmethod
    def auto_device() -> str:
        """Pick CUDA > MPS > CPU without forcing a heavyweight import at startup."""
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
        except Exception as exc:  # pragma: no cover - environment dependent
            LOGGER.debug("Torch device probe failed: %s", exc)
        return "cpu"

    def _resolve_device(self) -> str:
        requested = (self.cfg.device or "auto").lower()
        if requested == "auto":
            device = self.auto_device()
            LOGGER.info("Auto-selected device: %s", device)
            return device

        if requested.startswith("cuda"):
            try:
                import torch  # type: ignore

                if not torch.cuda.is_available():
                    LOGGER.warning(
                        "Requested device '%s' but CUDA is unavailable; falling back to CPU",
                        requested,
                    )
                    return "cpu"
            except Exception as exc:  # pragma: no cover - environment dependent
                LOGGER.warning(
                    "Requested device '%s' but CUDA probe failed (%s); falling back to CPU",
                    requested, exc,
                )
                return "cpu"

        if requested.startswith("mps"):
            try:
                import torch  # type: ignore

                if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                    LOGGER.warning(
                        "Requested device '%s' but MPS is unavailable; falling back to CPU",
                        requested,
                    )
                    return "cpu"
            except Exception as exc:  # pragma: no cover - environment dependent
                LOGGER.warning(
                    "Requested device '%s' but MPS probe failed (%s); falling back to CPU",
                    requested, exc,
                )
                return "cpu"

        return requested

    def _resolve_classes(self, names: dict[int, str]) -> list[int] | None:
        """Turn requested names/ids into class indices known by this model."""
        if self.cfg.classes is None:
            return None
        lookup = {str(name).lower(): idx for idx, name in names.items()}
        resolved: list[int] = []
        for item in self.cfg.classes:
            token = item.strip()
            if token.isdigit():
                idx = int(token)
                if idx in names:
                    resolved.append(idx)
                    continue
            idx = lookup.get(token.lower())
            if idx is None:
                LOGGER.warning("Class %r is not in this model's class list; ignoring", token)
            else:
                resolved.append(idx)
        if not resolved:
            LOGGER.warning("No requested classes matched the model — counting all classes")
            return None
        return sorted(set(resolved))

    def load(self) -> None:
        """Load the model (call once, before the inference thread starts)."""
        if self.model is not None:
            return
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise DetectorError(
                "Ultralytics is required for counting mode: pip install ultralytics"
            ) from exc

        self.device = self._resolve_device()
        fp16_requested = self.cfg.fp16
        self.fp16 = bool(fp16_requested) if fp16_requested is not None else self.device.startswith("cuda")
        if self.device == "cpu" and self.fp16:
            LOGGER.warning("FP16 is not supported on CPU — disabling")
            self.fp16 = False
        if self.device.startswith("mps") and self.fp16:
            LOGGER.warning("FP16 on MPS is unreliable — disabling")
            self.fp16 = False

        LOGGER.info(
            "Loading %s on %s (imgsz=%d, conf=%.2f, iou=%.2f, fp16=%s)",
            self.cfg.weights_path, self.device, self.cfg.imgsz,
            self.cfg.conf, self.cfg.iou, self.fp16,
        )
        try:
            self.model = YOLO(self.cfg.weights_path)
            try:
                self.model.to(self.device)
            except Exception as exc:  # some exported wrappers have no .to()
                LOGGER.debug("Model has no device switch (%s); using its own default", exc)
            try:
                names = dict(self.model.names)
            except Exception:
                names = {}
            self.class_ids = self._resolve_classes(names)
        except Exception as exc:
            raise DetectorError(f"Could not load YOLO model {self.cfg.weights_path!r}: {exc}") from exc

        if self.class_ids is not None:
            LOGGER.info(
                "Counting classes: %s",
                ", ".join(f"{names[i]}({i})" for i in self.class_ids if i in names),
            )

    # -- live settings --------------------------------------------------
    def set_conf(self, value: float) -> float:
        """Clamp and update the confidence threshold from the keyboard."""
        with self._lock:
            self.cfg.conf = float(np.clip(value, 0.01, 0.99))
            return self.cfg.conf

    def set_iou(self, value: float) -> float:
        """Clamp and update the IoU threshold from the keyboard."""
        with self._lock:
            self.cfg.iou = float(np.clip(value, 0.01, 0.99))
            return self.cfg.iou

    # -- inference ------------------------------------------------------
    def track(
        self,
        frame: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        persist: bool = True,
    ) -> tuple[list[Detection], float]:
        """Detect+track one frame; returns (detections, latency_ms).

        Per-call conf/iou/imgsz overrides do not mutate shared config, so
        server sessions can be isolated. ``persist=False`` avoids sharing
        Ultralytics tracker state across sessions.
        """
        if self.model is None:
            return [], 0.0
        with self._lock:
            cfg_conf, cfg_iou, cfg_imgsz = self.cfg.conf, self.cfg.iou, self.cfg.imgsz
            max_accuracy = self.cfg.max_accuracy

        call_conf = float(np.clip(cfg_conf if conf is None else conf, 0.01, 0.99))
        call_iou = float(np.clip(cfg_iou if iou is None else iou, 0.01, 0.99))
        if imgsz is not None:
            call_imgsz = max(32, int(imgsz))
        elif max_accuracy:
            if self.native_imgsz is None:
                h, w = frame.shape[:2]
                self.native_imgsz = int(math.ceil(max(h, w) / 32.0) * 32)
            call_imgsz = self.native_imgsz
        else:
            call_imgsz = int(cfg_imgsz)

        started = time.perf_counter()
        detections: list[Detection] = []
        try:
            results = self.model.track(
                frame,
                imgsz=call_imgsz,
                conf=call_conf,
                iou=call_iou,
                classes=self.class_ids,
                device=self.device,
                quantize=16 if self.fp16 else None,  # FP16 on CUDA (8.4+ API)
                tracker=self.cfg.tracker,
                persist=persist,
                verbose=False,
            )
            for result in results:
                boxes = getattr(result, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy = np.asarray(boxes.xyxy.cpu(), dtype=np.float32)
                confs = np.asarray(boxes.conf.cpu(), dtype=np.float32)
                clss = np.asarray(boxes.cls.cpu(), dtype=np.int32)
                ids_raw = boxes.id
                ids = (
                    np.asarray(ids_raw.cpu(), dtype=np.int64)
                    if ids_raw is not None
                    else np.full(len(xyxy), -1, dtype=np.int64)
                )
                names = result.names if hasattr(result, "names") else {}
                for i in range(len(xyxy)):
                    cls_id = int(clss[i])
                    track_id = int(ids[i]) if ids_raw is not None else None
                    detections.append(
                        Detection(
                            xyxy=tuple(float(v) for v in xyxy[i]),
                            confidence=float(confs[i]),
                            class_id=cls_id,
                            class_name=str(names.get(cls_id, cls_id)),
                            track_id=track_id,
                        )
                    )
        except Exception as exc:  # keep the pipeline alive on a bad frame
            LOGGER.exception("YOLO inference failed on a frame: %s", exc)
        self.last_latency_ms = (time.perf_counter() - started) * 1000.0
        return detections, self.last_latency_ms

    # -- export ---------------------------------------------------------
    def export(self, fmt: str) -> Path:
        """Export to ONNX / TensorRT / OpenVINO and return the output path."""
        self.load()
        assert self.model is not None
        use_half = self.fp16 and fmt in {"onnx", "tensorrt"} and self.device.startswith("cuda")
        LOGGER.info("Exporting %s to %s (imgsz=%d, half=%s)", self.cfg.weights_path, fmt, self.cfg.imgsz, use_half)
        try:
            path = self.model.export(
                format=fmt,
                imgsz=self.cfg.imgsz,
                quantize=16 if use_half else None,
                device=self.device,
            )
        except Exception as exc:
            raise DetectorError(
                f"Export to {fmt} failed: {exc}. "
                "TensorRT needs a CUDA GPU + compatible driver; "
                "OpenVINO needs `pip install openvino nncf`."
            ) from exc
        out = Path(str(path))
        LOGGER.info("Exported model: %s", out)
        return out

    def close(self) -> None:
        """Release model resources (best effort)."""
        self.model = None


def maybe_auto_export(cfg: DetectorConfig) -> None:
    """Benchmark ONNX vs PyTorch on CPU once, cache the winner in ``models/``.

    This is a no-op when the optional ONNX extras are not installed, on GPU,
    or when ``--no-auto-export`` is set. Failures never stop the app.
    """
    if cfg.no_auto_export or cfg.export:
        return
    if cfg.device.lower() not in {"auto", "cpu"}:
        return
    import importlib.util

    if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("onnx") is None:
        LOGGER.info("Auto-export skipped (optional extras missing: pip install onnx onnxruntime)")
        return

    cache_dir = Path("models")
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / "auto_export.json"
    try:
        if marker.is_file():
            data = json.loads(marker.read_text(encoding="utf-8"))
            winner = Path(str(data.get("path", "")))
            if data.get("winner") == "onnx" and winner.is_file():
                cfg.weights = str(winner)
                LOGGER.info("Using cached ONNX model: %s", winner)
                return
        temp = Detector(replace(cfg, export=None, no_auto_export=True))
        temp.load()
        if temp.device != "cpu" or temp.model is None:
            temp.close()
            return
        dummy = np.zeros((cfg.imgsz, cfg.imgsz, 3), dtype=np.uint8)

        def bench(model: Detector) -> float:
            for _ in range(2):
                model.model(dummy, imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou, verbose=False)
            started = time.perf_counter()
            for _ in range(5):
                model.model(dummy, imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou, verbose=False)
            return (time.perf_counter() - started) / 5.0 * 1000.0

        torch_ms = bench(temp)
        path = temp.model.export(format="onnx", imgsz=cfg.imgsz, device="cpu")
        onnx_cfg = replace(cfg, weights=str(path), export=None, no_auto_export=True)
        onnx_det = Detector(onnx_cfg)
        onnx_det.load()
        onnx_ms = bench(onnx_det)
        best = "onnx" if onnx_ms < torch_ms * 0.9 else "pytorch"
        marker.write_text(json.dumps({
            "winner": best, "path": str(path),
            "torch_ms": round(torch_ms, 2), "onnx_ms": round(onnx_ms, 2),
        }, indent=2), encoding="utf-8")
        LOGGER.info("Auto-export benchmark: torch %.1f ms vs ONNX %.1f ms -> %s",
                    torch_ms, onnx_ms, best)
        if best == "onnx":
            cfg.weights = str(path)
        onnx_det.close()
        temp.close()
    except Exception as exc:
        LOGGER.warning("Auto-export skipped after error: %s", exc)
