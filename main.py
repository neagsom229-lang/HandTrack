"""Retrolens entry point: counting, portal filters, probing and self-test."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from camera import CameraError, list_cameras
from config import AppConfig
from detector import Detector, DetectorError, maybe_auto_export
from pipeline import Pipeline
from render import fit_letterbox

LOGGER = logging.getLogger("retrolens")

CONTROLS = (
    "Tab menu | H hints | Q quit | M mode | R reset | +/- confidence | [/] IoU | "
    "L line | Z zone | F filter | S screenshot | W fullscreen"
)


def hardware_summary() -> None:
    """One-screen startup summary including a CUDA install hint if needed."""
    LOGGER.info("=== Retrolens hardware summary ===")
    LOGGER.info("Python %s on %s", platform.python_version(), platform.platform())
    torch_version = "not installed"
    cuda = False
    try:
        import torch  # type: ignore

        torch_version = str(torch.__version__)
        cuda = bool(torch.cuda.is_available())
    except Exception:
        pass
    LOGGER.info("torch %s | CUDA available: %s | selected device: %s",
                torch_version, cuda, Detector.auto_device())
    if not cuda:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=3,
            )
            names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.SubprocessError):
            names = []
        if names:
            LOGGER.warning(
                "NVIDIA GPU detected (%s) but torch.cuda is False. Install the CUDA build:\n"
                "  pip install torch==%s torchvision --index-url https://download.pytorch.org/whl/cu124\n"
                "  (use the cu12x wheel matching your driver; continuing on CPU)",
                ", ".join(names[:2]), torch_version,
            )
    LOGGER.info("=================================")


def run_selftest(cfg: AppConfig) -> int:
    """Headless full-pipeline test with rendered PNG output and hard checks."""
    cfg.display = False
    cfg.selftest = True
    cfg.mode = "counting"
    if cfg.frames <= 0:
        cfg.frames = 120
    out = Path("selftest_out")
    out.mkdir(parents=True, exist_ok=True)

    pipeline = Pipeline(cfg)
    pipeline.record_samples = True
    pipeline.run()

    anomalies: list[str] = []
    for index, frame in enumerate(pipeline.preview_frames):
        view = fit_letterbox(frame, 1280, 720)
        cv2_imwrite = __import__("cv2").imwrite
        path = out / f"frame_{index:02d}.png"
        if not cv2_imwrite(str(path), view.canvas):
            anomalies.append(f"could not write {path}")

    for canvas_w, canvas_h in ((1910, 1020), (1920, 1080), (800, 600), (400, 900), (1, 1), (0, 0)):
        frame = pipeline.preview_frames[0] if pipeline.preview_frames else None
        if frame is None:
            anomalies.append("no rendered frame available")
            break
        view = fit_letterbox(frame, canvas_w, canvas_h)
        canvas = view.canvas
        region = view.region
        if canvas.dtype != np_uint8() or canvas.ndim != 3 or canvas.shape[2] != 3:
            anomalies.append(f"invalid canvas for {canvas_w}x{canvas_h}")
        if region.width <= 0 or region.height <= 0:
            anomalies.append(f"empty video region for {canvas_w}x{canvas_h}")
        if canvas_w >= 600 and canvas_h >= 600:
            fraction = region.area_fraction(canvas_w, canvas_h)
            if fraction < 0.70:
                anomalies.append(
                    f"video covers only {fraction:.1%} of {canvas_w}x{canvas_h}"
                )

    samples = pipeline.samples
    inference = samples["infer"]
    display_intervals = samples["display"]
    avg_infer = sum(inference) / len(inference) if inference else 0.0
    avg_display = 1.0 / (sum(display_intervals) / len(display_intervals)) if display_intervals else 0.0
    LOGGER.info("SELFTEST frames=%d dropped=%d", pipeline.stats.frames,
                pipeline.dropped_capture + pipeline.dropped_display)
    LOGGER.info("SELFTEST display_fps=%.1f avg_infer_ms=%.1f avg_portal_ms=%.1f",
                avg_display, avg_infer,
                sum(samples["portal"]) / len(samples["portal"]) if samples["portal"] else 0.0)
    LOGGER.info("SELFTEST counts=%s", json.dumps(pipeline.final_counts().to_dict()))
    if anomalies:
        for item in anomalies:
            LOGGER.error("SELFTEST anomaly: %s", item)
        return 1
    LOGGER.info("SELFTEST PASS — 5 PNGs written to %s", out.resolve())
    return 0


def np_uint8() -> type:
    """Small helper to avoid importing numpy at module import time."""
    import numpy as np

    return np.uint8


def main(argv: Sequence[str] | None = None) -> int:
    """Parse config, optionally export/probe, then run the pipeline."""
    cfg = AppConfig.from_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if cfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s",
    )

    if cfg.list_cameras:
        list_cameras()
        return 0

    hardware_summary()
    if cfg.counting_enabled and not cfg.selftest:
        maybe_auto_export(cfg.detector)

    if cfg.detector.export:
        try:
            detector = Detector(cfg.detector)
            detector.load()
            detector.export(cfg.detector.export)
        except DetectorError as exc:
            LOGGER.error("Export failed: %s", exc)
            return 2
        return 0

    LOGGER.info(CONTROLS)
    if cfg.selftest:
        try:
            return run_selftest(cfg)
        except (CameraError, DetectorError) as exc:
            LOGGER.error("Self-test setup failed: %s", exc)
            return 2

    pipeline: Pipeline | None = None
    status = 0
    try:
        pipeline = Pipeline(cfg)
        pipeline.run()
    except (CameraError, DetectorError) as exc:
        LOGGER.error("%s", exc)
        status = 2
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
    except Exception:
        LOGGER.exception("Unexpected application error")
        status = 1
    finally:
        if pipeline is not None and pipeline._started:
            pipeline.shutdown()

    if pipeline is not None:
        LOGGER.info("Final counts: %s", json.dumps(
            pipeline.final_counts().to_dict(), ensure_ascii=False
        ))
    return status


if __name__ == "__main__":
    sys.exit(main())
