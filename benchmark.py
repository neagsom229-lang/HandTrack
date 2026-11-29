"""30-second benchmark: FPS and per-stage latency for capture/infer/render.

Usage::

    python benchmark.py --source 0 --model yolo11n --imgsz 640 --duration 30
    python benchmark.py --source video.mp4 --no-display --duration 30
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from config import AppConfig
from pipeline import Pipeline

LOGGER = logging.getLogger("benchmark")


def _summary(values: list[float]) -> dict[str, float]:
    """Return count/mean/min/p95/max for a list of measurements."""
    if not values:
        return {"n": 0, "mean": 0.0, "min": 0.0, "p95": 0.0, "max": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "min": float(array.min()),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def _fps(values: list[float]) -> dict[str, float]:
    """Convert frame intervals (seconds) into FPS statistics."""
    if not values:
        return {"avg": 0.0, "min": 0.0, "worst_interval_ms": 0.0}
    array = np.asarray(values, dtype=np.float64)
    array = array[array > 0]
    if array.size == 0:
        return {"avg": 0.0, "min": 0.0, "worst_interval_ms": 0.0}
    return {
        "avg": float(1.0 / array.mean()),
        "min": float(1.0 / array.max()),
        "worst_interval_ms": float(array.max() * 1000.0),
    }


def run(argv: Sequence[str] | None = None) -> int:
    """Run the pipeline headless for ``--duration`` seconds and print a report."""
    cfg = AppConfig.from_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if cfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s",
    )
    cfg.display = bool(cfg.show)  # windows distort frame-rate measurements
    if cfg.duration <= 0:
        cfg.duration = 30.0
    LOGGER.info("Benchmarking for %.1f seconds (display=%s)", cfg.duration, cfg.display)

    pipeline = Pipeline(cfg)
    pipeline.record_samples = True
    started = time.monotonic()
    pipeline.run(timeout=cfg.duration)
    elapsed = time.monotonic() - started

    report = {
        "elapsed_s": round(elapsed, 2),
        "source": cfg.camera.source,
        "resolution": f"{pipeline.camera.width}x{pipeline.camera.height}",
        "camera_fps_readback": pipeline.camera.fps,
        "model": cfg.detector.weights_path,
        "imgsz": cfg.detector.imgsz,
        "device": pipeline.detector.device if pipeline.detector else "n/a",
        "frames_rendered": pipeline.stats.frames,
        "dropped_frames": pipeline.dropped_capture + pipeline.dropped_display,
        "capture_fps": _fps(pipeline.samples["capture"]),
        "display_fps": _fps(pipeline.samples["display"]),
        "latency_ms": {
            "inference": _summary(pipeline.samples["infer"]),
            "hand_tracking": _summary(pipeline.samples["portal"]),
            "render": _summary(pipeline.samples["render"]),
        },
    }

    print("\n=== Retrolens benchmark ===")
    print(f"Source        : {report['source']}  ({report['resolution']}, readback {report['camera_fps_readback']:.1f} FPS)")
    print(f"Model/device  : {report['model']} @ imgsz {report['imgsz']} on {report['device']}")
    print(f"Elapsed       : {report['elapsed_s']:.1f}s | frames rendered: {report['frames_rendered']} | dropped: {report['dropped_frames']}")
    print(f"Capture FPS   : avg {report['capture_fps']['avg']:.1f}  min {report['capture_fps']['min']:.1f}")
    print(f"Display FPS   : avg {report['display_fps']['avg']:.1f}  min {report['display_fps']['min']:.1f}")
    print("Latency (ms)  : stage       avg      min      p95      max")
    for name, stat in report["latency_ms"].items():
        print(f"                {name:<14}{stat['mean']:7.2f} {stat['min']:8.2f} {stat['p95']:8.2f} {stat['max']:8.2f}")
    print("============================\n")

    out = Path("benchmark_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Full report written to %s", out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(run())
