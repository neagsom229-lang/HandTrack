"""Retrolens entry point: real-time object/person counting + hand portal filters.

Run ``python main.py --help`` for all options.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Sequence

from camera import CameraError
from config import AppConfig
from detector import Detector, DetectorError
from pipeline import Pipeline

LOGGER = logging.getLogger("retrolens")

CONTROLS = (
    "Controls: q quit | m cycle mode | c toggle counting | r reset counts | "
    "+/- confidence | [/] IoU | f next filter | s screenshot | l line | z zone"
)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse config, optionally export, then run the threaded pipeline."""
    cfg = AppConfig.from_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if cfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s",
    )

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
