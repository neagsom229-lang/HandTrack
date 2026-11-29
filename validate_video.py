"""Validate counting against a manually counted ground-truth JSON file.

Example::

    python validate_video.py --source video.mp4 --gt tests/sample_ground_truth.json \
        --model yolo11s --imgsz 960 --conf 0.5 --min-hits 3

Ground-truth format (see ``tests/sample_ground_truth.json``)::

    {
      "source": "video.mp4",
      "tolerance": 1,
      "classes": {"person": {"in_frame_peak": 3, "total_unique": 4}},
      "line": {"in": 2, "out": 1},
      "zone": {"in": 0, "out": 0}
    }
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from config import AppConfig
from pipeline import Pipeline

LOGGER = logging.getLogger("validate")


def _split_gt_arg(argv: Sequence[str]) -> tuple[list[str], str | None]:
    """Pull ``--gt/--ground-truth`` out before generic arg parsing."""
    args = list(argv)
    for flag in ("--gt", "--ground-truth"):
        if flag in args:
            index = args.index(flag)
            value = args[index + 1] if index + 1 < len(args) else None
            del args[index:index + 2]
            return args, value
        prefixed = f"{flag}="
        for index, item in enumerate(args):
            if item.startswith(prefixed):
                value = item[len(prefixed):]
                del args[index]
                return args, value
    return args, None


def run(argv: Sequence[str] | None = None) -> int:
    """Run the counter headless over a video and compare to ground truth."""
    args, gt_path = _split_gt_arg(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        level=logging.DEBUG if "--verbose" in args or "-v" in args else logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s",
    )
    if not gt_path:
        LOGGER.error("A ground-truth file is required: --gt tests/sample_ground_truth.json")
        return 2

    cfg = AppConfig.from_args(args)
    cfg.display = False
    cfg.mode = "counting"  # no hand tracking during validation
    gt = json.loads(Path(gt_path).expanduser().read_text(encoding="utf-8"))
    tolerance = int(gt.get("tolerance", 0))

    pipeline = Pipeline(cfg)
    pipeline.run()  # camera.eof stops the pipeline when the video ends
    snapshot = pipeline.final_counts()

    checks: list[tuple[str, int, int, bool]] = []
    for class_name, expected in gt.get("classes", {}).items():
        for metric, value in expected.items():
            if metric == "in_frame_peak":
                predicted = snapshot.peak_in_frame.get(class_name, 0)
            elif metric == "total_unique":
                predicted = snapshot.total_unique.get(class_name, 0)
            elif metric == "in_frame":
                predicted = snapshot.in_frame.get(class_name, 0)
            else:
                continue
            checks.append((f"{class_name}.{metric}", predicted, int(value),
                           abs(predicted - int(value)) <= tolerance))
    for stage, key in (("line", "line"), ("zone", "zone")):
        expected = gt.get(stage)
        if not expected:
            continue
        for direction in ("in", "out"):
            predicted = getattr(snapshot, f"{key}_{direction}")
            checks.append((f"{stage}.{direction}", predicted, int(expected[direction]),
                           abs(predicted - int(expected[direction])) <= tolerance))

    print(f"\n=== Counting validation: {cfg.camera.source} vs {gt_path} ===")
    print(f"{'metric':<28} {'predicted':>9} {'expected':>9}  result")
    for name, predicted, expected, ok in checks:
        print(f"{name:<28} {predicted:>9} {expected:>9}  {'PASS' if ok else 'FAIL'}")
    passed = all(ok for _, _, _, ok in checks)
    print(f"Tolerance +/-{tolerance} -> {'ALL CHECKS PASSED' if passed else 'MISMATCH'}\n")

    report = {
        "source": cfg.camera.source,
        "ground_truth": str(gt_path),
        "predicted": snapshot.to_dict(),
        "checks": [
            {"metric": n, "predicted": p, "expected": e, "pass": ok}
            for n, p, e, ok in checks
        ],
        "all_passed": passed,
    }
    Path("validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(run())
