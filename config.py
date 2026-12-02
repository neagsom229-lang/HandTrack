"""Configuration dataclasses and command-line parsing for Retrolens.

All user-tunable settings live here.  The dataclasses are intentionally plain
(with no heavy third-party imports) so they can be used by the benchmark, the
video validator and the unit tests without loading PyTorch or MediaPipe.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

Rect = tuple[int, int, int, int]
Line = tuple[int, int, int, int]

DEFAULT_FILTERS = (
    "MONO", "DUAL-TONE", "PIXELATE", "INVERT", "SEPIA", "BLUR",
    "THERMAL", "SKETCH", "GLITCH", "NEON", "GALAXY",
)


def parse_rect(value: str | None) -> Rect | None:
    """Parse ``"x1,y1,x2,y2"`` into a tuple of ints (or ``None``)."""
    if not value:
        return None
    parts = value.replace(" ", "").split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected 4 comma-separated numbers, got: {value!r}")
    try:
        return tuple(int(float(p)) for p in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid rectangle/line: {value!r}") from exc


def parse_window_size(value: str | None) -> tuple[int, int] | None:
    """Parse ``"WxH"`` (or ``"W,H"``) into ``(width, height)``."""
    if not value:
        return None
    parts = value.lower().replace("x", ",").replace(" ", "").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WxH, got: {value!r}")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid window size: {value!r}") from exc
    if width < 160 or height < 120:
        raise argparse.ArgumentTypeError("Window must be at least 160x120")
    return width, height


def parse_classes(value: str) -> tuple[str, ...] | None:
    """Return requested class names/ids, or ``None`` meaning *all classes*."""
    if not value or value.strip().lower() in {"all", "*", "none"}:
        return None
    classes = tuple(p.strip() for p in value.split(",") if p.strip())
    return classes or None


@dataclass
class CameraConfig:
    """Camera source and capture settings."""

    source: str = "0"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    fourcc: str = "MJPG"
    buffer_size: int = 1
    reprobe: bool = False
    max_reconnect_wait: float = 2.0
    max_failures: int = 12

    @property
    def is_file(self) -> bool:
        """True when *source* is a video file rather than a camera index."""
        return not self.source.strip().lstrip("-").isdigit()


@dataclass
class DetectorConfig:
    """YOLO11 inference settings."""

    model: str = "yolo11n"
    weights: str | None = None
    imgsz: int = 480
    frame_skip: int = 2  # run the detector every Nth frame (1 = every frame)
    conf: float = 0.50
    iou: float = 0.50
    classes: tuple[str, ...] | None = field(default_factory=lambda: parse_classes("person,car,bottle,cup,chair"))
    device: str = "auto"
    fp16: bool | None = None  # None = enable automatically on CUDA
    max_accuracy: bool = False
    tracker: str = "bytetrack.yaml"
    export: str | None = None
    no_auto_export: bool = False

    @property
    def weights_path(self) -> str:
        """Model file passed to Ultralytics (auto-downloaded if missing)."""
        return self.weights or f"{self.model}.pt"


@dataclass
class CountingConfig:
    """Counting behaviour, virtual line/zone and logging."""

    min_hits: int = 3
    line: Line | None = None
    zone: Rect | None = None
    log_path: str | None = None
    log_format: str = "csv"
    log_interval: int = 1
    screenshot_dir: str = "screenshots"


@dataclass
class PortalConfig:
    """MediaPipe hand/gesture and segmentation settings."""

    hand_model: str = "hand_landmarker.task"
    seg_model: str = "selfie_segmenter.tflite"
    seg_imgsz: int = 256
    min_confidence: float = 0.7


@dataclass
class AppConfig:
    """Top-level application configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    portal: PortalConfig = field(default_factory=PortalConfig)
    mode: str = "both"  # counting | portal | both
    display: bool = True
    window_size: tuple[int, int] | None = None  # explicit WxH; None = auto-fit
    window_scale: float = 0.85  # fraction of usable screen when auto-fitting
    fullscreen: bool = False
    show_hints: bool = True
    selftest: bool = False
    frames: int = 0
    no_auto_export: bool = False
    list_cameras: bool = False
    duration: float = 0.0  # >0 stops automatically (used by benchmark.py)
    show: bool = False  # benchmark.py: force a window even while benchmarking
    verbose: bool = False

    @property
    def counting_enabled(self) -> bool:
        return self.mode in {"counting", "both"}

    @property
    def portal_enabled(self) -> bool:
        return self.mode in {"portal", "both"}

    @staticmethod
    def from_args(argv: Sequence[str] | None = None) -> "AppConfig":
        """Build a config from command-line arguments."""
        p = argparse.ArgumentParser(
            description="Retrolens: real-time YOLO11 object/person counting + MediaPipe hand portal filters.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        src = p.add_mutually_exclusive_group()
        src.add_argument("--camera", type=int, default=None, help="webcam index (alias for --source)")
        src.add_argument("--source", default=None, help="webcam index or video file (e.g. video.mp4)")
        p.add_argument("--width", type=int, default=1920, help="requested capture width")
        p.add_argument("--height", type=int, default=1080, help="requested capture height")
        p.add_argument("--fps", type=int, default=30, help="requested capture FPS (30 or 60 typical)")
        p.add_argument("--fourcc", default="MJPG", help="capture codec fourcc")

        p.add_argument("--model", default="yolo11n", choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"],
                       help="YOLO11 model size (n/s/m recommended)")
        p.add_argument("--weights", default=None, help="custom .pt / exported model path (overrides --model)")
        p.add_argument("--engine", default=None, help="alias for --weights (exported ONNX/TensorRT/OpenVINO model)")
        p.add_argument("--imgsz", type=int, default=480, help="inference resolution; boxes are mapped to the display frame")
        p.add_argument("--frame-skip", type=int, default=2,
                       help="run the detector every Nth frame (1 = every frame)")
        p.add_argument("--conf", type=float, default=0.50, help="confidence threshold (live adjustable with +/-)")
        p.add_argument("--iou", type=float, default=0.50, help="IoU/NMS threshold (live adjustable with [/])")
        p.add_argument("--classes", default="person,car,bottle,cup,chair",
                       help='comma-separated class names/ids, or "all"')
        p.add_argument("--device", default="auto", help="auto|cuda|cuda:0|mps|cpu")
        fp16 = p.add_mutually_exclusive_group()
        fp16.add_argument("--fp16", dest="fp16", action="store_true", default=None, help="force FP16 on GPU")
        fp16.add_argument("--no-fp16", dest="fp16", action="store_false", default=None,
                          help="disable FP16")
        p.add_argument("--max-accuracy", action="store_true",
                       help="run the detector at native frame resolution instead of --imgsz")
        p.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config (ByteTrack by default)")

        p.add_argument("--mode", default="both", choices=["counting", "portal", "both"],
                       help="which feature set to run")
        p.add_argument("--min-hits", type=int, default=3, help="min detections before a track ID counts as unique")
        p.add_argument("--line", default=None, help='virtual count line "x1,y1,x2,y2" (also mouse-drawable)')
        p.add_argument("--zone", default=None, help='virtual count zone "x1,y1,x2,y2" (also mouse-drawable)')
        p.add_argument("--log", dest="log_path", default=None, help="write counts to CSV/JSONL")
        p.add_argument("--log-format", choices=["csv", "json"], default="csv")
        p.add_argument("--log-interval", type=int, default=1, help="log every N processed frames")
        p.add_argument("--screenshot-dir", default="screenshots")

        p.add_argument("--hand-model", default="hand_landmarker.task")
        p.add_argument("--seg-model", default="selfie_segmenter.tflite")
        p.add_argument("--seg-imgsz", type=int, default=256, help="reduced segmenter input (mask is upscaled)")

        p.add_argument("--export", choices=["onnx", "tensorrt", "openvino"], default=None,
                       help="export the model then exit")
        p.add_argument("--no-display", action="store_true", help="headless (no window; ideal for video/benchmark)")
        p.add_argument("--window-size", default=None, help='display window "WxH" (default: auto-fit screen)')
        p.add_argument("--window-scale", type=float, default=0.85,
                       help="fraction of usable screen for auto-fit window")
        p.add_argument("--fullscreen", action="store_true", help="start in fullscreen (toggle with w)")
        p.add_argument("--no-hints", action="store_true", help="hide the bottom hint bar at startup")
        p.add_argument("--selftest", action="store_true",
                       help="headless full-pipeline self-test, writes selftest_out/ PNGs")
        p.add_argument("--frames", type=int, default=0, help="stop after N frames (used by --selftest)")
        p.add_argument("--no-auto-export", action="store_true",
                       help="disable first-run ONNX/OpenVINO benchmarking")
        p.add_argument("--reprobe", action="store_true", help="ignore the cached camera profile")
        p.add_argument("--list-cameras", action="store_true", help="enumerate cameras and exit")
        p.add_argument("--duration", type=float, default=0.0, help="auto-stop after N seconds (0 = run forever)")
        p.add_argument("--show", action="store_true", help="force a display window (benchmark.py)")
        p.add_argument("-v", "--verbose", action="store_true")
        args = p.parse_args(argv)

        source = args.source if args.source is not None else str(
            args.camera if args.camera is not None else 0
        )
        weights = args.weights or args.engine
        return AppConfig(
            camera=CameraConfig(
                source=source,
                width=args.width,
                height=args.height,
                fps=args.fps,
                fourcc=args.fourcc,
                reprobe=args.reprobe,
            ),
            detector=DetectorConfig(
                model=args.model,
                weights=weights,
                imgsz=args.imgsz,
                frame_skip=max(1, args.frame_skip),
                conf=args.conf,
                iou=args.iou,
                classes=parse_classes(args.classes),
                device=args.device,
                fp16=args.fp16,
                max_accuracy=args.max_accuracy,
                tracker=args.tracker,
                export=args.export,
                no_auto_export=args.no_auto_export,
            ),
            counting=CountingConfig(
                min_hits=args.min_hits,
                line=parse_rect(args.line),
                zone=parse_rect(args.zone),
                log_path=args.log_path,
                log_format=args.log_format,
                log_interval=max(1, args.log_interval),
                screenshot_dir=args.screenshot_dir,
            ),
            portal=PortalConfig(
                hand_model=args.hand_model,
                seg_model=args.seg_model,
                seg_imgsz=args.seg_imgsz,
            ),
            mode=args.mode,
            display=not args.no_display and not args.export,
            window_size=parse_window_size(args.window_size),
            window_scale=min(1.0, max(0.2, args.window_scale)),
            fullscreen=args.fullscreen,
            show_hints=not args.no_hints,
            selftest=args.selftest,
            frames=max(0, args.frames),
            no_auto_export=args.no_auto_export,
            list_cameras=args.list_cameras,
            duration=max(0.0, args.duration),
            show=args.show,
            verbose=args.verbose,
        )


def resolve_asset(name: str) -> Path:
    """Find a model asset next to the current directory or next to this file."""
    candidate = Path(name).expanduser()
    if candidate.is_file():
        return candidate
    sibling = Path(__file__).resolve().parent / name
    return sibling
