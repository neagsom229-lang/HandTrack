"""In-frame counts, total-unique counts (by track ID), and line/zone counting."""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import CountingConfig, Line, Rect
from counting.tracker import TrackedObject

LOGGER = logging.getLogger(__name__)


@dataclass
class CountSnapshot:
    """Immutable-ish view of the counters, ready for the HUD or a log row."""

    in_frame: dict[str, int] = field(default_factory=dict)
    total_unique: dict[str, int] = field(default_factory=dict)
    peak_in_frame: dict[str, int] = field(default_factory=dict)
    person_now: int = 0
    person_total: int = 0
    line_in: int = 0
    line_out: int = 0
    zone_in: int = 0
    zone_out: int = 0
    active_tracks: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "in_frame": dict(self.in_frame),
            "total_unique": dict(self.total_unique),
            "peak_in_frame": dict(self.peak_in_frame),
            "person_now": self.person_now,
            "person_total": self.person_total,
            "line_in": self.line_in,
            "line_out": self.line_out,
            "zone_in": self.zone_in,
            "zone_out": self.zone_out,
            "active_tracks": self.active_tracks,
        }


class CountingEngine:
    """Stateful counting engine driven by one frame's tracked objects."""

    def __init__(self, cfg: CountingConfig) -> None:
        self.cfg = cfg
        self.line: Line | None = cfg.line
        self.zone: Rect | None = cfg.zone
        self.logger: CountLogger | None = None
        self.snapshot = CountSnapshot()
        self.confirmed_ids: set[int] = set()
        self.peak_in_frame: dict[str, int] = {}
        self._hits: dict[int, int] = {}
        self._prev_side: dict[int, int] = {}
        self._prev_inside: dict[int, bool] = {}
        self._last_point: dict[int, tuple[float, float]] = {}

    # -- configuration --------------------------------------------------
    def set_line(self, line: Line | None) -> None:
        """Set/replace/clear the virtual count line (mouse editable)."""
        self.line = line
        self._prev_side.clear()
        LOGGER.info("Count line: %s", line)

    def set_zone(self, zone) -> None:
        """Set/replace/clear the virtual count zone (rect or polygon points)."""
        if zone is None:
            self.zone = None
        elif isinstance(zone, (list, tuple)) and zone and isinstance(zone[0], (list, tuple)) and len(zone[0]) == 2:
            self.zone = [(int(x), int(y)) for x, y in zone]
        else:
            # rect (x1,y1,x2,y2)
            x1, y1, x2, y2 = [int(v) for v in zone]
            left, right = min(x1, x2), max(x1, x2)
            top, bottom = min(y1, y2), max(y1, y2)
            self.zone = [(left, top), (right, top), (right, bottom), (left, bottom)]
        self._prev_inside.clear()
        LOGGER.info("Count zone: %s", self.zone)

    def reset(self) -> None:
        """Reset all counters and unique-ID memory; keep line/zone geometry."""
        self.confirmed_ids.clear()
        self.peak_in_frame.clear()
        self._hits.clear()
        self._prev_side.clear()
        self._prev_inside.clear()
        self._last_point.clear()
        self.snapshot = CountSnapshot()
        LOGGER.info("Counts reset")

    def enable_log(self, logger: CountLogger | None) -> None:
        """Attach an optional CSV/JSONL logger."""
        self.logger = logger

    # -- main update ----------------------------------------------------
    def update(
        self,
        objects: list[TrackedObject],
        frame_index: int,
        timestamp: str,
        monotonic_s: float,
    ) -> CountSnapshot:
        """Consume one frame's objects and return the refreshed counts."""
        in_frame: dict[str, int] = defaultdict(int)
        totals: dict[str, int] = defaultdict(int)

        line_in = self.snapshot.line_in
        line_out = self.snapshot.line_out
        zone_in = self.snapshot.zone_in
        zone_out = self.snapshot.zone_out

        for obj in objects:
            in_frame[obj.class_name] += 1
            self._hits[obj.track_id] = obj.hits
            if obj.hits >= self.cfg.min_hits and obj.track_id not in self.confirmed_ids:
                self.confirmed_ids.add(obj.track_id)
                totals[obj.class_name] += 1

            if self.line is not None:
                side = self._side(obj.centroid)
                previous = self._prev_side.get(obj.track_id)
                if (
                    previous is not None
                    and side != 0
                    and previous != 0
                    and side != previous
                    and self._crossed_segment(self._last_point.get(obj.track_id), obj.centroid)
                ):
                    # IN = crossing from the right side of the directed line
                    # (first click -> second click) to its left side.
                    if previous > 0 > side:
                        line_in += 1
                    else:
                        line_out += 1
                self._prev_side[obj.track_id] = side
                self._last_point[obj.track_id] = obj.centroid

            if self.zone is not None:
                inside = self._inside_zone(obj.centroid)
                was_inside = self._prev_inside.get(obj.track_id)
                if was_inside is not None and inside != was_inside:
                    if inside:
                        zone_in += 1
                    else:
                        zone_out += 1
                self._prev_inside[obj.track_id] = inside

        # Totals are cumulative: keep previously counted classes in the view.
        for name, count in self.snapshot.total_unique.items():
            totals[name] += count
        for name, count in in_frame.items():
            if count > self.peak_in_frame.get(name, 0):
                self.peak_in_frame[name] = count

        self.snapshot = CountSnapshot(
            in_frame=dict(in_frame),
            total_unique=dict(totals),
            peak_in_frame=dict(self.peak_in_frame),
            person_now=in_frame.get("person", 0),
            person_total=totals.get("person", 0),
            line_in=line_in,
            line_out=line_out,
            zone_in=zone_in,
            zone_out=zone_out,
            active_tracks=len(objects),
        )

        if self.logger is not None and frame_index % self.cfg.log_interval == 0:
            self.logger.log(self.snapshot, frame_index, timestamp, monotonic_s)
        return self.snapshot

    # -- geometry helpers ----------------------------------------------
    def _side(self, point: tuple[float, float]) -> int:
        """Sign of the cross product: which side of the line a point lies on."""
        if self.line is None:
            return 0
        x1, y1, x2, y2 = self.line
        px, py = point
        value = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        return 1 if value > 0 else (-1 if value < 0 else 0)

    @staticmethod
    def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    def _crossed_segment(
        self, previous: tuple[float, float] | None, current: tuple[float, float]
    ) -> bool:
        """Require the centroid segment to actually intersect the finite line."""
        if self.line is None or previous is None:
            return False  # first sighting never counts a crossing
        x1, y1, x2, y2 = self.line
        a, b = (float(x1), float(y1)), (float(x2), float(y2))
        return self._ccw(previous, a, b) != self._ccw(current, a, b) and self._ccw(
            previous, current, a
        ) != self._ccw(previous, current, b)

    def _inside_zone(self, point: tuple[float, float]) -> bool:
        if self.zone is None:
            return False
        px, py = point
        zone = self.zone
        # Rect tuple (x1,y1,x2,y2)
        if isinstance(zone, tuple) and len(zone) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, (list, tuple)) for v in zone):
            x1, y1, x2, y2 = zone
            left, right = min(x1, x2), max(x1, x2)
            top, bottom = min(y1, y2), max(y1, y2)
            return left <= px <= right and top <= py <= bottom
        # Polygon list of (x,y)
        pts = list(zone)
        inside = False
        n = len(pts)
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
                inside = not inside
            j = i
        return inside


class CountLogger:
    """Append-one-row-per-interval CSV or JSONL count log."""

    HEADER = [
        "timestamp", "monotonic_s", "frame", "person_now", "person_total",
        "line_in", "line_out", "zone_in", "zone_out", "active_tracks", "counts_json",
    ]

    def __init__(self, path: str | Path, fmt: str = "csv") -> None:
        self.path = Path(path).expanduser()
        self.fmt = fmt.lower()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8", newline="")
        if self.fmt == "csv" and self.path.stat().st_size == 0:
            csv.writer(self._file).writerow(self.HEADER)
        LOGGER.info("Logging counts to %s (%s)", self.path, self.fmt)

    def log(
        self,
        snapshot: CountSnapshot,
        frame_index: int,
        timestamp: str,
        monotonic_s: float,
    ) -> None:
        """Write one row."""
        if self._file is None:
            return
        if self.fmt == "json":
            row = {
                "timestamp": timestamp,
                "monotonic_s": round(monotonic_s, 3),
                "frame": frame_index,
                **snapshot.to_dict(),
            }
            self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            csv.writer(self._file).writerow([
                timestamp,
                f"{monotonic_s:.3f}",
                frame_index,
                snapshot.person_now,
                snapshot.person_total,
                snapshot.line_in,
                snapshot.line_out,
                snapshot.zone_in,
                snapshot.zone_out,
                snapshot.active_tracks,
                json.dumps(snapshot.to_dict(), ensure_ascii=False),
            ])

    def close(self) -> None:
        """Flush and close the log file (safe to call more than once)."""
        if self._file is None:
            return
        handle, self._file = self._file, None
        try:
            handle.flush()
            handle.close()
        except (OSError, ValueError):  # pragma: no cover
            pass
