"""Track-ID hygiene layer.

Ultralytics already supplies ByteTrack IDs.  This adapter keeps per-ID hit
counts, drops stale tracks, and gives exported (ID-less) models a simple
nearest-centroid identity so counting still works.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from detector import Detection


@dataclass
class TrackedObject:
    """A stable object used by the counter."""

    track_id: int
    class_id: int
    class_name: str
    centroid: tuple[float, float]
    hits: int = 1
    last_seen: int = 0


class ByteTracker:
    """Small state machine around YOLO's ByteTrack output.

    Args:
        match_ratio: max association distance as a fraction of frame diagonal.
        max_age: remove a track after this many frames without a detection.
    """

    def __init__(self, match_ratio: float = 0.15, max_age: int = 30) -> None:
        self.match_ratio = match_ratio
        self.max_age = max_age
        self._objects: dict[int, TrackedObject] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Forget all tracks (their IDs and hit counts)."""
        self._objects.clear()

    def update(
        self,
        detections: list[Detection],
        frame_shape: tuple[int, ...],
        frame_index: int,
    ) -> list[TrackedObject]:
        """Associate detections to tracks and return this frame's objects."""
        height, width = frame_shape[:2]
        diagonal = max(1.0, math.hypot(width, height))
        max_distance = max(30.0, diagonal * self.match_ratio)
        used: set[int] = set()
        objects: list[TrackedObject] = []

        for detection in detections:
            track_id = detection.track_id
            if track_id is None or track_id < 0:
                track_id = self._associate(detection, max_distance, used)

            obj = self._objects.get(track_id)
            if obj is None:
                obj = TrackedObject(
                    track_id=track_id,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    centroid=detection.centroid,
                    hits=1,
                    last_seen=frame_index,
                )
            else:
                obj.hits += 1
                obj.last_seen = frame_index
                obj.centroid = detection.centroid
                obj.class_id = detection.class_id
                obj.class_name = detection.class_name

            self._objects[track_id] = obj
            used.add(track_id)
            objects.append(obj)

        stale = [tid for tid, obj in self._objects.items() if frame_index - obj.last_seen > self.max_age]
        for tid in stale:
            del self._objects[tid]
        return objects

    def _associate(self, detection: Detection, max_distance: float, used: set[int]) -> int:
        """Nearest same-class centroid, or a brand-new synthetic ID."""
        best_id: int | None = None
        best_dist = max_distance
        cx, cy = detection.centroid
        for tid, obj in self._objects.items():
            if tid in used or obj.class_id != detection.class_id:
                continue
            ox, oy = obj.centroid
            dist = math.hypot(cx - ox, cy - oy)
            if dist < best_dist:
                best_dist, best_id = dist, tid
        if best_id is not None:
            return best_id
        new_id = self._next_id
        self._next_id += 1
        return new_id
