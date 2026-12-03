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
    velocity: tuple[float, float] = (0.0, 0.0)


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

        # Assign IDs: trust upstream if present, else global min-cost for same class.
        pending = []  # (index, detection)
        assigned: dict[int, int] = {}
        for i, detection in enumerate(detections):
            tid = detection.track_id
            if tid is not None and tid >= 0:
                assigned[i] = tid
                used.add(tid)
            else:
                pending.append((i, detection))

        # Group pending by class for small global assignment
        by_class: dict[int, list[tuple[int, Detection]]] = {}
        for item in pending:
            by_class.setdefault(item[1].class_id, []).append(item)

        for class_id, items in by_class.items():
            candidates = [tid for tid, obj in self._objects.items() if tid not in used and obj.class_id == class_id]
            # cost matrix
            costs = []
            for _, det in items:
                row = []
                cx, cy = det.centroid
                for tid in candidates:
                    obj = self._objects[tid]
                    dt = min(5, max(1, frame_index - obj.last_seen))
                    ox, oy = obj.centroid
                    vx, vy = obj.velocity
                    px, py = ox + vx * dt, oy + vy * dt
                    row.append(math.hypot(cx - px, cy - py))
                costs.append(row)
            # Assignment: Hungarian for small/medium, greedy fallback for large.
            m, n = len(items), len(candidates)
            best_assign = [-1] * m
            if n > 0 and m > 0:
                if m * n <= 400:
                    try:
                        from scipy.optimize import linear_sum_assignment  # type: ignore
                        import numpy as _np
                        cost_mat = _np.array(costs, dtype=float)
                        cost_mat[cost_mat > max_distance] = max_distance + 1e6
                        ri, ci = linear_sum_assignment(cost_mat)
                        for r, c in zip(ri.tolist(), ci.tolist()):
                            if costs[r][c] <= max_distance:
                                best_assign[r] = c
                    except Exception:
                        # greedy fallback
                        used_c = set()
                        for r in range(m):
                            best_c, best_v = -1, float('inf')
                            for c in range(n):
                                if c in used_c: 
                                    continue
                                v = costs[r][c]
                                if v < best_v and v <= max_distance:
                                    best_v, best_c = v, c
                            if best_c >= 0:
                                best_assign[r] = best_c
                                used_c.add(best_c)
                else:
                    used_c = set()
                    pairs = sorted((costs[r][c], r, c) for r in range(m) for c in range(n) if costs[r][c] <= max_distance)
                    seen_r, seen_c = set(), set()
                    for v, r, c in pairs:
                        if r in seen_r or c in seen_c:
                            continue
                        best_assign[r] = c
                        seen_r.add(r); seen_c.add(c)
            for (di, det), ci in zip(items, best_assign):
                if ci >= 0:
                    tid = candidates[ci]
                    assigned[di] = tid
                    used.add(tid)
                else:
                    tid = self._next_id
                    self._next_id += 1
                    assigned[di] = tid
                    used.add(tid)

        for i, detection in enumerate(detections):
            track_id = assigned[i]
            obj = self._objects.get(track_id)
            if obj is None:
                obj = TrackedObject(
                    track_id=track_id,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    centroid=detection.centroid,
                    hits=1,
                    last_seen=frame_index,
                    velocity=(0.0, 0.0),
                )
            else:
                dt = min(5, max(1, frame_index - obj.last_seen))
                px, py = obj.centroid
                cx, cy = detection.centroid
                obj.velocity = ((cx - px) / dt, (cy - py) / dt)
                obj.hits += 1
                obj.last_seen = frame_index
                obj.centroid = detection.centroid
                obj.class_id = detection.class_id
                obj.class_name = detection.class_name

            self._objects[track_id] = obj
            objects.append(obj)

        stale = [tid for tid, obj in self._objects.items() if frame_index - obj.last_seen > self.max_age]
        for tid in stale:
            del self._objects[tid]
        return objects

    def _associate(self, detection: Detection, max_distance: float, used: set[int], frame_index: int) -> int:
        """Nearest same-class predicted centroid, or a brand-new synthetic ID."""
        best_id: int | None = None
        best_dist = max_distance
        cx, cy = detection.centroid
        for tid, obj in self._objects.items():
            if tid in used or obj.class_id != detection.class_id:
                continue
            # Constant-velocity prediction before matching (minimal crossing improvement).
            dt = min(5, max(1, frame_index - obj.last_seen))
            ox, oy = obj.centroid
            vx, vy = getattr(obj, "velocity", (0.0, 0.0))
            px, py = ox + vx * dt, oy + vy * dt
            dist = math.hypot(cx - px, cy - py)
            if dist < best_dist:
                best_dist, best_id = dist, tid
        if best_id is not None:
            return best_id
        new_id = self._next_id
        self._next_id += 1
        return new_id
