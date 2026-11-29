"""Unit tests for the counting logic (no camera, YOLO or MediaPipe needed)."""

import pytest

from config import CountingConfig
from counting import ByteTracker, CountingEngine, TrackedObject
from detector import Detection


def make_object(track_id: int, name: str = "person", hits: int = 3,
                centroid: tuple[float, float] = (100.0, 100.0)) -> TrackedObject:
    return TrackedObject(track_id=track_id, class_id=0 if name == "person" else 2,
                         class_name=name, centroid=centroid, hits=hits, last_seen=0)


def test_unique_count_requires_min_hits_and_counts_once():
    engine = CountingEngine(CountingConfig(min_hits=3))
    first = engine.update([make_object(1, hits=1)], 0, "t", 0.0)
    assert first.total_unique.get("person", 0) == 0

    confirmed = engine.update([make_object(1, hits=3)], 1, "t", 0.0)
    assert confirmed.total_unique["person"] == 1

    again = engine.update([make_object(1, hits=7)], 2, "t", 0.0)
    assert again.total_unique["person"] == 1


def test_in_frame_is_current_and_peak_is_remembered():
    engine = CountingEngine(CountingConfig(min_hits=1))
    engine.update([make_object(1), make_object(2)], 0, "t", 0.0)
    second = engine.update([make_object(1)], 1, "t", 0.0)
    assert second.in_frame == {"person": 1}
    assert second.peak_in_frame == {"person": 2}
    assert second.total_unique["person"] == 2


def test_line_crossing_increments_in_and_out():
    engine = CountingEngine(CountingConfig(min_hits=1, line=(500, 0, 500, 1000)))
    engine.update([make_object(7, centroid=(400, 500))], 0, "t", 0.0)
    crossed = engine.update([make_object(7, centroid=(600, 500))], 1, "t", 0.0)
    assert crossed.line_in == 1
    back = engine.update([make_object(7, centroid=(400, 500))], 2, "t", 0.0)
    assert back.line_out == 1


def test_zone_enter_and_exit():
    engine = CountingEngine(CountingConfig(min_hits=1, zone=(0, 0, 100, 100)))
    engine.update([make_object(3, centroid=(50, 50))], 0, "t", 0.0)
    assert engine.snapshot.zone_in == 0
    engine.update([make_object(3, centroid=(200, 50))], 1, "t", 0.0)
    assert engine.snapshot.zone_out == 1
    engine.update([make_object(3, centroid=(50, 50))], 2, "t", 0.0)
    assert engine.snapshot.zone_in == 1


def test_empty_detections_do_not_crash_or_clear_totals():
    engine = CountingEngine(CountingConfig(min_hits=1))
    engine.update([make_object(1)], 0, "t", 0.0)
    empty = engine.update([], 1, "t", 0.0)
    assert empty.in_frame == {}
    assert empty.total_unique["person"] == 1


def test_reset_clears_counts_but_keeps_line():
    engine = CountingEngine(CountingConfig(min_hits=1, line=(0, 0, 10, 10)))
    engine.update([make_object(1)], 0, "t", 0.0)
    engine.reset()
    assert engine.snapshot.total_unique == {}
    assert engine.line == (0, 0, 10, 10)


def test_tracker_assigns_stable_synthetic_ids_without_yolo_ids():
    tracker = ByteTracker()
    detection = Detection((0, 0, 10, 10), 0.9, 0, "person", None)
    first = tracker.update([detection], (200, 200), 0)
    second = tracker.update([detection], (200, 200), 1)
    assert first[0].track_id > 0
    assert second[0].track_id == first[0].track_id
    assert second[0].hits == 2


if __name__ == "__main__":
    pytest.main([__file__])
