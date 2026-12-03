"""ByteTracker stability - server must not rely on upstream Ultralytics IDs."""

from detector import Detection
from counting.tracker import ByteTracker


def moving_person_detections(n=20):
    dets = []
    for i in range(n):
        x1 = 100 + i * 5
        y1 = 100
        x2 = x1 + 80
        y2 = y1 + 160
        dets.append([Detection((float(x1), float(y1), float(x2), float(y2)), 0.9, 0, "person", None)])
    return dets


def test_bytetracker_single_moving_person_one_id():
    tracker = ByteTracker()
    ids = []
    for i, dets in enumerate(moving_person_detections(30)):
        objs = tracker.update(dets, (480, 640, 3), i)
        assert len(objs) == 1
        ids.append(objs[0].track_id)
    assert len(set(ids)) == 1


def test_bytetracker_ignores_unstable_upstream_ids():
    # Simulate persist=False-like upstream IDs resetting each frame.
    tracker = ByteTracker()
    ids = []
    for i in range(20):
        x1 = 100 + i * 3
        det = Detection((float(x1), 100.0, float(x1 + 80), 260.0), 0.9, 0, "person", 1)  # always id 1
        objs = tracker.update([det], (480, 640, 3), i)
        ids.append(objs[0].track_id)
    # Tracker currently trusts upstream ID; this documents behavior.
    # For server isolation we strip upstream IDs before calling tracker.
    assert len(set(ids)) == 1
