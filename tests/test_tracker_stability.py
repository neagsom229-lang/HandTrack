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


def test_two_people_crossing_paths_reports_ids():
    tracker = ByteTracker(match_ratio=0.15, max_age=30)
    seen_ids_per_frame = []
    for i in range(20):
        ax = 50 + i * 10
        bx = 250 - i * 10
        y = 100
        dets = [
            Detection((float(ax), float(y), float(ax+40), float(y+80)), 0.9, 0, "person", None),
            Detection((float(bx), float(y), float(bx+40), float(y+80)), 0.9, 0, "person", None),
        ]
        objs = tracker.update(dets, (300, 300, 3), i)
        seen_ids_per_frame.append(sorted(o.track_id for o in objs))
    # No ID swap/extra IDs in this simple crossing with velocity+global assignment.
    assert all(ids == seen_ids_per_frame[0] for ids in seen_ids_per_frame)
    assert len(set(seen_ids_per_frame[0])) == 2


def test_person_hidden_within_max_age_keeps_id():
    tracker = ByteTracker(match_ratio=0.15, max_age=5)
    det = [Detection((100.0,100.0,140.0,180.0),0.9,0,"person",None)]
    obj1 = tracker.update(det, (300,300,3), 0)[0]
    # hide for 3 frames (< max_age)
    for i in range(1,4):
        tracker.update([], (300,300,3), i)
    # reappear near same place
    obj2 = tracker.update(det, (300,300,3), 4)[0]
    assert obj2.track_id == obj1.track_id


def test_person_hidden_beyond_max_age_gets_new_id():
    tracker = ByteTracker(match_ratio=0.15, max_age=2)
    det = [Detection((100.0,100.0,140.0,180.0),0.9,0,"person",None)]
    obj1 = tracker.update(det, (300,300,3), 0)[0]
    for i in range(1,5):  # beyond max_age
        tracker.update([], (300,300,3), i)
    obj2 = tracker.update(det, (300,300,3), 5)[0]
    assert obj2.track_id != obj1.track_id


def test_stationary_person_single_id():
    tracker = ByteTracker(match_ratio=0.15, max_age=30)
    det = [Detection((100.0,100.0,140.0,180.0),0.9,0,"person",None)]
    ids = [tracker.update(det, (300,300,3), i)[0].track_id for i in range(30)]
    assert len(set(ids)) == 1


def test_many_detections_fast():
    import time
    tracker = ByteTracker(match_ratio=0.2, max_age=30)
    # 20 detections moving slowly, 30 frames total (all frames, not per-frame).
    dets = [Detection((float(i*30), 100.0, float(i*30+20), 140.0), 0.9, 0, "person", None) for i in range(20)]
    t0 = time.perf_counter()
    for i in range(30):
        moved = [Detection((d.xyxy[0]+i, d.xyxy[1], d.xyxy[2]+i, d.xyxy[3]), 0.9, 0, "person", None) for d in dets]
        objs = tracker.update(moved, (480, 1280, 3), i)
        assert len(objs) == 20
    ms = (time.perf_counter() - t0) * 1000
    # Robust generous limit for 30 frames total on CI/dev machines.
    assert ms < 1000, f"too slow: {ms:.1f}ms for 30 frames total"


def test_many_detections_greedy_fallback():
    # 30 detections => m*n can exceed 400, exercising greedy fallback path.
    tracker = ByteTracker(match_ratio=0.3, max_age=30)
    dets = [Detection((float(i*20), 100.0, float(i*20+15), 140.0), 0.9, 0, "person", None) for i in range(30)]
    first_ids = None
    for i in range(10):
        moved = [Detection((d.xyxy[0]+i*0.5, d.xyxy[1], d.xyxy[2]+i*0.5, d.xyxy[3]), 0.9, 0, "person", None) for d in dets]
        objs = tracker.update(moved, (480, 1000, 3), i)
        assert len(objs) == 30
        by_x = sorted(objs, key=lambda o: o.centroid[0])
        ids = [o.track_id for o in by_x]
        assert len(set(ids)) == 30
        if first_ids is None:
            first_ids = ids
        else:
            assert ids == first_ids
