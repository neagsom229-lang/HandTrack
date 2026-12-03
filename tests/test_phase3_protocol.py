"""Phase 3 protocol tests: line/zone/mode/pause."""
import os, time, math, json
import cv2, numpy as np, pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("AUTH_PASSWORD", "test-password-12345")
os.environ.setdefault("TOKEN_SECRET", "0123456789abcdef-test-token-secret")

import server.app as server_app  # noqa: E402
from detector import Detection  # noqa: E402


class FakeDetector:
    device = "cpu"
    fp16 = False
    def __init__(self):
        self.cfg = type("Cfg", (), {"conf": 0.5, "iou": 0.5, "imgsz": 480})()
        self.calls = []
    def track(self, frame, *, conf=None, iou=None, imgsz=None, persist=True):
        self.calls.append({"conf": conf, "iou": iou, "imgsz": imgsz, "persist": persist})
        h, w = frame.shape[:2]
        return [Detection((w * 0.2, h * 0.2, w * 0.4, h * 0.6), 0.9, 0, "person", 7)], 1.0
    def close(self): pass


def jpeg(w=160, h=120):
    ok, enc = cv2.imencode(".jpg", np.full((h, w, 3), 120, dtype=np.uint8))
    assert ok
    return enc.tobytes()


@pytest.fixture
def service():
    det = FakeDetector()
    server_app.app.state.detector = det
    server_app.app.state.owned_detector = False
    with TestClient(server_app.app) as client:
        yield client, det
    server_app.app.state.sessions.clear()
    server_app.app.state.ready = __import__("asyncio").Queue()


def connect(client):
    return client.websocket_connect("/ws", headers={"x-api-key": "test-key"})


def recv_setting(ws, key, value, timeout=5):
    # send frame to get payload or read ack
    ws.send_bytes(jpeg())
    for _ in range(20):
        msg = ws.receive_json()
        if "settings" in msg:
            return msg


def test_set_line_rejects_nan_out_of_range_duplicate_endpoints(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg()); ws.receive_json()
        # NaN
        ws.send_text('{"cmd":"set_line","line":[0.1,NaN,0.9,0.9]}')
        msg = ws.receive_json()
        assert msg.get("error")
        # out of range
        ws.send_text('{"cmd":"set_line","line":[-0.1,0.2,0.9,0.9]}')
        msg = ws.receive_json()
        assert msg.get("error")
        # duplicate/too short endpoints
        ws.send_text('{"cmd":"set_line","line":[0.5,0.5,0.5,0.5]}')
        msg = ws.receive_json()
        assert msg.get("error")
        # valid
        ws.send_text('{"cmd":"set_line","line":[0.1,0.2,0.9,0.8]}')
        msg = ws.receive_json()
        assert msg.get("ack") == "set_line"
        assert msg["settings"]["line_norm"] == [0.1, 0.2, 0.9, 0.8]


def test_set_zone_rejects_invalid(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg()); ws.receive_json()
        # NaN
        ws.send_text('{"cmd":"set_zone","zone":[[0,0],[1,NaN],[1,1]]}')
        msg = ws.receive_json(); assert msg.get("error")
        # out of range
        ws.send_text('{"cmd":"set_zone","zone":[[0,0],[1.2,0],[1,1]]}')
        msg = ws.receive_json(); assert msg.get("error")
        # duplicate points
        ws.send_text('{"cmd":"set_zone","zone":[[0,0],[0,0],[1,1]]}')
        msg = ws.receive_json(); assert msg.get("error")
        # too few
        ws.send_text('{"cmd":"set_zone","zone":[[0,0],[1,1]]}')
        msg = ws.receive_json(); assert msg.get("error")
        # self-intersecting bow-tie
        ws.send_text('{"cmd":"set_zone","zone":[[0,0],[1,1],[1,0],[0,1]]}')
        msg = ws.receive_json(); assert msg.get("error")
        # valid
        ws.send_text('{"cmd":"set_zone","zone":[[0.1,0.1],[0.9,0.1],[0.9,0.9],[0.1,0.9]]}')
        msg = ws.receive_json()
        assert msg.get("ack") == "set_zone"
        assert len(msg["settings"]["zone_norm"]) == 4


def test_portal_rejected_when_unavailable(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg()); ws.receive_json()
        ws.send_text('{"cmd":"set","settings":{"mode":"portal"}}')
        msg = ws.receive_json()
        assert msg.get("error") in {"portal_unavailable", "invalid_setting"}
        ws.send_text('{"cmd":"set","settings":{"mode":"both"}}')
        msg = ws.receive_json()
        assert msg.get("error") in {"portal_unavailable", "invalid_setting"}


def test_paused_frames_dropped_no_inference(service):
    client, det = service
    with connect(client) as ws:
        ws.send_bytes(jpeg()); ws.receive_json()
        base = len(det.calls)
        ws.send_text('{"cmd":"set","settings":{"paused":true}}')
        ack = ws.receive_json(); assert ack.get("ack") == "set"
        for _ in range(5):
            ws.send_bytes(jpeg())
            msg = ws.receive_json()
            assert msg.get("paused") is True
            assert msg.get("infer_ms") == 0.0
        assert len(det.calls) == base  # no new inference calls


def test_short_pause_keeps_ids_counts_clears_velocity_and_crossing(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg()); r = ws.receive_json()
        # Set line
        ws.send_text('{"cmd":"set_line","line":[0.0,0.5,1.0,0.5]}')
        ws.receive_json()
        # create a track
        for _ in range(3):
            ws.send_bytes(jpeg()); ws.receive_json()
        sid = list(server_app.app.state.sessions.values())[0]
        with sid.lock:
            objs = list(sid.tracker._objects.values())
            assert objs
            tid = objs[0].track_id
            objs[0].velocity = (5.0, 3.0)
            sid.counter._prev_side[tid] = 1
            sid.counter._prev_inside[tid] = True
            sid.counter._last_point[tid] = (10.0, 10.0)
            confirmed = set(sid.counter.confirmed_ids)
            totals = dict(sid.counter.snapshot.total_unique)
        # pause short
        ws.send_text('{"cmd":"set","settings":{"paused":true}}'); ws.receive_json()
        time.sleep(0.1)
        ws.send_text('{"cmd":"set","settings":{"paused":false}}'); ws.receive_json()
        with sid.lock:
            objs2 = list(sid.tracker._objects.values())
            assert any(o.track_id == tid for o in objs2)
            for o in objs2:
                assert o.velocity == (0.0, 0.0)
            assert tid not in sid.counter._prev_side
            assert tid not in sid.counter._last_point
            assert sid.counter.confirmed_ids == confirmed
            assert sid.counter.snapshot.total_unique == totals


def test_long_pause_clears_tracks_keeps_totals(service):
    client, _ = service
    old_ttl = server_app.PAUSE_TRACK_TTL_S
    server_app.PAUSE_TRACK_TTL_S = 0.05
    try:
        with connect(client) as ws:
            ws.send_bytes(jpeg()); ws.receive_json()
            for _ in range(3):
                ws.send_bytes(jpeg()); ws.receive_json()
            sid = list(server_app.app.state.sessions.values())[0]
            with sid.lock:
                totals = dict(sid.counter.snapshot.total_unique)
                confirmed = set(sid.counter.confirmed_ids)
                assert sid.tracker._objects
            ws.send_text('{"cmd":"set","settings":{"paused":true}}'); ws.receive_json()
            time.sleep(0.1)
            ws.send_text('{"cmd":"set","settings":{"paused":false}}'); ws.receive_json()
            with sid.lock:
                assert sid.tracker._objects == {}
                assert sid.counter.snapshot.total_unique == totals
                assert sid.counter.confirmed_ids == confirmed
    finally:
        server_app.PAUSE_TRACK_TTL_S = old_ttl


def test_two_browser_isolation_mode_line_zone_paused(service):
    client, _ = service
    with connect(client) as ws1, connect(client) as ws2:
        ws1.send_bytes(jpeg()); ws1.receive_json()
        ws2.send_bytes(jpeg()); ws2.receive_json()
        ws1.send_text('{"cmd":"set","settings":{"paused":true}}'); ws1.receive_json()
        ws1.send_text('{"cmd":"set_line","line":[0.1,0.1,0.9,0.1]}'); ws1.receive_json()
        ws1.send_text('{"cmd":"set_zone","zone":[[0.1,0.1],[0.9,0.1],[0.9,0.9]]}'); ws1.receive_json()
        ws2.send_bytes(jpeg()); m2 = ws2.receive_json()
        assert m2["settings"]["paused"] is False
        assert m2["settings"]["line_norm"] is None
        assert m2["settings"]["zone_norm"] is None
        ws1.send_bytes(jpeg()); m1 = ws1.receive_json()
        assert m1["settings"]["paused"] is True
        assert m1["settings"]["line_norm"] is not None
        assert m1["settings"]["zone_norm"] is not None


def test_mid_session_frame_size_change_recomputes_line(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg(160,120)); ws.receive_json()
        ws.send_text('{"cmd":"set_line","line":[0.1,0.2,0.9,0.8]}'); ws.receive_json()
        sid = list(server_app.app.state.sessions.values())[0]
        with sid.lock:
            line1 = sid.counter.line
        ws.send_bytes(jpeg(320,240)); ws.receive_json()
        with sid.lock:
            line2 = sid.counter.line
        assert line1 is not None and line2 is not None
        assert line2[0] == int(round(0.1 * 320))
        assert line2[1] == int(round(0.2 * 240))
        assert line1 != line2


def test_line_zone_change_does_not_reset_counts(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg()); ws.receive_json()
        for _ in range(5):
            ws.send_bytes(jpeg()); r = ws.receive_json()
        counts_before = r["counts"]
        ws.send_text('{"cmd":"set_line","line":[0.1,0.1,0.9,0.9]}'); ws.receive_json()
        ws.send_text('{"cmd":"set_zone","zone":[[0.1,0.1],[0.9,0.1],[0.9,0.9]]}'); ws.receive_json()
        ws.send_bytes(jpeg()); r2 = ws.receive_json()
        assert r2["counts"]["total_unique"] == counts_before["total_unique"]
        assert r2["counts"]["line_in"] == counts_before["line_in"]
        assert r2["counts"]["line_out"] == counts_before["line_out"]
        # explicit reset clears counts
        ws.send_text('{"cmd":"reset"}'); ws.receive_json()
        ws.send_bytes(jpeg()); r3 = ws.receive_json()
        assert r3["counts"]["total_unique"] == {}


def test_long_pause_new_person_gets_unused_id_and_unique_increments(service):
    client, _ = service
    old_ttl = server_app.PAUSE_TRACK_TTL_S
    server_app.PAUSE_TRACK_TTL_S = 0.05
    try:
        with connect(client) as ws:
            ws.send_bytes(jpeg()); ws.receive_json()
            for _ in range(5):
                ws.send_bytes(jpeg()); r = ws.receive_json()
            sid = list(server_app.app.state.sessions.values())[0]
            with sid.lock:
                old_ids = set(sid.tracker._objects.keys()) | set(sid.counter.confirmed_ids)
                old_total = dict(sid.counter.snapshot.total_unique)
                next_before = sid.tracker._next_id
            ws.send_text('{"cmd":"set","settings":{"paused":true}}'); ws.receive_json()
            time.sleep(0.1)
            ws.send_text('{"cmd":"set","settings":{"paused":false}}'); ws.receive_json()
            with sid.lock:
                assert sid.tracker._objects == {}
                assert sid.tracker._next_id >= next_before  # monotonic, never reset
            # new frames after long pause - same person reappears, gets new unused ID
            for _ in range(5):
                ws.send_bytes(jpeg()); r2 = ws.receive_json()
            with sid.lock:
                new_ids = set(sid.tracker._objects.keys())
                assert new_ids
                assert new_ids.isdisjoint(old_ids)
                new_total = dict(sid.counter.snapshot.total_unique)
            # total_unique for person increases by exactly 1 (new track ID counted again)
            assert new_total.get("person", 0) == old_total.get("person", 0) + 1
    finally:
        server_app.PAUSE_TRACK_TTL_S = old_ttl


def test_quality_fields_present_and_no_secrets(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg()); r = ws.receive_json()
        q = r.get("quality") or {}
        for k in ("imgsz", "jpeg_bytes", "infer_ms", "queue_wait_ms"):
            assert k in q
        assert isinstance(q["imgsz"], int)
        assert isinstance(q["jpeg_bytes"], int)
        # paused result
        ws.send_text('{"cmd":"set","settings":{"paused":true}}'); ws.receive_json()
        ws.send_bytes(jpeg()); rp = ws.receive_json()
        qp = rp.get("quality") or {}
        for k in ("imgsz", "jpeg_bytes", "infer_ms", "queue_wait_ms"):
            assert k in qp
        payload_text = json.dumps(rp)
        for secret in [os.environ.get("AUTH_PASSWORD",""), os.environ.get("TOKEN_SECRET",""), os.environ.get("API_KEY","")]:
            if secret:
                assert secret not in payload_text
