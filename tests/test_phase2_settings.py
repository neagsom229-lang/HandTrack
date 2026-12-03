"""Phase 2: per-session settings, server-confirmed values, isolation."""

import os

import cv2
import numpy as np
import pytest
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

    def set_conf(self, value):
        self.cfg.conf = float(value)
        return self.cfg.conf

    def set_iou(self, value):
        self.cfg.iou = float(value)
        return self.cfg.iou

    def close(self):
        pass


def jpeg():
    ok, enc = cv2.imencode(".jpg", np.full((120, 160, 3), 120, dtype=np.uint8))
    assert ok
    return enc.tobytes()


@pytest.fixture
def service():
    det = FakeDetector()
    server_app.app.state.detector = det
    server_app.app.state.owned_detector = False
    with TestClient(server_app.app) as client:
        yield client, server_app.app, det
    server_app.app.state.sessions.clear()
    server_app.app.state.ready = __import__("asyncio").Queue()


def connect(client):
    return client.websocket_connect("/ws", headers={"x-api-key": "test-key"})


def test_settings_version_in_every_result(service):
    client, _, _ = service
    with connect(client) as ws:
        ws.send_bytes(jpeg())
        payload = ws.receive_json()
        assert "settings_version" in payload
        assert "settings" in payload


def test_per_session_conf_iou_no_shared_mutation(service):
    client, app, det = service
    with connect(client) as ws1, connect(client) as ws2:
        ws1.send_text('{"cmd":"conf_up"}')
        ack = ws1.receive_json()
        assert ack["ack"] == "conf_up"
        assert ack["settings"]["conf"] == pytest.approx(0.55)
        assert det.cfg.conf == 0.5  # shared cfg unchanged

        ws2.send_text('{"cmd":"get_state"}')
        ack2 = ws2.receive_json()
        assert ack2["settings"]["conf"] == pytest.approx(0.5)

        ws1.send_text('{"cmd":"iou_down"}')
        ack3 = ws1.receive_json()
        assert ack3["settings"]["iou"] == pytest.approx(0.45)
        assert det.cfg.iou == 0.5


def test_detector_called_with_per_session_overrides(service):
    client, _, det = service
    with connect(client) as ws:
        ws.send_text('{"cmd":"set","settings":{"conf":0.7,"iou":0.4}}')
        ws.receive_json()
        ws.send_bytes(jpeg())
        ws.receive_json()
        assert det.calls
        call = det.calls[-1]
        assert call["conf"] == pytest.approx(0.7)
        assert call["iou"] == pytest.approx(0.4)
        assert call["persist"] is False


def test_two_sessions_tracker_isolation(service):
    client, app, _ = service
    with connect(client) as ws1, connect(client) as ws2:
        for ws in (ws1, ws2):
            for _ in range(5):
                ws.send_bytes(jpeg())
                ws.receive_json()
        sessions = list(app.state.sessions.values())
        assert len(sessions) == 2
        assert sessions[0].tracker is not sessions[1].tracker
        assert sessions[0].counter is not sessions[1].counter
        # reset one, other keeps counts
        before = sessions[1].counter.snapshot.total_unique.get("person", 0)
        ws1.send_text('{"cmd":"reset"}')
        ws1.receive_json()
        ws2.send_bytes(jpeg())
        ws2.receive_json()
        after = sessions[1].counter.snapshot.total_unique.get("person", 0)
        assert sessions[0].counter.snapshot.total_unique.get("person", 0) == 0
        assert after >= before


def test_settings_resend_after_reconnect(service):
    client, _, _ = service
    server_app.reset_auth_state()
    token = client.post("/auth/token", json={"password": "test-password-12345"}).json()["token"]
    with client.websocket_connect("/ws", subprotocols=[token]) as ws:
        ws.send_text('{"cmd":"set","settings":{"conf":0.65}}')
        ack = ws.receive_json()
        assert ack["settings"]["conf"] == pytest.approx(0.65)
    # reconnect and resend settings
    with client.websocket_connect("/ws", subprotocols=[token]) as ws:
        ws.send_text('{"cmd":"get_state"}')
        state = ws.receive_json()
        assert state["settings"]["conf"] == pytest.approx(0.5)  # fresh session default
        ws.send_text('{"cmd":"set","settings":{"conf":0.65}}')
        ack = ws.receive_json()
        assert ack["settings"]["conf"] == pytest.approx(0.65)


def test_imgsz_whitelist(service):
    client, _, det = service
    with connect(client) as ws:
        ws.send_text('{"cmd":"set","settings":{"imgsz":640}}')
        ack = ws.receive_json()
        assert ack["settings"]["imgsz"] == 640
        ws.send_text('{"cmd":"set","settings":{"imgsz":641}}')
        err = ws.receive_json()
        assert err.get("error") == "invalid_setting"
        ws.send_bytes(jpeg())
        ws.receive_json()
        assert det.calls[-1]["imgsz"] == 640


def test_local_detector_track_default_persist_true():
    from detector import Detector
    import detector as detmod
    calls = []
    class FakeModel:
        names = {0: "person"}
        def track(self, *args, **kwargs):
            calls.append(kwargs)
            class B: 
                xyxy=None; conf=None; cls=None; id=None
            class R:
                boxes=B()
                names={0:"person"}
            return [R()]
    d = Detector.__new__(Detector)
    d.model = FakeModel()
    d.cfg = type("C", (), {"conf":0.5,"iou":0.5,"imgsz":480,"max_accuracy":False,"classes":None,"tracker":"bytetrack.yaml"})()
    d._lock = __import__("threading").Lock()
    d.device = "cpu"; d.fp16=False; d.class_ids=None; d.native_imgsz=None
    import numpy as np
    frame = np.zeros((480,640,3), dtype=np.uint8)
    d.track(frame)
    assert calls and calls[0].get("persist") is True
