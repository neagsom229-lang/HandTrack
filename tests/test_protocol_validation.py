"""Validation and WebSocket protocol guard tests."""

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

    def track(self, frame, *, conf=None, iou=None, imgsz=None, persist=True):
        h, w = frame.shape[:2]
        return [Detection((w * 0.2, h * 0.2, w * 0.4, h * 0.6), 0.9, 0, "person", 7)], 1.0

    def set_conf(self, value):
        self.cfg.conf = float(value)
        return self.cfg.conf

    def close(self):
        pass


def jpeg():
    ok, enc = cv2.imencode(".jpg", np.full((120, 160, 3), 120, dtype=np.uint8))
    assert ok
    return enc.tobytes()


@pytest.fixture
def service():
    server_app.app.state.detector = FakeDetector()
    server_app.app.state.owned_detector = False
    with TestClient(server_app.app) as client:
        yield client
    server_app.app.state.sessions.clear()
    server_app.app.state.ready = __import__("asyncio").Queue()


def connect(client):
    return client.websocket_connect("/ws", headers={"x-api-key": "test-key"})


def test_control_requires_auth(service):
    client = service
    # unauthenticated websocket: connect without token/api key is rejected by server
    with pytest.raises(Exception):
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()


def test_invalid_json_control_returns_error(service):
    client = service
    with connect(client) as ws:
        ws.send_text("not-json")
        msg = ws.receive_json()
        assert msg.get("error") in {"invalid_command", "invalid_json"}


def test_set_line_rejects_bad_shape(service):
    client = service
    with connect(client) as ws:
        ws.send_text('{"cmd":"set_line","line":[0.1,0.2,0.3]}')
        msg = ws.receive_json()
        assert msg.get("error") in {"invalid_command", "invalid_setting"}


def test_set_line_rejects_nonfinite(service):
    client = service
    with connect(client) as ws:
        ws.send_text('{"cmd":"set_line","line":[0.1,NaN,0.3,0.4]}')
        msg = ws.receive_json()
        assert msg.get("error") in {"invalid_command", "invalid_setting", "invalid_json"}


def test_control_message_size_limit(service):
    client = service
    with connect(client) as ws:
        big = "x" * 5000
        ws.send_text('{"cmd":"noop","pad":"' + big + '"}')
        msg = ws.receive_json()
        assert msg.get("error") in {"message_too_large", "invalid_command"}


def test_session_cap(service):
    client = service
    old = server_app.settings.max_sessions
    server_app.settings.max_sessions = 1
    try:
        with connect(client) as ws1:
            ws1.send_bytes(jpeg())
            ws1.receive_json()
            with pytest.raises(Exception):
                with connect(client) as ws2:
                    ws2.receive_json()
    finally:
        server_app.settings.max_sessions = old


def test_unauthenticated_control_command_rejected(service):
    client = service
    # No auth header/subprotocol: server closes during handshake.
    with pytest.raises(Exception):
        with client.websocket_connect("/ws") as ws:
            ws.send_text('{"cmd":"reset"}')
            ws.receive_json()


def test_old_auth_command_still_works(service):
    client = service
    server_app.reset_auth_state()
    token = client.post("/auth/token", json={"password": "test-password-12345"}).json()["token"]
    # Offering a subprotocol keeps the connection open so the client can send an auth command.
    with pytest.raises(Exception):
        with client.websocket_connect("/ws", subprotocols=["invalid-token"]) as ws:
            ws.send_text('{"cmd":"auth","token":"bad"}')
            ws.receive_json()
    with client.websocket_connect("/ws", subprotocols=["invalid-token"]) as ws:
        ws.send_text(f'{{"cmd":"auth","token":"{token}"}}')
        ack = ws.receive_json()
        assert ack.get("ack") == "auth"
        ws.send_bytes(jpeg())
        payload = ws.receive_json()
        assert "boxes" in payload


def test_subprotocol_login_still_works(service):
    client = service
    server_app.reset_auth_state()
    token = client.post("/auth/token", json={"password": "test-password-12345"}).json()["token"]
    with client.websocket_connect("/ws", subprotocols=[token]) as ws:
        ws.send_bytes(jpeg())
        payload = ws.receive_json()
        assert "boxes" in payload


def test_control_rate_limit(service):
    client = service
    with connect(client) as ws:
        # send many small commands; server should eventually rate-limit
        errors = []
        for _ in range(80):
            ws.send_text('{"cmd":"get_state"}')
            msg = ws.receive_json()
            if msg.get("error") == "control_rate_limited":
                errors.append(msg)
                break
        assert errors, "expected control_rate_limited"


def test_nonfinite_rejected_before_use(service):
    client = service
    with connect(client) as ws:
        ws.send_text('{"cmd":"set_line","line":[0.1,1e309,0.3,0.4]}')
        msg = ws.receive_json()
        assert msg.get("error") == "invalid_command"


def test_client_ip_trusts_xff_only_from_trusted_proxy(monkeypatch):
    from starlette.requests import Request
    scope = {
        "type": "http",
        "client": ("203.0.113.9", 1234),
        "headers": [(b"x-forwarded-for", b"198.51.100.7")],
    }
    req = Request(scope)
    assert server_app.client_ip(req) == "203.0.113.9"

    # Trusted proxy: take rightmost non-trusted entry, ignoring client-written left entries.
    scope2 = {
        "type": "http",
        "client": ("127.0.0.1", 1234),
        "headers": [(b"x-forwarded-for", b"203.0.113.99, 198.51.100.7")],
    }
    req2 = Request(scope2)
    assert server_app.client_ip(req2) == "198.51.100.7"

    # All XFF entries trusted: fall back to direct peer.
    scope3 = {
        "type": "http",
        "client": ("127.0.0.1", 1234),
        "headers": [(b"x-forwarded-for", b"127.0.0.1, ::1")],
    }
    req3 = Request(scope3)
    assert server_app.client_ip(req3) == "127.0.0.1"
