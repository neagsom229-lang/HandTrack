"""FastAPI/WebSocket tests for the web counting service."""

import inspect
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("AUTH_PASSWORD", "test-password-12345")
os.environ.setdefault("TOKEN_SECRET", "0123456789abcdef-test-token-secret")

import server.app as server_app  # noqa: E402
from detector import Detection  # noqa: E402


class FakeDetector:
    """Deterministic detector: one stable 'person' with id 7 per frame."""

    device = "cpu"
    fp16 = False

    def __init__(self) -> None:
        self.cfg = SimpleNamespace(conf=0.5, iou=0.5, imgsz=480)

    def track(self, frame: np.ndarray, *, conf=None, iou=None, imgsz=None, persist=True):
        height, width = frame.shape[:2]
        return [Detection(
            xyxy=(width * 0.2, height * 0.2, width * 0.4, height * 0.6),
            confidence=0.91, class_id=0, class_name="person", track_id=7,
        )], 4.2

    def set_conf(self, value: float) -> float:
        self.cfg.conf = float(value)
        return self.cfg.conf

    def close(self) -> None:
        pass


def make_jpeg(value: int = 120) -> bytes:
    """A small valid JPEG payload."""
    ok, encoded = cv2.imencode(".jpg", np.full((360, 640, 3), value, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


@pytest.fixture
def service():
    """TestClient with fake detector injected before lifespan startup."""
    server_app.app.state.detector = FakeDetector()
    server_app.app.state.owned_detector = False
    with TestClient(server_app.app) as client:
        yield client, server_app.app
    server_app.app.state.sessions.clear()
    server_app.app.state.ready = __import__("asyncio").Queue()


def connect(client: TestClient, token: str | None = None, api_key: str = "test-key"):
    """Authenticated websocket: token subprotocol or API-key header (scripts)."""
    if token is not None:
        return client.websocket_connect("/ws", subprotocols=[token])
    return client.websocket_connect("/ws", headers={"x-api-key": api_key})


def test_security_headers_present(service):
    client, _ = service
    response = client.get("/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "max-age=" in response.headers["strict-transport-security"]
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert "wss" in response.headers["content-security-policy"]


def test_login_rate_limit_and_backoff(service):
    client, _ = service
    server_app.reset_auth_state()
    codes = [client.post("/auth/token", json={"password": "wrong"}).status_code for _ in range(7)]
    assert codes[:5] == [401] * 5
    assert codes[5] == 429
    assert codes[6] == 429
    limited = client.post("/auth/token", json={"password": "wrong"})
    assert int(limited.headers["retry-after"]) >= 1
    server_app.reset_auth_state()
    assert client.post(
        "/auth/token", json={"password": "test-password-12345"}
    ).status_code == 200


def test_password_comparison_is_constant_time(service):
    """The token endpoint must use hmac.compare_digest, not ``==``."""
    source = inspect.getsource(server_app.auth_token)
    assert "compare_digest" in source


def test_secret_validation_refuses_weak_configuration():
    """TokenManager refuses weak/missing secrets; import-time check is enforced once."""
    from server.auth import TokenManager

    cases = [
        ("", "0123456789abcdef-test-token-secret"),
        ("short", "0123456789abcdef-test-token-secret"),
        ("retrolens", "0123456789abcdef-test-token-secret"),
        ("test-password-12345", ""),
        ("test-password-12345", "short"),
        ("test-password-12345", "change-me-default"),
    ]
    for password, secret in cases:
        with pytest.raises(RuntimeError) as exc:
            TokenManager(password=password, secret=secret.encode("utf-8"))
        msg = str(exc.value)
        assert "must be" in msg or "known default" in msg

    # One subprocess smoke test: import-time refusal still works.
    env = dict(os.environ)
    env.pop("AUTH_PASSWORD", None)
    env["TOKEN_SECRET"] = "0123456789abcdef-test-token-secret"
    result = subprocess.run(
        [sys.executable, "-c", "import server.app"],
        env=env, cwd=os.getcwd(), capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert "must be" in result.stderr or "known default" in result.stderr


def test_max_sessions_returns_503(service):
    client, app = service
    old = server_app.settings.max_sessions
    server_app.settings.max_sessions = 1
    try:
        with connect(client) as first:
            first.send_bytes(make_jpeg())
            first.receive_json()
            with pytest.raises(Exception) as exc:
                with connect(client) as second:
                    second.receive_json()
            assert getattr(exc.value, "status_code", None) == 503 or "503" in str(exc.value)
    finally:
        server_app.settings.max_sessions = old


def test_http_endpoints_and_token_auth(service):
    client, _ = service
    assert client.get("/health").json()["status"] == "ok"
    assert "RETROLENS" in client.get("/").text
    server_app.reset_auth_state()
    assert client.post("/auth/token", json={"password": "wrong"}).status_code == 401
    response = client.post("/auth/token", json={"password": "test-password-12345"})
    assert response.status_code == 200
    token = response.json()["token"]
    assert response.json()["expires_in"] == 600
    with connect(client, token=token) as ws:
        ws.send_bytes(make_jpeg())
        assert "boxes" in ws.receive_json()


def test_api_key_header_still_works(service):
    client, _ = service
    with connect(client, api_key="test-key") as ws:
        ws.send_bytes(make_jpeg())
        assert "boxes" in ws.receive_json()


def test_websocket_frames_counts_and_normalized_boxes(service):
    client, app = service
    totals = []
    with connect(client) as ws:
        for index in range(30):
            ws.send_bytes(make_jpeg(100 + index % 20))
            payload = ws.receive_json()
            assert payload["frame_id"] == index + 1
            assert set(payload) >= {"frame_id", "boxes", "counts", "infer_ms", "queue_wait_ms"}
            assert payload["infer_ms"] >= 0
            assert payload["queue_wait_ms"] >= 0
            for box in payload["boxes"]:
                assert set(box) == {"id", "cls", "conf", "xyxy_normalized"}
                assert 0 <= box["conf"] <= 1
                assert all(0 <= value <= 1 for value in box["xyxy_normalized"])
                assert box["xyxy_normalized"][0] < box["xyxy_normalized"][2]
            totals.append(payload["counts"]["total_unique"].get("person", 0))
    assert totals == sorted(totals)
    assert totals[-1] >= 1
    assert not app.state.sessions


def test_session_isolation_between_two_connections(service):
    client, app = service
    with connect(client) as first, connect(client) as second:
        assert len(app.state.sessions) == 2
        for ws in (first, second):
            for _ in range(5):
                ws.send_bytes(make_jpeg())
                ws.receive_json()
        sessions = list(app.state.sessions.values())
        assert sessions[0].counter is not sessions[1].counter
        assert sessions[0].tracker is not sessions[1].tracker
        before = [s.counter.snapshot.total_unique.get("person", 0) for s in sessions]
        first.send_text('{"cmd": "reset"}')
        assert first.receive_json()["ack"] == "reset"
        second.send_bytes(make_jpeg())
        second.receive_json()
        after = [s.counter.snapshot.total_unique.get("person", 0) for s in sessions]
        assert after[0] == 0
        assert after[1] == before[1]


def test_auth_rejection_and_invalid_token(service):
    client, _ = service
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
    assert exc.value.code == 4401
    with pytest.raises(WebSocketDisconnect) as exc:
        with connect(client, token="not-a-valid-token") as ws:
            ws.send_text('{"cmd":"auth","token":"bad"}')
            ws.receive_json()
    assert exc.value.code == 4401


def test_url_api_key_is_not_accepted(service):
    client, _ = service
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws?api_key=test-key") as ws:
            ws.receive_json()


def test_oversize_and_non_jpeg_rejected(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(b"this is not a jpeg")
        assert ws.receive_json()["error"] == "invalid_frame"
        ws.send_bytes(b"\xff\xd8\xff" + b"0" * (server_app.settings.max_frame_bytes + 8))
        assert ws.receive_json()["error"] == "frame_too_large"
        ws.send_bytes(make_jpeg())
        assert "boxes" in ws.receive_json()


def test_metrics_include_queue_wait(service):
    client, _ = service
    with connect(client) as ws:
        ws.send_bytes(make_jpeg())
        ws.receive_json()
    metrics = client.get("/metrics").json()
    assert {"fps", "avg_queue_wait_ms", "queue_depth", "server_cpu_percent", "gpu_percent"} <= metrics.keys()
    assert metrics["avg_queue_wait_ms"] >= 0


def test_clean_disconnect(service):
    client, app = service
    with connect(client) as ws:
        ws.send_bytes(make_jpeg())
        assert "boxes" in ws.receive_json()
        assert len(app.state.sessions) == 1
    deadline = time.monotonic() + 2
    while app.state.sessions and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not app.state.sessions
