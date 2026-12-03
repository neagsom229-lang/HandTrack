import camera
from camera import Camera
from config import CameraConfig


class DummyCap:
    def isOpened(self): return True
    def release(self): pass


def test_good_profile_not_overwritten_by_slower_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(camera, "PROFILE_PATH", tmp_path / "camera_profile.json")
    camera._LOW_FPS_SESSION_CACHE.clear()
    cfg = CameraConfig(source="0")
    cam = Camera(cfg)
    good = {"backend": 700, "fourcc": "MJPG", "width": 1280, "height": 720, "fps": 30, "measured_fps": 29.0}
    slow = {"backend": 700, "fourcc": "YUY2", "width": 1280, "height": 720, "fps": 30, "measured_fps": 22.0}
    saves = []
    monkeypatch.setattr(cam, "_load_profile", lambda src: dict(good))
    monkeypatch.setattr(cam, "_probe", lambda: dict(slow))
    monkeypatch.setattr(cam, "_save_profile", lambda src, prof: saves.append(dict(prof)))
    monkeypatch.setattr(cam, "_open_profile", lambda prof: True)
    monkeypatch.setattr(cam, "_open_legacy", lambda: False)
    assert cam.open() is True
    assert saves == []


def test_low_fps_probe_not_disk_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(camera, "PROFILE_PATH", tmp_path / "camera_profile.json")
    camera._LOW_FPS_SESSION_CACHE.clear()
    cfg = CameraConfig(source="0")
    cam = Camera(cfg)
    low = {"backend": 700, "fourcc": "MJPG", "width": 640, "height": 480, "fps": 30, "measured_fps": 10.0}
    saves = []
    monkeypatch.setattr(cam, "_load_profile", lambda src: None)
    monkeypatch.setattr(cam, "_probe", lambda: dict(low))
    monkeypatch.setattr(cam, "_save_profile", lambda src, prof: saves.append(dict(prof)))
    monkeypatch.setattr(cam, "_open_profile", lambda prof: True)
    monkeypatch.setattr(cam, "_open_legacy", lambda: False)
    assert cam.open() is True
    assert saves == []
    assert "0" in camera._LOW_FPS_SESSION_CACHE
