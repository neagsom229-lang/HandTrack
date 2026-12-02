"""Camera + GPU diagnostic. Run: python diagnose.py [camera_index]"""
import sys
import time

import cv2

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0

BACKENDS = {
    "DSHOW": getattr(cv2, "CAP_DSHOW", None),
    "MSMF": getattr(cv2, "CAP_MSMF", None),
    "ANY": cv2.CAP_ANY,
}
MODES = [("MJPG", 1920, 1080), ("MJPG", 1280, 720), ("YUY2", 1280, 720), ("YUY2", 640, 480)]


def fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


print(f"OpenCV {cv2.__version__}\n")
print(f"{'backend':8} {'asked':18} {'got':22} {'fourcc':7} {'fps':>6} {'mean':>5}")
for bname, b in BACKENDS.items():
    if b is None:
        continue
    for fcc, w, h in MODES:
        cap = cv2.VideoCapture(idx, b)
        if not cap.isOpened():
            print(f"{bname:8} {fcc} {w}x{h:<10} could not open")
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 30)
        for _ in range(10):  # warm-up (auto exposure)
            cap.read()
        n, t0, last = 0, time.time(), None
        while time.time() - t0 < 3:
            ok, f = cap.read()
            if ok:
                n += 1
                last = f
        fps = n / (time.time() - t0)
        gw, gh = int(cap.get(3)), int(cap.get(4))
        fc = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
        mean = float(last.mean()) if last is not None else -1
        print(f"{bname:8} {fcc} {w}x{h:<10} {gw}x{gh:<17} {fc:7} {fps:6.1f} {mean:5.0f}")
        if last is not None:
            cv2.imwrite(f"diag_{bname}_{fcc}_{gw}x{gh}.jpg", last)
        cap.release()

print("\n'mean' near 0 = black image (camera blocked/privacy shutter/another app using it).")
print("Snapshots saved as diag_*.jpg - open one to confirm you see a real picture.\n")

try:
    import torch

    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("CPU-only torch or no NVIDIA GPU. Run `nvidia-smi` to check for a GPU.")
except ImportError:
    print("torch not installed")
