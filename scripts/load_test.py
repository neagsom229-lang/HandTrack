"""Load test for the Retrolens WebSocket counting service.

Start the server first, then::

    python scripts/load_test.py --clients 4 --duration 5 --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import cv2
import httpx
import numpy as np
import websockets


def jpeg_bytes(seed: int) -> bytes:
    """One synthetic 640x360 JPEG frame."""
    frame = np.full((360, 640, 3), (seed * 17) % 255, dtype=np.uint8)
    cv2.rectangle(frame, (120, 100), (260, 300), (200, 150, 60), -1)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert ok
    return encoded.tobytes()


def load_video_frames(path: str, width: int = 640, start_frame: int = 0) -> list[bytes]:
    """Read a real video and pre-encode its frames as 640px-wide JPEGs."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    frames: list[bytes] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if index < start_frame:
            index += 1
            continue
        index += 1
        if frame.shape[1] != width:
            scale = width / float(frame.shape[1])
            frame = cv2.resize(frame, (width, max(1, round(frame.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
        encoded_ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if encoded_ok:
            frames.append(encoded.tobytes())
    cap.release()
    if not frames:
        raise RuntimeError(f"video has no readable frames: {path}")
    return frames


async def one_client(
    index: int, url: str, api_key: str, duration: float, target_fps: float,
    video_frames: list[bytes] | None,
) -> tuple[list[float], int, int]:
    """Run one client; return latencies, frame count and detection count."""
    latencies: list[float] = []
    frames = 0
    detections = 0
    started = time.monotonic()
    uri = f"{url.replace('http://', 'ws://').replace('https://', 'wss://')}/ws"
    async with websockets.connect(
        uri, max_size=None, additional_headers={"X-API-Key": api_key}
    ) as ws:
        while time.monotonic() - started < duration:
            loop_start = time.perf_counter()
            payload_frame = (
                video_frames[(index + frames) % len(video_frames)]
                if video_frames else jpeg_bytes(index + frames)
            )
            await ws.send(payload_frame)
            raw = await ws.recv()
            message = json.loads(raw) if isinstance(raw, str) else raw
            latency = (time.perf_counter() - loop_start) * 1000.0
            if "error" not in message:
                latencies.append(latency)
                frames += 1
                detections += len(message.get("boxes", []))
            wait = 1.0 / target_fps - (time.perf_counter() - loop_start)
            if wait > 0:
                await asyncio.sleep(wait)
    return latencies, frames, detections


def percentile(values: list[float], percent: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * percent / 100.0))]


async def main() -> None:
    """Parse args, run clients concurrently, print summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--fps", type=float, default=12.0, help="target FPS per client")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="test-key")
    parser.add_argument("--video", default=None, help="real video file to stream instead of synthetic frames")
    parser.add_argument("--video-start", type=int, default=0, help="skip this many frames of --video")
    args = parser.parse_args()

    video_frames = load_video_frames(args.video, start_frame=args.video_start) if args.video else None
    source_label = args.video if args.video else "synthetic frames"

    started = time.monotonic()
    results = await asyncio.gather(*[
        one_client(i, args.url, args.api_key, args.duration, args.fps, video_frames)
        for i in range(args.clients)
    ])
    elapsed = time.monotonic() - started
    all_latency = [value for latencies, _, _ in results for value in latencies]
    total_frames = sum(frames for _, frames, _ in results)
    total_detections = sum(detections for _, _, detections in results)

    async with httpx.AsyncClient(timeout=10) as http:
        metrics = (await http.get(f"{args.url}/metrics")).json()

    print("\n=== Retrolens load test ===")
    print(f"clients={args.clients} duration={args.duration:.1f}s target_fps/client={args.fps:.0f}")
    print(f"frame source: {source_label}" + (f" ({len(video_frames)} video frames)" if video_frames else ""))
    print(f"frames={total_frames} aggregate_client_fps={total_frames / elapsed:.1f} "
          f"detections/frame={total_detections / total_frames if total_frames else 0:.2f}")
    print(f"latency ms  p50={percentile(all_latency, 50):.1f}  "
          f"p95={percentile(all_latency, 95):.1f}  max={max(all_latency or [0]):.1f}")
    print(f"server metrics: fps={metrics['fps']} avg_infer_ms={metrics['avg_infer_ms']} "
          f"avg_queue_wait_ms={metrics['avg_queue_wait_ms']} max_queue_wait_ms={metrics['max_queue_wait_ms']} "
          f"queue_depth={metrics['queue_depth']} dropped={metrics['frames_dropped']} device={metrics['device']}")
    print(f"resources: server_cpu_percent={metrics['server_cpu_percent']} "
          f"gpu_percent={metrics['gpu_percent'] if metrics['gpu_percent'] is not None else 'n/a (CPU-only)'}")
    for index, (latencies, frames, detections) in enumerate(results):
        print(f"  client {index}: frames={frames} detections={detections} "
              f"p50={percentile(latencies, 50):.1f}ms p95={percentile(latencies, 95):.1f}ms "
              f"mean={statistics.mean(latencies) if latencies else 0:.1f}ms")
    print("===========================\n")


if __name__ == "__main__":
    asyncio.run(main())
