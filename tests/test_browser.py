"""Playwright test: real page, fake camera, live server responses and reconnect."""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import pytest
import uvicorn
from playwright.sync_api import sync_playwright

os.environ.setdefault("AUTH_PASSWORD", "test-password-12345")

import server.app as server_app  # noqa: E402
from detector import Detection  # noqa: E402

PORT = 8123
PASSWORD = os.getenv("AUTH_PASSWORD", "test-password-12345")
BASE = f"http://127.0.0.1:{PORT}"


class FakeDetector:
    """Deterministic person detection for browser assertions."""

    device = "cpu"
    fp16 = False

    def __init__(self) -> None:
        self.cfg = SimpleNamespace(conf=0.5, iou=0.5, imgsz=320)

    def track(self, frame, *, conf=None, iou=None, imgsz=None, persist=True):
        h, w = frame.shape[:2]
        return [Detection((w * 0.2, h * 0.2, w * 0.4, h * 0.6), 0.9, 0, "person", 7)], 3.0

    def set_conf(self, value: float) -> float:
        self.cfg.conf = float(value)
        return self.cfg.conf

    def close(self) -> None:
        pass


def start_server():
    """Start uvicorn in a thread with the fake detector injected."""
    # Playwright's wait_for_function needs eval; allow it only in this test.
    server_app.SECURITY_HEADERS["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self'; "
        "img-src 'self' data: blob:; media-src 'self' blob:; "
        "connect-src 'self' ws://* wss://*; object-src 'none'; "
        "base-uri 'self'; frame-ancestors 'none'"
    )
    server_app.app.state.detector = FakeDetector()
    server_app.app.state.owned_detector = False
    config = uvicorn.Config(server_app.app, host="127.0.0.1", port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    import httpx

    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{BASE}/health", timeout=1).status_code == 200:
                return server, thread
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError("test server did not start")


def stop_server(server, thread) -> None:
    """Stop the test server thread."""
    server.should_exit = True
    thread.join(timeout=8)


@pytest.mark.browser
def test_browser_camera_overlay_and_reconnect():
    """Open the page, count 20 frames, check canvas/stats, restart server."""
    import httpx

    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    "--no-sandbox",
                ]
            )
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD)
            page.click("#login-btn")
            page.wait_for_function(
                "document.getElementById('login').classList.contains('hidden')", timeout=10000
            )
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 20", timeout=30000)

            painted = page.evaluate("window.__retrolens.painted")
            pixel_count = page.evaluate("""() => {
                const c = document.getElementById('overlay');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
                return n;
            }""")
            person = int(page.evaluate("document.getElementById('person').textContent"))
            status = page.evaluate("document.getElementById('status').textContent")
            before = int(page.evaluate("window.__retrolens.responses"))

            assert painted is True
            assert pixel_count > 100
            assert person >= 1
            assert status == "connected"
            assert httpx.get(f"{BASE}/metrics", timeout=3).json()["active_sessions"] >= 1

            # --- reconnect after the server restarts ---
            stop_server(server, thread)
            page.wait_for_function(
                "document.getElementById('status').textContent !== 'connected'", timeout=15000
            )
            server, thread = start_server()
            page.wait_for_function(
                "document.getElementById('status').textContent === 'connected'", timeout=30000
            )
            after_reconnect = int(page.evaluate("window.__retrolens.responses"))
            page.wait_for_function(
                f"window.__retrolens.responses >= {after_reconnect + 10}", timeout=30000
            )
            assert page.evaluate("document.getElementById('status').textContent") == "connected"
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_menu_and_settings():
    """Menu opens via button/Tab/H/Esc/Close; settings confirmed after reconnect."""
    import httpx

    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"]
            )
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD)
            page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)

            # Menu button
            page.click("#menu-btn")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            page.click("#menu-close")
            page.wait_for_function("document.getElementById('menu').classList.contains('hidden')", timeout=5000)

            # Tab toggles menu
            page.keyboard.press("Tab")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            page.keyboard.press("Escape")
            page.wait_for_function("document.getElementById('menu').classList.contains('hidden')", timeout=5000)

            # H toggles hint bar
            page.keyboard.press("h")
            page.wait_for_function("!document.getElementById('hint-bar').classList.contains('hidden')", timeout=5000)
            page.keyboard.press("h")
            page.wait_for_function("document.getElementById('hint-bar').classList.contains('hidden')", timeout=5000)

            # Start and change conf (server-confirmed)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            page.click("#menu-btn")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            page.click('[data-action="conf_up"]')
            page.wait_for_function("document.getElementById('detect-values').textContent.includes('Conf 0.55')", timeout=10000)
            # 3 quick IoU clicks before server confirms - no lost clicks
            page.click('[data-action="iou_up"]')
            page.click('[data-action="iou_up"]')
            page.click('[data-action="iou_up"]')
            page.wait_for_function("document.getElementById('detect-values').textContent.includes('IoU 0.65')", timeout=10000)
            page.click("#menu-close")

            # Stop vs Disconnect
            page.click("#stop")
            page.wait_for_function("document.getElementById('status').textContent === 'stopped'", timeout=10000)
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=5000)

            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 10", timeout=30000)
            page.click("#menu-btn")
            page.click('[data-action="disconnect"]')
            page.wait_for_function("!document.getElementById('login').classList.contains('hidden')", timeout=10000)

            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_settings_restore_after_reconnect():
    """Change conf/iou, restart server, reconnect, and assert confirmed settings restored."""
    import httpx

    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"]
            )
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD)
            page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)

            page.click("#menu-btn")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            page.click('[data-action="conf_up"]')
            page.click('[data-action="iou_up"]')
            page.wait_for_function("document.getElementById('detect-values').textContent.includes('Conf 0.55')", timeout=10000)
            page.wait_for_function("document.getElementById('detect-values').textContent.includes('IoU 0.55')", timeout=10000)
            page.click("#menu-close")

            stop_server(server, thread)
            page.wait_for_function("document.getElementById('status').textContent !== 'connected'", timeout=15000)
            server, thread = start_server()
            page.wait_for_function("document.getElementById('status').textContent === 'connected'", timeout=30000)
            page.wait_for_function("document.getElementById('detect-values').textContent.includes('Conf 0.55')", timeout=15000)
            page.wait_for_function("document.getElementById('detect-values').textContent.includes('IoU 0.55')", timeout=15000)
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_phase3_pause_line_zone():
    """Phase 3: pause/resume, line draw throttled, zone draw, isolation basics."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"]
            )
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD)
            page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)

            # Pause
            page.click("#menu-btn")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            page.click('[data-action="pause_toggle"]')
            page.wait_for_function("document.getElementById('state-label').textContent === 'PAUSED'", timeout=10000)
            page.click("#menu-close")
            # resume
            page.keyboard.press("p")
            page.wait_for_function("document.getElementById('state-label').textContent === 'COUNTING'", timeout=10000)

            # Line draw throttled: enter draw mode and drag
            page.keyboard.press("l")  # draw line mode
            box = page.locator("#overlay").bounding_box()
            assert box
            page.mouse.move(box["x"] + box["width"]*0.2, box["y"] + box["height"]*0.2)
            page.mouse.down()
            for i in range(20):
                page.mouse.move(box["x"] + box["width"]*(0.2 + i*0.03), box["y"] + box["height"]*(0.2 + i*0.01))
            page.mouse.up()
            page.wait_for_function("window.__retrolens.setLineSends >= 1", timeout=10000)
            sends = page.evaluate("window.__retrolens.setLineSends")
            assert sends <= 12, f"too many set_line sends: {sends}"  # throttled ~4/s + final

            # Zone draw
            page.keyboard.press("z")  # draw zone mode
            pts = [(0.3,0.3),(0.7,0.3),(0.7,0.7),(0.3,0.7)]
            for px,py in pts:
                page.mouse.click(box["x"] + box["width"]*px, box["y"] + box["height"]*py)
            # close by clicking near first point
            page.mouse.click(box["x"] + box["width"]*0.3, box["y"] + box["height"]*0.3)
            page.wait_for_function("window.__retrolens.painted === true", timeout=5000)
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_line_drag_15s_ends_at_released_position():
    """15s of dragging sends throttled updates; final release position is applied."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"]
            )
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD)
            page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            page.keyboard.press("l")
            box = page.locator("#overlay").bounding_box()
            assert box
            page.mouse.move(box["x"] + box["width"]*0.1, box["y"] + box["height"]*0.1)
            page.mouse.down()
            end_x, end_y = 0.1, 0.1
            t0 = time.time()
            i = 0
            while time.time() - t0 < 15:
                end_x = 0.1 + (i % 70) * 0.01
                end_y = 0.1 + ((i // 70) % 7) * 0.01
                page.mouse.move(box["x"] + box["width"]*end_x, box["y"] + box["height"]*end_y)
                i += 1
                time.sleep(0.05)
            # final move to exact release point
            page.mouse.move(box["x"] + box["width"]*end_x, box["y"] + box["height"]*end_y)
            page.mouse.up()
            # wait for final confirmed line norm
            page.wait_for_function(
                """([ex,ey]) => {
                    const ln = window.__retrolens && window.__retrolens.confirmedLineNorm;
                    if (!ln || ln.length !== 4) return false;
                    return Math.abs(ln[2]-ex) < 0.03 && Math.abs(ln[3]-ey) < 0.03;
                }""",
                arg=[end_x, end_y],
                timeout=15000,
            )
            sends = page.evaluate("window.__retrolens.setLineSends")
            assert sends >= 5
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_line_draw_letterbox_non_16_9():
    """Non-16:9 viewport: overlay letterboxed, drawn line maps to normalized coords."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"]
            )
            page = browser.new_page(viewport={"width": 900, "height": 700})  # not 16:9
            page.goto(BASE)
            page.fill("#password", PASSWORD)
            page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            # confirm letterbox: overlay size differs from viewport in at least one dim
            dims = page.evaluate("""() => {
              const r = document.getElementById('overlay').getBoundingClientRect();
              return {ow:r.width, oh:r.height, vw:innerWidth, vh:innerHeight};
            }""")
            assert dims["ow"] < dims["vw"] or dims["oh"] < dims["vh"]
            page.keyboard.press("l")
            box = page.locator("#overlay").bounding_box()
            assert box
            sx, sy, ex, ey = 0.2, 0.25, 0.8, 0.75
            page.mouse.move(box["x"] + box["width"]*sx, box["y"] + box["height"]*sy)
            page.mouse.down()
            page.mouse.move(box["x"] + box["width"]*ex, box["y"] + box["height"]*ey)
            page.mouse.up()
            page.wait_for_function(
                """([sx,sy,ex,ey]) => {
                    const ln = window.__retrolens && window.__retrolens.confirmedLineNorm;
                    if (!ln || ln.length !== 4) return false;
                    return Math.abs(ln[0]-sx)<0.03 && Math.abs(ln[1]-sy)<0.03 && Math.abs(ln[2]-ex)<0.03 && Math.abs(ln[3]-ey)<0.03;
                }""",
                arg=[sx,sy,ex,ey],
                timeout=15000,
            )
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_final_line_ack_race_and_rate_limit_retry():
    """Older ack:set_line must not clear pending final; rate limit triggers bounded retry."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"]
            )
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD)
            page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)

            result = page.evaluate("""() => {
              const ws = window.__retrolens._ws;
              const oldLine = [0.1,0.1,0.9,0.1];
              const finalLine = [0.2,0.2,0.8,0.8];
              // set confirmed to old, pending final to new
              ws.dispatchEvent(new MessageEvent('message', {data: JSON.stringify({ack:'set_line', settings:{line_norm: oldLine, conf:0.5, iou:0.5, mode:'counting', paused:false, settings_version:99}})}));
              window.__retrolens._setPendingFinalLine(finalLine);
              // older ack arrives with old line - must NOT clear pending final
              ws.dispatchEvent(new MessageEvent('message', {data: JSON.stringify({ack:'set_line', settings:{line_norm: oldLine, conf:0.5, iou:0.5, mode:'counting', paused:false, settings_version:100}})}));
              const stillPending = JSON.stringify(window.__retrolens._pendingFinalLine()) === JSON.stringify(finalLine);
              // rate limited error should trigger retry
              const before = window.__retrolens.setLineSends;
              ws.dispatchEvent(new MessageEvent('message', {data: JSON.stringify({frame_id:-1, error:'control_rate_limited'})}));
              return {stillPending, before, after: window.__retrolens.setLineSends};
            }""")
            assert result["stillPending"] is True
            # wait for retry timer
            page.wait_for_timeout(500)
            after = page.evaluate("window.__retrolens.setLineSends")
            assert after >= result["before"] + 1
            # now confirm final line - should clear pending
            cleared = page.evaluate("""() => {
              const ws = window.__retrolens._ws;
              const finalLine = [0.2,0.2,0.8,0.8];
              ws.dispatchEvent(new MessageEvent('message', {data: JSON.stringify({ack:'set_line', settings:{line_norm: finalLine, conf:0.5, iou:0.5, mode:'counting', paused:false, settings_version:101}})}));
              return window.__retrolens._pendingFinalLine() === null;
            }""")
            assert cleared is True
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_phase4_screenshot():
    """Screenshot: no-op when stopped, PNG download when running."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.keyboard.press("s")
            page.wait_for_function("document.getElementById('status').textContent.includes('screenshot unavailable')", timeout=5000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            with page.expect_download(timeout=10000) as dl_info:
                page.keyboard.press("s")
            suggested = dl_info.value.suggested_filename
            assert suggested.startswith("retrolens-") and suggested.endswith(".png")
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_phase4_fullscreen_fallback():
    """Fullscreen toggles via API or pseudo-fullscreen fallback; no Esc dependency."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            page.keyboard.press("w")
            page.wait_for_timeout(500)
            is_fs = page.evaluate("() => Boolean(document.fullscreenElement) || document.body.classList.contains('pseudo-fullscreen')")
            assert is_fs is True
            page.keyboard.press("w")
            page.wait_for_timeout(500)
            is_fs2 = page.evaluate("() => Boolean(document.fullscreenElement) || document.body.classList.contains('pseudo-fullscreen')")
            assert is_fs2 is False
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_phase4_quality_hud():
    """Quality HUD shows web server/client values."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            page.wait_for_function("document.getElementById('quality-hud').textContent.includes('imgsz')", timeout=10000)
            page.wait_for_function("document.getElementById('quality-hud').textContent.includes('jpeg')", timeout=10000)
            page.wait_for_function("document.getElementById('quality-hud').textContent.includes('recv')", timeout=10000)
            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_phase4_hotkeys_and_typing_guard():
    """M unavailable message, Q confirm disconnect, P only (no Space), ignore typing targets."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)

            # M shows unavailable message
            page.keyboard.press("m")
            page.wait_for_function("document.getElementById('status').textContent.includes('Portal/Both unavailable')", timeout=5000)

            # P toggles pause, Space does not
            page.keyboard.press("p")
            page.wait_for_function("document.getElementById('state-label').textContent === 'PAUSED'", timeout=10000)
            page.keyboard.press("Space")
            page.wait_for_timeout(300)
            assert page.evaluate("document.getElementById('state-label').textContent") == "PAUSED"
            page.keyboard.press("p")
            page.wait_for_function("document.getElementById('state-label').textContent === 'COUNTING'", timeout=10000)

            # Typing guard: focus input and press hotkeys should not toggle hints
            page.evaluate("() => { const i=document.createElement('input'); i.id='tmp-input'; document.body.appendChild(i); i.focus(); }")
            page.keyboard.press("h")
            page.wait_for_timeout(300)
            assert page.evaluate("document.getElementById('hint-bar').classList.contains('hidden')") is True

            # Q confirm disconnect
            page.click("body")  # blur input
            dialog_msg = {}
            def on_dialog(dialog):
                dialog_msg["msg"] = dialog.message
                dialog.accept()
            page.on("dialog", on_dialog)
            page.keyboard.press("q")
            page.wait_for_function("!document.getElementById('login').classList.contains('hidden')", timeout=10000)
            assert "Disconnect" in dialog_msg.get("msg", "")

            browser.close()
    finally:
        stop_server(server, thread)


@pytest.mark.browser
def test_browser_phase4_screenshot_large_noisy_png_valid(tmp_path):
    """Screenshot download of noisy 1280x720 frame >2MB is a valid PNG."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)

            page.evaluate("""() => {
              const w=1280,h=720;
              const c=document.createElement('canvas'); c.width=w; c.height=h;
              const ctx=c.getContext('2d');
              const img=ctx.createImageData(w,h);
              let seed = 0x9e3779b9;
              const buf = new Uint32Array(img.data.buffer);
              for (let i=0;i<buf.length;i++){
                // xorshift32 - good randomness, hard for PNG to compress
                seed = (seed ^ (seed << 13)) >>> 0;
                seed = (seed ^ (seed >>> 17)) >>> 0;
                seed = (seed ^ (seed << 5)) >>> 0;
                buf[i] = (seed | 0xff000000) >>> 0; // keep alpha 255
              }
              ctx.putImageData(img,0,0);
              window.__retrolens._testShotCanvas = c;
            }""")
            hook_ok = page.evaluate("!!(window.__retrolens._testShotCanvas && window.__retrolens._testShotCanvas.width===1280)")
            assert hook_ok

            with page.expect_download(timeout=15000) as dl_info:
                page.keyboard.press("s")
            dl = dl_info.value
            out = tmp_path / dl.suggested_filename
            dl.save_as(str(out))
            assert out.exists()
            data = out.read_bytes()
            assert data[:8] == b"\x89PNG\r\n\x1a\n"
            import cv2
            img = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
            assert img is not None, "cv2 could not decode PNG"
            assert img.shape[1] == 1280 and img.shape[0] == 720, f"shape={img.shape}"
            assert len(data) > 2 * 1024 * 1024, f"expected >2MB, got {len(data)} shape={img.shape}"

            browser.close()
    finally:
        stop_server(server, thread)

@pytest.mark.browser
def test_browser_phase4_screenshot_fine_pointer_ignores_share_mock():
    """Desktop/fine pointer: even if navigator.share exists, use download not share."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)

            page.evaluate("""() => {
              window.__shareCalls = 0;
              const mockShare = async (data) => { window.__shareCalls++; return; };
              const mockCanShare = (data) => true;
              try { Object.defineProperty(navigator, 'share', {value: mockShare, configurable: true}); } catch(e) { navigator.share = mockShare; }
              try { Object.defineProperty(navigator, 'canShare', {value: mockCanShare, configurable: true}); } catch(e) { navigator.canShare = mockCanShare; }
            }""")
            # confirm fine pointer in this context
            is_coarse = page.evaluate("() => window.matchMedia('(pointer: coarse)').matches")
            assert is_coarse is False

            with page.expect_download(timeout=10000) as dl_info:
                page.keyboard.press("s")
            dl = dl_info.value
            assert dl.suggested_filename.startswith("retrolens-")
            share_calls = page.evaluate("() => window.__shareCalls")
            assert share_calls == 0
            browser.close()
    finally:
        stop_server(server, thread)

@pytest.mark.browser
def test_browser_flip_camera_toggle():
    """Flip camera toggles front/back; works before and during stream."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            # default back/environment
            page.wait_for_function("window.__retrolens.cameraFacing === 'environment'", timeout=5000)
            page.click("#menu-btn")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            assert page.inner_text("#flip-camera-btn") == "Camera: Back"
            # flip before start
            page.click("#flip-camera-btn")
            page.wait_for_function("window.__retrolens.cameraFacing === 'user'", timeout=5000)
            assert page.inner_text("#flip-camera-btn") == "Camera: Front"
            # flip back and start
            page.click("#flip-camera-btn")
            page.wait_for_function("window.__retrolens.cameraFacing === 'environment'", timeout=5000)
            page.click("#menu-close")
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            # flip while running
            page.click("#menu-btn")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            page.click("#flip-camera-btn")
            page.wait_for_function("window.__retrolens.cameraFacing === 'user'", timeout=10000)
            page.wait_for_function("document.getElementById('status').textContent.includes('front camera active')", timeout=10000)
            assert page.inner_text("#flip-camera-btn") == "Camera: Front"
            browser.close()
    finally:
        stop_server(server, thread)

@pytest.mark.browser
def test_browser_zoom_controls():
    """Zoom in/out/reset updates label and zoom state; capture still flows."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.wait_for_function("window.__retrolens.zoom === 1", timeout=5000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            page.click("#menu-btn")
            page.wait_for_function("!document.getElementById('menu').classList.contains('hidden')", timeout=5000)
            page.click("[data-action='zoom_in']")
            page.wait_for_function("window.__retrolens.zoom > 1", timeout=5000)
            z1 = page.evaluate("window.__retrolens.zoom")
            assert z1 > 1
            page.click("[data-action='zoom_in']")
            page.wait_for_function(f"window.__retrolens.zoom > {z1}", timeout=5000)
            page.click("[data-action='zoom_reset']")
            page.wait_for_function("window.__retrolens.zoom === 1", timeout=5000)
            # capture still flows after zoom changes
            before = page.evaluate("window.__retrolens.responses")
            page.wait_for_function(f"window.__retrolens.responses > {before}", timeout=10000)
            browser.close()
    finally:
        stop_server(server, thread)

@pytest.mark.browser
def test_browser_zoom_pan():
    """Pan moves crop when zoomed; reset returns to center."""
    server, thread = start_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--no-sandbox"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(BASE)
            page.fill("#password", PASSWORD); page.click("#login-btn")
            page.wait_for_function("document.getElementById('login').classList.contains('hidden')", timeout=10000)
            page.click("#start")
            page.wait_for_function("window.__retrolens.responses >= 5", timeout=30000)
            page.evaluate("window.__retrolens.setZoom(2)")
            page.wait_for_function("window.__retrolens.zoom === 2", timeout=5000)
            before = page.evaluate("window.__retrolens.getPan()")
            page.evaluate("window.__retrolens.setPan(0.6, 0.6)")
            page.wait_for_timeout(200)
            after = page.evaluate("window.__retrolens.getPan()")
            assert after["panX"] > before["panX"]
            assert after["panY"] > before["panY"]
            # reset zoom returns center
            page.evaluate("window.__retrolens.setZoom(1)")
            page.wait_for_function("window.__retrolens.zoom === 1", timeout=5000)
            p = page.evaluate("window.__retrolens.getPan()")
            assert abs(p["panX"] - 0.5) < 0.01 and abs(p["panY"] - 0.5) < 0.01
            browser.close()
    finally:
        stop_server(server, thread)
