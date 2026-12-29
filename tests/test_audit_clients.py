"""Audit regression tests for Wave 1 Track 3 (User-Facing Clients: Web, macOS, JUCE, Packaging)."""

from __future__ import annotations

import asyncio
import struct
import threading
import time
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from starlette.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


@pytest.fixture(scope="module")
def web_client():
    import oram.web.server as srv

    srv._DASHBOARD_TOKEN = ""
    srv.app.state.mock_audio = True
    with TestClient(srv.app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        yield client


class TestWebSecurityHeaders:
    """C7: Security headers on dashboard HTML, API, and error responses."""

    def test_security_headers_on_root_and_api(self, web_client):
        for path in ("/", "/api/state"):
            resp = web_client.get(path)
            assert resp.status_code == 200
            assert resp.headers.get("x-frame-options") == "DENY"
            assert resp.headers.get("x-content-type-options") == "nosniff"
            csp = resp.headers.get("content-security-policy", "")
            assert "frame-ancestors 'none'" in csp
            assert "default-src 'self'" in csp
            assert "script-src 'self'" in csp

    def test_security_headers_present_on_401(self):
        import oram.web.server as srv

        srv._DASHBOARD_TOKEN = "test-header-token"
        try:
            client = TestClient(srv.app, base_url="http://127.0.0.1", raise_server_exceptions=False)
            resp = client.get("/api/state")
            assert resp.status_code == 401
            assert resp.headers.get("x-frame-options") == "DENY"
            assert resp.headers.get("x-content-type-options") == "nosniff"
            assert "frame-ancestors 'none'" in resp.headers.get("content-security-policy", "")
        finally:
            srv._DASHBOARD_TOKEN = ""


class TestWebEventLoopUnblocking:
    """C5: Sync _runtime routes run off the event loop via asyncio.to_thread."""

    def test_six_sync_routes_use_to_thread(self, monkeypatch):
        import oram.web.server as srv

        loop_threads: list[int] = []
        call_threads: list[int] = []

        def record_thread(ret):
            def _fn(*args, **kwargs):
                call_threads.append(threading.get_ident())
                return ret
            return _fn

        fake_runtime = MagicMock()
        fake_runtime.set_loop_region.side_effect = record_thread({"status": "ok"})
        fake_runtime.set_loop_fades.side_effect = record_thread({"status": "ok"})
        fake_runtime.set_inpaint_regions.side_effect = record_thread({"status": "ok"})
        fake_runtime.set_playback_reverse.side_effect = record_thread({"status": "ok", "enabled": True})
        fake_runtime.record_start.side_effect = record_thread({"status": "ok"})
        fake_runtime.toggle_auto_listen.side_effect = record_thread({"status": "ok", "auto_listen": True})
        monkeypatch.setattr(srv, "_runtime", fake_runtime)

        async def invoke_all():
            loop_threads.append(threading.get_ident())
            await srv.set_loop_region(srv.LoopRegionRequest(target=1, start_pct=10, end_pct=50))
            await srv.set_loop_fades(srv.LoopFadeRequest(target=1, fade_in_pct=5, fade_out_pct=5))
            await srv.set_inpaint_regions(srv.InpaintRegionsRequest(target=1, regions=[]))
            await srv.set_playback_reverse(srv.PlaybackReverseRequest(target=1, enabled=True))
            await srv.start_recording(srv.RecordRequest(target=1))
            await srv.toggle_auto_listen()

        asyncio.run(invoke_all())
        assert len(call_threads) == 6
        assert all(tid != loop_threads[0] for tid in call_threads)

    def test_ws_fader_not_blocked_by_slow_command(self, web_client, monkeypatch):
        import oram.web.server as srv

        assert srv._runtime is not None
        srv._runtime.reset_audio_state()
        layer = srv._runtime.layers.layers[0]
        srv._runtime.layers.assign_buffer(layer, np.zeros((4800, 2), dtype=np.float32))

        started = threading.Event()
        release = threading.Event()
        fader_applied = threading.Event()
        orig_command = srv._runtime.command
        orig_set_volume = srv._runtime.set_volume

        def slow_command(text, provider="", model="auto"):
            if text == "slow_test_cmd":
                started.set()
                release.wait(timeout=3.0)
                return {"status": "ok", "message": "slow finished"}
            return orig_command(text, provider, model)

        def tracked_set_volume(target, value, gesture=None):
            res = orig_set_volume(target, value, gesture=gesture)
            if target == 1 and abs(float(value) - 0.42) < 1e-3:
                fader_applied.set()
            return res

        monkeypatch.setattr(srv._runtime, "command", slow_command)
        monkeypatch.setattr(srv._runtime, "set_volume", tracked_set_volume)

        with web_client.websocket_connect("ws://127.0.0.1/ws") as ws:
            ws.receive_json()  # initial state frame
            ws.send_json({"type": "command", "text": "slow_test_cmd"})
            assert started.wait(timeout=2.0), "slow command did not start"

            # Send a fader move while slow_test_cmd is still blocked!
            ws.send_json({"type": "fader", "layer": 1, "param": "volume", "value": 0.42, "gesture": "g1"})
            assert fader_applied.wait(timeout=1.0), "fader frame stalled behind slow WS command"
            assert abs(layer.volume - 0.42) < 1e-3

            release.set()
            deadline = time.monotonic() + 3.0
            got_reply = False
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg.get("type") == "command_result":
                    assert msg["message"] == "slow finished"
                    got_reply = True
                    break
            assert got_reply

        srv._runtime.reset_audio_state()

    def test_ws_invalid_listen_route_returns_error_keeps_worker_alive_and_cleans_up(self, web_client):
        import oram.web.server as srv

        assert srv._runtime is not None
        srv._runtime.reset_audio_state()
        connections_before = len(srv._connections)
        gates_before = len(srv._state_gates)

        with web_client.websocket_connect("ws://127.0.0.1/ws") as ws:
            ws.receive_json()  # initial state frame
            # Wait briefly for ASGI server thread to register socket after sending first frame.
            reg_deadline = time.monotonic() + 2.0
            while time.monotonic() < reg_deadline and len(srv._connections) < connections_before + 1:
                time.sleep(0.01)
            assert len(srv._connections) == connections_before + 1
            assert len(srv._state_gates) == gates_before + 1

            # Invalid listen route raises ValidationError inside the worker task
            ws.send_json({"type": "listen", "target": "selected", "route": "bogus_invalid_route"})
            # Immediately queue a valid command on the same socket
            ws.send_json({"type": "command", "text": "select layer 2"})

            listen_err = None
            cmd_reply = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and (listen_err is None or cmd_reply is None):
                msg = ws.receive_json()
                if msg.get("type") == "listen_result":
                    listen_err = msg
                elif msg.get("type") == "command_result":
                    cmd_reply = msg

            assert listen_err is not None, "invalid listen route did not return an error frame"
            assert listen_err.get("status") == "error"
            assert listen_err.get("error") == "invalid_request"
            assert cmd_reply is not None, "worker died and stranded subsequent command"
            assert cmd_reply.get("status") == "ok"
            assert srv._runtime.layers.selected == 1

        # Disconnecting must unregister the socket even after worker errors
        assert len(srv._connections) == connections_before
        assert len(srv._state_gates) == gates_before
        assert not srv._state_sends
        srv._runtime.reset_audio_state()

    def test_ws_disconnect_unregisters_socket_even_if_worker_raises_unexpected_error(
        self, web_client, monkeypatch,
    ):
        import oram.web.server as srv

        assert srv._runtime is not None
        connections_before = len(srv._connections)
        gates_before = len(srv._state_gates)

        async def exploding_handler(_ws, _msg):
            raise RuntimeError("boom inside worker")

        monkeypatch.setattr(srv, "_handle_ws_message", exploding_handler)

        with web_client.websocket_connect("ws://127.0.0.1/ws") as ws:
            ws.receive_json()
            ws.send_json({"type": "command", "text": "select layer 3"})
            deadline = time.monotonic() + 3.0
            err_reply = None
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg.get("type") == "command_result":
                    err_reply = msg
                    break
            assert err_reply is not None
            assert err_reply.get("status") == "error"

        assert len(srv._connections) == connections_before
        assert len(srv._state_gates) == gates_before
        assert not srv._state_sends


class TestPackagingAndClientHygiene:
    """C7: Dependencies, logos, dead SwiftUI views, CI dedup, and JUCE detach preservation."""

    def test_pyproject_cleaned_and_preserves_multipart(self):
        pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = pyproject["project"]["dependencies"]
        extras = pyproject["project"]["optional-dependencies"]

        assert any(dep.startswith("python-multipart") for dep in deps)
        assert not any(dep.startswith("opentelemetry-api") for dep in deps)
        assert not any(dep.startswith("httpx2") for dep in extras.get("dev", []))
        assert not any(dep.startswith("filelock") for dep in extras.get("stt", []))
        assert extras.get("web") == []

    def test_logos_right_sized(self):
        mac_logo = PROJECT_ROOT / "apps/macos/Sources/ORAMApp/Resources/logo-oram.png"
        web_logo = PROJECT_ROOT / "src/oram/web/static/logo-oram.png"
        assert _png_dimensions(mac_logo) == (256, 256)
        assert _png_dimensions(web_logo) == (128, 128)

    def test_dead_swiftui_views_removed_and_sound_detail_preserved(self):
        views_dir = PROJECT_ROOT / "apps/macos/Sources/ORAMApp/Views"
        dead_views = [
            "EngineStatusView.swift",
            "GeneratorView.swift",
            "ListeningView.swift",
            "RecorderView.swift",
            "WaveformView.swift",
            "WelcomeView.swift",
        ]
        for filename in dead_views:
            assert not (views_dir / filename).exists(), f"dead view still present: {filename}"

        library_view = (views_dir / "LibraryView.swift").read_text(encoding="utf-8")
        assert "struct SoundDetail: View" in library_view

    def test_ci_script_delegates_to_check_script(self):
        ci_script = (PROJECT_ROOT / "scripts/ci.sh").read_text(encoding="utf-8")
        assert "check.sh" in ci_script

    def test_juce_cancel_placement_preserves_local_detach(self):
        daemon_client = (PROJECT_ROOT / "plugins/oram-plugin/Source/OramDaemonClient.cpp").read_text(encoding="utf-8")
        editor = (PROJECT_ROOT / "plugins/oram-plugin/Source/PluginEditor.cpp").read_text(encoding="utf-8")
        assert "/cancel" not in daemon_client
        assert 'requestCommand ("cancel placement")' in editor
