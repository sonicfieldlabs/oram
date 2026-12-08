"""Phase 0 trust/safety regressions: localhost servers, daemon lifecycle,
credential deletion, redaction and the LLM CLI adapter."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from oram.config import OramConfig
from oram_daemon.metadata import (
    DaemonAlreadyRunningError,
    acquire_instance_lock,
    bind_listening_socket,
    remove_daemon_metadata,
    write_daemon_metadata,
)
from oram_daemon.server import LocalOramService, create_app, watch_parent_process
from oram_library import OramLibrary
from oram_security.credentials import MemoryCredentialStore
from oram_security.local_http import is_loopback_host, is_loopback_origin
from oram_security.redaction import redact_text

LOCAL = "http://127.0.0.1"


def _service(tmp_path, credentials=None):
    return LocalOramService(
        OramConfig(mock_audio=True, session_dir=tmp_path / "sessions"),
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(credentials or {}),
        mock_audio=True,
    )


# ── loopback helpers ──


@pytest.mark.parametrize(
    "host, expected",
    [
        ("127.0.0.1:8765", True),
        ("localhost", True),
        ("LOCALHOST:3333", True),
        ("[::1]:8765", True),
        ("attacker.example:8765", False),
        ("127.0.0.1.attacker.example", False),
        ("", False),
        (None, False),
    ],
)
def test_is_loopback_host(host, expected):
    assert is_loopback_host(host) is expected


@pytest.mark.parametrize(
    "origin, expected",
    [
        (None, True),
        ("http://localhost:3333", True),
        ("http://127.0.0.1:8765", True),
        ("https://attacker.example", False),
        ("null", False),
        ("file://", False),
    ],
)
def test_is_loopback_origin(origin, expected):
    assert is_loopback_origin(origin) is expected


# ── daemon auth / host / origin ──


def test_daemon_reads_require_token(tmp_path):
    app = create_app(_service(tmp_path, {"elevenlabs": "unit-test-key"}), auth_token="daemon-token")
    with TestClient(app, base_url=LOCAL, raise_server_exceptions=False) as client:
        assert client.get("/health").status_code == 200
        for path in ("/state", "/providers", "/credentials/status", "/library/sounds", "/devices"):
            assert client.get(path).status_code == 401, path
        ok = client.get("/state", headers={"Authorization": "Bearer daemon-token"})
        assert ok.status_code == 200
        wrong = client.get("/state", headers={"Authorization": "Bearer daemon-tokeN"})
        assert wrong.status_code == 401


@pytest.mark.parametrize("token", ["", "daemon-token"])
def test_daemon_rejects_rebound_host_and_foreign_origin(tmp_path, token):
    app = create_app(_service(tmp_path), auth_token=token)
    auth = {"Authorization": f"Bearer {token}"} if token else {}
    with TestClient(app, base_url=LOCAL, raise_server_exceptions=False) as client:
        rebound = client.get("/health", headers={"host": "attacker.example:8765"})
        assert rebound.status_code == 403
        foreign = client.post(
            "/command",
            json={"text": "select layer 1"},
            headers={**auth, "origin": "https://attacker.example"},
        )
        assert foreign.status_code == 403
        native = client.post("/command", json={"text": "select layer 1"}, headers=auth)
        assert native.status_code == 200


def test_daemon_websocket_checks_origin_and_token(tmp_path):
    app = create_app(_service(tmp_path), auth_token="daemon-token")
    with TestClient(app, base_url=LOCAL, raise_server_exceptions=False) as client:
        with pytest.raises(WebSocketDisconnect) as foreign:
            with client.websocket_connect(
                "ws://127.0.0.1/ws?token=daemon-token", headers={"origin": "https://attacker.example"}
            ) as ws:
                ws.receive_text()
        assert foreign.value.code == 4003
        with pytest.raises(WebSocketDisconnect) as unauthorized:
            with client.websocket_connect("ws://127.0.0.1/ws?token=nope") as ws:
                ws.receive_text()
        assert unauthorized.value.code == 4001
        with client.websocket_connect("ws://127.0.0.1/ws?token=daemon-token") as ws:
            assert "layers" in json.loads(ws.receive_text())


# ── credentials ──


def test_daemon_credential_delete_removes_key(tmp_path):
    service = _service(tmp_path, {"elevenlabs": "unit-test-key"})
    app = create_app(service, auth_token="")
    with TestClient(app, base_url=LOCAL, raise_server_exceptions=False) as client:
        assert client.get("/credentials/status").json()["elevenlabs"]["configured"] is True
        deleted = client.post("/credentials/delete", json={"provider": "ElevenLabs"})
        assert deleted.status_code == 200
        assert deleted.json() == {"status": "ok", "provider": "elevenlabs", "configured": False}
        assert client.get("/credentials/status").json()["elevenlabs"]["configured"] is False
        assert service.config.elevenlabs_api_key == ""
        unknown = client.post("/credentials/delete", json={"provider": "../etc"})
        assert unknown.json()["status"] == "error"


def test_daemon_credential_set_rejects_unknown_provider(tmp_path):
    app = create_app(_service(tmp_path), auth_token="")
    with TestClient(app, base_url=LOCAL, raise_server_exceptions=False) as client:
        response = client.post("/credentials/set", json={"provider": "bogus", "value": "x"})
        assert response.json()["status"] == "error"


# ── lifecycle ──


def test_daemon_shutdown_endpoint(tmp_path):
    app = create_app(_service(tmp_path), auth_token="daemon-token")
    calls: list[bool] = []
    with TestClient(app, base_url=LOCAL, raise_server_exceptions=False) as client:
        auth = {"Authorization": "Bearer daemon-token"}
        assert client.post("/shutdown").status_code == 401
        assert client.post("/shutdown", headers=auth).status_code == 409
        app.state.request_shutdown = lambda: calls.append(True)
        assert client.post("/shutdown", headers=auth).json() == {"status": "ok"}
    assert calls == [True]


def test_metadata_is_private_atomic_and_owner_removed(tmp_path):
    path = tmp_path / "support" / "oram-daemon.json"
    write_daemon_metadata(
        host="127.0.0.1", port=1234, version="0.0.0", auth_token_configured=True,
        token="secret-token", metadata_path=path, parent_pid=42,
    )
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in path.parent.iterdir()] == ["oram-daemon.json"]
    data = json.loads(path.read_text())
    assert data["pid"] == os.getpid() and data["parent_pid"] == 42

    assert remove_daemon_metadata(path, pid=os.getpid() + 1) is False
    assert path.exists()
    assert remove_daemon_metadata(path) is True
    assert not path.exists()


def test_single_instance_lock(tmp_path):
    lock_path = tmp_path / "oram-daemon.lock"
    held = acquire_instance_lock(lock_path)
    try:
        with pytest.raises(DaemonAlreadyRunningError):
            acquire_instance_lock(lock_path)
    finally:
        held.close()
    acquire_instance_lock(lock_path).close()


def test_bind_listening_socket_picks_port():
    sock = bind_listening_socket("127.0.0.1", 0)
    try:
        assert sock.getsockname()[1] > 0
    finally:
        sock.close()


def test_parent_watch_fires_when_parent_exits():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
    fired = threading.Event()
    watch_parent_process(child.pid, fired.set)
    child.wait()
    assert fired.wait(5.0)


# ── dashboard ──


def test_dashboard_rejects_rebound_host(monkeypatch):
    monkeypatch.delenv("ORAM_DASHBOARD_TOKEN", raising=False)
    import oram.web.server as srv

    srv._DASHBOARD_TOKEN = ""
    srv.app.state.allow_lan = False
    client = TestClient(srv.app, base_url=LOCAL, raise_server_exceptions=False)
    assert client.get("/api/devices", headers={"host": "attacker.example:3333"}).status_code == 403
    assert client.get("/", headers={"host": "attacker.example:3333"}).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "ws://127.0.0.1/ws", headers={"host": "attacker.example:3333", "origin": "http://attacker.example:3333"}
        ) as ws:
            ws.receive_text()


def test_dashboard_mock_audio_flag_honoured_outside_pytest(monkeypatch):
    import oram.web.server as srv
    from oram.audio.engine import MockAudioEngine

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(srv.app.state, "mock_audio", True, raising=False)
    engine = srv._create_runtime(OramConfig()).engine
    assert isinstance(engine, MockAudioEngine)


# ── redaction ──


@pytest.mark.parametrize(
    "text",
    ["a brisk-sounding texture", "error: model_not_found", "bad channel_configuration value"],
)
def test_redaction_leaves_ordinary_words(text):
    assert redact_text(text) == text


@pytest.mark.parametrize(
    "secret",
    [
        "sk_" + "a1" * 24,  # ElevenLabs
        "sk-" + "Ab3" * 16,  # Stability
        "hf_" + "Zx9" * 10,  # Hugging Face
        "r8_" + "Qw7" * 10,  # Replicate
    ],
)
def test_redaction_masks_provider_key_shapes(secret):
    assert secret not in redact_text(f"provider said {secret} was invalid")


# ── LLM CLI adapter ──


def test_llm_adapter_never_picks_opencode_implicitly(monkeypatch):
    from oram.agent import llm_adapter

    monkeypatch.setattr(llm_adapter.shutil, "which", lambda tool: f"/usr/bin/{tool}" if tool == "opencode" else None)
    assert llm_adapter.LLMCliAdapter(backend="codex").is_available is False
    assert llm_adapter.LLMCliAdapter(backend="auto").is_available is False
    assert llm_adapter.LLMCliAdapter(backend="opencode")._cli_tool == "opencode"


def test_llm_adapter_complete_uses_sandboxed_codex_in_empty_dir(monkeypatch, tmp_path):
    from oram.agent import llm_adapter

    monkeypatch.setattr(llm_adapter.shutil, "which", lambda tool: "/usr/bin/codex" if tool == "codex" else None)
    seen: dict = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["cwd"] = kwargs.get("cwd")
        seen["listing"] = os.listdir(kwargs["cwd"])
        return subprocess.CompletedProcess(cmd, 0, stdout="a warm drone", stderr="")

    monkeypatch.setattr(llm_adapter.subprocess, "run", fake_run)
    adapter = llm_adapter.LLMCliAdapter(backend="codex")
    assert adapter.complete("describe this sound") == "a warm drone"
    assert seen["cmd"][:4] == ["codex", "exec", "--sandbox", "read-only"]
    assert seen["listing"] == []
    assert seen["cwd"] != os.getcwd()
