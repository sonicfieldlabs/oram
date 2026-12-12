"""tests for the local daemon API."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from starlette.testclient import TestClient

from oram.config import OramConfig
from oram_daemon.server import GenerateRequest, LocalOramService, PluginGenerateRequest, create_app
from oram_library import OramLibrary
from oram_security.credentials import MemoryCredentialStore


def _wav_bytes(sample_rate: int = 48000) -> bytes:
    import soundfile as sf

    buf = BytesIO()
    audio = np.zeros((sample_rate // 20, 2), dtype=np.float32)
    sf.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


def test_daemon_generation_requests_default_to_auto_model():
    assert GenerateRequest(prompt="quiet room tone").model == "auto"
    assert PluginGenerateRequest(prompt="quiet room tone").model == "auto"


def test_daemon_health_state_and_generate_no_secrets(tmp_path):
    secret = "unit-test-provider-key"
    cfg = OramConfig(mock_audio=True, session_dir=tmp_path / "sessions")
    service = LocalOramService(
        cfg,
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore({"elevenlabs": secret}),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        state = client.get("/state").json()
        assert secret not in str(state)
        assert "api_key" not in str(state).lower()

        status = client.get("/credentials/status").json()
        assert status["elevenlabs"]["configured"] is True
        assert secret not in str(status)

        generated = client.post(
            "/generate",
            json={"prompt": "distant room tone", "duration": 0.5, "model": "local-mock"},
        )
        assert generated.status_code == 200
        data = generated.json()
        assert data["status"] == "ok"
        assert data["sound"]["id"].startswith("oram_sound_")

        sounds = client.get("/library/sounds").json()
        assert len(sounds["sounds"]) == 1


def test_daemon_auth_blocks_mutations(tmp_path):
    service = LocalOramService(
        OramConfig(mock_audio=True, session_dir=tmp_path / "sessions"),
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    app = create_app(service, auth_token="daemon-token")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        assert client.get("/health").status_code == 200
        blocked = client.post("/command", json={"text": "select layer 1"})
        assert blocked.status_code == 401
        allowed = client.post(
            "/command",
            json={"text": "select layer 1"},
            headers={"Authorization": "Bearer daemon-token"},
        )
        assert allowed.status_code == 200


def test_daemon_dashboard_control_endpoints(tmp_path):
    cfg = OramConfig(mock_audio=True, session_dir=tmp_path / "sessions")
    service = LocalOramService(
        cfg,
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        generated = client.post(
            "/generate",
            json={"prompt": "quiet machine", "duration": 0.5, "model": "local-mock"},
        )
        assert generated.status_code == 200

        state = client.get("/state").json()
        assert state["input_mode"] == "prompt"
        assert state["can_undo"] is True
        assert "input_level" in state
        assert state["layers"][0]["waveform_revision"] >= 1

        waveform = client.get("/waveform/1?points=80")
        assert waveform.status_code == 200
        waveform_data = waveform.json()
        assert waveform_data["points"] == 80
        assert waveform_data["revision"] == state["layers"][0]["waveform_revision"]
        assert "peaks" in waveform_data

        looped = client.post("/layer/loop-region", json={"target": 1, "start_pct": 10, "end_pct": 80})
        assert looped.status_code == 200
        loop_data = looped.json()
        assert loop_data["status"] == "ok"
        assert loop_data["loop_enabled"] is True

        fades = client.post("/layer/loop-fades", json={"target": 1, "fade_in_pct": 10, "fade_out_pct": 12})
        assert fades.status_code == 200
        faded_state = client.get("/state").json()
        assert faded_state["layers"][0]["loop_fade_in_pct"] == 10
        assert faded_state["layers"][0]["loop_fade_out_pct"] == 12

        reversed_playback = client.post("/layer/playback-reverse", json={"target": 1, "enabled": True})
        assert reversed_playback.status_code == 200
        assert client.get("/state").json()["layers"][0]["playback_reverse"] is True

        inpaint = client.post(
            "/layer/inpaint-regions",
            json={"target": 1, "regions": [{"start_pct": 20, "end_pct": 35}]},
        )
        assert inpaint.status_code == 200
        assert client.get("/state").json()["layers"][0]["inpaint_regions"][0]["start_pct"] == 20

        undo = client.post("/undo", json={})
        assert undo.status_code == 200
        assert client.get("/state").json()["layers"][0]["inpaint_regions"] == []

        redo = client.post("/redo", json={})
        assert redo.status_code == 200
        assert len(client.get("/state").json()["layers"][0]["inpaint_regions"]) == 1

        volume = client.post("/layer/volume", json={"target": 1, "volume": 0.5})
        assert volume.status_code == 200
        assert client.get("/state").json()["layers"][0]["volume"] == 0.5

        quiet_volume = client.post("/layer/volume", json={"target": 1, "volume": 0.009})
        assert quiet_volume.status_code == 200
        assert client.get("/state").json()["layers"][0]["volume"] == 0.009

        mute_volume = client.post("/layer/volume", json={"target": 1, "volume": 0})
        assert mute_volume.status_code == 200
        assert client.get("/state").json()["layers"][0]["volume"] == 0.0

        exported = client.post("/layer/export", json={"target": 1})
        assert exported.status_code == 200
        assert exported.json()["status"] == "ok"

        mode = client.post("/input-mode", json={"mode": "listen"})
        assert mode.status_code == 200
        mode_state = client.get("/state").json()
        assert mode_state["auto_listen"] is True
        assert mode_state["input_mode"] == "prompt"

        killed = client.post("/kill", json={})
        assert killed.status_code == 200
        killed_state = client.get("/state").json()
        assert all(layer["state"] == "empty" for layer in killed_state["layers"])
        assert killed_state["selected_layer"] == 1

        cleared = client.post("/layer/clear", json={"target": 1})
        assert cleared.status_code == 200
        assert client.get("/state").json()["layers"][0]["state"] == "empty"


def test_daemon_settings_restart_audio_and_accept_default_devices(tmp_path):
    cfg = OramConfig(mock_audio=True, session_dir=tmp_path / "sessions")
    service = LocalOramService(
        cfg,
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        resp = client.post(
            "/settings",
            json={"input_device": -1, "output_device": -1, "block_size": 256},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "audio engine restarted" in data["changes"]
        assert client.get("/state").json()["block_size"] == 256
        devices = client.get("/devices").json()
        assert devices["current_input"] is None
        assert devices["current_output"] is None
        assert devices["current_sample_rate"] == 44100
        assert devices["current_bit_depth"] == 24


def test_daemon_upload_layer_imports_audio(tmp_path):
    cfg = OramConfig(mock_audio=True, session_dir=tmp_path / "sessions")
    service = LocalOramService(
        cfg,
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        resp = client.post(
            "/layer/upload?target=3&filename=field_recording.wav",
            content=_wav_bytes(),
            headers={"Content-Type": "audio/wav"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["layer"] == 3

        state = client.get("/state").json()
        layer = state["layers"][2]
        assert layer["state"] == "active"
        assert layer["source_type"] == "imported"
        assert layer["duration"] > 0


def test_plugin_parse_does_not_mutate_daemon_state(tmp_path):
    service = LocalOramService(
        OramConfig(mock_audio=True, session_dir=tmp_path / "sessions"),
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        before = client.get("/state").json()
        parsed = client.post("/actions/parse", json={"text": "select layer 3"})
        after = client.get("/state").json()

        assert parsed.status_code == 200
        assert parsed.json()["action"] == {"action": "select_layer", "target": 3}
        assert before["selected_layer"] == after["selected_layer"] == 1


def test_plugin_generate_writes_library_without_assigning_layer(tmp_path):
    service = LocalOramService(
        OramConfig(mock_audio=True, session_dir=tmp_path / "sessions"),
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        generated = client.post(
            "/plugin/generate",
            json={"prompt": "quiet room tone", "duration": 0.5, "model": "local-mock"},
        )
        assert generated.status_code == 200
        data = generated.json()
        assert data["status"] == "ok"
        assert data["sound"]["id"].startswith("oram_sound_")

        state = client.get("/state").json()
        assert all(layer["state"] == "empty" for layer in state["layers"])

        sounds = client.get("/library/sounds").json()
        assert [sound["id"] for sound in sounds["sounds"]] == [data["sound"]["id"]]


def test_daemon_refreshes_stability_engine_from_credential_store(tmp_path):
    service = LocalOramService(
        OramConfig(mock_audio=True, session_dir=tmp_path / "sessions"),
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore({"stability": "unit-test-stability-key"}),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        providers = client.get("/providers").json()
        ids = {engine["id"] for engine in providers["engines"]}
        assert "stability-stable-audio-25" in ids
        status = client.get("/credentials/status").json()
        assert status["stability"]["configured"] is True
        assert "unit-test-stability-key" not in str(providers)


def test_daemon_websocket_streams_state(tmp_path):
    service = LocalOramService(
        OramConfig(mock_audio=True, session_dir=tmp_path / "sessions"),
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        with client.websocket_connect("ws://127.0.0.1/ws") as ws:
            state = ws.receive_json()
            assert state["version"]
            assert "layers" in state


def _daemon(tmp_path):
    cfg = OramConfig(mock_audio=True, session_dir=tmp_path / "sessions")
    service = LocalOramService(
        cfg,
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore({}),
        mock_audio=True,
    )
    return service, create_app(service, auth_token="")


def test_daemon_library_pages_and_deletes(tmp_path):
    service, app = _daemon(tmp_path)
    for index in range(3):
        service.library.store_sound(
            np.zeros((48, 2), dtype=np.float32), 48000, prompt=f"clip {index}", provider="local", model="m",
        )
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        page = client.get("/library/sounds", params={"limit": 2}).json()
        assert page["total"] == 3 and len(page["sounds"]) == 2 and page["offset"] == 0
        rest = client.get("/library/sounds", params={"limit": 2, "offset": 2}).json()
        assert len(rest["sounds"]) == 1
        assert client.get("/library/sounds", params={"q": "clip 1"}).json()["total"] == 1
        assert client.get("/library").json()["sounds_count"] == 3

        victim = page["sounds"][0]["id"]
        deleted = client.post(f"/library/sounds/{victim}/delete")
        assert deleted.status_code == 200 and deleted.json()["status"] == "ok"
        assert client.post(f"/library/sounds/{victim}/delete").status_code == 404
        assert client.get("/library").json()["sounds_count"] == 2


def test_daemon_pan_route_and_validation(tmp_path):
    service, app = _daemon(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        response = client.post("/layer/pan", json={"target": 2, "pan": -0.5})
        assert response.status_code == 200 and response.json()["pan"] == -0.5
        assert service.layers.layers[1].pan == -0.5
        assert client.post("/layer/pan", json={"target": 2, "pan": 3}).status_code == 422
        assert client.post("/layer/volume", json={"target": 99, "volume": 1}).status_code == 400


def test_meter_subscription_keeps_errors_and_structure(tmp_path, monkeypatch):
    service, app = _daemon(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        with client.websocket_connect("ws://127.0.0.1/ws?meters=1") as ws:
            first = ws.receive_json()
            assert first["version"] and "waveform" in first["layers"][0]
            monkeypatch.setattr(service.engine, "get_input_level", lambda: 0.625)
            meter = ws.receive_json()
            assert meter["type"] == "meters" and meter["input_level"] == 0.625
            assert "waveform" not in meter["layers"][0]
            service.engine.capture_error = "disconnected"
            assert ws.receive_json()["capture_error"] == "disconnected"
