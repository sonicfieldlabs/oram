"""Regression tests for Wave 1 Track 2 audit optimizations (R1-R7)."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from oram.agent.llm_adapter import ACTION_SCHEMA_PROMPT, LLMCliAdapter
from oram.archive import reader as archive_reader
from oram.archive import session as archive_session
from oram.archive.safety import safe_segment
from oram.command.parser import CommandParser
from oram.command.schemas import (
    ApplyEffectAction,
    GenerateLayerAction,
    OverdubAction,
    RemoveEffectAction,
    SetVolumeAction,
    UndoAction,
    UnknownAction,
)
from oram.config import ConfigError, OramConfig
from oram.service.history import SessionHistory
from oram.service.runtime import OramRuntime, layer_state
from oram.service.stable_audio import StableAudioRenderRequest
from oram.tui.app import OramTUI
from oram.types import Layer, LayerState
from oram_daemon.server import BearerAuthMiddleware, LocalOramService, create_app
from oram_library import OramLibrary
from oram_security.credentials import (
    MacOSKeychainCredentialStore,
    MemoryCredentialStore,
    test_provider_credential,
)
from oram_security.redaction import redact_text


def _subprocess_imports(code: str) -> set[str]:
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = f"{src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return set(json.loads(proc.stdout))


def _make_runtime(tmp_path: Path, **config_kwargs) -> OramRuntime:
    cfg = OramConfig(
        mock_audio=True,
        session_dir=tmp_path / "sessions",
        **config_kwargs,
    )
    return OramRuntime(cfg, mock_audio=True, library=OramLibrary(tmp_path / "library"))


def _make_service(tmp_path: Path, credentials: dict[str, str] | None = None, **config_kwargs):
    cfg = OramConfig(
        mock_audio=True,
        session_dir=tmp_path / "sessions",
        **config_kwargs,
    )
    return LocalOramService(
        cfg,
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(credentials or {}),
        mock_audio=True,
    )


# ── R1: Startup speed & lazy imports ──


def test_r1_runtime_import_does_not_pull_scipy_or_httpx():
    loaded = _subprocess_imports(
        "import json, sys, oram.service.runtime; print(json.dumps(list(sys.modules)))"
    )
    assert "scipy" not in loaded
    assert "httpx" not in loaded
    assert "oram.summon.mock" not in loaded


def test_r1_lazy_package_init_for_service_and_daemon():
    loaded_frames = _subprocess_imports(
        "import json, sys, oram.service.frames; print(json.dumps(list(sys.modules)))"
    )
    assert "oram.service.runtime" not in loaded_frames
    assert "scipy" not in loaded_frames
    assert "fastapi" not in loaded_frames

    loaded_meta = _subprocess_imports(
        "import json, sys, oram_daemon.metadata; print(json.dumps(list(sys.modules)))"
    )
    assert "oram_daemon.server" not in loaded_meta
    assert "fastapi" not in loaded_meta

    import oram.service as svc_pkg
    import oram_daemon as daemon_pkg
    from oram.command.result import ActionResult

    assert svc_pkg.OramRuntime is OramRuntime
    assert daemon_pkg.create_app is create_app
    assert "status_for_message" in svc_pkg.__all__
    assert "find_available_port" in daemon_pkg.__all__
    assert svc_pkg.status_for_message(ActionResult("ok")) == "ok"
    assert isinstance(daemon_pkg.find_available_port(), int)
    with pytest.raises(AttributeError):
        _ = svc_pkg.nonexistent_attr
    with pytest.raises(AttributeError):
        _ = daemon_pkg.nonexistent_attr

    # Public compatibility exports resolve lazily without pulling scipy or fastapi
    loaded_status = _subprocess_imports(
        "import json, sys; from oram.service import status_for_message; "
        "from oram.command.result import ActionResult; "
        "assert status_for_message(ActionResult('ok')) == 'ok'; "
        "print(json.dumps(list(sys.modules)))"
    )
    assert "scipy" not in loaded_status
    assert "fastapi" not in loaded_status

    loaded_port = _subprocess_imports(
        "import json, sys; from oram_daemon import find_available_port; "
        "p = find_available_port(); assert isinstance(p, int) and p > 0; "
        "print(json.dumps(list(sys.modules)))"
    )
    assert "scipy" not in loaded_port
    assert "fastapi" not in loaded_port
    assert "oram_daemon.server" not in loaded_port


def test_r1_jobs_import_skips_httpx_and_detects_timeout_lazily(tmp_path, monkeypatch):
    loaded = _subprocess_imports(
        "import json, sys, oram.command.jobs; print(json.dumps(list(sys.modules)))"
    )
    assert "httpx" not in loaded

    rt = _make_runtime(tmp_path)
    try:
        import httpx

        def boom(*_a, **_kw):
            raise RuntimeError("boom") from httpx.ReadTimeout("slow")

        monkeypatch.setattr(rt.router, "_call_engine", boom)
        reply = rt.generate("wind", wait=True)
        assert reply["state"] == "timed_out"
        assert reply["error"] == "timeout"
    finally:
        rt.shutdown()


def test_r1_standalone_credential_test_and_cli_no_service_boot(monkeypatch):
    missing_store = MemoryCredentialStore()
    assert test_provider_credential("elevenlabs", missing_store) == {
        "provider": "elevenlabs",
        "configured": False,
        "status": "missing",
    }

    store = MemoryCredentialStore({"elevenlabs": "sk_test123", "huggingface": "hf_test123"})
    assert test_provider_credential("huggingface", store)["status"] == "not_supported"

    import httpx

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: Mock(status_code=200))
    assert test_provider_credential("elevenlabs", store) == {
        "provider": "elevenlabs",
        "configured": True,
        "status": "ok",
    }

    # Verify CLI `oram credentials test` never boots LocalOramService
    from typer.testing import CliRunner

    import oram.__main__ as cli_mod
    import oram_daemon.server as daemon_srv

    monkeypatch.setattr(
        daemon_srv,
        "LocalOramService",
        Mock(side_effect=AssertionError("LocalOramService must not be booted")),
    )
    monkeypatch.setattr("oram_security.credentials.test_provider_credential", lambda p: {"status": "missing"})
    res = CliRunner().invoke(cli_mod.cli, ["credentials", "test", "elevenlabs"])
    assert res.exit_code == 0
    assert "elevenlabs: missing" in res.output


# ── R2: Unblock daemon event loop ──


def test_r2_sync_daemon_routes_run_in_worker_thread(tmp_path, monkeypatch):
    service = _make_service(tmp_path)
    audio = np.full((4410, 2), 0.1, dtype=np.float32)
    service.layers.assign_buffer(service.layers.layers[0], audio)

    to_thread_calls: list[str] = []
    real_to_thread = asyncio.to_thread

    async def tracked_to_thread(func, *args, **kwargs):
        to_thread_calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr("oram_daemon.server.asyncio.to_thread", tracked_to_thread)

    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/layer/loop-region", json={"target": 1, "start_pct": 10, "end_pct": 90}).status_code == 200
        assert client.post("/layer/loop-fades", json={"target": 1, "fade_in_pct": 5, "fade_out_pct": 5}).status_code == 200
        assert client.post("/layer/inpaint-regions", json={"target": 1, "regions": [{"start_pct": 20, "end_pct": 40}]}).status_code == 200
        assert client.post("/layer/playback-reverse", json={"target": 1, "enabled": True}).status_code == 200
        assert client.post("/layer/volume", json={"target": 1, "volume": 0.7}).status_code == 200
        assert client.post("/layer/pan", json={"target": 1, "pan": -0.25}).status_code == 200
        assert client.post("/input-mode", json={"mode": "audio"}).status_code == 200
        assert client.post("/auto-listen").status_code == 200

    expected = {
        "set_loop_region",
        "set_loop_fades",
        "set_inpaint_regions",
        "set_playback_reverse",
        "set_volume",
        "set_pan",
        "set_input_mode",
        "toggle_auto_listen",
    }
    assert expected.issubset(set(to_thread_calls))


# ── R3: Security & Keychain hardening ──


def test_r3_library_reveal_confines_paths_and_symlinks(tmp_path):
    lib = OramLibrary(tmp_path / "library")
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    # Direct outside path rejected before existence check
    with pytest.raises(PermissionError):
        lib.reveal(path=str(outside))
    with pytest.raises(PermissionError):
        lib.reveal(path=str(tmp_path / "does_not_exist_outside.txt"))

    # Escaping symlink inside library rejected
    escape_link = lib.root / "escape.txt"
    escape_link.symlink_to(outside)
    with pytest.raises(PermissionError):
        lib.reveal(path=str(escape_link))

    # Allowed root succeeds
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    session_file = sessions_dir / "session.json"
    session_file.write_text("{}", encoding="utf-8")
    assert lib.reveal(path=str(session_file), allowed_roots=(sessions_dir,)) == session_file.resolve()

    # Daemon route maps PermissionError -> 403
    service = _make_service(tmp_path)
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        resp = client.post("/library/reveal", json={"path": str(outside)})
        assert resp.status_code == 403
        assert resp.json()["error"] == "forbidden"


def test_r3_init_audio_path_confinement(tmp_path):
    rt = _make_runtime(tmp_path)
    try:
        # Path outside temp/session/library/export (e.g. /etc/hosts or parent outside temp)
        forbidden_path = "/etc/hosts"
        req = StableAudioRenderRequest(
            prompt="glass",
            mode="morph",
            model="stable-audio-3-local",
            init_audio_path=forbidden_path,
        )
        res = rt.stable_audio_render(req)
        assert res["status"] == "error"
        assert res["error"] == "forbidden"

        # Symlink inside session_dir pointing outside is also rejected
        rt.config.session_dir.mkdir(parents=True, exist_ok=True)
        link = rt.config.session_dir / "escape.wav"
        link.symlink_to("/etc/hosts")
        req_link = StableAudioRenderRequest(
            prompt="glass",
            mode="morph",
            model="stable-audio-3-local",
            init_audio_path=str(link),
        )
        res_link = rt.stable_audio_render(req_link)
        assert res_link["status"] == "error"
        assert res_link["error"] == "forbidden"
    finally:
        rt.shutdown()


def test_r3_keychain_has_secret_and_cleanup_on_errors(monkeypatch):
    store = MacOSKeychainCredentialStore(service="test.service")
    released: list[int] = []
    freed: list[int] = []

    fake_sec = MagicMock()
    fake_core = MagicMock()
    fake_core.CFRelease.side_effect = lambda ref: released.append(ref.value if hasattr(ref, "value") else ref)
    fake_sec.SecKeychainItemFreeContent.side_effect = lambda _a, ptr: freed.append(ptr.value)

    monkeypatch.setattr(store, "_security", lambda: fake_sec)
    monkeypatch.setattr(store, "_core_foundation", lambda: fake_core)

    # 1. has_secret uses include_password=False and releases item_ref
    seen_include: list[bool] = []

    def fake_find_ok(provider, *, include_password):
        seen_include.append(include_password)
        return 0, None, ctypes.c_void_p(0x1234)

    monkeypatch.setattr(store, "_find_item", fake_find_ok)
    assert store.has_secret("elevenlabs") is True
    assert seen_include == [False]
    assert released == [0x1234]

    # 2. set_secret releases non-null item_ref even on unexpected error status
    released.clear()
    monkeypatch.setattr(store, "_find_item", lambda p, include_password: (-1, None, ctypes.c_void_p(0x5678)))
    with pytest.raises(RuntimeError, match="failed to query"):
        store.set_secret("elevenlabs", "secret-val")
    assert released == [0x5678]

    # 3. _find_item frees password_data in finally even if ctypes.string_at raises
    monkeypatch.undo()
    monkeypatch.setattr(store, "_security", lambda: fake_sec)
    monkeypatch.setattr(store, "_core_foundation", lambda: fake_core)

    def fake_sec_find(_kc, _sl, _s, _al, _a, plen_ptr, pdata_ptr, item_ptr):
        ctypes.cast(plen_ptr, ctypes.POINTER(ctypes.c_uint32))[0] = 5
        ctypes.cast(pdata_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 0xCAFE
        ctypes.cast(item_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 0xBEEF
        return 0

    fake_sec.SecKeychainFindGenericPassword.side_effect = fake_sec_find
    monkeypatch.setattr(ctypes, "string_at", Mock(side_effect=RuntimeError("copy failed")))
    with pytest.raises(RuntimeError, match="copy failed"):
        store._find_item("elevenlabs", include_password=True)
    assert freed == [0xCAFE]


# ── R4: Grammar & LLM adapter fixes ──


def test_r4_grammar_remove_effect_and_generative_precedence():
    parser = CommandParser()

    # Explicit remove/undo <effect>
    a1 = parser.parse("remove reverb")
    assert isinstance(a1, RemoveEffectAction) and a1.effect == "reverb" and a1.target == "selected"

    a2 = parser.parse("undo delay layer 2")
    assert isinstance(a2, RemoveEffectAction) and a2.effect == "delay" and a2.target == 2

    a3 = parser.parse("remove low pass from layer 3")
    assert isinstance(a3, RemoveEffectAction) and a3.effect == "lowpass" and a3.target == 3

    a4 = parser.parse("undo last effect")
    assert isinstance(a4, RemoveEffectAction) and a4.effect == "last"

    # Plain undo stays UndoAction
    assert isinstance(parser.parse("undo"), UndoAction)
    assert isinstance(parser.parse("undo that"), UndoAction)

    # Anchored generative before unanchored transform
    g1 = parser.parse("generate a reverse cymbal swell")
    assert isinstance(g1, GenerateLayerAction) and "reverse cymbal swell" in g1.prompt

    g2 = parser.parse("create a darker atmospheric drone")
    assert isinstance(g2, GenerateLayerAction) and "darker atmospheric drone" in g2.prompt

    g3 = parser.parse("summon a slower metallic rain")
    assert isinstance(g3, GenerateLayerAction)

    # Explicit FX commands starting with "add" still map to ApplyEffectAction
    fx1 = parser.parse("add reverb")
    assert isinstance(fx1, ApplyEffectAction) and fx1.effect == "reverb"
    fx2 = parser.parse("add delay")
    assert isinstance(fx2, ApplyEffectAction) and fx2.effect == "delay"
    fx3 = parser.parse("add fuzz")
    assert isinstance(fx3, ApplyEffectAction) and fx3.effect == "distortion" and fx3.parameters.character == "fuzz"


def test_r4_grammar_add_effects_do_not_dispatch_generation():
    parser = CommandParser()

    # Effects prefixed with "add" MUST route to ApplyEffectAction, never GenerateLayerAction
    fade_out = parser.parse("add fade out to layer 2")
    assert isinstance(fade_out, ApplyEffectAction)
    assert fade_out.effect == "fade_out" and fade_out.target == 2

    pitch_up = parser.parse("add pitch +2")
    assert isinstance(pitch_up, ApplyEffectAction)
    assert pitch_up.effect == "pitch" and pitch_up.parameters.semitones == 2.0

    pitch_down = parser.parse("add pitch -3 to layer 2")
    assert isinstance(pitch_down, ApplyEffectAction)
    assert pitch_down.effect == "pitch" and pitch_down.target == 2 and pitch_down.parameters.semitones == -3.0

    low_pass = parser.parse("add a low pass filter")
    assert isinstance(low_pass, ApplyEffectAction) and low_pass.effect == "lowpass"

    low_pass_freq = parser.parse("add a low pass filter at 800 hz")
    assert isinstance(low_pass_freq, ApplyEffectAction)
    assert low_pass_freq.effect == "lowpass" and low_pass_freq.parameters.cutoff_hz == 800.0

    high_pass = parser.parse("add high pass filter")
    assert isinstance(high_pass, ApplyEffectAction) and high_pass.effect == "highpass"

    reverb_fx = parser.parse("add reverb")
    assert isinstance(reverb_fx, ApplyEffectAction) and reverb_fx.effect == "reverb"

    chorus_fx = parser.parse("add chorus")
    assert isinstance(chorus_fx, ApplyEffectAction) and chorus_fx.effect == "chorus"

    granular_fx = parser.parse("add granular to layer 2")
    assert isinstance(granular_fx, ApplyEffectAction)
    assert granular_fx.effect == "granular" and granular_fx.target == 2

    wide_fx = parser.parse("add stereo wide")
    assert isinstance(wide_fx, ApplyEffectAction) and wide_fx.effect == "spatial_wide"

    rem_rev = parser.parse("remove reverb")
    assert isinstance(rem_rev, RemoveEffectAction) and rem_rev.effect == "reverb"

    # Genuine generative commands still route to GenerateLayerAction
    gen_drone = parser.parse("generate a slower dark drone")
    assert isinstance(gen_drone, GenerateLayerAction) and "slower dark drone" in gen_drone.prompt

    summon_pad = parser.parse("summon a soft bright pad")
    assert isinstance(summon_pad, GenerateLayerAction) and "soft bright pad" in summon_pad.prompt

    add_drone = parser.parse("add a dark ambient drone")
    assert isinstance(add_drone, GenerateLayerAction) and "dark ambient drone" in add_drone.prompt

    add_birds = parser.parse("add a chorus of birds")
    assert isinstance(add_birds, GenerateLayerAction) and "chorus of birds" in add_birds.prompt

    # System verb "replace" must not fall through to sound generation
    rep = parser.parse("replace layer 2 with layer 1")
    assert isinstance(rep, UnknownAction)


def test_r4_grammar_system_words_overdub_bars_and_clamping(tmp_path):
    parser = CommandParser()

    # New system words must not fall through to sound generation
    for cmd in ("replace dark drone", "confirm rain texture", "open ambient pad", "load metallic hum", "retrigger bell"):
        assert isinstance(parser.parse(cmd), UnknownAction), cmd

    # Overdub bars parity
    od = parser.parse("overdub four bars")
    assert isinstance(od, OverdubAction) and od.bars == 4

    rt = _make_runtime(tmp_path)
    try:
        res_no_bpm = rt.route(OverdubAction(bars=4))
        assert res_no_bpm.status == "error"
        rt.session.bpm = 120.0
        res_with_bpm = rt.route(OverdubAction(bars=2))
        assert res_with_bpm.status == "ok"
        rt.record_stop()
    finally:
        rt.shutdown()

    # Numeric clamping
    vol_hi = parser.parse("set volume 500")
    assert isinstance(vol_hi, SetVolumeAction) and vol_hi.volume == 2.0
    vol_lo = parser.parse("set volume -5")
    assert isinstance(vol_lo, SetVolumeAction) and vol_lo.volume == 0.0

    pitch_hi = parser.parse("pitch up 30 semitones")
    assert isinstance(pitch_hi, ApplyEffectAction) and pitch_hi.parameters.semitones == 12.0
    pitch_lo = parser.parse("pitch down 30 semitones")
    assert isinstance(pitch_lo, ApplyEffectAction) and pitch_lo.parameters.semitones == -12.0

    dist_hi = parser.parse("distortion drive 99")
    assert isinstance(dist_hi, ApplyEffectAction) and dist_hi.parameters.drive == 20.0
    dist_lo = parser.parse("distortion drive 0.2")
    assert isinstance(dist_lo, ApplyEffectAction) and dist_lo.parameters.drive == 1.0


def test_r4_llm_adapter_allows_remove_last_effect_and_has_complete_schema_prompt():
    adapter = LLMCliAdapter()
    action = adapter._validate_action({"action": "remove_effect", "target": 1, "effect": "last"})
    assert isinstance(action, RemoveEffectAction)
    assert action.effect == "last"

    for name in (
        "retrigger",
        "regenerate",
        "name_session",
        "listen",
        "generate_from",
        "replace_layer",
        "fork_layer",
        "listen_again",
        "set_layer_mode",
        "set_loop_region",
    ):
        assert f'"action":"{name}"' in ACTION_SCHEMA_PROMPT


# ── R5: Credentials, ActionResult, leading-dot sessions, HTTP 500s ──


def test_r5_refresh_engines_rebuilds_gateway_and_route_preserves_job_metadata(tmp_path):
    service = _make_service(tmp_path, generator_backend="elevenlabs")
    try:
        assert service.gateway is None
        service.credential_store.set_secret("elevenlabs", "sk_" + "a1" * 20)
        service.refresh_provider_credentials()
        assert service.gateway is not None
        assert service.router.gateway is service.gateway
    finally:
        service.shutdown()

    rt = _make_runtime(tmp_path, generator_backend="mock")
    try:
        res = rt.router.route(GenerateLayerAction(prompt="quiet rain sk_" + "b2" * 20))
        assert res.job_id
        assert res.job_state != ""
        assert "b2" * 10 not in res.description
        payload = res.payload()
        assert payload["state"] == res.job_state
        assert payload["description"] == res.description
    finally:
        rt.shutdown()


def test_r5_safe_segment_rejects_leading_dots():
    assert safe_segment(".hidden") == "untitled"
    assert safe_segment(".oram_0001") == "untitled"
    assert safe_segment("..secret") == "untitled"
    assert safe_segment("oram_0001.v2") == "oram_0001.v2"


def test_r5_daemon_http_error_mappings(tmp_path, monkeypatch):
    service = _make_service(tmp_path)
    app = create_app(service, auth_token="")
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        # /export missing sound -> 404
        r404 = client.post("/export", json={"sound_id": "nonexistent_sound"})
        assert r404.status_code == 404

        # /export invalid format -> 400
        rec = service.library.store_sound(
            np.zeros((441, 2), dtype=np.float32), 44100, prompt="t", provider="local", model="m"
        )
        r400 = client.post("/export", json={"sound_id": rec.id, "format": "mp3"})
        assert r400.status_code == 400

        # /layer/upload malformed Content-Length -> 400
        bad_cl = client.post(
            "/layer/upload?target=1&filename=a.wav",
            content=b"abc",
            headers={"Content-Length": "not-a-number"},
        )
        assert bad_cl.status_code == 400

        # /layer/upload streaming cap -> 413
        monkeypatch.setattr("oram_daemon.server.MAX_UPLOAD_BYTES", 16)
        too_big = client.post(
            "/layer/upload?target=1&filename=big.wav",
            content=b"0" * 64,
        )
        assert too_big.status_code == 413

        # /stable-audio/render on empty source layer -> 400 (no 500)
        empty_src = client.post(
            "/stable-audio/render",
            json={"prompt": "morph", "mode": "morph", "source_layer": 1, "model": "stable-audio-3-local"},
        )
        assert empty_src.status_code == 400
        assert empty_src.json()["error"] == "invalid_request"

        # /stable-audio/render forbidden init_audio_path -> 403
        forbidden = client.post(
            "/stable-audio/render",
            json={
                "prompt": "morph",
                "mode": "morph",
                "model": "stable-audio-3-local",
                "init_audio_path": "/etc/hosts",
            },
        )
        assert forbidden.status_code == 403
        assert forbidden.json()["error"] == "forbidden"

        # web server _respond also maps error=="forbidden" -> 403
        from oram.web.server import _respond

        web_forbidden = _respond({"status": "error", "error": "forbidden", "message": "denied"})
        assert web_forbidden.status_code == 403

        # /stable-audio/render busy -> 409
        service.layers.assign_buffer(service.layers.layers[0], np.zeros((4410, 2), dtype=np.float32))
        service.layers.layers[0].state = LayerState.RECORDING
        busy = client.post(
            "/stable-audio/render",
            json={"prompt": "morph", "mode": "morph", "source_layer": 1, "model": "stable-audio-3-local"},
        )
        assert busy.status_code == 409
        assert busy.json()["error"] == "busy"


def test_r5_stable_audio_2_alias_targets_25(tmp_path, monkeypatch):
    rt = _make_runtime(tmp_path)
    try:
        captured = {}

        class FakeRouter:
            def execute(self, req):
                captured["engine_id"] = req.engine_id
                raise RuntimeError("stop")

        rt.router.engine_router = FakeRouter()
        rt.router._call_engine("stable-audio-2", "wind", 4.0)
        assert captured["engine_id"] == "stability-stable-audio-25"
    finally:
        rt.shutdown()


# ── R6: Torn state reads & TUI ──


def test_r6_history_sync_and_push_edit_revision(tmp_path):
    rt = _make_runtime(tmp_path)
    try:
        layer = rt.layers.layers[0]
        rt.layers.assign_buffer(layer, np.full((512, 2), 0.2, dtype=np.float32))

        # begin_take leaves undo_label empty when _undo is empty
        rt.history.begin_take("live take", layer)
        assert not rt.history.can_undo
        assert rt.history.undo_label == ""
        rt.history.finish_take(False)

        # push_session and push_layer bump edit_revision
        rev0 = rt.session.edit_revision
        rt.history.push_layer("manual layer", layer)
        assert rt.session.edit_revision == rev0 + 1
        rt.history.push_session("manual session")
        assert rt.session.edit_revision == rev0 + 2

        # Phase 3 strict hard memory cap: total retained bytes must NEVER exceed max_bytes
        tiny = SessionHistory(rt.session, rt.layers, max_bytes=1)
        tiny.push_layer("oversized", layer)
        assert len(tiny) == 0
        assert tiny.held_bytes() == 0
        assert not tiny.can_undo
        assert tiny.undo_label == ""
    finally:
        rt.shutdown()


def test_r6_layer_state_snapshots_under_buf_lock_and_tui_fixes(tmp_path):
    rt = _make_runtime(tmp_path)
    try:
        layer = rt.layers.layers[0]
        rt.layers.assign_buffer(layer, np.full((1024, 2), 0.25, dtype=np.float32))
        state = layer_state(layer, rt.layers.layers)
        assert state["slot"] == 1
        assert len(state["waveform"]) == 64

        # TUI: no unused console, live runtime.engine, preserves oram.layer.recording style
        tui = OramTUI(rt.session, rt.layers, rt.engine, runtime=rt)
        assert not hasattr(tui, "console")
        layer.state = LayerState.RECORDING
        rt.layers.selected = 0
        table = tui.render()
        layer_subtable = table.columns[0]._cells[3]
        assert layer_subtable.rows[0].style == "oram.layer.recording"

        # Switching runtime.engine is reflected live in tui.engine
        sentinel_engine = Mock(get_input_level=lambda: 0.5, get_output_level=lambda: 0.25)
        rt.engine = sentinel_engine
        assert tui.engine is sentinel_engine
        tui.render()
    finally:
        rt.shutdown()


# ── R7: Runtime CPU, I/O & hygiene polish ──


def test_r7_state_redacts_secrets_without_full_dict_walk(tmp_path):
    rt = _make_runtime(tmp_path)
    try:
        secret = "sk_" + "z9" * 20
        rt.session.scene = f"scene {secret}"
        rt.engine.capture_error = f"err {secret}"
        rt.layers.layers[0].generation_prompt = f"prompt {secret}"
        st = rt.state()
        assert secret not in json.dumps(st)
    finally:
        rt.shutdown()


def test_r7_command_validates_updates_with_model_validate(tmp_path):
    rt = _make_runtime(tmp_path)
    try:
        res = rt.command("generate a quiet drone", model="not-a-valid-engine")
        assert res["status"] == "error"
        assert res["error"] == "invalid_request"
    finally:
        rt.shutdown()


def test_r7_list_sessions_caches_unreadable_previous_folders(tmp_path, monkeypatch):
    bad_prev = tmp_path / ".oram_0001.previous"
    bad_prev.mkdir()
    (bad_prev / "session.json").write_text("{corrupt", encoding="utf-8")

    calls = 0
    real_read = archive_session.read_archive

    def counted_read(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_read(*args, **kwargs)

    monkeypatch.setattr(archive_session, "read_archive", counted_read)
    archive_session._UNREADABLE_PREVIOUS.clear()

    assert archive_session.list_sessions(tmp_path) == []
    assert calls == 1
    assert archive_session.list_sessions(tmp_path) == []
    assert calls == 1  # cached, did not re-read corrupt folder


def test_r7_archive_reader_handles_null_inpaint_regions(tmp_path):
    folder = tmp_path / "oram_null_inpaint"
    (folder / "stems").mkdir(parents=True)
    stem = folder / "stems" / "layer_1.wav"
    sf.write(stem, np.zeros((441, 2), dtype=np.float32), 44100, subtype="PCM_24")
    manifest = {
        "schema_version": "2.0",
        "session": "oram_null_inpaint",
        "scene": "null test",
        "sample_rate": 44100,
        "layers": [
            {
                "id": 1,
                "name": "layer_1",
                "stem": "layer_1.wav",
                "inpaint_regions": None,
                "playback": {"volume": 1.0, "pan": 0.0},
            }
        ],
    }
    (folder / "session.json").write_text(json.dumps(manifest), encoding="utf-8")
    staged, _meta = archive_reader.read_archive(folder, 44100, 2)
    assert staged.layers[0].inpaint_regions == []


def test_r7_library_wal_user_version_mono_upmix_and_concurrent_delete(tmp_path, monkeypatch):
    lib = OramLibrary(tmp_path / "lib")
    with lib._db() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1

    # Reopen skips _migrate_paths when user_version >= 1 and paths are migrated
    rec = lib.store_sound(np.zeros((256, 1), dtype=np.float32), 44100, prompt="mono", provider="local", model="m")
    info = sf.info(rec.path)
    assert info.channels == 2

    called = False

    def fail_migrate(self, conn):
        nonlocal called
        called = True

    monkeypatch.setattr(OramLibrary, "_migrate_paths", fail_migrate)
    OramLibrary(tmp_path / "lib")
    assert called is False

    # set_favorite / set_tags tolerate concurrent folder deletion
    import shutil

    shutil.rmtree(Path(rec.path).parent)
    updated = lib.set_favorite(rec.id, True)
    assert updated is not None and updated["favorite"] is True
    updated_tags = lib.set_tags(rec.id, ["ambient"])
    assert updated_tags is not None and updated_tags["tags"] == ["ambient"]


def test_r7_vectorized_waveform_matches_reference():
    rng = np.random.default_rng(42)
    for shape in ((0, 2), (10, 2), (1024, 2), (44100, 2), (500, 1)):
        buf = rng.uniform(-0.8, 0.8, size=shape).astype(np.float32)
        layer = Layer(buffer=buf)
        got = layer.compute_waveform(64)
        if shape[0] == 0:
            expected = [0.0] * 64
        else:
            edges = np.linspace(0, shape[0], min(64, shape[0]) + 1, dtype=int)
            expected = [round(float(np.sqrt(np.mean(np.square(buf[s:e])))), 4) for s, e in zip(edges, edges[1:])]
            expected.extend([0.0] * (64 - len(expected)))
        assert got == expected


def test_r7_command_journal_untruncated_while_ui_logs_bounded(tmp_path):
    rt = _make_runtime(tmp_path)
    try:
        from oram.command.schemas import SelectLayerAction

        for i in range(2050):
            rt.router.route(SelectLayerAction(target=(i % 4) + 1), raw_text=f"select {(i % 4) + 1}")
        # Authoritative session.commands journal is never truncated (Auditum provenance)
        assert len(rt.session.commands) == 2050
        # UI log ring stays bounded at OramRuntime.LOG_LIMIT
        assert len(rt.logs) == OramRuntime.LOG_LIMIT
    finally:
        rt.shutdown()


def test_r7_config_single_store_and_validation(monkeypatch):
    calls = 0

    def counting_store():
        nonlocal calls
        calls += 1
        return MemoryCredentialStore()

    monkeypatch.setattr("oram_security.credentials.default_credential_store", counting_store)
    OramConfig.from_env()
    assert calls == 1

    monkeypatch.setenv("ORAM_DEFAULT_ENGINE", "totally-fake-engine")
    with pytest.raises(ConfigError, match="ORAM_DEFAULT_ENGINE"):
        OramConfig.from_env()
    monkeypatch.delenv("ORAM_DEFAULT_ENGINE")

    monkeypatch.setenv("ORAM_PREFERRED_PROVIDER", "invalid-provider")
    with pytest.raises(ConfigError, match="ORAM_PREFERRED_PROVIDER"):
        OramConfig.from_env()


def test_r7_pure_asgi_middleware_idempotent_shutdown_fal_redaction_and_daemon_threads(tmp_path):
    # Pure ASGI middleware (not BaseHTTPMiddleware)
    from starlette.middleware.base import BaseHTTPMiddleware

    assert not issubclass(BearerAuthMiddleware, BaseHTTPMiddleware)

    # Idempotent shutdown
    rt = _make_runtime(tmp_path)
    rt.shutdown()
    rt.shutdown()

    # fal.ai key redaction
    fal_key = "12345678-1234-5678-9abc-def012345678:" + "ab" * 16
    assert fal_key not in redact_text(f"fal error using {fal_key}")
    assert "[redacted]" in redact_text(f"fal error using {fal_key}")

    # TerminalCommands uses daemon threads
    from oram.app import TerminalCommands

    done = threading.Event()
    is_daemon: list[bool] = []
    rt2 = _make_runtime(tmp_path / "t2")
    try:
        cmds = TerminalCommands(rt2, lambda _m: None)
        cmds.submit(lambda _t: (is_daemon.append(threading.current_thread().daemon), done.set()), "x")
        assert done.wait(2.0)
        assert is_daemon == [True]
        cmds.close()
    finally:
        rt2.shutdown()


def test_astra_reaudit_grammar_hyphens_units_and_reverse_prompt():
    from oram.command.parser import CommandParser
    from oram.command.schemas import ApplyEffectAction, GenerateLayerAction

    parser = CommandParser()

    a1 = parser.parse("add pitch +2 semitones")
    assert isinstance(a1, ApplyEffectAction) and a1.effect == "pitch" and a1.parameters.semitones == 2.0

    a2 = parser.parse("add a low-pass filter")
    assert isinstance(a2, ApplyEffectAction) and a2.effect == "lowpass"

    a3 = parser.parse("add a fade-out to layer 2")
    assert isinstance(a3, ApplyEffectAction) and a3.effect == "fade_out" and a3.target == 2

    a4 = parser.parse("add a reverse guitar riff")
    assert isinstance(a4, GenerateLayerAction) and "reverse guitar riff" in a4.prompt

    a5 = parser.parse("reverse layer 2")
    assert isinstance(a5, ApplyEffectAction) and a5.effect == "reverse" and a5.target == 2

    a6 = parser.parse("add speed 0.5")
    assert isinstance(a6, ApplyEffectAction) and a6.effect == "speed" and a6.parameters.speed == 0.5

    a7 = parser.parse("add low pass 800 hz q 1")
    assert (
        isinstance(a7, ApplyEffectAction)
        and a7.effect == "lowpass"
        and a7.parameters.cutoff_hz == 800.0
        and a7.parameters.q == 1.0
    )

    a8 = parser.parse("add pitch layer 2 up 5")
    assert isinstance(a8, ApplyEffectAction) and a8.effect == "pitch" and a8.target == 2 and a8.parameters.semitones == 5.0

    a9 = parser.parse("add a reverse to layer 2")
    assert isinstance(a9, ApplyEffectAction) and a9.effect == "reverse" and a9.target == 2

    a10 = parser.parse("reverse layer 2.")
    assert isinstance(a10, ApplyEffectAction) and a10.effect == "reverse" and a10.target == 2

    a11 = parser.parse("add pitch -1.5 semitones")
    assert isinstance(a11, ApplyEffectAction) and a11.effect == "pitch" and a11.parameters.semitones == -1.5

    # Positive-sign commands must continue to parse identically.
    from oram.command.schemas import SetPanAction, SetVolumeAction

    p_pan = parser.parse("pan +0.5")
    assert isinstance(p_pan, SetPanAction) and p_pan.pan == 0.5
    p_vol = parser.parse("volume +0.5")
    assert isinstance(p_vol, SetVolumeAction) and p_vol.volume == 0.5
    p_spd = parser.parse("speed +1.5")
    assert isinstance(p_spd, ApplyEffectAction) and p_spd.effect == "speed" and p_spd.parameters.speed == 1.5
    p_del = parser.parse("add delay +200 ms")
    assert isinstance(p_del, ApplyEffectAction) and p_del.effect == "delay" and p_del.parameters.time_ms == 200.0
    p_lp = parser.parse("add low pass +800 hz")
    assert isinstance(p_lp, ApplyEffectAction) and p_lp.effect == "lowpass" and p_lp.parameters.cutoff_hz == 800.0
