"""Audit Phase 5: commands the README documents, config validation, doctor,
the local Stable Audio 3 lookup and the export path rules."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from oram.command.grammar import match_rules
from oram.command.keyboard import KEY_MAP
from oram.config import ConfigError, OramConfig

# documented phrases ----------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("stop", "stop_recording"),
        ("stop it", "stop_recording"),
        ("stop recording", "stop_recording"),
        ("save", "save_session"),
        ("archive", "save_session"),
        ("fork layer 2", "fork_layer"),
        ("clone layer 1", "fork_layer"),
        ("duplicate it", "fork_layer"),
        ("granular", "granular"),
        ("granulate layer 2", "granular"),
        ("far", "spatial_far"),
        ("make it far", "spatial_far"),
    ],
)
def test_documented_phrases_parse(text, action):
    parsed = match_rules(text)
    assert parsed is not None, text
    assert getattr(parsed, "action", None) == action or getattr(parsed, "effect", None) == action


def test_generate_bed_and_texture_are_textures():
    for word in ("bed", "texture"):
        parsed = match_rules(f"generate {word} low drone")
        assert parsed.action == "generate_layer"
        assert parsed.prompt == "low drone"
        assert parsed.intent == "texture"


def test_generate_hit_is_a_short_one_shot():
    parsed = match_rules("generate hit metal clang")
    assert parsed.prompt == "metal clang"
    assert parsed.duration == 2.0
    assert parsed.loop is False
    assert parsed.intent == "sound_effect"


@pytest.mark.parametrize("text", ["play", "pause", "status", "help"])
def test_undocumented_words_stay_unknown(text):
    # removed from the README; they must not quietly do something else
    assert match_rules(text).action == "unknown"


def test_tui_undo_redo_keys():
    assert KEY_MAP["u"].action == "undo"
    assert KEY_MAP["U"].action == "redo"


# configuration ---------------------------------------------------------------

@pytest.mark.parametrize(
    ("key", "value", "needle"),
    [
        ("ORAM_SAMPLE_RATE", "12345", "ORAM_SAMPLE_RATE"),
        ("ORAM_SAMPLE_RATE", "fast", "ORAM_SAMPLE_RATE"),
        ("ORAM_BIT_DEPTH", "20", "ORAM_BIT_DEPTH"),
        ("ORAM_BLOCK_SIZE", "4", "ORAM_BLOCK_SIZE"),
        ("ORAM_REC_FORMAT", "mp3", "ORAM_REC_FORMAT"),
        ("ORAM_LLM_BACKEND", "gpt", "ORAM_LLM_BACKEND"),
        ("ORAM_DEFAULT_LISTENING_ROUTE", "psychic", "ORAM_DEFAULT_LISTENING_ROUTE"),
    ],
)
def test_bad_settings_name_the_variable(monkeypatch, key, value, needle):
    monkeypatch.setenv(key, value)
    with pytest.raises(ConfigError, match=needle):
        OramConfig.from_env()


def test_listening_route_aliases_are_accepted(monkeypatch):
    monkeypatch.setenv("ORAM_DEFAULT_LISTENING_ROUTE", "spectral")
    assert OramConfig.from_env().default_listening_route == "technical"


def test_generator_backends_used_by_the_runtime_are_accepted(monkeypatch):
    for value in ("local", "mock", "elevenlabs", "auto"):
        monkeypatch.setenv("ORAM_GENERATOR_BACKEND", value)
        assert OramConfig.from_env().generator_backend == value


def test_cli_reports_config_errors_without_traceback(monkeypatch, capsys):
    from oram import __main__ as entry

    monkeypatch.setenv("ORAM_DISABLE_DOTENV", "1")
    monkeypatch.setenv("ORAM_SAMPLE_RATE", "12345")
    monkeypatch.setattr(sys, "argv", ["oram", "doctor"])
    with pytest.raises(SystemExit) as exit_info:
        entry.main()
    assert exit_info.value.code == 2
    assert "configuration error" in capsys.readouterr().err


def test_doctor_runs(monkeypatch):
    from oram.__main__ import cli

    monkeypatch.setenv("ORAM_DISABLE_DOTENV", "1")
    result = CliRunner().invoke(cli, ["doctor"])
    assert result.exit_code in (0, 1), result.output
    assert "local Stable Audio 3" in result.output
    assert "engines" in result.output


# local Stable Audio 3 lookup -------------------------------------------------

def test_sa3_repo_override_wins(monkeypatch, tmp_path):
    from oram.engines import sa3_launcher

    monkeypatch.setenv("GERMINATOR_MLX_REPO_DIR", str(tmp_path))
    assert sa3_launcher.sa3_repo_dir() == tmp_path


def test_sa3_repo_prefers_vendored_then_user_install(monkeypatch, tmp_path):
    from oram.engines import sa3_launcher

    monkeypatch.delenv("GERMINATOR_MLX_REPO_DIR", raising=False)
    vendored = tmp_path / "vendor"
    user = tmp_path / "user"
    monkeypatch.setattr(sa3_launcher, "embedded_repo_dir", lambda: vendored)
    monkeypatch.setattr(sa3_launcher, "user_repo_dir", lambda: user)
    assert sa3_launcher.sa3_repo_dir() == user  # no vendored checkout
    vendored.mkdir()
    assert sa3_launcher.sa3_repo_dir() == vendored


def test_embedded_engine_names_the_install_script_when_missing(monkeypatch):
    from oram.engines import sa3_launcher
    from oram.engines.adapter import GenerationRequest
    from oram.engines.stable_audio import LocalStableAudio3Engine

    monkeypatch.setattr(sa3_launcher, "embedded_runtime_available", lambda: False)
    engine = LocalStableAudio3Engine(base_url="embedded")
    with pytest.raises(RuntimeError, match="install_local_engine.sh"):
        engine.generate(GenerationRequest(prompt="rain", duration_seconds=2.0))


def test_install_script_is_executable():
    script = Path(__file__).resolve().parents[1] / "scripts" / "install_local_engine.sh"
    assert script.is_file()
    assert script.stat().st_mode & 0o111


# export ----------------------------------------------------------------------

def test_export_refuses_paths_outside_session_folders(monkeypatch, tmp_path):
    from oram.__main__ import cli

    monkeypatch.setenv("ORAM_DISABLE_DOTENV", "1")
    monkeypatch.chdir(tmp_path)
    outside = Path("/private/var/empty") if sys.platform == "darwin" else Path("/proc")
    result = CliRunner().invoke(cli, ["export", str(outside)])
    assert result.exit_code == 1
    assert "export blocked" in result.output


def test_export_accepts_library_sessions(monkeypatch, tmp_path):
    from oram.__main__ import cli

    library = tmp_path / "library"
    session = library / "Sessions" / "oram_0001"
    session.mkdir(parents=True)
    work = tmp_path / "elsewhere"
    work.mkdir()
    monkeypatch.setenv("ORAM_DISABLE_DOTENV", "1")
    monkeypatch.setenv("ORAM_LIBRARY_DIR", str(library))
    monkeypatch.setenv("ORAM_SESSION_DIR", str(tmp_path / "sessions"))
    monkeypatch.chdir(work)
    result = CliRunner().invoke(cli, ["export", str(session)])
    # the path is allowed; the empty folder then fails to refresh (or succeeds)
    assert "export blocked" not in result.output


# voice design ----------------------------------------------------------------

class _FakeResponse:
    status_code = 200

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


@pytest.mark.parametrize(
    "data",
    [{"previews": []}, {"previews": [{"audio_base64": ""}]}, {"previews": [{"audio_base64": "bm90IGF1ZGlv"}]}],
)
def test_voice_design_never_returns_silence(monkeypatch, data):
    from oram.engines.adapter import GenerationRequest
    from oram.engines.elevenlabs import ElevenLabsVoiceDesignEngine
    from oram.gateway import client as gateway_client
    from oram.gateway.base import GenerationFailedError

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def post_json(self, path, body):
            return _FakeResponse(data)

    monkeypatch.setattr(gateway_client, "ElevenLabsHTTPClient", FakeClient)
    engine = ElevenLabsVoiceDesignEngine(api_key="test-key")
    with pytest.raises(GenerationFailedError):
        engine.generate(GenerationRequest(prompt="a warm voice", duration_seconds=2.0))


# background jobs -------------------------------------------------------------

def test_generation_threads_are_capped(monkeypatch):
    import threading

    from oram.audio.engine import MockAudioEngine
    from oram.audio.layer import LayerManager
    from oram.command.router import ActionRouter
    from oram.command.schemas import GenerateLayerAction
    from oram.types import OramSession

    release = threading.Event()
    session = OramSession(id="test", scene="test")
    layers = LayerManager()
    session.layers = layers.layers
    router = ActionRouter(session, layers, MockAudioEngine(session, layers), generator=object())
    started = []

    def slow_worker(action, epoch, targets):
        started.append(action.prompt)
        release.wait(5)

    monkeypatch.setattr(router, "_generate_worker", slow_worker)
    replies = [router._handle_generate(GenerateLayerAction(prompt=f"p{i}")) for i in range(router.MAX_BACKGROUND_JOBS + 1)]
    try:
        assert all(r.startswith("summoning") for r in replies[:-1])
        assert replies[-1].startswith("busy:")
    finally:
        release.set()
    # slots come back once the work finishes
    for _ in range(100):
        if router._background_slots.acquire(blocking=False):
            router._background_slots.release()
            break
        threading.Event().wait(0.01)
    assert router._handle_generate(GenerateLayerAction(prompt="again")).startswith("summoning")
    release.set()


def test_generate_from_a_layer_is_not_a_prompt():
    parsed = match_rules("generate from layer two via speculative")
    assert parsed.action == "generate_from"
    assert parsed.target == 2
    assert parsed.route == "speculative"
    assert match_rules("summon from this").target == "selected"
    # an ordinary prompt still generates a new sound
    assert match_rules("generate forest rain").action == "generate_layer"
