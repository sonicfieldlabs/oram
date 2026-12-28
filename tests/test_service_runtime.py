"""The shared runtime behind the dashboard, daemon and TUI."""

from __future__ import annotations

import time

import numpy as np
import pytest

from oram.config import OramConfig
from oram.service import OramRuntime
from oram.service.history import SessionHistory, restore_layer, snapshot_layer
from oram.service.runtime import layer_state, waveform_peaks
from oram.service.stable_audio import StableAudioRenderRequest
from oram.types import Layer
from oram_library import OramLibrary


@pytest.fixture
def runtime(tmp_path):
    config = OramConfig(mock_audio=True, generator_backend="mock", session_dir=tmp_path / "sessions")
    rt = OramRuntime(config, mock_audio=True, library=OramLibrary(tmp_path / "library"))
    yield rt
    rt.shutdown()


def _fill(runtime, slot: int, seconds: float = 0.5, value: float = 0.25):
    layer = runtime.layers.layers[slot]
    frames = int(runtime.session.sample_rate * seconds)
    runtime.layers.assign_buffer(layer, np.full((frames, 2), value, dtype=np.float32))
    return layer


# ── history ──


def test_snapshot_round_trip_keeps_every_setting():
    layer = Layer(id="layer-001", slot=0, sample_rate=48000)
    layer.buffer = np.ones((480, 2), dtype=np.float32)
    layer.buffer.setflags(write=False)
    layer.generation_prompt = "glass bowl"
    layer.volume = 0.4
    layer.looper.enabled = True
    layer.looper.start_offset = 10
    layer.inpaint_regions = [(1, 5)]
    snapshot = snapshot_layer(layer)

    layer.generation_prompt = None
    layer.volume = 1.0
    layer.looper.enabled = False
    layer.inpaint_regions = []
    layer.buffer = np.zeros((0, 2), dtype=np.float32)
    restore_layer(layer, snapshot)

    assert layer.generation_prompt == "glass bowl"
    assert layer.volume == 0.4
    assert layer.looper.enabled and layer.looper.start_offset == 10
    assert layer.inpaint_regions == [(1, 5)]
    assert layer.length_samples == 480


def test_snapshots_share_read_only_buffers(runtime):
    layer = _fill(runtime, 0)
    runtime.history.push_session("a")
    runtime.history.push_session("b")
    # two entries, one array: counted once, never copied
    assert runtime.history.held_bytes() == layer.buffer.nbytes
    assert runtime.history._undo[0].layers[0]["buffer"] is layer.buffer


def test_history_byte_cap_is_strict_even_for_one_large_entry(runtime):
    history = SessionHistory(runtime.session, runtime.layers, max_bytes=3 * 48000 * 2 * 4)
    layer = runtime.layers.layers[0]
    for step in range(6):
        runtime.layers.assign_buffer(layer, np.full((48000, 2), step / 10, dtype=np.float32))
        history.push_layer(f"step {step}", layer)
    assert history.held_bytes() <= history.max_bytes
    assert history.undo_label == "step 5"
    assert len(history) == 3

    huge = SessionHistory(runtime.session, runtime.layers, max_bytes=1)
    huge.push_layer("only", layer)
    # At least the newest entry is preserved so the latest edit remains undoable.
    assert len(huge) == 1 and huge.undo_label == "only"


def test_history_count_limit(runtime):
    history = SessionHistory(runtime.session, runtime.layers, limit=4)
    for step in range(10):
        history.push_session(f"step {step}")
    assert len(history) == 4
    assert history.undo_label == "step 9"


# ── what records an undo step ──


@pytest.mark.parametrize("text", ["select layer 2", "listen to layer 1", "analyze the mix", "name session dusk"])
def test_non_mutating_commands_record_no_history(runtime, text):
    _fill(runtime, 0)
    runtime.command(text)
    assert not runtime.history.can_undo


def test_ui_toggles_record_no_history(runtime):
    runtime.set_input_mode("audio")
    runtime.toggle_auto_listen()
    assert not runtime.history.can_undo


def test_refused_command_records_no_history(runtime):
    result = runtime.command("clear layer 3")
    assert result["status"] == "error" or not runtime.history.can_undo
    assert not runtime.history.can_undo


def test_spoken_undo_and_redo_use_session_history(runtime):
    layer = _fill(runtime, 0)
    runtime.command("mute layer 1")
    assert layer.muted
    assert runtime.command("undo")["message"].startswith("undo:")
    assert not layer.muted
    runtime.command("redo")
    assert layer.muted


def test_clear_layer_is_undoable_without_copying(runtime):
    layer = _fill(runtime, 0)
    original = layer.buffer
    assert runtime.clear_layer(1)["status"] == "ok"
    assert layer.is_empty
    runtime.undo()
    assert layer.buffer is original


def test_record_start_records_the_undo_point_before_the_take(runtime):
    result = runtime.record_start(1, duration=0.2)
    assert result["status"] == "ok"
    # The pre-take snapshot is staged in _pending_take; _undo stays empty until commit.
    assert runtime.history._pending_take is not None
    assert runtime.history._pending_take.label == "recording"
    assert not runtime.history.can_undo and runtime.history.undo_label == ""
    runtime.record_stop()
    deadline = time.monotonic() + 2.0
    while runtime.engine.is_recording and time.monotonic() < deadline:
        time.sleep(0.01)
    runtime.undo()
    assert runtime.layers.layers[0].is_empty


def test_reset_is_undoable(runtime):
    layer = _fill(runtime, 1)
    runtime.reset()
    assert layer.is_empty
    runtime.undo()
    assert not layer.is_empty


# ── generation ──


def test_stable_audio_refuses_before_rendering_when_layers_are_full(runtime, monkeypatch):
    for slot in range(len(runtime.layers.layers)):
        _fill(runtime, slot)

    def must_not_render(*args, **kwargs):
        raise AssertionError("render started with nowhere to put the result")

    monkeypatch.setattr(runtime.router, "_call_engine", must_not_render)
    result = runtime.stable_audio_render(StableAudioRenderRequest(prompt="rain on tin"), require_layer=True)
    assert result["status"] == "error"
    assert result["error"] == "no_empty_layer"


def test_full_layers_still_save_the_render_to_the_library(runtime, monkeypatch):
    for slot in range(len(runtime.layers.layers)):
        _fill(runtime, slot)
    clip = np.full((4800, 2), 0.1, dtype=np.float32)
    monkeypatch.setattr(runtime.router, "_call_engine", lambda *a, **k: clip)
    result = runtime.stable_audio_render(StableAudioRenderRequest(prompt="rain on tin", model="stable-audio-3-local"))
    assert result["status"] == "ok"
    assert result["layer"] is None
    assert "library" in result["message"]
    assert len(runtime.library.list_sounds()) == 1


def test_stable_audio_stores_every_clip_and_assigns_the_first(runtime, monkeypatch):
    clip = np.full((4800, 2), 0.1, dtype=np.float32)
    monkeypatch.setattr(runtime.router, "_call_engine", lambda *a, **k: clip)
    result = runtime.stable_audio_render(StableAudioRenderRequest(prompt="rain on tin", model="stable-audio-3-local"))
    assert result["status"] == "ok"
    assert result["layer"] == 1
    assert len(runtime.library.list_sounds()) == 1
    assert runtime.history.undo_label == "stable audio generate"


def test_router_generation_reaches_the_library(runtime):
    runtime.command("generate a low drone for 2 seconds")
    deadline = time.monotonic() + 5.0
    while not runtime.library.list_sounds() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert runtime.library.list_sounds()


# ── serialisation ──


def test_waveform_peaks_match_a_direct_computation():
    layer = Layer(slot=0, sample_rate=1000)
    rng = np.random.default_rng(3)
    layer.buffer = rng.uniform(-1, 1, size=(1003, 2)).astype(np.float32)
    layer.buffer.setflags(write=False)
    result = waveform_peaks(layer, 64)
    edges = np.linspace(0, 1003, 65, dtype=int)
    for index in (0, 17, 63):
        segment = layer.buffer[edges[index]:edges[index + 1]]
        assert result["peaks"][index] == [round(float(segment.min()), 5), round(float(segment.max()), 5)]
        assert result["rms"][index] == pytest.approx(float(np.sqrt(np.mean(segment ** 2))), abs=1e-5)


def test_layer_state_has_no_audio_or_secrets(runtime):
    _fill(runtime, 0)
    state = layer_state(runtime.layers.layers[0])
    assert "buffer" not in state
    assert state["duration"] == 0.5
    assert state["loop_end_pct"] == 100.0


# ── live faders ──


def test_fader_drag_folds_into_one_undo_step(runtime):
    layer = _fill(runtime, 0)
    runtime.history.clear()
    for value in (0.9, 0.7, 0.5, 0.3):
        assert runtime.set_volume(1, value)["status"] == "ok"
    assert len(runtime.history) == 1
    assert layer.volume == pytest.approx(0.3)
    runtime.undo()
    assert layer.volume == pytest.approx(1.0)


def test_fader_steps_split_after_a_pause_or_another_control(runtime, monkeypatch):
    import oram.service.history as history_module

    _fill(runtime, 0)
    runtime.history.clear()
    runtime.set_volume(1, 0.5)
    runtime.set_pan(1, -0.5)          # another control: a new step
    runtime.set_pan(1, -0.25)         # same drag: folded
    assert len(runtime.history) == 2
    monkeypatch.setattr(history_module, "COALESCE_SECONDS", -1.0)
    runtime.set_pan(1, 0.25)          # after the window: a new step
    assert len(runtime.history) == 3


def test_fader_after_undo_starts_a_new_step(runtime):
    layer = _fill(runtime, 0)
    runtime.history.clear()
    runtime.set_volume(1, 0.5)
    runtime.undo()
    runtime.redo()
    runtime.set_volume(1, 0.4)
    assert len(runtime.history) == 2
    runtime.undo()
    assert layer.volume == pytest.approx(0.5)


def test_fader_values_are_clamped_and_validated(runtime):
    layer = runtime.layers.layers[1]
    assert runtime.set_pan(2, 4.0)["pan"] == 1.0
    assert layer.pan == 1.0
    assert runtime.set_volume(2, float("nan"))["status"] == "error"
    assert runtime.set_volume(9, 0.5)["status"] == "error"
    runtime.history.clear()
    runtime.set_pan(2, 1.0)           # no change, no step
    assert len(runtime.history) == 0


def test_fader_skips_the_command_log(runtime):
    before = len(runtime.session.commands)
    runtime.set_volume(1, 0.8)
    assert len(runtime.session.commands) == before


# ── engine availability ──


def test_state_reads_the_engine_availability_snapshot(runtime, monkeypatch):
    calls = []
    original = runtime.engine_registry.get_available

    def counting():
        calls.append(1)
        return original()

    monkeypatch.setattr(runtime.engine_registry, "get_available", counting)
    runtime.state()
    runtime.engines(available_only=True)
    runtime.stable_audio_modes()
    assert calls == []
    runtime.refresh_engine_availability()
    assert calls == [1]
    assert runtime.state()["engine_count"] == len(runtime.available_engines)


# ── saved sessions ──


def test_open_session_restores_a_saved_archive_and_is_undoable(runtime):
    layer = _fill(runtime, 0, value=0.25)
    layer.volume = 0.6
    saved = runtime.command("save session")
    assert saved["status"] == "ok"
    listed = runtime.sessions()["sessions"]
    assert len(listed) == 1 and listed[0]["layers"] == 1

    runtime.reset()
    _fill(runtime, 2, value=0.5)
    opened = runtime.open_session(listed[0]["name"])
    assert opened["status"] == "ok", opened
    assert runtime.layers.layers[0].volume == pytest.approx(0.6)
    assert runtime.layers.layers[0].length_samples > 0
    assert runtime.layers.layers[2].is_empty

    runtime.undo()
    assert runtime.layers.layers[0].is_empty
    assert not runtime.layers.layers[2].is_empty


def test_open_session_resamples_stems_from_another_rate(runtime, tmp_path):
    from oram.archive.session import create_session_folder
    from oram.audio.layer import LayerManager
    from oram.types import OramSession

    other = LayerManager(sample_rate=24000, channels=2)
    other.assign_buffer(other.layers[1], np.full((24000, 2), 0.1, dtype=np.float32))
    session = OramSession(id="other", scene="other", sample_rate=24000)
    session.layers = other.layers
    create_session_folder(session, other, runtime.router.session_dir, "other_rate")

    assert runtime.open_session("other_rate")["status"] == "ok"
    loaded = runtime.layers.layers[1]
    assert abs(loaded.length_samples - runtime.session.sample_rate) <= 2


def test_open_session_refuses_bad_names_without_touching_layers(runtime):
    layer = _fill(runtime, 0)
    runtime.history.clear()
    for name in ("../etc", "missing_session", ".hidden"):
        result = runtime.open_session(name)
        assert result["status"] == "error", name
    assert not layer.is_empty
    assert len(runtime.history) == 0


def test_open_session_does_not_overwrite_archives_on_next_save(runtime):
    _fill(runtime, 0)
    first = runtime.command("save session")["message"]
    runtime.open_session("latest")
    second = runtime.command("save session")["message"]
    assert first != second
    assert len(runtime.sessions()["sessions"]) == 2


@pytest.mark.parametrize(
    ("text", "name"),
    [("open session oram_0002", "oram_0002"), ("load the last session", "latest"), ("reopen latest session", "latest")],
)
def test_open_session_grammar(runtime, text, name):
    action = runtime.parse_action(text)["action"]
    assert action == {"action": "open_session", "name": name}


# ── devices ──


def _devices(*names_and_channels):
    return [
        {"name": name, "max_input_channels": ins, "max_output_channels": outs, "default_samplerate": 48000.0}
        for name, ins, outs in names_and_channels
    ]


def test_chosen_device_follows_its_name_when_indices_shift(runtime, monkeypatch):
    import oram.service.runtime as runtime_module

    listing = _devices(("Built-in Mic", 1, 0), ("USB Interface", 2, 2))
    monkeypatch.setattr(runtime_module, "_query_devices", lambda: listing)
    runtime.config.input_device = 1
    assert runtime._pick_device("input") == 1          # remembers "USB Interface"

    listing[:] = _devices(("AirPods", 1, 2), ("Built-in Mic", 1, 0), ("USB Interface", 2, 2))
    assert runtime._pick_device("input") == 2

    listing[:] = _devices(("Built-in Mic", 1, 0))
    assert runtime._pick_device("input") is None      # gone: system default
    runtime.config.input_device = None
    listing[:] = _devices(("Built-in Mic", 1, 0), ("USB Interface", 2, 2))
    assert runtime._pick_device("input") == 1          # back again


def test_device_name_from_the_environment_is_resolved(runtime, monkeypatch):
    import oram.service.runtime as runtime_module

    monkeypatch.setattr(runtime_module, "_query_devices", lambda: _devices(("Speakers", 0, 2), ("Mic", 1, 0)))
    runtime._device_names["output"] = "Speakers"
    runtime.config.output_device = "Speakers"
    assert runtime._pick_device("output") == 0
    # a name that only matches a device without the needed channels is ignored
    runtime._device_names["input"] = "Speakers"
    runtime.config.input_device = "Speakers"
    assert runtime._pick_device("input") is None


def test_rescan_is_refused_while_recording(runtime, monkeypatch):
    monkeypatch.setattr(runtime.engine, "_recording", True, raising=False)
    assert runtime.rescan_devices()["error"] == "busy"
    monkeypatch.setattr(runtime.engine, "_recording", False, raising=False)
    assert runtime.rescan_devices()["status"] == "ok"


def test_short_regions_and_fades_use_nearest_frame(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_buffer(layer, np.ones((10, 2), np.float32) * 0.1)
    assert runtime.set_loop_fades(1, fade_in_pct=15)["status"] == "ok"
    assert layer.looper.enabled and layer.looper.fade_in_samples == 2
    assert runtime.set_loop_region(1, start_pct=15, end_pct=26)["status"] == "ok"
    assert (layer.looper.start_offset, layer.looper.end_offset) == (2, 3)
    assert layer.looper.fade_in_samples == 0
    assert runtime.set_loop_region(1, start_pct=20, end_pct=21)["status"] == "error"
    assert (layer.looper.start_offset, layer.looper.end_offset) == (2, 3)
    assert runtime.set_loop_region(1, enabled=False)["status"] == "ok"
    assert not layer.looper.enabled
