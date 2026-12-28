"""Release invariants from the 0.4.3 audit."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from oram.audio.export import export_mix
from oram.audio.realtime import RealAudioEngine
from oram.command.grammar import match_rules
from oram.config import ConfigError, OramConfig
from oram.engines.adapter import GenerationResult
from oram.engines.registry import EngineRegistry
from oram.engines.router import EngineRouter
from oram.engines.stable_audio import StabilityStableAudio3Engine
from oram.service import OramRuntime
from oram.types import LayerMode, LayerState
from oram_library import OramLibrary

RATE = 48000


def ramp(frames=512):
    # Exactly representable sample indices, below the limiter after center panning.
    indices = np.arange(frames, dtype=np.float32) / 8192
    return np.column_stack((indices, -indices))


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    # Never discover real providers or open a device, even on engine restart.
    monkeypatch.setattr(EngineRegistry, "from_config", lambda config: EngineRegistry())
    config = OramConfig(sample_rate=RATE, mock_audio=True, generator_backend="local", session_dir=tmp_path / "sessions")
    rt = OramRuntime(config, library=OramLibrary(tmp_path / "library"))
    try:
        yield rt
    finally:
        rt.shutdown()


@pytest.fixture
def capture(runtime):
    engine = RealAudioEngine(runtime.session, runtime.layers, sample_rate=RATE)
    engine._has_input = True
    runtime.engine = runtime.router.engine = engine

    def feed(samples):
        engine._audio_callback(samples, np.empty_like(samples), len(samples), None, None)
        assert engine._callback_error_count == 0

    return feed


@pytest.mark.parametrize(
    "edit",
    [
        "none",
        "settings",
        "undo",
    ],
)
def test_capture_preserves_both_sides_of_edit(runtime, capture, edit):
    first, second = runtime.layers.layers[:2]
    runtime.layers.assign_recording(first, ramp())
    assert runtime.record_start(2)["status"] == "ok"
    before = ramp()
    capture(before)
    assert runtime.engine._record_ring.samples_written == len(before)
    if edit == "settings":
        assert runtime.update_settings(block_size=256)["error"] == "busy"
    elif edit == "undo":
        runtime.command("mute layer 1")
        assert first.muted
        runtime.undo()
        assert not first.muted
    assert runtime.engine.is_recording
    after = -before
    capture(after)
    runtime.record_stop()
    np.testing.assert_array_equal(second.buffer, np.concatenate([before, after]))


def test_speed_undo_preserves_newer_overdub(runtime):
    layer = runtime.layers.layers[0]
    original = ramp()
    runtime.layers.assign_recording(layer, original)
    runtime.router._apply_playback_speed(layer, 2.0)
    runtime.layers.overdub(layer, np.full_like(original, 0.1))
    overdub = layer.buffer.copy()
    assert not np.array_equal(overdub, original)
    runtime.command("undo effect")
    np.testing.assert_array_equal(layer.buffer, overdub)


def test_clear_confirmation_is_bound_to_the_take(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    runtime.command("clear layer 1")
    assert not layer.is_empty
    replacement = -ramp()
    runtime.layers.assign_recording(layer, replacement)
    runtime.command("clear layer 1")
    assert not layer.is_empty
    np.testing.assert_array_equal(layer.buffer, replacement)


def test_unconfirmed_clear_preserves_redo(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    runtime.set_volume(1, 0.4)
    runtime.undo()
    assert runtime.history.can_redo
    steps = len(runtime.history)
    runtime.command("clear layer 1")
    assert not layer.is_empty
    assert runtime.history.can_redo and len(runtime.history) == steps
    runtime.redo()
    assert layer.volume == pytest.approx(0.4)


def test_rejected_start_preserves_history(runtime, capture):
    assert runtime.record_start(1)["status"] == "ok"
    capture(ramp())
    steps = len(runtime.history)
    assert runtime.record_start(2)["status"] == "error"
    assert len(runtime.history) == steps
    runtime.record_stop()
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, ramp())


def test_rate_change_then_undo_keeps_one_clock(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, np.full((RATE, 2), 0.1, np.float32))
    runtime.clear_layer(1)
    assert layer.is_empty and runtime.history.can_undo
    assert runtime.update_settings(sample_rate=44100)["error"] == "rate_in_use"
    runtime.undo()
    assert runtime.session.sample_rate == runtime.engine.sample_rate
    assert not layer.is_empty
    assert layer.sample_rate == runtime.engine.sample_rate
    assert len(layer.buffer) == runtime.engine.sample_rate


def test_undo_open_restores_scene(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    runtime.session.scene = "saved"
    runtime.router._handle_save()
    saved = runtime.session.archive_folder
    runtime.session.scene = "working"
    runtime.layers.assign_recording(layer, -ramp())
    assert runtime.open_session(saved.name)["status"] == "ok"
    assert runtime.session.scene == "saved"
    runtime.undo()
    np.testing.assert_array_equal(layer.buffer, -ramp())
    assert runtime.session.scene == "working"


def test_same_named_layer_exports_preserve_both_takes(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    first = Path(runtime.export_layer(1)["path"])
    original = first.read_bytes()
    runtime.layers.assign_recording(layer, -ramp())
    second = Path(runtime.export_layer(1)["path"])
    assert first != second and first.read_bytes() == original
    rendered, rate = sf.read(second)
    assert rate == RATE
    np.testing.assert_allclose(rendered, -ramp(), atol=2**-23)


@pytest.mark.parametrize(
    "mode,start",
    [
        (LayerMode.LOOPER, 0),
        (LayerMode.LOOPER, 123),
        (LayerMode.SAMPLER, 123),
    ],
)
def test_export_tracks_source_indices_across_blocks(runtime, tmp_path, mode, start):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp(4096))
    end = start + 2000
    if mode == LayerMode.LOOPER:
        runtime.layers.set_loop_region(layer, start, end)
    else:
        layer.layer_mode = mode
        layer.sampler.start_point, layer.sampler.end_point = start, end
    layer.playhead, layer._phase = 321, 321.5
    path = export_mix(runtime.layers, tmp_path / "mix.wav", RATE)
    assert (layer.playhead, layer._phase) == (321, 321.5)
    audio, rate = sf.read(path)
    assert rate == RATE and audio.shape == (2000, 2)
    indices = np.rint(audio * 8192 * np.sqrt(2)).astype(int)
    expected = np.arange(start, end)
    np.testing.assert_array_equal(indices[:, 1], -indices[:, 0])
    np.testing.assert_array_equal(indices[:512, 0], expected[:512])
    np.testing.assert_array_equal(indices[:, 0], expected)


@pytest.fixture
def cloud(runtime):
    adapter = Mock(spec=StabilityStableAudio3Engine)
    adapter.spec = StabilityStableAudio3Engine.spec
    adapter.is_available.return_value = True
    adapter.generate.return_value = GenerationResult(ramp(), RATE, adapter.spec.id, "stability", "test")
    runtime.engine_registry.register(adapter)
    runtime.router.engine_router = EngineRouter(runtime.engine_registry, default_provider="local")
    return adapter


def test_local_refuses_conflicting_model(runtime, cloud):
    result = runtime.generate("test", model=cloud.spec.id, provider="local", assign=False)
    cloud.generate.assert_not_called()
    assert result["status"] == "error"


def test_local_unavailable_never_calls_gateway(runtime, cloud):
    gateway = Mock()
    gateway.generate.return_value = GenerationResult(ramp(), RATE, "sfx", "elevenlabs", "test")
    runtime.router.gateway = {"sfx": gateway}
    result = runtime.generate("test", model="sfx", provider="local", assign=False)
    cloud.generate.assert_not_called()
    gateway.generate.assert_not_called()
    assert result["status"] == "error"


def test_overlapping_renders_have_distinct_placements_and_undo(runtime, monkeypatch):
    barrier = Barrier(2, timeout=10)

    def render(*args, **kwargs):
        barrier.wait()
        return ramp()

    monkeypatch.setattr(runtime.router, "_call_engine", render)
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(runtime.generate, ("first", "second")))
    assert all(reply["status"] == "ok" for reply in replies)
    slots = [reply["layer"] for reply in replies]
    assert None not in slots and len(set(slots)) == 2
    for count in (2, 1, 0):
        assert len(runtime.history) == count
        assert sum(not layer.is_empty for layer in runtime.layers.layers) == count
        if count:
            runtime.undo()


def test_render_skips_recording_destination(runtime, monkeypatch, capture):
    monkeypatch.setattr(runtime.router, "_call_engine", lambda *args, **kwargs: -ramp())
    assert runtime.record_start(1)["status"] == "ok"
    capture(ramp())
    result = runtime.generate("test")
    assert result["status"] == "ok"
    assert result["layer"] == 2
    assert runtime.layers.layers[0].state == LayerState.RECORDING
    runtime.record_stop()
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, ramp())


@pytest.mark.parametrize("seconds", ["1.5", "0.25"])
def test_decimal_record_duration(seconds):
    action = match_rules(f"record for {seconds} seconds")
    assert action.action == "record"
    assert action.duration == float(seconds)


def test_silence_command_preserves_takes(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    assert runtime.command("kill audio")["status"] == "ok"
    assert layer.muted and not runtime.layers.get_active_layers()
    np.testing.assert_array_equal(layer.buffer, ramp())


def test_command_stop_finishes_take_without_generation(runtime, capture, monkeypatch):
    render = Mock()
    monkeypatch.setattr(runtime.router, "_call_engine", render)
    assert runtime.record_start(1)["status"] == "ok"
    capture(ramp())
    assert runtime.command("stop")["status"] == "ok"
    assert not runtime.engine.is_recording
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, ramp())
    render.assert_not_called()


def test_emergency_silence_commits_partial_take_without_listening(runtime, capture):
    runtime.session.auto_listen = True
    callback = runtime.engine._on_record_complete = Mock()
    runtime.record_start(1)
    capture(ramp())
    assert runtime.command("kill audio")["status"] == "ok"
    assert not runtime.engine.is_recording
    layer = runtime.layers.layers[0]
    np.testing.assert_array_equal(layer.buffer, ramp())
    assert layer.muted and not runtime.layers.get_active_layers()
    callback.assert_not_called()


def test_capture_refusals_leave_undo_and_audio_intact(runtime, capture):
    runtime.record_start(1)
    capture(ramp())
    steps = len(runtime.history)
    for result in (runtime.reset(), runtime.undo(), runtime.rescan_devices(),
                   runtime.open_session(), runtime.clear_layer(1)):
        assert result["status"] == "error"
    assert len(runtime.history) == steps
    capture(-ramp())
    runtime.record_stop()
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, np.concatenate([ramp(), -ramp()]))
    assert runtime.undo()["status"] == "ok"
    assert runtime.layers.layers[0].is_empty


@pytest.mark.parametrize("capture_type", ["command", "master"])
def test_non_layer_capture_protects_engine_and_broad_history(runtime, capture_type, monkeypatch):
    runtime.history.push_session("reset")
    runtime.undo()
    engine = runtime.engine
    if capture_type == "master":
        monkeypatch.setattr(engine, "is_master_recording", lambda: True)
    else:
        engine.start_command_capture()
    assert runtime.redo()["error"] == "busy"
    assert runtime.history.can_redo
    assert runtime.update_settings(block_size=256)["error"] == "busy"
    assert runtime.engine is engine
    assert runtime.config.block_size != 256


def test_failed_restart_rolls_back_clock(runtime, monkeypatch):
    restart = Mock(side_effect=[RuntimeError("test failure"), "restored"])
    monkeypatch.setattr(runtime, "restart_audio_engine", restart)
    result = runtime.update_settings(sample_rate=44100, block_size=256)
    assert result["status"] == "error"
    assert restart.call_count == 2
    assert runtime.config.sample_rate == runtime.layers.sample_rate == runtime.session.sample_rate == RATE
    assert all(layer.sample_rate == RATE for layer in runtime.layers.layers)


@pytest.mark.parametrize("target", ["first_empty", 1])
def test_recording_starts_during_render(runtime, monkeypatch, capture, target):
    def render(*args, **kwargs):
        runtime.record_start(1)
        capture(ramp())
        return -ramp()

    monkeypatch.setattr(runtime.router, "_call_engine", render)
    result = runtime.generate("test", target_layer=target)
    assert result["layer"] == (2 if target == "first_empty" else None)
    assert len(runtime.history) == (1 if target == "first_empty" else 0)
    assert runtime.layers.layers[0].state == LayerState.RECORDING
    runtime.record_stop()
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, ramp())


def test_conflicting_routing_decision_rejected_before_adapter(runtime, cloud):
    from oram.engines.adapter import GenerationRequest
    from oram.engines.capabilities import EngineProvider
    from oram.engines.router import EngineUnavailableError, RoutingDecision

    decision = RoutingDecision(engine_id=cloud.spec.id, provider="local", reason="stale", confidence=1)
    request = GenerationRequest(prompt="test", provider=EngineProvider.LOCAL)
    with pytest.raises(EngineUnavailableError):
        runtime.router.engine_router.execute(request, decision)
    cloud.generate.assert_not_called()


def test_unknown_choices_and_timeout_never_retry_another_provider(runtime, cloud):
    gateway = Mock()
    runtime.router.gateway = {"sfx": gateway}
    for provider, model in (("typo", "sfx"), ("auto", "badmodel"), ("local", "stable-audio-3")):
        assert runtime.generate("test", model=model, provider=provider)["status"] == "error"
    cloud.generate.assert_not_called()
    cloud.generate.side_effect = TimeoutError("unknown provider outcome")
    assert runtime.generate("test", model="sfx", provider="auto")["status"] == "error"
    cloud.generate.assert_called_once()
    gateway.generate.assert_not_called()


def test_local_command_and_auto_listen_cannot_dispatch_to_remote(runtime, cloud, monkeypatch):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp(12000))
    runtime.session.auto_listen = True
    runtime.config.generator_backend = "auto"
    runtime.router.gateway = {"sfx": Mock(), "music": Mock()}
    monkeypatch.setattr(runtime.router, "_run_reserved", lambda target, *args: target(*args))
    execute = Mock(wraps=runtime.router.engine_router.execute)
    monkeypatch.setattr(runtime.router.engine_router, "execute", execute)
    runtime.router.on_record_complete(layer)
    runtime.command("generate from layer 1", provider="local")
    assert execute.call_count == 2
    assert all(call.args[0].provider.value == "local" for call in execute.call_args_list)
    cloud.generate.assert_not_called()
    for adapter in runtime.router.gateway.values():
        adapter.generate.assert_not_called()


@pytest.mark.parametrize("token", ["0", "-1.25", "1.2.3", "abc.25", "1 second 2"])
def test_invalid_record_duration_never_becomes_a_different_take(token):
    assert match_rules(f"record for {token} seconds").action == "unknown"


@pytest.mark.parametrize("fmt,depth", [
    ("wav", 16), ("wav", 24), ("wav", 32), ("aiff", 16), ("aiff", 24), ("aiff", 32), ("flac", 16), ("flac", 24),
])
def test_export_formats(runtime, fmt, depth):
    assert runtime.update_settings(bit_depth=depth, rec_format=fmt)["status"] == "ok"
    runtime.layers.assign_recording(runtime.layers.layers[0], ramp())
    path = runtime.export_layer(1)["path"]
    info = sf.info(path)
    assert (info.frames, info.samplerate, info.format, info.subtype) == (512, RATE, fmt.upper(), f"PCM_{depth}")


def test_reject_unsupported_export_before_applying_changes(runtime, monkeypatch):
    result = runtime.update_settings(bit_depth=32, rec_format="flac", sample_rate=44100)
    assert result["error"] == "invalid_format"
    assert (runtime.config.rec_format, runtime.config.bit_depth, runtime.config.sample_rate) == ("wav", 24, RATE)
    monkeypatch.setenv("ORAM_BIT_DEPTH", "32")
    monkeypatch.setenv("ORAM_REC_FORMAT", "flac")
    with pytest.raises(ConfigError, match="FLAC"):
        OramConfig.from_env()


@pytest.mark.parametrize("failure", ["write", "truncated", "publish"])
def test_failed_export_never_publishes_or_replaces(runtime, monkeypatch, failure):
    from oram.audio import publication

    runtime.layers.assign_recording(runtime.layers.layers[0], ramp())
    previous = Path(runtime.export_layer(1)["path"])
    original = previous.read_bytes()
    write = sf.write

    def broken_write(path, audio, *args, **kwargs):
        write(path, audio[:1], *args, **kwargs)
        if failure == "write":
            raise OSError("disk full")

    if failure == "publish":
        monkeypatch.setattr(publication.os, "link", Mock(side_effect=OSError("disk full")))
    else:
        monkeypatch.setattr(sf, "write", broken_write)
    assert runtime.export_layer(1)["status"] == "error"
    assert list(previous.parent.iterdir()) == [previous]
    assert previous.read_bytes() == original


def test_concurrent_export_claims_distinct_names(runtime, monkeypatch):
    barrier = Barrier(2, timeout=5)
    write = sf.write

    def concurrent_write(*args, **kwargs):
        write(*args, **kwargs)
        barrier.wait()

    monkeypatch.setattr(sf, "write", concurrent_write)
    runtime.layers.assign_recording(runtime.layers.layers[0], ramp())
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(runtime.export_layer, (1, 1)))
    assert len({item["filename"] for item in replies}) == 2
    for reply in replies:
        assert Path(reply["path"]).name == reply["filename"]
        np.testing.assert_array_equal(sf.read(reply["path"])[0], ramp())


@pytest.mark.parametrize("phrase,value", [
    ("one point five seconds", 1.5), ("zero point two five seconds", 0.25),
    (".5 second", 0.5), ("half second", 0.5), ("one second", 1.0),
])
def test_complete_seconds_token(phrase, value):
    action = match_rules(f"overdub layer two {phrase}")
    assert action.target == 2 and action.duration == value


@pytest.mark.parametrize("token", ["1/2", "1,25", "minus one", "negative 1.5", "one point twenty"])
def test_ambiguous_durations_are_refused(token):
    assert match_rules(f"record for {token} seconds").action == "unknown"


def test_library_exports_keep_each_copy(runtime):
    sound = runtime.library.store_sound(ramp(), RATE, prompt="test", provider="local", model="mock")
    for fmt in ("wav", "aiff"):
        first = runtime.library.export_sound(sound.id, fmt)
        previous = first.read_bytes()
        second = runtime.library.export_sound(sound.id, fmt)
        assert first != second and first.read_bytes() == previous
        assert sf.info(first).subtype == sf.info(sound.path).subtype
        np.testing.assert_array_equal(sf.read(second)[0], ramp())


def test_live_master_preserves_existing_destination(tmp_path):
    from oram.audio.master_recorder import MasterBusRecorder

    recorder = MasterBusRecorder(sample_rate=RATE)
    path = tmp_path / "live.wav"
    path.write_bytes(b"existing")
    recorder.start(path)
    recorder.write(ramp())
    result = recorder.stop()
    assert path.read_bytes() == b"existing" and Path(result["path"]) != path
    np.testing.assert_array_equal(sf.read(result["path"])[0], ramp())


def test_queued_reverse_cannot_replace_an_overdub(runtime, capture, monkeypatch):
    from threading import Event

    from oram.dsp.reverse import reverse

    started, release = Event(), Event()

    def slow_reverse(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return reverse(*args, **kwargs)

    monkeypatch.setattr("oram.dsp.reverse.reverse", slow_reverse)
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    assert runtime.command("reverse")["status"] == "ok"
    try:
        assert started.wait(5)
        assert runtime.command("overdub")["status"] == "ok"
        capture(np.full_like(ramp(), 0.1))
    finally:
        release.set()
    runtime.router._dsp_workers[0].submit(lambda: None).result(timeout=5)
    assert layer.state == LayerState.RECORDING
    np.testing.assert_array_equal(layer.buffer, ramp())
    assert runtime.record_stop()["status"] == "ok"
    np.testing.assert_allclose(layer.buffer, ramp() + 0.07, atol=1e-6)
    assert layer.state == LayerState.ACTIVE
    assert runtime.undo()["status"] == "ok"
    np.testing.assert_array_equal(layer.buffer, ramp())


def test_failed_overdub_leaves_the_prior_take_playable(runtime, capture, monkeypatch):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    runtime.command("overdub")
    capture(ramp())
    monkeypatch.setattr(runtime.layers, "overdub", Mock(side_effect=ValueError("test failure")))
    assert runtime.record_stop()["status"] == "error"
    assert not runtime.engine.is_recording and layer.state == LayerState.ACTIVE
    assert not runtime.history.can_undo
    np.testing.assert_array_equal(layer.buffer, ramp())


def test_full_command_capture_belongs_to_push_to_talk_until_release(runtime, capture):
    engine = runtime.engine
    engine.start_command_capture(max_duration_seconds=0.005)
    capture(np.full((512, 2), 0.25, dtype=np.float32))
    assert runtime.update_settings(block_size=256)["error"] == "busy"
    assert runtime.rescan_devices()["error"] == "busy"
    np.testing.assert_array_equal(engine.stop_command_capture(), np.full((240, 1), 0.25))
    assert not runtime._capture_active()


def test_manual_stop_suppresses_auto_listen_but_timed_completion_still_works(runtime, capture, monkeypatch):
    runtime.engine._on_record_complete = runtime._on_record_complete
    runtime.session.auto_listen = True
    submit = Mock()
    monkeypatch.setattr(runtime.router, "_run_reserved", submit)
    runtime.record_start(1)
    capture(ramp())
    assert runtime.command("stop", provider="local")["status"] == "ok"
    submit.assert_not_called()
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, ramp())
    runtime.record_start(2, duration=0.005)
    capture(ramp())
    assert runtime.engine._auto_stop_pending
    runtime.engine.stop_recording(automatic=True)
    submit.assert_called_once()
    np.testing.assert_array_equal(runtime.layers.layers[1].buffer, ramp(240))


@pytest.mark.parametrize("text", ["summon quiet rain", "generate from layer 1"])
def test_silence_between_admission_and_worker_dispatch_cancels_the_render(runtime, monkeypatch, text):
    runtime.layers.assign_recording(runtime.layers.layers[0], ramp())
    runtime.router.generator = Mock()
    generate = Mock(return_value=ramp())
    monkeypatch.setattr(runtime.router, "_call_engine", generate)
    monkeypatch.setattr(runtime.router, "_run_reserved", lambda target, *args: target(*args))

    def interrupt(message):
        if message.startswith(("summon:", "listening and generating")):
            runtime.command("kill audio")

    monkeypatch.setattr(runtime.router, "_on_status", interrupt)
    runtime.command(text)
    generate.assert_not_called()
    assert runtime.layers.layers[1].is_empty and not runtime.layers.get_active_layers()


def test_plain_local_listen_skips_the_language_model(runtime, monkeypatch):
    runtime.layers.assign_recording(runtime.layers.layers[0], ramp(12000))
    adapter = runtime.router.llm_adapter = Mock()
    monkeypatch.setattr(runtime.router, "_run_reserved", lambda target, *args: target(*args))
    result = runtime.command("listen to layer 1 via hybrid", provider="local")
    assert result["action"]["action"] == "listen"
    assert runtime.router._listening_reports
    assert not adapter.mock_calls


def test_rate_change_cannot_relabel_already_rendered_audio(runtime, monkeypatch):
    def render(*args, **kwargs):
        assert runtime.update_settings(sample_rate=44100)["status"] == "ok"
        return ramp()

    monkeypatch.setattr(runtime.router, "_call_engine", render)
    reply = runtime.generate("test")
    assert reply["layer"] is None
    assert sf.info(reply["sound"]["path"]).samplerate == RATE
    assert runtime.session.sample_rate == 44100


def test_summon_acknowledgement_does_not_interpret_the_prompt_as_an_error(runtime, monkeypatch):
    runtime.router.generator = Mock()
    dispatch = Mock()
    monkeypatch.setattr(runtime.router, "_run_reserved", dispatch)
    reply = runtime.command("summon error tone")
    assert reply["status"] == "ok"
    dispatch.assert_called_once()


def test_zero_frame_take_preserves_redo(runtime, capture):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    runtime.set_volume(1, 0.45)
    runtime.undo()
    assert runtime.history.can_redo
    runtime.record_start(1)
    runtime.record_stop()
    assert runtime.history.can_redo and not runtime.history.can_undo
    runtime.redo()
    assert layer.volume == pytest.approx(0.45)


def test_typed_export_uses_a_fresh_archive_and_preserves_save_destination(runtime):
    layer = runtime.layers.layers[0]
    runtime.layers.assign_recording(layer, ramp())
    runtime.command("save")
    saved = runtime.session.archive_folder
    assert saved is not None
    original_id = runtime.session.id
    message = runtime.command("export mix")["message"]
    first = Path(message.removeprefix("session exported: ")) / "mix.wav"
    old = first.read_bytes()
    runtime.layers.assign_recording(layer, -ramp())
    second = Path(runtime.export_session_mix()["message"].removeprefix("session exported: ")) / "mix.wav"
    assert first != second and first.read_bytes() == old and second.read_bytes() != old
    assert runtime.session.archive_folder == saved and runtime.session.id == original_id


@pytest.mark.parametrize("phrase", ["1.5s", "1.5 sec", "1.5secs", "1.5 seconds"])
def test_abbreviated_seconds_never_turn_into_an_open_take(phrase):
    assert match_rules(f"record for {phrase}").duration == 1.5


@pytest.fixture(params=["web", "daemon"])
def http_client(request, runtime, monkeypatch):
    """Exercise the actual HTTP handlers without running hardware startup hooks."""
    from starlette.testclient import TestClient

    if request.param == "web":
        import oram.web.server as web

        monkeypatch.setattr(web, "_runtime", runtime)
        monkeypatch.setattr(web, "_DASHBOARD_TOKEN", "")
        monkeypatch.delenv("ORAM_DASHBOARD_TOKEN", raising=False)
        app, prefix = web.app, "/api"
    else:
        from oram_daemon.server import create_app

        app, prefix = create_app(runtime), ""
    client = TestClient(app, base_url="http://127.0.0.1")
    try:
        yield client, prefix
    finally:
        client.close()


def test_transport_http_paths(http_client, runtime, capture, monkeypatch):
    client, prefix = http_client
    runtime.session.auto_listen = True
    runtime.engine._on_record_complete = runtime._on_record_complete
    start_job = Mock()
    monkeypatch.setattr(runtime.router, "_run_reserved", start_job)

    def post(path, **data):
        return client.post(prefix + path, json=data)

    def command(text):
        return post("/command", text=text, provider="local").json()

    assert command("record layer two")["status"] == "ok"
    capture(ramp())
    assert post("/settings", block_size=256).status_code == 409
    assert post("/reset").status_code == 409
    capture(-ramp())
    assert command("stop")["action"]["action"] == "stop_recording"
    layer = runtime.layers.layers[1]
    expected = np.concatenate([ramp(), -ramp()])
    np.testing.assert_array_equal(layer.buffer, expected)
    assert post("/silence").json()["status"] == "ok" and layer.muted
    np.testing.assert_array_equal(layer.buffer, expected)
    assert post("/reset").json()["status"] == "ok" and layer.is_empty
    assert post("/undo").json()["status"] == "ok"
    np.testing.assert_array_equal(layer.buffer, expected)
    start_job.assert_not_called()


def test_explicit_local_http_never_dispatches_the_conflicting_cloud_model(http_client, cloud):
    client, prefix = http_client
    paths = ["/api/generate/text"] if prefix else ["/generate", "/plugin/generate"]
    for path in paths:
        result = client.post(path, json={"prompt": "test", "provider": "local", "model": cloud.spec.id})
        assert result.json()["status"] == "error"
    cloud.generate.assert_not_called()


def test_push_to_talk_restarts_on_the_first_press_after_silence(runtime, capture):
    from oram.command.push_to_talk import PushToTalk

    ptt = PushToTalk()
    ptt.toggle(runtime.engine)
    capture(ramp())
    runtime.command("silence")
    assert not ptt.is_active
    ptt.toggle(runtime.engine)
    assert ptt.is_active and runtime.engine.is_command_capturing
    capture(np.full_like(ramp(), 0.25))
    np.testing.assert_array_equal(ptt.toggle(runtime.engine), np.full((512, 1), 0.25))


def test_open_undo_restores_archive_identity_and_the_next_save(runtime):
    runtime.layers.assign_recording(runtime.layers.layers[0], ramp())
    runtime.command("save")
    first = runtime.session.archive_folder
    runtime.reset()
    runtime.layers.assign_recording(runtime.layers.layers[0], -ramp())
    runtime.command("save")
    second = runtime.session.archive_folder
    assert first != second
    assert runtime.open_session(first.name)["status"] == "ok"
    assert runtime.session.id == first.name
    runtime.undo()
    assert runtime.session.id == second.name
    assert runtime.session.archive_folder == second
    runtime.command("save")
    assert runtime.session.archive_folder == second
    np.testing.assert_array_equal(sf.read(first / "stems" / "layer_1.wav")[0], ramp())


def test_stop_publishes_only_the_recorded_slot_if_selection_moves(runtime, capture, monkeypatch):
    first, second = runtime.layers.layers[:2]
    runtime.layers.assign_recording(second, -ramp())
    selected_waveform = Mock(wraps=second.compute_waveform)
    monkeypatch.setattr(second, "compute_waveform", selected_waveform)
    runtime.record_start(1)
    capture(ramp())
    runtime.command("select layer 2")
    assert runtime.command("Stop.")["status"] == "ok"
    np.testing.assert_array_equal(first.buffer, ramp())
    np.testing.assert_array_equal(second.buffer, -ramp())
    assert runtime.layers.selected_layer is second
    selected_waveform.assert_not_called()


def test_upload_body_cannot_replace_a_later_take(http_client, runtime, monkeypatch):
    import io

    from starlette.requests import Request

    client, prefix = http_client
    path = "/api/upload-layer" if prefix else "/layer/upload"
    data = io.BytesIO()
    sf.write(data, -ramp(1024), RATE, format="WAV")
    original = Request.body
    layer = runtime.layers.layers[0]

    async def slow_upload(request):
        runtime.layers.assign_recording(layer, ramp(256))
        return await original(request)

    monkeypatch.setattr(Request, "body", slow_upload)
    response = client.post(path, content=data.getvalue())
    assert response.status_code == 409
    assert response.json()["error"] == "busy"
    np.testing.assert_array_equal(layer.buffer, ramp(256))


def _finish(runtime, receipt):
    job = runtime.router.jobs.jobs[receipt["job_id"]]
    assert job.done.wait(5)
    return runtime.router.jobs.lookup(job.id)


def test_command_and_api_share_admission_and_provider_limits(runtime, monkeypatch):
    from threading import Event

    gate, entered = Event(), Barrier(5, timeout=5)
    runtime.router.generator = Mock()

    def render(*args, **kwargs):
        entered.wait()
        assert gate.wait(5)
        return ramp()

    monkeypatch.setattr(runtime.router, "_call_engine", render)
    try:
        first = runtime.command("summon plucks", provider="local")
        second = runtime.generate("wind", provider="local", wait=False)
        assert runtime.generate("full", provider="local", wait=False)["error"] == "busy"
        jobs = [first, second, runtime.generate("a", assign=False, wait=False),
                runtime.generate("b", assign=False, wait=False)]
        entered.wait()
        assert runtime.generate("c", assign=False)["error"] == "busy"
        assert runtime.command("summon more")["error"] == "busy"
        assert (first["target"], second["target"]) == (1, 2)
        assert runtime.state()["generation_busy"]
    finally:
        gate.set()
    results = [_finish(runtime, reply) for reply in jobs]
    assert [r["state"] for r in results] == ["placed", "placed", "saved_only", "saved_only"]
    assert len(runtime.history) == 2 and len(runtime.library.list_sounds()) == 4


@pytest.mark.parametrize("interrupt", ["reset", "recall", "silence", "capture"])
def test_delayed_command_keeps_asset_without_stale_placement(runtime, capture, monkeypatch, interrupt):
    from threading import Event

    ready, gate = Event(), Event()
    runtime.router.generator = Mock()
    original = runtime.session.id
    if interrupt == "recall":
        runtime.command("save session")
        original = runtime.session.id

    def render(*args, **kwargs):
        ready.set()
        assert gate.wait(5)
        return -ramp()

    monkeypatch.setattr(runtime.router, "_call_engine", render)
    reply = runtime.command("summon texture")
    assert ready.wait(5)
    try:
        if interrupt == "reset":
            runtime.reset()
        elif interrupt == "recall":
            assert runtime.open_session()["status"] == "ok"
        elif interrupt == "capture":
            runtime.record_start(1)
            capture(ramp())
            runtime.record_stop()
            for layer in runtime.layers.layers[1:]:
                runtime.layers.assign_recording(layer, ramp())
        else:
            runtime.command("silence")
        revision = runtime.session.edit_revision
    finally:
        gate.set()
    result = _finish(runtime, reply)
    assert result["state"] == "saved_only" and result["layer"] is None
    assert result["sound"]["session_id"] == original and runtime.session.edit_revision == revision
    assert len(runtime.library.list_sounds()) == 1 and not runtime.router.jobs.owners


def test_http_job_reconnect_dedup_and_running_discard(http_client, runtime, monkeypatch):
    from threading import Event

    ready, gate = Event(), Event()
    client, prefix = http_client
    path = ("/api/generate/text" if prefix else "/generate") + "?wait=false"

    def render(*args, **kwargs):
        ready.set()
        assert gate.wait(5)
        return ramp()

    spy = Mock(side_effect=render)
    monkeypatch.setattr(runtime.router, "_call_engine", spy)
    headers = {"Idempotency-Key": "performance-1"}
    try:
        initial = client.post(path, json={"prompt": "p"}, headers=headers).json()
        assert ready.wait(5) and initial["outcome"] == "queued"
        assert initial["state"] == "queued" and initial["description"] == "p"
        lookup = prefix + "/jobs/" + initial["job_id"]
        assert client.get(lookup).json()["state"] == "rendering"
        assert client.post(path, json={"prompt": "p"}, headers=headers).json()["job_id"] == initial["job_id"]
        assert client.post(path, json={"prompt": "x"}, headers=headers).json()["error"] == "conflict"
        result = client.post(lookup + "/cancel").json()
        assert result["state"] == "discarded" and result["worker_active"]
        assert not runtime.router.jobs.owners
    finally:
        gate.set()
    assert client.get(lookup).json()["state"] == "discarded"
    assert client.get(prefix + "/jobs/none").status_code == 404
    assert spy.call_count == 1 and not runtime.library.list_sounds() and not runtime.history.can_undo


def test_deadline_releases_target_without_resubmitting(runtime, monkeypatch):
    from threading import Event

    gate = Event()
    monkeypatch.setattr(runtime.router.jobs, "TIMEOUT", 0.1)
    render = Mock(side_effect=lambda *a, **kw: gate.wait(3) and ramp())
    monkeypatch.setattr(runtime.router, "_call_engine", render)
    try:
        reply = runtime.generate("rain", request_id="unique")
        assert reply["state"] == "timed_out" and not runtime.router.jobs.owners
        assert runtime.generate("rain", request_id="unique")["job_id"] == reply["job_id"]
        assert render.call_count == 1
    finally:
        gate.set()


@pytest.mark.parametrize("method", ["post_json", "async_post_json", "post_multipart"])
def test_elevenlabs_ambiguous_timeout_never_replays(monkeypatch, method):
    import asyncio

    import httpx

    from oram.gateway.client import ElevenLabsHTTPClient

    asynchronous = method.startswith("async")
    spy = Mock(side_effect=httpx.ReadTimeout("unknown outcome"))
    monkeypatch.setattr(httpx.AsyncClient if asynchronous else httpx.Client, "stream", spy)
    client = ElevenLabsHTTPClient("test")
    try:
        with pytest.raises(httpx.ReadTimeout):
            reply = getattr(client, method)("/render", {})
            if asynchronous:
                asyncio.run(reply)
    finally:
        client.close()
    assert spy.call_count == 1


@pytest.mark.parametrize("slow", ["save", "analyze", "interpret"])
def test_terminal_stop_while_slow_command_pending(runtime, capture, monkeypatch, slow):
    from threading import Event

    from oram.app import TerminalCommands
    from oram.command.schemas import AnalyzeMixAction, RecordAction, SaveSessionAction

    entered, release = Event(), Event()

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return RecordAction() if slow == "interpret" else "done"

    log = []
    commands = TerminalCommands(runtime, log.append)
    runtime.route(RecordAction())
    assert runtime.engine.is_recording
    try:
        if slow == "interpret":
            monkeypatch.setattr(runtime.agent, "process_command", blocked)
            commands.typed("ambiguous phrase for interpreter")
        else:
            monkeypatch.setattr(runtime.router, f"_handle_{slow}", blocked)
            commands.route(SaveSessionAction() if slow == "save" else AnalyzeMixAction(), slow)
        assert entered.wait(2)
        commands.typed("save")
        assert "busy" in log[-1]
        commands.typed("stop")
        assert not runtime.engine.is_recording
        release.set()
        commands.pending[0].result(timeout=2)
        commands.poll()
        assert not runtime.engine.is_recording
    finally:
        release.set()
        commands.close()


@pytest.mark.parametrize("operation", ["cancel", "reset", "deadline"])
def test_library_write_in_flight_cannot_publish_late(runtime, monkeypatch, operation):
    from threading import Event

    entered, gate = Event(), Event()
    save = runtime.library.store_sound

    def blocked(*args, **kwargs):
        entered.set()
        assert gate.wait(5)
        return save(*args, **kwargs)

    monkeypatch.setattr(runtime.library, "store_sound", blocked)
    monkeypatch.setattr(runtime.router, "_call_engine", lambda *a, **kw: ramp())
    jobs = runtime.router.jobs
    reply = runtime.generate("first", target_layer=1, wait=False)
    key = reply["job_id"]
    try:
        assert entered.wait(3)
        if operation == "reset":
            runtime.reset()
        else:
            status = jobs.cancel(key, timeout=operation == "deadline")
            assert status["terminal"] == (operation == "deadline")
        assert not jobs.owners
        runtime.layers.assign_recording(runtime.layers.layers[0], -ramp())
        revision = runtime.session.edit_revision
    finally:
        gate.set()
    result = _finish(runtime, reply)
    import time
    until = time.monotonic() + 3
    while result["worker_active"] and time.monotonic() < until:
        time.sleep(0.005)
        result = jobs.lookup(key)
    assert not result["worker_active"]
    assert result["state"] == ("timed_out" if operation == "deadline" else "saved_only")
    assert result["saved"] == 1 and len(runtime.library.list_sounds()) == 1
    assert runtime.session.edit_revision == revision
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, -ramp())


def test_wrapped_provider_timeout_is_definitive_and_deduplicated(runtime, monkeypatch):
    import httpx

    def timeout(*a, **kw):
        raise RuntimeError("connection ended") from httpx.ReadTimeout("ambiguous response")

    render = Mock(side_effect=timeout)
    monkeypatch.setattr(runtime.router, "_call_engine", render)
    reply = runtime.generate("wind", request_id="abc")
    assert reply["state"] == "timed_out" and reply["error"] == "timeout"
    replay = runtime.generate("wind", wait=False, request_id="abc")
    assert replay["outcome"] == "rejected" and replay["job_id"] == reply["job_id"]
    assert render.call_count == 1 and not runtime.router.jobs.owners


def test_terminal_stop_suppresses_late_speech(runtime, capture):
    from threading import Event

    from oram.app import TerminalCommands

    entered, gate = Event(), Event()
    stt = Mock()
    stt.transcribe.side_effect = lambda *args: entered.set() or (gate.wait(5) and "record")
    commands = TerminalCommands(runtime, runtime.append_log)
    try:
        runtime.record_start(1)
        capture(ramp())
        commands.transcribe(stt, ramp(), RATE)
        assert entered.wait(2)
        commands.typed("stop")
        assert not runtime.engine.is_recording
        gate.set()
        commands.transcription[0].result(timeout=2)
        commands.poll()
        assert not runtime.engine.is_recording
        np.testing.assert_array_equal(runtime.layers.layers[0].buffer, ramp())
    finally:
        gate.set()
        commands.close()


def test_input_mode_switch_cancels_ptt_even_from_auto_listen(runtime, capture):
    from oram.command.push_to_talk import PushToTalk

    ptt = PushToTalk()
    runtime.set_input_mode("listen")
    ptt.toggle(runtime.engine)
    runtime.session.listening = True
    capture(ramp())
    runtime.set_input_mode("prompt")
    assert not ptt.is_active and not runtime.session.listening
    assert ptt.toggle(runtime.engine) is None and ptt.is_active


def test_cancel_before_worker_start_releases_destination_and_never_dispatches(runtime, monkeypatch):
    jobs = runtime.router.jobs
    original = runtime.router._run_reserved
    pending = []
    monkeypatch.setattr(runtime.router, "_run_reserved", lambda target, *args: pending.append((target, args)))
    render = Mock(return_value=ramp())
    monkeypatch.setattr(runtime.router, "_call_engine", render)
    first = runtime.generate("first", target_layer=1, wait=False)
    assert runtime.generate("second", target_layer=1, wait=False)["error"] == "busy"
    assert jobs.cancel(first["job_id"])["state"] == "cancelled"
    second = runtime.generate("second", target_layer=1, wait=False)
    for target, args in pending:
        original(target, *args)
    assert _finish(runtime, second)["layer"] == 1
    assert render.call_count == 1
    assert jobs.lookup(first["job_id"])["state"] == "cancelled"
    assert not jobs.owners


def test_manual_generation_requires_provider_and_invalid_target_never_dispatches(runtime, cloud):
    runtime.config.engine_router_mode = "manual"
    assert runtime.generate("rain", target_layer=99)["error"] == "invalid_target"
    refused = runtime.generate("rain", provider="auto", model="auto")
    assert refused["status"] == "error" and "explicit" in refused["message"]
    assert not cloud.generate.called
    accepted = runtime.generate("rain", provider="stability")
    assert accepted["layer"] == 1 and cloud.generate.call_count == 1
