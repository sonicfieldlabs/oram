"""Regression cases for the edit timeline, capture ownership and archive transitions."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from oram.archive import session as archive
from oram.archive.lineage import format_lineage_text, get_chain
from oram.audio.mixer import Mixer
from oram.audio.realtime import RealAudioEngine
from oram.command.result import Outcome
from oram.command.schemas import ApplyEffectAction, ForkLayerAction, RemoveEffectAction
from oram.config import OramConfig
from oram.engines.registry import EngineRegistry
from oram.service import OramRuntime
from oram.service.history import SessionHistory
from oram.types import LayerMode, LayerState
from oram_library import OramLibrary


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(EngineRegistry, "from_config", lambda config: EngineRegistry())
    config = OramConfig(sample_rate=48000, mock_audio=True, generator_backend="mock", session_dir=tmp_path / "sessions")
    rt = OramRuntime(config, library=OramLibrary(tmp_path / "library"))
    try:
        yield rt
    finally:
        rt.shutdown()


def fill(rt, slot=0, frames=512, gain=1):
    layer = rt.layers.layers[slot]
    values = np.arange(frames, dtype=np.float32) / (4 * frames)
    rt.layers.assign_buffer(layer, np.column_stack((values, -values)) * gain)
    return layer


def wait_effect(rt, slot=0):
    return rt.router._dsp_tails[slot].result(timeout=5)


def test_noop_confirmation_failed_dsp_and_queue_rejection_preserve_redo(runtime, monkeypatch):
    layer = fill(runtime)
    runtime.set_volume(1, 0.5)
    runtime.undo()
    version = runtime.session.edit_revision
    original = layer.buffer
    assert runtime.command("clear layer 1")["outcome"] == "needs_confirmation"
    assert runtime.command("mute layer 2")["outcome"] == "rejected"
    assert runtime.command("unmute layer 1")["outcome"] == "unchanged"
    runtime.set_loop_fades(1, fade_in_seconds=0.0)
    runtime.set_inpaint_regions(1, [])
    monkeypatch.setattr("oram.dsp.reverse.reverse", Mock(side_effect=ValueError("offline")))
    assert runtime.command("reverse")["outcome"] == "queued"
    assert wait_effect(runtime).outcome == Outcome.REJECTED
    monkeypatch.setattr(runtime.router._dsp_slots, "acquire", lambda blocking: False)
    assert runtime.command("reverse")["error"] == "busy"
    assert layer.buffer is original and runtime.session.edit_revision == version
    assert not runtime.history.can_undo and runtime.history.can_redo
    runtime.redo()
    assert layer.volume == 0.5


def test_gestures_separate_immediate_drags_and_never_restore_transport(runtime, monkeypatch):
    layer = fill(runtime)
    clock = [1.0]
    monkeypatch.setattr("oram.service.history.time.monotonic", lambda: clock[0])
    runtime.set_volume(1, 0.8, gesture="drag-1")
    clock[0] += 10
    runtime.set_volume(1, 0.6, gesture="drag-1")
    runtime.set_volume(1, 0.5, gesture="drag-2")
    assert len(runtime.history) == 2 and runtime.history.held_bytes() == 0
    runtime.command("select layer 2")
    layer.playhead, layer._phase = 111, 111.75
    runtime.undo()
    assert layer.volume == 0.6
    runtime.undo()
    assert layer.volume == 1.0 and runtime.layers.selected == 1
    runtime.redo()
    assert layer.volume == 0.6 and (layer.playhead, layer._phase) == (111, 111.75)


def test_typed_change_set_and_one_entry_per_group(runtime):
    first, second = fill(runtime), fill(runtime, 1)
    result = runtime.command("mute all layers")
    assert result["outcome"] == "committed"
    assert set(result["changed"]) == {"layers.1.muted", "layers.2.muted"}
    assert runtime.undo()["changed"] == result["changed"]
    assert not first.muted and not second.muted
    assert not runtime.history.can_undo and runtime.history.can_redo
    runtime.redo()
    assert first.muted and second.muted


def test_speed_only_inverse_does_not_own_audio_or_cross_overdub(runtime):
    layer = fill(runtime)
    source = layer.buffer
    action = ApplyEffectAction(target=1, effect="speed", parameters={"speed": 1.5})
    assert runtime.route(action).outcome == Outcome.QUEUED
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    assert runtime.history.held_bytes() == 0 and layer.speed == 1.5
    layer.playhead, layer._phase = 123, 123.25
    runtime.undo()
    assert layer.speed == 1 and layer.buffer is source and layer._phase == 123.25
    runtime.redo()
    runtime.layers.overdub(layer, np.full((8, 2), 0.1, dtype=np.float32))
    mixed, take = layer.buffer, layer.take_id
    assert runtime.route(RemoveEffectAction()).outcome == Outcome.REJECTED
    assert layer.buffer is mixed and mixed is not source and layer.take_id == take
    runtime.undo()
    assert layer.speed == 1 and layer.buffer is mixed


def test_effect_specific_undo_reuses_history_and_preserves_later_controls(runtime):
    layer = fill(runtime)
    source, take, revision = layer.buffer, layer.take_id, layer.audio_id
    runtime.command("reverse")
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    processed = layer.buffer
    assert layer.take_id == take and layer.audio_id != revision
    runtime.set_volume(1, 0.4)
    assert runtime.route(RemoveEffectAction()).status == "ok"
    assert layer.buffer is source and layer.audio_id == revision and layer.volume == 0.4
    runtime.undo()
    assert layer.buffer is processed and layer.volume == 0.4
    runtime.redo()
    assert layer.buffer is source and layer.volume == 0.4


def test_overlapping_effects_commit_in_admission_order(runtime, monkeypatch):
    first, second = fill(runtime), fill(runtime, 1)
    render = runtime.router._render_effect
    started, release = Event(), Event()

    def slow(*args):
        started.set()
        assert release.wait(5)
        return render(*args)

    monkeypatch.setattr(runtime.router, "_render_effect", slow)
    runtime.route(ApplyEffectAction(target=2, effect="reverse"))
    assert started.wait(5)
    runtime.route(ApplyEffectAction(target="all", effect="speed", parameters={"speed": 1.5}))
    runtime.route(ApplyEffectAction(target=1, effect="reverse"))
    release.set()
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    assert first.effects_applied == ["speed", "reverse"]
    assert second.effects_applied == ["reverse", "speed"]
    assert len(runtime.history) == 3
    runtime.undo()
    runtime.undo()
    assert not first.effects_applied and second.effects_applied == ["reverse"]
    runtime.undo()
    assert not second.effects_applied


def test_multi_layer_publish_failure_rolls_back_and_preserves_redo(runtime, monkeypatch):
    first, second = fill(runtime), fill(runtime, 1)
    originals = first.buffer, second.buffer
    runtime.set_pan(1, 0.5)
    runtime.undo()
    publish = runtime.layers.swap_buffer

    def fail_second(layer, *args, **kwargs):
        if layer is second:
            raise ValueError("failed second write")
        publish(layer, *args, **kwargs)

    monkeypatch.setattr(runtime.layers, "swap_buffer", fail_second)
    runtime.route(ApplyEffectAction(target="all", effect="reverse"))
    assert wait_effect(runtime).outcome == Outcome.REJECTED
    assert first.buffer is originals[0] and second.buffer is originals[1]
    assert not first.effects_applied and not second.effects_applied
    assert not runtime.history.can_undo and runtime.history.can_redo


def test_undo_while_effect_is_running_cancels_stale_publication(runtime, monkeypatch):
    layer = fill(runtime)
    before = layer.buffer
    runtime.command("reverse")
    wait_effect(runtime)
    render = runtime.router._render_effect
    started, release = Event(), Event()

    def paused(*args):
        started.set()
        assert release.wait(5)
        return render(*args)

    monkeypatch.setattr(runtime.router, "_render_effect", paused)
    runtime.command("reverse")
    assert started.wait(5)
    runtime.undo()
    release.set()
    assert wait_effect(runtime).outcome == Outcome.CANCELLED
    assert runtime.history.can_redo and layer.buffer is before


def test_byte_and_entry_caps_count_distinct_buffers_on_both_stacks(runtime):
    layer = fill(runtime)
    size = layer.buffer.nbytes
    history = SessionHistory(runtime.session, runtime.layers, limit=3, max_bytes=size * 2)
    for i in range(5):
        with history.step(str(i), layer):
            fill(runtime, gain=(i + 1) / 8)
        assert history.held_bytes() <= size * 2
    assert len(history) == 2
    assert history.undo() == "4"
    assert history.can_redo and history.can_undo and history.held_bytes() == size * 2
    assert history.redo() == "4"
    assert history.held_bytes() == size * 2
    with history.step("big", layer):
        fill(runtime, frames=4096)
    assert history.undo() == "big"
    # Older stack entries are evicted, while the single newest redo entry is preserved.
    assert not history.can_undo and history.can_redo and history.redo_label == "big"
    for i in range(5):
        with history.step(str(i), layer):
            layer.pan = (i + 1) / 10
    assert len(history) == 3
    assert [history.undo() for _ in range(4)] == ["4", "3", "2", None]


def test_sampler_fork_matches_source_and_replacement_clears_regions(runtime):
    source = fill(runtime)
    source.layer_mode = LayerMode.SAMPLER
    source.sampler.start_point, source.sampler.end_point = 100, 500
    source.sampler.reverse, source.sampler.transpose, source.sampler.fine_tune = True, 7, 12.5
    source.playhead, source._phase = 234, 234.5
    source.inpaint_regions = [(130, 170)]
    source.effects_applied = ["reverb"]
    assert runtime.route(ForkLayerAction()).status == "ok"
    clone = runtime.layers.layers[1]
    assert clone.buffer is source.buffer and not clone.buffer.flags.writeable
    assert clone.audio_id == source.audio_id and clone.take_id != source.take_id
    assert clone.sampler == source.sampler and clone.sampler is not source.sampler
    np.testing.assert_array_equal(Mixer().mix_block([source], 400), Mixer().mix_block([clone], 400))
    clone.inpaint_regions.clear()
    clone.effects_applied.clear()
    assert source.inpaint_regions and source.effects_applied
    fill(runtime, frames=32)
    assert source.sampler.start_point == source.sampler.end_point == source.sampler.transpose == 0
    assert not source.effects_applied and not source.inpaint_regions and source._phase == 0
    assert clone.sampler.transpose == 7
    runtime.undo()
    assert clone.is_empty and source.length_samples == 32


def test_self_derivation_and_legacy_cycles_are_finite(runtime):
    first, second = fill(runtime), fill(runtime, 1)
    old = first.take_id
    runtime.layers.assign_generated_buffer(first, first.buffer, prompt="test", parent=first)
    assert first.parent_take_id == old and first.take_id != old and first.parent_layer_id is None
    first.parent_take_id = None
    first.parent_layer_id, second.parent_layer_id = second.id, first.id
    assert len(runtime.layers.get_lineage_chain(first.id)) == len(get_chain(first.id, runtime.layers.layers)) == 2
    assert format_lineage_text(runtime.layers.layers).count("L1 ") == 1
    first.parent_take_id = second.take_id
    fill(runtime, 1)
    assert len(runtime.layers.get_lineage_chain(first.id)) == len(get_chain(first.id, runtime.layers.layers)) == 1


@pytest.fixture
def device(runtime):
    engine = RealAudioEngine(runtime.session, runtime.layers, sample_rate=48000)
    engine._has_input = True
    runtime.engine = runtime.router.engine = engine
    return engine


def feed(engine, block):
    engine._audio_callback(block, np.empty_like(block), len(block), None, None)
    assert not engine._callback_error_count


def test_stale_capture_cannot_publish_or_consume_redo(runtime, device):
    layer = fill(runtime)
    runtime.set_pan(1, 0.2)
    runtime.undo()
    runtime.record_start(1)
    feed(device, layer.buffer)
    replacement = fill(runtime, gain=0.5).buffer
    assert runtime.record_stop()["status"] == "error"
    assert layer.buffer is replacement and layer.state == LayerState.ACTIVE
    assert runtime.history.can_redo and not device.is_recording
    runtime.record_start(1)
    assert runtime.record_stop()["outcome"] == "unchanged"


def test_finish_holds_reservation_and_auto_listen_receives_frozen_take(runtime, device, monkeypatch):
    observed = []
    device._on_record_complete = observed.append
    finish = runtime.layers.finish_recording

    def while_finishing(*args, **kwargs):
        assert device.is_recording and runtime.state()["recording_finishing"]
        assert runtime.reset()["error"] == "busy"
        assert runtime.record_start(1)["status"] == "error"
        finish(*args, **kwargs)

    monkeypatch.setattr(runtime.layers, "finish_recording", while_finishing)
    runtime.record_start(1, duration=0.005)
    block = np.full((512, 2), 0.25, dtype=np.float32)
    feed(device, block)
    device.stop_recording(automatic=True)
    assert len(runtime.history) == 1 and len(observed) == 1
    runtime.record_start(1)
    feed(device, -block)
    assert "layers.1.buffer" in runtime.record_stop()["changed"]
    assert observed[0] is not runtime.layers.layers[0] and not observed[0].buffer.flags.writeable
    np.testing.assert_array_equal(observed[0].buffer, block[:240])
    assert len(runtime.history) == 2
    runtime.undo()
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, block[:240])


def test_device_loss_saves_take_and_master_prefix_without_generation(runtime, device, tmp_path):
    block = np.full((128, 2), 0.25, dtype=np.float32)
    device._on_record_complete = Mock()
    device._running = True
    runtime.record_start(1)
    path = tmp_path / "lost.wav"
    device.start_master_recording(path)
    feed(device, block)
    device._stream_finished()
    assert device.is_recording
    device._recover_device_loss()
    assert not device.is_recording and runtime.state()["capture_error"]
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, block)
    assert sf.info(path).frames == len(block) and len(runtime.history) == 1
    device._on_record_complete.assert_not_called()


def test_full_disk_keeps_recovery_wav_and_reports_before_stop(runtime, monkeypatch, tmp_path):
    recorder = runtime.engine._master_recorder
    path = tmp_path / "concert.wav"
    path.write_bytes(b"previous master")
    block = np.full((64, 2), 0.25, dtype=np.float32)

    def fail(path, q):
        sf.write(path, block, 48000, subtype="FLOAT")
        raise OSError(28, "disk full")

    monkeypatch.setattr(recorder, "_stream_blocks", fail)
    recorder.start(path)
    recorder._thread.join(timeout=5)
    status = runtime.state()
    assert not status["master_recording"] and "disk full" in status["master_writer"]["error"]
    receipt = runtime.master_record("stop")
    assert receipt["status"] == "error"
    recovery = Path(receipt["partial_path"])
    assert recovery.name.endswith(".partial.wav")
    np.testing.assert_array_equal(sf.read(recovery)[0], block)
    assert path.read_bytes() == b"previous master"


def test_open_undo_save_and_redo_restore_the_correct_destination(runtime):
    first = fill(runtime)
    runtime.command("name session error tone")
    assert runtime.command("save session")["status"] == "ok"
    original = runtime.session.archive_folder
    runtime.reset()
    runtime.command("name session second")
    fill(runtime, 2)
    runtime.command("select layer 3")
    runtime.command("save session")
    second = runtime.session.archive_folder
    before = {p.name: p.read_bytes() for p in original.rglob("*") if p.is_file()}
    assert runtime.open_session(original.name)["status"] == "ok"
    assert runtime.layers.selected == 0 and runtime.session.archive_folder is None and not first.is_empty
    runtime.undo()
    assert runtime.session.archive_folder == second and runtime.layers.selected == 2
    assert runtime.session.scene == "second" and first.is_empty
    assert runtime.command("save session")["status"] == "ok"
    assert runtime.session.archive_folder == second
    assert {p.name: p.read_bytes() for p in original.rglob("*") if p.is_file()} == before
    runtime.redo()
    assert runtime.session.archive_folder is None
    runtime.command("save session")
    assert runtime.session.archive_folder not in (original, second)


def test_concurrent_save_is_one_revision_and_cannot_retarget_reset(runtime, monkeypatch):
    layer = fill(runtime)
    runtime.set_volume(1, 0.5)
    old = layer.buffer
    snapshot, proceed = Event(), Event()
    render = archive.export_mix

    def paused(*args):
        render(*args)
        snapshot.set()
        assert proceed.wait(5)

    monkeypatch.setattr(archive, "export_mix", paused)
    with ThreadPoolExecutor() as worker:
        save = worker.submit(runtime.command, "save session")
        assert snapshot.wait(5)
        try:
            runtime.reset()
            fill(runtime, gain=-1)
        finally:
            proceed.set()
        assert save.result(timeout=5)["status"] == "ok"
    assert runtime.session.archive_folder is None
    folder = Path(runtime.sessions()["sessions"][0]["path"])
    np.testing.assert_array_equal(sf.read(folder / "stems/layer_1.wav")[0], old)
    np.testing.assert_allclose(sf.read(folder / "mix.wav")[0], old * (0.5 * 2**-0.5), atol=2e-7)
    import json

    meta = json.loads((folder / "session.json").read_text())
    assert meta["edit_revision"] == 1 and meta["layers"][0]["playback"]["volume"] == 0.5


def test_reset_and_second_start_do_not_queue_behind_finish(runtime, device, monkeypatch):
    entered, release = Event(), Event()
    finish = runtime.layers.finish_recording

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        finish(*args, **kwargs)

    monkeypatch.setattr(runtime.layers, "finish_recording", paused)
    runtime.record_start(1)
    audio = np.full((32, 2), 0.2, dtype=np.float32)
    feed(device, audio)
    with ThreadPoolExecutor(max_workers=3) as pool:
        stop = pool.submit(runtime.record_stop)
        assert entered.wait(5)
        try:
            assert pool.submit(runtime.reset).result(timeout=2)["error"] == "busy"
            assert pool.submit(runtime.record_start, 2).result(timeout=2)["error"] == "busy"
        finally:
            release.set()
        assert stop.result(timeout=5)["status"] == "ok"
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, audio)
    assert len(runtime.history) == 1


def test_slow_recall_cannot_overwrite_intervening_edits(runtime, monkeypatch):
    from oram.archive import reader

    layer = fill(runtime)
    runtime.command("save session")
    entered, release = Event(), Event()
    read = reader.read_archive

    def paused(*args, **kwargs):
        data = read(*args, **kwargs)
        entered.set()
        assert release.wait(5)
        return data

    monkeypatch.setattr(reader, "read_archive", paused)
    with ThreadPoolExecutor() as pool:
        opening = pool.submit(runtime.open_session, "latest")
        assert entered.wait(5)
        try:
            assert runtime.set_volume(1, 0.55)["status"] == "ok"
        finally:
            release.set()
        assert opening.result(timeout=5)["error"] == "busy"
    assert layer.volume == 0.55 and len(runtime.history) == 1


def test_failed_open_preserves_redo_and_working_archive(runtime):
    layer = fill(runtime)
    runtime.command("save session")
    folder = runtime.session.archive_folder
    previous = layer.buffer
    runtime.set_pan(1, -0.3)
    runtime.undo()
    (folder / "stems/layer_1.wav").write_bytes(b"incomplete")
    assert runtime.open_session("latest")["outcome"] == "rejected"
    assert layer.buffer is previous and runtime.session.archive_folder == folder
    assert runtime.history.can_redo and not runtime.history.can_undo


@pytest.mark.parametrize("fmt,depth", [("wav", 32), ("flac", 24), ("aiff", 16)])
def test_manual_mix_and_stem_honor_format_archive_stays_pcm24(runtime, fmt, depth):
    layer = fill(runtime)
    layer.volume = 0.5
    assert runtime.update_settings(rec_format=fmt, bit_depth=depth)["status"] == "ok"
    stem, mix = runtime.export_layer(1), runtime.export_mix()
    assert stem["kind"] == "raw_stem" and mix["kind"] == "audible_mix"
    for path in (stem["path"], mix["path"]):
        info = sf.info(path)
        assert info.format == fmt.upper() and info.subtype == f"PCM_{depth}" and info.frames == 512
    np.testing.assert_allclose(sf.read(mix["path"])[0], layer.buffer * 0.5 * 2**-0.5, atol=2**-15)
    np.testing.assert_allclose(sf.read(stem["path"])[0], layer.buffer, atol=2**-15)
    runtime.command("save session")
    folder = runtime.session.archive_folder
    assert sf.info(folder / "mix.wav").subtype == sf.info(folder / "stems/layer_1.wav").subtype == "PCM_24"


def test_displayed_parent_slot_tracks_the_correct_take_through_undo(runtime):
    source = fill(runtime)
    child = runtime.layers.layers[1]
    runtime.layers.assign_generated_buffer(child, source.buffer, parent=source, prompt="wave")

    def displayed_parent():
        return runtime.state()["layers"][1]["parent_layer_id"]

    assert displayed_parent() == source.id
    runtime.clear_layer(1)
    assert displayed_parent() is None
    runtime.undo()
    assert displayed_parent() == source.id
    runtime.redo()
    fill(runtime)
    assert child.parent_take_id != source.take_id and displayed_parent() is None


def test_decode_started_before_reset_cannot_overwrite_a_new_recording(runtime, device, monkeypatch):
    import io

    from oram.audio.importer import decode_audio_bytes

    encoded = io.BytesIO()
    sf.write(encoded, np.full((1024, 2), -0.25), 48000, format="WAV")
    started, release = Event(), Event()

    def delayed_decode(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return decode_audio_bytes(*args, **kwargs)

    monkeypatch.setattr("oram.service.runtime.decode_audio_bytes", delayed_decode)
    with ThreadPoolExecutor() as workers:
        pending = workers.submit(runtime.upload_layer, target=1, filename="old.wav", data=encoded.getvalue())
        assert started.wait(5)
        try:
            assert runtime.reset()["status"] == "ok"
            assert runtime.record_start(1)["status"] == "ok"
            new = np.full((256, 2), 0.25, dtype=np.float32)
            feed(device, new)
            runtime.record_stop()
            revision, entries = runtime.session.edit_revision, len(runtime.history)
        finally:
            release.set()
        result = pending.result(timeout=5)
    assert result["status"] == "error" and result["error"] == "busy"
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, new)
    assert (runtime.session.edit_revision, len(runtime.history)) == (revision, entries)


def test_manual_mix_freezes_voices_and_rate_before_rendering(runtime, monkeypatch):
    from oram.audio import export

    render = export.export_mix
    started, release = Event(), Event()

    def paused(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return render(*args, **kwargs)

    monkeypatch.setattr(export, "export_mix", paused)
    with ThreadPoolExecutor() as workers:
        pending = workers.submit(runtime.export_mix)
        assert started.wait(5)
        try:
            assert runtime.update_settings(sample_rate=44100)["status"] == "ok"
            fill(runtime, frames=4410)
        finally:
            release.set()
        result = pending.result(timeout=5)
    assert result["status"] == "ok"
    audio, rate = sf.read(result["path"])
    assert rate == 48000 and len(audio) == rate and not audio.any()
    after, rate = sf.read(runtime.export_mix()["path"])
    assert rate == 44100 and len(after) == 4410 and after.any()


def test_undo_effect_refuses_to_overwrite_a_newer_loop_end(runtime):
    layer = runtime.layers.layers[0]
    audio = np.zeros((1000, 2), dtype=np.float32)
    audio[:400] = 0.25
    runtime.layers.assign_recording(layer, audio)
    runtime.set_loop_region(1)
    runtime.route(ApplyEffectAction(target=1, effect="trim_end"))
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    assert layer.length_samples == layer.looper.end_offset == 500
    assert runtime.set_loop_region(1, start_seconds=100 / 48000, end_seconds=200 / 48000)["status"] == "ok"
    revision = runtime.session.edit_revision
    assert runtime.route(RemoveEffectAction()).outcome == Outcome.REJECTED
    assert layer.length_samples == 500 and (layer.looper.start_offset, layer.looper.end_offset) == (100, 200)
    assert runtime.session.edit_revision == revision
    runtime.undo()
    assert runtime.route(RemoveEffectAction()).outcome == Outcome.COMMITTED
    assert layer.length_samples == layer.looper.end_offset == 1000


def test_failed_group_does_not_cancel_the_next_admitted_effect(runtime, monkeypatch):
    first, second = fill(runtime), fill(runtime, 1)
    originals = first.buffer, second.buffer
    publish, render = runtime.layers.swap_buffer, runtime.router._render_effect
    started, release = Event(), Event()

    def paused(*args):
        started.set()
        assert release.wait(5)
        return render(*args)

    def fail_second(layer, *args, **kwargs):
        if layer is second:
            raise ValueError("failed second write")
        return publish(layer, *args, **kwargs)

    monkeypatch.setattr(runtime.router, "_render_effect", paused)
    monkeypatch.setattr(runtime.layers, "swap_buffer", fail_second)
    runtime.route(ApplyEffectAction(target="all", effect="reverse"))
    assert started.wait(5)
    try:
        assert runtime.route(ApplyEffectAction(target=1, effect="reverse")).outcome == Outcome.QUEUED
    finally:
        release.set()
    assert wait_effect(runtime, 1).outcome == Outcome.REJECTED
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    assert first.effects_applied == ["reverse"] and second.buffer is originals[1]
    assert len(runtime.history) == 1
    runtime.undo()
    assert first.buffer is originals[0] and not first.effects_applied


@pytest.mark.parametrize("frames", [0, 256])
def test_live_controls_keep_their_history_separate_from_a_take(runtime, device, frames):
    layer = fill(runtime)
    original = layer.buffer
    runtime.set_volume(1, 0.8, gesture="a")
    runtime.set_volume(1, 0.6, gesture="b")
    runtime.undo()
    assert runtime.history.can_redo
    revision = runtime.session.edit_revision
    runtime.record_start(1)
    assert runtime.set_volume(1, 0.2, gesture="c")["outcome"] == "committed"
    assert not runtime.history.can_redo and runtime.session.edit_revision == revision + 1
    assert runtime.set_pan(1, -0.5)["outcome"] == "committed"
    assert runtime.command("mute layer 1")["outcome"] == "committed"
    assert layer.state == LayerState.RECORDING
    if frames:
        feed(device, np.full((frames, 2), 0.25, dtype=np.float32))
    runtime.record_stop()
    if frames:
        assert layer.length_samples == frames and layer.muted
        runtime.undo()
    assert layer.buffer is original and (layer.volume, layer.pan, layer.muted) == (0.2, -0.5, True)
    runtime.undo()
    assert not layer.muted
    runtime.undo()
    assert layer.pan == 0
    runtime.undo()
    assert layer.volume == 0.8
    for _ in range(3 + bool(frames)):
        runtime.redo()
    assert (layer.volume, layer.pan, layer.muted) == (0.2, -0.5, True)
    assert layer.length_samples == (frames or len(original))


def test_disconnect_blocks_timed_record_and_push_to_talk_until_input_reopens(runtime, device, monkeypatch):
    device._running = True
    block = np.full((256, 2), 0.25, dtype=np.float32)
    assert runtime.record_start(1)["status"] == "ok"
    feed(device, block)
    device._stream_finished()
    assert not device.has_input() and not runtime.state()["input_available"]
    device._recover_device_loss()
    assert runtime.record_start(1, duration=0.05)["status"] == "error"
    with pytest.raises(RuntimeError, match="unavailable"):
        device.start_command_capture()
    np.testing.assert_array_equal(runtime.layers.layers[0].buffer, block)
    assert not device.is_recording and runtime.reset()["status"] == "ok"

    device.input_device = 1
    monkeypatch.setattr("oram.audio.realtime.sd.query_devices", lambda _: {"max_input_channels": 2})
    monkeypatch.setattr("oram.audio.realtime.sd.Stream", Mock(return_value=Mock(latency=(0, 0))))
    monkeypatch.setattr(device, "_start_auto_stop_poller", lambda: None)
    device.start()
    assert device.has_input() and runtime.record_start(1, duration=0.05)["status"] == "ok"
    runtime.record_stop()
    device.stop()
    assert not device.has_input()


def test_disconnect_while_stream_is_opening_leaves_input_unavailable(runtime, device, monkeypatch):
    device.input_device = 1
    stream = Mock(latency=(0, 0))
    stream.start.side_effect = device._stream_finished
    monkeypatch.setattr("oram.audio.realtime.sd.query_devices", lambda _: {"max_input_channels": 2})
    monkeypatch.setattr("oram.audio.realtime.sd.Stream", Mock(return_value=stream))
    monkeypatch.setattr(device, "_start_auto_stop_poller", lambda: None)
    device.start()
    assert not device.has_input() and not device.is_running()
    assert runtime.record_start(1, duration=0.05)["status"] == "error"


def test_slow_master_stop_keeps_its_completion_for_poll_and_retry(runtime, device, monkeypatch, tmp_path):
    recorder = device._master_recorder
    write = recorder._write_file
    release = Event()

    def slow():
        assert release.wait(5)
        write()

    monkeypatch.setattr(recorder, "STOP_TIMEOUT", 0.01)
    monkeypatch.setattr(recorder, "_write_file", slow)
    path = tmp_path / "slow.wav"
    recorder.start(path)
    writer = recorder._thread
    block = np.full((128, 2), 0.25, dtype=np.float32)
    recorder.write(block)
    try:
        result = runtime.master_record("stop")
        assert result["outcome"] == "queued" and result["finishing"]
        assert not recorder.active and runtime.state()["master_writer"]["finishing"]
        assert runtime.master_record("start")["error"] == "busy"
        assert runtime.update_settings(block_size=256)["error"] == "busy"
        recorder.write(-block)
    finally:
        release.set()
        writer.join(timeout=5)
    status = runtime.state()["master_writer"]
    assert not status["finishing"] and status["path"] == str(path)
    result = runtime.master_record("stop")
    assert result["status"] == "ok" and result["samples"] == len(block)
    assert result["path"] == str(path) and not result["recording"]
    np.testing.assert_array_equal(sf.read(path)[0], block)
    assert runtime.master_record("stop")["status"] == "error"
    assert runtime.reset()["status"] == "ok"


def test_wait_for_master_disk_does_not_block_layer_stop(runtime, device, monkeypatch, tmp_path):
    recorder = device._master_recorder
    release = Event()
    write = recorder._write_file

    def slow():
        assert release.wait(5)
        write()

    monkeypatch.setattr(recorder, "_write_file", slow)
    recorder.start(tmp_path / "master.wav")
    runtime.record_start(1)
    feed(device, np.full((64, 2), 0.125, dtype=np.float32))
    with ThreadPoolExecutor() as workers:
        master = workers.submit(runtime.master_record, "stop")
        assert recorder._finished.wait(2)
        try:
            assert runtime.master_record("start")["error"] == "busy"
            take = workers.submit(runtime.record_stop)
            assert take.result(timeout=2)["status"] == "ok"
            assert not master.done()
        finally:
            release.set()
        assert master.result(timeout=5)["samples"] == 64
    assert runtime.layers.layers[0].length_samples == 64


def test_late_writer_failure_reports_only_the_recovery_path(runtime, device, monkeypatch, tmp_path):
    recorder = device._master_recorder
    release = Event()
    block = np.full((64, 2), 0.25, dtype=np.float32)

    def fail_late(stage, q):
        assert release.wait(5)
        sf.write(stage, block, 48000, subtype="FLOAT")
        raise OSError(28, "disk full")

    monkeypatch.setattr(recorder, "STOP_TIMEOUT", 0.01)
    monkeypatch.setattr(recorder, "_stream_blocks", fail_late)
    path = tmp_path / "late-error.wav"
    recorder.start(path)
    writer = recorder._thread
    try:
        assert runtime.master_record("stop")["finishing"]
    finally:
        release.set()
        writer.join(timeout=5)
    status = runtime.state()["master_writer"]
    assert not status["finishing"] and not status["path"] and "disk full" in status["error"]
    receipt = runtime.master_record("stop")
    assert receipt["status"] == "error" and not path.exists()
    assert receipt["partial_path"] == status["partial_path"]
    np.testing.assert_array_equal(sf.read(receipt["partial_path"])[0], block)


def test_slow_stop_preserves_reservation_without_blocking_silence(runtime, device, monkeypatch):
    started, release = Event(), Event()
    original = runtime.layers.assign_recording

    def blocked(*args, **kwargs):
        started.set()
        assert release.wait(5)
        original(*args, **kwargs)

    fill(runtime, 1)
    runtime.record_start(1)
    block = np.full((512, 2), 0.25, dtype="f")
    feed(device, block)
    monkeypatch.setattr(runtime.layers, "assign_recording", blocked)
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(runtime.record_stop)
        try:
            assert started.wait(2)
            assert runtime.reset()["error"] == "busy"
            assert pool.submit(runtime.command, "silence").result(timeout=2)["status"] == "ok"
            assert runtime.layers.layers[1].muted
        finally:
            release.set()
        assert pending.result(timeout=2)["status"] == "ok"
    layer = runtime.layers.layers[0]
    np.testing.assert_array_equal(layer.buffer, block)
    assert layer.muted and not device.is_recording


def test_silence_does_not_join_stalled_master_disk(runtime, device, monkeypatch, tmp_path):
    recorder = device._master_recorder
    release = Event()
    original = recorder._write_file

    def delayed():
        assert release.wait(5)
        original()

    monkeypatch.setattr(recorder, "_write_file", delayed)
    device._running = True
    device.start_master_recording(tmp_path / "master.wav")
    fill(runtime)
    feed(device, np.zeros((128, 2), "f"))
    with ThreadPoolExecutor(1) as worker:
        try:
            assert worker.submit(runtime.command, "silence").result(timeout=2)["status"] == "ok"
            assert runtime.layers.layers[0].muted and recorder.status()["finishing"]
            assert runtime.record_start(2)["status"] == "ok"
            runtime.record_stop()
        finally:
            release.set()
    assert runtime.master_record("stop")["samples"] == 128


@pytest.mark.parametrize("reverse", [False, True])
def test_delay_wraps_only_on_loops_and_does_not_stretch_hit_cursor(runtime, reverse):
    rate = runtime.session.sample_rate
    n = rate // 100
    samples = np.zeros((n, 2), "f")
    samples[51] = 0.3
    hit, loop = runtime.layers.layers[:2]
    runtime.layers.assign_generated_buffer(hit, samples, prompt="tap", one_shot=True)
    runtime.layers.assign_buffer(loop, samples)
    hit.reverse = reverse
    hit.playhead, hit._phase = 91, 91.25
    hit_source = hit.buffer
    runtime.route(ApplyEffectAction(target="all", effect="delay",
                                    parameters={"wet": 1, "feedback": 0, "time_ms": 20}))
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    assert loop.length_samples == n and loop.buffer[51, 0] == pytest.approx(0.3)
    assert np.max(np.abs(hit.buffer[:n])) < 1e-6
    assert hit.buffer[2 * n + 51, 0] == pytest.approx(0.3)
    assert hit._phase == 91.25 + (hit.length_samples - n if reverse else 0)
    Mixer().advance_playhead(hit, hit.length_samples)
    runtime.undo()
    assert hit.buffer is hit_source and hit._ended
    runtime.redo()
    assert hit._ended and not Mixer().mix_block_and_advance([hit], 256).any()


@pytest.mark.parametrize("name", ["reverb", "spatial_far", "stretch_breathe"])
def test_one_shot_has_audible_reverb_tail(runtime, name):
    hit = fill(runtime, frames=4096)
    hit.one_shot = True
    runtime.route(ApplyEffectAction(target=1, effect=name))
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    assert hit.length_samples > 8192 and np.max(np.abs(hit.buffer[8192:])) > 1e-4


def test_retrigger_after_muting_finished_hit_does_not_leak_onset(runtime):
    hit = fill(runtime, frames=128)
    hit.one_shot = True
    mixer = Mixer(realtime=True)
    assert mixer.mix_block_and_advance([hit], 256).any() and hit._ended
    runtime.command("mute layer 1")
    runtime.command("retrigger layer 1")
    assert not mixer.mix_block_and_advance([hit], 256).any()


@pytest.mark.parametrize("name", ["granular", "reverb", "delay", "phaser", "flanger", "chorus", "bitcrush", "distortion"])
def test_fully_dry_effect_does_not_change_seam_or_history(runtime, name):
    layer = fill(runtime, frames=14000)
    original = layer.buffer
    runtime.route(ApplyEffectAction(target=1, effect=name, parameters={"wet": 0}))
    assert wait_effect(runtime).outcome == Outcome.UNCHANGED
    assert layer.buffer is original and not runtime.history.can_undo


def test_granular_mix_reaches_dsp(runtime, monkeypatch):
    layer = fill(runtime, frames=14000)
    effect = Mock(return_value=layer.buffer)
    monkeypatch.setattr("oram.dsp.granular.granular", effect)
    runtime.route(ApplyEffectAction(target=1, effect="granular", parameters={"wet": 0.21}))
    assert wait_effect(runtime).outcome == Outcome.COMMITTED
    assert effect.call_args.kwargs["wet"] == 0.21
