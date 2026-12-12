"""Deterministic checks for callback, speed preparation and state delivery."""

import asyncio
import json
import threading

import numpy as np
import pytest

from oram.audio import layer as layers
from oram.audio.layer import LayerManager
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.realtime import RealAudioEngine
from oram.ears import routes
from oram.service.frames import FrameBatch, FrameGate, SharedFrames
from oram.service.runtime import waveform_peaks
from oram.types import OramSession


def engine():
    device = RealAudioEngine(OramSession(id="test", scene="test"), LayerManager(48000), sample_rate=48000)
    device._has_input = True
    return device


def test_timed_stop_does_not_wait_for_filter(monkeypatch):
    device = engine()
    started, release, done = threading.Event(), threading.Event(), threading.Event()
    def wait():
        started.set()
        release.wait(5)

    monkeypatch.setattr(device.layers, "refresh_antialias_caches", wait)
    device._running = True
    device._on_record_complete = lambda layer: done.set()
    device._start_auto_stop_poller()
    try:
        assert started.wait(2)
        device.start_recording(1, duration_seconds=0.005)
        block = np.full((512, 2), 0.5, dtype="f")
        device._audio_callback(block, np.empty_like(block), 512, None, None)
        assert done.wait(2) and not device.is_recording
        np.testing.assert_array_equal(device.layers.layers[0].buffer, block[:240])
        assert device.callback_count == 1 and device.callback_max_ns > 0
    finally:
        release.set()
        device.stop()
        device._maintenance_thread.join(2)
        device._filter_thread.join(2)
        assert not device._filter_thread.is_alive() and not device._maintenance_thread.is_alive()


def test_missed_capture_admission_counts_only_requested_frames():
    device = engine()
    device.start_recording(1, duration_seconds=0.005)
    block = np.zeros((512, 2), "f")
    with device._capture_gate:
        device._audio_callback(block, np.empty_like(block), 512, None, None)
    assert device.capture_missed_frames == 240
    assert device.stop_recording() is None


@pytest.mark.parametrize("speed", [1.02, 1.5, 2, 3.37, 4, 7.92, 8])
@pytest.mark.parametrize("reverse", [False, True])
def test_cold_matches_periodic_prepared_source(speed, reverse):
    manager = LayerManager()
    layer = manager.layers[0]
    source = np.random.default_rng(57).uniform(-0.7, 0.7, (3271, 2)).astype("f")
    manager.assign_buffer(layer, source)
    manager.set_loop_region(layer, 100, 3217)
    manager.set_loop_fades(layer, 48, 65)
    manager.set_playback_reverse(layer, reverse)
    layer.speed = speed
    layer.playhead, layer._phase = 3199, 3199.25
    mixer = Mixer()
    cold = mixer._pull_block(layer, 1003)
    assert layer._aa_cache is None
    manager.refresh_antialias_caches()
    assert layer._aa_cache is not None
    np.testing.assert_allclose(cold, mixer._pull_block(layer, 1003), atol=2e-7)


def test_cold_rejects_alias_and_survives_cache_cap(monkeypatch):
    manager = LayerManager(48000)
    layer = manager.layers[0]
    tone = 0.25 * np.sin(2 * np.pi * 17000 * np.arange(48000) / 48000)
    manager.assign_buffer(layer, tone)
    layer.speed = 2
    monkeypatch.setattr(layers, "MAX_FILTER_BYTES", 1024)
    manager.refresh_antialias_caches()
    assert layer._aa_cache is None
    first = Mixer().mix_block_and_advance([layer], 512, workspace=MixerWorkspace.create(512))
    assert 0 < np.sqrt(np.mean(first**2)) < 1e-5


def test_failed_or_superseded_filter_cannot_publish_or_starve_neighbours(monkeypatch):
    manager = LayerManager()
    original = layers._band_limit_for_speed
    calls = []
    for i, layer in enumerate(manager.layers):
        manager.assign_buffer(layer, np.full((100, 2), 0.1, dtype="f"))
        layer.speed = 2 + i

    def build(buf, speed, *, cancelled, one_shot=False):
        calls.append(speed)
        if speed == 2:
            raise ValueError("failed build")
        if speed == 3:
            manager.layers[1].speed = 1
            assert cancelled()
        return original(buf, speed, cancelled=cancelled)

    monkeypatch.setattr(layers, "_band_limit_for_speed", build)
    manager.refresh_antialias_caches()
    assert calls == [2, 3, 4, 5]
    assert [layer._aa_cache is not None for layer in manager.layers] == [False, False, True, True]


def test_unity_rollback_matches_wrapped_reverse_and_limiter(monkeypatch):
    manager = LayerManager()
    rng = np.random.default_rng(36)
    for i, layer in enumerate(manager.layers):
        manager.assign_buffer(layer, rng.uniform(-0.9, 0.9, (100, 2)).astype("f"))
        manager.set_loop_region(layer, 3, 7 + i * 13)
        manager.set_loop_fades(layer, 2, 1)
        manager.set_playback_reverse(layer, bool(i % 2))
    clone = manager.snapshot()
    mixer = Mixer()
    monkeypatch.setenv("ORAM_FAST_UNITY", "0")
    old = Mixer()
    workspace = MixerWorkspace.create(512)
    for n in (512, 64, 3, 1, 128):
        actual = mixer.mix_block_and_advance(manager.layers, n, workspace=workspace)
        expected = old.mix_block_and_advance(clone.layers, n)
        np.testing.assert_array_equal(actual, expected)


def test_block_math_holds_no_publication_lock(monkeypatch):
    device = engine()
    layer = device.layers.layers[0]
    device.layers.assign_buffer(layer, np.full((1024, 2), 0.25, "f"))
    pull = device.mixer._resample_region_into

    def while_mixing(*args, **kwargs):
        assert layer._buf_lock.acquire(blocking=False)
        layer._buf_lock.release()
        device.layers.assign_buffer(layer, np.zeros((100, 2), "f"))
        return pull(*args, **kwargs)

    monkeypatch.setattr(device.mixer, "_resample_region_into", while_mixing)
    out = device.mixer.mix_block_and_advance([layer], 64)
    np.testing.assert_allclose(out, 0.25 / np.sqrt(2))
    assert layer.playhead == 0


@pytest.mark.parametrize("n", [1, 63, 257, 65537, 200003])
def test_bounded_waveform_reduction_matches_direct_bins(n):
    manager = LayerManager()
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.random.default_rng(1).uniform(-0.7, 0.7, (n, 2)).astype("f"))
    actual = waveform_peaks(layer, 81)
    edges = np.linspace(0, n, 82, dtype=np.int64)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        region = layer.buffer[a:b].astype("d")
        peak = [round(float(f(region)), 5) for f in (np.min, np.max)] if b > a else [0, 0]
        rms = round(float(np.sqrt(np.mean(region**2))), 5) if b > a else 0
        assert actual["peaks"][i] == peak and actual["rms"][i] == rms


def test_technical_cache_isolated_by_window_and_rate(monkeypatch):
    calls = []
    original = routes.analyze_buffer
    def analyze(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(routes, "analyze_buffer", analyze)
    audio = np.random.default_rng(571).uniform(-0.1, 0.1, (2048, 2)).astype("f")
    route = routes.TechnicalRoute()
    report = route.listen(audio, 48000)
    report.technical.duration = -1
    assert route.listen(audio.copy(), 48000).technical.duration > 0
    route.listen(audio, 44100)
    audio[0, 0] += 0.1
    route.listen(audio, 48000)
    assert len(calls) == 3


def test_frame_coalescing_and_cancellation():
    async def run():
        started, release = threading.Event(), threading.Event()
        calls = []
        def state():
            calls.append(1)
            started.set()
            release.wait(2)
            return {"scene": "ok"}
        frames = SharedFrames(state)
        assert not calls
        readers = [asyncio.create_task(frames.latest()) for _ in range(4)]
        assert await asyncio.to_thread(started.wait, 2)
        readers[0].cancel()
        release.set()
        result = await asyncio.gather(*readers, return_exceptions=True)
        assert isinstance(result[0], asyncio.CancelledError)
        assert result[1] is result[2] is result[3]
        assert len(calls) == 1
    asyncio.run(run())


def test_slow_socket_gets_full_state_and_heartbeat():
    def batch(position, scene="a"):
        return FrameBatch({"scene": scene, "layers": [{"slot": 1, "playhead_pct": position, "waveform": [0.3]}]})
    fast, slow, legacy = FrameGate(meters=True), FrameGate(meters=True), FrameGate()
    for gate in [fast, slow, legacy]:
        assert json.loads(gate.select(batch(0), 0))["scene"] == "a"
        assert gate.select(batch(0), 0.1) is None
    idle = FrameBatch({**batch(0).state, "audio_callbacks": 125, "audio_callback_max_ns": 80000})
    assert fast.select(idle, 0.2) is None and legacy.select(idle, 0.2) is None
    assert json.loads(fast.select(batch(1), 1))["type"] == "meters"
    assert json.loads(legacy.select(batch(1), 1))["scene"] == "a"
    assert json.loads(fast.select(batch(2, "b"), 2))["scene"] == "b"
    assert json.loads(fast.select(batch(3, "b"), 3))["type"] == "meters"
    assert json.loads(slow.select(batch(3, "b"), 3))["scene"] == "b"
    assert json.loads(fast.select(batch(4, "b"), 12))["scene"] == "b"


@pytest.mark.parametrize("speed", [1.05, 4, 8])
def test_short_noisy_loops_do_not_jump_on_filter_handoff(speed):
    manager = LayerManager()
    layer = manager.layers[0]
    mixer = Mixer()
    rng = np.random.default_rng(47)
    for length in range(1, 65):
        manager.assign_buffer(layer, rng.uniform(-0.4, 0.4, (length, 2)).astype("f"))
        layer.speed = speed
        cold = mixer._pull_block(layer, 256)
        manager.refresh_antialias_caches()
        np.testing.assert_allclose(cold, mixer._pull_block(layer, 256), atol=2e-7)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("speed", [1.05, 7.92, 16, 33, 128, 2048])
def test_sampler_cold_filter_after_large_transposition(speed, fast, monkeypatch):
    from oram.audio import mixer
    from oram.types import LayerMode
    if not fast:
        monkeypatch.setattr(mixer, "_FFT_OUT", False)
    manager = LayerManager(48000)
    layer = manager.layers[0]
    manager.assign_buffer(layer, 0.25 * np.sin(2 * np.pi * 2000 * np.arange(38400) / 48000))
    layer.layer_mode = LayerMode.SAMPLER
    layer.sampler.transpose = 12 * np.log2(speed)
    reader = Mixer(48000)
    frames = 67 if speed == 2048 else 1027
    cold = reader._pull_block(layer, frames)
    manager.refresh_antialias_caches()
    warm = reader._pull_block(layer, frames)
    np.testing.assert_allclose(cold, warm, atol=2e-7)
    if speed >= 16:
        assert np.sqrt(np.mean(cold**2)) < 0.002


@pytest.mark.parametrize("semitones,cents,voices,n", [(72, 0, 4, 64), (120, 1200, 1, 512)])
def test_live_sampler_first_block_is_prepared_and_audible(semitones, cents, voices, n, monkeypatch):
    from oram.types import LayerMode

    manager = LayerManager()
    for i, layer in enumerate(manager.layers[:voices]):
        samples = np.arange(4093) * (2 * np.pi / 4093)
        manager.assign_buffer(layer, 0.05 + 0.1 * np.cos(samples + i))
        layer.layer_mode = LayerMode.SAMPLER
        layer.sampler.transpose, layer.sampler.fine_tune = semitones, cents
    expected = Mixer().mix_block_and_advance(manager.snapshot().layers, n)
    assert np.max(np.abs(expected)) > 0.01
    device = RealAudioEngine(OramSession(id="test", scene="test"), manager, block_size=n)
    monkeypatch.setattr(device.mixer, "_cold_block", lambda *args: pytest.fail("live sampler filtered on callback"))
    out = np.empty((n, 2), "f")
    device._audio_callback(np.zeros_like(out), out, n, None, None)
    assert device._callback_error_count == 0
    np.testing.assert_allclose(out, expected, atol=2e-7)


def test_pending_sampler_holds_onset_without_silencing_backing():
    from oram.types import LayerMode

    device = engine()
    manager = device.layers
    a, b = manager.layers[:2]
    manager.assign_buffer(a, np.full((93, 2), 0.125, "f"))
    manager.assign_buffer(b, np.full((103, 2), 0.25, "f"))
    b.solo = True
    b.layer_mode = LayerMode.SAMPLER
    b.sampler.transpose = 72
    out = np.empty((64, 2), "f")
    device._audio_callback(np.zeros_like(out), out, 64, None, None)
    assert b.playhead == 0 and a.playhead == 64
    np.testing.assert_allclose(out, 0.125 / np.sqrt(2), atol=2e-7)
    manager.refresh_antialias_caches()
    device._audio_callback(np.zeros_like(out), out, 64, None, None)
    assert b.playhead == 64 * 64 % 103 and a.playhead == 128 % 93
    # The newly ready solo starts at full gain. The previous backing
    # fades away over five milliseconds, without delaying the solo.
    ramp = round(device.mixer.sample_rate * 0.005)
    expected = (0.25 + 0.125 * (1 - np.arange(1, 65) / ramp)) / np.sqrt(2)
    np.testing.assert_allclose(out[:, 0], expected, atol=2e-7)


@pytest.mark.parametrize("reverse", [False, True])
def test_oversized_sampler_cache_retains_period_and_origin(reverse, monkeypatch):
    from oram.types import LayerMode

    manager = LayerManager()
    layer = manager.layers[0]
    length = 133003  # second tile and non-integral grid ratio
    t = np.arange(length) * 2 * np.pi * 73 / length
    manager.assign_buffer(layer, np.column_stack((np.sin(t), np.cos(t))) * 0.25)
    layer.layer_mode = LayerMode.SAMPLER
    layer.sampler.transpose, layer.sampler.fine_tune = 72, -12.5
    layer.sampler.reverse = reverse
    layer.playhead, layer._phase = length - 2, length - 1.75
    manager.prepare_fast_playback()
    reference = Mixer()._pull_block(layer, 3021)
    layer._aa_cache = None
    monkeypatch.setattr(layers, "MAX_FILTER_BYTES", 65536 * 8)
    manager.prepare_fast_playback()
    assert layer._aa_cache.audio.nbytes == layers.MAX_FILTER_BYTES
    out = Mixer(realtime=True).mix_block_and_advance(manager.layers, 3021)
    np.testing.assert_allclose(out, reference / np.sqrt(2), atol=2e-7)


def test_archived_sampler_is_ready_on_publication_and_after_overdub(tmp_path):
    from oram.archive.session import create_session_folder, load_session_folder
    from oram.types import LayerMode

    manager = LayerManager()
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.full((4093, 2), 0.125, "f"))
    layer.layer_mode = LayerMode.SAMPLER
    layer.sampler.transpose = 72
    session = OramSession(id="test", scene="test", layers=manager.layers)
    folder = create_session_folder(session, manager, tmp_path, "fast")
    live = LayerManager()
    load_session_folder(folder, live)
    restored = live.layers[0]
    assert restored._aa_cache.source is restored.buffer
    capture = live.reserve_capture(restored)
    live.finish_recording(restored, np.zeros((4, 2), "f"), capture_id=capture, overdub=True)
    assert restored._aa_cache.source is restored.buffer
    out = Mixer(realtime=True).mix_block_and_advance(live.layers, 64)
    np.testing.assert_allclose(out, 0.125 / np.sqrt(2), atol=2e-7)


def test_failed_sampler_preparation_preserves_full_overdub_and_can_retry(monkeypatch):
    from oram.service.runtime import layer_state
    from oram.types import LayerMode

    manager = LayerManager()
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.full((512, 2), 0.125, "f"))
    layer.sampler.transpose = 72
    manager.set_layer_mode(layer, LayerMode.SAMPLER)
    assert layer._aa_cache.source is layer.buffer
    capture = manager.reserve_capture(layer)

    def fail(*args, **kwargs):
        raise ValueError("filter unavailable")

    take = np.arange(1, 17, dtype="f").reshape(8, 2) / 64
    with monkeypatch.context() as patch:
        patch.setattr(layers, "_band_limit_for_speed", fail)
        manager.finish_recording(layer, take, capture_id=capture, overdub=True)
    assert layer_state(layer)["preparing_playback"] and layer._aa_cache is None
    # Eight input samples at 64x occupy source frames 0, 64, …, 448.
    np.testing.assert_allclose(layer.buffer[::64], 0.125 + 0.7 * take, atol=1e-7)
    np.testing.assert_array_equal(layer.buffer[449:], 0.125)
    manager.refresh_antialias_caches()
    assert not layer_state(layer).get("preparing_playback")
    assert layer._aa_cache.source is layer.buffer
    assert not manager._filter_errors


def test_effect_sampler_activates_prepared_trim_with_current_bounds():
    from oram.types import LayerMode

    manager = LayerManager()
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.full((1000, 2), 0.125, "f"))
    layer.sampler.transpose, layer.sampler.start_point, layer.sampler.end_point = 72, 40, 950
    manager.set_layer_mode(layer, LayerMode.SAMPLER)
    new = np.full((400, 2), 0.25, "f")
    prepared = manager.prepare_effect_sampler(layer, new)
    assert prepared.source is not layer.buffer
    assert layer._aa_cache.source is layer.buffer
    manager.swap_buffer(layer, new, prepared=prepared)
    assert prepared.start == 40 and prepared.end == 400 and prepared.source is layer.buffer
    out = Mixer(realtime=True).mix_block_and_advance(manager.layers, 64)
    np.testing.assert_allclose(out, 0.25 / np.sqrt(2), atol=2e-7)
