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

    def build(buf, speed, *, cancelled):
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
