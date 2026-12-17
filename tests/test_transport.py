"""Sample-by-sample transport oracles independent of the production cursor."""

import math

import numpy as np
import pytest
import soundfile as sf

from oram.audio.export import export_mix
from oram.audio.layer import LayerManager
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.types import LayerMode


def _region(mode, length, speed, reverse):
    manager = LayerManager(sample_rate=48000)
    layer = manager.layers[0]
    start, end = 123, 123 + length
    source = np.full((end + 37, 2), 0.9, dtype=np.float32)
    indices = np.arange(length)
    source[start:end, 0] = (indices + 1) / 8192
    source[start:end, 1] = ((indices * 13) % 31 - 15) / 128
    manager.assign_buffer(layer, source)
    if mode == LayerMode.LOOPER:
        manager.set_loop_region(layer, start, end)
        layer.looper.half_speed = speed == 0.5
        layer.looper.double_speed = speed == 2
        layer.speed = 1.0 if speed in (0.5, 2.0) else speed
    else:
        layer.layer_mode = mode
        layer.sampler.start_point, layer.sampler.end_point = start, end
        semitones = 12 * math.log2(speed)
        layer.sampler.transpose = round(semitones)
        layer.sampler.fine_tune = (semitones - round(semitones)) * 100
    manager.set_playback_reverse(layer, reverse)
    return manager, layer, source[start:end]


def _reference(region, speed, reverse, frames, phase=0.0):
    # Hermite form with centered tangents. The reversed array has its own
    # positive time axis. No mixer, block boundaries or transport helpers.
    source = (region[::-1] if reverse else region).astype(np.float64)
    reference = np.empty((frames, 2))
    for i in range(frames):
        j, t = divmod(phase + i * speed, 1.0)
        a, b, c, d = (source[(int(j) + offset) % len(source)] for offset in (-1, 0, 1, 2))
        reference[i] = (
            (1 + 2 * t) * (1 - t)**2 * b + (3 - 2 * t) * t**2 * c
            + 0.5 * (t * (1 - t)**2 * (c - a) - t**2 * (1 - t) * (d - b))
        )
    return reference / math.sqrt(2)


def _stream(layer, sizes):
    mixer = Mixer(sample_rate=48000)
    workspace = MixerWorkspace.create(max(sizes))
    return np.concatenate([
        mixer.mix_block_and_advance([layer], size, workspace=workspace).copy() for size in sizes
    ])


@pytest.mark.parametrize("mode", [LayerMode.LOOPER, LayerMode.SAMPLER])
@pytest.mark.parametrize("length", [1, 63, 511, 512, 513, 2000])
@pytest.mark.parametrize("speed", [0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_region_clock_and_export(tmp_path, mode, length, speed, reverse):
    manager, layer, region = _region(mode, length, speed, reverse)
    sizes = [1, 31, 257, 511, 64, 513, 7, 733]
    # The first block follows a live region move from outside the new range.
    layer.playhead, layer._phase = 5, 5.75
    # The first live block is low-passed even before cache publication.
    # Independently apply the periodic Butterworth response in the DFT.
    cold = region
    if speed > 1:
        f = np.fft.rfftfreq(length)
        h = 1 / (1 + (np.tan(np.pi * f) / np.tan(np.pi * 0.45 / speed)) ** 12)
        spectrum = np.fft.rfft(region.astype(np.float64), axis=0)
        cold = np.fft.irfft(spectrum * h[:, None], n=length, axis=0)
    expected = _reference(cold, speed, reverse, sum(sizes))
    np.testing.assert_allclose(Mixer().mix_block([layer], sum(sizes)), expected, atol=5e-8)
    np.testing.assert_allclose(_stream(layer, sizes), expected, atol=5e-8)
    assert layer._phase == pytest.approx(123 + (sum(sizes) * speed) % length)
    cursor = layer.playhead, layer._phase
    path = export_mix(manager, tmp_path / "cycle.wav", 48000)
    assert (layer.playhead, layer._phase) == cursor
    assert layer._aa_cache is None
    exported, rate = sf.read(path)
    assert rate == 48000 and len(exported) == math.ceil(length / speed)
    # Compare the same prefiltered source in warm callback and export.
    manager.refresh_antialias_caches()
    filtered = layer._aa_cache.audio if speed > 1 else region
    expected = _reference(filtered, speed, reverse, len(exported))
    np.testing.assert_allclose(exported, expected, atol=2**-23 + 5e-8)
    layer.playhead, layer._phase = 123, 123.0
    blocks, tail = divmod(len(expected), 73)
    live = _stream(layer, [73] * blocks + ([tail] if tail else []))
    np.testing.assert_allclose(live, expected, atol=5e-8)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fade_in,fade_out", [(0, 1), (1, 0), (3, 2), (6, 6)])
def test_edge_fades_in_playback_order(tmp_path, reverse, fade_in, fade_out):
    manager, layer, region = _region(LayerMode.LOOPER, 8, 0.5, reverse)
    manager.set_loop_fades(layer, fade_in, fade_out)
    expected = _reference(region, 0.5, reverse, 32)
    for i in range(len(expected)):
        phase = (i / 2) % 8
        expected[i] *= min(1, phase / fade_in if fade_in else 1, max(0, 7 - phase) / fade_out if fade_out else 1)
    np.testing.assert_allclose(_stream(layer, [3, 17, 12]), expected, atol=1e-8)
    exported, _ = sf.read(export_mix(manager, tmp_path / "edges.wav", 48000))
    np.testing.assert_allclose(exported, expected[:16], atol=2**-23 + 1e-8)


def test_region_move_and_overdub_preserve_fraction_until_outside():
    manager, layer, _ = _region(LayerMode.LOOPER, 513, 0.5, True)
    _stream(layer, [17])
    manager.set_loop_region(layer, 125, 151)
    assert manager.overdub_transport(layer) == (6.5, 125, 151, 0.5, True)
    assert manager.overdub_transport(layer, latency_frames=14).phase == 25.5
    manager.set_loop_region(layer, 45, 51)
    assert manager.overdub_transport(layer) == (0.0, 45, 51, 0.5, True)
    _stream(layer, [1])
    transport = manager.overdub_transport(layer, latency_frames=1)
    before = layer.buffer.copy()
    manager.overdub(layer, np.array([[0.0625, -0.0625]], np.float32), gain=1.0, transport=transport)
    before[50] += [0.0625, -0.0625]
    np.testing.assert_array_equal(layer.buffer, before)
    layer.playhead, layer._phase = 0, 0.5
    manager.assign_recording(layer, before)
    assert layer._phase == 0


def test_empty_solo_and_muted_clock(tmp_path):
    manager, layer, region = _region(LayerMode.LOOPER, 63, 1, False)
    manager.layers[1].solo = True
    mixer = Mixer()
    expected = _reference(region, 1, False, 63)
    for muted, solo in [(False, False), (True, True)]:
        layer.muted, layer.solo = muted, solo
        exported, _ = sf.read(export_mix(manager, tmp_path / f"solo-{solo}.wav", 48000))
        np.testing.assert_allclose(exported, expected, atol=2**-23)
        np.testing.assert_allclose(mixer.mix_block_and_advance(manager.layers, 63), expected, atol=1e-8)
    layer.solo = False
    assert not np.any(mixer.mix_block_and_advance(manager.layers, 10))
    mixer.advance_playheads(manager.layers, 4)
    layer.muted = False
    np.testing.assert_allclose(_stream(layer, [1]), expected[14:15], atol=1e-8)


@pytest.mark.parametrize("length", range(1, 65))
def test_tiny_periodic_filter_excludes_neighbours_and_stale_region(tmp_path, length):
    manager = LayerManager()
    layer = manager.layers[0]
    audio = np.full((200, 2), -0.75, np.float32)
    audio[15:15 + length] = 0.125
    manager.assign_buffer(layer, audio)
    manager.set_loop_region(layer, 15, 15 + length)
    layer.speed = 2
    manager.refresh_antialias_caches()
    np.testing.assert_allclose(_stream(layer, [5, 64]), 0.125 / math.sqrt(2), atol=1e-7)
    exported, _ = sf.read(export_mix(manager, tmp_path / "tiny.wav"))
    np.testing.assert_allclose(exported, 0.125 / math.sqrt(2), atol=2**-23)
    manager.set_loop_region(layer, 100, 100 + length)
    np.testing.assert_allclose(_stream(layer, [8]), -0.75 / math.sqrt(2), atol=1e-7)
    manager.refresh_antialias_caches()
    np.testing.assert_allclose(_stream(layer, [8]), -0.75 / math.sqrt(2), atol=1e-7)


@pytest.mark.parametrize("tenths", [1, 3, 11, 12, 13, 14, 17])
@pytest.mark.parametrize("fade_in,fade_out", [(1, 0), (0, 1)])
def test_decimal_speed_on_exact_wrap(tenths, fade_in, fade_out):
    """Integer tenths give an unambiguous clock at all 50 wrap candidates."""
    manager = LayerManager()
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.full((200, 2), 0.25, np.float32))
    manager.set_loop_region(layer, 123, 134)
    manager.set_loop_fades(layer, fade_in, fade_out)
    layer.speed = tenths / 10
    phase = ((np.arange(550) * tenths) % 110) / 10
    gain = np.clip(phase if fade_in else 10 - phase, 0, 1)
    expected = 0.25 * gain / math.sqrt(2)
    for blocks in [[550], [11] * 50, [7, 1, 29, 513]]:
        layer.playhead, layer._phase = 123, 123.0
        np.testing.assert_allclose(_stream(layer, blocks)[:, 0], expected, atol=3e-8)
        assert layer.playhead == 123


def test_fresh_take_drops_unplayed_swap_tail():
    manager, layer, _ = _region(LayerMode.LOOPER, 63, 0.5, True)
    _stream(layer, [17])
    manager.swap_buffer(layer, -layer.buffer, crossfade_ms=2)
    assert layer._swap_fade is not None
    manager.assign_recording(layer, np.zeros((100, 2), np.float32))
    assert not np.any(_stream(layer, [100]))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("blocks", [[10], [3, 7], [9, 1]])
def test_decimal_overdub_and_fade_land_on_the_same_frame(reverse, blocks):
    manager = LayerManager()
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.zeros((32, 2), np.float32))
    manager.set_loop_region(layer, 1, 26)
    manager.set_playback_reverse(layer, reverse)
    layer.speed = 1.1
    _stream(layer, blocks)
    manager.overdub(layer, np.array([0.1, 0], np.float32))
    expected = np.zeros_like(layer.buffer)
    expected[14 if reverse else 12] = 0.07
    # The next cell lies 10/11 of the way from 0.1 to zero.
    expected[13] = 0.07 / 11
    np.testing.assert_allclose(layer.buffer, expected, atol=1e-8)

    manager.assign_buffer(layer, np.full((32, 2), 0.125, np.float32))
    manager.set_loop_region(layer, 1, 4)
    manager.set_loop_fades(layer, 1, 0)
    manager.set_playback_reverse(layer, reverse)
    layer.speed = 0.3
    _stream(layer, blocks)
    np.testing.assert_array_equal(_stream(layer, [1]), 0.0)


@pytest.mark.parametrize("length,frames", [(1044, 3600), (1045, 3604)])
def test_export_ends_before_duplicate_decimal_wrap(tmp_path, length, frames):
    manager, _, region = _region(LayerMode.LOOPER, length, 0.29, False)
    audio, _ = sf.read(export_mix(manager, tmp_path / "decimal.wav"))
    assert len(audio) == frames
    np.testing.assert_allclose(audio, _reference(region, 0.29, False, frames), atol=2**-23 + 5e-8)


def test_recording_over_trimmed_sampler_starts_at_unpitched_origin():
    manager, layer, _ = _region(LayerMode.SAMPLER, 63, 2.0, True)
    source = np.arange(32, dtype=np.float32) / 128
    manager.assign_recording(layer, source)
    np.testing.assert_allclose(_stream(layer, [9, 23])[:, 0], source / math.sqrt(2), atol=1e-8)


@pytest.mark.parametrize("start", [5700000, 2**24 + 14])
def test_deep_decimal_clock_uses_elapsed_frames_and_respects_seek(start):
    manager = LayerManager()
    layer = manager.layers[0]
    layer.buffer = np.zeros((start + 110, 2), np.float32)
    manager.set_loop_region(layer, start, start + 110)
    layer.speed = 0.29
    mixer = Mixer()
    for _ in range(10000):
        mixer.advance_playhead(layer, 11)
    # Exactly 290 cycles. Even a small positive error would skip a write
    # at the origin when an overdub rounds up to the next sample.
    assert manager.overdub_transport(layer).phase == 0.0
    layer.playhead = start + 13
    mixer.advance_playhead(layer, 100)
    assert manager.overdub_transport(layer).phase == 42.0
    layer.speed = 1.1
    mixer.advance_playhead(layer, 10)
    assert manager.overdub_transport(layer).phase == 53.0


@pytest.mark.parametrize("mode", [LayerMode.LOOPER, LayerMode.SAMPLER])
def test_duplex_and_output_only_callbacks_keep_a_single_clock(mode, tmp_path):
    from oram.audio.realtime import RealAudioEngine
    from oram.types import OramSession

    manager, layer, region = _region(mode, 513, 0.5, True)
    session = OramSession(id="clock", scene="test", sample_rate=48000)
    engine = RealAudioEngine(session, manager, sample_rate=48000, block_size=128)
    rendered = []
    # These calls also cover the engine's subdivision of oversized host buffers.
    for i, size in enumerate([79, 512, 1, 257, 513]):
        out = np.empty((size, 2), np.float32)
        if i % 2:
            engine._audio_callback(np.zeros_like(out), out, size, None, None)
        else:
            engine._output_only_callback(out, size, None, None)
        rendered.append(out)
        if i == 2:
            export_mix(manager, tmp_path / "live.wav", 48000)
    assert engine._callback_error_count == 0
    actual = np.concatenate(rendered)
    np.testing.assert_allclose(actual, _reference(region, 0.5, True, len(actual)), atol=5e-8)
