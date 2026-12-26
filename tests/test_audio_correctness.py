"""Phase 1 audio-correctness regressions.

Each test pins a defect measured in the audit: playhead precision, varispeed
aliasing, overdub at non-unity speed and latency, seam fades after effects,
hard buffer swaps, granular gaps, filter response, limiter clipping/release,
and recording-state bookkeeping.
"""

from __future__ import annotations

import numpy as np
import pytest

from oram.audio.engine import MockAudioEngine
from oram.audio.layer import LayerManager
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.types import LayerMode, LayerState, OramSession

SR = 48000


def _sine(freq: float, seconds: float, amp: float = 0.5, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.column_stack([mono, mono])


def _manager_with(buffer: np.ndarray, sr: int = SR) -> tuple[LayerManager, object]:
    manager = LayerManager(sample_rate=sr, channels=2)
    layer = manager.layers[0]
    manager.assign_buffer(layer, buffer)
    return manager, layer


def _pull(mixer: Mixer, layer, frames: int, workspace: MixerWorkspace) -> np.ndarray:
    return mixer._pull_block(layer, frames, workspace=workspace).copy()


def _snr_db(reference: np.ndarray, actual: np.ndarray) -> float:
    noise = actual - reference
    return 10 * np.log10(np.sum(reference**2) / max(np.sum(noise**2), 1e-30))


# ── 1. playhead precision ──


@pytest.mark.parametrize("seconds", [1.0, 60.0, 115.0])
def test_varispeed_precision_does_not_degrade_with_position(seconds):
    freq, speed = 440.0, 2 ** (1 / 12)
    manager, layer = _manager_with(_sine(freq, 120.0))
    layer.speed = speed
    start = seconds * SR
    layer.playhead = int(start)
    layer._phase = start
    mixer = Mixer(sample_rate=SR)
    workspace = MixerWorkspace.create(512)
    block = _pull(mixer, layer, 512, workspace)[:, 0]
    positions = start + np.arange(512) * speed
    expected = 0.5 * np.sin(2 * np.pi * freq * positions / SR)
    assert _snr_db(expected, block) > 65.0


def test_positions_beyond_float32_integer_range_read_the_right_samples():
    length = 2**24 + 2**16  # > 349 s at 48 kHz
    buf = np.zeros((length, 2), dtype=np.float32)  # calloc'd; only touched region pages in
    marker_at = 2**24 + 1001
    ramp = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
    buf[marker_at:marker_at + 512, 0] = ramp
    buf[marker_at:marker_at + 512, 1] = ramp
    manager, layer = _manager_with(buf)
    layer.playhead = marker_at
    layer._phase = float(marker_at)
    block = _pull(Mixer(sample_rate=SR), layer, 512, MixerWorkspace.create(512))
    np.testing.assert_allclose(block[:, 0], ramp, atol=1e-6)


# ── 2. varispeed anti-aliasing ──


def test_varispeed_up_is_band_limited():
    manager, layer = _manager_with(_sine(15000.0, 2.0))
    layer.speed = 2.0  # 15 kHz -> 30 kHz: must vanish, not fold to 18 kHz
    manager.refresh_antialias_caches()
    block = _pull(Mixer(sample_rate=SR), layer, 4096, MixerWorkspace.create(4096))
    assert np.sqrt(np.mean(block**2)) < 0.01


def test_varispeed_up_keeps_in_band_content():
    manager, layer = _manager_with(_sine(3000.0, 2.0))
    layer.speed = 2.0
    manager.refresh_antialias_caches()
    block = _pull(Mixer(sample_rate=SR), layer, 4096, MixerWorkspace.create(4096))
    assert np.sqrt(np.mean(block**2)) == pytest.approx(0.5 / np.sqrt(2), rel=0.05)


def test_antialias_cache_dropped_when_speed_returns_to_unity():
    manager, layer = _manager_with(_sine(3000.0, 1.0))
    layer.speed = 2.0
    manager.refresh_antialias_caches()
    assert layer._aa_cache is not None
    layer.speed = 1.0
    manager.refresh_antialias_caches()
    assert layer._aa_cache is None


# ── 3. overdub ──


@pytest.mark.parametrize("speed", [0.5, 2.0])
def test_overdub_at_non_unity_speed_keeps_level_and_coverage(speed):
    manager, layer = _manager_with(np.zeros((SR, 2), dtype=np.float32))
    layer.speed = speed
    take = np.full((4000, 2), 0.5, dtype=np.float32)
    manager.overdub(layer, take, gain=1.0, transport=(0.0, 0, SR, speed, False))
    covered = layer.buffer[: int(4000 * speed) - 2, 0]
    assert covered.min() > 0.45, "zero-stuffed gaps in the overdubbed region"
    assert covered.max() < 0.55, "overlapping writes summed the take"


def test_overdub_transport_compensates_round_trip_latency():
    manager, layer = _manager_with(np.zeros((SR, 2), dtype=np.float32))
    layer.playhead = 10000
    layer._phase = 10000.0
    transport = manager.overdub_transport(layer, latency_frames=256)
    assert transport[0] == pytest.approx(10000 - 256)
    impulse = np.zeros((10, 2), dtype=np.float32)
    impulse[0] = 0.5
    manager.overdub(layer, impulse, gain=1.0, transport=transport)
    assert int(np.argmax(layer.buffer[:, 0])) == 10000 - 256


def test_overdub_transport_wraps_negative_latency_phase():
    manager, layer = _manager_with(np.zeros((1000, 2), dtype=np.float32))
    layer.playhead = 100
    layer._phase = 100.0
    phase, *_ = manager.overdub_transport(layer, latency_frames=300)
    assert phase == pytest.approx(800.0)


# ── 4. seam handling after effects ──


def _loopable_sine(freq=441.0, seconds=1.0):
    # an integer number of cycles: the loop boundary is continuous
    return _sine(freq, seconds)


def test_dsp_output_keeps_seam_level():
    from oram.dsp.safety import prepare_dsp_output

    buf = _loopable_sine()
    out = buf
    for _ in range(5):
        out = prepare_dsp_output(out, sample_rate=SR)
    edge = np.concatenate([out[-480:, 0], out[:480, 0]])
    level_db = 20 * np.log10(np.sqrt(np.mean(edge**2)) / np.sqrt(np.mean(buf[:, 0] ** 2)))
    assert level_db > -0.2


def test_dsp_output_removes_new_seam_discontinuity():
    from oram.dsp.safety import prepare_dsp_output

    buf = np.full((SR, 2), 0.25, dtype=np.float32)
    buf[: SR // 2] = -0.25  # step at the loop seam (last=+0.25, first=-0.25)
    out = prepare_dsp_output(buf, sample_rate=SR)
    assert abs(float(out[0, 0] - out[-1, 0])) < 0.01
    assert float(out[SR // 4, 0]) == pytest.approx(-0.25)


# ── 5. buffer swaps crossfade ──


def _play(manager, layer, frames):
    mixer = Mixer(sample_rate=SR)
    workspace = MixerWorkspace.create(frames)
    out = mixer.mix_block_and_advance(manager.layers, frames, workspace=workspace)
    return out.copy()


def test_swap_buffer_crossfades_once_from_old_audio_at_playhead():
    manager, layer = _manager_with(np.full((SR, 2), 0.5, dtype=np.float32))
    layer.pan = -1.0  # all of the signal in the left channel at unity gain
    layer.playhead = 20000
    layer._phase = 20000.0
    manager.swap_buffer(layer, np.full((SR, 2), -0.5, dtype=np.float32), crossfade_ms=8.0)
    assert np.all(layer.buffer == -0.5), "the crossfade must not be written into the buffer"
    fade = int(0.008 * SR)
    played = _play(manager, layer, fade + 64)[:, 0]
    assert played[0] == pytest.approx(0.5, abs=0.01)
    assert np.all(np.diff(played[:fade]) <= 1e-6), "crossfade must move monotonically to the new audio"
    assert played[fade + 10] == pytest.approx(-0.5, abs=1e-4)
    # the fade is one-shot
    assert layer._swap_fade is None
    assert _play(manager, layer, 256)[0, 0] == pytest.approx(-0.5, abs=1e-4)


def test_swap_buffer_crossfade_follows_reverse_playback():
    ramp = np.linspace(0.0, 0.9, SR, dtype=np.float32)
    manager, layer = _manager_with(np.column_stack([ramp, ramp]))
    layer.pan = -1.0
    layer.reverse = True
    layer.playhead = 1000  # reads buffer index SR - 1 - 1000, moving down
    layer._phase = 1000.0
    heard_before = float(layer.buffer[SR - 1 - 1000, 0])
    manager.swap_buffer(layer, np.zeros((SR, 2), dtype=np.float32), crossfade_ms=8.0)
    played = _play(manager, layer, 64)[:, 0]
    assert played[0] == pytest.approx(heard_before, abs=1e-3)
    assert played[1] < played[0]  # still following the old audio downward, fading out


def test_effect_rejected_when_result_exceeds_layer_length_cap():
    from oram.command.router import ActionRouter
    from oram.command.schemas import ApplyEffectAction
    from oram.config import OramConfig

    session = OramSession(id="t", scene="t", sample_rate=SR)
    manager, layer = _manager_with(_sine(220.0, 1.0))
    messages: list[str] = []
    config = OramConfig(max_loop_seconds=1.5)
    router = ActionRouter(session=session, layer_manager=manager, engine=None, config=config,
                          on_status=messages.append)
    router._apply_dsp_locked(layer, ApplyEffectAction(target="1", effect="stretch_breathe"))
    assert layer.length_samples == SR
    assert any("longer than" in m for m in messages)


# ── 6. granular ──


@pytest.mark.parametrize("density", [0.0, 0.3, 1.0])
def test_granular_has_no_silent_gaps(density):
    from oram.dsp.granular import granular

    dc = np.full((SR * 2, 2), 0.5, dtype=np.float32)
    out = granular(dc, density=density, grain_size_ms=120.0, jitter=0.15, sample_rate=SR, wet=1.0, seed=7)
    assert float(np.min(np.abs(out[:, 0]))) > 0.25


# ── 7. filters ──


def _gain_db(filtered: np.ndarray, reference: np.ndarray) -> float:
    body = slice(SR // 4, -SR // 4)
    return 20 * np.log10(np.sqrt(np.mean(filtered[body, 0] ** 2)) / np.sqrt(np.mean(reference[body, 0] ** 2)))


def test_flat_lowpass_is_minus_3db_at_cutoff():
    from oram.dsp.filter import lowpass

    tone = _sine(2000.0, 1.0)
    assert _gain_db(lowpass(tone, 2000.0, SR), tone) == pytest.approx(-3.0, abs=0.5)


def test_resonant_lowpass_peak_matches_q():
    from oram.dsp.filter import lowpass

    tone = _sine(2000.0, 1.0, amp=0.05)
    # RBJ lowpass gain at f0 is Q -> 20*log10(4) = 12 dB
    assert _gain_db(lowpass(tone, 2000.0, SR, q=4.0), tone) == pytest.approx(12.0, abs=1.0)


def test_resonant_filter_is_loop_continuous():
    from oram.dsp.filter import lowpass

    out = lowpass(_loopable_sine(), 800.0, SR, q=2.0)
    seam_jump = abs(float(out[0, 0] - out[-1, 0]))
    typical_step = float(np.max(np.abs(np.diff(out[:, 0]))))
    assert seam_jump <= typical_step * 1.05


# ── 8. limiter ──


def test_limiter_does_not_flat_top_while_attacking():
    mixer = Mixer(sample_rate=SR)
    block = _sine(1000.0, 512 / SR, amp=2.0)
    mixer._apply_limiter_inplace(block, MixerWorkspace.create(512))
    pinned = np.abs(block[:, 0]) >= mixer._limiter_threshold - 1e-6
    longest = max((len(run) for run in np.split(pinned, np.where(~pinned)[0]) if run.any()), default=0)
    assert longest <= 2
    assert float(np.max(np.abs(block))) <= mixer._limiter_threshold + 1e-6


@pytest.mark.parametrize("block_size", [128, 1024])
def test_limiter_release_is_block_size_independent(block_size):
    mixer = Mixer(sample_rate=SR)
    workspace = MixerWorkspace.create(2048)
    loud = _sine(1000.0, 2048 / SR, amp=3.0)
    mixer._apply_limiter_inplace(loud, workspace)
    quiet_frames = 0
    while quiet_frames < SR // 4:
        quiet = np.full((block_size, 2), 0.01, dtype=np.float32)
        mixer._apply_limiter_inplace(quiet, workspace)
        quiet_frames += block_size
    # same elapsed time -> same recovery, whatever the block size
    assert mixer._limiter_gain == pytest.approx(_release_reference(), abs=0.02)


def _release_reference() -> float:
    mixer = Mixer(sample_rate=SR)
    workspace = MixerWorkspace.create(2048)
    loud = _sine(1000.0, 2048 / SR, amp=3.0)
    mixer._apply_limiter_inplace(loud, workspace)
    quiet_frames = 0
    while quiet_frames < SR // 4:
        quiet = np.full((512, 2), 0.01, dtype=np.float32)
        mixer._apply_limiter_inplace(quiet, workspace)
        quiet_frames += 512
    return mixer._limiter_gain


# ── 9. recording state ──


def _mock_engine():
    session = OramSession(id="t", scene="t", sample_rate=SR)
    manager = LayerManager(sample_rate=SR, channels=2)
    session.layers = manager.layers
    return MockAudioEngine(session=session, layer_manager=manager, sample_rate=SR), manager


def test_stop_all_audio_restores_recording_layer_state():
    engine, manager = _mock_engine()
    layer = manager.layers[0]
    engine.start_recording(target=1)
    assert layer.state == LayerState.RECORDING
    engine.stop_all_audio()
    assert layer.state == LayerState.EMPTY


def test_mute_during_recording_keeps_recording_state():
    engine, manager = _mock_engine()
    layer = manager.layers[0]
    manager.assign_buffer(layer, _sine(220.0, 0.5))
    engine.start_recording(target=1, overdub=True)
    manager.mute(layer)
    assert layer.muted is True
    assert layer.state == LayerState.RECORDING


def test_stopping_a_take_on_a_muted_layer_leaves_it_muted():
    engine, manager = _mock_engine()
    layer = manager.layers[0]
    manager.assign_buffer(layer, _sine(220.0, 0.5))
    engine.start_recording(target=1, overdub=True)
    manager.mute(layer)
    engine._record_buffer = [np.zeros((100, 2), dtype=np.float32)]
    engine._record_samples = 100
    engine.stop_recording()
    assert layer.state == LayerState.MUTED


def test_realtime_engine_initialises_capture_state_and_clears_stale_auto_stop():
    from oram.audio.realtime import RealAudioEngine

    session = OramSession(id="t", scene="t", sample_rate=SR)
    manager = LayerManager(sample_rate=SR, channels=2)
    engine = RealAudioEngine(session=session, layer_manager=manager, sample_rate=SR)
    assert engine._overdub_transport is None
    assert engine._command_limit > 0
    engine._has_input = True
    engine._auto_stop_pending = True  # left over from a previous take
    engine.start_recording(target=1)
    assert engine._auto_stop_pending is False
    engine.stop_all_audio()
    assert manager.layers[0].state == LayerState.EMPTY


def test_realtime_overdub_anchors_transport_in_callback_with_latency():
    from types import SimpleNamespace

    from oram.audio.realtime import RealAudioEngine

    session = OramSession(id="t", scene="t", sample_rate=SR)
    manager = LayerManager(sample_rate=SR, channels=2)
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.zeros((SR, 2), dtype=np.float32))
    engine = RealAudioEngine(session=session, layer_manager=manager, sample_rate=SR, block_size=256)
    engine._has_input = True
    layer.playhead = 5000
    layer._phase = 5000.0
    engine.start_recording(target=1, overdub=True)
    # the control thread started the take; the playhead moved on before the
    # first input block arrived
    layer.playhead = 6000
    layer._phase = 6000.0
    time_info = SimpleNamespace(inputBufferAdcTime=10.000, outputBufferDacTime=10.010)  # 10 ms round trip
    indata = np.zeros((256, 2), dtype=np.float32)
    outdata = np.zeros((256, 2), dtype=np.float32)
    engine._audio_callback_impl(indata, outdata, 256, time_info, None)
    assert engine._overdub_transport[0] == pytest.approx(6000 - 0.010 * SR)


def test_layer_mode_looper_transport_uses_float_phase():
    manager, layer = _manager_with(np.zeros((SR, 2), dtype=np.float32))
    layer.layer_mode = LayerMode.LOOPER
    layer.looper.enabled = True
    layer.looper.start_offset = 1000
    layer.looper.end_offset = 9000
    layer.playhead = 1500
    layer._phase = 1500.25
    phase, start, end, speed, reverse = manager.overdub_transport(layer)
    assert (phase, start, end) == (pytest.approx(500.25), 1000, 9000)


@pytest.mark.parametrize("speed,phase,span", [
    (1.0, 0, 110003), (1.0, 17, 509), (1.0, 13.125, 80101),
    (1.5, 4.75, 66013), (4.0, 0, 2017), (1.1, 65537.6, 89553),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_tiled_overdub_matches_whole_take_interpolation(speed, phase, span, reverse):
    """Compare across multiple tiles, repeated visits and trimmed boundaries."""
    from oram.audio.layer import _mix_take_into

    rng = np.random.default_rng(774)
    take = rng.uniform(-0.1, 0.1, (151003, 2)).astype("f")
    start, end = 19, 19 + span
    target = rng.uniform(-0.1, 0.1, (end + 29, 2)).astype("f")
    expected = target.copy()
    positions = np.arange(np.ceil(phase), np.floor(phase + (len(take) - 1) * speed) + 1)
    times = (positions - phase) / speed
    reference = np.column_stack([
        np.interp(times, np.arange(len(take)), channel) for channel in take.T
    ]).astype("f")
    steps = positions.astype(np.int64) % span
    np.add.at(expected, end - 1 - steps if reverse else start + steps, reference * 0.7)
    _mix_take_into(target, take, phase, start, end, speed, reverse, 0.7)
    np.testing.assert_array_equal(target, expected)
