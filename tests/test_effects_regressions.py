"""Synthetic signal regressions for offline effects."""

import numpy as np
import pytest
from scipy.signal import lfilter

from oram.dsp.chorus import chorus
from oram.dsp.delay import delay
from oram.dsp.fades import trim_end, trim_start
from oram.dsp.filter import bandpass, highpass, lowpass
from oram.dsp.flanger import flanger
from oram.dsp.granular import granular, stretch_breathe
from oram.dsp.normalize import normalize
from oram.dsp.phaser import phaser
from oram.dsp.reverb import render_reverb_tail, reverb, spatial_far
from oram.dsp.spatial import spatial_near
from oram.dsp.stretch import time_stretch
from oram.dsp.stutter import stutter
from oram.dsp.util import modulated_delay_read, wrap_tail_into_loop

RATE = 48000


def test_trim_gives_a_single_stereo_event_equal_margins():
    x = np.zeros((500, 2), dtype="f")
    x[200] = [0.5, -0.5]
    np.testing.assert_array_equal(trim_end(trim_start(x)), x[100:301])


def test_modulated_delay_interpolates_from_silence():
    x = np.array([0.5, -0.25, 0, 0], dtype="f")
    # 4-point Catmull-Rom with loop=False interpolates smoothly from silence
    # rather than holding x[0] or pre-ringing before pos=-1.
    np.testing.assert_allclose(
        modulated_delay_read(x, np.full(len(x), 1.5), loop=False),
        [0.0, 0.296875, 0.140625, -0.171875],
    )


@pytest.mark.parametrize("effect", [chorus, flanger])
def test_delayed_voices_do_not_hold_a_leading_transient(effect):
    x = np.zeros((RATE // 8, 2), dtype="f")
    x[0] = [0.6, -0.6]
    out = effect(x, wet=1, sample_rate=RATE)
    np.testing.assert_allclose(out[1:100], 0, atol=1e-7)
    assert np.max(np.abs(out[100:])) > 0.01


def test_phaser_stationary_response_and_chunk_boundaries():
    x = np.random.default_rng(1).uniform(-0.05, 0.05, (70001, 2)).astype("f")
    tangent = np.tan(np.pi * 200 / RATE)
    a = (tangent - 1) / (tangent + 1)
    swept = x
    for _ in range(6):
        swept = lfilter([a, 1], [1, a], swept, axis=0)
    out = phaser(x, depth=0, wet=1, sample_rate=RATE)
    np.testing.assert_allclose(out, (x + swept) / 2, atol=1e-7)


def test_fast_phaser_sweep_has_no_block_rate_steps():
    # An abrupt coefficient update adds broad sidebands to a pure tone.
    x = (0.25 * np.sin(2 * np.pi * 700 * np.arange(RATE) / RATE)).astype("f")
    out = phaser(x, rate_hz=4, depth=1, wet=1, sample_rate=RATE)
    energy = abs(np.fft.rfft(out * np.hanning(len(out)))) ** 2
    assert energy[5000:].sum() / energy.sum() < 1e-10
    assert np.std(out[:RATE // 16]) > 0.03
    assert abs(np.fft.rfft(out)[700]) < abs(np.fft.rfft(x)[700]) * 0.9


@pytest.mark.parametrize("effect", [lowpass, highpass, bandpass])
def test_one_shot_resonance_does_not_leak_a_late_hit_into_the_head(effect):
    x = np.zeros((3000, 2), dtype="f")
    x[-1] = [0.5, -0.5]
    kwargs = dict(q=4, sample_rate=RATE)
    loop = effect(x, 1000, **kwargs)
    hit = effect(x, 1000, loop=False, **kwargs)
    assert abs(loop[:50]).max() > 0.001
    assert not hit[:-1].any()
    assert hit[-1, 0] != 0
    assert effect(x[:0], 1000, **kwargs).shape == (0, 2)


def test_short_resonant_loop_reaches_steady_state():
    x = np.full(32, 0.1, dtype="f")
    np.testing.assert_allclose(lowpass(x, 20, RATE, q=12), x, atol=5e-5)


@pytest.mark.parametrize("effect,gain", [(lowpass, 1), (highpass, 0.85)])
def test_low_cutoff_keeps_its_frequency_at_high_session_rates(effect, gain):
    rate = 96000
    tone = 0.25 * np.sin(2 * np.pi * 20 * np.arange(rate) / rate)
    body = slice(rate // 4, -rate // 4)
    out = effect(tone, cutoff_hz=20, sample_rate=rate)
    assert np.std(out[body]) / np.std(tone[body]) == pytest.approx(gain / np.sqrt(2), abs=1e-3)


@pytest.mark.parametrize("effect", [delay, reverb, spatial_far])
def test_extended_tail_stays_after_last_hit(effect):
    x = np.zeros((2048, 2), dtype="f")
    x[-1] = 0.5
    out = effect(x, sample_rate=RATE, tail="extend")
    assert len(out) > len(x)
    assert abs(out[:100]).max() < 1e-6
    assert abs(out[len(x):]).max() > 1e-4


def test_pingpong_preserves_cancelling_stereo_and_alternates():
    x = np.zeros((50, 2), dtype="f")
    x[0] = [0.4, -0.4]
    out = delay(x, time_ms=20, pingpong=True, damp=0, feedback=0.5, wet=1, sample_rate=1000, tail="extend")
    np.testing.assert_allclose(out[[20, 40, 60]], [[0.4, 0], [0, 0.2], [0.1, 0]], atol=1e-7)


def test_delay_has_no_extra_empty_repeat_and_fades_only_at_the_time_cap():
    x = np.full(100, 0.2, dtype="f")
    echo = delay(x, time_ms=20, feedback=0, wet=1, sample_rate=1000, tail="extend")
    np.testing.assert_allclose(echo[20:], x)
    cut = delay(x, time_ms=2000, wet=1, sample_rate=1000, tail="cut")
    np.testing.assert_allclose(cut, 0, atol=1e-7)
    long = delay(x, time_ms=2000, feedback=0.95, wet=1, sample_rate=1000, tail="extend")
    assert len(long) == 8100 and long[-20] > 0.1 and long[-1] == 0


def test_reverb_tail_policies_use_the_same_wet_response():
    x = np.zeros((1200, 2), dtype="f")
    x[0] = [0.25, -0.25]
    body, tail = render_reverb_tail(x, decay="short", sample_rate=RATE)
    for policy, ref in (("cut", body), ("extend", np.vstack([body, tail])), ("wrap", wrap_tail_into_loop(body, tail))):
        out = reverb(x, wet=1, decay="short", sample_rate=RATE, tail=policy)
        np.testing.assert_allclose(out, ref, atol=1e-7)


def test_breathe_extends_the_wash_on_one_shots():
    x = np.zeros(1024, dtype="f")
    x[-1] = 0.5
    out = stretch_breathe(x, RATE, tail="extend")
    length = round(len(x) * 1.7)
    assert len(out) > length and abs(out[length:]).max() > 1e-4


@pytest.mark.parametrize("size", [1, 2, 13, 2000])
def test_wrap_tail_includes_all_cycles_and_partial_last_pass(size):
    rng = np.random.default_rng(23)
    body = rng.uniform(-0.1, 0.1, (size, 2)).astype("f")
    tail = rng.uniform(-0.1, 0.1, (1001, 2)).astype("f")
    reference = body.astype(np.float64)
    np.add.at(reference, np.arange(len(tail)) % size, tail)
    np.testing.assert_allclose(wrap_tail_into_loop(body, tail), reference, atol=1e-6)


@pytest.mark.parametrize("density", [0, 0.3, 1])
def test_zero_jitter_grains_remain_aligned_through_last_frame(density):
    x = np.random.default_rng(5).uniform(-0.3, 0.3, (RATE + 1, 2)).astype("f")
    out = granular(x, density=density, jitter=0, sample_rate=RATE, wet=1, seed=1)
    np.testing.assert_allclose(out, x, atol=2e-7)


@pytest.mark.parametrize("ratio", [0.25, 0.99991, 1.00009, 1.7, 4])
def test_stretch_preserves_isolated_attacks_and_exact_duration(ratio, monkeypatch):
    monkeypatch.setenv("ORAM_DSP_PROFILE", "linked")
    x = np.zeros((RATE, 2), dtype="f")
    indices = [0, 3000, 32105, RATE - 1]
    x[indices] = [0.5, -0.5]
    reference = np.zeros((round(len(x) * ratio), 2), dtype="f")
    for index in indices:
        reference[min(len(reference) - 1, round(index * ratio))] = x[index]
    np.testing.assert_array_equal(time_stretch(x, ratio, RATE), reference)


def test_stutter_crossfades_both_ends_without_level_dips():
    x = np.full((RATE + 17, 2), [0.25, -0.5], dtype="f")
    out = stutter(x, slice_ms=100, prob=1, sample_rate=RATE, seed=7)
    np.testing.assert_allclose(out, x, atol=1e-7)
    # A continuous source with opposite values at the two slice ends.
    x[:4800] *= np.linspace(1, -1, 4800, dtype="f")[:, None]
    x[4800:] *= -1
    out = stutter(x, slice_ms=100, repeats=2, prob=1, sample_rate=RATE, seed=7)
    assert abs(np.diff(out, axis=0)).max() < 0.02
    np.testing.assert_array_equal(out[5000:9600], x[200:4800])


@pytest.mark.parametrize("mode", ["rms", "peak"])
def test_bad_samples_do_not_silence_valid_audio(mode):
    x = np.array([0.25, np.nan, 0, -0.25, np.inf, -np.inf], dtype="f")
    clean = np.where(np.isfinite(x), x, 0)
    for effect in (lambda y: normalize(y, mode=mode), lambda y: lowpass(y, loop=False)):
        out = effect(x)
        assert abs(out).max() > 0.01
        np.testing.assert_array_equal(out, effect(clean))
    # Circular loop=True on a 6-sample zero-mean periodic wave (7.35 kHz at 44.1 kHz)
    # attenuates above 2 kHz cleanly without silencing or differing from clean input.
    loop_out = lowpass(x, loop=True)
    assert abs(loop_out).max() > 1e-3
    np.testing.assert_array_equal(loop_out, lowpass(clean, loop=True))


def test_near_applies_the_presence_shelf_once():
    def gain(freq):
        tone = 0.1 * np.sin(2 * np.pi * freq * np.arange(RATE) / RATE)
        out = spatial_near(tone, RATE)
        return np.std(out[256:-256, 0]) / np.std(tone[256:-256])

    assert 20 * np.log10(gain(15000) / gain(80)) == pytest.approx(2.5, abs=0.05)
