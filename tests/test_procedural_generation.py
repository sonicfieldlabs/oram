"""Signal and adapter checks for the offline procedural fallback."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from oram.engines.adapter import GenerationRequest
from oram.engines.local_runner import LocalMockEngine
from oram.summon.mock import MockSoundGenerator


@pytest.mark.parametrize("prompt", ["room tone", "machine", "forest", "rain", "drone", "other"])
def test_short_renders_keep_the_sample_grid(prompt):
    generator = MockSoundGenerator()
    for rate in (8000, 44100, 48000, 96000):
        for n in (0, 1, 2, 7, 31, 113):
            out = generator.generate(prompt, n / rate, rate, seed=0)
            assert out.shape == (n, 2)
            assert out.dtype == np.float32 and out.flags.c_contiguous
            assert np.isfinite(out).all()
            if n > 1:
                assert out.any()
    assert len(generator.generate(prompt, 0.2 / rate, rate, seed=0)) == 1


@pytest.mark.parametrize("prompt", ["rain", "room", "machine", "forest"])
def test_mock_seed_is_per_request_and_preserves_zero(prompt):
    engine = LocalMockEngine(sample_rate=48000)
    assert engine.spec.supports_seed

    def render(seed):
        return engine.generate(GenerationRequest(prompt=prompt, seed=seed, duration_seconds=0.500016))

    with ThreadPoolExecutor(max_workers=3) as pool:
        first, other, again = pool.map(render, [0, 1, 0])
    assert first.metadata == {"mode": "procedural_synthesis", "effective": {"seed": 0}}
    assert first.audio.shape == (24001, 2)
    assert first.duration_seconds == 24001 / 48000
    np.testing.assert_array_equal(first.audio, again.audio)
    assert not np.array_equal(first.audio, other.audio)
    by_parameter = engine.generate(GenerationRequest(prompt=prompt, duration_seconds=0.500016, parameters={"seed": 0}))
    np.testing.assert_array_equal(first.audio, by_parameter.audio)


@pytest.mark.parametrize("seed", [None, -1])
def test_random_procedural_take_can_be_replayed_from_saved_seed(seed):
    engine = LocalMockEngine()
    request = GenerationRequest(prompt="forest", duration_seconds=1, seed=seed)
    first = engine.generate(request)
    request.seed = first.metadata["effective"]["seed"]
    assert request.seed >= 0
    np.testing.assert_array_equal(first.audio, engine.generate(request).audio)


@pytest.mark.parametrize("rate", [22050, 44100, 48000, 96000])
def test_machine_is_four_audible_pulses_per_second_without_dc_bias(rate):
    audio = MockSoundGenerator().generate("machine", 2, rate, seed=0)[:, 0]
    assert abs(float(audio.mean())) < 0.0002
    power = abs(np.fft.rfft(audio**2))
    assert (np.argmax(power[1:]) + 1) / 2 == 4
    spectrum = abs(np.fft.rfft(audio)) ** 2
    assert np.argmax(spectrum) / 2 == 120
    assert spectrum[:40].sum() < 0.002 * spectrum.sum()


@pytest.mark.parametrize("rate", [22050, 44100, 48000, 96000])
def test_room_noise_has_consistent_power_and_bandwidth(rate):
    audio = MockSoundGenerator().generate("room tone", 2, rate, seed=0)[:, 0]
    assert np.std(audio) == pytest.approx(0.08 / np.sqrt(32), rel=0.05)
    # A 32-frame moving average at 44.1 kHz has its first null near 1378 Hz.
    spectrum = abs(np.fft.rfft(audio)) ** 2
    assert spectrum[2650:2850].mean() < 0.01 * spectrum[100:300].mean()


def test_rain_events_stay_on_the_same_timeline_across_session_rates():
    def onsets(rate):
        audio = MockSoundGenerator().generate("rain", 2, rate, seed=1)[:, 0]
        assert np.std(audio) == pytest.approx(0.0021, rel=0.1)
        power = abs(np.fft.rfft(audio)) ** 2
        assert power[:12000].sum() / power.sum() == pytest.approx(0.88, abs=0.04)
        starts = np.flatnonzero(np.diff(audio != 0, prepend=False))
        return starts[::2] / rate

    ref = onsets(44100)
    assert len(ref) > 25
    np.testing.assert_allclose(onsets(96000), ref, atol=2 / 44100)


def test_long_drone_preserves_oscillator_phase():
    # All frequencies and the amplitude modulation repeat every ten seconds.
    rate = 48000
    signal = MockSoundGenerator().generate("drone", 11, rate, seed=1)
    np.testing.assert_allclose(signal[:rate], signal[-rate:], atol=1e-7)
