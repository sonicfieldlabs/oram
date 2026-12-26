"""The generator should hear the same timing and pitch as the performer."""

import warnings

import numpy as np
import pytest
import soundfile as sf

from oram.audio.mixer import Mixer
from oram.config import OramConfig
from oram.ears.analyzer import analyze_buffer
from oram.ears.musical_features import extract_musical_features
from oram.ears.prompt_compiler import compile_prompt
from oram.ears.routes import TechnicalRoute
from oram.engines.adapter import GenerationResult
from oram.engines.normalizer import AudioNormalizer, oversampled_peak
from oram.service import OramRuntime
from oram.service.stable_audio import StableAudioRenderRequest
from oram.types import LayerMode
from oram_library import OramLibrary


@pytest.fixture
def runtime(tmp_path):
    config = OramConfig(sample_rate=48000, mock_audio=True, generator_backend="mock",
                        session_dir=tmp_path / "sessions")
    rt = OramRuntime(config, mock_audio=True, library=OramLibrary(tmp_path / "library"))
    try:
        yield rt
    finally:
        rt.shutdown()


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_no_spurious_beats_keys_or_vocals_on_stationary_audio(rate):
    t = np.arange(3 * rate) / rate
    route = TechnicalRoute()
    for f, note in [(55, "A1"), (440, "A4")]:
        report = route.listen((0.25 * np.sin(2 * np.pi * f * t)).astype("f"), rate)
        tech = report.technical
        assert tech.dominant_pitch_note == note and not tech.contains_voice
        assert not tech.key_estimate and tech.estimated_bpm == 0
        assert report.raw_analysis.onset_density == 0 and "x" not in tech.onset_pattern
        prompt = compile_prompt(report, "sfx", duration=7.5)
        assert "7.5 seconds" in prompt and "BPM" not in prompt and tech.duration == 3
    noise = np.random.default_rng(7).normal(0, 0.01, len(t))
    report = route.listen(noise, rate).technical
    assert report.is_noisy and report.rhythm == "none"
    assert not report.key_estimate and report.estimated_bpm == 0


@pytest.mark.parametrize("rate", [44100, 48000])
def test_repeated_attacks_and_tonal_chord_remain_detectable(rate):
    t = np.arange(5 * rate) / rate
    pulse = np.sin(2 * np.pi * 880 * t) * np.exp(-12 * (t % 0.5))
    beat = extract_musical_features(pulse, rate)
    assert beat.bpm == pytest.approx(120, abs=0.6) and beat.bpm_confidence > 0.5
    assert beat.onset_grid.count("x") >= 8
    tech = TechnicalRoute().listen(pulse, rate).technical
    assert tech.rhythm == "regular" and tech.rhythmic_regularity >= 0.5
    chord = sum(np.sin(2 * np.pi * f * t) for f in (261.626, 329.628, 391.995))
    sustained = extract_musical_features(chord, rate)
    assert sustained.key_estimate == "C major" and not sustained.bpm


def test_constant_audio_has_no_pitch_or_repetition_and_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for value in (0, 0.2):
            report = TechnicalRoute().listen(np.full((144001, 2), value, "f"), 48000)
            assert report.technical.pitch_confidence == 0
            assert not report.technical.key_estimate
            assert report.raw_analysis.fatigue_seconds is None


@pytest.mark.parametrize("length", [257, 4096, 63488, 63489, 65537, 128951])
def test_analysis_tiles_include_edge_transients_and_measure_energy(length):
    x = np.zeros(length, "f")
    x[-1] = 1
    result = analyze_buffer(x, 48000)
    assert result.spectral_centroid_hz == pytest.approx(12000, abs=1)
    assert 0.64 < result.high_energy < 0.69
    assert result.spectral_flatness == pytest.approx(1, abs=1e-6)
    assert result.zero_crossing_rate == 0


def test_zero_crossing_through_silence_counts_once():
    result = analyze_buffer(np.array([1, 0, 0, -1, 0, -1, 0, 1], dtype="f"), 8000)
    assert result.zero_crossing_rate == 2000


@pytest.mark.parametrize("mode", [LayerMode.SAMPLER, LayerMode.LOOPER])
def test_generation_snapshot_follows_audible_region_without_moving_transport(runtime, mode):
    manager = runtime.layers
    layer = manager.layers[0]
    rate = layer.sample_rate
    t = np.arange(2 * rate) / rate
    audio = (0.15 * np.sin(2 * np.pi * 330 * t)).astype("f")
    manager.assign_buffer(layer, np.column_stack([audio, -audio]))
    if mode == LayerMode.SAMPLER:
        layer.sampler.start_point, layer.sampler.end_point = 301, 301 + rate
        layer.sampler.transpose = 12
        manager.set_layer_mode(layer, mode)
    else:
        manager.set_loop_region(layer, 301, 301 + rate)
        manager.set_loop_fades(layer, 31, 43)
        layer.looper.double_speed = True
    manager.set_playback_reverse(layer, True)
    layer.playhead, layer._phase = 580, 580.5
    snapshot = runtime.router._snapshot_layer_for_generation(layer)
    assert (layer.playhead, layer._phase, layer._clock) == (580, 580.5, None)
    assert len(snapshot.buffer) == rate // 2 and snapshot.duration_seconds == 0.5
    assert not snapshot.buffer.flags.writeable
    assert extract_musical_features(snapshot.buffer, rate).pitch_hz == pytest.approx(660, abs=0.2)
    layer.playhead, layer._phase = 301, 301.0
    manager.refresh_antialias_cache(layer)
    np.testing.assert_allclose(snapshot.buffer, Mixer(rate)._pull_block(layer, rate // 2), atol=1e-6)


@pytest.mark.parametrize("position", [301, 88001])
def test_listening_window_at_unity_matches_the_playhead_across_wrap(runtime, position):
    layer = runtime.layers.layers[0]
    audio = np.random.default_rng(34).uniform(-0.3, 0.3, (96000, 2)).astype("f")
    runtime.layers.assign_buffer(layer, audio)
    layer.playhead = position
    snapshot = runtime.router._snapshot_layer_for_generation(layer, max_seconds=0.5)
    np.testing.assert_array_equal(snapshot.buffer, audio[(position + np.arange(24000)) % len(audio)])
    assert not snapshot.buffer.flags.writeable and layer.playhead == position
    assert not np.shares_memory(snapshot.buffer, layer.buffer)


def test_loop_preparation_repairs_discontinuity_without_changing_raw_or_hit():
    source = np.column_stack((np.linspace(0.3, -0.3, 48000), np.r_[np.zeros(4000), np.full(44000, 0.2)])).astype("f")
    original = source.copy()
    norm = AudioNormalizer(48000)
    loop = norm.normalize(source, 48000, policy="loop", integrated=False)
    hit = norm.normalize(source, 48000, policy="one_shot", integrated=False)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_allclose(loop[0], loop[-1], atol=1e-7)
    assert not loop[:4000, 1].any() and loop.shape == source.shape
    assert abs(hit[0, 0] - hit[-1, 0]) > 0.2 and hit[-1, 1] > 0.1
    assert oversampled_peak(loop) <= 0.950001


@pytest.mark.parametrize("from_file", [False, True])
def test_invalid_edit_regions_and_duration_are_rejected_before_provider(runtime, tmp_path, monkeypatch, from_file):
    rate = runtime.session.sample_rate
    samples = np.full((rate, 2), 0.1, "f")
    path = tmp_path / "input.wav"
    sf.write(path, samples, rate)
    runtime.layers.assign_buffer(runtime.layers.layers[0], samples)
    source = {"init_audio_path": str(path)} if from_file else {"source_layer": 1}
    monkeypatch.setattr(runtime.router, "_call_engine", lambda *a, **k: pytest.fail("invalid edit dispatched"))
    runtime.config.max_generated_seconds = 1.25
    for params in (
        dict(mode="inpaint", inpaint_start=0.1, inpaint_end=0.1000001),
        dict(mode="inpaint", inpaint_start=0.5, inpaint_end=1 + 1 / rate),
        dict(mode="continue", duration=0.5),
    ):
        req = StableAudioRenderRequest(prompt="wind", model="stable-audio-3-local",
                                        **{"duration": 1, **params}, **source)
        result = runtime.stable_audio_render(req)
        assert result["status"] == "error" and result["error"] in {"invalid_request", "duration_exceeded"}
    assert not runtime.library.list_sounds() and not runtime.router.jobs.owners


def test_one_frame_inpaint_keeps_hit_mode_and_unselected_frames(runtime, monkeypatch):
    layer = runtime.layers.layers[0]
    frames = layer.sample_rate
    x = np.linspace(-0.4, 0.4, frames, dtype="f")
    runtime.layers.assign_generated_buffer(layer, np.column_stack([x, -x]), prompt="tap", one_shot=True)
    original = layer.buffer
    runtime.layers.set_inpaint_regions(layer, [(5751, 5752)])

    def render(req):
        np.testing.assert_array_equal(req.source_audio, original)
        return GenerationResult(np.full_like(original, 0.5), frames, "stable-audio-3-local", "local", "wind")

    monkeypatch.setattr(runtime.router.engine_router, "execute", render)
    result = runtime.stable_audio_render(StableAudioRenderRequest(
        prompt="wind", model="stable-audio-3-local", duration=1, mode="inpaint", source_layer=1, target_layer="source",
    ))
    assert result["status"] == "ok", result
    assert layer.one_shot and result["sound"]["settings"]["one_shot"]
    np.testing.assert_array_equal(np.flatnonzero(np.any(layer.buffer != original, axis=1)), [5751])
    runtime.undo()
    assert layer.one_shot and layer.buffer is original


@pytest.mark.parametrize("length", [1, 2, 4, 24, 95])
def test_loop_seam_keeps_short_attacks_before_and_after_silence(length):
    source = np.zeros((48000, 2), "f")
    source[:length, 0] = source[-length:, 1] = 0.5
    out = AudioNormalizer(48000).normalize(source, 48000, policy="loop", integrated=False)
    assert np.all(out.max(axis=0) > 0.4)
    assert not out[length:, 0].any() and not out[:-length, 1].any()


@pytest.mark.parametrize("missing", [0, 1])
def test_inpaint_to_eof_accepts_only_rate_rounding(runtime, monkeypatch, missing):
    layer = runtime.layers.layers[0]
    frames = 480007
    runtime.layers.assign_buffer(layer, np.full((frames, 2), 0.1, "f"))
    original = layer.buffer
    runtime.layers.set_inpaint_regions(layer, [(frames - 1000, frames)])

    def render(req):
        result = np.full((441006 - missing, 2), 0.5, "f")
        return GenerationResult(result, 44100, "stable-audio-3-local", "local", "wind")

    monkeypatch.setattr(runtime.router.engine_router, "execute", render)
    result = runtime.stable_audio_render(StableAudioRenderRequest(
        prompt="wind", model="stable-audio-3-local", duration=1, mode="inpaint", source_layer=1, target_layer="source",
    ))
    if missing:
        assert result["status"] == "error" and layer.buffer is original
    else:
        assert result["status"] == "ok", result
        assert layer.buffer.shape == original.shape and np.all(layer.buffer[-1] > 0.2)
        np.testing.assert_array_equal(layer.buffer[:-1000], original[:-1000])
