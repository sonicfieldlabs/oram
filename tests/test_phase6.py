"""Audible-edge, timeline and level regression fixtures."""

from pathlib import Path

import numpy as np
import pyloudnorm
import pytest
import soundfile as sf

from oram.audio.export import export_mix
from oram.audio.layer import LayerManager
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.config import OramConfig
from oram.dsp.pitch import pitch_shift
from oram.dsp.safety import join_loop_seam
from oram.ears.analyzer import analyze_buffer
from oram.ears.musical_features import detect_pitch, extract_musical_features
from oram.engines.normalizer import AudioNormalizer, oversampled_peak, splice_render
from oram.service import OramRuntime
from oram_library import OramLibrary


@pytest.mark.parametrize("rate", [44100, 48000])
def test_octaves_and_cancellation(rate):
    t = np.arange(rate) / rate
    for note in range(33, 108):
        hz = 440 * 2 ** ((note - 69) / 12)
        pitch, _, confidence = detect_pitch(np.sin(2 * np.pi * hz * t[:rate // 4]), rate)
        assert pitch > 0 and abs(1200 * np.log2(pitch / hz)) < 5 and confidence > 0.9
    tone = np.sin(2 * np.pi * 880 * t)
    stereo = np.column_stack((tone, -tone))
    assert analyze_buffer(stereo, rate).mono_retention == 0
    assert extract_musical_features(stereo, rate).pitch_note == "A5"
    assert detect_pitch(np.random.default_rng(91).normal(size=rate), rate)[0] == 0


@pytest.mark.parametrize("shift", [-12, -7, 7, 12])
def test_shift_edges_and_attacks(shift, monkeypatch):
    monkeypatch.setenv("ORAM_DSP_PROFILE", "linked")
    rate = 48000
    t = np.arange(rate) / rate
    x = 0.25 * np.sin(2 * np.pi * 440 * t)
    y = pitch_shift(np.column_stack((x, -x)), shift, rate)
    assert len(y) == rate and np.max(np.abs(y.sum(axis=1))) < 1e-5
    assert min(np.sqrt(np.mean(chunk**2)) for chunk in [y[:480], y[-480:]]) > 0.06
    assert detect_pitch(y[:, 0], rate)[0] == pytest.approx(440 * 2 ** (shift / 12), abs=0.1)
    x.fill(0)
    indices = [0, 3671, 19989, 47011, 47999]
    x[indices] = 0.5
    y = pitch_shift(x, shift, rate)
    for index in indices:
        left = max(0, index - 250)
        assert abs(left + np.argmax(abs(y[left:index + 251])) - index) <= 1
        assert np.max(abs(y[left:index + 251])) > 0.15


def test_levels_and_timed_edges():
    rate = 48000
    norm = AudioNormalizer(rate)
    for freq in (60, 1000, 6000):
        x = 0.1 * np.sin(2 * np.pi * freq * np.arange(rate) / rate)
        stats = {}
        out = norm.normalize(x, rate, policy="loop", measurements=stats)
        assert pyloudnorm.Meter(rate).integrated_loudness(out) == pytest.approx(-14, abs=0.01)
        assert stats["method"] == "integrated_lufs"
    raw = np.zeros((2048, 2), "f")
    raw[0] = (1, -1)
    out = norm.normalize(raw, rate, policy="one_shot", measurements=stats)
    assert out.shape == raw.shape and out[0, 0] > 0.9 and stats["method"] == "rms"
    assert oversampled_peak(out) <= 0.950001
    np.testing.assert_array_equal(norm.normalize(raw, rate, policy="raw"), raw)
    assert len(norm.normalize(raw, rate, 44100, policy="loop")) == 2048 * 44100 // rate


def test_continuous_loop_and_bounded_edits():
    sine = (0.4 * np.sin(2 * np.pi * 9000 * np.arange(48000) / 48000)).astype("f")
    np.testing.assert_array_equal(join_loop_seam(sine)[:, 0], sine)
    original = np.full((1200, 2), 1.05, "f")
    rendered = np.full((1200, 2), -0.35, "f")
    edits = [{"start": 0.3, "end": 0.7}, {"start": 0.1, "end": 0.4}, {"start": 0.7, "end": 0.8}]
    out = splice_render(original, rendered, 1000, "inpaint", edits)
    np.testing.assert_array_equal(out[:100], original[:100])
    np.testing.assert_array_equal(out[800:], original[800:])
    np.testing.assert_array_equal(out[104:796], rendered[104:796])
    assert abs(out[100, 0] - out[99, 0]) < 0.25
    edits = [{"start": 0.1, "end": 0.101}]
    short = splice_render(original, rendered, 1000, "inpaint", edits)
    assert np.count_nonzero(short != original) == 2
    with pytest.raises(ValueError):
        splice_render(original, rendered[:100], 1000, "inpaint", edits)
    with pytest.raises(ValueError):
        splice_render(original, rendered, 1000, "continue")
    tail = splice_render(original, rendered, 1000, "continue", continuation_format="extension")
    np.testing.assert_array_equal(tail[:1200], original)
    np.testing.assert_array_equal(tail[1200], original[-1])
    np.testing.assert_array_equal(tail[1204:], rendered[4:])


@pytest.mark.parametrize("speed", [0.3, 1, 1.1, 2])
def test_hit_ends_once_in_mix_and_export(tmp_path, speed):
    manager = LayerManager()
    layer, bed = manager.layers[:2]
    manager.assign_generated_buffer(layer, np.full((33, 2), 0.2, "f"), one_shot=True, prompt="bell")
    manager.assign_buffer(bed, np.zeros((200, 2), "f"))
    layer.speed = speed
    layer.reverse = True
    length = round(33 / speed) if speed != 2 else 17
    mixer = Mixer()
    live = np.vstack([mixer.mix_block_and_advance(manager.layers, n) for n in (10, 6, 134, 50)])
    assert layer._ended and np.all(live[:length] > 0) and not live[length:].any()
    saved, _ = sf.read(export_mix(manager, tmp_path / "mix.wav"))
    np.testing.assert_allclose(live, saved, atol=2e-7)


def test_live_ramps_and_emergency_silence():
    manager = LayerManager(48000)
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.full((500, 2), 0.3, "f"))
    mixer = Mixer(48000, realtime=True)
    workspace = MixerWorkspace.create(256)
    def block(n):
        return mixer.mix_block_and_advance(manager.layers, n, workspace=workspace).copy()
    initial = block(20)[0, 0]
    layer.pan = 1.0
    out = np.vstack((block(60), block(200)))
    np.testing.assert_allclose(out[:240, 0], np.linspace(initial, 0, 241)[1:], atol=1e-7)
    layer.muted = True
    assert 0.1 < block(24)[0, 1] < 0.3
    manager.silence_all()
    assert not block(80).any()


def test_hit_command_original_archive_and_retrigger(tmp_path):
    config = OramConfig(mock_audio=True, generator_backend="mock", session_dir=tmp_path / "sessions")
    runtime = OramRuntime(config, mock_audio=True, library=OramLibrary(tmp_path / "library"))
    try:
        runtime.command("generate hit of thunder")
        job = next(iter(runtime.router.jobs.jobs.values()))
        assert job.done.wait(5) and job.state == "placed", job.message
        sound = runtime.library.list_sounds()[0]
        assert sound["settings"]["normalization"]["policy"] == "one_shot"
        assert sf.info(Path(sound["path"]).with_name("original.wav")).subtype == "FLOAT"
        layer = next(layer for layer in runtime.layers.layers if layer.one_shot)
        Mixer().advance_playhead(layer, layer.length_samples)
        assert layer._ended
        result = runtime.command(f"retrigger layer {layer.slot + 1}")
        assert result["status"] == "ok" and layer.playhead == 0 and not layer._ended
        assert runtime.command("save session")["status"] == "ok"
        runtime.reset()
        assert runtime.open_session(runtime.sessions()["sessions"][0]["name"])["status"] == "ok"
        assert runtime.layers.layers[layer.slot].one_shot
    finally:
        runtime.shutdown()


def test_continue_blend_stays_between_endpoints():
    original = np.full((128, 2), 0.8, "f")
    tail = -0.8 * np.cos(2 * np.pi * 1000 * np.arange(1024) / 48000)
    for n in (1, 1024):
        out = splice_render(original, np.column_stack((tail, tail))[:n], 48000, "continue",
                            continuation_format="extension")
        assert len(out) == len(original) + n
        assert abs(out).max() < 0.800001 and abs(out[len(original), 0] - 0.8) < 0.81


@pytest.mark.parametrize("reverse", [False, True])
def test_hit_filter_is_not_circular(tmp_path, reverse):
    manager = LayerManager()
    layer = manager.layers[0]
    audio = np.zeros((2048, 2), "f")
    audio[0 if reverse else -1] = 0.8
    manager.assign_generated_buffer(layer, audio, one_shot=True, prompt="hit")
    layer.reverse, layer.speed = reverse, 2
    for warm in (False, True):
        if warm:
            manager.refresh_antialias_cache(layer)
        assert np.max(np.abs(Mixer()._pull_block(layer, 64))) < 1e-6
    out, _ = sf.read(export_mix(manager, tmp_path / "hit.wav"))
    assert np.max(abs(out[:64])) < 1e-6
    assert np.max(abs(out[-64:])) > 0.01


def test_converting_finished_hit_restarts_loop():
    from oram.types import LayerMode

    manager = LayerManager()
    layer = manager.layers[0]
    for method in ("mode", "fade"):
        manager.assign_generated_buffer(layer, np.full((77, 2), 0.25, "f"), prompt="hit", one_shot=True)
        mixer = Mixer()
        mixer.advance_playhead(layer, 128)
        if method == "mode":
            manager.set_layer_mode(layer, LayerMode.LOOPER)
        else:
            manager.set_loop_fades(layer, 3, 0)
        assert not layer.one_shot and not layer._ended and layer.playhead == 0
        assert mixer.mix_block_and_advance([layer], 100).max() > 0.1


def test_decaying_kick_and_strong_second_harmonic(monkeypatch):
    monkeypatch.setenv("ORAM_DSP_PROFILE", "linked")
    x = np.zeros(48000, "f")
    n = np.arange(2400)
    x[16000:18400] = 0.5 * np.sin(2 * np.pi * 400 * n / 48000) * np.exp(-n / 420)
    for semitones in (12, -12):
        y = pitch_shift(x, semitones, 48000)
        assert abs(np.flatnonzero(abs(y) > 0.02)[0] - 16000) <= 3
    for rate in (44100, 48000):
        phase = 2 * np.pi * 220 * np.arange(rate // 4) / rate
        assert detect_pitch(0.1 * np.sin(phase) + np.sin(2 * phase), rate)[1] == "A3"


def test_local_transient_does_not_veto_seam_repair():
    x = np.repeat([0.22, -0.22], 24000).astype("f")
    x[80] = -0.18
    y = join_loop_seam(x)
    assert np.allclose(y[0], y[-1])
