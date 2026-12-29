"""Regression tests for Wave 1 Track 1 (A1–A8) Audio, DSP, and Ears optimizations."""

from __future__ import annotations

import threading
import time
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from oram.audio.export import export_stem
from oram.audio.layer import LayerManager
from oram.audio.master_recorder import MasterBusRecorder
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.realtime import RealAudioEngine
from oram.audio.resample import ensure_stereo_float32
from oram.dsp.bitcrush import bitcrush
from oram.dsp.chorus import chorus
from oram.dsp.distortion import distortion
from oram.dsp.fades import fade_in, fade_out, trim_end, trim_start
from oram.dsp.filter import highpass, lowpass
from oram.dsp.flanger import flanger
from oram.dsp.pitch import pitch_shift
from oram.dsp.reverb import _reverb_channel, reverb
from oram.dsp.reverse import reverse
from oram.dsp.spatial import spatial_wide
from oram.dsp.stretch import time_stretch
from oram.dsp.util import allpass_diffuser, feedback_comb, modulated_delay_read, oversampled
from oram.ears import analyzer, musical_features, routes
from oram.ears.mix_context import build_mix_context
from oram.ears.musical_features import _spectrum, estimate_bpm, extract_musical_features
from oram.ears.routes import TechnicalRoute
from oram.types import LayerMode, OramSession

SR = 48000


def _sine(freq: float, seconds: float, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(round(seconds * sr)), dtype=np.float64) / sr
    s = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return np.column_stack([s, s])


# ── A2: MixerWorkspace sizing, Catmull-Rom, swap_buffer lock-free fade ───────


def test_mixer_workspace_lazy_cold_buffers_and_small_footprint():
    ws = MixerWorkspace.create(512, channels=2)
    assert ws.window is None and ws.spectrum is None and ws.response is None and ws.cold is None
    assert ws.limiter_scratch.dtype == np.float32
    assert ws.poly_c.dtype == np.float32

    allocated = sum(
        v.nbytes for v in vars(ws).values() if isinstance(v, np.ndarray)
    )
    assert allocated < 256 * 1024, f"eager workspace too large: {allocated} bytes"

    # Trigger cold-cache path at 2x speed and verify bounded LIVE_FILTER_LIMIT sizing
    manager = LayerManager(SR)
    layer = manager.layers[0]
    manager.assign_buffer(layer, _sine(1000.0, 1.0))
    layer.speed = 2.0
    mixer = Mixer(sample_rate=SR)
    cold_out = mixer._pull_block(layer, 512, workspace=ws)
    assert ws.window is not None and len(ws.window) <= 16384
    manager.refresh_antialias_caches()
    cached_out = mixer._pull_block(layer, 512, workspace=ws)
    np.testing.assert_allclose(cold_out, cached_out, atol=1e-5)


def test_catmull_rom_resample_matches_reference():
    src = _sine(440.0, 0.25)
    ws = MixerWorkspace.create(256, channels=2)
    mixer = Mixer(sample_rate=SR)
    for speed in (0.73, 1.37):
        for rev in (False, True):
            out = mixer._resample_region_into(
                src, start=0, end=len(src), phase=10.25, speed=speed,
                block_size=256, reverse=rev, workspace=ws, out=ws.scratch[:256],
            ).copy()
            # Reference exact Catmull-Rom at first 16 frames
            n = len(src)
            for i in range(16):
                pos = 10.25 + i * speed
                idx = int(np.floor(pos)) % n
                t = float(pos - np.floor(pos))
                pts = []
                for k in (-1, 0, 1, 2):
                    j = (idx + k) % n
                    j = (n - 1 - j) if rev else j
                    pts.append(src[j, 0])
                p0, p1, p2, p3 = pts
                ref = p1 + 0.5 * t * ((p2 - p0) + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))
                assert out[i, 0] == pytest.approx(ref, abs=1e-5)


def test_swap_buffer_crossfade_runs_outside_buf_lock(monkeypatch):
    manager = LayerManager(SR)
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.full((SR, 2), 0.5, dtype=np.float32))
    layer.speed = 2.0  # force cold-cache FFT inside swap fade render
    assert layer._aa_cache is None

    orig_render = manager._render_swap_fade
    lock_was_free = []

    def spy_render(*args, **kwargs):
        acquired = layer._buf_lock.acquire(blocking=False)
        lock_was_free.append(acquired)
        if acquired:
            layer._buf_lock.release()
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(manager, "_render_swap_fade", spy_render)
    manager.swap_buffer(layer, np.full((SR, 2), -0.5, dtype=np.float32), crossfade_ms=8.0)
    assert lock_was_free == [True], "swap fade rendered while holding layer._buf_lock"
    ws_first = manager._swap_workspace
    assert ws_first is not None

    manager.swap_buffer(layer, np.full((SR, 2), 0.25, dtype=np.float32), crossfade_ms=8.0)
    assert manager._swap_workspace is ws_first, "swap workspace should be reused"


def test_swap_buffer_discards_stale_fade_when_playback_drifts_on_both_attempts(monkeypatch):
    manager = LayerManager(SR)
    layer = manager.layers[0]
    # First 64 frames are -0.5, remainder is +0.5 so a stale fade from phase 0
    # would leak wrong-phase -0.5 samples into a +0.5 signal.
    old_buf = np.full((SR, 2), 0.5, dtype=np.float32)
    old_buf[:64] = -0.5
    manager.assign_buffer(layer, old_buf)
    new_buf = np.full((SR, 2), 0.5, dtype=np.float32)

    orig_render = manager._render_swap_fade
    attempts = 0

    def drift_every_attempt(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        fade = orig_render(*args, **kwargs)
        # Advance playback 32 frames during each off-lock capture attempt
        with layer._buf_lock:
            layer.playhead += 32
            layer._phase += 32.0
        return fade

    monkeypatch.setattr(manager, "_render_swap_fade", drift_every_attempt)
    manager.swap_buffer(layer, new_buf, crossfade_ms=8.0)

    assert attempts == 2
    assert layer._swap_fade is None, "stale wrong-phase fade must be discarded after 2nd drifted attempt"
    out = Mixer(sample_rate=SR)._pull_block(layer, 128)
    np.testing.assert_allclose(out, 0.5, atol=1e-5)

    # Contrast: drifting on attempt 1 only should retry and install a valid fade on attempt 2.
    manager.assign_buffer(layer, old_buf)
    attempts = 0

    def drift_first_only(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        fade = orig_render(*args, **kwargs)
        if attempts == 1:
            with layer._buf_lock:
                layer.playhead += 64
                layer._phase += 64.0
        return fade

    monkeypatch.setattr(manager, "_render_swap_fade", drift_first_only)
    manager.swap_buffer(layer, new_buf, crossfade_ms=8.0)
    assert attempts == 2
    assert layer._swap_fade is not None
    # At phase 64, old signal is +0.5 and new signal is +0.5, so mixed output stays +0.5
    out2 = Mixer(sample_rate=SR)._pull_block(layer, 128)
    np.testing.assert_allclose(out2, 0.5, atol=1e-4)


# ── A3: solo/mute locking & non-blocking MasterBusRecorder.write() ──────────


def test_mute_and_solo_locking():
    manager = LayerManager(SR)
    for idx in range(2):
        manager.assign_buffer(manager.layers[idx], np.full((512, 2), 0.2, dtype=np.float32))

    # mute() waits for layer._buf_lock
    l0 = manager.layers[0]
    entered = threading.Event()
    finished = threading.Event()

    def do_mute():
        entered.set()
        manager.mute(l0)
        finished.set()

    with l0._buf_lock:
        t = threading.Thread(target=do_mute)
        t.start()
        assert entered.wait(1.0)
        time.sleep(0.02)
        assert not finished.is_set()
    t.join(timeout=2.0)
    assert finished.is_set() and l0.muted

    # Concurrent solo() transitions across slots never deadlock or leave >1 solo
    errors: list[Exception] = []
    stop = threading.Event()

    def toggle_solo(layer):
        try:
            for _ in range(200):
                manager.solo(layer)
        except Exception as exc:
            errors.append(exc)

    def observer():
        while not stop.is_set():
            # Acquire in slot order just like solo() and inspect invariant
            locks = [l._buf_lock for l in manager.layers]
            for lk in locks:
                lk.acquire()
            try:
                solo_count = sum(1 for l in manager.layers if l.solo)
                assert solo_count <= 1
            finally:
                for lk in reversed(locks):
                    lk.release()

    t1 = threading.Thread(target=toggle_solo, args=(manager.layers[0],))
    t2 = threading.Thread(target=toggle_solo, args=(manager.layers[1],))
    obs = threading.Thread(target=observer)
    obs.start()
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    stop.set()
    obs.join(timeout=5.0)
    assert not errors


def test_master_recorder_write_is_nonblocking_and_fills_gap(tmp_path):
    rec = MasterBusRecorder(sample_rate=SR, channels=2)
    out_path = tmp_path / "master.wav"
    rec.start(out_path)
    try:
        b0 = np.full((512, 2), 0.25, dtype=np.float32)
        b1 = np.full((512, 2), 0.50, dtype=np.float32)
        b2 = np.full((512, 2), -0.25, dtype=np.float32)

        rec.write(b0)
        with rec._write_lock:
            t0 = time.perf_counter()
            rec.write(b1)
            elapsed = time.perf_counter() - t0
        assert elapsed < 0.05, f"write() blocked on held lock ({elapsed:.3f}s)"
        assert rec.status()["dropped_blocks"] == 1
        assert rec.status()["dropped_frames"] == 512

        rec.write(b2)
        receipt = rec.stop()
    except Exception:
        rec.abort()
        raise

    assert receipt["dropped_blocks"] == 1
    assert receipt["dropped_frames"] == 512
    data, rate = sf.read(out_path, dtype="float32")
    assert rate == SR
    assert data.shape == (1536, 2)
    np.testing.assert_allclose(data[:512], 0.25, atol=1e-6)
    np.testing.assert_allclose(data[512:1024], 0.0, atol=1e-6)
    np.testing.assert_allclose(data[1024:], -0.25, atol=1e-6)


# ── A4: Inf/NaN sanitization ────────────────────────────────────────────────


@pytest.mark.parametrize("use_workspace", [False, True])
def test_mixer_limiter_sanitizes_nan_and_inf(use_workspace):
    mixer = Mixer(sample_rate=SR)
    ws = MixerWorkspace.create(64, channels=2) if use_workspace else None
    block = np.full((64, 2), 0.3, dtype=np.float32)
    block[0, 0] = np.nan
    block[1, 1] = np.inf
    block[2, 0] = -np.inf
    mixer._apply_limiter_inplace(block, ws)
    assert np.isfinite(block).all()
    assert float(np.max(np.abs(block))) <= mixer._limiter_threshold + 1e-6
    assert np.isfinite(mixer._limiter_gain) and 0.0 < mixer._limiter_gain <= 1.0


def test_realtime_callback_sanitizes_indata_and_outdata(monkeypatch):
    manager = LayerManager(SR)
    engine = RealAudioEngine(OramSession(id="s", scene="s"), manager, sample_rate=SR, block_size=64)
    engine._has_input = True
    engine.start_recording(1, duration_seconds=0.1)

    indata = np.full((64, 2), 0.25, dtype=np.float32)
    indata[3, 0] = np.nan
    indata[7, 1] = np.inf
    indata[9, 0] = -np.inf
    outdata = np.empty((64, 2), dtype=np.float32)
    engine._audio_callback(indata, outdata, 64, None, None)

    assert np.isfinite(outdata).all()
    assert np.isfinite(engine.get_input_level())
    assert np.isfinite(engine.get_output_level())
    captured = engine.stop_recording()
    assert captured is not None and np.isfinite(captured).all()
    assert float(np.max(np.abs(captured))) == pytest.approx(0.25, abs=1e-5)

    # Output-only callback also sanitizes non-finite mixer output
    bad = np.full((64, 2), 0.2, dtype=np.float32)
    bad[5, 0] = np.nan
    bad[6, 1] = np.inf
    monkeypatch.setattr(engine.mixer, "mix_block_and_advance", lambda *a, **k: bad)
    out2 = np.empty((64, 2), dtype=np.float32)
    engine._output_only_callback(out2, 64, None, None)
    assert np.isfinite(out2).all() and np.isfinite(engine.get_output_level())


def test_offline_dsp_and_resample_sanitize_nonfinite_inputs():
    buf = _sine(440.0, 0.2)
    buf[10, 0] = np.nan
    buf[20, 1] = np.inf
    buf[30, 0] = -np.inf

    outputs = [
        ensure_stereo_float32(buf, SR, SR),
        ensure_stereo_float32(buf, SR, 44100),
        time_stretch(buf, 1.0, SR),
        time_stretch(buf, 1.25, SR),
        pitch_shift(buf, 0.0, SR),
        pitch_shift(buf, 4.0, SR, preserve_duration=False),
        pitch_shift(buf, 4.0, SR, preserve_duration=True),
        fade_in(buf, 0.05, SR),
        fade_out(buf, 0.05, SR),
        trim_start(buf),
        trim_end(buf),
        reverse(buf),
    ]
    for out in outputs:
        assert np.isfinite(out).all()
        assert float(np.max(np.abs(out))) > 0.05


# ── A7: ears accuracy, single-pass sharing, bounded RAM, mix_context ────────


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("true_bpm", [60, 75, 90, 120, 150, 175, 190])
def test_estimate_bpm_fixes_half_tempo_octave_errors(sr, true_bpm):
    t = np.arange(6 * sr) / sr
    period = 60.0 / true_bpm
    pulse = (np.sin(2.0 * np.pi * 880.0 * t) * np.exp(-15.0 * (t % period))).astype(np.float32)
    bpm, conf = estimate_bpm(pulse, sr)
    assert abs(bpm - true_bpm) <= 1.5, f"sr={sr} true={true_bpm} got={bpm:.2f} (conf={conf:.2f})"
    assert conf >= 0.4


def test_tonal_chords_not_misclassified_as_voice_while_speech_is_detected():
    t = np.arange(4 * SR) / SR
    route = TechnicalRoute()

    # Sustained C major triad (C4, E4, G4) -> tonal instrument, NOT voice
    chord = (
        0.2 * np.sin(2.0 * np.pi * 523.25 * t)
        + 0.2 * np.sin(2.0 * np.pi * 659.25 * t)
        + 0.2 * np.sin(2.0 * np.pi * 783.99 * t)
    ).astype(np.float32)
    chord_report = route.listen(chord, SR).technical
    assert not chord_report.contains_voice
    assert "voice" not in chord_report.possible_source

    # Modulated formant-like syllabic bursts with pauses -> voice or speech
    rng = np.random.default_rng(12)
    speech = np.zeros(4 * SR, dtype=np.float32)
    # Irregular syllable starts (~3.5 syllables/s) with clear inter-syllable pauses
    starts_s = [0.05, 0.30, 0.58, 0.92, 1.35, 1.62, 1.88, 2.25, 2.60, 2.95, 3.22, 3.55]
    for s in starts_s:
        i0 = int(s * SR)
        dur = int(0.14 * SR)
        tt = np.arange(dur) / SR
        f0 = 150.0 + float(rng.uniform(-20, 30))
        env = np.hanning(dur)
        syllable = (
            0.30 * np.sin(2.0 * np.pi * f0 * tt)
            + 0.25 * np.sin(2.0 * np.pi * 3 * f0 * tt)
            + 0.20 * np.sin(2.0 * np.pi * 5 * f0 * tt)
            + 0.15 * np.sin(2.0 * np.pi * 7 * f0 * tt)
        ) * env
        speech[i0:i0 + dur] += syllable.astype(np.float32)
    speech_report = route.listen(speech, SR).technical
    assert speech_report.contains_voice
    assert speech_report.possible_source == "voice or speech"


def test_technical_route_shares_mono_and_flux_single_pass(monkeypatch):
    mono_calls = 0
    flux_calls = 0
    orig_mono = analyzer.analysis_mono
    orig_flux = musical_features._spectral_flux_envelope

    def spy_mono(buf):
        nonlocal mono_calls
        mono_calls += 1
        return orig_mono(buf)

    def spy_flux(*args, **kwargs):
        nonlocal flux_calls
        flux_calls += 1
        return orig_flux(*args, **kwargs)

    monkeypatch.setattr(analyzer, "analysis_mono", spy_mono)
    monkeypatch.setattr(routes, "analysis_mono", spy_mono)
    monkeypatch.setattr(musical_features, "_spectral_flux_envelope", spy_flux)

    buf = np.random.default_rng(999).uniform(-0.2, 0.2, (3 * SR, 2)).astype(np.float32)
    TechnicalRoute().listen(buf, SR)
    assert mono_calls == 1, f"expected 1 analysis_mono call, got {mono_calls}"
    assert flux_calls == 1, f"expected 1 _spectral_flux_envelope call, got {flux_calls}"


def test_ears_spectrum_bounded_memory():
    # 30-second mono buffer at 48 kHz (1.44M samples) — bounded Welch STFT keeps peak RAM small
    t = np.arange(30 * SR, dtype=np.float32) / SR
    chord = (
        0.2 * np.sin(2.0 * np.pi * 261.626 * t)
        + 0.2 * np.sin(2.0 * np.pi * 329.628 * t)
        + 0.2 * np.sin(2.0 * np.pi * 391.995 * t)
    ).astype(np.float32)
    tracemalloc.start()
    try:
        freqs, mags = _spectrum(chord, SR)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(freqs) == 8193  # 16384-pt bounded FFT
    assert peak_bytes < 16 * 1024 * 1024, f"_spectrum peak RAM too high: {peak_bytes / 1e6:.1f} MB"
    mf = extract_musical_features(chord, SR)
    assert mf.key_estimate == "C major"


def test_mix_context_respects_sampler_speed_oneshot_and_reuses_cache(monkeypatch):
    manager = LayerManager(SR)
    l1 = manager.layers[0]
    manager.assign_buffer(l1, _sine(220.0, 2.0, amp=0.4))
    l1.sampler.start_point = 0
    l1.sampler.end_point = SR  # 1s region
    l1.sampler.transpose = 12  # +1 octave -> 440 Hz (A4), 0.5s playable duration
    manager.set_layer_mode(l1, LayerMode.SAMPLER)

    # Ended one-shot on layer 2 must be skipped
    l2 = manager.layers[1]
    manager.assign_buffer(l2, _sine(880.0, 1.0, amp=0.4))
    l2.one_shot = True
    l2._ended = True

    ctx = build_mix_context(manager.layers, SR)
    assert ctx.active_layer_count == 1
    assert "A4" in ctx.dominant_pitches
    assert ctx.total_duration_range == pytest.approx((0.5, 0.5), abs=0.02)
    assert ctx.density_level == "dense"

    # Reusing TechnicalRoute cache across volume changes (no extra _measure calls)
    measure_calls = 0
    orig_measure = TechnicalRoute._measure

    def spy_measure(self, *args, **kwargs):
        nonlocal measure_calls
        measure_calls += 1
        return orig_measure(self, *args, **kwargs)

    monkeypatch.setattr(TechnicalRoute, "_measure", spy_measure)
    l1.volume = 0.05  # quiet volume -> sparse mix analytically, same cached audio!
    ctx_quiet = build_mix_context(manager.layers, SR)
    assert measure_calls == 0, "mix_context should hit TechnicalRoute cache on volume change"
    assert ctx_quiet.density_level == "sparse"


# ── A8: DSP quality & speed polish, export_stem, device loss recovery ───────


def test_butterworth_filter_honors_loop_flag():
    # Periodic 1-second loop with 200 Hz + 5000 Hz
    sig = _sine(200.0, 1.0, amp=0.3) + _sine(5000.0, 1.0, amp=0.3)
    lp_loop = lowpass(sig, cutoff_hz=1000.0, sample_rate=SR, loop=True)
    interior_step = float(np.max(np.abs(np.diff(lp_loop[100:-100, 0]))))
    seam_step = float(abs(lp_loop[0, 0] - lp_loop[-1, 0]))
    assert seam_step <= interior_step * 1.25

    # Late impulse wraps to head only when loop=True
    imp = np.zeros((4000, 2), dtype=np.float32)
    imp[-1] = 0.5
    lp_wrap = lowpass(imp, cutoff_hz=1000.0, sample_rate=SR, loop=True)
    lp_oneshot = lowpass(imp, cutoff_hz=1000.0, sample_rate=SR, loop=False)
    hp_wrap = highpass(imp, cutoff_hz=1000.0, sample_rate=SR, loop=True)
    hp_oneshot = highpass(imp, cutoff_hz=1000.0, sample_rate=SR, loop=False)
    assert float(np.max(np.abs(lp_wrap[:20]))) > 0.01
    assert float(np.max(np.abs(lp_oneshot[:20]))) < 1e-6
    assert float(np.max(np.abs(hp_wrap[:20]))) > 0.01
    assert float(np.max(np.abs(hp_oneshot[:20]))) < 1e-6


def test_distortion_warm_dc_blocker_and_linear_mix():
    tone = _sine(220.0, 1.0, amp=0.4)
    warm = distortion(tone, drive=10.0, character="warm", wet=1.0, sample_rate=SR)
    assert abs(float(warm.mean())) < 1e-3, f"warm distortion left DC offset: {warm.mean()}"

    # Linear dry/wet mix at wet=0.5 avoids +3.01 dB coherent bump
    dry_rms = float(np.sqrt(np.mean(tone ** 2)))
    dist_half = distortion(tone, drive=1.0, character="soft", wet=0.5, sample_rate=SR)
    crush_half = bitcrush(tone, bits=16, downsample=1, wet=0.5, sample_rate=SR)
    for name, sig in (("distortion", dist_half), ("bitcrush", crush_half)):
        rms = float(np.sqrt(np.mean(sig ** 2)))
        gain_db = 20.0 * np.log10(rms / dry_rms)
        assert abs(gain_db) < 0.5, f"{name} wet=0.5 gain bump {gain_db:+.2f} dB"


def test_chorus_flanger_spatial_wide_loop_wrap_and_catmull_rom():
    # Continuous sine loop should have no 0-25 ms leading dip when loop=True
    tone = _sine(440.0, 0.5, amp=0.4)
    head = slice(0, int(0.015 * SR))
    body = slice(int(0.1 * SR), int(0.2 * SR))

    ch_loop = chorus(tone, wet=1.0, sample_rate=SR, loop=True)
    ch_once = chorus(tone, wet=1.0, sample_rate=SR, loop=False)
    assert np.sqrt(np.mean(ch_loop[head] ** 2)) > 0.5 * np.sqrt(np.mean(ch_loop[body] ** 2))
    assert np.sqrt(np.mean(ch_once[head] ** 2)) < 1e-6

    fl_loop = flanger(tone, wet=1.0, sample_rate=SR, loop=True)
    assert np.sqrt(np.mean(fl_loop[head] ** 2)) > 0.3 * np.sqrt(np.mean(fl_loop[body] ** 2))

    # Haas wrap in spatial_wide: left channel at start gets wrapped right-channel Haas copy
    stereo = np.column_stack([np.zeros(SR // 4, dtype=np.float32), np.full(SR // 4, 0.5, dtype=np.float32)])
    wide_loop = spatial_wide(stereo, sample_rate=SR, width=1.0, haas_ms=12.0, loop=True)
    wide_once = spatial_wide(stereo, sample_rate=SR, width=1.0, haas_ms=12.0, loop=False)
    np.testing.assert_allclose(wide_loop[:100, 0], wide_loop[-100:, 0], atol=1e-6)
    assert abs(wide_once[0, 0] - wide_once[-1, 0]) > 0.04

    # Catmull-Rom accuracy on a 1 kHz sine at fractional delay 10.5
    t = np.arange(4096, dtype=np.float64) / SR
    x = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
    delayed = modulated_delay_read(x, np.full(len(x), 10.5), loop=True)
    expected = np.sin(2.0 * np.pi * 1000.0 * (np.arange(len(x)) - 10.5) / SR)
    assert float(np.max(np.abs(delayed[100:-100] - expected[100:-100]))) < 1e-3


def test_reverb_batched_stereo_matches_per_channel_and_oversampled_alias():
    rng = np.random.default_rng(7)
    x = rng.uniform(-0.3, 0.3, (8000, 2)).astype(np.float32)
    # Compare 2D batched feedback_comb & allpass_diffuser against 1D per-channel
    c_2d = feedback_comb(x, [1116, 1139], feedback=0.8, damp=0.32)
    c_l = feedback_comb(x[:, 0], 1116, feedback=0.8, damp=0.32)
    c_r = feedback_comb(x[:, 1], 1139, feedback=0.8, damp=0.32)
    np.testing.assert_allclose(c_2d[:, 0], c_l, atol=1e-6)
    np.testing.assert_allclose(c_2d[:, 1], c_r, atol=1e-6)

    a_2d = allpass_diffuser(x, [556, 579], gain=0.5)
    a_l = allpass_diffuser(x[:, 0], 556, gain=0.5)
    a_r = allpass_diffuser(x[:, 1], 579, gain=0.5)
    np.testing.assert_allclose(a_2d[:, 0], a_l, atol=1e-6)
    np.testing.assert_allclose(a_2d[:, 1], a_r, atol=1e-6)

    # Full reverb matches per-channel reference
    ref_l = _reverb_channel(np.pad(x[:, 0], (576, 0))[:len(x)], SR, 0.80, 0.32, 0)
    ref_r = _reverb_channel(np.pad(x[:, 1], (576, 0))[:len(x)], SR, 0.80, 0.32, 23)
    rev = reverb(x, wet=1.0, decay="medium", sample_rate=SR, tail="cut")
    np.testing.assert_allclose(rev[:, 0], ref_l, atol=1e-5)
    np.testing.assert_allclose(rev[:, 1], ref_r, atol=1e-5)

    # Oversampled FIR alias rejection (> 55 dB on 3rd harmonic of 10 kHz tone)
    t = np.arange(SR, dtype=np.float32) / SR
    tone10k = (0.5 * np.sin(2.0 * np.pi * 10000.0 * t)).astype(np.float32)
    shaped = oversampled(lambda s: np.tanh(s * 10.0).astype(np.float32), tone10k, factor=4)
    mag = np.abs(np.fft.rfft(shaped * np.hanning(len(shaped))))
    freqs = np.fft.rfftfreq(len(shaped), 1.0 / SR)
    f0 = mag[np.argmin(np.abs(freqs - 10000.0))]
    f_alias = mag[np.argmin(np.abs(freqs - 18000.0))]
    assert 20.0 * np.log10(max(f_alias, 1e-12) / f0) < -55.0


def test_export_stem_defaults_to_layer_sample_rate(tmp_path):
    manager = LayerManager(sample_rate=48000)
    manager.assign_buffer(manager.layers[0], _sine(440.0, 0.25, sr=48000))
    out = tmp_path / "stem.wav"
    result = export_stem(manager, 1, out)
    assert result == out
    data, sr = sf.read(out, dtype="float32")
    assert sr == 48000
    assert len(data) == 12000


def test_recover_device_loss_closes_and_nulls_stream():
    manager = LayerManager(SR)
    engine = RealAudioEngine(OramSession(id="s", scene="s"), manager, sample_rate=SR)
    closed = []
    engine._stream = SimpleNamespace(close=lambda: closed.append(True))
    engine._device_lost = True
    engine._recover_device_loss()
    assert closed == [True]
    assert engine._stream is None
    assert not engine._device_lost


@pytest.mark.parametrize("effect", ["chorus", "flanger", "spatial_wide"])
def test_router_chorus_flanger_spatial_wide_respect_one_shot_no_wrap(effect):
    from oram.audio.engine import MockAudioEngine
    from oram.command.result import Outcome
    from oram.command.router import ActionRouter
    from oram.command.schemas import ApplyEffectAction

    session = OramSession(id="s", scene="s", sample_rate=SR)
    manager = LayerManager(sample_rate=SR, channels=2)
    session.layers = manager.layers
    engine = MockAudioEngine(session=session, layer_manager=manager, sample_rate=SR)
    router = ActionRouter(session=session, layer_manager=manager, engine=engine)

    # Silent 50 ms opening, loud 100 ms ending so loop=True wraps energy into [0:50ms]
    n = SR // 2  # 500 ms
    head_len = int(0.010 * SR)  # check first 10 ms (well inside chorus/flanger/Haas delay)
    buf = np.zeros((n, 2), dtype=np.float32)
    buf[int(0.40 * SR):, :] = 0.8

    one_shot_layer = manager.layers[0]
    loop_layer = manager.layers[1]
    manager.assign_generated_buffer(one_shot_layer, buf.copy(), prompt="hit", one_shot=True)
    manager.assign_buffer(loop_layer, buf.copy())

    try:
        res_hit = router.route(ApplyEffectAction(target=1, effect=effect))
        assert res_hit.outcome == Outcome.QUEUED
        assert router._dsp_tails[0].result(timeout=5).outcome == Outcome.COMMITTED

        res_loop = router.route(ApplyEffectAction(target=2, effect=effect))
        assert res_loop.outcome == Outcome.QUEUED
        assert router._dsp_tails[1].result(timeout=5).outcome == Outcome.COMMITTED

        # One-shot opening stays completely silent (no wrap from ending)
        hit_head_peak = float(np.max(np.abs(one_shot_layer.buffer[:head_len])))
        assert hit_head_peak < 1e-6, f"{effect} wrapped tail into one-shot opening: peak={hit_head_peak}"

        # Looping layer wraps ending into opening as intended
        loop_head_peak = float(np.max(np.abs(loop_layer.buffer[:head_len])))
        assert loop_head_peak > 0.05, f"{effect} did not wrap looping layer opening: peak={loop_head_peak}"
    finally:
        for worker in router._dsp_workers:
            worker.shutdown(wait=False, cancel_futures=True)


def test_one_shot_distortion_and_spatial_far_do_not_wrap_ending_into_silent_opening():
    from oram.dsp.distortion import distortion
    from oram.dsp.reverb import spatial_far

    n = SR // 2  # 500 ms
    head_len = int(0.010 * SR)  # first 10 ms
    buf = np.zeros((n, 2), dtype=np.float32)
    t = np.arange(int(0.10 * SR), dtype=np.float32) / SR
    buf[int(0.40 * SR):, 0] = 0.8 * np.sin(2.0 * np.pi * 220.0 * t)
    buf[int(0.40 * SR):, 1] = 0.8 * np.sin(2.0 * np.pi * 220.0 * t)

    warm = distortion(buf, drive=6.0, character="warm", sample_rate=SR, loop=False)
    assert float(np.max(np.abs(warm[:head_len]))) < 1e-6

    soft_tone = distortion(buf, drive=6.0, character="soft", tone_hz=1200.0, sample_rate=SR, loop=False)
    assert float(np.max(np.abs(soft_tone[:head_len]))) < 1e-6

    far = spatial_far(buf, sample_rate=SR, tail="extend")
    assert float(np.max(np.abs(far[:head_len]))) < 1e-5
