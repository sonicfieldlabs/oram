"""oram.dsp.stretch — phase-vocoder time stretching with peak phase locking.

this is the "proper pitch shift preserving duration" the pitch module
promised: a vectorized STFT phase vocoder (Laroche–Dolson identity phase
locking) so a loop can stretch or transpose without losing its length.
"""

from __future__ import annotations

import math
import os

import numpy as np

from oram.dsp.safety import sanitize_signal

_EPS = 1e-12


def _stft_frames(x: np.ndarray, n_fft: int, hop: int, window: np.ndarray) -> np.ndarray:
    """all windowed FFT frames at once: (frames, bins)."""
    n = x.shape[0]
    if n < n_fft:
        x = np.pad(x, (0, n_fft - n))
        n = x.shape[0]
    count = 1 + (n - n_fft) // hop
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(count, n_fft), strides=strides, writeable=False
    )
    return np.fft.rfft(frames * window, axis=1)


def time_stretch(
    buffer: np.ndarray,
    ratio: float,
    sample_rate: int = 44100,
    n_fft: int | None = None,
) -> np.ndarray:
    """stretch duration by `ratio` without changing pitch.

    ratio > 1.0 = longer, ratio < 1.0 = shorter.  phase-locked vocoder;
    falls back to a plain copy for degenerate inputs.
    """
    if not math.isfinite(ratio):
        ratio = 1.0
    ratio = float(max(0.25, min(4.0, ratio)))
    if buffer.size > 0 and not np.isfinite(buffer).all():
        buffer = sanitize_signal(buffer, peak=0)
    if ratio == 1.0 or buffer.shape[0] == 0:
        return buffer.astype(np.float32, copy=True)

    if n_fft is None:
        n_fft = 1 << int(np.ceil(np.log2(max(256, sample_rate * 0.045))))
    if n_fft < 16 or n_fft % 2:
        raise ValueError("FFT length must be even and at least 16")
    hop = n_fft // 4

    if os.getenv("ORAM_DSP_PROFILE") != "classic":
        return _stretch_linked(buffer, ratio, sample_rate, n_fft)
    mono_channels = [buffer] if buffer.ndim == 1 else [
        np.ascontiguousarray(buffer[:, ch]) for ch in range(buffer.shape[1])
    ]
    out_len = int(round(buffer.shape[0] * ratio))
    stretched = []
    for x in mono_channels:
        stretched.append(_stretch_mono(x.astype(np.float32), ratio, n_fft, hop, out_len))
    if buffer.ndim == 1:
        return stretched[0]
    return np.column_stack(stretched)


def _stretch_mono(x: np.ndarray, ratio: float, n_fft: int, hop: int, out_len: int) -> np.ndarray:
    window = np.hanning(n_fft).astype(np.float32)
    pad = n_fft  # analysis headroom at both ends
    xp = np.pad(x, (pad, pad + n_fft))
    spec = _stft_frames(xp, n_fft, hop, window)
    n_frames, n_bins = spec.shape
    if n_frames < 2:
        return np.resize(x, out_len).astype(np.float32)

    magnitudes = np.abs(spec)
    phases = np.angle(spec)
    omega = 2.0 * np.pi * np.arange(n_bins) * hop / n_fft  # expected advance/frame

    # output frame count for the stretched duration
    out_frames = max(2, int(np.ceil((out_len + 2 * pad) / hop)))
    time_steps = np.minimum(np.arange(out_frames) / ratio, n_frames - 1.0001)

    acc_phase = phases[0].copy()
    out_spec = np.empty((out_frames, n_bins), dtype=np.complex128)
    out_spec[0] = magnitudes[0] * np.exp(1j * acc_phase)

    frame_floor = np.floor(time_steps).astype(np.intp)
    frame_frac = (time_steps - frame_floor).astype(np.float64)

    for k in range(1, out_frames):
        f0 = frame_floor[k]
        f1 = min(f0 + 1, n_frames - 1)
        frac = frame_frac[k]
        mag = magnitudes[f0] * (1.0 - frac) + magnitudes[f1] * frac

        # instantaneous frequency between the two analysis frames
        dphi = phases[f1] - phases[f0] - omega
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        acc_phase = acc_phase + omega + dphi

        # identity phase locking: lock each bin to its nearest spectral peak
        locked = acc_phase
        if n_bins >= 5:
            is_peak = np.zeros(n_bins, dtype=bool)
            is_peak[2:-2] = (
                (mag[2:-2] >= mag[1:-3])
                & (mag[2:-2] >= mag[3:-1])
                & (mag[2:-2] >= mag[:-4])
                & (mag[2:-2] >= mag[4:])
            )
            peaks = np.flatnonzero(is_peak)
            if peaks.size > 0:
                borders = np.zeros(n_bins, dtype=np.intp)
                if peaks.size > 1:
                    mid = (peaks[:-1] + peaks[1:]) // 2 + 1
                    borders[mid] = 1
                owner = peaks[np.cumsum(borders)]
                # rotate every bin by its peak's accumulated-vs-analysis offset
                rotation = acc_phase[owner] - phases[f0][owner]
                locked = phases[f0] + rotation
                locked[peaks] = acc_phase[peaks]
                acc_phase = locked

        out_spec[k] = mag * np.exp(1j * locked)

    frames_time = np.fft.irfft(out_spec, n=n_fft, axis=1).astype(np.float32)
    frames_time *= window

    total = (out_frames - 1) * hop + n_fft
    out = np.zeros(total, dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    win_sq = (window * window).astype(np.float32)
    for k in range(out_frames):
        start = k * hop
        out[start:start + n_fft] += frames_time[k]
        norm[start:start + n_fft] += win_sq
    out /= np.maximum(norm, 1e-6)

    start = pad
    result = out[start:start + out_len]
    if result.shape[0] < out_len:
        result = np.pad(result, (0, out_len - result.shape[0]))
    return result.astype(np.float32)


def _stretch_linked(buffer, ratio, rate, size):
    """Link the spectral rotation across channels and anchor time zero.

    Output window centres are on an integer grid. Derive every input
    centre from it so rounding never accumulates across long recordings.
    """
    x = np.asarray(buffer, np.float32).reshape(len(buffer), -1)
    if x.size > 0 and not np.isfinite(x).all():
        x = np.nan_to_num(x, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    length = max(1, round(len(x) * ratio))
    if len(x) < 4:
        return x[np.minimum((np.arange(length) / ratio).astype(int), len(x) - 1)].reshape(
            (length,) + buffer.shape[1:])
    # Separate isolated attacks so overlap-add cannot repeat or smear
    # them. Both channels use the same detector, masks and insertion points.
    sustain, attacks = _split_attacks(x, rate)
    # A kick can have a modest crest factor. Preserve the entrance of
    # any new phrase after silence, tapering into the vocoder sustain.
    envelope = np.max(np.abs(sustain), axis=1)
    if not envelope.any():
        # Silence and isolated percussion need no spectral processing.
        result = np.zeros((length, x.shape[1]), np.float32)
        _restore_attacks(result, attacks, ratio)
        return result.reshape((length,) + buffer.shape[1:])
    active = np.flatnonzero(envelope > max(1e-7, envelope.max() * 1e-5))
    gaps = np.flatnonzero(np.diff(active, prepend=-1) > round(rate * 0.01))
    entrances = []
    for i in gaps:
        p = int(active[i])
        previous = int(active[i - 1]) + 1 if i else 0
        entrance = min(length - 1, round(p * ratio))
        entrances.append((round(previous * ratio), entrance))
        width = min(len(x) - p, max(4, round(rate * 0.012)))
        weight = np.hanning(2 * width)[width:].astype(np.float32)
        attack = sustain[p:p + width] * weight[:, None]
        sustain[p:p + width] -= attack
        attacks.append((p, 0, attack))
    del active, envelope
    half = size // 2
    hop = max(1, int(size * min(ratio, 1) / 4))
    win = np.hanning(size).astype(np.float32)
    out = np.zeros((length + 2 * size, x.shape[1]), np.float32)
    weights = np.zeros(len(out), np.float32)
    padding = 3 * size
    padded = np.pad(sustain, ((padding, padding), (0, 0)), mode="reflect")
    del sustain
    windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)
    omega = np.arange(half + 1) * (2 * np.pi / size)
    centres = np.arange(-half, length + half, hop)
    prev = None
    rotation = np.zeros(half + 1)
    prev_centre = 0
    # Rounding input centres yields only a few distinct frame advances.
    phase_correction = {}
    win_sq = win * win
    for first in range(0, len(centres), 64):
        batch = centres[first:first + 64]
        inputs = np.rint(batch / ratio).astype(int)
        spectra = np.fft.rfft(windows[inputs + padding - half] * win, axis=-1)
        for frame, current in zip(spectra, inputs, strict=True):
            if prev is not None:
                step = current - prev_centre
                if step not in phase_correction:
                    phase_correction[step] = np.exp(-1j * omega * step)
                cross = (frame * prev.conj()).sum(axis=0)
                error = np.angle(cross * phase_correction[step])
                rotation += (omega + error / step) * (hop - step)
                magnitude = np.abs(frame).sum(axis=0)
                peaks = np.flatnonzero((magnitude[1:-1] > magnitude[:-2]) &
                                       (magnitude[1:-1] >= magnitude[2:])) + 1
                if len(peaks):
                    cuts = (peaks[:-1] + peaks[1:]) // 2 + 1
                    rotation = np.repeat(rotation[peaks], np.diff(np.r_[0, cuts, len(rotation)]))
                rotation[0] = rotation[-1] = 0
            prev, prev_centre = frame.copy(), current
            frame *= np.exp(1j * rotation)
        frames = np.fft.irfft(spectra, n=size, axis=-1) * win
        for frame, centre in zip(frames, batch, strict=True):
            start = centre + half
            out[start:start + size] += frame.T
            weights[start:start + size] += win_sq
    result = out[size:size + length]
    result /= np.maximum(weights[size:size + length, None], 1e-8)
    for lo, hi in entrances:
        result[lo:hi] = 0
        count = min(length - hi, max(2, round(rate * 0.002)))
        result[hi:hi + count] *= np.linspace(0, 1, count, dtype=np.float32)[:, None]
    _restore_attacks(result, attacks, ratio)
    return result.reshape((length,) + buffer.shape[1:])


def _restore_attacks(result, attacks, ratio):
    length = len(result)
    for index, offset, attack in attacks:
        start = min(length - 1, round(index * ratio)) - offset
        lo, hi = max(0, start), min(length, start + len(attack))
        result[lo:hi] += attack[lo - start:hi - start]


def _split_attacks(x, rate):
    """Preserve short, high-crest events with a tapered residual."""
    from scipy.signal import find_peaks

    env = np.max(np.abs(x), axis=1)
    width = max(8, round(rate * 0.004))
    peaks = find_peaks(np.pad(env, 1), height=max(1e-7, env.max() * 0.03), distance=width * 3)[0] - 1
    sustain = x.copy()
    attacks = []
    for p in peaks:
        lo, hi = max(0, p - width), min(len(x), p + 2 * width)
        local = env[lo:hi]
        if env[p] ** 2 < 9 * np.mean(local * local):
            continue
        rel = np.arange(lo - p, hi - p) / width
        mask = 0.5 + 0.5 * np.cos(np.pi * np.clip(np.abs(rel - 0.5) - 0.5, 0, 1))
        transient = x[lo:hi] * mask[:, None].astype(np.float32)
        sustain[lo:hi] -= transient
        attacks.append((int(p), int(p - lo), transient))
    return sustain, attacks
