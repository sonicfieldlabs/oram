"""oram.dsp.util — shared offline DSP building blocks.

Everything here runs outside the realtime callback.  These helpers keep the
effect modules small: equal-power mixing, loop-aware tails, vectorized
feedback lines (comb/allpass via delay-length chunking), fractional delay
reads, and oversampling for nonlinear stages.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from scipy.signal import firwin, lfilter, resample_poly


def as_float32(buffer: np.ndarray) -> np.ndarray:
    """contiguous float32 view/copy without changing dimensionality."""
    return np.ascontiguousarray(buffer, dtype=np.float32)


def equal_power_mix(dry: np.ndarray, wet_signal: np.ndarray, wet: float, *, tail: str = "cut") -> np.ndarray:
    """Blend dry/wet, optionally wrapping or retaining trailing wet audio."""
    wet = float(max(0.0, min(1.0, wet)))
    theta = wet * (np.pi / 2.0)
    dry_gain = np.float32(np.cos(theta))
    wet_gain = np.float32(np.sin(theta))
    n = min(dry.shape[0], wet_signal.shape[0])
    if tail == "wrap" and len(wet_signal) > n:
        wet_signal = wrap_tail_into_loop(wet_signal[:n], wet_signal[n:])
    # Leave the dry buffer at its original length, even for a long tail.
    out = np.multiply(wet_signal if tail == "extend" else wet_signal[:n], wet_gain, dtype=np.float32)
    out[:n] += dry[:n] * dry_gain
    return out


def linear_mix(dry: np.ndarray, wet_signal: np.ndarray, wet: float) -> np.ndarray:
    """Linear dry/wet blend for phase-coherent processors (no +3 dB mid-point bump)."""
    w = float(max(0.0, min(1.0, wet)))
    n = min(dry.shape[0], wet_signal.shape[0])
    out = np.multiply(wet_signal[:n], np.float32(w), dtype=np.float32)
    out += dry[:n] * np.float32(1.0 - w)
    return out


def wrap_tail_into_loop(body: np.ndarray, tail: np.ndarray) -> np.ndarray:
    """fold an effect tail back into the loop start.

    a looper cuts reverb/delay tails at the loop boundary; wrapping the tail
    keeps the loop length while letting the wash continue across the seam.
    """
    out = body.copy()
    loop_len = out.shape[0]
    if loop_len == 0 or tail.shape[0] == 0:
        return out
    cycles, remainder = divmod(len(tail), loop_len)
    if cycles:
        # Even a one-frame loop can have several seconds of tail.
        passes = tail[:cycles * loop_len].reshape((cycles,) + body.shape)
        out += passes.sum(axis=0, dtype=np.float64)
    if remainder:
        out[:remainder] += tail[-remainder:]
    return out


def feedback_comb(
    x: np.ndarray,
    delay_samples: int | Sequence[int],
    feedback: float,
    damp: float = 0.0,
) -> np.ndarray:
    """damped feedback comb, vectorized by processing in delay-length chunks.

    y[n] = x[n] + feedback * onepole(y[n - D])

    supports both 1D mono and 2D (frames, channels) arrays, with either a
    single shared delay or per-channel delays batched in one 2D lfilter pass.
    """
    fb = np.float32(float(np.clip(feedback, 0.0, 0.98)))
    damp = float(np.clip(damp, 0.0, 0.99))
    n = x.shape[0]
    b = np.array([1.0 - damp], dtype=np.float64)
    a = np.array([1.0, -damp], dtype=np.float64)

    if x.ndim == 1:
        d = max(1, int(delay_samples))
        y = np.zeros(n + d, dtype=np.float32)
        zi = np.zeros(1, dtype=np.float64)
        for start in range(0, n, d):
            stop = min(start + d, n)
            delayed = y[start:stop]
            if damp > 0.0:
                damped, zi = lfilter(b, a, delayed, zi=zi)
                y[start + d:stop + d] = x[start:stop] + fb * damped.astype(np.float32)
            else:
                y[start + d:stop + d] = x[start:stop] + fb * delayed
        return y[d:]

    channels = x.shape[1]
    if isinstance(delay_samples, Sequence):
        delays = [max(1, int(d)) for d in delay_samples]
    else:
        delays = [max(1, int(delay_samples))] * channels
    step = min(delays)
    max_d = max(delays)
    offsets = [max_d - d for d in delays]
    uniform = all(off == 0 for off in offsets)

    y = np.zeros((n + max_d, channels), dtype=np.float32)
    zi = np.zeros((1, channels), dtype=np.float64)
    scratch = None if uniform else np.empty((step, channels), dtype=np.float32)
    for start in range(0, n, step):
        stop = min(start + step, n)
        count = stop - start
        if uniform:
            delayed = y[start:stop]
        else:
            delayed = scratch[:count]
            for ch in range(channels):
                off = offsets[ch]
                delayed[:, ch] = y[start + off:stop + off, ch]
        if damp > 0.0:
            damped, zi = lfilter(b, a, delayed, axis=0, zi=zi)
            y[start + max_d:stop + max_d] = x[start:stop] + fb * damped.astype(np.float32)
        else:
            y[start + max_d:stop + max_d] = x[start:stop] + fb * delayed
    return y[max_d:]


def allpass_diffuser(
    x: np.ndarray,
    delay_samples: int | Sequence[int],
    gain: float = 0.5,
) -> np.ndarray:
    """Schroeder allpass y[n] = -g·x[n] + x[n-D] + g·y[n-D], chunk-vectorized.

    supports 1D mono and 2D (frames, channels) arrays with scalar or per-channel delays.
    """
    g = np.float32(float(np.clip(gain, -0.98, 0.98)))
    n = x.shape[0]
    if x.ndim == 1:
        d = max(1, int(delay_samples))
        xp = np.zeros(n + d, dtype=np.float32)
        xp[d:] = x
        y = np.zeros(n + d, dtype=np.float32)
        for start in range(0, n, d):
            stop = min(start + d, n)
            y[start + d:stop + d] = -g * x[start:stop] + xp[start:stop] + g * y[start:stop]
        return y[d:]

    channels = x.shape[1]
    if isinstance(delay_samples, Sequence):
        delays = [max(1, int(d)) for d in delay_samples]
    else:
        delays = [max(1, int(delay_samples))] * channels
    step = min(delays)
    max_d = max(delays)
    offsets = [max_d - d for d in delays]
    uniform = all(off == 0 for off in offsets)

    xp = np.zeros((n + max_d, channels), dtype=np.float32)
    xp[max_d:] = x
    y = np.zeros((n + max_d, channels), dtype=np.float32)
    if uniform:
        for start in range(0, n, step):
            stop = min(start + step, n)
            y[start + max_d:stop + max_d] = -g * x[start:stop] + xp[start:stop] + g * y[start:stop]
    else:
        xp_del = np.empty((step, channels), dtype=np.float32)
        y_del = np.empty((step, channels), dtype=np.float32)
        for start in range(0, n, step):
            stop = min(start + step, n)
            count = stop - start
            for ch in range(channels):
                off = offsets[ch]
                xp_del[:count, ch] = xp[start + off:stop + off, ch]
                y_del[:count, ch] = y[start + off:stop + off, ch]
            y[start + max_d:stop + max_d] = (
                -g * x[start:stop] + xp_del[:count] + g * y_del[:count]
            )
    return y[max_d:]


def modulated_delay_read(
    x: np.ndarray,
    delay_samples: np.ndarray,
    *,
    loop: bool = True,
) -> np.ndarray:
    """read 1D signal x at per-sample fractional delays via 4-point Catmull-Rom.

    Uses chunked float32 indexing for bounded memory. With loop=True, read
    positions wrap circularly across the buffer boundary so loops have no
    leading silence dip; with loop=False, out-of-range reads come from silence.
    """
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    delays = np.asarray(delay_samples, dtype=np.float64)
    out = np.empty(n, dtype=np.float32)
    if loop:
        src = np.ascontiguousarray(x, dtype=np.float32)
    else:
        padded = np.zeros(n + 5, dtype=np.float32)
        padded[2:2 + n] = x

    chunk = 65536
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        pos = np.arange(start, stop, dtype=np.float64) - delays[start:stop]
        base = np.floor(pos)
        t = (pos - base).astype(np.float32)
        idx = base.astype(np.intp)
        if loop:
            p0 = src[(idx - 1) % n]
            p1 = src[idx % n]
            p2 = src[(idx + 1) % n]
            p3 = src[(idx + 2) % n]
        else:
            p_idx = idx + 2
            p0 = padded[np.clip(p_idx - 1, 0, n + 4)]
            p1 = padded[np.clip(p_idx, 0, n + 4)]
            p2 = padded[np.clip(p_idx + 1, 0, n + 4)]
            p3 = padded[np.clip(p_idx + 2, 0, n + 4)]

        c1 = p2 - p0
        c2 = np.float32(2.0) * p0 - np.float32(5.0) * p1 + np.float32(4.0) * p2 - p3
        c3 = np.float32(3.0) * (p1 - p2) + p3 - p0
        val = p1 + np.float32(0.5) * t * (c1 + t * (c2 + t * c3))
        if not loop:
            val = np.where((pos > -1.0) & (pos < n), val, np.float32(0.0))
        out[start:stop] = val
    return out


@lru_cache(maxsize=8)
def _oversample_kernel(factor: int) -> np.ndarray:
    """Compact Kaiser-windowed FIR anti-aliasing kernel for polyphase oversampling.

    49 taps at 4x (vs scipy's default 81) gives ~65-89 dB 3rd-harmonic alias
    rejection and <0.15 dB droop at 16 kHz while cutting FIR work by ~40%.
    """
    half = 6 * factor
    kernel = firwin(2 * half + 1, 0.95 / factor, window=("kaiser", 6.0)).astype(np.float32)
    kernel.setflags(write=False)
    return kernel


def oversampled(fn, buffer: np.ndarray, factor: int = 4) -> np.ndarray:
    """run a nonlinear shaper at `factor`x rate to suppress aliasing."""
    kernel = _oversample_kernel(factor)
    up = resample_poly(buffer, factor, 1, axis=0, window=kernel)
    shaped = fn(up)
    down = resample_poly(shaped, 1, factor, axis=0, window=kernel)
    n = buffer.shape[0]
    if down.shape[0] >= n:
        return down[:n].astype(np.float32)
    pad = ((0, n - down.shape[0]),) + ((0, 0),) * (buffer.ndim - 1)
    return np.pad(down, pad).astype(np.float32)


def match_rms(processed: np.ndarray, reference: np.ndarray, limit: float = 0.98) -> np.ndarray:
    """scale processed audio so its RMS matches the reference, peak-guarded."""
    ref_rms = float(np.sqrt(np.mean(np.square(reference), dtype=np.float64)))
    out_rms = float(np.sqrt(np.mean(np.square(processed), dtype=np.float64)))
    if out_rms <= 1e-9 or ref_rms <= 1e-9:
        return processed.astype(np.float32)
    scaled = processed * np.float32(ref_rms / out_rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > limit:
        scaled *= np.float32(limit / peak)
    return scaled.astype(np.float32)


def per_channel(fn, buffer: np.ndarray) -> np.ndarray:
    """apply a mono function per channel, preserving dimensionality."""
    if buffer.ndim == 1:
        return fn(buffer, 0).astype(np.float32)
    out = np.empty_like(buffer, dtype=np.float32)
    for ch in range(buffer.shape[1]):
        out[:, ch] = fn(np.ascontiguousarray(buffer[:, ch]), ch)
    return out
