"""Safety helpers for offline DSP output.

These helpers run outside the realtime audio callback.  They keep generated
or transformed buffers finite, stereo-compatible, and click-safer before a
worker swaps them into a live layer.
"""

from __future__ import annotations

import numpy as np


def sanitize_signal(buffer: np.ndarray, peak: float = 0.98) -> np.ndarray:
    """Return a finite float32 copy, preserving the input dimensionality."""
    arr = np.array(buffer, dtype=np.float32, copy=True, order="C")
    if arr.size == 0:
        return arr

    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if peak > 0.0:
        max_peak = max(float(arr.max()), -float(arr.min()))
        if max_peak > peak:
            arr *= peak / max_peak
    return arr


def coerce_audio_buffer(buffer: np.ndarray, *, peak: float = 0.98) -> np.ndarray:
    """Normalize a buffer to finite contiguous stereo float32 audio."""
    arr = sanitize_signal(buffer, peak=peak)

    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    elif arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("audio buffer must have at least one channel")
        if arr.shape[1] == 1:
            arr = np.column_stack([arr[:, 0], arr[:, 0]])
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
    else:
        raise ValueError("audio buffer must be 1D or 2D")

    return np.ascontiguousarray(arr)


def smoothstep(length: int) -> np.ndarray:
    """0 → 1 S-curve of *length* samples (zero slope at both ends)."""
    x = np.linspace(0.0, 1.0, length, dtype=np.float32)
    return x * x * (3.0 - 2.0 * x)


_smoothstep = smoothstep


def join_loop_seam(
    buffer: np.ndarray,
    sample_rate: int = 44100,
    blend_ms: float = 4.0,
) -> np.ndarray:
    """Make the loop boundary (last sample → first sample) continuous.

    Instead of fading both ends to silence (which dips the level at every
    loop pass and compounds with each effect), split the jump between the two
    sides with short smooth offsets: the tail bends up/down to meet the head
    halfway. A loop that is already continuous is left untouched, and the
    length never changes.
    """
    arr = coerce_audio_buffer(buffer)
    repair_loop_seam_inplace(arr, sample_rate, blend_ms)
    return arr


def repair_loop_seam_inplace(arr: np.ndarray, sample_rate: int, blend_ms: float = 4.0) -> None:
    """Repair a private, finite stereo working copy before measuring gain."""
    length = arr.shape[0]
    if length < 8 or sample_rate <= 0 or blend_ms <= 0.0:
        return
    blend = min(max(2, int(sample_rate * blend_ms / 1000.0)), length // 2)
    jump = arr[0] - arr[-1]  # per channel
    # Adjacent samples of a perfectly periodic bright tone need not
    # agree. Only correct channels with an exceptional boundary slope.
    edge = min(256, length // 2)
    neighbours = np.vstack((np.diff(arr[:edge], axis=0), np.diff(arr[-edge:], axis=0)))
    slopes = np.percentile(np.abs(neighbours), 95, axis=0)
    jump = np.where(np.abs(jump) > 1.25 * slopes, jump, 0.0)
    if not np.any(np.abs(jump) > 1e-6):
        return
    ramp = smoothstep(blend)
    # Never smear a nonzero edge into an intentionally silent lead or tail.
    # For two active edges, split the correction symmetrically.
    for channel, delta in enumerate(jump):
        if not delta:
            continue
        head, tail = arr[:blend, channel], arr[-blend:, channel]
        if not tail.any() or not head.any():
            # Measure inward from the active edge. A fixed fade can erase
            # the entire attack of an isolated impulse or a short click.
            active = head if head.any() else tail[::-1]
            extent = np.flatnonzero(np.abs(active) > abs(delta) * 0.01)[-1] + 1
            count = blend if extent == blend else (extent + 1) // 2
            if count > 1:
                active[:count] *= ramp if count == blend else smoothstep(count)
        else:
            tail += delta * 0.5 * ramp
            head -= delta * 0.5 * (1.0 - ramp)


def smooth_edges(
    buffer: np.ndarray,
    sample_rate: int = 44100,
    fade_ms: float = 4.0,
) -> np.ndarray:
    """Apply a tiny equal-slope edge fade to avoid boundary clicks."""
    arr = coerce_audio_buffer(buffer)
    if arr.shape[0] < 4 or sample_rate <= 0 or fade_ms <= 0.0:
        return arr

    fade_samples = int(sample_rate * fade_ms / 1000.0)
    fade_samples = min(max(2, fade_samples), arr.shape[0] // 2)
    if fade_samples < 2:
        return arr

    fade = _smoothstep(fade_samples)
    arr[:fade_samples] *= fade[:, np.newaxis]
    arr[-fade_samples:] *= fade[::-1, np.newaxis]
    return arr


def crossfade_from_reference(
    processed: np.ndarray,
    reference: np.ndarray,
    processed_start: int,
    reference_start: int,
    sample_rate: int = 44100,
    fade_ms: float = 8.0,
) -> np.ndarray:
    """Blend the first live samples after a swap from old audio to new audio.

    The mixer has no transition state, so the worker pre-bakes a short ramp at
    the current playhead.  The first sample remains the old layer audio and the
    following few milliseconds become the processed signal.
    """
    out = coerce_audio_buffer(processed)
    ref = coerce_audio_buffer(reference)
    if out.shape[0] == 0 or ref.shape[0] == 0 or sample_rate <= 0 or fade_ms <= 0.0:
        return out

    fade_samples = int(sample_rate * fade_ms / 1000.0)
    fade_samples = min(max(2, fade_samples), out.shape[0], ref.shape[0])
    if fade_samples < 2:
        return out

    out_indices = (np.arange(fade_samples) + int(processed_start)) % out.shape[0]
    ref_indices = (np.arange(fade_samples) + int(reference_start)) % ref.shape[0]
    fade = _smoothstep(fade_samples)[:, np.newaxis]
    out[out_indices] = ref[ref_indices] * (1.0 - fade) + out[out_indices] * fade
    return sanitize_signal(out)


def prepare_dsp_output(
    buffer: np.ndarray,
    sample_rate: int = 44100,
    fade_edges: bool = True,
) -> np.ndarray:
    """Final validation pass for buffers returned by offline effects.

    fade_edges joins the loop seam (see join_loop_seam) rather than fading
    the ends to silence; pass False for effects whose edges are the point
    (fade in/out).
    """
    arr = join_loop_seam(buffer, sample_rate=sample_rate) if fade_edges else coerce_audio_buffer(buffer)
    return sanitize_signal(arr)
