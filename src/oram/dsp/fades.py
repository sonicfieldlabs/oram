"""oram.dsp.fades — fade in/out and trim operations."""

from __future__ import annotations

import math

import numpy as np

from oram.dsp.safety import sanitize_signal


def _finite_copy(buffer: np.ndarray) -> np.ndarray:
    if buffer.size > 0 and not np.isfinite(buffer).all():
        return sanitize_signal(buffer, peak=0)
    return buffer.copy()


def _smooth_curve(length: int, reverse: bool = False) -> np.ndarray:
    """Equal-slope curve for less zipper noise than a linear ramp."""
    fade = np.linspace(0.0, 1.0, length, dtype=np.float32)
    fade = fade * fade * (3.0 - 2.0 * fade)
    return fade[::-1] if reverse else fade


def fade_in(buffer: np.ndarray, duration_seconds: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
    """apply a smooth fade-in."""
    result = _finite_copy(buffer)
    if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
        return result
    fade_samples = min(int(duration_seconds * sample_rate), result.shape[0])
    if fade_samples <= 0:
        return result

    fade = _smooth_curve(fade_samples)
    if result.ndim > 1:
        fade = fade[:, np.newaxis]

    result[:fade_samples] *= fade
    return result


def fade_out(buffer: np.ndarray, duration_seconds: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
    """apply a smooth fade-out."""
    result = _finite_copy(buffer)
    if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
        return result
    fade_samples = min(int(duration_seconds * sample_rate), result.shape[0])
    if fade_samples <= 0:
        return result

    fade = _smooth_curve(fade_samples, reverse=True)
    if result.ndim > 1:
        fade = fade[:, np.newaxis]

    result[-fade_samples:] *= fade
    return result


def trim_start(buffer: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """trim silence from the beginning of a buffer."""
    clean = _finite_copy(buffer)
    if clean.ndim > 1:
        mono = np.max(np.abs(clean), axis=1)
    else:
        mono = np.abs(clean)

    # find first sample above threshold
    above = mono > threshold
    if not above.any():
        return clean

    start = max(0, int(above.argmax()) - 100)  # keep a small margin
    return clean[start:].copy()


def trim_end(buffer: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """trim silence from the end of a buffer."""
    clean = _finite_copy(buffer)
    if clean.ndim > 1:
        mono = np.max(np.abs(clean), axis=1)
    else:
        mono = np.abs(clean)

    above = mono > threshold
    if not above.any():
        return clean

    end = min(len(clean), len(clean) - int(above[::-1].argmax()) + 100)
    return clean[:end].copy()
