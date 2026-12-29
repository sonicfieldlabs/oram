"""oram.audio.resample — sample rate conversion and format normalization.

ensures all generated/imported audio matches the session sample rate
and is in stereo float32 format.
"""

from __future__ import annotations

import numpy as np


def ensure_stereo_float32(
    audio: np.ndarray,
    source_sr: int,
    target_sr: int,
    *,
    normalize_peak: bool = True,
    match_frames: int | None = None,
) -> np.ndarray:
    """convert audio to stereo float32 at the target sample rate.

    1. ensure float32
    2. ensure stereo (mono -> dual-mono)
    3. resample if source_sr != target_sr
    4. conservative normalization
    """
    # 1. ensure float32 and finite samples before any filtering/resampling
    audio = audio.astype(np.float32, copy=True)

    if audio.size == 0:
        if audio.ndim == 1:
            return np.zeros((0, 2), dtype=np.float32)
        channels = audio.shape[1] if audio.ndim == 2 and audio.shape[1] > 0 else 2
        channels = 2 if channels != 2 else channels
        return np.zeros((0, channels), dtype=np.float32)

    if not np.isfinite(audio).all():
        np.nan_to_num(audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # 2. ensure stereo
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
    elif audio.ndim == 2 and audio.shape[1] == 1:
        audio = np.column_stack([audio[:, 0], audio[:, 0]])
    elif audio.ndim == 2 and audio.shape[1] > 2:
        audio = audio[:, :2]
    elif audio.ndim != 2:
        raise ValueError("audio must be 1D mono or 2D channel-major samples")

    # 3. resample if needed
    if source_sr != target_sr and source_sr > 0 and target_sr > 0:
        audio = _resample(audio, source_sr, target_sr, match_frames=match_frames)
        if not np.isfinite(audio).all():
            np.nan_to_num(audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # 4. normalize if too hot (prevent dominating the mix)
    if normalize_peak:
        peak = float(np.max(np.abs(audio)))
        if peak > 0.95:
            audio = audio * np.float32(0.9 / peak)

    return audio


def _resample(audio: np.ndarray, source_sr: int, target_sr: int, *, match_frames: int | None = None) -> np.ndarray:
    """resample stereo audio with polyphase filtering.

    resample_poly avoids the edge ringing of FFT resampling and handles
    the common 44.1k<->48k conversions exactly.
    """
    from fractions import Fraction

    from scipy.signal import resample_poly

    # The shortest non-empty capture must survive a downsample.
    new_length = max(1, audio.shape[0] * target_sr // source_sr)
    # The provider rounds duration to a whole frame on its own clock.
    # Recover the exact session boundary only for a matching render. Never
    # extend a truncated response to make it cover an inpaint selection.
    if match_frames and round(match_frames * source_sr / target_sr) == len(audio):
        new_length = match_frames

    fraction = Fraction(target_sr, source_sr).limit_denominator(1000)
    resampled = resample_poly(audio, fraction.numerator, fraction.denominator, axis=0).astype(np.float32)
    if resampled.shape[0] > new_length:
        resampled = resampled[:new_length]
    elif resampled.shape[0] < new_length:
        pad = ((0, new_length - resampled.shape[0]),) + ((0, 0),) * (audio.ndim - 1)
        resampled = np.pad(resampled, pad, mode="edge")
    return resampled
