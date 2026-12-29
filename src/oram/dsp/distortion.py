"""oram.dsp.distortion — oversampled waveshaping saturation.

characters:
- 'soft' -> symmetric tanh, tube-ish compression
- 'warm' -> asymmetric bias adds even harmonics
- 'fuzz' -> hard-driven fold-back edge

the shaper runs at 4x rate to keep harmonics from aliasing back down,
and the output is RMS-matched to the input so drive changes color, not
loudness.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from oram.dsp.safety import sanitize_signal
from oram.dsp.util import linear_mix, match_rms, oversampled

_CHARACTERS = ("soft", "warm", "fuzz")


def _dc_block(signal: np.ndarray, sample_rate: int, cutoff_hz: float = 10.0, *, loop: bool = True) -> np.ndarray:
    """1st-order ~10 Hz DC blocker: circular for loops, causal non-wrapping for one-shots."""
    n = signal.shape[0]
    if n == 0 or sample_rate <= 0:
        return signal
    r = math.exp(-2.0 * math.pi * cutoff_hz / sample_rate)
    r = min(max(r, 0.0), 1.0 - 1e-6)
    g = 0.5 * (1.0 + r)
    b = np.array([g, -g], dtype=np.float64)
    a = np.array([1.0, -r], dtype=np.float64)
    if not loop:
        return lfilter(b, a, signal.astype(np.float64, copy=False), axis=0).astype(np.float32)
    prime = min(int(math.ceil(-10.0 / math.log(max(1e-9, r)))), sample_rate * 2)
    pad_spec = ((prime, 0),) + ((0, 0),) * (signal.ndim - 1)
    padded = np.pad(signal, pad_spec, mode="wrap")
    return lfilter(b, a, padded, axis=0)[prime:].astype(np.float32)


def distortion(
    buffer: np.ndarray,
    drive: float = 4.0,
    character: str = "soft",
    tone_hz: float | None = None,
    wet: float = 1.0,
    sample_rate: int = 44100,
    *,
    loop: bool = True,
) -> np.ndarray:
    """drive the signal into a nonlinear shaper.

    drive: 1–20
    character: soft / warm / fuzz
    tone_hz: optional post-shaper lowpass
    """
    dry = sanitize_signal(buffer)
    if dry.shape[0] == 0 or wet <= 0.0:
        return dry.copy()

    drive = float(np.clip(drive, 1.0, 20.0))
    if character not in _CHARACTERS:
        character = "soft"

    def _shape(x: np.ndarray) -> np.ndarray:
        if character == "warm":
            biased = x * drive + 0.12 * np.square(np.tanh(x * drive))
            shaped = np.tanh(biased)
        elif character == "fuzz":
            hot = x * drive * 1.6
            shaped = np.tanh(hot) + 0.15 * np.sin(2.5 * np.clip(hot, -np.pi, np.pi))
        else:
            shaped = np.tanh(x * drive)
        return shaped.astype(np.float32)

    shaped = oversampled(_shape, dry, factor=4)
    if character == "warm":
        shaped = _dc_block(shaped, sample_rate, cutoff_hz=10.0, loop=loop)

    if tone_hz is not None and tone_hz > 0:
        from oram.dsp.filter import lowpass

        shaped = lowpass(shaped, cutoff_hz=float(tone_hz), sample_rate=sample_rate, loop=loop)

    shaped = match_rms(shaped, dry)
    return sanitize_signal(linear_mix(dry, shaped, wet))
