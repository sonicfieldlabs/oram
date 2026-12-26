"""oram.dsp.phaser — LFO-swept allpass ladder.

The LFO and allpass coefficients change every sample. Each stage uses a
triangular band solve to evaluate the recurrence without a Python sample loop.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.blas import dtbsv

from oram.dsp.safety import sanitize_signal
from oram.dsp.util import equal_power_mix, per_channel

_BLOCK = 32768  # bound scratch storage independently of take length


def phaser(
    buffer: np.ndarray,
    rate_hz: float = 0.4,
    depth: float = 0.8,
    stages: int = 6,
    wet: float = 0.5,
    sample_rate: int = 44100,
) -> np.ndarray:
    """sweep allpass notches between ~200 Hz and ~2.2 kHz.

    rate_hz: sweep speed
    depth: 0–1, sweep range
    stages: allpass stage count (2–8, even)
    """
    dry = sanitize_signal(buffer)
    n = dry.shape[0]
    if n == 0 or wet <= 0.0:
        return dry.copy()

    rate_hz = float(np.clip(rate_hz, 0.05, 4.0))
    depth = float(np.clip(depth, 0.0, 1.0))
    stages = int(np.clip(stages, 2, 8))

    low_hz, high_hz = 200.0, 200.0 + 2000.0 * depth

    def _one_channel(x: np.ndarray, ch: int) -> np.ndarray:
        phase = ch * np.pi * 0.5
        last = np.zeros(stages + 1)  # previous input followed by each stage's output
        out = np.empty_like(x)
        for start in range(0, n, _BLOCK):
            stop = min(start + _BLOCK, n)
            t = np.arange(start, stop) / sample_rate
            lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * rate_hz * t + phase)
            centers = low_hz * (high_hz / low_hz) ** lfo
            tangent = np.tan(np.clip(np.pi * centers / sample_rate, 1e-4, np.pi / 2 - 1e-3))
            a = (tangent - 1.0) / (tangent + 1.0)

            # y[n] + a[n] y[n-1] = a[n] x[n] + x[n-1].
            # BLAS lower-band storage has the diagonal in row 0 and
            # the coefficient of y[n-1] in row 1, column n-1.
            band = np.ones((2, len(a)), order="F")
            band[1, :-1] = a[1:]
            seg = x[start:stop]
            for s in range(stages):
                rhs = a * seg
                rhs[1:] += seg[:-1]
                rhs[0] += last[s] - a[0] * last[s + 1]
                last[s] = seg[-1]
                seg = dtbsv(1, band, rhs, lower=1, diag=1, overwrite_x=1)
            last[-1] = seg[-1]
            out[start:stop] = seg
        return out

    swept = per_channel(_one_channel, dry)
    wet_sig = ((dry + swept) * 0.5).astype(np.float32)
    return sanitize_signal(equal_power_mix(dry, wet_sig, wet))
