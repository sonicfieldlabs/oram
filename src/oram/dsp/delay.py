"""oram.dsp.delay — damped feedback delay with loop-aware tail.

poetic mappings:
- 'echo it'            -> defaults
- 'ping pong delay'    -> pingpong=True
- 'long delay'         -> time_ms up, feedback up
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from oram.dsp.safety import sanitize_signal, smoothstep
from oram.dsp.util import equal_power_mix, feedback_comb
from oram.ears.analyzer import analysis_mono


def delay(
    buffer: np.ndarray,
    time_ms: float = 350.0,
    feedback: float = 0.45,
    wet: float = 0.35,
    damp: float = 0.35,
    pingpong: bool = False,
    sample_rate: int = 44100,
    tail: str = "wrap",
) -> np.ndarray:
    """feedback echo.  each repeat passes a one-pole damping filter so the
    tail darkens naturally instead of ringing.

    time_ms: delay time (20–2000 ms)
    feedback: repeat amount (0–0.95)
    wet: equal-power wet mix
    pingpong: alternate repeats left/right
    tail: 'wrap' folds repeats into the loop, 'extend' keeps the tail,
          'cut' stops at the last dry sample
    """
    dry = sanitize_signal(buffer)
    if dry.shape[0] == 0 or wet <= 0.0:
        return dry.copy()

    time_ms = float(np.clip(time_ms, 20.0, 2000.0))
    feedback = float(np.clip(feedback, 0.0, 0.95))
    damp = float(np.clip(damp, 0.0, 0.99))
    delay_samples = max(1, round(time_ms * sample_rate / 1000.0))

    # Include the first echo plus feedback repeats down to -60 dB.
    repeats = int(np.ceil(-3.0 / np.log10(feedback))) if feedback > 0 else 0
    decay_samples = delay_samples * (1 + repeats)
    tail_samples = 0 if tail == "cut" else min(decay_samples, sample_rate * 8)

    padded_len = dry.shape[0] + tail_samples
    echoed = np.zeros((padded_len,) + dry.shape[1:], dtype=np.float32)
    first_echo = echoed[delay_samples:delay_samples + len(dry)]
    if dry.ndim == 2 and pingpong and dry.shape[1] == 2:
        # Use the same cancellation fallback as listening analysis so
        # anti-phase stereo hits do not disappear from a fully wet echo.
        mono, _ = analysis_mono(dry)
        first_echo[:, 0] = mono[:len(first_echo)]
        # Feed each damped repeat into the opposite channel.
        if feedback:
            memory = np.zeros((1, 2))
            for start in range(2 * delay_samples, padded_len, delay_samples):
                end = min(start + delay_samples, padded_len)
                prior = echoed[start - delay_samples:end - delay_samples, ::-1]
                prior, memory = lfilter([1 - damp], [1, -damp], prior, axis=0, zi=memory)
                echoed[start:end] += prior * feedback
    else:
        first_echo[:] = dry[:len(first_echo)]
        if feedback:
            for channel in echoed.reshape(padded_len, -1).T:
                channel[:] = feedback_comb(channel, delay_samples, feedback, damp)

    # A long, high-feedback echo can still be loud at the eight-second cap.
    if 0 < tail_samples < decay_samples:
        fade = smoothstep(min(tail_samples, max(2, round(sample_rate * 0.01))))[::-1]
        echoed[-len(fade):] *= fade if dry.ndim == 1 else fade[:, None]

    return sanitize_signal(equal_power_mix(dry, echoed, wet, tail=tail))
