"""oram.dsp.delay — damped feedback delay with loop-aware tail.

poetic mappings:
- 'echo it'            -> defaults
- 'ping pong delay'    -> pingpong=True
- 'long delay'         -> time_ms up, feedback up
"""

from __future__ import annotations

import numpy as np

from oram.dsp.safety import sanitize_signal
from oram.dsp.util import equal_power_mix, feedback_comb, wrap_tail_into_loop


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
    tail: 'wrap' folds repeats past the loop end back into the loop start
    """
    dry = sanitize_signal(buffer)
    if dry.shape[0] == 0 or wet <= 0.0:
        return dry.copy()

    time_ms = float(np.clip(time_ms, 20.0, 2000.0))
    feedback = float(np.clip(feedback, 0.0, 0.95))
    delay_samples = max(1, int(time_ms * sample_rate / 1000.0))

    # render enough tail for the echoes to fall below -60 dB
    if feedback > 0.0:
        repeats_to_silence = int(np.ceil(-3.0 / np.log10(max(feedback, 0.05))))
    else:
        repeats_to_silence = 1
    tail_samples = min(delay_samples * (repeats_to_silence + 1), sample_rate * 8)

    padded_len = dry.shape[0] + tail_samples
    x = np.zeros((padded_len,) + dry.shape[1:], dtype=np.float32)
    x[delay_samples:delay_samples + len(dry)] = dry[:padded_len - delay_samples]
    if dry.ndim == 2 and pingpong and dry.shape[1] == 2:
        mono = np.mean(x, axis=1)
        # Feed each damped repeat into the opposite channel.
        from scipy.signal import lfilter
        echoed = np.zeros_like(x)
        echoed[:, 0] = mono
        for start in range(delay_samples, padded_len, delay_samples):
            end = min(start + delay_samples, padded_len)
            prior = echoed[start - delay_samples:end - delay_samples, ::-1]
            if start == delay_samples:
                memory = np.zeros((1, 2))
            prior, memory = lfilter([1 - damp], [1, -damp], prior, axis=0, zi=memory)
            echoed[start:end] += prior * feedback
    elif x.ndim == 1:
        echoed = feedback_comb(x, delay_samples, feedback, damp)
    else:
        echoed = np.column_stack([feedback_comb(x[:, ch], delay_samples, feedback, damp)
                                  for ch in range(x.shape[1])])
    wet_body, wet_tail = echoed[:len(dry)], echoed[len(dry):]

    if tail == "extend":
        pad = ((0, wet_tail.shape[0]),) + ((0, 0),) * (dry.ndim - 1)
        dry_ext = np.pad(dry, pad)
        wet_sig = np.concatenate([wet_body, wet_tail], axis=0)
        return sanitize_signal(equal_power_mix(dry_ext, wet_sig, wet))
    if tail == "wrap":
        wet_body = wrap_tail_into_loop(wet_body, wet_tail)

    return sanitize_signal(equal_power_mix(dry, wet_body, wet))
