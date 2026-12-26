"""oram.dsp.stutter — slice-repeat glitching.

the buffer is cut into a slice grid; some slices grab the material of the
slice before them and repeat it with micro-fades.  loop length never
changes — the glitch stays in time.
"""

from __future__ import annotations

import numpy as np

from oram.dsp.safety import sanitize_signal, smoothstep


def stutter(
    buffer: np.ndarray,
    slice_ms: float | None = None,
    repeats: int = 4,
    prob: float = 0.5,
    sample_rate: int = 44100,
    seed: int | None = None,
) -> np.ndarray:
    """repeat slices of the buffer in place.

    slice_ms: slice length (default: 1/16 of the buffer, clamped 60–250 ms)
    repeats: how many grid cells a stutter occupies once triggered
    prob: chance a grid cell starts a stutter (0–1)
    """
    audio = sanitize_signal(buffer)
    n = audio.shape[0]
    if n == 0:
        return audio.copy()

    if slice_ms is None:
        slice_ms = float(np.clip((n / sample_rate) * 1000.0 / 16.0, 60.0, 250.0))
    slice_len = max(32, int(slice_ms * sample_rate / 1000.0))
    n_slices = max(1, n // slice_len)
    if n_slices < 2:
        return audio.copy()

    repeats = int(np.clip(repeats, 2, 16))
    prob = float(np.clip(prob, 0.0, 1.0))
    rng = np.random.default_rng(seed)

    out = audio.copy()
    fade_len = min(max(2, round(0.002 * sample_rate)), slice_len // 8)
    fade_in = smoothstep(fade_len)
    if audio.ndim > 1:
        fade_in = fade_in[:, np.newaxis]
    fade_out = fade_in[::-1]

    source = 0
    remaining = 0
    for dst in range(slice_len, n, slice_len):
        continuation = source + slice_len
        if not remaining and dst + slice_len <= n and rng.random() < prob:
            source = dst - slice_len
            remaining = repeats
        if remaining and dst + slice_len <= n:
            out[dst:dst + slice_len] = audio[source:source + slice_len]
            remaining -= 1
        else:
            source = dst

        # Crossfade the outgoing slice's natural continuation into the new
        # slice. This also covers the return to dry audio and partial tail.
        if continuation != source:
            count = min(fade_len, n - dst)
            seg = out[dst:dst + count]
            seg *= fade_in[:count]
            seg += audio[continuation:continuation + count] * fade_out[:count]

    return sanitize_signal(out)
