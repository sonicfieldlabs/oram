"""oram.dsp.filter — lowpass, highpass, and bandpass filters.

'darker' -> lowpass
'thinner' -> highpass + slight gain reduction
'bandpass 800' -> band around a center frequency, optional resonance

without q: Butterworth magnitude of the requested order, zero-phase offline.
  forward-backward filtering squares the response, so a half-order design is
  run twice: -3 dB at the cutoff and the requested roll-off (24 dB/oct for
  order 4).
with q: RBJ biquad run once, so the resonant peak is the designed Q (a
  forward-backward pass would double it in dB). the filter is primed with the
  loop's own tail, so the loop seam stays continuous and there is no
  start-up thump.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from oram.dsp.safety import sanitize_signal


def _zero_phase_channel(sos_half: np.ndarray, sos_full: np.ndarray, channel: np.ndarray) -> np.ndarray:
    """forward-backward with the half-order design; single pass of the full
    design when the signal is too short for filtfilt padding."""
    if channel.shape[0] >= max(16, sos_half.shape[0] * 9):
        try:
            return sosfiltfilt(sos_half, channel).astype(np.float32)
        except ValueError:
            pass
    return sosfilt(sos_full, channel).astype(np.float32)


def _looped_channel(sos: np.ndarray, channel: np.ndarray, prime: int) -> np.ndarray:
    """single causal pass, primed with the end of the loop.

    running the filter over the loop's tail first puts it in the state it
    would have after the previous loop pass, so sample 0 continues sample -1.
    """
    prime = min(prime, channel.shape[0])
    if prime <= 0:
        return sosfilt(sos, channel).astype(np.float32)
    primed = np.concatenate((channel[-prime:], channel))
    return sosfilt(sos, primed)[prime:].astype(np.float32)


def _apply_per_channel(buffer: np.ndarray, fn, gain: float = 1.0) -> np.ndarray:
    if buffer.ndim == 1:
        return sanitize_signal(fn(buffer) * gain, peak=1.0)
    result = np.zeros_like(buffer)
    for ch in range(buffer.shape[1]):
        result[:, ch] = (fn(buffer[:, ch]) * gain).astype(np.float32)
    return sanitize_signal(result, peak=1.0)


def _forward_backward_cutoff(cutoff_norm: float, half_order: int, btype: str) -> float:
    """design cutoff for a half-order filter run forward and backward.

    each pass is -3 dB at its own cutoff, so two passes would be -6 dB. move
    the design cutoff (in the bilinear-prewarped domain) so the combined
    response is -3 dB at the requested frequency.
    """
    omega = np.tan(np.pi * cutoff_norm / 2.0)
    k = (np.sqrt(2.0) - 1.0) ** (1.0 / (2.0 * half_order))
    omega = omega / k if btype == "low" else omega * k
    return float(np.clip(2.0 * np.arctan(omega) / np.pi, 0.001, 0.99))


def _apply_butterworth(buffer: np.ndarray, order: int, cutoff_norm: float, btype: str,
                       gain: float = 1.0) -> np.ndarray:
    half_order = max(1, order // 2)
    half = butter(half_order, _forward_backward_cutoff(cutoff_norm, half_order, btype), btype=btype,
                  output="sos")
    full = butter(max(1, order), cutoff_norm, btype=btype, output="sos")
    return _apply_per_channel(buffer, lambda ch: _zero_phase_channel(half, full, ch), gain)


def _apply_resonant(buffer: np.ndarray, sos: np.ndarray, freq_hz: float, q: float, sample_rate: int,
                    gain: float = 1.0) -> np.ndarray:
    # long enough for the resonance to ring out (~ 8 time constants of Q/(pi f))
    ring = int(8 * max(q, 0.5) * sample_rate / (np.pi * max(freq_hz, 10.0)))
    prime = int(min(max(ring, 2048), sample_rate * 2))
    return _apply_per_channel(buffer, lambda ch: _looped_channel(sos, ch, prime), gain)


def _rbj_sos(kind: str, freq_hz: float, q: float, sample_rate: int) -> np.ndarray:
    """RBJ audio-EQ-cookbook biquad as one SOS section."""
    q = float(np.clip(q, 0.1, 12.0))
    w0 = 2.0 * np.pi * float(np.clip(freq_hz, 10.0, sample_rate * 0.49)) / sample_rate
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    if kind == "low":
        b0 = (1 - cos_w0) / 2
        b1 = 1 - cos_w0
        b2 = (1 - cos_w0) / 2
    elif kind == "high":
        b0 = (1 + cos_w0) / 2
        b1 = -(1 + cos_w0)
        b2 = (1 + cos_w0) / 2
    else:  # bandpass, constant 0 dB peak gain
        b0 = alpha
        b1 = 0.0
        b2 = -alpha

    a0 = 1 + alpha
    a1 = -2 * cos_w0
    a2 = 1 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def lowpass(
    buffer: np.ndarray,
    cutoff_hz: float = 2000.0,
    sample_rate: int = 44100,
    order: int = 4,
    q: float | None = None,
) -> np.ndarray:
    """apply a lowpass filter. makes things 'darker'.

    pass q for a resonant biquad instead of the flat Butterworth.
    """
    if q is not None:
        return _apply_resonant(buffer, _rbj_sos("low", cutoff_hz, q, sample_rate), cutoff_hz, q, sample_rate)

    nyquist = sample_rate / 2
    cutoff_norm = max(0.001, min(cutoff_hz / nyquist, 0.99))
    return _apply_butterworth(buffer, order, cutoff_norm, "low")


def highpass(
    buffer: np.ndarray,
    cutoff_hz: float = 4000.0,
    sample_rate: int = 44100,
    order: int = 4,
    gain_reduction: float = 0.85,
    q: float | None = None,
) -> np.ndarray:
    """apply a highpass filter. makes things 'thinner'."""
    if q is not None:
        return _apply_resonant(buffer, _rbj_sos("high", cutoff_hz, q, sample_rate), cutoff_hz, q, sample_rate,
                               gain_reduction)

    nyquist = sample_rate / 2
    cutoff_norm = max(0.001, min(cutoff_hz / nyquist, 0.99))
    return _apply_butterworth(buffer, order, cutoff_norm, "high", gain_reduction)


def bandpass(
    buffer: np.ndarray,
    center_hz: float = 800.0,
    q: float = 1.2,
    sample_rate: int = 44100,
) -> np.ndarray:
    """isolate a band around center_hz; higher q = narrower and more vocal."""
    return _apply_resonant(buffer, _rbj_sos("band", center_hz, q, sample_rate), center_hz, q, sample_rate)
