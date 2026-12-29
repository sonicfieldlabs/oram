"""Offline generation gain, timing and splice policies."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from oram.audio.resample import ensure_stereo_float32
from oram.dsp.safety import repair_loop_seam_inplace, smoothstep


@lru_cache(maxsize=1)
def _oversampled_peak_l1_bound() -> float:
    """Exact max polyphase branch L1 norm for scipy.signal.resample_poly(..., 4, 1)."""
    from scipy.signal import firwin

    up = 4
    half_len = 10 * up
    h = firwin(2 * half_len + 1, 1.0 / up, window=("kaiser", 5.0)) * up
    return max(float(np.sum(np.abs(h[p::up]))) for p in range(up)) + 1e-6


def oversampled_peak(audio):
    """Fourfold polyphase estimate with exact L1-bound chunk pruning."""
    from scipy.signal import resample_poly

    n = len(audio)
    if n == 0:
        return 0.0
    bound = _oversampled_peak_l1_bound()
    chunk_size = 4096
    chunks: list[tuple[float, int, int, int]] = []
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        lo = max(0, start - 16)
        window = audio[lo : stop + 16]
        chunk_max = max(float(window.max()), -float(window.min()))
        chunks.append((chunk_max, start, stop, lo))

    # Process loudest chunks first so running_peak reaches the global peak
    # immediately and skips all chunks guaranteed unable to exceed it.
    chunks.sort(key=lambda item: item[0], reverse=True)
    peak = 0.0
    for chunk_max, start, stop, lo in chunks:
        if chunk_max * bound <= peak:
            break
        samples = resample_poly(audio[lo : stop + 16], 4, 1, axis=0)
        core = samples[4 * (start - lo) : 4 * (stop - lo)]
        peak = max(peak, float(core.max()), -float(core.min()))
    return peak


def splice_render(source, render, rate, mode, ranges=(), continuation_format="full"):
    """Apply a full-timeline edit. Both inputs are already at the session rate."""
    if not len(source) or not np.isfinite(render).all():
        raise ValueError("invalid edit audio")
    fade = max(2, round(rate * 0.004))
    if mode == "continue":
        if continuation_format not in {"full", "extension"}:
            raise ValueError("unknown continuation format")
        tail_raw = render[len(source) :] if continuation_format == "full" else render
        if not len(tail_raw):
            raise ValueError("continuation returned no new audio")
        tail = np.clip(tail_raw, -0.98, 0.98).astype(source.dtype, copy=False)
        count = min(len(tail), fade)
        if continuation_format == "full":
            # Keep every existing source frame bit-for-bit identical; resolve any
            # boundary discrepancy exclusively inside the appended tail[:count]
            # without a flat DC hold or overshoot past the endpoint envelope.
            prev_render = np.clip(render[len(source) - 1], -0.98, 0.98).astype(
                source.dtype, copy=False
            )
            gap = source[-1] - prev_render
            if count == 1:
                weight = np.array([[0.5]], dtype=np.float32)
            else:
                weight = smoothstep(count + 1)[1:, None]
            bound = np.maximum(np.abs(source[-1]), np.abs(tail[:count]))
            tail[:count] = np.clip(
                tail[:count] + (1.0 - weight) * gap,
                -bound,
                bound,
            ).astype(source.dtype, copy=False)
            return np.concatenate((source, tail))

        # Extension format only supplies audio after len(source): extrapolate the
        # boundary tangent (clamped to the endpoint envelope) and crossfade into tail.
        if count == 1:
            tail[:1] = 0.5 * source[-1] + 0.5 * tail[:1]
        else:
            weight = smoothstep(count)[:, None]
            slope = (source[-1] - source[-2]) if len(source) >= 2 else np.zeros_like(source[-1])
            steps = np.arange(count, dtype=np.float32)[:, None]
            extrap = source[-1] + slope * steps
            bound = np.maximum(np.abs(source[-1]), np.abs(tail[:count]))
            extrap = np.clip(extrap, -bound, bound)
            tail[:count] = ((1.0 - weight) * extrap + weight * tail[:count]).astype(
                source.dtype, copy=False
            )
        return np.concatenate((source, tail))

    if mode != "inpaint" or not ranges:
        raise ValueError("missing inpaint selection")
    merged = []
    for region in sorted(ranges, key=lambda item: item["start"]):
        start, end = (round(region[key] * rate) for key in ("start", "end"))
        if not 0 <= start < end <= min(len(source), len(render)):
            raise ValueError("inpaint output does not cover requested region")
        if merged and start <= merged[-1][1]:
            start, previous = merged.pop()
            end = max(previous, end)
        merged.append((start, end))
    out = source.copy()
    for start, end in merged:
        dest = out[start:end]
        new = np.clip(render[start:end], -0.98, 0.98)
        # Ramp only inside the edit. A single-frame edit keeps half
        # of the new sample instead of being faded away at both ends.
        count = min(fade, (len(dest) + 1) // 2)
        weights = smoothstep(count + 1)[1:, None] if count > 1 else np.array([[0.5]], "f")
        if start:
            new[:count] = dest[:count] + weights * (new[:count] - dest[:count])
        if end < len(source) and (count > 1 or len(dest) > 1 or not start):
            new[-count:] = dest[-count:] + weights[::-1] * (new[-count:] - dest[-count:])
        dest[:] = new
    return out


class AudioNormalizer:
    """normalize all engine outputs before inserting into ORAM timeline."""

    def __init__(
        self,
        target_sr: int = 44100,
        target_lufs: float = -14.0,
        fade_ms: float = 10.0,
        trim_threshold: float = 0.005,
        trim_enabled: bool = True,
    ):
        self._target_sr = target_sr
        self._target_lufs = target_lufs
        self._fade_ms = fade_ms
        self._trim_threshold = trim_threshold
        self._trim_enabled = trim_enabled

    def normalize(
        self,
        audio: np.ndarray,
        source_sr: int,
        target_sr: int | None = None,
        *,
        policy: str = "preview",
        integrated: bool = True,
        measurements: dict | None = None,
    ) -> np.ndarray:
        """Keep the timeline intact except for disposable previews."""
        target = target_sr or self._target_sr
        if policy not in {"preview", "raw", "loop", "one_shot"} or min(source_sr, target) <= 0:
            raise ValueError("invalid normalization policy or rate")
        audio = ensure_stereo_float32(np.asarray(audio), source_sr, target, normalize_peak=False)
        if not np.isfinite(audio).all():
            raise ValueError("non-finite generated audio")
        if not len(audio) or policy == "raw":
            return audio
        if policy == "preview":
            if self._trim_enabled:
                audio = self._trim_silence(audio)
            audio = self._apply_fades(audio, target)
        elif policy == "loop":
            repair_loop_seam_inplace(audio, target)
        method = "rms"
        power = np.einsum("ij,ij->", audio, audio, dtype=np.float64)
        rms = np.sqrt(power / audio.size)
        db = 20 * np.log10(max(1e-10, rms))
        if integrated and len(audio) >= 0.4 * target and target >= 8000:
            import pyloudnorm

            level = pyloudnorm.Meter(target).integrated_loudness(audio)
            if np.isfinite(level):
                db = level
                method = "integrated_lufs"
        peak = oversampled_peak(audio)
        gain = min(10.0, 10 ** ((self._target_lufs - db) / 20), 0.95 / max(peak, 1e-10)) if rms > 1e-10 else 1.0
        if measurements is not None:
            measurements.update(policy=policy, method=method, gain_db=float(20 * np.log10(gain)),
                                source_rate=int(source_sr), peak_4x=float(peak * gain))
        audio *= gain
        return audio

    def _trim_silence(self, audio: np.ndarray) -> np.ndarray:
        """trim leading and trailing silence below threshold."""
        if audio.shape[0] == 0:
            return audio

        mono = np.mean(np.abs(audio), axis=1)
        above = np.where(mono > self._trim_threshold)[0]

        if len(above) == 0:
            return audio  # all silence — keep as-is

        start = max(0, above[0] - 64)    # keep tiny pre-onset padding
        end = min(len(mono), above[-1] + 1 + 64)
        return audio[start:end]

    def _apply_fades(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """apply micro fade in/out to prevent clicks."""
        if audio.shape[0] == 0:
            return audio

        fade_samples = int(self._fade_ms / 1000.0 * sample_rate)
        fade_samples = min(fade_samples, audio.shape[0] // 4)

        if fade_samples < 2:
            return audio

        result = audio.copy()

        # fade in
        fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        for ch in range(result.shape[1]):
            result[:fade_samples, ch] *= fade_in

        # fade out
        fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        for ch in range(result.shape[1]):
            result[-fade_samples:, ch] *= fade_out

        return result
