"""Offline procedural textures for ORAM's local mock engine."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, lfilter

_REFERENCE_RATE = 44100
_BLOCK = 65536


def _noise(samples: int, sr: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Keep the averaging window's duration and noise power across session rates."""
    size = max(1, round(width * sr / _REFERENCE_RATE))
    audio = rng.standard_normal(samples, dtype=np.float32)
    # Unlike convolve(mode="same"), this always preserves the requested length.
    uniform_filter1d(audio, size, output=audio, mode="constant")
    audio *= np.sqrt(size / width)
    return audio


class MockSoundGenerator:
    """Generates procedural synthetic textures from keyword prompts."""

    def generate(self, prompt: str, duration: float, sample_rate: int, *, seed: int | None = None) -> np.ndarray:
        """Render a texture with a private random stream per request."""
        if sample_rate <= 0 or not np.isfinite(duration) or duration < 0:
            raise ValueError("expected a positive sample rate and a finite, nonnegative duration")
        if duration == 0:
            return np.empty((0, 2), dtype=np.float32)
        samples = max(1, round(duration * sample_rate))
        prompt_lower = prompt.lower()
        rng = np.random.default_rng(seed)

        if "rain" in prompt_lower:
            audio = self._rain(samples, sample_rate, rng)
        elif "drone" in prompt_lower:
            audio = self._drone(samples, sample_rate)
        elif "room" in prompt_lower or "tone" in prompt_lower:
            audio = self._room_tone(samples, sample_rate, rng)
        elif "machine" in prompt_lower:
            audio = self._machine(samples, sample_rate, rng)
        elif "forest" in prompt_lower:
            audio = self._forest(samples, sample_rate, rng)
        else:
            audio = self._room_tone(samples, sample_rate, rng)

        return np.column_stack([audio, audio])

    def _rain(self, samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        """Sparse filtered noise impulses, roughly twenty per second."""
        audio = np.zeros(samples, dtype=np.float32)
        drops = max(1, round(samples / sr * 20))
        cutoff = min(6000, 0.4 * sr)
        b, a = butter(3, cutoff, fs=sr)
        # The fraction of white-noise power passing a fixed cutoff decreases
        # with sample rate. Normalize the filter's impulse energy once per take.
        impulse = np.zeros(round(10 * sr / cutoff))
        impulse[0] = 1
        gain = 0.015 / np.linalg.norm(lfilter(b, a, impulse))
        # Draw all events before any sample-rate-dependent noise so the
        # same seed preserves the timing when the session rate changes.
        for location, span in rng.random((drops, 2)):
            length = min(samples, max(1, round((50 + 150 * span) * sr / _REFERENCE_RATE)))
            pos = round(location * (samples - length))
            env = np.linspace(1.0, 0.0, length, dtype=np.float32)
            drop = lfilter(b, a, rng.standard_normal(length, dtype=np.float32))
            audio[pos:pos + length] += drop * env
        audio *= gain
        return audio

    def _drone(self, samples: int, sr: int) -> np.ndarray:
        """Low sine layers. Keep the oscillator phase precise on long takes."""
        audio = np.empty(samples, dtype=np.float32)
        for start in range(0, samples, _BLOCK):
            stop = min(samples, start + _BLOCK)
            phase = np.arange(start, stop, dtype=np.float64) * (2 * np.pi / sr)
            tone = 0.2 * np.sin(55 * phase) + 0.08 * np.sin(82.5 * phase) + 0.05 * np.sin(110 * phase)
            audio[start:stop] = tone * (0.2 + 0.2 * np.sin(0.1 * phase))
        return audio

    def _room_tone(self, samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        """Low-level colored noise."""
        return _noise(samples, sr, 32, rng) * 0.08

    def _machine(self, samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        """Four mechanical pulses per second over a filtered noise floor."""
        audio = _noise(samples, sr, 16, rng)
        audio *= 0.009
        for start in range(0, samples, _BLOCK):
            stop = min(samples, start + _BLOCK)
            phase = np.arange(start, stop, dtype=np.float64) * (2 * np.pi / sr)
            # An even power of a 4 Hz sine gives eight unipolar pulses.
            # Use a 4 Hz envelope on an audible, zero-centred carrier.
            envelope = (0.5 - 0.5 * np.cos(4 * phase)) ** 4
            audio[start:stop] += 0.045 * envelope * np.sin(120 * phase)
        return audio

    def _forest(self, samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        """Noise bed with sparse, tapered chirp-like particles."""
        events = rng.random((int(samples / sr * 3), 3))
        bed = _noise(samples, sr, 64, rng) * 0.01
        for location, span, pitch in events:
            length = min(samples, max(1, round((500 + 1500 * span) * sr / _REFERENCE_RATE)))
            pos = round(location * (samples - length))
            t = np.arange(length) / sr
            high = min(6000, sr * 0.44)
            low = min(2000, high * 0.5)
            freq = low + (high - low) * pitch
            sweep = min(2000, (0.45 * sr - freq) * sr / length)
            chirp = np.sin(2 * np.pi * (freq + 0.5 * sweep * t) * t)
            env = np.exp(-t * 15)
            fade = min(length // 2, max(2, round(sr * 0.002)))
            if fade:
                ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
                env[:fade] *= ramp
                env[-fade:] *= ramp[::-1]
            bed[pos:pos + length] += 0.015 * chirp * env
        return bed
