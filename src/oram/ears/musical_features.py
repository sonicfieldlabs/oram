"""oram.ears.musical_features — concrete musical data extraction.

the current listening system describes sounds with adjectives.
this module extracts measurable musical parameters:
pitch, tempo, harmonics, spectral shape, rhythmic pattern, key.

these become hard constraints for generation — tight input, open output.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ── constants ──────────────────────────────────────────────────────────

_NOTE_NAMES: list[str] = [
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B",
]

SPECTRAL_BAND_NAMES: list[str] = [
    "sub-bass", "bass", "low-mid", "mid",
    "upper-mid", "presence", "brilliance", "air",
]

_SPECTRAL_BAND_EDGES: list[tuple[float, float]] = [
    (20, 100), (100, 300), (300, 800), (800, 2000),
    (2000, 4000), (4000, 8000), (8000, 14000), (14000, 20000),
]

# Krumhansl-Schmuckler key profiles (starting from C)
_KS_MAJOR: np.ndarray = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_KS_MINOR: np.ndarray = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


# ── helpers ────────────────────────────────────────────────────────────

def _to_mono(buffer: np.ndarray) -> np.ndarray:
    from oram.ears.analyzer import analysis_mono

    return analysis_mono(buffer)[0].astype(np.float64) if len(buffer) else np.empty(0)


def hz_to_note(hz: float) -> str:
    """convert a frequency in Hz to the nearest note name with octave.

    uses A4 = 440 Hz as reference.  returns names like 'A4', 'C#3', 'Eb5'.
    returns '' for hz <= 0.
    """
    if hz <= 0:
        return ""
    semitones_from_a4 = 12.0 * np.log2(hz / 440.0)
    midi_number = round(semitones_from_a4) + 69
    note_index = midi_number % 12
    octave = (midi_number // 12) - 1
    return f"{_NOTE_NAMES[note_index]}{octave}"


def _spectral_flux_envelope(
    mono: np.ndarray,
    sample_rate: int,
    frame_size: int = 1024,
    hop: int = 512,
) -> np.ndarray:
    """compute half-wave rectified spectral flux onset strength envelope.

    returns an array of flux values, one per frame.
    """
    length = len(mono)
    num_frames = max(1, 1 + (length - frame_size) // hop)
    if num_frames < 2:
        return np.array([], dtype=np.float64)

    frames = np.lib.stride_tricks.sliding_window_view(mono, frame_size)[::hop]
    window = np.hanning(frame_size)
    flux_values = []
    for i in range(0, len(frames) - 1, 128):
        power = np.abs(np.fft.rfft(frames[i:i + 129] * window, axis=1))
        flux_values.extend(np.maximum(0, np.diff(power, axis=0)).sum(axis=1))
    return np.array(flux_values, dtype=np.float64)


def _detect_onsets(
    mono: np.ndarray,
    sample_rate: int,
    frame_size: int = 1024,
    hop: int = 512,
) -> np.ndarray:
    """detect onset times in seconds via spectral flux peak-picking."""
    flux = _spectral_flux_envelope(mono, sample_rate, frame_size, hop)
    if len(flux) == 0:
        return np.array([], dtype=np.float64)

    threshold = np.mean(flux) + 1.5 * np.std(flux)
    onset_frames = np.where(flux > threshold)[0]
    # each flux value corresponds to frame index (i+1) since we diff
    onset_times = (onset_frames + 1) * hop / sample_rate
    return onset_times


# ── pitch detection ───────────────────────────────────────────────────

def detect_pitch(
    mono: np.ndarray, sample_rate: int
) -> tuple[float, str, float]:
    """Find the earliest convincing period, including a fractional lag.

    An integer multiple can align more precisely with the sample grid
    than the first period. Refine *all* peaks before comparing strengths.
    """
    unknown = (0.0, "", 0.0)
    if len(mono) < 256 or sample_rate <= 0:
        return unknown
    # Use the strongest two-second window for a single representative
    # note. Bound the FFT even for long field recordings.
    if len(mono) > 2 * sample_rate:
        width = 2 * sample_rate
        step = max(1, sample_rate // 2)
        energy = np.array([np.sum(np.square(mono[i:i + step], dtype=np.float64))
                           for i in range(0, len(mono), step)])
        start = min(len(mono) - width, np.argmax(np.convolve(energy, np.ones(4), "valid")) * step)
        mono = mono[start:start + width]
    sig = np.asarray(mono, dtype=np.float64)
    sig = (sig - sig.mean()) * np.hanning(len(sig))
    n = len(sig)
    lo = max(2, int(sample_rate / 4000))
    hi = min(n // 2, int(np.ceil(sample_rate / 50)))
    if hi <= lo:
        return unknown
    size = 1 << (n + hi + 1).bit_length()
    spec = np.fft.rfft(sig, size)
    corr = np.fft.irfft(spec * spec.conj(), size)[:hi + 2]
    if not np.isfinite(corr[0]) or corr[0] < 1e-12:
        return unknown
    corr /= corr[0]
    peaks = np.flatnonzero((corr[lo:hi + 1] > corr[lo - 1:hi]) &
                           (corr[lo:hi + 1] >= corr[lo + 1:hi + 2])) + lo
    if not len(peaks):
        return unknown
    left, mid, right = corr[peaks - 1], corr[peaks], corr[peaks + 1]
    offset = 0.5 * (left - right) / (left - 2 * mid + right)
    heights = mid + 0.25 * (right - left) * offset
    best = heights.max()
    if best < 0.48:
        return unknown
    i = np.flatnonzero(heights >= best * 0.975)[0]
    hz = float(sample_rate / (peaks[i] + offset[i]))
    if hz < 49.9 or hz > 4005:
        return unknown
    # A common subharmonic of two unrelated tones can look periodic.
    # Require energy at the pitch or at consecutive low harmonics.
    magnitude = np.abs(spec)
    floor = magnitude.max() * 0.08
    bins = hz * size / sample_rate
    radius = max(1, int(np.ceil(1.5 * size / n)))
    def present(k):
        centre = round(k * bins)
        return magnitude[max(1, centre - radius):centre + radius + 1].max(initial=0) >= floor
    if not (present(1) or (present(2) and present(3))):
        return unknown
    return hz, hz_to_note(hz), float(np.clip(heights[i], 0.0, 1.0))


# ── BPM estimation ───────────────────────────────────────────────────

def estimate_bpm(
    mono: np.ndarray, sample_rate: int
) -> tuple[float, float]:
    """BPM estimation via onset autocorrelation.

    computes spectral flux onset envelope, then searches its
    autocorrelation for periodicity in the 40–220 BPM range.
    returns (bpm, confidence).
    """
    hop = 512
    flux = _spectral_flux_envelope(mono, sample_rate, frame_size=1024, hop=hop)
    if len(flux) < 4:
        return (0.0, 0.0)

    # normalize flux
    flux = flux - np.mean(flux)
    std = np.std(flux)
    if std < 1e-12:
        return (0.0, 0.0)
    flux = flux / std

    # autocorrelation of onset envelope
    n = len(flux)
    fft_size = 1
    while fft_size < 2 * n:
        fft_size *= 2
    fft_flux = np.fft.rfft(flux, fft_size)
    acf = np.fft.irfft(fft_flux * np.conj(fft_flux))[:n]

    if acf[0] < 1e-12:
        return (0.0, 0.0)
    acf = acf / acf[0]

    # onset envelope frame rate
    frame_rate = sample_rate / hop  # frames per second

    # BPM range → lag range in frames
    #   BPM = 60 * frame_rate / lag  →  lag = 60 * frame_rate / BPM
    min_lag = max(1, int(60.0 * frame_rate / 220.0))
    max_lag = min(n - 1, int(60.0 * frame_rate / 40.0))

    if min_lag >= max_lag:
        return (0.0, 0.0)

    search = acf[min_lag:max_lag + 1]
    if len(search) == 0:
        return (0.0, 0.0)

    peak_idx = int(np.argmax(search))
    confidence = float(search[peak_idx])

    if confidence < 0.05:
        return (0.0, 0.0)

    lag = peak_idx + min_lag
    if lag == 0:
        return (0.0, 0.0)

    bpm = float(60.0 * frame_rate / lag)
    return (bpm, min(confidence, 1.0))


# ── harmonic extraction ──────────────────────────────────────────────

def extract_harmonics(
    mono: np.ndarray, sample_rate: int, fundamental_hz: float
) -> list[float]:
    """extract harmonic ratios relative to the fundamental.

    finds peaks in the FFT near integer multiples of fundamental_hz
    (within ±5%).  returns at most 8 ratios.
    """
    if fundamental_hz <= 0 or len(mono) < 256:
        return []

    windowed = mono * np.hanning(len(mono))
    fft_data = np.fft.rfft(windowed)
    magnitudes = np.abs(fft_data)
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sample_rate)

    # noise floor — ignore bins below this
    noise_floor = np.mean(magnitudes) * 0.5
    nyquist = sample_rate / 2.0

    ratios: list[float] = []
    for harmonic_num in range(1, 17):  # search up to 16th partial
        target_hz = fundamental_hz * harmonic_num
        if target_hz > nyquist:
            break

        # ±5% search window
        lo = target_hz * 0.95
        hi = target_hz * 1.05
        mask = (freqs >= lo) & (freqs <= hi)

        if not np.any(mask):
            continue

        region = magnitudes[mask]
        peak_mag = float(np.max(region))

        if peak_mag > noise_floor:
            # find exact peak frequency
            region_freqs = freqs[mask]
            peak_freq = float(region_freqs[np.argmax(region)])
            ratio = peak_freq / fundamental_hz
            ratios.append(round(ratio, 2))

        if len(ratios) >= 8:
            break

    return ratios


# ── spectral envelope ────────────────────────────────────────────────

def spectral_envelope(
    mono: np.ndarray, sample_rate: int
) -> list[float]:
    """compute an 8-band spectral energy fingerprint.

    divides the spectrum into 8 perceptual bands and returns
    the relative energy in each.  values sum to ~1.0.
    """
    if len(mono) < 256:
        return [0.125] * 8

    windowed = mono * np.hanning(len(mono))
    fft_data = np.fft.rfft(windowed)
    power = np.abs(fft_data) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sample_rate)

    band_energies: list[float] = []
    for lo, hi in _SPECTRAL_BAND_EDGES:
        mask = (freqs >= lo) & (freqs < hi)
        band_energies.append(float(np.sum(power[mask])))

    total = sum(band_energies)
    if total < 1e-20:
        return [0.125] * 8

    return [e / total for e in band_energies]


# ── onset pattern ────────────────────────────────────────────────────

def onset_pattern(
    mono: np.ndarray, sample_rate: int, grid_steps: int = 16
) -> str:
    """quantize detected onsets to a rhythmic grid.

    divides the buffer into grid_steps equal time slots and marks
    each slot with 'x' (onset present) or '.' (silent).
    """
    if grid_steps < 1:
        return ""

    duration = len(mono) / sample_rate
    if duration < 0.01:
        return "." * grid_steps

    onset_times = _detect_onsets(mono, sample_rate)

    if len(onset_times) == 0:
        return "." * grid_steps

    slot_duration = duration / grid_steps
    grid: list[str] = []

    for step in range(grid_steps):
        slot_start = step * slot_duration
        slot_end = (step + 1) * slot_duration
        # check if any onset falls in this slot
        hit = np.any((onset_times >= slot_start) & (onset_times < slot_end))
        grid.append("x" if hit else ".")

    return "".join(grid)


# ── key estimation ───────────────────────────────────────────────────

def estimate_key(
    mono: np.ndarray, sample_rate: int
) -> tuple[str, float]:
    """key estimation via chroma vector + Krumhansl-Schmuckler profiles.

    computes a 12-bin chroma vector from the FFT and correlates it
    against all 24 major/minor key profiles.
    returns (key_name, confidence) like ('C major', 0.87).
    """
    if len(mono) < 256:
        return ("", 0.0)

    # compute chroma vector
    windowed = mono * np.hanning(len(mono))
    fft_data = np.fft.rfft(windowed)
    magnitudes = np.abs(fft_data)
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sample_rate)

    chroma = np.zeros(12, dtype=np.float64)

    # accumulate energy into chroma bins
    # only use frequencies between ~32 Hz (C1) and ~4200 Hz (C8)
    valid = (freqs >= 32.0) & (freqs <= 4200.0)
    valid_freqs = freqs[valid]
    valid_mags = magnitudes[valid]

    if len(valid_freqs) == 0 or np.sum(valid_mags) < 1e-12:
        return ("", 0.0)

    # map each frequency bin to its nearest chroma class
    # semitone = 12 * log2(f / C0), C0 ≈ 16.35 Hz
    semitones = 12.0 * np.log2(valid_freqs / 16.3516)
    chroma_indices = np.round(semitones).astype(int) % 12

    for i in range(12):
        mask = chroma_indices == i
        chroma[i] = float(np.sum(valid_mags[mask] ** 2))

    total_chroma = np.sum(chroma)
    if total_chroma < 1e-20:
        return ("", 0.0)
    chroma = chroma / total_chroma

    # correlate with all 24 key profiles
    best_corr = -2.0
    best_key = ""

    for shift in range(12):
        rotated_major = np.roll(_KS_MAJOR, shift)
        rotated_minor = np.roll(_KS_MINOR, shift)

        corr_major = float(np.corrcoef(chroma, rotated_major)[0, 1])
        corr_minor = float(np.corrcoef(chroma, rotated_minor)[0, 1])

        root_name = _NOTE_NAMES[shift]

        if corr_major > best_corr:
            best_corr = corr_major
            best_key = f"{root_name} major"
        if corr_minor > best_corr:
            best_corr = corr_minor
            best_key = f"{root_name} minor"

    # map correlation (-1..1) → confidence (0..1)
    confidence = float(np.clip((best_corr + 1.0) / 2.0, 0.0, 1.0))

    return (best_key, confidence)


# ── combined extraction ──────────────────────────────────────────────

@dataclass
class MusicalFeatures:
    """all measurable musical parameters for an audio buffer."""

    pitch_hz: float = 0.0
    pitch_note: str = ""
    pitch_confidence: float = 0.0
    bpm: float = 0.0
    bpm_confidence: float = 0.0
    harmonic_ratios: list[float] = field(default_factory=list)
    spectral_shape: list[float] = field(default_factory=list)
    onset_grid: str = ""
    key_estimate: str = ""
    key_confidence: float = 0.0


def extract_musical_features(
    buffer: np.ndarray, sample_rate: int
) -> MusicalFeatures:
    """extract all musical features from an audio buffer."""
    if buffer.size == 0:
        return MusicalFeatures()

    mono = _to_mono(buffer)

    features = MusicalFeatures()

    # pitch
    features.pitch_hz, features.pitch_note, features.pitch_confidence = (
        detect_pitch(mono, sample_rate)
    )

    # tempo
    features.bpm, features.bpm_confidence = estimate_bpm(mono, sample_rate)

    # harmonics (only if pitch was found)
    features.harmonic_ratios = extract_harmonics(
        mono, sample_rate, features.pitch_hz
    )

    # spectral shape
    features.spectral_shape = spectral_envelope(mono, sample_rate)

    # onset grid
    features.onset_grid = onset_pattern(mono, sample_rate)

    # key
    features.key_estimate, features.key_confidence = estimate_key(
        mono, sample_rate
    )

    return features
