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

    return analysis_mono(buffer)[0] if len(buffer) else np.empty(0, dtype=np.float32)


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
    frame_size: int | None = None,
    hop: int = 512,
) -> np.ndarray:
    """Positive spectral changes above the stationary background."""
    # Include at least two cycles of a 50 Hz bass note. Shorter windows
    # can report the phase of a steady low note as a train of attacks.
    if frame_size is None:
        frame_size = max(1024, round(sample_rate * 0.05))
    if len(mono) < frame_size + hop:
        return np.empty(0)
    frames = np.lib.stride_tricks.sliding_window_view(mono, frame_size)[::hop]
    window = np.hanning(frame_size)
    flux = np.empty(len(frames) - 1)
    peak = 0.0
    for i in range(0, len(frames) - 1, 64):
        magnitude = np.abs(np.fft.rfft(frames[i:i + 65] * window, axis=1))
        peak = max(peak, float(magnitude.sum(axis=1).max()))
        flux[i:i + 64] = np.maximum(0, np.diff(magnitude, axis=0)).sum(axis=1)
    # Numerical ripple on sustained tones and fluctuations in continuous
    # noise should not supply a beat to a generation prompt.
    floor = max(peak * 0.08, np.median(flux) * 1.5)
    return np.maximum(0, flux - floor)


def _detect_onsets(mono, sample_rate, *, flux=None, hop=512) -> np.ndarray:
    """Pick one peak per attack, including the last complete analysis frame."""
    if flux is None:
        flux = _spectral_flux_envelope(mono, sample_rate, hop=hop)
    if not len(flux):
        return np.empty(0)
    previous, following = np.pad(flux, (1, 0))[:-1], np.pad(flux, (0, 1))[1:]
    threshold = min(np.mean(flux) + 1.5 * np.std(flux), 0.5 * flux.max())
    peaks = np.flatnonzero((flux > threshold) & (flux > previous) & (flux >= following))
    return (peaks + 1) * hop / sample_rate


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
    i = np.flatnonzero(heights >= best * 0.99)[0]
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
    mono: np.ndarray, sample_rate: int, *, flux: np.ndarray | None = None
) -> tuple[float, float]:
    """BPM estimation via onset autocorrelation with parabolic peak refinement.

    Finds local autocorrelation peaks in 40–220 BPM, refines lag positions via
    3-point parabolic interpolation, and prefers the earliest strong peak under
    a gentle musical tempo prior (75–160 BPM) to avoid half-tempo octave errors.
    """
    hop = 512
    if flux is None:
        flux = _spectral_flux_envelope(mono, sample_rate, hop=hop)
    if len(flux) < 4 or len(_detect_onsets(mono, sample_rate, flux=flux)) < 3:
        return (0.0, 0.0)

    # normalize flux
    centered = flux - np.mean(flux, dtype=np.float64)
    std = float(np.std(centered, dtype=np.float64))
    if std < 1e-12:
        return (0.0, 0.0)
    norm_flux = centered / std

    # autocorrelation of onset envelope
    n = len(norm_flux)
    fft_size = 1 << (2 * n - 1).bit_length()
    fft_flux = np.fft.rfft(norm_flux, fft_size)
    acf = np.fft.irfft(fft_flux * np.conj(fft_flux), fft_size)[:n]

    if not np.isfinite(acf[0]) or acf[0] < 1e-12:
        return (0.0, 0.0)
    acf = acf / acf[0]

    # onset envelope frame rate
    frame_rate = sample_rate / hop

    # Search local maxima in [40, 220] BPM with 1-frame margins for parabolic fit
    lo = max(2, int(np.ceil(60.0 * frame_rate / 220.0)))
    hi = min(n - 2, int(60.0 * frame_rate / 40.0))
    if hi <= lo:
        return (0.0, 0.0)

    peaks = np.flatnonzero(
        (acf[lo:hi + 1] > acf[lo - 1:hi]) & (acf[lo:hi + 1] >= acf[lo + 1:hi + 2])
    ) + lo
    if not len(peaks):
        return (0.0, 0.0)

    # 3-point parabolic interpolation around every local peak
    left = acf[peaks - 1]
    mid = acf[peaks]
    right = acf[peaks + 1]
    denom = left - 2.0 * mid + right
    curved = np.abs(denom) > 1e-12
    offset = np.where(curved, 0.5 * (left - right) / np.where(curved, denom, 1.0), 0.0)
    offset = np.clip(offset, -0.5, 0.5)
    refined_lags = peaks.astype(np.float64) + offset
    heights = mid + 0.25 * (right - left) * offset
    bpms = 60.0 * frame_rate / refined_lags

    valid = (heights >= 0.2) & (bpms >= 40.0) & (bpms <= 220.0)
    if not np.any(valid):
        return (0.0, 0.0)
    heights = heights[valid]
    bpms = bpms[valid]

    # Gentle musical tempo prior: flat 1.0 in [75, 160] BPM, slight taper outside
    prior = np.ones_like(bpms)
    low_mask = bpms < 75.0
    high_mask = bpms > 160.0
    prior[low_mask] = 0.88 + 0.12 * (bpms[low_mask] - 40.0) / 35.0
    prior[high_mask] = 0.88 + 0.12 * (220.0 - bpms[high_mask]) / 60.0

    # Earliest strong peak (peaks are already sorted by ascending lag = descending BPM)
    scores = heights * prior
    best_score = float(scores.max())
    chosen = int(np.flatnonzero(scores >= best_score * 0.80)[0])
    return (float(bpms[chosen]), float(np.clip(heights[chosen], 0.0, 1.0)))


# ── harmonic extraction ──────────────────────────────────────────────

def _spectrum(mono: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Bounded Welch/STFT magnitude spectrum with O(1) memory."""
    n = len(mono)
    mean = float(np.mean(mono, dtype=np.float64))
    if n <= 16384:
        size = 1 << (n - 1).bit_length()
        window = np.hanning(n)
        windowed = np.subtract(mono, mean, dtype=np.float64)
        windowed *= window
        magnitude = np.abs(np.fft.rfft(windowed, n=size))
        return np.fft.rfftfreq(size, 1.0 / sample_rate), magnitude

    size = 16384
    hop = size // 2
    window = np.hanning(size)
    power = np.zeros(size // 2 + 1, dtype=np.float64)
    count = 0
    frames = np.lib.stride_tricks.sliding_window_view(mono, size)[::hop]
    for i in range(0, len(frames), 16):
        batch = np.subtract(frames[i:i + 16], mean, dtype=np.float64)
        batch *= window
        spec = np.fft.rfft(batch, axis=1)
        power += np.einsum("ij,ij->j", spec.real, spec.real)
        power += np.einsum("ij,ij->j", spec.imag, spec.imag)
        count += len(batch)
    rem_start = len(frames) * hop
    if rem_start < n and n - rem_start >= 256:
        tail = np.subtract(mono[rem_start:], mean, dtype=np.float64)
        tail *= np.hanning(len(tail))
        spec = np.fft.rfft(tail, n=size)
        power += spec.real * spec.real + spec.imag * spec.imag
        count += 1
    magnitude = np.sqrt(power / max(1, count))
    return np.fft.rfftfreq(size, 1.0 / sample_rate), magnitude


def extract_harmonics(
    mono: np.ndarray, sample_rate: int, fundamental_hz: float, *, spectrum=None
) -> list[float]:
    """extract harmonic ratios relative to the fundamental.

    finds peaks in the FFT near integer multiples of fundamental_hz
    (within ±5%).  returns at most 8 ratios.
    """
    if fundamental_hz <= 0 or len(mono) < 256:
        return []

    freqs, magnitudes = spectrum if spectrum is not None else _spectrum(mono, sample_rate)

    # noise floor — ignore bins below this
    noise_floor = max(np.mean(magnitudes) * 0.5, magnitudes.max() * 0.005)
    nyquist = sample_rate / 2.0

    ratios: list[float] = []
    for harmonic_num in range(1, 17):  # search up to 16th partial
        target_hz = fundamental_hz * harmonic_num
        if target_hz > nyquist:
            break

        # ±5% search window (at least 1 FFT bin half-width for low notes at high SR)
        bin_hz = float(freqs[1]) if len(freqs) > 1 else 0.0
        half_span = max(target_hz * 0.05, bin_hz)
        lo = target_hz - half_span
        hi = target_hz + half_span
        left = np.searchsorted(freqs, lo)
        right = np.searchsorted(freqs, hi, side="right")
        if right <= left:
            continue

        region = magnitudes[left:right]
        peak_mag = float(np.max(region))

        if peak_mag > noise_floor:
            # find exact peak frequency
            peak_freq = float(freqs[left + np.argmax(region)])
            ratio = peak_freq / fundamental_hz
            ratios.append(round(ratio, 2))

        if len(ratios) >= 8:
            break

    return ratios


# ── spectral envelope ────────────────────────────────────────────────

def spectral_envelope(
    mono: np.ndarray, sample_rate: int, *, spectrum=None
) -> list[float]:
    """compute an 8-band spectral energy fingerprint.

    divides the spectrum into 8 perceptual bands and returns
    the relative energy in each.  values sum to ~1.0.
    """
    if len(mono) < 256:
        return [0.125] * 8

    freqs, magnitudes = spectrum if spectrum is not None else _spectrum(mono, sample_rate)
    power = magnitudes ** 2

    band_energies: list[float] = []
    for lo, hi in _SPECTRAL_BAND_EDGES:
        left, right = np.searchsorted(freqs, [lo, hi])
        band_energies.append(float(np.sum(power[left:right])))

    total = sum(band_energies)
    if total < 1e-20:
        return [0.125] * 8

    return [e / total for e in band_energies]


# ── onset pattern ────────────────────────────────────────────────────

def onset_pattern(
    mono: np.ndarray, sample_rate: int, grid_steps: int = 16, *, flux=None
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

    onset_times = _detect_onsets(mono, sample_rate, flux=flux)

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
    mono: np.ndarray, sample_rate: int, *, spectrum=None
) -> tuple[str, float]:
    """key estimation via chroma vector + Krumhansl-Schmuckler profiles.

    computes a 12-bin chroma vector from the FFT and correlates it
    against all 24 major/minor key profiles.
    returns (key_name, confidence) like ('C major', 0.87).
    """
    if len(mono) < 256:
        return ("", 0.0)

    # compute chroma vector
    freqs, magnitudes = spectrum if spectrum is not None else _spectrum(mono, sample_rate)

    chroma = np.zeros(12, dtype=np.float64)

    # accumulate energy from spectral local peaks into chroma bins so a single
    # low tone's Hann mainlobe cannot bleed across adjacent semitones
    valid = (freqs >= 32.0) & (freqs <= 4200.0)
    if len(magnitudes) >= 3:
        is_peak = np.zeros(len(magnitudes), dtype=bool)
        is_peak[1:-1] = (magnitudes[1:-1] > magnitudes[:-2]) & (magnitudes[1:-1] >= magnitudes[2:])
        valid &= is_peak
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

    # A single pitch cannot distinguish major from minor. Broadband
    # spectra also correlate by chance with one of the 24 profiles.
    strongest = np.sort(chroma)[-3:]
    if strongest[0] < 0.04 or strongest.sum() < 0.55:
        return ("", 0.0)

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
    buffer: np.ndarray,
    sample_rate: int,
    *,
    mono: np.ndarray | None = None,
    flux: np.ndarray | None = None,
) -> MusicalFeatures:
    """extract all musical features from an audio buffer."""
    if buffer.size == 0:
        return MusicalFeatures()

    if mono is None:
        mono = _to_mono(buffer)

    features = MusicalFeatures()

    # pitch
    features.pitch_hz, features.pitch_note, features.pitch_confidence = (
        detect_pitch(mono, sample_rate)
    )

    # Onsets and tempo share one flux pass. The remaining measurements
    # read a common bounded spectrum instead of transforming the whole take again.
    if flux is None:
        flux = _spectral_flux_envelope(mono, sample_rate)
    features.bpm, features.bpm_confidence = estimate_bpm(mono, sample_rate, flux=flux)
    spectrum = _spectrum(mono, sample_rate) if len(mono) >= 256 else None

    # harmonics (only if pitch was found)
    features.harmonic_ratios = extract_harmonics(
        mono, sample_rate, features.pitch_hz, spectrum=spectrum
    )

    # spectral shape
    features.spectral_shape = spectral_envelope(mono, sample_rate, spectrum=spectrum)

    # onset grid
    features.onset_grid = onset_pattern(mono, sample_rate, flux=flux)

    # key
    features.key_estimate, features.key_confidence = estimate_key(mono, sample_rate, spectrum=spectrum)

    return features
