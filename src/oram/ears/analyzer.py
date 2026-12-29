"""oram.ears.analyzer — local audio analysis for listening reports.

analyzes:
- RMS level, peak level
- rough spectral centroid
- low/mid/high energy balance
- onset density
- dynamic range
- silence ratio
- repetition/fatigue heuristic
- speech residue placeholder
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from oram.types import OramSession


@dataclass
class AnalysisResult:
    """result of analyzing a single audio buffer."""

    mono_retention: float = 1.0  # RMS of mono sum relative to channel RMS
    rms: float = 0.0
    peak: float = 0.0
    spectral_centroid_hz: float = 0.0
    low_energy: float = 0.0   # 20-300 Hz
    mid_energy: float = 0.0   # 300-4000 Hz
    high_energy: float = 0.0  # 4000-20000 Hz
    onset_density: float = 0.0  # onsets per second
    dynamic_range_db: float = 0.0
    silence_ratio: float = 0.0
    fatigue_seconds: float | None = None
    speech_residue: bool = False
    # v2: improved features
    spectral_flatness: float = 0.0    # 0=tonal, 1=white noise
    zero_crossing_rate: float = 0.0   # crossings per second
    spectral_rolloff_hz: float = 0.0  # freq below which 85% energy sits
    crest_factor: float = 0.0         # peak / rms — transient sharpness


@dataclass
class LayerAnalysis:
    """analysis paired with layer metadata."""

    layer_id: int
    layer_name: str
    duration_seconds: float
    effects: list[str] = field(default_factory=list)
    is_generated: bool = False
    muted: bool = False
    analysis: AnalysisResult = field(default_factory=AnalysisResult)


@dataclass
class ListeningReport:
    """a complete listening report for a session."""

    session_id: str
    scene: str
    observations: list[str] = field(default_factory=list)
    layer_analyses: list[LayerAnalysis] = field(default_factory=list)


def _measure_spectrum(result: AnalysisResult, mono: np.ndarray, sample_rate: int) -> None:
    """Share bounded Hann transforms across the spectral measurements."""
    size = min(4096, 1 << (len(mono) - 1).bit_length())
    hop = size // 2
    window = np.hanning(size)
    freqs = np.fft.rfftfreq(size, 1.0 / sample_rate)
    energy = np.zeros_like(freqs)
    centroid_sum = flatness_sum = 0.0
    count = 0
    # Centre the first and last windows on the edges so an isolated attack
    # on the very first or last sample isn't multiplied by a Hann zero.
    last = ((len(mono) + hop - 1) // hop) * hop
    for start in range(-hop, last, 32 * hop):
        end = min(start + 32 * hop, last)
        stop = end + hop
        tile = mono[max(0, start):stop]
        if start < 0 or stop > len(mono):
            tile = np.pad(tile, (max(0, -start), max(0, stop - len(mono))))
        frames = np.lib.stride_tricks.sliding_window_view(tile, size)[::hop]
        magnitudes = np.abs(np.fft.rfft(frames * window, axis=1))
        totals = magnitudes.sum(axis=1)
        audible = totals > 1e-10
        if not audible.any():
            continue
        count += int(audible.sum())
        centroid_sum += float(((magnitudes * freqs).sum(axis=1)[audible] / totals[audible]).sum())
        np.square(magnitudes, out=magnitudes)
        energy += magnitudes.sum(axis=0)
        power = np.maximum(magnitudes[audible, 1:], 1e-20)
        flatness_sum += float((np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)).sum())
    total = energy.sum()
    if not count or total <= 1e-20:
        return
    result.spectral_centroid_hz = centroid_sum / count
    result.spectral_flatness = float(np.clip(flatness_sum / count, 0, 1))
    low, mid, high, top = np.searchsorted(freqs, [20, 300, 4000, 20000])
    result.low_energy = float(energy[low:mid].sum() / total)
    result.mid_energy = float(energy[mid:high].sum() / total)
    result.high_energy = float(energy[high:top].sum() / total)
    index = np.searchsorted(energy.cumsum(), 0.85 * total)
    result.spectral_rolloff_hz = float(freqs[index])


def _zero_crossing_rate(mono: np.ndarray, sample_rate: int) -> float:
    """A run of exact zeros between opposite signs is one crossing."""
    signs = np.signbit(mono[mono != 0])
    crossings = np.count_nonzero(signs[1:] != signs[:-1])
    return float(crossings / max(len(mono) / sample_rate, 0.001))


def analysis_mono(buffer: np.ndarray) -> tuple[np.ndarray, float]:
    """Use the stronger channel when a stereo downmix almost nulls."""
    if buffer.ndim == 1:
        return buffer, 1.0
    mono = buffer.mean(axis=1)
    if not len(mono):
        return mono, 1.0
    energy = np.einsum("ij,ij->j", buffer, buffer, dtype=np.float64) / len(mono)
    power = float(energy.mean())
    if not power:
        return mono, 1.0
    retention = float(np.sqrt(np.einsum("i,i->", mono, mono, dtype=np.float64) / len(mono) / power))
    return (buffer[:, int(energy.argmax())] if retention < 0.1 else mono), retention


def analyze_buffer(
    buffer: np.ndarray,
    sample_rate: int = 44100,
    *,
    mono: np.ndarray | None = None,
    mono_retention: float | None = None,
    flux: np.ndarray | None = None,
) -> AnalysisResult:
    """analyze a single audio buffer."""
    result = AnalysisResult()
    if buffer.shape[0] == 0:
        return result
    if mono is None:
        mono, result.mono_retention = analysis_mono(buffer)
    else:
        result.mono_retention = 1.0 if mono_retention is None else float(mono_retention)

    # RMS (allocation-free float64 sum of squares) and peak
    if buffer.ndim == 1:
        sq_sum = float(np.einsum("i,i->", buffer, buffer, dtype=np.float64))
    else:
        sq_sum = float(np.einsum("ij,ij->", buffer, buffer, dtype=np.float64))
    result.rms = float(np.sqrt(sq_sum / buffer.size))
    result.peak = max(float(buffer.max()), -float(buffer.min()))

    # crest factor (peak / rms) — indicates transient sharpness
    if result.rms > 1e-10:
        result.crest_factor = float(result.peak / result.rms)
    else:
        result.crest_factor = 0.0

    if len(mono) > 256:
        _measure_spectrum(result, mono, sample_rate)
    result.zero_crossing_rate = _zero_crossing_rate(mono, sample_rate)
    if len(mono) > 1024:
        from oram.ears.musical_features import _detect_onsets

        result.onset_density = len(_detect_onsets(mono, sample_rate, flux=flux)) * sample_rate / len(mono)

    # dynamic range
    if result.peak > 0 and result.rms > 0:
        result.dynamic_range_db = float(20 * np.log10(result.peak / max(result.rms, 1e-10)))

    # silence ratio
    threshold = 0.01
    silent_samples = np.sum(np.abs(mono) < threshold)
    result.silence_ratio = float(silent_samples / len(mono))

    # repetition fatigue heuristic
    if len(mono) > sample_rate * 2:
        # compare first and second halves
        half = len(mono) // 2
        width = min(half, sample_rate * 4)
        first, second = mono[:width], mono[half:half + width]
        if np.ptp(first) and np.ptp(second) and abs(np.corrcoef(first, second)[0, 1]) > 0.7:
            result.fatigue_seconds = float(len(mono) / sample_rate * 0.8)

    return result


def analyze_session(
    session: OramSession,
    target: int | str | None = None,
    focus: str | None = None,
) -> ListeningReport:
    """generate a listening report for the session.

    target: optional 1-based layer number — restrict the report to one layer
    focus: optional bias for the observations ("density", "speech", "changes")
    """
    report = ListeningReport(session_id=session.id, scene=session.scene)

    target_slot: int | None = None
    if isinstance(target, int):
        target_slot = target - 1
    elif isinstance(target, str) and target.isdigit():
        target_slot = int(target) - 1

    for layer in session.layers:
        if layer.is_empty:
            continue
        if target_slot is not None and layer.slot != target_slot:
            continue

        analysis = analyze_buffer(layer.buffer, session.sample_rate)
        layer_analysis = LayerAnalysis(
            layer_id=layer.slot + 1,
            layer_name=layer.name,
            duration_seconds=layer.duration_seconds,
            effects=layer.effects_applied.copy(),
            is_generated=layer.is_generated,
            muted=layer.muted,
            analysis=analysis,
        )
        report.layer_analyses.append(layer_analysis)

    # generate observations
    report.observations = _generate_observations(report, focus=focus)
    return report


def _generate_observations(report: ListeningReport, focus: str | None = None) -> list[str]:
    """generate textual observations from analysis data."""
    obs = []

    if not report.layer_analyses:
        obs.append("empty session — no active layers")
        return obs

    if focus == "density":
        for la in report.layer_analyses:
            obs.append(
                f"{la.layer_name}: rms {la.analysis.rms:.3f}, "
                f"{la.analysis.onset_density:.1f} onsets/s, "
                f"silence {la.analysis.silence_ratio * 100:.0f}%"
            )
    elif focus == "speech":
        for la in report.layer_analyses:
            speechy = 1200 < la.analysis.spectral_centroid_hz < 3500 and la.analysis.onset_density > 1.5
            obs.append(
                f"{la.layer_name}: {'speech-like movement' if speechy else 'no clear speech residue'}"
            )

    # overall density
    avg_rms = np.mean([la.analysis.rms for la in report.layer_analyses])
    if avg_rms > 0.3:
        obs.append("dense overall mix")
    elif avg_rms < 0.05:
        obs.append("very sparse, near-silent mix")

    # spectral balance
    avg_centroid = np.mean([la.analysis.spectral_centroid_hz for la in report.layer_analyses])
    if avg_centroid > 4000:
        obs.append("bright, high-frequency dominated")
    elif avg_centroid < 800:
        obs.append("dark, low-frequency dominated")
    else:
        obs.append("balanced mid-frequency content")

    # spatial depth
    reverbed = any("reverb" in e or "spatial_far" in e
                    for la in report.layer_analyses for e in la.effects)
    if reverbed:
        obs.append("spatial depth present")
    else:
        obs.append("low spatial depth")

    # generated content
    generated = [la for la in report.layer_analyses if la.is_generated]
    if generated:
        obs.append("synthetic/generated texture present")

    # fatigue
    for la in report.layer_analyses:
        if la.analysis.fatigue_seconds:
            obs.append(
                "high correlation between sections suggests repetition"
            )
            break

    # silence
    for la in report.layer_analyses:
        if la.analysis.silence_ratio > 0.5:
            obs.append(f"high silence ratio in {la.layer_name}")

    return obs
