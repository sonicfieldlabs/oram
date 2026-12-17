"""Shared playback coordinates for mixing, previews, export and overdubs."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from oram.types import Layer, LayerMode

# A decimal speed can put a mathematically exact wrap a few ulps *before*
# the seam. At a one-sided fade that can turn a full sample into silence.
PHASE_EPSILON = 1e-8
# Above the maximum looper ratio, the source window per output block
# grows too quickly for on-demand filtering on the device thread.
LIVE_FILTER_LIMIT = 8.0


def snap_frame(value: float) -> float:
    """Remove rounding noise before wrapping or choosing a discrete sample."""
    nearest = round(value)
    return float(nearest) if abs(value - nearest) <= max(PHASE_EPSILON, math.ulp(value)) else value


def marker_frame(layer: Layer, seconds: float | None, percent: float | None) -> int | None:
    """Nearest sample, with half-frame ties going to the later boundary."""
    if seconds is not None:
        frames = seconds * layer.sample_rate
    elif percent is not None:
        frames = percent * layer.length_samples / 100.0
    else:
        return None
    return math.floor(min(layer.length_samples, max(0.0, frames)) + 0.5)


class _Clock(NamedTuple):
    """Anchor one constant-speed run to an integer count of output frames."""

    start: int
    end: int
    speed: float
    origin: float
    elapsed: int
    position: float


class Playback(NamedTuple):
    """Phase increases in playback order, relative to the half-open region."""

    phase: float
    start: int
    end: int
    speed: float
    reverse: bool

    def remaining(self) -> int:
        return max(1, math.ceil(snap_frame((self.end - self.start - self.phase) / self.speed)))

    def advance(self, layer: Layer, frames: int) -> None:
        """Advance from the last seek or parameter change without accumulating
        rounding errors from repeatedly adding a large absolute offset.
        """
        span = self.end - self.start
        clock = layer._clock
        if not span:
            layer._clock = None
            layer.playhead, layer._phase = 0, 0.0
            return
        if layer.one_shot and (layer._ended or frames >= self.remaining()):
            layer._ended = True
            layer.playhead, layer._phase = self.end - 1, float(self.end - 1)
            layer._clock = None
            return
        if (clock is not None and clock.start == self.start and clock.end == self.end
                and clock.speed == self.speed and clock.position == absolute_position(layer)):
            origin, elapsed = clock.origin, clock.elapsed + frames
        else:
            origin, elapsed = self.phase, frames
        position = self.start + snap_frame(origin + elapsed * self.speed) % span
        if position >= self.end:
            position = float(self.start)
        layer._clock = _Clock(self.start, self.end, self.speed, origin, elapsed, position)
        layer.playhead, layer._phase = int(position), position


def absolute_position(layer: Layer) -> float:
    """Honor an integer seek, otherwise keep the mixer's sub-sample cursor."""
    position = layer._phase
    return position if int(position) == layer.playhead else float(layer.playhead)


def playback_transport(layer: Layer, *, latency_frames: float = 0.0) -> Playback:
    length = layer.length_samples
    start, end = 0, length
    speed = max(0.01, float(layer.speed or 1.0))
    reverse = layer.reverse
    if layer.layer_mode == LayerMode.LOOPER and layer.looper.enabled:
        loop = layer.looper
        start, end = loop.start_offset, loop.end_offset
        speed *= 0.5 if loop.half_speed else (2.0 if loop.double_speed else 1.0)
        reverse = loop.reverse
    elif layer.layer_mode == LayerMode.SAMPLER:
        sampler = layer.sampler
        start, end = sampler.start_point, sampler.end_point
        speed = 2.0 ** ((sampler.transpose + sampler.fine_tune / 100.0) / 12.0)
        reverse = sampler.reverse

    start = max(0, min(int(start), length - 1))
    end = min(length, max(start + 1, int(end))) if end > 0 else length
    # A live region edit keeps an in-range cursor. Outside either boundary
    # the first sample and the subsequent advance both start at phase zero.
    position = absolute_position(layer)
    phase = position - start if start <= position < end else 0.0
    if latency_frames and end > start:
        phase = snap_frame(phase - latency_frames * speed) % (end - start)
    return Playback(phase, start, end, speed, reverse)


def antialias_key(speed: float) -> float | None:
    """Round up so the copy is filtered for at least the requested speed."""
    return math.ceil(speed * 20.0) / 20.0 if speed > 1.001 else None


class FilteredRegion(NamedTuple):
    source: np.ndarray
    key: float
    start: int
    end: int
    audio: np.ndarray
    one_shot: bool = False

    def matches(self, layer: Layer, playback: Playback) -> bool:
        return (
            self.source is layer.buffer and self.one_shot == layer.one_shot and self.start == playback.start
            and self.end == playback.end and self.key == antialias_key(playback.speed)
        )


def waiting_for_filter(layer: Layer, playback: Playback) -> bool:
    """Live voices above the looper range require an exact, ready source."""
    cache = layer._aa_cache
    return playback.speed > LIVE_FILTER_LIMIT and (cache is None or not cache.matches(layer, playback))
