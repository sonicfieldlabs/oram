"""Send a state frame only when it changed, plus a periodic heartbeat."""

from __future__ import annotations

import asyncio
import json
import time
from functools import cached_property

# an idle socket still gets a frame this often, so clients and proxies with
# idle timeouts keep the connection open and can tell the server is alive
HEARTBEAT_SECONDS = 10.0


class FrameBatch:
    """One sanitized state shared by the ready clients of a single service."""

    def __init__(self, state: dict):
        self.state = state
        self.structure = dict(state)
        self.meters = {"type": "meters"}
        # Diagnostic counters are available on every full snapshot and
        # heartbeat. A running device alone must not wake an idle client.
        self.structure.pop("audio_callbacks", None)
        self.structure.pop("audio_callback_max_ns", None)
        for key in ("input_level", "output_level", "master_recording_seconds", "recording_seconds"):
            if key in state:
                self.meters[key] = self.structure.pop(key)
        layers = self.structure["layers"] = [dict(layer) for layer in state.get("layers", ())]
        self.meters["layers"] = [
            {"slot": layer["slot"], "playhead_pct": layer.pop("playhead_pct", 0),
             "output_level": layer.pop("output_level", 0)}
            for layer in layers
        ]

    @cached_property
    def full(self) -> str:
        return json.dumps(self.state, separators=(",", ":"))

    @cached_property
    def tick(self) -> str:
        return json.dumps(self.meters, separators=(",", ":"))


class SharedFrames:
    """Demand-driven, coalesced sampling. No clients means no polling."""

    def __init__(self, snapshot, interval=1 / 12):
        self.snapshot = snapshot
        self.interval = interval
        self._expires = 0.0
        self._task = None

    async def latest(self) -> FrameBatch:
        now = time.monotonic()
        task = self._task
        if task is None or (task.done() and now >= self._expires):
            self._expires = now + self.interval
            task = self._task = asyncio.create_task(asyncio.to_thread(self._build))
        return await asyncio.shield(task)

    def _build(self) -> FrameBatch:
        return FrameBatch(self.snapshot())


class FrameGate:
    """Per-connection filter for repeated state frames."""

    __slots__ = ("heartbeat", "_last", "_sent_at", "_previous", "_meters")

    def __init__(self, heartbeat: float = HEARTBEAT_SECONDS, *, meters: bool = False):
        self._meters = meters
        self._previous: FrameBatch | None = None
        self.heartbeat = float(heartbeat)
        self._last: str | None = None
        self._sent_at = 0.0

    def select(self, frame: FrameBatch, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        previous = self._previous
        # Compare with what this socket actually received, including after
        # backpressure. A slow client may have skipped structural changes.
        if previous is None or now - self._sent_at >= self.heartbeat or previous.structure != frame.structure:
            self._sent_at = now
            data = frame.full
        elif previous.meters == frame.meters:
            return None
        else:
            data = frame.tick if self._meters else frame.full
        self._previous = frame
        return data

    def should_send(self, frame: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if frame == self._last and now - self._sent_at < self.heartbeat:
            return False
        self._last = frame
        self._sent_at = now
        return True
