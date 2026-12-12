"""Session undo/redo shared by the dashboard, the daemon and the TUI.

One history per session. Entries are pushed only before a change to audio,
layer settings or loop regions — never for reads, listening, exports or UI
toggles.

An entry captures some or all layer slots plus the session metadata. Layer
buffers are read-only numpy arrays that are replaced, never written in place,
so a snapshot keeps a reference instead of a copy. Many entries can share the
same arrays. The byte cap counts each distinct array once.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

import numpy as np

from oram.types import Layer, LayerState, Mode, OramSession

logger = logging.getLogger(__name__)

DEFAULT_HISTORY_LIMIT = 48
DEFAULT_HISTORY_BYTES = 512 * 1024 * 1024
# a fader drag sends many small changes; they fold into one step while they
# keep arriving within this window
COALESCE_SECONDS = 1.5

# fields restored specially (or not at all) rather than copied verbatim
_RUNTIME_FIELDS = frozenset({"take_version", "waveform_revision"})
_SESSION_FIELDS = ("id", "scene", "archive_folder", "mode", "selected_layer", "listening", "auto_listen", "input_mode", "bpm", "generated_bed_id")


def snapshot_layer(layer: Layer) -> dict[str, Any]:
    """Capture a layer's audio reference and every persistent setting."""
    with layer._buf_lock:
        values: dict[str, Any] = {}
        for item in fields(Layer):
            if item.name in _RUNTIME_FIELDS:
                continue
            value = getattr(layer, item.name)
            if is_dataclass(value):
                value = replace(value)
            elif isinstance(value, list):
                value = list(value)
            values[item.name] = value
        values["waveform_revision"] = layer.waveform_revision
    buffer = values["buffer"]
    if buffer.flags.writeable:
        # a buffer still being written must not change under the snapshot
        values["buffer"] = buffer.copy()
        values["buffer"].setflags(write=False)
    if values["state"] == LayerState.RECORDING:
        values["state"] = LayerState.EMPTY if buffer.shape[0] == 0 else LayerState.ACTIVE
    return values


def restore_layer(layer: Layer, snapshot: dict[str, Any]) -> None:
    """Put a layer back to a snapshot taken by :func:`snapshot_layer`."""
    with layer._buf_lock:
        previous_revision = layer.waveform_revision
        layer.take_version += 1
        for name, value in snapshot.items():
            if name == "waveform_revision":
                continue
            if name == "buffer":
                value = np.asarray(value, dtype=np.float32)
                if value.flags.writeable:
                    value.setflags(write=False)
            elif is_dataclass(value):
                current = getattr(layer, name)
                for item in fields(value):
                    setattr(current, item.name, getattr(value, item.name))
                continue
            elif isinstance(value, list):
                value = list(value)
            setattr(layer, name, value)
        layer.playhead = min(int(layer.playhead), max(0, layer.length_samples - 1))
        layer._phase = float(layer.playhead)
        layer._clock = None
        layer._swap_fade = None
        layer._aa_cache = None
        layer.waveform_revision = max(previous_revision + 1, int(snapshot.get("waveform_revision", 0)) + 1)
    if layer.is_empty:
        layer.waveform_data = [0.0] * 64
    else:
        layer.compute_waveform()


def fresh_layer_snapshot(slot: int, *, sample_rate: int, channels: int) -> dict[str, Any]:
    return snapshot_layer(Layer(
        id=f"layer-{slot + 1:03d}",
        name=f"layer_{slot + 1}",
        slot=slot,
        sample_rate=sample_rate,
        channels=channels,
    ))


@dataclass
class HistoryEntry:
    label: str
    selected: int
    session: dict[str, Any]
    layers: dict[int, dict[str, Any]] = field(default_factory=dict)
    whole_session: bool = False
    coalesce: str = ""
    time: float = 0.0

    def buffers(self) -> Iterable[np.ndarray]:
        for snapshot in self.layers.values():
            yield snapshot["buffer"]


class _Step:
    __slots__ = ("keep",)

    def __init__(self) -> None:
        self.keep = True


class HistoryBusy(RuntimeError):
    """A restore would disturb active capture. Leave both stacks intact."""


class SessionHistory:
    """Bounded undo/redo of session and layer snapshots."""

    def __init__(
        self,
        session: OramSession,
        layer_manager,
        *,
        limit: int = DEFAULT_HISTORY_LIMIT,
        max_bytes: int = DEFAULT_HISTORY_BYTES,
        mutate_lock: threading.RLock | None = None,
        before_session_restore: Callable[[], Any] | None = None,
        capture_active: Callable[[], bool] | None = None,
    ):
        self.session = session
        self.layers = layer_manager
        self.limit = max(1, int(limit))
        self.max_bytes = max(0, int(max_bytes))
        # serialises restores with slot reservation in the callers
        self.mutate_lock = mutate_lock or threading.RLock()
        self._before_session_restore = before_session_restore
        self._capture_active = capture_active
        self._lock = threading.Lock()
        self._undo: list[HistoryEntry] = []
        self._redo: list[HistoryEntry] = []
        self._pending_take: HistoryEntry | None = None

    # ── inspection ──

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> str:
        with self._lock:
            if self._undo:
                return self._undo[-1].label
            return self._pending_take.label if self._pending_take else ""

    @property
    def redo_label(self) -> str:
        with self._lock:
            return self._redo[-1].label if self._redo else ""

    def __len__(self) -> int:
        return len(self._undo)

    def held_bytes(self) -> int:
        with self._lock:
            return self._held_bytes_locked()

    def clear(self) -> None:
        with self._lock:
            self._pending_take = None
            self._undo.clear()
            self._redo.clear()

    # ── recording ──

    def begin_take(self, label: str, layer: Layer) -> None:
        """Remember the pre-take layer without consuming redo or exposing an undo."""
        entry = self._capture(label, [layer.slot])
        with self._lock:
            self._pending_take = entry

    def finish_take(self, committed: bool) -> None:
        with self._lock:
            entry, self._pending_take = self._pending_take, None
        if committed and entry is not None:
            self._push(entry)

    def push_session(self, label: str) -> None:
        """Record every layer before a change that may touch several."""
        self._push(self._capture(label, range(len(self.layers.layers)), whole_session=True))

    def push_layer(self, label: str, layer: Layer, *, coalesce: str = "") -> None:
        """Record one layer before a change confined to it.

        Changes sharing a ``coalesce`` key that follow each other quickly
        (a fader drag) fold into the first step, so one undo reverts the drag.
        """
        if self._coalesces(coalesce):
            return
        self._push(self._capture(label, [int(layer.slot)], coalesce=coalesce))

    @contextmanager
    def step(self, label: str, layer: Layer | None = None, *, coalesce: str = "") -> Iterator[_Step]:
        """Capture state, run the change, and keep the step only if it applied.

        Set ``step.keep = False`` inside the block when the change was refused;
        an exception discards the step too.
        """
        step = _Step()
        if self._coalesces(coalesce):
            yield step
            return
        slots = [int(layer.slot)] if layer is not None else range(len(self.layers.layers))
        entry = self._capture(label, slots, whole_session=layer is None, coalesce=coalesce)
        yield step
        if step.keep:
            self._push(entry)

    def _coalesces(self, key: str) -> bool:
        """True when the newest step already covers a change with ``key``."""
        if not key:
            return False
        now = time.monotonic()
        with self._lock:
            if self._redo or not self._undo:
                return False
            top = self._undo[-1]
            if top.coalesce != key or now - top.time > COALESCE_SECONDS:
                return False
            top.time = now
            return True

    def _push(self, entry: HistoryEntry) -> None:
        entry.time = time.monotonic()
        with self._lock:
            self._undo.append(entry)
            self._redo.clear()
            self._trim_locked(self._undo)

    # ── undo / redo ──

    def undo(self) -> str | None:
        """Restore the last entry; return its label, or None if there is none."""
        return self._step(self._undo, self._redo)

    def redo(self) -> str | None:
        return self._step(self._redo, self._undo)

    def _step(self, source: list[HistoryEntry], target: list[HistoryEntry]) -> str | None:
        with self.mutate_lock:
            with self._lock:
                if not source:
                    if self._pending_take and source is self._undo:
                        raise HistoryBusy("busy: finish recording before undoing this take")
                    return None
                entry = source[-1]
                if (entry.whole_session and self._capture_active and self._capture_active()) or any(
                    self.layers.layers[slot].state == LayerState.RECORDING for slot in entry.layers
                ):
                    raise HistoryBusy("busy: finish recording before restoring this edit")
                source.pop()
            inverse = self._capture(entry.label, entry.layers.keys(), whole_session=entry.whole_session)
            self._restore(entry)
            with self._lock:
                target.append(inverse)
                self._trim_locked(target)
        return entry.label

    # ── internals ──

    def _capture(
        self,
        label: str,
        slots: Iterable[int],
        *,
        whole_session: bool = False,
        coalesce: str = "",
    ) -> HistoryEntry:
        layers = self.layers.layers
        return HistoryEntry(
            label=label,
            selected=int(self.layers.selected),
            session={name: getattr(self.session, name) for name in _SESSION_FIELDS} if whole_session else {},
            layers={slot: snapshot_layer(layers[slot]) for slot in slots if 0 <= slot < len(layers)},
            whole_session=whole_session,
            coalesce=coalesce,
        )

    def _restore(self, entry: HistoryEntry) -> None:
        if entry.whole_session and self._before_session_restore is not None:
            try:
                self._before_session_restore()
            except Exception:  # never block the undo itself
                logger.warning("pre-restore hook failed", exc_info=True)
        for slot, snapshot in entry.layers.items():
            layer = self.layers.layers[slot]
            restore_layer(layer, snapshot)
            if layer.is_empty:
                layer.sample_rate = self.layers.sample_rate
        if not entry.whole_session:
            return
        self.layers.selected = max(0, min(len(self.layers.layers) - 1, entry.selected))
        self.session.layers = self.layers.layers
        for name, value in entry.session.items():
            setattr(self.session, name, value)
        if not isinstance(self.session.mode, Mode):
            self.session.mode = Mode(self.session.mode)

    def _held_bytes_locked(self) -> int:
        seen: dict[int, int] = {}
        for entry in (*self._undo, *self._redo):
            for buffer in entry.buffers():
                seen.setdefault(id(buffer), int(buffer.nbytes))
        return sum(seen.values())

    def _trim_locked(self, stack: list[HistoryEntry]) -> None:
        del stack[:-self.limit]
        # drop the oldest steps first; the newest one always stays so a
        # single large change can still be undone
        while len(stack) > 1 and self.max_bytes and self._held_bytes_locked() > self.max_bytes:
            stack.pop(0)
