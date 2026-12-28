"""One bounded edit history for the runtime, recording and effect workers.

Control entries retain only changed fields. An audio edit can share the
immutable previous buffer, while a session recall restores the whole context.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

import numpy as np

from oram.audio.transport import FilteredRegion, absolute_position
from oram.types import Layer, LayerState, OramSession

DEFAULT_HISTORY_LIMIT = 48
DEFAULT_HISTORY_BYTES = 512 * 1024 * 1024
COALESCE_SECONDS = 1.5  # fallback for clients without explicit gesture IDs

_RUNTIME_FIELDS = {"take_version", "waveform_revision", "waveform_data", "output_level", "agent_listening"}
_SESSION_FIELDS = (
    "id",
    "scene",
    "created_at",
    "archive_folder",
    "mode",
    "selected_layer",
    "listening",
    "auto_listen",
    "input_mode",
    "bpm",
    "generated_bed_id",
    "commands",
)
_TRANSPORT = {"playhead", "_phase", "_ended"}


def _copy(value):
    if is_dataclass(value):
        return replace(value)
    return list(value) if isinstance(value, list) else value


def snapshot_layer(layer: Layer) -> dict[str, Any]:
    """Capture the persistent fields and a fractional transport checkpoint."""
    with layer._buf_lock:
        values = {f.name: _copy(getattr(layer, f.name)) for f in fields(Layer) if f.name not in _RUNTIME_FIELDS}
        values["_phase"] = absolute_position(layer)
        values["_ended"] = layer._ended
    buffer = values["buffer"]
    if buffer.flags.writeable:
        values["buffer"] = buffer.copy()
        values["buffer"].setflags(write=False)
    if values["state"] == LayerState.RECORDING:
        values["state"] = (
            LayerState.EMPTY if not len(buffer) else LayerState.MUTED if values["muted"] else LayerState.ACTIVE
        )
    return values


def restore_layer(
    layer: Layer, snapshot: dict[str, Any], *, invalidate_effects: bool = True, prepared: FilteredRegion | None = None,
) -> None:
    """Apply a full take or just the controls written by one edit."""
    audio = "buffer" in snapshot
    with layer._buf_lock:
        for name, value in snapshot.items():
            if name in _RUNTIME_FIELDS:
                continue
            if "." in name:
                group, member = name.split(".")
                setattr(getattr(layer, group), member, value)
            else:
                setattr(layer, name, _copy(value))
        if "muted" in snapshot or "state" in snapshot:
            layer.state = LayerState.EMPTY if layer.is_empty else LayerState.MUTED if layer.muted else LayerState.ACTIVE
        if audio:
            layer.buffer.setflags(write=False)
            layer.take_version += 1
            layer.waveform_revision += 1
            layer._aa_cache = prepared
            layer._gain = None
            # An inverse for an effect owns only its changed fields. Keep a
            # finished hit silent unless a full take restores its transport.
            layer._ended = snapshot.get("_ended", layer._ended) and layer.one_shot
            layer._swap_fade = None
            if not 0 <= layer.playhead < layer.length_samples:
                layer.playhead, layer._phase = 0, 0.0
        if invalidate_effects and (audio or "speed" in snapshot):
            layer._effect_epoch += 1
        if audio or "playhead" in snapshot or "speed" in snapshot:
            layer._clock = None
    if audio:
        layer.compute_waveform()


def fresh_layer_snapshot(slot: int, *, sample_rate: int, channels: int) -> dict[str, Any]:
    return snapshot_layer(
        Layer(
            id=f"layer-{slot + 1:03d}",
            name=f"layer_{slot + 1}",
            slot=slot,
            sample_rate=sample_rate,
            channels=channels,
        )
    )


def _diff(before: dict, after: dict) -> dict:
    """A replacement owns the entire slot. Other edits own their differences."""
    if before["take_id"] != after["take_id"]:
        return before
    result = {}
    for key, value in before.items():
        if key in _TRANSPORT or key == "state":
            continue
        current = after[key]
        if key == "buffer":
            if before["audio_id"] != after["audio_id"]:
                result[key] = value
        elif is_dataclass(value):
            for item in fields(value):
                old = getattr(value, item.name)
                if old != getattr(current, item.name):
                    result[f"{key}.{item.name}"] = old
        elif value != current:
            result[key] = value
    return result


def _matching_fields(current: dict, keys: Iterable[str]) -> dict:
    result = {}
    for key in keys:
        if "." in key:
            group, member = key.split(".")
            result[key] = getattr(current[group], member)
        else:
            result[key] = current[key]
    return result


@dataclass
class HistoryEntry:
    label: str
    selected: int
    session: dict[str, Any]
    layers: dict[int, dict[str, Any]] = field(default_factory=dict)
    whole_session: bool = False
    coalesce: str = ""
    time: float = 0.0
    effect: str = ""
    applied_to: dict[int, dict[str, Any]] = field(default_factory=dict)

    def paths(self) -> tuple[str, ...]:
        return tuple(self.session) + tuple(
            f"layers.{slot + 1}.{key}" for slot, changes in self.layers.items() for key in changes
        )

    def buffers(self) -> Iterable[np.ndarray]:
        for snapshot in self.layers.values():
            if "buffer" in snapshot:
                yield snapshot["buffer"]


@dataclass
class _Step:
    keep: bool = True
    changed: tuple[str, ...] = ()


class HistoryBusy(RuntimeError):
    """A restore would disturb active capture. Leave both stacks intact."""


class SessionHistory:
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
        self.mutate_lock = mutate_lock or layer_manager.edit_lock
        self._before_session_restore = before_session_restore
        self._capture_active = capture_active
        self._lock = threading.Lock()
        self._undo: list[HistoryEntry] = []
        self._redo: list[HistoryEntry] = []
        self._pending_take: HistoryEntry | None = None
        self.last_changed: tuple[str, ...] = ()

    @property
    def can_undo(self) -> bool:
        with self._lock:
            return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        with self._lock:
            return bool(self._redo)

    @property
    def undo_label(self) -> str:
        with self._lock:
            return self._undo[-1].label if self._undo else ""

    @property
    def redo_label(self) -> str:
        with self._lock:
            return self._redo[-1].label if self._redo else ""

    def __len__(self) -> int:
        with self._lock:
            return len(self._undo)

    def held_bytes(self) -> int:
        with self._lock:
            return self._held_bytes_locked()

    def clear(self) -> None:
        with self.mutate_lock, self._lock:
            self._pending_take = None
            self._undo.clear()
            self._redo.clear()

    def begin_take(self, label: str, layer: Layer) -> None:
        with self.mutate_lock:
            entry = self._capture(label, [layer.slot])
            with self._lock:
                self._pending_take = entry

    def finish_take(self, committed: bool) -> None:
        with self.mutate_lock:
            with self._lock:
                entry, self._pending_take = self._pending_take, None
            if committed and entry is not None:
                self._commit(entry)

    def push_session(self, label: str) -> None:
        """Explicit checkpoint for callers managing their own transaction."""
        with self.mutate_lock:
            entry = self._capture(label, range(len(self.layers.layers)), whole_session=True)
            self.session.edit_revision += 1
            self._push(entry)
            self.last_changed = entry.paths()

    def push_layer(self, label: str, layer: Layer, *, coalesce: str = "") -> None:
        with self.mutate_lock:
            entry = self._capture(label, [layer.slot], coalesce=coalesce)
            self.session.edit_revision += 1
            self._push(entry)
            self.last_changed = entry.paths()

    @contextmanager
    def step(
        self,
        label: str,
        layer: Layer | None = None,
        *,
        slots: Iterable[int] | None = None,
        coalesce: str = "",
        effect: str = "",
        session_fields: tuple[str, ...] = (),
    ) -> Iterator[_Step]:
        """Publish one inverse on success. Rejections and no-ops keep redo."""
        with self.mutate_lock:
            whole = layer is None and slots is None
            if slots is None:
                slots = range(len(self.layers.layers)) if whole else [layer.slot]
            entry = self._capture(label, slots, whole_session=whole, coalesce=coalesce)
            entry.effect = effect
            for name in session_fields:
                entry.session[name] = _copy(getattr(self.session, name))
            step = _Step()
            try:
                yield step
            except BaseException:
                self._rollback(entry)
                raise
            if step.keep:
                step.changed = self._commit(entry)
            else:
                self._rollback(entry)

    def _rollback(self, entry: HistoryEntry) -> None:
        # A failed effect restores the same input for its queued successors.
        # Keep their admission epoch. Actual undos still invalidate them.
        for slot, before in entry.layers.items():
            layer = self.layers.layers[slot]
            if before["buffer"] is not layer.buffer and (len(before["buffer"]) or not layer.is_empty):
                restore_layer(layer, before, invalidate_effects=not entry.effect)
            else:
                changes = _diff(before, snapshot_layer(layer))
                if changes:
                    restore_layer(layer, changes, invalidate_effects=not entry.effect)
        if entry.whole_session:
            self.layers.selected = entry.selected
        for name, value in entry.session.items():
            setattr(self.session, name, _copy(value))

    def _commit(self, entry: HistoryEntry) -> tuple[str, ...]:
        if not entry.whole_session:
            changes = {}
            for slot, before in entry.layers.items():
                layer = self.layers.layers[slot]
                after = snapshot_layer(layer)
                diff = _diff(before, after)
                if diff:
                    changes[slot] = diff
                    if entry.effect:
                        # The audio ID identifies the immutable samples. Remember
                        # every other field that this inverse would overwrite.
                        keys = (diff.keys() | {"take_id", "audio_id", "effects_applied"}) - {"buffer"}
                        entry.applied_to[slot] = _matching_fields(after, keys)
                    with self._lock:
                        pending = self._pending_take
                        if pending and slot in pending.layers:
                            # A live control is its own edit. Undoing a later take
                            # must return to the mix as it was just before Stop.
                            for key in diff.keys() & {"volume", "pan", "muted"}:
                                pending.layers[slot][key] = after[key]
            entry.layers = changes
            entry.session = {k: v for k, v in entry.session.items() if getattr(self.session, k) != v}
            if not entry.layers and not entry.session:
                return ()
        self.session.edit_revision += 1
        self._push(entry)
        self.last_changed = entry.paths()
        return self.last_changed

    def remove_effect(self, layer: Layer, effect: str) -> bool:
        """Find the inverse on the same bounded timeline as ordinary undo."""
        with self.mutate_lock:
            current = snapshot_layer(layer)
            with self._lock:
                for entry in reversed(self._undo):
                    if entry.whole_session:
                        return False
                    expected = entry.applied_to.get(layer.slot)
                    if entry.effect != effect or expected is None:
                        continue
                    if any(current[key] != expected[key] for key in ("take_id", "audio_id", "effects_applied")):
                        continue
                    if _matching_fields(current, expected) != expected:
                        raise ValueError(f"undo the newer layer edit before removing {effect}")
                    inverse = entry.layers[layer.slot]
                    break
                else:
                    return False
            with self.step(f"undo {effect}", layer):
                restore_layer(layer, inverse)
            return True

    def _push(self, entry: HistoryEntry) -> None:
        now = time.monotonic()
        with self._lock:
            if entry.coalesce and not self._redo and self._undo:
                top = self._undo[-1]
                if top.coalesce == entry.coalesce and (
                    entry.coalesce.startswith("gesture:") or now - top.time <= COALESCE_SECONDS
                ):
                    top.time = now
                    return
            entry.time = now
            self._undo.append(entry)
            self._redo.clear()
            self._trim_locked(self._undo, self._redo)

    def undo(self) -> str | None:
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
            inverse = HistoryEntry(
                entry.label,
                self.layers.selected,
                {key: _copy(getattr(self.session, key)) for key in entry.session},
                {
                    slot: _matching_fields(snapshot_layer(self.layers.layers[slot]), keys)
                    for slot, keys in entry.layers.items()
                },
                whole_session=entry.whole_session,
                effect=entry.effect,
                applied_to=entry.applied_to,
            )
            if entry.whole_session:
                if self._before_session_restore is not None:
                    self._before_session_restore()
                self.session.archive_epoch += 1
                self.layers.selected = entry.selected
            for slot, snapshot in entry.layers.items():
                layer = self.layers.layers[slot]
                restore_layer(layer, snapshot)
                if layer.is_empty:
                    layer.sample_rate = self.layers.sample_rate
            for name, value in entry.session.items():
                setattr(self.session, name, _copy(value))
            self.session.edit_revision += 1
            self.last_changed = entry.paths()
            with self._lock:
                source.pop()
                target.append(inverse)
                self._trim_locked(target, source)
            return entry.label

    def _capture(self, label, slots, *, whole_session=False, coalesce="") -> HistoryEntry:
        return HistoryEntry(
            label=label,
            selected=self.layers.selected,
            session={key: _copy(getattr(self.session, key)) for key in _SESSION_FIELDS} if whole_session else {},
            layers={slot: snapshot_layer(self.layers.layers[slot]) for slot in slots},
            whole_session=whole_session,
            coalesce=coalesce,
        )

    def _held_bytes_locked(self) -> int:
        buffers = {id(buf): buf.nbytes for entry in (*self._undo, *self._redo) for buf in entry.buffers()}
        return sum(buffers.values())

    def _trim_locked(self, recent: list, other: list) -> None:
        # Trim from the far ends, preserving at least the newest entry when
        # only one entry remains so the latest edit stays undoable/redoable.
        while len(recent) + len(other) > self.limit or (self.max_bytes and self._held_bytes_locked() > self.max_bytes):
            if len(recent) > 1:
                recent.pop(0)
            elif other:
                other.pop(0)
            else:
                break
