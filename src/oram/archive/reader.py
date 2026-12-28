"""Validate session archives and convert source-frame coordinates on private layers."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from oram.archive.log import read_command_log
from oram.archive.safety import safe_segment
from oram.audio.layer import LayerManager
from oram.audio.resample import ensure_stereo_float32
from oram.types import (
    CommandLogEntry,
    GenerationEngine,
    Layer,
    LayerMode,
    LayerState,
    ListeningRoute,
    LooperParams,
    SamplerParams,
    SourceType,
)
from oram_security import redact_mapping, redact_text


def stem_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _number(value, low=None, high=None):
    if (
        type(value) not in (float, int)
        or not math.isfinite(value)
        or (low is not None and value < low)
        or (high is not None and value > high)
    ):
        raise ValueError("invalid numeric playback setting")
    return value


def _integer(value, low=0, high=None):
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError("invalid archive position or index")
    return value


def _flag(value):
    if type(value) is not bool:
        raise ValueError("invalid playback flag")
    return value


def _text(value):
    if not isinstance(value, str):
        raise ValueError("invalid archive text")
    return value


def _params(cls, values):
    """Read known fields only. Legacy samplers also saved unused ADSR data."""
    if not isinstance(values, dict):
        raise ValueError("invalid playback settings")
    result = cls()
    for item in fields(result):
        if item.name in values:
            value = values[item.name]
            if isinstance(item.default, bool):
                value = _flag(value)
            setattr(result, item.name, value)
    return result


def _settings(layer: Layer, meta: dict, rate: int, frames: int) -> None:
    playback = meta.get("playback", {})
    if not isinstance(playback, dict):
        raise ValueError("invalid playback settings")
    layer.volume = _number(playback.get("volume", 1.0), 0, 2)
    layer.pan = _number(playback.get("pan", 0.0), -1, 1)
    layer.speed = _number(playback.get("speed", 1.0), 0.01, 4)
    for key in (
        "pitch_semitones",
        "filter_cutoff_hz",
        "reverb_amount",
        "grain_density",
        "grain_size_ms",
        "grain_jitter",
    ):
        if playback.get(key) is not None:
            setattr(layer, key, _number(playback[key]))
    if playback.get("filter_type") is not None:
        layer.filter_type = _text(playback["filter_type"])
    layer.one_shot = _flag(playback.get("one_shot", False))
    layer.solo = _flag(playback.get("solo", False))
    layer.reverse = _flag(playback.get("reverse", False))
    layer.layer_mode = LayerMode(playback.get("layer_mode", layer.layer_mode.value))
    loop = layer.looper = _params(LooperParams, playback.get("looper", {}))
    sampler = layer.sampler = _params(SamplerParams, playback.get("sampler", {}))
    _number(sampler.transpose, -120, 120)
    _number(sampler.fine_tune, -1200, 1200)

    def convert(value):
        return (_integer(value) * layer.sample_rate + rate // 2) // rate

    def region(start, end, *, sentinel=True):
        # Some legacy files have out-of-range points after a destructive trim.
        # Validate direction before rounding, then keep at least one frame.
        start, end = _integer(start), _integer(end)
        if (end or not sentinel) and end <= start:
            raise ValueError("invalid archive region")
        lo = min(convert(start), layer.length_samples - 1)
        if not end and sentinel:
            return lo, 0
        hi = layer.length_samples if end == frames else min(convert(end), layer.length_samples)
        return lo, max(lo + 1, hi)

    loop.start_offset, loop.end_offset = region(loop.start_offset, loop.end_offset)
    sampler.start_point, sampler.end_point = region(sampler.start_point, sampler.end_point)
    loop.fade_in_samples = convert(loop.fade_in_samples)
    loop.fade_out_samples = convert(loop.fade_out_samples)
    LayerManager._clamp_loop_fades(layer)
    for pair in (meta.get("inpaint_regions") or []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid inpaint region")
        layer.inpaint_regions.append(region(*pair, sentinel=False))


def _stem_path(folder: Path, meta: dict, slot: int) -> Path:
    stems = folder / "stems"
    if stems.is_symlink():
        raise ValueError("stem outside archive")
    if meta.get("stem"):
        name = _text(meta["stem"])
        if Path(name).name != name:
            raise ValueError("stem outside archive")
        path = stems / name
    else:
        fallback = f"layer_{slot}"
        name = safe_segment(meta.get("name") or fallback, fallback=fallback)
        path = stems / f"{name}.wav"
        if not path.exists():
            path = stems / f"{fallback}.wav"
    if path.is_symlink():
        raise ValueError("stem outside archive")
    if not path.is_file():
        raise FileNotFoundError(f"missing stem for layer {slot}")
    return path


def _load_layer(layer: Layer, meta: dict, stem: Path, *, resample: bool, version: int, archive_rate: int):
    # Hash and decode the same file even if another process publishes a
    # newer revision under this path between the two reads.
    with stem.open("rb") as source:
        if version == 3:
            if hashlib.file_digest(source, "sha256").hexdigest() != meta.get("sha256"):
                raise ValueError(f"stem checksum mismatch: {stem.name}")
            source.seek(0)
        audio, rate = sf.read(source, dtype="float32", always_2d=True)
    frames = len(audio)
    if version == 3 and (rate != archive_rate or frames != meta.get("frames")):
        raise ValueError("stem header mismatch")
    if not frames or not np.isfinite(audio).all():
        raise ValueError("empty or non-finite stem")
    if rate != layer.sample_rate and not resample:
        raise ValueError(f"stem sample rate mismatch: {stem}")
    audio = ensure_stereo_float32(audio, rate, layer.sample_rate, normalize_peak=False)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("invalid converted stem")
    audio.setflags(write=False)
    layer.buffer = audio
    layer.duration_seconds = len(audio) / layer.sample_rate
    layer.take_id = _text(meta.get("take_id") or uuid.uuid4().hex)
    layer.audio_id = _text(meta.get("audio_id") or uuid.uuid4().hex) if rate == layer.sample_rate else uuid.uuid4().hex
    layer.name = _text(meta.get("name") or layer.name)
    layer.muted = _flag(meta.get("muted", False))
    layer.state = LayerState.MUTED if layer.muted else LayerState.ACTIVE
    layer.source_type = SourceType(meta.get("source_type", "recorded"))
    layer.is_generated = layer.source_type == SourceType.GENERATED
    layer.generation_depth = _integer(meta.get("generation_depth", 0))
    layer.parent_layer_id = _text(meta.get("parent_layer_id") or "") or None
    layer.parent_take_id = _text(meta.get("parent_take_id") or "") or None
    layer.unresolved_parent_layer_id = _text(meta.get("unresolved_parent_layer_id") or "") or None
    layer.generation_prompt = redact_text(_text(meta.get("generation_prompt") or "")) or None
    layer.listening_route = ListeningRoute(meta.get("listening_route", "hybrid"))
    layer.generation_engine = GenerationEngine(meta.get("generation_engine", "auto"))
    layer.engine_provider = _text(meta.get("engine_provider", ""))
    layer.generation_model = _text(meta.get("generation_model", ""))
    effects = meta.get("effects", [])
    if not isinstance(effects, list):
        raise ValueError("invalid effect list")
    layer.effects_applied = [_text(effect) for effect in effects]
    _settings(layer, meta, rate, frames)


def _commands(folder, raw_commands, created):
    """Preserve saved command times. Older archives may have only plain text."""
    log = folder / "commands.log"
    if log.is_file() and not log.is_symlink():
        try:
            records = [
                CommandLogEntry(
                    datetime.fromisoformat(entry["time"]),
                    redact_text(entry.get("raw")),
                    redact_mapping(entry["action"]),
                    _text(entry["status"]),
                    redact_text(entry.get("message", "")),
                )
                for entry in read_command_log(log)
            ]
            if [cmd.raw_text for cmd in records if cmd.raw_text] == raw_commands:
                return records
        except (KeyError, TypeError, ValueError, AttributeError, OSError):
            pass
    return [CommandLogEntry(created, redact_text(_text(cmd)), {}, "archived") for cmd in raw_commands]


def read_archive(folder: Path, sample_rate: int | None, channels: int, *, resample=False) -> tuple[LayerManager, dict]:
    folder = Path(folder)
    manifest = folder / "session.json"
    if folder.is_symlink() or manifest.is_symlink():
        raise ValueError("invalid session destination")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("layers"), list):
        raise ValueError("invalid session.json")
    version = int(str(data.get("schema_version", "1")).split(".")[0])
    if version not in (1, 2, 3):
        raise ValueError("unsupported session schema")
    archive_rate = _integer(data.get("sample_rate", sample_rate), 1)
    staged = LayerManager(archive_rate if sample_rate is None else sample_rate, channels)
    slots, take_ids, stems = set(), set(), set()
    ids = {}
    for meta in data["layers"]:
        if not isinstance(meta, dict):
            raise ValueError("invalid archive layer")
        slot = _integer(meta.get("id"), 1, len(staged.layers))
        layer = staged.layers[slot - 1]
        previous_id = _text(meta.get("layer_id") or layer.id)
        stem = _stem_path(folder, meta, slot)
        if slot in slots or previous_id in ids or stem in stems:
            raise ValueError("duplicate layer or stem")
        _load_layer(layer, meta, stem, resample=resample, version=version, archive_rate=archive_rate)
        if layer.take_id in take_ids:
            raise ValueError("duplicate take")
        ids[previous_id] = layer
        slots.add(slot)
        stems.add(stem)
        take_ids.add(layer.take_id)
    for layer in staged.layers:
        reference = layer.parent_layer_id
        parent = ids.get(reference)
        # Pre-3.0 manifests reference the source slot. Bind it once, before
        # another recording can occupy the same slot.
        layer.parent_layer_id = None
        if parent is not None and parent is not layer:
            if layer.parent_take_id is None:
                layer.parent_take_id = parent.take_id
            if layer.parent_take_id == parent.take_id:
                layer.parent_layer_id = parent.id
                layer.unresolved_parent_layer_id = None
        elif reference and layer.parent_take_id is None:
            # Missing and self-referencing slots cannot establish a source
            # take. Preserve the historical reference without following it.
            layer.unresolved_parent_layer_id = reference
    staged.selected = _integer(data.get("selected_layer", 1), 1, len(staged.layers)) - 1
    bed = data.get("generated_bed_id")
    if bed is not None:
        _integer(bed, 0, len(staged.layers) - 1)
    bpm = data.get("bpm")
    if bpm is not None:
        _number(bpm, 0)
    date = data.get("date")
    created = datetime.fromisoformat(_text(date)) if date else datetime.now(timezone.utc)
    raw_commands = data.get("commands", [])
    if not isinstance(raw_commands, list):
        raise ValueError("invalid command list")
    return staged, {
        "session": _text(data.get("session") or folder.name),
        "scene": _text(data.get("scene") or folder.name),
        "bpm": bpm,
        "date": date,
        "created_at": created,
        "sample_rate": archive_rate,
        "layers": len(slots),
        "generated_bed_id": bed,
        "edit_revision": _integer(data.get("edit_revision", 0)),
        "commands": _commands(folder, raw_commands, created),
    }
