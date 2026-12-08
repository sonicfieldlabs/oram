"""oram.archive.session — session folder creation, export, and persistence."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import soundfile as sf
from filelock import FileLock

from oram.archive.safety import safe_segment
from oram.archive.waveform_text import session_waveform_text
from oram.audio.export import export_mix, export_stem
from oram.audio.layer import LayerManager
from oram.ears.analyzer import analyze_session
from oram.ears.report import save_report
from oram.types import LayerMode, LooperParams, OramSession, SamplerParams, SourceType
from oram_security import redact_text


def _dataclass_from(cls, values):
    """Build a dataclass from saved values, skipping keys it no longer has."""
    names = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in dict(values or {}).items() if key in names})



def _next_session_id(session_dir: Path) -> str:
    """generate the next session ID (oram_NNNN)."""
    numbers = [int(p.name[5:]) for p in session_dir.glob("oram_*") if p.name[5:].isdigit()]
    return f"oram_{max(numbers, default=0) + 1:04d}"


def create_session_folder(session: OramSession, layer_manager: LayerManager, session_dir: Path,
                          session_id: str | None = None) -> Path:
    session_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(session_dir / ".oram-save.lock")):
        return _save_session(session, layer_manager, session_dir, session_id)


def _save_session(
    session: OramSession,
    layer_manager: LayerManager,
    session_dir: Path,
    session_id: str | None = None,
) -> Path:
    """create a complete session archive folder.

    creates:
      session_dir/session_id/
        mix.wav
        stems/layer_N.wav
        session.json
        commands.log
        waveform.txt
        listening_report.md
    """
    if session_id is None:
        session_id = _next_session_id(session_dir)

    session_id = safe_segment(session_id, fallback="oram_unnamed")
    session.id = session_id
    folder = session_dir / session_id
    previous = session_dir / f".{session_id}.previous"
    if previous.is_dir() and not folder.exists():
        previous.rename(folder)
    if previous.exists() and folder.is_dir():
        shutil.rmtree(previous)

    # atomic write: build in a temp dir, then swap
    session_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = None
    try:
        tmp_dir = Path(tempfile.mkdtemp(
            prefix=f".oram_{session_id}_",
            dir=str(session_dir),
        ))

        # export mix
        export_mix(layer_manager, tmp_dir / "mix.wav", session.sample_rate)

        # export stems — remember each layer's stem filename so refresh can
        # re-import renamed layers instead of silently dropping them
        stems_dir = tmp_dir / "stems"
        stems_dir.mkdir(exist_ok=True)
        stem_names: dict[int, str] = {}
        for layer in layer_manager.layers:
            if not layer.is_empty:
                stem_name = f"layer_{layer.slot + 1}.wav"
                stem_names[layer.slot] = stem_name
                export_stem(layer_manager, layer.slot + 1, stems_dir / stem_name, session.sample_rate)

        # write text waveform and listening report
        (tmp_dir / "waveform.txt").write_text(
            session_waveform_text(layer_manager.layers, width=40) + "\n",
            encoding="utf-8",
        )
        report = analyze_session(session)
        save_report(report, tmp_dir / "listening_report.md", date=session.created_at)

        # write session.json — §5.1: schema versioning
        session_data = {
            "schema_version": "2.2",
            "session": session_id,
            "date": session.created_at.isoformat(),
            "scene": session.scene,
            "sample_rate": session.sample_rate,
            "bpm": session.bpm,
            "inputs": ["microphone"],
            "layers": [
                {
                    "id": layer.slot + 1,
                    "layer_id": layer.id,
                    "source_type": (
                        layer.source_type.value
                        if hasattr(layer.source_type, 'value')
                        else str(layer.source_type)
                    ),
                    "parent_layer_id": layer.parent_layer_id,
                    "generation_depth": layer.generation_depth,
                    "generation_prompt": redact_text(layer.generation_prompt),
                    "name": layer.name,
                    "stem": stem_names.get(layer.slot),
                    "duration_seconds": layer.duration_seconds,
                    "muted": layer.muted,
                    "playback": {
                        "volume": layer.volume, "pan": layer.pan, "solo": layer.solo,
                        "speed": layer.speed, "reverse": layer.reverse,
                        "layer_mode": layer.layer_mode.value,
                        "looper": asdict(layer.looper), "sampler": asdict(layer.sampler),
                    },
                    "effects": layer.effects_applied,
                }
                for layer in layer_manager.layers
                if not layer.is_empty
            ],
            "commands": [
                redact_text(cmd.raw_text) for cmd in session.commands if cmd.raw_text
            ],
            "outputs": {
                "mix": "mix.wav",
                "stems": "stems/",
                "waveform": "waveform.txt",
                "listening_report": "listening_report.md",
            },
        }

        with open(tmp_dir / "session.json", "w", encoding="utf-8") as f:
            json.dump(session_data, f, indent=2)

        # write commands.log
        from oram.archive.log import write_command_log
        write_command_log(session.commands, tmp_dir / "commands.log")

        # write lineage.json — the sonic genealogy of this state
        from oram.archive.lineage import save_lineage
        save_lineage(layer_manager.layers, tmp_dir / "lineage.json")

        if folder.exists():
            # Retain the complete previous revision until the replacement is published.
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("invalid session destination")
            for item in folder.iterdir():
                if not (tmp_dir / item.name).exists():
                    if item.is_dir():
                        shutil.copytree(item, tmp_dir / item.name, symlinks=True)
                    else:
                        shutil.copy2(item, tmp_dir / item.name, follow_symlinks=False)
            folder.rename(previous)
            try:
                tmp_dir.rename(folder)
            except BaseException:
                previous.rename(folder)
                raise
            shutil.rmtree(previous)
        else:
            tmp_dir.rename(folder)
        tmp_dir = None  # prevent cleanup since rename succeeded

    finally:
        # clean up temp dir if rename failed
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return folder


def refresh_session_folder(folder: Path) -> Path:
    folder = Path(folder)
    with FileLock(str(folder.parent / ".oram-save.lock")):
        previous = folder.parent / f".{folder.name}.previous"
        if previous.is_dir() and not folder.exists():
            previous.rename(folder)
        return _refresh_session(folder)


MAX_LISTED_SESSIONS = 200


def list_sessions(session_dir: Path, limit: int = MAX_LISTED_SESSIONS) -> list[dict]:
    """Saved sessions in ``session_dir``, newest first.

    Folders without a readable session.json (and hidden staging folders) are
    skipped.
    """
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        return []
    found = []
    for folder in session_dir.iterdir():
        if folder.name.startswith(".") or folder.is_symlink() or not folder.is_dir():
            continue
        try:
            data = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        layers = data.get("layers") if isinstance(data.get("layers"), list) else []
        found.append({
            "name": folder.name,
            "scene": str(data.get("scene") or folder.name),
            "date": str(data.get("date") or ""),
            "sample_rate": data.get("sample_rate"),
            "layers": len(layers),
            "duration_seconds": round(max(
                (float(meta.get("duration_seconds") or 0.0) for meta in layers if isinstance(meta, dict)),
                default=0.0,
            ), 3),
            "path": str(folder),
            "_mtime": (folder / "session.json").stat().st_mtime,
        })
    found.sort(key=lambda item: (item["date"], item["_mtime"]), reverse=True)
    for item in found:
        del item["_mtime"]
    return found[:max(0, int(limit))]


def resolve_session_folder(session_dir: Path, name: str) -> Path:
    """The archive called ``name`` directly inside ``session_dir``.

    ``latest`` (or ``last``) picks the newest one. Anything that would leave
    the session folder is refused.
    """
    session_dir = Path(session_dir)
    name = (name or "").strip()
    if name.lower() in ("latest", "last"):
        sessions = list_sessions(session_dir, limit=1)
        if not sessions:
            raise FileNotFoundError("no saved sessions")
        name = sessions[0]["name"]
    if not name or name != safe_segment(name, fallback="") or name.startswith("."):
        raise ValueError("invalid session name")
    folder = session_dir / name
    if folder.is_symlink() or not folder.resolve().parent == session_dir.resolve():
        raise ValueError("invalid session name")
    if not (folder / "session.json").is_file():
        raise FileNotFoundError(f"no saved session named {name}")
    return folder


def load_session_folder(folder: Path, manager: LayerManager, *, resample: bool = False) -> dict:
    """Read an archive's stems and layer settings into ``manager``.

    ``manager`` should be fresh. Stems recorded at a different rate than the
    manager's are resampled when ``resample`` is set and refused otherwise.
    Returns the archive's session metadata (``session``, ``scene``, ``bpm``,
    ``date``, ``sample_rate``, ``layers``).
    """
    folder = Path(folder)
    session_json = folder / "session.json"
    if not session_json.exists():
        raise FileNotFoundError(f"missing session.json: {session_json}")

    data = json.loads(session_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("invalid session.json")
    sample_rate = int(manager.sample_rate)
    stems_dir = folder / "stems"
    loaded = 0
    for meta in data.get("layers") or []:
        slot_number = meta.get("id")
        if not isinstance(slot_number, int) or not 1 <= slot_number <= len(manager.layers):
            raise ValueError("invalid archive layer slot")

        # locate this layer's stem: recorded filename first, then the
        # current naming scheme, then the legacy layer_N pattern
        candidates = []
        if meta.get("stem"):
            candidates.append(stems_dir / str(meta["stem"]))
        if meta.get("name"):
            candidates.append(
                stems_dir / f"{safe_segment(str(meta['name']), fallback=f'layer_{slot_number}')}.wav"
            )
        candidates.append(stems_dir / f"layer_{slot_number}.wav")
        stem = candidates[0] if meta.get("stem") else next((c for c in candidates if c.exists()), None)
        if stem is None or not stem.is_file():
            raise FileNotFoundError(f"missing stem for layer {slot_number}")
        if not stem.resolve().is_relative_to(folder.resolve() / "stems"):
            raise ValueError("stem outside archive")

        audio, sr = sf.read(str(stem), dtype="float32", always_2d=True)
        if int(sr) != sample_rate:
            if not resample:
                raise ValueError(f"stem sample rate mismatch: {stem}")
            from oram.audio.resample import ensure_stereo_float32

            audio = ensure_stereo_float32(audio, int(sr), sample_rate, normalize_peak=False)
        layer = manager.layers[slot_number - 1]
        manager.assign_buffer(layer, audio)
        if meta.get("name"):
            layer.name = str(meta["name"])
        playback = meta.get("playback", {})
        layer.id = meta.get("layer_id", layer.id)
        for key in ("volume", "pan", "solo", "speed", "reverse"):
            if key in playback:
                setattr(layer, key, playback[key])
        layer.layer_mode = LayerMode(playback.get("layer_mode", layer.layer_mode.value))
        layer.looper = _dataclass_from(LooperParams, playback.get("looper", {}))
        # older sessions also carry sampler fields ORAM never used
        # (mode, adsr, polyphony...): ignore unknown keys
        layer.sampler = _dataclass_from(SamplerParams, playback.get("sampler", {}))
        layer.muted = bool(meta.get("muted", False))
        layer.effects_applied = list(meta.get("effects", []))
        # restore source type from stored metadata
        st = meta.get("source_type", "recorded")
        try:
            layer.source_type = SourceType(st)
        except ValueError:
            layer.source_type = SourceType.RECORDED
        layer.is_generated = layer.source_type == SourceType.GENERATED
        layer.parent_layer_id = meta.get("parent_layer_id")
        layer.generation_depth = int(meta.get("generation_depth", 0))
        layer.generation_prompt = meta.get("generation_prompt")
        loaded += 1
    return {
        "session": data.get("session") or folder.name,
        "scene": data.get("scene") or folder.name,
        "bpm": data.get("bpm"),
        "date": data.get("date"),
        "sample_rate": int(data.get("sample_rate") or sample_rate),
        "layers": loaded,
    }


def _refresh_session(folder: Path) -> Path:
    """rebuild derived files for an existing session archive.

    This is used by the CLI `oram export SESSION_PATH` command. It loads stems
    from the archive, rerenders `mix.wav`, and regenerates text metadata.
    """
    folder = Path(folder)
    session_json = folder / "session.json"
    if not session_json.exists():
        raise FileNotFoundError(f"missing session.json: {session_json}")

    data = json.loads(session_json.read_text(encoding="utf-8"))
    sample_rate = int(data.get("sample_rate") or 44100)
    manager = LayerManager(sample_rate=sample_rate, channels=2)
    meta = load_session_folder(folder, manager)
    session = OramSession(
        id=meta["session"],
        scene=meta["scene"],
        sample_rate=sample_rate,
        bpm=meta["bpm"],
    )
    if meta["date"]:
        session.created_at = datetime.fromisoformat(meta["date"])

    session.layers = manager.layers
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        stage = Path(scratch)
        export_mix(manager, stage / "mix.wav", sample_rate)
        (stage / "waveform.txt").write_text(session_waveform_text(manager.layers) + "\n", encoding="utf-8")
        save_report(analyze_session(session), stage / "listening_report.md", date=session.created_at)
        for artifact in stage.iterdir():
            artifact.replace(folder / artifact.name)
    return folder
