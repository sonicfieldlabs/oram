"""oram.archive.session — session folder creation, export, and persistence."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from oram.archive.reader import read_archive, stem_hash
from oram.archive.safety import safe_segment
from oram.archive.waveform_text import session_waveform_text
from oram.audio.export import export_mix, export_stem
from oram.audio.layer import LayerManager
from oram.ears.analyzer import analyze_session
from oram.ears.report import save_report
from oram.types import OramSession
from oram_security import redact_text


def _next_session_id(session_dir: Path) -> str:
    """generate the next session ID (oram_NNNN)."""
    numbers = [int(p.name[5:]) for p in session_dir.glob("oram_*") if p.name[5:].isdecimal()]
    # A crash between renames can leave only the previous revision. A
    # fresh Export must never claim its name.
    for path in session_dir.glob(".oram_*.previous"):
        number = path.name.removeprefix(".oram_").removesuffix(".previous")
        if number.isdecimal():
            numbers.append(int(number))
    return f"oram_{max(numbers, default=0) + 1:04d}"


def create_session_folder(
    session: OramSession, layer_manager: LayerManager, session_dir: Path,
    session_id: str | None = None, *, save_current=False, export=False, usage_tracker=None,
) -> Path:
    """Freeze the musical state first. File IO never holds the live edit lock."""
    with layer_manager.edit_lock:
        manager = layer_manager.snapshot()
        frozen = replace(session, layers=manager.layers, selected_layer=manager.selected,
                         commands=list(session.commands))
        if save_current and frozen.archive_folder is not None:
            session_id = frozen.archive_folder.name
        usage = replace(usage_tracker, entries=list(usage_tracker.entries)) if usage_tracker else None
    session_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(session_dir / ".oram-save.lock")):
        folder = _save_session(frozen, manager, session_dir, session_id, usage)
    with layer_manager.edit_lock:
        if not export and frozen.archive_epoch == session.archive_epoch:
            session.id = folder.name
            if save_current:
                session.archive_folder = folder
    return folder


def _recover_previous(folder: Path) -> Path:
    previous = folder.with_name(f".{folder.name}.previous")
    if folder.is_symlink() or previous.is_symlink():
        raise ValueError("invalid session destination")
    if previous.is_dir():
        if not folder.exists():
            previous.rename(folder)
        elif folder.is_dir():
            shutil.rmtree(previous)
    return previous


_UNREADABLE_PREVIOUS_LOCK = threading.Lock()
_UNREADABLE_PREVIOUS: dict[tuple[str, str], tuple[int, int]] = {}
_UNREADABLE_PREVIOUS_MAX = 512


def _previous_mtime_sig(previous: Path) -> tuple[int, int]:
    dir_mtime = previous.stat().st_mtime_ns
    manifest = previous / "session.json"
    try:
        manifest_mtime = manifest.stat().st_mtime_ns
    except OSError:
        manifest_mtime = -1
    return (dir_mtime, manifest_mtime)


def _recover_interrupted(session_dir: Path, name: str | None = None) -> None:
    """Recover a complete archive stranded between the two publication renames."""
    candidates = [session_dir / f".{name}.previous"] if name else session_dir.glob(".*.previous")
    dir_key = str(session_dir.resolve())
    for previous in candidates:
        target = previous.name.removeprefix(".").removesuffix(".previous")
        if not target or target.startswith(".") or target != safe_segment(target, fallback=""):
            continue
        folder = session_dir / target
        cache_key = (dir_key, previous.name)
        try:
            if folder.exists() or not previous.is_dir():
                continue
            sig = _previous_mtime_sig(previous)
            with _UNREADABLE_PREVIOUS_LOCK:
                if _UNREADABLE_PREVIOUS.get(cache_key) == sig:
                    continue
            with FileLock(str(session_dir / ".oram-save.lock")):
                if folder.exists() or folder.is_symlink() or not previous.is_dir():
                    continue
                # Validate the original stems at their native rate. Never replace
                # a current archive or delete an unreadable backup during lookup.
                meta = read_archive(previous, None, 2)[1]
                if meta["session"] == target:
                    previous.rename(folder)
                    with _UNREADABLE_PREVIOUS_LOCK:
                        _UNREADABLE_PREVIOUS.pop(cache_key, None)
                else:
                    with _UNREADABLE_PREVIOUS_LOCK:
                        if len(_UNREADABLE_PREVIOUS) >= _UNREADABLE_PREVIOUS_MAX:
                            _UNREADABLE_PREVIOUS.clear()
                        _UNREADABLE_PREVIOUS[cache_key] = sig
        except (OSError, TypeError, ValueError, RuntimeError, OverflowError):
            try:
                sig = _previous_mtime_sig(previous)
                with _UNREADABLE_PREVIOUS_LOCK:
                    if len(_UNREADABLE_PREVIOUS) >= _UNREADABLE_PREVIOUS_MAX:
                        _UNREADABLE_PREVIOUS.clear()
                    _UNREADABLE_PREVIOUS[cache_key] = sig
            except OSError:
                pass
            continue


def _publish_folder(stage: Path, folder: Path, previous: Path) -> None:
    if not folder.exists():
        stage.rename(folder)
        return
    folder.rename(previous)
    try:
        stage.rename(folder)
    except BaseException:
        previous.rename(folder)
        raise
    shutil.rmtree(previous, ignore_errors=True)


def _save_session(
    session: OramSession,
    layer_manager: LayerManager,
    session_dir: Path,
    session_id: str | None = None,
    usage=None,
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
    previous = _recover_previous(folder)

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
            "schema_version": "3.0",
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "edit_revision": session.edit_revision,
            "selected_layer": layer_manager.selected + 1,
            "generated_bed_id": session.generated_bed_id,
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
                    "take_id": layer.take_id,
                    "audio_id": layer.audio_id,
                    "parent_take_id": layer.parent_take_id,
                    "unresolved_parent_layer_id": layer.unresolved_parent_layer_id,
                    "frames": layer.length_samples,
                    "sha256": stem_hash(stems_dir / stem_names[layer.slot]),
                    "inpaint_regions": layer.inpaint_regions,
                    "listening_route": layer.listening_route.value,
                    "generation_engine": layer.generation_engine.value,
                    "engine_provider": layer.engine_provider,
                    "generation_model": layer.generation_model,
                    "source_type": (
                        layer.source_type.value
                        if hasattr(layer.source_type, 'value')
                        else str(layer.source_type)
                    ),
                    "parent_layer_id": layer.live_parent_id(layer_manager.layers),
                    "generation_depth": layer.generation_depth,
                    "generation_prompt": redact_text(layer.generation_prompt),
                    "name": layer.name,
                    "stem": stem_names.get(layer.slot),
                    "duration_seconds": layer.duration_seconds,
                    "muted": layer.muted,
                    "playback": {
                        "volume": layer.volume, "pan": layer.pan, "solo": layer.solo,
                        "speed": layer.speed, "reverse": layer.reverse, "one_shot": layer.one_shot,
                        "pitch_semitones": layer.pitch_semitones, "filter_type": layer.filter_type,
                        "filter_cutoff_hz": layer.filter_cutoff_hz, "reverb_amount": layer.reverb_amount,
                        "grain_density": layer.grain_density, "grain_size_ms": layer.grain_size_ms,
                        "grain_jitter": layer.grain_jitter,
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
            json.dump(session_data, f, indent=2, allow_nan=False)

        # write commands.log
        from oram.archive.log import write_command_log
        write_command_log(session.commands, tmp_dir / "commands.log")

        # write lineage.json — the sonic genealogy of this state
        from oram.archive.lineage import save_lineage
        save_lineage(layer_manager.layers, tmp_dir / "lineage.json")

        if usage is not None:
            usage.save(tmp_dir / "usage.json")

        if folder.exists():
            # Retain the complete previous revision until the replacement is published.
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("invalid session destination")
            for item in folder.iterdir():
                if not (tmp_dir / item.name).exists():
                    if item.is_dir() and not item.is_symlink():
                        shutil.copytree(item, tmp_dir / item.name, symlinks=True)
                    else:
                        shutil.copy2(item, tmp_dir / item.name, follow_symlinks=False)
        _publish_folder(tmp_dir, folder, previous)
        tmp_dir = None  # prevent cleanup since rename succeeded

    finally:
        # clean up temp dir if rename failed
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return folder


def refresh_session_folder(folder: Path) -> Path:
    folder = Path(folder)
    with FileLock(str(folder.parent / ".oram-save.lock")):
        previous = _recover_previous(folder)
        if not (folder / "session.json").is_file():
            raise FileNotFoundError(f"missing session.json: {folder}")
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".oram_refresh_") as scratch:
            stage = Path(scratch) / "archive"
            shutil.copytree(folder, stage, symlinks=True)
            _refresh_session(stage)
            _publish_folder(stage, folder, previous)
    return folder


MAX_LISTED_SESSIONS = 200


def list_sessions(session_dir: Path, limit: int = MAX_LISTED_SESSIONS) -> list[dict]:
    """Saved sessions in ``session_dir``, newest first.

    Folders without a readable session.json (and hidden staging folders) are
    skipped.
    """
    session_dir = Path(session_dir)
    if limit <= 0 or not session_dir.is_dir():
        return []
    _recover_interrupted(session_dir)
    manifests = []
    for folder in session_dir.iterdir():
        try:
            path = folder / "session.json"
            if folder.name.startswith(".") or folder.is_symlink() or path.is_symlink() or not path.is_file():
                continue
            manifests.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    found = []
    for _, path in sorted(manifests, reverse=True):
        folder = path.parent
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("layers"), list):
                continue
            layers = data["layers"]
            durations = [float(layer.get("duration_seconds") or 0) for layer in layers if isinstance(layer, dict)]
            if len(durations) != len(layers) or any(not math.isfinite(d) or d < 0 for d in durations):
                continue
            found.append({
                "name": folder.name,
                "scene": str(data.get("scene") or folder.name),
                "date": str(data.get("date") or ""),
                "saved_at": str(data.get("saved_at") or data.get("date") or ""),
                "sample_rate": int(data.get("sample_rate") or 44100),
                "layers": len(layers),
                "duration_seconds": round(max(durations, default=0.0), 3),
                "path": str(folder),
            })
        except (OSError, TypeError, ValueError, OverflowError):
            continue
        if len(found) == limit:
            break
    return found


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
    if not folder.exists():
        _recover_interrupted(session_dir, name)
    if not (folder / "session.json").is_file():
        raise FileNotFoundError(f"no saved session named {name}")
    return folder


def load_session_folder(folder: Path, manager: LayerManager, *, resample: bool = False) -> dict:
    """Validate and convert the entire archive before publishing any of it."""
    staged, meta = read_archive(folder, manager.sample_rate, manager.channels, resample=resample)
    staged.prepare_fast_playback()
    from oram.service.history import restore_layer, snapshot_layer

    with manager.edit_lock:
        if manager._capture is not None or manager.sample_rate != staged.sample_rate:
            raise ValueError("destination changed during load")
        for live, loaded in zip(manager.layers, staged.layers, strict=True):
            restore_layer(live, snapshot_layer(loaded), prepared=loaded._aa_cache)
        manager.selected = staged.selected
    return meta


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
