"""Persistent generated sound library with WAV files and SQLite index."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from oram.audio.publication import publish_audio, stage_audio


def default_library_root() -> Path:
    override = os.environ.get("ORAM_LIBRARY_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / "Music" / "ORAM Library"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_COLUMNS = (
    "id, created_at, provider, model, prompt, duration_seconds, "
    "sample_rate, format, source, tags_json, session_id, favorite, path, settings_json"
)
MAX_PAGE = 500


def _sound_id() -> str:
    return f"oram_sound_{uuid.uuid4().hex[:12]}"


@dataclass
class SoundRecord:
    id: str
    created_at: str
    provider: str
    model: str
    prompt: str
    duration_seconds: float
    sample_rate: int
    format: str = "wav"
    source: str = "generated"
    tags: list[str] = field(default_factory=list)
    session_id: str | None = None
    favorite: bool = False
    path: str = ""
    settings: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "provider": self.provider,
            "model": self.model,
            "prompt": self.prompt,
            "duration_seconds": self.duration_seconds,
            "sample_rate": self.sample_rate,
            "format": self.format,
            "source": self.source,
            "tags": list(self.tags),
            "session_id": self.session_id,
            "favorite": self.favorite,
            "path": self.path,
            "settings": dict(self.settings),
        }


class OramLibrary:
    """Local durable storage for generated ORAM sounds."""

    def __init__(self, root: Path | None = None):
        self.root = (root or default_library_root()).expanduser()
        self.root = self.root.resolve()
        self.trash = self.root / "Trash"
        self.sessions_dir = self.root / "Sessions"
        self.sounds_dir = self.root / "Sounds"
        self.database_dir = self.root / "Database"
        self.exports_dir = self.root / "Exports"
        self.db_path = self.database_dir / "oram.sqlite"
        self.ensure()

    def ensure(self) -> None:
        for path in (self.sessions_dir, self.sounds_dir, self.database_dir, self.exports_dir):
            path.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sounds (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    duration_seconds REAL NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    format TEXT NOT NULL,
                    source TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    session_id TEXT,
                    favorite INTEGER NOT NULL DEFAULT 0,
                    path TEXT NOT NULL
                )
                """
            )
            if "settings_json" not in {row[1] for row in conn.execute("PRAGMA table_info(sounds)")}:
                conn.execute("ALTER TABLE sounds ADD COLUMN settings_json TEXT DEFAULT '{}'")
            conn.execute("CREATE INDEX IF NOT EXISTS sounds_created ON sounds (created_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS sounds_page ON sounds (created_at DESC, id DESC)")
            user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            needs_migration = user_version < 1
            if not needs_migration:
                sample = conn.execute("SELECT path FROM sounds LIMIT 1").fetchone()
                if sample and (not sample[0].startswith("Sounds/") or "/Sounds/" in sample[0]):
                    needs_migration = True
            if needs_migration:
                self._migrate_paths(conn)
                conn.execute("PRAGMA user_version = 1")
            self._recover_deletes(conn)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """A connection that commits on success and is always closed."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ── paths ──
    #
    # Rows store paths relative to the library root so the whole library can
    # be moved or synced. Older rows hold absolute paths; they are rewritten
    # on open, and any that still point elsewhere are rebased onto Sounds/.

    def _relative_path(self, path: str | Path) -> str:
        path = Path(path)
        if not path.is_absolute():
            return path.as_posix()
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            pass
        parts = path.parts
        if "Sounds" in parts:
            index = len(parts) - 1 - parts[::-1].index("Sounds")
            return Path(*parts[index:]).as_posix()
        return str(path)

    def _absolute_path(self, stored: str) -> Path:
        path = Path(stored)
        return path if path.is_absolute() else self.root / path

    def _migrate_paths(self, conn: sqlite3.Connection) -> None:
        # A v0.4.3 relative root can itself start with "Sounds/", e.g.
        # Sounds/Library/Sounds/2026/12/<id>/sound.wav. Skip only simple paths.
        rows = conn.execute(
            "SELECT id, path FROM sounds WHERE path NOT LIKE 'Sounds/%' OR instr(path, '/Sounds/') > 0"
        ).fetchall()
        for sound_id, stored in rows:
            relative = self._relative_path(stored)
            # v0.4.3 stored the supplied root verbatim, even for relative
            # library locations. Rebase only a complete managed asset.
            parts = Path(stored).parts
            if len(parts) >= 5 and parts[-5] == "Sounds" and parts[-2:] == (sound_id, "sound.wav"):
                candidate = Path(*parts[-5:])
                if self._owned(self.root / candidate, sound_id):
                    relative = candidate.as_posix()
            if relative != stored:
                conn.execute("UPDATE sounds SET path = ? WHERE id = ?", (relative, sound_id))

    def _folder_for(self, sound_id: str, created_at: datetime) -> Path:
        return self.sounds_dir / f"{created_at.year:04d}" / f"{created_at.month:02d}" / sound_id

    def store_sound(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        prompt: str,
        provider: str,
        model: str,
        source: str = "generated",
        tags: list[str] | None = None,
        session_id: str | None = None,
        sound_id: str | None = None,
        settings: dict | None = None,
        original: tuple[np.ndarray, int] | None = None,
    ) -> SoundRecord:
        """Write generated audio and metadata to the library."""

        created = _utc_now()
        sid = sound_id or _sound_id()
        if Path(sid).name != sid or sid in {".", ".."}:
            raise ValueError("invalid sound ID")
        folder = self._folder_for(sid, created)
        folder.parent.mkdir(parents=True, exist_ok=True)

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 1:
            audio = np.column_stack([audio, audio])
        elif audio.ndim == 2 and audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        sound_path = folder / "sound.wav"

        duration = float(audio.shape[0] / sample_rate) if sample_rate else 0.0
        record = SoundRecord(
            id=sid,
            created_at=created.isoformat(),
            provider=provider,
            model=model,
            prompt=prompt,
            duration_seconds=round(duration, 4),
            sample_rate=int(sample_rate),
            tags=tags or [],
            session_id=session_id,
            path=str(sound_path),
            settings=settings or {},
        )

        with tempfile.TemporaryDirectory(dir=folder.parent) as temporary:
            stage = Path(temporary) / "sound"
            stage.mkdir()
            if original is not None:
                sf.write(stage / "original.wav", original[0], original[1], subtype="FLOAT")
            edit = (settings or {}).get("normalization", {}).get("policy") in {"inpaint", "continue"}
            sf.write(stage / "sound.wav", audio, sample_rate, subtype="FLOAT" if edit else "PCM_24")
            self._write_metadata(stage, record.as_dict())
            (stage / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
            (stage / "waveform.txt").write_text(_waveform_text(audio) + "\n", encoding="utf-8")
            moved = False
            try:
                with self._db() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if folder.exists():
                        raise FileExistsError(folder)
                    self._insert(conn, record)
                    stage.rename(folder)
                    moved = True
            except BaseException:
                if moved:
                    folder.rename(stage)
                raise
        return record

    def _insert(self, conn, record: SoundRecord) -> None:
        conn.execute(
            """
            INSERT INTO sounds
            (id, created_at, provider, model, prompt, duration_seconds, sample_rate,
             format, source, tags_json, session_id, favorite, path, settings_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.created_at,
                record.provider,
                record.model,
                record.prompt,
                record.duration_seconds,
                record.sample_rate,
                record.format,
                record.source,
                json.dumps(record.tags),
                record.session_id,
                1 if record.favorite else 0,
                self._relative_path(record.path),
                json.dumps(record.settings),
            ),
        )

    @staticmethod
    def _filter(query: str | None, favorites: bool) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        text = (query or "").strip()
        if text:
            pattern = "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            clauses.append(
                "(prompt LIKE ? ESCAPE '\\' OR tags_json LIKE ? ESCAPE '\\'"
                " OR provider LIKE ? ESCAPE '\\' OR model LIKE ? ESCAPE '\\')"
            )
            params.extend([pattern] * 4)
        if favorites:
            clauses.append("favorite = 1")
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def list_sounds(
        self,
        limit: int = 200,
        offset: int = 0,
        *,
        query: str | None = None,
        favorites: bool = False,
        before: tuple[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Newest first, one page at a time."""
        limit = max(1, min(MAX_PAGE, int(limit)))
        offset = max(0, int(offset))
        where, params = self._filter(query, favorites)
        if before is not None:
            where += (" AND " if where else " WHERE ") + "(created_at, id) < (?, ?)"
            params.extend(before)
            offset = 0
        with self._db() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM sounds{where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [self._row_to_record(row).as_dict() for row in rows]

    def count_sounds(self, *, query: str | None = None, favorites: bool = False) -> int:
        where, params = self._filter(query, favorites)
        with self._db() as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM sounds{where}", params).fetchone()[0])

    def get_sound(self, sound_id: str) -> dict[str, Any] | None:
        with self._db() as conn:
            row = conn.execute(f"SELECT {_COLUMNS} FROM sounds WHERE id = ?", (sound_id,)).fetchone()
        return self._row_to_record(row).as_dict() if row else None

    def _write_metadata(self, folder, record):
        content = {**record, "path": self._relative_path(record["path"])}
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "metadata.json"
            path.write_text(json.dumps(content, indent=2), encoding="utf-8")
            path.replace(folder / "metadata.json")

    def _owned(self, path, sid):
        folder = path.parent
        return (path.name == "sound.wav" and folder.name == sid and folder.parent.parent.parent == self.sounds_dir
                and path.resolve() == path)

    def _recover_deletes(self, conn):
        # A crash before SQLite commits leaves both a row and a staged
        # folder. Only recover that exact revision, never a reused ID.
        for folder in self.trash.glob("*/Sounds/*/*/*"):
            if folder.resolve() != folder:
                continue
            row = conn.execute("SELECT path, created_at FROM sounds WHERE id=?", (folder.name,)).fetchone()
            if not row:
                continue
            dest = self._absolute_path(row[0])
            if not self._owned(dest, folder.name) or dest.parent.exists():
                continue
            if folder.relative_to(self.trash).parts[1:] != dest.parent.relative_to(self.root).parts:
                continue
            try:
                data = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
                if data["created_at"] == row[1] and data["id"] == folder.name:
                    dest.parent.parent.mkdir(parents=True, exist_ok=True)
                    folder.rename(dest.parent)
            except (OSError, ValueError, TypeError, KeyError):
                # Leave the row and staged folder for explicit reconciliation.
                continue

    def delete_sound(self, sound_id: str) -> bool:
        """Move a complete asset to local Trash, rolling back on database failure."""
        moved = False
        try:
            with self._db() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT path FROM sounds WHERE id=?", (sound_id,)).fetchone()
                if not row:
                    return False
                path = self._absolute_path(row[0])
                if self._owned(path, sound_id):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    dest = self.trash / uuid.uuid4().hex / path.parent.relative_to(self.root)
                    if dest.resolve() != dest:
                        raise ValueError("library Trash must be inside the library")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    path.parent.rename(dest)
                    moved = True
                elif path.resolve().is_relative_to(self.sounds_dir):
                    raise ValueError("library path does not match sound ID")
                # Legacy references outside Sounds are index-only.
                conn.execute("DELETE FROM sounds WHERE id=?", (sound_id,))
            return True
        except BaseException:
            if moved:
                dest.rename(path.parent)
            raise

    def reconcile(self) -> dict:
        """Restore unindexed assets. Keep ambiguous records and report them."""
        issues, restored = [], []
        with self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._recover_deletes(conn)
            rows = dict(conn.execute("SELECT id, path FROM sounds"))
            for sid, stored in rows.items():
                if not self._absolute_path(stored).is_file():
                    issues.append(f"{sid}: missing audio")
            for folder in sorted(self.sounds_dir.glob("*/*/*")):
                path = folder / "sound.wav"
                if not folder.is_dir() or not self._owned(path, folder.name):
                    continue
                try:
                    data = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
                    record = SoundRecord(**data)
                    if record.id != folder.name:
                        raise ValueError("ID mismatch")
                    info = sf.info(path)
                    if (info.frames <= 0 or info.samplerate != record.sample_rate or info.channels != 2
                            or abs(info.frames / info.samplerate - record.duration_seconds) > 0.0001):
                        raise ValueError("audio does not match metadata")
                    if record.id in rows:
                        if self._absolute_path(rows[record.id]) != path:
                            raise ValueError("duplicate sound ID")
                        # SQLite is authoritative for indexed favorites and tags.
                        row = conn.execute(f"SELECT {_COLUMNS} FROM sounds WHERE id=?", (record.id,)).fetchone()
                        indexed = self._row_to_record(row)
                        if indexed.created_at != record.created_at:
                            raise ValueError("conflicting revisions, kept both metadata sources")
                        record = indexed
                        expected = {**record.as_dict(), "path": self._relative_path(record.path)}
                        if data != expected:
                            self._write_metadata(folder, expected)
                        continue
                    record.path = str(path)
                    self._insert(conn, record)
                    rows[record.id] = record.path
                    restored.append(record.id)
                except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error) as error:
                    issues.append(f"{folder.name}: {error}")
        return {"restored": restored, "issues": issues, "trash": str(self.trash)}

    def set_favorite(self, sound_id: str, favorite: bool) -> dict[str, Any] | None:
        with self._db() as conn:
            conn.execute("UPDATE sounds SET favorite = ? WHERE id = ?", (1 if favorite else 0, sound_id))
            row = conn.execute(f"SELECT {_COLUMNS} FROM sounds WHERE id = ?", (sound_id,)).fetchone()
        if not row:
            return None
        record = self._row_to_record(row).as_dict()
        self._sync_metadata_record(record)
        return record

    def set_tags(self, sound_id: str, tags: list[str]) -> dict[str, Any] | None:
        normalized = sorted({tag.strip() for tag in tags if tag.strip()})
        with self._db() as conn:
            conn.execute("UPDATE sounds SET tags_json = ? WHERE id = ?", (json.dumps(normalized), sound_id))
            row = conn.execute(f"SELECT {_COLUMNS} FROM sounds WHERE id = ?", (sound_id,)).fetchone()
        if not row:
            return None
        record = self._row_to_record(row).as_dict()
        self._sync_metadata_record(record)
        return record

    def export_sound(self, sound_id: str, fmt: str = "wav", destination: Path | None = None) -> Path:
        record = self.get_sound(sound_id)
        if not record:
            raise FileNotFoundError(sound_id)
        src = Path(record["path"])
        if fmt not in ("wav", "aiff"):
            raise ValueError("format must be wav or aiff")
        destination_dir = (destination or self.exports_dir).expanduser()
        destination_dir.mkdir(parents=True, exist_ok=True)
        out = destination_dir / f"{sound_id}.{fmt}"
        info = sf.info(src)
        with stage_audio(out) as stage:
            if fmt == "wav":
                shutil.copyfile(src, stage)
            else:
                audio, sr = sf.read(src, always_2d=True, dtype="float32")
                sf.write(stage, audio, sr, format="AIFF", subtype=info.subtype)
            return publish_audio(
                stage, out, frames=info.frames, rate=info.samplerate, channels=info.channels, subtype=info.subtype,
            )

    def reveal(
        self,
        sound_id: str | None = None,
        path: str | None = None,
        *,
        allowed_roots: Iterable[Path] = (),
    ) -> Path:
        target = Path(path).expanduser() if path else None
        if sound_id:
            record = self.get_sound(sound_id)
            if not record:
                raise FileNotFoundError(sound_id)
            target = Path(record["path"])
        if target is None:
            target = self.root
        resolved = target.resolve()
        roots = [self.root.resolve(), *(Path(r).expanduser().resolve() for r in allowed_roots)]
        if not any(resolved.is_relative_to(root) for root in roots):
            raise PermissionError(f"path outside allowed directories: {target}")
        if not resolved.exists():
            raise FileNotFoundError(target)
        if os.environ.get("ORAM_REVEAL_IN_FINDER") == "1":
            subprocess.run(["/usr/bin/open", "-R", str(resolved)], check=False)
        return resolved

    def _sync_metadata_record(self, record: dict[str, Any]) -> None:
        folder = Path(record["path"]).parent
        if not folder.is_dir():
            return
        try:
            self._write_metadata(folder, record)
        except FileNotFoundError:
            return

    def _sync_metadata(self, sound_id: str) -> None:
        record = self.get_sound(sound_id)
        if not record:
            return
        self._sync_metadata_record(record)

    def _row_to_record(self, row) -> SoundRecord:
        return SoundRecord(
            id=row[0],
            created_at=row[1],
            provider=row[2],
            model=row[3],
            prompt=row[4],
            duration_seconds=float(row[5]),
            sample_rate=int(row[6]),
            format=row[7],
            source=row[8],
            tags=json.loads(row[9] or "[]"),
            session_id=row[10],
            favorite=bool(row[11]),
            path=str(self._absolute_path(row[12])),
            settings=json.loads(row[13] or "{}"),
        )


def _waveform_text(audio: np.ndarray, width: int = 80) -> str:
    if audio.size == 0:
        return "-" * width
    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
    chunk = max(1, len(mono) // width)
    levels = "▁▂▃▄▅▆▇█"
    chars = []
    for i in range(width):
        start = i * chunk
        end = min(start + chunk, len(mono))
        if start >= len(mono):
            chars.append(" ")
            continue
        rms = float(np.sqrt(np.mean(mono[start:end] ** 2)))
        idx = max(0, min(len(levels) - 1, int(rms * (len(levels) * 2))))
        chars.append(levels[idx])
    return "".join(chars)
