"""tests for the persistent ORAM Library."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oram_library import OramLibrary


def test_store_list_tag_favorite_and_export_sound(tmp_path):
    library = OramLibrary(tmp_path / "ORAM Library")
    audio = np.zeros((480, 2), dtype=np.float32)
    record = library.store_sound(
        audio,
        48000,
        prompt="quiet metallic rain",
        provider="local",
        model="local-mock",
        tags=["rain"],
    )

    assert record.id.startswith("oram_sound_")
    assert (tmp_path / "ORAM Library" / "Database" / "oram.sqlite").exists()
    assert library.get_sound(record.id)["prompt"] == "quiet metallic rain"
    assert len(library.list_sounds()) == 1

    updated = library.set_tags(record.id, ["texture", "rain", "texture"])
    assert updated["tags"] == ["rain", "texture"]
    favorite = library.set_favorite(record.id, True)
    assert favorite["favorite"] is True

    exported_wav = library.export_sound(record.id, fmt="wav")
    exported_aiff = library.export_sound(record.id, fmt="aiff")
    assert exported_wav.exists()
    assert exported_aiff.exists()


def _store(library, prompt, **kwargs):
    return library.store_sound(
        np.zeros((48, 2), dtype=np.float32), 48000, prompt=prompt, provider="local", model="local-mock", **kwargs,
    )


def test_list_sounds_pages_and_counts(tmp_path):
    library = OramLibrary(tmp_path / "lib")
    ids = [_store(library, f"sound {i}").id for i in range(5)]
    first = library.list_sounds(limit=2)
    second = library.list_sounds(limit=2, offset=2)
    rest = library.list_sounds(limit=2, offset=4)
    seen = [sound["id"] for sound in first + second + rest]
    assert sorted(seen) == sorted(ids) and len(set(seen)) == 5
    assert library.count_sounds() == 5


def test_list_sounds_filters_by_text_and_favorite(tmp_path):
    library = OramLibrary(tmp_path / "lib")
    rain = _store(library, "heavy rain on tin", tags=["weather"])
    _store(library, "100% pure_drone")
    _store(library, "glass bowl")
    library.set_favorite(rain.id, True)
    assert [s["id"] for s in library.list_sounds(query="rain")] == [rain.id]
    assert library.count_sounds(query="weather") == 1
    # LIKE wildcards in the query are literal
    assert library.count_sounds(query="100%") == 1
    assert library.count_sounds(query="_") == 1
    assert library.count_sounds(favorites=True) == 1


def test_delete_sound_removes_row_and_folder(tmp_path):
    library = OramLibrary(tmp_path / "lib")
    record = _store(library, "to delete")
    folder = Path(record.path).parent
    assert folder.is_dir()
    assert library.delete_sound(record.id) is True
    assert not folder.exists()
    assert library.get_sound(record.id) is None
    assert library.delete_sound(record.id) is False


def test_delete_never_removes_folders_outside_the_library(tmp_path):
    library = OramLibrary(tmp_path / "lib")
    record = _store(library, "elsewhere")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sound.wav").write_bytes(b"x")
    with library._db() as conn:
        conn.execute("UPDATE sounds SET path = ? WHERE id = ?", (str(outside / "sound.wav"), record.id))
    assert library.delete_sound(record.id) is True
    assert outside.is_dir()


def test_paths_are_stored_relative_and_survive_a_moved_library(tmp_path):
    library = OramLibrary(tmp_path / "lib")
    record = _store(library, "portable")
    with library._db() as conn:
        stored = conn.execute("SELECT path FROM sounds WHERE id = ?", (record.id,)).fetchone()[0]
    assert not Path(stored).is_absolute()

    moved = tmp_path / "moved"
    (tmp_path / "lib").rename(moved)
    reopened = OramLibrary(moved)
    path = Path(reopened.get_sound(record.id)["path"])
    assert path.is_file() and moved in path.parents


def test_absolute_paths_from_older_libraries_are_migrated(tmp_path):
    library = OramLibrary(tmp_path / "lib")
    record = _store(library, "legacy")
    old_root = "/Users/someone/Music/ORAM Library"
    relative = Path(record.path).relative_to(tmp_path / "lib")
    with library._db() as conn:
        conn.execute("UPDATE sounds SET path = ? WHERE id = ?", (f"{old_root}/{relative.as_posix()}", record.id))
    reopened = OramLibrary(tmp_path / "lib")
    assert Path(reopened.get_sound(record.id)["path"]) == Path(record.path)
    with reopened._db() as conn:
        stored = conn.execute("SELECT path FROM sounds WHERE id = ?", (record.id,)).fetchone()[0]
    assert stored == relative.as_posix()


def test_trash_recovery_and_reconciliation_after_move(tmp_path):
    import json

    lib = OramLibrary(tmp_path / "lib")
    item = _store(lib, "restore this")
    lib.set_favorite(item.id, True)
    path = Path(item.path)
    relative = path.relative_to(lib.root)
    assert json.loads(path.with_name("metadata.json").read_text())["path"] == str(relative)
    dest = lib.trash / "interrupted" / relative.parent
    dest.parent.mkdir(parents=True)
    path.parent.rename(dest)
    lib.root.rename(tmp_path / "moved")
    moved = OramLibrary(tmp_path / "moved")
    path = moved.root / relative
    assert path.is_file() and moved.get_sound(item.id)["favorite"]
    assert moved.delete_sound(item.id) and not path.exists()
    trash = next(moved.trash.glob("*/Sounds/*/*/*/sound.wav"))
    assert moved.reconcile()["restored"] == [] and trash.is_file()
    trash.parent.rename(path.parent)
    assert moved.reconcile()["restored"] == [item.id]
    assert moved.get_sound(item.id)["favorite"] and moved.reconcile()["issues"] == []


def test_delete_move_failure_keeps_index_and_file(tmp_path, monkeypatch):
    import pytest

    lib = OramLibrary(tmp_path)
    item = _store(lib, "keep this")
    def refuse(*args):
        raise OSError("disk unavailable")
    monkeypatch.setattr(Path, "rename", refuse)
    with pytest.raises(OSError, match="disk unavailable"):
        lib.delete_sound(item.id)
    assert Path(item.path).is_file() and lib.get_sound(item.id)


def test_library_keyset_pagination_and_duplicates(tmp_path):
    import shutil

    import pytest

    lib = OramLibrary(tmp_path)
    for sid in ("a", "b", "c", "d"):
        _store(lib, "wind", sound_id=sid)
    with lib._db() as conn:
        conn.execute("UPDATE sounds SET created_at='2025-10-01T00:00:00+00:00'")
    first = lib.list_sounds(limit=2)
    assert [row["id"] for row in first] == ["d", "c"]
    _store(lib, "new wind", sound_id="e")
    lib.delete_sound("c")
    second = lib.list_sounds(query="wind", before=(first[-1]["created_at"], first[-1]["id"]))
    assert [row["id"] for row in second] == ["b", "a"]
    with pytest.raises(FileExistsError):
        _store(lib, "duplicate", sound_id="a")
    original = Path(lib.get_sound("a")["path"])
    shutil.copytree(original.parent, lib.sounds_dir / "2001/01/a")
    assert any("duplicate" in issue for issue in lib.reconcile()["issues"])
    assert lib.get_sound("a")["path"] == str(original)


def test_reconcile_preserves_conflicts_and_reports_damaged_indexed_files(tmp_path):
    import json

    library = OramLibrary(tmp_path)
    item = _store(library, "original")
    path = Path(item.path)
    metadata = path.with_name("metadata.json")
    old = json.loads(metadata.read_text())
    old.update(created_at="2021-03-04T00:00:00", prompt="older")
    metadata.write_text(json.dumps(old))
    assert "conflicting revisions" in library.reconcile()["issues"][0]
    assert json.loads(metadata.read_text()) == old
    assert library.get_sound(item.id)["prompt"] == "original"
    path.write_bytes(b"broken")
    issues = library.reconcile()["issues"]
    assert issues and "conflicting revisions" not in issues[0]
    assert json.loads(metadata.read_text()) == old


def test_rollback_index_backup_and_reopen(tmp_path):
    import sqlite3

    from oram_library.rollback import prepare_legacy_index

    library = OramLibrary(tmp_path)
    item = _store(library, "portable")
    backup = prepare_legacy_index(library.root)
    with sqlite3.connect(backup) as old, library._db() as current:
        assert old.execute("SELECT path FROM sounds").fetchone()[0].startswith("Sounds/")
        assert current.execute("SELECT path FROM sounds").fetchone()[0] == item.path
    reopened = OramLibrary(tmp_path)
    assert reopened.get_sound(item.id)["path"] == item.path
    with reopened._db() as conn:
        assert conn.execute("SELECT path FROM sounds").fetchone()[0].startswith("Sounds/")


def test_migrate_legacy_relative_root_beginning_with_sounds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for root in (Path("Sounds"), Path("Sounds/Library")):
        library = OramLibrary(root)
        item = _store(library, "keep")
        legacy = str(Path(item.path).relative_to(tmp_path))
        with library._db() as conn:
            conn.execute("UPDATE sounds SET path=? WHERE id=?", (legacy, item.id))
        migrated = OramLibrary(root)
        assert migrated.get_sound(item.id)["path"] == item.path
        assert migrated.reconcile()["issues"] == []


def test_missing_sound_does_not_block_rollback(tmp_path, capsys):
    import sqlite3
    from contextlib import closing

    from oram_library.rollback import prepare_legacy_index

    library = OramLibrary(tmp_path)
    missing, kept = _store(library, "missing"), _store(library, "available")
    Path(missing.path).unlink()
    backup = prepare_legacy_index(tmp_path)
    assert missing.id in capsys.readouterr().err
    with closing(sqlite3.connect(backup)) as before, library._db() as after:
        assert all(row[0].startswith("Sounds/") for row in before.execute("SELECT path FROM sounds"))
        paths = dict(after.execute("SELECT id, path FROM sounds"))
    assert paths == {missing.id: missing.path, kept.id: kept.path}
    assert Path(paths[kept.id]).is_file()
