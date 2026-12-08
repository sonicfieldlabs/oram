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
