"""Prepare a stopped ORAM library for v0.4.3, which requires absolute paths."""

import argparse
import sqlite3
import sys
import uuid
from contextlib import closing
from pathlib import Path


def prepare_legacy_index(root: Path) -> Path:
    root = root.expanduser().resolve(strict=True)
    database = (root / "Database/oram.sqlite").resolve(strict=True)
    backup = database.with_name(f"before-rollback-{uuid.uuid4().hex}.sqlite")
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute("SELECT id, path FROM sounds").fetchall()
        paths = []
        for sid, stored in rows:
            # Missing audio should remain addressable if later restored.
            # Validate the managed location even if the leaf is absent.
            file = (root / stored).resolve()
            relative = file.relative_to(root / "Sounds")
            if len(relative.parts) != 4 or relative.parts[-2:] != (sid, "sound.wav"):
                raise ValueError(f"unrecognized sound location for {sid}")
            if not file.is_file():
                print(f"Missing library audio for {sid} at {file}", file=sys.stderr)
            paths.append((str(file), sid))
        # A second connection reads the committed snapshot while the
        # first prevents intervening writes. Include any WAL contents.
        with closing(sqlite3.connect(database)) as reader, closing(sqlite3.connect(backup)) as copy:
            reader.backup(copy)
            if copy.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("library backup verification failed")
        conn.executemany("UPDATE sounds SET path=? WHERE id=?", paths)
    return backup


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="library folder, with the app and daemon stopped")
    print("Saved current index to", prepare_legacy_index(parser.parse_args().library))
