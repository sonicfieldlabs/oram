"""Measure indexed paging and literal search using temporary synthetic rows."""

import statistics
import tempfile
import time
from pathlib import Path

from oram_library.library import OramLibrary, SoundRecord

with tempfile.TemporaryDirectory() as temp:
    library = OramLibrary(Path(temp))
    for size in (1000, 10000):
        with library._db() as conn:
            conn.execute("DELETE FROM sounds")
            for i in range(size):
                library._insert(conn, SoundRecord(f"sound{i:05d}", "2026-01-01", "mock", "fixture",
                                                  f"rain and bell {i}", 1, 48000))
        for case, query in (("cursor", None), ("substring", "99")):
            samples = []
            for _ in range(21):
                start = time.perf_counter()
                library.list_sounds(limit=50, query=query, before=("2026-01-01", f"sound{size//2:05d}"))
                library.count_sounds(query=query)
                samples.append((time.perf_counter() - start) * 1000)
            print(size, case, "median ms", round(statistics.median(samples), 3))
