"""Validate a closed audio file before making it visible at an unused name."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import count
from pathlib import Path

import soundfile as sf


@contextmanager
def stage_audio(destination: Path) -> Iterator[Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Same filesystem as the final name. Cleanup never touches a published file.
    with tempfile.TemporaryDirectory(prefix=".oram-", dir=destination.parent) as scratch:
        yield Path(scratch) / destination.name


def publish_audio(
    stage: Path, destination: Path, *, frames: int, rate: int, channels: int, subtype: str,
) -> Path:
    expected = (frames, rate, channels, subtype, destination.suffix[1:].upper())
    with sf.SoundFile(stage) as audio:
        if (audio.frames, audio.samplerate, audio.channels, audio.subtype, audio.format) != expected:
            raise ValueError("exported audio does not match the requested format or length")
        if frames:
            audio.seek(frames - 1)
            if len(audio.read(1)) != 1:
                raise ValueError("exported audio is truncated")

    # Linking creates a complete file or fails atomically, even when another
    # exporter wins the name between verification and publication.
    for number in count(1):
        candidate = destination if number == 1 else destination.with_name(
            f"{destination.stem}_{number}{destination.suffix}"
        )
        try:
            os.link(stage, candidate)
        except FileExistsError:
            continue
        return candidate
