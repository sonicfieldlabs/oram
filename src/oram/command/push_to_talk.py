"""oram.command.push_to_talk — push-to-talk command audio capture."""

from __future__ import annotations

import numpy as np

from oram.audio.engine import AudioEngine


class PushToTalk:
    """manages push-to-talk command capture.

    space toggle: start/stop command audio capture.
    captured audio goes to STT, then parser, then router.
    """

    def __init__(self, max_duration: float = 10.0):
        self._max_duration = max_duration
        self._engine: AudioEngine | None = None

    @property
    def is_active(self) -> bool:
        # Silence or a shutdown may have stopped the command from another client.
        return self._engine is not None and self._engine.is_command_capturing

    def toggle(self, engine: AudioEngine) -> np.ndarray | None:
        """Start a command or consume its captured frames on release."""
        if not self.is_active:
            engine.start_command_capture(max_duration_seconds=self._max_duration)
            self._engine = engine
            return None

        buffer = engine.stop_command_capture()
        self._engine = None
        return buffer if len(buffer) else None
