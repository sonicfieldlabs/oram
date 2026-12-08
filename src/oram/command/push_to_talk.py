"""oram.command.push_to_talk — push-to-talk command audio capture."""

from __future__ import annotations

import numpy as np


class PushToTalk:
    """manages push-to-talk command capture.

    space toggle: start/stop command audio capture.
    captured audio goes to STT, then parser, then router.
    """

    def __init__(self, max_duration: float = 10.0):
        self._max_duration = max_duration
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def toggle(self, engine) -> np.ndarray | None:
        """toggle push-to-talk state.

        if starting: returns None, begins capture.
        if stopping: returns the captured audio buffer.
        """
        if not self._active:
            # start capturing
            engine.start_command_capture(max_duration_seconds=self._max_duration)
            self._active = True
            return None
        else:
            # stop and return captured audio
            self._active = False
            buffer = engine.stop_command_capture()
            if buffer.shape[0] == 0:
                return None
            return buffer
