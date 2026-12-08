"""Send a state frame only when it changed, plus a periodic heartbeat."""

from __future__ import annotations

import time

# an idle socket still gets a frame this often, so clients and proxies with
# idle timeouts keep the connection open and can tell the server is alive
HEARTBEAT_SECONDS = 10.0


class FrameGate:
    """Per-connection filter for repeated state frames."""

    __slots__ = ("heartbeat", "_last", "_sent_at")

    def __init__(self, heartbeat: float = HEARTBEAT_SECONDS):
        self.heartbeat = float(heartbeat)
        self._last: str | None = None
        self._sent_at = 0.0

    def should_send(self, frame: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if frame == self._last and now - self._sent_at < self.heartbeat:
            return False
        self._last = frame
        self._sent_at = now
        return True
