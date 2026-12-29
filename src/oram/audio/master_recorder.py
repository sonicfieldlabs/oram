"""master bus recording helpers."""

from __future__ import annotations

import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from oram.audio.publication import publish_audio


class MasterBusRecorder:
    """stream copied master-output blocks to a WAV file on a worker thread."""

    STOP_TIMEOUT = 10.0

    def __init__(
        self,
        sample_rate: int = 44100,
        channels: int = 2,
        queue_blocks: int = 1024,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self._queue_blocks = max(1, queue_blocks)
        self._received = 0
        self._finished = threading.Event()
        self._write_lock = threading.Lock()
        self._queue: queue.Queue[tuple[int, np.ndarray]] | None = None
        self._thread: threading.Thread | None = None
        self._path: Path | None = None
        self._active = False
        self._stop_pending = False
        self._samples_written = 0
        self._dropped_blocks = 0
        self._dropped_frames = 0
        self._partial: Path | None = None
        self._started_at = 0.0
        self._writer_error: Exception | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active and self._writer_error is None

    def status(self) -> dict[str, Any]:
        # Polling must stay responsive while stop() waits for disk IO.
        pending = self._stop_pending
        thread = self._thread
        finishing = pending and thread is not None and thread.is_alive()
        ready = pending and not finishing and self._writer_error is None
        return {
            "active": self.active,
            "finishing": finishing,
            "pending": pending,
            "path": str(self._path) if ready and self._path else "",
            "elapsed": round(self.elapsed_seconds, 3),
            "samples": self._samples_written,
            "dropped_blocks": self._dropped_blocks,
            "dropped_frames": self._dropped_frames,
            "error": str(self._writer_error) if self._writer_error else "",
            "partial_path": str(self._partial) if self._partial else "",
        }

    @property
    def elapsed_seconds(self) -> float:
        if not self.active or self._started_at <= 0:
            return self._received / self.sample_rate
        return max(0.0, time.monotonic() - self._started_at)

    def start(self, path: Path) -> None:
        with self._lock:
            if self.active or (self._thread and self._thread.is_alive()):
                raise RuntimeError("master recording is already active")

            path.parent.mkdir(parents=True, exist_ok=True)
            self._stop_pending = False
            self._path = path
            self._queue = queue.Queue(maxsize=self._queue_blocks)
            self._received = 0
            self._finished.clear()
            self._samples_written = 0
            self._dropped_blocks = 0
            self._dropped_frames = 0
            self._partial = None
            self._started_at = time.monotonic()
            self._writer_error = None
            self._active = True
            self._thread = threading.Thread(target=self._write_loop, daemon=True)
            self._thread.start()

    def write(self, block: np.ndarray) -> None:
        if not self._write_lock.acquire(blocking=False):
            if self.active:
                self._dropped_blocks += 1
                self._dropped_frames += len(block)
                self._received += len(block)
            return
        try:
            if not self.active or self._queue is None:
                return
            offset = self._received
            self._received += len(block)
            try:
                self._queue.put_nowait((offset, np.asarray(block, dtype=np.float32).copy()))
            except queue.Full:
                self._dropped_blocks += 1
                self._dropped_frames += len(block)
        finally:
            self._write_lock.release()

    def request_stop(self) -> bool:
        """Close the producer immediately. The writer retains the final receipt."""
        with self._write_lock:
            if not self._active and not self._stop_pending:
                return False
            self._stop_pending = True
            self._active = False
            self._finished.set()
            return True

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self.request_stop():
                raise RuntimeError("master recording is not active")
            if self._thread is not None:
                self._thread.join(timeout=self.STOP_TIMEOUT)
                if self._thread.is_alive():
                    # Keep the worker, counters and destination for polling
                    # or a second Stop after the file has been published.
                    raise TimeoutError("master recording is still being saved")
            self._stop_pending = False
            self._queue = None
            self._thread = None
            if self._writer_error is not None:
                raise RuntimeError("master recording could not be saved") from self._writer_error
            result = {
                "path": str(self._path) if self._path else "",
                "samples": self._samples_written,
                "duration": round(self._samples_written / self.sample_rate, 3),
                "dropped_blocks": self._dropped_blocks,
                "dropped_frames": self._dropped_frames,
            }
            self._path = None
            self._started_at = 0.0
            return result

    def abort(self) -> None:
        if not self._active and not self._stop_pending:
            return
        try:
            self.stop()
        except Exception:
            self._active = False

    def _write_loop(self) -> None:
        try:
            self._write_file()
        except Exception as exc:
            with self._write_lock:
                self._writer_error = exc
                self._queue = None

    def _write_file(self) -> None:
        path = self._path
        q = self._queue
        if path is None or q is None:
            return

        # Reserve the recovery name before writing. A full disk may prevent
        # even creating another link when the stream is closed.
        with tempfile.NamedTemporaryFile(
            prefix=path.stem + "-", suffix=".partial.wav", dir=path.parent, delete=False,
        ) as scratch:
            stage = Path(scratch.name)
        try:
            self._stream_blocks(stage, q)
            self._path = publish_audio(
                stage, path, frames=self._samples_written, rate=self.sample_rate,
                channels=self.channels, subtype="FLOAT",
            )
        except Exception:
            if stage.stat().st_size:
                self._partial = stage
            else:
                stage.unlink(missing_ok=True)
            raise
        else:
            stage.unlink(missing_ok=True)

    def _stream_blocks(self, path: Path, q: queue.Queue) -> None:
        with sf.SoundFile(
            str(path),
            mode="w",
            samplerate=self.sample_rate,
            channels=self.channels,
            subtype="FLOAT",  # 32-bit float: a live capture keeps any peaks above 0 dBFS
        ) as wav:
            silence = np.zeros((4096, self.channels), dtype=np.float32)

            def fill_gap(end: int) -> None:
                while self._samples_written < end:
                    size = min(len(silence), end - self._samples_written)
                    wav.write(silence[:size])
                    self._samples_written += size

            while True:
                try:
                    offset, block = q.get(timeout=0.05)
                except queue.Empty:
                    if self._finished.is_set() and q.empty():
                        fill_gap(self._received)
                        break
                    continue
                fill_gap(offset)
                if block.ndim == 1:
                    block = np.column_stack([block, block])
                if block.shape[1] < self.channels:
                    block = np.repeat(block[:, :1], self.channels, axis=1)
                elif block.shape[1] > self.channels:
                    block = block[:, :self.channels]
                wav.write(block)
                self._samples_written += int(block.shape[0])
