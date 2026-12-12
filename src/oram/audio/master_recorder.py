"""master bus recording helpers."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from oram.audio.publication import publish_audio, stage_audio


class MasterBusRecorder:
    """stream copied master-output blocks to a WAV file on a worker thread."""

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
        self._samples_written = 0
        self._dropped_blocks = 0
        self._started_at = 0.0
        self._writer_error: Exception | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def elapsed_seconds(self) -> float:
        if not self._active or self._started_at <= 0:
            return 0.0
        return max(0.0, time.monotonic() - self._started_at)

    def start(self, path: Path) -> None:
        with self._lock:
            if self._active or (self._thread and self._thread.is_alive()):
                raise RuntimeError("master recording is already active")

            self._path = path
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._queue = queue.Queue(maxsize=self._queue_blocks)
            self._received = 0
            self._finished.clear()
            self._samples_written = 0
            self._dropped_blocks = 0
            self._started_at = time.monotonic()
            self._writer_error = None
            self._active = True
            self._thread = threading.Thread(target=self._write_loop, daemon=True)
            self._thread.start()

    def write(self, block: np.ndarray) -> None:
        with self._write_lock:
            if not self._active or self._queue is None:
                return
            offset = self._received
            self._received += len(block)
            try:
                self._queue.put_nowait((offset, np.asarray(block, dtype=np.float32).copy()))
            except queue.Full:
                self._dropped_blocks += 1

    def stop(self) -> dict[str, Any]:
        with self._lock:
            with self._write_lock:
                if not self._active:
                    raise RuntimeError("master recording is not active")
                self._active = False
                self._finished.set()
            if self._thread is not None:
                self._thread.join(timeout=10)
                if self._thread.is_alive():
                    raise RuntimeError("master writer has not finished")
            if self._writer_error is not None:
                raise RuntimeError("master recording could not be saved") from self._writer_error
            result = {
                "path": str(self._path) if self._path else "",
                "samples": self._samples_written,
                "duration": round(self._samples_written / self.sample_rate, 3),
                "dropped_blocks": self._dropped_blocks,
            }
            self._queue = None
            self._thread = None
            self._path = None
            self._started_at = 0.0
            return result

    def abort(self) -> None:
        if not self._active:
            return
        try:
            self.stop()
        except Exception:
            self._active = False

    def _write_loop(self) -> None:
        try:
            self._write_file()
        except Exception as exc:
            self._writer_error = exc

    def _write_file(self) -> None:
        path = self._path
        q = self._queue
        if path is None or q is None:
            return

        with stage_audio(path) as stage:
            self._stream_blocks(stage, q)
            self._path = publish_audio(
                stage, path, frames=self._samples_written, rate=self.sample_rate,
                channels=self.channels, subtype="FLOAT",
            )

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
