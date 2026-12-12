"""oram.audio.engine — audio engine protocol and mock implementation."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from oram.audio.layer import LayerManager, copy_layer
from oram.audio.master_recorder import MasterBusRecorder
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.types import OramSession


class AudioEngine(Protocol):
    """protocol for audio engines."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def stop_all_audio(self) -> None: ...
    def is_running(self) -> bool: ...
    @property
    def is_recording(self) -> bool: ...
    @property
    def is_command_capturing(self) -> bool: ...
    def has_input(self) -> bool: ...
    def get_input_level(self) -> float: ...
    def get_output_level(self) -> float: ...
    def start_recording(
        self,
        target: int | None = None,
        duration_seconds: float | None = None,
        overdub: bool = False,
    ) -> None: ...
    def stop_recording(self, *, automatic: bool = False, silent: bool = False) -> np.ndarray | None: ...
    def start_command_capture(self, max_duration_seconds: float = 10.0) -> None: ...
    def stop_command_capture(self) -> np.ndarray: ...
    def start_master_recording(self, output_path: Path) -> None: ...
    def stop_master_recording(self) -> dict: ...
    def is_master_recording(self) -> bool: ...
    def get_master_recording_seconds(self) -> float: ...


class UnavailableAudioEngine:
    """silent engine used when real audio cannot start.

    This keeps UI/API surfaces mounted without generating procedural mock audio.
    Mock audio should only be used when explicitly requested.
    """

    def __init__(
        self,
        reason: str,
        sample_rate: int = 44100,
        block_size: int = 512,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
    ):
        self.reason = reason
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.input_device = input_device
        self.output_device = output_device
        self.command_queue: queue.Queue = queue.Queue()
        self._recording = False
        self._command_capture = False
        self._master_recording = False

    def start(self) -> None:
        """no-op: real audio is unavailable."""

    def stop(self) -> None:
        self.stop_all_audio()

    def stop_all_audio(self) -> None:
        self._recording = False
        self._command_capture = False
        self._master_recording = False

    def is_running(self) -> bool:
        return False

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_command_capturing(self) -> bool:
        return self._command_capture

    def has_input(self) -> bool:
        return False

    def get_input_level(self) -> float:
        return 0.0

    def get_output_level(self) -> float:
        return 0.0

    def start_recording(
        self,
        target: int | None = None,
        duration_seconds: float | None = None,
        overdub: bool = False,
    ) -> None:
        raise RuntimeError(f"real audio unavailable: {self.reason}")

    def stop_recording(self, *, automatic: bool = False, silent: bool = False) -> np.ndarray | None:
        self._recording = False
        return None

    def start_command_capture(self, max_duration_seconds: float = 10.0) -> None:
        raise RuntimeError(f"real audio unavailable: {self.reason}")

    def stop_command_capture(self) -> np.ndarray:
        self._command_capture = False
        return np.zeros((0, 1), dtype=np.float32)

    def start_master_recording(self, output_path: Path) -> None:
        raise RuntimeError(f"real audio unavailable: {self.reason}")

    def stop_master_recording(self) -> dict:
        self._master_recording = False
        return {"path": "", "samples": 0, "duration": 0.0, "dropped_blocks": 0}

    def is_master_recording(self) -> bool:
        return False

    def get_master_recording_seconds(self) -> float:
        return 0.0


class MockAudioEngine:
    """mock audio engine for development without audio hardware.

    simulates callback timing with synthetic buffers. processes the command
    queue on a control thread.
    """

    def __init__(
        self,
        session: OramSession,
        layer_manager: LayerManager,
        sample_rate: int = 44100,
        block_size: int = 512,
        on_record_complete=None,
    ):
        self.session = session
        self.layers = layer_manager
        self.layers.prepare_fast_playback()
        self.mixer = Mixer(sample_rate=sample_rate, channels=2, realtime=True)
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.command_queue: queue.Queue = queue.Queue()
        self._on_record_complete = on_record_complete
        self._workspace = MixerWorkspace.create(block_size, channels=2)

        self._running = False
        self._thread: threading.Thread | None = None
        self._filter_stop = threading.Event()
        self._finish_silently = False
        self._input_level: float = 0.0
        self._output_level: float = 0.0

        # recording state
        self._record_lock = threading.Lock()  # guards _recording and _record_buffer
        self._recording = False
        self._capture_id: str | None = None
        self._finishing = False
        self._record_target: int | None = None
        self._record_buffer: list[np.ndarray] = []
        self._record_max_samples: int | None = None
        self._record_samples: int = 0
        self._overdub_mode = False
        self._overdub_transport = None
        self._command_capture = False
        self._command_buffer: list[np.ndarray] = []
        self._command_max_samples: int | None = None
        self._command_samples: int = 0
        self._master_recorder = MasterBusRecorder(sample_rate=sample_rate, channels=2)

    def start(self) -> None:
        """start the mock audio engine."""
        if self._running:
            return
        self._running = True
        self._filter_stop = threading.Event()
        self.layers.start_filter_worker(self._filter_stop)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """stop the mock audio engine."""
        self.stop_all_audio()
        self._running = False
        self._filter_stop.set()
        self._master_recorder.abort()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def stop_all_audio(self) -> None:
        """stop recording/capture and force callback-visible levels to silence."""
        with self.layers.edit_lock, self._record_lock:
            self._recording = False
            self._finish_silently = True
            self.layers.release_capture(self._capture_id)
            self._capture_id = None
            self._record_target = None
            self._record_buffer = []
            self._record_max_samples = None
            self._record_samples = 0
            self._overdub_mode = False

        self._command_capture = False
        self._command_buffer = []
        self._command_max_samples = None
        self._command_samples = 0
        self._master_recorder.request_stop()
        self._input_level = 0.0
        self._output_level = 0.0

    def is_running(self) -> bool:
        return self._running

    @property
    def is_recording(self) -> bool:
        return self._recording or self._finishing

    @property
    def is_command_capturing(self) -> bool:
        return self._command_capture

    def has_input(self) -> bool:
        return True

    def get_input_level(self) -> float:
        return self._input_level

    def get_output_level(self) -> float:
        return self._output_level

    def start_recording(
        self,
        target: int | None = None,
        duration_seconds: float | None = None,
        overdub: bool = False,
    ) -> None:
        """begin recording into a layer."""
        layer = self.layers.get_layer(target if target is not None else "selected")
        with self.layers.edit_lock, self._record_lock:
            if self.is_recording:
                raise RuntimeError("a take is already recording")
            self._record_buffer = []
            self._record_samples = 0
            self._overdub_mode = overdub and not layer.is_empty
            self._overdub_transport = self.layers.overdub_transport(layer)
            seconds = duration_seconds if duration_seconds is not None else 120.0
            self._record_max_samples = max(1, round(seconds * self.sample_rate))
            self._record_target = layer.slot + 1
            self._capture_id = self.layers.reserve_capture(layer)
            self._recording = True

    def start_command_capture(self, max_duration_seconds: float = 10.0) -> None:
        """capture microphone audio for push-to-talk command transcription."""
        self._command_buffer = []
        self._command_samples = 0
        self._command_max_samples = int(max_duration_seconds * self.sample_rate)
        self._command_capture = True

    def stop_command_capture(self) -> np.ndarray:
        """stop command capture and return mono command audio."""
        self._command_capture = False
        if not self._command_buffer:
            return np.zeros((0, 1), dtype=np.float32)
        buffer = np.concatenate(self._command_buffer, axis=0)
        self._command_buffer = []
        return buffer.astype(np.float32)

    def start_master_recording(self, output_path: Path) -> None:
        """begin recording the mixed master output to a WAV file."""
        self._master_recorder.start(output_path)

    def stop_master_recording(self) -> dict:
        """stop recording the mixed master output and return export metadata."""
        return self._master_recorder.stop()

    def is_master_recording(self) -> bool:
        return self._master_recorder.active

    def get_master_recording_seconds(self) -> float:
        return self._master_recorder.elapsed_seconds

    def stop_recording(self, *, automatic: bool = False, silent: bool = False) -> np.ndarray | None:
        """stop recording and return the captured buffer."""
        with self.layers.edit_lock:
            with self._record_lock:
                if not self._recording or (automatic and self._record_samples < self._record_max_samples):
                    return None
                self._finish_silently = silent
                self._finishing = True
                self._recording = False
                capture_id, self._capture_id = self._capture_id, None
                layer = self.layers.get_layer(self._record_target)
                self._record_target = None
                overdub = self._overdub_mode
                transport = self._overdub_transport
                blocks, self._record_buffer = self._record_buffer, []
        try:
            buffer = np.concatenate(blocks, axis=0) if blocks else None
            self.layers.finish_recording(
                layer, buffer, capture_id=capture_id, overdub=overdub, transport=transport, silent=silent,
            )
            with self.layers.edit_lock:
                if automatic and buffer is not None and self._on_record_complete and not overdub and not self._finish_silently:
                    self._on_record_complete(copy_layer(layer))
            return buffer
        finally:
            with self.layers.edit_lock:
                self.layers.release_capture(capture_id)
                self._finishing = False

    def _run_loop(self) -> None:
        """main mock engine loop — simulates audio callback timing."""
        block_duration = self.block_size / self.sample_rate

        while self._running:
            start = time.monotonic()

            # process pending commands
            while not self.command_queue.empty():
                try:
                    cmd = self.command_queue.get_nowait()
                    self._process_command(cmd)
                except queue.Empty:
                    break

            # simulate input (quiet noise for level meter and mock capture activity)
            block = None
            if self._recording or self._command_capture:
                block = np.random.randn(self.block_size, 2).astype(np.float32) * 0.01
                self._input_level = float(np.max(np.abs(block)))

            if block is not None and self._recording:
                should_stop = False
                with self._record_lock:
                    if self._recording:  # double-check under lock
                        count = min(len(block), self._record_max_samples - self._record_samples)
                        self._record_buffer.append(block[:count])
                        self._record_samples += count

                        # check fixed-duration recording
                        should_stop = (
                            self._record_max_samples is not None
                            and self._record_samples >= self._record_max_samples
                        )
                if should_stop:
                    self.stop_recording(automatic=True)

            if block is not None and self._command_capture and self._command_samples < self._command_max_samples:
                remaining = self._command_max_samples - self._command_samples
                mono = np.mean(block[:remaining], axis=1, keepdims=True)
                self._command_buffer.append(mono.copy())
                self._command_samples += len(mono)

            # decay input level when not recording and not capturing
            if not self._recording and not self._command_capture:
                self._input_level = max(0.0, self._input_level * 0.95)

            # simulate output mixing
            mixed = self.mixer.mix_block_and_advance(
                self.layers.layers, self.block_size, workspace=self._workspace
            )
            peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
            self._output_level = peak if peak > 0.0 else max(0.0, self._output_level * 0.95)

            if self._master_recorder.active:
                self._master_recorder.write(mixed)

            # sleep to simulate realtime
            elapsed = time.monotonic() - start
            sleep_time = block_duration - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _process_command(self, cmd: dict) -> None:
        """process a command from the queue."""
        # commands are dicts with at minimum an 'action' key
        pass  # routing handled by the command router
