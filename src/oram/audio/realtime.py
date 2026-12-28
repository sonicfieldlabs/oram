"""oram.audio.realtime — real audio engine using sounddevice.

captures input from the system microphone and plays back
mixed layers through the system output. uses a callback-based
approach for low-latency I/O.

The callback uses pre-allocated rings and mixer workspaces. Master capture
queues a private copy of each block. NumPy can also use internal scratch.
File I/O, take publication and full-region filtering run on other threads.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

from oram.audio.layer import LayerManager, copy_layer
from oram.audio.master_recorder import MasterBusRecorder
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.playback import RingBuffer
from oram.types import OramSession

log = logging.getLogger(__name__)

# default max recording duration (seconds) for pre-allocated ring buffers
_MAX_RECORD_SECONDS = 120.0
_MAX_COMMAND_SECONDS = 10.0


class RealAudioEngine:
    """real audio engine using sounddevice for hardware I/O."""

    def __init__(
        self,
        session: OramSession,
        layer_manager: LayerManager,
        sample_rate: int = 44100,
        block_size: int = 512,
        input_device: int | None = None,
        output_device: int | None = None,
        on_record_complete=None,
    ):
        self.session = session
        self.layers = layer_manager
        self.layers.prepare_fast_playback()
        self.mixer = Mixer(sample_rate=sample_rate, channels=2, realtime=True)
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.input_device = input_device
        self.output_device = output_device
        self.command_queue: queue.Queue = queue.Queue()
        self._on_record_complete = on_record_complete

        self._running = False
        self._stream: sd.Stream | None = None
        self._has_input = False
        self._input_channels = 0
        self._input_level: float = 0.0
        self._output_level: float = 0.0
        self.input_overflows = 0
        self.output_underflows = 0
        self.callback_count = 0
        self.callback_max_ns = 0
        self.callback_overruns = 0
        self.capture_missed_frames = 0
        self._callback_error_count = 0
        self._last_callback_error = ""

        # --- pre-allocated mixer workspace (§1.2) ---
        self._workspace = MixerWorkspace.create(block_size, channels=2)

        # --- recording state (§1.3) ---
        # pre-allocate ring buffers once; start_recording/start_command_capture
        # reset them under short gates. Callback admissions never wait
        # for Stop to read either buffer.
        self._recording = False
        self._capture_id: str | None = None
        self._finishing = False
        self._finish_silently = False
        self._record_target: int | None = None
        self._record_max_samples = int(_MAX_RECORD_SECONDS * sample_rate)
        self._record_ring = RingBuffer(
            int(_MAX_RECORD_SECONDS * sample_rate), channels=2,
        )
        self._overdub_mode = False
        self._overdub_transport = None
        self._record_layer = None
        # set by start_recording for overdubs; the audio callback anchors the
        # transport on the take's first input block (see _anchor_overdub)
        self._overdub_anchor_pending = False
        # fallback round-trip latency when the host reports no block times
        self._roundtrip_latency_frames = 0.0

        # command capture — pre-allocated mono ring
        self._command_capture = False
        self._command_ring = RingBuffer(
            int(_MAX_COMMAND_SECONDS * sample_rate), channels=1,
        )
        self._command_mono_scratch = np.zeros((block_size, 1), dtype=np.float32)
        self._command_limit = int(_MAX_COMMAND_SECONDS * sample_rate)
        self._master_recorder = MasterBusRecorder(sample_rate=sample_rate, channels=2)

        # auto-stop flag set by callback, processed by control thread
        self._auto_stop_pending = False

        # lock protects control-plane state transitions (not callback reads)
        self._control_lock = threading.Lock()
        self._capture_gate = threading.Lock()
        self._command_gate = threading.Lock()
        self._command_id = 0
        self._device_lost = False
        self.capture_error = ""
        self._maintenance_thread: threading.Thread | None = None
        self._maintenance_wake = threading.Event()
        self._filter_thread: threading.Thread | None = None
        self._filter_stop = threading.Event()

    def start(self) -> None:
        """start the audio stream."""
        if self._running:
            return
        if self._device_lost:
            self._filter_stop.set()
            self._recover_device_loss()
        self.capture_error = ""
        self._running = True
        self._has_input = False
        self._input_channels = 0

        # detect if we have an input device
        input_device = self.input_device
        input_channels = 0
        if input_device is None:
            try:
                default_in = sd.default.device[0]
                if default_in is not None and int(default_in) >= 0:
                    input_device = int(default_in)
            except Exception:
                input_device = None

        if input_device is not None:
            try:
                info = sd.query_devices(input_device)
                input_channels = min(2, int(info["max_input_channels"]))
            except Exception:
                input_channels = 0

        if input_channels > 0:
            try:
                self._stream = sd.Stream(
                    samplerate=self.sample_rate,
                    blocksize=self.block_size,
                    device=(input_device, self.output_device),
                    channels=(input_channels, 2),
                    dtype="float32",
                    callback=self._audio_callback,
                    finished_callback=self._stream_finished,
                )
                self._stream.start()
                # A device can disconnect inside PortAudio's start call.
                self._input_channels = input_channels
                self._has_input = self._running
                if not self._running:
                    self._has_input = False
                    self._input_channels = 0
                    self._recover_device_loss()
                    return
                self.input_device = input_device
                self._roundtrip_latency_frames = self._stream_latency_frames()
                log.info("audio: duplex (%d input ch + output)", input_channels)

                # start auto-stop polling thread
                self._start_auto_stop_poller()
                return
            except Exception as e:  # PortAudio raises several types; fall back to output only
                log.warning("duplex stream failed, falling back to output only: %s", e)

        # output only
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                device=self.output_device,
                channels=2,
                dtype="float32",
                callback=self._output_only_callback,
                finished_callback=self._stream_finished,
            )
            self._stream.start()
            log.info("audio: output only (no input device)")
            self._start_auto_stop_poller()
        except Exception as e2:
            log.error("could not open the audio output: %s", e2)
            self._running = False

    def _stream_latency_frames(self) -> float:
        try:
            latency = self._stream.latency
            total = sum(latency) if isinstance(latency, (tuple, list)) else float(latency)
            return max(0.0, float(total) * self.sample_rate)
        except Exception:
            return 0.0

    def _start_auto_stop_poller(self) -> None:
        """Timed stops and device recovery never queue behind speed filtering."""
        if (self._maintenance_thread is not None and self._maintenance_thread.is_alive()
                and not self._filter_stop.is_set()):
            return

        def _poll():
            last_error = ""
            while not stop.is_set() and (self._running or self._device_lost):
                try:
                    if self._device_lost:
                        stop.set()
                        self._recover_device_loss()
                        return
                    if self._auto_stop_pending:
                        self.stop_recording(automatic=True)
                    last_error = ""
                except Exception as exc:  # keep the maintenance thread alive
                    message = f"{type(exc).__name__}: {exc}"
                    if message != last_error:  # log each new failure once, not every 50 ms
                        log.exception("audio maintenance failed")
                        last_error = message
                self._maintenance_wake.wait(0.05)
                self._maintenance_wake.clear()

        stop = self._filter_stop = threading.Event()

        self._filter_thread = self.layers.start_filter_worker(stop)

        self._maintenance_thread = threading.Thread(target=_poll, name="oram-audio-maintenance", daemon=True)
        self._maintenance_thread.start()

    def stop(self) -> None:
        """stop the audio stream."""
        self._has_input = False
        self._input_channels = 0
        self.stop_all_audio()
        self._master_recorder.abort()
        self._running = False
        self._filter_stop.set()
        self._maintenance_wake.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                log.debug("closing the audio stream failed: %s", exc)
            self._stream = None

    def stop_all_audio(self) -> None:
        """stop capture state without invoking record-complete callbacks."""
        with self.layers.edit_lock, self._control_lock, self._capture_gate:
            self._recording = False
            self.layers.release_capture(self._capture_id)
            self._capture_id = None
            self._record_layer = None
            self._overdub_anchor_pending = False
            self._record_target = None
            if self._finishing:
                self._finish_silently = True
            else:
                self._record_ring.reset()
            self._overdub_mode = False
            with self._command_gate:
                self._command_capture = False
                self._command_ring.reset()
            self._master_recorder.request_stop()
            self._auto_stop_pending = False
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

    def get_input_level(self) -> float:
        return self._input_level

    def get_output_level(self) -> float:
        return self._output_level

    def has_input(self) -> bool:
        """return True when the running stream has a live input side."""
        return self._has_input

    def start_recording(
        self,
        target: int | None = None,
        duration_seconds: float | None = None,
        overdub: bool = False,
    ) -> None:
        with self.layers.edit_lock, self._control_lock, self._capture_gate:
            if not self._has_input:
                raise RuntimeError(
                    "audio input is unavailable; choose an input device in settings"
                )
            layer = self.layers.get_layer(
                target if target is not None else "selected"
            )
            if self.is_recording:
                raise RuntimeError("a take is already recording")
            # provisional transport; replaced in the callback on the first
            # captured block, with round-trip latency compensation
            self._overdub_transport = self.layers.overdub_transport(layer)
            # reset the pre-allocated ring buffer (no allocation)
            self._record_ring.reset()
            self._auto_stop_pending = False
            self._record_target = layer.slot + 1
            self._record_layer = layer
            self._overdub_mode = overdub and not layer.is_empty
            self._overdub_anchor_pending = self._overdub_mode
            max_duration = duration_seconds if duration_seconds is not None else _MAX_RECORD_SECONDS
            max_duration = max(0.001, min(float(max_duration), _MAX_RECORD_SECONDS))
            self._record_max_samples = int(max_duration * self.sample_rate)

            # mark layer as recording
            self._capture_id = self.layers.reserve_capture(layer)

            # flip the flag last — this is the atomic transition
            # the callback observes
            self._recording = True

    def start_command_capture(self, max_duration_seconds: float = 10.0) -> None:
        """capture microphone audio for push-to-talk command transcription."""
        with self._control_lock, self._command_gate:
            if not self._has_input:
                raise RuntimeError(
                    "audio input is unavailable; choose an input device in settings"
                )
            self._command_limit = max(1, int(min(_MAX_COMMAND_SECONDS, max_duration_seconds) * self.sample_rate))
            self._command_ring.reset()
            self._command_id += 1
            # flip flag last
            self._command_capture = True

    def stop_command_capture(self) -> np.ndarray:
        """stop command capture and return mono command audio."""
        with self._control_lock, self._command_gate:
            self._command_capture = False
            return self._command_ring.read()

    def start_master_recording(self, output_path: Path) -> None:
        """begin recording the mixed master output to a WAV file."""
        if not self._running:
            raise RuntimeError("audio engine is not running")
        self._master_recorder.start(output_path)

    def stop_master_recording(self) -> dict:
        """stop recording the mixed master output and return export metadata."""
        return self._master_recorder.stop()

    def is_master_recording(self) -> bool:
        return self._master_recorder.active

    def get_master_recording_seconds(self) -> float:
        return self._master_recorder.elapsed_seconds

    def stop_recording(self, *, automatic: bool = False, silent: bool = False) -> np.ndarray | None:
        with self.layers.edit_lock:
            with self._control_lock, self._capture_gate:
                if not self._recording or (automatic and not self._auto_stop_pending):
                    return None
                self._finishing = True
                self._finish_silently = silent
                self._recording = False
                capture_id, self._capture_id = self._capture_id, None
                layer = self.layers.get_layer(self._record_target)
                self._record_target = None
                overdub = self._overdub_mode
                transport = self._overdub_transport
                self._auto_stop_pending = False
                self._overdub_anchor_pending = False
                self._record_layer = None
        try:
            buffer = self._record_ring.read() if self._record_ring.samples_written else None
            if buffer is not None:
                buffer = buffer[: self._record_max_samples]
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

    def _measure_callback(self, started: int, frames: int) -> None:
        elapsed = time.perf_counter_ns() - started
        self.callback_count += 1
        if elapsed > self.callback_max_ns:
            self.callback_max_ns = elapsed
        if elapsed * self.sample_rate > frames * 1_000_000_000:
            self.callback_overruns += 1

    def _audio_callback(self, indata, outdata, frames, time_info, status):
        """duplex audio callback — captures input and plays output.

        Reuse the recording and mixing buffers. No file I/O or thread creation.
        """
        started = time.perf_counter_ns()
        try:
            if status:
                self.input_overflows += int(bool(status.input_overflow))
                self.output_underflows += int(bool(status.output_underflow))
            self._audio_callback_impl(indata, outdata, frames, time_info, status)
        except Exception as exc:
            self._callback_error_count += 1
            self._last_callback_error = str(exc)
            outdata[:] = 0.0
            self._output_level = 0.0
        finally:
            self._measure_callback(started, frames)

    def _audio_callback_impl(self, indata, outdata, frames, time_info, status):
        if frames > self.block_size:
            for offset in range(0, frames, self.block_size):
                end = min(offset + self.block_size, frames)
                chunk = indata[offset:end] if indata is not None else None
                self._audio_callback_impl(chunk, outdata[offset:end], end - offset, time_info, status)
            return

        # input: capture for recording and level metering
        if indata is not None:
            in_slice = indata[:frames]
            in_peak = max(float(in_slice.max()), -float(in_slice.min())) if frames else 0.0
            if not math.isfinite(in_peak):
                if in_slice.flags.writeable:
                    np.nan_to_num(in_slice, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                else:
                    in_slice = np.nan_to_num(in_slice, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
                in_peak = max(float(in_slice.max()), -float(in_slice.min())) if frames else 0.0
            self._input_level = in_peak

            capture_id = self._capture_id
            if self._recording and not self._auto_stop_pending:
                if self._capture_gate.acquire(blocking=False):
                    try:
                        if self._recording and self._capture_id == capture_id:
                            if self._overdub_anchor_pending:
                                self._anchor_overdub(time_info)
                            remaining = self._record_max_samples - self._record_ring.samples_written
                            self._record_ring.write(in_slice[:min(frames, remaining)])
                            if frames >= remaining or self._record_ring.is_full:
                                self._auto_stop_pending = True
                                self._maintenance_wake.set()
                    finally:
                        self._capture_gate.release()
                elif self._recording and self._capture_id == capture_id:
                    self.capture_missed_frames += min(frames, self._record_max_samples - self._record_ring.samples_written)

            # Keep the captured command owned until the user releases push-to-talk.
            command_id = self._command_id
            if self._command_capture and self._command_ring.samples_written < self._command_limit:
                if self._command_gate.acquire(blocking=False):
                    try:
                        if self._command_capture and command_id == self._command_id:
                            mono = self._command_mono_scratch[:frames]
                            if in_slice.shape[1] >= 2:
                                np.add(in_slice[:, 0:1], in_slice[:, 1:2], out=mono)
                                mono *= 0.5
                            else:
                                mono[:] = in_slice[:, 0:1]
                            remaining = self._command_limit - self._command_ring.samples_written
                            self._command_ring.write(mono[:remaining])
                    finally:
                        self._command_gate.release()
        else:
            self._input_level *= 0.95

        # output: mix and advance from coherent per-layer snapshots
        mixed = self.mixer.mix_block_and_advance(
            self.layers.layers,
            frames,
            workspace=self._workspace,
        )
        outdata[:frames] = mixed[:frames]
        peak = max(float(outdata[:frames].max()), -float(outdata[:frames].min())) if frames > 0 else 0.0
        if not math.isfinite(peak):
            np.nan_to_num(outdata[:frames], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            peak = max(float(outdata[:frames].max()), -float(outdata[:frames].min()))
        self._output_level = peak if peak > 0.0 else self._output_level * 0.95

        if self._master_recorder.active:
            self._master_recorder.write(outdata[:frames])

    def _anchor_overdub(self, time_info) -> None:
        """pin the overdub transport to the first captured input block.

        runs in the callback before this block is mixed, so the layer's
        position is exactly what the output block starts with. the input
        sample was captured (DAC time − ADC time) earlier than that output
        sample reaches the speaker; the performer played along with what
        they heard, so the take belongs that much earlier in the loop.
        """
        self._overdub_anchor_pending = False
        layer = self._record_layer
        if layer is None:
            return
        latency = self._roundtrip_latency_frames
        try:
            reported = float(time_info.outputBufferDacTime) - float(time_info.inputBufferAdcTime)
            if 0.0 < reported < 1.0:
                latency = reported * self.sample_rate
        except (AttributeError, TypeError, ValueError):
            pass
        self._overdub_transport = self.layers.overdub_transport(layer, latency_frames=latency)

    def _output_only_callback(self, outdata, frames, time_info, status):
        """output-only callback when input is unavailable."""
        started = time.perf_counter_ns()
        try:
            if status:
                self.output_underflows += int(bool(status.output_underflow))
            self._output_only_callback_impl(outdata, frames, time_info, status)
        except Exception as exc:
            self._callback_error_count += 1
            self._last_callback_error = str(exc)
            outdata[:] = 0.0
            self._output_level = 0.0
        finally:
            self._measure_callback(started, frames)

    def _output_only_callback_impl(self, outdata, frames, time_info, status):
        if frames > self.block_size:
            for offset in range(0, frames, self.block_size):
                end = min(offset + self.block_size, frames)
                self._output_only_callback_impl(outdata[offset:end], end - offset, time_info, status)
            return

        mixed = self.mixer.mix_block_and_advance(
            self.layers.layers,
            frames,
            workspace=self._workspace,
        )
        outdata[:frames] = mixed[:frames]
        peak = max(float(outdata[:frames].max()), -float(outdata[:frames].min())) if frames > 0 else 0.0
        if not math.isfinite(peak):
            np.nan_to_num(outdata[:frames], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            peak = max(float(outdata[:frames].max()), -float(outdata[:frames].min()))
        self._output_level = peak if peak > 0.0 else self._output_level * 0.95

        if self._master_recorder.active:
            self._master_recorder.write(outdata[:frames])

    def _stream_finished(self):
        if self._running:
            self._device_lost = True
            self._running = False
            self._has_input = False
            self._input_channels = 0
            self._input_level = 0.0
            self._maintenance_wake.set()

    def _recover_device_loss(self) -> None:
        """Finish captured prefixes off the audio callback, without Auto Listen."""
        with self.layers.edit_lock:
            self._device_lost = False
            self._maintenance_wake.clear()
            self.capture_error = "Audio device disconnected"
            try:
                if self._recording:
                    self.stop_recording()
            finally:
                self._master_recorder.abort()
                stream = self._stream
                self._stream = None
                if stream is not None:
                    try:
                        stream.close()
                    except Exception as exc:
                        log.debug("closing disconnected audio stream failed: %s", exc)
