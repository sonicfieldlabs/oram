"""oram.audio.layer — layer state machine and operations.

manages up to 4 layers with dynamic creation, lineage tracking,
and mode-specific behavior (recorder, looper, sampler).
"""

from __future__ import annotations

import logging
import math
import threading
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import fields, replace

import numpy as np

from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.transport import (
    LIVE_FILTER_LIMIT,
    FilteredRegion,
    absolute_position,
    antialias_key,
    playback_transport,
    snap_frame,
    waiting_for_filter,
)
from oram.constants import MAX_LAYERS
from oram.dsp.safety import coerce_audio_buffer, smoothstep
from oram.types import GenerationEngine, Layer, LayerMode, LayerState, ListeningRoute, SourceType

log = logging.getLogger(__name__)
MAX_FILTER_BYTES = 64 * 1024 * 1024  # per live slot, one region per slot


class SwapFade:
    """one-shot crossfade the mixer plays after a buffer swap.

    block[i] = block[i] * ramp[i] + faded_tail[i] for the first frames after
    the swap; everything is precomputed so the audio thread only does
    in-place arithmetic.
    """

    __slots__ = ("faded_tail", "ramp", "position")

    def __init__(self, faded_tail: np.ndarray, ramp: np.ndarray):
        self.faded_tail = faded_tail
        self.ramp = ramp
        self.position = 0


class LayerManager:
    """manages layers with mode behaviors and lineage."""

    def __init__(self, sample_rate: int = 44100, channels: int = 2):
        self.sample_rate = sample_rate
        self.channels = channels
        self._filter_errors: dict[int, str] = {}
        self.layers: list[Layer] = [
            Layer(
                id=f"layer-{i + 1:03d}",
                name=f"layer_{i + 1}",
                slot=i,
                sample_rate=sample_rate,
                channels=channels,
            )
            for i in range(MAX_LAYERS)
        ]
        # Control-side only. The audio callback never acquires this lock.
        self.edit_lock = threading.RLock()
        self._swap_ws_lock = threading.Lock()
        self._swap_mixer = Mixer(sample_rate=sample_rate, channels=channels)
        self._swap_workspace: MixerWorkspace | None = None
        self._capture: tuple[str, int, int] | None = None
        self._capture_muted = False
        self.on_take_finished: Callable[[bool], None] | None = None
        self.selected: int = 0  # index into self.layers

    def snapshot(self) -> LayerManager:
        """Freeze playback controls and retain the published audio for offline work."""
        with self.edit_lock:
            manager = LayerManager(self.sample_rate, self.channels)
            manager.selected = self.selected
            manager.layers = [copy_layer(layer) for layer in self.layers]
            return manager

    @property
    def selected_layer(self) -> Layer:
        return self.layers[self.selected]

    def select(self, layer_num: int) -> Layer:
        """select a layer by 1-based number."""
        if 1 <= layer_num <= len(self.layers):
            self.selected = layer_num - 1
            return self.selected_layer
        raise ValueError(f"invalid layer target: {layer_num}")

    def get_layer(self, target: int | str) -> Layer:
        """resolve a target to a layer.

        accepts:
        - 1-based int
        - 'selected'
        - layer id string like 'layer-001'
        """
        if isinstance(target, int):
            idx = target - 1
            if 0 <= idx < len(self.layers):
                return self.layers[idx]
            raise ValueError(f"invalid layer target: {target}")

        if isinstance(target, str):
            if target == "selected":
                return self.selected_layer

            # try by ID
            for layer in self.layers:
                if layer.id == target:
                    return layer

            # try numeric string
            if target.isdigit():
                idx = int(target) - 1
                if 0 <= idx < len(self.layers):
                    return self.layers[idx]

        raise ValueError(f"invalid layer target: {target}")

    def reserve_capture(self, layer: Layer) -> str:
        with self.edit_lock:
            if self._capture is not None:
                raise RuntimeError("a take is already recording")
            capture_id = uuid.uuid4().hex
            self._capture = (capture_id, layer.slot, layer.take_version)
            self._capture_muted = False
            layer.state = LayerState.RECORDING
            return capture_id

    def release_capture(self, capture_id: str | None, committed: bool = False) -> None:
        with self.edit_lock:
            if self._capture is None or self._capture[0] != capture_id:
                return
            restore_after_recording(self.layers[self._capture[1]])
            self._capture = None
            if self.on_take_finished:
                self.on_take_finished(committed)

    def finish_recording(self, layer: Layer, buffer, *, capture_id: str, overdub=False,
                         transport=None, silent=False) -> None:
        """Only the reservation owner can publish a take and its undo entry."""
        with self.edit_lock:
            version = layer.take_version
            reservation = (capture_id, layer.slot, version)
            if self._capture != reservation:
                raise RuntimeError("take changed during recording")
            staged = copy_layer(layer)
        try:
            if buffer is None or not len(buffer):
                return
            # Nothing writable is shared with playback. The reservation keeps
            # the source stable while other slots and Silence remain usable.
            if overdub:
                self.overdub(staged, buffer, transport=transport)
                if playback_transport(staged).speed > LIVE_FILTER_LIMIT:
                    # A preparation failure must never discard a recorded take.
                    self._try_prepare(staged)
            else:
                self.assign_recording(staged, buffer)
            with self.edit_lock:
                with layer._buf_lock:
                    if self._capture != reservation or layer.take_version != version:
                        raise RuntimeError("take changed during recording")
                    if not overdub:
                        self._clear_provenance(layer)
                        layer.playhead, layer._phase = 0, 0.0
                        layer.muted = silent or self._capture_muted
                        self._reset_playback_modifiers(layer)
                    else:
                        layer._effect_epoch += 1
                    layer.buffer = staged.buffer
                    if not overdub:
                        self._reset_loop_region(layer)
                    layer.duration_seconds = staged.duration_seconds
                    layer.waveform_data = staged.waveform_data
                    self._new_audio(layer, new_take=not overdub)
                    layer._aa_cache = staged._aa_cache
                self.release_capture(capture_id, True)
        finally:
            self.release_capture(capture_id)

    @staticmethod
    def _new_audio(layer: Layer, *, new_take: bool) -> None:
        """Give a published buffer a new identity without changing its slot."""
        layer.take_version += 1
        layer.waveform_revision += 1
        layer._aa_cache = None
        layer.audio_id = None if layer.is_empty else uuid.uuid4().hex
        if new_take:
            layer._effect_epoch += 1
            layer.take_id = None if layer.is_empty else uuid.uuid4().hex

    @staticmethod
    def _clear_provenance(layer: Layer) -> None:
        layer.source_type = SourceType.RECORDED
        layer.is_generated = False
        layer.generation_prompt = layer.parent_layer_id = layer.parent_take_id = None
        layer.unresolved_parent_layer_id = None
        layer.generation_depth = 0
        layer.generation_engine = GenerationEngine.AUTO
        layer.listening_route = ListeningRoute.HYBRID
        layer.generation_model = layer.engine_provider = ""
        layer.agent_listening = False

    def assign_recording(self, layer: Layer, buffer: np.ndarray, *, muted: bool = False) -> None:
        self.assign_buffer(layer, buffer, muted=muted)

    def assign_buffer(self, layer: Layer, buffer: np.ndarray, *, muted=False) -> None:
        """assign a recorded buffer to a layer, making it active."""
        buffer = coerce_audio_buffer(buffer)
        if buffer.shape[0] == 0:
            raise ValueError("audio buffer must contain at least one sample")

        with layer._buf_lock:
            self._clear_provenance(layer)
            buffer.setflags(write=False)
            layer.buffer = buffer
            if layer.sample_rate > 0:
                layer.duration_seconds = len(buffer) / layer.sample_rate
            else:
                layer.duration_seconds = 0.0
            layer.playhead = 0
            layer._phase = 0.0
            layer.state = LayerState.MUTED if muted else LayerState.ACTIVE
            layer.muted = muted
            self._reset_playback_modifiers(layer)
            self._reset_loop_region(layer)
            self._new_audio(layer, new_take=True)
        layer.compute_waveform()

    def prepare_effect_sampler(self, layer: Layer, audio: np.ndarray) -> FilteredRegion | None:
        """Stage a transposed effect result on its DSP worker, before publication."""
        if playback_transport(layer).speed <= LIVE_FILTER_LIMIT:
            return None
        staged = copy_layer(layer)
        staged.buffer = coerce_audio_buffer(audio)
        staged.buffer.setflags(write=False)
        self._clamp_loop_region(staged)
        staged._aa_cache = None
        self.refresh_antialias_cache(staged)
        return staged._aa_cache

    def swap_buffer(
        self,
        layer: Layer,
        new_buf: np.ndarray,
        *,
        preserve_playhead: bool = True,
        source_playhead: int | None = None,
        source_length: int | None = None,
        metadata_update=None,
        expected_revision: int | None = None,
        prepared: FilteredRegion | None = None,
        crossfade_ms: float = 0.0,
        appended_tail: bool = False,
    ) -> None:
        """atomically swap a layer's buffer + metadata under its lock.

        used by DSP workers to safely replace audio while the mixer
        reads the buffer.  the GIL makes the single-pointer read safe;
        this method guarantees coherent metadata between reads.

        crossfade_ms > 0 makes the mixer fade from the old audio the listener
        is hearing into the new buffer over that time, so the swap does not
        click. the fade is played once; the new buffer itself is unchanged.
        """
        new_buf = prepared.source if prepared is not None else coerce_audio_buffer(new_buf)
        if new_buf.shape[0] == 0:
            raise ValueError("audio buffer must contain at least one sample")

        # Capture the outgoing swap crossfade outside layer._buf_lock so
        # workspace sizing and any cold-cache FFT never block the audio callback.
        precomputed_fade: SwapFade | None = None
        committed = False
        if crossfade_ms > 0.0:
            for _attempt in range(2):
                with layer._buf_lock:
                    if expected_revision is not None and layer.waveform_revision != expected_revision:
                        raise ValueError("take changed during effect processing")
                    old_buf = layer.buffer
                    fade = 0
                    if old_buf.shape[0] > 0 and layer.sample_rate > 0:
                        fade = int(layer.sample_rate * crossfade_ms / 1000.0)
                        fade = min(fade, old_buf.shape[0], new_buf.shape[0])
                    playback = playback_transport(layer)
                    if fade >= 2 and (layer._ended or waiting_for_filter(layer, playback)):
                        fade = 0  # no outgoing audio
                    if fade < 2:
                        precomputed_fade = None
                        break
                    source, filtered, fades = Mixer._source(layer, playback)
                    one_shot = layer.one_shot
                    snap_state = (layer.waveform_revision, id(old_buf), playback, fade, filtered, fades, one_shot)
                precomputed_fade = self._render_swap_fade(source, filtered, fades, playback, fade, one_shot)
                # Confirm the snapshot is still current before committing below.
                with layer._buf_lock:
                    if expected_revision is not None and layer.waveform_revision != expected_revision:
                        raise ValueError("take changed during effect processing")
                    cur_playback = playback_transport(layer)
                    _, cur_filtered, cur_fades = Mixer._source(layer, cur_playback)
                    cur_fade = (
                        min(int(layer.sample_rate * crossfade_ms / 1000.0), layer.buffer.shape[0], new_buf.shape[0])
                        if layer.buffer.shape[0] > 0 and layer.sample_rate > 0 else 0
                    )
                    cur_state = (
                        layer.waveform_revision, id(layer.buffer), cur_playback,
                        cur_fade, cur_filtered, cur_fades, layer.one_shot,
                    )
                    if cur_state == snap_state:
                        self._commit_swap_locked(
                            layer, new_buf,
                            preserve_playhead=preserve_playhead,
                            source_playhead=source_playhead,
                            source_length=source_length,
                            metadata_update=metadata_update,
                            prepared=prepared,
                            appended_tail=appended_tail,
                            playback=cur_playback,
                            swap_fade=precomputed_fade if cur_fade >= 2 and not (
                                layer._ended or waiting_for_filter(layer, cur_playback)
                            ) else None,
                        )
                        committed = True
                        break
                    if _attempt == 1:
                        # Playback or layer state drifted during both off-lock
                        # captures; discard the stale fade rather than mixing
                        # wrong-phase outgoing audio.
                        self._commit_swap_locked(
                            layer, new_buf,
                            preserve_playhead=preserve_playhead,
                            source_playhead=source_playhead,
                            source_length=source_length,
                            metadata_update=metadata_update,
                            prepared=prepared,
                            appended_tail=appended_tail,
                            playback=cur_playback,
                            swap_fade=None,
                        )
                        committed = True
                        break

        if not committed:
            with layer._buf_lock:
                if expected_revision is not None and layer.waveform_revision != expected_revision:
                    raise ValueError("take changed during effect processing")
                playback = playback_transport(layer)
                self._commit_swap_locked(
                    layer, new_buf,
                    preserve_playhead=preserve_playhead,
                    source_playhead=source_playhead,
                    source_length=source_length,
                    metadata_update=metadata_update,
                    prepared=prepared,
                    appended_tail=appended_tail,
                    playback=playback,
                    swap_fade=None,
                )
        layer.compute_waveform()

    def _commit_swap_locked(
        self,
        layer: Layer,
        new_buf: np.ndarray,
        *,
        preserve_playhead: bool,
        source_playhead: int | None,
        source_length: int | None,
        metadata_update,
        prepared: FilteredRegion | None,
        appended_tail: bool,
        playback,
        swap_fade: SwapFade | None,
    ) -> None:
        old_length = source_length if source_length is not None else layer.length_samples
        old_playhead = source_playhead if source_playhead is not None else absolute_position(layer)
        layer.buffer = new_buf
        if layer.sample_rate > 0:
            layer.duration_seconds = len(new_buf) / layer.sample_rate
        else:
            layer.duration_seconds = 0.0
        layer._clock = None
        if preserve_playhead and appended_tail and old_length:
            # Adding echoes does not stretch the dry signal. In reverse the
            # new tail precedes the old samples in playback coordinates.
            extra = playback_transport(layer).end - playback.end if playback.reverse else 0
            layer._phase = old_playhead + extra
            layer.playhead = int(layer._phase)
        elif preserve_playhead and old_length:
            layer._phase = (old_playhead % old_length) * (len(new_buf) / old_length)
            layer.playhead = int(layer._phase)
        else:
            layer.playhead = 0
            layer._phase = 0.0
        if metadata_update is not None:
            metadata_update(layer)
        self._clamp_loop_region(layer)
        layer._swap_fade = swap_fade
        new_buf.setflags(write=False)
        self._new_audio(layer, new_take=False)
        layer._aa_cache = prepared

    def _render_swap_fade(self, source, filtered, fades, playback, fade: int, one_shot: bool) -> SwapFade:
        """Render outgoing crossfade tail using a tiny reusable workspace."""
        channels = source.shape[1] if source.ndim > 1 else 1
        with self._swap_ws_lock:
            ws = self._swap_workspace
            if ws is None or ws.master.shape[0] < fade or ws.master.shape[1] != channels:
                ws = MixerWorkspace.create(max(fade, 512), channels=channels)
                self._swap_workspace = ws
            tail = self._swap_mixer._render(source, filtered, fades, playback, fade, ws, one_shot)
            if one_shot:
                tail[playback.remaining():] = 0
            ramp = smoothstep(fade)
            faded_tail = np.ascontiguousarray(tail * (1.0 - ramp)[:, np.newaxis], dtype=np.float32)
        return SwapFade(faded_tail=faded_tail, ramp=ramp[:, np.newaxis].astype(np.float32))

    @staticmethod
    def _capture_swap_fade(layer: Layer, fade: int) -> SwapFade:
        """Read the outgoing signal with the same phase, filter and fades as playback."""
        ws = MixerWorkspace.create(fade, channels=layer.buffer.shape[1] if layer.buffer.ndim > 1 else 2)
        tail = Mixer()._pull_block(layer, fade, workspace=ws)
        ramp = smoothstep(fade)
        faded_tail = np.ascontiguousarray(tail * (1.0 - ramp)[:, np.newaxis], dtype=np.float32)
        return SwapFade(faded_tail=faded_tail, ramp=ramp[:, np.newaxis].astype(np.float32))

    # --- band-limited playback for speeds above unity ---

    def prepare_fast_playback(self) -> None:
        """Build expensive sampler regions before a stream or session goes live."""
        for layer in self.layers:
            if not layer.is_empty and playback_transport(layer).speed > LIVE_FILTER_LIMIT:
                self._try_prepare(layer)

    def start_filter_worker(self, stop: threading.Event) -> threading.Thread:
        def prepare():
            while not stop.is_set():
                self.refresh_antialias_caches()
                stop.wait(0.05)

        worker = threading.Thread(target=prepare, name="oram-speed-cache", daemon=True)
        worker.start()
        return worker

    def refresh_antialias_caches(self) -> None:
        """Prepare sped-up playback outside the audio callback."""
        for layer in self.layers:
            self._try_prepare(layer)

    def _try_prepare(self, layer: Layer) -> None:
        if not layer._aa_build.acquire(blocking=False):
            return
        try:
            self.refresh_antialias_cache(layer)
            self._filter_errors.pop(layer.slot, None)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if self._filter_errors.get(layer.slot) != message:
                log.exception("speed preparation failed for layer %d", layer.slot + 1)
                self._filter_errors[layer.slot] = message
        finally:
            layer._aa_build.release()

    @staticmethod
    def refresh_antialias_cache(layer: Layer) -> None:
        with layer._buf_lock:
            if layer.is_empty:
                layer._aa_cache = None
                return
            playback = playback_transport(layer)
            key = antialias_key(playback.speed)
            if key is None:
                layer._aa_cache = None
                return
            if layer._aa_cache is not None and layer._aa_cache.matches(layer, playback):
                return
            buf = layer.buffer
            one_shot = layer.one_shot

        # Only the audible region is periodic. The immutable source identity
        # also distinguishes revisions that have identical loop boundaries.
        start, end = playback.start, playback.end
        if key <= LIVE_FILTER_LIMIT and buf[start:end].nbytes > MAX_FILTER_BYTES:
            with layer._buf_lock:
                if layer.buffer is buf:
                    layer._aa_cache = None
            return

        def superseded():
            with layer._buf_lock:
                if layer.buffer is not buf:
                    return True
                current = playback_transport(layer)
                return (current.start, current.end, antialias_key(current.speed)) != (start, end, key)

        audio = _band_limit_for_speed(buf[start:end], key, cancelled=superseded, one_shot=one_shot)
        if audio is None:
            return
        candidate = FilteredRegion(buf, key, start, end, audio, one_shot)
        with layer._buf_lock:
            if candidate.matches(layer, playback_transport(layer)):
                layer._aa_cache = candidate

    overdub_transport = staticmethod(playback_transport)

    def mute(self, layer: Layer) -> None:
        """toggle mute on a layer."""
        with layer._buf_lock:
            if layer.state == LayerState.EMPTY:
                return
            layer.muted = not layer.muted
            if layer.state == LayerState.RECORDING:
                self._capture_muted = layer.muted
                return  # the take owns the state until it stops
            layer.state = LayerState.MUTED if layer.muted else LayerState.ACTIVE

    def solo(self, layer: Layer) -> None:
        """toggle solo on a layer. unsolos all others atomically."""
        with ExitStack() as stack:
            for slot_layer in sorted(self.layers, key=lambda l: l.slot):
                stack.enter_context(slot_layer._buf_lock)
            if layer.state == LayerState.EMPTY:
                return
            was_solo = layer.solo
            # unsolo everything first
            for l in self.layers:
                l.solo = False
            if not was_solo:
                layer.solo = True

    def clear(self, layer: Layer) -> None:
        """clear a layer's buffer. Undo is the session history's job."""
        if layer.state == LayerState.EMPTY:
            return
        with layer._buf_lock:
            layer.buffer = np.zeros((0, self.channels), dtype=np.float32)
            layer.duration_seconds = 0.0
            layer.playhead = 0
            layer._phase = 0.0
            layer.state = LayerState.EMPTY
            layer.muted = False
            layer.solo = False
            self._reset_playback_modifiers(layer)
            layer.waveform_data = []
            self._clear_provenance(layer)
            self._reset_loop_region(layer)
            self._new_audio(layer, new_take=True)

    def silence_all(self) -> list[str]:
        """force every non-empty layer into a silent playback state."""
        results: list[str] = []
        if self._capture is not None:
            self._capture_muted = True
        for layer in self.layers:
            with layer._buf_lock:
                layer.solo = False
                layer._gain = None
                layer.playhead = 0
                layer._phase = 0.0
                layer._clock = None
                layer._swap_fade = None
                if layer.is_empty:
                    layer.muted = False
                    continue
                if not layer.muted or layer.state != LayerState.MUTED:
                    results.append(f"silenced layer {layer.slot + 1}")
                layer.muted = True
                layer.state = LayerState.MUTED
        return results

    def overdub(self, layer: Layer, new_audio: np.ndarray, gain: float = 0.7, *, transport=None) -> None:
        """mix new audio into an existing layer at the current playhead position."""
        if layer.is_empty:
            self.assign_buffer(layer, new_audio)
            return

        # ensure stereo
        if new_audio.ndim == 1:
            new_audio = np.column_stack([new_audio, new_audio])

        with layer._buf_lock:
            source = layer.buffer
            revision = layer.waveform_revision
            phase, start, end, speed, reverse = transport or self.overdub_transport(layer)
        buf = source.copy()
        span = end - start
        if span <= 0 or end > len(buf):
            raise ValueError("recorded region has changed")
        _mix_take_into(buf, np.asarray(new_audio, dtype=np.float32), float(phase), int(start), int(end),
                       float(speed), bool(reverse), float(gain))

        # gentle clipping protection: only rescale when actually about to clip,
        # so repeated overdubs don't audibly duck the existing material
        peak = max(float(buf.max()), -float(buf.min()))
        if peak > 0.99:
            buf *= 0.98 / peak

        with layer._buf_lock:
            if revision != layer.waveform_revision:
                raise ValueError("take changed during overdub")
            buf.setflags(write=False)
            layer.buffer = buf
            layer._effect_epoch += 1
            self._clamp_loop_region(layer)
            self._new_audio(layer, new_take=False)
        layer.compute_waveform()

    def get_active_layers(self) -> list[Layer]:
        """return layers that should produce sound (respecting solo)."""
        any_solo = any(l.solo and not l.is_empty for l in self.layers)
        if any_solo:
            return [l for l in self.layers if l.solo and not l.is_empty]
        return [l for l in self.layers if not l.muted and not l.is_empty]

    # --- v2: derivation ---

    def find_empty_layer(self) -> Layer | None:
        """find the first empty layer slot."""
        for layer in self.layers:
            if layer.is_empty and layer.state != LayerState.RECORDING:
                return layer
        return None

    def assign_generated_buffer(
        self,
        layer: Layer,
        audio: np.ndarray,
        *,
        prompt: str,
        provider: str = "",
        parent: Layer | None = None,
        route: str | None = None,
        engine: str | None = None,
        model: str = "",
        volume: float | None = None,
        expected_take: int | None = None,
        one_shot: bool = False,
        preserve_source: bool = False,
    ) -> Layer | None:
        """Assign generated audio and metadata in one layer lock."""
        audio = coerce_audio_buffer(audio, peak=0 if preserve_source else 0.98)
        if audio.shape[0] == 0:
            raise ValueError("audio buffer must contain at least one sample")

        with layer._buf_lock:
            if layer.state == LayerState.RECORDING:
                return None
            if expected_take is not None and layer.take_version != expected_take:
                return None
            audio.setflags(write=False)
            layer.buffer = audio
            layer.duration_seconds = len(audio) / layer.sample_rate if layer.sample_rate > 0 else 0.0
            layer.playhead = 0
            layer._phase = 0.0
            layer.state = LayerState.ACTIVE
            layer.muted = False
            self._reset_playback_modifiers(layer)
            layer.one_shot = one_shot
            if volume is not None:
                layer.volume = float(volume)
            self._reset_loop_region(layer)
            # A variation may replace its own source. Capture the source
            # identity before resetting metadata on the destination.
            source = None if parent is None else (
                parent.id, parent.take_id, parent.generation_depth, parent.listening_route, parent.generation_engine
            )
            self._clear_provenance(layer)
            layer.source_type = SourceType.GENERATED
            layer.is_generated = True
            layer.generation_prompt = prompt
            layer.engine_provider = provider
            layer.generation_model = model or engine or ""
            if source is not None:
                parent_id, layer.parent_take_id, depth, layer.listening_route, layer.generation_engine = source
                layer.parent_layer_id = parent_id if parent_id != layer.id else None
                layer.generation_depth = depth + 1
            if route is not None:
                try:
                    layer.listening_route = ListeningRoute(route)
                except ValueError:
                    pass
            if engine is not None:
                try:
                    layer.generation_engine = GenerationEngine(engine)
                except ValueError:
                    pass
            self._new_audio(layer, new_take=True)
        layer.compute_waveform()
        return layer

    def set_loop_region(
        self,
        layer: Layer,
        start_sample: int,
        end_sample: int,
        enabled: bool = True,
    ) -> None:
        """set the loop region for a layer in sample offsets."""
        with layer._buf_lock:
            length = layer.length_samples
            if length <= 0:
                self._reset_loop_region(layer)
                return

            start = max(0, min(int(start_sample), length - 1))
            end = max(start + 1, min(int(end_sample), length))
            layer.looper.start_offset = start
            layer.looper.end_offset = end
            layer.looper.enabled = enabled
            if not enabled:
                layer.looper.fade_in_samples = 0
                layer.looper.fade_out_samples = 0
            self._clamp_loop_fades(layer)
            if enabled:
                self._enable_loop(layer)
                if not start <= absolute_position(layer) < end:
                    layer.playhead = start
                    layer._phase = float(start)

    def set_loop_fades(
        self,
        layer: Layer,
        fade_in_samples: int | None = None,
        fade_out_samples: int | None = None,
    ) -> None:
        """set loop fade lengths in samples."""
        with layer._buf_lock:
            length = layer.length_samples
            if length <= 0:
                layer.looper.fade_in_samples = 0
                layer.looper.fade_out_samples = 0
                return

            if not layer.looper.enabled and (fade_in_samples or fade_out_samples):
                layer.looper.start_offset = 0
                layer.looper.end_offset = length
                layer.looper.enabled = True
            if fade_in_samples is not None:
                layer.looper.fade_in_samples = max(0, int(fade_in_samples))
            if fade_out_samples is not None:
                layer.looper.fade_out_samples = max(0, int(fade_out_samples))
            self._clamp_loop_fades(layer)
            if layer.looper.enabled:
                self._enable_loop(layer)

    @staticmethod
    def _enable_loop(layer):
        if layer._ended:
            layer.playhead = layer.looper.start_offset
            layer._phase = float(layer.playhead)
            layer._clock = None
            layer._gain = None
        layer.one_shot = layer._ended = False
        layer.layer_mode = LayerMode.LOOPER
        layer.looper.enabled = True

    def set_playback_reverse(self, layer: Layer, enabled: bool) -> None:
        """toggle non-destructive reverse playback for all layer playback modes."""
        reverse = bool(enabled)
        with layer._buf_lock:
            layer.reverse = reverse
            layer.looper.reverse = reverse
            layer.sampler.reverse = reverse

    def set_inpaint_regions(
        self,
        layer: Layer,
        regions: list[tuple[int, int]],
    ) -> None:
        """store non-destructive inpaint regions as sample ranges."""
        with layer._buf_lock:
            length = layer.length_samples
            if length <= 0:
                layer.inpaint_regions = []
                return

            sanitized: list[tuple[int, int]] = []
            for raw_start, raw_end in regions:
                start = max(0, min(int(raw_start), length - 1))
                end = max(start + 1, min(int(raw_end), length))
                if end > start:
                    sanitized.append((start, end))
            layer.inpaint_regions = sanitized

    @staticmethod
    def _reset_playback_modifiers(layer: Layer) -> None:
        """clear per-buffer playback/DSP state when fresh audio is assigned."""
        layer.one_shot = layer._ended = False
        layer._gain = None
        layer._clock = None
        layer._aa_cache = None
        layer._swap_fade = None
        layer.reverse = False
        layer.looper.sync_to_master = False
        layer.looper.free_loop = True
        layer.looper.reverse = False
        layer.looper.half_speed = layer.looper.double_speed = False
        layer.sampler.reverse = False
        layer.sampler.start_point = layer.sampler.end_point = 0
        layer.sampler.transpose = 0
        layer.sampler.fine_tune = 0.0
        layer.speed = 1.0
        layer.pitch_semitones = 0.0
        layer.filter_type = None
        layer.filter_cutoff_hz = None
        layer.reverb_amount = 0.0
        layer.grain_density = 0.0
        layer.grain_size_ms = 120.0
        layer.grain_jitter = 0.0
        layer.effects_applied = []

    @staticmethod
    def _reset_loop_region(layer: Layer) -> None:
        """clear loop-region state for newly assigned or empty audio."""
        layer.looper.start_offset = 0
        layer.looper.end_offset = 0
        layer.looper.enabled = False
        layer.looper.fade_in_samples = 0
        layer.looper.fade_out_samples = 0
        layer.inpaint_regions = []

    @staticmethod
    def _clamp_loop_region(layer: Layer) -> None:
        """keep loop offsets valid after audio length changes."""
        length = layer.length_samples
        if length <= 0:
            LayerManager._reset_loop_region(layer)
            return

        sampler = layer.sampler
        sampler.start_point = max(0, min(int(sampler.start_point), length - 1))
        if sampler.end_point:
            sampler.end_point = max(sampler.start_point + 1, min(int(sampler.end_point), length))
        if not layer.looper.enabled:
            layer.looper.start_offset = max(0, min(int(layer.looper.start_offset), length - 1))
            if layer.looper.end_offset > 0:
                layer.looper.end_offset = max(layer.looper.start_offset + 1, min(int(layer.looper.end_offset), length))
            LayerManager._clamp_loop_fades(layer)
            LayerManager._clamp_inpaint_regions(layer)
            return

        raw_start = int(layer.looper.start_offset)
        raw_end = int(layer.looper.end_offset) if layer.looper.end_offset > 0 else length
        if raw_start >= length or raw_end <= raw_start:
            start = 0
            end = length
        else:
            start = max(0, min(raw_start, length - 1))
            end = max(start + 1, min(raw_end, length))
        layer.looper.start_offset = start
        layer.looper.end_offset = end
        LayerManager._clamp_loop_fades(layer)
        LayerManager._clamp_inpaint_regions(layer)

    @staticmethod
    def _clamp_loop_fades(layer: Layer) -> None:
        """keep loop fades inside the current loop length."""
        length = layer.length_samples
        if length <= 0:
            layer.looper.fade_in_samples = 0
            layer.looper.fade_out_samples = 0
            return

        start = max(0, min(int(layer.looper.start_offset), length - 1))
        end = int(layer.looper.end_offset) if layer.looper.end_offset > 0 else length
        end = min(max(start + 1, end), length)
        loop_len = max(1, end - start)
        max_fade = max(0, loop_len - 1)
        layer.looper.fade_in_samples = max(0, min(int(layer.looper.fade_in_samples), max_fade))
        layer.looper.fade_out_samples = max(0, min(int(layer.looper.fade_out_samples), max_fade))

    @staticmethod
    def _clamp_inpaint_regions(layer: Layer) -> None:
        """keep inpaint ranges valid after audio length changes."""
        length = layer.length_samples
        if length <= 0:
            layer.inpaint_regions = []
            return
        sanitized: list[tuple[int, int]] = []
        for raw_start, raw_end in layer.inpaint_regions:
            start = max(0, min(int(raw_start), length - 1))
            end = max(start + 1, min(int(raw_end), length))
            if end > start:
                sanitized.append((start, end))
        layer.inpaint_regions = sanitized

    def fork_layer(self, source: Layer) -> Layer | None:
        """Clone musical settings and the immutable audio into a new take."""
        with self.edit_lock:
            target = self.find_empty_layer()
            if target is None or source.is_empty or source.state == LayerState.RECORDING:
                return None
            clone = copy_layer(source)
            with target._buf_lock:
                for item in fields(Layer):
                    if item.name not in {"id", "slot", "take_version", "waveform_revision", "take_id", "name"}:
                        setattr(target, item.name, getattr(clone, item.name))
                target.take_id = uuid.uuid4().hex
                target._effect_epoch += 1
                target.take_version += 1
                target.waveform_revision += 1
                target._clock = target._swap_fade = None
                target._ended = clone._ended
                target._gain = None
                target._phase = clone._phase
                target._aa_cache = clone._aa_cache
                target.agent_listening = False
            return target

    def set_layer_mode(self, layer: Layer, mode: LayerMode) -> None:
        """set the behavior mode for a layer."""
        prepared = None
        if mode == LayerMode.SAMPLER and not layer.is_empty:
            staged = copy_layer(layer)
            staged.layer_mode = mode
            if playback_transport(staged).speed > LIVE_FILTER_LIMIT:
                self._try_prepare(staged)
                prepared = staged._aa_cache
        with layer._buf_lock:
            layer.layer_mode = mode
            if mode == LayerMode.LOOPER:
                self._enable_loop(layer)
            elif mode == LayerMode.SAMPLER:
                layer.looper.enabled = False
                if prepared is not None and prepared.matches(layer, playback_transport(layer)):
                    layer._aa_cache = prepared
            elif mode == LayerMode.RECORDER:
                layer.looper.enabled = False

    def get_lineage_chain(self, layer_id: str) -> list[Layer]:
        """get the derivation chain for a layer (oldest first)."""
        chain = []
        layer_map = {l.id: l for l in self.layers}
        current_id: str | None = layer_id

        visited = set()
        while current_id in layer_map and current_id not in visited:
            visited.add(current_id)
            current = layer_map[current_id]
            chain.append(current)
            current_id = current.live_parent_id(self.layers)

        chain.reverse()
        return chain


def copy_layer(layer: Layer) -> Layer:
    """Detach mutable settings and runtime state, sharing only read-only audio."""
    with layer._buf_lock:
        clone = replace(
            layer, looper=replace(layer.looper), sampler=replace(layer.sampler),
            effects_applied=list(layer.effects_applied), waveform_data=list(layer.waveform_data),
            inpaint_regions=list(layer.inpaint_regions),
        )
        clone._ended = layer._ended
        clone._phase = absolute_position(layer)
        clone._aa_cache = layer._aa_cache
    if clone.buffer.flags.writeable:
        clone.buffer = clone.buffer.copy()
        clone.buffer.setflags(write=False)
    restore_after_recording(clone)
    return clone


def restore_after_recording(layer: Layer | None) -> None:
    """leave RECORDING: empty, muted or active, according to the layer."""
    if layer is None or layer.state != LayerState.RECORDING:
        return
    if layer.is_empty:
        layer.state = LayerState.EMPTY
    else:
        layer.state = LayerState.MUTED if layer.muted else LayerState.ACTIVE


def _band_limit_for_speed(
    buf: np.ndarray, speed: float, *, cancelled: Callable[[], bool] | None = None, one_shot: bool = False,
) -> np.ndarray | None:
    """low-pass *buf* so that playing it at *speed* stays below Nyquist.

    zero-phase (forward-backward) and filtered circularly, so the loop seam
    stays continuous.
    """
    length = buf.shape[0]
    # Large transpositions only need a fraction of the source bandwidth.
    # For oversized regions keep one uniformly spaced, periodic grid. Cap
    # the cutoff at its own Nyquist as well as the target playback Nyquist.
    capacity = max(1, MAX_FILTER_BYTES // (4 * buf.shape[1]))
    size = min(length, capacity) if speed > LIVE_FILTER_LIMIT else length
    if not one_shot and speed > LIVE_FILTER_LIMIT and size == length and length <= 65536:
        # One short sampler cycle fits in a single transform. Use its own
        # period (including odd lengths) and avoid a large filter import.
        freq = np.fft.rfftfreq(length)
        gain = 1 / (1 + (np.tan(np.pi * freq) / math.tan(math.pi * 0.45 / speed)) ** 12)
        spectrum = np.fft.rfft(buf.astype(np.float64), axis=0)
        out = np.ascontiguousarray(np.fft.irfft(spectrum * gain[:, None], n=length, axis=0), dtype=np.float32)
        out.setflags(write=False)
        return out

    from scipy.signal import butter, sosfiltfilt

    if size < length:
        from scipy.ndimage import map_coordinates

        speed = max(speed, length / size)
    sos = butter(6, min(0.95, 0.9 / speed), btype="low", output="sos")
    # Keep the original circular boundary conditions. Interior tiles overlap
    # by more than the settling time of the slowest pole in either direction.
    margin = max(256, min(131072, math.ceil(64 * speed)))
    pad = max(margin, min(length, 4096))
    out = np.empty((size, buf.shape[1]), dtype=np.float32)
    tile = 131072
    for start in range(0, length, tile):
        if cancelled is not None and cancelled():
            return None
        end = min(start + tile, length)
        lo, hi = max(-pad, start - margin), min(length + pad, end + margin)
        if start == 0:
            lo = -pad
        if end == length:
            hi = length + pad
        if one_shot and (lo < 0 or hi > length):
            chunk = np.pad(buf[max(0, lo):hi], ((max(0, -lo), max(0, hi - length)), (0, 0)))
        elif lo < 0 or hi > length:
            chunk = buf[np.arange(lo, hi) % length]
        else:
            chunk = buf[lo:hi]
        filtered = sosfiltfilt(sos, chunk, axis=0)
        if size == length:
            out[start:end] = filtered[start - lo:end - lo]
        else:
            first = (start * size + length - 1) // length
            last = (end * size + length - 1) // length
            positions = np.arange(first, last, dtype=np.float64) * (length / size) - lo
            for channel in range(buf.shape[1]):
                map_coordinates(filtered[:, channel], [positions], output=out[first:last, channel])
    out.setflags(write=False)
    return out


def _mix_take_into(
    buf: np.ndarray,
    take: np.ndarray,
    phase: float,
    start: int,
    end: int,
    speed: float,
    reverse: bool,
    gain: float,
) -> None:
    """add *take* (recorded in real time) into *buf* along the playback path.

    playback reads region position phase + t*speed at output frame t, so the
    take sample heard at frame t belongs at that position. the take is
    resampled onto the buffer grid (linear interpolation; low-passed first
    when speed < 1 so it is not aliased), which keeps its level and leaves no
    gaps whatever the speed.
    """
    if take.ndim == 1:
        take = np.column_stack([take, take])
    frames = take.shape[0]
    if frames == 0:
        return
    span = end - start
    if speed < 0.999 and frames > 32:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(6, max(0.01, min(0.95, 0.9 * speed)), btype="low", output="sos")
        try:
            take = sosfiltfilt(sos, take, axis=0).astype(np.float32)
        except ValueError:
            pass
    phase = snap_frame(phase)
    first = math.ceil(phase)
    last = snap_frame(phase + (frames - 1) * speed)
    count = int(math.floor(last)) - first + 1
    if count <= 0:
        count = 1
        first = int(round(phase))
    region = buf[start:end]
    if reverse:
        region = region[::-1]
    direct = speed == 1.0 and phase == first
    # Bound both sides of the interpolation. np.interp converts its entire
    # source channel to contiguous doubles, even for a tiny output window.
    tile = max(1, int(65536 * min(speed, 1.0)))
    for offset in range(0, count, tile):
        n = min(tile, count - offset)
        if direct:
            values = take[offset:offset + n, :buf.shape[1]] * gain
        else:
            positions = first + offset + np.arange(n, dtype=np.float64)
            times = np.clip((positions - phase) / speed, 0.0, frames - 1)
            lo, hi = int(times[0]), min(frames, int(times[-1]) + 2)
            source_times = np.arange(lo, hi, dtype=np.float64)
            values = np.empty((n, buf.shape[1]), dtype=np.float32)
            for channel in range(buf.shape[1]):
                source = take[lo:hi, min(channel, take.shape[1] - 1)]
                values[:, channel] = np.interp(times, source_times, source)
            values *= gain
        base = (first + offset) % span
        if n > span:
            # A short loop can revisit the same destination many times.
            np.add.at(region, (base + np.arange(n)) % span, values)
        else:
            split = min(n, span - base)
            region[base:base + split] += values[:split]
            if split < n:
                region[:n - split] += values[split:]
