"""oram.audio.layer — layer state machine and operations.

manages up to 4 layers with dynamic creation, lineage tracking,
and mode-specific behavior (recorder, looper, sampler).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable

import numpy as np

from oram.audio.mixer import Mixer
from oram.audio.transport import FilteredRegion, absolute_position, antialias_key, playback_transport, snap_frame
from oram.constants import MAX_LAYERS
from oram.dsp.safety import coerce_audio_buffer, smoothstep
from oram.types import GenerationEngine, Layer, LayerMode, LayerState, ListeningRoute, SourceType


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
        self.on_take_finished: Callable[[bool], None] | None = None
        self.selected: int = 0  # index into self.layers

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

    def finish_recording(self, layer: Layer, buffer, *, overdub=False, transport=None, silent=False) -> None:
        """Publish a take and its undo step together, including timed completions."""
        with self.edit_lock:
            version = layer.take_version
            try:
                if buffer is not None and len(buffer):
                    if overdub:
                        self.overdub(layer, buffer, transport=transport)
                    else:
                        self.assign_recording(layer, buffer, muted=silent)
            finally:
                restore_after_recording(layer)
                if self.on_take_finished:
                    self.on_take_finished(layer.take_version != version)

    def assign_recording(self, layer: Layer, buffer: np.ndarray, *, muted: bool = False) -> None:
        self.assign_buffer(layer, buffer, new_recording=True, muted=muted)

    def assign_buffer(self, layer: Layer, buffer: np.ndarray, *, new_recording=False, muted=False) -> None:
        """assign a recorded buffer to a layer, making it active."""
        buffer = coerce_audio_buffer(buffer)
        if buffer.shape[0] == 0:
            raise ValueError("audio buffer must contain at least one sample")

        with layer._buf_lock:
            if new_recording:
                layer.source_type = SourceType.RECORDED
                layer.is_generated = False
                layer.generation_prompt = layer.parent_layer_id = None
                layer.generation_depth = 0
                layer.generation_engine = GenerationEngine.AUTO
                layer.engine_provider = ""
                layer.effects_applied = []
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
            layer.take_version += 1
            layer.waveform_revision += 1
        layer.compute_waveform()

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
        crossfade_ms: float = 0.0,
    ) -> None:
        """atomically swap a layer's buffer + metadata under its lock.

        used by DSP workers to safely replace audio while the mixer
        reads the buffer.  the GIL makes the single-pointer read safe;
        this method guarantees coherent metadata between reads.

        crossfade_ms > 0 makes the mixer fade from the old audio the listener
        is hearing into the new buffer over that time, so the swap does not
        click. the fade is played once; the new buffer itself is unchanged.
        """
        new_buf = coerce_audio_buffer(new_buf)
        if new_buf.shape[0] == 0:
            raise ValueError("audio buffer must contain at least one sample")

        with layer._buf_lock:
            if expected_revision is not None and layer.waveform_revision != expected_revision:
                raise ValueError("take changed during effect processing")
            old_buf = layer.buffer
            old_length = source_length if source_length is not None else layer.length_samples
            old_playhead = source_playhead if source_playhead is not None else absolute_position(layer)
            fade = 0
            if crossfade_ms > 0.0 and old_buf.shape[0] > 0 and layer.sample_rate > 0:
                fade = int(layer.sample_rate * crossfade_ms / 1000.0)
                fade = min(fade, old_buf.shape[0], new_buf.shape[0])
            swap_fade = self._capture_swap_fade(layer, fade) if fade >= 2 else None
            layer.buffer = new_buf
            if layer.sample_rate > 0:
                layer.duration_seconds = len(new_buf) / layer.sample_rate
            else:
                layer.duration_seconds = 0.0
            layer._clock = None
            if preserve_playhead and old_length:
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
            layer.waveform_revision += 1
        layer.compute_waveform()

    @staticmethod
    def _capture_swap_fade(layer: Layer, fade: int) -> SwapFade:
        """Read the outgoing signal with the same phase, filter and fades as playback."""
        tail = Mixer()._pull_block(layer, fade)
        ramp = smoothstep(fade)
        faded_tail = np.ascontiguousarray(tail * (1.0 - ramp)[:, np.newaxis], dtype=np.float32)
        return SwapFade(faded_tail=faded_tail, ramp=ramp[:, np.newaxis].astype(np.float32))

    # --- band-limited playback for speeds above unity ---

    def refresh_antialias_caches(self) -> None:
        """Prepare sped-up playback outside the audio callback."""
        for layer in self.layers:
            self.refresh_antialias_cache(layer)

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

        # Only the audible region is periodic. The immutable source identity
        # also distinguishes revisions that have identical loop boundaries.
        start, end = playback.start, playback.end
        audio = _band_limit_for_speed(buf[start:end], key)
        candidate = FilteredRegion(buf, key, start, end, audio)
        with layer._buf_lock:
            if candidate.matches(layer, playback_transport(layer)):
                layer._aa_cache = candidate

    overdub_transport = staticmethod(playback_transport)

    def mute(self, layer: Layer) -> None:
        """toggle mute on a layer."""
        if layer.state == LayerState.EMPTY:
            return
        layer.muted = not layer.muted
        if layer.state == LayerState.RECORDING:
            return  # the take owns the state until it stops
        layer.state = LayerState.MUTED if layer.muted else LayerState.ACTIVE

    def solo(self, layer: Layer) -> None:
        """toggle solo on a layer. unsolos all others."""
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
            layer.generation_prompt = None
            layer.parent_layer_id = None
            layer.generation_depth = 0
            layer.is_generated = False
            layer.source_type = SourceType.RECORDED
            layer.inpaint_regions = []
            self._reset_loop_region(layer)
            layer.take_version += 1
            layer.waveform_revision += 1

    def silence_all(self) -> list[str]:
        """force every non-empty layer into a silent playback state."""
        results: list[str] = []
        for layer in self.layers:
            with layer._buf_lock:
                layer.solo = False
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
        peak = float(np.max(np.abs(buf)))
        if peak > 0.99:
            buf *= 0.98 / peak

        with layer._buf_lock:
            if revision != layer.waveform_revision:
                raise ValueError("take changed during overdub")
            buf.setflags(write=False)
            layer.buffer = buf
            self._clamp_loop_region(layer)
            layer.take_version += 1
            layer.waveform_revision += 1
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
        volume: float | None = None,
        expected_take: int | None = None,
    ) -> Layer | None:
        """Assign generated audio and metadata in one layer lock."""
        audio = coerce_audio_buffer(audio)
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
            if volume is not None:
                layer.volume = float(volume)
            self._reset_loop_region(layer)
            layer.source_type = SourceType.GENERATED
            layer.is_generated = True
            layer.generation_prompt = prompt
            layer.engine_provider = provider
            if parent is not None:
                layer.parent_layer_id = parent.id
                layer.generation_depth = parent.generation_depth + 1
                layer.listening_route = parent.listening_route
                layer.generation_engine = parent.generation_engine
            else:
                layer.parent_layer_id = None
                layer.generation_depth = 0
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
            layer.take_version += 1
            layer.waveform_revision += 1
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
                layer.layer_mode = LayerMode.LOOPER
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
                layer.layer_mode = LayerMode.LOOPER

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
        layer._clock = None
        layer._aa_cache = None
        layer._swap_fade = None
        layer.reverse = False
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
        """clone a layer into an empty slot with a new ID."""
        target = self.find_empty_layer()
        if target is None:
            return None

        with source._buf_lock:
            source_audio = source.buffer.copy()
            source_metadata = {
                "volume": source.volume,
                "pan": source.pan,
                "source_type": source.source_type,
                "is_generated": source.is_generated,
                "parent_layer_id": source.parent_layer_id,
                "generation_depth": source.generation_depth,
                "generation_prompt": source.generation_prompt,
                "layer_mode": source.layer_mode,
                "looper_enabled": source.looper.enabled,
                "looper_sync_to_master": source.looper.sync_to_master,
                "looper_free_loop": source.looper.free_loop,
                "looper_start_offset": source.looper.start_offset,
                "looper_end_offset": source.looper.end_offset,
                "looper_fade_in_samples": source.looper.fade_in_samples,
                "looper_fade_out_samples": source.looper.fade_out_samples,
                "looper_reverse": source.looper.reverse,
                "looper_half_speed": source.looper.half_speed,
                "looper_double_speed": source.looper.double_speed,
                "reverse": source.reverse,
                "sampler_reverse": source.sampler.reverse,
                "speed": source.speed,
                "pitch_semitones": source.pitch_semitones,
                "filter_type": source.filter_type,
                "filter_cutoff_hz": source.filter_cutoff_hz,
                "reverb_amount": source.reverb_amount,
                "grain_density": source.grain_density,
                "grain_size_ms": source.grain_size_ms,
                "grain_jitter": source.grain_jitter,
                "inpaint_regions": source.inpaint_regions.copy(),
                "effects_applied": source.effects_applied.copy(),
            }

        self.assign_buffer(target, source_audio)
        with target._buf_lock:
            target.volume = source_metadata["volume"]
            target.pan = source_metadata["pan"]
            target.source_type = source_metadata["source_type"]
            target.is_generated = source_metadata["is_generated"]
            target.parent_layer_id = source_metadata["parent_layer_id"]
            target.generation_depth = source_metadata["generation_depth"]
            target.generation_prompt = source_metadata["generation_prompt"]
            target.layer_mode = source_metadata["layer_mode"]
            target.looper.enabled = source_metadata["looper_enabled"]
            target.looper.sync_to_master = source_metadata["looper_sync_to_master"]
            target.looper.free_loop = source_metadata["looper_free_loop"]
            target.looper.start_offset = source_metadata["looper_start_offset"]
            target.looper.end_offset = source_metadata["looper_end_offset"]
            target.looper.fade_in_samples = source_metadata["looper_fade_in_samples"]
            target.looper.fade_out_samples = source_metadata["looper_fade_out_samples"]
            target.looper.reverse = source_metadata["looper_reverse"]
            target.looper.half_speed = source_metadata["looper_half_speed"]
            target.looper.double_speed = source_metadata["looper_double_speed"]
            target.reverse = source_metadata["reverse"]
            target.sampler.reverse = source_metadata["sampler_reverse"]
            target.speed = source_metadata["speed"]
            target.pitch_semitones = source_metadata["pitch_semitones"]
            target.filter_type = source_metadata["filter_type"]
            target.filter_cutoff_hz = source_metadata["filter_cutoff_hz"]
            target.reverb_amount = source_metadata["reverb_amount"]
            target.grain_density = source_metadata["grain_density"]
            target.grain_size_ms = source_metadata["grain_size_ms"]
            target.grain_jitter = source_metadata["grain_jitter"]
            target.inpaint_regions = source_metadata["inpaint_regions"]
            target.effects_applied = source_metadata["effects_applied"]
            self._clamp_loop_region(target)
            target.waveform_revision += 1
        return target

    def set_layer_mode(self, layer: Layer, mode: LayerMode) -> None:
        """set the behavior mode for a layer."""
        with layer._buf_lock:
            layer.layer_mode = mode
            if mode == LayerMode.LOOPER:
                layer.looper.enabled = True
            elif mode == LayerMode.SAMPLER:
                layer.looper.enabled = False
            elif mode == LayerMode.RECORDER:
                layer.looper.enabled = False

    def get_lineage_chain(self, layer_id: str) -> list[Layer]:
        """get the derivation chain for a layer (oldest first)."""
        chain = []
        layer_map = {l.id: l for l in self.layers}
        current_id: str | None = layer_id

        while current_id and current_id in layer_map:
            chain.append(layer_map[current_id])
            current_id = layer_map[current_id].parent_layer_id

        chain.reverse()
        return chain


def restore_after_recording(layer: Layer | None) -> None:
    """leave RECORDING: empty, muted or active, according to the layer."""
    if layer is None or layer.state != LayerState.RECORDING:
        return
    if layer.is_empty:
        layer.state = LayerState.EMPTY
    else:
        layer.state = LayerState.MUTED if layer.muted else LayerState.ACTIVE


def _band_limit_for_speed(buf: np.ndarray, speed: float) -> np.ndarray:
    """low-pass *buf* so that playing it at *speed* stays below Nyquist.

    zero-phase (forward-backward) and filtered circularly, so the loop seam
    stays continuous.
    """
    from scipy.signal import butter, sosfiltfilt

    length = buf.shape[0]
    sos = butter(6, min(0.95, 0.9 / speed), btype="low", output="sos")
    # Even a one-sample cycle needs more than sosfiltfilt's 21-frame pad.
    pad = max(64, min(length, 4096))
    padded = np.pad(buf, ((pad, pad), (0, 0)), mode="wrap")
    filtered = sosfiltfilt(sos, padded, axis=0)[pad:pad + length]
    out = np.ascontiguousarray(filtered, dtype=np.float32)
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
    source_times = np.arange(frames, dtype=np.float64)
    for offset in range(0, count, 65536):
        positions = first + offset + np.arange(min(65536, count - offset), dtype=np.float64)
        times = np.clip((positions - phase) / speed, 0.0, frames - 1)
        values = np.empty((positions.shape[0], buf.shape[1]), dtype=np.float32)
        for channel in range(buf.shape[1]):
            values[:, channel] = np.interp(times, source_times, take[:, min(channel, take.shape[1] - 1)])
        steps = positions.astype(np.int64) % span
        indices = end - 1 - steps if reverse else start + steps
        np.add.at(buf, indices, values * gain)
