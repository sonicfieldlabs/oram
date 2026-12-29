"""The ORAM runtime shared by the dashboard, the local daemon and the TUI.

One object owns the session, layers, engines, router and undo history, and
exposes every operation the surfaces offer. The HTTP servers translate
requests into these calls and choose their own status codes. The TUI calls
the same methods from the keyboard loop.

Return values are plain dicts with a ``status`` of ``ok``, ``error``,
``partial`` or ``cancelled``.
"""

from __future__ import annotations

import logging
import math
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np

from oram import __version__
from oram.agent.controller import AgentController
from oram.audio.engine import MockAudioEngine, UnavailableAudioEngine
from oram.audio.importer import assign_imported_audio, decode_audio_bytes
from oram.audio.layer import LayerManager, copy_layer
from oram.audio.transport import marker_frame, playback_transport, waiting_for_filter
from oram.command.parser import CommandParser
from oram.command.result import ActionResult, Outcome
from oram.command.router import ActionRouter
from oram.command.schemas import (
    AnalyzeMixAction,
    ClearLayerAction,
    ExportMixAction,
    GenerateFromAction,
    OpenSessionAction,
    RecordAction,
    SetLoopRegionAction,
    SetPanAction,
    SetVolumeAction,
    StopRecordingAction,
)
from oram.config import BIT_DEPTHS, REC_FORMATS, SAMPLE_RATES, ConfigError, OramConfig, validate_export_format
from oram.engines.registry import EngineRegistry
from oram.engines.router import EngineRouter
from oram.gateway.usage import UsageTracker
from oram.service import stable_audio
from oram.service.history import HistoryBusy, SessionHistory, fresh_layer_snapshot, restore_layer
from oram.types import LayerMode, LayerState, Mode, OramSession
from oram_security import redact_mapping, redact_text

logger = logging.getLogger(__name__)

# Actions that change nothing undo could restore: reads, listening, exports,
# navigation and session naming. Generation is recorded by the router at the
# moment the result lands, so the slot is captured then, not at request time.
_NO_HISTORY_ACTIONS = frozenset({
    "unknown",
    "select_layer",
    "listen",
    "listen_again",
    "analyze_mix",
    "save_session",
    "open_session",
    "export_mix",
    "set_mode",
    "name_session",
    "quit",
    "stop_recording",
    "retrigger",
    "undo",
    "redo",
    "generate_layer",
    "generate_from",
    "regenerate",
    "kill_audio",
    "apply_effect",
    "remove_effect",
})

BLOCK_SIZES = (64, 128, 256, 512, 1024, 2048)
FORMATS = REC_FORMATS
_WAVEFORM_CACHE_MAX = 32
# how often engine availability is re-checked off the request path; some
# checks reach a local server, so state and listings read a snapshot instead
ENGINE_PROBE_SECONDS = 15.0
RESCAN_COOLDOWN_SECONDS = 2.0


class _EditLimitError(ValueError):
    """The requested timeline is longer than the provider or session permits."""


def _edit_duration(mode: str, duration: float, ranges: list[dict[str, float]], frames: int,
                   rate: int, limit: float) -> float:
    """Resolve the same timeline for file and layer inputs before dispatch."""
    length = frames / rate
    if mode == "inpaint":
        # Use the same frame rounding as splice_render. A nonempty interval in
        # seconds can still contain zero frames, or extend past the last one.
        if not ranges or any(
            not 0 <= r["start"] < r["end"] <= length
            or round(r["start"] * rate) >= round(r["end"] * rate)
            for r in ranges
        ):
            raise ValueError("select a valid inpaint region inside the source")
        duration = max(duration, length)
    elif mode == "continue":
        if duration <= length:
            duration += length
        if round(duration * rate) <= frames:
            raise ValueError("continuation must add at least one frame")
    if duration > min(380, limit):
        raise _EditLimitError("source and requested duration exceed the generation limit")
    return duration


def status_for_message(message: ActionResult) -> str:
    """Compatibility for callers that still request just the status."""
    return message.status


def build_gateway(config: OramConfig) -> dict | None:
    """Build the legacy ElevenLabs adapter map. Keys never leave the server."""
    if config.generator_backend not in ("elevenlabs", "auto") or not config.elevenlabs_api_key:
        return None
    gateway = {}
    for name, module, cls in (
        ("sfx", "oram.gateway.sfx", "SFXAdapter"),
        ("voice", "oram.gateway.voice", "VoiceAdapter"),
        ("music", "oram.gateway.music", "MusicAdapter"),
    ):
        try:
            adapter = getattr(__import__(module, fromlist=[cls]), cls)
            gateway[name] = adapter(api_key=config.elevenlabs_api_key)
        except Exception:
            logger.debug("gateway adapter %s unavailable", name, exc_info=True)
    return gateway or None


def build_engine_router(registry: EngineRegistry, config: OramConfig) -> EngineRouter | None:
    if registry.available_count <= 0:
        return None
    return EngineRouter(registry=registry, default_provider=config.preferred_provider)


def _round_seconds(samples: int, rate: int) -> float:
    return round(samples / rate, 3) if rate > 0 else 0.0


def _pct(samples: int, length: int) -> float:
    return round(samples / length * 100, 2) if length > 0 else 0.0


def _loop_payload_values(
    length: int,
    rate: int,
    enabled: bool,
    start: int,
    end_offset: int,
) -> dict[str, Any]:
    end = end_offset if end_offset > 0 else length
    return {
        "loop_enabled": enabled,
        "loop_start_pct": _pct(start, length),
        "loop_end_pct": _pct(end, length) if length > 0 else 100.0,
        "loop_start_seconds": _round_seconds(start, rate),
        "loop_end_seconds": _round_seconds(end, rate),
        "loop_duration_seconds": _round_seconds(end - start, rate),
    }


def loop_payload(layer) -> dict[str, Any]:
    """Loop region of a layer in percent and seconds."""
    with layer._buf_lock:
        length = layer.length_samples
        rate = layer.sample_rate
        enabled = layer.looper.enabled
        start = layer.looper.start_offset
        end_offset = layer.looper.end_offset
    return _loop_payload_values(length, rate, enabled, start, end_offset)


def _resolve_live_parent_id(
    layer,
    layer_id: str,
    parent_layer_id: str | None,
    parent_take_id: str | None,
    layers,
) -> str | None:
    if layers is None:
        return parent_layer_id
    if not parent_layer_id or parent_layer_id == layer_id:
        return None
    for source in layers:
        if source is layer:
            continue
        with source._buf_lock:
            if source.id == parent_layer_id and not source.is_empty:
                if parent_take_id is None or source.take_id == parent_take_id:
                    return source.id
    return None


def layer_state(layer, layers=None) -> dict[str, Any]:
    """Serialise one layer for clients. Never includes audio or secrets."""
    with layer._buf_lock:
        length = layer.length_samples
        empty = length <= 0
        rate = layer.sample_rate
        looper = layer.looper
        looper_enabled = looper.enabled
        looper_start = looper.start_offset
        looper_end = looper.end_offset
        looper_fade_in = looper.fade_in_samples
        looper_fade_out = looper.fade_out_samples
        looper_reverse = looper.reverse
        sampler_reverse = layer.sampler.reverse
        waveform = [0.0] * 64 if empty else list(layer.waveform_data)
        need_waveform = (not empty) and (not waveform)
        inpaint_raw = () if empty else tuple(layer.inpaint_regions)
        layer_id = layer.id
        take_id = layer.take_id
        audio_id = layer.audio_id
        parent_take_id = layer.parent_take_id
        unresolved_parent_layer_id = layer.unresolved_parent_layer_id
        generation_model = layer.generation_model
        slot = layer.slot
        name = layer.name
        state_value = layer.state.value
        source_type_value = layer.source_type.value
        layer_mode = layer.layer_mode
        one_shot = layer.one_shot
        ended = layer._ended
        preparing = (
            not empty
            and layer_mode == LayerMode.SAMPLER
            and waiting_for_filter(layer, playback_transport(layer))
        )
        duration_seconds = layer.duration_seconds
        muted = layer.muted
        solo = layer.solo
        volume = layer.volume
        pan = layer.pan
        output_level = float(getattr(layer, "output_level", 0.0))
        reverse = layer.reverse
        speed = layer.speed
        pitch_semitones = layer.pitch_semitones
        effects = list(layer.effects_applied)
        is_generated = layer.is_generated
        generation_prompt = layer.generation_prompt
        parent_layer_id = layer.parent_layer_id
        generation_depth = layer.generation_depth
        listening_route_value = layer.listening_route.value
        generation_engine_value = layer.generation_engine.value
        engine_provider = layer.engine_provider
        playhead = layer.playhead
        waveform_revision = layer.waveform_revision

    if need_waveform:
        waveform = layer.compute_waveform(64)

    loop = _loop_payload_values(length, rate, looper_enabled, looper_start, looper_end)
    loop_len = max(1, (looper_end if looper_end > 0 else length) - looper_start)
    fades = {
        "loop_fade_in_pct": 0.0 if empty else _pct(looper_fade_in, length),
        "loop_fade_out_pct": 0.0 if empty else _pct(looper_fade_out, length),
        "loop_fade_in_loop_pct": 0.0 if empty else _pct(looper_fade_in, loop_len),
        "loop_fade_out_loop_pct": 0.0 if empty else _pct(looper_fade_out, loop_len),
        "loop_fade_in_seconds": 0.0 if empty else _round_seconds(looper_fade_in, rate),
        "loop_fade_out_seconds": 0.0 if empty else _round_seconds(looper_fade_out, rate),
    }
    if empty:
        loop.update(loop_start_pct=0.0, loop_end_pct=100.0, loop_start_seconds=0.0, loop_end_seconds=0.0)
    inpaint = [
        {
            "start_pct": _pct(start, length),
            "end_pct": _pct(end, length),
            "start_seconds": _round_seconds(start, rate),
            "end_seconds": _round_seconds(end, rate),
        }
        for start, end in inpaint_raw
    ]
    live_parent = _resolve_live_parent_id(layer, layer_id, parent_layer_id, parent_take_id, layers)
    return {
        "id": layer_id,
        "take_id": take_id,
        "audio_id": audio_id,
        "parent_take_id": parent_take_id,
        "unresolved_parent_layer_id": unresolved_parent_layer_id,
        "generation_model": generation_model,
        "slot": slot + 1,
        "name": redact_text(name),
        "state": state_value,
        "source_type": source_type_value,
        "layer_mode": layer_mode.value,
        **({"one_shot": True, "playback_ended": ended} if one_shot else {}),
        **({"preparing_playback": True} if preparing else {}),
        "duration": round(duration_seconds, 3),
        "muted": muted,
        "solo": solo,
        "volume": round(volume, 3),
        "pan": round(pan, 3),
        "output_level": output_level,
        "reverse": reverse,
        "playback_reverse": bool(reverse or looper_reverse or sampler_reverse),
        "speed": round(speed, 2),
        "pitch_semitones": round(pitch_semitones, 1),
        "effects": effects,
        "is_generated": is_generated,
        "generation_prompt": redact_text(generation_prompt) if generation_prompt is not None else None,
        "parent_layer_id": live_parent,
        "generation_depth": generation_depth,
        "listening_route": listening_route_value,
        "generation_engine": generation_engine_value,
        "engine_provider": engine_provider,
        "waveform": waveform,
        "playhead_pct": 0.0 if empty else 100.0 if ended else round(playhead / length * 100, 1),
        "waveform_revision": waveform_revision,
        **{key: value for key, value in loop.items() if key != "loop_duration_seconds"},
        **fades,
        "inpaint_regions": inpaint,
    }


def waveform_peaks(layer, points: int) -> dict[str, Any]:
    """Min/max peaks and RMS per bucket, vectorised."""
    with layer._buf_lock:
        buffer = layer.buffer
        revision = layer.waveform_revision
        duration = layer.duration_seconds
    result = {"target": layer.slot + 1, "points": points, "revision": revision}
    length = buffer.shape[0]
    if length == 0:
        return {**result, "duration": 0.0, "peaks": [], "rms": []}
    edges = np.linspace(0, length, points + 1, dtype=np.int64)
    starts = edges[:-1]
    valid = edges[1:] > starts
    safe_starts = np.minimum(starts, length - 1)
    channels = 1 if buffer.ndim == 1 else buffer.shape[1]
    flat = buffer.reshape(-1)
    offsets = safe_starts * channels
    lows = np.minimum.reduceat(flat, offsets)
    highs = np.maximum.reduceat(flat, offsets)
    counts = np.maximum(1, (edges[1:] - starts) * channels)
    # Bound the double-precision square temporary even for one very wide
    # bucket. The partial first bucket of each tile goes to its original bin.
    sums = np.zeros(points, dtype=np.float64)
    tile = 65536
    for start in range(0, len(flat), tile):
        end = min(start + tile, len(flat))
        first = np.searchsorted(offsets, start, side="right") - 1
        last = np.searchsorted(offsets, end)
        local = offsets[first:last] - start
        local[0] = 0
        squared = np.square(flat[start:end], dtype=np.float64)
        sums[first:last] += np.add.reduceat(squared, local)
    rms = np.sqrt(sums / counts)
    lows = np.where(valid, lows, 0.0)
    highs = np.where(valid, highs, 0.0)
    rms = np.where(valid, rms, 0.0)
    return {
        **result,
        "duration": round(duration, 3),
        "peaks": [[round(float(lo), 5), round(float(hi), 5)] for lo, hi in zip(lows, highs)],
        "rms": [round(float(value), 5) for value in rms],
    }


@dataclass(frozen=True)
class _UploadTarget:
    slot: int
    epoch: int
    version: int
    sample_rate: int
    recording: bool


def _control_change(method):
    """Serialize control transitions with automatic stops and history restores."""
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self.mutate_lock:
            return method(self, *args, **kwargs)
    return locked


class OramRuntime:
    """Session, engines, router and history behind every ORAM surface."""

    LOG_LIMIT = 100

    def __init__(
        self,
        config: OramConfig,
        *,
        mock_audio: bool = False,
        library=None,
        llm_adapter=None,
        on_status: Callable[[str], None] | None = None,
        export_dir: Path | None = None,
    ):
        self.config = config
        self.mock_audio = bool(mock_audio or config.mock_audio)
        self._library = library
        self._export_dir = export_dir
        self.on_status = on_status
        self.logs: list[str] = []
        self.log_events = []
        self._log_lock = threading.Lock()
        self._waveform_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._waveform_lock = threading.Lock()
        # chosen devices by name: PortAudio indices shift when hardware is
        # plugged in or out, so the engine is rebuilt from the names
        self._device_names: dict[str, str | None] = {
            "input": config.input_device if isinstance(config.input_device, str) else None,
            "output": config.output_device if isinstance(config.output_device, str) else None,
        }
        self._last_rescan = float("-inf")
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False

        session_name = redact_text(config.session_name or f"oram_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.session = OramSession(
            id=session_name,
            scene=session_name,
            sample_rate=config.sample_rate,
            auto_listen=config.auto_listen,
        )
        self.layers = LayerManager(sample_rate=config.sample_rate, channels=config.channels_out)
        self._waveform_workers = [threading.Lock() for _ in self.layers.layers]
        self.session.layers = self.layers.layers
        self.mutate_lock = self.layers.edit_lock
        self._master_lock = threading.Lock()

        self.gateway = build_gateway(config)
        self.engine_registry = EngineRegistry.from_config(config)
        self.engine_router = build_engine_router(self.engine_registry, config)
        self._available_engines: frozenset[str] = self._probe_engines()
        self._probe_stop = threading.Event()
        self._probe_thread: threading.Thread | None = None
        self.agent = AgentController(llm_adapter=llm_adapter)
        self.history = SessionHistory(
            self.session,
            self.layers,
            mutate_lock=self.mutate_lock,
            capture_active=self._capture_active,
            before_session_restore=lambda: self.router.kill_all_audio(),
        )
        self.layers.on_take_finished = self.history.finish_take
        generator = None
        if config.generator_backend == "mock":
            from oram.summon.mock import MockSoundGenerator

            generator = MockSoundGenerator()
        self.router = ActionRouter(
            session=self.session,
            layer_manager=self.layers,
            engine=None,
            generator=generator,
            gateway=self.gateway,
            engine_registry=self.engine_registry,
            engine_router=self.engine_router,
            usage_tracker=UsageTracker(),
            llm_adapter=llm_adapter,
            config=config,
            session_dir=config.session_dir,
            on_status=self.append_log,
            history=self.history,
            on_generated_audio=self._store_generated,
        )
        self.engine = self._build_audio_engine()
        self.router.engine = self.engine

    # ── lifecycle ──

    @property
    def library(self):
        if self._library is None:
            from oram_library import OramLibrary

            self._library = OramLibrary()
        return self._library

    @property
    def export_dir(self) -> Path:
        return self._export_dir or (self.config.session_dir / "exports")

    def start(self) -> None:
        self.engine.start()
        self._log_audio_start()
        if self._probe_thread is None:
            self._probe_stop.clear()
            self._probe_thread = threading.Thread(
                target=self._probe_loop, name="oram-engine-probe", daemon=True,
            )
            self._probe_thread.start()

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
        self._probe_stop.set()
        self._probe_thread = None
        self.router.kill_all_audio()
        self.engine.stop()
        for worker in self.router._dsp_workers:
            worker.shutdown(wait=False, cancel_futures=True)

    def append_log(self, message: str) -> None:
        message = redact_text(message)
        with self._log_lock:
            self.logs.append(message)
            del self.logs[:-self.LOG_LIMIT]
            self.log_events.append({"id": uuid.uuid4().hex, "message": message, "time": datetime.now().timestamp()})
            del self.log_events[:-self.LOG_LIMIT]
        if self.on_status is not None:
            self.on_status(message)

    def _build_audio_engine(self):
        if self.mock_audio:
            self.append_log("audio: mock (configured)")
            return MockAudioEngine(
                session=self.session,
                layer_manager=self.layers,
                on_record_complete=self._on_record_complete,
                sample_rate=self.config.sample_rate,
                block_size=self.config.block_size,
            )
        self.config.input_device = self._pick_device("input")
        self.config.output_device = self._pick_device("output")
        try:
            from oram.audio.realtime import RealAudioEngine

            return RealAudioEngine(
                session=self.session,
                layer_manager=self.layers,
                on_record_complete=self._on_record_complete,
                sample_rate=self.config.sample_rate,
                block_size=self.config.block_size,
                input_device=self.config.input_device,
                output_device=self.config.output_device,
            )
        except Exception:
            logger.exception("real audio engine initialization failed")
            self.append_log("audio: real engine unavailable; mock disabled")
            return UnavailableAudioEngine(
                reason="real audio engine unavailable",
                sample_rate=self.config.sample_rate,
                block_size=self.config.block_size,
                input_device=self.config.input_device,
                output_device=self.config.output_device,
            )

    def _log_audio_start(self) -> None:
        if isinstance(self.engine, MockAudioEngine):
            return
        if self.engine.is_running():
            if bool(getattr(self.engine, "has_input", lambda: False)()):
                self.append_log("audio: real (input + speakers)")
            else:
                self.append_log("audio: output only (no input device)")
            return
        reason = getattr(self.engine, "reason", "hardware stream did not start")
        self.append_log(f"audio: unavailable ({reason}); mock disabled")

    def _pick_device(self, kind: str) -> int | None:
        """Resolve the chosen input or output to a current PortAudio index.

        Falls back to the system default (None) when the named device is gone;
        the name is kept so a later rescan picks it up again.
        """
        channel_key = f"max_{kind}_channels"
        current = getattr(self.config, f"{kind}_device")
        name = self._device_names.get(kind)
        try:
            devices = _query_devices()
        except Exception:
            return current if isinstance(current, int) else None
        if isinstance(current, int) and 0 <= current < len(devices):
            device = devices[current]
            if name is None:
                self._device_names[kind] = str(device["name"])
                return current
            if device["name"] == name and int(device[channel_key]) > 0:
                return current
        if name is None:
            return None
        for index, device in enumerate(devices):
            if device["name"] == name and int(device[channel_key]) > 0:
                return index
        self.append_log(f"audio: {kind} '{name}' not found; using the system default")
        return None

    def _capture_active(self) -> bool:
        return (self.engine.is_recording or self.engine.is_master_recording() or self.engine.is_command_capturing
                or self._master_status().get("finishing", False))

    @_control_change
    def rescan_devices(self) -> dict[str, Any]:
        """Re-read the hardware list after a device was plugged in or out.

        PortAudio only enumerates devices when it starts, so the stream is
        stopped and PortAudio restarted. Refused while recording.
        """
        engine = self.engine
        if self._capture_active():
            return {"status": "error", "error": "busy", "message": "finish recording before rescanning devices"}
        if self.mock_audio:
            return {"status": "ok", "message": "devices rescanned", **self.devices()}
        now = time.monotonic()
        if now - self._last_rescan < RESCAN_COOLDOWN_SECONDS:
            # several clients see the same hot-plug; restart the stream once
            return {"status": "ok", "message": "devices already rescanned", **self.devices()}
        self._last_rescan = now
        engine.stop()
        try:
            import sounddevice as sd

            sd._terminate()
            sd._initialize()
        except Exception:
            logger.exception("PortAudio could not be restarted")
        message = self.restart_audio_engine()
        self.append_log(f"devices rescanned: {message}")
        return {"status": "ok", "message": f"devices rescanned: {message}", **self.devices()}

    @_control_change
    def restart_audio_engine(self) -> str:
        if self._capture_active():
            raise RuntimeError("busy: finish recording before restarting audio")
        self.engine.stop()
        self.engine = self._build_audio_engine()
        self.router.engine = self.engine
        self.start()
        if not self.engine.is_running() and not isinstance(self.engine, MockAudioEngine):
            return "audio engine unavailable"
        if bool(getattr(self.engine, "has_input", lambda: True)()):
            return "audio engine restarted"
        return "audio engine restarted without input"

    def refresh_engines(self) -> None:
        """Rebuild the gateway and engine registry after provider keys change."""
        self.gateway = build_gateway(self.config)
        self.router.gateway = self.gateway
        self.engine_registry = EngineRegistry.from_config(self.config)
        self.engine_router = build_engine_router(self.engine_registry, self.config)
        self.router.engine_registry = self.engine_registry
        self.router.engine_router = self.engine_router
        self.refresh_engine_availability()

    # ── engine availability ──

    def _probe_engines(self) -> frozenset[str]:
        return frozenset(adapter.spec.id for adapter in self.engine_registry.get_available())

    def refresh_engine_availability(self) -> frozenset[str]:
        """Re-check every engine now. May block; call it off the event loop."""
        self._available_engines = self._probe_engines()
        return self._available_engines

    @property
    def available_engines(self) -> frozenset[str]:
        """Engines available at the last check (at most ENGINE_PROBE_SECONDS old)."""
        return self._available_engines

    def engine_summary(self) -> str:
        providers: dict[str, list[str]] = {}
        for spec in self.engine_registry.list_engines():
            if spec.id in self._available_engines:
                providers.setdefault(spec.provider.value, []).append(spec.id)
        if not providers:
            return "no engines available"
        return " | ".join(f"{name}: {', '.join(ids)}" for name, ids in sorted(providers.items()))

    def _probe_loop(self) -> None:
        stop = self._probe_stop
        while not stop.wait(ENGINE_PROBE_SECONDS):
            try:
                self.refresh_engine_availability()
            except Exception:
                logger.exception("engine availability check failed")

    def _on_record_complete(self, layer) -> None:
        if not self.session.auto_listen:
            self.append_log(f"recorded layer {layer.slot + 1} ({layer.duration_seconds:.1f}s)")
        self.router.on_record_complete(layer)

    def _store_generated(self, audio, prompt, provider, engine, tags=(), *, sample_rate, session_id, settings,
                         original=None):
        return self.library.store_sound(
            audio,
            sample_rate,
            prompt=prompt,
            provider=provider or "local",
            model=engine or "auto",
            session_id=session_id,
            settings=settings,
            original=original,
            tags=list(tags),
        )

    # ── state ──

    def _master_status(self) -> dict[str, Any]:
        recorder = getattr(self.engine, "_master_recorder", None)
        if recorder is None:
            return {"active": False, "dropped_frames": 0, "dropped_blocks": 0, "error": "", "partial_path": ""}
        status = dict(recorder.status())
        if status.get("error"):
            status["error"] = redact_text(status["error"])
        if status.get("partial_path"):
            status["partial_path"] = redact_text(status["partial_path"])
        return status

    def state(self) -> dict[str, Any]:
        """Fields every client reads. Servers add their own extras."""
        engine = self.engine
        capture_error = getattr(engine, "capture_error", "")
        last_cb_error = str(getattr(engine, "_last_callback_error", ""))
        return {
            "version": __version__,
            "mode": self.session.mode.value,
            "input_mode": self.session.input_mode,
            "scene": redact_text(self.session.scene),
            "sample_rate": self.session.sample_rate,
            "block_size": self.config.block_size,
            "bpm": self.session.bpm,
            **self.router.jobs.summary(),
            "audio_running": bool(engine.is_running()),
            "input_available": bool(getattr(engine, "has_input", lambda: True)()),
            "recording": engine.is_recording,
            "recording_seconds": round(getattr(getattr(engine, "_record_ring", None), "samples_written",
                                              getattr(engine, "_record_samples", 0)) / self.session.sample_rate, 3)
            if engine.is_recording else 0.0,
            "recording_finishing": getattr(engine, "_finishing", False),
            "master_writer": {key: value for key, value in self._master_status().items()
                              if key not in ("samples", "elapsed")},
            "capture_error": redact_text(capture_error) if capture_error else "",
            "master_recording": bool(getattr(engine, "is_master_recording", lambda: False)()),
            "master_recording_seconds": round(float(getattr(engine, "get_master_recording_seconds", lambda: 0.0)()), 2),
            "input_level": round(float(getattr(engine, "get_input_level", lambda: 0.0)()), 3),
            "output_level": round(float(getattr(engine, "get_output_level", lambda: 0.0)()), 3),
            "audio_callbacks": getattr(engine, "callback_count", 0),
            "audio_callback_max_ns": getattr(engine, "callback_max_ns", 0),
            "audio_callback_overruns": getattr(engine, "callback_overruns", 0),
            "audio_capture_missed_frames": getattr(engine, "capture_missed_frames", 0),
            "audio_callback_errors": int(getattr(engine, "_callback_error_count", 0)),
            "audio_input_overflows": getattr(engine, "input_overflows", 0),
            "audio_output_underflows": getattr(engine, "output_underflows", 0),
            "audio_callback_last_error": redact_text(last_cb_error) if last_cb_error else "",
            "auto_listen": self.session.auto_listen,
            "gateway": self.gateway_label(),
            "engine_count": len(self._available_engines),
            "edit_revision": self.session.edit_revision,
            "can_undo": self.history.can_undo,
            "can_redo": self.history.can_redo,
            "undo_label": redact_text(self.history.undo_label),
            "redo_label": redact_text(self.history.redo_label),
            "layers": [layer_state(layer, self.layers.layers) for layer in self.layers.layers],
        }

    def gateway_label(self) -> str:
        if self.config.elevenlabs_api_key:
            return "elevenlabs"
        if self.config.stability_api_key:
            return "stability"
        if self.config.fal_key:
            return "fal"
        return "mock"

    def engines(self, *, available_only: bool = False) -> list[dict[str, Any]]:
        available = self._available_engines
        result = []
        for spec in self.engine_registry.list_engines():
            if available_only and spec.id not in available:
                continue
            result.append({
                "id": spec.id,
                "provider": spec.provider.value,
                "label": spec.label,
                "mode": spec.mode.value,
                "requires_api_key": spec.requires_api_key,
                "available": spec.id in available,
                "capabilities": [cap.value for cap in spec.capabilities],
                "max_duration": spec.max_duration_seconds,
                "supports_streaming": spec.supports_streaming,
                "supports_seed": spec.supports_seed,
                "supports_audio_input": spec.supports_audio_input,
                "cost_per_second": spec.cost_per_second,
                "latency_profile": spec.latency_profile,
            })
        return result

    # ── commands and history ──

    def route(self, action, raw_text: str | None = None) -> ActionResult:
        """Keep local edits independent of recordings on other layers."""
        name = action.action
        if name in {"record", "overdub", "open_session"} and self.engine.is_recording:
            return ActionResult.reject("busy: a take is already recording", "busy")
        if name in {"undo", "redo"}:
            reply = self._restore_edit(name)
            if reply["status"] == "error":
                return ActionResult.reject(reply["message"], reply["error"])
            return ActionResult(reply["message"], Outcome(reply["outcome"]), changed=reply["changed"])
        if name in _NO_HISTORY_ACTIONS and name not in {"select_layer", "kill_audio", "set_mode", "name_session", "retrigger"}:
            return self.router.route(action, raw_text=raw_text)
        with self.mutate_lock:
            if name in _NO_HISTORY_ACTIONS:
                return self.router.route(action, raw_text=raw_text)
            target = getattr(action, "target", None)
            layer = None
            if target == "all" and name not in {"mute_layer", "set_volume", "set_pan", "apply_effect"}:
                return ActionResult.reject("invalid layer target")
            if target not in (None, "all") and name not in {"solo_layer", "fork_layer"}:
                layer, error = self._layer_or_error(target)
                if error:
                    return ActionResult.reject(error["message"])
            if name in {"record", "overdub"} and self.engine.is_recording:
                return ActionResult.reject("busy: a take is already recording", "busy")
            if self.engine.is_recording:
                if layer is None:
                    return ActionResult.reject("busy: finish recording before a multi-layer edit", "busy")
                if layer.state == LayerState.RECORDING and name not in {"mute_layer", "set_volume", "set_pan"}:
                    return ActionResult.reject("busy: this layer is recording", "busy")
            label = redact_text((raw_text or ""))[:60]
            if not label or label.startswith(("key:", "api:", "ws:", "auto-listen")):
                label = str(name).replace("_", " ")
            if raw_text == "api:record":
                label = "recording"
            if name in {"record", "overdub"}:
                if layer is None:
                    return ActionResult.reject("invalid recording target")
                self.history.begin_take(label, layer)
                try:
                    return self.router.route(action, raw_text=raw_text)
                finally:
                    if not self.engine.is_recording:
                        self.history.finish_take(False)
            slots = range(len(self.layers.layers)) if layer is None else None
            with self.history.step(label, layer, slots=slots) as step:
                result = self.router.route(action, raw_text=raw_text)
                step.keep = result.outcome == Outcome.COMMITTED
            if not step.keep:
                return result
            outcome = Outcome.COMMITTED if step.changed else Outcome.UNCHANGED
            return ActionResult(str(result), outcome, changed=step.changed)

    def command(self, text: str, provider: str = "", model: str = "auto") -> dict[str, Any]:
        # A Local submission also keeps unrecognised commands out of an
        # optional external language-model fallback.
        if provider == "local":
            action = CommandParser().parse(text)
        else:
            action = self.agent.process_command(text)
        if hasattr(action, "provider"):
            if provider not in ("", "auto") and action.provider not in ("", "auto", provider):
                return ActionResult.reject("command conflicts with selected provider").payload()
            updates = {}
            if provider and action.provider in ("", "auto"):
                updates["provider"] = provider
            if model not in ("", "auto") and hasattr(action, "engine"):
                if action.engine not in ("", "auto", "sfx", "voice", "music", model):
                    return ActionResult.reject("command conflicts with selected model").payload()
                updates["engine"] = model
            if updates:
                from pydantic import ValidationError

                try:
                    action = type(action).model_validate({**action.model_dump(), **updates})
                except ValidationError as exc:
                    detail = exc.errors()[0]["msg"] if exc.errors() else "invalid parameters"
                    return ActionResult.reject(f"invalid command parameters: {detail}", "invalid_request").payload()
        message = self.route(action, raw_text=redact_text(text))
        return redact_mapping({**message.payload(), "action": action.model_dump()})

    def parse_action(self, text: str) -> dict[str, Any]:
        """Parse command text without changing anything."""
        return redact_mapping({"status": "ok", "action": CommandParser().parse(text).model_dump()})

    def _history_result(self, verb: str, label: str | None) -> dict[str, Any]:
        if label is None:
            message = f"nothing to {verb}"
        else:
            message = f"{verb}: {label or 'last action'}"
            self.append_log(message)
        return {
            **ActionResult(message, Outcome.UNCHANGED if label is None else Outcome.COMMITTED,
                           changed=() if label is None else self.history.last_changed).payload(),
            "can_undo": self.history.can_undo,
            "can_redo": self.history.can_redo,
        }

    @_control_change
    def _restore_edit(self, verb: str) -> dict[str, Any]:
        try:
            label = self.history.undo() if verb == "undo" else self.history.redo()
        except HistoryBusy as exc:
            return ActionResult.reject(str(exc), "busy").payload()
        return self._history_result(verb, label)

    def undo(self) -> dict[str, Any]:
        return self._restore_edit("undo")

    def redo(self) -> dict[str, Any]:
        return self._restore_edit("redo")

    def reset(self) -> dict[str, Any]:
        """Refuse immediately while Stop owns the take, then recheck under the lock."""
        busy = ActionResult.reject("finish recording before reset", "busy")
        if self._capture_active():
            return busy.payload()
        with self.mutate_lock:
            if self._capture_active():
                return busy.payload()
            with self.history.step("nuke reset") as step:
                results = self.reset_audio_state()
        self.append_log("reset all audio")
        return {**ActionResult("reset all audio", changed=step.changed).payload(), "actions": results}

    def reset_audio_state(self) -> list[str]:
        with self.mutate_lock:
            results = self.router.kill_all_audio()
            self.router._pending_clear_target = None
            self.router._pending_clear_ts = 0.0
            for slot, layer in enumerate(self.layers.layers):
                restore_layer(layer, fresh_layer_snapshot(
                    slot, sample_rate=self.layers.sample_rate, channels=self.layers.channels,
                ))
            self.layers.selected = 0
            self.session.layers = self.layers.layers
            self.session.mode = Mode.RECORD
            self.session.selected_layer = 0
            self.session.listening = False
            self.session.auto_listen = bool(self.config.auto_listen)
            self.session.input_mode = "prompt"
            self.session.bpm = None
            self.session.archive_epoch += 1
            self.session.archive_folder = None
            self.session.generated_bed_id = None
        results.append("cleared all layers")
        return results

    # ── saved sessions ──

    def sessions(self) -> dict[str, Any]:
        """Saved session archives, newest first."""
        from oram.archive.session import list_sessions

        session_dir = Path(self.router.session_dir)
        return {"status": "ok", "session_dir": str(session_dir), "sessions": list_sessions(session_dir)}

    def open_session(self, name: str = "latest") -> dict[str, Any]:
        """Replace the layers with a saved archive (undoable)."""
        name = str(name or "latest").strip()[:128] or "latest"
        message = self.route(OpenSessionAction(name=name), raw_text=f"open session {name}")
        return message.payload()

    # ── recording ──

    def record_start(self, target: int | str = "selected", duration: float | None = None) -> dict[str, Any]:
        message = self.route(RecordAction(target=target, duration=duration), raw_text="api:record")
        if message.status == "error":
            return {**message.payload(), "recording": self.engine.is_recording}
        return {**message.payload(), "message": "recording started", "recording": True}

    def record_stop(self) -> dict[str, Any]:
        message = self.route(StopRecordingAction(), raw_text="api:stop")
        return {**message.payload(), "recording": self.engine.is_recording}

    def master_record(self, action: str) -> dict[str, Any]:
        # Serialize master requests without holding the shared edit lock
        # through the writer join. Layer Stop and Silence must remain available.
        if not self._master_lock.acquire(blocking=False):
            return ActionResult.reject("master recording request in progress", "busy").payload()
        try:
            if action == "start":
                return self._start_master()
            if action == "stop":
                return self._stop_master()
            return {"status": "error", "message": "invalid master recording action"}
        finally:
            self._master_lock.release()

    @_control_change
    def _start_master(self) -> dict[str, Any]:
        if self._master_status().get("finishing"):
            return ActionResult.reject("master recording is still being saved", "busy").payload()
        if self.engine.is_master_recording():
            return {
                "status": "ok",
                "recording": True,
                "elapsed": round(float(self.engine.get_master_recording_seconds()), 2),
            }
        filename = f"master_recording_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.wav"
        path = self.export_dir / filename
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.engine.start_master_recording(path)
        except Exception:
            logger.exception("master recording failed to start")
            return {"status": "error", "message": "master recording failed to start", "recording": False}
        self.append_log(f"master recording started → {path}")
        return {"status": "ok", "recording": True, "path": str(path), "filename": path.name}

    def _stop_master(self) -> dict[str, Any]:
        with self.mutate_lock:
            engine = self.engine
            info = self._master_status()
            if not engine.is_master_recording() and not info.get("pending"):
                return {"status": "error", "message": info.get("error") or "master recording is not active",
                        "recording": False, **info}
        try:
            result = engine.stop_master_recording()
        except TimeoutError as exc:
            return {**ActionResult(str(exc), Outcome.QUEUED).payload(), "recording": False, **self._master_status()}
        except Exception:
            logger.exception("master recording failed to stop")
            info = self._master_status()
            return {"status": "error", "message": info.get("error") or "master recording failed to stop",
                    "recording": False, **info}
        self.append_log(f"master recording exported → {result.get('path', '')} ({float(result.get('duration', 0.0)):.1f}s)")
        return {"status": "ok", "recording": False, "message": "master recording exported", **result}

    # ── layers ──

    def _layer_or_error(self, target):
        try:
            return self.layers.get_layer(target), None
        except (ValueError, TypeError):
            return None, {"status": "error", "error": "invalid_layer", "message": "invalid layer"}

    def clear_layer(self, target: int | str = "selected") -> dict[str, Any]:
        message = self.route(ClearLayerAction(target=target, confirmed=True), raw_text=f"clear layer {target}")
        return message.payload()

    def set_volume(self, target: int | str, volume: float, gesture: str | None = None) -> dict[str, Any]:
        """Set a layer's gain (0–2). Live fader moves fold into one undo step."""
        if target == "all":
            message = self.route(SetVolumeAction(target="all", volume=volume), raw_text="volume all layers")
            return message.payload()
        return self._set_mix_param(target, "volume", volume, 0.0, 2.0, gesture)

    def set_pan(self, target: int | str, pan: float, gesture: str | None = None) -> dict[str, Any]:
        """Set a layer's pan (-1 left … 1 right). Live moves fold into one undo step."""
        if target == "all":
            message = self.route(SetPanAction(target="all", pan=pan), raw_text="pan all layers")
            return message.payload()
        return self._set_mix_param(target, "pan", pan, -1.0, 1.0, gesture)

    @_control_change
    def _set_mix_param(self, target, name: str, value, low: float, high: float, gesture=None) -> dict[str, Any]:
        # set directly rather than through the router: a fader sends many
        # updates a second, and none of them belong in the command log
        layer, error = self._layer_or_error(target)
        if error:
            return error
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = float("nan")
        if not math.isfinite(value):
            return {"status": "error", "error": "invalid_value", "message": f"invalid {name}"}
        value = max(low, min(high, value))
        slot = int(layer.slot)
        changed = float(getattr(layer, name)) != value
        if changed:
            key = f"{name}:{slot}"
            if isinstance(gesture, str) and gesture:
                key = f"gesture:{key}:{gesture[:80]}"
            with self.history.step(f"{name} layer {slot + 1}", layer, coalesce=key):
                setattr(layer, name, value)
        result = ActionResult(
            f"layer {slot + 1} {name}: {value:.2f}", Outcome.COMMITTED if changed else Outcome.UNCHANGED,
            changed=(f"layers.{slot + 1}.{name}",) if changed else (),
        )
        return {**result.payload(), "layer": slot + 1, name: value}

    @_control_change
    def upload_target(self, target: int) -> _UploadTarget:
        layer = self.layers.get_layer(target)
        return _UploadTarget(layer.slot, self.session.archive_epoch, layer.take_version,
                             self.session.sample_rate, layer.state == LayerState.RECORDING)

    def upload_layer(self, *, target: int, filename: str, data: bytes,
                     expected: _UploadTarget | None = None) -> dict[str, Any]:
        """Decode off-lock and publish only to the take that accepted this upload."""
        expected = expected or self.upload_target(target)
        if expected.recording:
            return ActionResult.reject("layer is recording", "busy").payload()
        audio, sample_rate = decode_audio_bytes(data, target_sample_rate=expected.sample_rate)
        with self.mutate_lock:
            if self.upload_target(target) != expected or sample_rate != expected.sample_rate:
                return ActionResult.reject("destination changed during import", "busy").payload()
            layer = self.layers.layers[expected.slot]
            with self.history.step(f"upload layer {target}", layer) as step:
                assign_imported_audio(self.layers, layer, audio, filename=filename, sample_rate=sample_rate)
        self.append_log(f"uploaded {filename} → layer {target}")
        return {
            **ActionResult(f"uploaded {filename} to layer {target}", changed=step.changed).payload(),
            "layer": target,
            "filename": filename,
            "duration": round(float(audio.shape[0]) / sample_rate, 3),
            "sample_rate": sample_rate,
        }

    def export_layer(self, target: int | str) -> dict[str, Any]:
        from oram.archive.safety import safe_segment
        from oram.audio.export import write_layer_file

        with self.mutate_lock:
            layer, error = self._layer_or_error(target)
            if error:
                return error
            if layer.is_empty:
                return {"status": "error", "error": "empty", "message": f"layer {layer.slot + 1} is empty"}
            safe_name = safe_segment(layer.name, fallback=f"layer_{layer.slot + 1}")
            rec_format, bit_depth = self.config.rec_format, self.config.bit_depth
            with layer._buf_lock:
                buffer, sample_rate = layer.buffer, layer.sample_rate
        path = self.export_dir / f"layer_{layer.slot + 1}_{safe_name}.{rec_format}"
        try:
            path = write_layer_file(path, buffer, sample_rate, bit_depth)
        except Exception:
            logger.exception("layer export failed")
            self.append_log("layer export failed; see the server log for details")
            return {"status": "error", "error": "export_failed", "message": "layer export failed"}
        self.append_log(f"exported layer {layer.slot + 1} → {path}")
        return {"status": "ok", "kind": "raw_stem", "message": f"layer {layer.slot + 1} stem exported",
                "path": str(path), "filename": path.name}

    def export_mix(self) -> dict[str, Any]:
        from oram.audio.export import export_mix

        with self.mutate_lock:
            fmt, depth = self.config.rec_format, self.config.bit_depth
            manager = self.layers.snapshot()
        path = self.export_dir / f"master_mix_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.{fmt}"
        try:
            path = export_mix(manager, path, manager.sample_rate, bit_depth=depth)
        except Exception:
            logger.exception("master mix export failed")
            self.append_log("master mix export failed; see the server log for details")
            return {"status": "error", "message": "master mix export failed"}
        self.append_log(f"master mix exported → {path}")
        return {"status": "ok", "kind": "audible_mix", "message": "master mix exported", "path": str(path)}

    def export_session_mix(self) -> dict[str, Any]:
        """Export through the router's archive path (used by the daemon)."""
        message = self.router.route(ExportMixAction(), raw_text="api:export")
        return message.payload()

    def analyze(self) -> dict[str, Any]:
        message = self.router.route(AnalyzeMixAction(), raw_text="api:analyze")
        return message.payload()

    @_control_change
    def set_loop_region(
        self,
        target: int | str = "selected",
        start_pct: float | None = None,
        end_pct: float | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        layer, error = self._layer_or_error(target)
        if error:
            return error
        action = SetLoopRegionAction(
            target=target,
            start_pct=start_pct,
            end_pct=end_pct,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            enabled=enabled,
        )
        message = self.route(action, raw_text="loop region")
        ok = message.status == "ok"
        if ok:
            client_message = f"loop {'enabled' if layer.looper.enabled else 'disabled'} on layer {layer.slot + 1}"
        elif layer.is_empty:
            client_message = "layer is empty"
        elif (start_pct is not None and end_pct is not None and start_pct >= end_pct) or (
            start_seconds is not None and end_seconds is not None and start_seconds >= end_seconds
        ):
            client_message = "invalid loop region"
        else:
            client_message = "loop region could not be updated"
        return {
            "status": "ok" if ok else "error",
            "message": client_message,
            "target": layer.slot + 1,
            **loop_payload(layer),
        }

    @_control_change
    def set_loop_fades(
        self,
        target: int | str = "selected",
        fade_in_pct: float | None = None,
        fade_out_pct: float | None = None,
        fade_in_seconds: float | None = None,
        fade_out_seconds: float | None = None,
    ) -> dict[str, Any]:
        layer, error = self._layer_or_error(target)
        if error:
            return error
        if layer.is_empty or layer.length_samples <= 0:
            return {"status": "error", "message": f"layer {layer.slot + 1} is empty — cannot set loop fades"}

        if layer.state == LayerState.RECORDING:
            return {"status": "error", "error": "busy", "message": "this layer is recording"}
        with self.history.step("loop fades", layer):
            self.layers.set_loop_fades(
                layer,
                marker_frame(layer, fade_in_seconds, fade_in_pct),
                marker_frame(layer, fade_out_seconds, fade_out_pct),
            )
        fade_in = _round_seconds(layer.looper.fade_in_samples, layer.sample_rate)
        fade_out = _round_seconds(layer.looper.fade_out_samples, layer.sample_rate)
        self.append_log(f"loop fades: layer {layer.slot + 1} in {fade_in:.2f}s out {fade_out:.2f}s")
        return {"status": "ok", "target": layer.slot + 1, "fade_in_seconds": fade_in, "fade_out_seconds": fade_out}

    @_control_change
    def set_inpaint_regions(self, target: int | str = "selected", regions=()) -> dict[str, Any]:
        layer, error = self._layer_or_error(target)
        if error:
            return error
        if layer.is_empty or layer.length_samples <= 0:
            return {"status": "error", "message": f"layer {layer.slot + 1} is empty — cannot set inpaint regions"}
        spans = []
        for region in regions:
            start_pct = float(region["start_pct"] if isinstance(region, dict) else region.start_pct)
            end_pct = float(region["end_pct"] if isinstance(region, dict) else region.end_pct)
            lo, hi = min(start_pct, end_pct), max(start_pct, end_pct)
            if hi - lo >= 0.1:
                spans.append((int(lo / 100.0 * layer.length_samples), int(hi / 100.0 * layer.length_samples)))
        if layer.state == LayerState.RECORDING:
            return {"status": "error", "error": "busy", "message": "this layer is recording"}
        with self.history.step("inpaint regions", layer):
            self.layers.set_inpaint_regions(layer, spans)
        self.append_log(f"inpaint regions: layer {layer.slot + 1} × {len(layer.inpaint_regions)}")
        return {
            "status": "ok",
            "target": layer.slot + 1,
            "regions": [
                {"start_seconds": _round_seconds(start, layer.sample_rate), "end_seconds": _round_seconds(end, layer.sample_rate)}
                for start, end in layer.inpaint_regions
            ],
        }

    @_control_change
    def set_playback_reverse(self, target: int | str = "selected", enabled: bool | None = None) -> dict[str, Any]:
        layer, error = self._layer_or_error(target)
        if error:
            return error
        if layer.is_empty:
            return {"status": "error", "message": f"layer {layer.slot + 1} is empty — cannot reverse playback"}
        current = bool(layer.reverse or layer.looper.reverse or layer.sampler.reverse)
        enabled = (not current) if enabled is None else bool(enabled)
        if enabled != current:
            if layer.state == LayerState.RECORDING:
                return {"status": "error", "error": "busy", "message": "this layer is recording"}
            with self.history.step("reverse playback", layer):
                self.layers.set_playback_reverse(layer, enabled)
        self.append_log(f"reverse playback {'on' if enabled else 'off'}: layer {layer.slot + 1}")
        return {"status": "ok", "target": layer.slot + 1, "enabled": enabled}

    def waveform(self, target: int, points: int = 1024) -> dict[str, Any]:
        points = max(64, min(int(points), 2048))
        layer, error = self._layer_or_error(target)
        if error:
            return {**error, "error": "invalid layer", "target": target}
        # Coalesce repeated requests for a slot without blocking other slots.
        with self._waveform_workers[layer.slot]:
            key = (layer.id, layer.waveform_revision, layer.take_version, points)
            with self._waveform_lock:
                cached = self._waveform_cache.get(key)
                if cached is not None:
                    self._waveform_cache.move_to_end(key)
                    return cached
            result = waveform_peaks(layer, points)
            if result["revision"] == key[1]:
                with self._waveform_lock:
                    self._waveform_cache[key] = result
                    while len(self._waveform_cache) > _WAVEFORM_CACHE_MAX:
                        self._waveform_cache.popitem(last=False)
            return result

    # ── session settings (not undoable: they are UI state, not content) ──

    @_control_change
    def set_input_mode(self, mode: str) -> dict[str, Any]:
        previous = "listen" if self.session.auto_listen else self.session.input_mode
        if mode in {"audio", "listen", "prompt"} and mode != previous:
            if self.engine.is_command_capturing:
                self.engine.stop_command_capture()
            self.session.listening = False
        if mode == "listen":
            self.session.input_mode = "prompt"
            self.session.auto_listen = True
        elif mode in ("prompt", "audio"):
            self.session.input_mode = mode
            self.session.auto_listen = False
        else:
            return {"status": "error", "message": f"unknown input mode: {mode}"}
        self.append_log(f"input mode: {mode}")
        return {"status": "ok", "mode": mode, "input_mode": self.session.input_mode, "auto_listen": self.session.auto_listen}

    def toggle_auto_listen(self) -> dict[str, Any]:
        self.session.auto_listen = not self.session.auto_listen
        self.append_log(f"auto listen: {'on' if self.session.auto_listen else 'off'}")
        return {"status": "ok", "auto_listen": self.session.auto_listen}

    def devices(self) -> dict[str, Any]:
        devices = []
        default_in = default_out = -1
        try:
            import sounddevice as sd

            for index, device in enumerate(_query_devices()):
                devices.append({
                    "id": int(index),
                    "name": str(device["name"]),
                    "max_input_channels": int(device["max_input_channels"]),
                    "max_output_channels": int(device["max_output_channels"]),
                    "default_samplerate": float(device["default_samplerate"]),
                    "is_input": bool(device["max_input_channels"] > 0),
                    "is_output": bool(device["max_output_channels"] > 0),
                })
            defaults = sd.default.device
            pair = defaults if isinstance(defaults, (list, tuple)) else (defaults, defaults)
            default_in, default_out = int(pair[0]), int(pair[1])
        except Exception:
            logger.debug("audio device query failed", exc_info=True)
        return {
            "devices": devices,
            "default_input": default_in,
            "default_output": default_out,
            "current_input": self.config.input_device,
            "current_output": self.config.output_device,
            "current_input_name": self._device_names.get("input"),
            "current_output_name": self._device_names.get("output"),
            "current_sample_rate": self.config.sample_rate,
            "current_format": self.config.rec_format,
            "current_bit_depth": self.config.bit_depth,
        }

    @_control_change
    def update_settings(
        self,
        *,
        fields_set: set[str] | frozenset[str] = frozenset(),
        input_device: int | None = None,
        output_device: int | None = None,
        sample_rate: int | None = None,
        block_size: int | None = None,
        bit_depth: int | None = None,
        rec_format: str | None = None,
    ) -> dict[str, Any]:
        """Apply audio settings; ``fields_set`` says which device fields were sent."""
        changes: list[str] = []
        restart = False
        requested_input = None if input_device == -1 else input_device
        requested_output = None if output_device == -1 else output_device

        try:
            validate_export_format(
                self.config.rec_format if rec_format is None else rec_format,
                self.config.bit_depth if bit_depth is None else bit_depth,
            )
        except ConfigError as exc:
            return {"status": "error", "error": "invalid_format", "message": str(exc)}

        changing_rate = sample_rate in SAMPLE_RATES and sample_rate != self.config.sample_rate
        changing_stream = (
            changing_rate
            or (block_size in BLOCK_SIZES and block_size != self.config.block_size)
            or ("input_device" in fields_set and requested_input != self.config.input_device)
            or ("output_device" in fields_set and requested_output != self.config.output_device)
        )
        if changing_stream and self._capture_active():
            return {"status": "error", "error": "busy", "message": "finish recording before changing audio devices, rate or block size"}
        if changing_rate and (any(not layer.is_empty for layer in self.layers.layers) or self.history.held_bytes()):
            return {"status": "error", "error": "rate_in_use",
                    "message": "audio or undo history uses this rate — save and start a fresh session to change it"}
        previous = {key: getattr(self.config, key) for key in (
            "input_device", "output_device", "block_size", "sample_rate", "bit_depth", "rec_format"
        )}
        previous_names = self._device_names.copy()

        if "input_device" in fields_set and requested_input != self.config.input_device:
            if not _device_supports(requested_input, "max_input_channels"):
                return {"status": "error", "error": "invalid_input_device", "message": "selected input has no input channels"}
        if "output_device" in fields_set and requested_output != self.config.output_device:
            if not _device_supports(requested_output, "max_output_channels"):
                return {"status": "error", "error": "invalid_output_device", "message": "selected output has no output channels"}

        if changing_rate:
            self._set_rate(sample_rate)
            changes.append(f"sample rate → {sample_rate} Hz")
            restart = True
        if block_size in BLOCK_SIZES and block_size != self.config.block_size:
            self.config.block_size = block_size
            changes.append(f"block size → {block_size}")
            restart = True
        if "input_device" in fields_set and requested_input != self.config.input_device:
            self.config.input_device = requested_input
            self._device_names["input"] = _device_name(requested_input)
            changes.append(f"input device → {_device_label(requested_input)}")
            restart = True
        if "output_device" in fields_set and requested_output != self.config.output_device:
            self.config.output_device = requested_output
            self._device_names["output"] = _device_name(requested_output)
            changes.append(f"output device → {_device_label(requested_output)}")
            restart = True
        if bit_depth in BIT_DEPTHS and bit_depth != self.config.bit_depth:
            self.config.bit_depth = bit_depth
            changes.append(f"bit depth → {bit_depth}-bit")
        if rec_format in FORMATS and rec_format != self.config.rec_format:
            self.config.rec_format = rec_format
            changes.append(f"format → {rec_format}")

        if restart:
            try:
                changes.append(self.restart_audio_engine())
                if not self.engine.is_running():
                    raise RuntimeError("audio engine unavailable")
            except Exception:
                logger.exception("audio settings failed, restoring previous settings")
                for key, value in previous.items():
                    setattr(self.config, key, value)
                self._device_names = previous_names
                self._set_rate(previous["sample_rate"])
                try:
                    self.restart_audio_engine()
                except Exception:
                    logger.exception("could not reopen the previous audio device")
                return {"status": "error", "error": "restart_failed",
                        "message": "audio restart failed — previous settings restored",
                        "audio_running": self.engine.is_running()}
        message = "settings: " + ", ".join(changes) if changes else "no changes"
        if changes:
            self.append_log(message)
        return {"status": "ok", "message": message, "changes": changes}

    def _set_rate(self, rate: int) -> None:
        self.config.sample_rate = self.session.sample_rate = self.layers.sample_rate = rate
        for layer in self.layers.layers:
            layer.sample_rate = rate
            layer.take_version += 1

    # ── generation ──

    def generate_from(
        self,
        target: int | str = "selected",
        route: str = "hybrid",
        engine: str = "auto",
        duration: float | None = None,
        provider: str = "",
        intent: str = "auto",
    ) -> dict[str, Any]:
        action = GenerateFromAction(
            target=target, route=route, engine=engine, duration=duration, provider=provider, intent=intent,
        )
        message = self.router.route(action, raw_text=f"api:generate-from {route}->{engine}")
        return message.payload()

    def generate(
        self, prompt: str, *, duration: float = 8.0, provider: str = "auto", model: str = "auto",
        target_layer: int | str | None = "first_empty", tags=(), assign: bool = True,
        require_layer: bool = False, wait: bool = True, request_id: str = "",
    ) -> dict[str, Any]:
        """All callers use the same admission path, including library-only renders."""
        duration = self.config.validate_duration(duration, kind="generated")
        target = target_layer if assign else None
        jobs = self.router.jobs
        job = jobs.admit(description=prompt, provider=provider, target=target, required=require_layer,
                         payload=["text", prompt, duration, provider, model, target, tags, require_layer],
                         key=request_id)
        reply = jobs.start(job, lambda j: self.router.render_generation(
            j, model or "auto", prompt, duration, provider=provider, tags=tags,
        ), message="generation queued", wait=wait)
        return reply.payload() if isinstance(reply, ActionResult) else reply

    def stable_audio_modes(self) -> dict[str, Any]:
        return {
            "modes": [dict(mode) for mode in stable_audio.MODES],
            "providers": stable_audio.capabilities(self.config.max_generated_seconds, api_url=self.config.stable_audio_api_url),
            "default_model": stable_audio.select_engine(
                self.engine_registry, "auto", "auto", available=self._available_engines,
            ),
            "available_engines": [
                spec.id
                for spec in self.engine_registry.list_engines()
                if "stable-audio-3" in spec.id or spec.id.startswith("stability-stable-audio")
            ],
        }

    def _validate_init_audio_path(self, raw_path: str) -> Path:
        """Confine init_audio_path to session_dir, library root, export_dir, or temp."""
        from oram_library.library import default_library_root

        resolved = Path(raw_path).expanduser().resolve()
        roots = [
            Path(self.config.session_dir).expanduser().resolve(),
            (self._library.root if self._library is not None else default_library_root()).expanduser().resolve(),
            self.export_dir.expanduser().resolve(),
            Path(tempfile.gettempdir()).resolve(),
        ]
        if not any(resolved.is_relative_to(root) for root in roots):
            raise PermissionError("init_audio_path is outside allowed directories")
        return resolved

    def stable_audio_render(
        self,
        req: stable_audio.StableAudioRenderRequest,
        *,
        plugin_owned: bool = False,
        require_layer: bool = False,
        wait: bool = True,
        request_id: str = "",
    ) -> dict[str, Any]:
        engine = stable_audio.select_engine(self.engine_registry, req.model, req.provider, available=self._available_engines)
        try:
            stable_audio.validate_controls(req, engine, self.config.max_generated_seconds,
                                           api_url=self.config.stable_audio_api_url)
        except ValueError as exc:
            return ActionResult.reject(str(exc), "invalid_request").payload()
        if req.init_audio_path:
            try:
                self._validate_init_audio_path(req.init_audio_path)
            except PermissionError as exc:
                return ActionResult.reject(str(exc), "forbidden").payload()
        provider = stable_audio.provider_for_engine(engine, req.provider)
        jobs = self.router.jobs
        with self.mutate_lock:
            try:
                source = self._stable_audio_source(req)
            except ValueError as exc:
                return ActionResult.reject(str(exc), "invalid_request").payload()
            if source is not None:
                if source.state == LayerState.RECORDING:
                    return ActionResult.reject("source is recording", "busy").payload()
                source = copy_layer(source)
            duration = self.config.validate_duration(req.duration, kind="generated")
            params = stable_audio.engine_params(req, source_layer=source, duration=duration)
            if source is not None:
                try:
                    duration = _edit_duration(req.mode, duration, params["inpaint_ranges"], source.length_samples,
                                              source.sample_rate, self.config.max_generated_seconds)
                except _EditLimitError as exc:
                    return ActionResult.reject(str(exc), "duration_exceeded").payload()
                except ValueError as exc:
                    return ActionResult.reject(str(exc), "invalid_request").payload()
            target = req.target_layer if req.assign_layer and not plugin_owned else None
            if target == "source" and source is None:
                return ActionResult.reject("no source layer to replace", "invalid_request").payload()
            job = jobs.admit(description=req.prompt, provider=provider, target=target, source=source,
                             required=require_layer, payload=["stable", req.model_dump(), plugin_owned, require_layer],
                             key=request_id)

        render_source = source

        def prepare_input(job):
            # Decode a caller-owned file once, outside the control lock but
            # within the admission limit. It may disappear after the receipt.
            from types import SimpleNamespace

            from oram.audio.importer import MAX_UPLOAD_BYTES

            nonlocal render_source, duration
            raw_init = params.pop("init_audio_path")
            try:
                path = self._validate_init_audio_path(raw_init)
            except PermissionError as exc:
                raise ValueError(str(exc)) from exc
            if not path.is_file():
                raise ValueError("audio file not found")
            with path.open("rb") as file:
                data = file.read(MAX_UPLOAD_BYTES + 1)
            audio, rate = decode_audio_bytes(data, target_sample_rate=job.rate,
                                             normalize_peak=req.mode not in {"continue", "inpaint"})
            audio.flags.writeable = False
            render_source = SimpleNamespace(id=job.id, buffer=audio, sample_rate=rate)
            params["source_duration"] = len(audio) / rate
            duration = _edit_duration(req.mode, duration, params["inpaint_ranges"], len(audio),
                                      rate, self.config.max_generated_seconds)

        reply = jobs.start(job, lambda j: self.router.render_generation(
            j, engine, req.prompt, duration, source=render_source, parent=source, intent=stable_audio.intent_for_mode(req.mode),
            provider=provider, params=params, tags=stable_audio.library_tags(req), label=f"stable audio {req.mode}",
            one_shot=bool(source and source.one_shot),
        ), message=f"Stable Audio {req.mode} queued", wait=wait, prepare=prepare_input if req.init_audio_path else None)
        return reply.payload() if isinstance(reply, ActionResult) else reply

    def _stable_audio_source(self, req: stable_audio.StableAudioRenderRequest):
        if req.init_audio_path:
            return None
        if req.mode in {"generate", "lora_mixer"} and req.source_layer is None:
            return None
        layer = self.layers.get_layer(req.source_layer if req.source_layer is not None else "selected")
        if layer.is_empty:
            raise ValueError(f"source layer {layer.slot + 1} is empty")
        return layer


def _query_devices() -> list:
    import sounddevice as sd

    return list(sd.query_devices())


def _device_name(device_id: int | None) -> str | None:
    if device_id is None or device_id < 0:
        return None
    try:
        return str(_query_devices()[device_id]["name"])
    except Exception:
        return None


def _device_label(device_id: int | None) -> str:
    if device_id is None:
        return "system default"
    try:
        import sounddevice as sd

        return f"{device_id} ({sd.query_devices(device_id)['name']})"
    except Exception:
        return str(device_id)


def _device_supports(device_id: int | None, channel_key: str) -> bool:
    if device_id is None:
        return True
    try:
        import sounddevice as sd
    except Exception:
        # no PortAudio here: let the engine restart report the problem
        return True
    try:
        return int(sd.query_devices(device_id)[channel_key]) > 0
    except Exception:
        return False  # no such device
