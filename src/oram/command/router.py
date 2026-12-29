"""oram.command.router — action dispatcher to engine and workers.

oram v2: adds listening routes, engine gateway, derivation, and layer modes.
validates actions, logs them, and routes to the appropriate handler.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from oram.audio.layer import copy_layer
from oram.audio.transport import marker_frame, playback_transport
from oram.command.jobs import GenerationJobs
from oram.command.result import ActionResult, Outcome
from oram.command.schemas import (
    AnalyzeMixAction,
    ApplyEffectAction,
    ClearLayerAction,
    ExportMixAction,
    ForkLayerAction,
    GenerateFromAction,
    GenerateLayerAction,
    KillAudioAction,
    ListenAction,
    ListenAgainAction,
    MuteLayerAction,
    NameSessionAction,
    OpenSessionAction,
    OramAction,
    OverdubAction,
    QuitAction,
    RecordAction,
    RedoAction,
    RegenerateAction,
    RemoveEffectAction,
    ReplaceLayerAction,
    RetriggerAction,
    SaveSessionAction,
    SelectLayerAction,
    SetLayerModeAction,
    SetLoopRegionAction,
    SetModeAction,
    SetPanAction,
    SetVolumeAction,
    SoloLayerAction,
    StopRecordingAction,
    UndoAction,
    UnknownAction,
)
from oram.types import CommandLogEntry, Layer, LayerMode, LayerState, Mode
from oram_security import redact_mapping, redact_text

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from oram.audio.engine import MockAudioEngine
    from oram.audio.layer import LayerManager
    from oram.engines.registry import EngineRegistry
    from oram.engines.router import EngineRouter
    from oram.gateway.usage import UsageTracker
    from oram.types import OramSession


class ActionRouter:
    """routes validated actions to the engine and workers."""

    def __init__(
        self,
        session: OramSession,
        layer_manager: LayerManager,
        engine: MockAudioEngine,
        generator=None,
        analyzer=None,
        gateway=None,
        engine_registry: EngineRegistry | None = None,
        engine_router: EngineRouter | None = None,
        usage_tracker: UsageTracker | None = None,
        llm_adapter=None,
        config=None,
        session_dir: Path | str | None = None,
        on_status=None,
        on_before_layer_mutation=None,
        history=None,
        on_generated_audio=None,
    ):
        self.session = session
        self.layers = layer_manager
        self.engine = engine
        self.generator = generator
        self.analyzer = analyzer
        self.gateway = gateway  # legacy dict of ElevenLabs adapters (backward compat)
        self.engine_registry = engine_registry
        self.engine_router = engine_router
        self.usage_tracker = usage_tracker
        self.llm_adapter = llm_adapter
        self.config = config
        self.session_dir = Path(session_dir) if session_dir is not None else Path("./oram_sessions")
        self._pending_clear_target: tuple[int, int, int] | None = None
        self._pending_clear_ts: float = 0.0  # monotonic timestamp
        self._on_status = on_status or (lambda msg: None)
        self._on_before_layer_mutation = on_before_layer_mutation
        if history is None:
            from oram.service.history import SessionHistory
            history = SessionHistory(session, layer_manager)
        self.history = history
        self._save_lock = threading.Lock()
        # Save all returned clips before attempting layer placement.
        self._on_generated_audio = on_generated_audio
        self._quit_requested = False
        self._audio_kill_epoch = 0
        self.jobs = GenerationJobs(self)
        from concurrent.futures import ThreadPoolExecutor

        self._dsp_workers = [ThreadPoolExecutor(max_workers=1, thread_name_prefix="oram-fx")
                             for _ in self.layers.layers]
        self._dsp_slots = threading.BoundedSemaphore(32)
        self._dsp_tails = [None] * len(self.layers.layers)
        # generation and listening run on their own threads; cap how many at once
        self._background_slots = threading.BoundedSemaphore(self.MAX_BACKGROUND_JOBS)
        # v2: store last listening report per layer
        self._listening_reports: dict[str, object] = {}
        # last generation action for `regenerate`
        self._last_generate: GenerateLayerAction | None = None

    MAX_BACKGROUND_JOBS = 4
    _BUSY = "busy: {n} generations or listens are already running — wait for one to finish"

    def _reserve_background(self) -> bool:
        return self._background_slots.acquire(blocking=False)

    def _run_reserved(self, target, *args) -> None:
        """Run ``target`` on a daemon thread holding a slot taken by _reserve_background."""

        def run():
            try:
                target(*args)
            finally:
                self._background_slots.release()

        try:
            threading.Thread(target=run, daemon=True, name="oram-job").start()
        except RuntimeError:
            self._background_slots.release()
            raise

    @property
    def quit_requested(self) -> bool:
        return self._quit_requested

    def emit_status(self, message: str) -> None:
        """publish a status message without routing an action."""
        self._on_status(message)

    @property
    def audio_kill_epoch(self) -> int:
        """monotonic token used to discard audio created after a kill request."""
        return self._audio_kill_epoch

    def is_audio_epoch_current(self, epoch: int) -> bool:
        return epoch == self._audio_kill_epoch

    def kill_all_audio(self) -> list[str]:
        """hard-silence ORAM without clearing layer buffers."""
        with self.layers.edit_lock:
            self._audio_kill_epoch += 1
            self.jobs.detach()
        results: list[str] = []

        was_recording = bool(getattr(self.engine, "is_recording", False))
        was_capturing = bool(getattr(self.engine, "is_command_capturing", False))
        if hasattr(self.engine, "stop_all_audio"):
            self.engine.stop_all_audio()
        else:
            if was_recording and hasattr(self.engine, "stop_recording"):
                self.engine.stop_recording()
            if was_capturing and hasattr(self.engine, "stop_command_capture"):
                self.engine.stop_command_capture()

        if was_recording:
            results.append("stopped recording")
        if was_capturing:
            results.append("stopped command capture")

        results.extend(self.layers.silence_all())
        self.session.listening = False
        self.session.mode = Mode.RECORD
        return results

    def route(self, action: OramAction, raw_text: str | None = None, *, source=None) -> ActionResult:
        try:
            reply = self._handle_generate_from(action, source=source) if source is not None else self._dispatch(action)
            if not isinstance(reply, ActionResult):
                reply = ActionResult(reply)
            result = ActionResult(
                redact_text(str(reply)),
                reply.outcome,
                error=reply.error,
                changed=reply.changed,
                job_id=reply.job_id,
                target=reply.target,
                source=reply.source,
                state=reply.job_state,
                description=redact_text(reply.description),
            )
        except Exception as exc:
            result = ActionResult.reject(redact_text(f"error: {exc}"))

        entry = CommandLogEntry(
            timestamp=datetime.now(timezone.utc),
            raw_text=redact_text(raw_text),
            action_json=redact_mapping(action.model_dump()),
            status=result.status,
            message=str(result),
        )
        with self.layers.edit_lock:
            self.session.commands.append(entry)
        self._on_status(str(result))
        return result

    def _dispatch(self, action: OramAction) -> str:
        """dispatch to specific handler."""
        handlers = {
            RecordAction: self._handle_record,
            StopRecordingAction: lambda a: self._handle_stop_recording(),
            RetriggerAction: self._handle_retrigger,
            KillAudioAction: lambda a: self._handle_kill_audio(),
            OverdubAction: self._handle_overdub,
            SelectLayerAction: self._handle_select,
            MuteLayerAction: self._handle_mute,
            SoloLayerAction: self._handle_solo,
            ClearLayerAction: self._handle_clear,
            SetVolumeAction: self._handle_set_volume,
            SetPanAction: self._handle_set_pan,
            ApplyEffectAction: self._handle_apply_effect,
            RemoveEffectAction: self._handle_remove_effect,
            UndoAction: self._handle_history_unavailable,
            RedoAction: self._handle_history_unavailable,
            GenerateLayerAction: self._handle_generate,
            RegenerateAction: lambda a: self._handle_regenerate(a.provider),
            NameSessionAction: self._handle_name_session,
            OpenSessionAction: self._handle_open_session,
            # v2 actions
            ListenAction: self._handle_listen,
            GenerateFromAction: self._handle_generate_from,
            ReplaceLayerAction: self._handle_replace,
            ForkLayerAction: self._handle_fork,
            ListenAgainAction: self._handle_listen_again,
            SetLayerModeAction: self._handle_set_layer_mode,
            SetLoopRegionAction: self._handle_set_loop_region,
            # shared
            AnalyzeMixAction: self._handle_analyze,
            SaveSessionAction: lambda a: self._handle_save(),
            ExportMixAction: lambda a: self._handle_export(),
            SetModeAction: self._handle_set_mode,
            QuitAction: lambda a: self._handle_quit(),
            UnknownAction: lambda a: ActionResult.reject(f'unknown command: "{a.raw_text or a.reason}"'),
        }

        handler = handlers.get(type(action))
        if handler:
            return handler(action)
        return ActionResult.reject("unhandled action")

    # --- transport ---

    def _handle_record(self, action: RecordAction) -> str:
        if self.engine.is_recording:
            return ActionResult.reject("busy: a take is already recording", "busy")
        duration = self._duration_from_action(action.duration, action.bars)
        if action.bars is not None and duration is None:
            return ActionResult.reject("cannot record bars without bpm")

        target = self._target_for_recording(action.target)
        if action.target != "selected" and target is None:
            return ActionResult.reject(f"invalid layer target: {action.target}")
        self.engine.start_recording(
            target=target,
            duration_seconds=duration,
            overdub=action.overdub,
        )
        if target is not None:
            self.layers.select(target)
        self.session.selected_layer = self.layers.selected
        self.session.mode = Mode.RECORD
        dur = f" for {duration:.1f}s" if duration else ""
        return ActionResult(f"recording layer {self.layers.selected + 1}{dur}", Outcome.QUEUED)

    def _handle_stop_recording(self) -> str:
        captured = self.engine.stop_recording()
        self.session.mode = Mode.RECORD  # stay in recorder mode
        # The engine computed the waveform for the recorded slot during
        # publication. Selection may have moved to another layer since Start.
        if captured is None:
            return ActionResult("recording stopped (no audio captured)", Outcome.UNCHANGED)
        return ActionResult("recording stopped", changed=self.history.last_changed if self.history else ())

    def _handle_kill_audio(self) -> str:
        results = self.layers.silence_all()
        try:
            if self.engine.is_recording:
                # Commit the captured prefix silently. Emergency silence must
                # never schedule an automatic render, even with Auto Listen on.
                self.engine.stop_recording(silent=True)
                results.append("stopped recording")
        finally:
            results.extend(self.kill_all_audio())
        return "killed all audio" if results else "audio already silent"

    def _handle_overdub(self, action: OverdubAction) -> str:
        if self.engine.is_recording:
            return ActionResult.reject("busy: a take is already recording", "busy")
        duration = self._duration_from_action(action.duration, action.bars)
        if action.bars is not None and duration is None:
            return ActionResult.reject("cannot overdub bars without bpm")
        target = self._target_for_recording(action.target)
        if action.target != "selected" and target is None:
            return ActionResult.reject(f"invalid layer target: {action.target}")
        self.engine.start_recording(
            target=target,
            duration_seconds=duration,
            overdub=True,
        )
        if target is not None:
            self.layers.select(target)
        self.session.selected_layer = self.layers.selected
        self.session.mode = Mode.RECORD
        return ActionResult(f"overdubbing layer {self.layers.selected + 1}", Outcome.QUEUED)

    # --- selection / mute / solo / clear ---

    def _handle_retrigger(self, action: RetriggerAction) -> str:
        layer = self.layers.get_layer(action.target)
        with layer._buf_lock:
            if layer.is_empty or layer.state == LayerState.RECORDING:
                return ActionResult.reject("retrigger needs a finished take")
            if layer._ended:
                # Changes made while a hit was silent have no outgoing sound to ramp from.
                layer._gain = None
            layer.playhead = playback_transport(layer).start
            layer._phase = float(layer.playhead)
            layer._ended = False
            layer._clock = layer._swap_fade = None
        return f"retriggered layer {layer.slot + 1}"

    def _handle_select(self, action: SelectLayerAction) -> str:
        self.layers.select(action.target)
        self.session.selected_layer = self.layers.selected
        return f"selected layer {action.target}"

    def _handle_mute(self, action: MuteLayerAction) -> str:
        if action.target == "all":
            targets = [l for l in self.layers.layers if not l.is_empty]
            if not targets:
                return ActionResult.reject("no active layers")
            for layer in targets:
                desired = action.state if action.state is not None else not layer.muted
                if layer.muted != desired:
                    self.layers.mute(layer)
            state = "muted" if (action.state if action.state is not None else True) else "unmuted"
            return f"all layers {state}"

        layer = self.layers.get_layer(action.target)
        if layer.is_empty and layer.state != LayerState.RECORDING:
            return ActionResult.reject(f"layer {layer.slot + 1} is empty")
        if action.state is None or layer.muted != action.state:
            self.layers.mute(layer)
        state = "muted" if layer.muted else "unmuted"
        return f"layer {layer.slot + 1} {state}"

    def _handle_solo(self, action: SoloLayerAction) -> str:
        layer = self.layers.get_layer(action.target)
        if layer.is_empty:
            return ActionResult.reject(f"layer {layer.slot + 1} is empty")
        self.layers.solo(layer)
        state = "solo" if layer.solo else "unsolo"
        return f"layer {layer.slot + 1} {state}"

    def _handle_clear(self, action: ClearLayerAction) -> str:
        layer = self.layers.get_layer(action.target)
        if layer.is_empty:
            return ActionResult.reject(f"layer {layer.slot + 1} is empty")
        pending_target = (layer.slot, layer.take_version, layer.waveform_revision)
        now = time.monotonic()
        # expire stale confirmations after 5 seconds
        if (
            not action.confirmed
            and (
                self._pending_clear_target != pending_target
                or (now - self._pending_clear_ts) > 5.0
            )
        ):
            self._pending_clear_target = pending_target
            self._pending_clear_ts = now
            return ActionResult(f"confirm clear layer {layer.slot + 1} by repeating clear", Outcome.CONFIRM)
        self._pending_clear_target = None
        self._pending_clear_ts = 0.0
        self.layers.clear(layer)
        return f"layer {layer.slot + 1} cleared"

    # --- mix ---

    def _handle_set_volume(self, action: SetVolumeAction) -> str:
        def _resolve(current: float) -> float:
            if action.volume is not None:
                return action.volume
            return max(0.0, min(2.0, current + (action.delta or 0.0)))

        if action.target == "all":
            for layer in self.layers.layers:
                if not layer.is_empty:
                    layer.volume = _resolve(layer.volume)
            if action.volume is not None:
                return f"all layer volumes: {action.volume:.2f}"
            direction = "softer" if (action.delta or 0.0) < 0 else "louder"
            return f"all layers {direction}"
        layer = self.layers.get_layer(action.target)
        layer.volume = _resolve(layer.volume)
        return f"layer {layer.slot + 1} volume: {layer.volume:.2f}"

    def _handle_set_pan(self, action: SetPanAction) -> str:
        if action.target == "all":
            for layer in self.layers.layers:
                if not layer.is_empty:
                    layer.pan = action.pan
            return f"all layer pans: {action.pan:.2f}"
        layer = self.layers.get_layer(action.target)
        layer.pan = action.pan
        return f"layer {layer.slot + 1} pan: {action.pan:.2f}"

    # --- effects ---

    def _handle_apply_effect(self, action: ApplyEffectAction) -> ActionResult:
        with self.layers.edit_lock:
            targets = ([layer for layer in self.layers.layers if not layer.is_empty]
                       if action.target == "all" else [self.layers.get_layer(action.target)])
            if not targets or any(layer.is_empty for layer in targets):
                return ActionResult.reject("no active layers" if not targets else f"layer {targets[0].slot + 1} is empty")
            if any(layer.state == LayerState.RECORDING for layer in targets):
                return ActionResult.reject("busy: this layer is recording", "busy")
            if not self._dsp_slots.acquire(blocking=False):
                return ActionResult.reject("effect queue is full", "busy")
            try:
                jobs = [(layer, layer._effect_epoch) for layer in targets]
                # Multi-layer effects must follow previous jobs on *every*
                # target and precede subsequent jobs on any of them.
                previous = {self._dsp_tails[layer.slot] for layer in targets}
                future = self._dsp_workers[targets[0].slot].submit(self._run_effect, jobs, action, previous)
                for layer in targets:
                    self._dsp_tails[layer.slot] = future
                future.add_done_callback(lambda _: self._dsp_slots.release())
            except Exception:
                self._dsp_slots.release()
                raise
        return ActionResult(f"applying {action.effect} to {action.target}", Outcome.QUEUED)

    def _apply_dsp(self, layer, action: ApplyEffectAction, take_version=None):
        return self._apply_dsp_locked(layer, action, take_version)

    def _apply_dsp_locked(self, layer, action: ApplyEffectAction, take_version=None):
        with self.layers.edit_lock:
            if take_version is not None and take_version != layer.take_version:
                return ActionResult("discarded effect because the take changed", Outcome.CANCELLED)
            jobs = [(layer, layer._effect_epoch)]
        return self._run_effect(jobs, action)

    def _run_effect(self, jobs, action: ApplyEffectAction, previous=()) -> ActionResult:
        """Compute from immutable inputs. Publish all targets as one edit."""
        try:
            for predecessor in previous:
                if predecessor is not None:
                    predecessor.result()
            result = self._commit_effect(jobs, action)
        except Exception as exc:
            logger.warning("dsp error", exc_info=True)
            result = ActionResult.reject(redact_text(f"dsp error: {exc}"))
        self._on_status(str(result))
        return result

    def _commit_effect(self, jobs, action):
        cancelled = ActionResult("discarded effect because the take changed", Outcome.CANCELLED)
        with self.layers.edit_lock:
            if any(layer.state == LayerState.RECORDING or layer._effect_epoch != epoch for layer, epoch in jobs):
                return cancelled
            sources = [(layer, layer.take_version, layer.buffer, layer.sample_rate, layer.one_shot) for layer, _ in jobs]
        if action.parameters.wet == 0 and action.effect in {
            "delay", "reverb", "chorus", "flanger", "phaser", "distortion", "bitcrush", "granular",
        }:
            # A fully dry pass must not repair seams, change levels or consume undo.
            return ActionResult(f"{action.effect} unchanged", Outcome.UNCHANGED)
        speed = action.effect == "speed"
        rendered = [] if speed else [
            self._render_effect(buf, rate, action, layer.slot, hit) for layer, _, buf, rate, hit in sources
        ]
        prepared = [
            self.layers.prepare_effect_sampler(sources[i][0], audio)
            for i, (audio, _) in enumerate(rendered)
        ]
        with self.layers.edit_lock:
            if any(layer.state == LayerState.RECORDING or layer.take_version != version
                   or layer._effect_epoch != epoch or layer.one_shot != hit
                   for (layer, version, _, _, hit), (_, epoch) in zip(sources, jobs, strict=True)):
                return cancelled
            slots = [layer.slot for layer, _ in jobs]
            with self.history.step(action.effect, slots=slots, effect=action.effect) as step:
                for i, (layer, _, source, _, hit) in enumerate(sources):
                    if speed:
                        self._apply_playback_speed(layer, action.parameters.speed or 1.0)
                    else:
                        audio, updates = rendered[i]
                        self.layers.swap_buffer(
                            layer, audio, source_length=len(source), crossfade_ms=8.0, prepared=prepared[i],
                            appended_tail=hit and action.effect in {"delay", "reverb", "spatial_far"},
                            metadata_update=lambda target, changes=updates: self._commit_dsp_metadata(
                                target, action.effect, changes
                            ),
                        )
        if not step.changed:
            return ActionResult(f"{action.effect} unchanged", Outcome.UNCHANGED)
        return ActionResult(f"applied {action.effect} to {action.target}", changed=step.changed)

    def _render_effect(self, buf, sr, action, slot, one_shot):
        from oram.dsp.bitcrush import bitcrush
        from oram.dsp.chorus import chorus
        from oram.dsp.delay import delay
        from oram.dsp.distortion import distortion
        from oram.dsp.fades import fade_in, fade_out, trim_end, trim_start
        from oram.dsp.filter import bandpass, highpass, lowpass
        from oram.dsp.flanger import flanger
        from oram.dsp.granular import granular, stretch_breathe
        from oram.dsp.normalize import normalize
        from oram.dsp.phaser import phaser
        from oram.dsp.pitch import pitch_shift
        from oram.dsp.reverb import reverb, spatial_far
        from oram.dsp.reverse import reverse
        from oram.dsp.safety import prepare_dsp_output
        from oram.dsp.spatial import spatial_near, spatial_wide
        from oram.dsp.stutter import stutter

        params = action.parameters
        tail = "extend" if one_shot else "wrap"
        metadata_updates: list[tuple[str, object]] = []

        if action.effect == "reverse":
            buf = reverse(buf)
        elif action.effect == "pitch":
            semitones = params.semitones or 0.0
            buf = pitch_shift(buf, semitones, sr)
            metadata_updates.append(("pitch", semitones))
        elif action.effect == "lowpass":
            cutoff = params.cutoff_hz or 2000.0
            buf = lowpass(buf, cutoff, sr, q=params.q, loop=not one_shot)
            metadata_updates.extend([("filter_type", "lowpass"), ("filter_cutoff_hz", cutoff)])
        elif action.effect == "highpass":
            cutoff = params.cutoff_hz or 4000.0
            buf = highpass(buf, cutoff, sr, q=params.q, loop=not one_shot)
            metadata_updates.extend([("filter_type", "highpass"), ("filter_cutoff_hz", cutoff)])
        elif action.effect == "bandpass":
            cutoff = params.cutoff_hz or 800.0
            buf = bandpass(buf, center_hz=cutoff, q=params.q or 1.2, sample_rate=sr, loop=not one_shot)
            metadata_updates.extend([("filter_type", "bandpass"), ("filter_cutoff_hz", cutoff)])
        elif action.effect == "reverb":
            wet = params.wet if params.wet is not None else 0.4
            decay = params.decay or "medium"
            width = params.width if params.width is not None else (0.3 if params.narrow else 1.0)
            buf = reverb(buf, wet=wet, decay=decay, sample_rate=sr, width=width, tail=tail)
            metadata_updates.append(("reverb_amount", wet))
        elif action.effect == "delay":
            buf = delay(
                buf,
                time_ms=params.time_ms or 350.0,
                feedback=params.feedback if params.feedback is not None else 0.45,
                wet=params.wet if params.wet is not None else 0.35,
                pingpong=bool(params.pingpong),
                sample_rate=sr,
                tail=tail,
            )
        elif action.effect == "chorus":
            buf = chorus(
                buf,
                rate_hz=params.rate_hz or 0.6,
                depth_ms=(params.depth * 12.0) if params.depth is not None else 6.0,
                wet=params.wet if params.wet is not None else 0.5,
                sample_rate=sr,
                loop=not one_shot,
            )
        elif action.effect == "flanger":
            buf = flanger(
                buf,
                rate_hz=params.rate_hz or 0.3,
                depth=params.depth if params.depth is not None else 0.7,
                wet=params.wet if params.wet is not None else 0.5,
                sample_rate=sr,
                loop=not one_shot,
            )
        elif action.effect == "phaser":
            buf = phaser(
                buf,
                rate_hz=params.rate_hz or 0.4,
                depth=params.depth if params.depth is not None else 0.8,
                wet=params.wet if params.wet is not None else 0.5,
                sample_rate=sr,
            )
        elif action.effect == "distortion":
            buf = distortion(
                buf,
                drive=params.drive or 4.0,
                character=params.character or "soft",
                tone_hz=params.tone_hz,
                wet=params.wet if params.wet is not None else 1.0,
                sample_rate=sr,
                loop=not one_shot,
            )
        elif action.effect == "bitcrush":
            buf = bitcrush(
                buf,
                bits=params.bits or 8,
                downsample=params.downsample or 4,
                wet=params.wet if params.wet is not None else 1.0,
                sample_rate=sr,
            )
        elif action.effect == "stutter":
            buf = stutter(
                buf,
                slice_ms=params.slice_ms,
                repeats=params.repeats or 4,
                prob=params.prob if params.prob is not None else 0.5,
                sample_rate=sr,
            )
        elif action.effect == "normalize":
            buf = normalize(buf, target_db=params.target_db if params.target_db is not None else -1.0)
        elif action.effect == "granular":
            density = params.density if params.density is not None else 0.3
            grain_ms = params.grain_size_ms or 120.0
            jitter = params.jitter if params.jitter is not None else 0.15
            buf = granular(buf, density=density, grain_size_ms=grain_ms,
                           jitter=jitter, sample_rate=sr, wet=params.wet if params.wet is not None else 0.6)
            metadata_updates.extend([
                ("grain_density", density),
                ("grain_size_ms", grain_ms),
                ("grain_jitter", jitter),
            ])
        elif action.effect == "fade_in":
            secs = params.fade_seconds if params.fade_seconds is not None else 1.0
            buf = fade_in(buf, duration_seconds=secs, sample_rate=sr)
        elif action.effect == "fade_out":
            secs = params.fade_seconds if params.fade_seconds is not None else 1.0
            buf = fade_out(buf, duration_seconds=secs, sample_rate=sr)
        elif action.effect == "trim_start":
            buf = trim_start(buf)
        elif action.effect == "trim_end":
            buf = trim_end(buf)
        elif action.effect == "spatial_near":
            buf = spatial_near(buf, sr)
        elif action.effect == "spatial_far":
            buf = spatial_far(buf, sr, tail=tail)
        elif action.effect == "spatial_wide":
            buf = spatial_wide(
                buf,
                sr,
                width=params.width if params.width is not None else 1.5,
                loop=not one_shot,
            )
        elif action.effect == "stretch_breathe":
            buf = stretch_breathe(buf, sr, tail=tail)
        else:
            raise ValueError(f"effect {action.effect} has no implementation")
        blend = not one_shot and action.effect not in {"fade_in", "fade_out"}
        buf = prepare_dsp_output(buf, sample_rate=sr, fade_edges=blend)
        if not len(buf):
            raise ValueError(f"{action.effect} returned no audio")
        max_seconds = float(getattr(self.config, "max_loop_seconds", 120.0) or 120.0)
        if sr > 0 and len(buf) > max_seconds * sr:
            raise ValueError(f"{action.effect} would make layer {slot + 1} {len(buf) / sr:.1f}s, "
                             f"longer than the {max_seconds:.0f}s layer limit")
        return buf, metadata_updates

    @staticmethod
    def _apply_playback_speed(layer, speed: float) -> None:
        with layer._buf_lock:
            if layer.is_empty:
                raise ValueError(f"layer {layer.slot + 1} has no audio")
            value = max(0.25, min(4.0, layer.speed * float(speed)))
            if value != layer.speed:
                layer.speed = value
                layer.effects_applied.append("speed")

    @staticmethod
    def _commit_dsp_metadata(layer, effect: str, updates: list[tuple[str, object]]) -> None:
        for name, value in updates:
            if name == "toggle_reverse":
                layer.reverse = not layer.reverse
            elif name == "speed":
                layer.speed *= float(value)
            elif name == "pitch":
                layer.pitch_semitones += float(value)
            else:
                setattr(layer, name, value)
        layer.effects_applied.append(effect)

    @staticmethod
    def _handle_history_unavailable(action) -> str:
        # session history lives in oram.service.OramRuntime, which handles
        # undo/redo before they reach the router
        return ActionResult.reject(f"error: {action.action} is not available without a session history")

    def _handle_remove_effect(self, action: RemoveEffectAction) -> ActionResult:
        with self.layers.edit_lock:
            layer = self.layers.get_layer(action.target)
            if layer.state == LayerState.RECORDING:
                return ActionResult.reject("busy: this layer is recording", "busy")
            last = layer.effects_applied[-1] if layer.effects_applied else None
            if action.effect not in ("last", last):
                return ActionResult.reject(f"can only undo the most recent effect ({last or 'none'}) on layer {layer.slot + 1}")
            if not last or not self.history.remove_effect(layer, last):
                return ActionResult.reject(f"nothing to undo on layer {layer.slot + 1}")
            return ActionResult(f"undid {last} on layer {layer.slot + 1}", changed=self.history.last_changed)

    # --- v2: listening ---

    def _handle_listen(self, action: ListenAction) -> str:
        """listen to a layer through a configured route."""
        layer = self.layers.get_layer(action.target)
        if layer.is_empty:
            return ActionResult.reject(f"layer {layer.slot + 1} is empty — nothing to listen to")

        if not self._reserve_background():
            return ActionResult.reject(self._BUSY.format(n=self.MAX_BACKGROUND_JOBS), "busy")
        self.session.mode = Mode.LISTEN
        self._on_status(f"listening to layer {layer.slot + 1} ({action.route})...")

        self._run_reserved(self._listen_worker, layer, action.route, action.provider)

        return ActionResult(f"listening to layer {layer.slot + 1} via {action.route} route", Outcome.QUEUED)

    def _listen_worker(self, layer, route_name: str, provider: str = "") -> None:
        """run listening analysis in background."""
        try:
            from oram.ears.routes import create_route
            route = create_route(route_name, llm_adapter=None if provider == "local" else self.llm_adapter)
            snapshot = self._snapshot_layer_for_generation(layer)
            report = route.listen(snapshot.buffer, snapshot.sample_rate)
            with self.layers.edit_lock:
                if layer.take_version != snapshot.take_version:
                    return
                self._listening_reports[layer.id] = report

            # format observations
            tech = report.technical
            parts = []
            if tech.texture:
                parts.append(tech.texture)
            if tech.noise_balance:
                parts.append(tech.noise_balance)
            if tech.transient_type:
                parts.append(f"{tech.transient_type} transients")
            if report.descriptive.resembles:
                parts.append(report.descriptive.resembles)
            if report.speculative.imaginary_thing:
                parts.append(report.speculative.imaginary_thing[:60])

            observation = ", ".join(parts) if parts else "analyzing..."
            self._on_status(f"oram hears: {observation}")

        except Exception as e:
            logger.warning("listening error", exc_info=True)
            self._on_status(redact_text(f"listening error: {e}"))

    # --- v2: generate from listening ---

    def generation_targets(self, target, source_layer=None) -> list[tuple[Layer, int]]:
        """Remember eligible takes without holding a control lock during inference."""
        with self.layers.edit_lock:
            if target in ("first_empty", "generated_bed"):
                candidates = [layer for layer in self.layers.layers if layer.is_empty]
            elif target == "source" and source_layer is not None:
                candidates = [self.layers.layers[source_layer.slot]]
            else:
                candidates = [self.layers.get_layer(target)]
            return [(layer, layer.take_version) for layer in candidates if layer.state != LayerState.RECORDING]

    def place_generation(
        self, candidates: list[tuple[Layer, int]], audio: np.ndarray, *, label: str,
        audio_epoch: int, source_take: int | None = None, **metadata,
    ) -> Layer | None:
        """Commit to the first still-eligible slot, with exactly one undo step."""
        with self.layers.edit_lock:
            if not self.is_audio_epoch_current(audio_epoch):
                return None
            if source_take is not None and self.layers.layers[metadata["parent"].slot].take_version != source_take:
                return None
            for layer, version in candidates:
                if layer.state == LayerState.RECORDING or layer.take_version != version:
                    continue
                self._before_layer_mutation(label, layer)
                with self.history.step(label, layer, session_fields=("generated_bed_id",)) as step:
                    assigned = self.layers.assign_generated_buffer(layer, audio, expected_take=version, **metadata)
                    step.keep = assigned is not None
                    if assigned is not None:
                        self.session.generated_bed_id = layer.slot
                        return assigned
            return None

    def on_record_complete(self, layer) -> None:
        if self.session.auto_listen:
            action = GenerateFromAction(target=layer.slot + 1, provider="local")
            self.route(action, raw_text="auto-listen", source=layer)

    def _handle_generate_from(self, action: GenerateFromAction, *, source=None) -> str:
        """listen → compile prompt → generate → create layer."""
        with self.layers.edit_lock:
            live = self.layers.get_layer(action.target)
            if source is not None and source.take_version != live.take_version:
                return ActionResult("source changed before generation", Outcome.CANCELLED)
            layer = source if source is not None else copy_layer(live)
            if layer.is_empty:
                return ActionResult.reject(f"layer {layer.slot + 1} is empty")
            if live.state == LayerState.RECORDING:
                return ActionResult.reject("source is recording", "busy")
            job = self.jobs.admit(description=f"listen via {action.route} from L{layer.slot + 1}",
                                  provider=action.provider, target="first_empty", source=layer,
                                  payload=action.model_dump())
        return self.jobs.start(
            job, lambda j: self._generate_from_worker(j, layer, action),
            message=f"queued from L{layer.slot + 1} ({action.route} → {action.engine})",
            notice=f"listening and generating from layer {layer.slot + 1}...",
        )

    def _generate_from_worker(self, job, source_layer, action):
        route_name, provider = action.route, action.provider
        if job.detached:
            return
        from oram.ears.prompt_compiler import compile_prompt
        from oram.ears.routes import create_route
        from oram.gateway.router import select_engine

        # 1. listen
        source_snapshot = self._snapshot_layer_for_generation(source_layer)
        if self.layers.layers[source_layer.slot].take_version != source_layer.take_version:
            self.jobs.finish(job, "cancelled", "source changed before generation")
            return
        route = create_route(route_name, llm_adapter=None if provider == "local" else self.llm_adapter)
        report = route.listen(source_snapshot.buffer, source_snapshot.sample_rate)
        with self.layers.edit_lock:
            if job.done.is_set() or job.detached:
                return
            if self.layers.layers[source_layer.slot].take_version != source_layer.take_version:
                self.jobs.finish(job, "cancelled", "source changed while listening")
                return
            self._listening_reports[source_layer.id] = report

        # 2. select engine
        analysis_data = {
            "contains_speech": report.technical.contains_speech,
            "contains_voice": report.technical.contains_voice,
            "pitch_confidence": report.technical.pitch_confidence,
            "rhythmic_regularity": report.technical.rhythmic_regularity,
            "is_noisy": report.technical.is_noisy,
            "is_gestural": report.technical.is_gestural,
            "duration": report.technical.duration,
        }
        decision = select_engine(analysis_data, action.engine)
        self._on_status(f"engine: {decision.engine} — {decision.reason}")

        # 3. compile prompt with mix context
        mix_ctx = None
        try:
            from oram.ears.mix_context import build_mix_context
            with self.layers.edit_lock:
                audible = [copy_layer(layer) for layer in self.layers.get_active_layers()
                           if not layer._ended and layer.volume > 0]
            active_layers = [self._snapshot_layer_for_generation(layer) for layer in audible]
            if active_layers:
                mix_ctx = build_mix_context(active_layers, source_snapshot.sample_rate)
        except Exception:  # mix context is optional
            logger.debug("mix context unavailable", exc_info=True)

        duration = self._clamp_duration(action.duration or min(source_snapshot.duration_seconds * 1.2, 30.0),
                                        kind="generated")
        prompt = compile_prompt(report, decision.engine, mix_context=mix_ctx, duration=duration)
        self._on_status(f"prompt: {prompt[:100]}...")
        engine = action.engine if action.engine not in ("auto", "", "sfx", "voice", "music") else decision.engine
        self.render_generation(job, engine, prompt, duration, source=source_snapshot, parent=source_layer,
                               intent=action.intent, provider=provider, route=route_name, label="generate from layer")

    def render_generation(self, job, engine, prompt, duration, *, source=None, parent=None, intent="auto",
                          provider="", route=None, params=None, tags=(), volume=None, label="generate", one_shot=False):
        """One store-before-placement transaction for every generation surface."""
        with self.layers.edit_lock:
            if job.done.is_set() or job.detached:
                self.jobs.finish(job, "cancelled", "session changed before render")
                return
            job.state = "rendering"
            job.model = engine
        info = {"sample_rate": job.rate, "one_shot": one_shot}
        audio = self._call_engine(
            engine, prompt, duration, source, intent=intent, provider=provider, provenance=info,
            parameters=params, allow_mock_fallback=params is None, job=job,
        )
        if audio is None:
            raise RuntimeError("no audio returned")
        with self.layers.edit_lock:
            if job.done.is_set():
                return
            job.state = "saving"
            job.provider = info.get("provider", provider or "auto")
            job.model = info.get("model", engine)
        clips = [audio, *info.get("variations", [])]
        records = []
        requested = (params or {}).get("variation_count", 1)
        if self._on_generated_audio:
            for index, clip in enumerate(clips):
                settings = dict(info.get("effective", {}))
                settings.setdefault("duration", duration)
                settings.setdefault("model", job.model)
                if requested > 1:
                    settings["batch_index"] = index
                    if settings.get("provider") in ("stable_audio_mlx", "mock") and settings.get("seed") is not None:
                        settings["seed"] += index
                extra = {}
                if one_shot:
                    settings["one_shot"] = True
                if info.get("originals"):
                    extra["original"] = info["originals"][index]
                    settings["normalization"] = info["levels"][index]
                record = self._on_generated_audio(
                    clip, prompt, job.provider, job.model, sample_rate=job.rate, tags=tags,
                    session_id=job.session_id, settings=settings, **extra,
                )
                if record:
                    records.append(record.as_dict())
                    with self.layers.edit_lock:
                        job.result.update(sound=records[0], sounds=list(records))
                        if job.done.is_set():
                            # A writer may return after our deadline. Keep its library
                            # entry visible without reviving the timed-out placement.
                            self.jobs.revision += 1
                            job.message = "saved to the library after timeout, placement cancelled"
                            self._on_status(job.message)
        with self.layers.edit_lock:
            assigned = None
            if not job.detached and not job.done.is_set():
                candidates = [(layer, version) for layer, version in job.targets
                              if self.jobs.owners.get(layer.slot, job.id) == job.id]
                assigned = self.place_generation(
                    candidates, audio, label=label, audio_epoch=job.epoch, prompt=prompt,
                    provider=job.provider, engine=info.get("engine", engine), model=job.model,
                    parent=parent, source_take=parent.take_version if parent else None, route=route, volume=volume,
                    one_shot=one_shot, preserve_source=(params or {}).get("stable_audio_mode") in {"inpaint", "continue"},
                )
            slot = assigned.slot + 1 if assigned is not None else None
            message = f"placed on layer {slot}" if slot else "saved to the library"
            if job.model == "local-mock" or job.provider == "mock":
                message += " (procedural mock)"
            if len(clips) != requested:
                message += f" ({len(clips)} of {requested} clips)"
            self.jobs.finish(job, "placed" if slot else "saved_only", message, layer=slot,
                             status="ok" if len(clips) == requested else "partial",
                             requested=requested, returned=len(clips), engine=job.model,
                             mode=(params or {}).get("stable_audio_mode", "generate"))

    def _call_engine(
        self,
        engine: str,
        prompt: str,
        duration: float,
        source_layer=None,
        intent: str = "auto",
        provider: str = "",
        parameters: dict | None = None,
        allow_mock_fallback: bool = True,
        provenance: dict | None = None,
        job=None,
    ) -> np.ndarray | None:
        """Dispatch once. A failed call may already have incurred a charge."""
        target_rate = job.rate if job else self.session.sample_rate
        if provenance is not None:
            provenance["sample_rate"] = target_rate
        generic = engine in ("", "auto", "sfx", "music", "voice")
        backend = getattr(self.config, "generator_backend", "")
        if generic and not provider and backend in ("local", "elevenlabs"):
            provider = backend
        if generic and provider in ("", "auto") and backend == "mock" and allow_mock_fallback:
            engine = "local-mock"
            generic = False

        if generic and provider in ("", "auto") and getattr(self.config, "engine_router_mode", "") == "manual":
            raise ValueError("manual routing requires an explicit provider or engine")
        if self.engine_router is not None:
            try:
                from oram.engines.adapter import GenerationRequest
                from oram.engines.capabilities import EngineProvider, SonicIntent
                from oram.engines.normalizer import AudioNormalizer
                from oram.engines.router import resolve_intent

                engine_aliases = {
                    "stable-audio-2": "stability-stable-audio-25",
                    "stable-audio-2.5": "stability-stable-audio-25",
                    "stable-audio-3": "stability-stable-audio-3",
                    "sa3": "stable-audio-3-local",
                    "local-sa3": "stable-audio-3-local",
                    # "local" means ORAM's local Stable Audio 3 engine (README);
                    # procedural audio must be asked for as "local-mock"/"mock"
                    "local": "stable-audio-3-local",
                    "mock": "local-mock",
                }
                engine_id = engine_aliases.get(engine, engine)
                # resolve intent
                if intent != "auto" and intent != "":
                    sonic_intent = resolve_intent(intent)
                elif engine not in ("auto", ""):
                    sonic_intent = resolve_intent(engine)
                else:
                    sonic_intent = SonicIntent.SOUND_EFFECT

                provider_enum = EngineProvider(provider) if provider not in ("", "auto") else None

                source_audio = None
                source_sample_rate = self.session.sample_rate
                if source_layer is not None:
                    lock = getattr(source_layer, "_buf_lock", None)
                    if lock is not None:
                        with lock:
                            source = source_layer.buffer
                            source_sample_rate = int(source_layer.sample_rate)
                        source_audio = np.asarray(source, dtype=np.float32)
                        if source_audio.flags.writeable:
                            source_audio = source_audio.copy()
                    else:
                        source_audio = np.asarray(source_layer.buffer, dtype=np.float32)
                        if source_audio.flags.writeable:
                            source_audio = source_audio.copy()
                        source_sample_rate = int(source_layer.sample_rate)

                # build request
                request = GenerationRequest(
                    prompt=prompt,
                    intent=sonic_intent,
                    duration_seconds=duration,
                    source_audio=source_audio,
                    source_sample_rate=source_sample_rate,
                    engine_id=None if generic else engine_id,
                    provider=provider_enum,
                    parameters=dict(parameters or {}),
                )

                # route and execute
                if job:
                    request.before_dispatch = lambda p, m: self.jobs.bind(job, p, m)
                    request.cancel_event = job.done
                    request.on_progress = lambda key, state: self.jobs.progress(job, key, state)
                result = self.engine_router.execute(request)

                # track usage
                if self.usage_tracker and source_layer:
                    self.usage_tracker.record(
                        engine=result.engine_id,
                        layer_id=source_layer.id,
                        prompt=prompt,
                        duration_seconds=result.duration_seconds,
                        credits_used=result.cost_credits,
                    )

                from oram.audio.resample import ensure_stereo_float32

                mode = request.parameters.get("stable_audio_mode")
                normalizer = AudioNormalizer(target_sr=target_rate)

                originals, levels = [], []
                hit = bool(provenance and provenance.get("one_shot"))

                def prepare_clip(audio, rate):
                    import os

                    if not len(audio) or rate <= 0:
                        raise ValueError("empty or invalid generated audio")
                    originals.append((audio, rate))
                    measure = {"source_rate": int(rate), "policy": mode}
                    levels.append(measure)
                    if mode not in {"inpaint", "continue"}:
                        return normalizer.normalize(
                            audio, source_sr=rate, policy="one_shot" if hit else "loop",
                            integrated=os.getenv("ORAM_DSP_PROFILE") == "linked", measurements=measure,
                        )
                    from oram.engines.normalizer import splice_render

                    if source_audio is None:
                        raise ValueError("edit requires source audio")
                    original = ensure_stereo_float32(source_audio, source_sample_rate, target_rate, normalize_peak=False)
                    rendered = ensure_stereo_float32(
                        audio, rate, target_rate, normalize_peak=False,
                        match_frames=len(original) if mode == "inpaint" else None,
                    )
                    return splice_render(original, rendered, target_rate, mode,
                                         request.parameters.get("inpaint_ranges", []),
                                         result.metadata.get("continuation_format", "full"))

                primary = prepare_clip(result.audio, result.sample_rate)
                if provenance is not None:
                    provenance.update(
                        engine=result.engine_id, effective=result.metadata.get("effective", {}),
                        provider=result.provider, model=result.metadata.get("model") or result.engine_id,
                        originals=originals, levels=levels,
                        variations=[prepare_clip(clip, rate) for clip, rate in result.variations],
                    )
                self._on_status(f"engine: generated with {result.engine_id} ({result.provider})")
                return primary
            except Exception as e:
                if job:
                    raise
                logger.warning("engine router error", exc_info=True)
                self._on_status(redact_text(f"engine router error: {e}"))

                return None

        # Compatibility for standalone routers constructed without a registry.
        if generic and provider in ("", "auto", "elevenlabs") and self.gateway and engine in self.gateway:
            try:
                if job:
                    self.jobs.bind(job, "elevenlabs", engine)
                adapter = self.gateway[engine]
                params = {"duration_seconds": duration}
                result = adapter.generate(prompt, params)
                if provenance is not None:
                    provenance.update(engine=engine, provider="elevenlabs", model=engine)
                self._on_status(f"engine: generated with {engine} (elevenlabs)")

                # track usage
                if self.usage_tracker and source_layer:
                    self.usage_tracker.record(
                        engine=engine,
                        layer_id=source_layer.id,
                        prompt=prompt,
                        duration_seconds=result.duration_seconds,
                        credits_used=result.cost_credits,
                    )

                from oram.audio.resample import ensure_stereo_float32
                return ensure_stereo_float32(
                    result.audio,
                    source_sr=result.sample_rate,
                    target_sr=target_rate,
                )
            except Exception as e:
                if job:
                    raise
                logger.warning("engine %s error", engine, exc_info=True)
                self._on_status(redact_text(f"engine {engine} error: {e}"))

                return None

        if (allow_mock_fallback and self.generator and provider in ("", "auto", "local")
                and (generic or engine in ("mock", "local-mock"))):
            try:
                safe_duration = self._clamp_duration(duration, kind="generated") or 0.5
                if provenance is not None:
                    provenance.update(engine="local-mock", provider="mock", model="local-mock")
                self._on_status("engine: generated with local-mock (procedural mock audio)")
                return self.generator.generate(prompt, safe_duration, target_rate)
            except Exception as e:
                logger.warning("mock generator error", exc_info=True)
                self._on_status(redact_text(f"mock generator error: {e}"))

        return None

    # --- v2: replace / fork / listen again ---

    def _handle_replace(self, action: ReplaceLayerAction) -> str:
        source = self.layers.get_layer(action.source)
        target = self.layers.get_layer(action.target)
        if source.is_empty:
            return ActionResult.reject("source layer is empty")
        # layer buffers are read-only, so the two layers can share the array
        self.layers.assign_recording(target, source.buffer)
        return f"replaced layer {target.slot + 1} with layer {source.slot + 1}"

    def _handle_fork(self, action: ForkLayerAction) -> str:
        source = self.layers.get_layer(action.target)
        if source.is_empty:
            return ActionResult.reject(f"layer {source.slot + 1} is empty")
        forked = self.layers.fork_layer(source)
        if forked is None:
            return ActionResult.reject("no empty layer slots")
        return f"forked layer {source.slot + 1} → layer {forked.slot + 1}"

    def _handle_listen_again(self, action: ListenAgainAction) -> str:
        """re-listen and generate from a generated layer (recursive listening)."""
        return self._handle_generate_from(GenerateFromAction(
            target=action.target,
            route=action.route,
            engine=action.engine,
            provider=action.provider,
        ))

    # --- v2: layer mode ---

    def _handle_set_layer_mode(self, action: SetLayerModeAction) -> str:
        layer = self.layers.get_layer(action.target)
        try:
            mode = LayerMode(action.mode)
        except ValueError:
            return ActionResult.reject(f"invalid layer mode: {action.mode}")
        self.layers.set_layer_mode(layer, mode)
        return f"layer {layer.slot + 1} mode: {mode.value}"

    def _handle_set_loop_region(self, action: SetLoopRegionAction) -> str:
        """set a layer's loop region from pct or seconds."""
        layer = self.layers.get_layer(action.target)
        if layer.is_empty:
            return ActionResult.reject(f"layer {layer.slot + 1} is empty — cannot set loop region")

        length = layer.length_samples
        sr = layer.sample_rate

        start = marker_frame(layer, action.start_seconds, action.start_pct)
        end = marker_frame(layer, action.end_seconds, action.end_pct)
        start = 0 if start is None else start
        end = length if end is None else end
        if start >= end:
            return ActionResult.reject(f"invalid loop region: start ({start}) must be before end ({end})")

        self.layers.set_loop_region(layer, start, end, action.enabled)

        start_sec = start / sr
        end_sec = end / sr
        dur_sec = (end - start) / sr
        state = "enabled" if action.enabled else "disabled"
        return f"loop {state}: layer {layer.slot + 1} [{start_sec:.2f}s–{end_sec:.2f}s] ({dur_sec:.2f}s)"

    # --- generation (v1 compat) ---

    def _handle_generate(self, action: GenerateLayerAction) -> ActionResult:
        if self.generator is None and not self.gateway and self.engine_router is None:
            return ActionResult.reject("generator not available")
        job = self.jobs.admit(description=action.prompt, provider=action.provider, target=action.target,
                              payload=action.model_dump())
        if not isinstance(job, ActionResult):
            self._last_generate = action
        return self.jobs.start(job, lambda j: self._generate_worker(action, j.epoch, j),
                               message=f"summoning: {action.prompt}", notice=f"summon: generating {action.prompt}")

    def _generate_worker(self, action, audio_epoch, job=None):
        if job is None:
            if not self.is_audio_epoch_current(audio_epoch):
                return
            task = self.jobs.admit(description=action.prompt, provider=action.provider, target=action.target)
            return self.jobs.start(task, lambda j: self._generate_worker(action, audio_epoch, j),
                                   message="generating", wait=True)
        self.render_generation(job, action.engine if action.engine != "auto" else "sfx", action.prompt,
                               self._clamp_duration(action.duration, kind="generated") or action.duration,
                               intent=action.intent, provider=action.provider, volume=action.mix_level, one_shot=not action.loop)

    def _handle_regenerate(self, provider: str = "") -> str:
        """re-summon with the most recent generation prompt."""
        if self._last_generate is None:
            return ActionResult.reject("nothing to regenerate — no generation yet this session")
        previous = self._last_generate
        if provider not in ("", "auto"):
            if previous.provider not in ("", "auto", provider):
                return ActionResult.reject("invalid provider for previous generation")
            previous = previous.model_copy(update={"provider": provider})
        return self._handle_generate(previous.model_copy())

    def _handle_name_session(self, action: NameSessionAction) -> str:
        clean_name = redact_text(action.name)
        self.session.archive_epoch += 1
        self.session.scene = clean_name
        self.session.id = clean_name
        return f"session named: {clean_name}"

    # --- analysis ---

    def _handle_analyze(self, action: AnalyzeMixAction) -> str:
        from oram.ears.analyzer import analyze_session
        report = analyze_session(self.session, target=action.target, focus=action.focus)
        observations = "; ".join(report.observations) if report.observations else "nothing to report"
        return f"oram hears: {observations}"

    # --- session ---

    def _handle_save(self) -> str:
        from oram.archive.session import create_session_folder

        with self._save_lock:
            folder = create_session_folder(
                self.session, self.layers, self.session_dir, save_current=True, usage_tracker=self.usage_tracker,
            )
        return f"session saved: {folder}"

    def _handle_open_session(self, action: OpenSessionAction) -> ActionResult:
        """Stage off the control path. Recall is a single undoable edit."""
        from oram.archive.reader import read_archive
        from oram.archive.session import resolve_session_folder
        from oram.service.history import restore_layer, snapshot_layer

        def busy():
            return self.engine.is_recording or self.engine.is_command_capturing or self.engine.is_master_recording()

        with self.layers.edit_lock:
            if busy():
                return ActionResult.reject("busy: finish recording before opening a session", "busy")
            rate = self.layers.sample_rate
            revision = self.session.edit_revision
            epoch = self.session.archive_epoch
        try:
            folder = resolve_session_folder(self.session_dir, action.name)
            staged, meta = read_archive(folder, rate, self.layers.channels, resample=True)
            staged.prepare_fast_playback()
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            return ActionResult.reject(f"cannot open session: {exc}")
        with self.layers.edit_lock:
            if (busy() or self.session.edit_revision != revision or self.session.archive_epoch != epoch
                    or self.layers.sample_rate != rate):
                return ActionResult.reject("busy: session changed while opening the archive", "busy")
            with self.history.step(f"open session {folder.name}") as step:
                self.kill_all_audio()
                self._pending_clear_target = None
                for live, loaded in zip(self.layers.layers, staged.layers, strict=True):
                    restore_layer(live, snapshot_layer(loaded), prepared=loaded._aa_cache)
                self.layers.selected = self.session.selected_layer = staged.selected
                self.session.layers = self.layers.layers
                self.session.id = meta["session"]
                self.session.scene = meta["scene"]
                self.session.bpm = meta["bpm"]
                self.session.created_at = meta["created_at"]
                self.session.commands = meta["commands"]
                self.session.generated_bed_id = meta["generated_bed_id"]
                self.session.archive_epoch += 1
                self.session.archive_folder = None
        return ActionResult(f"opened session {folder.name} ({meta['layers']} layers)", changed=step.changed)

    def _handle_export(self) -> str:
        from oram.archive.session import create_session_folder

        folder = create_session_folder(
            self.session, self.layers, self.session_dir, export=True, usage_tracker=self.usage_tracker,
        )
        return f"session exported: {folder}"

    def _handle_set_mode(self, action: SetModeAction) -> str:
        try:
            self.session.mode = Mode(action.mode)
        except ValueError:
            return ActionResult.reject(f"unknown mode: {action.mode}")
        return f"mode: {action.mode}"

    def _handle_quit(self) -> str:
        self._quit_requested = True
        return "oram shutting down"

    # --- helpers ---

    def _duration_from_action(self, duration: float | None, bars: int | None) -> float | None:
        if duration is not None:
            return self._clamp_duration(duration, kind="loop")
        if bars is None:
            return None
        if not self.session.bpm:
            return None
        beats = bars * 4
        return self._clamp_duration(beats * 60.0 / self.session.bpm, kind="loop")

    def _clamp_duration(self, duration: float | None, kind: str = "loop") -> float | None:
        """clamp requested durations before allocating buffers or calling gateways."""
        if duration is None:
            return None
        if self.config is not None and hasattr(self.config, "validate_duration"):
            return self.config.validate_duration(duration, kind=kind)
        max_duration = 120.0 if kind == "loop" else 60.0
        return max(0.0, min(duration, max_duration))

    def _before_layer_mutation(self, label: str, layer) -> None:
        """Notify the host just before a generated worker mutates a layer."""
        if self._on_before_layer_mutation is None:
            return
        try:
            self._on_before_layer_mutation(label, layer)
        except Exception as exc:
            logger.warning("history warning", exc_info=True)
            self._on_status(redact_text(f"history warning: {exc}"))

    def _snapshot_layer_for_generation(self, layer, max_seconds: float = 12.0):
        """Listen to one bounded cycle at the actual playback pitch and direction.

        Work on a private cursor. Explicit Stable Audio timeline edits take a
        separate path that always uses the original, untransformed samples.
        """
        from oram.audio.mixer import Mixer, MixerWorkspace

        voice = copy_layer(layer)
        playback = playback_transport(voice)
        limit = max(1, int(voice.sample_rate * max_seconds))
        cycle = playback._replace(phase=0.0).remaining()
        frames = 0 if voice.is_empty else min(limit, cycle)
        # Keep the playhead window for long untrimmed recordings. Region
        # selections and one-shots always start at their intended onset.
        if cycle <= limit or voice.one_shot or voice.looper.enabled or voice.layer_mode == LayerMode.SAMPLER:
            voice.playhead = playback.start
            voice._phase = float(playback.start)
            playback = playback._replace(phase=0.0)
        voice._ended = False
        first = playback.start + int(playback.phase)
        _, _, fades = Mixer._source(voice, playback)
        # Copy a contiguous window directly. A view would retain the entire
        # recording for the lifetime of a potentially long generation job.
        if (playback.speed == 1 and not playback.reverse and int(playback.phase) == playback.phase
                and first + frames <= playback.end and not fades):
            audio = voice.buffer[first:first + frames].copy()
        elif frames:
            if playback.speed > 1.001:
                self.layers.refresh_antialias_cache(voice)
            mixer = Mixer(voice.sample_rate)
            block_size = min(2048, frames)
            audio = np.empty((frames, voice.buffer.shape[1]), dtype=np.float32)
            workspace = MixerWorkspace.create(block_size, channels=audio.shape[1])
            for start in range(0, frames, block_size):
                n = min(block_size, frames - start)
                audio[start:start + n] = mixer._pull_block(voice, n, workspace)
                mixer.advance_playhead(voice, n)
        else:
            audio = voice.buffer[:0]
        audio.setflags(write=False)
        return SimpleNamespace(
            id=voice.id, slot=voice.slot, sample_rate=voice.sample_rate, channels=voice.channels, buffer=audio,
            duration_seconds=frames / voice.sample_rate, muted=voice.muted, solo=voice.solo,
            volume=voice.volume, take_version=voice.take_version, is_empty=not frames,
        )

    def _target_for_recording(self, target: int | str) -> int | None:
        if target == "selected":
            return None
        if isinstance(target, int):
            return target if 1 <= target <= len(self.layers.layers) else None
        if isinstance(target, str) and target.isdigit():
            layer = int(target)
            return layer if 1 <= layer <= len(self.layers.layers) else None
        return None
