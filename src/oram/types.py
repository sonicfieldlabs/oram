"""oram core types — data models for layers, sessions, modes, and commands.

oram v2: layers are the central primitive. each layer is a playable sonic
object with memory, behavior, and listening history.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import numpy as np


class Mode(str, Enum):
    """oram operating modes."""

    RECORD = "record"
    LISTEN = "listen"
    LOOP = "loop"
    SHAPE = "shape"
    SUMMON = "summon"
    SLEEP = "sleep"


class LayerState(str, Enum):
    """lifecycle state of a layer."""

    EMPTY = "empty"
    RECORDING = "recording"
    ACTIVE = "active"
    MUTED = "muted"


class SourceType(str, Enum):
    """how a layer's audio was created."""

    RECORDED = "recorded"
    GENERATED = "generated"
    IMPORTED = "imported"
    RESAMPLED = "resampled"


class LayerMode(str, Enum):
    """per-layer behavior mode."""

    RECORDER = "recorder"
    LOOPER = "looper"
    SAMPLER = "sampler"


class ListeningRoute(str, Enum):
    """listening analysis route."""

    TECHNICAL = "technical"
    DESCRIPTIVE = "descriptive"
    SPECULATIVE = "speculative"
    HYBRID = "hybrid"


class GenerationEngine(str, Enum):
    """generation engine — supports both legacy mode names and provider-specific IDs."""

    AUTO = "auto"
    # legacy mode names (backward compat)
    SFX = "sfx"
    VOICE = "voice"
    MUSIC = "music"
    # provider-specific engine IDs
    ELEVENLABS_SFX = "elevenlabs-sfx"
    ELEVENLABS_TTS = "elevenlabs-tts"
    ELEVENLABS_MUSIC = "elevenlabs-music"
    ELEVENLABS_SCRIBE = "elevenlabs-scribe"
    STABLE_AUDIO = "stable-audio-25"
    STABILITY_STABLE_AUDIO_25 = "stability-stable-audio-25"
    STABILITY_STABLE_AUDIO_3 = "stability-stable-audio-3"
    STABLE_AUDIO_3_LOCAL = "stable-audio-3-local"
    LOCAL = "local"
    LOCAL_MOCK = "local-mock"


@dataclass
class LooperParams:
    """per-layer looper parameters."""

    enabled: bool = False
    sync_to_master: bool = False
    free_loop: bool = True
    start_offset: int = 0
    end_offset: int = 0  # 0 means end of buffer
    fade_in_samples: int = 0
    fade_out_samples: int = 0
    reverse: bool = False
    half_speed: bool = False
    double_speed: bool = False


@dataclass
class SamplerParams:
    """per-layer sampler parameters."""

    start_point: int = 0
    end_point: int = 0  # 0 means end of buffer
    reverse: bool = False
    transpose: int = 0
    fine_tune: float = 0.0


@dataclass
class Layer:
    """a layer is a playable sonic object with memory, behavior, and listening history.

    the central primitive of oram v2.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    slot: int = 0  # 0-based display position

    # source
    source_type: SourceType = SourceType.RECORDED

    # audio
    buffer: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    waveform_data: list[float] = field(default_factory=list)
    waveform_revision: int = 0
    take_version: int = 0  # monotonic slot generation, including undo and redo
    take_id: str | None = None
    audio_id: str | None = None  # immutable revision, preserved by history
    parent_take_id: str | None = None
    generation_model: str = ""
    sample_rate: int = 44100
    channels: int = 2
    duration_seconds: float = 0.0

    # playback
    playhead: int = 0
    volume: float = 1.0
    pan: float = 0.0
    muted: bool = False
    solo: bool = False
    state: LayerState = LayerState.EMPTY

    # per-layer mode
    layer_mode: LayerMode = LayerMode.RECORDER

    # looper
    looper: LooperParams = field(default_factory=LooperParams)

    # sampler
    sampler: SamplerParams = field(default_factory=SamplerParams)

    # dsp state (carried from v1)
    reverse: bool = False
    inpaint_regions: list[tuple[int, int]] = field(default_factory=list)
    speed: float = 1.0
    one_shot: bool = False
    pitch_semitones: float = 0.0
    filter_type: str | None = None
    filter_cutoff_hz: float | None = None
    reverb_amount: float = 0.0
    grain_density: float = 0.0
    grain_size_ms: float = 120.0
    grain_jitter: float = 0.0
    effects_applied: list[str] = field(default_factory=list)

    # agentic listening
    agent_listening: bool = False
    listening_route: ListeningRoute = ListeningRoute.HYBRID
    generation_engine: GenerationEngine = GenerationEngine.AUTO
    engine_provider: str = ""  # which provider was used (elevenlabs, stability, local, etc.)

    # derivation / lineage
    generation_prompt: str | None = None
    parent_layer_id: str | None = None
    unresolved_parent_layer_id: str | None = None  # historical only, never a live link
    generation_depth: int = 0

    # legacy compat
    is_generated: bool = False

    def __post_init__(self):
        # per-layer lock for atomic buffer+metadata swaps (§1.9)
        # not serialized — purely runtime
        object.__setattr__(self, "_buf_lock", threading.Lock())
        # fractional playhead kept by the mixer so non-integer speeds
        # accumulate exactly instead of truncating every block.
        # int(playhead) stays the public integer view; the mixer resyncs
        # _phase whenever control code rewrites playhead directly.
        object.__setattr__(self, "_effect_epoch", 0)
        object.__setattr__(self, "_ended", False)
        object.__setattr__(self, "_gain", None)
        object.__setattr__(self, "_phase", 0.0)
        object.__setattr__(self, "_clock", None)  # constant-speed run, mixer-owned
        # FilteredRegion for the current buffer and range, read by the mixer above
        # unity speed; built off the audio thread, never serialized
        object.__setattr__(self, "_aa_cache", None)
        object.__setattr__(self, "_aa_build", threading.Lock())
        # one-shot crossfade from the previous buffer after a swap (mixer-owned)
        object.__setattr__(self, "_swap_fade", None)

    @property
    def is_empty(self) -> bool:
        return self.buffer.shape[0] == 0

    @property
    def length_samples(self) -> int:
        return self.buffer.shape[0]

    def live_parent_id(self, layers: list[Layer]) -> str | None:
        """Expose a source slot only while it still holds the parent take."""
        if not self.parent_layer_id or self.parent_layer_id == self.id:
            return None
        for source in layers:
            if source.id == self.parent_layer_id and not source.is_empty:
                if self.parent_take_id is None or source.take_id == self.parent_take_id:
                    return source.id
        return None

    def compute_waveform(self, points: int = 64) -> list[float]:
        """compute a summary RMS waveform for display (vectorized)."""
        audio = self.buffer
        n_frames = len(audio)
        if n_frames == 0 or points <= 0:
            waveform = [0.0] * max(0, points)
            with self._buf_lock:
                if self.buffer is audio:
                    self.waveform_data = waveform
            return waveform

        n_bins = min(points, n_frames)
        edges = np.linspace(0, n_frames, n_bins + 1, dtype=np.int64)
        starts = edges[:-1]
        counts = edges[1:] - starts
        channels = 1 if audio.ndim == 1 else audio.shape[1]
        flat = audio.reshape(-1)
        squared = np.square(flat, dtype=np.float64)
        sums = np.add.reduceat(squared, starts * channels)
        rms = np.sqrt(sums / (counts * channels))
        waveform = [round(float(v), 4) for v in rms]
        if n_bins < points:
            waveform.extend([0.0] * (points - n_bins))
        with self._buf_lock:
            if self.buffer is audio:
                self.waveform_data = waveform
        return waveform


# --- backward compatibility alias ---
LoopLayer = Layer


@dataclass
class CommandLogEntry:
    """a single logged command with its result."""

    timestamp: datetime
    raw_text: str | None
    action_json: dict
    status: str  # "ok" | "error" | "rejected"
    message: str = ""


@dataclass
class LineageNode:
    """a node in the sonic genealogy."""

    id: str
    type: str  # recorded/generated/imported/resampled
    parent: str | None
    route: str | None
    engine: str | None
    prompt: str | None
    depth: int
    timestamp: str = ""


@dataclass
class OramSession:
    """the full state of an oram performance session."""

    id: str
    scene: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    sample_rate: int = 44100
    bpm: float | None = None
    layers: list[Layer] = field(default_factory=list)
    commands: list[CommandLogEntry] = field(default_factory=list)
    mode: Mode = Mode.RECORD  # v2: default to recorder
    selected_layer: int = 0
    listening: bool = False
    auto_listen: bool = False
    input_mode: str = "prompt"  # "prompt" or "audio"

    # v1 compat
    generated_bed_id: int | None = None
    archive_folder: Path | None = None
    edit_revision: int = 0
    archive_epoch: int = 0  # protects the Save target across reset and recall

    def __post_init__(self):
        if not self.layers:
            from oram.constants import MAX_LAYERS

            self.layers = [
                Layer(
                    id=f"layer-{i + 1:03d}",
                    name=f"layer_{i + 1}",
                    slot=i,
                )
                for i in range(MAX_LAYERS)
            ]

    def get_lineage(self) -> list[LineageNode]:
        """build the sonic genealogy from all layers."""
        nodes = []
        for layer in self.layers:
            parent_id = layer.live_parent_id(self.layers)
            nodes.append(LineageNode(
                id=layer.id,
                type=layer.source_type.value,
                parent=parent_id,
                route=layer.listening_route.value if parent_id else None,
                engine=layer.generation_engine.value if parent_id else None,
                prompt=layer.generation_prompt,
                depth=layer.generation_depth,
            ))
        return nodes
