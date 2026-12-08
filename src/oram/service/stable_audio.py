"""Stable Audio 3 request model and helpers shared by every ORAM surface."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

MODES: tuple[dict[str, Any], ...] = (
    {
        "id": "generate",
        "label": "ORAM Generate",
        "requires_source": False,
        "controls": ["prompt", "duration", "seed", "variation_count"],
    },
    {
        "id": "morph",
        "label": "ORAM Morph",
        "requires_source": True,
        "controls": ["prompt", "duration", "seed", "noise_depth"],
    },
    {
        "id": "continue",
        "label": "ORAM Continue",
        "requires_source": True,
        "controls": ["prompt", "duration", "seed", "inpaint_range"],
    },
    {
        "id": "inpaint",
        "label": "ORAM Inpaint",
        "requires_source": True,
        "controls": ["prompt", "seed", "noise_depth", "inpaint_range"],
    },
    {
        "id": "lora_mixer",
        "label": "ORAM LoRA Mixer",
        "requires_source": False,
        "controls": ["prompt", "duration", "seed", "lora_stack", "lora_interval"],
    },
    {
        "id": "latent",
        "label": "ORAM Latent",
        "requires_source": True,
        "controls": ["prompt", "duration", "seed"],
        "status": "sidecar_required",
    },
)

LOCAL_ENGINE = "stable-audio-3-local"
API_ENGINE = "stability-stable-audio-3"
_ENGINE_ALIASES = {
    "": "auto",
    "auto": "auto",
    "stable-audio-3": API_ENGINE,
    "sa3": LOCAL_ENGINE,
    "local-sa3": LOCAL_ENGINE,
}
_INTENTS = {
    "generate": "music",
    "lora_mixer": "music",
    "morph": "transform",
    "inpaint": "inpaint",
    "continue": "continue",
    "latent": "latent",
}


class StableAudioLoraRequest(BaseModel):
    name: str = ""
    path: str = ""
    strength: float = Field(default=1.0, ge=0.0, le=10.0)
    conditioner_strength: float | None = Field(default=None, ge=0.0, le=10.0)
    interval: list[float] | None = None
    layer_filter: str = ""


class StableAudioInpaintRange(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class StableAudioRenderRequest(BaseModel):
    prompt: str = Field(min_length=1)
    mode: str = Field(default="generate", pattern="^(generate|morph|continue|inpaint|latent|lora_mixer)$")
    duration: float = 8.0
    provider: str = "auto"
    model: str = "auto"
    decoder: str = "same-s"
    local_provider: str = "stable_audio_mlx"
    local_model: str = "medium-mlx"
    service_url: str = ""
    chunked_decode: bool = True
    source_layer: int | str | None = None
    target_layer: int | str | None = "first_empty"
    assign_layer: bool = True
    tags: list[str] = Field(default_factory=list)
    negative_prompt: str = ""
    seed: int | None = None
    steps: int = Field(default=8, ge=1, le=100)
    cfg_scale: float = Field(default=1.0, ge=0.0, le=20.0)
    noise_depth: float | None = Field(default=None, ge=0.0, le=1.0)
    inpaint_ranges: list[StableAudioInpaintRange] = Field(default_factory=list)
    inpaint_start: float | None = Field(default=None, ge=0.0)
    inpaint_end: float | None = Field(default=None, ge=0.0)
    variation_count: int = Field(default=1, ge=1, le=16)
    lora_stack: list[StableAudioLoraRequest] = Field(default_factory=list)
    lora_a_path: str = ""
    lora_a_strength: float = Field(default=0.0, ge=0.0, le=10.0)
    lora_b_path: str = ""
    lora_b_strength: float = Field(default=0.0, ge=0.0, le=10.0)
    lora_interval_min: float = Field(default=0.0, ge=0.0, le=1.0)
    lora_interval_max: float = Field(default=1.0, ge=0.0, le=1.0)
    init_audio_path: str | None = None


def select_engine(registry, model: str, provider: str, *, available=None) -> str:
    """Resolve a model/provider request to a Stable Audio 3 engine id.

    ``available`` is a set of engine ids already known to be available; when
    given, no engine is probed.
    """
    requested = _ENGINE_ALIASES.get(model, model)
    if requested != "auto":
        return requested
    if provider == "local":
        return LOCAL_ENGINE
    if provider == "stability":
        return API_ENGINE
    for engine_id in (LOCAL_ENGINE, API_ENGINE):
        if available is not None:
            if engine_id in available:
                return engine_id
            continue
        adapter = registry.get(engine_id) if registry is not None else None
        if adapter is not None and adapter.is_available():
            return engine_id
    return LOCAL_ENGINE


def provider_for_engine(engine: str, requested: str) -> str:
    """Name the provider behind an engine id, honouring an explicit request."""
    if requested and requested != "auto":
        return requested
    if engine.startswith("elevenlabs") or engine in {"sfx", "voice", "music"}:
        return "elevenlabs"
    if engine == LOCAL_ENGINE:
        return "local"
    if engine.startswith("stability") or engine in {"stable-audio-2", "stable-audio-2.5", "stable-audio-3"}:
        return "stability"
    if engine.startswith("stable"):
        return "fal"
    return "local"


def intent_for_mode(mode: str) -> str:
    return _INTENTS.get(mode, "sound_effect")


def library_tags(req: StableAudioRenderRequest) -> list[str]:
    tags = {tag.strip() for tag in req.tags if tag.strip()}
    tags.add("stable-audio")
    tags.add(f"mode:{req.mode}")
    if req.lora_stack or req.lora_a_path or req.lora_b_path:
        tags.add("lora")
    return sorted(tags)


def engine_params(req: StableAudioRenderRequest, *, source_layer=None, duration: float) -> dict[str, Any]:
    """Build the engine parameter block for a render request."""
    params: dict[str, Any] = {
        "stable_audio_mode": req.mode,
        "decoder": req.decoder,
        "steps": req.steps,
        "cfg_scale": req.cfg_scale,
        "seed": req.seed,
        "negative_prompt": req.negative_prompt,
        "variation_count": req.variation_count,
        "inpaint_ranges": _inpaint_ranges(req, source_layer, duration),
        "lora_stack": _lora_stack(req),
        "local_provider": req.local_provider,
        "local_model": req.local_model,
        "service_url": req.service_url,
        "chunked_decode": req.chunked_decode,
    }
    if source_layer is not None:
        params["source_duration"] = round(source_layer.duration_seconds, 4)
    if req.noise_depth is not None:
        params["init_noise_level"] = req.noise_depth
    if req.init_audio_path:
        params["init_audio_path"] = req.init_audio_path
    return params


def _inpaint_ranges(req: StableAudioRenderRequest, source_layer, duration: float) -> list[dict[str, float]]:
    if req.inpaint_ranges:
        return [
            {"start": round(item.start, 4), "end": round(item.end, 4)}
            for item in req.inpaint_ranges
            if item.end > item.start
        ]
    if req.inpaint_start is not None and req.inpaint_end is not None:
        return [{"start": req.inpaint_start, "end": req.inpaint_end}]
    if source_layer is None:
        return []
    rate = source_layer.sample_rate
    if req.mode == "inpaint" and source_layer.inpaint_regions:
        return [
            {"start": round(start / rate, 4), "end": round(end / rate, 4)}
            for start, end in source_layer.inpaint_regions
        ]
    if req.mode in {"inpaint", "continue"} and source_layer.looper.enabled:
        looper = source_layer.looper
        end = looper.end_offset if looper.end_offset > 0 else source_layer.length_samples
        return [{"start": round(looper.start_offset / rate, 4), "end": round(end / rate, 4)}]
    if req.mode == "continue":
        return [{"start": round(source_layer.duration_seconds, 4), "end": round(duration, 4)}]
    return []


def _lora_stack(req: StableAudioRenderRequest) -> list[dict[str, Any]]:
    stack = [lora.model_dump(exclude_none=True) for lora in req.lora_stack if lora.path]
    interval = [req.lora_interval_min, req.lora_interval_max]
    for name, path, strength in (
        ("LoRA A", req.lora_a_path, req.lora_a_strength),
        ("LoRA B", req.lora_b_path, req.lora_b_strength),
    ):
        if path and strength > 0:
            stack.append({"name": name, "path": path, "strength": strength, "interval": interval})
    return stack
