"""Stable Audio 3 request model and helpers shared by every ORAM surface."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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
        "controls": ["prompt", "duration", "seed"],
    },
    {
        "id": "inpaint",
        "label": "ORAM Inpaint",
        "requires_source": True,
        "controls": ["prompt", "seed", "inpaint_range"],
    },
    {
        "id": "lora_mixer",
        "label": "ORAM LoRA Mixer",
        "requires_source": False,
        "controls": ["prompt", "duration", "seed", "lora_stack", "variation_count"],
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
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str = Field(min_length=1)
    mode: str = Field(default="generate", pattern="^(generate|morph|continue|inpaint|latent|lora_mixer)$")
    duration: float = 8.0
    provider: str = "auto"
    model: str = "auto"
    decoder: str = "auto"
    local_provider: str = ""
    local_model: str = "auto"
    service_url: str = ""
    chunked_decode: bool | None = None
    source_layer: int | str | None = None
    target_layer: int | str | None = "first_empty"
    assign_layer: bool = True
    tags: list[str] = Field(default_factory=list)
    negative_prompt: str = ""
    seed: int | None = Field(default=None, ge=-1, le=2147483631)
    steps: int = Field(default=8, ge=1, le=100)
    cfg_scale: float = Field(default=1.0, ge=0.0, le=25.0)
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


def capabilities(max_duration, *, api_url=""):
    from oram.engines.stable_audio import uses_stability_api

    modes = ["generate", "morph", "inpaint", "continue"]
    defaults = {"duration": 8, "steps": 8, "cfg_scale": 1, "noise_depth": 0.55, "variation_count": 1}
    limits = {"duration": [0.5, min(380, max_duration)], "steps": [1, 100], "cfg_scale": [0, 20],
              "noise_depth": [0, 1], "seed": [-1, 2147483631], "variation_count": [1, 16]}
    profiles = {}
    for provider in ("stable_audio_mlx", "stable_audio_python", "mock", "stability"):
        python = provider == "stable_audio_python"
        supported = modes + (["lora_mixer"] if python else [])
        profiles[provider] = {
            "modes": supported, "chunked_decode": python, "lora_limit": int(python),
            "mock": provider == "mock",
            "models": {
                "stable_audio_mlx": ["sm-music", "sm-sfx", "medium", "medium-mlx"],
                "stable_audio_python": ["small-music", "small-sfx", "medium",
                                        "small-music-base", "small-sfx-base", "medium-base"],
                "mock": ["mock-sine", "mock-silence"],
                "stability": ["large"],
            }[provider],
            "decoder": "provider default", "defaults": dict(defaults, **({"chunked_decode": True} if python else {})),
            "ranges": {**limits, "noise_depth": [0.01, 1] if provider == "stable_audio_mlx" else [0, 1]},
            "max_variations": {m: 16 if m in ("generate", "lora_mixer") else 1 for m in supported},
        }
    if uses_stability_api(api_url):
        cloud = profiles["stability"]
        cloud["models"] = ["stable-audio-3"]
        cloud["ranges"].update(duration=[1, min(max_duration, 380)], steps=[4, 8],
                               cfg_scale=[1, 25], variation_count=[1, 1])
        cloud["max_variations"] = dict.fromkeys(modes, 1)
    return profiles


def _effective_local_provider(requested: str) -> str:
    from oram.engines.stable_audio import _normalize_local_provider

    value = str(requested or "").strip()
    if value.lower() in {"", "auto"}:
        value = (
            os.environ.get("ORAM_STABLE_AUDIO_LOCAL_PROVIDER", "").strip()
            or os.environ.get("ORAM_SA3_PROVIDER", "").strip()
            or "stable_audio_mlx"
        )
    return _normalize_local_provider(value)


def validate_controls(req, engine, max_duration, *, api_url=""):
    from oram.engines.stable_audio import _loopback_service_url, _normalize_local_model, uses_stability_api

    if engine not in (LOCAL_ENGINE, API_ENGINE):
        raise ValueError("select a Stable Audio 3 model")
    expected = "local" if engine == LOCAL_ENGINE else "stability"
    if req.provider not in ("", "auto", expected):
        raise ValueError("Stable Audio model conflicts with the selected provider")
    backend = _effective_local_provider(req.local_provider) if engine == LOCAL_ENGINE else "stability"
    if engine == LOCAL_ENGINE and backend not in {"stable_audio_mlx", "stable_audio_python", "mock"}:
        raise ValueError("Local requires MLX, Python or mock")
    if engine == LOCAL_ENGINE and req.service_url not in ("", "embedded") and not _loopback_service_url(req.service_url):
        raise ValueError("Local requires a loopback service URL")
    profile = capabilities(max_duration, api_url=api_url)[backend]
    if req.mode not in profile["modes"]:
        raise ValueError(f"{backend} does not support {req.mode}")
    for name in ("duration", "steps", "cfg_scale"):
        low, high = profile["ranges"][name]
        if not low <= getattr(req, name) <= high:
            raise ValueError(f"{name} must be between {low} and {high}")
    if backend == "stability" and uses_stability_api(api_url):
        if req.negative_prompt:
            raise ValueError("Stability does not support negative prompts")
        if len(req.inpaint_ranges) > 1:
            raise ValueError("Stability supports one inpaint range per render")
    if req.variation_count > profile["max_variations"][req.mode]:
        raise ValueError(f"{req.mode} supports one variation per render")
    if req.decoder not in ("", "auto"):
        raise ValueError("decoder selection is automatic for this backend")
    if req.chunked_decode is not None and not profile["chunked_decode"]:
        raise ValueError("chunked decoding requires the Python backend")
    if req.noise_depth is not None and req.mode != "morph":
        raise ValueError("noise depth is available only for morph")
    if req.noise_depth is not None and req.noise_depth < profile["ranges"]["noise_depth"][0]:
        raise ValueError("MLX morph requires noise depth of at least 0.01")
    if req.init_audio_path and req.source_layer is not None:
        raise ValueError("choose one audio source")
    if req.mode in {"generate", "lora_mixer"} and (req.init_audio_path or req.source_layer is not None):
        raise ValueError("text generation does not accept source audio")
    if req.mode != "inpaint" and (req.inpaint_ranges or req.inpaint_start is not None or req.inpaint_end is not None):
        raise ValueError("ranges require inpaint mode")
    if (req.inpaint_start is None) != (req.inpaint_end is None) or any(v.start >= v.end for v in req.inpaint_ranges):
        raise ValueError("each range requires a start before its end")
    if req.inpaint_ranges and req.inpaint_start is not None:
        raise ValueError("use a single range or a range list")
    stack = _lora_stack(req)
    if (len(req.lora_stack) + bool(req.lora_a_path) + bool(req.lora_b_path) != len(stack)
            or any(not item["path"].strip() or item["strength"] <= 0 for item in stack)):
        raise ValueError("LoRA requires a checkpoint and a positive strength")
    if len(stack) > profile["lora_limit"] or (req.mode == "lora_mixer" and not stack):
        raise ValueError("LoRA requires one checkpoint on the Python backend")
    if any(item.get("interval", [0, 1]) != [0, 1] or item.get("layer_filter")
           or item.get("conditioner_strength") is not None for item in stack):
        raise ValueError("LoRA intervals, layer filters and conditioner strengths are unavailable")
    raw_local_model = "" if str(req.local_model or "").strip().lower() in {"", "auto"} else req.local_model
    model = _normalize_local_model(raw_local_model, backend)
    if backend in {"stable_audio_mlx", "stable_audio_python"} and model not in profile["models"]:
        raise ValueError(f"unsupported {backend} model")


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
        "service_url": req.service_url,
    }
    if req.local_provider and req.local_provider.lower() != "auto":
        params["local_provider"] = req.local_provider
    if req.local_model and req.local_model.lower() != "auto":
        params["local_model"] = req.local_model
    effective_backend = _effective_local_provider(req.local_provider)
    if effective_backend == "stable_audio_python":
        params["chunked_decode"] = req.chunked_decode if req.chunked_decode is not None else True
    if source_layer is not None:
        params["source_duration"] = source_layer.duration_seconds
    if req.noise_depth is not None:
        params["init_noise_level"] = req.noise_depth
    if req.init_audio_path:
        params["init_audio_path"] = req.init_audio_path
    return params


def _inpaint_ranges(req: StableAudioRenderRequest, source_layer, duration: float) -> list[dict[str, float]]:
    if req.mode != "inpaint":
        return []
    if req.inpaint_ranges:
        return [
            {"start": item.start, "end": item.end}
            for item in req.inpaint_ranges
            if item.end > item.start
        ]
    if req.inpaint_start is not None and req.inpaint_end is not None:
        return [{"start": req.inpaint_start, "end": req.inpaint_end}]
    if source_layer is None:
        return []
    rate = source_layer.sample_rate
    # These seconds also determine the exact splice frames in the session.
    # Rounding for display here can move both boundaries or erase short edits.
    if source_layer.inpaint_regions:
        return [
            {"start": start / rate, "end": end / rate}
            for start, end in source_layer.inpaint_regions
        ]
    if source_layer.looper.enabled:
        looper = source_layer.looper
        end = looper.end_offset if looper.end_offset > 0 else source_layer.length_samples
        return [{"start": looper.start_offset / rate, "end": end / rate}]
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
