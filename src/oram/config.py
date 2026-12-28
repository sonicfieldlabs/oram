"""oram configuration — env vars, CLI args, defaults.

oram v2: adds ElevenLabs gateway config, listening routes, python-dotenv loading.

IMPORTANT: _load_dotenv() is NOT called on import. It must be called
explicitly at CLI startup before OramConfig.from_env().
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv() -> None:
    """load .env file from project root or cwd if present.

    uses python-dotenv for robust parsing (quoted values, comments, export).
    must be called explicitly at CLI startup, not on import.
    """
    if os.environ.get("ORAM_DISABLE_DOTENV") == "1" or os.environ.get("PYTEST_CURRENT_TEST"):
        return

    from dotenv import load_dotenv as _dotenv_load

    # try project root first (relative to this file)
    env_path = Path(__file__).parent.parent.parent / ".env"
    if env_path.exists():
        _dotenv_load(env_path, override=False)
        return

    # fallback to cwd
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        _dotenv_load(env_path, override=False)


class ConfigError(ValueError):
    """An environment setting ORAM cannot use. The message names the variable."""


SAMPLE_RATES = (22050, 44100, 48000, 96000)
BIT_DEPTHS = (16, 24, 32)
REC_FORMATS = ("wav", "aiff", "flac")
STT_BACKENDS = ("off", "whisper", "elevenlabs", "mock")
GENERATOR_BACKENDS = ("local", "mock", "elevenlabs", "auto")
LLM_BACKENDS = ("none", "codex", "opencode")
ROUTER_MODES = ("auto", "manual")
PREFERRED_PROVIDERS = ("auto", "local", "elevenlabs", "stability", "huggingface", "fal", "replicate")


def validate_export_format(rec_format: str, bit_depth: int) -> None:
    if rec_format not in REC_FORMATS or bit_depth not in BIT_DEPTHS:
        raise ConfigError("unsupported recording format or bit depth")
    if rec_format == "flac" and bit_depth == 32:
        raise ConfigError("FLAC requires 16-bit or 24-bit PCM")


def _int_env(key: str, *, allowed: tuple[int, ...] = (), low: int | None = None, high: int | None = None) -> int | None:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{key} must be a whole number (got {raw!r})") from None
    if allowed and value not in allowed:
        raise ConfigError(f"{key} must be one of {', '.join(map(str, allowed))} (got {value})")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ConfigError(f"{key} must be between {low} and {high} (got {value})")
    return value


def _choice_env(key: str, choices: tuple[str, ...]) -> str | None:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return None
    value = raw.lower()
    if value not in choices:
        raise ConfigError(f"{key} must be one of {', '.join(choices)} (got {raw!r})")
    return value


def _device_env(key: str) -> int | str | None:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return None
    # a number is a PortAudio index; anything else is a device name
    return int(raw) if raw.isdigit() else raw


def _bool_env(key: str, default: bool = False) -> bool:
    """parse a boolean env var."""
    v = os.environ.get(key, "")
    if not v:
        return default
    return v.lower() in ("1", "true", "yes", "on")


@dataclass
class OramConfig:
    """runtime configuration with precedence: cli > env > defaults."""

    sample_rate: int = 44100
    block_size: int = 512
    bit_depth: int = 24
    rec_format: str = "wav"
    channels_out: int = 2
    channels_in: int = 1

    input_device: int | str | None = None
    output_device: int | str | None = None

    session_dir: Path = field(default_factory=lambda: Path("./oram_sessions"))
    session_name: str | None = None

    stt_backend: str = "off"
    generator_backend: str = "local"  # safe default: no cloud calls
    llm_backend: str = "none"  # safe default: no cloud calls

    mock_audio: bool = False
    no_stt: bool = False

    max_loop_seconds: float = 120.0
    max_generated_seconds: float = 60.0
    default_generated_seconds: float = 16.0

    tui_fps: int = 15

    # v2: ElevenLabs gateway
    elevenlabs_api_key: str = ""
    default_listening_route: str = "hybrid"
    default_engine: str = "stable-audio-3-local"
    auto_listen: bool = False  # safe default: off

    # v3: multi-provider engine keys
    stability_api_key: str = ""
    hf_token: str = ""
    fal_key: str = ""
    replicate_api_token: str = ""

    # v3: engine router
    engine_router_mode: str = "auto"  # "auto" | "manual"
    preferred_provider: str = "local"      # user's preferred provider override

    # Stable Audio 3 local/API integration.
    stable_audio_service_url: str = ""  # local service, defaults to GERM when loaded from env
    stable_audio_api_url: str = ""      # override Stability API route when needed
    stable_audio_local_provider: str = "stable_audio_mlx"
    stable_audio_local_model: str = "medium-mlx"
    stable_audio_decoder: str = "same-s"

    # v2: dashboard security
    dashboard_token: str = ""

    def __post_init__(self) -> None:
        validate_export_format(self.rec_format, self.bit_depth)

    @classmethod
    def from_env(cls) -> OramConfig:
        """build config from environment variables, falling back to defaults."""
        from oram_security.credentials import default_credential_store, resolve_provider_secret

        store = default_credential_store()
        cfg = cls()
        if (v := _int_env("ORAM_SAMPLE_RATE", allowed=SAMPLE_RATES)) is not None:
            cfg.sample_rate = v
        if (v := _int_env("ORAM_BLOCK_SIZE", low=32, high=8192)) is not None:
            cfg.block_size = v
        if (v := _int_env("ORAM_BIT_DEPTH", allowed=BIT_DEPTHS)) is not None:
            cfg.bit_depth = v
        if v := _choice_env("ORAM_REC_FORMAT", REC_FORMATS):
            cfg.rec_format = v
        validate_export_format(cfg.rec_format, cfg.bit_depth)
        if (v := _device_env("ORAM_INPUT_DEVICE")) is not None:
            cfg.input_device = v
        if (v := _device_env("ORAM_OUTPUT_DEVICE")) is not None:
            cfg.output_device = v
        if v := os.environ.get("ORAM_SESSION_DIR", "").strip():
            cfg.session_dir = Path(v).expanduser()
        if v := _choice_env("ORAM_STT_BACKEND", STT_BACKENDS):
            cfg.stt_backend = v
        if v := _choice_env("ORAM_GENERATOR_BACKEND", GENERATOR_BACKENDS):
            cfg.generator_backend = v
        if v := _choice_env("ORAM_LLM_BACKEND", LLM_BACKENDS):
            cfg.llm_backend = v
        if v := resolve_provider_secret("elevenlabs", store=store):
            cfg.elevenlabs_api_key = v
        if v := os.environ.get("ORAM_DEFAULT_LISTENING_ROUTE", "").strip():
            from oram.command.schemas import _normalize_route

            try:
                cfg.default_listening_route = _normalize_route(v.lower())
            except ValueError:
                raise ConfigError(
                    "ORAM_DEFAULT_LISTENING_ROUTE must be one of technical, descriptive, speculative, "
                    f"hybrid (or spectral, llm) (got {v!r})"
                ) from None
        if v := os.environ.get("ORAM_DEFAULT_ENGINE", "").strip():
            from oram.command.schemas import _is_valid_engine

            engine = v.lower()
            if not _is_valid_engine(engine):
                raise ConfigError(f"ORAM_DEFAULT_ENGINE is not a recognized engine (got {v!r})")
            cfg.default_engine = engine
        if v := os.environ.get("ORAM_DASHBOARD_TOKEN"):
            cfg.dashboard_token = v

        # v3: multi-provider keys
        if v := resolve_provider_secret("stability", store=store):
            cfg.stability_api_key = v
        if v := resolve_provider_secret("huggingface", store=store):
            cfg.hf_token = v
        if v := resolve_provider_secret("fal", store=store):
            cfg.fal_key = v
        if v := resolve_provider_secret("replicate", store=store):
            cfg.replicate_api_token = v
        if v := _choice_env("ORAM_ENGINE_ROUTER_MODE", ROUTER_MODES):
            cfg.engine_router_mode = v
        if v := _choice_env("ORAM_PREFERRED_PROVIDER", PREFERRED_PROVIDERS):
            cfg.preferred_provider = v
        if v := os.environ.get("ORAM_STABLE_AUDIO_SERVICE_URL"):
            cfg.stable_audio_service_url = v
        elif not os.environ.get("PYTEST_CURRENT_TEST"):
            cfg.stable_audio_service_url = "embedded"
        if v := os.environ.get("ORAM_STABLE_AUDIO_API_URL"):
            cfg.stable_audio_api_url = v
        if v := os.environ.get("ORAM_STABLE_AUDIO_LOCAL_PROVIDER"):
            cfg.stable_audio_local_provider = v
        if v := os.environ.get("ORAM_STABLE_AUDIO_LOCAL_MODEL"):
            cfg.stable_audio_local_model = v
        if v := os.environ.get("ORAM_STABLE_AUDIO_DECODER"):
            cfg.stable_audio_decoder = v

        # boolean env vars
        cfg.auto_listen = _bool_env("ORAM_AUTO_LISTEN", cfg.auto_listen)

        return cfg

    def validate_duration(self, duration: float, kind: str = "loop") -> float:
        """clamp a duration to configured max."""
        max_dur = self.max_loop_seconds if kind == "loop" else self.max_generated_seconds
        return max(0.0, min(duration, max_dur))
