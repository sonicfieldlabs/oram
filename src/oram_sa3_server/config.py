from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from oram_sa3_server.identity import PRODUCT_NAME

PROJECT_ROOT = Path(__file__).resolve().parents[0]
load_dotenv(PROJECT_ROOT / ".env")
DEFAULT_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "testserver"}


def _path_from_env(name: str, default: str) -> Path:
    value = os.getenv(name, default)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _bool_from_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _same_l_dtype_from_env(name: str = "ORAM_MLX_SAME_L_DTYPE") -> str:
    raw = os.getenv(name, "fp32").strip().lower()
    return {
        "fp32": "fp32",
        "float32": "fp32",
        "f32": "fp32",
        "fp16": "fp16",
        "float16": "fp16",
        "f16": "fp16",
        "bf16": "bf16",
        "bfloat16": "bf16",
    }.get(raw, "fp32")


def _output_subtype_from_env(name: str = "ORAM_MLX_OUTPUT_SUBTYPE") -> str:
    raw = os.getenv(name, "PCM_24").strip().upper()
    return {
        "PCM_24": "PCM_24",
        "PCM24": "PCM_24",
        "FLOAT": "FLOAT",
        "FLOAT32": "FLOAT",
        "PCM_16": "PCM_16",
        "PCM16": "PCM_16",
    }.get(raw, "PCM_24")


def _path_list_from_env(name: str, defaults: list[Path]) -> list[Path]:
    raw = os.getenv(name)
    if not raw:
        return [path.resolve() for path in defaults]
    paths: list[Path] = []
    for item in raw.split(","):
        value = item.strip()
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        paths.append(path.resolve())
    return paths or [path.resolve() for path in defaults]


class Settings:
    server_name = PRODUCT_NAME
    engine_name = "stable-audio-3"

    def __init__(self) -> None:
        self.project_root = PROJECT_ROOT
        self.host = os.getenv("GERMINATOR_HOST", "127.0.0.1")
        self.port = int(os.getenv("GERMINATOR_PORT", "8765"))
        self.active_provider = os.getenv("GERMINATOR_ACTIVE_PROVIDER", "mock")
        self.default_model = os.getenv("GERMINATOR_DEFAULT_MODEL", "small-sfx")
        self.default_device = os.getenv("GERMINATOR_DEFAULT_DEVICE", "auto")
        data_home = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        self.output_root = _path_from_env("GERMINATOR_OUTPUT_DIR", str(data_home / "oram" / "output"))
        self.audio_dir = self.output_root / "audio"
        self.metadata_dir = self.output_root / "metadata"
        self.upload_dir = self.output_root / "uploads"
        self.scratch_dir = self.output_root / "scratch"
        self.allowed_input_roots = _path_list_from_env(
            "GERMINATOR_ALLOWED_INPUT_ROOTS",
            [self.output_root],
        )
        if self.output_root not in self.allowed_input_roots:
            self.allowed_input_roots.append(self.output_root)
        self.official_repo_dir = _path_from_env(
            "GERMINATOR_OFFICIAL_REPO_DIR", "vendor/stable-audio-3"
        )
        mlx_repo_env = os.getenv("GERMINATOR_MLX_REPO_DIR", "").strip()
        mlx_dir_env = os.getenv("GERMINATOR_MLX_DIR", "").strip()
        if mlx_repo_env:
            self.mlx_repo_dir = _path_from_env("GERMINATOR_MLX_REPO_DIR", "vendor/stable-audio-3")
        elif mlx_dir_env:
            mlx_path = Path(mlx_dir_env).expanduser()
            if not mlx_path.is_absolute():
                mlx_path = PROJECT_ROOT / mlx_path
            self.mlx_repo_dir = mlx_path
        else:
            self.mlx_repo_dir = _path_from_env("GERMINATOR_MLX_REPO_DIR", "vendor/stable-audio-3")
        self.allowed_model_roots = _path_list_from_env(
            "GERMINATOR_ALLOWED_MODEL_ROOTS",
            [self.official_repo_dir, self.mlx_repo_dir, self.output_root],
        )
        self.mlx_decoder = os.getenv("GERMINATOR_MLX_DECODER", "same-s")
        raw_resident = os.getenv("ORAM_MLX_RESIDENT_WORKER")
        self.mlx_resident_worker_explicit = raw_resident is not None and bool(raw_resident.strip())
        self.mlx_resident_worker = _bool_from_env("ORAM_MLX_RESIDENT_WORKER", default=True)
        self.mlx_idle_ttl_seconds = max(
            0.0,
            float(os.getenv("ORAM_MLX_IDLE_TTL_SECONDS", "600")),
        )
        self.mlx_same_l_dtype = _same_l_dtype_from_env("ORAM_MLX_SAME_L_DTYPE")
        self.mlx_safetensors_cache = _bool_from_env("ORAM_MLX_SAFETENSORS_CACHE", default=False)
        self.mlx_safetensors_cache_dir = os.getenv("ORAM_MLX_SAFETENSORS_CACHE_DIR", "").strip()
        self.mlx_compile = _bool_from_env("ORAM_MLX_COMPILE", default=True)
        self.mlx_prompt_cache_size = max(
            0,
            int(os.getenv("ORAM_MLX_PROMPT_CACHE_SIZE", "32")),
        )
        self.mlx_output_subtype = _output_subtype_from_env("ORAM_MLX_OUTPUT_SUBTYPE")
        self.provider_timeout_seconds = float(
            os.getenv("GERMINATOR_PROVIDER_TIMEOUT_SECONDS", "1800")
        )
        self.job_workers = max(1, int(os.getenv("GERMINATOR_JOB_WORKERS", "1")))
        self.stability_api_key = os.getenv("STABILITY_API_KEY", "")
        self.allowed_hosts = self._parse_allowed_hosts()
        self.max_upload_bytes = int(
            float(os.getenv("GERMINATOR_MAX_UPLOAD_MB", "100")) * 1024 * 1024
        )
        self.max_image_upload_bytes = int(
            float(os.getenv("GERMINATOR_MAX_IMAGE_MB", "8")) * 1024 * 1024
        )
        self.max_output_bytes = max(
            0,
            int(os.getenv("GERMINATOR_MAX_OUTPUT_BYTES", str(2 * 1024 * 1024 * 1024))),
        )
        self.retention_ttl_seconds = max(
            0.0,
            float(os.getenv("GERMINATOR_RETENTION_TTL_SECONDS", str(7 * 24 * 3600))),
        )

    def _parse_allowed_hosts(self) -> list[str]:
        raw = os.getenv("GERMINATOR_ALLOWED_HOSTS")
        if raw is None:
            hosts = set(DEFAULT_ALLOWED_HOSTS)
            if self.host and self.host not in {"0.0.0.0", "::"}:
                hosts.add(self.host)
            return sorted(hosts)
        entries = [item.strip() for item in raw.split(",") if item.strip()]
        if not entries:
            hosts = set(DEFAULT_ALLOWED_HOSTS)
            if self.host and self.host not in {"0.0.0.0", "::"}:
                hosts.add(self.host)
            return sorted(hosts)
        if "*" in entries:
            return ["*"]
        hosts = set(entries)
        hosts.add("testserver")
        return sorted(hosts)


@lru_cache
def get_settings() -> Settings:
    return Settings()
