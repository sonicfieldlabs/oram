"""Persistent resident MLX worker for Stable Audio 3 inference on Apple Silicon.

Executed under the vendored MLX virtualenv Python (`optimized/mlx/.venv/bin/python`)
as a long-lived subprocess speaking newline-delimited JSON over stdio.

Key Phase E optimizations (implemented strictly in ORAM-owned code without
modifying upstream `vendor/stable-audio-3/`):
  - Keeps T5Gemma + active DiT (+ baked conditioner) + active Decoder (+ optional
    Encoder) resident in Apple unified memory across requests.
  - Single-pass `mx.load()` for DiT weights and `cond.*` conditioner tensors.
  - Optional local `.safetensors` mmap conversion cache (`ORAM_MLX_SAFETENSORS_CACHE`).
  - Prompt embedding LRU cache (`OrderedDict`) to skip T5Gemma on repeated prompts.
  - Duration-agnostic resident DiT (derives `T_lat` dynamically from `x.shape[2]`).
  - Hoists step-invariant `to_cond_embed`, `to_global_embed`, per-layer cross-attn
    KV projections (+ `k_norm`), and per-layer `to_local_embed` outside the
    diffusion step loop (precomputing zero-input local embeddings once on DiT load).
  - Applies `mx.compile` to the hoisted DiT step function (keyed by shape/mode)
    and uses batched differential SDPA for `medium`.
  - Fixes the `SAME-L` odd-`T_lat` chunking cliff (`T_lat <= 144` runs un-chunked
    for both even and odd lengths; even-length guard preserved for `same-s` only).
  - Native single-pass multi-range inpainting with exact `[lo, hi)` latent bounds
    and vectorized single-pass sample restoration outside all masked ranges.
  - Multi-variation batching inside a single worker session with deterministic
    per-variation seeds (`seed_i`, `seed_i + 1`) and micro-batched DiT sampling.
  - Instant cancellation via `SIGUSR1` + per-job cancel flag file checked before
    every stage and diffusion step, keeping loaded models warm across cancels.
  - Configurable idle-TTL model unload (`ORAM_MLX_IDLE_TTL_SECONDS`) and
    memory-budget / low-RAM encoder eviction with `gc.collect()` + `mx.clear_cache()`.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import select
import signal
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np

SAMPLE_RATE = 44100
SAMPLES_PER_LATENT = 4096
MIN_SIGMA = 0.01

DIT_CHOICES: dict[str, dict[str, str]] = {
    "sm-music": {
        "loader": "models.defs.dit_mlx",
        "ckpt": "models/mlx/dit_sm-music_f16.npz",
        "default_decoder": "same-s",
    },
    "sm-sfx": {
        "loader": "models.defs.dit_mlx",
        "ckpt": "models/mlx/dit_sm-sfx_f16.npz",
        "default_decoder": "same-s",
    },
    "medium": {
        "loader": "models.defs.dit_mlx_medium",
        "ckpt": "models/mlx/dit_medium_f16.npz",
        "default_decoder": "same-l",
    },
}

DECODER_CHOICES: dict[str, tuple[str, str, tuple[int, int], str]] = {
    "same-s": (
        "models.defs.same_s_decoder",
        "decode_chunked",
        (8, 2),
        "models/mlx/same_s_decoder_f32.npz",
    ),
    "same-l": (
        "models.defs.same_l_decoder",
        "decode_chunked",
        (128, 8),
        "models/mlx/same_l_decoder_f32.npz",
    ),
}

ENCODER_CHOICES: dict[str, tuple[str, int, str]] = {
    "same-s": ("models.defs.same_s_encoder", 32, "models/mlx/same_s_encoder_f32.npz"),
    "same-l": ("models.defs.same_l_encoder", 16, "models/mlx/same_l_encoder_f32.npz"),
}

T5GEMMA_NPZ_REL = "models/mlx/t5gemma_f16.npz"
VALID_SAME_L_DTYPES = frozenset({"fp32", "fp16", "bf16"})
VALID_OUTPUT_SUBTYPES = frozenset({"PCM_24", "FLOAT", "PCM_16"})


class _CancelledError(Exception):
    """Raised when an in-flight render is cancelled cleanly."""


# ---------------------------------------------------------------------------
# Pure-Python helpers (importable without MLX for unit tests)
# ---------------------------------------------------------------------------


def parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def parse_same_l_dtype(raw: str | None) -> str:
    value = (raw or "fp32").strip().lower()
    aliases = {
        "float32": "fp32",
        "f32": "fp32",
        "fp32": "fp32",
        "float16": "fp16",
        "f16": "fp16",
        "fp16": "fp16",
        "bfloat16": "bf16",
        "bf16": "bf16",
    }
    mapped = aliases.get(value, "fp32")
    return mapped if mapped in VALID_SAME_L_DTYPES else "fp32"


def parse_output_subtype(raw: str | None) -> str:
    value = (raw or "PCM_24").strip().upper()
    aliases = {
        "PCM_24": "PCM_24",
        "PCM24": "PCM_24",
        "24": "PCM_24",
        "FLOAT": "FLOAT",
        "FLOAT32": "FLOAT",
        "FP32": "FLOAT",
        "PCM_16": "PCM_16",
        "PCM16": "PCM_16",
        "16": "PCM_16",
    }
    mapped = aliases.get(value, "PCM_24")
    return mapped if mapped in VALID_OUTPUT_SUBTYPES else "PCM_24"


def resolve_weight_path(mlx_dir: Path, rel_path: str) -> Path:
    """Resolve a weight file relative to `mlx_dir` using `is_file()`.

    Unlike vendored `weights.is_present()` (which uses `exists() or is_symlink()`),
    `Path.is_file()` follows symlinks and strictly rejects dangling symlinks.
    Never modifies any file inside `mlx_dir` / `vendor/`.
    """
    target = Path(mlx_dir) / rel_path
    if target.is_file():
        return target
    if target.is_symlink():
        raise FileNotFoundError(f"MLX weight is a broken symlink: {target}")
    raise FileNotFoundError(f"MLX weight file not found: {target}")


def compute_t_lat(seconds: float, decoder_name: str) -> int:
    """Compute latent frame count matching stock sa3_mlx.py semantics."""
    t_lat = max(1, math.ceil(float(seconds) * SAMPLE_RATE / SAMPLES_PER_LATENT))
    if decoder_name == "same-s" and t_lat % 2 != 0:
        t_lat += 1
    return t_lat


def compute_inpaint_latent_spans(
    ranges: list[tuple[float, float] | list[float]],
    *,
    seconds: float,
    t_lat: int,
    sample_rate: int = SAMPLE_RATE,
    samples_per_latent: int = SAMPLES_PER_LATENT,
) -> list[tuple[int, int]]:
    """Map one or more time ranges (seconds) to exact `[lo, hi)` latent spans.

    Handles short selections and trailing-edge partial latents cleanly so no
    requested span is ever dropped or shifted backward.
    """
    if not ranges:
        return []
    step = samples_per_latent / sample_rate
    spans: list[tuple[int, int]] = []
    for item in ranges:
        start_sec = float(item[0])
        end_sec = float(item[1])
        if not (0.0 <= start_sec < end_sec <= float(seconds) + 1e-6):
            raise ValueError(
                f"invalid inpaint range {start_sec}..{end_sec}s "
                f"(must satisfy 0 <= start < end <= {seconds}s)"
            )
        lo = int(round(start_sec / step))
        hi = int(round(end_sec / step))
        if lo == hi:
            lo = math.floor(start_sec / step)
            hi = max(lo + 1, math.ceil(end_sec / step))
        lo = max(0, min(lo, t_lat - 1))
        hi = max(lo + 1, min(hi, t_lat))
        spans.append((lo, hi))
    return spans


def build_inpaint_mask_np(
    spans: list[tuple[int, int]],
    t_lat: int,
) -> np.ndarray:
    """Build `(1, 1, t_lat)` float32 inpaint mask (`1=keep`, `0=regenerate`)."""
    mask = np.ones((1, 1, t_lat), dtype=np.float32)
    for lo, hi in spans:
        mask[:, :, lo:hi] = 0.0
    return mask


def restore_context_samples(
    rendered: np.ndarray,
    source: np.ndarray,
    ranges: list[tuple[float, float] | list[float]],
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Restore all samples outside every inpaint range bit-for-bit in one pass.

    Both `rendered` and `source` have shape `(2, N)` float32.
    """
    total = int(rendered.shape[-1])
    if total == 0 or source.shape[-1] == 0 or not ranges:
        return rendered
    keep_mask = np.ones(total, dtype=bool)
    for item in ranges:
        start_sec, end_sec = float(item[0]), float(item[1])
        s_idx = max(0, min(total, round(start_sec * sample_rate)))
        e_idx = max(0, min(total, round(end_sec * sample_rate)))
        if s_idx == e_idx and total > 0:
            s_idx = min(int((start_sec + end_sec) * 0.5 * sample_rate), total - 1)
            e_idx = s_idx + 1
        keep_mask[s_idx:e_idx] = False

    overlap = min(int(source.shape[-1]), total)
    out = rendered.copy()
    out[:, :overlap] = np.where(
        keep_mask[:overlap][None, :],
        source[:, :overlap],
        out[:, :overlap],
    )
    return out


def patch_audio(audio: np.ndarray, patch_size: int = 256) -> np.ndarray:
    """Patched-pretransform encode: `(B, 2, T_audio)` -> `(B, 512, T_audio/256)`."""
    batch, channels, length = audio.shape
    if length % patch_size != 0:
        raise ValueError(f"audio length {length} not multiple of patch_size {patch_size}")
    patches = length // patch_size
    reshaped = audio.reshape(batch, channels, patches, patch_size).transpose(0, 1, 3, 2)
    return reshaped.reshape(batch, channels * patch_size, patches)


def read_audio_44k(path: str) -> np.ndarray:
    """Read WAV/FLAC/AIFF at 44.1 kHz into `(2, T)` float32 using soundfile (PCM_16/24/FLOAT)."""
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{path}: sample rate {sr} Hz; need {SAMPLE_RATE}")
        if not len(data) or not np.isfinite(data).all():
            raise ValueError(f"{path}: empty or non-finite audio samples")
        if data.shape[1] == 1:
            return np.repeat(data.T, 2, axis=0)
        return np.ascontiguousarray(data[:, :2].T, dtype=np.float32)
    except ImportError:
        import wave

        with wave.open(path, "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sr != SAMPLE_RATE:
                raise ValueError(f"{path}: sample rate {sr} Hz; need {SAMPLE_RATE}")
            if sw != 2:
                raise ValueError(f"{path}: {sw * 8}-bit WAV; need 16-bit PCM without soundfile")
            raw = np.frombuffer(wf.readframes(nframes), dtype=np.int16).astype(np.float32) / 32767.0
        if nch == 1:
            return np.stack([raw, raw], axis=0)
        return np.ascontiguousarray(raw.reshape(-1, nch).T[:2], dtype=np.float32)


def write_audio_44k(
    path: str,
    audio: np.ndarray,
    *,
    subtype: str = "PCM_24",
    sample_rate: int = SAMPLE_RATE,
) -> str:
    """Write `(2, T)` float32 audio to WAV using soundfile (24-bit/float32/16-bit) or stdlib wave."""
    if not np.isfinite(audio).all():
        n_bad = int((~np.isfinite(audio)).sum())
        raise RuntimeError(
            f"refusing to write WAV — audio contains {n_bad} non-finite samples (NaN/Inf)"
        )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chosen = parse_output_subtype(subtype)
    try:
        import soundfile as sf

        arr = audio if chosen == "FLOAT" else np.clip(audio, -1.0, 1.0)
        sf.write(str(out_path), np.ascontiguousarray(arr.T, dtype=np.float32), sample_rate, format="WAV", subtype=chosen)
        return chosen
    except ImportError:
        import wave

        clipped = np.clip(audio, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16).T
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(audio.shape[0])
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        return "PCM_16"


class PromptLRUCache:
    """Bounded LRU cache for T5Gemma `(embeds, mask)` entries."""

    def __init__(self, maxsize: int = 32) -> None:
        self.maxsize = max(0, int(maxsize))
        self._items: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, prompt: str) -> tuple[Any, Any] | None:
        if self.maxsize <= 0:
            self.misses += 1
            return None
        val = self._items.get(prompt)
        if val is None:
            self.misses += 1
            return None
        self._items.move_to_end(prompt)
        self.hits += 1
        return val

    def put(self, prompt: str, value: tuple[Any, Any]) -> None:
        if self.maxsize <= 0:
            return
        self._items[prompt] = value
        self._items.move_to_end(prompt)
        while len(self._items) > self.maxsize:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class _LineReader:
    """Unbuffered fd line reader supporting select()-based idle timeouts & EINTR."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._buf = bytearray()
        self._eof = False

    def readline(self, timeout: float | None = None) -> bytes | None:
        """Return next newline-terminated line, b'' on EOF, or None on idle timeout."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line
            if self._eof:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line
                return b""
            wait = None
            if deadline is not None:
                wait = deadline - time.monotonic()
                if wait <= 0:
                    return None
            try:
                ready, _, _ = select.select([self._fd], [], [], wait)
            except InterruptedError:
                continue
            if not ready:
                return None
            try:
                chunk = os.read(self._fd, 65536)
            except InterruptedError:
                continue
            if not chunk:
                self._eof = True
            else:
                self._buf.extend(chunk)


def system_memory_bytes() -> int:
    """Return total physical memory in bytes (or 0 if unavailable)."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (OSError, ValueError, AttributeError):
        pass
    return 0


# ---------------------------------------------------------------------------
# Resident MLX Runtime (uses MLX Metal GPU)
# ---------------------------------------------------------------------------


class ResidentMLXRuntime:
    """Manages resident T5Gemma + DiT + Decoder (+ Encoder) models in Apple unified memory."""

    def __init__(
        self,
        mlx_dir: Path,
        *,
        idle_ttl_seconds: float = 600.0,
        safetensors_cache: bool = False,
        safetensors_cache_dir: Path | None = None,
        same_l_dtype: str = "fp32",
        enable_compile: bool = True,
        prompt_cache_size: int = 32,
        output_subtype: str = "PCM_24",
    ) -> None:
        self.mlx_dir = Path(mlx_dir).resolve()
        self.idle_ttl_seconds = max(0.0, float(idle_ttl_seconds))
        self.safetensors_cache = bool(safetensors_cache)
        self.safetensors_cache_dir = (
            Path(safetensors_cache_dir).expanduser()
            if safetensors_cache_dir is not None
            else Path.home() / ".cache" / "oram" / "mlx-safetensors"
        )
        self.default_same_l_dtype = parse_same_l_dtype(same_l_dtype)
        self.enable_compile = bool(enable_compile)
        self.default_output_subtype = parse_output_subtype(output_subtype)

        self._total_ram_gb = system_memory_bytes() / (1024**3)
        self._low_mem_threshold_gb = float(os.getenv("ORAM_MLX_LOW_MEMORY_GB", "16"))
        keep_enc_env = os.getenv("ORAM_MLX_KEEP_ENCODER", "").strip().lower()
        if keep_enc_env in {"0", "false", "no", "off"}:
            self._keep_encoder = False
        elif keep_enc_env in {"1", "true", "yes", "on"}:
            self._keep_encoder = True
        else:
            # Keep encoder resident only on >16 GB unified-memory Macs.
            self._keep_encoder = self._total_ram_gb > self._low_mem_threshold_gb + 0.5

        # Ensure vendored model definitions are importable without mutating vendor/.
        for extra in (str(self.mlx_dir), str(self.mlx_dir / "scripts")):
            if extra not in sys.path:
                sys.path.insert(0, extra)

        import mlx.core as mx
        import mlx.nn as nn

        self.mx = mx
        self.nn = nn

        # Resident model slots
        self.t5: Any | None = None
        self.prompt_cache = PromptLRUCache(prompt_cache_size)

        self.dit_key: tuple[str, str] | None = None
        self.dit_model: Any | None = None
        self.dit_mod: Any | None = None
        self.dit_is_medium: bool = False
        self.padding_emb: Any | None = None
        self.secs_embedder: Any | None = None
        self.default_local_embeds: list[Any] | None = None
        self._compiled_steps: OrderedDict[tuple[Any, ...], Callable[..., Any]] = OrderedDict()

        self.decoder_key: tuple[str, str] | None = None
        self.decoder_model: Any | None = None
        self.decoder_chunk_fn: Callable[..., Any] | None = None
        self.decoder_chunk_cfg: tuple[int, int] | None = None

        self.encoder_key: str | None = None
        self.encoder_model: Any | None = None
        self.encoder_pad_mod: int | None = None

        self._cancel_flag = False
        self._last_activity = time.monotonic()

    # -- Cancellation helpers ------------------------------------------------

    def request_cancel(self) -> None:
        self._cancel_flag = True

    def reset_cancel(self) -> None:
        self._cancel_flag = False

    def _check_cancelled(self, cancel_file: str | None) -> None:
        if self._cancel_flag or (cancel_file and os.path.exists(cancel_file)):
            raise _CancelledError("job cancelled")

    # -- Memory helpers ------------------------------------------------------

    def _free_to_pool(self) -> None:
        gc.collect()
        fn = getattr(self.mx, "clear_cache", None) or getattr(
            getattr(self.mx, "metal", None), "clear_cache", None
        )
        if fn is not None:
            fn()

    def _active_mem_bytes(self) -> int:
        fn = getattr(self.mx, "get_active_memory", None) or getattr(
            getattr(self.mx, "metal", None), "get_active_memory", None
        )
        return int(fn()) if fn is not None else 0

    def _peak_mem_bytes(self) -> int:
        fn = getattr(self.mx, "get_peak_memory", None) or getattr(
            getattr(self.mx, "metal", None), "get_peak_memory", None
        )
        return int(fn()) if fn is not None else 0

    def _reset_peak_mem(self) -> None:
        fn = getattr(self.mx, "reset_peak_memory", None) or getattr(
            getattr(self.mx, "metal", None), "reset_peak_memory", None
        )
        if fn is not None:
            fn()

    def has_loaded_models(self) -> bool:
        return any(
            x is not None
            for x in (self.t5, self.dit_model, self.decoder_model, self.encoder_model)
        )

    def _unload_dit(self) -> None:
        if self.dit_model is not None or self.padding_emb is not None:
            self.dit_model = None
            self.dit_mod = None
            self.dit_key = None
            self.dit_is_medium = False
            self.padding_emb = None
            self.secs_embedder = None
            self.default_local_embeds = None
            self._compiled_steps.clear()
            self._free_to_pool()

    def _unload_decoder(self) -> None:
        if self.decoder_model is not None:
            self.decoder_model = None
            self.decoder_key = None
            self.decoder_chunk_fn = None
            self.decoder_chunk_cfg = None
            self._free_to_pool()

    def _unload_encoder(self) -> None:
        if self.encoder_model is not None:
            self.encoder_model = None
            self.encoder_key = None
            self.encoder_pad_mod = None
            self._free_to_pool()

    def unload(self, targets: list[str] | None = None) -> dict[str, Any]:
        req = set(targets or ["all"])
        if "all" in req:
            self.t5 = None
            self.prompt_cache.clear()
            self._unload_dit()
            self._unload_decoder()
            self._unload_encoder()
            self._free_to_pool()
        else:
            if "t5" in req:
                self.t5 = None
                self.prompt_cache.clear()
            if "dit" in req:
                self._unload_dit()
            if "decoder" in req:
                self._unload_decoder()
            if "encoder" in req:
                self._unload_encoder()
            self._free_to_pool()
        return self.status_payload()

    def status_payload(self) -> dict[str, Any]:
        return {
            "pid": os.getpid(),
            "device": "mlx",
            "t5_loaded": self.t5 is not None,
            "loaded_dit": self.dit_key[0] if self.dit_key else None,
            "loaded_dit_dtype": self.dit_key[1] if self.dit_key else None,
            "loaded_decoder": self.decoder_key[0] if self.decoder_key else None,
            "loaded_decoder_dtype": self.decoder_key[1] if self.decoder_key else None,
            "loaded_encoder": self.encoder_key,
            "prompt_cache_entries": len(self.prompt_cache),
            "prompt_cache_hits": self.prompt_cache.hits,
            "prompt_cache_misses": self.prompt_cache.misses,
            "compiled_graphs": len(self._compiled_steps),
            "active_memory_bytes": self._active_mem_bytes(),
            "system_memory_gb": round(self._total_ram_gb, 1),
            "keep_encoder": self._keep_encoder,
            "safetensors_cache": self.safetensors_cache,
        }

    # -- Weight loading + optional safetensors mmap cache --------------------

    def _load_weight_dict(self, src_path: Path) -> tuple[dict[str, Any], bool]:
        mx = self.mx
        if self.safetensors_cache and src_path.suffix == ".npz":
            try:
                st = src_path.stat()
                self.safetensors_cache_dir.mkdir(parents=True, exist_ok=True)
                st_path = self.safetensors_cache_dir / f"{src_path.stem}_{st.st_size}_{st.st_mtime_ns}.safetensors"
                if st_path.is_file():
                    try:
                        return dict(mx.load(str(st_path))), True
                    except Exception:
                        try:
                            st_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                raw = dict(mx.load(str(src_path)))
                tmp_path = self.safetensors_cache_dir / f".{st_path.name}.{os.getpid()}.tmp.safetensors"
                try:
                    mx.save_safetensors(str(tmp_path), raw)
                    os.replace(tmp_path, st_path)
                except Exception:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                return raw, False
            except OSError:
                pass
        return dict(mx.load(str(src_path))), False

    def _dtype_from_name(self, name: str):
        mx = self.mx
        return {
            "fp32": mx.float32,
            "fp16": mx.float16,
            "bf16": mx.bfloat16,
        }[name]

    def ensure_t5(self) -> tuple[float, bool]:
        if self.t5 is not None:
            return 0.0, True
        from models.defs.t5gemma_mlx import T5Gemma

        t0 = time.perf_counter()
        t5_path = resolve_weight_path(self.mlx_dir, T5GEMMA_NPZ_REL)
        self.t5 = T5Gemma.from_npz(str(t5_path))
        return (time.perf_counter() - t0) * 1000.0, False

    def encode_prompt_cached(self, prompt: str) -> tuple[Any, Any, float, bool]:
        cached = self.prompt_cache.get(prompt)
        if cached is not None:
            return cached[0], cached[1], 0.0, True
        load_ms, _ = self.ensure_t5()
        t0 = time.perf_counter()
        embeds, mask = self.t5.encode([prompt], max_len=256)
        self.mx.eval(embeds, mask)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        self.prompt_cache.put(prompt, (embeds, mask))
        return embeds, mask, load_ms + enc_ms, False

    def ensure_dit(self, dit_name: str, dit_dtype_name: str = "fp16") -> tuple[float, bool]:
        if dit_name not in DIT_CHOICES:
            raise ValueError(f"unknown MLX DiT model: {dit_name}")
        dtype_name = "fp32" if dit_dtype_name == "fp32" else "fp16"
        key = (dit_name, dtype_name)
        if self.dit_key == key and self.dit_model is not None:
            return 0.0, True

        t0 = time.perf_counter()
        # Free previous DiT cleanly BEFORE loading the replacement so two DiTs never coexist.
        self._unload_dit()

        from models.defs.sa3_pipeline import SecondsTotalEmbedder

        cfg = DIT_CHOICES[dit_name]
        ckpt_path = resolve_weight_path(self.mlx_dir, cfg["ckpt"])
        mod = importlib.import_module(cfg["loader"])
        dtype = self._dtype_from_name(dtype_name)

        # Single-pass load of DiT weights + baked cond.* tensors.
        raw, _cache_hit = self._load_weight_dict(ckpt_path)
        pad = raw.pop("cond.padding_embedding").astype(self.mx.float32)
        sec_w = raw.pop("cond.seconds_total_weight").astype(self.mx.float32)
        sec_b = raw.pop("cond.seconds_total_bias").astype(self.mx.float32)
        embedder = SecondsTotalEmbedder(sec_w, sec_b, min_val=0.0, max_val=384.0, fourier_dim=256)

        dit_weights = [
            (k, v.astype(dtype))
            for k, v in raw.items()
            if not k.startswith("cond.")
        ]
        del raw

        model = mod.DiT(T_lat=1)
        model.load_weights(dit_weights, strict=False)
        del dit_weights
        self._free_to_pool()
        self.mx.eval(model.parameters(), pad, sec_w, sec_b)

        # Precompute step-invariant default local_add_cond zero embeddings [1, 1, E] per layer.
        zero_tok = self.mx.zeros((1, 1, mod.LOCAL_ADD_COND_DIM), dtype=dtype)
        default_locals = [layer.to_local_embed(zero_tok) for layer in model.transformer.layers]
        self.mx.eval(*default_locals)

        self.dit_key = key
        self.dit_model = model
        self.dit_mod = mod
        self.dit_is_medium = dit_name == "medium"
        self.padding_emb = pad
        self.secs_embedder = embedder
        self.default_local_embeds = default_locals
        self._compiled_steps.clear()
        return (time.perf_counter() - t0) * 1000.0, False

    def ensure_decoder(self, decoder_name: str, same_l_dtype: str | None = None) -> tuple[float, bool]:
        if decoder_name not in DECODER_CHOICES:
            raise ValueError(f"unknown MLX decoder: {decoder_name}")
        # SAME-S strictly requires FP32 (FP16 catastrophically cancels in diff attn).
        eff_dtype_name = (
            "fp32"
            if decoder_name == "same-s"
            else parse_same_l_dtype(same_l_dtype or self.default_same_l_dtype)
        )
        key = (decoder_name, eff_dtype_name)
        if self.decoder_key == key and self.decoder_model is not None:
            return 0.0, True

        t0 = time.perf_counter()
        self._unload_decoder()

        spec = DECODER_CHOICES[decoder_name]
        weights_path = resolve_weight_path(self.mlx_dir, spec[3])
        mod = importlib.import_module(spec[0])
        eff_dtype = self._dtype_from_name(eff_dtype_name)

        raw, _cache_hit = self._load_weight_dict(weights_path)
        if decoder_name == "same-l":
            model = mod.SAMELDecoder()
            if "mapping.weight" in raw:
                w = raw["mapping.weight"]
                if w.ndim == 3 and w.shape[-1] == 1:
                    raw["mapping.weight"] = w.reshape(w.shape[0], w.shape[1])
        else:
            model = mod.SAMESDecoder()
            if "mapping.weight" in raw:
                w = raw["mapping.weight"]
                if w.ndim == 3 and w.shape[1] == mod.DIM and w.shape[2] == 3:
                    raw["mapping.weight"] = w.transpose(0, 2, 1)

        weights = [(k, v.astype(eff_dtype)) for k, v in raw.items()]
        del raw
        model.load_weights(weights, strict=False)
        del weights
        self._free_to_pool()
        self.mx.eval(model.parameters())

        self.decoder_key = key
        self.decoder_model = model
        self.decoder_chunk_fn = getattr(mod, spec[1])
        self.decoder_chunk_cfg = spec[2]
        return (time.perf_counter() - t0) * 1000.0, False

    def ensure_encoder(self, decoder_name: str) -> tuple[float, bool]:
        if decoder_name not in ENCODER_CHOICES:
            raise ValueError(f"unknown MLX encoder: {decoder_name}")
        if self.encoder_key == decoder_name and self.encoder_model is not None:
            return 0.0, True

        t0 = time.perf_counter()
        self._unload_encoder()

        spec = ENCODER_CHOICES[decoder_name]
        weights_path = resolve_weight_path(self.mlx_dir, spec[2])
        mod = importlib.import_module(spec[0])

        raw, _cache_hit = self._load_weight_dict(weights_path)
        model = mod.SAMELEncoder() if decoder_name == "same-l" else mod.SAMESEncoder()
        if "mapping.weight" in raw:
            w = raw["mapping.weight"]
            if w.ndim == 3:
                raw["mapping.weight"] = w.reshape(w.shape[0], -1)

        # Encoder always runs in FP32 (softnorm-bottleneck sensitive).
        weights = [(k, v.astype(self.mx.float32)) for k, v in raw.items()]
        del raw
        model.load_weights(weights, strict=False)
        del weights
        self._free_to_pool()
        self.mx.eval(model.parameters())

        self.encoder_key = decoder_name
        self.encoder_model = model
        self.encoder_pad_mod = spec[1]
        return (time.perf_counter() - t0) * 1000.0, False

    # -- Hoisted & compiled DiT step builders --------------------------------

    def _precompute_cross_kv(self, context: Any) -> list[Any]:
        """Precompute per-layer cross-attention KV projections (+ k_norm) ONCE per request."""
        mx = self.mx
        mod = self.dit_mod
        B, Tc, _ = context.shape
        H, D = mod.NUM_HEADS, mod.HEAD_DIM
        kv_flat: list[Any] = []
        if self.dit_is_medium:
            for layer in self.dit_model.transformer.layers:
                ca = layer.cross_attn
                k, k_diff, v = mx.split(ca.to_kv(context), 3, axis=-1)
                k = ca.k_norm(k.reshape(B, Tc, H, D).transpose(0, 2, 1, 3))
                k_diff = ca.k_norm(k_diff.reshape(B, Tc, H, D).transpose(0, 2, 1, 3))
                v = v.reshape(B, Tc, H, D).transpose(0, 2, 1, 3)
                # Batched differential SDPA layout: [B, 2*H, Tc, D]
                kv_flat.append(mx.concatenate([k, k_diff], axis=1))
                kv_flat.append(mx.concatenate([v, v], axis=1))
        else:
            for layer in self.dit_model.transformer.layers:
                ca = layer.cross_attn
                k, v = mx.split(ca.to_kv(context), 2, axis=-1)
                k = ca.k_norm(k.reshape(B, Tc, H, D).transpose(0, 2, 1, 3))
                v = v.reshape(B, Tc, H, D).transpose(0, 2, 1, 3)
                kv_flat.append(k)
                kv_flat.append(v)
        return kv_flat

    def _expand_kv_for_batch(
        self,
        kv_cond: list[Any],
        kv_uncond: list[Any] | None,
        batch_size: int,
    ) -> list[Any]:
        mx = self.mx
        out: list[Any] = []
        if kv_uncond is None:
            if batch_size == 1:
                return kv_cond
            for arr in kv_cond:
                out.append(mx.broadcast_to(arr, (batch_size, arr.shape[1], arr.shape[2], arr.shape[3])))
            return out
        for c_arr, u_arr in zip(kv_cond, kv_uncond):
            if batch_size == 1:
                out.append(mx.concatenate([c_arr, u_arr], axis=0))
            else:
                shape = (batch_size, c_arr.shape[1], c_arr.shape[2], c_arr.shape[3])
                out.append(mx.concatenate([mx.broadcast_to(c_arr, shape), mx.broadcast_to(u_arr, shape)], axis=0))
        return out

    def _build_step_fn(self) -> Callable[..., Any]:
        mx = self.mx
        nn = self.nn
        model = self.dit_model
        tr = model.transformer
        mod = self.dit_mod
        H = mod.NUM_HEADS
        D = mod.HEAD_DIM
        E = mod.EMBED_DIM
        M = mod.NUM_MEMORY_TOKENS
        ROPE = mod.ROPE_DIMS
        scale = D ** -0.5

        if self.dit_is_medium:

            def medium_step(x_in, t_in, g_pre, kv_flat, local_flat):
                B, _, T = x_in.shape
                # Compute ExpoFourierFeatures in fp32 (exact phase for high frequencies),
                # then cast features to x_in.dtype so transformer activations stay fp16.
                tf = model.timestep_features(t_in).astype(x_in.dtype)
                t_emb = model.to_timestep_embed[2](nn.silu(model.to_timestep_embed[0](tf)))
                g = tr.global_cond_embedder[2](nn.silu(tr.global_cond_embedder[0](g_pre + t_emb)))

                x_lc = x_in.transpose(0, 2, 1)
                h = tr.project_in(model.preprocess_conv(x_lc) + x_lc)
                mem = mx.broadcast_to(tr.memory_tokens[None], (B, M, E))
                h = mx.concatenate([mem, h], axis=1)
                Tx = M + T

                for idx, layer in enumerate(tr.layers):
                    ss = (layer.to_scale_shift_gate + g)[:, None, :]
                    s_s, sh_s, g_s, s_f, sh_f, g_f = mx.split(ss, 6, axis=-1)

                    # Self-attention (batched differential SDPA)
                    res = h
                    s = layer.pre_norm(h) * (1 + s_s) + sh_s
                    sa = layer.self_attn
                    q, k, v, qd, kd = mx.split(sa.to_qkv(s), 5, axis=-1)
                    q = mx.fast.rope(
                        sa.q_norm(q.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)),
                        ROPE, traditional=False, base=10000.0, scale=1.0, offset=0,
                    )
                    k = mx.fast.rope(
                        sa.k_norm(k.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)),
                        ROPE, traditional=False, base=10000.0, scale=1.0, offset=0,
                    )
                    v = v.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)
                    qd = mx.fast.rope(
                        sa.q_norm(qd.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)),
                        ROPE, traditional=False, base=10000.0, scale=1.0, offset=0,
                    )
                    kd = mx.fast.rope(
                        sa.k_norm(kd.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)),
                        ROPE, traditional=False, base=10000.0, scale=1.0, offset=0,
                    )
                    sa_out = mx.fast.scaled_dot_product_attention(
                        mx.concatenate([q, qd], axis=1),
                        mx.concatenate([k, kd], axis=1),
                        mx.concatenate([v, v], axis=1),
                        scale=scale,
                    )
                    o1, o2 = mx.split(sa_out, 2, axis=1)
                    h = res + sa.to_out((o1 - o2).transpose(0, 2, 1, 3).reshape(B, Tx, E)) * mx.sigmoid(1 - g_s)

                    # Cross-attention (hoisted KV + batched differential SDPA)
                    ca = layer.cross_attn
                    cq, cqd = mx.split(ca.to_q(layer.cross_attend_norm(h)), 2, axis=-1)
                    cq = ca.q_norm(cq.reshape(B, Tx, H, D).transpose(0, 2, 1, 3))
                    cqd = ca.q_norm(cqd.reshape(B, Tx, H, D).transpose(0, 2, 1, 3))
                    ca_out = mx.fast.scaled_dot_product_attention(
                        mx.concatenate([cq, cqd], axis=1),
                        kv_flat[2 * idx],
                        kv_flat[2 * idx + 1],
                        scale=scale,
                    )
                    co1, co2 = mx.split(ca_out, 2, axis=1)
                    h = h + ca.to_out((co1 - co2).transpose(0, 2, 1, 3).reshape(B, Tx, E))

                    # Hoisted local embedding (added only to non-memory tokens)
                    h = mx.concatenate([h[:, :M, :], h[:, M:, :] + local_flat[idx]], axis=1)

                    # FeedForward
                    res = h
                    f = layer.ff(layer.ff_norm(h) * (1 + s_f) + sh_f)
                    h = res + f * mx.sigmoid(1 - g_f)

                h = tr.project_out(h[:, M:, :])
                return (model.postprocess_conv(h) + h).transpose(0, 2, 1)

            return medium_step

        def small_step(x_in, t_in, g_pre, kv_flat, local_flat):
            B, _, T = x_in.shape
            tf = model.timestep_features(t_in).astype(x_in.dtype)
            t_emb = model.to_timestep_embed[2](nn.silu(model.to_timestep_embed[0](tf)))
            g = tr.global_cond_embedder[2](nn.silu(tr.global_cond_embedder[0](g_pre + t_emb)))

            x_lc = x_in.transpose(0, 2, 1)
            h = tr.project_in(model.preprocess_conv(x_lc) + x_lc)
            mem = mx.broadcast_to(tr.memory_tokens[None], (B, M, E))
            h = mx.concatenate([mem, h], axis=1)
            Tx = M + T

            for idx, layer in enumerate(tr.layers):
                ss = (layer.to_scale_shift_gate + g)[:, None, :]
                s_s, sh_s, g_s, s_f, sh_f, g_f = mx.split(ss, 6, axis=-1)

                res = h
                s = layer.pre_norm(h) * (1 + s_s) + sh_s
                sa = layer.self_attn
                q, k, v = mx.split(sa.to_qkv(s), 3, axis=-1)
                q = mx.fast.rope(
                    sa.q_norm(q.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)),
                    ROPE, traditional=False, base=10000.0, scale=1.0, offset=0,
                )
                k = mx.fast.rope(
                    sa.k_norm(k.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)),
                    ROPE, traditional=False, base=10000.0, scale=1.0, offset=0,
                )
                v = v.reshape(B, Tx, H, D).transpose(0, 2, 1, 3)
                sa_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
                h = res + sa.to_out(sa_out.transpose(0, 2, 1, 3).reshape(B, Tx, E)) * mx.sigmoid(1 - g_s)

                ca = layer.cross_attn
                cq = ca.q_norm(ca.to_q(layer.cross_attend_norm(h)).reshape(B, Tx, H, D).transpose(0, 2, 1, 3))
                ca_out = mx.fast.scaled_dot_product_attention(
                    cq, kv_flat[2 * idx], kv_flat[2 * idx + 1], scale=scale
                )
                h = h + ca.to_out(ca_out.transpose(0, 2, 1, 3).reshape(B, Tx, E))

                h = mx.concatenate([h[:, :M, :], h[:, M:, :] + local_flat[idx]], axis=1)

                res = h
                f = layer.ff(layer.ff_norm(h) * (1 + s_f) + sh_f)
                h = res + f * mx.sigmoid(1 - g_f)

            h = tr.project_out(h[:, M:, :])
            return (model.postprocess_conv(h) + h).transpose(0, 2, 1)

        return small_step

    def _get_step_fn(self, b_eff: int, t_lat: int, has_local_cond: bool) -> Callable[..., Any]:
        key = (self.dit_key, b_eff, t_lat, has_local_cond, self.enable_compile)
        fn = self._compiled_steps.get(key)
        if fn is not None:
            self._compiled_steps.move_to_end(key)
            return fn
        base_fn = self._build_step_fn()
        fn = self.mx.compile(base_fn) if self.enable_compile else base_fn
        self._compiled_steps[key] = fn
        while len(self._compiled_steps) > 16:
            self._compiled_steps.popitem(last=False)
        return fn

    def _max_micro_batch(self, t_lat: int, use_cfg: bool) -> int:
        if self._total_ram_gb and self._total_ram_gb <= self._low_mem_threshold_gb + 0.5:
            return 1
        if t_lat > 160:
            return 1
        if use_cfg or t_lat > 96:
            return 2
        return 4

    # -- Operations ----------------------------------------------------------

    def handle_load_model(self, req: dict[str, Any]) -> dict[str, Any]:
        self._last_activity = time.monotonic()
        dit_name = str(req["dit"])
        decoder_name = str(req.get("decoder") or DIT_CHOICES[dit_name]["default_decoder"])
        dit_dtype = str(req.get("dit_dtype") or "fp16")
        same_l_dtype = req.get("same_l_dtype")
        load_encoder = bool(req.get("load_encoder", False))

        t0 = time.perf_counter()
        t5_ms, t5_hit = self.ensure_t5()
        dit_ms, dit_hit = self.ensure_dit(dit_name, dit_dtype)
        dec_ms, dec_hit = self.ensure_decoder(decoder_name, same_l_dtype)
        enc_ms, enc_hit = (self.ensure_encoder(decoder_name) if load_encoder else (0.0, False))
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "loaded",
            "dit": dit_name,
            "decoder": decoder_name,
            "timings_ms": {
                "t5_load": round(t5_ms, 2),
                "dit_load": round(dit_ms, 2),
                "decoder_load": round(dec_ms, 2),
                "encoder_load": round(enc_ms, 2),
                "total": round(total_ms, 2),
            },
            "cache_hits": {
                "t5": t5_hit,
                "dit": dit_hit,
                "decoder": dec_hit,
                "encoder": enc_hit,
            },
            **self.status_payload(),
        }

    def handle_generate(self, req: dict[str, Any]) -> dict[str, Any]:
        self._last_activity = time.monotonic()
        self.reset_cancel()
        self._reset_peak_mem()

        from models.defs.sa3_pipeline import (
            apply_prompt_padding,
            build_pingpong_schedule,
            patched_decode,
        )

        mx = self.mx
        nn = self.nn

        dit_name = str(req["dit"])
        if dit_name not in DIT_CHOICES:
            raise ValueError(f"unknown MLX DiT model: {dit_name}")
        decoder_name = str(req.get("decoder") or DIT_CHOICES[dit_name]["default_decoder"])
        if decoder_name not in DECODER_CHOICES:
            raise ValueError(f"unknown MLX decoder: {decoder_name}")

        prompt = str(req.get("prompt", ""))
        negative_prompt = req.get("negative_prompt") or None
        seconds = float(req.get("seconds", 4.0))
        steps = int(req.get("steps", 8))
        cfg = float(req.get("cfg", 1.0))
        apg = float(req.get("apg", 1.0))
        sigma_max = float(req.get("init_noise_level", 1.0))
        dit_dtype_name = "fp32" if str(req.get("dit_dtype") or "fp16") == "fp32" else "fp16"
        dit_dtype = self._dtype_from_name(dit_dtype_name)
        same_l_dtype = req.get("same_l_dtype")
        output_subtype = parse_output_subtype(req.get("output_subtype") or self.default_output_subtype)
        init_audio_path = req.get("init_audio") or None
        raw_ranges = req.get("inpaint_ranges") or None
        restore_context = bool(req.get("restore_context", True))
        cancel_file = req.get("cancel_file") or None

        seeds = [int(s) for s in (req.get("seeds") or [int(req.get("seed", 0))])]
        outputs = [str(p) for p in (req.get("outputs") or [str(req.get("out", "out.wav"))])]
        if len(seeds) != len(outputs) or not seeds:
            raise ValueError("seeds and outputs must be non-empty lists of equal length")
        if steps < 1:
            raise ValueError(f"steps must be >= 1 (got {steps})")
        if seconds <= 0.0:
            raise ValueError(f"seconds must be > 0 (got {seconds})")
        if sigma_max < MIN_SIGMA:
            raise ValueError(f"init_noise_level={sigma_max} is below minimum {MIN_SIGMA}")

        t_wall0 = time.perf_counter()
        written_outputs: list[Path] = []
        timings: dict[str, float] = {}

        t_lat = compute_t_lat(seconds, decoder_name)
        inpaint_spans: list[tuple[int, int]] = []
        if raw_ranges:
            if not init_audio_path:
                raise ValueError("inpaint_ranges requires init_audio")
            inpaint_spans = compute_inpaint_latent_spans(raw_ranges, seconds=seconds, t_lat=t_lat)

        try:
            self._check_cancelled(cancel_file)

            # 1. Text encoding (cached via LRU)
            embeds, mask, t5_ms, t5_hit = self.encode_prompt_cached(prompt)
            neg_hit = True
            neg_embeds = neg_mask = None
            if cfg != 1.0 and negative_prompt:
                neg_embeds, neg_mask, neg_ms, neg_hit = self.encode_prompt_cached(negative_prompt)
                t5_ms += neg_ms
            timings["t5_ms"] = round(t5_ms, 2)
            self._check_cancelled(cancel_file)

            # 2. Ensure DiT (+ baked conditioner) is resident (single-pass load!)
            dit_load_ms, dit_hit = self.ensure_dit(dit_name, dit_dtype_name)
            timings["dit_load_ms"] = round(dit_load_ms, 2)
            self._check_cancelled(cancel_file)

            # 3. Conditioning + hoisted DiT projections (computed ONCE per request)
            t0 = time.perf_counter()
            embeds_cast = embeds.astype(dit_dtype)
            embeds_padded = apply_prompt_padding(embeds_cast, mask, self.padding_emb.astype(dit_dtype))
            seconds_embed = self.secs_embedder(seconds).astype(dit_dtype)  # (1, 1, 768)
            cross_attn_raw = mx.concatenate([embeds_padded, seconds_embed], axis=1)  # (1, 257, 768)
            global_cond_raw = seconds_embed[:, 0, :]  # (1, 768)

            null_cross_raw = None
            if cfg != 1.0:
                if neg_embeds is not None and neg_mask is not None:
                    neg_padded = apply_prompt_padding(
                        neg_embeds.astype(dit_dtype), neg_mask, self.padding_emb.astype(dit_dtype)
                    )
                    null_cross_raw = mx.concatenate([neg_padded, seconds_embed], axis=1)
                else:
                    null_cross_raw = mx.zeros_like(cross_attn_raw)

            # Hoist to_cond_embed, to_global_embed, and per-layer cross-attn KV once!
            m_dit = self.dit_model
            context_cond = m_dit.to_cond_embed[2](nn.silu(m_dit.to_cond_embed[0](cross_attn_raw)))
            g_pre = m_dit.to_global_embed[2](nn.silu(m_dit.to_global_embed[0](global_cond_raw)))
            kv_cond = self._precompute_cross_kv(context_cond)
            kv_uncond = None
            if null_cross_raw is not None:
                context_uncond = m_dit.to_cond_embed[2](nn.silu(m_dit.to_cond_embed[0](null_cross_raw)))
                kv_uncond = self._precompute_cross_kv(context_uncond)
                mx.eval(g_pre, *kv_cond, *kv_uncond)
            else:
                mx.eval(g_pre, *kv_cond)
            timings["cond_hoist_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._check_cancelled(cancel_file)

            # 4. Optional init_audio encoding (audio-to-audio / inpaint / continue)
            init_latents = None
            source_audio_np: np.ndarray | None = None
            local_flat: list[Any] = self.default_local_embeds  # type: ignore[assignment]
            paste_back_mask = None
            has_local_cond = False

            if init_audio_path:
                enc_load_ms, _enc_hit = self.ensure_encoder(decoder_name)
                timings["encoder_load_ms"] = round(enc_load_ms, 2)
                self._check_cancelled(cancel_file)

                t0 = time.perf_counter()
                source_audio_np = read_audio_44k(init_audio_path)  # (2, N_orig) float32
                target_samples = t_lat * SAMPLES_PER_LATENT
                if source_audio_np.shape[-1] >= target_samples:
                    enc_in_np = source_audio_np[:, :target_samples]
                else:
                    pad = target_samples - source_audio_np.shape[-1]
                    enc_in_np = np.pad(source_audio_np, ((0, 0), (0, pad)), mode="constant")
                patches_np = patch_audio(enc_in_np[None, ...], patch_size=256)
                if patches_np.shape[-1] % self.encoder_pad_mod != 0:
                    raise ValueError(
                        f"T_audio_patches={patches_np.shape[-1]} not divisible by {self.encoder_pad_mod}"
                    )
                init_latents_f32 = self.encoder_model(mx.array(patches_np))
                mx.eval(init_latents_f32)
                init_latents = init_latents_f32.astype(dit_dtype)
                timings["encode_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

                # Release encoder cleanly on <=16 GB Macs (or when ORAM_MLX_KEEP_ENCODER=0).
                if not self._keep_encoder:
                    self._unload_encoder()

                if inpaint_spans:
                    t_loc0 = time.perf_counter()
                    mask_np = build_inpaint_mask_np(inpaint_spans, t_lat)
                    mask_arr = mx.array(mask_np)
                    masked_input = init_latents_f32 * mask_arr
                    local_add_cond = (
                        mx.concatenate([mask_arr, masked_input], axis=1)
                        .transpose(0, 2, 1)
                        .astype(dit_dtype)
                    )
                    # Hoist per-layer to_local_embed ONCE before the diffusion loop!
                    local_flat = [
                        layer.to_local_embed(local_add_cond)
                        for layer in self.dit_model.transformer.layers
                    ]
                    mx.eval(*local_flat)
                    paste_back_mask = mask_arr.astype(dit_dtype)
                    has_local_cond = True
                    timings["local_hoist_ms"] = round((time.perf_counter() - t_loc0) * 1000.0, 2)

                self._check_cancelled(cancel_file)

            # 5. DiT pingpong sampling (micro-batched for multi-variation runs)
            sigmas = build_pingpong_schedule(steps, sigma_max=sigma_max, use_logsnr_shift=True)
            sigmas_py = [float(s) for s in np.array(sigmas)]
            use_cfg = cfg != 1.0
            max_mb = 1 if init_audio_path else self._max_micro_batch(t_lat, use_cfg)

            t_sample0 = time.perf_counter()
            all_latents: list[Any] = []

            for batch_start in range(0, len(seeds), max_mb):
                batch_seeds = seeds[batch_start : batch_start + max_mb]
                B = len(batch_seeds)
                B_eff = 2 * B if use_cfg else B
                step_fn = self._get_step_fn(B_eff, t_lat, has_local_cond)
                kv_batch = self._expand_kv_for_batch(kv_cond, kv_uncond, B)
                mx.eval(*kv_batch)

                pure_list = [
                    mx.random.normal((1, 256, t_lat), dtype=dit_dtype, key=mx.random.key(s))
                    for s in batch_seeds
                ]
                pure_noise = pure_list[0] if B == 1 else mx.concatenate(pure_list, axis=0)
                if init_latents is not None and not inpaint_spans:
                    x = init_latents * (1.0 - sigma_max) + pure_noise * sigma_max
                else:
                    x = pure_noise
                mx.eval(x)

                step_keys = [mx.random.key(s + 1) for s in batch_seeds]
                num_steps = len(sigmas_py) - 1
                for i in range(num_steps):
                    self._check_cancelled(cancel_file)
                    t_curr = sigmas[i]
                    t_next = sigmas[i + 1]
                    t_next_val = sigmas_py[i + 1]
                    # Keep timestep t in fp32 so ExpoFourierFeatures (max_freq=10000)
                    # never suffers fp16 phase quantization.
                    t_tensor = mx.broadcast_to(t_curr.astype(mx.float32), (B,))

                    if not use_cfg:
                        v = step_fn(x, t_tensor, g_pre, kv_batch, local_flat)
                    else:
                        x2 = mx.concatenate([x, x], axis=0)
                        t2 = mx.concatenate([t_tensor, t_tensor], axis=0)
                        v_batched = step_fn(x2, t2, g_pre, kv_batch, local_flat)
                        cond_v, uncond_v = mx.split(v_batched, 2, axis=0)
                        sigma = t_tensor.reshape(-1, 1, 1).astype(mx.float32)
                        x32 = x.astype(mx.float32)
                        cond_d = x32 - cond_v.astype(mx.float32) * sigma
                        uncond_d = x32 - uncond_v.astype(mx.float32) * sigma
                        diff = cond_d - uncond_d
                        if apg <= 0.0:
                            cfg_diff = diff
                        else:
                            norm = mx.sqrt((cond_d * cond_d).sum(axis=(-2, -1), keepdims=True))
                            unit = cond_d / mx.maximum(norm, 1e-8)
                            parallel = (diff * unit).sum(axis=(-2, -1), keepdims=True) * unit
                            diff_orth = diff - parallel
                            cfg_diff = (
                                diff_orth
                                if apg >= 1.0
                                else (apg * diff_orth + (1.0 - apg) * diff)
                            )
                        cfg_d = cond_d + (cfg - 1.0) * cfg_diff
                        v = ((x32 - cfg_d) / sigma).astype(x.dtype)

                    denoised = x - t_curr.astype(x.dtype) * v
                    if i < num_steps - 1 and t_next_val > 0.0:
                        noises = []
                        for bi in range(B):
                            step_keys[bi], sub = mx.random.split(step_keys[bi])
                            noises.append(mx.random.normal((1, 256, t_lat), dtype=x.dtype, key=sub))
                        step_noise = noises[0] if B == 1 else mx.concatenate(noises, axis=0)
                        x = (1.0 - t_next).astype(x.dtype) * denoised + t_next.astype(x.dtype) * step_noise
                    else:
                        x = denoised
                    mx.eval(x)

                if paste_back_mask is not None and init_latents is not None:
                    x = init_latents * paste_back_mask + x * (1.0 - paste_back_mask)
                    mx.eval(x)

                for bi in range(B):
                    all_latents.append(x[bi : bi + 1])

            timings["dit_sample_ms"] = round((time.perf_counter() - t_sample0) * 1000.0, 2)
            self._check_cancelled(cancel_file)

            # 6. Decode latents -> audio patches -> unpatch -> write WAV
            dec_load_ms, dec_hit = self.ensure_decoder(decoder_name, same_l_dtype)
            timings["decoder_load_ms"] = round(dec_load_ms, 2)
            self._check_cancelled(cancel_file)

            dec_dtype = self._dtype_from_name(self.decoder_key[1])  # type: ignore[index]
            chunk, ovl = self.decoder_chunk_cfg  # type: ignore[misc]
            kernel = chunk + 2 * ovl
            requested_samples = max(1, int(round(seconds * SAMPLE_RATE)))

            t_dec_total = 0.0
            t_io_total = 0.0
            decode_mode = ""
            actual_subtype = output_subtype
            peaks: list[float] = []

            for lat_item, out_file in zip(all_latents, outputs):
                self._check_cancelled(cancel_file)
                t_d0 = time.perf_counter()
                lat_dec = lat_item.astype(dec_dtype)
                if decoder_name == "same-l":
                    # SAME-L has NO even-length constraint: un-chunked for ANY T_lat <= 144!
                    if T_is_chunked := (t_lat > kernel):
                        patches = self.decoder_chunk_fn(self.decoder_model, lat_dec, chunk, ovl)
                        decode_mode = f"chunked (chunk={chunk}, ovl={ovl})"
                    else:
                        patches = self.decoder_model(lat_dec)
                        decode_mode = "un-chunked"
                    _ = T_is_chunked
                else:
                    # SAME-S requires even T_lat for un-chunked decode.
                    if t_lat > kernel:
                        patches = self.decoder_chunk_fn(self.decoder_model, lat_dec, chunk, ovl)
                        decode_mode = f"chunked (chunk={chunk}, ovl={ovl})"
                    elif t_lat % 2 == 0:
                        patches = self.decoder_model(lat_dec)
                        decode_mode = "un-chunked"
                    else:
                        patches = self.decoder_chunk_fn(self.decoder_model, lat_dec, 2, 2)
                        decode_mode = "chunked (chunk=2, ovl=2)"

                audio = patched_decode(patches, patch_size=256, channels=2)
                mx.eval(audio)
                t_dec_total += (time.perf_counter() - t_d0) * 1000.0

                self._check_cancelled(cancel_file)
                t_io0 = time.perf_counter()
                audio_np = np.array(audio.astype(mx.float32))[0]  # (2, t_lat * 4096)
                if audio_np.shape[-1] > requested_samples:
                    audio_np = audio_np[..., :requested_samples]
                if not np.isfinite(audio_np).all():
                    n_bad = int((~np.isfinite(audio_np)).sum())
                    raise RuntimeError(
                        f"refusing to write WAV — audio contains {n_bad} non-finite samples (NaN/Inf)"
                    )
                if output_subtype != "FLOAT":
                    audio_np = np.clip(audio_np, -1.0, 1.0)
                if raw_ranges and restore_context and source_audio_np is not None:
                    audio_np = restore_context_samples(audio_np, source_audio_np, raw_ranges)
                peaks.append(float(np.abs(audio_np).max()) if audio_np.size else 0.0)
                actual_subtype = write_audio_44k(out_file, audio_np, subtype=output_subtype)
                written_outputs.append(Path(out_file))
                t_io_total += (time.perf_counter() - t_io0) * 1000.0

            timings["decode_ms"] = round(t_dec_total, 2)
            timings["io_ms"] = round(t_io_total, 2)
            timings["total_ms"] = round((time.perf_counter() - t_wall0) * 1000.0, 2)

            return {
                "outputs": outputs,
                "seeds": seeds,
                "timings_ms": timings,
                "metrics": {
                    "dit": dit_name,
                    "dit_dtype": dit_dtype_name,
                    "decoder": decoder_name,
                    "decoder_dtype": self.decoder_key[1] if self.decoder_key else "fp32",
                    "decode_mode": decode_mode,
                    "t_lat": t_lat,
                    "batch_size": len(seeds),
                    "micro_batch_size": min(len(seeds), max_mb),
                    "inpaint_range_count": len(inpaint_spans),
                    "output_subtype": actual_subtype,
                    "t5_cache_hit": bool(t5_hit and neg_hit),
                    "dit_cache_hit": dit_hit,
                    "decoder_cache_hit": dec_hit,
                    "peak_amplitude": round(max(peaks, default=0.0), 6),
                    "peak_memory_bytes": self._peak_mem_bytes(),
                    "active_memory_bytes": self._active_mem_bytes(),
                },
            }
        except _CancelledError:
            for p in written_outputs:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        except Exception:
            for p in written_outputs:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise


# ---------------------------------------------------------------------------
# Stdio JSON-line server loop
# ---------------------------------------------------------------------------


def _emit(out_stream, payload: dict[str, Any]) -> None:
    out_stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
    out_stream.flush()


def main(argv: list[str] | None = None) -> int:
    # Reserve stdout strictly for newline-delimited JSON protocol responses;
    # redirect any noisy prints from third-party libraries or vendored code to stderr.
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    parser = argparse.ArgumentParser(description="ORAM Resident MLX Worker")
    parser.add_argument("--mlx-dir", required=True, help="Path to optimized/mlx directory")
    parser.add_argument(
        "--idle-ttl",
        type=float,
        default=float(os.getenv("ORAM_MLX_IDLE_TTL_SECONDS", "600")),
        help="Seconds of idle time before unloading resident models (0 disables)",
    )
    args = parser.parse_args(argv)

    cache_dir_env = os.getenv("ORAM_MLX_SAFETENSORS_CACHE_DIR", "").strip()
    runtime = ResidentMLXRuntime(
        Path(args.mlx_dir),
        idle_ttl_seconds=args.idle_ttl,
        safetensors_cache=parse_bool_env("ORAM_MLX_SAFETENSORS_CACHE", default=False),
        safetensors_cache_dir=Path(cache_dir_env) if cache_dir_env else None,
        same_l_dtype=os.getenv("ORAM_MLX_SAME_L_DTYPE", "fp32"),
        enable_compile=parse_bool_env("ORAM_MLX_COMPILE", default=True),
        prompt_cache_size=int(os.getenv("ORAM_MLX_PROMPT_CACHE_SIZE", "32")),
        output_subtype=os.getenv("ORAM_MLX_OUTPUT_SUBTYPE", "PCM_24"),
    )

    def _on_cancel_signal(_signum, _frame) -> None:
        runtime.request_cancel()

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _on_cancel_signal)

    reader = _LineReader(sys.stdin.fileno())

    while True:
        idle_timeout = (
            runtime.idle_ttl_seconds
            if (runtime.idle_ttl_seconds > 0 and runtime.has_loaded_models())
            else None
        )
        raw_line = reader.readline(timeout=idle_timeout)
        if raw_line is None:
            # Idle TTL expired: unload resident weights and return memory to OS pool.
            sys.stderr.write(
                f"[mlx_resident_worker] idle TTL ({runtime.idle_ttl_seconds:.1f}s) expired; unloading models\n"
            )
            sys.stderr.flush()
            runtime.unload(["all"])
            continue
        if raw_line == b"":
            # Parent closed stdin: exit cleanly so no orphan process remains.
            runtime.unload(["all"])
            return 0

        text = raw_line.decode("utf-8", errors="replace").strip()
        if not text:
            continue

        req_id = None
        try:
            req = json.loads(text)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            req_id = req.get("id")
            op = str(req.get("op") or "").strip().lower()

            if op == "ping":
                _emit(proto_out, {"id": req_id, "ok": True, **runtime.status_payload()})
            elif op == "load_model":
                data = runtime.handle_load_model(req)
                _emit(proto_out, {"id": req_id, "ok": True, **data})
            elif op == "generate":
                data = runtime.handle_generate(req)
                _emit(proto_out, {"id": req_id, "ok": True, **data})
            elif op == "unload":
                data = runtime.unload(req.get("targets"))
                _emit(proto_out, {"id": req_id, "ok": True, **data})
            elif op == "shutdown":
                runtime.unload(["all"])
                _emit(proto_out, {"id": req_id, "ok": True, "status": "shutdown"})
                return 0
            else:
                raise ValueError(f"unknown op: {op!r}")
        except _CancelledError as exc:
            _emit(
                proto_out,
                {
                    "id": req_id,
                    "ok": False,
                    "cancelled": True,
                    "error": str(exc) or "job cancelled",
                },
            )
        except Exception as exc:
            _emit(
                proto_out,
                {
                    "id": req_id,
                    "ok": False,
                    "cancelled": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
            )


if __name__ == "__main__":
    raise SystemExit(main())
