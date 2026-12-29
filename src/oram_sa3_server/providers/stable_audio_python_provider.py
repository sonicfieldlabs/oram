from __future__ import annotations

import gc
import importlib.util
import inspect
import math
import os
from typing import Any

import numpy as np
import soundfile as sf

from oram_sa3_server.providers.base import AudioGenerationProvider
from oram_sa3_server.schemas import (
    AudioToAudioRequest,
    ContinueRequest,
    GenerateRequest,
    GenerationResult,
    InpaintRequest,
)


class StableAudioPythonProvider(AudioGenerationProvider):
    provider_id = "stable_audio_python"
    sample_rate = 44100

    def __init__(self, storage) -> None:
        super().__init__(storage)
        self.model: Any | None = None
        self._active_lora_key: tuple[str, tuple[str, ...]] | None = None
        self.current_dtype: str = "float32"

    def is_available(self) -> bool:
        available = importlib.util.find_spec("stable_audio_3") is not None
        if not available:
            self.last_error = (
                "stable_audio_3 is not importable. Run scripts/install_local_engine.sh --provider python."
            )
        else:
            self.last_error = None
        return available

    def list_models(self) -> list[str]:
        return [
            "small-music",
            "small-sfx",
            "medium",
            "small-music-base",
            "small-sfx-base",
            "medium-base",
        ]

    @staticmethod
    def _empty_device_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mps = getattr(torch, "mps", None)
            if (
                mps is not None
                and hasattr(mps, "empty_cache")
                and getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            ):
                mps.empty_cache()
        except Exception:
            pass

    def _release_model(self) -> None:
        if self.model is not None:
            self.model = None
            gc.collect()
            self._empty_device_cache()
        self.loaded_model_id = None
        self.loaded_loras.clear()
        self._active_lora_key = None
        self.current_dtype = "float32"

    def _apply_mps_precision(self, resolved_device: str) -> str:
        """On Apple Silicon MPS, cast DiT/conditioner to fp16/bf16 while keeping pretransform in fp32."""
        if resolved_device != "mps" or self.model is None:
            return "float32"
        raw = os.environ.get("ORAM_SA3_MPS_DTYPE", "float16").strip().lower()
        if raw in {"", "float32", "fp32", "off", "0", "false", "none"}:
            return "float32"
        try:
            import torch
        except ImportError:
            return "float32"

        dtype_map = {
            "float16": (torch.float16, "float16"),
            "fp16": (torch.float16, "float16"),
            "bfloat16": (torch.bfloat16, "bfloat16"),
            "bf16": (torch.bfloat16, "bfloat16"),
        }
        chosen = dtype_map.get(raw)
        if chosen is None:
            return "float32"
        target_dtype, label = chosen

        inner = getattr(self.model, "model", self.model)
        cast_any = False
        for attr in ("model", "dit", "conditioner"):
            module = getattr(inner, attr, None)
            if module is not None and hasattr(module, "to"):
                module.to(dtype=target_dtype)
                cast_any = True
        pretransform = getattr(inner, "pretransform", None)
        if pretransform is not None and hasattr(pretransform, "to"):
            pretransform.to(dtype=torch.float32)
        return label if cast_any else "float32"

    def load_model(self, model_id: str, device: str = "auto") -> dict:
        if model_id not in self.list_models():
            raise ValueError(f"unknown Stable Audio Python model: {model_id}")
        resolved_device = self._resolve_device(device)
        if (
            self.model is not None
            and self.loaded_model_id == model_id
            and self.current_device == resolved_device
            and not self.loaded_loras
        ):
            return {
                "provider": self.provider_id,
                "model": self.loaded_model_id,
                "device": self.current_device,
                "dtype": self.current_dtype,
                "status": "loaded",
                "detail": "model already loaded",
            }
        if not self.is_available():
            raise RuntimeError(self.last_error)

        # Free previous model weights and device allocator cache BEFORE loading
        # new weights to avoid peak-memory OOM during model switches.
        self._release_model()

        from stable_audio_3 import StableAudioModel

        self.model = StableAudioModel.from_pretrained(model_id, device=resolved_device)
        self.loaded_loras.clear()
        self.loaded_model_id = model_id
        self.current_device = resolved_device
        self._active_lora_key = (model_id, ())
        self.current_dtype = self._apply_mps_precision(resolved_device)
        self.last_error = None
        return {
            "provider": self.provider_id,
            "model": self.loaded_model_id,
            "device": self.current_device,
            "dtype": self.current_dtype,
            "status": "loaded",
        }

    def generate(self, request: GenerateRequest) -> GenerationResult:
        return self._generate_with_model(request, "text-to-audio")

    def audio_to_audio(self, request: AudioToAudioRequest) -> GenerationResult:
        return self._generate_with_model(request, "audio-to-audio")

    def inpaint(self, request: InpaintRequest) -> GenerationResult:
        return self._generate_with_model(request, "inpainting")

    def continue_audio(self, request: ContinueRequest) -> GenerationResult:
        ranges = [(request.source_duration, request.target_duration)]
        inpaint_request = InpaintRequest(
            **request.model_dump(
                exclude={"source_duration", "target_duration", "duration", "job_id"}
            ),
            inpaint_ranges=ranges,
            duration=request.target_duration,
            job_id=request.job_id,
        )
        return self._generate_with_model(inpaint_request, "continuation")

    def load_lora(self, paths: list[str]) -> dict:
        if self.model is None:
            raise RuntimeError("load a Stable Audio model before loading LoRAs")
        resolved_paths = [
            str(self.storage.resolve_existing_model_file_path(path, label="LoRA checkpoint"))
            for path in paths
        ]
        if not hasattr(self.model, "load_lora"):
            raise RuntimeError("Installed stable_audio_3 model does not expose load_lora().")

        loaded = self.model.load_lora(resolved_paths)
        for path in resolved_paths:
            if path not in self.loaded_loras:
                self.loaded_loras.append(path)
        if self.loaded_model_id is not None:
            self._active_lora_key = (self.loaded_model_id, tuple(self.loaded_loras))
        return {
            "status": "loaded",
            "provider": self.provider_id,
            "loaded_loras": self.loaded_loras,
            "detail": str(loaded) if loaded is not None else None,
        }

    def set_lora_strength(self, strength: float, lora_index: int | None = None) -> dict:
        if self.model is None:
            raise RuntimeError("load a Stable Audio model before setting LoRA strength")
        if not hasattr(self.model, "set_lora_strength"):
            raise RuntimeError(
                "Installed stable_audio_3 model does not expose set_lora_strength()."
            )

        self.model.set_lora_strength(strength, lora_index=lora_index)
        return {
            "status": "set",
            "provider": self.provider_id,
            "strength": strength,
            "lora_index": lora_index,
            "loaded_loras": self.loaded_loras,
        }

    def _is_cancelled(self, job_id: str | None) -> bool:
        if self.storage is None or not job_id:
            return False
        checker = getattr(self.storage, "is_job_cancelled", None)
        return checker(job_id) is True if callable(checker) else False

    @staticmethod
    def _supports_truncate_param(generate_fn: Any) -> bool:
        try:
            sig = inspect.signature(generate_fn)
        except (TypeError, ValueError):
            return False
        return "truncate_output_to_duration" in sig.parameters

    def _generate_with_model(self, request, mode: str) -> GenerationResult:
        job_id = request.job_id or self.storage.new_job(
            mode, request.model_dump(exclude={"job_id"})
        )
        ephemeral = bool(getattr(request, "ephemeral", False))
        if self._is_cancelled(job_id):
            result = GenerationResult(
                job_id=job_id,
                status="cancelled",
                error="job cancelled",
                provider=self.provider_id,
                model=request.model,
                mode=mode,
                ephemeral=ephemeral,
            )
            self.storage.record_result(result)
            return result

        resolved_loras = [
            (
                str(self.storage.resolve_existing_model_file_path(lora.path, label="LoRA checkpoint")),
                lora.strength,
            )
            for lora in request.lora
        ]
        requested_lora_paths = tuple(path for path, _ in resolved_loras)
        current_key = (self.loaded_model_id, tuple(self.loaded_loras))
        desired_key = (request.model, requested_lora_paths)

        # Reuse the loaded model + LoRA checkpoint when the exact same
        # (model_id, lora_paths) pair is requested; only reload when switching
        # base models or swapping/removing previously loaded LoRA checkpoints.
        need_reload = (
            self.model is None
            or self.loaded_model_id != request.model
            or (bool(self.loaded_loras) and current_key != desired_key)
        )
        if need_reload:
            device = self.current_device if self.current_device != "unknown" else "auto"
            self.load_model(request.model, device)

        for idx, (resolved_lora, strength) in enumerate(resolved_loras):
            if resolved_lora not in self.loaded_loras:
                self.load_lora([resolved_lora])
            effective_strength = 1.0 if strength is None else float(strength)
            lora_index = None if len(resolved_loras) == 1 else idx
            self.set_lora_strength(effective_strength, lora_index=lora_index)
        self._active_lora_key = (request.model, tuple(self.loaded_loras))

        seed = request.seed if request.seed >= 0 else self.storage.random_seed()
        count = request.batch_size if mode == "text-to-audio" else 1
        paths = self.storage.reserve_paths(request=request, mode=mode, job_id=job_id, count=count)

        kwargs = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt or None,
            "duration": request.duration,
            "steps": request.steps,
            "cfg_scale": request.cfg_scale,
            "seed": seed,
            "batch_size": count,
            "chunked_decode": request.chunked_decode,
        }
        if self._supports_truncate_param(self.model.generate):
            kwargs["truncate_output_to_duration"] = False
        # The pinned model adapts to duration + six seconds of context but
        # clamps to sample_size (default ~120 s). Give long renders an aligned
        # upper bound. The model computes its own smaller, chunk-aligned size.
        sample_rate = self._model_sample_rate()
        required = math.ceil((request.duration + 6.0) * sample_rate)
        if required > 5_292_032:
            kwargs["sample_size"] = 1 << (required - 1).bit_length()
        if isinstance(request, AudioToAudioRequest):
            kwargs["init_audio"] = self._load_stable_audio_input(request.input_audio_path)
            kwargs["init_noise_level"] = request.init_noise_level
        if isinstance(request, InpaintRequest):
            starts = [start for start, _ in request.inpaint_ranges]
            ends = [end for _, end in request.inpaint_ranges]
            kwargs["inpaint_audio"] = self._load_stable_audio_input(request.input_audio_path)
            kwargs["inpaint_mask_start_seconds"] = starts
            kwargs["inpaint_mask_end_seconds"] = ends

        if self._is_cancelled(job_id):
            result = GenerationResult(
                job_id=job_id,
                status="cancelled",
                error="job cancelled",
                provider=self.provider_id,
                model=request.model,
                mode=mode,
                ephemeral=ephemeral,
            )
            self.storage.record_result(result)
            return result

        audio = self.model.generate(**kwargs)

        if self._is_cancelled(job_id):
            result = GenerationResult(
                job_id=job_id,
                status="cancelled",
                error="job cancelled",
                provider=self.provider_id,
                model=request.model,
                mode=mode,
                ephemeral=ephemeral,
            )
            self.storage.record_result(result)
            return result

        audio_files: list[str] = []
        metadata_files: list[str] = []
        target_frames = max(1, round(request.duration * sample_rate))

        for index, (audio_path, metadata_path) in enumerate(paths):
            waveform = self._select_batch(audio, index)
            waveform = waveform[:, :target_frames]
            # 24-bit stereo at 44.1 kHz still fits the 96 MiB transfer
            # limit at 380 s, and keeps quiet details below the 16-bit floor.
            sf.write(audio_path, waveform.T, sample_rate, subtype="PCM_24")
            self.storage.write_metadata(
                metadata_path=metadata_path,
                request=request,
                mode=mode,
                provider=self.provider_id,
                model=request.model,
                seed=seed,  # The Python pipeline receives one seed for the whole batch.
                output_audio_path=audio_path,
                sample_rate=sample_rate,
                status="done",
                extra={
                    "batch_index": index,
                    "batch_size": count,
                    "batch_seed": seed,
                    "variation_seed": seed + index if count > 1 else seed,
                    "seed_mode": "shared_batch_seed" if count > 1 else "single",
                    "device": self.current_device,
                    "dtype": self.current_dtype,
                },
            )
            audio_files.append(self.storage.relative_path(audio_path))
            metadata_files.append(self.storage.relative_path(metadata_path))

        result = GenerationResult(
            job_id=job_id,
            status="done",
            audio_files=audio_files,
            metadata_files=metadata_files,
            seed=seed,
            duration=request.duration,
            sample_rate=sample_rate,
            provider=self.provider_id,
            model=request.model,
            mode=mode,
            ephemeral=ephemeral,
        )
        self.storage.record_result(result)
        return result

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def _model_sample_rate(self) -> int:
        model = getattr(self.model, "model", None)
        return int(getattr(model, "sample_rate", self.sample_rate))

    def _load_stable_audio_input(self, path: str):
        expanded = self.storage.resolve_existing_input_audio_path(path, label="input audio")
        # StableAudioModel accepts frame-major float32 NumPy input directly.
        waveform, sample_rate = sf.read(expanded, dtype="float32", always_2d=True)
        if not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError("invalid Stable Audio input samples")
        return (sample_rate, waveform)

    @staticmethod
    def _select_batch(audio, index: int):
        # Slice on the device first. Moving the whole batch to the CPU for
        # each variation made the transfer cost quadratic in batch size.
        if isinstance(audio, (list, tuple)) or audio.ndim == 3:
            audio = audio[index]
        elif index:
            raise ValueError("Stable Audio returned fewer variations than requested")
        if hasattr(audio, "detach"):
            audio = audio.detach().float().cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 1:
            audio = audio[None, :]
        if audio.ndim != 2 or not audio.size or not np.isfinite(audio).all():
            raise ValueError("empty, malformed or non-finite Stable Audio output")
        if audio.shape[0] == 1:
            return np.repeat(audio, 2, axis=0)
        return audio[:2]
