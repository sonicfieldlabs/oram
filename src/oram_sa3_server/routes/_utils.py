from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ValidationError

from oram_sa3_server.registry import registry, settings, storage
from oram_sa3_server.schemas import (
    AudioToAudioRequest,
    ContinueRequest,
    GenerateRequest,
    GenerationResult,
    InpaintRequest,
    ModeId,
)

MODE_SPECS: dict[ModeId, tuple[type[BaseModel], str]] = {
    "text-to-audio": (GenerateRequest, "generate"),
    "audio-to-audio": (AudioToAudioRequest, "audio_to_audio"),
    "inpainting": (InpaintRequest, "inpaint"),
    "continuation": (ContinueRequest, "continue_audio"),
}


def read_pcm16(path: Path) -> tuple[np.ndarray, int]:
    """Read a bounded mono/stereo source for the sidecar's PCM16 tools."""
    try:
        with sf.SoundFile(path) as reader:
            if reader.channels not in (1, 2) or not 0 < len(reader) <= min(24_000_000, reader.samplerate * 400):
                raise HTTPException(status_code=422, detail="unsupported channel count or duration")
            if reader.subtype in {"FLOAT", "DOUBLE"}:
                # libsndfile does not scale floating samples when asked for
                # integers. A normalized float recording would become silence.
                values = reader.read(dtype="float32", always_2d=True)
                if not np.isfinite(values).all():
                    raise HTTPException(status_code=422, detail="invalid audio samples")
                samples = np.rint(np.clip(values, -1, 1) * 32767).astype(np.int16)
            else:
                samples = reader.read(dtype="int16", always_2d=True)
            if len(samples) != len(reader):
                raise HTTPException(status_code=422, detail="incomplete audio source")
            return samples, reader.samplerate
    except sf.LibsndfileError as exc:
        raise HTTPException(status_code=422, detail="invalid audio source") from exc


def validate_loras(request: BaseModel) -> None:
    if request.lora and request.provider != "stable_audio_python":
        raise ValueError("LoRA requires the Python backend")
    if len(request.lora) > 1:
        raise ValueError("Only one LoRA checkpoint per render is supported")


def run_provider_method(request_model: BaseModel, mode: str, method_name: str) -> GenerationResult:
    job_id = storage.new_job(mode, request_model.model_dump(exclude={"job_id"}))
    request_model = request_model.model_copy(update={"job_id": job_id})
    started = time.perf_counter()
    provider_id = getattr(request_model, "provider", None)
    try:
        provider = registry.get(provider_id)
        method = getattr(provider, method_name)
        # serialize per-provider: concurrent /generate calls for different
        # models must not swap the loaded model mid-inference
        with registry.lock_for(provider.provider_id):
            result = method(request_model)
        storage.update_job(
            job_id,
            metrics={"elapsed_seconds": round(time.perf_counter() - started, 6)},
        )
        return result
    except Exception as exc:
        result = storage.write_error_metadata(
            request=request_model,
            mode=mode,
            job_id=job_id,
            error=str(exc),
            provider=getattr(request_model, "provider", None),
            model=getattr(request_model, "model", None),
        )
        storage.update_job(
            job_id,
            metrics={"elapsed_seconds": round(time.perf_counter() - started, 6)},
        )
        return result


def request_model_for_mode(mode: ModeId, payload: dict[str, Any]) -> tuple[BaseModel, str]:
    model_cls, method_name = MODE_SPECS[mode]
    if mode == "inpainting" and isinstance(payload.get("inpaint_ranges"), str):
        payload = {**payload, "inpaint_ranges": parse_ranges_text(payload["inpaint_ranges"])}
    request = model_cls(**payload)
    validate_loras(request)
    return request, method_name


def run_provider_method_with_existing_job(
    request_model: BaseModel,
    *,
    job_id: str,
    mode: str,
    method_name: str,
) -> GenerationResult:
    request_model = request_model.model_copy(update={"job_id": job_id})
    ephemeral = bool(getattr(request_model, "ephemeral", False))
    job = storage.get_job(job_id)
    if (job and job.status == "cancelled") or storage.is_job_cancelled(job_id):
        storage.update_job(job_id, status="cancelled", error="job cancelled before execution")
        return GenerationResult(
            job_id=job_id,
            status="cancelled",
            error="job cancelled before execution",
            mode=mode,
            ephemeral=ephemeral,
        )
    storage.update_job(job_id, status="running")
    started = time.perf_counter()
    try:
        provider = registry.get(getattr(request_model, "provider"))
        method = getattr(provider, method_name)
        with registry.lock_for(provider.provider_id):
            if storage.is_job_cancelled(job_id):
                storage.update_job(job_id, status="cancelled", error="job cancelled")
                return GenerationResult(
                    job_id=job_id,
                    status="cancelled",
                    error="job cancelled",
                    provider=provider.provider_id,
                    model=getattr(request_model, "model", None),
                    mode=mode,
                    ephemeral=ephemeral,
                )
            result = method(request_model)
        if storage.is_job_cancelled(job_id) or result.status == "cancelled":
            storage.update_job(
                job_id,
                status="cancelled",
                error=result.error or "job cancelled",
                metrics={"elapsed_seconds": round(time.perf_counter() - started, 6)},
            )
            return GenerationResult(
                job_id=job_id,
                status="cancelled",
                error=result.error or "job cancelled",
                provider=provider.provider_id,
                model=getattr(request_model, "model", None),
                mode=mode,
                ephemeral=ephemeral,
            )
        storage.update_job(
            job_id,
            metrics={"elapsed_seconds": round(time.perf_counter() - started, 6)},
        )
        return result
    except Exception as exc:
        if storage.is_job_cancelled(job_id):
            storage.update_job(
                job_id,
                status="cancelled",
                error="job cancelled",
                metrics={"elapsed_seconds": round(time.perf_counter() - started, 6)},
            )
            return GenerationResult(
                job_id=job_id,
                status="cancelled",
                error="job cancelled",
                provider=getattr(request_model, "provider", None),
                model=getattr(request_model, "model", None),
                mode=mode,
                ephemeral=ephemeral,
            )
        result = storage.write_error_metadata(
            request=request_model,
            mode=mode,
            job_id=job_id,
            error=str(exc),
            provider=getattr(request_model, "provider", None),
            model=getattr(request_model, "model", None),
        )
        storage.update_job(
            job_id,
            metrics={"elapsed_seconds": round(time.perf_counter() - started, 6)},
        )
        return result


async def run_audio_edit(request: Request, mode: ModeId) -> GenerationResult:
    # Keep ownership separate from user-supplied form and JSON fields. Only
    # the files saved by this request are eligible for automatic removal.
    transient_paths: list[Path] = []
    try:
        payload = await _audio_edit_payload(request, transient_paths)
        try:
            model, method = request_model_for_mode(mode, payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_context=False, include_input=False)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await run_in_threadpool(run_provider_method, model, mode, method)
    finally:
        for path in transient_paths:
            path.unlink(missing_ok=True)


async def _audio_edit_payload(request: Request, transient_paths: list[Path]) -> dict[str, Any]:
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        try:
            data = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="request body must be valid JSON") from exc
        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="request body must be an object")
        return data

    async with request.form() as form:
        data = {}
        uploads = []
        for key, value in form.multi_items():
            if getattr(value, "filename", None):
                uploads.append(value)
            else:
                data[key] = coerce_form_value(value, key=key)
        transient = bool(data.pop("transient_upload", False) or data.pop("scratch_upload", False))
        for value in uploads:
            try:
                saved, size = await storage.save_upload_stream(
                    filename=value.filename, upload=value, max_bytes=settings.max_upload_bytes,
                    transient=transient,
                )
            except ValueError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            if size == 0:
                saved.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="uploaded audio is empty")
            data["input_audio_path"] = str(saved)
            if transient:
                transient_paths.append(saved)
        return data


def coerce_form_value(value: Any, *, key: str | None = None) -> Any:
    if not isinstance(value, str):
        return value
    json_keys = {
        "lora",
        "tags",
        "lineage",
        "source",
        "latents",
        "ratings",
        "modulators",
        "semantic_layers",
        "semantic_effects",
        "generation_context",
        "region_roles",
        "preserve_ranges",
        "accent_ranges",
        "forbidden_ranges",
        "seed_ranges",
        "texture_ranges",
        "variation_ranges",
        "bridge_ranges",
        "silence_ranges",
        "genetic_identities",
        "generation_sequences",
    }
    if key in json_keys:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            if key == "tags":
                return [tag.strip() for tag in value.split(",") if tag.strip()]
            return value
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_ranges_text(value: str | list | None) -> list[tuple[float, float]]:
    if value is None:
        return []
    if isinstance(value, list):
        return [tuple(item) for item in value]
    ranges: list[tuple[float, float]] = []
    for line in value.replace(";", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        pieces = [piece.strip() for piece in line.split(",")]
        if len(pieces) != 2:
            raise ValueError(f"invalid range '{line}', expected start,end")
        ranges.append((float(pieces[0]), float(pieces[1])))
    return ranges
