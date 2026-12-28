from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Condition, Event, RLock
from typing import Any, Callable
from uuid import uuid4

from pydantic import BaseModel

from oram_sa3_server.config import Settings
from oram_sa3_server.identity import (
    LEGACY_ENGINE_NAME,
    PRODUCT_NAME,
    SOUND_MATTER_CONCEPT,
    SOUND_MATTER_SCALES,
)
from oram_sa3_server.schemas import GenerationResult, JobStatus


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_stem(value: str | None, fallback: str = "sa3_output") -> str:
    if not value:
        value = fallback
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return stem[:80] or fallback


def safe_suffix(value: str | None, fallback: str = ".wav") -> str:
    if not value:
        return fallback
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", value.lstrip("."))[:12]
    return f".{cleaned}" if cleaned else fallback


MAX_TRACKED_JOBS = 500
AUDIO_EXTENSIONS = {".aif", ".aiff", ".flac", ".m4a", ".mp3", ".ogg", ".wav", ".webm"}
MODEL_FILE_EXTENSIONS = {".bin", ".ckpt", ".gguf", ".mlmodel", ".pt", ".pth", ".safetensors"}
UPLOAD_CHUNK_SIZE = 1024 * 1024


class StorageManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.audio_dir = settings.audio_dir
        self.metadata_dir = settings.metadata_dir
        self.upload_dir = settings.upload_dir
        self.scratch_dir = settings.scratch_dir
        self.jobs: dict[str, dict[str, Any]] = {}
        self._lock = RLock()
        self._job_cond = Condition(self._lock)
        self._job_versions: dict[str, int] = {}
        self._job_async_waiters: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}
        self._cancel_events: dict[str, Event] = {}
        self._cancel_hooks: dict[str, list[Callable[[], None]]] = {}
        self.library_version = 0
        self.ensure_dirs()

    def _notify_job_locked(self, job_id: str) -> None:
        self._job_versions[job_id] = self._job_versions.get(job_id, 0) + 1
        self._job_cond.notify_all()
        waiters = self._job_async_waiters.get(job_id)
        if waiters:
            for loop, event in list(waiters):
                try:
                    loop.call_soon_threadsafe(event.set)
                except RuntimeError:
                    pass

    def job_version(self, job_id: str) -> int:
        with self._lock:
            return self._job_versions.get(job_id, 0)

    def get_job_with_version(self, job_id: str) -> tuple[JobStatus | None, int]:
        with self._lock:
            version = self._job_versions.get(job_id, 0)
            job = dict(self.jobs[job_id]) if job_id in self.jobs else None
        return (JobStatus(**job) if job else None), version

    def wait_for_job_change(self, job_id: str, last_version: int, timeout: float = 1.0) -> int:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._job_cond:
            while self._job_versions.get(job_id, 0) == last_version:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._job_cond.wait(timeout=remaining)
            return self._job_versions.get(job_id, 0)

    async def await_job_change(self, job_id: str, last_version: int, timeout: float = 1.0) -> int:
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        entry = (loop, event)
        with self._lock:
            current = self._job_versions.get(job_id, 0)
            if current != last_version:
                return current
            self._job_async_waiters.setdefault(job_id, set()).add(entry)
        try:
            try:
                await asyncio.wait_for(event.wait(), timeout=max(0.0, timeout))
            except asyncio.TimeoutError:
                pass
            with self._lock:
                return self._job_versions.get(job_id, 0)
        finally:
            with self._lock:
                waiters = self._job_async_waiters.get(job_id)
                if waiters is not None:
                    waiters.discard(entry)
                    if not waiters:
                        self._job_async_waiters.pop(job_id, None)

    def create_cancel_event(self, job_id: str) -> Event:
        with self._lock:
            event = self._cancel_events.get(job_id)
            if event is None:
                event = Event()
                self._cancel_events[job_id] = event
            self._cancel_hooks.setdefault(job_id, [])
            return event

    def cancel_event(self, job_id: str | None) -> Event | None:
        if not job_id:
            return None
        with self._lock:
            return self._cancel_events.get(job_id)

    def is_job_cancelled(self, job_id: str | None) -> bool:
        if not job_id:
            return False
        with self._lock:
            event = self._cancel_events.get(job_id)
            if event is not None and event.is_set():
                return True
            job = self.jobs.get(job_id)
            return bool(job and job.get("status") == "cancelled")

    def register_cancel_hook(
        self,
        job_id: str | None,
        callback: Callable[[], None],
    ) -> Callable[[], None]:
        if not job_id:
            return lambda: None
        already_cancelled = False
        with self._lock:
            event = self._cancel_events.setdefault(job_id, Event())
            job = self.jobs.get(job_id)
            already_cancelled = event.is_set() or bool(job and job.get("status") == "cancelled")
            if not already_cancelled:
                self._cancel_hooks.setdefault(job_id, []).append(callback)
        if already_cancelled:
            try:
                callback()
            except Exception:
                pass
            return lambda: None
        return lambda: self.unregister_cancel_hook(job_id, callback)

    def unregister_cancel_hook(self, job_id: str | None, callback: Callable[[], None]) -> None:
        if not job_id:
            return
        with self._lock:
            hooks = self._cancel_hooks.get(job_id)
            if hooks:
                try:
                    hooks.remove(callback)
                except ValueError:
                    pass

    def trigger_job_cancel(self, job_id: str) -> None:
        with self._lock:
            event = self._cancel_events.setdefault(job_id, Event())
            event.set()
            hooks = list(self._cancel_hooks.get(job_id, ()))
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass

    def clear_job_cancel(self, job_id: str) -> None:
        with self._lock:
            self._cancel_hooks.pop(job_id, None)
            # Keep the event if it was set so late-finishing workers still see cancellation;
            # drop unset events to avoid unbounded dict growth.
            event = self._cancel_events.get(job_id)
            if event is not None and not event.is_set():
                self._cancel_events.pop(job_id, None)

    def _evict_old_jobs(self) -> None:
        # dict preserves insertion order; drop the oldest TERMINAL jobs past the
        # cap. Running/queued jobs are protected so a flurry of mock requests
        # cannot evict a long-running job that a WebSocket is still polling.
        with self._lock:
            if len(self.jobs) <= MAX_TRACKED_JOBS:
                return
            terminal = {"done", "error", "cancelled"}
            for job_id, job in list(self.jobs.items()):
                if len(self.jobs) <= MAX_TRACKED_JOBS:
                    return
                if job.get("status") in terminal:
                    self.jobs.pop(job_id, None)
                    self._job_versions.pop(job_id, None)
                    self._cancel_events.pop(job_id, None)
                    self._cancel_hooks.pop(job_id, None)

    def ensure_dirs(self) -> None:
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def touch_library(self) -> None:
        with self._lock:
            self.library_version += 1

    def new_job(
        self,
        mode: str,
        request_data: dict[str, Any],
        *,
        status: str = "running",
    ) -> str:
        job_id = str(uuid4())
        timestamp = utc_now_iso()
        with self._lock:
            self.jobs[job_id] = {
                "job_id": job_id,
                "status": status,
                "mode": mode,
                "provider": request_data.get("provider"),
                "model": request_data.get("model"),
                "request": request_data,
                "audio_files": [],
                "metadata_files": [],
                "error": None,
                "metrics": {},
                "ephemeral": bool(request_data.get("ephemeral", False)),
                "created_at": timestamp,
                "updated_at": timestamp,
            }
            self._evict_old_jobs()
            self._notify_job_locked(job_id)
        return job_id

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        error: str | None = None,
        audio_files: list[str] | None = None,
        metadata_files: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            if status is not None:
                # Never overwrite a cancelled job with a non-cancelled state.
                if job.get("status") == "cancelled" and status != "cancelled":
                    return
                job["status"] = status
            if error is not None:
                job["error"] = error
            if audio_files is not None:
                job["audio_files"] = audio_files
            if metadata_files is not None:
                job["metadata_files"] = metadata_files
            if metrics is not None:
                current_metrics = job.get("metrics") if isinstance(job.get("metrics"), dict) else {}
                job["metrics"] = {**current_metrics, **metrics}
            job["updated_at"] = utc_now_iso()
            self._notify_job_locked(job_id)

    def relative_path(self, path: str | Path) -> str:
        path = Path(path).resolve()
        try:
            return path.relative_to(self.settings.project_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def absolute_path(self, path: str | Path) -> str:
        path = Path(path)
        if not path.is_absolute():
            path = self.settings.project_root / path
        return path.resolve().as_posix()

    def resolve_existing_path_within(
        self,
        path: str | Path,
        *,
        roots: tuple[Path, ...],
        label: str = "path",
    ) -> Path:
        """Resolve an existing regular file and confine symlinks to known roots."""
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.settings.project_root / candidate
        resolved_roots = tuple(root.resolve() for root in roots)
        lexical_path = Path(os.path.abspath(candidate))
        if not any(
            lexical_path == root or root in lexical_path.parents
            for root in resolved_roots
        ):
            raise PermissionError(f"{label} is outside its allowed directory")
        try:
            resolved = lexical_path.resolve(strict=True)
        except (FileNotFoundError, OSError) as exc:
            raise FileNotFoundError(f"{label} does not exist") from exc
        if not any(self.is_within(resolved, root) for root in resolved_roots):
            raise PermissionError(f"{label} is outside its allowed directory")
        if not resolved.is_file():
            raise FileNotFoundError(f"{label} is not a regular file")
        return resolved

    def resolve_existing_output_path(self, path: str | Path, *, label: str = "output file") -> Path:
        return self.resolve_existing_path_within(
            path,
            roots=(self.settings.output_root,),
            label=label,
        )

    @staticmethod
    def is_within(path: Path, root: Path) -> bool:
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError:
            return False
        return True

    def resolve_existing_metadata_path(self, path: str | Path, *, label: str = "metadata") -> Path:
        return self.resolve_existing_path_within(path, roots=(self.metadata_dir,), label=label)

    def resolve_existing_input_audio_path(self, path: str | Path, *, label: str = "input audio") -> Path:
        allowed_roots = self.settings.allowed_input_roots
        resolved = self.resolve_existing_path_within(
            path,
            roots=tuple(allowed_roots),
            label=label,
        )
        if resolved.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(f"{label} must be an audio file")
        return resolved

    def resolve_existing_model_file_path(self, path: str | Path, *, label: str = "model file") -> Path:
        allowed_roots = self.settings.allowed_model_roots
        resolved = self.resolve_existing_path_within(
            path,
            roots=tuple(allowed_roots),
            label=label,
        )
        if resolved.suffix.lower() not in MODEL_FILE_EXTENSIONS:
            raise ValueError(f"{label} has an unsupported extension")
        return resolved

    @staticmethod
    def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        temp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        temp_path.replace(path)

    def write_json_atomic(
        self,
        path: str | Path,
        data: dict[str, Any],
        *,
        touch_library: bool = False,
    ) -> None:
        with self._lock:
            self._write_json_atomic(Path(path), data)
            if touch_library:
                self.library_version += 1

    def reserve_paths(
        self,
        *,
        request: BaseModel,
        mode: str,
        job_id: str,
        count: int = 1,
        extension: str = ".wav",
    ) -> list[tuple[Path, Path]]:
        data = request.model_dump(exclude={"job_id"})
        prompt = data.get("prompt", "")
        fallback = f"{mode}_{safe_stem(prompt, 'audio')}"
        base = safe_stem(data.get("output_name"), fallback=fallback)
        short = job_id.split("-")[0]

        paths: list[tuple[Path, Path]] = []
        for index in range(count):
            suffix = "" if count == 1 else f"_{index + 1:02d}"
            stem = f"{base}_{short}{suffix}"
            audio_path = self.audio_dir / f"{stem}{extension}"
            metadata_path = self.metadata_dir / f"{stem}.json"
            paths.append((audio_path, metadata_path))
        return paths

    def write_metadata(
        self,
        *,
        metadata_path: str | Path,
        request: BaseModel,
        mode: str,
        provider: str,
        model: str,
        seed: int | None,
        output_audio_path: str | Path | None,
        sample_rate: int | None,
        status: str,
        error: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        request_data = request.model_dump(exclude={"job_id"})
        request_data["lora"] = self._compact_lora_specs(request_data.get("lora", []))
        runtime = self._runtime_from_provider(provider)
        germinator_mode = self._germinator_mode(mode)
        lineage = self._lineage_metadata(
            request_data=request_data,
            mode=mode,
            germinator_mode=germinator_mode,
            provider=provider,
            model=model,
            seed=seed,
            output_audio_path=output_audio_path,
            metadata_path=metadata_path,
        )
        lora_strains = []
        for item in request_data.get("lora", []):
            if not isinstance(item, dict):
                continue
            strain = {
                key: item.get(key)
                for key in (
                    "id",
                    "name",
                    "path",
                    "strength",
                    "tags",
                    "author",
                    "license",
                    "source_dataset",
                    "prompt_vocabulary",
                    "recommended_modules",
                    "provenance_notes",
                    "metadata",
                )
                if item.get(key) not in (None, "", [], {})
            }
            strain["enabled"] = item.get("enabled", True)
            lora_strains.append(strain)
        raw_source = request_data.get("source") if isinstance(request_data.get("source"), dict) else {}
        latent_file = request_data.get("latent_file")
        latent_fingerprint = request_data.get("latent_fingerprint")
        latents = request_data.get("latents") if isinstance(request_data.get("latents"), dict) else {}
        if latent_file or latent_fingerprint:
            latents = {
                **latents,
                "file": latent_file or latents.get("file"),
                "fingerprint": latent_fingerprint or latents.get("fingerprint"),
            }
        if not latents and output_audio_path:
            latents = {
                "status": "deferred",
                "encoder": "SAME",
                "source_audio_path": self.relative_path(output_audio_path),
            }
        source_metadata = {
            **raw_source,
            "type": lineage.get("source_type")
            or raw_source.get("type")
            or ("audio" if request_data.get("input_audio_path") else "prompt"),
            "audio_path": request_data.get("input_audio_path") or raw_source.get("audio_path"),
            "parent_ids": lineage["parents"],
            "parent_branch": lineage.get("parent_branch"),
        }
        metadata = {
            "app": PRODUCT_NAME,
            "product": PRODUCT_NAME,
            "legacy_app": LEGACY_ENGINE_NAME,
            "concept": SOUND_MATTER_CONCEPT,
            "sound_matter_scales": SOUND_MATTER_SCALES,
            "engine": self.settings.engine_name,
            "provider": provider,
            "runtime": runtime,
            "model": model,
            "mode": mode,
            "technical_mode": mode,
            "germinator_mode": germinator_mode,
            "prompt": request_data.get("prompt"),
            "negative_prompt": request_data.get("negative_prompt"),
            "base_prompt": request_data.get("base_prompt"),
            "modulated_prompt": request_data.get("modulated_prompt"),
            "base_negative_prompt": request_data.get("base_negative_prompt"),
            "modulated_negative_prompt": request_data.get("modulated_negative_prompt"),
            "modulators": request_data.get("modulators", []),
            "semantic_layers": request_data.get("semantic_layers", []),
            "semantic_effects": request_data.get("semantic_effects", []),
            "generation_context": request_data.get("generation_context", {}),
            "control_routes": request_data.get("control_routes", []),
            "control_snapshots": request_data.get("control_snapshots", []),
            "control_sources": request_data.get("control_sources", []),
            "prompt_weight": request_data.get("prompt_weight"),
            "negative_prompt_weight": request_data.get("negative_prompt_weight"),
            "seed_drift": request_data.get("seed_drift"),
            "batch_spread": request_data.get("batch_spread"),
            "inpaint_density": request_data.get("inpaint_density"),
            "mask_feather": request_data.get("mask_feather"),
            "continuation_divergence": request_data.get("continuation_divergence"),
            "brightness_language": request_data.get("brightness_language"),
            "lora_strength": request_data.get("lora_strength"),
            "region_roles": request_data.get("region_roles", []),
            "preserve_ranges": request_data.get("preserve_ranges", []),
            "accent_ranges": request_data.get("accent_ranges", []),
            "forbidden_ranges": request_data.get("forbidden_ranges", []),
            "seed_ranges": request_data.get("seed_ranges", []),
            "texture_ranges": request_data.get("texture_ranges", []),
            "variation_ranges": request_data.get("variation_ranges", []),
            "bridge_ranges": request_data.get("bridge_ranges", []),
            "silence_ranges": request_data.get("silence_ranges", []),
            "genetic_identities": request_data.get("genetic_identities", []),
            "generation_sequences": request_data.get("generation_sequences", []),
            "source": source_metadata,
            "source_type": source_metadata["type"],
            "duration": request_data.get("duration"),
            "steps": request_data.get("steps"),
            "cfg_scale": request_data.get("cfg_scale"),
            "seed": seed,
            "batch_size": request_data.get("batch_size"),
            "init_noise_level": request_data.get("init_noise_level"),
            "morph_depth": request_data.get("init_noise_level"),
            "inpaint_ranges": request_data.get("inpaint_ranges", []),
            "input_audio_path": request_data.get("input_audio_path"),
            "source_audio_path": request_data.get("input_audio_path"),
            "output_audio_path": (
                self.relative_path(output_audio_path) if output_audio_path else None
            ),
            "absolute_output_audio_path": self.absolute_path(output_audio_path)
            if output_audio_path
            else None,
            "metadata_path": self.relative_path(metadata_path),
            "absolute_metadata_path": self.absolute_path(metadata_path),
            "sample_rate": sample_rate,
            "created_at": utc_now_iso(),
            "status": status,
            "error": error,
            "lora": request_data.get("lora", []),
            "lora_strains": lora_strains,
            "strain_stack": lora_strains,
            "culture_id": request_data.get("culture_id"),
            "tags": request_data.get("tags", []),
            "notes": request_data.get("notes") or "",
            "ratings": request_data.get("ratings") if isinstance(request_data.get("ratings"), dict) else {},
            "latents": latents,
            "latent_file": latent_file or latents.get("file"),
            "latent_fingerprint": latent_fingerprint or latents.get("fingerprint"),
            "waveform_preview": request_data.get("waveform_preview") or (
                {
                    "type": "deferred",
                    "audio_path": self.relative_path(output_audio_path),
                }
                if output_audio_path
                else None
            ),
            "audio": {
                "path": self.relative_path(output_audio_path) if output_audio_path else None,
                "absolute_path": self.absolute_path(output_audio_path) if output_audio_path else None,
                "sample_rate": sample_rate,
                "duration": request_data.get("duration"),
            },
            "sound_id": lineage["id"],
            "parents": lineage["parents"],
            "children": lineage["children"],
            "operation": lineage["operation"],
            "operation_params": lineage["operation_params"],
            "parent_branch": lineage.get("parent_branch"),
            "source_region": lineage.get("region"),
            "lineage": lineage,
            "request": request_data if status == "error" else None,
        }
        if extra:
            metadata.update(extra)

        metadata_path = Path(metadata_path)
        with self._lock:
            self._write_json_atomic(metadata_path, metadata)
            self.library_version += 1
            if output_audio_path:
                self._append_lineage_child(
                    lineage.get("parent_metadata_paths") or [],
                    lineage["id"],
                )
        return metadata

    def _lineage_metadata(
        self,
        *,
        request_data: dict[str, Any],
        mode: str,
        germinator_mode: str,
        provider: str,
        model: str,
        seed: int | None,
        output_audio_path: str | Path | None,
        metadata_path: str | Path,
    ) -> dict[str, Any]:
        raw = request_data.get("lineage") if isinstance(request_data.get("lineage"), dict) else {}
        sound_id = str(raw.get("id") or f"sound_{Path(metadata_path).stem}")
        parents = self._string_list(raw.get("parents"))
        children = self._string_list(raw.get("children"))
        operation = str(raw.get("operation") or germinator_mode or mode)
        operation_params = raw.get("operation_params") if isinstance(raw.get("operation_params"), dict) else {}
        operation_params = {
            "prompt": request_data.get("prompt"),
            "negative_prompt": request_data.get("negative_prompt"),
            "base_prompt": request_data.get("base_prompt"),
            "modulated_prompt": request_data.get("modulated_prompt"),
            "base_negative_prompt": request_data.get("base_negative_prompt"),
            "modulated_negative_prompt": request_data.get("modulated_negative_prompt"),
            "modulators": request_data.get("modulators", []),
            "semantic_layers": request_data.get("semantic_layers", []),
            "semantic_effects": request_data.get("semantic_effects", []),
            "generation_context": request_data.get("generation_context", {}),
            "control_routes": request_data.get("control_routes", []),
            "control_snapshots": request_data.get("control_snapshots", []),
            "control_sources": request_data.get("control_sources", []),
            "prompt_weight": request_data.get("prompt_weight"),
            "negative_prompt_weight": request_data.get("negative_prompt_weight"),
            "seed_drift": request_data.get("seed_drift"),
            "batch_spread": request_data.get("batch_spread"),
            "inpaint_density": request_data.get("inpaint_density"),
            "mask_feather": request_data.get("mask_feather"),
            "continuation_divergence": request_data.get("continuation_divergence"),
            "brightness_language": request_data.get("brightness_language"),
            "lora_strength": request_data.get("lora_strength"),
            "seed": seed,
            "model": model,
            "provider": provider,
            "duration": request_data.get("duration"),
            "steps": request_data.get("steps"),
            "cfg_scale": request_data.get("cfg_scale"),
            "init_noise_level": request_data.get("init_noise_level"),
            "inpaint_ranges": request_data.get("inpaint_ranges", []),
            "region_roles": request_data.get("region_roles", []),
            "preserve_ranges": request_data.get("preserve_ranges", []),
            "accent_ranges": request_data.get("accent_ranges", []),
            "forbidden_ranges": request_data.get("forbidden_ranges", []),
            "seed_ranges": request_data.get("seed_ranges", []),
            "texture_ranges": request_data.get("texture_ranges", []),
            "variation_ranges": request_data.get("variation_ranges", []),
            "bridge_ranges": request_data.get("bridge_ranges", []),
            "silence_ranges": request_data.get("silence_ranges", []),
            "genetic_identities": request_data.get("genetic_identities", []),
            "generation_sequences": request_data.get("generation_sequences", []),
            "source_duration": request_data.get("source_duration"),
            "target_duration": request_data.get("target_duration"),
            "lora": request_data.get("lora", []),
            "latents": request_data.get("latents") if isinstance(request_data.get("latents"), dict) else {},
            "latent_file": request_data.get("latent_file"),
            "latent_fingerprint": request_data.get("latent_fingerprint"),
            **operation_params,
        }
        operation_params = {
            key: value for key, value in operation_params.items() if value not in (None, "")
        }
        lineage = {
            **raw,
            "id": sound_id,
            "parents": parents,
            "children": children,
            "operation": operation,
            "operation_params": operation_params,
            "prompt": request_data.get("prompt"),
            "seed": seed,
            "model": model,
            "provider": provider,
            "lora_strains": request_data.get("lora", []),
            "latents": request_data.get("latents") if isinstance(request_data.get("latents"), dict) else {},
            "latent_file": request_data.get("latent_file"),
            "latent_fingerprint": request_data.get("latent_fingerprint"),
            "audio_path": self.relative_path(output_audio_path) if output_audio_path else None,
            "metadata_path": self.relative_path(metadata_path),
            "parent_metadata_paths": self._string_list(raw.get("parent_metadata_paths")),
            "parent_branch": raw.get("parent_branch"),
            "region": raw.get("region") or raw.get("source_region"),
        }
        return lineage

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item) for item in value if item not in (None, "")]

    @staticmethod
    def _compact_lora_specs(value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        specs: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            spec = {
                key: item.get(key)
                for key in (
                    "path",
                    "id",
                    "name",
                    "strength",
                    "tags",
                    "author",
                    "license",
                    "source_dataset",
                    "prompt_vocabulary",
                    "recommended_modules",
                    "provenance_notes",
                    "metadata",
                )
                if item.get(key) not in (None, "", [], {})
            }
            if spec:
                specs.append(spec)
        return specs

    def _append_lineage_child(self, parent_metadata_paths: list[str], child_id: str) -> None:
        with self._lock:
            for parent_metadata_path in parent_metadata_paths:
                try:
                    path = self.resolve_existing_metadata_path(
                        parent_metadata_path,
                        label="parent metadata",
                    )
                    if path.suffix.lower() != ".json":
                        continue
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (FileNotFoundError, PermissionError, json.JSONDecodeError, OSError):
                    continue
                children = self._string_list(data.get("children"))
                if child_id not in children:
                    children.append(child_id)
                data["children"] = children
                lineage = data.get("lineage") if isinstance(data.get("lineage"), dict) else {}
                lineage["children"] = children
                data["lineage"] = lineage
                self._write_json_atomic(path, data)

    @staticmethod
    def _germinator_mode(mode: str) -> str:
        return {
            "text-to-audio": "germinate",
            "audio-to-audio": "mutate",
            "inpainting": "prune",
            "continuation": "propagate",
            "time-render": "harvest",
            "audio-time-pitch": "time_pitch",
        }.get(mode, "archive")

    @staticmethod
    def _runtime_from_provider(provider: str) -> str:
        return {
            "stable_audio_python": "python",
            "stable_audio_mlx": "mlx",
            "stability_api": "api",
            "mock": "mock",
        }.get(provider, provider)

    def write_error_metadata(
        self,
        *,
        request: BaseModel,
        mode: str,
        job_id: str,
        error: str,
        provider: str | None = None,
        model: str | None = None,
    ) -> GenerationResult:
        request_data = request.model_dump(exclude={"job_id"})
        provider = provider or request_data.get("provider", "unknown")
        model = model or request_data.get("model", "unknown")
        ephemeral = bool(request_data.get("ephemeral", False))
        metadata_files: list[str] = []
        if not ephemeral:
            metadata_path = self.reserve_paths(request=request, mode=mode, job_id=job_id)[0][1]
            self.write_metadata(
                metadata_path=metadata_path,
                request=request,
                mode=mode,
                provider=provider,
                model=model,
                seed=request_data.get("seed"),
                output_audio_path=None,
                sample_rate=None,
                status="error",
                error=error,
            )
            metadata_files = [self.relative_path(metadata_path)]
        result = GenerationResult(
            job_id=job_id,
            status="error",
            audio_files=[],
            metadata_files=metadata_files,
            seed=request_data.get("seed"),
            duration=request_data.get("duration"),
            sample_rate=None,
            error=error,
            provider=provider,
            model=model,
            mode=mode,
            ephemeral=ephemeral,
        )
        self.record_result(result)
        return result

    def record_result(self, result: GenerationResult) -> None:
        with self._lock:
            job = self.jobs.get(result.job_id)
            if not job:
                timestamp = utc_now_iso()
                job = {
                    "job_id": result.job_id,
                    "status": result.status,
                    "mode": result.mode or "unknown",
                    "provider": result.provider,
                    "model": result.model,
                    "request": {},
                    "audio_files": [],
                    "metadata_files": [],
                    "error": None,
                    "metrics": {},
                    "ephemeral": bool(result.ephemeral),
                    "created_at": timestamp,
                    "updated_at": timestamp,
                }
                self.jobs[result.job_id] = job
                self._evict_old_jobs()
            if job.get("status") == "cancelled" and result.status != "cancelled":
                return
            job["status"] = result.status
            job["provider"] = result.provider
            job["model"] = result.model
            job["mode"] = result.mode or job.get("mode", "unknown")
            job["audio_files"] = result.audio_files
            job["metadata_files"] = result.metadata_files
            job["error"] = result.error
            if result.ephemeral:
                job["ephemeral"] = True
            job["updated_at"] = utc_now_iso()
            self._notify_job_locked(result.job_id)
        if result.status in {"done", "error", "cancelled"}:
            self.evict_outputs()

    def cleanup_job_artifacts(self, job_id: str) -> int:
        """Delete audio and metadata artifacts recorded for a terminal job."""
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                return 0
            if job.get("status") in {"queued", "running"}:
                raise RuntimeError("cannot clean up artifacts for an active job")
            refs = list(job.get("audio_files") or []) + list(job.get("metadata_files") or [])
        deleted = 0
        for ref in refs:
            try:
                resolved = self.resolve_existing_output_path(ref, label="artifact")
                resolved.unlink(missing_ok=True)
                deleted += 1
            except (FileNotFoundError, PermissionError, OSError):
                continue
        with self._lock:
            job = self.jobs.get(job_id)
            if job is not None:
                job["audio_files"] = []
                job["metadata_files"] = []
                job["updated_at"] = utc_now_iso()
                self._notify_job_locked(job_id)
        return deleted

    def _protected_output_paths(self) -> set[Path]:
        protected: set[Path] = set()
        with self._lock:
            active_jobs = [
                job for job in self.jobs.values()
                if job.get("status") in {"queued", "running"}
            ]
        for job in active_jobs:
            short = str(job.get("job_id", "")).split("-")[0]
            if short:
                for directory in (self.audio_dir, self.metadata_dir):
                    if directory.exists():
                        for candidate in directory.glob(f"*{short}*"):
                            try:
                                protected.add(candidate.resolve())
                            except OSError:
                                pass
            for ref in list(job.get("audio_files") or []) + list(job.get("metadata_files") or []):
                try:
                    protected.add(self.resolve_existing_output_path(ref).resolve())
                except (FileNotFoundError, PermissionError, OSError):
                    continue
        return protected

    def evict_outputs(
        self,
        *,
        max_bytes: int | None = None,
        ttl_seconds: float | None = None,
    ) -> int:
        """Evict expired or over-quota files in output_root/{audio,metadata}."""
        cap = self.settings.max_output_bytes if max_bytes is None else max_bytes
        ttl = self.settings.retention_ttl_seconds if ttl_seconds is None else ttl_seconds
        if cap <= 0 and ttl <= 0:
            return 0
        protected = self._protected_output_paths()
        now = time.time()
        entries: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for directory in (self.audio_dir, self.metadata_dir):
            if not directory.is_dir():
                continue
            for path in directory.iterdir():
                if not path.is_file() or path.name.startswith("."):
                    continue
                try:
                    resolved = path.resolve()
                    stat = resolved.stat()
                except OSError:
                    continue
                entries.append((stat.st_mtime, stat.st_size, resolved))
                total_bytes += stat.st_size

        entries.sort(key=lambda item: item[0])
        removed: set[Path] = set()

        def _remove_with_pair(target: Path) -> int:
            nonlocal total_bytes
            count = 0
            candidates = [target]
            if target.parent == self.audio_dir.resolve():
                candidates.append((self.metadata_dir / f"{target.stem}.json").resolve())
            elif target.parent == self.metadata_dir.resolve():
                for ext in (".wav", ".flac", ".mp3", ".ogg"):
                    candidates.append((self.audio_dir / f"{target.stem}{ext}").resolve())
            for item in candidates:
                if item in removed or item in protected or not item.exists():
                    continue
                try:
                    size = item.stat().st_size
                    item.unlink(missing_ok=True)
                    removed.add(item)
                    total_bytes = max(0, total_bytes - size)
                    count += 1
                except OSError:
                    continue
            return count

        deleted = 0
        if ttl > 0:
            cutoff = now - ttl
            for mtime, _size, path in entries:
                if mtime < cutoff and path not in protected and path not in removed:
                    deleted += _remove_with_pair(path)
        if cap > 0 and total_bytes > cap:
            for _mtime, _size, path in entries:
                if total_bytes <= cap:
                    break
                if path not in protected and path not in removed:
                    deleted += _remove_with_pair(path)
        return deleted

    def get_job(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = dict(self.jobs[job_id]) if job_id in self.jobs else None
        return JobStatus(**job) if job else None

    def random_seed(self) -> int:
        return secrets.randbelow(2**31 - 1)

    async def save_upload_stream(
        self,
        *,
        filename: str,
        upload: Any,
        max_bytes: int,
        transient: bool = False,
    ) -> tuple[Path, int]:
        cleaned_suffix = safe_suffix(Path(filename).suffix).lower()
        if cleaned_suffix == ".aif":
            suffix = ".aif"
        elif cleaned_suffix == ".aiff":
            suffix = ".aiff"
        elif cleaned_suffix == ".flac":
            suffix = ".flac"
        elif cleaned_suffix == ".m4a":
            suffix = ".m4a"
        elif cleaned_suffix == ".mp3":
            suffix = ".mp3"
        elif cleaned_suffix == ".ogg":
            suffix = ".ogg"
        elif cleaned_suffix == ".wav":
            suffix = ".wav"
        elif cleaned_suffix == ".webm":
            suffix = ".webm"
        else:
            raise ValueError("uploaded file has an unsupported audio extension")
        target_dir = self.scratch_dir if transient else self.upload_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"upload_{uuid4().hex}{suffix}"
        total = 0
        try:
            with path.open("wb") as handle:
                while True:
                    chunk = await upload.read(UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(
                            f"uploaded file exceeds the {max_bytes // (1024 * 1024)} MB limit"
                        )
                    handle.write(chunk)
        except Exception:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return path, total
