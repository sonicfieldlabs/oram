from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import stat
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
DEFAULT_COMPLETED_GRACE_SECONDS = 60.0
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
        self._active_workers: set[str] = set()
        self._cancelled_workers: set[str] = set()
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
            self._active_workers.add(job_id)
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
            if job_id in self._cancelled_workers:
                return True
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
            if job_id in self._active_workers:
                self._cancelled_workers.add(job_id)
            event = self._cancel_events.setdefault(job_id, Event())
            event.set()
            hooks = list(self._cancel_hooks.get(job_id, ()))
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass

    def cancel_job(self, job_id: str, *, error: str = "job cancelled") -> tuple[bool, str]:
        """Atomically signal cancellation and mark an active job cancelled under self._lock."""
        hooks: list[Callable[[], None]] = []
        with self._lock:
            job = self.jobs.get(job_id)
            in_flight = job_id in self._active_workers
            if job is None and not in_flight:
                return False, "missing"
            if job is not None:
                status = str(job.get("status") or "")
                if status not in {"queued", "running"}:
                    return False, status
            event = self._cancel_events.setdefault(job_id, Event())
            event.set()
            if in_flight:
                self._cancelled_workers.add(job_id)
            if job is not None:
                job["status"] = "cancelled"
                job["error"] = error
                job["updated_at"] = utc_now_iso()
                self._notify_job_locked(job_id)
            hooks = list(self._cancel_hooks.get(job_id, ()))
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass
        return True, "cancelled"

    def clear_job_cancel(self, job_id: str) -> None:
        with self._lock:
            self._active_workers.discard(job_id)
            self._cancelled_workers.discard(job_id)
            self._cancel_hooks.pop(job_id, None)
            # Keep the event only if still referenced by a tracked cancelled job.
            event = self._cancel_events.get(job_id)
            if event is not None and (not event.is_set() or job_id not in self.jobs):
                self._cancel_events.pop(job_id, None)

    def _evict_old_jobs(self) -> None:
        # dict preserves insertion order; drop the oldest TERMINAL jobs past the
        # cap. Running/queued jobs AND still-running cancelled workers keep their
        # cancellation state until clear_job_cancel runs after worker termination.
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
                    if job_id not in self._active_workers:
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
                if status == "done":
                    job["completed_at"] = time.time()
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
            "job_id": getattr(request, "job_id", None),
            "created_at": utc_now_iso(),
            "completed_at": time.time() if status == "done" else None,
            "status": status,
            "error": error,
            "ephemeral": bool(request_data.get("ephemeral", False)),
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
        completed_at: float | None = None
        meta_refs_to_stamp: list[str] = []
        with self._lock:
            cancel_ev = self._cancel_events.get(result.job_id)
            job = self.jobs.get(result.job_id)
            is_cancelled = (
                result.job_id in self._cancelled_workers
                or (cancel_ev is not None and cancel_ev.is_set())
                or (job is not None and job.get("status") == "cancelled")
            )
            if is_cancelled and result.status != "cancelled":
                return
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
            if result.status == "done":
                completed_at = time.time()
                meta_refs_to_stamp = list(result.metadata_files or [])
                if meta_refs_to_stamp:
                    # Complete and synchronize sidecar stamping BEFORE exposing terminal
                    # status="done" so cleanup/metadata-edit callers cannot race it.
                    self._stamp_result_metadata(
                        meta_refs_to_stamp,
                        job_id=result.job_id,
                        completed_at=completed_at,
                    )
                job["completed_at"] = completed_at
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
        if result.status == "done":
            try:
                self.evict_outputs()
            except Exception:
                pass

    def _stamp_result_metadata(
        self,
        meta_refs: list[str],
        *,
        job_id: str,
        completed_at: float,
    ) -> None:
        """Persist authoritative job completion timestamp (and missing job_id) across all batch sidecars."""
        try:
            audio_root = self.audio_dir.resolve()
            meta_root = self.metadata_dir.resolve()
        except OSError:
            return
        for ref in meta_refs:
            canonical = self._canonical_output_file(ref, audio_root=audio_root, meta_root=meta_root)
            if canonical is None or canonical.parent != meta_root or canonical.suffix.lower() != ".json":
                continue
            meta = self._read_metadata_safe(canonical)
            if meta is None or self._is_import_metadata(meta):
                continue
            meta["completed_at"] = completed_at
            if not meta.get("job_id"):
                meta["job_id"] = job_id
            try:
                self._write_json_atomic(canonical, meta)
            except OSError:
                continue

    def _read_metadata_safe(self, meta_path: Path) -> dict[str, Any] | None:
        """Read a regular non-symlink metadata JSON file conservatively."""
        try:
            if meta_path.is_symlink():
                return None
            st = os.lstat(meta_path)
            if not stat.S_ISREG(st.st_mode):
                return None
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    @staticmethod
    def _has_audio_ownership_claim(meta: dict[str, Any]) -> bool:
        return any(
            isinstance(meta.get(key), str) and bool(meta.get(key).strip())
            for key in ("output_audio_path", "absolute_output_audio_path")
        )

    def _metadata_owned_audio(
        self,
        meta: dict[str, Any],
        *,
        audio_root: Path,
        meta_root: Path,
    ) -> Path | None:
        """Return the exact audio file recorded as owned by metadata, or None if absent/ambiguous."""
        candidates: list[Path] = []
        for key in ("output_audio_path", "absolute_output_audio_path"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                canonical = self._canonical_output_file(val, audio_root=audio_root, meta_root=meta_root)
                if canonical is None or canonical.parent != audio_root:
                    return None
                candidates.append(canonical)
        if not candidates:
            return None
        first = candidates[0]
        if any(item != first for item in candidates[1:]):
            return None
        return first

    def _metadata_completed_timestamp(self, meta: dict[str, Any], meta_path: Path) -> float | None:
        raw_ts = meta.get("completed_at")
        if isinstance(raw_ts, (int, float)):
            return float(raw_ts)
        created = meta.get("created_at")
        if isinstance(created, str) and created:
            try:
                return datetime.fromisoformat(created).timestamp()
            except ValueError:
                pass
        try:
            return float(os.lstat(meta_path).st_mtime)
        except OSError:
            return None

    def cleanup_job_artifacts(self, job_id: str) -> int:
        """Delete explicitly disposable ephemeral audio and metadata artifacts owned by a terminal job."""
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                return 0
            if job.get("status") in {"queued", "running"}:
                raise RuntimeError("cannot clean up artifacts for an active job")
            mode = str(job.get("mode") or "").lower()
            if mode in {"import", "audio-import", "audio-metadata"} or job.get("ephemeral") is not True:
                return 0
            audio_refs = list(job.get("audio_files") or [])
            meta_refs = list(job.get("metadata_files") or [])

        output_root = self.settings.output_root.resolve()
        audio_root = self.audio_dir.resolve()
        meta_root = self.metadata_dir.resolve()
        if not (self.is_within(audio_root, output_root) and self.is_within(meta_root, output_root)):
            return 0

        # Authoritative ownership rule:
        # 1. A metadata sidecar is disposable ONLY if it is regular, non-symlink JSON with
        #    ephemeral=True, non-import, matching job_id (if recorded), AND if it names an
        #    output_audio_path, this metadata file MUST be that audio file's canonical sidecar
        #    (no conflicting cross-stem ownership claims!).
        # 2. An audio file is disposable ONLY if its own canonical sidecar exists, passes
        #    all checks above, and explicitly names that exact audio file via output_audio_path.
        verified_meta: list[Path] = []
        owned_audio_from_meta: set[Path] = set()
        for ref in meta_refs:
            canonical = self._canonical_output_file(ref, audio_root=audio_root, meta_root=meta_root)
            if canonical is None or canonical.parent != meta_root or canonical.suffix.lower() != ".json":
                continue
            meta = self._read_metadata_safe(canonical)
            if meta is None or self._is_import_metadata(meta) or meta.get("ephemeral") is not True:
                continue
            meta_job_id = meta.get("job_id")
            if meta_job_id is not None and str(meta_job_id) != job_id:
                continue
            owned_audio = self._metadata_owned_audio(meta, audio_root=audio_root, meta_root=meta_root)
            if self._has_audio_ownership_claim(meta) and owned_audio is None:
                # Ambiguous or out-of-root ownership claim (e.g. conflicting relative/absolute paths): reject.
                continue
            if owned_audio is not None:
                expected_sidecar = meta_root / f"{owned_audio.stem}.json"
                if canonical != expected_sidecar:
                    # Conflicting metadata claiming another audio file's ownership: reject both.
                    continue
                owned_audio_from_meta.add(owned_audio)
            verified_meta.append(canonical)

        verified_audio: list[Path] = []
        for ref in audio_refs:
            canonical = self._canonical_output_file(ref, audio_root=audio_root, meta_root=meta_root)
            if canonical is None or canonical.parent != audio_root:
                continue
            if canonical in owned_audio_from_meta:
                verified_audio.append(canonical)
                continue
            # Require authoritative canonical sidecar on disk — never delete unbacked audio files.
            sidecar = meta_root / f"{canonical.stem}.json"
            meta = self._read_metadata_safe(sidecar)
            if meta is None or self._is_import_metadata(meta) or meta.get("ephemeral") is not True:
                continue
            meta_job_id = meta.get("job_id")
            if meta_job_id is not None and str(meta_job_id) != job_id:
                continue
            owned_audio = self._metadata_owned_audio(meta, audio_root=audio_root, meta_root=meta_root)
            if owned_audio != canonical:
                continue
            verified_audio.append(canonical)

        deleted = 0
        deleted_set: set[Path] = set()
        for target in verified_audio + verified_meta:
            if target in deleted_set:
                continue
            try:
                if target.is_symlink():
                    continue
                st = os.lstat(target)
                if not stat.S_ISREG(st.st_mode):
                    continue
                target.unlink(missing_ok=True)
                deleted_set.add(target)
                deleted += 1
            except OSError:
                continue
        with self._lock:
            job = self.jobs.get(job_id)
            if job is not None and deleted > 0:
                job["audio_files"] = []
                job["metadata_files"] = []
                job["updated_at"] = utc_now_iso()
                self._notify_job_locked(job_id)
        return deleted

    def _canonical_output_file(
        self,
        ref: str | Path,
        *,
        audio_root: Path,
        meta_root: Path,
    ) -> Path | None:
        """Normalize a non-symlink output file path under audio_dir or metadata_dir."""
        candidate = Path(ref).expanduser()
        if not candidate.is_absolute():
            candidate = self.settings.project_root / candidate
        try:
            if candidate.is_symlink():
                return None
            parent_resolved = candidate.parent.resolve()
        except OSError:
            return None
        if parent_resolved not in {audio_root, meta_root}:
            return None
        canonical = parent_resolved / candidate.name
        try:
            if canonical.is_symlink():
                return None
        except OSError:
            return None
        return canonical

    @staticmethod
    def _job_completed_timestamp(job: dict[str, Any]) -> float | None:
        raw_ts = job.get("completed_at")
        if isinstance(raw_ts, (int, float)):
            return float(raw_ts)
        updated = job.get("updated_at")
        if isinstance(updated, str) and updated:
            try:
                return datetime.fromisoformat(updated).timestamp()
            except ValueError:
                return None
        return None

    def _protected_output_paths(
        self,
        *,
        now: float | None = None,
        recent_grace_seconds: float = DEFAULT_COMPLETED_GRACE_SECONDS,
    ) -> set[Path]:
        protected: set[Path] = set()
        now_ts = time.time() if now is None else float(now)
        audio_root = self.audio_dir.resolve()
        meta_root = self.metadata_dir.resolve()
        with self._lock:
            active_jobs = [
                dict(job)
                for job in self.jobs.values()
                if job.get("status") in {"queued", "running"}
            ]
            recent_done_jobs: list[dict[str, Any]] = []
            if recent_grace_seconds > 0:
                for job in self.jobs.values():
                    if job.get("status") != "done":
                        continue
                    completed_at = self._job_completed_timestamp(job)
                    if completed_at is None or (now_ts - completed_at) < recent_grace_seconds:
                        recent_done_jobs.append(dict(job))

        def _add_with_pairs(canonical: Path) -> None:
            protected.add(canonical)
            if canonical.parent == audio_root:
                protected.add(meta_root / f"{canonical.stem}.json")
            elif canonical.parent == meta_root:
                for ext in (".wav", ".flac", ".mp3", ".ogg"):
                    protected.add(audio_root / f"{canonical.stem}{ext}")

        for job in active_jobs:
            short = str(job.get("job_id", "")).split("-")[0]
            if short:
                for directory, dir_root in ((self.audio_dir, audio_root), (self.metadata_dir, meta_root)):
                    if directory.is_dir() and not directory.is_symlink():
                        for candidate in directory.glob(f"*{short}*"):
                            if candidate.is_symlink():
                                continue
                            _add_with_pairs(dir_root / candidate.name)
            for ref in list(job.get("audio_files") or []) + list(job.get("metadata_files") or []):
                canonical = self._canonical_output_file(ref, audio_root=audio_root, meta_root=meta_root)
                if canonical is not None:
                    _add_with_pairs(canonical)

        for job in recent_done_jobs:
            for ref in list(job.get("audio_files") or []) + list(job.get("metadata_files") or []):
                canonical = self._canonical_output_file(ref, audio_root=audio_root, meta_root=meta_root)
                if canonical is not None:
                    _add_with_pairs(canonical)
        return protected

    def _job_ephemeral_classification(
        self,
        *,
        audio_root: Path,
        meta_root: Path,
    ) -> tuple[set[Path], set[Path]]:
        ephemeral_paths: set[Path] = set()
        durable_paths: set[Path] = set()
        with self._lock:
            snapshot = [dict(job) for job in self.jobs.values()]
        for job in snapshot:
            mode = str(job.get("mode") or "").lower()
            is_import = mode in {"import", "audio-import"}
            is_ephemeral = (job.get("ephemeral") is True) and not is_import
            for ref in list(job.get("audio_files") or []) + list(job.get("metadata_files") or []):
                canonical = self._canonical_output_file(ref, audio_root=audio_root, meta_root=meta_root)
                if canonical is None:
                    continue
                if is_ephemeral:
                    ephemeral_paths.add(canonical)
                else:
                    durable_paths.add(canonical)
        return ephemeral_paths, durable_paths

    @staticmethod
    def _is_import_metadata(meta: dict[str, Any]) -> bool:
        if meta.get("imported") is True:
            return True
        if str(meta.get("mode") or "").lower() in {"import", "audio-import"}:
            return True
        if str(meta.get("source_type") or "").lower() == "import":
            return True
        source = meta.get("source")
        if isinstance(source, dict) and str(source.get("type") or "").lower() == "import":
            return True
        return False

    def _is_disposable_ephemeral_file(
        self,
        canonical: Path,
        *,
        audio_root: Path,
        meta_root: Path,
        ephemeral_paths: set[Path],
        durable_paths: set[Path],
        now: float,
        grace: float,
    ) -> tuple[bool, Path | None]:
        """Return (is_disposable, exact_paired_path) ONLY for explicitly owned ephemeral artifacts.

        Never guesses extensions across basenames; an audio file is only eligible if
        its canonical sidecar metadata on disk explicitly names that exact file via
        `output_audio_path`. Standalone ephemeral metadata without an audio ownership
        claim remains disposable once past grace.
        """
        try:
            if canonical.is_symlink():
                return False, None
            st = os.lstat(canonical)
            if not stat.S_ISREG(st.st_mode):
                return False, None
        except OSError:
            return False, None

        if canonical in durable_paths:
            return False, None

        if canonical.parent == meta_root:
            if canonical.suffix.lower() != ".json":
                return False, None
            meta = self._read_metadata_safe(canonical)
            if meta is None or self._is_import_metadata(meta) or meta.get("ephemeral") is not True:
                return False, None
            if grace > 0:
                completed_ts = self._metadata_completed_timestamp(meta, canonical)
                if completed_ts is not None and (now - completed_ts) < grace:
                    return False, None
            owned_audio = self._metadata_owned_audio(meta, audio_root=audio_root, meta_root=meta_root)
            if self._has_audio_ownership_claim(meta) and owned_audio is None:
                return False, None
            if owned_audio is not None:
                if canonical != meta_root / f"{owned_audio.stem}.json":
                    return False, None
                if owned_audio in durable_paths:
                    return False, None
            return True, owned_audio

        if canonical.parent == audio_root:
            # Every audio deletion requires its own authoritative, current canonical sidecar
            # on disk; never rely on stale in-memory job paths when no sidecar exists.
            meta_path = meta_root / f"{canonical.stem}.json"
            meta = self._read_metadata_safe(meta_path)
            if meta is None or self._is_import_metadata(meta) or meta.get("ephemeral") is not True:
                return False, None
            owned_audio = self._metadata_owned_audio(meta, audio_root=audio_root, meta_root=meta_root)
            if owned_audio != canonical:
                return False, None
            if grace > 0:
                completed_ts = self._metadata_completed_timestamp(meta, meta_path)
                if completed_ts is not None and (now - completed_ts) < grace:
                    return False, None
            return True, meta_path

        return False, None

    def evict_outputs(
        self,
        *,
        max_bytes: int | None = None,
        ttl_seconds: float | None = None,
        recent_grace_seconds: float | None = None,
    ) -> int:
        """Evict expired or over-quota explicitly ephemeral artifacts in output_root/{audio,metadata}.

        Durable renders, imports, symlinks, unrelated same-stem audio files, active jobs,
        and newly completed unconsumed results within the persisted grace window are never deleted.
        """
        cap = self.settings.max_output_bytes if max_bytes is None else max_bytes
        ttl = self.settings.retention_ttl_seconds if ttl_seconds is None else ttl_seconds
        if cap <= 0 and ttl <= 0:
            return 0
        if recent_grace_seconds is None:
            grace = (
                min(DEFAULT_COMPLETED_GRACE_SECONDS, ttl)
                if ttl > 0
                else DEFAULT_COMPLETED_GRACE_SECONDS
            )
        else:
            grace = max(0.0, float(recent_grace_seconds))

        now = time.time()
        output_root = self.settings.output_root.resolve()
        audio_root = self.audio_dir.resolve()
        meta_root = self.metadata_dir.resolve()
        if not (self.is_within(audio_root, output_root) and self.is_within(meta_root, output_root)):
            return 0

        protected = self._protected_output_paths(now=now, recent_grace_seconds=grace)
        ephemeral_paths, durable_paths = self._job_ephemeral_classification(
            audio_root=audio_root,
            meta_root=meta_root,
        )
        entries: list[tuple[float, int, Path, Path | None]] = []
        total_bytes = 0
        for directory, dir_root in ((self.audio_dir, audio_root), (self.metadata_dir, meta_root)):
            if directory.is_symlink() or not directory.is_dir():
                continue
            for path in directory.iterdir():
                if path.name.startswith(".") or path.is_symlink():
                    continue
                canonical = dir_root / path.name
                try:
                    st = os.lstat(canonical)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                total_bytes += st.st_size
                ok, paired = self._is_disposable_ephemeral_file(
                    canonical,
                    audio_root=audio_root,
                    meta_root=meta_root,
                    ephemeral_paths=ephemeral_paths,
                    durable_paths=durable_paths,
                    now=now,
                    grace=grace,
                )
                if ok:
                    entries.append((st.st_mtime, st.st_size, canonical, paired))

        entries.sort(key=lambda item: item[0])
        removed: set[Path] = set()

        def _remove_with_pair(target: Path, paired: Path | None) -> int:
            nonlocal total_bytes
            # Never guess extensions: only target and its exact recorded partner.
            candidates = [target]
            if paired is not None and paired != target:
                candidates.append(paired)
            approved: list[tuple[Path, int]] = []
            for item in candidates:
                if item in removed or item in protected or item in durable_paths:
                    continue
                if item.parent not in {audio_root, meta_root}:
                    continue
                try:
                    if item.is_symlink():
                        continue
                    st = os.lstat(item)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                item_ok, _ = self._is_disposable_ephemeral_file(
                    item,
                    audio_root=audio_root,
                    meta_root=meta_root,
                    ephemeral_paths=ephemeral_paths,
                    durable_paths=durable_paths,
                    now=now,
                    grace=grace,
                )
                if not item_ok:
                    continue
                approved.append((item, st.st_size))

            count = 0
            for item, size in approved:
                try:
                    if item.is_symlink():
                        continue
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
            for mtime, _size, path, paired in entries:
                if mtime < cutoff and path not in protected and path not in removed:
                    deleted += _remove_with_pair(path, paired)
        if cap > 0 and total_bytes > cap:
            for _mtime, _size, path, paired in entries:
                if total_bytes <= cap:
                    break
                if path not in protected and path not in removed:
                    deleted += _remove_with_pair(path, paired)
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
