from __future__ import annotations

import atexit
import collections
import json
import math
import os
import platform
import select
import signal
import subprocess
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import soundfile as sf

from oram_sa3_server.config import Settings
from oram_sa3_server.job_runner import terminate_process
from oram_sa3_server.providers.base import AudioGenerationProvider
from oram_sa3_server.schemas import (
    AudioToAudioRequest,
    ContinueRequest,
    GenerateRequest,
    GenerationResult,
    InpaintRequest,
)

# Captured at import time so existing legacy unit tests that monkeypatch
# `subprocess.Popen` to assert CLI flags continue to exercise the legacy path
# unless `ORAM_MLX_RESIDENT_WORKER=1` is explicitly requested.
_REAL_POPEN = subprocess.Popen
_LIVE_PROVIDERS: weakref.WeakSet[StableAudioMLXProvider] = weakref.WeakSet()


def _cleanup_live_providers() -> None:
    for provider in list(_LIVE_PROVIDERS):
        try:
            provider.close()
        except Exception:
            pass


atexit.register(_cleanup_live_providers)


class _MLXResidentWorkerClient:
    """Manages a persistent resident MLX worker subprocess speaking JSON lines over stdio."""

    def __init__(
        self,
        *,
        python_executable: Path,
        worker_script: Path,
        mlx_dir: Path,
        settings: Settings,
        cancel_grace_seconds: float = 1.5,
    ) -> None:
        self.python_executable = python_executable
        self.worker_script = worker_script
        self.mlx_dir = mlx_dir
        self.settings = settings
        self.cancel_grace_seconds = max(0.1, float(cancel_grace_seconds))

        self._io_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self._stderr_thread: threading.Thread | None = None
        self._stdout_buf = bytearray()
        self._req_counter = 0

    def is_alive(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def stderr_tail(self) -> str:
        return "".join(self._stderr_lines).strip()

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["ORAM_MLX_IDLE_TTL_SECONDS"] = str(self.settings.mlx_idle_ttl_seconds)
        env["ORAM_MLX_SAME_L_DTYPE"] = str(self.settings.mlx_same_l_dtype)
        env["ORAM_MLX_SAFETENSORS_CACHE"] = "1" if self.settings.mlx_safetensors_cache else "0"
        if self.settings.mlx_safetensors_cache_dir:
            env["ORAM_MLX_SAFETENSORS_CACHE_DIR"] = self.settings.mlx_safetensors_cache_dir
        env["ORAM_MLX_COMPILE"] = "1" if self.settings.mlx_compile else "0"
        env["ORAM_MLX_PROMPT_CACHE_SIZE"] = str(self.settings.mlx_prompt_cache_size)
        env["ORAM_MLX_OUTPUT_SUBTYPE"] = str(self.settings.mlx_output_subtype)
        return env

    def _drain_stderr(self, pipe) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                self._stderr_lines.append(raw.decode("utf-8", errors="replace"))
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _spawn_locked(self) -> subprocess.Popen[bytes]:
        self._kill_locked()
        self._stderr_lines.clear()
        self._stdout_buf.clear()
        cmd = [
            str(self.python_executable),
            "-u",
            str(self.worker_script),
            "--mlx-dir",
            str(self.mlx_dir),
            "--idle-ttl",
            str(self.settings.mlx_idle_ttl_seconds),
        ]
        # Executable is the validated local MLX venv Python; arguments never pass through a shell.
        proc = subprocess.Popen(  # nosemgrep: python.django.security.injection.command.subprocess-injection.subprocess-injection
            cmd,
            cwd=str(self.mlx_dir),
            env=self._build_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._proc = proc
        for stream in (proc.stdin, proc.stdout):
            if stream is None:
                self._kill_locked()
                raise RuntimeError("MLX resident worker pipe missing")
            try:
                os.set_blocking(stream.fileno(), False)
            except OSError as exc:
                self._kill_locked()
                raise RuntimeError("failed to configure non-blocking MLX worker pipe") from exc
        if proc.stderr is not None:
            t = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                name="mlx-worker-stderr",
                daemon=True,
            )
            t.start()
            self._stderr_thread = t
        return proc

    def _ensure_proc(self) -> subprocess.Popen[bytes]:
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc
            return self._spawn_locked()

    def _kill_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_buf.clear()
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        terminate_process(proc, grace_seconds=0.5)
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass

    def _kill(self) -> None:
        with self._proc_lock:
            self._kill_locked()

    def cancel_active(self, cancel_file: Path | None = None) -> None:
        """Signal instant cancellation via cancel flag file + SIGUSR1."""
        if cancel_file is not None:
            try:
                cancel_file.parent.mkdir(parents=True, exist_ok=True)
                cancel_file.write_text("cancel\n", encoding="utf-8")
            except OSError:
                pass
        with self._proc_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and hasattr(signal, "SIGUSR1"):
                try:
                    os.kill(proc.pid, signal.SIGUSR1)
                except OSError:
                    pass

    def _write_with_deadline(
        self,
        proc: subprocess.Popen[bytes],
        data: bytes,
        *,
        deadline: float,
        timeout: float,
        cancel_file: Path | None,
        is_cancelled: Callable[[], bool] | None,
    ) -> bool:
        if proc.stdin is None:
            raise BrokenPipeError("MLX resident worker stdin is closed")
        fd = proc.stdin.fileno()
        try:
            os.set_blocking(fd, False)
        except OSError as exc:
            self._kill()
            raise RuntimeError("failed to configure non-blocking MLX worker stdin") from exc
        view = memoryview(data)
        written = 0
        total = len(data)
        cancel_sent_at: float | None = None

        while written < total:
            now = time.monotonic()
            if is_cancelled is not None and is_cancelled():
                if cancel_sent_at is None:
                    self.cancel_active(cancel_file)
                    cancel_sent_at = now
                if written == 0 or (now - cancel_sent_at) >= self.cancel_grace_seconds:
                    if written > 0:
                        self._kill()
                    return False

            remaining = deadline - now
            if remaining <= 0:
                self._kill()
                raise TimeoutError(f"MLX resident worker timed out after {timeout:.2f} seconds.")

            wait = min(0.05, max(0.002, remaining))
            try:
                _, writable, _ = select.select([], [fd], [], wait)
            except InterruptedError:
                continue
            except (ValueError, OSError) as exc:
                raise BrokenPipeError("MLX resident worker stdin unavailable") from exc
            if not writable:
                continue
            try:
                n = os.write(fd, view[written:])
            except (BlockingIOError, InterruptedError):
                continue
            if n <= 0:
                raise BrokenPipeError("MLX resident worker stdin closed during write")
            written += n
        return True

    def _read_line_with_cancel(
        self,
        proc: subprocess.Popen[bytes],
        *,
        deadline: float,
        timeout: float,
        cancel_file: Path | None,
        is_cancelled: Callable[[], bool] | None,
    ) -> bytes | None:
        if proc.stdout is None:
            return b""
        fd = proc.stdout.fileno()
        try:
            os.set_blocking(fd, False)
        except OSError as exc:
            self._kill()
            raise RuntimeError("failed to configure non-blocking MLX worker stdout") from exc
        cancel_sent_at: float | None = None

        while True:
            nl = self._stdout_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._stdout_buf[: nl + 1])
                del self._stdout_buf[: nl + 1]
                return line

            now = time.monotonic()
            if is_cancelled is not None and is_cancelled():
                if cancel_sent_at is None:
                    self.cancel_active(cancel_file)
                    cancel_sent_at = now
                elif (now - cancel_sent_at) >= self.cancel_grace_seconds:
                    # Worker did not respond cleanly within grace window: terminate & respawn next time.
                    self._kill()
                    return None

            remaining = deadline - now
            if remaining <= 0:
                self._kill()
                raise TimeoutError(f"MLX resident worker timed out after {timeout:.2f} seconds.")

            wait = min(0.05, max(0.002, remaining))
            try:
                ready, _, _ = select.select([fd], [], [], wait)
            except (InterruptedError, ValueError, OSError):
                if proc.poll() is not None:
                    return b""
                continue
            if not ready:
                continue
            try:
                chunk = os.read(fd, 65536)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                return b""
            if not chunk:
                return b""
            self._stdout_buf.extend(chunk)

    def request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
        cancel_file: Path | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        with self._io_lock:
            self._req_counter += 1
            req_id = f"req-{self._req_counter}-{uuid4().hex[:8]}"
            body = {"id": req_id, **payload}
            encoded = (json.dumps(body, separators=(",", ":")) + "\n").encode("utf-8")
            deadline = time.monotonic() + max(0.01, float(timeout))

            # Retry once if the cached process had exited before accepting the write.
            proc: subprocess.Popen[bytes] | None = None
            for attempt in range(2):
                proc = self._ensure_proc()
                try:
                    wrote = self._write_with_deadline(
                        proc,
                        encoded,
                        deadline=deadline,
                        timeout=timeout,
                        cancel_file=cancel_file,
                        is_cancelled=is_cancelled,
                    )
                    if not wrote:
                        return {"id": req_id, "ok": False, "cancelled": True, "error": "job cancelled"}
                    break
                except TimeoutError:
                    raise
                except (BrokenPipeError, OSError):
                    self._kill()
                    if attempt == 1:
                        raise RuntimeError(
                            f"MLX resident worker failed to accept request. stderr: {self.stderr_tail() or 'empty'}"
                        )

            assert proc is not None
            raw_line = self._read_line_with_cancel(
                proc,
                deadline=deadline,
                timeout=timeout,
                cancel_file=cancel_file,
                is_cancelled=is_cancelled,
            )
            if raw_line is None:
                return {"id": req_id, "ok": False, "cancelled": True, "error": "job cancelled"}
            if raw_line == b"":
                rc = proc.poll()
                # Allow stderr reader a brief moment to collect crash traceback.
                time.sleep(0.03)
                stderr_text = self.stderr_tail()
                self._kill()
                raise RuntimeError(
                    f"MLX resident worker exited unexpectedly (code {rc}). "
                    f"stderr: {stderr_text or 'empty'}"
                )

            try:
                resp = json.loads(raw_line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                self._kill()
                raise RuntimeError(
                    f"MLX resident worker returned malformed JSON: {exc}"
                ) from exc
            if not isinstance(resp, dict):
                self._kill()
                raise RuntimeError("MLX resident worker returned non-object JSON response")
            if resp.get("id") != req_id:
                self._kill()
                raise RuntimeError(
                    f"MLX resident worker response id mismatch: expected {req_id!r}, got {resp.get('id')!r}"
                )
            return resp

    def close(self) -> None:
        if not self.is_alive():
            self._kill()
            return
        acquired = self._io_lock.acquire(timeout=0.5)
        try:
            with self._proc_lock:
                proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b'{"id":"shutdown","op":"shutdown"}\n')
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
        finally:
            self._kill()
            if acquired:
                self._io_lock.release()


class StableAudioMLXProvider(AudioGenerationProvider):
    provider_id = "stable_audio_mlx"
    sample_rate = 44100

    def __init__(self, storage, settings: Settings) -> None:
        super().__init__(storage)
        self.settings = settings
        self.current_device = (
            "mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "unknown"
        )
        self._worker_lock = threading.Lock()
        self._worker: _MLXResidentWorkerClient | None = None
        _LIVE_PROVIDERS.add(self)

    def is_available(self) -> bool:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            self.last_error = "MLX provider requires Apple Silicon."
            return False
        has_sa3 = self.sa3_binary().is_file()
        has_resident = (
            self.mlx_venv_python().is_file()
            and self.worker_script().is_file()
            and (self.mlx_dir() / "scripts" / "sa3_mlx.py").is_file()
        )
        if not (has_sa3 or has_resident):
            self.last_error = (
                "MLX sa3 binary was not found. Run scripts/install_local_engine.sh "
                "or set GERMINATOR_MLX_REPO_DIR."
            )
            return False
        self.last_error = None
        return True

    def list_models(self) -> list[str]:
        return ["sm-sfx", "sm-music", "medium", "medium-mlx"]

    def _use_resident_worker(self) -> bool:
        if not getattr(self.settings, "mlx_resident_worker", True):
            return False
        explicit = bool(getattr(self.settings, "mlx_resident_worker_explicit", False))
        if not explicit and subprocess.Popen is not _REAL_POPEN:
            return False
        return self.mlx_venv_python().is_file() and self.worker_script().is_file()

    def _get_worker(self) -> _MLXResidentWorkerClient:
        with self._worker_lock:
            if self._worker is None:
                self._worker = _MLXResidentWorkerClient(
                    python_executable=self.mlx_venv_python(),
                    worker_script=self.worker_script(),
                    mlx_dir=self.mlx_dir(),
                    settings=self.settings,
                )
            return self._worker

    def worker_status(self) -> dict[str, Any]:
        with self._worker_lock:
            worker = self._worker
        if worker is None or not worker.is_alive():
            return {"alive": False, "resident_enabled": self._use_resident_worker()}
        resp = worker.request({"op": "ping"}, timeout=10.0)
        return {"alive": True, "resident_enabled": True, **resp}

    def unload(self, targets: list[str] | None = None) -> dict[str, Any]:
        with self._worker_lock:
            worker = self._worker
        self.loaded_model_id = None
        if worker is not None and worker.is_alive():
            return worker.request({"op": "unload", "targets": targets or ["all"]}, timeout=15.0)
        return {"ok": True, "status": "unloaded"}

    def close(self) -> None:
        with self._worker_lock:
            worker = self._worker
            self._worker = None
        self.loaded_model_id = None
        if worker is not None:
            worker.close()

    def load_model(self, model_id: str, device: str = "auto") -> dict:
        dit = self._map_model(model_id)
        if dit not in {"sm-music", "sm-sfx", "medium"}:
            raise ValueError(f"unknown MLX model: {model_id}")
        if self._use_resident_worker():
            if not self.is_available():
                raise RuntimeError(self.last_error or "MLX provider is not available")
            decoder = self._decoder_for_model(model_id)
            worker = self._get_worker()
            resp = worker.request(
                {
                    "op": "load_model",
                    "dit": dit,
                    "decoder": decoder,
                    "dit_dtype": "fp16",
                    "same_l_dtype": getattr(self.settings, "mlx_same_l_dtype", "fp32"),
                },
                timeout=self.settings.provider_timeout_seconds,
            )
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error") or "MLX resident worker failed to load model")
            self.loaded_model_id = model_id
            self.current_device = "mlx"
            self.last_error = None
            total_ms = (resp.get("timings_ms") or {}).get("total")
            detail = (
                f"Resident MLX worker loaded {dit} + {decoder}"
                + (f" in {total_ms:.0f} ms." if isinstance(total_ms, (int, float)) else ".")
            )
            return {
                "provider": self.provider_id,
                "model": model_id,
                "device": self.current_device,
                "status": "loaded",
                "detail": detail,
            }

        self.loaded_model_id = model_id
        self.current_device = "mlx"
        return {
            "provider": self.provider_id,
            "model": model_id,
            "device": self.current_device,
            "status": "ready",
            "detail": "MLX loads weights in the sa3 subprocess.",
        }

    def generate(self, request: GenerateRequest) -> GenerationResult:
        return self._run_sa3(request, "text-to-audio")

    def audio_to_audio(self, request: AudioToAudioRequest) -> GenerationResult:
        return self._run_sa3(request, "audio-to-audio")

    def inpaint(self, request: InpaintRequest) -> GenerationResult:
        return self._run_sa3(request, "inpainting")

    def continue_audio(self, request: ContinueRequest) -> GenerationResult:
        inpaint_request = InpaintRequest(
            **request.model_dump(
                exclude={"source_duration", "target_duration", "duration", "job_id"}
            ),
            inpaint_ranges=[(request.source_duration, request.target_duration)],
            duration=request.target_duration,
            job_id=request.job_id,
        )
        return self._run_sa3(inpaint_request, "continuation")

    def _run_sa3(self, request, mode: str) -> GenerationResult:
        job_id = request.job_id or self.storage.new_job(
            mode, request.model_dump(exclude={"job_id"})
        )
        if request.lora:
            raise ValueError("MLX does not support LoRA")
        self.storage.update_job(job_id, metrics={"decoder": self._decoder_for_model(request.model)})
        count = request.batch_size if mode == "text-to-audio" else 1
        paths = self.storage.reserve_paths(request=request, mode=mode, job_id=job_id, count=count)
        first_seed = request.seed if request.seed >= 0 else self.storage.random_seed()

        if not self.is_available():
            return self.storage.write_error_metadata(
                request=request,
                mode=mode,
                job_id=job_id,
                error=self.last_error or "MLX provider is not available",
                provider=self.provider_id,
                model=request.model,
            )

        if self._use_resident_worker():
            return self._run_resident(
                request=request,
                mode=mode,
                job_id=job_id,
                paths=paths,
                first_seed=first_seed,
            )

        if isinstance(request, InpaintRequest) and len(request.inpaint_ranges) > 1:
            return self._run_multi_range_inpaint(
                request=request,
                mode=mode,
                job_id=job_id,
                paths=paths[0],
                first_seed=first_seed,
            )

        audio_files: list[str] = []
        metadata_files: list[str] = []
        ephemeral = bool(getattr(request, "ephemeral", False))
        for index, (audio_path, metadata_path) in enumerate(paths):
            if self._is_cancelled(job_id):
                return self._record_cancelled(request, mode, job_id, first_seed, [audio_path])
            seed = (
                first_seed + index
                if request.seed >= 0
                else (first_seed if index == 0 else self.storage.random_seed())
            )
            try:
                command = self._build_command(request, audio_path, seed)
            except Exception as exc:
                return self.storage.write_error_metadata(
                    request=request,
                    mode=mode,
                    job_id=job_id,
                    error=str(exc),
                    provider=self.provider_id,
                    model=request.model,
                )

            process = self._run_pass(request, command, audio_path, job_id=job_id)
            if process.get("cancelled") or self._is_cancelled(job_id):
                self._cleanup_paths([audio_path])
                return self._record_cancelled(request, mode, job_id, first_seed, [])
            command_text = process["command"]
            stdout, stderr = process["stdout"], process["stderr"]
            returncode, error = process["returncode"], process["error"]
            if error is not None or returncode != 0:
                error = error or f"MLX sa3 exited with code {returncode}. stderr: {stderr.strip() or 'empty'}"
                if ephemeral:
                    self._cleanup_paths([audio_path])
                    result = GenerationResult(
                        job_id=job_id,
                        status="error",
                        audio_files=audio_files,
                        metadata_files=metadata_files,
                        seed=first_seed,
                        duration=request.duration,
                        sample_rate=self.sample_rate,
                        error=error,
                        provider=self.provider_id,
                        model=request.model,
                        mode=mode,
                        ephemeral=True,
                    )
                    self.storage.record_result(result)
                    return result
                self.storage.write_metadata(
                    metadata_path=metadata_path,
                    request=request,
                    mode=mode,
                    provider=self.provider_id,
                    model=request.model,
                    seed=seed,
                    output_audio_path=audio_path if audio_path.exists() else None,
                    sample_rate=self.sample_rate if audio_path.exists() else None,
                    status="error",
                    error=error,
                    extra={
                        "batch_index": index,
                        "command": command_text,
                        "stdout": stdout,
                        "stderr": stderr,
                        "returncode": returncode,
                    },
                )
                result = GenerationResult(
                    job_id=job_id,
                    status="error",
                    audio_files=audio_files,
                    metadata_files=metadata_files + [self.storage.relative_path(metadata_path)],
                    seed=first_seed,
                    duration=request.duration,
                    sample_rate=self.sample_rate,
                    error=error,
                    provider=self.provider_id,
                    model=request.model,
                    mode=mode,
                    ephemeral=ephemeral,
                )
                self.storage.record_result(result)
                return result

            self.storage.write_metadata(
                metadata_path=metadata_path,
                request=request,
                mode=mode,
                provider=self.provider_id,
                model=request.model,
                seed=seed,
                output_audio_path=audio_path,
                sample_rate=self.sample_rate,
                status="done",
                extra={
                    "batch_index": index,
                    "command": command_text,
                    "stdout": stdout,
                    "stderr": stderr,
                },
            )
            audio_files.append(self.storage.relative_path(audio_path))
            metadata_files.append(self.storage.relative_path(metadata_path))

        result = GenerationResult(
            job_id=job_id,
            status="done",
            audio_files=audio_files,
            metadata_files=metadata_files,
            seed=first_seed,
            duration=request.duration,
            sample_rate=self.sample_rate,
            provider=self.provider_id,
            model=request.model,
            mode=mode,
            ephemeral=ephemeral,
        )
        self.storage.record_result(result)
        return result

    def _run_resident(
        self,
        *,
        request,
        mode: str,
        job_id: str,
        paths: list[tuple[Path, Path]],
        first_seed: int,
    ) -> GenerationResult:
        dit = self._map_model(request.model)
        if dit not in {"sm-music", "sm-sfx", "medium"}:
            return self.storage.write_error_metadata(
                request=request,
                mode=mode,
                job_id=job_id,
                error=f"unknown MLX model: {request.model}",
                provider=self.provider_id,
                model=request.model,
            )

        ephemeral = bool(getattr(request, "ephemeral", False))
        audio_paths = [audio_path for audio_path, _ in paths]
        if self._is_cancelled(job_id):
            return self._record_cancelled(request, mode, job_id, first_seed, audio_paths)

        seeds = [
            first_seed + index
            if request.seed >= 0
            else (first_seed if index == 0 else self.storage.random_seed())
            for index in range(len(paths))
        ]
        payload: dict[str, Any] = {
            "op": "generate",
            "dit": dit,
            "decoder": self._decoder_for_model(request.model),
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt or None,
            "seconds": float(request.duration),
            "steps": int(request.steps),
            "cfg": float(request.cfg_scale),
            "seeds": seeds,
            "outputs": [str(p.resolve()) for p in audio_paths],
            "dit_dtype": "fp16",
            "same_l_dtype": getattr(self.settings, "mlx_same_l_dtype", "fp32"),
            "output_subtype": getattr(self.settings, "mlx_output_subtype", "PCM_24"),
        }

        try:
            if isinstance(request, AudioToAudioRequest):
                payload["init_audio"] = self._resolve_input(request.input_audio_path)
                payload["init_noise_level"] = float(request.init_noise_level)
            elif isinstance(request, InpaintRequest):
                payload["init_audio"] = self._resolve_input(request.input_audio_path)
                payload["inpaint_ranges"] = [[float(s), float(e)] for s, e in request.inpaint_ranges]
                payload["restore_context"] = True
        except Exception as exc:
            return self.storage.write_error_metadata(
                request=request,
                mode=mode,
                job_id=job_id,
                error=str(exc),
                provider=self.provider_id,
                model=request.model,
            )

        cancel_file = Path(tempfile.gettempdir()) / f"oram_mlx_cancel_{job_id}_{uuid4().hex[:8]}.flag"
        payload["cancel_file"] = str(cancel_file)

        worker = self._get_worker()
        unregister = lambda: None  # noqa: E731
        if self.storage is not None and job_id:
            unregister = self.storage.register_cancel_hook(
                job_id,
                lambda cf=cancel_file, w=worker: w.cancel_active(cf),
            )

        resp: dict[str, Any] | None = None
        error: str | None = None
        try:
            resp = worker.request(
                payload,
                timeout=self.settings.provider_timeout_seconds,
                cancel_file=cancel_file,
                is_cancelled=lambda: self._is_cancelled(job_id),
            )
        except TimeoutError as exc:
            error = str(exc)
        except Exception as exc:
            error = str(exc)
        finally:
            unregister()
            try:
                cancel_file.unlink(missing_ok=True)
            except OSError:
                pass

        if (resp is not None and resp.get("cancelled")) or self._is_cancelled(job_id):
            return self._record_cancelled(request, mode, job_id, first_seed, audio_paths)

        if error is None and (resp is None or not resp.get("ok")):
            error = (resp or {}).get("error") or "MLX resident worker failed"

        expected_frames = max(1, round(request.duration * self.sample_rate))
        if error is None:
            for audio_path in audio_paths:
                try:
                    info = sf.info(audio_path)
                    if (
                        info.samplerate != self.sample_rate
                        or info.channels != 2
                        or info.frames != expected_frames
                        or info.frames < 1
                    ):
                        error = "MLX resident worker returned an incomplete or unsupported WAV"
                        break
                except (OSError, sf.LibsndfileError):
                    error = "MLX resident worker returned no readable WAV"
                    break

        if error is not None:
            self._cleanup_paths(audio_paths)
            if ephemeral:
                result = GenerationResult(
                    job_id=job_id,
                    status="error",
                    audio_files=[],
                    metadata_files=[],
                    seed=first_seed,
                    duration=request.duration,
                    sample_rate=self.sample_rate,
                    error=error,
                    provider=self.provider_id,
                    model=request.model,
                    mode=mode,
                    ephemeral=True,
                )
                self.storage.record_result(result)
                return result
            first_meta = paths[0][1]
            self.storage.write_metadata(
                metadata_path=first_meta,
                request=request,
                mode=mode,
                provider=self.provider_id,
                model=request.model,
                seed=first_seed,
                output_audio_path=None,
                sample_rate=None,
                status="error",
                error=error,
                extra={
                    "worker_mode": "resident",
                    "stderr": worker.stderr_tail(),
                },
            )
            result = GenerationResult(
                job_id=job_id,
                status="error",
                audio_files=[],
                metadata_files=[self.storage.relative_path(first_meta)],
                seed=first_seed,
                duration=request.duration,
                sample_rate=self.sample_rate,
                error=error,
                provider=self.provider_id,
                model=request.model,
                mode=mode,
                ephemeral=ephemeral,
            )
            self.storage.record_result(result)
            return result

        self.loaded_model_id = request.model
        timings_ms = (resp or {}).get("timings_ms") or {}
        worker_metrics = (resp or {}).get("metrics") or {}
        self.storage.update_job(
            job_id,
            metrics={
                "decoder": self._decoder_for_model(request.model),
                "worker_mode": "resident",
                "timings_ms": timings_ms,
                **{k: v for k, v in worker_metrics.items() if k != "decoder"},
            },
        )

        audio_files: list[str] = []
        metadata_files: list[str] = []
        is_multi_inpaint = isinstance(request, InpaintRequest) and len(request.inpaint_ranges) > 1
        for index, ((audio_path, metadata_path), seed) in enumerate(zip(paths, seeds)):
            extra: dict[str, Any] = {
                "batch_index": index,
                "batch_size": len(paths),
                "worker_mode": "resident",
                "timings_ms": timings_ms,
                "worker_metrics": worker_metrics,
            }
            if is_multi_inpaint:
                extra["multi_range_strategy"] = "single_pass_mlx_inpaint"
            self.storage.write_metadata(
                metadata_path=metadata_path,
                request=request,
                mode=mode,
                provider=self.provider_id,
                model=request.model,
                seed=seed,
                output_audio_path=audio_path,
                sample_rate=self.sample_rate,
                status="done",
                extra=extra,
            )
            audio_files.append(self.storage.relative_path(audio_path))
            metadata_files.append(self.storage.relative_path(metadata_path))

        result = GenerationResult(
            job_id=job_id,
            status="done",
            audio_files=audio_files,
            metadata_files=metadata_files,
            seed=first_seed,
            duration=request.duration,
            sample_rate=self.sample_rate,
            provider=self.provider_id,
            model=request.model,
            mode=mode,
            ephemeral=ephemeral,
        )
        self.storage.record_result(result)
        return result

    def _legacy_inpaint_bounds(self, request: InpaintRequest) -> tuple[float, float, float]:
        """Compute latent-aligned `(start, end, cli_duration)` for legacy `sa3` inpaint."""
        start, end = request.inpaint_ranges[0]
        step = 4096 / self.sample_rate
        lo = max(0, math.floor(start / step))
        hi = max(lo + 1, math.ceil(end / step))
        aligned_start = lo * step
        aligned_end = hi * step
        cli_duration = max(float(request.duration), aligned_end)
        return aligned_start, aligned_end, cli_duration

    def _build_command(self, request, audio_path: Path, seed: int) -> list[str]:
        if self._map_model(request.model) not in {"sm-music", "sm-sfx", "medium"}:
            raise ValueError(f"unknown MLX model: {request.model}")
        if isinstance(request, InpaintRequest) and len(request.inpaint_ranges) > 1:
            raise ValueError(
                "Build one MLX inpaint command per range, then run them sequentially."
            )

        cli_duration = float(request.duration)
        inpaint_args: list[str] = []
        if isinstance(request, InpaintRequest):
            input_path = self._resolve_input(request.input_audio_path)
            # Align [start, end) to covering 4096-frame latent boundaries [floor, ceil)
            # and widen --seconds when trailing-edge alignment exceeds request.duration.
            aligned_start, aligned_end, cli_duration = self._legacy_inpaint_bounds(request)
            inpaint_args = [
                "--init-audio",
                input_path,
                "--inpaint-range",
                f"{aligned_start},{aligned_end}",
            ]

        command = [
            str(self.sa3_binary()),
            "--prompt",
            request.prompt,
            "--dit",
            self._map_model(request.model),
            "--decoder",
            self._decoder_for_model(request.model),
            "--seconds",
            str(cli_duration),
            "--out",
            str(audio_path.resolve()),
            "--cfg",
            str(request.cfg_scale),
            "--steps",
            str(request.steps),
            "--seed",
            str(seed),
        ]
        if request.negative_prompt:
            command.extend(["--negative-prompt", request.negative_prompt])
        if isinstance(request, AudioToAudioRequest):
            input_path = self._resolve_input(request.input_audio_path)
            command.extend(["--init-audio", input_path])
            command.extend(["--init-noise-level", str(request.init_noise_level)])
        if inpaint_args:
            command.extend(inpaint_args)
        return command

    def _run_multi_range_inpaint(
        self,
        *,
        request: InpaintRequest,
        mode: str,
        job_id: str,
        paths: tuple[Path, Path],
        first_seed: int,
    ) -> GenerationResult:
        audio_path, metadata_path = paths
        scratch_dir = self.settings.output_root / "intermediate"
        scratch_dir.mkdir(parents=True, exist_ok=True)

        current_source = self._resolve_input(request.input_audio_path)
        commands: list[str] = []
        stdouts: list[str] = []
        stderrs: list[str] = []
        returncodes: list[int] = []
        range_seeds: list[int] = []
        intermediate_files: list[str] = []
        intermediate_paths: list[Path] = []

        for index, range_pair in enumerate(request.inpaint_ranges):
            seed = (
                first_seed + index
                if request.seed >= 0
                else (first_seed if index == 0 else self.storage.random_seed())
            )
            range_seeds.append(seed)
            is_last_range = index == len(request.inpaint_ranges) - 1
            target_path = (
                audio_path
                if is_last_range
                else scratch_dir / f"{audio_path.stem}_range_{index + 1:02d}.wav"
            )
            single_request = request.model_copy(
                update={
                    "input_audio_path": current_source,
                    "inpaint_ranges": [range_pair],
                }
            )
            try:
                command = self._build_command(single_request, target_path, seed)
            except Exception as exc:
                self._cleanup_paths(intermediate_paths)
                return self.storage.write_error_metadata(
                    request=request,
                    mode=mode,
                    job_id=job_id,
                    error=str(exc),
                    provider=self.provider_id,
                    model=request.model,
                )

            if not is_last_range:
                intermediate_paths.append(target_path)
            if self._is_cancelled(job_id):
                self._cleanup_paths(intermediate_paths + [audio_path])
                return self._record_cancelled(request, mode, job_id, first_seed, [])
            process = self._run_pass(single_request, command, target_path, job_id=job_id)
            if process.get("cancelled") or self._is_cancelled(job_id):
                self._cleanup_paths(intermediate_paths + [target_path, audio_path])
                return self._record_cancelled(request, mode, job_id, first_seed, [])
            commands.append(process["command"])
            stdouts.append(process["stdout"])
            stderrs.append(process["stderr"])
            returncodes.append(process["returncode"])

            error = process["error"]
            if error is None and process["returncode"] != 0:
                error = (
                    f"MLX sa3 exited with code {process['returncode']} on range "
                    f"{index + 1}/{len(request.inpaint_ranges)}. "
                    f"stderr: {process['stderr'].strip() or 'empty'}"
                )
            if error is not None:
                self._cleanup_paths(intermediate_paths)
                ephemeral = bool(getattr(request, "ephemeral", False))
                if ephemeral:
                    self._cleanup_paths([target_path, audio_path])
                    result = GenerationResult(
                        job_id=job_id,
                        status="error",
                        audio_files=[],
                        metadata_files=[],
                        seed=first_seed,
                        duration=request.duration,
                        sample_rate=self.sample_rate,
                        error=error,
                        provider=self.provider_id,
                        model=request.model,
                        mode=mode,
                        ephemeral=True,
                    )
                    self.storage.record_result(result)
                    return result
                self.storage.write_metadata(
                    metadata_path=metadata_path,
                    request=request,
                    mode=mode,
                    provider=self.provider_id,
                    model=request.model,
                    seed=first_seed,
                    output_audio_path=target_path if target_path.exists() else None,
                    sample_rate=self.sample_rate if target_path.exists() else None,
                    status="error",
                    error=error,
                    extra={
                        "multi_range_strategy": "sequential_mlx_inpaint",
                        "failed_range_index": index,
                        "commands": commands,
                        "stdout": stdouts,
                        "stderr": stderrs,
                        "returncodes": returncodes,
                        "range_seeds": range_seeds,
                        "intermediate_files": intermediate_files,
                    },
                )
                result = GenerationResult(
                    job_id=job_id,
                    status="error",
                    audio_files=[],
                    metadata_files=[self.storage.relative_path(metadata_path)],
                    seed=first_seed,
                    duration=request.duration,
                    sample_rate=self.sample_rate,
                    error=error,
                    provider=self.provider_id,
                    model=request.model,
                    mode=mode,
                    ephemeral=ephemeral,
                )
                self.storage.record_result(result)
                return result

            if not is_last_range:
                intermediate_files.append(self.storage.relative_path(target_path))
                current_source = str(target_path.resolve())

        # The run succeeded; only the final output is needed. Remove the
        # per-range scratch files so output/intermediate does not grow unbounded.
        self._cleanup_paths(intermediate_paths)

        self.storage.write_metadata(
            metadata_path=metadata_path,
            request=request,
            mode=mode,
            provider=self.provider_id,
            model=request.model,
            seed=first_seed,
            output_audio_path=audio_path,
            sample_rate=self.sample_rate,
            status="done",
            extra={
                "multi_range_strategy": "sequential_mlx_inpaint",
                "commands": commands,
                "stdout": stdouts,
                "stderr": stderrs,
                "returncodes": returncodes,
                "range_seeds": range_seeds,
                "intermediate_files": intermediate_files,
                "intermediate_files_cleaned": True,
            },
        )
        result = GenerationResult(
            job_id=job_id,
            status="done",
            audio_files=[self.storage.relative_path(audio_path)],
            metadata_files=[self.storage.relative_path(metadata_path)],
            seed=first_seed,
            duration=request.duration,
            sample_rate=self.sample_rate,
            provider=self.provider_id,
            model=request.model,
            mode=mode,
            ephemeral=bool(getattr(request, "ephemeral", False)),
        )
        self.storage.record_result(result)
        return result

    def _is_cancelled(self, job_id: str | None) -> bool:
        if self.storage is None or not job_id:
            return False
        checker = getattr(self.storage, "is_job_cancelled", None)
        return checker(job_id) is True if callable(checker) else False

    def _record_cancelled(
        self,
        request,
        mode: str,
        job_id: str,
        seed: int,
        cleanup_paths: list[Path],
    ) -> GenerationResult:
        self._cleanup_paths(cleanup_paths)
        result = GenerationResult(
            job_id=job_id,
            status="cancelled",
            audio_files=[],
            metadata_files=[],
            seed=seed,
            duration=request.duration,
            sample_rate=self.sample_rate,
            error="job cancelled",
            provider=self.provider_id,
            model=request.model,
            mode=mode,
            ephemeral=bool(getattr(request, "ephemeral", False)),
        )
        self.storage.record_result(result)
        return result

    def _pad_legacy_input(self, source: str, target_frames: int) -> Path | None:
        """Pad a short legacy CLI input WAV with trailing silence up to `target_frames`."""
        info = sf.info(source)
        if info.frames >= target_frames:
            return None
        scratch_dir = self.settings.scratch_dir
        scratch_dir.mkdir(parents=True, exist_ok=True)
        padded_path = scratch_dir / f"mlx_padded_{uuid4().hex[:12]}.wav"
        subtype = info.subtype or "PCM_16"
        with (
            sf.SoundFile(source, mode="r") as src_file,
            sf.SoundFile(
                padded_path,
                mode="w",
                samplerate=src_file.samplerate,
                channels=src_file.channels,
                subtype=subtype,
                format="WAV",
            ) as dst_file,
        ):
            remaining = src_file.frames
            while remaining > 0:
                chunk = src_file.read(min(65536, remaining), dtype="float32", always_2d=True)
                if not len(chunk):
                    break
                dst_file.write(chunk)
                remaining -= len(chunk)
            pad_frames = target_frames - src_file.frames
            if pad_frames > 0:
                zeros = np.zeros((min(65536, pad_frames), src_file.channels), dtype=np.float32)
                while pad_frames > 0:
                    take = min(len(zeros), pad_frames)
                    dst_file.write(zeros[:take])
                    pad_frames -= take
        return padded_path

    def _run_pass(self, request, command: list[str], target: Path, *, job_id: str | None = None) -> dict:
        cli_duration = float(request.duration)
        exec_command = list(command)
        padded_input: Path | None = None
        if isinstance(request, InpaintRequest):
            _, _, cli_duration = self._legacy_inpaint_bounds(request)
            if cli_duration > float(request.duration):
                try:
                    source = self._resolve_input(request.input_audio_path)
                    padded_input = self._pad_legacy_input(
                        source,
                        max(1, round(cli_duration * self.sample_rate)),
                    )
                    if padded_input is not None and "--init-audio" in exec_command:
                        idx = exec_command.index("--init-audio") + 1
                        exec_command[idx] = str(padded_input.resolve())
                except (OSError, RuntimeError, ValueError) as exc:
                    return {
                        "command": " ".join(exec_command),
                        "stdout": "",
                        "stderr": "",
                        "returncode": -1,
                        "error": f"MLX inpaint input could not be padded: {exc}",
                        "cancelled": False,
                    }
        try:
            process = self._run_process(exec_command, target, cli_duration, job_id=job_id)
            if (
                isinstance(request, InpaintRequest)
                and not process.get("cancelled")
                and process["error"] is None
                and process["returncode"] == 0
            ):
                try:
                    source = self._resolve_input(request.input_audio_path)
                    expected_frames = max(1, round(float(request.duration) * self.sample_rate))
                    self._restore_context(
                        source,
                        target,
                        request.inpaint_ranges[0],
                        target_frames=expected_frames,
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    process["error"] = f"MLX inpaint context could not be restored: {exc}"
            return process
        finally:
            if padded_input is not None:
                self._cleanup_paths([padded_input])

    def _restore_context(
        self,
        source: str,
        target: Path,
        selection: tuple[float, float],
        *,
        target_frames: int | None = None,
    ) -> None:
        # Each MLX pass re-encodes the whole timeline. Restore all samples
        # outside its mask before another pass can degrade earlier edits,
        # trimming back to `target_frames` when trailing-edge alignment padded CLI duration.
        start, end = (round(seconds * self.sample_rate) for seconds in selection)
        rendered_info = sf.info(target)
        if target_frames is not None and rendered_info.frames > target_frames:
            tmp_target = target.with_name(f".{target.name}.{uuid4().hex[:8]}.tmp")
            try:
                with (
                    sf.SoundFile(source, mode="r") as original,
                    sf.SoundFile(target, mode="r") as rendered,
                    sf.SoundFile(
                        tmp_target,
                        mode="w",
                        samplerate=rendered.samplerate,
                        channels=rendered.channels,
                        subtype=rendered.subtype,
                        format=rendered.format,
                    ) as dst,
                ):
                    if original.samplerate != rendered.samplerate:
                        raise ValueError("MLX inpaint requires input at the model sample rate")
                    out_frames = target_frames
                    if start == end and out_frames:
                        start = min(int(sum(selection) * 0.5 * self.sample_rate), out_frames - 1)
                        end = start + 1
                    keep_len = min(len(original), out_frames)
                    keep_segments = (
                        (0, min(start, keep_len)),
                        (end, keep_len),
                    )
                    for offset in range(0, out_frames, 65536):
                        count = min(65536, out_frames - offset)
                        chunk = rendered.read(count, dtype="float32", always_2d=True)
                        if len(chunk) != count:
                            raise ValueError("incomplete rendered audio")
                        for seg_start, seg_end in keep_segments:
                            ov_lo = max(offset, seg_start)
                            ov_hi = min(offset + count, seg_end)
                            if ov_lo >= ov_hi:
                                continue
                            original.seek(ov_lo)
                            orig_block = original.read(ov_hi - ov_lo, dtype="float32", always_2d=True)
                            if len(orig_block) != (ov_hi - ov_lo):
                                raise ValueError("incomplete input audio")
                            chunk[ov_lo - offset : ov_hi - offset] = (
                                orig_block.repeat(2, axis=1)
                                if original.channels == 1
                                else orig_block[:, :2]
                            )
                        dst.write(chunk)
                tmp_target.replace(target)
            except Exception:
                tmp_target.unlink(missing_ok=True)
                raise
            return

        with sf.SoundFile(source) as original, sf.SoundFile(target, mode="r+") as rendered:
            if original.samplerate != rendered.samplerate:
                raise ValueError("MLX inpaint requires input at the model sample rate")
            if start == end and len(rendered):
                # A one-frame selection on a higher-rate session can round to
                # zero frames here. Keep the model frame covering its centre.
                start = min(int(sum(selection) * 0.5 * self.sample_rate), len(rendered) - 1)
                end = start + 1
            length = min(len(original), len(rendered))
            for first, stop in ((0, min(start, length)), (end, length)):
                if first >= stop:
                    continue
                original.seek(first)
                rendered.seek(first)
                for offset in range(first, stop, 65536):
                    count = min(65536, stop - offset)
                    block = original.read(count, dtype="float32", always_2d=True)
                    if len(block) != count:
                        raise ValueError("incomplete input audio")
                    rendered.write(block.repeat(2, axis=1) if original.channels == 1 else block[:, :2])

    def _run_process(
        self,
        command: list[str],
        target: Path,
        duration: float,
        *,
        job_id: str | None = None,
    ) -> dict:
        command_text = " ".join(command)
        if self._is_cancelled(job_id):
            self._cleanup_paths([target])
            return {
                "command": command_text,
                "stdout": "",
                "stderr": "",
                "returncode": -1,
                "error": "job cancelled",
                "cancelled": True,
            }

        def output_text(value) -> str:
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""

        proc: subprocess.Popen[str] | None = None
        unregister = lambda: None  # noqa: E731
        try:
            # Executable is the validated local sa3 binary. Arguments never pass through a shell.
            proc = subprocess.Popen(  # nosemgrep: python.django.security.injection.command.subprocess-injection.subprocess-injection
                command,
                cwd=str(self.mlx_dir()),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if self.storage is not None and job_id:
                unregister = self.storage.register_cancel_hook(
                    job_id,
                    lambda p=proc: terminate_process(p, grace_seconds=1.0),
                )
            stdout, stderr = proc.communicate(timeout=self.settings.provider_timeout_seconds)
            returncode = proc.returncode
        except subprocess.TimeoutExpired as exc:
            if proc is not None:
                terminate_process(proc, grace_seconds=0.5)
                try:
                    out, err = proc.communicate(timeout=1.0)
                except Exception:
                    out, err = getattr(exc, "stdout", None), getattr(exc, "stderr", None)
            else:
                out, err = getattr(exc, "stdout", None), getattr(exc, "stderr", None)
            self._cleanup_paths([target])
            return {
                "command": command_text,
                "stdout": output_text(out),
                "stderr": output_text(err),
                "returncode": -1,
                "error": f"MLX sa3 timed out after {self.settings.provider_timeout_seconds:.0f} seconds.",
                "cancelled": False,
            }
        except OSError as exc:
            self._cleanup_paths([target])
            return {
                "command": command_text,
                "stdout": "",
                "stderr": "",
                "returncode": -1,
                "error": str(exc),
                "cancelled": False,
            }
        finally:
            unregister()

        if self._is_cancelled(job_id):
            self._cleanup_paths([target])
            return {
                "command": command_text,
                "stdout": output_text(stdout),
                "stderr": output_text(stderr),
                "returncode": returncode if returncode is not None else -1,
                "error": "job cancelled",
                "cancelled": True,
            }

        error = None
        if returncode == 0:
            try:
                info = sf.info(target)
                if (
                    info.samplerate != self.sample_rate
                    or info.channels != 2
                    or info.frames != round(duration * self.sample_rate)
                    or info.frames < 1
                ):
                    error = "MLX sa3 returned an incomplete or unsupported WAV"
            except (OSError, sf.LibsndfileError):
                error = "MLX sa3 returned no readable WAV"
        return {
            "command": command_text,
            "stdout": output_text(stdout),
            "stderr": output_text(stderr),
            "returncode": returncode,
            "error": error,
            "cancelled": False,
        }

    @staticmethod
    def _cleanup_paths(paths: list[Path]) -> None:
        for scratch in paths:
            try:
                scratch.unlink(missing_ok=True)
            except OSError:
                pass

    def mlx_dir(self) -> Path:
        root = self.settings.mlx_repo_dir
        if (root / "sa3").exists() or (root / "scripts" / "sa3_mlx.py").exists():
            return root
        if (root / "optimized" / "mlx" / "sa3").exists():
            return root / "optimized" / "mlx"
        if root.name == "mlx":
            return root
        return root / "optimized" / "mlx"

    def sa3_binary(self) -> Path:
        return self.mlx_dir() / "sa3"

    def mlx_venv_python(self) -> Path:
        return self.mlx_dir() / ".venv" / "bin" / "python"

    @staticmethod
    def worker_script() -> Path:
        return Path(__file__).resolve().with_name("mlx_resident_worker.py")

    @staticmethod
    def _map_model(model_id: str) -> str:
        return "medium" if model_id == "medium-mlx" else model_id

    def _decoder_for_model(self, model_id: str) -> str:
        mapped = self._map_model(model_id)
        if mapped == "medium":
            return "same-l"
        if mapped in {"sm-music", "sm-sfx"}:
            return "same-s"
        return self.settings.mlx_decoder

    def _resolve_input(self, path: str) -> str:
        return str(self.storage.resolve_existing_input_audio_path(path, label="input audio"))
