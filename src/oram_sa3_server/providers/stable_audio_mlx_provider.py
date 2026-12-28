from __future__ import annotations

import math
import platform
import subprocess
from pathlib import Path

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


class StableAudioMLXProvider(AudioGenerationProvider):
    provider_id = "stable_audio_mlx"
    sample_rate = 44100

    def __init__(self, storage, settings: Settings) -> None:
        super().__init__(storage)
        self.settings = settings
        self.current_device = (
            "mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "unknown"
        )

    def is_available(self) -> bool:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            self.last_error = "MLX provider requires Apple Silicon."
            return False
        if not self.sa3_binary().is_file():
            self.last_error = (
                "MLX sa3 binary was not found. Run scripts/install_local_engine.sh "
                "or set GERMINATOR_MLX_REPO_DIR."
            )
            return False
        self.last_error = None
        return True

    def list_models(self) -> list[str]:
        return ["sm-sfx", "sm-music", "medium", "medium-mlx"]

    def load_model(self, model_id: str, device: str = "auto") -> dict:
        if self._map_model(model_id) not in {"sm-music", "sm-sfx", "medium"}:
            raise ValueError(f"unknown MLX model: {model_id}")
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

    def _build_command(self, request, audio_path: Path, seed: int) -> list[str]:
        if self._map_model(request.model) not in {"sm-music", "sm-sfx", "medium"}:
            raise ValueError(f"unknown MLX model: {request.model}")
        if isinstance(request, InpaintRequest) and len(request.inpaint_ranges) > 1:
            raise ValueError(
                "Build one MLX inpaint command per range, then run them sequentially."
            )

        command = [
            str(self.sa3_binary()),
            "--prompt",
            request.prompt,
            "--dit",
            self._map_model(request.model),
            "--decoder",
            self._decoder_for_model(request.model),
            "--seconds",
            str(request.duration),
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
        if isinstance(request, InpaintRequest):
            input_path = self._resolve_input(request.input_audio_path)
            start, end = request.inpaint_ranges[0]
            # The MLX CLI rounds both edges to 4096-frame latent positions.
            # Compute latent indices [lo, hi) directly so short selections
            # (including in the trailing partial latent) are never dropped or
            # shifted backward into the previous latent.
            step = 4096 / self.sample_rate
            if round(start / step) == round(end / step):
                lo = math.floor(start / step)
                hi = max(lo + 1, math.ceil(end / step))
                start = lo * step
                end = hi * step
            command.extend(["--init-audio", input_path])
            command.extend(["--inpaint-range", f"{start},{end}"])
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

    def _run_pass(self, request, command: list[str], target: Path, *, job_id: str | None = None) -> dict:
        process = self._run_process(command, target, request.duration, job_id=job_id)
        if (
            isinstance(request, InpaintRequest)
            and not process.get("cancelled")
            and process["error"] is None
            and process["returncode"] == 0
        ):
            try:
                source = self._resolve_input(request.input_audio_path)
                self._restore_context(source, target, request.inpaint_ranges[0])
            except (OSError, RuntimeError, ValueError) as exc:
                process["error"] = f"MLX inpaint context could not be restored: {exc}"
        return process

    def _restore_context(self, source: str, target: Path, selection: tuple[float, float]) -> None:
        # Each MLX pass re-encodes the whole timeline. Restore all samples
        # outside its mask before another pass can degrade earlier edits.
        start, end = (round(seconds * self.sample_rate) for seconds in selection)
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
                if (info.samplerate != self.sample_rate or info.channels != 2
                        or info.frames != round(duration * self.sample_rate) or info.frames < 1):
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
        if (root / "sa3").exists() and root.name == "mlx":
            return root
        if (root / "optimized" / "mlx" / "sa3").exists():
            return root / "optimized" / "mlx"
        return root / "optimized" / "mlx"

    def sa3_binary(self) -> Path:
        return self.mlx_dir() / "sa3"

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
