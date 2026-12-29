"""Comprehensive tests for Wave 1 Track 4 (M3, M6, M7, M8, M9, M10, M11)."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import wave
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from oram.engines.adapter import EngineSpec, GenerationRequest, GenerationResult
from oram.engines.capabilities import AudioCapability, EngineMode, EngineProvider, SonicIntent
from oram.engines.normalizer import oversampled_peak, splice_render
from oram.engines.registry import EngineRegistry
from oram.engines.router import EngineRouter
from oram.engines.stable_audio import (
    FalStableAudioEngine,
    LocalStableAudio3Engine,
    _payload_input_audio_path,
    _poll_stability_result,
    _write_local_input,
)
from oram.service.stable_audio import (
    LOCAL_ENGINE,
    StableAudioRenderRequest,
    engine_params,
    validate_controls,
)
from oram_sa3_server.audio_io import write_sine_wav
from oram_sa3_server.config import Settings
from oram_sa3_server.job_runner import JobRunner, terminate_process
from oram_sa3_server.providers.stable_audio_mlx_provider import StableAudioMLXProvider
from oram_sa3_server.providers.stable_audio_python_provider import StableAudioPythonProvider
from oram_sa3_server.schemas import GenerateRequest, InpaintRequest, LoraSpec
from oram_sa3_server.storage import StorageManager


@pytest.fixture
def sa3_store(tmp_path, monkeypatch):
    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(tmp_path.resolve()))
    monkeypatch.setenv("GERMINATOR_MAX_OUTPUT_BYTES", "0")
    monkeypatch.setenv("GERMINATOR_RETENTION_TTL_SECONDS", "0")
    settings = Settings()
    store = StorageManager(settings)
    store.ensure_dirs()
    return store


def _wav_bytes(audio: np.ndarray, sample_rate: int = 44100, subtype: str = "PCM_16") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype=subtype)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# M3: True local SA3 cancellation & prompt worker release
# ---------------------------------------------------------------------------


def test_m3_job_runner_cancels_running_subprocess_and_transitions_cleanly(sa3_store):
    runner = JobRunner(sa3_store.settings, sa3_store)
    job_id = sa3_store.new_job("text-to-audio", {"provider": "stable_audio_mlx", "model": "medium"}, status="queued")
    started = threading.Event()
    finished = threading.Event()
    proc_holder: list[subprocess.Popen] = []

    def worker():
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        proc_holder.append(proc)
        unregister = runner.register_cancel_hook(job_id, lambda: terminate_process(proc, grace_seconds=0.5))
        started.set()
        try:
            proc.communicate(timeout=30)
        finally:
            unregister()
            finished.set()

    try:
        runner.submit(job_id, worker)
        assert started.wait(5.0)
        t0 = time.monotonic()
        res = runner.cancel(job_id)
        assert res == {"cancelled": True, "status": "cancelled"}
        assert finished.wait(3.0)
        assert time.monotonic() - t0 < 2.5
        assert proc_holder[0].poll() is not None
        assert sa3_store.get_job(job_id).status == "cancelled"
        # Late status transition must not overwrite cancelled state.
        sa3_store.update_job(job_id, status="done")
        assert sa3_store.get_job(job_id).status == "cancelled"
    finally:
        runner.executor.shutdown(wait=True)


def test_m3_mlx_provider_cancel_terminates_popen_and_cleans_partial_files(sa3_store, monkeypatch):
    provider = StableAudioMLXProvider(sa3_store, sa3_store.settings)
    monkeypatch.setattr(provider, "is_available", lambda: True)
    provider.mlx_dir().mkdir(parents=True, exist_ok=True)
    runner = JobRunner(sa3_store.settings, sa3_store)
    job_id = sa3_store.new_job("text-to-audio", {"provider": provider.provider_id, "model": "medium"}, status="running")
    req = GenerateRequest(provider=provider.provider_id, model="medium", prompt="wind", duration=2.0, job_id=job_id)
    spawned = threading.Event()
    target_seen: list[Path] = []
    real_popen = subprocess.Popen

    def fake_popen(command, **kwargs):
        out_path = Path(command[command.index("--out") + 1])
        out_path.write_bytes(b"partial-wav-data")
        target_seen.append(out_path)
        proc = real_popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        spawned.set()
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    result_box: list = []

    def run_gen():
        result_box.append(provider.generate(req))

    try:
        runner.submit(job_id, run_gen)
        assert spawned.wait(5.0)
        t0 = time.monotonic()
        cancel_res = runner.cancel(job_id)
        assert cancel_res["cancelled"] is True
        # Wait for worker thread to finish cleanup.
        deadline = time.monotonic() + 3.0
        while not result_box and time.monotonic() < deadline:
            time.sleep(0.02)
        assert result_box, "MLX worker did not exit promptly after cancellation"
        assert time.monotonic() - t0 < 2.5
        assert result_box[0].status == "cancelled"
        assert sa3_store.get_job(job_id).status == "cancelled"
        assert target_seen and not target_seen[0].exists()
    finally:
        runner.executor.shutdown(wait=True)


def test_m3_local_engine_aborts_immediately_when_cancel_acknowledged(monkeypatch):
    cancel = threading.Event()
    calls: list[tuple[str, str]] = []
    temp_files: list[Path] = []

    def transport(client, method, url, **kwargs):
        calls.append((method, url))
        if url.endswith("/jobs/submit"):
            temp_files.append(Path(kwargs["json"]["request"]["input_audio_path"]))
            cancel.set()
            return httpx.Response(200, json={"job_id": "job-42"}, request=httpx.Request(method, url))
        if url.endswith("/cancel"):
            return httpx.Response(
                200,
                json={"job_id": "job-42", "cancelled": True, "status": "cancelled"},
                request=httpx.Request(method, url),
            )
        raise AssertionError(f"unexpected poll after acknowledged cancel: {method} {url}")

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    progress: list[tuple[str, str]] = []
    engine = LocalStableAudio3Engine("http://127.0.0.1:8765")
    try:
        with pytest.raises(RuntimeError, match="cancelled local job"):
            engine.generate(
                GenerationRequest(
                    prompt="glass",
                    source_audio=np.ones((64, 2), dtype=np.float32) * 0.2,
                    cancel_event=cancel,
                    on_progress=lambda jid, st: progress.append((jid, st)),
                    parameters={"stable_audio_mode": "morph"},
                )
            )
    finally:
        engine.close()
    assert [u.split("/")[-1] for _, u in calls] == ["submit", "cancel"]
    assert ("job-42", "cancelled") in progress
    assert temp_files and not temp_files[0].exists()


def test_m3_local_engine_aborts_within_grace_when_cancel_unacknowledged(monkeypatch):
    cancel = threading.Event()
    monkeypatch.setattr("oram.engines.stable_audio._LOCAL_CANCEL_GRACE_SECONDS", 0.05)
    monkeypatch.setattr("oram.engines.stable_audio._LOCAL_POLL_BACKOFF", (0.02,))

    def transport(client, method, url, **kwargs):
        if url.endswith("/jobs/submit"):
            cancel.set()
            return httpx.Response(200, json={"job_id": "old-1"}, request=httpx.Request(method, url))
        if url.endswith("/cancel"):
            return httpx.Response(200, json={"cancelled": False, "status": "running"}, request=httpx.Request(method, url))
        return httpx.Response(200, json={"job_id": "old-1", "status": "running"}, request=httpx.Request(method, url))

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    engine = LocalStableAudio3Engine("http://127.0.0.1:8765")
    t0 = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="cancelled local job"):
            engine.generate(GenerationRequest(prompt="wind", cancel_event=cancel))
    finally:
        engine.close()
    assert time.monotonic() - t0 < 1.0


# ---------------------------------------------------------------------------
# M6: PyTorch SA3 MPS half-precision, LoRA reuse & OOM-safe model switch
# ---------------------------------------------------------------------------


def _install_fake_sa3_and_torch(monkeypatch, *, mps: bool = True, cuda: bool = False):
    events: list[str] = []

    class FakeModule:
        def __init__(self, name: str):
            self.name = name
            self.dtype = "float32"

        def to(self, *, dtype):
            self.dtype = str(dtype)
            events.append(f"to:{self.name}:{dtype}")
            return self

    class FakeModel:
        def __init__(self, model_id: str, device: str):
            self.model_id = model_id
            self.device = device
            self.dit_module = FakeModule("dit")
            self.conditioner_module = FakeModule("conditioner")
            self.pretransform_module = FakeModule("pretransform")
            self.model = types.SimpleNamespace(
                sample_rate=44100,
                model=self.dit_module,
                conditioner=self.conditioner_module,
                pretransform=self.pretransform_module,
            )
            self.lora_loads: list[list[str]] = []
            self.strength_calls: list[tuple[float, int | None]] = []
            self.generate_calls: list[dict] = []

        def load_lora(self, paths):
            self.lora_loads.append(list(paths))
            events.append(f"load_lora:{paths}")
            return "ok"

        def set_lora_strength(self, strength, lora_index=None):
            self.strength_calls.append((strength, lora_index))
            events.append(f"set_lora_strength:{strength}")

        def generate(
            self,
            *,
            prompt,
            negative_prompt=None,
            duration=4.0,
            steps=8,
            cfg_scale=1.0,
            seed=0,
            batch_size=1,
            chunked_decode=True,
            truncate_output_to_duration=True,
            **extra,
        ):
            self.generate_calls.append({
                "prompt": prompt,
                "duration": duration,
                "seed": seed,
                "batch_size": batch_size,
                "truncate_output_to_duration": truncate_output_to_duration,
                **extra,
            })
            # Return chunk-aligned length (slightly longer than duration) to test exact slicing.
            frames = round(duration * 44100) + 128
            return np.full((batch_size, 2, frames), 0.125, dtype=np.float32)

    loaded_models: list[FakeModel] = []

    class FakeStableAudioModel:
        @staticmethod
        def from_pretrained(model_id: str, device: str):
            events.append(f"from_pretrained:{model_id}:{device}")
            inst = FakeModel(model_id, device)
            loaded_models.append(inst)
            return inst

    fake_torch = types.SimpleNamespace(
        float16="torch.float16",
        bfloat16="torch.bfloat16",
        float32="torch.float32",
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda,
            empty_cache=lambda: events.append("cuda.empty_cache"),
        ),
        mps=types.SimpleNamespace(
            empty_cache=lambda: events.append("mps.empty_cache"),
        ),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps),
        ),
    )
    fake_sa3 = types.SimpleNamespace(StableAudioModel=FakeStableAudioModel)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "stable_audio_3", fake_sa3)
    return events, loaded_models


def test_m6_model_switch_releases_memory_and_mps_half_precision_keeps_pretransform_fp32(
    sa3_store, monkeypatch
):
    events, models = _install_fake_sa3_and_torch(monkeypatch, mps=True, cuda=False)
    provider = StableAudioPythonProvider(sa3_store)
    monkeypatch.setattr(provider, "is_available", lambda: True)
    monkeypatch.delenv("ORAM_SA3_MPS_DTYPE", raising=False)

    res1 = provider.load_model("small-sfx", device="auto")
    assert res1["device"] == "mps"
    assert res1["dtype"] == "float16"
    assert models[0].dit_module.dtype == "torch.float16"
    assert models[0].conditioner_module.dtype == "torch.float16"
    assert models[0].pretransform_module.dtype == "torch.float32"

    # Switch models -> must call mps.empty_cache BEFORE loading the second model.
    events.clear()
    monkeypatch.setenv("ORAM_SA3_MPS_DTYPE", "bfloat16")
    res2 = provider.load_model("medium", device="mps")
    assert res2["dtype"] == "bfloat16"
    assert events.index("mps.empty_cache") < events.index("from_pretrained:medium:mps")
    assert models[1].dit_module.dtype == "torch.bfloat16"
    assert models[1].pretransform_module.dtype == "torch.float32"

    # Explicitly disabling MPS half-precision keeps FP32 (no .to() cast invoked).
    monkeypatch.setenv("ORAM_SA3_MPS_DTYPE", "float32")
    res3 = provider.load_model("small-music", device="mps")
    assert res3["dtype"] == "float32"
    assert models[2].dit_module.dtype == "float32"


def test_m6_lora_reuse_avoids_reloading_same_checkpoint_and_reloads_on_swap(sa3_store, monkeypatch):
    events, models = _install_fake_sa3_and_torch(monkeypatch, mps=False, cuda=False)
    provider = StableAudioPythonProvider(sa3_store)
    monkeypatch.setattr(provider, "is_available", lambda: True)

    ckpt_a = sa3_store.settings.output_root / "a.safetensors"
    ckpt_b = sa3_store.settings.output_root / "b.safetensors"
    ckpt_a.write_bytes(b"weights-a")
    ckpt_b.write_bytes(b"weights-b")

    req1 = GenerateRequest(
        provider="stable_audio_python",
        model="small-music",
        prompt="brass",
        duration=0.2,
        seed=11,
        lora=[LoraSpec(path=str(ckpt_a), strength=0.6)],
    )
    provider.generate(req1)
    assert len(models) == 1
    assert models[0].lora_loads == [[str(ckpt_a.resolve())]]
    assert models[0].strength_calls == [(0.6, None)]

    # Second call with SAME checkpoint and different strength: reuse model, no reload, no load_lora!
    req2 = GenerateRequest(
        provider="stable_audio_python",
        model="small-music",
        prompt="brass brighter",
        duration=0.2,
        seed=12,
        lora=[LoraSpec(path=str(ckpt_a), strength=0.9)],
    )
    provider.generate(req2)
    assert len(models) == 1
    assert len(models[0].lora_loads) == 1
    assert models[0].strength_calls == [(0.6, None), (0.9, None)]

    # Third call swapping to checkpoint B: must reload base model and load B.
    req3 = GenerateRequest(
        provider="stable_audio_python",
        model="small-music",
        prompt="strings",
        duration=0.2,
        seed=13,
        lora=[LoraSpec(path=str(ckpt_b), strength=0.5)],
    )
    provider.generate(req3)
    assert len(models) == 2
    assert models[1].lora_loads == [[str(ckpt_b.resolve())]]

    # Fourth call with NO LoRA: must reload clean base model without LoRA.
    req4 = GenerateRequest(
        provider="stable_audio_python",
        model="small-music",
        prompt="clean",
        duration=0.2,
        seed=14,
    )
    provider.generate(req4)
    assert len(models) == 3
    assert provider.loaded_loras == []


def test_p1_python_cached_lora_resets_omitted_strength_to_default(sa3_store, monkeypatch):
    _events, models = _install_fake_sa3_and_torch(monkeypatch, mps=False, cuda=False)
    provider = StableAudioPythonProvider(sa3_store)
    monkeypatch.setattr(provider, "is_available", lambda: True)

    ckpt_a = sa3_store.settings.output_root / "lora_a.safetensors"
    ckpt_b = sa3_store.settings.output_root / "lora_b.safetensors"
    ckpt_a.write_bytes(b"weights-a")
    ckpt_b.write_bytes(b"weights-b")

    # Job 1 sets single LoRA strength explicitly to 0.0.
    provider.generate(
        GenerateRequest(
            provider="stable_audio_python",
            model="small-music",
            prompt="muted lora",
            duration=0.2,
            seed=21,
            lora=[LoraSpec(path=str(ckpt_a), strength=0.0)],
        )
    )
    # Job 2 reuses cached LoRA model with omitted strength (None): must reset to 1.0!
    provider.generate(
        GenerateRequest(
            provider="stable_audio_python",
            model="small-music",
            prompt="default lora",
            duration=0.2,
            seed=22,
            lora=[LoraSpec(path=str(ckpt_a))],
        )
    )
    assert len(models) == 1
    assert len(models[0].lora_loads) == 1
    assert models[0].strength_calls == [(0.0, None), (1.0, None)]

    # Multi-LoRA stack: (0.0, 0.25) followed by omitted strengths resets both indices to 1.0.
    provider.generate(
        GenerateRequest(
            provider="stable_audio_python",
            model="small-music",
            prompt="stack zero",
            duration=0.2,
            seed=23,
            lora=[
                LoraSpec(path=str(ckpt_a), strength=0.0),
                LoraSpec(path=str(ckpt_b), strength=0.25),
            ],
        )
    )
    provider.generate(
        GenerateRequest(
            provider="stable_audio_python",
            model="small-music",
            prompt="stack default",
            duration=0.2,
            seed=24,
            lora=[
                LoraSpec(path=str(ckpt_a)),
                LoraSpec(path=str(ckpt_b)),
            ],
        )
    )
    assert len(models) == 2
    assert models[1].strength_calls == [(0.0, 0), (0.25, 1), (1.0, 0), (1.0, 1)]


def test_m6_m9b_truncate_output_false_exact_frame_slice_and_batch_provenance(sa3_store, monkeypatch):
    _events, models = _install_fake_sa3_and_torch(monkeypatch, mps=False, cuda=False)
    provider = StableAudioPythonProvider(sa3_store)
    monkeypatch.setattr(provider, "is_available", lambda: True)

    # Duration corresponding to a 48 kHz session length (e.g. 48001 / 48000 s).
    duration = 48001 / 48000
    result = provider.generate(
        GenerateRequest(
            provider="stable_audio_python",
            model="medium",
            prompt="glass",
            duration=duration,
            batch_size=3,
            seed=100,
        )
    )
    assert models[0].generate_calls[0]["truncate_output_to_duration"] is False
    expected_frames = round(duration * 44100)
    assert len(result.audio_files) == 3
    for idx, (audio_ref, meta_ref) in enumerate(zip(result.audio_files, result.metadata_files)):
        info = sf.info(sa3_store.resolve_existing_output_path(audio_ref))
        assert info.frames == expected_frames
        meta = json.loads(sa3_store.resolve_existing_metadata_path(meta_ref).read_text())
        assert meta["batch_index"] == idx
        assert meta["batch_size"] == 3
        assert meta["batch_seed"] == 100
        assert meta["variation_seed"] == 100 + idx
        assert meta["seed_mode"] == "shared_batch_seed"


# ---------------------------------------------------------------------------
# M7: Responsive polling & instant WS wakeups
# ---------------------------------------------------------------------------


def test_m7_stability_poll_progressive_backoff(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr("oram.engines.stable_audio.time.sleep", lambda s: waits.append(s))
    calls = 0

    def transport(client, method, url, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= 5:
            return httpx.Response(202, json={}, request=httpx.Request(method, url))
        return httpx.Response(200, content=b"RIFF", request=httpx.Request(method, url))

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    initial = httpx.Response(202, json={"id": "a" * 64})
    res = _poll_stability_result(None, initial, {}, GenerationRequest(prompt="test"))
    assert res.status_code == 200
    assert waits == [1.5, 2.0, 3.0, 5.0, 5.0]


def test_m7_local_poll_progressive_backoff(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr("oram.engines.stable_audio.time.sleep", lambda s: waits.append(s))
    wav = _wav_bytes(np.ones((64, 2), dtype=np.float32) * 0.1)
    poll_count = 0

    def transport(client, method, url, **kwargs):
        nonlocal poll_count
        if url.endswith("/jobs/submit"):
            return httpx.Response(200, json={"job_id": "j1"}, request=httpx.Request(method, url))
        poll_count += 1
        if poll_count <= 5:
            return httpx.Response(
                200,
                json={"job_id": "j1", "status": "running"},
                request=httpx.Request(method, url),
            )
        return httpx.Response(
            200,
            json={
                "job_id": "j1",
                "status": "done",
                "audio_base64": base64.b64encode(wav).decode("ascii"),
            },
            request=httpx.Request(method, url),
        )

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    engine = LocalStableAudio3Engine("http://127.0.0.1:8765")
    try:
        engine.generate(GenerationRequest(prompt="rain", duration_seconds=1.0))
    finally:
        engine.close()
    assert waits == [0.1, 0.2, 0.35, 0.5, 0.5]


def test_m7_websocket_job_events_wakes_instantly(sa3_store, monkeypatch):
    from oram_sa3_server.routes import jobs as jobs_route

    monkeypatch.setattr(jobs_route, "storage", sa3_store)
    monkeypatch.setattr(jobs_route, "settings", sa3_store.settings)
    app = FastAPI()
    app.include_router(jobs_route.router)

    job_id = sa3_store.new_job("text-to-audio", {"provider": "mock", "model": "mock-sine"}, status="queued")

    def complete_soon():
        time.sleep(0.05)
        sa3_store.update_job(job_id, status="running")
        time.sleep(0.05)
        sa3_store.update_job(job_id, status="done")

    t = threading.Thread(target=complete_soon, daemon=True)
    t0 = time.monotonic()
    with TestClient(app) as client:
        with client.websocket_connect(f"/jobs/{job_id}/events") as ws:
            first = ws.receive_json()
            assert first["status"] == "queued"
            t.start()
            statuses = [first["status"]]
            while statuses[-1] not in {"done", "error", "cancelled"}:
                statuses.append(ws.receive_json()["status"])
    elapsed = time.monotonic() - t0
    t.join(timeout=2.0)
    assert statuses[-1] == "done"
    # With instant event wakeups, this completes in ~0.12s instead of 1-2+ seconds.
    assert elapsed < 0.6


# ---------------------------------------------------------------------------
# M8: WhisperLocalAdapter accuracy, latency & fast-backend support
# ---------------------------------------------------------------------------


def test_m8_whisper_openai_no_pad_or_trim_polyphase_resample_and_defaults(monkeypatch):
    from oram.stt.whisper_local import WhisperLocalAdapter

    captured: dict = {}

    class FakeWhisperModel:
        def transcribe(self, audio, **kwargs):
            captured["audio"] = audio
            captured["kwargs"] = kwargs
            return {"text": "  bowed glass resonance  "}

    fake_whisper = types.SimpleNamespace(
        load_model=lambda name, device: FakeWhisperModel(),
        pad_or_trim=Mock(side_effect=AssertionError("pad_or_trim must not be called")),
    )
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    monkeypatch.setattr(
        "oram.stt.whisper_local.importlib.util.find_spec",
        lambda name: object() if name == "whisper" else None,
    )

    # 35 seconds of 48 kHz stereo audio (> 30 s, must NOT be truncated by pad_or_trim!)
    stereo_48k = np.zeros((35 * 48000, 2), dtype=np.float32)
    adapter = WhisperLocalAdapter(model_name="small", language="es", backend="openai-whisper")
    assert not adapter.is_loaded
    text = adapter.transcribe(stereo_48k, 48000)
    assert text == "bowed glass resonance"
    assert adapter.is_loaded
    assert adapter.backend == "openai-whisper"
    # 35 seconds at 16 kHz = 560,000 samples (NOT truncated to 480,000!)
    assert captured["audio"].shape == (35 * 16000,)
    assert captured["audio"].dtype == np.float32
    assert captured["kwargs"]["beam_size"] == 1
    assert captured["kwargs"]["condition_on_previous_text"] is False
    assert captured["kwargs"]["language"] == "es"
    fake_whisper.pad_or_trim.assert_not_called()

    adapter.unload()
    assert not adapter.is_loaded
    assert adapter.backend is None


def test_m8_whisper_fast_backends_and_fallback(monkeypatch):
    from oram.stt.whisper_local import WhisperLocalAdapter

    # 1. mlx-whisper backend
    mlx_calls: list[dict] = []
    fake_mlx = types.SimpleNamespace(
        transcribe=lambda audio, **kwargs: (mlx_calls.append(kwargs), {"text": "mlx hello"})[1]
    )
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx)
    monkeypatch.setattr(
        "oram.stt.whisper_local.importlib.util.find_spec",
        lambda name: object() if name == "mlx_whisper" else None,
    )
    adapter_mlx = WhisperLocalAdapter(model_name="small", backend="mlx", language="auto")
    assert adapter_mlx.transcribe(np.ones(1600, dtype=np.float32), 16000) == "mlx hello"
    assert adapter_mlx.backend == "mlx-whisper"
    assert mlx_calls[0]["path_or_hf_repo"] == "mlx-community/whisper-small-mlx"
    assert "language" not in mlx_calls[0]  # auto-detect omits explicit language
    assert mlx_calls[0]["condition_on_previous_text"] is False

    # 2. faster-whisper backend
    fw_calls: list[dict] = []

    class FakeFasterWhisperModel:
        def __init__(self, name, device, compute_type):
            self.init = (name, device, compute_type)

        def transcribe(self, audio, **kwargs):
            fw_calls.append(kwargs)
            return [types.SimpleNamespace(text=" faster "), types.SimpleNamespace(text="world ")], {}

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeFasterWhisperModel))
    monkeypatch.setattr(
        "oram.stt.whisper_local.importlib.util.find_spec",
        lambda name: object() if name == "faster_whisper" else None,
    )
    adapter_fw = WhisperLocalAdapter(model_name="base", backend="faster-whisper")
    assert adapter_fw.transcribe(np.ones(1600, dtype=np.float32), 16000) == "faster world"
    assert adapter_fw.backend == "faster-whisper"
    assert fw_calls[0]["beam_size"] == 1
    assert fw_calls[0]["condition_on_previous_text"] is False
    assert fw_calls[0]["language"] == "en"

    # Empty audio short-circuits without loading.
    empty_adapter = WhisperLocalAdapter(model_name="tiny")
    assert empty_adapter.transcribe(np.zeros((0, 2), dtype=np.float32), 48000) == ""
    assert not empty_adapter.is_loaded


# ---------------------------------------------------------------------------
# M9: Local SA3 correctness, retention & env unification
# ---------------------------------------------------------------------------


def test_m9_storage_retention_eviction_and_active_job_protection(sa3_store):
    active_job = sa3_store.new_job(
        "text-to-audio",
        {"provider": "mock", "model": "mock-sine", "ephemeral": True},
        status="running",
    )
    short = active_job.split("-")[0]
    active_wav = sa3_store.audio_dir / f"active_{short}.wav"
    active_meta = sa3_store.metadata_dir / f"active_{short}.json"
    active_wav.write_bytes(b"a" * 2048)
    active_meta.write_text(
        json.dumps({"ephemeral": True, "output_audio_path": sa3_store.relative_path(active_wav)}),
        encoding="utf-8",
    )

    old_wav = sa3_store.audio_dir / "old_item.wav"
    old_meta = sa3_store.metadata_dir / "old_item.json"
    old_wav.write_bytes(b"b" * 2048)
    old_meta.write_text(
        json.dumps({"ephemeral": True, "output_audio_path": sa3_store.relative_path(old_wav)}),
        encoding="utf-8",
    )
    old_time = time.time() - 7200
    os.utime(old_wav, (old_time, old_time))
    os.utime(old_meta, (old_time, old_time))

    mid_wav = sa3_store.audio_dir / "mid_item.wav"
    mid_meta = sa3_store.metadata_dir / "mid_item.json"
    mid_wav.write_bytes(b"c" * 2048)
    mid_meta.write_text(
        json.dumps({"ephemeral": True, "output_audio_path": sa3_store.relative_path(mid_wav)}),
        encoding="utf-8",
    )
    mid_time = time.time() - 600
    os.utime(mid_wav, (mid_time, mid_time))
    os.utime(mid_meta, (mid_time, mid_time))

    # TTL eviction removes old_item pair, protects active & mid.
    deleted = sa3_store.evict_outputs(max_bytes=0, ttl_seconds=3600)
    assert deleted == 2
    assert not old_wav.exists() and not old_meta.exists()
    assert active_wav.exists() and mid_wav.exists()

    # Byte-cap eviction removes mid_item pair, STILL protects active_job!
    deleted = sa3_store.evict_outputs(max_bytes=2500, ttl_seconds=0)
    assert deleted == 2
    assert not mid_wav.exists() and not mid_meta.exists()
    assert active_wav.exists() and active_meta.exists()


def test_p0_storage_retention_protects_imports_durable_symlinks_and_recent_results(
    sa3_store, tmp_path
):
    from oram_sa3_server.schemas import GenerationResult as Sa3GenerationResult

    sa3_store.settings.max_output_bytes = 512
    sa3_store.settings.retention_ttl_seconds = 60.0
    ancient = time.time() - 86400

    # 1. Expired non-ephemeral import (matching import_audio.py structure).
    import_wav = sa3_store.audio_dir / "user_import.wav"
    import_meta = sa3_store.metadata_dir / "user_import.json"
    import_wav.write_bytes(b"I" * 2048)
    import_meta.write_text(
        json.dumps(
            {
                "mode": "audio-import",
                "imported": True,
                "source_type": "import",
                "source": {"type": "import"},
                "ephemeral": False,
            }
        ),
        encoding="utf-8",
    )
    os.utime(import_wav, (ancient, ancient))
    os.utime(import_meta, (ancient, ancient))

    # 2. Expired durable render (written via write_metadata with ephemeral=False).
    durable_req = GenerateRequest(provider="mock", model="mock-sine", prompt="keep", ephemeral=False)
    durable_job = sa3_store.new_job("text-to-audio", durable_req.model_dump(exclude={"job_id"}))
    durable_wav, durable_meta = sa3_store.reserve_paths(
        request=durable_req, mode="text-to-audio", job_id=durable_job
    )[0]
    durable_wav.write_bytes(b"D" * 2048)
    sa3_store.write_metadata(
        metadata_path=durable_meta,
        request=durable_req,
        mode="text-to-audio",
        provider="mock",
        model="mock-sine",
        seed=1,
        output_audio_path=durable_wav,
        sample_rate=44100,
        status="done",
    )
    os.utime(durable_wav, (ancient, ancient))
    os.utime(durable_meta, (ancient, ancient))

    # 3. Symlinks inside output_root (external target & internal target), even paired with ephemeral meta.
    external_target = tmp_path.parent / f"external_precious_{os.getpid()}.wav"
    external_target.write_bytes(b"EXT" * 512)
    try:
        ext_link = sa3_store.audio_dir / "ext_link.wav"
        ext_link_meta = sa3_store.metadata_dir / "ext_link.json"
        ext_link.symlink_to(external_target)
        ext_link_meta.write_text(json.dumps({"ephemeral": True}), encoding="utf-8")
        os.utime(ext_link_meta, (ancient, ancient))

        internal_link = sa3_store.audio_dir / "int_link.wav"
        internal_link.symlink_to(durable_wav)

        # 4. Expired explicitly ephemeral artifact.
        old_eph_req = GenerateRequest(
            provider="mock", model="mock-sine", prompt="old-eph", ephemeral=True
        )
        old_eph_job = sa3_store.new_job("text-to-audio", old_eph_req.model_dump(exclude={"job_id"}))
        old_eph_wav, old_eph_meta = sa3_store.reserve_paths(
            request=old_eph_req, mode="text-to-audio", job_id=old_eph_job
        )[0]
        old_eph_wav.write_bytes(b"E" * 2048)
        sa3_store.write_metadata(
            metadata_path=old_eph_meta,
            request=old_eph_req,
            mode="text-to-audio",
            provider="mock",
            model="mock-sine",
            seed=2,
            output_audio_path=old_eph_wav,
            sample_rate=44100,
            status="done",
        )
        sa3_store.jobs[old_eph_job]["status"] = "done"
        sa3_store.jobs[old_eph_job]["completed_at"] = ancient
        old_meta_obj = json.loads(old_eph_meta.read_text(encoding="utf-8"))
        old_meta_obj["completed_at"] = ancient
        old_eph_meta.write_text(json.dumps(old_meta_obj), encoding="utf-8")
        os.utime(old_eph_wav, (ancient, ancient))
        os.utime(old_eph_meta, (ancient, ancient))

        # (a) Failed generation MUST NOT trigger eviction or delete imports / durable / expired items!
        fail_req = GenerateRequest(provider="mock", model="mock-sine", prompt="fail", ephemeral=True)
        fail_job = sa3_store.new_job("text-to-audio", fail_req.model_dump(exclude={"job_id"}))
        sa3_store.write_error_metadata(
            request=fail_req,
            mode="text-to-audio",
            job_id=fail_job,
            error="synthetic failure",
        )
        assert import_wav.exists() and import_meta.exists()
        assert durable_wav.exists() and durable_meta.exists()
        assert ext_link.is_symlink() and external_target.exists()
        assert internal_link.is_symlink()
        assert old_eph_wav.exists() and old_eph_meta.exists()

        # (c) Newly completed ephemeral result triggers eviction of OLD ephemeral items,
        #     protects ITSELF (even though max_output_bytes=512 is smaller than its 2048 bytes!),
        #     and leaves imports, durable renders, and symlinks untouched!
        fresh_req = GenerateRequest(
            provider="mock", model="mock-sine", prompt="fresh-eph", ephemeral=True
        )
        fresh_job = sa3_store.new_job("text-to-audio", fresh_req.model_dump(exclude={"job_id"}))
        fresh_wav, fresh_meta = sa3_store.reserve_paths(
            request=fresh_req, mode="text-to-audio", job_id=fresh_job
        )[0]
        fresh_wav.write_bytes(b"F" * 2048)
        sa3_store.write_metadata(
            metadata_path=fresh_meta,
            request=fresh_req,
            mode="text-to-audio",
            provider="mock",
            model="mock-sine",
            seed=3,
            output_audio_path=fresh_wav,
            sample_rate=44100,
            status="done",
        )
        sa3_store.record_result(
            Sa3GenerationResult(
                job_id=fresh_job,
                status="done",
                audio_files=[sa3_store.relative_path(fresh_wav)],
                metadata_files=[sa3_store.relative_path(fresh_meta)],
                seed=3,
                duration=1.0,
                sample_rate=44100,
                provider="mock",
                model="mock-sine",
                mode="text-to-audio",
                ephemeral=True,
            )
        )

        # (d) Expired ephemeral artifact WAS evicted cleanly.
        assert not old_eph_wav.exists() and not old_eph_meta.exists()
        # (c) Newly completed ephemeral result IS STILL PROTECTED.
        assert fresh_wav.exists() and fresh_meta.exists()
        # (a) Imports and durable renders are untouched.
        assert import_wav.exists() and import_meta.exists()
        assert durable_wav.exists() and durable_meta.exists()
        # (b) Symlinks and their targets are NEVER followed or deleted.
        assert ext_link.is_symlink() and external_target.exists()
        assert internal_link.is_symlink() and durable_wav.exists()

        # Once the newly completed ephemeral job ages past grace (both in-memory and persisted metadata),
        # byte-cap eviction removes it cleanly, while imports, durable renders, and symlinks remain intact.
        sa3_store.jobs[fresh_job]["completed_at"] = ancient
        fresh_meta_obj = json.loads(fresh_meta.read_text(encoding="utf-8"))
        fresh_meta_obj["completed_at"] = ancient
        fresh_meta.write_text(json.dumps(fresh_meta_obj), encoding="utf-8")
        os.utime(fresh_wav, (ancient, ancient))
        os.utime(fresh_meta, (ancient, ancient))
        deleted = sa3_store.evict_outputs(max_bytes=512, ttl_seconds=60.0)
        assert deleted == 2
        assert not fresh_wav.exists() and not fresh_meta.exists()
        assert import_wav.exists() and import_meta.exists()
        assert durable_wav.exists() and durable_meta.exists()
        assert ext_link.is_symlink() and external_target.exists()
        assert internal_link.is_symlink()
    finally:
        external_target.unlink(missing_ok=True)


def test_m9_ephemeral_error_metadata_and_artifacts_cleanup_route(sa3_store, monkeypatch):
    from oram_sa3_server.routes import jobs as jobs_route

    monkeypatch.setattr(jobs_route, "storage", sa3_store)
    monkeypatch.setattr(jobs_route, "settings", sa3_store.settings)
    app = FastAPI()
    app.include_router(jobs_route.router)

    # Ephemeral error does not leak metadata JSON onto disk.
    req = GenerateRequest(provider="mock", model="mock-sine", prompt="err", ephemeral=True)
    jid = sa3_store.new_job("text-to-audio", req.model_dump(exclude={"job_id"}))
    res = sa3_store.write_error_metadata(request=req, mode="text-to-audio", job_id=jid, error="boom")
    assert res.ephemeral is True
    assert res.metadata_files == []
    assert list(sa3_store.metadata_dir.glob("*.json")) == []

    # Completed job artifacts cleaned via DELETE /jobs/{id}/artifacts.
    done_id = sa3_store.new_job("text-to-audio", {"provider": "mock", "ephemeral": True}, status="running")
    wav = sa3_store.audio_dir / "ephem.wav"
    meta = sa3_store.metadata_dir / "ephem.json"
    wav.write_bytes(b"RIFF")
    meta.write_text(
        json.dumps(
            {
                "ephemeral": True,
                "job_id": done_id,
                "output_audio_path": sa3_store.relative_path(wav),
            }
        ),
        encoding="utf-8",
    )
    sa3_store.update_job(
        done_id,
        audio_files=[sa3_store.relative_path(wav)],
        metadata_files=[sa3_store.relative_path(meta)],
    )
    with TestClient(app) as client:
        # Active job refuses cleanup (409).
        assert client.delete(f"/jobs/{done_id}/artifacts").status_code == 409
        sa3_store.update_job(done_id, status="done")
        reply = client.delete(f"/jobs/{done_id}/artifacts")
        assert reply.status_code == 200
        assert reply.json()["deleted"] == 2
        assert not wav.exists() and not meta.exists()
        assert client.delete("/jobs/does-not-exist/artifacts").status_code == 404


def test_m9_mlx_trailing_edge_inpaint_mask_and_deterministic_decoder(sa3_store):
    source = sa3_store.audio_dir / "short.wav"
    sf.write(source, np.zeros((round(0.95 * 44100), 2), dtype=np.float32), 44100)
    sa3_store.settings.mlx_decoder = "same-l"  # verify small models ignore mismatched setting
    provider = StableAudioMLXProvider(sa3_store, sa3_store.settings)

    assert provider._decoder_for_model("medium") == "same-l"
    assert provider._decoder_for_model("medium-mlx") == "same-l"
    assert provider._decoder_for_model("sm-music") == "same-s"
    assert provider._decoder_for_model("sm-sfx") == "same-s"

    # Latent 10 starts at 10 * 4096 / 44100 ≈ 0.9288 s. Selection (0.93, 0.94)
    # lies inside the trailing partial latent [10, 11) of a 0.95 s clip.
    step = 4096 / 44100
    req = InpaintRequest(
        provider="stable_audio_mlx",
        model="sm-sfx",
        prompt="spark",
        duration=0.95,
        input_audio_path=str(source),
        inpaint_ranges=[(0.93, 0.94)],
    )
    cmd = provider._build_command(req, sa3_store.audio_dir / "out.wav", seed=7)
    assert cmd[cmd.index("--decoder") + 1] == "same-s"
    cli_seconds = float(cmd[cmd.index("--seconds") + 1])
    start, end = map(float, cmd[cmd.index("--inpaint-range") + 1].split(","))
    assert round(start / step) == 10
    assert round(end / step) == 11
    assert 0.0 <= start < end <= cli_seconds + 1e-12


def test_p1_mlx_legacy_fallback_trailing_edge_inpaint_pads_and_trims(sa3_store, monkeypatch):
    provider = StableAudioMLXProvider(sa3_store, sa3_store.settings)
    monkeypatch.setattr(provider, "is_available", lambda: True)
    provider.mlx_dir().mkdir(parents=True, exist_ok=True)
    step = 4096 / 44100

    for duration, sel in ((0.95, (0.93, 0.94)), (8.0, (2.0, 8.0))):
        orig_frames = round(duration * 44100)
        source = sa3_store.audio_dir / f"src_{duration}.wav"
        original = np.full((orig_frames, 2), 400, dtype=np.int16)
        sf.write(source, original, 44100, subtype="PCM_16")

        seen_cmd: list[str] = []

        def fake_cli(command, **kwargs):
            seen_cmd.extend(command)
            cli_seconds = float(command[command.index("--seconds") + 1])
            in_start, in_end = map(float, command[command.index("--inpaint-range") + 1].split(","))
            # Real MLX CLI rejects end > seconds!
            assert 0.0 <= in_start < in_end <= cli_seconds + 1e-9
            # Verify 100% of requested samples lie inside masked latents [round(start/step), round(end/step)).
            lo_lat = round(in_start / step)
            hi_lat = round(in_end / step)
            req_s = round(sel[0] * 44100)
            req_e = round(sel[1] * 44100)
            assert lo_lat * 4096 <= req_s
            assert hi_lat * 4096 >= req_e
            # Verify padded input covers the CLI duration.
            init_info = sf.info(command[command.index("--init-audio") + 1])
            cli_frames = round(cli_seconds * 44100)
            assert init_info.frames >= cli_frames
            sf.write(
                command[command.index("--out") + 1],
                np.full((cli_frames, 2), 900, dtype=np.int16),
                44100,
                subtype="PCM_16",
            )
            proc = Mock()
            proc.returncode = 0
            proc.poll.return_value = 0
            proc.communicate.return_value = ("", "")
            return proc

        monkeypatch.setattr(subprocess, "Popen", fake_cli)
        result = provider.inpaint(
            InpaintRequest(
                provider="stable_audio_mlx",
                model="sm-sfx",
                prompt="spark",
                duration=duration,
                seed=9,
                input_audio_path=str(source),
                inpaint_ranges=[sel],
            )
        )
        assert result.status == "done", result.error
        out_path = sa3_store.resolve_existing_output_path(result.audio_files[0])
        rendered, sr = sf.read(out_path, dtype="int16")
        assert sr == 44100 and len(rendered) == orig_frames
        expected = original.copy()
        expected[round(sel[0] * 44100) : round(sel[1] * 44100)] = 900
        np.testing.assert_array_equal(rendered, expected)
        # No leaked padded scratch inputs.
        assert not list(sa3_store.scratch_dir.glob("mlx_padded_*.wav"))


def test_m9_env_unification_and_request_defaults(monkeypatch):
    from oram.engines import sa3_launcher

    req = StableAudioRenderRequest(prompt="rain")
    assert req.local_provider == ""
    assert req.local_model == "auto"
    params = engine_params(req, duration=4.0)
    assert "local_provider" not in params
    assert "local_model" not in params

    # ORAM_SA3_PROVIDER applies when ORAM_STABLE_AUDIO_LOCAL_PROVIDER is unset.
    monkeypatch.delenv("ORAM_STABLE_AUDIO_LOCAL_PROVIDER", raising=False)
    monkeypatch.setenv("ORAM_SA3_PROVIDER", "stable_audio_python")
    assert sa3_launcher._resolve_local_provider() == "stable_audio_python"
    eng = LocalStableAudio3Engine("http://127.0.0.1:8765")
    assert eng._provider_backend == "stable_audio_python"
    # LoRA validation succeeds automatically because env resolves to Python backend.
    lora_req = StableAudioRenderRequest(
        prompt="brass",
        mode="lora_mixer",
        lora_a_path="/tmp/a.safetensors",
        lora_a_strength=0.7,
    )
    validate_controls(lora_req, LOCAL_ENGINE, 120)

    # ORAM_STABLE_AUDIO_LOCAL_PROVIDER takes precedence over ORAM_SA3_PROVIDER.
    monkeypatch.setenv("ORAM_STABLE_AUDIO_LOCAL_PROVIDER", "mock")
    assert sa3_launcher._resolve_local_provider() == "mock"
    eng2 = LocalStableAudio3Engine("http://127.0.0.1:8765")
    assert eng2._provider_backend == "mock"


def test_m9_write_local_input_no_step_and_outside_tempdir_staging(tmp_path):
    temps: list[Path] = []
    try:
        # Peak 0.96 (< 1.0) must NOT be scaled down to 0.9!
        sub_unity = np.full((1024, 2), 0.96, dtype=np.float32)
        p1 = _write_local_input(sub_unity, 44100, "PCM_16", temps)
        read_sub, _ = sf.read(p1, dtype="float32")
        assert np.max(np.abs(read_sub)) == pytest.approx(0.96, abs=1e-3)

        # Peak 1.6 (> 1.0) IS scaled down to <= 1.0 to avoid clipping.
        hot = np.full((1024, 2), 1.6, dtype=np.float32)
        p2 = _write_local_input(hot, 44100, "PCM_16", temps)
        read_hot, _ = sf.read(p2, dtype="float32")
        assert np.max(np.abs(read_hot)) == pytest.approx(1.0, abs=1e-3)

        # Matching 44.1 kHz stereo PCM_16 WAV outside tempdir must be staged into tempdir.
        outside_dir = Path.cwd() / ".tmp_test_outside_stage"
        outside_dir.mkdir(exist_ok=True)
        outside_wav = outside_dir / "source.wav"
        try:
            sf.write(outside_wav, np.full((1024, 2), 0.25, dtype=np.float32), 44100, subtype="PCM_16")
            staged_str = _payload_input_audio_path(
                {"init_audio_path": str(outside_wav)}, temps, "stable_audio_mlx"
            )
            staged = Path(staged_str).resolve()
            assert staged != outside_wav.resolve()
            staged.relative_to(Path(tempfile.gettempdir()).resolve())
        finally:
            outside_wav.unlink(missing_ok=True)
            outside_dir.rmdir()
    finally:
        for p in temps:
            p.unlink(missing_ok=True)


def test_m9_models_load_returns_http_error_status(monkeypatch):
    from oram_sa3_server.routes import models as models_route

    fake_registry = Mock()
    fake_registry.load_model.side_effect = ValueError("unknown model: nope")
    monkeypatch.setattr(models_route, "registry", fake_registry)
    app = FastAPI()
    app.include_router(models_route.router)

    with TestClient(app) as client:
        r1 = client.post("/models/load", json={"provider": "mock", "model": "nope"})
        assert r1.status_code == 422
        assert "unknown model" in r1.json()["detail"]

        fake_registry.load_model.side_effect = RuntimeError("backend missing")
        r2 = client.post("/models/load", json={"provider": "stable_audio_python", "model": "medium"})
        assert r2.status_code == 503
        assert "backend missing" in r2.json()["detail"]


# ---------------------------------------------------------------------------
# M10: ElevenLabs & Gateway policy/correctness
# ---------------------------------------------------------------------------


def test_m10_elevenlabs_client_persistent_bounded_and_no_retries(monkeypatch):
    from oram.gateway.client import ElevenLabsHTTPClient

    client = ElevenLabsHTTPClient("secret-key", timeout=10.0)
    c1 = client._get_client()
    c2 = client._get_client()
    assert c1 is c2

    # Allowlist enforcement via bounded_request.
    monkeypatch.setenv("ORAM_NETWORK_ALLOWLIST", "example.com")
    with pytest.raises(ValueError, match="not allowed"):
        client.post_json("/sound-generation", {"text": "wind"})
    monkeypatch.delenv("ORAM_NETWORK_ALLOWLIST", raising=False)

    # Redirect rejection & no retry on ReadTimeout.
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if req.url.path.endswith("/redirect"):
            return httpx.Response(302, headers={"location": "https://evil.example/"}, request=req)
        raise httpx.ReadTimeout("timeout")

    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="redirects"):
        client.post_json("/redirect", {})
    assert calls == 1

    calls = 0
    with pytest.raises(httpx.ReadTimeout):
        client.post_json("/sound-generation", {"text": "wind"})
    assert calls == 1

    client.close()
    assert client._client is None


def test_m10_sfx_decodes_24bit_8bit_wav_and_clamps_22s(monkeypatch):
    from oram.gateway.sfx import SFXAdapter

    adapter = SFXAdapter(api_key="test-key")
    tone = (0.4 * np.sin(2 * np.pi * 440 * np.arange(4410) / 44100)).astype(np.float32)

    # 24-bit WAV
    wav24 = _wav_bytes(np.column_stack([tone, -tone]), 44100, subtype="PCM_24")
    audio24, sr24 = adapter._decode_audio(wav24)
    assert sr24 == 44100 and audio24.shape == (4410, 2)
    np.testing.assert_allclose(audio24[:, 0], tone, atol=1e-4)

    # 8-bit unsigned PCM WAV
    wav8 = _wav_bytes(tone, 44100, subtype="PCM_U8")
    audio8, sr8 = adapter._decode_audio(wav8)
    assert sr8 == 44100 and audio8.shape == (4410, 2)
    np.testing.assert_allclose(audio8[:, 0], tone, atol=0.02)

    # Duration clamp aligned to 22.0s
    sent_bodies: list[dict] = []

    def fake_post(path, body, timeout=None):
        sent_bodies.append(body)
        return httpx.Response(200, content=wav24, headers={})

    monkeypatch.setattr(adapter._get_client(None), "post_json", fake_post)
    adapter.generate("thunder", {"duration_seconds": 30.0})
    assert sent_bodies[0]["duration_seconds"] == 22.0
    adapter.close()


def test_m10_music_voice_scribe_and_elevenlabs_engines(monkeypatch):
    from oram.engines.elevenlabs import ElevenLabsIsolationEngine, ElevenLabsVoiceDesignEngine
    from oram.gateway.music import MusicAdapter
    from oram.gateway.scribe import ScribeAdapter
    from oram.gateway.voice import VoiceAdapter

    # MusicAdapter reports decoded duration (2.0 s) rather than requested (30.0 s).
    wav_2s = _wav_bytes(np.ones((44100 * 2, 2), dtype=np.float32) * 0.1, 44100)
    music = MusicAdapter(api_key="k")
    monkeypatch.setattr(music._get_client(None), "post_json", lambda p, b, timeout=None: httpx.Response(200, content=wav_2s))
    mres = music.generate("ambient pad", {"duration_seconds": 30.0})
    assert mres.duration_seconds == pytest.approx(2.0)
    music.close()

    # VoiceAdapter honors speed and peak-scales hot audio before PCM16 upload.
    voice = VoiceAdapter(api_key="k")
    tts_bodies: list[dict] = []
    sts_uploads: list[bytes] = []
    monkeypatch.setattr(
        voice._get_client(None),
        "post_json",
        lambda p, b, timeout=None: (tts_bodies.append(b), httpx.Response(200, content=wav_2s))[1],
    )
    monkeypatch.setattr(
        voice._get_client(None),
        "post_multipart",
        lambda p, files, data=None, timeout=None: (
            sts_uploads.append(files["audio"][1].read()),
            httpx.Response(200, content=wav_2s),
        )[1],
    )
    voice.generate("hello", {"speed": 1.35})
    assert tts_bodies[0]["voice_settings"]["speed"] == 1.35

    hot = np.linspace(-2.5, 2.5, 4410, dtype=np.float32)
    voice.speech_to_speech(hot, 44100)
    uploaded, _ = sf.read(io.BytesIO(sts_uploads[0]), dtype="float32")
    # Peak-scaled linearly instead of hard-clipped at 1.0 (midpoint stays ~0.5, not 1.0).
    assert uploaded[len(uploaded) * 3 // 4] == pytest.approx(0.5, abs=0.02)
    voice.close()

    # ScribeAdapter populates result.speakers when diarize=True and peak-scales upload.
    scribe = ScribeAdapter(api_key="k")
    scribe_uploads: list[bytes] = []
    scribe_payload = {
        "text": "hello there",
        "language_code": "en",
        "words": [
            {"text": "hello", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "speaker_0"},
            {"text": "there", "start": 0.5, "end": 0.9, "type": "word", "speaker_id": "speaker_1"},
            {"text": "again", "start": 1.0, "end": 1.3, "type": "word", "speaker_id": "speaker_0"},
        ],
    }
    monkeypatch.setattr(
        scribe._get_client(),
        "post_multipart",
        lambda p, files, data=None, timeout=None: (
            scribe_uploads.append(files["file"][1].read()),
            httpx.Response(200, json=scribe_payload),
        )[1],
    )
    sres = scribe.transcribe(hot, 44100, {"diarize": True})
    assert sres.speakers == ["speaker_0", "speaker_1"]
    supload, _ = sf.read(io.BytesIO(scribe_uploads[0]), dtype="float32")
    assert supload[len(supload) * 3 // 4] == pytest.approx(0.5, abs=0.02)
    scribe.close()

    # ElevenLabsVoiceDesignEngine uses decode_audio_base64; IsolationEngine peak-scales & guards sr > 0.
    iso_uploads: list[bytes] = []

    class FakeELClient:
        def __init__(self, *args, **kwargs):
            pass

        def post_json(self, path, body):
            return httpx.Response(
                200,
                json={
                    "previews": [
                        {
                            "audio_base64": base64.b64encode(wav_2s).decode("ascii"),
                            "generated_voice_id": "v_123",
                        }
                    ]
                },
            )

        def post_multipart(self, path, files, data=None):
            iso_uploads.append(files["audio"][1].read())
            return httpx.Response(200, content=wav_2s)

        def parse_cost_header(self, resp):
            return None

        def close(self):
            pass

    monkeypatch.setattr("oram.gateway.client.ElevenLabsHTTPClient", FakeELClient)
    vd = ElevenLabsVoiceDesignEngine(api_key="k").generate(GenerationRequest(prompt="warm voice"))
    assert vd.sample_rate == 44100 and vd.duration_seconds == pytest.approx(2.0)

    iso = ElevenLabsIsolationEngine(api_key="k").generate(
        GenerationRequest(prompt="isolate", source_audio=hot, source_sample_rate=44100)
    )
    assert iso.sample_rate == 44100 and iso.duration_seconds == pytest.approx(2.0)
    iupload, _ = sf.read(io.BytesIO(iso_uploads[0]), dtype="float32")
    assert iupload[len(iupload) * 3 // 4] == pytest.approx(0.5, abs=0.02)


# ---------------------------------------------------------------------------
# M11: Pipeline speed & quality polish
# ---------------------------------------------------------------------------


def test_m11_oversampled_peak_bit_exact_and_fast():
    from scipy.signal import resample_poly

    rng = np.random.default_rng(123)
    n = 12 * 44100
    t = np.arange(n, dtype=np.float32) / 44100.0
    env = 0.08 + 0.92 * np.exp(-((t - 5.2) / 0.08) ** 2)
    audio = (rng.standard_normal((n, 2)).astype(np.float32) * 0.25) * env[:, None]

    # Reference brute-force calculation.
    ref = 0.0
    for start in range(0, len(audio), 65536):
        stop = min(len(audio), start + 65536)
        lo = max(0, start - 16)
        samples = resample_poly(audio[lo : stop + 16], 4, 1, axis=0)
        core = samples[4 * (start - lo) : 4 * (stop - lo)]
        ref = max(ref, float(core.max()), -float(core.min()))

    assert oversampled_peak(audio) == ref
    assert oversampled_peak(np.zeros((0, 2), dtype=np.float32)) == 0.0


def test_m11_splice_render_clips_only_modified_slice_and_smooth_continuation():
    rate = 1000
    # Full continuation crossfades boundary without flat DC hold.
    t = np.arange(400, dtype=np.float32)
    source = np.column_stack([0.5 * np.sin(2 * np.pi * t[:200] / 40.0)] * 2)
    full_render = np.column_stack([0.5 * np.sin(2 * np.pi * t / 40.0)] * 2)
    out_full = splice_render(source, full_render, rate, "continue", continuation_format="full")
    assert out_full.shape == (400, 2)
    # Seamless match with continuous sine wave across boundary!
    np.testing.assert_allclose(out_full, full_render, atol=1e-5)

    # Extension format with rising ramp extrapolates slope smoothly instead of flat DC.
    ramp_src = np.column_stack([np.linspace(0.0, 0.4, 100, dtype=np.float32)] * 2)
    ramp_tail = np.column_stack([np.linspace(0.404, 0.8, 100, dtype=np.float32)] * 2)
    out_ext = splice_render(ramp_src, ramp_tail, rate, "continue", continuation_format="extension")
    assert out_ext.shape == (200, 2)
    assert out_ext[101, 0] > ramp_src[-1, 0]

    # Inpaint preserves hot unedited samples untouched while clipping edited slice.
    hot_src = np.full((200, 2), 1.25, dtype=np.float32)
    hot_render = np.full((200, 2), 1.5, dtype=np.float32)
    spliced = splice_render(hot_src, hot_render, rate, "inpaint", [{"start": 0.05, "end": 0.15}])
    np.testing.assert_array_equal(spliced[:50], hot_src[:50])
    np.testing.assert_array_equal(spliced[150:], hot_src[150:])
    assert float(np.max(spliced[60:140])) == pytest.approx(0.98)


def test_p1_splice_render_continuation_preserves_all_source_frames_at_48khz():
    rate = 48000
    n_src = 4800
    t = np.arange(n_src * 2, dtype=np.float32) / rate
    source = np.column_stack(
        [
            1.15 * np.sin(2.0 * np.pi * 220.0 * t[:n_src]),
            -0.65 * np.cos(2.0 * np.pi * 330.0 * t[:n_src]),
        ]
    ).astype(np.float32)
    # Divergent full timeline render whose prefix differs from source across all frames.
    full_render = np.column_stack(
        [
            -0.5 * np.cos(2.0 * np.pi * 510.0 * t),
            0.4 * np.sin(2.0 * np.pi * 610.0 * t),
        ]
    ).astype(np.float32)

    out_full = splice_render(source, full_render, rate, "continue", continuation_format="full")
    assert out_full.shape == (n_src * 2, 2)
    assert out_full.dtype == source.dtype
    # Exact 0.0 diff across ALL existing source frames (including the final 192 frames!).
    assert np.array_equal(out_full[:n_src], source)
    # Blended tail stays within endpoint envelope and has no 4 ms flat DC hold.
    tail_head = out_full[n_src : n_src + 192]
    assert np.max(np.abs(np.diff(tail_head, axis=0))) > 1e-4
    env_max = np.maximum(np.abs(source[-1]), np.abs(np.clip(full_render[n_src : n_src + 192], -0.98, 0.98)))
    assert np.all(np.abs(tail_head) <= env_max + 1e-6)
    # Beyond the 4 ms fade window, tail matches clipped render verbatim.
    np.testing.assert_array_equal(
        out_full[n_src + 192 :],
        np.clip(full_render[n_src + 192 :], -0.98, 0.98).astype(np.float32),
    )

    out_ext = splice_render(source, full_render[n_src:], rate, "continue", continuation_format="extension")
    assert out_ext.shape == (n_src * 2, 2)
    assert out_ext.dtype == source.dtype
    assert np.array_equal(out_ext[:n_src], source)


def test_m11_local_engine_persistent_client_and_fal_stereo():
    engine = LocalStableAudio3Engine("http://127.0.0.1:8765")
    c1 = engine._get_client()
    c2 = engine._get_client()
    assert c1 is c2
    engine.close()
    assert engine._client is None

    # FalStableAudioEngine._encode_source_audio preserves distinct L/R channels.
    fal = FalStableAudioEngine(api_key="k")
    stereo = np.column_stack([
        np.full(512, 0.4, dtype=np.float32),
        np.full(512, -0.2, dtype=np.float32),
    ])
    uri = fal._encode_source_audio(stereo, 44100)
    assert uri.startswith("data:audio/wav;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    decoded, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    assert sr == 44100 and decoded.shape == (512, 2)
    np.testing.assert_allclose(decoded[:, 0], 0.4, atol=1e-3)
    np.testing.assert_allclose(decoded[:, 1], -0.2, atol=1e-3)


def test_m11_sa3_launcher_backoff_stop_and_dangling_symlinks(tmp_path, monkeypatch):
    from oram.engines import sa3_launcher

    # _wait_until_healthy reuses a single httpx.Client with 50->150 ms backoff.
    sleeps: list[float] = []
    monkeypatch.setattr(sa3_launcher.time, "sleep", lambda d: sleeps.append(round(d, 4)))
    clients_created = 0
    gets = 0

    class FakeClient:
        def __init__(self, timeout=None):
            nonlocal clients_created
            clients_created += 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url):
            nonlocal gets
            gets += 1
            return httpx.Response(200 if gets >= 5 else 503)

    monkeypatch.setattr(httpx, "Client", FakeClient)
    proc = Mock()
    proc.poll.return_value = None
    assert sa3_launcher._wait_until_healthy(8766, proc, 5.0) is True
    assert clients_created == 1
    assert sleeps == [0.05, 0.075, 0.1125, 0.15]

    # stop_sa3_server clears _sa3_server_port as well as process handle.
    sa3_launcher._sa3_server_process = Mock()
    sa3_launcher._sa3_server_port = 8766
    sa3_launcher.stop_sa3_server()
    assert sa3_launcher._sa3_server_process is None
    assert sa3_launcher._sa3_server_port is None

    # Dangling symlink for weights / binary treated as unavailable.
    monkeypatch.setenv("ORAM_STABLE_AUDIO_LOCAL_PROVIDER", "stable_audio_mlx")
    monkeypatch.setattr(sa3_launcher.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sa3_launcher.platform, "machine", lambda: "arm64")
    mlx_dir = tmp_path / "optimized" / "mlx"
    (mlx_dir / ".venv" / "bin").mkdir(parents=True)
    sa3_bin = mlx_dir / "sa3"
    sa3_bin.write_text("#!/bin/sh\n")
    sa3_bin.chmod(0o755)
    venv_py = mlx_dir / ".venv" / "bin" / "python"
    venv_py.write_text("#!/bin/sh\n")
    weights = mlx_dir / "weights"
    weights.mkdir()
    dangling = weights / "medium.safetensors"
    dangling.symlink_to(tmp_path / "nonexistent_target.safetensors")
    monkeypatch.setenv("GERMINATOR_MLX_REPO_DIR", str(tmp_path))
    assert sa3_launcher.embedded_runtime_available() is False
    # Replacing with a real weight file makes it available.
    dangling.unlink()
    (weights / "medium.safetensors").write_bytes(b"ok")
    assert sa3_launcher.embedded_runtime_available() is True


def test_m11_router_populates_intent_and_thread_safe_records():
    class _DummyEngine:
        def __init__(self, eid: str, provider: EngineProvider, caps: list[AudioCapability]):
            self.spec = EngineSpec(
                id=eid,
                provider=provider,
                label=eid,
                mode=EngineMode.LOCAL if provider == EngineProvider.LOCAL else EngineMode.CLOUD,
                capabilities=caps,
                requires_api_key=False,
            )

        def is_available(self):
            return True

        def generate(self, request):
            return GenerationResult(
                audio=np.zeros((32, 2), dtype=np.float32),
                sample_rate=44100,
                engine_id=self.spec.id,
                provider=self.spec.provider.value,
                prompt_used=request.prompt,
                duration_seconds=32 / 44100,
            )

    reg = EngineRegistry()
    reg.register(_DummyEngine("e-sfx", EngineProvider.ELEVENLABS, [AudioCapability.TEXT_TO_SOUND_EFFECT]))
    reg.register(_DummyEngine("e-music", EngineProvider.LOCAL, [AudioCapability.TEXT_TO_MUSIC]))
    router = EngineRouter(reg)

    d1 = router.route(GenerationRequest(prompt="p", engine_id="e-sfx", intent=SonicIntent.SOUND_EFFECT))
    d2 = router.route(GenerationRequest(prompt="p", provider=EngineProvider.LOCAL, intent=SonicIntent.MUSIC))
    d3 = router.route(GenerationRequest(prompt="p", intent=SonicIntent.MUSIC))
    assert d1.intent == "sound_effect"
    assert d2.intent == "music"
    assert d3.intent == "music"

    errors: list[Exception] = []

    def hammer():
        try:
            for _ in range(30):
                router.execute(GenerationRequest(prompt="p", intent=SonicIntent.MUSIC))
                _ = router.get_health()
                _ = router.get_history()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=hammer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert router.get_health()["e-music"].success_count == 120
    assert len(router.get_history(limit=100)) == EngineRouter.HISTORY_MAX


def test_m11_vectorized_sa3_dsp_control_pitch_guard_and_lazy_httpx(tmp_path, monkeypatch):
    from oram_sa3_server.routes import audio_tools, control
    from oram_sa3_server.schemas import ControlAudioAnalysisRequest

    # 1. Vectorized write_sine_wav matches exact PCM16 sine wave.
    sine_path = tmp_path / "sine.wav"
    write_sine_wav(sine_path, duration=0.1, sample_rate=16000, frequency=400.0, amplitude=0.5, channels=2)
    with wave.open(str(sine_path), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 16000 and wf.getnframes() == 1600
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2)
        np.testing.assert_array_equal(raw[:, 0], raw[:, 1])
        assert int(np.max(np.abs(raw))) == int(32767 * 0.5)

    # 2. Vectorized _normalize_frames, _reverse_frames, _onset_regions.
    payload = audio_tools.WavPayload(
        channels=2,
        sample_width=2,
        sample_rate=16000,
        frame_count=1600,
        frames=raw.tobytes(),
    )
    norm_arr = np.frombuffer(audio_tools._normalize_frames(payload), dtype="<i2")
    assert int(np.max(np.abs(norm_arr))) == round(32767 * 0.98)
    rev_arr = np.frombuffer(audio_tools._reverse_frames(payload), dtype="<i2").reshape(-1, 2)
    np.testing.assert_array_equal(rev_arr, raw[::-1])
    regions = audio_tools._onset_regions(payload, threshold=0.3)
    assert regions

    # 3. _analyze_features guards pitch/chroma behind requested features.
    monkeypatch.setattr(
        control,
        "_chroma_unit",
        Mock(side_effect=AssertionError("chroma should not run when pitch/chroma not requested")),
    )
    samples = control.array.array("h")
    samples.frombytes(raw.tobytes())
    pts, summaries = control._analyze_features(
        samples=samples,
        channels=2,
        sample_rate=16000,
        frame_count=1600,
        request=ControlAudioAnalysisRequest(
            input_audio_path="dummy.wav",
            features=["envelope", "rms", "transient", "spectral_centroid"],
        ),
    )
    assert set(pts.keys()) == {"envelope", "rms", "transient", "spectral_centroid"}
    assert len(summaries) == 4

    # 4. image_to_audio does not eagerly import httpx at module import time.
    code = (
        "import sys; "
        "import oram_sa3_server.routes.image_to_audio; "
        "assert 'httpx' not in sys.modules, 'httpx imported eagerly'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(Path.cwd() / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_astra_reaudit_storage_ownership_cleanup_grace_cancel_and_malformed_meta(sa3_store):
    """Regression suite for Astra re-audit P0/P1 storage findings."""
    from oram_sa3_server.schemas import GenerationResult as Sa3GenerationResult
    from oram_sa3_server.storage import StorageManager

    storage = sa3_store
    storage.settings.max_output_bytes = 1
    storage.settings.retention_ttl_seconds = 60.0
    storage.ensure_dirs()

    # 1. [P0] Unrelated .flac sharing basename with ephemeral .wav sidecar must NOT be deleted.
    unrelated_flac = storage.audio_dir / "shared_stem.flac"
    unrelated_flac.write_bytes(b"durable-flac" * 100)
    eph_wav = storage.audio_dir / "shared_stem.wav"
    eph_wav.write_bytes(b"ephemeral-wav" * 100)
    eph_meta = storage.metadata_dir / "shared_stem.json"
    old_ts = time.time() - 3600.0
    eph_meta.write_text(
        json.dumps(
            {
                "ephemeral": True,
                "mode": "text-to-audio",
                "output_audio_path": storage.relative_path(eph_wav),
                "completed_at": old_ts,
            }
        ),
        encoding="utf-8",
    )
    os.utime(unrelated_flac, (old_ts - 600, old_ts - 600))
    os.utime(eph_wav, (old_ts, old_ts))
    os.utime(eph_meta, (old_ts, old_ts))

    storage.evict_outputs(max_bytes=1, ttl_seconds=60.0, recent_grace_seconds=0.0)
    assert unrelated_flac.exists(), "unrelated same-stem FLAC must never be evicted"
    assert not eph_wav.exists()
    assert not eph_meta.exists()

    # 2. [P0] Explicit cleanup_job_artifacts on metadata-edit job must NOT delete durable import.
    imp_wav = storage.audio_dir / "imported_clip.wav"
    imp_wav.write_bytes(b"imported-audio" * 50)
    imp_meta = storage.metadata_dir / "imported_clip.json"
    imp_meta.write_text(
        json.dumps(
            {
                "ephemeral": False,
                "imported": True,
                "mode": "import",
                "output_audio_path": storage.relative_path(imp_wav),
            }
        ),
        encoding="utf-8",
    )
    storage.record_result(
        Sa3GenerationResult(
            job_id="metadata-edit",
            status="done",
            audio_files=[storage.relative_path(imp_wav)],
            metadata_files=[storage.relative_path(imp_meta)],
            provider="local",
            model="wav-tools",
            mode="audio-metadata",
            ephemeral=False,
        )
    )
    assert storage.cleanup_job_artifacts("metadata-edit") == 0
    assert imp_wav.exists() and imp_meta.exists()

    # 3. [P1] Persisted completed_at grace survives storage restart & >500-job turnover.
    fresh_wav = storage.audio_dir / "fresh_ephemeral.wav"
    fresh_wav.write_bytes(b"fresh" * 100)
    fresh_meta = storage.metadata_dir / "fresh_ephemeral.json"
    storage.write_metadata(
        metadata_path=fresh_meta,
        request=GenerateRequest(prompt="fresh", ephemeral=True),
        mode="text-to-audio",
        provider="mock",
        model="mock-v1",
        seed=1,
        output_audio_path=fresh_wav,
        sample_rate=44100,
        status="done",
    )
    restarted = StorageManager(storage.settings)
    restarted.evict_outputs(max_bytes=1, ttl_seconds=0.0, recent_grace_seconds=300.0)
    assert fresh_wav.exists() and fresh_meta.exists(), "persisted grace must survive restart"

    # 4. [P1] Malformed UTF-8 sidecar must never break record_result or evict_outputs.
    bad_meta = storage.metadata_dir / "corrupt_sidecar.json"
    bad_meta.write_bytes(b"\xff\xfe\xfdnot-utf8")
    storage.evict_outputs(max_bytes=1, ttl_seconds=1.0, recent_grace_seconds=0.0)
    assert bad_meta.exists()

    # 5. [P1] Atomic cancel_job prevents late record_result from publishing done or evicting.
    job_id = storage.new_job("text-to-audio", {"prompt": "race", "ephemeral": True})
    cancelled, status = storage.cancel_job(job_id, error="cancelled")
    assert cancelled is True and status == "cancelled"
    evict_spy = Mock()
    storage.evict_outputs = evict_spy  # type: ignore[method-assign]
    storage.record_result(
        Sa3GenerationResult(
            job_id=job_id,
            status="done",
            audio_files=[],
            metadata_files=[],
            provider="mock",
            model="mock-v1",
            mode="text-to-audio",
            ephemeral=True,
        )
    )
    assert storage.get_job(job_id).status == "cancelled"
    evict_spy.assert_not_called()


def test_astra_final_storage_authoritative_ownership_grace_and_turnover_cancel(sa3_store):
    """Verify every remaining edge case from Astra's 2nd pre-push re-audit."""
    from oram_sa3_server.schemas import GenerationResult as Sa3GenerationResult
    from oram_sa3_server.storage import MAX_TRACKED_JOBS, StorageManager

    storage = sa3_store
    storage.settings.max_output_bytes = 1
    storage.settings.retention_ttl_seconds = 60.0
    storage.ensure_dirs()
    old_ts = time.time() - 3600.0

    # 1. [P0] Replacement audio placed at evicted path without a sidecar must NEVER be deleted.
    j1 = storage.new_job("text-to-audio", {"prompt": "ephem", "ephemeral": True})
    wav1 = storage.audio_dir / "reused_name.wav"
    meta1 = storage.metadata_dir / "reused_name.json"
    wav1.write_bytes(b"old-ephem" * 100)
    meta1.write_text(
        json.dumps(
            {
                "ephemeral": True,
                "job_id": j1,
                "output_audio_path": storage.relative_path(wav1),
                "completed_at": old_ts,
            }
        ),
        encoding="utf-8",
    )
    os.utime(wav1, (old_ts, old_ts))
    os.utime(meta1, (old_ts, old_ts))
    storage.update_job(
        j1,
        status="done",
        audio_files=[storage.relative_path(wav1)],
        metadata_files=[storage.relative_path(meta1)],
    )
    assert storage.evict_outputs(max_bytes=1, ttl_seconds=60.0, recent_grace_seconds=0.0) == 2
    assert not wav1.exists() and not meta1.exists()

    # Now user places unrelated recording at the same path with NO sidecar:
    wav1.write_bytes(b"unrelated-replacement" * 100)
    os.utime(wav1, (old_ts, old_ts))
    assert storage.evict_outputs(max_bytes=1, ttl_seconds=60.0, recent_grace_seconds=0.0) == 0
    assert wav1.exists(), "replacement audio without sidecar must never be evicted via stale job refs"

    # 2. [P0] cleanup_job_artifacts refuses unbacked audio AND conflicting sidecar claiming a durable import.
    unbacked = storage.audio_dir / "unbacked.wav"
    unbacked.write_bytes(b"keep-me" * 20)
    j_unbacked = storage.new_job("text-to-audio", {"ephemeral": True}, status="done")
    storage.update_job(j_unbacked, audio_files=[storage.relative_path(unbacked)], metadata_files=[])
    assert storage.cleanup_job_artifacts(j_unbacked) == 0
    assert unbacked.exists()

    imp_wav = storage.audio_dir / "durable_imp.wav"
    imp_wav.write_bytes(b"durable-import" * 20)
    imp_meta = storage.metadata_dir / "durable_imp.json"
    imp_meta.write_text(
        json.dumps(
            {
                "ephemeral": False,
                "imported": True,
                "mode": "audio-import",
                "output_audio_path": storage.relative_path(imp_wav),
            }
        ),
        encoding="utf-8",
    )
    conflict_meta = storage.metadata_dir / "conflict_other_stem.json"
    conflict_meta.write_text(
        json.dumps(
            {
                "ephemeral": True,
                "output_audio_path": storage.relative_path(imp_wav),
            }
        ),
        encoding="utf-8",
    )
    j_conflict = storage.new_job("text-to-audio", {"ephemeral": True}, status="done")
    storage.update_job(
        j_conflict,
        audio_files=[storage.relative_path(imp_wav)],
        metadata_files=[storage.relative_path(conflict_meta)],
    )
    assert storage.cleanup_job_artifacts(j_conflict) == 0
    assert imp_wav.exists() and imp_meta.exists() and conflict_meta.exists()

    # 3. [P1] Persisted completed_at wins over older st_mtime and stamps all items in a slow batch.
    batch_job = storage.new_job("text-to-audio", {"ephemeral": True}, status="running")
    b1_wav, b1_meta = storage.audio_dir / "batch_01.wav", storage.metadata_dir / "batch_01.json"
    b2_wav, b2_meta = storage.audio_dir / "batch_02.wav", storage.metadata_dir / "batch_02.json"
    for w, m in ((b1_wav, b1_meta), (b2_wav, b2_meta)):
        w.write_bytes(b"B" * 200)
        m.write_text(
            json.dumps({"ephemeral": True, "output_audio_path": storage.relative_path(w), "completed_at": old_ts}),
            encoding="utf-8",
        )
        os.utime(w, (old_ts, old_ts))
        os.utime(m, (old_ts, old_ts))
    storage.record_result(
        Sa3GenerationResult(
            job_id=batch_job,
            status="done",
            audio_files=[storage.relative_path(b1_wav), storage.relative_path(b2_wav)],
            metadata_files=[storage.relative_path(b1_meta), storage.relative_path(b2_meta)],
            provider="mock",
            model="mock-v1",
            mode="text-to-audio",
            ephemeral=True,
        )
    )
    # Even after older st_mtime and storage restart, both batch items stay protected by stamped completed_at.
    os.utime(b1_meta, (old_ts, old_ts))
    restarted = StorageManager(storage.settings)
    restarted.evict_outputs(max_bytes=1, ttl_seconds=60.0, recent_grace_seconds=300.0)
    assert b1_wav.exists() and b1_meta.exists()
    assert b2_wav.exists() and b2_meta.exists()
    assert json.loads(b1_meta.read_text(encoding="utf-8"))["job_id"] == batch_job

    # 4. [P1] Cancellation survives >500-job turnover while worker is still active.
    slow_id = storage.new_job("text-to-audio", {"ephemeral": True}, status="running")
    storage.create_cancel_event(slow_id)
    ok, status = storage.cancel_job(slow_id, error="cancelled")
    assert ok is True and status == "cancelled"
    for i in range(MAX_TRACKED_JOBS + 25):
        tid = storage.new_job("text-to-audio", {"prompt": f"turn-{i}"}, status="done")
        storage.update_job(tid, status="done")
    assert storage.get_job(slow_id) is None  # evicted from bounded self.jobs
    assert storage.is_job_cancelled(slow_id) is True  # still remembered while worker active!
    evict_spy = Mock()
    storage.evict_outputs = evict_spy  # type: ignore[method-assign]
    storage.record_result(
        Sa3GenerationResult(
            job_id=slow_id,
            status="done",
            audio_files=[],
            metadata_files=[],
            provider="mock",
            model="mock-v1",
            mode="text-to-audio",
            ephemeral=True,
        )
    )
    assert storage.get_job(slow_id) is None  # must NOT be recreated as done
    evict_spy.assert_not_called()
    storage.clear_job_cancel(slow_id)

    # 5. [P0] Completion stamping MUST complete BEFORE status="done" is visible to cleanup_job_artifacts.
    race_job = storage.new_job("text-to-audio", {"ephemeral": True}, status="running")
    r_wav = storage.audio_dir / "race_stamp.wav"
    r_meta = storage.metadata_dir / "race_stamp.json"
    r_wav.write_bytes(b"orig" * 40)
    r_meta.write_text(
        json.dumps(
            {
                "ephemeral": True,
                "job_id": race_job,
                "output_audio_path": storage.relative_path(r_wav),
            }
        ),
        encoding="utf-8",
    )
    entered_write = threading.Event()
    release_write = threading.Event()
    orig_write = storage._write_json_atomic

    def _paused_write(path, data):
        if Path(path).resolve() == r_meta.resolve():
            entered_write.set()
            release_write.wait(timeout=3.0)
        return orig_write(path, data)

    storage._write_json_atomic = _paused_write  # type: ignore[method-assign]
    t_record = threading.Thread(
        target=storage.record_result,
        args=(
            Sa3GenerationResult(
                job_id=race_job,
                status="done",
                audio_files=[storage.relative_path(r_wav)],
                metadata_files=[storage.relative_path(r_meta)],
                provider="mock",
                model="mock-v1",
                mode="text-to-audio",
                ephemeral=True,
            ),
        ),
    )
    t_record.start()
    assert entered_write.wait(timeout=2.0)
    # While stamping is paused, cleanup_job_artifacts must block until stamp finishes (never race!).
    cleanup_result: list[int] = []

    def _run_cleanup():
        cleanup_result.append(storage.cleanup_job_artifacts(race_job))

    t_cleanup = threading.Thread(target=_run_cleanup)
    t_cleanup.start()
    time.sleep(0.05)
    assert cleanup_result == [], "cleanup must not run while completion stamping is in flight"
    release_write.set()
    t_record.join(timeout=3.0)
    t_cleanup.join(timeout=3.0)
    assert cleanup_result == [2]
    assert not r_wav.exists() and not r_meta.exists()

    # 6. [P2] Ambiguous relative vs absolute ownership claims must NOT delete metadata.
    ambig_meta = storage.metadata_dir / "ambig_claim.json"
    ambig_meta.write_text(
        json.dumps(
            {
                "ephemeral": True,
                "output_audio_path": storage.relative_path(imp_wav),
                "absolute_output_audio_path": str(storage.audio_dir / "other_audio.wav"),
            }
        ),
        encoding="utf-8",
    )
    j_ambig = storage.new_job("text-to-audio", {"ephemeral": True}, status="done")
    storage.update_job(
        j_ambig,
        audio_files=[storage.relative_path(imp_wav)],
        metadata_files=[storage.relative_path(ambig_meta)],
    )
    assert storage.cleanup_job_artifacts(j_ambig) == 0
    assert imp_wav.exists() and ambig_meta.exists()
