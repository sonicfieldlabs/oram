"""Stable Audio 3 mode routing and daemon endpoints."""

from __future__ import annotations

import numpy as np
from starlette.testclient import TestClient

from oram.config import OramConfig
from oram.engines.adapter import EngineSpec, GenerationRequest, GenerationResult
from oram.engines.capabilities import AudioCapability, EngineMode, EngineProvider
from oram.engines.registry import EngineRegistry
from oram.engines.router import EngineRouter
from oram.engines.stable_audio import (
    _build_stable_audio3_payload,
    _germinator_request_from_payload,
    _parse_audio_payload,
)
from oram_daemon.server import LocalOramService, create_app
from oram_library import OramLibrary
from oram_security.credentials import MemoryCredentialStore


class _FakeStableAudio3Engine:
    spec = EngineSpec(
        id="stable-audio-3-local",
        provider=EngineProvider.LOCAL,
        label="Fake Stable Audio 3",
        mode=EngineMode.LOCAL,
        capabilities=[
            AudioCapability.TEXT_TO_SOUND_EFFECT,
            AudioCapability.TEXT_TO_MUSIC,
            AudioCapability.AUDIO_TO_AUDIO,
            AudioCapability.AUDIO_INPAINTING,
            AudioCapability.AUDIO_CONTINUATION,
            AudioCapability.LORA_MIXING,
            AudioCapability.AUDIO_LATENT,
        ],
        requires_api_key=False,
        supports_seed=True,
        supports_audio_input=True,
        max_duration_seconds=380.0,
    )

    def __init__(self):
        self.requests: list[GenerationRequest] = []

    def is_available(self) -> bool:
        return True

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        sr = 48000
        samples = max(1, int(request.duration_seconds * sr))
        audio = np.zeros((samples, 2), dtype=np.float32)
        audio[:, 0] = 0.05
        audio[:, 1] = -0.05
        return GenerationResult(
            audio=audio,
            sample_rate=sr,
            engine_id=self.spec.id,
            provider=self.spec.provider.value,
            prompt_used=request.prompt,
            duration_seconds=request.duration_seconds,
            metadata={"mode": request.parameters.get("stable_audio_mode")},
        )


def _service_with_fake_sa3(tmp_path):
    service = LocalOramService(
        OramConfig(mock_audio=True, session_dir=tmp_path / "sessions"),
        library=OramLibrary(tmp_path / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    fake = _FakeStableAudio3Engine()
    registry = EngineRegistry()
    registry.register(fake)
    service.engine_registry = registry
    service.engine_router = EngineRouter(registry)
    service.router.engine_registry = registry
    service.router.engine_router = service.engine_router
    return service, fake


def test_stable_audio_morph_uses_source_layer_and_params(tmp_path):
    service, fake = _service_with_fake_sa3(tmp_path)
    service.layers.assign_buffer(
        service.layers.layers[0],
        np.ones((24000, 2), dtype=np.float32) * 0.1,
    )
    app = create_app(service, auth_token="")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        response = client.post(
            "/stable-audio/render",
            json={
                "prompt": "turn this loop into bowed glass",
                "mode": "morph",
                "duration": 0.5,
                "model": "stable-audio-3-local",
                "source_layer": 1,
                "noise_depth": 0.65,
                "seed": 1234,
                "variation_count": 1,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["returned"] == len(data["sounds"]) == 1
    assert data["requested"] == 1
    assert data["layer"] == 2
    assert data["sound"]["tags"] == ["mode:morph", "stable-audio"]
    assert len(fake.requests) == 1
    request = fake.requests[0]
    assert request.source_audio is not None
    assert request.parameters["stable_audio_mode"] == "morph"
    assert request.parameters["init_noise_level"] == 0.65
    assert request.parameters["seed"] == 1234
    assert request.parameters["variation_count"] == 1


def test_stable_audio_inpaint_uses_loop_region_when_no_range_given(tmp_path):
    service, fake = _service_with_fake_sa3(tmp_path)
    layer = service.layers.layers[0]
    sr = service.session.sample_rate
    service.layers.assign_buffer(layer, np.zeros((sr, 2), dtype=np.float32))
    service.layers.set_loop_region(layer, start_sample=sr // 4, end_sample=sr // 2, enabled=True)
    app = create_app(service, auth_token="")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        response = client.post(
            "/stable-audio/render",
            json={
                "prompt": "replace with dry ceramic impacts",
                "mode": "inpaint",
                "duration": 1.0,
                "model": "stable-audio-3-local",
                "source_layer": 1,
            },
        )

    assert response.status_code == 200
    request = fake.requests[0]
    assert request.parameters["inpaint_ranges"] == [{"start": 0.25, "end": 0.5}]


def test_stable_audio_inpaint_preserves_source_duration_when_request_is_shorter(tmp_path):
    service, fake = _service_with_fake_sa3(tmp_path)
    layer = service.layers.layers[0]
    service.layers.assign_buffer(layer, np.zeros((12 * service.session.sample_rate, 2), dtype=np.float32))
    app = create_app(service, auth_token="")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        response = client.post(
            "/stable-audio/render",
            json={
                "prompt": "replace the middle with bowed glass",
                "mode": "inpaint",
                "duration": 8.0,
                "model": "stable-audio-3-local",
                "source_layer": 1,
                "inpaint_start": 8.5,
                "inpaint_end": 10.0,
            },
        )

    assert response.status_code == 200
    request = fake.requests[0]
    assert request.duration_seconds == 12.0
    assert request.parameters["source_duration"] == 12.0
    assert request.parameters["inpaint_ranges"] == [{"start": 8.5, "end": 10.0}]


def test_plugin_stable_audio_render_does_not_assign_daemon_layer(tmp_path):
    service, fake = _service_with_fake_sa3(tmp_path)
    app = create_app(service, auth_token="")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        response = client.post(
            "/plugin/stable-audio/render",
            json={
                "prompt": "short magnetic click texture",
                "mode": "lora_mixer",
                "local_provider": "stable_audio_python",
                "duration": 0.5,
                "model": "stable-audio-3-local",
                "lora_a_path": "/tmp/a.safetensors",
                "lora_a_strength": 0.8,
            },
        )
        state = client.get("/state").json()

    assert response.status_code == 200
    assert response.json()["layer"] is None
    assert all(layer["state"] == "empty" for layer in state["layers"])
    assert fake.requests[0].parameters["lora_stack"][0]["path"] == "/tmp/a.safetensors"


def test_stable_audio_morph_requires_source_audio(tmp_path):
    service, _fake = _service_with_fake_sa3(tmp_path)
    app = create_app(service, auth_token="")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        response = client.post(
            "/stable-audio/render",
            json={
                "prompt": "turn this into a soft drone",
                "mode": "morph",
                "duration": 0.5,
                "model": "stable-audio-3-local",
                "source_layer": 1,
            },
        )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


def test_stable_audio3_engines_register_from_config():
    cfg = OramConfig()
    cfg.stability_api_key = "test-stability-key"
    cfg.stable_audio_service_url = "http://127.0.0.1:19999"

    registry = EngineRegistry.from_config(cfg)

    assert registry.get("stability-stable-audio-3") is not None
    assert registry.get("stable-audio-3-local") is not None


def test_stable_audio_local_runtime_fields_are_forwarded(tmp_path):
    service, fake = _service_with_fake_sa3(tmp_path)
    app = create_app(service, auth_token="")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        response = client.post(
            "/stable-audio/render",
            json={
                "prompt": "short ceramic tick",
                "mode": "generate",
                "duration": 0.5,
                "provider": "local",
                "model": "stable-audio-3-local",
                "local_provider": "stable_audio_python",
                "local_model": "small-sfx",
                "service_url": "http://127.0.0.1:8765",
                "chunked_decode": False,
            },
        )

    assert response.status_code == 200
    request = fake.requests[0]
    assert request.parameters["local_provider"] == "stable_audio_python"
    assert request.parameters["local_model"] == "small-sfx"
    assert request.parameters["service_url"] == "http://127.0.0.1:8765"
    assert request.parameters["chunked_decode"] is False


def test_local_sa3_payload_maps_to_germinator_audio_to_audio():
    import soundfile as sf

    source = np.zeros((24000, 2), dtype=np.float32)
    request = GenerationRequest(
        prompt="turn this into metallic dust",
        duration_seconds=0.5,
        source_audio=source,
        source_sample_rate=48000,
        parameters={
            "stable_audio_mode": "morph",
            "init_noise_level": 0.42,
            "variation_count": 1,
        },
    )
    payload = _build_stable_audio3_payload(
        request,
        provider_backend="local_mlx",
        model="small-music",
        decoder="same-s",
        max_duration=380.0,
    )

    endpoint, body, temp_paths = _germinator_request_from_payload(payload)
    try:
        assert endpoint == "/audio-to-audio"
        assert body["provider"] == "stable_audio_mlx"
        assert body["model"] == "sm-music"
        assert body["init_noise_level"] == 0.42
        assert body["batch_size"] == 1
        assert body["input_audio_path"]
        assert sf.info(body["input_audio_path"]).samplerate == 44100
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)


def test_local_sa3_inpaint_payload_uses_source_duration_when_request_is_shorter():
    source = np.zeros((12 * 48000, 2), dtype=np.float32)
    request = GenerationRequest(
        prompt="replace the center with ceramic shimmer",
        duration_seconds=8.0,
        source_audio=source,
        source_sample_rate=48000,
        parameters={
            "stable_audio_mode": "inpaint",
            "inpaint_ranges": [{"start": 8.5, "end": 10.0}],
        },
    )

    payload = _build_stable_audio3_payload(
        request,
        provider_backend="local_mlx",
        model="small-music",
        decoder="same-s",
        max_duration=380.0,
    )
    endpoint, body, temp_paths = _germinator_request_from_payload(payload)
    try:
        assert endpoint == "/inpaint"
        assert body["duration"] == 12.0
        assert body["inpaint_ranges"] == [[8.5, 10.0]]
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)


def test_local_sa3_germinator_input_path_is_resampled(tmp_path):
    import soundfile as sf

    source_path = tmp_path / "source_48k.wav"
    sf.write(source_path, np.zeros((48000, 1), dtype=np.float32), 48000)

    endpoint, body, temp_paths = _germinator_request_from_payload({
        "mode": "morph",
        "provider": "stable_audio_mlx",
        "model": "sm-sfx",
        "prompt": "turn this into bright dust",
        "init_audio_path": str(source_path),
        "init_noise_level": 0.5,
    })
    try:
        info = sf.info(body["input_audio_path"])
        assert endpoint == "/audio-to-audio"
        assert info.samplerate == 44100
        assert info.channels == 2
        assert body["input_audio_path"] != str(source_path)
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)


def test_parse_audio_files_result_from_local_sidecar(tmp_path):
    import soundfile as sf

    path = tmp_path / "sidecar.wav"
    sf.write(path, np.zeros((1024, 2), dtype=np.float32), 48000)

    audio, sample_rate = _parse_audio_payload(
        {"status": "done", "audio_files": [str(path)]},
        allow_local_paths=True,
    )

    assert sample_rate == 48000
    assert audio.shape == (1024, 2)


def test_render_batch_preserves_every_provider_file(tmp_path):
    import httpx
    import soundfile as sf

    from oram.engines.stable_audio import _parse_render_batch

    files = []
    for index in range(3):
        path = tmp_path / f"clip-{index}.wav"
        sf.write(path, np.full((16, 2), index / 4), 44100, subtype="FLOAT")
        files.append(str(path))
    response = httpx.Response(200, json={"audio_files": files, "provider": "mock", "model": "fixture"})
    clips, details = _parse_render_batch(response, allow_local_paths=True, requested=3)
    assert [clip[0, 0] for clip, _ in clips] == [0, 0.25, 0.5]
    assert details["provider"] == "mock"
    assert details["model"] == "fixture"


def test_inpaint_preserves_all_samples_outside_region(tmp_path):
    from oram_daemon.server import StableAudioRenderRequest

    service, _ = _service_with_fake_sa3(tmp_path)
    layer = service.layers.layers[0]
    audio = np.linspace(-0.8, 0.8, 48000, dtype=np.float32)
    service.layers.assign_buffer(layer, np.column_stack((audio, -audio)))
    source = layer.buffer.copy()
    result = service.stable_audio_render(StableAudioRenderRequest(
        prompt="glass", source_layer=1, target_layer="source", mode="inpaint",
        model="stable-audio-3-local", inpaint_start=0.25, inpaint_end=0.75, duration=1,
    ))
    assert result["status"] == "ok"
    start, end = (round(seconds * layer.sample_rate) for seconds in (0.25, 0.75))
    np.testing.assert_array_equal(layer.buffer[:start], source[:start])
    np.testing.assert_array_equal(layer.buffer[end:], source[end:])
    assert not np.array_equal(layer.buffer[start:end], source[start:end])


def test_unsupported_controls_refused_before_dispatch_and_batches_preserved(tmp_path):
    from oram.service.stable_audio import StableAudioRenderRequest

    service, fake = _service_with_fake_sa3(tmp_path)
    profiles = service.stable_audio_modes()["providers"]
    assert "latent" not in profiles["stable_audio_mlx"]["modes"]
    assert profiles["stable_audio_python"]["chunked_decode"]
    for extra in (
        {"mode": "morph", "variation_count": 2}, {"mode": "latent"}, {"mode": "lora_mixer"},
        {"decoder": "same-s"}, {"chunked_decode": False}, {"noise_depth": 0.2},
        {"local_provider": "stability_api"}, {"provider": "stability"},
        {"mode": "inpaint", "inpaint_ranges": [{"start": 2, "end": 1}]},
    ):
        req = StableAudioRenderRequest(prompt="rain", model="stable-audio-3-local", **extra)
        result = service.stable_audio_render(req)
        assert result["error"] == "invalid_request" and result["message"]
    assert not fake.requests
    result = service.stable_audio_render(StableAudioRenderRequest(
        prompt="rain", model="stable-audio-3-local", variation_count=3, duration=0.5,
    ))
    assert result["status"] == "partial" and result["requested"] == 3 and result["returned"] == 1
    assert len(fake.requests) == 1 and fake.requests[0].parameters["variation_count"] == 3


def test_local_job_maps_controls_to_real_mlx_command_and_saves_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(tmp_path / "outputs"))
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import httpx
    import soundfile as sf

    from oram.engines.stable_audio import LocalStableAudio3Engine
    from oram.service.stable_audio import StableAudioRenderRequest
    from oram_sa3_server.providers.stable_audio_mlx_provider import StableAudioMLXProvider
    from oram_sa3_server.routes._utils import request_model_for_mode

    service, _ = _service_with_fake_sa3(tmp_path)
    engine = LocalStableAudio3Engine("http://127.0.0.1:8765")
    monkeypatch.setattr(engine, "is_available", lambda: True)
    registry = EngineRegistry()
    registry.register(engine)
    service.router.engine_router = EngineRouter(registry)
    output = tmp_path / "result.wav"
    sf.write(output, np.ones((512, 2), dtype=np.float32) / 8, 44100)
    sent = []

    def transport(client, method, url, **kwargs):
        sent.append((method, url))
        if method == "POST":
            submitted = kwargs["json"]
            assert submitted["mode"] == "text-to-audio"
            model, _ = request_model_for_mode(submitted["mode"], submitted["request"])
            settings = SimpleNamespace(mlx_repo_dir=tmp_path, mlx_decoder="same-s")
            cmd = StableAudioMLXProvider(None, settings)._build_command(model, output, model.seed)
            for flag, expected in (("--dit", "medium"), ("--decoder", "same-l"), ("--seed", "782"),
                                   ("--steps", "11"), ("--cfg", "3.5"), ("--negative-prompt", "speech"),
                                   ("--seconds", "1.5"), ("--prompt", "rain")):
                assert cmd[cmd.index(flag) + 1] == expected
            data = {"job_id": "abc"}
        else:
            data = {"job_id": "abc", "status": "done", "model": "medium-mlx", "metrics": {"decoder": "same-l"},
                    "provider": "stable_audio_mlx", "audio_files": [str(output), str(output)]}
        return httpx.Response(200, json=data, request=httpx.Request(method, url))

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    reply = service.stable_audio_render(StableAudioRenderRequest(
        prompt="rain", negative_prompt="speech", duration=1.5, seed=782, steps=11, cfg_scale=3.5,
        variation_count=2, provider="local", model="stable-audio-3-local",
    ))
    assert reply["status"] == "ok", reply
    assert len(sent) == 2 and sent[0][1].endswith("/jobs/submit") and sent[1][1].endswith("/jobs/abc")
    for i, sound in enumerate(reply["sounds"]):
        service.library.set_favorite(sound["id"], True)
        saved = json.loads(Path(sound["path"]).with_name("metadata.json").read_text())["settings"]
        assert saved["model"] == "medium-mlx" and saved["decoder"] == "same-l" and saved["seed"] == 782 + i


def test_sidecar_cancellation_retains_input_until_terminal_and_never_reposts(tmp_path, monkeypatch):
    from pathlib import Path
    from threading import Event

    import httpx
    import pytest

    from oram.engines.stable_audio import LocalStableAudio3Engine

    cancel = Event()
    requests = []
    files = []

    def transport(client, method, url, **kwargs):
        requests.append((method, url))
        if url.endswith("submit"):
            files.append(Path(kwargs["json"]["request"]["input_audio_path"]))
            cancel.set()
            data = {"job_id": "123"}
        elif url.endswith("cancel"):
            data = {"status": "running", "cancelled": False}
        else:
            data = {"job_id": "123", "status": "done"}
        assert files[0].exists()
        return httpx.Response(200, json=data, request=httpx.Request(method, url))

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    with pytest.raises(RuntimeError, match="discarded"):
        LocalStableAudio3Engine("http://127.0.0.1:8765").generate(GenerationRequest(
            prompt="test", source_audio=np.ones((64, 2), np.float32), cancel_event=cancel,
            parameters={"stable_audio_mode": "morph"},
        ))
    assert not files[0].exists()
    assert [url.split("/")[-1] for _, url in requests] == ["submit", "cancel", "123"]


def test_local_refuses_even_allowlisted_remote_service(tmp_path, monkeypatch):
    from oram.service.stable_audio import StableAudioRenderRequest

    service, fake = _service_with_fake_sa3(tmp_path)
    monkeypatch.setenv("ORAM_NETWORK_ALLOWLIST", "example.org")
    reply = service.stable_audio_render(StableAudioRenderRequest(
        prompt="wind", provider="local", service_url="https://example.org",
    ))
    assert reply["error"] == "invalid_request" and "loopback" in reply["message"]
    assert not fake.requests


def test_sidecar_round_trip_and_caller_owned_input(tmp_path, monkeypatch):
    import tempfile
    from threading import Event
    from urllib.parse import urlparse

    import soundfile as sf
    from fastapi import FastAPI

    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("GERMINATOR_ALLOWED_INPUT_ROOTS", tempfile.gettempdir())
    from oram.engines.stable_audio import LocalStableAudio3Engine
    from oram.service.stable_audio import StableAudioRenderRequest
    from oram_sa3_server.config import Settings
    from oram_sa3_server.job_runner import JobRunner
    from oram_sa3_server.registry import ProviderRegistry
    from oram_sa3_server.routes import _utils, files, jobs
    from oram_sa3_server.storage import StorageManager

    settings = Settings()
    storage = StorageManager(settings)
    storage.ensure_dirs()
    runner = JobRunner(settings, storage)
    for module in (files, jobs, _utils):
        monkeypatch.setattr(module, "storage", storage)
    monkeypatch.setattr(_utils, "registry", ProviderRegistry(settings, storage))
    monkeypatch.setattr(jobs, "job_runner", runner)
    app = FastAPI()
    app.include_router(jobs.router)
    app.include_router(files.router)
    service, _ = _service_with_fake_sa3(tmp_path)
    engine = LocalStableAudio3Engine("http://127.0.0.1:8765")
    monkeypatch.setattr(engine, "is_available", lambda: True)
    registry = EngineRegistry()
    registry.register(engine)
    service.router.engine_router = EngineRouter(registry)
    path = tmp_path / "source.wav"
    sf.write(path, np.full((24000, 2), 0.1, dtype=np.float32), 48000)
    submitted = []
    gate = Event()

    def transport(client, method, url, **kwargs):
        assert gate.wait(3)
        if method == "POST":
            submitted.append(url)
        return local.request(method, urlparse(url).path, json=kwargs.get("json"))

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    request = StableAudioRenderRequest(prompt="rain", duration=1, provider="local", local_provider="mock",
                                       model=engine.spec.id, mode="morph", init_audio_path=str(path))
    try:
        with TestClient(app) as local:
            reply = service.stable_audio_render(request, wait=False)
            path.unlink()
            gate.set()
            job = service.router.jobs.jobs[reply["job_id"]]
            assert job.done.wait(5)
            result = service.router.jobs.lookup(job.id)
            assert result["state"] == "placed" and result["saved"] == 1, result
            assert "mock" in result["message"] and result["provider_state"] == "done"
            assert result["sound"]["model"] == "mock-sine"
            assert len(submitted) == 1
            failed = service.stable_audio_render(request, wait=False)
            assert failed["error"] == "invalid_request" and not service.router.jobs.owners
    finally:
        runner.executor.shutdown()
        service.shutdown()


def test_python_model_receives_batch_controls_and_single_lora(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(tmp_path / "outputs"))
    from oram.service.stable_audio import StableAudioRenderRequest, engine_params, validate_controls
    from oram_sa3_server.providers.stable_audio_python_provider import StableAudioPythonProvider
    from oram_sa3_server.routes._utils import request_model_for_mode

    checkpoint = tmp_path / "style.safetensors"
    req = StableAudioRenderRequest(
        prompt="brass", mode="lora_mixer", local_provider="stable_audio_python", local_model="sm-music",
        negative_prompt="voices", steps=17, duration=2.5, cfg_scale=3, seed=47,
        chunked_decode=False, variation_count=2, lora_a_path=str(checkpoint), lora_a_strength=0.6,
    )
    validate_controls(req, "stable-audio-3-local", 120)
    payload = _build_stable_audio3_payload(
        GenerationRequest(req.prompt, duration_seconds=req.duration, parameters=engine_params(req, duration=req.duration)),
        provider_backend=req.local_provider, model=req.local_model, decoder="auto", max_duration=120,
    )
    _, body, _ = _germinator_request_from_payload(payload)
    model, _ = request_model_for_mode("text-to-audio", body)
    storage = Mock()
    storage.resolve_existing_model_file_path.return_value = checkpoint
    storage.new_job.return_value = "fixture"
    storage.reserve_paths.return_value = []
    runtime = StableAudioPythonProvider(storage)
    runtime.loaded_model_id = model.model
    runtime.model = Mock(model=SimpleNamespace(sample_rate=44100))
    monkeypatch.setitem(sys.modules, "torchaudio", SimpleNamespace())
    runtime.generate(model)
    assert model.model == "small-music"
    runtime.model.load_lora.assert_called_once_with([str(checkpoint)])
    runtime.model.set_lora_strength.assert_called_once_with(0.6, lora_index=None)
    runtime.model.generate.assert_called_once_with(
        prompt="brass", negative_prompt="voices", steps=17, duration=2.5, cfg_scale=3,
        seed=47, chunked_decode=False, batch_size=2,
    )


def test_custom_stability_request_uses_effective_controls_without_local_settings(monkeypatch):
    import io

    import httpx
    import soundfile as sf

    from oram.engines.stable_audio import StabilityStableAudio3Engine

    output = io.BytesIO()
    sf.write(output, np.full(256, 0.125, dtype=np.float32), 44100, format="WAV")
    calls = []

    def transport(client, method, url, **kwargs):
        calls.append(kwargs["data"])
        return httpx.Response(200, content=output.getvalue(), request=httpx.Request(method, url))

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    engine = StabilityStableAudio3Engine(api_key="offline", api_url="https://api.stability.ai/custom")
    result = engine.generate(GenerationRequest(
        prompt="wind", duration_seconds=3.5, parameters={
            "steps": 19, "cfg_scale": 3, "negative_prompt": "noise", "seed": 14, "variation_count": 2,
        },
    ))
    assert len(calls) == 1
    fields = calls[0]
    for key, value in {"seed": "14", "prompt": "wind", "duration": "3.5", "steps": "19", "cfg_scale": "3.0",
                       "negative_prompt": "noise", "model": "large", "variation_count": "2"}.items():
        assert fields[key] == value
    assert "chunked_decode" not in fields and "local_provider" not in fields
    assert result.metadata["effective"]["seed"] == 14


def test_float_file_edit_keeps_unselected_hot_samples(tmp_path):
    import soundfile as sf

    from oram.service.stable_audio import StableAudioRenderRequest

    service, _ = _service_with_fake_sa3(tmp_path)
    try:
        rate = service.session.sample_rate
        original = np.full((rate, 2), 0.4, "f")
        original[:rate // 4] = 1.05
        path = tmp_path / "hot.wav"
        sf.write(path, original, rate, subtype="FLOAT")
        result = service.stable_audio_render(StableAudioRenderRequest(
            prompt="glass", init_audio_path=str(path), mode="inpaint",
            model="stable-audio-3-local", inpaint_start=0.25, inpaint_end=0.75, duration=1,
        ))
        assert result["status"] == "ok", result
        samples, _ = sf.read(result["sound"]["path"], dtype="float32")
        placed = next(layer for layer in service.layers.layers if not layer.is_empty)
        for audio in [samples, placed.buffer]:
            np.testing.assert_array_equal(audio[:rate // 4], original[:rate // 4])
            np.testing.assert_array_equal(audio[-rate // 4:], original[-rate // 4:])
    finally:
        service.shutdown()
