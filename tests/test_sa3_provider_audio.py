"""Exercise the pinned SA3 provider contracts without weights or network calls."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from oram.engines.adapter import GenerationRequest
from oram.engines.stable_audio import (
    _build_stable_audio3_payload,
    _cleanup_inputs,
    _germinator_request_from_payload,
    _normalize_inpaint_ranges,
)
from oram.service.stable_audio import LOCAL_ENGINE, StableAudioRenderRequest, engine_params, validate_controls
from oram_sa3_server.config import Settings
from oram_sa3_server.providers.stable_audio_mlx_provider import StableAudioMLXProvider
from oram_sa3_server.providers.stable_audio_python_provider import StableAudioPythonProvider
from oram_sa3_server.schemas import GenerateRequest, InpaintRequest
from oram_sa3_server.storage import StorageManager


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(tmp_path.resolve()))
    return StorageManager(Settings())


def test_sample_positions_survive_range_conversion():
    rate = 48000
    layer = SimpleNamespace(
        duration_seconds=48001 / rate, sample_rate=rate, inpaint_regions=[(1000, 1001)],
        looper=SimpleNamespace(enabled=True, start_offset=1000, end_offset=1001),
    )
    req = StableAudioRenderRequest(prompt="rain", mode="inpaint")
    selected = [{"start": 1000 / rate, "end": 1001 / rate}]
    for regions in ([(1000, 1001)], []):
        layer.inpaint_regions = regions
        params = engine_params(req, source_layer=layer, duration=1)
        assert params["inpaint_ranges"] == selected
        assert params["source_duration"] == layer.duration_seconds
    req = StableAudioRenderRequest(prompt="rain", mode="inpaint", inpaint_ranges=selected)
    assert engine_params(req, duration=1)["inpaint_ranges"] == selected
    assert _normalize_inpaint_ranges({"inpaint_start": 0, "inpaint_end": 1 / rate}) == [
        {"start": 0.0, "end": 1 / rate},
    ]


@pytest.mark.parametrize("provider,subtype", [("stable_audio_python", "FLOAT"), ("stable_audio_mlx", "PCM_16")])
def test_local_input_is_written_once_in_provider_format(provider, subtype):
    audio = np.full((48001, 2), 1e-6, dtype=np.float32)
    req = GenerationRequest("rain", source_audio=audio, source_sample_rate=48000, parameters={"mode": "continue"})
    payload = _build_stable_audio3_payload(
        req, provider_backend=provider, model="medium", decoder="auto", max_duration=380,
    )
    assert not any("base64" in key for key in payload)
    _, body, paths = _germinator_request_from_payload(payload)
    try:
        assert len(paths) == 1 and str(paths[0]) == body["input_audio_path"]
        assert body["source_duration"] == 48001 / 48000
        assert sf.info(paths[0]).subtype == subtype
        samples, rate = sf.read(paths[0])
        assert rate == 44100 and samples.shape == (44100, 2)
        if provider == "stable_audio_python":
            assert samples[1000, 0] == pytest.approx(1e-6, rel=0.001)
    finally:
        _cleanup_inputs(paths)


@pytest.mark.parametrize("fmt,subtype", [("WAV", "PCM_24"), ("WAV", "FLOAT"), ("FLAC", "PCM_16")])
def test_mlx_reformats_matching_rate_but_incompatible_container(tmp_path, fmt, subtype):
    source = tmp_path / f"source.{fmt.lower()}"
    sf.write(source, np.full((2048, 2), 0.3), 44100, subtype=subtype)
    original = source.read_bytes()
    _, body, paths = _germinator_request_from_payload({
        "mode": "morph", "init_audio_path": str(source), "provider": "stable_audio_mlx",
    })
    try:
        info = sf.info(body["input_audio_path"])
        assert (info.format, info.subtype) == ("WAV", "PCM_16")
        assert source not in paths
    finally:
        _cleanup_inputs(paths)
    assert source.read_bytes() == original


def test_partial_input_write_is_removed(monkeypatch):
    created = []

    def fail(path, *args, **kwargs):
        created.append(Path(path))
        raise OSError("disk full")

    monkeypatch.setattr(sf, "write", fail)
    with pytest.raises(OSError, match="disk full"):
        _germinator_request_from_payload({
            "mode": "morph", "_source_audio": np.ones((2048, 2)), "source_sample_rate": 44100,
        })
    assert created and not created[0].exists()


def test_python_batch_moves_single_clips_and_preserves_quiet_detail(store):
    provider = StableAudioPythonProvider(store)
    provider.loaded_model_id = "medium"
    provider.model = Mock(model=SimpleNamespace(sample_rate=44100))
    selected = []

    class DeviceBatch:
        ndim = 3

        def __getitem__(self, index):
            selected.append(index)
            clip = Mock()
            clip.detach.return_value.float.return_value.cpu.return_value.numpy.return_value = np.full(
                (2, 48), (index + 1) * 1e-6, dtype=np.float32,
            )
            return clip

        def detach(self):
            raise AssertionError("copied the entire batch")

    provider.model.generate.return_value = DeviceBatch()
    result = provider.generate(GenerateRequest(
        prompt="rain", provider=provider.provider_id, model="medium", duration=250, batch_size=2, seed=37,
    ))
    assert selected == [0, 1]
    options = provider.model.generate.call_args.kwargs
    assert options["sample_size"] >= 256 * 44100
    assert options["negative_prompt"] is None
    for index, path in enumerate(result.audio_files):
        output = store.resolve_existing_output_path(path)
        assert sf.info(output).subtype == "PCM_24"
        samples, rate = sf.read(output)
        assert rate == 44100
        np.testing.assert_allclose(samples, (index + 1) * 1e-6, atol=2**-23)


def test_python_inpaint_forwards_float_stereo_and_all_masks(store):
    provider = StableAudioPythonProvider(store)
    provider.loaded_model_id = "medium"
    provider.model = Mock(model=SimpleNamespace(sample_rate=44100))
    provider.model.generate.return_value = np.zeros((1, 2, 44100), np.float32)
    path = store.audio_dir / "source.wav"
    source = np.tile(np.array([0.1, -1e-7], np.float32), (44100, 1))
    sf.write(path, source, 44100, subtype="FLOAT")
    provider.inpaint(InpaintRequest(
        model="medium", provider=provider.provider_id, prompt="rain", duration=1, input_audio_path=str(path),
        inpaint_ranges=[(0, 0.25), (0.5, 0.75)],
    ))
    args = provider.model.generate.call_args.kwargs
    rate, samples = args["inpaint_audio"]
    assert rate == 44100
    np.testing.assert_array_equal(samples, source)
    assert args["inpaint_mask_start_seconds"] == [0, 0.5]
    assert args["inpaint_mask_end_seconds"] == [0.25, 0.75]
    with pytest.raises(ValueError, match="non-finite"):
        provider._select_batch(np.array([[[np.nan]]]), 0)


def test_mlx_rejects_zero_noise_before_inference():
    req = StableAudioRenderRequest(prompt="rain", mode="morph", noise_depth=0)
    with pytest.raises(ValueError, match="0.01"):
        validate_controls(req, LOCAL_ENGINE, 60)
    validate_controls(req.model_copy(update={"noise_depth": 0.01}), LOCAL_ENGINE, 60)


@pytest.mark.parametrize("ranges", [[(0.01, 0.02)], [(0.01, 0.02), (0.5, 0.75)]])
def test_mlx_keeps_unselected_samples_and_prior_edits_for_short_masks(store, monkeypatch, ranges):
    provider = StableAudioMLXProvider(store, store.settings)
    monkeypatch.setattr(provider, "is_available", lambda: True)
    source = store.audio_dir / "source.wav"
    original = np.full((44100, 2), 400, np.int16)
    sf.write(source, original, 44100)
    calls = []

    def render(command, **kwargs):
        start, end = map(float, command[command.index("--inpaint-range") + 1].split(","))
        assert round(start * 44100 / 4096) < round(end * 44100 / 4096)
        calls.append(command)
        # Simulate a codec that changes the full timeline on every pass.
        sf.write(command[command.index("--out") + 1], np.full_like(original, 600 * len(calls)), 44100)
        proc = Mock()
        proc.returncode = 0
        proc.poll.return_value = 0
        proc.communicate.return_value = ("", "")
        return proc

    monkeypatch.setattr(subprocess, "Popen", render)
    result = provider.inpaint(InpaintRequest(
        model="medium", provider=provider.provider_id, prompt="rain", duration=1, seed=17,
        input_audio_path=str(source), inpaint_ranges=ranges,
    ))
    assert result.status == "done" and len(calls) == len(ranges)
    rendered, _ = sf.read(store.resolve_existing_output_path(result.audio_files[0]), dtype="int16")
    expected = original.copy()
    expected[441:882] = 600
    if len(ranges) == 2:
        expected[22050:33075] = 1200
    np.testing.assert_array_equal(rendered, expected)
    np.testing.assert_array_equal(sf.read(source, dtype="int16")[0], original)
    assert not list((store.settings.output_root / "intermediate").glob("*"))


def test_mlx_preserves_an_edit_shorter_than_one_model_frame(store):
    provider = StableAudioMLXProvider(store, store.settings)
    source, target = store.audio_dir / "dry.wav", store.audio_dir / "edit.wav"
    sf.write(source, np.full((44100, 2), 0.125, "f"), 44100, subtype="FLOAT")
    sf.write(target, np.full((44100, 2), 0.5, "f"), 44100)
    provider._restore_context(str(source), target, (0.5, 0.5 + 1 / 96000))
    rendered, _ = sf.read(target)
    np.testing.assert_array_equal(np.flatnonzero((rendered != 0.125).any(axis=1)), [22050])
    assert (rendered[22050] == 0.5).all()


@pytest.mark.parametrize("failure", ["timeout", "missing"])
def test_mlx_failure_is_terminal_with_readable_metadata(store, monkeypatch, failure):
    provider = StableAudioMLXProvider(store, store.settings)
    monkeypatch.setattr(provider, "is_available", lambda: True)

    def fail(command, **kwargs):
        proc = Mock()
        if failure == "timeout":
            proc.poll.return_value = None
            proc.returncode = -9
            proc.communicate.side_effect = [
                subprocess.TimeoutExpired(command, 7, output=b"progress", stderr=b"error"),
                (b"progress", b"error"),
            ]
        else:
            proc.poll.return_value = 0
            proc.returncode = 0
            proc.communicate.return_value = ("", "")
        return proc

    monkeypatch.setattr(subprocess, "Popen", fail)
    result = provider.generate(GenerateRequest(model="medium", provider=provider.provider_id, prompt="test"))
    assert result.status == store.get_job(result.job_id).status == "error"
    assert not result.audio_files
    metadata = json.loads(store.resolve_existing_metadata_path(result.metadata_files[0]).read_text())
    assert metadata["status"] == "error"
    if failure == "timeout":
        assert metadata["stdout"] == "progress" and metadata["stderr"] == "error"


def test_audio_edit_cleanup_is_scoped_to_transient_uploads(store, monkeypatch):
    from oram_sa3_server.routes import _utils, inpaint

    monkeypatch.setattr(_utils, "storage", store)
    app = FastAPI()
    app.include_router(inpaint.router)
    owned = store.audio_dir / "keep.wav"
    sf.write(owned, np.zeros((512, 2)), 44100)
    with TestClient(app) as client:
        response = client.post("/inpaint", json={"input_audio_path": str(owned)})
        assert response.status_code == 422 and owned.exists()
        response = client.post("/inpaint", data={"transient_upload": "true", "inpaint_ranges": "0,8"},
                               files={"file": ("sample.wav", owned.read_bytes(), "audio/wav")})
        assert response.status_code == 422 and not list(store.scratch_dir.iterdir())
        response = client.post("/inpaint", data={"scratch_upload": "true"}, files=[
            ("file", ("first.wav", owned.read_bytes(), "audio/wav")),
            ("file", ("empty.wav", b"", "audio/wav")),
        ])
        assert response.status_code == 400 and not list(store.scratch_dir.iterdir())


@pytest.mark.parametrize("subtype", ["PCM_24", "FLOAT"])
def test_sidecar_analysis_and_time_render_keep_levels(tmp_path, subtype):
    from oram_sa3_server.routes.control import _read_pcm16_wav
    from oram_sa3_server.routes.time_render import _read_wav_payload
    from oram_sa3_server.schemas import TimeClock, TimeRenderSource

    source = tmp_path / "render.wav"
    audio = np.tile(np.array([0.25, -0.5]), (30, 1))
    sf.write(source, audio, 44100, subtype=subtype)
    samples, channels, rate, frames = _read_pcm16_wav(source)
    payload = _read_wav_payload(TimeRenderSource(id="test", audio_path=str(source)), source, TimeClock(), "test")
    assert (channels, rate, frames) == (2, 44100, 30)
    for values in (samples, payload.samples):
        np.testing.assert_allclose(np.asarray(values).reshape(-1, 2) / 32768, audio, atol=1 / 32768)


@pytest.mark.parametrize("mode,operation", [
    ("generate", "text-to-audio"), ("morph", "audio-to-audio"),
    ("inpaint", "inpaint"), ("continue", "inpaint"),
])
def test_stability_multipart_and_async_results(monkeypatch, mode, operation):
    from email.parser import BytesParser
    from email.policy import default
    from io import BytesIO

    import httpx

    from oram.engines.stable_audio import StabilityStableAudio3Engine

    monkeypatch.delenv("ORAM_STABLE_AUDIO_API_URL", raising=False)
    monkeypatch.setattr("oram.engines.stable_audio.time.sleep", lambda delay: None)
    key = "a" * 64
    calls, progress = [], []
    output = BytesIO()
    sf.write(output, np.full((64, 2), 0.5), 44100, format="WAV")

    def handle(request):
        calls.append(request.method)
        assert request.headers["authorization"] == "Bearer offline"
        assert request.headers["accept"] == "audio/*"
        if request.method == "POST":
            assert request.url.path == f"/v2beta/audio/stable-audio/{operation}"
            content_type = request.headers["content-type"]
            assert content_type.startswith("multipart/form-data")
            message = BytesParser(policy=default).parsebytes(
                f"Content-Type: {content_type}\r\n\r\n".encode() + request.read()
            )
            parts = list(message.iter_parts())
            fields = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True) for p in parts}
            assert fields.pop("model") == b"stable-audio-3"
            assert fields.pop("prompt") == b"wind"
            assert fields.pop("output_format") == b"wav"
            assert fields.pop("duration") == b"10.0"
            assert fields.pop("steps") == b"8" and fields.pop("cfg_scale") == b"1.0"
            assert fields.pop("seed") == b"42"
            if mode != "generate":
                assert list(fields)[-1] == "audio"
                assert sf.info(BytesIO(fields.pop("audio"))).frames == 6 * 44100
            if mode == "morph":
                assert fields.pop("strength") == b"0.7"
            if mode in ("continue", "inpaint"):
                assert fields.pop("mask_start") == (b"6.0" if mode == "continue" else b"0.0")
                assert fields.pop("mask_end") == (b"10.0" if mode == "continue" else b"2.0")
            assert not fields
            return httpx.Response(202, stream=httpx.ByteStream(json.dumps({"id": key}).encode()))
        assert request.url.path == f"/v2beta/audio/results/{key}"
        if len(calls) == 2:
            return httpx.Response(202, stream=httpx.ByteStream(b"{}"))
        return httpx.Response(200, headers={"content-type": "audio/wav", "seed": "43"},
                              stream=httpx.ByteStream(output.getvalue()))

    client_cls = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client_cls(transport=httpx.MockTransport(handle), **kw))
    params = {"mode": mode}
    if mode == "morph":
        params["noise_depth"] = 0.7
    if mode == "inpaint":
        params.update(inpaint_start=0, inpaint_end=2)
    result = StabilityStableAudio3Engine(api_key="offline").generate(GenerationRequest(
        "wind", duration_seconds=10, seed=42, parameters=params,
        source_audio=None if mode == "generate" else np.zeros((6 * 48000, 2), np.float32),
        source_sample_rate=48000,
        on_progress=lambda job, state: progress.append((job, state)),
    ))
    assert calls == ["POST", "GET", "GET"]
    assert progress == [(key, "running"), (key, "done")]
    assert result.metadata["effective"]["model"] == "stable-audio-3"
    assert result.metadata["effective"]["seed"] == 43
    assert not {"decoder", "chunked_decode", "variation_count", "negative_prompt"} & result.metadata["effective"].keys()
    assert result.metadata["endpoint"].endswith(operation)
    assert result.audio.shape == (64, 2)


def test_stability_declines_unsupported_controls_without_charging(monkeypatch):
    from oram.engines.stable_audio import StabilityStableAudio3Engine
    from oram.service.stable_audio import API_ENGINE, capabilities

    monkeypatch.delenv("ORAM_STABLE_AUDIO_API_URL", raising=False)
    transport = Mock()
    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    engine = StabilityStableAudio3Engine(api_key="offline")
    limits = capabilities(60)
    assert limits["stability"]["ranges"]["variation_count"] == [1, 1]
    assert limits["stable_audio_python"]["ranges"]["variation_count"] == [1, 16]
    assert limits["stable_audio_mlx"]["ranges"]["steps"] == [1, 100]
    assert capabilities(60, api_url="https://api.stability.ai/custom")["stability"]["ranges"]["steps"] == [1, 100]
    for options in ({"variation_count": 2}, {"steps": 21}, {"negative_prompt": "noise"},
                    {"cfg_scale": 0}, {"duration": 0.5}):
        with pytest.raises(ValueError):
            validate_controls(StableAudioRenderRequest(prompt="rain", **options), API_ENGINE, 60)
    with pytest.raises(ValueError, match="6–380"):
        engine.generate(GenerationRequest("wind", source_audio=np.zeros((64, 2)), parameters={"mode": "morph"}))
    transport.assert_not_called()


def test_stability_cancelled_poll_never_resubmits(monkeypatch):
    from threading import Event

    import httpx

    from oram.engines.stable_audio import StabilityStableAudio3Engine

    monkeypatch.delenv("ORAM_STABLE_AUDIO_API_URL", raising=False)
    cancelled = Event()

    def submit(client, method, url, **kwargs):
        cancelled.set()
        return httpx.Response(202, json={"id": "a" * 64}, request=httpx.Request(method, url))

    transport = Mock(side_effect=submit)
    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    with pytest.raises(RuntimeError, match="cancelled"):
        StabilityStableAudio3Engine(api_key="offline").generate(GenerationRequest("wind", cancel_event=cancelled))
    transport.assert_called_once()


@pytest.mark.parametrize("model,steps,cfg", [("stable-audio-2.5", 8, 1.0), ("stable-audio-2", 50, 7.0)])
def test_stability_legacy_model_specific_multipart_defaults(monkeypatch, model, steps, cfg):
    from io import BytesIO

    import httpx

    from oram.engines.stable_audio import StabilityStableAudioEngine

    output = BytesIO()
    sf.write(output, np.full(64, 0.5), 44100, format="WAV")

    def transport(client, method, url, **kwargs):
        assert url.endswith("/v2beta/audio/stable-audio-2/text-to-audio") and method == "POST"
        post = client.build_request(method, url, **kwargs)
        assert post.headers["content-type"].startswith("multipart/form-data")
        assert kwargs["files"] == {
            "model": (None, model), "steps": (None, str(steps)), "cfg_scale": (None, str(cfg)),
            "duration": (None, "3.0"), "output_format": (None, "wav"), "prompt": (None, "rain"),
        }
        return httpx.Response(200, headers={"seed": "125"}, content=output.getvalue(), request=post)

    monkeypatch.setattr("oram.engines.stable_audio.bounded_request", transport)
    rendered = StabilityStableAudioEngine(api_key="offline", model=model).generate(
        GenerationRequest("rain", duration_seconds=3)
    )
    assert rendered.metadata["effective"]["seed"] == 125
    assert rendered.audio.shape == (64, 2)
