"""Stable Audio adapters for Stability, ORAM's local sidecar and fal.ai."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import numpy as np

from oram.engines.adapter import EngineSpec, GenerationRequest, GenerationResult
from oram.engines.audio_output import (
    MAX_RESPONSE_BYTES,
    bounded_request,
    decode_audio_base64,
    decode_audio_bytes,
    decode_audio_file,
)
from oram.engines.capabilities import AudioCapability, EngineMode, EngineProvider
from oram_security.network import is_url_allowed
from oram_security.redaction import redact_text

log = logging.getLogger(__name__)


SA3_MODES = frozenset({
    "generate",
    "morph",
    "continue",
    "inpaint",
    "latent",
    "lora_mixer",
})

LOCAL_STABLE_AUDIO_INPUT_SAMPLE_RATE = 44100

SA3_MODE_ALIASES = {
    "audio_to_audio": "morph",
    "audio-to-audio": "morph",
    "transform": "morph",
    "replace": "inpaint",
    "continuation": "continue",
    "extend": "continue",
    "lora": "lora_mixer",
    "loramixer": "lora_mixer",
}


def _stable_audio3_capabilities() -> list[AudioCapability]:
    return [
        AudioCapability.TEXT_TO_SOUND_EFFECT,
        AudioCapability.TEXT_TO_MUSIC,
        AudioCapability.AUDIO_TO_AUDIO,
        AudioCapability.AUDIO_INPAINTING,
        AudioCapability.AUDIO_CONTINUATION,
    ]


class StabilityStableAudioEngine:
    """Generate audio through the direct Stability AI Stable Audio API."""

    # NOTE: The YAML catalog (engines.yaml) uses "stable-audio-25-fal" for the
    # fal variant. This direct-API engine doesn't yet have a YAML entry;
    # the ID below is planned to be added in a future catalog update.
    spec = EngineSpec(
        id="stability-stable-audio-25",
        provider=EngineProvider.STABILITY,
        label="Stable Audio 2.5",
        mode=EngineMode.CLOUD,
        capabilities=[
            AudioCapability.TEXT_TO_MUSIC,
            AudioCapability.TEXT_TO_SOUND_EFFECT,
        ],
        requires_api_key=True,
        supports_streaming=False,
        supports_seed=True,
        supports_audio_input=False,
        max_duration_seconds=190.0,
        cost_per_second=0.0,
        latency_profile="slow",
    )

    API_URL = "https://api.stability.ai/v2beta/audio/stable-audio-2/text-to-audio"

    def __init__(self, api_key: str = "", model: str = "stable-audio-2.5"):
        self._api_key = api_key or os.environ.get("STABILITY_API_KEY", "")
        self._model = model

    def is_available(self) -> bool:
        return bool(self._api_key)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate a WAV file from text through Stability's multipart API."""
        import httpx

        if not is_url_allowed(self.API_URL):
            host = urlparse(self.API_URL).hostname or "unknown"
            raise RuntimeError(f"Stable Audio host is not in ORAM_NETWORK_ALLOWLIST: {host}")

        duration = min(max(float(request.duration_seconds), 1.0), self.spec.max_duration_seconds)
        model = request.model_id or request.parameters.get("model", self._model)
        if model not in {"stable-audio-2", "stable-audio-2.5"}:
            raise ValueError("unsupported Stable Audio 2 model")
        legacy = model == "stable-audio-2"
        steps = int(request.parameters.get("steps", 50 if legacy else 8))
        cfg_scale = float(request.guidance_scale if request.guidance_scale is not None
                          else request.parameters.get("cfg_scale", 7.0 if legacy else 1.0))
        if not (30 <= steps <= 100 if legacy else 4 <= steps <= 8) or not 1 <= cfg_scale <= 25:
            raise ValueError(f"unsupported steps or CFG scale for {model}")
        if request.negative_prompt or request.parameters.get("negative_prompt"):
            raise ValueError("Stability does not support negative prompts")

        data: dict[str, str] = {
            "prompt": request.prompt,
            "duration": str(round(duration, 3)),
            "steps": str(steps),
            "cfg_scale": str(cfg_scale),
            "model": str(model),
            "output_format": "wav",
        }
        if request.seed is not None and request.seed >= 0:
            data["seed"] = str(request.seed)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "audio/*",
        }

        try:
            with httpx.Client(timeout=240.0) as client:
                # A data dict alone would be application/x-www-form-urlencoded.
                response = bounded_request(client, "POST",
                    self.API_URL,
                    headers=headers,
                    files={key: (None, value) for key, value in data.items()},
                )
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = redact_text(exc.response.text[:300])
            log.error("Stability API error: %s %s", exc.response.status_code, body)
            raise RuntimeError(f"Stable Audio generation failed: {exc.response.status_code}") from exc
        except Exception as exc:
            log.error("Stability request failed: %s", redact_text(exc))
            raise RuntimeError(f"Stable Audio generation failed: {redact_text(exc)}") from exc

        audio, sample_rate = self._parse_response(response)
        effective = {
            "duration": duration, "steps": steps, "cfg_scale": cfg_scale,
            "seed": _response_seed(response, request.seed), "model": model, "output_format": "wav",
        }

        return GenerationResult(
            audio=audio,
            sample_rate=sample_rate,
            engine_id=self.spec.id,
            provider=self.spec.provider.value,
            prompt_used=request.prompt,
            duration_seconds=len(audio) / sample_rate if sample_rate > 0 else 0,
            parameters=effective,
            metadata={
                "model": model,
                "effective": dict(effective),
                "mode": "text_to_audio",
                "api": "stability",
                "endpoint": "/v2beta/audio/stable-audio-2/text-to-audio",
            },
        )

    def _parse_response(self, response) -> tuple[np.ndarray, int]:
        return _parse_audio_response(response, allow_local_paths=False)


_STABILITY_AUDIO = "https://api.stability.ai/v2beta/audio"
_STABILITY_OPERATIONS = {
    "generate": "text-to-audio",
    "morph": "audio-to-audio",
    "inpaint": "inpaint",
    "continue": "inpaint",
}


def uses_stability_api(api_url=""):
    url = (api_url or os.environ.get("ORAM_STABLE_AUDIO_API_URL", "")).rstrip("/")
    return not url or url == StabilityStableAudio3Engine.DEFAULT_API_URL


def _response_seed(response, fallback):
    value = response.headers.get("seed", "")
    return int(value) if re.fullmatch(r"[0-9]{1,10}", value) else fallback


def _stability_form(payload, request):
    """Build exactly one paid request using Stability's mode-specific contract."""
    mode = payload["mode"]
    if mode not in _STABILITY_OPERATIONS or payload["model"] not in {"large", "stable-audio-3"}:
        raise ValueError("unsupported Stability model or mode")
    if payload["variation_count"] != 1 or payload["lora_stack"] or payload["negative_prompt"]:
        raise ValueError("Stability supports one variation without local LoRAs or negative prompts")
    if not (1 <= payload["duration"] <= 380 and 4 <= payload["steps"] <= 8 and 1 <= payload["cfg_scale"] <= 25):
        raise ValueError("Stability requires 1–380 seconds, 4–8 steps and CFG scale 1–25")
    if not 0 <= payload["seed"] <= 4294967294 or not 1 <= len(payload["prompt"]) <= 10000:
        raise ValueError("invalid Stability prompt or seed")
    # Stability interprets zero as random. Resolve it here for reproducible provenance.
    if payload["seed"] == 0:
        payload["seed"] = 1 + secrets.randbelow(2**31 - 1)
    payload["model"] = "stable-audio-3"
    payload.pop("decoder", None)
    fields = {k: str(payload[k]) for k in ("model", "prompt", "duration", "steps", "cfg_scale", "seed")}
    fields["output_format"] = "wav"
    url = f"{StabilityStableAudio3Engine.DEFAULT_API_URL}/{_STABILITY_OPERATIONS[mode]}"
    if mode == "generate":
        if request.source_audio is not None or payload.get("init_audio_path"):
            raise ValueError("text generation does not accept source audio")
        # httpx needs at least one files entry to force multipart encoding.
        return url, {}, {k: (None, value) for k, value in fields.items()}

    audio, rate = request.source_audio, request.source_sample_rate
    if audio is None:
        audio, rate = decode_audio_file(payload["init_audio_path"])
    length = len(audio) / rate
    if not 6 <= length <= 380:
        raise ValueError("Stability edit sources must be 6–380 seconds long")
    if mode == "morph":
        if not 0 <= payload["init_noise_level"] <= 1:
            raise ValueError("Stability morph strength must be between 0 and 1")
        fields["strength"] = str(payload["init_noise_level"])
    elif mode == "continue":
        if payload["duration"] <= length:
            raise ValueError("continuation must extend the source")
        fields.update(mask_start=str(length), mask_end=fields["duration"])
    else:
        if len(payload["inpaint_ranges"]) != 1:
            raise ValueError("Stability supports one inpaint range per render")
        region = payload["inpaint_ranges"][0]
        if region["end"] > min(length, payload["duration"]):
            raise ValueError("inpaint range outside the source")
        fields.update(mask_start=str(region["start"]), mask_end=str(region["end"]))
    # One stereo PCM16 WAV at model rate is under 64 MiB even at 380 s.
    from oram.audio.resample import ensure_stereo_float32

    rate = int(rate)
    audio = ensure_stereo_float32(audio, rate, 44100, normalize_peak=False)
    if not np.isfinite(audio).all():
        raise ValueError("invalid Stability input samples")
    peak = np.max(np.abs(audio))
    if peak > 1:
        audio = audio / peak
    # All fields must precede the one audio part, so pass them in data.
    return url, fields, {"audio": ("source.wav", _audio_wav_bytes(audio, 44100), "audio/wav")}


_STABILITY_POLL_BACKOFF = (1.5, 2.0, 3.0, 5.0)
_LOCAL_POLL_BACKOFF = (0.1, 0.2, 0.35, 0.5)
_LOCAL_CANCEL_GRACE_SECONDS = 2.0


def _poll_stability_result(client, response, headers, request):
    generation_id = response.json().get("id")
    if not isinstance(generation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{64}", generation_id):
        raise RuntimeError("invalid Stability generation ID")
    url = f"{_STABILITY_AUDIO}/results/{generation_id}"
    deadline = time.monotonic() + 1800
    if request.on_progress:
        request.on_progress(generation_id, "running")
    attempt = 0
    while time.monotonic() < deadline:
        if request.cancel_event and request.cancel_event.is_set():
            raise RuntimeError("cancelled while waiting for Stability")
        result = bounded_request(client, "GET", url, headers=headers, timeout=60.0)
        result.raise_for_status()
        if result.status_code == 200:
            if request.on_progress:
                request.on_progress(generation_id, "done")
            return result
        if result.status_code != 202:
            raise RuntimeError("unexpected Stability result status")
        delay = _STABILITY_POLL_BACKOFF[min(attempt, len(_STABILITY_POLL_BACKOFF) - 1)]
        attempt += 1
        if request.cancel_event:
            request.cancel_event.wait(delay)
        else:
            time.sleep(delay)
    raise TimeoutError("Stability generation exceeded its deadline")


class StabilityStableAudio3Engine:
    """Stability's asynchronous API, or a configured custom render endpoint."""

    DEFAULT_API_URL = f"{_STABILITY_AUDIO}/stable-audio"

    spec = EngineSpec(
        id="stability-stable-audio-3",
        provider=EngineProvider.STABILITY,
        label="Stable Audio 3 Large",
        mode=EngineMode.CLOUD,
        capabilities=_stable_audio3_capabilities(),
        requires_api_key=True,
        supports_streaming=False,
        supports_seed=True,
        supports_audio_input=True,
        max_duration_seconds=380.0,
        cost_per_second=0.0,
        latency_profile="slow",
    )

    def __init__(self, api_key: str = "", api_url: str = "", model: str = "large"):
        self._api_key = api_key or os.environ.get("STABILITY_API_KEY", "")
        self._api_url = (
            api_url
            or os.environ.get("ORAM_STABLE_AUDIO_API_URL", "")
            or self.DEFAULT_API_URL
        ).rstrip("/")
        self._model = model

    def is_available(self) -> bool:
        return bool(self._api_key)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        import httpx

        if not is_url_allowed(self._api_url):
            host = urlparse(self._api_url).hostname or "unknown"
            raise RuntimeError(f"Stable Audio host is not in ORAM_NETWORK_ALLOWLIST: {host}")

        payload = _build_stable_audio3_payload(
            request,
            provider_backend="stability_api",
            model=request.model_id or str(request.parameters.get("model", self._model)),
            decoder="same-l" if request.parameters.get("decoder", "auto") == "auto" else request.parameters["decoder"],
            max_duration=self.spec.max_duration_seconds,
        )
        payload.pop("chunked_decode", None)
        official = uses_stability_api(self._api_url)
        if official:
            endpoint, data, files = _stability_form(payload, request)
        else:
            endpoint = self._api_url
            data = _multipart_data(payload)
            files = _multipart_audio_files(request)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "audio/*" if official else "audio/*, application/json",
        }

        try:
            with httpx.Client(timeout=360.0) as client:
                if request.cancel_event and request.cancel_event.is_set():
                    raise RuntimeError("cancelled before Stability submission")
                response = bounded_request(client, "POST",
                    endpoint,
                    headers=headers,
                    data=data,
                    files=files or None,
                )
                response.raise_for_status()
                if official and response.status_code == 202:
                    response = _poll_stability_result(client, response, headers, request)
        except httpx.HTTPStatusError as exc:
            body = redact_text(exc.response.text[:300])
            log.error("Stable Audio 3 API error: %s %s", exc.response.status_code, body)
            raise RuntimeError(f"Stable Audio 3 generation failed: {exc.response.status_code}") from exc
        except Exception as exc:
            log.error("Stable Audio 3 request failed: %s", redact_text(exc))
            raise RuntimeError(f"Stable Audio 3 generation failed: {redact_text(exc)}") from exc

        clips, details = _parse_render_batch(response, allow_local_paths=False, requested=payload["variation_count"])
        audio, sample_rate = clips[0]
        result = _stable_audio3_result(
            request=request,
            spec=self.spec,
            audio=audio,
            sample_rate=sample_rate,
            payload=payload,
            endpoint=urlparse(endpoint).path,
        )
        result.variations = clips[1:]
        result.provider = str(details.get("provider") or result.provider)
        _record_effective_settings(result, payload, details)
        if official:
            effective = result.metadata["effective"]
            effective.pop("negative_prompt", None)
            effective.pop("variation_count", None)
            if not effective.get("inpaint_ranges"):
                effective.pop("inpaint_ranges", None)
            effective["output_format"] = "wav"
            effective["seed"] = result.parameters["seed"] = _response_seed(response, effective["seed"])
        return result


class LocalStableAudio3Engine:
    """Stable Audio 3 local-service adapter.

    This talks to an ORAM-compatible sidecar service such as an MLX wrapper,
    Python/CUDA service, or Max/Ableton helper. Rendering remains outside the
    realtime audio thread; ORAM receives a WAV/JSON response and stores the
    returned clip in the library.
    """

    spec = EngineSpec(
        id="stable-audio-3-local",
        provider=EngineProvider.LOCAL,
        label="Stable Audio 3 Local Service",
        mode=EngineMode.LOCAL,
        capabilities=[*_stable_audio3_capabilities(), AudioCapability.LORA_MIXING],
        requires_api_key=False,
        supports_streaming=False,
        supports_seed=True,
        supports_audio_input=True,
        max_duration_seconds=380.0,
        cost_per_second=0.0,
        latency_profile="slow",
    )

    def __init__(
        self,
        base_url: str = "",
        *,
        provider_backend: str = "stable_audio_mlx",
        model: str = "medium-mlx",
        decoder: str = "same-s",
    ):
        self._base_url = (base_url or os.environ.get("ORAM_STABLE_AUDIO_SERVICE_URL", "")).rstrip("/")
        env_provider = (
            os.environ.get("ORAM_STABLE_AUDIO_LOCAL_PROVIDER", "").strip()
            or os.environ.get("ORAM_SA3_PROVIDER", "").strip()
        )
        self._provider_backend = _normalize_local_provider(env_provider or provider_backend)
        self._model = os.environ.get("ORAM_STABLE_AUDIO_LOCAL_MODEL", "").strip() or model
        self._decoder = os.environ.get("ORAM_STABLE_AUDIO_DECODER", "").strip() or decoder
        self._healthy: bool | None = None
        self._last_health_check = 0.0
        self._client = None
        self._client_lock = threading.Lock()

    def _get_client(self):
        import httpx

        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(timeout=30.0)
            return self._client

    def close(self) -> None:
        with self._client_lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def is_available(self) -> bool:
        if self._base_url == "embedded":
            from oram.engines.sa3_launcher import embedded_runtime_available
            return embedded_runtime_available()
        if not self._base_url:
            return False

        now = time.monotonic()
        if self._healthy is not None and (now - self._last_health_check) < 30.0:
            return self._healthy

        try:
            if not _loopback_service_url(self._base_url):
                raise RuntimeError("local Stable Audio service URL is not allowed")

            client = self._get_client()
            response = bounded_request(client, "GET", f"{self._base_url}/health", allow_local=True, timeout=0.75)
            self._healthy = 200 <= response.status_code < 300
        except Exception:
            self._healthy = False

        self._last_health_check = now
        return self._healthy

    def generate(self, request: GenerationRequest) -> GenerationResult:
        import httpx

        base_url = str(request.parameters.get("service_url") or self._base_url).rstrip("/")
        if base_url == "embedded":
            from oram.engines.sa3_launcher import SETUP_HINT, embedded_runtime_available, start_sa3_server

            if not embedded_runtime_available():
                raise RuntimeError(f"local Stable Audio 3 is not installed: {SETUP_HINT}")
            base_url = start_sa3_server(decoder=self._decoder)
            if not base_url:
                raise RuntimeError("local Stable Audio 3 server did not start; see the daemon log")
        if not base_url:
            raise RuntimeError("ORAM_STABLE_AUDIO_SERVICE_URL is not configured")
        if not _loopback_service_url(base_url):
            host = urlparse(base_url).hostname or "unknown"
            raise RuntimeError(f"Stable Audio local service host is not allowed: {host}")

        requested_provider = (
            request.parameters.get("local_provider")
            or request.parameters.get("provider_backend")
            or request.parameters.get("backend")
            or ""
        )
        if str(requested_provider).strip().lower() in {"", "auto"}:
            requested_provider = self._provider_backend
        provider_backend = _normalize_local_provider(str(requested_provider))
        if provider_backend not in {"mock", "stable_audio_mlx", "stable_audio_python"}:
            raise ValueError("unsupported local provider")
        requested_model = ""
        for candidate in (
            request.parameters.get("local_model"),
            request.parameters.get("sa3_model"),
            request.model_id,
            request.parameters.get("model"),
        ):
            value = str(candidate or "").strip()
            if value and value.lower() not in {"auto", self.spec.id}:
                requested_model = value
                break
        model = _normalize_local_model(requested_model or self._model, provider_backend)
        payload = _build_stable_audio3_payload(
            request,
            provider_backend=provider_backend,
            model=model,
            decoder="auto",
            max_duration=self.spec.max_duration_seconds,
        )
        client = self._get_client()
        try:
            response = _post_local_mode_render(client, base_url, payload, request)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = redact_text(exc.response.text[:300])
            log.error("Stable Audio local service error: %s %s", exc.response.status_code, body)
            raise RuntimeError(f"Stable Audio local generation failed: {exc.response.status_code}") from exc
        except Exception as exc:
            log.error("Stable Audio local request failed: %s", redact_text(exc))
            raise RuntimeError(f"Stable Audio local generation failed: {redact_text(exc)}") from exc

        clips, details = _parse_render_batch(
            response,
            allow_local_paths=True,
            base_url=base_url,
            requested=payload["variation_count"],
            client=client,
        )
        if details.get("ephemeral") is True and details.get("job_id"):
            try:
                bounded_request(
                    client,
                    "DELETE",
                    f"{base_url}/jobs/{details['job_id']}/artifacts",
                    allow_local=True,
                    timeout=5.0,
                )
            except Exception:
                log.debug("could not clean up ephemeral sidecar artifacts for %s", details.get("job_id"))
        audio, sample_rate = clips[0]
        result = _stable_audio3_result(
            request=request,
            spec=self.spec,
            audio=audio,
            sample_rate=sample_rate,
            payload=payload,
            endpoint=f"{base_url}/render",
        )
        result.variations = clips[1:]
        result.provider = str(details.get("provider") or result.provider)
        _record_effective_settings(result, payload, details)
        return result


class FalStableAudioEngine:
    """generates audio using Stable Audio via fal.ai.

    requires FAL_KEY environment variable or api_key parameter.
    uses the fal-ai/stable-audio endpoint.
    """

    spec = EngineSpec(
        id="stable-audio-25",
        provider=EngineProvider.FAL,
        label="Stable Audio 2.5 via fal",
        mode=EngineMode.CLOUD,
        capabilities=[
            AudioCapability.TEXT_TO_MUSIC,
            AudioCapability.TEXT_TO_SOUND_EFFECT,
            AudioCapability.AUDIO_TO_AUDIO,
        ],
        requires_api_key=True,
        supports_streaming=False,
        supports_seed=True,
        supports_audio_input=True,
        max_duration_seconds=47.0,
        cost_per_second=5.0,
        latency_profile="medium",
    )

    # fal endpoint for Stable Audio
    FAL_ENDPOINT = "fal-ai/stable-audio"

    def __init__(self, api_key: str = ""):
        self._api_key = api_key or os.environ.get("FAL_KEY", "")

    def is_available(self) -> bool:
        return bool(self._api_key)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """generate audio via fal.ai Stable Audio endpoint.

        supports text-to-audio and audio-conditioned generation.
        """
        import httpx

        # build fal request payload
        payload: dict = {
            "prompt": request.prompt,
            "seconds_total": min(request.duration_seconds, self.spec.max_duration_seconds),
            "steps": request.parameters.get("steps", 100),
        }

        # seed for reproducibility
        if request.seed is not None:
            payload["seed"] = request.seed

        # negative prompt
        if request.negative_prompt:
            payload["negative_prompt"] = request.negative_prompt

        # guidance scale
        if request.guidance_scale is not None:
            payload["cfg_scale"] = request.guidance_scale
        else:
            payload["cfg_scale"] = request.parameters.get("cfg_scale", 7.0)

        # audio-to-audio: encode source audio as base64 WAV
        if request.source_audio is not None:
            payload["audio_url"] = self._encode_source_audio(
                request.source_audio, request.source_sample_rate
            )
            # strength controls how much the source influences output
            payload["strength"] = request.parameters.get("strength", 0.7)

        # call fal.ai
        headers = {
            "Authorization": f"Key {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=120.0) as client:
                response = bounded_request(
                    client, "POST", f"https://fal.run/{self.FAL_ENDPOINT}",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as e:
            log.error("fal API error: %s %s", e.response.status_code, redact_text(e.response.text[:200]))
            raise RuntimeError(f"Stable Audio generation failed: {e.response.status_code}") from e
        except Exception as e:
            log.error("fal request failed: %s", redact_text(e))
            raise RuntimeError(f"Stable Audio generation failed: {redact_text(e)}") from e

        # parse response — fal returns audio_file with url
        audio_file = data.get("audio_file", {})
        audio_url = audio_file.get("url", "")

        if not audio_url:
            raise RuntimeError("Stable Audio returned no audio URL")

        # download the generated audio
        audio, sample_rate = _download_audio(audio_url)

        return GenerationResult(
            audio=audio,
            sample_rate=sample_rate,
            engine_id=self.spec.id,
            provider=self.spec.provider.value,
            prompt_used=request.prompt,
            duration_seconds=len(audio) / sample_rate if sample_rate > 0 else 0,
            cost_credits=payload["seconds_total"] * self.spec.cost_per_second,
            cost_currency="fal_credits",
            parameters={
                "steps": payload.get("steps"),
                "cfg_scale": payload.get("cfg_scale"),
                "seed": payload.get("seed"),
            },
            metadata={
                "mode": "audio_to_audio" if request.source_audio is not None else "text_to_audio",
                "fal_endpoint": self.FAL_ENDPOINT,
                "negative_prompt": request.negative_prompt or "",
            },
        )

    _MAX_AUDIO_INPUT_BYTES = 10 * 1024 * 1024  # 10 MB

    def _encode_source_audio(self, audio: np.ndarray, sample_rate: int) -> str:
        """encode source audio as a data URI for fal.ai audio input, preserving stereo."""
        import base64

        import soundfile as sf

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] > 2:
            arr = arr[:, :2]
        if arr.size:
            peak = float(np.max(np.abs(arr)))
            if peak > 1.0:
                arr = arr / peak

        buf = BytesIO()
        sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
        wav_size = buf.tell()

        if wav_size > self._MAX_AUDIO_INPUT_BYTES:
            max_samples = max(
                1,
                int((self._MAX_AUDIO_INPUT_BYTES / wav_size) * len(arr)),
            )
            log.warning(
                "Source audio WAV is %d bytes (> %d MB limit); truncating to %d frames",
                wav_size,
                self._MAX_AUDIO_INPUT_BYTES // (1024 * 1024),
                max_samples,
            )
            arr = arr[:max_samples]
            buf = BytesIO()
            sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")

        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("ascii")
        return f"data:audio/wav;base64,{b64}"


def _normalize_local_provider(value: str) -> str:
    provider = str(value or "stable_audio_mlx").strip().lower().replace("-", "_")
    aliases = {
        "local": "stable_audio_mlx",
        "local_mlx": "stable_audio_mlx",
        "mlx": "stable_audio_mlx",
        "stable_audio3_mlx": "stable_audio_mlx",
        "local_python": "stable_audio_python",
        "python": "stable_audio_python",
        "cuda": "stable_audio_python",
    }
    return aliases.get(provider, provider)


def _normalize_local_model(model: str, provider: str) -> str:
    value = str(model or "").strip()
    if provider == "mock":
        return "mock-silence" if value == "mock-silence" else "mock-sine"
    if not value:
        return "medium-mlx" if provider == "stable_audio_mlx" else "medium"
    if provider == "stable_audio_mlx":
        return {
            "small-music": "sm-music",
            "small-sfx": "sm-sfx",
            "small_music": "sm-music",
            "small_sfx": "sm-sfx",
            "medium_mlx": "medium-mlx",
        }.get(value, value)
    if provider == "stable_audio_python":
        return {
            "sm-music": "small-music",
            "sm-sfx": "small-sfx",
            "small_music": "small-music",
            "small_sfx": "small-sfx",
            "medium-mlx": "medium",
            "medium_mlx": "medium",
        }.get(value, value)
    return value


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _normalize_sa3_mode(value: Any, *, has_source: bool = False) -> str:
    mode = str(value or ("morph" if has_source else "generate")).strip().lower().replace("-", "_")
    mode = SA3_MODE_ALIASES.get(mode, mode)
    if mode not in SA3_MODES:
        raise ValueError(f"unsupported Stable Audio mode: {mode}")
    return mode


def _coerce_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _coerce_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _normalize_inpaint_ranges(parameters: dict[str, Any]) -> list[dict[str, float]]:
    raw = parameters.get("inpaint_ranges") or parameters.get("inpaint_range") or []
    ranges: list[dict[str, float]] = []
    if isinstance(raw, dict):
        raw = [raw]
    if isinstance(raw, str) and raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) == 2:
            raw = [{"start": float(parts[0]), "end": float(parts[1])}]
        else:
            raw = []

    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, dict):
                start = item.get("start", item.get("start_seconds"))
                end = item.get("end", item.get("end_seconds"))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                start, end = item[0], item[1]
            else:
                continue
            if start is None or end is None:
                continue
            start_f = float(start)
            end_f = float(end)
            ranges.append({"start": start_f, "end": end_f})

    def boundary(name):
        for key in (f"inpaint_{name}", f"inpaint_{name}_seconds", f"inpaint_mask_{name}_seconds"):
            value = _coerce_optional_float(parameters.get(key))
            if value is not None:
                return value
        return None

    start, end = boundary("start"), boundary("end")
    if (start is None) != (end is None):
        raise ValueError("inpaint range requires both start and end")
    if start is not None and end is not None:
        ranges.append({"start": start, "end": end})
    if any(not 0 <= item["start"] < item["end"] or not math.isfinite(item["end"]) for item in ranges):
        raise ValueError("inpaint range requires a non-negative start and a later finite end")
    return ranges


def _normalize_lora_stack(parameters: dict[str, Any]) -> list[dict[str, Any]]:
    raw = parameters.get("lora_stack") or []
    stack: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        raw = [raw]
    if isinstance(raw, (list, tuple)):
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            path = str(item.get("path") or item.get("ckpt_path") or item.get("lora_ckpt_path") or "").strip()
            if not path:
                continue
            strength = float(item.get("strength", item.get("diffusion_strength", 1.0)))
            conditioner_strength = float(item.get("conditioner_strength", strength))
            interval = item.get("interval", item.get("lora_interval", [0.0, 1.0]))
            if isinstance(interval, str):
                parts = [p.strip() for p in interval.split(",") if p.strip()]
                interval = [float(parts[0]), float(parts[1])] if len(parts) == 2 else [0.0, 1.0]
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                interval = [0.0, 1.0]
            stack.append({
                "name": str(item.get("name") or f"lora_{index + 1}"),
                "path": path,
                "strength": strength,
                "conditioner_strength": conditioner_strength,
                "interval": [
                    max(0.0, min(float(interval[0]), 1.0)),
                    max(0.0, min(float(interval[1]), 1.0)),
                ],
                "layer_filter": str(item.get("layer_filter", "")),
            })

    interval = parameters.get("lora_interval")
    if isinstance(interval, str):
        parts = [p.strip() for p in interval.split(",") if p.strip()]
        interval = [float(parts[0]), float(parts[1])] if len(parts) == 2 else None
    if not interval:
        interval_min = parameters.get("lora_interval_min", 0.0)
        interval_max = parameters.get("lora_interval_max", 1.0)
        interval = [interval_min, interval_max]

    for suffix, label in (("a", "LoRA A"), ("b", "LoRA B")):
        path = str(
            parameters.get(f"lora_{suffix}_path")
            or parameters.get(f"lora_{suffix}_ckpt_path")
            or ""
        ).strip()
        if not path:
            continue
        strength = float(parameters.get(f"lora_{suffix}_strength", 1.0))
        stack.append({
            "name": label,
            "path": path,
            "strength": strength,
            "conditioner_strength": float(parameters.get(f"lora_{suffix}_conditioner_strength", strength)),
            "interval": [
                max(0.0, min(float(interval[0]), 1.0)),
                max(0.0, min(float(interval[1]), 1.0)),
            ] if isinstance(interval, (list, tuple)) and len(interval) == 2 else [0.0, 1.0],
            "layer_filter": str(parameters.get(f"lora_{suffix}_layer_filter", "")),
        })

    return stack


def _build_stable_audio3_payload(
    request: GenerationRequest,
    *,
    provider_backend: str,
    model: str,
    decoder: str,
    max_duration: float,
) -> dict[str, Any]:
    params = dict(request.parameters or {})
    has_source = request.source_audio is not None or bool(request.source_audio_path or params.get("init_audio_path"))
    mode = _normalize_sa3_mode(
        params.get("stable_audio_mode") or params.get("oram_mode") or params.get("mode"),
        has_source=has_source,
    )
    duration = min(max(float(request.duration_seconds), 0.5), float(max_duration))
    cfg_scale = float(
        request.guidance_scale
        if request.guidance_scale is not None
        else params.get("cfg_scale", params.get("guidance_scale", 1.0))
    )
    seed = request.seed if request.seed is not None else _coerce_optional_int(params.get("seed"))
    negative_prompt = request.negative_prompt if request.negative_prompt is not None else params.get("negative_prompt")
    init_noise_level = _coerce_optional_float(
        params.get("init_noise_level", params.get("noise_depth", params.get("morph_depth")))
    )
    inpaint_ranges = _normalize_inpaint_ranges(params)
    lora_stack = _normalize_lora_stack(params)

    if mode in {"morph", "inpaint", "continue", "latent"} and not has_source:
        raise ValueError(f"Stable Audio mode '{mode}' requires source audio")
    if mode == "inpaint" and not inpaint_ranges:
        raise ValueError("Stable Audio inpaint mode requires an inpaint range")

    source_duration = _coerce_optional_float(params.get("source_duration"))
    if request.source_audio is not None:
        if request.source_sample_rate <= 0 or not len(request.source_audio):
            raise ValueError("Stable Audio requires a non-empty source and positive sample rate")
        source_duration = len(request.source_audio) / int(request.source_sample_rate)
    if mode == "inpaint" and source_duration is not None:
        if source_duration > float(max_duration):
            raise ValueError(
                f"Stable Audio inpaint source audio is {source_duration:.1f}s, "
                f"over the {float(max_duration):.1f}s maximum duration"
            )
        duration = max(duration, source_duration)

    payload: dict[str, Any] = {
        "provider": provider_backend,
        "model": model,
        "decoder": decoder,
        "mode": mode,
        "prompt": request.prompt,
        "negative_prompt": negative_prompt or "",
        "duration": duration,
        "seconds_total": duration,
        "steps": int(params.get("steps", 8)),
        "cfg_scale": cfg_scale,
        "seed": seed if seed is not None and seed >= 0 else secrets.randbelow(2**31 - 16),
        "init_noise_level": init_noise_level if init_noise_level is not None else (0.55 if mode == "morph" else None),
        "inpaint_ranges": inpaint_ranges,
        "lora_stack": lora_stack,
        "variation_count": int(params.get("variation_count", params.get("batch_size", 1))),
        "chunked_decode": _coerce_bool(params.get("chunked_decode"), default=True),
    }

    if inpaint_ranges:
        payload["inpaint_mask_start_seconds"] = [item["start"] for item in inpaint_ranges]
        payload["inpaint_mask_end_seconds"] = [item["end"] for item in inpaint_ranges]

    source_audio_path = request.source_audio_path or params.get("init_audio_path") or params.get("source_audio_path")
    if source_audio_path:
        payload["init_audio_path"] = str(source_audio_path)
        payload["source_audio_path"] = str(source_audio_path)

    if source_duration is not None:
        payload["source_duration"] = source_duration
    if request.source_audio is not None:
        payload["source_sample_rate"] = int(request.source_sample_rate)
        # The local sidecar takes a filename. Keep the original array by
        # reference until we write it directly to the job's temporary WAV.
        if provider_backend != "stability_api":
            payload["_source_audio"] = request.source_audio

    return payload


_JOB_MODES = {"/generate": "text-to-audio", "/audio-to-audio": "audio-to-audio",
              "/inpaint": "inpainting", "/continue": "continuation"}
LOCAL_TIMEOUT = 1860.0


def _cleanup_inputs(paths):
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.debug("could not remove temporary file %s", path)


def _post_local_mode_render(client, base_url, payload, request):
    """Submit once, poll by ID and retain local inputs until the provider finishes."""
    endpoint, body, temporary_paths = _germinator_request_from_payload(payload)
    cancelled = request.cancel_event
    deadline = time.monotonic() + LOCAL_TIMEOUT
    uncertain = False
    try:
        if cancelled and cancelled.is_set():
            raise RuntimeError("cancelled before submission")
        uncertain = True
        response = bounded_request(client, "POST", f"{base_url}/jobs/submit", allow_local=True,
                                   json={"mode": _JOB_MODES[endpoint], "request": body})
        if response.status_code in (404, 405):
            # Older installations have only synchronous mode endpoints.
            if cancelled and cancelled.is_set():
                uncertain = False
                raise RuntimeError("cancelled before synchronous dispatch")
            response = bounded_request(client, "POST", f"{base_url}{endpoint}", allow_local=True,
                                       json=body, timeout=LOCAL_TIMEOUT)
            uncertain = False
            return response
        if response.status_code in (400, 401, 403, 422, 429):
            uncertain = False
        response.raise_for_status()
        job_id = response.json()["job_id"]
        if not isinstance(job_id, str) or not job_id or not job_id.replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid local job ID")
        url = f"{base_url}/jobs/{job_id}"
        cancel_sent = False
        cancel_deadline: float | None = None
        attempt = 0
        while time.monotonic() < deadline:
            if cancelled and cancelled.is_set() and not cancel_sent:
                cancel_sent = True
                cancel_resp = bounded_request(client, "POST", url + "/cancel", allow_local=True, timeout=5)
                try:
                    cancel_data = cancel_resp.json() if cancel_resp.status_code == 200 else {}
                except Exception:
                    cancel_data = {}
                if cancel_data.get("cancelled") is True or cancel_data.get("status") == "cancelled":
                    uncertain = False
                    if request.on_progress:
                        request.on_progress(job_id, "cancelled")
                    raise RuntimeError("cancelled local job")
                # Sidecar did not immediately confirm cancellation; poll briefly
                # (for terminal completion/discard) rather than waiting 30 minutes.
                cancel_deadline = time.monotonic() + _LOCAL_CANCEL_GRACE_SECONDS
            response = bounded_request(client, "GET", url, allow_local=True)
            response.raise_for_status()
            data = response.json()
            if data.get("job_id") != job_id:
                raise RuntimeError("local job identity changed")
            state = data["status"]
            if request.on_progress:
                request.on_progress(job_id, state)
            if state in ("done", "cancelled", "error"):
                uncertain = False
                if state != "done":
                    raise RuntimeError(redact_text(data.get("error") or state))
                if cancelled and cancelled.is_set():
                    raise RuntimeError("discarded completed local job")
                return response
            if state not in ("queued", "running", "pending", "in_progress"):
                raise ValueError("unknown local job status")
            if cancel_sent and cancel_deadline is not None and time.monotonic() >= cancel_deadline:
                raise RuntimeError("cancelled local job")
            delay = _LOCAL_POLL_BACKOFF[min(attempt, len(_LOCAL_POLL_BACKOFF) - 1)]
            attempt += 1
            if cancelled and not cancel_sent:
                cancelled.wait(delay)
            else:
                time.sleep(delay)
        raise TimeoutError("local render exceeded its deadline")
    finally:
        if uncertain and temporary_paths:
            # A failed connection does not establish that inference stopped.
            cleanup = threading.Timer(LOCAL_TIMEOUT, _cleanup_inputs, args=(temporary_paths,))
            cleanup.daemon = True
            cleanup.start()
        else:
            _cleanup_inputs(temporary_paths)


def _germinator_request_from_payload(payload: dict[str, Any]) -> tuple[str, dict[str, Any], list[Path]]:
    mode = str(payload.get("mode", "generate"))
    provider = _normalize_local_provider(str(payload.get("provider") or "stable_audio_mlx"))
    model = _normalize_local_model(str(payload.get("model") or ""), provider)
    temporary_paths: list[Path] = []

    body: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "prompt": payload.get("prompt", ""),
        "negative_prompt": payload.get("negative_prompt", ""),
        "duration": payload.get("duration", payload.get("seconds_total", 8.0)),
        "steps": payload.get("steps", 8),
        "cfg_scale": payload.get("cfg_scale", 1.0),
        "seed": payload.get("seed", -1),
        "batch_size": max(1, int(payload.get("variation_count", 1) or 1)),
        "chunked_decode": _coerce_bool(payload.get("chunked_decode"), default=True),
        "ephemeral": _coerce_bool(payload.get("ephemeral"), default=True),
        "lora": _germinator_lora_stack(payload.get("lora_stack", [])),
    }

    if provider != "stable_audio_python":
        body.pop("chunked_decode")
        if body["lora"] or mode == "lora_mixer":
            raise ValueError("LoRA requires the Python backend")
    if mode in {"generate", "lora_mixer"}:
        return "/generate", body, temporary_paths
    if body["batch_size"] != 1:
        raise ValueError("audio edits support one variation")

    if mode not in {"morph", "inpaint", "continue"}:
        raise ValueError(f"unsupported local render mode: {mode}")
    try:
        input_audio_path = _payload_input_audio_path(payload, temporary_paths, provider)
        body["input_audio_path"] = input_audio_path
        if mode == "morph":
            body["init_noise_level"] = payload.get("init_noise_level", 0.55)
            return "/audio-to-audio", body, temporary_paths
        if mode == "inpaint":
            body["inpaint_ranges"] = _germinator_ranges(payload.get("inpaint_ranges", []))
            return "/inpaint", body, temporary_paths
        source_duration = float(payload.get("source_duration") or _audio_file_duration(input_audio_path))
        target_duration = float(payload.get("duration", payload.get("seconds_total", source_duration)))
        if target_duration <= source_duration:
            target_duration = source_duration + max(0.5, target_duration)
        body["source_duration"] = source_duration
        body["target_duration"] = target_duration
        body["duration"] = target_duration
        return "/continue", body, temporary_paths
    except Exception:
        _cleanup_inputs(temporary_paths)
        raise


def _mlx_input_subtype() -> str:
    raw = os.environ.get("ORAM_MLX_INPUT_SUBTYPE", "").strip().upper()
    return raw if raw in {"FLOAT", "PCM_24", "PCM_16"} else "PCM_16"


def _payload_input_audio_path(payload: dict[str, Any], temporary_paths: list[Path], provider: str) -> str:
    import soundfile as sf

    # The pinned legacy MLX CLI reader only accepts 44.1 kHz PCM16 WAV, while
    # the resident MLX worker accepts FLOAT / PCM_24 / PCM_16 via soundfile.
    # Default to PCM_16 for MLX contract compatibility (opt-in FLOAT/PCM_24 via
    # ORAM_MLX_INPUT_SUBTYPE); Python always retains FLOAT.
    subtype = "FLOAT" if provider == "stable_audio_python" else _mlx_input_subtype()
    if payload.get("_source_audio") is not None:
        return str(_write_local_input(
            payload["_source_audio"], payload["source_sample_rate"], subtype, temporary_paths,
        ))
    source_audio_path = payload.get("init_audio_path") or payload.get("source_audio_path")
    if source_audio_path:
        path = Path(str(source_audio_path)).expanduser()
    else:
        encoded = payload.get("init_audio_base64") or payload.get("source_audio_base64")
        if not encoded:
            raise ValueError("local Stable Audio edit mode requires source audio")

        if isinstance(encoded, str) and encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[-1]
        audio, rate = decode_audio_base64(str(encoded))
        return str(_write_local_input(audio, rate, subtype, temporary_paths))

    info = sf.info(str(path))
    if (info.samplerate == LOCAL_STABLE_AUDIO_INPUT_SAMPLE_RATE and info.channels == 2
            and info.format == "WAV" and info.subtype == subtype):
        resolved = path.resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
        try:
            resolved.relative_to(temp_root)
            return str(resolved)
        except ValueError:
            with tempfile.NamedTemporaryFile(prefix="oram_sa3_source_", suffix=".wav", delete=False) as handle:
                staged = Path(handle.name).resolve()
                temporary_paths.append(staged)
            shutil.copyfile(resolved, staged)
            return str(staged)
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return str(_write_local_input(audio, rate, subtype, temporary_paths))


def _write_local_input(audio, rate, subtype, temporary_paths) -> Path:
    import soundfile as sf

    from oram.audio.resample import ensure_stereo_float32

    normalized = ensure_stereo_float32(
        np.asarray(audio, dtype=np.float32), rate, LOCAL_STABLE_AUDIO_INPUT_SAMPLE_RATE,
        normalize_peak=False,
    )
    if not len(normalized) or not np.isfinite(normalized).all():
        raise ValueError("invalid Stable Audio input samples")
    peak = float(np.max(np.abs(normalized)))
    if peak > 1.0:
        normalized = normalized / peak
    with tempfile.NamedTemporaryFile(prefix="oram_sa3_source_", suffix=".wav", delete=False) as handle:
        # Canonicalize /var to /private/var for the sidecar on macOS.
        path = Path(handle.name).resolve()
        temporary_paths.append(path)
    sf.write(str(path), normalized, LOCAL_STABLE_AUDIO_INPUT_SAMPLE_RATE, format="WAV", subtype=subtype)
    return path


def _germinator_ranges(raw_ranges: Any) -> list[list[float]]:
    ranges: list[list[float]] = []
    if isinstance(raw_ranges, str):
        raw_ranges = _normalize_inpaint_ranges({"inpaint_range": raw_ranges})
    if isinstance(raw_ranges, dict):
        raw_ranges = [raw_ranges]
    for item in raw_ranges or []:
        if isinstance(item, dict):
            start = item.get("start", item.get("start_seconds"))
            end = item.get("end", item.get("end_seconds"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            start, end = item[0], item[1]
        else:
            continue
        if start is None or end is None:
            continue
        ranges.append([float(start), float(end)])
    if not ranges:
        raise ValueError("local Stable Audio inpaint mode requires an inpaint range")
    return ranges


def _germinator_lora_stack(raw_stack: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_stack, (list, tuple)):
        return []
    loras = []
    for item in raw_stack:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        loras.append({
            "path": item["path"],
            "strength": item.get("strength"),
        })
    return loras


def _audio_file_duration(path: str) -> float:
    import soundfile as sf

    info = sf.info(str(Path(path).expanduser()))
    if info.samplerate <= 0:
        return 0.0
    return float(info.frames) / float(info.samplerate)


def _record_effective_settings(result, payload, details):
    effective = result.metadata["effective"]
    effective["model"] = result.metadata["model"] = details.get("model") or payload["model"]
    effective["seed"] = details.get("seed", payload["seed"])
    if payload["provider"] != "stable_audio_python":
        effective.pop("chunked_decode", None)
    if payload["provider"] != "stability_api":
        effective["decoder"] = (details.get("metrics") or {}).get("decoder", "automatic")
    if payload["lora_stack"]:
        effective["lora_stack"] = result.metadata["lora_stack"]


def _stable_audio3_result(
    *,
    request: GenerationRequest,
    spec: EngineSpec,
    audio: np.ndarray,
    sample_rate: int,
    payload: dict[str, Any],
    endpoint: str,
) -> GenerationResult:
    return GenerationResult(
        audio=audio,
        sample_rate=sample_rate,
        engine_id=spec.id,
        provider=spec.provider.value,
        prompt_used=request.prompt,
        duration_seconds=len(audio) / sample_rate if sample_rate > 0 else 0,
        parameters={
            "mode": payload.get("mode"),
            "model": payload.get("model"),
            "decoder": payload.get("decoder"),
            "duration": payload.get("duration"),
            "steps": payload.get("steps"),
            "cfg_scale": payload.get("cfg_scale"),
            "seed": payload.get("seed"),
            "init_noise_level": payload.get("init_noise_level"),
            "variation_count": payload.get("variation_count"),
        },
        metadata={
            "effective": {k: payload[k] for k in (
                "provider", "model", "mode", "duration", "steps", "cfg_scale", "seed", "negative_prompt",
                "init_noise_level", "inpaint_ranges", "variation_count", "decoder", "chunked_decode",
            ) if k in payload and payload[k] is not None},
            "mode": payload.get("mode"),
            "api": payload.get("provider"),
            "endpoint": endpoint,
            "negative_prompt": payload.get("negative_prompt", ""),
            "inpaint_ranges": payload.get("inpaint_ranges", []),
            "lora_stack": [
                {
                    "name": lora.get("name"),
                    "strength": lora.get("strength"),
                    "conditioner_strength": lora.get("conditioner_strength"),
                    "interval": lora.get("interval"),
                }
                for lora in payload.get("lora_stack", [])
            ],
        },
    )


def _audio_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    import soundfile as sf

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] > 2:
        arr = arr[:, :2]
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.column_stack([arr[:, 0], arr[:, 0]])
    buf = BytesIO()
    sf.write(buf, arr, int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _multipart_data(payload: dict[str, Any]) -> dict[str, str]:
    data: dict[str, str] = {}
    for key, value in payload.items():
        if key.endswith(("_base64", "_path")) or value is None:
            continue
        if isinstance(value, (dict, list)):
            data[key] = json.dumps(value)
        else:
            data[key] = str(value)
    return data


def _multipart_audio_files(request: GenerationRequest) -> dict[str, tuple[str, bytes, str]]:
    files: dict[str, tuple[str, bytes, str]] = {}
    if request.source_audio is not None:
        wav = _audio_wav_bytes(request.source_audio, request.source_sample_rate)
        files["init_audio"] = ("init_audio.wav", wav, "audio/wav")
        files["inpaint_audio"] = ("inpaint_audio.wav", wav, "audio/wav")
        return files

    source_audio_path = request.source_audio_path or request.parameters.get("init_audio_path")
    if source_audio_path:
        path = Path(str(source_audio_path)).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)
        content = path.read_bytes()
        files["init_audio"] = (path.name, content, "audio/wav")
        files["inpaint_audio"] = (path.name, content, "audio/wav")
    return files


def _loopback_service_url(url: str) -> bool:
    return is_url_allowed(url, allow_local=True) and urlparse(url).hostname in ("127.0.0.1", "localhost", "::1")


def _parse_render_batch(
    response,
    *,
    requested: int,
    allow_local_paths: bool,
    base_url: str = "",
    client=None,
):
    options = {"allow_local_paths": allow_local_paths, "base_url": base_url, "client": client}
    content_type = response.headers.get("content-type", "").lower()
    if "audio" in content_type or response.content.startswith(b"RIFF"):
        return [_parse_audio_response(response, **options)], {}
    if len(response.content) > MAX_RESPONSE_BYTES:
        raise ValueError("Provider response exceeds the byte limit")
    data = response.json()
    details = data if isinstance(data, dict) else {}
    limit = max(1, min(int(requested), 16))
    if details.get("audio_files"):
        clips = [_decode_result_file(ref, **options) for ref in details["audio_files"][:limit]]
    else:
        outputs = data if isinstance(data, list) else (
            details.get("variations") or details.get("outputs") or []
        )
        clips = [_parse_audio_payload(item, **options) for item in outputs[:limit]]
    return clips or [_parse_audio_payload(data, **options)], details


def _parse_audio_response(
    response,
    *,
    allow_local_paths: bool,
    base_url: str = "",
    client=None,
) -> tuple[np.ndarray, int]:
    if len(response.content) > MAX_RESPONSE_BYTES:
        raise ValueError("Provider response exceeds the byte limit")
    content_type = response.headers.get("content-type", "").lower()
    if "audio" in content_type or response.content.startswith(b"RIFF"):
        return _decode_audio_bytes(response.content)

    try:
        data = response.json()
    except Exception as exc:
        raise RuntimeError("Stable Audio returned a non-audio response") from exc

    return _parse_audio_payload(data, allow_local_paths=allow_local_paths, base_url=base_url, client=client)


def _parse_audio_payload(
    data: Any,
    *,
    allow_local_paths: bool,
    base_url: str = "",
    client=None,
    _depth: int = 0,
) -> tuple[np.ndarray, int]:
    if _depth > 16:
        raise ValueError("Provider audio payload nesting exceeds the limit")
    if isinstance(data, list) and data:
        return _parse_audio_payload(data[0], allow_local_paths=allow_local_paths, base_url=base_url, client=client, _depth=_depth + 1)
    if not isinstance(data, dict):
        raise RuntimeError("Stable Audio returned no audio")

    variations = data.get("variations") or data.get("outputs")
    if isinstance(variations, list) and variations:
        return _parse_audio_payload(variations[0], allow_local_paths=allow_local_paths, base_url=base_url, client=client, _depth=_depth + 1)

    audio_files = data.get("audio_files")
    if isinstance(audio_files, list) and audio_files:
        return _decode_result_file(audio_files[0], allow_local_paths=allow_local_paths, base_url=base_url, client=client)

    audio_b64 = data.get("audio") or data.get("audio_base64") or data.get("base64")
    if isinstance(audio_b64, str) and audio_b64:
        return decode_audio_base64(audio_b64)

    artifacts = data.get("artifacts")
    if isinstance(artifacts, list) and artifacts:
        return _parse_audio_payload(artifacts[0], allow_local_paths=allow_local_paths, base_url=base_url, client=client, _depth=_depth + 1)

    path = data.get("audio_path") or data.get("path")
    if allow_local_paths and isinstance(path, str) and path:
        return _decode_audio_file(path)

    audio_file = data.get("audio_file")
    url = data.get("url") or (audio_file.get("url") if isinstance(audio_file, dict) else None)
    if isinstance(url, str) and url:
        return _download_audio_for_response(url, allow_local=allow_local_paths, client=client)

    status = str(data.get("status", "")).lower()
    if status == "error" and data.get("error"):
        raise RuntimeError(f"Stable Audio returned error: {redact_text(data.get('error'))}")
    if status in {"queued", "pending", "started", "in_progress"}:
        job_id = data.get("job_id", "")
        suffix = f": {job_id}" if job_id else ""
        raise RuntimeError(f"Stable Audio job did not return audio yet{suffix}")

    raise RuntimeError("Stable Audio returned no audio")


def _decode_result_file(
    file_ref: Any,
    *,
    allow_local_paths: bool,
    base_url: str = "",
    client=None,
) -> tuple[np.ndarray, int]:
    if not isinstance(file_ref, str) or not file_ref:
        raise RuntimeError("Stable Audio returned an empty audio file reference")
    path = Path(file_ref).expanduser()
    if allow_local_paths and path.is_absolute() and path.exists():
        return _decode_audio_file(file_ref)
    if allow_local_paths and base_url:
        encoded = quote(file_ref, safe="/")
        return _download_audio_for_response(f"{base_url}/files/{encoded}", allow_local=True, client=client)
    if allow_local_paths:
        return _decode_audio_file(file_ref)
    raise RuntimeError("Stable Audio returned a local audio file but local paths are disabled")


def _decode_audio_file(path: str) -> tuple[np.ndarray, int]:
    return decode_audio_file(path)


def _download_audio_for_response(url: str, *, allow_local: bool, client=None) -> tuple[np.ndarray, int]:
    import httpx

    if allow_local and not _loopback_service_url(url):
        raise ValueError("Local service returned a non-local audio URL")
    if client is not None:
        response = bounded_request(client, "GET", url, allow_local=allow_local, timeout=60.0)
        response.raise_for_status()
    else:
        with httpx.Client(timeout=60.0) as temporary_client:
            response = bounded_request(temporary_client, "GET", url, allow_local=allow_local)
            response.raise_for_status()
    return _decode_audio_bytes(response.content)


def _decode_audio_bytes(content: bytes) -> tuple[np.ndarray, int]:
    return decode_audio_bytes(content)


def _download_audio(url: str) -> tuple[np.ndarray, int]:
    return _download_audio_for_response(url, allow_local=False)


# Backward-compatible name used by existing tests and imports.
StableAudioEngine = FalStableAudioEngine
