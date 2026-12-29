"""oram.gateway.sfx — ElevenLabs Text-to-Sound-Effects adapter.

uses the /v1/sound-generation endpoint for SFX, foley, textures,
abstract sound objects, environmental fragments, and loopable beds.
"""

from __future__ import annotations

import numpy as np

from oram.engines.audio_output import decode_audio_bytes
from oram.gateway.base import EngineResult, GenerationFailedError
from oram.gateway.client import ElevenLabsHTTPClient
from oram_security.credentials import resolve_provider_secret

# ElevenLabs API base
API_BASE = "https://api.elevenlabs.io/v1"
MAX_SFX_DURATION_SECONDS = 22.0


class SFXAdapter:
    """generates sound effects using ElevenLabs Text-to-Sound-Effects API."""

    engine_name = "sfx"

    def __init__(self, api_key: str | None = None):
        self._api_key = (resolve_provider_secret("elevenlabs") or "") if api_key is None else api_key
        self._client: ElevenLabsHTTPClient | None = None
        self._client_format: str | None = None

    def is_available(self) -> bool:
        return bool(self._api_key)

    def _get_client(self, output_format: str | None) -> ElevenLabsHTTPClient:
        if self._client is None or self._client_format != output_format:
            if self._client is not None:
                self._client.close()
            self._client = ElevenLabsHTTPClient(
                self._api_key,
                timeout=60.0,
                output_format=output_format,
            )
            self._client_format = output_format
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def generate(self, prompt: str, params: dict | None = None) -> EngineResult:
        """generate SFX from text prompt.

        params:
            duration_seconds: float (0.5-22.0, default 4.0)
            prompt_influence: float (0.0-1.0, default 0.3)
        """
        params = params or {}
        duration = float(params.get("duration_seconds", 4.0))
        duration = max(0.5, min(MAX_SFX_DURATION_SECONDS, duration))
        prompt_influence = params.get("prompt_influence", 0.3)

        body = {
            "text": prompt,
            "duration_seconds": duration,
            "prompt_influence": prompt_influence,
        }

        client = self._get_client(params.get("output_format"))
        response = client.post_json("/sound-generation", body)

        # decode audio from response bytes (handles WAV 8/16/24/32-bit, MP3, FLAC, OGG)
        audio, sample_rate = self._decode_audio(response.content)

        return EngineResult(
            audio=audio,
            sample_rate=sample_rate,
            engine="sfx",
            prompt_used=prompt,
            parameters=body,
            cost_credits=client.parse_cost_header(response) or self._estimate_cost(duration),
        )

    def _decode_audio(self, data: bytes) -> tuple[np.ndarray, int]:
        """decode audio bytes to stereo float32 numpy array."""
        try:
            return decode_audio_bytes(data)
        except ValueError as exc:
            raise GenerationFailedError(
                prompt="[sfx decode]",
                status=0,
                body=f"failed to decode {len(data)} bytes of audio: {exc}",
            ) from exc

    def _estimate_cost(self, duration: float) -> float:
        """rough cost estimate in credits."""
        # ElevenLabs charges ~40 credits per second for specified duration
        return round(duration * 40, 1)
