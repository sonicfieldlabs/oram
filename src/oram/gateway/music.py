"""oram.gateway.music — ElevenLabs Music generation adapter.

uses the music generation endpoint for longer beds, harmonic derivations,
ambient layers, and instrumental expansions.
"""

from __future__ import annotations

import numpy as np

from oram.engines.audio_output import decode_audio_bytes
from oram.gateway.base import EngineResult, GenerationFailedError
from oram.gateway.client import ElevenLabsHTTPClient
from oram_security.credentials import resolve_provider_secret

API_BASE = "https://api.elevenlabs.io/v1"


class MusicAdapter:
    """generates music using ElevenLabs Music API."""

    engine_name = "music"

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
                timeout=120.0,
                output_format=output_format,
            )
            self._client_format = output_format
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def generate(self, prompt: str, params: dict | None = None) -> EngineResult:
        """generate music from text prompt or composition plan.

        params:
            duration_seconds: float (3-600, default 30)
            force_instrumental: bool (default True)
            model_id: str (default: music_v1)
        """
        params = params or {}
        duration_ms = int(params.get("duration_seconds", 30.0) * 1000)
        duration_ms = max(3000, min(600000, duration_ms))

        body = {
            "prompt": prompt,
            "music_length_ms": duration_ms,
            "model_id": params.get("model_id", "music_v1"),
            "force_instrumental": params.get("force_instrumental", True),
        }

        client = self._get_client(params.get("output_format"))
        response = client.post_json("/music", body)

        audio, sample_rate = self._decode_audio(response.content)
        decoded_duration = len(audio) / sample_rate if sample_rate > 0 else 0.0

        return EngineResult(
            audio=audio,
            sample_rate=sample_rate,
            engine="music",
            prompt_used=prompt,
            parameters=body,
            duration_seconds=decoded_duration,
            cost_credits=client.parse_cost_header(response) or self._estimate_cost(decoded_duration or duration_ms / 1000.0),
        )

    def _decode_audio(self, data: bytes) -> tuple[np.ndarray, int]:
        """decode audio bytes to stereo float32 numpy array."""
        try:
            return decode_audio_bytes(data)
        except ValueError as exc:
            raise GenerationFailedError(
                prompt="[music decode]",
                status=0,
                body=f"failed to decode {len(data)} bytes of audio: {exc}",
            ) from exc

    def _estimate_cost(self, duration: float) -> float:
        """rough cost estimate in credits."""
        return round(duration * 50, 1)
