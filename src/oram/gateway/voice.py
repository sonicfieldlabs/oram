"""oram.gateway.voice — ElevenLabs Voice adapters.

supports:
- Text-to-Speech (TTS): text → speech
- Speech-to-Speech (Voice Changer): audio → audio with different voice
"""

from __future__ import annotations

import numpy as np

from oram.engines.audio_output import decode_audio_bytes
from oram.gateway.base import EngineResult, GenerationFailedError
from oram.gateway.client import ElevenLabsHTTPClient, encode_pcm16_wav_bytes
from oram_security.credentials import resolve_provider_secret

API_BASE = "https://api.elevenlabs.io/v1"


class VoiceAdapter:
    """generates voice audio using ElevenLabs TTS or Voice Changer."""

    engine_name = "voice"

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
        """generate voice audio from text.

        params:
            voice_id: str (default: premade voice)
            model_id: str (default: eleven_flash_v2_5)
            stability: float (0.0-1.0, default 0.5)
            similarity_boost: float (0.0-1.0, default 0.75)
            style: float (0.0-1.0, default 0.0)
            speed: float (0.5-2.0, default 1.0)
        """
        params = params or {}
        voice_id = params.get("voice_id", "21m00Tcm4TlvDq8ikWAM")  # Rachel
        model_id = params.get("model_id", "eleven_flash_v2_5")

        voice_settings = {
            "stability": params.get("stability", 0.5),
            "similarity_boost": params.get("similarity_boost", 0.75),
            "style": params.get("style", 0.0),
        }
        if "speed" in params and params["speed"] is not None:
            voice_settings["speed"] = max(0.5, min(2.0, float(params["speed"])))

        body = {
            "text": prompt,
            "model_id": model_id,
            "voice_settings": voice_settings,
        }

        client = self._get_client(params.get("output_format"))
        response = client.post_json(f"/text-to-speech/{voice_id}", body)

        audio, sample_rate = self._decode_audio(response.content)

        return EngineResult(
            audio=audio,
            sample_rate=sample_rate,
            engine="voice",
            prompt_used=prompt,
            parameters={**body, "voice_id": voice_id},
            cost_credits=client.parse_cost_header(response) or len(prompt),
        )

    def speech_to_speech(
        self,
        source_audio: np.ndarray,
        sample_rate: int,
        params: dict | None = None,
    ) -> EngineResult:
        """change voice identity while preserving performance.

        uses the /v1/speech-to-speech/{voice_id} endpoint.
        """
        params = params or {}
        voice_id = params.get("voice_id", "21m00Tcm4TlvDq8ikWAM")

        # encode source to WAV bytes (peak-scaling > 1.0 to avoid PCM16 clipping)
        buf = encode_pcm16_wav_bytes(source_audio, sample_rate)

        client = self._get_client(params.get("output_format"))
        response = client.post_multipart(
            f"/speech-to-speech/{voice_id}",
            files={"audio": ("audio.wav", buf, "audio/wav")},
            data={
                "model_id": params.get("model_id", "eleven_english_sts_v2"),
            },
        )

        audio, output_sr = self._decode_audio(response.content)

        return EngineResult(
            audio=audio,
            sample_rate=output_sr,
            engine="voice_changer",
            prompt_used="[speech-to-speech]",
            parameters={"voice_id": voice_id},
            cost_credits=(
                client.parse_cost_header(response)
                or (float(len(source_audio) / sample_rate * 100) if sample_rate > 0 else 0.0)
            ),
        )

    def _decode_audio(self, data: bytes) -> tuple[np.ndarray, int]:
        """decode audio bytes to stereo float32 numpy array."""
        try:
            return decode_audio_bytes(data)
        except ValueError as exc:
            raise GenerationFailedError(
                prompt="[voice decode]",
                status=0,
                body=f"failed to decode {len(data)} bytes of audio: {exc}",
            ) from exc
