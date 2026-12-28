"""oram.gateway.scribe — ElevenLabs Scribe v2 transcription adapter.

used for agentic listening: speech detection, event tagging,
phonetic extraction, and timestamp generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from oram.gateway.client import ElevenLabsHTTPClient, encode_pcm16_wav_bytes
from oram_security.credentials import resolve_provider_secret

API_BASE = "https://api.elevenlabs.io/v1"


@dataclass
class ScribeResult:
    """result from transcription."""

    text: str = ""
    words: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)
    contains_speech: bool = False
    contains_voice: bool = False
    language: str = ""


class ScribeAdapter:
    """transcribes and analyzes audio using ElevenLabs Scribe v2."""

    engine_name = "scribe"

    def __init__(self, api_key: str | None = None):
        self._api_key = (resolve_provider_secret("elevenlabs") or "") if api_key is None else api_key
        self._client: ElevenLabsHTTPClient | None = None

    def is_available(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> ElevenLabsHTTPClient:
        if self._client is None:
            self._client = ElevenLabsHTTPClient(self._api_key, timeout=60.0)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        params: dict | None = None,
    ) -> ScribeResult:
        """transcribe audio and extract events.

        params:
            language_code: str (default: auto-detect)
            tag_audio_events: bool (default: True)
            diarize: bool (default: False)
        """
        params = params or {}
        diarize = bool(params.get("diarize", False))

        # encode to WAV (peak-scaling > 1.0 to avoid PCM16 clipping)
        buf = encode_pcm16_wav_bytes(audio, sample_rate)

        form_data = {
            "model_id": "scribe_v2",
            "tag_audio_events": str(params.get("tag_audio_events", True)).lower(),
            "diarize": str(diarize).lower(),
        }
        if "language_code" in params:
            form_data["language_code"] = params["language_code"]

        client = self._get_client()
        response = client.post_multipart(
            "/speech-to-text",
            files={"file": ("audio.wav", buf, "audio/wav")},
            data=form_data,
        )

        data = response.json()
        return self._parse_response(data, diarize=diarize)

    def _parse_response(self, data: dict, *, diarize: bool = False) -> ScribeResult:
        """parse Scribe API response into ScribeResult."""
        result = ScribeResult()
        result.text = data.get("text", "")
        result.language = data.get("language_code", "")

        seen_speakers: dict[str, None] = {}

        # word-level timestamps & optional diarization speaker IDs
        for word_info in data.get("words", []):
            entry = {
                "text": word_info.get("text", ""),
                "start": word_info.get("start", 0),
                "end": word_info.get("end", 0),
                "type": word_info.get("type", "word"),
            }
            speaker = word_info.get("speaker_id") or word_info.get("speaker")
            if speaker:
                speaker_str = str(speaker)
                entry["speaker_id"] = speaker_str
                seen_speakers.setdefault(speaker_str, None)
            result.words.append(entry)

            if word_info.get("type") == "audio_event":
                result.events.append({
                    "text": word_info.get("text", ""),
                    "start": word_info.get("start", 0),
                    "end": word_info.get("end", 0),
                })

        for utterance in data.get("utterances", []) or []:
            if isinstance(utterance, dict):
                speaker = utterance.get("speaker_id") or utterance.get("speaker")
                if speaker:
                    seen_speakers.setdefault(str(speaker), None)

        for speaker in data.get("speakers", []) or []:
            if isinstance(speaker, dict):
                speaker_id = speaker.get("speaker_id") or speaker.get("id") or speaker.get("name")
                if speaker_id:
                    seen_speakers.setdefault(str(speaker_id), None)
            elif speaker:
                seen_speakers.setdefault(str(speaker), None)

        if diarize or seen_speakers:
            result.speakers = list(seen_speakers.keys())

        # determine speech/voice presence
        result.contains_speech = bool(result.text.strip())
        result.contains_voice = result.contains_speech or any(
            e.get("text", "").lower() in ("singing", "humming", "vocalizing")
            for e in result.events
        )

        return result
