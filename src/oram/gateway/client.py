"""oram.gateway.client — shared ElevenLabs HTTP client.

A failed POST may have incurred a charge. Never replay it automatically.
"""

from __future__ import annotations

import io
import threading

import httpx
import numpy as np

from oram.engines.audio_output import MAX_RESPONSE_BYTES, bounded_request
from oram_security.network import is_url_allowed

API_BASE = "https://api.elevenlabs.io/v1"

# headers that must never appear in logs
_REDACT_KEYS = {"xi-api-key", "authorization", "x-api-key"}


def _redact(headers: dict[str, str]) -> dict[str, str]:
    """return a copy of headers with credential values masked."""
    return {
        k: ("***" if k.lower() in _REDACT_KEYS else v)
        for k, v in headers.items()
    }


def encode_pcm16_wav_bytes(audio: np.ndarray, sample_rate: int) -> io.BytesIO:
    """Encode mono float32 audio to PCM_16 WAV, peak-scaling if peak > 1.0."""
    import soundfile as sf

    arr = np.asarray(audio, dtype=np.float32)
    mono = np.mean(arr, axis=1) if arr.ndim > 1 else arr
    if mono.size:
        peak = float(np.max(np.abs(mono)))
        if np.isfinite(peak) and peak > 1.0:
            mono = mono / peak
    buf = io.BytesIO()
    sf.write(buf, mono, sample_rate, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf


class ElevenLabsHTTPClient:
    """shared HTTP client for all ElevenLabs API adapters."""

    def __init__(
        self,
        api_key: str,
        timeout: float = 120.0,
        output_format: str | None = None,
    ):
        self._api_key = api_key
        self._timeout = timeout
        self._output_format = output_format
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()

    def __repr__(self) -> str:
        return "<ElevenLabsHTTPClient api_key=***>"

    def __enter__(self) -> ElevenLabsHTTPClient:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(timeout=self._timeout)
            return self._client

    def close(self) -> None:
        """Close the persistent underlying HTTP client."""
        with self._client_lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    @property
    def headers(self) -> dict[str, str]:
        h = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        return h

    def _options(self, timeout):
        return {
            "params": {"output_format": self._output_format} if self._output_format else None,
            "timeout": timeout or self._timeout,
        }

    def post_json(self, path: str, body: dict, timeout: float | None = None) -> httpx.Response:
        client = self._get_client()
        response = bounded_request(
            client,
            "POST",
            f"{API_BASE}{path}",
            headers=self.headers,
            json=body,
            **self._options(timeout),
        )
        response.raise_for_status()
        return response

    async def async_post_json(self, path: str, body: dict, timeout: float | None = None) -> httpx.Response:
        url = f"{API_BASE}{path}"
        if not is_url_allowed(url):
            raise ValueError("Provider URL is not allowed")
        headers = {**self.headers, "Accept-Encoding": "identity"}
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=body,
                follow_redirects=False,
                **self._options(timeout),
            ) as response:
                if not is_url_allowed(str(response.url)):
                    raise ValueError("Provider response destination is not allowed")
                if response.is_redirect:
                    raise ValueError("Provider redirects are not accepted")
                if response.headers.get("content-encoding", "identity").lower() not in {"", "identity"}:
                    raise ValueError("Compressed provider responses are not accepted")
                length = response.headers.get("content-length")
                if length is not None:
                    try:
                        size = int(length)
                    except ValueError as exc:
                        raise ValueError("Invalid provider content length") from exc
                    if size < 0 or size > MAX_RESPONSE_BYTES:
                        raise ValueError("Provider response exceeds the byte limit")
                content = bytearray()
                async for chunk in response.aiter_raw(chunk_size=64 * 1024):
                    if len(content) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise ValueError("Provider response exceeds the byte limit")
                    content.extend(chunk)
                buffered = httpx.Response(
                    response.status_code,
                    headers=response.headers,
                    content=bytes(content),
                    request=response.request,
                )
        buffered.raise_for_status()
        return buffered

    def post_multipart(
        self,
        path: str,
        files: dict,
        data: dict | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        client = self._get_client()
        response = bounded_request(
            client,
            "POST",
            f"{API_BASE}{path}",
            headers={"xi-api-key": self._api_key},
            files=files,
            data=data or {},
            **self._options(timeout),
        )
        response.raise_for_status()
        return response

    @staticmethod
    def parse_cost_header(response: httpx.Response) -> float | None:
        """extract character cost from response headers."""
        cost = response.headers.get("character-cost") or response.headers.get("x-character-count")
        if cost:
            try:
                return float(cost)
            except ValueError:
                pass
        return None

    @staticmethod
    def format_error(response: httpx.Response) -> str:
        """format an API error response for logging."""
        try:
            data = response.json()
            detail = data.get("detail", {})
            if isinstance(detail, dict):
                return detail.get("message", str(response.status_code))
            return str(detail)
        except Exception:
            return f"HTTP {response.status_code}"
