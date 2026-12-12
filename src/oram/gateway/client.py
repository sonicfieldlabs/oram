"""oram.gateway.client — shared ElevenLabs HTTP client.

A failed POST may have incurred a charge. Never replay it automatically.
"""

from __future__ import annotations

import httpx

API_BASE = "https://api.elevenlabs.io/v1"

# headers that must never appear in logs
_REDACT_KEYS = {"xi-api-key", "authorization", "x-api-key"}


def _redact(headers: dict[str, str]) -> dict[str, str]:
    """return a copy of headers with credential values masked."""
    return {
        k: ("***" if k.lower() in _REDACT_KEYS else v)
        for k, v in headers.items()
    }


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

    def __repr__(self) -> str:
        return "<ElevenLabsHTTPClient api_key=***>"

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
        response = httpx.post(f"{API_BASE}{path}", headers=self.headers, json=body, **self._options(timeout))
        response.raise_for_status()
        return response

    async def async_post_json(self, path: str, body: dict, timeout: float | None = None) -> httpx.Response:
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{API_BASE}{path}", headers=self.headers, json=body, **self._options(timeout))
            response.raise_for_status()
            return response

    def post_multipart(self, path: str, files: dict, data: dict | None = None,
                       timeout: float | None = None) -> httpx.Response:
        response = httpx.post(f"{API_BASE}{path}", headers={"xi-api-key": self._api_key},
                              files=files, data=data or {}, **self._options(timeout))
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
