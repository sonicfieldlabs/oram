"""Loopback Host/Origin checks shared by ORAM's localhost HTTP servers.

A server bound to 127.0.0.1 is still reachable from any web page the user
opens: the browser will happily send requests to it, and DNS rebinding lets an
attacker's hostname resolve to 127.0.0.1 so the request even looks
same-origin. Checking that the ``Host`` header names a loopback address (and
that any ``Origin`` is a loopback origin) closes both holes.
"""

from __future__ import annotations

from urllib.parse import urlparse

LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})


def split_host_header(host_header: str | None) -> str:
    """Return the lower-cased hostname from a ``Host`` header (port removed)."""

    value = (host_header or "").strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end > 0 else ""
    if value.count(":") > 1:
        # bare IPv6 literal without brackets
        return value
    return value.rsplit(":", 1)[0].rstrip(".")


def is_loopback_host(host_header: str | None, extra_hosts: frozenset[str] | set[str] = frozenset()) -> bool:
    """True when the ``Host`` header names a loopback address."""

    host = split_host_header(host_header)
    return bool(host) and (host in LOOPBACK_HOSTNAMES or host in extra_hosts)


def is_loopback_origin(origin: str | None, extra_hosts: frozenset[str] | set[str] = frozenset()) -> bool:
    """True when ``origin`` is absent or an http(s) loopback origin.

    Native clients (the macOS app, the plug-in, curl) send no Origin header;
    browsers always send one on cross-origin and WebSocket requests.
    """

    if not origin:
        return True
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    return host in LOOPBACK_HOSTNAMES or host in extra_hosts
