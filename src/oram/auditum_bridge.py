"""Bridge between ORAM sessions/layers/takes and Auditum Record (auditum/1).

Converts ORAM real-time looper sessions, layers, takes, audio/MIDI/loop
telemetry, and generative/DSP derivations into schema-valid ``auditum.layer/1``
layers (``encounter``, ``observation``, ``derivation``) and Tier 2
``auditum.collection/1`` ``session_weave`` documents under the
``org.sonicfieldlabs.oram/1`` profile.

This module requires no new runtime dependencies beyond ORAM's existing
standard/core stack. When the optional ``auditum`` reference package is
importable, emitted layers and collections are additionally cross-checked
against its validator and can be materialized into verified ``.auditum.d/``
bundles and packed ``.auditum`` archives.

Portable exports never emit raw generation prompt prose, private command text,
credentials, or local filesystem paths.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from oram import __version__ as ORAM_VERSION
from oram.types import CommandLogEntry, Layer, OramSession
from oram_security import redact_text

ORAM_AUDITUM_PROFILE_ID = "org.sonicfieldlabs.oram/1"
AUDITUM_LAYER_SCHEMA = "auditum.layer/1"
AUDITUM_COLLECTION_SCHEMA = "auditum.collection/1"

_MAX_SAFE_INT = (1 << 53) - 1  # 9007199254740991
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_REF_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_MEDIA_REF_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_RFC3339_UTC_RE = re.compile(
    r"^(?!0000)[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
    r"T(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]{1,9})?Z$"
)
_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_ONSET_GRID_STR_RE = re.compile(r"^[xX.]{1,256}$")
_CANONICAL_LAYER_TARGET_RE = re.compile(r"^layer-[0-9]{1,4}$")
_CANONICAL_ENGINE_RE = re.compile(r"^(?:elevenlabs|stability|stable-audio|local)-[a-z0-9][a-z0-9._-]{0,63}$")

_ABSENT_MEMBER_STATUSES = frozenset({"forgotten", "withheld", "unavailable"})
_VALID_TIME_BASES = frozenset({"media_offset_ms", "utc_iso", "unanchored"})
_VALID_CONTEXT_POLICIES = frozenset({"independent", "informed"})
_VALID_REVERSIBILITY = frozenset({"reversible", "lossy", "irreversible", "unknown"})
_VALID_ABSENCE_KINDS = frozenset({"refused", "not_retained", "unavailable", "forgotten", "non_audio"})
_VALID_MOVE_ROLES = frozenset({"listening", "reasoning", "sounding", "decision", "evaluation"})
_VALID_SOURCE_TYPES = frozenset({"recorded", "generated", "imported", "resampled"})
_VALID_LAYER_MODES = frozenset({"recorder", "looper", "sampler"})
_VALID_SESSION_MODES = frozenset({"record", "listen", "loop", "shape", "summon", "sleep"})
_VALID_LISTENING_ROUTES = frozenset({"technical", "descriptive", "speculative", "hybrid"})
_LISTENING_ROUTE_ALIASES = {"spectral": "technical", "llm": "descriptive"}
_VALID_FILTER_TYPES = frozenset({"lowpass", "highpass", "bandpass", "notch", "shelf", "peaking"})
_VALID_PROVIDERS = frozenset({
    "local",
    "mock",
    "elevenlabs",
    "stability",
    "fal",
    "auto",
    "whisper",
    "openai",
    "anthropic",
    "google",
    "codex",
    "opencode",
})
_VALID_ENGINES = frozenset({
    "auto",
    "sfx",
    "voice",
    "music",
    "elevenlabs-sfx",
    "elevenlabs-tts",
    "elevenlabs-music",
    "elevenlabs-scribe",
    "elevenlabs-voice-changer",
    "elevenlabs-voice-design",
    "elevenlabs-isolation",
    "stability-stable-audio-2",
    "stable-audio-2",
    "stable-audio-25",
    "stability-stable-audio-25",
    "stability-stable-audio-3",
    "stable-audio-3",
    "stable-audio-3-local",
    "local",
    "local-mock",
})
_VALID_EFFECTS = frozenset({
    "reverse",
    "speed",
    "pitch",
    "lowpass",
    "highpass",
    "bandpass",
    "reverb",
    "delay",
    "chorus",
    "flanger",
    "phaser",
    "distortion",
    "bitcrush",
    "stutter",
    "granular",
    "normalize",
    "fade_in",
    "fade_out",
    "trim_start",
    "trim_end",
    "spatial_near",
    "spatial_far",
    "spatial_wide",
    "stretch_breathe",
})
_REVERSIBLE_EFFECTS = frozenset({"reverse"})
_LOSSY_EFFECTS = frozenset({
    "lowpass",
    "highpass",
    "bandpass",
    "speed",
    "pitch",
    "normalize",
    "fade_in",
    "fade_out",
    "trim_start",
    "trim_end",
    "spatial_near",
    "spatial_far",
    "spatial_wide",
})

_SUCCEEDED_COMMAND_STATUSES = frozenset({"ok", "accepted", "succeeded", "success", "completed", "committed", "applied"})
_NON_APPLIED_COMMAND_STATUSES = frozenset({
    "error",
    "failed",
    "rejected",
    "cancelled",
    "denied",
    "aborted",
    "queued",
    "pending",
    "unchanged",
    "noop",
    "skipped",
    "needs_confirmation",
})
_FAILED_COMMAND_STATUSES = frozenset({"error", "failed", "rejected", "cancelled", "denied", "aborted"})
_COMMAND_STATUS_TO_OUTCOME: dict[str, str] = {
    "ok": "accepted",
    "accepted": "accepted",
    "succeeded": "accepted",
    "success": "accepted",
    "completed": "accepted",
    "committed": "committed",
    "applied": "applied",
    "queued": "queued",
    "pending": "pending",
    "unchanged": "unchanged",
    "noop": "noop",
    "skipped": "skipped",
    "needs_confirmation": "needs_confirmation",
    "error": "failed",
    "failed": "failed",
    "rejected": "rejected",
    "cancelled": "cancelled",
    "denied": "denied",
    "aborted": "aborted",
}
_QUEUED_OR_NOOP_MSG_PREFIXES = (
    "overdubbing ",
    "recording ",
    "queued",
    "unchanged",
    "noop",
    "pending",
    "skipped",
    "needs confirmation",
)
_VALID_MEDIA_STATUSES = frozenset({"embedded", "external", "ephemeral_local", "withheld", "absent"})
_MEDIA_ENTRY_ALLOWED_KEYS = frozenset({
    "id",
    "status",
    "sha256",
    "bytes",
    "mime",
    "duration_ms",
    "sample_rate_hz",
    "channels",
    "path",
    "resolvers",
    "seektable_present",
    "soft_bindings",
    "absence_kind",
    "attributed_to",
    "note",
    "ext",
})
_EMBEDDED_MEDIA_PATH_RE = re.compile(r"^media/sha256/[0-9a-f]{64}\.[a-z0-9]{1,16}$")
_PROFILE_ID_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+/[0-9]+(?:\.[0-9]+)?$"
)
_ISO_NS_RE = re.compile(
    r"^(?!0000)(?P<base>[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
    r"[Tt ](?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9])"
    r"(?:\.(?P<frac>[0-9]{1,9}))?"
    r"(?P<tz>[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?$"
)

_SENSITIVE_NESTED_KEYS = frozenset({
    "generation_prompt",
    "prompt",
    "raw_text",
    "raw",
    "archive_folder",
    "path",
    "file_path",
    "stem_path",
    "device_path",
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "authorization",
    "bearer",
    "credential",
    "private_key",
    "client_secret",
    "access_key",
    "cookie",
})

# Patterns matching credentials, local paths, Windows paths, file/private URIs,
# and Auditum unsafe-text tokens that must never survive into portable exports.
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+-----[\s\S]*?(?:-----END [A-Z0-9 ]+-----|$)"
)
_USERINFO_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s/@\"'<>]+:[^\s/@\"'<>]+@[^\s\"'<>)\]]+")
_CRED_VALUE = r"""(?:"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\s,;"'<>)\]}]+)?"""
_CREDENTIAL_KV_RE = re.compile(
    r'(?i)(?<![A-Za-z0-9])(?:password|passwd|pwd|passphrase|secret|token|api[_-]?key|apikey|'
    r'access[_-]?key|client[_-]?secret|private[_-]?key|auth[_-]?token|session[_-]?key)'
    r'["\']?\s*[:=]\s*' + _CRED_VALUE
)
_AUTH_HEADER_RE = re.compile(
    r'(?i)(?<![A-Za-z0-9])authorization["\']?\s*[:=]\s*(?:(?:bearer|basic)\s+)?' + _CRED_VALUE
)
_BEARER_TOKEN_RE = re.compile(r"(?i)(?<![A-Za-z0-9])bearer\s+" + r'(?:"(?:\\.|[^"\\\r\n])*"|\'(?:\\.|[^\'\\\r\n])*\'|[A-Za-z0-9._~+/=-]{6,})')
_KNOWN_KEY_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-[A-Za-z0-9_-]{10,}|"
    r"(?:sk|el|hf|r8|pk)_[A-Za-z0-9_-]{12,}|"
    r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{12,}|"
    r"github_pat_[A-Za-z0-9_]{12,}|"
    r"AKIA[0-9A-Z]{16}"
    r")"
)
_CREDENTIAL_DETECT_PATTERNS = (
    _PEM_BLOCK_RE,
    _USERINFO_URL_RE,
    _CREDENTIAL_KV_RE,
    _AUTH_HEADER_RE,
    _BEARER_TOKEN_RE,
    _KNOWN_KEY_PREFIX_RE,
)

_FILE_URI_RE = re.compile(r"\bfile://[^\s\"'<>)\]]+", re.IGNORECASE)
_PRIVATE_URL_RE = re.compile(
    r"\b(?:http://[^\s\"'<>)\]]+|https://(?:localhost|127\.[^\s/\"'<>)\]]*|10\.[^\s/\"'<>)\]]*|"
    r"192\.168\.[^\s/\"'<>)\]]*|172\.(?:1[6-9]|2[0-9]|3[0-1])\.[^\s/\"'<>)\]]*|\[::1\])[^\s\"'<>)\]]*)",
    re.IGNORECASE,
)
_WIN_PATH_RE = re.compile(r"(?:^|(?<=\s)|(?<=[\(\[\"'=]))[A-Za-z]:[\\/][^\s\"'<>)\]]+")
_UNC_PATH_RE = re.compile(r"\\\\[^\s\"'<>)\]]+")
_UNIX_PATH_RE = re.compile(
    r"(?:^|(?<=\s)|(?<=[\(\[\"'=]))(?:~[^\s/\"'<>)\]]*/|\.\.?/|/[^\s\"'<>)\]]*)"
)
_SINGLE_LETTER_COLON_RE = re.compile(r"(?:^|(?<=[^a-zA-Z0-9_/+.-]))([a-zA-Z]):(?=[^\s\"'<>:])")

# Mirror of auditum.manifest.unsafe_text for standalone safety-gate verification.
_AUDITUM_DENY_NETS = tuple(
    map(
        ipaddress.ip_network,
        """
0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16 172.16.0.0/12
192.0.0.0/24 192.0.2.0/24 192.88.99.0/24 192.168.0.0/16 198.18.0.0/15
198.51.100.0/24 203.0.113.0/24 224.0.0.0/3 2001::/23 2001:db8::/32 2002::/16 3fff::/20
""".split(),
    )
)
_AUDITUM_WS = r"\x00-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_AUDITUM_TOKEN = re.compile(rf"[^{_AUDITUM_WS}]+")
_AUDITUM_FILE_REF = re.compile(r"(?:^|[^a-z0-9_])file:", re.I | re.ASCII)
_AUDITUM_RESTRICTED_SCHEME = re.compile(
    rf"(?:^|[^a-z0-9_+.-])(?!(?:urn|doi|did):)[a-z][a-z0-9+.-]*:[^{_AUDITUM_WS}]",
    re.I | re.ASCII,
)
_AUDITUM_LOCAL = re.compile(
    rf"\\|(?:^|[^a-z0-9_/])(?:~[^{_AUDITUM_WS}\"'<>()\[\]{{}}/:]*/|\.\.?/|file:)"
    rf"|(?:^|[^a-z0-9_/+.-])[a-z]:[^{_AUDITUM_WS}\"'<>:]"
    rf"|(?:^|[^a-z0-9_:/])/|:/(?!/)",
    re.I | re.ASCII,
)
_AUDITUM_URI = re.compile(
    rf"(?<![a-z0-9_])(?:[a-z][a-z0-9+.-]*://|cas:)[^{_AUDITUM_WS}\"'<>]+",
    re.I | re.ASCII,
)

_CONTROL_ESCAPES: dict[int, str] = {
    0x08: "\\b",
    0x09: "\\t",
    0x0A: "\\n",
    0x0C: "\\f",
    0x0D: "\\r",
    0x22: '\\"',
    0x5C: "\\\\",
}

_ACTION_TO_MOVE_ROLE: dict[str, str] = {
    "listen": "listening",
    "listen_again": "listening",
    "analyze_mix": "evaluation",
    "record": "sounding",
    "stop_recording": "sounding",
    "overdub": "sounding",
    "retrigger": "sounding",
    "kill_audio": "sounding",
    "apply_effect": "sounding",
    "remove_effect": "sounding",
    "generate_layer": "sounding",
    "generate_from": "sounding",
    "regenerate": "sounding",
    "fork_layer": "sounding",
    "replace_layer": "sounding",
    "set_loop_region": "sounding",
    "set_layer_mode": "sounding",
    "set_volume": "sounding",
    "set_pan": "sounding",
    "mute_layer": "sounding",
    "solo_layer": "sounding",
    "clear_layer": "sounding",
    "select_layer": "decision",
    "set_mode": "decision",
    "name_session": "decision",
    "open_session": "decision",
    "save_session": "decision",
    "export_mix": "decision",
    "undo": "decision",
    "redo": "decision",
    "quit": "decision",
    "unknown": "decision",
    "prompt_compile": "reasoning",
    "route_plan": "reasoning",
    "llm_parse": "reasoning",
}


# ── Standalone RFC 8785 JCS canonicalization ─────────────────────────


def _serialize_jcs_number(value: int | float) -> str:
    if isinstance(value, bool):
        raise ValueError("Boolean cannot be serialized as a JSON number")
    if isinstance(value, int):
        if -_MAX_SAFE_INT <= value <= _MAX_SAFE_INT:
            return str(value)
        fval = float(value)
    else:
        fval = float(value)

    if not math.isfinite(fval):
        raise ValueError(f"Non-finite number not permitted in RFC 8785 JCS: {fval!r}")
    if fval == 0.0:
        return "0"

    sign = "-" if fval < 0.0 else ""
    mag = -fval if fval < 0.0 else fval
    rep = repr(mag)
    if "e" in rep or "E" in rep:
        mantissa_str, exp_str = rep.lower().split("e", 1)
        exp_val = int(exp_str)
    else:
        mantissa_str = rep
        exp_val = 0

    if "." in mantissa_str:
        int_part, frac_part = mantissa_str.split(".", 1)
        raw_digits = int_part + frac_part
        dec_pos = len(int_part) + exp_val
    else:
        raw_digits = mantissa_str
        dec_pos = len(mantissa_str) + exp_val

    stripped_leading = raw_digits.lstrip("0")
    leading_zeros = len(raw_digits) - len(stripped_leading)
    n = dec_pos - leading_zeros
    digits = stripped_leading.rstrip("0")
    if not digits:
        return "0"

    k = len(digits)
    if k <= n <= 21:
        return sign + digits + ("0" * (n - k))
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + ("0" * (-n)) + digits

    mantissa = digits if k == 1 else f"{digits[0]}.{digits[1:]}"
    exp_out = n - 1
    exp_sign = "+" if exp_out > 0 else "-"
    return f"{sign}{mantissa}e{exp_sign}{abs(exp_out)}"


def _serialize_jcs_string(value: str) -> str:
    out: list[str] = ['"']
    for ch in value:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError(f"Lone surrogate U+{code:04X} is invalid in RFC 8785 JCS")
        esc = _CONTROL_ESCAPES.get(code)
        if esc is not None:
            out.append(esc)
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _canonicalize_jcs_value(value: Any, depth: int = 0) -> str:
    if depth > 128:
        raise ValueError("JSON nesting depth exceeds 128")
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _serialize_jcs_number(value)
    if isinstance(value, str):
        return _serialize_jcs_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonicalize_jcs_value(item, depth + 1) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        for key in value:
            if not isinstance(key, str):
                raise ValueError(f"JSON object keys must be strings, got {type(key).__name__}")
        keys = sorted(value.keys(), key=lambda s: s.encode("utf-16-be"))
        parts = [f"{_serialize_jcs_string(k)}:{_canonicalize_jcs_value(value[k], depth + 1)}" for k in keys]
        return "{" + ",".join(parts) + "}"
    raise ValueError(f"Unsupported type for RFC 8785 JCS: {type(value).__name__}")


def canonicalize_jcs(value: Any) -> str:
    """Serialize a JSON-compatible object to RFC 8785 JCS text."""
    return _canonicalize_jcs_value(value)


def sha256_jcs_hex(value: Any) -> str:
    """Return lowercase 64-char SHA-256 hex digest of RFC 8785 JCS UTF-8 bytes."""
    return hashlib.sha256(canonicalize_jcs(value).encode("utf-8")).hexdigest()


def sha256_jcs(value: Any) -> str:
    """Return content address ``sha256:<64-hex>`` over RFC 8785 JCS UTF-8 bytes."""
    return f"sha256:{sha256_jcs_hex(value)}"


# ── Validation, timestamp, and safety-gate helpers ───────────────────


def prompt_sha256(prompt: str) -> str:
    """Return the lowercase 64-hex SHA-256 digest of a non-empty prompt string."""
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt: expected non-empty string")
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _round_num(value: float, digits: int = 6) -> int | float:
    val = round(float(value), digits)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    if val == 0.0:
        return 0
    return int(val) if val.is_integer() else val


def _check_safe_int(value: Any, name: str, *, minimum: int = 0, maximum: int = _MAX_SAFE_INT) -> int:
    if not _is_int(value) or value < minimum or value > maximum:
        raise ValueError(f"{name}: expected integer in {minimum}..{maximum}")
    return value


def _check_sha256_hex(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise ValueError(f"{name}: expected 64-character lowercase hex SHA-256 digest")
    return value


def _check_sha256_ref(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_REF_RE.fullmatch(value):
        raise ValueError(f"{name}: expected 'sha256:<64-hex>' reference, got {value!r}")
    return value


def _check_sha256_ref_list(values: Any, name: str, *, min_items: int = 0) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name}: expected sequence of sha256:<64-hex> references")
    items = list(values)
    if len(items) < min_items:
        raise ValueError(f"{name}: requires at least {min_items} reference(s)")
    seen: set[str] = set()
    for item in items:
        _check_sha256_ref(item, name)
        if item in seen:
            raise ValueError(f"{name}: duplicate reference {item!r}")
        seen.add(item)
    return items


def _check_media_ref(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _MEDIA_REF_RE.fullmatch(value):
        raise ValueError(f"{name}: invalid Auditum media reference {value!r}")
    return value


def _format_rfc3339_utc(value: datetime | str | None, name: str = "timestamp") -> str:
    if value is None:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, datetime):
        dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
        if dt.microsecond:
            frac = f"{dt.microsecond:06d}".rstrip("0")
            out = dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{frac}Z"
        else:
            out = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return _format_rfc3339_utc(out, name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: expected datetime or RFC 3339 timestamp string")
    raw = value.strip()
    if _RFC3339_UTC_RE.fullmatch(raw):
        try:
            date.fromisoformat(raw[:10])
        except ValueError:
            raise ValueError(f"{name}: invalid calendar date in RFC 3339 timestamp") from None
        return raw
    match = _ISO_NS_RE.fullmatch(raw)
    if match is None:
        raise ValueError(f"{name}: invalid RFC 3339 timestamp {value!r}")
    base = match.group("base").replace(" ", "T").replace("t", "T")
    raw_frac = match.group("frac") or ""
    raw_tz = match.group("tz") or "+00:00"
    if raw_tz in ("Z", "z"):
        raw_tz = "+00:00"
    try:
        parsed_sec = datetime.fromisoformat(base + raw_tz).astimezone(timezone.utc)
    except ValueError:
        raise ValueError(f"{name}: invalid RFC 3339 timestamp {value!r}") from None
    trimmed_frac = raw_frac.rstrip("0")
    if trimmed_frac:
        return parsed_sec.strftime("%Y-%m-%dT%H:%M:%S") + f".{trimmed_frac}Z"
    return parsed_sec.strftime("%Y-%m-%dT%H:%M:%SZ")


def _rfc3339_sort_key(ts: str) -> str:
    """Return a fixed-width UTC nanosecond sort key for an RFC 3339 UTC timestamp."""
    validated = _format_rfc3339_utc(ts, "timestamp")
    base = validated[:19]
    frac = validated[20:-1] if len(validated) > 20 else ""
    return f"{base}.{frac.ljust(9, '0')}"


def _is_safe_public_resolver(uri: str) -> bool:
    if re.fullmatch(r"cas:sha256:[0-9a-f]{64}", uri):
        return True
    if not re.fullmatch(
        r"https://(?:\[[a-fA-F0-9:.]+\]|[a-zA-Z0-9.-]+)(?::[0-9]+)?(?:[/?](?:[a-zA-Z0-9._~:/?@!$&'()*+,;=-]|%[a-fA-F0-9]{2})*)?",
        uri,
    ):
        return False
    try:
        parsed = urlsplit(uri)
        if parsed.port == 0:
            return False
        host = parsed.hostname
    except ValueError:
        return False
    if not host:
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return (
            "." in host
            and not re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]+)", host.split(".")[-1])
            and not re.search(
                r"(?:^|\.)(?:localhost|local|localdomain|internal|lan|home\.arpa)$",
                host,
                re.I,
            )
            and all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", seg, re.I)
                for seg in host.split(".")
            )
        )
    return (addr.version == 4 or addr in ipaddress.ip_network("2000::/3")) and not any(
        addr in net for net in _AUDITUM_DENY_NETS
    )


def _is_unsafe_auditum_text(text: str) -> bool:
    """Standalone equivalent of ``auditum.manifest.unsafe_text``."""
    bad_uri = False

    def _scrub_token(match: re.Match[str]) -> str:
        nonlocal bad_uri
        tok = match.group(0)
        if _is_safe_public_resolver(tok):
            decoded = re.sub(
                r"%([0-9a-fA-F]{2})",
                lambda m: chr(int(m.group(1), 16)) if int(m.group(1), 16) < 128 else m.group(0),
                tok,
            )
            if (
                _AUDITUM_FILE_REF.search(tok)
                or _AUDITUM_FILE_REF.search(decoded)
                or "\\" in tok
                or "\\" in decoded
                or "://" in tok[8:]
                or "://" in decoded[8:]
            ):
                bad_uri = True
                return tok
            return "URI"
        return tok

    paths = _AUDITUM_TOKEN.sub(_scrub_token, text)
    if bad_uri or _AUDITUM_LOCAL.search(paths):
        return True
    for uri in _AUDITUM_URI.findall(paths):
        if not _is_safe_public_resolver(uri):
            return True
    return False


def _collect_known_prompts(
    *items: Any,
    forbidden_prompts: Sequence[str] | None = None,
) -> tuple[str, ...]:
    prompts: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        if isinstance(raw, str):
            norm = " ".join(raw.split()).strip()
            if norm and norm.lower() not in seen:
                seen.add(norm.lower())
                prompts.append(norm)

    if forbidden_prompts:
        for p in forbidden_prompts:
            _add(p)

    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            _add(item)
        elif isinstance(item, Layer):
            _add(item.generation_prompt)
        elif isinstance(item, CommandLogEntry):
            if isinstance(item.action_json, Mapping):
                _add(item.action_json.get("prompt"))
        elif isinstance(item, OramSession):
            for layer in item.layers:
                _add(layer.generation_prompt)
            for cmd in item.commands:
                if isinstance(cmd.action_json, Mapping):
                    _add(cmd.action_json.get("prompt"))
        elif isinstance(item, Mapping):
            _add(item.get("generation_prompt"))
            _add(item.get("prompt"))
            act = item.get("action")
            if isinstance(act, Mapping):
                _add(act.get("prompt"))
            layers = item.get("layers")
            if isinstance(layers, Sequence) and not isinstance(layers, (str, bytes)):
                for lyr in layers:
                    if isinstance(lyr, Layer):
                        _add(lyr.generation_prompt)
                    elif isinstance(lyr, Mapping):
                        _add(lyr.get("generation_prompt"))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            for elem in item:
                if isinstance(elem, CommandLogEntry):
                    if isinstance(elem.action_json, Mapping):
                        _add(elem.action_json.get("prompt"))
                elif isinstance(elem, Mapping):
                    act = elem.get("action")
                    if isinstance(act, Mapping):
                        _add(act.get("prompt"))
                    _add(elem.get("prompt"))

    # Match longer prompts before shorter substrings.
    prompts.sort(key=len, reverse=True)
    return tuple(prompts)


def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 0x7F for ch in text)


def _prompt_match_pattern(norm: str) -> re.Pattern[str]:
    tokens = norm.split()
    if len(tokens) > 1:
        return re.compile(r"\s+".join(re.escape(tok) for tok in tokens), re.IGNORECASE)
    if _has_non_ascii(norm) or len(norm) >= 4:
        return re.compile(re.escape(norm), re.IGNORECASE)
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(norm)}(?![A-Za-z0-9])", re.IGNORECASE)


def _redact_known_prompts(text: str, prompts: Sequence[str]) -> str:
    if not text or not prompts:
        return text
    out = text
    for prompt in prompts:
        norm = " ".join(prompt.split()).strip()
        if not norm:
            continue
        if out.strip().lower() == norm.lower():
            return "[redacted-prompt]"
        out = _prompt_match_pattern(norm).sub("[redacted-prompt]", out)
    return out


def _contains_known_prompt(text: str, prompts: Sequence[str]) -> bool:
    if not text or not prompts:
        return False
    lowered = " ".join(text.split()).lower()
    for prompt in prompts:
        norm = " ".join(prompt.split()).strip()
        if not norm:
            continue
        if lowered == norm.lower():
            return True
        if _prompt_match_pattern(norm).search(text):
            return True
    return False


def _scrub_credentials(text: str) -> str:
    out = redact_text(text) or ""
    out = _PEM_BLOCK_RE.sub("[redacted-secret]", out)
    out = _USERINFO_URL_RE.sub("[redacted-url]", out)
    out = _AUTH_HEADER_RE.sub("[redacted-secret]", out)
    out = _CREDENTIAL_KV_RE.sub("[redacted-secret]", out)
    out = _BEARER_TOKEN_RE.sub("[redacted-secret]", out)
    out = _KNOWN_KEY_PREFIX_RE.sub("[redacted-secret]", out)
    return out


def _contains_credential(text: str) -> bool:
    return any(pat.search(text) for pat in _CREDENTIAL_DETECT_PATTERNS)


def _sanitize_portable_text(
    value: Any,
    *,
    fallback: str = "",
    max_len: int = 256,
    forbidden_prompts: Sequence[str] = (),
) -> str:
    """Scrub prompt prose, credentials, local paths, private URLs, and unsafe tokens."""
    if value is None:
        return fallback
    text = str(value).strip()
    if not text:
        return fallback
    if forbidden_prompts:
        text = _redact_known_prompts(text, forbidden_prompts)
    text = _scrub_credentials(text)
    text = _FILE_URI_RE.sub("[redacted-path]", text)
    text = _PRIVATE_URL_RE.sub("[redacted-url]", text)
    text = _UNC_PATH_RE.sub("[redacted-path]", text)
    text = _WIN_PATH_RE.sub("[redacted-path]", text)
    text = _UNIX_PATH_RE.sub("[redacted-path]", text)
    text = text.replace("\\", "-")
    text = re.sub(r"\s+/\s+", " or ", text)
    text = re.sub(r"(^|[^a-zA-Z0-9_:/])/", r"\1", text)
    text = text.replace(":/", "-")
    text = _SINGLE_LETTER_COLON_RE.sub(r"\1_", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return fallback
    return text[:max_len]


def _safe_identifier(value: Any, fallback: str, *, max_len: int = 128, forbidden_prompts: Sequence[str] = ()) -> str:
    cleaned = _sanitize_portable_text(value, fallback="", max_len=max_len, forbidden_prompts=forbidden_prompts)
    cleaned = _SAFE_SEGMENT_RE.sub("_", cleaned).strip("._-")
    return cleaned[:max_len] if cleaned else fallback


def _sanitize_nested_value(value: Any, *, forbidden_prompts: Sequence[str] = ()) -> Any:
    """Recursively sanitize portable metadata values (never emitting paths, secrets, or prompts)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _round_num(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return _sanitize_portable_text(value, fallback="", max_len=512, forbidden_prompts=forbidden_prompts)
    if isinstance(value, (list, tuple)):
        return [_sanitize_nested_value(item, forbidden_prompts=forbidden_prompts) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            k = _sanitize_portable_text(key, fallback="", max_len=128, forbidden_prompts=forbidden_prompts)
            k_norm = k.lower().replace("-", "_")
            if (
                not k
                or k_norm in _SENSITIVE_NESTED_KEYS
                or k_norm.endswith("_token")
                or k_norm.endswith("_secret")
                or k_norm.endswith("_password")
                or k_norm.endswith("_api_key")
                or k_norm.endswith("_path")
            ):
                continue
            out[k] = _sanitize_nested_value(item, forbidden_prompts=forbidden_prompts)
        return out
    return _sanitize_portable_text(value, fallback="", max_len=256, forbidden_prompts=forbidden_prompts)


_STRUCTURAL_PROMPT_SKIP_KEYS = frozenset({
    "schema",
    "kind",
    "format",
    "profiles",
    "required_profiles",
    "collection_kind",
    "missing_member_policy",
    "reversibility",
    "time_basis",
    "target_kind",
    "context_policy",
    "value_status",
    "basis",
    "confidence_kind",
    "role",
    "status",
    "decision_outcome",
    "relation_type",
    "unit",
    "absence_kind",
    "representation_form",
    "binding_basis",
    "runtime_backend",
    "type",
})


def _iter_labeled_strings(obj: Any, *, parent_key: str | None = None):
    stack: list[tuple[Any, str | None]] = [(obj, parent_key)]
    while stack:
        val, key = stack.pop()
        if isinstance(val, dict):
            for k, v in val.items():
                if isinstance(k, str):
                    yield k, "__key__"
                stack.append((v, k if isinstance(k, str) else key))
        elif isinstance(val, list):
            for item in val:
                stack.append((item, key))
        elif isinstance(val, str):
            yield val, key


_STATIC_BOILERPLATE_STRINGS = frozenset({
    "Exported from ORAM session metadata without embedded audio payload.",
    "Deterministic local DSP measurements over the layer buffer.",
    "Automated pitch, tempo, harmonic, spectral envelope, and key heuristics.",
    "Measured ORAM looper, sampler, and playback control state.",
    "Automated MIDI control and clock telemetry.",
    "Automated DSP, loop, and MIDI telemetry only; heard_allowed is false because no embodied human audition occurred.",
    "Spectral and musical feature heuristics depend on the effective buffer sample rate and mono mixdown.",
    "Metadata-only telemetry pass; no audio waveform bytes were decoded or verified during this observation.",
    "No convincing periodic fundamental detected above threshold.",
    "Insufficient onset periodicity for tempo estimation.",
    "Spectrum did not support a stable major or minor key profile.",
    "No explicit session BPM was set.",
    "Both loop_start_offset and loop_end_offset (plus frames) must be present in source layer metadata.",
    "Multi-layer ORAM performance session weave with non-destructive derivation lineage and automated telemetry.",
    "ORAM automated audio, loop, and MIDI telemetry",
    "ORAM real-time looper",
    "ORAM offline DSP processor",
    "oram",
    "oram-ears",
    "oram-ears-telemetry",
    "oram-looper",
    "oram-dsp",
    "oram-metadata-export",
})


def _assert_portable_safety(obj: Any, *, forbidden_prompts: Sequence[str] = ()) -> None:
    """Final fail-closed recursive safety gate over every emitted portable string."""
    for text, key in _iter_labeled_strings(obj):
        if _contains_credential(text):
            raise ValueError("Portable export failed safety gate: credential pattern detected in output")
        if _is_unsafe_auditum_text(text):
            raise ValueError(f"Portable export failed safety gate: unsafe path or URI text {text!r}")
        if (
            key not in _STRUCTURAL_PROMPT_SKIP_KEYS
            and key != "__key__"
            and text not in _STATIC_BOILERPLATE_STRINGS
        ):
            if _contains_known_prompt(text, forbidden_prompts):
                raise ValueError("Portable export failed safety gate: known prompt text detected in output")


def _validate_with_optional_auditum(doc: dict[str, Any], schema_name: str) -> None:
    try:
        from auditum import validate_collection
        from auditum.errors import (
            AUDITUM_E_INVALID_LAYER,
            AUDITUM_E_INVALID_MANIFEST,
            AuditumError,
        )
        from auditum.schema import validate as auditum_validate
    except ImportError:
        return
    try:
        if schema_name == "collection":
            validate_collection(doc)
        else:
            code = AUDITUM_E_INVALID_LAYER if schema_name == "layer" else AUDITUM_E_INVALID_MANIFEST
            auditum_validate(doc, schema_name, code)
    except AuditumError as exc:
        raise ValueError(f"Auditum {schema_name} validation failed: {exc.message}") from exc


# ── Strict canonical vocabulary validators ───────────────────────────


def _canonical_source_type(value: Any) -> str:
    raw = _enum_str(value, "recorded").strip().lower()
    return raw if raw in _VALID_SOURCE_TYPES else "unknown"


def _canonical_layer_mode(value: Any) -> str:
    raw = _enum_str(value, "recorder").strip().lower()
    return raw if raw in _VALID_LAYER_MODES else "recorder"


def _canonical_session_mode(value: Any) -> str:
    raw = _enum_str(value, "record").strip().lower()
    return raw if raw in _VALID_SESSION_MODES else "record"


def _canonical_route(value: Any) -> str | None:
    raw = _enum_str(value, "").strip().lower()
    raw = _LISTENING_ROUTE_ALIASES.get(raw, raw)
    return raw if raw in _VALID_LISTENING_ROUTES else None


def _canonical_engine(value: Any) -> str | None:
    raw = _enum_str(value, "").strip().lower()
    if raw in _VALID_ENGINES or _CANONICAL_ENGINE_RE.fullmatch(raw):
        return raw
    return None


def _canonical_provider(value: Any) -> str | None:
    raw = _enum_str(value, "").strip().lower()
    return raw if raw in _VALID_PROVIDERS else None


def _canonical_effect(value: Any, *, allow_last: bool = False) -> str | None:
    raw = _enum_str(value, "").strip().lower()
    if raw in _VALID_EFFECTS or (allow_last and raw == "last"):
        return raw
    return None


def _canonical_filter_type(value: Any) -> str | None:
    raw = _enum_str(value, "").strip().lower()
    return raw if raw in _VALID_FILTER_TYPES else None


def _canonical_command_target(value: Any) -> str | None:
    if _is_int(value) and 1 <= value <= 64:
        return str(value)
    if isinstance(value, str):
        raw = value.strip()
        if raw in {"selected", "master", "generated_bed"}:
            return raw
        if raw.isdigit() and 1 <= int(raw) <= 64:
            return raw
        if _CANONICAL_LAYER_TARGET_RE.fullmatch(raw):
            return raw
    return None


def _validate_onset_grid(value: Any) -> tuple[Any, str]:
    """Validate onset_grid as recognized rhythmic grid tokens or finite nonnegative timestamps."""
    if isinstance(value, str):
        stripped = value.strip()
        if _ONSET_GRID_STR_RE.fullmatch(stripped):
            return stripped.lower(), f"grid_{len(stripped)}"
        raise ValueError(
            "musical_features.onset_grid: expected rhythmic grid tokens ('x'/'.') or finite nonnegative timestamps"
        )
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        stamps: list[int | float] = []
        for idx, item in enumerate(value):
            if not _is_finite_number(item) or float(item) < 0.0:
                raise ValueError(
                    f"musical_features.onset_grid[{idx}]: expected finite nonnegative numeric timestamp"
                )
            stamps.append(_round_num(float(item), 6))
        if not stamps:
            raise ValueError("musical_features.onset_grid: timestamp sequence must be non-empty")
        return stamps, "s"
    raise ValueError(
        "musical_features.onset_grid: expected rhythmic grid tokens ('x'/'.') or finite nonnegative timestamps"
    )


def _command_scopes(cmd: CommandLogEntry | Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Collect top-level and nested action/result/response mappings from a command record."""
    scopes: list[Mapping[str, Any]] = []
    if isinstance(cmd, CommandLogEntry):
        if isinstance(cmd.action_json, Mapping):
            scopes.append(cmd.action_json)
            for sub_key in ("result", "response"):
                sub = cmd.action_json.get(sub_key)
                if isinstance(sub, Mapping):
                    scopes.append(sub)
        return scopes
    if not isinstance(cmd, Mapping):
        return scopes
    scopes.append(cmd)
    for sub_key in ("action", "result", "response"):
        sub = cmd.get(sub_key)
        if isinstance(sub, Mapping):
            scopes.append(sub)
            for nested_key in ("result", "response"):
                nested = sub.get(nested_key)
                if isinstance(nested, Mapping):
                    scopes.append(nested)
    return scopes


_TRANSITION_PAIR_KEYS: tuple[tuple[str, str], ...] = (
    ("before_audio_id", "after_audio_id"),
    ("before_audio_sha256", "after_audio_sha256"),
    ("before_sha256", "after_sha256"),
    ("before_samples", "after_samples"),
    ("before_frames", "after_frames"),
    ("before_version", "after_version"),
    ("before_take_version", "after_take_version"),
    ("before_take_id", "after_take_id"),
)
_TRANSITION_NESTED_FIELDS: tuple[str, ...] = (
    "audio_id",
    "audio_sha256",
    "sha256",
    "samples",
    "frames",
    "version",
    "take_version",
    "take_id",
)


def _extract_transition_comparisons(cmd: CommandLogEntry | Mapping[str, Any]) -> tuple[bool, bool]:
    """Return (has_any_before_after_pair, any_transition_field_changed)."""
    has_pair = False
    any_changed = False
    for scope in _command_scopes(cmd):
        for before_k, after_k in _TRANSITION_PAIR_KEYS:
            if before_k in scope and after_k in scope:
                has_pair = True
                if scope[before_k] != scope[after_k]:
                    any_changed = True
        before_obj = scope.get("before")
        after_obj = scope.get("after")
        if isinstance(before_obj, Mapping) and isinstance(after_obj, Mapping):
            for field_name in _TRANSITION_NESTED_FIELDS:
                if field_name in before_obj and field_name in after_obj:
                    has_pair = True
                    if before_obj[field_name] != after_obj[field_name]:
                        any_changed = True
    return has_pair, any_changed


def _command_not_failed(cmd: CommandLogEntry | Mapping[str, Any]) -> bool:
    """Return True when a command did not fail/reject/cancel."""
    if isinstance(cmd, CommandLogEntry):
        status = str(cmd.status or "").strip().lower()
        if status in _FAILED_COMMAND_STATUSES or status not in _SUCCEEDED_COMMAND_STATUSES:
            return False
        for scope in _command_scopes(cmd):
            if scope.get("ok") is False:
                return False
            if str(scope.get("status") or "").strip().lower() in _FAILED_COMMAND_STATUSES:
                return False
            if str(scope.get("outcome") or "").strip().lower() in _FAILED_COMMAND_STATUSES:
                return False
        return True
    if not isinstance(cmd, Mapping):
        return False
    has_positive = False
    for scope in _command_scopes(cmd):
        if scope.get("ok") is False:
            return False
        st = str(scope.get("status") or "").strip().lower()
        oc = str(scope.get("outcome") or "").strip().lower()
        if st in _FAILED_COMMAND_STATUSES or oc in _FAILED_COMMAND_STATUSES:
            return False
        if scope.get("ok") is True or st in _SUCCEEDED_COMMAND_STATUSES or oc in _SUCCEEDED_COMMAND_STATUSES:
            has_positive = True
    return has_positive


def _command_explicit_transition(cmd: CommandLogEntry | Mapping[str, Any]) -> bool:
    """Return True if a command carries explicit committed/mutated transition evidence."""
    has_pair, any_changed = _extract_transition_comparisons(cmd)
    if has_pair:
        return any_changed

    if isinstance(cmd, CommandLogEntry):
        status = str(cmd.status or "").strip().lower()
        if status in ("committed", "applied"):
            return True
    for scope in _command_scopes(cmd):
        st = str(scope.get("status") or "").strip().lower()
        oc = str(scope.get("outcome") or "").strip().lower()
        if st in ("committed", "applied") or oc in ("committed", "applied"):
            return True
        if scope.get("applied") is True or scope.get("changed") is True:
            return True
        changed = scope.get("changed")
        if isinstance(changed, Sequence) and not isinstance(changed, (str, bytes)) and len(changed) > 0:
            return True
    return False


def _command_succeeded(cmd: CommandLogEntry | Mapping[str, Any]) -> bool:
    """Return True only when explicit applied/succeeded evidence is present and no queued/noop/failure marker exists."""
    scopes = _command_scopes(cmd)
    has_positive = False

    if isinstance(cmd, CommandLogEntry):
        status = str(cmd.status or "").strip().lower()
        if status in _NON_APPLIED_COMMAND_STATUSES or status not in _SUCCEEDED_COMMAND_STATUSES:
            return False
        msg = str(cmd.message or "").strip().lower()
        if any(msg.startswith(prefix) for prefix in _QUEUED_OR_NOOP_MSG_PREFIXES):
            return False
        has_positive = True
    elif not isinstance(cmd, Mapping):
        return False

    for scope in scopes:
        if scope.get("ok") is False or scope.get("applied") is False or scope.get("changed") is False:
            return False
        changed = scope.get("changed")
        if isinstance(changed, Sequence) and not isinstance(changed, (str, bytes)) and len(changed) == 0:
            return False
        st = str(scope.get("status") or "").strip().lower()
        oc = str(scope.get("outcome") or "").strip().lower()
        if st in _NON_APPLIED_COMMAND_STATUSES or oc in _NON_APPLIED_COMMAND_STATUSES:
            return False
        msg = str(scope.get("message") or "").strip().lower()
        if any(msg.startswith(prefix) for prefix in _QUEUED_OR_NOOP_MSG_PREFIXES):
            return False
        if (
            scope.get("applied") is True
            or scope.get("ok") is True
            or st in _SUCCEEDED_COMMAND_STATUSES
            or oc in _SUCCEEDED_COMMAND_STATUSES
        ):
            has_positive = True

    has_pair, any_changed = _extract_transition_comparisons(cmd)
    if has_pair and not any_changed:
        return False
    return has_positive


def _validate_and_sanitize_media_entry(
    raw_entry: Mapping[str, Any],
    *,
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate a manifest.json mediaEntry locally (schema bounds + portable safety)."""
    if not isinstance(raw_entry, Mapping):
        raise ValueError("media_entries: each entry must be a mapping")
    unknown = set(raw_entry) - _MEDIA_ENTRY_ALLOWED_KEYS
    if unknown:
        raise ValueError("media_entries: unsupported keys: " + ", ".join(sorted(str(k) for k in unknown)))

    mid = _check_media_ref(raw_entry.get("id"), "media.id")
    status = raw_entry.get("status")
    if status not in _VALID_MEDIA_STATUSES:
        raise ValueError(f"media.status: unsupported status {status!r}")

    out: dict[str, Any] = {"id": mid, "status": status}

    if "sha256" in raw_entry and raw_entry["sha256"] is not None:
        out["sha256"] = _check_sha256_hex(raw_entry["sha256"], "media.sha256")
    if "bytes" in raw_entry and raw_entry["bytes"] is not None:
        out["bytes"] = _check_safe_int(raw_entry["bytes"], "media.bytes", minimum=0, maximum=_MAX_SAFE_INT)
    if "mime" in raw_entry and raw_entry["mime"] is not None:
        raw_mime = raw_entry["mime"]
        if not isinstance(raw_mime, str) or not (3 <= len(raw_mime) <= 255):
            raise ValueError("media.mime: expected string with length 3..255")
        clean_mime = _sanitize_portable_text(raw_mime, fallback="", max_len=255, forbidden_prompts=forbidden_prompts)
        if not (3 <= len(clean_mime) <= 255) or clean_mime != raw_mime.strip():
            raise ValueError("media.mime: invalid or unsafe MIME type")
        out["mime"] = clean_mime
    if "duration_ms" in raw_entry and raw_entry["duration_ms"] is not None:
        if not _is_finite_number(raw_entry["duration_ms"]) or float(raw_entry["duration_ms"]) < 0:
            raise ValueError("media.duration_ms: expected finite number >= 0")
        out["duration_ms"] = _round_num(float(raw_entry["duration_ms"]), 6)
    if "sample_rate_hz" in raw_entry and raw_entry["sample_rate_hz"] is not None:
        raw_sr = raw_entry["sample_rate_hz"]
        if not _is_finite_number(raw_sr) or float(raw_sr) < 1.0:
            raise ValueError("media.sample_rate_hz: expected positive finite sample rate >= 1 Hz")
        rounded_sr = _round_num(float(raw_sr), 6)
        if not isinstance(rounded_sr, int) or rounded_sr < 1:
            raise ValueError("media.sample_rate_hz: expected positive integer >= 1 Hz")
        out["sample_rate_hz"] = rounded_sr
    if "channels" in raw_entry and raw_entry["channels"] is not None:
        out["channels"] = _check_safe_int(raw_entry["channels"], "media.channels", minimum=1)
    if "seektable_present" in raw_entry and raw_entry["seektable_present"] is not None:
        if not isinstance(raw_entry["seektable_present"], bool):
            raise ValueError("media.seektable_present: expected boolean")
        out["seektable_present"] = raw_entry["seektable_present"]
    if "path" in raw_entry and raw_entry["path"] is not None:
        raw_path = raw_entry["path"]
        if not isinstance(raw_path, str) or not _EMBEDDED_MEDIA_PATH_RE.fullmatch(raw_path):
            raise ValueError(f"media.path: invalid embedded media path {raw_path!r}")
        out["path"] = raw_path
    if "resolvers" in raw_entry and raw_entry["resolvers"] is not None:
        raw_res = raw_entry["resolvers"]
        if isinstance(raw_res, (str, bytes)) or not isinstance(raw_res, Sequence) or not raw_res:
            raise ValueError("media.resolvers: expected non-empty sequence of resolver URIs")
        resolvers: list[str] = []
        seen_res: set[str] = set()
        for uri in raw_res:
            if not isinstance(uri, str) or len(uri) > 2048 or not _is_safe_public_resolver(uri):
                raise ValueError(f"media.resolvers: unsafe or invalid resolver URI {uri!r}")
            if uri in seen_res:
                raise ValueError(f"media.resolvers: duplicate resolver URI {uri!r}")
            seen_res.add(uri)
            resolvers.append(uri)
        out["resolvers"] = resolvers
    if "absence_kind" in raw_entry and raw_entry["absence_kind"] is not None:
        if raw_entry["absence_kind"] not in _VALID_ABSENCE_KINDS:
            raise ValueError(f"media.absence_kind: invalid value {raw_entry['absence_kind']!r}")
        out["absence_kind"] = raw_entry["absence_kind"]
    if "attributed_to" in raw_entry and raw_entry["attributed_to"] is not None:
        attr = _sanitize_portable_text(
            raw_entry["attributed_to"],
            fallback="",
            max_len=512,
            forbidden_prompts=forbidden_prompts,
        )
        if not attr:
            raise ValueError("media.attributed_to: expected non-empty string")
        out["attributed_to"] = attr
    if "note" in raw_entry and raw_entry["note"] is not None:
        clean_note = _sanitize_portable_text(
            raw_entry["note"],
            fallback="",
            max_len=2048,
            forbidden_prompts=forbidden_prompts,
        )
        if clean_note:
            out["note"] = clean_note
    if "soft_bindings" in raw_entry and raw_entry["soft_bindings"] is not None:
        sb = raw_entry["soft_bindings"]
        if not isinstance(sb, Sequence) or isinstance(sb, (str, bytes)):
            raise ValueError("media.soft_bindings: expected sequence")
        cleaned_sb: list[dict[str, Any]] = []
        for item in sb:
            if not isinstance(item, Mapping):
                raise ValueError("media.soft_bindings: each item must be a mapping")
            if set(item) - {"algorithm", "value", "resolver_uri"}:
                raise ValueError("media.soft_bindings: unsupported keys")
            alg = _sanitize_portable_text(item.get("algorithm"), fallback="", max_len=128, forbidden_prompts=forbidden_prompts)
            val = _sanitize_portable_text(item.get("value"), fallback="", max_len=4096, forbidden_prompts=forbidden_prompts)
            if not alg or not val:
                raise ValueError("media.soft_bindings: algorithm and value are required")
            entry_sb: dict[str, Any] = {"algorithm": alg, "value": val}
            if "resolver_uri" in item and item["resolver_uri"] is not None:
                ruri = item["resolver_uri"]
                if not isinstance(ruri, str) or len(ruri) > 2048 or not _is_safe_public_resolver(ruri):
                    raise ValueError(f"media.soft_bindings.resolver_uri: unsafe URI {ruri!r}")
                entry_sb["resolver_uri"] = ruri
            cleaned_sb.append(entry_sb)
        out["soft_bindings"] = cleaned_sb
    if "ext" in raw_entry and raw_entry["ext"] is not None:
        if not isinstance(raw_entry["ext"], Mapping):
            raise ValueError("media.ext: expected mapping")
        cleaned_ext: dict[str, dict[str, Any]] = {}
        for prof_k, prof_v in raw_entry["ext"].items():
            if not isinstance(prof_k, str) or len(prof_k) > 128 or not _PROFILE_ID_RE.fullmatch(prof_k):
                raise ValueError(f"media.ext: invalid reverse-DNS profile key {prof_k!r}")
            if not isinstance(prof_v, Mapping):
                raise ValueError(f"media.ext[{prof_k!r}]: expected object")
            cleaned_ext[prof_k] = _sanitize_nested_value(prof_v, forbidden_prompts=forbidden_prompts)
        out["ext"] = cleaned_ext

    # Enforce status-specific manifest.schema.json requirements and prohibitions.
    if status == "embedded":
        for req_k in ("sha256", "bytes", "mime", "path"):
            if req_k not in out:
                raise ValueError(f"media (embedded): missing required field {req_k!r}")
        for bad_k in ("absence_kind", "attributed_to", "resolvers"):
            if bad_k in out:
                raise ValueError(f"media (embedded): field {bad_k!r} is forbidden")
        if out["path"].split("/")[2][:64] != out["sha256"]:
            raise ValueError("media (embedded): path digest does not match sha256")
    elif status == "external":
        for req_k in ("sha256", "bytes", "mime", "resolvers"):
            if req_k not in out:
                raise ValueError(f"media (external): missing required field {req_k!r}")
        for bad_k in ("path", "absence_kind", "attributed_to"):
            if bad_k in out:
                raise ValueError(f"media (external): field {bad_k!r} is forbidden")
        for uri in out["resolvers"]:
            if uri.startswith("cas:sha256:") and uri != f"cas:sha256:{out['sha256']}":
                raise ValueError("media (external): cas resolver digest does not match sha256")
    else:
        for req_k in ("absence_kind", "attributed_to"):
            if req_k not in out:
                raise ValueError(f"media ({status}): missing required field {req_k!r}")
        for bad_k in ("path", "resolvers"):
            if bad_k in out:
                raise ValueError(f"media ({status}): field {bad_k!r} is forbidden")
        for sb_item in out.get("soft_bindings", []):
            if "resolver_uri" in sb_item:
                raise ValueError(f"media ({status}): soft_bindings.resolver_uri is forbidden")
        for text, key in _iter_labeled_strings(out):
            if key in ("id", "status", "sha256", "mime", "absence_kind"):
                continue
            if key == "__key__" and text in _MEDIA_ENTRY_ALLOWED_KEYS:
                continue
            if _AUDITUM_RESTRICTED_SCHEME.search(text) or text.lower() in (
                "path",
                "resolvers",
                "resolver_uri",
                "url",
                "uri",
            ):
                raise ValueError(f"media ({status}): restricted descriptor carries unsafe locator text {text!r}")

    _assert_portable_safety(out, forbidden_prompts=forbidden_prompts)
    return out


def _listening_report_has_evidence(report: Any) -> bool:
    """Return True only when a ListeningReport carries actual populated signal analysis."""
    if report is None:
        return False
    if getattr(report, "raw_analysis", None) is not None:
        return True
    tech = getattr(report, "technical", None)
    if tech is None:
        return False
    for num_field in (
        "duration",
        "loudness_rms",
        "peak",
        "spectral_centroid_hz",
        "dominant_pitch_hz",
        "estimated_bpm",
        "pitch_confidence",
        "pitch_detection_confidence",
        "bpm_confidence",
        "rhythmic_regularity",
        "key_confidence",
    ):
        val = getattr(tech, num_field, 0.0)
        if _is_finite_number(val) and float(val) > 0.0:
            return True
    for str_field in (
        "noise_balance",
        "transient_type",
        "pitch_tendency",
        "rhythm",
        "attack_profile",
        "decay_profile",
        "texture",
        "density",
        "dynamic_range",
        "possible_source",
        "recording_quality",
        "dominant_pitch_note",
        "onset_pattern",
        "key_estimate",
    ):
        val = getattr(tech, str_field, "")
        if isinstance(val, str) and val.strip():
            return True
    for list_field in ("harmonic_ratios", "spectral_shape"):
        val = getattr(tech, list_field, None)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) > 0:
            return True
    for bool_field in ("is_noisy", "is_gestural", "contains_speech", "contains_voice"):
        if getattr(tech, bool_field, False) is True:
            return True
    return False


# ── ORAM data extraction ─────────────────────────────────────────────


def _enum_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value.value) if hasattr(value, "value") else str(value)


def _extract_layer_info(
    layer: Layer | Mapping[str, Any],
    *,
    default_sample_rate: int | None = None,
    default_channels: int | None = None,
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    """Normalize an in-memory ``oram.types.Layer`` or ``session.json`` layer dict."""
    if isinstance(layer, Layer):
        slot = _check_safe_int(int(layer.slot) + 1, "layer.slot", minimum=1)
        sample_rate = int(layer.sample_rate or default_sample_rate or 44100)
        channels = int(layer.channels or (layer.buffer.shape[1] if layer.buffer.ndim == 2 else (default_channels or 2)))
        frames = _check_safe_int(int(layer.length_samples), "layer.frames", minimum=0)
        duration = (
            float(layer.duration_seconds)
            if layer.duration_seconds > 0
            else (frames / sample_rate if frames > 0 and sample_rate > 0 else 0.0)
        )
        source_type = _canonical_source_type(layer.source_type)
        is_generated = bool(layer.is_generated or source_type == "generated")
        looper = asdict(layer.looper) if is_dataclass(layer.looper) else {}
        sampler = asdict(layer.sampler) if is_dataclass(layer.sampler) else {}
        effects = [
            eff
            for e in (layer.effects_applied or [])
            if (eff := _canonical_effect(e)) is not None
        ]
        present_fields = {
            "layer_mode",
            "loop_enabled",
            "loop_start_offset",
            "loop_end_offset",
            "frames",
            "speed",
            "reverse",
            "pitch_semitones",
            "volume",
            "pan",
            "inpaint_regions",
            "muted",
            "solo",
        }
        return {
            "slot": slot,
            "layer_id": _safe_identifier(layer.id or f"layer-{slot:03d}", f"layer-{slot:03d}"),
            "name": _sanitize_portable_text(
                layer.name or f"layer_{slot}",
                fallback=f"layer_{slot}",
                max_len=128,
                forbidden_prompts=forbidden_prompts,
            ),
            "take_id": _safe_identifier(layer.take_id, "take") if layer.take_id else None,
            "audio_id": _safe_identifier(layer.audio_id, "audio") if layer.audio_id else None,
            "parent_layer_id": _safe_identifier(layer.parent_layer_id, "parent") if layer.parent_layer_id else None,
            "parent_take_id": _safe_identifier(layer.parent_take_id, "parent_take") if layer.parent_take_id else None,
            "unresolved_parent_layer_id": (
                _safe_identifier(layer.unresolved_parent_layer_id, "unresolved_parent")
                if layer.unresolved_parent_layer_id
                else None
            ),
            "source_type": source_type,
            "layer_mode": _canonical_layer_mode(layer.layer_mode),
            "sample_rate": sample_rate,
            "sample_rate_known": sample_rate > 0,
            "channels": channels,
            "channels_known": channels >= 1,
            "frames": frames,
            "duration_seconds": duration,
            "duration_known": True,
            "muted": bool(layer.muted),
            "solo": bool(layer.solo),
            "volume": float(layer.volume),
            "pan": float(layer.pan),
            "speed": float(layer.speed),
            "reverse": bool(layer.reverse),
            "one_shot": bool(layer.one_shot),
            "pitch_semitones": float(layer.pitch_semitones),
            "filter_type": _canonical_filter_type(layer.filter_type),
            "filter_cutoff_hz": float(layer.filter_cutoff_hz) if _is_finite_number(layer.filter_cutoff_hz) else None,
            "reverb_amount": float(layer.reverb_amount),
            "grain_density": float(layer.grain_density),
            "grain_size_ms": float(layer.grain_size_ms),
            "grain_jitter": float(layer.grain_jitter),
            "looper": looper,
            "sampler": sampler,
            "inpaint_regions": [[int(a), int(b)] for a, b in (layer.inpaint_regions or [])],
            "effects_applied": effects,
            "is_generated": is_generated,
            "generation_depth": _check_safe_int(int(layer.generation_depth), "layer.generation_depth", minimum=0),
            "generation_engine": _canonical_engine(layer.generation_engine) or "auto",
            "engine_provider": _canonical_provider(layer.engine_provider) or "",
            "generation_model": _sanitize_portable_text(
                layer.generation_model,
                fallback="",
                max_len=128,
                forbidden_prompts=forbidden_prompts,
            ),
            "listening_route": _canonical_route(layer.listening_route) or "hybrid",
            "generation_prompt": (
                layer.generation_prompt
                if isinstance(layer.generation_prompt, str) and layer.generation_prompt
                else None
            ),
            "buffer": layer.buffer if not layer.is_empty else None,
            "stem_sha256": None,
            "take_version": _check_safe_int(int(layer.take_version), "layer.take_version", minimum=0),
            "waveform_revision": _check_safe_int(int(layer.waveform_revision), "layer.waveform_revision", minimum=0),
            "is_empty": bool(layer.is_empty),
            "present_fields": present_fields,
            "is_live_layer": True,
        }

    if not isinstance(layer, Mapping):
        raise ValueError("layer: expected oram.types.Layer or session.json layer mapping")

    raw_id = layer.get("id")
    raw_slot = layer.get("slot")
    if _is_int(raw_id) and raw_id >= 1:
        slot = _check_safe_int(raw_id, "layer.id", minimum=1)
    elif _is_int(raw_slot) and raw_slot >= 0:
        slot = _check_safe_int(raw_slot + 1, "layer.slot", minimum=1)
    else:
        slot = 1

    playback = layer.get("playback") if isinstance(layer.get("playback"), Mapping) else {}
    looper_raw = playback.get("looper") if isinstance(playback.get("looper"), Mapping) else (
        layer.get("looper") if isinstance(layer.get("looper"), Mapping) else {}
    )
    sampler_raw = playback.get("sampler") if isinstance(playback.get("sampler"), Mapping) else (
        layer.get("sampler") if isinstance(layer.get("sampler"), Mapping) else {}
    )

    present_fields: set[str] = set()

    def _pick(key: str, default: Any) -> Any:
        if key in playback and playback[key] is not None:
            present_fields.add(key)
            return playback[key]
        if key in layer and layer[key] is not None:
            present_fields.add(key)
            return layer[key]
        return default

    raw_sr = layer.get("sample_rate")
    sample_rate_known = _is_int(raw_sr) and raw_sr > 0
    if sample_rate_known:
        sample_rate = int(raw_sr)
    elif _is_int(default_sample_rate) and default_sample_rate > 0:
        sample_rate = int(default_sample_rate)
        sample_rate_known = True
    else:
        sample_rate = 44100

    raw_ch = layer.get("channels")
    channels_known = _is_int(raw_ch) and raw_ch >= 1
    if channels_known:
        channels = int(raw_ch)
    elif _is_int(default_channels) and default_channels >= 1:
        channels = int(default_channels)
        channels_known = True
    else:
        channels = 2

    raw_frames = layer.get("frames")
    frames = _check_safe_int(int(raw_frames), "layer.frames", minimum=0) if _is_int(raw_frames) else 0
    if _is_int(raw_frames):
        present_fields.add("frames")

    raw_dur = layer.get("duration_seconds")
    duration_known = _is_finite_number(raw_dur) and float(raw_dur) >= 0.0
    if duration_known:
        duration = float(raw_dur)
    elif frames > 0 and sample_rate_known and sample_rate > 0:
        duration = frames / sample_rate
        duration_known = True
    else:
        duration = 0.0

    layer_mode_raw = _pick("layer_mode", None)
    layer_mode = _canonical_layer_mode(layer_mode_raw) if layer_mode_raw is not None else "recorder"
    muted_raw = layer.get("muted")
    if isinstance(muted_raw, bool):
        present_fields.add("muted")
    muted = bool(muted_raw) if isinstance(muted_raw, bool) else False
    solo = bool(_pick("solo", False))
    volume = float(_pick("volume", 1.0)) if _is_finite_number(playback.get("volume", layer.get("volume"))) else 1.0
    pan = float(_pick("pan", 0.0)) if _is_finite_number(playback.get("pan", layer.get("pan"))) else 0.0
    speed = float(_pick("speed", 1.0)) if _is_finite_number(playback.get("speed", layer.get("speed"))) else 1.0
    reverse = bool(_pick("reverse", False))
    one_shot = bool(_pick("one_shot", False))
    pitch_semitones = (
        float(_pick("pitch_semitones", 0.0))
        if _is_finite_number(playback.get("pitch_semitones", layer.get("pitch_semitones")))
        else 0.0
    )

    if "enabled" in looper_raw and isinstance(looper_raw["enabled"], bool):
        present_fields.add("loop_enabled")
    if "start_offset" in looper_raw and _is_int(looper_raw["start_offset"]):
        present_fields.add("loop_start_offset")
    if "end_offset" in looper_raw and _is_int(looper_raw["end_offset"]):
        present_fields.add("loop_end_offset")
    if "inpaint_regions" in layer and layer["inpaint_regions"] is not None:
        present_fields.add("inpaint_regions")

    source_type = _canonical_source_type(layer.get("source_type"))
    is_generated = bool(layer.get("is_generated") or source_type == "generated")
    raw_sha = layer.get("sha256")
    stem_sha = raw_sha if isinstance(raw_sha, str) and _SHA256_HEX_RE.fullmatch(raw_sha) else None
    raw_prompt = layer.get("generation_prompt")
    prompt = raw_prompt if isinstance(raw_prompt, str) and raw_prompt else None
    raw_effects = layer.get("effects") if layer.get("effects") is not None else layer.get("effects_applied", [])
    effects = [
        eff
        for e in (raw_effects or [])
        if (eff := _canonical_effect(e)) is not None
    ]

    filter_cutoff_raw = playback.get("filter_cutoff_hz", layer.get("filter_cutoff_hz"))
    return {
        "slot": slot,
        "layer_id": _safe_identifier(layer.get("layer_id") or f"layer-{slot:03d}", f"layer-{slot:03d}"),
        "name": _sanitize_portable_text(
            layer.get("name") or f"layer_{slot}",
            fallback=f"layer_{slot}",
            max_len=128,
            forbidden_prompts=forbidden_prompts,
        ),
        "take_id": _safe_identifier(layer["take_id"], "take") if layer.get("take_id") else None,
        "audio_id": _safe_identifier(layer["audio_id"], "audio") if layer.get("audio_id") else None,
        "parent_layer_id": _safe_identifier(layer["parent_layer_id"], "parent") if layer.get("parent_layer_id") else None,
        "parent_take_id": _safe_identifier(layer["parent_take_id"], "parent_take") if layer.get("parent_take_id") else None,
        "unresolved_parent_layer_id": (
            _safe_identifier(layer["unresolved_parent_layer_id"], "unresolved_parent")
            if layer.get("unresolved_parent_layer_id")
            else None
        ),
        "source_type": source_type,
        "layer_mode": layer_mode,
        "sample_rate": sample_rate,
        "sample_rate_known": sample_rate_known,
        "channels": channels,
        "channels_known": channels_known,
        "frames": frames,
        "duration_seconds": duration,
        "duration_known": duration_known,
        "muted": muted,
        "solo": solo,
        "volume": volume,
        "pan": pan,
        "speed": speed,
        "reverse": reverse,
        "one_shot": one_shot,
        "pitch_semitones": pitch_semitones,
        "filter_type": _canonical_filter_type(playback.get("filter_type", layer.get("filter_type"))),
        "filter_cutoff_hz": float(filter_cutoff_raw) if _is_finite_number(filter_cutoff_raw) else None,
        "reverb_amount": float(playback.get("reverb_amount", layer.get("reverb_amount", 0.0)))
        if _is_finite_number(playback.get("reverb_amount", layer.get("reverb_amount")))
        else 0.0,
        "grain_density": float(playback.get("grain_density", layer.get("grain_density", 0.0)))
        if _is_finite_number(playback.get("grain_density", layer.get("grain_density")))
        else 0.0,
        "grain_size_ms": float(playback.get("grain_size_ms", layer.get("grain_size_ms", 120.0)))
        if _is_finite_number(playback.get("grain_size_ms", layer.get("grain_size_ms")))
        else 120.0,
        "grain_jitter": float(playback.get("grain_jitter", layer.get("grain_jitter", 0.0)))
        if _is_finite_number(playback.get("grain_jitter", layer.get("grain_jitter")))
        else 0.0,
        "looper": dict(looper_raw),
        "sampler": dict(sampler_raw),
        "inpaint_regions": [[int(a), int(b)] for a, b in (layer.get("inpaint_regions") or [])],
        "effects_applied": effects,
        "is_generated": is_generated,
        "generation_depth": _check_safe_int(int(layer.get("generation_depth") or 0), "layer.generation_depth", minimum=0),
        "generation_engine": _canonical_engine(layer.get("generation_engine")) or "auto",
        "engine_provider": _canonical_provider(layer.get("engine_provider")) or "",
        "generation_model": _sanitize_portable_text(
            layer.get("generation_model"),
            fallback="",
            max_len=128,
            forbidden_prompts=forbidden_prompts,
        ),
        "listening_route": _canonical_route(layer.get("listening_route")) or "hybrid",
        "generation_prompt": prompt,
        "buffer": None,
        "stem_sha256": stem_sha,
        "take_version": _check_safe_int(int(layer["take_version"]), "layer.take_version", minimum=0)
        if _is_int(layer.get("take_version"))
        else None,
        "waveform_revision": _check_safe_int(int(layer["waveform_revision"]), "layer.waveform_revision", minimum=0)
        if _is_int(layer.get("waveform_revision"))
        else None,
        "is_empty": frames == 0 and duration == 0.0 and not layer.get("take_id") and not stem_sha,
        "present_fields": present_fields,
        "is_live_layer": False,
    }


def _extract_session_meta(
    session: OramSession | Mapping[str, Any] | None,
    *,
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    if session is None:
        return {}
    if isinstance(session, OramSession):
        return {
            "session_id": _safe_identifier(session.id, "oram_session", forbidden_prompts=forbidden_prompts),
            "scene": _sanitize_portable_text(
                session.scene,
                fallback="oram_session",
                max_len=256,
                forbidden_prompts=forbidden_prompts,
            ),
            "created_at": _format_rfc3339_utc(session.created_at, "session.created_at"),
            "sample_rate": int(session.sample_rate or 44100),
            "sample_rate_known": bool(session.sample_rate and session.sample_rate > 0),
            "bpm": float(session.bpm) if _is_finite_number(session.bpm) else None,
            "mode": _canonical_session_mode(session.mode),
            "edit_revision": _check_safe_int(int(session.edit_revision), "session.edit_revision", minimum=0),
            "schema_version": "3.0",
        }
    if isinstance(session, Mapping):
        raw_id = session.get("session") or session.get("id") or "oram_session"
        raw_date = session.get("date") or session.get("created_at") or session.get("saved_at")
        raw_bpm = session.get("bpm")
        raw_sr = session.get("sample_rate")
        sr_known = _is_int(raw_sr) and raw_sr > 0
        return {
            "session_id": _safe_identifier(raw_id, "oram_session", forbidden_prompts=forbidden_prompts),
            "scene": _sanitize_portable_text(
                session.get("scene") or raw_id,
                fallback="oram_session",
                max_len=256,
                forbidden_prompts=forbidden_prompts,
            ),
            "created_at": _format_rfc3339_utc(raw_date, "session.date") if raw_date else _format_rfc3339_utc(None),
            "sample_rate": int(raw_sr) if sr_known else 44100,
            "sample_rate_known": sr_known,
            "bpm": float(raw_bpm) if _is_finite_number(raw_bpm) else None,
            "mode": _canonical_session_mode(session.get("mode")),
            "edit_revision": _check_safe_int(int(session.get("edit_revision") or 0), "session.edit_revision", minimum=0),
            "schema_version": _safe_identifier(session.get("schema_version") or "3.0", "3.0", max_len=32),
        }
    raise ValueError("session: expected OramSession, mapping, or None")


def _build_oram_layer_ext(
    info: dict[str, Any],
    session_meta: dict[str, Any],
    *,
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    present = info["present_fields"]
    ext: dict[str, Any] = {
        "slot": info["slot"],
        "layer_id": info["layer_id"],
        "name": info["name"],
        "source_type": info["source_type"],
        "generation_depth": info["generation_depth"],
    }
    if "layer_mode" in present:
        ext["layer_mode"] = info["layer_mode"]
    if "frames" in present:
        ext["frames"] = info["frames"]
    if info["duration_known"]:
        ext["duration_seconds"] = _round_num(info["duration_seconds"], 6)
    if "muted" in present:
        ext["muted"] = info["muted"]
    if "solo" in present:
        ext["solo"] = info["solo"]
    if info["take_id"]:
        ext["take_id"] = info["take_id"]
    if info["audio_id"]:
        ext["audio_id"] = info["audio_id"]
    if info["parent_layer_id"]:
        ext["parent_layer_id"] = info["parent_layer_id"]
    if info["parent_take_id"]:
        ext["parent_take_id"] = info["parent_take_id"]
    if info["unresolved_parent_layer_id"]:
        ext["unresolved_parent_layer_id"] = info["unresolved_parent_layer_id"]
    if info["looper"]:
        ext["looper"] = _sanitize_nested_value(info["looper"], forbidden_prompts=forbidden_prompts)
    if info["sampler"]:
        ext["sampler"] = _sanitize_nested_value(info["sampler"], forbidden_prompts=forbidden_prompts)
    if info["inpaint_regions"]:
        ext["inpaint_regions"] = info["inpaint_regions"]
    if info["effects_applied"]:
        ext["effects_applied"] = list(info["effects_applied"])
    if info["stem_sha256"]:
        ext["stem_sha256"] = info["stem_sha256"]
    if session_meta.get("session_id"):
        ext["session_id"] = session_meta["session_id"]
    if session_meta.get("bpm") is not None:
        ext["bpm"] = _round_num(session_meta["bpm"], 3)
    if "edit_revision" in session_meta:
        ext["edit_revision"] = int(session_meta["edit_revision"])
    return ext


# ── Core layer builders ──────────────────────────────────────────────


def layer_to_encounter_layer(
    layer: Layer | Mapping[str, Any],
    *,
    session: OramSession | Mapping[str, Any] | None = None,
    created_at: datetime | str | None = None,
    occurred_at: datetime | str | None = None,
    time_zone: str | None = None,
    media_ref: str | None = None,
    media_sha256: str | None = None,
    media_byte_length: int | None = None,
    media_mime_type: str | None = None,
    media_absence: Mapping[str, Any] | None = None,
    subject: str | None = None,
    setting: str | None = None,
    capture_notes: str | None = None,
    forbidden_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert an ORAM layer/take into a schema-valid ``auditum.layer/1`` ``encounter``."""
    prompts = _collect_known_prompts(layer, session, forbidden_prompts=forbidden_prompts)
    session_meta = _extract_session_meta(session, forbidden_prompts=prompts)
    info = _extract_layer_info(
        layer,
        default_sample_rate=session_meta["sample_rate"] if session_meta.get("sample_rate_known") else None,
        forbidden_prompts=prompts,
    )
    ts = _format_rfc3339_utc(created_at or session_meta.get("created_at"), "created_at")

    if subject is not None:
        resolved_subject = _sanitize_portable_text(
            subject,
            fallback="",
            max_len=2048,
            forbidden_prompts=prompts,
        )
        if not resolved_subject:
            raise ValueError("subject: must not be empty after sanitization")
    else:
        scene = session_meta.get("scene")
        base_subject = f"ORAM slot {info['slot']} ({info['name']}, {info['source_type']})"
        if scene:
            base_subject = f"{base_subject} in session {scene}"
        resolved_subject = _sanitize_portable_text(
            base_subject,
            fallback=f"ORAM slot {info['slot']}",
            max_len=2048,
            forbidden_prompts=prompts,
        )

    software_str = _sanitize_portable_text(
        f"oram/{_safe_identifier(ORAM_VERSION, '0.0.0', max_len=128)}",
        fallback="oram/0.0.0",
        max_len=256,
        forbidden_prompts=prompts,
    )
    capture_apparatus: dict[str, Any] = {"software": software_str}
    if info["sample_rate_known"] and info["sample_rate"] > 0:
        capture_apparatus["sample_rate_hz"] = info["sample_rate"]
    if info["channels_known"] and info["channels"] >= 1:
        capture_apparatus["channels"] = info["channels"]
    raw_notes = capture_notes
    if raw_notes is None and "layer_mode" in info["present_fields"]:
        raw_notes = f"ORAM {info['layer_mode']} slot {info['slot']} ({info['source_type']})"
    if raw_notes is not None:
        clean_cap_notes = _sanitize_portable_text(
            raw_notes,
            fallback="",
            max_len=2048,
            forbidden_prompts=prompts,
        )
        if clean_cap_notes:
            capture_apparatus["notes"] = clean_cap_notes

    encounter: dict[str, Any] = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "encounter",
        "parent_ids": [],
        "created_at": ts,
        "subject": resolved_subject,
        "capture_apparatus": capture_apparatus,
        "ext": {ORAM_AUDITUM_PROFILE_ID: _build_oram_layer_ext(info, session_meta, forbidden_prompts=prompts)},
    }

    if occurred_at is not None:
        encounter["occurred_at"] = _format_rfc3339_utc(occurred_at, "occurred_at")
    if time_zone is not None:
        tz = _sanitize_portable_text(time_zone, fallback="", max_len=128, forbidden_prompts=prompts)
        if not tz:
            raise ValueError("time_zone: expected non-empty IANA time zone")
        encounter["time_zone"] = tz
    if setting is not None:
        clean_setting = _sanitize_portable_text(setting, fallback="", max_len=256, forbidden_prompts=prompts)
        if clean_setting:
            encounter["environment"] = {"setting": clean_setting}

    if media_ref is not None:
        mid = _check_media_ref(media_ref, "media_ref")
        encounter["media_refs"] = [mid]
        if media_sha256 is not None or media_byte_length is not None or media_mime_type is not None:
            if media_sha256 is None or media_byte_length is None or media_mime_type is None:
                raise ValueError("media_bindings require media_sha256, media_byte_length, and media_mime_type together")
            checked_bytes = _check_safe_int(media_byte_length, "media_byte_length", minimum=0, maximum=_MAX_SAFE_INT)
            mime = _sanitize_portable_text(media_mime_type, fallback="", max_len=255, forbidden_prompts=prompts)
            if len(mime) < 3:
                raise ValueError("media_mime_type: expected valid MIME type")
            encounter["media_bindings"] = [
                {
                    "media_id": mid,
                    "sha256": _check_sha256_hex(media_sha256, "media_sha256"),
                    "byte_length": checked_bytes,
                    "mime_type": mime,
                }
            ]
    elif media_absence is not None:
        ak = media_absence.get("absence_kind")
        if ak not in _VALID_ABSENCE_KINDS:
            raise ValueError(f"media_absence.absence_kind: invalid value {ak!r}")
        attr = _sanitize_portable_text(
            media_absence.get("attributed_to"),
            fallback="",
            max_len=512,
            forbidden_prompts=prompts,
        )
        if not attr:
            raise ValueError("media_absence.attributed_to: required non-empty string")
        absence_obj: dict[str, Any] = {"absence_kind": ak, "attributed_to": attr}
        if media_absence.get("note"):
            clean_note = _sanitize_portable_text(
                media_absence["note"],
                fallback="",
                max_len=2048,
                forbidden_prompts=prompts,
            )
            if clean_note:
                absence_obj["note"] = clean_note
        encounter["media_absence"] = absence_obj
    else:
        encounter["media_absence"] = {
            "absence_kind": "not_retained",
            "attributed_to": "oram-metadata-export",
            "note": "Exported from ORAM session metadata without embedded audio payload.",
        }

    _assert_portable_safety(encounter, forbidden_prompts=prompts)
    _validate_with_optional_auditum(encounter, "layer")
    return encounter


def _measured_event(
    label: str,
    value: Any,
    unit: str,
    *,
    confidence: float | None = None,
    confidence_kind: str = "not_provided",
    notes: str | None = None,
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    clean_val = (
        _sanitize_portable_text(value, fallback="unspecified", max_len=512, forbidden_prompts=forbidden_prompts)
        if isinstance(value, str)
        else (_round_num(value, 6) if isinstance(value, float) else value)
    )
    ev: dict[str, Any] = {
        "label": _sanitize_portable_text(label, fallback="metric", max_len=1024, forbidden_prompts=forbidden_prompts),
        "value": clean_val,
        "value_status": "known",
        "unit": _sanitize_portable_text(unit, fallback="unit", max_len=64, forbidden_prompts=forbidden_prompts),
        "confidence_kind": confidence_kind,
        "basis": "measured",
    }
    if confidence is not None:
        ev["confidence"] = _round_num(max(0.0, min(1.0, float(confidence))), 4)
    if notes:
        clean_notes = _sanitize_portable_text(notes, fallback="", max_len=4096, forbidden_prompts=forbidden_prompts)
        if clean_notes:
            ev["notes"] = clean_notes
    return ev


def _inferred_event(
    label: str,
    value: Any,
    unit: str,
    *,
    basis: str = "inferred",
    confidence: float | None = None,
    confidence_kind: str = "not_provided",
    uncertainty: str | None = None,
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "label": _sanitize_portable_text(label, fallback="metric", max_len=1024, forbidden_prompts=forbidden_prompts),
        "value": _sanitize_portable_text(value, fallback="unspecified", max_len=512, forbidden_prompts=forbidden_prompts)
        if isinstance(value, str)
        else (_round_num(value, 6) if isinstance(value, float) else value),
        "value_status": "known",
        "unit": _sanitize_portable_text(unit, fallback="unit", max_len=64, forbidden_prompts=forbidden_prompts),
        "confidence_kind": confidence_kind,
        "basis": basis,
    }
    if confidence is not None:
        ev["confidence"] = _round_num(max(0.0, min(1.0, float(confidence))), 4)
    if uncertainty:
        clean_unc = _sanitize_portable_text(uncertainty, fallback="", max_len=1024, forbidden_prompts=forbidden_prompts)
        if clean_unc:
            ev["uncertainty"] = clean_unc
    return ev


def _unknown_event(
    label: str,
    absence_reason: str,
    *,
    status: str = "unknown",
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "label": _sanitize_portable_text(label, fallback="metric", max_len=1024, forbidden_prompts=forbidden_prompts),
        "value_status": status,
        "absence_reason": _sanitize_portable_text(
            absence_reason,
            fallback="Value undetermined.",
            max_len=1024,
            forbidden_prompts=forbidden_prompts,
        ),
        "confidence_kind": "not_provided",
        "basis": "undetermined",
    }


def _extract_midi_events(
    midi_metrics: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    forbidden_prompts: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Summarize MIDI telemetry mapping or sequence of MIDI message dicts into measured events."""
    events: list[dict[str, Any]] = []
    if isinstance(midi_metrics, Mapping):
        summary = dict(midi_metrics)
    elif isinstance(midi_metrics, Sequence) and not isinstance(midi_metrics, (str, bytes)):
        msgs = [m for m in midi_metrics if isinstance(m, Mapping)]
        channels = sorted({int(m["channel"]) for m in msgs if _is_int(m.get("channel"))})
        notes = [int(m["note"]) for m in msgs if _is_int(m.get("note"))]
        velocities = [int(m["velocity"]) for m in msgs if _is_int(m.get("velocity"))]
        cc_nums = sorted({int(m["cc"]) for m in msgs if _is_int(m.get("cc"))})
        note_count = sum(1 for m in msgs if str(m.get("type", "")).startswith("note"))
        cc_count = sum(1 for m in msgs if str(m.get("type", "")) in ("cc", "control_change"))
        summary = {
            "event_count": len(msgs),
            "note_count": note_count,
            "cc_count": cc_count,
            "channels": channels,
            "cc_numbers": cc_nums,
        }
        if notes:
            summary["note_min"] = min(notes)
            summary["note_max"] = max(notes)
        if velocities:
            summary["velocity_mean"] = sum(velocities) / len(velocities)
    else:
        raise ValueError("midi_metrics: expected mapping or sequence of MIDI message mappings")

    int_units = {
        "event_count": "events",
        "note_count": "notes",
        "cc_count": "messages",
        "note_min": "midi_note",
        "note_max": "midi_note",
        "active_voices": "voices",
    }
    float_units = {
        "clock_bpm": "bpm",
        "velocity_mean": "midi_velocity",
        "note_density_hz": "notes/s",
    }
    for key, unit in int_units.items():
        val = summary.get(key)
        if _is_int(val):
            events.append(_measured_event(key, val, unit, forbidden_prompts=forbidden_prompts))
    for key, unit in float_units.items():
        val = summary.get(key)
        if _is_finite_number(val):
            events.append(_measured_event(key, float(val), unit, forbidden_prompts=forbidden_prompts))
    for key, unit in (("channels", "midi_channels"), ("cc_numbers", "midi_cc")):
        val = summary.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            clean_ints = [int(x) for x in val if _is_int(x)]
            events.append(_measured_event(key, clean_ints, unit, forbidden_prompts=forbidden_prompts))
    backend = summary.get("backend")
    if isinstance(backend, str) and backend.strip():
        events.append(
            _measured_event(
                "backend",
                _safe_identifier(backend, "unknown", max_len=64, forbidden_prompts=forbidden_prompts),
                "label",
                forbidden_prompts=forbidden_prompts,
            )
        )
    return events


def analysis_to_observation_layer(
    layer: Layer | Mapping[str, Any],
    *,
    parent_ids: Sequence[str],
    created_at: datetime | str | None = None,
    session: OramSession | Mapping[str, Any] | None = None,
    analysis: Any = None,
    musical_features: Any = None,
    listening_report: Any = None,
    midi_metrics: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    loop_metrics: Mapping[str, Any] | None = None,
    media_ref: str | None = None,
    submitted_sha256: str | None = None,
    time_basis: str = "unanchored",
    context_policy: str = "independent",
    context_layer_ids: Sequence[str] | None = None,
    orientation_sha256: str | None = None,
    include_interpretive_route_fields: bool = False,
    listener_id: str = "oram-ears-telemetry",
    listener_label: str = "ORAM automated audio, loop, and MIDI telemetry",
    forbidden_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Map ORAM audio DSP, musical features, loop state, and MIDI metrics to ``observation``.

    Always sets ``claim_permissions.heard_allowed = False`` for automated telemetry
    and analysis passes so machine measurements are never conflated with embodied
    human audition. Never fabricates ``binding_basis: "verified"``, waveform
    ``input_rendition``, or ``value_status: "known"`` for missing metadata fields.
    """
    validated_parents = _check_sha256_ref_list(parent_ids, "parent_ids", min_items=1)
    ts = _format_rfc3339_utc(created_at, "created_at")

    if time_basis not in _VALID_TIME_BASES:
        raise ValueError(f"time_basis: unsupported value {time_basis!r}")
    if media_ref is not None:
        _check_media_ref(media_ref, "media_ref")
    elif time_basis == "media_offset_ms":
        raise ValueError("media_ref is required when time_basis is 'media_offset_ms'")

    if context_policy not in _VALID_CONTEXT_POLICIES:
        raise ValueError(f"context_policy: unsupported value {context_policy!r}")
    validated_context_ids = (
        _check_sha256_ref_list(context_layer_ids, "context_layer_ids", min_items=0)
        if context_layer_ids is not None
        else []
    )
    if context_policy == "independent" and validated_context_ids:
        raise ValueError("context_layer_ids must be empty when context_policy is 'independent'")
    if context_policy == "informed" and not validated_context_ids:
        raise ValueError("context_layer_ids must be non-empty when context_policy is 'informed'")

    prompts = _collect_known_prompts(layer, session, forbidden_prompts=forbidden_prompts)
    session_meta = _extract_session_meta(session, forbidden_prompts=prompts)
    info = _extract_layer_info(
        layer,
        default_sample_rate=session_meta["sample_rate"] if session_meta.get("sample_rate_known") else None,
        forbidden_prompts=prompts,
    )

    # Extract AnalysisResult if supplied, from listening_report, or on demand from live buffer.
    resolved_analysis: Any = analysis
    if resolved_analysis is None and listening_report is not None and getattr(listening_report, "raw_analysis", None) is not None:
        resolved_analysis = listening_report.raw_analysis
    if resolved_analysis is None and info["buffer"] is not None:
        from oram.ears.analyzer import analyze_buffer

        resolved_analysis = analyze_buffer(info["buffer"], info["sample_rate"])

    resolved_mf: Any = musical_features
    if resolved_mf is None and info["buffer"] is not None and listening_report is None:
        from oram.ears.musical_features import extract_musical_features

        resolved_mf = extract_musical_features(info["buffer"], info["sample_rate"])

    report_has_evidence = _listening_report_has_evidence(listening_report)
    audio_processed = bool(
        info["buffer"] is not None
        or resolved_analysis is not None
        or resolved_mf is not None
        or report_has_evidence
    )

    tiers: list[dict[str, Any]] = []
    has_interpreted = False
    has_speculative = False

    # 1. Audio DSP metrics tier
    if resolved_analysis is not None:
        a = asdict(resolved_analysis) if is_dataclass(resolved_analysis) else dict(resolved_analysis)
        audio_events: list[dict[str, Any]] = []
        scalar_specs = [
            ("rms", "amplitude_rms"),
            ("peak", "amplitude_peak"),
            ("crest_factor", "ratio"),
            ("spectral_centroid_hz", "Hz"),
            ("spectral_flatness", "ratio"),
            ("spectral_rolloff_hz", "Hz"),
            ("zero_crossing_rate", "crossings/s"),
            ("onset_density", "onsets/s"),
            ("dynamic_range_db", "dB"),
            ("silence_ratio", "ratio"),
            ("mono_retention", "ratio"),
            ("low_energy", "ratio"),
            ("mid_energy", "ratio"),
            ("high_energy", "ratio"),
        ]
        for field_name, unit in scalar_specs:
            val = a.get(field_name)
            if _is_finite_number(val):
                audio_events.append(_measured_event(field_name, float(val), unit, forbidden_prompts=prompts))
        fatigue = a.get("fatigue_seconds")
        if _is_finite_number(fatigue):
            audio_events.append(
                _inferred_event(
                    "repetition_fatigue_seconds",
                    float(fatigue),
                    "s",
                    uncertainty="Autocorrelation heuristic between buffer halves.",
                    forbidden_prompts=prompts,
                )
            )
        if audio_events:
            tiers.append(
                {
                    "name": "oram.audio_metrics",
                    "description": "Deterministic local DSP measurements over the layer buffer.",
                    "events": audio_events,
                }
            )

    # 2. Musical features tier (from MusicalFeatures or TechnicalReport)
    mf_dict: dict[str, Any] | None = None
    if resolved_mf is not None:
        mf_dict = asdict(resolved_mf) if is_dataclass(resolved_mf) else dict(resolved_mf)
    elif report_has_evidence and getattr(listening_report, "technical", None) is not None:
        tech = listening_report.technical
        mf_dict = {
            "pitch_hz": tech.dominant_pitch_hz,
            "pitch_note": tech.dominant_pitch_note,
            "pitch_confidence": tech.pitch_detection_confidence,
            "bpm": tech.estimated_bpm,
            "bpm_confidence": tech.bpm_confidence,
            "harmonic_ratios": list(tech.harmonic_ratios),
            "spectral_shape": list(tech.spectral_shape),
            "onset_grid": tech.onset_pattern,
            "key_estimate": tech.key_estimate,
            "key_confidence": tech.key_confidence,
        }

    if mf_dict is not None:
        mf_events: list[dict[str, Any]] = []
        pitch_hz = mf_dict.get("pitch_hz", 0.0)
        pitch_conf = mf_dict.get("pitch_confidence", 0.0)
        if _is_finite_number(pitch_hz) and float(pitch_hz) > 0.0:
            mf_events.append(
                _measured_event(
                    "dominant_pitch_hz",
                    float(pitch_hz),
                    "Hz",
                    confidence=float(pitch_conf) if _is_finite_number(pitch_conf) else None,
                    confidence_kind="uncalibrated_score" if _is_finite_number(pitch_conf) else "not_provided",
                    forbidden_prompts=prompts,
                )
            )
            note_name = mf_dict.get("pitch_note")
            if isinstance(note_name, str) and note_name:
                mf_events.append(
                    _inferred_event(
                        "dominant_pitch_note",
                        note_name,
                        "note",
                        confidence=float(pitch_conf) if _is_finite_number(pitch_conf) else None,
                        confidence_kind="uncalibrated_score" if _is_finite_number(pitch_conf) else "not_provided",
                        forbidden_prompts=prompts,
                    )
                )
        else:
            mf_events.append(
                _unknown_event(
                    "dominant_pitch_hz",
                    "No convincing periodic fundamental detected above threshold.",
                    forbidden_prompts=prompts,
                )
            )

        bpm = mf_dict.get("bpm", 0.0)
        bpm_conf = mf_dict.get("bpm_confidence", 0.0)
        if _is_finite_number(bpm) and float(bpm) > 0.0:
            mf_events.append(
                _inferred_event(
                    "estimated_bpm",
                    float(bpm),
                    "bpm",
                    confidence=float(bpm_conf) if _is_finite_number(bpm_conf) else None,
                    confidence_kind="uncalibrated_score" if _is_finite_number(bpm_conf) else "not_provided",
                    uncertainty="Onset autocorrelation estimate across 40 to 220 BPM.",
                    forbidden_prompts=prompts,
                )
            )
        else:
            mf_events.append(
                _unknown_event(
                    "estimated_bpm",
                    "Insufficient onset periodicity for tempo estimation.",
                    forbidden_prompts=prompts,
                )
            )

        key_est = mf_dict.get("key_estimate")
        key_conf = mf_dict.get("key_confidence", 0.0)
        if isinstance(key_est, str) and key_est:
            mf_events.append(
                _inferred_event(
                    "key_estimate",
                    key_est,
                    "musical_key",
                    confidence=float(key_conf) if _is_finite_number(key_conf) else None,
                    confidence_kind="uncalibrated_score" if _is_finite_number(key_conf) else "not_provided",
                    uncertainty="Krumhansl-Schmuckler chroma correlation heuristic.",
                    forbidden_prompts=prompts,
                )
            )
        else:
            mf_events.append(
                _unknown_event(
                    "key_estimate",
                    "Spectrum did not support a stable major or minor key profile.",
                    forbidden_prompts=prompts,
                )
            )

        onset_grid = mf_dict.get("onset_grid")
        if onset_grid is not None and onset_grid != "":
            validated_grid, grid_unit = _validate_onset_grid(onset_grid)
            mf_events.append(
                _measured_event("onset_grid", validated_grid, grid_unit, forbidden_prompts=prompts)
            )
        harmonics = mf_dict.get("harmonic_ratios")
        if isinstance(harmonics, Sequence) and not isinstance(harmonics, (str, bytes)) and harmonics:
            mf_events.append(
                _measured_event(
                    "harmonic_ratios",
                    [_round_num(float(h), 4) for h in harmonics if _is_finite_number(h)],
                    "ratio_list",
                    forbidden_prompts=prompts,
                )
            )
        spec_shape = mf_dict.get("spectral_shape")
        if isinstance(spec_shape, Sequence) and not isinstance(spec_shape, (str, bytes)) and spec_shape:
            mf_events.append(
                _measured_event(
                    "spectral_shape_8band",
                    [_round_num(float(s), 6) for s in spec_shape if _is_finite_number(s)],
                    "band_energy_ratio",
                    forbidden_prompts=prompts,
                )
            )

        tiers.append(
            {
                "name": "oram.musical_features",
                "description": "Automated pitch, tempo, harmonic, spectral envelope, and key heuristics.",
                "events": mf_events,
            }
        )

    # 3. Loop and playback telemetry tier — emit "known" ONLY for genuinely present fields.
    present = set(info["present_fields"])
    looper = dict(info["looper"])
    if isinstance(loop_metrics, Mapping):
        for k, v in loop_metrics.items():
            if v is not None:
                looper[k] = v
                if k == "enabled" and isinstance(v, bool):
                    present.add("loop_enabled")
                elif k == "start_offset" and _is_int(v):
                    present.add("loop_start_offset")
                elif k == "end_offset" and _is_int(v):
                    present.add("loop_end_offset")

    loop_events: list[dict[str, Any]] = []

    def _emit_or_unavailable(field_key: str, label: str, value: Any, unit: str) -> None:
        if field_key in present:
            loop_events.append(_measured_event(label, value, unit, forbidden_prompts=prompts))
        else:
            loop_events.append(
                _unknown_event(
                    label,
                    f"{label} was not present in source layer metadata.",
                    status="unavailable",
                    forbidden_prompts=prompts,
                )
            )

    _emit_or_unavailable("layer_mode", "layer_mode", info["layer_mode"], "mode")
    _emit_or_unavailable("loop_enabled", "loop_enabled", bool(looper.get("enabled", False)), "boolean")
    _emit_or_unavailable("loop_start_offset", "loop_start_offset", int(looper.get("start_offset", 0) or 0), "samples")
    _emit_or_unavailable("loop_end_offset", "loop_end_offset", int(looper.get("end_offset", 0) or 0), "samples")

    if "frames" in present and "loop_start_offset" in present and "loop_end_offset" in present:
        loop_start = int(looper.get("start_offset", 0) or 0)
        raw_end = int(looper.get("end_offset", 0) or 0)
        effective_end = raw_end if raw_end > 0 else info["frames"]
        loop_span_frames = max(0, effective_end - loop_start) if info["frames"] > 0 else 0
        loop_events.append(_measured_event("loop_span_frames", loop_span_frames, "samples", forbidden_prompts=prompts))
        if info["sample_rate_known"] and info["sample_rate"] > 0 and loop_span_frames > 0:
            loop_events.append(
                _measured_event(
                    "loop_span_ms",
                    round((loop_span_frames / info["sample_rate"]) * 1000.0, 3),
                    "ms",
                    forbidden_prompts=prompts,
                )
            )
    else:
        loop_events.append(
            _unknown_event(
                "loop_span_frames",
                "Both loop_start_offset and loop_end_offset (plus frames) must be present in source layer metadata.",
                status="unavailable",
                forbidden_prompts=prompts,
            )
        )

    _emit_or_unavailable("speed", "speed", info["speed"], "ratio")
    _emit_or_unavailable("reverse", "reverse", info["reverse"], "boolean")
    _emit_or_unavailable("pitch_semitones", "pitch_semitones", info["pitch_semitones"], "semitones")
    _emit_or_unavailable("volume", "volume", info["volume"], "gain_linear")
    _emit_or_unavailable("pan", "pan", info["pan"], "pan_norm")
    _emit_or_unavailable("inpaint_regions", "inpaint_region_count", len(info["inpaint_regions"]), "count")

    bpm_val = looper.get("bpm", session_meta.get("bpm"))
    if _is_finite_number(bpm_val) and float(bpm_val) > 0:
        loop_events.append(_measured_event("session_bpm", float(bpm_val), "bpm", forbidden_prompts=prompts))
    else:
        loop_events.append(
            _unknown_event(
                "session_bpm",
                "No explicit session BPM was set.",
                status="not_applicable",
                forbidden_prompts=prompts,
            )
        )

    tiers.append(
        {
            "name": "oram.loop_telemetry",
            "description": "Measured ORAM looper, sampler, and playback control state.",
            "events": loop_events,
        }
    )

    # 4. MIDI telemetry tier (optional)
    if midi_metrics is not None:
        midi_events = _extract_midi_events(midi_metrics, forbidden_prompts=prompts)
        if midi_events:
            tiers.append(
                {
                    "name": "oram.midi_telemetry",
                    "description": "Automated MIDI control and clock telemetry.",
                    "events": midi_events,
                }
            )

    # 5. Listening route heuristic descriptors (optional)
    route_name: str | None = None
    if listening_report is not None:
        route_name = _canonical_route(getattr(listening_report, "route", None)) or "technical"
        route_events: list[dict[str, Any]] = []
        tech = getattr(listening_report, "technical", None)
        if tech is not None:
            for field_name in (
                "noise_balance",
                "transient_type",
                "pitch_tendency",
                "rhythm",
                "attack_profile",
                "decay_profile",
                "texture",
                "density",
                "dynamic_range",
                "possible_source",
                "recording_quality",
            ):
                val = getattr(tech, field_name, "")
                if isinstance(val, str) and val.strip():
                    route_events.append(
                        _inferred_event(
                            field_name,
                            val,
                            "label",
                            uncertainty="Heuristic classification derived from local DSP features.",
                            forbidden_prompts=prompts,
                        )
                    )
        if include_interpretive_route_fields:
            desc = getattr(listening_report, "descriptive", None)
            if desc is not None:
                for field_name in ("resembles", "action", "environment", "material", "cinematic_context"):
                    val = getattr(desc, field_name, "")
                    if isinstance(val, str) and val.strip():
                        has_interpreted = True
                        route_events.append(
                            _inferred_event(
                                f"descriptive.{field_name}",
                                val,
                                "label",
                                basis="interpreted",
                                uncertainty="Interpretive sound-design reading from ORAM listening route.",
                                forbidden_prompts=prompts,
                            )
                        )
            spec = getattr(listening_report, "speculative", None)
            if spec is not None:
                for field_name in ("imaginary_thing", "hidden_body", "impossible_room", "non_human_gesture", "sonic_fiction"):
                    val = getattr(spec, field_name, "")
                    if isinstance(val, str) and val.strip():
                        has_speculative = True
                        route_events.append(
                            _inferred_event(
                                f"speculative.{field_name}",
                                val,
                                "text",
                                basis="speculative",
                                uncertainty="Speculative reading from ORAM listening route; not acoustic fact.",
                                forbidden_prompts=prompts,
                            )
                        )
        if route_events:
            tiers.append(
                {
                    "name": "oram.listening_route",
                    "description": f"Automated ORAM {route_name} listening route descriptors.",
                    "events": route_events,
                }
            )

    claim_permissions: dict[str, bool] = {
        "heard_allowed": False,
        "measured_allowed": True,
        "inferred_allowed": True,
        "interpreted_allowed": has_interpreted,
        "speculative_allowed": has_speculative,
    }

    listener_type = "model" if (has_interpreted or has_speculative) else "sensor"
    apparatus: dict[str, Any] = {
        "name": "oram-ears",
        "version": _safe_identifier(ORAM_VERSION, "0.0.0", max_len=128),
        "runtime_backend": "numpy-dsp" if audio_processed else "metadata-telemetry",
    }
    if audio_processed and info["sample_rate_known"] and info["sample_rate"] > 0:
        nyquist = round(info["sample_rate"] / 2.0, 3)
        low_hz = min(20.0, nyquist)
        apparatus["aperture_hz"] = [low_hz, nyquist]

    # Only emit a waveform input_rendition when real audio bytes/processing occurred
    # (or caller explicitly attested submitted_sha256). Never infer binding_basis="verified"
    # from unverified saved session.json stem digests alone.
    input_rendition: dict[str, Any] | None = None
    if audio_processed or submitted_sha256 is not None:
        input_rendition = {
            "representation_form": "waveform",
            "binding_basis": "verified" if submitted_sha256 is not None else "unknown",
        }
        if submitted_sha256 is not None:
            input_rendition["submitted_sha256"] = _check_sha256_hex(submitted_sha256, "submitted_sha256")
        if info["sample_rate_known"] and info["sample_rate"] > 0:
            input_rendition["sample_rate_hz"] = max(1, min(1_000_000, info["sample_rate"]))
        if info["channels_known"] and info["channels"] >= 1:
            input_rendition["channels"] = max(1, min(256, info["channels"]))
        if info["frames"] > 0:
            input_rendition["start_sample"] = 0
            input_rendition["end_sample"] = _check_safe_int(info["frames"], "input_rendition.end_sample", minimum=1)
            if info["sample_rate_known"] and info["sample_rate"] > 0:
                input_rendition["start_ms"] = 0
                input_rendition["end_ms"] = _round_num((info["frames"] / info["sample_rate"]) * 1000.0, 3)

    oram_ext: dict[str, Any] = {
        "slot": info["slot"],
        "layer_id": info["layer_id"],
        "listening_route": route_name or info["listening_route"],
        "automated_telemetry": True,
        "audio_processed": audio_processed,
    }
    if info["take_id"]:
        oram_ext["take_id"] = info["take_id"]
    if info["audio_id"]:
        oram_ext["audio_id"] = info["audio_id"]
    if info["stem_sha256"]:
        oram_ext["stem_sha256"] = info["stem_sha256"]

    limits = [
        "Automated DSP, loop, and MIDI telemetry only; heard_allowed is false because no embodied human audition occurred.",
    ]
    if audio_processed:
        limits.append(
            "Spectral and musical feature heuristics depend on the effective buffer sample rate and mono mixdown."
        )
    else:
        limits.append(
            "Metadata-only telemetry pass; no audio waveform bytes were decoded or verified during this observation."
        )

    observation: dict[str, Any] = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "observation",
        "parent_ids": validated_parents,
        "created_at": ts,
        "listener": {
            "type": listener_type,
            "id": _sanitize_portable_text(
                listener_id,
                fallback="oram-ears-telemetry",
                max_len=512,
                forbidden_prompts=prompts,
            ),
            "label": _sanitize_portable_text(
                listener_label,
                fallback="ORAM automated telemetry",
                max_len=256,
                forbidden_prompts=prompts,
            ),
        },
        "time_basis": time_basis,
        "target_kind": "media" if (audio_processed or media_ref is not None) else "representation",
        "context_policy": context_policy,
        "apparatus": apparatus,
        "claim_permissions": claim_permissions,
        "tiers": tiers,
        "limits": limits,
        "ext": {ORAM_AUDITUM_PROFILE_ID: oram_ext},
    }
    if input_rendition is not None:
        observation["input_rendition"] = input_rendition
    if media_ref is not None:
        observation["media_ref"] = media_ref
    if validated_context_ids:
        observation["context_layer_ids"] = validated_context_ids
    if orientation_sha256 is not None:
        observation["orientation_sha256"] = _check_sha256_hex(orientation_sha256, "orientation_sha256")

    _assert_portable_safety(observation, forbidden_prompts=prompts)
    _validate_with_optional_auditum(observation, "layer")
    return observation


def render_to_derivation_layer(
    layer: Layer | Mapping[str, Any],
    *,
    parent_ids: Sequence[str],
    created_at: datetime | str | None = None,
    operation: str | None = None,
    reversibility: str | None = None,
    new_subject: bool | None = None,
    source_genesis_ids: Sequence[str] | None = None,
    conditioning_layer_ids: Sequence[str] | None = None,
    input_media_refs: Sequence[str] | None = None,
    output_media_refs: Sequence[str] | None = None,
    prompt: str | None = None,
    prompt_digest: str | None = None,
    overdub: bool = False,
    fork: bool = False,
    note: str | None = None,
    forbidden_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Map an ORAM generative render, overdub, fork, or DSP transform to ``derivation``.

    Hashes generation prompts into ``prompt_sha256`` and never leaks raw prompt
    prose, credentials, or local filesystem paths into ``parameters``, ``note``,
    or ``ext``.
    """
    validated_parents = _check_sha256_ref_list(parent_ids, "parent_ids", min_items=1)
    ts = _format_rfc3339_utc(created_at, "created_at")
    prompts = _collect_known_prompts(layer, prompt, forbidden_prompts=forbidden_prompts)
    info = _extract_layer_info(layer, forbidden_prompts=prompts)

    is_gen = info["is_generated"] or info["source_type"] == "generated"
    has_inpaint = bool(info["inpaint_regions"])
    has_effects = bool(info["effects_applied"])

    if operation is None:
        if overdub:
            resolved_op = "overdub"
        elif fork:
            resolved_op = "fork_layer"
        elif is_gen and has_inpaint:
            resolved_op = "generative_inpaint"
        elif is_gen and (info["parent_layer_id"] or info["parent_take_id"] or source_genesis_ids):
            resolved_op = "generate_from"
        elif is_gen:
            resolved_op = "generate_layer"
        elif info["source_type"] == "resampled":
            resolved_op = "resample"
        elif has_effects:
            resolved_op = "dsp_transform"
        else:
            resolved_op = "layer_transform"
    else:
        resolved_op = _sanitize_portable_text(operation, fallback="", max_len=256, forbidden_prompts=prompts)
        if not resolved_op:
            raise ValueError("operation: expected non-empty string")

    if reversibility is None:
        if fork or (not is_gen and not overdub and has_effects and set(info["effects_applied"]) <= _REVERSIBLE_EFFECTS):
            resolved_rev = "reversible"
        elif is_gen or overdub:
            resolved_rev = "irreversible"
        elif info["source_type"] == "resampled" or (
            has_effects and set(info["effects_applied"]) <= (_REVERSIBLE_EFFECTS | _LOSSY_EFFECTS)
        ):
            resolved_rev = "lossy"
        elif has_effects:
            resolved_rev = "irreversible"
        else:
            resolved_rev = "unknown"
    else:
        if reversibility not in _VALID_REVERSIBILITY:
            raise ValueError(f"reversibility: unsupported value {reversibility!r}")
        resolved_rev = reversibility

    resolved_new_subject = bool(is_gen) if new_subject is None else bool(new_subject)

    # Resolve prompt_sha256 strictly as a digest; never emit prompt prose.
    raw_prompt = prompt if prompt is not None else info["generation_prompt"]
    resolved_prompt_sha256: str | None = None
    if prompt_digest is not None:
        resolved_prompt_sha256 = _check_sha256_hex(prompt_digest, "prompt_digest")
        if raw_prompt and prompt_sha256(raw_prompt) != resolved_prompt_sha256:
            raise ValueError("prompt_digest conflicts with prompt text SHA-256")
    elif isinstance(raw_prompt, str) and raw_prompt:
        resolved_prompt_sha256 = prompt_sha256(raw_prompt)

    validated_source_genesis = (
        _check_sha256_ref_list(source_genesis_ids, "source_genesis_ids", min_items=0)
        if source_genesis_ids is not None
        else []
    )
    validated_conditioning = (
        _check_sha256_ref_list(conditioning_layer_ids, "conditioning_layer_ids", min_items=0)
        if conditioning_layer_ids is not None
        else []
    )
    validated_in_media = (
        [_check_media_ref(m, "input_media_refs") for m in input_media_refs]
        if input_media_refs is not None
        else []
    )
    validated_out_media = (
        [_check_media_ref(m, "output_media_refs") for m in output_media_refs]
        if output_media_refs is not None
        else []
    )

    present = info["present_fields"]
    parameters: dict[str, Any] = {
        "slot": info["slot"],
        "source_type": info["source_type"],
    }
    if "layer_mode" in present:
        parameters["layer_mode"] = info["layer_mode"]
    if info["duration_known"]:
        parameters["duration_seconds"] = _round_num(info["duration_seconds"], 6)
    if is_gen:
        parameters["generation_engine"] = info["generation_engine"]
        if info["engine_provider"]:
            parameters["engine_provider"] = info["engine_provider"]
        if info["generation_model"]:
            parameters["generation_model"] = info["generation_model"]
        parameters["listening_route"] = info["listening_route"]
        parameters["generation_depth"] = info["generation_depth"]
    if has_inpaint:
        parameters["inpaint_regions"] = info["inpaint_regions"]
    if has_effects:
        parameters["effects_applied"] = list(info["effects_applied"])
    if "speed" in present and info["speed"] != 1.0:
        parameters["speed"] = _round_num(info["speed"], 4)
    if "reverse" in present and info["reverse"]:
        parameters["reverse"] = True
    if "pitch_semitones" in present and info["pitch_semitones"] != 0.0:
        parameters["pitch_semitones"] = _round_num(info["pitch_semitones"], 3)
    if info["filter_type"]:
        parameters["filter_type"] = info["filter_type"]
        if info["filter_cutoff_hz"] is not None:
            parameters["filter_cutoff_hz"] = _round_num(info["filter_cutoff_hz"], 2)
    if info["reverb_amount"] > 0:
        parameters["reverb_amount"] = _round_num(info["reverb_amount"], 4)
    if info["grain_density"] > 0:
        parameters["grain_density"] = _round_num(info["grain_density"], 4)
        parameters["grain_size_ms"] = _round_num(info["grain_size_ms"], 2)
        parameters["grain_jitter"] = _round_num(info["grain_jitter"], 4)

    if is_gen:
        actor_slug = _safe_identifier(info["engine_provider"] or info["generation_engine"], "generator", max_len=64)
        actor: dict[str, Any] = {
            "type": "model",
            "id": f"oram-generator-{actor_slug}",
            "label": f"ORAM generative engine ({actor_slug})",
        }
    elif overdub or fork:
        actor = {"type": "ensemble", "id": "oram-looper", "label": "ORAM real-time looper"}
    else:
        actor = {"type": "sensor", "id": "oram-dsp", "label": "ORAM offline DSP processor"}

    oram_ext: dict[str, Any] = {
        "slot": info["slot"],
        "layer_id": info["layer_id"],
        "prompt_content_included": False,
    }
    if info["take_id"]:
        oram_ext["take_id"] = info["take_id"]
    if info["parent_take_id"]:
        oram_ext["parent_take_id"] = info["parent_take_id"]
    if info["audio_id"]:
        oram_ext["audio_id"] = info["audio_id"]

    derivation: dict[str, Any] = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "derivation",
        "parent_ids": validated_parents,
        "created_at": ts,
        "operation": resolved_op,
        "reversibility": resolved_rev,
        "new_subject": resolved_new_subject,
        "actor": actor,
        "parameters": parameters,
        "software": {
            "name": "oram",
            "version": _safe_identifier(ORAM_VERSION, "0.0.0", max_len=128),
        },
        "ext": {ORAM_AUDITUM_PROFILE_ID: oram_ext},
    }
    if validated_in_media:
        derivation["input_media_refs"] = list(dict.fromkeys(validated_in_media))
    if validated_out_media:
        derivation["output_media_refs"] = list(dict.fromkeys(validated_out_media))
    if validated_source_genesis:
        derivation["source_genesis_ids"] = validated_source_genesis
    if validated_conditioning:
        derivation["conditioning_layer_ids"] = validated_conditioning
    if resolved_prompt_sha256 is not None:
        derivation["prompt_sha256"] = resolved_prompt_sha256
    if note is not None:
        clean_note = _sanitize_portable_text(note, fallback="", max_len=4096, forbidden_prompts=prompts)
        if clean_note:
            derivation["note"] = clean_note

    _assert_portable_safety(derivation, forbidden_prompts=prompts)
    _validate_with_optional_auditum(derivation, "layer")
    return derivation


# ── Collection / session_weave builders ──────────────────────────────


def command_to_collection_move(
    entry: CommandLogEntry | Mapping[str, Any],
    *,
    genesis_id: str | None = None,
    layer_id: str | None = None,
    move_id: str | None = None,
    forbidden_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert an ORAM ``CommandLogEntry`` or command-log dict into a ``moves[]`` item.

    Emits only canonical ORAM action verbs and validated allowlisted enum/slot
    parameters. Never emits raw command text, generation prompts, credentials,
    or filesystem paths.
    """
    if isinstance(entry, CommandLogEntry):
        ts = _format_rfc3339_utc(entry.timestamp, "command.timestamp")
        action_obj = entry.action_json if isinstance(entry.action_json, Mapping) else {}
        status = str(entry.status or "").strip().lower()
        outcome = ""
        msg_lower = str(entry.message or "").strip().lower()
    elif isinstance(entry, Mapping):
        raw_ts = entry.get("time") or entry.get("timestamp")
        ts = _format_rfc3339_utc(raw_ts, "command.time")
        action_obj = entry.get("action") if isinstance(entry.get("action"), Mapping) else {}
        status = str(entry.get("status") or "").strip().lower()
        outcome = str(entry.get("outcome") or "").strip().lower()
        msg_lower = str(entry.get("message") or "").strip().lower()
    else:
        raise ValueError("entry: expected CommandLogEntry or mapping")

    # Inspect nested action/result/response scopes for specific outcomes or failures.
    for scope in _command_scopes(entry):
        sc_outcome = str(scope.get("outcome") or "").strip().lower()
        sc_status = str(scope.get("status") or "").strip().lower()
        if sc_outcome in _NON_APPLIED_COMMAND_STATUSES:
            outcome = sc_outcome
            break
        if sc_status in _NON_APPLIED_COMMAND_STATUSES:
            outcome = sc_status
            break
        if not outcome and sc_outcome in _COMMAND_STATUS_TO_OUTCOME:
            outcome = sc_outcome
        if not status and sc_status in _COMMAND_STATUS_TO_OUTCOME:
            status = sc_status
        if scope.get("ok") is False and status not in _FAILED_COMMAND_STATUSES and outcome not in _FAILED_COMMAND_STATUSES:
            outcome = "failed"
    if not outcome and status in ("ok", "accepted") and any(msg_lower.startswith(p) for p in ("overdubbing ", "recording ", "queued")):
        outcome = "queued"

    prompts = _collect_known_prompts(entry, forbidden_prompts=forbidden_prompts)
    raw_action = str(action_obj.get("action") or "").strip().lower()
    action_name = raw_action if raw_action in _ACTION_TO_MOVE_ROLE else "unknown"
    role = _ACTION_TO_MOVE_ROLE[action_name]
    if role not in _VALID_MOVE_ROLES:
        role = "decision"

    summary_parts = [f"action={action_name}"]
    target_val = _canonical_command_target(action_obj.get("target"))
    if target_val is not None:
        summary_parts.append(f"target={target_val}")
    effect_val = _canonical_effect(action_obj.get("effect"), allow_last=(action_name == "remove_effect"))
    if effect_val is not None:
        summary_parts.append(f"effect={effect_val}")
    route_val = _canonical_route(action_obj.get("route"))
    if route_val is not None:
        summary_parts.append(f"route={route_val}")
    engine_val = _canonical_engine(action_obj.get("engine"))
    if engine_val is not None:
        summary_parts.append(f"engine={engine_val}")
    provider_val = _canonical_provider(action_obj.get("provider"))
    if provider_val is not None:
        summary_parts.append(f"provider={provider_val}")
    raw_mode = str(action_obj.get("mode") or "").strip().lower()
    if raw_mode in (_VALID_SESSION_MODES | _VALID_LAYER_MODES):
        summary_parts.append(f"mode={raw_mode}")
    if action_obj.get("overdub") is True:
        summary_parts.append("overdub=true")
    prompt_val = action_obj.get("prompt")
    if isinstance(prompt_val, str) and prompt_val:
        summary_parts.append(f"prompt_sha256={prompt_sha256(prompt_val)[:12]}")

    effective_status = outcome if outcome in _COMMAND_STATUS_TO_OUTCOME else status
    decision_outcome = _COMMAND_STATUS_TO_OUTCOME.get(effective_status, "recorded")
    move: dict[str, Any] = {
        "role": role,
        "timestamp": ts,
        "decision_outcome": decision_outcome,
        "summary": " ".join(summary_parts)[:2048],
    }
    if move_id is not None:
        clean_id = _safe_identifier(move_id, "move", max_len=128, forbidden_prompts=prompts)
        move["move_id"] = clean_id
    if genesis_id is not None:
        move["genesis_id"] = _check_sha256_ref(genesis_id, "genesis_id")
    if layer_id is not None:
        move["layer_id"] = _check_sha256_ref(layer_id, "layer_id")

    _assert_portable_safety(move, forbidden_prompts=prompts)
    return move


def _resolve_command_target_slot(
    action_obj: Mapping[str, Any],
    *,
    selected_slot: int,
    slot_by_layer_id: Mapping[str, int],
    active_slots: set[int],
) -> int | None:
    target = action_obj.get("target")
    if _is_int(target) and target in active_slots:
        return target
    if isinstance(target, str):
        if target == "selected" and selected_slot in active_slots:
            return selected_slot
        if target.isdigit() and int(target) in active_slots:
            return int(target)
        if target in slot_by_layer_id and slot_by_layer_id[target] in active_slots:
            return slot_by_layer_id[target]
    return None


def _member_role_for_layer(info: dict[str, Any]) -> str:
    if info["is_generated"] or info["source_type"] == "generated":
        return "generative_render"
    if info["layer_mode"] == "looper" or bool(info["looper"].get("enabled")):
        return "recorded_loop"
    if info["layer_mode"] == "sampler":
        return "sampler_take"
    if info["source_type"] == "imported":
        return "imported_take"
    if info["source_type"] == "resampled":
        return "resampled_take"
    return "recorded_take"


def _layer_has_audio_or_take_evidence(info: dict[str, Any]) -> bool:
    return bool(
        info["frames"] > 0
        or (info["duration_known"] and info["duration_seconds"] > 0)
        or info["take_id"]
        or info["audio_id"]
        or info["stem_sha256"]
        or info["buffer"] is not None
    )


def _has_overdub_transition_evidence(
    info: dict[str, Any],
    cmd: CommandLogEntry | Mapping[str, Any],
) -> bool:
    """Require explicit overdub command transition evidence plus non-empty layer audio/take."""
    if not _layer_has_audio_or_take_evidence(info):
        return False
    return _command_explicit_transition(cmd)


def session_to_auditum(
    session: OramSession | Mapping[str, Any],
    *,
    created_at: datetime | str | None = None,
    commands: Sequence[CommandLogEntry | Mapping[str, Any]] | None = None,
    include_analysis: bool = True,
    midi_metrics_by_slot: Mapping[int, Mapping[str, Any] | Sequence[Mapping[str, Any]]] | None = None,
    loop_metrics_by_slot: Mapping[int, Mapping[str, Any]] | None = None,
    media_entries_by_slot: Mapping[int, Mapping[str, Any]] | None = None,
    listening_reports_by_slot: Mapping[int, Any] | None = None,
    orientation_sha256: str | None = None,
    missing_members: Sequence[Mapping[str, Any]] | None = None,
    forbidden_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert an ORAM session into per-layer Auditum encounters and a ``session_weave``.

    Returns a dictionary containing:
    - ``profile_id``: ``"org.sonicfieldlabs.oram/1"``
    - ``encounters``: ordered list of per-layer encounter packages (each with
      ``genesis_id``, ``head_ids``, ``logical_ids``, ``media_entries``, ``layers``,
      and ``layer_order``)
    - ``collection``: schema-valid ``auditum.collection/1`` document with
      ``collection_kind: "session_weave"``, ``missing_member_policy: "surface_absence"``,
      declared ``members[]``, causal ``ties[]``, and chronologically ordered ``moves[]``.
    """
    raw_layers: Sequence[Any]
    raw_commands: Sequence[Any]
    selected_slot = 1
    if isinstance(session, OramSession):
        raw_layers = session.layers
        raw_commands = list(commands) if commands is not None else list(session.commands)
        selected_slot = int(session.selected_layer) + 1
    elif isinstance(session, Mapping):
        raw_layers = session.get("layers") or []
        raw_commands = list(commands) if commands is not None else []
        sel = session.get("selected_layer")
        if _is_int(sel) and sel >= 1:
            selected_slot = sel
    else:
        raise ValueError("session: expected OramSession or session.json mapping")

    prompts = _collect_known_prompts(session, raw_commands, forbidden_prompts=forbidden_prompts)
    session_meta = _extract_session_meta(session, forbidden_prompts=prompts)
    export_ts = _format_rfc3339_utc(created_at or session_meta.get("created_at"), "created_at")

    infos: list[dict[str, Any]] = []
    for raw_layer in raw_layers:
        info = _extract_layer_info(
            raw_layer,
            default_sample_rate=session_meta["sample_rate"] if session_meta.get("sample_rate_known") else None,
            forbidden_prompts=prompts,
        )
        if not info["is_empty"]:
            infos.append(info)

    if not infos and not missing_members:
        raise ValueError("Cannot build an auditum.collection/1 session_weave with zero active layers and no missing_members")

    # Sort commands chronologically using normalized UTC nanosecond keys (stable tiebreaker on input index).
    ordered_cmds: list[tuple[str, int, Any]] = []
    for idx, cmd in enumerate(raw_commands):
        raw_ts = cmd.timestamp if isinstance(cmd, CommandLogEntry) else (cmd.get("time") or cmd.get("timestamp"))
        formatted_ts = _format_rfc3339_utc(raw_ts, f"commands[{idx}].timestamp")
        ordered_cmds.append((_rfc3339_sort_key(formatted_ts), idx, cmd))
    ordered_cmds.sort(key=lambda pair: (pair[0], pair[1]))

    # Detect APPLIED overdub commands per slot with positive audio/take transition evidence.
    overdub_slots: set[int] = set()
    slot_by_layer_id = {info["layer_id"]: info["slot"] for info in infos}
    info_by_slot = {info["slot"]: info for info in infos}
    active_slots = set(info_by_slot)
    cur_selected = selected_slot
    for _sort_key, _orig_idx, cmd in ordered_cmds:
        action_obj = (
            cmd.action_json
            if isinstance(cmd, CommandLogEntry)
            else (cmd.get("action") if isinstance(cmd, Mapping) else {})
        )
        if not isinstance(action_obj, Mapping):
            continue
        act = action_obj.get("action")
        if act == "select_layer" and _is_int(action_obj.get("target")) and _command_not_failed(cmd):
            cur_selected = action_obj["target"]
            continue
        if not _command_succeeded(cmd):
            continue
        if act == "overdub" or (act == "record" and action_obj.get("overdub") is True):
            resolved_slot = _resolve_command_target_slot(
                action_obj,
                selected_slot=cur_selected,
                slot_by_layer_id=slot_by_layer_id,
                active_slots=active_slots,
            )
            if resolved_slot is not None and _has_overdub_transition_evidence(info_by_slot[resolved_slot], cmd):
                overdub_slots.add(resolved_slot)

    # Pass 1: build every encounter root layer so cross-encounter source_genesis_ids resolve cleanly.
    encounters_by_slot: dict[int, dict[str, Any]] = {}
    genesis_by_layer_id: dict[str, str] = {}
    genesis_by_take_id: dict[str, str] = {}
    unresolved_parents: list[dict[str, Any]] = []

    raw_layer_by_slot: dict[int, Any] = {}
    if isinstance(session, OramSession):
        for lyr in session.layers:
            if not lyr.is_empty:
                raw_layer_by_slot[int(lyr.slot) + 1] = lyr
    else:
        for raw_lyr in raw_layers:
            extracted = _extract_layer_info(
                raw_lyr,
                default_sample_rate=session_meta["sample_rate"] if session_meta.get("sample_rate_known") else None,
                forbidden_prompts=prompts,
            )
            if not extracted["is_empty"]:
                raw_layer_by_slot[extracted["slot"]] = raw_lyr

    for info in infos:
        slot = info["slot"]
        source_obj = raw_layer_by_slot[slot]
        media_entry = (
            _validate_and_sanitize_media_entry(media_entries_by_slot[slot], forbidden_prompts=prompts)
            if (media_entries_by_slot and slot in media_entries_by_slot)
            else None
        )
        media_ref = str(media_entry["id"]) if media_entry is not None and "id" in media_entry else None
        media_sha = media_entry.get("sha256") if media_entry and media_entry.get("status") in ("embedded", "external") else None
        media_bytes = media_entry.get("bytes") if media_entry and media_entry.get("status") in ("embedded", "external") else None
        media_mime = media_entry.get("mime") if media_entry and media_entry.get("status") in ("embedded", "external") else None

        encounter_layer = layer_to_encounter_layer(
            source_obj,
            session=session,
            created_at=export_ts,
            media_ref=media_ref,
            media_sha256=media_sha,
            media_byte_length=media_bytes,
            media_mime_type=media_mime,
            forbidden_prompts=prompts,
        )
        genesis_id = sha256_jcs(encounter_layer)
        logical_ids = [f"urn:sfl:oram:session:{session_meta['session_id']}:slot:{slot}"[:512]]
        if info["take_id"]:
            logical_ids.append(f"urn:sfl:oram:take:{info['take_id']}"[:512])
        if info["audio_id"]:
            logical_ids.append(f"urn:sfl:oram:audio:{info['audio_id']}"[:512])

        encounters_by_slot[slot] = {
            "slot": slot,
            "layer_id": info["layer_id"],
            "take_id": info["take_id"],
            "audio_id": info["audio_id"],
            "info": info,
            "genesis_id": genesis_id,
            "media_entries": [media_entry] if media_entry is not None else [],
            "media_ref": media_ref,
            "logical_ids": logical_ids,
            "layers": {genesis_id: encounter_layer},
            "layer_order": [genesis_id],
            "derivation_layer_id": None,
            "observation_layer_id": None,
        }
        genesis_by_layer_id[info["layer_id"]] = genesis_id
        if info["take_id"]:
            genesis_by_take_id[info["take_id"]] = genesis_id

    # Pass 2: append derivation and observation layers + record cross-encounter ties.
    ties: list[dict[str, Any]] = []
    members: list[dict[str, Any]] = []
    encounter_packages: list[dict[str, Any]] = []

    for info in infos:
        slot = info["slot"]
        pkg = encounters_by_slot[slot]
        source_obj = raw_layer_by_slot[slot]
        current_head = pkg["genesis_id"]

        # Resolve live parent encounter genesis ID if present in this session.
        parent_genesis_id: str | None = None
        if info["parent_take_id"] and info["parent_take_id"] in genesis_by_take_id:
            candidate = genesis_by_take_id[info["parent_take_id"]]
            if candidate != pkg["genesis_id"]:
                parent_genesis_id = candidate
        elif info["parent_layer_id"] and info["parent_layer_id"] in genesis_by_layer_id:
            candidate = genesis_by_layer_id[info["parent_layer_id"]]
            if candidate != pkg["genesis_id"]:
                parent_genesis_id = candidate

        if info["unresolved_parent_layer_id"]:
            unresolved_parents.append(
                {
                    "slot": slot,
                    "layer_id": info["layer_id"],
                    "unresolved_parent_layer_id": info["unresolved_parent_layer_id"],
                }
            )

        is_overdub = slot in overdub_slots
        needs_derivation = bool(
            info["is_generated"]
            or info["source_type"] in ("generated", "resampled")
            or info["effects_applied"]
            or info["inpaint_regions"]
            or is_overdub
            or parent_genesis_id is not None
        )
        if needs_derivation:
            is_fork = (
                parent_genesis_id is not None
                and not info["is_generated"]
                and not info["effects_applied"]
                and not is_overdub
                and info["source_type"] != "resampled"
            )
            derivation_layer = render_to_derivation_layer(
                source_obj,
                parent_ids=[current_head],
                created_at=export_ts,
                source_genesis_ids=[parent_genesis_id] if parent_genesis_id else None,
                output_media_refs=[pkg["media_ref"]] if pkg["media_ref"] else None,
                overdub=is_overdub,
                fork=is_fork,
                forbidden_prompts=prompts,
            )
            deriv_id = sha256_jcs(derivation_layer)
            pkg["layers"][deriv_id] = derivation_layer
            pkg["layer_order"].append(deriv_id)
            pkg["derivation_layer_id"] = deriv_id
            current_head = deriv_id

            if parent_genesis_id is not None:
                rel_type = "forked_from" if is_fork else ("overdubbed_from" if is_overdub else "derived_from")
                ties.append(
                    {
                        "from_genesis_id": parent_genesis_id,
                        "to_genesis_id": pkg["genesis_id"],
                        "to_layer_id": deriv_id,
                        "relation_type": rel_type,
                    }
                )

        slot_midi = midi_metrics_by_slot.get(slot) if midi_metrics_by_slot else None
        slot_loop = loop_metrics_by_slot.get(slot) if loop_metrics_by_slot else None
        slot_report = listening_reports_by_slot.get(slot) if listening_reports_by_slot else None
        if include_analysis or slot_midi is not None or slot_loop is not None or slot_report is not None:
            obs_layer = analysis_to_observation_layer(
                source_obj,
                parent_ids=[current_head],
                created_at=export_ts,
                session=session,
                listening_report=slot_report,
                midi_metrics=slot_midi,
                loop_metrics=slot_loop,
                media_ref=pkg["media_ref"],
                time_basis="media_offset_ms" if pkg["media_ref"] else "unanchored",
                orientation_sha256=orientation_sha256,
                forbidden_prompts=prompts,
            )
            obs_id = sha256_jcs(obs_layer)
            pkg["layers"][obs_id] = obs_layer
            pkg["layer_order"].append(obs_id)
            pkg["observation_layer_id"] = obs_id
            current_head = obs_id

        pkg["head_ids"] = [current_head]
        encounter_packages.append(
            {
                "slot": pkg["slot"],
                "layer_id": pkg["layer_id"],
                "take_id": pkg["take_id"],
                "audio_id": pkg["audio_id"],
                "genesis_id": pkg["genesis_id"],
                "head_ids": list(pkg["head_ids"]),
                "logical_ids": list(pkg["logical_ids"]),
                "media_entries": deepcopy(pkg["media_entries"]),
                "layers": pkg["layers"],
                "layer_order": list(pkg["layer_order"]),
            }
        )

        member: dict[str, Any] = {
            "genesis_id": pkg["genesis_id"],
            "status": "present",
            "head_ids": list(pkg["head_ids"]),
            "logical_ids": list(pkg["logical_ids"]),
            "role": _member_role_for_layer(info),
        }
        if info["duration_known"] and info["duration_seconds"] >= 0:
            member["duration_ms"] = _round_num(info["duration_seconds"] * 1000.0, 3)
        members.append(member)

    # Surface explicitly declared absent members honestly under surface_absence;
    # compare RAW source status and absence_reason BEFORE lossy sanitization so
    # conflicting declarations never collapse silently during deduplication.
    declared_members_by_gid: dict[str, dict[str, Any]] = {m["genesis_id"]: m for m in members}
    raw_declared_by_gid: dict[str, tuple[str, str | None]] = {m["genesis_id"]: ("present", None) for m in members}
    if missing_members:
        for item in missing_members:
            if not isinstance(item, Mapping):
                raise ValueError("missing_members: each entry must be a mapping")
            gid = _check_sha256_ref(item.get("genesis_id"), "missing_members.genesis_id")
            status = item.get("status", "unavailable")
            if status not in _ABSENT_MEMBER_STATUSES:
                raise ValueError(f"missing_members.status: expected one of {sorted(_ABSENT_MEMBER_STATUSES)}")
            raw_reason = item.get("absence_reason")
            if not isinstance(raw_reason, str) or not raw_reason.strip():
                raise ValueError("missing_members.absence_reason: required non-empty string")
            raw_reason_norm = raw_reason.strip()
            reason = _sanitize_portable_text(
                raw_reason,
                fallback="",
                max_len=1024,
                forbidden_prompts=prompts,
            )
            if not reason:
                raise ValueError("missing_members.absence_reason: required non-empty string")
            if gid in raw_declared_by_gid:
                existing_status, existing_raw_reason = raw_declared_by_gid[gid]
                existing_clean_reason = declared_members_by_gid[gid].get("absence_reason")
                if (
                    existing_status != status
                    or existing_raw_reason != raw_reason_norm
                    or existing_clean_reason != reason
                ):
                    raise ValueError(
                        f"missing_members: conflicting declaration for genesis_id {gid} "
                        f"(existing status={existing_status!r}, new status={status!r})"
                    )
                continue
            absent_member: dict[str, Any] = {
                "genesis_id": gid,
                "status": status,
                "absence_reason": reason,
            }
            if item.get("role"):
                absent_member["role"] = _sanitize_portable_text(
                    item["role"],
                    fallback="absent_take",
                    max_len=128,
                    forbidden_prompts=prompts,
                )
            members.append(absent_member)
            declared_members_by_gid[gid] = absent_member
            raw_declared_by_gid[gid] = (status, raw_reason_norm)

    # Build chronologically ordered moves[] from commands (or layer lifecycle events if no commands).
    moves: list[dict[str, Any]] = []
    if ordered_cmds:
        cur_sel = selected_slot
        for move_idx, (_sort_key, _orig_idx, cmd) in enumerate(ordered_cmds, start=1):
            action_obj = (
                cmd.action_json
                if isinstance(cmd, CommandLogEntry)
                else (cmd.get("action") if isinstance(cmd, Mapping) else {})
            )
            succeeded = _command_succeeded(cmd)
            not_failed = _command_not_failed(cmd)
            action_name = action_obj.get("action") if isinstance(action_obj, Mapping) else None
            if not_failed and action_name == "select_layer" and _is_int(action_obj.get("target")):
                cur_sel = action_obj["target"]
            target_slot = (
                _resolve_command_target_slot(
                    action_obj,
                    selected_slot=cur_sel,
                    slot_by_layer_id=slot_by_layer_id,
                    active_slots=active_slots,
                )
                if isinstance(action_obj, Mapping)
                else None
            )
            move_gid: str | None = None
            move_lid: str | None = None
            if target_slot is not None and target_slot in encounters_by_slot:
                pkg = encounters_by_slot[target_slot]
                move_gid = pkg["genesis_id"]
                if succeeded:
                    if action_name in ("listen", "listen_again", "analyze_mix") and pkg["observation_layer_id"]:
                        move_lid = pkg["observation_layer_id"]
                    elif (
                        action_name in ("overdub",)
                        or (action_name == "record" and action_obj.get("overdub") is True)
                    ):
                        if target_slot in overdub_slots and pkg["derivation_layer_id"]:
                            move_lid = pkg["derivation_layer_id"]
                    elif action_name in (
                        "generate_layer",
                        "generate_from",
                        "regenerate",
                        "apply_effect",
                        "fork_layer",
                    ) and pkg["derivation_layer_id"]:
                        move_lid = pkg["derivation_layer_id"]
                    else:
                        move_lid = pkg["genesis_id"]
            moves.append(
                command_to_collection_move(
                    cmd,
                    genesis_id=move_gid,
                    layer_id=move_lid,
                    move_id=f"move-{move_idx:04d}",
                    forbidden_prompts=prompts,
                )
            )
    else:
        for idx, pkg in enumerate(encounters_by_slot.values(), start=1):
            lid = pkg["derivation_layer_id"] or pkg["genesis_id"]
            moves.append(
                {
                    "move_id": f"move-{idx:04d}",
                    "role": "sounding",
                    "timestamp": export_ts,
                    "genesis_id": pkg["genesis_id"],
                    "layer_id": lid,
                    "decision_outcome": "recorded",
                    "summary": f"slot={pkg['slot']} source={pkg['info']['source_type']}",
                }
            )
            if pkg["observation_layer_id"]:
                moves.append(
                    {
                        "move_id": f"move-{idx:04d}-obs",
                        "role": "listening",
                        "timestamp": export_ts,
                        "genesis_id": pkg["genesis_id"],
                        "layer_id": pkg["observation_layer_id"],
                        "decision_outcome": "recorded",
                        "summary": f"slot={pkg['slot']} automated_telemetry",
                    }
                )

    collection_ext: dict[str, Any] = {
        "schema_version": session_meta["schema_version"],
        "session_id": session_meta["session_id"],
        "mode": session_meta["mode"],
        "edit_revision": session_meta["edit_revision"],
    }
    if session_meta.get("sample_rate_known"):
        collection_ext["sample_rate_hz"] = session_meta["sample_rate"]
    if session_meta.get("bpm") is not None:
        collection_ext["bpm"] = _round_num(session_meta["bpm"], 3)
    if unresolved_parents:
        collection_ext["unresolved_parents"] = unresolved_parents

    collection_id = f"urn:sfl:oram:session:{session_meta['session_id']}"[:256]
    collection: dict[str, Any] = {
        "schema": AUDITUM_COLLECTION_SCHEMA,
        "collection_id": collection_id,
        "collection_kind": "session_weave",
        "missing_member_policy": "surface_absence",
        "title": _sanitize_portable_text(
            f"ORAM session {session_meta['scene']}",
            fallback=f"ORAM session {session_meta['session_id']}",
            max_len=512,
            forbidden_prompts=prompts,
        ),
        "description": "Multi-layer ORAM performance session weave with non-destructive derivation lineage and automated telemetry.",
        "created_at": export_ts,
        "profiles": [ORAM_AUDITUM_PROFILE_ID],
        "logical_ids": [collection_id],
        "members": members,
        "moves": moves,
        "ext": {ORAM_AUDITUM_PROFILE_ID: collection_ext},
    }
    if ties:
        collection["ties"] = ties

    _assert_portable_safety(encounter_packages, forbidden_prompts=prompts)
    _assert_portable_safety(collection, forbidden_prompts=prompts)
    _validate_with_optional_auditum(collection, "collection")

    return {
        "profile_id": ORAM_AUDITUM_PROFILE_ID,
        "encounters": encounter_packages,
        "collection": collection,
    }


def export_encounter_bundle(
    encounter_package: Mapping[str, Any],
    output_dir: Path | str,
    *,
    pack_archive: Path | str | None = None,
    media_files: Sequence[tuple[str, Path | bytes, str, str]] | None = None,
    include_markdown: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Materialize one encounter package into a verified ``.auditum.d/`` (and optional ``.auditum``).

    Requires the optional ``auditum`` package at runtime.
    """
    try:
        from auditum import append_layer, init_bundle, pack, verify
    except ImportError as exc:
        raise ImportError(
            "Optional package 'auditum' is required to materialize and pack .auditum bundles"
        ) from exc

    genesis_id = _check_sha256_ref(encounter_package.get("genesis_id"), "encounter_package.genesis_id")
    layers = encounter_package.get("layers")
    layer_order = encounter_package.get("layer_order")
    if not isinstance(layers, Mapping) or not isinstance(layer_order, Sequence) or not layer_order:
        raise ValueError("encounter_package: missing layers or layer_order")
    if layer_order[0] != genesis_id or genesis_id not in layers:
        raise ValueError("encounter_package: first layer must match genesis_id")

    root_layer = layers[genesis_id]
    raw_media_entries = [
        _validate_and_sanitize_media_entry(m)
        for m in (encounter_package.get("media_entries") or [])
    ]
    if media_files:
        embedded_ids = {mid for mid, _src, _ext, _mime in media_files}
        media_entries_arg = [m for m in raw_media_entries if m.get("id") not in embedded_ids]
    else:
        media_entries_arg = raw_media_entries

    bundle_path, manifest, created_genesis = init_bundle(
        output_dir,
        subject=root_layer["subject"],
        created_at=root_layer["created_at"],
        occurred_at=root_layer.get("occurred_at"),
        time_zone=root_layer.get("time_zone"),
        profiles=[ORAM_AUDITUM_PROFILE_ID],
        logical_ids=list(encounter_package.get("logical_ids") or []),
        media_entries=media_entries_arg or None,
        media_files=list(media_files) if media_files else None,
        media_absence=root_layer.get("media_absence"),
        media_bindings=root_layer.get("media_bindings"),
        capture_apparatus=root_layer.get("capture_apparatus"),
        environment=root_layer.get("environment"),
        ext=root_layer.get("ext"),
        include_markdown=include_markdown,
        overwrite=overwrite,
    )
    if created_genesis != genesis_id:
        raise ValueError(
            f"Genesis digest mismatch while materializing bundle: expected {genesis_id}, got {created_genesis}"
        )

    for expected_lid in layer_order[1:]:
        layer_body = layers[expected_lid]
        appended_id, manifest = append_layer(
            bundle_path,
            layer_body,
            parent_ids=list(layer_body["parent_ids"]),
            created_at=layer_body["created_at"],
            include_markdown=include_markdown,
        )
        if appended_id != expected_lid:
            raise ValueError(
                f"Layer digest mismatch while materializing bundle: expected {expected_lid}, got {appended_id}"
            )

    packed_path: Path | None = None
    if pack_archive is not None:
        packed_path = pack(bundle_path, pack_archive, overwrite=overwrite)
        report = verify(packed_path, verify_signatures=False)
    else:
        report = verify(bundle_path, verify_signatures=False)
    report.raise_if_invalid()

    return {
        "bundle_dir": bundle_path,
        "archive_path": packed_path,
        "genesis_id": created_genesis,
        "head_ids": list(manifest["head_ids"]),
        "manifest": manifest,
    }


# ── Inbound Auditum -> ORAM layer seed helper ────────────────────────

_IMPORT_LAYER_PATH_RE = re.compile(r"^layers/sha256/([0-9a-f]{64})\.json$")
_VALID_PROJECTIONS = frozenset({"full", "thin", "redacted", "absent"})


def _topological_order_layers(
    layers: Mapping[str, Mapping[str, Any]],
    *,
    pruned_layer_ids: set[str],
) -> list[str]:
    """Return deterministic topological order for an Auditum layer DAG (fail closed on missing parents/cycles)."""
    children: dict[str, list[str]] = defaultdict(list)
    pending: dict[str, int] = dict.fromkeys(layers, 0)
    for lid, layer in layers.items():
        parents = layer.get("parent_ids")
        if not isinstance(parents, list):
            raise ValueError(f"layer {lid}: parent_ids must be a list")
        for parent_id in parents:
            _check_sha256_ref(parent_id, f"layer {lid}.parent_ids")
            if parent_id in layers:
                children[parent_id].append(lid)
                pending[lid] += 1
            elif parent_id not in pruned_layer_ids:
                raise ValueError(f"layer {lid}: missing parent {parent_id}")

    def _sort_key(lid: str) -> tuple[str, str]:
        return (_rfc3339_sort_key(layers[lid]["created_at"]), lid)

    ready = sorted((lid for lid, deg in pending.items() if deg == 0), key=_sort_key)
    queue: deque[str] = deque(ready)
    order: list[str] = []
    while queue:
        current = queue.popleft()
        order.append(current)
        newly_ready: list[str] = []
        for child in children[current]:
            pending[child] -= 1
            if pending[child] == 0:
                newly_ready.append(child)
        if newly_ready:
            merged = sorted(list(queue) + newly_ready, key=_sort_key)
            queue = deque(merged)

    if len(order) != len(layers):
        raise ValueError("Cycle detected in Auditum layer DAG")
    return order


def _layer_ancestors(layers: Mapping[str, Mapping[str, Any]], lid: str) -> set[str]:
    seen: set[str] = set()
    stack = list(layers[lid].get("parent_ids", ()))
    while stack:
        parent = stack.pop()
        if parent not in seen and parent in layers:
            seen.add(parent)
            stack.extend(layers[parent].get("parent_ids", ()))
    return seen


def _evaluate_media_release_status(
    layers: Mapping[str, Mapping[str, Any]],
    *,
    genesis_id: str,
    media_sha256: str,
    destination_audience: str | None = None,
    evaluation_time: datetime | str | None = None,
    trusted_authorities: Sequence[str] | None = None,
    approved_receipts: Sequence[str] | None = None,
) -> tuple[bool, bool, list[str], list[str]]:
    """Evaluate active media_release governance receipts for one embedded media digest.

    Returns ``(is_authorized, is_revoked, active_release_layer_ids, authorized_audiences)``.
    """
    eval_key = _rfc3339_sort_key(_format_rfc3339_utc(evaluation_time, "evaluation_time"))
    trusted_set = set(trusted_authorities) if trusted_authorities is not None else None
    approved_set = set(approved_receipts) if approved_receipts is not None else None

    grants: dict[str, tuple[str, str]] = {}
    revocations: dict[str, tuple[str, str]] = {}
    untrusted_revocation = False

    for lid, layer in layers.items():
        if layer.get("kind") != "governance" or layer.get("subtype") != "media_release":
            continue
        created_key = _rfc3339_sort_key(layer["created_at"])
        if created_key > eval_key:
            continue
        releases = layer.get("media_releases")
        if not isinstance(releases, list):
            continue
        raw_authority = layer.get("authority")
        authority = raw_authority if isinstance(raw_authority, str) and raw_authority.strip() else None
        has_valid_layer_attr = authority is not None and ("author" not in layer or layer.get("author") == authority)
        for rel in releases:
            if not isinstance(rel, Mapping):
                continue
            if rel.get("media_sha256") != media_sha256 or rel.get("genesis_id") != genesis_id:
                continue
            audience = rel.get("audience")
            if not isinstance(audience, str) or not audience:
                continue
            if destination_audience is not None and audience != destination_audience:
                continue
            raw_authorized_by = rel.get("authorized_by")
            authorized_by = (
                raw_authorized_by if isinstance(raw_authorized_by, str) and raw_authorized_by.strip() else None
            )
            attribution_valid = (
                has_valid_layer_attr
                and authorized_by == authority
                and ("author" not in rel or rel.get("author") == authority)
            )
            receipt_authorized = (
                attribution_valid
                and (trusted_set is None or authority in trusted_set)
                and (approved_set is None or lid in approved_set)
            )
            if rel.get("revoked") is True:
                if not receipt_authorized:
                    untrusted_revocation = True
                revocations[lid] = (created_key, audience)
            elif receipt_authorized:
                not_before = rel.get("not_before")
                if not_before is not None:
                    if _rfc3339_sort_key(_format_rfc3339_utc(not_before, "media_release.not_before")) > eval_key:
                        continue
                expires_at = rel.get("expires_at")
                if expires_at is not None:
                    if _rfc3339_sort_key(_format_rfc3339_utc(expires_at, "media_release.expires_at")) <= eval_key:
                        continue
                grants[lid] = (created_key, audience)

    if untrusted_revocation:
        return False, True, [], []

    active_ids: list[str] = []
    active_audiences: set[str] = set()
    superseded_revocations: set[str] = set()

    for g_lid, (g_time, g_aud) in grants.items():
        g_ancestors = _layer_ancestors(layers, g_lid)
        matching_revs = {r_lid: r_time for r_lid, (r_time, r_aud) in revocations.items() if r_aud == g_aud}
        if all(g_time > r_time and r_lid in g_ancestors for r_lid, r_time in matching_revs.items()):
            active_ids.append(g_lid)
            active_audiences.add(g_aud)
            superseded_revocations.update(matching_revs)

    has_active_revocation = any(r_lid not in superseded_revocations for r_lid in revocations)
    return bool(active_ids), has_active_revocation, sorted(active_ids), sorted(active_audiences)


def _normalize_auditum_input(
    source: Path | str | Mapping[str, Any] | Any,
    *,
    verify_signatures: bool = False,
) -> dict[str, Any]:
    """Normalize a path, ContainerData, unpacked bundle dict, or encounter package into verified parts."""
    if isinstance(source, (Path, str)):
        try:
            from auditum import load_container, verify_container
            from auditum.errors import AuditumError
        except ImportError as exc:
            raise ImportError(
                "Optional package 'auditum' is required to load .auditum archives or bundles from disk; "
                "pass a decoded bundle dict or install 'auditum'."
            ) from exc
        try:
            container = load_container(Path(source))
            report = verify_container(container, verify_signatures=verify_signatures)
            report.raise_if_invalid()
        except AuditumError as exc:
            raise ValueError(f"Invalid Auditum archive/bundle: {exc.message}") from exc
        layers_from_container: dict[str, dict[str, Any]] = {}
        for entry_path, raw_bytes in container.payloads.items():
            match = _IMPORT_LAYER_PATH_RE.fullmatch(entry_path)
            if match is not None:
                layers_from_container[f"sha256:{match.group(1)}"] = json.loads(raw_bytes.decode("utf-8"))
        manifest = container.manifest
        return {
            "genesis_id": manifest.get("genesis_id"),
            "head_ids": manifest.get("head_ids"),
            "logical_ids": manifest.get("logical_ids") or [],
            "profiles": manifest.get("profiles") or [],
            "projection": manifest.get("projection"),
            "media": manifest.get("media") or [],
            "layers": layers_from_container,
            "verified_entry_digests": dict(container.entry_digests),
        }

    # Support an already-loaded auditum.ContainerData object via duck typing.
    if (
        not isinstance(source, Mapping)
        and hasattr(source, "manifest")
        and hasattr(source, "payloads")
        and hasattr(source, "entry_digests")
    ):
        try:
            from auditum import verify_container
            from auditum.errors import AuditumError
        except ImportError:
            verify_container = None
            AuditumError = None
        if verify_container is not None:
            try:
                report = verify_container(source, verify_signatures=verify_signatures)
                report.raise_if_invalid()
            except AuditumError as exc:
                raise ValueError(f"Invalid Auditum container: {exc.message}") from exc
        elif verify_signatures:
            raise ValueError(
                "verify_signatures=True requires optional package 'auditum' to verify raw layer and signature bytes"
            )
        layers_from_obj: dict[str, dict[str, Any]] = {}
        for entry_path, raw_bytes in source.payloads.items():
            match = _IMPORT_LAYER_PATH_RE.fullmatch(entry_path)
            if match is not None:
                layers_from_obj[f"sha256:{match.group(1)}"] = json.loads(raw_bytes.decode("utf-8"))
        manifest = source.manifest
        return {
            "genesis_id": manifest.get("genesis_id"),
            "head_ids": manifest.get("head_ids"),
            "logical_ids": manifest.get("logical_ids") or [],
            "profiles": manifest.get("profiles") or [],
            "projection": manifest.get("projection"),
            "media": manifest.get("media") or [],
            "layers": layers_from_obj,
            "verified_entry_digests": dict(source.entry_digests),
        }

    if not isinstance(source, Mapping):
        raise ValueError("source: expected a decoded Auditum bundle dict, ContainerData, or .auditum path")

    if verify_signatures:
        raise ValueError(
            "verify_signatures=True is not supported for decoded dictionary imports; "
            "pass a .auditum archive, .auditum.d bundle path, or ContainerData with raw signature/layer bytes"
        )

    # Shape 1: single encounter layer dict directly
    if source.get("schema") == AUDITUM_LAYER_SCHEMA and source.get("kind") == "encounter":
        enc_copy = deepcopy(dict(source))
        gid = sha256_jcs(enc_copy)
        ext_profiles = sorted(enc_copy["ext"].keys()) if isinstance(enc_copy.get("ext"), Mapping) else []
        return {
            "genesis_id": gid,
            "head_ids": [gid],
            "logical_ids": [],
            "profiles": ext_profiles,
            "projection": None,
            "media": [],
            "layers": {gid: enc_copy},
            "verified_entry_digests": None,
        }

    # Shape 2: unpacked archive/bundle dict with "manifest"
    manifest_obj = source.get("manifest")
    if isinstance(manifest_obj, Mapping):
        fmt = manifest_obj.get("format")
        if fmt is not None and fmt != "auditum/1":
            raise ValueError(f"Unsupported Auditum manifest format: {fmt!r}")
        raw_layers = source.get("layers")
        has_head_ids = "head_ids" in manifest_obj or "head_ids" in source
        declared_heads = (
            manifest_obj["head_ids"]
            if "head_ids" in manifest_obj
            else (source["head_ids"] if "head_ids" in source else None)
        )
        return {
            "genesis_id": manifest_obj["genesis_id"] if "genesis_id" in manifest_obj else source.get("genesis_id"),
            "head_ids": declared_heads,
            "has_head_ids": has_head_ids,
            "logical_ids": manifest_obj.get("logical_ids") or source.get("logical_ids") or [],
            "profiles": manifest_obj.get("profiles") or source.get("profiles") or [],
            "projection": manifest_obj.get("projection") or source.get("projection"),
            "media": manifest_obj.get("media") or source.get("media") or source.get("media_entries") or [],
            "layers": raw_layers,
            "verified_entry_digests": None,
        }

    # Shape 3: encounter package dict (e.g. session_to_auditum() encounter or GERM/Khipu bundle dict)
    if "layers" in source:
        return {
            "genesis_id": source.get("genesis_id"),
            "head_ids": source["head_ids"] if "head_ids" in source else None,
            "has_head_ids": "head_ids" in source,
            "logical_ids": source.get("logical_ids") or [],
            "profiles": source.get("profiles") or [],
            "projection": source.get("projection"),
            "media": source.get("media_entries") or source.get("media") or [],
            "layers": source.get("layers"),
            "verified_entry_digests": None,
        }

    raise ValueError("source: unrecognized Auditum archive/bundle structure (missing 'manifest' or 'layers')")


def import_auditum_to_layer(
    source: Path | str | Mapping[str, Any] | Any,
    *,
    verify_signatures: bool = False,
    allow_embedded_audio: bool = True,
    require_media_release: bool = False,
    destination_audience: str | None = None,
    evaluation_time: datetime | str | None = None,
    trusted_authorities: Sequence[str] | None = None,
    approved_receipts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Extract a verified ORAM layer seed payload from an upstream Auditum Record.

    Accepts either a decoded Auditum archive/bundle dict (standalone, no optional
    ``auditum`` dependency required) or a filesystem path to a ``.auditum`` archive
    or ``.auditum.d/`` bundle directory (verified via optional ``auditum``).

    Returns a clean, portable seed dictionary with ``source_genesis_ids``,
    ``genesis_id``, ``head_ids``, ``subject``, ``summary``, ``listening_context``,
    ``orientation_sha256``, ``embedded_audio``, ``audio_authorized``, and
    ``media_absences`` ready to seed an ORAM looper layer and thread its upstream
    identity into ``render_to_derivation_layer(..., source_genesis_ids=...)``.

    Never copies private ``disclosures/`` payloads, raw upstream prompt prose,
    credentials, or local filesystem paths. Revoked or forgotten embedded media
    is excluded fail-closed.
    """
    snapshot = _normalize_auditum_input(source, verify_signatures=verify_signatures)
    raw_layers = snapshot["layers"]

    layers: dict[str, dict[str, Any]] = {}
    if isinstance(raw_layers, Mapping):
        for declared_id, raw_layer in raw_layers.items():
            checked_id = _check_sha256_ref(declared_id, "layers key")
            if not isinstance(raw_layer, Mapping):
                raise ValueError(f"layer {checked_id}: expected JSON object")
            layer_copy = deepcopy(dict(raw_layer))
            if layer_copy.get("schema") != AUDITUM_LAYER_SCHEMA:
                raise ValueError(f"layer {checked_id}: unsupported schema {layer_copy.get('schema')!r}")
            kind = layer_copy.get("kind")
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError(f"layer {checked_id}: missing layer kind")
            _format_rfc3339_utc(layer_copy.get("created_at"), f"layer {checked_id}.created_at")
            actual_id = sha256_jcs(layer_copy)
            if actual_id != checked_id:
                raise ValueError(
                    f"layer digest mismatch: declared {checked_id}, computed {actual_id}"
                )
            layers[actual_id] = layer_copy
    elif isinstance(raw_layers, Sequence) and not isinstance(raw_layers, (str, bytes)):
        for idx, raw_layer in enumerate(raw_layers):
            if not isinstance(raw_layer, Mapping):
                raise ValueError(f"layers[{idx}]: expected JSON object")
            layer_copy = deepcopy(dict(raw_layer))
            if layer_copy.get("schema") != AUDITUM_LAYER_SCHEMA:
                raise ValueError(f"layers[{idx}]: unsupported schema {layer_copy.get('schema')!r}")
            kind = layer_copy.get("kind")
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError(f"layers[{idx}]: missing layer kind")
            _format_rfc3339_utc(layer_copy.get("created_at"), f"layers[{idx}].created_at")
            actual_id = sha256_jcs(layer_copy)
            layers[actual_id] = layer_copy
    else:
        raise ValueError("layers: expected non-empty mapping or sequence of auditum.layer/1 objects")

    if not layers:
        raise ValueError("Auditum bundle contains zero layers")

    # Identify encounter root and verify genesis_id.
    encounter_ids = [lid for lid, lyr in layers.items() if lyr.get("kind") == "encounter"]
    if len(encounter_ids) != 1:
        raise ValueError(f"Auditum bundle must contain exactly one encounter layer, found {len(encounter_ids)}")
    genesis_id = encounter_ids[0]
    encounter = layers[genesis_id]
    if encounter.get("parent_ids") != []:
        raise ValueError("Encounter layer must have empty parent_ids")

    declared_genesis = snapshot.get("genesis_id")
    if declared_genesis is not None:
        checked_genesis = _check_sha256_ref(declared_genesis, "genesis_id")
        if checked_genesis != genesis_id:
            raise ValueError(
                f"genesis_id mismatch: manifest/package declared {checked_genesis}, encounter is {genesis_id}"
            )

    # Collect forgetting/pruning declarations before topological validation.
    pruned_layer_ids: set[str] = set()
    pruned_media_sha256: set[str] = set()
    for lyr in layers.values():
        if lyr.get("kind") == "forgetting":
            for pid in lyr.get("pruned_layer_ids") or ():
                pruned_layer_ids.add(_check_sha256_ref(pid, "forgetting.pruned_layer_ids"))
            for msha in lyr.get("pruned_media_sha256") or ():
                pruned_media_sha256.add(_check_sha256_hex(msha, "forgetting.pruned_media_sha256"))

    topo_order = _topological_order_layers(layers, pruned_layer_ids=pruned_layer_ids)

    # Resolve head_ids (declared or DAG tips).
    referenced_parents = {p for lyr in layers.values() for p in lyr.get("parent_ids", ())}
    computed_heads = sorted(lid for lid in layers if lid not in referenced_parents)
    raw_heads = snapshot.get("head_ids")
    if snapshot.get("has_head_ids") or raw_heads is not None:
        resolved_heads = _check_sha256_ref_list(raw_heads, "head_ids", min_items=1)
        for hid in resolved_heads:
            if hid not in layers:
                raise ValueError(f"head_ids: unknown layer {hid}")
        if sorted(resolved_heads) != computed_heads:
            raise ValueError(
                f"head_ids mismatch: declared {sorted(resolved_heads)}, computed DAG tips {computed_heads}"
            )
    else:
        resolved_heads = computed_heads

    # Sanitize profiles, logical_ids, and projection.
    profile_set: list[str] = []
    seen_profiles: set[str] = set()
    raw_profiles = snapshot.get("profiles") or ()
    if isinstance(raw_profiles, Sequence) and not isinstance(raw_profiles, (str, bytes)):
        for prof in raw_profiles:
            if isinstance(prof, str) and _PROFILE_ID_RE.fullmatch(prof) and prof not in seen_profiles:
                seen_profiles.add(prof)
                profile_set.append(prof)
    for lid in topo_order:
        ext_map = layers[lid].get("ext")
        if isinstance(ext_map, Mapping):
            for prof in sorted(ext_map.keys()):
                if isinstance(prof, str) and _PROFILE_ID_RE.fullmatch(prof) and prof not in seen_profiles:
                    seen_profiles.add(prof)
                    profile_set.append(prof)

    clean_logical_ids: list[str] = []
    raw_logical_ids = snapshot.get("logical_ids") or ()
    if isinstance(raw_logical_ids, Sequence) and not isinstance(raw_logical_ids, (str, bytes)):
        for log_id in raw_logical_ids:
            if isinstance(log_id, str) and log_id.strip():
                cleaned = _sanitize_portable_text(log_id, fallback="", max_len=512)
                if cleaned and cleaned not in clean_logical_ids:
                    clean_logical_ids.append(cleaned)

    raw_projection = snapshot.get("projection")
    clean_projection = raw_projection if raw_projection in _VALID_PROJECTIONS else None

    # Validate encounter media_bindings cross-check table if present.
    bindings_by_id: dict[str, Mapping[str, Any]] = {}
    raw_bindings = encounter.get("media_bindings")
    if isinstance(raw_bindings, Sequence) and not isinstance(raw_bindings, (str, bytes)):
        for binding in raw_bindings:
            if isinstance(binding, Mapping) and isinstance(binding.get("media_id"), str):
                bindings_by_id[binding["media_id"]] = binding

    # Extract authorized embedded audio metadata and honest absences.
    embedded_audio: list[dict[str, Any]] = []
    media_absences: list[dict[str, Any]] = []
    external_media_refs: list[dict[str, Any]] = []
    verified_digests = snapshot.get("verified_entry_digests")

    raw_media = snapshot.get("media") or ()
    if not isinstance(raw_media, Sequence) or isinstance(raw_media, (str, bytes)):
        raise ValueError("media: expected sequence of media entries")

    for raw_entry in raw_media:
        entry = _validate_and_sanitize_media_entry(raw_entry)
        mid = entry["id"]
        status = entry["status"]

        if status == "embedded":
            sha = entry["sha256"]
            byte_len = entry["bytes"]
            mime = entry["mime"]
            rel_path = entry["path"]

            if mid in bindings_by_id:
                binding = bindings_by_id[mid]
                if (
                    binding.get("sha256") != sha
                    or binding.get("byte_length") != byte_len
                    or binding.get("mime_type") != mime
                ):
                    raise ValueError(
                        f"media {mid}: embedded entry conflicts with encounter media_bindings"
                    )

            if sha in pruned_media_sha256:
                media_absences.append(
                    {
                        "id": mid,
                        "status": "absent",
                        "absence_kind": "forgotten",
                        "attributed_to": "auditum-forgetting",
                    }
                )
                continue

            release_ok, is_revoked, release_ids, audiences = _evaluate_media_release_status(
                layers,
                genesis_id=genesis_id,
                media_sha256=sha,
                destination_audience=destination_audience,
                evaluation_time=evaluation_time,
                trusted_authorities=trusted_authorities,
                approved_receipts=approved_receipts,
            )
            if is_revoked:
                media_absences.append(
                    {
                        "id": mid,
                        "status": "withheld",
                        "absence_kind": "refused",
                        "attributed_to": "auditum-media-release-revocation",
                    }
                )
                continue

            if not allow_embedded_audio or (require_media_release and not release_ok):
                continue

            verified_in_container = False
            if isinstance(verified_digests, Mapping):
                digest_tuple = verified_digests.get(rel_path)
                if digest_tuple != (byte_len, sha):
                    raise ValueError(
                        f"media {mid}: container entry digest mismatch for {rel_path}"
                    )
                verified_in_container = True

            audio_meta: dict[str, Any] = {
                "id": mid,
                "sha256": sha,
                "bytes": byte_len,
                "mime": mime,
                "path": rel_path,
                "media_release_authorized": release_ok,
                "verified_in_container": verified_in_container,
            }
            if release_ids:
                audio_meta["media_release_layer_ids"] = release_ids
            if audiences:
                audio_meta["authorized_audiences"] = audiences
            for opt_k in ("duration_ms", "sample_rate_hz", "channels", "seektable_present"):
                if opt_k in entry:
                    audio_meta[opt_k] = entry[opt_k]
            embedded_audio.append(audio_meta)

        elif status in ("withheld", "absent", "ephemeral_local"):
            absence_item: dict[str, Any] = {
                "id": mid,
                "status": status,
                "absence_kind": entry["absence_kind"],
                "attributed_to": entry["attributed_to"],
            }
            if "note" in entry:
                absence_item["note"] = entry["note"]
            media_absences.append(absence_item)
        elif status == "external":
            ext_item: dict[str, Any] = {
                "id": mid,
                "sha256": entry["sha256"],
                "bytes": entry["bytes"],
                "mime": entry["mime"],
                "resolvers": list(entry["resolvers"]),
            }
            for opt_k in ("duration_ms", "sample_rate_hz", "channels"):
                if opt_k in entry:
                    ext_item[opt_k] = entry[opt_k]
            external_media_refs.append(ext_item)

    if not media_absences and isinstance(encounter.get("media_absence"), Mapping):
        ma = encounter["media_absence"]
        abs_kind = ma.get("absence_kind")
        attr_to = _sanitize_portable_text(ma.get("attributed_to"), fallback="", max_len=512)
        if abs_kind in _VALID_ABSENCE_KINDS and attr_to:
            item: dict[str, Any] = {
                "status": "absent",
                "absence_kind": abs_kind,
                "attributed_to": attr_to,
            }
            clean_note = _sanitize_portable_text(ma.get("note"), fallback="", max_len=2048)
            if clean_note:
                item["note"] = clean_note
            media_absences.append(item)

    # Extract subject, observations, orientation_sha256, and upstream derivation lineage.
    subject = _sanitize_portable_text(
        encounter.get("subject"),
        fallback=f"auditum-{genesis_id[7:19]}",
        max_len=512,
    )

    observations: list[dict[str, Any]] = []
    observation_layer_ids: list[str] = []
    derivation_layer_ids: list[str] = []
    upstream_source_genesis_ids: list[str] = []
    upstream_prompt_sha256: list[str] = []
    upstream_operations: list[dict[str, Any]] = []
    latest_orientation: str | None = None
    latest_obs_summary: str | None = None
    has_human_observation = False

    for lid in topo_order:
        if lid in pruned_layer_ids:
            continue
        lyr = layers[lid]
        kind = lyr.get("kind")

        if kind == "observation":
            observation_layer_ids.append(lid)
            raw_listener = lyr.get("listener") if isinstance(lyr.get("listener"), Mapping) else {}
            listener_type = str(raw_listener.get("type") or "unknown")
            listener_clean: dict[str, Any] = {
                "type": _safe_identifier(listener_type, "unknown", max_len=32),
                "id": _sanitize_portable_text(raw_listener.get("id"), fallback="unknown-listener", max_len=512),
            }
            listener_label = _sanitize_portable_text(raw_listener.get("label"), fallback="", max_len=256)
            if listener_label:
                listener_clean["label"] = listener_label

            obs_item: dict[str, Any] = {
                "layer_id": lid,
                "created_at": _format_rfc3339_utc(lyr.get("created_at"), f"layer {lid}.created_at"),
                "listener": listener_clean,
                "time_basis": lyr.get("time_basis") if lyr.get("time_basis") in _VALID_TIME_BASES else "unanchored",
            }
            if isinstance(lyr.get("listening_mode"), str) and lyr["listening_mode"].strip():
                obs_item["listening_mode"] = _sanitize_portable_text(lyr["listening_mode"], fallback="", max_len=128)
            raw_perms = lyr.get("claim_permissions")
            perms_clean: dict[str, bool] | None = None
            if isinstance(raw_perms, Mapping):
                perms_clean = {
                    k: bool(v)
                    for k, v in raw_perms.items()
                    if k
                    in (
                        "heard_allowed",
                        "measured_allowed",
                        "inferred_allowed",
                        "interpreted_allowed",
                        "speculative_allowed",
                    )
                    and isinstance(v, bool)
                }
                if perms_clean:
                    obs_item["claim_permissions"] = perms_clean
            if listener_clean["type"] == "human" and (perms_clean is None or perms_clean.get("heard_allowed") is not False):
                has_human_observation = True

            raw_orient = lyr.get("orientation_sha256")
            if raw_orient is not None:
                checked_orient = _check_sha256_hex(raw_orient, f"layer {lid}.orientation_sha256")
                obs_item["orientation_sha256"] = checked_orient
                latest_orientation = checked_orient

            obs_summary = _sanitize_portable_text(lyr.get("summary"), fallback="", max_len=1024)
            if obs_summary:
                obs_item["summary"] = obs_summary
                latest_obs_summary = obs_summary

            tier_names: list[str] = []
            for tier in lyr.get("tiers") or ():
                if isinstance(tier, Mapping) and isinstance(tier.get("name"), str):
                    tname = _sanitize_portable_text(tier["name"], fallback="", max_len=128)
                    if tname:
                        tier_names.append(tname)
            if tier_names:
                obs_item["tiers"] = tier_names

            raw_limits = lyr.get("limits")
            if isinstance(raw_limits, Sequence) and not isinstance(raw_limits, (str, bytes)):
                clean_limits = [
                    c for c in (_sanitize_portable_text(lim, fallback="", max_len=512) for lim in raw_limits) if c
                ]
                if clean_limits:
                    obs_item["limits"] = clean_limits

            observations.append(obs_item)

        elif kind == "derivation":
            derivation_layer_ids.append(lid)
            for sgid in lyr.get("source_genesis_ids") or ():
                checked_sgid = _check_sha256_ref(sgid, f"layer {lid}.source_genesis_ids")
                if checked_sgid not in upstream_source_genesis_ids:
                    upstream_source_genesis_ids.append(checked_sgid)
            p_sha = lyr.get("prompt_sha256")
            if p_sha is not None:
                checked_psha = _check_sha256_hex(p_sha, f"layer {lid}.prompt_sha256")
                if checked_psha not in upstream_prompt_sha256:
                    upstream_prompt_sha256.append(checked_psha)
            op_name = _sanitize_portable_text(lyr.get("operation"), fallback="", max_len=128)
            rev = lyr.get("reversibility") if lyr.get("reversibility") in _VALID_REVERSIBILITY else "unknown"
            if op_name:
                upstream_operations.append({"layer_id": lid, "operation": op_name, "reversibility": rev})

    listening_context: dict[str, Any] = {
        "encounter_created_at": _format_rfc3339_utc(encounter.get("created_at"), "encounter.created_at"),
        "observations": observations,
        "observation_layer_ids": observation_layer_ids,
        "derivation_layer_ids": derivation_layer_ids,
        "upstream_source_genesis_ids": upstream_source_genesis_ids,
        "upstream_prompt_sha256": upstream_prompt_sha256,
        "has_human_observation": has_human_observation,
    }
    if encounter.get("occurred_at") is not None:
        listening_context["occurred_at"] = _format_rfc3339_utc(encounter["occurred_at"], "encounter.occurred_at")
    if isinstance(encounter.get("time_zone"), str) and encounter["time_zone"].strip():
        clean_tz = _sanitize_portable_text(encounter["time_zone"], fallback="", max_len=128)
        if clean_tz:
            listening_context["time_zone"] = clean_tz
    if isinstance(encounter.get("environment"), Mapping):
        clean_env = _sanitize_nested_value(encounter["environment"])
        if clean_env:
            listening_context["environment"] = clean_env
    if isinstance(encounter.get("capture_apparatus"), Mapping):
        clean_cap = _sanitize_nested_value(encounter["capture_apparatus"])
        if clean_cap:
            listening_context["capture_apparatus"] = clean_cap
    if upstream_operations:
        listening_context["upstream_operations"] = upstream_operations
    if external_media_refs:
        listening_context["external_media"] = external_media_refs

    if latest_obs_summary:
        summary = latest_obs_summary
    elif observations or derivation_layer_ids:
        summary = _sanitize_portable_text(
            f"{subject} ({len(observations)} observation(s), {len(derivation_layer_ids)} derivation(s))",
            fallback=subject,
            max_len=1024,
        )
    else:
        summary = subject

    suggested_layer_name = _safe_identifier(subject, f"auditum_{genesis_id[7:15]}", max_len=48)

    seed: dict[str, Any] = {
        "genesis_id": genesis_id,
        "source_genesis_ids": [genesis_id],
        "head_ids": resolved_heads,
        "logical_ids": clean_logical_ids,
        "profiles": profile_set,
        "projection": clean_projection,
        "subject": subject,
        "summary": summary,
        "suggested_layer_name": suggested_layer_name,
        "source_type": "imported",
        "listening_context": listening_context,
        "orientation_sha256": latest_orientation,
        "embedded_audio": embedded_audio,
        "audio_authorized": bool(embedded_audio)
        and all(item.get("media_release_authorized") is True for item in embedded_audio),
        "media_absences": media_absences,
    }
    _assert_portable_safety(seed)
    return seed


__all__ = [
    "AUDITUM_COLLECTION_SCHEMA",
    "AUDITUM_LAYER_SCHEMA",
    "ORAM_AUDITUM_PROFILE_ID",
    "analysis_to_observation_layer",
    "canonicalize_jcs",
    "command_to_collection_move",
    "export_encounter_bundle",
    "import_auditum_to_layer",
    "layer_to_encounter_layer",
    "prompt_sha256",
    "render_to_derivation_layer",
    "session_to_auditum",
    "sha256_jcs",
    "sha256_jcs_hex",
]
