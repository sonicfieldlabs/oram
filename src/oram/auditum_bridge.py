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
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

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

_ABSENT_MEMBER_STATUSES = frozenset({"forgotten", "withheld", "unavailable"})
_VALID_TIME_BASES = frozenset({"media_offset_ms", "utc_iso", "unanchored"})
_VALID_CONTEXT_POLICIES = frozenset({"independent", "informed"})
_VALID_REVERSIBILITY = frozenset({"reversible", "lossy", "irreversible", "unknown"})
_VALID_ABSENCE_KINDS = frozenset({"refused", "not_retained", "unavailable", "forgotten", "non_audio"})
_VALID_MOVE_ROLES = frozenset({"listening", "reasoning", "sounding", "decision", "evaluation"})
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

# Patterns matching local paths, Windows paths, file/private URIs, and slash-spaced
# tokens that must never appear in portable Auditum exports.
_FILE_URI_RE = re.compile(r"\bfile://[^\s\"'<>]+", re.IGNORECASE)
_PRIVATE_URL_RE = re.compile(
    r"\b(?:http://[^\s\"'<>]+|https://(?:localhost|127\.[^\s/\"'<>]*|10\.[^\s/\"'<>]*|"
    r"192\.168\.[^\s/\"'<>]*|172\.(?:1[6-9]|2[0-9]|3[0-1])\.[^\s/\"'<>]*|\[::1\])[^\s\"'<>]*)",
    re.IGNORECASE,
)
_WIN_PATH_RE = re.compile(r"(?:^|(?<=\s)|(?<=[\(\[\"'=]))[A-Za-z]:[\\/][^\s\"'<>)\]]+")
_UNC_PATH_RE = re.compile(r"\\\\[^\s\"'<>)\]]+")
_UNIX_PATH_RE = re.compile(
    r"(?:^|(?<=\s)|(?<=[\(\[\"'=]))(?:~[^\s/\"'<>)\]]*/|\.\.?/|/[^\s\"'<>)\]]*)"
)
_SINGLE_LETTER_COLON_RE = re.compile(r"(?:^|(?<=[^a-zA-Z0-9_/+.-]))([a-zA-Z]):(?=[^\s\"'<>:])")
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

_COMMAND_STATUS_TO_OUTCOME: dict[str, str] = {
    "ok": "accepted",
    "error": "failed",
    "rejected": "rejected",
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


# ── Validation and sanitization helpers ──────────────────────────────


def prompt_sha256(prompt: str) -> str:
    """Return the lowercase 64-hex SHA-256 digest of a non-empty prompt string."""
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt: expected non-empty string")
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _round_num(value: float, digits: int = 6) -> int | float:
    val = round(float(value), digits)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    if val == 0.0:
        return 0
    return int(val) if val.is_integer() else val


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
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{name}: invalid RFC 3339 timestamp {value!r}") from None
    return _format_rfc3339_utc(parsed, name)


def _sanitize_portable_text(value: Any, *, fallback: str = "", max_len: int = 256) -> str:
    """Scrub secrets, local paths, private URLs, and Auditum unsafe-text tokens."""
    if value is None:
        return fallback
    text = str(value).strip()
    if not text:
        return fallback
    text = redact_text(text) or ""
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


def _safe_identifier(value: Any, fallback: str) -> str:
    cleaned = _sanitize_portable_text(value, fallback="")
    cleaned = _SAFE_SEGMENT_RE.sub("_", cleaned).strip("._-")
    return cleaned[:128] if cleaned else fallback


def _sanitize_nested_value(value: Any) -> Any:
    """Recursively sanitize portable metadata values (never emitting paths or non-finite floats)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _round_num(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return _sanitize_portable_text(value, fallback="", max_len=512)
    if isinstance(value, (list, tuple)):
        return [_sanitize_nested_value(item) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            k = _sanitize_portable_text(key, fallback="", max_len=128)
            if not k or k.lower() in {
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
                "token",
                "secret",
            }:
                continue
            out[k] = _sanitize_nested_value(item)
        return out
    return _sanitize_portable_text(value, fallback="", max_len=256)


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


# ── ORAM data extraction ─────────────────────────────────────────────


def _enum_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value.value) if hasattr(value, "value") else str(value)


def _extract_layer_info(
    layer: Layer | Mapping[str, Any],
    *,
    default_sample_rate: int = 44100,
    default_channels: int = 2,
) -> dict[str, Any]:
    """Normalize an in-memory ``oram.types.Layer`` or ``session.json`` layer dict."""
    if isinstance(layer, Layer):
        sample_rate = int(layer.sample_rate or default_sample_rate)
        channels = int(layer.channels or (layer.buffer.shape[1] if layer.buffer.ndim == 2 else default_channels))
        frames = int(layer.length_samples)
        duration = (
            float(layer.duration_seconds)
            if layer.duration_seconds > 0
            else (frames / sample_rate if frames > 0 and sample_rate > 0 else 0.0)
        )
        source_type = _enum_str(layer.source_type, "recorded")
        is_generated = bool(layer.is_generated or source_type == "generated")
        looper = asdict(layer.looper) if is_dataclass(layer.looper) else {}
        sampler = asdict(layer.sampler) if is_dataclass(layer.sampler) else {}
        return {
            "slot": int(layer.slot) + 1,
            "layer_id": str(layer.id or f"layer-{int(layer.slot) + 1:03d}"),
            "name": _sanitize_portable_text(layer.name or f"layer_{int(layer.slot) + 1}", fallback=f"layer_{int(layer.slot) + 1}"),
            "take_id": str(layer.take_id) if layer.take_id else None,
            "audio_id": str(layer.audio_id) if layer.audio_id else None,
            "parent_layer_id": str(layer.parent_layer_id) if layer.parent_layer_id else None,
            "parent_take_id": str(layer.parent_take_id) if layer.parent_take_id else None,
            "unresolved_parent_layer_id": (
                str(layer.unresolved_parent_layer_id) if layer.unresolved_parent_layer_id else None
            ),
            "source_type": source_type,
            "layer_mode": _enum_str(layer.layer_mode, "recorder"),
            "sample_rate": sample_rate,
            "channels": channels,
            "frames": frames,
            "duration_seconds": duration,
            "muted": bool(layer.muted),
            "solo": bool(layer.solo),
            "volume": float(layer.volume),
            "pan": float(layer.pan),
            "speed": float(layer.speed),
            "reverse": bool(layer.reverse),
            "one_shot": bool(layer.one_shot),
            "pitch_semitones": float(layer.pitch_semitones),
            "filter_type": _sanitize_portable_text(layer.filter_type, fallback="") or None,
            "filter_cutoff_hz": float(layer.filter_cutoff_hz) if layer.filter_cutoff_hz is not None else None,
            "reverb_amount": float(layer.reverb_amount),
            "grain_density": float(layer.grain_density),
            "grain_size_ms": float(layer.grain_size_ms),
            "grain_jitter": float(layer.grain_jitter),
            "looper": looper,
            "sampler": sampler,
            "inpaint_regions": [[int(a), int(b)] for a, b in (layer.inpaint_regions or [])],
            "effects_applied": [
                _safe_identifier(e, "effect") for e in (layer.effects_applied or []) if str(e).strip()
            ],
            "is_generated": is_generated,
            "generation_depth": int(layer.generation_depth),
            "generation_engine": _enum_str(layer.generation_engine, "auto"),
            "engine_provider": _sanitize_portable_text(layer.engine_provider, fallback=""),
            "generation_model": _sanitize_portable_text(layer.generation_model, fallback=""),
            "listening_route": _enum_str(layer.listening_route, "hybrid"),
            "generation_prompt": layer.generation_prompt if isinstance(layer.generation_prompt, str) and layer.generation_prompt else None,
            "buffer": layer.buffer if not layer.is_empty else None,
            "stem_sha256": None,
            "is_empty": bool(layer.is_empty),
        }

    if not isinstance(layer, Mapping):
        raise ValueError("layer: expected oram.types.Layer or session.json layer mapping")

    raw_slot = layer.get("id", layer.get("slot"))
    if isinstance(raw_slot, int) and raw_slot >= 1:
        slot = raw_slot
    elif isinstance(layer.get("slot"), int) and layer["slot"] >= 0:
        slot = int(layer["slot"]) + 1
    else:
        slot = 1

    playback = layer.get("playback") if isinstance(layer.get("playback"), Mapping) else {}
    sample_rate = int(layer.get("sample_rate") or default_sample_rate)
    channels = int(layer.get("channels") or default_channels)
    frames = int(layer.get("frames") or 0)
    raw_dur = layer.get("duration_seconds")
    duration = (
        float(raw_dur)
        if _is_finite_number(raw_dur) and float(raw_dur) >= 0
        else (frames / sample_rate if frames > 0 and sample_rate > 0 else 0.0)
    )
    source_type = _enum_str(layer.get("source_type"), "recorded")
    is_generated = bool(layer.get("is_generated") or source_type == "generated")
    raw_sha = layer.get("sha256")
    stem_sha = raw_sha if isinstance(raw_sha, str) and _SHA256_HEX_RE.fullmatch(raw_sha) else None
    raw_prompt = layer.get("generation_prompt")
    prompt = raw_prompt if isinstance(raw_prompt, str) and raw_prompt else None
    raw_effects = layer.get("effects") if layer.get("effects") is not None else layer.get("effects_applied", [])
    return {
        "slot": slot,
        "layer_id": str(layer.get("layer_id") or f"layer-{slot:03d}"),
        "name": _sanitize_portable_text(layer.get("name") or f"layer_{slot}", fallback=f"layer_{slot}"),
        "take_id": str(layer["take_id"]) if layer.get("take_id") else None,
        "audio_id": str(layer["audio_id"]) if layer.get("audio_id") else None,
        "parent_layer_id": str(layer["parent_layer_id"]) if layer.get("parent_layer_id") else None,
        "parent_take_id": str(layer["parent_take_id"]) if layer.get("parent_take_id") else None,
        "unresolved_parent_layer_id": (
            str(layer["unresolved_parent_layer_id"]) if layer.get("unresolved_parent_layer_id") else None
        ),
        "source_type": source_type,
        "layer_mode": _enum_str(playback.get("layer_mode", layer.get("layer_mode")), "recorder"),
        "sample_rate": sample_rate,
        "channels": channels,
        "frames": frames,
        "duration_seconds": duration,
        "muted": bool(layer.get("muted", False)),
        "solo": bool(playback.get("solo", layer.get("solo", False))),
        "volume": float(playback.get("volume", layer.get("volume", 1.0))),
        "pan": float(playback.get("pan", layer.get("pan", 0.0))),
        "speed": float(playback.get("speed", layer.get("speed", 1.0))),
        "reverse": bool(playback.get("reverse", layer.get("reverse", False))),
        "one_shot": bool(playback.get("one_shot", layer.get("one_shot", False))),
        "pitch_semitones": float(playback.get("pitch_semitones", layer.get("pitch_semitones", 0.0))),
        "filter_type": _sanitize_portable_text(playback.get("filter_type", layer.get("filter_type")), fallback="") or None,
        "filter_cutoff_hz": (
            float(playback["filter_cutoff_hz"])
            if _is_finite_number(playback.get("filter_cutoff_hz"))
            else (float(layer["filter_cutoff_hz"]) if _is_finite_number(layer.get("filter_cutoff_hz")) else None)
        ),
        "reverb_amount": float(playback.get("reverb_amount", layer.get("reverb_amount", 0.0))),
        "grain_density": float(playback.get("grain_density", layer.get("grain_density", 0.0))),
        "grain_size_ms": float(playback.get("grain_size_ms", layer.get("grain_size_ms", 120.0))),
        "grain_jitter": float(playback.get("grain_jitter", layer.get("grain_jitter", 0.0))),
        "looper": dict(playback.get("looper") or layer.get("looper") or {}),
        "sampler": dict(playback.get("sampler") or layer.get("sampler") or {}),
        "inpaint_regions": [[int(a), int(b)] for a, b in (layer.get("inpaint_regions") or [])],
        "effects_applied": [_safe_identifier(e, "effect") for e in (raw_effects or []) if str(e).strip()],
        "is_generated": is_generated,
        "generation_depth": int(layer.get("generation_depth") or 0),
        "generation_engine": _enum_str(layer.get("generation_engine"), "auto"),
        "engine_provider": _sanitize_portable_text(layer.get("engine_provider"), fallback=""),
        "generation_model": _sanitize_portable_text(layer.get("generation_model"), fallback=""),
        "listening_route": _enum_str(layer.get("listening_route"), "hybrid"),
        "generation_prompt": prompt,
        "buffer": None,
        "stem_sha256": stem_sha,
        "is_empty": frames == 0 and duration == 0.0 and not layer.get("take_id") and not stem_sha,
    }


def _extract_session_meta(session: OramSession | Mapping[str, Any] | None) -> dict[str, Any]:
    if session is None:
        return {}
    if isinstance(session, OramSession):
        return {
            "session_id": _safe_identifier(session.id, "oram_session"),
            "scene": _sanitize_portable_text(session.scene, fallback="oram_session", max_len=256),
            "created_at": _format_rfc3339_utc(session.created_at, "session.created_at"),
            "sample_rate": int(session.sample_rate or 44100),
            "bpm": float(session.bpm) if _is_finite_number(session.bpm) else None,
            "mode": _enum_str(session.mode, "record"),
            "edit_revision": int(session.edit_revision),
            "schema_version": "3.0",
        }
    if isinstance(session, Mapping):
        raw_id = session.get("session") or session.get("id") or "oram_session"
        raw_date = session.get("date") or session.get("created_at") or session.get("saved_at")
        raw_bpm = session.get("bpm")
        return {
            "session_id": _safe_identifier(raw_id, "oram_session"),
            "scene": _sanitize_portable_text(session.get("scene") or raw_id, fallback="oram_session", max_len=256),
            "created_at": _format_rfc3339_utc(raw_date, "session.date") if raw_date else _format_rfc3339_utc(None),
            "sample_rate": int(session.get("sample_rate") or 44100),
            "bpm": float(raw_bpm) if _is_finite_number(raw_bpm) else None,
            "mode": _sanitize_portable_text(session.get("mode"), fallback="record", max_len=64),
            "edit_revision": int(session.get("edit_revision") or 0),
            "schema_version": _sanitize_portable_text(session.get("schema_version") or "3.0", fallback="3.0", max_len=32),
        }
    raise ValueError("session: expected OramSession, mapping, or None")


def _build_oram_layer_ext(info: dict[str, Any], session_meta: dict[str, Any]) -> dict[str, Any]:
    ext: dict[str, Any] = {
        "slot": info["slot"],
        "layer_id": _safe_identifier(info["layer_id"], f"layer-{info['slot']:03d}"),
        "name": info["name"],
        "source_type": _safe_identifier(info["source_type"], "recorded"),
        "layer_mode": _safe_identifier(info["layer_mode"], "recorder"),
        "frames": info["frames"],
        "duration_seconds": _round_num(info["duration_seconds"], 6),
        "muted": info["muted"],
        "solo": info["solo"],
        "generation_depth": info["generation_depth"],
    }
    if info["take_id"]:
        ext["take_id"] = _safe_identifier(info["take_id"], "take")
    if info["audio_id"]:
        ext["audio_id"] = _safe_identifier(info["audio_id"], "audio")
    if info["parent_layer_id"]:
        ext["parent_layer_id"] = _safe_identifier(info["parent_layer_id"], "parent")
    if info["parent_take_id"]:
        ext["parent_take_id"] = _safe_identifier(info["parent_take_id"], "parent_take")
    if info["unresolved_parent_layer_id"]:
        ext["unresolved_parent_layer_id"] = _safe_identifier(
            info["unresolved_parent_layer_id"], "unresolved_parent"
        )
    if info["looper"]:
        ext["looper"] = _sanitize_nested_value(info["looper"])
    if info["sampler"]:
        ext["sampler"] = _sanitize_nested_value(info["sampler"])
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
) -> dict[str, Any]:
    """Convert an ORAM layer/take into a schema-valid ``auditum.layer/1`` ``encounter``."""
    session_meta = _extract_session_meta(session)
    info = _extract_layer_info(
        layer,
        default_sample_rate=session_meta.get("sample_rate", 44100),
    )
    ts = _format_rfc3339_utc(created_at or session_meta.get("created_at"), "created_at")

    if subject is not None:
        resolved_subject = _sanitize_portable_text(subject, fallback="", max_len=2048)
        if not resolved_subject:
            raise ValueError("subject: must not be empty after sanitization")
    else:
        scene = session_meta.get("scene")
        source_label = _safe_identifier(info["source_type"], "recorded")
        base_subject = f"ORAM slot {info['slot']} ({info['name']}, {source_label})"
        if scene:
            base_subject = f"{base_subject} in session {scene}"
        resolved_subject = _sanitize_portable_text(base_subject, fallback=f"ORAM slot {info['slot']}", max_len=2048)

    capture_apparatus: dict[str, Any] = {
        "software": f"oram/{_safe_identifier(ORAM_VERSION, '0.0.0')}",
    }
    if info["sample_rate"] > 0:
        capture_apparatus["sample_rate_hz"] = info["sample_rate"]
    if info["channels"] >= 1:
        capture_apparatus["channels"] = info["channels"]
    if info["layer_mode"]:
        capture_apparatus["notes"] = f"ORAM {info['layer_mode']} slot {info['slot']} ({info['source_type']})"

    encounter: dict[str, Any] = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "encounter",
        "parent_ids": [],
        "created_at": ts,
        "subject": resolved_subject,
        "capture_apparatus": capture_apparatus,
        "ext": {ORAM_AUDITUM_PROFILE_ID: _build_oram_layer_ext(info, session_meta)},
    }

    if occurred_at is not None:
        encounter["occurred_at"] = _format_rfc3339_utc(occurred_at, "occurred_at")
    if time_zone is not None:
        tz = _sanitize_portable_text(time_zone, fallback="", max_len=128)
        if not tz:
            raise ValueError("time_zone: expected non-empty IANA time zone")
        encounter["time_zone"] = tz
    if setting is not None:
        clean_setting = _sanitize_portable_text(setting, fallback="", max_len=256)
        if clean_setting:
            encounter["environment"] = {"setting": clean_setting}

    if media_ref is not None:
        mid = _check_media_ref(media_ref, "media_ref")
        encounter["media_refs"] = [mid]
        if media_sha256 is not None or media_byte_length is not None or media_mime_type is not None:
            if media_sha256 is None or media_byte_length is None or media_mime_type is None:
                raise ValueError("media_bindings require media_sha256, media_byte_length, and media_mime_type together")
            if isinstance(media_byte_length, bool) or not isinstance(media_byte_length, int) or media_byte_length < 0:
                raise ValueError("media_byte_length: expected nonnegative integer")
            mime = _sanitize_portable_text(media_mime_type, fallback="", max_len=255)
            if len(mime) < 3:
                raise ValueError("media_mime_type: expected valid MIME type")
            encounter["media_bindings"] = [
                {
                    "media_id": mid,
                    "sha256": _check_sha256_hex(media_sha256, "media_sha256"),
                    "byte_length": media_byte_length,
                    "mime_type": mime,
                }
            ]
    elif media_absence is not None:
        ak = media_absence.get("absence_kind")
        if ak not in _VALID_ABSENCE_KINDS:
            raise ValueError(f"media_absence.absence_kind: invalid value {ak!r}")
        attr = _sanitize_portable_text(media_absence.get("attributed_to"), fallback="", max_len=512)
        if not attr:
            raise ValueError("media_absence.attributed_to: required non-empty string")
        absence_obj: dict[str, Any] = {"absence_kind": ak, "attributed_to": attr}
        if media_absence.get("note"):
            absence_obj["note"] = _sanitize_portable_text(media_absence["note"], fallback="", max_len=2048)
        encounter["media_absence"] = absence_obj
    else:
        encounter["media_absence"] = {
            "absence_kind": "not_retained",
            "attributed_to": "oram-metadata-export",
            "note": "Exported from ORAM session metadata without embedded audio payload.",
        }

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
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "label": label,
        "value": _round_num(value, 6) if isinstance(value, float) else value,
        "value_status": "known",
        "unit": unit,
        "confidence_kind": confidence_kind,
        "basis": "measured",
    }
    if confidence is not None:
        ev["confidence"] = _round_num(max(0.0, min(1.0, float(confidence))), 4)
    if notes:
        ev["notes"] = _sanitize_portable_text(notes, fallback="", max_len=4096)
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
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "label": label,
        "value": _sanitize_portable_text(value, fallback="unspecified", max_len=512)
        if isinstance(value, str)
        else (_round_num(value, 6) if isinstance(value, float) else value),
        "value_status": "known",
        "unit": unit,
        "confidence_kind": confidence_kind,
        "basis": basis,
    }
    if confidence is not None:
        ev["confidence"] = _round_num(max(0.0, min(1.0, float(confidence))), 4)
    if uncertainty:
        ev["uncertainty"] = _sanitize_portable_text(uncertainty, fallback="", max_len=1024)
    return ev


def _unknown_event(label: str, absence_reason: str, *, status: str = "unknown") -> dict[str, Any]:
    return {
        "label": label,
        "value_status": status,
        "absence_reason": _sanitize_portable_text(absence_reason, fallback="Value undetermined.", max_len=1024),
        "confidence_kind": "not_provided",
        "basis": "undetermined",
    }


def _extract_midi_events(midi_metrics: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize MIDI telemetry mapping or sequence of MIDI message dicts into measured events."""
    events: list[dict[str, Any]] = []
    if isinstance(midi_metrics, Mapping):
        summary = dict(midi_metrics)
    elif isinstance(midi_metrics, Sequence) and not isinstance(midi_metrics, (str, bytes)):
        msgs = [m for m in midi_metrics if isinstance(m, Mapping)]
        channels = sorted({int(m["channel"]) for m in msgs if isinstance(m.get("channel"), int)})
        notes = [int(m["note"]) for m in msgs if isinstance(m.get("note"), int)]
        velocities = [int(m["velocity"]) for m in msgs if isinstance(m.get("velocity"), int)]
        cc_nums = sorted({int(m["cc"]) for m in msgs if isinstance(m.get("cc"), int)})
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
        if isinstance(val, int) and not isinstance(val, bool):
            events.append(_measured_event(key, val, unit))
    for key, unit in float_units.items():
        val = summary.get(key)
        if _is_finite_number(val):
            events.append(_measured_event(key, float(val), unit))
    for key, unit in (("channels", "midi_channels"), ("cc_numbers", "midi_cc")):
        val = summary.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            clean_ints = [int(x) for x in val if isinstance(x, int) and not isinstance(x, bool)]
            events.append(_measured_event(key, clean_ints, unit))
    backend = summary.get("backend")
    if isinstance(backend, str) and backend.strip():
        events.append(_measured_event("backend", _safe_identifier(backend, "unknown"), "label"))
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
) -> dict[str, Any]:
    """Map ORAM audio DSP, musical features, loop state, and MIDI metrics to ``observation``.

    Always sets ``claim_permissions.heard_allowed = False`` for automated telemetry
    and analysis passes so machine measurements are never conflated with embodied
    human audition.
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

    session_meta = _extract_session_meta(session)
    info = _extract_layer_info(
        layer,
        default_sample_rate=session_meta.get("sample_rate", 44100),
    )

    # Extract AnalysisResult if supplied, from listening_report, or on demand from buffer.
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
                audio_events.append(_measured_event(field_name, float(val), unit))
        fatigue = a.get("fatigue_seconds")
        if _is_finite_number(fatigue):
            audio_events.append(
                _inferred_event(
                    "repetition_fatigue_seconds",
                    float(fatigue),
                    "s",
                    uncertainty="Autocorrelation heuristic between buffer halves.",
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
    elif listening_report is not None and getattr(listening_report, "technical", None) is not None:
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
                    )
                )
        else:
            mf_events.append(_unknown_event("dominant_pitch_hz", "No convincing periodic fundamental detected above threshold."))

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
                )
            )
        else:
            mf_events.append(_unknown_event("estimated_bpm", "Insufficient onset periodicity for tempo estimation."))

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
                )
            )
        else:
            mf_events.append(_unknown_event("key_estimate", "Spectrum did not support a stable major or minor key profile."))

        onset_grid = mf_dict.get("onset_grid")
        if isinstance(onset_grid, str) and onset_grid:
            mf_events.append(_measured_event("onset_grid", onset_grid, "grid_16"))
        harmonics = mf_dict.get("harmonic_ratios")
        if isinstance(harmonics, Sequence) and harmonics:
            mf_events.append(_measured_event("harmonic_ratios", [_round_num(float(h), 4) for h in harmonics if _is_finite_number(h)], "ratio_list"))
        spec_shape = mf_dict.get("spectral_shape")
        if isinstance(spec_shape, Sequence) and spec_shape:
            mf_events.append(_measured_event("spectral_shape_8band", [_round_num(float(s), 6) for s in spec_shape if _is_finite_number(s)], "band_energy_ratio"))

        tiers.append(
            {
                "name": "oram.musical_features",
                "description": "Automated pitch, tempo, harmonic, spectral envelope, and key heuristics.",
                "events": mf_events,
            }
        )

    # 3. Loop and playback telemetry tier
    looper = dict(info["looper"])
    if isinstance(loop_metrics, Mapping):
        looper.update(loop_metrics)
    loop_start = int(looper.get("start_offset", 0) or 0)
    raw_end = int(looper.get("end_offset", 0) or 0)
    effective_end = raw_end if raw_end > 0 else info["frames"]
    loop_span_frames = max(0, effective_end - loop_start) if info["frames"] > 0 else 0
    loop_events: list[dict[str, Any]] = [
        _measured_event("layer_mode", _safe_identifier(info["layer_mode"], "recorder"), "mode"),
        _measured_event("loop_enabled", bool(looper.get("enabled", False)), "boolean"),
        _measured_event("loop_start_offset", loop_start, "samples"),
        _measured_event("loop_end_offset", raw_end, "samples"),
        _measured_event("loop_span_frames", loop_span_frames, "samples"),
        _measured_event("speed", info["speed"], "ratio"),
        _measured_event("reverse", info["reverse"], "boolean"),
        _measured_event("pitch_semitones", info["pitch_semitones"], "semitones"),
        _measured_event("volume", info["volume"], "gain_linear"),
        _measured_event("pan", info["pan"], "pan_norm"),
        _measured_event("inpaint_region_count", len(info["inpaint_regions"]), "count"),
    ]
    if info["sample_rate"] > 0 and loop_span_frames > 0:
        loop_events.append(
            _measured_event("loop_span_ms", round((loop_span_frames / info["sample_rate"]) * 1000.0, 3), "ms")
        )
    bpm_val = looper.get("bpm", session_meta.get("bpm"))
    if _is_finite_number(bpm_val) and float(bpm_val) > 0:
        loop_events.append(_measured_event("session_bpm", float(bpm_val), "bpm"))
    else:
        loop_events.append(_unknown_event("session_bpm", "No explicit session BPM was set.", status="not_applicable"))
    tiers.append(
        {
            "name": "oram.loop_telemetry",
            "description": "Measured ORAM looper, sampler, and playback control state.",
            "events": loop_events,
        }
    )

    # 4. MIDI telemetry tier (optional)
    if midi_metrics is not None:
        midi_events = _extract_midi_events(midi_metrics)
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
        route_name = _sanitize_portable_text(getattr(listening_report, "route", ""), fallback="technical", max_len=64)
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
        "version": _safe_identifier(ORAM_VERSION, "0.0.0"),
        "runtime_backend": "numpy-dsp",
    }
    if info["sample_rate"] > 0:
        nyquist = round(info["sample_rate"] / 2.0, 3)
        low_hz = min(20.0, nyquist)
        apparatus["aperture_hz"] = [low_hz, nyquist]

    input_rendition: dict[str, Any] = {
        "representation_form": "waveform",
        "sample_rate_hz": max(1, min(1_000_000, info["sample_rate"])),
        "channels": max(1, min(256, info["channels"])),
        "binding_basis": "verified" if submitted_sha256 else "unknown",
    }
    if submitted_sha256 is not None:
        input_rendition["submitted_sha256"] = _check_sha256_hex(submitted_sha256, "submitted_sha256")
    elif info["stem_sha256"]:
        input_rendition["submitted_sha256"] = info["stem_sha256"]
        input_rendition["binding_basis"] = "verified"
    if info["frames"] > 0:
        input_rendition["start_sample"] = 0
        input_rendition["end_sample"] = info["frames"]
        input_rendition["start_ms"] = 0
        input_rendition["end_ms"] = _round_num((info["frames"] / info["sample_rate"]) * 1000.0, 3)

    oram_ext: dict[str, Any] = {
        "slot": info["slot"],
        "layer_id": _safe_identifier(info["layer_id"], f"layer-{info['slot']:03d}"),
        "listening_route": route_name or _safe_identifier(info["listening_route"], "technical"),
        "automated_telemetry": True,
    }
    if info["take_id"]:
        oram_ext["take_id"] = _safe_identifier(info["take_id"], "take")
    if info["audio_id"]:
        oram_ext["audio_id"] = _safe_identifier(info["audio_id"], "audio")

    observation: dict[str, Any] = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "observation",
        "parent_ids": validated_parents,
        "created_at": ts,
        "listener": {
            "type": listener_type,
            "id": _sanitize_portable_text(listener_id, fallback="oram-ears-telemetry", max_len=512),
            "label": _sanitize_portable_text(listener_label, fallback="ORAM automated telemetry", max_len=256),
        },
        "time_basis": time_basis,
        "target_kind": "media",
        "context_policy": context_policy,
        "apparatus": apparatus,
        "input_rendition": input_rendition,
        "claim_permissions": claim_permissions,
        "tiers": tiers,
        "limits": [
            "Automated DSP, loop, and MIDI telemetry only; heard_allowed is false because no embodied human audition occurred.",
            "Spectral and musical feature heuristics depend on the effective buffer sample rate and mono mixdown.",
        ],
        "ext": {ORAM_AUDITUM_PROFILE_ID: oram_ext},
    }
    if media_ref is not None:
        observation["media_ref"] = media_ref
    if validated_context_ids:
        observation["context_layer_ids"] = validated_context_ids
    if orientation_sha256 is not None:
        observation["orientation_sha256"] = _check_sha256_hex(orientation_sha256, "orientation_sha256")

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
) -> dict[str, Any]:
    """Map an ORAM generative render, overdub, fork, or DSP transform to ``derivation``.

    Hashes generation prompts into ``prompt_sha256`` and never leaks raw prompt
    prose or local filesystem paths into ``parameters``, ``note``, or ``ext``.
    """
    validated_parents = _check_sha256_ref_list(parent_ids, "parent_ids", min_items=1)
    ts = _format_rfc3339_utc(created_at, "created_at")
    info = _extract_layer_info(layer)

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
        resolved_op = _sanitize_portable_text(operation, fallback="", max_len=256)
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

    parameters: dict[str, Any] = {
        "slot": info["slot"],
        "layer_mode": _safe_identifier(info["layer_mode"], "recorder"),
        "source_type": _safe_identifier(info["source_type"], "recorded"),
        "duration_seconds": _round_num(info["duration_seconds"], 6),
    }
    if is_gen:
        parameters["generation_engine"] = _safe_identifier(info["generation_engine"], "auto")
        if info["engine_provider"]:
            parameters["engine_provider"] = _safe_identifier(info["engine_provider"], "local")
        if info["generation_model"]:
            parameters["generation_model"] = _sanitize_portable_text(info["generation_model"], fallback="", max_len=128)
        parameters["listening_route"] = _safe_identifier(info["listening_route"], "hybrid")
        parameters["generation_depth"] = info["generation_depth"]
    if has_inpaint:
        parameters["inpaint_regions"] = info["inpaint_regions"]
    if has_effects:
        parameters["effects_applied"] = list(info["effects_applied"])
    if info["speed"] != 1.0:
        parameters["speed"] = _round_num(info["speed"], 4)
    if info["reverse"]:
        parameters["reverse"] = True
    if info["pitch_semitones"] != 0.0:
        parameters["pitch_semitones"] = _round_num(info["pitch_semitones"], 3)
    if info["filter_type"]:
        parameters["filter_type"] = _safe_identifier(info["filter_type"], "filter")
        if info["filter_cutoff_hz"] is not None:
            parameters["filter_cutoff_hz"] = _round_num(info["filter_cutoff_hz"], 2)
    if info["reverb_amount"] > 0:
        parameters["reverb_amount"] = _round_num(info["reverb_amount"], 4)
    if info["grain_density"] > 0:
        parameters["grain_density"] = _round_num(info["grain_density"], 4)
        parameters["grain_size_ms"] = _round_num(info["grain_size_ms"], 2)
        parameters["grain_jitter"] = _round_num(info["grain_jitter"], 4)

    if is_gen:
        actor_slug = _safe_identifier(info["engine_provider"] or info["generation_engine"], "generator")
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
        "layer_id": _safe_identifier(info["layer_id"], f"layer-{info['slot']:03d}"),
        "prompt_content_included": False,
    }
    if info["take_id"]:
        oram_ext["take_id"] = _safe_identifier(info["take_id"], "take")
    if info["parent_take_id"]:
        oram_ext["parent_take_id"] = _safe_identifier(info["parent_take_id"], "parent_take")
    if info["audio_id"]:
        oram_ext["audio_id"] = _safe_identifier(info["audio_id"], "audio")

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
            "version": _safe_identifier(ORAM_VERSION, "0.0.0"),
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
        clean_note = _sanitize_portable_text(note, fallback="", max_len=4096)
        if clean_note:
            derivation["note"] = clean_note

    _validate_with_optional_auditum(derivation, "layer")
    return derivation


# ── Collection / session_weave builders ──────────────────────────────


def command_to_collection_move(
    entry: CommandLogEntry | Mapping[str, Any],
    *,
    genesis_id: str | None = None,
    layer_id: str | None = None,
    move_id: str | None = None,
) -> dict[str, Any]:
    """Convert an ORAM ``CommandLogEntry`` or command-log dict into a ``moves[]`` item.

    Never emits raw spoken/typed command prose, generation prompts, or file paths.
    """
    if isinstance(entry, CommandLogEntry):
        ts = _format_rfc3339_utc(entry.timestamp, "command.timestamp")
        action_obj = entry.action_json if isinstance(entry.action_json, Mapping) else {}
        status = str(entry.status or "ok")
    elif isinstance(entry, Mapping):
        raw_ts = entry.get("time") or entry.get("timestamp")
        ts = _format_rfc3339_utc(raw_ts, "command.time")
        action_obj = entry.get("action") if isinstance(entry.get("action"), Mapping) else {}
        status = str(entry.get("status") or "ok")
    else:
        raise ValueError("entry: expected CommandLogEntry or mapping")

    action_name = _safe_identifier(action_obj.get("action") or "unknown", "unknown")
    role = _ACTION_TO_MOVE_ROLE.get(action_name, "decision")
    if role not in _VALID_MOVE_ROLES:
        role = "decision"

    summary_parts = [f"action={action_name}"]
    for field_name in ("target", "effect", "route", "engine", "provider", "mode"):
        val = action_obj.get(field_name)
        if val is not None and str(val).strip():
            summary_parts.append(f"{field_name}={_safe_identifier(val, 'value')}")
    if action_obj.get("overdub") is True:
        summary_parts.append("overdub=true")
    prompt_val = action_obj.get("prompt")
    if isinstance(prompt_val, str) and prompt_val:
        summary_parts.append(f"prompt_sha256={prompt_sha256(prompt_val)[:12]}")

    move: dict[str, Any] = {
        "role": role,
        "timestamp": ts,
        "decision_outcome": _COMMAND_STATUS_TO_OUTCOME.get(status, _safe_identifier(status, "recorded")),
        "summary": " ".join(summary_parts)[:2048],
    }
    if move_id is not None:
        clean_id = _safe_identifier(move_id, "move")
        move["move_id"] = clean_id[:128]
    if genesis_id is not None:
        move["genesis_id"] = _check_sha256_ref(genesis_id, "genesis_id")
    if layer_id is not None:
        move["layer_id"] = _check_sha256_ref(layer_id, "layer_id")
    return move


def _resolve_command_target_slot(
    action_obj: Mapping[str, Any],
    *,
    selected_slot: int,
    slot_by_layer_id: Mapping[str, int],
    active_slots: set[int],
) -> int | None:
    target = action_obj.get("target")
    if isinstance(target, int) and target in active_slots:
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
    session_meta = _extract_session_meta(session)
    export_ts = _format_rfc3339_utc(created_at or session_meta.get("created_at"), "created_at")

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
        if isinstance(sel, int) and sel >= 1:
            selected_slot = sel
    else:
        raise ValueError("session: expected OramSession or session.json mapping")

    infos: list[dict[str, Any]] = []
    for raw_layer in raw_layers:
        info = _extract_layer_info(raw_layer, default_sample_rate=session_meta["sample_rate"])
        if not info["is_empty"]:
            infos.append(info)

    if not infos and not missing_members:
        raise ValueError("Cannot build an auditum.collection/1 session_weave with zero active layers and no missing_members")

    # Detect overdub commands per slot so overdubbed layers emit an explicit derivation layer.
    overdub_slots: set[int] = set()
    slot_by_layer_id = {info["layer_id"]: info["slot"] for info in infos}
    active_slots = {info["slot"] for info in infos}
    cur_selected = selected_slot
    for cmd in raw_commands:
        action_obj = cmd.action_json if isinstance(cmd, CommandLogEntry) else (cmd.get("action") if isinstance(cmd, Mapping) else {})
        if not isinstance(action_obj, Mapping):
            continue
        act = action_obj.get("action")
        if act == "select_layer" and isinstance(action_obj.get("target"), int):
            cur_selected = action_obj["target"]
        if act == "overdub" or (act == "record" and action_obj.get("overdub") is True):
            resolved_slot = _resolve_command_target_slot(
                action_obj,
                selected_slot=cur_selected,
                slot_by_layer_id=slot_by_layer_id,
                active_slots=active_slots,
            )
            if resolved_slot is not None:
                overdub_slots.add(resolved_slot)

    # Pass 1: build every encounter root layer so cross-encounter source_genesis_ids resolve cleanly.
    encounters_by_slot: dict[int, dict[str, Any]] = {}
    genesis_by_layer_id: dict[str, str] = {}
    genesis_by_take_id: dict[str, str] = {}
    unresolved_parents: list[dict[str, Any]] = []

    for info in infos:
        slot = info["slot"]
        media_entry = dict(media_entries_by_slot[slot]) if (media_entries_by_slot and slot in media_entries_by_slot) else None
        media_ref = str(media_entry["id"]) if media_entry is not None and "id" in media_entry else None
        media_sha = media_entry.get("sha256") if media_entry and media_entry.get("status") in ("embedded", "external") else None
        media_bytes = media_entry.get("bytes") if media_entry and media_entry.get("status") in ("embedded", "external") else None
        media_mime = media_entry.get("mime") if media_entry and media_entry.get("status") in ("embedded", "external") else None

        encounter_layer = layer_to_encounter_layer(
            info if not isinstance(session, OramSession) else next(l for l in session.layers if l.slot + 1 == slot),
            session=session,
            created_at=export_ts,
            media_ref=media_ref,
            media_sha256=media_sha,
            media_byte_length=media_bytes,
            media_mime_type=media_mime,
        )
        genesis_id = sha256_jcs(encounter_layer)
        logical_ids = [f"urn:sfl:oram:session:{session_meta['session_id']}:slot:{slot}"]
        if info["take_id"]:
            logical_ids.append(f"urn:sfl:oram:take:{_safe_identifier(info['take_id'], 'take')}")
        if info["audio_id"]:
            logical_ids.append(f"urn:sfl:oram:audio:{_safe_identifier(info['audio_id'], 'audio')}")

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
        source_obj = (
            next(l for l in session.layers if l.slot + 1 == slot)
            if isinstance(session, OramSession)
            else next(l for l in raw_layers if _extract_layer_info(l, default_sample_rate=session_meta["sample_rate"])["slot"] == slot)
        )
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
                    "layer_id": _safe_identifier(info["layer_id"], f"layer-{slot:03d}"),
                    "unresolved_parent_layer_id": _safe_identifier(
                        info["unresolved_parent_layer_id"], "unresolved_parent"
                    ),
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
        if info["duration_seconds"] >= 0:
            member["duration_ms"] = _round_num(info["duration_seconds"] * 1000.0, 3)
        members.append(member)

    # Surface explicitly declared absent members honestly under surface_absence.
    declared_genesis = {m["genesis_id"] for m in members}
    if missing_members:
        for item in missing_members:
            if not isinstance(item, Mapping):
                raise ValueError("missing_members: each entry must be a mapping")
            gid = _check_sha256_ref(item.get("genesis_id"), "missing_members.genesis_id")
            status = item.get("status", "unavailable")
            if status not in _ABSENT_MEMBER_STATUSES:
                raise ValueError(f"missing_members.status: expected one of {sorted(_ABSENT_MEMBER_STATUSES)}")
            reason = _sanitize_portable_text(item.get("absence_reason"), fallback="", max_len=1024)
            if not reason:
                raise ValueError("missing_members.absence_reason: required non-empty string")
            if gid in declared_genesis:
                continue
            absent_member: dict[str, Any] = {
                "genesis_id": gid,
                "status": status,
                "absence_reason": reason,
            }
            if item.get("role"):
                absent_member["role"] = _sanitize_portable_text(item["role"], fallback="absent_take", max_len=128)
            members.append(absent_member)
            declared_genesis.add(gid)

    # Build chronologically ordered moves[] from commands (or layer lifecycle events if no commands).
    moves: list[dict[str, Any]] = []
    if raw_commands:
        cur_sel = selected_slot
        ordered_cmds: list[tuple[str, int, Any]] = []
        for idx, cmd in enumerate(raw_commands):
            raw_ts = cmd.timestamp if isinstance(cmd, CommandLogEntry) else (cmd.get("time") or cmd.get("timestamp"))
            ordered_cmds.append((_format_rfc3339_utc(raw_ts, f"commands[{idx}].timestamp"), idx, cmd))
        ordered_cmds.sort(key=lambda pair: (pair[0], pair[1]))

        for move_idx, (_ts_key, _orig_idx, cmd) in enumerate(ordered_cmds, start=1):
            action_obj = (
                cmd.action_json
                if isinstance(cmd, CommandLogEntry)
                else (cmd.get("action") if isinstance(cmd, Mapping) else {})
            )
            action_name = action_obj.get("action") if isinstance(action_obj, Mapping) else None
            if action_name == "select_layer" and isinstance(action_obj.get("target"), int):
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
                if action_name in ("listen", "listen_again", "analyze_mix") and pkg["observation_layer_id"]:
                    move_lid = pkg["observation_layer_id"]
                elif action_name in (
                    "generate_layer",
                    "generate_from",
                    "regenerate",
                    "apply_effect",
                    "overdub",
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
                )
            )
    else:
        for idx, pkg in enumerate(encounters_by_slot.values(), start=1):
            role = "sounding"
            lid = pkg["derivation_layer_id"] or pkg["genesis_id"]
            moves.append(
                {
                    "move_id": f"move-{idx:04d}",
                    "role": role,
                    "timestamp": export_ts,
                    "genesis_id": pkg["genesis_id"],
                    "layer_id": lid,
                    "decision_outcome": "recorded",
                    "summary": f"slot={pkg['slot']} source={_safe_identifier(pkg['info']['source_type'], 'recorded')}",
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
        "sample_rate_hz": session_meta["sample_rate"],
        "mode": session_meta["mode"],
        "edit_revision": session_meta["edit_revision"],
    }
    if session_meta.get("bpm") is not None:
        collection_ext["bpm"] = _round_num(session_meta["bpm"], 3)
    if unresolved_parents:
        collection_ext["unresolved_parents"] = unresolved_parents

    collection: dict[str, Any] = {
        "schema": AUDITUM_COLLECTION_SCHEMA,
        "collection_id": f"urn:sfl:oram:session:{session_meta['session_id']}",
        "collection_kind": "session_weave",
        "missing_member_policy": "surface_absence",
        "title": _sanitize_portable_text(
            f"ORAM session {session_meta['scene']}",
            fallback=f"ORAM session {session_meta['session_id']}",
            max_len=512,
        ),
        "description": "Multi-layer ORAM performance session weave with non-destructive derivation lineage and automated telemetry.",
        "created_at": export_ts,
        "profiles": [ORAM_AUDITUM_PROFILE_ID],
        "logical_ids": [f"urn:sfl:oram:session:{session_meta['session_id']}"],
        "members": members,
        "moves": moves,
        "ext": {ORAM_AUDITUM_PROFILE_ID: collection_ext},
    }
    if ties:
        collection["ties"] = ties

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
    raw_media_entries = list(encounter_package.get("media_entries") or [])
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


__all__ = [
    "AUDITUM_COLLECTION_SCHEMA",
    "AUDITUM_LAYER_SCHEMA",
    "ORAM_AUDITUM_PROFILE_ID",
    "analysis_to_observation_layer",
    "canonicalize_jcs",
    "command_to_collection_move",
    "export_encounter_bundle",
    "layer_to_encounter_layer",
    "prompt_sha256",
    "render_to_derivation_layer",
    "session_to_auditum",
    "sha256_jcs",
    "sha256_jcs_hex",
]
