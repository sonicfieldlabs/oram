"""Shared ORAM service layer: one runtime behind the dashboard, daemon and TUI."""

from __future__ import annotations

_EXPORTS = {
    "OramRuntime": ("oram.service.runtime", "OramRuntime"),
    "SessionHistory": ("oram.service.history", "SessionHistory"),
    "StableAudioLoraRequest": ("oram.service.stable_audio", "StableAudioLoraRequest"),
    "StableAudioRenderRequest": ("oram.service.stable_audio", "StableAudioRenderRequest"),
    "build_gateway": ("oram.service.runtime", "build_gateway"),
    "layer_state": ("oram.service.runtime", "layer_state"),
    "status_for_message": ("oram.service.runtime", "status_for_message"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
