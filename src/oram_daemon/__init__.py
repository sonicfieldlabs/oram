"""Local ORAM daemon package."""

from __future__ import annotations

_EXPORTS = {
    "create_app": ("oram_daemon.server", "create_app"),
    "daemon_metadata_path": ("oram_daemon.metadata", "daemon_metadata_path"),
    "find_available_port": ("oram_daemon.metadata", "find_available_port"),
    "run_daemon": ("oram_daemon.server", "run_daemon"),
    "write_daemon_metadata": ("oram_daemon.metadata", "write_daemon_metadata"),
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
