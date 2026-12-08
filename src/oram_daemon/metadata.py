"""Daemon discovery metadata for local app and plug-in clients."""

from __future__ import annotations

import json
import os
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any


def app_support_dir() -> Path:
    return Path.home() / "Library" / "Application Support" / "ORAM"


def daemon_metadata_path() -> Path:
    return app_support_dir() / "oram-daemon.json"


def daemon_lock_path() -> Path:
    return app_support_dir() / "oram-daemon.lock"


def find_available_port(host: str = "127.0.0.1") -> int:
    """Return a currently free port.

    Prefer :func:`bind_listening_socket` with port 0: probing a port and then
    binding it later races with other processes.
    """

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def bind_listening_socket(host: str = "127.0.0.1", port: int = 0) -> socket.socket:
    """Bind and listen on ``host:port`` (0 = any free port) and return the socket.

    The daemon binds before it publishes discovery metadata, so clients never
    read a port that is not yet (or no longer) ours.
    """

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(128)
        sock.set_inheritable(True)
    except OSError:
        sock.close()
        raise
    return sock


class DaemonAlreadyRunningError(RuntimeError):
    """Another ORAM daemon holds the single-instance lock."""


def acquire_instance_lock(lock_path: Path | None = None) -> IO[str]:
    """Take the per-user single-instance lock and return the open lock file.

    The lock is released when the returned file is closed or the process
    exits (including crashes), so a stale lock never blocks a restart. Keep
    the returned object alive for the life of the daemon.
    """

    import fcntl

    path = lock_path or daemon_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")  # noqa: SIM115 - held for process lifetime
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.seek(0)
        holder = handle.read().strip()
        handle.close()
        detail = f" (pid {holder})" if holder else ""
        raise DaemonAlreadyRunningError(f"another ORAM daemon is already running{detail}") from exc
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace ``path`` with ``payload``; the file is 0600 from birth."""

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def write_daemon_metadata(
    *,
    host: str,
    port: int,
    version: str,
    auth_token_configured: bool,
    token: str | None = None,
    project_path: str | None = None,
    metadata_path: Path | None = None,
    parent_pid: int | None = None,
) -> Path:
    path = metadata_path or daemon_metadata_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    payload: dict[str, Any] = {
        "pid": os.getpid(),
        "parent_pid": parent_pid,
        "host": host,
        "port": port,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "version": version,
        "auth_token_configured": bool(auth_token_configured),
        "metadata_path": str(path),
        "project_path": project_path,
    }
    if token:
        payload["auth"] = {
            "enabled": True,
            "token": token,
            "source": "generated_runtime",
        }
    else:
        payload["auth"] = {
            "enabled": False,
            "source": "none",
        }
    _write_private_json(path, payload)
    return path


def remove_daemon_metadata(metadata_path: Path | None = None, *, pid: int | None = None) -> bool:
    """Delete the discovery file if it still belongs to ``pid`` (default: us).

    A newer daemon may have replaced the file; never delete someone else's.
    """

    path = metadata_path or daemon_metadata_path()
    owner = os.getpid() if pid is None else pid
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("pid") != owner:
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True
