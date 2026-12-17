from __future__ import annotations

import logging
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

# Keep a reference to the running process so we can terminate it on exit
_sa3_server_process: subprocess.Popen | None = None
_sa3_server_port: int | None = None

# readiness poll: give a cold uvicorn boot time to bind before first use
_HEALTH_TIMEOUT_SECONDS = 12.0


def find_free_port(start_port: int = 8766) -> int:
    """Find an available port starting from start_port."""
    port = start_port
    while port < start_port + 100:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            port += 1
    # Fallback to dynamic port allocation
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_until_healthy(port: int, proc: subprocess.Popen, timeout: float) -> bool:
    """Poll /health until the server answers or the process dies."""
    import httpx

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            resp = httpx.get(url, timeout=0.5)
            if resp.status_code == 200:
                return True
        except httpx.HTTPError:
            pass  # not listening yet
        time.sleep(0.25)
    return False


SETUP_HINT = "run scripts/install_local_engine.sh (see docs/setup/local-engine.md)"


def embedded_repo_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "oram_sa3_server" / "vendor" / "stable-audio-3"


def user_repo_dir() -> Path:
    """Where the install script puts Stable Audio 3 for the packaged app."""
    return Path.home() / "Library" / "Application Support" / "ORAM" / "stable-audio-3"


def sa3_repo_dir() -> Path:
    """The Stable Audio 3 checkout to run.

    ``GERMINATOR_MLX_REPO_DIR`` wins; then a checkout vendored into the source
    tree (development); then the per-user install the app can reach (the app
    bundle is read-only and ships without model code).
    """
    override = os.environ.get("GERMINATOR_MLX_REPO_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    embedded = embedded_repo_dir()
    if embedded.is_dir():
        return embedded
    return user_repo_dir()


def embedded_runtime_available() -> bool:
    provider = os.environ.get("ORAM_SA3_PROVIDER", "stable_audio_mlx")
    if provider == "mock":
        return True
    if provider == "stable_audio_python":
        import importlib.util
        return importlib.util.find_spec("stable_audio_3") is not None
    if provider != "stable_audio_mlx" or platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    root = sa3_repo_dir()
    directory = root if root.name == "mlx" else root / "optimized" / "mlx"
    return os.access(directory / "sa3", os.X_OK) and (directory / ".venv/bin/python").is_file()


_launch_lock = threading.Lock()


def start_sa3_server(*, decoder: str = "same-s") -> str:
    with _launch_lock:
        return _start_server(decoder)


def _start_server(decoder: str) -> str:
    """Start ORAM's built-in Stable Audio 3 local server in the background.

    Returns the base URL of the started server (e.g. 'http://127.0.0.1:8766').

    Synthetic generation must be explicitly selected with ORAM_SA3_PROVIDER.
    """
    global _sa3_server_process, _sa3_server_port

    if _sa3_server_process is not None and _sa3_server_process.poll() is None:
        return f"http://127.0.0.1:{_sa3_server_port}"

    port = find_free_port(8766)
    log.info("Starting built-in Stable Audio 3 server on port %d...", port)

    vendor_dir = str(sa3_repo_dir())

    provider = os.environ.get("ORAM_SA3_PROVIDER") or "stable_audio_mlx"
    default_model = "medium-mlx" if provider == "stable_audio_mlx" else "small-sfx"

    env = os.environ.copy()
    env["GERMINATOR_HOST"] = "127.0.0.1"
    env["GERMINATOR_PORT"] = str(port)
    env["GERMINATOR_ACTIVE_PROVIDER"] = provider
    env["GERMINATOR_DEFAULT_MODEL"] = default_model
    env.setdefault("GERMINATOR_MLX_DECODER", decoder)
    import tempfile
    env.setdefault("GERMINATOR_ALLOWED_INPUT_ROOTS", tempfile.gettempdir())
    env.setdefault("GERMINATOR_OFFICIAL_REPO_DIR", vendor_dir)
    env.setdefault("GERMINATOR_MLX_REPO_DIR", vendor_dir)

    # Launch uvicorn as a subprocess of the current python interpreter
    cmd = [
        sys.executable, "-m", "uvicorn",
        "oram_sa3_server.main:app",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--log-level", "warning"
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
        _sa3_server_process = proc
        _sa3_server_port = port

        # poll /health instead of a blind sleep so a slow-binding server is
        # not reported ready before it can answer
        if not _wait_until_healthy(port, proc, _HEALTH_TIMEOUT_SECONDS):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited immediately with code {proc.returncode}")
            stop_sa3_server()
            raise RuntimeError("local audio provider startup timed out")

        log.info(
            "Built-in Stable Audio 3 server launched (provider=%s) at http://127.0.0.1:%d",
            provider, port,
        )
        return f"http://127.0.0.1:{port}"
    except Exception as exc:
        log.error("Failed to start local Stable Audio 3 server: %s", exc)
        return ""


def stop_sa3_server() -> None:
    """Terminate the built-in Stable Audio 3 local server."""
    global _sa3_server_process
    if _sa3_server_process is not None:
        log.info("Terminating local Stable Audio 3 server subprocess...")
        try:
            _sa3_server_process.terminate()
            _sa3_server_process.wait(timeout=3.0)
        except (subprocess.TimeoutExpired, OSError):
            try:
                _sa3_server_process.kill()
            except OSError:
                pass  # already gone
        _sa3_server_process = None
