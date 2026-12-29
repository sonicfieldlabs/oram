from __future__ import annotations

import atexit
import logging
import os
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

# Keep a reference to the running process so we can terminate it on exit
_sa3_server_process: subprocess.Popen | None = None
_sa3_server_port: int | None = None
_sa3_stderr_path: Path | None = None

# readiness poll: give a cold uvicorn boot time to bind before first use
_HEALTH_TIMEOUT_SECONDS = 12.0
_WEIGHT_EXTENSIONS = frozenset({".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".gguf", ".npz", ".mlx"})


def _resolve_local_provider() -> str:
    raw = (
        os.environ.get("ORAM_STABLE_AUDIO_LOCAL_PROVIDER", "").strip()
        or os.environ.get("ORAM_SA3_PROVIDER", "").strip()
        or "stable_audio_mlx"
    )
    provider = raw.lower().replace("-", "_")
    return {
        "local": "stable_audio_mlx",
        "local_mlx": "stable_audio_mlx",
        "mlx": "stable_audio_mlx",
        "stable_audio3_mlx": "stable_audio_mlx",
        "local_python": "stable_audio_python",
        "python": "stable_audio_python",
        "cuda": "stable_audio_python",
    }.get(provider, provider)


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
    """Poll /health using one persistent client and 50->150 ms backoff."""
    import httpx

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    delay = 0.05
    with httpx.Client(timeout=0.5) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            try:
                resp = client.get(url)
                if resp.status_code == 200:
                    return True
            except httpx.HTTPError:
                pass  # not listening yet
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(delay, remaining))
            delay = min(0.15, delay * 1.5)
    return False


SETUP_HINT = "run scripts/install_local_engine.sh (see docs/setup/local-engine.md)"


def embedded_repo_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "oram_sa3_server" / "vendor" / "stable-audio-3"


def user_repo_dir() -> Path:
    """Where the install script puts Stable Audio 3 for the packaged app."""
    return Path.home() / "Library" / "Application Support" / "ORAM" / "stable-audio-3"


def sa3_repo_dir() -> Path:
    """The Stable Audio 3 checkout to run.

    ``GERMINATOR_MLX_DIR`` / ``GERMINATOR_MLX_REPO_DIR`` win; then a checkout
    vendored into the source tree (development); then the per-user install the
    app can reach (the app bundle is read-only and ships without model code).
    """
    override = (
        os.environ.get("GERMINATOR_MLX_REPO_DIR", "").strip()
        or os.environ.get("GERMINATOR_MLX_DIR", "").strip()
    )
    if override:
        return Path(override).expanduser()
    embedded = embedded_repo_dir()
    if embedded.is_dir():
        return embedded
    return user_repo_dir()


def _valid_regular_file(path: Path) -> bool:
    """Return True only if path exists and is a regular file (never a dangling symlink)."""
    try:
        return path.exists() and path.is_file()
    except OSError:
        return False


def embedded_runtime_available() -> bool:
    provider = _resolve_local_provider()
    if provider == "mock":
        return True
    if provider == "stable_audio_python":
        import importlib.util
        return importlib.util.find_spec("stable_audio_3") is not None
    if provider != "stable_audio_mlx" or platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    root = sa3_repo_dir()
    if root.is_symlink() and not root.exists():
        return False
    directory = (
        root
        if (root.name == "mlx" or (root / "sa3").exists() or (root / "scripts" / "sa3_mlx.py").exists())
        else root / "optimized" / "mlx"
    )
    sa3_bin = directory / "sa3"
    venv_python = directory / ".venv" / "bin" / "python"
    if not (_valid_regular_file(sa3_bin) and os.access(sa3_bin, os.X_OK)):
        return False
    if not _valid_regular_file(venv_python):
        return False
    for rel_weights in ("weights", "models/mlx"):
        weights_dir = directory / rel_weights
        if weights_dir.is_symlink() and not weights_dir.exists():
            return False
        if weights_dir.is_dir():
            weight_entries = [
                entry for entry in weights_dir.rglob("*")
                if entry.suffix.lower() in _WEIGHT_EXTENSIONS
            ]
            if weight_entries and not any(_valid_regular_file(entry) for entry in weight_entries):
                return False
    return True


_launch_lock = threading.RLock()


def _read_stderr_tail(path: Path | None, max_bytes: int = 2048) -> str:
    if path is None or not path.exists():
        return ""
    try:
        data = path.read_bytes()
        return data[-max_bytes:].decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def start_sa3_server(*, decoder: str = "same-s") -> str:
    with _launch_lock:
        return _start_server(decoder)


def _start_server(decoder: str) -> str:
    """Start ORAM's built-in Stable Audio 3 local server in the background.

    Returns the base URL of the started server (e.g. 'http://127.0.0.1:8766').

    Synthetic generation must be explicitly selected via
    ORAM_STABLE_AUDIO_LOCAL_PROVIDER or ORAM_SA3_PROVIDER.
    """
    global _sa3_server_process, _sa3_server_port, _sa3_stderr_path

    if _sa3_server_process is not None and _sa3_server_process.poll() is None and _sa3_server_port is not None:
        return f"http://127.0.0.1:{_sa3_server_port}"

    port = find_free_port(8766)
    log.info("Starting built-in Stable Audio 3 server on port %d...", port)

    vendor_dir = str(sa3_repo_dir())

    provider = _resolve_local_provider()
    default_model = "medium-mlx" if provider == "stable_audio_mlx" else "small-sfx"

    env = os.environ.copy()
    env["GERMINATOR_HOST"] = "127.0.0.1"
    env["GERMINATOR_PORT"] = str(port)
    env["GERMINATOR_ACTIVE_PROVIDER"] = provider
    env["GERMINATOR_DEFAULT_MODEL"] = default_model
    env.setdefault("GERMINATOR_MLX_DECODER", decoder)
    env.setdefault("GERMINATOR_ALLOWED_INPUT_ROOTS", tempfile.gettempdir())
    env.setdefault("GERMINATOR_OFFICIAL_REPO_DIR", vendor_dir)
    env.setdefault("GERMINATOR_MLX_REPO_DIR", vendor_dir)

    # Launch uvicorn as a subprocess of the current python interpreter
    cmd = [
        sys.executable, "-m", "uvicorn",
        "oram_sa3_server.main:app",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--log-level", "warning",
    ]

    stderr_file = None
    stderr_path: Path | None = None
    try:
        stderr_file = tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="oram_sa3_server_",
            suffix=".log",
            delete=False,
        )
        stderr_path = Path(stderr_file.name)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
            stdin=subprocess.DEVNULL,
        )
        stderr_file.close()
        stderr_file = None
        _sa3_server_process = proc
        _sa3_server_port = port
        _sa3_stderr_path = stderr_path

        # poll /health instead of a blind sleep so a slow-binding server is
        # not reported ready before it can answer
        if not _wait_until_healthy(port, proc, _HEALTH_TIMEOUT_SECONDS):
            stderr_tail = _read_stderr_tail(stderr_path)
            if proc.poll() is not None:
                code = proc.returncode
                stop_sa3_server()
                detail = f": {stderr_tail}" if stderr_tail else ""
                raise RuntimeError(f"Server exited immediately with code {code}{detail}")
            stop_sa3_server()
            detail = f": {stderr_tail}" if stderr_tail else ""
            raise RuntimeError(f"local audio provider startup timed out{detail}")

        log.info(
            "Built-in Stable Audio 3 server launched (provider=%s) at http://127.0.0.1:%d",
            provider, port,
        )
        base_url = f"http://127.0.0.1:{port}"
        if (
            provider == "stable_audio_mlx"
            and os.environ.get("ORAM_MLX_PREWARM", "").strip().lower() in {"1", "true", "yes", "on"}
        ):
            prewarm_sa3_model(base_url, model=default_model, provider=provider, background=True)
        return base_url
    except Exception as exc:
        if stderr_file is not None:
            try:
                stderr_file.close()
            except OSError:
                pass
        if stderr_path is not None and _sa3_stderr_path is None:
            try:
                stderr_path.unlink(missing_ok=True)
            except OSError:
                pass
        log.error("Failed to start local Stable Audio 3 server: %s", exc)
        return ""


def prewarm_sa3_model(
    base_url: str,
    *,
    model: str = "medium-mlx",
    provider: str = "stable_audio_mlx",
    background: bool = True,
    timeout: float = 120.0,
) -> bool:
    """Trigger `/models/load` against a running local SA3 server to warm resident MLX weights."""
    if not base_url:
        return False

    def _do_prewarm() -> bool:
        try:
            import httpx

            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    f"{base_url.rstrip('/')}/models/load",
                    json={"provider": provider, "model": model, "device": "auto"},
                )
                return 200 <= resp.status_code < 300
        except Exception as exc:
            log.debug("SA3 prewarm skipped/failed (%s): %s", model, exc)
            return False

    if background:
        t = threading.Thread(target=_do_prewarm, name="oram-sa3-prewarm", daemon=True)
        t.start()
        return True
    return _do_prewarm()


def stop_sa3_server() -> None:
    """Terminate the built-in Stable Audio 3 local server."""
    global _sa3_server_process, _sa3_server_port, _sa3_stderr_path
    with _launch_lock:
        proc = _sa3_server_process
        stderr_path = _sa3_stderr_path
        _sa3_server_process = None
        _sa3_server_port = None
        _sa3_stderr_path = None
        if proc is not None:
            log.info("Terminating local Stable Audio 3 server subprocess...")
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass  # already gone
        if stderr_path is not None:
            try:
                stderr_path.unlink(missing_ok=True)
            except OSError:
                pass


atexit.register(stop_sa3_server)
