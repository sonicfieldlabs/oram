"""Run the Swift store against two successive authenticated loopback daemons."""

import asyncio
import json
import secrets
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import uvicorn

from oram.config import OramConfig
from oram.engines.registry import EngineRegistry
from oram_daemon.server import LocalOramService, create_app
from oram_library import OramLibrary
from oram_security.credentials import MemoryCredentialStore


@asynccontextmanager
async def daemon(file, scene):
    root = file.parent / scene
    service = LocalOramService(
        OramConfig(mock_audio=True, session_dir=root / "sessions"),
        library=OramLibrary(root / "library"),
        credential_store=MemoryCredentialStore(),
        mock_audio=True,
    )
    service.session.scene = scene
    token = secrets.token_hex(32)
    app = create_app(service, auth_token=token)
    connected = asyncio.Event()
    disconnected = asyncio.Event()

    async def observe(scope, receive, send):
        async def relay(message):
            await send(message)
            if message["type"] == "websocket.accept":
                assert b"meters=1" in scope["query_string"]
                connected.set()

        await app(scope, receive, relay)
        if scope["type"] == "websocket":
            disconnected.set()

    config = uvicorn.Config(observe, log_level="error", timeout_graceful_shutdown=2)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    raise RuntimeError("daemon startup failed")
                await asyncio.sleep(0.01)
            staging = file.with_suffix(".tmp")
            staging.write_text(json.dumps({
                "pid": 1, "host": "127.0.0.1", "port": port, "started_at": "", "version": "1",
                "auth_token_configured": True, "metadata_path": str(file),
                "auth": {"enabled": True, "token": token},
            }))
            staging.replace(file)
            yield service, connected, port
        finally:
            server.should_exit = True
            await task
            if connected.is_set():
                assert disconnected.is_set(), "WebSocket required a forced shutdown"


async def verify(file):
    process = None
    try:
        async with daemon(file, "first") as (_, first, old_port):
            process = await asyncio.create_subprocess_exec(sys.argv[1], str(file))
            await asyncio.wait_for(first.wait(), 8)
            while not file.with_suffix(".json.ready").exists():
                if process.returncode is not None:
                    raise RuntimeError("Swift store did not load first daemon")
                await asyncio.sleep(0.01)
        async with daemon(file, "second") as (service, second, new_port):
            assert old_port != new_port
            await asyncio.wait_for(second.wait(), 8)
            service.session.scene = "after-restart"
            while not file.with_suffix(".json.full").exists():
                if process.returncode is not None:
                    raise RuntimeError("Swift store did not receive the new scene")
                await asyncio.sleep(0.01)
            service.engine.get_input_level = lambda: 0.375
            assert await process.wait() == 0
    finally:
        if process and process.returncode is None:
            process.kill()
            await process.wait()


if __name__ == "__main__":
    with TemporaryDirectory() as directory, patch.object(EngineRegistry, "from_config", return_value=EngineRegistry()), \
            patch.object(LocalOramService, "devices", return_value={"devices": []}):
        asyncio.run(asyncio.wait_for(verify(Path(directory) / "daemon.json"), 23))
