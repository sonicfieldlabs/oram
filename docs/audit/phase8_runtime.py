"""Download the bundled app's locked runtime in scratch and relaunch it offline."""

import argparse
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def launch(resources, home, offline):
    project = resources / "oram-python"
    env = dict(
        HOME=str(home),
        PATH="/usr/bin:/bin:/usr/sbin:/sbin",
        ORAM_CREDENTIAL_STORE="memory",
        ORAM_DISABLE_DOTENV="1",
        ORAM_LIBRARY_DIR=str(home / "library"),
        ORAM_SESSION_DIR=str(home / "sessions"),
        GERMINATOR_OUTPUT_DIR=str(home / "generated"),
        PYTHONDONTWRITEBYTECODE="1",
        UV_PYTHON="3.12",
        UV_PROJECT_ENVIRONMENT=str(home / "venv"),
        UV_PYTHON_INSTALL_DIR=str(home / "python"),
        UV_CACHE_DIR=str(home / "cache"),
    )
    if offline:
        env["UV_OFFLINE"] = "1"
    command = [
        resources / "bin/uv", "run", "--locked", "--no-editable", "--extra", "web", "--project", project,
        "oram", "daemon", "--mock-audio", "--parent-pid", str(os.getpid()),
    ]
    discovery = home / "Library/Application Support/ORAM/oram-daemon.json"
    assert not discovery.exists()
    proc = subprocess.Popen(command, env=env, cwd=project)
    try:
        deadline = time.monotonic() + (30 if offline else 300)
        while not discovery.exists():
            if proc.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("bundled daemon failed to start")
            time.sleep(0.1)
        meta = json.loads(discovery.read_text())
        assert meta["host"] == "127.0.0.1"
        headers = {"Authorization": "Bearer " + meta["auth"]["token"], "Content-Type": "application/json"}
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def request(path, payload=None):
            data = None if payload is None else json.dumps(payload).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{meta['port']}/{path}", data=data, headers=headers)
            with client.open(req, timeout=10) as response:
                return json.load(response)

        assert request("health")["pid"] == meta["pid"]
        result = request("actions/parse", {"text": "stop  overdub"})
        assert result["action"]["action"] == "stop_recording"
        reply = request("shutdown", {})
        assert reply["status"] == "ok"
        assert proc.wait(timeout=15) == 0 and not discovery.exists()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def verify(app):
    with tempfile.TemporaryDirectory(prefix="oram-runtime-") as scratch:
        for offline in (False, True):
            launch(app.resolve() / "Contents/Resources", Path(scratch), offline)
            subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
            print("Cached offline restart passed" if offline else "Clean online bootstrap passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    verify(parser.parse_args().app)
