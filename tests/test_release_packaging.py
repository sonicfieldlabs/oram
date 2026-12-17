"""Exercise Mac package publication with disposable app, archive and checksum files."""

import os
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

STAGING = Path(__file__).resolve().parents[1] / "scripts/stage_macos.sh"

PUBLISH = """
set -euo pipefail
source "$1"
mkdir "$STAGE/ORAM.app"
echo new > "$STAGE/ORAM.app/binary"
echo new > "$STAGE/ORAM.dmg"
if [[ "$failure" != incomplete ]]; then echo new > "$STAGE/checksums.txt"; fi
mv() {
    if [[ "$failure" == move && "$1" == "$STAGE/ORAM.dmg" ]]; then
        return 1
    fi
    command mv "$@"
}
publish_packages ORAM.app ORAM.dmg checksums.txt
"""


@pytest.mark.parametrize("failure", ["incomplete", "move", "concurrent", "none"])
def test_publish_only_complete_packages(tmp_path, failure):
    dist = tmp_path / "release output"
    (dist / "ORAM.app").mkdir(parents=True)
    files = [dist / name for name in ("ORAM.app/binary", "ORAM.dmg", "checksums.txt")]
    for file in files:
        file.write_text("previous")
    if failure == "concurrent":
        (dist / ".oram-publishing").mkdir()
    expected_files = set(dist.rglob("*"))
    result = subprocess.run(
        ["bash", "-c", PUBLISH, "fixture", STAGING],
        env=dict(os.environ, DIST_DIR=str(dist), failure=failure),
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == (failure == "none"), result.stderr
    assert set(dist.rglob("*")) == expected_files
    assert {file.read_text().strip() for file in files} == {"new" if failure == "none" else "previous"}


def test_manifest_rejects_replaced_package(tmp_path):
    manifest = runpy.run_path(str(STAGING.with_name("release_manifest.py")))
    image = tmp_path / "ORAM.dmg"
    image.write_bytes(b"image")
    digest = manifest["digest"](image)
    (tmp_path / "checksums.txt").write_text(f"{digest}  ORAM.dmg\n")
    manifest["check_packages"](tmp_path, [image.name])
    image.write_bytes(b"stale image")
    with pytest.raises(ValueError, match="checksums.txt"):
        manifest["check_packages"](tmp_path, [image.name])


def test_manifest_rejects_same_version_stale_sources(tmp_path, monkeypatch):
    import zipfile

    manifest = runpy.run_path(str(STAGING.with_name("release_manifest.py")))
    src, embedded = tmp_path / "src", tmp_path / "embedded"
    for folder in (src, embedded):
        folder.mkdir()
        (folder / "main.py").write_bytes(b"candidate")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"src/main.py\0")
    with zipfile.ZipFile(tmp_path / "fixture.whl", "w") as wheel:
        wheel.writestr("main.py", b"candidate")
        manifest["check_sources"](tmp_path, embedded, wheel)
        (embedded / "main.py").write_bytes(b"earlier")
        with pytest.raises(ValueError, match="main.py"):
            manifest["check_sources"](tmp_path, embedded, wheel)
        (src / "main.py").write_bytes(b"earlier")
        with pytest.raises(ValueError, match="main.py"):
            manifest["check_sources"](tmp_path, embedded, wheel)


@pytest.mark.skipif(not shutil.which("hdiutil"), reason="macOS disk image tool")
def test_manifest_rejects_text_file_as_disk_image(tmp_path):
    manifest = runpy.run_path(str(STAGING.with_name("release_manifest.py")))
    image = tmp_path / "ORAM.dmg"
    image.write_bytes(b"not a disk image")
    with pytest.raises(subprocess.CalledProcessError):
        manifest["check_image"](image)


def test_failed_rebuild_recovers_previous_app_first(tmp_path):
    app = tmp_path / "apps/macos"
    script = app / "script/build_and_run.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(STAGING.parents[1] / "apps/macos/script/build_and_run.sh", script)
    (tmp_path / "pyproject.toml").write_text('version = "0.4.3"')
    previous = app / "dist/.ORAM.previous"
    previous.mkdir(parents=True)
    (previous / "binary").write_bytes(b"old")
    swift = tmp_path / "swift"
    swift.write_text("#!/bin/sh\nexit 1\n")
    swift.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", SDKROOT=str(tmp_path))
    env.pop("ORAM_APP_DIST_DIR", None)
    result = subprocess.run(["bash", script, "--no-open"], env=env, capture_output=True)
    assert result.returncode != 0
    assert (app / "dist/ORAM.app/binary").read_bytes() == b"old"
    assert not previous.exists()
