"""Exercise Mac package publication with disposable app, archive and checksum files."""

import os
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
