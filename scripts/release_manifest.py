"""Verify staged ORAM package versions and emit a path-independent checksum manifest."""

import argparse
import hashlib
import json
import plistlib
import subprocess
import sys
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--staged-app", type=Path, help="override the directory containing ORAM.app and ORAM.dmg")
    parser.add_argument("--staged-plugins", type=Path, help="override the directory containing the plug-in zips")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    staged = args.staged_app or root / "apps/macos/dist"
    native = args.staged_plugins or root / "plugins/oram-plugin/dist/macos"
    files = [args.wheel, staged / "ORAM.dmg"]

    def check_version(value: str, name: str) -> None:
        if value != version:
            raise ValueError(f"{name} has version {value}, expected {version}")

    app = staged / "ORAM.app/Contents/Info.plist"
    check_version(plistlib.loads(app.read_bytes())["CFBundleShortVersionString"], "Desktop")
    with zipfile.ZipFile(args.wheel) as archive:
        entry, = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        check_version(BytesParser().parsebytes(archive.read(entry))["Version"], "Python")
    for label, bundle in [("AU", "ORAM.component"), ("VST3", "ORAM.vst3"), ("Standalone", "ORAM.app")]:
        package = native / f"ORAM-{label}-Release.zip"
        with zipfile.ZipFile(package) as archive:
            info = plistlib.loads(archive.read(f"{bundle}/Contents/Info.plist"))
            check_version(info["CFBundleShortVersionString"], label)
        files.append(package)

    records = []
    for path in files:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        records.append({"name": path.name, "bytes": path.stat().st_size, "sha256": digest})
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    json.dump({"version": version, "commit": commit, "dirty": dirty, "files": records}, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
