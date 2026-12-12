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


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_packages(directory: Path, names: list[str]) -> None:
    # Check only the expected local filenames. Files produced before staging
    # or changed after packaging must not acquire a fresh release manifest.
    lines = (directory / "checksums.txt").read_text().splitlines()
    expected = [f"{digest(directory / name)}  {name}" for name in names]
    if sorted(lines) != sorted(expected):
        raise ValueError(f"packaged files do not match {directory / 'checksums.txt'}")


def check_image(image: Path) -> None:
    # A new checksum alone cannot establish that a file is a readable DMG.
    subprocess.run(["hdiutil", "verify", image], stdout=subprocess.DEVNULL, check=True)


def check_sources(root: Path, desktop: Path, wheel: zipfile.ZipFile) -> None:
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "src"], cwd=root).decode().split("\0")
    expected = {name.removeprefix("src/") for name in tracked if name}
    packaged = [name for name in wheel.namelist() if ".dist-info/" not in name]
    embedded = {p.relative_to(desktop).as_posix() for p in desktop.rglob("*") if p.is_file()}
    if sorted(packaged) != sorted(expected) or embedded != expected:
        raise ValueError("wheel or desktop source file list differs from the checkout")
    for name in sorted(expected):
        content = (root / "src" / name).read_bytes()
        if content != wheel.read(name) or content != (desktop / name).read_bytes():
            raise ValueError(f"staged source differs from the checkout at {name}")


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
    check_packages(staged, ["ORAM.app/Contents/MacOS/ORAM", "ORAM.dmg"])
    check_image(staged / "ORAM.dmg")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", staged / "ORAM.app"], check=True)
    check_version(plistlib.loads(app.read_bytes())["CFBundleShortVersionString"], "Desktop")
    with zipfile.ZipFile(args.wheel) as archive:
        entry, = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        check_version(BytesParser().parsebytes(archive.read(entry))["Version"], "Python")
        check_sources(root, app.parent / "Resources/oram-python/src", archive)
    for label, bundle in [("AU", "ORAM.component"), ("VST3", "ORAM.vst3"), ("Standalone", "ORAM.app")]:
        package = native / f"ORAM-{label}-Release.zip"
        with zipfile.ZipFile(package) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"corrupt plug-in archive {package.name}")
            info = plistlib.loads(archive.read(f"{bundle}/Contents/Info.plist"))
            check_version(info["CFBundleShortVersionString"], label)
        files.append(package)

    check_packages(native, [path.name for path in files[2:]])
    records = [{"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)} for path in files]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    json.dump({"version": version, "checkout_commit": commit, "dirty": dirty, "files": records}, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
