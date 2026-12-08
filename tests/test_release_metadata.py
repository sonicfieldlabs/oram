from __future__ import annotations

import re
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


def _release_version() -> str:
    return tomllib.loads(_read("pyproject.toml"))["project"]["version"]


def test_version_is_written_only_in_pyproject() -> None:
    from oram import __version__

    version = _release_version()
    assert __version__ == version
    assert re.search(r"__version__ = \"\d", _read("src/oram/__init__.py")) is None
    cmake = _read("plugins/oram-plugin/CMakeLists.txt")
    assert "project(ORAM_PLUGIN VERSION ${ORAM_VERSION})" in cmake
    assert "pyproject.toml" in cmake
    assert version not in _read("apps/macos/Sources/ORAMApp/Services/UpdateChecker.swift")


def test_release_notes_and_readme_name_the_current_version() -> None:
    version = _release_version()
    assert f"Current source version: `{version}`." in _read("README.md")
    assert f"ORAM `{version}` is" in _read("README.md")
    assert f"## v{version}" in _read("CHANGELOG.md")
