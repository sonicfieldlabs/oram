"""oram — a speech-operated terminal looper for synthetic sound studies."""

from importlib.metadata import PackageNotFoundError, version


def _source_tree_version() -> str:
    """Read the version from pyproject.toml when running from a checkout."""
    try:
        import tomllib
        from pathlib import Path

        project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())["project"]
        if project.get("name") == "oram":
            return str(project["version"])
    except (OSError, KeyError, ValueError):
        pass
    return "0+unknown"


# pyproject.toml is the only place the version is written down
try:
    __version__ = version("oram")
except PackageNotFoundError:
    __version__ = _source_tree_version()
