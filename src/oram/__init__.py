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

from oram.auditum_bridge import (  # noqa: E402
    AUDITUM_COLLECTION_SCHEMA,
    AUDITUM_LAYER_SCHEMA,
    ORAM_AUDITUM_PROFILE_ID,
    analysis_to_observation_layer,
    command_to_collection_move,
    export_encounter_bundle,
    import_auditum_to_layer,
    layer_to_encounter_layer,
    prompt_sha256,
    render_to_derivation_layer,
    session_to_auditum,
)

__all__ = [
    "__version__",
    "AUDITUM_COLLECTION_SCHEMA",
    "AUDITUM_LAYER_SCHEMA",
    "ORAM_AUDITUM_PROFILE_ID",
    "analysis_to_observation_layer",
    "command_to_collection_move",
    "export_encounter_bundle",
    "import_auditum_to_layer",
    "layer_to_encounter_layer",
    "prompt_sha256",
    "render_to_derivation_layer",
    "session_to_auditum",
]
