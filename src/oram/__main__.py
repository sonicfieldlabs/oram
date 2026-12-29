"""oram cli entrypoint."""

from __future__ import annotations

import os
from pathlib import Path

import typer

from oram.config import OramConfig, load_dotenv

cli = typer.Typer(
    name="oram",
    help="a speech-operated terminal looper for synthetic sound studies",
    add_completion=False,
    no_args_is_help=False,
)
credentials_cli = typer.Typer(
    name="credentials",
    help="manage local provider credentials",
    add_completion=False,
)
cli.add_typer(credentials_cli)


def _run_app(
    list_devices: bool,
    input_device: int | None,
    output_device: int | None,
    session_name: str | None,
    session_dir: Path | None,
    no_stt: bool,
    mock_audio: bool,
    sample_rate: int | None,
    block_size: int | None,
) -> None:
    """build config and start the app."""
    load_dotenv()

    if list_devices:
        from oram.audio.device import list_audio_devices

        list_audio_devices()
        raise typer.Exit()

    config = OramConfig.from_env()
    # cli overrides
    if input_device is not None:
        config.input_device = input_device
    if output_device is not None:
        config.output_device = output_device
    if session_name is not None:
        config.session_name = session_name
    if session_dir is not None:
        config.session_dir = session_dir
    config.no_stt = no_stt
    # --mock-audio is an explicit request; real audio stays the default
    config.mock_audio = mock_audio
    if sample_rate is not None:
        config.sample_rate = sample_rate
    if block_size is not None:
        config.block_size = block_size

    from oram.app import run as app_run

    app_run(config)


@cli.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    list_devices: bool = typer.Option(False, "--list-devices", help="list audio devices and exit"),
    input_device: int | None = typer.Option(None, "--input-device", help="input device index"),
    output_device: int | None = typer.Option(None, "--output-device", help="output device index"),
    session_name: str | None = typer.Option(None, "--session-name", help="name for this session"),
    session_dir: Path | None = typer.Option(None, "--session-dir", help="session archive directory"),
    no_stt: bool = typer.Option(False, "--no-stt", help="disable speech-to-text"),
    mock_audio: bool = typer.Option(False, "--mock-audio", help="run without audio hardware"),
    sample_rate: int | None = typer.Option(None, "--sample-rate", help="audio sample rate"),
    block_size: int | None = typer.Option(None, "--block-size", help="audio block size"),
) -> None:
    """start oram when no subcommand is supplied."""
    if ctx.invoked_subcommand is not None:
        return
    _run_app(
        list_devices=list_devices,
        input_device=input_device,
        output_device=output_device,
        session_name=session_name,
        session_dir=session_dir,
        no_stt=no_stt,
        mock_audio=mock_audio,
        sample_rate=sample_rate,
        block_size=block_size,
    )


@cli.command()
def run(
    list_devices: bool = typer.Option(False, "--list-devices", help="list audio devices and exit"),
    input_device: int | None = typer.Option(None, "--input-device", help="input device index"),
    output_device: int | None = typer.Option(None, "--output-device", help="output device index"),
    session_name: str | None = typer.Option(None, "--session-name", help="name for this session"),
    session_dir: Path | None = typer.Option(None, "--session-dir", help="session archive directory"),
    no_stt: bool = typer.Option(False, "--no-stt", help="disable speech-to-text"),
    mock_audio: bool = typer.Option(False, "--mock-audio", help="run without audio hardware"),
    sample_rate: int | None = typer.Option(None, "--sample-rate", help="audio sample rate"),
    block_size: int | None = typer.Option(None, "--block-size", help="audio block size"),
) -> None:
    """start oram."""
    _run_app(
        list_devices=list_devices,
        input_device=input_device,
        output_device=output_device,
        session_name=session_name,
        session_dir=session_dir,
        no_stt=no_stt,
        mock_audio=mock_audio,
        sample_rate=sample_rate,
        block_size=block_size,
    )


def _validate_session_archive_path(session_path: str, command_name: str) -> Path:
    """Validate that a session archive sits inside an allowed local session root."""
    from oram.archive.safety import validate_export_path
    from oram_library.library import default_library_root

    load_dotenv()
    # the archive must sit under the working directory, the configured session
    # folder, or the library's Sessions folder (where the app and daemon save)
    allowed = [OramConfig.from_env().session_dir, default_library_root() / "Sessions"]
    validated = None
    error: ValueError | None = None
    for session_dir in allowed:
        try:
            validated = validate_export_path(Path(session_path), session_dir=session_dir)
            break
        except ValueError as exc:
            error = exc
    if validated is None:
        typer.echo(f"{command_name} blocked: {error}", err=True)
        raise typer.Exit(code=1) from error
    return validated


@cli.command()
def export(session_path: str = typer.Argument(..., help="path to session folder")) -> None:
    """refresh a session archive's mix, waveform, and listening report."""
    from oram.archive.session import refresh_session_folder

    validated = _validate_session_archive_path(session_path, "export")
    try:
        folder = refresh_session_folder(validated)
    except Exception as exc:
        typer.echo(f"export failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"session archive ready: {folder}")
    raise typer.Exit()


@cli.command("export-auditum")
def export_auditum(
    session_path: str = typer.Argument(..., help="path to saved session folder"),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="output JSON path (use '-' for stdout), .auditum archive, .auditum.d bundle, or directory",
    ),
    bundle: bool = typer.Option(
        False,
        "--bundle",
        help="materialize verified .auditum.d/ bundle(s) and packed .auditum archive(s) (requires optional 'auditum')",
    ),
    slot: int | None = typer.Option(
        None,
        "--slot",
        min=1,
        help="select a single 1-based layer slot when exporting a .auditum archive or bundle",
    ),
    embed_audio: bool = typer.Option(
        False,
        "--embed-audio",
        help="embed verified session stem audio into .auditum bundle(s) (default: metadata-only)",
    ),
    include_analysis: bool = typer.Option(
        True,
        "--analysis/--no-analysis",
        help="include automated observation telemetry layers",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="overwrite existing output file or bundle target",
    ),
) -> None:
    """export a saved ORAM session as an Auditum Record collection JSON or .auditum bundle(s)."""
    import hashlib
    import json
    import tempfile

    from oram.archive.log import read_command_log
    from oram.archive.safety import safe_segment
    from oram.auditum_bridge import export_encounter_bundle, session_to_auditum

    validated = _validate_session_archive_path(session_path, "export-auditum")
    if not validated.is_dir():
        typer.echo(f"export-auditum failed: {validated} is not a directory", err=True)
        raise typer.Exit(code=1)

    meta_file = validated / "session.json"
    if not meta_file.is_file():
        typer.echo(f"export-auditum failed: no session.json in {validated}", err=True)
        raise typer.Exit(code=1)

    is_single_archive = output is not None and output.suffix == ".auditum"
    is_single_bundle_dir = output is not None and output.name.endswith(".auditum.d")
    bundle_mode = bundle or is_single_archive or is_single_bundle_dir

    if not bundle_mode and slot is not None:
        typer.echo(
            "export-auditum failed: --slot is only supported with --bundle or a .auditum / .auditum.d target",
            err=True,
        )
        raise typer.Exit(code=2)

    if not bundle_mode and embed_audio:
        typer.echo(
            "export-auditum failed: --embed-audio requires --bundle or a .auditum / .auditum.d target",
            err=True,
        )
        raise typer.Exit(code=2)

    if bundle_mode:
        try:
            import auditum as _auditum_pkg  # noqa: F401
        except ImportError:
            typer.echo(
                "export-auditum failed: optional package 'auditum' is required to materialize or pack .auditum bundles. "
                "Install 'auditum' (from sonicfieldlabs/auditum-record) or run without --bundle for standalone JSON export.",
                err=True,
            )
            raise typer.Exit(code=1) from None

    try:
        manifest_json = json.loads(meta_file.read_text(encoding="utf-8"))
        cmd_log_path = validated / "commands.log"
        cmd_entries = read_command_log(cmd_log_path) if cmd_log_path.is_file() else []

        media_entries_by_slot: dict[int, dict[str, object]] | None = None
        media_files_by_slot: dict[int, list[tuple[str, Path, str, str]]] = {}

        if embed_audio:
            mime_by_ext = {"wav": "audio/wav", "flac": "audio/flac", "aiff": "audio/aiff", "aif": "audio/aiff"}
            stems_root = (validated / "stems").resolve()
            media_entries_by_slot = {}
            for entry in manifest_json.get("layers") or []:
                if not isinstance(entry, dict):
                    continue
                raw_slot = entry.get("id")
                slot_num = raw_slot if type(raw_slot) is int and raw_slot >= 1 else None
                if slot_num is None:
                    raw_zero = entry.get("slot")
                    if type(raw_zero) is int and raw_zero >= 0:
                        slot_num = raw_zero + 1
                if slot_num is None or (slot is not None and slot_num != slot):
                    continue
                stem_name = entry.get("stem")
                if not isinstance(stem_name, str) or not stem_name.strip():
                    raise ValueError(f"slot {slot_num}: missing stem filename in session.json")
                safe_stem = safe_segment(stem_name, fallback="")
                if not safe_stem or safe_stem != stem_name.strip():
                    raise ValueError(f"slot {slot_num}: unsafe stem filename {stem_name!r}")
                stem_path = (stems_root / safe_stem).resolve()
                try:
                    stem_path.relative_to(stems_root)
                except ValueError as exc:
                    raise ValueError(f"slot {slot_num}: stem path escapes session stems directory") from exc
                if not stem_path.is_file():
                    raise ValueError(f"slot {slot_num}: stem file not found ({safe_stem})")
                ext = stem_path.suffix.lstrip(".").lower()
                mime = mime_by_ext.get(ext)
                if mime is None:
                    raise ValueError(f"slot {slot_num}: unsupported stem audio extension '.{ext}'")
                stem_bytes = stem_path.read_bytes()
                stem_sha = hashlib.sha256(stem_bytes).hexdigest()
                declared_sha = entry.get("sha256")
                if isinstance(declared_sha, str) and declared_sha and declared_sha.lower() != stem_sha:
                    raise ValueError(f"slot {slot_num}: stem SHA-256 mismatch against session.json")
                media_entries_by_slot[slot_num] = {
                    "id": "m0",
                    "status": "embedded",
                    "sha256": stem_sha,
                    "bytes": len(stem_bytes),
                    "mime": mime,
                    "path": f"media/sha256/{stem_sha}.{ext}",
                }
                media_files_by_slot[slot_num] = [("m0", stem_path, ext, mime)]

        exported = session_to_auditum(
            manifest_json,
            commands=cmd_entries,
            include_analysis=include_analysis,
            media_entries_by_slot=media_entries_by_slot,
        )
    except Exception as exc:
        typer.echo(f"export-auditum failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    # Standalone collection + encounters JSON export (default, zero optional deps)
    if not bundle_mode:
        payload = json.dumps(exported, indent=2, ensure_ascii=False) + "\n"
        if output is not None and str(output) == "-":
            typer.echo(payload, nl=False)
            raise typer.Exit()
        target_json = output if output is not None else validated / f"{validated.name}.auditum.json"
        if target_json.exists() and not overwrite:
            typer.echo(
                f"export-auditum failed: target already exists ({target_json}); pass --overwrite to replace",
                err=True,
            )
            raise typer.Exit(code=1)
        try:
            target_json.parent.mkdir(parents=True, exist_ok=True)
            target_json.write_text(payload, encoding="utf-8")
        except Exception as exc:
            typer.echo(f"export-auditum failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(f"auditum collection ready: {target_json} ({len(exported['encounters'])} encounter(s))")
        raise typer.Exit()

    # Verified .auditum bundle / archive export (requires optional 'auditum' package)
    encounters = exported["encounters"]
    if slot is not None:
        encounters = [enc for enc in encounters if enc["slot"] == slot]
        if not encounters:
            avail = ", ".join(str(enc["slot"]) for enc in exported["encounters"])
            typer.echo(
                f"export-auditum failed: slot {slot} not found in session (available slots: {avail})",
                err=True,
            )
            raise typer.Exit(code=1)

    try:
        if is_single_archive or is_single_bundle_dir:
            if len(encounters) != 1:
                avail = ", ".join(str(enc["slot"]) for enc in encounters)
                raise ValueError(
                    f"session has {len(encounters)} active layers (slots: {avail}); "
                    "pass --slot N to export a single .auditum archive/bundle, "
                    "or pass a directory target with --bundle to export all slots"
                )
            enc = encounters[0]
            slot_files = media_files_by_slot.get(enc["slot"])
            assert output is not None
            output.parent.mkdir(parents=True, exist_ok=True)
            if is_single_archive:
                with tempfile.TemporaryDirectory(prefix="oram-auditum-") as tmp_dir:
                    tmp_bundle = Path(tmp_dir) / f"slot_{enc['slot']}.auditum.d"
                    res = export_encounter_bundle(
                        enc,
                        tmp_bundle,
                        pack_archive=output,
                        media_files=slot_files,
                        overwrite=overwrite,
                    )
                typer.echo(f"auditum archive ready: {res['archive_path']} ({res['genesis_id']})")
            else:
                res = export_encounter_bundle(
                    enc,
                    output,
                    pack_archive=None,
                    media_files=slot_files,
                    overwrite=overwrite,
                )
                typer.echo(f"auditum bundle ready: {res['bundle_dir']} ({res['genesis_id']})")
            raise typer.Exit()

        target_dir = output if output is not None else validated / "auditum"
        target_dir.mkdir(parents=True, exist_ok=True)
        written_archives: list[Path] = []
        for enc in encounters:
            slot_num = enc["slot"]
            res = export_encounter_bundle(
                enc,
                target_dir / f"slot_{slot_num}.auditum.d",
                pack_archive=target_dir / f"slot_{slot_num}.auditum",
                media_files=media_files_by_slot.get(slot_num),
                overwrite=overwrite,
            )
            if res["archive_path"] is not None:
                written_archives.append(res["archive_path"])

        collection_doc = exported["collection"]
        if slot is not None:
            exported_gids = {enc["genesis_id"] for enc in encounters}
            filtered_collection = dict(collection_doc)
            filtered_collection["members"] = [
                m for m in collection_doc.get("members", []) if m.get("genesis_id") in exported_gids
            ]
            if "ties" in collection_doc:
                kept_ties = [
                    t
                    for t in collection_doc["ties"]
                    if t.get("from_genesis_id") in exported_gids and t.get("to_genesis_id") in exported_gids
                ]
                if kept_ties:
                    filtered_collection["ties"] = kept_ties
                else:
                    filtered_collection.pop("ties", None)
            if "moves" in collection_doc:
                kept_moves = [
                    mv
                    for mv in collection_doc["moves"]
                    if mv.get("genesis_id") is None or mv.get("genesis_id") in exported_gids
                ]
                filtered_collection["moves"] = kept_moves
            if isinstance(collection_doc.get("ext"), dict):
                filtered_ext = json.loads(json.dumps(collection_doc["ext"]))
                oram_ext = filtered_ext.get(exported["profile_id"])
                if isinstance(oram_ext, dict) and "unresolved_parents" in oram_ext:
                    kept_unresolved = [
                        up for up in oram_ext["unresolved_parents"] if up.get("slot") == slot
                    ]
                    if kept_unresolved:
                        oram_ext["unresolved_parents"] = kept_unresolved
                    else:
                        oram_ext.pop("unresolved_parents", None)
                filtered_collection["ext"] = filtered_ext
            collection_doc = filtered_collection

        collection_file = target_dir / "collection.auditum.json"
        if collection_file.exists() and not overwrite:
            raise FileExistsError(f"target already exists ({collection_file}); pass --overwrite to replace")
        collection_file.write_text(
            json.dumps(collection_doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except typer.Exit:
        raise
    except ImportError as exc:
        typer.echo(
            f"export-auditum failed: {exc}. "
            "Install 'auditum' (from sonicfieldlabs/auditum-record) or run without --bundle for standalone JSON export.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        typer.echo(f"export-auditum failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"auditum bundles ready: {target_dir} ({len(written_archives)} archive(s), collection.auditum.json)"
    )
    raise typer.Exit()


@cli.command()
def dashboard(
    host: str = typer.Option("127.0.0.1", "--host", help="server host"),
    port: int = typer.Option(3333, "--port", help="server port"),
    allow_lan: bool = typer.Option(False, "--allow-lan", help="bind to 0.0.0.0 (exposes on LAN)"),
    mock_audio: bool = typer.Option(False, "--mock-audio", help="use mock audio engine instead of hardware"),
) -> None:
    """launch the web dashboard."""
    import socket

    load_dotenv()
    config = OramConfig.from_env()

    import ipaddress

    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    exposes_lan = allow_lan or not loopback
    if exposes_lan:
        if allow_lan:
            host = "0.0.0.0"
        token = config.dashboard_token or os.environ.get("ORAM_DASHBOARD_TOKEN", "")
        if not token:
            typer.echo(
                "ERROR: LAN dashboard binding requires ORAM_DASHBOARD_TOKEN. "
                "Set a token first, then open the dashboard with ?token=<token>.",
                err=True,
            )
            raise typer.Exit(code=2)

    typer.echo("oram dashboard")
    typer.echo(f"  local → http://localhost:{port}")

    # detect and print LAN IP only when actually binding to LAN
    if exposes_lan:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
            s.close()
            typer.echo(f"  lan   → http://{lan_ip}:{port}")
        except Exception:
            pass

    from oram.web.server import run_server

    run_server(host=host, port=port, allow_lan=exposes_lan, mock_audio=mock_audio)


@cli.command()
def daemon(
    host: str = typer.Option("127.0.0.1", "--host", help="server host"),
    port: str = typer.Option("auto", "--port", help="server port or 'auto'"),
    mock_audio: bool = typer.Option(False, "--mock-audio", help="use mock audio engine"),
    session_dir: Path | None = typer.Option(None, "--session-dir", help="session archive directory"),
    no_auth: bool = typer.Option(False, "--no-auth", help="disable local daemon bearer token"),
    parent_pid: int | None = typer.Option(
        None,
        "--parent-pid",
        envvar="ORAM_PARENT_PID",
        help="exit when this process exits (set by the macOS app)",
    ),
) -> None:
    """launch the local ORAM daemon for app/plugin control."""
    if host not in ("127.0.0.1", "localhost"):
        typer.echo("ERROR: oram daemon only supports localhost binding by default.", err=True)
        raise typer.Exit(code=2)

    from oram_daemon.server import run_daemon

    run_daemon(
        host="127.0.0.1" if host == "localhost" else host,
        port=port,
        mock_audio=mock_audio,
        session_dir=session_dir,
        auth_token="" if no_auth else None,
        parent_pid=parent_pid,
    )


@credentials_cli.command("set")
def credentials_set(
    provider: str = typer.Argument(..., help="provider id, e.g. elevenlabs"),
) -> None:
    """store a provider credential in the local credential vault."""
    import getpass

    from oram_security.credentials import default_credential_store

    secret = getpass.getpass(f"{provider} API key: ")
    store = default_credential_store()
    try:
        store.set_secret(provider, secret)
    except Exception as exc:
        typer.echo(f"credential write failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{provider}: stored in local credential vault")


@credentials_cli.command("status")
def credentials_status() -> None:
    """show provider credential status without revealing secrets."""
    from oram_security.credentials import default_credential_store

    store = default_credential_store()
    for provider in ("elevenlabs", "stability", "huggingface", "fal", "replicate"):
        status = store.status(provider)
        configured = "configured" if status.configured else "missing"
        typer.echo(f"{provider}: {configured} ({status.source})")


@credentials_cli.command("delete")
def credentials_delete(provider: str = typer.Argument(..., help="provider id, e.g. elevenlabs")) -> None:
    """delete a provider credential from the local credential vault."""
    from oram_security.credentials import default_credential_store

    store = default_credential_store()
    try:
        store.delete_secret(provider)
    except Exception as exc:
        typer.echo(f"credential delete failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{provider}: deleted from local credential vault")


@credentials_cli.command("test")
def credentials_test(provider: str = typer.Argument(..., help="provider id, e.g. elevenlabs")) -> None:
    """test whether a provider credential is configured and usable."""
    from oram.config import OramConfig
    from oram_daemon.server import LocalOramService

    load_dotenv()
    service = LocalOramService(OramConfig.from_env(), mock_audio=True)
    try:
        result = service.test_credentials(provider)
    finally:
        service.shutdown()
    typer.echo(f"{provider}: {result.get('status')}")


@cli.command()
def doctor(
    privacy: bool = typer.Option(False, "--privacy", help="also list network, token and credential settings"),
) -> None:
    """check this machine's ORAM setup: audio, engines, local model, daemon."""
    import platform
    import shutil
    import sys

    from oram import __version__
    from oram.engines.registry import EngineRegistry
    from oram.engines.sa3_launcher import SETUP_HINT, embedded_runtime_available, sa3_repo_dir
    from oram_library.library import default_library_root

    load_dotenv()
    cfg = OramConfig.from_env()
    problems = 0

    def line(label: str, value: str, ok: bool = True) -> None:
        nonlocal problems
        if not ok:
            problems += 1
        typer.echo(f"  {'✓' if ok else '!'} {label}: {value}")

    typer.echo(f"oram {__version__} doctor")
    line("python", f"{platform.python_version()} ({sys.executable})", sys.version_info >= (3, 11))
    line("platform", f"{platform.system()} {platform.machine()}")
    line("sample rate / block", f"{cfg.sample_rate} Hz / {cfg.block_size}")
    line("session folder", str(cfg.session_dir))
    line("library", str(default_library_root()))

    try:
        import sounddevice as sd

        devices = list(sd.query_devices())
        inputs = sum(1 for device in devices if device["max_input_channels"] > 0)
        outputs = sum(1 for device in devices if device["max_output_channels"] > 0)
        line("audio devices", f"{inputs} input, {outputs} output", outputs > 0)
    except Exception as exc:
        line("audio devices", f"unavailable ({exc}); use --mock-audio", False)

    registry = EngineRegistry.from_config(cfg)
    available = [adapter.spec.id for adapter in registry.get_available()]
    line("engines available", ", ".join(available) or "none")

    if embedded_runtime_available():
        line("local Stable Audio 3", f"installed ({sa3_repo_dir()})")
    else:
        # not a problem: cloud engines or the mock still work
        typer.echo(f"  - local Stable Audio 3: not installed; {SETUP_HINT}")

    if cfg.llm_backend == "none":
        typer.echo("  - llm backend: none (deterministic command parser only)")
    else:
        tool = "opencode" if cfg.llm_backend == "opencode" else "codex"
        found = shutil.which(tool)
        line("llm backend", f"{cfg.llm_backend} ({found or tool + ' not on PATH'})", bool(found))

    from oram_daemon.metadata import daemon_metadata_path

    meta = daemon_metadata_path()
    typer.echo(f"  - daemon: {'running (' + str(meta) + ')' if meta.exists() else 'not running'}")

    if privacy:
        from oram_security.credentials import default_credential_store
        from oram_security.network import allowed_hosts

        store = default_credential_store()
        typer.echo("privacy")
        typer.echo(f"  generator backend: {cfg.generator_backend}")
        typer.echo(f"  llm backend: {cfg.llm_backend}")
        typer.echo("  telemetry: none (ORAM has no telemetry)")
        typer.echo(f"  network allowlist: {', '.join(sorted(allowed_hosts()))}")
        typer.echo(f"  dashboard token: {'configured' if cfg.dashboard_token else 'missing'}")
        typer.echo(f"  ORAM_ALLOW_LAN: {'enabled' if os.environ.get('ORAM_ALLOW_LAN') else 'disabled'}")
        if os.environ.get("ORAM_ALLOW_LAN"):
            typer.echo("  WARNING: LAN mode can expose local control paths. Use a token.", err=True)
        for provider in ("elevenlabs", "stability", "huggingface", "fal", "replicate"):
            status = store.status(provider)
            typer.echo(f"  {provider}: {'configured' if status.configured else 'missing'} ({status.source})")

    if problems:
        typer.echo(f"{problems} problem(s) found")
        raise typer.Exit(code=1)


@cli.command()
def lineage(
    session_path: str = typer.Argument(..., help="path to a saved session directory"),
) -> None:
    """display the sonic genealogy tree for a saved session."""
    import json

    session_dir = Path(session_path)
    if not session_dir.is_dir():
        typer.echo(f"error: {session_path} is not a directory", err=True)
        raise typer.Exit(code=1)

    meta_file = session_dir / "session.json"
    if not meta_file.exists():
        typer.echo(f"error: no session.json in {session_path}", err=True)
        raise typer.Exit(code=1)

    data = json.loads(meta_file.read_text())
    layers_data = data.get("layers", [])

    if not layers_data:
        typer.echo("  no layers in session")
        raise typer.Exit()

    import numpy as np

    from oram.archive.lineage import format_lineage_text
    from oram.types import GenerationEngine, Layer, ListeningRoute, SourceType

    # A tree needs only metadata. Avoid decoding every stem just to show it.
    layers = []
    for entry in layers_data:
        number = entry.get("id")
        slot = number - 1 if type(number) is int else entry.get("slot", 0)
        layer = Layer(
            id=entry.get("layer_id") or (number if isinstance(number, str) else f"layer-{slot + 1:03d}"),
            name=entry.get("name", ""),
            slot=slot,
            take_id=entry.get("take_id"),
            parent_layer_id=entry.get("parent_layer_id"),
            parent_take_id=entry.get("parent_take_id"),
            unresolved_parent_layer_id=entry.get("unresolved_parent_layer_id"),
            generation_depth=entry.get("generation_depth", 0),
            buffer=np.zeros((1, 2), dtype=np.float32),
        )
        for field, enum in (("source_type", SourceType), ("listening_route", ListeningRoute),
                            ("generation_engine", GenerationEngine)):
            try:
                setattr(layer, field, enum(entry.get(field)))
            except ValueError:
                pass
        layer.is_generated = layer.source_type == SourceType.GENERATED
        layers.append(layer)

    tree = format_lineage_text(layers)
    typer.echo(f"\n  oram lineage — {session_dir.name}")
    typer.echo(f"  {'─' * 40}")
    typer.echo(tree)
    typer.echo()


def main() -> None:
    from oram.config import ConfigError

    try:
        cli()
    except ConfigError as exc:
        # a bad setting in the environment or .env: say which, without a traceback
        typer.echo(f"oram: configuration error: {exc}", err=True)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
