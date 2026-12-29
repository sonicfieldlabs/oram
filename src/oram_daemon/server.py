"""Local FastAPI daemon for app and plug-in control of ORAM."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from oram import __version__
from oram.audio.importer import MAX_UPLOAD_BYTES
from oram.config import OramConfig, load_dotenv
from oram.service import OramRuntime
from oram.service.frames import FrameGate, SharedFrames
from oram.service.job_api import install_jobs
from oram.service.stable_audio import StableAudioRenderRequest
from oram_daemon.metadata import (
    DaemonAlreadyRunningError,
    acquire_instance_lock,
    bind_listening_socket,
    remove_daemon_metadata,
    write_daemon_metadata,
)
from oram_library import OramLibrary
from oram_security import CredentialStore, default_credential_store
from oram_security.credentials import PROVIDER_ENV_KEYS, test_provider_credential
from oram_security.local_http import is_loopback_host, is_loopback_origin

logger = logging.getLogger(__name__)
_DEFAULT_REQUEST_BODY = Request.body


def package_version() -> str:
    return __version__


class CommandRequest(BaseModel):
    provider: str = ""
    model: str = "auto"
    text: str = Field(min_length=1)


class ParseActionRequest(BaseModel):
    text: str = Field(min_length=1)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    duration: float = 8.0
    provider: str = "auto"
    model: str = "auto"
    target_layer: int | str | None = "first_empty"
    tags: list[str] = Field(default_factory=list)


class PluginGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    duration: float = 8.0
    provider: str = "auto"
    model: str = "auto"
    tags: list[str] = Field(default_factory=list)


class LayerTargetRequest(BaseModel):
    target: int | str = "selected"


class LoopRegionRequest(BaseModel):
    target: int | str = "selected"
    start_pct: float | None = None
    end_pct: float | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    enabled: bool = True


class LoopFadeRequest(BaseModel):
    target: int | str = "selected"
    fade_in_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    fade_out_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    fade_in_seconds: float | None = Field(default=None, ge=0.0)
    fade_out_seconds: float | None = Field(default=None, ge=0.0)


class InpaintRegionPayload(BaseModel):
    start_pct: float = Field(ge=0.0, le=100.0)
    end_pct: float = Field(ge=0.0, le=100.0)


class InpaintRegionsRequest(BaseModel):
    target: int | str = "selected"
    regions: list[InpaintRegionPayload] = Field(default_factory=list)


class PlaybackReverseRequest(BaseModel):
    target: int | str = "selected"
    enabled: bool | None = None


class GenerateFromRequest(BaseModel):
    target: int | str = "selected"
    route: str = "hybrid"
    engine: str = "auto"
    duration: float | None = None
    provider: str = ""
    intent: str = "auto"


class VolumeRequest(BaseModel):
    gesture: str | None = Field(None, max_length=80)
    target: int | str = "selected"
    volume: float = Field(ge=0.0, le=2.0)


class OpenSessionRequest(BaseModel):
    name: str = Field("latest", min_length=1, max_length=128)


class PanRequest(BaseModel):
    gesture: str | None = Field(None, max_length=80)
    target: int | str = "selected"
    pan: float = Field(ge=-1.0, le=1.0)


class InputModeRequest(BaseModel):
    mode: str = Field(pattern="^(prompt|audio|listen)$")


class SettingsRequest(BaseModel):
    input_device: int | None = None
    output_device: int | None = None
    sample_rate: int | None = None
    block_size: int | None = None
    bit_depth: int | None = None
    rec_format: str | None = None


class RecordStartRequest(BaseModel):
    target: int | str = "selected"
    duration: float | None = None


class MasterRecordRequest(BaseModel):
    action: str = Field(pattern="^(start|stop)$")


class CredentialTestRequest(BaseModel):
    provider: str = "elevenlabs"


class CredentialSetRequest(BaseModel):
    provider: str
    value: str = Field(min_length=1, max_length=512)


class CredentialDeleteRequest(BaseModel):
    provider: str


class FavoriteRequest(BaseModel):
    favorite: bool = True


class TagsRequest(BaseModel):
    tags: list[str] = Field(default_factory=list)


class RevealRequest(BaseModel):
    sound_id: str | None = None
    path: str | None = None


class ExportRequest(BaseModel):
    sound_id: str | None = None
    format: str = "wav"


# Routes a client may call before it has read the discovery file. /health
# reveals only liveness and the version (used for the app's version handshake).
UNAUTHENTICATED_PATHS = frozenset({"/health"})


def _token_matches(presented: str, token: str) -> bool:
    return hmac.compare_digest(presented.encode("utf-8"), token.encode("utf-8"))


def _bearer_matches(header_value: str, token: str) -> bool:
    return _token_matches(header_value, f"Bearer {token}")


class BearerAuthMiddleware:
    """Pure ASGI middleware guarding every daemon HTTP route.

    - The Host header must name a loopback address and any Origin must be a
      loopback origin (blocks DNS rebinding and drive-by browser requests,
      even when auth is disabled with ``--no-auth``).
    - When a token is configured, every route except /health requires it,
      reads included: state, library and credential status are private too.
    """

    def __init__(self, app, token: str | None = None):
        self.app = app
        self.token = token or ""

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        host: str | None = None
        origin: str | None = None
        authorization = ""
        for raw_key, raw_value in scope.get("headers") or ():
            key = raw_key.lower()
            if key == b"host" and host is None:
                host = raw_value.decode("latin-1")
            elif key == b"origin" and origin is None:
                origin = raw_value.decode("latin-1")
            elif key == b"authorization" and not authorization:
                authorization = raw_value.decode("latin-1")

        if not is_loopback_host(host):
            response = JSONResponse({"error": "forbidden host"}, status_code=403)
            await response(scope, receive, send)
            return
        if not is_loopback_origin(origin):
            response = JSONResponse({"error": "forbidden origin"}, status_code=403)
            await response(scope, receive, send)
            return
        if self.token and scope.get("method") != "OPTIONS" and scope.get("path") not in UNAUTHENTICATED_PATHS:
            if not _bearer_matches(authorization, self.token):
                response = JSONResponse({"error": "unauthorized"}, status_code=401)
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


def _normalize_provider(provider: str) -> str:
    normalized = provider.strip().lower()
    if normalized not in PROVIDER_ENV_KEYS:
        raise ValueError(f"unknown provider: {provider}")
    return normalized


_CREDENTIAL_CONFIG_ATTRS = {
    "elevenlabs": "elevenlabs_api_key",
    "stability": "stability_api_key",
    "huggingface": "hf_token",
    "fal": "fal_key",
    "replicate": "replicate_api_token",
}


class LocalOramService(OramRuntime):
    """The shared runtime plus what only the daemon offers: credentials,
    provider discovery and plug-in generation."""

    def __init__(
        self,
        config: OramConfig,
        *,
        library: OramLibrary | None = None,
        credential_store: CredentialStore | None = None,
        mock_audio: bool = False,
    ):
        self.credential_store = credential_store or default_credential_store()
        self._cred_lock = threading.Lock()
        library = library or OramLibrary()
        super().__init__(config, mock_audio=mock_audio, library=library, export_dir=library.exports_dir)
        self.start()
        self.append_log("oram daemon ready")

    def state(self) -> dict[str, Any]:
        payload = super().state()
        with self._log_lock:
            recent_logs = list(self.logs[-24:])
            recent_events = list(self.log_events[-24:])
        payload.update(
            version=package_version(),
            session_dir=str(self.config.session_dir),
            library_dir=str(self.library.root),
            selected_layer=self.layers.selected + 1,
            log=recent_logs,
            log_events=recent_events,
        )
        return payload

    def refresh_provider_credentials(self) -> None:
        """Pick up provider keys added to or removed from the credential store."""
        changed = False
        with self._cred_lock:
            for provider, attr in _CREDENTIAL_CONFIG_ATTRS.items():
                try:
                    value = self.credential_store.get_secret(provider) or ""
                except Exception:
                    value = ""
                if getattr(self.config, attr, "") != value:
                    setattr(self.config, attr, value)
                    changed = True
            if changed:
                self.refresh_engines()
        if changed:
            self.append_log("provider engines refreshed")

    def providers(self) -> dict[str, Any]:
        self.refresh_provider_credentials()
        keys = ("id", "provider", "label", "mode", "requires_api_key", "available", "capabilities", "max_duration")
        engines = [{key: engine[key] for key in keys} for engine in self.engines()]
        return {"engines": engines, "available": sum(1 for engine in engines if engine["available"])}

    def credentials_status(self) -> dict[str, Any]:
        return {provider: self.credential_store.status(provider).as_dict() for provider in _CREDENTIAL_CONFIG_ATTRS}

    def generate(self, prompt: str, **kwargs) -> dict[str, Any]:
        self.refresh_provider_credentials()
        return super().generate(prompt, **kwargs)

    def stable_audio_render(self, req: StableAudioRenderRequest, **kwargs) -> dict[str, Any]:
        self.refresh_provider_credentials()
        return super().stable_audio_render(req, **kwargs)

    def set_credentials(self, provider: str, value: str) -> dict[str, Any]:
        """store a provider key in the daemon's credential store.

        this is the supported path for host apps: the packaged SwiftUI app
        cannot share Keychain items with the separately-signed python daemon,
        so it pushes keys over the authenticated localhost API instead.
        """
        try:
            provider = _normalize_provider(provider)
        except ValueError:
            return {"status": "error", "provider": provider, "message": "unknown provider"}
        try:
            self.credential_store.set_secret(provider, value)
        except Exception:
            logger.exception("credential write failed")
            return {
                "status": "error",
                "provider": provider,
                "message": "credential write failed",
            }
        self.refresh_provider_credentials()
        self.append_log(f"credentials updated: {provider}")
        return {"status": "ok", "provider": provider, "configured": True}

    def delete_credentials(self, provider: str) -> dict[str, Any]:
        """remove a provider key from every credential layer the daemon reads.

        the app deletes its own Keychain copy and then calls this, so a key the
        UI reports as deleted is no longer used for generation.
        """
        try:
            provider = _normalize_provider(provider)
        except ValueError:
            return {"status": "error", "provider": provider, "message": "unknown provider"}
        try:
            self.credential_store.delete_secret(provider)
        except Exception:
            logger.exception("credential delete failed")
            return {"status": "error", "provider": provider, "message": "credential delete failed"}
        self.refresh_provider_credentials()
        configured = self.credential_store.status(provider).configured
        self.append_log(f"credentials deleted: {provider}")
        return {"status": "ok", "provider": provider, "configured": configured}

    def test_credentials(self, provider: str) -> dict[str, Any]:
        return test_provider_credential(provider, self.credential_store)


def _ok_or_400(payload: dict[str, Any]):
    if payload.get("status") == "error":
        error = payload.get("error")
        status_code = 409 if error in {"busy", "conflict"} else 403 if error == "forbidden" else 400
        return JSONResponse(payload, status_code=status_code)
    return payload


def create_app(
    service: LocalOramService,
    *,
    auth_token: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.service.shutdown()
        from oram.engines.sa3_launcher import stop_sa3_server
        stop_sa3_server()

    app = FastAPI(title="ORAM Local Daemon", lifespan=lifespan)
    app.state.service = service
    app.state.request_shutdown = None
    install_jobs(app, lambda: service)
    app.add_middleware(BearerAuthMiddleware, token=auth_token)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "version": package_version(),
            "pid": os.getpid(),
            "audio_running": bool(service.engine.is_running()),
        }

    @app.post("/shutdown")
    async def shutdown():
        """Stop audio and exit; used by the macOS app when it quits."""
        request_shutdown = app.state.request_shutdown
        if request_shutdown is None:
            return JSONResponse({"status": "error", "message": "shutdown not supported"}, status_code=409)
        service.append_log("shutdown requested")
        await asyncio.to_thread(service.router.kill_all_audio)
        request_shutdown()
        return {"status": "ok"}

    @app.get("/state")
    async def state():
        return await asyncio.to_thread(service.state)

    @app.get("/providers")
    async def providers():
        return await asyncio.to_thread(service.providers)

    @app.get("/credentials/status")
    async def credentials_status():
        return await asyncio.to_thread(service.credentials_status)

    @app.post("/credentials/test")
    async def credentials_test(req: CredentialTestRequest):
        return await asyncio.to_thread(service.test_credentials, req.provider)

    @app.post("/credentials/set")
    async def credentials_set(req: CredentialSetRequest):
        return await asyncio.to_thread(service.set_credentials, req.provider, req.value)

    @app.post("/credentials/delete")
    async def credentials_delete(req: CredentialDeleteRequest):
        return await asyncio.to_thread(service.delete_credentials, req.provider)

    @app.post("/command")
    async def command(req: CommandRequest):
        # a text prompt can resolve to generation/DSP — never on the loop
        return await asyncio.to_thread(service.command, **req.model_dump())

    @app.post("/actions/parse")
    async def parse_action(req: ParseActionRequest):
        return service.parse_action(req.text)

    @app.post("/generate")
    async def generate(req: GenerateRequest, wait: bool = True):
        return await asyncio.to_thread(
            service.generate, req.prompt, duration=req.duration, provider=req.provider,
            model=req.model, target_layer=req.target_layer, tags=req.tags, wait=wait,
        )

    @app.post("/plugin/generate")
    async def plugin_generate(req: PluginGenerateRequest, wait: bool = True):
        # the plug-in owns the audio: store it, never assign a daemon layer
        return await asyncio.to_thread(
            service.generate, req.prompt, duration=req.duration, provider=req.provider,
            model=req.model, tags=req.tags, assign=False, wait=wait,
        )

    @app.get("/stable-audio/modes")
    async def stable_audio_modes():
        return service.stable_audio_modes()

    @app.post("/stable-audio/render")
    async def stable_audio_render(req: StableAudioRenderRequest, wait: bool = True):
        try:
            payload = await asyncio.to_thread(service.stable_audio_render, req, wait=wait)
        except ValueError:
            logger.warning("invalid Stable Audio daemon request", exc_info=True)
            return JSONResponse(
                {"status": "error", "error": "invalid_request", "message": "Stable Audio request is invalid"},
                status_code=400,
            )
        return _ok_or_400(payload)

    @app.post("/plugin/stable-audio/render")
    async def plugin_stable_audio_render(req: StableAudioRenderRequest, wait: bool = True):
        try:
            payload = await asyncio.to_thread(service.stable_audio_render, req, plugin_owned=True, wait=wait)
        except ValueError:
            logger.warning("invalid plug-in Stable Audio request", exc_info=True)
            return JSONResponse(
                {"status": "error", "error": "invalid_request", "message": "Stable Audio request is invalid"},
                status_code=400,
            )
        return _ok_or_400(payload)

    @app.post("/record/start")
    async def record_start(req: RecordStartRequest):
        return await asyncio.to_thread(service.record_start, req.target, req.duration)

    @app.post("/record/stop")
    async def record_stop():
        return await asyncio.to_thread(service.record_stop)

    @app.post("/master-record")
    async def master_record(req: MasterRecordRequest):
        try:
            payload = await asyncio.to_thread(service.master_record, req.action)
        except Exception:
            logger.exception("master recording failed")
            return JSONResponse(
                {"status": "error", "message": "master recording failed"},
                status_code=400,
            )
        return _ok_or_400(payload)

    @app.post("/layer/clear")
    async def clear_layer(req: LayerTargetRequest):
        return await asyncio.to_thread(service.clear_layer, req.target)

    @app.post("/layer/upload")
    async def upload_layer(request: Request, target: int = 1, filename: str = "uploaded.wav"):
        if target < 1 or target > len(service.layers.layers):
            return JSONResponse(
                {"status": "error", "error": "invalid_layer", "message": f"layer {target} not found"},
                status_code=400,
            )
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                return JSONResponse(
                    {"status": "error", "error": "invalid_request", "message": "invalid Content-Length header"},
                    status_code=400,
                )
            if declared_length < 0:
                return JSONResponse(
                    {"status": "error", "error": "invalid_request", "message": "invalid Content-Length header"},
                    status_code=400,
                )
            if declared_length > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    {"status": "error", "error": "file_too_large", "message": "audio upload is larger than 100 MB"},
                    status_code=413,
                )
        try:
            expected = await asyncio.to_thread(service.upload_target, target)
            if Request.body is _DEFAULT_REQUEST_BODY:
                chunks = bytearray()
                async for chunk in request.stream():
                    chunks.extend(chunk)
                    if len(chunks) > MAX_UPLOAD_BYTES:
                        return JSONResponse(
                            {"status": "error", "error": "file_too_large", "message": "audio upload is larger than 100 MB"},
                            status_code=413,
                        )
                data = bytes(chunks)
            else:
                data = await request.body()
                if len(data) > MAX_UPLOAD_BYTES:
                    return JSONResponse(
                        {"status": "error", "error": "file_too_large", "message": "audio upload is larger than 100 MB"},
                        status_code=413,
                    )
            payload = await asyncio.to_thread(service.upload_layer, target=target, filename=filename,
                                              data=data, expected=expected)
        except ValueError:
            logger.warning("daemon audio upload could not be decoded", exc_info=True)
            return JSONResponse(
                {"status": "error", "error": "invalid_audio", "message": "uploaded audio could not be decoded"},
                status_code=400,
            )
        return _ok_or_400(payload)

    @app.post("/layer/export")
    async def export_layer(req: LayerTargetRequest):
        return await asyncio.to_thread(service.export_layer, req.target)

    @app.post("/layer/generate")
    async def generate_from_layer(req: GenerateFromRequest):
        return await asyncio.to_thread(service.generate_from, **req.model_dump())

    @app.post("/layer/loop-region")
    async def loop_region(req: LoopRegionRequest):
        payload = await asyncio.to_thread(service.set_loop_region, **req.model_dump())
        return _ok_or_400(payload)

    @app.post("/layer/loop-fades")
    async def loop_fades(req: LoopFadeRequest):
        payload = await asyncio.to_thread(service.set_loop_fades, **req.model_dump())
        return _ok_or_400(payload)

    @app.post("/layer/inpaint-regions")
    async def inpaint_regions(req: InpaintRegionsRequest):
        payload = await asyncio.to_thread(service.set_inpaint_regions, req.target, req.regions)
        return _ok_or_400(payload)

    @app.post("/layer/playback-reverse")
    async def playback_reverse(req: PlaybackReverseRequest):
        payload = await asyncio.to_thread(service.set_playback_reverse, req.target, req.enabled)
        return _ok_or_400(payload)

    @app.get("/waveform/{target}")
    async def waveform(target: int, points: int = 1024):
        return await asyncio.to_thread(service.waveform, target=target, points=points)

    @app.post("/layer/volume")
    async def set_volume(req: VolumeRequest):
        return _ok_or_400(await asyncio.to_thread(service.set_volume, req.target, req.volume, gesture=req.gesture))

    @app.post("/layer/pan")
    async def set_pan(req: PanRequest):
        return _ok_or_400(await asyncio.to_thread(service.set_pan, req.target, req.pan, gesture=req.gesture))

    @app.get("/sessions")
    async def sessions():
        return await asyncio.to_thread(service.sessions)

    @app.post("/sessions/open")
    async def open_session(req: OpenSessionRequest):
        return _ok_or_400(await asyncio.to_thread(service.open_session, req.name))

    @app.post("/silence")
    async def silence():
        return await asyncio.to_thread(service.command, "kill audio")

    @app.post("/kill", deprecated=True)
    @app.post("/reset")
    async def reset_session():
        return _ok_or_400(await asyncio.to_thread(service.reset))

    @app.post("/undo")
    async def undo():
        return await asyncio.to_thread(service.undo)

    @app.post("/redo")
    async def redo():
        return await asyncio.to_thread(service.redo)

    @app.post("/input-mode")
    async def input_mode(req: InputModeRequest):
        return await asyncio.to_thread(service.set_input_mode, req.mode)

    @app.post("/auto-listen")
    async def auto_listen():
        return await asyncio.to_thread(service.toggle_auto_listen)

    @app.get("/devices")
    async def devices():
        return await asyncio.to_thread(service.devices)

    @app.post("/devices/rescan")
    async def rescan_devices():
        # restarts PortAudio and the stream — never on the loop
        return _ok_or_400(await asyncio.to_thread(service.rescan_devices))

    @app.post("/settings")
    async def settings(req: SettingsRequest):
        # may stop/start the hardware stream — keep it off the loop
        return _ok_or_400(await asyncio.to_thread(
            service.update_settings, fields_set=req.model_fields_set, **req.model_dump(),
        ))

    @app.post("/export")
    async def export(req: ExportRequest):
        if req.sound_id:
            try:
                path = await asyncio.to_thread(service.library.export_sound, req.sound_id, fmt=req.format)
            except FileNotFoundError:
                return JSONResponse(
                    {"status": "error", "error": "not_found", "message": "sound not found"},
                    status_code=404,
                )
            except ValueError:
                return JSONResponse(
                    {"status": "error", "error": "invalid_request", "message": "invalid export request"},
                    status_code=400,
                )
            return {"status": "ok", "path": str(path)}
        return await asyncio.to_thread(service.export_session_mix)

    @app.post("/analyze")
    async def analyze():
        return await asyncio.to_thread(service.analyze)

    @app.get("/library")
    async def library():
        lib = service.library
        return {
            "root": str(lib.root),
            "sessions": str(lib.sessions_dir),
            "sounds": str(lib.sounds_dir),
            "exports": str(lib.exports_dir),
            "sounds_count": await asyncio.to_thread(lib.count_sounds),
        }

    @app.get("/library/sounds")
    async def library_sounds(limit: int = 200, offset: int = 0, q: str = "", favorites: bool = False,
                             before_date: str = "", before_id: str = ""):
        if bool(before_date) != bool(before_id):
            return JSONResponse({"message": "incomplete sound cursor"}, status_code=400)

        def page():
            lib = service.library
            sounds = lib.list_sounds(limit=limit, offset=offset, query=q, favorites=favorites,
                                     before=(before_date, before_id) if before_id else None)
            total = lib.count_sounds(query=q, favorites=favorites)
            return {"sounds": sounds, "total": total, "offset": max(0, offset), "limit": len(sounds),
                    "cursor": True}

        return await asyncio.to_thread(page)

    @app.post("/library/reconcile")
    async def library_reconcile():
        return await asyncio.to_thread(service.library.reconcile)

    @app.get("/library/sounds/{sound_id}")
    async def library_sound(sound_id: str):
        sound = await asyncio.to_thread(service.library.get_sound, sound_id)
        if sound is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return sound

    @app.post("/library/sounds/{sound_id}/favorite")
    async def library_favorite(sound_id: str, req: FavoriteRequest):
        sound = await asyncio.to_thread(service.library.set_favorite, sound_id, req.favorite)
        if sound is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return sound

    @app.post("/library/sounds/{sound_id}/tags")
    async def library_tags(sound_id: str, req: TagsRequest):
        sound = await asyncio.to_thread(service.library.set_tags, sound_id, req.tags)
        if sound is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return sound

    @app.post("/library/sounds/{sound_id}/delete")
    async def library_delete(sound_id: str):
        try:
            deleted = await asyncio.to_thread(service.library.delete_sound, sound_id)
        except (OSError, ValueError) as error:
            return JSONResponse({"status": "error", "message": str(error)}, status_code=409)
        if not deleted:
            return JSONResponse({"status": "error", "error": "not_found", "message": "sound not found"}, status_code=404)
        service.append_log(f"deleted {sound_id} from the library")
        return {"status": "ok", "id": sound_id}

    @app.post("/library/reveal")
    async def library_reveal(req: RevealRequest):
        try:
            path = await asyncio.to_thread(
                service.library.reveal,
                sound_id=req.sound_id,
                path=req.path,
                allowed_roots=(service.config.session_dir,),
            )
        except PermissionError:
            return JSONResponse(
                {"status": "error", "error": "forbidden", "message": "path outside allowed directories"},
                status_code=403,
            )
        except FileNotFoundError:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return {"status": "ok", "path": str(path)}

    frames = SharedFrames(service.state)

    @app.websocket("/ws")
    async def websocket_state(ws: WebSocket):
        if not is_loopback_host(ws.headers.get("host")) or not is_loopback_origin(ws.headers.get("origin")):
            await ws.close(code=4003, reason="forbidden")
            return
        if auth_token:
            query_token = ws.query_params.get("token", "")
            auth_header = ws.headers.get("authorization", "")
            if not _token_matches(query_token, auth_token) and not _bearer_matches(auth_header, auth_token):
                await ws.close(code=4001, reason="unauthorized")
                return

        await ws.accept()

        async def wait_for_disconnect():
            # A quiet socket can otherwise survive until the next heartbeat,
            # keeping the old daemon alive during replacement.
            while True:
                if (await ws.receive())["type"] == "websocket.disconnect":
                    return

        disconnected = asyncio.create_task(wait_for_disconnect())
        gate = FrameGate(meters=ws.query_params.get("meters") == "1")
        try:
            while True:
                frame = gate.select(await frames.latest())
                if frame is not None:
                    await asyncio.wait_for(ws.send_text(frame), timeout=2)
                await asyncio.wait((disconnected,), timeout=1 / 12)
                if disconnected.done():
                    disconnected.result()
                    return
        except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
            return
        finally:
            disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)

    return app


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_process_exit(pid: int) -> None:
    """Block until ``pid`` exits (kqueue on macOS/BSD, polling elsewhere)."""

    import select

    if hasattr(select, "kqueue"):
        kq = select.kqueue()
        try:
            event = select.kevent(
                pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
            kq.control([event], 0, 0)
            kq.control(None, 1, None)
            return
        except ProcessLookupError:
            return
        except OSError:
            logger.debug("kqueue parent watch unavailable; polling", exc_info=True)
        finally:
            kq.close()
    while _process_alive(pid):
        time.sleep(1.0)


def watch_parent_process(pid: int, on_exit) -> threading.Thread:
    """Call ``on_exit`` once ``pid`` is gone, so the daemon never outlives the
    app that launched it (crash, force-quit, or a missed shutdown request)."""

    def _run() -> None:
        _wait_for_process_exit(pid)
        logger.warning("parent process %s exited; shutting down", pid)
        on_exit()

    thread = threading.Thread(target=_run, name="oram-parent-watch", daemon=True)
    thread.start()
    return thread


def run_daemon(
    *,
    host: str = "127.0.0.1",
    port: int | str = "auto",
    mock_audio: bool = False,
    session_dir: Path | None = None,
    auth_token: str | None = None,
    parent_pid: int | None = None,
) -> None:
    """Start the local daemon and publish discovery metadata.

    Order matters: take the single-instance lock before opening the audio
    device, bind the port before publishing it, and remove the discovery file
    on the way out so clients never connect to a stale or foreign port.
    """

    import uvicorn

    if parent_pid is not None and not _process_alive(parent_pid):
        raise SystemExit(f"parent process {parent_pid} is not running")

    load_dotenv()
    config = OramConfig.from_env()
    library = OramLibrary()
    if session_dir is not None:
        config.session_dir = session_dir.expanduser()
    elif config.session_dir == Path("./oram_sessions"):
        config.session_dir = library.sessions_dir

    # --mock-audio is an explicit request; real audio stays the default
    config.mock_audio = mock_audio or config.mock_audio

    try:
        instance_lock = acquire_instance_lock()
    except DaemonAlreadyRunningError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    sock = None
    metadata_path = None
    service = None
    try:
        sock = bind_listening_socket(host, 0 if str(port) == "auto" else int(port))
        selected_port = int(sock.getsockname()[1])
        # None -> generate a per-run token; "" -> auth explicitly disabled
        token = auth_token if auth_token is not None else secrets.token_urlsafe(24)
        service = LocalOramService(config=config, library=library, mock_audio=config.mock_audio)
        app = create_app(service, auth_token=token)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))

        def request_shutdown() -> None:
            server.should_exit = True

        app.state.request_shutdown = request_shutdown
        if parent_pid is not None:
            watch_parent_process(parent_pid, request_shutdown)

        metadata_path = write_daemon_metadata(
            host=host,
            port=selected_port,
            version=package_version(),
            auth_token_configured=bool(token),
            token=token,
            project_path=str(Path.cwd()),
            parent_pid=parent_pid,
        )
        print(f"oram daemon listening on http://{host}:{selected_port}", flush=True)
        print(f"metadata: {metadata_path}", flush=True)
        server.run(sockets=[sock])
    finally:
        if service is not None:
            service.shutdown()
        if metadata_path is not None:
            remove_daemon_metadata(metadata_path)
        if sock is not None:
            sock.close()
        instance_lock.close()
