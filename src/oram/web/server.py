"""oram.web.server — FastAPI + WebSocket server for the ORAM dashboard.

The dashboard is one client of :class:`oram.service.OramRuntime`, the same
runtime the local daemon and the TUI use. This module only adds the browser
concerns: authentication, the static page, the 12 fps state broadcast and
HTTP status codes (errors are 400, failed exports 500).

SECURITY: API keys are loaded from .env via config.py and never
exposed to the frontend. The /api/state endpoint strips all secrets.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.websockets import WebSocketState

from oram import __version__
from oram.audio.importer import MAX_UPLOAD_BYTES
from oram.command.schemas import ForkLayerAction, ListenAction, SetLayerModeAction
from oram.config import OramConfig, load_dotenv
from oram.service import OramRuntime
from oram.service.frames import FrameBatch, FrameGate
from oram.service.job_api import install_jobs
from oram.service.stable_audio import StableAudioRenderRequest
from oram_security.local_http import is_loopback_host

logger = logging.getLogger(__name__)

# ── state ──

_runtime: OramRuntime | None = None
_connections: list[WebSocket] = []
_state_sends: dict[WebSocket, asyncio.Task] = {}
_state_gates: dict[WebSocket, FrameGate] = {}
_STATE_ENGINE_KEYS = (
    "id", "provider", "label", "mode", "capabilities", "max_duration", "supports_streaming", "supports_audio_input",
)
_NOT_READY = {"status": "error", "error": "not initialized", "message": "not initialized"}


def _respond(payload: dict[str, Any], *, error_status: int = 400):
    """Map a runtime result to an HTTP response."""
    if payload.get("status") == "error":
        error = payload.get("error")
        status_code = 409 if error in {"busy", "conflict"} else 403 if error == "forbidden" else error_status
        return JSONResponse(payload, status_code=status_code)
    return payload


def _not_ready() -> JSONResponse:
    return JSONResponse(_NOT_READY, status_code=503)


def _get_state_snapshot() -> dict[str, Any]:
    """Serialise state for the browser. Never includes keys or secrets."""
    runtime = _runtime
    if runtime is None:
        return {"error": "not initialized"}
    payload = runtime.state()
    payload.update(
        selected_layer=runtime.layers.selected,  # the browser counts from 0
        engines=[{key: engine[key] for key in _STATE_ENGINE_KEYS} for engine in runtime.engines(available_only=True)],
        stable_audio_service_url=runtime.config.stable_audio_service_url,
        log=list(runtime.logs[-16:]),
        log_events=runtime.log_events[-16:],
    )
    return payload


async def _broadcast_state():
    """broadcast state to all connected websocket clients."""
    ready = [ws for ws in _connections if ws not in _state_sends]
    if not ready:
        return
    batch = FrameBatch(await asyncio.to_thread(_get_state_snapshot))

    async def send(ws, data):
        try:
            await asyncio.wait_for(ws.send_text(data), timeout=2)
        except Exception:
            if ws in _connections:
                _connections.remove(ws)
            try:
                await ws.close()
            except RuntimeError:
                pass
        finally:
            _state_sends.pop(ws, None)

    for ws in ready:
        if ws not in _connections or ws in _state_sends:
            continue
        data = _state_gates.setdefault(ws, FrameGate()).select(batch)
        if data is not None:
            _state_sends[ws] = asyncio.create_task(send(ws, data))


async def _state_broadcast_loop():
    """continuously broadcast state at ~12 fps."""
    while True:
        await _broadcast_state()
        await asyncio.sleep(1 / 12)


# ── lifecycle ──

def _create_runtime(config: OramConfig) -> OramRuntime:
    """Build the dashboard runtime.

    Uses real hardware unless mock mode was explicitly requested
    (``oram dashboard --mock-audio``). If real audio cannot be created the
    dashboard stays up with a silent unavailable engine rather than
    switching to procedural mock audio.
    """
    llm_adapter = None
    if config.llm_backend != "none":
        from oram.agent.llm_adapter import LLMCliAdapter

        llm = LLMCliAdapter(backend=config.llm_backend)
        if llm.is_available:
            llm_adapter = llm
    runtime = OramRuntime(
        config,
        mock_audio=bool(getattr(app.state, "mock_audio", False) or config.mock_audio),
        llm_adapter=llm_adapter,
    )
    runtime.append_log(f"gateway: {'elevenlabs (' + ', '.join(runtime.gateway) + ')' if runtime.gateway else 'mock'}")
    if runtime.available_engines:
        runtime.append_log(f"engines: {runtime.engine_summary()}")
    else:
        runtime.append_log("engines: none registered (mock only)")
    if llm_adapter is not None:
        runtime.append_log(f"llm: {llm_adapter._cli_tool} available")
    return runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    """start the ORAM runtime on startup, stop it on shutdown."""
    global _runtime, _DASHBOARD_TOKEN

    from oram.engines.sa3_launcher import stop_sa3_server

    load_dotenv()
    config = OramConfig.from_env()
    _DASHBOARD_TOKEN = config.dashboard_token
    _runtime = _create_runtime(config)
    _runtime.start()
    _runtime.append_log(f"oram {__version__} ready — record to begin")

    task = asyncio.create_task(_state_broadcast_loop())

    yield

    task.cancel()
    _runtime.shutdown()
    stop_sa3_server()


# ── security ──

_DASHBOARD_TOKEN = os.environ.get("ORAM_DASHBOARD_TOKEN", "")
_ALLOWED_ORIGINS = {"localhost", "127.0.0.1", "::1"}


def _get_dashboard_token() -> str:
    """return the currently configured dashboard token."""
    if _runtime is not None and _runtime.config.dashboard_token:
        return _runtime.config.dashboard_token
    return _DASHBOARD_TOKEN or os.environ.get("ORAM_DASHBOARD_TOKEN", "")


_SESSION_KEY = secrets.token_bytes(32)


def _session_signature(token: str, expires: str) -> str:
    return hmac.new(_SESSION_KEY, f"{expires}:{token}".encode(), hashlib.sha256).hexdigest()


def _authenticated(request, token: str) -> bool:
    auth = request.headers.get("authorization", "")
    if hmac.compare_digest(auth.encode(), f"Bearer {token}".encode()):
        return True
    expires, _, signature = request.cookies.get("oram_session", "").partition(".")
    return (
        expires.isascii() and expires.isdigit() and len(expires) <= 12
        and time.time() < int(expires)
        and hmac.compare_digest(signature.encode(), _session_signature(token, expires).encode())
    )


def _host_allowed(host_header: str | None) -> bool:
    """Loopback-only dashboards accept only loopback Host headers.

    This blocks DNS rebinding: a page on attacker.example that re-resolves to
    127.0.0.1 still sends ``Host: attacker.example``. LAN mode (which always
    requires ORAM_DASHBOARD_TOKEN) accepts any host name.
    """
    if getattr(app.state, "allow_lan", False):
        return True
    return is_loopback_host(host_header)


_SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; "
        "connect-src 'self' ws: wss:; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    ),
}


class TokenAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if not _host_allowed(request.headers.get("host")):
            response = JSONResponse({"error": "forbidden host"}, status_code=403)
        else:
            token = _get_dashboard_token()
            origin = request.headers.get("origin")
            if token and request.url.path.startswith("/api/") and not _authenticated(request, token):
                response = JSONResponse({"error": "unauthorized"}, status_code=401)
            elif (origin and request.url.path.startswith("/api/")
                    and request.method not in {"GET", "HEAD", "OPTIONS"}
                    and origin.rstrip("/") != str(request.base_url).rstrip("/")):
                response = JSONResponse({"error": "origin mismatch"}, status_code=403)
            else:
                response = await call_next(request)
        for header, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        return response


def _is_origin_allowed(origin: str | None, authority: str = "") -> bool:
    """check if a WebSocket origin is allowed."""
    if not origin:
        return True  # same-origin requests may omit origin
    try:
        parsed = urlparse(origin)
        host = parsed.hostname or ""
        if getattr(app.state, "allow_lan", False) and _get_dashboard_token():
            return parsed.scheme in {"http", "https"} and parsed.netloc == authority
        return host in _ALLOWED_ORIGINS
    except Exception:
        return False


# ── app ──

app = FastAPI(title=f"ORAM {__version__} Dashboard", lifespan=lifespan)
install_jobs(app, lambda: _runtime, "/api")
app.add_middleware(TokenAuthMiddleware)

STATIC_DIR = Path(__file__).parent / "static"

# mount static files for css/js
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    token = _get_dashboard_token()
    if token:
        supplied = request.query_params.get("token")
        if supplied is not None and hmac.compare_digest(supplied.encode(), token.encode()):
            expires = str(int(time.time()) + 8 * 3600)
            response = RedirectResponse("/", status_code=303, headers={"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
            response.set_cookie("oram_session", f"{expires}.{_session_signature(token, expires)}",
                                max_age=8 * 3600, httponly=True, secure=request.url.scheme == "https", samesite="strict")
            return response
        if not _authenticated(request, token):
            return HTMLResponse("Open the dashboard with your configured access token.", status_code=401)
    html = (STATIC_DIR / "index.html").read_text()
    for name in ("style.css", "app.js"):
        revision = (STATIC_DIR / name).stat().st_mtime_ns
        html = html.replace(f'{name}"', f'{name}?v={revision}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


# ── commands and history ──


class CommandRequest(BaseModel):
    provider: str = ""
    model: str = "auto"
    text: str


@app.post("/api/command")
async def send_command(req: CommandRequest):
    """send a text command to the engine."""
    if _runtime is None:
        return _not_ready()
    # a prompt may resolve to DSP or generation: keep it off the event loop
    # so the state broadcast keeps running
    return await asyncio.to_thread(_runtime.command, **req.model_dump())


@app.get("/api/state")
async def get_state():
    """get the current state snapshot. no secrets included."""
    return await asyncio.to_thread(_get_state_snapshot)


@app.post("/api/undo")
async def undo_last_action():
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.undo)


@app.post("/api/redo")
async def redo_last_action():
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.redo)


class OpenSessionRequest(BaseModel):
    name: str = Field("latest", min_length=1, max_length=128)


@app.get("/api/sessions")
async def list_saved_sessions():
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.sessions)


@app.post("/api/sessions/open")
async def open_saved_session(req: OpenSessionRequest):
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.open_session, req.name))


# ── engine discovery ──

@app.get("/api/engines")
async def list_engines():
    """list all registered engines and their capabilities."""
    if _runtime is None:
        return {"engines": [], "capabilities": [], "providers": []}
    engines = _runtime.engines()
    providers: dict[str, dict[str, Any]] = {}
    capabilities: set[str] = set()
    for engine in engines:
        if not engine["available"]:
            continue
        entry = providers.setdefault(engine["provider"], {"engine_count": 0, "capabilities": set()})
        entry["engine_count"] += 1
        entry["capabilities"].update(engine["capabilities"])
        capabilities.update(engine["capabilities"])
    return {
        "engines": engines,
        "capabilities": sorted(capabilities),
        "providers": [
            {"name": name, "engine_count": info["engine_count"], "capabilities": sorted(info["capabilities"])}
            for name, info in providers.items()
        ],
        "total": len(engines),
        "available": sum(1 for engine in engines if engine["available"]),
    }


@app.get("/api/engines/health")
async def engine_health():
    """engine availability, latency, reliability and recent routing decisions."""
    engine_router = _runtime.engine_router if _runtime is not None else None
    if engine_router is None:
        return {"health": {}, "history": [], "message": "engine router not initialized"}
    health = {
        engine_id: {
            "available": status.available,
            "last_latency_ms": round(status.last_latency_ms, 1),
            "error_count": status.error_count,
            "success_count": status.success_count,
            "reliability": round(status.reliability, 3),
        }
        for engine_id, status in engine_router.get_health().items()
    }
    history = [
        {
            "engine_id": decision.engine_id,
            "provider": decision.provider,
            "reason": decision.reason,
            "confidence": round(decision.confidence, 2),
            "intent": decision.intent,
            "alternatives": decision.alternatives[:3],
        }
        for decision in engine_router.get_history(limit=20)
    ]
    return {"health": health, "history": history, "registry_summary": _runtime.engine_summary()}


# ── listening and generation ──

class ListenRequest(BaseModel):
    provider: str = ""
    target: int | str = "selected"
    route: str = "hybrid"


class SoundRequest(BaseModel):
    prompt: str = Field(min_length=1)
    duration: float = 8.0
    provider: str = "auto"
    model: str = "auto"


class GenerateRequest(BaseModel):
    provider: str = ""
    target: int | str = "selected"
    route: str = "hybrid"
    engine: str = "auto"
    duration: float | None = None


class LayerTargetRequest(BaseModel):
    target: int | str = "selected"


class SetModeRequest(BaseModel):
    target: int | str = "selected"
    mode: str  # recorder / looper / sampler


async def _route(action, raw_text: str) -> dict[str, Any]:
    message = await asyncio.to_thread(_runtime.route, action, raw_text)
    return message.payload()


@app.post("/api/listen")
async def listen_to_layer(req: ListenRequest):
    if _runtime is None:
        return _not_ready()
    return await _route(ListenAction(**req.model_dump()), f"api:listen {req.route}")


@app.post("/api/generate/text")
async def generate_sound(req: SoundRequest, wait: bool = True):
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.generate, **req.model_dump(), require_layer=True, wait=wait))


@app.post("/api/generate")
async def generate_from_layer(req: GenerateRequest):
    """listen + compile + generate from a layer."""
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.generate_from, **req.model_dump())


@app.get("/api/stable-audio/modes")
async def stable_audio_modes():
    return _runtime.stable_audio_modes() if _runtime else _not_ready()


@app.post("/api/stable-audio/render")
async def stable_audio_render(req: StableAudioRenderRequest, wait: bool = True):
    """render Stable Audio 3 local/API modes from the dashboard."""
    if _runtime is None:
        return _not_ready()
    try:
        # the dashboard has no library browser: refuse up front rather
        # than render a clip the user would never see
        payload = await asyncio.to_thread(_runtime.stable_audio_render, req, require_layer=True, wait=wait)
    except ValueError:
        logger.warning("invalid Stable Audio dashboard request", exc_info=True)
        return JSONResponse(
            {"status": "error", "error": "invalid_request", "message": "Stable Audio request is invalid"},
            status_code=400,
        )
    return _respond(payload)


@app.post("/api/fork")
async def fork_layer(req: LayerTargetRequest):
    """fork a layer into an empty slot."""
    if _runtime is None:
        return _not_ready()
    return await _route(ForkLayerAction(target=req.target), "fork layer")


@app.post("/api/set-layer-mode")
async def set_layer_mode(req: SetModeRequest):
    if _runtime is None:
        return _not_ready()
    return await _route(SetLayerModeAction(target=req.target, mode=req.mode), f"layer mode {req.mode}")


# ── layers ──

@app.post("/api/upload-layer")
async def upload_layer(request: Request, target: int = 1, filename: str = "uploaded.wav"):
    """Import a user audio file directly into a layer."""
    if _runtime is None:
        return _not_ready()
    if target < 1 or target > len(_runtime.layers.layers):
        return JSONResponse(
            {"status": "error", "error": "invalid_layer", "message": f"layer {target} not found"},
            status_code=400,
        )
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            {"status": "error", "error": "file_too_large", "message": "audio upload is larger than 100 MB"},
            status_code=413,
        )
    runtime = _runtime
    expected = await asyncio.to_thread(runtime.upload_target, target)
    data = await request.body()
    try:
        payload = await asyncio.to_thread(runtime.upload_layer, target=target, filename=filename,
                                          data=data, expected=expected)
        return _respond(payload)
    except ValueError:
        logger.warning("dashboard audio upload could not be decoded", exc_info=True)
        return JSONResponse(
            {"status": "error", "error": "invalid_audio", "message": "uploaded audio could not be decoded"},
            status_code=400,
        )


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


@app.post("/api/loop-region")
async def set_loop_region(req: LoopRegionRequest):
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.set_loop_region, **req.model_dump()))


@app.post("/api/loop-fades")
async def set_loop_fades(req: LoopFadeRequest):
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.set_loop_fades, **req.model_dump()))


@app.post("/api/inpaint-regions")
async def set_inpaint_regions(req: InpaintRegionsRequest):
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.set_inpaint_regions, req.target, req.regions))


@app.post("/api/playback-reverse")
async def set_playback_reverse(req: PlaybackReverseRequest):
    """toggle non-destructive reverse playback for a layer."""
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.set_playback_reverse, req.target, req.enabled))


@app.post("/api/clear-layer")
async def clear_layer(req: LayerTargetRequest):
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.clear_layer, req.target)


@app.post("/api/export-layer")
async def export_layer(req: LayerTargetRequest):
    """export/bounce a single layer as an audio file."""
    if _runtime is None:
        return _not_ready()
    payload = await asyncio.to_thread(_runtime.export_layer, req.target)
    return _respond(payload, error_status=500 if payload.get("error") == "export_failed" else 400)


# ── HD waveform ──

class WaveformRequest(BaseModel):
    target: int = Field(ge=1, le=16)
    points: int = Field(default=1024, ge=64, le=2048)


@app.get("/api/waveform/{target}")
async def get_waveform(target: int, points: int = 1024):
    """Get HD waveform peaks for API clients using the original GET route."""
    if _runtime is None:
        return {"error": "not initialized"}
    return await asyncio.to_thread(_runtime.waveform, target, points)


@app.post("/api/waveform")
async def post_waveform(req: WaveformRequest):
    """Get HD waveform peaks without composing a browser-controlled URL."""
    if _runtime is None:
        return {"error": "not initialized"}
    return await asyncio.to_thread(_runtime.waveform, req.target, req.points)


# ── websocket ──

def _handle_ws_fast_message(msg: dict[str, Any]) -> bool:
    """Handle real-time WS frames inline without queueing behind slow commands."""
    runtime = _runtime
    if runtime is None:
        return False
    kind = msg.get("type")
    if kind == "fader" and msg.get("param") in ("volume", "pan"):
        # live mixer moves: applied directly, no reply, one undo step per drag
        target = msg.get("layer")
        if not isinstance(target, int) or isinstance(target, bool):
            return True
        setter = runtime.set_volume if msg["param"] == "volume" else runtime.set_pan
        setter(target, msg.get("value"), gesture=msg.get("gesture"))
        return True
    if kind == "set_input_mode" and msg.get("mode") in ("prompt", "audio"):
        runtime.set_input_mode(msg["mode"])
        return True
    return False


async def _handle_ws_message(ws: WebSocket, msg: dict[str, Any]) -> None:
    if _handle_ws_fast_message(msg):
        return
    runtime = _runtime
    if runtime is None:
        return
    kind = msg.get("type")
    if kind == "command" and msg.get("text"):
        result = await asyncio.to_thread(
            runtime.command, str(msg["text"]), str(msg.get("provider", "")), str(msg.get("model", "auto")),
        )
        await ws.send_text(json.dumps({"type": "command_result", **result}))
    elif kind == "listen":
        action = ListenAction(
            target=msg.get("target", "selected"), route=msg.get("route", "hybrid"), provider=str(msg.get("provider", "")),
        )
        message = await asyncio.to_thread(runtime.route, action, "ws:listen")
        await ws.send_text(json.dumps({"type": "listen_result", **message.payload()}))
    elif kind == "generate":
        result = await asyncio.to_thread(
            runtime.generate_from,
            target=msg.get("target", "selected"),
            route=msg.get("route", "hybrid"),
            engine=msg.get("engine", "auto"),
            provider=str(msg.get("provider", "")),
        )
        await ws.send_text(json.dumps({"type": "generate_result", **result}))


_WS_RESULT_TYPES = {
    "command": "command_result",
    "listen": "listen_result",
    "generate": "generate_result",
}


def _ws_is_connected(ws: WebSocket) -> bool:
    return (
        ws.client_state == WebSocketState.CONNECTED
        and ws.application_state == WebSocketState.CONNECTED
    )


async def _send_ws_error(ws: WebSocket, msg: dict[str, Any], *, error: str, message: str) -> bool:
    """Send a structured error frame if the socket is still open. Returns False if disconnected."""
    if not _ws_is_connected(ws):
        return False
    kind = msg.get("type") if isinstance(msg, dict) else None
    reply_type = _WS_RESULT_TYPES.get(kind, "error")
    try:
        await ws.send_text(json.dumps({
            "type": reply_type,
            "status": "error",
            "error": error,
            "message": message,
        }))
        return True
    except (RuntimeError, WebSocketDisconnect):
        return False


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """bidirectional websocket for state + commands."""
    origin = ws.headers.get("origin")
    if not _host_allowed(ws.headers.get("host")) or not _is_origin_allowed(origin, ws.headers.get("host", "")):
        await ws.close(code=4003, reason="origin not allowed")
        return
    dashboard_token = _get_dashboard_token()
    if dashboard_token:
        token = ws.query_params.get("token", "")
        if not _authenticated(ws, dashboard_token) and not hmac.compare_digest(token.encode(), dashboard_token.encode()):
            await ws.close(code=4001, reason="unauthorized")
            return
    await ws.accept()
    gate = FrameGate(meters=ws.query_params.get("meters") == "1")
    try:
        first = gate.select(FrameBatch(await asyncio.to_thread(_get_state_snapshot)))
        await asyncio.wait_for(ws.send_text(first), timeout=2)
    except (RuntimeError, WebSocketDisconnect, asyncio.TimeoutError):
        return
    _state_gates[ws] = gate
    _connections.append(ws)

    # Slow commands run in order on a per-socket worker task so live fader
    # frames received on the same socket never stall behind them.
    slow_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def _slow_worker() -> None:
        while True:
            queued = await slow_queue.get()
            try:
                await _handle_ws_message(ws, queued)
            except asyncio.CancelledError:
                raise
            except WebSocketDisconnect:
                return
            except RuntimeError:
                if not _ws_is_connected(ws):
                    return
                logger.exception("websocket command runtime error")
                if not await _send_ws_error(
                    ws, queued, error="internal_error", message="websocket command failed",
                ):
                    return
            except (ValueError, KeyError, TypeError):
                logger.warning("invalid websocket message payload", exc_info=True)
                if not await _send_ws_error(
                    ws, queued, error="invalid_request", message="invalid websocket request",
                ):
                    return
            except Exception:
                logger.exception("websocket command worker error")
                if not await _send_ws_error(
                    ws, queued, error="internal_error", message="websocket command failed",
                ):
                    return
            finally:
                slow_queue.task_done()

    worker_task = asyncio.create_task(_slow_worker())

    try:
        while True:
            data = await ws.receive_text()
            try:
                msg = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict):
                try:
                    handled = _handle_ws_fast_message(msg)
                except (ValueError, KeyError, TypeError):
                    logger.warning("invalid fast websocket message payload", exc_info=True)
                    handled = True
                if not handled:
                    await slow_queue.put(msg)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            worker_task.cancel()
            try:
                await worker_task
            except (asyncio.CancelledError, WebSocketDisconnect):
                pass
            except Exception:
                logger.exception("websocket worker terminated unexpectedly")
        finally:
            _state_gates.pop(ws, None)
            pending = _state_sends.pop(ws, None)
            if pending:
                pending.cancel()
            if ws in _connections:
                _connections.remove(ws)


# ── recording ──


class RecordRequest(BaseModel):
    target: int | str = "selected"
    duration: float | None = None


@app.post("/api/record")
async def start_recording(req: RecordRequest):
    """start recording from the input into a layer.

    Timed completion can trigger local Auto Listen. Manual Stop never does.
    """
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.record_start, req.target, req.duration))


@app.post("/api/stop")
async def stop_recording():
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.record_stop)


@app.post("/api/silence")
async def silence():
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.command, "kill audio")


@app.post("/api/kill", deprecated=True)
@app.post("/api/reset")
async def reset_session():
    """Reset the session. The old kill path remains for existing clients."""
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.reset))


@app.post("/api/auto-listen")
async def toggle_auto_listen():
    """toggle auto-listen mode (record → listen → generate)."""
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.toggle_auto_listen)


# ── master record/export ──


class MasterRecordRequest(BaseModel):
    action: str = Field(pattern="^(start|stop)$")


@app.post("/api/master-record")
async def master_record(req: MasterRecordRequest):
    """start/stop recording the master output."""
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.master_record, req.action))


@app.post("/api/export-master")
async def export_master():
    """export the master mix (all active layers) as a WAV file."""
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.export_mix), error_status=500)


# ── audio devices & settings ──

@app.get("/api/devices")
async def list_devices():
    if _runtime is None:
        return _not_ready()
    return await asyncio.to_thread(_runtime.devices)


@app.post("/api/devices/rescan")
async def rescan_devices():
    if _runtime is None:
        return _not_ready()
    return _respond(await asyncio.to_thread(_runtime.rescan_devices), error_status=409)


class SettingsRequest(BaseModel):
    input_device: int | None = None
    output_device: int | None = None
    sample_rate: int | None = None
    block_size: int | None = None
    bit_depth: int | None = None
    rec_format: str | None = None


@app.post("/api/settings")
async def update_settings(req: SettingsRequest):
    """update audio settings; device or rate changes restart the audio engine."""
    if _runtime is None:
        return _not_ready()
    payload = await asyncio.to_thread(
        _runtime.update_settings, fields_set=req.model_fields_set, **req.model_dump(),
    )
    return _respond(payload)


def run_server(
    host: str = "127.0.0.1",
    port: int = 3333,
    allow_lan: bool = False,
    mock_audio: bool = False,
):
    """run the dashboard server."""
    import ipaddress

    import uvicorn

    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    app.state.allow_lan = allow_lan or not loopback
    if app.state.allow_lan and not _get_dashboard_token():
        raise ValueError("LAN dashboard binding requires ORAM_DASHBOARD_TOKEN")
    app.state.mock_audio = mock_audio
    uvicorn.run(app, host=host, port=port, log_level="warning")
