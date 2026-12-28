"""oram application — main run loop.

oram v2: recorder-first workflow, ElevenLabs gateway, listening routes.
wires together: engine, layers, parser, router, TUI, STT, gateway.
"""

from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import Future

from rich.console import Console
from rich.live import Live

from oram import __version__
from oram.command.keyboard import key_to_action
from oram.command.parser import CommandParser
from oram.command.push_to_talk import PushToTalk
from oram.command.schemas import (
    ForkLayerAction,
    GenerateFromAction,
    ListenAction,
    SetLayerModeAction,
    SetModeAction,
)
from oram.config import OramConfig
from oram.service import OramRuntime
from oram.stt.mock import MockSTTAdapter
from oram.tui.app import OramTUI
from oram.tui.theme import ORAM_THEME


def run(config: OramConfig) -> None:
    """start the oram instrument."""
    from oram.engines.sa3_launcher import stop_sa3_server

    console = Console(theme=ORAM_THEME)

    llm_adapter = None
    if config.llm_backend != "none":
        from oram.agent.llm_adapter import LLMCliAdapter

        llm = LLMCliAdapter(backend=config.llm_backend)
        if llm.is_available:
            llm_adapter = llm
            console.print(f"llm: {llm._cli_tool} available", style="oram.status")

    # the same runtime as the dashboard and the daemon: session, layers,
    # engines, router and undo history
    runtime = OramRuntime(config, mock_audio=config.mock_audio, llm_adapter=llm_adapter)
    for line in runtime.logs:
        console.print(line, style="oram.status")
    session = runtime.session
    engine = runtime.engine

    # STT adapter
    stt = None
    if not config.no_stt:
        if config.stt_backend == "whisper":
            try:
                from oram.stt.whisper_local import WhisperLocalAdapter
                stt = WhisperLocalAdapter()
                console.print("stt: whisper local", style="oram.status")
            except ImportError:
                console.print("stt: whisper not available, use keyboard commands", style="oram.status")
                stt = None
        elif config.stt_backend == "elevenlabs":
            try:
                from oram.stt.elevenlabs import ElevenLabsSTTAdapter
                stt = ElevenLabsSTTAdapter(api_key=config.elevenlabs_api_key)
                if stt.is_available():
                    console.print("stt: elevenlabs scribe", style="oram.status")
                else:
                    console.print("stt: elevenlabs key missing, use keyboard commands", style="oram.status")
                    stt = None
            except Exception as e:
                console.print(f"stt: elevenlabs unavailable ({e}), use keyboard commands", style="oram.status")
                stt = None
        elif config.stt_backend == "mock":
            stt = MockSTTAdapter()

    if runtime.gateway:
        console.print(f"gateway: elevenlabs ({', '.join(runtime.gateway)})", style="oram.status")
    else:
        console.print("gateway: mock", style="oram.status")
    if runtime.available_engines:
        console.print(f"engines: {runtime.engine_summary()}", style="oram.status")
    else:
        console.print("engines: none registered (mock only)", style="oram.status")

    tui = OramTUI(session, runtime.layers, engine, runtime=runtime)

    def on_status(msg: str):
        tui.add_log(msg)
        tui.set_status(msg)

    runtime.on_status = on_status

    # push-to-talk
    ptt = PushToTalk()

    runtime.start()
    if not runtime.mock_audio and not engine.is_running():
        reason = getattr(engine, "reason", "hardware stream did not start")
        console.print(f"audio: unavailable ({reason}); use --mock-audio for test audio", style="oram.status")

    console.print("")
    console.print(f"oram {__version__} — agentic audio looper", style="oram.title")
    stt_label = "off" if config.no_stt else config.stt_backend
    gw_label = "elevenlabs" if runtime.gateway else config.generator_backend
    console.print(
        f"mock: {runtime.mock_audio}  stt: {stt_label}  gateway: {gw_label}  scene: {session.scene}",
        style="oram.mode",
    )
    console.print("")
    console.print(
        "controls: r=record  o=overdub  1-4=select  m=mute  M=solo  x=clear",
        style="oram.status",
    )
    console.print(
        "          l=listen  g=generate  f=fork  k=silence  tab=mode  s=save  e=export  q=quit",
        style="oram.status",
    )
    console.print(
        "          space=push-to-talk  /=type-a-command  i=input-mode  d=layer-mode",
        style="oram.status",
    )
    console.print("")

    # main loop with TUI
    try:
        with Live(tui.render(), console=console, refresh_per_second=config.tui_fps,
                   screen=True, transient=True) as live:
            _input_loop(live, tui, runtime, ptt, stt, config)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.shutdown()
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            stop_sa3_server()
        console.print("\noram stopped.", style="oram.title")


def _submit_daemon(fn, *args, name: str) -> Future:
    """Run ``fn(*args)`` on a daemon thread so process exit never blocks on slow workers."""
    future: Future = Future()

    def _run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=_run, name=name, daemon=True).start()
    return future


class TerminalCommands:
    """One outstanding slow operation, with transport always handled inline."""

    def __init__(self, runtime, log, show_command=None):
        self.runtime = runtime
        self.log = log
        self.pending = None
        self.parser = CommandParser()
        self.transcription = None
        self.show_command = show_command
        self.transport_revision = 0

    def ticket(self):
        return (self.runtime.router.audio_kill_epoch, self.transport_revision, self.runtime.engine)

    def transcribe(self, stt, audio, sample_rate):
        if self.transcription:
            self.log("speech command already pending")
            return
        ticket = self.ticket()

        def interpret():
            text = stt.transcribe(audio, sample_rate)
            if not text or self.ticket() != ticket:
                return "", None
            return text, self.runtime.agent.process_command(text)

        self.transcription = _submit_daemon(interpret, name="oram-speech"), ticket

    def typed(self, text):
        if text.lower() == "jobs":
            jobs = self.runtime.router.jobs.summary()["jobs"]
            for job in jobs:
                self.log(f"{job['job_id']} · {job['state']} · {job['message']}")
            if not jobs:
                self.log("no recent jobs")
            return
        if text.lower().startswith("cancel job "):
            job = self.runtime.router.jobs.cancel(text.split(maxsplit=2)[-1])
            self.log(job["message"] if job else "unknown job")
            return
        action = self.parser.parse(text)
        if action.action == "unknown":
            self.submit(self.runtime.agent.process_command, text)
        else:
            self.route(action, text)

    def route(self, action, raw_text):
        if action.action in {"stop_recording", "kill_audio", "record", "overdub"}:
            self.transport_revision += 1
        if action.action in {"save_session", "open_session", "export_mix", "analyze_mix"}:
            self.submit(lambda text: self.runtime.route(action, raw_text=text), raw_text)
        else:
            self.runtime.route(action, raw_text=raw_text)

    def submit(self, operation, text):
        if self.pending:
            self.log("busy: another command is pending")
            return
        ticket = self.ticket()
        self.pending = _submit_daemon(operation, text, name="oram-command"), ticket, text

    def poll(self):
        if self.transcription and self.transcription[0].done():
            future, ticket = self.transcription
            self.transcription = None
            try:
                text, action = future.result()
                if action and self.ticket() == ticket:
                    if self.show_command:
                        self.show_command(text)
                    self.route(action, text)
            except Exception as exc:
                self.log(f"speech command failed: {exc}")
        if not self.pending or not self.pending[0].done():
            return
        future, ticket, text = self.pending
        self.pending = None
        try:
            result = future.result()
            if hasattr(result, "action") and self.ticket() == ticket:
                self.route(result, text)
        except Exception as exc:
            self.log(f"command failed: {exc}")

    def close(self):
        self.transport_revision += 1
        if self.pending:
            self.pending[0].cancel()
        if self.transcription:
            self.transcription[0].cancel()


def _input_loop(live, tui, runtime: OramRuntime, ptt, stt, config):
    """main input loop — reads keys and routes actions through the runtime."""
    import select
    import termios
    import tty

    router = runtime.router
    session = runtime.session
    commands = TerminalCommands(runtime, tui.add_log, tui.set_current_cmd)

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    poll_timeout = 1.0 / max(1, int(getattr(config, "tui_fps", 15) or 15))

    try:
        tty.setcbreak(fd)

        while not router.quit_requested:
            commands.poll()
            tui.set_ptt(ptt.is_active)
            # update TUI
            live.update(tui.render())

            # check for key input (non-blocking)
            if select.select([sys.stdin], [], [], poll_timeout)[0]:
                key = sys.stdin.read(1)

                if key == " ":
                    if session.input_mode == "audio":
                        # direct audio recording
                        action = key_to_action("r", is_recording=runtime.engine.is_recording)
                        if action is not None:
                            commands.route(action, raw_text="key:space")
                    else:
                        # push-to-talk prompt toggle
                        try:
                            with runtime.mutate_lock:
                                was_active = ptt.is_active
                                result = ptt.toggle(runtime.engine)
                                session.listening = ptt.is_active
                        except RuntimeError as e:
                            tui.set_ptt(False)
                            session.listening = False
                            tui.add_log(str(e))
                            continue
                        if was_active:
                            if result is None:
                                tui.add_log("no command audio captured")
                            elif stt is not None:
                                commands.transcribe(stt, result, runtime.session.sample_rate)
                            else:
                                tui.add_log("stt unavailable: use keyboard commands")
                        else:
                            tui.add_log("listening...")

                elif key == "/":
                    # typed command entry: leave raw mode, read one line,
                    # parse it exactly like a spoken command
                    live.stop()
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    try:
                        text = input("oram> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        text = ""
                    finally:
                        tty.setcbreak(fd)
                        live.start()
                    if text:
                        tui.set_current_cmd(text)
                        commands.typed(text)

                elif key == "l":
                    # v2: listen to selected layer
                    route = config.default_listening_route
                    commands.route(
                        ListenAction(route=route),
                        raw_text=f"key:l (listen {route})",
                    )

                elif key == "g":
                    # v2: generate from selected layer
                    commands.route(
                        GenerateFromAction(
                            route=config.default_listening_route,
                            engine=config.default_engine,
                        ),
                        raw_text="key:g (generate from listening)",
                    )

                elif key == "f":
                    # v2: fork selected layer
                    commands.route(ForkLayerAction(), raw_text="key:f (fork)")

                elif key == "d":
                    # v2: cycle layer mode (recorder → looper → sampler)
                    layer = router.layers.selected_layer
                    modes = ["recorder", "looper", "sampler"]
                    current = layer.layer_mode.value
                    next_mode = modes[(modes.index(current) + 1) % len(modes)]
                    commands.route(
                        SetLayerModeAction(mode=next_mode),
                        raw_text=f"key:d (mode → {next_mode})",
                    )

                elif key == "i":
                    commands.transport_revision += 1
                    runtime.set_input_mode("audio" if session.input_mode == "prompt" else "prompt")

                elif key == "\t":
                    modes = list(type(session.mode))
                    mode_index = modes.index(session.mode)
                    next_mode = modes[(mode_index + 1) % len(modes)]
                    commands.route(SetModeAction(mode=next_mode.value), raw_text="key:tab")

                elif key == "\x03":  # ctrl+c
                    break

                elif key == "\x1b":
                    # drain the rest of an escape sequence (arrow keys etc.)
                    # so its bytes don't fire random single-key actions
                    while select.select([sys.stdin], [], [], 0.005)[0]:
                        sys.stdin.read(1)
                    continue

                else:
                    action = key_to_action(key, is_recording=runtime.engine.is_recording)
                    if action is not None:
                        commands.route(action, raw_text=f"key:{key}")

    finally:
        commands.close()
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
