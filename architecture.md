# oram — architecture

## module responsibilities

```
oram/
  __main__.py       CLI: run, dashboard, daemon, export, doctor, credentials, lineage
  app.py            terminal instrument (TUI) loop
  config.py         configuration from environment / .env / CLI, validated
  types.py          Layer, OramSession, Mode, LooperParams, CommandLogEntry

  service/          the runtime every surface shares
    runtime.py      OramRuntime: session, layers, engines, router, undo, devices
    history.py      SessionHistory: bounded undo/redo of layer snapshots
    stable_audio.py Stable Audio request models and engine selection
    frames.py       change-only state frames with a heartbeat

  audio/
    realtime.py     sounddevice engine: callback, recording, overdub, meters
    engine.py       mock and unavailable engines
    mixer.py        per-block mixing: varispeed, loop regions, mute/solo/pan, limiter
    layer.py        LayerManager: layer state, buffer swaps, overdub, fork
    playback.py     band-limited copies for playback above 1x
    resample.py     polyphase resampling to the session rate
    importer.py     decoding uploaded or generated audio into a layer
    export.py       mix and stem WAV export
    master_recorder.py  streaming master-bus capture
    device.py       device listing

  dsp/              offline effects, one module each (filter, reverb, delay,
                    pitch, speed, stretch, granular, …) plus safety checks

  command/
    grammar.py      deterministic text → action rules
    parser.py       rule parser chain
    schemas.py      pydantic discriminated union of every action
    router.py       ActionRouter: executes actions against layers and engines
    keyboard.py     TUI key → action map
    push_to_talk.py push-to-talk command capture

  agent/
    controller.py   rule parser first, optional LLM CLI fallback
    llm_adapter.py  codex / opencode CLI backends
    rules.py        rule definitions

  ears/             listening: analyzer, four listening routes, musical
                    features, mix context, listen-to-generate prompt compiler,
                    markdown reports

  engines/
    registry.py     available generation engines from config and keys
    router.py       intent → engine choice, health, never crosses an explicit choice
    stable_audio.py Stable Audio 3 local, Stability and fal adapters
    elevenlabs.py   ElevenLabs adapters
    local_runner.py procedural mock and local sidecar engines
    sa3_launcher.py starts the local Stable Audio 3 server on demand

  gateway/          ElevenLabs HTTP gateway (sfx, music, voice, scribe) and usage
  stt/              speech-to-text: whisper (local), ElevenLabs, mock
  summon/           procedural mock generator
  archive/          session folders: save, open, refresh, lineage, command log
  tui/              rich live display, meters, text waveforms
  web/              optional FastAPI dashboard over OramRuntime, static UI

oram_daemon/        localhost API for the macOS app and plug-ins (LocalOramService)
oram_library/       ORAM Library: generated sounds on disk plus a SQLite index
oram_security/      credentials (Keychain), redaction, network allowlist, loopback checks
oram_sa3_server/    local Stable Audio 3 HTTP server (wraps the stable-audio-3 checkout)
```

## threading model

the critical architecture rule: never run AI, STT, file export, network calls,
or heavy DSP inside the realtime audio callback.

Every surface (TUI, dashboard, daemon) drives one `OramRuntime`, which routes
validated actions through `ActionRouter`. The servers run slow work (effects,
generation, analysis, file I/O, device changes) in worker threads, never on
their event loop. Undo steps are taken by the runtime around each action that
changes something (see docs/architecture/local-engine-boundary.md).

```
keyboard / dashboard / push-to-talk
             |
             v
        STT / parser / agent
             |
             v
        validated action
             |
             v
        ActionRouter
             |
             +--> cheap state changes
             +--> DSP / generation / archive workers
             |
             v
        realtime callback reads layer state
```

### realtime callback (audio thread)

the callback runs on the audio thread managed by sounddevice. it must only do
bounded, predictable work:

- read input blocks from device
- write output blocks to device
- copy from ring buffers
- apply cheap mixer operations (volume, pan, mute, sum)
- update atomic/simple state (playhead positions)

### router / control path

handles:

- layer selection, mute, solo, clear
- triggering offline DSP (on a worker)
- starting/stopping recording
- buffer swaps after offline processing completes

### worker threads / async

all slow work runs outside the callback:

- STT transcription
- LLM fallback parsing
- DSP transformations (reverse, pitch, granular, etc.)
- sound generation (mock or API)
- file export (WAV writing)
- session archiving
- listening analysis

when a worker completes, it publishes a status message and swaps the completed
buffer into the target layer outside the realtime callback.

## data flow

```
mic input --> [callback] --> recording buffer (pending)
                         --> mixer output --> speakers

recording stop --> trim to the take --> assign to layer

voice command --> [engine PTT capture] --> STT --> text
text --> parser --> validated action --> ActionRouter
ActionRouter --> engine state / DSP worker

DSP worker --> new buffer --> atomic swap into layer

export command --> WAV writer (worker) --> session folder
```

## state ownership

- `OramSession` owns all `Layer` instances and the mode/selection state
- layers own their audio buffers (numpy float32 arrays)
- the mixer reads layer state but does not own it
- validated actions are the only way UI/STT/LLM input mutates audio state
- no shared mutable state without explicit synchronization
