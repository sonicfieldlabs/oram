# Local Engine Boundary

ORAM's Python engine remains the source of truth. The macOS app, dashboard, and
DAW plug-ins speak to a local service boundary instead of mutating shared audio
state directly.

## Existing Engine Responsibilities

- `oram.config`: environment and CLI configuration.
- `oram.service`: the one runtime behind every surface. `OramRuntime` owns the
  session, layers, engines, router and undo history, and implements every
  operation the surfaces offer (commands, record, clear, import, export, loop
  regions, fades, inpaint regions, reverse, settings, generation, Stable Audio
  renders, waveforms). `SessionHistory` is the only undo system.
- `oram.app`: terminal key loop and display on top of `OramRuntime`.
- `oram.command.parser`: deterministic command grammar and optional LLM fallback.
- `oram.command.router`: validated action dispatch, worker thread launch, and
  session mutation.
- `oram.audio`: realtime/mock engine, layer manager, mixer, master recorder, export.
- `oram.engines`: provider registry, routing, adapters, and local mock engine.
- `oram.archive`: session archive, command log, waveform text, listening report.
- `oram.web`: optional dashboard; browser auth, state broadcast and HTTP
  status codes on top of `OramRuntime`.
- `oram_daemon`: localhost API for the app and plug-ins; `LocalOramService`
  extends `OramRuntime` with credentials, provider discovery and plug-in
  generation.

## Undo History

One `SessionHistory` per session, shared by the dashboard, daemon and TUI
(48 steps, 512 MB). A step is recorded only before a change that applies:
edits, effects, clears, imports, loop and fade changes, mutes, recordings and
generated audio landing on a layer. Reads, listening, exports, selection,
input mode and auto-listen are not undo steps, and a refused command records
nothing. A recording's step is taken when the take starts, so takes that stop
on their own are undoable. Layer buffers are read-only arrays that are
replaced rather than written, so a step keeps references instead of copies,
and the byte cap counts each array once. Typing or saying "undo"/"redo" uses
the same history; "undo effect" still removes only the last effect on the
selected layer.

Fader moves (`set_volume`/`set_pan` from the app's strips, the dashboard's
`{"type": "fader"}` WebSocket message or `POST /layer/volume` and
`/layer/pan`) are applied directly, bypassing the router and its command log.
Moves of the same control on the same layer that arrive within 1.5 s of each
other fold into one step, so one undo reverts a whole drag. A pause, another
control, or an undo starts a new step.

Opening a saved session (`open session NAME`, `open last session`,
`POST /sessions/open`) reads and checks every stem before touching a layer,
resamples stems saved at another rate, and is one undoable step. The next
save writes a new session folder, so neither the opened archive nor the
session saved before it is overwritten.

## Daemon Boundary

The daemon exposes a localhost HTTP API that translates app or plug-in requests
into the same structured actions used by the terminal instrument.

Required routes:

```text
GET  /health
GET  /state
GET  /library
GET  /providers
GET  /credentials/status
POST /command
POST /generate
POST /record/start
POST /record/stop
POST /export
POST /analyze
POST /credentials/test
```

The library routes extend that surface:

```text
GET  /library/sounds?limit=&offset=&q=&favorites=
GET  /library/sounds/{id}
POST /library/sounds/{id}/favorite
POST /library/sounds/{id}/tags
POST /library/sounds/{id}/delete
POST /library/reveal
```

`/library/sounds` returns one page, newest first, as
`{sounds, total, offset, limit}` (at most 500 per page); `q` searches prompts,
tags, providers and models. The library database stores paths relative to the
library folder, so a moved or synced library keeps working; older absolute
paths are rewritten when the library opens. Delete removes the row and the
sound's folder, and never deletes anything outside `Sounds/`.

Mixer, sessions and devices:

```text
POST /layer/volume        {target, volume}   0–2
POST /layer/pan           {target, pan}      -1–1
GET  /sessions                               saved archives, newest first
POST /sessions/open       {name}             name or "latest"
POST /devices/rescan                         re-read audio hardware
```

Action routes answer `{status, message}`; a refusal is `status: "error"` with a
400 (409 for a rescan refused while recording, on the dashboard).

Plug-in clients that own their own realtime audio state use a non-mutating
subset:

```text
POST /actions/parse
POST /plugin/generate
GET  /stable-audio/modes
POST /stable-audio/render
POST /plugin/stable-audio/render
```

`/actions/parse` returns structured ORAM actions without routing them through
the daemon's `ActionRouter`. `/plugin/generate` writes generated audio to the
ORAM Library without assigning it to daemon layers.

`/stable-audio/render` exposes SA3-specific Generate, Morph, Continue, Inpaint,
Latent, and LoRA Mixer requests. `/plugin/stable-audio/render` uses the same
payload but never mutates daemon layers, so DAW, Max, and standalone clients can
load the returned WAV into their own timeline or buffer model.

## State Rules

- `/state` is safe for UI refresh and must not expose credentials.
- `/ws` (daemon and dashboard) sends a state frame only when the state changed,
  plus one at least every 10 s as a heartbeat. Clients should not treat a quiet
  socket as stale until well after that.
- Engine availability is checked by a background thread every 15 s, never
  while serving a request (the local Stable Audio check reaches a local
  server). `/state`, `/providers` and the engine listings read the last
  result; changing provider keys re-checks at once.
- Audio devices are remembered by name. PortAudio indices shift when hardware
  is plugged in or out, so the engine is rebuilt from the names; a missing
  device falls back to the system default until it returns.
  `POST /devices/rescan` restarts PortAudio to see the change (refused while
  recording; repeats within 2 s are ignored). The macOS app calls it when
  CoreAudio reports a device change.
- `/credentials/status` reports configured state and last test status only.
- Every generated sound is written to the ORAM Library (text prompts,
  listen-and-generate and Stable Audio renders, on every surface), then
  optionally assigned to an engine layer. When every layer is full the app
  and daemon keep the sound in the library and say so; the dashboard, which
  has no library browser, refuses a Stable Audio render before it starts.
- Slow work runs outside the realtime audio callback.
- Stable Audio local/API rendering runs through provider adapters or a local
  sidecar service, never inside plugin DSP/audio callbacks.

## Daemon Metadata

`oram daemon` writes:

```text
~/Library/Application Support/ORAM/oram-daemon.json
```

Fields:

- `pid`
- `parent_pid` (the app's PID when the app launched the daemon)
- `host`
- `port`
- `started_at`
- `version`
- `auth_token_configured`
- `metadata_path`

When daemon auth is enabled, the metadata file also contains a generated local
control token so the SwiftUI app and plug-in can authenticate requests (every
route except `/health`). The file is created owner-only (0600) and replaced
atomically, written only after the daemon has bound its port, and removed when
the daemon exits. A per-user lock (`oram-daemon.lock`) allows one daemon at a
time. It is not a provider credential store.

Lifecycle: the app starts the daemon with `--parent-pid <app pid>`; the daemon
exits when that process exits. On quit the app calls `POST /shutdown` and
terminates the process if needed. A running daemon whose `/health` version
differs from the app's bundled engine is replaced at launch. Daemons started
from a terminal are never stopped by the app.
