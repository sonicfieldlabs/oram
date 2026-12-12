# Generation, interaction and reliability

[Audit home](README.md) · [Sound and performance](AUDIO.md) · [Implementation plan](PLAN.md)

The interaction review traced actual dispatch, state, controls, API responses and client code. Visual and accessibility suggestions are design recommendations pending hands-on testing. A control can be present and parse successfully while doing the wrong thing.

## Generation and routing

### G1 · P0 · Reproduced with test doubles — Local can be bypassed

Three distinct cases matter.

| Request | Observed with substitutes | Required behavior |
|---|---|---|
| Explicit Local, unavailable local engine, legacy SFX gateway present | The gateway received one call after the router refused Local. | Return local unavailable. No other adapter call. |
| Explicit Local plus an available Stability engine ID | The router selected Stability. | Reject the conflict before dispatch. |
| Automatic routing with Local as a preference and only Stability available | Stability won. | A preference may reasonably allow this. Show that Auto can use a remote provider and require the appropriate permission. |

The [router](../../src/oram/engines/router.py#L97) resolves an explicit engine before checking the provider. A default provider is a [score bonus](../../src/oram/engines/router.py#L308). The [outer command adapter](../../src/oram/command/router.py#L928) can downgrade an unknown provider to automatic, infer engine IDs by punctuation, catch routing exceptions and continue to [legacy fallback](../../src/oram/command/router.py#L1009). A real [legacy gateway](../../src/oram/service/runtime.py#L99) depends on backend configuration and a key. The test injected a fake gateway. **No real transmission or charge was observed.** This evidence concerns the shared routing paths. It does not establish that every Local UI submission reaches a remote service.

**Immediate fix.** Carry an explicit allowed-provider set from user choice to the final adapter, including fallbacks and automatic listening. Validate engine/provider compatibility and known IDs. Fail closed on invalid values and ambiguous paid-request failures. Make mock output unmistakable. [Auto-listen](../../src/oram/command/router.py#L723) constructs its own action, so test it independently of the desktop selector. The [engine_router_mode setting](../../src/oram/config.py#L136) appears to be read only in configuration. Wire it through with tests or retire it. Display what leaves the machine for generation, transcription and command interpretation separately. Test unavailable, timeout, command, direct API, plugin, auto-listen and retry combinations with spies counting calls.

### G2 · P1 · Reproduced — generation claims the same destination twice

Two simultaneous direct renders both chose the first empty slot. One was placed, one returned no layer, three slots stayed free and two undo entries were created. The first undo left the occupied layer intact. In another probe the first empty slot was being recorded. Generation placed audio there and marked it active while the engine still recorded into that slot.

[Target selection](../../src/oram/service/runtime.py#L1113) does not reserve the destination. History is pushed before the expected-take check succeeds. The [command path](../../src/oram/command/router.py#L1167) publishes to the library after assignment, while direct generation stores first. Late results can therefore have different recovery behavior. Some early exits leave the mode in Summon.

**Fix.** Reserve a slot, source revision, destination revision and session epoch under one short control lock. Exclude active captures. Never hold the lock across inference. Release reservations on every exit, including timeout and cancellation. Commit placement and undo together. Distinguish saved-only, placed, failed and deliberately discarded results. Show the actual slot. Derive busy state from active jobs. Test barriers at dispatch, library write and final placement, including reset and reopen.

### G3 · P1 · Reproduced and traced — generation limits and deadlines differ by entry point

The [command router](../../src/oram/command/router.py#L115) caps background work at four. Five direct `generate(assign=False)` calls reached a synchronized fake adapter together. This demonstrates a separate admission path. The test did not run model inference. [Daemon](../../src/oram_daemon/server.py#L453) and [dashboard](../../src/oram/web/server.py#L432) handlers can use direct calls. The model service has another [32-future limit](../../src/oram_sa3_server/job_runner.py#L21). The local adapter uses a 360 s HTTP timeout in one path while the sidecar's provider timeout defaults to 1,800 s. The Swift client uses shared session defaults. Their timeout meanings and start points also differ.

**Fix.** Introduce one runtime admission policy with separate per-provider limits and immediate busy responses. Reuse [job submission](../../src/oram_sa3_server/routes/jobs.py#L21) where compatible. Return a job ID, input description, target and state promptly. Support reconnect, progress and explicit job lookup. Keep input assets available until completion. The existing cancel path only cancels queued futures. For running work, distinguish stopping the provider from discarding a future result. Never retry an ambiguous paid job without a deduplication key. Track queue time, execution time, cancellation latency and memory separately.

### G4 · P1 · Traced — Stable Audio controls can promise more than the backend accepts

The [request schema](../../src/oram/service/stable_audio.py#L84) includes latent mode, decoder, chunking, variations and LoRA. The [local request translator](../../src/oram/engines/stable_audio.py#L866) rejects latent mode and omits explicit decoder selection. The [MLX command builder](../../src/oram_sa3_server/providers/stable_audio_mlx_provider.py#L257) chooses a decoder from model/settings. It does not carry all those controls to the executable. [Text batches](../../src/oram_sa3_server/providers/stable_audio_mlx_provider.py#L78) launch a subprocess per item. Other modes force one item. Multiple inpaint ranges can run serially.

**Fix.** Publish per-provider capabilities with effective defaults, supported ranges and variation counts. Hide unsupported controls and reject unsupported API combinations precisely. Snapshot the effective request alongside each result, including actual seed and model. Add request → adapter → command tests without weights. Measure cold and warm model load, first sample, total render time and peak memory before considering a persistent worker or true batch inference. Avoid promising a speedup without weights and device data.

## Commands and interface consistency

### U1 · P0 for command workflows · Traced — the prompt can generate instead of stopping

The [Mac field](../../apps/macos/Sources/ORAMApp/Views/ContentView.swift#L442) invites both sound descriptions and commands. In the default Local mode [submitPrompt](../../apps/macos/Sources/ORAMApp/Views/ContentView.swift#L628) sends all text to rendering, including `stop`. API mode routes strings containing “generate” or “summon”, or longer than 40 characters, to text generation. `generate from layer 1` loses its structured source action that way. The browser [Enter handler](../../src/oram/web/static/app.js#L919) and [submit button](../../src/oram/web/static/app.js#L1358) also render directly in Local mode. Both clients can clear text before acceptance.

**Fix.** Offer explicit Command and Sound modes in the existing field, with a visible destination and provider. Use the same submit function for Return, the button and palette. Commands go through the shared parser, with deterministic local transport controls available even during inference or disconnection. Preserve rejected text. Show a pending state until acknowledged. Verify that typing `stop` in Command never creates a job and that the phrase “stop motion rain” in Sound stays a description.

### U2 · P0 for live use · Traced — Silence and Reset have conflicting meanings

| Surface | Current behavior |
|---|---|
| Typed `stop all` / kill action | [Silence](../../src/oram/command/router.py#L167) preserves existing layer buffers and interrupts capture. |
| Dashboard K / “Kill All Sound” | [Shortcut and palette](../../src/oram/web/static/app.js#L2663) call [reset](../../src/oram/web/server.py#L696), clearing layers. |
| Mac header | The [hover hint](../../apps/macos/Sources/ORAMApp/Views/ContentView.swift#L232) says reset. The [help text](../../apps/macos/Sources/ORAMApp/Views/ContentView.swift#L2183) describes muting. The [endpoint](../../src/oram_daemon/server.py#L604) resets. |
| Native plug-in | [Kill](../../plugins/oram-plugin/Source/PluginProcessor.cpp#L457) calls silence. Reset has its own editor button. |

Reset retains an undo entry, but a capture that has not been committed may be lost. Give **Stop take**, **Silence** and **Reset session** separate action IDs and labels. Silence should always be immediate, retain committed takes and keep partial captures recoverable. Put confirmation on destructive reset only. Keep the shortcut, menu, spoken command, API and help consistent. Test that focus in text fields prevents accidental shortcuts.

### U3 · P1 · Reproduced and traced — durations and one-shots change meaning

The [duration expression](../../src/oram/command/grammar.py#L91) accepts the digits after a decimal point as a new word. `record for 1.5 seconds` parsed as 5 s, and `record for 0.25 seconds` as 25 s. Parse bounded numbers with explicit units and full token boundaries. Preserve word numbers. Reject ambiguous or malformed input. Test fractions, 0, negatives, out-of-range values, singular/plural units and spoken decimals.

[“Generate hit of thunder”](../../src/oram/command/grammar.py#L534) produces a two-second action with `loop=False`. The [assignment](../../src/oram/command/router.py#L1195) does not carry this flag through and ordinary playback wraps. Implement an explicit one-shot end state and retrigger action, or withhold that promise. Assert silence after the final frame and distinguish one-shot playback from disabling region looping.

### U4 · P1 · Traced and design — make the performer’s current action unambiguous

The [Mac header](../../apps/macos/Sources/ORAMApp/Views/ContentView.swift#L198) has a conventional record dot for the **master**, plus overdub. Layer record and stop commands are available in the palette. A selected empty fourth slot can remain hidden by the [three-row rule](../../apps/macos/Sources/ORAMApp/Views/ContentView.swift#L569). A previous log message takes priority over a new error, and identical lines use the same SwiftUI identity.

1. Put **Record L2 / Stop L2**, **Overdub L2** and a timer above the selected waveform. Separate the master recorder with its own filename and fault indicator. Keep the same arrangement while resizing. Show the selected slot even when empty.
2. Keep the waveform as the main editing surface. Display editable start, end and duration in seconds or beats. Provide keyboard nudging, snap options, zoom, undoable drags, reset-to-unity and a numeric gain/pan readout. Preserve pan parity with the client API.
3. Show connection, input availability and render progress independently of log history. Give each event an ID, time, accessible description and retry action when safe. Keep “recording”, “muted”, “selected” and “pending” distinguishable without color or hover.
4. Give glyphs accessible names, focus rings and larger hit areas. Verify VoiceOver order, keyboard-only editing, actual shortcut bindings including the advertised overdub key, increased contrast, both themes, reduced motion and narrow windows. Keep additional provider settings collapsed until needed.

### U5 · P1 · Traced risk — reconnect and stale results

[Mac reconnect](../../apps/macos/Sources/ORAMApp/Stores/AppStore.swift#L541) retries cached connection metadata. [Full refresh](../../apps/macos/Sources/ORAMApp/Stores/AppStore.swift#L123) reloads it, but the retry itself does not. After daemon replacement, a new token or port can strand the client. A slow [old search](../../apps/macos/Sources/ORAMApp/Stores/AppStore.swift#L173) can replace or append to a newer query. A [waveform response](../../apps/macos/Sources/ORAMApp/Stores/AppStore.swift#L611) is checked against the captured revision without rechecking the latest layer. Generation may refresh the library before the asynchronous asset exists.

Refresh connection metadata after failure, use capped backoff, fetch one authoritative snapshot, and invalidate outstanding requests from previous connections. Tag each request with query/session/revision and revalidate on completion. Trigger library refresh from actual completion. Test a daemon restart with a new port, deliberately reversed search responses and replacement during a slow waveform fetch.

### U6 · P1 · Traced — dashboard and terminal feedback can lag reality

The [web command sender](../../src/oram/web/static/app.js#L49) silently skips a closed socket. [Log deduplication](../../src/oram/web/static/app.js#L409) collapses distinct events sharing their first 80 characters. [Auto-generate](../../src/oram/web/static/app.js#L1259) describes the source as the destination and reports success when the asynchronous action has merely started. Show “Queued from L2”, then the actual output slot or library entry. Keep offline input available, avoid replaying destructive actions on reconnect and deduplicate by event ID.

The [push-to-talk toggle](../../src/oram/command/push_to_talk.py#L23) also holds its own capture flag. After starting it and issuing Kill through the router, the toggle stayed active while the engine was inactive. The next press still left the engine inactive (`ptt_after_kill` and `ptt_next_press`). Reset the toggle and displayed listening state on cancellation, input-mode changes and engine replacement. Distinguish cancelled audio from a completed bounded capture awaiting transcription.

The [terminal loop](../../src/oram/app.py#L160) already delegates speech recognition. Typed interpretation, listening and save operations can still occupy the input loop. [Web Stop and master Stop](../../src/oram/web/server.py#L686) call into synchronous work, including finalization. Move slow portions to bounded workers, keep transport immediately available, and guarantee ordering with capture IDs. Test an intentionally slow transcriber, analysis, save and writer flush with a simultaneous Stop command.

### U7 · P1 · Traced — plug-in command parity and late results

The [single worker](../../plugins/oram-plugin/Source/PluginProcessor.h) serves both [generation and command parsing](../../plugins/oram-plugin/Source/PluginProcessor.cpp#L48). A typed Stop can wait behind generation even though the editor button is direct. A result can return after reset or host recall without checking an audio epoch. The [dispatcher](../../plugins/oram-plugin/Source/PluginProcessor.cpp#L376) selects a target before validating support, ignores bars on recording, and lacks command equivalents for the undo/redo buttons. It requires a confirmed clear while deterministic parsing emits unconfirmed clear and rejects “confirm clear layer 1”. A specific pitch explanation can be overwritten by a generic error.

Handle transport locally with priority. Validate actions before selection, implement local pending confirmation, translate bars with host tempo or explain its absence, and invalidate late jobs on reset/recall. Test with a delayed fake daemon. Keep plugin-owned and daemon-owned layers visibly distinct. Upgrade the [editor](../../plugins/oram-plugin/Source/PluginEditor.cpp#L48) with selected-layer metering, loop region, playhead, adjustable fades in place of fixed 12% buttons, and disabled reasons. Verify resizing, focus and keyboard capture inside actual hosts.

## Operations and polish

### O1 · P2 · Traced — repeated work for meters and idle clients

[Each daemon socket](../../src/oram_daemon/server.py#L720) rebuilds and serializes state at 12 Hz before unchanged frames are suppressed. [Swift](../../apps/macos/Sources/ORAMApp/Stores/AppStore.swift#L29) decodes and derives a sorted structural representation. The [browser render path](../../src/oram/web/static/app.js#L478) includes layer controls, chips, overlay geometry and occasional forced layout alongside meter updates.

Publish one shared structural frame per revision and a small, replaceable meter frame. Retain a full snapshot for recovery and a heartbeat. Update only changed rows, batch geometry reads, cache static waveform drawing and let animation frames interpolate the cursor. Pause hidden-view work. Measure idle CPU, bytes, main-thread time and long frames at zero, one and four clients before changing the protocol.

### O2 · P1 · Traced — a failed update can remove a previous download

[UpdateChecker](../../apps/macos/Sources/ORAMApp/Services/UpdateChecker.swift#L139) removes the prior destination and moves the new download there before checking its digest. Verification failure deletes the new file. The previous file is already gone. Loading the whole asset for hashing also runs in a main-actor class. Stream the digest off the main actor, verify HTTP status and checksum in staging, then publish to a unique destination. Test missing checksum, interrupted transfer, mismatch, existing filename and cancellation. Preserve the previous download in every failure case.

### O3 · P2 · Traced — testing is strongest below the interface

Keep the existing Python suite, [plugin workflow](../../.github/workflows/plugin.yml) and [release qualification](../../.github/workflows/macos-app.yml). Add a Swift package test target with a fake daemon, browser interaction tests beyond [JavaScript syntax](../../.github/workflows/ci.yml), and shared command/action fixtures consumed by all clients. Run fast changed-surface checks on pull requests. Keep audio-device, model and DAW qualification on appropriate machines. Record the toolchain and SDK used for each build. Exercise a clean install, upgrade, offline launch and rollback before publishing.
