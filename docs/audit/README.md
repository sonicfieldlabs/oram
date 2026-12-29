# ORAM engineering and product audit

**12 December 2026 · main at `5dd0db12e53b83bdd24ded1769287f41646c0a48` · source version 0.4.3**

The [25 December audio and generation audit](AUDIO_GENERATION.md) covers subsequent fixes, local measurements and remaining qualification work.

The [28 December optimization audit (Phases A–F)](OPTIMIZATION_AUDIT.md) records the subsequent real-time audio, startup, security, listening, generation, resident MLX GPU, and client optimization pass.

The findings below describe the original revision. See [Phase 8 qualification](PHASE8.md), [Phase 7 interaction](PHASE7.md), [Phase 6 sound](PHASE6.md), [Phase 5 performance and continuity](PHASE5.md), [Phase 4 generation and clients](PHASE4.md), [Phase 3 edits and archive recovery](PHASE3.md), [Phase 2 transport](PHASE2.md) and [Phase 1 safeguards](PHASE1.md) for the current status.

**Recommendation — hold the next release for take integrity, local routing, transport and export fixes.** The fastest route to a better instrument is to make Record, Stop, Undo, Save and Local predictable across every surface. The existing mixer has useful steady-state headroom on this Mac. A wholesale rewrite would leave the most serious failures intact.

[Phase 1 changes and verification](PHASE1.md) · [Phase 0 results and test coverage](PHASE0.md) · [Implementation plan and model assignments](PLAN.md) · [Sound, timing and performance](AUDIO.md) · [Interaction, generation and operations](PRODUCT.md) · [Evidence and reproduction](EVIDENCE.md)

The report groups **36 findings** into 11 release blockers for their affected surfaces, 22 high-priority issues and 3 improvement areas. Some findings cover several related symptoms. The evidence labels distinguish reproduced failures from code risks and design proposals. The existing suite passed all 677 Python and three native tests.

## What I would address first

| Order | Failure | Evidence | Immediate action |
|---|---|---|---|
| 1 | Settings or an unrelated undo can discard an ongoing take. Undo Effect can erase a later overdub. A stale Clear can affect a replacement take. | Reproduced in separate probes | Protect active capture and invalidate stale edits. |
| 2 | An explicit Local request can reach a different provider. | Reproduced with a fake registry and gateway | Enforce provider constraints at dispatch, including fallback. |
| 3 | A trimmed mix can sound right for the first block and then repeat the wrong audio. | 1,488 wrong frames in a 2,000-frame export | Use the same region-relative phase for reading and advancing. |
| 4 | Repeated exports silently reuse a file. An undo after a rate change can restore incorrectly timed audio. | Reproduced | Preserve previous files and validate history against the engine rate. |
| 5 | A new multi-block plug-in take plays its first impulse one block late. | Reproduced against the native core | Keep the fresh recording cursor independent of the playback cursor. Gate plug-in releases separately. |
| 6 | The main Mac prompt can turn a transport command into generation. Web “Kill All Sound” clears the session. | Traced through the actual handlers | Separate command, generate, silence and reset before adding features. |

**Working precautions until fixed.** Finish and verify a take before changing audio settings or undoing. Save a new copy before overdubbing or replacing audio. Give each export a unique destination and check the first loop boundary against playback. For strictly offline work, keep remote credentials unavailable to the process. Use dedicated transport controls for time-critical commands. These are temporary workarounds, with no guarantee of recovery after a discarded take.

## Reading the findings

**P0** blocks a release of the affected surface because work, output or provider intent can be lost. **P1** affects correctness, audio quality or a primary workflow. **P2** improves usability, efficiency or resilience. These priorities are recommendations. **Reproduced** means an observation on this revision. **Traced** means the behavior follows a reviewed code path. **Risk** marks a plausible failure that still needs a specific test. **Design** marks a proposed improvement. Timings are local measurements.

The review covered recording, looping, sampling, effects, analysis, generation, storage, history, the daemon and local model server, CLI/TUI, browser dashboard, macOS app, JUCE core/processor/editor and build checks. This is a source and synthetic-audio audit. Live microphones, host automation, real model inference, rendered UI, accessibility and listening require follow-up. The [evidence note](EVIDENCE.md) records exactly what ran.

Paths abbreviated below start at [src/oram](../../src/oram), unless a different directory is named. Line numbers refer to the pinned revision. Probe names map to [the captured observations](observations.jsonl).

## Recording, edits and history

### R1 · P0 · Reproduced — a settings change discards captured audio

The `restart` probe injected 512 stereo frames through the real callback without opening a stream. Changing the block size to 256 returned `ok`. Recording ended, the old ring contained zero frames and the destination layer contained zero frames. The rescan path has a busy check. Settings mutate configuration before restarting, and stopping the old engine resets capture and aborts the master writer. A first take can still look empty to the sample-rate guard.

**Fix.** Serialize start, finish and restart on the control side. Refuse or explicitly defer device, rate and block changes during a take, overdub, command capture or master recording. Return a typed busy result with the unchanged settings. Stage other changes, roll back on device-open failure and report degraded output-only mode accurately. Keep a separate, deliberate panic path. Test each capture type, including the last block and a failed device activation.

[Settings](../../src/oram/service/runtime.py#L1033) · [Rescan](../../src/oram/service/runtime.py#L428) · [Engine shutdown](../../src/oram/audio/realtime.py#L214)

### R2 · P0 · Reproduced — an undo on one layer stops another recording

Start recording layer 2 with audio already in layer 1, issue `mute layer 1`, then undo. Recording becomes false. Many routed commands create whole-session history entries. Restoring one invokes the audio-kill hook, resets capture and invalidates pending audio work. The earlier take may never have been committed. Paths through direct controls and through typed commands can therefore behave differently.

**Fix.** Give edits an explicit write set. A mute changes one flag. Preserve the other layers, transport, input mode and pending jobs. Reserve a destination while recording and commit one undoable event when frames are actually published, including automatic stops. Block genuinely incompatible restores with a clear reason. Test both API and command entry points while still feeding samples.

[Route](../../src/oram/service/runtime.py#L592) · [Restore](../../src/oram/service/history.py#L275) · [Kill hook](../../src/oram/command/router.py#L167)

### R3 · P0 · Reproduced — Undo Effect restores audio from before an overdub

Apply 2× speed, overdub a constant signal, then run `undo effect`. The buffer mean fell from 0.14 to 0.00. A playback-setting undo restored the previous audio. Overdub increments the waveform revision while the separate effect history checks the take version. A delayed renderer can also encounter a buffer that has changed under an unchanged take number.

**Fix.** Immediately expire stale effect entries on every destructive audio edit. Store control-only inverses for speed and other nondestructive changes. Move toward a single timeline with an immutable audio revision, separate transport settings and per-job expected revisions. Verify sample equality after undoing just the speed, or refuse a stale undo without changing anything.

[Overdub](../../src/oram/audio/layer.py#L343) · [Speed and effect restore](../../src/oram/command/router.py#L606)

### R4 · P0 · Reproduced — a stale confirmation clears a new take and failed edits change history

After undoing a volume change, the first `clear layer 1` left the audio intact but replaced the undo label with “clear layer 1” and removed redo. A second recording start returned an error yet increased history from one entry to two. `record_stop` ignores the routed message. Broad text matching such as “error” or “failed” determines status, and asynchronous effects can enter history before they finish. The stale confirmation is also reproducible. Request clear, assign a new 220 Hz take to the same slot and repeat clear within five seconds. The second request immediately clears the new take (`stale_confirmation`).

**Fix.** Return a structured outcome such as rejected, needs-confirmation, queued, committed or cancelled, plus changed fields. Only a committed change consumes redo. Issue confirmation against the current take and slot, expire on replacement, and bind fader history to pointer/key gesture boundaries instead of a 1.5 s timer alone. Ensure a failed DSP job, queue rejection or a delayed superseded effect changes neither audio nor history.

[Status](../../src/oram/service/runtime.py#L78) · [Record API](../../src/oram/service/runtime.py#L687) · [Clear](../../src/oram/command/router.py#L342) · [Effect scheduling](../../src/oram/command/router.py#L396) · [History](../../src/oram/service/history.py#L188)

### R5 · P0 · Reproduced — history crosses incompatible session boundaries

Clear a 48 kHz layer, change the empty session to 44.1 kHz, then undo. Engine and session report 44,100 Hz. The restored layer still contains 48,000 frames at 48,000 Hz. Reading those frames at unity in a 44.1 kHz engine would stretch one second to 1.088 s and lower a 440 Hz tone to 404.25 Hz. In a separate open → undo test the old scene was not restored. Narrow entries can restore unrelated global fields while full-session entries omit identity and archive context.

**Fix.** Initially prevent incompatible rate changes until the user accepts a clean history boundary. Longer term, migrate retained audio and all sample coordinates together, or restore the complete engine/session configuration safely. Restore scene, identity and save target together on Open undo. Test save immediately after undo and verify the correct folder. Count distinct retained audio across both stacks and the effect cache. The current 512 MiB target can be exceeded by preserving the latest entry and trimming one stack at a time.

[Snapshot fields](../../src/oram/service/history.py#L37) · [Restore and trimming](../../src/oram/service/history.py#L259) · [Rate changes](../../src/oram/service/runtime.py#L1054)

### R6 · P1 · Risk — finalization and recording failures need an explicit owner

The engine releases its control lock between reading the ring and publishing audio. The completion hook receives a mutable layer. A reset, another take or an automatic stop can race that transition. The master writer can retain an error until Stop and its queue can drop blocks. A filename on its own does not tell the performer that the recording is incomplete.

**Fix.** Use a capture ID and a finishing state. Detach the filled buffer, then publish only if its reservation still matches. Pass a frozen source to auto-listen. Expose writer failure, dropped frames, elapsed time and recoverable partial files immediately. Test slow disk, full disk, unplug, reset during finalization and a new take immediately after automatic stop. Count missing frames explicitly.

[Finalize](../../src/oram/audio/realtime.py#L332) · [Master writer](../../src/oram/audio/master_recorder.py#L58) · [Master API](../../src/oram/service/runtime.py#L706)

## Sessions, library and files

### S1 · P1 · Reproduced — resampling moves edit points

The `reopen` probe saved a one-second 48 kHz take and reopened at 44.1 kHz. The audio had the correct 44,100 frames. Positions were still expressed in the source clock.

| Field | Saved at 48 kHz | Observed at 44.1 kHz | Expected at 44.1 kHz |
|---|---|---|---|
| Loop | 12,000–36,000 | 12,000–36,000 | 11,025–33,075 |
| Fades | 480 / 960 | 480 / 960 | 441 / 882 |
| Inpaint region | 10,000–11,000 | missing | about 9,188–10,106 if persisted |

Convert every sample-based field using the actual source rate, round once, preserve end-of-buffer sentinels and validate ordering against the converted audio. Include sampler points, inpaint selections and provider/model/route provenance in a versioned manifest. Document intentionally transient fields. Validate finite speed, gain, pan and enums on a staged session, then swap it into place. Test older archives, bad values, short stems, both conversion directions and repeated saves.

[Manifest](../../src/oram/archive/session.py#L114) · [Load and resample](../../src/oram/archive/session.py#L306)

### S2 · P1 · Reproduced — sampler settings follow the wrong audio

A fork of a sampler set to frames 100–500 at +7 semitones returned 0, 0 and 0. Recording unrelated audio into the source preserved 100, 500 and +7. Clone and fresh replacement currently apply different subsets of the layer state. In-place generation also produced a layer whose parent ID equalled its own ID. The in-memory chain traversal has no visited set. A hang is a code risk, not an observed UI failure.

**Fix.** Define separate clone, replace, derive and restore behaviors in one place. Clone the full sampler and independent lists. Reset or deliberately retain named controls on replacement, clamp regions, clear obsolete transition data and initialize phase. Give each take its own ID and keep stable slots for UI addressing. Add cycle protection to every traversal. Verify that a clone sounds identical and remains independently editable.

[Assign](../../src/oram/audio/layer.py#L388) · [Fork](../../src/oram/audio/layer.py#L616) · [Chain](../../src/oram/audio/layer.py#L704)

### S3 · P0 · Reproduced — repeated layer exports replace the earlier file

Export layer 1, replace its tone, export again. Both responses named the same path and only one WAV remained. A second take can silently remove the first deliverable. Format validation also comes too late. The installed audio library rejected FLAC with 32-bit PCM. Manual export, saved-session stems/mix and library AIFF use different subtype policies. The typed export route also shares session-save behavior.

**Fix.** Reserve a unique final name atomically, make overwrite explicit, stage and validate the audio before publication. Apply one format/subtype matrix in settings and on the server. Label raw stem, processed layer, audible mix and session archive distinctly. It is reasonable to keep a fixed archival format if it is documented. Verify file headers, frame counts, two simultaneous exports, rollback on disk failure and preservation of old content.

[Exporter](../../src/oram/service/runtime.py#L804) · [Format check](../../src/oram/audio/export.py#L87) · [Archive](../../src/oram/archive/session.py#L84) · [Typed export](../../src/oram/command/router.py#L1248)

### S4 · P1 · Traced risk — an atomic folder can contain several musical states

Session staging protects publication, but mix, stems, serialized settings, reports and lineage read live layers at different times. A generation completion during save can separate the mix from its stems. Listing opens many manifests before limiting results, and one malformed numeric field can disrupt the list.

**Fix.** Capture a short, consistent snapshot of immutable buffers and copied controls, then render every artifact from it off the control path. Store the edit revision, source file hashes and separate created/last-saved times. On failure retain the last valid archive. Test a deliberately delayed save with edits between steps, a corrupt neighbor and a large archive directory. Compare an offline reconstruction using the same mixer with a quantization tolerance.

[Save passes](../../src/oram/archive/session.py#L74) · [Session index](../../src/oram/archive/session.py#L204)

### S5 · P1 · Traced — library records and files can diverge

Deletion removes the index entry while file-removal failures can be ignored. Absolute side metadata and relative database paths make library moves harder. Reveal is conditional on an environment flag and the Mac client can ignore the returned path. Search uses substring matching and offset pages, which can become slow or skip rows while new material arrives.

**Fix.** Stage deletion into recoverable trash, reconcile files against the index on request, and surface exact failures. Make the native app reveal the returned local URL. Use relative asset identities and deterministic pagination by timestamp plus ID. Benchmark 1k and 10k entries before adding full-text indexing. Verify moves, interrupted deletes, duplicates, concurrent inserts and reveal from a packaged app.

[Library](../../src/oram_library/library.py#L200) · [Delete, export and reveal](../../src/oram_library/library.py#L286) · [Daemon environment](../../apps/macos/Sources/ORAMApp/Services/DaemonManager.swift#L205)

## What to preserve

Keep the shared runtime, deterministic commands, staged session publication, immutable buffer references, reusable mixer workspace, separate analysis paths and existing native allocation checks. They provide useful boundaries for the fixes. Start with small failing tests and the smallest compatible edits. Use the [phase plan](PLAN.md) to separate urgent fixes from deeper architecture and subjective sound changes.
