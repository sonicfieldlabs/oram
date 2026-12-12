# Recommended delivery plan

[Audit home](README.md) · [Audio and benchmarks](AUDIO.md) · [Product findings](PRODUCT.md) · [Test setup](EVIDENCE.md)

**Start with Astra at `high` to turn the reproductions into tests. Use `max` for the recording, undo and provider boundaries. Bring Sol in at `high` for an independent review of those fixes before release.** Keep one implementation owner for each subsystem. Ask the reviewer to work from the failing fixture and proposed behavior first, then inspect the changes for missed cases.

Astra here means `gpt-6.3-astra` and Sol means `gpt-6.2-sol`. Effort is the reasoning setting. The estimates below are rough engineering days for one experienced maintainer using coding assistance, including tests and review. They reflect engineering judgment. I did not benchmark the models against one another. They exclude waiting for hardware, large downloads and external approvals. The original audit used Astra. Sol later reviewed the implementations of phases 1, 2 and 3 at High effort. Phase 4 used local Astra verification only, per the project owner’s choice. Sol reviewed Phase 5 native concurrency and measurements at XHigh. Astra verified the resulting sampler fixes locally. Sol reviewed Phases 6, 7 and 8 at High. Astra verified the follow-up fixes locally. See the [Phase 8 qualification record](PHASE8.md) for the local release checks and remaining sign-off. The table preserves the original recommendations.

| Phase | Deliverable | Astra effort | Use Sol? | Days |
|---|---|---|---|---:|
| 0 | Regression fixtures and release baseline | `high` | No | 1–2 |
| 1 | Protect active takes, local intent and existing files | `max` | Yes, `high` for independent failure cases | 3–5 |
| 2 | Sample-accurate transport and export | `xhigh` | Yes, `high` for an independent sample reference | 3–5 |
| 3 | Consistent edits, history and session recovery | `max` | Yes, `high` for ordering and migration review | 4–7 |
| 4 | Generation jobs, ownership and provider capabilities | `xhigh` | Yes, `high` for timeout and cancellation tests | 4–7 |
| 5 | Real-time reliability and measured performance | `max` | Yes, `xhigh` for native concurrency and stress review | 4–8 |
| 6 | DSP, analysis and sound quality | `xhigh` | Optional, `high` for independent measurements | 4–8 |
| 7 | Interface, feedback, library and accessibility | `high` | Yes, `high` for a cross-client usability pass | 4–7 |
| 8 | Packaging and release qualification | `high` | Yes, `high` for a fresh release review | 2–4 |

**Planning range.** The nine phases total roughly **29–53 engineering days** if executed sequentially. Re-estimate after phase 2 using actual review time, platform access and the scope of any migration.

**Budget choice.** If limiting Sol use, prioritize phases 1, 3 and 5. Use Astra `medium` within any phase for isolated copy, fixture plumbing and mechanical changes once the behavior is agreed. Reserve higher effort for changes spanning multiple clocks, threads or clients. I would leave `ultra` and `persistent` unused by default. Escalate a specific unresolved race or DSP alignment question only after reducing it to a reproducible case.

## First release candidate

**Phase 0 — complete.** [Results, cases and strict test commands](PHASE0.md)

**Capture the failures.** Run the [offline probes](probes.py) and [native impulse test](transport.cpp) against the pinned revision. Port the assertions into the relevant suites. Keep timing distributions in a separate benchmark job. Add source-index ramps, impulses, mocked gateways, synchronized render completions, temporary session directories and a fake input callback. Record pre-fix failures without weakening unrelated tests.

**Exit when** each P0 has a deterministic test or a documented host test that fails for the right reason. Preserve the current 677 Python and three native checks. Do not make a developer laptop's elapsed-time numbers into universal CI thresholds.

**Phase 1 — implemented and reviewed locally.** [Corrections, test results and remaining limitations](PHASE1.md)

1. **R1–R5, G2.** Refuse engine reconfiguration and broad restores during capture, preserve the active take on unrelated edits, prevent generated audio from using a recording slot, invalidate clear confirmations when takes change, expire stale effect undo, and guard cross-rate restores. These protections can precede the broader history work.
2. **G1, U1–U3.** Fail closed for explicit provider choices. Apply the policy to automatic actions. Make typed transport reliable, correct decimal durations and make the emergency shortcut preserve buffers. Split reset from silence. Keep the command parser independent of the generation backend.
3. **S3, O2.** Stage new files, verify each before publication and protect existing names. Disable unavailable format/depth combinations consistently. Include the update downloader.

**Exit when** synthetic recording survives a settings request and an unrelated undo sample-for-sample, the later overdub survives, no explicit Local test calls a remote spy, Stop never schedules a render and an old file survives a failed export or update. Sol should try the same operations through a different entry point from the implementation tests.

**Phase 2 — implemented and reviewed locally.** [Sample accuracy, Sol findings and remaining release checks](PHASE2.md)

Fix A1 and A2 independently in Python and C++. Agree on the audible layer, fade and region semantics in A3. Handle the tiny-buffer failure in A4 before release. Keep each side independently testable. Compare source indices and a below-limiter reference waveform rather than requiring different limiters to produce identical samples.

**Exit when** the 2,000-frame ramp has zero wrong positions, the native impulse returns at frame zero for manual and timed takes, and varying block sizes do not change source positions. Exports must preserve live playheads. Confirm the plug-in with actual AU and VST3 hosts before releasing those formats.

**Patch decision.** Phases 0–2 are approximately **7–12 engineering days**. Run the relevant phase 8 checks on this candidate immediately. If a P0 remains reproducible, hold the affected surface or disable that operation visibly. A maintenance release can ship without waiting for a new DSP algorithm or interface redesign.

## Structural work

**Phase 3 — implemented and reviewed locally.** [Edit ordering, archive migration, Sol findings and remaining qualification](PHASE3.md)

Scope covers R2–R6 and S1–S4. Establish one typed action result and a single publish point for changes. Separate take identity, numeric slot, immutable audio revision, selection and transport. Commit history only on success. Migrate sample positions and snapshot a consistent archive. Keep a reader for current sessions and preserve originals during migration.

**Exit when** a rejected operation preserves redo, each successful operation undoes exactly once, stale effects cannot resurrect audio and two sample-rate conversions preserve marker time within one destination sample per conversion. Verify fork equivalence, save during an edit, open → undo → save, corrupt archives and low disk space. Exercise redo and both history limits.

**Phase 4 — implemented and verified locally with Astra.** [Generation jobs, client recovery and remaining checks](PHASE4.md)

Scope covers G1–G4 and U5–U7. Reuse the existing job endpoint where supported. Adopt bounded dispatch, reservations, progress, deduplication, definitive completion events and honest cancellation semantics. Check every supported control against the actual outgoing payload. Keep generated assets recoverable when placement loses a race unless the user explicitly discards them.

**Exit when** two simultaneous jobs get distinct free targets or an explicit busy result, outstanding work cannot repopulate reset/recall, command and API paths share limits, provider timeout cannot trigger an unintended retry and clients recover after a daemon restart. Compare cold and warm local jobs separately when weights are available.

**Phase 5 — implemented and reviewed locally, hardware qualification open.** [Performance, stress results and remaining qualification](PHASE5.md)

Work through F1–F3, R6, A4, O1 and the slow paths in U6. First move full-buffer work outside shared locks and separate automatic stop from speed-cache maintenance. Then measure writer pools, shared state frames and the unity-speed mixer shortcut individually. Keep a rollback switch for meaningful backend changes.

**Exit when** the matched stress test improves across at least three runs without new sample differences or memory regressions. On a nominated reference device, aim for callback p99.9 below half the block interval and zero recorded missing frames, writer drops and native lock misses in a 30-minute four-layer run at the supported default. Test 64 and 128 separately as low-latency profiles. Report every miss, maximum duration, CPU, memory and actual round-trip latency. Treat the timing target as a proposed acceptance threshold to calibrate on supported machines.

## Sound and experience

**Phase 6 — implemented and reviewed locally.** [Measurements and listening procedure](PHASE6.md)

Finish A3–A8 and the one-shot behavior in U3. Prioritize alias suppression, transient position and pitch errors. Then assess normalization, loop blending, stereo phase and effect speed. Save the original sound and expose a reversible A/B path for timbral changes.

**Exit when** cold and warm speed tests both suppress the out-of-band tone, octave detection is correct on the clean fixture set, known onsets stay aligned, untouched inpaint samples remain identical and a one-shot ends once. Use a level-matched, randomized listening pass on percussion, voice, drones, field recordings, stereo ambience and intentionally rough loops. Rate clicks, transient clarity, stereo stability and preference. A human listening decision is essential for defaults.

**Phase 7 — implemented and reviewed locally.** [Interaction and library checks](PHASE7.md)

Finish U1–U7, S5 and O1. Keep ORAM's existing visual identity. Give the selected layer a clear transport, separate master capture, expose connection and job state, and make waveform editing usable by mouse and keyboard. Reconcile library search, delete, reveal and stale-result behavior. Cover the smallest supported window and a resized plug-in inside a host.

**Exit when** someone can record, overdub, mute, undo, trim, generate from a layer, cancel, save, reopen and export without guessing which layer or provider is involved. Verify keyboard-only operation, VoiceOver, both themes, reduced motion, offline startup, slow responses and repeated errors. The UI must stay responsive during a render.

**Phase 8 — reviewed locally, distribution qualification open.** [Results and release checklist](PHASE8.md)

Finish O2–O3. Run the [qualification matrix](EVIDENCE.md), compare measurements with the pinned baseline, and keep platform sign-off separate. Check clean install, upgrade, rollback and recovery from a failed update. Record OS, toolchain, interface, driver, sample rate, host and build identity.

**Exit when** there are no open release blockers for the shipping surfaces, all required tests pass, old sessions open, signed artifacts verify and remaining hardware-specific limitations are listed in the release notes.

## Sequencing and review

Start with 0 → 1 → 2. Phase 3 defines the revision rules needed by 4 and 5. Collect performance profiles early. Phase 6 consumes the stable transport and filter policies. Prototype phase 7 layouts early, then wire them to the definitive job and action states. Run phase 8 on each proposed release.

For every change, capture one original failure, the invariant being protected, before/after evidence and a rollback path. Avoid mixing an audio algorithm change, an archive migration and a UI redesign in the same review. For Sol reviews, ask for the smallest counterexample, exact reproduction and severity, then verify it locally before accepting a change.
