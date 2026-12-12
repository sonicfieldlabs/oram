# Phase 3 · Edits, recording and archive recovery

**12 December 2026 · ORAM 0.4.3 · starting checkpoint `20d0215`**

[Delivery plan](PLAN.md) · [Original findings](README.md) · [Phase 2](PHASE2.md) · [Probe output](phase3.jsonl)

The local regression suite passed for R2–R6 and S1–S4. The independent ordering and migration review is still open. The device-loss and disk-error checks use controlled faults.

## What changed for musicians

| Operation | Verified behavior |
|---|---|
| Undo a fader move during playback | A cursor at frame 111.75 stays at 111.75. The selected layer and other recordings stay put. Separate drags undo separately, even when close together. |
| Ask to clear a layer, hit a full effect queue or encounter a render error | The pending confirmation belongs to that take. Failed, cancelled and unchanged edits leave Redo available. |
| Overdub after changing speed | A stale Undo Effect is refused. The original probe retained a mean of 0.14 across the request. An ordinary speed inverse changes the controls and retains the current audio. |
| Apply an effect to several layers | Overlapping jobs commit in request order. One Undo reverses the group. Injecting a failure on the second write restored the first layer and kept Redo. |
| Finish a take | The recording owns its slot through finalization. A zero-frame take creates no edit. Timed completion passes a frozen take to Auto Listen. Device-loss recovery finishes the captured prefix without dispatching generation. |
| Fork a sampler | Frames 100–500, tuning, reverse, fractional phase and other settings carry over. The fork produced identical samples and its controls could be edited independently. Fresh replacement cleared the old trim and tuning. |
| Open, undo and save | Undo restores the previous scene, selection, identity, audio and Save folder together. Opening an archive makes the next Save create a new folder. Reopening or converting a session leaves its original files intact. |
| Save during an edit | Mix, stems, manifest, lineage and report use one frozen revision. A delayed Save could finish after Reset without redirecting the new session's next Save. |

## Editing contract

[Action results](../../src/oram/command/result.py) carry the outcome and changed fields separately from the display text. Clients can distinguish a queued request from a committed edit. [History](../../src/oram/service/history.py) records changes at publication. Multi-layer jobs check their targets before and after rendering. Clear, replacement, overdub and restore invalidate stale audio work. A slow Open checks the live session again before replacing any layer.

The slot stays stable for the interface. A new performance or a fork gets its own take ID. Published buffers are immutable. A fork can share a buffer and audio ID, while a destructive edit gets a new audio ID. In-place generation remembers the source take without pointing the layer at itself.

The default budget is 48 entries and 512 MiB of distinct audio across Undo and Redo. Undo Effect uses the same history. An inverse larger than the entire budget cannot be retained. Earlier incompatible entries are removed to avoid skipping across the missing edit. A rate change stays blocked while live or retained audio uses the current rate.

## File formats and recovery

- A **layer stem** contains the full buffer, including effects already rendered into it. It precedes playback trims, sampler tuning, pan and fader gain. An **audible mix** renders the active voices with those settings. Manual files use WAV or AIFF at 16, 24 or 32-bit PCM, or FLAC at 16 or 24-bit PCM.
- A **session archive** uses 24-bit PCM WAV for the mix and for stems within the PCM range. A stem with peaks outside that range uses 32-bit floating-point WAV to avoid clipping. Save updates the working archive. Export creates a distinct folder. Both render outside the live edit lock. Folder replacement retains the previous revision until the staged files have been published. Refresh rebuilds derived files together and preserves the manifest, stems, logs and notes.
- **Master recording** streams 32-bit float WAV. The dashboard and macOS client expose missing frames and writer errors. Queue gaps become silence so later material stays aligned. After a write error, a nonempty staging file is retained as `*.partial.wav`. Its recovery path is reported. A failure before a usable header or any samples reach disk can still leave no playable audio.
- The [3.0 manifest](../../src/oram/archive/session.py) stores creation and save times, the edit revision, selected slot, take and audio identities, provenance, playback settings, regions, stem lengths and SHA-256 checksums. The [reader](../../src/oram/archive/reader.py) accepts older archives, including 2.2. It checks the full candidate before replacing the live session. Earlier files cannot supply omitted inpaint or provider data. Live playheads, in-flight jobs, recording reservations, transition fades, filter caches and undo stacks remain transient.

### Marker verification

A one-second 48 kHz source reopened with 44,100 frames. The clock conversion uses the actual WAV rate, rounds each point once and preserves zero end-of-buffer markers.

| Position | Original frames at 48 kHz | Reopened frames at 44.1 kHz |
|---|---:|---:|
| Loop | 12,000–36,000 | 11,025–33,075 |
| Fade in and out | 480 and 960 | 441 and 882 |
| Inpaint region | 10,000–11,000 | 9,188–10,106 |

Both 48 → 44.1 → 48 kHz and 44.1 → 48 → 44.1 kHz passed within half a destination frame per conversion on the marker fixtures. A one-frame stem also survived downsampling. The reconstructed two-layer mix matched the original within four 24-bit PCM steps.

### Additional migration checks

I generated two-layer sessions with the archive writers from `b619e80`, `8eeefca`, `88e41e2` and `20d0215`. They cover the 2.1 named-stem layouts and two revisions of 2.2. All four opened at both 48 and 44.1 kHz, saved as 3.0 and reopened. At the original rate the decoded stems matched sample for sample. The original directories remained byte-for-byte unchanged.

- Converting a one-second, 440 Hz square wave with a peak of 0.98 from 48 to 44.1 kHz produced 4,179 frames above full scale. Integer storage clipped the pre-fader audio. With the fader at 0.5 the resulting peak mix difference was 0.082273. Preserving that stem in float WAV reduced the maximum difference to zero in both the stem and the reconstructed mix. The regression tests also cover an older 2.1 float stem that starts above full scale.
- The four older writers recorded source slots without a take ID. Migration now resolves each saved parent once. Replacing its take no longer attributes the existing child to the new recording. The saved source take ID remains available. The lineage command now shows noncontiguous slot numbers and the parent-child relationship.

See the [session format](../../session_format.md) for the on-disk layout.

## Local verification

- **1,007 Python tests** passed, including [edit and recording transactions](../../tests/test_edit_transactions.py) and [archive migration and rollback](../../tests/test_archive_v3.py). The previous checkpoint had 959 tests.
- **13 dashboard fixtures** passed, including consecutive pointer drags and held-key repeats. JavaScript syntax, Ruff and Git whitespace checks passed.
- **Six native checks** passed, covering the audio core, manual and timed origins, plug-in processor and staged AU and VST3. Swift debug and release builds passed with the macOS 26.5 SDK and the existing deprecated SwiftPM native build system. The verified-download fixture also passed.
- Fault injection covered a failed stem write, report generation, publication rename, refresh, a full writer queue, a partial master file, interrupted folder replacement and a damaged second stem. In a directory with 240 valid sessions and a malformed neighbor, a two-result listing read three manifests.

Run the following from the repository root in the locked Python environment. The [build notes](EVIDENCE.md) cover native and Swift prerequisites.

```sh
python -m pytest -q -p no:cacheprovider
node --test tests/dashboard-transport.test.mjs
ruff check src tests docs/audit/probes.py
PYTHONPATH=src:docs/audit python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from probes import transport, history, interruptions

with TemporaryDirectory() as folder:
    for check in (transport, history, interruptions):
        check(Path(folder))
PY
```

## Qualification still open

Sol at High is recommended for a separate ordering and migration review. Physical interface disconnection, actual disk exhaustion, rendered macOS interactions and interactive DAW operation remain unverified. Phase 5 covers writer pooling, lock duration and long-running callback measurements. The next planned implementation is Phase 4 with Astra at xhigh and an independent Sol High review of generation timeouts and cancellation.
