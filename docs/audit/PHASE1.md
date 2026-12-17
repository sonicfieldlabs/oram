# Phase 1 · Recording, routing and file safeguards

**12 December 2026 · ORAM 0.4.3 working tree · baseline `5dd0db12e53b83bdd24ded1769287f41646c0a48`**

[Plan](PLAN.md) · [Phase 0 baseline](PHASE0.md) · [Python cases](../../tests/test_release_regressions.py) · [Dashboard cases](../../tests/dashboard-transport.test.mjs) · [Update cases](../../tests/VerifiedDownloadTests.swift)

The Phase 1 checks passed locally. Fifteen Python cases and three dashboard cases that previously described expected failures now require the corrected behavior. The transport defects that held this candidate are covered in the [Phase 2 results](PHASE2.md).

## Changes a performer will notice

- **Stop** finishes a take without calling generation. Auto Listen can generate locally when a timed take finishes. **Silence** mutes playback, keeps the captured part of a take and prevents outstanding renders from starting playback. Use K on the dashboard or the terminal, or the ⊘ control in either graphical client. **Reset session** in Settings asks for confirmation, refuses during capture and can be undone.
- **Command** is the default field mode. Use it for `stop`, `record for 0.25 seconds` or `generate from layer 1`. Choose **Sound** for a literal description such as “stop motion rain”. A rejection keeps the draft. A reply cannot erase newer text.
- **Local** restricts the generation adapter and skips external language-model interpretation for Local commands and listening. API / auto can choose a configured remote engine. An explicit engine and provider must agree. Failed dispatches do not retry through a different gateway. Local refers to the configured local audio service. This change does not audit the service's network configuration or change the separate transcription settings.
- **Device and rate settings** refuse changes that would interrupt capture. Sample-rate changes require an empty session with no retained audio in Undo or Redo. Save and start a fresh runtime to switch rates. Reset alone keeps undo history.
- **Export** creates a fresh destination. **Save** continues to update the working archive. Manual layer files support 16/24/32-bit PCM for WAV and AIFF and 16/24-bit PCM for FLAC. Session audio remains 24-bit WAV. The live master keeps floating-point peaks. Existing filenames survive repeated and failed exports.
- **Updates** check both HTTP responses, the manifest entry and the staged file's SHA-256 before publishing to Downloads. Collisions receive numbered names. Publication uses a same-volume hard link. A destination filesystem without hard-link support will refuse publication, preserving existing files.

## Independent review and corrections

Sol reviewed the first locally passing implementation at High effort. It reproduced five blockers and five further defects. The following corrections and added cases were verified locally after that review. Sol did not perform a second pass.

| Finding | Correction and local check |
|---|---|
| A queued effect could replace a recording or cause an overdub to fail. | Pause Reverse, start an overdub and release the worker. The worker checks the take and recording state under the edit lock. The overdub survives. Injected finalization failure leaves the original playable. |
| A full push-to-talk ring lost protection before release. | Fill 240 frames, refuse reconfiguration, then retrieve all 240. Silence clears the capture indicator and the next press starts a fresh command. |
| Manual Stop could launch Auto Listen. | Manual Stop preserves both blocks with no render. Timed completion still admits one local job. |
| An unanswered Save blocked Stop and Silence. Silence could also miss a newly accepted job. | Dashboard transport uses independent HTTP requests. Both clients allow transport during pending commands. Job admission captures the cancellation counter and eligible slots before handing work to a thread. |
| Plain Local Listen could call an external language model. | A hybrid Listen completes with zero calls to the language-model spy. Additional HTTP cases cover the dashboard, daemon and plug-in generation endpoint. |
| A rate change could relabel a render before library storage. | A 48 kHz render keeps its original rate in the library when the session changes to 44.1 kHz. It cannot occupy a stale destination. |
| A prompt containing “error” looked like a failed dispatch. | `summon error tone` is acknowledged once as accepted. |
| A zero-frame take consumed Redo. | Capture the pre-take layer at Start. Commit one undo step only after audio publication. Empty and failed takes leave Redo intact. |
| A second typed export replaced the prior mix. | Export twice, compare the original bytes and verify the working Save destination is unchanged. |
| Malformed and abbreviated durations changed meaning. | Reject ambiguous numbers before punctuation stripping. Test `1.5s`, `.5 second`, spoken decimals, zero, negatives and repeated units. |

The original capture checks also compare every input sample across a refused settings change and an unrelated layer undo. Changing the selection during recording also leaves the newly selected layer and its waveform alone when the take stops. Two simultaneous renders now fill two distinct free slots and produce exactly two undo steps. A render that overlaps a recording skips the recording slot. A fixed destination that becomes unavailable is left untouched.

## Verification

| Check | Result |
|---|---|
| Python 3.12 with locked development dependencies | 758 passed, two strict expected failures for A1 |
| Node dashboard handlers and JS syntax | 12 passed, no TODO cases |
| Ruff and Git whitespace checks | Passed |
| macOS debug and release | Both builds passed with the macOS 26.5 SDK and SwiftPM native build system used for Phase 0 |
| Swift prompt diagnostic | Compiled the actual submission methods with a store double. Checked Local and API commands, Sound, rejection, draft changes, pending Save and palette Silence. |
| Swift updater | Passed the standalone offline fixture for HTTP failure, missing checksum, missing transfer, mismatch, cancellation and a valid multi-chunk download with an existing filename. |
| Native CTest | Core, processor and staged Audio Unit passed. Manual and timed A2 cases ran and returned the existing skip code 77. |

Use the [Phase 0 setup](PHASE0.md#local-verification) and these additional checks from the repository root.

```sh
uv run --locked --extra dev pytest -q -rx
uv run --locked --extra dev pytest tests/test_release_regressions.py -q --runxfail -k 'not export_tracks_source_indices'
uv run --locked --extra dev ruff check src tests docs/audit/probes.py
node --check src/oram/web/static/app.js
node --test tests/dashboard-transport.test.mjs
scratch="$(mktemp -d)"
swiftc apps/macos/Sources/ORAMApp/Services/VerifiedDownload.swift tests/VerifiedDownloadTests.swift -o "$scratch/download-tests"
"$scratch/download-tests"
```

**Limits.** Synthetic callback input, offline provider doubles and temporary files were used. The Swift prompt diagnostic exercised the submission logic in isolation. Rendered windows, physical audio devices, live cloud requests, a real update transfer, signing and DAW hosts still need release qualification. A generated hit still loops. The [plan](PLAN.md) keeps full edit ordering, archive migration, job ownership and real-time stress testing in later phases.

**At the end of Phase 1** A1 still read the wrong source offset after the first 512 frames of a trimmed Python export. A2 still started a multi-block native take one 64-frame block late in the impulse fixture. Both now have strict checks in [Phase 2](PHASE2.md).
