# Phase 0 · Release regression baseline

**12 December 2026 · ORAM 0.4.3 · production revision `5dd0db12e53b83bdd24ded1769287f41646c0a48`**

This historical baseline reproduced all 11 [P0 groups](README.md) before implementation. See the [Phase 1 safeguards](PHASE1.md) and [Phase 2 transport results](PHASE2.md) for the current checks. The tests separate the existing failures from new failures so each fix can be verified independently. No production behavior changed.

[Delivery plan](PLAN.md) · [Build setup and hardware matrix](EVIDENCE.md) · [Original measurements](observations.jsonl)

## Local verification

| Suite | Passed | Known failures exercised | How they are reported |
|---|---:|---:|---|
| Python | 681 | 17 | Strict expected failures limited to the specific regression exception |
| Dashboard | 3 | 3 | Node TODO only for the known wrong outbound requests |
| Native CTest | 3 | 2 | Manual and timed origin tests execute, then return 77 for the one-block delay. CTest displays them as skipped. |

The original 677 Python and three native checks stayed intact. Four new Python controls check uninterrupted recording, untrimmed export, typed silence and typed Stop. Dashboard controls check both API-mode submit paths and keyboard focus. Seven passing controls and 22 known failing cases make up the 29 new tests. Counts include additional coverage of G2 and U3. Multiple cases can demonstrate the same defect.

The complete [offline probe](probes.py) run reproduced all 46 non-timing observations. The [standalone impulse diagnostic](transport.cpp) again returned 0, 64, 64 and 64 for 1–4 blocks. The new timed-stop test produced the same sequence. The two-render barrier case also reproduced on five additional runs. Ruff, Node syntax and a local YAML parse passed. The CI jobs themselves have not run remotely.

## Coverage and pre-fix evidence

The test names below refer to [Python release tests](../../tests/test_release_regressions.py), [dashboard event tests](../../tests/dashboard-transport.test.mjs) and [native core tests](../../plugins/oram-plugin/Tests/CoreTests.cpp).

| ID | Check | Pre-fix observation |
|---|---|---|
| R1 | `capture_preserves_both_sides_of_edit[settings]` | Changing to a 256-frame block terminated a take with 512 input frames already captured. |
| R2 | `capture_preserves_both_sides_of_edit[undo]` | Undoing a mute on L1 terminated recording on L2. The passing control verifies the samples on both sides of the edit. |
| R3 | `speed_undo_preserves_newer_overdub` | Undo Effect restored the original buffer, erasing the overdub. |
| R4 | `clear_confirmation_is_bound_to_the_take`, `unconfirmed_clear_preserves_redo`, `rejected_start_preserves_history` | A stale clear deleted the replacement, an unconfirmed clear consumed redo, and a refused start added history. |
| R5 | `rate_change_then_undo_keeps_one_clock`, `undo_open_restores_scene` | A 48 kHz take returned to a 44.1 kHz engine. Undo restored audio but left the opened scene name. |
| S3 | `same_named_layer_exports_preserve_both_takes` | The second export changed the bytes at the first path. |
| A1 | `export_tracks_source_indices_across_blocks` | Both trimmed looper and sampler exports repeated the 123-frame offset error over exactly 1,488 frames. The zero-start control passed. |
| A2 | `native_audio_core_manual_origin`, `native_audio_core_timed_origin` | Recorded audio contained the impulse at frame zero. In multi-block takes playback presented it at frame 64. |
| G1 | `local_refuses_conflicting_model`, `local_unavailable_never_calls_gateway` | Local reached the fake cloud adapter or the legacy gateway. No real provider or key was used. |
| U1 | Dashboard Local Enter and button | Both submitted Stop to the local sound renderer. API mode dispatched the command correctly. See the Mac verification below. |
| U2 | Dashboard K and typed silence control | K requested session reset. Typed silence retained samples. The existing [reset endpoint test](../../tests/test_web_api.py#L347) documents the API contract. Keep an explicit reset action separate from emergency silence. |
| G2 | `overlapping_renders_have_distinct_placements_and_undo`, `render_skips_recording_destination` | Two concurrent jobs made one placement and two undo steps. The first undo left one occupied layer. A separate job occupied a recording slot. |
| U3 | `decimal_record_duration` | 1.5 s parsed as 5 s and 0.25 s as 25 s. |

## Run and promote a fix

From the repository root with the dependencies in [Evidence](EVIDENCE.md), use the ordinary checks below. The native commands assume the existing JUCE checkout or an installed matching package and a macOS build.

```sh
uv run --locked --extra dev pytest -q -rx
uv run --locked --extra dev ruff check src tests docs/audit/probes.py
node --check src/oram/web/static/app.js
node --test tests/dashboard-transport.test.mjs
scratch="$(mktemp -d)"
cmake -S plugins/oram-plugin -B "$scratch/native" -DORAM_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$scratch/native" --parallel 4 --target ORAMCoreTests ORAMProcessorTests ORAMAUSmoke ORAMVST3Smoke
ctest --test-dir "$scratch/native" --output-on-failure
ctest --test-dir "$scratch/native" -V -R '_origin'
```

Use these commands separately to expose all open failures directly. On the pinned revision the first two commands exit 1 and each native command exits 77.

```sh
uv run --locked --extra dev pytest tests/test_release_regressions.py --runxfail -q --tb=short
ORAM_CHECK_RELEASE=1 node --test tests/dashboard-transport.test.mjs
"$scratch/native/ORAMCoreTests" --manual-origin
"$scratch/native/ORAMCoreTests" --timed-origin
```

1. Run the specific case in strict mode before fixing it. Confirm the expected failure from the table.
2. Fix the behavior, keep its positive assertions, and remove the corresponding expected-failure handling. A Python unexpected pass fails CI until its marker is removed. Ordinary assertions and exceptions remain fatal. For Node, delete the matching TODO branch. For native code, remove the return-77 exception and CTest skip property once both paths are corrected.
3. Run the strict case again and then the full ordinary suites. A known-failure marker is temporary. Do not expand it to cover an unrelated fault.

## Mac and host verification

A local diagnostic compiled the unchanged [submitPrompt body](../../apps/macos/Sources/ORAMApp/Views/ContentView.swift#L628) in isolation against a recording store double. For `stop`, Local invoked the renderer and API invoked the command handler. For `generate from layer 1`, Local rendered text and API called generic generation. This isolates the Swift branching logic. The dashboard suite executes the real JavaScript in Node with synthetic DOM events and captured HTTP/WebSocket requests. Neither check verifies a rendered window.

To verify the Mac UI in the next phase, use a disposable session with a mock daemon and no remote providers. Log method, action and layer at the mock boundary.

1. Put synthetic audio in L1, start a take in L2 and type `stop` in the main field. Try Return and the submit button in both runtime modes. Expect one Stop, the L2 capture retained and zero render calls. Repeat with the palette as a control.
2. Submit `generate from layer 1` as a command. Expect a structured action with source 1. Check that an explicitly selected sound-description mode still accepts arbitrary words.
3. Compare the Mac header hint, help, palette and dashboard K. Emergency silence should preserve existing audio and issue no session reset. A separately labelled Reset should still restore the initial session and remain undoable.
4. In each supported AU/VST3 host, record an impulse at the start of 1–4 blocks with input monitoring off. Compare the saved take and the first playback cycle. Repeat timed stops inside a block and with varying host buffer sizes. The automated core tests cover exact block boundaries only.

## Timing job

The [CI workflow](../../.github/workflows/ci.yml) has a separate opt-in `benchmarks` input for manual runs. It stores timing distributions for seven days. Normal test jobs have no new machine-specific timing threshold. The equivalent local command emitted 16 measurement rows.

```sh
uv run --locked --extra dev python docs/audit/probes.py --benchmarks-only > "$scratch/timings.jsonl"
```

Use the same machine, rate, load and revision when comparing runs. A tight callback loop cannot measure actual device dropouts. Keep the [device and listening checks](EVIDENCE.md) for release qualification.
