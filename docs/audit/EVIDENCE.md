# Reproduction and qualification

[Audit home](README.md) · [Delivery plan](PLAN.md) · [Python probes](probes.py) · [Native probe](transport.cpp) · [Baseline](baseline.jsonl) · [Observations](observations.jsonl)

## What ran at the audit baseline

For current results and the outstanding platform checks, see [Phase 8](PHASE8.md).

Snapshot `5dd0db12e53b83bdd24ded1769287f41646c0a48`. Apple M1 Max, macOS 27.2.1 arm64, Python 3.12.11, NumPy 2.5.5, SciPy 1.18.1, SoundFile 0.14.0 with libsndfile 1.2.2, Node 22.22.0, Apple Swift 6.4.2, CMake 4.5.1 and JUCE 8.0.17. Python dependencies came from the repository lockfile in an isolated environment. Build products, sessions and test libraries were kept outside the checkout.

| Check | Observed |
|---|---|
| Python tests | 677 passed in 17.80 s |
| Ruff on source, tests and diagnostic script | Passed |
| Dashboard JavaScript syntax | Passed |
| Static UI checks | 74 unique HTML IDs, no missing literal single-quoted `getElementById` references. All 39 distinct literal commands sampled from HTML, JavaScript and the Swift palette matched a deterministic grammar rule. |
| Native core, processor and staged Audio Unit | All three CTest targets passed in 1.31 s total |
| VST3 and Standalone | Built in Release. No DAW session or interactive launch. |
| Normal SwiftPM build | Failed locally during build-system initialization with “Unknown error parsing property list”, including a clean release attempt with the older SDK. |
| SwiftPM native build system, default CLT SDK | SwiftUI State macro implementation unavailable. |
| SwiftPM native build system, SDK 26.5 | Debug passed in 45.46 s and release passed in 65.60 s. This build system is deprecated. |
| Diagnostic programs | Completed and exposed the cases described in this report. A successful diagnostic exit means observations were collected. |

The [packaging script](../../apps/macos/script/build_and_run.sh#L26) contains an SDK fallback. This audit also supplied the native build-system flag. A successful compile does not establish that the normal packaged application launches or that signing works. Confirm the default toolchain on a clean machine with full Xcode before assigning the failure to ORAM. At this revision, the [Swift package](../../apps/macos/Package.swift) had an executable and no test target. The static UI check covers literal bindings and parser recognition only.

## Running the checks

Run from the repository root on macOS. Keep the scratch directory for any evidence you want to compare. The diagnostics use private methods to isolate specific transitions. They may need adaptation after refactors. No external provider credentials are required.

```sh
scratch="$(mktemp -d)"
export UV_PROJECT_ENVIRONMENT="$scratch/venv"
export ORAM_LIBRARY_DIR="$scratch/library" ORAM_SESSION_DIR="$scratch/sessions"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
uv sync --locked --extra dev --python 3.12
"$scratch/venv/bin/ruff" check --no-cache src tests docs/audit/probes.py
"$scratch/venv/bin/python" -m pytest -q --tb=short --durations=10 -p no:cacheprovider
node --check src/oram/web/static/app.js
"$scratch/venv/bin/python" docs/audit/probes.py > "$scratch/observations.jsonl"
```

The fake Local-unavailable case intentionally emits an engine-router warning on stderr. The script prints JSON Lines on stdout. The first [baseline](baseline.jsonl) predates the extra command and contention cases. The [extended observations](observations.jsonl) include the second run and separate push-to-talk and stale-confirmation checks. Compare functional fields first. Timing values vary with scheduling and other applications.

```sh
cmake -S plugins/oram-plugin -B "$scratch/native" -DORAM_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$scratch/native" --parallel 4 --target ORAMCoreTests ORAMProcessorTests ORAMAUSmoke ORAMVST3Smoke
ctest --test-dir "$scratch/native" --output-on-failure
cmake --build "$scratch/native" --parallel 4 --target ORAMPlugin_VST3 ORAMPlugin_Standalone

cmake -S docs/audit -B "$scratch/transport" -DCMAKE_BUILD_TYPE=Release
cmake --build "$scratch/transport" --parallel 4
"$scratch/transport/ORAMTransport"
```

The [standalone target](CMakeLists.txt) uses the existing JUCE source checkout or an installed JUCE 8.0.17 package. For a fresh, non-overdub recording the expected first impulse is zero for each size. The pinned source produced the following output.

```text
recorded=64 first_impulse=0
recorded=128 first_impulse=64
recorded=192 first_impulse=64
recorded=256 first_impulse=64
```

Swift commands used for the successful builds follow. They require the locally installed 26.5 SDK.

```sh
(
  cd apps/macos
  export SDKROOT="$(xcrun --sdk macosx26.5 --show-sdk-path)"
  swift build --build-system native --scratch-path "$scratch/swift265" -j 4
  swift build -c release --build-system native --scratch-path "$scratch/swift265" -j 4
)
```

## Interpreting the probes

| Probe family | Method | Pass condition for a fix |
|---|---|---|
| `loop` | Encode source indices in a low-amplitude stereo ramp, invert center-pan gain after reading the WAV. | Exactly 2,000 frames and zero indices misplaced. |
| `restart`, `undo_during_capture`, `second_start` | Inject actual callback frames for restart. Use mock capture for API and history transitions. | Existing captured frames and destination survive. Rejected actions leave history unchanged. |
| `confirmation`, `stale_confirmation`, `effect_after_overdub` | Exercise confirmation, replacement, then effect history in isolated fixtures. | Redo survives the prompt. A new take needs a new confirmation. Undo preserves overdub audio. |
| `reopen`, `undo_rate`, `undo_scene`, `fork`, `replace`, `lineage` | Save/load, clone, replace and restore synthetic material. | Preserve time, compatible sample rates, intended settings, scene and acyclic take ancestry. |
| `routing`, `local_fallback` | Use a real router with substitute provider and gateway. | Explicit provider policy holds even when unavailable or conflicting. |
| `direct_jobs`, `concurrent_renders`, `render_during_take` | Use barriers to force overlap and deterministic audio at completion. The output uses slot 0 for no assigned layer. | Enforce the chosen limit, exclude recording destinations and create one undo per committed placement. Replace the five-party barrier with admission counters when testing a new lower cap. |
| `level`, `pitch`, `opposite_polarity`, `transpose`, `varispeed_alias`, `tiny_cache` | Equal-peak sines, polarity reversal, 10 ms windows and cold/warm reads. | Verify the algorithm-specific targets in [Audio](AUDIO.md) and evaluate real recordings separately. |
| `callback`, `offline_8s`, `offline_120s`, `fork_120s`, `stress` | Wall-clock timings. Five measurements after warm-up for 8 s operations and three for 120 s operations. Compare forks with an equal callback count without edits. | Repeat under matched load. Inspect distributions, memory and actual device counters. |

## Remaining qualification matrix

These are proposed tests. None of the following real-world checks is claimed as completed.

| Area | Exercise | Evidence to retain |
|---|---|---|
| CoreAudio | Built-in and USB interfaces, 44.1/48 kHz, supported buffer sizes, input denied, unplug/replug, sleep/wake, output-only recovery | Recorded impulse positions, actual latency, device recovery, missing frames, xruns and writer errors |
| Live performance | 30 min at the default settings, four long layers, master recording, edits, undo, save, multiple clients, inference competition | p99.9/max callback, CPU, memory, thermal state and drop counters |
| Plug-in | AU and VST3 in supported hosts, variable buffers, automation, state recall during capture, offline bounce, multiple instances | Host versions, reference renders, saved state size and restore time |
| Audio and speech | Level-matched blind listening, real transients, wide stereo, speech under room noise, ambiguous destructive commands | Randomized preferences, artifacts, command confusion and cancellation rates |
| UI | Rendered Mac and browser at minimum and wide sizes, VoiceOver, keyboard, light/dark, reduced motion, slow/offline network | Task completion, missed states, focus order, accessibility inspection and frame traces |
| Models | Actual local weights, short and long clips, variations, edited source modes and provider-specific opt-in tests | Effective requests, real-time factor, memory, queue latency, billing and cancellation outcomes |
| Recovery | Large and old archives, partial writes, full disk, interrupted updates, signed/notarized clean install, upgrade and rollback | Checksums, surviving originals, recovery steps, launch and authentication behavior |

The review did not use real microphones, user recordings or external generation services. It is neither a security certification nor a guarantee that every supported device, combination of effects or past archive was covered.
