# Phase 2 · Sample-accurate playback and export

**12 December 2026 · ORAM 0.4.3 working tree · baseline `5dd0db12e53b83bdd24ded1769287f41646c0a48`**

[Plan](PLAN.md) · [Original audio findings](AUDIO.md) · [Phase 1](PHASE1.md) · [Current measurements](phase2.jsonl)

The two release-blocking playback defects passed their original reproductions. All four expected-failure exceptions have been removed. The staged plug-ins passed offline format checks. Interactive DAW and hardware qualification remain open.

| Check | Before | After |
|---|---|---|
| A1 · Export a 2,000-frame region starting at 123 | 1,488 misplaced frames in both Looper and Sampler. Output 512 read source 512. | Zero misplaced frames in either mode. Output 512 reads 635. The live integer and fractional cursors are unchanged. |
| A2 · First impulse after recording 64, 128, 192 and 256 frames | Playback offsets 0, 64, 64 and 64 | Offsets 0, 0, 0 and 0 for manual and timed stops |
| A3 · Solo and loop edges | An empty solo slot silenced an export. Python left the final sample at gain 1/N. | Only a nonempty solo counts. The enabled fade reaches zero at its endpoint in either direction. |
| A4 · Short sped-up loops | The six-frame filter raised a padding error. Filtering could include audio beyond the trim. | Lengths 1–64 pass playback and WAV export with unrelated audio on both sides. |

## Playback rules

- Regions include their first frame and exclude the end. Percentage and time markers round to the nearest sample with half-frame ties going forward. One-frame regions are valid. Coincident or reversed markers are rejected. This replaces the Python command's 1,024-frame or 20 ms minimum.
- A region edit keeps the cursor if it is inside the new bounds. Otherwise playback starts at the new origin. Reverse reads from the last included frame. Muted and non-solo layers continue to advance. A nonempty solo overrides its mute flag.
- Fades follow playback order. An N-frame fade reaches full scale N frames from its zero endpoint. Overlapping ramps use the lower gain. A one-frame loop ignores fades. Setting a nonzero fade without a loop enables a full-length loop. Disabling the loop clears its fades.
- The [Python clock](../../src/oram/audio/transport.py) counts output frames since a seek or speed or region change. [Preview and playback](../../src/oram/audio/mixer.py) share interpolation. [Export](../../src/oram/audio/export.py) starts each private voice at its region origin and ends after the longest cycle. [Filtering](../../src/oram/audio/layer.py) wraps only the selected region and checks its source, bounds and speed before reuse.
- The [native core](../../plugins/oram-plugin/Source/OramAudioCore.cpp) keeps fresh capture out of playback until Stop, primes its gain for the attack and starts playback on the very next sample, including inside a callback. An overdub adds only the current input before reading that sample. Emergency Silence immediately zeros loop gains while preserving the takes. Ordinary gain changes retain their existing smoothing.

## Independent review

Sol at High found three decimal-speed cases. The fixes were rechecked locally in both directions where applicable. Sol found no native core blocker. The final fixes have local regression coverage without a second independent review.

| Reproduction | Protected result |
|---|---|
| At 1.1×, advance 10 frames as 3 + 7 before an overdub in [1, 26) | The first 0.1 input writes 0.07 at source 12, or 14 in reverse. The following interpolated contribution is retained. |
| At 0.3×, advance 9 + 1 frames in [1, 4) with a one-frame fade-in | Frame 10 is silent, exactly as after one 10-frame callback. |
| Export 1,044 frames at 0.29× | Exactly 3,600 output frames. A 1,045-frame source still rounds up to 3,604. |

The [Python reference tests](../../tests/test_transport.py) use a scalar Hermite interpolator, an integer clock for decimal cases and sample comparisons below the limiter. They cover lengths 1, 63, 511, 512, 513 and 2,000 at 0.5×, 1×, 1.5× and 2× in both directions, as well as live edits, interrupted block sequences, long recordings and an export between real engine callbacks. The [native waveform checks](../../plugins/oram-plugin/Tests/CoreTests.cpp) use in-phase backing audio, a different take length, known monitor levels, 44.1 and 48 kHz, mono and stereo, regular and irregular buffers, muted resume and a three-frame overdub.

## Local verification

| Check | Result |
|---|---|
| Python 3.12.11 with locked development dependencies | 959 passed, including 198 transport cases. No expected failures. |
| Native Release with JUCE 8.0.17, Apple Clang 21 and CMake 4.5.1 | Six CTest cases passed, none skipped. AU, VST3 and Standalone built. |
| [AudioToolbox AU](../../plugins/oram-plugin/Tests/AudioUnitSmoke.cpp) and [JUCE VST3 host](../../plugins/oram-plugin/Tests/VST3Smoke.cpp) | Both loaded staged bundles, restored the same 197-frame processor take and verified marker timing, polarity and silence over 405 frames at 48 kHz in blocks of 1, 31, 127, 7, 128 and 111. AU used mono and VST3 used stereo. |
| Bundle checks on macOS 27.2.1 arm64 | All three staged bundles passed strict local verification after the build script's ad-hoc signing step. The VST3 module metadata is present. |
| Dashboard, updater and static checks | 12 Node fixtures passed. JavaScript syntax, the Swift verified-download fixture, Ruff and Git whitespace checks passed. |

Use the [build and test commands](EVIDENCE.md#running-the-checks) from the repository root. For a focused repeat after setup, run the following.

```sh
"$scratch/venv/bin/python" -m pytest -q tests/test_transport.py tests/test_release_regressions.py
ctest --test-dir "$scratch/native" -V -R 'native_audio_core|plugin_processor|staged_'
node --test tests/dashboard-transport.test.mjs
```

## Release limits and next work

The [offline probes](probes.py) measured 2,000 callbacks per combination of four layers, 64/128/512 frames and 1×/1.5× speed. All 12,000 completed within budget. In a separate tight loop at 64 frames, 2 of 727,993 callbacks exceeded budget during 25 forks and 8 exceeded it in the control run. Other work ran concurrently during the control. These timings are diagnostic. No physical dropouts were measured. Revisit contention under matched conditions in Phase 5.

The 17 kHz test at 2× still measures −18.07 dBFS in the first live block and −108.19 dBFS after filter preparation. Phases 5 and 6 cover cache handoff, control smoothing and further DSP work. Before distribution, exercise installed AU and VST3 builds in supported DAWs with physical I/O, automation, multiple instances and offline bounce. Check distribution signing, notarization, upgrade and rollback separately. No installed plug-in or live session was changed.

**Next recommendation** — proceed with Phase 3 using Astra at `max` and Sol at `high` for ordering and migration review. Budget 4–7 engineering days for that phase. The original remaining range for Phases 3–8 is 22–41 days. Keep that range until the archive migration and host matrix are scoped. Offline host coverage reduces setup uncertainty, while hardware and interactive testing remain outstanding.

**Rollback** — keep the previous app and plug-in builds and original session copies. Python transport, mixer, layer, history, export and marker conversion changes form one unit. The native core and processor can be rolled back separately. No session schema changed. Rerun the origin and ramp checks after any rollback, and hold any build that reintroduces a failure.
