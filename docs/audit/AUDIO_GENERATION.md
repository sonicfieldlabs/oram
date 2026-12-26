# Audio and generation audit

25 December 2026 · Compared with `208f8e511719f371dbbe0c93212132ddaddff911` · Apple Silicon Mac

This pass covers playback, recording, edit history, listening, procedural synthesis, Stable Audio adapters and the local service, daemon effects and the native plug-in. The interface and saved plug-in state format are unchanged.

## What changed

- **Recording and playback.** Overdub mixing processes bounded chunks and avoids interpolation at integer positions at normal speed. New native takes, imports and recalled layers use the latest mute, solo, gain and pan settings at their first audible block. Changing an active voice still ramps the gain. A muted import that previously leaked 0.176042 on frame zero now starts at exact silence.
- **Edits and effects.** Repeating layers wrap the effect tail. A one-shot keeps the decay after the hit. Editing or undoing a finished hit leaves it stopped. A dry pass leaves the audio and undo history alone. Tests cover short resonant loops, delayed impulses, stereo cancellation, phaser sweeps, grain alignment, transient stretching, stutter crossings, trimming and non-finite samples. Seam repair limits the fade on an isolated attack to avoid erasing it.
- **Listening.** A bounded copy follows the playing region, reverse direction, speed, tuning and fades. The analyzer reuses spectral measurements and separates stationary energy from attacks. A steady 440 Hz test tone previously produced a voice label, 181 BPM and A major. It now yields A4 without a beat or key. A repeated half-second pulse still yields roughly 120 BPM. Source labels, keys and tempo remain estimates.
- **Generation.** The procedural generator keeps per-take seeds, including zero. Noise shaping and event timing follow the session rate. Automatic routing requires a matching capability and records which engine ran. An explicitly requested engine remains explicit.
- **Stable Audio.** The default cloud adapter uses the documented [generation](https://docs.stability.ai/api-reference/stable-audio/text-to-audio), [morph](https://docs.stability.ai/api-reference/stable-audio/audio-to-audio), [inpaint](https://docs.stability.ai/api-reference/stable-audio/inpaint) and [result](https://docs.stability.ai/api-reference/audio-results/fetch-audio-result) endpoints. Continuation masks the extension. Polling never submits a second render. A custom endpoint keeps its own multipart contract. Local MLX edits restore context outside each mask, including single-range edits. The Python backend receives floating-point audio and transfers one variation at a time. Upload cleanup only touches temporary files owned by that request.
- **Selection accuracy.** Inpainting works on the unmodified timeline. A 480,007-frame selection boundary at 48 kHz round-trips through 441,006 provider frames at 44.1 kHz. A result one provider frame shorter fails without replacing the take. A one-frame edit changes only the selected frame in the session.

## Local measurements

These are synthetic offline probes. Python times are medians of three warm calls. Peak allocations come from a separate `tracemalloc` run and exclude input creation. Each pair uses identical signals and parameters on this machine.

| Probe | Baseline ms | Revised ms | Baseline peak MB | Revised peak MB |
| --- | ---: | ---: | ---: | ---: |
| 15 s reverse overdub, 1× | 30.02 | 4.52 | 14.67 | 1.05 |
| 15 s reverse overdub, 1.5× | 46.96 | 19.58 | 14.67 | 3.15 |
| 15 s reverse overdub, 4× | 136.18 | 60.77 | 14.67 | 2.75 |
| 12 s signal analysis | 71.23 | 28.11 | 20.45 | 8.45 |
| 12 s technical listening, uncached | 121.37 | 58.01 | 20.81 | 18.44 |

The overdub probe used 48 kHz stereo float32 noise drawn uniformly from ±0.05 with NumPy seed 7356. It mixed into a cleared buffer at gain 0.7 between frames 310 and 719890, starting at phase 0 for 1× and 2.5 otherwise. The listening probe used 48 kHz stereo float32 sines at 440 Hz and 220 Hz, both with amplitude 0.17. It timed `analyze_buffer` and `TechnicalRoute._measure` directly.

The native reverb now renders damped stereo reflections and folds the decay into a loop. A one-second 96 kHz probe took about 14 ms, up from 1.5 ms. This cost is in the offline edit. Integer 2× and 4× native resampling took about half the prior time on a 960,000-frame probe.

## Verification and limits

- The original Python suite passed 1,152 tests. The revised suite passed 1,293 on both Python 3.11 and 3.12 with locked dependencies. Ruff passed. Independent review led to new Python regressions for short attacks, end-of-file conversion and single-range restoration, plus a native test for mute before first playback.
- Dashboard syntax, 29 transport tests and the offline browser smoke test passed at widths of 390, 760 and 1040 pixels. The Swift default build failed during property list parsing. The [documented Command Line Tools setup](PHASE8.md) with SDK 26.5 passed both Swift tests. Daemon reconnect and verified download fixtures passed.
- Six Release CTests passed, including staged AU and VST3 playback. ThreadSanitizer and AddressSanitizer with UndefinedBehaviorSanitizer passed for the native core using prebuilt JUCE objects. The raw CMake AU initially failed signature verification. The repository's ad-hoc signing and validation step passed for AU, VST3 and standalone.
- `ORAMCoreTests --stress` ran 8,000 callbacks each at 64, 128 and 512 frames. `ORAMCoreTests --long` ran 155,040 four-layer callbacks over an accelerated 30-minute timeline. Both probes reported zero missing frames and zero missed block deadlines.
- HTTP and model executions used fixtures. Live inference, a paid cloud render, human listening, physical device timing, production DAWs, external plug-in validators, distribution signing and notarization remain unverified. The measurements do not establish live latency or subjective quality.
