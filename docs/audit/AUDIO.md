# Audio quality, transport and performance

[Audit home](README.md) · [Implementation plan](PLAN.md) · [Reproduction](EVIDENCE.md)

## Transport and parity

### A1 · P0 · Reproduced — exported regions lose their position after 512 frames

A stereo ramp makes each output frame identify its source. For a loop spanning source frames [123, 2123), output 0 should start at 123. The first 512 frames are correct. The next block jumps back 123 frames. **74.4% of the exported frames are misplaced** in this specific example. A file-length test passes.

| Output frame | 510 | 511 | 512 | 513 | 514 | 515 |
|---|---:|---:|---:|---:|---:|---:|
| Expected source | 633 | 634 | 635 | 636 | 637 | 638 |
| Actual source | 633 | 634 | 512 | 513 | 514 | 515 |

The [export proxy](../../src/oram/audio/export.py#L62) resets absolute position to zero. The [reader](../../src/oram/audio/mixer.py#L379) clamps the initial relative phase to zero. The [advance function](../../src/oram/audio/mixer.py#L598) instead wraps the original negative offset. A live change that moves the start beyond the cursor can expose the same disagreement. Sampler mode has the same pattern.

**Fix.** Initialize export cursors at the region start. Define an absolute-to-relative conversion once, advance from the phase actually rendered, and preserve fractional overshoot. Apply it consistently to looper, sampler, monitoring, overdub offsets, preview and offline output. Test forward/reverse, 0.5×, 1×, 1.5×, 2×, region lengths 1/63/511/512/513/2000, changing regions live and irregular block partitions. Check each sample against a simple reference, within PCM rounding. Preserve live positions across export.

### A2 · P0 for the plug-in · Reproduced — first playback starts out of phase

In the standalone [native diagnostic](transport.cpp), the left input has a single impulse at sample zero and the monitor is off. With 64-frame blocks, recorded lengths 64, 128, 192 and 256 returned the first impulse at playback offsets **0, 64, 64 and 64** respectively. This is a rotation of captured material. It was measured inside the audio core, before any sound-card or DAW latency.

[Capture](../../plugins/oram-plugin/Source/OramAudioCore.cpp#L448) grows the new layer while [mixing](../../plugins/oram-plugin/Source/OramAudioCore.cpp#L503) skips it. The [advance loop](../../plugins/oram-plugin/Source/OramAudioCore.cpp#L536) still moves its playhead. [Stop](../../plugins/oram-plugin/Source/OramAudioCore.cpp#L689) leaves that position intact.

**Fix.** Separate fresh capture from overdub and muted playback. Start fresh playback at its defined origin, including timed auto-stop. When a take ends partway through a host buffer, handle the two segments explicitly. Keep existing layer clocks running. Add a short-loop overdub test where the loop wraps inside a block. The current write-whole-block-before-read order risks playing a future input early. Test manual and timed stops, resume, reverse, mono and varying host sizes.

### A3 · P1 · Traced — live, exported and native playback disagree at edges

* The [export layer selection](../../src/oram/audio/layer.py#L379) treats any solo flag as active. The [live mixer](../../src/oram/audio/mixer.py#L219) requires nonempty solo audio. Align the predicates and test an empty solo slot next to a sounding layer.
* The [Python fade](../../src/oram/audio/mixer.py#L571) ends at gain 1/N for a forward unit-speed fade of N frames. The [native fade](../../plugins/oram-plugin/Source/OramAudioCore.cpp#L1602) ends at zero. Agree on endpoint semantics for forward, reverse and fractional positions, especially a one-frame fade.
* Python mute, solo, volume and pan can step at a block boundary. Native gains already use approximately 5 ms smoothing. Ramp ordinary controls per sample from the previous effective gain. Preserve an immediate emergency silence. Prime offline state so a new ramp does not dull every attack.
* [Seam processing](../../src/oram/dsp/safety.py#L59) can mistake a steep natural slope for a discontinuity. Compare the wrap derivative with nearby derivatives and provide an optional short loop blend. Test phase-continuous high tones, clicks, drums and deliberate hard edits. Keep one-shot transients intact.

## Signal processing

### A4 · P1 · Reproduced — speed changes have a cold-cache alias window

A 17 kHz input at 48 kHz played at 2× should have its out-of-band content heavily attenuated. The first 512-frame block measured **−18.07 dBFS RMS**. The next block after explicitly building the speed cache measured **−108.19 dBFS RMS**. The readings describe the total output level for this one test tone. A six-frame input also raised a filter padding exception. Tripling six samples yields 18, below the required length of more than 21.

[Playback](../../src/oram/audio/mixer.py#L52) falls back to the original audio until the matching buffer is ready. The [50 ms maintenance loop](../../src/oram/audio/realtime.py#L194) also handles automatic stops. One long filter can delay that work. The [filter](../../src/oram/audio/layer.py#L728) wraps the whole source even when playing a trimmed subregion. A short-buffer exception can abort the refresh pass and affect [export](../../src/oram/audio/export.py#L53).

**Fix.** Separate stop handling from filter construction. Prepare the next playable source off-thread, discard superseded work and crossfade at a block boundary. Keep the previous valid speed/source pair until ready or use a bounded band-limited reader. Include revision, effective speed, region and boundary policy in the cache. Tile tiny periodic regions sufficiently or use a safe short-input filter. Isolate failures by layer. Test cold starts, rapid sweeps, every length 1–64, and a subregion surrounded by loud unrelated audio.

### A5 · P1 · Reproduced — duration-preserving pitch shift weakens opposite edges

The one-second stereo 440 Hz fixture returned exactly 48,000 frames in both cases. Linear RMS in equal 10 ms windows shows why length alone is insufficient.

| Shift | First | Middle | Last |
|---|---:|---:|---:|
| −12 semitones | 0.17916 | 0.18023 | 0.00037 |
| +12 semitones | 0.00083 | 0.17660 | 0.17435 |

[Time stretch](../../src/oram/dsp/stretch.py#L61) pads, transforms and crops. [Pitch](../../src/oram/dsp/pitch.py#L52) resamples and forces the output length. Trace analysis-center and synthesis-center alignment through the ratio and resampler delay. Verify using impulses at known offsets before changing crop math. Compare shared stereo phase/peak tracking and transient resets on drums and wide ambience. For long files, process bounded frame batches with overlapping state instead of retaining all complex spectra at once. Keep an A/B path to the current sound.

### A6 · P1 · Reproduced — analysis can confidently report an octave error

An 880 Hz sine at 48 kHz came back as **440.367 Hz, A4, confidence 0.999911**. At 44.1 kHz it came back as 882 Hz, A5. [Pitch detection](../../src/oram/ears/musical_features.py#L121) picks the global autocorrelation maximum at an integer lag. A later multiple can be better aligned. A 1 kHz stereo signal with opposite polarity returned zero pitch yet a 999.8 Hz spectral centroid. The musical downmix cancels where [technical analysis](../../src/oram/ears/analyzer.py#L193) has a fallback.

**Fix.** Evaluate the earliest strong local peak with parabolic refinement or a normalized difference estimator. Check competing octave hypotheses and return uncertain for noisy or polyphonic frames. Share a polarity-aware input policy and report mono compatibility separately. Test a semitone sweep at both rates, missing fundamentals, harmonics, vibrato, noise, silence and anti-phase. Track cents, octave errors, confidence calibration and downstream prompt tags.

### A7 · P1 · Reproduced and traced — generated material varies in perceived level and timing

The [normalizer](../../src/oram/engines/normalizer.py#L55) explicitly uses RMS as a proxy. With equal-amplitude one-second stereo tones, integrated measurements after normalization were **−14.63 LUFS at 60 Hz, −11.05 at 1 kHz and −7.71 at 6 kHz**. The 6.92 LU spread illustrates the difference between RMS and weighted loudness. These fixtures exaggerate a frequency dependence and do not predict the average spread on music.

Use separate policies for raw source, timed loops, one-shots and preview. Preserve intentional silence and exact timing on loops. Offer offline integrated loudness with a documented short-clip fallback, bounded gain and oversampled true-peak measurement. Reuse the existing loudness dependency. Preserve the original file and store gain metadata so normalization remains reversible. Consolidate [FFT conversion](../../src/oram/engines/normalizer.py#L82) with the [polyphase path](../../src/oram/audio/resample.py#L61) after testing exact lengths, group delay, passband and nonperiodic edges.

### A8 · P1 · Traced — generated edits can click or silently add nothing

[Inpaint and continue](../../src/oram/command/router.py#L974) copy samples at exact borders. A mismatch may click. Continue slices the render after the original length, so a too-short render can return only the original. Validate the provider contract for a full render versus an extension. Require actual new frames. Blend only inside the allowed range, merge overlaps, handle short selections and preserve every untouched source sample. Test DC offsets, level differences, adjacent selections, short output and stereo coherence.

## Performance evidence

Apple M1 Max, Python 3.12.11, 48 kHz. Four stereo layers, prebuilt caches, 100 calls discarded and 2,000 measured per row. Times in milliseconds. The first run is [baseline.jsonl](baseline.jsonl). The [repeat](observations.jsonl) includes a separate stress test. These are elapsed function calls in a tight loop without hardware pacing, model inference or a master writer.

| Frames | Speed | Time available | Median | p99 | Max | Repeat p99 | Repeat over budget |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1× | 1.333 | 0.129 | 0.137 | 0.238 | 0.164 | 0 |
| 64 | 1.5× | 1.333 | 0.130 | 0.137 | 0.145 | 0.396 | 3 |
| 128 | 1× | 2.667 | 0.138 | 0.148 | 0.240 | 0.148 | 0 |
| 128 | 1.5× | 2.667 | 0.138 | 0.151 | 0.507 | 0.145 | 0 |
| 512 | 1× | 10.667 | 0.198 | 0.208 | 0.376 | 0.205 | 0 |
| 512 | 1.5× | 10.667 | 0.198 | 0.208 | 0.293 | 0.210 | 0 |

All six rows had zero overruns on the first run. The repeat's worst 64-frame call was 5.577 ms. There were no callback exceptions. **Prioritize long stalls and contention over reducing the average by a few microseconds.**

### F1 · P1 · Measured — large copies compete with the callback

[Fork](../../src/oram/audio/layer.py#L622) copies 46,080,000 bytes for 120 s of stereo float32 while holding the source lock. Across two sets of five forks the measured hold was 0.925–1.203 ms. A 64-frame callback has 1.333 ms for all work. It acquires layer locks during both [solo detection and mixing](../../src/oram/audio/mixer.py#L219).

In a separate tight loop, 358 of 113,599 calls exceeded that budget during 25 repeated forks, versus 85 of 113,599 with no forks. The fork run also briefly has a second playing layer. Its p99 was 0.255 ms versus 0.123 ms. The control had the larger maximum, 90.30 ms versus 45.81 ms. Scheduling, allocation and the GIL can all contribute. This comparison motivates profiling and cannot attribute every miss to a lock or establish a dropout rate.

**First optimization.** Capture an immutable reference and settings under the lock, share read-only samples until a write or copy outside the lock, then publish with a revision check. Prefer a block-stable playback snapshot. Avoid locks spanning buffer-sized work. Add counters for callback duration, underflow, overflow, missed state acquisition and writer drops. Drain those counters elsewhere.

### F2 · P1 · Traced — native contention can skip a block

A failed [try-lock](../../plugins/oram-plugin/Source/OramAudioCore.cpp#L433) returns monitored input only. Playback, recording and cursor advancement are skipped. The native lock tests are useful but cannot establish that a busy editor never causes a miss. [State serialization](../../plugins/oram-plugin/Source/OramAudioCore.cpp#L1281) also deserves a coherent-stereo test while capturing. Track misses with a counter, keep render state audio-thread-owned and pass bounded control changes at block boundaries. Stress save, host recall, import and undo while checking recorded impulse counts. Never wait for the editor on the audio thread.

### F3 · P2 · Optimization candidates in measured order

| Operation | Input | Median, first / repeat | First change to evaluate |
|---|---|---:|---|
| 2× filter | 120 s | 301.04 / 299.48 ms | Separate worker, coalesce speed changes, cap cache bytes. |
| Pitch +7 | 8 s | 140.09 / 134.81 ms | Bound STFT batches and reuse spectra/scratch. |
| Phaser | 8 s | 125.06 / 128.99 ms | Fuse coefficient and stage processing while carrying state. |
| Technical listening | 8 s | 112.42 / 109.26 ms | Reuse frames, spectra and onset envelope by revision. |
| Distortion | 8 s | 77.55 / 77.67 ms | Profile oversampling and redundant full-buffer sanitation. |
| Chorus | 8 s | 28.12 / 28.50 ms | Keep as a control. Optimize only if longer material warrants it. |
| 512-point peaks | 120 s | 10.45 / 11.24 ms | Chunk RMS calculation and cache a multiresolution waveform. |

* [Phaser](../../src/oram/dsp/phaser.py#L49) dispatches 36,000 small filter calls for 8 s at 48 kHz, 128 frames, six stages and two channels. Compare a compiled loop or stateful kernel against the existing output and modulation spectrum.
* [Waveform RMS](../../src/oram/service/runtime.py#L219) creates a float64 square temporary of about 92 MB for one 120 s stereo clip. Stream reductions in bounded chunks. Profile simultaneous waveform requests, effects and retained history with peak resident memory.
* [Mixer](../../src/oram/audio/mixer.py#L483) can bypass cubic interpolation at integer unity playback. Benchmark contiguous slices with explicit wrap segments. Reuse a threshold mask in the [limiter](../../src/oram/audio/mixer.py#L705). Replace per-block [writer copies](../../src/oram/audio/master_recorder.py#L66) with a bounded pool of owned blocks if measurements justify it. Keep ownership until disk I/O completes.
* Avoid recomputing the same analysis across [technical](../../src/oram/ears/analyzer.py#L67) and [musical](../../src/oram/ears/musical_features.py#L446) passes. Cache compact results by revision, region, rate and parameters. Use streaming windows for longer sources. Keep effects, model inference and disk I/O outside the callback.

**Decision rule.** Measure CPU time, peak memory, p99.9, maximum, missed blocks and sample differences before and after each change. Keep the simpler implementation if no repeatable benefit emerges. Consider moving only the measured hot kernel to native code after addressing contention.
