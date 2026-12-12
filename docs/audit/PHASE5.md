# Phase 5 · Continuous playback, capture and client performance

**12 December 2026 · ORAM 0.4.3 · starting checkpoint `6d23933`**

[Delivery plan](PLAN.md) · [Audio findings](AUDIO.md) · [Client findings](PRODUCT.md) · [Raw measurements](phase5.jsonl) · [Python harness](phase5.py) · [Native harness](../../plugins/oram-plugin/Tests/CoreTests.cpp)

**Local result.** The revised native core retained every numbered input sample in 72,000 contested callbacks. Playback at 1× costs less CPU, and the sampler starts at the intended pitch without an unfiltered first block. Hardware qualification is still open. The highest unrestricted save workload used more memory, and the 30-minute workloads ran offline.

## What changed

- **Native loop playback and recording.** The audio thread owns the playhead, smoothed gains, capture position and timed stop. At a block boundary it accepts a complete set of controls. It returns progress in a separate three-buffer exchange. The control thread waits for a previous reader before freeing its samples. The audio thread does not wait for an editor lock or drop the block on contention. A fresh take exposes its completed prefix. Live overdub saves preserve the original stereo samples of each 32-frame group before its first change during a save. The normal host stream writes in tiles. The host state format stays the same.
- **Python recording and playback.** The mixer holds a layer lock for the source reference, parameters and playhead advance. It releases the lock before interpolation, fades and mixing. Integer-phase 1× playback uses direct circular copies. Recording finalization prepares the audio outside the edit lock and checks the reservation again at publication. Silence during finalization keeps the take muted. Emergency Stop requests a master writer drain without waiting for the disk. The completed result remains retrievable. Stream diagnostics expose callback count, longest duration, deadline overruns, input overflow, output underflow, capture misses and writer drops.
- **Speed changes.** Timed Stop and speed preparation have separate workers. Each slot retains at most one filtered region of at most 64 MiB. A new take, speed or loop range supersedes obsolete work. A failure on one slot leaves the others usable. While waiting, or above the size cap, the mixer filters a periodic section using the same sixth-order, forward/backward Butterworth response. The FFT workspace is bounded independently of take length. The uncached path costs more than a prepared read, especially at extreme transpositions.
- **Long recordings and listening.** Waveform RMS uses tiles of 65,536 scalar samples. Concurrent requests for the same slot share work. Technical listening reuses up to 32 reports keyed by exact audio content, shape, dtype and rate. Callers receive independent results. This cache excludes provider calls. Changes to the sound of pitch, phaser and other effects remain in Phase 6.
- **Client updates.** Each service shares an on-demand state sample across ready clients at about 12 Hz. Clients requesting `?meters=1` receive a full initial state, structural changes, a full heartbeat every ten seconds and small updates for levels, playheads and master time. Existing clients keep receiving full states. Callback count and high-water duration refresh on full states. Errors and misses trigger structural updates. The Mac store avoids sorted JSON comparisons. The dashboard coalesces drawing and skips hidden or unchanged work.

## Measurement protocol

Apple M1 Max, 32 GB, macOS 27.2.1, arm64, Python 3.12.11, NumPy 2.5.5, SciPy 1.18.1 and SoundFile 0.14.0. The comparison uses the same fixtures on the Phase 4 source and the revised code, three alternating runs at 48 kHz. Native tests use the same Release harness and JUCE objects with allocator instrumentation disabled for timing. The normal CTest build keeps the audit enabled. Measurements use synthetic callbacks running as fast as possible with no device or host scheduling. A deadline miss counts a measured callback longer than its own frame interval. Missing audio and a late callback are separate failures.

Unless otherwise stated, percentiles and CPU are the median of the three per-run values. Maxima and resident memory are the worst of all three. Counts are totals. MB is decimal. The Python rows use process CPU time including concurrent work and hashing. Native rows use process CPU time across audio and control threads. RSS is the process high-water mark, cumulative across the Python workload in each launch. The operation-specific memory results below use separate allocation traces.

## Native capture under continuous edits and saves

The fixture numbers each stereo input frame with opposite signs and checks the returned take. A constant backing layer must be audible on the first sample of every block. The other thread repeatedly changes pan, reads state and saves the session. Each row covers three runs of 8,000 callbacks. The three miss counts are in run order.

| Frames | Build | Skipped blocks per run | Missing frames | Saves | p99.9 µs | Max µs | CPU ms | RSS MB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | Before | 4,422 / 3,513 / 3,604 | 738,496 | 52 | 1.83 | 24.29 | 4.23 | 16.0 |
| 64 | Phase 5 | 0 / 0 / 0 | 0 | 168 | 2.71 | 25.62 | 8.27 | 18.7 |
| 128 | Before | 1,115 / 1,195 / 1,155 | 443,520 | 26 | 4.83 | 12.21 | 11.21 | 30.7 |
| 128 | Phase 5 | 0 / 0 / 0 | 0 | 153 | 4.96 | 21.92 | 15.11 | 31.1 |
| 512 | Before | 3,092 / 3,067 / 3,066 | 4,723,200 | 39 | 7.54 | 32.12 | 31.24 | 83.2 |
| 512 | Phase 5 | 0 / 0 / 0 | 0 | 147 | 9.25 | 19.79 | 57.60 | 104.8 |

The previous core skipped **24,229 of 72,000 blocks** and lost **5,905,216 input frames**. Phase 5 skipped **zero** and matched every numbered input sample. Both builds met the timing deadline on every call. A fast return used to hide a silent block. The earlier build is expected to fail the continuity assertion after it prints its measurements.

The revised core did more work. It captured the whole take and finished 468 host saves against 117 previously. Under unrestricted saving at 512 frames, peak resident memory grew by 21.6 MB and CPU rose by 26.36 ms per run. This test fixes callback count and input, while the two builds save different amounts of audio. A separate equal-size save of four 30-second stereo takes plus seven frames each, during an overdub, produced identical 46,080,392-byte payloads in every run (FNV-1a 11059923982765093185). Peak RSS was 110.969 MB before and 111.067 MB after. The small increase and the larger contention peak remain visible in the data. The no-memory-regression goal still needs evaluation in a host.

**Matched edit and save cost.** A second control fixes the work as well as the content. Each run processed 512 blocks of stereo overdub, made 512 pan changes and state reads, and wrote eight full host states in sequence. All six runs emitted the same 368,643,136 bytes with the same aggregate FNV-1a digest (14171941423955500181). Median process CPU for processing and saving, excluding hashing, fell from 36.81 to 35.73 ms. Peak process RSS fell from 433.8 to 111.2 MB. This includes allocator behavior across repeated stream allocations. It measures a fixed sequence separately from concurrent capture and does not establish a leak or guarantee the same memory savings in a host.

## Python callback under waveform work

Four trimmed stereo layers, two reversed, one with fades, plus live input to an overdub ring. Each run warms up for 100 callbacks and then measures 4,000 with a competing thread computing 24 waveforms. Both speeds use prepared sources here. The table reads **before → Phase 5**.

| Frames · speed | p50 µs | p99 µs | p99.9 µs | Max µs | CPU s | RSS MB |
|---|---:|---:|---:|---:|---:|---:|
| 64 · 1× | 134.8 → 50.2 | 291.1 → 90.2 | 826.2 → 182.3 | 1715.6 → 543.3 | 0.591 → 0.220 | 103.6 → 108.2 |
| 64 · 1.5× | 136.5 → 139.4 | 302.3 → 273.0 | 783.9 → 516.8 | 1705.9 → 609.5 | 0.594 → 0.615 | 235.8 → 233.5 |
| 128 · 1× | 143.1 → 51.0 | 288.5 → 122.1 | 828.9 → 242.1 | 1385.4 → 1698.5 | 0.620 → 0.230 | 239.9 → 241.1 |
| 128 · 1.5× | 143.5 → 144.2 | 294.0 → 281.9 | 800.5 → 560.8 | 2050.0 → 1825.3 | 0.615 → 0.631 | 243.2 → 245.4 |
| 512 · 1× | 201.5 → 61.8 | 338.1 → 173.0 | 1789.3 → 430.4 | 2794.0 → 563.9 | 0.861 → 0.284 | 259.6 → 261.9 |
| 512 · 1.5× | 204.2 → 203.5 | 355.7 → 370.9 | 1490.3 → 865.6 | 2668.7 → 1186.2 | 0.870 → 0.868 | 260.9 → 262.6 |

- Input samples and output SHA-256 hashes matched for every corresponding workload. There were no missing frames or callback exceptions. The baseline missed four full deadlines at 64 frames, one at 1× in each of runs 1 and 2, and two at 1.5× in run 3. The revised code missed none.
- The half-interval targets were 667, 1,333 and 5,333 µs. The baseline exceeded half an interval 114 times at 64 frames and three times at 128. Two revised calls exceeded half an interval, both at 128 frames (1.825 ms at 1.5× in run 1 and 1.698 ms at 1× in run 3). The unity rollback also crossed half an interval twice at 128 in run 2. Every revised p99.9 was inside the target.
- At 512 frames and 1× the median callback fell by 69% and p99.9 fell by 76%. Turning the direct copy off gave medians of 133.7, 143.9 and 201.0 µs at 64, 128 and 512 frames. The samples stayed identical. At 1.5× the median changed little and p99.9 improved at all three sizes. CPU rose slightly at 64 and 128. The 512-frame p99 increased by 15.2 µs. That path still uses cubic interpolation.
- RSS for the first 64-frame case rose by 4.7 MB. The high-water mark through the matched master recording rose from 261.1 to 262.9 MB. This includes Python dependencies, buffers and touched pages. The individual workloads do not start with fresh processes.
- With master writing instead of waveform work, the matched 512-frame callback p99.9 fell from 562.1 to 323.8 µs. Maximum duration fell from 2,070.7 to 511.8 µs. CPU fell from 1.140 to 0.489 s. All six 2,048,000-frame float WAVs matched their callback streams exactly with no drops.
- A separate three-pair experiment reused preallocated blocks on the master writer queue. All 12,000-block runs were lossless. Median CPU rose from 1.243 s to 1.253 s and the pool cost more CPU in every pair. The prototype was removed. The historical rows are labelled `pool-0` and `pool-1`.

## First sound after a speed change

The test uses the same starting sample for cold and prepared playback. Values include the mixer's centre pan. The source is a 0.25-amplitude sine at 48 kHz. Lower residual level means better rejection of the tone that would fold into the audible band.

| Input and speed | Previous first block | Revised first block | Prepared reference |
|---|---:|---:|---:|
| 17 kHz at 2× | −18.07 dBFS | −108.20 dBFS | −108.20 dBFS |
| 2 kHz at 16× sampler | −18.07 dBFS | −59.43 dBFS | −59.43 dBFS |

Cold and prepared checks also cover trimmed loops, fractional positions, reverse, fades, lengths 1–64 and sampler ratios up to 2,048×. These compare samples within a small numerical tolerance. Uncached extreme transpositions can exceed a block budget. They have a separate activation policy and timing fixture below.

For a harder timing test the mixer ran four uncached 7.92× layers for 1,000 calls per size, three times. The first prototype loaded NumPy FFT functions lazily and exceeded the 64-frame deadline once in each process (3,452, 3,426 and 3,458 µs, retained as `lazy-fft`). Resolving the import at startup reduced the first 64-frame calls to 637, 499 and 503 µs. Final p99.9 values were 503, 565 and 1,200 µs at 64, 128 and 512. Maxima were 637, 614 and 1,314 µs. There were no half or full interval misses. This isolates the mixer from device I/O and writer work.

### Sampler cases from the independent review

The additional matrix starts a new process for each ratio and measures 16 callbacks at 44.1 kHz. Both cases use a 4,093-frame stereo loop with 73 Hz and 2,011 Hz components. The tests compare emitted samples against an offline periodic render and reject silent results. Setup includes engine construction and filter preparation outside callback timing.

| Case | Deadline | Misses before, by run | Revised misses | First callback, median | Worst revised callback | Revised setup, median |
|---|---:|---:|---:|---:|---:|---:|
| Four voices at 64×, 64 frames | 1.451 ms | 6 / 6 / 3 | 0 / 0 / 0 | 1.840 → 0.226 ms | 0.367 ms | 2.29 ms |
| One voice at 2,048×, 512 frames | 11.610 ms | 16 / 16 / 16 | 0 / 0 / 0 | 96.292 → 0.142 ms | 0.198 ms | 0.79 ms |

All revised blocks matched the offline reference exactly. The first comparison is the intermediate build reviewed by Sol, which filtered those ratios on the audio thread. Ratios above 8× now require a prepared source for live output. A late edit or undo without a ready source holds that voice at its onset until the worker publishes the matching audio. A pending solo does not silence the backing voices. Preparation failure is logged and retried. The take remains intact. An oversized high-ratio region uses a smaller periodic grid under the 64 MiB cap. Its cutoff also respects the smaller grid's Nyquist frequency. Very long sources can lose bandwidth if the grid itself is the limit. The full source and transport coordinates are preserved.

## Long files and client updates

| Operation | Before | Phase 5 |
|---|---:|---:|
| 120 s stereo, 1,024-point waveform | 29.00 ms, 92.25 MB peak | 26.78 ms, 1.17 MB peak |
| 120 s stereo, prepared 2× filter | 307.79 ms, 276.88 MB peak | 328.98 ms, 54.42 MB peak |
| Technical report, eight seconds, first call | 105.25 ms | 107.92 ms |
| Same report, repeat | 101.25 ms | 3.01 ms |

The waveform, filter and report hashes matched. The background filter took about 7% longer in exchange for less temporary memory and the ability to abandon superseded work between tiles. The report cache retains small results for contiguous inputs up to 16 MiB. It does not retain the input audio.

The client fixture simulates 240 ticks over 20 seconds at 12 Hz, with the same four populated layers. It measures server-side state construction, filtering, serialization and payload bytes. A slow client receives structural changes relative to its own last sent state.

| Clients | Idle CPU ms | Idle bytes | Moving CPU ms | Moving bytes |
|---:|---:|---:|---:|---:|
| 0 | 0.06 → 0.06 | 0 → 0 | 0.11 → 0.12 | 0 → 0 |
| 1 | 75.62 → 62.57 | 13,736 → 12,584 | 74.81 → 63.99 | 1,649,120 → 82,880 |
| 4 | 298.55 → 63.81 | 54,944 → 50,336 | 298.31 → 65.31 | 6,596,480 → 331,520 |

The largest simulated tick fell from 1.66 to 0.58 ms. No tick exceeded 16 ms. The fixture excludes the socket transport, thread scheduling and client rendering. Mac and browser main-thread timings require a rendered client.

## Default 30-minute audio workload

Four layers, 44.1 kHz, 155,039 full 512-frame callbacks and one 32-frame tail, 79,380,000 frames per engine. This is accelerated offline playback. The Python fixture writes the master bus. The native fixture exercises ongoing pan and state reads and checks both channels of every output frame.

| Engine | p99.9 µs | Max µs | CPU s | RSS MB | Result |
|---|---:|---:|---:|---:|---|
| Python master | 563.12 | 9,535.38 | 19.75 | 106.6 | WAV SHA-256 matched, zero drops, errors or late callbacks |
| Native | 12.38 | 29.21 | 1.90 | 8.4 | Zero incorrect output frames or late callbacks |

Both p99.9 values are inside the proposed half-block budget of 5,805 µs for full blocks. Five Python callbacks took more than half their individual interval. The worst occupied 82% of a 512-frame block. This warrants a paced run under competing disk activity. Neither run measured a physical input, a wall-clock half hour in a DAW or round-trip latency. The short numbered-input trials above exercise capture separately.

## Review and regression checks

Sol reviewed native concurrency and stress evidence at XHigh. The first review stopped after an automated safety flag. A fresh review completed against `1cf0e8e`, with a separate check of the host-save repair at `81d2e67`. Astra reproduced the findings and made the following fixes. The final sampler changes and additional measurements were verified locally by Astra.

| Failure or concern | Fix and test |
|---|---|
| Moving pan while copying audio touched JUCE's internal cleared flag | Control publication obtains read pointers. Only capture admission obtains write pointers. A concurrent copy and pan test and a separate ThreadSanitizer run passed. |
| Stop immediately followed by Overdub attenuated the first transient by roughly 48 dB | The render state keeps the newly primed gain. Manual playback, immediate overdub, timed completion and overdub after one playback block all produced 0.08838835 on the first sample of the probe. |
| Grouped undo could expose a partial mix | Recording closes before any group member changes. A scheduled intervention measured 0.265162 before and during the transition, then zero. Sol's numbered redo recovered all 5,696 frames. |
| Host Save could restore matching stereo channels at the wrong cursor | Preservation starts before the first stream write. The first affected audio block anchors all cursors. A deliberately delayed stream restored frame 16 while the live voice reached 32. Repeated full and partial lap tests compare every stereo frame to the saved cursor. Sol independently confirmed the fix with a different interleaving. |
| Unprepared high sampler ratios exceeded callback budgets | Startup, archive recall, overdub and effect publication prepare the new source ahead of playback. Tests verify onset, remaining voices, reverse, fractional positions, archive restore and the cache cap. The timing fixture compares all 16 output blocks with offline filtering. |

All 1,115 Python tests, 16 dashboard fixtures and six native CTest targets passed, including processor, staged AU and VST3 checks. All 280 focused transport and audio tests also passed with both Python optimizations disabled. Ruff and the whitespace check passed. Swift Debug and Release used the [documented SDK workaround](EVIDENCE.md). The verified-download fixture and authenticated daemon replacement with meter delivery passed. Thirty consecutive native core runs passed with the cursor tests. ThreadSanitizer covered the core and synthetic tests with ordinary prebuilt JUCE objects. Allocator instrumentation ran separately. These checks do not establish hard real-time behavior.

## Reproduce the measurements

Run from the repository root in the locked Python environment. Use a temporary build and session directory, no audio device and no provider credentials. For the baseline use the current harnesses on the source at `6d23933`. The Python harness chooses the source using `PYTHONPATH`. Run the two builds in alternating order and save each JSON line. The historical `unprepared` sampler rows use `1cf0e8e`. The historical `lazy-fft` rows precede the eager import.

```sh
export PYTHONPATH="$PWD/src"
for run in 1 2 3; do
    python docs/audit/phase5.py current "$run"
    python docs/audit/phase5.py current "$run" --clients
    python docs/audit/phase5.py current "$run" --cold
    python docs/audit/phase5.py current "$run" --sampler 64
    python docs/audit/phase5.py current "$run" --sampler 2048
    ORAM_FAST_UNITY=0 python docs/audit/phase5.py rollback "$run" --unity
done
python docs/audit/phase5.py current 1 --alias
python docs/audit/phase5.py current 1 --long --rate 44100

build=$(mktemp -d)
cmake -S plugins/oram-plugin -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DORAM_BUILD_TESTS=ON -DORAM_LOCK_AUDIT=OFF
cmake --build "$build" --target ORAMCoreTests -j 4
for run in 1 2 3; do
    for n in 64 128 512; do
        /usr/bin/time -l "$build/ORAMCoreTests" --stress "$n"
    done
    /usr/bin/time -l "$build/ORAMCoreTests" --save-size
    /usr/bin/time -l "$build/ORAMCoreTests" --save-edits
done
/usr/bin/time -l "$build/ORAMCoreTests" --long
```

For regular native tests use a second build with the default lock audit enabled, build all targets and run `ctest --test-dir "$build" --output-on-failure`. The timing commands assume the macOS single-configuration CMake generator. A long Python run writes a temporary stereo float WAV of about 635 MB. The Python master hash covers raw float samples after decoding the WAV.

## Rollback and release checks

- Set `ORAM_FAST_UNITY=0` before launch to use the cubic reader at 1×. Set `ORAM_FAST_FILTER=0` to disable NumPy FFT output reuse while retaining anti-alias filtering. NumPy 1.x automatically takes that path. Omit `?meters=1` to receive full state frames.
- Retain the prior plug-in bundle for rollback. There is no live switch to the old audio ownership model. Rolling back to `6d23933` also reintroduces its lost-block behavior. Run host trials on copies of projects.
- **Release qualification remains open.** Run a paced 30-minute trial on a nominated Mac and interface at 44.1 kHz and 512 frames. Use four live voices, numbered loopback capture, master recording, host saves, recall, undo and active clients. Require p99.9 below half an interval, zero missing or misplaced frames, zero writer drops and no callback failures. Log all deadline misses, driver overruns, peaks and sustained CPU and RSS. Repeat at 64 and 128 frames. Measure actual round-trip latency by recording and correlating a known output impulse with the returned input. No physical loopback latency was measured here.
- Exercise AU and VST3 in production hosts under memory pressure. Monitor first writes to reserved overdub pages, slow or non-seekable host streams, and old project recall. The generic stream path buffers a complete take. Inspect idle and moving client main-thread times and hidden-view CPU in a rendered dashboard and Mac app. Use a level-matched listening pass before choosing any Phase 6 sound changes.
