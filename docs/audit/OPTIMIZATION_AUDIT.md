# Optimization audit (Phases A–F)

28 December 2026 · `origin/main@932ce95` (including PR #35 Auditum Record) → `improve/oram-audit-optimizations` · source version 0.4.3 · Apple M1 Max (32 GiB, macOS 27.3)

This pass audits and optimizes ORAM across six phases (Phases A–F) plus a follow-up cross-provider pre-push audit (Astra `gpt-6.3-astra`, `xhigh`) without adding new product features or altering `src/oram_sa3_server/vendor/`: `121 files changed` relative to `origin/main@932ce95`.

## Scope and verified invariants

Key guarantees established in [Phases 0–8](README.md), [PR #34](AUDIO_GENERATION.md), and PR #35 (Auditum Record) were verified against the automated regression suites below (hardware audio devices, DAW hosting, and live PyTorch inference remain outside local automated qualification):

- **Wait-free JUCE core ownership.** `OramAudioCore` keeps its double-buffered commands, triple-buffered progress exchange, `retireReader()`, and `FrozenOverdub` atomic COW snapshots; `process()` stays wait-free, lock-free, and allocation-free (`ORAM_LOCK_AUDIT=ON`: 0 heap changes under `stateLock`).
- **Master recorder without block pooling.** `MasterBusRecorder.write()` keeps `.copy()` rather than adding a preallocated block pool, honoring the [Phase 5](PHASE5.md) measurement that pooling regressed CPU; only lock acquisition became non-blocking.
- **JUCE placement detach semantics.** `Cancel placement` in `OramDaemonClient` continues to detach locally without calling `/jobs/{id}/cancel` on a shared generation job.
- **Zero paid-POST retries.** Cloud gateway requests route through `bounded_request()` (`httpx.Client.stream` / `AsyncClient.stream`) with no automatic replay on ambiguous timeouts.
- **Bytecode suppression.** `PYTHONDONTWRITEBYTECODE=1` stays enabled across daemon and macOS app launch paths, including the `.oram-stamp` direct-venv fast path.
- **Compatibility & Auditum Record preservation.** Public runtime/daemon exports (`status_for_message`, `find_available_port`), full uncapped authoritative `session.commands` journal for Auditum provenance (`auditum_bridge.py`), Phase 3 strict `SessionHistory` `max_bytes` hard cap, Phase 6 full-timeline continuation source-frame preservation, lock ordering, transactional staged session saves, and the saved plug-in state format remain unchanged.

## Summary of changes (Phases A–F)

- **Phase A — Audio, DSP & JUCE Core (`2f170f6`).**
  - *JUCE `OramAudioCore`:* Fixed overdub read-before-write causality (eliminating input bleed at `inputMonitor == 0` and +3.5 dB double-monitoring at `inputMonitor == 1`), lowered `sincPassband` from `0.97` to `0.90` for near-Nyquist alias rejection (`< 1e-3` RMS), capped `filterLoop` warmup to `min(warmup, 2.0 * rate)` with `-10.0` and exact DC steady-state `zi`, and added Python-parity wait-free 0.95 / 150 ms master peak limiting, C1 rational overdub soft ceiling above 0.95, and ~5 ms outgoing-tail swap-fade crossfading.
  - *Python real-time audio:* Lazy-allocated `MixerWorkspace` FFT scratch sized to `LIVE_FILTER_LIMIT=8.0` instead of `_MAX_SPEED=2048` (cutting eager 512-frame footprint from 5.82 MB to 66.5 KB), added float32 `limiter_scratch` and `poly_c` (collapsing 9 Catmull-Rom passes), moved `swap_buffer` crossfade tail rendering outside `layer._buf_lock`, locked `mute()` and deterministic slot-ordered `solo()`, switched `MasterBusRecorder.write()` to non-blocking `acquire(blocking=False)` with dropped-frame accounting, closed and nulled dead streams in `RealAudioEngine._recover_device_loss()`, and added fast-path `Inf`/`NaN` sanitization across `Mixer`, `RealAudioEngine`, `resample`, `stretch`, `pitch`, `fades`, and `reverse`.
  - *Offline DSP:* Honored `loop=True` on default Butterworth `lowpass`/`highpass` via circular settling padding, added a circular ~10 Hz DC blocker after `warm` distortion and linear dry/wet mixing for phase-coherent `distortion` and `bitcrush`, added `loop=True` wrap and chunked float32 4-point Catmull-Rom interpolation in `modulated_delay_read`/`chorus`/`flanger`/`spatial_wide`, batched stereo 2D `feedback_comb`/`allpass_diffuser` in `reverb`, tuned `oversampled` to a cached 49-tap Kaiser FIR (`β=6.0`, `>55 dB` alias rejection), and snapshotted `(buffer, sample_rate)` under lock in `export_stem()`.
- **Phase B — Startup & Event-Loop Unblocking (`183541b`, `f571fd7`).**
  - *Python startup:* Lazy-imported `MockSoundGenerator` (`scipy`) in `runtime.py`, added PEP 562 `__getattr__` lazy exports in `oram.service` and `oram_daemon`, removed eager `httpx` imports in `jobs.py` and `image_to_audio.py`, and extracted standalone `test_provider_credential()` in `oram_security/credentials.py`.
  - *Async unblocking:* Wrapped all 8 synchronous `oram_daemon` routes and 6 synchronous `oram.web` routes in `asyncio.to_thread(...)`, removed redundant inner `mutate_lock` blocks in `@_control_change`, converted `BearerAuthMiddleware` to pure ASGI, and handled WebSocket `fader` frames inline while queueing slow commands on a per-socket `asyncio.Queue` worker.
  - *macOS startup & rendering:* Removed duplicate boot `loadMetadata()`/`health()` calls via `refreshAll(preloadedHealth:)`, parallelized boot fetches (`providers`, `devices`, `credentialStatus`, `sessions`, `waveforms`) with `withTaskGroup`, deferred `refreshLibrary()` off boot, gated `refreshSessions()` to session-mutating commands, batched 512 waveform bars and 3 grid lines into single `Path`/`stroke` calls, isolated hover `hint` (`HintState`) and `PromptModule` local `@State`, and added structural `Equatable` on `EngineState`/`LayerState` to skip identical 10 s heartbeats.
- **Phase C — Security, Persistence, Grammar & Listening (`183541b`, `2f170f6`, `2bdd562`).**
  - *Security & credentials:* Confined `OramLibrary.reveal()` and `runtime.stable_audio_render()` `init_audio_path` to allowed roots (HTTP `403` on escape/symlink, consistently mapped via `_ok_or_400`/`_respond`), cached macOS Keychain `Security`/`CoreFoundation` ctypes handles under lock with `has_secret(include_password=False)` and `finally:` cleanup, synchronized `refresh_provider_credentials()` with `_cred_lock` and rebuilt `self.gateway` in `refresh_engines()`, added fal.ai key redaction, added `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and restrictive CSP (`frame-ancestors 'none'`) in `web/server.py`, and fixed HTTP 404/400/413/409 error mappings on `/export`, `/layer/upload` (streaming cap), and `/stable-audio/render`.
  - *Persistence, sync & grammar:* Blocked leading-dot session names in `archive/safety.py`, cached unreadable `.*.previous` folders by `(name, mtime_ns)`, enabled SQLite WAL + `PRAGMA user_version` + `(N, 1)` mono upmix + single-transaction `set_favorite`/`set_tags`, synchronized `layer_state()`, `LocalOramService.state()`, `SessionHistory` (retaining strict Phase 3 `max_bytes` hard budget), `jobs.py`, and `OramTUI` buffer snapshots, moved redaction to ingress/field level (eliminating 12 Hz full-dict redaction), vectorized `Layer.compute_waveform` with `np.add.reduceat`, kept the authoritative `session.commands` journal complete for Auditum Record provenance, added `remove/undo <effect>` parsing, anchored `_match_generative` ahead of `_match_transform` while routing anchored `add <effect>` phrases (`fade`, `pitch`, `filter`, etc.) to effect matchers first, passed `loop=not one_shot` to `chorus`/`flanger`/`spatial_wide`, preserved `job_state`/`description` in `ActionRouter.route()`, allowed `RemoveEffectAction(effect="last")` in `LLMCliAdapter`, and aligned `"stable-audio-2"` → `"stability-stable-audio-25"`.
  - *Listening (`ears`):* Upgraded `estimate_bpm` with local autocorrelation peaks, 3-point parabolic refinement, and a 75–160 BPM musical prior fixing octave errors; required speech-like modulation/pause cues before classifying `"voice or speech"`; shared `(mono, flux)` in a single pass across `TechnicalRoute`/`analyze_buffer`/`extract_musical_features`, replaced full-take float64 `rfft` with bounded 16,384-pt Welch STFT + peak-based chroma (`O(1)` memory), switched RMS to allocation-free `np.einsum(..., dtype=np.float64)`, and updated `build_mix_context` to analyze the active playable window and reuse `TechnicalRoute` cache with analytical volume-scaled RMS.
- **Phase D — Local Generation Cancel, PyTorch, Polling, Gateways & Whisper (`2bdd25d`, `2bdd562`).**
  - *Cancellation:* Added per-job `threading.Event` and cancel hooks (`terminate` → grace → `kill`) in `job_runner.py`/`storage.py`, migrated `StableAudioMLXProvider` to cancellable `subprocess.Popen` with partial-file cleanup, and updated `LocalStableAudio3Engine` to abort immediately on acknowledged cancel (2 s grace otherwise).
  - *PyTorch SA3:* Added OOM-safe `_release_model()` (`gc.collect()` + CUDA/MPS `empty_cache()`) before `from_pretrained()`, `(model_id, lora_paths)` reuse via `set_lora_strength()`, MPS half-precision (`ORAM_SA3_MPS_DTYPE`, default `float16`) keeping `pretransform` in FP32, exact `round(duration * sample_rate)` slicing (`truncate_output_to_duration=False`), and deterministic batch provenance.
  - *Polling, WS & SA3 hygiene:* Switched to progressive backoff (`1.5→2.0→3.0→5.0s` Stability, `0.1→0.2→0.35→0.5s` local SA3), wired `StorageManager` condition + `asyncio.Event` instant wakeups into WS `/jobs/{id}/events`, added `GERMINATOR_MAX_OUTPUT_BYTES`/`GERMINATOR_RETENTION_TTL_SECONDS` eviction strictly scoped to explicitly disposable owned `ephemeral=True` artifacts (skipping imports, durable records, symlinks, and newly completed results during grace) + `DELETE /jobs/{id}/artifacts`, fixed MLX inpaint latent coverage (`[floor, ceil)`) and legacy fallback duration padding, unified `ORAM_STABLE_AUDIO_LOCAL_PROVIDER` → `ORAM_SA3_PROVIDER` precedence, scaled local inputs only when `peak > 1.0`, explicitly reset cached LoRA strength on every reuse, and mapped `/models/load` errors to HTTP 422/404/403/503/500.
  - *Gateways, STT & normalizer:* Routed persistent `ElevenLabsHTTPClient` through `bounded_request()` (zero paid-POST retries), fixed `SFXAdapter`/`VoiceAdapter`/`MusicAdapter`/`ScribeAdapter`/`ElevenLabsVoiceDesignEngine`/`ElevenLabsIsolationEngine` and shared peak-only scaling before PCM16 upload, upgraded `WhisperLocalAdapter` (removed `pad_or_trim`, switched to `resample_poly`, `beam_size=1`, lock + `unload()`, optional `mlx-whisper`/`faster-whisper` dispatch), pruned `oversampled_peak` chunks via exact polyphase L1 bounds (12.6× faster, bit-exact), limited `splice_render` clipping to rendered slices, hardened `sa3_launcher` (persistent health client, `RLock`ed stop, dangling-symlink check), and vectorized SA3 server DSP.
- **Phase E — Resident MLX Worker & GPU Acceleration (`85f789d`).**
  - Added ORAM-owned `src/oram_sa3_server/providers/mlx_resident_worker.py` (zero `vendor/` edits) running under `optimized/mlx/.venv/bin/python` with newline-delimited JSON on stdout (library logs redirected to stderr).
  - Keeps T5Gemma, active DiT (with single-pass baked `cond.*`), and active Decoder (+ optional Encoder on `>16 GB` Macs, immediate `_free_to_pool()` eviction on `<=16 GB` Macs) resident in unified memory, with idle-TTL unload (`ORAM_MLX_IDLE_TTL_SECONDS=600`), prompt embedding LRU (`ORAM_MLX_PROMPT_CACHE_SIZE=32`), optional `.safetensors` mmap conversion cache outside `vendor/` (`ORAM_MLX_SAFETENSORS_CACHE=1`), `Path.is_file()` symlink-safe weight checks, and `ORAM_MLX_RESIDENT_WORKER=0` legacy fallback.
  - GPU accelerations: duration-agnostic dynamic `T_lat`, hoisted `to_cond_embed` / `to_global_embed` / per-layer cross-attention KV (`+ k_norm`) / per-layer `to_local_embed` (precomputed `[1, 1, E]` default on load), FP32 `ExpoFourierFeatures` timestep phase cast back to `fp16` (fixing silent FP32 promotion across all 24/20 layers in stock DiT), `mx.compile` step caching + batched differential SDPA for `medium`, and fixed the `SAME-L` odd-`T_lat` cliff (running un-chunked for all `T_lat <= 144`, keeping the even-length guard for `same-s` only).
  - Added native single-pass multi-range inpainting (zeros all `[floor, ceil)` latent spans in one mask, runs one diffusion + one decode pass, restores outside-mask samples bit-for-bit), micro-batched multi-variation generation (`B <= 4`) with deterministic per-variation seeds, `PCM_24` default output (`ORAM_MLX_OUTPUT_SUBTYPE=PCM_24|FLOAT|PCM_16`, with `soundfile` installed by `scripts/install_local_engine.sh`), unified non-blocking `select()` write+read deadline and request/response ID validation on worker RPCs, and `SIGUSR1` + per-job cancel file checked before every stage/step (keeping the hot worker alive, with a 1.5 s watchdog and automatic respawn on hang/crash/OOM).
- **Phase F — Client Reliability, UI & Packaging Hygiene (`f571fd7`, `183541b`, `2bdd562`).**
  - *macOS:* Threaded `provider` through `GenerateFromPayload`, checked `!process.isRunning` during daemon startup (`50→100→250 ms` backoff), preserved terminal launch errors in `bootstrap()`, wired `Reconnect` to relaunch a stopped daemon, added `.oram-stamp` direct `venv/bin/oram` fast path (keyed by version, lockfile, bundle/executable build identity, and source contents, with automatic stamp invalidation + `uv run --locked --no-editable` fallback on direct-launch failure; preserving `PYTHONDONTWRITEBYTECODE=1`) and dedicated `URLSession` timeouts (3 s `/health`, 15 s control RPCs), added live fade draft preview, wider `FadeHandle` hit target, direct `/record/stop` & `/silence` routes, SA3 numeric clamping, `22050 Hz` sample-rate alignment, and `SettingsView` error/rate resync.
- **Pre-push Astra audit hardening.** Addressed findings from independent cross-provider pre-push reviews (`gpt-6.3-astra`, `xhigh`, final sign-off `APPROVE WITH MINOR NITS` with zero push blockers): confined automatic retention and explicit `cleanup_job_artifacts()` to regular, non-symlink, `ephemeral=True` artifacts — requiring unambiguous canonical sidecar `output_audio_path` ownership for any audio deletion while permitting standalone ephemeral metadata without an audio claim (rejecting unbacked replacement audio, imports, durable records, metadata-edit jobs, and conflicting claims), synchronized batch `completed_at` stamping under `storage._lock` before exposing terminal `done`, tracked active-worker cancellation across >500-job turnover, isolated malformed sidecar `UnicodeDecodeError` and retention failures, kept `session.commands` uncapped for Auditum provenance, anchored `add <effect>` grammar (supporting hyphenated filters/fades, signed decimal semitones, positive-sign numeric args, and units while preserving descriptive prompts like `add a reverse guitar riff`), propagated `loop=not one_shot` across `chorus`/`flanger`/`spatial_wide`/`distortion`/`spatial_far`, discarded stale `swap_buffer` fades on drift, preserved bit-exact existing frames in full-timeline `splice_render` continuations, fixed MLX `[floor, ceil)` inpaint coverage and legacy fallback padding, unified non-blocking stdin/stdout deadlines + fail-closed `os.set_blocking` + response ID checks, explicitly reset cached LoRA strength on reuse, restored strict Phase 3 `SessionHistory` `max_bytes` cap, isolated per-message WebSocket worker exceptions with unconditional socket cleanup, restored lazy `status_for_message`/`find_available_port` exports, installed `soundfile` in `install_local_engine.sh`, added build/source identity + `--reinstall-package oram` fallback invalidation to `.oram-stamp`, and replaced raw exception text with a static error string on `/export` HTTP 400 (CodeQL).
  - *Web & JUCE UI:* Added authenticated `apiGet()` with `res.ok`/401 guards, structural layer diffing, cached per-slot DOM refs, compositor `transform: translateX(...)` playhead, and meter-driven `updateMixerLive()` (no `setInterval`); guarded JUCE `resetButton` with 5 s `"Confirm?"`, added 5-attempt transient poll retry + 401 metadata reload in `OramDaemonClient::pluginGenerate`, synced undo/redo and `reversePlaybackButton`, and guarded slider `setValue()` against active `TextEditor`/unchanged revision.
  - *Packaging & cleanup:* Removed unused `opentelemetry-api` and `httpx2`, deduplicated `web`/`stt` extras in `pyproject.toml`, synced `uv.lock`, consolidated `SoundDetail` into `LibraryView.swift` and deleted 6 dead SwiftUI views, right-sized logos (256×256 macOS, 128×128 Web) and removed redundant `sips` in `build_and_run.sh`, pruned dead CSS and Python helpers/files (`tui/waveform.py`, `agent/rules.py`), and deduplicated `scripts/ci.sh` → `scripts/check.sh`.

## Measured results

### Full test suites and builds

| Suite / check | Baseline (`origin/main@932ce95`) | Revised (with PR #35 + Astra fixes) | Delta |
| --- | --- | --- | --- |
| Python `pytest` (full) | 1,311 passed, 1 skipped (1,293 on `88e75f1` + 18 on `932ce95`) | **1,442 passed**, 0 failed, 1 skipped (external Auditum pkg) | **+131 passing tests** |
| Dashboard JS (`node --check` + `node --test`) | 29 passed (`236.8 ms`) | **32 passed**, 0 failed (`113.3 ms`) | +3 tests |
| macOS Swift (`swift test`, SDK 26.5, `--build-system native`) | 2 passed (`0.022s` run; `135.5s` clean build) | **8 passed**, 0 failed | +6 tests |
| Native C++ Release CTest (`ORAMCoreTests` w/ `ORAM_LOCK_AUDIT=ON`, `ORAMProcessorTests`, `ORAMAUSmoke`, `ORAMVST3Smoke`) | 6/6 existing targets | **6/6 passed** (`2.97s`; 0 ORAM warnings; lock audit: 0 heap changes, `0.0011 ms` max hold) | Existing targets + new core/processor assertions |
| `ruff check --no-cache .` | Pass (0 issues) | **Pass** (0 issues) | Clean |
| `uv lock --check` | Pass | **Pass** (`Resolved 87 packages in 39ms`) | Clean & synced |

### Python subprocess import latency

Measured as 3-run medians in `.venv` subprocesses.

| Module | Baseline (`88e75f1`) | Revised | Speedup |
| --- | ---: | ---: | ---: |
| `oram_daemon.metadata` | ~1,716 ms | **16.7 ms** | **~103×** |
| `oram.service.frames` | ~1,964 ms | **51.1 ms** | **~38×** |
| `oram.service.runtime` | 2,121 ms | **163.3 ms** | **13.0×** |
| `oram_daemon.server` | 1,990 ms | **316.0 ms** | **6.3×** |
| `oram.web.server` | 1,845 ms | **370.0 ms** | **5.0×** |
| `oram_sa3_server.main` | 611–1,371 ms | **365.5 ms** | **1.7–3.7×** |

### DSP, audio, and normalizer micro-benchmarks

| Probe | Baseline (`88e75f1`) | Revised | Delta |
| --- | ---: | ---: | ---: |
| `MixerWorkspace(512)` eager memory footprint | 5.82 MB | **66.5 KB** | **~89× smaller** |
| `ears` `TechnicalRoute._measure` (30 s stereo, 48 kHz) peak RAM | 46.1 MB | **13.05 MB** | **3.5× lower** |
| `ears` `TechnicalRoute._measure` (30 s stereo, 48 kHz) latency | 181.5 ms | **152.3 ms** | 1.19× faster |
| `oversampled_peak` (60 s stereo) | 907.4 ms | **71.98 ms** | **12.6× faster** (bit-exact) |

Additional revised offline spot-checks on this machine: `reverb` (2 s stereo) `57.4 ms`, `distortion(warm, 2 s stereo)` `16.4 ms`, and vectorized SA3 server helpers (10 s stereo) `write_sine_wav` `18.92 ms`, `_normalize_frames` `3.54 ms`, `_reverse_frames` `2.22 ms`, `_onset_regions` `18.90 ms`.

### Live Apple M1 Max Metal GPU SA3 MLX benchmarks

All runs used Apple M1 Max Metal GPU (`applegpu_g13s`), 8 diffusion steps, CFG 1.0, seed 42, FP16 DiT, and FP32 decoder unless noted.

| Workload | Stock `sa3` (cold/repeat ref) | Phase E resident worker | Speedup | Realtime |
| --- | ---: | ---: | ---: | ---: |
| `medium` 4 s cold (`T_lat=44`) | `7.642s` / `4.013s` | **`3.433s`** (cold worker + loads) | **2.23×** vs cold | 1.17× RT |
| `medium` 4 s warm (different prompt) | `3.778s` / `4.013s` | **`0.807s`** (`t5=24.6ms, dit=593.5ms, dec=149.1ms`) | **4.68–4.97×** | 4.96× RT |
| `medium` 4 s warm (same prompt, LRU hit) | `3.778s` / `4.013s` | **`0.765s`** (`t5=0ms, dit=574.8ms, dec=147.6ms`) | **4.94–5.25×** | 5.23× RT |
| `medium` 8 s (`T_lat=87`, odd-`T_lat` cliff fixed) | `4.968s` / `5.487s` (`dec=1,370ms` chunked) | **`1.067s`** (`dit=745.8ms, dec=281.1ms` un-chunked) | **4.66–5.14×** (**4.88×** decode) | 7.50× RT |
| `medium` 4 s `batch_size=4` | `16.327s` (4× subprocess) | **`2.377s`** warm (`2.444s` 1st, `B=4` micro-batch) | **6.87×** | 6.73× RT |
| `medium` 8 s 3-range inpaint | `19.069s` (3× subprocess) | **`1.350s`** 1st / **`1.411s`** warm (single-pass) | **13.5–14.1×** | 5.93× RT |
| `sm-music` 4 s swap/cold (`T_lat=44`) | `2.609s` / `2.086s` | **`1.108s`** (clean swap from `medium`) | **1.88–2.35×** | 3.61× RT |
| `sm-music` 4 s warm | `1.572s` / `2.086s` | **`0.312s`** (`dit=232.6ms, dec=61.3ms`) | **5.04–6.69×** | 12.8× RT |
| `sm-music` 8 s warm (`T_lat=88`) | `1.694s` / `2.184s` | **`0.416s`** (`dit=282.7ms, dec=101.5ms`) | **4.07–5.25×** | 19.2× RT |
| `load_model("medium")` preload | — | **`2.456s`** (`.npz`) / **`1.016s`** (`.safetensors` mmap; next gen `0.835s`) | **2.42×** cold preload | — |
| Mid-generation cancel (`steps=32`) | kills subprocess | **`71.2 ms`** (worker stays alive & hot) | — | — |

An independent post-merge live Metal smoke check on `6038a80` corroborated these figures: `load_model("medium")` took `2.502s`, warm 4 s generation took `0.885s` (`0.727s` on LRU hit, 5.5× RT), 2-range inpaint with `cfg=3.0` + negative prompt took `1.818s` with `outside_err = 0.0`, and both `close()` and unhandled-exception `atexit` left zero orphan worker processes.

### Audio parity validation (Phase E resident vs. stock `sa3`)

All outputs were `PCM_24` with zero NaNs, Infs, or clipping.

| Case | Pearson `r` | SNR (dB) | `rms_diff` | Peak | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `medium` 4 s (`cfg=1.0`) | `0.999961` | `41.10` | `0.000975` | `0.554` | `176,400` frames |
| `medium` 4 s `batch=4[0]` | `0.999956` | `40.51` | `0.001043` | `0.553` | Matches single-item parity |
| `medium` 4 s (`cfg=3.0` + neg prompt) | `0.999642` | `31.44` | `0.007437` | `1.000` | Dual-branch CFG path |
| `medium` 4 s (`audio-to-audio`, σ=0.5) | `0.999799` | `33.95` | `0.001882` | `1.000` | Encoder + DiT + decoder |
| `medium` 8 s (`T_lat=87`) | `0.989097` | `16.58` | `0.017230` | `0.553` | Expected delta: stock hit `chunk=2,ovl=2` artifacts; resident decodes un-chunked |
| `medium` 8 s 3-range inpaint | — | — | `0.06544` (inside) | — | **`outside_max_err = 0.0`** (bit-exact outside all 3 spans) |
| `sm-music` 4 s | `0.999984` | `44.68` | `0.000230` | `0.266` | `176,400` frames |
| `sm-music` 8 s | `0.999898` | `36.24` | `0.000459` | `0.152` | `352,800` frames |

**`SAME-L` FP32 default rationale.** On real 8 s latents, decoding `SAME-L` in `fp16` vs. `fp32` measured `SNR = 38.74 dB` (`max_diff = 0.0094`) while saving only ~40 ms (`240.7 ms` vs. `281.1 ms`), and `bf16` dropped to `27.84 dB` — both below a 55 dB transparency threshold. `ORAM_MLX_SAME_L_DTYPE` therefore defaults to `fp32`, and `same-s` remains locked to `fp32`.

## Local machine repair notes and remaining limits

### Local environment repairs (untracked)

- **SA3 MLX venv.** Created `src/oram_sa3_server/vendor/stable-audio-3/optimized/mlx/.venv` on Python `3.11.9` (`mlx==0.33.0`, `mlx-metal==0.33.0`, `numpy==2.4.6`, `sentencepiece==0.2.3`, `safetensors==0.8.0`, `huggingface-hub==2.8.0`, `soundfile==0.14.0`, `hf-xet==1.8.2`) and verified Metal GPU execution (`applegpu_g13s`, 25.0 GiB working set). `mlx-whisper` was verified resolvable (`0.4.3`) but kept out of the SA3 MLX venv so it does not pull `torch`, `scipy`, and `numba`.
- **SA3 MLX weights.** Downloaded the public ungated `stabilityai/stable-audio-3-optimized` weights (`t5gemma_f16`, `dit_medium_f16`, `same_l_decoder_f32`, `same_l_encoder_f32`, `dit_sm-music_f16`, `dit_sm-sfx_f16`, `same_s_decoder_f32`, `same_s_encoder_f32`) to `~/.cache/huggingface/hub/` and replaced the 8 broken `/Users/navi/...` symlinks under `vendor/stable-audio-3/optimized/mlx/models/mlx/`.
- **Desktop support venv.** Repaired `~/Library/Application Support/ORAM/venv` by migrating its symlinks, `pyvenv.cfg`, and 16 wrapper/activate scripts from `/Users/navi/...` to `/Users/momoto/...` (Python `3.14.3` now runs cleanly). `venv/bin/oram` still references `/Applications/ORAM.app/Contents/Resources/oram-python/src` via `_editable_impl_oram.pth` because `/Applications/ORAM.app` is not currently installed; that file was left for the desktop bundle to manage.

### Remaining limits

- **`ORAM_MLX_SAME_L_DTYPE` knob.** Exposed as an opt-in override (`fp32|fp16|bf16`, default `fp32`) for users who trade ~40 ms decode speed against ~39 dB SNR; `same-s` is always `fp32`.
- **SA3 server shutdown hook.** `oram_sa3_server/main.py` relies on `atexit.register(_cleanup_live_providers)` plus worker `stdin`-EOF exit rather than an explicit FastAPI shutdown lifespan hook (verified clean with zero orphan workers on both normal close and unhandled exceptions).
- **Vendored weight lookup.** Vendored `scripts/weights.py` still checks `exists() or is_symlink()` and treats dangling symlinks as present; ORAM's resident worker and `sa3_launcher` mitigate this by checking `Path.is_file()` without modifying `vendor/`.
- **Unverified surfaces.** Paid cloud renders, live PyTorch MPS/CUDA inference, live local Whisper execution, physical audio-interface round-trip timing, rendered UI/DAW hosting, and distribution signing/notarization remain outside this local verification pass.
