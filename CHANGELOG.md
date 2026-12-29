# Changelog

## v0.4.4

Optimization, audio engine polish, resident MLX worker, and Auditum Record bridge (28 December 2026):

- **Resident Apple Silicon MLX worker (Phase E)**: Persistent worker process
  (`src/oram_sa3_server/providers/mlx_resident_worker.py`) keeps Stable Audio 3
  MLX weights resident in Metal memory with single-pass multi-range inpainting,
  floor/ceil latent coverage, non-blocking deadline-bounded RPC pipes, and
  `SIGUSR1` cancellation — speeding warm M1 Max generations 4.7–14.1× without
  touching `vendor/`. `scripts/install_local_engine.sh` now installs `soundfile`
  explicitly into the private MLX environment.
- **Audio, DSP, Ears & JUCE core (Phases A & F)**: Fixed JUCE overdub
  read-before-write bleed, `sincPassband=0.90`, `filterLoop` warmup cap,
  wait-free master peak limiter, overdub soft ceiling, and ~5 ms swap crossfade;
  shrank `MixerWorkspace` working buffers ~88×; added lock-protected
  `mute()`/`solo()`, non-blocking `MasterBusRecorder.write()`, `Inf`/`NaN`
  guards, seamless circular vs. one-shot DSP routing (`loop=not one_shot` across
  chorus, flanger, spatial-wide, distortion, and spatial-far), and single-pass
  Welch STFT analysis (~3.5× lower Ears peak RAM) plus half-tempo BPM & voice
  route fixes.
- **Generation, storage & STT hardening (Phase D)**: Atomic job cancellation
  preserved across bounded job turnover, authoritative canonical sidecar
  ownership and lock-synchronized completion stamping in `evict_outputs()` and
  `cleanup_job_artifacts()`, OOM-safe PyTorch switching with explicit LoRA
  strength reset and MPS FP16/BF16, `ElevenLabsHTTPClient` via
  `bounded_request()` (zero automatic paid-POST retries), bit-exact source
  preservation in continuation `splice_render`, 12.6× faster `oversampled_peak`,
  and faster `WhisperLocalAdapter` decoding.
- **Runtime, daemon, security & grammar (Phases B & C)**: Lazy imports and
  PEP 562 compatibility exports cut daemon/service startup 6–103×; offloaded
  blocking daemon and web routes to `asyncio.to_thread` with isolated WebSocket
  worker error handling; confined `/library/reveal` and `init_audio_path` to
  authorized roots; fixed Keychain `has_secret` and pure-ASGI bearer auth;
  restored strict `SessionHistory` byte budget; fixed `remove <fx>`, anchored
  `add <fx>`, fractional negative pitch, and signed numeric grammar commands;
  and kept uncapped `session.commands` for full provenance.
- **Clients & packaging (Phases B & F)**: macOS app gained
  `GenerateFromPayload.provider`, crash diagnostics & `Reconnect`, parallel
  boot, single-`Path` waveforms, `Equatable` heartbeat diffing, build-aware
  `.oram-stamp` with `--reinstall-package oram` fallback, and pruned dead views
  and oversized logo assets; JUCE plugin gained 2-step `Reset` and 5-attempt
  poll retry while keeping `Cancel placement` detach semantics; pruned unused
  `opentelemetry-api` and `httpx2` dependencies.
- **Auditum Record integration**: Added the Auditum Record session bridge,
  CLI/import support, and full session provenance preservation across long
  sessions.
- **Audio engine & generation audit (Phases 6–8 & PR #34)**: Hardened
  continuation preservation, one-shot playback, session persistence, and
  multi-surface regression coverage (`docs/audit/OPTIMIZATION_AUDIT.md`).

Docs, setup, CI and polish (audit Phase 5):

- New `scripts/install_local_engine.sh` installs local Stable Audio 3 at a
  pinned commit into `~/Library/Application Support/ORAM/stable-audio-3`, where
  the packaged app can find it ([setup guide](docs/setup/local-engine.md)). The
  errors that pointed to setup scripts that did not exist now name it, and
  asking for the local engine before it is installed says so instead of
  failing obscurely.
- `oram doctor` checks the things that actually go wrong: audio devices, the
  session and library folders, which engines are available, the local Stable
  Audio 3 install, the LLM CLI and the daemon. It exits 1 when something needs
  attention; `--privacy` adds the privacy summary.
- Bad settings (`ORAM_SAMPLE_RATE=4800`, an unknown listening route, …) stop
  with one line naming the variable and the allowed values instead of a
  traceback or a silently wrong value.
- `oram export` reads `.env` and accepts sessions in the ORAM Library, where
  the app and the daemon save them.
- Commands the README documented now work: `stop`, `archive`, `fork layer N`,
  `granular`, `far`, `generate bed|texture|hit …` (a hit is a 2-second one-shot),
  and `generate from layer N [via route]`, which used to generate a sound
  literally prompted "from layer N". Commands that never existed (`play`,
  `pause`, `status`, `help`, …) were removed from the README. The terminal
  instrument gained `u` / `U` for undo and redo.
- README, architecture, command grammar and privacy docs now match the code:
  real engine ids and defaults, the four listening routes, every network
  connection ORAM can make and why, and the module map.
- At most four generations or listening passes run at once; a fifth command
  answers "busy" instead of starting another thread.
- Master mix exports follow the bit-depth setting like layer exports. Session,
  master-recording and mix file names include the date, so they no longer
  collide across days.
- Failures in generation, listening and effects are logged with a traceback
  (redacted on screen) instead of being reduced to one status line. The audio
  maintenance thread logs a new failure once instead of swallowing it, and
  ElevenLabs voice design raises an error rather than returning silence.
- The macOS app says "starting engine" while the first launch installs Python
  and packages, instead of "offline".
- CI runs on pushes to `main` as well as pull requests; `main` also runs the
  Python tests on macOS and builds the macOS app, and the plugin tests run on
  `main` when the plugin changes. The release no longer publishes an
  `appcast.xml` nothing reads (the app checks GitHub's latest release), and
  the app bundle no longer ships the unused `engines.yaml`.

Performance and everyday use (audit Phase 4):

- The daemon and the dashboard send a state frame only when something changed
  (plus a heartbeat every 10 s) instead of 12 identical frames a second. An idle
  session now sends nothing.
- Checking which engines are available no longer blocks requests. The local
  Stable Audio check reaches a local server and, whenever its 30-second cache
  ran out, held the event loop (and every client's state frames) for up to
  0.75 s; it now runs in the background every 15 s. Slow daemon
  routes (credentials, devices, undo, waveforms, library) run off the event
  loop too.
- Volume and pan follow the fader while you drag, in the dashboard and the
  app, instead of jumping on release. A drag is one undo step, and fader moves
  no longer fill the session's command log. New `POST /layer/pan`.
- Saved sessions can be opened again: `open session NAME`, `open last session`,
  the app's settings panel, or `GET /sessions` and `POST /sessions/open`. The
  README documented "load session" but the command did not exist. Opening is
  undoable, resamples stems saved at another rate, and never overwrites an
  archive on the next save.
- Audio devices are remembered by name, so plugging hardware in or out no
  longer silently switches ORAM to a different device. The app rescans when
  CoreAudio reports a change; the dashboard has a rescan button and rescans
  when the browser sees a change. A missing device falls back to the system
  default until it returns.
- The library pages, searches and deletes: `GET /library/sounds` takes
  `limit`, `offset` and `q` and reports the total, and
  `POST /library/sounds/{id}/delete` removes a sound. The app's Library loads
  more as you scroll, searches, and deletes with confirmation. The sound count
  no longer loads up to 10,000 rows. Database connections are closed after use.
- Library paths are stored relative to the library folder, so a moved or
  synced library keeps finding its files; older rows are migrated on open.
- The app reloads only what an action touched instead of seven requests after
  every click, decodes state frames off the main thread, and keeps meters and
  playheads out of the main view state, so the window stops redrawing 12 times
  a second. It now shows the daemon's message when an action is refused (for
  example an unknown command or a recording that could not start) instead of
  ignoring it.
- The app keeps the previous launch's daemon log instead of truncating it, and
  rotates it to `daemon.log.1` past 5 MB.

One runtime for every surface (audit Phase 3):

- The dashboard, the daemon and the terminal instrument now run on one shared
  runtime (`oram.service.OramRuntime`) instead of three copies of the session,
  undo, listen-and-generate and render code. Fixes made in one surface no
  longer have to be repeated in the others, and the three now behave the same.
- One undo history replaces three (the dashboard's 16 steps, the daemon's 48
  and a per-layer copy kept on clear). It holds up to 48 steps and 512 MB,
  shares audio between steps instead of copying it, and counts each buffer
  once. Clearing a layer no longer copies up to 46 MB while the layer is
  locked.
- Undo steps are recorded only for changes that apply. Selecting a layer,
  listening, analysing, exporting, switching input mode or auto-listen, and
  commands that were refused (for example clearing an empty layer) no longer
  fill the history or wipe the redo steps.
- A recording's undo step is taken when the take starts. Takes that stop on
  their own are now undoable, and the dashboard no longer records its step at
  stop (which undid nothing).
- Typing or saying "undo" or "redo" steps through the session history in every
  surface; "undo effect" still removes the last effect on the selected layer.
  The terminal instrument gains undo and redo through these commands.
- Every generated sound goes to the ORAM Library: text prompts,
  listen-and-generate and Stable Audio renders, from the dashboard and the
  terminal as well as the app. When every layer is full the app keeps the sound
  in the library and says so. The dashboard, which has no library view,
  refuses a Stable Audio render before it starts instead of rendering
  (possibly paid) audio and discarding it while reporting success.
- Dashboard Stable Audio requests accept the daemon's model aliases, LoRA
  stack, LoRA interval and init-audio fields, and pick an available engine the
  same way the daemon does.
- Waveform peaks are computed vectorised and cached for every client.
- Removed dead code: the unused `Recorder` fallback in push-to-talk,
  `create_derived_layer`, the sampler's never-used mode, ADSR, polyphony,
  velocity and root-note fields (older saved sessions that contain them still
  load), the retired recursive module and the mixer's legacy wrappers.
- The version is written only in `pyproject.toml`. The Python package, the
  daemon's `/health`, the plugin's CMake project and the release test read it
  from there. The root `dist/` and `build/` folders are now ignored by git.
- Tests no longer write into the real ORAM Library or session folders.

Plugin real-time safety (audit Phase 2):

- The audio thread no longer drops the loops while the plugin records, imports,
  edits, undoes, restores or saves. Starting a take used to allocate a
  120-second buffer while holding the audio lock, and every host save wrote all
  layer audio while holding it. Now buffers are allocated, resampled and copied
  off the lock and only swapped in under it. Tests fail if anything allocates
  or frees under that lock or holds it for more than 5 ms. The longest hold
  measured is about 0.13 ms.
- Undo and redo keep per-layer steps instead of a full copy of all four layers
  per action: an effect's undo is the touched layer's previous buffer, a reset
  moves the layers into the step without copying, and undo/redo swap the step
  back in. Edits that change nothing (an effect on an empty layer, clearing an
  empty layer) no longer add a step or discard the redo history.
- Undoing a take while it is still recording stops the take. Undo steps
  recorded before a host sample-rate change are converted to the new rate.
- A host sample-rate change during a take ends the take instead of mixing two
  clocks into one buffer.
- Restored projects are range-checked (volume, pan, loop region, fades,
  playhead, selected layer) before playback.
- Host rate changes, project recall at another rate, imports and varispeed all
  use one band-limited windowed-sinc resampler that wraps at the loop
  boundary. The old linear and Lagrange paths aliased (a 30 kHz tone resampled
  from 96 kHz to 44.1 kHz now comes out more than 60 dB lower) and smeared the
  loop seam.
- Plugin lowpass/highpass now put −3 dB at the requested cutoff (was −6 dB),
  matching the engine's filters.
- The plugin builds with current Apple toolchains (JUCE headers are now
  included before the standard library). New processor-level tests cover
  undo/redo and host recall, and pull requests that touch the plugin build and
  run the native tests in CI.

Audio correctness (audit Phase 1):

- Varispeed precision no longer degrades through long layers: read positions
  keep an exact integer base, so a semitone-up layer stays at ~112 dB SNR at
  any position (was 72.6 dB at 1 s and 31.6 dB at 115 s), and positions past
  2^24 samples (349 s at 48 kHz) read the right audio.
- Varispeed above 1× (speed effect, looper double speed, sampler transpose up)
  plays from a band-limited copy built off the audio thread, so high partials
  no longer fold back as aliases. Mix export uses the same copies.
- Overdub is speed-aware (no doubled level at half speed, no zero-stuffed gaps at
  double speed) and compensates the round-trip audio latency, anchored on the
  take's first input block in the audio callback.
- Effects no longer fade both ends of a layer to silence (a −3.3 dB dip at the
  loop seam per effect, −7.6 dB after five); the seam is joined instead. Effect
  results and effect undo crossfade in over 8 ms at the playhead, played once
  by the mixer. An effect that would push a layer past the loop length limit
  is refused.
- Granular no longer leaves silent gaps at low density.
- Flat filters are −3 dB at the cutoff (were −6 dB); resonant filters peak at
  the designed Q (was doubled in dB) and stay continuous across the loop seam.
- The output limiter no longer flat-tops the start of a loud block, and its
  release is time-based (0.15 s) instead of depending on the block size.
- Recording state: stopping all audio, stopping a take on a muted layer, and
  muting during a take now leave the layer in the right state; a stale
  auto-stop from a previous take can no longer stop a new one.

Trust and safety (audit Phase 0):

- The macOS app now stops the daemon it launched when it quits, and the daemon
  exits on its own if the app crashes (`oram daemon --parent-pid`). A running
  daemon from a different ORAM version is replaced at launch. New `POST /shutdown`.
- The daemon takes a single-instance lock, binds its port before publishing
  `oram-daemon.json`, writes that file owner-only and atomically, and removes it
  on exit.
- Deleting a provider key in the app now also removes it from the daemon
  (`POST /credentials/delete`); credential routes accept only known providers.
- Daemon reads (state, providers, credential status, library, devices, waveforms)
  now require the bearer token; token checks are constant-time.
- The daemon, its WebSocket and the dashboard reject non-loopback `Host` and
  `Origin` headers (DNS rebinding), even when auth is disabled.
- `oram dashboard --mock-audio` is honoured again.
- An explicitly requested engine or provider is never silently replaced by a
  different one (for example local → cloud); the request fails instead, and
  runtime fallbacks stay with the same provider. The engine `local` now means
  local Stable Audio 3 (`mock` / `local-mock` select procedural audio), and the
  status log names the engine that produced each sound.
- The macOS app can check for updates (app menu or Settings). It asks
  GitHub for the latest release only when you press the button. A standard
  release workflow builds the zip, DMG and `SHA256SUMS` on a version tag.
- The update checker keeps a download only when `SHA256SUMS` lists it and the
  digest matches, and offers only builds for the Mac's architecture.
- Redaction no longer mangles words such as `brisk-sounding` or
  `model_not_found`, and now masks `sk_`, `sk-`, `hf_` and `r8_` keys.
- The LLM CLI backend runs in an empty temporary directory; `opencode` (which has
  no read-only sandbox) is used only when `ORAM_LLM_BACKEND=opencode`. Listening
  completions now use the same valid CLI invocation as command parsing.

## v0.4.3

- Preserve session history during archive refresh and keep shared sessions running when clients detach.
- Improve mono capture, timed recording, loop editing, waveform display and dashboard authentication.
- Save each returned Stable Audio variation and preserve surrounding audio during layer inpainting. A short batch reports the number actually returned.
- Keep master recording duration when disk writes fall behind, and reuse audio buffers across control-only undo history.
- Update native targets to JUCE 8.0.17 and add staged Audio Unit rendering and cross-rate project recall tests.
- Procedural generation and simulated speech input are available through explicit demo settings.

## v0.4.2

- Bound streamed provider responses, base64 output, local result files, and decoded audio before allocation. Reject redirects, compressed responses, oversized or malformed audio, and non-finite samples.
- Require HTTPS for cloud destinations and an explicit local-adapter boundary for loopback or operator-allowlisted HTTP providers.
- Commit uv.lock and use the same locked runtime/development graph in CI.

## v0.4.1

- Published the post-0.4 local API and storage hardening already carried by
  `main`, including stricter file, control, LoRA, strain, render, and daemon
  request boundaries.
- Included dashboard security repairs, bounded metadata handling, clean public
  packaging, deterministic CI dependency setup, and repository ownership.
- Refreshed the documented Sonic Field Labs stack boundary to the current
  AKOÚŌ, Earworm, Oída, GERM, Akousmata, and Algophony releases.

## v0.4.0

A wide audit-and-repair pass across every surface: a reworked audio engine, a
much larger and higher-quality effect set, and fixes throughout the CLI, web
dashboard, daemon, macOS app, and AU/VST3 plugin.

### Audio engine

- Playheads now accumulate **fractionally** — non-integer speeds no longer
  truncate sub-sample position every block, removing pitch drift and block-rate
  zipper on speed/pitch playback.
- Region playback interpolates with **4-point Catmull-Rom** instead of linear.
- The master limiter **ramps its gain across the block** instead of stepping it,
  so it no longer clicks at block boundaries.
- Overdub mixing is vectorized and only rescales when it would actually clip, so
  repeated overdubs stop ducking the existing material.
- Mix export renders through layer **proxies with private playheads** — bouncing
  during a live performance no longer rewinds the layers you are hearing. Exports
  are 24-bit PCM.

### Effects — new and reworked

New effects, wired end to end (schema → grammar → router → DSP → CLI/dashboard):
**delay** (damped feedback, ping-pong, loop-aware tail), **chorus**, **flanger**,
**phaser**, **distortion** (oversampled soft/warm/fuzz), **bitcrush**, **stutter**,
**normalize** (peak/RMS), **bandpass**, and **spatial near / wide**.

Quality upgrades to existing effects:

- **pitch** now preserves duration by default (phase-vocoder time-stretch +
  anti-aliased resample), accurate to under a cent — pitched loops stay in time.
- **reverb** replaced the 4-comb slapback with a **Freeverb-style** 8-comb +
  4-allpass network with a real, loop-aware tail and stereo width.
- **speed** removed the aliasing ×2/÷2 fast paths — every ratio is anti-aliased
  polyphase now.
- **filter** gained a resonant biquad mode (`q`) and a **bandpass**.
- **granular** sprays grains in a local window with per-grain size variation
  instead of shuffling across the whole buffer.
- `stretch_breathe` uses the pitch-preserving stretch.

New one-click **fx panel** in the dashboard (grouped motion / tone / space /
character) and matching command-palette entries.

### Command plane

- `remove_effect` / **undo** now restores the pre-effect audio and DSP metadata
  (single-level).
- New commands: `regenerate`, `name <session>`, `mode <name>`, `mute/unmute all`,
  relative volume (`softer` / `louder`), `listen` with route aliases
  (`spectral` → technical, `llm` → descriptive), explicit `filter … <hz> q <n>`,
  and `speed <ratio>`.
- `analyze_mix` now honors `target` and `focus`; the short-buffer spectral
  analysis no longer collapses to a false 0 Hz centroid.

### CLI / core

- `--mock-audio` is honored again (it was force-cleared outside tests).
- Typed commands via `/` in the TUI; a transient STT failure no longer takes the
  instrument down mid-performance.
- Session archives write `lineage.json` and no longer drop renamed/generated
  stems on `oram export`.
- Provider keys set with `oram credentials set` now persist to the macOS
  Keychain instead of a process-ephemeral env var.

### Web dashboard

- Full new FX set exposed as grouped one-click chips.
- Fixed: single-key shortcuts firing while typing in fields; `l` now listens
  (was toggling auto-mode); double-click-for-unity now resets to true 1.0× and
  the unity guide line sits at the right height; a missing **export-mix** button;
  a leaked keydown listener on the expanded volume overlay; dead DOM references.
- Heavy DSP and blocking calls are offloaded off the event loop, so the 12 fps
  state broadcast no longer stalls during transforms, generation, or settings
  changes. Failed commands now report an error status instead of success.

### Daemon

- Generation / analysis / settings routes run off the event loop.
- Layer-slot reservation and snapshot restore are serialized, closing a
  double-generate / undo-during-generate race.
- New authenticated `POST /credentials/set` so the macOS app can hand provider
  keys to the daemon (which cannot read the app's Keychain items).
- Export paths sanitize layer names; master-recording filenames no longer collide
  within the same second.

### macOS app

- Quitting no longer orphans the daemon (and its Stable Audio sidecar): `stop()`
  signals the real daemon PID even when the app attached to an existing one.
- The header logo is decoded once instead of on every 12 fps state update.
- The Settings window is wired to the daemon and seeded from live state.
- Saving a provider key pushes it to the daemon so generation can use it.

### AU / VST3 plugin

- **Fixed a crash**: corrupt/truncated saved state could force a multi-gigabyte
  allocation; state reads are now bounded and validated.
- Native **filter** upgraded to a zero-phase Butterworth biquad; native
  **reverb** upgraded to a Schroeder comb/allpass network — both processed off
  the audio lock.
- Per-block **gain smoothing** on volume/pan/mute/solo removes zipper and clicks.
- `trim` honors its amount; processor state accepts same-or-older versions;
  cached parameter pointers avoid per-block string lookups.
- Version bumped to 0.4.0; release packaging adds hardened-runtime + timestamp
  when a Developer ID identity is provided.

### Stable Audio 3 local server

- The three morph/inpaint/continue routes no longer block the event loop.
- Per-provider locking prevents concurrent requests from swapping the loaded
  model mid-inference.
- The launcher health-checks readiness before use and defaults to the mock
  provider unless MLX + weights are actually present, so generation works out of
  the box on a machine with no model weights. The client no longer pays a wasted
  404 probe on every render.

### Housekeeping

- Removed dead modules (legacy looper/sampler behaviors, stub STT/summon
  adapters).
- `.env.example` documents every key the code reads and fixes the model-name
  drift.
- 443 tests pass; new coverage for the reworked engine, every new effect, and the
  new command plane.

## v0.3

Audio engine and release-build stabilization; macOS UI parity.

## v0.2

Second development release.

## v0.1

First tagged release.
