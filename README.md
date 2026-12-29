<img width="871" height="540" alt="oram 04" src="https://github.com/user-attachments/assets/b81f777c-437e-42b4-9a5f-04ea781bb176" />

# ORAM
a speech-operated terminal looper for synthetic sound studies.

Current source version: `0.4.3`.

> "We seem to have tuned circuits within us"
> — Daphne Oram, *An Individual Note of Music, Sound and Electronics*

ORAM is a local-first sound workstation for recording, looping, sampling,
listening, and generating sound material. It is built from the idea that sound
is never at rest.

Every recorded layer becomes a flowing circuit: a small river of frequencies,
tensions, residues and resonances that can be listened to, transformed, summoned
and returned. The user does not simply control the system. They tune with it.

```text
record → resonate → listen → transform → generate → return
```

Named after **Daphne Oram** — pioneer of electronic music, inventor of the
Oramics machine, and composer who built instruments to hear what did not yet
exist.

## What ORAM Is

ORAM started as a speech-operated terminal looper for synthetic sound studies.
The current app has several surfaces around the same core idea:

- Python CLI/TUI instrument
- localhost dashboard and daemon
- native macOS SwiftUI app
- early JUCE DAW plugin target for Audio Unit, VST3, and Standalone builds

ORAM is not a DAW replacement, not a chatbot, and not a hosted prompt-to-song
service. It is a small instrument where local audio, structured commands, and
optional BYOK providers become constrained audio actions.

## Sonic Field Labs stack boundary

ORAM `0.4.3` is the stack's performance instrument. Its direct stack
integration is the local GERM-compatible generation
surface for constrained sound generation and transformation.

ORAM does not currently embed the AKOÚŌ listening contract or write
Earworm records itself. Recordings and exports can enter
the Listening Stack through Oída or GERM, then be navigated in
Akousmata and evaluated by Algophony. By 21 October 2026 it had been checked against the GitHub
releases of GERM 0.7.0, Oída 0.13.2 and 0.14.0, Akousma 0.10.1, Akousmata 0.9.1
and the AKOÚŌ contract 0.12.1 (none is on PyPI), and has not been checked against later ones;
each project's current release is on [listening.md's Stack page](https://listening.md/stack). Local request-shape checks do
not qualify a particular Stable Audio checkpoint or activate the running GERM
owner. This boundary is
intentional: ORAM remains usable as a standalone local instrument.

Not stable objects, but flowing resonant states. Not notes, but unstable
entities. Not fixed frequencies, but living circuits of relation.

```text
layers    = circuits
loops     = resonant fields
prompts   = tuning gestures
generation = summoning
analysis  = listening back
effects   = tension-shaping
archive   = trace of a state
```

## Alpha Status

ORAM is in alpha. The CLI/TUI, dashboard, daemon, and macOS app are working
development surfaces. The AU/VST3 plugin now builds, installs, validates with
Apple's `auval` on macOS, and has a native realtime layer core, but it still
needs DAW-by-DAW validation before it should be treated as a reliable production
plugin.

Expect API changes, rough edges, unsigned builds, and platform-specific audio
behavior while the app stabilizes.

Current known alpha gaps:

- AU validation passes locally with `auval`, but Logic, Ableton, Reaper, and
  other host scans still need explicit smoke tests.
- VST3 build generation works, including JUCE module-info generation, but DAW
  host smoke tests are still required.
- The plugin imports generated audio, serializes native layer state, and applies
  a useful subset of ORAM structured actions; full DSP parity with the Python
  engine is not complete. As of v0.4 the plugin's native filter is a zero-phase
  Butterworth biquad and its reverb is a Schroeder comb/allpass network, with
  per-block gain smoothing on the mix bus.
- Granular effects and audio-to-audio generation remain app/core-first rather
  than fully native in the plugin.
- Release plugin packages are ad-hoc signed by default; Developer ID signing
  and notarization require local Apple credentials.

## Current Formats

| Format | Path | State |
| --- | --- | --- |
| Python CLI/TUI | `src/oram` | Working development instrument |
| Browser dashboard | `oram dashboard` | Working local test/control surface |
| Local daemon | `oram daemon` | Working localhost API for app/plugin control |
| macOS app | `apps/macos` | Working SwiftUI shell around the Python daemon |
| Audio Unit | `plugins/oram-plugin` | Alpha build; installs and passes `auval` |
| VST3 | `plugins/oram-plugin` | Alpha build with JUCE module-info generation |
| Standalone plugin app | `plugins/oram-plugin` | Alpha debug/release build |

## Core Flow

The performer records sound. The sound loops. The performer speaks or types.
The agent listens to the speech, parses intent, and translates it into a
constrained audio action. The sound changes. The performer listens again. The
process repeats as a cycle of recording, transformation, and listening.

ORAM does not only generate sound. It listens for states of tension. Every loop
is treated as a resonant body: unstable, mutable, recursive, alive. The user is
not outside the circuit. The listener, the microphone, the machine, the model,
and the sound form one tuned system.

```text
recorder → looper → sampler → engine router → local archive
```

## What It Does

- Records host or microphone audio into layered circuits (up to four layers).
- Loops, overdubs, mutes, solos, clears, pans, and volumes layers.
- Parses typed or spoken commands into structured ORAM actions.
- Applies offline DSP tension-shaping: reverse, pitch, speed, filter, reverb,
  chorus, delay, flanger, phaser, distortion, bitcrush, stutter, granular,
  normalize, trim, fades, and spatial transforms.
- Listens back — spectral analysis of pitch, BPM, key, harmonics, and frequency
  character on the machine, with optional descriptive and speculative
  interpretation through a local LLM CLI.
- Generates sound with Stable Audio 3 running on your Mac (a one-time install,
  see [docs/setup/local-engine.md](docs/setup/local-engine.md)), with BYOK
  providers (ElevenLabs, Stability AI, fal), or with a procedural mock engine.
- Writes generated sounds into `~/Music/ORAM Library`.
- Archives sessions as traces of a state: mix/stem WAVs, command logs, metadata,
  waveform text, and listening reports.

### DSP Effects (Tension-Shaping)

| Effect | Description |
| --- | --- |
| `reverse` | full buffer reverse |
| `pitch` | phase-vocoder pitch shift ±12 semitones, duration preserved (loops stay in time) |
| `speed` | anti-aliased varispeed (tape-style: pitch follows speed; above 1× the layer plays from a band-limited copy) |
| `lowpass` / `highpass` | zero-phase 4th-order Butterworth magnitude (−3 dB at the cutoff), or a resonant biquad when a `q` is given (peak = Q, loop-continuous) |
| `bandpass` | resonant band around a center frequency |
| `reverb` | Freeverb-style 8-comb + 4-allpass network, loop-aware tail |
| `chorus` | three detuned modulated voices |
| `delay` | damped feedback echo with optional ping-pong repeats |
| `flanger` | swept short-delay comb |
| `phaser` | swept 6-stage allpass ladder |
| `distortion` | oversampled waveshaper: soft / warm / fuzz |
| `bitcrush` | bit-depth + sample-rate reduction |
| `stutter` | slice-repeat glitch, in time |
| `granular` | granular cloud with local grain spray |
| `normalize` | peak or RMS loudness normalization |
| `trim` | silence trimming |
| `fade` | fade in / out curves |
| `spatial` | spatial positioning: near, far, wide |

On daemon layers, delay and reverb fold their tails into a repeating loop.
A one-shot hit keeps the trailing echoes after its last dry sample. Applying
an effect at zero wet mix leaves both the audio and undo history intact.

### Listening (Analysis)

ORAM treats listening as an active circuit, not passive reception. The body is
also a resonator, a filter, a modulation system — a circuit that becomes
activated by external vibrations.

Four listening routes:

| Route | Alias | Listens like | Engine |
| --- | --- | --- | --- |
| `technical` | `spectral` | an audio engineer: spectrum, pitch, BPM, key, dynamics, speech/voice detection | local analysis |
| `descriptive` | `llm` | a sound designer: materials, space, source | `ORAM_LLM_BACKEND` CLI, or a feature-based description without one |
| `speculative` | | a poet: images and associations | `ORAM_LLM_BACKEND` CLI, or feature-based without one |
| `hybrid` (default) | | all three, plus a generation instruction for listen-and-generate | both |

The LLM routes run a local CLI (`codex` in a read-only sandbox, or `opencode`
when chosen explicitly); with `ORAM_LLM_BACKEND=none` (the default) they fall
back to descriptions built from the measured features. Nothing is sent to a
cloud service for listening unless that CLI does so.

Listening produces `listening_report.md` files with layer-by-layer analysis,
frequency content, amplitude/dynamics statistics, waveform visualization, and
optional natural language interpretation.

### Generation (Summoning)

ORAM generates sound textures, effects and music. Listen-and-generate steers
away from speech even when the source contains voice; ElevenLabs' voice
engines are used only when asked for by name. Engines:

| Engine id | Provider | Needs |
| --- | --- | --- |
| `stable-audio-3-local` (default, alias `local`) | Stable Audio 3 on this Mac | [one-time install](docs/setup/local-engine.md) |
| `local-mock` (alias `mock`) | procedural tones and noise | nothing |
| `stability-stable-audio-3`, `stability-stable-audio-25` | Stability AI | `STABILITY_API_KEY` |
| `stable-audio-25` | Stable Audio 2.5 via fal | `FAL_KEY` |
| `elevenlabs-sfx`, `elevenlabs-music`, `elevenlabs-tts`, … | ElevenLabs | `ELEVENLABS_API_KEY` |

API / auto can send prompts and source audio to a configured cloud provider.
Local keeps generation on the configured local service. Auto Listen uses Local
when a timed take ends, even in API mode. Manual Stop simply finishes the take.
If an explicit engine is unavailable or conflicts with the selected provider,
the request fails without switching providers.

Use `generate [prompt]`, `generate bed [prompt]` or `generate texture [prompt]`
for looping sound. In the Mac app and dashboard, `generate hit metal clang`
plays once. Choose **Retrigger** or type `retrigger layer 2` to hear it again.
Setting a loop region makes the hit repeat. Use `regenerate` for a new variation.

Listen-and-generate analyzes up to 12 seconds of the playing region, including
reverse playback, speed changes, sampler tuning and loop fades. Stable Audio
inpainting uses the original timeline and keeps samples outside the selected
ranges intact. The procedural engine records the seed for each take in its
effective settings.

### Session Archive (Trace of a State)

Each session archives as a complete trace:

```text
session_name/
├── session.json          # metadata, timestamps, engine config
├── commands.log          # chronological command log
├── mix.wav               # stereo mixdown
├── stems/
│   ├── layer_1.wav       # one per non-empty layer
│   └── layer_2.wav
├── lineage.json          # which layer was generated or forked from which
├── usage.json            # provider usage, when a provider was used
├── listening_report.md   # analysis report
└── waveform.txt          # ASCII waveform visualization
```

The archive includes a stem for each nonempty layer, including generated
audio. The ORAM Library holds separate copies of generated sounds.
`open session NAME` restores the layers. The next Save creates a new folder
and preserves the original. See the [session format](session_format.md)
for migration and recovery details.

### Auditum Record (`org.sonicfieldlabs.oram/1`)

ORAM includes a portable bridge (`oram.auditum_bridge`) for Auditum Record
(`auditum/1`) under the `org.sonicfieldlabs.oram/1` profile. Each active layer
maps to an encounter DAG (`encounter`, optional `derivation` for renders,
overdubs, forks, or DSP transforms, and automated `observation` telemetry with
`heard_allowed: false`), and multi-layer sessions export as a Tier 2
`auditum.collection/1` `session_weave` with `missing_member_policy: "surface_absence"`.
Portable exports hash generation prompts into `prompt_sha256` and never emit
raw prompt prose, private command text, credentials, or local filesystem paths.

Export a saved session from the CLI:

```bash
# Standalone collection + encounters JSON (works without optional auditum)
oram export-auditum ./oram_sessions/oram_0001 -o ./oram_0001.auditum.json

# Verified .auditum.d/ bundles + packed .auditum archives + collection.auditum.json
oram export-auditum ./oram_sessions/oram_0001 --bundle -o ./auditum_out

# Pack one slot into a single .auditum archive with verified embedded WAV audio
oram export-auditum ./oram_sessions/oram_0001 --slot 1 --embed-audio -o ./slot1.auditum
```

To seed an ORAM derivation layer from an upstream `.auditum` record (for
example from GERM or Khipu) while preserving cross-encounter lineage, use
`import_auditum_to_layer()`:

```python
from oram import import_auditum_to_layer, render_to_derivation_layer

seed = import_auditum_to_layer(upstream_bundle)  # decoded dict, or .auditum path when auditum is installed
derivation = render_to_derivation_layer(
    layer,
    parent_ids=[encounter_id],
    source_genesis_ids=seed["source_genesis_ids"],
)
```

`import_auditum_to_layer()` extracts `source_genesis_ids`, `subject`,
`summary`, `listening_context`, `orientation_sha256`, honest `media_absences`,
and optional authorized embedded audio metadata while ignoring private
`disclosures/` and refusing revoked or forgotten media fail-closed.

Current boundary / what does not exist yet:
- Standalone JSON collection export (`session_to_auditum()`, `oram export-auditum`)
  and decoded-dict import (`import_auditum_to_layer(dict)`) require no extra
  dependencies. Materializing, packing, and reading `.auditum` / `.auditum.d`
  containers on disk (`--bundle`, `export_encounter_bundle()`, path-based
  `import_auditum_to_layer(path)`) require the optional `auditum` package from
  `sonicfieldlabs/auditum-record` (not yet published on PyPI).
- Interactive TUI/daemon loading of `.auditum` archives directly into live
  looper audio slots is not wired yet; `import_auditum_to_layer()` returns the
  verified seed payload for programmatic integration.

## Command Grammar

All interaction flows through structured commands — tuning gestures that resolve
to bounded audio actions. Poetic language is accepted as input but must resolve
to validated operations.

### Recording and Transport

```text
record [layer N]          # capture into layer (also: record for 4 seconds / 2 bars)
overdub [layer N]         # layer new audio over existing
stop / stop overdub       # finish the current take without generating
retrigger [layer N]       # restart playback, keeping mute unchanged
kill / silence            # hard-silence all audio
select layer N
fork [layer N]            # copy a layer into an empty slot
undo / redo
```

### Layer Control

```text
mute layer N / mute all   # mute a circuit (unmute … to undo)
solo layer N              # isolate a circuit
clear layer N             # erase layer audio (say it twice to confirm)
set layer N volume 0.8    # set amplitude (0–2)
set layer N pan -0.5      # set stereo position (-1 left … 1 right)
louder / softer           # all layers up or down
```

### Effects (Tension-Shaping)

```text
reverse layer N           # reverse audio buffer
speed 0.5                 # tape-style varispeed (also: make it slower / faster)
pitch up 3                # pitch shift in semitones, duration kept
filter layer N lowpass 800 # filter with frequency (also: darker / thinner)
reverb layer N            # reverb wash (also: wash it in reverb)
chorus / delay / flanger / phaser
distortion / bitcrush     # saturation / reduction
stutter / granular        # glitch / granular synthesis (also: granulate softly)
stretch until it breathes # slow time-stretch
trim start / trim end / fade in / fade out
normalize
near / far / wide         # spatial placement (also: make it far away)
undo effect               # remove the last effect on the layer
```

### Generation (Summoning)

```text
generate [prompt]         # summon a texture
generate bed [prompt]     # summon a bed layer
generate texture [prompt] # summon a texture
generate hit [prompt]     # summon a percussive hit
regenerate                # re-summon with last prompt
generate from layer N     # listen to layer N, then generate a new layer from it
generate from layer N via speculative   # pick the listening route
```

### Listening (Listening Back)

```text
listen                    # listen to the selected layer (hybrid route)
listen layer N            # listen to a specific circuit
listen spectral|llm|speculative|hybrid
listen mix / describe     # analyze the full mix
```

### Session and System

```text
save / archive            # write the session archive
export                    # write the session archive and mix
name [session_name]       # name the session
open session [name]       # replace the layers with a saved session (undoable)
open last session         # the newest saved session
mode record|listen|loop|shape|summon|sleep
quit
```

Provider keys are managed from the shell (`oram credentials …`) or the app,
not by command.

## Generation jobs

Commands, the dashboard, the Mac app and the plug-in use the same generation
limits within a runtime. A queued message reserves a destination when one is
needed. The completion message names the actual layer or confirms a library
save. Reset, Silence and session recall prevent an old render from playing in
the new session. Completed audio can still arrive in the library.

The dashboard and Mac job controls can cancel a render. In the terminal use
`/jobs` and `/cancel job <id>` from keyboard mode. In the plug-in, **Cancel
placement** leaves the daemon free to save to the library. Cancellation
cannot guarantee that a running provider stops or reverses a charge.

For asynchronous HTTP generation use `POST /generate?wait=false` and keep
the returned `job_id`. Check `GET /jobs/{id}` or use `POST /jobs/{id}/cancel`.
Use one `Idempotency-Key` per intended submission. Keys expire when the
runtime restarts or the job leaves its 128-entry history. Check the library
before resubmitting after a connection loss. See the [job API and test
report](docs/audit/PHASE4.md) for dashboard paths, limits and outcomes.

## Local-First Model

The macOS app About view describes ORAM as a "Local-first BYOK sound
workstation." That is the intended boundary:

- No ORAM cloud account is required.
- The app talks to a localhost daemon.
- Provider keys are stored in macOS Keychain for the packaged app.
- Local Stable Audio 3 is the default engine once installed; the procedural
  mock engine is used only when chosen.
- ORAM has no telemetry. Every network connection it can make is listed in
  [docs/security/local-first-privacy.md](docs/security/local-first-privacy.md).
- Generated sounds and archives stay in the local ORAM Library.
- Every daemon route except `/health` requires the local bearer token when auth
  is enabled, and all local servers reject non-loopback `Host`/`Origin` headers
  (DNS-rebinding protection), even with `--no-auth`.
- An explicitly chosen engine or provider is never swapped for another one: if it
  is unavailable the request fails instead of falling back to a different
  (possibly cloud) engine. The status log names the engine that produced each
  sound.

## Install

Requires Python 3.11+.

```bash
cd oram
pip install -e ".[dev]"
```

For Whisper STT support:

```bash
pip install -e ".[dev,stt]"
```

For the optional dashboard and daemon:

```bash
pip install -e ".[dev,web]"
```

The development workflow also supports `uv`:

```bash
uv sync --extra dev --extra web
uv run pytest
```

## Run The Python Instrument

```bash
oram                              # start with defaults
oram run                          # equivalent explicit subcommand
oram --list-devices               # show audio devices
oram --mock-audio                 # run without audio hardware
oram --input-device 2             # select input device
oram --session-name grey_chapel   # name this session
oram --session-dir ./sessions     # choose archive directory
oram --no-stt                     # keyboard only, no voice
oram dashboard                    # browser dashboard with real audio by default
oram dashboard --mock-audio       # browser dashboard without audio hardware
oram daemon --mock-audio          # local app/plugin daemon on 127.0.0.1
oram export ./oram_sessions/oram_0001   # re-render an archive's mix and report
oram export-auditum ./oram_sessions/oram_0001   # export Auditum Record collection JSON (add --bundle for .auditum)
oram doctor                       # check audio, engines, local model, daemon
```

For local generation, install Stable Audio 3 once:

```bash
scripts/install_local_engine.sh   # Apple Silicon; see docs/setup/local-engine.md
```

## Keyboard Controls

```text
space     push-to-talk (in audio input mode: record / stop)
/         type a command
r         record selected layer (again to stop)
o         overdub selected layer
1-4       select layer
m         mute selected layer
M         solo selected layer
x         clear selected layer (repeat to confirm)
u / U     undo / redo
l         listen to the selected layer
a         analyze the mix (listening report)
g         listen and generate a new layer
f         fork the selected layer into an empty slot
d         cycle layer mode (recorder → looper → sampler)
s         save session
e         export mix
k         hard-silence audio
i         toggle prompt/audio input mode
tab       cycle mode
q         quit
```

## Dashboard Controls

The browser dashboard (click the `oram` title to open the About modal) provides
a visual control surface with:

```text
⏺  record from mic into selected layer
⊕  overdub onto selected layer
fx open DSP transforms (grouped: motion / tone / space / character)
✦  summon — listen to what's sounding and generate a new layer
●  record the master bus to a timed WAV
◉  export mix — bounce all layers to a WAV
⊘  silence playback and retain takes
+  add layer
```

The dashboard and macOS app open in **Command** mode. Type `stop` to finish a
take or `generate from layer 1` to use a source. Choose **Sound** for a literal
description such as “stop motion rain”. **Silence** mutes every layer and keeps
audio already captured. **Reset session** in Settings asks for confirmation,
clears the layers and can be undone. Finish active recordings before resetting.

Layer exports support WAV and AIFF at 16, 24 or 32 bits, and FLAC at 16 or 24
bits. Repeated exports receive numbered filenames. Session mixes and stems
use 24-bit PCM WAV by default. A stem whose peaks would clip in PCM uses
32-bit floating-point WAV. Live master recordings also use floating-point WAV.

The `fx` panel now offers the full effect set as one-click chips: reverse,
slower, faster, stretch, stutter, darker, thinner, pitch up/down, reverb,
delay, near, far, wide, distort, fuzz, bitcrush, chorus, flanger, phaser,
granulate, and normalize.

Layer corners: top-left select/mute (right-click: solo), top-right export,
bottom-left generate, bottom-right clear. Drag on the waveform to set a loop
or use **Edit** to zoom and enter start and end times in seconds. Focus a
fade handle and use the arrow keys to adjust it or Home to reset it.
Volume strip supports drag, scroll, double-click for unity. Volume and pan move
the sound while you drag, and one undo reverts the whole drag. The settings
panel has a rescan button for audio devices; the dashboard also rescans by
itself when the browser sees a device plugged in or out.

Keyboard shortcuts in the dashboard:

```text
1-4       select layer
r         record selected layer or stop the current take
o         overdub selected layer
k         silence playback and retain takes
g         generate
l         listen (analyze selected layer)
⇧A        toggle auto mode
m         mute
u         unmute all
⌘E        export mix
⌘Z / ⇧⌘Z  undo / redo
⌘K        command palette
/         focus prompt
esc       close
```

## macOS App

The native app in `apps/macos` is a SwiftUI shell around the local Python ORAM
daemon. It launches or discovers `oram daemon`, stores provider keys in macOS
Keychain, controls recording/generation/listening/library workflows, and writes
generated sounds to the ORAM Library.

The main window holds the four layers, the fx panel, the command palette (⌘K)
and the audio/engine settings (devices, sample rate, saved sessions). Sheets
open the Library, provider setup and privacy notes; Settings has the update
check. The app needs a one-time [local engine install](docs/setup/local-engine.md)
for local generation; its first launch downloads Python and the locked packages,
which can take a few minutes.

Press ⌘⇧R to record the selected layer or stop the active take. Press ⌘⇧O
to overdub. **Record master** captures the whole mix independently.

Deleting a managed sound moves its folder to **Library Trash**. To recover
it, choose **Show Trash**, move the sound folder back under its original
`Sounds/year/month` directory and choose **Check index**. Keep both copies
if a conflict is reported. See [library recovery](docs/audit/PHASE7.md) and
[the rollback instructions](docs/audit/PHASE8.md) before downgrading.

Build and run locally:

```bash
apps/macos/script/build_and_run.sh --no-open
open apps/macos/dist/ORAM.app
```

Refresh the unsigned development DMG:

```bash
apps/macos/script/package_unsigned.sh
```

The app bundle, DMG, and checksums are generated locally under:

```text
apps/macos/dist/
```

## DAW Plugin

The plugin lives in `plugins/oram-plugin`. It is a JUCE CMake project with a
native realtime layer engine. The plugin uses the ORAM daemon only for
control-plane work: parsing commands, generation, provider discovery, and
library access.

Supported build targets:

- Audio Unit: `ORAM.component`
- VST3: `ORAM.vst3`
- Standalone debug app: `ORAM.app`

Current plugin features:

- mono-in/mono-out and stereo-in/stereo-out effect layouts
- four native layers with record, overdub, mute, solo, clear, volume, and pan
- loop regions and host-input monitoring
- typed ORAM command parsing through the daemon
- generation through local audio, ElevenLabs, or Stability routing, then WAV
  import into native plugin layers
- native state serialization for parameters and layer audio
- basic plugin-side DSP actions including reverse, speed/pitch-ratio, filters,
  reverb/spatial-far, fades, and trim

Build:

```bash
plugins/oram-plugin/scripts/build.sh
```

Install debug AU/VST3 into the current user's macOS plugin folders:

```bash
plugins/oram-plugin/scripts/install_debug_macos.sh
```

Validate the installed debug plugin on macOS:

```bash
plugins/oram-plugin/scripts/validate_macos.sh
```

Create ad-hoc signed release zips and checksums:

```bash
plugins/oram-plugin/scripts/package_macos.sh
```

Set `ORAM_PLUGIN_SIGN_IDENTITY` and `ORAM_PLUGIN_NOTARY_PROFILE` to use
Developer ID signing and Apple notarization.

The plugin discovers the daemon through:

```text
~/Library/Application Support/ORAM/oram-daemon.json
```

Plugin architecture notes: [docs/architecture/daw-plugin-architecture.md](docs/architecture/daw-plugin-architecture.md).

## BYOK Provider Setup

Packaged app usage stores keys in Keychain:

```text
service: com.sonicfieldlabs.oram
account: provider:elevenlabs
account: provider:stability
```

Terminal setup:

```bash
oram credentials set elevenlabs
oram credentials set stability
oram credentials status
oram credentials test elevenlabs
oram credentials test stability
```

Provider keys are optional: without them ORAM uses local Stable Audio 3 (once
installed) or the mock engine when you choose it. See:

- [docs/providers/elevenlabs.md](docs/providers/elevenlabs.md)
- [docs/providers/stability.md](docs/providers/stability.md)

## Configuration

Environment variables:

Environment variables (shown with their defaults):

```text
ORAM_SAMPLE_RATE=44100          # 22050 | 44100 | 48000 | 96000
ORAM_BLOCK_SIZE=512
ORAM_BIT_DEPTH=24               # 16 | 24 | 32
ORAM_REC_FORMAT=wav             # wav | aiff | flac
ORAM_INPUT_DEVICE=              # device index or name; empty = system default
ORAM_OUTPUT_DEVICE=
ORAM_SESSION_DIR=./oram_sessions  # the daemon and app use ~/Music/ORAM Library/Sessions
ORAM_LIBRARY_DIR=~/Music/ORAM Library
ORAM_STT_BACKEND=off            # off | whisper | elevenlabs | mock
ORAM_GENERATOR_BACKEND=local    # local | mock | elevenlabs | auto (mock: auto may use procedural audio; elevenlabs/auto: legacy ElevenLabs gateway)
ORAM_LLM_BACKEND=none           # none | codex (read-only sandbox) | opencode (unsandboxed, opt-in)
ORAM_AUTO_LISTEN=false
ORAM_DEFAULT_LISTENING_ROUTE=hybrid
ORAM_DEFAULT_ENGINE=stable-audio-3-local
ORAM_DASHBOARD_TOKEN=
ORAM_NETWORK_ALLOWLIST=         # replaces (does not extend) the provider host list
ELEVENLABS_API_KEY=
STABILITY_API_KEY=
FAL_KEY=
```

Precedence: command-line options > environment (including `.env` in the
project root or the working directory) > defaults. There is no config file.
An invalid value stops ORAM with a message naming the variable.

Safe defaults: `generator_backend=local`, `llm_backend=none`,
`auto_listen=false`. Cloud credentials are never required for the core looper.

See [.env.example](.env.example) for a complete template.

## Security

ORAM is local-first: no hosted ORAM server is required, no telemetry is enabled by
default, and provider credentials are never exposed in local state responses.

The dashboard and daemon bind to `127.0.0.1` by default.

To expose the dashboard on the local network:

```bash
export ORAM_DASHBOARD_TOKEN=<local-token>
oram dashboard --allow-lan
```

- Host checking: a loopback-only dashboard answers only requests whose `Host`
  is `127.0.0.1`, `localhost` or `[::1]`, which blocks DNS rebinding.
- Token authentication: when `ORAM_DASHBOARD_TOKEN` is set, all `/api/` endpoints
  require `Authorization: Bearer <token>` or the session cookie.
- WebSocket auth: when a token is set, WebSocket connections must include
  `?token=<token>` in the URL.
- Origin checking: WebSocket connections from non-localhost origins are rejected
  unless `--allow-lan` is used.
- No secrets in state: `/api/state` and daemon `/state` do not expose provider
  keys.

Run:

```bash
oram doctor --privacy
```

Privacy notes: [docs/security/local-first-privacy.md](docs/security/local-first-privacy.md).

## Architecture

```text
record → resonate → listen → transform → generate → return
```

Core architecture:

- [architecture.md](architecture.md)
- [docs/architecture/local-engine-boundary.md](docs/architecture/local-engine-boundary.md)
- [docs/architecture/daw-plugin-architecture.md](docs/architecture/daw-plugin-architecture.md)

Command grammar:

- [commands.md](commands.md)

Session archive format:

- [session_format.md](session_format.md)

Design principles:

- [concept.md](concept.md)

## Design Principles

**Constrained vocabulary**: commands map to bounded actions. Poetic language is
accepted as input but must resolve to structured, validated operations.

**Offline transforms**: expensive DSP happens outside the realtime audio
callback. The callback only does bounded, predictable work.

**Graceful degradation**: if STT fails, keyboard controls remain. If the LLM
is unavailable, the deterministic parser handles commands. If generation fails,
existing loops continue.

**Minimal identity**: the interface is monochrome-first, lowercase, austere.
The complexity lives inside the loop, not in the chrome.

**Sound as material**: ORAM treats sound not as notation or signal, but as
a changing field of tensions. Not stable objects, but flowing resonant states.
Not notes, but unstable entities. Not fixed frequencies, but living circuits
of relation.

## Development Checks

```bash
uv run --locked --extra dev ruff check src tests
uv run --locked --extra dev pytest -q
node --check src/oram/web/static/app.js
(cd apps/macos && swift build)
plugins/oram-plugin/scripts/build.sh
plugins/oram-plugin/scripts/validate_macos.sh
plugins/oram-plugin/scripts/package_macos.sh
```

CI runs the Python tests, ruff and the dashboard syntax check on Linux
(Python 3.11) for every pull request and push to `main`. Pushes to `main` also
run the Python tests on macOS (Python 3.14) and build the macOS app. The plugin
core is built and tested whenever the plugin changes.

The current debug plugin artifacts are produced under:

```text
plugins/oram-plugin/build/ORAMPlugin_artefacts/Debug/
```

## Manual Smoke Test

1. `oram --list-devices`
2. `oram --mock-audio`
3. `oram` with a microphone
4. Press `r`, make sound, stop recording
5. Confirm loop playback
6. Press `2`, record a second layer
7. Mute layer 1
8. Reverse layer 2
9. Type `/` then `generate bed low drone` (with `--mock-audio` and
   `ORAM_GENERATOR_BACKEND=mock`, or after installing the local engine)
10. Export session
11. Open exported WAV
12. Inspect `session.json`, `commands.log`, and `listening_report.md`

## Troubleshooting

No audio devices found: check system audio permissions. On macOS, grant terminal
or ORAM access in System Settings > Privacy & Security > Microphone.

Audio dropouts: try increasing block size with `--block-size 1024`.

STT not working: run with `--no-stt` for keyboard-only mode. Check that Whisper
is installed with `pip install -e ".[stt]"`.

Plugin does not see the daemon: start `oram daemon --mock-audio` and confirm
`~/Library/Application Support/ORAM/oram-daemon.json` exists.

Audio Unit discovery issues: run `plugins/oram-plugin/scripts/validate_macos.sh`,
restart the DAW or AudioComponent registrar, then retry host/plugin scanning.

Import errors: ensure you installed from the project root.

### Provider output limits and reproducible development

Use `uv sync --locked --extra dev` and `uv run --locked --extra dev pytest -q` for the reviewed
runtime/development graph. Optional STT and MIDI extras are resolved in the lockfile but are not
required by the default checks; model weights are not installed by these commands.

Stable Audio adapters accept at most 96 MiB of encoded audio bytes, 24 million frames, 400 seconds,
192 kHz, and two channels. HTTP responses have a separate bounded base64-envelope allowance.
Redirects and HTTP compression are rejected. Cloud downloads require an allowlisted HTTPS host.
Local Stable Audio requests and result URLs must use loopback hosts. A local adapter is an operator-trusted service and may return local result files.
