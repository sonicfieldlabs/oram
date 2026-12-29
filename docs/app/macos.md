# ORAM macOS App

The macOS app lives in `apps/macos` and is a SwiftUI shell around the local
Python ORAM daemon.

## Development Build

```bash
apps/macos/script/build_and_run.sh --no-open
```

The script builds the SwiftPM executable and stages:

```text
apps/macos/dist/ORAM.app
```

Use the Codex Run action or omit `--no-open` to launch the app.

## Runtime Model

The app:

- reads `~/Library/Application Support/ORAM/oram-daemon.json`
- launches the bundled `uv` helper, or the developer `uv` on PATH, when no
  daemon is reachable
- on first launch, `uv` downloads Python and ORAM's packages (from PyPI and
  python.org) before the daemon answers; the app shows "starting engine" until
  then instead of "offline"
- finds local Stable Audio 3 in `~/Library/Application Support/ORAM/stable-audio-3`
  (install it with `scripts/install_local_engine.sh`; the app bundle ships no
  model code)
- checks for updates only when asked, against GitHub's latest-release API
- uses the bundled `Contents/Resources/oram-python` project when launched from
  the repository DMG
- stores provider keys directly in Keychain
- calls the daemon over localhost
- passes its PID to the daemon (`--parent-pid`) so the daemon exits with the app,
  even after a crash or force-quit
- on quit, asks the daemon it launched to shut down (`POST /shutdown`) and
  terminates it if it does not exit; a daemon started from a terminal is left
  running
- replaces a running daemon whose version differs from the bundled engine
- deletes provider keys from both the app Keychain and the daemon
- never displays a stored provider key by default
- bundles the ORAM logo as an app resource and dashboard header image
- follows the daemon's WebSocket for live state; meters and playheads are
  observed separately, so the rest of the window redraws only when something
  else changes, and frames are decoded off the main thread
- after an action, reloads only what the action touched (the library after a
  generation, devices after settings, providers after a key change) and shows
  the daemon's own message when it refuses
- sends volume while a strip is dragged (one undo step per drag)
- rescans audio devices when CoreAudio reports one plugged in or out
- writes daemon output to `~/Library/Application Support/ORAM/daemon.log`,
  keeping the previous launch's output; past 5 MB it moves to `daemon.log.1`

## App Sections

- Dashboard (`ContentView`: layer transport, waveforms, loop/fade/inpaint editing, FX palette, command & sound prompt, agent log, and command palette)
- Library (search, paged loading, favourite, reveal, drag-to-DAW, delete)
- Provider setup (Keychain API keys)
- Settings (audio devices, sample rate, block size, bit depth, format, Stable Audio local controls, and update checker)
- Privacy & security

## Provider Setup

The Provider setup sheet supports ElevenLabs and Stability AI. Keys are written
directly to macOS Keychain under `com.sonicfieldlabs.oram` and the daemon refreshes its
engine registry after Keychain changes, so Stable Audio becomes selectable after
the Stability key is saved.

## DAW Movement

The library browser exposes generated sound files as draggable file URLs. DAWs
that accept Finder-style file drags can import ORAM-generated WAV files directly
from the library list.
