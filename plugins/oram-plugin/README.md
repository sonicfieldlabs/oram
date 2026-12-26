# ORAM Plugin

Native DAW plugin target for ORAM. This is alpha software: it builds, installs,
and supports validation against staged bundles. DAW recall and hardware behavior
require host-specific qualification.

This target keeps realtime audio inside the plugin process and uses the local
ORAM daemon only for control-plane work such as command parsing, generation,
provider discovery, and library storage.

## Build

Use JUCE 8.0.17 (the upstream 8.0.17-security tag) through CMake, or place that checkout at:

```text
plugins/oram-plugin/JUCE
```

Then configure and build:

```bash
plugins/oram-plugin/scripts/build.sh
```

On macOS this builds Audio Unit, VST3, and Standalone formats.

To install the debug AU/VST3 into the current user's plugin folders:

```bash
plugins/oram-plugin/scripts/install_debug_macos.sh
```

To verify the staged bundles, run the following command. Set `ORAM_PLUGINVAL` or
`ORAM_VST3_VALIDATOR` to an available behavioral validator. In a test account
with the same AU installed, set `ORAM_RUN_AUVAL=1` to validate its registered component.

```bash
plugins/oram-plugin/scripts/validate_macos.sh
```

The native regression tests cover the audio core, processor undo and recall,
and the staged AU and VST3 bundles. CTest records a 197-frame take through
the processor. AudioToolbox and a JUCE VST3 host each restore it and check
the marker positions and levels from the first frame across irregular buffers.
Neither host installs a plug-in.

```bash
cmake -S plugins/oram-plugin -B plugins/oram-plugin/build -DORAM_BUILD_TESTS=ON
cmake --build plugins/oram-plugin/build --target ORAMCoreTests ORAMProcessorTests ORAMAUSmoke ORAMVST3Smoke
ctest --test-dir plugins/oram-plugin/build --output-on-failure
```

The core tests enable `ORAM_LOCK_AUDIT` by default. They check heap activity
and hold time during control publication, verify numbered input under editor
contention and save a live stereo overdub. The separate
[Phase 5 stress protocol](../../docs/audit/PHASE5.md) runs without allocator
instrumentation. Pull requests run the core and processor tests in CI.

To create release zips and checksums:

```bash
plugins/oram-plugin/scripts/package_macos.sh
```

Release packages are ad-hoc signed by default. Set `ORAM_PLUGIN_SIGN_IDENTITY`
to a Developer ID Application identity and `ORAM_PLUGIN_NOTARY_PROFILE` to a
notarytool keychain profile when making distributable builds.

## Current Features

- Audio Unit, VST3, and Standalone targets.
- Mono and stereo effect layouts.
- Four native realtime layers with record, overdub, mute, solo, clear, volume,
  pan, and loop regions.
- Editable Start and End markers, fade percentages and a Full button to restore
  the entire take. Marker edits support Undo and Redo.
- Host-input monitoring, loop level and selected-layer playhead readouts.
- Command parsing through the local daemon, applied to plugin-owned state.
- Generation through Local SA3, ElevenLabs, or Stability routing, with returned
  WAV files imported into native layers.
- State serialization for parameters and layer audio.
- Reverse, varispeed, smooth fades and silence trimming. Trim checks both
  channels and retains 100 frames of margin where available. Varispeed, imports
  and host sample-rate changes use a band-limited windowed-sinc resampler.
- Lowpass and highpass use the requested cutoff as the −3 dB point relative
  to the passband. Specifying Q selects a resonant filter. Bandpass accepts Q
  as well. The filter starts with the loop's own history.
- Reverb uses damped stereo reflections, a 12 ms predelay and the daemon's
  room and width settings. The tail wraps into the take to preserve its length.
  Spatial-far also reduces level and filters the highs. These effects run
  offline and can take longer on long or high-rate recordings.

## Runtime Boundary

- The processor owns the live playback and capture cursors. Each block
  consumes a complete set of controls and publishes progress without taking
  an editor lock. A control thread waits for any reader of the old sample
  storage to finish before releasing it. Audio preparation, history changes
  and host state serialization run outside the callback.
- A fresh recording exposes only its completed prefix. Saving a live overdub
  preserves the original stereo samples of each group before its first
  write during Save. All groups belong to one block boundary. The host
  state format stays compatible with earlier versions.
- Undo/redo keep per-layer steps (the touched layer's previous buffer), not
  copies of the whole session, and swapping a step back in is O(1).
- Restored host state is range-checked (volume, pan, loop points, selection)
  before it reaches the audio thread.
- The editor/control thread may call the daemon over localhost.
- Generated audio is returned as an ORAM Library WAV path and imported into a
  native plugin layer outside the render callback.
- The plugin does not share live daemon layer state.
- The plugin owns its DAW session state and serializes it through the host.

## Local Daemon

Run the daemon from the repository while developing:

```bash
uv run --extra web oram daemon --host 127.0.0.1 --port auto
```

The plugin discovers it from:

```text
~/Library/Application Support/ORAM/oram-daemon.json
```

## Remaining Alpha Work

- DAW smoke tests across Logic, Ableton, Reaper, and other hosts.
- VST3 validator/host validation beyond JUCE module-info generation.
- Native parity for granular effects, true independent pitch/time-stretch,
  listening workflows, and audio-to-audio generation.
- Developer ID signing and notarized distribution packages.
