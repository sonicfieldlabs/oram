# ORAM session format

ORAM writes schema 3.0. A saved session contains the audio and controls needed to play it without access to the original library or generation provider.

## Archive contents

```text
oram_sessions/
  oram_0001/
    session.json
    mix.wav
    stems/
      layer_1.wav
      layer_3.wav
    commands.log
    lineage.json
    usage.json
    listening_report.md
    waveform.txt
```

- **Mix** is a stereo 24-bit PCM WAV rendered at the session rate, with playback settings, gain, pan, mute, solo and limiting applied. It starts at the region origins and runs for the longest audible cycle.
- **Stems** contain the full audio of every nonempty slot, including muted layers and effects already rendered into the samples. Stems precede playback controls and mixer gain. ORAM uses 24-bit PCM WAV by default. If the samples exceed the range of 24-bit PCM, ORAM uses 32-bit floating-point WAV for that stem to preserve the peaks. This can happen after rate conversion or when opening older floating-point recordings.
- **Commands and provenance** are stored in `commands.log` and `lineage.json`. Each line of the command log is a JSON object with a timestamp, original text, parsed action and result. The archive can also include a provider usage log in `usage.json`.
- **Reports** include a text waveform and a listening report for the saved revision.

## Reading session.json

The manifest lists the session ID, scene, sample rate, optional BPM, selected layer, commands, layers and output locations. `date` is the creation time. `saved_at` is the save time. `edit_revision` identifies the snapshot within the editing session.

| Layer field | Meaning |
|---|---|
| `id`, `layer_id` | One-based slot number and stable layer identifier. Empty slots are omitted. |
| `take_id`, `audio_id` | Identity of the take and its immutable audio revision. Forks have distinct takes and can share audio. |
| `parent_take_id`, `parent_layer_id` | Source take and source slot when known. A slot can be reused, so the take ID distinguishes successive sources. |
| `unresolved_parent_layer_id` | A historical source slot from an older session when the source is missing or points to itself. ORAM keeps this reference out of the live lineage tree. |
| `stem`, `frames`, `sha256` | File name relative to `stems/`, frame count and SHA-256 digest of the entire WAV file. |
| `playback` | Level, pan, solo, speed, direction, layer mode, looper and sampler controls, and effect settings. |
| `inpaint_regions` | Pairs of source-frame positions. Each range includes its first frame and excludes its end. |
| `source_type`, `generation_prompt`, `engine_provider`, `generation_engine`, `generation_model`, `listening_route` | Source and generation details when available. |

Looper offsets, sampler endpoints, fade lengths and inpaint ranges use the stem's sample clock. A zero loop or sampler end means the end of the buffer. On rate conversion ORAM rounds each coordinate once to the nearest destination frame. It preserves the zero end marker and keeps short valid regions at least one frame long.

The command log is a record of the session. Opening uses the saved audio and controls without replaying commands. Live playheads, recording buffers, in-flight jobs, filter caches and undo history are transient.

## Opening, converting and saving

- `open session NAME` reads and checks the archive before replacing the live layers. The reader accepts older manifests, including 2.1 archives with named stems and 2.2 archives with older sampler settings. Fields missing from an older archive receive defaults.
- Opening at a different sample rate converts the audio and its markers in memory. The first Save after Open writes a new folder and preserves the original. Undoing Open restores the previous working session and its Save destination.
- If a Save is interrupted between folder renames, Sessions and Open check the previous archive at its original rate. ORAM restores it only when validation succeeds and its destination is free.
- Subsequent saves update the working archive. The Export command creates a separate archive. Manual layer and audible mix exports use the selected format and bit depth. Live master recording uses 32-bit floating-point WAV.
- `oram export ./oram_sessions/oram_0001` refreshes the existing mix, waveform and listening report from the stems. It keeps the source manifest, stems, logs and notes.
- `oram export-auditum ./oram_sessions/oram_0001` exports a portable Auditum Record (`org.sonicfieldlabs.oram/1`) `session_weave` JSON without leaking prompts, credentials or local paths; pass `--bundle` (or a `.auditum` target with `--slot N`) when the optional `auditum` package is installed to write verified `.auditum` archives.

See [Phase 3 verification](docs/audit/PHASE3.md) for migration and failure recovery checks.
