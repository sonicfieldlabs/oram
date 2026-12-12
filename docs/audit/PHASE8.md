# Phase 8 · Local qualification and release notes

**Source integration can proceed. Distribution qualification remains open.** This is a development build of 0.4.3, starting at `7429651`. It keeps the current package version. A public release needs a distinct version, signing and the remaining acceptance checks below. No tag, provider request, notarization or public release was made.

## Test machine and coverage

12 December 2026, Apple M1 Max, arm64, macOS 27.2.1 (26B131), Swift 6.4.2, SDK 26.5, CMake 4.5.1, JUCE 8.0.17, Python 3.12.11, Node 22.22.0, Playwright 1.66.0. Audio was synthetic at 44.1 or 48 kHz, 64–512 frames. No hardware interface, driver or DAW was used. See [the qualification matrix](EVIDENCE.md).

- **Python and command handling.** 1,146 Python cases passed. Ruff, JavaScript syntax and 24 dashboard handler tests passed. A [shared transport contract](../../tests/fixtures/transport.json) drives the Python parser, dashboard, Mac fake daemon and plug-in processor. It caught inconsistent handling of Stop Overdub and Silence All.
- **Interaction.** The Chromium fixture ran against local synthetic routes at 390, 760 and 1040 px, with no live endpoint. Two Swift package tests passed, plus the separate authenticated daemon-replacement fixture. CI runs Mac client tests on affected PRs. The dashboard checks include Chromium. The native workflow watches the command fixture.
- **Update recovery.** Verified missing and ambiguous checksums, rejected HTTP status, missing file, truncated and zero-byte transfer, digest mismatch, cancellation, simultaneous publication and existing-name collisions. The old download remained byte-identical. A [loopback transfer](../../tests/download_transfer.py) used the real Swift URLSession to follow a redirect, reject a truncated response and reject a 404 even when the body matched the digest. A staged local app only replaces its predecessor after signing and verification. Standard Swift Build still fails on this CLT installation with a property-list error. The script retries this specific initialization failure with native SwiftPM, which Apple has deprecated.
- **Artifacts.** An isolated release app built and passed strict ad-hoc signature verification and plist validation. The packaged parser ran and the bundled uv archive checksum matched. The DMG passed hdiutil verification. All six native CTests passed including staged AU and VST3. The AU, VST3 and Standalone archives passed SHA-256 checks and strict ad-hoc verification again after extraction. The release manifest checked the app, wheel and native versions. All 164 tracked source files matched the copies inside the wheel and app byte for byte. Local ad-hoc signing establishes integrity for this rehearsal. There was no Developer ID identity available.
- **Install and rollback.** [The wheel exercise](phase8.py) created a new environment, installed the existing v0.4.3 wheel, saved a real session and library item, installed the candidate, reopened and migrated the session, then reinstalled the earlier wheel. The two builds have the same version so the fixture explicitly reinstalls each local wheel. The old session remained unchanged byte for byte. Both versions found the library audio after index conversion. The run passed offline after caching the dependencies.

## Reproduction

Build the older wheel from `git archive v0.4.3` in a separate temporary directory and the candidate with `uv build --wheel`. Keep the two wheel files in separate folders. Run `python docs/audit/phase8.py OLD_WHEEL NEW_WHEEL`. The script uses a temporary library and fresh virtual environment. It checks dependencies at each step.

Run Swift package tests from apps/macos with `swift test --disable-xctest` on full Xcode. For the tested standalone Command Line Tools installation use the following.

```sh
T="$(xcode-select -p)"
F="$T/Library/Developer/Frameworks"
export SDKROOT="$(xcrun --sdk macosx26.5 --show-sdk-path)"
swift test --disable-xctest --build-system native -Xswiftc "-F$F" \
  -Xswiftc -plugin-path -Xswiftc "$T/usr/lib/swift/host/plugins/testing" \
  -Xlinker -rpath -Xlinker "$F"
```

For an actual return to v0.4.3, quit the app and daemon, keep a copy of the library and sessions, then run `python -m oram_library.rollback "/path/to/ORAM Library"` with the **candidate** installed. This saves and verifies a backup of the SQLite index and converts managed paths to absolute paths for the older reader. Keep the library in place for that version. On return to the candidate, launch normally to migrate paths. Open the preserved earlier archive in the older build. Do not overwrite a migrated session with the older writer.

## Package recovery

The local Mac and plug-in scripts assemble complete packages under a temporary directory on the destination volume. They check each image or archive before moving any output, publish checksums last and restore the earlier files if a move fails. A transient disk image verification failure left the previous DMG byte-identical and the app signature valid. Verification retries once in case macOS still holds the newly created image open. The [publication tests](../../tests/test_release_packaging.py) exercise incomplete input, a failed second move, overlapping publication and success.

If a process is killed during publication, let any running builds finish. Inspect the hidden `.oram-publishing` and `.package.*` folders in the output directory. The former holds the previous files already moved aside. Restore those alongside the unchanged files, verify the set against its original checksums and remove the empty `.oram-publishing` directory before retrying.

## Audio measurements

[Raw runs](phase8.jsonl) use [the Phase 5 harness](phase5.py) with three runs of 4,000 blocks per case. The historical comparison uses matching `base` rows in [phase5.jsonl](phase5.jsonl). Hashes matched across all 21 matched audio workloads. There were zero capture losses, writer drops or callback errors. Every written file matched its rendered samples. These offline timings include scheduler jitter.

| Frames | Speed | Base median p99.9 µs | Candidate median p99.9 µs | Candidate max µs | Over deadline |
|---|---|---|---|---|---|
| 64 | 1× | 826 | 180 | 522 | 0 |
| 64 | 1.5× | 784 | 588 | 2744 | 4 |
| 128 | 1× | 829 | 162 | 466 | 0 |
| 128 | 1.5× | 800 | 506 | 711 | 0 |
| 512 | 1× | 1789 | 429 | 661 | 0 |
| 512 | 1.5× | 1490 | 780 | 1236 | 0 |
| 512 writer | 1× | 562 | 310 | 524 | 0 |

The 17 kHz input at 2× measured −108.2 dBFS for cold and warm reads. Both prepared high-ratio sampler examples matched their references and reported zero misses. Zero, one and four-client state probes are in the same file. The 64-frame accelerated profile had four overruns and remains unqualified. The [Phase 5 hardware and memory caveats](PHASE5.md) still apply.

## Open release checks

1. Run a paced 30-minute four-layer device session with both capture and writing. Measure round-trip latency, drop counters and matched native memory load. Include unplug/reconnect and full-disk recovery.
2. Complete [the listening pass](PHASE6.md) with real speech and field recordings before approving sound defaults. Verify VoiceOver, contrast, shortcuts, packaged Finder reveal and live cancellation with actual providers.
3. Check AU and VST3 in supported DAWs, host recall, automation, resize and offline bounce. Registered AU validation and third-party VST3 validators were unavailable.
4. Confirm normal full-Xcode builds, Developer ID signing, notarization, clean Mac installation, upgrade and rollback of the distributed app and the end-to-end update download. The wheel exercise and loopback transfers cover a subset of those checks.
