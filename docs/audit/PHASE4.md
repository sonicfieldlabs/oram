# Phase 4 · Generation jobs and client recovery

**12 December 2026 · ORAM 0.4.3 · starting checkpoint `6c9ac6a`**

[Delivery plan](PLAN.md) · [Original findings](PRODUCT.md) · [Offline probe output](phase4.jsonl) · [Previous phase](PHASE3.md)

Astra implemented and verified Phase 4 locally. The project owner chose local verification for this phase. No Sol review, paid calls, live provider credentials or model downloads were used.

## What changes for musicians

| Action | Result |
|---|---|
| Start two renders at once | The runtime reserves separate destinations. If all eligible slots are reserved, it reports busy. Recording always takes priority. |
| Record into a reserved empty slot | Automatic placement can use another originally empty, unchanged and unreserved slot. The completion message gives the actual destination. Explicit replacements stay bound to their original take. |
| Change the source or recall a session | A completed render stays in the library if it loses its right to play. Reset, Silence and recall invalidate old placements. An unstarted job can be cancelled before submission. |
| Cancel during inference | ORAM discards the result and releases the target. Local queued work can be stopped by the model service. Running work may continue and a remote provider may still charge. |
| Cancel during a library write | The save can finish. The layer remains untouched. A deadline releases the waiter and a late save updates the library. |
| Use Local | Local generation requires a loopback service. Unavailable engines, remote service URLs and conflicting provider choices fail closed. Auto may use a configured cloud provider. Speech transcription has its own backend setting. |
| Stop while another operation is slow | The terminal handles transport while speech recognition, interpretation, analysis and file operations run separately. A late interpretation cannot restart a stopped capture. Web transport has its own request path. |
| Generate in the plug-in | The daemon saves to the shared library and never places the result on its own layers. The plug-in checks its session again after file decode. **Cancel placement** leaves the library render running. |

The dashboard and Mac app show active jobs and cancellation controls. The terminal accepts `jobs` and `cancel job <id>` after pressing `/`. Plug-in Stop, Silence, Undo and Redo work without command parsing by the daemon. Clear asks for the same take again within five seconds. Bar recording uses host BPM and meter, assumes 4/4 if only BPM is reported, and requests seconds when tempo is unavailable. The editor displays the selected layer's peak and playhead, loop limits and adjustable fades.

## API and implementation choices

| Purpose | Daemon | Dashboard |
|---|---|---|
| Text generation | `POST /generate?wait=false` | `POST /api/generate/text?wait=false` |
| Layer generation | `POST /layer/generate` | `POST /api/generate` |
| Stable Audio | `POST /stable-audio/render?wait=false` | `POST /api/stable-audio/render?wait=false` |
| Capabilities | `GET /stable-audio/modes` | `GET /api/stable-audio/modes` |
| Summary | `GET /jobs` | `GET /api/jobs` |
| Full status | `GET /jobs/{id}` | `GET /api/jobs/{id}` |
| Cancel | `POST /jobs/{id}/cancel` | `POST /api/jobs/{id}/cancel` |

The daemon also accepts `/plugin/generate` and `/plugin/stable-audio/render` with the same wait option. Text and Stable Audio calls wait by default for compatibility. Layer generation and generation commands queue immediately. File inputs are captured before the asynchronous receipt. A receipt carries the job ID, description, state, source and reserved target. Use `layer` on the terminal result to identify the actual placement.

- **Capacity.** Four background slots per runtime are shared with listening. Each named provider has a limit of two generation workers. Automatic routing checks the resolved provider before submission. The plug-in admits one pending render per instance. A cancelled worker keeps its capacity until it returns.
- **Identity.** Send the same `Idempotency-Key` for the same intended request only. Keys are limited to 128 characters. A different payload under a retained key conflicts. The ledger retains at most 128 jobs in memory and exposes active workers plus eight recent completions in the summary. Restart and eviction end deduplication. A lost receipt warrants checking the library before a new submission.
- **Progress.** The states are queued, listening, rendering, saving, placed, saved_only, failed, cancelled, discarded and timed_out. Provider status is separate. The detailed response includes queue and execution milliseconds, any cancellation time to worker exit, saved clip count and worker activity. A partial batch preserves all returned clips and reports the requested and returned counts. Only the first clip is eligible for placement.
- **Timeouts.** ORAM uses a 1,860-second logical deadline to allow for the local provider's 1,800-second default. Individual network operations can fail earlier. An ambiguous paid request is never replayed automatically. Stable Audio uses the service job endpoint, falling back to the equivalent synchronous route only on HTTP 404 or 405 at submission. If the service disappears during a job, temporary input removal is deferred for one deadline interval.
- **Controls.** MLX chooses a decoder from its startup settings and model. Python accepts chunked decoding and one LoRA checkpoint. Text generation can request 1–16 clips. Audio edits produce one. The service rejects unsupported controls before inference. Records retain effective settings in SQLite and the audio metadata file. MLX and mock variations use successive seeds. Python records a shared batch seed and clip index. A cloud seed records what was sent unless the provider returns a different value.
- **Recovery.** The Mac client reloads discovery metadata with backoff from one to sixteen seconds. It invalidates old requests, applies an authoritative snapshot and refreshes the library on completion. The dashboard reconnects at its existing origin without replaying commands. A changed dashboard URL or token still requires opening the new authenticated URL.

## Local evidence

The [instrumented probes](probes.py) used synthetic one-second stereo tones at 48 kHz and a temporary library. Four of five concurrent library requests succeeded and one returned busy. The four workers started within the first rounded millisecond. Execution took 17–23 ms including synthetic audio construction and library storage, with 5,051,412 peak bytes traced by Python. This excludes untracked native allocations and model memory. The cancellation response took 0.04 ms and worker release took 61 ms including a deliberate 50 ms hold. The discarded job saved zero clips. These single-run observations are for reproduction only.

Two simultaneous renders placed on L1 and L2 with two undo steps. One Undo left one occupied layer. During an L1 recording the render landed on L2. Explicit Local with a conflicting Stability model was rejected and the legacy gateway received zero calls. An Auto preference alone still allowed the configured cloud substitute.

| Verification | Outcome |
|---|---|
| Python suite and Ruff | 1,061 tests passed. Static checks passed. |
| Dashboard handlers | 15 synthetic event tests passed. |
| macOS | Debug and release builds passed. Verified-download and stale-response fixtures passed. The Swift store automatically reconnected to a replacement loopback daemon with a new port and token, then received a new authenticated WebSocket frame. The daemon now detects idle disconnects without waiting for a heartbeat. Three consecutive replacement runs shut down cleanly. |
| Native | Six CTest cases passed including staged AU and VST3 smoke checks. The processor fixture passed ten consecutive runs with delayed daemon replies, host recall, Reset, cancellation, transport, confirmation and 3/4 bar recording. |
| Provider paths | An in-process Stable Audio job completed through the real HTTP routes using the mock provider. Tests inspected MLX arguments, Python model arguments and Stability multipart fields. Timeout spies counted one paid POST attempt per submission. |

The Mac integration test uses temporary metadata and empty provider registries. Run from the repository root in the development environment.

```sh
M=apps/macos/Sources/ORAMApp
build=$(mktemp -d)
swiftc "$M"/Services/{DaemonClient,DaemonManager,DeviceWatcher}.swift \
  "$M"/Models/Models.swift "$M"/Stores/AppStore.swift tests/DaemonReconnectTests.swift \
  -o "$build/reconnect-tests"
PYTHONPATH=src python tests/daemon_reconnect.py "$build/reconnect-tests"
```

## Remaining qualification

The embedded MLX runtime and model weights were unavailable. Cold and warm inference time, time to first sample, model memory and sound quality remain unmeasured. Live provider behavior, actual billing, physical audio devices, interactive Mac and browser layouts, and keyboard focus and resizing in production DAWs remain unverified. Staged host checks exercise the compiled formats. Phase 5 covers callback contention, writer pools and measured performance.
