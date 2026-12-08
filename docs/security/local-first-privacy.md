# Local-First Privacy

ORAM is open source, local-first, and BYOK.

## Defaults

- No hosted ORAM server or account is required.
- ORAM has no telemetry, analytics or crash reporting.
- Without provider keys, ORAM makes no network requests while you play:
  recording, effects, listening, the local Stable Audio 3 engine and the mock
  engine all run on the machine.
- Provider keys are stored locally, with macOS Keychain as the packaged app
  path.
- The dashboard and daemon bind to `127.0.0.1` and reject requests whose
  `Host` or `Origin` is not loopback.

## Every Network Connection

| When | Destination | What is sent |
| --- | --- | --- |
| You generate with ElevenLabs | `api.elevenlabs.io` | prompt, duration, your key; for speech-to-text, the spoken command audio |
| You generate with Stability AI | `api.stability.ai` | prompt, settings, source audio for audio-to-audio modes, your key |
| You generate with fal | `fal.run`, then `v3.fal.media` / `storage.googleapis.com` for the result | prompt, settings, your key |
| `ORAM_LLM_BACKEND=codex` or `opencode` | whatever service that CLI uses | the typed or spoken command text, and listening statistics for descriptive listening |
| macOS app, first launch | `github.com`, `pypi.org` and `files.pythonhosted.org` via `uv` | requests for Python and the locked package versions |
| macOS app, "Check for Updates" (only when you choose it) | `api.github.com`, `github.com` | a request for the latest release; the download if you accept it |
| `scripts/install_local_engine.sh` (only when you run it) | `github.com`, `huggingface.co` | requests for the model code and weights |
| `ORAM_STT_BACKEND=whisper`, first use | the Whisper model host | a model download |

Cloud provider calls go only to HTTPS hosts on the allowlist above.
`ORAM_NETWORK_ALLOWLIST` (comma-separated) **replaces** that list rather than
adding to it, so include the default hosts you still need. Hosts listed there
may also be reached over plain HTTP by local adapters (for example a Stable
Audio service on another machine you run).

ORAM does not send provider keys to Sonic Field Labs, ORAM infrastructure, or
telemetry services.

## Where Keys Live

Provider keys are stored in macOS Keychain:

```text
service: com.sonicfieldlabs.oram
account: provider:elevenlabs
account: provider:stability
```

The packaged app cannot share its Keychain items with the separately signed
daemon, so it hands keys to the daemon over the authenticated localhost API;
deleting a key in the app deletes it from both.

Developers can still use `.env` as a fallback, but packaged app workflows should
use Keychain. A Replicate token can be stored, but ORAM has no Replicate engine
yet and never sends it anywhere. A Hugging Face token is only used by the local
Stable Audio installer to download weights.

## Local Files

```text
~/Music/ORAM Library/                         generated sounds, sessions, exports, library database
~/Library/Application Support/ORAM/           daemon metadata (owner-only), daemon.log, app Python environment
~/Library/Application Support/ORAM/stable-audio-3/   local model code and weights, if installed
```

Session archives and generated sound metadata include prompts, provider names,
models, tags, and file paths. They do not include provider credentials; command
logs and state sent to clients pass through redaction for key-shaped text.

## Diagnostics

Run:

```bash
oram doctor            # audio, engines, local model, daemon
oram doctor --privacy  # plus credential status, network allowlist, LAN warnings
```

Neither prints secrets.
