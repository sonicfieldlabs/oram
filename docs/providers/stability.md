# Stability AI Provider

ORAM supports Stable Audio 3 through the Stability API and local services.
The Python backend also supports one LoRA checkpoint per render.

## Configure In The macOS App

1. Open Provider Setup.
2. Paste the Stability AI API key.
3. Save to Keychain.
4. Pick Stable Audio in the generator selector.

The app writes the key directly to:

```text
service: com.sonicfieldlabs.oram
account: provider:stability
```

## Configure In The Terminal

```bash
oram credentials set stability
oram credentials status
oram credentials test stability
```

Then select the engine explicitly when using daemon/app generation:

```text
stability-stable-audio-3
```

The older Stable Audio 2.5 adapter remains available as:

```text
stability-stable-audio-25
```

## Stable Audio 3 Modes

Read `GET /stable-audio/modes` for backend defaults, model choices, ranges
and variation limits. Use `POST /stable-audio/render?wait=false` to render
into the daemon session or `POST /plugin/stable-audio/render?wait=false`
for library-only output. See [job lookup and cancellation](../audit/PHASE4.md).

| Mode | Input and limits |
|---|---|
| Generate | Prompt, up to 16 clips |
| Morph | Source audio, prompt and noise depth, one clip |
| Continue | Source audio and requested duration, one clip |
| Inpaint | Source audio and explicit ranges, layer markers or loop, one clip |
| LoRA Mixer | Python text generation with one checkpoint and strength |

Use `decoder=auto`. The service selects the decoder. Only Python accepts
`chunked_decode`. Interval automation, multiple LoRAs and latent mode are
unavailable. The mock backend produces test tones or silence.

## Developer Fallback

`.env` remains supported for development:

```bash
# STABILITY_API_KEY=<developer-key>
# Optional: override the Stability API route if the public SA3 endpoint changes.
# ORAM_STABLE_AUDIO_API_URL=https://api.stability.ai/...
```

Keychain is preferred for packaged app usage.

## Local Stable Audio 3 Service

ORAM can launch the built-in service or use a loopback service. Example
settings for a separately managed MLX service follow.

```bash
ORAM_STABLE_AUDIO_SERVICE_URL=http://127.0.0.1:8765
ORAM_STABLE_AUDIO_LOCAL_PROVIDER=stable_audio_mlx
ORAM_STABLE_AUDIO_LOCAL_MODEL=medium-mlx
```

ORAM posts once to `/jobs/submit`, then polls `/jobs/{id}`. Only an HTTP
404 or 405 on submission enables the older synchronous mode route
(`/generate`, `/audio-to-audio`, `/inpaint` or `/continue`). A timeout never
triggers a second submission.

Responses may be raw audio, base64 audio, a local `audio_path`, a JSON object
containing an audio URL, or a GERM `audio_files` result served through
`/files/...`. Model rendering must stay in this companion service, not in plugin
or realtime audio callbacks.

## Privacy

Stability AI receives prompts, parameters and any source audio needed by
the selected API mode. Auto routing can select a configured cloud provider.
Local generation uses loopback only. ORAM does not send the key to
any ORAM-operated server.
