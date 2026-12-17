# Local Stable Audio 3

ORAM's default generation engine, `stable-audio-3-local`, runs Stability AI's
Stable Audio 3 on your own machine. ORAM does not ship the model code or its
weights. Until you install them, local generation reports that the engine is
not installed, and you can still use a cloud provider (BYOK) or the procedural
`mock` engine.

## Install

From a checkout of this repository:

```bash
scripts/install_local_engine.sh
```

On an Apple Silicon Mac this installs the MLX engine:

1. It clones [Stability-AI/stable-audio-3](https://github.com/Stability-AI/stable-audio-3)
   at the revision ORAM was tested with into
   `~/Library/Application Support/ORAM/stable-audio-3`.
2. It runs that repository's own `optimized/mlx/install.sh`. The installer
   creates a private Python environment and asks which models to download
   from Hugging Face (`stabilityai/stable-audio-3-optimized`).

`medium` gives the best quality and is several GB. `sm-sfx` and `sm-music`
are small and fast. Run the script again to add models or to move to the
pinned revision; it leaves a checkout with local changes alone.

The terminal instrument, the dashboard, the daemon and the macOS app all find
this location without any setting. Check the result with:

```bash
oram doctor
```

### Other options

```bash
scripts/install_local_engine.sh --dest /path/to/stable-audio-3   # then set GERMINATOR_MLX_REPO_DIR
scripts/install_local_engine.sh --provider python                # PyTorch engine, any platform
scripts/install_local_engine.sh --yes                            # no prompt before installing uv
```

The PyTorch engine is installed into the Python environment that runs ORAM
(`ORAM_PYTHON`, default `python3`). Select it with:

```text
ORAM_SA3_PROVIDER=stable_audio_python
ORAM_STABLE_AUDIO_LOCAL_PROVIDER=stable_audio_python
```

A developer checkout can instead keep the repository at
`src/oram_sa3_server/vendor/stable-audio-3`. That path is ignored by git and
used when present.

## How ORAM finds and runs it

ORAM looks for the checkout in this order:

1. `GERMINATOR_MLX_REPO_DIR`
2. `src/oram_sa3_server/vendor/stable-audio-3` (source checkouts)
3. `~/Library/Application Support/ORAM/stable-audio-3`

On the first local generation, ORAM starts its Stable Audio server
(`oram_sa3_server`) on a free port on `127.0.0.1`. The server runs the `sa3`
command for each request and stops when ORAM exits. Prompts, source audio and
results stay on the machine.

For a separately managed service, set `ORAM_STABLE_AUDIO_SERVICE_URL` to
a loopback URL. Local requests stay on the machine even when other hosts
appear on the network allowlist. For audio edits the service must be able to
read ORAM's temporary audio files. The built-in launcher configures this.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `ORAM_STABLE_AUDIO_LOCAL_MODEL` | `medium-mlx` | `medium-mlx`, `sm-sfx` or `sm-music` |
| `ORAM_STABLE_AUDIO_DECODER` | `same-s` | built-in MLX startup default. Medium uses `same-l` when this is `same-s`. The service setting `GERMINATOR_MLX_DECODER` takes priority |
| `ORAM_SA3_PROVIDER` | `stable_audio_mlx` | `stable_audio_mlx`, `stable_audio_python`, or `mock` for test tones |
| `GERMINATOR_MLX_REPO_DIR` | see above | where the stable-audio-3 checkout is |
| `ORAM_STABLE_AUDIO_SERVICE_URL` | built-in server | an external Stable Audio service |

## Network use

Installing contacts `github.com` (the repository, and `uv` if it is missing)
and `huggingface.co` (weights). Some weights require accepting Stability AI's
licence on Hugging Face and an `HF_TOKEN`. After installing, local generation
makes no network requests.
