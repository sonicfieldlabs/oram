#!/usr/bin/env bash
# Install the local Stable Audio 3 engine ORAM runs for "local" generation.
#
# ORAM does not ship model code or weights. This script fetches Stability AI's
# stable-audio-3 repository at the revision ORAM was tested with and runs its
# own installer, which creates a private Python environment and downloads the
# weights you pick from Hugging Face.
#
#   scripts/install_local_engine.sh                 # MLX engine (Apple Silicon)
#   scripts/install_local_engine.sh --provider python
#   scripts/install_local_engine.sh --dest /path/to/stable-audio-3
#
# The default destination, ~/Library/Application Support/ORAM/stable-audio-3,
# is found automatically by the terminal instrument, the dashboard, the daemon
# and the macOS app. For any other --dest, set GERMINATOR_MLX_REPO_DIR to it.
#
# Network: clones from github.com and downloads weights from huggingface.co
# (several GB for the medium model). Nothing else is sent anywhere.

set -euo pipefail

SA3_REPO="https://github.com/Stability-AI/stable-audio-3"
SA3_COMMIT="fa5ee841dd49bae0fa361fac26904adc27fd400e"
DEFAULT_DEST="$HOME/Library/Application Support/ORAM/stable-audio-3"

provider="mlx"
dest="$DEFAULT_DEST"
assume_yes=0

usage() {
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --provider)
      provider="${2:-}"
      shift 2
      ;;
    --dest)
      dest="${2:-}"
      shift 2
      ;;
    -y|--yes)
      assume_yes=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$provider" in
  mlx|python) ;;
  *)
    echo "--provider must be mlx or python" >&2
    exit 2
    ;;
esac
if [[ -z "$dest" ]]; then
  echo "--dest needs a directory" >&2
  exit 2
fi
if [[ "$provider" == "mlx" ]] && [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "The MLX engine needs an Apple Silicon Mac. Use --provider python elsewhere." >&2
  exit 1
fi
command -v git >/dev/null || { echo "git is required" >&2; exit 1; }

echo "stable-audio-3 @ ${SA3_COMMIT:0:12} → $dest"
if [[ -d "$dest/.git" ]]; then
  if [[ -n "$(git -C "$dest" status --porcelain --untracked-files=no)" ]]; then
    echo "$dest has local changes; leaving the checkout as it is." >&2
  else
    git -C "$dest" fetch --quiet origin "$SA3_COMMIT"
    git -C "$dest" checkout --quiet "$SA3_COMMIT"
  fi
elif [[ -e "$dest" ]]; then
  echo "$dest exists and is not a git checkout; move it away or pass --dest." >&2
  exit 1
else
  mkdir -p "$(dirname "$dest")"
  git clone --quiet --filter=blob:none "$SA3_REPO" "$dest"
  git -C "$dest" checkout --quiet "$SA3_COMMIT"
fi

if [[ "$provider" == "mlx" ]]; then
  # stable-audio-3's own installer: private .venv, then asks which weights to fetch
  cd "$dest/optimized/mlx"
  if [[ "$assume_yes" == 1 ]]; then
    ./install.sh -y
  else
    ./install.sh
  fi
  binary="$dest/optimized/mlx/sa3"
  [[ -x "$binary" ]] || { echo "install finished but $binary is missing" >&2; exit 1; }
  mlx_python="$dest/optimized/mlx/.venv/bin/python"
  if [[ -x "$mlx_python" ]]; then
    # Install soundfile explicitly in the private MLX venv so the resident
    # worker reliably emits PCM_24 WAVs instead of falling back to PCM_16.
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$mlx_python" soundfile
    elif [[ -x "$HOME/.local/bin/uv" ]]; then
      "$HOME/.local/bin/uv" pip install --python "$mlx_python" soundfile
    elif [[ -x "$HOME/.cargo/bin/uv" ]]; then
      "$HOME/.cargo/bin/uv" pip install --python "$mlx_python" soundfile
    else
      "$mlx_python" -m pip install soundfile
    fi
  fi
else
  # the PyTorch provider is imported by ORAM's own interpreter
  python_bin="${ORAM_PYTHON:-python3}"
  echo "installing stable_audio_3 into $("$python_bin" -c 'import sys; print(sys.executable)')"
  "$python_bin" -m pip install "$dest"
fi

echo
echo "Local Stable Audio 3 is installed."
if [[ "$dest" != "$DEFAULT_DEST" ]]; then
  echo "Set GERMINATOR_MLX_REPO_DIR=\"$dest\" (for example in .env) so ORAM finds it."
fi
if [[ "$provider" == "python" ]]; then
  echo "Set ORAM_SA3_PROVIDER=stable_audio_python and ORAM_STABLE_AUDIO_LOCAL_PROVIDER=stable_audio_python."
fi
echo "Check it with: oram doctor"
