#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/../.." && pwd)"
APP_NAME="ORAM"
BUNDLE_ID="com.sonicfieldlabs.oram"
APP_VERSION="$(awk -F'"' '/^version = / {print $2; exit}' "$REPO_ROOT/pyproject.toml")"
APP_VERSION="${APP_VERSION:-0.0.0}"
BUILD_CONFIGURATION="${ORAM_BUILD_CONFIGURATION:-release}"
DIST_DIR="${ORAM_APP_DIST_DIR:-$ROOT_DIR/dist}"
mkdir -p "$DIST_DIR"
FINAL="$DIST_DIR/$APP_NAME.app"
PREVIOUS="$DIST_DIR/.$APP_NAME.previous"
if [[ -e "$PREVIOUS" && ! -e "$FINAL" ]]; then mv "$PREVIOUS" "$FINAL"; fi
STAGE="$(mktemp -d "$DIST_DIR/.stage.XXXXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
APP_DIR="$STAGE/$APP_NAME.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
PYTHON_RESOURCE_DIR="$RESOURCES_DIR/oram-python"
BIN_RESOURCE_DIR="$RESOURCES_DIR/bin"

cd "$ROOT_DIR"

export HOME="$ROOT_DIR/.build/home"
export SWIFTPM_CACHE_PATH="$ROOT_DIR/.build/swiftpm-cache"
export CLANG_MODULE_CACHE_PATH="$ROOT_DIR/.build/clang-module-cache"
mkdir -p "$HOME" "$SWIFTPM_CACHE_PATH" "$CLANG_MODULE_CACHE_PATH"

if [[ -z "${SDKROOT:-}" && "$(xcode-select -p)" == */CommandLineTools &&
      "$(xcrun --sdk macosx --show-sdk-version)" == 27.* ]]; then
  # The 27.x CLT SDK can lack the SwiftUI State macro supplied by full Xcode.
  if compatible_sdk="$(xcrun --sdk macosx26.5 --show-sdk-path 2>/dev/null)"; then
    export SDKROOT="$compatible_sdk"
  fi
fi
build_args=(-c "$BUILD_CONFIGURATION")
if ! swift build "${build_args[@]}" 2>&1 | tee "$STAGE/swift.log"; then
  # Some standalone CLT installs cannot initialize Swift Build. Never
  # retry a compiler, linker or signing failure as a different build.
  if [[ "$(xcode-select -p)" != */CommandLineTools ]] ||
     ! grep -q 'Unknown error parsing property list' "$STAGE/swift.log"; then
    exit 1
  fi
  build_args+=(--build-system native)
  swift build "${build_args[@]}"
fi
BIN_PATH="$(swift build "${build_args[@]}" --show-bin-path)/$APP_NAME"

mkdir -p "$MACOS_DIR" "$PYTHON_RESOURCE_DIR" "$BIN_RESOURCE_DIR"
cp "$BIN_PATH" "$MACOS_DIR/$APP_NAME"
strip -x "$MACOS_DIR/$APP_NAME" 2>/dev/null || true
uv_version=0.13.10
case "$(uname -m)" in
  arm64) uv_arch=aarch64; uv_sha=e419bf07533bdbf48795fc793601c834dd79db57a8c49ce8e25cfe3a8639958d ;;
  x86_64) uv_arch=x86_64; uv_sha=153e03197588204c04fc4c81cc4bafbfa4280222a385e4ee36a87aeec0ae63b4 ;;
  *) echo "Unsupported macOS architecture" >&2; exit 1 ;;
esac
uv_target="uv-$uv_arch-apple-darwin"
uv_archive="$ROOT_DIR/.build/$uv_target-$uv_version.tar.gz"
verify_uv() {
  [[ -f "$uv_archive" ]] && [[ "$(shasum -a 256 "$uv_archive" | awk '{print $1}')" == "$uv_sha" ]]
}
if ! verify_uv; then
  curl --fail --silent --show-error --location --proto '=https' \
    "https://github.com/astral-sh/uv/releases/download/$uv_version/$uv_target.tar.gz" -o "$uv_archive"
  verify_uv || { echo "uv archive checksum mismatch" >&2; exit 1; }
fi
tar -xzOf "$uv_archive" "$uv_target/uv" > "$BIN_RESOURCE_DIR/uv"
chmod 755 "$BIN_RESOURCE_DIR/uv"
cp "$REPO_ROOT/pyproject.toml" "$PYTHON_RESOURCE_DIR/pyproject.toml"
cp "$REPO_ROOT/README.md" "$PYTHON_RESOURCE_DIR/README.md"
cp "$REPO_ROOT/LICENSE" "$PYTHON_RESOURCE_DIR/LICENSE"
if [[ -f "$REPO_ROOT/uv.lock" ]]; then
  cp "$REPO_ROOT/uv.lock" "$PYTHON_RESOURCE_DIR/uv.lock"
fi
if [[ -f "$ROOT_DIR/Sources/ORAMApp/Resources/logo-oram.png" ]]; then
  sips -Z 768 "$ROOT_DIR/Sources/ORAMApp/Resources/logo-oram.png" --out "$RESOURCES_DIR/logo-oram.png" >/dev/null
fi
if [[ -f "$ROOT_DIR/Assets/AppIcon.icns" ]]; then
  cp "$ROOT_DIR/Assets/AppIcon.icns" "$RESOURCES_DIR/AppIcon.icns"
fi
# Copy source directly into staging without traversing local models or environments.
if [[ "$(git -C "$REPO_ROOT" rev-parse --show-toplevel 2>/dev/null || true)" == "$REPO_ROOT" ]]; then
  git -C "$REPO_ROOT" ls-files -z -- src |
    rsync -r --from0 --files-from=- --exclude='*.retired' "$REPO_ROOT/" "$PYTHON_RESOURCE_DIR/"
else
  rsync -r --prune-empty-dirs --exclude='vendor/' --exclude='.venv/' --exclude='.*' \
    --exclude='__pycache__/' --exclude='output/' --include='*/' --include='*.py' \
    --include='*.html' --include='*.css' --include='*.js' --include='*.png' --exclude='*' \
    "$REPO_ROOT/src/" "$PYTHON_RESOURCE_DIR/src/"
fi

cat > "$CONTENTS_DIR/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>$APP_NAME</string>
  <key>CFBundleIdentifier</key>
  <string>$BUNDLE_ID</string>
  <key>CFBundleName</key>
  <string>$APP_NAME</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>$APP_VERSION</string>
  <key>CFBundleVersion</key>
  <string>$APP_VERSION</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
  <key>NSMicrophoneUsageDescription</key>
  <string>ORAM records local audio into layers when you press record.</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
</dict>
</plist>
PLIST

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "$APP_DIR" >/dev/null
  codesign --verify --deep --strict "$APP_DIR"
fi

# Keep the previous local build until staging and verification succeed.
if [[ -e "$FINAL" ]]; then
  rm -rf "$PREVIOUS"
  mv "$FINAL" "$PREVIOUS"
fi
if ! mv "$APP_DIR" "$FINAL"; then
  if [[ -e "$PREVIOUS" ]]; then mv "$PREVIOUS" "$FINAL"; fi
  exit 1
fi
APP_DIR="$FINAL"
rm -rf "$PREVIOUS"

if [[ "${1:-}" == "--verify" ]]; then
  /usr/bin/open -n "$APP_DIR"
  sleep 2
  pgrep -x "$APP_NAME" >/dev/null
  echo "$APP_NAME launched"
elif [[ "${1:-}" == "--no-open" ]]; then
  echo "$APP_DIR"
else
  /usr/bin/open -n "$APP_DIR"
  echo "$APP_DIR"
fi
