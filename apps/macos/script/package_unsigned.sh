#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
source "$ROOT_DIR/../../scripts/stage_macos.sh"
ORAM_APP_DIST_DIR="$STAGE" "$ROOT_DIR/script/build_and_run.sh" --no-open >/dev/null
APP_DIR="$STAGE/ORAM.app"

secret_file="$(find "$APP_DIR" \( -name ".env" -o -name ".env.*" \) -print -quit)"
if [[ -n "$secret_file" ]]; then
  echo "secret-like file found in dist: $secret_file" >&2
  exit 1
fi

hdiutil create -volname "ORAM" -srcfolder "$APP_DIR" -format UDZO "$STAGE/ORAM.dmg"
hdiutil verify "$STAGE/ORAM.dmg" || { sleep 1; hdiutil verify "$STAGE/ORAM.dmg"; }
(
  cd "$STAGE"
  shasum -a 256 "ORAM.app/Contents/MacOS/ORAM" "ORAM.dmg" > checksums.txt
)
publish_packages ORAM.app ORAM.dmg checksums.txt
echo "$DIST_DIR/ORAM.dmg"
