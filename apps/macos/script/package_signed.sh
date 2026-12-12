#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APP_NAME="ORAM"
if [[ -z "${ORAM_DEVELOPER_ID_APP:-}" ]]; then
  cat >&2 <<'EOF'
Set ORAM_DEVELOPER_ID_APP to your Developer ID Application identity.
Example:
  export ORAM_DEVELOPER_ID_APP="Developer ID Application: Your Name (TEAMID)"
EOF
  exit 2
fi

source "$ROOT_DIR/../../scripts/stage_macos.sh"
ORAM_APP_DIST_DIR="$STAGE" "$ROOT_DIR/script/build_and_run.sh" --no-open >/dev/null
APP_DIR="$STAGE/ORAM.app"
DMG_PATH="$STAGE/ORAM-signed.dmg"

if [[ -x "$APP_DIR/Contents/Resources/bin/uv" ]]; then
  codesign --force --timestamp --options runtime --sign "$ORAM_DEVELOPER_ID_APP" \
    "$APP_DIR/Contents/Resources/bin/uv"
fi

codesign --force --timestamp --options runtime --sign "$ORAM_DEVELOPER_ID_APP" "$APP_DIR"
codesign --verify --deep --strict --verbose=2 "$APP_DIR"

hdiutil create -volname "$APP_NAME" -srcfolder "$APP_DIR" -ov -format UDZO "$DMG_PATH"
codesign --force --timestamp --sign "$ORAM_DEVELOPER_ID_APP" "$DMG_PATH"

if [[ -n "${ORAM_NOTARY_PROFILE:-}" ]]; then
  xcrun notarytool submit "$DMG_PATH" --keychain-profile "$ORAM_NOTARY_PROFILE" --wait
  xcrun stapler staple "$DMG_PATH"
  xcrun stapler validate "$DMG_PATH"
fi

hdiutil verify "$DMG_PATH" || { sleep 1; hdiutil verify "$DMG_PATH"; }
(cd "$STAGE" && shasum -a 256 ORAM-signed.dmg > checksums-signed.txt)
publish_packages ORAM.app ORAM-signed.dmg checksums-signed.txt
echo "$DIST_DIR/ORAM-signed.dmg"
