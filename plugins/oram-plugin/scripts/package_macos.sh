#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIGURATION="${ORAM_PLUGIN_BUILD_TYPE:-Release}"
BUILD_DIR="${ORAM_PLUGIN_BUILD_DIR:-$ROOT_DIR/build}"
ARTEFACT_DIR="$BUILD_DIR/ORAMPlugin_artefacts/$CONFIGURATION"
DIST_DIR="${ORAM_PLUGIN_DIST_DIR:-$ROOT_DIR/dist/macos}"
SIGN_IDENTITY="${ORAM_PLUGIN_SIGN_IDENTITY:--}"

ORAM_PLUGIN_BUILD_TYPE="$CONFIGURATION" "$ROOT_DIR/scripts/build.sh"

source "$ROOT_DIR/../../scripts/stage_macos.sh"

for bundle in "$ARTEFACT_DIR/AU/ORAM.component" "$ARTEFACT_DIR/VST3/ORAM.vst3" "$ARTEFACT_DIR/Standalone/ORAM.app"; do
  if [[ -d "$bundle" ]]; then
    if [[ "$SIGN_IDENTITY" == "-" ]]; then
      # ad-hoc signature for local/dev use
      codesign --force --deep --sign - "$bundle"
    else
      # Developer ID: hardened runtime + secure timestamp are required for
      # Apple notarization to accept the build
      codesign --force --options runtime --timestamp --sign "$SIGN_IDENTITY" "$bundle"
    fi
    codesign --verify --deep --strict "$bundle"
  else
    echo "Missing bundle $bundle" >&2
    exit 1
  fi
done

ditto -c -k --keepParent "$ARTEFACT_DIR/AU/ORAM.component" "$STAGE/ORAM-AU-$CONFIGURATION.zip"
ditto -c -k --keepParent "$ARTEFACT_DIR/VST3/ORAM.vst3" "$STAGE/ORAM-VST3-$CONFIGURATION.zip"
ditto -c -k --keepParent "$ARTEFACT_DIR/Standalone/ORAM.app" "$STAGE/ORAM-Standalone-$CONFIGURATION.zip"

(
  cd "$STAGE"
  for package in *.zip; do unzip -tq "$package"; done
  shasum -a 256 ORAM-AU-"$CONFIGURATION".zip ORAM-VST3-"$CONFIGURATION".zip ORAM-Standalone-"$CONFIGURATION".zip > checksums.txt
)

if [[ -n "${ORAM_PLUGIN_NOTARY_PROFILE:-}" ]]; then
  xcrun notarytool submit "$STAGE/ORAM-AU-$CONFIGURATION.zip" --keychain-profile "$ORAM_PLUGIN_NOTARY_PROFILE" --wait
  xcrun notarytool submit "$STAGE/ORAM-VST3-$CONFIGURATION.zip" --keychain-profile "$ORAM_PLUGIN_NOTARY_PROFILE" --wait
  xcrun notarytool submit "$STAGE/ORAM-Standalone-$CONFIGURATION.zip" --keychain-profile "$ORAM_PLUGIN_NOTARY_PROFILE" --wait
fi

publish_packages "ORAM-AU-$CONFIGURATION.zip" "ORAM-VST3-$CONFIGURATION.zip" \
  "ORAM-Standalone-$CONFIGURATION.zip" checksums.txt
echo "$DIST_DIR"
