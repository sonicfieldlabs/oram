#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIGURATION="${ORAM_PLUGIN_BUILD_TYPE:-Debug}"
BUILD_DIR="${ORAM_PLUGIN_BUILD_DIR:-$ROOT_DIR/build}"
ARTEFACT_DIR="$BUILD_DIR/ORAMPlugin_artefacts/$CONFIGURATION"
AU_PATH="$ARTEFACT_DIR/AU/ORAM.component"
VST3_PATH="$ARTEFACT_DIR/VST3/ORAM.vst3"

"$ROOT_DIR/scripts/build.sh"
for bundle in "$AU_PATH" "$VST3_PATH" "$ARTEFACT_DIR/Standalone/ORAM.app"; do
  codesign --verify --deep --strict "$bundle"
done
test -s "$VST3_PATH/Contents/Resources/moduleinfo.json"

if [[ -n "${ORAM_VST3_VALIDATOR:-}" ]]; then
  "$ORAM_VST3_VALIDATOR" "$VST3_PATH"
fi
if [[ -n "${ORAM_PLUGINVAL:-}" ]]; then
  "$ORAM_PLUGINVAL" --strictness-level 5 --validate "$VST3_PATH"
elif [[ -z "${ORAM_VST3_VALIDATOR:-}" ]]; then
  echo "VST3 behavioral validation skipped (no validator configured)" >&2
fi

if [[ "${ORAM_RUN_AUVAL:-0}" == 1 ]]; then
  registered="$(auval -al | python3 -c 'import sys, re, urllib.parse
lines = sys.stdin.read()
hit = re.search(r"^aufx Oram Sflb.*?\((file://[^)]+)\)", lines, re.M)
if hit:
    print(urllib.parse.unquote(urllib.parse.urlparse(hit.group(1)).path))' )"
  if [[ ! -d "$registered" ]] || ! cmp -s "$registered/Contents/MacOS/ORAM" "$AU_PATH/Contents/MacOS/ORAM"; then
    echo "Install this build in a test account before running auval" >&2
    exit 1
  fi
  auval -strict -v aufx Oram Sflb
else
  echo "Registered Audio Unit validation skipped" >&2
fi
