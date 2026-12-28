#!/usr/bin/env bash
# oram CI — lint + test
# §6.3: run this locally or in CI to verify the codebase

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/check.sh" "$@"
