# Sourced by the Mac packaging scripts after setting DIST_DIR.
# Build on the destination volume and publish checksums last. A failed
# packaging command leaves the previous artifacts in place.
mkdir -p "$DIST_DIR"
STAGE="$(mktemp -d "$DIST_DIR/.package.XXXXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

publish_packages() {
  local item old="$DIST_DIR/.oram-publishing"
  local published=0
  for item in "$@"; do
    [[ -d "$STAGE/$item" || -s "$STAGE/$item" ]] || { echo "Missing package $item" >&2; return 1; }
  done
  if ! mkdir "$old"; then
    echo "Cannot publish packages. Check for another build or recover files in $old." >&2
    return 1
  fi
  # Keep the backup directory if interrupted during the moves.
  trap 'echo "Interrupted publication. Check $DIST_DIR/.oram-publishing and $STAGE for previous packages." >&2' EXIT
  for item in "$@"; do
    if [[ -e "$DIST_DIR/$item" ]]; then
      mv "$DIST_DIR/$item" "$old/" || break
    fi
    if ! mv "$STAGE/$item" "$DIST_DIR/"; then break; fi
    published=$((published + 1))
  done
  if [[ "$published" -ne "$#" ]]; then
    for item in "$@"; do
      if [[ "$published" == 0 ]]; then break; fi
      mv "$DIST_DIR/$item" "$STAGE/" || return 1
      published=$((published - 1))
    done
    for item in "$@"; do
      if [[ -e "$old/$item" ]]; then mv "$old/$item" "$DIST_DIR/" || return 1; fi
    done
    rmdir "$old"
    trap 'rm -rf "$STAGE"' EXIT
    return 1
  fi
  rm -rf "$old"
  trap 'rm -rf "$STAGE"' EXIT
}
