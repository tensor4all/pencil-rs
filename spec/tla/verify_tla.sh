#!/usr/bin/env bash
set -euo pipefail

TLA2TOOLS_JAR="${1:-${TLA2TOOLS_JAR:-}}"
if [[ -z "$TLA2TOOLS_JAR" || ! -f "$TLA2TOOLS_JAR" ]]; then
  echo "error: pass path to tla2tools.jar as arg 1 or TLA2TOOLS_JAR env var" >&2
  exit 1
fi
TLA2TOOLS_JAR="$(CDPATH='' cd -- "$(dirname -- "$TLA2TOOLS_JAR")" && pwd)/$(basename -- "$TLA2TOOLS_JAR")"

CDPATH='' cd -- "$(dirname -- "$0")"

META_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tlc-meta.XXXXXX")"
trap 'rm -rf "$META_DIR"' EXIT

shopt -s nullglob
cfgs=(P2pOverlap*.cfg)
if [[ ${#cfgs[@]} -eq 0 ]]; then
  echo "error: no P2pOverlap*.cfg files found in spec/tla/" >&2
  exit 1
fi

for cfg in "${cfgs[@]}"; do
  echo "=== Checking $cfg ==="
  java -XX:+UseParallelGC -cp "$TLA2TOOLS_JAR" tlc2.TLC \
    -cleanup -metadir "$META_DIR" -workers auto \
    -config "$cfg" P2pOverlapProtocol.tla
done

echo "Verified ${#cfgs[@]} TLC configurations with zero errors."
