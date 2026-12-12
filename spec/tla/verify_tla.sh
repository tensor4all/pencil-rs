#!/usr/bin/env bash
set -euo pipefail

TLA2TOOLS_JAR="${1:-${TLA2TOOLS_JAR:-}}"
if [[ -z "$TLA2TOOLS_JAR" || ! -f "$TLA2TOOLS_JAR" ]]; then
  echo "error: pass path to tla2tools.jar as arg 1 or TLA2TOOLS_JAR env var" >&2
  exit 1
fi
TLA2TOOLS_JAR="$(CDPATH='' cd -- "$(dirname -- "$TLA2TOOLS_JAR")" && pwd)/$(basename -- "$TLA2TOOLS_JAR")"

CDPATH='' cd -- "$(dirname -- "$0")"

checks=(
  'CollectiveCrossApi3Ranks.cfg:CollectiveProtocol.tla'
  'CollectiveGather1Rank.cfg:CollectiveProtocol.tla'
  'CollectiveGather3Ranks.cfg:CollectiveProtocol.tla'
  'CollectiveRemap3Ranks.cfg:CollectiveProtocol.tla'
  'P2pOverlap3Ranks.cfg:P2pOverlapProtocol.tla'
  'P2pOverlap3RanksIdleRank.cfg:P2pOverlapProtocol.tla'
  'P2pOverlap3RanksSkipSelf.cfg:P2pOverlapProtocol.tla'
  'P2pOverlap3RanksSparse.cfg:P2pOverlapProtocol.tla'
)

fail() { echo "error: $*" >&2; exit 1; }

declare -A models_by_config=() covered_models=()
for entry in "${checks[@]}"; do
  cfg=${entry%%:*}
  module=${entry#*:}
  [[ "$cfg" == *.cfg && "$module" == *.tla && -f "$cfg" && -f "$module" ]] ||
    fail "missing or invalid config/module pair: $entry"
  [[ ! ${models_by_config[$cfg]+registered} ]] || fail "duplicate mapping for $cfg"
  models_by_config[$cfg]=$module
  covered_models[$module]=1
done

shopt -s dotglob nullglob
cfgs=(*.cfg)
[[ ${#cfgs[@]} -ge 4 ]] || fail "expected at least four TLC configs"
for cfg in "${cfgs[@]}"; do
  [[ ${models_by_config[$cfg]+registered} ]] || fail "unregistered config: $cfg"
done
for module in *.tla; do
  [[ ${covered_models[$module]+registered} ]] || fail "module has no config: $module"
done

META_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tlc-meta.XXXXXX")"
trap 'rm -rf "$META_DIR"' EXIT

for cfg in "${cfgs[@]}"; do
  module=${models_by_config[$cfg]}
  echo "=== Checking $cfg against $module ==="
  java -XX:+UseParallelGC -cp "$TLA2TOOLS_JAR" tlc2.TLC \
    -cleanup -metadir "$META_DIR/${cfg%.cfg}" -workers auto \
    -config "$cfg" "$module"
done

echo "Verified ${#cfgs[@]} TLC configurations with zero errors."
