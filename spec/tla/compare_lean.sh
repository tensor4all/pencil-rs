#!/usr/bin/env bash
# One-off translation check. Neither Lean proofs nor their CI job require TLC.
set -euo pipefail
cd "$(dirname "$0")/../.."
jar=${1:?Pass the pinned TLC v1.7.4 jar}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
exporter=spec/tla/export_reference_graph.py
python3 -B "$exporter" export "$jar" "$work/reference"
python3 -B "$exporter" negative-controls "$jar"
(cd spec/lean && lake build PencilSpec.Algorithm.ProtocolClaims)
for reference in "$work"/reference/*.jsonl; do
  cfg=${reference##*/}
  case $cfg in
    P2p*) driver=ExportP2p ;;
    Collective*) driver=ExportCollective ;;
    *) echo "Unexpected configuration: $cfg" >&2; exit 1 ;;
  esac
  (cd spec/lean && lake env lean --run "../tla/$driver.lean" "${cfg%.jsonl}") >"$work/$cfg"
  python3 -B "$exporter" compare "$reference" "$work/$cfg"
done
