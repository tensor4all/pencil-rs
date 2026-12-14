#!/usr/bin/env bash
set -euo pipefail

EXPECTED_TLA2TOOLS_SHA256="936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"

TLA2TOOLS_JAR="${1:-${TLA2TOOLS_JAR:-}}"
if [[ -z "$TLA2TOOLS_JAR" || ! -f "$TLA2TOOLS_JAR" ]]; then
  echo "error: pass path to tla2tools.jar (v1.7.4) as arg 1 or TLA2TOOLS_JAR env var" >&2
  exit 1
fi
TLA2TOOLS_JAR="$(CDPATH='' cd -- "$(dirname -- "$TLA2TOOLS_JAR")" && pwd)/$(basename -- "$TLA2TOOLS_JAR")"

ACTUAL_SHA256="$(sha256sum "$TLA2TOOLS_JAR" | awk '{print $1}')"
if [[ "$ACTUAL_SHA256" != "$EXPECTED_TLA2TOOLS_SHA256" ]]; then
  echo "error: tla2tools.jar SHA-256 mismatch (expected v1.7.4 $EXPECTED_TLA2TOOLS_SHA256, got $ACTUAL_SHA256)" >&2
  exit 1
fi

ROOT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
SPEC_DIR="$ROOT_DIR/Spec"
ALGO_DIR="$ROOT_DIR/Algorithm"
IMPL_DIR="$ROOT_DIR/Impl"

cd "$ROOT_DIR"

# Format: config:impl_module:expected_spec_contract
checks=(
  'CollectiveCrossApi3Ranks.cfg:CollectiveProtocol.tla:CollectiveOperationContract.tla'
  'CollectiveGather1Rank.cfg:CollectiveProtocol.tla:CollectiveOperationContract.tla'
  'CollectiveGather3Ranks.cfg:CollectiveProtocol.tla:CollectiveOperationContract.tla'
  'CollectiveRemap3Ranks.cfg:CollectiveProtocol.tla:CollectiveOperationContract.tla'
  'P2pOverlap3Ranks.cfg:P2pOverlapProtocol.tla:P2pTransposeContract.tla'
  'P2pOverlap3RanksIdleRank.cfg:P2pOverlapProtocol.tla:P2pTransposeContract.tla'
  'P2pOverlap3RanksSkipSelf.cfg:P2pOverlapProtocol.tla:P2pTransposeContract.tla'
  'P2pOverlap3RanksSparse.cfg:P2pOverlapProtocol.tla:P2pTransposeContract.tla'
)

audit_check_args=()
for entry in "${checks[@]}"; do
  audit_check_args+=(--check "$entry")
done

python3 -B "$ROOT_DIR/audit_tla_layers.py" --self-test --jar "$TLA2TOOLS_JAR"
python3 -B "$ROOT_DIR/audit_tla_layers.py" --jar "$TLA2TOOLS_JAR" "${audit_check_args[@]}" "$ROOT_DIR"

fail() { echo "error: $*" >&2; exit 1; }

declare -A models_by_config=() contracts_by_config=() covered_models=()
for entry in "${checks[@]}"; do
  IFS=':' read -r cfg module contract <<<"$entry"
  [[ "$cfg" == *.cfg && "$module" == *.tla && "$contract" == *.tla ]] ||
    fail "invalid check specification: $entry"
  [[ -f "$IMPL_DIR/$cfg" && -f "$IMPL_DIR/$module" && -f "$SPEC_DIR/$contract" ]] ||
    fail "missing config/module/contract for: $entry"
  [[ ! ${models_by_config[$cfg]+registered} ]] || fail "duplicate mapping for $cfg"
  models_by_config[$cfg]=$module
  contracts_by_config[$cfg]=$contract
  covered_models[$module]=1
done

shopt -s dotglob nullglob
cfgs=()
for p in "$IMPL_DIR"/*.cfg; do
  cfgs+=("$(basename -- "$p")")
done
[[ ${#cfgs[@]} -ge 8 ]] || fail "expected at least eight Impl TLC configs"
for cfg in "${cfgs[@]}"; do
  [[ ${models_by_config[$cfg]+registered} ]] || fail "unregistered Impl config: $cfg"
done
for p in "$IMPL_DIR"/*.tla; do
  module="$(basename -- "$p")"
  [[ ${covered_models[$module]+registered} ]] || fail "Impl module has no registered config: $module"
done

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tlc-verify.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

reject_bad_tlc_diagnostics() {
  local label=$1 log=$2
  for forbidden in \
    "Deadlock reached." \
    "is not completely specified" \
    "Parsing or semantic analysis failed." \
    "Semantic errors:"
  do
    if grep -Fq "$forbidden" "$log"; then
      tail -n 30 "$log" >&2
      fail "$label hit forbidden TLC diagnostic: $forbidden"
    fi
  done
}

# Note for TLC v1.7.4: cd into the Impl directory and pass module/config by
# basename with absolute paths in -DTLA-Library so SimpleFilenameToStream does
# not override TLA-Library with an explicit relative parent directory.
for cfg in "${cfgs[@]}"; do
  module=${models_by_config[$cfg]}
  contract=${contracts_by_config[$cfg]}
  log="$WORK_DIR/pos_${cfg%.cfg}.log"
  echo "=== Checking Impl/$cfg against Impl/$module (refines Spec/$contract) ==="
  (
    cd "$IMPL_DIR"
    java -XX:+UseParallelGC \
      -Djava.io.tmpdir="$WORK_DIR" \
      -DTLA-Library="$SPEC_DIR:$ALGO_DIR:$IMPL_DIR" \
      -cp "$TLA2TOOLS_JAR" tlc2.TLC \
      -cleanup -metadir "$WORK_DIR/meta_${cfg%.cfg}" -workers auto \
      -config "$cfg" "$module"
  ) | tee "$log"
  reject_bad_tlc_diagnostics "$cfg" "$log"
  grep -Fq "Model checking completed. No error has been found." "$log" ||
    fail "$cfg did not report clean completion"
  grep -Eq "Finished computing initial states: [1-9][0-9]* " "$log" ||
    fail "$cfg explored zero initial states (vacuous configuration)"
  grep -Fq "Parsing file $SPEC_DIR/$contract" "$log" ||
    fail "$cfg did not load expected contract $SPEC_DIR/$contract"
done

# Reachability witnesses: each negated-reachability invariant must fail with
# TLC v1.7.4 exit code 12 and report the exact invariant name.
run_reachability_witness() {
  local name=$1 module=$2 inv=$3 cfg_body=$4
  local case_dir="$WORK_DIR/witness_$name"
  local log="$WORK_DIR/witness_$name.log"
  mkdir -p "$case_dir"
  cp "$IMPL_DIR/$module" "$case_dir/$module"
  printf '%s\n' "$cfg_body" >"$case_dir/$name.cfg"
  echo "=== Reachability witness $name ($module, expect exit 12 on $inv) ==="
  set +e
  (
    cd "$case_dir"
    java -XX:+UseParallelGC \
      -Djava.io.tmpdir="$WORK_DIR" \
      -DTLA-Library="$SPEC_DIR:$ALGO_DIR:$case_dir" \
      -cp "$TLA2TOOLS_JAR" tlc2.TLC \
      -cleanup -metadir "$WORK_DIR/meta_w_$name" -workers auto \
      -config "$name.cfg" "$module"
  ) >"$log" 2>&1
  local rc=$?
  set -e
  reject_bad_tlc_diagnostics "witness $name" "$log"
  if [[ "$rc" -ne 12 ]]; then
    tail -n 30 "$log" >&2
    fail "witness $name expected TLC exit code 12, got $rc"
  fi
  grep -Fq "Error: Invariant $inv is violated." "$log" || {
    tail -n 30 "$log" >&2
    fail "witness $name did not report violation of invariant $inv"
  }
  echo "  PASS: $inv violated (exit 12 -> state reachable)"
}

run_reachability_witness "CollectiveOkCommit" "CollectiveProtocol.tla" "NotReachedOkCommit" \
$'SPECIFICATION Spec\nCONSTANTS\n  P = 3\n  Suite = "gather"\nINVARIANT NotReachedOkCommit'

run_reachability_witness "CollectiveRetrySuccess" "CollectiveProtocol.tla" "NotReachedRetrySuccess" \
$'SPECIFICATION Spec\nCONSTANTS\n  P = 3\n  Suite = "cross"\nINVARIANT NotReachedRetrySuccess'

run_reachability_witness "P2pOk" "P2pOverlapProtocol.tla" "NotReachedOk" \
$'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nINVARIANT NotReachedOk'

run_reachability_witness "P2pPanicPrecedence" "P2pOverlapProtocol.tla" "NotReachedPanicPrecedence" \
$'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nINVARIANT NotReachedPanicPrecedence'

# Refinement-breaking mutations: test PROPERTIES AbstractSpec ALONE (no Impl
# invariants) and require TLC v1.7.4 exit code 13 + Action property violation
# naming the Spec contract module.
run_refinement_mutation() {
  local name=$1 module=$2 contract=$3 cfg_body=$4 py_mutate=$5
  local case_dir="$WORK_DIR/mut_$name"
  local log="$WORK_DIR/mut_$name.log"
  local contract_mod="${contract%.tla}"
  mkdir -p "$case_dir"
  cp "$IMPL_DIR/$module" "$case_dir/$module"
  python3 - "$case_dir/$module" <<<"$py_mutate"
  printf '%s\n' "$cfg_body" >"$case_dir/$name.cfg"
  echo "=== Refinement mutation $name ($module -> $contract, expect exit 13) ==="
  set +e
  (
    cd "$case_dir"
    java -XX:+UseParallelGC \
      -Djava.io.tmpdir="$WORK_DIR" \
      -DTLA-Library="$SPEC_DIR:$ALGO_DIR:$case_dir" \
      -cp "$TLA2TOOLS_JAR" tlc2.TLC \
      -cleanup -metadir "$WORK_DIR/meta_m_$name" -workers auto \
      -config "$name.cfg" "$module"
  ) >"$log" 2>&1
  local rc=$?
  set -e
  reject_bad_tlc_diagnostics "mutation $name" "$log"
  if [[ "$rc" -ne 13 ]]; then
    tail -n 30 "$log" >&2
    fail "mutation $name expected TLC exit code 13 (action property violation), got $rc"
  fi
  grep -Fq "Parsing file $SPEC_DIR/$contract" "$log" || {
    tail -n 30 "$log" >&2
    fail "mutation $name did not load $SPEC_DIR/$contract"
  }
  grep -Eq "Error: Action property .* of module $contract_mod is violated\." "$log" || {
    tail -n 30 "$log" >&2
    fail "mutation $name did not report action property violation in $contract_mod"
  }
  echo "  PASS: AbstractSpec caught defect in $contract_mod (exit 13)"
}

# --- CollectiveOperationContract mutations ---

run_refinement_mutation "M1_collective_write_on_reject" \
  "CollectiveProtocol.tla" "CollectiveOperationContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  P = 3\n  Suite = "cross"\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = "/\\ wrote'\'' = (wrote \\/ (Phase = \"values\" /\\ batches > 0))"
new = "/\\ wrote'\'' = (wrote \\/ (\\E r \\in Ranks : Failed(r)) \\/ (Phase = \"values\" /\\ batches > 0))"
assert old in s, "M1 anchor not found"
p.write_text(s.replace(old, new, 1))
'

run_refinement_mutation "M1b_collective_pack_on_reject" \
  "CollectiveProtocol.tla" "CollectiveOperationContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  P = 3\n  Suite = "cross"\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = "/\\ UNCHANGED <<Inputs, round, packed, seedSent, payloads, cursor>>"
new = "/\\ packed'\'' = IF (\\E r \\in Ranks : Failed(r)) THEN {0} ELSE packed\n        /\\ UNCHANGED <<Inputs, round, seedSent, payloads, cursor>>"
assert old in s, "M1b anchor not found"
p.write_text(s.replace(old, new, 1))
'

run_refinement_mutation "M2_collective_split_outcome" \
  "CollectiveProtocol.tla" "CollectiveOperationContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  P = 3\n  Suite = "cross"\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = "(IF Phase = \"allocation\" /\\ AllocationFailed(r) THEN \"allocErr\" ELSE \"err\")"
new = "(IF r = 0 THEN \"ok\" ELSE \"err\")"
assert old in s, "M2 anchor not found"
p.write_text(s.replace(old, new, 1))
'

run_refinement_mutation "M3_collective_root_early_ok" \
  "CollectiveProtocol.tla" "CollectiveOperationContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  P = 3\n  Suite = "gather"\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = "![root] = IF cursor + 1 = P THEN \"ok\" ELSE @]"
new = "![root] = \"ok\"]"
assert old in s, "M3 anchor not found"
p.write_text(s.replace(old, new, 1))
'

run_refinement_mutation "M4_collective_rewrite_after_return" \
  "CollectiveProtocol.tla" "CollectiveOperationContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  P = 3\n  Suite = "gather"\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
# Trigger a repeat write even when wrote is ALREADY TRUE after all ranks returned.
old = "(Finished /\\ UNCHANGED vars)"
new = "(Finished /\\ ((~rejected /\\ wrote /\\ writes'\'' = writes + 1 /\\ UNCHANGED <<Inputs, pc, outcome, round, rejected, packed, wrote, duplicated, seedSent, payloads, cursor, incoming>>) \\/ UNCHANGED vars))"
assert old in s, "M4 anchor not found"
p.write_text(s.replace(old, new, 1))
'

# --- P2pTransposeContract mutations ---

run_refinement_mutation "M5_p2p_comm_on_preflight_fail" \
  "P2pOverlapProtocol.tla" "P2pTransposeContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = """    /\\ IF ~AllPreflightOk THEN
           /\\ pc'\'' = [r \\in Ranks |-> "Done"]"""
new = """    /\\ IF ~AllPreflightOk THEN
           /\\ pc'\'' = [r \\in Ranks |-> "PostRecvs"]"""
assert old in s, "M5 anchor not found"
p.write_text(s.replace(old, new, 1))
'

run_refinement_mutation "M6_p2p_callback_before_recv" \
  "P2pOverlapProtocol.tla" "P2pTransposeContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
anchor = "WaitNextRecv(r) =="
idx = s.index(anchor)
old = "IF rem # {} THEN"
idx2 = s.index(old, idx)
p.write_text(s[:idx2] + "IF FALSE THEN" + s[idx2 + len(old):])
'

run_refinement_mutation "M7_p2p_send_wait_before_callback" \
  "P2pOverlapProtocol.tla" "P2pTransposeContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
# Accurately route WaitRecvs -> WaitSends -> RunCallback -> EnterStatusBarrier
# by mutating each action body at its own anchor so replacements cannot collide.
def replace_in_action(text, anchor, old, new):
    i = text.index(anchor)
    j = text.index(old, i)
    return text[:j] + new + text[j + len(old):]

s = replace_in_action(s, "RunCallback(r) ==",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"WaitSends\"]",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"EnterStatusBarrier\"]")
s = replace_in_action(s, "WaitNextRecv(r) ==",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"RunCallback\"]",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"WaitSends\"]")
s = replace_in_action(s, "WaitNextSend(r) ==",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"EnterStatusBarrier\"]",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"RunCallback\"]")
p.write_text(s)
'

run_refinement_mutation "M7b_p2p_enter_wait_sends_before_callback" \
  "P2pOverlapProtocol.tla" "P2pTransposeContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
# Enter WaitSends before callback, then immediately jump to RunCallback without
# completing any send. Must still violate AbstractSpec at entry to WaitSends.
def replace_in_action(text, anchor, old, new):
    i = text.index(anchor)
    j = text.index(old, i)
    return text[:j] + new + text[j + len(old):]

s = replace_in_action(s, "WaitNextRecv(r) ==",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"RunCallback\"]",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"WaitSends\"]")
s = replace_in_action(s, "WaitNextSend(r) ==",
    "IF rem # {} THEN",
    "IF rem # {} /\\ cbOutcome[r] # \"None\" THEN")
s = replace_in_action(s, "WaitNextSend(r) ==",
    "/\\ pc'\'' = [pc EXCEPT ![r] = \"EnterStatusBarrier\"]",
    "/\\ pc'\'' = [pc EXCEPT ![r] = IF cbOutcome[r] = \"None\" THEN \"RunCallback\" ELSE \"EnterStatusBarrier\"]")
p.write_text(s)
'

run_refinement_mutation "M8_p2p_recv_completed_on_preflight_fail" \
  "P2pOverlapProtocol.tla" "P2pTransposeContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = """    /\\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, postedSend,
           completedRecv, completedSend, cbOutcome, localStatus
       >>"""
new = """    /\\ completedRecv'\'' = IF ~AllPreflightOk THEN [r \\in Ranks |-> RecvPeers(r)] ELSE completedRecv
    /\\ UNCHANGED <<
           preflightOk, reserveOk, postedRecv, postedSend,
           completedSend, cbOutcome, localStatus
       >>"""
assert old in s, "M8 anchor not found"
p.write_text(s.replace(old, new, 1))
'

run_refinement_mutation "M9_p2p_done_with_pending_outcome" \
  "P2pOverlapProtocol.tla" "P2pTransposeContract.tla" \
  $'SPECIFICATION Spec\nCONSTANTS\n  Ranks = {0, 1, 2}\n  SkipSelf = FALSE\n  EmptyPairs = {}\nPROPERTIES\n  AbstractSpec' \
'import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = """    /\\ IF ~AllPreflightOk THEN
           /\\ pc'\'' = [r \\in Ranks |-> "Done"]
           /\\ outcome'\'' = [r \\in Ranks |->
                  IF ~preflightOk[r] THEN "LocalPreflightErr"
                                     ELSE "PeerPreflightErr"]"""
new = """    /\\ IF ~AllPreflightOk THEN
           /\\ pc'\'' = [r \\in Ranks |-> "Done"]
           /\\ outcome'\'' = outcome"""
assert old in s, "M9 anchor not found"
p.write_text(s.replace(old, new, 1))
'

echo "Verified ${#cfgs[@]} positive TLC configs (with AbstractSpec refinement), 4 reachability witnesses (exit 12), and 11 AbstractSpec refinement mutations (exit 13)."
