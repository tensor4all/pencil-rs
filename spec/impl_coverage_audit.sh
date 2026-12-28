#!/usr/bin/env bash
set -euo pipefail

# Lean half of the coverage ledger audit (issue #445, section 4.2). Bookkeeping only: it checks
# that spec/impl_coverage.tsv lists exactly the qualifying Algorithm declarations, that statuses,
# targets and notes are well formed, that refined/glue rows cite Impl theorems mentioning the
# right constants, and that spec/impl_coverage_finals.tsv matches the cited theorem types. Review
# still decides whether a cited theorem is a refinement.
#
# Usage: ./impl_coverage_audit.sh [--update-finals] [ledger-dir ...]
# With fixture directories (each holding impl_coverage.tsv, impl_coverage_pairs.tsv,
# impl_coverage_finals.tsv and `expect` with one error substring), every fixture must fail with
# its expected message, all in one Lean process.

CDPATH='' cd -- "$(dirname -- "$0")"

UPDATE=0
if [[ "${1:-}" == "--update-finals" ]]; then
  UPDATE=1
  shift
fi
if [[ $# -eq 0 ]]; then
  set -- .
fi
dirs="$(printf '%s\n' "$@")"

kernel_map="$(python3 -B aeneas_registry.py rows | awk -F '\t' '{print $2 "\tPencilSpec.Impl." $3}')"
# A private Algorithm definition cannot be named by an Impl theorem; the source scan rejects every
# explicit private header, including names that look like Lean's generated auxiliaries.
python3 -B impl_coverage_count.py --private
src_count="$(python3 -B impl_coverage_count.py)"

{ cat <<'LEAN'
import PencilSpec
import Lean

open Lean Meta

structure Row where
  decl : String
  cls : String
  status : String
  entry : String
  obs : String
  domain : String
  kernels : String
  final : String
  hyps : String
  test : String
  glue : String
  target : String
  note : String

def fields (line : String) : Array String :=
  (line.splitOn "\t").toArray

def parseTsv (text : String) (header : String) : Except String (Array (Array String)) := do
  let lines := (text.splitOn "\n").filter (fun l => !l.isEmpty && !l.startsWith "#")
  match lines with
  | [] => throw "empty file"
  | h :: rest =>
    if h != header then throw s!"bad header: {h}"
    let rows := (rest.map fields).toArray
    for r in rows do
      for c in r do
        if c.trimAscii.toString != c then throw s!"cell with surrounding whitespace: '{c}'"
    return rows

def ledgerHeader :=
  "decl\tclass\tstatus\tentry\tobservation\tdomain\tkernels\tchain\tfeatures\tfinal\tsupport\thypotheses\tpremises\ttest\tglue_item\ttarget\tnote"

def get (a : Array String) (i : Nat) : String := a[i]?.getD ""

def toRow (a : Array String) : Row :=
  { decl := get a 0, cls := get a 1, status := get a 2, entry := get a 3, obs := get a 4,
    domain := get a 5, kernels := get a 6, final := get a 9, hyps := get a 11, test := get a 13,
    glue := get a 14, target := get a 15, note := get a 16 }

def targets : List String :=
  ["0b", "1", "2", "3", "4", "5", "6a", "6b", "7a", "7b", "7c", "7d", "7e", "7f", "8a", "8b", "8c",
   "8d", "8e1", "8e2", "8f", "9a", "9b", "10a", "10b", "10c", "10d", "11a", "11b", "11c", "11d",
   "11e", "11f", "11g", "12"]
def glueKinds : List String :=
  ["codec", "callback", "sort", "error-mapping", "allocation", "foreign-enum", "flag-selection"]
def reasons : List String :=
  ["tenferro", "ieee754", "mpi-native", "hdf5-native", "program-order", "unwind", "threads"]

def digitTail (s p : String) : Bool :=
  s.startsWith p && (let t := (s.drop p.length).toString; !t.isEmpty && t.all Char.isDigit)

/-- Names Lean generates for auxiliary definitions (`match_1`, `proof_2`, `eq_3`, ...). -/
def skipSeg (s : String) : Bool :=
  ["_unary", "_mutual", "_sunfold", "splitter", "eq_def", "congr_simp"].contains s ||
  ["match_", "proof_", "eq_", "congr_eq_", "_sparseCasesOn_", "below_", "ibelow_", "brecOn_",
   "binductionOn_"].any (digitTail s)

def inductChild : List String :=
  ["casesOn", "recOn", "rec", "noConfusion", "noConfusionType", "toCtorIdx", "ctorIdx", "ctorElim",
   "brecOn", "below", "ibelow", "binductionOn", "mk", "sizeOf_spec"]

/-- Qualifying Algorithm declarations with their result sort (`type`, `prop` or `data`). -/
def qualifying : MetaM (Std.HashMap String String × Array String) := do
  let env ← getEnv
  let mut out : Std.HashMap String String := {}
  let mut privates : Array String := #[]
  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    unless (`PencilSpec.Algorithm).isPrefixOf modName do continue
    for info in env.header.moduleData[modIdx]!.constants do
      let n := info.name
      let isDef := match info with | .defnInfo _ | .inductInfo _ | .opaqueInfo _ => true | _ => false
      unless isDef do continue
      if (← findDeclarationRanges? n).isNone then continue
      if isInstanceCore env n then continue
      if env.isProjectionFn n then continue
      let user := privateToUserName n
      -- A source-declared private definition is rejected before any auxiliary-name filtering.
      if isPrivateName n && !(match user with | .str _ seg => skipSeg seg | _ => false) then
        privates := privates.push user.toString
      let mut bad := false
      let mut p := user.getPrefix
      while !p.isAnonymous do
        if isInstanceCore env p then bad := true
        if let some (.ctorInfo _) := env.find? p then bad := true
        p := p.getPrefix
      if let .str parent seg := user then
        if skipSeg seg then bad := true
        if inductChild.contains seg || seg.startsWith "noConfusion" then
          if let some (.inductInfo _) := env.find? parent then bad := true
      if bad then continue
      let sort ← match info with
        | .inductInfo _ => pure "type"
        | _ => forallTelescope info.type fun _ b => do
          let b ← whnf b
          pure (if b.isProp then "prop" else if b.isSort then "type" else "data")
      out := out.insert user.toString sort
  return (out, privates)

def escape (s : String) : String :=
  (s.replace "\\" "\\\\").replace "\t" "\\t" |>.replace "\n" "\\n"

/-- The statement as text. Proofs print as `⋯` (irrelevant to the proposition); depth elision and
the step limit are off, so every subterm of the proposition is printed. -/
def ppStatement (e : Expr) : MetaM String := do
  let fmt ← withOptions (fun o => o |>.setBool `pp.fullNames true |>.setBool `pp.proofs false
      |>.setBool `pp.universes false |>.setBool `pp.funBinderTypes true
      |>.setBool `pp.deepTerms true |>.set `pp.maxSteps (100000000 : Nat)
      |>.set `format.width (100000 : Nat)) (ppExpr e)
  return toString fmt

def finalType (n : Name) : MetaM String := do
  let some info := (← getEnv).find? n | throwError "missing {n}"
  let text ← ppStatement info.type
  -- An elided statement would hide a changed premise from the snapshot and the ratchet.
  if (text.splitOn "[...]").length > 1 then throwError "the statement of {n} prints elided"
  return escape text

/-- Self-test: two terms that differ only at depth 200 must print differently. -/
def deepProbe : MetaM Unit := do
  let deep (leaf : Nat) := (List.range 200).foldl (fun e _ => mkApp (mkConst ``Nat.succ) e) (mkNatLit leaf)
  if (← ppStatement (deep 0)) == (← ppStatement (deep 1)) then
    throwError "the statement printer elides deep subterms"

def mentions (e : Expr) (c : Name) : Bool := (e.find? fun x => x.isConstOf c).isSome

def ownedBy (env : Environment) (n : Name) (p : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => p.isPrefixOf env.header.moduleNames[idx]!
  | none => false

def needsMpi (r : Row) : Bool := (r.cls == "proto" && r.obs != "local") || r.obs == "composed"

/-- Returns the first error of one ledger directory, or the finals text when it is consistent. -/
def auditDir (dir : String) (qual : Std.HashMap String String) (kmap : Std.HashMap String String)
    (checkFinals : Bool := true) (finalsOverride : Option String := none) :
    MetaM (Except String String) := do
  let env ← getEnv
  let read (f : String) : IO String := IO.FS.readFile (dir ++ "/" ++ f)
  let ledgerText ← read "impl_coverage.tsv"
  let pairsText ← read "impl_coverage_pairs.tsv"
  let finalsText ← match finalsOverride with
    | some t => pure t
    | none => read "impl_coverage_finals.tsv"
  let raw ← match parseTsv ledgerText ledgerHeader with
    | .ok r => pure r
    | .error e => return .error s!"ledger: {e}"
  let pairsRaw ← match parseTsv pairsText "decl\tentry\tdomain" with
    | .ok r => pure r
    | .error e => return .error s!"pairs: {e}"
  let rows := raw.map toRow
  -- check 3: decl set and key uniqueness
  let mut seenDecl : Std.HashSet String := {}
  let mut keys : Std.HashSet String := {}
  for r in rows do
    unless qual.contains r.decl do
      let known := if env.contains r.decl.toName then "exists in the environment" else "unknown constant"
      return .error s!"ledger row for a non-qualifying declaration ({known}): {r.decl}"
    let key := s!"{r.decl}|{r.entry}|{r.obs}|{r.domain}"
    if keys.contains key then return .error s!"duplicate key: {key}"
    keys := keys.insert key
    seenDecl := seenDecl.insert r.decl
  for (d, _) in qual.toList do
    unless seenDecl.contains d do return .error s!"qualifying declaration missing from the ledger: {d}"
  -- observation pairs
  let mut designated : Std.HashSet String := {}
  for p in pairsRaw do
    designated := designated.insert s!"{get p 0}|{get p 1}|{get p 2}"
  for k in designated.toList do
    let parts := k.splitOn "|"
    let base := s!"{parts[0]!}|{parts[1]!}"
    let dom := parts[2]!
    for o in ["local", "composed"] do
      unless keys.contains s!"{base}|{o}|{dom}" do return .error s!"designated pair lacks a {o} row: {k}"
  for r in rows do
    if (r.obs == "local" || r.obs == "composed") && !designated.contains s!"{r.decl}|{r.entry}|{r.domain}" then
      return .error s!"local/composed observation on a non-designated key: {r.decl}"
  -- per-row checks
  let mut finals : Std.HashSet String := {}
  for r in rows do
    let some sort := qual.get? r.decl | return .error s!"unknown {r.decl}"
    unless ["rust", "proto", "native", "vocab"].contains r.cls do return .error s!"bad class {r.cls}: {r.decl}"
    if sort == "type" && r.cls != "vocab" then return .error s!"type-valued declaration must be vocab: {r.decl}"
    if r.cls == "vocab" then
      if r.status != "-" then return .error s!"vocab row with a status: {r.decl}"
      if sort == "data" && r.note.isEmpty then return .error s!"vocab data definition without a note: {r.decl}"
      continue
    if r.status == "-" then return .error s!"non-vocab row without a status: {r.decl}"
    if r.obs.isEmpty || r.obs == "-" || r.domain.isEmpty || r.domain == "-" then
      return .error s!"non-vocab row without an observation or domain: {r.decl}"
    if (r.status == "refined" || r.status.startsWith "glue:") && (r.entry.isEmpty || r.entry == "-") then
      return .error s!"closed row without an entry: {r.decl}"
    if r.status == "refined" || r.status.startsWith "glue:" then
      for h in (r.hyps.splitOn " ").filter (!·.isEmpty) do
        unless glueKinds.contains h do return .error s!"unknown hypothesis kind {h}: {r.decl}"
    if r.status == "pending" then
      unless targets.contains r.target do return .error s!"pending row without a valid target: {r.decl}"
    else if r.status.startsWith "trusted:" then
      unless reasons.contains (r.status.drop 8).toString do return .error s!"unknown trusted reason: {r.decl}"
      if r.note.isEmpty then return .error s!"trusted row without a note: {r.decl}"
    else if r.status.startsWith "glue:" then
      unless glueKinds.contains (r.status.drop 5).toString do return .error s!"unknown glue kind: {r.decl}"
      if r.note.isEmpty then return .error s!"glue row without a note: {r.decl}"
      if r.glue.isEmpty || r.hyps.isEmpty || r.test.isEmpty then
        return .error s!"glue row without glue_item, hypotheses or test: {r.decl}"
      let lc ← match r.glue.splitOn "=" with
        | [rustItem, leanConst] =>
          if rustItem.isEmpty || leanConst.isEmpty then return .error s!"bad glue_item: {r.decl}"
          pure leanConst.toName
        | _ => return .error s!"bad glue_item: {r.decl}"
      if lc == r.decl.toName then return .error s!"glue transcription is the declaration itself: {r.decl}"
      unless (env.find? lc).any (fun i => i matches .defnInfo _) do
        return .error s!"glue transcription is not an Impl definition: {r.decl}"
      unless ownedBy env lc `PencilSpec.Impl do return .error s!"glue transcription outside Impl: {r.decl}"
      let some (.thmInfo t) := env.find? r.final.toName | return .error s!"glue final is not a theorem: {r.decl}"
      unless ownedBy env r.final.toName `PencilSpec.Impl do return .error s!"glue final outside Impl: {r.decl}"
      unless mentions t.type r.decl.toName && mentions t.type lc do
        return .error s!"glue final does not mention the declaration and its transcription: {r.decl}"
      if needsMpi r && !mentions t.type `PencilSpec.Algorithm.MpiSemantics then
        return .error s!"composed protocol final does not mention MpiSemantics: {r.decl}"
      finals := finals.insert r.final
    else if r.status == "refined" then
      if r.kernels.isEmpty then return .error s!"refined row without kernels: {r.decl}"
      if r.test.isEmpty then return .error s!"refined row without a test: {r.decl}"
      let mut leans : Array Name := #[]
      for pair in (r.kernels.splitOn " ").filter (!·.isEmpty) do
        let parts := pair.splitOn "="
        if parts.length != 2 then return .error s!"bad kernels pair {pair}: {r.decl}"
        let lean := parts[0]!.toName
        let rustParts := parts[1]!.splitOn "::"
        if rustParts.length != 2 then return .error s!"bad Rust kernel path {parts[1]!}: {r.decl}"
        let some ns := kmap.get? rustParts[0]! | return .error s!"kernel file not registered: {r.decl}"
        unless lean == (ns ++ "." ++ rustParts[1]!).toName do
          return .error s!"kernel Lean name does not match its Rust function: {pair}"
        unless (env.find? lean).any (fun i => i matches .defnInfo _) do
          return .error s!"kernel is not an extracted definition: {pair}"
        unless (env.getModuleIdxFor? lean).any (env.header.moduleNames[·]! == ns.toName) do
          return .error s!"kernel is not owned by its registered module: {pair}"
        leans := leans.push lean
      let some (.thmInfo t) := env.find? r.final.toName | return .error s!"refined final is not a theorem: {r.decl}"
      unless ownedBy env r.final.toName `PencilSpec.Impl do return .error s!"refined final outside Impl: {r.decl}"
      unless mentions t.type r.decl.toName do return .error s!"final does not mention the declaration: {r.decl}"
      if needsMpi r && !mentions t.type `PencilSpec.Algorithm.MpiSemantics then
        return .error s!"composed protocol final does not mention MpiSemantics: {r.decl}"
      for lean in leans do
        unless mentions t.type lean do return .error s!"final does not mention kernel {lean}: {r.decl}"
      finals := finals.insert r.final
    else
      return .error s!"bad status {r.status}: {r.decl}"
  -- finals snapshot
  let mut lines : Array String := #[]
  for f in finals.toList.toArray.qsort (· < ·) do
    lines := lines.push s!"{f}\t{← finalType f.toName}"
  let snapshot := "final\ttype\n" ++ String.join (lines.toList.map (· ++ "\n"))
  if checkFinals && finalsText != snapshot && (← IO.getEnv "UPDATE_FINALS") != some "1" then
    return .error "impl_coverage_finals.tsv does not match the final theorem types; run ./impl_coverage_audit.sh --update-finals"
  return .ok snapshot

/-- Fixture only: a kernel-looking name defined outside the registered module, which the root
audit would reject in a library module. -/
def PencilSpec.Impl.ScalarKernel.squatter : Nat := 0

#eval show MetaM Unit from do
  deepProbe
  let (qual, privates) ← qualifying
  unless privates.isEmpty do throwError "private definitions in Algorithm (promote or inline): {privates}"
  let srcCount := ((← IO.getEnv "SRC_COUNT").getD "0").toNat!
  if srcCount != qual.size then
    throwError "qualifying set has {qual.size} declarations but the source headers count {srcCount}"
  let mut kmap : Std.HashMap String String := {}
  for l in ((← IO.getEnv "KERNEL_MAP").getD "").splitOn "\n" do
    match l.splitOn "\t" with
    | [r, ns] => kmap := kmap.insert r ns
    | _ => pure ()
  let dirs := ((← IO.getEnv "LEDGER_DIRS").getD ".").splitOn "\n" |>.filter (!·.isEmpty)
  if ← System.FilePath.pathExists "./expect" then
    throwError "a stray ./expect file: the production ledger never takes a fixture expectation"
  for dir in dirs do
    let expect ← (do
      if ← System.FilePath.pathExists (dir ++ "/expect") then
        return some ((← IO.FS.readFile (dir ++ "/expect")).trimAscii.toString)
      else return none)
    if expect == some "accept-roundtrip" then
      -- The snapshot the audit computes is accepted, and the same snapshot with one premise added
      -- to an unchanged final name is rejected.
      let .ok snap ← auditDir dir qual kmap (checkFinals := false)
        | throwError "fixture {dir} was rejected before the snapshot round trip"
      if !(snap.splitOn "\n").any (·.contains '\t') || (snap.splitOn "\n").length < 3 then
        throwError "fixture {dir}: the snapshot holds no final theorem"
      let .ok _ ← auditDir dir qual kmap (finalsOverride := some snap)
        | throwError "fixture {dir}: the computed snapshot was rejected"
      let lines := snap.splitOn "\n"
      let stale := "\n".intercalate (lines.map fun l =>
        if l.startsWith "final\t" || l.isEmpty then l else l ++ " ∧ True")
      match ← auditDir dir qual kmap (finalsOverride := some stale) with
      | .ok _ => throwError "fixture {dir}: a changed statement under the same final name was accepted"
      | .error e =>
        unless (e.splitOn "does not match").length > 1 do throwError "fixture {dir}: unexpected error {e}"
      IO.println s!"fixture {dir}: snapshot round trip accepted, changed statement rejected"
      continue
    match ← auditDir dir qual kmap (checkFinals := expect != some "accept"), expect with
    | .ok snap, none =>
      if (← IO.getEnv "UPDATE_FINALS") == some "1" then IO.FS.writeFile (dir ++ "/impl_coverage_finals.tsv") snap
      let text ← IO.FS.readFile (dir ++ "/impl_coverage.tsv")
      let mut counts : Std.HashMap String Nat := {}
      for l in (((text.splitOn "\n").filter (fun l => !l.isEmpty && !l.startsWith "#")).drop 1) do
        let c := fields l
        let k := s!"{get c 1}/{get c 2}"
        counts := counts.insert k (counts.getD k 0 + 1)
      let summary := ", ".intercalate ((counts.toList.map fun (k, v) => s!"{k} {v}").toArray.qsort (· < ·)).toList
      IO.println s!"impl coverage ledger {dir}: consistent ({qual.size} qualifying declarations; {summary})"
    | .error e, none => throwError "impl coverage ledger {dir}: {e}"
    | .ok _, some "accept" => IO.println s!"fixture {dir}: accepted as expected"
    | .error e, some "accept" => throwError "fixture {dir} was rejected: {e}"
    | .ok _, some exp => throwError "fixture {dir} was accepted, expected: {exp}"
    | .error e, some exp =>
      unless (e.splitOn exp).length > 1 do throwError "fixture {dir} failed with '{e}', expected '{exp}'"
      IO.println s!"fixture {dir}: rejected as expected"
LEAN
} | SRC_COUNT="$src_count" KERNEL_MAP="$kernel_map" LEDGER_DIRS="$dirs" UPDATE_FINALS="$UPDATE" lake env lean --stdin
