import PencilSpec.Algorithm.IoSession.NamedScan
import PencilSpec.Algorithm.IoSession.Hdf5TreeWalk
import PencilSpec.Algorithm.Preflight
import PencilSpec.Spec.Protocol

/-! Session calls at collective agreement boundaries. Faults describe the
native calls actually reached, not speculative failures of unused handles. -/
namespace PencilSpec.Algorithm.IoSession.Protocol

open PencilSpec.Spec.IoSession PencilSpec.Spec.Protocol Hdf5TreeWalk

variable {n : ℕ} [NeZero n] {S D A : Type}

/-! ## Opening before a session exists -/

structure Native (n : ℕ) where
  duplicate : Fin n → Handle := fun _ => .opened
  installFailed : Bool := false
  restoreFailed : Bool := false
  handlerOk : Bool := true
  commFreeFailed : Bool := false
  info : Handle := .opened
  infoDropFailed : Bool := false
  faplOk : Bool := true
  faplCloseFailed : Bool := false
  file : Fin n → Handle := fun _ => .opened
  fileCloseFailed : Bool := false
  setupOk : Bool := true
  namespaceOpen : Fin n → Handle := fun _ => .opened
  namespaceCloseFailed : Bool := false

def nextSessionId (counter : ℕ) : Option ℕ :=
  if 0 < counter ∧ counter < NamedScan.wordMax then some counter else none

def duplicateComm (f : Native n) : Result Unit :=
  if f.installFailed || f.restoreFailed then .aborted else
  match acquire f.duplicate with
  | .aborted => .aborted
  | .err => .err
  | .ok _ => if f.handlerOk then .ok () else Result.close .err f.commFreeFailed

def withInfo (info : Handle) (dropFailed : Bool) (body : Result Unit) : Result Unit :=
  match info with
  | .wrapperAbort => .aborted
  | .failed => .err
  | .opened => Result.close body dropFailed

def finishOpen (f : Native n) (opened setup : Result Unit) : Result Unit :=
  match opened with
  | .aborted => .aborted
  | .err => Result.close .err f.commFreeFailed
  | .ok _ => match setup with
    | .aborted => .aborted
    | .ok _ => .ok ()
    | .err => Result.close .err (f.fileCloseFailed || f.commFreeFailed)

def mpiNativeOpen (f : Native n) (setup : Result Unit) : Result Unit :=
  match f.info with
  | .wrapperAbort => .aborted
  | .failed => .err
  | .opened =>
    let result := (duplicateComm f).bind fun _ =>
      finishOpen f (acquire f.file) (if f.setupOk then setup else .err)
    match result with
    | .err => Result.close .err f.infoDropFailed
    | _ => result

/-- A failed FAPL creation leaves no list to close and no info to drop. -/
def hdf5NativeOpen (f : Native n) (hints : Bool) (setup : Result Unit) : Result Unit :=
  (duplicateComm f).bind fun _ =>
    let info := if hints then withInfo f.info f.infoDropFailed (.ok ()) else .ok ()
    let opened := if f.faplOk then Result.close (info.bind fun _ => acquire f.file) f.faplCloseFailed
      else .err
    let root := (acquire f.namespaceOpen).bind fun _ =>
      Result.close (if f.setupOk then .ok () else .err) f.namespaceCloseFailed
    finishOpen f opened (root.bind fun _ => setup)

omit [NeZero n] in
theorem duplicateComm_fail_stop (f : Native n)
    (stop : f.installFailed = true ∨ f.restoreFailed = true ∨ ∃ r, f.duplicate r = .wrapperAbort) :
    duplicateComm f = .aborted := by
  rcases stop with s | s | ⟨r, s⟩
  · simp [duplicateComm, s]
  · simp [duplicateComm, s]
  · have : acquire f.duplicate = .aborted := by
      have opened : ¬ ∀ r, f.duplicate r = .opened := fun all => by simp [all r] at s
      have failed : ¬ ∀ r, f.duplicate r = .failed := fun all => by simp [all r] at s
      simp only [acquire, opened, failed, ite_false]
    simp [duplicateComm, this]

private theorem files_failed {f : Native n} (files : ∀ r, f.file r = .failed) : acquire f.file = .err := by
  have opened : ¬ ∀ r, f.file r = .opened := fun all => by simpa [files 0] using all 0
  rw [acquire, ite_eq_right opened, ite_eq_left files]

omit [NeZero n] in
theorem mpiNativeOpen_fail_stop (f : Native n) (setup : Result Unit)
    (stop : f.info = .wrapperAbort ∨ (f.info = .opened ∧ duplicateComm f = .aborted)) :
    mpiNativeOpen f setup = .aborted := by
  rcases stop with h | ⟨h, d⟩
  · simp [mpiNativeOpen, h]
  · simp [mpiNativeOpen, h, d, Result.bind]

/-- A unanimous returning open error stays an error only while every
cleanup succeeds. -/
theorem mpiNativeOpen_file_error (f : Native n) (setup : Result Unit) (info : f.info = .opened)
    (dup : duplicateComm f = .ok ()) (files : ∀ r, f.file r = .failed) :
    mpiNativeOpen f setup = if f.commFreeFailed || f.infoDropFailed then .aborted else .err := by
  cases hc : f.commFreeFailed <;> cases hi : f.infoDropFailed <;>
    simp [mpiNativeOpen, info, dup, Result.bind, files_failed files, finishOpen, Result.close, hc, hi]

omit [NeZero n] in
theorem hdf5NativeOpen_fail_stop (f : Native n) (hints : Bool) (setup : Result Unit)
    (stop : duplicateComm f = .aborted ∨
      (duplicateComm f = .ok () ∧ f.faplOk = true ∧ hints = true ∧ f.info = .wrapperAbort)) :
    hdf5NativeOpen f hints setup = .aborted := by
  rcases stop with d | ⟨d, fapl, h, info⟩
  · simp [hdf5NativeOpen, d, Result.bind]
  · simp [hdf5NativeOpen, d, Result.bind, fapl, h, info, withInfo, Result.close, finishOpen]

omit [NeZero n] in
theorem hdf5NativeOpen_fapl_error (f : Native n) (hints : Bool) (setup : Result Unit)
    (dup : duplicateComm f = .ok ()) (fapl : f.faplOk = false) :
    hdf5NativeOpen f hints setup = if f.commFreeFailed then .aborted else .err := by
  simp [hdf5NativeOpen, dup, Result.bind, fapl, finishOpen, Result.close]

/-- The payload is opaque. The supplied name decodes the scanner's UTF-8
bytes, not a replacement name. -/
def recordView (r : NamedScan.Record) (name : String) (value : ℕ) : String × Rec :=
  (name, ⟨value, r.fields.global.length, r.fields.extra.length, 0⟩)

structure Index (c : NamedScan.Container) where
  records : List NamedScan.Record
  tail : ℕ
  scanned : NamedScan.scanRoot c PublicMpiMaxRecords = .ok (records, tail)
  name : NamedScan.Record → String
  value : NamedScan.Record → ℕ
  utf8 : ∀ r ∈ records, (name r).toUTF8.data.toList = r.fields.name
  valid : ∀ r ∈ records, ValidKey PublicNamedKeyMax (name r)

def Index.store {c : NamedScan.Container} (i : Index c) : MpiNamedStore :=
  ⟨i.records.map (fun r => recordView r (i.name r) (i.value r)), decide (i.tail < c.size),
    decide (i.records.length = PublicMpiMaxRecords ∧ i.tail < c.size)⟩

private theorem scan_invariant {c : NamedScan.Container} {left p seen rs tail}
    (ok : NamedScan.scan c left p seen = .ok (rs, tail)) :
    (rs.map (fun r => r.fields.name)).Nodup ∧ (∀ r ∈ rs, r.fields.name ∉ seen) ∧
    (rs.length = left → c.size ≤ tail) := by
  induction left generalizing p seen rs tail with
  | zero =>
    rw [NamedScan.scan] at ok; split at ok; · contradiction
    cases ok; simp; omega
  | succ left ih =>
    rw [NamedScan.scan] at ok
    split at ok
    · split at ok
      · cases ok; simp
      · contradiction
      · rename_i r q step
        cases recursed : NamedScan.scan c left q (r.fields.name :: seen) with
        | error => rw [recursed] at ok; contradiction
        | ok result =>
          obtain ⟨rest, stop⟩ := result
          rw [recursed] at ok; cases ok
          obtain ⟨unique, fresh, last⟩ := ih recursed
          refine ⟨List.nodup_cons.mpr ⟨?_, unique⟩, ?_, fun h => last (Nat.succ.inj h)⟩
          · rintro h
            obtain ⟨x, hx, eq⟩ := List.mem_map.mp h
            exact fresh x hx (List.mem_cons.mpr (.inl eq))
          · rw [List.forall_mem_cons]
            exact ⟨(NamedScan.advance_valid step).2.2.1,
              fun x hx h => fresh x hx (List.mem_cons_of_mem _ h)⟩
    · cases ok; simp

theorem Index.open_ok {c : NamedScan.Container} (i : Index c) (mode : OpenMode)
    (existing : mode ≠ .create) (complete : mode = .append → i.tail = c.size) :
    MpiOpen PublicMpiMaxRecords mode i.store := by
  have h := i.scanned
  have bounds := (NamedScan.scanRoot_terminates h).2
  unfold NamedScan.scanRoot at h
  split_ifs at h
  obtain ⟨unique, _, atLimit⟩ := scan_invariant h
  have noTail : ¬ (i.records.length = PublicMpiMaxRecords ∧ i.tail < c.size) :=
    fun pair => (not_lt.mpr (atLimit pair.1)) pair.2
  refine ⟨by simp [store, noTail], ?_, ?_, ?_⟩
  · apply List.Nodup.of_map (fun s : String => s.toUTF8.data.toList)
    simp only [store, List.map_map, Function.comp_def, recordView]
    rwa [List.map_congr_left i.utf8]
  · simp only [store, List.forall_mem_map, recordView]; exact i.valid
  · have fit := bounds.1
    cases mode with
    | create => contradiction
    | read => simp [store, scanError, noTail, not_lt.mpr fit]
    | append => simp [store, scanError, complete rfl, not_lt.mpr fit]

structure Session (S : Type) where
  identity : ℕ
  options : PencilSpec.Spec.IoSession.Options
  phase : SessionPhase S

inductive Opening (S : Type) where
  | exhausted (error : OpenError)
  | err | aborted | ok (s : Session S)

def openResult (backend : Backend) (counter : ℕ) (opts : PencilSpec.Spec.IoSession.Options)
    (m : OpenMode) (s : S) (native : Result Unit) : Opening S :=
  match nextSessionId counter with
  | none => .exhausted (match backend with | .mpi => .idExhausted | .hdf5 => .invalid "open identity exhausted")
  | some id => match native with
    | .aborted => .aborted
    | .err => .err
    | .ok _ => .ok ⟨id, opts, .open_ m s⟩

def Opening.Valid (init : OpenMode → S → Prop) (opts : PencilSpec.Spec.IoSession.Options) :
    Opening S → Prop
  | .ok s => s.options = opts ∧ 0 < s.identity ∧ ∃ m store, s.phase = .open_ m store ∧ init m store
  | _ => True

private theorem opening_valid {m : OpenMode} {s : S} {init : OpenMode → S → Prop}
    (backend : Backend) (counter : ℕ) (opts : PencilSpec.Spec.IoSession.Options) (native : Result Unit)
    (good : native = .ok () → init m s) :
    Opening.Valid init opts (openResult backend counter opts m s native) := by
  unfold openResult nextSessionId
  split_ifs with id
  · cases native with
    | ok => exact ⟨rfl, id.1, m, s, rfl, good rfl⟩
    | _ => trivial
  · trivial

omit [NeZero n] in
private theorem finish_ok {f : Native n} {opened setup : Result Unit}
    (h : finishOpen f opened setup = .ok ()) : setup = .ok () := by
  cases opened <;> cases setup <;> simp [finishOpen, Result.close] at * <;> split_ifs at h

omit [NeZero n] in
private theorem mpi_ok {f : Native n} {setup : Result Unit}
    (h : mpiNativeOpen f setup = .ok ()) : setup = .ok () := by
  cases info : f.info <;> simp only [mpiNativeOpen, info] at h <;> try contradiction
  cases dup : duplicateComm f <;> simp only [dup, Result.bind] at h <;> try contradiction
  · generalize eq : finishOpen f _ _ = result at h
    cases result with
    | ok => have good := finish_ok eq; split at good <;> simp_all
    | aborted => contradiction
    | err => simp only [Result.close] at h; split_ifs at h
  · unfold Result.close at h; split at h <;> contradiction

/-- A failed scan is `none`. A successful bounded scan is indexed by its
actual container. Read-only sessions may retain an incomplete suffix. -/
def mpiSetup (m : OpenMode) {c : NamedScan.Container} (idx : Option (Index c)) :
    MpiNamedStore × Result Unit :=
  match m, idx with
  | .create, _ => (⟨[], false, false⟩, .ok ())
  | _, none => (⟨[], false, false⟩, .err)
  | mode, some i => (i.store, if mode = .append ∧ i.tail ≠ c.size then .err else .ok ())

omit [NeZero n] in
theorem mpiSession_open_outcome_spec (counter : ℕ) (opts : PencilSpec.Spec.IoSession.Options)
    (m : OpenMode) (f : Native n) {c : NamedScan.Container} (idx : Option (Index c)) :
    let setup := mpiSetup m idx
    Opening.Valid (MpiOpen PublicMpiMaxRecords) opts
      (openResult .mpi counter opts m setup.1 (mpiNativeOpen f setup.2)) := by
  intro setup
  apply opening_valid
  intro h
  have ok := mpi_ok h
  unfold setup mpiSetup at *
  cases m <;> cases idx <;> simp only at ok ⊢ <;> try contradiction
  · simp [MpiOpen]
  · simp [MpiOpen]
  · exact Index.open_ok _ _ (by decide) (by simp)
  · rename_i i; exact i.open_ok _ (by decide) (by simpa using ok)

omit [NeZero n] in
private theorem hdf5_ok {f : Native n} {hints : Bool} {setup : Result Unit}
    (h : hdf5NativeOpen f hints setup = .ok ()) : setup = .ok () := by
  unfold hdf5NativeOpen at h
  cases dup : duplicateComm f <;> simp only [dup, Result.bind] at h <;> try contradiction
  have good := finish_ok h
  split at good <;> first | assumption | contradiction

/-- The store is the projection of the native tree. Native enumeration
supplies unique paths with their parent groups; aliases are not excluded. -/
structure Snapshot (n : ℕ) [NeZero n] where
  tree : Input n
  directory : Directory (project tree)

def Snapshot.store (snap : Snapshot n) : Hdf5Store := project snap.tree

theorem Snapshot.faithful (snap : Snapshot n) (ds) (ok : inspectTree PublicHdf5TreeLimits snap.tree = .ok ds) :
    InspectTree PublicHdf5PathLimits PublicHdf5TreeLimits snap.store ∧ Hdf5Catalog snap.store ds :=
  inspectTree_refines_spec snap.directory ok

def hdf5Setup (m : OpenMode) (snap : Snapshot n) : Hdf5Store × Result Unit :=
  match m with
  | .create => (⟨snap.store.root, []⟩, .ok ())
  | .read => (snap.store, .ok ())
  | .append => (snap.store, (inspectTree PublicHdf5TreeLimits snap.tree).bind fun _ => .ok ())

theorem hdf5Session_open_outcome_spec (counter : ℕ) (opts : PencilSpec.Spec.IoSession.Options)
    (m : OpenMode) (f : Native n) (snap : Snapshot n) :
    let setup := hdf5Setup m snap
    Opening.Valid (Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits) opts
      (openResult .hdf5 counter opts m setup.1 (hdf5NativeOpen f (!opts.hints.isEmpty) setup.2)) := by
  intro setup
  apply opening_valid
  intro h
  have ok := hdf5_ok h
  cases m with
  | create => rfl
  | read => trivial
  | append =>
    cases eq : inspectTree PublicHdf5TreeLimits snap.tree with
    | ok ds => exact (snap.faithful ds eq).1
    | _ => simp [setup, hdf5Setup, eq, Result.bind] at ok

/-! ## Concrete data paths and native return classes -/

inductive ErrorClass where
  | closed | poisoned | closedOrPoisoned | preflight | readOnly | notFound | scan (error : ScanError)
  | primary | cleanup | commitUncertain | peer | native (code : ℕ)
  deriving DecidableEq

inductive RankOutcome where
  | ok | error (why : ErrorClass) | aborted
  deriving DecidableEq

/-- Native rank errors may differ. A peer without a local error still returns
an error after the failed agreement. -/
def rankResults (result : RankOutcome) (errors : Fin n → Option ℕ) (r : Fin n) : RankOutcome :=
  match result with
  | .error e => .error ((errors r).map ErrorClass.native |>.getD e)
  | _ => result

theorem uniform_success (result : RankOutcome) (errors : Fin n → Option ℕ) :
    (∀ r, rankResults result errors r = .ok) ∨ (∀ r, rankResults result errors r ≠ .ok) := by
  cases result <;> simp [rankResults]

inductive Gate where
  | header | identity | filePath | key | congruence | descriptor | options | hints | writable
  | layout | allocate | scanReset | scan | lookup | metadata | parent | absent | prepare
  | datatype | mutation | payload | marker | flush | finalAgreement | reset | release | publish
  deriving DecidableEq

inductive MpiAction where
  | write | read | catalog | flush

def mpiStages : MpiAction → List Gate
  | .write => [.header, .identity, .key, .congruence, .descriptor, .writable, .layout, .prepare,
      .scanReset, .scan, .datatype, .mutation, .payload, .marker, .reset, .release]
  | .read => [.header, .identity, .key, .congruence, .descriptor, .layout, .allocate,
      .scanReset, .scan, .lookup, .metadata, .datatype, .payload, .reset, .release, .finalAgreement, .publish]
  | .catalog => [.header, .identity, .scanReset, .scan]
  | .flush => [.header, .identity, .flush]

inductive Hdf5Action where
  | group | write | read | catalog

def hdf5Stages : Hdf5Action → List Gate
  | .group => [.header, .identity, .filePath, .key, .writable, .parent, .absent, .mutation, .flush, .release]
  | .write => [.header, .identity, .filePath, .congruence, .descriptor, .options, .hints,
      .writable, .parent, .absent, .prepare, .mutation, .payload, .marker, .release]
  | .read => [.header, .identity, .filePath, .congruence, .descriptor, .options, .hints,
      .parent, .prepare, .payload, .finalAgreement, .release, .publish]
  | .catalog => [.header, .identity, .filePath, .key, .scan, .release]

structure Finish where
  primaryFailed : Bool
  resetFailed : Bool
  typeFreeFailed : Bool
  mutated : Bool
  markerAttempted : Bool

def Finish.poison (f : Finish) := f.resetFailed || (f.mutated && (f.primaryFailed || f.resetFailed))

def Finish.result (f : Finish) : RankOutcome :=
  if f.typeFreeFailed then .aborted
  else if f.primaryFailed then .error .primary
  else if f.resetFailed then .error (if f.markerAttempted then .commitUncertain else .cleanup)
  else .ok

/-- The primary error is reported before any cleanup error. -/
theorem finish_result_priority (f : Finish) (returns : f.typeFreeFailed = false) :
    (f.primaryFailed = true → f.result = .error .primary) ∧
    (f.primaryFailed = false → f.resetFailed = true →
      f.result = .error (if f.markerAttempted then .commitUncertain else .cleanup)) := by
  constructor <;> intros <;> simp_all [Finish.result]

/-- These are observations, not arbitrary requested store replacements. -/
inductive WriteImage where
  | unchanged | incomplete | committed

def WriteImage.mpi (image : WriteImage) (s : MpiNamedStore) (name : String) (r : Rec) :=
  match image with
  | .unchanged => s
  | .incomplete => {s with incompleteTail := true}
  | .committed => appendRecord s name r

def WriteImage.hdf5 (image : WriteImage) (s : Hdf5Store) (p : Path) (id : ObjId) (r : Rec) :=
  match image with
  | .unchanged => s
  | .incomplete => s.insert ⟨p, .incompleteDatasetLeaf id⟩
  | .committed => s.insert ⟨p, .committedDataset id r⟩

structure Exit (D A S : Type) where
  op : Operation D
  out : Outcome A
  result : RankOutcome
  phase : SessionPhase S

abbrev MpiExit := Exit MpiOp MpiResult MpiNamedStore
abbrev Hdf5Exit := Exit Hdf5Op Hdf5Result Hdf5Store

def fatal : Exit D A S := ⟨.nativeCleanup, .opUnrecoverable, .aborted, .aborted⟩

def writeExit (m : OpenMode) (s : MpiNamedStore) (key : String) (r : Rec)
    (f : Finish) (image : WriteImage) : MpiExit :=
  if f.typeFreeFailed then fatal
  else if f.poison then
    ⟨.data (.write key r), .data (if f.resetFailed then .cleanupResetErr none else .postMutationWriteErr),
      f.result, .poisoned (if f.mutated then image.mpi s key r else s)⟩
  else if f.primaryFailed then
    ⟨.data (.write key r), .data .preMutationWriteErr, f.result, .open_ m s⟩
  else ⟨.data (.write key r), .data .writeCommit, .ok, .open_ m (appendRecord s key r)⟩

def readExit (m : OpenMode) (s : MpiNamedStore) (key : String) (before value : ℕ)
    (primary reset free finalFailed : Bool) : MpiExit :=
  let op := Operation.data (MpiOp.read key before)
  if free then fatal
  else if reset then ⟨op, .data (.cleanupResetErr (some before)),
    .error (if primary then .primary else .cleanup), .poisoned s⟩
  else if primary || finalFailed then ⟨op, .data (.normalReadErr before), .error .primary, .open_ m s⟩
  else ⟨op, .data (.readOk value), .ok, .open_ m s⟩

/-- `result?` precedes `cleanup?`: a reset failure poisons but keeps the
primary read error. -/
theorem read_result_priority (m : OpenMode) (s : MpiNamedStore) (key : String)
    (before value : ℕ) (finalFailed : Bool) :
    (readExit m s key before value true true false finalFailed).result = .error .primary ∧
    (readExit m s key before value true true false finalFailed).phase = .poisoned s := by
  simp [readExit]

/-- A preflight/scan error never reaches `finish_operation`. Only an agreed
successful datatype acquisition may reach the mutation and marker phases. -/
inductive MpiCall (n : ℕ) [NeZero n] (m : OpenMode) (s : MpiNamedStore) : MpiExit → Prop where
  | reject (op) : MpiCall n m s ⟨.data op, .data .preflightErr, .error .preflight, .open_ m s⟩
  | readonly (k r) (read : m = .read) : MpiCall n m s
      ⟨.data (.write k r), .data .preflightErr, .error .readOnly, .open_ m s⟩
  | scanReject (key r e) (mode : m ≠ .read) (valid : ValidKey PublicNamedKeyMax key)
      (bad : appendError PublicMpiMaxRecords true s key = some e) : MpiCall n m s
      ⟨.data (.write key r), .data (.preflightOrLimitOrDupReject e), .error (.scan e), .open_ m s⟩
  | notFound (key b) (missing : key ∉ s.committed.map Prod.fst) : MpiCall n m s
      ⟨.data (.read key b), .data (.normalReadErr b), .error .notFound, .open_ m s⟩
  | scanReset (op) : MpiCall n m s ⟨.data op, .data .preflightErr, .error .cleanup, .open_ m s⟩
  | flush (failed : Bool) : MpiCall n m s ⟨.data .flush, .data (if failed then .flushErr else .flushOk),
      if failed then .error .primary else .ok, .open_ m s⟩
  | catalog (result) (h : Catalog PublicMpiMaxRecords true s result) : MpiCall n m s
      ⟨.data .catalog, .data (.catalog result), match result with
        | .ok _ => .ok | .error e => .error (.scan e), .open_ m s⟩
  | datatypeFatal (handles : Fin n → Handle) (fatalOpen : acquire handles = .aborted) : MpiCall n m s fatal
  | read (key b r) (valid : ValidKey PublicNamedKeyMax key)
      (found : Readable PublicMpiMaxRecords true s key r) (handles : Fin n → Handle)
      (primary reset free last : Bool) (returning : acquire handles ≠ .aborted)
      (failed : acquire handles = .err → primary = true) : MpiCall n m s
      (readExit m s key b r.value primary reset free last)
  | write (key r f image) (ready : CanAppend PublicMpiMaxRecords m s key)
      (handles : Fin n → Handle) (returning : acquire handles ≠ .aborted)
      (mutation : f.mutated = decide (acquire handles = .ok ()))
      (before : f.mutated = false → f.primaryFailed = true ∧ f.markerAttempted = false)
      (success : f.primaryFailed = false → f.markerAttempted = true ∧ image = .committed)
      (marker : image = .committed → f.markerAttempted = true) :
      MpiCall n m s (writeExit m s key r f image)

theorem mpi_write_poison (m s key r f image) (returns : f.typeFreeFailed = false) :
    (∃ t, (writeExit m s key r f image).phase = .poisoned t) ↔
      f.resetFailed = true ∨ (f.mutated = true ∧ (f.primaryFailed = true ∨ f.resetFailed = true)) := by
  simp only [writeExit, returns, Bool.false_eq_true, ↓reduceIte]
  split_ifs <;> simp_all [Finish.poison]

private theorem mpi_effect {m s exit} (call : MpiCall n m s exit) :
    MpiSessionStep PublicMpiMaxRecords exit.op exit.out (.open_ m s) exit.phase := by
  cases call with
  | reject | readonly | scanReset => exact .data .preflightErr
  | scanReject _ _ _ mode valid bad => exact .data (.rejected mode valid bad)
  | notFound => exact .data .normalReadErr
  | flush failed => cases failed; exact .data .flushOk; exact .data .flushErr
  | catalog _ h => exact .data (.catalog h)
  | datatypeFatal => exact .opUnrecoverable
  | read _ _ r valid found =>
    unfold readExit; dsimp only; split_ifs
    · exact .opUnrecoverable
    · exact .data (.resetRead valid found)
    · exact .data (.resetRead valid found)
    · exact .data .normalReadErr
    · exact .data (.readOk valid found)
  | write _ _ f image ready =>
    unfold writeExit; split_ifs
    all_goals first | exact .opUnrecoverable | exact .data (.preMutationWriteErr ready) |
      exact .data (.writeCommit ready) | apply Step.data
    all_goals
      apply MpiEffect.writeFailure ready
      · first | exact .inl rfl | exact .inr rfl
      · cases image <;> simp [UncertainAppend, WriteImage.mpi]

/-! ## HDF5 operations -/

structure Hdf5Faults where
  compoundCleanup : Bool := false
  transferPlistCleanup : Bool := false
  typeMatchesCleanup : Bool := false
  resourceClose : Bool := false
  groupClose : Bool := false

def Hdf5Faults.fatal (f : Hdf5Faults) := f.compoundCleanup || f.transferPlistCleanup ||
  f.typeMatchesCleanup || f.resourceClose || f.groupClose

/-- The poisoned bit is transient during mutations. It clears only on success
through all flush and cleanup gates. -/
def hdf5WriteExit (m : OpenMode) (s : Hdf5Store) (p : Path) (i : ObjId) (r : Rec)
    (o : PencilSpec.Spec.IoSession.Options) (started failed : Bool) (image : WriteImage)
    (fault : Hdf5Faults) : Hdf5Exit :=
  let op := Operation.data (Hdf5Op.writeDataset p i r o)
  if fault.fatal then fatal
  else if !started then ⟨op, .data .preMutationErr, .error .preflight, .open_ m s⟩
  else if failed then ⟨op, .data .postMutationErr, .error .primary, .poisoned (image.hdf5 s p i r)⟩
  else ⟨op, .data .inserted, .ok, .open_ m (s.insert ⟨p, .committedDataset i r⟩)⟩

def hdf5ReadExit (m : OpenMode) (s : Hdf5Store) (p : Path) (b value : ℕ)
    (o : PencilSpec.Spec.IoSession.Options) (lastOk : Bool) (fault : Hdf5Faults) : Hdf5Exit :=
  let op := Operation.data (Hdf5Op.read p b o)
  if fault.fatal then fatal
  else if lastOk then ⟨op, .data (.readOk value), .ok, .open_ m s⟩
  else ⟨op, .data (.readErr b), .error .primary, .open_ m s⟩

/-- A failed group flush leaves the inserted link in a poisoned session. -/
def hdf5GroupExit (m : OpenMode) (s : Hdf5Store) (p : Path) (i : ObjId) (opened : Result Unit)
    (closeFailed flushFailed : Bool) : Hdf5Exit :=
  if closeFailed ∨ opened = .aborted then fatal
  else if opened = .err then
    ⟨.data (.createGroup p i), .data .postMutationErr, .error .primary, .poisoned s⟩
  else if flushFailed then ⟨.data (.createGroup p i), .data .postMutationErr,
    .error .primary, .poisoned (s.insert ⟨p, .group i⟩)⟩
  else ⟨.data (.createGroup p i), .data .inserted, .ok, .open_ m (s.insert ⟨p, .group i⟩)⟩

inductive Hdf5Call (n : ℕ) [NeZero n] (opening : PencilSpec.Spec.IoSession.Options)
    (m : OpenMode) (s : Hdf5Store) : Hdf5Exit → Prop where
  | reject (op) : Hdf5Call n opening m s ⟨.data op, .data .preMutationErr, .error .preflight, .open_ m s⟩
  | group (p i) (fresh : Fresh PublicHdf5PathLimits m s ⟨p, .group i⟩)
      (handles : Fin n → Handle) (closeFailed flushFailed : Bool) : Hdf5Call n opening m s
      (hdf5GroupExit m s p i (acquire handles) closeFailed flushFailed)
  | write (p i r o started failed image faults) (hints : Hdf5Options opening o)
      (fresh : Fresh PublicHdf5PathLimits m s ⟨p, .committedDataset i r⟩) :
      Hdf5Call n opening m s (hdf5WriteExit m s p i r o started failed image faults)
  | read (p i r o b lastOk faults) (hints : Hdf5Options opening o)
      (path : ValidPath PublicHdf5PathLimits p) (found : resolve s p = some (.committedDataset i r)) :
      Hdf5Call n opening m s (hdf5ReadExit m s p b r.value o lastOk faults)
  | mixed (handles : Fin n → Handle) (failed : acquire handles = .aborted) : Hdf5Call n opening m s fatal
  | catalog (snap : Snapshot n) (same : snap.store = s) : Hdf5Call n opening m s
      (match inspectTree PublicHdf5TreeLimits snap.tree with
       | .aborted => fatal
       | .err => ⟨.data .catalog, .data .preMutationErr, .error .primary, .open_ m s⟩
       | .ok ds => ⟨.data .catalog, .data (.catalog ds), .ok, .open_ m s⟩)

private theorem hdf5_effect {opts m s exit} (call : Hdf5Call n opts m s exit) :
    Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits opts exit.op exit.out (.open_ m s) exit.phase := by
  cases call with
  | reject => exact .data .preMutationErr
  | mixed => exact .opUnrecoverable
  | group p i fresh =>
    unfold hdf5GroupExit; split_ifs
    · exact .opUnrecoverable
    · exact .data (.postMutationErr .group fresh (.inl rfl))
    · exact .data (.postMutationErr .group fresh (.inr (.inl rfl)))
    · exact .data (.inserted .group fresh)
  | write p i r o started failed image faults hints fresh =>
    unfold hdf5WriteExit; dsimp only; split_ifs
    · exact .opUnrecoverable
    · exact .data .preMutationErr
    · apply Step.data
      apply Hdf5Effect.postMutationErr (.dataset hints) fresh
      cases image
      · exact .inl rfl
      · exact .inr (.inr ⟨i, r, rfl, rfl⟩)
      · exact .inr (.inl rfl)
    · exact .data (.inserted (.dataset hints) fresh)
  | read p i r o b lastOk faults hints path found =>
    unfold hdf5ReadExit; dsimp only; split_ifs
    · exact .opUnrecoverable
    · exact .data (.readOk hints path found)
    · exact .data .readErr
  | catalog snap same =>
    subst s
    cases eq : inspectTree PublicHdf5TreeLimits snap.tree with
    | aborted => exact .opUnrecoverable
    | err => exact .data .preMutationErr
    | ok ds => exact .data (.catalog (snap.faithful ds eq).1 (snap.faithful ds eq).2)

/-! ## Entry guards, collective shutdown and finite in-flight calls -/

def entryError (backend : Backend) : SessionPhase S → Option ErrorClass
  | .open_ .. => none
  | .closed _ => some (match backend with | .mpi => .closed | .hdf5 => .closedOrPoisoned)
  | .poisoned _ => some (match backend with | .mpi => .poisoned | .hdf5 => .closedOrPoisoned)
  | .aborted => none

def entry (backend : Backend) (agreed : Bool) (s : SessionPhase S) :=
  (if agreed then entryError backend s else some .preflight, s)

def NonOpenRejected (backend : Backend) (effect : D → A → OpenMode → S → SessionPhase S → Prop) : Prop :=
  ∀ (s : S) (op : D),
    entry backend true (.closed s) = (some (match backend with
      | .mpi => .closed | .hdf5 => .closedOrPoisoned), .closed s) ∧
    entry backend true (.poisoned s) = (some (match backend with
      | .mpi => .poisoned | .hdf5 => .closedOrPoisoned), .poisoned s) ∧
    (¬ ∃ out t, Step effect (.data op) out (.closed s) t) ∧
    (¬ ∃ out t, Step effect (.data op) out (.poisoned s) t)

private theorem nonOpen (backend : Backend) (effect : D → A → OpenMode → S → SessionPhase S → Prop) :
    NonOpenRejected backend effect := by
  intro s op
  refine ⟨rfl, rfl, ?_, ?_⟩ <;> rintro ⟨_, _, h⟩ <;> cases h

theorem mpiSession_nonOpen_entry_rejected : NonOpenRejected .mpi (MpiEffect PublicMpiMaxRecords) :=
  nonOpen _ _

theorem hdf5Session_nonOpen_entry_rejected (opts) :
    NonOpenRejected .hdf5 (Hdf5Effect PublicHdf5PathLimits PublicHdf5TreeLimits opts) := nonOpen _ _

structure CloseChecks where
  agreed : Bool
  fileCloseFailed : Bool
  commFreeFailed : Bool
  infoDropFailed : Bool

def CloseChecks.failed (f : CloseChecks) := f.fileCloseFailed || f.commFreeFailed || f.infoDropFailed

abbrev Calls (D A S : Type) := OpenMode → S → Exit D A S → Prop

inductive Invoke (calls : Calls D A S) : SessionPhase S → Exit D A S → Prop where
  | data {m s e} (call : calls m s e) : Invoke calls (.open_ m s) e
  | close {p s} (active : Active p s) (f : CloseChecks) : Invoke calls p
      (if !f.agreed then ⟨.close, .closePreflightErr, .error .preflight, p⟩
       else if f.failed then ⟨.close, .closeUnrecoverable, .aborted, .aborted⟩
       else ⟨.close, .closeOk, .ok, .closed s⟩)
  | repeated {s} (agreed : Bool) : Invoke calls (.closed s)
      (if agreed then ⟨.close, .closeIdempotent, .ok, .closed s⟩
       else ⟨.close, .closePreflightErr, .error .preflight, .closed s⟩)
  | dropActive {p s} (active : Active p s) : Invoke calls p ⟨.drop, .dropActive, .aborted, .aborted⟩
  | dropClosed {s} : Invoke calls (.closed s) ⟨.drop, .dropClosed, .ok, .closed s⟩

abbrev Effect (D A S : Type) := D → A → OpenMode → S → SessionPhase S → Prop

def Sound (calls : Calls D A S) (effect : Effect D A S) :=
  ∀ {m s e}, calls m s e → Step effect e.op e.out (.open_ m s) e.phase

/-- A closed or poisoned session admits only close and drop calls. -/
theorem nonOpen_invocations {calls : Calls D A S} {s : S} {e : Exit D A S}
    (h : Invoke calls (.closed s) e ∨ Invoke calls (.poisoned s) e) : e.op = .close ∨ e.op = .drop := by
  rcases h with h | h <;> cases h <;> first | (split_ifs <;> simp) | simp

private theorem invocation {calls : Calls D A S} {effect : Effect D A S} (sound : Sound calls effect)
    {p e} (h : Invoke calls p e) : Step effect e.op e.out p e.phase := by
  cases h with
  | data h => exact sound h
  | close active f =>
    split_ifs
    · apply Step.closePreflightErr; cases active <;> simp
    · exact .closeUnrecoverable active
    · exact .closeOk active
  | repeated => split_ifs; exact .closeIdempotent; exact .closePreflightErr (by simp)
  | dropActive active => exact .dropActive active
  | dropClosed => exact .dropClosed

/-- Native faults are fixed for one invocation. During internal steps the
old phase and store remain observable. The terminal step publishes once. -/
inductive Machine (D A S : Type) where
  | idle (phase : SessionPhase S)
  | busy (frozen : SessionPhase S) (exit : Exit D A S) (remaining : List Gate)

def view : Machine D A S → SessionPhase S
  | .idle s | .busy s _ _ => s

class Schedule (D A : Type) where
  stages : D → A → List Gate

instance : Schedule MpiOp MpiResult where
  stages op out :=
    let full := mpiStages (match op with
      | .read .. => .read | .write .. => .write | .catalog => .catalog | .flush => .flush)
    match out with
    | .preflightErr => [.header, .identity]
    | .preflightOrLimitOrDupReject _ => full.takeWhile (· != .datatype)
    | .normalReadErr _ | .cleanupResetErr _ => full.takeWhile (· != .publish)
    | .preMutationWriteErr => full.takeWhile (· != .mutation) ++ [.reset, .release]
    | _ => full

instance : Schedule Hdf5Op Hdf5Result where
  stages op out :=
    let full := hdf5Stages (match op with
      | .read .. => .read | .writeDataset .. => .write | .createGroup .. => .group | .catalog => .catalog)
    match out with
    | .preMutationErr => full.takeWhile (· != .mutation) |>.takeWhile (· != .publish)
    | .readErr _ => full.takeWhile (· != .publish)
    | _ => full

/-- Internal milestones of the call. Failure labels collapse the exact site
of a returning native error, so the milestones are not a native call count. -/
def milestones [Schedule D A] (e : Exit D A S) : List Gate :=
  match e.op, e.out with
  | .data op, .data out => Schedule.stages op out
  | .close, .closeOk | .close, .closeUnrecoverable => [.header, .identity, .release]
  | .close, _ => [.header, .identity]
  | .nativeCleanup, _ => [.release]
  | _, _ => []

variable [Schedule D A]

inductive Move (calls : Calls D A S) : Machine D A S → Machine D A S → Prop where
  | start {p e} (h : Invoke calls p e) : Move calls (.idle p) (.busy p e (milestones e))
  | advance {p e stage rest} : Move calls (.busy p e (stage :: rest)) (.busy p e rest)
  | finish {p e} : Move calls (.busy p e []) (.idle e.phase)

def protocol (init : OpenMode → S → Prop) (calls : Calls D A S) : System (Machine D A S) where
  init x := ∃ m s, init m s ∧ x = .idle (.open_ m s)
  next := Move calls

def InFlight (calls : Calls D A S) : Machine D A S → Prop
  | .idle _ => True
  | .busy p e _ => Invoke calls p e

variable {init : OpenMode → S → Prop} {calls : Calls D A S} {effect : Effect D A S}

private theorem inFlight {x} (h : (protocol init calls).Reachable x) : InFlight calls x := by
  refine (protocol init calls).invariant (I := InFlight calls) ?_ ?_ h
  · rintro _ ⟨_, _, _, rfl⟩; trivial
  · intro a b inv step; cases step <;> first | assumption | trivial

theorem refinement (sound : Sound calls effect) :
    (protocol init calls).Refines (system init effect) view where
  initial := by rintro _ ⟨m, s, h, rfl⟩; exact ⟨m, s, h, rfl⟩
  simulate := by
    intro a b reach step
    cases step with
    | start | advance => exact .inr rfl
    | finish => exact .inl ⟨_, _, invocation sound (inFlight reach)⟩

abbrev mpiProtocol (n : ℕ) [NeZero n] := protocol (MpiOpen PublicMpiMaxRecords) (MpiCall n)
abbrev hdf5Protocol (n : ℕ) [NeZero n] (opts) := protocol (Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits)
  (Hdf5Call n opts)

theorem mpiSession_refines_spec : (mpiProtocol n).Refines (mpiSystem PublicMpiMaxRecords) view :=
  refinement mpi_effect

theorem hdf5Session_refines_spec (opts) : (hdf5Protocol n opts).Refines
    (hdf5System PublicHdf5PathLimits PublicHdf5TreeLimits opts) view := refinement hdf5_effect

structure Observation (n : ℕ) (D A S : Type) where
  phase : Fin n → SessionPhase S
  result : Fin n → RankOutcome
  op : Operation D
  out : Outcome A

def observe (e : Exit D A S) (errors : Fin n → Option ℕ) : Observation n D A S :=
  ⟨fun _ => e.phase, rankResults e.result errors, e.op, e.out⟩

def Labelled (n : ℕ) (calls : Calls D A S) (effect : Effect D A S) : Prop :=
  ∀ {s e}, Invoke calls s e → ∀ errors : Fin n → Option ℕ,
    let obs := observe e errors
    (∀ r, obs.phase r = e.phase) ∧
    ((∀ r, obs.result r = .ok) ∨ ∀ r, obs.result r ≠ .ok) ∧
    Step effect obs.op obs.out s e.phase

theorem mpiSession_perRank_labelled_refines :
    Labelled n (MpiCall n) (MpiEffect PublicMpiMaxRecords) := by
  intro s e h errors; exact ⟨fun _ => rfl, uniform_success _ _, invocation mpi_effect h⟩

theorem hdf5Session_perRank_labelled_refines (opts) : Labelled n (Hdf5Call n opts)
    (Hdf5Effect PublicHdf5PathLimits PublicHdf5TreeLimits opts) := by
  intro s e h errors; exact ⟨fun _ => rfl, uniform_success _ _, invocation hdf5_effect h⟩

theorem active_progress (p : SessionPhase S) (e : Exit D A S) (rest : List Gate) :
    (protocol init calls).Enabled (.busy p e rest) := by
  cases rest with
  | nil => exact ⟨_, .finish, by simp⟩
  | cons stage rest =>
    refine ⟨_, .advance, ?_⟩
    intro eq
    have impossible := congrArg List.length (Machine.busy.inj eq).2.2
    simp at impossible

/-- Weak fairness is needed only for the current invocation, not for issuing
another call. An aborted session never needs a scheduler step. -/
theorem active_eventually_returns {x : ℕ → Machine D A S} (trace : (protocol init calls).Trace x)
    (fair : (protocol init calls).Fair x) (i : ℕ) {p e rest} (atCall : x i = .busy p e rest) :
    ∃ j ≥ i, x j = .idle e.phase := by
  induction rest generalizing i with
  | nil =>
    by_contra no
    have fixed : ∀ j ≥ i, x j = .busy p e [] := by
      intro j hj
      induction j, hj using Nat.le_induction with
      | base => exact atCall
      | succ j hj ih =>
        rcases trace.2 j with step | same
        · rw [ih] at step
          generalize eq : x (j + 1) = t at step
          cases step; exact (no ⟨j+1, by omega, eq⟩).elim
        · exact same.symm.trans ih
    obtain ⟨j, hj, disabled | moved⟩ := fair i
    · rw [fixed j hj] at disabled; exact disabled (active_progress _ _ _)
    · exact moved.2 ((fixed j hj).trans (fixed (j+1) (by omega)).symm)
  | cons g rest ih =>
    by_cases advance : ∃ j ≥ i, x j = .busy p e rest
    · obtain ⟨j, hj, eq⟩ := advance
      obtain ⟨k, hk, done⟩ := ih j eq
      exact ⟨k, by omega, done⟩
    have fixed : ∀ j ≥ i, x j = .busy p e (g :: rest) := by
      intro j hj
      induction j, hj using Nat.le_induction with
      | base => exact atCall
      | succ j hj prior =>
        rcases trace.2 j with step | same
        · rw [prior] at step
          generalize eq : x (j + 1) = t at step
          cases step; exact (advance ⟨j+1, by omega, eq⟩).elim
        · exact same.symm.trans prior
    obtain ⟨j, hj, disabled | moved⟩ := fair i
    · rw [fixed j hj] at disabled; exact (disabled (active_progress _ _ _)).elim
    · exact (moved.2 ((fixed j hj).trans (fixed (j+1) (by omega)).symm)).elim

theorem simulate_path (sound : Sound calls effect) {x y}
    (reach : (protocol init calls).Reachable x)
    (path : Relation.ReflTransGen (protocol init calls).next x y) :
    Relation.ReflTransGen (system init effect).next (view x) (view y) := by
  induction path with
  | refl => exact .refl
  | tail path step ih =>
    obtain ⟨a, initial, prior⟩ := reach
    rcases (refinement sound).simulate _ _ ⟨a, initial, prior.trans path⟩ step with move | eq
    · exact ih.tail move
    · exact eq ▸ ih

theorem aborted_terminal (t) : ¬ (protocol init calls).next (.idle .aborted) t := by
  intro h
  cases h with
  | start call => cases call with
    | close active | dropActive active => cases active

theorem poisoned_never_reopens (sound : Sound calls effect) {x y}
    (reach : (protocol init calls).Reachable x) (step : (protocol init calls).Allowed x y)
    {s m t} (poison : view x = .poisoned s) (opened : view y = .open_ m t) : False := by
  apply PencilSpec.Spec.IoSession.poisoned_never_reopens init effect m s t
  rw [← poison, ← opened]
  exact step.elim ((refinement sound).simulate x y reach) (fun h => .inr (congrArg view h))

theorem mpi_committed_monotone {x y} (reach : (mpiProtocol n).Reachable x)
    (path : Relation.ReflTransGen (mpiProtocol n).next x y) {a b}
    (hx : contents (view x) = some a) (hy : contents (view y) = some b) :
    a.committed <+: b.committed :=
  PencilSpec.Spec.IoSession.mpi_committed_monotone _ (simulate_path mpi_effect reach path) hx hy

theorem hdf5_committed_monotone {opts x y} (reach : (hdf5Protocol n opts).Reachable x)
    (path : Relation.ReflTransGen (hdf5Protocol n opts).next x y) {a b}
    (hx : contents (view x) = some a) (hy : contents (view y) = some b) :
    a.root = b.root ∧ a.links <+: b.links :=
  PencilSpec.Spec.IoSession.hdf5_committed_monotone _ _ _ (simulate_path hdf5_effect reach path) hx hy

end PencilSpec.Algorithm.IoSession.Protocol
