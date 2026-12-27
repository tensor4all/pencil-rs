import PencilSpec.Algorithm.Io.IoSession.Protocol

/-! The contracts of one scan step, of the check before an append, and of a session's identity and
options (`named_mpi.rs`, `named_mpi/session.rs`, `hdf5_io/session.rs`). -/
namespace PencilSpec.Algorithm.Io.IoSession.ScanContracts

open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io.IoFormat (Bytes)
open PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk (Result)
open PencilSpec.Algorithm.Io.IoSession.NamedScan PencilSpec.Algorithm.Io.IoSession.Protocol

/-! ## One step of the scan -/

/-- The loop body of `scan_root` after the record limit: the accepted records, and the next offset
unless the loop breaks. -/
def scanStep (c : Container) (accepted : List Record) (p : ℕ) :
    Except ScanStatus (List Record × Option ℕ) :=
  match inspect c (accepted.map fun r => r.fields.name).reverse p with
  | .stop => .ok (accepted, none)
  | .fail e => .error e
  | .advance r q => .ok (accepted ++ [r], some q)

/-- The loop of `scan_root` with its vector of accepted records; `left` more fit in the limit. -/
def scanLoop (c : Container) : ℕ → List Record → ℕ → Except ScanStatus (List Record × ℕ)
  | 0, accepted, p => if p < c.size then .error .recordLimit else .ok (accepted, p)
  | left + 1, accepted, p =>
    if p < c.size then match scanStep c accepted p with
      | .error e => .error e
      | .ok (accepted, none) => .ok (accepted, p)
      | .ok (accepted, some q) => scanLoop c left accepted q
    else .ok (accepted, p)

/-- The loop with these steps is `scan`. -/
theorem scanLoop_eq_scan (c : Container) (left : ℕ) (accepted : List Record) (p : ℕ) :
    scanLoop c left accepted p = (scan c left p (accepted.map fun r => r.fields.name).reverse).map
      fun t => (accepted ++ t.1, t.2) := by
  induction left generalizing accepted p with
  | zero => unfold scanLoop scan; split_ifs <;> simp [Except.map]
  | succ left ih =>
    unfold scanLoop scan
    by_cases more : p < c.size
    swap
    · rw [ite_eq_right more, ite_eq_right more]; simp [Except.map]
    rw [ite_eq_left more, ite_eq_left more]
    unfold scanStep
    cases inspect c (accepted.map fun r => r.fields.name).reverse p with
    | stop => simp [Except.map]
    | fail => rfl
    | advance r q =>
      dsimp only
      rw [ih, List.map_append, List.reverse_append]
      simp only [List.map_cons, List.map_nil, List.reverse_cons, List.reverse_nil, List.nil_append,
        List.singleton_append]
      cases scan c left q (r.fields.name :: (accepted.map fun r => r.fields.name).reverse) with
      | error => rfl
      | ok t => simp [Except.map]

/-- What a caller sees of a step. Only an unsupported scalar is an outcome of `NamedScanContract`;
the other failures are native reads and allocations. -/
def visible : Except ScanStatus (List Record × Option ℕ) →
    Option (Except ScalarOutcome (List Record))
  | .ok (accepted, _) => some (.ok accepted)
  | .error (.unsupportedScalar _) => some (.error .unsupportedScalar)
  | .error _ => none

/-- Whether the record at `p` is well formed, new, and committed. -/
def recordValid (c : Container) (seen : List Bytes) (p : ℕ) : Bool :=
  let a := c.atOffset p
  namedCatalogRecordValid wordMax (decide (validHeader c.size p a)) (validName a.fields.name) seen
    a.fields.name a.fields.global a.fields.extra a.metadataLen a.payload a.fields.typ
    a.fields.width a.committed

/-- **`NamedScanContract`**, **`PublicScalarDecoder`** and `ScalarDecoderContract` for one step of
the scan whose reads succeed: it appends the record at `p`, stops at the tail, or fails. -/
theorem scanStep_contract (c : Container) (accepted : List Record) (p : ℕ)
    (reads : (c.atOffset p).headerRead = true ∧ (c.atOffset p).bodyRead = true ∧
      (c.atOffset p).markerRead = true) :
    ∃ outcome result, visible (scanStep c accepted p) = some result ∧
      PublicScalarDecoder .namedMpi (c.atOffset p).fields.typ (c.atOffset p).fields.width
        (recordValid c (accepted.map fun r => r.fields.name).reverse p) outcome ∧
      NamedScanContract accepted ((c.atOffset p).record p) outcome result := by
  obtain ⟨o, decision, _, contract⟩ := inspect_refines_namedCatalogRecordContract .namedMpiPath
    (.inl rfl) c (accepted.map fun r => r.fields.name).reverse p reads
  have advanced (r q) (h : inspect c (accepted.map fun r => r.fields.name).reverse p =
      .advance r q) : r = (c.atOffset p).record p := by
    unfold inspect at h
    dsimp only at h
    repeat' split at h
    all_goals first | (cases h; done) | (cases h; rfl)
  unfold scanStep
  unfold recordValid PublicScalarDecoder ScalarDecoderContract
  dsimp only
  unfold CatalogScalarContract at contract
  simp only [true_or, true_and, CatalogKind.format] at contract ⊢
  cases h : inspect c (accepted.map fun r => r.fields.name).reverse p with
  | stop =>
    rw [h] at decision; cases decision
    refine ⟨.stopAtTail, .ok accepted, rfl, ?_, rfl⟩
    split_ifs at contract ⊢ with bad
    · rfl
    · cases k : PublicScalarCodes .namedMpi (c.atOffset p).fields.typ
          (c.atOffset p).fields.width <;>
        rw [k] at contract <;> cases contract
  | fail e =>
    rw [h] at decision
    cases e with
    | unsupportedScalar code =>
      cases decision
      refine ⟨.unsupportedScalar, .error .unsupportedScalar, rfl, ?_, rfl⟩
      split_ifs at contract ⊢ with bad
      cases k : PublicScalarCodes .namedMpi (c.atOffset p).fields.typ
          (c.atOffset p).fields.width <;>
        rw [k] at contract <;> cases contract
    | _ => cases decision
  | advance r q =>
    rw [h] at decision; cases decision
    refine ⟨.decode, .ok (accepted ++ [r]), rfl, ?_, by rw [advanced r q h]; rfl⟩
    split_ifs at contract ⊢ with bad
    cases k : PublicScalarCodes .namedMpi (c.atOffset p).fields.typ (c.atOffset p).fields.width <;>
      rw [k] at contract <;> cases contract

/-- **`PublicHeaderDecision`** for a named record that is valid up to its marker and type. -/
theorem scanStep_headerDecision (c : Container) (accepted : List Record) (p : ℕ) (marker : Marker)
    (reads : (c.atOffset p).headerRead = true ∧ (c.atOffset p).bodyRead = true ∧
      (c.atOffset p).markerRead = true)
    (stored : (marker == .committed) = (c.atOffset p).committed)
    (sound : (c.atOffset p).committed = true →
      recordValid c (accepted.map fun r => r.fields.name).reverse p = true) :
    ∃ outcome result, visible (scanStep c accepted p) = some result ∧
      PublicHeaderDecision .namedMpi (c.atOffset p).fields.typ (c.atOffset p).fields.width marker
        outcome ∧ NamedScanContract accepted ((c.atOffset p).record p) outcome result := by
  obtain ⟨outcome, result, shown, decoder, step⟩ := scanStep_contract c accepted p reads
  refine ⟨outcome, result, shown, ?_, step⟩
  have valid : recordValid c (accepted.map fun r => r.fields.name).reverse p =
      (marker == .committed) := by
    rw [stored]
    cases h : (c.atOffset p).committed with
    | true => exact sound h
    | false => unfold recordValid namedCatalogRecordValid; simp [h]
  rw [valid] at decoder
  unfold PublicHeaderDecision
  cases marker <;> exact decoder

/-! ## The check before an append -/

/-- The errors of `check_append_target`. `what` is the field of `IoError::SizeLimit`. -/
inductive AppendError where
  | invalidTail | duplicateName
  | sizeLimit (what : String)
  deriving DecidableEq

/-- `ensure_complete_tail`. -/
def ensureCompleteTail (tail size : ℕ) : Option AppendError :=
  if tail = size then none else some .invalidTail

/-- `check_append_target`: the tail, the name, then the record count of a session. -/
def checkAppendTarget (records : List Record) (tail size : ℕ) (name : Bytes)
    (maxRecords : Option ℕ) : Option AppendError :=
  (ensureCompleteTail tail size).or <|
    if records.any fun r => r.fields.name == name then some .duplicateName
    else if maxRecords.any fun max => records.length == max then some (.sizeLimit "session records")
    else none

/-- `failure_status` for the record limit of a scan. -/
def scanLimitError : AppendError := .sizeLimit "catalog dataset count"

/-- The public error for a `ScanError`, with the text of `sizeLimitTag`. -/
def reported (e : ScanError) : AppendError :=
  match e.sizeLimitTag with
  | some what => .sizeLimit what
  | none => if e = .invalidTail then .invalidTail else .duplicateName

/-- **`ScanError.sizeLimitTag`**: the append check of a session returns the error that `appendError`
states, with the text of its tag, and a scan over the limit returns the other tag. -/
theorem checkAppendTarget_reported {c : Container} (i : Index c) (key : String) :
    checkAppendTarget i.records i.tail c.size key.toUTF8.data.toList (some PublicMpiMaxRecords) =
      (appendError PublicMpiMaxRecords true i.store key).map reported ∧
    scanLimitError = reported .catalogDatasetCount := by
  refine ⟨?_, rfl⟩
  have h := i.scanned
  have bounds := (scanRoot_terminates h).2
  unfold scanRoot at h
  split_ifs at h
  obtain ⟨_, _, _, _, atLimit⟩ := scanned (by omega) h
  have noTail : ¬ (i.records.length = PublicMpiMaxRecords ∧ i.tail < c.size) :=
    fun pair => (not_lt.mpr (atLimit pair.1)) pair.2
  have names : (i.records.any fun r => r.fields.name == key.toUTF8.data.toList) =
      decide (key ∈ i.store.committed.map Prod.fst) := by
    rw [Bool.eq_iff_iff, List.any_eq_true, decide_eq_true_eq]
    simp only [Index.store, List.map_map, List.mem_map, Function.comp_apply, recordView, beq_iff_eq]
    refine exists_congr fun r => and_congr_right fun mem => ?_
    rw [← i.utf8 r mem]
    refine ⟨fun h => ?_, fun h => by rw [h]⟩
    exact String.toByteArray_inj.mp (ByteArray.ext (Array.toList_inj.mp h))
  have len : i.store.committed.length = i.records.length := by simp [Index.store]
  unfold checkAppendTarget ensureCompleteTail appendError scanError
  rw [names, len]
  have fit := bounds.1
  by_cases tail : i.tail = c.size
  · have clean : (i.store.incompleteTail || i.store.trailingBytesAfterLimit) = false := by
      simp [Index.store, tail]
    simp only [tail, ite_true, Option.none_or, clean, Bool.and_false, Bool.or_false,
      not_lt.mpr fit, decide_false, Bool.false_eq_true, ite_false, Option.any_some]
    by_cases dup : key ∈ i.store.committed.map Prod.fst
    · simp [dup, reported, ScanError.sizeLimitTag]
    · by_cases full : i.records.length = PublicMpiMaxRecords <;>
        simp [dup, full, reported, ScanError.sizeLimitTag]
  · have short : i.tail < c.size := lt_of_le_of_ne bounds.2.2 tail
    have dirty : (i.store.incompleteTail || i.store.trailingBytesAfterLimit) = true := by
      simp [Index.store, short]
    have room : i.records.length ≠ PublicMpiMaxRecords := fun full => noTail ⟨full, short⟩
    simp [tail, dirty, not_lt.mpr fit, room, reported, ScanError.sizeLimitTag]

/-- **`CommitContract`** for `.strictNamedTail`: the last record of a container is valid up to its
marker. A record without the commit marker is a tail, which an append refuses. -/
theorem append_commitContract {c : Container} {k p : ℕ} {seen : List Bytes}
    (reach : Prefix c k p seen) (limit : ℕ) (room : k < limit) (marker : Marker)
    (stored : (marker == .committed) = (c.atOffset p).committed) (last : Record)
    (committed : (c.atOffset p).committed = true → inspect c seen p = .advance last c.size)
    (uncommitted : (c.atOffset p).committed = false → inspect c seen p = .stop ∧ p < c.size) :
    ∃ records tail, scanRoot c limit = .ok (records, tail) ∧
      CommitContract .strictNamedTail marker
        ((ensureCompleteTail tail c.size).map fun _ => Failure.invalidTail) := by
  obtain ⟨left, rfl⟩ := Nat.exists_eq_add_of_le room
  rw [Nat.succ_add]
  cases h : (c.atOffset p).committed with
  | true =>
    have step := committed h
    have more : p < c.size := by have := advance_valid step; omega
    obtain ⟨pre, ok⟩ := prefix_ok reach (left + 1) (rs := [last]) (q := c.size) (by
      rw [scan, ite_eq_left more, step]
      cases left <;> simp [scan, Except.map])
    refine ⟨_, _, ok, ?_⟩
    rw [h] at stored
    obtain rfl : marker = .committed := by simpa using stored
    simp [ensureCompleteTail, CommitContract]
  | false =>
    obtain ⟨step, more⟩ := uncommitted h
    obtain ⟨pre, ok⟩ := prefix_ok reach (left + 1) (rs := []) (q := p) (by
      rw [scan, ite_eq_left more, step])
    refine ⟨_, _, ok, ?_⟩
    rw [h] at stored
    unfold ensureCompleteTail
    rw [ite_eq_right more.ne]
    cases marker <;> first | rfl | cases stored

/-! ## Identity and options of a session -/

def openingError {S : Type} : Opening S → Option OpenError
  | .exhausted e => some e
  | _ => none

/-- **`IdentityCheck`**: an open fails with the backend's own error exactly when the counter gives
no identifier. -/
theorem open_identityCheck {S : Type} (backend : Backend) (counter : ℕ) (opts : Options)
    (m : OpenMode) (s : S) (native : Result Unit) :
    IdentityCheck backend (nextSessionId counter).isSome
      (openingError (openResult backend counter opts m s native)) := by
  unfold IdentityCheck openResult
  cases nextSessionId counter with
  | none => cases backend <;> rfl
  | some => cases native <;> rfl

/-- The fields of `MpiFileSession` that a call reads. `fixed` is `fixed_options`. -/
structure MpiSession where
  identity : ℕ
  options : Options
  fixed : Options
  phase : SessionPhase MpiNamedStore

/-- The fields of a session that `open_session` returns: two clones of the caller's options. -/
def MpiSession.opened (s : Session MpiNamedStore) : MpiSession :=
  ⟨s.identity, s.options, s.options, s.phase⟩

/-- One method call. The methods assign `resources`, `info` and `poisoned`, and no other field. The
phase stands for them: closed without resources, poisoned, or open. A fatal exit ends the process,
which is the phase `aborted`. -/
def MpiSession.call (s : MpiSession) (e : MpiExit) : MpiSession := { s with phase := e.phase }

/-- Sessions on `n` ranks: open with `opts`, then calls that the phase admits. -/
def mpiSessions (n : ℕ) [NeZero n] (opts : Options) :
    PencilSpec.Spec.Protocol.System MpiSession where
  init s := ∃ counter m, ∃ (f : Native n) (c : Container) (idx : Option (Index c)) (o : _),
    openResult .mpi counter opts m (mpiSetup m idx).1 (mpiNativeOpen f (mpiSetup m idx).2) = .ok o ∧
      s = .opened o
  next s t := ∃ e, Invoke (MpiCall n) s.phase e ∧ t = s.call e

/-- **`MpiOptions`**: every reachable session holds the options of its open. So the word
`options == fixed_options` that `begin` agrees is 1 on every rank. -/
theorem mpiSession_options (n : ℕ) [NeZero n] (opts : Options) {s : MpiSession}
    (reach : (mpiSessions n opts).Reachable s) :
    MpiOptions opts s.options ∧ s.fixed = opts ∧ decide (s.options = s.fixed) = true := by
  have inv := (mpiSessions n opts).invariant
    (I := fun s => s.options = opts ∧ s.fixed = opts) ?_ ?_ reach
  · exact ⟨inv.1, inv.2, decide_eq_true (inv.1.trans inv.2.symm)⟩
  · rintro _ ⟨counter, m, f, c, idx, o, opened, rfl⟩
    have valid := mpiSession_open_outcome_spec counter opts m f idx
    dsimp only at valid
    rw [opened] at valid
    exact ⟨valid.1, valid.1⟩
  · rintro s _ inv ⟨e, _, rfl⟩
    exact inv

end PencilSpec.Algorithm.Io.IoSession.ScanContracts
