import PencilSpec.Algorithm.IoSession.Protocol

/-! Mutated session rules. Each starts from a state the real model reaches and
changes only one exit, then shows that the specification rejects the result. -/
namespace PencilSpec.Algorithm.IoSession.Mutations

open PencilSpec.Spec.IoSession PencilSpec.Spec.Protocol
open PencilSpec.Algorithm.IoSession.Protocol PencilSpec.Algorithm.IoSession.Hdf5TreeWalk
open PencilSpec.Algorithm.IoSession.NamedScan

variable {n : ℕ}

/-! ## Reset failure after a read does not poison -/

def stored : Rec := ⟨7, 1, 0, 0⟩
def readable : MpiNamedStore := ⟨[("a", stored)], false, false⟩

theorem key_a : ValidKey PublicNamedKeyMax "a" := ⟨by decide, by decide, by decide⟩

theorem readable_initial : MpiOpen PublicMpiMaxRecords .read readable ∧
    Readable PublicMpiMaxRecords true readable "a" stored := by
  refine ⟨⟨by simp [readable], by simp [readable], ?_, by decide⟩, by decide, by simp [readable]⟩
  simp only [readable, List.mem_singleton, forall_eq]
  exact key_a

/-- `readExit` with the reset failure published as open instead of poisoned. -/
def readExitNoPoison (m : OpenMode) (s : MpiNamedStore) (key : String) (before value : ℕ)
    (primary reset free finalFailed : Bool) : MpiExit :=
  let op := Operation.data (MpiOp.read key before)
  if free then fatal
  else if reset then ⟨op, .data (.cleanupResetErr (some before)),
    .error (if primary then .primary else .cleanup), .open_ m s⟩
  else if primary || finalFailed then ⟨op, .data (.normalReadErr before), .error .primary, .open_ m s⟩
  else ⟨op, .data (.readOk value), .ok, .open_ m s⟩

theorem m_mpi_read_cleanup_no_poison [NeZero n] :
    let real := readExit .read readable "a" 0 stored.value false true false false
    let bad := readExitNoPoison .read readable "a" 0 stored.value false true false false
    MpiOpen PublicMpiMaxRecords .read readable ∧
      MpiCall n .read readable real ∧ real.phase = .poisoned readable ∧
      bad.out = real.out ∧
      ¬ MpiSessionStep PublicMpiMaxRecords bad.op bad.out (.open_ .read readable) bad.phase := by
  intro real bad
  refine ⟨readable_initial.1, ?_, rfl, rfl, ?_⟩
  · exact .read "a" 0 stored key_a readable_initial.2 (fun _ => .opened) false true false false
      (by simp [acquire]) (by simp [acquire])
  · intro h; cases h with | data h => cases h

/-! ## Clearing the poison bit after a failed flush -/

def groupPath : Path := ["g"]
def emptyTree : Hdf5Store := ⟨0, []⟩

theorem group_fresh : Fresh PublicHdf5PathLimits .create emptyTree ⟨groupPath, .group 1⟩ := by
  refine ⟨by decide, ?_, .inl rfl, by simp [emptyTree], by simp [emptyTree, Hdf5Store.ids, Node.id]⟩
  exact (validPathImpl_iff _).mp (by decide)

/-- `hdf5GroupExit` with the poison bit cleared after a failed flush. -/
def groupExitClearOnFlush (m : OpenMode) (s : Hdf5Store) (p : Path) (i : ObjId) (opened : Result Unit)
    (closeFailed flushFailed : Bool) : Hdf5Exit :=
  if closeFailed ∨ opened = .aborted then fatal
  else if opened = .err then
    ⟨.data (.createGroup p i), .data .postMutationErr, .error .primary, .poisoned s⟩
  else if flushFailed then ⟨.data (.createGroup p i), .data .postMutationErr,
    .error .primary, .open_ m (s.insert ⟨p, .group i⟩)⟩
  else ⟨.data (.createGroup p i), .data .inserted, .ok, .open_ m (s.insert ⟨p, .group i⟩)⟩

def flushFailed : Hdf5Exit := hdf5GroupExit .create emptyTree groupPath 1 (.ok ()) false true
def flushCleared : Hdf5Exit := groupExitClearOnFlush .create emptyTree groupPath 1 (.ok ()) false true

theorem m_hdf5_clear_poison_on_flush_err [NeZero n] (opts : PencilSpec.Spec.IoSession.Options) :
    Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits .create emptyTree ∧
      Hdf5Call n opts .create emptyTree flushFailed ∧ flushCleared.out = flushFailed.out ∧
      ¬ Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits opts flushCleared.op
        flushCleared.out (.open_ .create emptyTree) flushCleared.phase := by
  refine ⟨rfl, ?_, rfl, ?_⟩
  · have call := Hdf5Call.group (n := n) (opening := opts) groupPath 1 group_fresh
      (fun _ => .opened) false true
    simpa [acquire, flushFailed] using call
  · intro h; cases h with | data h => cases h

/-! ## Dropping an active session as if it were closed -/

theorem m_drop_implicit_close {D A S : Type} (effect : Effect D A S) (init : OpenMode → S → Prop)
    {m s} (start : init m s) :
    (system init effect).init (.open_ m s) ∧
      Step effect .drop .dropActive (.open_ m s) .aborted ∧
      ¬ ∃ out, Step effect .drop out (.open_ m s) (.closed s) := by
  refine ⟨⟨m, s, start, rfl⟩, .dropActive .live, ?_⟩
  rintro ⟨out, h⟩; cases h

/-! ## Tree walk without an identity set -/

def tickNoSeen [NeZero n] (lim : TreeLimits) (s : Cursor n) : Event n → Result (Cursor n)
  | .enter v => (enter lim { s with seen := fun _ => [] } v).bind fun t =>
      .ok { t with seen := fun r => v.ids r :: s.seen r }
  | e => tick lim s e

def walkNoSeen [NeZero n] (lim : TreeLimits) : Cursor n → List (Event n) → Result (Cursor n)
  | s, [] => .ok s
  | s, e :: es => match tickNoSeen lim s e with
    | .ok t => walkNoSeen lim t es
    | .err => unwind s
    | .aborted => .aborted

def inspectNoSeen [NeZero n] (lim : TreeLimits) (tree : Input n) : Result (Entries Path) :=
  (acquire tree.rootOpened).bind fun _ => Result.close
    (if tree.countsAgree ∧ 1 + tree.links.length ≤ lim.objects then
      (walkNoSeen lim (initial tree.root) (forest tree.links)).bind fun s => .ok s.entries
     else .err) tree.rootCloseFailed

/-- Two hard links to one group. -/
def aliased : Input 1 :=
  ⟨fun _ => 0, [.node ⟨["a"], fun _ => 1, .group, true, true, fun _ => .opened, 0, false⟩ [],
    .node ⟨["b"], fun _ => 1, .group, true, true, fun _ => .opened, 0, false⟩ []], false,
    fun _ => .opened, true⟩

theorem m_tree_walk_no_seen :
    inspectTree PublicHdf5TreeLimits aliased = .err ∧
      inspectNoSeen PublicHdf5TreeLimits aliased = .ok [] ∧
      ¬ InspectTree PublicHdf5PathLimits PublicHdf5TreeLimits (project aliased) := by
  refine ⟨by rfl, by rfl, ?_⟩
  intro h
  have := h.1
  simp [project, aliased, forest, dfs, eventLinks, linkOf, Hdf5Store.ids, Node.id] at this

/-! ## Accepting a tail after the record limit -/

def scanTailFirst (c : Container) : ℕ → ℕ → List IoFormat.Bytes → Except ScanStatus (List Record × ℕ)
  | 0, p, seen => if p < c.size then
      match inspect c seen p with
      | .stop => .ok ([], p)
      | _ => .error .recordLimit
    else .ok ([], p)
  | left + 1, p, seen =>
    if p < c.size then match inspect c seen p with
      | .stop => .ok ([], p)
      | .fail e => .error e
      | .advance r q => (scanTailFirst c left q (r.fields.name :: seen)).map (fun t => (r :: t.1, t.2))
    else .ok ([], p)

def oneField : Fields := ⟨[97], 7, 8, [1], []⟩

/-- One committed record followed by ten bytes, too short for a header. -/
def shortTail : Container where
  size := 155
  fits := by norm_num
  atOffset p := if p = 32 then ⟨oneField, true, 0, 24, 8, 113, true, true, true, true⟩
    else ⟨oneField, false, 0, 0, 0, 0, true, true, true, true⟩

theorem m_scan_tail_before_limit :
    scanRoot shortTail 1 = .error .recordLimit ∧
      scanTailFirst shortTail 1 32 [] = .ok ([⟨oneField, 129⟩], 145) ∧
      ¬ MpiOpen 1 .read ⟨[("a", stored)], decide (145 < shortTail.size), decide (145 < shortTail.size)⟩ := by
  refine ⟨by rfl, by rfl, ?_⟩
  intro h
  have := h.2.2.2
  simp [scanError, shortTail] at this

/-! ## Positive witnesses -/

/-- `scan()` resets its view without poisoning, and the next call may run. -/
theorem scan_reset_retries [NeZero n] (m : OpenMode) (s : MpiNamedStore) (op : MpiOp) :
    MpiCall n m s ⟨.data op, .data .preflightErr, .error .cleanup, .open_ m s⟩ :=
  .scanReset op

/-- A reset failure in `finish_operation()` after the mutation poisons. -/
theorem finish_reset_poisons (m s key r) :
    let f : Finish := ⟨false, true, false, true, true⟩
    (writeExit m s key r f .committed).phase = .poisoned (appendRecord s key r) ∧
      (writeExit m s key r f .committed).result = .error .commitUncertain := by
  simp [writeExit, Finish.poison, Finish.result, WriteImage.mpi]

/-- `NotFound` leaves the session open for a retry. -/
theorem read_not_found_retries [NeZero n] (m : OpenMode) (b : ℕ) :
    MpiCall n m readable ⟨.data (.read "b" b), .data (.normalReadErr b), .error .notFound, .open_ m readable⟩ :=
  .notFound "b" b (by decide)

end PencilSpec.Algorithm.IoSession.Mutations
