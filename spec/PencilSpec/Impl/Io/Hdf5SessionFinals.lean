import PencilSpec.Impl.Io.Hdf5TreeWalkRefinement
import PencilSpec.Impl.Io.ParallelSchemaRefinement

namespace PencilSpec.Impl.Io.Hdf5SessionFinals

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Io.IoSession
open PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk
  (Visit Cursor Input Event Handle Leaf Kind ValidLeafMetadata validPathImpl parentPath missingFresh initial forest)
open PencilSpec.Spec.Io.IoSession
open PencilSpec.Impl.Io.Hdf5TreeWalkRefinement
open PencilSpec.Impl.Io.ParallelSchemaRefinement (ReadError)
open PencilSpec.Impl.Io.AgreementProtocolRefinement (phase_final)
open PencilSpec.Impl.MpiProtocolKernel (phase_word phase_passed)
open PencilSpec.Impl.Hdf5ControlKernel (tree_child_count_within_bound)

variable {n : ℕ} [NeZero n]

inductive Outcome (ε α : Type) where
  | ok (value : α)
  | err (cause : ε)
  | aborted
  deriving DecidableEq

def Outcome.project : Outcome ε α → Hdf5TreeWalk.Result α
  | .ok value => .ok value
  | .err _ => .err
  | .aborted => .aborted

def Outcome.bind (x : Outcome ε α) (next : α → Outcome ε β) : Outcome ε β :=
  match x with
  | .ok a => next a
  | .err e => .err e
  | .aborted => .aborted

def Outcome.close (x : Outcome ε α) (failed : Bool) : Outcome ε α :=
  match x with
  | .aborted => .aborted
  | x => if failed then .aborted else x

@[simp] theorem project_close (x : Outcome ε α) (failed : Bool) :
    (x.close failed).project = Hdf5TreeWalk.Result.close x.project failed := by
  cases x <;> cases failed <;> rfl

inductive WalkFailure where
  | closedSession
  | hardLinkKind
  | objectIdentity
  | linkCount
  | descriptor
  | objectBound
  | componentBound
  | utf8
  | pathBound
  | aggregateBound
  | groupKind
  | aliasOrCycle
  | rootOpen
  | groupOpen
  | datasetOpen
  | leafAttribute (error : ReadError)
  | leafPhase (phase : String)
  | provenanceAllocation
  | metadataBound
  | catalogAllocation
  | unbalanced
  deriving DecidableEq

private def allOk (flags : Fin n → Bool) : Bool := decide (∀ r, flags r = true)

/-- `read_group_link_count`: H5Gget_info, session descriptor agreement over the
native u64, then the object bound. No early `usize` conversion. -/
def groupCount (lim : TreeLimits) (seen : ℕ) (counts : Fin n → Option Std.U64) :
    Except WalkFailure ℕ :=
  if ∀ r, (counts r).isSome then
    if ∀ r, counts r = counts 0 then
      let count := ((counts 0).getD 0#u64).val
      if seen ≤ lim.objects ∧ count ≤ lim.objects - seen then .ok count else .error .objectBound
    else .error .descriptor
  else .error .linkCount

/-- The reached native count and descriptor agreement, before the object bound. -/
def countAgreed (counts : Fin n → Option Std.U64) : Bool :=
  decide ((∀ r, (counts r).isSome) ∧ (∀ r, counts r = counts 0))

private theorem groupCount_ok_iff (lim : TreeLimits) (seen : ℕ) (counts : Fin n → Option Std.U64) :
    (groupCount lim seen counts).isOk =
      (countAgreed counts && decide (seen ≤ lim.objects ∧
        ((counts 0).getD 0#u64).val ≤ lim.objects - seen)) := by
  by_cases hq : ∀ r, (counts r).isSome <;>
    by_cases hd : ∀ r, counts r = counts 0 <;>
    by_cases hb : seen ≤ lim.objects ∧ ((counts 0).getD 0#u64).val ≤ lim.objects - seen <;>
    simp only [groupCount, countAgreed, hq, hd, hb, Except.isOk, Except.toBool,
      ↓reduceIte, and_false, and_true, decide_true, decide_false, Bool.false_and] <;> simp
  all_goals cases (counts 0).isSome <;> simp

/-- `close_group` after a returning recursive call. Dataset cleanup uses the
same collective decision after running the acquired slots in their native order. -/
def closeFailed (closeOk : Fin n → Bool) : Bool := !allOk closeOk

/-- The visit's path and object identity come from the reached link queries.
`prelude` keeps the first returning native/descriptor/UTF-8/identity error;
`groupCount` and `catalogReserve` are read only in their own entered branch. -/
structure EnterObservation (n : ℕ) where
  visit : Visit n
  prelude : Except WalkFailure Unit := .ok ()
  groupCounts : Fin n → Option Std.U64 := fun _ => some 0#u64
  closeOk : Fin n → Bool := fun _ => true
  catalogReserve : Fin n → Bool := fun _ => true
  leafError : WalkFailure := .leafPhase "session catalog scalar metadata"

def EnterObservation.link (obs : EnterObservation n) : Visit n :=
  let v := obs.visit
  { v with
    agreed := v.agreed && obs.prelude.isOk
    countAgreed := countAgreed obs.groupCounts
    childCount := match v.kind with
      | .group => ((obs.groupCounts 0).getD 0#u64).val
      | _ => 0
    closeFailed := closeFailed obs.closeOk }

private def acquire (opened : Fin n → Handle) (cause : WalkFailure) : Outcome WalkFailure Unit :=
  if ∀ r, opened r = .opened then .ok ()
  else if ∀ r, opened r = .failed then .err cause else .aborted

omit [NeZero n] in
private theorem acquire_eq (opened : Fin n → Handle) (cause : WalkFailure) :
    (acquire opened cause).project = Hdf5TreeWalk.acquire opened := by
  unfold acquire Hdf5TreeWalk.acquire
  split <;> try rfl
  split <;> rfl

private def leafResult (leaf : Leaf) (error : WalkFailure) : Outcome WalkFailure Rec :=
  if leaf.attrCloseFailed || leaf.typeCloseFailed || leaf.spaceCloseFailed || leaf.freeMemoryFailed ||
      leaf.compoundCloseFailed then .aborted
  else if !leaf.attributesOk then .err error
  else if ValidLeafMetadata leaf.metadata then .ok leaf.metadata.record else .err error

private theorem leafResult_eq (leaf : Leaf) (error : WalkFailure) :
    (leafResult leaf error).project = Hdf5TreeWalk.readLeafMetadata leaf := by
  unfold leafResult Hdf5TreeWalk.readLeafMetadata
  split <;> try rfl
  cases leaf.attributesOk <;> by_cases h : ValidLeafMetadata leaf.metadata <;>
    simp [h, Outcome.project]

/-- Branch result before `out.try_reserve(1)`. In the dataset branch cleanup
can abort even if the leaf read and the subsequent budget check would succeed. -/
def visitBeforeReserve (lim : TreeLimits) (s : Cursor n) (obs : EnterObservation n) :
    Outcome WalkFailure (Cursor n) :=
  let v := obs.link
  let paths := s.used + (String.intercalate "/" v.path).utf8ByteSize
  let next := { s with seen := fun r => v.ids r :: s.seen r, used := paths }
  match obs.prelude with
  | .error e => .err e
  | .ok () =>
    if !v.agreed then .err .descriptor
    else if !validPathImpl v.path || v.path.dropLast != parentPath s then .err .pathBound
    else if paths > lim.bytes then .err .aggregateBound
    else if !v.hard then .err .hardLinkKind
    else if missingFresh s v ∨ lim.objects ≤ (s.seen 0).length then .err .aliasOrCycle
    else match v.kind with
      | .other => .err .hardLinkKind
      | .group => (acquire v.opened .groupOpen).bind fun () =>
          match groupCount lim ((s.seen 0).length + 1) obs.groupCounts with
          | .error e => (Outcome.err e).close v.closeFailed
          | .ok _ => .ok { next with stack := (v.path, v.closeFailed) :: s.stack }
      | .dataset leaf => (acquire v.opened .datasetOpen).bind fun () =>
          ((leafResult leaf obs.leafError).bind fun info =>
            let bytes := paths + (info.spatialRank + info.extraRank) * 8 + info.provenanceBytes
            if bytes ≤ lim.bytes then .ok { next with
              used := bytes
              entries := s.entries ++ [(v.path, info.metadata)]
              stack := (v.path, false) :: s.stack }
            else .err .metadataBound).close v.closeFailed

/-- A successful dataset visit alone reaches the fallible growth of `out`. -/
def reserveReached (lim : TreeLimits) (s : Cursor n) (obs : EnterObservation n) : Bool :=
  match obs.visit.kind, visitBeforeReserve lim s obs with
  | .dataset _, .ok _ => true
  | _, _ => false

def enterImpl (lim : TreeLimits) (s : Cursor n) (obs : EnterObservation n) :
    Outcome WalkFailure (Cursor n) :=
  if reserveReached lim s obs && !allOk obs.catalogReserve then .err .catalogAllocation
  else visitBeforeReserve lim s obs

private theorem beforeReserve_eq (lim : TreeLimits) (s : Cursor n) (obs : EnterObservation n) :
    (visitBeforeReserve lim s obs).project = Hdf5TreeWalk.enter lim s obs.link := by
  unfold visitBeforeReserve Hdf5TreeWalk.enter
  cases hpre : obs.prelude with
  | error e => simp [EnterObservation.link, hpre, Except.isOk, Except.toBool, Outcome.project]
  | ok result =>
    cases result
    generalize hv : obs.link = v
    by_cases hagree : v.agreed = true
    · by_cases hhard : v.hard = true
      · cases hp : !validPathImpl v.path || v.path.dropLast != parentPath s
        · by_cases hb : s.used + ("/".intercalate v.path).utf8ByteSize > lim.bytes
          · simp [hagree, hhard, hp, hb, Outcome.project]
          · by_cases hi : missingFresh s v ∨ lim.objects ≤ (s.seen 0).length
            · simp [hagree, hhard, hp, hb, hi, Outcome.project]
            · simp only [hagree, hhard, Bool.not_true, Bool.false_eq_true, Bool.false_or, hp,
                hb, false_or, hi, ↓reduceIte]
              cases hk : v.kind with
              | other => rfl
              | group =>
                have hc : v.countAgreed = countAgreed obs.groupCounts := by rw [← hv]; rfl
                have hnum : v.childCount = ((obs.groupCounts 0).getD 0#u64).val := by
                  have kind : obs.visit.kind = .group := (congrArg Visit.kind hv).trans hk
                  simp [← hv, EnterObservation.link, kind]
                have hcap : (s.seen 0).length + 1 ≤ lim.objects := by omega
                rw [← acquire_eq v.opened .groupOpen]
                cases ha : acquire v.opened .groupOpen <;>
                  simp only [Outcome.bind, Outcome.project, Hdf5TreeWalk.Result.bind]
                rename_i acquired
                cases acquired
                have h : (groupCount lim ((s.seen 0).length + 1) obs.groupCounts).isOk =
                    (v.countAgreed && decide (v.childCount ≤ lim.objects - ((s.seen 0).length + 1))) := by
                  simpa [← hc, ← hnum, hcap] using
                    groupCount_ok_iff lim ((s.seen 0).length + 1) obs.groupCounts
                simp only [List.length_cons]
                cases hg : groupCount lim ((s.seen 0).length + 1) obs.groupCounts with
                | error e =>
                  have hn : ¬ (v.countAgreed ∧ v.childCount ≤ lim.objects - ((s.seen 0).length + 1)) := by
                    simpa [hg, Except.isOk, Except.toBool, Bool.and_eq_true] using h.symm
                  rw [ite_eq_right hn]
                  exact project_close (.err e) v.closeFailed
                | ok count =>
                  have hy : v.countAgreed ∧ v.childCount ≤ lim.objects - ((s.seen 0).length + 1) := by
                    simpa [hg, Except.isOk, Except.toBool, Bool.and_eq_true] using h.symm
                  rw [ite_eq_left hy]
              | dataset l =>
                have hcount : v.childCount = 0 := by
                  have : obs.visit.kind = .dataset l := by rw [← hk, ← hv]; rfl
                  simp [← hv, EnterObservation.link, this]
                rw [← acquire_eq v.opened .datasetOpen]
                cases ha : acquire v.opened .datasetOpen <;>
                  simp only [Outcome.bind, Outcome.project, Hdf5TreeWalk.Result.bind]
                rename_i acquired
                cases acquired
                rw [← leafResult_eq l obs.leafError]
                cases leafResult l obs.leafError with
                | aborted => rfl
                | err e => exact project_close (.err e) v.closeFailed
                | ok info =>
                  simp only [Outcome.project, hcount, and_true]
                  cases v.closeFailed <;>
                    by_cases hb : s.used + ("/".intercalate v.path).utf8ByteSize +
                        (info.spatialRank + info.extraRank) * 8 + info.provenanceBytes ≤ lim.bytes <;>
                    simp [hb, Outcome.close, Hdf5TreeWalk.Result.close]
        · simp [hagree, hhard, hp, Outcome.project]
      · simp [hagree, hhard, Outcome.project]
        split_ifs <;> rfl
    · simp [hagree, Outcome.project]

/-- When it is reached, the reservation returns the same non-aborting
`CollectivePrecondition` to every rank. No budget error or failed close reaches it. -/
theorem enter_final (sem : MpiSemantics n) (r : Fin n) (lim : TreeLimits) (s : Cursor n)
    (obs : EnterObservation n) :
    (reserveReached lim s obs = true → ∃ w : Fin n → Std.I32,
      (∀ q, phase_word (obs.catalogReserve q) = .ok (w q)) ∧
      ∀ red : Std.I32,
        [red.val] = sem.allreduceMin (fun q => [(w q).val]) r →
        ∃ pass : Bool, phase_passed red = .ok pass ∧
          (pass = false → enterImpl lim s obs = .err .catalogAllocation)) ∧
    ((reserveReached lim s obs = true → ∀ q, obs.catalogReserve q = true) →
      (enterImpl lim s obs).project = Hdf5TreeWalk.enter lim s obs.link) := by
  constructor
  · intro reached
    obtain ⟨word, hw, hp⟩ := phase_final sem obs.catalogReserve r
    refine ⟨word, hw, fun red hr => ⟨_, hp red hr, fun hfalse => ?_⟩⟩
    have no : ¬ ∀ q, obs.catalogReserve q = true := by
      intro yes
      have pass : PencilSpec.Algorithm.Io.Agreement.phase obs.catalogReserve = true := by
        unfold PencilSpec.Algorithm.Io.Agreement.phase
        rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff]
        exact fun q _ => yes q
      rw [pass] at hfalse
      contradiction
    simp [enterImpl, reached, allOk, no]
  · intro alloc
    unfold enterImpl
    split
    · rename_i h
      have yes := alloc (Bool.and_eq_true_iff.mp h).1
      simp [allOk, yes] at h
    · exact beforeReserve_eq lim s obs

inductive NativeEvent (n : ℕ) where
  | enter (obs : EnterObservation n)
  | leave

def NativeEvent.project : NativeEvent n → Event n
  | .enter obs => .enter obs.link
  | .leave => .leave

def NativeEvent.allocation (lim : TreeLimits) (s : Cursor n) : NativeEvent n → Prop
  | .leave => True
  | .enter obs => reserveReached lim s obs = true → ∀ q, obs.catalogReserve q = true

def tickImpl (lim : TreeLimits) (s : Cursor n) : NativeEvent n → Outcome WalkFailure (Cursor n)
  | .enter obs => enterImpl lim s obs
  | .leave => match s.stack with
    | [] => .err .unbalanced
    | (_, failed) :: rest => (Outcome.ok { s with stack := rest }).close failed

theorem tick_final (sem : MpiSemantics n) (r : Fin n) (lim : TreeLimits) (s : Cursor n)
    (e : NativeEvent n) (allocation : e.allocation lim s) :
    (tickImpl lim s e).project = Hdf5TreeWalk.tick lim s e.project ∧
    (∀ obs, e = .enter obs → reserveReached lim s obs = true →
      ∃ w : Fin n → Std.I32,
        (∀ q, phase_word (obs.catalogReserve q) = .ok (w q)) ∧
        ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun q => [(w q).val]) r →
          ∃ pass : Bool, phase_passed red = .ok pass ∧
            (pass = false → tickImpl lim s e = .err .catalogAllocation)) := by
  refine ⟨?_, ?_⟩
  swap
  · intro obs h reached
    subst e
    exact (enter_final sem r lim s obs).1 reached
  cases e with
  | enter obs => exact (enter_final sem r lim s obs).2 allocation
  | leave =>
    cases h : s.stack with
    | nil => simp [tickImpl, Hdf5TreeWalk.tick, NativeEvent.project, h, Outcome.project]
    | cons top rest =>
      rcases top with ⟨path, failed⟩
      cases failed <;>
        simp [tickImpl, Hdf5TreeWalk.tick, NativeEvent.project, h, Outcome.close,
          Hdf5TreeWalk.Result.close, Outcome.project]

private def unwindImpl (cause : WalkFailure) : List (Path × Bool) → Outcome WalkFailure α
  | [] => .err cause
  | (_, failed) :: rest => if failed then .aborted else unwindImpl cause rest

omit [NeZero n] in
private theorem unwindProjection (s : Cursor n) (cause : WalkFailure) :
    (unwindImpl (α := Cursor n) cause s.stack).project = Hdf5TreeWalk.unwind s := by
  unfold Hdf5TreeWalk.unwind
  induction s.stack with
  | nil => rfl
  | cons top rest ih =>
    rcases top with ⟨path, failed⟩
    cases failed
    · exact ih
    · simp [unwindImpl, Hdf5TreeWalk.Result.close, Outcome.project]

def walkLoop (lim : TreeLimits) : Cursor n → List (NativeEvent n) → Outcome WalkFailure (Cursor n)
  | s, [] => .ok s
  | s, e :: rest => match tickImpl lim s e with
    | .err cause => unwindImpl cause s.stack
    | .aborted => .aborted
    | .ok t => walkLoop lim t rest

/-- Allocation is required only at reached events that pass the prefix before
reservation. In particular no assumption is imposed on an unvisited suffix. -/
def ReachedAllocations (lim : TreeLimits) : Cursor n → List (NativeEvent n) → Prop
  | _, [] => True
  | s, e :: rest => e.allocation lim s ∧
      ∀ t, tickImpl lim s e = .ok t → ReachedAllocations lim t rest

theorem walkLoop_eq (sem : MpiSemantics n) (r : Fin n) (lim : TreeLimits) (s : Cursor n)
    (es : List (NativeEvent n)) (allocation : ReachedAllocations lim s es) :
    (walkLoop lim s es).project = Hdf5TreeWalk.walkDfs lim s (es.map NativeEvent.project) := by
  induction es generalizing s with
  | nil => rfl
  | cons e rest ih =>
    have step := (tick_final sem r lim s e allocation.1).1
    simp only [List.map_cons, walkLoop, Hdf5TreeWalk.walkDfs, ← step]
    cases ht : tickImpl lim s e with
    | err cause => exact unwindProjection s cause
    | aborted => rfl
    | ok t => exact ih t (allocation.2 t ht)

/-- At the initial group the count gate is outside the event loop. Child group
count failures are already observed in `enterImpl` before a frame is pushed. -/
def walkImpl (lim : TreeLimits) (s : Cursor n) (counts : Fin n → Option Std.U64)
    (events : ℕ → List (NativeEvent n)) : Outcome WalkFailure (Cursor n) :=
  match groupCount lim (s.seen 0).length counts with
  | .error e => .err e
  | .ok count => walkLoop lim s (events count)

private theorem groupCount_kernel (lim : TreeLimits) (counts : Fin n → Option Std.U64)
    (seen max : Std.Usize) (maxValue : max.val = lim.objects)
    (c : Std.U64) (agree : ∀ q, counts q = some c) :
    tree_child_count_within_bound c seen max = .ok (groupCount lim seen.val counts).isOk := by
  rw [tree_child_count_within_bound_spec, maxValue]
  by_cases bound : seen.val ≤ lim.objects ∧ c.val ≤ lim.objects - seen.val <;>
    simp [groupCount, agree, bound, Except.isOk, Except.toBool]

theorem walkDfs_final (sem : MpiSemantics n) (r : Fin n) (lim : TreeLimits) (s : Cursor n)
    (counts : Fin n → Option Std.U64) (events : ℕ → List (NativeEvent n)) :
    (∀ e, groupCount lim (s.seen 0).length counts = .error e → walkImpl lim s counts events = .err e) ∧
    (∀ count, groupCount lim (s.seen 0).length counts = .ok count →
      ReachedAllocations lim s (events count) →
        (walkImpl lim s counts events).project =
          Hdf5TreeWalk.walkDfs lim s ((events count).map NativeEvent.project)) ∧
    (∀ seen max : Std.Usize, seen.val = (s.seen 0).length → max.val = lim.objects →
      ∀ c : Std.U64, (∀ q, counts q = some c) →
        tree_child_count_within_bound c seen max =
          .ok (groupCount lim (s.seen 0).length counts).isOk) := by
  refine ⟨?_, ?_, ?_⟩
  · intro e h; simp [walkImpl, h]
  · intro count h alloc
    simp only [walkImpl, h]
    exact walkLoop_eq sem r lim s (events count) alloc
  · intro seen max hs hm c agree
    rw [← hs]
    exact groupCount_kernel lim counts seen max hm c agree

structure InspectObservation (n : ℕ) where
  rootCheck : Except WalkFailure Unit
  opened : Fin n → Handle
  rootIdentity : Except WalkFailure (Fin n → ObjId)
  counts : Fin n → Option Std.U64
  closeOk : Fin n → Bool
  events : ℕ → List (NativeEvent n)

def inspectImpl (lim : TreeLimits) (obs : InspectObservation n) : Outcome WalkFailure (Entries Path) :=
  match obs.rootCheck with
  | .error e => .err e
  | .ok () => (acquire obs.opened .rootOpen).bind fun () =>
    (match obs.rootIdentity with
    | .error e => Outcome.err e
    | .ok ids => (walkImpl lim (initial ids) obs.counts obs.events).bind fun t => .ok t.entries).close
      (closeFailed obs.closeOk)

/-- The authorized outer root checks return their original error. Once root
identity is available, enumeration binds the Algorithm forest to the same
count and the same sequence of visits, not a list of equal length. -/
theorem inspectTree_final (sem : MpiSemantics n) (r : Fin n) (lim : TreeLimits)
    (obs : InspectObservation n) (tree : Input n)
    (opened : tree.rootOpened = obs.opened) (close : tree.rootCloseFailed = closeFailed obs.closeOk)
    (root : obs.rootIdentity = .ok tree.root) (checked : obs.rootCheck = .ok ())
    (countsAgree : tree.countsAgree = countAgreed obs.counts)
    (enumerated : tree.countsAgree = true → ((obs.counts 0).getD 0#u64).val = tree.links.length)
    (ordered : ∀ c, groupCount lim 1 obs.counts = .ok c →
      (obs.events c).map NativeEvent.project = forest tree.links)
    (allocation : ∀ c, groupCount lim 1 obs.counts = .ok c →
      ReachedAllocations lim (initial tree.root) (obs.events c)) :
    (inspectImpl lim obs).project = Hdf5TreeWalk.inspectTree lim tree ∧
    (∀ max : Std.Usize, max.val = lim.objects → ∀ c : Std.U64, (∀ q, obs.counts q = some c) →
      tree_child_count_within_bound c 1#usize max =
        .ok (decide (tree.countsAgree ∧ 1 + tree.links.length ≤ lim.objects))) := by
  have count : (groupCount lim 1 obs.counts).isOk =
      decide (tree.countsAgree ∧ 1 + tree.links.length ≤ lim.objects) := by
    rw [groupCount_ok_iff, ← countsAgree]
    cases agrees : tree.countsAgree
    · simp
    · simp [enumerated agrees]
      rw [Bool.eq_iff_iff]
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      omega
  refine ⟨?_, ?_⟩
  swap
  · intro max hm c agree
    rw [← count]
    exact groupCount_kernel lim obs.counts 1#usize max hm c agree
  unfold inspectImpl Hdf5TreeWalk.inspectTree
  rw [checked, opened, close, root, ← acquire_eq obs.opened .rootOpen]
  cases h : acquire obs.opened .rootOpen
  case err => rfl
  case aborted => rfl
  rename_i acquired
  cases acquired
  simp only [Outcome.bind, Hdf5TreeWalk.Result.bind, project_close]
  cases hc : groupCount lim 1 obs.counts with
  | error e =>
    rw [hc] at count
    have hbad : ¬ (tree.countsAgree ∧ 1 + tree.links.length ≤ lim.objects) :=
      of_decide_eq_false count.symm
    simp [walkImpl, initial, hc, hbad, Outcome.project]
  | ok c =>
    rw [hc] at count
    have hgood : tree.countsAgree ∧ 1 + tree.links.length ≤ lim.objects :=
      of_decide_eq_true count.symm
    have hwalk := (walkDfs_final sem r lim (initial tree.root) obs.counts obs.events).2.1 c hc
      (allocation c hc)
    rw [ordered c hc] at hwalk
    rw [ite_eq_left hgood, ← hwalk]
    cases walkImpl lim (initial tree.root) obs.counts obs.events <;> rfl

end PencilSpec.Impl.Io.Hdf5SessionFinals
