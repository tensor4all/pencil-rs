import PencilSpec.Impl.Io.NamedCollectionsProtocolRefinement

namespace PencilSpec.Impl.Io.ParallelSchemaRefinement

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.HeaderDecisions
open PencilSpec.Spec.Io.IoPersistence (Failure)
open PencilSpec.Impl.Io.NamedCollectionsProtocolRefinement
  (Hdf5SchemaAttr ParallelAttrInput ParallelAttrReadError parallelAttrRead parallelAttrLength
    attrPhase attrMetadataGate)

open PencilSpec.Impl.Io.IoDecisionsRefinement (acceptCommit_hdf5_final acceptOf)
open PencilSpec.Impl.SchemaKernel (commit_state)

variable {n : ℕ} [NeZero n]

/-- Failures from a reached call carry its attribute (and thus its read phase).
The absence query is a distinct operation when `ExtraRank` is zero. -/
inductive ReadError where
  | attr (a : Hdf5SchemaAttr) (error : ParallelAttrReadError)
  | absent (error : ParallelAttrReadError)
  | native (a : Hdf5SchemaAttr) (operation : String) (code : ℤ)
  | absentNative (code : ℤ)
  | allocation (a : Hdf5SchemaAttr) (requested : ℕ)
  | abort (a : Hdf5SchemaAttr)
  deriving DecidableEq

/-- `read_attr_phase`'s byte and value reserves precede `H5Aread`. The value reserve
is reached on a rank only when its byte reserve has succeeded. -/
structure AttrObservation (n : ℕ) where
  native : Fin n → ParallelAttrInput
  reserveValues : Fin n → ℕ → Bool
  /-- Failure of a reached `finish_attr_handles` slot, never an unacquired slot. -/
  closeFailed : Bool := false

structure SchemaObservation (n : ℕ) where
  attr : Hdf5SchemaAttr → AttrObservation n
  extraExists : Fin n → Except ℤ Bool

private def attrError (a : Hdf5SchemaAttr) (input : ParallelAttrInput)
    (expected : Option ℕ) (maxLen : ℕ) : ParallelAttrReadError → ReadError
  | .native => match input.existsQuery with
    | .error code => .native a "H5Aexists" code
    | .ok _ => match input.shape with
      | .error code => .native a "H5Sget_simple_extent_dims" code
      | .ok _ => .native a "H5Aread" input.readCode
  | .allocationFailed =>
    let len := (input.shape.toOption.bind fun shape =>
      (parallelAttrLength shape input.isScalar expected maxLen).toOption).getD 0
    .allocation a (len * 8)
  | e => .attr a e

/-- `read_agreed_attr_phase`: `finish_attr_handles` precedes byte agreement,
including on local/peer failure paths. -/
def readAttr (sem : MpiSemantics n) (r : Fin n) (obs : SchemaObservation n)
    (a : Hdf5SchemaAttr) (expected : Option ℕ) (maxLen : ℕ) : Except ReadError (List ℕ) := do
  let input := obs.attr a
  let read := parallelAttrRead sem (fun q => { input.native q with
    reserve := fun len => (input.native q).reserve len && input.reserveValues q len }) r expected maxLen
  if input.closeFailed then throw (.abort a)
  let words ← read.mapError (attrError a (input.native r) expected maxLen)
  if ∀ q, (words q).val = (words r).val then pure ((words r).val.map (·.val))
  else throw (.attr a .collectivePrecondition)

def scalar (sem : MpiSemantics n) (r : Fin n) (obs : SchemaObservation n)
    (a : Hdf5SchemaAttr) : Except ReadError ℕ :=
  (readAttr sem r obs a (some 1) 1).map (·.headD 0)

structure ShapeWords where
  extra : List ℕ
  global : List ℕ
  grid : List ℕ
  permutation : List ℕ
  deriving DecidableEq

/-- The rank/length checks occur in `readAttr`; this is the subsequent
`metadata_acceptance` decision for `ShapeRule::Elements`. -/
def ShapeWords.accepted (x : ShapeWords) (view : Requested) : Bool :=
  decide ((x.global ++ x.extra).prod < 2^64) &&
  decide (x.global ≠ [] ∧ x.global.prod < 2^64) &&
  decide (x.global = view.global ∧ x.extra = view.extra) &&
  decide (x.grid ≠ [] ∧ x.grid.length ≤ view.global.length ∧ 0 ∉ x.grid ∧ x.grid.prod < 2^64) &&
  IoFormat.isPermutationImpl view.global.length x.permutation

private def zeroExtra (sem : MpiSemantics n) (r : Fin n) (obs : SchemaObservation n) :
    Except ReadError (List ℕ) := do
  let result := obs.extraExists
  let queryError := match result r with
    | .error code => ReadError.absentNative code
    | .ok _ => .absent .collectivePrecondition
  (attrPhase sem r (fun q => (result q).isOk) .collectivePrecondition).mapError (fun _ => queryError)
  (attrMetadataGate sem r (fun q => result q == .ok false) .metadataMismatch).mapError .absent
  pure []

def finishShapes (sem : MpiSemantics n) (r : Fin n) (obs : SchemaObservation n)
    (rank extraRank : ℕ) : Except ReadError ShapeWords := do
  let extra ← if extraRank = 0 then zeroExtra sem r obs
    else readAttr sem r obs .extraShape (some extraRank) extraRank
  let global ← readAttr sem r obs .globalShape (some rank) rank
  let grid ← readAttr sem r obs .writerGrid none 1024
  let permutation ← readAttr sem r obs .writerPermutation (some rank) rank
  pure ⟨extra, global, grid, permutation⟩

def ReadError.shapeMismatch : ReadError → Bool
  | .attr _ .metadataMismatch | .absent .metadataMismatch => true
  | _ => false

private def mismatch : HeaderError := .failed .metadataMismatch

private abbrev scalarsMatch (a : Attributes) (view : Requested) : Bool :=
  a.version == 4 && a.rank == view.global.length && a.code == view.code && a.width == view.width &&
    a.extraRank == view.extra.length && decide (a.extraRank ≤ 1024)

private def justCheck {α : Type} : Except HeaderError α → Check
  | .ok _ => .ok ()
  | .error e => .error e

/-- `SchemaReadMode::Read`. A successful Rust schema read returns the four
vectors (`scalar` is `None`); an outer error has no Algorithm decision. The
scalar witness in the retired arm records only the reads reached in that arm. -/
def readSchemaMetadata (sem : MpiSemantics n) (r : Fin n) (obs : SchemaObservation n)
    (view : Requested) : Except ReadError (Attributes × Except HeaderError ShapeWords) := do
  let ver ← scalar sem r obs .version
  let commit ← scalar sem r obs .commit
  let rank ← scalar sem r obs .rank
  let code ← scalar sem r obs .typeCode
  if IoFormat.hdf5Retired ver code then
    pure (⟨ver, commit, rank, code, 0, 0, false⟩, .error (.unsupportedScalar code))
  else
    let width ← scalar sem r obs .width
    let extraRank ← scalar sem r obs .extraRank
    let a : Attributes := ⟨ver, commit, rank, code, width, extraRank, false⟩
    if !scalarsMatch a view then pure (a, .error mismatch)
    else match acceptCommit commit with
      | .error e => pure (a, .error e)
      | .ok () =>
        match finishShapes sem r obs view.global.length extraRank with
        | .error e => if e.shapeMismatch then pure (a, .error mismatch) else throw e
        | .ok x =>
          let passes := x.accepted view
          pure ({ a with shapesOk := passes }, if passes then .ok x else .error mismatch)

private theorem uniformGate (flags : Bool) (e : Option Failure) (r : Fin n) :
    IoFormat.metadataGateImpl .metadataMismatch (fun _ : Fin n => flags) (fun _ => e) r =
      if flags then none else some (e.getD .metadataMismatch) := by
  have h := IoFormat.metadataGateImpl_refines_spec Failure.metadataMismatch
    (fun _ : Fin n => flags) (fun _ => e)
  cases flags
  · exact h.2.2 (fun _ => rfl) r
  · exact h.1 (fun _ => rfl) r

private theorem algorithmDecision (a : Attributes) (view : Requested) (r : Fin n) :
    a.readParallel view r =
      if IoFormat.hdf5Retired a.version a.code then .error (.unsupportedScalar a.code)
      else if !scalarsMatch a view then .error mismatch
      else match acceptCommit a.commit with
        | .error e => .error e
        | .ok () => if a.shapesOk then .ok () else .error mismatch := by
  unfold Attributes.readParallel IoFormat.hdf5Retired scalarsMatch Attributes.matchesView require
  split <;> simp_all only [Bool.not_eq_true', Bool.false_eq_true,
    ↓reduceIte, Bind.bind, Except.bind]
  cases hm : (a.version == 4 && a.rank == view.global.length && a.code == view.code &&
    a.width == view.width && a.extraRank == view.extra.length && decide (a.extraRank ≤ 1024)) <;>
  cases hc : commitState a.commit <;> cases hs : a.shapesOk <;>
  simp [acceptCommit, uniformGate, mismatch, *]

/-- On a reached metadata decision the Rust result projects to the exact Algorithm
check; staged failures are returned unchanged by `readSchemaMetadata`. -/
private theorem readParallel_check (sem : MpiSemantics n) (r : Fin n) (obs : SchemaObservation n)
    (view : Requested) (a : Attributes) (output : Except HeaderError ShapeWords)
    (reached : readSchemaMetadata sem r obs view = .ok (a, output)) :
    justCheck output = Attributes.readParallel a view r := by
  unfold readSchemaMetadata at reached
  simp only [Bind.bind, Except.bind] at reached
  split at reached <;> try contradiction
  split at reached <;> try contradiction
  split at reached <;> try contradiction
  split at reached <;> try contradiction
  split at reached
  · rename_i ver commit rank code _ hret
    cases reached
    simp [algorithmDecision, hret, justCheck]
  · rename_i ver commit rank code _ hret
    split at reached <;> try contradiction
    split at reached <;> try contradiction
    split at reached
    · rename_i width extraRank _ _ hmatch
      cases reached
      simp [algorithmDecision, hret, hmatch, justCheck]
    · rename_i width extraRank _ _ hmatch
      split at reached
      · rename_i e hcommit
        cases reached
        simp [algorithmDecision, hret, hmatch, hcommit, justCheck]
      · rename_i hcommit
        split at reached
        · rename_i error _
          split at reached <;> try contradiction
          cases reached
          simp [algorithmDecision, hret, hmatch, hcommit, justCheck]
        · rename_i words _
          cases reached
          simp only [algorithmDecision, hret, hmatch, hcommit]
          cases h : words.accepted view <;> rfl

/-- The scalar reader reaches `commit_state` only after the first four reads,
retired-code rejection, and the width and extra-rank reads. -/
theorem readParallel_final (sem : MpiSemantics n) (r : Fin n) (obs : SchemaObservation n)
    (view : Requested) (a : Attributes) (output : Except HeaderError ShapeWords)
    (reached : readSchemaMetadata sem r obs view = .ok (a, output)) :
    justCheck output = Attributes.readParallel a view r ∧
    (IoFormat.hdf5Retired a.version a.code = false →
      ∀ commit : Std.U64, a.commit = commit.val →
        ∃ state, commit_state commit = .ok state ∧ acceptCommit a.commit = acceptOf state) := by
  refine ⟨readParallel_check sem r obs view a output reached, ?_⟩
  intro _ commit hcommit
  simpa [hcommit] using acceptCommit_hdf5_final commit

end PencilSpec.Impl.Io.ParallelSchemaRefinement
