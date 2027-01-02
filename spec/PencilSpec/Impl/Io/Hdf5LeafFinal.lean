import PencilSpec.Impl.Io.Hdf5TreeWalkRefinement
import PencilSpec.Impl.Io.ParallelSchemaRefinement

namespace PencilSpec.Impl.Io.Hdf5LeafFinal

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk (Metadata Leaf ValidLeafMetadata readLeafMetadata)
open PencilSpec.Impl.Io.Hdf5TreeWalkRefinement (LeafCatalogKind)
open PencilSpec.Impl.MpiProtocolKernel (phase_word phase_passed)
open PencilSpec.Impl.Io.AgreementProtocolRefinement (phase_final)
open PencilSpec.Impl.Io.ParallelSchemaRefinement (SchemaObservation ReadError scalar readAttr)
open PencilSpec.Impl.Io.NamedCollectionsProtocolRefinement
  (OriginalNameInput OriginalNameReadError parallelOriginalNameRead)

variable {n : ℕ} [NeZero n]

inductive LeafFailure where
  | attr (error : ReadError)
  | unsupportedScalar (code : ℕ)
  | phase (phase : String)
  | descriptor
  | native (operation : String) (code : ℤ)
  | originalName (error : OriginalNameReadError)
  | allocationFailed (requested : ℕ)
  | sizeLimit
  | aborted
  deriving DecidableEq

inductive NameInput (n : ℕ) where
  | none
  | path (value : String)
  | hexLink (link : List UInt8) (reserve : Fin n → Bool) (native : Fin n → OriginalNameInput)

structure DatasetInfo where
  datasetName : Option String
  scalarCode : ℕ
  global : List ℕ
  extra : List ℕ
  provenance : List UInt8
  deriving DecidableEq

/-- Native observations are separate from schema words. The provenance reserve
is reached only after the native checks and the optional name have succeeded. -/
structure CatalogInput (n : ℕ) where
  mode : LeafCatalogKind
  schema : SchemaObservation n
  value : ℕ
  nativeShapeFits : Fin n → Bool
  spaceOpen : Fin n → Bool
  nativeShape : Fin n → Except ℤ (List ℕ)
  typeOpen : Fin n → Bool
  typeMatches : Fin n → Option Bool
  compoundCleanupFailed : Fin n → Bool
  catalogName : NameInput n
  provenanceReserve : Fin n → Bool

def agreed (flags : Fin n → Bool) (error : LeafFailure) : Except LeafFailure Unit :=
  if ∀ r, flags r = true then .ok () else .error error

def uniform [DecidableEq α] (xs : Fin n → α) (r : Fin n) (error : LeafFailure) : Except LeafFailure Unit :=
  agreed (fun q => decide (xs q = xs r)) error

private def nibble (b : UInt8) : Option ℕ :=
  if 48 ≤ b.toNat ∧ b.toNat ≤ 57 then some (b.toNat - 48)
  else if 97 ≤ b.toNat ∧ b.toNat ≤ 102 then some (b.toNat - 97 + 10)
  else none

private def decode : List UInt8 → Option (List UInt8)
  | [] => some []
  | [_] => none
  | hi :: lo :: rest => do
    let hi ← nibble hi
    let lo ← nibble lo
    let rest ← decode rest
    pure (UInt8.ofNat (hi * 16 + lo) :: rest)

def leafName (sem : MpiSemantics n) (r : Fin n) : NameInput n → Except LeafFailure (Option String)
  | .none => .ok none
  | .path path => .ok (some path)
  | .hexLink link reserve native => do
    agreed (fun _ : Fin n => !link.isEmpty && decide (link.length ≤ 2048 ∧ link.length % 2 = 0) &&
      link.all (fun b => (nibble b).isSome)) (.phase "HDF5 catalog named link")
    agreed reserve (if reserve r then .phase "HDF5 catalog name allocation" else .allocationFailed (link.length / 2))
    let decoded ← (decode link).elim (.error (.phase "HDF5 catalog named link")) Except.ok
    let original ← (parallelOriginalNameRead sem native r).mapError .originalName
    uniform original r .descriptor
    let bytes := (original r).map (fun u => UInt8.ofNat u.val)
    agreed (fun _ : Fin n => decide (bytes = decoded ∧ bytes ≠ [] ∧ bytes.length ≤ 1024 ∧ 0 ∉ bytes))
      (.phase "HDF5 catalog original name")
    (String.fromUTF8? ⟨decoded.toArray⟩).elim (.error (.phase "HDF5 catalog original name"))
      (fun s => .ok (some s))

private def phase (mode : LeafCatalogKind) (parallel session : String) : LeafFailure :=
  .phase (if mode = .parallel then parallel else session)

def extraAbsent (obs : CatalogInput n) (r : Fin n) : Except LeafFailure (List ℕ) := do
  let observed := obs.schema.extraExists
  agreed (fun q => (observed q).isOk) (.attr (.absent (if (observed r).isOk then .collectivePrecondition else .native)))
  uniform observed r (phase obs.mode "HDF5 catalog extra shape" "session extra metadata")
  agreed (fun q => observed q == .ok false)
    (phase obs.mode "HDF5 catalog extra shape" "session absent extra shape")
  pure []

def readCatalogSchema (sem : MpiSemantics n) (r : Fin n) (obs : CatalogInput n) :
    Except LeafFailure { m : Metadata // ValidLeafMetadata m } := do
  let word := fun a => (scalar sem r obs.schema a).mapError LeafFailure.attr
  let ver ← word .version
  let commit ← word .commit
  let rank ← word .rank
  let code ← word .typeCode
  let width ← word .width
  let er ← word .extraRank
  let status := IoFormat.scalarStatusImpl .parallelHdf5 code width
  if status = .retired ∧ ver = 4 then throw (.unsupportedScalar code)
  if obs.mode = .parallel then
    agreed (fun _ : Fin n => decide (status = .supported)) (.phase "HDF5 catalog scalar type")
    agreed (fun _ : Fin n => decide (rank ≤ Usize.max ∧ er ≤ Usize.max)) (.phase "HDF5 catalog rank conversion")
  let committed := decide (commit = 0x434f4d4d49545445)
  agreed (fun _ : Fin n => decide (ver = 4 ∧ committed ∧ 0 < rank ∧ rank + er ≤ 1024 ∧ status = .supported))
    (phase obs.mode "HDF5 catalog metadata" "session catalog scalar metadata")
  let array := fun a len cap => (readAttr sem r obs.schema a len cap).mapError LeafFailure.attr
  let extra ← if er = 0 then extraAbsent obs r else array .extraShape (some er) er
  let global ← array .globalShape (some rank) rank
  let grid ← array .writerGrid none 1024
  let perm ← array .writerPermutation (some rank) rank
  let md : Metadata := ⟨ver, committed, code, width, global, extra, er != 0,
    grid, perm, (global ++ extra).reverse, true, obs.value⟩
  if h : ValidLeafMetadata md then pure ⟨md, h⟩ else
    throw (phase obs.mode "HDF5 catalog shape or provenance" "session catalog shape and provenance")

/-- The reached native shape, datatype and name checks precede the provenance allocation. -/
def prepareLeaf (sem : MpiSemantics n) (r : Fin n) (obs : CatalogInput n) :
    Except LeafFailure ({ m : Metadata // ValidLeafMetadata m } × Option String) := do
  let validated ← readCatalogSchema sem r obs
  let md := validated.val
  if obs.mode = .parallel then
    agreed obs.nativeShapeFits (.phase "HDF5 catalog native shape bounds")
  agreed obs.spaceOpen (phase obs.mode "HDF5 catalog dataset space" "session catalog dataspace")
  agreed (fun q => (obs.nativeShape q).isOk)
    (match obs.nativeShape r with
      | .error code => .native "H5Sget_simple_extent_dims" code
      | .ok _ => phase obs.mode "HDF5 catalog dataset shape" "session catalog shape query")
  if obs.mode = .parallel then
    uniform obs.nativeShape r .descriptor
  agreed (fun q => obs.nativeShape q == .ok md.nativeShape)
    (phase obs.mode "HDF5 catalog dataset shape" "session catalog shape")
  agreed obs.typeOpen (phase obs.mode "HDF5 catalog datatype" "session catalog datatype")
  if ∃ q, obs.compoundCleanupFailed q = true then throw .aborted
  if obs.mode = .parallel then
    agreed (fun q => (obs.typeMatches q).isSome) (.phase "HDF5 catalog datatype query")
    uniform obs.typeMatches r .descriptor
  agreed (fun q => obs.typeMatches q == some true)
    (phase obs.mode "HDF5 catalog datatype" "session catalog datatype match")
  let datasetName ← leafName sem r obs.catalogName
  pure (validated, datasetName)

private def provenanceError (obs : CatalogInput n) (r : Fin n) (requested : ℕ) : LeafFailure :=
  if obs.mode = .parallel ∧ obs.provenanceReserve r = false then .allocationFailed requested
  else .phase (if obs.mode = .parallel then "HDF5 catalog provenance allocation"
    else "session provenance allocation")

def readLeaf (sem : MpiSemantics n) (r : Fin n) (obs : CatalogInput n) :
    Except LeafFailure ({ m : Metadata // ValidLeafMetadata m } × DatasetInfo) := do
  let (validated, datasetName) ← prepareLeaf sem r obs
  let md := validated.val
  let requested := (md.grid.length + md.permutation.length) * 8
  if requested > Usize.max then Except.error .sizeLimit
  agreed obs.provenanceReserve (provenanceError obs r requested)
  Except.ok (validated, ⟨datasetName, md.typ, md.global, md.extra,
    (md.grid ++ md.permutation).flatMap Agreement.le64⟩)

theorem readLeafMetadata_final (sem : MpiSemantics n) (r : Fin n) (obs : CatalogInput n) :
    (∀ e, prepareLeaf sem r obs = .error e → readLeaf sem r obs = .error e) ∧
    (∀ (md : { m : Metadata // ValidLeafMetadata m }) datasetName,
      prepareLeaf sem r obs = .ok (md, datasetName) →
      let requested := (md.val.grid.length + md.val.permutation.length) * 8
      (requested > Usize.max → readLeaf sem r obs = .error .sizeLimit) ∧
      (requested ≤ Usize.max → ∃ w : Fin n → Std.I32,
        (∀ q, phase_word (obs.provenanceReserve q) = .ok (w q)) ∧
        ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun q => [(w q).val]) r →
          ∃ pass : Bool, phase_passed red = .ok pass ∧
            (pass = false → readLeaf sem r obs = .error (provenanceError obs r requested)) ∧
            (pass = true →
              readLeaf sem r obs = .ok (md, ⟨datasetName, md.val.typ, md.val.global, md.val.extra,
                (md.val.grid ++ md.val.permutation).flatMap Agreement.le64⟩) ∧
              readLeafMetadata ⟨md.val, true, false, false, false, false, false⟩ = .ok md.val.record))) := by
  refine ⟨fun e h => by simp [readLeaf, h, Bind.bind, Except.bind], ?_⟩
  intro md datasetName prepared requested
  refine ⟨fun large => by simp [readLeaf, prepared, Bind.bind, Except.bind, requested, large], ?_⟩
  intro fits
  obtain ⟨w, hw, hp⟩ := phase_final sem obs.provenanceReserve r
  refine ⟨w, hw, fun red hr => ⟨_, hp red hr, ?_, ?_⟩⟩
  · intro failed
    have notAll : ¬ ∀ q, obs.provenanceReserve q = true := by
      intro yes
      have all : Agreement.phase obs.provenanceReserve = true := by
        unfold Agreement.phase
        rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff]
        exact fun q _ => yes q
      rw [all] at failed
      contradiction
    simp [readLeaf, prepared, Bind.bind, Except.bind, requested, not_lt.mpr fits, agreed, notAll]
  · intro passed
    have all : ∀ q, obs.provenanceReserve q = true := by
      unfold Agreement.phase at passed
      rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff] at passed
      exact fun q => passed q (Finset.mem_univ q)
    refine ⟨?_, by simp [readLeafMetadata, md.property]⟩
    simp [readLeaf, prepared, Bind.bind, Except.bind, requested, not_lt.mpr fits, agreed, all]

end PencilSpec.Impl.Io.Hdf5LeafFinal
