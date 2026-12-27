import PencilSpec.Algorithm.Io.Agreement

/-! `write_mpi`, `read_mpi` and their `_with_options` forms up to the first file operation
(`mpi_io.rs`): the order of the agreements, and what a rejected call leaves behind. -/
namespace PencilSpec.Algorithm.Io.AgreementEntry

open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm.Io.Agreement

variable {n : ℕ} {σ : Type}

/-! ## A gate that proceeds, proceeds on all ranks -/

lemma gate_proceed (boundary : Boundary) (result : Except PreAgreementError Unit) :
    gate boundary result = .proceed ↔ result = .ok () := by
  cases result <;> simp [gate]

lemma payloadGate_proceed {α : Type} (boundary : Boundary) (len : ℕ) (allocates : Fin n → Bool)
    (payload : Fin n → α) (r : Fin n) : payloadGate boundary len allocates payload r = .proceed ↔
      ¬ PublicTotalDescriptorMax < n * len ∧ (∀ s, allocates s = true) ∧ Agrees payload := by
  classical
  unfold payloadGate
  by_cases big : PublicTotalDescriptorMax < n * len
  · simp only [big, ite_true, not_true, false_and, reduceCtorEq]
  by_cases all : ∀ s, allocates s = true
  · by_cases eq : Agrees payload <;> simp [big, all, eq]
  · by_cases own : allocates r = false <;> simp [big, all, own]

section Uniform
variable [NeZero n]

/-- `descriptor_agreement` succeeds on one rank exactly when it succeeds on all ranks: every rank
built a descriptor and allocated the gather buffer, the total size is within the limit, and
operations and bytes are the same. -/
theorem descriptorAgreement_ok (calls : Fin n → Primary) (r : Fin n) :
    descriptorAgreement calls r = .ok () ↔
      (∀ s, (calls s).input.localError = none) ∧ Agrees (fun s => (calls s).operation) ∧
      ¬ PublicTotalDescriptorMax < n * (calls 0).input.byteLen ∧
      (∀ s, (calls s).allocates = true) ∧ Agrees fun s => (calls s).input.payload := by
  classical
  rw [← gate_proceed Access.single.boundary, show gate Access.single.boundary _ = _ from
    descriptorAgreement_contract .single calls r]
  unfold fullDescriptorGate
  dsimp only
  have len (s : Fin n) : (calls s).input.byteLen = (calls s).input.payload.length := rfl
  constructor
  · intro h
    split at h
    swap
    · cases h
    rename_i same
    split at h
    · cases h
    rename_i mine
    have pair := (agrees_iff_pairwise _).mp same
    have none (s : Fin n) : (calls s).input.localError = none := by
      have h := congrArg (fun h => h.2.2) (pair s r)
      simp only [PrimaryDescriptorInput.header, mine, Option.isNone_none] at h
      exact Option.isNone_iff_eq_none.mp h
    obtain ⟨small, all, eq⟩ := (payloadGate_proceed _ _ _ _ _).mp h
    refine ⟨none, (agrees_iff_pairwise _).mpr fun s t => congrArg (fun h => h.1) (pair s t), ?_,
      all, eq⟩
    rwa [len, (agrees_iff_pairwise _).mp eq 0 r, ← len]
  · rintro ⟨none, op, small, all, eq⟩
    have same : Agrees fun s => (calls s).input.header := by
      rw [agrees_iff_pairwise] at op eq ⊢
      intro s t
      simp only [PrimaryDescriptorInput.header, none, len, eq s t]
      rw [show (calls s).input.operation = (calls t).input.operation from op s t]
    rw [ite_eq_left same, none r]
    refine (payloadGate_proceed _ _ _ _ _).mpr ⟨?_, all, eq⟩
    rwa [len, (agrees_iff_pairwise _).mp eq r 0, ← len]

/-- `agree_controls` succeeds on one rank exactly when it succeeds on all ranks. -/
theorem agreeControls_ok (calls : Fin n → Controls) (r : Fin n) :
    agreeControls calls r = .ok () ↔
      (∀ s, (calls s).input.localError.isNone = true) ∧
      Agrees (fun s => (calls s).input.sizeBytes) ∧
      ¬ PublicTotalDescriptorMax < n * (calls 0).input.sizeBytes.getD 0 ∧
      (∀ s, (calls s).allocates = true) ∧ Agrees fun s => (calls s).bytes := by
  classical
  rw [← gate_proceed .fileOpen, show gate .fileOpen _ = _ from agreeControls_contract calls r]
  unfold optionsControlGate
  dsimp only
  constructor
  · intro h
    split at h
    swap
    · cases h
    rename_i none
    split at h
    swap
    · cases h
    rename_i same
    obtain ⟨small, all, eq⟩ := (payloadGate_proceed _ _ _ _ _).mp h
    exact ⟨none, same, by rwa [(agrees_iff_pairwise _).mp same 0 r], all, eq⟩
  · rintro ⟨none, same, small, all, eq⟩
    rw [ite_eq_left none, ite_eq_left same]
    exact (payloadGate_proceed _ _ _ _ _).mpr
      ⟨by rwa [(agrees_iff_pairwise _).mp same r 0], all, eq⟩

/-- **`DescriptorAgreement`** and `Gate.toPreAgreement`: past successful local checks and
allocations, only the comparison of the bytes decides. -/
theorem descriptorAgreement_prepared (access : Access) (calls : Fin n → Primary)
    (operation : Agrees fun s => (calls s).operation)
    (built : ∀ s, (calls s).build.isOk = true)
    (length : Agrees fun s => (calls s).input.payload.length)
    (total : n * (calls 0).input.payload.length ≤ PublicTotalDescriptorMax)
    (allocates : ∀ s, (calls s).allocates = true) :
    ∃ result : Fin n → Gate,
      DescriptorAgreement access (fun s => (calls s).input.payload) result ∧
      ∀ r, (result r).toPreAgreement =
        some (gate access.boundary (descriptorAgreement calls r)) := by
  classical
  have none (s : Fin n) : (calls s).input.localError = none := by
    have h := built s
    rw [(calls s).build_eq] at h
    cases e : (calls s).input.localError with
    | none => rfl
    | some _ => rw [e] at h; cases h
  have checked (s : Fin n) : ((calls s).input.osBytesOk = true ∧ (calls s).input.hasNoNul = true) ∧
      (calls s).input.byteLen ≤ PublicPerRankDescriptorMax := by
    have h := none s
    unfold PrimaryDescriptorInput.localError at h
    split at h
    · cases h
    rename_i path
    split at h
    · cases h
    rename_i small
    refine ⟨?_, not_lt.mp small⟩
    revert path
    cases (calls s).input.osBytesOk <;> cases (calls s).input.hasNoNul <;> simp
  let result : Fin n → Gate := fun _ => if Agrees (fun s => (calls s).input.payload) then .proceed
    else .rejectBefore access.boundary .collectiveDescriptorMismatch
  have agreement : DescriptorAgreement access (fun s => (calls s).input.payload) result :=
    ⟨fun eq _ => ite_eq_left eq, fun eq _ => ite_eq_right eq⟩
  obtain ⟨out, contract, map⟩ := (fullDescriptorAgreement_reduces_to_descriptorAgreement access
    (fun s => (calls s).input) result operation (fun s => (checked s).1)
    ⟨length, fun s => (checked s).2⟩ total allocates).mpr agreement
  refine ⟨result, agreement, fun r => ?_⟩
  rw [map r, contract r]
  exact congrArg some (descriptorAgreement_contract access calls r).symm

end Uniform

/-! ## The local phases -/

/-- A local failure before the file is open. `byteLimit` is the MPI limit on the local payload. -/
inductive LocalError where
  | byteLimit
  | other (error : PreAgreementError)
  deriving DecidableEq

section Phases
variable [NeZero n]

/-- `agree_prepared`: one MAX over 0, 1 and 2. A byte limit on any rank wins on all ranks. -/
def agreePrepared (errors : Fin n → Option LocalError) (r : Fin n) :
    Except PreAgreementError Unit :=
  let state : Fin n → ℕ := fun s => match errors s with
    | none => 0 | some .byteLimit => 2 | some (.other _) => 1
  match Finset.univ.sup' Finset.univ_nonempty state with
  | 0 => .ok ()
  | 2 => .error .sizeLimit
  | _ => match errors r with
    | some (.other e) => .error e
    | _ => .error .collectivePrecondition

lemma agreePrepared_ok (errors : Fin n → Option LocalError) (r : Fin n) :
    agreePrepared errors r = .ok () ↔ ∀ s, errors s = none := by
  unfold agreePrepared
  dsimp only
  have zero : Finset.univ.sup' Finset.univ_nonempty (fun s => match errors s with
      | none => 0 | some .byteLimit => 2 | some (.other _) => 1) = 0 ↔ ∀ s, errors s = none := by
    rw [← Nat.le_zero, Finset.sup'_le_iff]
    refine ⟨fun h s => ?_, fun h s _ => by rw [h s]⟩
    have := h s (Finset.mem_univ s)
    cases e : errors s with
    | none => rfl
    | some e' => rw [e] at this; cases e' <;> simp at this
  rw [← zero]
  split
  · rename_i h; simp only [h]
  · rename_i h; simp only [h, reduceCtorEq, OfNat.ofNat_ne_zero]
  · rename_i h _
    refine ⟨fun bad => ?_, fun bad => absurd bad h⟩
    split at bad <;> cases bad

/-- `agree_local`: one MIN over the flags; a failing rank keeps its own error. -/
def agreeLocal (errors : Fin n → Option PreAgreementError) (r : Fin n) :
    Except PreAgreementError Unit :=
  if phase fun s => (errors s).isNone then .ok ()
  else .error ((errors r).getD .collectivePrecondition)

lemma agreeLocal_ok (errors : Fin n → Option PreAgreementError) (r : Fin n) :
    agreeLocal errors r = .ok () ↔ ∀ s, errors s = none := by
  unfold agreeLocal
  by_cases all : phase fun s => (errors s).isNone
  · rw [ite_eq_left all]
    exact ⟨fun _ s => Option.isNone_iff_eq_none.mp ((phase_iff _).mp all s), fun _ => rfl⟩
  · rw [ite_eq_right all]
    refine ⟨fun h => (by cases h), fun h => absurd ((phase_iff _).mpr fun s => ?_) all⟩
    rw [h s]; rfl

end Phases

/-! ## The call -/

/-- The arguments of one rank, and which of its local steps fail. The descriptor's operation comes
from `write` and `options`. -/
structure Call where
  write : Bool
  primary : Primary
  /-- Path, header and layout (`agree_prepared`). -/
  prepared : Option LocalError
  options : Option Controls
  /-- The axis descriptor and its gather buffer can be allocated. -/
  axesBuild : Bool
  axesGather : Bool
  /-- `MPI_Info` creation. -/
  info : Option PreAgreementError
  /-- Packing for a write, the staging buffer for a read. -/
  staging : Option PreAgreementError

namespace Call

/-- 1 and 41 write, 2 and 42 read; 41 and 42 carry options. -/
def operation (c : Call) : ℕ :=
  match c.write, c.options with
  | true, none => 1
  | true, some _ => 41
  | false, none => 2
  | false, some _ => 42

/-- What `descriptor_agreement` receives. -/
def descriptor (c : Call) : Primary := { c.primary with operation := c.operation }

/-- What `agree_decomposition` receives: collective mode, no hints, the decomposed axes. -/
def axes (c : Call) : Controls := ⟨0, [], c.primary.decomp, 0, 0, c.axesBuild, c.axesGather⟩

/-- The controls of a call with options. Past the descriptor either all ranks have options or
none (`options_agree`), so the default is never read. -/
def controls (c : Call) : Controls := c.options.getD ⟨0, [], [], 0, 0, true, true⟩

end Call

section Entry
variable [NeZero n]

/-- `prepare_mpi_options` on rank `r`. -/
def prepareOptions (calls : Fin n → Call) (r : Fin n) : Except PreAgreementError Unit :=
  match (calls r).options with
  | none => .ok ()
  | some _ => do
    agreeControls (fun s => (calls s).controls) r
    agreeControls (fun s => (calls s).axes) r
    agreeLocal (fun s => (calls s).info) r

/-- `write_mpi_inner` and `read_mpi_inner` on rank `r`, over the state `σ` of the file and the
caller's array, with `AgreedInputs::default()`: a collection skips the agreements that it has done
itself. Rust passes no `extra` words with the options. `later` is everything from the open on, and
may do anything to the state. -/
def entry (calls : Fin n → Call) (later : Fin n → ExceptT PreAgreementError (StateM σ) Unit)
    (r : Fin n) : ExceptT PreAgreementError (StateM σ) Unit := do
  ExceptT.mk (pure (descriptorAgreement (fun s => (calls s).descriptor) r))
  ExceptT.mk (pure (agreePrepared (fun s => (calls s).prepared) r))
  ExceptT.mk (pure (prepareOptions calls r))
  ExceptT.mk (pure (agreeLocal (fun s => (calls s).staging) r))
  later r

/-- The agreements of the call, in order. -/
def gates (calls : Fin n → Call) (r : Fin n) : Except PreAgreementError Unit := do
  descriptorAgreement (fun s => (calls s).descriptor) r
  agreePrepared (fun s => (calls s).prepared) r
  prepareOptions calls r
  agreeLocal (fun s => (calls s).staging) r

/-- A rejected call returns the first error and leaves the file and the array alone. An accepted
one goes on to the open. -/
theorem entry_run (calls : Fin n → Call)
    (later : Fin n → ExceptT PreAgreementError (StateM σ) Unit) (r : Fin n) (before : σ) :
    (entry calls later r).run before = match gates calls r with
      | .error e => (.error e, before)
      | .ok _ => (later r).run before := by
  unfold entry gates
  cases descriptorAgreement (fun s => (calls s).descriptor) r with
  | error _ => rfl
  | ok _ => cases agreePrepared (fun s => (calls s).prepared) r with
    | error _ => rfl
    | ok _ => cases prepareOptions calls r with
      | error _ => rfl
      | ok _ => cases agreeLocal (fun s => (calls s).staging) r <;> rfl

/-- A call that the specified descriptor gate rejects returns that error and reaches no file
operation. -/
theorem entry_rejected (calls : Fin n → Call)
    (later : Fin n → ExceptT PreAgreementError (StateM σ) Unit) (r : Fin n) (before : σ)
    (boundary : Boundary) (e : PreAgreementError)
    (rejected : fullDescriptorGate .single (fun s => (calls s).descriptor.input) r =
      .rejectBefore boundary e) :
    boundary = .fileOpen ∧ (entry calls later r).run before = (.error e, before) := by
  replace rejected := (descriptorAgreement_contract .single (fun s => (calls s).descriptor) r).trans
    rejected
  dsimp only at rejected
  rw [entry_run]
  unfold gates
  cases h : descriptorAgreement (fun s => (calls s).descriptor) r with
  | ok _ => rw [h] at rejected; cases rejected
  | error e' => rw [h] at rejected; cases rejected; exact ⟨rfl, rfl⟩

omit [NeZero n] in
/-- Equal operations mean that all ranks have options or none. -/
lemma options_agree (calls : Fin n → Call) (same : Agrees fun s => (calls s).operation)
    (r s : Fin n) : (calls r).options.isSome = (calls s).options.isSome := by
  have h := (agrees_iff_pairwise _).mp same r s
  unfold Call.operation at h
  revert h
  cases (calls r).write <;> cases (calls s).write <;> cases (calls r).options <;>
    cases (calls s).options <;> simp

/-- No rank reaches the open alone: one rank passes the agreements exactly when all do. -/
theorem gates_uniform (calls : Fin n → Call) (r s : Fin n) (passed : gates calls r = .ok ()) :
    gates calls s = .ok () := by
  unfold gates at passed ⊢
  cases h1 : descriptorAgreement (fun s => (calls s).descriptor) r with
  | error _ => rw [h1] at passed; cases passed
  | ok _ =>
  cases h2 : agreePrepared (fun s => (calls s).prepared) r with
  | error _ => rw [h1, h2] at passed; cases passed
  | ok _ =>
  cases h3 : prepareOptions calls r with
  | error _ => rw [h1, h2, h3] at passed; cases passed
  | ok _ =>
  cases h4 : agreeLocal (fun s => (calls s).staging) r with
  | error _ => rw [h1, h2, h3, h4] at passed; cases passed
  | ok _ =>
  have d := (descriptorAgreement_ok _ r).mp h1
  have optionsOk : prepareOptions calls s = .ok () := by
    have both := options_agree calls d.2.1 r s
    unfold prepareOptions at h3 ⊢
    cases hr : (calls r).options with
    | none =>
      rw [hr] at both
      cases hs : (calls s).options with
      | none => rfl
      | some _ => rw [hs] at both; cases both
    | some c =>
      rw [hr] at both h3
      obtain ⟨c', hs⟩ := Option.isSome_iff_exists.mp both.symm
      rw [hs]
      dsimp only at h3 ⊢
      cases a : agreeControls (fun s => (calls s).controls) r with
      | error _ => rw [a] at h3; cases h3
      | ok _ =>
      cases b : agreeControls (fun s => (calls s).axes) r with
      | error _ => rw [a, b] at h3; cases h3
      | ok _ =>
      cases c : agreeLocal (fun s => (calls s).info) r with
      | error _ => rw [a, b, c] at h3; cases h3
      | ok _ =>
      rw [(agreeControls_ok _ s).mpr ((agreeControls_ok _ r).mp a),
        (agreeControls_ok _ s).mpr ((agreeControls_ok _ r).mp b),
        (agreeLocal_ok _ s).mpr ((agreeLocal_ok _ r).mp c)]
      rfl
  rw [(descriptorAgreement_ok _ s).mpr d, (agreePrepared_ok _ s).mpr ((agreePrepared_ok _ r).mp h2),
    optionsOk, (agreeLocal_ok _ s).mpr ((agreeLocal_ok _ r).mp h4)]
  rfl

end Entry

end PencilSpec.Algorithm.Io.AgreementEntry
