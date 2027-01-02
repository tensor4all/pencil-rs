import PencilSpec.Impl.RunEntryChecks
import PencilSpec.Impl.Array.ManyStateRefinement

/-! The local checks run before `begin_run` compares the execution engine.
Layouts name equivalence classes of `Pencil::same_layout`; the temporary
`OtherPreflight` projection retains the earlier local checks' precedence. -/
namespace PencilSpec.Impl.RunEntryPreflight

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Spec.Fft.DistributedFftExecution
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.Array.ManyStateRefinement (active_layout_eq)
open PencilSpec.Impl.RunEntryChecks
open PencilSpec.Impl.Fft.FftRoute.Words (SpecOf)
open PencilSpec.Impl.FftRouteKernel (BackendSpec classify_backend)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error

variable {n : Nat} {α : Type}

/-- Registered layouts and the actual active-index state of a `ManyPencilArray`. -/
structure Active where
  state : LayoutState
  count : Std.Usize
  layoutAt : Std.Usize → Nat
  extra : List Nat

def Active.read (i : Active) : Result (Option Nat) := do
  let active ← active_layout i.state i.count
  Result.ok (match active with | .Ok index => some (i.layoutAt index) | .Err _ => none)

def Active.layout (i : Active) : Option Nat :=
  match i.state with
  | .Valid index => if index.val < i.count.val then some (i.layoutAt index) else none
  | .Poisoned => none

lemma Active.read_eq (i : Active) : i.read = .ok i.layout := by
  unfold Active.read Active.layout
  rw [active_layout_eq, bind_ok]
  cases i.state with
  | Poisoned => rfl
  | Valid index => by_cases h : index.val < i.count.val <;> simp [h]

structure Lengths where
  send : Nat
  recv : Nat
  requiredSend : Nat
  requiredRecv : Nat

def Lengths.check (l : Lengths) : Option FftError :=
  if l.send < l.requiredSend then some .otherPreflight
  else if l.recv < l.requiredRecv then some .otherPreflight else none

structure InPlace where
  carrier : Active
  expected : Nat
  extra : List Nat
  lengths : Lengths
  workspaceIntermediate : Option Active

/-- The array checks that follow the Arc identity and `CarrierState` checks. -/
def InPlace.rest (c : InPlace) : Result (Option FftError) :=
  if c.carrier.extra ≠ c.extra then .ok (some .otherPreflight)
  else do
    let active ← c.carrier.read
    .ok (match active with
      | none => some .otherPreflight
      | some i => if i ≠ c.expected then some .invalidCarrierState else c.lengths.check)

def InPlace.structural (c : InPlace) : Option FftError :=
  if c.carrier.extra ≠ c.extra then some .otherPreflight
  else match c.carrier.layout with
    | none => some .otherPreflight
    | some i => if i ≠ c.expected then some .invalidCarrierState else c.lengths.check

lemma InPlace.rest_eq (c : InPlace) : c.rest = .ok c.structural := by
  unfold InPlace.rest InPlace.structural
  split <;> simp [Active.read_eq]

structure OutOfPlace where
  src : Nat
  dst : Nat
  expectedSrc : Nat
  expectedDst : Nat
  srcExtra : List Nat
  dstExtra : List Nat
  extra : List Nat
  intermediate : Option Active
  stages : List (Nat × Nat)
  lengths : Lengths

/-- Endpoint layout and shape precede the intermediate and buffer checks. -/
def OutOfPlace.rest (c : OutOfPlace) : Result (Option FftError) :=
  if c.src ≠ c.expectedSrc then .ok (some .otherPreflight)
  else if c.dst ≠ c.expectedDst then .ok (some .otherPreflight)
  else if c.srcExtra ≠ c.extra ∨ c.dstExtra ≠ c.extra then .ok (some .otherPreflight)
  else match c.intermediate with
    | none => .ok (some .workspaceMismatch)
    | some i =>
      if i.extra ≠ c.extra then .ok (some .workspaceMismatch)
      else match c.lengths.check with
        | some e => .ok (some e)
        | none => do
          let active ← i.read
          .ok (match active with
            | none => some .otherPreflight
            | some active =>
              if c.stages.any (fun s => active == s.1 || active == s.2) then none
              else some .workspaceMismatch)

def OutOfPlace.structural (c : OutOfPlace) : Option FftError :=
  if c.src ≠ c.expectedSrc then some .otherPreflight
  else if c.dst ≠ c.expectedDst then some .otherPreflight
  else if c.srcExtra ≠ c.extra ∨ c.dstExtra ≠ c.extra then some .otherPreflight
  else match c.intermediate with
    | none => some .workspaceMismatch
    | some i =>
      if i.extra ≠ c.extra then some .workspaceMismatch
      else c.lengths.check.orElse fun _ =>
        match i.layout with
        | none => some .otherPreflight
        | some active => if c.stages.any (fun s => active == s.1 || active == s.2) then none
                         else some .workspaceMismatch

lemma OutOfPlace.rest_eq (c : OutOfPlace) : c.rest = .ok c.structural := by
  unfold OutOfPlace.rest OutOfPlace.structural
  split <;> [rfl; split <;> [rfl; split <;> [rfl; skip]]]
  cases h : c.intermediate with
  | none => rfl
  | some i => by_cases he : i.extra = c.extra <;> cases c.lengths.check <;> simp [he, Active.read_eq]

structure RealExtra where
  real : Bool
  staged : Bool
  intermediate : Option Active
  extra : List Nat
  validLayouts : Nat × Nat
  lengths : Lengths

/-- An R2C-oriented route needs real staging precisely when the initial
transition is non-identity. Its real buffer has a separate capacity and layout check. -/
def RealExtra.rest (c : RealExtra) : Result (Option FftError) :=
  if !c.real then .ok (some .workspaceMismatch)
  else match c.intermediate, c.staged with
    | none, false => .ok none
    | some i, true =>
      if i.extra ≠ c.extra then .ok (some .workspaceMismatch)
      else match c.lengths.check with
        | some e => .ok (some e)
        | none => do
          let active ← i.read
          .ok (match active with
            | none => some .otherPreflight
            | some active => if active = c.validLayouts.1 ∨ active = c.validLayouts.2 then none
                             else some .workspaceMismatch)
    | _, _ => .ok (some .workspaceMismatch)

def RealExtra.structural (c : RealExtra) : Option FftError :=
  if !c.real then some .workspaceMismatch
  else match c.intermediate, c.staged with
    | none, false => none
    | some i, true =>
      if i.extra ≠ c.extra then some .workspaceMismatch
      else c.lengths.check.orElse fun _ =>
        match i.layout with
        | none => some .otherPreflight
        | some active => if active = c.validLayouts.1 ∨ active = c.validLayouts.2 then none
                         else some .workspaceMismatch
    | _, _ => some .workspaceMismatch

lemma RealExtra.rest_eq (c : RealExtra) : c.rest = .ok c.structural := by
  unfold RealExtra.rest RealExtra.structural
  cases c.real <;> cases c.intermediate <;> cases c.staged <;> try rfl
  rename_i i
  by_cases he : i.extra = c.extra <;> cases c.lengths.check <;> simp [he, Active.read_eq]

inductive Local where
  | inPlace (carrier : InPlace)
  | outOfPlace (array : OutOfPlace) (real : Option RealExtra := none)

def Local.inPlaceFlag : Local → Bool
  | .inPlace _ => true
  | .outOfPlace .. => false

def Local.structural : Local → Option FftError
  | .inPlace c => c.structural
  | .outOfPlace c real => c.structural.orElse fun _ => real.bind RealExtra.structural

def Local.rest : Local → Result (Option FftError)
  | .inPlace c => c.rest
  | .outOfPlace c real => do
    let e ← c.rest
    match e, real with
    | some e, _ => .ok (some e)
    | none, none => .ok none
    | none, some staging => staging.rest

lemma Local.rest_eq (c : Local) : c.rest = .ok c.structural := by
  cases c with
  | inPlace c => exact c.rest_eq
  | outOfPlace c real =>
    simp only [Local.structural, Local.rest, c.rest_eq, bind_ok]
    cases c.structural <;> cases real <;> simp [RealExtra.rest_eq]

/-- The `Ws` observation of the buffers passed to the Rust check. The
`Bool` distinguishes an active layout from a poisoned one. -/
def Local.workspace (c : Local) (owner scratch : Nat) : Ws :=
  match c with
  | .inPlace c => ⟨owner, c.workspaceIntermediate.map (·.layout.isSome), none, scratch⟩
  | .outOfPlace a real =>
    ⟨owner, a.intermediate.map (·.layout.isSome),
      (real.bind (·.intermediate)).map (·.layout.isSome), scratch⟩

lemma OutOfPlace.ready (c : OutOfPlace) (good : c.structural = none) :
    ∃ i, c.intermediate = some i ∧ i.layout.isSome = true := by
  unfold OutOfPlace.structural at good
  split at good <;> [contradiction; skip]
  split at good <;> [contradiction; skip]
  split at good <;> [contradiction; skip]
  cases hi : c.intermediate with
  | none => simp [hi] at good
  | some i =>
    refine ⟨i, rfl, ?_⟩
    rw [hi] at good
    by_cases he : i.extra = c.extra <;> cases hl : i.layout <;> cases hlen : c.lengths.check <;>
      simp [hl, he, hlen] at good ⊢

lemma RealExtra.ready (c : RealExtra) (good : c.structural = none) :
    ∀ i, c.intermediate = some i → i.layout.isSome = true := by
  intro i hi
  unfold RealExtra.structural at good
  rw [hi] at good
  cases real : c.real <;> cases staged : c.staged <;> simp [real, staged] at good
  by_cases he : i.extra = c.extra <;> cases hl : i.layout <;> cases hlen : c.lengths.check <;>
    simp [hl, he, hlen] at good ⊢

lemma Local.ready (c : Local) (owner scratch : Nat) (good : c.structural = none)
    (out : c.inPlaceFlag = false) :
    (c.workspace owner scratch).poisoned = false ∧ (c.workspace owner scratch).intermediate.isNone = false := by
  cases c with
  | inPlace => cases out
  | outOfPlace c real =>
    have hc : c.structural = none := by
      cases h : c.structural <;> simp [Local.structural, h] at good ⊢
    obtain ⟨i, hi, ha⟩ := c.ready hc
    have hr : real.bind RealExtra.structural = none := by
      simpa [Local.structural, hc] using good
    have hreal : (real.bind fun a => a.intermediate.map (·.layout.isSome)) ≠ some false := by
      cases h : real with
      | none => simp
      | some staging =>
        have ready : staging.structural = none := by simpa [h] using hr
        cases hs : staging.intermediate with
        | none => simp [hs]
        | some j => simp [hs, staging.ready ready j hs]
    simp [Local.workspace, Ws.poisoned, hi, ha, hreal]

/-- The shared part of the local preflights. Arc ownership is checked first;
only an in-place run checks the carrier tag before looking at array geometry. -/
def localCheck (run : Run) (x : Member α) (owner scratch : Nat) (c : Local) : Result (Option FftError) := by
  letI : Decidable (OwnershipContract run x (c.workspace owner scratch).abs) := by
    unfold OwnershipContract; infer_instance
  exact if ¬ OwnershipContract run x (c.workspace owner scratch).abs then .ok (some .workspaceMismatch)
    else if run.inPlace && x.carrier != .active run.dir then .ok (some .invalidCarrierState)
    else c.rest

/-- Rust's `preflight()?; check_execution_engine(...)` uses the *result*
of the local array check. The raw provider is only tested on that success edge. -/
def localAndEngine (run : Run) (x : Member α) (owner scratch : Nat) (c : Local)
    (eng : PencilSpec.Spec.Fft.DistributedFft.Engine) (raw : EngineInput eng)
    (backend : BackendSpec) : Result (Option FftError) := do
  let pre ← localCheck run x owner scratch c
  match pre with
  | some e => .ok (some e)
  | none => checkedEngine eng raw backend

/-- Attach the concrete structural checks and the workspace projection to the
Algorithm job. The remaining fields are owned by the calling route. -/
def job (j : Job n α) (fields : Fin n → Local) : Job n α :=
  { j with structural := fun s => (fields s).structural }

lemma localAndEngine_eq (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (fields : Fin n → Local) (r : Fin n) (raw : EngineInput (j.engines r))
    (backend : BackendSpec) (hbackend : SpecOf backend (j.backends r))
    (typed : j.run.inPlace = true → j.kind = .sameType) (options :
      PencilSpec.Spec.Fft.DistributedFft.overlapUnsupported j.run.inPlace j.run.overlap j.run.method = false)
    (mode : (fields r).inPlaceFlag = j.run.inPlace) (known : ¬ raw.unknown) :
    localAndEngine j.run (x r) (owners r) (scratch r) (fields r) (j.engines r) raw backend =
      .ok ((job j fields).pre x (fun s => (fields s).workspace (owners s) (scratch s)) r) := by
  classical
  have ht : (j.run.inPlace && !(j.kind == .sameType)) = false := by
    cases hi : j.run.inPlace with
    | false => rfl
    | true => simp [typed hi]
  unfold localAndEngine localCheck Job.pre runPreflightError resourceError
  simp only [job, ht, Bool.false_eq_true, Bool.not_true, options, ↓reduceIte]
  by_cases own : OwnershipContract j.run (x r) ((fields r).workspace (owners r) (scratch r)).abs
  · simp only [own, not_true_eq_false, ↓reduceIte]
    by_cases carrier : (j.run.inPlace && (x r).carrier != .active j.run.dir) = true
    · simp [carrier]
    · simp only [carrier, Bool.false_eq_true, ↓reduceIte, Local.rest_eq, bind_ok]
      by_cases h : (fields r).structural = none
      · simp only [h, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
        rw [checkedEngine_eq _ _ _ _ hbackend, ite_eq_right known]
        by_cases hip : j.run.inPlace = true
        · cases he : PencilSpec.Spec.Fft.DistributedFft.executionEngineError (j.backends r) (j.engines r) <;>
            simp [hip]
        · have hip' : j.run.inPlace = false := Bool.eq_false_of_not_eq_true hip
          obtain ⟨clean, present⟩ := (fields r).ready (owners r) (scratch r) h (mode.trans hip')
          cases he : PencilSpec.Spec.Fft.DistributedFft.executionEngineError (j.backends r) (j.engines r) <;>
            simp [hip', Ws.abs, clean, present]
      · obtain ⟨err, he⟩ := Option.ne_none_iff_exists'.mp h
        simp [he]
  · simp [own]

/-- `preflight_in_place`'s carrier read feeds the structural projection.
The enclosing `begin_run` compares the engine only after this read passes. -/
theorem pre_in_place_final (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (carriers : Fin n → InPlace) (r : Fin n) (raw : EngineInput (j.engines r))
    (backend : BackendSpec) (hbackend : SpecOf backend (j.backends r))
    (mode : j.run.inPlace = true) (typed : j.kind = .sameType)
    (options : PencilSpec.Spec.Fft.DistributedFft.overlapUnsupported j.run.inPlace j.run.overlap j.run.method = false)
    (known : ¬ raw.unknown) :
    let state := (carriers r).carrier
    let checks := fun s => Local.inPlace (carriers s)
    active_layout state.state state.count = .ok (match state.state with
      | .Valid index => if index.val < state.count.val then .Ok index
          else .Err (.InvalidActiveLayout index state.count)
      | .Poisoned => .Err .Poisoned) ∧
    localAndEngine j.run (x r) (owners r) (scratch r) (checks r) (j.engines r) raw backend =
      .ok ((job j checks).pre x (fun s => (checks s).workspace (owners s) (scratch s)) r) := by
  exact ⟨active_layout_eq _ _, localAndEngine_eq j x owners scratch (fun s => .inPlace (carriers s)) r raw backend hbackend
    (fun _ => typed) options mode.symm known⟩

/-- The nonallocating complex workspace check is common to same-type and real
plans. The real check, when present, is entered only after it passes. -/
theorem pre_out_of_place_final (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (arrays : Fin n → OutOfPlace) (real : Fin n → Option RealExtra) (r : Fin n)
    (raw : EngineInput (j.engines r)) (backend : BackendSpec) (hbackend : SpecOf backend (j.backends r))
    (mode : j.run.inPlace = false)
    (options : PencilSpec.Spec.Fft.DistributedFft.overlapUnsupported j.run.inPlace j.run.overlap j.run.method = false)
    (known : ¬ raw.unknown) :
    let checks := fun s => Local.outOfPlace (arrays s) (real s)
    (∀ state ∈ (arrays r).intermediate, active_layout state.state state.count = .ok (match state.state with
      | .Valid index => if index.val < state.count.val then .Ok index
          else .Err (.InvalidActiveLayout index state.count)
      | .Poisoned => .Err .Poisoned)) ∧
    localAndEngine j.run (x r) (owners r) (scratch r) (checks r) (j.engines r) raw backend =
      .ok ((job j checks).pre x (fun s => (checks s).workspace (owners s) (scratch s)) r) := by
  exact ⟨fun _ _ => active_layout_eq _ _,
    localAndEngine_eq j x owners scratch (fun s => .outOfPlace (arrays s) (real s)) r raw backend hbackend
      (by simp [mode]) options mode.symm known⟩

/-- `preflight_real_extra`'s optional staging read, after the shared checks
and before the engine. The two workspace layout states are independent. -/
theorem pre_real_extra_final (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (arrays : Fin n → OutOfPlace) (real : Fin n → RealExtra) (r : Fin n)
    (raw : EngineInput (j.engines r)) (backend : BackendSpec) (hbackend : SpecOf backend (j.backends r))
    (mode : j.run.inPlace = false)
    (options : PencilSpec.Spec.Fft.DistributedFft.overlapUnsupported j.run.inPlace j.run.overlap j.run.method = false)
    (known : ¬ raw.unknown) :
    let checks := fun s => Local.outOfPlace (arrays s) (some (real s))
    (∀ state ∈ (real r).intermediate, active_layout state.state state.count = .ok (match state.state with
      | .Valid index => if index.val < state.count.val then .Ok index
          else .Err (.InvalidActiveLayout index state.count)
      | .Poisoned => .Err .Poisoned)) ∧
    localAndEngine j.run (x r) (owners r) (scratch r) (checks r) (j.engines r) raw backend =
      .ok ((job j checks).pre x (fun s => (checks s).workspace (owners s) (scratch s)) r) := by
  exact ⟨fun _ _ => active_layout_eq _ _,
    localAndEngine_eq j x owners scratch (fun s => .outOfPlace (arrays s) (some (real s))) r raw backend hbackend
      (by simp [mode]) options mode.symm known⟩

end PencilSpec.Impl.RunEntryPreflight
