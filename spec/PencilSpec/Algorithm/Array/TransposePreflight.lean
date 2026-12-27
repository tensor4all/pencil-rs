import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Spec.Array.Transpose

/-! The agreement that precedes a transpose: header, descriptor and the failure bits of the local
preflight in one last reduction (`preflight.rs`, `transpose.rs`, `point_to_point_transpose.rs`). -/
namespace PencilSpec.Algorithm.Array.TransposePreflight

open Finset
open PencilSpec.Spec.Array.Collectives PencilSpec.Spec.Array.Transpose
open PencilSpec.Algorithm.Array.LayoutPreflight PencilSpec.Algorithm.Array.Preflight

variable {k : ℕ} {γ : Type}

/-! ## The descriptor -/

/-- One rank's execution call. -/
structure ExecCall where
  operation : ℕ
  /-- The const generics `N` and `M`. -/
  dims : ℕ × ℕ
  /-- The descriptor words of the plan. -/
  plan : List ℕ
  srcExtra : List ℕ
  dstExtra : List ℕ
  /-- Size, alignment and packed names of the element type. -/
  element : List ℕ

namespace ExecCall

/-- `execute_descriptor`. -/
def words (c : ExecCall) : List ℕ :=
  [2, c.operation, c.dims.1, c.dims.2] ++ c.plan ++ (c.srcExtra.length :: c.srcExtra) ++
    (c.dstExtra.length :: c.dstExtra) ++ c.element

/-- The header of `begin_execute_agreement`. -/
def header (c : ExecCall) : Fin 5 → ℕ :=
  ![2, c.operation, c.dims.1, c.dims.2, c.words.length]

def Bounded (c : ExecCall) : Prop := c.words.length < 2 ^ 64 ∧ ∀ w ∈ c.words, w < 2 ^ 64

lemma header_lt {c : ExecCall} (h : c.Bounded) (i : Fin 5) : c.header i < 2 ^ 64 := by
  have mem (w) (hw : w ∈ [2, c.operation, c.dims.1, c.dims.2]) : w < 2 ^ 64 :=
    h.2 w (by simp only [words, List.mem_append]; tauto)
  fin_cases i <;> [exact mem 2 (by simp); exact mem c.operation (by simp);
    exact mem c.dims.1 (by simp); exact mem c.dims.2 (by simp); exact h.1]

end ExecCall

section Agreement
variable [NeZero k]

/-! ## The fused reduction -/

/-- `max == !max(!word)` for one word position. -/
def wordEqual (payload : Fin k → List ℕ) (i : ℕ) : Prop :=
  complement 64 (univ.sup' univ_nonempty fun r => complement 64 ((payload r).getD i 0)) =
    univ.sup' univ_nonempty fun r => (payload r).getD i 0

instance (payload : Fin k → List ℕ) (i : ℕ) : Decidable (wordEqual payload i) := by
  unfold wordEqual; infer_instance

/-- `DescriptorAgreement::begin` and `agree_descriptor_and_bits`: full 64-word chunks first, then
one MAX over the bits and the last `1..=64` words. `None` is a mismatch. -/
def fusedBits {b : ℕ} (payload : Fin k → List ℕ) (bits : Fin k → Fin b → Bool) (r : Fin k) :
    Option (Fin b → ℕ) :=
  let front := ((payload r).length - 1) / 64 * 64
  let prefixEqual := ∀ i < front, wordEqual payload i
  let tailEqual := ∀ i < (payload r).length - front, wordEqual payload (front + i)
  if prefixEqual ∧ tailEqual then
    some fun j => univ.sup' univ_nonempty fun s => indicator (bits s j)
  else none

lemma wordEqual_iff (payload : Fin k → List ℕ) (bound : ∀ r, ∀ w ∈ payload r, w < 2 ^ 64) (i : ℕ) :
    wordEqual payload i ↔ ∀ r s, (payload r).getD i 0 = (payload s).getD i 0 := by
  have small (r : Fin k) : (payload r).getD i 0 < 2 ^ 64 := by
    by_cases h : i < (payload r).length
    · simpa [List.getD, List.getElem?_eq_getElem h] using bound r _ (List.getElem_mem h)
    · simp [List.getD, List.getElem?_eq_none (not_lt.mp h)]
  unfold wordEqual
  rw [complement_max_eq_min 64 univ_nonempty _ fun r _ => small r, inf'_eq_sup'_iff]
  simp

/-- The reduction reports the bits exactly when all descriptors are equal. -/
theorem fusedBits_spec {b : ℕ} (payload : Fin k → List ℕ) (bits : Fin k → Fin b → Bool)
    (bound : ∀ r, ∀ w ∈ payload r, w < 2 ^ 64)
    (lengths : ∀ r s, (payload r).length = (payload s).length) (r : Fin k) :
    fusedBits payload bits r = if ∀ s, payload s = payload 0 then
      some fun j => univ.sup' univ_nonempty fun s => indicator (bits s j) else none := by
  unfold fusedBits
  dsimp only
  congr 1
  refine propext ⟨fun ⟨front, tail⟩ s => ?_, fun same => ⟨fun i _ => ?_, fun i _ => ?_⟩⟩
  · refine List.ext_getElem (lengths s 0) fun i hs h0 => ?_
    have h : wordEqual payload i := by
      by_cases hi : i < ((payload r).length - 1) / 64 * 64
      · exact front i hi
      · have := tail (i - ((payload r).length - 1) / 64 * 64) (by have := lengths s r; omega)
        rwa [Nat.add_sub_cancel' (not_lt.mp hi)] at this
    have := (wordEqual_iff payload bound i).mp h s 0
    simpa [List.getD, List.getElem?_eq_getElem hs, List.getElem?_eq_getElem h0] using this
  all_goals exact (wordEqual_iff payload bound _).mpr fun r s => by rw [same r, same s]

lemma indicator_sup_zero (bad : Fin k → Bool) :
    (univ.sup' univ_nonempty fun s => indicator (bad s)) = 0 ↔ ∀ s, bad s = false := by
  constructor
  · intro h s
    have := le_sup' (fun s => indicator (bad s)) (mem_univ s)
    rw [h] at this
    cases hb : bad s <;> simp [hb, indicator] at this ⊢
  · intro h
    exact sup'_eq_of_forall _ _ fun s _ => by simp [h s, indicator]

/-! ## The two transports -/

/-- `agree_execute_preflight`, used by Alltoallv: one failure bit. -/
def allToAllPreflight (calls : Fin k → ExecCall)
    (localRes : Fin k → Except TransposePreflightError γ) (r : Fin k) :
    Except TransposePreflightError γ :=
  if ¬ headersEqual fun s => (calls s).header then .error .collectiveDescriptorMismatch
  else match fusedBits (fun s => (calls s).words) (fun s (_ : Fin 1) => !(localRes s).isOk) r with
    | none => .error .collectiveDescriptorMismatch
    | some failed =>
      if failed 0 ≠ 0 then match localRes r with
        | .error e => .error e
        | .ok _ => .error .collectivePreconditionFailed
      else localRes r

/-- `agree_preflight_and_reservation`, used by point-to-point: one bit for the local preflight and
one for the request vectors. `reserved` says whether their allocation succeeds. -/
def pointToPointPreflight (calls : Fin k → ExecCall)
    (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool) (r : Fin k) :
    Except TransposePreflightError γ :=
  if ¬ headersEqual fun s => (calls s).header then .error .collectiveDescriptorMismatch
  else match fusedBits (fun s => (calls s).words)
      (fun s => ![!(localRes s).isOk, !((localRes s).isOk && reserved s)]) r with
    | none => .error .collectiveDescriptorMismatch
    | some failed =>
      if failed 0 ≠ 0 then match localRes r with
        | .error e => .error e
        | .ok _ => .error .collectivePreconditionFailed
      else if failed 1 ≠ 0 then
        if (localRes r).isOk && reserved r then .error .collectivePreconditionFailed
        else .error .preparationFailed
      else localRes r

section Contracts
variable (calls : Fin k → ExecCall) (bounded : ∀ r, (calls r).Bounded)
include bounded

lemma headers_iff : headersEqual (fun s => (calls s).header) ↔
    CollectiveAgree univ (fun s => (calls s).header) true :=
  headersEqual_iff _ fun r => ExecCall.header_lt (bounded r)

lemma fused_iff {b : ℕ} (bits : Fin k → Fin b → Bool)
    (same : CollectiveAgree univ (fun s => (calls s).header) true) (r : Fin k) :
    fusedBits (fun s => (calls s).words) bits r =
      if ∀ s, (calls s).words = (calls 0).words then
        some fun j => univ.sup' univ_nonempty fun s => indicator (bits s j) else none :=
  fusedBits_spec _ bits (fun r => (bounded r).2)
    (fun r s => congrFun (same.mp rfl r (mem_univ r) s (mem_univ s)) 4) r

omit [NeZero k] bounded in
lemma agree_iff_zero [NeZero k] : CollectiveAgree univ (fun s => (calls s).words) true ↔
    ∀ s, (calls s).words = (calls 0).words := by
  simp only [CollectiveAgree, mem_univ, true_implies, true_iff]
  exact ⟨fun h s => h s 0, fun h s t => (h s).trans (h t).symm⟩

/-- **`AllToAllvExecutionPreflightContract`.** A mismatch wins over a local error, and a local error
over the peers' shared failure. -/
theorem allToAllPreflight_contract (localRes : Fin k → Except TransposePreflightError γ) :
    AllToAllvExecutionPreflightContract (fun s => (calls s).header) (fun s => (calls s).words)
      localRes (allToAllPreflight calls localRes) := by
  have header := headers_iff calls bounded
  refine ⟨fun bad r => ?_, fun _ bad => ?_, fun same _ bad r => ?_, fun same _ eq => ?_⟩
  · exact ite_eq_left (mt header.mp bad)
  · obtain ⟨_, -, h⟩ := collectiveAllValid_false_iff.mp bad; cases h
  · unfold allToAllPreflight
    rw [ite_eq_right (not_not.mpr (header.mpr same)), fused_iff calls bounded _ same,
      ite_eq_right (mt (agree_iff_zero calls).mpr bad)]
  · have step (r : Fin k) : allToAllPreflight calls localRes r =
        if (∀ s, (localRes s).isOk = true) then localRes r else match localRes r with
          | .error e => .error e
          | .ok _ => .error .collectivePreconditionFailed := by
      unfold allToAllPreflight
      rw [ite_eq_right (not_not.mpr (header.mpr same)), fused_iff calls bounded _ same,
        ite_eq_left ((agree_iff_zero calls).mp eq)]
      dsimp only
      simp only [ne_eq, indicator_sup_zero, Bool.not_eq_false']
      by_cases all : ∀ s, (localRes s).isOk = true
      · simp only [all, implies_true, not_true, ite_false, ite_true]
      · simp only [all, not_false_eq_true, ite_true, ite_false]
    constructor
    · exact fun all r => (step r).trans (ite_eq_left fun s => all.mp rfl s (mem_univ s))
    · intro bad r
      obtain ⟨s, -, h⟩ := collectiveAllValid_false_iff.mp bad
      have no : ¬ ∀ s, (localRes s).isOk = true := fun all => by rw [all s] at h; cases h
      rw [step r, ite_eq_right no]
      cases localRes r <;> rfl

/-- The two-bit reduction is the flag-pass outcome of `Preflight`. -/
theorem pointToPointPreflight_eq (localRes : Fin k → Except TransposePreflightError γ)
    (reserved : Fin k → Bool) : pointToPointPreflight calls localRes reserved =
      p2pFlagPassOutcome .collectiveDescriptorMismatch .preparationFailed .preparationFailed
        .collectivePreconditionFailed (fun s => (calls s).header) (fun _ => true)
        (fun s => (calls s).words) localRes reserved := by
  have header := headers_iff calls bounded
  have ready : CollectiveAllValid univ (fun _ : Fin k => true) true :=
      ⟨fun _ _ _ => rfl, fun _ => rfl⟩
  have pass (ok : Fin k → Bool) : flagPass (univ_nonempty (α := Fin k)) ok = true ↔
      ∀ s, ok s = true := by
    rw [flagPass_eq, collectiveValid_iff]; simp
  funext r
  unfold pointToPointPreflight p2pFlagPassOutcome
  by_cases same : CollectiveAgree univ (fun s => (calls s).header) true
  swap
  · rw [ite_eq_left (mt header.mp same), ite_eq_right same]
  rw [ite_eq_right (not_not.mpr (header.mpr same)), ite_eq_left same, ite_eq_left ready,
    fused_iff calls bounded _ same]
  by_cases eq : CollectiveAgree univ (fun s => (calls s).words) true
  swap
  · rw [ite_eq_right (mt (agree_iff_zero calls).mpr eq), ite_eq_right eq]
  rw [ite_eq_left ((agree_iff_zero calls).mp eq), ite_eq_left eq]
  dsimp only
  simp only [ne_eq, Matrix.cons_val_zero, Matrix.cons_val_one, indicator_sup_zero,
    Bool.not_eq_false', pass]
  by_cases all : ∀ s, (localRes s).isOk = true
  · rw [ite_eq_right (not_not.mpr all), ite_eq_left all]
    have mine := all r
    unfold p2pReservationResult
    by_cases slots : ∀ s, ((localRes s).isOk && reserved s) = true
    · rw [ite_eq_right (not_not.mpr slots), ite_eq_left slots]
      have := slots r
      cases h : localRes r <;> simp_all
    · rw [ite_eq_left slots, ite_eq_right slots]
      cases h : localRes r <;> cases reserved r <;> simp_all [Except.isOk, Except.toBool]
  · rw [ite_eq_left all, ite_eq_right all]
    unfold agreePreflightWithPeer
    rw [ite_eq_right (by simpa using all)]
    cases localRes r <;> rfl

/-- **`PointToPointExecutionPreflightContract`.** -/
theorem pointToPointPreflight_contract (localRes : Fin k → Except TransposePreflightError γ)
    (reserved : Fin k → Bool) :
    PointToPointExecutionPreflightContract (fun s => (calls s).header) (fun s => (calls s).words)
      localRes reserved (pointToPointPreflight calls localRes reserved) := by
  rw [pointToPointPreflight_eq calls bounded]
  exact p2p_flagPass_refines_p2pExecutionPreflight ..

/-- With agreeing descriptors, the ranks hold `p2pExecutionPreflightResult`. -/
theorem pointToPointPreflight_result (localRes : Fin k → Except TransposePreflightError γ)
    (reserved : Fin k → Bool) (same : CollectiveAgree univ (fun s => (calls s).header) true)
    (eq : CollectiveAgree univ (fun s => (calls s).words) true) :
    pointToPointPreflight calls localRes reserved =
      p2pExecutionPreflightResult localRes reserved := by
  obtain ⟨-, -, -, h4, h5⟩ := pointToPointPreflight_contract calls bounded localRes reserved
  have ready : CollectiveAllValid univ (fun _ : Fin k => true) true :=
      ⟨fun _ _ _ => rfl, fun _ => rfl⟩
  have unique {peer} {x a b : Fin k → Except TransposePreflightError γ}
      (ha : AsymmetricPreflightContract peer x a) (hb : AsymmetricPreflightContract peer x b) :
      a = b := by
    funext r
    by_cases all : ∀ s, (x s).isOk = true
    · have : CollectiveAllValid univ (fun s => (x s).isOk) true :=
        ⟨fun _ s _ => all s, fun _ => rfl⟩
      rw [ha.1 this, hb.1 this]
    · have : CollectiveAllValid univ (fun s => (x s).isOk) false :=
        ⟨fun h => (by cases h), fun h => absurd (fun s => h s (mem_univ s)) all⟩
      rw [ha.2 this, hb.2 this]
  funext r
  unfold p2pExecutionPreflightResult
  by_cases all : ∀ s, (localRes s).isOk = true
  · rw [ite_eq_left all]
    have h : AsymmetricPreflightContract .collectivePreconditionFailed
        (p2pStage4Result localRes reserved) (pointToPointPreflight calls localRes reserved) := by
      convert h5 same ready eq ⟨fun _ s _ => all s, fun _ => rfl⟩ using 1
      funext r; unfold p2pStage4Result; cases localRes r <;> rfl
    exact congrFun (unique h (agreePreflightWithPeer_satisfies_contract _
      (p2pStage4Result localRes reserved))) r
  · rw [ite_eq_right all]
    exact congrFun (unique (h4 same ready eq
      ⟨fun h => (by cases h), fun h => absurd (fun s => h s (mem_univ s)) all⟩)
      (agreePreflightWithPeer_satisfies_contract _ localRes)) r

/-- When a rank fails its checks or its reservation, each rank reports the error that
`p2pOutcomeToError` gives to the outcome of the overlap protocol. -/
theorem pointToPointPreflight_failure (localRes : Fin k → Except TransposePreflightError γ)
    (reserved : Fin k → Bool) (same : CollectiveAgree univ (fun s => (calls s).header) true)
    (eq : CollectiveAgree univ (fun s => (calls s).words) true)
    (c : PencilSpec.Spec.Array.P2pTransposeContract.Input k)
    (preflight : ∀ r, c.preflight r = (localRes r).isOk)
    (reserve : ∀ r, c.reserve r = ((localRes r).isOk && reserved r))
    (bad : ¬ PencilSpec.Spec.Array.P2pTransposeContract.Admitted c) (r : Fin k) :
    (match pointToPointPreflight calls localRes reserved r with
      | .error e => some e
      | .ok _ => none) = p2pOutcomeToError
        (match localRes r with | .error e => e | .ok _ => .preparationFailed)
        (PencilSpec.Spec.Array.P2pTransposeContract.failure c r) := by
  rw [pointToPointPreflight_result calls bounded localRes reserved same eq]
  refine Eq.trans ?_
    ((p2pExecutionPreflight_projects_to_p2pFailure localRes reserved c preflight reserve bad).2 r)
  cases p2pExecutionPreflightResult localRes reserved r <;> rfl

end Contracts
end Agreement

/-! ## The local preflight -/

/-- `usize::checked_mul` and `usize::checked_add`. -/
def checkedMul (usizeMax a b : ℕ) : Option ℕ := if a * b ≤ usizeMax then some (a * b) else none
def checkedAdd (usizeMax a b : ℕ) : Option ℕ := if a + b ≤ usizeMax then some (a + b) else none

/-- `checked_mpi_count`. -/
def checkedCount (usizeMax countMax : ℕ) (mode : TransportMode) (count disp : ℕ) : Option ℕ :=
  if count > countMax then none
  else if mode = .allToAllv ∧ disp > countMax then none
  else (checkedAdd usizeMax count disp).map fun _ => count

/-- One turn of `workspace_requirements_for_peers`. -/
def requirementsStep (usizeMax countMax : ℕ) (mode : TransportMode) (batch : ℕ) (acc : ℕ × ℕ)
    (seg : PeerSpatialSegment) : Option (ℕ × ℕ) := do
  let sendCount ← checkedMul usizeMax seg.sendSpatialLen batch
  let recvCount ← checkedMul usizeMax seg.recvSpatialLen batch
  let sendDisp ← checkedMul usizeMax seg.sendSpatialDisp batch
  let recvDisp ← checkedMul usizeMax seg.recvSpatialDisp batch
  let _ ← checkedCount usizeMax countMax mode sendCount sendDisp
  let _ ← checkedCount usizeMax countMax mode recvCount recvDisp
  let sendLen ← checkedAdd usizeMax acc.1 sendCount
  let recvLen ← checkedAdd usizeMax acc.2 recvCount
  return (sendLen, recvLen)

/-- `workspace_requirements_for_peers`; `None` is `CountOverflow`. -/
def requirements (usizeMax countMax : ℕ) (mode : TransportMode) (peers : List PeerSpatialSegment)
    (batch : ℕ) : Option (ℕ × ℕ) :=
  peers.foldlM (requirementsStep usizeMax countMax mode batch) (0, 0)

/-- The scaled counts and the check of one direction. -/
lemma checkedCount_isSome (usizeMax countMax : ℕ) (mode : TransportMode) (len disp batch : ℕ) :
    (len * batch ≤ usizeMax ∧ disp * batch ≤ usizeMax ∧
      (checkedCount usizeMax countMax mode (len * batch) (disp * batch)).isSome) ↔
      scaledSegmentValid usizeMax countMax mode len disp batch = true := by
  unfold checkedCount checkedAdd scaledSegmentValid
  simp only [decide_eq_true_eq]
  by_cases h1 : len * batch > countMax
  · rw [ite_eq_left h1]; simp only [Option.isSome_none]
    exact ⟨fun h => (by simp at h), fun h => absurd h.2.2.2.1 (not_le.mpr h1)⟩
  rw [ite_eq_right h1]
  by_cases h2 : mode = .allToAllv ∧ disp * batch > countMax
  · rw [ite_eq_left h2]; simp only [Option.isSome_none]
    exact ⟨fun h => (by simp at h), fun h => absurd (h.2.2.2.2 h2.1) (not_le.mpr h2.2)⟩
  rw [ite_eq_right h2]
  have h2' : mode = .allToAllv → disp * batch ≤ countMax := fun h => not_lt.mp fun g => h2 ⟨h, g⟩
  by_cases h3 : len * batch + disp * batch ≤ usizeMax
  · simp only [ite_eq_left h3, Option.map_some, Option.isSome_some, and_true]
    exact ⟨fun h => ⟨h.1, h.2, h3, not_lt.mp h1, h2'⟩, fun h => ⟨h.1, h.2.1⟩⟩
  · simp only [ite_eq_right h3, Option.map_none, Option.isSome_none]
    exact ⟨fun h => (by simp at h), fun h => absurd h.2.2.1 h3⟩

lemma requirementsStep_eq (usizeMax countMax : ℕ) (mode : TransportMode) (batch : ℕ) (acc : ℕ × ℕ)
    (seg : PeerSpatialSegment) : requirementsStep usizeMax countMax mode batch acc seg =
      workspaceRequirementsStep usizeMax countMax mode batch acc seg := by
  have send := checkedCount_isSome usizeMax countMax mode seg.sendSpatialLen seg.sendSpatialDisp
      batch
  have recv := checkedCount_isSome usizeMax countMax mode seg.recvSpatialLen seg.recvSpatialDisp
      batch
  unfold requirementsStep workspaceRequirementsStep checkedMul
  simp only [Option.bind_eq_bind, Option.pure_def, Bool.and_eq_true, decide_eq_true_eq, ← send,
      ← recv]
  by_cases h1 : seg.sendSpatialLen * batch ≤ usizeMax
  swap
  · simp [h1]
  by_cases h2 : seg.recvSpatialLen * batch ≤ usizeMax
  swap
  · simp [h1, h2]
  by_cases h3 : seg.sendSpatialDisp * batch ≤ usizeMax
  swap
  · simp [h1, h2, h3]
  by_cases h4 : seg.recvSpatialDisp * batch ≤ usizeMax
  swap
  · simp [h1, h2, h3, h4]
  simp only [h1, h2, h3, h4, ite_true, Option.bind_some, true_and]
  cases checkedCount usizeMax countMax mode (seg.sendSpatialLen * batch)
      (seg.sendSpatialDisp * batch)
  · simp
  cases checkedCount usizeMax countMax mode (seg.recvSpatialLen * batch)
      (seg.recvSpatialDisp * batch)
  · simp
  unfold checkedAdd
  by_cases h5 : acc.1 + seg.sendSpatialLen * batch ≤ usizeMax
  swap
  · simp [h5]
  by_cases h6 : acc.2 + seg.recvSpatialLen * batch ≤ usizeMax <;> simp [h5, h6]

theorem requirements_eq_spec (usizeMax countMax : ℕ) (mode : TransportMode)
    (peers : List PeerSpatialSegment) (batch : ℕ) :
    requirements usizeMax countMax mode peers batch =
      workspaceRequirementsSpec usizeMax countMax mode peers batch := by
  unfold requirements workspaceRequirementsSpec
  congr 1
  funext acc seg
  exact requirementsStep_eq ..

/-- One peer of the plan, with the partition of its counts and the bounds of its regions. -/
def peerChecks (usizeMax countMax : ℕ) (mode : TransportMode) (extent batch count : ℕ)
    (req : ℕ × ℕ) (p : PlanPeerDescriptor) : Except TransposePreflightError Unit :=
  if p.peerRank ≥ count ∨ p.peerCoord ≥ extent then .error .preparationFailed
  else match checkedMul usizeMax p.seg.sendSpatialLen batch,
      checkedMul usizeMax p.seg.recvSpatialLen batch,
      checkedMul usizeMax p.seg.sendSpatialDisp batch,
      checkedMul usizeMax p.seg.recvSpatialDisp batch with
    | some sc, some rc, some sd, some rd =>
      match checkedCount usizeMax countMax mode sc sd,
          checkedCount usizeMax countMax mode rc rd with
      | some _, some _ =>
        if sc + sd > req.1 ∨ rc + rd > req.2 then .error .preparationFailed else .ok ()
      | _, _ => .error .countOverflow
    | _, _, _, _ => .error .countOverflow

/-- What `prepare_common` reads besides the plan. `cached` is `ExchangeCounts::validated`: the extra
count and the two storage lengths of the last call that passed. -/
structure Common where
  usizeMax : ℕ
  countMax : ℕ
  mode : TransportMode
  peers : List PlanPeerDescriptor
  extent : ℕ
  batch : ℕ
  sourceLen : ℕ
  destinationLen : ℕ
  cached : Option (ℕ × ℕ × ℕ)
  workspace : WorkspaceLengths
  /-- Whether `ExchangeCounts::reset` can allocate. -/
  allocates : Bool

/-- `ensure_workspace`: lengths, not capacities. -/
def ensureWorkspace (req : ℕ × ℕ) (ws : WorkspaceLengths) : Except TransposePreflightError Unit :=
  if ws.sendLen < req.1 ∨ ws.recvLen < req.2 then
    .error (.workspaceTooSmall req.1 ws.sendLen req.2 ws.recvLen)
  else .ok ()

/-- The path of `prepare_common` without a cached key. -/
def prepareFull (c : Common) : Except TransposePreflightError (ℕ × ℕ) :=
  match requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
  | none => .error .countOverflow
  | some req =>
    (ensureWorkspace req c.workspace).bind fun _ =>
    if !c.allocates then .error .preparationFailed
    else match c.peers.findSome? fun p =>
        match peerChecks c.usizeMax c.countMax c.mode c.extent c.batch c.peers.length req p with
        | .error e => some e
        | .ok _ => none with
      | some e => .error e
      | none =>
        if req.1 ≠ c.sourceLen ∨ req.2 ≠ c.destinationLen then .error .preparationFailed
        else if (c.peers.map fun p => p.seg.sendSpatialLen * c.batch).sum ≠ c.sourceLen ∨
            (c.peers.map fun p => p.seg.recvSpatialLen * c.batch).sum ≠ c.destinationLen then
          .error .preparationFailed
        else if ∃ p ∈ c.peers, p.regionBoundsOk = false then .error .preparationFailed
        else .ok req

/-- `prepare_common`. A key that passed before skips everything but the workspace check. -/
def prepareCommon (c : Common) : Except TransposePreflightError (ℕ × ℕ) :=
  if c.cached = some (c.batch, c.sourceLen, c.destinationLen) then
    (ensureWorkspace (c.sourceLen, c.destinationLen) c.workspace).map fun _ =>
      (c.sourceLen, c.destinationLen)
  else prepareFull c

/-- `ExchangeCounts::validated` after `prepare_common`. A hit, and an error before `reset`, keep it;
`reset` clears it, and a full pass stores the new key. -/
def cacheAfter (c : Common) : Option (ℕ × ℕ × ℕ) :=
  if c.cached = some (c.batch, c.sourceLen, c.destinationLen) then c.cached
  else match requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
    | none => c.cached
    | some req =>
      match ensureWorkspace req c.workspace with
      | .error _ => c.cached
      | .ok _ => match prepareFull c with
        | .error _ => none
        | .ok _ => some (c.batch, c.sourceLen, c.destinationLen)

/-- The plan and storage of a call: the peers cover both local boxes, and the storage has one batch
of every spatial point. -/
structure Common.WellFormed (c : Common) : Prop where
  peers : ∃ sourceSpatial destinationSpatial coord,
    WellFormedPlanPeers c.extent sourceSpatial destinationSpatial coord c.peers ∧
      c.sourceLen = sourceSpatial * c.batch ∧ c.destinationLen = destinationSpatial * c.batch
  /-- The cached key was stored by a call that passed `prepareFull`. -/
  cached : ∀ key, c.cached = some key → ∃ req,
    requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) key.1 = some req

/-- `prepare_common` keeps the invariant of the cached key: it was stored by a call that passed. -/
theorem cacheAfter_wellFormed (c : Common)
    (cached : ∀ key, c.cached = some key → ∃ req,
      requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) key.1 = some req) :
    ∀ key, cacheAfter c = some key → ∃ req,
      requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) key.1 = some req := by
  intro key h
  unfold cacheAfter at h
  split at h
  · exact cached key h
  · split at h
    · exact cached key h
    · rename_i req hreq
      split at h
      · exact cached key h
      · split at h
        · cases h
        · obtain rfl := Option.some.inj h
          exact ⟨req, hreq⟩

lemma ensureWorkspace_eq (req : ℕ × ℕ) (ws : WorkspaceLengths) :
    ensureWorkspace req ws = if ¬ WorkspaceSufficient req ws then
      .error (.workspaceTooSmall req.1 ws.sendLen req.2 ws.recvLen) else .ok () := by
  unfold ensureWorkspace WorkspaceSufficient
  congr 1
  exact propext (by omega)

/-- After the requirements pass, no later check of a well-formed plan fails except the allocation of
the count vectors. A cached call does not allocate. -/
theorem prepareCommon_eq_spec (c : Common) (wf : c.WellFormed) :
    prepareCommon c = workspaceAndCountsPreflight c.usizeMax c.countMax c.mode c.peers c.batch
      c.workspace
      (c.allocates || decide (c.cached = some (c.batch, c.sourceLen, c.destinationLen))) := by
  obtain ⟨sourceSpatial, destinationSpatial, coord, plan, src, dst⟩ := wf.peers
  have facts (req : ℕ × ℕ) (h : workspaceRequirementsSpec c.usizeMax c.countMax c.mode
      (c.peers.map (·.seg)) c.batch = some req) :=
    wellFormedPlanPeers_discharges_postCountsChecks c.usizeMax c.countMax c.extent sourceSpatial
      destinationSpatial coord c.batch c.sourceLen c.destinationLen req.1 req.2 c.mode c.peers plan
      src dst h
  unfold prepareCommon workspaceAndCountsPreflight
  by_cases hit : c.cached = some (c.batch, c.sourceLen, c.destinationLen)
  · obtain ⟨req, hreq⟩ := wf.cached _ hit
    rw [requirements_eq_spec] at hreq
    obtain ⟨-, -, -, h1, h2, -⟩ := facts req hreq
    rw [ite_eq_left hit, hreq, ensureWorkspace_eq]
    have : (c.sourceLen, c.destinationLen) = req := Prod.ext h1.symm h2.symm
    rw [this]
    by_cases enough : WorkspaceSufficient req c.workspace
    · simp [enough, hit, Except.map]
      exact fun _ => this
    · simp [enough, Except.map]
  · rw [ite_eq_right hit]
    unfold prepareFull
    rw [requirements_eq_spec]
    cases hreq : workspaceRequirementsSpec c.usizeMax c.countMax c.mode (c.peers.map (·.seg))
        c.batch with
    | none => rfl
    | some req =>
      obtain ⟨ranks, -, valid, h1, h2, h3, h4, regions⟩ := facts req hreq
      dsimp only
      rw [ensureWorkspace_eq]
      by_cases enough : WorkspaceSufficient req c.workspace
      swap
      · rw [ite_eq_left enough, ite_eq_left enough]; rfl
      rw [ite_eq_right (not_not.mpr enough), ite_eq_right (not_not.mpr enough)]
      simp only [Except.bind, hit, decide_false, Bool.or_false]
      cases ha : c.allocates
      · rfl
      have peers : (c.peers.findSome? fun p =>
          match peerChecks c.usizeMax c.countMax c.mode c.extent c.batch c.peers.length req p with
          | .error e => some e
          | .ok _ => none) = none := by
        rw [List.findSome?_eq_none_iff]
        intro p hp
        obtain ⟨r1, r2⟩ := ranks p hp
        obtain ⟨v1, v2, v3, v4⟩ := valid p hp
        simp only [scaledSegmentValid, decide_eq_true_eq] at v1 v2
        have : peerChecks c.usizeMax c.countMax c.mode c.extent c.batch c.peers.length req p =
            .ok () := by
          unfold peerChecks checkedMul checkedCount checkedAdd
          have d1 : ¬ (c.mode = .allToAllv ∧ p.seg.sendSpatialDisp * c.batch > c.countMax) :=
            fun h => absurd (v1.2.2.2.2 h.1) (not_le.mpr h.2)
          have d2 : ¬ (c.mode = .allToAllv ∧ p.seg.recvSpatialDisp * c.batch > c.countMax) :=
            fun h => absurd (v2.2.2.2.2 h.1) (not_le.mpr h.2)
          rw [ite_eq_right (by omega)]
          simp only [v1.1, v1.2.1, v1.2.2.1, v2.1, v2.2.1, v2.2.2.1, ite_true, d1, d2, ite_false,
            not_lt.mpr v1.2.2.2.1, not_lt.mpr v2.2.2.2.1, gt_iff_lt, Option.map_some]
          exact ite_eq_right (by omega)
        rw [this]
      rw [peers]
      simp only [Bool.not_true, Bool.false_eq_true, ite_false, h1, h2, h3, h4, ne_eq, not_true,
        or_self]
      exact ite_eq_right fun ⟨p, hp, bad⟩ => by rw [regions p hp] at bad; cases bad

/-- `prepare_execution`: the source layout, the destination layout, then the extra shapes. The
identifiers stand for the layouts that `same_layout` compares. -/
def prepareViews (c : Common) (planSource planDestination source destination : ℕ)
    (srcExtra dstExtra : List ℕ) : Except TransposePreflightError (ℕ × ℕ) :=
  if ¬ source = planSource then .error .sourceLayoutMismatch
  else if ¬ destination = planDestination then .error .destinationLayoutMismatch
  else if srcExtra ≠ dstExtra then .error .extraShapeMismatch
  else prepareCommon c

/-- `prepare_in_place`: `active_index` rejects a poisoned array, then the active layout and the
registered destination are checked. -/
def prepareInPlace (c : Common) (planSource : ℕ) (active : Option ℕ) (registered : Bool) :
    Except TransposePreflightError (ℕ × ℕ) :=
  match active with
  | none => .error .poisoned
  | some source =>
    if ¬ source = planSource then .error .sourceLayoutMismatch
    else if !registered then .error .destinationLayoutMismatch
    else prepareCommon c

theorem prepareViews_eq_spec (c : Common) (wf : c.WellFormed)
    (planSource planDestination source destination : ℕ) (srcExtra dstExtra : List ℕ) :
    prepareViews c planSource planDestination source destination srcExtra dstExtra =
      transposeViewsLocalPreflight c.usizeMax c.countMax c.mode c.peers planSource planDestination
        source destination srcExtra dstExtra c.batch c.workspace
        (c.allocates || decide (c.cached = some (c.batch, c.sourceLen, c.destinationLen))) := by
  unfold prepareViews transposeViewsLocalPreflight
  rw [prepareCommon_eq_spec c wf]
  simp only [bne_iff_ne, ne_eq]

theorem prepareInPlace_eq_spec (c : Common) (wf : c.WellFormed) (planSource source : ℕ)
    (poisoned registered : Bool) :
    prepareInPlace c planSource (if poisoned then none else some source) registered =
      transposeInPlaceLocalPreflight c.usizeMax c.countMax c.mode c.peers planSource source poisoned
        registered c.batch c.workspace
        (c.allocates || decide (c.cached = some (c.batch, c.sourceLen, c.destinationLen))) := by
  unfold prepareInPlace transposeInPlaceLocalPreflight
  rw [prepareCommon_eq_spec c wf]
  cases poisoned <;> simp [bne_iff_ne]

end PencilSpec.Algorithm.Array.TransposePreflight
