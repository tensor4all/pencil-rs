import PencilSpec.Impl.Fft.FftRoute.Words
import PencilSpec.Impl.Array.HeaderGateRefinement

/-! The FFT constructor's fixed header MAX and scalar validity MIN. The two
MPI operators act on different types and counts; neither is a vote on the error code. -/
namespace PencilSpec.Impl.Fft.PlanBuildAgreement

open Aeneas Aeneas.Std Result Finset
open Classical (propDecidable)
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Array.Preflight (complement indicator)
open PencilSpec.Algorithm.Fft.PlanBuild
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry (Agreed agreed_iff countWord)
local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.Fft.FftRoute.Words (plan_header_words_planWords_final)
open PencilSpec.Impl.Array.HeaderGateRefinement (inf'_cast sup'_cast)

variable {n : Nat} [NeZero n]

/-- `collective_valid` sends one signed 32-bit validity flag, not an error code. -/
def flagWord (b : Bool) : Std.I32 := IScalar.cast_fromBool .I32 b

lemma flagWord_val (b : Bool) : (flagWord b).val = (indicator b : Int) := by
  cases b <;> rfl

lemma gateWord (b : Bool) : plan_gate_word b = ok (flagWord b) := by
  cases b <;> rfl

lemma gatePassed (minimum : Std.I32) :
    plan_gate_passed minimum = ok (decide (minimum.val ≠ 0)) := by
  by_cases h : minimum.val = 0
  · have hzero : minimum = 0#i32 := IScalar.eq_of_val_eq (by simpa using h)
    subst minimum
    rfl
  · have hb : (minimum != 0#i32) = true := by
      rw [bne_iff_ne]
      intro hzero
      exact h (by rw [hzero]; rfl)
    simp [plan_gate_passed, hb, h]

lemma collectiveMin (sem : MpiSemantics n) (flags : Fin n → Bool) (r : Fin n)
    (minimum : Std.I32) (mpi : [minimum.val] =
      sem.allreduceMin (fun s => [(flagWord (flags s)).val]) r) :
    plan_gate_passed minimum = ok (decide (∀ s, flags s = true)) := by
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl)] at mpi
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true,
    flagWord_val] at mpi
  change minimum.val = univ.inf' univ_nonempty (fun s => (indicator (flags s) : Int)) at mpi
  rw [gatePassed, mpi, inf'_cast (fun s => indicator (flags s))]
  apply congrArg ok
  apply decide_eq_decide.mpr
  simp only [Int.natCast_ne_zero]
  rw [show (univ.inf' univ_nonempty (fun s => indicator (flags s)) ≠ 0) ↔
      1 ≤ univ.inf' univ_nonempty (fun s => indicator (flags s)) by omega, le_inf'_iff]
  simp only [mem_univ, true_implies]
  apply forall_congr'
  intro s
  cases flags s <;> decide

/-- The wrapper keeps the local result on success, and on failure substitutes the
shared precondition error only if the local result was `Ok`. -/
def receiveResult {α : Type} (passed : Std.I32 → Result Bool)
    (minimum : Std.I32) (localResult : Except FftError α) : Result (Except FftError α) := do
  let pass ← passed minimum
  ok (if pass then localResult else .error (match localResult with
    | .ok _ => .otherPreflight
    | .error e => e))

omit [NeZero n] in
lemma allPassed {α : Type} (localResult : Fin n → Except FftError α) :
    (∀ s, (localResult s).isOk = true) ↔ ∀ s, ∃ a, localResult s = .ok a := by
  apply forall_congr'
  intro s
  cases localResult s <;> simp [Except.isOk, Except.toBool]

/-- The observed result of `agree_result`, including the rank's original success value or error. -/
theorem agreeResult_final {α : Type} (sem : MpiSemantics n) (localResult : Fin n → Except FftError α)
    (r : Fin n) :
    (∀ s, plan_gate_word (localResult s).isOk = ok (flagWord (localResult s).isOk)) ∧
    ∀ minimum : Std.I32, [minimum.val] =
      sem.allreduceMin (fun s => [(flagWord (localResult s).isOk).val]) r →
      receiveResult plan_gate_passed minimum (localResult r) = ok (agreeResult localResult r) := by
  classical
  refine ⟨fun _ => gateWord _, fun minimum mpi => ?_⟩
  unfold receiveResult agreeResult
  rw [collectiveMin _ (fun s => (localResult s).isOk) _ _ mpi, Aeneas.Std.bind_ok]
  by_cases h : ∀ s, (localResult s).isOk = true
  · simp [h, (allPassed localResult).mp h]
  · have bad : ¬ ∀ s, ∃ a, localResult s = .ok a := fun good =>
      h ((allPassed localResult).mpr good)
    simp only [h, bad, decide_false, Bool.false_eq_true, ite_false]
    cases localResult r <;> rfl

/-- `agree_result` when the rank-local work either returns unit or a resource fault. -/
theorem agreeFault_final (sem : MpiSemantics n) (fault : Fin n → Option FftError) (r : Fin n) :
    let localResult := fun s => match fault s with
      | some e => (Except.error e : Except FftError Unit)
      | none => .ok ()
    (∀ s, plan_gate_word (localResult s).isOk = ok (flagWord (localResult s).isOk)) ∧
    ∀ minimum : Std.I32, [minimum.val] =
      sem.allreduceMin (fun s => [(flagWord (localResult s).isOk).val]) r →
      receiveResult plan_gate_passed minimum (localResult r) = ok (agreeFault fault r) :=
  agreeResult_final sem _ r

/-- On a failed agreement, Rust reports the local rejection even if another rank
has a different rejection; a locally successful rank reports the peer failure. -/
theorem reported_final {α : Type} (sem : MpiSemantics n) (localResult : Fin n → Except FftError α)
    (r : Fin n) (bad : ∃ s e, localResult s = .error e) :
    (∀ s, plan_gate_word (localResult s).isOk = ok (flagWord (localResult s).isOk)) ∧
    ∀ minimum : Std.I32, [minimum.val] =
      sem.allreduceMin (fun s => [(flagWord (localResult s).isOk).val]) r →
      receiveResult plan_gate_passed minimum (localResult r) = ok (.error (reported (localResult r))) := by
  obtain ⟨sent, read⟩ := agreeResult_final sem localResult r
  refine ⟨sent, fun minimum mpi => ?_⟩
  rw [read minimum mpi, agreeResult_error bad r]
  cases localResult r <;> rfl

/-- Deserialize the one received validity flag. Under the MIN contract its only
possible values are 0 and 1. -/
def minReply (sem : MpiSemantics n) (flags : Fin n → Bool) (r : Fin n) : Std.I32 :=
  flagWord (sem.allreduceMin (fun s => [(flagWord (flags s)).val]) r != [0])

lemma minReply_wire (sem : MpiSemantics n) (flags : Fin n → Bool) (r : Fin n) :
    [(minReply sem flags r).val] = sem.allreduceMin (fun s => [(flagWord (flags s)).val]) r := by
  have mpi := sem.allreduceMin_lanes 1 (fun s => [(flagWord (flags s)).val]) (fun _ => rfl) r
  have one : sem.allreduceMin (fun s => [(flagWord (flags s)).val]) r =
      [((univ.inf' univ_nonempty (fun s => indicator (flags s)) : Nat) : Int)] := by
    rw [mpi]
    change [univ.inf' univ_nonempty (fun s => (flagWord (flags s)).val)] = _
    simp only [flagWord_val, inf'_cast]
  have hle : univ.inf' univ_nonempty (fun s => indicator (flags s)) ≤ 1 :=
    (univ.inf'_le _ (mem_univ (0 : Fin n))).trans (by cases flags 0 <;> decide)
  have hcases : univ.inf' univ_nonempty (fun s => indicator (flags s)) = 0 ∨
      univ.inf' univ_nonempty (fun s => indicator (flags s)) = 1 := by omega
  unfold minReply
  rw [one]
  rcases hcases with h | h <;> rw [h] <;> rfl

/-- Compose one matched MPI MIN with the rank-local consumer. -/
def agreeViaMin {α : Type} (sem : MpiSemantics n) (localResult : Fin n → Except FftError α)
    (r : Fin n) : Result (Except FftError α) :=
  receiveResult plan_gate_passed (minReply sem (fun s => (localResult s).isOk) r) (localResult r)

lemma agreeViaMin_eq {α : Type} (sem : MpiSemantics n) (localResult : Fin n → Except FftError α)
    (r : Fin n) : agreeViaMin sem localResult r = ok (agreeResult localResult r) :=
  (agreeResult_final sem localResult r).2 _ (minReply_wire sem _ r)

/-- The split input of one MAX: the original words, then their 64-bit complements. -/
def paired {lanes : Nat} (words : Fin lanes → Nat) : List Int :=
  (List.ofFn fun i => (words i : Int)) ++ List.ofFn fun i => (complement 64 (words i) : Int)

/-- The receiver compares each maximum to the complement of the corresponding
complemented maximum. Every comparison in the chunk is on the same reduced buffer. -/
def pairedAccepted (lanes : Nat) (reduced : List Int) : Bool :=
  decide (∀ i : Fin lanes, reduced.getD i 0 =
    (complement 64 (reduced.getD (lanes + i) 0).toNat : Int))

lemma pairedMax (sem : MpiSemantics n) {lanes : Nat} (words : Fin n → Fin lanes → Nat)
    (r : Fin n) (reduced : List Int) (mpi : reduced = sem.allreduceMax (fun s => paired (words s)) r) :
    pairedAccepted lanes reduced = decide (∀ i : Fin lanes,
      univ.sup' univ_nonempty (fun s => words s i) = complement 64
        (univ.sup' univ_nonempty (fun s => complement 64 (words s i)))) := by
  rw [sem.allreduceMax_lanes (lanes + lanes) _ (fun s => by simp [paired])] at mpi
  unfold pairedAccepted
  apply decide_eq_decide.mpr
  apply forall_congr'
  intro i
  have maxLane (j : Nat) (hj : j < lanes + lanes) : reduced.getD j 0 =
      univ.sup' univ_nonempty (fun s => (paired (words s)).getD j 0) := by
    rw [mpi, List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hj, Option.getD_some]
  have left (s : Fin n) : (paired (words s)).getD i.val 0 = (words s i : Int) := by
    simp [paired, List.getD_eq_getElem?_getD, List.getElem?_append_left, i.isLt]
  have right (s : Fin n) : (paired (words s)).getD (lanes + i.val) 0 =
      (complement 64 (words s i) : Int) := by
    simp [paired, List.getD_eq_getElem?_getD, i.isLt]
  rw [maxLane i.val (by omega), maxLane (lanes + i.val) (by omega)]
  simp only [left, right, sup'_cast, Int.toNat_natCast, Int.natCast_inj]

/-- The five words of this invocation, including the unknown-length sentinel. -/
def headerWords (op : Std.U64) (N M : Std.Usize) (len : Option Std.Usize) : Fin 5 → Nat :=
  ![6, op.val, countWord N.val, countWord M.val,
    (len.map fun l => countWord l.val).getD (2 ^ 64 - 1)]

/-- `agree_plan_header` agrees five fixed lanes before doing anything with a
variable-size descriptor. It also detects different operation words or raw counts.
The fixed operation and count case below specializes this to the constructor. -/
theorem headerWire (sem : MpiSemantics n) (op : Fin n → Std.U64) (N M : Fin n → Std.Usize)
    (len : Fin n → Option Std.Usize) (r : Fin n) :
    ∃ header : Fin n → Aeneas.Std.Array Std.U64 5#usize,
    (∀ s, plan_header_words (op s) (N s) (M s) (len s) = ok (header s) ∧
      (header s).val.map (·.val) = List.ofFn (headerWords (op s) (N s) (M s) (len s))) ∧
    ∀ reduced, reduced = sem.allreduceMax (fun s => paired
      (headerWords (op s) (N s) (M s) (len s))) r →
      pairedAccepted 5 reduced = decide (Agreed fun s => headerWords (op s) (N s) (M s) (len s)) := by
  have h (s : Fin n) := plan_header_words_planWords_final (op s) (N s) (M s) (len s)
  choose header hrun hval _ using h
  refine ⟨header, fun s => ⟨hrun s, ?_⟩, ?_⟩
  · rw [hval s]
    simp [headerWords, List.ofFn_succ]
  · intro reduced mpi
    exact pairedMax sem _ r reduced mpi

/-- At the plan or preparation phase, the wrapper uses the same const counts and
operation on every rank, and passes the checked descriptor length. `false` maps to
`CollectiveDescriptorMismatch`, as distinct from a scalar MIN's peer failure. -/
theorem HeaderAgreesOp_final {N M : Nat} (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (op : Std.U64) (dim grid : Std.Usize) (len : Fin n → Option Std.Usize)
    (hdim : dim.val = N) (hgrid : grid.val = M)
    (hlen : ∀ s, ((len s).map fun v => countWord v.val).getD (2 ^ 64 - 1) =
      countWord (2 * N + M + (calls s).extra.length + 13)) (r : Fin n) :
    ∃ header : Fin n → Aeneas.Std.Array Std.U64 5#usize,
    (∀ s, plan_header_words op dim grid (len s) = ok (header s) ∧
      (header s).val.map (·.val) = List.ofFn (headerWords op dim grid (len s))) ∧
    ∀ reduced, reduced = sem.allreduceMax (fun s => paired (headerWords op dim grid (len s))) r →
      (if pairedAccepted 5 reduced then (.ok () : Except FftError Unit) else .error .otherPreflight) =
        @ite _ (HeaderAgreesOp calls op.val) (inferInstanceAs (Decidable (Agreed _)))
          (.ok ()) (.error .otherPreflight) := by
  obtain ⟨header, hw, hmax⟩ := headerWire sem (fun _ => op) (fun _ => dim) (fun _ => grid) len r
  refine ⟨header, hw, fun reduced mpi => ?_⟩
  have hwords : (fun s => headerWords op dim grid (len s)) = fun s =>
      ![6, op.val, countWord N, countWord M, countWord (2 * N + M + (calls s).extra.length + 13)] := by
    funext s
    simp only [headerWords, hdim, hgrid, hlen]
  rw [hmax reduced mpi, hwords]
  unfold HeaderAgreesOp
  split_ifs <;> simp_all

/-- `OPERATION_PLAN` is the first operation of `build_core`. -/
theorem HeaderAgrees_final {N M : Nat} (sem : MpiSemantics n) (calls : Fin n → Call N M)
    (dim grid : Std.Usize) (len : Fin n → Option Std.Usize)
    (hdim : dim.val = N) (hgrid : grid.val = M)
    (hlen : ∀ s, ((len s).map fun v => countWord v.val).getD (2 ^ 64 - 1) =
      countWord (2 * N + M + (calls s).extra.length + 13)) (r : Fin n) :
    ∃ header : Fin n → Aeneas.Std.Array Std.U64 5#usize,
    (∀ s, plan_header_words 138#u64 dim grid (len s) = ok (header s) ∧
      (header s).val.map (·.val) = List.ofFn (headerWords 138#u64 dim grid (len s))) ∧
    ∀ reduced, reduced = sem.allreduceMax (fun s => paired (headerWords 138#u64 dim grid (len s))) r →
      (if pairedAccepted 5 reduced then (.ok () : Except FftError Unit) else .error .otherPreflight) =
        @ite _ (HeaderAgrees calls) (inferInstanceAs (Decidable (Agreed _)))
          (.ok ()) (.error .otherPreflight) :=
  HeaderAgreesOp_final sem calls 138#u64 dim grid len hdim hgrid hlen r

end PencilSpec.Impl.Fft.PlanBuildAgreement
