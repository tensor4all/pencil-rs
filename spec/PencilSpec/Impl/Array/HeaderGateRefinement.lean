import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Preflight
import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.PreflightKernelRefinement

/-!
# Header and gate agreements composed under `MpiSemantics`

The two blocking agreements every array protocol starts with, from the words each rank sends to
the decision each rank takes, with the MPI reduction in between supplied by
`PencilSpec.Algorithm.MpiSemantics`:

- header (`preflight.rs` `agree_header` -> `reduce_max_with_prefix`): every rank writes
  `[header, !header]` with `expand_for_max`, one `MPI_Allreduce(MAX)` over the 10 `u64` words, and
  `paired_max_agrees` on the reduced words. `headerAgrees_final` and `headersEqual_composed_final`
  state the decision for every set of headers.
- gate (`preflight.rs` `gate`, used by `collective_valid` and `agree_preflight`): every rank sends
  `gate_word local_ok`, one `MPI_Allreduce(MIN)` over one `i32`, and `gate_outcome` on the reduced
  word. `collectiveValid_final` states the outcome; `agree_final` and `agreePreflight_final` add
  `agree_preflight`'s match on it (`agreeResult`, error mapping).

Each final quantifies over the buffer MPI fills (`reduced`), constrained only by the
`MpiSemantics` field for the call the wrapper issues; the call's operator, type and count are the
wrapper's program order (`CollectiveProtocol.Plan.header`, `Plan.gate`).
-/

namespace PencilSpec.Impl.Array.HeaderGateRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.Array.PreflightKernelRefinement

variable {k : ℕ} [NeZero k]

/-- The integers an `MPI_UINT64_T` buffer carries. -/
def wire (s : Slice Std.U64) : List ℤ := s.val.map fun x => (x.val : ℤ)

lemma wire_getD (s : Slice Std.U64) (i : ℕ) : (wire s).getD i 0 = ((s.val[i]!).val : ℤ) := by
  unfold wire
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
  cases s.val[i]? <;> rfl

lemma wire_length (s : Slice Std.U64) : (wire s).length = s.length := by simp [wire, Slice.length]

lemma sup'_cast (f : Fin k → ℕ) :
    univ.sup' univ_nonempty (fun s => (f s : ℤ)) = ((univ.sup' univ_nonempty f : ℕ) : ℤ) :=
  (apply_sup'_eq_sup'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_max a b)).symm

lemma inf'_cast (f : Fin k → ℕ) :
    univ.inf' univ_nonempty (fun s => (f s : ℤ)) = ((univ.inf' univ_nonempty f : ℕ) : ℤ) :=
  (apply_inf'_eq_inf'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_min a b)).symm

/-! ## Gate kernels -/

/-- `gate_word` sends the indicator of the local check. -/
theorem gate_word_spec (b : Bool) :
    ∃ w : Std.I32, gate_word b = ok w ∧ w.val = (indicator b : ℤ) := by
  refine ⟨IScalar.cast_fromBool .I32 b, rfl, ?_⟩
  cases b <;> simp [IScalar.cast_fromBool, indicator] <;> rfl

/-- `gate_outcome` passes on a nonzero minimum; otherwise a rank whose own check passed reports
its peer's failure. -/
theorem gate_outcome_spec (b : Bool) (m : Std.I32) :
    gate_outcome b m =
      ok (if m.val ≠ 0 then .Proceed else if b then .PeerFailed else .LocalFailed) := by
  unfold gate_outcome
  by_cases hm : m.val = 0
  · have : m = 0#i32 := IScalar.eq_of_val_eq (by simpa using hm)
    subst this
    cases b <;> rfl
  · have : (m != 0#i32) = true := by
      rw [bne_iff_ne]; intro h; exact hm (by rw [h]; rfl)
    simp [this, hm]

/-- The MIN gate on rank `r` from end to end: every rank sends `gate_word` of its flag, MPI
returns the minimum, and `gate_outcome` passes exactly when `collectiveValid` holds. -/
theorem gate_composed (sem : MpiSemantics k) (flags : Fin k → Bool) (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (flags s) = ok (word s)) ∧
      ∀ reduced : Std.I32, [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        gate_outcome (flags r) reduced =
          ok (if collectiveValid (R := univ) univ_nonempty flags then .Proceed
            else if flags r then .PeerFailed else .LocalFailed) := by
  choose word hword hval using fun s => gate_word_spec (flags s)
  refine ⟨word, hword, fun reduced hred => ?_⟩
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl)] at hred
  have hmin : reduced.val = ((univ.inf' univ_nonempty fun s => indicator (flags s) : ℕ) : ℤ) := by
    simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hred
    rw [hred, ← inf'_cast]
    simp [hval]
  rw [gate_outcome_spec]
  congr 1
  have hiff : (reduced.val ≠ 0) ↔ collectiveValid (R := univ) univ_nonempty flags = true := by
    rw [hmin, collectiveValid, decide_eq_true_eq]
    omega
  by_cases hv : collectiveValid (R := univ) univ_nonempty flags = true
  · simp [hiff.mpr hv, hv]
  · have h0 : reduced.val = 0 := by by_contra h; exact hv (hiff.mp h)
    simp [h0, hv]

/-- **`collectiveValid`** (`collective_valid` -> `gate`): on every rank and for every set of
flags, the reduced word MPI returns makes `gate_outcome` pass exactly when `collectiveValid`
holds, and otherwise report this rank's own or its peer's failure. `collective_valid` returns
whether the outcome is `Proceed`. -/
theorem collectiveValid_final (sem : MpiSemantics k) (flags : Fin k → Bool) (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (flags s) = ok (word s)) ∧
      ∀ reduced : Std.I32, [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        gate_outcome (flags r) reduced =
          ok (if collectiveValid (R := univ) univ_nonempty flags then .Proceed
            else if flags r then .PeerFailed else .LocalFailed) :=
  gate_composed sem flags r

/-! ## `agree_preflight` -/

/-- `agree_preflight`'s match on the gate outcome (`preflight.rs`): a peer's failure becomes
`peer_error`; otherwise the rank returns its own result. -/
def agreeResult {ε α : Type} (o : GateOutcome) (mine : Except ε α) (peer : ε) : Except ε α :=
  match o with
  | .PeerFailed => .error peer
  | .Proceed | .LocalFailed => mine

/-- **`LayoutPreflight.agree`** (`agree_preflight`): on every rank and for every set of local
results, the gate outcome on the reduced word, matched by `agree_preflight`, is `agree`. -/
theorem agree_final (sem : MpiSemantics k) {α : Type}
    (peer : Array.LayoutPreflight.Error) (results : Fin k → Except Array.LayoutPreflight.Error α)
    (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (results s).isOk = ok (word s)) ∧
      ∀ reduced : Std.I32, [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ o, gate_outcome (results r).isOk reduced = ok o ∧
          agreeResult o (results r) peer = Array.LayoutPreflight.agree peer results r := by
  obtain ⟨word, hword, hgate⟩ := gate_composed sem (fun s => (results s).isOk) r
  refine ⟨word, hword, fun reduced hred => ⟨_, hgate reduced hred, ?_⟩⟩
  unfold Array.LayoutPreflight.agree
  by_cases hv : collectiveValid (R := univ) univ_nonempty (fun s => (results s).isOk) = true
  · simp only [hv, ite_true, agreeResult]
  · simp only [hv, Bool.false_eq_true, ite_false]
    cases h : results r <;> simp [agreeResult, Except.isOk, Except.toBool]

private lemma exceptToOption_isSome' {ε α : Type} (x : Except ε α) :
    (exceptToOption x).isSome = x.isOk := by
  cases x <;> rfl

/-- **`Preflight.agreePreflight`** (`agree_preflight`, as `MpiTopology::collective_result` uses
it): on every rank and for every set of local results, the result `agree_preflight` returns
succeeds or fails exactly as `agreePreflight` does, with this rank's own value on success. -/
theorem agreePreflight_final (sem : MpiSemantics k) {ε α : Type} (peer : ε)
    (results : Fin k → Except ε α) (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (results s).isOk = ok (word s)) ∧
      ∀ reduced : Std.I32, [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ o, gate_outcome (results r).isOk reduced = ok o ∧
          eraseExceptError (agreeResult o (results r) peer) =
            agreePreflight (R := univ) univ_nonempty (fun s => exceptToOption (results s)) r := by
  obtain ⟨word, hword, hgate⟩ := gate_composed sem (fun s => (results s).isOk) r
  refine ⟨word, hword, fun reduced hred => ⟨_, hgate reduced hred, ?_⟩⟩
  have hsome : (fun s => (exceptToOption (results s)).isSome) = fun s => (results s).isOk :=
    funext fun s => exceptToOption_isSome' _
  unfold agreePreflight
  rw [hsome]
  by_cases hv : collectiveValid (R := univ) univ_nonempty (fun s => (results s).isOk) = true
  · simp only [hv, ite_true, agreeResult]
    cases results r <;> rfl
  · simp only [hv, Bool.false_eq_true, ite_false]
    cases h : results r <;> simp [agreeResult, Except.isOk, Except.toBool, eraseExceptError]

/-! ## Header -/

instance (H : (univ : Finset (Fin k)).Nonempty) (n : ℕ) (word : Fin k → Fin n → ℕ) :
    Decidable (headerAgrees (R := univ) H n word) := by
  unfold headerAgrees; infer_instance

/-- The 10 words `expand_for_max` writes and the maximum MPI returns on rank `r`, lane by lane. -/
private theorem header_lanes (sem : MpiSemantics k) (header paired : Fin k → Slice Std.U64)
    (hheader : ∀ s, (header s).length = 5) (hpaired : ∀ s, (paired s).length = 10) :
    ∃ sent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ (r : Fin k) (reduced : Slice Std.U64),
        wire reduced = sem.allreduceMax (fun s => wire (sent s)) r →
          reduced.length = 10 ∧
          (∀ i : Fin 5, (reduced.val[i.val]!).val =
            univ.sup' univ_nonempty fun s => ((header s).val[i.val]!).val) ∧
          (∀ i : Fin 5, (reduced.val[5 + i.val]!).val =
            univ.sup' univ_nonempty fun s => complement 64 ((header s).val[i.val]!).val) := by
  choose sent hok hlen hexp using fun s =>
    expand_for_max_spec (header s) (paired s) (by rw [hpaired s, hheader s])
  refine ⟨sent, hok, fun r reduced hred => ?_⟩
  rw [sem.allreduceMax_lanes 10 _ (fun s => by rw [wire_length, hlen s, hpaired s])] at hred
  have hlenr : reduced.length = 10 := by
    have := congrArg List.length hred
    rwa [wire_length, List.length_ofFn] at this
  have lane : ∀ j (hj : j < 10), ((reduced.val[j]!).val : ℤ) =
      univ.sup' univ_nonempty fun s => (((sent s).val[j]!).val : ℤ) := by
    intro j hj
    have := congrArg (fun l => l.getD j 0) hred
    simp only [wire_getD] at this
    rw [this, List.getD_eq_getElem?_getD, List.getElem?_ofFn]
    simp [hj]
  refine ⟨hlenr, fun i => ?_, fun i => ?_⟩
  · have h := lane i.val (by omega)
    rw [sup'_cast] at h
    rw [Nat.cast_inj.mp h]
    congr 1; funext s
    have := (hexp s i.val (by rw [hheader s]; exact i.isLt)).1
    rw [this]
  · have h := lane (5 + i.val) (by omega)
    rw [sup'_cast] at h
    rw [Nat.cast_inj.mp h]
    congr 1; funext s
    have := (hexp s i.val (by rw [hheader s]; exact i.isLt)).2
    rw [hheader s] at this
    exact this

/-- **`LayoutPreflight.headersEqual`, composed** (`agree_header` -> `reduce_max_with_prefix`): on
every rank and for every set of five-word headers, every rank's `expand_for_max` succeeds, and on
the maximum MPI returns `paired_max_agrees` decides `headersEqual`. -/
theorem headersEqual_composed_final (sem : MpiSemantics k) (header paired : Fin k → Slice Std.U64)
    (hheader : ∀ s, (header s).length = 5) (hpaired : ∀ s, (paired s).length = 10) (r : Fin k) :
    ∃ sent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ reduced : Slice Std.U64, wire reduced = sem.allreduceMax (fun s => wire (sent s)) r →
        paired_max_agrees reduced 5#usize =
          ok (.Ok (decide (Array.LayoutPreflight.headersEqual
            fun s (i : Fin 5) => ((header s).val[i.val]!).val))) := by
  obtain ⟨sent, hok, hl⟩ := header_lanes sem header paired hheader hpaired
  refine ⟨sent, hok, fun reduced hred => ?_⟩
  obtain ⟨hlen, hmax, hmin⟩ := hl r reduced hred
  exact headersEqual_final _ reduced hlen hmax hmin

/-- **`Preflight.headerAgrees`** (`agree_header`): on every rank and for every set of five-word
headers, every rank's `expand_for_max` succeeds, and on the maximum MPI returns
`paired_max_agrees` decides `headerAgrees` over all ranks. -/
theorem headerAgrees_final (sem : MpiSemantics k) (header paired : Fin k → Slice Std.U64)
    (hheader : ∀ s, (header s).length = 5) (hpaired : ∀ s, (paired s).length = 10) (r : Fin k) :
    ∃ sent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ reduced : Slice Std.U64, wire reduced = sem.allreduceMax (fun s => wire (sent s)) r →
        paired_max_agrees reduced 5#usize =
          ok (.Ok (decide (headerAgrees (R := univ) univ_nonempty 5
            fun s i => ((header s).val[i.val]!).val))) := by
  obtain ⟨sent, hok, hl⟩ := header_lanes sem header paired hheader hpaired
  refine ⟨sent, hok, fun reduced hred => ?_⟩
  obtain ⟨hlen, hmax, hmin⟩ := hl r reduced hred
  rw [headersEqual_final _ reduced hlen hmax hmin]
  congr 2
  apply decide_eq_decide.mpr
  rw [Array.LayoutPreflight.headersEqual_iff _ fun s i => ((header s).val[i.val]!).hBounds,
    agreeHeader_iff_all_eq]
  simp [PencilSpec.Spec.Array.Collectives.CollectiveAgree]

end PencilSpec.Impl.Array.HeaderGateRefinement
