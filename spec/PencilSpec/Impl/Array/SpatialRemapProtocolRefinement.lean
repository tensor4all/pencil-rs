import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Preflight
import PencilSpec.Algorithm.Array.SpatialRemap.Agreement
import PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
import PencilSpec.Algorithm.Array.CollectiveProtocol.Model
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.PreflightKernelRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.CollectiveProtocol.Lockstep

/-!
# Spatial-remap protocol agreements and `CollectiveProtocol` wire plans (#445, 10b3)

Refines the extracted word-chunking and equality kernels (`preflight_kernel.rs`:
`word_chunk_count`, `word_chunk_bounds`, `words_equal`) and composes them with
`PencilSpec.Algorithm.MpiSemantics`, `HeaderGateRefinement`, and `CollectiveProtocol.Lockstep`:

- `words_equal_spec`, `word_chunk_count_spec`, `word_chunk_bounds_spec`: exact specs for all
  `usize` widths (`32`- and `64`-bit).
- `agreeWords_final`: refines `Preflight.agreeWords` (`preflight.rs::agree_words`).
- `agreePlan_final`: refines `SpatialRemap.Agreement.agreePlan`
  (`spatial_remap.rs::agree_plan_descriptor`), staged strictly in Rust execution order: length
  comparison, allocation gate, then 64-word chunked descriptor comparison.
- `chunked_final`, `descriptor_final`: refine `CollectiveProtocol.Plan.chunked` and
  `CollectiveProtocol.Plan.descriptor`.
- `protocol_final`, `afterChecks_final`, `successors_final`: compose the extracted header, gate
  and word-comparison kernels into `Lockstep.system` and refine `CollectiveProtocol.Model.protocol`,
  `Model.afterChecks` and `Model.successors`.
-/

namespace PencilSpec.Impl.Array.SpatialRemapProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Protocol
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.SpatialRemap.Agreement
open PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
open PencilSpec.Algorithm.Array.CollectiveProtocol.Model
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.PreflightKernelRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.CollectiveProtocol.Lockstep

private instance {ι : Type} [Fintype ι] [DecidableEq ι] {R : Finset ι} (H : R.Nonempty) {n : ℕ}
    (word : ι → Fin n → ℕ) (s : Finset (Fin n)) :
    Decidable (chunkAgrees (R := R) H word s) := by
  unfold chunkAgrees; infer_instance

private instance {ι : Type} [Fintype ι] [DecidableEq ι] {R : Finset ι} (H : R.Nonempty) {n : ℕ}
    (CHUNK : ℕ) (word : ι → Fin n → ℕ) :
    Decidable (agreeWords (R := R) H CHUNK word) := by
  unfold agreeWords; infer_instance

private lemma usize_max_lt_pow : Usize.max < 2 ^ UScalarTy.Usize.numBits := by
  change Usize.max < 2 ^ System.Platform.numBits
  have := usize_max_eq
  have : 0 < 2 ^ System.Platform.numBits := Nat.two_pow_pos _
  omega

private lemma usize_half_ge_5 : (5#usize : Std.Usize).val ≤ Usize.max / 2 := by
  change 5 ≤ Usize.max / 2
  have := usize_max_ge
  omega

variable {k : ℕ} [NeZero k]

/-! ## Local kernel specifications -/

private theorem u64_ne_spec (x y : Std.U64) :
    core.cmp.PartialEqU64.ne x y ⦃ b => b ↔ ¬ x = y ⦄ := by
  simp [liftFun2, core.cmp.impls.PartialEqU64.ne]

private lemma eq_ok_of_spec {α : Type} {r : Result α} {a : α} (h : r ⦃ x => x = a ⦄) :
    r = ok a := by
  obtain ⟨x, hx, rfl⟩ := wp_spec_to_exists h
  exact hx

theorem words_equal_spec (minimum maximum : Slice Std.U64) :
    words_equal minimum maximum = ok (decide (minimum.val = maximum.val)) := by
  unfold words_equal
  apply eq_ok_of_spec
  apply WP.spec_mono (core.slice.cmp.PartialEqSlice.eq_homo_spec core.cmp.PartialEqU64 minimum maximum
    u64_ne_spec)
  intro b hb
  have h := Slice.eq_iff minimum maximum
  cases b <;> simp_all

theorem word_chunk_count_spec (len chunkSize : Std.Usize) :
    ∃ count : Std.Usize, word_chunk_count len chunkSize = ok count ∧
      count.val = if chunkSize.val = 0 then 0 else chunkCount chunkSize.val len.val := by
  have hlen_le : len.val ≤ Usize.max := by scalar_tac
  have h0v : (0#usize).val = 0 := rfl
  have h1v : (1#usize).val = 1 := rfl
  apply wp_spec_to_exists
  unfold word_chunk_count
  by_cases hlen0 : len = 0#usize
  · subst hlen0
    simp only [↓reduceIte, WP.spec_ok, h0v]
    split_ifs with hcs
    · rfl
    · exact (chunkCount_zero (Nat.pos_of_ne_zero hcs)).symm
  · have hlen_pos : 0 < len.val := by
      by_contra h
      exact hlen0 (UScalar.eq_of_val_eq (by omega))
    rw [ite_eq_right hlen0]
    by_cases hcs0 : chunkSize = 0#usize
    · subst hcs0
      simp only [↓reduceIte, WP.spec_ok, h0v]
    · have hcs_pos : 0 < chunkSize.val := by
        by_contra h
        exact hcs0 (UScalar.eq_of_val_eq (by omega))
      rw [ite_eq_right hcs0]
      refine WP.spec_bind (Usize.sub_spec (x := len) (y := 1#usize) (by rw [h1v]; omega)) ?_
      rintro i ⟨hi, -⟩
      rw [h1v] at hi
      refine WP.spec_bind (Usize.div_spec (x := i) (y := chunkSize) (by omega)) ?_
      rintro i1 hi1
      have hdiv_le : i1.val ≤ len.val - 1 := by
        rw [hi1, hi]
        exact Nat.div_le_self _ _
      refine WP.spec_mono (Usize.add_spec (x := i1) (y := 1#usize) (by rw [h1v]; omega)) ?_
      intro c hc
      rw [h1v] at hc
      have hne : chunkSize.val ≠ 0 := by omega
      simp only [hne, ↓reduceIte, chunkCount]
      have h1 : len.val + chunkSize.val - 1 = (len.val - 1) + chunkSize.val := by omega
      rw [h1, Nat.add_div_right _ hcs_pos, hc, hi1, hi]

theorem word_chunk_bounds_spec (len chunkSize c : Std.Usize)
    (hchunk : 0 < chunkSize.val) (hc : c.val < chunkCount chunkSize.val len.val) :
    ∃ start stop : Std.Usize, word_chunk_bounds len chunkSize c = ok (start, stop) ∧
      start.val = c.val * chunkSize.val ∧
      stop.val = start.val + min chunkSize.val (len.val - start.val) ∧
      stop.val ≤ len.val := by
  have hlen_le : len.val ≤ Usize.max := by scalar_tac
  have hstart_lt : c.val * chunkSize.val < len.val := by
    unfold chunkCount at hc
    by_contra hge
    have hle : len.val ≤ c.val * chunkSize.val := Nat.le_of_not_lt hge
    have hsub : len.val + chunkSize.val - 1 < (c.val + 1) * chunkSize.val := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    have hdiv : (len.val + chunkSize.val - 1) / chunkSize.val < c.val + 1 :=
      (Nat.div_lt_iff_lt_mul hchunk).mpr hsub
    omega
  suffices h : word_chunk_bounds len chunkSize c ⦃ p =>
      p.1.val = c.val * chunkSize.val ∧
      p.2.val = p.1.val + min chunkSize.val (len.val - p.1.val) ∧
      p.2.val ≤ len.val ⦄ by
    obtain ⟨⟨start, stop⟩, hok, h1, h2, h3⟩ := wp_spec_to_exists h
    exact ⟨start, stop, hok, h1, h2, h3⟩
  unfold word_chunk_bounds
  refine WP.spec_bind (Usize.mul_spec (x := c) (y := chunkSize) (by omega)) ?_
  rintro start hstart
  refine WP.spec_bind (Usize.sub_spec (x := len) (y := start) (by omega)) ?_
  rintro rem hrem
  by_cases hlt : rem.val < chunkSize.val
  · rw [ite_eq_left (by rw [UScalar.lt_equiv]; exact hlt), bind_ok]
    refine WP.spec_bind (Usize.add_spec (x := start) (y := rem) (by omega)) ?_
    rintro stop hstop
    simp only [WP.spec_ok]
    exact ⟨hstart, by omega, by omega⟩
  · rw [ite_eq_right (by rw [UScalar.lt_equiv]; exact hlt), bind_ok]
    refine WP.spec_bind (Usize.add_spec (x := start) (y := chunkSize) (by omega)) ?_
    rintro stop hstop
    simp only [WP.spec_ok]
    exact ⟨hstart, by omega, by omega⟩

/-! ## Helper: one MIN/MAX chunk comparison -/

private lemma u64_val_int_inj : Function.Injective fun x : Std.U64 => (x.val : ℤ) := by
  intro a b h
  exact UScalar.eq_of_val_eq (Int.ofNat.inj h)

private lemma wire_eq_iff (a b : Slice Std.U64) : wire a = wire b ↔ a.val = b.val :=
  (List.map_injective_iff.mpr u64_val_int_inj).eq_iff

private theorem chunk_compare_step (sem : MpiSemantics k) (len chunkSize : Std.Usize)
    (hchunk : 0 < chunkSize.val) (words : Fin k → Slice Std.U64)
    (hlen : ∀ s, (words s).length = len.val) (r : Fin k)
    (c start stop : Std.Usize)
    (hstart : start.val = c.val * chunkSize.val)
    (hstop : stop.val = start.val + min chunkSize.val (len.val - start.val))
    (hle : stop.val ≤ len.val)
    (chunk : Fin k → Slice Std.U64)
    (hch : ∀ s, wire (chunk s) = ((wire (words s)).drop start.val).take (stop.val - start.val))
    (minBuf maxBuf : Slice Std.U64)
    (hmin : wire minBuf = sem.allreduceMin (fun s => wire (chunk s)) r)
    (hmax : wire maxBuf = sem.allreduceMax (fun s => wire (chunk s)) r) :
    ∃ eq : Bool, words_equal minBuf maxBuf = ok eq ∧
      (eq = true ↔ chunkAgrees (R := univ) univ_nonempty
        (fun s (i : Fin len.val) => ((words s).val[i.val]!).val)
        (chunkSet chunkSize.val len.val c.val)) := by
  set wlen := stop.val - start.val with hwlen
  have hchLen : ∀ s, (wire (chunk s)).length = wlen := fun s => by
    rw [hch s, List.length_take, List.length_drop, wire_length, hlen s]
    omega
  rw [sem.allreduceMin_lanes wlen _ hchLen r] at hmin
  rw [sem.allreduceMax_lanes wlen _ hchLen r] at hmax
  have hlane : ∀ (s : Fin k) (j : ℕ), j < wlen →
      ((wire (chunk s)).getD j 0) = (((words s).val[start.val + j]!).val : ℤ) := by
    intro s j hj
    have hlt : start.val + j < (words s).val.length := by
      have := hlen s; simp [Slice.length] at this; omega
    rw [hch s, List.getD_eq_getElem?_getD, List.getElem?_take_of_lt hj, List.getElem?_drop,
      ← List.getD_eq_getElem?_getD, wire_getD]
  refine ⟨decide (minBuf.val = maxBuf.val), words_equal_spec minBuf maxBuf, ?_⟩
  rw [decide_eq_true_eq, ← wire_eq_iff, hmin, hmax]
  constructor
  · intro heq i hi
    rw [mem_chunkSet] at hi
    have hge : start.val ≤ i.val := by
      rw [hstart, ← hi]; exact Nat.div_mul_le_self i.val chunkSize.val
    have hlt : i.val - start.val < wlen := by
      have hdiv : i.val < (c.val + 1) * chunkSize.val := by
        have hlt1 := Nat.lt_div_mul_add (a := i.val) hchunk
        rw [hi] at hlt1
        rw [Nat.add_mul, Nat.one_mul]
        omega
      have := i.isLt
      rw [hwlen, hstop, Nat.add_sub_cancel_left]
      rw [Nat.add_mul, Nat.one_mul] at hdiv
      omega
    have hget := congrArg (fun l => l.getD (i.val - start.val) 0) heq
    simp only [List.getD_eq_getElem?_getD, List.getElem?_ofFn, hlt, ↓reduceDIte,
      Option.getD_some] at hget
    have hfn : (fun s => (wire (chunk s))[i.val - start.val]?.getD 0) =
        fun s => (((words s).val[i.val]!).val : ℤ) := funext fun s => by
      rw [← List.getD_eq_getElem?_getD]
      have := hlane s (i.val - start.val) hlt
      rwa [show start.val + (i.val - start.val) = i.val by omega] at this
    rw [hfn, inf'_cast, sup'_cast] at hget
    exact Int.ofNat.inj hget
  · intro hag
    congr 1; funext j
    have hlt : start.val + j.val < len.val := by omega
    have hmem : (⟨start.val + j.val, hlt⟩ : Fin len.val) ∈ chunkSet chunkSize.val len.val c.val := by
      rw [mem_chunkSet]
      dsimp only
      have hj : j.val < chunkSize.val := by omega
      rw [hstart, show c.val * chunkSize.val + j.val = j.val + chunkSize.val * c.val by ring,
        Nat.add_mul_div_left _ _ hchunk, Nat.div_eq_of_lt hj, Nat.zero_add]
    have hfn : (fun s => (wire (chunk s)).getD j.val 0) =
        fun s => (((words s).val[start.val + j.val]!).val : ℤ) :=
      funext fun s => hlane s j.val j.isLt
    rw [hfn, inf'_cast, sup'_cast]
    exact congrArg (Nat.cast (R := ℤ)) (hag ⟨start.val + j.val, hlt⟩ hmem)

/-! ## 1. `Preflight.agreeWords` (`preflight.rs::agree_words`) -/

/-- **`Preflight.agreeWords`** (`preflight.rs::agree_words`, reached from
`SpatialRemapPlan::prepare`): `word_chunk_count` computes `chunkCount`, every chunk
`c < count` is sliced by `word_chunk_bounds`, reduced via `MPI_Allreduce(MIN)` and
`MPI_Allreduce(MAX)`, and compared by `words_equal`; every chunk agreeing is equivalent to
`agreeWords`. -/
theorem agreeWords_final (sem : MpiSemantics k) (len chunkSize : Std.Usize)
    (hchunk : 0 < chunkSize.val) (words : Fin k → Slice Std.U64)
    (hlen : ∀ s, (words s).length = len.val) (r : Fin k) :
    ∃ count : Std.Usize, word_chunk_count len chunkSize = ok count ∧
      count.val = chunkCount chunkSize.val len.val ∧
      (∀ c : Std.Usize, c.val < count.val →
        ∃ start stop : Std.Usize, word_chunk_bounds len chunkSize c = ok (start, stop) ∧
          start.val = c.val * chunkSize.val ∧
          stop.val = start.val + min chunkSize.val (len.val - start.val) ∧
          stop.val ≤ len.val ∧
          ∀ chunk : Fin k → Slice Std.U64,
            (∀ s, wire (chunk s) = ((wire (words s)).drop start.val).take (stop.val - start.val)) →
            ∀ minBuf maxBuf : Slice Std.U64,
              wire minBuf = sem.allreduceMin (fun s => wire (chunk s)) r →
              wire maxBuf = sem.allreduceMax (fun s => wire (chunk s)) r →
              ∃ eq : Bool, words_equal minBuf maxBuf = ok eq ∧
                (eq = true ↔ chunkAgrees (R := univ) univ_nonempty
                  (fun s (i : Fin len.val) => ((words s).val[i.val]!).val)
                  (chunkSet chunkSize.val len.val c.val))) ∧
      ((∀ c < count.val, chunkAgrees (R := univ) univ_nonempty
          (fun s (i : Fin len.val) => ((words s).val[i.val]!).val)
          (chunkSet chunkSize.val len.val c)) ↔
        agreeWords (R := univ) univ_nonempty chunkSize.val
          (fun s (i : Fin len.val) => ((words s).val[i.val]!).val)) := by
  obtain ⟨count, hcount, hcv⟩ := word_chunk_count_spec len chunkSize
  have hcv' : count.val = chunkCount chunkSize.val len.val := by
    have hne : chunkSize.val ≠ 0 := by omega
    simpa [hne] using hcv
  refine ⟨count, hcount, hcv', fun c hc => ?_, ?_⟩
  · obtain ⟨start, stop, hbounds, hst, hsp, hle⟩ :=
      word_chunk_bounds_spec len chunkSize c hchunk (hcv' ▸ hc)
    refine ⟨start, stop, hbounds, hst, hsp, hle, fun chunk hch minBuf maxBuf hmin hmax => ?_⟩
    exact chunk_compare_step sem len chunkSize hchunk words hlen r c start stop hst hsp hle
      chunk hch minBuf maxBuf hmin hmax
  · rw [hcv']
    unfold agreeWords chunkTrace
    simp only [List.mem_map, List.mem_range, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]

/-! ## 2. `SpatialRemap.Agreement.agreePlan` (`spatial_remap.rs::agree_plan_descriptor`) -/

/-- **`SpatialRemap.Agreement.agreePlan`** (`spatial_remap.rs::agree_plan_descriptor`): staged
strictly in Rust order:
1. One-word `agree_words::<_, 1>` over `length_word`: mismatch returns `.descriptorMismatch`
   before allocation or descriptor build.
2. Only when lengths match, the allocation gate (`gate_word` -> `MPI_Allreduce(MIN)` ->
   `gate_outcome`): `LocalFailed` returns `.allocationFailed`, `PeerFailed` returns
   `.preconditionFailed`, before any descriptor words are reduced.
3. Only when every rank allocated and built `desc s`, 64-word chunked `agree_words::<_, 64>`
   (`word_chunk_count`, `word_chunk_bounds`, `words_equal`) decides `agreePlan`. -/
theorem agreePlan_final {N M : ℕ} (sem : MpiSemantics k) (calls : Fin k → RemapCall N M)
    (allocates : Fin k → Bool) (r : Fin k) :
    ∀ lenSlice : Fin k → Slice Std.U64,
      (∀ s, wire (lenSlice s) = [((calls s).words.length : ℤ)]) →
      ∀ minLen maxLen : Slice Std.U64,
        wire minLen = sem.allreduceMin (fun s => wire (lenSlice s)) r →
        wire maxLen = sem.allreduceMax (fun s => wire (lenSlice s)) r →
        ∃ lenEq : Bool, words_equal minLen maxLen = ok lenEq ∧
          if !lenEq then
            agreePlan calls allocates r = .error .descriptorMismatch
          else
            (∀ s, (calls s).words.length = (calls r).words.length) ∧
            ∃ gw : Fin k → Std.I32, (∀ s, gate_word (allocates s) = ok (gw s)) ∧
              ∀ gateRed : Std.I32, [gateRed.val] = sem.allreduceMin (fun s => [(gw s).val]) r →
                ∃ go : GateOutcome, gate_outcome (allocates r) gateRed = ok go ∧
                  match go with
                  | .LocalFailed => agreePlan calls allocates r = .error .allocationFailed
                  | .PeerFailed => agreePlan calls allocates r = .error .preconditionFailed
                  | .Proceed =>
                    (∀ s, allocates s = true) ∧
                    ∀ desc : Fin k → Slice Std.U64,
                      (∀ s, (desc s).val.map (·.val) = (calls s).words) →
                      ∃ count : Std.Usize, word_chunk_count (desc r).len 64#usize = ok count ∧
                        count.val = chunkCount 64 (calls r).words.length ∧
                        (∀ c : Std.Usize, c.val < count.val →
                          ∃ start stop : Std.Usize,
                            word_chunk_bounds (desc r).len 64#usize c = ok (start, stop) ∧
                            start.val = c.val * 64 ∧
                            stop.val = start.val + min 64 ((calls r).words.length - start.val) ∧
                            stop.val ≤ (calls r).words.length ∧
                            ∀ chunk : Fin k → Slice Std.U64,
                              (∀ s, wire (chunk s) =
                                ((wire (desc s)).drop start.val).take (stop.val - start.val)) →
                              ∀ minBuf maxBuf : Slice Std.U64,
                                wire minBuf = sem.allreduceMin (fun s => wire (chunk s)) r →
                                wire maxBuf = sem.allreduceMax (fun s => wire (chunk s)) r →
                                ∃ eq : Bool, words_equal minBuf maxBuf = ok eq ∧
                                  (eq = true ↔ chunkAgrees (R := univ) univ_nonempty
                                    (fun s (i : Fin (calls r).words.length) =>
                                      ((desc s).val[i.val]!).val)
                                    (chunkSet 64 (calls r).words.length c.val))) ∧
                        agreePlan calls allocates r =
                          if (∀ c < count.val, chunkAgrees (R := univ) univ_nonempty
                              (fun s (i : Fin (calls r).words.length) =>
                                ((desc s).val[i.val]!).val)
                              (chunkSet 64 (calls r).words.length c))
                          then Except.ok () else Except.error .descriptorMismatch := by
  intro lenSlice hlenSlice minLen maxLen hminLen hmaxLen
  have hlen1 : ∀ s, (wire (lenSlice s)).length = 1 := fun s => by rw [hlenSlice s]; rfl
  rw [sem.allreduceMin_lanes 1 _ hlen1 r] at hminLen
  rw [sem.allreduceMax_lanes 1 _ hlen1 r] at hmaxLen
  have hmin0 : (fun s => (wire (lenSlice s)).getD 0 0) =
      fun s => ((calls s).words.length : ℤ) := funext fun s => by rw [hlenSlice s]; rfl
  have hlenIff : (minLen.val = maxLen.val) ↔
      univ.inf' univ_nonempty (fun s => (calls s).words.length) =
        univ.sup' univ_nonempty (fun s => (calls s).words.length) := by
    rw [← wire_eq_iff, hminLen, hmaxLen]
    simp only [List.ofFn_succ, List.ofFn_zero, Fin.val_zero, List.cons.injEq, and_true, hmin0,
      inf'_cast, sup'_cast, Nat.cast_inj]
  refine ⟨decide (minLen.val = maxLen.val), words_equal_spec minLen maxLen, ?_⟩
  by_cases hleq : minLen.val = maxLen.val
  · have hsameInfSup : univ.inf' univ_nonempty (fun s => (calls s).words.length) =
        univ.sup' univ_nonempty (fun s => (calls s).words.length) := hlenIff.mp hleq
    have hsameLen : ∀ s, (calls s).words.length = (calls r).words.length := fun s =>
      (inf'_eq_sup'_iff univ_nonempty _).mp hsameInfSup s (mem_univ s) r (mem_univ r)
    simp only [hleq, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    refine ⟨hsameLen, ?_⟩
    obtain ⟨gw, hgw, hgate⟩ := gate_composed sem allocates r
    refine ⟨gw, hgw, fun gateRed hgateRed => ?_⟩
    refine ⟨_, hgate gateRed hgateRed, ?_⟩
    have hcv := collectiveValid_iff (R := (univ : Finset (Fin k))) univ_nonempty allocates
    by_cases hv : collectiveValid (R := univ) univ_nonempty allocates = true
    · have hallAlloc : ∀ s, allocates s = true := fun s => hcv.mp hv s (mem_univ s)
      simp only [hv, ↓reduceIte]
      refine ⟨hallAlloc, fun desc hdesc => ?_⟩
      have hdescLen : ∀ s, (desc s).length = (desc r).len.val := fun s => by
        have hs : (desc s).length = (calls s).words.length := by
          simpa [Slice.length] using congrArg List.length (hdesc s)
        have hr : (desc r).length = (calls r).words.length := by
          simpa [Slice.length] using congrArg List.length (hdesc r)
        rw [Slice.len_val, hs, hr, hsameLen s]
      have hdrLen : (desc r).len.val = (calls r).words.length := by
        simpa [Slice.len_val, Slice.length] using congrArg List.length (hdesc r)
      obtain ⟨count, hcount, hcv64, hchunks, hagIff⟩ :=
        agreeWords_final sem (desc r).len 64#usize (by decide) desc hdescLen r
      have h64 : (64#usize : Std.Usize).val = 64 := rfl
      rw [hdrLen, h64] at hcv64
      have hchunkIff : ∀ c, chunkAgrees (R := univ) univ_nonempty
            (fun s (i : Fin (desc r).len.val) => ((desc s).val[i.val]!).val)
            (chunkSet (64#usize : Std.Usize).val (desc r).len.val c) ↔
          chunkAgrees (R := univ) univ_nonempty
            (fun s (i : Fin (calls r).words.length) => ((desc s).val[i.val]!).val)
            (chunkSet 64 (calls r).words.length c) := by
        intro c
        constructor
        · intro h i hi
          rw [mem_chunkSet] at hi
          have hi' : (⟨i.val, hdrLen.symm ▸ i.isLt⟩ : Fin (desc r).len.val) ∈
              chunkSet (64#usize : Std.Usize).val (desc r).len.val c := by
            rw [mem_chunkSet]; exact hi
          exact h ⟨i.val, hdrLen.symm ▸ i.isLt⟩ hi'
        · intro h i hi
          rw [mem_chunkSet] at hi
          have hi' : (⟨i.val, hdrLen ▸ i.isLt⟩ : Fin (calls r).words.length) ∈
              chunkSet 64 (calls r).words.length c := by
            rw [mem_chunkSet]; exact hi
          exact h ⟨i.val, hdrLen ▸ i.isLt⟩ hi'
      refine ⟨count, hcount, hcv64, ?_, ?_⟩
      · intro c hc
        obtain ⟨start, stop, hbounds, hst, hsp, hle, hstep⟩ := hchunks c hc
        refine ⟨start, stop, hbounds, hst, by rw [hsp, hdrLen, h64], by omega,
          fun chunk hch minBuf maxBuf hmin hmax => ?_⟩
        obtain ⟨eq, heq, hiff⟩ := hstep chunk hch minBuf maxBuf hmin hmax
        exact ⟨eq, heq, hiff.trans (hchunkIff c.val)⟩
      · unfold agreePlan
        rw [ite_eq_right (not_not.mpr hsameInfSup)]
        have hagreeOk : agree .preconditionFailed
            (fun s => if allocates s then .ok () else .error .allocationFailed) r = .ok () := by
          unfold agree
          have hall : ∀ s ∈ (univ : Finset (Fin k)),
              ((if allocates s then Except.ok () else .error Error.allocationFailed)).isOk = true :=
            fun s _ => by rw [ite_eq_left (hallAlloc s)]; rfl
          have hcv' : collectiveValid (R := univ) univ_nonempty
              (fun s => (if allocates s then Except.ok () else .error Error.allocationFailed).isOk) =
              true := (collectiveValid_iff univ_nonempty _).mpr hall
          simp [hcv', hallAlloc r]
        rw [hagreeOk]
        dsimp only [Except.bind]
        have hu64Map : ∀ (l : List Std.U64) (j : ℕ), (l.map (·.val))[j]! = (l[j]!).val := by
          intro l j
          simp only [List.getElem!_eq_getElem?_getD, List.getElem?_map]
          cases l[j]? <;> rfl
        have hredIff : reductionsEqual (fun s => (calls s).words) (calls r).words.length ↔
            ∀ c < count.val, chunkAgrees (R := univ) univ_nonempty
              (fun s (i : Fin (calls r).words.length) => ((desc s).val[i.val]!).val)
              (chunkSet 64 (calls r).words.length c) := by
          rw [reductionsEqual_iff _ _ hsameLen]
          have h1 : (∀ c < count.val, chunkAgrees (R := univ) univ_nonempty
                (fun s (i : Fin (calls r).words.length) => ((desc s).val[i.val]!).val)
                (chunkSet 64 (calls r).words.length c)) ↔
              agreeWords (R := univ) univ_nonempty 64
                (fun s (i : Fin (calls r).words.length) => ((desc s).val[i.val]!).val) := by
            rw [hcv64]
            unfold agreeWords chunkTrace
            simp only [List.mem_map, List.mem_range, forall_exists_index, and_imp,
              forall_apply_eq_imp_iff₂]
          rw [h1, agreeWords_iff_all_eq univ_nonempty 64 (by decide)]
          constructor
          · intro hall s _ t _ i
            have hst : (calls s).words = (calls t).words := hall.mp rfl s (mem_univ s) t (mem_univ t)
            have hs : ((desc s).val[i.val]!).val = (calls s).words[i.val]! := by
              rw [← hdesc s, hu64Map]
            have ht : ((desc t).val[i.val]!).val = (calls t).words[i.val]! := by
              rw [← hdesc t, hu64Map]
            rw [hs, ht, hst]
          · intro hall
            refine ⟨fun _ s _ t _ => ?_, fun _ => rfl⟩
            apply List.ext_getElem (by rw [hsameLen s, hsameLen t])
            intro j hj1 hj2
            have hjr : j < (calls r).words.length := hsameLen s ▸ hj1
            have h := hall s (mem_univ s) t (mem_univ t) ⟨j, hjr⟩
            have hs : ((desc s).val[j]!).val = (calls s).words[j] := by
              have := congrArg (fun l => l[j]!) (hdesc s)
              rw [hu64Map] at this
              rw [this, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hj1, Option.getD_some]
            have ht : ((desc t).val[j]!).val = (calls t).words[j] := by
              have := congrArg (fun l => l[j]!) (hdesc t)
              rw [hu64Map] at this
              rw [this, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hj2, Option.getD_some]
            rw [← hs, ← ht, h]
        by_cases hred : reductionsEqual (fun s => (calls s).words) (calls r).words.length
        · rw [ite_eq_right (not_not.mpr hred), ite_eq_left (hredIff.mp hred)]
        · have hnot : ¬ ∀ c < count.val, chunkAgrees (R := univ) univ_nonempty
              (fun s (i : Fin (calls r).words.length) => ((desc s).val[i.val]!).val)
              (chunkSet 64 (calls r).words.length c) := fun h => hred (hredIff.mpr h)
          rw [ite_eq_left hred, ite_eq_right hnot]
    · have hv' : collectiveValid (R := univ) univ_nonempty allocates = false :=
        Bool.eq_false_iff.mpr hv
      have hcv' : collectiveValid (R := univ) univ_nonempty
          (fun s => (if allocates s then Except.ok () else .error Error.allocationFailed).isOk) =
          false := by
        have hfun : (fun s => (if allocates s then Except.ok () else .error Error.allocationFailed).isOk) =
            allocates := funext fun s => by cases allocates s <;> rfl
        rw [hfun, hv']
      simp only [hv', Bool.false_eq_true, ↓reduceIte]
      cases har : allocates r
      · simp only [Bool.false_eq_true, ↓reduceIte]
        unfold agreePlan agree
        rw [ite_eq_right (not_not.mpr hsameInfSup), hcv']
        dsimp only
        rw [har]
        rfl
      · simp only [↓reduceIte]
        unfold agreePlan agree
        rw [ite_eq_right (not_not.mpr hsameInfSup), hcv']
        dsimp only
        rw [har]
        rfl
  · simp only [hleq, decide_false, Bool.not_false, ↓reduceIte]
    unfold agreePlan
    have hne : univ.inf' univ_nonempty (fun s => (calls s).words.length) ≠
        univ.sup' univ_nonempty (fun s => (calls s).words.length) := fun h => hleq (hlenIff.mpr h)
    rw [ite_eq_left hne]

/-! ## 3. `CollectiveProtocol.Plan.chunked` and `Plan.descriptor` -/

private lemma list_ofFn_succ_last {α : Type} {n : ℕ} (f : Fin (n + 1) → α) :
    List.ofFn f = (List.ofFn fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) ++
      [f ⟨n, Nat.lt_succ_self n⟩] := by
  apply List.ext_getElem
  · simp
  · intro i hi1 hi2
    rw [List.getElem_ofFn]
    by_cases hlt : i < n
    · rw [List.getElem_append_left (by simp [hlt]), List.getElem_ofFn]
    · have heq : i = n := by simp at hi1; omega
      subst heq
      rw [List.getElem_append_right (by simp)]
      simp

private lemma list_ofFn_const_flatten {α : Type} (n : ℕ) (xs : List α) :
    (List.ofFn fun _ : Fin n => xs).flatten = (List.range n).flatMap (fun _ => xs) := by
  induction n with
  | zero => simp
  | succ m ih =>
    rw [list_ofFn_succ_last, List.flatten_append, List.flatten_cons, List.flatten_nil,
      List.append_nil, ih, List.range_succ, List.flatMap_append, List.flatMap_cons,
      List.flatMap_nil, List.append_nil]

/-- **`CollectiveProtocol.Plan.chunked`** (`preflight.rs::agree_words`): `word_chunk_count` and
`word_chunk_bounds` emit the exact chunk sequence whose per-chunk `compareWords` calls flatten to
`Plan.chunked` on every `usize` length and chunk size (empty, exact multiple, short tail,
multi-chunk, 32- and 64-bit). -/
theorem chunked_final (len chunkSize : Std.Usize) (dtype headPhase tailPhase : String) :
    ∃ count : Std.Usize, word_chunk_count len chunkSize = ok count ∧
      ∃ bounds : Fin count.val → Std.Usize × Std.Usize,
        (∀ c : Std.Usize, (hc : c.val < count.val) →
          word_chunk_bounds len chunkSize c = ok (bounds ⟨c.val, hc⟩)) ∧
        (List.ofFn fun c : Fin count.val =>
          compareWords (if c.val + 1 < count.val then headPhase else tailPhase) dtype
            ((bounds c).2.val - (bounds c).1.val)).flatten =
          chunked chunkSize.val dtype headPhase tailPhase len.val := by
  obtain ⟨count, hcount, hcv⟩ := word_chunk_count_spec len chunkSize
  have hltPow := usize_max_lt_pow
  by_cases hpos : 0 < chunkSize.val ∧ 0 < len.val
  · obtain ⟨hcs, hlen⟩ := hpos
    have hne : chunkSize.val ≠ 0 := by omega
    have hcv_cc : count.val = chunkCount chunkSize.val len.val := by
      simpa [hne] using hcv
    have hcv' : count.val = (len.val - 1) / chunkSize.val + 1 := by
      rw [hcv_cc, chunkCount]
      have h1 : len.val + chunkSize.val - 1 = (len.val - 1) + chunkSize.val := by omega
      rw [h1, Nat.add_div_right _ hcs]
    have hcnt_le : count.val ≤ len.val := by
      rw [hcv']
      have := Nat.div_le_self (len.val - 1) chunkSize.val
      omega
    have hlen_le : len.val ≤ Usize.max := usize_val_le_max len
    have hbound : ∀ c : Fin count.val,
        ∃ p : Std.Usize × Std.Usize,
          word_chunk_bounds len chunkSize (UScalar.ofNatCore c.val (by omega)) = ok p ∧
          p.1.val = c.val * chunkSize.val ∧
          p.2.val = p.1.val + min chunkSize.val (len.val - p.1.val) := by
      intro c
      have hcc : c.val < chunkCount chunkSize.val len.val := hcv_cc ▸ c.isLt
      obtain ⟨st, sp, hok, h1, h2, -⟩ :=
        word_chunk_bounds_spec len chunkSize (UScalar.ofNatCore c.val (by omega)) hcs hcc
      exact ⟨(st, sp), hok, h1, h2⟩
    choose bounds hbounds hst hsp using hbound
    refine ⟨count, hcount, bounds, fun c hc => ?_, ?_⟩
    · have hceq : UScalar.ofNatCore c.val (by omega) = c := UScalar.eq_of_val_eq rfl
      simpa only [hceq] using hbounds ⟨c.val, hc⟩
    · set full := (len.val - 1) / chunkSize.val with hfull
      have hcount_eq : count.val = full + 1 := hcv'
      have hbody : ∀ c : Fin (full + 1),
          compareWords (if c.val + 1 < count.val then headPhase else tailPhase) dtype
            ((bounds (Fin.cast hcount_eq.symm c)).2.val -
              (bounds (Fin.cast hcount_eq.symm c)).1.val) =
          if c.val < full then compareWords headPhase dtype chunkSize.val
          else compareWords tailPhase dtype (len.val - full * chunkSize.val) := by
        intro c
        have hw : (bounds (Fin.cast hcount_eq.symm c)).2.val -
            (bounds (Fin.cast hcount_eq.symm c)).1.val =
            min chunkSize.val (len.val - c.val * chunkSize.val) := by
          rw [hsp, hst]
          exact Nat.add_sub_cancel_left _ _
        rw [hw]
        by_cases hlt : c.val < full
        · have h1 : c.val + 1 < count.val := by omega
          have hmul : (c.val + 1) * chunkSize.val ≤ len.val - 1 := by
            have := Nat.mul_le_mul_right chunkSize.val (Nat.succ_le_of_lt hlt)
            exact this.trans (Nat.div_mul_le_self (len.val - 1) chunkSize.val)
          have hmin : min chunkSize.val (len.val - c.val * chunkSize.val) = chunkSize.val := by
            rw [Nat.add_mul, Nat.one_mul] at hmul; omega
          simp [hlt, h1, hmin]
        · have heq : c.val = full := by omega
          have h1 : ¬ c.val + 1 < count.val := by omega
          have hrem : len.val - full * chunkSize.val ≤ chunkSize.val := by
            have hlt' := Nat.lt_div_mul_add (a := len.val - 1) hcs
            rw [← hfull] at hlt'
            omega
          have hmin : min chunkSize.val (len.val - c.val * chunkSize.val) =
              len.val - full * chunkSize.val := by
            rw [heq]; omega
          simp [hlt, h1, hmin]
      have hofFn : (List.ofFn fun c : Fin count.val =>
            compareWords (if c.val + 1 < count.val then headPhase else tailPhase) dtype
              ((bounds c).2.val - (bounds c).1.val)) =
          List.ofFn fun c : Fin (full + 1) =>
            if c.val < full then compareWords headPhase dtype chunkSize.val
            else compareWords tailPhase dtype (len.val - full * chunkSize.val) := by
        apply List.ext_getElem (by simp [hcount_eq])
        intro i hi1 hi2
        simp only [List.getElem_ofFn]
        exact hbody ⟨i, by simp [hcount_eq] at hi1; omega⟩
      rw [hofFn, list_ofFn_succ_last, List.flatten_append, List.flatten_cons, List.flatten_nil,
        List.append_nil]
      simp only [lt_self_iff_false, ↓reduceIte]
      have hprefix : (List.ofFn fun i : Fin full =>
            if i.val < full then compareWords headPhase dtype chunkSize.val
            else compareWords tailPhase dtype (len.val - full * chunkSize.val)) =
          List.ofFn fun _ : Fin full => compareWords headPhase dtype chunkSize.val := by
        apply List.ext_getElem (by simp)
        intro i hi1 _
        have hi : i < full := by simpa using hi1
        simp only [List.getElem_ofFn, hi, ↓reduceIte]
      rw [hprefix, list_ofFn_const_flatten]
      unfold chunked
      rw [ite_eq_left ⟨hcs, hlen⟩]
  · have hzero : count.val = 0 := by
      rw [hcv]
      split_ifs with hcs
      · rfl
      · have hlen0 : len.val = 0 := by omega
        rw [hlen0]
        exact chunkCount_zero (Nat.pos_of_ne_zero hcs)
    refine ⟨count, hcount, fun c => absurd c.isLt (by omega), fun c hc => absurd hc (by omega), ?_⟩
    have hempty : (List.ofFn fun c : Fin count.val =>
        compareWords (if c.val + 1 < count.val then headPhase else tailPhase) dtype
          ((absurd c.isLt (by omega) : Std.Usize × Std.Usize).2.val -
            (absurd c.isLt (by omega) : Std.Usize × Std.Usize).1.val)) = [] := by
      apply List.eq_nil_of_length_eq_zero; simp [hzero]
    rw [hempty, List.flatten_nil]
    unfold chunked
    rw [ite_eq_right hpos]

/-- **`CollectiveProtocol.Plan.descriptor`** (`SpatialRemapPlan::prepare`): specialization of
`chunked_final` to `"u64"` `"chunk"` `"tail"`. -/
theorem descriptor_final (len chunkSize : Std.Usize) :
    ∃ count : Std.Usize, word_chunk_count len chunkSize = ok count ∧
      ∃ bounds : Fin count.val → Std.Usize × Std.Usize,
        (∀ c : Std.Usize, (hc : c.val < count.val) →
          word_chunk_bounds len chunkSize c = ok (bounds ⟨c.val, hc⟩)) ∧
        (List.ofFn fun c : Fin count.val =>
          compareWords (if c.val + 1 < count.val then "chunk" else "tail") "u64"
            ((bounds c).2.val - (bounds c).1.val)).flatten =
          descriptor chunkSize.val len.val :=
  chunked_final len chunkSize "u64" "chunk" "tail"

/-! ## 4. `CollectiveProtocol.Model.{protocol, afterChecks, successors}` -/

/-- The per-call inputs supplied by the ranks at call `i` (`0 < i < checks p`):
- `gate`: a `MIN` `i32` gate (`gate_word` -> `MPI_Allreduce(MIN)` -> `gate_outcome`),
- `words`: a chunked `u64` word agreement (`word_chunk_count` / `word_chunk_bounds` /
  `words_equal`), either an intermediate non-exiting call (`isFinal = false`) or the final tail
  comparison (`isFinal = true`),
- `pass`: a pass-through collective (`counts`, `indices`, `partialsExchange`, `sumValues`,
  `sumFlags`, `maximum`, `first`, `duplicate`) that never fails the agreement phase. -/
inductive StepInputs (n : ℕ) [NeZero n] (p : Inputs n) (i : ℕ) where
  | gate (flags : Fin n → Bool)
      (hflag : ∀ r, flags r = false ↔ failsAt p i = true ∧ r ∈ p.bad)
  | words (len chunkSize : Std.Usize) (hchunk : 0 < chunkSize.val)
      (words : Fin n → Slice Std.U64) (hlen : ∀ s, (words s).length = len.val)
      (isFinal : Bool)
      (hfin : if isFinal then
        agreeWords (R := univ) univ_nonempty chunkSize.val
          (fun s (j : Fin len.val) => ((words s).val[j.val]!).val) ↔ failsAt p i = false
        else failsAt p i = false)
  | pass (op : Op) (send : Fin n → List ℤ)
      (hsame : ∀ r s, (send r).length = (send s).length)
      (hnf : failsAt p i = false)

/-- Builds the `Lockstep.Rank` program of a run from call 0's `expand_for_max` output and the
per-call `StepInputs` for `0 < i < checks p`. -/
private noncomputable def buildRank {n : ℕ} [NeZero n] (p : Inputs n)
    (hdrSent : Fin n → Slice Std.U64)
    (steps : ∀ i, 0 < i → i < checks p → StepInputs n p i) (r : Fin n) : Rank where
  calls := checks p
  op i :=
    if hi0 : i = 0 then .max
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .gate _ _ => .min
      | .words _ _ _ _ _ _ _ => .max
      | .pass op _ _ _ => op
    else .min
  send i :=
    if hi0 : i = 0 then wire (hdrSent r)
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .gate flags _ => [(indicator (flags r) : ℤ)]
      | .words _ _ _ words _ _ _ => wire (words r)
      | .pass _ send _ _ => send r
    else []
  continues i recv :=
    if hi0 : i = 0 then decide (pairedMaxAgrees (recv.map Int.toNat) 5)
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .gate _ _ => decide (recv.headD 0 ≠ 0)
      | .words len cs _ words _ isFinal _ =>
        if isFinal then
          decide (agreeWords (R := univ) univ_nonempty cs.val
            (fun s (j : Fin len.val) => ((words s).val[j.val]!).val))
        else true
      | .pass _ _ _ _ => true
    else true

private theorem buildRank_faithful {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpaired : ∀ s, (paired s).length = 10)
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false)
    (steps : ∀ i, 0 < i → i < checks p → StepInputs n p i) :
    ∃ (sent : Fin n → Slice Std.U64),
      let prog := buildRank p sent steps
      (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
        (prog s).send 0 = wire (sent s)) ∧
      (∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
        paired_max_agrees red 5#usize = ok (.Ok ((prog r).continues 0 (wire red)))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hflag,
        steps i hi0 hi = .gate flags hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (o = .Proceed ↔ (prog r).continues i [red.val] = true)) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs hcs words hlen fin hfin,
        steps i hi0 hi = .words len cs hcs words hlen fin hfin →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧
          (∀ c : Std.Usize, c.val < count.val →
            ∃ st sp : Std.Usize, word_chunk_bounds len cs c = ok (st, sp) ∧
              ∀ ch : Fin n → Slice Std.U64,
                (∀ s, wire (ch s) = ((wire (words s)).drop st.val).take (sp.val - st.val)) →
                ∀ mn mx : Slice Std.U64,
                  wire mn = sem.allreduceMin (fun s => wire (ch s)) 0 →
                  wire mx = sem.allreduceMax (fun s => wire (ch s)) 0 →
                  ∃ eq : Bool, words_equal mn mx = ok eq ∧
                    (eq = true ↔ chunkAgrees (R := univ) univ_nonempty
                      (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
                      (chunkSet cs.val len.val c.val))) ∧
          ∀ r, (prog r).continues i (receive sem prog i r) =
            if fin then decide (agreeWords (R := univ) univ_nonempty cs.val
              (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)) else true) ∧
      Faithful sem prog p := by
  choose sent hexp hsentLen hsentVal using fun s =>
    expand_for_max_spec (hdr s) (paired s) (by rw [hpaired s, hheader s])
  let prog := buildRank p sent steps
  have hsentExp : ∀ s, wire (sent s) =
      expanded (fun (i : Fin 5) => ((hdr s).val[i.val]!).val) := fun s => by
    apply List.ext_getElem
    · simp [wire_length, hsentLen s, hpaired s, expanded]
    · intro j hj1 _
      have hj10 : j < 10 := by simpa [wire_length, hsentLen s, hpaired s] using hj1
      have h1 : (wire (sent s))[j] = (wire (sent s)).getD j 0 :=
        (List.getD_eq_getElem _ _ hj1).symm
      have hexp_at : (expanded fun i : Fin 5 => ((hdr s).val[i.val]!).val)[j]'(by
            simpa [expanded] using hj10) =
          (expandedWord (fun i : Fin 5 => ((hdr s).val[i.val]!).val) j : ℤ) :=
        List.getElem_ofFn (h := hj10)
      rw [h1, wire_getD, hexp_at]
      unfold expandedWord
      by_cases hj5 : j < 5
      · simp only [hj5, ↓reduceDIte]
        have := (hsentVal s j (by rw [hheader s]; exact hj5)).1
        exact congrArg (fun x : Std.U64 => (x.val : ℤ)) this
      · simp only [hj5, ↓reduceDIte]
        have hlt5 : j - 5 < 5 := by omega
        have hmod : (j - 5) % 5 = j - 5 := Nat.mod_eq_of_lt hlt5
        have := (hsentVal s (j - 5) (by rw [hheader s]; exact hlt5)).2
        rw [hheader s, show 5 + (j - 5) = j by omega] at this
        simp only [hmod, this]
  refine ⟨sent, ?_, ?_, ?_, ?_, ?_⟩
  · intro s; exact ⟨hexp s, by simp [buildRank]⟩
  · intro r red hred
    have hlen10 : red.length = 10 := by
      rw [sem.allreduceMax_lanes 10 _ (fun s => by rw [wire_length, hsentLen s, hpaired s]) r]
        at hred
      have := congrArg List.length hred
      rwa [wire_length, List.length_ofFn] at this
    obtain ⟨res, hres, -, hok⟩ := paired_max_agrees_spec red 5#usize
    rw [hres, hok usize_half_ge_5 hlen10]
    congr 2
    have hmap : (wire red).map Int.toNat = red.val.map (·.val) := by
      simp [wire, List.map_map, Function.comp_def]
    simp [buildRank, hmap]
  · intro i hi0 hi flags hflag hstep
    choose w hw hwv using fun s => gate_word_spec (flags s)
    refine ⟨w, fun s => ⟨hw s, ?_⟩, fun r red hred => ?_⟩
    · simp only [buildRank, Nat.ne_of_gt hi0, ↓reduceDIte, hi, hstep, hwv s]
    · refine ⟨_, gate_outcome_spec (flags r) red, ?_⟩
      simp only [buildRank, Nat.ne_of_gt hi0, ↓reduceDIte, hi, hstep, List.headD_cons]
      split_ifs <;> simp_all
  · intro i hi0 hi len cs hcs words hlen fin hfin hstep
    obtain ⟨count, hcount, _, hchunks, _⟩ := agreeWords_final sem len cs hcs words hlen 0
    refine ⟨count, hcount, fun c hc => ?_, fun r => ?_⟩
    · obtain ⟨st, sp, hbounds, _, _, _, hch⟩ := hchunks c hc
      exact ⟨st, sp, hbounds, hch⟩
    · simp only [buildRank, Nat.ne_of_gt hi0, ↓reduceDIte, hi, hstep]
  · refine faithful_of (fun i hi => ?_) (fun _ => ⟨le_rfl, fun _ => rfl⟩) (fun i hi r => ?_)
    · by_cases hi0 : i = 0
      · subst hi0
        intro r s
        simp [buildRank, wire_length, hsentLen r, hsentLen s, hpaired r, hpaired s]
      · intro r s
        simp only [buildRank, hi0, ↓reduceDIte, hi]
        cases steps i (Nat.pos_of_ne_zero hi0) hi with
        | gate => simp
        | words len _ _ words hlen => simp [wire_length, hlen r, hlen s]
        | pass _ _ hsame => simp [hsame r s]
    · by_cases hi0 : i = 0
      · subst hi0
        have hkey' : (∀ r s, (fun (j : Fin 5) => ((hdr r).val[j.val]!).val) =
              fun (j : Fin 5) => ((hdr s).val[j.val]!).val) ↔ mismatch p = false := by
          rw [← hkey]
          constructor
          · intro h r s
            apply List.ext_getElem (by rw [← Slice.length, hheader r, ← Slice.length, hheader s])
            intro j hj1 hj2
            have hj5 : j < 5 := by simpa [Slice.length, hheader r] using hj1
            have := congrFun (h r s) ⟨j, hj5⟩
            simp only [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hj1,
              List.getElem?_eq_getElem hj2, Option.getD_some] at this
            exact UScalar.eq_of_val_eq this
          · intro h r s; funext j; rw [h r s]
        exact header_continues hs (fun s (j : Fin 5) => ((hdr s).val[j.val]!).val)
          (fun s j => ((hdr s).val[j.val]!).hBounds)
          (fun s => ⟨by simp [buildRank], by simp [buildRank, hsentExp s],
            fun recv => by simp [buildRank]⟩)
          hkey' r
      · have hmix : mismatch p = false := by
          by_contra hm
          rw [Bool.not_eq_false] at hm
          simp [checks, hm] at hi
          omega
        have hpos : 0 < i := Nat.pos_of_ne_zero hi0
        cases hst : steps i hpos hi with
        | gate flags hflag =>
          exact gate_continues hs hmix hi flags
            (fun s => ⟨by simp [buildRank, hi0, hi, hst],
              by simp [buildRank, hi0, hi, hst],
              fun recv => by simp [buildRank, hi0, hi, hst]⟩)
            hflag r
        | words len cs hcs words hlen isFinal hfin =>
          rw [continue_iff_not_fails hmix hi]
          simp only [buildRank, hi0, ↓reduceDIte, hi, hst]
          cases isFinal
          · simp only [Bool.false_eq_true, ↓reduceIte] at hfin ⊢
            simp [hfin]
          · simp only [↓reduceIte] at hfin ⊢
            rw [Bool.eq_iff_iff, decide_eq_true_eq, hfin]
            cases failsAt p i <;> simp
        | pass op send hsame hnf =>
          rw [continue_iff_not_fails hmix hi, hnf]
          simp [buildRank, hi0, hi, hst]

/-- **`CollectiveProtocol.Model.protocol`** (`SpatialRemapPlan::prepare` / `apply_views`):
composing the extracted header (`expand_for_max`, `paired_max_agrees`), gate (`gate_word`,
`gate_outcome`) and word-comparison (`word_chunk_count`, `word_chunk_bounds`, `words_equal`)
kernels under `MpiSemantics` produces a lockstep Rust system that simulates `Model.protocol p` and
whose fair traces reach `Model.afterChecks p`. -/
theorem protocol_final {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpaired : ∀ s, (paired s).length = 10)
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false)
    (steps : ∀ i, 0 < i → i < checks p → StepInputs n p i) :
    ∃ prog : Fin n → Rank,
      (∃ sent : Fin n → Slice Std.U64,
        (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
          (prog s).send 0 = wire (sent s)) ∧
        ∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          paired_max_agrees red 5#usize = ok (.Ok ((prog r).continues 0 (wire red)))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hflag,
        steps i hi0 hi = .gate flags hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (o = .Proceed ↔ (prog r).continues i [red.val] = true)) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs hcs words hlen fin hfin,
        steps i hi0 hi = .words len cs hcs words hlen fin hfin →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧
          (∀ c : Std.Usize, c.val < count.val →
            ∃ st sp : Std.Usize, word_chunk_bounds len cs c = ok (st, sp) ∧
              ∀ ch : Fin n → Slice Std.U64,
                (∀ s, wire (ch s) = ((wire (words s)).drop st.val).take (sp.val - st.val)) →
                ∀ mn mx : Slice Std.U64,
                  wire mn = sem.allreduceMin (fun s => wire (ch s)) 0 →
                  wire mx = sem.allreduceMax (fun s => wire (ch s)) 0 →
                  ∃ eq : Bool, words_equal mn mx = ok eq ∧
                    (eq = true ↔ chunkAgrees (R := univ) univ_nonempty
                      (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
                      (chunkSet cs.val len.val c.val))) ∧
          ∀ r, (prog r).continues i (receive sem prog i r) =
            if fin then decide (agreeWords (R := univ) univ_nonempty cs.val
              (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)) else true) ∧
      (system sem prog).Refines (protocol p) (view p) ∧
      ∀ x, (system sem prog).Trace x → (system sem prog).Fair x →
        ∃ t, Done (x t) ∧ view p (x t) = afterChecks p := by
  obtain ⟨sent, h0, h0p, hgate, hwords, hfaith⟩ :=
    buildRank_faithful sem p hs hdr paired hheader hpaired hkey steps
  exact ⟨buildRank p sent steps, ⟨sent, h0, h0p⟩, hgate, hwords,
    refines hfaith hs, fun x htr hfair =>
      let ⟨t, ht⟩ := eventually_after_checks hfaith htr hfair
      ⟨t, fun r => ⟨_, (ht t le_rfl).1 r⟩, (ht t le_rfl).2⟩⟩

/-- **`CollectiveProtocol.Model.afterChecks`** (`SpatialRemapPlan::prepare` / `apply_views`):
every reachable terminal state of the kernel-backed lockstep system agrees on
`!(mismatch p || failed p)` and projects to `Model.afterChecks p`, and every fair trace reaches
it. -/
theorem afterChecks_final {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpaired : ∀ s, (paired s).length = 10)
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false)
    (steps : ∀ i, 0 < i → i < checks p → StepInputs n p i) :
    ∃ prog : Fin n → Rank,
      (∃ sent : Fin n → Slice Std.U64,
        (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
          (prog s).send 0 = wire (sent s)) ∧
        ∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          paired_max_agrees red 5#usize = ok (.Ok ((prog r).continues 0 (wire red)))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hflag,
        steps i hi0 hi = .gate flags hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (o = .Proceed ↔ (prog r).continues i [red.val] = true)) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs hcs words hlen fin hfin,
        steps i hi0 hi = .words len cs hcs words hlen fin hfin →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧
          (∀ c : Std.Usize, c.val < count.val →
            ∃ st sp : Std.Usize, word_chunk_bounds len cs c = ok (st, sp) ∧
              ∀ ch : Fin n → Slice Std.U64,
                (∀ s, wire (ch s) = ((wire (words s)).drop st.val).take (sp.val - st.val)) →
                ∀ mn mx : Slice Std.U64,
                  wire mn = sem.allreduceMin (fun s => wire (ch s)) 0 →
                  wire mx = sem.allreduceMax (fun s => wire (ch s)) 0 →
                  ∃ eq : Bool, words_equal mn mx = ok eq ∧
                    (eq = true ↔ chunkAgrees (R := univ) univ_nonempty
                      (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
                      (chunkSet cs.val len.val c.val))) ∧
          ∀ r, (prog r).continues i (receive sem prog i r) =
            if fin then decide (agreeWords (R := univ) univ_nonempty cs.val
              (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)) else true) ∧
      (∀ x, (system sem prog).Reachable x → Done x →
        view p x = afterChecks p ∧
        ∀ r, x r = .stopped (!(mismatch p || failed p))) ∧
      ∀ x, (system sem prog).Trace x → (system sem prog).Fair x →
        ∃ t, Done (x t) ∧ view p (x t) = afterChecks p := by
  obtain ⟨sent, h0, h0p, hgate, hwords, hfaith⟩ :=
    buildRank_faithful sem p hs hdr paired hheader hpaired hkey steps
  refine ⟨buildRank p sent steps, ⟨sent, h0, h0p⟩, hgate, hwords, fun x hreach hdone => ?_,
    fun x htr hfair =>
      let ⟨t, ht⟩ := eventually_after_checks hfaith htr hfair
      ⟨t, fun r => ⟨_, (ht t le_rfl).1 r⟩, (ht t le_rfl).2⟩⟩
  rcases inv_reachable hfaith hreach with ⟨i, _, hall⟩ | hstop
  · obtain ⟨b, hb⟩ := hdone 0
    rcases hall 0 with h | h <;> rw [hb] at h <;> cases h
  · refine ⟨?_, hstop⟩
    unfold view
    rw [hstop 0]
    cases h : (mismatch p || failed p)
    · rfl
    · simp [afterChecks, h]

/-- **`CollectiveProtocol.Model.successors`** (`SpatialRemapPlan::prepare` / `apply_views`):
every step of the kernel-backed lockstep system is either a rank-local stutter or a transition in
`Model.successors p`, and for `.apply` after agreement succeeds, each per-rank pack step and the
final payload join lie in `Model.successors p`. -/
theorem successors_final {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpaired : ∀ s, (paired s).length = 10)
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false)
    (steps : ∀ i, 0 < i → i < checks p → StepInputs n p i) :
    ∃ prog : Fin n → Rank,
      (∃ sent : Fin n → Slice Std.U64,
        (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
          (prog s).send 0 = wire (sent s)) ∧
        ∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          paired_max_agrees red 5#usize = ok (.Ok ((prog r).continues 0 (wire red)))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hflag,
        steps i hi0 hi = .gate flags hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (o = .Proceed ↔ (prog r).continues i [red.val] = true)) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs hcs words hlen fin hfin,
        steps i hi0 hi = .words len cs hcs words hlen fin hfin →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧
          (∀ c : Std.Usize, c.val < count.val →
            ∃ st sp : Std.Usize, word_chunk_bounds len cs c = ok (st, sp) ∧
              ∀ ch : Fin n → Slice Std.U64,
                (∀ s, wire (ch s) = ((wire (words s)).drop st.val).take (sp.val - st.val)) →
                ∀ mn mx : Slice Std.U64,
                  wire mn = sem.allreduceMin (fun s => wire (ch s)) 0 →
                  wire mx = sem.allreduceMax (fun s => wire (ch s)) 0 →
                  ∃ eq : Bool, words_equal mn mx = ok eq ∧
                    (eq = true ↔ chunkAgrees (R := univ) univ_nonempty
                      (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
                      (chunkSet cs.val len.val c.val))) ∧
          ∀ r, (prog r).continues i (receive sem prog i r) =
            if fin then decide (agreeWords (R := univ) univ_nonempty cs.val
              (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)) else true) ∧
      (∀ x y, (system sem prog).Reachable x → (system sem prog).next x y →
        view p y = view p x ∨
        ∃ e, (e, view p y) ∈ successors p (view p x)) ∧
      (∀ left : Finset (Fin n), ∀ r ∈ left,
        (.pack r, .packing (left.erase r)) ∈ successors p (.packing left)) ∧
      (.join, .applied) ∈ successors p (.packing ∅) := by
  obtain ⟨sent, h0, h0p, hgate, hwords, hfaith⟩ :=
    buildRank_faithful sem p hs hdr paired hheader hpaired hkey steps
  have href := refines hfaith hs
  refine ⟨buildRank p sent steps, ⟨sent, h0, h0p⟩, hgate, hwords, fun x y hreach hstep => ?_,
    fun left r hr => ?_, ?_⟩
  · rcases href.simulate x y hreach hstep with hnext | hstut
    · exact .inr hnext
    · exact .inl hstut.symm
  · have hne : left ≠ ∅ := Finset.nonempty_iff_ne_empty.mp ⟨r, hr⟩
    simp only [successors, hne, ↓reduceIte, List.mem_map, List.mem_filter,
      List.mem_finRange, true_and, decide_eq_true_eq]
    exact ⟨r, hr, rfl⟩
  · simp [successors]

/-- Non-vacuity witness: `StepInputs` is inhabited for a mixed `prepare`/`apply` header rejection
(`mismatch p = true`, `checks p = 1`) and `protocol_final` applies. -/
example :
    let p : Inputs 2 :=
      { api := fun r => if r = 0 then .prepare else .apply
        fault := "none", bad := ∅, root := 0, nonempty := ∅, batches := 1 }
    ∃ hdr paired : Fin 2 → Slice Std.U64,
      (∀ s, (hdr s).length = 5) ∧ (∀ s, (paired s).length = 10) ∧
      ((∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false) ∧
      Nonempty (∀ i, 0 < i → i < checks p → StepInputs 2 p i) := by
  intro p
  let h0 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3601#u64, 3#u64, 2#u64, 0#u64]).to_slice
  let h1 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3602#u64, 3#u64, 2#u64, 65#u64]).to_slice
  let z10 : Slice Std.U64 :=
    (Array.make 10#usize [0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64]).to_slice
  refine ⟨fun r => if r = 0 then h0 else h1, fun _ => z10,
    fun s => by fin_cases s <;> rfl,
    fun _ => rfl,
    ?_, ⟨fun i hi0 hi => by
      have hm : mismatch p = true := by decide
      simp [checks, hm] at hi
      omega⟩⟩
  have hm : mismatch p = true := by decide
  rw [hm]
  simp only [Bool.true_eq_false, iff_false, not_forall]
  refine ⟨0, 1, ?_⟩
  decide

end PencilSpec.Impl.Array.SpatialRemapProtocolRefinement
