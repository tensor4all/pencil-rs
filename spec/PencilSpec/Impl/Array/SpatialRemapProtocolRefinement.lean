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
`PencilSpec.Algorithm.MpiSemantics` and `HeaderGateRefinement`:

- `words_equal_spec`, `word_chunk_count_spec`, `word_chunk_bounds_spec`: exact specs for all
  `usize` widths (`32`- and `64`-bit).
- `agreeWords_final`: refines `Preflight.agreeWords` (`preflight.rs::agree_words`), tying the
  extracted per-chunk `words_equal` fold `foldChunkEqual` over one family of received `MIN`/`MAX`
  buffers directly to `Preflight.agreeWords`.
- `agreePlan_final`: refines `SpatialRemap.Agreement.agreePlan`
  (`spatial_remap.rs::agree_plan_descriptor`), staged strictly in Rust execution order: checked
  descriptor-length and `u64` conversion gates (proved to pass on every `usize`-bounded call),
  1-word length agreement, allocation gate, and 64-word chunked descriptor agreement whose
  `foldChunkEqual` decides the returned `Except Error Unit`.
- `chunked_final`, `descriptor_final`: refine `CollectiveProtocol.Plan.chunked` and
  `CollectiveProtocol.Plan.descriptor`.
- `protocol_final`, `afterChecks_final`, `successors_final`: compose the extracted header, gate,
  and per-chunk `MIN`/`MAX` word-comparison kernels into a stateful phase-indexed Rust protocol
  system `protoSystem` (with separate native-collective ops, local post-descriptor ZST exit,
  same-API header rejection, and actual `apply_views` `.packing` -> `.applied` transitions) and
  refine `CollectiveProtocol.Model.{protocol, afterChecks, successors}`.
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

private instance : DecidableEq GateOutcome := fun a b => by
  cases a <;> cases b <;> first | exact isTrue rfl | exact isFalse (fun h => by cases h)

private lemma usize_max_le_u64_max : Usize.max ≤ U64.max := by
  have hmax := usize_max_eq
  have hbits : System.Platform.numBits = 32 ∨ System.Platform.numBits = 64 :=
    System.Platform.numBits_eq
  have hu64 : U64.max = 2 ^ 64 - 1 := by
    have h1 : (U64.max : ℕ) = 18446744073709551615 := by simp [U64.max, U64.numBits]
    omega
  rcases hbits with h32 | h64 <;> rw [hmax, hu64]
  · rw [h32]; norm_num
  · rw [h64]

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

/-! ## Helper: Rust's `equal &= words_equal(...)` fold and one MIN/MAX chunk comparison -/

/-- Rust's `equal = true; for c in 0..count { equal &= eq(c); }`. -/
def foldChunkEqual {m : ℕ} (eq : Fin m → Bool) : Bool :=
  (List.ofFn eq).foldl (fun acc b => acc && b) true

private lemma foldl_and_init (l : List Bool) (init : Bool) :
    l.foldl (fun acc b => acc && b) init = (init && l.foldl (fun acc b => acc && b) true) := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Bool.true_and]
    rw [ih (init && x), ih x, Bool.and_assoc]

lemma foldChunkEqual_eq_true_iff {m : ℕ} (eq : Fin m → Bool) :
    foldChunkEqual eq = true ↔ ∀ c : Fin m, eq c = true := by
  unfold foldChunkEqual
  have hlist : ∀ l : List Bool, l.foldl (fun acc b => acc && b) true = true ↔ ∀ b ∈ l, b = true := by
    intro l
    induction l with
    | nil => simp
    | cons x xs ih =>
      simp only [List.foldl_cons, Bool.true_and, List.mem_cons, forall_eq_or_imp]
      rw [foldl_and_init xs x, Bool.and_eq_true, ih]
  rw [hlist]
  simp only [List.mem_ofFn, forall_exists_index, forall_apply_eq_imp_iff]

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
`SpatialRemapPlan::prepare`): `word_chunk_count` computes `chunkCount`, every chunk `c < count` is
sliced by `word_chunk_bounds`, reduced via `allreduceMin` and `allreduceMax`, and compared by
`words_equal`. The single accumulated fold `foldChunkEqual eq` (`equal &= words_equal(...)`) over
that run's received buffers equals `Preflight.agreeWords`. -/
theorem agreeWords_final (sem : MpiSemantics k) (len chunkSize : Std.Usize)
    (hchunk : 0 < chunkSize.val) (words : Fin k → Slice Std.U64)
    (hlen : ∀ s, (words s).length = len.val) (r : Fin k) :
    ∃ count : Std.Usize, word_chunk_count len chunkSize = ok count ∧
      count.val = chunkCount chunkSize.val len.val ∧
      ∃ bounds : Fin count.val → Std.Usize × Std.Usize,
        (∀ c : Std.Usize, (hc : c.val < count.val) →
          word_chunk_bounds len chunkSize c = ok (bounds ⟨c.val, hc⟩) ∧
          (bounds ⟨c.val, hc⟩).1.val = c.val * chunkSize.val ∧
          (bounds ⟨c.val, hc⟩).2.val =
            (bounds ⟨c.val, hc⟩).1.val + min chunkSize.val (len.val - (bounds ⟨c.val, hc⟩).1.val) ∧
          (bounds ⟨c.val, hc⟩).2.val ≤ len.val) ∧
        ∀ (chunks : Fin count.val → Fin k → Slice Std.U64),
          (∀ c s, wire (chunks c s) =
            ((wire (words s)).drop (bounds c).1.val).take ((bounds c).2.val - (bounds c).1.val)) →
          ∀ (minBuf maxBuf : Fin count.val → Slice Std.U64),
            (∀ c, wire (minBuf c) = sem.allreduceMin (fun s => wire (chunks c s)) r) →
            (∀ c, wire (maxBuf c) = sem.allreduceMax (fun s => wire (chunks c s)) r) →
            ∃ eq : Fin count.val → Bool,
              (∀ c, words_equal (minBuf c) (maxBuf c) = ok (eq c)) ∧
              (foldChunkEqual eq = true ↔
                agreeWords (R := univ) univ_nonempty chunkSize.val
                  (fun s (i : Fin len.val) => ((words s).val[i.val]!).val)) := by
  obtain ⟨count, hcount, hcv⟩ := word_chunk_count_spec len chunkSize
  have hne : chunkSize.val ≠ 0 := by omega
  have hcc : count.val = chunkCount chunkSize.val len.val := by simpa [hne] using hcv
  have hltPow := usize_max_lt_pow
  have hcnt_le : count.val ≤ Usize.max := usize_val_le_max count
  have hb_ex : ∀ c : Fin count.val,
      ∃ p : Std.Usize × Std.Usize,
        word_chunk_bounds len chunkSize (UScalar.ofNatCore c.val (by omega)) = ok p ∧
        p.1.val = c.val * chunkSize.val ∧
        p.2.val = p.1.val + min chunkSize.val (len.val - p.1.val) ∧
        p.2.val ≤ len.val := by
    intro c
    have hclt : (UScalar.ofNatCore c.val (by omega) : Std.Usize).val <
        chunkCount chunkSize.val len.val := by
      change c.val < chunkCount chunkSize.val len.val
      rw [← hcc]; exact c.isLt
    obtain ⟨st, sp, hok, h1, h2, h3⟩ :=
      word_chunk_bounds_spec len chunkSize (UScalar.ofNatCore c.val (by omega)) hchunk hclt
    exact ⟨(st, sp), hok, h1, h2, h3⟩
  choose bounds hbounds hst hsp hle using hb_ex
  refine ⟨count, hcount, hcc, bounds, fun c hc => ?_, fun chunks hch minBuf maxBuf hmin hmax => ?_⟩
  · have hceq : UScalar.ofNatCore c.val (by omega) = c := UScalar.eq_of_val_eq rfl
    exact ⟨by simpa only [hceq] using hbounds ⟨c.val, hc⟩,
      hst ⟨c.val, hc⟩, hsp ⟨c.val, hc⟩, hle ⟨c.val, hc⟩⟩
  · have hstep : ∀ c : Fin count.val,
        ∃ b : Bool, words_equal (minBuf c) (maxBuf c) = ok b ∧
          (b = true ↔ chunkAgrees (R := univ) univ_nonempty
            (fun s (i : Fin len.val) => ((words s).val[i.val]!).val)
            (chunkSet chunkSize.val len.val c.val)) := fun c =>
      chunk_compare_step sem len chunkSize hchunk words hlen r
        (UScalar.ofNatCore c.val (by omega)) (bounds c).1 (bounds c).2
        (hst c) (hsp c) (hle c) (chunks c) (hch c) (minBuf c) (maxBuf c) (hmin c) (hmax c)
    choose eq heq hiff using hstep
    refine ⟨eq, heq, ?_⟩
    rw [foldChunkEqual_eq_true_iff]
    unfold agreeWords chunkTrace
    simp only [List.mem_map, List.mem_range, forall_exists_index, and_imp,
      forall_apply_eq_imp_iff₂, ← hcc]
    constructor
    · intro h c hc
      exact (hiff ⟨c, hc⟩).mp (h ⟨c, hc⟩)
    · intro h c
      exact (hiff c).mpr (h c.val c.isLt)

/-! ## 2. `SpatialRemap.Agreement.agreePlan` (`spatial_remap.rs::agree_plan_descriptor`) -/

/-- **`SpatialRemap.Agreement.agreePlan`** (`spatial_remap.rs::agree_plan_descriptor`, reached
from `SpatialRemapPlan::prepare`): staged in exact Rust execution order.
On the `usize`-bounded domain (`hfit`), the `descriptor_length` and `u64::try_from` gates both
pass (`Usize.max ≤ U64.max` on 32- and 64-bit targets); stage 1 agrees the 1-word descriptor length
(`words_equal`), stage 2 agrees the allocation/fill gate (`gate_word`, `gate_outcome`), and stage 3
runs the 64-word chunked comparison (`agreeWords_final`) whose accumulated fold `foldChunkEqual eq`
directly determines `agreePlan calls allocates r`. -/
theorem agreePlan_final {N M : ℕ} (sem : MpiSemantics k) (calls : Fin k → RemapCall N M)
    (hfit : ∀ s, (calls s).words.length ≤ Usize.max)
    (allocates : Fin k → Bool) (r : Fin k) :
    (∀ s, (calls s).words.length ≤ U64.max) ∧
    (∃ dlw : Fin k → Std.I32, (∀ s, gate_word true = ok (dlw s)) ∧
      ∀ dlRed : Std.I32, [dlRed.val] = sem.allreduceMin (fun s => [(dlw s).val]) r →
        gate_outcome true dlRed = ok .Proceed) ∧
    (∃ lww : Fin k → Std.I32, (∀ s, gate_word true = ok (lww s)) ∧
      ∀ lwRed : Std.I32, [lwRed.val] = sem.allreduceMin (fun s => [(lww s).val]) r →
        gate_outcome true lwRed = ok .Proceed) ∧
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
                        ∃ bounds : Fin count.val → Std.Usize × Std.Usize,
                          (∀ c : Std.Usize, (hc : c.val < count.val) →
                            word_chunk_bounds (desc r).len 64#usize c = ok (bounds ⟨c.val, hc⟩) ∧
                            (bounds ⟨c.val, hc⟩).1.val = c.val * 64 ∧
                            (bounds ⟨c.val, hc⟩).2.val =
                              (bounds ⟨c.val, hc⟩).1.val +
                                min 64 ((calls r).words.length - (bounds ⟨c.val, hc⟩).1.val) ∧
                            (bounds ⟨c.val, hc⟩).2.val ≤ (calls r).words.length) ∧
                          ∀ (chunks : Fin count.val → Fin k → Slice Std.U64),
                            (∀ c s, wire (chunks c s) =
                              ((wire (desc s)).drop (bounds c).1.val).take
                                ((bounds c).2.val - (bounds c).1.val)) →
                            ∀ (minBuf maxBuf : Fin count.val → Slice Std.U64),
                              (∀ c, wire (minBuf c) =
                                sem.allreduceMin (fun s => wire (chunks c s)) r) →
                              (∀ c, wire (maxBuf c) =
                                sem.allreduceMax (fun s => wire (chunks c s)) r) →
                              ∃ eq : Fin count.val → Bool,
                                (∀ c, words_equal (minBuf c) (maxBuf c) = ok (eq c)) ∧
                                agreePlan calls allocates r =
                                  if foldChunkEqual eq then Except.ok ()
                                  else Except.error .descriptorMismatch := by
  have hgateTrue : ∃ w : Fin k → Std.I32, (∀ s, gate_word true = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        gate_outcome true red = ok .Proceed := by
    obtain ⟨w, hw, hgo⟩ := gate_composed sem (fun _ => true) r
    have hcv : collectiveValid (R := univ) univ_nonempty (fun _ : Fin k => true) = true :=
      (collectiveValid_iff univ_nonempty _).mpr fun _ _ => rfl
    refine ⟨w, hw, fun red hred => ?_⟩
    simpa [hcv] using hgo red hred
  refine ⟨fun s => le_trans (hfit s) usize_max_le_u64_max, hgateTrue, hgateTrue, ?_⟩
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
      obtain ⟨count, hcount, hcv64, bounds, hbounds, hchunks⟩ :=
        agreeWords_final sem (desc r).len 64#usize (by decide) desc hdescLen r
      have h64 : (64#usize : Std.Usize).val = 64 := rfl
      refine ⟨count, hcount, by simpa [hdrLen, h64] using hcv64, bounds, ?_, ?_⟩
      · intro c hc
        obtain ⟨hb1, hb2, hb3, hb4⟩ := hbounds c hc
        exact ⟨hb1, by simpa [h64] using hb2, by simpa [hdrLen, h64] using hb3,
          by simpa [hdrLen] using hb4⟩
      · intro chunks hch minBuf maxBuf hmin hmax
        obtain ⟨eq, heq, hfoldIff⟩ := hchunks chunks hch minBuf maxBuf hmin hmax
        refine ⟨eq, heq, ?_⟩
        unfold agreePlan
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
            foldChunkEqual eq = true := by
          rw [reductionsEqual_iff _ _ hsameLen, hfoldIff,
            agreeWords_iff_all_eq univ_nonempty (64#usize : Std.Usize).val (by decide)]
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
            have hjr : j < (desc r).len.val := hdrLen.symm ▸ (hsameLen s ▸ hj1)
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
        cases hfe : foldChunkEqual eq
        · have hnot : ¬ reductionsEqual (fun s => (calls s).words) (calls r).words.length :=
            fun h => by rw [hredIff.mp h] at hfe; cases hfe
          simp [hnot]
        · have hok : reductionsEqual (fun s => (calls s).words) (calls r).words.length :=
            hredIff.mpr hfe
          simp [hok]
    · simp only [hv, Bool.false_eq_true, ↓reduceIte]
      have hagreeErr : agree .preconditionFailed
          (fun s => if allocates s then .ok () else .error .allocationFailed) r =
          if allocates r then .error .preconditionFailed else .error .allocationFailed := by
        unfold agree
        have hcv' : collectiveValid (R := univ) univ_nonempty
            (fun s => (if allocates s then Except.ok () else .error Error.allocationFailed).isOk) =
            false := by
          have heq : (fun s => (if allocates s then Except.ok () else
              .error Error.allocationFailed).isOk) = allocates := funext fun s => by
            cases allocates s <;> rfl
          simpa [heq] using hv
        cases har : allocates r <;> simp [hcv', har]
      cases har : allocates r
      · simp only [Bool.false_eq_true, ↓reduceIte]
        unfold agreePlan
        rw [ite_eq_right (not_not.mpr hsameInfSup), hagreeErr, har]
        rfl
      · simp only [↓reduceIte]
        unfold agreePlan
        rw [ite_eq_right (not_not.mpr hsameInfSup), hagreeErr, har]
        rfl
  · have hneq : univ.inf' univ_nonempty (fun s => (calls s).words.length) ≠
        univ.sup' univ_nonempty (fun s => (calls s).words.length) := fun h => hleq (hlenIff.mpr h)
    simp only [hleq, decide_false, Bool.not_false, ↓reduceIte]
    unfold agreePlan
    rw [ite_eq_left hneq]

/-! ## 3. `CollectiveProtocol.Plan.chunked` and `Plan.descriptor` -/

private lemma list_ofFn_succ_last {α : Type} {n : ℕ} (f : Fin (n + 1) → α) :
    List.ofFn f = List.ofFn (fun i : Fin n => f i.castSucc) ++ [f (Fin.last n)] := by
  apply List.ext_getElem
  · simp
  · intro i hi1 hi2
    rw [List.getElem_ofFn]
    by_cases hlt : i < n
    · rw [List.getElem_append_left (by simp [hlt]), List.getElem_ofFn]; rfl
    · have heq : i = n := by simp at hi1; omega
      subst heq
      rw [List.getElem_append_right (by simp)]
      simp; rfl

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
      have hreidx : (List.ofFn fun c : Fin count.val =>
          compareWords (if c.val + 1 < count.val then headPhase else tailPhase) dtype
            ((bounds c).2.val - (bounds c).1.val)) =
          List.ofFn fun c : Fin (full + 1) =>
            if c.val < full then compareWords headPhase dtype chunkSize.val
            else compareWords tailPhase dtype (len.val - full * chunkSize.val) := by
        apply List.ext_getElem
        · simp [hcount_eq]
        · intro i hi1 hi2
          rw [List.getElem_ofFn, List.getElem_ofFn]
          have hi : i < full + 1 := by simpa using hi2
          exact hbody ⟨i, hi⟩
      rw [hreidx, list_ofFn_succ_last, List.flatten_append, List.flatten_cons, List.flatten_nil,
        List.append_nil]
      have hpref : (List.ofFn fun i : Fin full =>
          if i.castSucc.val < full then compareWords headPhase dtype chunkSize.val
          else compareWords tailPhase dtype (len.val - full * chunkSize.val)) =
          List.ofFn fun _ : Fin full => compareWords headPhase dtype chunkSize.val := by
        congr 1; funext i; simp [i.isLt]
      rw [hpref, list_ofFn_const_flatten]
      simp only [Fin.val_last, lt_self_iff_false, ↓reduceIte]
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
`chunked_final` to `dtype = "u64"`, `headPhase = "chunk"`, `tailPhase = "tail"`. -/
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

/-- Blocking MPI collective operations issued along `CollectiveProtocol.Plan.trace`. -/
inductive WireOp where
  | allreduceMin
  | allreduceMax
  | allreduceSum
  | allgather
  | alltoall
  | alltoallv
  | commDup
  deriving DecidableEq, Repr

/-- The wire collective operation of a `Plan.Call`. -/
def wireOpOfCall (c : PencilSpec.Algorithm.Array.CollectiveProtocol.Plan.Call) : WireOp :=
  if c.wire.kind = "Allreduce" then
    if c.wire.op = "MIN" then .allreduceMin
    else if c.wire.op = "MAX" then .allreduceMax
    else .allreduceSum
  else if c.wire.kind = "Allgather" then .allgather
  else if c.wire.kind = "Alltoall" then .alltoall
  else if c.wire.kind = "Alltoallv" then .alltoallv
  else .commDup

/-- Non-decision / native collective phases in `Plan.trace` (distinct from header, gates, and
chunked `compareWords` calls). -/
def nativePhases : List String :=
  ["counts", "indices", "partialsExchange", "sumValues", "sumFlags", "sumOverflow",
    "maximum", "first", "duplicate"]

/-- The `i`-th wire call of a run's `Plan.trace`. -/
def callAt {n : ℕ} [NeZero n] (p : Inputs n) (i : ℕ) :
    PencilSpec.Algorithm.Array.CollectiveProtocol.Plan.Call :=
  (trace p.shape (p.api 0) p.fault).getD i header

/-- The `cIdx`-th chunk slice of `words` (exact width `min cs (len - cIdx * cs)`). -/
def chunkWire (words : Slice Std.U64) (len cs cIdx : Std.Usize) : List ℤ :=
  let start := cIdx.val * cs.val
  let width := min cs.val (len.val - start)
  ((wire words).drop start).take width

/-- Per-rank local state of the stateful Rust protocol machine:
- `ready i acc pm` / `waiting i acc pm`: before/blocked in wire call `i`, carrying the running
  `agree_words` equality accumulator `acc` and the received `MIN` buffer `pm` between paired
  `MIN`/`MAX` chunk calls;
- `packing packed`: post-agreement `apply_views` state (`false` before `pack_payload`, `true`
  after);
- `applied`: post-payload `values` (`Alltoallv`) completion of `apply_views`;
- `stopped passed`: agreement exit for rejected runs or non-`apply` runs. -/
inductive ProtoLocal where
  | ready (i : ℕ) (acc : Bool) (pendingMin : Option (List ℤ))
  | waiting (i : ℕ) (acc : Bool) (pendingMin : Option (List ℤ))
  | packing (packed : Bool)
  | applied
  | stopped (passed : Bool)
  deriving DecidableEq

/-- One `MPI_Alltoallv` call's per-rank logical send payload and peerwise count matrices,
constrained by MPI's pairwise count-matching contract (`sendCounts r p = recvCounts p r`) and
send-buffer length consistency (`(send r).length = ∑ p, sendCounts r p`), allowing uneven per-rank
totals across ranks (for example `[30, 30, 40, 40]` on uneven 4-rank pencils). -/
structure AlltoallvCall (n : ℕ) where
  send : Fin n → List ℤ
  sendCounts : Fin n → Fin n → ℕ
  recvCounts : Fin n → Fin n → ℕ
  hsendLen : ∀ r, (send r).length = ∑ p : Fin n, sendCounts r p
  hmatch : ∀ r p, sendCounts r p = recvCounts p r

/-- One rank's stateful wire-protocol program on an `n`-rank communicator. -/
structure ProtoRank (n : ℕ) where
  calls : ℕ
  isApply : Bool
  op : ℕ → WireOp
  send : ℕ → List ℤ
  sendCounts : ℕ → Fin n → ℕ
  recvCounts : ℕ → Fin n → ℕ
  step : ℕ → Bool → Option (List ℤ) → List ℤ → ProtoLocal

/-- What rank `r` receives from `MpiSemantics` at call `i`; native non-`MIN`/`MAX`/`Allgather`
joins are modeled separately from `allreduceMin`/`allreduceMax`. -/
def protoReceive {n : ℕ} [NeZero n] (sem : MpiSemantics n) (prog : Fin n → ProtoRank n)
    (i : ℕ) (r : Fin n) : List ℤ :=
  match (prog r).op i with
  | .allreduceMin => sem.allreduceMin (fun s => (prog s).send i) r
  | .allreduceMax => sem.allreduceMax (fun s => (prog s).send i) r
  | .allgather => sem.allgather (fun s => (prog s).send i) r
  | _ => []

/-- Call `i` is a matched blocking collective, dispatched by wire operation:
- every rank issues the same wire operation `(prog r).op i`;
- for `Alltoallv`, each rank's send buffer length equals the sum of its per-peer send counts
  `∑ p, (prog r).sendCounts i p` (permitting uneven per-rank totals across ranks) and every peer
  pair satisfies MPI's pairwise count contract
  `(prog r).sendCounts i p = (prog p).recvCounts i r`;
- for all uniform collectives (`Allreduce`, `Allgather`, `Alltoall`, `Comm_dup`), every rank passes
  the same send length `((prog r).send i).length = ((prog s).send i).length`. -/
def ProtoMatched {n : ℕ} (prog : Fin n → ProtoRank n) (i : ℕ) : Prop :=
  (∀ r s, (prog r).op i = (prog s).op i) ∧
  ∀ r, match (prog r).op i with
    | .alltoallv =>
      ((prog r).send i).length = ∑ p : Fin n, (prog r).sendCounts i p ∧
      ∀ p : Fin n, (prog r).sendCounts i p = (prog p).recvCounts i r
    | _ => ∀ s, ((prog r).send i).length = ((prog s).send i).length

/-- The stateful Rust protocol transition system (agreement phase + `apply_views` `pack_payload`
and `values` `Alltoallv` payload phase). The post-packing `.packing true -> .applied` join uses the
same `ProtoMatched` native-collective contract at call index `(prog 0).calls` (`Plan.values`,
`WireOp.alltoallv`). -/
def protoSystem {n : ℕ} [NeZero n] (sem : MpiSemantics n) (prog : Fin n → ProtoRank n) :
    System (Fin n → ProtoLocal) where
  init x := ∀ r, x r = .ready 0 true none
  next x y :=
    (∃ r i acc pm, x r = .ready i acc pm ∧ y = Function.update x r (.waiting i acc pm)) ∨
    (∃ i, (∀ r, ∃ acc pm, x r = .waiting i acc pm) ∧ ProtoMatched prog i ∧
      ∀ r, match x r with
        | .waiting _ acc pm => y r = (prog r).step i acc pm (protoReceive sem prog i r)
        | _ => False) ∨
    ((∀ s, ∃ b, x s = .packing b) ∧ ∃ r, x r = .packing false ∧
      y = Function.update x r (.packing true)) ∨
    ((∀ r, x r = .packing true) ∧
      (∀ r, (prog r).op (prog 0).calls = .alltoallv) ∧
      ProtoMatched prog (prog 0).calls ∧
      ∀ r, y r = .applied)

/-- Projection from the Rust protocol state to `CollectiveProtocol.Model.Stage n`. -/
def protoView {n : ℕ} [NeZero n] (p : Inputs n) (x : Fin n → ProtoLocal) : Stage n :=
  match x 0 with
  | .ready i _ _ | .waiting i _ _ => .check i
  | .packing _ => .packing (univ.filter fun r => x r = .packing false)
  | .applied => .applied
  | .stopped false => .rejected
  | .stopped true => afterChecks p

/-- Every rank has exited the agreement phase (either rejected/finished or entered `.packing`). -/
def ProtoAgreementDone {n : ℕ} (x : Fin n → ProtoLocal) : Prop :=
  ∀ r, match x r with
    | .ready _ _ _ | .waiting _ _ _ => False
    | _ => True

/-- Every rank has reached a terminal state of `protoSystem` (`.applied` or `.stopped`). -/
def ProtoTerminal {n : ℕ} (x : Fin n → ProtoLocal) : Prop :=
  ∀ r, match x r with
    | .applied | .stopped _ => True
    | _ => False

/-- Phase-indexed kernel inputs for call `i` (`0 < i < checks p`), constrained to match the exact
`Call` at `Plan.trace p.shape (p.api 0) p.fault[i]`:
- `gate`: `Allreduce MIN i32 1` (`gate_word` -> `allreduceMin` -> `gate_outcome`),
- `wordMin`: first half of a `compareWords` pair (`Allreduce MIN u64/u32 width`), sending the
  exact `word_chunk_bounds` slice and storing the received `MIN` buffer in rank-local state,
- `wordMax`: second half of the same `compareWords` pair (`Allreduce MAX u64/u32 width`), sending
  the same `word_chunk_bounds` slice, comparing the stored received `MIN` buffer against the
  received `MAX` buffer via `words_equal`, accumulating `acc &= eq`, and on the final chunk of a
  `prepare` descriptor also applying the local `size_of::<T>() == 0` (`isZst`) exit,
- `native`: a native collective (`counts`, `indices`, `partialsExchange`, `sumValues`, `sumFlags`,
  `sumOverflow`, `maximum`, `first`, `duplicate`) with its exact `WireOp`. -/
inductive ProtoStep (n : ℕ) [NeZero n] (p : Inputs n) (i : ℕ) where
  | gate (flags : Fin n → Bool)
      (hcall : callAt p i = PencilSpec.Algorithm.Array.CollectiveProtocol.Plan.gate (callAt p i).phase)
      (hflag : ∀ r, flags r = false ↔ failsAt p i = true ∧ r ∈ p.bad)
  | wordMin (len cs cIdx : Std.Usize) (hcs : 0 < cs.val)
      (hidx : cIdx.val < chunkCount cs.val len.val)
      (words : Fin n → Slice Std.U64) (hlen : ∀ s, (words s).length = len.val)
      (hcall : (callAt p i).wire.kind = "Allreduce" ∧ (callAt p i).wire.op = "MIN" ∧
        ((callAt p i).wire.dtype = "u64" ∨ (callAt p i).wire.dtype = "u32") ∧
        (callAt p i).wire.count = some (min cs.val (len.val - cIdx.val * cs.val)))
      (hnf : failsAt p i = false)
  | wordMax (len cs cIdx : Std.Usize) (hcs : 0 < cs.val)
      (hidx : cIdx.val < chunkCount cs.val len.val)
      (words : Fin n → Slice Std.U64) (hlen : ∀ s, (words s).length = len.val)
      (isFinal : Bool) (hfinal : isFinal = decide (cIdx.val + 1 = chunkCount cs.val len.val))
      (isZst : Bool)
      (hzst : isZst = decide (p.api 0 = .prepare ∧ (callAt p i).phase = "tail" ∧ p.fault = "zst"))
      (hcall : (callAt p i).wire.kind = "Allreduce" ∧ (callAt p i).wire.op = "MAX" ∧
        ((callAt p i).wire.dtype = "u64" ∨ (callAt p i).wire.dtype = "u32") ∧
        (callAt p i).wire.count = some (min cs.val (len.val - cIdx.val * cs.val)))
      (hagree : if isFinal then
        (if isZst then
          agreeWords (R := univ) univ_nonempty cs.val
            (fun s (j : Fin len.val) => ((words s).val[j.val]!).val) ∧ failsAt p i = true
        else
          agreeWords (R := univ) univ_nonempty cs.val
            (fun s (j : Fin len.val) => ((words s).val[j.val]!).val) ↔ failsAt p i = false)
        else failsAt p i = false)
  | native (op : WireOp) (hopNe : op ≠ .alltoallv) (send : Fin n → List ℤ)
      (hsame : ∀ r s, (send r).length = (send s).length)
      (hphase : (callAt p i).phase ∈ nativePhases)
      (hop : op = wireOpOfCall (callAt p i))
      (hfail : failsAt p i = false ∨
        (p.api 0 = .sum ∧ (callAt p i).phase = "sumOverflow" ∧ p.fault = "localSum"))
  | alltoallv (call : AlltoallvCall n)
      (hphase : (callAt p i).phase ∈ nativePhases)
      (hop : wireOpOfCall (callAt p i) = .alltoallv)
      (hfail : failsAt p i = false)

/-- Pairing invariant across adjacent steps of `steps`: every `wordMin` at `i` is immediately
followed by `wordMax` at `i + 1` for the exact same `(len, cs, cIdx, words)`, every `wordMax` at
`i` follows `wordMin` at `i - 1`, and non-final chunks chain `cIdx` to `cIdx + 1`. -/
def ProtoStepsPaired {n : ℕ} [NeZero n] (p : Inputs n)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i) : Prop :=
  (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen hcall hnf,
    steps i hi0 hi = .wordMin len cs cIdx hcs hidx words hlen hcall hnf →
    ∃ hi1 : i + 1 < checks p, ∃ isFinal hf isZst hz hc ha,
      steps (i + 1) (by omega) hi1 =
        .wordMax len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha) ∧
  (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha,
    steps i hi0 hi = .wordMax len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha →
    (∃ hp0 : 0 < i - 1, ∃ hc' hnf',
      steps (i - 1) hp0 (by omega) = .wordMin len cs cIdx hcs hidx words hlen hc' hnf') ∧
    (isFinal = false →
      ∃ hi1 : i + 1 < checks p, ∃ cNext : Std.Usize, cNext.val = cIdx.val + 1 ∧
        ∃ hidx' hc' hnf',
          steps (i + 1) (by omega) hi1 = .wordMin len cs cNext hcs hidx' words hlen hc' hnf')) ∧
  (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen hcall hnf,
    steps i hi0 hi = .wordMin len cs cIdx hcs hidx words hlen hcall hnf →
    0 < cIdx.val →
    ∃ hp0 : 0 < i - 1, ∃ cPrev : Std.Usize, cPrev.val + 1 = cIdx.val ∧
      ∃ hidx' hf' isZst' hz' hc' ha',
        steps (i - 1) hp0 (by omega) =
          .wordMax len cs cPrev hcs hidx' words hlen false hf' isZst' hz' hc' ha')

private def protoAfter (calls : ℕ) (isApply : Bool) (i : ℕ) (cont : Bool)
    (nextAcc : Bool) (nextPm : Option (List ℤ)) : ProtoLocal :=
  if cont then
    if i + 1 < calls then .ready (i + 1) nextAcc nextPm
    else if isApply then .packing false
    else .stopped true
  else .stopped false

/-- Builds the stateful `ProtoRank n` program from call 0's `expand_for_max` output, the
phase-indexed `ProtoStep` table, and (for accepted `apply_views` runs) the post-packing
`Plan.values` `AlltoallvCall n`. At every `wordMax` step, the rank decides equality solely from its
stored received `MIN` buffer (`pm`) and its received `MAX` buffer (`recv`), folding `acc && eq`. -/
def buildProtoRank {n : ℕ} [NeZero n] (p : Inputs n) (hdrSent : Fin n → Slice Std.U64)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n)
    (r : Fin n) : ProtoRank n where
  calls := checks p
  isApply := p.api 0 == .apply
  op i :=
    if hi0 : i = 0 then .allreduceMax
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .gate .. => .allreduceMin
      | .wordMin .. => .allreduceMin
      | .wordMax .. => .allreduceMax
      | .native op .. => op
      | .alltoallv .. => .alltoallv
    else if _ : i = checks p ∧ (mismatch p || failed p) = false ∧ p.api 0 = .apply then
      .alltoallv
    else .allreduceMin
  send i :=
    if hi0 : i = 0 then wire (hdrSent r)
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .gate flags .. => [(indicator (flags r) : ℤ)]
      | .wordMin len cs cIdx _ _ words .. => chunkWire (words r) len cs cIdx
      | .wordMax len cs cIdx _ _ words .. => chunkWire (words r) len cs cIdx
      | .native _ _ send .. => send r
      | .alltoallv call .. => call.send r
    else if h : i = checks p ∧ (mismatch p || failed p) = false ∧ p.api 0 = .apply then
      (applyValues h.2.1 h.2.2).send r
    else []
  sendCounts i :=
    if hi0 : i = 0 then fun _ => 0
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .alltoallv call .. => call.sendCounts r
      | _ => fun _ => 0
    else if h : i = checks p ∧ (mismatch p || failed p) = false ∧ p.api 0 = .apply then
      (applyValues h.2.1 h.2.2).sendCounts r
    else fun _ => 0
  recvCounts i :=
    if hi0 : i = 0 then fun _ => 0
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .alltoallv call .. => call.recvCounts r
      | _ => fun _ => 0
    else if h : i = checks p ∧ (mismatch p || failed p) = false ∧ p.api 0 = .apply then
      (applyValues h.2.1 h.2.2).recvCounts r
    else fun _ => 0
  step i acc pm recv :=
    let isApp := p.api 0 == .apply
    if hi0 : i = 0 then
      protoAfter (checks p) isApp 0 (decide (pairedMaxAgrees (recv.map Int.toNat) 5)) true none
    else if hi : i < checks p then
      match steps i (Nat.pos_of_ne_zero hi0) hi with
      | .gate .. =>
        protoAfter (checks p) isApp i (decide (recv.headD 0 ≠ 0)) true none
      | .wordMin _ _ cIdx .. =>
        let acc0 := if cIdx.val = 0 then true else acc
        protoAfter (checks p) isApp i true acc0 (some recv)
      | .wordMax _ _ _ _ _ _ _ isFinal _ isZst .. =>
        let eq := match pm with | some m => decide (m = recv) | none => false
        let acc' := acc && eq
        if isFinal then
          protoAfter (checks p) isApp i (acc' && !isZst) true none
        else
          protoAfter (checks p) isApp i true acc' none
      | .native .. =>
        let cont :=
          !(decide (p.api 0 = .sum ∧ (callAt p i).phase = "sumOverflow" ∧ p.fault = "localSum"))
        protoAfter (checks p) isApp i cont true none
      | .alltoallv .. =>
        protoAfter (checks p) isApp i true true none
    else .stopped false

private lemma chunkWire_length (w : Slice Std.U64) (len cs cIdx : Std.Usize)
    (hlen : w.length = len.val) :
    (chunkWire w len cs cIdx).length = min cs.val (len.val - cIdx.val * cs.val) := by
  unfold chunkWire
  rw [List.length_take, List.length_drop, wire_length, hlen]
  omega

private lemma chunk_min_max_eq_iff {n : ℕ} [NeZero n] (sem : MpiSemantics n)
    (len cs cIdx : Std.Usize) (hcs : 0 < cs.val) (hidx : cIdx.val < chunkCount cs.val len.val)
    (words : Fin n → Slice Std.U64) (hlen : ∀ s, (words s).length = len.val) (r : Fin n) :
    sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r =
      sem.allreduceMax (fun s => chunkWire (words s) len cs cIdx) r ↔
    chunkAgrees (R := univ) univ_nonempty
      (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
      (chunkSet cs.val len.val cIdx.val) := by
  set start := cIdx.val * cs.val with hstart
  set wlen := min cs.val (len.val - start) with hwlen
  have hlen_pos : 0 < len.val := by
    by_contra h
    have h0 : len.val = 0 := by omega
    rw [h0, chunkCount_zero hcs] at hidx
    omega
  have hstart_lt : start < len.val := by
    unfold chunkCount at hidx
    have hadd : len.val + cs.val - 1 = (len.val - 1) + cs.val := by omega
    rw [hadd, Nat.add_div_right _ hcs] at hidx
    have hle : cIdx.val ≤ (len.val - 1) / cs.val := by omega
    have hmul : cIdx.val * cs.val ≤ ((len.val - 1) / cs.val) * cs.val :=
      Nat.mul_le_mul_right _ hle
    have hdm : ((len.val - 1) / cs.val) * cs.val ≤ len.val - 1 := by
      rw [Nat.mul_comm]; exact Nat.mul_div_le _ _
    omega
  have hchLen : ∀ s, (chunkWire (words s) len cs cIdx).length = wlen := fun s =>
    chunkWire_length (words s) len cs cIdx (hlen s)
  rw [sem.allreduceMin_lanes wlen _ hchLen r, sem.allreduceMax_lanes wlen _ hchLen r]
  have hlane : ∀ (s : Fin n) (j : ℕ), j < wlen →
      (chunkWire (words s) len cs cIdx).getD j 0 = (((words s).val[start + j]!).val : ℤ) := by
    intro s j hj
    unfold chunkWire
    rw [List.getD_eq_getElem?_getD, List.getElem?_take_of_lt hj, List.getElem?_drop,
      ← List.getD_eq_getElem?_getD, wire_getD]
  constructor
  · intro heq i hi
    rw [mem_chunkSet] at hi
    have hge : start ≤ i.val := by rw [hstart, ← hi]; exact Nat.div_mul_le_self i.val cs.val
    have hlt : i.val - start < wlen := by
      have hdiv : i.val < (cIdx.val + 1) * cs.val := by
        have hlt1 := Nat.lt_div_mul_add (a := i.val) hcs
        rw [hi] at hlt1; rw [Nat.add_mul, Nat.one_mul]; omega
      have := i.isLt
      rw [hwlen]; rw [Nat.add_mul, Nat.one_mul] at hdiv; omega
    have hget := congrArg (fun l => l.getD (i.val - start) 0) heq
    simp only [List.getD_eq_getElem?_getD, List.getElem?_ofFn, hlt, ↓reduceDIte,
      Option.getD_some] at hget
    have hfn : (fun s => (chunkWire (words s) len cs cIdx)[i.val - start]?.getD 0) =
        fun s => (((words s).val[i.val]!).val : ℤ) := funext fun s => by
      rw [← List.getD_eq_getElem?_getD]
      have := hlane s (i.val - start) hlt
      rwa [show start + (i.val - start) = i.val by omega] at this
    rw [hfn, inf'_cast, sup'_cast] at hget
    exact Int.ofNat.inj hget
  · intro hag
    congr 1; funext j
    have hlt : start + j.val < len.val := by omega
    have hmem : (⟨start + j.val, hlt⟩ : Fin len.val) ∈ chunkSet cs.val len.val cIdx.val := by
      rw [mem_chunkSet]; dsimp only
      have hj : j.val < cs.val := by omega
      rw [hstart, show cIdx.val * cs.val + j.val = j.val + cs.val * cIdx.val by ring,
        Nat.add_mul_div_left _ _ hcs, Nat.div_eq_of_lt hj, Nat.zero_add]
    have hfn : (fun s => (chunkWire (words s) len cs cIdx).getD j.val 0) =
        fun s => (((words s).val[start + j.val]!).val : ℤ) :=
      funext fun s => hlane s j.val j.isLt
    rw [hfn, inf'_cast, sup'_cast]
    exact congrArg (Nat.cast (R := ℤ)) (hag ⟨start + j.val, hlt⟩ hmem)

/-- Per-step state invariant for `protoSystem`: tracks the exact received `MIN` buffer (`pm`) and
accumulated chunk equality (`acc`) across paired `wordMin`/`wordMax` steps. -/
private def StepLocalOk {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (i : ℕ) (hi : i < checks p) (r : Fin n) (acc : Bool) (pm : Option (List ℤ)) : Prop :=
  if hi0 : i = 0 then acc = true ∧ pm = none
  else match steps i (Nat.pos_of_ne_zero hi0) hi with
    | .gate .. | .native .. | .alltoallv .. => acc = true ∧ pm = none
    | .wordMin len cs cIdx _ _ words _ _ _ =>
      pm = none ∧
      (acc = true ↔ ∀ c < cIdx.val, chunkAgrees (R := univ) univ_nonempty
        (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
        (chunkSet cs.val len.val c))
    | .wordMax len cs cIdx _ _ words _ _ _ _ _ _ _ =>
      pm = some (sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r) ∧
      (acc = true ↔ ∀ c < cIdx.val, chunkAgrees (R := univ) univ_nonempty
        (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
        (chunkSet cs.val len.val c))

/-- Reachable state invariant of `protoSystem`. -/
private def ProtoInv {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i) (x : Fin n → ProtoLocal) : Prop :=
  (∃ i, ∃ hi : i < checks p, ∀ r, ∃ acc pm,
    (x r = .ready i acc pm ∨ x r = .waiting i acc pm) ∧ StepLocalOk sem p steps i hi r acc pm) ∨
  ((mismatch p || failed p) = false ∧ p.api 0 = .apply ∧ ∀ r, ∃ b, x r = .packing b) ∨
  ((mismatch p || failed p) = false ∧ p.api 0 = .apply ∧ ∀ r, x r = .applied) ∨
  (((mismatch p || failed p) = true ∨ p.api 0 ≠ .apply) ∧
    ∀ r, x r = .stopped !(mismatch p || failed p))

private lemma expand_header_wire {n : ℕ} [NeZero n] (hdr paired sent : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpaired : ∀ s, (paired s).length = 10)
    (hsentLen : ∀ s, (sent s).length = (paired s).length)
    (hsentVal : ∀ s, Expanded (hdr s) (sent s)) :
    ∀ s, wire (sent s) = expanded (fun i : Fin 5 => ((hdr s).val[i.val]!).val) := by
  intro s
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
      have h0 := (hsentVal s j (by rw [hheader s]; exact hj5)).1
      exact congrArg (fun x : Std.U64 => (x.val : ℤ)) h0
    · simp only [hj5, ↓reduceDIte]
      have hlt5 : j - 5 < 5 := by omega
      have hmod : (j - 5) % 5 = j - 5 := Nat.mod_eq_of_lt hlt5
      have := (hsentVal s (j - 5) (by rw [hheader s]; exact hlt5)).2
      rw [hheader s, show 5 + (j - 5) = j by omega] at this
      simp only [hmod, this]

private lemma header_decision_eq {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired sent : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (_hpaired : ∀ s, (paired s).length = 10)
    (hsentExp : ∀ s, wire (sent s) = expanded (fun i : Fin 5 => ((hdr s).val[i.val]!).val))
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (r : Fin n) :
    decide (pairedMaxAgrees ((sem.allreduceMax (fun s => wire (sent s)) r).map Int.toNat) 5) =
      proceeds p 0 := by
  let fakeProg : Fin n → Rank := fun s =>
    { calls := checks p, op := fun _ => .max, send := fun _ => wire (sent s),
      continues := fun _ recv => decide (pairedMaxAgrees (recv.map Int.toNat) 5) }
  have hkey' : (∀ r s, (fun j : Fin 5 => ((hdr r).val[j.val]!).val) =
        fun j : Fin 5 => ((hdr s).val[j.val]!).val) ↔ mismatch p = false ∧ p.fault ≠ "header" := by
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
  have h := header_continues (sem := sem) (prog := fakeProg) hs
      (fun s (j : Fin 5) => ((hdr s).val[j.val]!).val)
      (fun s j => ((hdr s).val[j.val]!).hBounds)
      (fun s => ⟨rfl, hsentExp s, fun _ => rfl⟩)
      hkey' r
  dsimp only [fakeProg, receive] at h
  rw [← h]

private lemma gate_decision_eq {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hmix : mismatch p = false) {i : ℕ} (hi : i < checks p)
    (flags : Fin n → Bool) (hflag : ∀ r, flags r = false ↔ failsAt p i = true ∧ r ∈ p.bad)
    (r : Fin n) :
    decide ((sem.allreduceMin (fun s => [(indicator (flags s) : ℤ)]) r).headD 0 ≠ 0) =
      proceeds p i := by
  let fakeProg : Fin n → Rank := fun s =>
    { calls := checks p, op := fun _ => .min, send := fun _ => [(indicator (flags s) : ℤ)],
      continues := fun _ recv => decide (recv.headD 0 ≠ 0) }
  simpa [fakeProg, receive] using
    gate_continues (sem := sem) (prog := fakeProg) hs hmix hi flags
      (fun s => ⟨rfl, rfl, fun _ => rfl⟩) hflag r

private lemma protoAfter_ok_step {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    {i : ℕ} (hcont : proceeds p i = true) :
    (∃ (hi1 : i + 1 < checks p),
      ∀ r, (∀ nextAcc nextPm,
        StepLocalOk sem p steps (i + 1) hi1 r nextAcc nextPm →
        protoAfter (checks p) (p.api 0 == .apply) i true nextAcc nextPm =
          .ready (i + 1) nextAcc nextPm)) ∨
    (¬ i + 1 < checks p ∧ (mismatch p || failed p) = false ∧
      ((p.api 0 = .apply ∧ ∀ nextAcc nextPm,
        protoAfter (checks p) (p.api 0 == .apply) i true nextAcc nextPm = .packing false) ∨
       (p.api 0 ≠ .apply ∧ ∀ nextAcc nextPm,
        protoAfter (checks p) (p.api 0 == .apply) i true nextAcc nextPm = .stopped true))) := by
  by_cases hlt : i + 1 < checks p
  · left
    exact ⟨hlt, fun _ _ _ _ => by simp [protoAfter, hlt]⟩
  · right
    have hmf : (mismatch p || failed p) = false := by
      unfold proceeds at hcont
      simp [hlt] at hcont
      exact Bool.or_eq_false_iff.mpr hcont
    refine ⟨hlt, hmf, ?_⟩
    by_cases ha : p.api 0 = .apply
    · exact .inl ⟨ha, fun _ _ => by simp [protoAfter, hlt, ha]⟩
    · exact .inr ⟨ha, fun _ _ => by simp [protoAfter, hlt, ha]⟩

private lemma step_local_ok_next_fresh {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hpaired : ProtoStepsPaired p steps)
    {i : ℕ} (hi1 : i + 1 < checks p)
    (hnotNonFinalMax : ∀ (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen
      hf isZst hz hc ha,
      steps i hi0 hi ≠ .wordMax len cs cIdx hcs hidx words hlen false hf isZst hz hc ha)
    (hnotWordMin : ∀ (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen hc hnf,
      steps i hi0 hi ≠ .wordMin len cs cIdx hcs hidx words hlen hc hnf)
    (r : Fin n) :
    StepLocalOk sem p steps (i + 1) hi1 r true none := by
  unfold StepLocalOk
  simp only [Nat.succ_ne_zero, ↓reduceDIte]
  cases hst : steps (i + 1) (Nat.succ_pos i) hi1 with
  | gate _ _ _ => simp
  | native _ _ _ _ _ _ _ => simp
  | alltoallv _ _ _ _ => simp
  | wordMin len cs cIdx hcs hidx words hlen hcall hnf =>
    refine ⟨trivial, ⟨fun _ c hc => ?_, fun _ => trivial⟩⟩
    have hc0 : cIdx.val = 0 := by
      by_contra hne
      have hpos : 0 < cIdx.val := Nat.pos_of_ne_zero hne
      obtain ⟨hp0, cPrev, hcPrev, hidx', hf', isZst', hz', hc', ha', hprev⟩ :=
        hpaired.2.2 (i + 1) (Nat.succ_pos i) hi1 len cs cIdx hcs hidx words hlen hcall hnf hst hpos
      have hi0 : 0 < i := by omega
      have hi : i < checks p := by omega
      have hprev' : steps i hi0 hi =
          .wordMax len cs cPrev hcs hidx' words hlen false hf' isZst' hz' hc' ha' := by
        simpa using hprev
      exact hnotNonFinalMax hi0 hi len cs cPrev hcs hidx' words hlen hf' isZst' hz' hc' ha' hprev'
    omega
  | wordMax len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha =>
    obtain ⟨hp0, hc', hnf', hprev⟩ :=
      (hpaired.2.1 (i + 1) (Nat.succ_pos i) hi1 len cs cIdx hcs hidx words hlen isFinal hf isZst
        hz hc ha hst).1
    have hi0 : 0 < i := by omega
    have hi : i < checks p := by omega
    have hprev' : steps i hi0 hi = .wordMin len cs cIdx hcs hidx words hlen hc' hnf' := by
      simpa using hprev
    exact (hnotWordMin hi0 hi len cs cIdx hcs hidx words hlen hc' hnf' hprev').elim

private lemma callAt_apply_values {n : ℕ} [NeZero n] (p : Inputs n)
    (hmf : (mismatch p || failed p) = false) (ha : p.api 0 = .apply) :
    callAt p (checks p) = values := by
  have hm : mismatch p = false := (Bool.or_eq_false_iff.mp hmf).1
  have hf : failed p = false := (Bool.or_eq_false_iff.mp hmf).2
  unfold callAt checks
  simp only [hm, hf, ha, ↓reduceIte, Bool.false_eq_true]
  set tr := trace p.shape .apply p.fault with htr
  have htr_eq : tr = (header :: (descriptor p.shape.chunk p.shape.descriptorWords ++ [gate "views"])) ++ [values] := by
    simp [htr, trace]
  rw [htr_eq]
  simp

private theorem proto_matched {n : ℕ} [NeZero n] (p : Inputs n)
    (sent : Fin n → Slice Std.U64) (hsentLen : ∀ s, (sent s).length = 10)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n)
    {i : ℕ} (hi : i < checks p) :
    ProtoMatched (buildProtoRank p sent steps applyValues) i := by
  by_cases hi0 : i = 0
  · subst hi0
    refine ⟨fun _ _ => rfl, fun r s => ?_⟩
    simp [buildProtoRank, wire_length, hsentLen r, hsentLen s]
  · refine ⟨fun r s => by simp [buildProtoRank, hi0, hi], fun r => ?_⟩
    simp only [buildProtoRank, hi0, ↓reduceDIte, hi]
    cases steps i (Nat.pos_of_ne_zero hi0) hi with
    | gate _ _ _ => intro s; simp
    | wordMin len cs cIdx _ _ words hlen _ _ =>
      intro s
      simp [chunkWire_length _ _ _ _ (hlen r), chunkWire_length _ _ _ _ (hlen s)]
    | wordMax len cs cIdx _ _ words hlen _ _ _ _ _ _ =>
      intro s
      simp [chunkWire_length _ _ _ _ (hlen r), chunkWire_length _ _ _ _ (hlen s)]
    | native op hopNe send hsame _ _ _ =>
      cases op with
      | alltoallv => exact absurd rfl hopNe
      | _ => intro s; exact hsame r s
    | alltoallv call _ _ _ =>
      exact ⟨call.hsendLen r, call.hmatch r⟩

private theorem proto_matched_apply_values {n : ℕ} [NeZero n] (p : Inputs n)
    (sent : Fin n → Slice Std.U64)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n)
    (hmf : (mismatch p || failed p) = false) (ha : p.api 0 = .apply) :
    (∀ r, (buildProtoRank p sent steps applyValues r).op (checks p) = .alltoallv) ∧
    ProtoMatched (buildProtoRank p sent steps applyValues) (checks p) := by
  have hne0 : checks p ≠ 0 := Nat.ne_of_gt (checks_positive p)
  have hop : ∀ r, (buildProtoRank p sent steps applyValues r).op (checks p) = .alltoallv := fun r => by
    simp [buildProtoRank, hne0, hmf, ha]
  refine ⟨hop, fun r s => by rw [hop r, hop s], fun r => ?_⟩
  rw [hop r]
  simp only [buildProtoRank, hne0, ↓reduceDIte, Nat.lt_irrefl, hmf, ha, and_self]
  exact ⟨(applyValues hmf ha).hsendLen r, (applyValues hmf ha).hmatch r⟩

/-- One MPI collective join at step `i < checks p` preserves `ProtoInv` and moves `protoView` along
`(Action.join, ...)` in `Model.successors p`. -/
private theorem proto_join_step {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired sent : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (_hsentLen : ∀ s, (sent s).length = 10)
    (hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val))
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hsteps : ProtoStepsPaired p steps)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n)
    {i : ℕ} (hi : i < checks p)
    {x y : Fin n → ProtoLocal}
    (hx : ∀ r, ∃ acc pm, x r = .waiting i acc pm ∧ StepLocalOk sem p steps i hi r acc pm)
    (hy : ∀ r, match x r with
      | .waiting _ acc pm =>
        y r = (buildProtoRank p sent steps applyValues r).step i acc pm
          (protoReceive sem (buildProtoRank p sent steps applyValues) i r)
      | _ => False) :
    ProtoInv sem p steps y ∧
    (.join, protoView p y) ∈ successors p (.check i) := by
  let prog := buildProtoRank p sent steps applyValues
  have hstep_y : ∀ r, ∃ acc pm, x r = .waiting i acc pm ∧ StepLocalOk sem p steps i hi r acc pm ∧
      y r = (prog r).step i acc pm (protoReceive sem prog i r) := fun r => by
    obtain ⟨acc, pm, hxr, hok⟩ := hx r
    have hyr := hy r
    rw [hxr] at hyr
    exact ⟨acc, pm, hxr, hok, hyr⟩
  have finish_branch :
      ∀ (cont : Bool) (hcont : cont = proceeds p i)
        (hnotNonFinalMax : ∀ (hi0 : 0 < i) (hi' : i < checks p) len cs cIdx hcs hidx words hlen
          hf isZst hz hc ha,
          steps i hi0 hi' ≠ .wordMax len cs cIdx hcs hidx words hlen false hf isZst hz hc ha)
        (hnotWordMin : ∀ (hi0 : 0 < i) (hi' : i < checks p) len cs cIdx hcs hidx words hlen hc hnf,
          steps i hi0 hi' ≠ .wordMin len cs cIdx hcs hidx words hlen hc hnf)
        (hy_eq : ∀ r, y r = protoAfter (checks p) (p.api 0 == .apply) i cont true none),
        ProtoInv sem p steps y ∧ (.join, protoView p y) ∈ successors p (.check i) := by
    intro cont hcont hnfmax hnwm hy_eq
    cases hc : cont
    · have hpf : proceeds p i = false := hcont.symm.trans hc
      have hge : ¬ i + 1 < checks p := by
        intro hlt; simp [proceeds, hlt] at hpf
      have hmf : (mismatch p || failed p) = true := by
        unfold proceeds at hpf; simp [hge] at hpf
        cases hm : mismatch p
        · simp [hm] at hpf ⊢; exact hpf
        · simp
      have hy_stop : ∀ r, y r = .stopped false := fun r => by rw [hy_eq r, hc]; rfl
      refine ⟨.inr (.inr (.inr ⟨.inl hmf, fun r => by simpa [hmf] using hy_stop r⟩)), ?_⟩
      simp only [successors, hge, ↓reduceIte, List.mem_singleton, Prod.mk.injEq, true_and]
      simp [protoView, hy_stop 0, afterChecks, hmf]
    · have hpt : proceeds p i = true := hcont.symm.trans hc
      rcases protoAfter_ok_step sem p steps hpt with
        ⟨hi1, hnext⟩ | ⟨hge, hmf, ⟨ha, hpack⟩ | ⟨hna, hstop⟩⟩
      · have hok1 : ∀ r, StepLocalOk sem p steps (i + 1) hi1 r true none := fun r =>
          step_local_ok_next_fresh sem p steps hsteps hi1 hnfmax hnwm r
        have hy_rdy : ∀ r, y r = .ready (i + 1) true none := fun r => by
          rw [hy_eq r, hc]; exact hnext r true none (hok1 r)
        refine ⟨.inl ⟨i + 1, hi1, fun r => ⟨true, none, .inl (hy_rdy r), hok1 r⟩⟩, ?_⟩
        simp [successors, hi1, protoView, hy_rdy 0]
      · have hy_p : ∀ r, y r = .packing false := fun r => by rw [hy_eq r, hc]; exact hpack true none
        refine ⟨.inr (.inl ⟨hmf, ha, fun r => ⟨false, hy_p r⟩⟩), ?_⟩
        simp only [successors, hge, ↓reduceIte, List.mem_singleton, Prod.mk.injEq, true_and]
        simp [protoView, hy_p, afterChecks, hmf, ha]
      · have hy_s : ∀ r, y r = .stopped true := fun r => by rw [hy_eq r, hc]; exact hstop true none
        refine ⟨.inr (.inr (.inr ⟨.inr hna, fun r => by simpa [hmf] using hy_s r⟩)), ?_⟩
        simp only [successors, hge, ↓reduceIte, List.mem_singleton, Prod.mk.injEq, true_and]
        simp [protoView, hy_s 0]
  by_cases hi0 : i = 0
  · subst hi0
    have hrecv : ∀ r, protoReceive sem prog 0 r = sem.allreduceMax (fun s => wire (sent s)) r := by
      intro r; simp [protoReceive, prog, buildProtoRank]
    have hdec : ∀ r, decide (pairedMaxAgrees ((protoReceive sem prog 0 r).map Int.toNat) 5) =
        proceeds p 0 := fun r => by
      rw [hrecv r]
      exact header_decision_eq sem p hs hdr paired sent hheader hpairedLen hsentExp hkey r
    refine finish_branch (proceeds p 0) rfl (fun h => by omega) (fun h => by omega) fun r => ?_
    obtain ⟨acc, pm, _, _, hyr⟩ := hstep_y r
    rw [hyr, ← hdec r]
    simp [prog, buildProtoRank]
  · have hpos : 0 < i := Nat.pos_of_ne_zero hi0
    have hmix : mismatch p = false := by
      by_contra hm
      rw [Bool.not_eq_false] at hm
      simp [checks, hm] at hi
      omega
    cases hst : steps i hpos hi with
    | gate flags hcall hflag =>
      have hrecv : ∀ r, protoReceive sem prog i r =
          sem.allreduceMin (fun s => [(indicator (flags s) : ℤ)]) r := fun r => by
        simp [protoReceive, prog, buildProtoRank, hi0, hi, hst]
      have hdec : ∀ r, decide ((protoReceive sem prog i r).headD 0 ≠ 0) = proceeds p i := fun r => by
        rw [hrecv r]
        exact gate_decision_eq sem p hs hmix hi flags hflag r
      refine finish_branch (proceeds p i) rfl
        (fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h)
        (fun _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h) fun r => ?_
      obtain ⟨acc, pm, _, _, hyr⟩ := hstep_y r
      rw [hyr, ← hdec r]
      simp [prog, buildProtoRank, hi0, hi, hst]
    | wordMin len cs cIdx hcs hidx words hlen hcall hnf =>
      obtain ⟨hi1, isFinal, hf, isZst, hz, hc, ha, hnextMax⟩ :=
        hsteps.1 i hpos hi len cs cIdx hcs hidx words hlen hcall hnf hst
      have hrecv : ∀ r, protoReceive sem prog i r =
          sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r := fun r => by
        simp [protoReceive, prog, buildProtoRank, hi0, hi, hst]
      have hy_rdy : ∀ r, ∃ acc0,
          y r = .ready (i + 1) acc0 (some (sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r)) ∧
          StepLocalOk sem p steps (i + 1) hi1 r acc0
            (some (sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r)) := by
        intro r
        obtain ⟨acc, pm, _, hok, hyr⟩ := hstep_y r
        unfold StepLocalOk at hok
        simp only [hi0, ↓reduceDIte, hst] at hok
        refine ⟨if cIdx.val = 0 then true else acc, ?_, ?_⟩
        · rw [hyr, hrecv r]
          simp [prog, buildProtoRank, hi0, hi, hst, protoAfter, hi1]
        · unfold StepLocalOk
          simp only [Nat.succ_ne_zero, ↓reduceDIte, hnextMax]
          refine ⟨trivial, ?_⟩
          by_cases hc0 : cIdx.val = 0
          · simp [hc0]
          · simp only [hc0, ↓reduceIte]
            exact hok.2
      refine ⟨.inl ⟨i + 1, hi1, fun r => ?_⟩, ?_⟩
      · obtain ⟨acc0, hyr, hok1⟩ := hy_rdy r
        exact ⟨acc0, _, .inl hyr, hok1⟩
      · obtain ⟨acc0, hy0, _⟩ := hy_rdy 0
        simp [successors, hi1, protoView, hy0]
    | wordMax len cs cIdx hcs hidx words hlen isFinal hfinal isZst hzst hcall hagree =>
      have hrecv : ∀ r, protoReceive sem prog i r =
          sem.allreduceMax (fun s => chunkWire (words s) len cs cIdx) r := fun r => by
        simp [protoReceive, prog, buildProtoRank, hi0, hi, hst]
      have hacc_next : ∀ r, ∃ acc pm eq,
          x r = .waiting i acc pm ∧
          pm = some (sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r) ∧
          eq = decide (sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r =
            sem.allreduceMax (fun s => chunkWire (words s) len cs cIdx) r) ∧
          ((acc && eq) = true ↔ ∀ c < cIdx.val + 1, chunkAgrees (R := univ) univ_nonempty
            (fun s (j : Fin len.val) => ((words s).val[j.val]!).val)
            (chunkSet cs.val len.val c)) ∧
          y r = (if isFinal then
            protoAfter (checks p) (p.api 0 == .apply) i ((acc && eq) && !isZst) true none
          else protoAfter (checks p) (p.api 0 == .apply) i true (acc && eq) none) := by
        intro r
        obtain ⟨acc, pm, hxr, hok, hyr⟩ := hstep_y r
        unfold StepLocalOk at hok
        simp only [hi0, ↓reduceDIte, hst] at hok
        set eq := decide (sem.allreduceMin (fun s => chunkWire (words s) len cs cIdx) r =
            sem.allreduceMax (fun s => chunkWire (words s) len cs cIdx) r) with heq
        refine ⟨acc, pm, eq, hxr, hok.1, rfl, ?_, ?_⟩
        · rw [Bool.and_eq_true, hok.2, heq, decide_eq_true_eq,
            chunk_min_max_eq_iff sem len cs cIdx hcs hidx words hlen r]
          constructor
          · rintro ⟨hprev, hcur⟩ c hc
            by_cases hlt : c < cIdx.val
            · exact hprev c hlt
            · have hce : c = cIdx.val := by omega
              subst hce; exact hcur
          · intro hall
            exact ⟨fun c hc => hall c (by omega), hall cIdx.val (by omega)⟩
        · rw [hyr]
          simp [prog, buildProtoRank, hi0, hi, hst, hok.1, hrecv r, heq]
      cases isFinal
      · -- Non-final chunk: accumulate `acc && eq` and step to next chunk's `wordMin` at `i + 1`.
        obtain ⟨hi1, cNext, hcNext, hidx', hc', hnf', hnextMin⟩ :=
          (hsteps.2.1 i hpos hi len cs cIdx hcs hidx words hlen false hfinal isZst hzst hcall
            hagree hst).2 rfl
        have hy_rdy : ∀ r, ∃ acc',
            y r = .ready (i + 1) acc' none ∧ StepLocalOk sem p steps (i + 1) hi1 r acc' none := by
          intro r
          obtain ⟨acc, pm, eq, _, _, _, hiff, hyr⟩ := hacc_next r
          refine ⟨acc && eq, ?_, ?_⟩
          · simpa [protoAfter, hi1] using hyr
          · unfold StepLocalOk
            simp only [Nat.succ_ne_zero, ↓reduceDIte, hnextMin]
            exact ⟨trivial, hcNext ▸ hiff⟩
        refine ⟨.inl ⟨i + 1, hi1, fun r => ?_⟩, ?_⟩
        · obtain ⟨acc', hyr, hok1⟩ := hy_rdy r
          exact ⟨acc', none, .inl hyr, hok1⟩
        · obtain ⟨acc', hy0, _⟩ := hy_rdy 0
          simp [successors, hi1, protoView, hy0]
      · -- Final chunk: `acc && eq` equals `agreeWords`, and `&& !isZst` applies the local ZST exit.
        have hcc_eq : cIdx.val + 1 = chunkCount cs.val len.val := by
          simpa using hfinal.symm
        have hcont_eq : ∀ r, ∃ (acc : Bool) (pm : Option (List ℤ)) (eq : Bool),
            y r = protoAfter (checks p) (p.api 0 == .apply) i ((acc && eq) && !isZst) true none ∧
            ((acc && eq) && !isZst) = proceeds p i := by
          intro r
          obtain ⟨acc, pm, eq, _, _, _, hiff, hyr⟩ := hacc_next r
          refine ⟨acc, pm, eq, by simpa using hyr, ?_⟩
          have hagIff : (acc && eq) = true ↔
              agreeWords (R := univ) univ_nonempty cs.val
                (fun s (j : Fin len.val) => ((words s).val[j.val]!).val) := by
            rw [hiff]
            unfold agreeWords chunkTrace
            simp only [List.mem_map, List.mem_range, forall_exists_index, and_imp,
              forall_apply_eq_imp_iff₂, ← hcc_eq]
          rw [continue_iff_not_fails hmix hi]
          simp only [↓reduceIte] at hagree
          cases isZst
          · simp only [Bool.false_eq_true, ↓reduceIte, Bool.not_false, Bool.and_true] at hagree ⊢
            rw [Bool.eq_iff_iff, hagIff, hagree]
            cases failsAt p i <;> simp
          · simp only [↓reduceIte, Bool.not_true, Bool.and_false] at hagree ⊢
            simp [hagree.2]
        refine finish_branch (proceeds p i) rfl
          (fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h)
          (fun _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h) fun r => ?_
        obtain ⟨acc, pm, eq, hyr, hce⟩ := hcont_eq r
        rw [hyr, hce]
    | native op hopNe send hsame hphase hop hfail =>
      set cont :=
        !(decide (p.api 0 = .sum ∧ (callAt p i).phase = "sumOverflow" ∧ p.fault = "localSum"))
      have hsumOverWire : ∀ c ∈ trace p.shape .sum "localSum",
          c.phase = "sumOverflow" → c.wire.op = "MAX" := by
        intro c hmem hph
        have hall : (trace p.shape .sum "localSum").all
            (fun x => x.phase != "sumOverflow" || x.wire.op == "MAX") = true := by
          simp [trace, sumTrace, layout, compareWords, gate, reduce, header]
        have hc := List.all_eq_true.mp hall c hmem
        simp [hph] at hc
        exact hc
      have hcont : cont = proceeds p i := by
        rw [continue_iff_not_fails hmix hi]
        rcases hfail with hnf | ⟨ha, hph, hfl⟩
        · have hnot : ¬ (p.api 0 = .sum ∧ (callAt p i).phase = "sumOverflow" ∧ p.fault = "localSum") := by
            rintro ⟨ha, hph, hfl⟩
            have hlt : i < (trace p.shape (p.api 0) p.fault).length := by
              unfold checks at hi; rw [hmix] at hi
              simp only [Bool.false_eq_true, ↓reduceIte] at hi
              split at hi
              · rename_i hf; simp only [failed, decide_eq_true_eq] at hf; omega
              · omega
            have hc : (trace p.shape (p.api 0) p.fault)[i] = callAt p i := by
              unfold callAt; rw [List.getD_eq_getElem _ _ hlt]
            have hf1 : failsAt p i = true := by
              unfold failsAt
              rw [List.getElem?_eq_getElem hlt, Option.any_some, hc]
              have hwire : (callAt p i).wire.op = "MAX" :=
                hsumOverWire (callAt p i) (by rw [← ha, ← hfl, ← hc]; exact List.getElem_mem hlt) hph
              simp [fails, ha, hfl, hph, hwire]
            rw [hf1] at hnf; cases hnf
          simp [cont, hnot, hnf]
        · have hlt : i < (trace p.shape (p.api 0) p.fault).length := by
            unfold checks at hi; rw [hmix] at hi
            simp only [Bool.false_eq_true, ↓reduceIte] at hi
            split at hi
            · rename_i hf; simp only [failed, decide_eq_true_eq] at hf; omega
            · omega
          have hc : (trace p.shape (p.api 0) p.fault)[i] = callAt p i := by
            unfold callAt; rw [List.getD_eq_getElem _ _ hlt]
          have hwire : (callAt p i).wire.op = "MAX" :=
            hsumOverWire (callAt p i) (by rw [← ha, ← hfl, ← hc]; exact List.getElem_mem hlt) hph
          have hf1 : failsAt p i = true := by
            unfold failsAt
            rw [List.getElem?_eq_getElem hlt, Option.any_some, hc]
            simp [fails, ha, hfl, hph, hwire]
          simp [cont, ha, hph, hfl, hf1]
      refine finish_branch cont hcont
        (fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h)
        (fun _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h) fun r => ?_
      obtain ⟨acc, pm, _, _, hyr⟩ := hstep_y r
      rw [hyr]
      simp [prog, buildProtoRank, hi0, hi, hst, cont]
    | alltoallv call hphase hop hfail =>
      have hcont : true = proceeds p i := by
        rw [continue_iff_not_fails hmix hi, hfail]; rfl
      refine finish_branch true hcont
        (fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h)
        (fun _ _ _ _ _ _ _ _ _ _ _ h => by rw [hst] at h; cases h) fun r => ?_
      obtain ⟨acc, pm, _, _, hyr⟩ := hstep_y r
      rw [hyr]
      simp [prog, buildProtoRank, hi0, hi, hst]

private theorem proto_inv_reachable {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired sent : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (hsentLen : ∀ s, (sent s).length = 10)
    (hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val))
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hsteps : ProtoStepsPaired p steps)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n)
    {x : Fin n → ProtoLocal}
    (hreach : (protoSystem sem (buildProtoRank p sent steps applyValues)).Reachable x) :
    ProtoInv sem p steps x := by
  refine (protoSystem sem (buildProtoRank p sent steps applyValues)).invariant ?_ ?_ hreach
  · intro a ha
    refine .inl ⟨0, checks_positive p, fun r => ⟨true, none, .inl (ha r), ?_⟩⟩
    simp [StepLocalOk]
  · intro a b hinv hstep
    rcases hinv with ⟨i, hi, hall⟩ | ⟨hmf, ha, hpack⟩ | ⟨hmf, ha, happ⟩ | ⟨hcond, hstop⟩
    · rcases hstep with ⟨r, j, acc, pm, hr, rfl⟩ | ⟨j, hw, -, hb⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · have hj : j = i := by
          obtain ⟨_, _, h | h, _⟩ := hall r <;> rw [hr] at h <;> cases h; rfl
        subst j
        refine .inl ⟨i, hi, fun s => ?_⟩
        by_cases hsr : s = r
        · subst hsr
          obtain ⟨acc', pm', h | h, hok⟩ := hall s
          · rw [hr] at h; cases h
            exact ⟨acc, pm, .inr (Function.update_self _ _ _), hok⟩
          · rw [hr] at h; cases h
        · rw [Function.update_of_ne hsr]
          exact hall s
      · have hj : j = i := by
          obtain ⟨_, _, hw0⟩ := hw 0
          obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hw0] at h <;> cases h; rfl
        subst j
        have hwait : ∀ r, ∃ acc pm, a r = .waiting i acc pm ∧ StepLocalOk sem p steps i hi r acc pm := by
          intro r
          obtain ⟨acc, pm, hwr⟩ := hw r
          obtain ⟨acc', pm', h | h, hok⟩ := hall r
          · rw [hwr] at h; cases h
          · rw [hwr] at h; cases h; exact ⟨acc, pm, hwr, hok⟩
        exact (proto_join_step sem p hs hdr paired sent hheader hpairedLen hsentLen hsentExp hkey
          steps hsteps applyValues hi hwait hb).1
      · obtain ⟨_, h0⟩ := hp 0
        obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
      · have h0 := hp 0
        obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨_, r, hr, rfl⟩ | ⟨_, _, _, hb⟩
      · obtain ⟨_, h⟩ := hpack r; rw [hr] at h; cases h
      · obtain ⟨_, _, h⟩ := hw 0; obtain ⟨_, hp⟩ := hpack 0; rw [h] at hp; cases hp
      · refine .inr (.inl ⟨hmf, ha, fun s => ?_⟩)
        by_cases hsr : s = r
        · subst hsr; exact ⟨true, Function.update_self _ _ _⟩
        · rw [Function.update_of_ne hsr]; exact hpack s
      · exact .inr (.inr (.inl ⟨hmf, ha, hb⟩))
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · rw [happ r] at hr; cases hr
      · obtain ⟨_, _, h⟩ := hw 0; rw [happ 0] at h; cases h
      · obtain ⟨_, h⟩ := hp 0; rw [happ 0] at h; cases h
      · have h := hp 0; rw [happ 0] at h; cases h
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · rw [hstop r] at hr; cases hr
      · obtain ⟨_, _, h⟩ := hw 0; rw [hstop 0] at h; cases h
      · obtain ⟨_, h⟩ := hp 0; rw [hstop 0] at h; cases h
      · have h := hp 0; rw [hstop 0] at h; cases h

private theorem proto_refines {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired sent : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (hsentLen : ∀ s, (sent s).length = 10)
    (hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val))
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hsteps : ProtoStepsPaired p steps)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n) :
    (protoSystem sem (buildProtoRank p sent steps applyValues)).Refines (protocol p) (protoView p) where
  initial a ha := ⟨hs, by simp [protoView, ha 0]⟩
  simulate a b hreach hstep := by
    have hinv := proto_inv_reachable sem p hs hdr paired sent hheader hpairedLen hsentLen hsentExp
      hkey steps hsteps applyValues hreach
    rcases hinv with ⟨i, hi, hall⟩ | ⟨hmf, ha, hpack⟩ | ⟨hmf, ha, happ⟩ | ⟨hcond, hstop⟩
    · rcases hstep with ⟨r, j, acc, pm, hr, rfl⟩ | ⟨j, hw, -, hb⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · right
        have hj : j = i := by
          obtain ⟨_, _, h | h, _⟩ := hall r <;> rw [hr] at h <;> cases h; rfl
        subst j
        by_cases h0 : (0 : Fin n) = r
        · subst h0; simp [protoView, hr]
        · obtain ⟨_, _, h0' | h0', _⟩ := hall 0 <;>
            simp [protoView, Function.update_of_ne h0, h0']
      · left
        have hj : j = i := by
          obtain ⟨_, _, hw0⟩ := hw 0
          obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hw0] at h <;> cases h; rfl
        subst j
        have hwait : ∀ r, ∃ acc pm, a r = .waiting i acc pm ∧ StepLocalOk sem p steps i hi r acc pm := by
          intro r
          obtain ⟨acc, pm, hwr⟩ := hw r
          obtain ⟨acc', pm', h | h, hok⟩ := hall r
          · rw [hwr] at h; cases h
          · rw [hwr] at h; cases h; exact ⟨acc, pm, hwr, hok⟩
        obtain ⟨_, hsucc⟩ := proto_join_step sem p hs hdr paired sent hheader hpairedLen hsentLen
          hsentExp hkey steps hsteps applyValues hi hwait hb
        obtain ⟨_, _, hw0⟩ := hw 0
        have hva : protoView p a = .check i := by simp [protoView, hw0]
        rw [hva]
        exact ⟨.join, hsucc⟩
      · obtain ⟨_, h0⟩ := hp 0
        obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
      · have h0 := hp 0
        obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨_, r, hr, rfl⟩ | ⟨hp, _, _, hb⟩
      · obtain ⟨_, h⟩ := hpack r; rw [hr] at h; cases h
      · obtain ⟨_, _, h⟩ := hw 0; obtain ⟨_, hp⟩ := hpack 0; rw [h] at hp; cases hp
      · left
        set left := univ.filter fun s => a s = .packing false
        have hmem : r ∈ left := by simp [left, hr]
        have hne : left ≠ ∅ := Finset.nonempty_iff_ne_empty.mp ⟨r, hmem⟩
        have hva : protoView p a = .packing left := by
          obtain ⟨b0, hb0⟩ := hpack 0; simp [protoView, hb0, left]
        have hvb : protoView p (Function.update a r (.packing true)) = .packing (left.erase r) := by
          have hb0 : ∃ b0, Function.update a r (.packing true) 0 = .packing b0 := by
            by_cases h0 : (0 : Fin n) = r
            · subst h0; exact ⟨true, Function.update_self _ _ _⟩
            · rw [Function.update_of_ne h0]; exact hpack 0
          obtain ⟨b0, hb0⟩ := hb0
          simp only [protoView, hb0]
          congr 1
          ext s
          by_cases hsr : s = r
          · subst hsr; simp [left]
          · simp [left, hsr]
        rw [hva, hvb]
        exact ⟨.pack r, by
          simp only [successors, hne, ↓reduceIte, List.mem_map, List.mem_filter,
            List.mem_finRange, true_and, decide_eq_true_eq]
          exact ⟨r, hmem, rfl⟩⟩
      · left
        have hva : protoView p a = .packing ∅ := by
          have hemp : (univ.filter fun s => a s = .packing false) = ∅ := by
            ext s; simp [hp s]
          simp [protoView, hp 0, hemp]
        have hvb : protoView p b = .applied := by simp [protoView, hb 0]
        rw [hva, hvb]
        exact ⟨.join, by simp [successors]⟩
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · rw [happ r] at hr; cases hr
      · obtain ⟨_, _, h⟩ := hw 0; rw [happ 0] at h; cases h
      · obtain ⟨_, h⟩ := hp 0; rw [happ 0] at h; cases h
      · have h := hp 0; rw [happ 0] at h; cases h
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · rw [hstop r] at hr; cases hr
      · obtain ⟨_, _, h⟩ := hw 0; rw [hstop 0] at h; cases h
      · obtain ⟨_, h⟩ := hp 0; rw [hstop 0] at h; cases h
      · have h := hp 0; rw [hstop 0] at h; cases h

private lemma afterChecks_ne_check {n : ℕ} [NeZero n] (p : Inputs n) (j : ℕ) :
    afterChecks p ≠ .check j := by
  unfold afterChecks
  split
  · intro h; cases h
  · cases p.api 0 with
    | gather => cases needSeed p <;> intro h <;> cases h
    | _ => intro h; cases h

private def protoIsReady : ProtoLocal → Bool
  | .ready _ _ _ => true
  | _ => false

private def protoMeasure {n : ℕ} [NeZero n] (p : Inputs n) (x : Fin n → ProtoLocal) : ℕ :=
  match x 0 with
  | .ready i _ _ | .waiting i _ _ =>
    (checks p - i) * (n + 1) + (univ.filter fun r => protoIsReady (x r)).card + (n + 1)
  | .packing _ => (univ.filter fun r => x r = .packing false).card + 1
  | .applied | .stopped _ => 0

private lemma card_proto_ready_le {n : ℕ} (x : Fin n → ProtoLocal) :
    (univ.filter fun r => protoIsReady (x r)).card ≤ n := by
  simpa using card_filter_le univ fun r => protoIsReady (x r)

private theorem proto_terminates {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired sent : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (hsentLen : ∀ s, (sent s).length = 10)
    (hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val))
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hsteps : ProtoStepsPaired p steps)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n) :
    (protoSystem sem (buildProtoRank p sent steps applyValues)).Terminates ProtoTerminal
      (protoMeasure p) (· < ·) where
  wf := wellFounded_lt
  progress a hreach hnd := by
    have hinv := proto_inv_reachable sem p hs hdr paired sent hheader hpairedLen hsentLen hsentExp
      hkey steps hsteps applyValues hreach
    rcases hinv with ⟨i, hi, hall⟩ | ⟨hmf, ha, hpack⟩ | ⟨_, _, happ⟩ | ⟨_, hstop⟩
    · by_cases hr : ∃ r acc pm, a r = .ready i acc pm
      · obtain ⟨r, acc, pm, hr⟩ := hr
        refine ⟨Function.update a r (.waiting i acc pm), .inl ⟨r, i, acc, pm, hr, rfl⟩, fun h => ?_⟩
        have := congrFun h r
        simp [hr] at this
      · have hw : ∀ r, ∃ acc pm, a r = .waiting i acc pm := fun r => by
          obtain ⟨acc, pm, h | h, _⟩ := hall r
          · exact absurd ⟨r, acc, pm, h⟩ hr
          · exact ⟨acc, pm, h⟩
        let prog := buildProtoRank p sent steps applyValues
        let b : Fin n → ProtoLocal := fun r =>
          match a r with
          | .waiting _ acc pm => (prog r).step i acc pm (protoReceive sem prog i r)
          | s => s
        have hb : ∀ r, match a r with
            | .waiting _ acc pm => b r = (prog r).step i acc pm (protoReceive sem prog i r)
            | _ => False := fun r => by
          obtain ⟨acc, pm, hwr⟩ := hw r
          simp [b, hwr]
        refine ⟨b, .inr (.inl ⟨i, hw, proto_matched p sent hsentLen steps applyValues hi, hb⟩), fun h => ?_⟩
        have hwait : ∀ r, ∃ acc pm, a r = .waiting i acc pm ∧ StepLocalOk sem p steps i hi r acc pm := by
          intro r
          obtain ⟨acc, pm, hwr⟩ := hw r
          obtain ⟨acc', pm', h' | h', hok⟩ := hall r
          · rw [hwr] at h'; cases h'
          · rw [hwr] at h'; cases h'; exact ⟨acc, pm, hwr, hok⟩
        obtain ⟨_, hsucc⟩ := proto_join_step sem p hs hdr paired sent hheader hpairedLen hsentLen
          hsentExp hkey steps hsteps applyValues hi hwait hb
        have hvb : protoView p b = protoView p a := congrArg (protoView p) h.symm
        obtain ⟨_, _, hw0⟩ := hw 0
        have hva : protoView p a = .check i := by simp [protoView, hw0]
        rw [hvb, hva] at hsucc
        simp only [successors, List.mem_singleton, Prod.mk.injEq, true_and] at hsucc
        split at hsucc
        · cases hsucc
        · exact absurd hsucc.symm (afterChecks_ne_check p i)
    · by_cases hu : ∃ r, a r = .packing false
      · obtain ⟨r, hr⟩ := hu
        refine ⟨Function.update a r (.packing true), .inr (.inr (.inl ⟨hpack, r, hr, rfl⟩)),
          fun h => ?_⟩
        have := congrFun h r
        simp [hr] at this
      · have hallt : ∀ r, a r = .packing true := fun r => by
          obtain ⟨b, hb⟩ := hpack r
          cases b
          · exact absurd ⟨r, hb⟩ hu
          · exact hb
        obtain ⟨hopv, hmatchv⟩ := proto_matched_apply_values p sent steps applyValues hmf ha
        refine ⟨fun _ => .applied,
          .inr (.inr (.inr ⟨hallt, hopv, hmatchv, fun _ => rfl⟩)), fun h => ?_⟩
        have := congrFun h 0
        rw [hallt 0] at this; cases this
    · exact absurd (fun r => by simp [happ r]) hnd
    · exact absurd (fun r => by simp [hstop r]) hnd
  decreases a b hreach hmove := by
    obtain ⟨hstep, hne⟩ := hmove
    have hinv := proto_inv_reachable sem p hs hdr paired sent hheader hpairedLen hsentLen hsentExp
      hkey steps hsteps applyValues hreach
    rcases hinv with ⟨i, hi, hall⟩ | ⟨hmf, ha, hpack⟩ | ⟨_, _, happ⟩ | ⟨_, hstop⟩
    · rcases hstep with ⟨r, j, acc, pm, hr, rfl⟩ | ⟨j, hw, -, hb⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · have hj : j = i := by
          obtain ⟨_, _, h | h, _⟩ := hall r <;> rw [hr] at h <;> cases h; rfl
        subst j
        have hcard : (univ.filter fun s => protoIsReady (Function.update a r (.waiting i acc pm) s)).card <
            (univ.filter fun s => protoIsReady (a s)).card := by
          apply card_lt_card
          refine ⟨fun s hs => ?_, fun hsub => ?_⟩
          · simp only [mem_filter, mem_univ, true_and] at hs ⊢
            by_cases h : s = r
            · subst h; simp [protoIsReady] at hs
            · simpa [Function.update_of_ne h] using hs
          · have : r ∈ univ.filter fun s => protoIsReady (Function.update a r (.waiting i acc pm) s) :=
              hsub (by rw [mem_filter]; exact ⟨mem_univ _, by rw [hr]; rfl⟩)
            rw [mem_filter, Function.update_self] at this
            exact absurd this.2 (by simp [protoIsReady])
        obtain ⟨acc0, pm0, h0 | h0, _⟩ := hall 0
        · by_cases h0r : (0 : Fin n) = r
          · subst h0r
            simp only [protoMeasure, Function.update_self, h0]; omega
          · simp only [protoMeasure, Function.update_of_ne h0r, h0]; omega
        · by_cases h0r : (0 : Fin n) = r
          · subst h0r; rw [h0] at hr; cases hr
          · simp only [protoMeasure, Function.update_of_ne h0r, h0]; omega
      · have hj : j = i := by
          obtain ⟨_, _, hw0⟩ := hw 0
          obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hw0] at h <;> cases h; rfl
        subst j
        have hwait : ∀ r, ∃ acc pm, a r = .waiting i acc pm ∧ StepLocalOk sem p steps i hi r acc pm := by
          intro r
          obtain ⟨acc, pm, hwr⟩ := hw r
          obtain ⟨acc', pm', h' | h', hok⟩ := hall r
          · rw [hwr] at h'; cases h'
          · rw [hwr] at h'; cases h'; exact ⟨acc, pm, hwr, hok⟩
        have hzero : (univ.filter fun s => protoIsReady (a s)).card = 0 := by
          have : ∀ s, protoIsReady (a s) = false := fun s => by
            obtain ⟨_, _, hws⟩ := hw s; simp [hws, protoIsReady]
          simp [this]
        obtain ⟨_, _, hw0⟩ := hw 0
        have hma : protoMeasure p a = (checks p - i) * (n + 1) + (n + 1) := by
          simp [protoMeasure, hw0, hzero]
        obtain ⟨hinvb, hsucc⟩ := proto_join_step sem p hs hdr paired sent hheader hpairedLen
          hsentLen hsentExp hkey steps hsteps applyValues hi hwait hb
        rw [hma]
        rcases hinvb with ⟨i', hi', hallb⟩ | ⟨_, _, hpb⟩ | ⟨_, _, hapb⟩ | ⟨_, hstb⟩
        · obtain ⟨_, _, h0b | h0b, _⟩ := hallb 0
          · have hi'_eq : i' = i + 1 := by
              have hvb : protoView p b = .check i' := by simp [protoView, h0b]
              rw [hvb] at hsucc
              simp only [successors, List.mem_singleton, Prod.mk.injEq, true_and] at hsucc
              split at hsucc
              · cases hsucc; rfl
              · exact absurd hsucc.symm (afterChecks_ne_check p i')
            have hmb : protoMeasure p b ≤ (checks p - (i + 1)) * (n + 1) + n + (n + 1) := by
              simp only [protoMeasure, h0b, hi'_eq]
              have := card_proto_ready_le b; omega
            have hsub : checks p - i = (checks p - (i + 1)) + 1 := by omega
            rw [hsub, Nat.add_mul, one_mul]; omega
          · have hi'_eq : i' = i + 1 := by
              have hvb : protoView p b = .check i' := by simp [protoView, h0b]
              rw [hvb] at hsucc
              simp only [successors, List.mem_singleton, Prod.mk.injEq, true_and] at hsucc
              split at hsucc
              · cases hsucc; rfl
              · exact absurd hsucc.symm (afterChecks_ne_check p i')
            have hmb : protoMeasure p b ≤ (checks p - (i + 1)) * (n + 1) + n + (n + 1) := by
              simp only [protoMeasure, h0b, hi'_eq]
              have := card_proto_ready_le b; omega
            have hsub : checks p - i = (checks p - (i + 1)) + 1 := by omega
            rw [hsub, Nat.add_mul, one_mul]; omega
        · obtain ⟨b0, hb0⟩ := hpb 0
          have hcard_le : (univ.filter fun r => b r = .packing false).card ≤ n := by
            simpa using card_filter_le univ fun r => b r = .packing false
          simp only [protoMeasure, hb0]
          have hpos1 : 1 ≤ checks p - i := by omega
          have := Nat.mul_le_mul_right (n + 1) hpos1
          omega
        · simp [protoMeasure, hapb 0]
        · simp [protoMeasure, hstb 0]
      · obtain ⟨_, h0⟩ := hp 0; obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
      · have h0 := hp 0; obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨_, r, hr, rfl⟩ | ⟨hp, _, _, hb⟩
      · obtain ⟨_, h⟩ := hpack r; rw [hr] at h; cases h
      · obtain ⟨_, _, h⟩ := hw 0; obtain ⟨_, hp⟩ := hpack 0; rw [h] at hp; cases hp
      · have hcard : (univ.filter fun s => Function.update a r (.packing true) s = .packing false).card <
            (univ.filter fun s => a s = .packing false).card := by
          apply card_lt_card
          refine ⟨fun s hs => ?_, fun hsub => ?_⟩
          · simp only [mem_filter, mem_univ, true_and] at hs ⊢
            by_cases h : s = r
            · subst h; simp at hs
            · simpa [Function.update_of_ne h] using hs
          · have : r ∈ univ.filter fun s => Function.update a r (.packing true) s = .packing false :=
              hsub (by rw [mem_filter]; exact ⟨mem_univ _, hr⟩)
            rw [mem_filter, Function.update_self] at this
            cases this.2
        obtain ⟨b0, hb0⟩ := hpack 0
        have hb0' : ∃ b0', Function.update a r (.packing true) 0 = .packing b0' := by
          by_cases h0r : (0 : Fin n) = r
          · subst h0r; exact ⟨true, Function.update_self _ _ _⟩
          · rw [Function.update_of_ne h0r]; exact ⟨b0, hb0⟩
        obtain ⟨b0', hb0'⟩ := hb0'
        simp only [protoMeasure, hb0, hb0']
        omega
      · obtain ⟨b0, hb0⟩ := hpack 0
        simp [protoMeasure, hb0, hb 0]
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · rw [happ r] at hr; cases hr
      · obtain ⟨_, _, h⟩ := hw 0; rw [happ 0] at h; cases h
      · obtain ⟨_, h⟩ := hp 0; rw [happ 0] at h; cases h
      · have h := hp 0; rw [happ 0] at h; cases h
    · rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · rw [hstop r] at hr; cases hr
      · obtain ⟨_, _, h⟩ := hw 0; rw [hstop 0] at h; cases h
      · obtain ⟨_, h⟩ := hp 0; rw [hstop 0] at h; cases h
      · have h := hp 0; rw [hstop 0] at h; cases h
  stable a b _ hdone hstep := by
    rcases hstep with ⟨r, _, _, _, hr, -⟩ | ⟨_, hw, -, -⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
    · have := hdone r; rw [hr] at this; exact this.elim
    · obtain ⟨_, _, h0⟩ := hw 0; have := hdone 0; rw [h0] at this; exact this.elim
    · obtain ⟨_, h0⟩ := hp 0; have := hdone 0; rw [h0] at this; exact this.elim
    · have h0 := hp 0; have := hdone 0; rw [h0] at this; exact this.elim

/-- Shared kernel-binding proposition connecting `buildProtoRank` to the extracted `preflight_kernel`
functions (`expand_for_max`, `paired_max_agrees`, `gate_word`, `gate_outcome`, `word_chunk_count`,
`word_chunk_bounds`, `words_equal`) on the actual received `MIN` and `MAX` buffers, and binding
both `Alltoallv` steps (`indices` in `prepare`, `values` in `apply_views`) to `AlltoallvCall` and
`ProtoMatched`. -/
private theorem buildProtoRank_kernels {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n) :
    ∃ (sent : Fin n → Slice Std.U64),
      let prog := buildProtoRank p sent steps applyValues
      (∀ s, (sent s).length = 10 ∧
        wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val)) ∧
      (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
        (prog s).op 0 = .allreduceMax ∧ (prog s).send 0 = wire (sent s)) ∧
      (∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
        ∃ eq : Bool, paired_max_agrees red 5#usize = ok (.Ok eq) ∧
          (prog r).step 0 true none (wire red) =
            protoAfter (checks p) (p.api 0 == .apply) 0 eq true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hcall hflag,
        steps i hi0 hi = .gate flags hcall hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧
            (prog s).op i = .allreduceMin ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (prog r).step i true none [red.val] =
                protoAfter (checks p) (p.api 0 == .apply) i (decide (o = .Proceed)) true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen hcall hnf,
        steps i hi0 hi = .wordMin len cs cIdx hcs hidx words hlen hcall hnf →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMin ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen
          isFinal hf isZst hz hcall hagree,
        steps i hi0 hi = .wordMax len cs cIdx hcs hidx words hlen isFinal hf isZst hz hcall hagree →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMax ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val)) ∧
            ∀ r (acc : Bool) (minBuf maxBuf : Slice Std.U64),
              wire minBuf = sem.allreduceMin (fun s => (prog s).send i) r →
              wire maxBuf = sem.allreduceMax (fun s => (prog s).send i) r →
              ∃ eq : Bool, words_equal minBuf maxBuf = ok eq ∧
                (prog r).step i acc (some (wire minBuf)) (wire maxBuf) =
                  if isFinal then
                    protoAfter (checks p) (p.api 0 == .apply) i ((acc && eq) && !isZst) true none
                  else
                    protoAfter (checks p) (p.api 0 == .apply) i true (acc && eq) none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) call hphase hop hfail,
        steps i hi0 hi = .alltoallv call hphase hop hfail →
        (∀ r, (prog r).op i = .alltoallv ∧
          (prog r).send i = call.send r ∧
          (prog r).sendCounts i = call.sendCounts r ∧
          (prog r).recvCounts i = call.recvCounts r) ∧
        ProtoMatched prog i) ∧
      (∀ (hmf : (mismatch p || failed p) = false) (ha : p.api 0 = .apply),
        callAt p (checks p) = values ∧
        (∀ r, (prog r).op (checks p) = .alltoallv ∧
          (prog r).send (checks p) = (applyValues hmf ha).send r ∧
          (prog r).sendCounts (checks p) = (applyValues hmf ha).sendCounts r ∧
          (prog r).recvCounts (checks p) = (applyValues hmf ha).recvCounts r) ∧
        ProtoMatched prog (checks p)) := by
  choose sent hexp hsentLen hsentVal using fun s =>
    expand_for_max_spec (hdr s) (paired s) (by rw [hpairedLen s, hheader s])
  have hsent10 : ∀ s, (sent s).length = 10 := fun s => (hsentLen s).trans (hpairedLen s)
  have hsentExp := expand_header_wire hdr paired sent hheader hpairedLen hsentLen hsentVal
  refine ⟨sent, fun s => ⟨hsent10 s, hsentExp s⟩, fun s => ⟨hexp s, rfl, rfl⟩, ?_, ?_, ?_, ?_,
    ?_, ?_⟩
  · intro r red hred
    have hlen10 : red.length = 10 := by
      rw [sem.allreduceMax_lanes 10 _ (fun s => by rw [wire_length, hsent10 s]) r] at hred
      have := congrArg List.length hred
      rwa [wire_length, List.length_ofFn] at this
    obtain ⟨res, hres, -, hok⟩ := paired_max_agrees_spec red 5#usize
    have hres_eq := hok usize_half_ge_5 hlen10
    refine ⟨decide (pairedMaxAgrees (red.val.map (·.val)) 5), ?_, ?_⟩
    · rw [hres, hres_eq]; rfl
    · have hmap : (wire red).map Int.toNat = red.val.map (·.val) := by
        simp [wire, List.map_map, Function.comp_def]
      simp only [buildProtoRank, ↓reduceDIte, hmap]
  · intro i hi0 hi flags hcall hflag hst
    choose w hw hwv using fun s => gate_word_spec (flags s)
    refine ⟨w, fun s => ⟨hw s, by simp [buildProtoRank, Nat.ne_of_gt hi0, hi, hst],
        by simp [buildProtoRank, Nat.ne_of_gt hi0, hi, hst, hwv s]⟩, fun r red hred => ?_⟩
    refine ⟨_, gate_outcome_spec (flags r) red, ?_⟩
    simp only [buildProtoRank, Nat.ne_of_gt hi0, ↓reduceDIte, hi, hst, List.headD_cons]
    by_cases hred0 : red.val = 0
    · cases flags r <;> simp [hred0]
    · simp [hred0]
  · intro i hi0 hi len cs cIdx hcs hidx words hlen hcall hnf hst
    obtain ⟨count, hcount, hcv⟩ := word_chunk_count_spec len cs
    have hne : cs.val ≠ 0 := by omega
    have hcc : count.val = chunkCount cs.val len.val := by simpa [hne] using hcv
    obtain ⟨st, sp, hbounds, hst_v, hsp_v, _⟩ := word_chunk_bounds_spec len cs cIdx hcs hidx
    refine ⟨count, hcount, hcc ▸ hidx, st, sp, hbounds, fun s => ?_⟩
    refine ⟨by simp [buildProtoRank, Nat.ne_of_gt hi0, hi, hst], ?_⟩
    simp only [buildProtoRank, Nat.ne_of_gt hi0, ↓reduceDIte, hi, hst, chunkWire]
    rw [hsp_v, Nat.add_sub_cancel_left, hst_v]
  · intro i hi0 hi len cs cIdx hcs hidx words hlen isFinal hf isZst hz hcall hagree hst
    obtain ⟨count, hcount, hcv⟩ := word_chunk_count_spec len cs
    have hne : cs.val ≠ 0 := by omega
    have hcc : count.val = chunkCount cs.val len.val := by simpa [hne] using hcv
    obtain ⟨st, sp, hbounds, hst_v, hsp_v, _⟩ := word_chunk_bounds_spec len cs cIdx hcs hidx
    refine ⟨count, hcount, hcc ▸ hidx, st, sp, hbounds, fun s => ?_,
      fun r acc minBuf maxBuf hmin hmax => ?_⟩
    · refine ⟨by simp [buildProtoRank, Nat.ne_of_gt hi0, hi, hst], ?_⟩
      simp only [buildProtoRank, Nat.ne_of_gt hi0, ↓reduceDIte, hi, hst, chunkWire]
      rw [hsp_v, Nat.add_sub_cancel_left, hst_v]
    · refine ⟨decide (minBuf.val = maxBuf.val), words_equal_spec minBuf maxBuf, ?_⟩
      have hweq : decide (wire minBuf = wire maxBuf) = decide (minBuf.val = maxBuf.val) := by
        rw [Bool.eq_iff_iff, decide_eq_true_eq, decide_eq_true_eq, wire_eq_iff]
      simp only [buildProtoRank, Nat.ne_of_gt hi0, ↓reduceDIte, hi, hst, hweq]
  · intro i hi0 hi call hphase hop hfail hst
    refine ⟨fun r => ?_, proto_matched p sent hsent10 steps applyValues hi⟩
    simp [buildProtoRank, Nat.ne_of_gt hi0, hi, hst]
  · intro hmf ha
    have hne0 : checks p ≠ 0 := Nat.ne_of_gt (checks_positive p)
    refine ⟨callAt_apply_values p hmf ha, fun r => ?_,
      (proto_matched_apply_values p sent steps applyValues hmf ha).2⟩
    simp [buildProtoRank, hne0, hmf, ha]

/-- **`CollectiveProtocol.Model.protocol`** (`SpatialRemapPlan::prepare` / `apply_views`):
composing the extracted header (`expand_for_max`, `paired_max_agrees`), gate (`gate_word`,
`gate_outcome`) and chunked `MIN`/`MAX` word-comparison (`word_chunk_count`, `word_chunk_bounds`,
`words_equal`) kernels under `MpiSemantics` produces a stateful phase-indexed Rust protocol system
`protoSystem` (with genuine received-buffer `MIN`/`MAX` accumulation, local post-descriptor ZST
exit, same-API header rejection, operation-dispatched native joins with peerwise `Alltoallv` count
matching permitting uneven per-rank totals, and `apply_views` `.packing` -> `.applied` via the
`ProtoMatched` `Plan.values` `Alltoallv` join) that refines `Model.protocol p` and whose fair
traces reach agreement exit at `Model.afterChecks p` (and `.applied` on accepted `apply_views`). -/
theorem protocol_final {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hsteps : ProtoStepsPaired p steps)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n) :
    ∃ prog : Fin n → ProtoRank n,
      (∃ sent : Fin n → Slice Std.U64,
        (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
          (prog s).op 0 = .allreduceMax ∧ (prog s).send 0 = wire (sent s)) ∧
        ∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          ∃ eq : Bool, paired_max_agrees red 5#usize = ok (.Ok eq) ∧
            (prog r).step 0 true none (wire red) =
              protoAfter (checks p) (p.api 0 == .apply) 0 eq true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hcall hflag,
        steps i hi0 hi = .gate flags hcall hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧
            (prog s).op i = .allreduceMin ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (prog r).step i true none [red.val] =
                protoAfter (checks p) (p.api 0 == .apply) i (decide (o = .Proceed)) true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen hcall hnf,
        steps i hi0 hi = .wordMin len cs cIdx hcs hidx words hlen hcall hnf →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMin ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen
          isFinal hf isZst hz hcall hagree,
        steps i hi0 hi = .wordMax len cs cIdx hcs hidx words hlen isFinal hf isZst hz hcall hagree →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMax ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val)) ∧
            ∀ r (acc : Bool) (minBuf maxBuf : Slice Std.U64),
              wire minBuf = sem.allreduceMin (fun s => (prog s).send i) r →
              wire maxBuf = sem.allreduceMax (fun s => (prog s).send i) r →
              ∃ eq : Bool, words_equal minBuf maxBuf = ok eq ∧
                (prog r).step i acc (some (wire minBuf)) (wire maxBuf) =
                  if isFinal then
                    protoAfter (checks p) (p.api 0 == .apply) i ((acc && eq) && !isZst) true none
                  else
                    protoAfter (checks p) (p.api 0 == .apply) i true (acc && eq) none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) call hphase hop hfail,
        steps i hi0 hi = .alltoallv call hphase hop hfail →
        (∀ r, (prog r).op i = .alltoallv ∧
          (prog r).send i = call.send r ∧
          (prog r).sendCounts i = call.sendCounts r ∧
          (prog r).recvCounts i = call.recvCounts r) ∧
        ProtoMatched prog i) ∧
      (∀ (hmf : (mismatch p || failed p) = false) (ha : p.api 0 = .apply),
        callAt p (checks p) = values ∧
        (∀ r, (prog r).op (checks p) = .alltoallv ∧
          (prog r).send (checks p) = (applyValues hmf ha).send r ∧
          (prog r).sendCounts (checks p) = (applyValues hmf ha).sendCounts r ∧
          (prog r).recvCounts (checks p) = (applyValues hmf ha).recvCounts r) ∧
        ProtoMatched prog (checks p)) ∧
      (protoSystem sem prog).Refines (protocol p) (protoView p) ∧
      (∀ x : ℕ → Fin n → ProtoLocal,
        (protoSystem sem prog).Trace x → (protoSystem sem prog).Fair x →
        ∃ t, ProtoTerminal (x t) ∧
          (protoView p (x t) =
            if (mismatch p || failed p) = false ∧ p.api 0 = .apply then .applied
            else afterChecks p)) := by
  obtain ⟨sent, hsentProp, h0, h0p, hgate, hmin, hmax, hallv, happv⟩ :=
    buildProtoRank_kernels sem p hdr paired hheader hpairedLen steps applyValues
  have hsent10 : ∀ s, (sent s).length = 10 := fun s => (hsentProp s).1
  have hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val) :=
    fun s => (hsentProp s).2
  refine ⟨buildProtoRank p sent steps applyValues, ⟨sent, h0, h0p⟩, hgate, hmin, hmax, hallv,
    happv,
    proto_refines sem p hs hdr paired sent hheader hpairedLen hsent10 hsentExp hkey steps hsteps
      applyValues,
    fun x htr hfair => ?_⟩
  obtain ⟨t, ht⟩ := (protoSystem sem (buildProtoRank p sent steps applyValues)).eventually_done
    (proto_terminates sem p hs hdr paired sent hheader hpairedLen hsent10 hsentExp hkey steps
      hsteps applyValues)
    htr hfair
  have hterm : ProtoTerminal (x t) := ht t le_rfl
  refine ⟨t, hterm, ?_⟩
  have hinv := proto_inv_reachable sem p hs hdr paired sent hheader hpairedLen hsent10 hsentExp
    hkey steps hsteps applyValues
    ((protoSystem sem (buildProtoRank p sent steps applyValues)).reachable_at htr t)
  rcases hinv with ⟨_, _, hall⟩ | ⟨_, _, hpack⟩ | ⟨hmf, ha, happ⟩ | ⟨hcond, hstop⟩
  · obtain ⟨_, _, h | h, _⟩ := hall 0
    · have := hterm 0; rw [h] at this; exact this.elim
    · have := hterm 0; rw [h] at this; exact this.elim
  · obtain ⟨_, h⟩ := hpack 0; have := hterm 0; rw [h] at this; exact this.elim
  · simp [protoView, happ 0, hmf, ha]
  · have hnot : ¬ ((mismatch p || failed p) = false ∧ p.api 0 = .apply) := by
      rintro ⟨hmf, ha⟩
      rcases hcond with h | h
      · rw [hmf] at h; cases h
      · exact h ha
    simp only [hnot, ↓reduceIte, protoView, hstop 0]
    cases hmf : (mismatch p || failed p)
    · rfl
    · simp [afterChecks, hmf]

/-- **`CollectiveProtocol.Model.afterChecks`** (`SpatialRemapPlan::prepare` / `apply_views`):
every reachable agreement-exit state of the stateful kernel-backed protocol system `protoSystem`
agrees across all ranks on `!(mismatch p || failed p)` and projects to `Model.afterChecks p`, and
every fair trace reaches such an agreement-exit state. -/
theorem afterChecks_final {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hsteps : ProtoStepsPaired p steps)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n) :
    ∃ prog : Fin n → ProtoRank n,
      (∃ sent : Fin n → Slice Std.U64,
        (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
          (prog s).op 0 = .allreduceMax ∧ (prog s).send 0 = wire (sent s)) ∧
        ∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          ∃ eq : Bool, paired_max_agrees red 5#usize = ok (.Ok eq) ∧
            (prog r).step 0 true none (wire red) =
              protoAfter (checks p) (p.api 0 == .apply) 0 eq true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hcall hflag,
        steps i hi0 hi = .gate flags hcall hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧
            (prog s).op i = .allreduceMin ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (prog r).step i true none [red.val] =
                protoAfter (checks p) (p.api 0 == .apply) i (decide (o = .Proceed)) true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen hcall hnf,
        steps i hi0 hi = .wordMin len cs cIdx hcs hidx words hlen hcall hnf →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMin ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen
          isFinal hf isZst hz hcall hagree,
        steps i hi0 hi = .wordMax len cs cIdx hcs hidx words hlen isFinal hf isZst hz hcall hagree →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMax ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val)) ∧
            ∀ r (acc : Bool) (minBuf maxBuf : Slice Std.U64),
              wire minBuf = sem.allreduceMin (fun s => (prog s).send i) r →
              wire maxBuf = sem.allreduceMax (fun s => (prog s).send i) r →
              ∃ eq : Bool, words_equal minBuf maxBuf = ok eq ∧
                (prog r).step i acc (some (wire minBuf)) (wire maxBuf) =
                  if isFinal then
                    protoAfter (checks p) (p.api 0 == .apply) i ((acc && eq) && !isZst) true none
                  else
                    protoAfter (checks p) (p.api 0 == .apply) i true (acc && eq) none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) call hphase hop hfail,
        steps i hi0 hi = .alltoallv call hphase hop hfail →
        (∀ r, (prog r).op i = .alltoallv ∧
          (prog r).send i = call.send r ∧
          (prog r).sendCounts i = call.sendCounts r ∧
          (prog r).recvCounts i = call.recvCounts r) ∧
        ProtoMatched prog i) ∧
      (∀ (hmf : (mismatch p || failed p) = false) (ha : p.api 0 = .apply),
        callAt p (checks p) = values ∧
        (∀ r, (prog r).op (checks p) = .alltoallv ∧
          (prog r).send (checks p) = (applyValues hmf ha).send r ∧
          (prog r).sendCounts (checks p) = (applyValues hmf ha).sendCounts r ∧
          (prog r).recvCounts (checks p) = (applyValues hmf ha).recvCounts r) ∧
        ProtoMatched prog (checks p)) ∧
      (∀ x, (protoSystem sem prog).Reachable x →
        ((∀ r, x r = .packing false) ∨ (∀ r, ∃ b, x r = .stopped b)) →
        protoView p x = afterChecks p) ∧
      (∀ x : ℕ → Fin n → ProtoLocal,
        (protoSystem sem prog).Trace x → (protoSystem sem prog).Fair x →
        ∃ t, ProtoAgreementDone (x t) ∧ protoView p (x t) = afterChecks p) := by
  obtain ⟨sent, hsentProp, h0, h0p, hgate, hmin, hmax, hallv, happv⟩ :=
    buildProtoRank_kernels sem p hdr paired hheader hpairedLen steps applyValues
  have hsent10 : ∀ s, (sent s).length = 10 := fun s => (hsentProp s).1
  have hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val) :=
    fun s => (hsentProp s).2
  let prog := buildProtoRank p sent steps applyValues
  have hinv_fn := fun {x} hr =>
    proto_inv_reachable sem p hs hdr paired sent hheader hpairedLen hsent10 hsentExp hkey steps
      hsteps applyValues (x := x) hr
  refine ⟨prog, ⟨sent, h0, h0p⟩, hgate, hmin, hmax, hallv, happv, fun x hreach hexit => ?_,
    fun x htr hfair => ?_⟩
  · rcases hinv_fn hreach with ⟨_, _, hall⟩ | ⟨hmf, ha, _⟩ | ⟨_, _, happ⟩ | ⟨_, hstop⟩
    · rcases hexit with hp | hs'
      · obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hp 0] at h <;> cases h
      · obtain ⟨_, hs0⟩ := hs' 0; obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hs0] at h <;> cases h
    · rcases hexit with hp | hs'
      · simp [protoView, hp, afterChecks, hmf, ha]
      · obtain ⟨_, hs0⟩ := hs' 0
        have := hinv_fn hreach
        rcases this with ⟨_, _, hall⟩ | ⟨_, _, hpack⟩ | ⟨_, _, happ⟩ | ⟨_, hstop⟩
        · obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hs0] at h <;> cases h
        · obtain ⟨_, hp0⟩ := hpack 0; rw [hs0] at hp0; cases hp0
        · have ha0 := happ 0; rw [hs0] at ha0; cases ha0
        · cases hmf' : (mismatch p || failed p) <;> simp [protoView, hstop 0, afterChecks, hmf']
    · rcases hexit with hp | hs'
      · have := happ 0; rw [hp 0] at this; cases this
      · obtain ⟨_, hs0⟩ := hs' 0; have := happ 0; rw [hs0] at this; cases this
    · cases hmf' : (mismatch p || failed p) <;> simp [protoView, hstop 0, afterChecks, hmf']
  · obtain ⟨tEnd, htEnd⟩ := (protoSystem sem prog).eventually_done
      (proto_terminates sem p hs hdr paired sent hheader hpairedLen hsent10 hsentExp hkey steps
        hsteps applyValues)
      htr hfair
    have hex : ∃ t, ProtoAgreementDone (x t) :=
      ⟨tEnd, fun r => by
        have h := htEnd tEnd le_rfl r
        cases hxr : x tEnd r <;> simp [hxr] at h ⊢⟩
    classical
    let t0 := Nat.find hex
    have ht0_done : ProtoAgreementDone (x t0) := Nat.find_spec hex
    have h0_not : ¬ ProtoAgreementDone (x 0) := fun h => by
      have := h 0; rw [htr.1 0] at this; exact this
    have ht0_pos : 0 < t0 := Nat.pos_of_ne_zero fun h => h0_not (h ▸ ht0_done)
    have hprev_not : ¬ ProtoAgreementDone (x (t0 - 1)) := Nat.find_min hex (by omega)
    have hstep := htr.2 (t0 - 1)
    rw [show t0 - 1 + 1 = t0 by omega] at hstep
    have hstep_ne : (protoSystem sem prog).next (x (t0 - 1)) (x t0) :=
      hstep.resolve_right fun heq => hprev_not (heq ▸ ht0_done)
    have hinv_prev := hinv_fn ((protoSystem sem prog).reachable_at htr (t0 - 1))
    rcases hinv_prev with ⟨i, hi, hall⟩ | ⟨_, _, hpack⟩ | ⟨_, _, happ⟩ | ⟨_, hstop⟩
    · rcases hstep_ne with ⟨r, j, acc, pm, hr, heq⟩ | ⟨j, hw, -, hb⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · exfalso
        have : ¬ ProtoAgreementDone (Function.update (x (t0 - 1)) r (.waiting j acc pm)) := fun h => by
          have := h r; rw [Function.update_self] at this; exact this
        exact this (heq ▸ ht0_done)
      · have hj : j = i := by
          obtain ⟨_, _, hw0⟩ := hw 0
          obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hw0] at h <;> cases h; rfl
        subst j
        have hwait : ∀ r, ∃ acc pm, x (t0 - 1) r = .waiting i acc pm ∧
            StepLocalOk sem p steps i hi r acc pm := by
          intro r
          obtain ⟨acc, pm, hwr⟩ := hw r
          obtain ⟨acc', pm', h' | h', hok⟩ := hall r
          · rw [hwr] at h'; cases h'
          · rw [hwr] at h'; cases h'; exact ⟨acc, pm, hwr, hok⟩
        obtain ⟨_, hsucc⟩ := proto_join_step sem p hs hdr paired sent hheader hpairedLen hsent10
          hsentExp hkey steps hsteps applyValues hi hwait hb
        refine ⟨t0, ht0_done, ?_⟩
        simp only [successors, List.mem_singleton, Prod.mk.injEq, true_and] at hsucc
        split at hsucc
        · rename_i hlt
          exfalso
          have hinv_t0 := hinv_fn ((protoSystem sem prog).reachable_at htr t0)
          rcases hinv_t0 with ⟨_, _, hall0⟩ | ⟨_, _, hpack0⟩ | ⟨_, _, happ0⟩ | ⟨_, hstop0⟩
          · obtain ⟨_, _, h | h, _⟩ := hall0 0
            · have := ht0_done 0; rw [h] at this; exact this
            · have := ht0_done 0; rw [h] at this; exact this
          · obtain ⟨_, h0⟩ := hpack0 0; simp [protoView, h0] at hsucc
          · simp [protoView, happ0 0] at hsucc
          · cases hmf' : (mismatch p || failed p)
            · simp only [protoView, hstop0 0, hmf', Bool.not_false] at hsucc
              exact absurd hsucc (afterChecks_ne_check p (i + 1))
            · simp [protoView, hstop0 0, hmf'] at hsucc
        · exact hsucc
      · obtain ⟨_, h0⟩ := hp 0; obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
      · have h0 := hp 0; obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [h0] at h <;> cases h
    · exfalso; exact hprev_not fun r => by obtain ⟨_, hr⟩ := hpack r; simp [hr]
    · exfalso; exact hprev_not fun r => by simp [happ r]
    · exfalso; exact hprev_not fun r => by simp [hstop r]

/-- **`CollectiveProtocol.Model.successors`** (`SpatialRemapPlan::prepare` / `apply_views`):
every step of the stateful kernel-backed protocol system `protoSystem` projects to either a stutter
or a transition in `Model.successors p`. Moreover, on any reachable `apply_views` packing state of
`protoSystem`, each per-rank `pack_payload` step and the `ProtoMatched` `Plan.values` (`Alltoallv`)
payload join are actual `protoSystem` transitions projecting to the `.pack r` and `.join` edges of
`Model.successors p`. -/
theorem successors_final {n : ℕ} [NeZero n] (sem : MpiSemantics n) (p : Inputs n)
    (hs : scenario p = true) (hdr paired : Fin n → Slice Std.U64)
    (hheader : ∀ s, (hdr s).length = 5) (hpairedLen : ∀ s, (paired s).length = 10)
    (hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
    (steps : ∀ i, 0 < i → i < checks p → ProtoStep n p i)
    (hsteps : ProtoStepsPaired p steps)
    (applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall n) :
    ∃ prog : Fin n → ProtoRank n,
      (∃ sent : Fin n → Slice Std.U64,
        (∀ s, expand_for_max (hdr s) (paired s) = ok (.Ok (), sent s) ∧
          (prog s).op 0 = .allreduceMax ∧ (prog s).send 0 = wire (sent s)) ∧
        ∀ r (red : Slice Std.U64), wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          ∃ eq : Bool, paired_max_agrees red 5#usize = ok (.Ok eq) ∧
            (prog r).step 0 true none (wire red) =
              protoAfter (checks p) (p.api 0 == .apply) 0 eq true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) flags hcall hflag,
        steps i hi0 hi = .gate flags hcall hflag →
        ∃ w : Fin n → Std.I32,
          (∀ s, gate_word (flags s) = ok (w s) ∧
            (prog s).op i = .allreduceMin ∧ (prog s).send i = [(w s).val]) ∧
          ∀ r (red : Std.I32), [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
            ∃ o, gate_outcome (flags r) red = ok o ∧
              (prog r).step i true none [red.val] =
                protoAfter (checks p) (p.api 0 == .apply) i (decide (o = .Proceed)) true none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen hcall hnf,
        steps i hi0 hi = .wordMin len cs cIdx hcs hidx words hlen hcall hnf →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMin ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val))) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) len cs cIdx hcs hidx words hlen
          isFinal hf isZst hz hcall hagree,
        steps i hi0 hi = .wordMax len cs cIdx hcs hidx words hlen isFinal hf isZst hz hcall hagree →
        ∃ count : Std.Usize, word_chunk_count len cs = ok count ∧ cIdx.val < count.val ∧
          ∃ st sp : Std.Usize, word_chunk_bounds len cs cIdx = ok (st, sp) ∧
            (∀ s, (prog s).op i = .allreduceMax ∧
              (prog s).send i = ((wire (words s)).drop st.val).take (sp.val - st.val)) ∧
            ∀ r (acc : Bool) (minBuf maxBuf : Slice Std.U64),
              wire minBuf = sem.allreduceMin (fun s => (prog s).send i) r →
              wire maxBuf = sem.allreduceMax (fun s => (prog s).send i) r →
              ∃ eq : Bool, words_equal minBuf maxBuf = ok eq ∧
                (prog r).step i acc (some (wire minBuf)) (wire maxBuf) =
                  if isFinal then
                    protoAfter (checks p) (p.api 0 == .apply) i ((acc && eq) && !isZst) true none
                  else
                    protoAfter (checks p) (p.api 0 == .apply) i true (acc && eq) none) ∧
      (∀ i (hi0 : 0 < i) (hi : i < checks p) call hphase hop hfail,
        steps i hi0 hi = .alltoallv call hphase hop hfail →
        (∀ r, (prog r).op i = .alltoallv ∧
          (prog r).send i = call.send r ∧
          (prog r).sendCounts i = call.sendCounts r ∧
          (prog r).recvCounts i = call.recvCounts r) ∧
        ProtoMatched prog i) ∧
      (∀ (hmf : (mismatch p || failed p) = false) (ha : p.api 0 = .apply),
        callAt p (checks p) = values ∧
        (∀ r, (prog r).op (checks p) = .alltoallv ∧
          (prog r).send (checks p) = (applyValues hmf ha).send r ∧
          (prog r).sendCounts (checks p) = (applyValues hmf ha).sendCounts r ∧
          (prog r).recvCounts (checks p) = (applyValues hmf ha).recvCounts r) ∧
        ProtoMatched prog (checks p)) ∧
      (∀ x y, (protoSystem sem prog).Reachable x → (protoSystem sem prog).next x y →
        protoView p y = protoView p x ∨
        ∃ e, (e, protoView p y) ∈ successors p (protoView p x)) ∧
      (∀ x, (protoSystem sem prog).Reachable x → (∀ s, ∃ b, x s = .packing b) →
        ∀ r, x r = .packing false →
          let y := Function.update x r (.packing true)
          (protoSystem sem prog).next x y ∧
          (.pack r, protoView p y) ∈ successors p (protoView p x)) ∧
      (∀ x, (protoSystem sem prog).Reachable x → (∀ s, x s = .packing true) →
        let y : Fin n → ProtoLocal := fun _ => .applied
        (protoSystem sem prog).next x y ∧
        (.join, protoView p y) ∈ successors p (protoView p x)) := by
  obtain ⟨sent, hsentProp, h0, h0p, hgate, hmin, hmax, hallv, happv⟩ :=
    buildProtoRank_kernels sem p hdr paired hheader hpairedLen steps applyValues
  have hsent10 : ∀ s, (sent s).length = 10 := fun s => (hsentProp s).1
  have hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => ((hdr s).val[j.val]!).val) :=
    fun s => (hsentProp s).2
  let prog := buildProtoRank p sent steps applyValues
  have href := proto_refines sem p hs hdr paired sent hheader hpairedLen hsent10 hsentExp hkey
    steps hsteps applyValues
  have hinv_fn := fun {x} hr =>
    proto_inv_reachable sem p hs hdr paired sent hheader hpairedLen hsent10 hsentExp hkey steps
      hsteps applyValues (x := x) hr
  refine ⟨prog, ⟨sent, h0, h0p⟩, hgate, hmin, hmax, hallv, happv, fun x y hreach hstep => ?_,
    fun x _ hpack r hr => ?_, fun x hreach hallt => ?_⟩
  · rcases href.simulate x y hreach hstep with hnext | hstut
    · exact .inr hnext
    · exact .inl hstut.symm
  · refine ⟨.inr (.inr (.inl ⟨hpack, r, hr, rfl⟩)), ?_⟩
    set left := univ.filter fun s => x s = .packing false
    have hmem : r ∈ left := by simp [left, hr]
    have hne : left ≠ ∅ := Finset.nonempty_iff_ne_empty.mp ⟨r, hmem⟩
    have hvx : protoView p x = .packing left := by
      obtain ⟨b0, hb0⟩ := hpack 0; simp [protoView, hb0, left]
    have hvy : protoView p (Function.update x r (.packing true)) = .packing (left.erase r) := by
      have hb0 : ∃ b0, Function.update x r (.packing true) 0 = .packing b0 := by
        by_cases h0 : (0 : Fin n) = r
        · subst h0; exact ⟨true, Function.update_self _ _ _⟩
        · rw [Function.update_of_ne h0]; exact hpack 0
      obtain ⟨b0, hb0⟩ := hb0
      simp only [protoView, hb0]
      congr 1; ext s
      by_cases hsr : s = r
      · subst hsr; simp [left]
      · simp [left, hsr]
    rw [hvx, hvy]
    simp only [successors, hne, ↓reduceIte, List.mem_map, List.mem_filter,
      List.mem_finRange, true_and, decide_eq_true_eq]
    exact ⟨r, hmem, rfl⟩
  · have hinv := hinv_fn hreach
    have hmf_ha : (mismatch p || failed p) = false ∧ p.api 0 = .apply := by
      rcases hinv with ⟨_, _, hall⟩ | ⟨hmf, ha, _⟩ | ⟨_, _, happ⟩ | ⟨_, hstop⟩
      · obtain ⟨_, _, h | h, _⟩ := hall 0 <;> rw [hallt 0] at h <;> cases h
      · exact ⟨hmf, ha⟩
      · have h0 := happ 0; rw [hallt 0] at h0; cases h0
      · have h0 := hstop 0; rw [hallt 0] at h0; cases h0
    obtain ⟨hopv, hmatchv⟩ :=
      proto_matched_apply_values p sent steps applyValues hmf_ha.1 hmf_ha.2
    refine ⟨.inr (.inr (.inr ⟨hallt, hopv, hmatchv, fun _ => rfl⟩)), ?_⟩
    have hvx : protoView p x = .packing ∅ := by
      have hemp : (univ.filter fun s => x s = .packing false) = ∅ := by
        ext s; simp [hallt s]
      simp [protoView, hallt 0, hemp]
    have hvy : protoView p (fun _ => .applied) = .applied := rfl
    rw [hvx, hvy]
    simp [successors]

/-! ## 5. Concrete finite-list satisfiability witnesses -/

/-- Helper for finite-list `ProtoStep` construction on 2-rank runs. -/
private def wShapeSmall : WireShape :=
  { chunk := 2, layoutWords := 1, descriptorWords := 3, n := 1, m := 1 }

/-- **Witness 1 (Finding 2b — same-API `apply_views` header rejection):** two ranks both call
`apply_views` (`mixed = false`, `mismatch = false`), with two valid plans whose descriptor lengths
differ (`header[4] = 65` vs `70`). `scenario = true`, `checks = 1`, `afterChecks = .rejected`,
`finished .rejected = true`, and all three `Model` finals apply. -/
example (sem : MpiSemantics 2) :
    let p : Inputs 2 :=
      { api := fun _ => .apply
        fault := "header", bad := {0}, root := 0, nonempty := ∅, batches := 2,
        shape := wShapeSmall }
    scenario p = true ∧ mixed p = false ∧ mismatch p = false ∧
    checks p = 1 ∧ afterChecks p = .rejected ∧ finished p .rejected = true ∧
    ∃ (hdr paired : Fin 2 → Slice Std.U64)
      (_hheader : ∀ s, (hdr s).length = 5) (_hpairedLen : ∀ s, (paired s).length = 10)
      (_hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header")
      (steps : ∀ i, 0 < i → i < checks p → ProtoStep 2 p i),
      ProtoStepsPaired p steps ∧
      ∃ prog : Fin 2 → ProtoRank 2,
        (protoSystem sem prog).Refines (protocol p) (protoView p) := by
  intro p
  have hs : scenario p = true := by decide +kernel
  have hmix : mixed p = false := by decide +kernel
  have hmism : mismatch p = false := by decide +kernel
  have hchk : checks p = 1 := by decide +kernel
  have haft : afterChecks p = .rejected := by decide +kernel
  have hfin : finished p .rejected = true := by decide +kernel
  let h0 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3602#u64, 3#u64, 2#u64, 65#u64]).to_slice
  let h1 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3602#u64, 3#u64, 2#u64, 70#u64]).to_slice
  let z10 : Slice Std.U64 :=
    (Array.make 10#usize [0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64]).to_slice
  let hdr : Fin 2 → Slice Std.U64 := fun r => if r = 0 then h0 else h1
  let paired : Fin 2 → Slice Std.U64 := fun _ => z10
  have hh : ∀ s, (hdr s).length = 5 := fun s => by fin_cases s <;> rfl
  have hp10 : ∀ s, (paired s).length = 10 := fun _ => rfl
  have hkey : (∀ r s, (hdr r).val = (hdr s).val) ↔ mismatch p = false ∧ p.fault ≠ "header" := by
    constructor
    · intro h; have := h 0 1; simp [hdr, h0, h1] at this
    · rintro ⟨_, hf⟩; exact absurd rfl hf
  let steps : ∀ i, 0 < i → i < checks p → ProtoStep 2 p i := fun i hi0 hi => by omega
  have hsp : ProtoStepsPaired p steps := ⟨fun i hi0 hi => by omega, fun i hi0 hi => by omega,
    fun i hi0 hi => by omega⟩
  let noApplyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall 2 :=
    fun hmf _ => absurd hmf (by decide +kernel)
  obtain ⟨prog, -, -, -, -, -, -, href, -⟩ :=
    protocol_final sem p hs hdr paired hh hp10 hkey steps hsp noApplyValues
  exact ⟨hs, hmix, hmism, hchk, haft, hfin, hdr, paired, hh, hp10, hkey, steps, hsp, prog, href⟩

/-- **Witness 2 (Multi-chunk `apply_views` reaching `.packing` -> `.applied` with uneven
`Plan.values` `Alltoallv` payload lengths `[8, 3]`):** two ranks agree across all 6 wire steps
(`header`, 2-word `chunk` MIN/MAX, 1-word `tail` MIN/MAX, `views` gate), enter `.packing`, step
through per-rank `pack_payload`, and complete the `ProtoMatched` `Plan.values` `Alltoallv` join
with uneven per-rank send totals (`8` on rank 0, `3` on rank 1) to `.applied`. -/
example (sem : MpiSemantics 2) :
    let p : Inputs 2 :=
      { api := fun _ => .apply
        fault := "none", bad := ∅, root := 0, nonempty := ∅, batches := 2,
        shape := wShapeSmall }
    scenario p = true ∧ checks p = 6 ∧ afterChecks p = .packing Finset.univ ∧
    ∃ prog : Fin 2 → ProtoRank 2,
      ((prog 0).send 6).length = 8 ∧ ((prog 1).send 6).length = 3 ∧
      ProtoMatched prog 6 ∧
      (protoSystem sem prog).Refines (protocol p) (protoView p) ∧
      (protoSystem sem prog).Reachable (fun _ => .packing false) ∧
      (protoSystem sem prog).Reachable (fun _ => .applied) := by
  intro p
  have hs : scenario p = true := by decide +kernel
  have hchk : checks p = 6 := by decide +kernel
  have haft : afterChecks p = .packing Finset.univ := by decide +kernel
  let h0 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3602#u64, 1#u64, 1#u64, 3#u64]).to_slice
  let z10 : Slice Std.U64 :=
    (Array.make 10#usize [0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64]).to_slice
  let desc : Slice Std.U64 := (Array.make 3#usize [10#u64, 20#u64, 30#u64]).to_slice
  have hh : ∀ _ : Fin 2, h0.length = 5 := fun _ => rfl
  have hp10 : ∀ _ : Fin 2, z10.length = 10 := fun _ => rfl
  have hkey : (∀ _ _ : Fin 2, h0.val = h0.val) ↔ mismatch p = false ∧ p.fault ≠ "header" := by
    simp [p, mismatch, key]
  have hag : agreeWords (R := (univ : Finset (Fin 2))) univ_nonempty (2#usize : Std.Usize).val
      (fun _ (j : Fin (3#usize : Std.Usize).val) => (desc.val[j.val]!).val) := by
    rw [agreeWords_iff_all_eq univ_nonempty (2#usize : Std.Usize).val (by decide)]
    intro _ _ _ _ _; rfl
  let s1 : ProtoStep 2 p 1 :=
    .wordMin 3#usize 2#usize 0#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      (by decide +kernel) (by decide +kernel)
  let s2 : ProtoStep 2 p 2 :=
    .wordMax 3#usize 2#usize 0#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      false (by decide) false (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s3 : ProtoStep 2 p 3 :=
    .wordMin 3#usize 2#usize 1#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      (by decide +kernel) (by decide +kernel)
  let s4 : ProtoStep 2 p 4 :=
    .wordMax 3#usize 2#usize 1#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      true (by decide) false (by decide +kernel) (by decide +kernel)
      (by simpa [show failsAt p 4 = false by decide +kernel] using hag)
  let s5 : ProtoStep 2 p 5 :=
    .gate (fun _ => true) (by decide +kernel) (by intro r; simp [show failsAt p 5 = false by decide +kernel])
  let steps : ∀ i, 0 < i → i < checks p → ProtoStep 2 p i := fun i hi0 hi =>
    match i, hi0, hi with
    | 1, _, _ => s1
    | 2, _, _ => s2
    | 3, _, _ => s3
    | 4, _, _ => s4
    | 5, _, _ => s5
    | i + 6, _, hi => by omega
  have hsp : ProtoStepsPaired p steps := by
    refine ⟨?_, ?_, ?_⟩
    · intro i hi0 hi
      have : i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by omega
      rcases this with rfl | rfl | rfl | rfl | rfl <;> intro len cs cIdx hcs hidx words hlen hc hnf h
      · cases h; exact ⟨by omega, false, by decide, false, by decide +kernel, by decide +kernel, by decide +kernel, rfl⟩
      · cases h
      · cases h; exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 4 = false by decide +kernel] using hag, rfl⟩
      · cases h
      · cases h
    · intro i hi0 hi
      have : i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by omega
      rcases this with rfl | rfl | rfl | rfl | rfl <;>
        intro len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha h
      · cases h
      · cases h
        exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩,
          fun _ => ⟨by omega, 1#usize, rfl, by decide, by decide +kernel, by decide +kernel, rfl⟩⟩
      · cases h
      · cases h
        exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · cases h
    · intro i hi0 hi
      have : i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by omega
      rcases this with rfl | rfl | rfl | rfl | rfl <;>
        intro len cs cIdx hcs hidx words hlen hc hnf h hpos
      · cases h; exact absurd hpos (by decide)
      · cases h
      · cases h
        exact ⟨by omega, 0#usize, rfl, by decide, by decide, false, by decide +kernel,
          by decide +kernel, by decide +kernel, rfl⟩
      · cases h
      · cases h
  let valuesCall : AlltoallvCall 2 :=
    { send := fun r => if r = 0 then List.replicate 8 1 else List.replicate 3 2
      sendCounts := fun r q =>
        if r = 0 then (if q = 0 then 3 else 5) else (if q = 0 then 1 else 2)
      recvCounts := fun r q =>
        if q = 0 then (if r = 0 then 3 else 5) else (if r = 0 then 1 else 2)
      hsendLen := fun r => by fin_cases r <;> decide
      hmatch := fun r q => by fin_cases r <;> fin_cases q <;> rfl }
  let applyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall 2 :=
    fun _ _ => valuesCall
  obtain ⟨sent, hsentProp, -, -, -, -, -, -, happv⟩ :=
    buildProtoRank_kernels sem p (fun _ => h0) (fun _ => z10) hh hp10 steps applyValues
  have hsent10 : ∀ s, (sent s).length = 10 := fun s => (hsentProp s).1
  have hsentExp : ∀ s, wire (sent s) = expanded (fun j : Fin 5 => (h0.val[j.val]!).val) :=
    fun s => (hsentProp s).2
  let prog := buildProtoRank p sent steps applyValues
  have href : (protoSystem sem prog).Refines (protocol p) (protoView p) :=
    proto_refines sem p hs (fun _ => h0) (fun _ => z10) sent hh hp10 hsent10 hsentExp hkey steps
      hsp applyValues
  have hterm_sys :=
    proto_terminates sem p hs (fun _ => h0) (fun _ => z10) sent hh hp10 hsent10 hsentExp hkey steps
      hsp applyValues
  have hinv_fn := fun {x} hr =>
    proto_inv_reachable sem p hs (fun _ => h0) (fun _ => z10) sent hh hp10 hsent10 hsentExp hkey
      steps hsp applyValues (x := x) hr
  have hreach_pack : (protoSystem sem prog).Reachable (fun _ => .packing false) := by
    classical
    let hsys := protoSystem sem prog
    let nextOf (s : Fin 2 → ProtoLocal) : Fin 2 → ProtoLocal :=
      if h : hsys.Enabled s then Classical.choose h else s
    let tr : ℕ → Fin 2 → ProtoLocal :=
      Nat.rec (motive := fun _ => Fin 2 → ProtoLocal) (fun _ => .ready 0 true none)
        (fun _ s => nextOf s)
    have htr : hsys.Trace tr := by
      refine ⟨fun _ => rfl, fun k => ?_⟩
      change hsys.Allowed (tr k) (nextOf (tr k))
      dsimp only [nextOf]
      split_ifs with h
      · exact .inl (Classical.choose_spec h).1
      · exact .inr rfl
    have hfair_tr : hsys.Fair tr := by
      intro k
      refine ⟨k, le_rfl, ?_⟩
      by_cases h : hsys.Enabled (tr k)
      · right
        change hsys.Moves (tr k) (nextOf (tr k))
        simpa [nextOf, h] using Classical.choose_spec h
      · exact .inl h
    obtain ⟨t, htDone⟩ := hsys.eventually_done hterm_sys htr hfair_tr
    have h0_nd : ¬ ProtoAgreementDone (tr 0) := fun h => by have := h 0; exact this
    have ht_d : ProtoAgreementDone (tr t) := fun r => by
      have := htDone t le_rfl r; cases htr_r : tr t r <;> simp [htr_r] at this ⊢
    have hex : ∃ k, ProtoAgreementDone (tr k) := ⟨t, ht_d⟩
    let t0 := Nat.find hex
    have ht0_d : ProtoAgreementDone (tr t0) := Nat.find_spec hex
    have ht0_r : hsys.Reachable (tr t0) := hsys.reachable_at htr t0
    have h0_pos : 0 < t0 := Nat.pos_of_ne_zero fun h => by rw [h] at ht0_d; exact h0_nd ht0_d
    have hprev_nd : ¬ ProtoAgreementDone (tr (t0 - 1)) := Nat.find_min hex (by omega)
    have hstep := (htr.2 (t0 - 1)).resolve_right fun heq => by
      rw [show t0 - 1 + 1 = t0 by omega] at heq; exact hprev_nd (heq ▸ ht0_d)
    rw [show t0 - 1 + 1 = t0 by omega] at hstep
    have h_eq_pack : tr t0 = fun _ => .packing false := by
      have hinv0 := hinv_fn ht0_r
      have hstep_m := href.simulate _ _ (hsys.reachable_at htr (t0 - 1)) hstep
      rcases hstep with ⟨r, j, acc, pm, hr, heq⟩ | ⟨j, hw, -, _⟩ | ⟨hp, -⟩ | ⟨hp, -⟩
      · exfalso; have := ht0_d r; rw [heq, Function.update_self] at this; exact this
      · rcases hinv0 with ⟨_, _, hall⟩ | ⟨_, _, hpack⟩ | ⟨_, _, happ⟩ | ⟨hcond, _⟩
        · exfalso; obtain ⟨_, _, h | h, _⟩ := hall 0 <;> (have := ht0_d 0; rw [h] at this; exact this)
        · obtain ⟨_, _, hw0⟩ := hw 0
          have hv1 : protoView p (tr (t0 - 1)) = .check j := by simp [protoView, hw0]
          rw [hv1] at hstep_m
          obtain ⟨b0, hb0⟩ := hpack 0
          have hv2 : protoView p (tr t0) = .packing Finset.univ := by
            rcases hstep_m with ⟨e, hmem⟩ | heq
            · simp only [successors, List.mem_singleton, Prod.mk.injEq] at hmem
              obtain ⟨-, hmem⟩ := hmem
              split at hmem
              · simp [protoView, hb0] at hmem
              · rw [hmem, haft]
            · simp [protoView, hb0] at heq
          simp only [protoView, hb0, Stage.packing.injEq] at hv2
          funext r
          have hmem : r ∈ univ.filter (fun s => tr t0 s = .packing false) := by
            rw [hv2]; exact mem_univ r
          simpa using hmem
        · exfalso
          obtain ⟨_, _, hw0⟩ := hw 0
          have hv1 : protoView p (tr (t0 - 1)) = .check j := by simp [protoView, hw0]
          rw [hv1] at hstep_m
          rcases hstep_m with ⟨e, hmem⟩ | heq
          · simp only [successors, List.mem_singleton, Prod.mk.injEq] at hmem
            obtain ⟨-, hmem⟩ := hmem
            split at hmem
            · simp [protoView, happ 0] at hmem
            · simp [protoView, happ 0, haft] at hmem
          · simp [protoView, happ 0] at heq
        · exfalso
          have hmff : (mismatch p || failed p) = false := by decide +kernel
          rcases hcond with h | h
          · rw [hmff] at h; cases h
          · exact h rfl
      · exfalso; exact hprev_nd fun r => by obtain ⟨_, hr⟩ := hp r; simp [hr]
      · exfalso; exact hprev_nd fun r => by simp [hp r]
    exact h_eq_pack ▸ ht0_r
  have hreach_p1 : (protoSystem sem prog).Reachable
      (Function.update (fun _ : Fin 2 => ProtoLocal.packing false) 0 (.packing true)) :=
    (protoSystem sem prog).advance hreach_pack
      (.inr (.inr (.inl ⟨fun _ => ⟨false, rfl⟩, 0, rfl, rfl⟩)))
  have hreach_p2 : (protoSystem sem prog).Reachable (fun _ => .packing true) := by
    have hstep2 : (protoSystem sem prog).next
        (Function.update (fun _ : Fin 2 => ProtoLocal.packing false) 0 (.packing true))
        (Function.update
          (Function.update (fun _ : Fin 2 => ProtoLocal.packing false) 0 (.packing true))
          1 (.packing true)) :=
      .inr (.inr (.inl ⟨fun s => by fin_cases s <;> simp, 1, by simp, rfl⟩))
    have heq : Function.update
        (Function.update (fun _ : Fin 2 => ProtoLocal.packing false) 0 (.packing true))
        1 (.packing true) = fun _ => .packing true := by
      funext s; fin_cases s <;> simp
    exact heq ▸ (protoSystem sem prog).advance hreach_p1 hstep2
  have hmf : (mismatch p || failed p) = false := by decide +kernel
  obtain ⟨hopv, hmatchv⟩ := proto_matched_apply_values p sent steps applyValues hmf rfl
  have hreach_app : (protoSystem sem prog).Reachable (fun _ => .applied) :=
    (protoSystem sem prog).advance hreach_p2
      (.inr (.inr (.inr ⟨fun _ => rfl, hopv, hmatchv, fun _ => rfl⟩)))
  have hbind6 := happv hmf rfl
  have hlen0 : ((prog 0).send 6).length = 8 := by
    have h0' : (prog 0).send 6 = valuesCall.send 0 := hchk ▸ (hbind6.2.1 0).2.1
    rw [h0']; decide
  have hlen1 : ((prog 1).send 6).length = 3 := by
    have h1' : (prog 1).send 6 = valuesCall.send 1 := hchk ▸ (hbind6.2.1 1).2.1
    rw [h1']; decide
  have hm6 : ProtoMatched prog 6 := hchk ▸ hbind6.2.2
  exact ⟨hs, hchk, haft, prog, hlen0, hlen1, hm6, href, hreach_pack, hreach_app⟩

/-- **Witness 3 (Multi-chunk `apply_views` chunk-0 mismatch without short-circuiting):** rank 0
differs in word 0 (`11` vs `10`) while chunk 1 (`tail`, word 2 = `30`) agrees on both ranks.
Both chunks execute (`checks p = 5`, stopping at `tail` MAX) and `afterChecks p = .rejected`. -/
example (sem : MpiSemantics 2) :
    let p : Inputs 2 :=
      { api := fun _ => .apply
        fault := "chunk", bad := {0}, root := 0, nonempty := ∅, batches := 2,
        shape := wShapeSmall }
    scenario p = true ∧ checks p = 5 ∧ afterChecks p = .rejected ∧
    ∃ prog : Fin 2 → ProtoRank 2,
      (protoSystem sem prog).Refines (protocol p) (protoView p) := by
  intro p
  have hs : scenario p = true := by decide +kernel
  have hchk : checks p = 5 := by decide +kernel
  have haft : afterChecks p = .rejected := by decide +kernel
  let h0 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3602#u64, 1#u64, 1#u64, 3#u64]).to_slice
  let z10 : Slice Std.U64 :=
    (Array.make 10#usize [0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64]).to_slice
  let d0 : Slice Std.U64 := (Array.make 3#usize [11#u64, 20#u64, 30#u64]).to_slice
  let d1 : Slice Std.U64 := (Array.make 3#usize [10#u64, 20#u64, 30#u64]).to_slice
  let desc : Fin 2 → Slice Std.U64 := fun r => if r = 0 then d0 else d1
  have hkey : (∀ _ _ : Fin 2, h0.val = h0.val) ↔ mismatch p = false ∧ p.fault ≠ "header" := by
    simp [p, mismatch, key]
  have hdisag : ¬ agreeWords (R := (univ : Finset (Fin 2))) univ_nonempty (2#usize : Std.Usize).val
      (fun s (j : Fin (3#usize : Std.Usize).val) => ((desc s).val[j.val]!).val) := by
    rw [agreeWords_iff_all_eq univ_nonempty (2#usize : Std.Usize).val (by decide)]
    intro h
    have h01 := h 0 (mem_univ 0) 1 (mem_univ 1) ⟨0, by decide⟩
    simp [desc, d0, d1] at h01
  let s1 : ProtoStep 2 p 1 :=
    .wordMin 3#usize 2#usize 0#usize (by decide) (by decide) desc (fun s => by fin_cases s <;> rfl)
      (by decide +kernel) (by decide +kernel)
  let s2 : ProtoStep 2 p 2 :=
    .wordMax 3#usize 2#usize 0#usize (by decide) (by decide) desc (fun s => by fin_cases s <;> rfl)
      false (by decide) false (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s3 : ProtoStep 2 p 3 :=
    .wordMin 3#usize 2#usize 1#usize (by decide) (by decide) desc (fun s => by fin_cases s <;> rfl)
      (by decide +kernel) (by decide +kernel)
  let s4 : ProtoStep 2 p 4 :=
    .wordMax 3#usize 2#usize 1#usize (by decide) (by decide) desc (fun s => by fin_cases s <;> rfl)
      true (by decide) false (by decide +kernel) (by decide +kernel)
      (by simp only [show failsAt p 4 = true by decide +kernel, Bool.true_eq_false, iff_false]; exact hdisag)
  let steps : ∀ i, 0 < i → i < checks p → ProtoStep 2 p i := fun i hi0 hi =>
    match i, hi0, hi with
    | 1, _, _ => s1
    | 2, _, _ => s2
    | 3, _, _ => s3
    | 4, _, _ => s4
    | i + 5, _, hi => by omega
  have hsp : ProtoStepsPaired p steps := by
    refine ⟨?_, ?_, ?_⟩
    · intro i hi0 hi
      have : i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 := by omega
      rcases this with rfl | rfl | rfl | rfl <;> intro len cs cIdx hcs hidx words hlen hc hnf h
      · cases h; exact ⟨by omega, false, by decide, false, by decide +kernel, by decide +kernel, by decide +kernel, rfl⟩
      · cases h
      · cases h; exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simp only [show failsAt p 4 = true by decide +kernel, Bool.true_eq_false, iff_false]; exact hdisag, rfl⟩
      · cases h
    · intro i hi0 hi
      have : i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 := by omega
      rcases this with rfl | rfl | rfl | rfl <;>
        intro len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha h
      · cases h
      · cases h
        exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩,
          fun _ => ⟨by omega, 1#usize, rfl, by decide, by decide +kernel, by decide +kernel, rfl⟩⟩
      · cases h
      · cases h
        exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
    · intro i hi0 hi
      have : i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 := by omega
      rcases this with rfl | rfl | rfl | rfl <;>
        intro len cs cIdx hcs hidx words hlen hc hnf h hpos
      · cases h; exact absurd hpos (by decide)
      · cases h
      · cases h
        exact ⟨by omega, 0#usize, rfl, by decide, by decide, false, by decide +kernel,
          by decide +kernel, by decide +kernel, rfl⟩
      · cases h
  let noApplyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall 2 :=
    fun hmf _ => absurd hmf (by decide +kernel)
  obtain ⟨prog, -, -, -, -, -, -, href, -⟩ :=
    protocol_final sem p hs (fun _ => h0) (fun _ => z10) (fun _ => rfl) (fun _ => rfl) hkey steps
      hsp noApplyValues
  exact ⟨hs, hchk, haft, prog, href⟩

/-- **Witness 4 (Finding 2a — uniform ZST `prepare` failing locally after descriptor agreement):**
two ranks call `prepare` with a zero-sized type (`fault = "zst"`, `bad = Finset.univ`) and
**identical** 3-word descriptors `[10, 20, 30]`. Every preflight gate and every descriptor chunk
(`chunk` + `tail`) agrees, and the local `isZst` check after `tail` MAX rejects at step 22
(`checks p = 23`, `afterChecks p = .rejected`). -/
example (sem : MpiSemantics 2) :
    let p : Inputs 2 :=
      { api := fun _ => .prepare
        fault := "zst", bad := Finset.univ, root := 0, nonempty := ∅, batches := 2,
        shape := wShapeSmall }
    scenario p = true ∧ checks p = 23 ∧ afterChecks p = .rejected ∧
    ∃ prog : Fin 2 → ProtoRank 2,
      (protoSystem sem prog).Refines (protocol p) (protoView p) := by
  intro p
  have hs : scenario p = true := by decide +kernel
  have hchk : checks p = 23 := by decide +kernel
  have haft : afterChecks p = .rejected := by decide +kernel
  let h0 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3601#u64, 1#u64, 1#u64, 0#u64]).to_slice
  let z10 : Slice Std.U64 :=
    (Array.make 10#usize [0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64]).to_slice
  let w1 : Slice Std.U64 := (Array.make 1#usize [1#u64]).to_slice
  let desc : Slice Std.U64 := (Array.make 3#usize [10#u64, 20#u64, 30#u64]).to_slice
  have hkey : (∀ _ _ : Fin 2, h0.val = h0.val) ↔ mismatch p = false ∧ p.fault ≠ "header" := by
    simp [p, mismatch, key]
  have hag1 : ∀ cs, 0 < cs → agreeWords (R := (univ : Finset (Fin 2))) univ_nonempty cs
      (fun _ (j : Fin (1#usize : Std.Usize).val) => (w1.val[j.val]!).val) := fun cs hcs => by
    rw [agreeWords_iff_all_eq univ_nonempty cs hcs]; intro _ _ _ _ _; rfl
  have hag3 : agreeWords (R := (univ : Finset (Fin 2))) univ_nonempty (2#usize : Std.Usize).val
      (fun _ (j : Fin (3#usize : Std.Usize).val) => (desc.val[j.val]!).val) := by
    rw [agreeWords_iff_all_eq univ_nonempty (2#usize : Std.Usize).val (by decide)]
    intro _ _ _ _ _; rfl
  let gStep (i : ℕ)
      (hc : callAt p i = PencilSpec.Algorithm.Array.CollectiveProtocol.Plan.gate (callAt p i).phase)
      (hf : failsAt p i = false) : ProtoStep 2 p i :=
    .gate (fun _ => true) hc (fun _ => by simp [hf])
  let pairMin1 (i : ℕ) (cs : Std.Usize) (hcs : 0 < cs.val) (hidx : 0 < chunkCount cs.val 1)
      (hc : (callAt p i).wire.kind = "Allreduce" ∧ (callAt p i).wire.op = "MIN" ∧
        ((callAt p i).wire.dtype = "u64" ∨ (callAt p i).wire.dtype = "u32") ∧
        (callAt p i).wire.count = some (min cs.val (1 - 0 * cs.val)))
      (hf : failsAt p i = false) : ProtoStep 2 p i :=
    .wordMin 1#usize cs 0#usize hcs hidx (fun _ => w1) (fun _ => rfl) hc hf
  let pairMax1 (i : ℕ) (cs : Std.Usize) (hcs : 0 < cs.val) (hidx : 0 < chunkCount cs.val 1)
      (hfin : true = decide (0 + 1 = chunkCount cs.val 1))
      (hz : false = decide (p.api 0 = .prepare ∧ (callAt p i).phase = "tail" ∧ p.fault = "zst"))
      (hc : (callAt p i).wire.kind = "Allreduce" ∧ (callAt p i).wire.op = "MAX" ∧
        ((callAt p i).wire.dtype = "u64" ∨ (callAt p i).wire.dtype = "u32") ∧
        (callAt p i).wire.count = some (min cs.val (1 - 0 * cs.val)))
      (hf : failsAt p i = false) : ProtoStep 2 p i :=
    .wordMax 1#usize cs 0#usize hcs hidx (fun _ => w1) (fun _ => rfl) true hfin false hz hc
      (by simpa [hf] using hag1 cs.val hcs)
  let s1 := pairMin1 1 2#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s2 := pairMax1 2 2#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s3 := gStep 3 (by decide +kernel) (by decide +kernel)
  let s4 := gStep 4 (by decide +kernel) (by decide +kernel)
  let s5 := gStep 5 (by decide +kernel) (by decide +kernel)
  let s6 := gStep 6 (by decide +kernel) (by decide +kernel)
  let s7 := pairMin1 7 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s8 := pairMax1 8 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s9 := pairMin1 9 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s10 := pairMax1 10 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s11 := gStep 11 (by decide +kernel) (by decide +kernel)
  let s12 := pairMin1 12 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s13 := pairMax1 13 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s14 := gStep 14 (by decide +kernel) (by decide +kernel)
  let s15 := gStep 15 (by decide +kernel) (by decide +kernel)
  let s16 := pairMin1 16 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s17 := pairMax1 17 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s18 := gStep 18 (by decide +kernel) (by decide +kernel)
  let s19 : ProtoStep 2 p 19 :=
    .wordMin 3#usize 2#usize 0#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      (by decide +kernel) (by decide +kernel)
  let s20 : ProtoStep 2 p 20 :=
    .wordMax 3#usize 2#usize 0#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      false (by decide) false (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s21 : ProtoStep 2 p 21 :=
    .wordMin 3#usize 2#usize 1#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      (by decide +kernel) (by decide +kernel)
  let s22 : ProtoStep 2 p 22 :=
    .wordMax 3#usize 2#usize 1#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      true (by decide) true (by decide +kernel) (by decide +kernel)
      (by exact ⟨hag3, by decide +kernel⟩)
  let steps : ∀ i, 0 < i → i < checks p → ProtoStep 2 p i := fun i hi0 hi =>
    match i, hi0, hi with
    | 1, _, _ => s1 | 2, _, _ => s2 | 3, _, _ => s3 | 4, _, _ => s4 | 5, _, _ => s5
    | 6, _, _ => s6 | 7, _, _ => s7 | 8, _, _ => s8 | 9, _, _ => s9 | 10, _, _ => s10
    | 11, _, _ => s11 | 12, _, _ => s12 | 13, _, _ => s13 | 14, _, _ => s14 | 15, _, _ => s15
    | 16, _, _ => s16 | 17, _, _ => s17 | 18, _, _ => s18 | 19, _, _ => s19 | 20, _, _ => s20
    | 21, _, _ => s21 | 22, _, _ => s22 | i + 23, _, hi => by omega
  have hsp : ProtoStepsPaired p steps := by
    refine ⟨?_, ?_, ?_⟩
    · intro i hi0 hi
      have : i < 23 := hchk ▸ hi
      interval_cases i <;> intro len cs cIdx hcs hidx words hlen hc hnf h <;> cases h
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 2 = false by decide +kernel] using hag1 2 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 8 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 10 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 13 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 17 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, false, by decide, false, by decide +kernel, by decide +kernel,
          by decide +kernel, rfl⟩
      · exact ⟨by omega, true, by decide, true, by decide +kernel, by decide +kernel,
          ⟨hag3, by decide +kernel⟩, rfl⟩
    · intro i hi0 hi
      have : i < 23 := hchk ▸ hi
      interval_cases i <;> intro len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha h <;> cases h
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩,
          fun _ => ⟨by omega, 1#usize, rfl, by decide, by decide +kernel, by decide +kernel, rfl⟩⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
    · intro i hi0 hi
      have : i < 23 := hchk ▸ hi
      interval_cases i <;> intro len cs cIdx hcs hidx words hlen hc hnf h hpos <;> cases h
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact ⟨by omega, 0#usize, rfl, by decide, by decide, false, by decide +kernel,
          by decide +kernel, by decide +kernel, rfl⟩
  let noApplyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall 2 :=
    fun _ ha => by cases ha
  obtain ⟨prog, -, -, -, -, -, -, href, -⟩ :=
    protocol_final sem p hs (fun _ => h0) (fun _ => z10) (fun _ => rfl) (fun _ => rfl) hkey steps
      hsp noApplyValues
  exact ⟨hs, hchk, haft, prog, href⟩

/-- **Witness 5 (4-rank uneven `prepare` with heterogeneous `Alltoallv` request-index counts):**
four ranks run a successful `SpatialRemapPlan::prepare` (`checks p = 33`, `afterChecks p = .prepared`)
whose request-index `Alltoallv` at step 28 uses the exact non-uniform per-peer count matrix from
the four-rank MPI routing test: ranks 0–1 send `[8, 4, 12, 6]` (total 30) and ranks 2–3 send
`[4, 12, 6, 18]` (total 40), with transposed receive counts `[8, 8, 4, 4]`, `[4, 4, 12, 12]`,
`[12, 12, 6, 6]`, `[6, 6, 18, 18]`. Instantiates all three `Model` finals (`protocol_final`,
`afterChecks_final`, `successors_final`). -/
example (sem : MpiSemantics 4) :
    let p : Inputs 4 :=
      { api := fun _ => .prepare
        fault := "none", bad := ∅, root := 0, nonempty := ∅, batches := 2,
        shape := wShapeSmall }
    scenario p = true ∧ checks p = 33 ∧ afterChecks p = .prepared ∧
    (∃ prog : Fin 4 → ProtoRank 4,
      ((prog 0).send 28).length = 30 ∧ ((prog 1).send 28).length = 30 ∧
      ((prog 2).send 28).length = 40 ∧ ((prog 3).send 28).length = 40 ∧
      ProtoMatched prog 28 ∧
      (protoSystem sem prog).Refines (protocol p) (protoView p)) ∧
    (∃ prog : Fin 4 → ProtoRank 4,
      ((prog 0).send 28).length = 30 ∧ ((prog 1).send 28).length = 30 ∧
      ((prog 2).send 28).length = 40 ∧ ((prog 3).send 28).length = 40 ∧
      ProtoMatched prog 28 ∧
      ∀ x, (protoSystem sem prog).Reachable x →
        ((∀ r, x r = .packing false) ∨ (∀ r, ∃ b, x r = .stopped b)) →
        protoView p x = .prepared) ∧
    (∃ prog : Fin 4 → ProtoRank 4,
      ((prog 0).send 28).length = 30 ∧ ((prog 1).send 28).length = 30 ∧
      ((prog 2).send 28).length = 40 ∧ ((prog 3).send 28).length = 40 ∧
      ProtoMatched prog 28 ∧
      ∀ x y, (protoSystem sem prog).Reachable x → (protoSystem sem prog).next x y →
        protoView p y = protoView p x ∨
        ∃ e, (e, protoView p y) ∈ successors p (protoView p x)) := by
  intro p
  have hs : scenario p = true := by decide +kernel
  have hchk : checks p = 33 := by decide +kernel
  have haft : afterChecks p = .prepared := by decide +kernel
  let h0 : Slice Std.U64 := (Array.make 5#usize [2#u64, 0x3601#u64, 1#u64, 1#u64, 0#u64]).to_slice
  let z10 : Slice Std.U64 :=
    (Array.make 10#usize [0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64]).to_slice
  let w1 : Slice Std.U64 := (Array.make 1#usize [1#u64]).to_slice
  let desc : Slice Std.U64 := (Array.make 3#usize [10#u64, 20#u64, 30#u64]).to_slice
  have hkey : (∀ _ _ : Fin 4, h0.val = h0.val) ↔ mismatch p = false ∧ p.fault ≠ "header" := by
    simp [p, mismatch, key]
  have hag1 : ∀ cs, 0 < cs → agreeWords (R := (univ : Finset (Fin 4))) univ_nonempty cs
      (fun _ (j : Fin (1#usize : Std.Usize).val) => (w1.val[j.val]!).val) := fun cs hcs => by
    rw [agreeWords_iff_all_eq univ_nonempty cs hcs]; intro _ _ _ _ _; rfl
  have hag3 : agreeWords (R := (univ : Finset (Fin 4))) univ_nonempty (2#usize : Std.Usize).val
      (fun _ (j : Fin (3#usize : Std.Usize).val) => (desc.val[j.val]!).val) := by
    rw [agreeWords_iff_all_eq univ_nonempty (2#usize : Std.Usize).val (by decide)]
    intro _ _ _ _ _; rfl
  let gStep (i : ℕ)
      (hc : callAt p i = PencilSpec.Algorithm.Array.CollectiveProtocol.Plan.gate (callAt p i).phase)
      (hf : failsAt p i = false) : ProtoStep 4 p i :=
    .gate (fun _ => true) hc (fun _ => by simp [hf])
  let pairMin1 (i : ℕ) (cs : Std.Usize) (hcs : 0 < cs.val) (hidx : 0 < chunkCount cs.val 1)
      (hc : (callAt p i).wire.kind = "Allreduce" ∧ (callAt p i).wire.op = "MIN" ∧
        ((callAt p i).wire.dtype = "u64" ∨ (callAt p i).wire.dtype = "u32") ∧
        (callAt p i).wire.count = some (min cs.val (1 - 0 * cs.val)))
      (hf : failsAt p i = false) : ProtoStep 4 p i :=
    .wordMin 1#usize cs 0#usize hcs hidx (fun _ => w1) (fun _ => rfl) hc hf
  let pairMax1 (i : ℕ) (cs : Std.Usize) (hcs : 0 < cs.val) (hidx : 0 < chunkCount cs.val 1)
      (hfin : true = decide (0 + 1 = chunkCount cs.val 1))
      (hz : false = decide (p.api 0 = .prepare ∧ (callAt p i).phase = "tail" ∧ p.fault = "zst"))
      (hc : (callAt p i).wire.kind = "Allreduce" ∧ (callAt p i).wire.op = "MAX" ∧
        ((callAt p i).wire.dtype = "u64" ∨ (callAt p i).wire.dtype = "u32") ∧
        (callAt p i).wire.count = some (min cs.val (1 - 0 * cs.val)))
      (hf : failsAt p i = false) : ProtoStep 4 p i :=
    .wordMax 1#usize cs 0#usize hcs hidx (fun _ => w1) (fun _ => rfl) true hfin false hz hc
      (by simpa [hf] using hag1 cs.val hcs)
  let countsMat (r q : Fin 4) : ℕ :=
    if r.val < 2 then
      match q.val with | 0 => 8 | 1 => 4 | 2 => 12 | _ => 6
    else
      match q.val with | 0 => 4 | 1 => 12 | 2 => 6 | _ => 18
  let indicesCall : AlltoallvCall 4 :=
    { send := fun r => List.replicate (if r.val < 2 then 30 else 40) (r.val : ℤ)
      sendCounts := countsMat
      recvCounts := fun r q => countsMat q r
      hsendLen := fun r => by fin_cases r <;> decide
      hmatch := fun _ _ => rfl }
  let s1 := pairMin1 1 2#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s2 := pairMax1 2 2#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s3 := gStep 3 (by decide +kernel) (by decide +kernel)
  let s4 := gStep 4 (by decide +kernel) (by decide +kernel)
  let s5 := gStep 5 (by decide +kernel) (by decide +kernel)
  let s6 := gStep 6 (by decide +kernel) (by decide +kernel)
  let s7 := pairMin1 7 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s8 := pairMax1 8 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s9 := pairMin1 9 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s10 := pairMax1 10 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s11 := gStep 11 (by decide +kernel) (by decide +kernel)
  let s12 := pairMin1 12 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s13 := pairMax1 13 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s14 := gStep 14 (by decide +kernel) (by decide +kernel)
  let s15 := gStep 15 (by decide +kernel) (by decide +kernel)
  let s16 := pairMin1 16 1#usize (by decide) (by decide) (by decide +kernel) (by decide +kernel)
  let s17 := pairMax1 17 1#usize (by decide) (by decide) (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s18 := gStep 18 (by decide +kernel) (by decide +kernel)
  let s19 : ProtoStep 4 p 19 :=
    .wordMin 3#usize 2#usize 0#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      (by decide +kernel) (by decide +kernel)
  let s20 : ProtoStep 4 p 20 :=
    .wordMax 3#usize 2#usize 0#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      false (by decide) false (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s21 : ProtoStep 4 p 21 :=
    .wordMin 3#usize 2#usize 1#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      (by decide +kernel) (by decide +kernel)
  let s22 : ProtoStep 4 p 22 :=
    .wordMax 3#usize 2#usize 1#usize (by decide) (by decide) (fun _ => desc) (fun _ => rfl)
      true (by decide) false (by decide +kernel) (by decide +kernel)
      (by simpa [show failsAt p 22 = false by decide +kernel] using hag3)
  let s23 := gStep 23 (by decide +kernel) (by decide +kernel)
  let s24 := gStep 24 (by decide +kernel) (by decide +kernel)
  let s25 : ProtoStep 4 p 25 :=
    .native .alltoall (by decide)
      (fun r => List.ofFn fun q : Fin 4 => (countsMat r q : ℤ))
      (fun _ _ => by simp)
      (by decide +kernel) (by decide +kernel) (.inl (by decide +kernel))
  let s26 := gStep 26 (by decide +kernel) (by decide +kernel)
  let s27 := gStep 27 (by decide +kernel) (by decide +kernel)
  let s28 : ProtoStep 4 p 28 :=
    .alltoallv indicesCall (by decide +kernel) (by decide +kernel) (by decide +kernel)
  let s29 := gStep 29 (by decide +kernel) (by decide +kernel)
  let s30 := gStep 30 (by decide +kernel) (by decide +kernel)
  let s31 := gStep 31 (by decide +kernel) (by decide +kernel)
  let s32 := gStep 32 (by decide +kernel) (by decide +kernel)
  let steps : ∀ i, 0 < i → i < checks p → ProtoStep 4 p i := fun i hi0 hi =>
    match i, hi0, hi with
    | 1, _, _ => s1 | 2, _, _ => s2 | 3, _, _ => s3 | 4, _, _ => s4 | 5, _, _ => s5
    | 6, _, _ => s6 | 7, _, _ => s7 | 8, _, _ => s8 | 9, _, _ => s9 | 10, _, _ => s10
    | 11, _, _ => s11 | 12, _, _ => s12 | 13, _, _ => s13 | 14, _, _ => s14 | 15, _, _ => s15
    | 16, _, _ => s16 | 17, _, _ => s17 | 18, _, _ => s18 | 19, _, _ => s19 | 20, _, _ => s20
    | 21, _, _ => s21 | 22, _, _ => s22 | 23, _, _ => s23 | 24, _, _ => s24 | 25, _, _ => s25
    | 26, _, _ => s26 | 27, _, _ => s27 | 28, _, _ => s28 | 29, _, _ => s29 | 30, _, _ => s30
    | 31, _, _ => s31 | 32, _, _ => s32 | i + 33, _, hi => by omega
  have hsp : ProtoStepsPaired p steps := by
    refine ⟨?_, ?_, ?_⟩
    · intro i hi0 hi
      have : i < 33 := hchk ▸ hi
      interval_cases i <;> intro len cs cIdx hcs hidx words hlen hc hnf h <;> cases h
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 2 = false by decide +kernel] using hag1 2 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 8 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 10 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 13 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 17 = false by decide +kernel] using hag1 1 (by decide), rfl⟩
      · exact ⟨by omega, false, by decide, false, by decide +kernel, by decide +kernel,
          by decide +kernel, rfl⟩
      · exact ⟨by omega, true, by decide, false, by decide +kernel, by decide +kernel,
          by simpa [show failsAt p 22 = false by decide +kernel] using hag3, rfl⟩
    · intro i hi0 hi
      have : i < 33 := hchk ▸ hi
      interval_cases i <;> intro len cs cIdx hcs hidx words hlen isFinal hf isZst hz hc ha h <;> cases h
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩,
          fun _ => ⟨by omega, 1#usize, rfl, by decide, by decide +kernel, by decide +kernel, rfl⟩⟩
      · exact ⟨⟨by omega, by decide +kernel, by decide +kernel, rfl⟩, fun hf' => by cases hf'⟩
    · intro i hi0 hi
      have : i < 33 := hchk ▸ hi
      interval_cases i <;> intro len cs cIdx hcs hidx words hlen hc hnf h hpos <;> cases h
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact absurd hpos (by decide)
      · exact ⟨by omega, 0#usize, rfl, by decide, by decide, false, by decide +kernel,
          by decide +kernel, by decide +kernel, rfl⟩
  let noApplyValues : (mismatch p || failed p) = false → p.api 0 = .apply → AlltoallvCall 4 :=
    fun _ ha => by cases ha
  obtain ⟨progP, -, -, -, -, hallvP, -, href, -⟩ :=
    protocol_final sem p hs (fun _ => h0) (fun _ => z10) (fun _ => rfl) (fun _ => rfl) hkey steps
      hsp noApplyValues
  obtain ⟨progA, -, -, -, -, hallvA, -, hexitA, -⟩ :=
    afterChecks_final sem p hs (fun _ => h0) (fun _ => z10) (fun _ => rfl) (fun _ => rfl) hkey steps
      hsp noApplyValues
  obtain ⟨progS, -, -, -, -, hallvS, -, hstepS, -, -⟩ :=
    successors_final sem p hs (fun _ => h0) (fun _ => z10) (fun _ => rfl) (fun _ => rfl) hkey steps
      hsp noApplyValues
  obtain ⟨hbindP, hmatchP⟩ :=
    hallvP 28 (by decide) (by omega) indicesCall (by decide +kernel) (by decide +kernel)
      (by decide +kernel) rfl
  obtain ⟨hbindA, hmatchA⟩ :=
    hallvA 28 (by decide) (by omega) indicesCall (by decide +kernel) (by decide +kernel)
      (by decide +kernel) rfl
  obtain ⟨hbindS, hmatchS⟩ :=
    hallvS 28 (by decide) (by omega) indicesCall (by decide +kernel) (by decide +kernel)
      (by decide +kernel) rfl
  exact ⟨hs, hchk, haft,
    ⟨progP, by rw [(hbindP 0).2.1]; decide, by rw [(hbindP 1).2.1]; decide,
      by rw [(hbindP 2).2.1]; decide, by rw [(hbindP 3).2.1]; decide, hmatchP, href⟩,
    ⟨progA, by rw [(hbindA 0).2.1]; decide, by rw [(hbindA 1).2.1]; decide,
      by rw [(hbindA 2).2.1]; decide, by rw [(hbindA 3).2.1]; decide, hmatchA,
      fun x hr he => by rw [hexitA x hr he, haft]⟩,
    ⟨progS, by rw [(hbindS 0).2.1]; decide, by rw [(hbindS 1).2.1]; decide,
      by rw [(hbindS 2).2.1]; decide, by rw [(hbindS 3).2.1]; decide, hmatchS, hstepS⟩⟩

end PencilSpec.Impl.Array.SpatialRemapProtocolRefinement
