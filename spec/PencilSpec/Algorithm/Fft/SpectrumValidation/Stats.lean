import PencilSpec.Algorithm.Fft.SpectrumValidation.Boundary

/-! Chunked two-pass endpoint statistics, their reduction and collective trace, and acceptance
refining `Spec.Fft.DistributedFft.SpectrumAccepted`. -/
namespace PencilSpec.Algorithm.Fft.SpectrumValidation.Stats

open PencilSpec.Spec.Fft.FftApi PencilSpec.Spec.Fft.DistributedFft PencilSpec.Algorithm.Array.Preflight
open SpectrumValidation.Boundary

/-! ## Chunks -/

/-- `ENDPOINT_BATCH_CHUNK`. -/
def endpointBatchChunk : ℕ := 1024

/-- Chunk `c`: `endpoint_chunk_len` batches from `c * ENDPOINT_BATCH_CHUNK`. -/
def chunkBatches (B c : ℕ) : List ℕ :=
  List.range' (c * endpointBatchChunk) (min (B - c * endpointBatchChunk) endpointBatchChunk)

/-- The chunks of `reduce_chunks`, in order, are exactly the batches `0 ..< B`. -/
theorem chunks_partition_batches (B : ℕ) :
    (List.range (chunkCount endpointBatchChunk B)).flatMap (chunkBatches B) = List.range B := by
  have key : ∀ n, (List.range n).flatMap (chunkBatches B) =
      List.range (min B (n * endpointBatchChunk)) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [List.range_succ, List.flatMap_append, ih, List.flatMap_singleton, chunkBatches,
        List.range'_eq_map_range]
      simp only [endpointBatchChunk] at *
      by_cases hB : B ≤ n * 1024
      · rw [show min (B - n * 1024) 1024 = 0 by omega,
          show min B ((n + 1) * 1024) = min B (n * 1024) by omega]
        simp
      · rw [show min B ((n + 1) * 1024) = min B (n * 1024) + min (B - n * 1024) 1024 by omega,
          List.range_add, show min B (n * 1024) = n * 1024 by omega]
  rw [key, chunkCount]
  simp only [endpointBatchChunk]
  congr 1
  omega

theorem forall_chunkBatches {B : ℕ} {P : ℕ → Prop} :
    (∀ c ∈ List.range (chunkCount endpointBatchChunk B), ∀ b ∈ chunkBatches B c, P b) ↔
      ∀ b < B, P b := by
  constructor
  · intro h b hb
    have hmem : b ∈ (List.range (chunkCount endpointBatchChunk B)).flatMap (chunkBatches B) := by
      rw [chunks_partition_batches]
      exact List.mem_range.2 hb
    obtain ⟨c, hc, hbc⟩ := List.mem_flatMap.1 hmem
    exact h c hc b hbc
  · intro h c hc b hbc
    have hmem : b ∈ List.range B := chunks_partition_batches B ▸ List.mem_flatMap.2 ⟨c, hc, hbc⟩
    exact h b (List.mem_range.1 hmem)

/-! ## Statistics, reduction and acceptance -/

/-- One component pair of a visited value. When `finite = false` the reals are meaningless and
Rust skips the value. -/
structure Value where
  finite : Bool
  re : ℝ
  im : ℝ

/-- One `visit(slot, value)` call of `walk`, with `slot = 2 * plane`. -/
structure Entry where
  plane : ℕ
  value : Value

/-- The finite values reported for plane `p`. -/
def finiteAt (es : List Entry) (p : ℕ) : List Value :=
  (es.filter fun e => e.plane = p ∧ e.value.finite = true).map (·.value)

/-- MAX pass, slot `2p`: `max(|re|, |im|)` over the finite values, from `0`. -/
noncomputable def localMaxAbs (vs : List Value) : ℝ := (vs.map fun v => max |v.re| |v.im|).foldr max 0

/-- MAX pass, slot `2p + 1`. -/
noncomputable def localMaxIm (vs : List Value) : ℝ := (vs.map fun v => |v.im|).foldr max 0

/-- SUM pass: squares scaled by the global slot-`2p` maximum `s`, skipped when `s = 0` (an exact
`s` is always finite). -/
noncomputable def scaledSq (s : ℝ) (f : Value → ℝ) (vs : List Value) : ℝ :=
  if s = 0 then 0 else (vs.map fun v => (f v / s) ^ 2).sum

variable {ι : Type} {R : Finset ι} (H : R.Nonempty)

/-- `walk r b`: the entries rank `r` reports for batch `b`. -/
abbrev Walk (ι : Type) := ι → ℕ → List Entry

/-- MAX all-reduce of slot `2p` of batch `b`. -/
noncomputable def globalMaxAbs (walk : Walk ι) (b p : ℕ) : ℝ :=
  R.sup' H fun r => localMaxAbs (finiteAt (walk r b) p)

/-- MAX all-reduce of slot `2p + 1`. -/
noncomputable def globalMaxIm (walk : Walk ι) (b p : ℕ) : ℝ :=
  R.sup' H fun r => localMaxIm (finiteAt (walk r b) p)

/-- SUM all-reduce of the scaled squares of component `f`. -/
noncomputable def globalSumSq (f : Value → ℝ) (walk : Walk ι) (b p : ℕ) : ℝ :=
  ∑ r ∈ R, scaledSq (globalMaxAbs H walk b p) f (finiteAt (walk r b) p)

/-- `absolute_ok || relative_ok` for plane `p` of batch `b`. -/
def PlaneOk (absTol relTol : ℝ) (walk : Walk ι) (b p : ℕ) : Prop :=
  globalMaxIm H walk b p ≤ absTol ∨
    √(globalSumSq H Value.im walk b p) ≤ relTol * √(globalSumSq H Value.re walk b p)

open Classical in
/-- The check of one batch, computed from reduced values and so identical on every rank. Slots of
planes `≥ planeCount` are reduced but not read. -/
noncomputable def batchOk (realLen : ℕ) (absTol relTol : ℝ) (tolFinite : Bool) (walk : Walk ι)
    (b : ℕ) : Bool :=
  tolFinite && (List.range (planeCount realLen)).all fun p => decide (PlaneOk H absTol relTol walk b p)

/-- The MAX pass sets `invalid` on a non-finite value and carries on. -/
def localNonfinite (walk : Walk ι) (r : ι) (b : ℕ) : Bool := (walk r b).any fun e => !e.value.finite

/-- Collectives of `check_spectrum`, with the element counts the Rust test log records. -/
inductive Event where
  | outcomeAgreement
  | prepareAgreement
  | maxReduction (elements : ℕ)
  | sumReduction (elements : ℕ)
  | finalAgreement
  deriving DecidableEq, Repr

structure RankRun where
  invalid : Bool
  trace : List Event

/-- `reduce_chunks` on rank `r`. -/
noncomputable def reduceEndpointChunks (walk : Walk ι) (B realLen : ℕ) (absTol relTol : ℝ)
    (tolFinite : Bool) (r : ι) : RankRun :=
  (List.range (chunkCount endpointBatchChunk B)).foldl (fun st c =>
    let bs := chunkBatches B c
    { invalid := st.invalid ||
        (bs.any (localNonfinite walk r) || bs.any fun b => !batchOk H realLen absTol relTol tolFinite walk b)
      trace := st.trace ++ [.maxReduction (4 * bs.length), .sumReduction (4 * bs.length)] })
    ⟨false, []⟩

/-- `accepted`: `collective_valid(!invalid)`. -/
noncomputable def accepted (walk : Walk ι) (B realLen : ℕ) (absTol relTol : ℝ) (tolFinite : Bool) :
    Bool :=
  collectiveValid (R := R) H fun r => !(reduceEndpointChunks H walk B realLen absTol relTol tolFinite r).invalid

/-- The expected log of the Rust test `endpoint_reductions_are_chunked`. -/
def endpointTrace (B : ℕ) : List Event :=
  (List.range (chunkCount endpointBatchChunk B)).flatMap (fun c =>
    let elements := 4 * min (B - c * endpointBatchChunk) endpointBatchChunk
    [.maxReduction elements, .sumReduction elements]) ++ [.finalAgreement]

theorem foldl_rankRun (g : ℕ → Bool) (h : ℕ → List Event) (l : List ℕ) (st : RankRun) :
    l.foldl (fun st c => ({ invalid := st.invalid || g c, trace := st.trace ++ h c } : RankRun)) st =
      ⟨st.invalid || l.any g, st.trace ++ l.flatMap h⟩ := by
  induction l generalizing st with
  | nil => simp
  | cons c l ih => simp [ih, Bool.or_assoc]

/-- Every rank issues one MAX and one SUM all-reduce per chunk, then the final agreement: `2 * ⌈B
/ 1024⌉ + 1` collectives whatever its data. -/
theorem reduceEndpointChunks_collective_trace (walk : Walk ι) (B realLen : ℕ) (absTol relTol : ℝ)
    (tolFinite : Bool) (r : ι) :
    (reduceEndpointChunks H walk B realLen absTol relTol tolFinite r).trace ++ [.finalAgreement] =
      endpointTrace B ∧
    (endpointTrace B).length = 2 * chunkCount endpointBatchChunk B + 1 := by
  constructor
  · rw [reduceEndpointChunks, foldl_rankRun]
    simp [endpointTrace, chunkBatches]
  · simp [endpointTrace, List.length_flatMap, mul_comm]

/-- `B = 0`: no chunk, only the final agreement. -/
theorem endpointTrace_zero : endpointTrace 0 = [.finalAgreement] := by decide

/-- Chunk boundaries of the Rust test `endpoint_chunks_bound_batch_statistics`. -/
theorem endpointTrace_two_chunks :
    endpointTrace 1025 = [.maxReduction 4096, .sumReduction 4096, .maxReduction 4, .sumReduction 4,
      .finalAgreement] := by decide

theorem reduceEndpointChunks_invalid_eq_false (walk : Walk ι) (B realLen : ℕ) (absTol relTol : ℝ)
    (tolFinite : Bool) (r : ι) :
    (reduceEndpointChunks H walk B realLen absTol relTol tolFinite r).invalid = false ↔
      ∀ b < B, localNonfinite walk r b = false ∧
        batchOk H realLen absTol relTol tolFinite walk b = true := by
  rw [reduceEndpointChunks, foldl_rankRun]
  simp only [Bool.false_or, List.any_eq_false, Bool.or_eq_true, not_or, List.any_eq_true,
    not_exists, not_and, Bool.not_eq_true']
  rw [← forall_chunkBatches]
  simp only [Bool.not_eq_true, Bool.not_eq_false, ← forall_and]

/-! ## Refinement of `SpectrumAccepted` -/

/-- Unscaled sum of squares of component `f` over every rank. -/
noncomputable def sumSq (f : Value → ℝ) (walk : Walk ι) (b p : ℕ) : ℝ :=
  ∑ r ∈ R, ((finiteAt (walk r b) p).map fun v => f v ^ 2).sum

open Classical in
/-- The global statistics of batch `b` at bin `k` as a `Spec.Fft.DistributedFft.Plane`. `finite`
combines the component checks of every rank with the tolerance check. -/
noncomputable def globalPlane (walk : Walk ι) (tolFinite : Bool) (b k : ℕ) : Plane where
  finite := tolFinite &&
    decide (∀ r ∈ R, ∀ e ∈ walk r b, e.plane = planeOfBin k → e.value.finite = true)
  maxIm := globalMaxIm H walk b (planeOfBin k)
  normRe := √(sumSq (R := R) Value.re walk b (planeOfBin k))
  normIm := √(sumSq (R := R) Value.im walk b (planeOfBin k))

theorem le_foldr_max {l : List ℝ} {x : ℝ} (hx : x ∈ l) : x ≤ l.foldr max 0 := by
  induction l with
  | nil => simp at hx
  | cons a l ih =>
    rcases List.mem_cons.1 hx with rfl | hx
    · exact le_max_left _ _
    · exact (ih hx).trans (le_max_right _ _)

theorem foldr_max_nonneg (l : List ℝ) : 0 ≤ l.foldr max 0 := by
  induction l with
  | nil => simp
  | cons a l ih => exact ih.trans (le_max_right _ _)

theorem le_globalMaxAbs {walk : Walk ι} {b p : ℕ} {r : ι} (hr : r ∈ R) {v : Value}
    (hv : v ∈ finiteAt (walk r b) p) : max |v.re| |v.im| ≤ globalMaxAbs H walk b p :=
  (le_foldr_max (List.mem_map_of_mem (f := fun v : Value => max |v.re| |v.im|) hv)).trans
    (Finset.le_sup' (fun r => localMaxAbs (finiteAt (walk r b) p)) hr)

private theorem sup_foldr_max_nonneg (values : ι → List ℝ) :
    0 ≤ R.sup' H fun r => (values r).foldr max 0 := by
  obtain ⟨r, hr⟩ := H
  exact (foldr_max_nonneg _).trans (Finset.le_sup' (fun r => (values r).foldr max 0) hr)

theorem globalMaxAbs_nonneg (walk : Walk ι) (b p : ℕ) : 0 ≤ globalMaxAbs H walk b p :=
  sup_foldr_max_nonneg H _

theorem globalMaxIm_nonneg (walk : Walk ι) (b p : ℕ) : 0 ≤ globalMaxIm H walk b p :=
  sup_foldr_max_nonneg H _

theorem globalSumSq_eq (f : Value → ℝ) (walk : Walk ι) (b p : ℕ) (hs : globalMaxAbs H walk b p ≠ 0) :
    globalSumSq H f walk b p = sumSq (R := R) f walk b p * (globalMaxAbs H walk b p ^ 2)⁻¹ := by
  rw [globalSumSq, sumSq, Finset.sum_mul]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [scaledSq, hs, ↓reduceIte]
  rw [← List.sum_map_mul_right]
  simp only [div_eq_mul_inv, mul_pow, inv_pow]

/-- Rust compares sums of squares scaled by the global maximum `s`; dividing by `s > 0` (or every
value being `0` when `s = 0`) makes that the same inequality as on the unscaled global norms. -/
theorem scaled_relative_iff (walk : Walk ι) (b p : ℕ) (relTol : ℝ) :
    √(globalSumSq H Value.im walk b p) ≤ relTol * √(globalSumSq H Value.re walk b p) ↔
      √(sumSq (R := R) Value.im walk b p) ≤ relTol * √(sumSq (R := R) Value.re walk b p) := by
  by_cases h0 : globalMaxAbs H walk b p = 0
  · have hz : ∀ f : Value → ℝ, (∀ v : Value, |f v| ≤ max |v.re| |v.im|) →
        globalSumSq H f walk b p = 0 ∧ sumSq (R := R) f walk b p = 0 := by
      intro f hf
      refine ⟨Finset.sum_eq_zero fun r _ => by simp [scaledSq, h0],
        Finset.sum_eq_zero fun r hr => List.sum_eq_zero fun x hx => ?_⟩
      obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hx
      have := (hf v).trans ((le_globalMaxAbs H hr hv).trans h0.le)
      simp [abs_nonpos_iff.1 this]
    rw [(hz Value.re fun v => le_max_left _ _).1, (hz Value.im fun v => le_max_right _ _).1,
      (hz Value.re fun v => le_max_left _ _).2, (hz Value.im fun v => le_max_right _ _).2]
  · have hpos : 0 < globalMaxAbs H walk b p := lt_of_le_of_ne (globalMaxAbs_nonneg H walk b p) (Ne.symm h0)
    have ht : 0 < √((globalMaxAbs H walk b p ^ 2)⁻¹) := Real.sqrt_pos.2 (by positivity)
    rw [globalSumSq_eq H _ _ _ _ h0, globalSumSq_eq H _ _ _ _ h0,
      Real.sqrt_mul' _ (by positivity), Real.sqrt_mul' _ (by positivity), ← mul_assoc]
    exact mul_le_mul_iff_of_pos_right ht

/-- With nonnegative tolerances, the per-plane test of `reduce_chunks` is `SpectrumPlaneAccepted`
of the global plane statistics. -/
theorem scaledEndpoint_iff_global_spec {absTol relTol : ℝ} (habs : 0 ≤ absTol) (hrel : 0 ≤ relTol)
    (walk : Walk ι) (tolFinite : Bool) (b k : ℕ) :
    PlaneOk H absTol relTol walk b (planeOfBin k) ↔
      SpectrumPlaneAccepted absTol relTol (globalPlane H walk tolFinite b k).maxIm
        (globalPlane H walk tolFinite b k).normRe (globalPlane H walk tolFinite b k).normIm := by
  simp only [SpectrumPlaneAccepted, globalPlane, PlaneOk, scaled_relative_iff]
  simp [habs, hrel, globalMaxIm_nonneg H, Real.sqrt_nonneg]

/-- With valid prepared tolerances (`0 < absTol`, `0 ≤ relTol`, both finite as `prepare_boundary`
checks) and a walk that reports only the planes of `realLen`, all ranks accept exactly when
the global statistics satisfy `Spec.Fft.DistributedFft.SpectrumAccepted`. -/
theorem reduceEndpointChunks_accepted_iff {walk : Walk ι} {B realLen : ℕ} {absTol relTol : ℝ}
    {tolFinite : Bool} (hreal : 0 < realLen) (habs : 0 < absTol) (hrel : 0 ≤ relTol)
    (htol : tolFinite = true)
    (hplane : ∀ r ∈ R, ∀ b < B, ∀ e ∈ walk r b, e.plane < planeCount realLen) :
    accepted H walk B realLen absTol relTol tolFinite = true ↔
      SpectrumAccepted realLen B absTol relTol fun b k => globalPlane H walk tolFinite b k := by
  subst htol
  rw [accepted, collectiveValid_iff]
  simp only [Bool.not_eq_true', reduceEndpointChunks_invalid_eq_false]
  simp only [SpectrumAccepted, globalPlane, Bool.true_and, decide_eq_true_eq, localNonfinite,
    List.any_eq_false, Bool.not_eq_true', Bool.not_eq_false, batchOk, List.all_eq_true,
    List.mem_range]
  constructor
  · intro h b k hk
    obtain ⟨p, hp, rfl⟩ := (isConstrainedEndpoint_iff hreal).1 hk
    refine ⟨fun r hr e he _ => (h r hr b b.isLt).1 e he, ?_⟩
    refine (scaledEndpoint_iff_global_spec H habs.le hrel walk true b _).1 ?_
    rw [planeOfBin_endpointBin hreal hp]
    exact (h H.choose H.choose_spec b b.isLt).2 p hp
  · intro h r hr b hb
    refine ⟨fun e he => ?_, fun p hp => ?_⟩
    · have hep := hplane r hr b hb e he
      refine (h ⟨b, hb⟩ _ ((isConstrainedEndpoint_iff hreal).2 ⟨e.plane, hep, rfl⟩)).1 r hr e he ?_
      exact (planeOfBin_endpointBin hreal hep).symm
    · have hk := (h ⟨b, hb⟩ _ ((isConstrainedEndpoint_iff hreal).2 ⟨p, hp, rfl⟩)).2
      have hok := (scaledEndpoint_iff_global_spec H habs.le hrel walk true b _).2 hk
      rwa [planeOfBin_endpointBin hreal hp] at hok

/-- A non-finite prepared tolerance rejects on every rank as soon as there is a batch to check; `B
= 0` checks nothing and accepts, as in Rust. -/
theorem accepted_false_of_tol_nonfinite (walk : Walk ι) {B : ℕ} (realLen : ℕ) (absTol relTol : ℝ)
    (hB : 0 < B) : accepted H walk B realLen absTol relTol false = false := by
  refine collectiveValid_all_false H _ fun r _ => ?_
  have h := mt (reduceEndpointChunks_invalid_eq_false H walk B realLen absTol relTol false r).1
  simp only [Bool.not_eq_false] at h
  rw [h fun hall => by simpa [batchOk] using (hall 0 hB).2, Bool.not_true]

/-- Rank 0 reports `i`, rank 1 reports `200`, at DC of the only batch. -/
noncomputable def witnessWalk : Walk (Fin 2) := fun r _ =>
  [⟨0, if r = 0 then ⟨true, 0, 1⟩ else ⟨true, 200, 0⟩⟩]

/-- `absTol = 1/2`, `relTol = 1/100`, one plane: the global statistics accept (`‖im‖ = 1 ≤ 1/100 ·
‖re‖ = 2`) although rank 0's statistics alone would reject (`max |im| = 1 > 1/2` and `‖re‖ =
0`). -/
theorem global_accepts_local_rejects :
    accepted (R := Finset.univ) Finset.univ_nonempty witnessWalk 1 1 (1 / 2) (1 / 100) true = true ∧
      accepted (R := {0}) (Finset.singleton_nonempty 0) witnessWalk 1 1 (1 / 2) (1 / 100) true
        = false := by
  have hplane : ∀ (R : Finset (Fin 2)), ∀ r ∈ R, ∀ b < 1, ∀ e ∈ witnessWalk r b,
      e.plane < planeCount 1 := by
    simp [witnessWalk, planeCount]
  constructor
  · rw [reduceEndpointChunks_accepted_iff _ (by norm_num) (by norm_num) (by norm_num) rfl
      (hplane _)]
    intro b k hk
    obtain rfl : k = 0 := by unfold IsConstrainedEndpoint at hk; omega
    refine ⟨by simp [globalPlane, witnessWalk], by norm_num, by norm_num,
      by simp only [globalPlane]; exact globalMaxIm_nonneg _ _ _ _, Real.sqrt_nonneg _, Real.sqrt_nonneg _, Or.inr ?_⟩
    simp [globalPlane, sumSq, witnessWalk, finiteAt, planeOfBin, Fin.sum_univ_two]
    norm_num
  · rw [Bool.eq_false_iff]
    intro h
    rw [reduceEndpointChunks_accepted_iff _ (by norm_num) (by norm_num) (by norm_num) rfl
      (hplane _)] at h
    have h0 := (h 0 0 (Or.inl ⟨by norm_num, rfl⟩)).2.2.2.2.2.2
    simp [globalPlane, sumSq, globalMaxIm, localMaxIm, witnessWalk, finiteAt, planeOfBin] at h0
    norm_num at h0

end PencilSpec.Algorithm.Fft.SpectrumValidation.Stats
