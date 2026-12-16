import PencilSpec.Spec.DistributedFft
import PencilSpec.Algorithm.Preflight

/-!
# Chunked two-pass C2R endpoint validation of `pencil-fft`

Refines `Spec.DistributedFft.SpectrumAccepted` with the concrete check of
`crates/pencil-fft/src/distributed/unified/spectrum.rs` as `check_spectrum`
(`unified/real.rs`) calls it.

- `parseBoundaryEndpointLayout` / `forEachBoundaryEndpointOffset` mirror
  `parse_boundary_endpoint_layout` / `for_each_boundary_endpoint_offset`. A
  successful walk visits each owned constrained endpoint bin exactly once per
  batch and transverse coordinate, at its own offset, and nothing else
  (`forEachBoundaryEndpointOffset_nonempty_exact`); an empty buffer visits
  nothing (`forEachBoundaryEndpointOffset_empty_shard`).
- `reduceEndpointChunks` / `accepted` mirror `reduce_chunks` / `accepted`:
  chunks of `endpointBatchChunk = 1024` batches (`chunks_partition_batches`), one MAX and one
  SUM all-reduce per chunk and one final agreement on every rank whatever the
  data (`reduceEndpointChunks_collective_trace`). With valid prepared
  tolerances the result is exactly `SpectrumAccepted` of the global per-plane
  statistics (`reduceEndpointChunks_accepted_iff`), because the max-scaled sums
  decide the same inequality as the unscaled norms
  (`scaledEndpoint_iff_global_spec`). `global_accepts_local_rejects` shows the
  reduction must be global, and `accepted_false_of_tol_nonfinite` that a
  non-finite tolerance rejects whenever `B > 0`.
- `rankWalks_cover_plane`: when the ranks' owned points partition each
  constrained global plane (a distribution hypothesis, `Partitions`), the
  reduced statistics are those of the whole plane. `axisSplit_cover_plane`
  derives the partition from reduced-axis ranges that partition
  `[0, real_len / 2 + 1)`, and `rankWalks_boundaryStatistics` concludes
  `Spec.DistributedFft.BoundaryStatistics`.
- `checkSpectrum` adds the two entry agreements of `check_spectrum` (stage
  outcome, then `batch_count * local_len = data.len()` and the slice layout).
  `checkSpectrum_agreed` gives its `2 * ⌈B / 1024⌉ + 3` collectives and its
  refinement of `SpectrumAccepted`; `forEachBoundaryEndpointOffset_empty_shard`
  covers a rank with `local_len = 0`, which visits nothing yet runs every
  collective. `checkSpectrum_full_axis_coverage` counts the visits with
  `global_axis_start = 0` and `local_axis_len = real_len / 2 + 1`: once per pass,
  twice in total (`checkVisitTrace_witness`), none when `B = 0` or
  `local_len = 0` (`checkVisitTrace_eq_nil`).

Values are exact reals with an explicit `finite` flag, as in
`Spec.DistributedFft.Plane`. Nothing here is a claim about IEEE rounding: the
maxima, scaled sums and square roots are exact, so the Rust `is_finite` checks
on reduced maxima and sums always pass in the model, and overflow of a scaled
sum is out of scope. For the same reason Rust's `scale != 0` guard is
redundant here (`x / 0 = 0` in Lean), whereas in Rust it avoids `NaN`. Lengths are unbounded naturals; every Rust `checked_*`
overflow in the parser coincides with a bound check failing here, and the walk's
offsets stay below `values_len` (`forEachBoundaryEndpointOffset_nonempty_exact`),
so the walk's overflow branches are unreachable.
-/

namespace PencilSpec.Algorithm.SpectrumValidation

open PencilSpec.Spec.FftApi PencilSpec.Spec.DistributedFft PencilSpec.Algorithm.Preflight

/-! ## Boundary endpoint layout and walk -/

/-- `BoundaryEndpointLayout`. -/
structure Layout where
  complexLen : ℕ
  axisEnd : ℕ
  lineBlock : ℕ
  outerCount : ℕ
  batchCount : ℕ
  planeCount : ℕ
  deriving DecidableEq, Repr

/-- DC, plus Nyquist for an even real length (`RealBoundary::plane_count`). -/
def planeCount (realLen : ℕ) : ℕ := if realLen % 2 = 0 then 2 else 1

/-- The fields `parse_boundary_endpoint_layout` computes on success. -/
def layoutOf (valuesLen localLen localAxisLen globalAxisStart stride realLen : ℕ) : Layout where
  complexLen := realLen / 2 + 1
  axisEnd := globalAxisStart + localAxisLen
  lineBlock := localAxisLen * stride
  outerCount := localLen / (localAxisLen * stride)
  batchCount := valuesLen / localLen
  planeCount := planeCount realLen

/-- `parse_boundary_endpoint_layout`. Rust's `line_block == 0` test is dead
once both factors are nonzero, so it is omitted. -/
def parseBoundaryEndpointLayout (valuesLen localLen localAxisLen globalAxisStart stride realLen : ℕ) :
    Except Unit (Option Layout) :=
  if valuesLen = 0 then .ok none
  else if localLen = 0 ∨ localAxisLen = 0 ∨ stride = 0 ∨ realLen = 0 ∨ valuesLen % localLen ≠ 0 then
    .error ()
  else if realLen / 2 + 1 < globalAxisStart + localAxisLen ∨
      localLen % (localAxisLen * stride) ≠ 0 then
    .error ()
  else .ok (some (layoutOf valuesLen localLen localAxisLen globalAxisStart stride realLen))

/-- The arguments of one `visit(offset, k, plane)` call. -/
structure Visit where
  offset : ℕ
  k : ℕ
  plane : ℕ
  deriving DecidableEq, Repr

/-- Global bin of endpoint plane `plane`: DC, then `complex_len - 1`. -/
def endpointBin (complexLen plane : ℕ) : ℕ := if plane = 0 then 0 else complexLen - 1

/-- The plane index Rust reports for a constrained bin. -/
def planeOfBin (k : ℕ) : ℕ := if k = 0 then 0 else 1

/-- The `plane` and `inner` loops for one outer line block. -/
def outerVisits (globalAxisStart stride : ℕ) (l : Layout) (outer : ℕ) : List Visit :=
  (List.range l.planeCount).flatMap fun plane =>
    let k := endpointBin l.complexLen plane
    if k < globalAxisStart ∨ l.axisEnd ≤ k then [] else
      (List.range stride).map fun inner =>
        ⟨outer * l.lineBlock + (k - globalAxisStart) * stride + inner, k, plane⟩

/-- One batch slice, offsets relative to its start. -/
def sliceVisits (globalAxisStart stride : ℕ) (l : Layout) : List Visit :=
  (List.range l.outerCount).flatMap (outerVisits globalAxisStart stride l)

/-- Every offset the loops compute, in loop order; Rust's
`batch_base + outer_base + plane_base + inner` regrouped. -/
def candidateVisits (localLen globalAxisStart stride : ℕ) (l : Layout) : List Visit :=
  (List.range l.batchCount).flatMap fun batch =>
    (sliceVisits globalAxisStart stride l).map fun v => { v with offset := batch * localLen + v.offset }

/-- `for_each_boundary_endpoint_offset`: the visits performed and whether it
returned `Ok`. An offset outside `values_len` stops the walk with an error after
the visits before it. -/
def forEachBoundaryEndpointOffset
    (valuesLen localLen localAxisLen globalAxisStart stride realLen : ℕ) : List Visit × Bool :=
  match parseBoundaryEndpointLayout valuesLen localLen localAxisLen globalAxisStart stride realLen with
  | .error _ => ([], false)
  | .ok none => ([], true)
  | .ok (some l) =>
    let vs := candidateVisits localLen globalAxisStart stride l
    if vs.all (·.offset < valuesLen) then (vs, true)
    else (vs.takeWhile (·.offset < valuesLen), false)

theorem parse_eq_some {valuesLen localLen localAxisLen globalAxisStart stride realLen : ℕ}
    {l : Layout}
    (h : parseBoundaryEndpointLayout valuesLen localLen localAxisLen globalAxisStart stride realLen
      = .ok (some l)) :
    0 < valuesLen ∧ 0 < localLen ∧ 0 < localAxisLen ∧ 0 < stride ∧ 0 < realLen ∧
      valuesLen % localLen = 0 ∧ globalAxisStart + localAxisLen ≤ realLen / 2 + 1 ∧
      localLen % (localAxisLen * stride) = 0 ∧
      l = layoutOf valuesLen localLen localAxisLen globalAxisStart stride realLen := by
  unfold parseBoundaryEndpointLayout at h
  split_ifs at h with h1 h2 h3 <;> cases h
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, rfl⟩

/-- On a positive real length the constrained bins are exactly the bins of the
walked planes. -/
theorem isConstrainedEndpoint_iff {realLen k : ℕ} (hr : 0 < realLen) :
    IsConstrainedEndpoint realLen k ↔
      ∃ plane < planeCount realLen, endpointBin (realLen / 2 + 1) plane = k := by
  unfold IsConstrainedEndpoint planeCount endpointBin
  constructor
  · rintro (⟨-, rfl⟩ | ⟨-, hev, rfl⟩)
    · exact ⟨0, by split_ifs <;> omega, by simp⟩
    · exact ⟨1, by split_ifs <;> omega, by simp⟩
  · rintro ⟨plane, hp, rfl⟩
    split_ifs at hp ⊢ with h1 h2 <;> omega

theorem planeOfBin_endpointBin {realLen plane : ℕ} (hr : 0 < realLen)
    (hp : plane < planeCount realLen) :
    planeOfBin (endpointBin (realLen / 2 + 1) plane) = plane := by
  unfold planeOfBin endpointBin
  unfold planeCount at hp
  split_ifs at hp ⊢ <;> omega

theorem mem_outerVisits {gas stride outer : ℕ} {l : Layout} {v : Visit} :
    v ∈ outerVisits gas stride l outer ↔ ∃ plane < l.planeCount, ∃ inner < stride,
      gas ≤ endpointBin l.complexLen plane ∧ endpointBin l.complexLen plane < l.axisEnd ∧
      v = ⟨outer * l.lineBlock + (endpointBin l.complexLen plane - gas) * stride + inner,
        endpointBin l.complexLen plane, plane⟩ := by
  simp only [outerVisits, List.mem_flatMap, List.mem_range, List.mem_ite_nil_left, List.mem_map,
    not_or, not_lt, not_le]
  constructor
  · rintro ⟨plane, hp, ⟨h1, h2⟩, inner, hi, rfl⟩
    exact ⟨plane, hp, inner, hi, h1, h2, rfl⟩
  · rintro ⟨plane, hp, inner, hi, h1, h2, rfl⟩
    exact ⟨plane, hp, ⟨h1, h2⟩, inner, hi, rfl⟩

/-- Facts about a parsed layout that the walk's proofs need. -/
structure LayoutFacts (localLen gas stride : ℕ) (l : Layout) : Prop where
  block : l.lineBlock = (l.axisEnd - gas) * stride
  owned : gas ≤ l.axisEnd
  localEq : localLen = l.outerCount * l.lineBlock
  bin_lt : ∀ p q, p < q → q < l.planeCount → endpointBin l.complexLen p < endpointBin l.complexLen q

theorem layoutFacts {valuesLen localLen localAxisLen gas stride realLen : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout valuesLen localLen localAxisLen gas stride realLen
      = .ok (some l)) : LayoutFacts localLen gas stride l := by
  obtain ⟨-, -, -, -, hr, -, -, hm, rfl⟩ := parse_eq_some h
  refine ⟨by simp [layoutOf], by simp [layoutOf], ?_, ?_⟩
  · exact (Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hm)).symm
  · intro p q hpq hq
    simp only [layoutOf, planeCount] at hq
    simp only [layoutOf, endpointBin]
    split_ifs at hq ⊢ <;> omega

theorem outerVisits_bounds {localLen gas stride outer : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) {v : Visit} (hv : v ∈ outerVisits gas stride l outer) :
    outer * l.lineBlock ≤ v.offset ∧ v.offset < (outer + 1) * l.lineBlock := by
  obtain ⟨plane, -, inner, hi, h1, h2, rfl⟩ := mem_outerVisits.1 hv
  have hj : endpointBin l.complexLen plane - gas + 1 ≤ l.axisEnd - gas := by omega
  have := Nat.mul_le_mul_right stride hj
  rw [hf.block]
  constructor
  · simp only; omega
  · simp only; nlinarith

theorem outerVisits_pairwise {localLen gas stride outer : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) :
    (outerVisits gas stride l outer).Pairwise (fun a b => a.offset < b.offset) := by
  unfold outerVisits
  rw [List.pairwise_flatMap]
  refine ⟨fun plane _ => ?_, ?_⟩
  · dsimp only
    split_ifs
    · exact List.Pairwise.nil
    · rw [List.pairwise_map]
      exact List.pairwise_lt_range.imp fun h => by simp only; omega
  · refine List.pairwise_lt_range.imp_of_mem fun {p q} _ hq hpq => ?_
    intro x hx y hy
    rw [List.mem_range] at hq
    have hb := hf.bin_lt p q hpq hq
    dsimp only at hx hy
    by_cases h1 : endpointBin l.complexLen p < gas ∨ l.axisEnd ≤ endpointBin l.complexLen p
    · simp [h1] at hx
    by_cases h2 : endpointBin l.complexLen q < gas ∨ l.axisEnd ≤ endpointBin l.complexLen q
    · simp [h2] at hy
    simp only [h1, h2, ↓reduceIte, List.mem_map, List.mem_range] at hx hy
    obtain ⟨i, hi, rfl⟩ := hx
    obtain ⟨j, -, rfl⟩ := hy
    have : (endpointBin l.complexLen p - gas + 1) * stride
        ≤ (endpointBin l.complexLen q - gas) * stride :=
      Nat.mul_le_mul_right stride (by omega)
    nlinarith

theorem sliceVisits_bounds {localLen gas stride : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) {v : Visit} (hv : v ∈ sliceVisits gas stride l) :
    v.offset < localLen := by
  obtain ⟨outer, ho, hv⟩ := List.mem_flatMap.1 hv
  have h := (outerVisits_bounds hf hv).2
  have := Nat.mul_le_mul_right l.lineBlock (show outer + 1 ≤ l.outerCount from List.mem_range.1 ho)
  rw [hf.localEq]
  omega

theorem sliceVisits_pairwise {localLen gas stride : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) :
    (sliceVisits gas stride l).Pairwise (fun a b => a.offset < b.offset) := by
  unfold sliceVisits
  rw [List.pairwise_flatMap]
  refine ⟨fun _ _ => outerVisits_pairwise hf, ?_⟩
  refine List.pairwise_lt_range.imp_of_mem fun {p q} _ _ hpq => ?_
  intro x hx y hy
  have hx' := (outerVisits_bounds hf hx).2
  have hy' := (outerVisits_bounds hf hy).1
  have := Nat.mul_le_mul_right l.lineBlock (show p + 1 ≤ q by omega)
  omega

theorem candidateVisits_pairwise {localLen gas stride : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) :
    (candidateVisits localLen gas stride l).Pairwise (fun a b => a.offset < b.offset) := by
  unfold candidateVisits
  rw [List.pairwise_flatMap]
  refine ⟨fun _ _ => ?_, ?_⟩
  · rw [List.pairwise_map]
    exact (sliceVisits_pairwise hf).imp fun h => by simp only; omega
  · refine List.pairwise_lt_range.imp_of_mem fun {p q} _ _ hpq => ?_
    intro x hx y hy
    simp only [List.mem_map] at hx hy
    obtain ⟨x, hx, rfl⟩ := hx
    obtain ⟨y, -, rfl⟩ := hy
    have := sliceVisits_bounds hf hx
    have := Nat.mul_le_mul_right localLen (show p + 1 ≤ q by omega)
    simp only
    nlinarith

theorem mem_candidateVisits {localLen gas stride : ℕ} {l : Layout} {v : Visit} :
    v ∈ candidateVisits localLen gas stride l ↔
      ∃ batch < l.batchCount, ∃ outer < l.outerCount, ∃ plane < l.planeCount, ∃ inner < stride,
        gas ≤ endpointBin l.complexLen plane ∧ endpointBin l.complexLen plane < l.axisEnd ∧
        v = ⟨batch * localLen + (outer * l.lineBlock +
          (endpointBin l.complexLen plane - gas) * stride + inner),
          endpointBin l.complexLen plane, plane⟩ := by
  simp only [candidateVisits, sliceVisits, List.mem_flatMap, List.mem_range, List.mem_map]
  constructor
  · rintro ⟨batch, hb, w, ⟨outer, ho, hw⟩, rfl⟩
    obtain ⟨plane, hp, inner, hi, h1, h2, rfl⟩ := mem_outerVisits.1 hw
    exact ⟨batch, hb, outer, ho, plane, hp, inner, hi, h1, h2, rfl⟩
  · rintro ⟨batch, hb, outer, ho, plane, hp, inner, hi, h1, h2, rfl⟩
    exact ⟨batch, hb, _, ⟨outer, ho, mem_outerVisits.2 ⟨plane, hp, inner, hi, h1, h2, rfl⟩⟩, rfl⟩

theorem candidateVisits_lt {valuesLen localLen localAxisLen gas stride realLen : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout valuesLen localLen localAxisLen gas stride realLen
      = .ok (some l)) {v : Visit} (hv : v ∈ candidateVisits localLen gas stride l) :
    v.offset < valuesLen := by
  have hf := layoutFacts h
  obtain ⟨-, -, -, -, -, hvm, -, -, rfl⟩ := parse_eq_some h
  simp only [candidateVisits, List.mem_flatMap, List.mem_range, List.mem_map] at hv
  obtain ⟨batch, hb, w, hw, rfl⟩ := hv
  have hw' := sliceVisits_bounds hf hw
  have hle := Nat.mul_le_mul_right localLen (show batch + 1 ≤ valuesLen / localLen from hb)
  have hval : valuesLen / localLen * localLen = valuesLen := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hvm)
  simp only
  nlinarith

theorem forEach_eq_candidates {valuesLen localLen localAxisLen gas stride realLen : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout valuesLen localLen localAxisLen gas stride realLen
      = .ok (some l)) :
    forEachBoundaryEndpointOffset valuesLen localLen localAxisLen gas stride realLen
      = (candidateVisits localLen gas stride l, true) := by
  have hlt : ∀ v ∈ candidateVisits localLen gas stride l, v.offset < valuesLen :=
    fun _ hv => candidateVisits_lt h hv
  rw [forEachBoundaryEndpointOffset, h]
  simp only [List.all_eq_true, decide_eq_true_eq]
  exact ite_eq_left_of_eq_true _ _ (eq_true hlt)

/-- A parsed layout tiles the buffer into `batchCount` slices of `outerCount`
line blocks of `localAxisLen * stride` values, and the walk returns `Ok` after
visiting, once each and in increasing offset order, exactly the owned
constrained endpoint bins of every batch slice and transverse coordinate
`(outer, inner)`, each at its own offset; constrained bins outside
`[globalAxisStart, globalAxisStart + localAxisLen)` are never visited. -/
theorem forEachBoundaryEndpointOffset_nonempty_exact
    {valuesLen localLen localAxisLen gas stride realLen : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout valuesLen localLen localAxisLen gas stride realLen
      = .ok (some l)) :
    let walk := forEachBoundaryEndpointOffset valuesLen localLen localAxisLen gas stride realLen
    walk.2 = true ∧ l.batchCount * localLen = valuesLen ∧ l.outerCount * l.lineBlock = localLen ∧
      l.lineBlock = localAxisLen * stride ∧ walk.1.Pairwise (fun a b => a.offset < b.offset) ∧
      (∀ v ∈ walk.1, v.offset < valuesLen ∧ IsConstrainedEndpoint realLen v.k ∧
        gas ≤ v.k ∧ v.k < gas + localAxisLen ∧ v.plane = planeOfBin v.k ∧
        ∃ batch < l.batchCount, ∃ outer < l.outerCount, ∃ inner < stride,
          v.offset = batch * localLen + (outer * l.lineBlock + (v.k - gas) * stride + inner)) ∧
      ∀ batch < l.batchCount, ∀ outer < l.outerCount, ∀ inner < stride, ∀ k,
        IsConstrainedEndpoint realLen k →
          walk.1.count ⟨batch * localLen + (outer * l.lineBlock + (k - gas) * stride + inner), k,
            planeOfBin k⟩ = if gas ≤ k ∧ k < gas + localAxisLen then 1 else 0 := by
  have hf := layoutFacts h
  have hlt : ∀ v ∈ candidateVisits localLen gas stride l, v.offset < valuesLen :=
    fun _ hv => candidateVisits_lt h hv
  have hwalk := forEach_eq_candidates h
  have hpair := candidateVisits_pairwise hf
  obtain ⟨-, -, -, -, hr, hvm, -, -, rfl⟩ := parse_eq_some h
  let L := layoutOf valuesLen localLen localAxisLen gas stride realLen
  have hmem : ∀ v ∈ candidateVisits localLen gas stride L,
      v.offset < valuesLen ∧ IsConstrainedEndpoint realLen v.k ∧
        gas ≤ v.k ∧ v.k < gas + localAxisLen ∧ v.plane = planeOfBin v.k ∧
        ∃ batch < L.batchCount, ∃ outer < L.outerCount, ∃ inner < stride,
          v.offset = batch * localLen + (outer * L.lineBlock + (v.k - gas) * stride + inner) := by
    intro v hv
    refine ⟨hlt _ hv, ?_⟩
    obtain ⟨batch, hb, outer, ho, plane, hp, inner, hi, h1, h2, rfl⟩ := mem_candidateVisits.1 hv
    exact ⟨(isConstrainedEndpoint_iff hr).2 ⟨plane, hp, rfl⟩, h1, h2,
      (planeOfBin_endpointBin hr hp).symm, batch, hb, outer, ho, inner, hi, rfl⟩
  rw [hwalk]
  refine ⟨rfl, Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hvm), hf.localEq.symm, rfl, hpair, hmem,
    fun batch hb outer ho inner hi k hk => ?_⟩
  split_ifs with hown
  · obtain ⟨plane, hp, rfl⟩ := (isConstrainedEndpoint_iff hr).1 hk
    rw [planeOfBin_endpointBin hr hp]
    refine List.count_eq_one_of_mem (hpair.imp fun hlt heq => ?_) ?_
    · subst heq; exact lt_irrefl _ hlt
    · exact mem_candidateVisits.2 ⟨batch, hb, outer, ho, plane, hp, inner, hi, hown.1, hown.2, rfl⟩
  · exact List.count_eq_zero.2 fun hv => hown ⟨(hmem _ hv).2.2.1, (hmem _ hv).2.2.2.1⟩

/-- Partial-axis witnesses, `real_len = 6` split over two ranks as in the Rust
test: `[0, 2)` owns only DC and `[2, 4)` owns only Nyquist `k = 3`. -/
theorem partialAxis_witness :
    forEachBoundaryEndpointOffset 8 4 2 0 2 6 = ([⟨0, 0, 0⟩, ⟨1, 0, 0⟩, ⟨4, 0, 0⟩, ⟨5, 0, 0⟩], true) ∧
    forEachBoundaryEndpointOffset 8 4 2 2 2 6 = ([⟨2, 3, 1⟩, ⟨3, 3, 1⟩, ⟨6, 3, 1⟩, ⟨7, 3, 1⟩], true) := by
  decide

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

/-- One component pair of a visited value. When `finite = false` the reals are
meaningless and Rust skips the value. -/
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

/-- SUM pass: squares scaled by the global slot-`2p` maximum `s`, skipped when
`s = 0` (an exact `s` is always finite). -/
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
/-- The check of one batch, computed from reduced values and so identical on
every rank. Slots of planes `≥ planeCount` are reduced but not read. -/
noncomputable def batchOk (realLen : ℕ) (absTol relTol : ℝ) (tolFinite : Bool) (walk : Walk ι)
    (b : ℕ) : Bool :=
  tolFinite && (List.range (planeCount realLen)).all fun p => decide (PlaneOk H absTol relTol walk b p)

/-- The MAX pass sets `invalid` on a non-finite value and carries on. -/
def localNonfinite (walk : Walk ι) (r : ι) (b : ℕ) : Bool := (walk r b).any fun e => !e.value.finite

/-- Collectives of `check_spectrum`, with the element counts the Rust test log
records. -/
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

/-- `reduce_chunks` on rank `r`. Each chunk runs the MAX pass, the MAX
all-reduce over all four slots of every batch, the SUM pass, the SUM all-reduce
and the check; nothing branches on `invalid`, so there is no early exit. -/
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

/-- Every rank issues one MAX and one SUM all-reduce per chunk, then the final
agreement: `2 * ⌈B / 1024⌉ + 1` collectives whatever its data. -/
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
/-- The global statistics of batch `b` at bin `k` as a `Spec.DistributedFft.Plane`.
`finite` combines the component checks of every rank with the tolerance check. -/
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

theorem globalMaxAbs_nonneg (walk : Walk ι) (b p : ℕ) : 0 ≤ globalMaxAbs H walk b p := by
  obtain ⟨r, hr⟩ := H
  exact (foldr_max_nonneg _).trans (Finset.le_sup' (fun r => localMaxAbs (finiteAt (walk r b) p)) hr)

theorem globalMaxIm_nonneg (walk : Walk ι) (b p : ℕ) : 0 ≤ globalMaxIm H walk b p := by
  obtain ⟨r, hr⟩ := H
  exact (foldr_max_nonneg _).trans (Finset.le_sup' (fun r => localMaxIm (finiteAt (walk r b) p)) hr)

theorem globalSumSq_eq (f : Value → ℝ) (walk : Walk ι) (b p : ℕ) (hs : globalMaxAbs H walk b p ≠ 0) :
    globalSumSq H f walk b p = sumSq (R := R) f walk b p * (globalMaxAbs H walk b p ^ 2)⁻¹ := by
  rw [globalSumSq, sumSq, Finset.sum_mul]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [scaledSq, hs, ↓reduceIte]
  rw [← List.sum_map_mul_right]
  simp only [div_eq_mul_inv, mul_pow, inv_pow]

/-- Rust compares sums of squares scaled by the global maximum `s`; dividing by
`s > 0` (or every value being `0` when `s = 0`) makes that the same inequality as
on the unscaled global norms. -/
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

/-- With nonnegative tolerances, the per-plane test of `reduce_chunks` is
`SpectrumPlaneAccepted` of the global plane statistics. -/
theorem scaledEndpoint_iff_global_spec {absTol relTol : ℝ} (habs : 0 ≤ absTol) (hrel : 0 ≤ relTol)
    (walk : Walk ι) (tolFinite : Bool) (b k : ℕ) :
    PlaneOk H absTol relTol walk b (planeOfBin k) ↔
      SpectrumPlaneAccepted absTol relTol (globalPlane H walk tolFinite b k).maxIm
        (globalPlane H walk tolFinite b k).normRe (globalPlane H walk tolFinite b k).normIm := by
  simp only [SpectrumPlaneAccepted, globalPlane, PlaneOk, scaled_relative_iff]
  simp [habs, hrel, globalMaxIm_nonneg H, Real.sqrt_nonneg]

/-- With valid prepared tolerances (`0 < absTol`, `0 ≤ relTol`, both finite as
`prepare_boundary` checks) and a walk that reports only the planes of
`realLen`, all ranks accept exactly when the global statistics satisfy
`Spec.DistributedFft.SpectrumAccepted`. -/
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

/-- A non-finite prepared tolerance rejects on every rank as soon as there is a
batch to check; `B = 0` checks nothing and accepts, as in Rust. -/
theorem accepted_false_of_tol_nonfinite (walk : Walk ι) {B : ℕ} (realLen : ℕ) (absTol relTol : ℝ)
    (hB : 0 < B) : accepted H walk B realLen absTol relTol false = false := by
  refine collectiveValid_all_false H _ fun r _ => ?_
  have h := mt (reduceEndpointChunks_invalid_eq_false H walk B realLen absTol relTol false r).1
  simp only [Bool.not_eq_false] at h
  rw [h fun hall => by simpa [batchOk] using (hall 0 hB).2, Bool.not_true]

/-- Rank 0 reports `i`, rank 1 reports `200`, at DC of the only batch. -/
noncomputable def witnessWalk : Walk (Fin 2) := fun r _ =>
  [⟨0, if r = 0 then ⟨true, 0, 1⟩ else ⟨true, 200, 0⟩⟩]

/-- `absTol = 1/2`, `relTol = 1/100`, one plane: the global statistics accept
(`‖im‖ = 1 ≤ 1/100 · ‖re‖ = 2`) although rank 0's statistics alone would reject
(`max |im| = 1 > 1/2` and `‖re‖ = 0`). Acceptance is a property of the reduced
data, not of each rank's slice. -/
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

/-! ## `check_spectrum` -/

/-- What one rank brings to `check_spectrum`. -/
structure RankInput where
  stageOk : Bool
  data : ℕ → Value
  dataLen : ℕ
  localLen : ℕ
  stride : ℕ

/-- `prepared`: `batch_count * local_len == data.len()`, then the layout of one
batch slice, with `values_len = local_len` and `global_axis_start = 0`. -/
def prepared (B line realLen : ℕ) (x : RankInput) : Bool :=
  decide (B * x.localLen = x.dataLen) &&
    (parseBoundaryEndpointLayout x.localLen x.localLen line 0 x.stride realLen).isOk

/-- The endpoint visits of batch `b`'s slice as `(plane, value)`, for a rank
owning `[gas, gas + localAxisLen)` of the reduced axis. -/
def sliceWalk (localAxisLen gas realLen : ℕ) (x : RankInput) (b : ℕ) : List Entry :=
  (forEachBoundaryEndpointOffset x.localLen x.localLen localAxisLen gas x.stride realLen).1.map
    fun v => ⟨v.plane, x.data (b * x.localLen + v.offset)⟩

/-- The `walk` closure of `check_spectrum`, which owns the whole reduced axis. -/
def checkWalk (line realLen : ℕ) (x : RankInput) : ℕ → List Entry := sliceWalk line 0 realLen x

inductive Failure where
  | stage | preparation | invalidSpectrum
  deriving DecidableEq

/-- `check_spectrum` on rank `r`: stage-outcome agreement, preparation agreement,
then `reduce_chunks` and `accepted`. Rust gives the failing rank its own error and
its peers `CollectivePreconditionFailed`; only the failing step is modeled. -/
noncomputable def checkSpectrum (inputs : ι → RankInput) (B line realLen : ℕ) (absTol relTol : ℝ)
    (tolFinite : Bool) (r : ι) : Option Failure × List Event :=
  if collectiveValid (R := R) H fun s => (inputs s).stageOk then
    if collectiveValid (R := R) H fun s => prepared B line realLen (inputs s) then
      let walk : Walk ι := fun s => checkWalk line realLen (inputs s)
      (if accepted H walk B realLen absTol relTol tolFinite then none else some .invalidSpectrum,
        [.outcomeAgreement, .prepareAgreement] ++
          (reduceEndpointChunks H walk B realLen absTol relTol tolFinite r).trace ++ [.finalAgreement])
    else (some .preparation, [.outcomeAgreement, .prepareAgreement])
  else (some .stage, [.outcomeAgreement])

theorem mem_forEach_plane {valuesLen localLen localAxisLen gas stride realLen : ℕ} {v : Visit}
    (hv : v ∈ (forEachBoundaryEndpointOffset valuesLen localLen localAxisLen gas stride realLen).1) :
    v.plane < planeCount realLen := by
  unfold forEachBoundaryEndpointOffset at hv
  split at hv
  · simp at hv
  · simp at hv
  · next l h =>
    have hc : v ∈ candidateVisits localLen gas stride l := by
      dsimp only at hv
      split_ifs at hv
      · exact hv
      · exact (List.takeWhile_sublist _).subset hv
    obtain ⟨-, -, -, -, -, -, -, -, rfl⟩ := parse_eq_some h
    obtain ⟨_, -, _, -, plane, hp, _, -, -, -, rfl⟩ := mem_candidateVisits.1 hc
    exact hp

/-- After both entry agreements every rank runs the same `2 * ⌈B / 1024⌉ + 3`
collectives, and the result is `SpectrumAccepted` of the global statistics. -/
theorem checkSpectrum_agreed {inputs : ι → RankInput} {B line realLen : ℕ} {absTol relTol : ℝ}
    {tolFinite : Bool} (r : ι)
    (hstage : collectiveValid (R := R) H (fun s => (inputs s).stageOk) = true)
    (hprep : collectiveValid (R := R) H (fun s => prepared B line realLen (inputs s)) = true) :
    (checkSpectrum H inputs B line realLen absTol relTol tolFinite r).2 =
        [.outcomeAgreement, .prepareAgreement] ++ endpointTrace B ∧
      (0 < realLen → 0 < absTol → 0 ≤ relTol → tolFinite = true →
        ((checkSpectrum H inputs B line realLen absTol relTol tolFinite r).1 = none ↔
          SpectrumAccepted realLen B absTol relTol fun b k =>
            globalPlane H (fun s => checkWalk line realLen (inputs s)) tolFinite b k)) := by
  simp only [checkSpectrum, hstage, hprep, ↓reduceIte]
  refine ⟨?_, fun hreal habs hrel htol => ?_⟩
  · rw [List.append_assoc, (reduceEndpointChunks_collective_trace H _ _ _ _ _ _ r).1]
  · rw [← reduceEndpointChunks_accepted_iff H hreal habs hrel htol]
    · split_ifs with h <;> simp [h]
    · intro s _ b _ e he
      obtain ⟨v, hv, rfl⟩ := List.mem_map.1 he
      exact mem_forEach_plane hv

/-- A rank whose shard is empty (`local_len = 0`, hence `values_len = 0`) parses
to `none`, passes preparation, visits nothing, and still runs every collective:
`2 * ⌈B / 1024⌉ + 1` in the reduction and final agreement, which is more than
the single final agreement of `B = 0` (`endpointTrace_zero`) when `B > 0`. -/
theorem forEachBoundaryEndpointOffset_empty_shard {inputs : ι → RankInput}
    {B line realLen : ℕ} {absTol relTol : ℝ} {tolFinite : Bool} (r : ι)
    (hlen : (inputs r).localLen = 0) (hdata : (inputs r).dataLen = 0)
    (hstage : collectiveValid (R := R) H (fun s => (inputs s).stageOk) = true)
    (hprep : collectiveValid (R := R) H (fun s => prepared B line realLen (inputs s)) = true) :
    parseBoundaryEndpointLayout 0 0 line 0 (inputs r).stride realLen = .ok none ∧
      forEachBoundaryEndpointOffset 0 0 line 0 (inputs r).stride realLen = ([], true) ∧
      prepared B line realLen (inputs r) = true ∧
      (∀ b, checkWalk line realLen (inputs r) b = []) ∧
      (checkSpectrum H inputs B line realLen absTol relTol tolFinite r).2 =
        [.outcomeAgreement, .prepareAgreement] ++ endpointTrace B ∧
      (endpointTrace B).length = 2 * chunkCount endpointBatchChunk B + 1 := by
  have hparse : parseBoundaryEndpointLayout 0 0 line 0 (inputs r).stride realLen = .ok none := by
    simp [parseBoundaryEndpointLayout]
  have hwalk : forEachBoundaryEndpointOffset 0 0 line 0 (inputs r).stride realLen = ([], true) := by
    simp [forEachBoundaryEndpointOffset, hparse]
  refine ⟨hparse, hwalk, ?_, fun b => ?_, (checkSpectrum_agreed H r hstage hprep).1,
    (reduceEndpointChunks_collective_trace H (fun _ _ => []) B realLen absTol relTol tolFinite r).2⟩
  · simp [prepared, hlen, hdata, hparse, Except.isOk, Except.toBool]
  · simp [checkWalk, sliceWalk, hlen, hwalk]

/-! ## Visit coverage of `check_spectrum` -/

inductive Pass where
  | max | sum
  deriving DecidableEq, Repr

/-- One rank's visits in `reduce_chunks` call order: per chunk the MAX pass, then
the SUM pass, each walking the slice of every batch in the chunk. Offsets are
into the whole buffer. -/
def checkVisitTrace (line realLen B localLen stride : ℕ) : List (Pass × Visit) :=
  let slice := fun b => (forEachBoundaryEndpointOffset localLen localLen line 0 stride realLen).1.map
    fun v => { v with offset := b * localLen + v.offset }
  (List.range (chunkCount endpointBatchChunk B)).flatMap fun c =>
    ((chunkBatches B c).flatMap fun b => (slice b).map (.max, ·)) ++
      ((chunkBatches B c).flatMap fun b => (slice b).map (.sum, ·))

theorem count_map_pair {α : Type} [DecidableEq α] (p q : Pass) (v : α) (L : List α) :
    (L.map (q, ·)).count (p, v) = if q = p then L.count v else 0 := by
  split_ifs with h
  · subst h
    exact List.count_map_of_injective _ _ (fun a b h => (Prod.mk.inj h).2) v
  · refine List.count_eq_zero.2 fun hm => ?_
    obtain ⟨w, -, hw⟩ := List.mem_map.1 hm
    exact h (Prod.mk.inj hw).1

theorem count_map_snd {α : Type} [DecidableEq α] (t : List (Pass × α)) (v : α) :
    (t.map Prod.snd).count v = t.count (.max, v) + t.count (.sum, v) := by
  induction t with
  | nil => simp
  | cons e t ih =>
    obtain ⟨q, w⟩ := e
    cases q <;> by_cases h : w = v <;> simp [ih, h] <;> omega

/-- Each pass visits what one walk of the whole buffer would. -/
theorem checkVisitTrace_count (line realLen B localLen stride : ℕ) (p : Pass) (v : Visit) :
    (checkVisitTrace line realLen B localLen stride).count (p, v) =
      ((List.range B).flatMap fun b =>
        (forEachBoundaryEndpointOffset localLen localLen line 0 stride realLen).1.map
          fun w => { w with offset := b * localLen + w.offset }).count v := by
  unfold checkVisitTrace
  rw [List.count_flatMap, ← chunks_partition_batches B, List.flatMap_assoc, List.count_flatMap]
  congr 1
  refine List.map_congr_left fun c _ => ?_
  simp only [Function.comp, List.count_append, ← List.map_flatMap, count_map_pair]
  cases p <;> simp

theorem parse_mul {localLen A gas stride realLen B : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout localLen localLen A gas stride realLen = .ok (some l))
    (hB : 0 < B) :
    parseBoundaryEndpointLayout (B * localLen) localLen A gas stride realLen =
      .ok (some (layoutOf (B * localLen) localLen A gas stride realLen)) := by
  obtain ⟨-, hl, hA, hs, hr, -, hax, hm, -⟩ := parse_eq_some h
  have hBl : B * localLen ≠ 0 := Nat.mul_ne_zero (by omega) (by omega)
  simp [parseBoundaryEndpointLayout, hBl, hm, Nat.mul_mod_left, not_lt.2 hax]
  omega

/-- The per-slice walks of `check_spectrum`, concatenated, are one walk of the
whole `B * local_len` buffer. -/
theorem forEach_slices {localLen A gas stride realLen B : ℕ} {l : Layout}
    (h : parseBoundaryEndpointLayout localLen localLen A gas stride realLen = .ok (some l))
    (hB : 0 < B) :
    ((List.range B).flatMap fun b =>
      (forEachBoundaryEndpointOffset localLen localLen A gas stride realLen).1.map
        fun w => { w with offset := b * localLen + w.offset }) =
      (forEachBoundaryEndpointOffset (B * localLen) localLen A gas stride realLen).1 := by
  obtain ⟨-, hl, -, -, -, -, -, -, rfl⟩ := parse_eq_some h
  rw [forEach_eq_candidates h, forEach_eq_candidates (parse_mul h hB)]
  simp only [candidateVisits, layoutOf, Nat.div_self hl, Nat.mul_div_cancel _ hl, sliceVisits]
  simp
  rfl

/-- `check_spectrum` covers the whole reduced axis (`global_axis_start = 0`,
`local_axis_len = real_len / 2 + 1`): every batch, transverse coordinate and
constrained bin is visited once in the MAX pass, once in the SUM pass, hence
twice in total, and every visit is a constrained bin at its own offset. -/
theorem checkSpectrum_full_axis_coverage {B realLen : ℕ} {x : RankInput}
    (hlen : 0 < x.localLen) (hprep : prepared B (realLen / 2 + 1) realLen x = true)
    {b outer inner k : ℕ} (hb : b < B)
    (houter : outer < x.localLen / ((realLen / 2 + 1) * x.stride)) (hinner : inner < x.stride)
    (hk : IsConstrainedEndpoint realLen k) :
    let t := checkVisitTrace (realLen / 2 + 1) realLen B x.localLen x.stride
    let v : Visit :=
      ⟨b * x.localLen + (outer * ((realLen / 2 + 1) * x.stride) + k * x.stride + inner), k,
        planeOfBin k⟩
    t.count (.max, v) = 1 ∧ t.count (.sum, v) = 1 ∧ (t.map Prod.snd).count v = 2 ∧
      ∀ e ∈ t, IsConstrainedEndpoint realLen e.2.k ∧ e.2.plane = planeOfBin e.2.k ∧
        ∃ b' < B, ∃ o < x.localLen / ((realLen / 2 + 1) * x.stride), ∃ i < x.stride,
          e.2.offset = b' * x.localLen + (o * ((realLen / 2 + 1) * x.stride) + e.2.k * x.stride + i) := by
  intro t v
  have hB : 0 < B := by omega
  have hok := (Bool.and_eq_true_iff.1 hprep).2
  obtain ⟨l, hl⟩ : ∃ l, parseBoundaryEndpointLayout x.localLen x.localLen (realLen / 2 + 1) 0
      x.stride realLen = .ok (some l) := by
    cases hpar : parseBoundaryEndpointLayout x.localLen x.localLen (realLen / 2 + 1) 0 x.stride realLen with
    | error e => simp [hpar, Except.isOk, Except.toBool] at hok
    | ok o =>
      cases o with
      | none =>
        unfold parseBoundaryEndpointLayout at hpar
        split_ifs at hpar <;> first | omega | cases hpar
      | some l => exact ⟨l, rfl⟩
  have hcount : ∀ p w, t.count (p, w) =
      (forEachBoundaryEndpointOffset (B * x.localLen) x.localLen (realLen / 2 + 1) 0 x.stride
        realLen).1.count w := fun p w => by
    rw [checkVisitTrace_count, forEach_slices hl hB]
  obtain ⟨-, -, -, -, -, hmem, hexact⟩ := forEachBoundaryEndpointOffset_nonempty_exact (parse_mul hl hB)
  have hv : (forEachBoundaryEndpointOffset (B * x.localLen) x.localLen (realLen / 2 + 1) 0 x.stride
      realLen).1.count v = 1 := by
    have hkle : k < realLen / 2 + 1 := by unfold IsConstrainedEndpoint at hk; omega
    have := hexact b (by simp [layoutOf, Nat.mul_div_cancel _ hlen, hb]) outer houter inner hinner k hk
    simpa [layoutOf, hkle] using this
  refine ⟨by rw [hcount, hv], by rw [hcount, hv], by rw [count_map_snd, hcount, hcount, hv], ?_⟩
  intro e he
  have hpos := List.count_pos_iff.2 he
  rw [show e = (e.1, e.2) from rfl, hcount] at hpos
  obtain ⟨-, hc, -, -, hpl, b', hb', o, ho, i, hi, hoff⟩ := hmem e.2 (List.count_pos_iff.1 hpos)
  simp only [layoutOf, Nat.mul_div_cancel _ hlen, Nat.sub_zero] at hb' ho hoff
  exact ⟨hc, hpl, b', hb', o, ho, i, hi, hoff⟩

/-- `check_spectrum`'s own layout (the whole reduced axis, any transverse
layout that tiles the slice) is prepared, so the hypotheses of
`checkSpectrum_full_axis_coverage` hold in production. -/
theorem prepared_full_axis {B realLen : ℕ} {x : RankInput} (hdata : B * x.localLen = x.dataLen)
    (hlen : 0 < x.localLen) (hs : 0 < x.stride) (hr : 0 < realLen)
    (hdvd : (realLen / 2 + 1) * x.stride ∣ x.localLen) :
    prepared B (realLen / 2 + 1) realLen x = true := by
  have hm := Nat.mod_eq_zero_of_dvd hdvd
  simp [prepared, hdata, parseBoundaryEndpointLayout, hm, Except.isOk, Except.toBool,
    Nat.pos_iff_ne_zero.1 hlen, Nat.pos_iff_ne_zero.1 hs, Nat.pos_iff_ne_zero.1 hr]

/-- `B = 0` or `local_len = 0`: nothing is visited. -/
theorem checkVisitTrace_eq_nil {line realLen B localLen stride : ℕ} (h : B = 0 ∨ localLen = 0) :
    checkVisitTrace line realLen B localLen stride = [] := by
  rcases h with rfl | rfl
  · simp [checkVisitTrace, chunkCount, endpointBatchChunk]
  · simp [checkVisitTrace, forEachBoundaryEndpointOffset, parseBoundaryEndpointLayout]

/-- `real_len = 1`, one batch, one transverse point: offset `0` is visited by the
MAX pass and again by the SUM pass. -/
theorem checkVisitTrace_witness :
    checkVisitTrace 1 1 1 1 1 = [(.max, ⟨0, 0, 0⟩), (.sum, ⟨0, 0, 0⟩)] := by decide

/-! ## The ranks' walks cover the global endpoint plane -/

section Cover

variable {T : Type} [DecidableEq T]

/-- Every point of `S` occurs in exactly one rank's list, once, and no other
point occurs. -/
def Partitions (pts : ι → List T) (S : Finset T) : Prop :=
  ∀ t, ∑ r ∈ R, (pts r).count t = if t ∈ S then 1 else 0

theorem foldr_max_cases (l : List ℝ) : l.foldr max 0 = 0 ∨ ∃ x ∈ l, l.foldr max 0 = x := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.foldr_cons]
    rcases le_total a (l.foldr max 0) with h | h
    · rw [max_eq_right h]
      rcases ih with h0 | ⟨x, hx, hx'⟩
      · exact Or.inl h0
      · exact Or.inr ⟨x, List.mem_cons_of_mem _ hx, hx'⟩
    · exact Or.inr ⟨a, List.mem_cons_self, max_eq_left h⟩

theorem sum_map_eq_sum_count (l : List T) (h : T → ℝ) {U : Finset T} (hU : ∀ t ∈ l, t ∈ U) :
    (l.map h).sum = ∑ t ∈ U, (l.count t : ℝ) * h t := by
  rw [Finset.sum_list_map_count]
  simp only [nsmul_eq_mul]
  exact Finset.sum_subset (fun t ht => hU t (List.mem_toFinset.1 ht)) fun t _ ht => by
    simp [List.count_eq_zero.2 (fun hm => ht (List.mem_toFinset.2 hm))]

/-- A partition turns the SUM all-reduce of per-rank list sums into one sum over
the plane. -/
theorem partition_sum {pts : ι → List T} {S : Finset T} (hp : Partitions (R := R) pts S)
    (h : T → ℝ) : ∑ r ∈ R, ((pts r).map h).sum = ∑ t ∈ S, h t := by
  let U := S ∪ R.biUnion fun r => (pts r).toFinset
  have hU : ∀ r ∈ R, ∀ t ∈ pts r, t ∈ U := fun r hr t ht =>
    Finset.mem_union_right _ (Finset.mem_biUnion.2 ⟨r, hr, List.mem_toFinset.2 ht⟩)
  rw [Finset.sum_congr rfl fun r hr => sum_map_eq_sum_count (pts r) h (hU r hr), Finset.sum_comm]
  unfold Partitions at hp
  simp only [← Finset.sum_mul, ← Nat.cast_sum, hp]
  simp only [Nat.cast_ite, Nat.cast_one, Nat.cast_zero, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_ite_mem, Finset.union_inter_cancel_left]

theorem partition_mem {pts : ι → List T} {S : Finset T} (hp : Partitions (R := R) pts S) {t : T} :
    t ∈ S ↔ ∃ r ∈ R, t ∈ pts r := by
  constructor
  · intro ht
    have h1 := hp t
    simp only [ht, ↓reduceIte] at h1
    obtain ⟨r, hr, hc⟩ := Finset.exists_ne_zero_of_sum_ne_zero (h1 ▸ one_ne_zero)
    exact ⟨r, hr, List.count_pos_iff.1 (Nat.pos_of_ne_zero hc)⟩
  · rintro ⟨r, hr, ht⟩
    by_contra hS
    have h1 := hp t
    simp only [hS, ↓reduceIte] at h1
    have := Finset.single_le_sum (f := fun r => (pts r).count t) (fun _ _ => Nat.zero_le _) hr
    have := List.count_pos_iff.2 ht
    omega

/-- A partition turns the MAX all-reduce of per-rank maxima (each from `0`) into
the maximum over the plane, attained when the plane is nonempty. -/
theorem partition_max {pts : ι → List T} {S : Finset T} (hp : Partitions (R := R) pts S)
    (h : T → ℝ) (hnn : ∀ t, 0 ≤ h t) :
    (∀ t ∈ S, h t ≤ R.sup' H fun r => ((pts r).map h).foldr max 0) ∧
      (S.Nonempty → ∃ t ∈ S, h t = R.sup' H fun r => ((pts r).map h).foldr max 0) := by
  refine ⟨fun t ht => ?_, fun ⟨t₀, ht₀⟩ => ?_⟩
  · obtain ⟨r, hr, htr⟩ := (partition_mem hp).1 ht
    exact (le_foldr_max (List.mem_map_of_mem htr)).trans
      (Finset.le_sup' (fun r => ((pts r).map h).foldr max 0) hr)
  · obtain ⟨r, hr, hmax⟩ := Finset.exists_mem_eq_sup' H fun r => ((pts r).map h).foldr max 0
    rw [hmax]
    rcases foldr_max_cases ((pts r).map h) with h0 | ⟨x, hx, hx'⟩
    · rw [h0]
      refine ⟨t₀, ht₀, le_antisymm ?_ (hnn t₀)⟩
      have := (le_foldr_max (List.mem_map_of_mem ((partition_mem hp).1 ht₀).choose_spec.2)).trans
        (Finset.le_sup' (fun r => ((pts r).map h).foldr max 0) ((partition_mem hp).1 ht₀).choose_spec.1)
      rwa [hmax, h0] at this
    · obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hx
      exact ⟨t, (partition_mem hp).2 ⟨r, hr, ht⟩, hx'.symm⟩

/-- The points a rank visits at bin `k`: every transverse `(outer, inner)`,
mapped to a global point by `tr`, when the rank owns `k`. -/
def ownedPoints (localAxisLen gas outerCount stride : ℕ) (tr : ℕ → ℕ → T) (k : ℕ) : List T :=
  if gas ≤ k ∧ k < gas + localAxisLen then
    (List.range outerCount).flatMap fun o => (List.range stride).map (tr o)
  else []

theorem endpointBin_planeOfBin {realLen k : ℕ} (hk : IsConstrainedEndpoint realLen k) :
    planeOfBin k < planeCount realLen ∧ endpointBin (realLen / 2 + 1) (planeOfBin k) = k := by
  have hr : 0 < realLen := by unfold IsConstrainedEndpoint at hk; omega
  obtain ⟨q, hq, rfl⟩ := (isConstrainedEndpoint_iff hr).1 hk
  rw [planeOfBin_endpointBin hr hq]
  exact ⟨hq, rfl⟩

theorem flatMap_range_ite {α : Type} (n q₀ : ℕ) (f : ℕ → List α) :
    (List.range n).flatMap (fun q => if q = q₀ then f q else []) = if q₀ < n then f q₀ else [] := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, ih, List.flatMap_singleton]
    by_cases h : n = q₀
    · subst h; simp
    · by_cases h' : q₀ < n
      · simp [h, h', show q₀ < n + 1 by omega]
      · simp [h, h', show ¬ q₀ < n + 1 by omega]

omit [DecidableEq T] in
/-- The values one rank reports for plane `planeOfBin k` are its owned points'
values, in walk order. -/
theorem sliceWalk_plane_values {x : RankInput} {A gas realLen k b : ℕ} {l : Layout}
    (tr : ℕ → ℕ → T) (val : T → Value)
    (h : parseBoundaryEndpointLayout x.localLen x.localLen A gas x.stride realLen = .ok (some l))
    (hk : IsConstrainedEndpoint realLen k)
    (hdata : gas ≤ k → k < gas + A → ∀ o < x.localLen / (A * x.stride), ∀ i < x.stride,
      x.data (b * x.localLen + (o * (A * x.stride) + (k - gas) * x.stride + i)) = val (tr o i)) :
    ((sliceWalk A gas realLen x b).filter fun e => e.plane = planeOfBin k).map (·.value) =
      (ownedPoints A gas (x.localLen / (A * x.stride)) x.stride tr k).map val := by
  obtain ⟨hq, hbin⟩ := endpointBin_planeOfBin hk
  rw [sliceWalk, forEach_eq_candidates h]
  obtain ⟨-, hl, -, -, -, -, -, -, rfl⟩ := parse_eq_some h
  simp only [candidateVisits, sliceVisits, outerVisits, layoutOf, Nat.div_self hl, List.range_one,
    List.flatMap_singleton, zero_mul, zero_add, List.map_flatMap, List.filter_flatMap]
  unfold ownedPoints
  split_ifs with hown
  · rw [List.map_flatMap]
    refine List.flatMap_congr fun o ho => ?_
    rw [List.map_map, List.flatMap_congr (g := fun q =>
      if q = planeOfBin k then (List.range x.stride).map (val ∘ tr o) else []), flatMap_range_ite]
    · simp only [hq, ↓reduceIte]
    intro q _
    by_cases hqk : q = planeOfBin k
    · subst hqk
      have hc : ¬(k < gas ∨ gas + A ≤ k) := by omega
      simp only [hbin, hc, ↓reduceIte, List.map_map, List.filter_map, Function.comp_def, decide_true, List.filter_true]
      refine List.map_congr_left fun i hi => ?_
      exact hdata hown.1 hown.2 o (List.mem_range.1 ho) i (List.mem_range.1 hi)
    · split_ifs <;> simp [List.filter_map, Function.comp_def, hqk]
  · simp only [List.map_nil, List.flatMap_eq_nil_iff, List.mem_range]
    intro o _ q _
    by_cases hqk : q = planeOfBin k
    · subst hqk
      have hc : k < gas ∨ gas + A ≤ k := by omega
      simp [hbin, hc]
    · split_ifs <;> simp [List.filter_map, Function.comp_def, hqk]

omit [DecidableEq T] in
theorem finiteAt_of_plane_values {es : List Entry} {p : ℕ} {pts : List T} {val : T → Value}
    (hfin : ∀ t, (val t).finite = true)
    (h : ((es.filter fun e => e.plane = p).map (·.value)) = pts.map val) : finiteAt es p = pts.map val := by
  rw [← h, finiteAt]
  have : ∀ e ∈ es.filter (fun e => e.plane = p), e.value.finite = true := by
    intro e he
    have : e.value ∈ pts.map val := h ▸ List.mem_map_of_mem he
    obtain ⟨t, -, ht⟩ := List.mem_map.1 this
    exact ht ▸ hfin t
  rw [show es.filter (fun e => decide (e.plane = p ∧ e.value.finite = true)) =
      (es.filter fun e => e.plane = p).filter (·.value.finite) by
    rw [List.filter_filter]
    congr 1
    funext e
    cases e.value.finite <;> simp, List.filter_eq_self.2 this]

/-- Rank `r` owns `[gas r, gas r + A r)` of the reduced axis and maps its
transverse coordinate `(outer, inner)` at bin `k` to the global point
`tr r k outer inner`; `hdata` says its buffer holds the global value `val b` of
that point. If, for every constrained bin `k`, the ranks' owned points
partition the global plane `S k` (`hpart`), then the reduced statistics of
`reduce_chunks` are exactly the statistics of `val b` over `S k`: the MAX
all-reduce bounds and attains `|im|`, and the SUM all-reduces are the global
norms. The partition is a hypothesis about the distribution, not proved here. -/
theorem rankWalks_cover_plane (inputs : ι → RankInput) (A gas : ι → ℕ) (realLen : ℕ)
    (tr : ι → ℕ → ℕ → ℕ → T) (S : ℕ → Finset T) (val : ℕ → T → Value) (tolFinite : Bool)
    (hparse : ∀ r ∈ R, ∃ l, parseBoundaryEndpointLayout (inputs r).localLen (inputs r).localLen
      (A r) (gas r) (inputs r).stride realLen = .ok (some l))
    (hdata : ∀ r ∈ R, ∀ b k, IsConstrainedEndpoint realLen k → gas r ≤ k → k < gas r + A r →
      ∀ o < (inputs r).localLen / (A r * (inputs r).stride), ∀ i < (inputs r).stride,
        (inputs r).data (b * (inputs r).localLen +
          (o * (A r * (inputs r).stride) + (k - gas r) * (inputs r).stride + i)) = val b (tr r k o i))
    (hpart : ∀ k, IsConstrainedEndpoint realLen k → Partitions (R := R) (fun r =>
      ownedPoints (A r) (gas r) ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride
        (tr r k) k) (S k))
    {b k : ℕ} (hk : IsConstrainedEndpoint realLen k) (hfin : ∀ t, (val b t).finite = true) :
    let stats := globalPlane H (fun r => sliceWalk (A r) (gas r) realLen (inputs r)) tolFinite b k
    (∀ t ∈ S k, |(val b t).im| ≤ stats.maxIm) ∧
      ((S k).Nonempty → ∃ t ∈ S k, |(val b t).im| = stats.maxIm) ∧
      stats.normRe = √(∑ t ∈ S k, (val b t).re ^ 2) ∧
      stats.normIm = √(∑ t ∈ S k, (val b t).im ^ 2) := by
  intro stats
  have hfa : ∀ r ∈ R, finiteAt (sliceWalk (A r) (gas r) realLen (inputs r) b) (planeOfBin k) =
      (ownedPoints (A r) (gas r) ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride
        (tr r k) k).map (val b) := fun r hr =>
    finiteAt_of_plane_values hfin <| sliceWalk_plane_values (tr r k) (val b)
      (hparse r hr).choose_spec hk fun h1 h2 => hdata r hr b k hk h1 h2
  have hmax : stats.maxIm = R.sup' H fun r => ((ownedPoints (A r) (gas r)
      ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride (tr r k) k).map
        fun t => |(val b t).im|).foldr max 0 := by
    simp only [stats, globalPlane, globalMaxIm, localMaxIm]
    exact Finset.sup'_congr H rfl fun r hr => by rw [hfa r hr, List.map_map]; rfl
  have hsum : ∀ f : Value → ℝ, sumSq (R := R) f (fun r => sliceWalk (A r) (gas r) realLen (inputs r))
      b (planeOfBin k) = ∑ t ∈ S k, f (val b t) ^ 2 := fun f => by
    rw [sumSq, ← partition_sum (hpart k hk) fun t => f (val b t) ^ 2]
    exact Finset.sum_congr rfl fun r hr => by rw [hfa r hr, List.map_map]; rfl
  obtain ⟨h1, h2⟩ := partition_max H (hpart k hk) (fun t => |(val b t).im|) fun t => abs_nonneg _
  refine ⟨hmax ▸ h1, hmax ▸ h2, ?_, ?_⟩
  · simp only [stats, globalPlane, hsum]
  · simp only [stats, globalPlane, hsum]

/-- The ranks' reduced-axis ranges partition `[0, real_len / 2 + 1)` and they
share one transverse layout (`outerCount = oc`, `stride = s`), as in the Rust
partial-axis test. Then each constrained bin's plane, the points
`(k, outer, inner)`, is partitioned by the ranks' owned points. -/
theorem axisSplit_partitions (inputs : ι → RankInput) (A gas : ι → ℕ) {realLen oc s k : ℕ}
    (hoc : ∀ r ∈ R, (inputs r).localLen / (A r * (inputs r).stride) = oc)
    (hs : ∀ r ∈ R, (inputs r).stride = s)
    (hax : ∀ k < realLen / 2 + 1, (R.filter fun r => gas r ≤ k ∧ k < gas r + A r).card = 1)
    (hk : IsConstrainedEndpoint realLen k) :
    Partitions (R := R) (fun r => ownedPoints (A r) (gas r)
      ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride (fun o i => (k, o, i)) k)
      ({k} ×ˢ (Finset.range oc ×ˢ Finset.range s)) := by
  intro t
  have hkl : k < realLen / 2 + 1 := by unfold IsConstrainedEndpoint at hk; omega
  let L := (List.range oc).flatMap fun o => (List.range s).map fun i => (k, o, i)
  have hL : L.count t = if t ∈ {k} ×ˢ (Finset.range oc ×ˢ Finset.range s) then 1 else 0 := by
    have hmem : t ∈ L ↔ t ∈ {k} ×ˢ (Finset.range oc ×ˢ Finset.range s) := by
      obtain ⟨k', o, i⟩ := t
      simp only [L, List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq, Finset.mem_product,
        Finset.mem_singleton, Finset.mem_range]
      constructor
      · rintro ⟨o', ho, i', hi, rfl, rfl, rfl⟩
        exact ⟨rfl, ho, hi⟩
      · rintro ⟨rfl, ho, hi⟩
        exact ⟨o, ho, i, hi, rfl, rfl, rfl⟩
    have hnd : L.Nodup := by
      have : L = (List.range oc ×ˢ List.range s).map (Prod.mk k) := by
        show _ = List.map (Prod.mk k) (List.product _ _)
        rw [List.product, List.map_flatMap]
        simp [L, List.map_map, Function.comp_def]
      rw [this]
      exact (List.Nodup.product List.nodup_range List.nodup_range).map (Prod.mk_right_injective k)
    split_ifs with h
    · exact List.count_eq_one_of_mem hnd (hmem.2 h)
    · exact List.count_eq_zero.2 fun h' => h (hmem.1 h')
  rw [Finset.sum_congr rfl fun r hr => show (ownedPoints (A r) (gas r)
      ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride (fun o i => (k, o, i)) k).count t
      = if gas r ≤ k ∧ k < gas r + A r then L.count t else 0 by
    unfold ownedPoints
    rw [hoc r hr, hs r hr]
    split_ifs <;> simp [L]]
  rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const_zero, hax k hkl, one_smul, add_zero, hL]

/-- `rankWalks_cover_plane` for ranks that split the reduced axis: the reduced
statistics of bin `k` are those of all `oc * s` transverse points of the bin. -/
theorem axisSplit_cover_plane (inputs : ι → RankInput) (A gas : ι → ℕ) {realLen oc s : ℕ}
    (val : ℕ → ℕ × ℕ × ℕ → Value) (tolFinite : Bool)
    (hoc : ∀ r ∈ R, (inputs r).localLen / (A r * (inputs r).stride) = oc)
    (hs : ∀ r ∈ R, (inputs r).stride = s)
    (hax : ∀ k < realLen / 2 + 1, (R.filter fun r => gas r ≤ k ∧ k < gas r + A r).card = 1)
    (hparse : ∀ r ∈ R, ∃ l, parseBoundaryEndpointLayout (inputs r).localLen (inputs r).localLen
      (A r) (gas r) (inputs r).stride realLen = .ok (some l))
    (hdata : ∀ r ∈ R, ∀ b k, IsConstrainedEndpoint realLen k → gas r ≤ k → k < gas r + A r →
      ∀ o < (inputs r).localLen / (A r * (inputs r).stride), ∀ i < (inputs r).stride,
        (inputs r).data (b * (inputs r).localLen +
          (o * (A r * (inputs r).stride) + (k - gas r) * (inputs r).stride + i)) = val b (k, o, i))
    {b k : ℕ} (hk : IsConstrainedEndpoint realLen k) (hfin : ∀ t, (val b t).finite = true) :
    let stats := globalPlane H (fun r => sliceWalk (A r) (gas r) realLen (inputs r)) tolFinite b k
    (∀ o < oc, ∀ i < s, |(val b (k, o, i)).im| ≤ stats.maxIm) ∧
      (0 < oc → 0 < s → ∃ o < oc, ∃ i < s, |(val b (k, o, i)).im| = stats.maxIm) ∧
      stats.normRe = √(∑ o ∈ Finset.range oc, ∑ i ∈ Finset.range s, (val b (k, o, i)).re ^ 2) ∧
      stats.normIm = √(∑ o ∈ Finset.range oc, ∑ i ∈ Finset.range s, (val b (k, o, i)).im ^ 2) := by
  obtain ⟨h1, h2, h3, h4⟩ := rankWalks_cover_plane H inputs A gas realLen (fun _ k o i => (k, o, i))
    (fun k => {k} ×ˢ (Finset.range oc ×ˢ Finset.range s)) val tolFinite hparse hdata
    (fun _ hk => axisSplit_partitions inputs A gas hoc hs hax hk) hk hfin
  refine ⟨fun o ho i hi => h1 _ (by simp [ho, hi]), fun hoc hs => ?_, ?_, ?_⟩
  · obtain ⟨⟨k', o, i⟩, ht, he⟩ := h2 ⟨(k, 0, 0), by simp [hoc, hs]⟩
    simp only [Finset.mem_product, Finset.mem_singleton, Finset.mem_range] at ht
    obtain ⟨rfl, ho, hi⟩ := ht
    exact ⟨o, ho, i, hi, he⟩
  · rw [h3, Finset.sum_product, Finset.sum_singleton, Finset.sum_product]
  · rw [h4, Finset.sum_product, Finset.sum_singleton, Finset.sum_product]

/-- The two-rank split of the Rust partial-axis test satisfies the axis
partition hypothesis. -/
theorem axisSplit_witness :
    ∀ k < 6 / 2 + 1, (Finset.univ.filter fun r : Fin 2 => ![0, 2] r ≤ k ∧ k < ![0, 2] r + ![2, 2] r).card = 1 := by
  decide

/-- The hypotheses of `axisSplit_cover_plane` hold for the two-rank split of
`real_len = 6` (rank 0 owns DC, rank 1 Nyquist, every value `i`): both
constrained bins reduce to `max |im| = 1` and `‖im‖ = √2`, although each rank
sees only one of them. -/
theorem axisSplit_cover_witness :
    let inputs : Fin 2 → RankInput := fun _ => ⟨true, fun _ => ⟨true, 0, 1⟩, 4, 4, 2⟩
    let gas : Fin 2 → ℕ := ![0, 2]
    ∀ k, IsConstrainedEndpoint 6 k →
      (globalPlane (R := Finset.univ) Finset.univ_nonempty
        (fun r => sliceWalk 2 (gas r) 6 (inputs r)) true 0 k).maxIm = 1 ∧
      (globalPlane (R := Finset.univ) Finset.univ_nonempty
        (fun r => sliceWalk 2 (gas r) 6 (inputs r)) true 0 k).normIm = √2 := by
  intro inputs gas k hk
  obtain ⟨-, h2, -, h4⟩ := axisSplit_cover_plane (R := Finset.univ) Finset.univ_nonempty inputs
    (fun _ => 2) gas (realLen := 6) (oc := 1) (s := 2) (fun _ _ => ⟨true, 0, 1⟩) true
    (fun _ _ => by decide) (fun _ _ => rfl) (by decide)
    (fun r _ => ⟨layoutOf 4 4 2 (gas r) 2 6, by fin_cases r <;> decide⟩)
    (fun _ _ _ _ _ _ _ _ _ _ _ => rfl) (b := 0) hk fun _ => rfl
  obtain ⟨o, -, i, -, he⟩ := h2 one_pos two_pos
  refine ⟨by simpa using he.symm, ?_⟩
  rw [h4]
  norm_num

/-- The Spec's global plane of bin `k` on axis `a`. -/
def planePoints {N : ℕ} (full : Coord N) (a : Fin N) (k : ℕ) : Finset (Coord N) :=
  (Fintype.piFinset fun i => Finset.range (full i)).filter fun g => g a = k

/-- Refinement of `Spec.DistributedFft.BoundaryStatistics`: when the ranks'
buffers hold the post-transverse boundary values (`hval`, `hdata`) and their
owned points partition every constrained global plane (`hpart`), the reduced
statistics of `reduce_chunks` are the Spec's per-plane statistics, so
`reduceEndpointChunks_accepted_iff` decides `SpectrumAccepted` of the Spec's
planes. -/
theorem rankWalks_boundaryStatistics {N : ℕ} (p : Plan N) (a : Fin N) (norm : FftNorm)
    (input : Fin p.extra.prod → Field N) (inputs : ι → RankInput) (A gas : ι → ℕ)
    (tr : ι → ℕ → ℕ → ℕ → Coord N) (val : ℕ → Coord N → Value) (tolFinite : Bool)
    (hfull : ∀ i, 0 < p.full i)
    (hval : ∀ (b : Fin p.extra.prod) g,
      val b g = ⟨true, (boundaryValues p norm (input b) g).re, (boundaryValues p norm (input b) g).im⟩)
    (hparse : ∀ r ∈ R, ∃ l, parseBoundaryEndpointLayout (inputs r).localLen (inputs r).localLen
      (A r) (gas r) (inputs r).stride (p.full a) = .ok (some l))
    (hdata : ∀ r ∈ R, ∀ b k, IsConstrainedEndpoint (p.full a) k → gas r ≤ k → k < gas r + A r →
      ∀ o < (inputs r).localLen / (A r * (inputs r).stride), ∀ i < (inputs r).stride,
        (inputs r).data (b * (inputs r).localLen +
          (o * (A r * (inputs r).stride) + (k - gas r) * (inputs r).stride + i)) = val b (tr r k o i))
    (hpart : ∀ k, IsConstrainedEndpoint (p.full a) k → Partitions (R := R) (fun r =>
      ownedPoints (A r) (gas r) ((inputs r).localLen / (A r * (inputs r).stride)) (inputs r).stride
        (tr r k) k) (planePoints p.full a k)) :
    BoundaryStatistics p a norm input fun b k =>
      globalPlane H (fun r => sliceWalk (A r) (gas r) (p.full a) (inputs r)) tolFinite b k := by
  intro b k hk _
  obtain ⟨h1, h2, h3, h4⟩ := rankWalks_cover_plane H inputs A gas (p.full a) tr (planePoints p.full a)
    val tolFinite hparse hdata hpart (b := b.val) hk fun t => by rw [hval]
  have hka : k < p.full a := by unfold IsConstrainedEndpoint at hk; omega
  have hmem : ∀ g, g ∈ planePoints p.full a k ↔ g a = k ∧ ∀ i, g i < p.full i := fun g => by
    simp [planePoints, Fintype.mem_piFinset, and_comm]
  have hne : (planePoints p.full a k).Nonempty :=
    ⟨fun i => if i = a then k else 0, (hmem _).2 ⟨by simp, fun i => by split_ifs with h <;> simp [h, hka, hfull]⟩⟩
  refine ⟨planePoints p.full a k, hmem, fun g hg => ?_, ?_, ?_, ?_⟩
  · simpa [hval] using h1 g hg
  · obtain ⟨g, hg, he⟩ := h2 hne
    exact ⟨g, hg, by simpa [hval] using he⟩
  · simpa [hval] using h3
  · simpa [hval] using h4

end Cover

end PencilSpec.Algorithm.SpectrumValidation
