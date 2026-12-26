import PencilSpec.Spec.Fft.DistributedFft
import PencilSpec.Algorithm.Array.Preflight

/-! The C2R boundary endpoint layout and walk of `pencil-fft`. -/
namespace PencilSpec.Algorithm.Fft.SpectrumValidation.Boundary

open PencilSpec.Spec.Fft.FftApi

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

/-- `parse_boundary_endpoint_layout`. Rust's `line_block == 0` test is dead once both factors are
nonzero, so it is omitted. -/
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

/-- Every offset the loops compute, in loop order; Rust's `batch_base + outer_base + plane_base +
inner` regrouped. -/
def candidateVisits (localLen globalAxisStart stride : ℕ) (l : Layout) : List Visit :=
  (List.range l.batchCount).flatMap fun batch =>
    (sliceVisits globalAxisStart stride l).map fun v => { v with offset := batch * localLen + v.offset }

/-- `for_each_boundary_endpoint_offset`: the visits performed and whether it returned `Ok`. -/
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

/-- On a positive real length the constrained bins are exactly the bins of the walked planes. -/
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

private theorem pairwise_flatMap_range {α : Type} {n : ℕ} {f : ℕ → List α} {R : α → α → Prop}
    (hinner : ∀ p < n, (f p).Pairwise R)
    (hcross : ∀ {p q}, p < q → q < n → ∀ x ∈ f p, ∀ y ∈ f q, R x y) :
    ((List.range n).flatMap f).Pairwise R :=
  List.pairwise_flatMap.2 ⟨fun p hp => hinner p (List.mem_range.1 hp),
    List.pairwise_lt_range.imp_of_mem fun _ hq hpq => hcross hpq (List.mem_range.1 hq)⟩

theorem count_eq_ite_of_nodup {α : Type} [DecidableEq α] {l : List α} {P : Prop}
    [Decidable P] {a : α} (hnd : l.Nodup) (hiff : a ∈ l ↔ P) :
    l.count a = if P then 1 else 0 := by
  split_ifs with h
  · exact List.count_eq_one_of_mem hnd (hiff.2 h)
  · exact List.count_eq_zero.2 (mt hiff.1 h)

theorem outerVisits_pairwise {localLen gas stride outer : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) :
    (outerVisits gas stride l outer).Pairwise (fun a b => a.offset < b.offset) := by
  refine pairwise_flatMap_range (fun plane _ => ?_) (fun {p q} hpq hq x hx y hy => ?_)
  · dsimp only; split_ifs
    · exact .nil
    · exact List.pairwise_map.2 (List.pairwise_lt_range.imp fun h => by simp only; omega)
  · have hb := hf.bin_lt p q hpq hq
    dsimp only at hx hy
    split_ifs at hx; · cases hx
    split_ifs at hy; · cases hy
    simp only [List.mem_map, List.mem_range] at hx hy
    obtain ⟨i, hi, rfl⟩ := hx; obtain ⟨j, -, rfl⟩ := hy
    have := Nat.mul_le_mul_right stride (show endpointBin l.complexLen p - gas + 1 ≤
      endpointBin l.complexLen q - gas by omega)
    nlinarith

theorem sliceVisits_bounds {localLen gas stride : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) {v : Visit} (hv : v ∈ sliceVisits gas stride l) :
    v.offset < localLen := by
  obtain ⟨outer, ho, hv⟩ := List.mem_flatMap.1 hv
  have h := (outerVisits_bounds hf hv).2
  have := Nat.mul_le_mul_right l.lineBlock (show outer + 1 ≤ l.outerCount from List.mem_range.1 ho)
  rw [hf.localEq]; omega

theorem sliceVisits_pairwise {localLen gas stride : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) :
    (sliceVisits gas stride l).Pairwise (fun a b => a.offset < b.offset) :=
  pairwise_flatMap_range (fun _ _ => outerVisits_pairwise hf) fun {p q} hpq _ _ hx _ hy => by
    have := (outerVisits_bounds hf hx).2; have := (outerVisits_bounds hf hy).1
    have := Nat.mul_le_mul_right l.lineBlock (show p + 1 ≤ q by omega)
    omega

theorem candidateVisits_pairwise {localLen gas stride : ℕ} {l : Layout}
    (hf : LayoutFacts localLen gas stride l) :
    (candidateVisits localLen gas stride l).Pairwise (fun a b => a.offset < b.offset) :=
  pairwise_flatMap_range
    (fun _ _ => List.pairwise_map.2 ((sliceVisits_pairwise hf).imp fun h => by simp only; omega))
    fun {p q} hpq _ _ hx _ hy => by
      obtain ⟨x', hx', rfl⟩ := List.mem_map.1 hx; obtain ⟨y', -, rfl⟩ := List.mem_map.1 hy
      have := sliceVisits_bounds hf hx'
      have := Nat.mul_le_mul_right localLen (show p + 1 ≤ q by omega)
      simp only; nlinarith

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

/-- A parsed layout tiles the buffer into `batchCount` slices of `outerCount` line blocks of
`localAxisLen * stride` values, and the walk returns `Ok` after visiting, once each and in
increasing offset order, exactly the owned constrained endpoint bins of every batch slice and
transverse coordinate `(outer, inner)`, each at its own offset; constrained bins outside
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
    fun batch hb outer ho inner hi k hk =>
      count_eq_ite_of_nodup (hpair.imp fun hlt heq => by subst heq; exact lt_irrefl _ hlt)
        ⟨fun hv => ⟨(hmem _ hv).2.2.1, (hmem _ hv).2.2.2.1⟩, fun hown => ?_⟩⟩
  obtain ⟨plane, hp, rfl⟩ := (isConstrainedEndpoint_iff hr).1 hk
  rw [planeOfBin_endpointBin hr hp]
  exact mem_candidateVisits.2 ⟨batch, hb, outer, ho, plane, hp, inner, hi, hown.1, hown.2, rfl⟩

/-- Partial-axis witnesses, `real_len = 6` split over two ranks as in the Rust test: `[0, 2)` owns
only DC and `[2, 4)` owns only Nyquist `k = 3`. -/
theorem partialAxis_witness :
    forEachBoundaryEndpointOffset 8 4 2 0 2 6 = ([⟨0, 0, 0⟩, ⟨1, 0, 0⟩, ⟨4, 0, 0⟩, ⟨5, 0, 0⟩], true) ∧
    forEachBoundaryEndpointOffset 8 4 2 2 2 6 = ([⟨2, 3, 1⟩, ⟨3, 3, 1⟩, ⟨6, 3, 1⟩, ⟨7, 3, 1⟩], true) := by
  decide

end PencilSpec.Algorithm.Fft.SpectrumValidation.Boundary
