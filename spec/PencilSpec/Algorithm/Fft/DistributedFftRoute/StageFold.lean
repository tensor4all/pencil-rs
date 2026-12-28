import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageTransitions

/-! The folded local view of one stage covers whole lines of its axis. -/
namespace PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold

open PencilSpec.Algorithm.Array

open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil DecompChange)

variable {N M : ℕ}

open PencilSpec.Spec.Fft.DistributedFft (ApiDir Transform Plan ValidRequest StageOrder)
open DistributedFftRoute.StageRoute DistributedFftRoute.StageTransitions

/-! ## The folded local view of one stage -/

def maskBelow (p : Fin N) (v : Fin N → ℕ) (fill : ℕ) : Fin N → ℕ :=
  fun q => if q < p then v q else fill

def maskAbove (p : Fin N) (v : Fin N → ℕ) (fill : ℕ) : Fin N → ℕ :=
  fun q => if p < q then v q else fill

/-- `Fold::new` (`crates/pencil-fft/src/distributed/unified.rs`) at physical slot `p` of the
memory shape `ms`. -/
def foldDims (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) : ℕ × ℕ × ℕ :=
  (∏ q, maskBelow p ms 1 q, ms p, (∏ q, maskAbove p ms 1 q) * extraCount)

/-- `Fold::is_empty`. -/
def foldEmpty (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) : Prop :=
  let d := foldDims ms p extraCount
  d.1 = 0 ∨ d.2.1 = 0 ∨ d.2.2 = 0

private lemma prod_cond_split (P : Fin N → Prop) [DecidablePred P] (d : Fin N → ℕ) (p : Fin N)
    (hp : P p) (hlow : ∀ r < p, P r) :
    (∏ r, if P r then d r else 1) =
      (∏ r, maskBelow p d 1 r) * d p * ∏ r, (if P r then maskAbove p d 1 r else 1) := by
  rw [show d p = ∏ r, if r = p then d r else 1 by simp, ← Finset.prod_mul_distrib,
    ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun r _ => ?_
  rcases lt_trichotomy r p with h | rfl | h
  · simp [maskBelow, maskAbove, h, hlow r h, not_lt.mpr h.le, h.ne]
  · simp [maskBelow, maskAbove, hp]
  · by_cases hr : P r <;> simp [maskBelow, maskAbove, h, hr, not_lt.mpr h.le, h.ne']

private lemma prod_split_at (d : Fin N → ℕ) (p : Fin N) :
    ∏ r, d r = (∏ r, maskBelow p d 1 r) * d p * ∏ r, maskAbove p d 1 r := by
  simpa using prod_cond_split (fun _ => True) d p trivial fun _ _ => trivial

private lemma prefix_split (d : Fin N → ℕ) (p q : Fin N) (hpq : p < q) :
    ∏ r, (if r < q then d r else 1) =
      (∏ r, maskBelow p d 1 r) * d p * ∏ r, (if r < q then maskAbove p d 1 r else 1) :=
  prod_cond_split (· < q) d p hpq fun _ hr => hr.trans hpq

theorem foldLen_eq (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) :
    let d := foldDims ms p extraCount
    d.1 * d.2.1 * d.2.2 = (∏ q, ms q) * extraCount := by
  simp only [foldDims, prod_split_at ms p]; ring

/-- The stage kernel runs iff `0 < spatialLocalLen * extraCount`. -/
theorem foldEmpty_iff (ms : Fin N → ℕ) (p : Fin N) (extraCount : ℕ) :
    foldEmpty ms p extraCount ↔ ∏ q, ms q = 0 ∨ extraCount = 0 := by
  rw [show foldEmpty ms p extraCount ↔ (foldDims ms p extraCount).1 *
      (foldDims ms p extraCount).2.1 * (foldDims ms p extraCount).2.2 = 0 by
    simp [foldEmpty, mul_eq_zero, or_assoc], foldLen_eq, mul_eq_zero]

private lemma colMajor_split (d v : Fin N → ℕ) (p : Fin N) (e E : ℕ) (hv : ∀ q, v q < d q)
    (he : e < E) :
    let inner := Transpose.LayoutAndLocal.finColMajor (maskBelow p d 1) (maskBelow p v 0)
    let outer := e * (∏ q, maskAbove p d 1 q) +
      Transpose.LayoutAndLocal.finColMajor (maskAbove p d 1) (maskAbove p v 0)
    inner < ∏ q, maskBelow p d 1 q ∧ outer < (∏ q, maskAbove p d 1 q) * E ∧
      (outer * d p + v p) * (∏ q, maskBelow p d 1 q) + inner =
        e * (∏ q, d q) + Transpose.LayoutAndLocal.finColMajor d v := by
  intro inner outer
  have hinner : inner < ∏ q, maskBelow p d 1 q :=
    Transpose.LayoutAndLocal.finColMajor_lt _ _ fun q => by unfold maskBelow; split_ifs <;> [exact hv q; exact Nat.one_pos]
  have habove : Transpose.LayoutAndLocal.finColMajor (maskAbove p d 1) (maskAbove p v 0) < ∏ q, maskAbove p d 1 q :=
    Transpose.LayoutAndLocal.finColMajor_lt _ _ fun q => by unfold maskAbove; split_ifs <;> [exact hv q; exact Nat.one_pos]
  refine ⟨hinner, lt_of_lt_of_le (Nat.add_lt_add_left habove _)
    (by rw [← Nat.succ_mul, mul_comm]; exact Nat.mul_le_mul_left _ he), ?_⟩
  simp only [inner, outer, Transpose.LayoutAndLocal.finColMajor, Finset.prod_filter]
  set S := fun q : Fin N => ∏ r, if r < q then d r else 1
  have hsum : ∑ q, v q * S q = (∑ q, if q < p then v q * S q else 0) + v p * S p +
      (∑ q, maskAbove p v 0 q * ∏ r, if r < q then maskAbove p d 1 r else 1) * d p *
        ∏ q, maskBelow p d 1 q := by
    rw [show v p * S p = ∑ q, if q = p then v q * S q else 0 by simp,
      Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun q _ => ?_
    rcases lt_trichotomy q p with h | rfl | h
    · simp [maskAbove, h, not_lt.mpr h.le, h.ne]
    · simp [maskAbove]
    · simp only [maskAbove, h, not_lt.mpr h.le, h.ne', ↓reduceIte, S, zero_add, prefix_split d p q h]
      ring
  have hinner' : (∑ q, maskBelow p v 0 q * ∏ r, if r < q then maskBelow p d 1 r else 1) =
      ∑ q, if q < p then v q * S q else 0 := by
    refine Finset.sum_congr rfl fun q _ => ?_
    by_cases h : q < p
    · simp only [maskBelow, h, ↓reduceIte, S]; congr 1
      exact Finset.prod_congr rfl fun r _ => by by_cases hr : r < q <;> [simp [hr, hr.trans h]; simp [hr]]
    · simp [maskBelow, h]
  rw [hinner', hsum, prod_split_at d p, show S p = ∏ q, maskBelow p d 1 q from rfl]; ring

/-- Index `(inner, k, outer)` of the `[leading, line, trailing]` fold equals the permuted
column-major storage slot `e * localLen + off g` of `Layout`. -/
theorem foldedView_offset_eq (L : Transpose.LayoutAndLocal.Layout N) (p : Fin N) (extraCount : ℕ)
    (g : Fin N → ℕ) (hg : L.inBox g) (e : ℕ) (he : e < extraCount) :
    let d := foldDims L.memExt p extraCount
    let inner := Transpose.LayoutAndLocal.finColMajor (maskBelow p L.memExt 1) (maskBelow p (L.memIdx g) 0)
    let k := L.memIdx g p
    let outer := e * (∏ q, maskAbove p L.memExt 1 q) +
      Transpose.LayoutAndLocal.finColMajor (maskAbove p L.memExt 1) (maskAbove p (L.memIdx g) 0)
    0 < d.1 * d.2.1 * d.2.2 ∧ inner < d.1 ∧ k < d.2.1 ∧ outer < d.2.2 ∧
      (outer * d.2.1 + k) * d.1 + inner = e * L.localLen + L.off g := by
  intro d inner k outer
  have hv : ∀ q, L.memIdx g q < L.memExt q := fun q => by
    have := hg (L.perm q)
    simp only [Transpose.LayoutAndLocal.Layout.memIdx, Transpose.LayoutAndLocal.Layout.memExt, Transpose.LayoutAndLocal.Layout.ext]
    omega
  obtain ⟨h1, h2, h3⟩ := colMajor_split L.memExt (L.memIdx g) p e extraCount hv he
  refine ⟨?_, h1, hv p, h2, ?_⟩
  · rw [foldLen_eq, ← Transpose.LayoutAndLocal.Layout.localLen_eq_memProd]
    have : 0 < L.localLen := by
      rw [Transpose.LayoutAndLocal.Layout.localLen_eq_memProd]
      exact Finset.prod_pos fun q _ => Nat.lt_of_le_of_lt (Nat.zero_le _) (hv q)
    exact Nat.mul_pos this (by omega)
  · rw [Transpose.LayoutAndLocal.Layout.off_eq_finColMajor_mem, Transpose.LayoutAndLocal.Layout.localLen_eq_memProd]
    exact h3

/-- `Fold::new` folds at `permutation.inverse_position(axis)`, the stage axis's memory position. -/
def stageFold (L : Transpose.LayoutAndLocal.Layout N) (axis : Fin N) (extraCount : ℕ) : ℕ × ℕ × ℕ :=
  foldDims L.memExt (L.perm.symm axis) extraCount

/-- On every rank of an executed stage, the fold line is the full global extent of the stage axis
and the line index `k` is the stage-axis coordinate itself. -/
theorem stageFold_line_exact [NeZero N] {pd : Bool} {s : RouteStage N M} {PS PD : Pencil N M}
    (h : StageValid pd s) (hr : Realizes s PS PD) (c : Fin M → ℕ) (extraCount : ℕ)
    (g : Fin N → ℕ) (hg : (PD.layout c).inBox g) (e : ℕ) (he : e < extraCount) :
    let L := PD.layout c
    let d := stageFold L s.axis extraCount
    d.2.1 = PD.globalShape s.axis ∧ L.memIdx g (L.perm.symm s.axis) = g s.axis ∧
      0 < d.1 * d.2.1 * d.2.2 ∧ ∃ inner outer, inner < d.1 ∧ outer < d.2.2 ∧
        (outer * d.2.1 + g s.axis) * d.1 + inner = e * L.localLen + L.off g := by
  intro L d
  have hloc : ∀ t, PD.dec t ≠ s.axis := by rw [hr.output_dec]; exact h.isLocal
  have hlo := Pencil.box_lo_of_notMem PD c s.axis hloc
  have hhi := Pencil.box_hi_of_notMem PD c s.axis hloc
  have hline : d.2.1 = PD.globalShape s.axis := by
    simp [d, stageFold, foldDims, L, Transpose.LayoutAndLocal.Layout.memExt, Transpose.LayoutAndLocal.Layout.ext, Pencil.layout,
      TransposeDistributed.Region.layout, hlo, hhi]
  have hk : L.memIdx g (L.perm.symm s.axis) = g s.axis := by
    simp [L, Transpose.LayoutAndLocal.Layout.memIdx, Pencil.layout, TransposeDistributed.Region.layout, hlo]
  obtain ⟨hpos, hin, -, hout, heq⟩ := foldedView_offset_eq L (L.perm.symm s.axis) extraCount g hg e he
  rw [hk] at heq
  exact ⟨hline, hk, hpos, _, _, hin, hout, heq⟩

end PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold
