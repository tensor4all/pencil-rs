import Aeneas
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.RegionWalk
import PencilSpec.Impl.Array.Transpose.RegionCopy

/-! Refinement of single-batch `Exec::copy` slab splitting in `crates/pencil-array/src/transpose/unpack.rs`:
`select_slab_split`, `packed_walk_strides`, `slab_walk`, and slab-level `copy_region(false, false)`,
plus reassembly over any slab partition covering `0 .. walk.extent[axis]` and combined coverage
finals covering both whole-block (`Serial` / `Exec` serial, small, multi-batch, or unsplit) and
single-batch parallel slab-split execution. -/
namespace PencilSpec.Impl.Array.Transpose.SlabCopy

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Impl.Array.Transpose.LocalCopy
open PencilSpec.Impl.Array.Transpose.RegionWalk
open PencilSpec.Impl.Array.Transpose.RegionCopy

variable {T : Type} {inst : core.marker.Copy T}

/-! ## Slab geometry -/

section Geometry

variable {n : ℕ}

/-- The largest offset visited by a walk: `start + ∑ a, (extent a - 1) * stride a`. -/
def walkMaxOffset (w : Walk n) : ℕ :=
  w.start + ∑ a, (w.extent a - 1) * w.stride a

/-- Sub-region restricted to `first .. first + count` along `axis`. -/
def slabRegion (r : Region (n + 1)) (axis : Fin (n + 1)) (first count : ℕ) : Region (n + 1) where
  lo a := if a = axis then r.lo a + first else r.lo a
  hi a := if a = axis then r.lo a + first + count else r.hi a

/-- Walk with its base offset shifted down by `base`. -/
def rebasedWalk (w : Walk n) (base : ℕ) : Walk n where
  start := w.start - base
  extent := w.extent
  stride := w.stride

/-- A list of `(first, count)` slabs covers `0 .. E` with positive-length in-range slabs. -/
def CoversSlabs (E : ℕ) (slabs : List (ℕ × ℕ)) : Prop :=
  (∀ s ∈ slabs, 0 < s.2 ∧ s.1 + s.2 ≤ E) ∧
  (∀ k < E, ∃ s ∈ slabs, s.1 ≤ k ∧ k < s.1 + s.2)

/-- Constructs a `Std.Usize` from any `v ≤ Usize.max` (holds for both 32- and 64-bit `usize`). -/
private def mkUsize (v : ℕ) (hv : v ≤ Usize.max) : Std.Usize :=
  Usize.ofNatCore v (by
    have h1 := usize_max_eq
    have h2 : 0 < 2 ^ System.Platform.numBits := Nat.two_pow_pos _
    change v < 2 ^ System.Platform.numBits
    omega)

private lemma mkUsize_val (v : ℕ) (hv : v ≤ Usize.max) : (mkUsize v hv).val = v := rfl

lemma finColOff_pred : ∀ (m : ℕ) (e : Fin m → ℕ), (∀ a, 0 < e a) →
    finColOff m e (fun a => e a - 1) + 1 = ∏ a, e a
  | 0, _, _ => by simp [finColOff]
  | m + 1, e, hpos => by
    rw [finColOff, Fin.prod_univ_succ]
    have ih := finColOff_pred m (fun i => e i.succ) (fun i => hpos i.succ)
    have h0 := hpos 0
    have hstep : e 0 - 1 + e 0 * finColOff m (fun i => e i.succ) (fun i => e i.succ - 1) + 1 =
        e 0 * (finColOff m (fun i => e i.succ) (fun i => e i.succ - 1) + 1) := by
      rw [Nat.mul_add, Nat.mul_one]; omega
    rw [hstep, ih]

lemma packedLayout_preflight {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r) :
    Preflight (r.layout (Equiv.refl (Fin (n + 1)))) r :=
  ⟨fun _ => le_rfl, fun _ => le_rfl, h.nonempty⟩

lemma packedLayout_start (r : Region (n + 1)) :
    (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r).start = 0 := by
  simp [regionWalk, Layout.off, Region.layout]

lemma packedLayout_stride (r : Region (n + 1)) (a : Fin (n + 1)) :
    (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r).stride a =
      ((List.ofFn r.ext).take a.val).prod := by
  have h : ∀ (m : ℕ) (hm : m ≤ n + 1),
      (∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q.val < m), r.ext q) =
        ((List.ofFn r.ext).take m).prod := by
    intro m hm
    induction m with
    | zero => simp
    | succ m ih =>
      have hfil : Finset.univ.filter (fun q : Fin (n + 1) => q.val < m + 1) =
          insert ⟨m, hm⟩ (Finset.univ.filter (fun q : Fin (n + 1) => q.val < m)) := by
        ext q
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
        omega
      have hnot : (⟨m, hm⟩ : Fin (n + 1)) ∉ Finset.univ.filter (fun q : Fin (n + 1) => q.val < m) := by
        simp
      rw [hfil, Finset.prod_insert hnot, ih (by omega),
        List.take_add_one, List.getElem?_eq_getElem (by simp; omega), Option.toList_some,
        List.prod_append, List.prod_singleton, List.getElem_ofFn, Nat.mul_comm]
  have h_eq : (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r).stride a =
      ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q.val < a.val), r.ext q := by
    change (∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < a), r.ext q) = _
    exact Finset.prod_congr
      (by ext q; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; exact Fin.lt_def)
      (fun _ _ => rfl)
  rw [h_eq]
  exact h a.val (le_of_lt a.isLt)

lemma packedLayout_runStride (r : Region (n + 1)) :
    (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r).runStride = 1 := by
  rw [Walk.runStride, packedLayout_stride]; simp

lemma packedLayout_maxOffset {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r) :
    walkMaxOffset (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r) = r.size - 1 := by
  have hp := packedLayout_preflight h
  have hoff := off_add (r.layout (Equiv.refl (Fin (n + 1)))) r.lo (fun a => r.ext a - 1) hp.lo_le
  have hmax : walkMaxOffset (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r) =
      r.payload (fun a => r.lo a + (r.ext a - 1)) := by
    rw [Region.payload_eq_off_identity, hoff, walkMaxOffset, regionWalk]
  have hlast : r.payload (fun a => r.lo a + (r.ext a - 1)) + 1 = r.size := by
    rw [Region.payload_eq_finColOff, Region.size]
    have hsub : (fun a => r.lo a + (r.ext a - 1) - r.lo a) = fun a => r.ext a - 1 := by
      funext a; omega
    rw [hsub]
    exact finColOff_pred (n + 1) r.ext h.ext_pos
  omega

lemma layout_stride_pos {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    (a : Fin (n + 1)) : 0 < L.stride a := by
  unfold Layout.stride
  exact Finset.prod_pos fun q _ => by
    have := h.lo_le (L.perm q); have := h.hi_le (L.perm q); have := h.nonempty (L.perm q)
    unfold Layout.ext; omega

lemma max_stride_outermost {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    (ax : Fin (n + 1)) (hmax : ∀ b, L.stride b ≤ L.stride ax) (hge : 2 ≤ r.ext ax) :
    L.perm.symm ax = Fin.last n := by
  by_contra hne
  have hlt : L.perm.symm ax < Fin.last n := lt_of_le_of_ne (Fin.le_last _) hne
  let b := L.perm (Fin.last n)
  have hle := hmax b
  have hsb : L.stride b = ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < Fin.last n),
      L.memExt q := by
    simpa [b] using L.stride_perm (Fin.last n)
  have hsa : L.stride ax = ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < L.perm.symm ax),
      L.memExt q := by
    have := L.stride_perm (L.perm.symm ax)
    simpa using this
  let S1 := Finset.univ.filter (fun q : Fin (n + 1) => q < L.perm.symm ax)
  let S2 := Finset.univ.filter (fun q : Fin (n + 1) => q < Fin.last n)
  have hsub : insert (L.perm.symm ax) S1 ⊆ S2 := by
    intro q hq
    simp only [S1, S2, Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢
    rcases hq with rfl | hq
    · exact hlt
    · exact lt_trans hq hlt
  have hnotmem : L.perm.symm ax ∉ S1 := by
    simp only [S1, Finset.mem_filter, Finset.mem_univ, true_and]; exact lt_irrefl _
  have hpos_mem : ∀ q : Fin (n + 1), 1 ≤ L.memExt q := fun q => by
    have := h.lo_le (L.perm q); have := h.hi_le (L.perm q); have := h.nonempty (L.perm q)
    unfold Layout.memExt Layout.ext; omega
  have hsplit := (Finset.prod_sdiff hsub (f := L.memExt)).symm
  have hrest : 1 ≤ ∏ q ∈ S2 \ insert (L.perm.symm ax) S1, L.memExt q :=
    Finset.one_le_prod fun q _ => hpos_mem q
  have hprod_le : ∏ q ∈ insert (L.perm.symm ax) S1, L.memExt q ≤ ∏ q ∈ S2, L.memExt q := by
    rw [hsplit]
    exact Nat.le_mul_of_pos_left _ hrest
  rw [Finset.prod_insert hnotmem] at hprod_le
  have hme : L.memExt (L.perm.symm ax) = L.ext ax := by simp [Layout.memExt]
  have hext_ge : 2 ≤ L.ext ax := by
    have := h.lo_le ax; have := h.hi_le ax; unfold Layout.ext; unfold Region.ext at hge; omega
  have hspos : 0 < L.stride ax := layout_stride_pos h ax
  rw [← hsb, ← hsa, hme] at hprod_le
  have hmul : 2 * L.stride ax ≤ L.ext ax * L.stride ax := Nat.mul_le_mul_right _ hext_ge
  omega

lemma outermost_stride_eq_init_prod {L : Layout (n + 1)} {ax : Fin (n + 1)}
    (hlast : L.perm.symm ax = Fin.last n) :
    L.stride ax = ∏ p : Fin n, L.memExt p.castSucc := by
  have hp : L.perm (Fin.last n) = ax := by simpa using (congrArg L.perm hlast).symm
  have h1 : L.stride ax = ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < Fin.last n),
      L.memExt q := by
    have := L.stride_perm (Fin.last n)
    rwa [hp] at this
  rw [h1]
  refine Finset.prod_bij (fun q hq => ⟨q.val, by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq
      exact hq⟩)
    (fun _ _ => Finset.mem_univ _)
    (fun _ _ _ _ h => Fin.ext (Fin.mk.inj h))
    (fun p _ => ⟨p.castSucc, by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]; exact p.isLt, rfl⟩)
    (fun _ _ => rfl)

lemma outermost_localLen {L : Layout (n + 1)} {ax : Fin (n + 1)}
    (hlast : L.perm.symm ax = Fin.last n) :
    L.localLen = L.stride ax * L.ext ax := by
  rw [L.localLen_eq_memProd, Fin.prod_univ_castSucc, outermost_stride_eq_init_prod hlast]
  have hp : L.perm (Fin.last n) = ax := by simpa using (congrArg L.perm hlast).symm
  simp [Layout.memExt, hp]

lemma outermost_off_decomp {L : Layout (n + 1)} {ax : Fin (n + 1)}
    (hlast : L.perm.symm ax = Fin.last n) {g : Fin (n + 1) → ℕ} (hg : L.inBox g) :
    ∃ inner < L.stride ax, L.off g = inner + (g ax - L.lo ax) * L.stride ax := by
  have hp : L.perm (Fin.last n) = ax := by simpa using (congrArg L.perm hlast).symm
  have hstr := outermost_stride_eq_init_prod hlast
  have hlast_prod :
      ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < Fin.last n), L.memExt q = L.stride ax := by
    have := (L.stride_perm (Fin.last n)).symm
    rwa [hp] at this
  have hinner_eq : ∑ p : Fin n, L.memIdx g p.castSucc *
      ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < p.castSucc), L.memExt q =
      finColMajor (fun p : Fin n => L.memExt p.castSucc) (fun p : Fin n => L.memIdx g p.castSucc) := by
    unfold finColMajor
    refine Finset.sum_congr rfl fun p _ => congrArg _ ?_
    refine Finset.prod_bij (fun q hq => ⟨q.val, by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq
        exact lt_trans hq p.isLt⟩)
      (fun q hq => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢; exact hq)
      (fun _ _ _ _ h => Fin.ext (Fin.mk.inj h))
      (fun q hq => ⟨q.castSucc, by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢; exact hq, rfl⟩)
      (fun _ _ => rfl)
  have hlt := finColMajor_lt (fun p : Fin n => L.memExt p.castSucc)
    (fun p : Fin n => L.memIdx g p.castSucc) (fun p => L.memIdx_lt_memExt hg p.castSucc)
  refine ⟨finColMajor (fun p : Fin n => L.memExt p.castSucc) (fun p : Fin n => L.memIdx g p.castSucc),
    by rwa [hstr], ?_⟩
  rw [L.off_eq_finColMajor_mem, finColMajor, Fin.sum_univ_castSucc, hinner_eq, hlast_prod]
  simp [Layout.memIdx, hp]

lemma outermost_off_div {L : Layout (n + 1)} {ax : Fin (n + 1)}
    (hlast : L.perm.symm ax = Fin.last n) {g : Fin (n + 1) → ℕ} (hg : L.inBox g) :
    L.off g / L.stride ax = g ax - L.lo ax := by
  obtain ⟨inner, hlt, hoff⟩ := outermost_off_decomp hlast hg
  have hpos : 0 < L.stride ax := by omega
  rw [hoff, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hlt, Nat.zero_add]

lemma slabRegion_preflight {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    (ax : Fin (n + 1)) {first count : ℕ} (hc : 0 < count) (hfc : first + count ≤ r.ext ax) :
    Preflight L (slabRegion r ax first count) := by
  unfold Region.ext at hfc
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_⟩
  · have := h.lo_le a; dsimp [slabRegion]; split <;> omega
  · have := h.hi_le a; have := h.lo_le a; dsimp [slabRegion]
    split
    · rename_i heq; subst heq; omega
    · omega
  · have := h.nonempty a; dsimp [slabRegion]; split <;> omega

lemma slabRegion_ext (r : Region (n + 1)) (ax : Fin (n + 1)) (first count : ℕ) (a : Fin (n + 1)) :
    (slabRegion r ax first count).ext a = if a = ax then count else r.ext a := by
  unfold Region.ext slabRegion; dsimp only; split <;> omega

lemma slabRegion_start {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    (ax : Fin (n + 1)) (first count : ℕ) :
    (regionWalk L (slabRegion r ax first count)).start =
      (regionWalk L r).start + first * L.stride ax := by
  have hlo : (slabRegion r ax first count).lo = fun a => r.lo a + if a = ax then first else 0 := by
    funext a; dsimp [slabRegion]; split <;> omega
  simp only [regionWalk, hlo, off_add L r.lo _ h.lo_le]
  congr 1
  rw [Finset.sum_eq_single ax]
  · simp
  · intro b _ hne; simp [hne]
  · intro hab; exact absurd (Finset.mem_univ ax) hab

lemma slabRegion_outerLen_zero (L : Layout (n + 1)) (r : Region (n + 1)) (first count : ℕ) :
    (regionWalk L (slabRegion r 0 first count)).outerLen = (regionWalk L r).outerLen := by
  unfold Walk.outerLen Walk.outerExt regionWalk
  dsimp only
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [slabRegion_ext, ite_eq_right (Fin.succ_ne_zero j)]

lemma slabRegion_outerLen_succ (L : Layout (n + 1)) (r : Region (n + 1))
    (hpos : ∀ a, 0 < r.ext a) (j0 : Fin n) (first count : ℕ) :
    (regionWalk L (slabRegion r j0.succ first count)).outerLen =
      (regionWalk L r).outerLen / r.ext j0.succ * count := by
  have hdiv : (regionWalk L r).outerLen =
      r.ext j0.succ * ∏ j ∈ Finset.univ.erase j0, r.ext j.succ := by
    unfold Walk.outerLen Walk.outerExt regionWalk
    exact (Finset.mul_prod_erase Finset.univ (fun j : Fin n => r.ext j.succ) (Finset.mem_univ j0)).symm
  have hnew : (regionWalk L (slabRegion r j0.succ first count)).outerLen =
      count * ∏ j ∈ Finset.univ.erase j0, r.ext j.succ := by
    unfold Walk.outerLen Walk.outerExt regionWalk
    rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ j0)]
    congr 1
    · simp [slabRegion_ext]
    · refine Finset.prod_congr rfl fun j hj => ?_
      have hne : j.succ ≠ j0.succ := fun heq => (Finset.mem_erase.mp hj).1 (Fin.succ_injective _ heq)
      simp [slabRegion_ext, hne]
  rw [hnew, hdiv, Nat.mul_div_cancel_left _ (hpos j0.succ), Nat.mul_comm]

lemma walkMaxOffset_lt_localLen {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r) :
    walkMaxOffset (regionWalk L r) < L.localLen := by
  have hoff := off_add L r.lo (fun a => r.ext a - 1) h.lo_le
  have hin : L.inBox (fun a => r.lo a + (r.ext a - 1)) := fun a => by
    have := h.nonempty a; have := h.lo_le a; have := h.hi_le a
    unfold Region.ext; dsimp only; constructor <;> omega
  have := Layout.off_lt_localLen L _ hin
  simpa [walkMaxOffset, regionWalk, hoff] using this

lemma slabRegion_maxOffset {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    (ax : Fin (n + 1)) {first count : ℕ} (hc : 0 < count) (hfc : first + count ≤ r.ext ax) :
    walkMaxOffset (regionWalk L (slabRegion r ax first count)) +
        (r.ext ax - first - count) * L.stride ax =
      walkMaxOffset (regionWalk L r) := by
  unfold walkMaxOffset
  rw [slabRegion_start h ax first count]
  have hs1 : ∑ a : Fin (n + 1), ((regionWalk L (slabRegion r ax first count)).extent a - 1) *
        (regionWalk L (slabRegion r ax first count)).stride a =
      (count - 1) * L.stride ax +
        ∑ a ∈ Finset.univ.erase ax, (r.ext a - 1) * L.stride a := by
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ ax)]
    congr 1
    · simp [regionWalk, slabRegion_ext]
    · refine Finset.sum_congr rfl fun a ha => ?_
      simp [regionWalk, slabRegion_ext, (Finset.mem_erase.mp ha).1]
  have hs2 : ∑ a : Fin (n + 1), ((regionWalk L r).extent a - 1) * (regionWalk L r).stride a =
      (r.ext ax - 1) * L.stride ax +
        ∑ a ∈ Finset.univ.erase ax, (r.ext a - 1) * L.stride a := by
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ ax)]
    simp [regionWalk]
  rw [hs1, hs2]
  have hcomb : first * L.stride ax + (count - 1) * L.stride ax +
      (r.ext ax - first - count) * L.stride ax = (r.ext ax - 1) * L.stride ax := by
    have : first + (count - 1) + (r.ext ax - first - count) = r.ext ax - 1 := by omega
    rw [← Nat.add_mul, ← Nat.add_mul, this]
  omega

lemma slabRegion_mem_iff (r : Region (n + 1)) (ax : Fin (n + 1)) {first count : ℕ}
    (hfc : first + count ≤ r.ext ax) (g : Fin (n + 1) → ℕ) :
    g ∈ (slabRegion r ax first count).toSet ↔
      g ∈ r.toSet ∧ first ≤ g ax - r.lo ax ∧ g ax - r.lo ax < first + count := by
  unfold Region.ext at hfc
  unfold Region.toSet slabRegion
  simp only [Set.mem_ofPred_eq]
  constructor
  · intro hg
    refine ⟨fun a => ?_, ?_, ?_⟩
    · have := hg a
      split at this
      · rename_i heq; subst heq; omega
      · omega
    · have := hg ax; simp only [↓reduceIte] at this; omega
    · have := hg ax; simp only [↓reduceIte] at this; omega
  · rintro ⟨hg, h1, h2⟩ a
    have := hg a
    split
    · rename_i heq; subst heq; omega
    · exact this

lemma rebasedWalk_sideIdx (w : Walk n) (base : ℕ) (hbase : base ≤ w.start) (p i : ℕ)
    (hp : p < w.outerLen) :
    base ≤ sideIdx false w p i ∧
      sideIdx false (rebasedWalk w base) p i = sideIdx false w p i - base := by
  have hol : (rebasedWalk w base).outerLen = w.outerLen := rfl
  have hcnt : ((rebasedWalk w base).cursorAt p).counter = (w.cursorAt p).counter := by
    rw [(rebasedWalk w base).cursorAt_counter p (by rwa [hol]), w.cursorAt_counter p hp]; rfl
  have ho1 := (w.cursorAt_spec p hp).2.2
  have ho2 := ((rebasedWalk w base).cursorAt_spec p (by rwa [hol])).2.2
  rw [hcnt] at ho2
  change ((rebasedWalk w base).cursorAt p).offset =
    (w.start - base) + ∑ j, (w.cursorAt p).counter j * w.outerStride j at ho2
  have hrs : (rebasedWalk w base).runStride = w.runStride := rfl
  simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq, hrs]
  rw [ho1, ho2]
  omega

lemma rebasedWalk_sideBound {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    {ax : Fin (n + 1)} (hlast : L.perm.symm ax = Fin.last n) {first count : ℕ}
    (hc : 0 < count) (hfc : first + count ≤ r.ext ax) (len : ℕ)
    (hlen : count * L.stride ax ≤ len) :
    let r' := slabRegion r ax first count
    let base := (r.lo ax - L.lo ax) * L.stride ax + first * L.stride ax
    base ≤ (regionWalk L r').start ∧
      SideBound false (rebasedWalk (regionWalk L r') base) len := by
  intro r' base
  have hp' := slabRegion_preflight h ax hc hfc
  have hbase_le : base ≤ (regionWalk L r').start := by
    obtain ⟨inner, _, hoff⟩ := outermost_off_decomp hlast (hp'.inBox (fun a => by
      have := hp'.nonempty a; exact ⟨le_rfl, this⟩))
    change L.off r'.lo = inner + (r'.lo ax - L.lo ax) * L.stride ax at hoff
    have hloax : r'.lo ax = r.lo ax + first := by simp [r', slabRegion]
    have hloL := h.lo_le ax
    have : (r'.lo ax - L.lo ax) * L.stride ax = base := by
      rw [hloax, show r.lo ax + first - L.lo ax = (r.lo ax - L.lo ax) + first by omega, Nat.add_mul]
    simp only [regionWalk]; omega
  refine ⟨hbase_le, ?_⟩
  simp only [SideBound, Bool.false_eq_true, ↓reduceIte, rebasedWalk]
  have hoff := off_add L r'.lo (fun a => r'.ext a - 1) hp'.lo_le
  have hin : L.inBox (fun a => r'.lo a + (r'.ext a - 1)) := fun a => by
    have h1 := hp'.nonempty a
    have h2 := hp'.lo_le a
    have h3 := hp'.hi_le a
    change L.lo a ≤ r'.lo a + (r'.hi a - r'.lo a - 1) ∧ r'.lo a + (r'.hi a - r'.lo a - 1) < L.hi a
    change r'.lo a < r'.hi a at h1
    change L.lo a ≤ r'.lo a at h2
    change r'.hi a ≤ L.hi a at h3
    omega
  obtain ⟨inner, hlt, hdec⟩ := outermost_off_decomp hlast hin
  have hlast_ax : r'.lo ax + (r'.ext ax - 1) - L.lo ax =
      (r.lo ax - L.lo ax) + first + (count - 1) := by
    have hloL := h.lo_le ax
    have hloax : r'.lo ax = r.lo ax + first := by simp [r', slabRegion]
    have hextax : r'.ext ax = count := by simp [r', slabRegion_ext]
    omega
  rw [hlast_ax, Nat.add_mul, Nat.add_mul] at hdec
  have hcmul : (count - 1) * L.stride ax + L.stride ax = count * L.stride ax := by
    rw [← Nat.succ_mul]; congr 1; omega
  simp only [regionWalk] at hoff hbase_le ⊢
  omega

lemma rebasedWalk_writesInj {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    (ws : Walk n) (hext : ws.extent = r.ext) (base : ℕ) (hbase : base ≤ (regionWalk L r).start) :
    WritesInj false ws (rebasedWalk (regionWalk L r) base) := by
  intro p i p' i' hp hi hp' hi' heq
  have hOL : ws.outerLen = (regionWalk L r).outerLen := by
    simp [Walk.outerLen, Walk.outerExt, hext, regionWalk]
  have hRL : ws.runLen = (regionWalk L r).runLen := by simp [Walk.runLen, hext, regionWalk]
  obtain ⟨hb1, he1⟩ := rebasedWalk_sideIdx (regionWalk L r) base hbase p i (by omega)
  obtain ⟨hb2, he2⟩ := rebasedWalk_sideIdx (regionWalk L r) base hbase p' i' (by omega)
  rw [he1, he2] at heq
  exact writesInj_storage h ws hext p i p' i' hp hi hp' hi' (by omega)

end Geometry

/-! ## Kernel specs: `select_slab_split`, `packed_walk_strides`, `slab_walk` -/

section Kernels

variable {n : ℕ}

/-- `select_slab_split` returns either `Ok none` (when the widest-stride axis has extent `< 2`)
or `Ok (some split)` picking the outermost memory axis of `L` with its aligned destination slice
inside `[0, L.localLen)`. -/
theorem select_slab_split_spec (L : Layout (n + 1)) (r : Region (n + 1)) (h : Preflight L r)
    (hmax : L.localLen ≤ Usize.max) (extent stride : Slice Std.Usize) (start : Std.Usize)
    (he : vals extent = List.ofFn (regionWalk L r).extent)
    (hs : vals stride = List.ofFn (regionWalk L r).stride)
    (hst : start.val = (regionWalk L r).start) :
    select_slab_split extent stride start ⦃ res =>
      res = .Ok none ∨
      ∃ split, res = .Ok (some split) ∧
        ∃ (ax : Fin (n + 1)),
          split.axis.val = ax.val ∧
          L.perm.symm ax = Fin.last n ∧
          2 ≤ r.ext ax ∧
          split.slab.val = L.stride ax ∧
          0 < split.slab.val ∧
          split.dst_start.val = (r.lo ax - L.lo ax) * L.stride ax ∧
          split.dst_len.val = r.ext ax * L.stride ax ∧
          split.dst_start.val + split.dst_len.val ≤ L.localLen ⦄ := by
  have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
  have hsl : stride.length = n + 1 := by rw [← vals_length, hs, List.length_ofFn]
  have hnmax := slice_len_le_max extent
  have hstride_get : ∀ (k : ℕ) (hk : k < n + 1), (vals stride)[k]! = L.stride ⟨k, hk⟩ := fun k hk => by
    rw [hs, list_ofFn_get! _ _ hk]; rfl
  have hext_get : ∀ (k : ℕ) (hk : k < n + 1), (vals extent)[k]! = r.ext ⟨k, hk⟩ := fun k hk => by
    rw [he, list_ofFn_get! _ _ hk]; rfl
  unfold select_slab_split
  dsimp only
  rw [ite_eq_right (by rw [slice_len_bne_iff]; simp [hsl, hel]),
    ite_eq_right (by rw [usize_eq_iff]; simp [hel])]
  wp_bind (Slice.index_usize_spec stride 0#usize (by simp only [Slice.length] at hsl ⊢; simp; omega))
    as s0 hs0
  have hs0v : s0.val = L.stride ⟨0, Nat.zero_lt_succ n⟩ := by
    simp only [show (0#usize : Std.Usize).val = 0 from rfl] at hs0
    rw [hs0, ← vals_get stride 0 (by omega), hstride_get 0 (Nat.zero_lt_succ n)]
  have hloop : select_slab_split_loop stride (Slice.len extent) 0#usize s0 1#usize ⦃ p =>
      ∃ (hlt : p.1.val < n + 1), p.2.val = L.stride ⟨p.1.val, hlt⟩ ∧
      ∀ b : Fin (n + 1), L.stride b ≤ p.2.val ⦄ := by
    wp_loop select_slab_split_loop
      measure (fun st : Std.Usize × Std.Usize × Std.Usize => n + 1 - st.2.2.val)
      inv (fun st : Std.Usize × Std.Usize × Std.Usize =>
        ∃ (hi : st.2.2.val ≤ n + 1) (hax : st.1.val < st.2.2.val),
          st.2.1.val = L.stride ⟨st.1.val, lt_of_lt_of_le hax hi⟩ ∧
          ∀ k (hk : k < st.2.2.val), L.stride ⟨k, lt_of_lt_of_le hk hi⟩ ≤ st.2.1.val)
    · rintro ⟨ax, sl, i⟩ ⟨hi, hax, hslv, hbest⟩
      dsimp only at hi hax hslv hbest ⊢
      unfold select_slab_split_loop.body
      by_cases hlt : i < Slice.len extent
      · have hlt' : i.val < n + 1 := by simpa [Slice.len_val, hel] using hlt
        simp only [hlt, ↓reduceIte]
        wp_bind (Slice.index_usize_spec stride i (by omega)) as si hsi
        have hsiv : si.val = L.stride ⟨i.val, hlt'⟩ := by
          rw [hsi, ← vals_get stride i.val (by omega), hstride_get i.val hlt']
        wp_bind (ite_spec (si ≥ sl) (i, si) (ax, sl)) as ⟨ax1, sl1⟩ hupd
        wp_add_one i as i2 hi2
        wp_ok
        refine ⟨⟨by omega, ?_, ?_, ?_⟩, by omega⟩
        · by_cases hge : si ≥ sl
          · rw [ite_eq_left hge] at hupd; cases hupd; omega
          · rw [ite_eq_right hge] at hupd; cases hupd; omega
        · by_cases hge : si ≥ sl
          · rw [ite_eq_left hge] at hupd; cases hupd; exact hsiv
          · rw [ite_eq_right hge] at hupd; cases hupd; exact hslv
        · intro k hk
          by_cases hge : si ≥ sl
          · rw [ite_eq_left hge] at hupd; cases hupd
            have hge' : sl.val ≤ si.val := hge
            rcases Nat.lt_or_ge k i.val with hki | hki
            · exact le_trans (hbest k hki) hge'
            · have : k = i.val := by omega
              subst this; exact le_of_eq hsiv.symm
          · rw [ite_eq_right hge] at hupd; cases hupd
            have hlt_sl : si.val < sl.val := by
              have : ¬ sl.val ≤ si.val := hge; omega
            rcases Nat.lt_or_ge k i.val with hki | hki
            · exact hbest k hki
            · have : k = i.val := by omega
              subst this; rw [← hsiv]; exact le_of_lt hlt_sl
      · simp only [hlt, ↓reduceIte]
        have hi_eq : i.val = n + 1 := by
          have : ¬ i.val < n + 1 := fun h => hlt (by simpa [Slice.len_val, hel] using h)
          omega
        wp_ok
        exact ⟨lt_of_lt_of_le hax hi, hslv, fun b => hbest b.val (by omega)⟩
    · refine ⟨by simp, by simp, hs0v, fun k hk => ?_⟩
      simp only [show (1#usize : Std.Usize).val = 1 from rfl] at hk
      have hk0 : k = 0 := by omega
      subst hk0; exact le_of_eq hs0v.symm
  wp_bind hloop as ⟨axis, slab1⟩ ⟨hax_lt, hslab_eq, hmax_stride⟩
  dsimp only at hax_lt hslab_eq hmax_stride
  let ax : Fin (n + 1) := ⟨axis.val, hax_lt⟩
  change slab1.val = L.stride ax at hslab_eq
  wp_bind (Slice.index_usize_spec extent axis (by omega)) as ex hex
  have hexv : ex.val = r.ext ax := by
    rw [hex, ← vals_get extent axis.val (by omega), hext_get axis.val hax_lt]
  by_cases hsmall : ex < 2#usize
  · simp only [hsmall, ↓reduceIte]; wp_ok; exact Or.inl rfl
  · simp only [hsmall, ↓reduceIte]
    have hge2 : 2 ≤ r.ext ax := by
      have : ¬ ex.val < 2 := hsmall; omega
    have hspos : 0 < L.stride ax := layout_stride_pos h ax
    rw [ite_eq_right (by rw [usize_eq_iff, hslab_eq]; simp only [show (0#usize : Std.Usize).val = 0 from rfl]; omega)]
    have hlast : L.perm.symm ax = Fin.last n :=
      max_stride_outermost h ax (fun b => by rw [← hslab_eq]; exact hmax_stride b) hge2
    have hstart_inBox : L.inBox r.lo := h.inBox (fun a => ⟨le_rfl, h.nonempty a⟩)
    have hdiv : start.val / slab1.val = r.lo ax - L.lo ax := by
      rw [hst, hslab_eq]; exact outermost_off_div hlast hstart_inBox
    have hloc := outermost_localLen hlast
    have hlo_le := h.lo_le ax
    have hhi_le := h.hi_le ax
    have hne_ax := h.nonempty ax
    have hbound_sum : (r.lo ax - L.lo ax) * L.stride ax + r.ext ax * L.stride ax ≤ L.localLen := by
      rw [hloc, ← Nat.add_mul, Nat.mul_comm (L.stride ax)]
      have h1 : (r.lo ax - L.lo ax) + r.ext ax ≤ L.ext ax := by
        unfold Region.ext Layout.ext; omega
      exact Nat.mul_le_mul_right _ h1
    wp_bind (Usize.div_spec (x := start) (y := slab1) (by omega)) as q hq
    have hqv : q.val = r.lo ax - L.lo ax := by rw [hq, hdiv]
    wp_bind (Usize.mul_spec (x := q) (y := slab1) (by rw [hqv, hslab_eq]; omega)) as ds hds
    have hdsv : ds.val = (r.lo ax - L.lo ax) * L.stride ax := by rw [hds, hqv, hslab_eq]
    wp_bind (Usize.mul_spec (x := ex) (y := slab1) (by rw [hexv, hslab_eq]; omega)) as dl hdl
    have hdlv : dl.val = r.ext ax * L.stride ax := by rw [hdl, hexv, hslab_eq]
    wp_ok
    exact Or.inr ⟨_, rfl, ax, rfl, hlast, hge2, hslab_eq, by dsimp only; rw [hslab_eq]; exact hspos,
      hdsv, hdlv, by dsimp only; rw [hdsv, hdlv]; exact hbound_sum⟩

/-- `packed_walk_strides` computes the exact column-major strides and `max_offset = r.size - 1`
of `r.layout (Equiv.refl _)`. -/
theorem packed_walk_strides_spec (L : Layout (n + 1)) (r : Region (n + 1)) (h : Preflight L r)
    (hmax : L.localLen ≤ Usize.max) (extent stride_out : Slice Std.Usize)
    (he : vals extent = List.ofFn r.ext) (hso : stride_out.length = n + 1) :
    packed_walk_strides extent stride_out ⦃ res =>
      ∃ max_off, res.1 = .Ok max_off ∧
        max_off.val = walkMaxOffset (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r) ∧
        vals res.2 = List.ofFn (regionWalk (r.layout (Equiv.refl (Fin (n + 1)))) r).stride ⦄ := by
  have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
  have hsize_le : r.size ≤ Usize.max := le_trans (preflight_size_le h) hmax
  have hprod_all : (List.ofFn r.ext).prod = r.size := by rw [List.prod_ofFn]; rfl
  have hnz : ∀ x ∈ List.ofFn r.ext, x ≠ 0 := by
    intro x hx; rw [List.mem_ofFn] at hx; obtain ⟨a, rfl⟩ := hx; exact Nat.ne_of_gt (h.ext_pos a)
  have hpos_size : 0 < r.size := Finset.prod_pos fun a _ => h.ext_pos a
  have htake_le : ∀ k, ((List.ofFn r.ext).take k).prod ≤ r.size := fun k => by
    have h1 : ((List.ofFn r.ext).take k).prod * ((List.ofFn r.ext).drop k).prod = r.size := by
      rw [← List.prod_append, List.take_append_drop, hprod_all]
    have h2 : 0 < ((List.ofFn r.ext).drop k).prod :=
      List.prod_pos fun x hx => Nat.pos_of_ne_zero (hnz x (List.mem_of_mem_drop hx))
    calc ((List.ofFn r.ext).take k).prod
        ≤ ((List.ofFn r.ext).take k).prod * ((List.ofFn r.ext).drop k).prod :=
          Nat.le_mul_of_pos_right _ h2
      _ = r.size := h1
  have hnmax := slice_len_le_max extent
  unfold packed_walk_strides
  dsimp only
  rw [ite_eq_right (by rw [usize_eq_iff]; simp [hel]),
    ite_eq_right (by rw [slice_len_bne_iff]; simp [hso, hel])]
  have hloop : packed_walk_strides_loop extent stride_out (Slice.len extent) 1#usize 0#usize ⦃ p =>
      p.1.length = n + 1 ∧ p.2.val = r.size ∧
      ∀ k (hk : k < n + 1), (vals p.1)[k]! = ((List.ofFn r.ext).take k).prod ⦄ := by
    wp_loop packed_walk_strides_loop
      measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => n + 1 - st.2.2.val)
      inv (fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
        st.1.length = n + 1 ∧ st.2.2.val ≤ n + 1 ∧
        st.2.1.val = ((List.ofFn r.ext).take st.2.2.val).prod ∧
        ∀ k < st.2.2.val, (vals st.1)[k]! = ((List.ofFn r.ext).take k).prod)
    · rintro ⟨so, len, ax⟩ ⟨hsl, hax, hlenv, hprev⟩
      dsimp only at hsl hax hlenv hprev ⊢
      unfold packed_walk_strides_loop.body
      by_cases hlt : ax < Slice.len extent
      · have hlt' : ax.val < n + 1 := by simpa [Slice.len_val, hel] using hlt
        simp only [hlt, ↓reduceIte]
        wp_upd so ax len as s rfl
        wp_bind (Slice.index_usize_spec extent ax (by omega)) as ev hev
        have hevv : ev.val = (List.ofFn r.ext)[ax.val]! := by
          rw [hev, ← vals_get extent ax.val (by omega), he]
        have hstep_prod : ((List.ofFn r.ext).take (ax.val + 1)).prod =
            ((List.ofFn r.ext).take ax.val).prod * (List.ofFn r.ext)[ax.val]! := by
          rw [List.take_add_one, List.getElem?_eq_getElem (by simp; omega), Option.toList_some,
            List.prod_append, List.prod_singleton,
            getElem!_pos (List.ofFn r.ext) ax.val (by simp; omega)]
        wp_bind (Usize.mul_spec (x := len) (y := ev) (by
            rw [hlenv, hevv, ← hstep_prod]; exact le_trans (htake_le _) hsize_le)) as len1 hlen1
        wp_add_one ax as ax1 hax1
        wp_ok
        refine ⟨⟨by simp [hsl], by omega, by rw [hlen1, hlenv, hevv, hax1, hstep_prod], fun k hk => ?_⟩,
          by omega⟩
        rcases Nat.lt_or_ge k ax.val with hka | hka
        · have hne : ax.val ≠ k := by omega
          have h1 : (vals (so.set ax len))[k]! = (vals so)[k]! := by
            simp only [vals, List.getElem!_eq_getElem?_getD, Slice.set_val_eq, List.getElem?_map,
              List.getElem?_set_ne hne]
          rw [h1]; exact hprev k hka
        · have : k = ax.val := by omega
          subst this
          have hax_lt_so : ax.val < so.val.length := by
            have : so.val.length = n + 1 := hsl; omega
          have h1 : (vals (so.set ax len))[ax.val]! = len.val := by
            simp only [vals, List.getElem!_eq_getElem?_getD, Slice.set_val_eq, List.getElem?_map,
              List.getElem?_set_self hax_lt_so]
            rfl
          rw [h1]; exact hlenv
      · simp only [hlt, ↓reduceIte]
        have hax_eq : ax.val = n + 1 := by
          have : ¬ ax.val < n + 1 := fun h => hlt (by simpa [Slice.len_val, hel] using h)
          omega
        wp_ok
        refine ⟨hsl, ?_, fun k hk => hprev k (by omega)⟩
        rw [hlenv, hax_eq, List.take_of_length_le (by simp), hprod_all]
    · exact ⟨hso, Nat.zero_le _, by simp, fun k hk => absurd hk (by simp)⟩
  wp_bind hloop as ⟨so1, len⟩ ⟨hsl1, hlen1, hget⟩
  wp_bind (Usize.sub_spec (x := len) (y := 1#usize) (by
      simp only [show (1#usize : Std.Usize).val = 1 from rfl, hlen1]; omega)) as mo ⟨hmo, _⟩
  wp_ok
  refine ⟨mo, rfl, ?_, ?_⟩
  · rw [packedLayout_maxOffset h]; simp only [hmo, hlen1]; rfl
  · refine List.ext_getElem (by rw [vals_length, List.length_ofFn, hsl1]) fun k hk1 hk2 => ?_
    have hk : k < n + 1 := by simpa [List.length_ofFn] using hk2
    rw [← getElem!_pos _ k hk1, hget k hk, List.getElem_ofFn]
    exact (packedLayout_stride r ⟨k, hk⟩).symm

/-- `slab_walk` produces the exact extent slice and `RegionWalkSummary` of
`rebasedWalk (regionWalk L (slabRegion r ax first count)) base`. -/
theorem slab_walk_spec (L : Layout (n + 1)) (r : Region (n + 1)) (h : Preflight L r)
    (hmax : L.localLen ≤ Usize.max) (ax : Fin (n + 1))
    (extent stride : Slice Std.Usize) (start outer_len run_len run_stride max_offset : Std.Usize)
    (axis first count base : Std.Usize)
    (he : vals extent = List.ofFn (regionWalk L r).extent)
    (hs : vals stride = List.ofFn (regionWalk L r).stride)
    (hst : start.val = (regionWalk L r).start)
    (hol : outer_len.val = (regionWalk L r).outerLen)
    (hrl : run_len.val = (regionWalk L r).runLen)
    (hrs : run_stride.val = (regionWalk L r).runStride)
    (hmo : max_offset.val = walkMaxOffset (regionWalk L r))
    (hax : axis.val = ax.val) (hc : 0 < count.val) (hfc : first.val + count.val ≤ r.ext ax)
    (hbase : base.val ≤ (regionWalk L (slabRegion r ax first.val count.val)).start) :
    slab_walk extent stride start outer_len run_len run_stride max_offset axis first count base ⦃ res =>
      let w' := rebasedWalk (regionWalk L (slabRegion r ax first.val count.val)) base.val
      ∃ summary, res.1 = .Ok summary ∧
        vals res.2 = List.ofFn w'.extent ∧
        summary.start.val = w'.start ∧
        summary.outer_len.val = w'.outerLen ∧
        summary.run_len.val = w'.runLen ∧
        summary.run_stride.val = w'.runStride ∧
        summary.max_offset.val = walkMaxOffset w' ⦄ := by
  let r' := slabRegion r ax first.val count.val
  have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
  have hsl : stride.length = n + 1 := by rw [← vals_length, hs, List.length_ofFn]
  have hp' := slabRegion_preflight h ax hc hfc
  have hmax_lt := walkMaxOffset_lt_localLen h
  have hmo_le : walkMaxOffset (regionWalk L r) ≤ Usize.max := by omega
  have hstart_r' : (regionWalk L r').start = (regionWalk L r).start + first.val * L.stride ax :=
    slabRegion_start h ax first.val count.val
  have hmax_r' : walkMaxOffset (regionWalk L r') + (r.ext ax - first.val - count.val) * L.stride ax =
      walkMaxOffset (regionWalk L r) := slabRegion_maxOffset h ax hc hfc
  have hstart_le_max : (regionWalk L r').start ≤ walkMaxOffset (regionWalk L r') := by
    unfold walkMaxOffset; omega
  have hbase' : base.val ≤ (regionWalk L r').start := hbase
  have hmul1_le : first.val * L.stride ax ≤ Usize.max := by omega
  have hadd1_le : (regionWalk L r).start + first.val * L.stride ax ≤ Usize.max := by omega
  have hmul2_le : (r.ext ax - first.val - count.val) * L.stride ax ≤ Usize.max := by omega
  have hadd2_le : (r.ext ax - first.val - count.val) * L.stride ax + base.val ≤
      walkMaxOffset (regionWalk L r) := by omega
  unfold slab_walk
  dsimp only
  rw [ite_eq_right (by rw [usize_eq_iff]; simp [hel]),
    ite_eq_right (by rw [slice_len_bne_iff]; simp [hsl, hel]),
    ite_eq_right (by intro hge; have : n + 1 ≤ axis.val := by simpa [Slice.len_val, hel] using hge
                     omega)]
  wp_bind (Slice.index_usize_spec extent axis (by omega)) as ae hae
  have haev : ae.val = r.ext ax := by
    rw [hae, ← vals_get extent axis.val (by omega), he, list_ofFn_get! _ _ (by omega)]
    simp [regionWalk, hax]
  wp_bind (Slice.index_usize_spec stride axis (by omega)) as astr hastr
  have hastrv : astr.val = L.stride ax := by
    rw [hastr, ← vals_get stride axis.val (by omega), hs, list_ofFn_get! _ _ (by omega)]
    simp [regionWalk, hax]
  wp_bind (Usize.mul_spec (x := first) (y := astr) (by rw [hastrv]; exact hmul1_le)) as i1 hi1
  wp_bind (Usize.add_spec (x := start) (y := i1) (by rw [hst, hi1, hastrv]; exact hadd1_le)) as i2 hi2
  wp_bind (Usize.sub_spec (x := i2) (y := base) (by rw [hi2, hst, hi1, hastrv, ← hstart_r']; exact hbase))
    as ns ⟨hns, _⟩
  wp_bind (Usize.sub_spec (x := ae) (y := first) (by rw [haev]; omega)) as i3 ⟨hi3, _⟩
  wp_bind (Usize.sub_spec (x := i3) (y := count) (by rw [hi3, haev]; omega)) as i4 ⟨hi4, _⟩
  wp_bind (Usize.mul_spec (x := i4) (y := astr) (by rw [hi4, hi3, haev, hastrv]; exact hmul2_le)) as i5 hi5
  wp_bind (Usize.add_spec (x := i5) (y := base) (by
      rw [hi5, hi4, hi3, haev, hastrv]; exact le_trans hadd2_le hmo_le)) as i6 hi6
  wp_bind (Usize.sub_spec (x := max_offset) (y := i6) (by
      rw [hmo, hi6, hi5, hi4, hi3, haev, hastrv]; exact hadd2_le)) as nmo ⟨hnmo, _⟩
  have hbranch :
      (if axis = 0#usize then ok (outer_len, count)
       else do let i7 ← outer_len / ae; let i8 ← i7 * count; ok (i8, run_len)) ⦃ p =>
        p.1.val = (regionWalk L r').outerLen ∧ p.2.val = (regionWalk L r').runLen ⦄ := by
    by_cases h0 : axis = 0#usize
    · rw [ite_eq_left h0]; wp_ok
      have hax0 : ax = 0 := Fin.ext (by rw [← hax, h0]; rfl)
      subst hax0
      exact ⟨by rw [hol]; exact (slabRegion_outerLen_zero L r first.val count.val).symm,
        by simp [r', Walk.runLen, regionWalk, slabRegion_ext]⟩
    · rw [ite_eq_right h0]
      have hax_ne : ax ≠ 0 := fun heq => h0 (by apply UScalar.eq_of_val_eq; rw [hax, heq]; rfl)
      obtain ⟨j0, rfl⟩ := Fin.exists_succ_eq.mpr hax_ne
      have hpos_j := h.ext_pos j0.succ
      have hol_le : (regionWalk L r').outerLen ≤ Usize.max := by
        have h1 : (regionWalk L r').outerLen ≤ r'.size := by
          rw [← regionWalk_size L r']
          exact Nat.le_mul_of_pos_right _ (hp'.ext_pos 0)
        exact le_trans h1 (le_trans (preflight_size_le hp') hmax)
      wp_bind (Usize.div_spec (x := outer_len) (y := ae) (by rw [haev]; omega)) as i7 hi7
      have hmul_eq : i7.val * count.val = (regionWalk L r').outerLen := by
        rw [hi7, hol, haev]; exact (slabRegion_outerLen_succ L r h.ext_pos j0 first.val count.val).symm
      wp_bind (Usize.mul_spec (x := i7) (y := count) (by rw [hmul_eq]; exact hol_le)) as i8 hi8
      wp_ok
      refine ⟨by rw [hi8, hmul_eq], ?_⟩
      rw [hrl]
      simp [r', Walk.runLen, regionWalk, slabRegion_ext, Ne.symm (Fin.succ_ne_zero j0)]
  wp_bind hbranch as ⟨nol, nrl⟩ ⟨hnol, hnrl⟩
  have hax_lt_ext : axis.val < extent.val.length := by
    have : extent.val.length = n + 1 := hel; omega
  wp_upd extent axis count as ext1 rfl
  wp_ok
  refine ⟨_, rfl, ?_, ?_, hnol, hnrl, hrs, ?_⟩
  · refine List.ext_getElem (by simp [vals_length, hel]) fun k hk1 hk2 => ?_
    have hk : k < n + 1 := by simpa [List.length_ofFn] using hk2
    rw [← getElem!_pos _ k hk1, List.getElem_ofFn]
    simp only [rebasedWalk, regionWalk, slabRegion_ext]
    by_cases hka : k = ax.val
    · have hax_eq : axis.val = k := by omega
      have h1 : (vals (extent.set axis count))[k]! = count.val := by
        simp only [vals, List.getElem!_eq_getElem?_getD, Slice.set_val_eq, List.getElem?_map,
          hax_eq, List.getElem?_set_self (show k < extent.val.length by omega)]
        rfl
      rw [h1, ite_eq_left (Fin.ext hka)]
    · have hne : axis.val ≠ k := by omega
      have hfin_ne : (⟨k, hk⟩ : Fin (n + 1)) ≠ ax := fun heq => hka (congrArg Fin.val heq)
      have h1 : (vals (extent.set axis count))[k]! = (vals extent)[k]! := by
        simp only [vals, List.getElem!_eq_getElem?_getD, Slice.set_val_eq, List.getElem?_map,
          List.getElem?_set_ne hne]
      rw [h1, he, list_ofFn_get! _ _ hk, ite_eq_right hfin_ne]; rfl
  · simp only [rebasedWalk]; rw [hns, hi2, hst, hi1, hastrv, ← hstart_r']
  · change nmo.val = walkMaxOffset (rebasedWalk (regionWalk L r') base.val)
    rw [hnmo, hmo, hi6, hi5, hi4, hi3, haev, hastrv]
    have hreb_max : walkMaxOffset (rebasedWalk (regionWalk L r') base.val) =
        walkMaxOffset (regionWalk L r') - base.val := by
      unfold walkMaxOffset rebasedWalk; dsimp only
      unfold walkMaxOffset at hstart_le_max
      omega
    rw [hreb_max]; omega

end Kernels

/-! ## Single-slab copy and disjoint-partition reassembly -/

section SlabExecution

variable {n : ℕ}

/-- One slab copy (`slab_walk` on source with `base = 0`, `slab_walk` on destination with
`base = dst_start + first * slab`, and `copy_region false false` on `part`): writes `src[Ls.off g]`
into `part[Ld.off g - base]` for every coordinate `g` in the slab, and preserves every other slot
of `part`. -/
theorem slab_copy_between_spec (Ls Ld : Layout (n + 1)) (r : Region (n + 1))
    (hs : Preflight Ls r) (hd : Preflight Ld r)
    (hmaxS : Ls.localLen ≤ Usize.max) (hmaxD : Ld.localLen ≤ Usize.max)
    (ax : Fin (n + 1)) (hlast : Ld.perm.symm ax = Fin.last n)
    (extent sstride dstride sc dc : Slice Std.Usize)
    (outer_len run_len sstart srs smax dstart drs dmax : Std.Usize)
    (axis first count base : Std.Usize) (src part : Slice T)
    (he : vals extent = List.ofFn (regionWalk Ls r).extent)
    (hsS : vals sstride = List.ofFn (regionWalk Ls r).stride)
    (hsD : vals dstride = List.ofFn (regionWalk Ld r).stride)
    (hol : outer_len.val = (regionWalk Ls r).outerLen)
    (hrl : run_len.val = (regionWalk Ls r).runLen)
    (hstS : sstart.val = (regionWalk Ls r).start) (hstD : dstart.val = (regionWalk Ld r).start)
    (hrsS : srs.val = (regionWalk Ls r).runStride) (hrsD : drs.val = (regionWalk Ld r).runStride)
    (hmoS : smax.val = walkMaxOffset (regionWalk Ls r))
    (hmoD : dmax.val = walkMaxOffset (regionWalk Ld r))
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hax : axis.val = ax.val) (hc : 0 < count.val) (hfc : first.val + count.val ≤ r.ext ax)
    (hbase : base.val = (r.lo ax - Ld.lo ax) * Ld.stride ax + first.val * Ld.stride ax)
    (hsrc : Ls.localLen ≤ src.length) (hpart : part.length = count.val * Ld.stride ax) :
    ∃ ssum sext dsum dext c1 c2 part',
      slab_walk extent sstride sstart outer_len run_len srs smax axis first count 0#usize =
        ok (.Ok ssum, sext) ∧
      slab_walk extent dstride dstart outer_len run_len drs dmax axis first count base =
        ok (.Ok dsum, dext) ∧
      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride sstride sc false
        dsum.start dsum.run_stride dstride dc src part = ok (.Ok (), c1, c2, part') ∧
      part'.length = part.length ∧
      (∀ g ∈ (slabRegion r ax first.val count.val).toSet,
        base.val ≤ Ld.off g ∧ Ld.off g - base.val < part.length ∧
        part'.val[Ld.off g - base.val]? = src.val[Ls.off g]?) ∧
      (∀ y < part.length,
        (∀ g ∈ (slabRegion r ax first.val count.val).toSet, base.val + y ≠ Ld.off g) →
        part'.val[y]? = part.val[y]?) := by
  let r' := slabRegion r ax first.val count.val
  have hpS' := slabRegion_preflight hs ax hc hfc
  have hpD' := slabRegion_preflight hd ax hc hfc
  obtain ⟨hbase_le, hbD⟩ := rebasedWalk_sideBound hd hlast hc hfc part.length (le_of_eq hpart.symm)
  have hbase_le' : base.val ≤ (regionWalk Ld r').start := by rw [hbase]; exact hbase_le
  have hbD' : SideBound false (rebasedWalk (regionWalk Ld r') base.val) part.length := by
    rw [hbase]; exact hbD
  have heD : vals extent = List.ofFn (regionWalk Ld r).extent := he
  have holD : outer_len.val = (regionWalk Ld r).outerLen := hol
  have hrlD : run_len.val = (regionWalk Ld r).runLen := hrl
  obtain ⟨⟨sres, sext⟩, hsrun, ssum, rfl, hsext, hsstart, hsol, _, hsrs, _⟩ := wp_spec_to_exists
    (slab_walk_spec Ls r hs hmaxS ax extent sstride sstart outer_len run_len srs smax axis first
      count 0#usize he hsS hstS hol hrl hrsS hmoS hax hc hfc (Nat.zero_le _))
  obtain ⟨⟨dres, dext⟩, hdrun, dsum, rfl, _, hdstart, _, _, hdrs, _⟩ := wp_spec_to_exists
    (slab_walk_spec Ld r hd hmaxD ax extent dstride dstart outer_len run_len drs dmax axis first
      count base heD hsD hstD holD hrlD hrsD hmoD hax hc hfc hbase_le')
  have hs_rebase : rebasedWalk (regionWalk Ls r') 0 = regionWalk Ls r' := by
    cases regionWalk Ls r'; simp [rebasedWalk]
  dsimp only at hsext hsstart hsol hsrs hdstart hdrs
  change vals sext = List.ofFn (rebasedWalk (regionWalk Ls r') 0).extent at hsext
  change ssum.start.val = (rebasedWalk (regionWalk Ls r') 0).start at hsstart
  change ssum.outer_len.val = (rebasedWalk (regionWalk Ls r') 0).outerLen at hsol
  change ssum.run_stride.val = (rebasedWalk (regionWalk Ls r') 0).runStride at hsrs
  rw [hs_rebase] at hsext hsstart hsol hsrs
  have hsize : (regionWalk Ls r').outerLen * (regionWalk Ls r').runLen ≤ Usize.max := by
    rw [regionWalk_size]; exact le_trans (preflight_size_le hpS') hmaxS
  have hbS := sideBound_storage hpS' src.length hsrc
  have hinj := rebasedWalk_writesInj hpD' (regionWalk Ls r') rfl base.val hbase_le'
  obtain ⟨⟨cres, c1, c2, part'⟩, hcrun, hcok, hv⟩ := wp_spec_to_exists
    (copy_region_spec (inst := inst) false false (regionWalk Ls r')
      (rebasedWalk (regionWalk Ld r') base.val) rfl hpS'.ext_pos sext sstride dstride sc dc
      ssum.outer_len ssum.start ssum.run_stride dsum.start dsum.run_stride src part
      hsext hsol hsS hsD hsstart hdstart hsrs hdrs hcS hcD hzS hzD hbS hbD' hinj hsize)
  dsimp only at hcok hv
  subst hcok
  obtain ⟨g1, g2⟩ := laneWrites_get false false (regionWalk Ls r')
    (rebasedWalk (regionWalk Ld r') base.val) src.val part.val hinj hbS hbD' rfl rfl
  have hlen' : part'.length = part.length := by
    show part'.val.length = part.val.length
    rw [hv, length_writeAll]
  refine ⟨ssum, sext, dsum, dext, c1, c2, part', hsrun, hdrun, hcrun, hlen', ?_, ?_⟩
  · intro g hg
    obtain ⟨hp, hi, hk⟩ := slot_run hpS' (r'.payload g) (Region.payload_lt r' g hg)
    let p := r'.payload g / (regionWalk Ls r').runLen
    let i := r'.payload g % (regionWalk Ls r').runLen
    have hcoord : r'.payloadCoord (p * (regionWalk Ls r').runLen + i) = g := by
      rw [hk, Region.payloadCoord_payload r' g hg]
    have hSidx : sideIdx false (regionWalk Ls r') p i = Ls.off g := by
      simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
      rw [cursorAt_off hpS' p i hp hi, hcoord]
    have hDidx0 : sideIdx false (regionWalk Ld r') p i = Ld.off g := by
      simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
      rw [cursorAt_off hpD' p i hp hi]
      change Ld.off (r'.payloadCoord (p * (regionWalk Ls r').runLen + i)) = Ld.off g
      rw [hcoord]
    obtain ⟨hb_ge, hDidx⟩ := rebasedWalk_sideIdx (regionWalk Ld r') base.val hbase_le' p i hp
    have hlt := sideIdx_lt false (rebasedWalk (regionWalk Ld r') base.val) part.length hbD' p i hp hi
    rw [hDidx, hDidx0] at hlt
    refine ⟨by omega, hlt, ?_⟩
    have hget := g1 p hp i hi
    rw [← hv, hSidx, hDidx, hDidx0] at hget
    exact hget
  · intro y hy hnot
    rw [hv]
    refine g2 y fun p hp i hi heq => ?_
    obtain ⟨g, hg, hp_eq, hi_eq⟩ := lane_coord hpD' hp hi
    have hcoord : r'.payloadCoord (p * (regionWalk Ld r').runLen + i) = g := by
      have hk := (slot_run hpD' (r'.payload g) (Region.payload_lt r' g hg)).2.2
      rw [← hp_eq, ← hi_eq, hk, Region.payloadCoord_payload r' g hg]
    obtain ⟨hb_ge, hDidx⟩ := rebasedWalk_sideIdx (regionWalk Ld r') base.val hbase_le' p i hp
    have hDidx0 : sideIdx false (regionWalk Ld r') p i = Ld.off g := by
      simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
      rw [cursorAt_off hpD' p i hp hi, hcoord]
    rw [hDidx, hDidx0] at heq
    exact hnot g hg (by omega)

/-- Reassembling disjoint slab outputs over any `CoversSlabs (r.ext ax) slabs` recovers the exact
whole-region copy for every lane `(p, i)` and preserves every unwritten slot of `dst`. -/
lemma slab_reassemble (Ls Ld : Layout (n + 1)) (r : Region (n + 1))
    (hs : Preflight Ls r) (hd : Preflight Ld r)
    (ax : Fin (n + 1))
    (src dst dstFinal : List T) (slabs : List (ℕ × ℕ)) (hcov : CoversSlabs (r.ext ax) slabs)
    (houtside : ∀ x, x < (r.lo ax - Ld.lo ax) * Ld.stride ax ∨
      (r.lo ax - Ld.lo ax) * Ld.stride ax + r.ext ax * Ld.stride ax ≤ x → dstFinal[x]? = dst[x]?)
    (hinside : ∀ s ∈ slabs,
      let base := (r.lo ax - Ld.lo ax) * Ld.stride ax + s.1 * Ld.stride ax
      (∀ g ∈ (slabRegion r ax s.1 s.2).toSet, dstFinal[Ld.off g]? = src[Ls.off g]?) ∧
      (∀ y < s.2 * Ld.stride ax,
        (∀ g ∈ (slabRegion r ax s.1 s.2).toSet, base + y ≠ Ld.off g) →
        dstFinal[base + y]? = dst[base + y]?)) :
    (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
      dstFinal[sideIdx false (regionWalk Ld r) p i]? = src[sideIdx false (regionWalk Ls r) p i]?) ∧
    (∀ x, (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
        x ≠ sideIdx false (regionWalk Ld r) p i) → dstFinal[x]? = dst[x]?) := by
  have hspos : 0 < Ld.stride ax := layout_stride_pos hd ax
  refine ⟨fun p hp i hi => ?_, fun x hx => ?_⟩
  · obtain ⟨g, hg, hp_eq, hi_eq⟩ := lane_coord hs hp hi
    have hcoord : r.payloadCoord (p * (regionWalk Ls r).runLen + i) = g := by
      have hk := (slot_run hs (r.payload g) (Region.payload_lt r g hg)).2.2
      rw [← hp_eq, ← hi_eq, hk, Region.payloadCoord_payload r g hg]
    have hS : sideIdx false (regionWalk Ls r) p i = Ls.off g := by
      simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
      rw [cursorAt_off hs p i hp hi, hcoord]
    have hD : sideIdx false (regionWalk Ld r) p i = Ld.off g := by
      simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
      rw [cursorAt_off hd p i hp hi]
      change Ld.off (r.payloadCoord (p * (regionWalk Ls r).runLen + i)) = Ld.off g
      rw [hcoord]
    have hk_lt : g ax - r.lo ax < r.ext ax := by
      have := hg ax; unfold Region.ext; omega
    obtain ⟨s, hsmem, hs1, hs2⟩ := hcov.2 (g ax - r.lo ax) hk_lt
    have hg' : g ∈ (slabRegion r ax s.1 s.2).toSet :=
      (slabRegion_mem_iff r ax (hcov.1 s hsmem).2 g).mpr ⟨hg, hs1, hs2⟩
    rw [hS, hD]
    exact (hinside s hsmem).1 g hg'
  · let dstStart := (r.lo ax - Ld.lo ax) * Ld.stride ax
    let dstLen := r.ext ax * Ld.stride ax
    by_cases hrange : dstStart ≤ x ∧ x < dstStart + dstLen
    · let k := (x - dstStart) / Ld.stride ax
      have hk_lt : k < r.ext ax := by
        have : x - dstStart < r.ext ax * Ld.stride ax := by omega
        exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
      obtain ⟨s, hsmem, hs1, hs2⟩ := hcov.2 k hk_lt
      let base := dstStart + s.1 * Ld.stride ax
      have hdiv_mod : k * Ld.stride ax + (x - dstStart) % Ld.stride ax = x - dstStart :=
        Nat.div_add_mod' (x - dstStart) (Ld.stride ax)
      have hmod_lt := Nat.mod_lt (x - dstStart) hspos
      have hbase_le_x : base ≤ x := by
        have : s.1 * Ld.stride ax ≤ k * Ld.stride ax := Nat.mul_le_mul_right _ hs1
        omega
      have hx_lt_end : x < base + s.2 * Ld.stride ax := by
        have h1 : (k + 1) * Ld.stride ax ≤ (s.1 + s.2) * Ld.stride ax :=
          Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.add_mul, Nat.one_mul] at h1
        omega
      let y := x - base
      have hy_lt : y < s.2 * Ld.stride ax := by omega
      have hxy : base + y = x := by omega
      rw [← hxy]
      refine (hinside s hsmem).2 y hy_lt fun g hg' heq => ?_
      have hg : g ∈ r.toSet := ((slabRegion_mem_iff r ax (hcov.1 s hsmem).2 g).mp hg').1
      obtain ⟨hp, hi, hk⟩ := slot_run hs (r.payload g) (Region.payload_lt r g hg)
      let p := r.payload g / (regionWalk Ls r).runLen
      let i := r.payload g % (regionWalk Ls r).runLen
      have hcoord : r.payloadCoord (p * (regionWalk Ls r).runLen + i) = g := by
        rw [hk, Region.payloadCoord_payload r g hg]
      have hD : sideIdx false (regionWalk Ld r) p i = Ld.off g := by
        simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
        rw [cursorAt_off hd p i hp hi]
        change Ld.off (r.payloadCoord (p * (regionWalk Ls r).runLen + i)) = Ld.off g
        rw [hcoord]
      exact hx p hp i hi (by omega)
    · exact houtside x (by omega)

end SlabExecution

/-! ## Combined coverage finals (#445, 6b2b1) -/

section Finals

variable {n : ℕ}

/-- **Full-domain `transfer_region_regions` lanes (`Serial` and `Exec`).**
Covers both paths of `transfer_region_regions`:
1. Whole-block `copy_region` (`Serial::copy`, pack `b = true`, and `Exec::copy` serial, small,
   multi-batch, or unsplit fallback): copies every lane `i` of every run `p` between
   `payloadStart` and `runIndex` at `Walk.cursorAt p`, preserving unwritten destination slots.
2. Single-batch parallel `Exec::copy` unpack (`b = false`): `select_slab_split` either returns
   `Ok none` (falling back to whole-block `copy_region`) or `Ok (some split)` inside `[0, localLen)`
   such that `packed_walk_strides` builds the packed source walk, every slab `(first, count)` runs
   `slab_walk` (packed source `base = 0`, destination `base = dst_start + first * slab`) and
   `copy_region(false, false)` with `Ok ()`, and reassembling the slabs of any covering partition
   `CoversSlabs (r.ext ax) slabs` writes the exact same `payloadStart` / `runIndex (cursorAt)` lanes
   and preserves every unwritten slot of `dst`. -/
theorem copy_region_lanes_final (b : Bool) (L : Layout (n + 1)) (r : Region (n + 1))
    (h : Preflight L r) (hmax : L.localLen ≤ Usize.max)
    (extent stride pstride_buf sc dc : Slice Std.Usize)
    (outer_len run_len start rs max_off : Std.Usize) (src dst : Slice T)
    (he : vals extent = List.ofFn (regionWalk L r).extent)
    (hs : vals stride = List.ofFn (regionWalk L r).stride)
    (hpsb : pstride_buf.length = n + 1)
    (hst : start.val = (regionWalk L r).start) (hrs : rs.val = (regionWalk L r).runStride)
    (hol : outer_len.val = (regionWalk L r).outerLen)
    (hrl : run_len.val = (regionWalk L r).runLen)
    (hmo : max_off.val = walkMaxOffset (regionWalk L r))
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hsrc : (if b then L.localLen else r.size) ≤ src.length)
    (hdst : (if b then r.size else L.localLen) ≤ dst.length) :
    (∃ c1 c2 dst', copy_region inst extent outer_len (!b) start rs stride sc b start rs stride dc
        src dst = ok (.Ok (), c1, c2, dst') ∧
      (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
        dst'.val[if b then payloadStart (regionWalk L r).runLen p + i
            else runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i]? =
          src.val[if b then runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i
            else payloadStart (regionWalk L r).runLen p + i]?) ∧
      ∀ x, (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
          x ≠ if b then payloadStart (regionWalk L r).runLen p + i
            else runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i) →
        dst'.val[x]? = dst.val[x]?) ∧
    (b = false →
      ∃ splitOpt, select_slab_split extent stride start = ok (.Ok splitOpt) ∧
        ∀ split, splitOpt = some split →
          split.dst_start.val + split.dst_len.val ≤ L.localLen ∧
          ∃ pmax pstride, packed_walk_strides extent pstride_buf = ok (.Ok pmax, pstride) ∧
            ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
              (∀ (first count base : Std.Usize) (part : Slice T),
                0 < count.val → first.val + count.val ≤ r.ext ax →
                base.val = split.dst_start.val + first.val * split.slab.val →
                part.length = count.val * split.slab.val →
                ∃ ssum sext dsum dext c1 c2 part',
                  slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                    first count 0#usize = ok (.Ok ssum, sext) ∧
                  slab_walk extent stride start outer_len run_len rs max_off split.axis
                    first count base = ok (.Ok dsum, dext) ∧
                  copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                    false dsum.start dsum.run_stride stride dc src part =
                      ok (.Ok (), c1, c2, part') ∧
                  part'.length = part.length) ∧
              ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                CoversSlabs (r.ext ax) slabs →
                (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  dstFinal[x]? = dst.val[x]?) →
                (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                      first count 0#usize = ok (.Ok ssum, sext) →
                    slab_walk extent stride start outer_len run_len rs max_off split.axis
                      first count base = ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                      false dsum.start dsum.run_stride stride dc src part =
                        ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
                  dstFinal[runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i]? =
                    src.val[payloadStart (regionWalk L r).runLen p + i]?) ∧
                (∀ x, (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
                    x ≠ runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i) →
                  dstFinal[x]? = dst.val[x]?)) := by
  refine ⟨RegionCopy.copy_region_lanes_final (inst := inst) b L r h hmax extent stride sc dc
    outer_len start rs src dst he hs hst hrs hol hcS hcD hzS hzD hsrc hdst, ?_⟩
  intro hb
  subst hb
  simp only [Bool.false_eq_true, ↓reduceIte] at hsrc hdst
  obtain ⟨res, hsel, hsel_spec⟩ := wp_spec_to_exists (select_slab_split_spec L r h hmax extent stride
    start he hs hst)
  rcases hsel_spec with rfl | ⟨split, rfl, ax, hax, hlast, hge2, hslab, hslab_pos, hds, hdl, hbound⟩
  · exact ⟨none, hsel, fun _ hnone => nomatch hnone⟩
  · refine ⟨some split, hsel, fun split' hsome => ?_⟩
    cases hsome
    let Lp := r.layout (Equiv.refl (Fin (n + 1)))
    have hpS := packedLayout_preflight h
    have hmaxS : Lp.localLen ≤ Usize.max := le_trans (preflight_size_le h) hmax
    obtain ⟨⟨pres, pstride⟩, hpack, pmax, rfl, hpmax, hpstride⟩ := wp_spec_to_exists
      (packed_walk_strides_spec L r h hmax extent pstride_buf he hpsb)
    have hslab_call := fun (first count base : Std.Usize) (part : Slice T)
        (hc : 0 < count.val) (hfc : first.val + count.val ≤ r.ext ax)
        (hbase : base.val = split.dst_start.val + first.val * split.slab.val)
        (hpart : part.length = count.val * split.slab.val) =>
      slab_copy_between_spec (inst := inst) Lp L r hpS h hmaxS hmax ax hlast
        extent pstride stride sc dc outer_len run_len 0#usize 1#usize pmax start rs max_off
        split.axis first count base src part he hpstride hs hol hrl
        (by rw [packedLayout_start]; rfl) hst (by rw [packedLayout_runStride]; rfl) hrs
        hpmax hmo hcS hcD hzS hzD hax hc hfc (by rw [hbase, hds, hslab]) hsrc
        (by rw [hpart, hslab])
    refine ⟨hbound, pmax, pstride, hpack, ax, hax, ?_, ?_⟩
    · intro first count base part hc hfc hbase hpart
      obtain ⟨ssum, sext, dsum, dext, c1, c2, part', h1, h2, h3, hlen, -, -⟩ :=
        hslab_call first count base part hc hfc hbase hpart
      exact ⟨ssum, sext, dsum, dext, c1, c2, part', h1, h2, h3, hlen⟩
    · intro slabs dstFinal hcov hout hin
      have hre := slab_reassemble Lp L r hpS h ax src.val dst.val dstFinal slabs hcov
        (fun x hx => hout x (by rw [hds, hdl]; exact hx)) (fun s hsmem => by
          obtain ⟨hs2_pos, hs_le⟩ := hcov.1 s hsmem
          have hfirst_le : s.1 ≤ Usize.max := by
            have : s.1 ≤ r.ext ax := by omega
            have : r.ext ax ≤ L.localLen := by
              rw [outermost_localLen hlast]
              have := h.lo_le ax; have := h.hi_le ax
              have : r.ext ax ≤ L.ext ax := by unfold Region.ext Layout.ext; omega
              exact le_trans this (Nat.le_mul_of_pos_left _ (layout_stride_pos h ax))
            omega
          have hcount_le : s.2 ≤ Usize.max := by
            have : s.2 ≤ r.ext ax := by omega
            have : r.ext ax ≤ L.localLen := by
              rw [outermost_localLen hlast]
              have := h.lo_le ax; have := h.hi_le ax
              have : r.ext ax ≤ L.ext ax := by unfold Region.ext Layout.ext; omega
              exact le_trans this (Nat.le_mul_of_pos_left _ (layout_stride_pos h ax))
            omega
          have hbase_le : (r.lo ax - L.lo ax) * L.stride ax + s.1 * L.stride ax ≤ Usize.max := by
            have : s.1 * L.stride ax ≤ r.ext ax * L.stride ax :=
              Nat.mul_le_mul_right _ (by omega)
            omega
          let first_u : Std.Usize := mkUsize s.1 hfirst_le
          let count_u : Std.Usize := mkUsize s.2 hcount_le
          let base_u : Std.Usize := mkUsize ((r.lo ax - L.lo ax) * L.stride ax + s.1 * L.stride ax) hbase_le
          have hbase_end : base_u.val + s.2 * L.stride ax ≤ dst.val.length := by
            have hmul : (s.1 + s.2) * L.stride ax ≤ r.ext ax * L.stride ax :=
              Nat.mul_le_mul_right _ hs_le
            rw [Nat.add_mul] at hmul
            have : L.localLen ≤ dst.val.length := hdst
            show (r.lo ax - L.lo ax) * L.stride ax + s.1 * L.stride ax + s.2 * L.stride ax ≤ dst.val.length
            omega
          let part_list : List T := (dst.val.drop base_u.val).take (s.2 * L.stride ax)
          have hpart_len : part_list.length = s.2 * L.stride ax := by
            simp only [part_list, List.length_take, List.length_drop]; omega
          have hpart_max : part_list.length ≤ Usize.max := by
            have := slice_len_le_max dst
            show part_list.length ≤ Usize.max
            simp only [Slice.length] at this; omega
          let part : Slice T := Slice.from part_list hpart_max
          have hpart_val : part.val = part_list := Slice.from_val part_list hpart_max
          have hpart_len' : part.length = s.2 * L.stride ax := by
            show part.val.length = s.2 * L.stride ax; rw [hpart_val]; exact hpart_len
          have hpart_get : ∀ y < part.length, part.val[y]? = dst.val[base_u.val + y]? := fun y hy => by
            rw [hpart_val]
            simp only [part_list, List.getElem?_take, List.getElem?_drop]
            rw [ite_eq_left (by rw [hpart_len'] at hy; exact hy)]
          obtain ⟨ssum, sext, dsum, dext, c1, c2, part', h1, h2, h3, -, hwrite, hpres⟩ :=
            hslab_call first_u count_u base_u part (by rw [mkUsize_val]; exact hs2_pos)
              (by rw [mkUsize_val, mkUsize_val]; exact hs_le)
              (by show (r.lo ax - L.lo ax) * L.stride ax + s.1 * L.stride ax =
                    split.dst_start.val + s.1 * split.slab.val; rw [hds, hslab])
              (by rw [hpart_len', hslab]; rfl)
          have hagree := hin s hsmem first_u count_u base_u part rfl rfl
            (by show (r.lo ax - L.lo ax) * L.stride ax + s.1 * L.stride ax =
                  split.dst_start.val + s.1 * split.slab.val; rw [hds, hslab])
            (by rw [hpart_len', hslab])
            hpart_get ssum sext dsum dext c1 c2 part' h1 h2 h3
          refine ⟨fun g hg => ?_, fun y hy hnot => ?_⟩
          · obtain ⟨hge_b, hlt_p, hget⟩ := hwrite g hg
            have hadd : base_u.val + (L.off g - base_u.val) = L.off g := by omega
            rw [← hadd, hagree (L.off g - base_u.val) hlt_p, hget]
          · have hy' : y < part.length := by rw [hpart_len']; exact hy
            change dstFinal[base_u.val + y]? = dst.val[base_u.val + y]?
            rw [hagree y hy', hpres y hy' hnot, hpart_get y hy'])
      have hsrc_eq : ∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
          sideIdx false (regionWalk Lp r) p i = payloadStart (regionWalk L r).runLen p + i := fun p hp i hi => by
        simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq, payloadStart_eq]
        rw [cursorAt_off hpS p i hp hi, ← Region.payload_eq_off_identity]
        exact Region.payload_payloadCoord r h.ext_pos _ (slot_lt Lp p i hp hi)
      refine ⟨fun p hp i hi => ?_, fun x hx => ?_⟩
      · have h1 := hre.1 p hp i hi
        rw [hsrc_eq p hp i hi] at h1
        simpa only [sideIdx, Bool.false_eq_true, ↓reduceIte] using h1
      · exact hre.2 x fun p hp i hi => by
          simpa only [sideIdx, Bool.false_eq_true, ↓reduceIte] using hx p hp i hi

/-- **Full-domain `transfer_region_regions` `payloadCopy` (`Serial` and `Exec`).**
Same two-path statement as `copy_region_lanes_final`, written with `payloadCopy`. -/
theorem copy_region_payloadCopy_final (b : Bool) (L : Layout (n + 1)) (r : Region (n + 1))
    (h : Preflight L r) (hmax : L.localLen ≤ Usize.max)
    (extent stride pstride_buf sc dc : Slice Std.Usize)
    (outer_len run_len start rs max_off : Std.Usize) (src dst : Slice T)
    (he : vals extent = List.ofFn (regionWalk L r).extent)
    (hs : vals stride = List.ofFn (regionWalk L r).stride)
    (hpsb : pstride_buf.length = n + 1)
    (hst : start.val = (regionWalk L r).start) (hrs : rs.val = (regionWalk L r).runStride)
    (hol : outer_len.val = (regionWalk L r).outerLen)
    (hrl : run_len.val = (regionWalk L r).runLen)
    (hmo : max_off.val = walkMaxOffset (regionWalk L r))
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hsrc : (if b then L.localLen else r.size) ≤ src.length)
    (hdst : (if b then r.size else L.localLen) ≤ dst.length) :
    (∃ c1 c2 dst', copy_region inst extent outer_len (!b) start rs stride sc b start rs stride dc
        src dst = ok (.Ok (), c1, c2, dst') ∧
      (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
        dst'.val[(payloadCopy (regionWalk L r) b p i).2]? =
          src.val[(payloadCopy (regionWalk L r) b p i).1]?) ∧
      ∀ x, (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
          x ≠ (payloadCopy (regionWalk L r) b p i).2) → dst'.val[x]? = dst.val[x]?) ∧
    (b = false →
      ∃ splitOpt, select_slab_split extent stride start = ok (.Ok splitOpt) ∧
        ∀ split, splitOpt = some split →
          split.dst_start.val + split.dst_len.val ≤ L.localLen ∧
          ∃ pmax pstride, packed_walk_strides extent pstride_buf = ok (.Ok pmax, pstride) ∧
            ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
              (∀ (first count base : Std.Usize) (part : Slice T),
                0 < count.val → first.val + count.val ≤ r.ext ax →
                base.val = split.dst_start.val + first.val * split.slab.val →
                part.length = count.val * split.slab.val →
                ∃ ssum sext dsum dext c1 c2 part',
                  slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                    first count 0#usize = ok (.Ok ssum, sext) ∧
                  slab_walk extent stride start outer_len run_len rs max_off split.axis
                    first count base = ok (.Ok dsum, dext) ∧
                  copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                    false dsum.start dsum.run_stride stride dc src part =
                      ok (.Ok (), c1, c2, part') ∧
                  part'.length = part.length) ∧
              ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                CoversSlabs (r.ext ax) slabs →
                (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  dstFinal[x]? = dst.val[x]?) →
                (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                  first.val = s.1 → count.val = s.2 →
                  base.val = split.dst_start.val + s.1 * split.slab.val →
                  part.length = s.2 * split.slab.val →
                  (∀ y < part.length, part.val[y]? = dst.val[base.val + y]?) →
                  ∀ ssum sext dsum dext c1 c2 part',
                    slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                      first count 0#usize = ok (.Ok ssum, sext) →
                    slab_walk extent stride start outer_len run_len rs max_off split.axis
                      first count base = ok (.Ok dsum, dext) →
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                      false dsum.start dsum.run_stride stride dc src part =
                        ok (.Ok (), c1, c2, part') →
                    ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
                  dstFinal[(payloadCopy (regionWalk L r) false p i).2]? =
                    src.val[(payloadCopy (regionWalk L r) false p i).1]?) ∧
                (∀ x, (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
                    x ≠ (payloadCopy (regionWalk L r) false p i).2) →
                  dstFinal[x]? = dst.val[x]?)) := by
  obtain ⟨⟨c1, c2, dst', hrun, h1, h2⟩, hslab⟩ := copy_region_lanes_final (inst := inst) b L r h hmax
    extent stride pstride_buf sc dc outer_len run_len start rs max_off src dst he hs hpsb hst hrs
    hol hrl hmo hcS hcD hzS hzD hsrc hdst
  refine ⟨⟨c1, c2, dst', hrun, fun p hp i hi => ?_, fun x hx => h2 x fun p hp i hi => ?_⟩, ?_⟩
  · have := h1 p hp i hi; cases b <;> simpa [payloadCopy] using this
  · have := hx p hp i hi; cases b <;> simpa [payloadCopy] using this
  · intro hb
    obtain ⟨splitOpt, hsel, hrest⟩ := hslab hb
    refine ⟨splitOpt, hsel, fun split hsome => ?_⟩
    obtain ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, hreas⟩ := hrest split hsome
    refine ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, fun slabs dstFinal hcov hout hin => ?_⟩
    obtain ⟨g1, g2⟩ := hreas slabs dstFinal hcov hout hin
    exact ⟨fun p hp i hi => by simpa [payloadCopy] using g1 p hp i hi,
      fun x hx => g2 x fun p hp i hi => by simpa [payloadCopy] using hx p hp i hi⟩

/-- **Full-domain `copy_self_region_regions` `betweenCopy` (`Serial` and `Exec`).**
Covers both whole-block `copy_region(false, false)` (`Serial::copy`, `Exec::copy` serial, small,
multi-batch, or unsplit fallback) and single-batch parallel `Exec::copy` slab splitting
(`select_slab_split`, `slab_walk` on source with `base = 0` and on destination with
`base = dst_start + first * slab`, `copy_region(false, false)`, and reassembly over any covering
slab partition). -/
theorem copy_region_betweenCopy_final (Ls Ld : Layout (n + 1)) (r : Region (n + 1))
    (hs : Preflight Ls r) (hd : Preflight Ld r)
    (hmaxS : Ls.localLen ≤ Usize.max) (hmaxD : Ld.localLen ≤ Usize.max)
    (extent sstride dstride sc dc : Slice Std.Usize)
    (outer_len run_len sstart srs smax dstart drs dmax : Std.Usize) (src dst : Slice T)
    (he : vals extent = List.ofFn (regionWalk Ls r).extent)
    (hsS : vals sstride = List.ofFn (regionWalk Ls r).stride)
    (hsD : vals dstride = List.ofFn (regionWalk Ld r).stride)
    (hstS : sstart.val = (regionWalk Ls r).start) (hstD : dstart.val = (regionWalk Ld r).start)
    (hrsS : srs.val = (regionWalk Ls r).runStride) (hrsD : drs.val = (regionWalk Ld r).runStride)
    (hol : outer_len.val = (regionWalk Ls r).outerLen)
    (hrl : run_len.val = (regionWalk Ls r).runLen)
    (hmoS : smax.val = walkMaxOffset (regionWalk Ls r))
    (hmoD : dmax.val = walkMaxOffset (regionWalk Ld r))
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hsrc : Ls.localLen ≤ src.length) (hdst : Ld.localLen ≤ dst.length) :
    (∃ c1 c2 dst', copy_region inst extent outer_len false sstart srs sstride sc false dstart drs
        dstride dc src dst = ok (.Ok (), c1, c2, dst') ∧
      (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
        dst'.val[(betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).2]? =
          src.val[(betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).1]?) ∧
      ∀ x, (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
          x ≠ (betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).2) →
        dst'.val[x]? = dst.val[x]?) ∧
    ∃ splitOpt, select_slab_split extent dstride dstart = ok (.Ok splitOpt) ∧
      ∀ split, splitOpt = some split →
        split.dst_start.val + split.dst_len.val ≤ Ld.localLen ∧
        ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
          (∀ (first count base : Std.Usize) (part : Slice T),
            0 < count.val → first.val + count.val ≤ r.ext ax →
            base.val = split.dst_start.val + first.val * split.slab.val →
            part.length = count.val * split.slab.val →
            ∃ ssum sext dsum dext c1 c2 part',
              slab_walk extent sstride sstart outer_len run_len srs smax split.axis
                first count 0#usize = ok (.Ok ssum, sext) ∧
              slab_walk extent dstride dstart outer_len run_len drs dmax split.axis
                first count base = ok (.Ok dsum, dext) ∧
              copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride sstride sc
                false dsum.start dsum.run_stride dstride dc src part =
                  ok (.Ok (), c1, c2, part') ∧
              part'.length = part.length) ∧
          ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
            CoversSlabs (r.ext ax) slabs →
            (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
              dstFinal[x]? = dst.val[x]?) →
            (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
              first.val = s.1 → count.val = s.2 →
              base.val = split.dst_start.val + s.1 * split.slab.val →
              part.length = s.2 * split.slab.val →
              (∀ y < part.length, part.val[y]? = dst.val[base.val + y]?) →
              ∀ ssum sext dsum dext c1 c2 part',
                slab_walk extent sstride sstart outer_len run_len srs smax split.axis
                  first count 0#usize = ok (.Ok ssum, sext) →
                slab_walk extent dstride dstart outer_len run_len drs dmax split.axis
                  first count base = ok (.Ok dsum, dext) →
                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride sstride sc
                  false dsum.start dsum.run_stride dstride dc src part =
                    ok (.Ok (), c1, c2, part') →
                ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
            (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
              dstFinal[(betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).2]? =
                src.val[(betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).1]?) ∧
            (∀ x, (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
                x ≠ (betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).2) →
              dstFinal[x]? = dst.val[x]?) := by
  refine ⟨RegionCopy.copy_region_betweenCopy_final (inst := inst) Ls Ld r hs hd hmaxS extent
    sstride dstride sc dc outer_len sstart srs dstart drs src dst he hsS hsD hstS hstD hrsS hrsD
    hol hcS hcD hzS hzD hsrc hdst, ?_⟩
  obtain ⟨res, hsel, hsel_spec⟩ := wp_spec_to_exists (select_slab_split_spec Ld r hd hmaxD extent
    dstride dstart he hsD hstD)
  rcases hsel_spec with rfl | ⟨split, rfl, ax, hax, hlast, hge2, hslab, hslab_pos, hds, hdl, hbound⟩
  · exact ⟨none, hsel, fun _ hnone => nomatch hnone⟩
  · refine ⟨some split, hsel, fun split' hsome => ?_⟩
    cases hsome
    have hslab_call := fun (first count base : Std.Usize) (part : Slice T)
        (hc : 0 < count.val) (hfc : first.val + count.val ≤ r.ext ax)
        (hbase : base.val = split.dst_start.val + first.val * split.slab.val)
        (hpart : part.length = count.val * split.slab.val) =>
      slab_copy_between_spec (inst := inst) Ls Ld r hs hd hmaxS hmaxD ax hlast
        extent sstride dstride sc dc outer_len run_len sstart srs smax dstart drs dmax
        split.axis first count base src part he hsS hsD hol hrl hstS hstD hrsS hrsD
        hmoS hmoD hcS hcD hzS hzD hax hc hfc (by rw [hbase, hds, hslab]) hsrc
        (by rw [hpart, hslab])
    refine ⟨hbound, ax, hax, ?_, ?_⟩
    · intro first count base part hc hfc hbase hpart
      obtain ⟨ssum, sext, dsum, dext, c1, c2, part', h1, h2, h3, hlen, -, -⟩ :=
        hslab_call first count base part hc hfc hbase hpart
      exact ⟨ssum, sext, dsum, dext, c1, c2, part', h1, h2, h3, hlen⟩
    · intro slabs dstFinal hcov hout hin
      have hre := slab_reassemble Ls Ld r hs hd ax src.val dst.val dstFinal slabs hcov
        (fun x hx => hout x (by rw [hds, hdl]; exact hx)) (fun s hsmem => by
          obtain ⟨hs2_pos, hs_le⟩ := hcov.1 s hsmem
          have hax_le : r.ext ax ≤ Ld.localLen := by
            rw [outermost_localLen hlast]
            have := hd.lo_le ax; have := hd.hi_le ax
            have : r.ext ax ≤ Ld.ext ax := by unfold Region.ext Layout.ext; omega
            exact le_trans this (Nat.le_mul_of_pos_left _ (layout_stride_pos hd ax))
          have hbase_le : (r.lo ax - Ld.lo ax) * Ld.stride ax + s.1 * Ld.stride ax ≤ Usize.max := by
            have : s.1 * Ld.stride ax ≤ r.ext ax * Ld.stride ax :=
              Nat.mul_le_mul_right _ (by omega)
            omega
          let first_u : Std.Usize := mkUsize s.1 (by omega)
          let count_u : Std.Usize := mkUsize s.2 (by omega)
          let base_u : Std.Usize := mkUsize ((r.lo ax - Ld.lo ax) * Ld.stride ax + s.1 * Ld.stride ax) hbase_le
          have hbase_end : base_u.val + s.2 * Ld.stride ax ≤ dst.val.length := by
            have hmul : (s.1 + s.2) * Ld.stride ax ≤ r.ext ax * Ld.stride ax :=
              Nat.mul_le_mul_right _ hs_le
            rw [Nat.add_mul] at hmul
            have : Ld.localLen ≤ dst.val.length := hdst
            show (r.lo ax - Ld.lo ax) * Ld.stride ax + s.1 * Ld.stride ax + s.2 * Ld.stride ax ≤ dst.val.length
            omega
          let part_list : List T := (dst.val.drop base_u.val).take (s.2 * Ld.stride ax)
          have hpart_len : part_list.length = s.2 * Ld.stride ax := by
            simp only [part_list, List.length_take, List.length_drop]; omega
          have hpart_max : part_list.length ≤ Usize.max := by
            have := slice_len_le_max dst
            show part_list.length ≤ Usize.max
            simp only [Slice.length] at this; omega
          let part : Slice T := Slice.from part_list hpart_max
          have hpart_val : part.val = part_list := Slice.from_val part_list hpart_max
          have hpart_len' : part.length = s.2 * Ld.stride ax := by
            show part.val.length = s.2 * Ld.stride ax; rw [hpart_val]; exact hpart_len
          have hpart_get : ∀ y < part.length, part.val[y]? = dst.val[base_u.val + y]? := fun y hy => by
            rw [hpart_val]
            simp only [part_list, List.getElem?_take, List.getElem?_drop]
            rw [ite_eq_left (by rw [hpart_len'] at hy; exact hy)]
          obtain ⟨ssum, sext, dsum, dext, c1, c2, part', h1, h2, h3, -, hwrite, hpres⟩ :=
            hslab_call first_u count_u base_u part (by rw [mkUsize_val]; exact hs2_pos)
              (by rw [mkUsize_val, mkUsize_val]; exact hs_le)
              (by show (r.lo ax - Ld.lo ax) * Ld.stride ax + s.1 * Ld.stride ax =
                    split.dst_start.val + s.1 * split.slab.val; rw [hds, hslab])
              (by rw [hpart_len', hslab]; rfl)
          have hagree := hin s hsmem first_u count_u base_u part rfl rfl
            (by show (r.lo ax - Ld.lo ax) * Ld.stride ax + s.1 * Ld.stride ax =
                  split.dst_start.val + s.1 * split.slab.val; rw [hds, hslab])
            (by rw [hpart_len', hslab])
            hpart_get ssum sext dsum dext c1 c2 part' h1 h2 h3
          refine ⟨fun g hg => ?_, fun y hy hnot => ?_⟩
          · obtain ⟨hge_b, hlt_p, hget⟩ := hwrite g hg
            have hadd : base_u.val + (Ld.off g - base_u.val) = Ld.off g := by omega
            rw [← hadd, hagree (Ld.off g - base_u.val) hlt_p, hget]
          · have hy' : y < part.length := by rw [hpart_len']; exact hy
            change dstFinal[base_u.val + y]? = dst.val[base_u.val + y]?
            rw [hagree y hy', hpres y hy' hnot, hpart_get y hy'])
      have hbc : ∀ p i, betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i =
          (sideIdx false (regionWalk Ls r) p i, sideIdx false (regionWalk Ld r) p i) := fun p i => by
        simp only [betweenCopy, sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
        split
        · rename_i h1; obtain ⟨h1a, h1b⟩ := h1; simp [h1a, h1b]
        · rfl
      refine ⟨fun p hp i hi => ?_, fun x hx => ?_⟩
      · rw [hbc]; exact hre.1 p hp i hi
      · exact hre.2 x fun p hp i hi => by have := hx p hp i hi; rwa [hbc] at this

end Finals

end PencilSpec.Impl.Array.Transpose.SlabCopy
