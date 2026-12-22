import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card
import Mathlib.Logic.Equiv.Basic
import Mathlib.Logic.Function.Basic
import PencilSpec.Algorithm.ArrayLayout
import PencilSpec.Spec.Transpose

/-!
# Value-level transpose correctness: layout arithmetic and the local transpose

Formalizes, independently of the Rust implementation, the memory arithmetic that
`crates/pencil-array` uses for a transpose, and proves that a local transpose
(an axis permutation inside one rank) moves every value to the right storage
offset and writes every destination slot exactly once.

- A `Layout` is a box (`lo`, `hi`) plus an `Equiv.Perm` of the spatial axes:
  `perm p` is the logical axis stored at memory position `p`, which is what
  `AxisPermutation::new` validates in `crates/pencil-array/src/axis.rs`.
- `Layout.stride` is `region_walk`'s stride: the product of the memory extents
  before the axis's memory position. `Layout.off` is the storage offset inside
  one extra block, the `column_major_offset ∘ permute` of
  `LocalTransposePlan::logical_offsets`. `Layout.localLen` is
  `Pencil::local_len`.
- The offsets form a bijection between the coordinates inside the box and
  `0 ..< localLen` (`Layout.off_bijOn`), so the box's storage is exactly
  covered.
- `execute_views` permutes every spatial block using the axis-fused plan
  `FusedPlan` built by Aeneas-extracted `transpose_kernel::build_fused_transpose_plan`
  (`FusedPlan` section below), while `local_transpose_offsets` remains the
  reference oracle. For every `linear < localLen * extra`, decoding a coordinate
  in logical column-major order and copying `(Ls.off g, Ld.off g)` defines
  `localTransposeAt`, which writes every destination slot once
  (`localDstIndex_bijective`) and preserves values (`localTranspose_value`).
  `fuseAxes` preserves the exact multiset/bijection of `(Ls.off g, Ld.off g)`
  pairs (`fuseAxes_offsetPairs_eq`), guarantees `dstStride = 1` on axis `0`
  (`fuseAxes_head_dstStride_one`), and guarantees the existence of a source
  unit-stride axis whenever the fused plan is non-empty
  (`fuseAxes_exists_srcStride_one`).

This module knows nothing about any Rust crate, MPI, or FFT backend.
-/

namespace PencilSpec.Algorithm.Transpose

open PencilSpec.Algorithm.ArrayLayout

open Finset

/-! ## Column-major flat offsets over `Fin N` -/

/-- Radix decode of a mixed-radix number, first axis fastest.

This is the recursion of `colMajorOffset` in `ArrayLayout.lean` (`i + d * rest`
with the head axis fastest), restated over `Fin n` so that the induction splits
at index `0` instead of at the head of a `List`. -/
def finColOff : (n : ℕ) → (Fin n → ℕ) → (Fin n → ℕ) → ℕ
  | 0, _, _ => 0
  | _ + 1, d, v => v 0 + d 0 * finColOff _ (fun i => d i.succ) (fun i => v i.succ)

/-- Flat offset of `v` in the column-major extents `d`, first axis fastest. This
is `column_major_offset(d, v)` of `crates/pencil-array/src/geometry.rs`, with
`d` the memory shape and `v` the permuted index vector. -/
def finColMajor {N : ℕ} (d v : Fin N → ℕ) : ℕ :=
  ∑ p, v p * ∏ q ∈ Finset.univ.filter (fun q => q < p), d q

/-- `finColOff` is the closed form `finColMajor`: the stride of position `p` is
the product of the extents before it. -/
theorem finColOff_eq_finColMajor (n : ℕ) (d v : Fin n → ℕ) :
    finColOff n d v = finColMajor d v := by
  induction n with
  | zero => simp [finColOff, finColMajor]
  | succ n ih =>
    rw [finColOff, ih]
    simp only [finColMajor]
    rw [Fin.sum_univ_succ]
    have hzero : ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < 0), d q = 1 := by
      simp
    rw [hzero, Nat.mul_one]
    have htail : ∀ k : Fin n,
        ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < k.succ), d q =
          d 0 * ∏ q ∈ Finset.univ.filter (fun q : Fin n => q < k), d q.succ := by
      intro k
      rw [Finset.prod_filter, Finset.prod_filter,
        Fin.prod_univ_succ (fun q : Fin (n + 1) => if q < k.succ then d q else 1)]
      simp only [Fin.succ_pos k, ↓reduceIte, Fin.succ_lt_succ_iff]
    have hsum : ∑ k : Fin n, v k.succ * ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < k.succ), d q =
        ∑ k : Fin n, v k.succ * (d 0 * ∏ q ∈ Finset.univ.filter (fun q : Fin n => q < k), d q.succ) := by
      refine Finset.sum_congr rfl (fun k (_ : k ∈ Finset.univ) => ?_)
      rw [htail k]
    rw [hsum, Finset.mul_sum]
    have hcomm : ∀ k : Fin n,
        v k.succ * (d 0 * ∏ q ∈ Finset.univ.filter (fun q : Fin n => q < k), d q.succ) =
          d 0 * (v k.succ * ∏ q ∈ Finset.univ.filter (fun q : Fin n => q < k), d q.succ) := by
      intro k
      rw [Nat.mul_left_comm]
    rw [Finset.sum_congr rfl (fun k (_ : k ∈ Finset.univ) => hcomm k)]

/-! ### The mixed-radix bijection -/

/-- An in-bounds digit vector has an offset below the mixed-radix modulus. -/
theorem finColOff_lt (n : ℕ) (d v : Fin n → ℕ) (h : ∀ p, v p < d p) :
    finColOff n d v < ∏ p, d p := by
  induction n with
  | zero => simp [finColOff]
  | succ n ih =>
    rw [finColOff, Fin.prod_univ_succ]
    have hd : 0 < d 0 := Nat.lt_of_le_of_lt (Nat.zero_le _) (h 0)
    have hrec : finColOff n (fun i => d i.succ) (fun i => v i.succ) <
        ∏ i : Fin n, d i.succ := ih _ _ (fun i => h i.succ)
    have : v 0 + d 0 * finColOff n (fun i => d i.succ) (fun i => v i.succ) <
        d 0 * (∏ i : Fin n, d i.succ) := by
      have h1 : v 0 + d 0 * finColOff n (fun i => d i.succ) (fun i => v i.succ) <
          d 0 + d 0 * finColOff n (fun i => d i.succ) (fun i => v i.succ) :=
        Nat.add_lt_add_right (h 0) _
      have h2 : d 0 + d 0 * finColOff n (fun i => d i.succ) (fun i => v i.succ) =
          d 0 * (finColOff n (fun i => d i.succ) (fun i => v i.succ) + 1) := by
        rw [Nat.mul_succ, Nat.add_comm]
      have h3 : d 0 * (finColOff n (fun i => d i.succ) (fun i => v i.succ) + 1) ≤
          d 0 * ∏ i : Fin n, d i.succ :=
        Nat.mul_le_mul_left _ (Nat.succ_le_of_lt hrec)
      omega
    exact this

/-- The offset determines the digit vector: two in-bounds digit vectors with the
same offset are equal. -/
theorem finColOff_inj (n : ℕ) (d v v' : Fin n → ℕ) (h : ∀ p, v p < d p)
    (h' : ∀ p, v' p < d p) (heq : finColOff n d v = finColOff n d v') : v = v' := by
  induction n with
  | zero =>
    funext i
    exact i.elim0
  | succ n ih =>
    rw [finColOff, finColOff] at heq
    have hd : 0 < d 0 := Nat.lt_of_le_of_lt (Nat.zero_le _) (h 0)
    have hmod : v 0 = v' 0 := by
      have e1 : (v 0 + d 0 * finColOff n (fun i => d i.succ) (fun i => v i.succ)) % d 0 = v 0 := by
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (h 0)]
      have e2 : (v' 0 + d 0 * finColOff n (fun i => d i.succ) (fun i => v' i.succ)) % d 0 = v' 0 := by
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (h' 0)]
      rw [← e1, ← e2, heq]
    have htail : finColOff n (fun i => d i.succ) (fun i => v i.succ) =
        finColOff n (fun i => d i.succ) (fun i => v' i.succ) := by
      have hY := heq
      rw [hmod] at hY
      exact Nat.mul_left_cancel hd (Nat.add_left_cancel hY)
    have hrec := ih (fun i => d i.succ) (fun i => v i.succ) (fun i => v' i.succ)
      (fun i => h i.succ) (fun i => h' i.succ) htail
    funext i
    refine Fin.cases ?_ ?_ i
    · simpa using hmod
    · intro j
      exact congrFun hrec j

/-- Every number below the mixed-radix modulus is the offset of an in-bounds digit
vector. -/
theorem finColOff_exists (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (m : ℕ)
    (hm : m < ∏ p, d p) : ∃ v, (∀ p, v p < d p) ∧ finColOff n d v = m := by
  induction n generalizing m with
  | zero =>
    have hm0 : m = 0 := by simpa using hm
    subst hm0
    refine ⟨fun i => i.elim0, fun i => i.elim0, ?_⟩
    simp [finColOff]
  | succ n ih =>
    rw [Fin.prod_univ_succ] at hm
    have hd0 : 0 < d 0 := hd 0
    have hm' : m / d 0 < ∏ i : Fin n, d i.succ := Nat.div_lt_of_lt_mul hm
    obtain ⟨v, hv, hoff⟩ := ih (fun i => d i.succ) (fun i => hd i.succ) (m / d 0) hm'
    refine ⟨Fin.cons (m % d 0) v, ?_, ?_⟩
    · intro p
      refine Fin.cases ?_ ?_ p
      · simpa using Nat.mod_lt m hd0
      · intro j
        simpa using hv j
    · rw [finColOff]
      simp only [Fin.cons_zero, Fin.cons_succ]
      rw [hoff, Nat.mod_add_div]

/-- Radix decode: the digit vector of `m` in the mixed-radix extents `d`, first
axis fastest. This is `logical_offsets`'s decode of `spatial_linear` over
`Pencil::local_shape_logical`. -/
def finColDecode : (n : ℕ) → (Fin n → ℕ) → ℕ → (Fin n → ℕ)
  | 0, _, _ => fun i => i.elim0
  | _ + 1, d, m => Fin.cons (m % d 0) (finColDecode _ (fun i => d i.succ) (m / d 0))

/-- Decoding a number below the modulus yields an in-bounds digit vector. -/
theorem finColDecode_lt (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (m : ℕ)
    (hm : m < ∏ p, d p) : ∀ p, finColDecode n d m p < d p := by
  induction n generalizing m with
  | zero => intro p; exact p.elim0
  | succ n ih =>
    rw [Fin.prod_univ_succ] at hm
    intro p
    refine Fin.cases ?_ ?_ p
    · simpa [finColDecode] using Nat.mod_lt m (hd 0)
    · intro j
      have hm' : m / d 0 < ∏ i : Fin n, d i.succ := Nat.div_lt_of_lt_mul hm
      simpa [finColDecode] using ih (fun i => d i.succ) (fun i => hd i.succ) (m / d 0) hm' j

/-- Decoding and encoding a number below the modulus is the identity. -/
theorem finColOff_finColDecode (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (m : ℕ)
    (hm : m < ∏ p, d p) : finColOff n d (finColDecode n d m) = m := by
  induction n generalizing m with
  | zero =>
    have hm0 : m = 0 := by simpa using hm
    subst hm0
    simp [finColOff]
  | succ n ih =>
    rw [Fin.prod_univ_succ] at hm
    rw [finColOff]
    have hm' : m / d 0 < ∏ i : Fin n, d i.succ := Nat.div_lt_of_lt_mul hm
    simp only [finColDecode, Fin.cons_zero, Fin.cons_succ]
    rw [ih (fun i => d i.succ) (fun i => hd i.succ) (m / d 0) hm', Nat.mod_add_div]

/-- Encoding an in-bounds digit vector and decoding it returns the vector. -/
theorem finColDecode_finColOff (n : ℕ) (d v : Fin n → ℕ) (h : ∀ p, v p < d p) :
    finColDecode n d (finColOff n d v) = v :=
  finColOff_inj n d (finColDecode n d (finColOff n d v)) v
    (fun p => finColDecode_lt n d (fun q => Nat.lt_of_le_of_lt (Nat.zero_le _) (h q)) _
      (finColOff_lt n d v h) p)
    h (finColOff_finColDecode n d (fun q => Nat.lt_of_le_of_lt (Nat.zero_le _) (h q)) _
      (finColOff_lt n d v h))

/-- `finColMajor` is the closed form of `finColOff`. -/
theorem finColMajor_lt {N : ℕ} (d v : Fin N → ℕ) (h : ∀ p, v p < d p) :
    finColMajor d v < ∏ p, d p := by
  rw [← finColOff_eq_finColMajor]
  exact finColOff_lt N d v h

/-! ## A box with an axis permutation -/

/-- A local spatial layout: the box `[lo, hi)` of one rank and the permutation
`perm` with `perm p` the logical axis stored at memory position `p`.

`AxisPermutation::new` in `crates/pencil-array/src/axis.rs` builds exactly this
bijection from "logical-axis indices in memory order". -/
structure Layout (N : ℕ) where
  /-- First global index of the box on each logical axis. -/
  lo : Fin N → ℕ
  /-- Exclusive end of the box on each logical axis. -/
  hi : Fin N → ℕ
  /-- The logical axis stored at each memory position. -/
  perm : Equiv.Perm (Fin N)

namespace Layout

variable {N : ℕ}

/-- Number of local indices along each logical axis. -/
def ext (L : Layout N) (a : Fin N) : ℕ := L.hi a - L.lo a

/-- Number of local indices along the axis at memory position `p`, that is
`Pencil::local_shape_memory`. -/
def memExt (L : Layout N) (p : Fin N) : ℕ := L.ext (L.perm p)

/-- Local index of `g` along the axis at memory position `p`, that is one entry of
`AxisPermutation::permute(local_indices)`. -/
def memIdx (L : Layout N) (g : Fin N → ℕ) (p : Fin N) : ℕ := g (L.perm p) - L.lo (L.perm p)

/-- Number of local spatial elements, that is `Pencil::local_len`. -/
def localLen (L : Layout N) : ℕ := ∏ a, L.ext a

/-- The memory stride of a logical axis: the product of the memory extents of the
memory positions before it. This is the `stride[axis]` that `region_walk`
builds from `permutation.axes()` and `shape_memory`. -/
def stride (L : Layout N) (a : Fin N) : ℕ :=
  ∏ q ∈ Finset.univ.filter (fun q => q < L.perm.symm a), L.ext (L.perm q)

/-- Storage offset of `g` inside one extra block, that is
`column_major_offset(local_shape_memory, permutation.permute(local_indices))`. -/
def off (L : Layout N) (g : Fin N → ℕ) : ℕ := ∑ a, (g a - L.lo a) * L.stride a

/-- `g` lies inside the box. -/
def inBox (L : Layout N) (g : Fin N → ℕ) : Prop := ∀ a, L.lo a ≤ g a ∧ g a < L.hi a

/-- The logical column-major offset of `g` inside the box, axis `0` fastest, that
is where `logical_offsets` finds the spatial coordinate of a linear index. -/
def logicalOff (L : Layout N) (g : Fin N → ℕ) : ℕ :=
  finColMajor L.ext (fun a => g a - L.lo a)

/-- The stride of the axis at memory position `p` is the product of the memory
extents before `p`. -/
theorem stride_perm (L : Layout N) (p : Fin N) :
    L.stride (L.perm p) = ∏ q ∈ Finset.univ.filter (fun q => q < p), L.memExt q := by
  unfold stride memExt
  rw [Equiv.symm_apply_apply]

/-- The local length does not depend on the axis permutation: it is the product of
the box extents in memory order as well. -/
theorem localLen_eq_memProd (L : Layout N) : L.localLen = ∏ p, L.memExt p := by
  unfold localLen memExt
  rw [← Equiv.prod_comp L.perm (fun a => L.ext a)]

/-- The storage offset is the memory-order column-major offset of the local indices,
which is `region_walk`'s `start` term. -/
theorem off_eq_finColMajor_mem (L : Layout N) (g : Fin N → ℕ) :
    L.off g = finColMajor L.memExt (L.memIdx g) := by
  unfold off finColMajor
  rw [← Equiv.sum_comp L.perm (fun a => (g a - L.lo a) * L.stride a)]
  refine Finset.sum_congr rfl (fun p (_ : p ∈ Finset.univ) => ?_)
  rw [stride_perm]
  rfl

end Layout

/-! ## The box covers its storage block -/

namespace Layout

variable {N : ℕ}

/-- A nonempty block has a nonempty extent on every axis. -/
theorem ext_pos (L : Layout N) (h : 0 < L.localLen) (a : Fin N) : 0 < L.ext a := by
  by_contra hc
  have hz : L.ext a = 0 := Nat.eq_zero_of_not_pos hc
  have hp : ∏ b, L.ext b = 0 := Finset.prod_eq_zero (Finset.mem_univ a) hz
  unfold localLen at h
  rw [hp] at h
  exact Nat.lt_irrefl 0 h

/-- The offset of an in-box coordinate lies inside its storage block. -/
theorem off_lt_localLen (L : Layout N) (g : Fin N → ℕ) (hg : L.inBox g) :
    L.off g < L.localLen := by
  rw [off_eq_finColMajor_mem, localLen_eq_memProd]
  refine finColMajor_lt _ _ (fun p => ?_)
  have h := hg (L.perm p)
  simp only [memIdx, memExt, Layout.ext]
  omega

/-- The offset is injective on the box: two in-box coordinates with equal offsets
are equal, so no two coordinates share a storage slot. -/
theorem off_injOn (L : Layout N) : Set.InjOn L.off {g | L.inBox g} := by
  have hb : ∀ f : Fin N → ℕ, L.inBox f → ∀ p, L.memIdx f p < L.memExt p := by
    intro f hf p
    have h := hf (L.perm p)
    simp only [memIdx, memExt, Layout.ext]
    omega
  intro g hg g' hg' heq
  have hmem : L.memIdx g = L.memIdx g' := by
    rw [off_eq_finColMajor_mem, off_eq_finColMajor_mem,
      ← finColOff_eq_finColMajor, ← finColOff_eq_finColMajor] at heq
    exact finColOff_inj N L.memExt _ _ (hb g hg) (hb g' hg') heq
  funext a
  have h1 := (hg a).1
  have h2 := (hg' a).1
  have h : g a - L.lo a = g' a - L.lo a := by
    have := congrFun hmem (L.perm.symm a)
    simpa [Layout.memIdx] using this
  omega

/-- Every slot of the block is the offset of an in-box coordinate. -/
theorem off_exists (L : Layout N) (hd : ∀ a, 0 < L.ext a) (m : ℕ)
    (hm : m < L.localLen) : ∃ g, L.inBox g ∧ L.off g = m := by
  have hmemPos : ∀ p, 0 < L.memExt p := fun p => hd (L.perm p)
  have hm' : m < ∏ p, L.memExt p := by rwa [← localLen_eq_memProd]
  obtain ⟨v, hv, hoff⟩ := finColOff_exists N L.memExt hmemPos m hm'
  refine ⟨fun a => L.lo a + v (L.perm.symm a), ?_, ?_⟩
  · intro a
    have hv' : v (L.perm.symm a) < L.ext a := by
      have hv'' := hv (L.perm.symm a)
      simpa [Layout.memExt] using hv''
    have hp : 0 < L.ext a := hd a
    simp only [Layout.ext] at hv' hp
    refine ⟨Nat.le_add_right _ _, ?_⟩
    show L.lo a + v (L.perm.symm a) < L.hi a
    omega
  · rw [off_eq_finColMajor_mem, ← finColOff_eq_finColMajor]
    have hmemIdx : L.memIdx (fun a => L.lo a + v (L.perm.symm a)) = v := by
      funext p
      simp only [memIdx, Equiv.symm_apply_apply, Nat.add_sub_cancel_left]
    rw [hmemIdx, hoff]

/-- The in-box coordinates and the slots `0 ..< localLen` of one storage block
correspond exactly: the offset is a bijection. -/
theorem off_bijOn (L : Layout N) (hd : ∀ a, 0 < L.ext a) :
    Set.BijOn L.off {g | L.inBox g} (Set.Iio L.localLen) :=
  ⟨fun _ hg => off_lt_localLen L _ hg, off_injOn L, fun _ hm => off_exists L hd _ hm⟩

end Layout

/-! ## The local transpose -/

/-- Two layouts over the same box. `LocalTransposePlan::new` requires
`Pencil::same_distribution`, which fixes both local ranges, so the layouts differ
only in their axis permutation. -/
def SameBox {N : ℕ} (L₁ L₂ : Layout N) : Prop :=
  (∀ a, L₁.lo a = L₂.lo a) ∧ ∀ a, L₁.hi a = L₂.hi a

namespace SameBox

variable {N : ℕ} {L₁ L₂ : Layout N}

theorem ext_eq (h : SameBox L₁ L₂) (a : Fin N) : L₁.ext a = L₂.ext a := by
  unfold Layout.ext
  rw [h.1 a, h.2 a]

theorem localLen_eq (h : SameBox L₁ L₂) : L₁.localLen = L₂.localLen := by
  unfold Layout.localLen
  exact Finset.prod_congr rfl (fun a (_ : a ∈ Finset.univ) => h.ext_eq a)

theorem inBox_iff (h : SameBox L₁ L₂) (g : Fin N → ℕ) : L₁.inBox g ↔ L₂.inBox g := by
  have h1 : L₁.lo = L₂.lo := funext h.1
  have h2 : L₁.hi = L₂.hi := funext h.2
  unfold Layout.inBox
  rw [h1, h2]

end SameBox

/-- The logical local coordinate that `logical_offsets` decodes from the spatial
part of a linear index: axis `0` fastest over the source's logical local shape. -/
def decodeCoord {N : ℕ} (L : Layout N) (s : ℕ) : Fin N → ℕ := finColDecode N L.ext s

/-- `LocalTransposePlan::logical_offsets`'s destination offset: the extra block of
`Ld` plus the memory offset of the decoded logical coordinate permuted by `Ld`.
Instantiated at `Ld = Ls` it is the source offset, which is how the same loop
reads `source_storage` and writes `destination_storage`. -/
def localIndex {N : ℕ} (Ls Ld : Layout N) (_extra linear : ℕ) : ℕ :=
  (linear / Ls.localLen) * Ld.localLen +
    finColMajor Ld.memExt (fun p => decodeCoord Ls (linear % Ls.localLen) (Ld.perm p))

/-- The spatial offset that `localIndex` places inside one extra block: the
permuted memory offset of the decoded logical coordinate. -/
def localSpatial {N : ℕ} (Ls Ld : Layout N) (linear : ℕ) : ℕ :=
  finColMajor Ld.memExt (fun p => decodeCoord Ls (linear % Ls.localLen) (Ld.perm p))

theorem localIndex_def {N : ℕ} (Ls Ld : Layout N) (extra linear : ℕ) :
    localIndex Ls Ld extra linear = (linear / Ls.localLen) * Ld.localLen + localSpatial Ls Ld linear :=
  rfl

/-- The spatial offset stays inside one extra block. -/
theorem localSpatial_lt {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (linear : ℕ)
    (hs : linear % Ls.localLen < Ls.localLen) : localSpatial Ls Ld linear < Ld.localLen := by
  have hlen : 0 < Ls.localLen := Nat.lt_of_le_of_lt (Nat.zero_le _) hs
  have hext : ∀ a, 0 < Ls.ext a := fun a => Layout.ext_pos Ls hlen a
  rw [Layout.localLen_eq_memProd]
  refine finColMajor_lt _ _ (fun p => ?_)
  have h := finColDecode_lt N Ls.ext hext (linear % Ls.localLen) (by rwa [← Layout.localLen])
    (Ld.perm p)
  rw [Layout.memExt, ← hbox.ext_eq (Ld.perm p)]
  exact h

/-- Division by the local length recovers the extra block of a linear index. -/
theorem localIndex_div {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (extra linear : ℕ)
    (hs : linear % Ls.localLen < Ls.localLen) (hlen : 0 < Ld.localLen) :
    localIndex Ls Ld extra linear / Ld.localLen = linear / Ls.localLen := by
  have hx := localSpatial_lt Ls Ld hbox linear hs
  rw [localIndex_def, Nat.mul_comm (linear / Ls.localLen) Ld.localLen,
    Nat.mul_add_div hlen, Nat.div_eq_of_lt hx, Nat.add_zero]

/-- The remainder by the local length recovers the spatial offset of a linear index. -/
theorem localIndex_mod {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (extra linear : ℕ)
    (hs : linear % Ls.localLen < Ls.localLen) :
    localIndex Ls Ld extra linear % Ld.localLen = localSpatial Ls Ld linear := by
  rw [localIndex_def, Nat.mul_comm (linear / Ls.localLen) Ld.localLen,
    Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt (localSpatial_lt Ls Ld hbox linear hs)]

/-- The local transpose's destination offset stays inside the written range. -/
theorem localIndex_lt {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (extra linear : ℕ)
    (h : linear < Ld.localLen * extra) : localIndex Ls Ld extra linear < Ld.localLen * extra := by
  rcases Nat.eq_zero_or_pos Ld.localLen with h0 | hpos
  · rw [h0, Nat.zero_mul] at h
    exact absurd h (Nat.not_lt_zero _)
  · have hs : linear % Ls.localLen < Ls.localLen := by
      rw [hbox.localLen_eq]
      exact Nat.mod_lt _ hpos
    have hx := localSpatial_lt Ls Ld hbox linear hs
    have he : linear / Ls.localLen < extra := by
      rw [← hbox.localLen_eq] at h
      exact Nat.div_lt_of_lt_mul h
    rw [localIndex_def]
    calc (linear / Ls.localLen) * Ld.localLen + localSpatial Ls Ld linear
        < (linear / Ls.localLen) * Ld.localLen + Ld.localLen := Nat.add_lt_add_left hx _
      _ = ((linear / Ls.localLen) + 1) * Ld.localLen := (Nat.succ_mul _ _).symm
      _ ≤ extra * Ld.localLen := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
      _ = Ld.localLen * extra := Nat.mul_comm _ _

/-- The local transpose's destination offset is injective on the written range, so
every destination slot is written exactly once. -/
theorem localIndex_inj {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (extra linear linear' : ℕ)
    (h : linear < Ld.localLen * extra) (_h' : linear' < Ld.localLen * extra)
    (heq : localIndex Ls Ld extra linear = localIndex Ls Ld extra linear') : linear = linear' := by
  rcases Nat.eq_zero_or_pos Ld.localLen with h0 | hpos
  · rw [h0, Nat.zero_mul] at h
    exact absurd h (Nat.not_lt_zero _)
  · have hs : linear % Ls.localLen < Ls.localLen := by
      rw [hbox.localLen_eq]; exact Nat.mod_lt _ hpos
    have hs' : linear' % Ls.localLen < Ls.localLen := by
      rw [hbox.localLen_eq]; exact Nat.mod_lt _ hpos
    have hdiv : linear / Ls.localLen = linear' / Ls.localLen := by
      have := congrArg (· / Ld.localLen) heq
      rwa [localIndex_div Ls Ld hbox extra linear hs hpos,
        localIndex_div Ls Ld hbox extra linear' hs' hpos] at this
    have hmod : localSpatial Ls Ld linear = localSpatial Ls Ld linear' := by
      have := congrArg (· % Ld.localLen) heq
      rwa [localIndex_mod Ls Ld hbox extra linear hs,
        localIndex_mod Ls Ld hbox extra linear' hs'] at this
    have hlen : 0 < Ls.localLen := by rw [hbox.localLen_eq]; exact hpos
    have hext : ∀ a, 0 < Ls.ext a := fun a => Layout.ext_pos Ls hlen a
    have hb : ∀ (s : ℕ), s < Ls.localLen → ∀ p, decodeCoord Ls s (Ld.perm p) < Ld.memExt p := by
      intro s hsp p
      have hp := finColDecode_lt N Ls.ext hext s (by rwa [← Layout.localLen]) (Ld.perm p)
      rw [Layout.memExt, ← hbox.ext_eq (Ld.perm p)]
      exact hp
    have hvec : (fun p => decodeCoord Ls (linear % Ls.localLen) (Ld.perm p)) =
        fun p => decodeCoord Ls (linear' % Ls.localLen) (Ld.perm p) := by
      have hinj := finColOff_inj N Ld.memExt _ _ (hb _ hs) (hb _ hs')
        (by rw [finColOff_eq_finColMajor, finColOff_eq_finColMajor]; exact hmod)
      exact hinj
    have hdec : decodeCoord Ls (linear % Ls.localLen) = decodeCoord Ls (linear' % Ls.localLen) := by
      funext a
      have := congrFun hvec (Ld.perm.symm a)
      simpa using this
    have hs_eq : linear % Ls.localLen = linear' % Ls.localLen := by
      have h1 : finColOff N Ls.ext (decodeCoord Ls (linear % Ls.localLen)) = linear % Ls.localLen :=
        finColOff_finColDecode N Ls.ext hext _ (by rwa [← Layout.localLen])
      have h2 : finColOff N Ls.ext (decodeCoord Ls (linear' % Ls.localLen)) = linear' % Ls.localLen :=
        finColOff_finColDecode N Ls.ext hext _ (by rwa [← Layout.localLen])
      rw [← h1, hdec, h2]
    calc linear = Ls.localLen * (linear / Ls.localLen) + linear % Ls.localLen :=
          (Nat.div_add_mod linear Ls.localLen).symm
      _ = Ls.localLen * (linear' / Ls.localLen) + linear' % Ls.localLen := by rw [hdiv, hs_eq]
      _ = linear' := Nat.div_add_mod linear' Ls.localLen

/-- The local transpose's destination map is a bijection on the written range: every
destination slot of the block is written exactly once. -/
theorem localIndex_bijective {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (extra : ℕ) :
    Function.Bijective fun k : Fin (Ld.localLen * extra) =>
      (⟨localIndex Ls Ld extra k, localIndex_lt Ls Ld hbox extra k k.isLt⟩ :
        Fin (Ld.localLen * extra)) := by
  have hinj : Function.Injective fun k : Fin (Ld.localLen * extra) =>
      (⟨localIndex Ls Ld extra k, localIndex_lt Ls Ld hbox extra k k.isLt⟩ :
        Fin (Ld.localLen * extra)) := by
    intro a b hab
    refine Fin.ext (localIndex_inj Ls Ld hbox extra a b a.isLt b.isLt ?_)
    exact congrArg Fin.val hab
  exact ⟨hinj, (Finite.injective_iff_surjective).mp hinj⟩

/-- The local transpose's destination map as an equivalence. -/
noncomputable def localDstEquiv {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (extra : ℕ) :
    Fin (Ld.localLen * extra) ≃ Fin (Ld.localLen * extra) :=
  Equiv.ofBijective _ (localIndex_bijective Ls Ld hbox extra)

/-- Destination storage of `LocalTransposePlan::execute_views` inside the written
range: the unique iteration that writes a slot supplies the slot's value. -/
noncomputable def localTransposeAt {N : ℕ} {α : Type} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (extra : ℕ) (src : ℕ → α) (k : Fin (Ld.localLen * extra)) : α :=
  src (localIndex Ls Ls extra ((localDstEquiv Ls Ld hbox extra).symm k))

/-- The logical offset of an in-box coordinate is inside the block. -/
theorem logicalOff_lt {N : ℕ} (L : Layout N) (g : Fin N → ℕ) (hg : L.inBox g) :
    L.logicalOff g < L.localLen := by
  unfold Layout.logicalOff Layout.localLen
  exact finColMajor_lt _ _ (fun a => by
    have h := hg a
    simp only [Layout.ext]
    omega)

/-- Decoding the logical offset of an in-box coordinate returns its local indices,
which is what `logical_offsets` relies on when it permutes them. -/
theorem decodeCoord_logicalOff {N : ℕ} (L : Layout N) (g : Fin N → ℕ) (hg : L.inBox g) :
    decodeCoord L (L.logicalOff g) = fun a => g a - L.lo a := by
  have hb : ∀ a, g a - L.lo a < L.ext a := by
    intro a
    have h := hg a
    simp only [Layout.ext]
    omega
  unfold decodeCoord Layout.logicalOff
  rw [← finColOff_eq_finColMajor]
  exact finColDecode_finColOff N L.ext _ hb

/-- **The local transpose preserves values and writes every destination slot once.**
For every in-box coordinate `g` and every trailing index `e`, the destination slot
`e * localLen + off dstL g` of `LocalTransposePlan::execute_views` holds the source
value at `e * localLen + off srcL g`; `localIndex_bijective` gives the exactly-once
half. The proof chains the three arithmetic facts `logical_offsets` uses: the
logical offset of `g` decodes back to `g`'s local indices, the source and
destination permutations turn those indices into their storage offsets, and the
linear index `e * localLen + logicalOff g` is the one iteration that writes this
destination slot. -/
theorem localTranspose_value {N : ℕ} {α : Type} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (extra : ℕ) (src : ℕ → α) (g : Fin N → ℕ) (e : ℕ) (hg : Ls.inBox g) (he : e < extra)
    (hlt : e * Ld.localLen + Ld.off g < Ld.localLen * extra) :
    localTransposeAt Ls Ld hbox extra src ⟨e * Ld.localLen + Ld.off g, hlt⟩ =
      src (e * Ls.localLen + Ls.off g) := by
  have hgD : Ld.inBox g := (hbox.inBox_iff g).mp hg
  have hs : Ls.logicalOff g < Ls.localLen := logicalOff_lt Ls g hg
  have hdec := decodeCoord_logicalOff Ls g hg
  have hlenD : 0 < Ld.localLen := by
    have := Layout.off_lt_localLen Ld g hgD
    omega
  have hlenLs : 0 < Ls.localLen := by
    have := Layout.off_lt_localLen Ls g hg
    omega
  have hlinlt : e * Ld.localLen + Ls.logicalOff g < Ld.localLen * extra := by
    have hs' : Ls.logicalOff g < Ld.localLen := by rw [← hbox.localLen_eq]; exact hs
    calc e * Ld.localLen + Ls.logicalOff g
        < e * Ld.localLen + Ld.localLen := Nat.add_lt_add_left hs' _
      _ = (e + 1) * Ld.localLen := (Nat.succ_mul _ _).symm
      _ ≤ extra * Ld.localLen := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
      _ = Ld.localLen * extra := Nat.mul_comm _ _
  have hdiv : (e * Ld.localLen + Ls.logicalOff g) / Ls.localLen = e := by
    rw [← hbox.localLen_eq, Nat.mul_comm e Ls.localLen, Nat.mul_add_div hlenLs,
      Nat.div_eq_of_lt hs, Nat.add_zero]
  have hmod : (e * Ld.localLen + Ls.logicalOff g) % Ls.localLen = Ls.logicalOff g := by
    rw [← hbox.localLen_eq, Nat.mul_comm e Ls.localLen, Nat.mul_add_mod_self_left,
      Nat.mod_eq_of_lt hs]
  have hmemD : (fun p => decodeCoord Ls (Ls.logicalOff g) (Ld.perm p)) = Ld.memIdx g := by
    funext p
    rw [hdec]
    simp only [Layout.memIdx, hbox.1 (Ld.perm p)]
  have hmemS : (fun p => decodeCoord Ls (Ls.logicalOff g) (Ls.perm p)) = Ls.memIdx g := by
    funext p
    rw [hdec]
    rfl
  have hdstSpatial : localSpatial Ls Ld (e * Ld.localLen + Ls.logicalOff g) = Ld.off g := by
    simp only [localSpatial, hmod, hmemD]
    rw [← Layout.off_eq_finColMajor_mem]
  have hsrcSpatial : localSpatial Ls Ls (e * Ld.localLen + Ls.logicalOff g) = Ls.off g := by
    simp only [localSpatial, hmod, hmemS]
    rw [← Layout.off_eq_finColMajor_mem]
  have hdst : localIndex Ls Ld extra (e * Ld.localLen + Ls.logicalOff g) =
      e * Ld.localLen + Ld.off g := by
    rw [localIndex_def, hdiv, hdstSpatial]
  have hsrc : localIndex Ls Ls extra (e * Ld.localLen + Ls.logicalOff g) =
      e * Ls.localLen + Ls.off g := by
    rw [localIndex_def, hdiv, hsrcSpatial]
  have hsymm : (localDstEquiv Ls Ld hbox extra).symm ⟨e * Ld.localLen + Ld.off g, hlt⟩ =
      ⟨e * Ld.localLen + Ls.logicalOff g, hlinlt⟩ := by
    rw [Equiv.symm_apply_eq]
    refine Fin.ext ?_
    simp only [localDstEquiv, Equiv.ofBijective_apply]
    exact hdst.symm
  rw [localTransposeAt, hsymm, hsrc]

/-! ## Refinement to `PencilSpec.Spec.Transpose` -/

/-- `localTransposeAt` refines the first-principles `LocalTransposePreservesValues`
contract on all valid in-box `(g, e)` points. -/
theorem localTranspose_refines_spec {N : ℕ} {α : Type} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (extra : ℕ) (src : ℕ → α) (fallback : α) :
    PencilSpec.Spec.Transpose.LocalTransposePreservesValues
      (Point := { p : (Fin N → ℕ) × ℕ // Ls.inBox p.1 ∧ p.2 < extra })
      (fun p => p.1.2 * Ls.localLen + Ls.off p.1.1)
      (fun p => p.1.2 * Ld.localLen + Ld.off p.1.1)
      src
      (fun slot =>
        if h : slot < Ld.localLen * extra then
          localTransposeAt Ls Ld hbox extra src ⟨slot, h⟩
        else
          fallback) := by
  rintro ⟨⟨g, e⟩, hg, he⟩
  have hgD : Ld.inBox g := (hbox.inBox_iff g).mp hg
  have hoff : Ld.off g < Ld.localLen := Layout.off_lt_localLen Ld g hgD
  have hlt : e * Ld.localLen + Ld.off g < Ld.localLen * extra := by
    calc e * Ld.localLen + Ld.off g
        < e * Ld.localLen + Ld.localLen := Nat.add_lt_add_left hoff _
      _ = (e + 1) * Ld.localLen := (Nat.succ_mul _ _).symm
      _ ≤ extra * Ld.localLen := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
      _ = Ld.localLen * extra := Nat.mul_comm _ _
  simp only [hlt, ↓reduceDIte]
  exact localTranspose_value Ls Ld hbox extra src g e hg he hlt

/-! ## Axis-fused local transpose plan (`FusedPlan`)

Formalizes `transpose_kernel::build_fused_transpose_plan` (`FusedPlan` in
`crates/pencil-array/src/local_transpose.rs`): walking destination memory order,
skipping extent-1 axes, and coalescing adjacent axes whose source and destination
strides both advance by `prev_stride * prev_ext`. -/
section FusedPlan

/-- One axis in a fused local transpose plan. -/
structure FusedAxis where
  ext : ℕ
  srcStride : ℕ
  dstStride : ℕ
  deriving DecidableEq, Inhabited

/-- One step of `fuse_transpose_axes`. -/
def fuseStep (acc : List FusedAxis) (ext ss ds : ℕ) : List FusedAxis :=
  if ext ≤ 1 then acc
  else match acc.reverse with
    | last :: revInit =>
      if ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext then
        revInit.reverse ++ [{ last with ext := last.ext * ext }]
      else
        acc ++ [{ ext := ext, srcStride := ss, dstStride := ds }]
    | [] => [{ ext := ext, srcStride := ss, dstStride := ds }]

/-- Raw axis triples `(ext, srcStride, dstStride)` in destination memory order. -/
def rawAxisTriples {N : ℕ} (Ls Ld : Layout N) : List (ℕ × ℕ × ℕ) :=
  List.ofFn fun p : Fin N =>
    let a := Ld.perm p
    (Ls.ext a, Ls.stride a, Ld.stride a)

/-- The fused axis list computed by `fuse_transpose_axes`. -/
def fuseAxes {N : ℕ} (Ls Ld : Layout N) : List FusedAxis :=
  (rawAxisTriples Ls Ld).foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []

/-- First index in `axes` whose source stride is `1` (`find_unit_stride`). -/
def fusedSrcUnitAxis (axes : List FusedAxis) : Option ℕ :=
  (List.range axes.length).find? (fun k => decide (axes[k]!.srcStride = 1))

/-- Every `(srcOffset, dstOffset)` pair visited by iterating all coordinates in
`0 ..< ext_k` for each fused axis, in column-major order of the list. -/
def fusedOffsetPairs : List FusedAxis → List (ℕ × ℕ)
  | [] => [(0, 0)]
  | a :: rest =>
    (fusedOffsetPairs rest).flatMap fun (s, d) =>
      (List.range a.ext).map fun c => (s + c * a.srcStride, d + c * a.dstStride)

/-- Every `(srcOffset, dstOffset)` pair visited by iterating raw triples directly. -/
def rawOffsetPairs : List (ℕ × ℕ × ℕ) → List (ℕ × ℕ)
  | [] => [(0, 0)]
  | (e, ss, ds) :: rest =>
    (rawOffsetPairs rest).flatMap fun (s, d) =>
      (List.range e).map fun c => (s + c * ss, d + c * ds)

theorem fusedOffsetPairs_append (xs ys : List FusedAxis) :
    fusedOffsetPairs (xs ++ ys) =
      (fusedOffsetPairs ys).flatMap fun (sy, dy) =>
        (fusedOffsetPairs xs).map fun (sx, dx) => (sy + sx, dy + dx) := by
  induction xs with
  | nil =>
    simp [fusedOffsetPairs]
  | cons a xs ih =>
    simp only [List.cons_append, fusedOffsetPairs, ih, List.flatMap_assoc, List.flatMap_map,
      List.map_flatMap, List.map_map]
    congr 1; funext p; congr 1; funext q; congr 1; funext c
    ext <;> dsimp <;> omega

theorem rawOffsetPairs_append (xs ys : List (ℕ × ℕ × ℕ)) :
    rawOffsetPairs (xs ++ ys) =
      (rawOffsetPairs ys).flatMap fun (sy, dy) =>
        (rawOffsetPairs xs).map fun (sx, dx) => (sy + sx, dy + dx) := by
  induction xs with
  | nil =>
    simp [rawOffsetPairs]
  | cons t xs ih =>
    rcases t with ⟨e, ss, ds⟩
    simp only [List.cons_append, rawOffsetPairs, ih, List.flatMap_assoc, List.flatMap_map,
      List.map_flatMap, List.map_map]
    congr 1; funext p; congr 1; funext q; congr 1; funext c
    ext <;> dsimp <;> omega

theorem fusedOffsetPairs_singleton (a : FusedAxis) :
    fusedOffsetPairs [a] = (List.range a.ext).map fun c => (c * a.srcStride, c * a.dstStride) := by
  simp [fusedOffsetPairs]

/-- Fusing two contiguous axes `(e₁, s₁, d₁)` and `(e₂, s₁ * e₁, d₁ * e₁)` into
`(e₁ * e₂, s₁, d₁)` generates the exact same list of `(srcOff, dstOff)` pairs. -/
theorem fusedOffsetPairs_coalesce (e1 e2 s1 d1 : ℕ) :
    fusedOffsetPairs [⟨e1, s1, d1⟩, ⟨e2, s1 * e1, d1 * e1⟩] =
      fusedOffsetPairs [⟨e1 * e2, s1, d1⟩] := by
  simp only [fusedOffsetPairs, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    Nat.zero_add, List.flatMap_map]
  induction e2 with
  | zero => simp
  | succ k ih =>
    rw [Nat.mul_succ, List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, ih, List.range_add, List.map_append, List.map_map]
    congr 1
    congr 1; funext c
    ext <;> dsimp <;> rw [Nat.add_mul] <;>
      simp [Nat.mul_comm, Nat.mul_left_comm]

/-- One `fuseStep` appends `(ext, ss, ds)` while preserving the exact list of
`(srcOffset, dstOffset)` pairs for any positive extent `ext > 0`. -/
theorem fusedOffsetPairs_fuseStep (acc : List FusedAxis) {ext ss ds : ℕ} (hext : 0 < ext) :
    fusedOffsetPairs (fuseStep acc ext ss ds) =
      (List.range ext).flatMap fun c =>
        (fusedOffsetPairs acc).map fun (sa, da) => (sa + c * ss, da + c * ds) := by
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · have h1 : ext = 1 := by omega
    subst h1
    simp [List.range_one]
  · simp only [hle, ↓reduceIte]
    cases hrev : acc.reverse with
    | nil =>
      have hacc : acc = [] := List.reverse_eq_nil_iff.mp hrev
      subst hacc
      simp only [fusedOffsetPairs, List.flatMap_cons, List.flatMap_nil, List.append_nil,
        List.map_cons, List.map_nil, Nat.zero_add]
      induction (List.range ext) with
      | nil => rfl
      | cons a l ih => simp [ih]
    | cons last revInit =>
      have hacc : acc = revInit.reverse ++ [last] := by
        have := congrArg List.reverse hrev
        simpa [List.reverse_cons] using this
      by_cases hmatch : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · rcases hmatch with ⟨hss, hds⟩
        simp only [hss, hds, and_self, ↓reduceIte]
        rw [fusedOffsetPairs_append, fusedOffsetPairs_singleton]
        rw [hacc, fusedOffsetPairs_append, fusedOffsetPairs_singleton]
        simp only [List.flatMap_map, List.map_flatMap, List.map_map]
        have hstep : ∀ e2 : ℕ,
            (List.range (last.ext * e2)).flatMap (fun c =>
              (fusedOffsetPairs revInit.reverse).map fun (sx, dx) =>
                (c * last.srcStride + sx, c * last.dstStride + dx)) =
            (List.range e2).flatMap (fun c2 =>
              (List.range last.ext).flatMap fun c1 =>
                (fusedOffsetPairs revInit.reverse).map fun (sx, dx) =>
                  (c1 * last.srcStride + sx + c2 * (last.srcStride * last.ext),
                    c1 * last.dstStride + dx + c2 * (last.dstStride * last.ext))) := by
          intro e2
          induction e2 with
          | zero => simp
          | succ k ih =>
            rw [Nat.mul_succ, List.range_add, List.flatMap_append, ih, List.range_succ,
              List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
              List.flatMap_map]
            congr 1
            congr 1; funext c1; congr 1; funext p
            ext <;> dsimp <;> rw [Nat.add_mul] <;>
              simp only [Nat.mul_comm, Nat.mul_left_comm] <;> omega
        simpa [List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.map_map,
          Function.comp_def] using hstep ext
      · simp only [hmatch, ↓reduceIte]
        rw [fusedOffsetPairs_append, fusedOffsetPairs_singleton]
        simp only [List.flatMap_map]
        congr 1; funext c; congr 1; funext p
        ext <;> dsimp <;> omega

/-- **Semantic preservation of axis fusion.** For any layouts over the same non-empty
box, iterating the fused axes visits the exact same list of `(srcOffset, dstOffset)`
pairs as iterating the raw destination-order axes directly. -/
theorem fuseAxes_offsetPairs_eq {N : ℕ} (Ls Ld : Layout N) (hpos : 0 < Ls.localLen) :
    fusedOffsetPairs (fuseAxes Ls Ld) = rawOffsetPairs (rawAxisTriples Ls Ld) := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ t ∈ xs, 0 < t.1) →
      fusedOffsetPairs (xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc) =
        (rawOffsetPairs xs).flatMap fun (sx, dx) =>
          (fusedOffsetPairs acc).map fun (sa, da) => (sa + sx, da + dx) := by
    intro xs
    induction xs with
    | nil =>
      intro acc _
      simp [rawOffsetPairs]
    | cons t xs ih =>
      intro acc hxs
      rcases t with ⟨e, ss, ds⟩
      simp only [List.foldl_cons, rawOffsetPairs]
      rw [ih _ (fun u hu => hxs u (List.mem_cons_of_mem _ hu)),
        fusedOffsetPairs_fuseStep acc (hxs _ (List.mem_cons_self ..))]
      simp only [List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.map_map]
      congr 1; funext p; congr 1; funext c; congr 1; funext q
      ext <;> dsimp <;> omega
  unfold fuseAxes
  rw [go _ [] (by
    intro t ht
    simp only [rawAxisTriples, List.mem_ofFn] at ht
    rcases ht with ⟨p, rfl⟩
    exact hext _)]
  simp [fusedOffsetPairs]

/-- Evaluating `rawOffsetPairs` on `rawAxisTriples Ls Ld` lists `(Ls.off g, Ld.off g)` for
every in-box coordinate `g`, indexed directly by destination offset `k = Ld.off g`. -/
theorem rawOffsetPairs_length {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) :
    (rawOffsetPairs (rawAxisTriples Ls Ld)).length = Ls.localLen := by
  have go : ∀ xs : List (ℕ × ℕ × ℕ), (rawOffsetPairs xs).length = (xs.map (·.1)).prod := by
    intro xs
    induction xs with
    | nil => simp [rawOffsetPairs]
    | cons t xs ih =>
      rcases t with ⟨e, ss, ds⟩
      simp only [rawOffsetPairs, List.length_flatMap, List.map_cons, List.prod_cons]
      have hlen : ((rawOffsetPairs xs).map fun p => ((List.range e).map fun c =>
          (p.1 + c * ss, p.2 + c * ds)).length).sum = (rawOffsetPairs xs).length * e := by
        simp [List.map_const', List.sum_replicate, Nat.mul_comm]
      rw [hlen, ih, Nat.mul_comm]
  rw [go, rawAxisTriples, List.map_ofFn, List.prod_ofFn]
  simp only [Function.comp_def]
  have hEq : (∏ p : Fin N, Ls.ext (Ld.perm p)) = ∏ p : Fin N, Ld.memExt p :=
    Finset.prod_congr rfl fun p _ => hbox.ext_eq (Ld.perm p)
  rw [hEq, ← Layout.localLen_eq_memProd, ← hbox.localLen_eq]

/-- For every in-box coordinate `g`, the `(Ld.off g)`-th entry of
`fusedOffsetPairs (fuseAxes Ls Ld)` is `(Ls.off g, Ld.off g)`. -/
theorem fuseAxes_offsetPairs_getElem {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (g : Fin N → ℕ) (hg : Ls.inBox g) :
    ∃ hlt : Ld.off g < (fusedOffsetPairs (fuseAxes Ls Ld)).length,
      (fusedOffsetPairs (fuseAxes Ls Ld))[Ld.off g]'hlt = (Ls.off g, Ld.off g) := by
  have hpos : 0 < Ls.localLen := by
    unfold Layout.localLen
    exact Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun a _ => by
      have := hg a; unfold Layout.ext; omega)
  have hgD : Ld.inBox g := (hbox.inBox_iff g).mp hg
  have hoff_lt : Ld.off g < Ls.localLen := by
    rw [hbox.localLen_eq]; exact Layout.off_lt_localLen Ld g hgD
  rw [fuseAxes_offsetPairs_eq Ls Ld hpos]
  have hlen : (rawOffsetPairs (rawAxisTriples Ls Ld)).length = Ls.localLen :=
    rawOffsetPairs_length Ls Ld hbox
  refine ⟨by omega, ?_⟩
  -- Prove by induction on `k ≤ N` for the suffix `drop k` of `rawAxisTriples`.
  have hgen : ∀ (k : ℕ) (hk : k ≤ N),
      let tail := (rawAxisTriples Ls Ld).drop k
      let idx := ∑ p : Fin N, if k ≤ p.val then
          Ld.memIdx g p * ∏ q ∈ Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < p), Ld.memExt q
        else 0
      let soff := ∑ p : Fin N, if k ≤ p.val then (g (Ld.perm p) - Ls.lo (Ld.perm p)) * Ls.stride (Ld.perm p) else 0
      let doff := ∑ p : Fin N, if k ≤ p.val then (g (Ld.perm p) - Ld.lo (Ld.perm p)) * Ld.stride (Ld.perm p) else 0
      ∃ hlt' : idx < (rawOffsetPairs tail).length,
        (rawOffsetPairs tail)[idx]'hlt' = (soff, doff) := by
    intro k hk
    induction hrem : N - k generalizing k with
    | zero =>
      have hkN : k = N := by omega
      subst k
      have hdrop : (rawAxisTriples Ls Ld).drop N = [] := by
        simp [rawAxisTriples]
      have hzero : ∀ (f : Fin N → ℕ), (∑ p : Fin N, if N ≤ p.val then f p else 0) = 0 := by
        intro f
        exact Finset.sum_eq_zero fun p _ => by simp [show ¬ N ≤ p.val by omega]
      simp only [hdrop, rawOffsetPairs, hzero]
      exact ⟨by simp, rfl⟩
    | succ r ih =>
      have hklt : k < N := by omega
      let pk : Fin N := ⟨k, hklt⟩
      have hdrop : (rawAxisTriples Ls Ld).drop k =
          (Ls.ext (Ld.perm pk), Ls.stride (Ld.perm pk), Ld.stride (Ld.perm pk)) ::
            (rawAxisTriples Ls Ld).drop (k + 1) := by
        rw [List.drop_eq_getElem_cons (by simp [rawAxisTriples]; omega)]
        congr 1
        simp [rawAxisTriples, pk]
      obtain ⟨hlt_rest, hget_rest⟩ := ih (k + 1) (by omega) (by omega)
      set rest := (rawAxisTriples Ls Ld).drop (k + 1)
      set e := Ls.ext (Ld.perm pk)
      set c := g (Ld.perm pk) - Ls.lo (Ld.perm pk)
      have he_eq : e = Ld.memExt pk := hbox.ext_eq (Ld.perm pk)
      have hc_eq : c = Ld.memIdx g pk := by
        simp only [c, Layout.memIdx, hbox.1 (Ld.perm pk)]
      have hc_lt : c < e := by
        have := hg (Ld.perm pk); simp only [c, e, Layout.ext]; omega
      set idx_rest := ∑ p : Fin N, if k + 1 ≤ p.val then
          Ld.memIdx g p * ∏ q ∈ Finset.univ.filter (fun q : Fin N => k + 1 ≤ q.val ∧ q < p), Ld.memExt q
        else 0
      set idx_k := ∑ p : Fin N, if k ≤ p.val then
          Ld.memIdx g p * ∏ q ∈ Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < p), Ld.memExt q
        else 0
      have hidx_eq : idx_k = idx_rest * e + c := by
        rw [he_eq, hc_eq]
        have hsplit : idx_k = Ld.memIdx g pk * 1 +
            ∑ p : Fin N, if k + 1 ≤ p.val then
              Ld.memIdx g p * ∏ q ∈ Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < p), Ld.memExt q
            else 0 := by
          simp only [idx_k]
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ pk)]
          congr 1
          · have hempty : Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < pk) = ∅ := by
              ext q; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
                iff_false, pk, Fin.lt_def]; omega
            simp [pk, hempty]
          · rw [← Finset.add_sum_erase (f := fun p : Fin N => if k + 1 ≤ p.val then
                Ld.memIdx g p * ∏ q ∈ Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < p), Ld.memExt q
              else 0) _ (Finset.mem_univ pk)]
            simp only [pk, show ¬ k + 1 ≤ k by omega, ↓reduceIte, Nat.zero_add]
            refine Finset.sum_congr rfl fun p hp => ?_
            have hne : p ≠ pk := Finset.ne_of_mem_erase hp
            have hneVal : p.val ≠ k := fun h => hne (Fin.ext h)
            by_cases hge : k ≤ p.val
            · have hge1 : k + 1 ≤ p.val := by omega
              simp [hge, hge1]
            · have hnge1 : ¬ k + 1 ≤ p.val := by omega
              simp [hge, hnge1]
        have hmul : idx_rest * Ld.memExt pk =
            ∑ p : Fin N, if k + 1 ≤ p.val then
              Ld.memIdx g p * ∏ q ∈ Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < p), Ld.memExt q
            else 0 := by
          simp only [idx_rest, Finset.sum_mul]
          refine Finset.sum_congr rfl fun p _ => ?_
          by_cases hge : k + 1 ≤ p.val
          · simp only [hge, ↓reduceIte, Nat.mul_assoc]
            congr 1
            have hmem : pk ∈ Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < p) := by
              simp only [Finset.mem_filter, Finset.mem_univ, true_and, pk, Fin.lt_def]
              omega
            have herase : (Finset.univ.filter (fun q : Fin N => k ≤ q.val ∧ q < p)).erase pk =
                Finset.univ.filter (fun q : Fin N => k + 1 ≤ q.val ∧ q < p) := by
              ext q
              simp only [Finset.mem_erase, Finset.mem_filter, Finset.mem_univ, true_and, pk,
                Fin.lt_def]
              have : (⟨k, hklt⟩ : Fin N).val = k := rfl
              omega
            rw [← Finset.mul_prod_erase _ _ hmem, herase, Nat.mul_comm]
          · simp [hge]
        rw [hsplit, ← hmul, Nat.mul_one, Nat.add_comm]
      have hflat : ∀ (xs : List (ℕ × ℕ)) (i : ℕ) (hi : i < xs.length) (j : ℕ) (hj : j < e)
          (f : ℕ × ℕ → ℕ → ℕ × ℕ),
          ∃ hlt'' : i * e + j < (xs.flatMap fun p => (List.range e).map (f p)).length,
            (xs.flatMap fun p => (List.range e).map (f p))[i * e + j]'hlt'' = f (xs[i]'hi) j := by
        intro xs
        induction xs with
        | nil => intro i hi; simp at hi
        | cons x xs ihx =>
          intro i hi j hj f
          cases i with
          | zero =>
            simp only [Nat.zero_mul, Nat.zero_add, List.flatMap_cons]
            refine ⟨by simp; omega, ?_⟩
            rw [List.getElem_append_left (by simp; omega)]
            simp
          | succ i =>
            simp only [List.flatMap_cons]
            obtain ⟨hlt_t, hget_t⟩ := ihx i (by simpa using hi) j hj f
            have hidx_s : (i + 1) * e + j = e + (i * e + j) := by rw [Nat.succ_mul]; omega
            refine ⟨by simp only [List.length_append, List.length_map, List.length_range]; omega, ?_⟩
            have hge : e ≤ (i + 1) * e + j := by omega
            rw [List.getElem_append_right (by simp; omega)]
            simp only [List.length_map, List.length_range]
            have hsub : (i + 1) * e + j - e = i * e + j := by omega
            simpa [hsub] using hget_t
      obtain ⟨hlt'', hget''⟩ := hflat (rawOffsetPairs rest) idx_rest hlt_rest c hc_lt
        (fun p ci => (p.1 + ci * Ls.stride (Ld.perm pk), p.2 + ci * Ld.stride (Ld.perm pk)))
      have hstep_len : (rawOffsetPairs ((rawAxisTriples Ls Ld).drop k)).length =
          ((rawOffsetPairs rest).flatMap fun p =>
            (List.range e).map fun ci =>
              (p.1 + ci * Ls.stride (Ld.perm pk), p.2 + ci * Ld.stride (Ld.perm pk))).length := by
        rw [hdrop, rawOffsetPairs]
      refine ⟨by rw [hstep_len, hidx_eq]; exact hlt'', ?_⟩
      have hget_final : (rawOffsetPairs ((rawAxisTriples Ls Ld).drop k))[idx_k]'(by
          rw [hstep_len, hidx_eq]; exact hlt'') =
          (((rawOffsetPairs rest)[idx_rest]'hlt_rest).1 + c * Ls.stride (Ld.perm pk),
           ((rawOffsetPairs rest)[idx_rest]'hlt_rest).2 + c * Ld.stride (Ld.perm pk)) := by
        simp only [hdrop, rawOffsetPairs, hidx_eq]
        exact hget''
      rw [hget_final, hget_rest]
      ext <;> dsimp
      · symm
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ pk), Nat.add_comm]
        congr 1
        · rw [← Finset.add_sum_erase (f := fun p : Fin N => if k + 1 ≤ p.val then
              (g (Ld.perm p) - Ls.lo (Ld.perm p)) * Ls.stride (Ld.perm p) else 0) _ (Finset.mem_univ pk)]
          simp only [pk, show ¬ k + 1 ≤ k by omega, ↓reduceIte, Nat.zero_add]
          refine Finset.sum_congr rfl fun p hp => ?_
          have hne : p.val ≠ k := fun h => Finset.ne_of_mem_erase hp (Fin.ext h)
          by_cases hge : k ≤ p.val
          · simp [hge, show k + 1 ≤ p.val by omega]
          · simp [hge, show ¬ k + 1 ≤ p.val by omega]
        · simp [pk, c]
      · symm
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ pk), Nat.add_comm]
        congr 1
        · rw [← Finset.add_sum_erase (f := fun p : Fin N => if k + 1 ≤ p.val then
              (g (Ld.perm p) - Ld.lo (Ld.perm p)) * Ld.stride (Ld.perm p) else 0) _ (Finset.mem_univ pk)]
          simp only [pk, show ¬ k + 1 ≤ k by omega, ↓reduceIte, Nat.zero_add]
          refine Finset.sum_congr rfl fun p hp => ?_
          have hne : p.val ≠ k := fun h => Finset.ne_of_mem_erase hp (Fin.ext h)
          by_cases hge : k ≤ p.val
          · simp [hge, show k + 1 ≤ p.val by omega]
          · simp [hge, show ¬ k + 1 ≤ p.val by omega]
        · simp [pk, c, hbox.1 (Ld.perm pk)]
  obtain ⟨hlt0, hget0⟩ := hgen 0 (Nat.zero_le N)
  have hidx0 : (∑ p : Fin N, if 0 ≤ p.val then
      Ld.memIdx g p * ∏ q ∈ Finset.univ.filter (fun q : Fin N => 0 ≤ q.val ∧ q < p), Ld.memExt q
    else 0) = Ld.off g := by
    rw [Layout.off_eq_finColMajor_mem, finColMajor]
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [Nat.zero_le, true_and, ↓reduceIte]
  have hsoff0 : (∑ p : Fin N, if 0 ≤ p.val then
      (g (Ld.perm p) - Ls.lo (Ld.perm p)) * Ls.stride (Ld.perm p) else 0) = Ls.off g := by
    unfold Layout.off
    rw [← Equiv.sum_comp Ld.perm (fun a => (g a - Ls.lo a) * Ls.stride a)]
    refine Finset.sum_congr rfl fun p _ => by simp
  have hdoff0 : (∑ p : Fin N, if 0 ≤ p.val then
      (g (Ld.perm p) - Ld.lo (Ld.perm p)) * Ld.stride (Ld.perm p) else 0) = Ld.off g := by
    unfold Layout.off
    rw [← Equiv.sum_comp Ld.perm (fun a => (g a - Ld.lo a) * Ld.stride a)]
    refine Finset.sum_congr rfl fun p _ => by simp
  simpa only [List.drop_zero, hidx0, hsoff0, hdoff0] using hget0

theorem fuseStep_ext_gt_one {acc : List FusedAxis} {ext ss ds : ℕ}
    (hacc : ∀ a ∈ acc, 1 < a.ext) :
    ∀ a ∈ fuseStep acc ext ss ds, 1 < a.ext := by
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · simp only [hle, ↓reduceIte]; exact hacc
  · simp only [hle, ↓reduceIte]
    have hext : 1 < ext := by omega
    cases hrev : acc.reverse with
    | nil =>
      intro a ha
      simp only [List.mem_singleton] at ha
      subst ha; exact hext
    | cons last revInit =>
      have haccEq : acc = revInit.reverse ++ [last] := by
        have := congrArg List.reverse hrev
        simpa [List.reverse_cons] using this
      have hlast : 1 < last.ext := hacc last (by rw [haccEq]; simp)
      by_cases hm : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · simp only [hm.1, hm.2, and_self, ↓reduceIte]
        intro a ha
        simp only [List.mem_append, List.mem_singleton] at ha
        rcases ha with ha | rfl
        · exact hacc a (by rw [haccEq]; exact List.mem_append_left _ ha)
        · dsimp; exact Nat.lt_of_lt_of_le hlast (Nat.le_mul_of_pos_right _ (by omega))
      · simp only [hm, ↓reduceIte]
        intro a ha
        simp only [List.mem_append, List.mem_singleton] at ha
        rcases ha with ha | rfl
        · exact hacc a ha
        · exact hext

theorem fuseStep_prod (acc : List FusedAxis) {ext ss ds : ℕ} (hext : 0 < ext) :
    ((fuseStep acc ext ss ds).map (·.ext)).prod = (acc.map (·.ext)).prod * ext := by
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · have h1 : ext = 1 := by omega
    subst h1; simp
  · simp only [hle, ↓reduceIte]
    cases hrev : acc.reverse with
    | nil =>
      have hacc : acc = [] := List.reverse_eq_nil_iff.mp hrev
      subst hacc; simp
    | cons last revInit =>
      have hacc : acc = revInit.reverse ++ [last] := by
        have := congrArg List.reverse hrev
        simpa [List.reverse_cons] using this
      by_cases hm : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · simp only [hm.1, hm.2, and_self, ↓reduceIte]
        rw [hacc]; simp [List.map_append, List.prod_append, Nat.mul_assoc]
      · simp only [hm, ↓reduceIte]
        simp [List.map_append, List.prod_append]

theorem fuseStep_length_le (acc : List FusedAxis) (ext ss ds : ℕ) :
    (fuseStep acc ext ss ds).length ≤ acc.length + 1 := by
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · simp only [hle, ↓reduceIte]; omega
  · simp only [hle, ↓reduceIte]
    cases hrev : acc.reverse with
    | nil => simp
    | cons last revInit =>
      have hlen : revInit.length + 1 = acc.length := by
        have := congrArg List.length hrev
        simpa using this.symm
      by_cases hm : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · simp only [hm.1, hm.2, and_self, ↓reduceIte, List.length_append, List.length_reverse,
          List.length_singleton]
        omega
      · simp only [hm, ↓reduceIte, List.length_append, List.length_singleton]
        omega

theorem fuseStep_preserves_head_strides {acc : List FusedAxis} (hne : acc ≠ [])
    (ext ss ds : ℕ) :
    ∃ hne' : fuseStep acc ext ss ds ≠ [],
      ((fuseStep acc ext ss ds).head hne').srcStride = (acc.head hne).srcStride ∧
      ((fuseStep acc ext ss ds).head hne').dstStride = (acc.head hne).dstStride := by
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · simp only [hle, ↓reduceIte]; exact ⟨hne, trivial, trivial⟩
  · simp only [hle, ↓reduceIte]
    cases hrev : acc.reverse with
    | nil => exact absurd (List.reverse_eq_nil_iff.mp hrev) hne
    | cons last revInit =>
      have hacc : acc = revInit.reverse ++ [last] := by
        have := congrArg List.reverse hrev
        simpa [List.reverse_cons] using this
      by_cases hm : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · simp only [hm.1, hm.2, and_self, ↓reduceIte]
        have hheadEq : ∀ (p : List FusedAxis), acc = p ++ [last] →
            ∃ hne' : p ++ [{ last with ext := last.ext * ext }] ≠ [],
              ((p ++ [{ last with ext := last.ext * ext }]).head hne').srcStride =
                (acc.head hne).srcStride ∧
              ((p ++ [{ last with ext := last.ext * ext }]).head hne').dstStride =
                (acc.head hne).dstStride := by
          intro p hp
          cases p with
          | nil =>
            subst hp; exact ⟨by simp, rfl, rfl⟩
          | cons hd tl =>
            subst hp; exact ⟨by simp, rfl, rfl⟩
        exact hheadEq revInit.reverse hacc
      · simp only [hm, ↓reduceIte]
        refine ⟨by simp, ?_, ?_⟩
        · cases acc with
          | nil => exact absurd rfl hne
          | cons hd tl => simp
        · cases acc with
          | nil => exact absurd rfl hne
          | cons hd tl => simp

theorem fuseStep_preserves_srcStride_mem {acc : List FusedAxis} {s : ℕ}
    (hmem : ∃ a ∈ acc, a.srcStride = s) (ext ss ds : ℕ) :
    ∃ a ∈ fuseStep acc ext ss ds, a.srcStride = s := by
  rcases hmem with ⟨a, ha, hs⟩
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · simp only [hle, ↓reduceIte]; exact ⟨a, ha, hs⟩
  · simp only [hle, ↓reduceIte]
    cases hrev : acc.reverse with
    | nil =>
      rw [List.reverse_eq_nil_iff.mp hrev] at ha; cases ha
    | cons last revInit =>
      have hacc : acc = revInit.reverse ++ [last] := by
        have := congrArg List.reverse hrev
        simpa [List.reverse_cons] using this
      by_cases hm : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · simp only [hm.1, hm.2, and_self, ↓reduceIte]
        rw [hacc] at ha
        simp only [List.mem_append, List.mem_singleton] at ha
        rcases ha with ha | rfl
        · exact ⟨a, List.mem_append_left _ ha, hs⟩
        · exact ⟨{ a with ext := a.ext * ext }, by simp, hs⟩
      · simp only [hm, ↓reduceIte]
        exact ⟨a, List.mem_append_left _ ha, hs⟩

theorem fuseStep_inserts_srcStride_one {acc : List FusedAxis}
    (hgt : ∀ a ∈ acc, 1 < a.ext) (hpos : ∀ a ∈ acc, 0 < a.srcStride)
    {ext ds : ℕ} (hext : 1 < ext) :
    ∃ a ∈ fuseStep acc ext 1 ds, a.srcStride = 1 := by
  unfold fuseStep
  have hnotle : ¬ ext ≤ 1 := by omega
  simp only [hnotle, ↓reduceIte]
  cases hrev : acc.reverse with
  | nil => exact ⟨⟨ext, 1, ds⟩, by simp, rfl⟩
  | cons last revInit =>
    have hacc : acc = revInit.reverse ++ [last] := by
      have := congrArg List.reverse hrev
      simpa [List.reverse_cons] using this
    have hlastExt : 1 < last.ext := hgt last (by rw [hacc]; simp)
    have hlastPos : 0 < last.srcStride := hpos last (by rw [hacc]; simp)
    have hneq : (1 : ℕ) ≠ last.srcStride * last.ext := by
      have : 2 ≤ last.srcStride * last.ext :=
        Nat.le_trans (by omega) (Nat.mul_le_mul hlastPos hlastExt)
      omega
    simp only [hneq, false_and, ↓reduceIte]
    exact ⟨⟨ext, 1, ds⟩, by simp, rfl⟩

/-- Every fused axis has extent strictly greater than `1`. -/
theorem fuseAxes_ext_gt_one {N : ℕ} (Ls Ld : Layout N) :
    ∀ a ∈ fuseAxes Ls Ld, 1 < a.ext := by
  unfold fuseAxes
  have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ a ∈ acc, 1 < a.ext) →
      ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 1 < a.ext := by
    intro xs
    induction xs with
    | nil => intro acc hacc; exact hacc
    | cons t xs ih =>
      intro acc hacc
      exact ih _ (fuseStep_ext_gt_one hacc)
  exact go _ [] (by simp)

/-- The product of the fused extents equals `Ls.localLen`. -/
theorem fuseAxes_prod {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) :
    ((fuseAxes Ls Ld).map (·.ext)).prod = Ls.localLen := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ t ∈ xs, 0 < t.1) →
      ((xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).map (·.ext)).prod =
        (acc.map (·.ext)).prod * (xs.map (·.1)).prod := by
    intro xs
    induction xs with
    | nil => intro acc _; simp
    | cons t xs ih =>
      intro acc hxs
      simp only [List.foldl_cons, List.map_cons, List.prod_cons]
      rw [ih _ (fun u hu => hxs u (List.mem_cons_of_mem _ hu)),
        fuseStep_prod acc (hxs t (List.mem_cons_self ..)), Nat.mul_assoc]
  unfold fuseAxes
  rw [go _ [] (by
    intro t ht
    simp only [rawAxisTriples, List.mem_ofFn] at ht
    rcases ht with ⟨p, rfl⟩
    exact hext _)]
  simp only [List.map_nil, List.prod_nil, Nat.one_mul, rawAxisTriples, List.map_ofFn,
    List.prod_ofFn, Function.comp_def]
  have hEq : (∏ p : Fin N, Ls.ext (Ld.perm p)) = ∏ p : Fin N, Ld.memExt p :=
    Finset.prod_congr rfl fun p _ => hbox.ext_eq (Ld.perm p)
  rw [hEq, ← Layout.localLen_eq_memProd, ← hbox.localLen_eq]

/-- Every axis in `fuseAxes Ls Ld` has positive `srcStride` when `0 < Ls.localLen`. -/
theorem fuseAxes_srcStride_pos {N : ℕ} (Ls Ld : Layout N) (hpos : 0 < Ls.localLen) :
    ∀ a ∈ fuseAxes Ls Ld, 0 < a.srcStride := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hstridePos : ∀ a : Fin N, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => Nat.ne_of_gt (hext (Ls.perm q)))
  have go : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ a ∈ acc, 0 < a.srcStride) → (∀ t ∈ xs, 0 < t.2.1) →
      ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 0 < a.srcStride := by
    intro xs
    induction xs with
    | nil => intro acc hacc _; exact hacc
    | cons t xs ih =>
      intro acc hacc hxs
      refine ih _ ?_ (fun u hu => hxs u (List.mem_cons_of_mem _ hu))
      unfold fuseStep
      by_cases hle : t.1 ≤ 1
      · simp only [hle, ↓reduceIte]; exact hacc
      · simp only [hle, ↓reduceIte]
        cases hrev : acc.reverse with
        | nil =>
          intro a ha; simp only [List.mem_singleton] at ha; subst ha
          exact hxs t (List.mem_cons_self ..)
        | cons last revInit =>
          have haccEq : acc = revInit.reverse ++ [last] := by
            have := congrArg List.reverse hrev
            simpa [List.reverse_cons] using this
          by_cases hm : t.2.1 = last.srcStride * last.ext ∧ t.2.2 = last.dstStride * last.ext
          · simp only [hm.1, hm.2, and_self, ↓reduceIte]
            intro a ha
            simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hacc a (by rw [haccEq]; exact List.mem_append_left _ ha)
            · exact hacc last (by rw [haccEq]; simp)
          · simp only [hm, ↓reduceIte]
            intro a ha
            simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact hacc a ha
            · exact hxs t (List.mem_cons_self ..)
  exact go _ [] (by simp) (by
    intro t ht
    simp only [rawAxisTriples, List.mem_ofFn] at ht
    rcases ht with ⟨p, rfl⟩
    exact hstridePos _)

/-- If the fused plan is non-empty, its leading axis (`index 0`) has
`dstStride = 1`. -/
theorem fuseAxes_head_dstStride_one {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ((fuseAxes Ls Ld).head hne).dstStride = 1 := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hStepEmpty : ∀ (xs : List (ℕ × ℕ × ℕ)),
      (∀ t ∈ xs, t.1 ≤ 1) →
      xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = [] := by
    intro xs hxs
    induction xs with
    | nil => rfl
    | cons t xs ih =>
      simp only [List.foldl_cons, fuseStep, hxs t (List.mem_cons_self ..), ↓reduceIte]
      exact ih (fun u hu => hxs u (List.mem_cons_of_mem _ hu))
  have hFoldHead : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis) (h0 : acc ≠ []),
      ∃ hne' : xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc ≠ [],
        ((xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).head hne').dstStride =
          (acc.head h0).dstStride := by
    intro xs
    induction xs with
    | nil => intro acc h0; exact ⟨h0, rfl⟩
    | cons t xs ih =>
      intro acc h0
      obtain ⟨h1, -, hd1⟩ := fuseStep_preserves_head_strides h0 t.1 t.2.1 t.2.2
      obtain ⟨h2, hd2⟩ := ih _ h1
      exact ⟨h2, hd2.trans hd1⟩
  have hexists : ∃ p : Fin N, 1 < Ls.ext (Ld.perm p) := by
    by_contra hall
    push Not at hall
    have : fuseAxes Ls Ld = [] := hStepEmpty (rawAxisTriples Ls Ld) (by
      intro t ht
      simp only [rawAxisTriples, List.mem_ofFn] at ht
      rcases ht with ⟨p, rfl⟩
      exact hall p)
    exact hne this
  let p0 : Fin N := Fin.find (p := fun p : Fin N => 1 < Ls.ext (Ld.perm p)) hexists
  have hp0_gt : 1 < Ls.ext (Ld.perm p0) := Fin.find_spec hexists
  have hp0_min : ∀ q : Fin N, q < p0 → Ls.ext (Ld.perm q) = 1 := by
    intro q hq
    have hnot : ¬ (1 < Ls.ext (Ld.perm q)) := Fin.find_min hexists hq
    have hgt0 := hext (Ld.perm q)
    omega
  have hdStride1 : Ld.stride (Ld.perm p0) = 1 := by
    rw [Layout.stride_perm]
    refine Finset.prod_eq_one fun q hq => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq
    rw [Layout.memExt, ← hbox.ext_eq]
    exact hp0_min q hq
  have hlen : (rawAxisTriples Ls Ld).length = N := by simp [rawAxisTriples]
  have hsplit := (List.take_append_drop p0.val (rawAxisTriples Ls Ld)).symm
  have hdrop : (rawAxisTriples Ls Ld).drop p0.val =
      (Ls.ext (Ld.perm p0), Ls.stride (Ld.perm p0), Ld.stride (Ld.perm p0)) ::
        (rawAxisTriples Ls Ld).drop (p0.val + 1) := by
    rw [List.drop_eq_getElem_cons (by omega)]
    congr 1
    simp [rawAxisTriples]
  have htakeEmpty : ((rawAxisTriples Ls Ld).take p0.val).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = [] := by
    refine hStepEmpty _ fun t ht => ?_
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ht
    rw [List.length_take] at hi
    have hi' : i < N := by omega
    have hi_p0 : i < p0.val := by omega
    rw [List.getElem_take]
    simp only [rawAxisTriples, List.getElem_ofFn]
    have h1 := hp0_min ⟨i, hi'⟩ hi_p0
    omega
  have hEq : fuseAxes Ls Ld =
      ((rawAxisTriples Ls Ld).drop (p0.val + 1)).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2)
        [⟨Ls.ext (Ld.perm p0), Ls.stride (Ld.perm p0), 1⟩] := by
    unfold fuseAxes
    conv_lhs => rw [hsplit, List.foldl_append, htakeEmpty, hdrop, List.foldl_cons]
    simp only [fuseStep, show ¬ Ls.ext (Ld.perm p0) ≤ 1 by omega, ↓reduceIte,
      List.reverse_nil, hdStride1]
  obtain ⟨hne', hhead⟩ := hFoldHead ((rawAxisTriples Ls Ld).drop (p0.val + 1))
    [⟨Ls.ext (Ld.perm p0), Ls.stride (Ld.perm p0), 1⟩] (by simp)
  simpa [hEq] using hhead

/-- Whenever the fused plan is non-empty, some fused axis has `srcStride = 1`.
This formally justifies `LocalTransposePlan`'s `unreachable!` on
`src_unit_axis = None` for every valid non-empty dense layout. -/
theorem fuseAxes_exists_srcStride_one {N : ℕ} (Ls Ld : Layout N)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ∃ a ∈ fuseAxes Ls Ld, a.srcStride = 1 := by
  have hext : ∀ a : Fin N, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hstridePos : ∀ a : Fin N, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => Nat.ne_of_gt (hext (Ls.perm q)))
  have hexists : ∃ p : Fin N, 1 < Ls.ext (Ls.perm p) := by
    by_contra hall
    push Not at hall
    have hStepEmpty : ∀ (xs : List (ℕ × ℕ × ℕ)),
        (∀ t ∈ xs, t.1 ≤ 1) →
        xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = [] := by
      intro xs hxs
      induction xs with
      | nil => rfl
      | cons t xs ih =>
        simp only [List.foldl_cons, fuseStep, hxs t (List.mem_cons_self ..), ↓reduceIte]
        exact ih (fun u hu => hxs u (List.mem_cons_of_mem _ hu))
    have : fuseAxes Ls Ld = [] := hStepEmpty (rawAxisTriples Ls Ld) (by
      intro t ht
      simp only [rawAxisTriples, List.mem_ofFn] at ht
      rcases ht with ⟨p, rfl⟩
      have := hall (Ls.perm.symm (Ld.perm p))
      simpa using this)
    exact hne this
  let q0 : Fin N := Fin.find (p := fun p : Fin N => 1 < Ls.ext (Ls.perm p)) hexists
  have hq0_gt : 1 < Ls.ext (Ls.perm q0) := Fin.find_spec hexists
  have hq0_min : ∀ r : Fin N, r < q0 → Ls.ext (Ls.perm r) = 1 := by
    intro r hr
    have hnot : ¬ (1 < Ls.ext (Ls.perm r)) := Fin.find_min hexists hr
    have hgt0 := hext (Ls.perm r)
    omega
  have hsStride1 : Ls.stride (Ls.perm q0) = 1 := by
    rw [Layout.stride_perm]
    refine Finset.prod_eq_one fun r hr => ?_
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hr
    exact hq0_min r hr
  let pTarget : Fin N := Ld.perm.symm (Ls.perm q0)
  have hpTarget_eq : Ld.perm pTarget = Ls.perm q0 := Equiv.apply_symm_apply _ _
  have hsplit := (List.take_append_drop pTarget.val (rawAxisTriples Ls Ld)).symm
  have hlen : (rawAxisTriples Ls Ld).length = N := by simp [rawAxisTriples]
  have hdrop : (rawAxisTriples Ls Ld).drop pTarget.val =
      (Ls.ext (Ls.perm q0), 1, Ld.stride (Ls.perm q0)) ::
        (rawAxisTriples Ls Ld).drop (pTarget.val + 1) := by
    rw [List.drop_eq_getElem_cons (by omega)]
    congr 1
    simp [rawAxisTriples, hpTarget_eq, hsStride1]
  have hPrefixGt : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ a ∈ acc, 1 < a.ext) →
      ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 1 < a.ext := by
    intro xs; induction xs with
    | nil => intro acc h; exact h
    | cons t xs ih => intro acc h; exact ih _ (fuseStep_ext_gt_one h)
  have hPrefixPos : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∀ a ∈ acc, 0 < a.srcStride) → (∀ t ∈ xs, 0 < t.2.1) →
      ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 0 < a.srcStride := by
    intro xs; induction xs with
    | nil => intro acc h _; exact h
    | cons t xs ih =>
      intro acc h hxs
      refine ih _ ?_ (fun u hu => hxs u (List.mem_cons_of_mem _ hu))
      unfold fuseStep
      by_cases hle : t.1 ≤ 1
      · simp only [hle, ↓reduceIte]; exact h
      · simp only [hle, ↓reduceIte]
        cases hrev : acc.reverse with
        | nil => intro a ha; simp at ha; subst ha; exact hxs t (List.mem_cons_self ..)
        | cons last revInit =>
          have haccEq : acc = revInit.reverse ++ [last] := by
            have := congrArg List.reverse hrev; simpa [List.reverse_cons] using this
          by_cases hm : t.2.1 = last.srcStride * last.ext ∧ t.2.2 = last.dstStride * last.ext
          · simp only [hm.1, hm.2, and_self, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact h a (by rw [haccEq]; exact List.mem_append_left _ ha)
            · exact h last (by rw [haccEq]; simp)
          · simp only [hm, ↓reduceIte]
            intro a ha; simp only [List.mem_append, List.mem_singleton] at ha
            rcases ha with ha | rfl
            · exact h a ha
            · exact hxs t (List.mem_cons_self ..)
  have hFoldPres : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∃ a ∈ acc, a.srcStride = 1) →
      ∃ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, a.srcStride = 1 := by
    intro xs; induction xs with
    | nil => intro acc h; exact h
    | cons t xs ih => intro acc h; exact ih _ (fuseStep_preserves_srcStride_mem h _ _ _)
  unfold fuseAxes
  rw [hsplit, List.foldl_append, hdrop, List.foldl_cons]
  let accBefore := ((rawAxisTriples Ls Ld).take pTarget.val).foldl
    (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) []
  have hgtB : ∀ a ∈ accBefore, 1 < a.ext := hPrefixGt _ [] (by simp)
  have hposB : ∀ a ∈ accBefore, 0 < a.srcStride := hPrefixPos _ [] (by simp) (by
    intro t ht
    have hm := List.mem_of_mem_take ht
    simp only [rawAxisTriples, List.mem_ofFn] at hm
    rcases hm with ⟨p, rfl⟩
    exact hstridePos _)
  exact hFoldPres _ _ (fuseStep_inserts_srcStride_one hgtB hposB hq0_gt)

/-- `fusedSrcUnitAxis` succeeds (`isSome = true`) whenever `fuseAxes Ls Ld` is
non-empty. -/
theorem fusedSrcUnitAxis_isSome {N : ℕ} (Ls Ld : Layout N)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ∃ k < (fuseAxes Ls Ld).length, fusedSrcUnitAxis (fuseAxes Ls Ld) = some k ∧
      (fuseAxes Ls Ld)[k]!.srcStride = 1 := by
  obtain ⟨a, ha, hs⟩ := fuseAxes_exists_srcStride_one Ls Ld hpos hne
  obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ha
  have hsome : (fusedSrcUnitAxis (fuseAxes Ls Ld)).isSome = true := by
    unfold fusedSrcUnitAxis
    rw [List.find?_isSome]
    refine ⟨idx, List.mem_range.mpr hidx, ?_⟩
    rw [getElem!_pos (fuseAxes Ls Ld) idx hidx, hs]
    rfl
  obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp hsome
  have hmem := List.mem_of_find?_eq_some hk
  have hpred := List.find?_some hk
  exact ⟨k, List.mem_range.mp hmem, hk, of_decide_eq_true hpred⟩

end FusedPlan

end PencilSpec.Algorithm.Transpose
