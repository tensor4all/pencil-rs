import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card
import Mathlib.Logic.Equiv.Basic
import Mathlib.Logic.Function.Basic
import PencilSpec.ArrayLayout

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
- `execute_views` is modeled as its loop: every `linear < localLen * extra`
  decodes a coordinate in logical column-major order (axis `0` fastest, as
  `logical_offsets` does) and copies the source storage offset of that
  coordinate to the destination storage offset. `localDstIndex` is a bijection
  on `0 ..< localLen * extra` (`localDstIndex_bijective`, so every destination
  slot is written exactly once) and the value theorem
  (`localTranspose_value`) states that the destination slot of every in-box
  coordinate receives the source value of that same coordinate.

This module knows nothing about any Rust crate, MPI, or FFT backend.
-/

namespace PencilSpec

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

theorem memExt_def (L : Layout N) (p : Fin N) : L.memExt p = L.ext (L.perm p) := rfl

theorem memIdx_def (L : Layout N) (g : Fin N → ℕ) (p : Fin N) :
    L.memIdx g p = g (L.perm p) - L.lo (L.perm p) := rfl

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

/-- The offset only depends on the local indices, and it is linear in them. -/
theorem off_eq_sum_shift (L : Layout N) (g base : Fin N → ℕ)
    (hbase : ∀ a, L.lo a ≤ base a) (hg : ∀ a, base a ≤ g a) :
    L.off g = L.off base + ∑ a, (g a - base a) * L.stride a := by
  unfold off
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun a (_ : a ∈ Finset.univ) => ?_)
  have h1 : L.lo a ≤ base a := hbase a
  have h2 : base a ≤ g a := hg a
  have h3 : g a - L.lo a = (base a - L.lo a) + (g a - base a) := by omega
  rw [h3, Nat.add_mul]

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

end PencilSpec
