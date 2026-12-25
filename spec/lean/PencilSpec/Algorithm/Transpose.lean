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
    simp only [finColMajor, Fin.sum_univ_succ, Finset.mul_sum]
    congr 1
    · simp
    · refine Finset.sum_congr rfl fun k _ => ?_
      rw [← Nat.mul_left_comm (v k.succ), Finset.prod_filter, Finset.prod_filter,
        Fin.prod_univ_succ (fun q : Fin (n + 1) => if q < k.succ then d q else 1)]
      simp [Fin.succ_pos]

/-! ### The mixed-radix bijection -/

private lemma finColOff_eq_colMajorOffset (n : ℕ) (d v : Fin n → ℕ) :
    finColOff n d v = colMajorOffset (List.ofFn d) (List.ofFn v) := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finColOff, List.ofFn_succ, colMajorOffset, ih]

private lemma forall₂_ofFn {n : ℕ} (v d : Fin n → ℕ) :
    List.Forall₂ (· < ·) (List.ofFn v) (List.ofFn d) ↔ ∀ p, v p < d p := by
  rw [List.forall₂_iff_get]
  simp only [List.length_ofFn, true_and, List.get_eq_getElem, List.getElem_ofFn]
  exact ⟨fun h p => h p.val p.isLt p.isLt, fun h i hi _ => h ⟨i, hi⟩⟩

/-- An in-bounds digit vector has an offset below the mixed-radix modulus. -/
theorem finColOff_lt (n : ℕ) (d v : Fin n → ℕ) (h : ∀ p, v p < d p) :
    finColOff n d v < ∏ p, d p := by
  rw [finColOff_eq_colMajorOffset, ← List.prod_ofFn]
  exact colMajorOffset_lt_prod _ _ ((forall₂_ofFn v d).mpr h)

/-- The offset determines the digit vector: two in-bounds digit vectors with the
same offset are equal. -/
theorem finColOff_inj (n : ℕ) (d v v' : Fin n → ℕ) (h : ∀ p, v p < d p)
    (h' : ∀ p, v' p < d p) (heq : finColOff n d v = finColOff n d v') : v = v' := by
  rw [finColOff_eq_colMajorOffset, finColOff_eq_colMajorOffset] at heq
  exact List.ofFn_inj.mp (by
    rw [← colMajorDecode_offset _ _ ((forall₂_ofFn v d).mpr h), heq,
      colMajorDecode_offset _ _ ((forall₂_ofFn v' d).mpr h')])

/-- Radix decode: the digit vector of `m` in the mixed-radix extents `d`, first
axis fastest. This is `logical_offsets`'s decode of `spatial_linear` over
`Pencil::local_shape_logical`. -/
def finColDecode : (n : ℕ) → (Fin n → ℕ) → ℕ → (Fin n → ℕ)
  | 0, _, _ => fun i => i.elim0
  | _ + 1, d, m => Fin.cons (m % d 0) (finColDecode _ (fun i => d i.succ) (m / d 0))

private lemma ofFn_finColDecode (n : ℕ) (d : Fin n → ℕ) (m : ℕ) :
    List.ofFn (finColDecode n d m) = colMajorDecode (List.ofFn d) m := by
  induction n generalizing m with
  | zero => rfl
  | succ n ih => simp [finColDecode, List.ofFn_succ, colMajorDecode, ih]

/-- Decoding a number below the modulus yields an in-bounds digit vector. -/
theorem finColDecode_lt (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (m : ℕ)
    (hm : m < ∏ p, d p) : ∀ p, finColDecode n d m p < d p :=
  have _ := hd
  (forall₂_ofFn _ d).mp <| ofFn_finColDecode n d m ▸
    colMajorDecode_inBounds (List.ofFn d) m (by rwa [List.prod_ofFn])

/-- Decoding and encoding a number below the modulus is the identity. -/
theorem finColOff_finColDecode (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (m : ℕ)
    (hm : m < ∏ p, d p) : finColOff n d (finColDecode n d m) = m := by
  let _ := hd
  rw [finColOff_eq_colMajorOffset, ofFn_finColDecode]
  exact colMajorOffset_decode (List.ofFn d) m (by rwa [List.prod_ofFn])

/-- Every number below the mixed-radix modulus is the offset of an in-bounds digit
vector. -/
theorem finColOff_exists (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (m : ℕ)
    (hm : m < ∏ p, d p) : ∃ v, (∀ p, v p < d p) ∧ finColOff n d v = m :=
  ⟨finColDecode n d m, finColDecode_lt n d hd m hm, finColOff_finColDecode n d hd m hm⟩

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

private lemma block_offset_lt {a L x e : ℕ} (hx : x < L) (ha : a < e) : a * L + x < L * e := by
  have := Nat.mul_le_mul_right L (Nat.succ_le_of_lt ha)
  rw [Nat.succ_mul, Nat.mul_comm e L] at this; omega

/-- The local transpose's destination offset stays inside the written range. -/
theorem localIndex_lt {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld) (extra linear : ℕ)
    (h : linear < Ld.localLen * extra) : localIndex Ls Ld extra linear < Ld.localLen * extra := by
  have hpos : 0 < Ld.localLen := Nat.pos_of_ne_zero fun h0 => by simp [h0] at h
  have hs : linear % Ls.localLen < Ls.localLen := hbox.localLen_eq ▸ Nat.mod_lt _ hpos
  exact block_offset_lt (localSpatial_lt Ls Ld hbox linear hs)
    (Nat.div_lt_of_lt_mul (hbox.localLen_eq ▸ h))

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
  have hs : Ls.logicalOff g < Ls.localLen := logicalOff_lt Ls g hg
  have hdec := decodeCoord_logicalOff Ls g hg
  have hlinlt : e * Ld.localLen + Ls.logicalOff g < Ld.localLen * extra :=
    block_offset_lt (hbox.localLen_eq ▸ hs) he
  have hdiv : (e * Ld.localLen + Ls.logicalOff g) / Ls.localLen = e := by
    rw [← hbox.localLen_eq, Nat.mul_comm e, Nat.mul_add_div (Nat.zero_le _ |>.trans_lt hs),
      Nat.div_eq_of_lt hs, Nat.add_zero]
  have hmod : (e * Ld.localLen + Ls.logicalOff g) % Ls.localLen = Ls.logicalOff g := by
    rw [← hbox.localLen_eq, Nat.mul_comm e, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hs]
  have hIdx (L : Layout N) (hlo : ∀ a, Ls.lo a = L.lo a) :
      localIndex Ls L extra (e * Ld.localLen + Ls.logicalOff g) = e * L.localLen + L.off g := by
    rw [localIndex_def, hdiv, localSpatial, hmod, Layout.off_eq_finColMajor_mem]
    congr 2; funext p; simp [hdec, Layout.memIdx, hlo]
  have hsymm : (localDstEquiv Ls Ld hbox extra).symm ⟨e * Ld.localLen + Ld.off g, hlt⟩ =
      ⟨e * Ld.localLen + Ls.logicalOff g, hlinlt⟩ := by
    rw [Equiv.symm_apply_eq]; exact Fin.ext (hIdx Ld hbox.1).symm
  rw [localTransposeAt, hsymm, hIdx Ls (fun _ => rfl)]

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
  have hlt := block_offset_lt (Layout.off_lt_localLen Ld g ((hbox.inBox_iff g).mp hg)) he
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

private lemma fuseStep_eq (acc : List FusedAxis) (ext ss ds : ℕ) :
    (ext ≤ 1 ∧ fuseStep acc ext ss ds = acc) ∨
    (1 < ext ∧ acc = [] ∧ fuseStep acc ext ss ds = [⟨ext, ss, ds⟩]) ∨
    (∃ p last, 1 < ext ∧ acc = p ++ [last] ∧
      ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext ∧
      fuseStep acc ext ss ds = p ++ [{ last with ext := last.ext * ext }]) ∨
    (∃ p last, 1 < ext ∧ acc = p ++ [last] ∧
      ¬(ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext) ∧
      fuseStep acc ext ss ds = acc ++ [⟨ext, ss, ds⟩]) := by
  unfold fuseStep
  by_cases hle : ext ≤ 1
  · exact Or.inl ⟨hle, by simp [hle]⟩
  · have hext : 1 < ext := by omega
    cases hrev : acc.reverse with
    | nil =>
      exact Or.inr (Or.inl ⟨hext, List.reverse_eq_nil_iff.mp hrev, by simp [hle]⟩)
    | cons last revInit =>
      have hacc : acc = revInit.reverse ++ [last] := by
        simpa [List.reverse_cons] using congrArg List.reverse hrev
      by_cases hm : ss = last.srcStride * last.ext ∧ ds = last.dstStride * last.ext
      · exact Or.inr (Or.inr (Or.inl ⟨revInit.reverse, last, hext, hacc, hm.1, hm.2,
          by simp [hle, hm.1, hm.2]⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨revInit.reverse, last, hext, hacc, hm,
          by simp [hle, hm]⟩))

/-- One `fuseStep` appends `(ext, ss, ds)` while preserving the exact list of
`(srcOffset, dstOffset)` pairs for any positive extent `ext > 0`. -/
theorem fusedOffsetPairs_fuseStep (acc : List FusedAxis) {ext ss ds : ℕ} (hext : 0 < ext) :
    fusedOffsetPairs (fuseStep acc ext ss ds) =
      (List.range ext).flatMap fun c =>
        (fusedOffsetPairs acc).map fun (sa, da) => (sa + c * ss, da + c * ds) := by
  have happEq (xs : List FusedAxis) :
      fusedOffsetPairs (xs ++ [⟨ext, ss, ds⟩]) =
        (List.range ext).flatMap fun c =>
          (fusedOffsetPairs xs).map fun (sa, da) => (sa + c * ss, da + c * ds) := by
    rw [fusedOffsetPairs_append, fusedOffsetPairs_singleton, List.flatMap_map]
    congr 1; funext c; dsimp; congr 1; funext ⟨sa, da⟩; ext <;> dsimp <;> omega
  rcases fuseStep_eq acc ext ss ds with
    ⟨hle, hstep⟩ | ⟨_, hacc, hstep⟩ | ⟨p, last, _, hacc, hss, hds, hstep⟩ | ⟨_, _, _, _, _, hstep⟩
  · obtain rfl : ext = 1 := by omega
    simp [hstep, List.range_one]
  · rw [hstep, hacc]; exact happEq []
  · rw [hstep, ← happEq acc, hacc, hss, hds, List.append_assoc,
      fusedOffsetPairs_append p, fusedOffsetPairs_append p,
      show [last] ++ [⟨ext, last.srcStride * last.ext, last.dstStride * last.ext⟩] =
        [⟨last.ext, last.srcStride, last.dstStride⟩,
          ⟨ext, last.srcStride * last.ext, last.dstStride * last.ext⟩] from rfl,
      fusedOffsetPairs_coalesce]
  · rw [hstep, happEq]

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

private lemma flatMap_const_getElem {α β : Type} (xs : List α) (e : ℕ) (g : α → List β)
    (hg : ∀ p, (g p).length = e) {i j : ℕ} (hi : i < xs.length) (hj : j < e) :
    ∃ hlt : j + e * i < (xs.flatMap g).length,
      (xs.flatMap g)[j + e * i]'hlt = (g (xs[i]'hi))[j]'(by rw [hg]; exact hj) := by
  induction xs generalizing i with
  | nil => cases hi
  | cons x xs ih =>
    cases i with
    | zero =>
      simp only [List.flatMap_cons, Nat.mul_zero, Nat.add_zero]
      refine ⟨by rw [List.length_append, hg]; omega, ?_⟩
      rw [List.getElem_append_left (by rw [hg]; exact hj)]; rfl
    | succ i =>
      obtain ⟨hlt', hget⟩ := ih (Nat.lt_of_succ_lt_succ hi)
      have hidx : j + e * (i + 1) = e + (j + e * i) := by rw [Nat.mul_succ]; omega
      simp only [List.flatMap_cons, hidx]
      refine ⟨by rw [List.length_append, hg]; omega, ?_⟩
      rw [List.getElem_append_right (by rw [hg]; omega)]
      simpa [hg] using hget

private lemma rawOffsetPairs_getElem :
    ∀ (xs : List (ℕ × ℕ × ℕ)) (cs : List ℕ),
      List.Forall₂ (· < ·) cs (xs.map (·.1)) →
      ∃ hlt : colMajorOffset (xs.map (·.1)) cs < (rawOffsetPairs xs).length,
        (rawOffsetPairs xs)[colMajorOffset (xs.map (·.1)) cs]'hlt =
          ((List.zipWith (fun c t => c * t.2.1) cs xs).sum,
           (List.zipWith (fun c t => c * t.2.2) cs xs).sum)
  | [], [], _ => ⟨by simp [rawOffsetPairs, colMajorOffset], rfl⟩
  | (e, ss, ds) :: rest, c :: cs, h => by
    obtain ⟨hc, hcs⟩ := List.forall₂_cons.mp h
    obtain ⟨hlt', hget⟩ := rawOffsetPairs_getElem rest cs hcs
    change c < e at hc
    obtain ⟨hlt, hflat⟩ := flatMap_const_getElem (rawOffsetPairs rest) e
      (fun (s, d) => (List.range e).map fun ci => (s + ci * ss, d + ci * ds))
      (fun ⟨_, _⟩ => by simp) hlt' hc
    refine ⟨by simpa only [rawOffsetPairs, List.map_cons, colMajorOffset] using hlt, ?_⟩
    show (List.flatMap _ (rawOffsetPairs rest))[c + e * colMajorOffset (rest.map (·.1)) cs]'hlt =
      (c * ss + (List.zipWith (fun c t => c * t.2.1) cs rest).sum,
       c * ds + (List.zipWith (fun c t => c * t.2.2) cs rest).sum)
    rw [hflat, hget]; simp [Nat.add_comm]

private lemma sum_zipWith_ofFn {n : ℕ} {α β : Type} (f : α → β → ℕ) (u : Fin n → α) (v : Fin n → β) :
    (List.zipWith f (List.ofFn u) (List.ofFn v)).sum = ∑ p, f (u p) (v p) := by
  induction n with
  | zero => simp
  | succ n ih => simp [List.ofFn_succ, Fin.sum_univ_succ, ih]

/-- For every in-box coordinate `g`, the `(Ld.off g)`-th entry of
`fusedOffsetPairs (fuseAxes Ls Ld)` is `(Ls.off g, Ld.off g)`. -/
theorem fuseAxes_offsetPairs_getElem {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (g : Fin N → ℕ) (hg : Ls.inBox g) :
    ∃ hlt : Ld.off g < (fusedOffsetPairs (fuseAxes Ls Ld)).length,
      (fusedOffsetPairs (fuseAxes Ls Ld))[Ld.off g]'hlt = (Ls.off g, Ld.off g) := by
  have hgD : Ld.inBox g := (hbox.inBox_iff g).mp hg
  have hpos : 0 < Ls.localLen := by
    rw [hbox.localLen_eq]; exact (Nat.zero_le _).trans_lt (Layout.off_lt_localLen Ld g hgD)
  rw [fuseAxes_offsetPairs_eq Ls Ld hpos]
  have hmap : (rawAxisTriples Ls Ld).map (·.1) = List.ofFn Ld.memExt := by
    unfold Layout.memExt; simp [rawAxisTriples, Function.comp_def, hbox.ext_eq]
  have hb : List.Forall₂ (· < ·) (List.ofFn (Ld.memIdx g)) ((rawAxisTriples Ls Ld).map (·.1)) := by
    rw [hmap, forall₂_ofFn]
    intro p; have := hgD (Ld.perm p); simp only [Layout.memIdx, Layout.memExt, Layout.ext]; omega
  obtain ⟨hlt, hget⟩ := rawOffsetPairs_getElem (rawAxisTriples Ls Ld) (List.ofFn (Ld.memIdx g)) hb
  have hidx : colMajorOffset ((rawAxisTriples Ls Ld).map (·.1)) (List.ofFn (Ld.memIdx g)) =
      Ld.off g := by
    rw [hmap, ← finColOff_eq_colMajorOffset, finColOff_eq_finColMajor, ← Layout.off_eq_finColMajor_mem]
  have hzip (L : Layout N) (f : ℕ × ℕ × ℕ → ℕ)
      (hf : ∀ p, f (Ls.ext (Ld.perm p), Ls.stride (Ld.perm p), Ld.stride (Ld.perm p)) =
        L.stride (Ld.perm p)) (hlo : ∀ a, Ld.lo a = L.lo a) :
      (List.zipWith (fun c t => c * f t) (List.ofFn (Ld.memIdx g)) (rawAxisTriples Ls Ld)).sum =
        L.off g := by
    rw [rawAxisTriples, sum_zipWith_ofFn]
    unfold Layout.off
    rw [← Equiv.sum_comp Ld.perm (fun a => (g a - L.lo a) * L.stride a)]
    exact Finset.sum_congr rfl fun p _ => by simp [Layout.memIdx, hf, hlo]
  refine ⟨hidx ▸ hlt, ?_⟩
  have hget' : (rawOffsetPairs (rawAxisTriples Ls Ld))[Ld.off g]'(hidx ▸ hlt) =
      ((List.zipWith (fun c t => c * t.2.1) (List.ofFn (Ld.memIdx g)) (rawAxisTriples Ls Ld)).sum,
       (List.zipWith (fun c t => c * t.2.2) (List.ofFn (Ld.memIdx g)) (rawAxisTriples Ls Ld)).sum) := by
    simpa [hidx] using hget
  simpa [hzip Ls (·.2.1) (fun _ => rfl) (fun a => (hbox.1 a).symm),
    hzip Ld (·.2.2) (fun _ => rfl) (fun _ => rfl)] using hget'

theorem fuseStep_ext_gt_one {acc : List FusedAxis} {ext ss ds : ℕ}
    (hacc : ∀ a ∈ acc, 1 < a.ext) :
    ∀ a ∈ fuseStep acc ext ss ds, 1 < a.ext := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨hext, _, h⟩ | ⟨p, last, hext, haccEq, _, _, h⟩ | ⟨_, _, hext, _, _, h⟩ <;> rw [h]
  · exact hacc
  · intro a ha; obtain rfl := List.mem_singleton.mp ha; exact hext
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a (haccEq ▸ List.mem_append_left _ ha)
    · obtain rfl := List.mem_singleton.mp ha
      exact lt_of_lt_of_le (hacc last (by simp [haccEq])) (Nat.le_mul_of_pos_right _ (by omega))
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a ha
    · obtain rfl := List.mem_singleton.mp ha; exact hext

theorem fuseStep_prod (acc : List FusedAxis) {ext ss ds : ℕ} (hext : 0 < ext) :
    ((fuseStep acc ext ss ds).map (·.ext)).prod = (acc.map (·.ext)).prod * ext := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨hle, h⟩ | ⟨_, hacc, h⟩ | ⟨_, _, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ <;> rw [h]
  · obtain rfl : ext = 1 := by omega
    simp
  · simp [hacc]
  · simp [hacc, List.map_append, List.prod_append, Nat.mul_assoc]
  · simp [List.map_append, List.prod_append]

theorem fuseStep_length_le (acc : List FusedAxis) (ext ss ds : ℕ) :
    (fuseStep acc ext ss ds).length ≤ acc.length + 1 := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ <;> rw [h]
  · omega
  · simp
  · simp [hacc]
  · simp

theorem fuseStep_preserves_head_strides {acc : List FusedAxis} (hne : acc ≠ [])
    (ext ss ds : ℕ) :
    ∃ hne' : fuseStep acc ext ss ds ≠ [],
      ((fuseStep acc ext ss ds).head hne').srcStride = (acc.head hne).srcStride ∧
      ((fuseStep acc ext ss ds).head hne').dstStride = (acc.head hne).dstStride := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, hacc, _⟩ | ⟨p, last, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
  · rw [h]; exact ⟨hne, rfl, rfl⟩
  · exact absurd hacc hne
  · rw [h]; cases p <;> subst hacc <;> exact ⟨by simp, rfl, rfl⟩
  · rw [h]; cases acc with
    | nil => exact absurd rfl hne
    | cons _ _ => exact ⟨by simp, rfl, rfl⟩

theorem fuseStep_preserves_srcStride_mem {acc : List FusedAxis} {s : ℕ}
    (hmem : ∃ a ∈ acc, a.srcStride = s) (ext ss ds : ℕ) :
    ∃ a ∈ fuseStep acc ext ss ds, a.srcStride = s := by
  rcases hmem with ⟨a, ha, hs⟩
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, hacc, _⟩ | ⟨p, last, _, hacc, _, _, h⟩ | ⟨_, _, _, _, _, h⟩
  · rw [h]; exact ⟨a, ha, hs⟩
  · simp [hacc] at ha
  · rw [h]
    rcases List.mem_append.mp (hacc ▸ ha) with ha' | ha'
    · exact ⟨a, List.mem_append_left _ ha', hs⟩
    · obtain rfl := List.mem_singleton.mp ha'
      exact ⟨{ a with ext := a.ext * ext }, by simp, hs⟩
  · rw [h]; exact ⟨a, List.mem_append_left _ ha, hs⟩

theorem fuseStep_inserts_srcStride_one {acc : List FusedAxis}
    (hgt : ∀ a ∈ acc, 1 < a.ext) (hpos : ∀ a ∈ acc, 0 < a.srcStride)
    {ext ds : ℕ} (hext : 1 < ext) :
    ∃ a ∈ fuseStep acc ext 1 ds, a.srcStride = 1 := by
  rcases fuseStep_eq acc ext 1 ds with
    ⟨hle, _⟩ | ⟨_, _, h⟩ | ⟨_, last, _, hacc, h1, _, _⟩ | ⟨_, _, _, _, _, h⟩
  · omega
  · exact ⟨⟨ext, 1, ds⟩, by simp [h], rfl⟩
  · have := Nat.mul_le_mul (hpos last (by simp [hacc])) (hgt last (by simp [hacc])); omega
  · exact ⟨⟨ext, 1, ds⟩, by simp [h], rfl⟩

private lemma fuseStep_srcStride_pos {acc : List FusedAxis} {ext ss ds : ℕ}
    (hacc : ∀ a ∈ acc, 0 < a.srcStride) (hss : 0 < ss) :
    ∀ a ∈ fuseStep acc ext ss ds, 0 < a.srcStride := by
  rcases fuseStep_eq acc ext ss ds with
    ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, last, _, haccEq, _, _, h⟩ | ⟨_, _, _, _, _, h⟩ <;> rw [h]
  · exact hacc
  · intro a ha; obtain rfl := List.mem_singleton.mp ha; exact hss
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a (haccEq ▸ List.mem_append_left _ ha)
    · obtain rfl := List.mem_singleton.mp ha; exact hacc last (by simp [haccEq])
  · intro a ha; rcases List.mem_append.mp ha with ha | ha
    · exact hacc a ha
    · obtain rfl := List.mem_singleton.mp ha; exact hss

private lemma fuseStep_foldl_empty (xs : List (ℕ × ℕ × ℕ)) (hxs : ∀ t ∈ xs, t.1 ≤ 1) :
    xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = [] := by
  induction xs with
  | nil => rfl
  | cons t xs ih =>
    simp only [List.foldl_cons, fuseStep, hxs t (List.mem_cons_self ..), ↓reduceIte]
    exact ih (fun u hu => hxs u (List.mem_cons_of_mem _ hu))

private lemma fuseStep_foldl_ext_gt_one (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis)
    (hacc : ∀ a ∈ acc, 1 < a.ext) :
    ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 1 < a.ext := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons t xs ih => exact ih _ (fuseStep_ext_gt_one hacc)

private lemma fuseStep_foldl_srcStride_pos (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis)
    (hacc : ∀ a ∈ acc, 0 < a.srcStride) (hxs : ∀ t ∈ xs, 0 < t.2.1) :
    ∀ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, 0 < a.srcStride := by
  induction xs generalizing acc with
  | nil => exact hacc
  | cons t xs ih =>
    exact ih _ (fuseStep_srcStride_pos hacc (hxs t (List.mem_cons_self ..)))
      (fun u hu => hxs u (List.mem_cons_of_mem _ hu))

/-- Every fused axis has extent strictly greater than `1`. -/
theorem fuseAxes_ext_gt_one {N : ℕ} (Ls Ld : Layout N) :
    ∀ a ∈ fuseAxes Ls Ld, 1 < a.ext :=
  fuseStep_foldl_ext_gt_one _ [] (by simp)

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
    intro t ht; simp only [rawAxisTriples, List.mem_ofFn] at ht; rcases ht with ⟨p, rfl⟩; exact hext _)]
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
  exact fuseStep_foldl_srcStride_pos _ [] (by simp) (by
    intro t ht; simp only [rawAxisTriples, List.mem_ofFn] at ht; rcases ht with ⟨p, rfl⟩; exact hstridePos _)

private lemma first_nonunit_axis {N : ℕ} (L Ls Ld : Layout N) (hext : ∀ a, 0 < L.ext a)
    (hne : fuseAxes Ls Ld ≠ []) (hL : ∀ a, Ls.ext a = L.ext a) :
    ∃ p0 : Fin N, 1 < L.ext (L.perm p0) ∧ (∀ q < p0, L.ext (L.perm q) = 1) ∧
      L.stride (L.perm p0) = 1 := by
  have hex : ∃ p : Fin N, 1 < L.ext (L.perm p) := by
    by_contra hall; push Not at hall
    exact hne (fuseStep_foldl_empty (rawAxisTriples Ls Ld) fun t ht => by
      obtain ⟨p, rfl⟩ := List.mem_ofFn.mp ht
      simpa [hL] using hall (L.perm.symm (Ld.perm p)))
  let p0 : Fin N := Fin.find (p := fun p : Fin N => 1 < L.ext (L.perm p)) hex
  have hmin : ∀ q < p0, L.ext (L.perm q) = 1 := fun q hq => by
    have := Fin.find_min hex hq; have := hext (L.perm q); omega
  refine ⟨p0, Fin.find_spec hex, hmin, ?_⟩
  rw [Layout.stride_perm]
  exact Finset.prod_eq_one fun q hq => hmin q (Finset.mem_filter.mp hq).2

private lemma fuseAxes_split_at {N : ℕ} (Ls Ld : Layout N) (p : Fin N) :
    fuseAxes Ls Ld = ((rawAxisTriples Ls Ld).drop (p.val + 1)).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2)
      (fuseStep (((rawAxisTriples Ls Ld).take p.val).foldl
        (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [])
        (Ls.ext (Ld.perm p)) (Ls.stride (Ld.perm p)) (Ld.stride (Ld.perm p))) := by
  unfold fuseAxes
  conv_lhs => rw [← List.take_append_drop p.val (rawAxisTriples Ls Ld), List.foldl_append]
  rw [List.drop_eq_getElem_cons (by simp [rawAxisTriples]), List.foldl_cons]
  simp [rawAxisTriples]

/-- If the fused plan is non-empty, its leading axis (`index 0`) has
`dstStride = 1`. -/
theorem fuseAxes_head_dstStride_one {N : ℕ} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ((fuseAxes Ls Ld).head hne).dstStride = 1 := by
  have hextD : ∀ a, 0 < Ld.ext a := fun a => hbox.ext_eq a ▸ Layout.ext_pos Ls hpos a
  obtain ⟨p0, hp0_gt, hp0_min, hd1⟩ := first_nonunit_axis Ld Ls Ld hextD hne hbox.ext_eq
  have hlen : (rawAxisTriples Ls Ld).length = N := by simp [rawAxisTriples]
  have htake : ((rawAxisTriples Ls Ld).take p0.val).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [] = [] :=
    fuseStep_foldl_empty _ fun t ht => by
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ht
      rw [List.length_take] at hi; rw [List.getElem_take]
      have hiN : i < N := lt_of_lt_of_le (lt_of_lt_of_le hi (min_le_left _ _)) (le_of_lt p0.isLt)
      have hip : (⟨i, hiN⟩ : Fin N) < p0 := Fin.lt_def.mpr (lt_of_lt_of_le hi (min_le_left _ _))
      simpa [rawAxisTriples, hbox.ext_eq] using le_of_eq (hp0_min ⟨i, hiN⟩ hip)
  have hEq : fuseAxes Ls Ld = ((rawAxisTriples Ls Ld).drop (p0.val + 1)).foldl
      (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) [⟨Ls.ext (Ld.perm p0), Ls.stride (Ld.perm p0), 1⟩] := by
    rw [fuseAxes_split_at Ls Ld p0, htake]
    simp [fuseStep, show ¬ Ls.ext (Ld.perm p0) ≤ 1 by rw [hbox.ext_eq]; omega, hd1]
  have hFold : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis) (h0 : acc ≠ []),
      ∃ hne' : xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc ≠ [],
        ((xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc).head hne').dstStride =
          (acc.head h0).dstStride := by
    intro xs; induction xs with
    | nil => intro acc h0; exact ⟨h0, rfl⟩
    | cons t xs ih =>
      intro acc h0
      obtain ⟨h1, -, hd⟩ := fuseStep_preserves_head_strides h0 t.1 t.2.1 t.2.2
      obtain ⟨h2, hd'⟩ := ih _ h1
      exact ⟨h2, hd'.trans hd⟩
  obtain ⟨_, hhead⟩ := hFold ((rawAxisTriples Ls Ld).drop (p0.val + 1)) _ (List.cons_ne_nil _ _)
  simpa [hEq] using hhead

/-- Whenever the fused plan is non-empty, some fused axis has `srcStride = 1`.
This formally justifies `LocalTransposePlan`'s `unreachable!` on
`src_unit_axis = None` for every valid non-empty dense layout. -/
theorem fuseAxes_exists_srcStride_one {N : ℕ} (Ls Ld : Layout N)
    (hpos : 0 < Ls.localLen) (hne : fuseAxes Ls Ld ≠ []) :
    ∃ a ∈ fuseAxes Ls Ld, a.srcStride = 1 := by
  have hext : ∀ a, 0 < Ls.ext a := Layout.ext_pos Ls hpos
  have hsPos : ∀ a, 0 < Ls.stride a := fun a =>
    Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr fun q _ => (hext (Ls.perm q)).ne')
  obtain ⟨q0, hq0_gt, -, hs1⟩ := first_nonunit_axis Ls Ls Ld hext hne (fun _ => rfl)
  let pT : Fin N := Ld.perm.symm (Ls.perm q0)
  have hpT : Ld.perm pT = Ls.perm q0 := Equiv.apply_symm_apply _ _
  have hFold : ∀ (xs : List (ℕ × ℕ × ℕ)) (acc : List FusedAxis),
      (∃ a ∈ acc, a.srcStride = 1) →
      ∃ a ∈ xs.foldl (fun acc t => fuseStep acc t.1 t.2.1 t.2.2) acc, a.srcStride = 1 := by
    intro xs; induction xs with
    | nil => intro _ h; exact h
    | cons _ xs ih => intro _ h; exact ih _ (fuseStep_preserves_srcStride_mem h _ _ _)
  rw [fuseAxes_split_at Ls Ld pT, hpT, hs1]
  exact hFold _ _ (fuseStep_inserts_srcStride_one
    (fuseStep_foldl_ext_gt_one _ [] (by simp))
    (fuseStep_foldl_srcStride_pos _ [] (by simp) fun t ht => by
      obtain ⟨p, rfl⟩ := List.mem_ofFn.mp (List.mem_of_mem_take ht); exact hsPos _)
    hq0_gt)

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
