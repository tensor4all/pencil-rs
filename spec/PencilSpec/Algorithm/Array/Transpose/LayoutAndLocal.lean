import Mathlib.Algebra.BigOperators.Fin
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Spec.Array.Transpose

/-! Value-level transpose correctness: layout arithmetic and the local transpose. Formalizes,
independently of the Rust implementation, the memory arithmetic that `crates/pencil-array`
uses for a transpose, and proves that a local transpose (an axis permutation inside one rank)
moves every value to the right storage offset and writes every destination slot exactly once. -/
namespace PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal

open PencilSpec.Algorithm.Array.ArrayLayout

open Finset

/-! ## Column-major flat offsets over `Fin N` -/

/-- Radix decode of a mixed-radix number, first axis fastest. -/
def finColOff : (n : ℕ) → (Fin n → ℕ) → (Fin n → ℕ) → ℕ
  | 0, _, _ => 0
  | _ + 1, d, v => v 0 + d 0 * finColOff _ (fun i => d i.succ) (fun i => v i.succ)

/-- Flat offset of `v` in the column-major extents `d`, first axis fastest. -/
def finColMajor {N : ℕ} (d v : Fin N → ℕ) : ℕ :=
  ∑ p, v p * ∏ q ∈ Finset.univ.filter (fun q => q < p), d q

/-- `finColOff` is the closed form `finColMajor`: the stride of position `p` is the product of the
extents before it. -/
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

lemma finColOff_eq_colMajorOffset (n : ℕ) (d v : Fin n → ℕ) :
    finColOff n d v = colMajorOffset (List.ofFn d) (List.ofFn v) := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finColOff, List.ofFn_succ, colMajorOffset, ih]

lemma forall₂_ofFn {n : ℕ} (v d : Fin n → ℕ) :
    List.Forall₂ (· < ·) (List.ofFn v) (List.ofFn d) ↔ ∀ p, v p < d p := by
  rw [List.forall₂_iff_get]
  simp only [List.length_ofFn, true_and, List.get_eq_getElem, List.getElem_ofFn]
  exact ⟨fun h p => h p.val p.isLt p.isLt, fun h i hi _ => h ⟨i, hi⟩⟩

/-- An in-bounds digit vector has an offset below the mixed-radix modulus. -/
theorem finColOff_lt (n : ℕ) (d v : Fin n → ℕ) (h : ∀ p, v p < d p) :
    finColOff n d v < ∏ p, d p := by
  rw [finColOff_eq_colMajorOffset, ← List.prod_ofFn]
  exact colMajorOffset_lt_prod _ _ ((forall₂_ofFn v d).mpr h)

/-- The offset determines the digit vector: two in-bounds digit vectors with the same offset are
equal. -/
theorem finColOff_inj (n : ℕ) (d v v' : Fin n → ℕ) (h : ∀ p, v p < d p)
    (h' : ∀ p, v' p < d p) (heq : finColOff n d v = finColOff n d v') : v = v' := by
  rw [finColOff_eq_colMajorOffset, finColOff_eq_colMajorOffset] at heq
  exact List.ofFn_inj.mp (by
    rw [← colMajorDecode_offset _ _ ((forall₂_ofFn v d).mpr h), heq,
      colMajorDecode_offset _ _ ((forall₂_ofFn v' d).mpr h')])

/-- Radix decode: the digit vector of `m` in the mixed-radix extents `d`, first axis fastest. -/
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

/-- Every number below the mixed-radix modulus is the offset of an in-bounds digit vector. -/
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

/-- A local spatial layout: the box `[lo, hi)` of one rank and the permutation `perm` with `perm
p` the logical axis stored at memory position `p`. -/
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

/-- The memory stride of a logical axis: the product of the memory extents of the memory positions
before it. -/
def stride (L : Layout N) (a : Fin N) : ℕ :=
  ∏ q ∈ Finset.univ.filter (fun q => q < L.perm.symm a), L.ext (L.perm q)

/-- Storage offset of `g` inside one extra block, that is `column_major_offset(local_shape_memory,
permutation.permute(local_indices))`. -/
def off (L : Layout N) (g : Fin N → ℕ) : ℕ := ∑ a, (g a - L.lo a) * L.stride a

/-- `g` lies inside the box. -/
def inBox (L : Layout N) (g : Fin N → ℕ) : Prop := ∀ a, L.lo a ≤ g a ∧ g a < L.hi a

/-- The logical column-major offset of `g` inside the box, axis `0` fastest, that is where
`logical_offsets` finds the spatial coordinate of a linear index. -/
def logicalOff (L : Layout N) (g : Fin N → ℕ) : ℕ :=
  finColMajor L.ext (fun a => g a - L.lo a)

/-- The stride of the axis at memory position `p` is the product of the memory extents before `p`. -/
theorem stride_perm (L : Layout N) (p : Fin N) :
    L.stride (L.perm p) = ∏ q ∈ Finset.univ.filter (fun q => q < p), L.memExt q := by
  unfold stride memExt
  rw [Equiv.symm_apply_apply]

/-- The local length does not depend on the axis permutation: it is the product of the box extents
in memory order as well. -/
theorem localLen_eq_memProd (L : Layout N) : L.localLen = ∏ p, L.memExt p := by
  unfold localLen memExt
  rw [← Equiv.prod_comp L.perm (fun a => L.ext a)]

/-- The storage offset is the memory-order column-major offset of the local indices, which is
`region_walk`'s `start` term. -/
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

/-- An in-box coordinate is within the extents in memory order. -/
theorem memIdx_lt_memExt (L : Layout N) {g : Fin N → ℕ} (hg : L.inBox g) (p : Fin N) :
    L.memIdx g p < L.memExt p := by
  have := hg (L.perm p)
  simp only [memIdx, memExt, Layout.ext]
  omega

/-- The offset of an in-box coordinate lies inside its storage block. -/
theorem off_lt_localLen (L : Layout N) (g : Fin N → ℕ) (hg : L.inBox g) :
    L.off g < L.localLen := by
  rw [off_eq_finColMajor_mem, localLen_eq_memProd]
  exact finColMajor_lt _ _ (L.memIdx_lt_memExt hg)

/-- The offset is injective on the box: two in-box coordinates with equal offsets are equal, so no
two coordinates share a storage slot. -/
theorem off_injOn (L : Layout N) : Set.InjOn L.off {g | L.inBox g} := by
  intro g hg g' hg' heq
  have hmem : L.memIdx g = L.memIdx g' := by
    rw [off_eq_finColMajor_mem, off_eq_finColMajor_mem,
      ← finColOff_eq_finColMajor, ← finColOff_eq_finColMajor] at heq
    exact finColOff_inj N L.memExt _ _ (L.memIdx_lt_memExt hg) (L.memIdx_lt_memExt hg') heq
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

/-- The in-box coordinates and the slots `0 ..< localLen` of one storage block correspond exactly:
the offset is a bijection. -/
theorem off_bijOn (L : Layout N) (hd : ∀ a, 0 < L.ext a) :
    Set.BijOn L.off {g | L.inBox g} (Set.Iio L.localLen) :=
  ⟨fun _ hg => off_lt_localLen L _ hg, off_injOn L, fun _ hm => off_exists L hd _ hm⟩

end Layout

/-! ## The local transpose -/

/-- Two layouts over the same box. -/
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

/-- The logical local coordinate that `logical_offsets` decodes from the spatial part of a linear
index: axis `0` fastest over the source's logical local shape. -/
def decodeCoord {N : ℕ} (L : Layout N) (s : ℕ) : Fin N → ℕ := finColDecode N L.ext s

/-- `LocalTransposePlan::logical_offsets`'s destination offset: the extra block of `Ld` plus the
memory offset of the decoded logical coordinate permuted by `Ld`. -/
def localIndex {N : ℕ} (Ls Ld : Layout N) (_extra linear : ℕ) : ℕ :=
  (linear / Ls.localLen) * Ld.localLen +
    finColMajor Ld.memExt (fun p => decodeCoord Ls (linear % Ls.localLen) (Ld.perm p))

/-- The spatial offset that `localIndex` places inside one extra block: the permuted memory offset
of the decoded logical coordinate. -/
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

/-- The local transpose's destination offset is injective on the written range, so every
destination slot is written exactly once. -/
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

/-- The local transpose's destination map is a bijection on the written range: every destination
slot of the block is written exactly once. -/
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

/-- Destination storage of `LocalTransposePlan::execute_views` inside the written range: the
unique iteration that writes a slot supplies the slot's value. -/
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

/-- Decoding the logical offset of an in-box coordinate returns its local indices, which is what
`logical_offsets` relies on when it permutes them. -/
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

/-- **The local transpose preserves values and writes every destination slot once.** For every
in-box coordinate `g` and every trailing index `e`, the destination slot `e * localLen + off
dstL g` of `LocalTransposePlan::execute_views` holds the source value at `e * localLen + off
srcL g`; `localIndex_bijective` gives the exactly-once half. -/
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

/-! ## Refinement to `PencilSpec.Spec.Array.Transpose` -/

/-- `localTransposeAt` refines the first-principles `LocalTransposePreservesValues` contract on
all valid in-box `(g, e)` points. -/
theorem localTranspose_refines_spec {N : ℕ} {α : Type} (Ls Ld : Layout N) (hbox : SameBox Ls Ld)
    (extra : ℕ) (src : ℕ → α) (fallback : α) :
    PencilSpec.Spec.Array.Transpose.LocalTransposePreservesValues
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

end PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
