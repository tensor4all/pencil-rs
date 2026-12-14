import PencilSpec.Algorithm.TransposeDistributed
import Mathlib.Data.Finset.Sort
import Mathlib.Logic.Equiv.Sum
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Logic.Equiv.Basic
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import PencilSpec.Algorithm.ArrayLayout
import PencilSpec.Algorithm.Transpose
import PencilSpec.Spec.Remap

/-!
# Spatial remap arithmetic: the affine map and `partition_owner`

Formalizes, independently of the Rust implementation,
`crates/pencil-array/src/spatial_remap.rs`.

Direction is destination to source: `affineAxis` sends a destination axis index to
the source axis index it reads, which is what `affine_coordinate` computes and what
`build_owner_routes` then hands to `owner_rank`.

## The affine map

- `affineAxis` is `affine_coordinate`'s body in `ℤ`: `(sign * d + offset) % extent`
  with `%` the Euclidean `Int.emod`, which is Rust's `rem_euclid` for a positive
  modulus. Rust keeps `offsets : [i128; N]` raw in the shared descriptor and reduces
  them only here, which `affineAxis_residue_reduce` licenses: adding the reduced
  offset and adding the raw offset agree modulo the extent, so no route changes if a
  plan normalizes once.
- `affineAxis_bounds` is the `i128` intermediate bound: for `0 ≤ d < extent` and
  `sign = ±1`, `sign * d + offset % extent` lies in
  `[-(extent - 1), 2 * (extent - 1)]`. It depends on the offset only through its
  residue, so `affineAxis_i128_bounds` keeps the whole sum inside `i128` as soon as the
  extent fits `u64`, and Rust's `checked_add` cannot overflow for any `i128` offset.
- `affineAxisEquiv` is the per-axis bijection, `affineAxisInv` its inverse, and
  `affineCoordEquiv` the product over the axes. `affineCoordSetEquiv` restates
  the same bijection over `{g : Fin N → ℕ // ∀ a, g a < extent a}`, the domain
  used by the pencil ownership model.

## `partitionOwner`

`partitionOwner` models `partition_owner`'s `while low < high` binary search on the
floor-rule boundaries `partStart` / `partEnd` of `PencilSpec.ArrayLayout`, which are
reused rather than redefined. `partitionOwnerAux_window` is the termination measure
(each recursive branch strictly shrinks the window `high - low`). `partitionOwner_spec`
proves every `some` it returns is the rank whose `partition_range` contains the index,
and `partitionOwner_eq_some_iff` proves the converse by interval adjacency
(`partEnd_eq_partStart_succ`), so the loop cannot return an unrelated rank.
`partitionOwner_isSome` derives non-failure from `partition_unique_owner`.
`partitionOwner_none_of_extent_zero`, `partitionOwner_none_of_index_ge`, and
`partitionOwner_none_of_parts_zero` are the `Err` half of the Rust guard for the same
three conditions.

This module knows nothing about any Rust crate, MPI, or FFT backend.
-/

namespace PencilSpec.Algorithm.SpatialRemap

open PencilSpec.Algorithm.ArrayLayout PencilSpec.Algorithm.Transpose PencilSpec.Algorithm.TransposeBuffer PencilSpec.Algorithm.TransposeDistributed

/-! ## The affine map on one axis -/

/-- Destination-to-source map on one axis, `source[a] = (sign * d + offset) mod
extent`. This is `affine_coordinate`'s `translated.rem_euclid(extent)` on the `i128`
sum, after applying `affineAxis_residue_reduce` to the Rust two-step formula. -/
def affineAxis (d extent : ℕ) (sign offset : ℤ) : ℕ := ((sign * d + offset) % extent).toNat

/-- The inverse of `affineAxis` on one axis: the destination index that reads source
index `s`. With `sign * sign = 1` it is a genuine inverse. -/
def affineAxisInv (s extent : ℕ) (sign offset : ℤ) : ℕ := ((sign * ((s : ℤ) - offset)) % extent).toNat

/-- Multiplying by a sign of square `1` twice is the identity. -/
theorem sign_mul_self (sign y : ℤ) (hs : sign * sign = 1) : sign * (sign * y) = y := by
  rw [← Int.mul_assoc, hs, Int.one_mul]

/-- Multiplying on the left by `sign` commutes with taking the residue. -/
theorem sign_mul_emod (a b : ℤ) (n : ℕ) : a * (b % n) % n = a * b % n := by
  rw [Int.mul_emod a (b % n) n, Int.mul_emod a b n, Int.emod_emod]

/-- **Two-stage normalization.** Adding the offset after reducing it and adding the
raw offset agree modulo the extent. Rust compares the raw `i128` offsets collectively
and reduces them only in `affine_coordinate`, so a plan may reduce once without
changing any route. -/
theorem affineAxis_residue_reduce (d extent : ℕ) (sign offset : ℤ) :
    (sign * (d : ℤ) + offset % (extent : ℤ)) % (extent : ℤ) =
      (sign * (d : ℤ) + offset) % (extent : ℤ) := by
  rw [Int.add_comm (sign * (d : ℤ)), Int.add_comm (sign * (d : ℤ)), Int.emod_add_emod]

/-- The `toNat` of an `emod` by a positive extent is the residue itself. -/
theorem affineAxis_value (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    ((affineAxis d extent sign offset : ℕ) : ℤ) = (sign * (d : ℤ) + offset) % (extent : ℤ) :=
  Int.toNat_of_nonneg (Int.emod_nonneg _ (by exact_mod_cast Nat.ne_of_gt he))

/-- The same for the inverse map; no bound on `s` is needed. -/
theorem affineAxisInv_value (s extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    ((affineAxisInv s extent sign offset : ℕ) : ℤ) =
      (sign * ((s : ℤ) - offset)) % (extent : ℤ) :=
  Int.toNat_of_nonneg (Int.emod_nonneg _ (by exact_mod_cast Nat.ne_of_gt he))

/-- **The `i128` intermediate bound.** The sum `sign * d + offset % extent` depends on
the raw `i128` offset only through its residue, and lies in
`[-(extent - 1), 2 * (extent - 1)]`. -/
theorem affineAxis_bounds (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hd : d < extent) (hs : sign = 1 ∨ sign = -1) :
    -((extent : ℤ) - 1) ≤ sign * (d : ℤ) + offset % (extent : ℤ) ∧
      sign * (d : ℤ) + offset % (extent : ℤ) ≤ 2 * ((extent : ℤ) - 1) := by
  have heZ : (0 : ℤ) < extent := by exact_mod_cast he
  have hdZ : (d : ℤ) < extent := by exact_mod_cast hd
  have hmod1 : offset % (extent : ℤ) ≤ (extent : ℤ) - 1 := by
    have := Int.emod_lt_of_pos offset heZ
    omega
  have hmod0 : 0 ≤ offset % (extent : ℤ) := Int.emod_nonneg _ (by omega)
  rcases hs with rfl | rfl
  · rw [Int.one_mul]
    constructor <;> omega
  · rw [Int.neg_mul, Int.one_mul]
    constructor <;> omega

/-- **`checked_add` cannot overflow.** Once the extent fits `u64` (`extent ≤ 2^64 - 1`)
the sum is at most `2 * (2^64 - 2)`, so every value the Rust `checked_add` sees is
inside `[-2^127, 2^127 - 1]` for any `i128` offset. -/
theorem affineAxis_i128_bounds (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hd : d < extent) (hfit : (extent : ℤ) ≤ 2 ^ 64 - 1) (hs : sign = 1 ∨ sign = -1) :
    -(2 ^ 127 : ℤ) < sign * (d : ℤ) + offset % (extent : ℤ) ∧
      sign * (d : ℤ) + offset % (extent : ℤ) < 2 ^ 127 := by
  obtain ⟨hlo, hhi⟩ := affineAxis_bounds d extent sign offset he hd hs
  have hpos : (0 : ℤ) ≤ (extent : ℤ) - 1 := by omega
  constructor <;> linarith

/-- The axis index stays below the extent, so `usize::try_from` in
`affine_coordinate` is total. -/
theorem affineAxis_lt (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    affineAxis d extent sign offset < extent := by
  have heZ : (0 : ℤ) < extent := by exact_mod_cast he
  have hzero : (0 : ℤ) ≤ (sign * (d : ℤ) + offset) % (extent : ℤ) :=
    Int.emod_nonneg _ (by omega)
  have hlt : (sign * (d : ℤ) + offset) % (extent : ℤ) < (extent : ℤ) :=
    Int.emod_lt_of_pos _ heZ
  unfold affineAxis
  exact (Int.toNat_lt hzero).mpr hlt

/-- The inverse map stays below the extent as well. -/
theorem affineAxisInv_lt (s extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    affineAxisInv s extent sign offset < extent := by
  have heZ : (0 : ℤ) < extent := by exact_mod_cast he
  have hzero : (0 : ℤ) ≤ (sign * ((s : ℤ) - offset)) % (extent : ℤ) :=
    Int.emod_nonneg _ (by omega)
  have hlt : (sign * ((s : ℤ) - offset)) % (extent : ℤ) < (extent : ℤ) :=
    Int.emod_lt_of_pos _ heZ
  unfold affineAxisInv
  exact (Int.toNat_lt hzero).mpr hlt

/-- Undoing the offset and the sign after the forward residue returns the index. -/
theorem inv_cancel (sign o x : ℤ) (n : ℕ) (hs : sign * sign = 1) :
    (sign * ((sign * x + o) % n) - sign * o) % n = x % n := by
  rw [Int.sub_emod, sign_mul_emod, ← Int.sub_emod]
  have hcancel : sign * (sign * x + o) - sign * o = x := by
    rw [Int.mul_add, sign_mul_self sign x hs]
    ring
  rw [hcancel]

/-- Undoing the offset and the sign after the inverse residue returns the index. -/
theorem fwd_cancel (sign o x : ℤ) (n : ℕ) (hs : sign * sign = 1) :
    (sign * ((sign * (x - o)) % n) + o) % n = x % n := by
  rw [Int.add_emod, sign_mul_emod, ← Int.add_emod]
  have hcancel : sign * (sign * (x - o)) + o = (x - o) + o := by
    rw [sign_mul_self sign (x - o) hs]
  rw [hcancel, Int.sub_add_cancel]

/-- **The forward map followed by the inverse map returns the destination index.**
This is the bijection half of `affineAxis` inside the box. -/
theorem affineAxisInv_affineAxis (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hd : d < extent) (hs : sign * sign = 1) :
    affineAxisInv (affineAxis d extent sign offset) extent sign offset = d := by
  have key : ((affineAxisInv (affineAxis d extent sign offset) extent sign offset : ℕ) : ℤ) =
      (d : ℤ) := by
    rw [affineAxisInv_value _ _ _ _ he, affineAxis_value _ _ _ _ he]
    rw [show sign * ((sign * (d : ℤ) + offset) % (extent : ℤ) - offset) =
        sign * ((sign * (d : ℤ) + offset) % (extent : ℤ)) - sign * offset from by ring]
    rw [inv_cancel sign offset (d : ℤ) extent hs,
      Int.emod_eq_of_lt (Int.natCast_nonneg d) (by exact_mod_cast hd)]
  exact Int.ofNat_injective key

/-- The inverse map followed by the forward map returns the source index. -/
theorem affineAxis_affineAxisInv (s extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hs' : s < extent) (hs : sign * sign = 1) :
    affineAxis (affineAxisInv s extent sign offset) extent sign offset = s := by
  have key : ((affineAxis (affineAxisInv s extent sign offset) extent sign offset : ℕ) : ℤ) =
      (s : ℤ) := by
    rw [affineAxis_value _ _ _ _ he, affineAxisInv_value _ _ _ _ he,
      fwd_cancel sign offset (s : ℤ) extent hs,
      Int.emod_eq_of_lt (Int.natCast_nonneg s) (by exact_mod_cast hs')]
  exact Int.ofNat_injective key

/-- **The per-axis bijection.** Every bounded destination index has exactly one
source index, and the inverse map names it. -/
def affineAxisEquiv (extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hs : sign * sign = 1) : Fin extent ≃ Fin extent where
  toFun d := ⟨affineAxis d extent sign offset, affineAxis_lt d extent sign offset he⟩
  invFun s := ⟨affineAxisInv s extent sign offset, affineAxisInv_lt s extent sign offset he⟩
  left_inv d := Fin.ext (affineAxisInv_affineAxis d extent sign offset he d.isLt hs)
  right_inv s := Fin.ext (affineAxis_affineAxisInv s extent sign offset he s.isLt hs)

@[simp] theorem affineAxisEquiv_apply (extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hs : sign * sign = 1) (d : Fin extent) :
    (affineAxisEquiv extent sign offset he hs d).val = affineAxis d extent sign offset := rfl

/-! ## The product over the axes -/

/-- The bounded box `[0, extent a)` on every axis. Its elements are the constrained
coordinates, spelled with `Fin`, so an in-box claim cannot be stated about an
out-of-box index. -/
abbrev BoundedBox {N : ℕ} (extent : Fin N → ℕ) : Type := (a : Fin N) → Fin (extent a)

/-- The affine map on the whole box, axis by axis. This is `affine_coordinate`'s loop
over the `N` axes. -/
def affineCoordEquiv {N : ℕ} (extent : Fin N → ℕ) (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < extent a) (hs : ∀ a, sign a * sign a = 1) :
    BoundedBox extent ≃ BoundedBox extent :=
  Equiv.piCongrRight fun a => affineAxisEquiv (extent a) (sign a) (offset a) (he a) (hs a)

/-- The constrained `Fin N → ℕ` coordinates of the box, which is the shape
`PencilSpec.TransposeDistributed` uses for a global coordinate. -/
def boundedSet {N : ℕ} (extent : Fin N → ℕ) : Set (Fin N → ℕ) := {g | ∀ a, g a < extent a}

/-- Collapse the box to plain coordinate vectors. -/
def boxToFun {N : ℕ} {extent : Fin N → ℕ} (g : BoundedBox extent) : Fin N → ℕ :=
  fun a => (g a).val

theorem boxToFun_mem {N : ℕ} {extent : Fin N → ℕ} (g : BoundedBox extent) :
    boxToFun g ∈ boundedSet extent := fun a => (g a).isLt

/-- The constrained coordinate vectors and the box are the same data. -/
def boxSetEquiv {N : ℕ} (extent : Fin N → ℕ) :
    {g : Fin N → ℕ // g ∈ boundedSet extent} ≃ BoundedBox extent where
  toFun g a := ⟨g.1 a, g.2 a⟩
  invFun g := ⟨boxToFun g, boxToFun_mem g⟩
  left_inv _ := Subtype.ext rfl
  right_inv _ := funext fun _ => Fin.ext rfl

/-- The product affine map as a self-equivalence of the constrained coordinate set. -/
def affineCoordSetEquiv {N : ℕ} (extent : Fin N → ℕ) (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < extent a) (hs : ∀ a, sign a * sign a = 1) :
    {g : Fin N → ℕ // g ∈ boundedSet extent} ≃ {g : Fin N → ℕ // g ∈ boundedSet extent} :=
  (boxSetEquiv extent).trans
    ((affineCoordEquiv extent sign offset he hs).trans (boxSetEquiv extent).symm)

theorem affineCoordSetEquiv_apply {N : ℕ} (extent : Fin N → ℕ) (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < extent a) (hs : ∀ a, sign a * sign a = 1)
    (g : {g : Fin N → ℕ // g ∈ boundedSet extent}) (a : Fin N) :
    (affineCoordSetEquiv extent sign offset he hs g).val a =
      affineAxis (g.val a) (extent a) (sign a) (offset a) := rfl

/-! ## The binary-search owner -/

/-- The window `[low, high)` halved: `low + (high - low) / 2`, the probe
`partition_owner` takes. It always lies in `[low, high)`. -/
theorem mid_bounds {low high : ℕ} (h : low < high) :
    low ≤ low + (high - low) / 2 ∧ low + (high - low) / 2 < high := by
  constructor <;> omega

/-- `partition_owner`'s `while low < high` loop: probe the floor-rule range of the
middle rank, go left when the index is below it, go right when it is at or above its
end, and stop on the rank that owns it. The recursion is on the window `high - low`,
so it is the loop and terminates by the same measure. -/
def partitionOwnerAux (index extent parts : ℕ) : ℕ → ℕ → Option ℕ
  | low, high =>
    if h : low < high then
      if index < partStart extent parts (low + (high - low) / 2) then
        partitionOwnerAux index extent parts low (low + (high - low) / 2)
      else if index < partEnd extent parts (low + (high - low) / 2) then
        some (low + (high - low) / 2)
      else partitionOwnerAux index extent parts (low + (high - low) / 2 + 1) high
    else none
termination_by low high => high - low
decreasing_by
  · have := mid_bounds (low := low) (high := high) h; omega
  · have := mid_bounds (low := low) (high := high) h; omega

/-- **Termination.** Both recursive branches of the search strictly shrink the window
`high - low`, which is the measure `partitionOwnerAux` is defined on; a window of length
`n` therefore costs at most `n` probes, and the loop cannot run forever. -/
theorem partitionOwnerAux_window (low high : ℕ) (h : low < high) :
    let middle := low + (high - low) / 2
    middle - low < high - low ∧ high - (middle + 1) < high - low := by
  intro middle
  obtain ⟨hm1, hm2⟩ := mid_bounds h
  constructor <;> omega

/-- Every `some` the search returns is a rank inside the window whose floor-rule range
contains the index. -/
theorem partitionOwnerAux_sound (index extent parts : ℕ) :
    ∀ low high, high ≤ parts → ∀ m, partitionOwnerAux index extent parts low high = some m →
      low ≤ m ∧ m < high ∧ partStart extent parts m ≤ index ∧ index < partEnd extent parts m := by
  refine partitionOwnerAux.induct index extent parts
    (fun low high => high ≤ parts → ∀ m, partitionOwnerAux index extent parts low high = some m →
      low ≤ m ∧ m < high ∧ partStart extent parts m ≤ index ∧ index < partEnd extent parts m)
    ?_ ?_ ?_ ?_
  · intro low high hlt hcond ih hp m hres
    rw [partitionOwnerAux] at hres
    rw [dite_eq_left hlt, ite_eq_left hcond] at hres
    obtain ⟨a, b, c, d⟩ := ih (show low + (high - low) / 2 ≤ parts by omega) m hres
    exact ⟨a, by omega, c, d⟩
  · intro low high hlt hcond hcond2
    exact fun hp m hres => by
      rw [partitionOwnerAux] at hres
      rw [dite_eq_left hlt, ite_eq_right hcond, ite_eq_left hcond2] at hres
      obtain rfl := (Option.some.inj hres).symm
      obtain ⟨hm1, hm2⟩ := mid_bounds hlt
      exact ⟨hm1, hm2, by omega, by omega⟩
  · intro low high hlt hcond hcond2 ih hp m hres
    rw [partitionOwnerAux] at hres
    rw [dite_eq_left hlt, ite_eq_right hcond, ite_eq_right hcond2] at hres
    obtain ⟨a, b, c, d⟩ := ih hp m hres
    exact ⟨by omega, b, c, d⟩
  · intro low high hge hp m hres
    rw [partitionOwnerAux] at hres
    rw [dite_eq_right hge] at hres
    exact absurd hres (by simp)

/-- Floor-rule start boundaries are monotone in the rank. -/
theorem partStart_mono {length parts c c' : ℕ} (h : c ≤ c') :
    partStart length parts c ≤ partStart length parts c' := by
  unfold partStart
  exact Nat.div_le_div_right (Nat.mul_le_mul_left length h)

/-- Consecutive floor-rule ranges are adjacent: the end of rank `c` is the start of
rank `c + 1`, so no index falls between them. -/
theorem partEnd_eq_partStart_succ (length parts c : ℕ) :
    partEnd length parts c = partStart length parts (c + 1) := rfl

/-- Floor-rule end boundaries are monotone in the rank. -/
theorem partEnd_mono {length parts c c' : ℕ} (h : c ≤ c') :
    partEnd length parts c ≤ partEnd length parts c' := by
  unfold partEnd
  exact Nat.div_le_div_right (Nat.mul_le_mul_left length (Nat.succ_le_succ h))

/-- The search finds the rank that owns the index whenever the window contains it:
the probe either overshoots, in which case the owner is strictly to its left, or
undershoots, in which case it is strictly to its right, so the window keeps the
owner and strictly shrinks. -/
theorem partitionOwnerAux_complete (index extent parts c : ℕ)
    (hlo : partStart extent parts c ≤ index) (hhi : index < partEnd extent parts c) :
    ∀ low high, low ≤ c → c < high → high ≤ parts →
      partitionOwnerAux index extent parts low high = some c := by
  refine partitionOwnerAux.induct index extent parts
    (fun low high => low ≤ c → c < high → high ≤ parts →
      partitionOwnerAux index extent parts low high = some c) ?_ ?_ ?_ ?_
  · intro low high hlt hcond ih hl hh hp
    have hcm : c < low + (high - low) / 2 := by
      by_contra hge
      have hmono := partStart_mono (length := extent) (parts := parts)
        (c := low + (high - low) / 2) (c' := c) (by omega)
      omega
    rw [partitionOwnerAux]
    rw [dite_eq_left hlt, ite_eq_left hcond]
    exact ih hl hcm (show low + (high - low) / 2 ≤ parts by omega)
  · intro low high hlt hcond hcond2
    exact fun _ _ _ => by
      have hmid : partStart extent parts (low + (high - low) / 2) ≤ index := by omega
      have hm : low + (high - low) / 2 = c := by
        rcases lt_trichotomy (low + (high - low) / 2) c with hlt' | heq | hgt'
        · have hadj := partEnd_eq_partStart_succ extent parts (low + (high - low) / 2)
          have hmono := partStart_mono (length := extent) (parts := parts)
            (c := low + (high - low) / 2 + 1) (c' := c) hlt'
          omega
        · exact heq
        · have hadj := partEnd_eq_partStart_succ extent parts c
          have hmono := partStart_mono (length := extent) (parts := parts) (c := c + 1)
            (c' := low + (high - low) / 2) hgt'
          omega
      rw [partitionOwnerAux]
      rw [dite_eq_left hlt, ite_eq_right hcond, ite_eq_left hcond2, hm]
  · intro low high hlt hcond hcond2 ih hl hh hp
    have hcm : low + (high - low) / 2 < c := by
      by_contra hge
      have hmono := partEnd_mono (length := extent) (parts := parts) (c := c)
        (c' := low + (high - low) / 2) (by omega)
      omega
    rw [partitionOwnerAux]
    rw [dite_eq_left hlt, ite_eq_right hcond, ite_eq_right hcond2]
    exact ih (by omega) hh hp
  · intro low high hge hl hh _
    omega

/-- `partition_owner` including its guard: `extent == 0`, `index >= extent`, or
`parts == 0` is the `StructuralInconsistency` error, and otherwise the search over the
whole rank range runs. -/
def partitionOwner (index extent parts : ℕ) : Option ℕ :=
  if extent = 0 ∨ extent ≤ index ∨ parts = 0 then none
  else partitionOwnerAux index extent parts 0 parts

/-- The `extent == 0` error branch. -/
theorem partitionOwner_none_of_extent_zero (index parts : ℕ) :
    partitionOwner index 0 parts = none := by
  rw [partitionOwner]
  rw [ite_eq_left (Or.inl rfl)]

/-- The `index >= extent` error branch. -/
theorem partitionOwner_none_of_index_ge (index extent parts : ℕ) (h : extent ≤ index) :
    partitionOwner index extent parts = none := by
  rw [partitionOwner]
  exact ite_eq_left (Or.inr (Or.inl h))

/-- The `parts == 0` error branch. -/
theorem partitionOwner_none_of_parts_zero (index extent : ℕ) :
    partitionOwner index extent 0 = none := by
  rw [partitionOwner]
  rw [ite_eq_left (Or.inr (Or.inr rfl))]

/-- **Correctness.** For a nonempty index range and a nonempty rank range, the search
returns a rank whose floor-rule range contains the index. This covers
`extent < parts`, where most ranges are empty. -/
theorem partitionOwner_spec (index extent parts m : ℕ) (hparts : 0 < parts)
    (hindex : index < extent) (hres : partitionOwner index extent parts = some m) :
    m < parts ∧ partStart extent parts m ≤ index ∧ index < partEnd extent parts m := by
  rw [partitionOwner] at hres
  rw [ite_eq_right (by omega)] at hres
  obtain ⟨-, hlt, hlo, hhi⟩ := partitionOwnerAux_sound index extent parts 0 parts (by omega)
    m hres
  exact ⟨hlt, hlo, hhi⟩

/-- **Uniqueness.** The search returns exactly the rank that
`partition_unique_owner` names, so `partitionOwner` is the owner function and not just
some rank whose range happens to contain the index. -/
theorem partitionOwner_eq_some_iff (index extent parts m : ℕ) (hparts : 0 < parts)
    (hindex : index < extent) :
    partitionOwner index extent parts = some m ↔
      m < parts ∧ partStart extent parts m ≤ index ∧ index < partEnd extent parts m := by
  constructor
  · exact partitionOwner_spec index extent parts m hparts hindex
  · rintro ⟨hlt, hlo, hhi⟩
    rw [partitionOwner]
    rw [ite_eq_right (by omega)]
    exact partitionOwnerAux_complete index extent parts m hlo hhi 0 parts (by omega)
      (by omega) (by omega)

/-- The search never fails once the guard passes. -/
theorem partitionOwner_isSome (index extent parts : ℕ) (hparts : 0 < parts)
    (hindex : index < extent) : (partitionOwner index extent parts).isSome := by
  obtain ⟨m, hm, -⟩ := partition_unique_owner extent parts index hparts hindex
  have hsome := (partitionOwner_eq_some_iff index extent parts m hparts hindex).mpr
    ⟨hm.1, hm.2.1, hm.2.2⟩
  rw [hsome]
  rfl


/-! ## Boundary and negative examples -/

/-- `extent = 1` with `sign = -1`: the single axis index is its own source. -/
example (offset : ℤ) : affineAxis 0 1 (-1) offset = 0 := by
  unfold affineAxis
  norm_num

/-- `extent = 1` with `sign = -1` keeps the bijection: the box is a single point. -/
example (offset : ℤ) :
    (affineAxisEquiv 1 (-1) offset (by omega) (by norm_num)) ⟨0, by omega⟩ = ⟨0, by omega⟩ := by
  apply Fin.ext
  show affineAxis 0 1 (-1) offset = 0
  unfold affineAxis
  norm_num

/-- An empty rank, `local_len = 0`: when one axis extent is zero the box holds no
coordinate, so the remap's destination loop over that rank adds no route. -/
example :
    let L : Layout 1 := ⟨fun _ => 0, fun _ => 0, Equiv.refl (Fin 1)⟩
    L.localLen = 0 ∧ ∀ g : Fin 1 → ℕ, ¬ L.inBox g := by
  intro L
  refine ⟨by simp [L, Layout.localLen, Layout.ext], ?_⟩
  intro g h
  have hlt : g 0 < 0 := (h 0).2
  exact absurd hlt (Nat.not_lt_zero _)

/-- `P = 1` has a single rank that owns every index. -/
example (index extent : ℕ) (hindex : index < extent) :
    partitionOwner index extent 1 = some 0 := by
  rw [partitionOwner_eq_some_iff index extent 1 0 one_pos hindex]
  refine ⟨by omega, ?_, ?_⟩
  · show extent * 0 / 1 ≤ index
    omega
  · show index < extent * (0 + 1) / 1
    omega

/-- **Negative example: `sign = 0` is not injective.** With `extent = 2` both
destination indices read source `0`, so `affine_coordinate`'s
`signs[axis] != -1 && signs[axis] != 1` guard is necessary. Dropping it can send
multiple requests for one source index and none for another. -/
theorem affineAxis_zero_sign_not_injective :
    ¬ Function.Injective (fun d : Fin 2 => affineAxis d.val 2 0 0) := by
  intro h
  exact (by decide : (0 : Fin 2) ≠ 1) (@h 0 1 (by decide))

/-- The same collision written out: `affineAxis 0 2 0 0 = affineAxis 1 2 0 0`, a
proof the guard cannot be dropped for `extent ≥ 2`. -/
example : affineAxis 0 2 0 0 = affineAxis 1 2 0 0 := by decide


/-!
## Request and value exchange

The route table models `build_owner_routes` as a permutation of destination
slots grouped by source owner. `Routes.ofPermutation` counts the occurrences
of each owner and retains their order, and `positions_between` proves the
segments are contiguous under owner-monotone sorting. `pencilSlots` combines a
Cartesian rank enumeration with each pencil's physical column-major layout.
`sameRankOrder` uses the same coordinates for both pencils without identifying
grid order with rank order. `affineBetween` instantiates B-1's bounded affine
equivalence on two pencils of equal global shape.

After the request-count Alltoall transposes the count matrix, the request
Alltoallv copies each peer segment in order. `received_request_offset` connects
the encoded request to its source rank and physical offset. The payload
Alltoallv sends in the opposite direction without changing the batch or the
ordinal in the peer segment. `unpack_once` and `unpack_pencil_value` say each
logical destination slot receives exactly the source value of its affine image.

`ValidPartition` models the checked prefix displacements. Its flat slot
bijection covers both request buffers and the extra-indexed payload buffers.
The copy model assumes working MPI collectives with correct datatypes and
successful Rust allocation and validation. It does not prove the `Count` or
`usize` checks, MPI matching, or the implementation of sorting or transport.
-/

namespace SpatialRemapRouting

open Finset

/-- The running displacement from `validate_partition_layout`, with one
sentinel for the checked logical length. Empty segments can start at the end. -/
structure ValidPartition (ranks : ℕ) (count disp : ℕ → ℕ) (len : ℕ) : Prop where
  first : disp 0 = 0
  next : ∀ p < ranks, disp (p + 1) = disp p + count p
  last : disp ranks = len

theorem ValidPartition.prefix {ranks count disp len}
    (h : ValidPartition ranks count disp len) (p : ℕ) (hp : p ≤ ranks) :
    disp p = PeerSlot.disp count p := by
  induction p with
  | zero => simpa [PeerSlot.disp] using h.first
  | succ p ih => rw [h.next p (by omega), PeerSlot.disp_succ, ih (by omega)]

theorem ValidPartition.length_eq {ranks count disp len}
    (h : ValidPartition ranks count disp len) : PeerSlot.disp count ranks = len :=
  (h.prefix ranks le_rfl).symm.trans h.last

/-- For both request and payload buffers, checked peer metadata gives a
bijection between peer slots and the entire logical buffer. -/
noncomputable def ValidPartition.flat {ranks count disp len}
    (h : ValidPartition ranks count disp len) (extra : ℕ) :
    PeerSlot ranks extra count ≃ Fin (len * extra) :=
  (PeerSlot.peerEquiv ranks extra count).trans
    (finCongr (congrArg (· * extra) h.length_eq))

theorem ValidPartition.flat_index {ranks count disp len}
    (h : ValidPartition ranks count disp len) (extra : ℕ) (w : PeerSlot ranks extra count) :
    (h.flat extra w).val = disp w.1 * extra + w.2.1 * count w.1 + w.2.2 := by
  change (PeerSlot.peerEquiv ranks extra count w).val = _
  simp only [PeerSlot.peerEquiv_apply, h.prefix w.1 (Nat.le_of_lt w.1.isLt)]
  rfl

theorem ValidPartition.flat_in_physical_buffer {ranks count disp len}
    (h : ValidPartition ranks count disp len) (extra : ℕ) (w : PeerSlot ranks extra count) :
    disp w.1 * extra + w.2.1 * count w.1 + w.2.2 < max (len * extra) 1 := by
  rw [← h.flat_index extra w]
  exact (h.flat extra w).isLt.trans_le (le_max_left _ _)

theorem ValidPartition.no_slot_when_empty {ranks count disp len extra}
    (h : ValidPartition ranks count disp len) (hempty : len * extra = 0) :
    IsEmpty (PeerSlot ranks extra count) :=
  ⟨fun w => by have hp := (h.flat extra w).isLt; omega⟩

/-- The validated view length bounds every batch access at an in-range
physical offset. The batch stride is the local length of that pencil. -/
theorem view_index_lt {localLen extra length : ℕ} (h : length = localLen * extra)
    (e : Fin extra) (i : Fin localLen) : e.val * localLen + i.val < length := by
  have hi := (finProdFinEquiv (e, i)).isLt
  simpa [h, finProdFinEquiv_apply_val, Nat.mul_comm, Nat.add_comm] using hi

/-- Cartesian rank order is not assumed to be coordinate order. The equivalence
models `rank_at` and its inverse, the local coordinates reported to each rank. -/
abbrev RankOrder {N M : ℕ} (p : Pencil N M) (ranks : ℕ) :=
  Fin ranks ≃ {c : Fin M → ℕ // p.Valid c}

abbrev Global {N M : ℕ} (p : Pencil N M) :=
  {g : Fin N → ℕ // ∀ a, g a < p.globalShape a}

abbrev Local {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks) (r : Fin ranks) :=
  {g : Global p // p.Owns g.val (order r).val}

abbrev localLen {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks) (r : Fin ranks) :=
  (p.layout (order r).val).localLen

private theorem valid_box_global {N M : ℕ} (p : Pencil N M) {c : Fin M → ℕ}
    (hc : p.Valid c) {g : Fin N → ℕ} (hg : (p.layout c).inBox g) :
    ∀ a, g a < p.globalShape a := by
  intro a
  have ha : g a < (p.box c).hi a := (hg a).2
  by_cases h : ∃ t, p.dec t = a
  · obtain ⟨t, rfl⟩ := h
    rw [Pencil.box_hi_dec] at ha
    exact ha.trans_le (partEnd_le_length _ _ _ (p.parts_pos t) (hc t))
  · rw [Pencil.box_hi_of_notMem p c a (fun t ht => h ⟨t, ht⟩)] at ha
    exact ha

/-- `local_source_offset` is the bijection from in-box coordinates to
physical column-major slots. When a box is empty, both sides are empty. -/
noncomputable def localSlot {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) (r : Fin ranks) : Local p order r ≃ Fin (localLen p order r) :=
  Equiv.ofBijective
    (fun g => ⟨(p.layout (order r).val).off g.val.val, Layout.off_lt_localLen _ _ g.prop.2⟩) <| by
    constructor
    · intro g g' heq
      apply Subtype.ext
      apply Subtype.ext
      exact Layout.off_injOn (p.layout (order r).val) g.prop.2 g'.prop.2 (congrArg Fin.val heq)
    · intro k
      have hpos : 0 < localLen p order r := Nat.zero_lt_of_lt k.isLt
      obtain ⟨g, hg, hoff⟩ := Layout.off_exists _ (Layout.ext_pos _ hpos) k.val k.isLt
      exact ⟨⟨⟨g, valid_box_global p (order r).prop hg⟩, ⟨(order r).prop, hg⟩⟩, Fin.ext hoff⟩

theorem localSlot_index {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (g : Local p order r) :
    (localSlot p order r g).val = (p.layout (order r).val).off g.val.val := rfl

/-- The unique rank whose pencil box contains the global point. -/
noncomputable def owner {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) (g : Global p) : Fin ranks :=
  let h := (p.owns_existsUnique g.val g.prop).exists
  order.symm ⟨h.choose, h.choose_spec.1⟩

private theorem owner_owns {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) (g : Global p) : p.Owns g.val (order (owner p order g)).val := by
  unfold owner
  rw [Equiv.apply_symm_apply]
  exact (p.owns_existsUnique g.val g.prop).exists.choose_spec

private theorem owner_eq {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (g : Local p order r) : owner p order g.val = r := by
  apply order.injective
  apply Subtype.ext
  exact (p.owns_existsUnique g.val.val g.val.prop).unique (owner_owns p order g.val) g.prop

private noncomputable def coordinateOwner {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) : Global p ≃ (Σ r, Local p order r) where
  toFun g := ⟨owner p order g, ⟨g, owner_owns p order g⟩⟩
  invFun r := r.2.val
  left_inv _ := rfl
  right_inv := by
    rintro ⟨r, g⟩
    have h := owner_eq p order r g
    apply Sigma.ext h
    let g' : Local p order (owner p order g.val) := ⟨g.val, owner_owns p order g.val⟩
    change HEq g' g
    exact (Subtype.heq_iff_coe_eq (a1 := g') (a2 := g) (fun x => by rw [h])).2 rfl

/-- The unique owning rank and physical offset of each global coordinate. -/
noncomputable def pencilSlots {N M ranks : ℕ} (p : Pencil N M)
    (order : RankOrder p ranks) : Global p ≃ (Σ r, Fin (localLen p order r)) :=
  (coordinateOwner p order).trans (Equiv.sigmaCongrRight (localSlot p order))

theorem pencilSlots_owned {N M ranks : ℕ} (p : Pencil N M) (order : RankOrder p ranks)
    (r : Fin ranks) (g : Local p order r) :
    pencilSlots p order g.val = ⟨r, localSlot p order r g⟩ := by
  change (Equiv.sigmaCongrRight (localSlot p order)) (coordinateOwner p order g.val) = _
  have h : coordinateOwner p order g.val = ⟨r, g⟩ :=
    (coordinateOwner p order).apply_symm_apply ⟨r, g⟩
  rw [h]
  rfl

/-- Column-major encoding in the request buffer uses the global logical
shape, not either pencil's memory permutation. -/
def requestIndex {N M : ℕ} (p : Pencil N M) (g : Global p) : ℕ :=
  finColOff N p.globalShape g.val

theorem decode_request {N M : ℕ} (p : Pencil N M) (g : Global p) :
    finColDecode N p.globalShape (requestIndex p g) = g.val :=
  finColDecode_finColOff N p.globalShape g.val g.prop

theorem requestIndex_lt {N M : ℕ} (p : Pencil N M) (g : Global p) :
    requestIndex p g < ∏ a, p.globalShape a :=
  finColOff_lt N p.globalShape g.val g.prop

/-- Both pencils share the rank coordinates of one Cartesian communicator. -/
def sameRankOrder {N M ranks : ℕ} {ps pd : Pencil N M} (order : RankOrder ps ranks)
    (grid : ps.parts = pd.parts) : RankOrder pd ranks :=
  order.trans
    { toFun := fun c => ⟨c.val, fun t => by rw [← grid]; exact c.prop t⟩
      invFun := fun c => ⟨c.val, fun t => by rw [grid]; exact c.prop t⟩
      left_inv := fun _ => Subtype.ext rfl
      right_inv := fun _ => Subtype.ext rfl }

theorem sameRankOrder_coords {N M ranks : ℕ} {ps pd : Pencil N M}
    (order : RankOrder ps ranks) (grid : ps.parts = pd.parts) (r : Fin ranks) :
    (sameRankOrder order grid r).val = (order r).val := rfl

/-- A prepared route maps a destination slot to a source slot. Instantiate
with the destination's inverse layout, the affine bijection, and the source
layout. The source rank in the result is the request peer. -/
abbrev Addresses (ranks : ℕ) (srcLen dstLen : Fin ranks → ℕ) :=
  (Σ d, Fin (dstLen d)) ≃ (Σ s, Fin (srcLen s))

/-- One segment of the sorted request list. `order` is the list of its original
destination offsets, in whatever within-peer order the sort produced. A
permutation of all destination routes grouped by owner gives these segments.
The count matrix has destination rows and source columns. -/
structure Routes {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ}
    (address : Addresses ranks srcLen dstLen) where
  count : Fin ranks → Fin ranks → ℕ
  order : ∀ d s, Fin (count d s) ≃ {i : Fin (dstLen d) // (address ⟨d, i⟩).1 = s}

namespace Routes

variable {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ}
variable {address : Addresses ranks srcLen dstLen}

/-- Occurrences of one source owner in a permutation of destination routes. -/
def positions (permutation : ∀ d, Equiv.Perm (Fin (dstLen d))) (d s : Fin ranks) :
    Finset (Fin (dstLen d)) :=
  univ.filter (fun k => (address ⟨d, permutation d k⟩).1 = s)

/-- Sorting by owner makes each owner's occurrences contiguous, including when
some peers have no requests. No within-peer sort key is needed by the proof. -/
theorem positions_between (permutation : ∀ d, Equiv.Perm (Fin (dstLen d))) (d s : Fin ranks)
    (sorted : Monotone (fun k => (address ⟨d, permutation d k⟩).1))
    {i j k : Fin (dstLen d)} (hij : i ≤ j) (hjk : j ≤ k)
    (hi : i ∈ positions (address := address) permutation d s)
    (hk : k ∈ positions (address := address) permutation d s) :
    j ∈ positions (address := address) permutation d s := by
  simp only [positions, mem_filter, mem_univ, true_and] at hi hk ⊢
  exact le_antisymm ((sorted hjk).trans (le_of_eq hk)) ((le_of_eq hi.symm).trans (sorted hij))

/-- `build_owner_routes` starts with one entry per destination slot and sorts
that list without changing its entries. Counting a peer's positions gives its
segment size. `orderIsoOfFin` keeps the actual order of those positions. -/
noncomputable def ofPermutation (permutation : ∀ d, Equiv.Perm (Fin (dstLen d))) : Routes address where
  count d s := (positions (address := address) permutation d s).card
  order d s := ((positions (address := address) permutation d s).orderIsoOfFin rfl).toEquiv.trans
    ((permutation d).subtypeEquiv (by intro k; simp [positions]))

variable (routes : Routes address)

/-- `incoming_source_offsets` after the requests have been decoded: the
source offset at the same ordinal in the destination peer's request segment. -/
def sourceOffset (d s : Fin ranks) (k : Fin (routes.count d s)) : Fin (srcLen s) :=
  let q := routes.order d s k
  Fin.cast (congrArg srcLen q.prop) (address ⟨d, q.val⟩).2

private theorem sigma_cast (a b : Fin ranks) (h : a = b) (i : Fin (srcLen a)) :
    (⟨a, i⟩ : Σ s, Fin (srcLen s)) = ⟨b, Fin.cast (congrArg srcLen h) i⟩ := by
  cases h
  rfl

theorem sourceOffset_spec (d s : Fin ranks) (k : Fin (routes.count d s)) :
    address ⟨d, (routes.order d s k).val⟩ = ⟨s, routes.sourceOffset d s k⟩ :=
  (Sigma.eta _).symm.trans (sigma_cast _ _ (routes.order d s k).prop _)

/-- A destination's request segments enumerate its local spatial slots once. -/
noncomputable def requestSlots (d : Fin ranks) :
    (Σ s, Fin (routes.count d s)) ≃ Fin (dstLen d) :=
  (Equiv.sigmaCongrRight (routes.order d)).trans
    (Equiv.sigmaFiberEquiv (fun i => (address ⟨d, i⟩).1))

/-- At a source, the received request segments enumerate the source slots
once. This uses the global bijection, not just the checked request count. -/
noncomputable def sourceSlots (s : Fin ranks) : (Σ d, Fin (routes.count d s)) ≃ Fin (srcLen s) :=
  Equiv.ofBijective (fun k => routes.sourceOffset k.1 s k.2) <| by
    constructor
    · rintro ⟨d, i⟩ ⟨d', j⟩ hij
      have h : (⟨d, (routes.order d s i).val⟩ : Σ d, Fin (dstLen d)) =
          ⟨d', (routes.order d' s j).val⟩ := address.injective (by
            rw [routes.sourceOffset_spec d s i, routes.sourceOffset_spec d' s j]
            exact congrArg (Sigma.mk s) hij)
      have heq : d = d' := congrArg Sigma.fst h
      subst d'
      have hoff : (routes.order d s i).val = (routes.order d s j).val := by
        simpa using h
      exact congrArg (Sigma.mk d) ((routes.order d s).injective (Subtype.ext hoff))
    · intro i
      obtain ⟨⟨d, j⟩, hj⟩ := address.surjective ⟨s, i⟩
      let q : {j : Fin (dstLen d) // (address ⟨d, j⟩).1 = s} := ⟨j, congrArg Sigma.fst hj⟩
      let k := (routes.order d s).symm q
      refine ⟨⟨d, k⟩, ?_⟩
      change routes.sourceOffset d s k = i
      have h := routes.sourceOffset_spec d s k
      change address ⟨d, ((routes.order d s) ((routes.order d s).symm q)).val⟩ = _ at h
      rw [Equiv.apply_symm_apply] at h
      have hp : (⟨s, routes.sourceOffset d s k⟩ : Σ s, Fin (srcLen s)) = ⟨s, i⟩ := h.symm.trans hj
      simpa using hp

theorem received_request_total (s : Fin ranks) :
    ∑ d : Fin ranks, routes.count d s = srcLen s := by
  simpa [Fintype.card_sigma] using Fintype.card_congr (routes.sourceSlots s)

abbrev reqCount (d : Fin ranks) (s : ℕ) : ℕ := if h : s < ranks then routes.count d ⟨s, h⟩ else 0
abbrev replyCount (s : Fin ranks) (d : ℕ) : ℕ := if h : d < ranks then routes.count ⟨d, h⟩ s else 0

@[simp] theorem reqCount_at (d s : Fin ranks) : routes.reqCount d s = routes.count d s := by
  simp [reqCount, s.isLt]

@[simp] theorem replyCount_at (s d : Fin ranks) : routes.replyCount s d = routes.count d s := by
  simp [replyCount, d.isLt]

private def requestValue (word : ∀ d, Fin (dstLen d) → ℕ) (d : Fin ranks)
    (w : PeerSlot ranks 1 (routes.reqCount d)) : ℕ :=
  word d (routes.order d w.1 (Fin.cast (routes.reqCount_at d w.1) w.2.2)).val

/-- `send_indices` in `allocate_request_buffers`, in grouped destination
route order. The extra index is fixed at one batch for the requests. -/
noncomputable def requestBuffer (word : ∀ d, Fin (dstLen d) → ℕ) (d : Fin ranks) :
    Fin (PeerSlot.len ranks 1 (routes.reqCount d)) → ℕ := fun i =>
  routes.requestValue word d ((PeerSlot.peerEquiv ranks 1 (routes.reqCount d)).symm i)

private def originalRequest (s : Fin ranks) (w : PeerSlot ranks 1 (routes.replyCount s)) :
    PeerSlot ranks 1 (routes.reqCount w.1) := ⟨s, 0, Fin.cast (by simp) w.2.2⟩

/-- Request-count Alltoall transposes the count matrix. The following
Alltoallv copies each outgoing segment to the corresponding incoming segment
without reordering. These are MPI assumptions, not MPI implementation proofs. -/
noncomputable def receivedRequests (word : ∀ d, Fin (dstLen d) → ℕ) (s : Fin ranks) :
    Fin (PeerSlot.len ranks 1 (routes.replyCount s)) → ℕ := fun i =>
  let w := (PeerSlot.peerEquiv ranks 1 (routes.replyCount s)).symm i
  routes.requestBuffer word w.1
    (PeerSlot.peerEquiv ranks 1 (routes.reqCount w.1) (routes.originalRequest s w))

theorem receivedRequests_value (word : ∀ d, Fin (dstLen d) → ℕ) (s d : Fin ranks)
    (k : Fin (routes.count d s)) :
    routes.receivedRequests word s
        (PeerSlot.peerEquiv ranks 1 (routes.replyCount s)
          ⟨d, 0, Fin.cast (routes.replyCount_at s d).symm k⟩) =
      word d (routes.order d s k).val := by
  unfold receivedRequests
  rw [Equiv.symm_apply_apply]
  unfold requestBuffer
  dsimp only
  rw [Equiv.symm_apply_apply]
  let w : PeerSlot ranks 1 (routes.replyCount s) := ⟨d, 0, Fin.cast (routes.replyCount_at s d).symm k⟩
  let k' := Fin.cast (routes.reqCount_at d s) (routes.originalRequest s w).2.2
  change word d (routes.order d s k').val = _
  rw [show k' = k from Fin.ext rfl]

/-- The flat send/receive offset is determined by the same ordered segment in
both exchanges, even though each side uses its own peer displacement. -/
def replySlot {extra : ℕ} (d : Fin ranks) (req : PeerSlot ranks extra (routes.reqCount d)) :
    PeerSlot ranks extra (routes.replyCount req.1) :=
  ⟨d, req.2.1, Fin.cast (by simp) req.2.2⟩

def sendValue {α : Type} {extra : ℕ} (src : ∀ s, Fin (extra * srcLen s) → α)
    (s : Fin ranks) (w : PeerSlot ranks extra (routes.replyCount s)) : α :=
  let requestOrdinal := Fin.cast (routes.replyCount_at s w.1) w.2.2
  src s (finProdFinEquiv (w.2.1, routes.sourceOffset w.1 s requestOrdinal))

noncomputable def sendBuffer {α : Type} {extra : ℕ}
    (src : ∀ s, Fin (extra * srcLen s) → α) (s : Fin ranks) :
    Fin (PeerSlot.len ranks extra (routes.replyCount s)) → α := fun i =>
  routes.sendValue src s ((PeerSlot.peerEquiv ranks extra (routes.replyCount s)).symm i)

/-- The MPI payload exchange copies sender slices in order. The receive
ordinal is the send ordinal with the peer and rank interchanged. -/
noncomputable def exchangedBuffer {α : Type} {extra : ℕ}
    (src : ∀ s, Fin (extra * srcLen s) → α) (d : Fin ranks) :
    Fin (PeerSlot.len ranks extra (routes.reqCount d)) → α := fun i =>
  let w := (PeerSlot.peerEquiv ranks extra (routes.reqCount d)).symm i
  routes.sendBuffer src w.1
    (PeerSlot.peerEquiv ranks extra (routes.replyCount w.1) (routes.replySlot d w))

noncomputable def destinationSlot {extra : ℕ} (d : Fin ranks) :
    PeerSlot ranks extra (routes.reqCount d) ≃ Fin (extra * dstLen d) :=
  Equiv.ofBijective (fun w => finProdFinEquiv (w.2.1,
    routes.requestSlots d ⟨w.1, Fin.cast (routes.reqCount_at d w.1) w.2.2⟩)) <| by
    let reorder : PeerSlot ranks extra (routes.reqCount d) ≃
        Fin extra × (Σ s, Fin (routes.count d s)) :=
      { toFun := fun w => (w.2.1, ⟨w.1, Fin.cast (routes.reqCount_at d w.1) w.2.2⟩)
        invFun := fun x => ⟨x.2.1, x.1, Fin.cast (routes.reqCount_at d x.2.1).symm x.2.2⟩
        left_inv := by rintro ⟨s, e, k⟩; simp
        right_inv := by rintro ⟨e, s, k⟩; simp }
    exact ((reorder.trans ((Equiv.refl _).prodCongr (routes.requestSlots d))).trans
      finProdFinEquiv).bijective

/-- `unpack_payload` writes to the recorded destination offsets. The inverse
is a specification of the unique writer, not an extra runtime lookup. -/
noncomputable def unpack {α : Type} {extra : ℕ}
    (src : ∀ s, Fin (extra * srcLen s) → α) (d : Fin ranks) (i : Fin (extra * dstLen d)) : α :=
  routes.exchangedBuffer src d
    (PeerSlot.peerEquiv ranks extra (routes.reqCount d) ((routes.destinationSlot d).symm i))

theorem unpack_once {extra : ℕ} (d : Fin ranks) (i : Fin (extra * dstLen d)) :
    ∃! w : PeerSlot ranks extra (routes.reqCount d), routes.destinationSlot d w = i :=
  (routes.destinationSlot d).bijective.existsUnique i

/-- Every request is answered from the exact source spatial offset and the
same extra index, not just from the correct peer or a matching-sized slice. -/
theorem unpack_value {α : Type} {extra : ℕ} (src : ∀ s, Fin (extra * srcLen s) → α)
    (d : Fin ranks) (e : Fin extra) (i : Fin (dstLen d)) :
    routes.unpack src d (finProdFinEquiv (e, i)) =
      src (address ⟨d, i⟩).1 (finProdFinEquiv (e, (address ⟨d, i⟩).2)) := by
  let s := (address ⟨d, i⟩).1
  let k := (routes.order d s).symm ⟨i, rfl⟩
  let w : PeerSlot ranks extra (routes.reqCount d) := ⟨s, e, Fin.cast (routes.reqCount_at d s).symm k⟩
  have hk : routes.order d s k = ⟨i, rfl⟩ := Equiv.apply_symm_apply _ _
  have hw : routes.destinationSlot d w = finProdFinEquiv (e, i) := by
    change finProdFinEquiv (e, (routes.order d s (Fin.cast (routes.reqCount_at d s)
      (Fin.cast (routes.reqCount_at d s).symm k))).val) = _
    simp [hk]
  rw [← hw]
  unfold unpack
  rw [Equiv.symm_apply_apply]
  unfold exchangedBuffer
  rw [Equiv.symm_apply_apply]
  unfold sendBuffer
  dsimp only
  rw [Equiv.symm_apply_apply]
  have hsrc := routes.sourceOffset_spec d s k
  rw [hk] at hsrc
  have hs : routes.sourceOffset d s k = (address ⟨d, i⟩).2 := by
    have eq : (⟨s, routes.sourceOffset d s k⟩ : Σ s, Fin (srcLen s)) =
        ⟨s, (address ⟨d, i⟩).2⟩ := hsrc.symm.trans (Sigma.eta _).symm
    simpa using eq
  let k' := Fin.cast (routes.replyCount_at s d) (routes.replySlot d w).2.2
  have hk' : k' = k := Fin.ext rfl
  change src s (finProdFinEquiv (e, routes.sourceOffset d s k')) = _
  rw [hk', hs]

end Routes

/-- Instantiate the arithmetic bijection at two pencils with equal global
shape. Only storage and ownership differ between the pencils. -/
def affineBetween {N M : ℕ} {ps pd : Pencil N M} (shape : pd.globalShape = ps.globalShape)
    (sign offset : Fin N → ℤ) (hpos : ∀ a, 0 < ps.globalShape a)
    (hSign : ∀ a, sign a * sign a = 1) : Global pd ≃ Global ps :=
  let sameBox : Global pd ≃ Global ps :=
    { toFun := fun g => ⟨g.val, fun a => by rw [← shape]; exact g.prop a⟩
      invFun := fun g => ⟨g.val, fun a => by rw [shape]; exact g.prop a⟩
      left_inv := fun _ => Subtype.ext rfl
      right_inv := fun _ => Subtype.ext rfl }
  sameBox.trans (affineCoordSetEquiv ps.globalShape sign offset hpos hSign)

theorem affineBetween_coordinate {N M : ℕ} {ps pd : Pencil N M}
    (shape : pd.globalShape = ps.globalShape) (sign offset : Fin N → ℤ)
    (hpos : ∀ a, 0 < ps.globalShape a) (hSign : ∀ a, sign a * sign a = 1)
    (g : Global pd) (a : Fin N) :
    (affineBetween shape sign offset hpos hSign g).val a =
      affineAxis (g.val a) (ps.globalShape a) (sign a) (offset a) := rfl

/-- Each coordinate of the source owner is the result of the Rust binary
search on the corresponding decomposed axis. -/
theorem owner_search {N M ranks : ℕ} (p : Pencil N M) (rank : RankOrder p ranks)
    (g : Global p) (t : Fin M) :
    partitionOwner (g.val (p.dec t)) (p.globalShape (p.dec t)) (p.parts t) =
      some ((rank (owner p rank g)).val t) := by
  have ho := owner_owns p rank g
  have ha := ho.2 (p.dec t)
  rw [Pencil.box_lo_dec, Pencil.box_hi_dec] at ha
  exact (partitionOwner_eq_some_iff _ _ _ _ (p.parts_pos t) (g.prop (p.dec t))).2
    ⟨ho.1 t, ha⟩

/-- The address in the source pencil at which a destination slot's value is
stored, allowing `ps` and `pd` to differ on any decomposition or memory axis. -/
noncomputable def pencilAddresses {N M ranks : ℕ} (ps pd : Pencil N M)
    (rank : RankOrder ps ranks) (grid : ps.parts = pd.parts) (affine : Global pd ≃ Global ps) :
    Addresses ranks (localLen ps rank) (localLen pd (sameRankOrder rank grid)) :=
  (pencilSlots pd (sameRankOrder rank grid)).symm.trans (affine.trans (pencilSlots ps rank))

section PencilExchange

variable {N M ranks : ℕ} {ps pd : Pencil N M} {rank : RankOrder ps ranks}
variable {grid : ps.parts = pd.parts} {affine : Global pd ≃ Global ps}

/-- The request is a flattened source global coordinate, not a physical
source offset. The latter is computed only at the receiving rank. -/
noncomputable def pencilRequestWord (d : Fin ranks)
    (i : Fin (localLen pd (sameRankOrder rank grid) d)) : ℕ :=
  requestIndex ps (affine ((pencilSlots pd (sameRankOrder rank grid)).symm ⟨d, i⟩))

/-- The received request passes the ownership check and decodes to the exact
physical offset used in the reply. This connects the request exchange to the
reply exchange rather than assuming that equal counts imply equal order. -/
theorem received_request_offset (routes : Routes (pencilAddresses ps pd rank grid affine))
    (d s : Fin ranks) (k : Fin (routes.count d s)) :
    let slot : PeerSlot ranks 1 (routes.replyCount s) :=
      ⟨d, 0, Fin.cast (routes.replyCount_at s d).symm k⟩
    let word := routes.receivedRequests (pencilRequestWord (rank := rank) (grid := grid)
      (affine := affine)) s (PeerSlot.peerEquiv _ _ _ slot)
    let g := finColDecode N ps.globalShape word
    ps.Owns g (rank s).val ∧
      (ps.layout (rank s).val).off g = (routes.sourceOffset d s k).val := by
  dsimp only
  rw [routes.receivedRequests_value]
  unfold pencilRequestWord
  rw [decode_request]
  let g := affine ((pencilSlots pd (sameRankOrder rank grid)).symm ⟨d, (routes.order d s k).val⟩)
  have haddr : pencilSlots ps rank g = ⟨s, routes.sourceOffset d s k⟩ :=
    routes.sourceOffset_spec d s k
  have hs : owner ps rank g = s := congrArg Sigma.fst haddr
  have hg := owner_owns ps rank g
  rw [hs] at hg
  refine ⟨hg, ?_⟩
  exact congrArg (fun x : Σ s, Fin (localLen ps rank s) => x.2.val)
    ((pencilSlots_owned ps rank s ⟨g, hg⟩).symm.trans haddr)

/-- Value preservation in pencil coordinates. The two flat view indices
have the form `e * localLen + off(g)` by `finProdFinEquiv_apply_val` and
`localSlot_index`. Local lengths, and therefore the strides, can differ. -/
theorem unpack_pencil_value {α : Type} {extra : ℕ}
    (routes : Routes (pencilAddresses ps pd rank grid affine))
    (src : ∀ s, Fin (extra * localLen ps rank s) → α)
    (d s : Fin ranks) (e : Fin extra) (g : Global pd)
    (hd : pd.Owns g.val (sameRankOrder rank grid d).val)
    (hs : ps.Owns (affine g).val (rank s).val) :
    routes.unpack src d (finProdFinEquiv (e, localSlot pd (sameRankOrder rank grid) d ⟨g, hd⟩)) =
      src s (finProdFinEquiv (e, localSlot ps rank s ⟨affine g, hs⟩)) := by
  have haddr : pencilAddresses ps pd rank grid affine
      ⟨d, localSlot pd (sameRankOrder rank grid) d ⟨g, hd⟩⟩ =
      ⟨s, localSlot ps rank s ⟨affine g, hs⟩⟩ := by
    unfold pencilAddresses
    rw [← pencilSlots_owned pd (sameRankOrder rank grid) d ⟨g, hd⟩]
    simp only [Equiv.trans_apply, Equiv.symm_apply_apply]
    exact pencilSlots_owned ps rank s ⟨affine g, hs⟩
  have h := routes.unpack_value src d e (localSlot pd (sameRankOrder rank grid) d ⟨g, hd⟩)
  exact h.trans (congrArg (fun x : Σ s, Fin (localLen ps rank s) =>
    src x.1 (finProdFinEquiv (e, x.2))) haddr)

end PencilExchange

/-- In a one-peer segment of length two, reversing the response swaps the
value at the first request. The counts have not changed. -/
example : (10 + ((Equiv.swap (0 : Fin 2) 1) 0).val) ≠ 10 := by decide

/-- Zero extra elements remove every payload slot, not the spatial requests. -/
example : Nonempty (PeerSlot 1 1 (fun _ => 2)) ∧ IsEmpty (PeerSlot 1 0 (fun _ => 2)) :=
  ⟨⟨⟨0, 0, 0⟩⟩, ⟨fun w => Fin.elim0 w.2.1⟩⟩

/-- `Algorithm.SpatialRemap.affineAxis` coincides with `Spec.Remap.affineAxis`. -/
theorem affineAxis_eq_spec : affineAxis = PencilSpec.Spec.Remap.affineAxis := rfl

/-- `Algorithm.SpatialRemap.affineAxisInv` coincides with `Spec.Remap.affineAxisInv`. -/
theorem affineAxisInv_eq_spec : affineAxisInv = PencilSpec.Spec.Remap.affineAxisInv := rfl

/-- Build the global coordinate equivalence between `Global pd` and `Global ps`
induced by the requested per-axis `sign` and `offset` parameters when both
pencils share the same global shape. -/
def requestedAffineEquiv {N M : ℕ} (ps pd : Pencil N M)
    (hshape : pd.globalShape = ps.globalShape)
    (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < ps.globalShape a)
    (hs : ∀ a, sign a = 1 ∨ sign a = -1) : Global pd ≃ Global ps :=
  let castGlobal : Global pd ≃ Global ps :=
    { toFun := fun g => ⟨g.val, fun a => hshape ▸ g.prop a⟩
      invFun := fun g => ⟨g.val, fun a => hshape.symm ▸ g.prop a⟩
      left_inv := fun _ => Subtype.ext rfl
      right_inv := fun _ => Subtype.ext rfl }
  have hsq : ∀ a, sign a * sign a = 1 := fun a => by
    rcases hs a with h | h <;> simp [h]
  castGlobal.trans (affineCoordSetEquiv ps.globalShape sign offset he hsq)

/-- The routed pencil exchange for the requested `(sign, offset)` affine map
refines `Spec.Remap.RemapPreservesValues` against the **untransformed** source
array and `Spec.Remap.affineGlobalMap`. -/
theorem unpack_pencil_refines_spec {N M ranks : ℕ} {ps pd : Pencil N M}
    {rank : RankOrder ps ranks} {grid : ps.parts = pd.parts}
    (hshape : pd.globalShape = ps.globalShape)
    (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < ps.globalShape a)
    (hs : ∀ a, sign a = 1 ∨ sign a = -1)
    {α : Type} {extra : ℕ}
    (routes : Routes (pencilAddresses ps pd rank grid
      (requestedAffineEquiv ps pd hshape sign offset he hs)))
    (src : ∀ s, Fin (extra * localLen ps rank s) → α) :
    PencilSpec.Spec.Remap.RemapPreservesValues
      (DstCoord := Global pd × Fin extra)
      (SrcCoord := Global ps × Fin extra)
      (fun p =>
        (PencilSpec.Spec.Remap.affineGlobalMap ps.globalShape sign offset he
          ⟨p.1.val, fun a => hshape ▸ p.1.prop a⟩, p.2))
      (fun q =>
        let s := owner ps rank q.1
        src s (finProdFinEquiv (q.2, localSlot ps rank s ⟨q.1, owner_owns ps rank q.1⟩)))
      (fun p =>
        let d := owner pd (sameRankOrder rank grid) p.1
        routes.unpack src d
          (finProdFinEquiv (p.2, localSlot pd (sameRankOrder rank grid) d
            ⟨p.1, owner_owns pd (sameRankOrder rank grid) p.1⟩))) := by
  rintro ⟨g, e⟩
  let affine := requestedAffineEquiv ps pd hshape sign offset he hs
  have hmap : affine g =
      PencilSpec.Spec.Remap.affineGlobalMap ps.globalShape sign offset he
        ⟨g.val, fun a => hshape ▸ g.prop a⟩ := by
    apply Subtype.ext
    funext a
    rfl
  dsimp only
  rw [← hmap]
  exact unpack_pencil_value (affine := affine) routes src
    (owner pd (sameRankOrder rank grid) g)
    (owner ps rank (affine g))
    e g
    (owner_owns pd (sameRankOrder rank grid) g)
    (owner_owns ps rank (affine g))

end SpatialRemapRouting

end PencilSpec.Algorithm.SpatialRemap
