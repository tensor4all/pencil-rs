import PencilSpec.Algorithm.Array.TransposeDistributed
import Mathlib.Tactic.Linarith

/-! Spatial remap arithmetic: the affine map and `partition_owner`. Formalizes, independently of
the Rust implementation, `crates/pencil-array/src/spatial_remap.rs`. -/
namespace PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner

open ArrayLayout Transpose.LayoutAndLocal TransposeBuffer TransposeDistributed

/-! ## The affine map on one axis -/

/-- Destination-to-source map on one axis, `source[a] = (sign * d + offset) mod extent`. -/
def affineAxis (d extent : ℕ) (sign offset : ℤ) : ℕ := ((sign * d + offset) % extent).toNat

/-- The inverse of `affineAxis` on one axis: the destination index that reads source index `s`.
With `sign * sign = 1` it is a genuine inverse. -/
def affineAxisInv (s extent : ℕ) (sign offset : ℤ) : ℕ := ((sign * ((s : ℤ) - offset)) % extent).toNat

/-- Multiplying by a sign of square `1` twice is the identity. -/
theorem sign_mul_self (sign y : ℤ) (hs : sign * sign = 1) : sign * (sign * y) = y := by
  rw [← Int.mul_assoc, hs, Int.one_mul]

/-- Multiplying on the left by `sign` commutes with taking the residue. -/
theorem sign_mul_emod (a b : ℤ) (n : ℕ) : a * (b % n) % n = a * b % n := by
  rw [Int.mul_emod a (b % n) n, Int.mul_emod a b n, Int.emod_emod]

/-- **Two-stage normalization.** Adding the offset after reducing it and adding the raw offset
agree modulo the extent. -/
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

/-- **The `i128` intermediate bound.** The sum `sign * d + offset % extent` depends on the raw
`i128` offset only through its residue, and lies in `[-(extent - 1), 2 * (extent - 1)]`. -/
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

/-- **`checked_add` cannot overflow.** Once the extent fits `u64` (`extent ≤ 2^64 - 1`) the sum is
at most `2 * (2^64 - 2)`, so every value the Rust `checked_add` sees is inside `[-2^127, 2^127
- 1]` for any `i128` offset. -/
theorem affineAxis_i128_bounds (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hd : d < extent) (hfit : (extent : ℤ) ≤ 2 ^ 64 - 1) (hs : sign = 1 ∨ sign = -1) :
    -(2 ^ 127 : ℤ) < sign * (d : ℤ) + offset % (extent : ℤ) ∧
      sign * (d : ℤ) + offset % (extent : ℤ) < 2 ^ 127 := by
  obtain ⟨hlo, hhi⟩ := affineAxis_bounds d extent sign offset he hd hs
  have hpos : (0 : ℤ) ≤ (extent : ℤ) - 1 := by omega
  constructor <;> linarith

private lemma toNat_emod_lt (z : ℤ) {extent : ℕ} (he : 0 < extent) :
    (z % (extent : ℤ)).toNat < extent :=
  (Int.toNat_lt (Int.emod_nonneg _ (by omega))).mpr (Int.emod_lt_of_pos _ (by exact_mod_cast he))

/-- The axis index stays below the extent, so `usize::try_from` in `affine_coordinate` is total. -/
theorem affineAxis_lt (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    affineAxis d extent sign offset < extent := toNat_emod_lt _ he

/-- The inverse map stays below the extent as well. -/
theorem affineAxisInv_lt (s extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    affineAxisInv s extent sign offset < extent := toNat_emod_lt _ he

/-- Undoing the offset and the sign after the forward residue returns the index. -/
theorem inv_cancel (sign o x : ℤ) (n : ℕ) (hs : sign * sign = 1) :
    (sign * ((sign * x + o) % n) - sign * o) % n = x % n := by
  rw [Int.sub_emod, sign_mul_emod, ← Int.sub_emod, Int.mul_add, sign_mul_self sign x hs,
    add_sub_cancel_right]

/-- Undoing the offset and the sign after the inverse residue returns the index. -/
theorem fwd_cancel (sign o x : ℤ) (n : ℕ) (hs : sign * sign = 1) :
    (sign * ((sign * (x - o)) % n) + o) % n = x % n := by
  rw [Int.add_emod, sign_mul_emod, ← Int.add_emod, sign_mul_self sign (x - o) hs,
    Int.sub_add_cancel]

/-- **The forward map followed by the inverse map returns the destination index.** This is the
bijection half of `affineAxis` inside the box. -/
theorem affineAxisInv_affineAxis (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hd : d < extent) (hs : sign * sign = 1) :
    affineAxisInv (affineAxis d extent sign offset) extent sign offset = d :=
  Nat.cast_injective (R := ℤ) <| by
    rw [affineAxisInv_value _ _ _ _ he, affineAxis_value _ _ _ _ he, mul_sub,
      inv_cancel sign offset (d : ℤ) extent hs,
      Int.emod_eq_of_lt (Int.natCast_nonneg d) (by exact_mod_cast hd)]

/-- The inverse map followed by the forward map returns the source index. -/
theorem affineAxis_affineAxisInv (s extent : ℕ) (sign offset : ℤ) (he : 0 < extent)
    (hs' : s < extent) (hs : sign * sign = 1) :
    affineAxis (affineAxisInv s extent sign offset) extent sign offset = s :=
  Nat.cast_injective (R := ℤ) <| by
    rw [affineAxis_value _ _ _ _ he, affineAxisInv_value _ _ _ _ he,
      fwd_cancel sign offset (s : ℤ) extent hs,
      Int.emod_eq_of_lt (Int.natCast_nonneg s) (by exact_mod_cast hs')]

/-- **The per-axis bijection.** Every bounded destination index has exactly one source index, and
the inverse map names it. -/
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

/-- The bounded box `[0, extent a)` on every axis. -/
abbrev BoundedBox {N : ℕ} (extent : Fin N → ℕ) : Type := (a : Fin N) → Fin (extent a)

/-- The affine map on the whole box, axis by axis. This is `affine_coordinate`'s loop over the `N`
axes. -/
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

/-- The window `[low, high)` halved: `low + (high - low) / 2`, the probe `partition_owner` takes.
It always lies in `[low, high)`. -/
theorem mid_bounds {low high : ℕ} (h : low < high) :
    low ≤ low + (high - low) / 2 ∧ low + (high - low) / 2 < high := by omega

/-- `partition_owner`'s `while low < high` loop: probe the floor-rule range of the middle rank, go
left when the index is below it, go right when it is at or above its end, and stop on the rank
that owns it. -/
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
decreasing_by all_goals omega

/-- **Termination.** Both recursive branches of the search strictly shrink the window `high -
low`, which is the measure `partitionOwnerAux` is defined on; a window of length `n` therefore
costs at most `n` probes, and the loop cannot run forever. -/
theorem partitionOwnerAux_window (low high : ℕ) (h : low < high) :
    let middle := low + (high - low) / 2
    middle - low < high - low ∧ high - (middle + 1) < high - low := by dsimp; omega

/-- Every `some` the search returns is a rank inside the window whose floor-rule range contains
the index. -/
theorem partitionOwnerAux_sound (index extent parts : ℕ) :
    ∀ low high, high ≤ parts → ∀ m, partitionOwnerAux index extent parts low high = some m →
      low ≤ m ∧ m < high ∧ partStart extent parts m ≤ index ∧ index < partEnd extent parts m := by
  refine partitionOwnerAux.induct index extent parts (fun low high =>
      high ≤ parts → ∀ m, partitionOwnerAux index extent parts low high = some m →
        low ≤ m ∧ m < high ∧ partStart extent parts m ≤ index ∧ index < partEnd extent parts m)
    (fun low high hlt h1 ih hp m hres => ?_) (fun low high hlt h1 h2 _ m hres => ?_)
    (fun low high hlt h1 h2 ih hp m hres => ?_) (fun low high hge _ _ hres => ?_)
  · rw [partitionOwnerAux, dite_eq_left hlt, ite_eq_left h1] at hres
    obtain ⟨a, b, c, d⟩ := ih (by omega) m hres; exact ⟨a, by omega, c, d⟩
  · rw [partitionOwnerAux, dite_eq_left hlt, ite_eq_right h1, ite_eq_left h2] at hres
    obtain rfl := (Option.some.inj hres).symm; omega
  · rw [partitionOwnerAux, dite_eq_left hlt, ite_eq_right h1, ite_eq_right h2] at hres
    obtain ⟨a, b, c, d⟩ := ih hp m hres; exact ⟨by omega, b, c, d⟩
  · rw [partitionOwnerAux, dite_eq_right hge] at hres; cases hres

/-- Floor-rule start boundaries are monotone in the rank. -/
theorem partStart_mono {length parts c c' : ℕ} (h : c ≤ c') :
    partStart length parts c ≤ partStart length parts c' :=
  Nat.div_le_div_right (Nat.mul_le_mul_left length h)

/-- Consecutive floor-rule ranges are adjacent: the end of rank `c` is the start of rank `c + 1`,
so no index falls between them. -/
theorem partEnd_eq_partStart_succ (length parts c : ℕ) :
    partEnd length parts c = partStart length parts (c + 1) := rfl

/-- Floor-rule end boundaries are monotone in the rank. -/
theorem partEnd_mono {length parts c c' : ℕ} (h : c ≤ c') :
    partEnd length parts c ≤ partEnd length parts c' :=
  partStart_mono (Nat.succ_le_succ h)

/-- The search finds the rank that owns the index whenever the window contains it: the probe
either overshoots, in which case the owner is strictly to its left, or undershoots, in which
case it is strictly to its right, so the window keeps the owner and strictly shrinks. -/
theorem partitionOwnerAux_complete (index extent parts c : ℕ)
    (hlo : partStart extent parts c ≤ index) (hhi : index < partEnd extent parts c) :
    ∀ low high, low ≤ c → c < high → high ≤ parts →
      partitionOwnerAux index extent parts low high = some c := by
  have hsep {a b : ℕ} (h : a < b) : partEnd extent parts a ≤ partStart extent parts b :=
    partStart_mono (length := extent) (parts := parts) h
  refine partitionOwnerAux.induct index extent parts
    (fun low high => low ≤ c → c < high → high ≤ parts →
      partitionOwnerAux index extent parts low high = some c)
    (fun low high hlt h1 ih hl _ _ => ?_) (fun low high hlt h1 h2 _ _ _ => ?_)
    (fun low high hlt h1 h2 ih _ hh hp => ?_) (fun _ _ _ _ _ _ => by omega)
  · rw [partitionOwnerAux, dite_eq_left hlt, ite_eq_left h1]
    exact ih hl (lt_of_not_ge fun hge => by have := partStart_mono (length := extent) (parts := parts) hge; omega) (by omega)
  · rw [partitionOwnerAux, dite_eq_left hlt, ite_eq_right h1, ite_eq_left h2]
    rcases lt_trichotomy (low + (high - low) / 2) c with h | rfl | h
    · exact absurd (hsep h) (by omega)
    · rfl
    · exact absurd (hsep h) (by omega)
  · rw [partitionOwnerAux, dite_eq_left hlt, ite_eq_right h1, ite_eq_right h2]
    exact ih (Nat.succ_le_of_lt (lt_of_not_ge fun hge => by have := partEnd_mono (length := extent) (parts := parts) hge; omega)) hh hp

/-- `partition_owner` including its guard: `extent == 0`, `index >= extent`, or `parts == 0` is
the `StructuralInconsistency` error, and otherwise the search over the whole rank range runs. -/
def partitionOwner (index extent parts : ℕ) : Option ℕ :=
  if extent = 0 ∨ extent ≤ index ∨ parts = 0 then none
  else partitionOwnerAux index extent parts 0 parts

/-- The `extent == 0` error branch. -/
theorem partitionOwner_none_of_extent_zero (index parts : ℕ) :
    partitionOwner index 0 parts = none := by simp [partitionOwner]

/-- The `index >= extent` error branch. -/
theorem partitionOwner_none_of_index_ge (index extent parts : ℕ) (h : extent ≤ index) :
    partitionOwner index extent parts = none := by simp [partitionOwner, h]

/-- The `parts == 0` error branch. -/
theorem partitionOwner_none_of_parts_zero (index extent : ℕ) :
    partitionOwner index extent 0 = none := by simp [partitionOwner]

/-- **Correctness.** For a nonempty index range and a nonempty rank range, the search returns a
rank whose floor-rule range contains the index. -/
theorem partitionOwner_spec (index extent parts m : ℕ) (hparts : 0 < parts)
    (hindex : index < extent) (hres : partitionOwner index extent parts = some m) :
    m < parts ∧ partStart extent parts m ≤ index ∧ index < partEnd extent parts m := by
  rw [partitionOwner] at hres
  rw [ite_eq_right (by omega)] at hres
  obtain ⟨-, hlt, hlo, hhi⟩ := partitionOwnerAux_sound index extent parts 0 parts (by omega)
    m hres
  exact ⟨hlt, hlo, hhi⟩

/-- **Uniqueness.** The search returns exactly the rank that `partition_unique_owner` names, so
`partitionOwner` is the owner function and not just some rank whose range happens to contain
the index. -/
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

/-- An empty rank, `local_len = 0`: when one axis extent is zero the box holds no coordinate, so
the remap's destination loop over that rank adds no route. -/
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

/-- **Negative example: `sign = 0` is not injective.** With `extent = 2` both destination indices
read source `0`, so `affine_coordinate`'s `signs[axis] != -1 && signs[axis] != 1` guard is
necessary. -/
theorem affineAxis_zero_sign_not_injective :
    ¬ Function.Injective (fun d : Fin 2 => affineAxis d.val 2 0 0) := by
  intro h
  exact (by decide : (0 : Fin 2) ≠ 1) (@h 0 1 (by decide))

/-- The same collision written out: `affineAxis 0 2 0 0 = affineAxis 1 2 0 0`, a proof the guard
cannot be dropped for `extent ≥ 2`. -/
example : affineAxis 0 2 0 0 = affineAxis 1 2 0 0 := by decide

end PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner
