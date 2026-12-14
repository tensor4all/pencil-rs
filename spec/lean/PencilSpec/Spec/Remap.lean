import Mathlib.Logic.Equiv.Basic

/-!
# First-principles periodic affine remap contract

Defines the implementation-independent mathematical contract of a periodic
affine spatial remap (`destination -> source`) on an N-dimensional grid:

- `affineAxis d extent sign offset = ((sign * d + offset) % extent).toNat`
  for `sign ∈ {1, -1}` and any `offset : ℤ`.
- `affineAxisEquiv` and `affineCoordEquiv`: exact 1-D and N-D bijections.
- `RemapPreservesValues`: value-level contract `dst d = src (map d)`.
- `SameAffineMap` vs `RawOffsetAgreement`: explicitly separates mathematical
  equivalence of maps (offsets congruent modulo `extent`) from collective
  agreement on unnormalized caller arguments (where `0` and `extent` disagree
  across ranks even though they define the same map).

No `i128` bounds, two-stage residue normalization, or binary search appear
here; those belong to `Algorithm.SpatialRemap`.
-/

namespace PencilSpec.Spec.Remap

/-- Pure destination-to-source periodic affine map on one axis. -/
def affineAxis (d extent : ℕ) (sign offset : ℤ) : ℕ :=
  ((sign * d + offset) % extent).toNat

/-- Inverse periodic affine map on one axis (source-to-destination). -/
def affineAxisInv (s extent : ℕ) (sign offset : ℤ) : ℕ :=
  ((sign * ((s : ℤ) - offset)) % extent).toNat

private theorem sign_mul_self (sign y : ℤ) (hs : sign = 1 ∨ sign = -1) :
    sign * (sign * y) = y := by
  rcases hs with rfl | rfl <;> omega

theorem affineAxis_lt (d extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    affineAxis d extent sign offset < extent := by
  unfold affineAxis
  have heZ : (0 : ℤ) < extent := by exact_mod_cast he
  have hnn : 0 ≤ (sign * d + offset) % extent := Int.emod_nonneg _ (by omega)
  have hlt : (sign * d + offset) % extent < extent := Int.emod_lt_of_pos _ heZ
  omega

theorem affineAxisInv_lt (s extent : ℕ) (sign offset : ℤ) (he : 0 < extent) :
    affineAxisInv s extent sign offset < extent := by
  unfold affineAxisInv
  have heZ : (0 : ℤ) < extent := by exact_mod_cast he
  have hnn : 0 ≤ (sign * ((s : ℤ) - offset)) % extent := Int.emod_nonneg _ (by omega)
  have hlt : (sign * ((s : ℤ) - offset)) % extent < extent := Int.emod_lt_of_pos _ heZ
  omega

theorem affineAxis_left_inv (d extent : ℕ) (sign offset : ℤ)
    (he : 0 < extent) (hd : d < extent) (hs : sign = 1 ∨ sign = -1) :
    affineAxisInv (affineAxis d extent sign offset) extent sign offset = d := by
  unfold affineAxisInv affineAxis
  have heZ : (0 : ℤ) < extent := by exact_mod_cast he
  have hnn : 0 ≤ (sign * d + offset) % extent := Int.emod_nonneg _ (by omega)
  rw [Int.toNat_of_nonneg hnn]
  have hsub : ((sign * d + offset) % extent - offset) % extent = (sign * d) % extent := by
    rw [Int.sub_emod, Int.emod_emod, ← Int.sub_emod]
    have : sign * (d : ℤ) + offset - offset = sign * (d : ℤ) := by omega
    rw [this]
  have hmod : (sign * ((sign * d + offset) % extent - offset)) % extent = (d : ℤ) % extent := by
    rw [Int.mul_emod, hsub, ← Int.mul_emod, sign_mul_self sign d hs]
  rw [hmod, Int.emod_eq_of_lt (by omega) (by exact_mod_cast hd)]
  exact Int.toNat_natCast d

theorem affineAxis_right_inv (s extent : ℕ) (sign offset : ℤ)
    (he : 0 < extent) (hs_lt : s < extent) (hs : sign = 1 ∨ sign = -1) :
    affineAxis (affineAxisInv s extent sign offset) extent sign offset = s := by
  unfold affineAxis affineAxisInv
  have heZ : (0 : ℤ) < extent := by exact_mod_cast he
  have hnn : 0 ≤ (sign * ((s : ℤ) - offset)) % extent := Int.emod_nonneg _ (by omega)
  rw [Int.toNat_of_nonneg hnn]
  have hmul : (sign * ((sign * ((s : ℤ) - offset)) % extent)) % extent =
      ((s : ℤ) - offset) % extent := by
    rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod, sign_mul_self sign ((s : ℤ) - offset) hs]
  have hmod : (sign * ((sign * ((s : ℤ) - offset)) % extent) + offset) % extent =
      (s : ℤ) % extent := by
    rw [Int.add_emod, hmul, ← Int.add_emod]
    have : (s : ℤ) - offset + offset = (s : ℤ) := by omega
    rw [this]
  rw [hmod, Int.emod_eq_of_lt (by omega) (by exact_mod_cast hs_lt)]
  exact Int.toNat_natCast s

/-- Per-axis bijection on `Fin extent`. -/
def affineAxisEquiv (extent : ℕ) (sign offset : ℤ)
    (he : 0 < extent) (hs : sign = 1 ∨ sign = -1) : Fin extent ≃ Fin extent where
  toFun d := ⟨affineAxis d.1 extent sign offset, affineAxis_lt d.1 extent sign offset he⟩
  invFun s := ⟨affineAxisInv s.1 extent sign offset, affineAxisInv_lt s.1 extent sign offset he⟩
  left_inv d := Fin.ext (affineAxis_left_inv d.1 extent sign offset he d.2 hs)
  right_inv s := Fin.ext (affineAxis_right_inv s.1 extent sign offset he s.2 hs)

/-- N-dimensional coordinate bijection induced by per-axis affine maps. -/
def affineCoordEquiv {N : ℕ} (extent : Fin N → ℕ) (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < extent a) (hs : ∀ a, sign a = 1 ∨ sign a = -1) :
    (∀ a, Fin (extent a)) ≃ (∀ a, Fin (extent a)) :=
  Equiv.piCongrRight fun a => affineAxisEquiv (extent a) (sign a) (offset a) (he a) (hs a)

/-- N-dimensional periodic affine map on constrained global coordinates
`{ g : Fin N → ℕ // ∀ a, g a < extent a }`. -/
def affineGlobalMap {N : ℕ} (extent : Fin N → ℕ) (sign offset : Fin N → ℤ)
    (he : ∀ a, 0 < extent a)
    (d : { g : Fin N → ℕ // ∀ a, g a < extent a }) :
    { g : Fin N → ℕ // ∀ a, g a < extent a } :=
  ⟨fun a => affineAxis (d.1 a) (extent a) (sign a) (offset a),
   fun a => affineAxis_lt (d.1 a) (extent a) (sign a) (offset a) (he a)⟩

/-- First-principles value preservation for a spatial remap (`dst d = src (map d)`),
with distinct destination and source coordinate types. -/
def RemapPreservesValues {DstCoord SrcCoord Value : Type}
    (map : DstCoord → SrcCoord) (src : SrcCoord → Value) (dst : DstCoord → Value) : Prop :=
  ∀ d, dst d = src (map d)

/-! ## Mathematical map equivalence vs collective raw-argument agreement -/

/-- Two parameter sets define the same mathematical periodic affine map. -/
def SameAffineMap {N : ℕ} (extent : Fin N → ℕ)
    (sign₁ offset₁ sign₂ offset₂ : Fin N → ℤ) : Prop :=
  ∀ a d, d < extent a →
    affineAxis d (extent a) (sign₁ a) (offset₁ a) =
      affineAxis d (extent a) (sign₂ a) (offset₂ a)

/-- Collective raw caller-argument equality (before modular normalization). -/
def RawOffsetAgreement {N : ℕ} (offset₁ offset₂ : Fin N → ℤ) : Prop :=
  offset₁ = offset₂

/-- Offsets `0` and `extent` yield the exact same mathematical map yet disagree
as raw collective arguments. -/
theorem sameMap_not_implies_rawAgreement :
    ∃ (extent : Fin 1 → ℕ) (sign off₁ off₂ : Fin 1 → ℤ),
      (∀ a, 0 < extent a) ∧
      SameAffineMap extent sign off₁ sign off₂ ∧
      ¬ RawOffsetAgreement off₁ off₂ := by
  refine ⟨fun _ => 4, fun _ => 1, fun _ => 0, fun _ => 4, ?_, ?_, ?_⟩
  · intro _; dsimp; decide
  · intro a d _
    simp [affineAxis]
  · intro h
    have h0 : (0 : ℤ) = 4 := congrFun h 0
    exact absurd h0 (by decide)

end PencilSpec.Spec.Remap
