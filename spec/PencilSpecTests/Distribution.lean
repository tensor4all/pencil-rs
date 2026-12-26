import PencilSpecTests.Fixtures

namespace PencilSpecTests.Distribution

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpecTests.Fixtures

/-- Remainder-first partition is balanced yet distinct from `PublicFloorRule` on `(5, 3)`. -/
theorem remFirst_balanced (length parts : ℕ) (hparts : 0 < parts) :
    (remFirstPartition1D length parts hparts).Balanced := by
  intro c₁ _ c₂ _
  change remFirstHi length parts c₁ - remFirstLo length parts c₁ ≤
    remFirstHi length parts c₂ - remFirstLo length parts c₂ + 1
  unfold remFirstHi remFirstLo
  set q := length / parts
  set r := length % parts
  simp only [Nat.add_mul, Nat.one_mul]
  omega

theorem remFirst_ne_publicFloor :
    ¬ PublicFloorRule 5 3 (remFirstLo 5 3) (remFirstHi 5 3) := by
  intro h
  have h0 := (h 0 (by decide)).2
  have : remFirstHi 5 3 0 = 2 := by decide
  have : (5 * (0 + 1)) / 3 = 1 := by decide
  omega

/-- Two-pass MIN+MAX agreement satisfies `CollectiveAgree` without `!value`. -/
theorem minMax_refines_collectiveAgree {ι : Type} (R : Finset ι) (H : R.Nonempty)
    (f : ι → ℕ) :
    CollectiveAgree R f (decide (R.inf' H f = R.sup' H f)) := by
  rw [CollectiveAgree, decide_eq_true_eq]
  refine ⟨fun heq r₁ hr₁ r₂ hr₂ => ?_, fun hall => ?_⟩
  · have := Finset.inf'_le f hr₁; have := Finset.le_sup' f hr₁
    have := Finset.inf'_le f hr₂; have := Finset.le_sup' f hr₂; omega
  · let ⟨r₀, hr₀⟩ := H
    exact le_antisymm (Finset.inf'_le f hr₀) (Finset.le_inf' H f fun r hr => (hall r₀ hr₀ r hr).le)
      |>.trans (le_antisymm (Finset.sup'_le H f fun r hr => (hall r hr r₀ hr₀).le) (Finset.le_sup' f hr₀)).symm

/-! ## Side 2: Defective-implementation counterexamples (Spec is non-vacuous) -/

/-- Overlapping intervals `[0, 2)` and `[1, 3)` fail `Partition1D.unique_owner`. -/
theorem overlap_fails_partition :
    ¬ (∀ i < 3, ∃! c, c < 2 ∧ (if c = 0 then 0 else 1) ≤ i ∧ i < (if c = 0 then 2 else 3)) := by
  intro h
  obtain ⟨c, _, huniq⟩ := h 1 (by decide)
  have h0 : 0 = c := huniq 0 (by decide)
  have h1 : 1 = c := huniq 1 (by decide)
  omega

/-- Gap intervals `[0, 1)` and `[2, 3)` fail `Partition1D.unique_owner`. -/
theorem gap_fails_partition :
    ¬ (∀ i < 3, ∃! c, c < 2 ∧ (if c = 0 then 0 else 2) ≤ i ∧ i < (if c = 0 then 1 else 3)) := by
  intro h
  obtain ⟨c, ⟨_, hlo, hhi⟩, _⟩ := h 1 (by decide)
  by_cases hc0 : c = 0 <;> simp [hc0] at hlo hhi

/-- Zero sign collapses `affineAxis` and fails injectivity on `Fin 2`. -/
theorem zero_sign_not_injective :
    ¬ Function.Injective (fun d : Fin 2 => affineAxis d.1 2 0 0) := by
  intro hinj
  have h : (⟨0, by decide⟩ : Fin 2) = ⟨1, by decide⟩ := hinj (by decide)
  cases h

/-- Exceeding both absolute and relative tolerances violates `SpectrumPlaneAccepted`. -/
theorem bad_spectrum_rejected :
    ¬ SpectrumPlaneAccepted (1 / 1000000 : ℝ) (1 / 10000 : ℝ) (1 / 1000 : ℝ) 1 (1 / 100 : ℝ) := by
  rintro ⟨_, _, _, _, _, h | h⟩ <;> linarith

/-- Duplicate negative-resolved axis and out-of-range axis are rejected by `resolveAxes`. -/
theorem resolveAxes_rejects_dup_and_oob :
    resolveAxes 3 [0, -3] = none ∧ resolveAxes 3 [3] = none := by
  decide

/-- Distributed transpose contract rejects global shape mismatch. -/
theorem transpose_shape_mismatch_rejected :
    let mkDist (n : ℕ) : PencilDist 1 1 :=
      ⟨fun _ => n, fun _ => 1, fun _ => 0, fun _ _ _ => Subsingleton.elim _ _,
        fun _ => allOnRank0 n 1 (by decide)⟩
    ¬ DistributedTransposePreservesValues (mkDist 2) (mkDist 1)
        (fun _ g _ => g 0) (fun _ g _ => g 0)
        (fun _ i => i) (fun _ i => i) 1 :=
  fun h => absurd (congrFun h.1 0) (by decide)

/-- Non-ascending axes `[1, 0]` on `[8, 6]` require real axis `0` (`[5, 6]`), rejecting axis `1`. -/
theorem rfftn_non_ascending_axes_real_axis :
    let inShape : Fin 2 → ℕ := twoRank 8 6
    let goodOut : Fin 2 → ℕ := twoRank 5 6
    let badOut : Fin 2 → ℕ := twoRank 8 4
    RfftnRequestValid 2 inShape [1, 0] none ⟨0, by decide⟩ goodOut ∧
    ¬ RfftnRequestValid 2 inShape [1, 0] none ⟨1, by decide⟩ badOut := by
  refine ⟨⟨rfl, [1, 0], by decide, by decide, rfl, by decide, fun a => by fin_cases a <;> decide⟩, ?_⟩
  rintro ⟨_, resolved, _, hres, hlast, _, _⟩
  cases Option.some.inj ((by decide : resolveAxes 2 [1, 0] = some [1, 0]).symm.trans hres)
  simp at hlast

end PencilSpecTests.Distribution
