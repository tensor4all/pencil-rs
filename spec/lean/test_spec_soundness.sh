#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"

echo "Running two-sided Spec soundness tests (alternative witnesses + counterexamples)..."
SOUNDNESS_LOG="$(mktemp "${TMPDIR:-/tmp}/pencil-spec-soundness.XXXXXX")"
trap 'rm -f -- "$SOUNDNESS_LOG"' EXIT
lake env lean --stdin <<'LEAN' 2>&1 | tee "$SOUNDNESS_LOG"
-- Import ONLY PencilSpec.Spec.* (never Algorithm or Impl) to prove Spec contracts
-- are both realizable by alternative implementations and non-vacuous on defects.
import PencilSpec.Spec.Distribution
import PencilSpec.Spec.Remap
import PencilSpec.Spec.Transpose
import PencilSpec.Spec.Collectives
import PencilSpec.Spec.ArrayOps
import PencilSpec.Spec.Protocol
import PencilSpec.Spec.Fft
import PencilSpec.Spec.R2cNd
import PencilSpec.Spec.FftApi
import Mathlib.Tactic.FinCases
import PencilSpec.Spec.CollectiveOperationContract
import PencilSpec.Spec.P2pTransposeContract
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith
import Lean

namespace SpecSoundnessTests

open PencilSpec.Spec.Distribution
open PencilSpec.Spec.Remap
open PencilSpec.Spec.Transpose
open PencilSpec.Spec.Collectives
open PencilSpec.Spec.FftApi

/-! ## Side 1: Alternative valid implementations (Spec is not over-specified) -/

/-- Alternative 1-D partition: remainder-first block distribution
(`q + 1` on the first `r` ranks, `q` on the rest). -/
def remFirstLo (length parts c : ℕ) : ℕ :=
  c * (length / parts) + min c (length % parts)

def remFirstHi (length parts c : ℕ) : ℕ :=
  remFirstLo length parts (c + 1)

theorem remFirstLo_le_hi (length parts c : ℕ) :
    remFirstLo length parts c ≤ remFirstHi length parts c := by
  unfold remFirstHi remFirstLo
  have : min c (length % parts) ≤ min (c + 1) (length % parts) :=
    min_le_min_right _ (Nat.le_succ c)
  have hmul : c * (length / parts) ≤ (c + 1) * (length / parts) :=
    Nat.mul_le_mul_right _ (Nat.le_succ c)
  omega

theorem remFirstLo_mono (length parts : ℕ) : Monotone (remFirstLo length parts) := by
  intro a b hab
  unfold remFirstLo
  have h1 : a * (length / parts) ≤ b * (length / parts) := Nat.mul_le_mul_right _ hab
  have h2 : min a (length % parts) ≤ min b (length % parts) := min_le_min_right _ hab
  omega

theorem remFirstLo_parts (length parts : ℕ) (hparts : 0 < parts) :
    remFirstLo length parts parts = length := by
  unfold remFirstLo
  have hmod : length % parts < parts := Nat.mod_lt length hparts
  rw [min_eq_right (Nat.le_of_lt hmod)]
  exact Nat.div_add_mod length parts

theorem remFirstHi_le_length (length parts c : ℕ) (hparts : 0 < parts) (hc : c < parts) :
    remFirstHi length parts c ≤ length := by
  calc remFirstHi length parts c
      = remFirstLo length parts (c + 1) := rfl
    _ ≤ remFirstLo length parts parts := remFirstLo_mono length parts (Nat.succ_le_of_lt hc)
    _ = length := remFirstLo_parts length parts hparts

/-- Remainder-first partition satisfies `Spec.Distribution.Partition1D`. -/
def remFirstPartition1D (length parts : ℕ) (hparts : 0 < parts) :
    Partition1D length parts where
  lo := remFirstLo length parts
  hi := remFirstHi length parts
  lo_le_hi c _ := remFirstLo_le_hi length parts c
  hi_le_length c hc := remFirstHi_le_length length parts c hparts hc
  unique_owner i hi := by
    set q := length / parts
    set r := length % parts
    have hr : r < parts := Nat.mod_lt length hparts
    have hdiv : parts * q + r = length := Nat.div_add_mod length parts
    by_cases hlow : i < r * (q + 1)
    · have hq1 : 0 < q + 1 := Nat.succ_pos q
      set c := i / (q + 1)
      have hc_r : c < r := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
      have hc_p : c < parts := lt_trans hc_r hr
      have hlo : remFirstLo length parts c = c * (q + 1) := by
        unfold remFirstLo
        rw [min_eq_left (Nat.le_of_lt hc_r)]
        change c * q + c = c * (q + 1)
        rw [Nat.mul_add, Nat.mul_one]
      have hhi : remFirstHi length parts c = (c + 1) * (q + 1) := by
        unfold remFirstHi remFirstLo
        rw [min_eq_left (Nat.succ_le_of_lt hc_r)]
        change (c + 1) * q + (c + 1) = (c + 1) * (q + 1)
        rw [Nat.mul_add, Nat.mul_one]
      have hbounds : c * (q + 1) ≤ i ∧ i < (c + 1) * (q + 1) := by
        have hdm : (q + 1) * c + i % (q + 1) = i := Nat.div_add_mod i (q + 1)
        have hmod : i % (q + 1) < q + 1 := Nat.mod_lt i hq1
        have hcomm : c * (q + 1) = (q + 1) * c := Nat.mul_comm _ _
        have hnext : (c + 1) * (q + 1) = (q + 1) * c + (q + 1) := by
          rw [Nat.add_mul, Nat.one_mul, hcomm]
        omega
      refine ⟨c, ⟨hc_p, hlo ▸ hbounds.1, hhi ▸ hbounds.2⟩, ?_⟩
      intro c' ⟨_, hlo', hhi'⟩
      by_contra hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · have hle : remFirstHi length parts c' ≤ remFirstLo length parts c :=
          remFirstLo_mono length parts (Nat.succ_le_of_lt hlt)
        omega
      · have hle : remFirstHi length parts c ≤ remFirstLo length parts c' :=
          remFirstLo_mono length parts (Nat.succ_le_of_lt hgt)
        omega
    · have hqpos : 0 < q := by
        by_contra hq0
        have hq : q = 0 := Nat.eq_zero_of_not_pos hq0
        rw [hq] at hdiv hlow
        omega
      set d := (i - r * (q + 1)) / q
      set c := r + d
      have hrem_lt : i - r * (q + 1) < (parts - r) * q := by
        have htot : r * (q + 1) + (parts - r) * q = parts * q + r := by
          rw [Nat.mul_add, Nat.mul_one, Nat.sub_mul]
          have : r * q ≤ parts * q := Nat.mul_le_mul_right q (Nat.le_of_lt hr)
          omega
        omega
      have hdiv_lt : d < parts - r :=
        Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm q (parts - r)]; exact hrem_lt)
      have hc_p : c < parts := by
        change r + d < parts
        omega
      have hlo : remFirstLo length parts c = r * (q + 1) + d * q := by
        unfold remFirstLo
        rw [min_eq_right (Nat.le_add_right r d)]
        change (r + d) * q + r = r * (q + 1) + d * q
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_one]
        omega
      have hhi : remFirstHi length parts c = r * (q + 1) + (d + 1) * q := by
        unfold remFirstHi remFirstLo
        rw [min_eq_right (Nat.le_succ_of_le (Nat.le_add_right r d))]
        change (r + d + 1) * q + r = r * (q + 1) + (d + 1) * q
        rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.mul_add, Nat.mul_one]
        omega
      have hbounds : r * (q + 1) + d * q ≤ i ∧ i < r * (q + 1) + (d + 1) * q := by
        have hdm : q * d + (i - r * (q + 1)) % q = i - r * (q + 1) :=
          Nat.div_add_mod (i - r * (q + 1)) q
        have hmod : (i - r * (q + 1)) % q < q := Nat.mod_lt _ hqpos
        have hcomm : d * q = q * d := Nat.mul_comm _ _
        have hnext : (d + 1) * q = q * d + q := by
          rw [Nat.add_mul, Nat.one_mul, hcomm]
        omega
      refine ⟨c, ⟨hc_p, hlo ▸ hbounds.1, hhi ▸ hbounds.2⟩, ?_⟩
      intro c' ⟨_, hlo', hhi'⟩
      by_contra hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · have hle : remFirstHi length parts c' ≤ remFirstLo length parts c :=
          remFirstLo_mono length parts (Nat.succ_le_of_lt hlt)
        omega
      · have hle : remFirstHi length parts c ≤ remFirstLo length parts c' :=
          remFirstLo_mono length parts (Nat.succ_le_of_lt hgt)
        omega

/-- Remainder-first partition is balanced yet distinct from `PublicFloorRule`
on `(length = 5, parts = 3)`. -/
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

/-- Unbalanced all-on-rank-0 partition also satisfies `Partition1D`
(showing `Balanced` is intentionally not required by `Partition1D`). -/
def allOnRank0 (length parts : ℕ) (hparts : 0 < parts) :
    Partition1D length parts where
  lo c := if c = 0 then 0 else length
  hi _ := length
  lo_le_hi c _ := by split <;> omega
  hi_le_length _ _ := le_refl _
  unique_owner i hi := by
    refine ⟨0, ⟨hparts, by simp, hi⟩, ?_⟩
    intro c ⟨_, hlo, hhi⟩
    by_cases hc : c = 0
    · exact hc
    · simp [hc] at hlo
      omega

/-- Row-major 2-D bijection satisfies `LocalStorageLayout` (not over-specified
to column-major). -/
def rowMajor2D (m n : ℕ) : LocalStorageLayout (Fin m × Fin n) (m * n) 1 where
  slot :=
    (finProdFinEquiv (m := m) (n := n)).trans
      (Equiv.cast (by simp))

/-- Two-pass MIN+MAX agreement satisfies `CollectiveAgree` without using
complemented-MAX (`!value`). -/
theorem minMax_refines_collectiveAgree {ι : Type} (R : Finset ι) (H : R.Nonempty)
    (f : ι → ℕ) :
    CollectiveAgree R f (decide (R.inf' H f = R.sup' H f)) := by
  rw [CollectiveAgree, decide_eq_true_eq]
  constructor
  · intro heq r₁ hr₁ r₂ hr₂
    have hle₁ : R.inf' H f ≤ f r₁ := Finset.inf'_le f hr₁
    have hge₁ : f r₁ ≤ R.sup' H f := Finset.le_sup' f hr₁
    have hle₂ : R.inf' H f ≤ f r₂ := Finset.inf'_le f hr₂
    have hge₂ : f r₂ ≤ R.sup' H f := Finset.le_sup' f hr₂
    omega
  · intro hall
    have ⟨r₀, hr₀⟩ := H
    have hinf : R.inf' H f = f r₀ := by
      apply le_antisymm (Finset.inf'_le f hr₀)
      exact Finset.le_inf' H f (fun r hr => le_of_eq (hall r₀ hr₀ r hr))
    have hsup : R.sup' H f = f r₀ := by
      apply le_antisymm _ (Finset.le_sup' f hr₀)
      exact Finset.sup'_le H f (fun r hr => le_of_eq (hall r hr r₀ hr₀))
    rw [hinf, hsup]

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

/-- Distributed transpose contract rejects global shape mismatch (e.g., length 2
truncated to length 1). -/
theorem transpose_shape_mismatch_rejected :
    let part2 : Partition1D 2 1 := allOnRank0 2 1 (by decide)
    let part1 : Partition1D 1 1 := allOnRank0 1 1 (by decide)
    let PS : PencilDist 1 1 := {
      globalShape := fun _ => 2
      grid := fun _ => 1
      decomp := fun _ => 0
      decomp_inj := fun _ _ _ => Subsingleton.elim _ _
      axisPart := fun _ => part2
    }
    let PD : PencilDist 1 1 := {
      globalShape := fun _ => 1
      grid := fun _ => 1
      decomp := fun _ => 0
      decomp_inj := fun _ _ _ => Subsingleton.elim _ _
      axisPart := fun _ => part1
    }
    ¬ DistributedTransposePreservesValues PS PD
        (fun _ g _ => g 0) (fun _ g _ => g 0)
        (fun _ i => i) (fun _ i => i) 1 := by
  intro part2 part1 PS PD h
  have h0 : (2 : ℕ) = 1 := congrFun h.1 0
  omega

/-- For non-ascending axes `[1, 0]` on a 2-D `[8, 6]` array, the real axis MUST
be the last listed axis (`0`, giving output shape `[5, 6]`), and choosing axis
`1` (`[8, 4]`) is rejected by `RfftnRequestValid`. -/
theorem rfftn_non_ascending_axes_real_axis :
    let inShape : Fin 2 → ℕ := fun a => if a.1 = 0 then 8 else 6
    let goodOut : Fin 2 → ℕ := fun a => if a.1 = 0 then 5 else 6
    let badOut : Fin 2 → ℕ := fun a => if a.1 = 0 then 8 else 4
    RfftnRequestValid 2 inShape [1, 0] none ⟨0, by decide⟩ goodOut ∧
    ¬ RfftnRequestValid 2 inShape [1, 0] none ⟨1, by decide⟩ badOut := by
  intro inShape goodOut badOut
  constructor
  · refine ⟨rfl, [⟨1, by decide⟩, ⟨0, by decide⟩], by decide, by decide, rfl, by decide, ?_⟩
    intro a
    fin_cases a <;> decide
  · rintro ⟨_, resolved, hne, hres, hlast, _, _⟩
    have hEq : resolved = [⟨1, by decide⟩, ⟨0, by decide⟩] := by
      have hcalc : resolveAxes 2 [1, 0] = some [⟨1, by decide⟩, ⟨0, by decide⟩] := by decide
      rw [hcalc] at hres
      exact Option.some.inj hres.symm
    subst hEq
    simp at hlast

section ProtocolContracts

open PencilSpec.Spec.CollectiveOperationContract

theorem metadata_first_call : (contract 2).Reachable (commit 2 1) :=
  (contract 2).advance ((contract 2).initial rfl) (Step.admitAndCommitAll 1)

theorem rejected_retry : (contract 2).Reachable (fresh 2 2) := by
  have rejected : (contract 2).Reachable (reject 2 1) :=
    (contract 2).advance ((contract 2).initial rfl) (Step.rejectCall 1)
  exact (contract 2).advance rejected (Step.retryAfterRejection 1)

theorem no_retry_after_success : ¬ (contract 2).Allowed (commit 2 1) (fresh 2 2) := by
  rintro (step | same)
  · change Step _ _ at step
    generalize ha : commit 2 1 = a at step
    generalize hb : fresh 2 2 = b at step
    cases step with
    | work h => rw [← ha] at h; obtain ⟨_, _, r, hr⟩ := h.active; contradiction
    | activate h _ => rw [← ha] at h; obtain ⟨_, _, r, hr⟩ := h; contradiction
    | _ => simp [fresh, commit, reject] at ha
  · exact absurd (congrArg State.epoch same) (by decide)

end ProtocolContracts

section IdlePeer

open PencilSpec.Spec.P2pTransposeContract

private def idle : Input 1 := ⟨fun _ => true, fun _ => true, fun _ => false, fun _ => false⟩

/-- A rank with no peers can complete without starting transport. -/
theorem idle_peer_success : ∃ s, (contract idle).Reachable s ∧ s.started = false ∧
    (s.rank 0).outcome = .ok ∧ (s.rank 0).returned = true := by
  have ok : Admitted idle := fun _ => ⟨rfl, rfl⟩
  have init := (contract idle).initial (s := initial 1) ⟨by simp [idle], rfl⟩
  have recv := (contract idle).advance init (Step.receive 0 ok (by simp [idle]) rfl rfl)
  have cb := (contract idle).advance recv (Step.callback 0 .ok ok rfl rfl rfl rfl rfl)
  have done := (contract idle).advance cb (Step.complete ok
    (by intro r; have : r = 0 := Subsingleton.elim _ _; subst r; exact ⟨rfl, rfl⟩)
    (by intro r; have : r = 0 := Subsingleton.elim _ _; subst r; exact ⟨rfl, rfl, rfl⟩))
  refine ⟨_, done, rfl, ?_, rfl⟩
  simp [finish, result, change, initial, idle, Subsingleton.elim (α := Fin 1) _ 0]

theorem no_early_callback (t : State 1) (ran : (t.rank 0).cbDone = true) :
    ¬ (contract idle).Allowed (initial 1) t := by
  rintro (step | rfl)
  · change Step _ _ _ at step
    generalize ha : initial 1 = a at step
    cases step <;> subst a <;> simp [initial, finish, change, Function.update_apply] at *
    split at ran <;> contradiction
  · contradiction

end IdlePeer

section ArrayOps
open PencilSpec.Spec.ArrayOps

theorem extra_digits :
    (extraEquiv [2, 3] ⟨[1, 2], .cons (by decide) (.cons (by decide) .nil)⟩).val = 5 ∧
    extraColMajor [2, 3] [0, 1] ≠ 1 ∧ ¬ ValidExtra [0] [0] := by
  rw [extraEquiv_val]
  exact ⟨rfl, by decide, fun h => Nat.not_lt_zero _ (List.forall₂_cons.mp h).1⟩

private def square : PencilDist 2 1 where
  globalShape _ := 2
  grid _ := 2
  decomp _ := 0
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := allOnRank0 2 2 (by decide)

private def originRank : Fin 1 → ℕ := fun _ => 0

private def squarePoint (x y : Fin 2) : Spatial square originRank :=
  ⟨fun a => if a = 0 then x.val else y.val, fun _ => Nat.zero_lt_succ 1,
    fun _ => by dsimp only; split <;> exact Fin.isLt _, fun _ => ⟨Nat.zero_le _, x.isLt⟩⟩

private def physical : Spatial square originRank ≃ Fin 4 :=
  let axes : Spatial square originRank ≃ Fin 2 × Fin 2 := {
    toFun g := (⟨g.val 1, g.property.2.1 1⟩, ⟨g.val 0, g.property.2.1 0⟩)
    invFun p := squarePoint p.2 p.1
    left_inv g := by ext i; fin_cases i <;> rfl
    right_inv _ := rfl }
  axes.trans finProdFinEquiv

theorem spatial_order : PublicSpatialLayoutContract (Equiv.refl _) physical := by
  refine ⟨fun _ => 0, fun _ => 2, fun _ => ⟨rfl, rfl⟩, fun _ _ => ⟨rfl, rfl⟩,
    extraColMajor [2, 2], fun _ _ => rfl, fun g => ?_⟩
  refine ⟨.cons (g.property.2.1 0) (.cons (g.property.2.1 1) .nil), ?_⟩
  change g.val 0 + 2 * g.val 1 = extraColMajor [2, 2] [g.val 0, g.val 1]
  simp [extraColMajor]

theorem wrong_spatial_order : ¬ PublicSpatialLayoutContract (Equiv.swap 0 1) physical := by
  rintro ⟨lo, size, decomp, free, offset, hoff, h⟩
  have hlo : lo 0 = 0 := (decomp 0).1
  have hs : size 1 = 2 := (free 1 (fun _ => by exact Fin.zero_ne_one)).2
  obtain ⟨valid, heq⟩ := h (squarePoint 1 0)
  rw [hoff _ valid] at heq
  have one : (physical (squarePoint 1 0)).val = 1 := rfl
  rw [one] at heq
  simp [List.ofFn_succ, squarePoint, hlo, hs] at heq

theorem grid_duplicate_values :
    LocalGridContract physical (fun _ => 2) (fun _ _ => 7) (some fun _ _ => 7) ∧
    ¬ LocalGridContract physical (fun _ => 1) (fun _ _ => 7) (some fun _ _ => 7) := by
  constructor
  · exact ⟨iff_of_false (by simp) (fun h => h rfl), by intro _ h; cases h; intros; rfl⟩
  · intro h
    have := h.1.mpr (fun heq => by have := congrFun heq 0; exact absurd this (by decide))
    contradiction

theorem lookup_owned_and_remote :
    ∃ L : LocalStorageLayout (Point square originRank []) 4 [].prod,
      StorageFactorization physical L ∧
      (∃ lookup, LocalLookupContract L (fun _ => 7) lookup ∧
        lookup (squarePoint 0 1).val [] = some 7) ∧
      ¬ LocalLookupContract L (fun _ => 7) (fun _ _ => some 7) := by
  classical
  obtain ⟨L, hL⟩ := factoredLayout_exists physical []
  refine ⟨L, hL, ⟨fun g e => if square.Owns originRank g ∧ ValidExtra [] e then some 7 else none,
    ?_, ite_eq_left ⟨(squarePoint 0 1).property, .nil⟩⟩, ?_⟩
  · intro g e v
    dsimp only
    split <;> simp_all [eq_comm]
  · intro h
    obtain ⟨bad, _⟩ := (h (fun _ => 2) [] 7).mp rfl
    exact (Nat.lt_irrefl 2) (bad.1.2.1 0)

theorem remote_valid_point :
    let other : Fin 1 → ℕ := fun _ => 1
    ∀ (L : LocalStorageLayout (Point square other []) 0 [].prod) (buf : Fin (0 * [].prod) → ℕ),
      ¬ LocalLookupContract L buf (fun _ _ => some 7) := by
  intro other L buf h
  obtain ⟨bad, _⟩ := (h (squarePoint 0 0).val [] 7).mp rfl
  exact absurd (bad.1.2.2 0).1 (by decide)

theorem external_view : ExternalViewLenContract 2 [3] 6 true ∧
    ¬ ExternalViewLenContract 2 [3] 7 true :=
  ⟨⟨fun _ => rfl, fun _ => rfl⟩, fun h => absurd (h.mp rfl) (by decide)⟩

theorem shared_order : ∃ L lookup,
    PublicLocalAccess (shape := []) (Equiv.refl _) physical L (fun _ => 7) lookup
      (fun _ => 2) (fun _ _ => 7) (some fun _ _ => 7) ∧
    ¬ PublicLocalAccess (Equiv.swap 0 1) physical L (fun _ => 7) lookup
      (fun _ => 2) (fun _ _ => 7) (some fun _ _ => 7) := by
  obtain ⟨L, slots, ⟨lookup, reads, _⟩, _⟩ := lookup_owned_and_remote
  exact ⟨L, lookup, ⟨spatial_order, slots, reads, grid_duplicate_values.1⟩,
    fun bad => wrong_spatial_order bad.spatial⟩

theorem wrong_grid_order :
    let swapped := physical.trans (Equiv.swap 1 2)
    let entries := fun i => (swapped.symm i).val
    LocalGridContract swapped (fun _ => 2) (fun _ j => j) (some entries) ∧
    ∃ L lookup, StorageFactorization (shape := []) physical L ∧
      LocalLookupContract L (fun _ => 7) lookup ∧
      ¬ PublicLocalAccess (Equiv.refl _) physical L (fun _ => 7) lookup
        (fun _ => 2) (fun _ j => j) (some entries) := by
  intro swapped entries
  obtain ⟨L, slots, ⟨lookup, reads, _⟩, _⟩ := lookup_owned_and_remote
  refine ⟨⟨iff_of_false (by simp) (fun h => h rfl), by intro _ h; cases h; intros; rfl⟩,
    L, lookup, slots, reads, ?_⟩
  intro bad
  have impossible : 0 = 1 := bad.entries.2 entries rfl 1 0
  contradiction

theorem view_write_slot :
    let p : Point square originRank [] := ⟨((squarePoint 0 1).val, []),
      (squarePoint 0 1).property, .nil⟩
    ∃ L : LocalStorageLayout (Point square originRank []) 4 [].prod,
      MutableViewWrite L p (fun _ => 0) (fun j => if j.val = 2 then 9 else 0) 9 ∧
      ¬ MutableViewWrite L p (fun _ => 0) (fun _ => 0) 9 := by
  intro p
  obtain ⟨L, slots⟩ := factoredLayout_exists physical []
  have hs : L.slot p = (⟨2, by decide⟩ : Fin (4 * [].prod)) := Fin.ext (slots p)
  refine ⟨L, ?_, ?_⟩
  · rw [MutableViewWrite, hs]
    funext j; fin_cases j <;> rfl
  · intro h
    have bad := congrFun h (L.slot p)
    rw [Function.update_self] at bad
    contradiction

variable {N M k : ℕ} (R : ManyRegistry N M k) (i : Fin k) (b : Buffer R ℕ)

theorem overwrite_after_poison :
    ∃ b', ManyStep R (.write .overwriteWith i (fun _ => 7)) .ok (.poisoned, b) (.valid i, b') ∧
      ∀ j, j.val < R.activeLen i → b' j = 7 := by
  obtain ⟨b', step⟩ := many_poisoned_recoverable_by_overwrite R b i (fun _ => 7)
  refine ⟨b', step, ?_⟩
  cases step with
  | write _ hw => intro j hj; rw [hw j, dite_eq_left hj]

theorem write_lifecycle :
    (manySystem R (α := ℕ)).Reachable (.poisoned, b) ∧
    ¬ (manySystem R).Allowed (.poisoned, b) (.writing ⟨0, R.nonempty⟩, b) := by
  let a : Fin k := ⟨0, R.nonempty⟩
  have start : (manySystem R).Reachable (.valid a, b) := (manySystem R).initial ⟨a, rfl⟩
  have guard : (manySystem R).Reachable (.writing a, b) :=
    (manySystem R).advance start ⟨_, _, .beginWrite⟩
  exact ⟨(manySystem R).advance guard ⟨_, _, .abort⟩, many_poisoned_cannot_begin R b b a⟩

theorem cannot_commit_poison : ¬ ManyStep R (.write .commitInPlaceWrite i (fun _ => 7))
    .ok (.poisoned, b) (.valid i, b) := many_poisoned_rejects_commit R b i _ _ _

theorem poison_access (out t) :
    ManyStep R .intoStorage .ok (.poisoned, b) (.poisoned, b) ∧
    ¬ ManyStep R .intoParts out (.poisoned, b) t ∧
    ¬ ManyStep R .activePencil out (.poisoned, b) t := by
  refine ⟨.intoStorage trivial, ?_, ?_⟩ <;> intro step <;> cases step

theorem writing_excludes_access (t : Many R ℕ) :
    ¬ ManyStep R .intoStorage .ok (.writing i, b) t ∧
    ¬ ManyStep R .findLayoutFail .preflightError (.writing i, b) t ∧
    ¬ ManyStep R (.overwriteWithErrOrUnwind i) .errorOrUnwind (.writing i, b) t := by
  refine ⟨?_, ?_, ?_⟩ <;> intro step <;> cases step <;> assumption

theorem layout_failure (a : Fin k) :
    ManyStep R .findLayoutFail .preflightError (.valid a, b) (.valid a, b) ∧
    ∀ t, ManyStep R .findLayoutFail .preflightError (.valid a, b) t → t = (.valid a, b) := by
  refine ⟨.findLayoutFail trivial, ?_⟩
  intro t step; cases step; rfl

theorem corrupted_tail (j : Fin R.storageLen) (hj : R.activeLen i ≤ j.val) :
    ¬ ManyStep R (.write .overwriteWith i (fun _ => 1)) .ok
      (.poisoned, fun _ => 0) (.valid i, fun _ => 1) := by
  intro step
  exact Nat.one_ne_zero (many_write_preserves_tail R step j hj)

/-- A second, balanced layout owns only the first row on rank zero. -/
private def half : PencilDist 2 1 where
  globalShape _ := 2
  grid _ := 2
  decomp _ := 1
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := remFirstPartition1D 2 2 (by decide)

private def firstRow : Spatial half originRank ≃ Fin 2 where
  toFun g := ⟨g.val 0, g.property.2.1 0⟩
  invFun x := ⟨fun a => if a = 0 then x.val else 0, fun _ => Nat.zero_lt_succ 1,
    fun _ => by dsimp only; split; exact x.isLt; exact Nat.zero_lt_succ 1,
    fun _ => ⟨Nat.zero_le _, Nat.zero_lt_succ 0⟩⟩
  left_inv g := by
    have hy : g.val 1 < 1 := (g.property.2.2 0).2
    ext a; fin_cases a
    · rfl
    · exact (Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ hy)).symm
  right_inv _ := rfl

private def registry : ManyRegistry 2 1 2 where
  nonempty := by decide
  layouts i := ⟨0, if i = 0 then square else half, Equiv.refl _⟩
  shared i j := by fin_cases i <;> fin_cases j <;> exact ⟨rfl, rfl, rfl⟩
  distinct := by
    intro i j h
    have heq := congrFun (congrArg Prod.fst h) 0
    fin_cases i <;> fin_cases j <;> first | rfl | exact absurd heq (by decide)
  coord := originRank
  valid i := by fin_cases i <;> exact fun _ => Nat.zero_lt_succ 1
  localLen i := if i = 0 then 4 else 2
  spatial i := by
    by_cases h : i = 0
    · simpa only [h, ↓reduceIte] using physical
    · simpa only [h, ↓reduceIte] using firstRow
  extraShape := []
  capacity := 8
  fits := by apply Finset.sup_le; intro i _; fin_cases i <;> decide

theorem concrete_tail :
    ¬ ManyStep registry (.write .overwriteWith 1 (fun _ => 1)) .ok
      (.poisoned, fun _ => 0) (.valid 1, fun _ => 1) := by
  have h : 4 ≤ registry.storageLen := registry.activeLen_le 0
  exact corrupted_tail registry 1 ⟨2, by omega⟩ (le_refl 2)

theorem failed_overwrite_tail :
    let failed := fun after => ManyStep registry (.overwriteWithErrOrUnwind 1) .errorOrUnwind
      (.valid 0, fun _ => 0) (.poisoned, after)
    failed (fun j => if j.val < 2 then 1 else 0) ∧ ¬ failed (fun _ => 1) := by
  intro failed
  have h : 4 ≤ registry.storageLen := registry.activeLen_le 0
  constructor
  · refine .failedOverwrite trivial ?_
    intro j hj; exact ite_eq_right (not_lt.mpr hj)
  · intro step
    cases step with
    | failedOverwrite _ tail => exact Nat.one_ne_zero (tail ⟨2, by omega⟩ (le_refl 2))

private def operand (id : ℕ) (shape : List ℕ) : Operand 2 1 :=
  ⟨⟨id, square, Equiv.refl _⟩, shape⟩

theorem broadcast_empty : BroadcastCompatible [1] [0] ∧ ¬ BroadcastCompatible [0] [1] := by
  exact ⟨.cons (.inr rfl) .nil, fun h => absurd (List.forall₂_cons.mp h).1 (by decide)⟩

theorem left_cannot_broadcast : ¬ InPlaceLeft (operand 0 [1]) (operand 0 [2]) := by
  intro h; exact absurd h.2 (by decide)

private def mismatches (i : Fin 2) := if i = 0 then operand 0 [3] else operand 1 [2]

theorem pointwise_priority :
    validationError .layoutsFirst mismatches (operand 0 [2]) = some (.layout none) ∧
    validationError (.perInput 1) mismatches (operand 0 [2]) = some (.extent (some 1) 0 3 2) ∧
    validationError (.perInput 0) mismatches (operand 0 [2]) ≠ none := by
  simp [validationError, List.finRange_succ, List.findSome?, mismatches, SameLayout, operand]
  exact ⟨rfl, (by intro h; cases h)⟩

theorem indexed_rhs : PublicPointwiseOrder .three true 2 (.perInput 1) ∧
    ¬ PublicPointwiseOrder .three true 2 (.perInput 0) ∧
    PublicPointwiseOrder .many true 2 (.perInput 0) ∧
    validationError (.perInput 0) (k := 0) Fin.elim0 (operand 0 []) = some .emptyInputs :=
  ⟨.threeInPlace, (by intro h; cases h), .many, rfl⟩

theorem pointwise_values :
    PointwiseContract (A := fun _ : Fin 1 => ℕ) .many (.perInput 0) (fun _ => operand 0 [1])
      (operand 0 [2]) none originRank (fun _ _ e => e.headD 9) (fun _ xs => xs 0 + 1)
      (fun _ _ => 5) (fun _ _ => 1) none := by
  refine ⟨.many, by simp, ?_, by decide, fun _ => ⟨?_, .cons (.inr rfl) .nil⟩, ?_⟩
  · simp [validationError, List.finRange_succ, SameLayout, operand]
    rfl
  · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  · intro g _ e he
    cases he with | cons _ _ => rfl

private def inPlaceSum (v : ℕ) : Prop :=
  PointwiseContract (A := fun _ : Fin 1 => ℕ) .two .layoutsFirst (fun _ => operand 0 [])
    (operand 0 []) (some (operand 0 [])) originRank (fun _ _ _ => 3)
    (fun old xs => old.getD 0 + xs 0) (fun _ _ => 5) (fun _ _ => v) none

theorem old_left_value : inPlaceSum 8 ∧ ¬ inPlaceSum 3 := by
  constructor
  · refine ⟨.twoInPlace, ?_, ?_, by decide, fun _ => ⟨?_, .nil⟩, fun _ _ _ _ => rfl⟩
    · intro l h; cases h; exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, rfl⟩
    · simp [validationError, List.finRange_succ, SameLayout, operand]; rfl
    · exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  · intro h
    have bad : 3 = 8 := h.2.2.2.2.2 _ (squarePoint 0 0).property [] .nil
    contradiction

theorem invalid_layout_preserves_output :
    ¬ PointwiseContract (A := fun _ : Fin 1 => ℕ) .many (.perInput 0) (fun _ => operand 1 [2])
      (operand 0 [2]) none originRank (fun _ _ _ => 1) (fun _ xs => xs 0)
      (fun _ _ => 5) (fun _ _ => 1) (some (.layout (some 0))) := by
  intro h
  have heq : (fun _ : Fin 2 → ℕ => fun _ : List ℕ => 1) = (fun _ _ => 5) := h.2.2.2
  exact absurd (congrFun (congrFun heq (fun _ => 0)) []) (by decide)

theorem norm_precedence : normEdge ⟨true, true, false⟩ = .nan ∧
    normEdge ⟨true, true, false⟩ ≠ .posInf ∧ normEdge ⟨false, true, false⟩ = .posInf ∧
    normEdge ⟨false, false, true⟩ = .zero ∧ normEdge ⟨false, false, false⟩ = .finitePos :=
  ⟨rfl, (by intro h; cases h), rfl, rfl, rfl⟩

theorem norm_preflight :
    NormContract (.error 3) ⟨false, false, true⟩ (fun _ : ℕ => 0) [[], []]
      (fun _ => .error 3) ∧
    ¬ NormContract (.error 3) ⟨false, false, true⟩ (fun _ : ℕ => 0) [[], []]
      (fun _ => .ok (.zero, some 0)) := by
  exact ⟨⟨by simp, fun _ => rfl⟩, fun h => by cases h.2 0⟩

theorem finite_norm :
    let valid := fun zero edge (value : ℝ) =>
      NormContract (Err := Unit) (.ok ()) ⟨false, false, zero⟩ realSquare [[2], []]
        (fun _ => .ok (edge, some value))
    valid false .finitePos 2 ∧ ¬ valid false .finitePos 4 ∧ ¬ valid true .zero 0 := by
  intro valid
  have h : normSq realSquare [[2], []] = realSquare 2 := by
    simp [normSq, foldShards, foldMonoid]
  have hn : finiteNorm realSquare [[2], []] = 2 := by
    rw [finiteNorm, h]; exact Real.sqrt_sq (by norm_num)
  have nz : normSq realSquare [[2], []] ≠ 0 := by
    intro hz; simp [finiteNorm, hz] at hn
  refine ⟨⟨fun _ _ _ => by simp [nz], fun _ => ?_⟩, ?_, ?_⟩
  · simp [normEdge, hn]; rfl
  · intro bad
    have heq := bad.2 0
    norm_num [normEdge, hn, Except.map] at heq
  · intro bad
    exact nz ((bad.1 rfl rfl rfl).mp rfl)

theorem rank_ordered_map :
    MapReduceContract (Err := Unit) (.ok ()) (fun x => [x]) (· ++ ·) [] [[1], [2]]
      (fun _ => .ok [1, 2]) ∧
    ¬ MapReduceContract (Err := Unit) (.ok ()) (fun x => [x]) (· ++ ·) [] [[1], [2]]
      (fun _ => .ok [2, 1]) := by
  exact ⟨fun _ => rfl, fun h => by cases h 0⟩

end ArrayOps

/-! ## Audit that all tests above use only standard Lean axioms (no sorryAx) -/

open Lean in
#eval show CoreM Unit from do
  let env ← getEnv
  let allowed : Std.HashSet Name :=
    Std.HashSet.ofList [``propext, ``Classical.choice, ``Quot.sound]
  let names : List Name := [
    ``remFirstPartition1D,
    ``remFirst_balanced,
    ``remFirst_ne_publicFloor,
    ``allOnRank0,
    ``rowMajor2D,
    ``minMax_refines_collectiveAgree,
    ``overlap_fails_partition,
    ``gap_fails_partition,
    ``zero_sign_not_injective,
    ``bad_spectrum_rejected,
    ``resolveAxes_rejects_dup_and_oob,
    ``transpose_shape_mismatch_rejected,
    ``rfftn_non_ascending_axes_real_axis,
    ``metadata_first_call,
    ``rejected_retry,
    ``no_retry_after_success,
    ``idle_peer_success,
    ``no_early_callback,
    ``extra_digits, ``spatial_order, ``wrong_spatial_order, ``grid_duplicate_values,
    ``lookup_owned_and_remote, ``remote_valid_point, ``external_view, ``shared_order,
    ``wrong_grid_order, ``view_write_slot, ``poison_access, ``writing_excludes_access,
    ``layout_failure, ``failed_overwrite_tail, ``old_left_value,
    ``overwrite_after_poison, ``write_lifecycle, ``cannot_commit_poison, ``corrupted_tail,
    ``concrete_tail, ``broadcast_empty, ``left_cannot_broadcast, ``pointwise_priority,
    ``indexed_rhs, ``pointwise_values,
    ``invalid_layout_preserves_output, ``norm_precedence, ``norm_preflight, ``finite_norm,
    ``rank_ordered_map
  ]
  for n in names do
    if !env.contains n then
      throwError "missing test declaration {n}"
    for ax in ← collectAxioms n do
      if !allowed.contains ax then
        throwError "{n} uses nonstandard axiom {ax}"
  IO.println s!"Two-sided Spec soundness tests passed ({names.length} witnesses/counterexamples; standard axioms only)."

end SpecSoundnessTests
LEAN

if grep -Eq "declaration uses ['\`]sorry['\`]" "$SOUNDNESS_LOG"; then
  echo "error: test_spec_soundness.sh detected declaration uses sorry" >&2
  exit 1
fi
