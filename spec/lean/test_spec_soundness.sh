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
import PencilSpec.Spec.ArrayConstruction
import PencilSpec.Spec.IoPersistence
import PencilSpec.Spec.IoSession
import PencilSpec.Spec.DistributedFft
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
open PencilSpec.Spec.ArrayOps
open PencilSpec.Spec.ArrayConstruction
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

section Persistence
open PencilSpec.Spec.ArrayOps PencilSpec.Spec.IoPersistence

theorem scalar_widths :
    PublicScalarDecoder .mpiV1 5 4 true .decode ∧
    PublicScalarDecoder .chunked 7 8 true .decode ∧
    PublicScalarDecoder .serialHdf5 9 4 true .decode ∧
    PublicScalarDecoder .parallelHdf5 10 8 true .decode ∧
    PublicScalarDecoder .namedMpi 11 8 true .decode ∧
    PublicScalarDecoder .mpiV1 12 16 true .decode ∧
    ¬ PublicScalarDecoder .mpiV1 12 8 true .decode ∧
    PublicScalarDecoder .mpiV1 99 4 true .invalidFile ∧
    PublicScalarDecoder .serialHdf5 99 4 true .metadataMismatch ∧
    PublicScalarDecoder .parallelHdf5 99 4 true .metadataMismatch ∧
    ¬ PublicScalarDecoder .parallelHdf5 99 4 true .invalidFile ∧
    PublicScalarDecoder .chunked 99 4 true .invalidFile := by
  unfold PublicScalarDecoder ScalarDecoderContract; decide

theorem retired_widths :
    PublicScalarDecoder .mpiV1 1 99 true .unsupportedScalar ∧
    PublicScalarDecoder .chunked 2 99 true .unsupportedScalar ∧
    PublicScalarDecoder .parallelHdf5 3 99 true .unsupportedScalar ∧
    PublicScalarDecoder .serialHdf5 4 99 true .unsupportedScalar ∧
    PublicScalarDecoder .namedMpi 6 4 true .unsupportedScalar ∧
    PublicScalarDecoder .namedMpi 8 8 true .unsupportedScalar ∧
    PublicScalarDecoder .namedMpi 8 4 true .stopAtTail ∧
    PublicScalarDecoder .namedMpi 8 8 false .stopAtTail ∧
    ¬ PublicScalarDecoder .namedMpi 8 8 false .unsupportedScalar := by
  unfold PublicScalarDecoder ScalarDecoderContract; decide

theorem named_prefix :
    PublicScalarDecoder .namedMpi 99 4 true .stopAtTail ∧
    NamedScanContract [1, 2] 3 .decode (.ok [1, 2, 3]) ∧
    NamedScanContract [1, 2] 3 .stopAtTail (.ok [1, 2]) ∧
    ¬ NamedScanContract [1, 2] 3 .stopAtTail (.ok [1, 2, 3]) ∧
    NamedScanContract [1, 2] 3 .unsupportedScalar (.error .unsupportedScalar) :=
  ⟨rfl, rfl, rfl, (by intro h; cases h), rfl⟩

theorem zero_first (cap : ℕ) :
    ZeroFirstCheckedProductSpec cap [cap + 1, 2, 0] (some 0) ∧
    ¬ ZeroFirstCheckedProductSpec cap [cap + 1, 2, 0] none ∧
    ZeroFirstCheckedProductSpec cap [cap + 1] none ∧
    ZeroFirstCheckedProductSpec cap [cap] (some cap) := by
  simp [ZeroFirstCheckedProductSpec]; exact Eq.symm

theorem reversed_axes :
    extraColMajor [2, 3] [1, 0] = rowMajorOffset [3, 2] [0, 1] ∧
    extraColMajor [2, 3] [1, 0] ≠ rowMajorOffset [2, 3] [1, 0] := by
  exact ⟨hdf5_axis_reversal (dims := [2, 3]) (coords := [1, 0]) (offset := extraColMajor [2, 3])
    (fun _ _ => rfl) (.cons (by decide) (.cons (by decide) .nil)), by decide⟩

theorem competing_defects :
    PublicHeaderDecision .mpiV1 1 1 .incomplete .incompleteFile ∧
    ¬ PublicHeaderDecision .mpiV1 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .mpiV1 1 1 .invalid .invalidFile ∧
    PublicHeaderDecision .chunked 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .chunked 5 4 .incomplete .invalidFile ∧
    PublicHeaderDecision .parallelHdf5 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .serialHdf5 1 1 .incomplete .unsupportedScalar ∧
    PublicHeaderDecision .serialHdf5 5 4 .incomplete .incompleteFile ∧
    PublicHeaderDecision .parallelHdf5 99 4 .invalid .metadataMismatch ∧
    PublicHeaderDecision .namedMpi 1 1 .incomplete .stopAtTail ∧
    PublicHeaderDecision .namedMpi 1 1 .committed .unsupportedScalar := by
  unfold PublicHeaderDecision PublicScalarDecoder ScalarDecoderContract
  decide

theorem commit_errors :
    MpiFileContract none .incomplete (some .incompleteFile) ∧
    CommitContract .parallelHdf5 .incomplete (some .incompleteFile) ∧
    CommitContract .serialHdf5 .invalid (some .invalidFile) ∧
    CommitContract .mpiV1Catalog .incomplete (some .malformedHeader) ∧
    CommitContract .strictNamedTail .incomplete (some .invalidTail) ∧
    CommitContract .strictNamedTail .invalid (some .invalidTail) ∧
    CommitContract .mpiV1Catalog .invalid (some .malformedHeader) ∧
    ¬ CommitContract .mpiV1Catalog .invalid (some .invalidFile) ∧
    MpiFileContract (some .trailingBytes) .committed (some .invalidFile) ∧
    MpiFileContract (some .shortPrefix) .incomplete (some .invalidFile) ∧
    MpiFileContract (some .truncatedHeader) .incomplete (some .incompleteFile) ∧
    ¬ MpiFileContract (some .truncatedHeader) .incomplete (some .invalidFile) ∧
    MpiFileContract (some .truncatedPayload) .incomplete (some .incompleteFile) ∧
    ¬ MpiFileContract (some .truncatedPayload) .committed none ∧
    ¬ CommitContract .mpiV1 .invalid (some .incompleteFile) := by
  unfold MpiFileContract CommitContract; decide

theorem short_chunked_prefix :
    PublicChunkedFile 95 (some .shortPrefix) .invalid (some .collectivePrecondition) ∧
    ¬ PublicChunkedFile 95 (some .shortPrefix) .invalid (some .invalidFile) ∧
    PublicChunkedFile 96 (some .truncatedHeader) .invalid (some .invalidFile) ∧
    PublicChunkedFile 96 none .incomplete (some .invalidFile) ∧
    PublicChunkedFile 96 none .committed none := by
  unfold PublicChunkedFile ChunkedFileContract; decide

private def splitAxis (axis : Fin 2) (n : ℕ) (hn : 0 < n) : PencilDist 2 1 where
  globalShape _ := 6
  grid _ := n
  decomp _ := axis
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := remFirstPartition1D 6 n hn

private def writer := splitAxis 0 2 (by decide)
private def reader := splitAxis 1 3 (by decide)
private def field (g : Fin 2 → ℕ) (i : Fin [2, 3].prod) := g 0 + 6 * (g 1 + 6 * i.val)

theorem cross_grid : writer.grid 0 ≠ reader.grid 0 ∧ writer.decomp 0 ≠ reader.decomp 0 ∧
    LogicalPersistenceRoundTrip writer reader [2, 3] [2, 3] (fun _ => field) (fun _ => field) ∧
    ¬ LogicalPersistenceRoundTrip writer reader [2, 3] [2, 3] (fun _ => field)
      (fun _ g i => field g i + 1) := by
  refine ⟨by decide, by decide, ⟨rfl, rfl, fun _ _ _ _ _ _ _ _ => rfl⟩, ?_⟩
  intro h
  have owned : writer.Owns (fun _ => 1) (fun _ => 5) :=
    ⟨fun _ => Nat.lt_succ_self 1, fun _ => Nat.lt_succ_self 5,
      fun _ => ⟨by change 3 ≤ 5; decide, Nat.lt_succ_self 5⟩⟩
  obtain ⟨_, _, _, bad⟩ := logical_readback h owned
    ⟨[1, 2], .cons (by decide) (.cons (by decide) .nil)⟩
  exact Nat.succ_ne_self _ bad

theorem serial_shape :
    LogicalPersistenceRoundTrip writer (serialDist writer.globalShape) [2, 3] [2, 3]
      (fun _ => field) (fun _ => field) ∧
    ¬ LogicalPersistenceRoundTrip writer (serialDist writer.globalShape) [2, 3] [3, 2]
      (fun _ => field) (fun _ _ _ => 0) ∧
    ¬ LogicalPersistenceRoundTrip writer (serialDist (fun _ => 0)) [] []
      (fun _ _ _ => 0) (fun _ _ _ => 0) := by
  refine ⟨⟨rfl, rfl, fun _ _ _ _ _ _ _ _ => rfl⟩, fun h => absurd h.2.1 (by decide), ?_⟩
  intro h; exact absurd (congrFun h.1 0) (by decide)

private def chunks : ChunkedLayout 2 1 2 :=
  ⟨writer.globalShape, [], writer.grid, fun r _ => r.val, writer.decomp, Equiv.refl _⟩

theorem chunked_no_repartition :
    let slices := fun r : Fin 2 => List.replicate 18 r.val
    ChunkedPersistenceContract chunks chunks slices slices ∧
    ¬ ChunkedPersistenceContract chunks { chunks with decomp := reader.decomp } slices slices ∧
    ¬ ChunkedPersistenceContract chunks { chunks with rankCoord := fun r _ => 1 - r.val }
      slices slices ∧
    ¬ ChunkedPersistenceContract chunks { chunks with perm := Equiv.swap 0 1 } slices slices ∧
    ¬ ChunkedPersistenceContract chunks chunks slices (fun r => List.replicate 18 (1 - r.val)) := by
  intro slices
  refine ⟨⟨rfl, fun _ => rfl⟩, ?_, ?_, ?_, ?_⟩
  · intro h; exact cross_grid.2.1 (congrArg (fun a => a.decomp 0) h.1)
  · intro h; exact Nat.zero_ne_one (congrArg (fun a => a.rankCoord 0 0) h.1)
  · intro h; exact Fin.zero_ne_one (congrArg (fun a => a.perm 0) h.1)
  · intro h; exact absurd (congrArg List.head? (h.2 1)) (by decide)

theorem chunked_layout_errors :
    let src := fun r : Fin 2 => List.replicate 18 r.val
    let moved := { chunks with rankCoord := fun r _ => 1 - r.val }
    let changed := { chunks with decomp := reader.decomp }
    ChunkedReadContract chunks chunks true src src none ∧
    ChunkedReadContract chunks chunks false src src (some .invalidFile) ∧
    ChunkedReadContract chunks moved true src src (some .invalidFile) ∧
    ChunkedReadContract chunks { chunks with grid := fun _ => 3 } true src src (some .invalidFile) ∧
    ChunkedReadContract chunks changed true src src (some .collectivePrecondition) ∧
    ¬ ChunkedReadContract chunks changed true src src none ∧
    ¬ ChunkedReadContract chunks changed true src src (some .invalidFile) := by
  intro src moved changed
  have ne : chunks ≠ changed := fun h => cross_grid.2.1 (congrArg (fun a => a.decomp 0) h)
  have remap : chunks.rankCoord ≠ moved.rankCoord :=
    fun h => Nat.zero_ne_one (congrFun (congrFun h 0) 0)
  have grid : chunks.grid ≠ (fun _ => 3) := fun h => absurd (congrFun h 0) (by decide)
  simp [ChunkedReadContract, ChunkedPersistenceContract, remap, ne, grid,
    show changed.grid = chunks.grid from rfl, show changed.rankCoord = chunks.rankCoord from rfl]

theorem raw_components :
    let raw := RawReadContract [] 1 .big 2 2 id [99, 2, 1, 4, 3, 88]
    raw (fun _ c j => if c = 0 then (if j = 0 then 1 else 2) else (if j = 0 then 3 else 4)) ∧
    ¬ raw (fun _ _ _ => 3) := by
  intro raw
  constructor
  · refine ⟨by decide, by decide, by decide, fun p => ⟨_, rfl, ?_⟩⟩
    intro c j
    have h : (extraEquiv [] p).val = 0 := Nat.eq_zero_of_le_zero
      (Nat.le_of_lt_succ (show (extraEquiv [] p).val < 1 from (extraEquiv [] p).isLt))
    simp only [h]; fin_cases c <;> fin_cases j <;> rfl
  · intro h
    obtain ⟨bytes, eq, bad⟩ := h.2.2.2 ⟨[], .nil⟩
    change _ = bytes at eq
    subst bytes
    have := bad 0 0
    contradiction

theorem raw_column_major :
    let file : List UInt8 := [9, 1, 2, 3, 4, 5, 6, 8]
    let decode := fun bytes : Fin 1 → Fin 1 → UInt8 => bytes 0 0
    let read := fun p : Extra [2, 3] => file[1 + (extraEquiv [2, 3] p).val]?.getD 0
    RawReadContract [2, 3] 1 .little 1 1 decode file read ∧
    ¬ RawReadContract [2, 3] 0 .little 1 1 decode file read ∧
    ¬ RawReadContract [2, 3] 1 .little 1 1 decode [9, 1, 2, 3, 4, 5] read := by
  intro file decode read
  refine ⟨⟨by decide, by decide, by decide, ?_⟩, ?_, fun h => absurd h.2.2.1 (by decide)⟩
  · intro p
    refine ⟨fun _ _ => read p, rfl, ?_⟩
    intro c j
    have bound : 1 + (extraEquiv [2, 3] p).val < file.length := by
      have h : (extraEquiv [2, 3] p).val < 6 := (extraEquiv [2, 3] p).isLt
      change 1 + _ < 8; omega
    fin_cases c; fin_cases j
    simp only [read, Nat.mul_one, Nat.add_zero, List.getElem?_eq_getElem bound]
    rfl
  · intro h
    obtain ⟨bytes, eq, index⟩ := h.2.2.2 ⟨[0, 0], .cons (by decide) (.cons (by decide) .nil)⟩
    have value : (1 : UInt8) = bytes 0 0 := eq
    have first : (9 : UInt8) = bytes 0 0 := Option.some.inj (index 0 0)
    exact absurd (value.trans first.symm) (by decide)

theorem filter_values : Hdf5FilterInvariance (fun _ => True) id (fun _ (n : ℕ) => n) ∧
    ¬ Hdf5FilterInvariance (fun _ => True) id (fun _ (n : ℕ) => n + 1) := by
  exact ⟨fun _ _ _ => rfl, fun h => Nat.one_ne_zero (h ⟨some [2], true, some 5⟩ trivial 0)⟩

theorem publication :
    ExclusiveCreateContract none (some 1) true ∧
    ExclusiveCreateContract none (some 1) false ∧
    ExclusiveCreateContract (some 1) (some 1) false ∧
    ¬ ExclusiveCreateContract (some 1) (some 2) true ∧
    ReadErrorPreservesDestination (.error 7) [1, 2] [1, 2] ∧
    ¬ ReadErrorPreservesDestination (.error 7) [1, 2] [1, 3] := by
  exact ⟨⟨by simp, fun _ => rfl⟩, ⟨by simp, by simp⟩,
    ⟨fun _ _ => ⟨rfl, rfl⟩, by simp⟩, (fun h => by cases (h.1 _ rfl).1),
    fun _ _ => rfl, fun h => absurd (h _ rfl) (by decide)⟩

theorem descriptor_boundary :
    DescriptorAgreement .single (fun r : Fin 2 => r.val)
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    DescriptorAgreement .session (fun r : Fin 2 => r.val)
      (fun _ => .rejectBefore .memberAccess .collectiveDescriptorMismatch) ∧
    ¬ DescriptorAgreement .session (fun r : Fin 2 => r.val) (fun _ => .proceed) ∧
    DescriptorAgreement .single (fun _ : Fin 2 => 5) (fun _ => .proceed) := by
  simp [DescriptorAgreement, Agrees, CollectiveAgree, Fin.forall_fin_two, Access.boundary]

theorem key_errors :
    let sizes := fun r : Fin 2 => if r = 0 then [65] else [65, 66]
    let bytes := fun r : Fin 2 => if r = 0 then [65] else [66]
    KeyAgreement (.flatName .single) sizes
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    KeyAgreement (.flatName .session) sizes
      (fun _ => .rejectBefore .memberAccess .collectiveDescriptorMismatch) ∧
    ¬ KeyAgreement (.flatName .session) sizes
      (fun _ => .rejectBefore .memberAccess .collectivePrecondition) ∧
    KeyAgreement (.flatName .single) bytes
      (fun _ => .rejectBefore .fileOpen .collectivePrecondition) ∧
    ¬ KeyAgreement (.flatName .single) bytes
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    KeyAgreement .hdf5Group sizes
      (fun _ => .rejectBefore .memberAccess .collectivePrecondition) ∧
    KeyAgreement (.flatName .session) (fun _ : Fin 2 => [65]) (fun _ => .proceed) := by
  simp [KeyAgreement, Agrees, CollectiveAgree, Fin.forall_fin_two, Access.boundary]

theorem byte_boundary :
    PublicPayloadByteLimit (fun _ : Fin 2 => .raw 2147483647)
      (fun _ => .proceed) ∧
    ¬ PublicPayloadByteLimit (fun _ : Fin 2 => .single 2147483648)
      (fun _ => .proceed) ∧
    PublicPayloadByteLimit (fun _ : Fin 2 => .named 2147483648)
      (fun _ => .rejectBefore .packingOrStaging .sizeLimit) ∧
    PublicPayloadByteLimit (fun _ : Fin 2 => .chunked 2147483648)
      (fun _ => .rejectBefore .packingOrStaging .sizeLimit) ∧
    PublicPayloadByteLimit (fun _ : Fin 2 => .sessionRecord 2147483648)
      (fun _ => .rejectBefore .packingOrStaging .sizeLimit) := by
  simp [PublicPayloadByteLimit, PayloadByteLimitContract, MpiPayload.localBytes, PublicMpiByteLimit]

theorem combined_limit :
    let payload := fun r : Fin 2 => MpiPayload.collection 2 (if r = 0 then 0 else 6)
    let rejected := Gate.rejectBefore .packingOrStaging .sizeLimit
    PayloadByteLimitContract 10 payload (fun _ => rejected) ∧
    ¬ PayloadByteLimitContract 10 payload (fun r => if r = 0 then .proceed else rejected) := by
  simp [PayloadByteLimitContract, MpiPayload.localBytes, Fin.forall_fin_two, Fin.exists_fin_two]

theorem metadata_mixed :
    let ok := fun r : Fin 2 => decide (r = 0)
    let errors := fun r : Fin 2 => if r = 0 then none else some Failure.invalidFile
    MixedHdf5MetadataContract .metadataMismatch ok errors (fun _ => some .metadataMismatch) ∧
    ¬ MixedHdf5MetadataContract .metadataMismatch ok errors errors ∧
    MixedHdf5MetadataContract .metadataMismatch (fun _ => true) errors (fun _ => none) ∧
    MixedHdf5MetadataContract .metadataMismatch (fun _ => false) errors
      (fun r => if r = 0 then some .metadataMismatch else some .invalidFile) ∧
    ¬ MixedHdf5MetadataContract .metadataMismatch (fun _ => false) errors
      (fun _ => some .metadataMismatch) := by
  simp [MixedHdf5MetadataContract, Fin.forall_fin_two, Fin.exists_fin_two]

end Persistence

section Sessions
open PencilSpec.Spec.IoSession

private def oldRec : Rec := { value := 7, spatialRank := 1 }
private def newRec : Rec := { value := 9, spatialRank := 1 }
private def logOne : MpiNamedStore := { committed := [("a", oldRec)] }
private def broken : MpiNamedStore := { logOne with incompleteTail := true }
private def clean := SessionPhase.open_ .append logOne
private abbrev mpi := MpiSessionStep PublicMpiMaxRecords

theorem flat_key : ValidKey 2 "é" ∧ ¬ ValidKey 1 "é" ∧
    ValidKey PublicNamedKeyMax "a/b" ∧ ¬ ValidKey PublicNamedKeyMax "" ∧
    ¬ ValidKey PublicNamedKeyMax "a\x00b" := by
  unfold ValidKey; decide

theorem prefix_read :
    MpiOpen 2 .read broken ∧ ¬ MpiOpen 2 .append broken ∧
    Readable 2 false broken "a" oldRec ∧
    MpiSessionStep 2 (.data (.read "a" 0)) (.data (.readOk 7))
      (.open_ .read broken) (.open_ .read broken) ∧
    Catalog 2 true broken (.error .invalidTail) ∧ Catalog 2 false broken (.error .invalidTail) ∧
    appendError 2 true broken "b" = some .invalidTail ∧
    appendError 2 false broken "b" = some .invalidTail := by
  have valid : ValidKey PublicNamedKeyMax "a" := by unfold ValidKey; decide
  refine ⟨⟨by simp [broken, logOne], by simp [broken, logOne], ?_, rfl⟩,
    fun h => absurd h.2.2.2 (by decide),
    ⟨rfl, List.mem_cons_self⟩, .data (.readOk (r := oldRec) valid ⟨rfl, List.mem_cons_self⟩),
    rfl, rfl, rfl, rfl⟩
  simpa [broken, logOne] using valid

theorem bounded_scan :
    let empty : MpiNamedStore := { committed := [] }
    let trailing := { logOne with trailingBytesAfterLimit := true }
    PublicMpiMaxRecords = 65536 ∧ PublicNamedKeyMax = 1024 ∧
    ScanError.catalogDatasetCount.sizeLimitTag = some "catalog dataset count" ∧
    ScanError.sessionRecords.sizeLimitTag = some "session records" ∧
    Catalog 1 true empty (.ok []) ∧ Catalog 1 false empty (.error .invalidTail) ∧
    scanError 1 .openRead trailing = some .catalogDatasetCount ∧
    scanError 1 .sessionCatalog broken = some .catalogDatasetCount ∧
    scanError 1 .openAppend broken = some .catalogDatasetCount ∧
    scanError 1 .sessionRead (appendRecord logOne "b" newRec) = some .catalogDatasetCount ∧
    scanError 1 .pathRead (appendRecord logOne "b" newRec) = none ∧
    scanError 1 .pathCatalog trailing = some .catalogDatasetCount ∧
    scanError 1 .pathRead trailing = none ∧
    appendError 1 false trailing "b" = some .invalidTail ∧
    appendError 1 false logOne "b" = none ∧
    appendError 1 true logOne "a" = some .duplicateName ∧
    appendError 1 true logOne "b" = some .sessionRecords := by
  intro empty trailing
  repeat' first | rfl | constructor

theorem flush_retry : mpi (.data .flush) (.data .flushErr) clean clean ∧
    mpi (.data .flush) (.data .flushOk) clean clean ∧
    ¬ mpi (.data .flush) (.data .flushErr) clean (.poisoned logOne) := by
  refine ⟨.data .flushErr, .data .flushOk, ?_⟩
  intro step; cases step with | data h => cases h

theorem mpi_reset :
    mpi (.data (.read "a" 3)) (.data (.normalReadErr 3)) clean clean ∧
    mpi (.data (.read "a" 3)) (.data (.cleanupResetErr (some 3))) clean (.poisoned logOne) ∧
    ¬ mpi (.data (.read "a" 3)) (.data (.cleanupResetErr (some 3))) clean clean ∧
    ¬ mpi (.data (.read "a" 3)) (.data (.cleanupResetErr (some 7))) clean (.poisoned logOne) ∧
    ¬ (mpiSystem PublicMpiMaxRecords).Allowed (.poisoned logOne) clean := by
  refine ⟨.data .normalReadErr, .data (.resetRead (r := oldRec) ?_ ⟨rfl, List.mem_cons_self⟩),
    ?_, ?_, poisoned_never_reopens _ _ _ _ _⟩
  · unfold ValidKey; decide
  all_goals intro step; cases step with | data h => cases h

private def writeB := Operation.data (MpiOp.write "b" newRec)
private def extended := appendRecord logOne "b" newRec

theorem uncertain_append :
    mpi writeB (.data .preMutationWriteErr) clean clean ∧
    mpi writeB (.data .writeCommit) clean (.open_ .append extended) ∧
    mpi writeB (.data .postMutationWriteErr) clean (.poisoned logOne) ∧
    mpi writeB (.data .postMutationWriteErr) clean (.poisoned extended) ∧
    mpi writeB (.data (.cleanupResetErr none)) clean (.poisoned broken) ∧
    ¬ mpi writeB (.data .postMutationWriteErr) clean (.poisoned (appendRecord logOne "c" newRec)) ∧
    ¬ mpi writeB (.data .writeCommit) (.poisoned logOne) (.open_ .append extended) := by
  have ready : CanAppend PublicMpiMaxRecords .append logOne "b" := by
    unfold CanAppend ValidKey; decide
  refine ⟨.data (.preMutationWriteErr ready), .data (.writeCommit ready),
    .data (.writeFailure ready (.inl rfl) (.inl rfl)),
    .data (.writeFailure ready (.inl rfl) (.inr (.inr rfl))),
    .data (.writeFailure ready (.inr rfl) (.inr (.inl rfl))), ?_,
    poisoned_rejects_data_ops _ _ _ _ _⟩
  intro step
  cases step with
  | data h =>
    cases h with
    | writeFailure _ _ possible => revert possible; unfold UncertainAppend; decide

theorem mpi_no_overwrite :
    mpi (.data (.write "a" newRec)) (.data (.preflightOrLimitOrDupReject .duplicateName)) clean clean ∧
    ¬ mpi (.data (.write "a" newRec)) (.data .writeCommit) clean
      (.open_ .append (appendRecord logOne "a" newRec)) := by
  refine ⟨.data (.rejected (by decide) (by unfold ValidKey; decide) rfl), ?_⟩
  intro step
  cases step with
  | data h => cases h with | writeCommit ready => exact absurd ready.2.2 (by decide)

theorem mpi_open_modes :
    let fresh : MpiNamedStore := { committed := [] }
    (mpiSystem 1).init (.open_ .create fresh) ∧
    ¬ (mpiSystem 1).init (.open_ .create logOne) ∧
    ¬ (mpiSystem 1).init (.open_ .read { logOne with trailingBytesAfterLimit := true }) ∧
    ¬ MpiOpen 2 .read { logOne with trailingBytesAfterLimit := true } ∧
    ¬ (mpiSystem 1).init (.open_ .append broken) := by
  intro fresh
  refine ⟨⟨_, _, ⟨by simp [fresh], by simp [fresh], by simp [fresh], rfl⟩, rfl⟩, ?_, ?_,
    fun h => absurd (h.1 rfl) (by decide), ?_⟩
  all_goals
    rintro ⟨m, s, h, eq⟩
    cases eq
    exact absurd h.2.2.2 (by decide)

theorem mpi_permissions :
    Catalog 1 true logOne (.ok [("a", 1, 0, 0)]) ∧
    ¬ Catalog 1 true logOne (.ok []) ∧
    ¬ mpi writeB (.data .writeCommit) (.open_ .read logOne) (.open_ .read extended) ∧
    ¬ mpi writeB (.data .writeCommit) (.open_ .append broken)
        (.open_ .append (appendRecord broken "b" newRec)) ∧
    ¬ mpi (.data .flush) (.data .flushOk) (.closed logOne) (.closed logOne) := by
  refine ⟨rfl, (by intro h; cases h), ?_, ?_, (by intro h; cases h)⟩
  · intro step
    cases step with | data h => cases h with | writeCommit ready => exact ready.1 rfl
  · intro step
    cases step with | data h => cases h with | writeCommit ready => exact absurd ready.2.2 (by decide)

theorem mpi_shutdown :
    mpi .close .closePreflightErr (.poisoned logOne) (.poisoned logOne) ∧
    mpi .close .closeOk (.poisoned logOne) (.closed logOne) ∧
    mpi .close .closePreflightErr (.closed logOne) (.closed logOne) ∧
    mpi .close .closeIdempotent (.closed logOne) (.closed logOne) ∧
    mpi .drop .dropClosed (.closed logOne) (.closed logOne) ∧
    mpi .drop .dropActive clean .aborted ∧ ¬ mpi .drop .dropActive clean (.closed logOne) ∧
    (mpiSystem PublicMpiMaxRecords).Reachable .aborted ∧
    ¬ (mpiSystem PublicMpiMaxRecords).next .aborted .aborted := by
  have init : MpiOpen PublicMpiMaxRecords .append logOne := by
    refine ⟨by simp [logOne], by simp [logOne], ?_, rfl⟩
    simp [logOne]; unfold ValidKey; decide
  obtain ⟨drop, _, _, reaches⟩ := abort_routes _ (MpiEffect PublicMpiMaxRecords) init
  exact ⟨.closePreflightErr (by intro h; cases h), .closeOk .poisoned,
    .closePreflightErr (by intro h; cases h), .closeIdempotent,
    .dropClosed, drop.2, (by intro step; cases step), reaches, aborted_terminal _ _ _⟩

private def collective : PencilSpec.Spec.IoSession.Options := ⟨.collective, [("k", "v")]⟩
private def independent : PencilSpec.Spec.IoSession.Options := ⟨.independent, []⟩
private def emptyTree : Hdf5Store := ⟨0, []⟩
private def groupA : Link := ⟨["a"], .group 1⟩
private def treeA := emptyTree.insert groupA
private def leaf : Link := ⟨["a", "b"], .committedDataset 2 oldRec⟩
private def treeAB := treeA.insert leaf
private def incomplete := treeA.insert ⟨["a", "b"], .incompleteDatasetLeaf 2⟩
private abbrev h5 := Hdf5SessionStep PublicHdf5PathLimits PublicHdf5TreeLimits collective
private abbrev inspect := InspectTree PublicHdf5PathLimits PublicHdf5TreeLimits

theorem options_and_identity :
    MpiOptions collective collective ∧ ¬ MpiOptions collective independent ∧
    Hdf5Options collective independent ∧ Hdf5Options collective { collective with transfer := .independent } ∧
    ¬ Hdf5Options collective ⟨.collective, [("k", "other")]⟩ ∧
    IdentityCheck .mpi false (some .idExhausted) ∧
    IdentityCheck .hdf5 false (some (.invalid "open identity exhausted")) ∧
    ¬ IdentityCheck .mpi false none := by
  unfold MpiOptions Hdf5Options IdentityCheck; decide

theorem public_tree_limits :
    PublicHdf5PathLimits.depth = 32 ∧ PublicHdf5PathLimits.componentBytes = 255 ∧
    PublicHdf5PathLimits.pathBytes = 4096 ∧ PublicHdf5TreeLimits.objects = 65536 ∧
    PublicHdf5TreeLimits.bytes = 16777216 := ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem path_rules :
    ValidPath PublicHdf5PathLimits ["a", "é"] ∧
    ¬ ValidPath PublicHdf5PathLimits ["a", ".."] ∧
    ¬ ValidPath PublicHdf5PathLimits ["", "a"] ∧
    ¬ ValidPath PublicHdf5PathLimits ["a", "."] ∧
    ¬ ValidPath PublicHdf5PathLimits ["a\x00"] ∧
    ¬ ValidPath ⟨2, 1, 4⟩ ["a", "é"] ∧
    ¬ ValidPath ⟨1, 2, 4⟩ ["a", "é"] ∧
    ¬ ValidPath ⟨2, 2, 3⟩ ["a", "é"] ∧
    ¬ HasParent emptyTree ["a", "b"] := by
  simp only [ValidPath, ValidKey, List.forall_mem_cons, List.not_mem_nil, false_implies,
    implies_true, and_true, HasParent, emptyTree, exists_const_iff, and_false, or_false]
  repeat' first | decide | constructor

theorem graph_rejection :
    let aliasTree := treeA.insert ⟨["second"], .group 1⟩
    let cycleTree := treeA.insert ⟨["a", "back"], .group 0⟩
    HasParent cycleTree ["a", "back"] ∧
    ¬ inspect aliasTree ∧ ¬ inspect cycleTree ∧ ¬ inspect incomplete ∧
    Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits .read incomplete ∧
    ¬ Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits .append incomplete := by
  intro aliasTree cycleTree
  have bad : ¬ inspect incomplete := fun h => h.2.2.2.2 _
    (show (⟨["a", "b"], .incompleteDatasetLeaf 2⟩ : Link) ∈ incomplete.links from
      List.mem_cons_of_mem _ List.mem_cons_self) |>.2.2 2 |>.1 rfl
  exact ⟨.inr ⟨1, List.mem_cons_self⟩, fun h => absurd h.1 (by decide),
    fun h => absurd h.1 (by decide), bad, trivial, bad⟩

private theorem validTree : InspectTree PublicHdf5PathLimits ⟨3, 12⟩ treeAB := by
  refine ⟨by decide, by decide, by decide, by decide, ?_⟩
  intro l hl
  change l ∈ [groupA, leaf] at hl
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl
  · refine ⟨?_, .inl rfl, fun _ => ⟨(by intro h; cases h), (by intro h; cases h)⟩⟩
    simp only [groupA, ValidPath, ValidKey, List.forall_mem_cons]; decide
  · refine ⟨?_, .inr ⟨1, List.mem_cons_self⟩, fun _ => ⟨(by intro h; cases h), (by intro h; cases h)⟩⟩
    simp only [leaf, ValidPath, ValidKey, List.forall_mem_cons]; decide

theorem tree_bounds :
    InspectTree PublicHdf5PathLimits ⟨3, 12⟩ treeAB ∧
    ¬ InspectTree PublicHdf5PathLimits ⟨2, 12⟩ treeAB ∧
    ¬ InspectTree PublicHdf5PathLimits ⟨3, 11⟩ treeAB ∧
    Hdf5Catalog treeAB [(["a", "b"], 1, 0, 0)] ∧ ¬ Hdf5Catalog treeAB [] := by
  refine ⟨validTree, fun h => absurd h.2.2.1 (by decide),
    fun h => absurd h.2.2.2.1 (by decide), List.Perm.refl _, ?_⟩
  intro h; exact Nat.zero_ne_one h.length_eq

private theorem freshLeaf : Fresh PublicHdf5PathLimits .create treeA leaf := by
  refine ⟨by decide, ?_, .inr ⟨1, List.mem_cons_self⟩, by decide, by decide⟩
  exact (validTree.2.2.2.2 leaf (List.mem_cons_of_mem _ List.mem_cons_self)).1

private def put := Operation.data (Hdf5Op.writeDataset ["a", "b"] 2 oldRec independent)

theorem hdf5_insert :
    h5 (.data (.createGroup ["a"] 1)) (.data .inserted) (.open_ .create emptyTree)
      (.open_ .create treeA) ∧
    h5 put (.data .inserted) (.open_ .create treeA) (.open_ .create treeAB) ∧
    h5 (.data (.read ["a", "b"] 0 collective)) (.data (.readOk 7))
      (.open_ .create treeAB) (.open_ .create treeAB) ∧
    Hdf5SessionStep PublicHdf5PathLimits ⟨1, 0⟩ collective put (.data .inserted)
      (.open_ .create treeA) (.open_ .create treeAB) ∧
    ¬ Fresh PublicHdf5PathLimits .create treeAB ⟨["a", "b"], .committedDataset 3 newRec⟩ := by
  have ready : Fresh PublicHdf5PathLimits .create emptyTree groupA :=
    ⟨by decide, (validTree.2.2.2.2 _ List.mem_cons_self).1, .inl rfl, by decide, by decide⟩
  have entry := validTree.2.2.2.2 leaf (List.mem_cons_of_mem _ List.mem_cons_self)
  exact ⟨.data (.inserted .group ready), .data (.inserted (.dataset (.inl rfl)) freshLeaf),
    .data (.readOk (r := oldRec) (i := 2) (.inr rfl) entry.1 (by decide)),
    .data (.inserted (.dataset (.inl rfl)) freshLeaf), fun h => h.2.2.2.1 (by decide)⟩

theorem read_alias_not_orphan :
    let aliases := treeAB.insert ⟨["s"], .group 1⟩
    let orphan : Hdf5Store := ⟨0, [⟨["x", "y"], .group 1⟩,
      ⟨["x", "y", "z"], .committedDataset 2 oldRec⟩]⟩
    let path := ["x", "y", "z"]
    ¬ inspect aliases ∧
    h5 (.data (.read ["s", "b"] 0 collective)) (.data (.readOk 7))
      (.open_ .read aliases) (.open_ .read aliases) ∧
    resolve orphan path = none ∧
    ∀ value, ¬ h5 (.data (.read path 0 collective)) (.data (.readOk value))
      (.open_ .read orphan) (.open_ .read orphan) := by
  intro aliases orphan path
  have missing : resolve orphan path = none := by decide
  refine ⟨fun h => absurd h.1 (by decide),
    .data (.readOk (r := oldRec) (i := 2) (.inr rfl) ?_ (by decide)), missing, ?_⟩
  · simp only [ValidPath, ValidKey, List.forall_mem_cons]; decide
  · intro value step
    cases step with | data h =>
      cases h with | readOk _ _ found => rw [missing] at found; contradiction

theorem unknown_object :
    ¬ inspect (emptyTree.insert ⟨["other"], .unknown 1⟩) := by
  intro h
  exact (h.2.2.2.2 _ List.mem_cons_self).2.2 1 |>.2 rfl

theorem hdf5_inspection_scope :
    let opened := SessionPhase.open_ .read incomplete
    h5 (.data .catalog) (.data .inspectionErr) opened opened ∧
    ¬ h5 (.data .catalog) (.data (.catalog [])) opened opened ∧
    h5 (.data (.read ["a", "b"] 5 independent)) (.data (.readErr 5)) opened opened ∧
    ¬ h5 (.data (.read ["a", "b"] 5 independent)) (.data (.readErr 0)) opened opened ∧
    ¬ h5 put (.data .inserted) (.open_ .read treeA) (.open_ .read treeAB) := by
  dsimp only
  have bad : ¬ inspect incomplete := graph_rejection.2.2.2.1
  refine ⟨.data (.inspectionErr bad), ?_, .data .readErr, ?_, ?_⟩
  · intro step; cases step with | data h => cases h with | catalog valid _ => exact bad valid
  · intro step; cases step with | data h => cases h
  · intro step; cases step with | data h => cases h with | inserted _ ready => exact ready.1 rfl

theorem hdf5_failure :
    let start := SessionPhase.open_ .create treeA
    h5 put (.data .preMutationErr) start start ∧
    h5 put (.data .postMutationErr) start (.poisoned treeA) ∧
    h5 put (.data .postMutationErr) start (.poisoned incomplete) ∧
    h5 put (.data .postMutationErr) start (.poisoned treeAB) ∧
    ¬ h5 put (.data .postMutationErr) start (.poisoned emptyTree) ∧
    ¬ h5 put (.data .inserted) (.poisoned treeA) (.open_ .create treeAB) := by
  intro start
  have ready : Insertion collective (.writeDataset ["a", "b"] 2 oldRec independent) leaf :=
    .dataset (.inl rfl)
  refine ⟨.data .preMutationErr, .data (.postMutationErr ready freshLeaf (.inl rfl)),
    .data (.postMutationErr ready freshLeaf (.inr (.inr ⟨2, oldRec, rfl, rfl⟩))),
    .data (.postMutationErr ready freshLeaf (.inr (.inl rfl))), ?_,
    poisoned_rejects_data_ops _ _ _ _ _⟩
  intro step
  have kept := hdf5_committed_monotone PublicHdf5PathLimits PublicHdf5TreeLimits collective
    (Relation.ReflTransGen.single (show (hdf5System PublicHdf5PathLimits PublicHdf5TreeLimits
      collective).next start (.poisoned emptyTree) from ⟨_, _, step⟩))
    (a := treeA) (b := emptyTree) rfl rfl
  exact List.not_mem_nil (kept.2.subset (show groupA ∈ treeA.links from List.mem_cons_self))

theorem hdf5_no_unrelated_insert :
    ¬ h5 put (.data .postMutationErr) (.open_ .create treeA)
      (.poisoned (treeA.insert ⟨["other"], .committedDataset 2 oldRec⟩)) ∧
    ¬ h5 (.data (.createGroup ["a"] 1)) (.data .postMutationErr) (.open_ .create emptyTree)
      (.poisoned (emptyTree.insert ⟨["a"], .incompleteDatasetLeaf 1⟩)) := by
  constructor
  · intro step
    cases step with | data h =>
      cases h with | postMutationErr kind _ possible =>
        cases kind
        rcases possible with same | added | ⟨_, _, _, added⟩
        · exact absurd same (by decide)
        · exact absurd added (by decide)
        · have bad : [["a"], ["other"]] = [["a"], ["a", "b"]] :=
            congrArg (fun s => s.links.map Link.path) added
          exact absurd bad (by decide)
  · intro step
    cases step with | data h =>
      cases h with | postMutationErr kind _ possible =>
        cases kind
        rcases possible with same | added | ⟨_, _, eq, _⟩
        · exact absurd same (by decide)
        · exact absurd added (by decide)
        · cases eq

theorem hdf5_shutdown :
    let sys := hdf5System PublicHdf5PathLimits PublicHdf5TreeLimits collective
    sys.Reachable .aborted ∧ ¬ sys.next .aborted .aborted ∧
    ¬ sys.Allowed (.poisoned treeA) (.open_ .append treeA) ∧
    h5 .close .closeUnrecoverable (.open_ .create emptyTree) .aborted ∧
    h5 .nativeCleanup .opUnrecoverable (.open_ .create emptyTree) .aborted ∧
    h5 .drop .dropActive (.poisoned treeA) .aborted ∧
    ¬ h5 .drop .dropActive (.poisoned treeA) (.closed treeA) ∧
    h5 .close .closeIdempotent (.closed treeA) (.closed treeA) := by
  intro sys
  have start : Hdf5Open PublicHdf5PathLimits PublicHdf5TreeLimits .create emptyTree := rfl
  obtain ⟨_, close, cleanup, reaches⟩ := abort_routes _ (Hdf5Effect _ _ collective) start
  exact ⟨reaches, aborted_terminal _ _ _, poisoned_never_reopens _ _ _ _ _, close.2,
    cleanup.2, .dropActive .poisoned, (by intro step; cases step), .closeIdempotent⟩

private def member : Member 2 1 := ⟨⟨0, square, Equiv.refl _⟩, 3, [2], 8⟩

private def badMembers (r : Fin 2) (i : Fin 3) : Member 2 1 :=
  if r = 0 ∧ i = 2 then { member with localLen := 4 }
  else if r = 1 ∧ i = 1 then { member with extra := [1, 2] } else member

theorem collection_first_error :
    CollectionCheck (fun _ : Fin 2 => 3) badMembers (.incompatible 1) ∧
    ¬ CollectionCheck (fun _ : Fin 2 => 3) badMembers (.incompatible 2) ∧
    ¬ CollectionCheck (fun _ : Fin 2 => 3) badMembers (.combined [2, 3]) := by
  have bad : ¬ Compatible 3 member (badMembers 1 1) :=
    fun h => absurd h.2.2.1 (by decide)
  simp only [CollectionCheck, show 0 < 3 by decide, ↓reduceDIte]
  refine ⟨⟨1, rfl, fun h => bad (h 1), ?_⟩, ?_, fun h => bad (h.1 1 1)⟩
  · intro j hj r
    have eq : j = 0 := Fin.ext (by change j.val < 1 at hj; omega)
    subst j; fin_cases r <;> exact ⟨rfl, ⟨rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl⟩
  · rintro ⟨j, hj, _, prior⟩
    exact bad (prior 1 (by change 1 < j.val; omega) 1)

theorem collection_shape :
    CollectionCheck (fun _ : Fin 1 => 3) (fun _ (_ : Fin 3) => member) (.combined [2, 3]) ∧
    ¬ CollectionCheck (fun _ : Fin 1 => 3) (fun _ (_ : Fin 3) => member) (.combined [3, 2]) ∧
    CollectionCheck (N := 2) (M := 1) (count := 0) (fun _ : Fin 1 => 3)
      (fun _ => Fin.elim0) .empty ∧
    ¬ CollectionCheck (fun _ : Fin 1 => 4) (fun _ (_ : Fin 1) => member) (.combined [2, 1]) := by
  simp [CollectionCheck, Compatible, member, PencilSpec.Spec.ArrayOps.SameLayout]

theorem collection_atomic :
    let before := fun i : Fin 2 => [i.val]
    let changed := fun _ : Fin 2 => [0]
    CollectionRead (Err := Unit) before changed (.ok changed) ∧
    CollectionRead before before (.error 4) ∧ ¬ CollectionRead before changed (.error 4) := by
  intro before changed
  refine ⟨rfl, fun _ _ => rfl, ?_⟩
  intro h
  exact absurd (congrFun (h 4 rfl) 1) (by decide)

theorem named_collection :
    NamedCollection .create "a/b" 3 none (some [("a/b", 3)]) ∧
    NamedCollection .append "b" 2 (some [("a", 1)]) (some [("a", 1), ("b", 2)]) ∧
    NamedCollection .read "a" 1 (some [("a", 1)]) (some [("a", 1)]) ∧
    ¬ NamedCollection .append "a" 2 (some [("a", 1)]) (some [("a", 2)]) ∧
    ¬ NamedCollection .append "a" 2 (some [("a", 1)]) (some [("a", 1), ("a", 2)]) ∧
    ¬ NamedCollection .create "a" 2 (some [("a", 1)]) (some [("a", 2)]) := by
  simp [NamedCollection, ValidKey, PublicNamedKeyMax]
  decide

end Sessions

section Distributed
open PencilSpec.Spec.DistributedFft PencilSpec.Spec.ArrayOps PencilSpec.Spec.Fft PencilSpec.Spec.Transpose

private def fftPlan : Plan 2 :=
  ⟨fun _ => 2, [0, 1], by decide, by decide, .c2c .backward, [2]⟩

private def slab (axis : Fin 2) : PencilDist 2 1 where
  globalShape _ := 2
  grid _ := 2
  decomp _ := axis
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := remFirstPartition1D 2 2 (by decide)

private def sourceLayout : Layout 2 1 := ⟨0, slab 1, Equiv.refl _⟩
private def targetLayout (perm : Equiv.Perm (Fin 2)) : Layout 2 1 := ⟨0, slab 0, perm⟩
private def route (perm : Equiv.Perm (Fin 2)) : List (Stage 2 1) :=
  [⟨0, sourceLayout⟩, ⟨1, targetLayout perm⟩]

private theorem legal_route (perm) : ValidRoute fftPlan sourceLayout (targetLayout perm) (route perm) := by
  refine ⟨⟨by decide, by decide, fun _ => Nat.zero_lt_succ _, ⟨rfl, ?_⟩,
    rfl, fun _ => Nat.zero_lt_succ _, [], none, [], resolveAxes_empty 2, rfl⟩, rfl, rfl, rfl, ⟨List.Perm.refl _, trivial⟩, ?_,
    ⟨⟨1, targetLayout perm⟩, rfl, rfl, rfl⟩⟩
  · intro i; fin_cases i; rfl
  · intro stage h
    simp only [route, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl
    · exact ⟨rfl, rfl, fun _ => Ne.symm Fin.zero_ne_one, rfl⟩
    · exact ⟨rfl, rfl, fun _ => Fin.zero_ne_one, rfl⟩

theorem two_layouts :
    let plain := Equiv.refl (Fin 2)
    let swap := Equiv.swap (0 : Fin 2) 1
    let x := fun (_ : Fin fftPlan.extra.prod) (_ : Coord 2) => (1 : ℂ)
    plain ≠ swap ∧ (∀ perm, ∃ src dst, Represents src x ∧
      DistributedFftPreservesGlobal fftPlan sourceLayout (targetLayout perm) (route perm)
        .forward src dst) ∧ globalTransform fftPlan .forward (fun _ => 1) (fun _ => 0) = 4 := by
  intro plain swap x
  refine ⟨fun h => Fin.zero_ne_one (congrArg (fun f => f 0) h), ?_, ?_⟩
  · intro perm
    obtain ⟨src, hs⟩ := storage_exists sourceLayout.dist fftPlan.extra x
    obtain ⟨dst, hd⟩ := storage_exists (targetLayout perm).dist fftPlan.extra
      (fun e => globalTransform fftPlan .forward (x e))
    exact ⟨src, dst, hs, legal_route perm, x, hs, by simp [fftPlan, Transform.realAxis], hd⟩
  · norm_num [globalTransform, fftPlan, Plan.scale, FftNorm.forwardScale,
      Transform.direction, PencilSpec.Spec.R2cNd.applyAxisList, PencilSpec.Spec.R2cNd.applyAxis,
      fourierKernel, dftKernel, Finset.sum_range_succ]

theorem illegal_route : ¬ ValidRoute fftPlan sourceLayout (targetLayout (Equiv.refl _))
    [⟨1, sourceLayout⟩, ⟨0, targetLayout (Equiv.refl _)⟩] := by
  intro h
  exact (h.2.2.2.2.2.1 _ List.mem_cons_self).2.2.1 0 rfl

private def realPlan : Plan 2 :=
  ⟨fun _ => 4, [1, 0], by decide, by decide, .c2r 0 .backward, []⟩

theorem real_direction :
    realPlan.transform.direction .forward = .backward ∧
    realPlan.transform.direction .inverse = .forward ∧
    realPlan.endpoint .forward 0 = 3 ∧ realPlan.endpoint .forward 1 = 4 ∧
    realPlan.endpoint .inverse 0 = 4 ∧ StageOrder realPlan [1, 0] ∧ ¬ StageOrder realPlan [0, 1] := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, ⟨List.Perm.refl _, rfl⟩, fun h => Fin.zero_ne_one (Option.some.inj h.2).symm⟩

theorem real_dc :
    globalTransform realPlan .inverse (fun _ => 1) (fun _ => 0) = 16 ∧
    globalTransform realPlan .forward (fun _ => 1) (fun _ => 0) = 1 := by
  norm_num [globalTransform, realPlan, Plan.scale, Plan.factor, Transform.direction,
    FftNorm.forwardScale, FftNorm.backwardScale, r2cNd, c2rNd, transverseInverse,
    PencilSpec.Spec.R2cNd.applyAxisList, PencilSpec.Spec.R2cNd.applyAxis,
    PencilSpec.Spec.R2cNd.r2c, PencilSpec.Spec.R2cNd.c2r, PencilSpec.Spec.R2cNd.c2rExtend,
    fourierKernel, dft, dftKernel, Finset.sum_range_succ]

theorem real_boundary :
    let plan := { realPlan with transform := .r2c 0 .backward }
    ValidRequest realPlan [1, 0] (some [4, 4]) [] ∧
    ValidRequest plan [1, 0] none [] ∧ StageOrder plan [0, 1] ∧ ¬ StageOrder plan [1, 0] := by
  intro plan
  refine ⟨⟨rfl, [1, 0], [4, 4], by decide, rfl, rfl, rfl, rfl, ?_, ?_⟩,
    ⟨rfl, rfl, [1, 0], by decide, rfl, rfl, by decide, ?_⟩,
    ⟨List.Perm.swap _ _ _, rfl⟩, fun h => Fin.zero_ne_one (Option.some.inj h.2).symm⟩
  · intro i hi
    have : i = 0 ∨ i = 1 := by change i < 2 at hi; omega
    rcases this with rfl | rfl
    · rfl
    · exact ⟨Nat.zero_lt_succ _, rfl⟩
  · intro a; fin_cases a <;> rfl
  · intro a; fin_cases a <;> rfl

theorem real_shapes :
    let check := c2rShapeError (realPlan.endpoint .forward) realPlan.axes
    check (some [4, 4]) = none ∧ check none = some .invalidShape ∧
    check (some [4]) = some .invalidShape ∧ check (some [4, 0]) = some .invalidShape ∧
    check (some [3, 4]) = some .unsupported ∧ check (some [4, 8]) = some .unsupported := by
  intro check; repeat' first | rfl | constructor

theorem r2r_factors :
    let p := { fftPlan with full := fun _ => 4, transform := .r2r (fun _ => .dctI) .inverse }
    p.factor 0 = 6 ∧ p.factor 0 ≠ p.full 0 ∧ p.scale .forward = (36 : ℝ)⁻¹ ∧
    p.scale .inverse = (36 : ℝ)⁻¹ ∧ effectiveKind .inverse .dctII = .dctIII ∧
    ¬ ValidRequest { p with full := fun _ => 1 } [] none [.dctI] := by
  intro p
  refine ⟨rfl, by decide, ?_, ?_, rfl, ?_⟩
  · norm_num [Plan.scale, p, fftPlan, Plan.factor, R2rKind.normalizationFactor, R2rNorm.scale]
  · norm_num [Plan.scale, p, fftPlan, Plan.factor, R2rKind.normalizationFactor, R2rNorm.scale]
  · intro h; exact dct1_rejects_len_one (h.2.2.2.2 0 List.mem_cons_self)

theorem r2r_representable_factor :
    R2rKind.normalizationFactor .dctI 5 = 8 ∧
    R2rKind.normalizationFactor .dstI 3 = 8 ∧
    R2rKind.normalizationFactor .dctII 4 = 8 ∧
    r2rErrorBounded 8 (fun _ : Fin 1 => 5) [0] none [.dctI] = none ∧
    r2rErrorBounded 9 (fun _ : Fin 1 => 5) [0] none [.dctI] = none ∧
    r2rErrorBounded 7 (fun _ : Fin 1 => 5) [0] none [.dctI] = some .invalidShape ∧
    r2rError (fun _ : Fin 1 => 5) [0] none [.dctI] = none ∧
    r2rErrorBounded 8 (fun _ : Fin 1 => 3) [0] none [.dstI] = none ∧
    r2rErrorBounded 9 (fun _ : Fin 1 => 3) [0] none [.dstI] = none ∧
    r2rErrorBounded 7 (fun _ : Fin 1 => 3) [0] none [.dstI] = some .invalidShape ∧
    r2rError (fun _ : Fin 1 => 3) [0] none [.dstI] = none ∧
    r2rErrorBounded 8 (fun _ : Fin 1 => 4) [0] none [.dctII] = none ∧
    r2rErrorBounded 9 (fun _ : Fin 1 => 4) [0] none [.dctII] = none ∧
    r2rErrorBounded 7 (fun _ : Fin 1 => 4) [0] none [.dctII] = some .invalidShape ∧
    r2rError (fun _ : Fin 1 => 4) [0] none [.dctII] = none ∧
    r2rErrorBounded 8 (fun _ : Fin 2 => 4) [0, 1] none [.dctII] = none ∧
    r2rErrorBounded 8 (fun i : Fin 2 => if i = 0 then 5 else 3) [0, 1] none [.dctI, .dstI] = none := by
  norm_num [r2rErrorBounded, r2rError, R2rKind.ValidLen, R2rKind.normalizationFactor,
    List.replicate_succ]

private def oop : Run := ⟨3, .forward, false, .pointToPoint, false⟩
private def ip : Run := { oop with inPlace := true }
private def initialMember : Member ℕ := ⟨5, 0, 3, .active .forward⟩
private def workspace : Workspace := ⟨3, false, .usable, 0⟩
private def scratch : Workspace := { workspace with scratch := 8 }
private def dead : Workspace := { scratch with state := .unusable }
private def doneMember := { initialMember with dst := 10 }
private def poisonedMember := { initialMember with carrier := .poisoned }

theorem dht_and_r2r_values :
    let dhtPlan := { fftPlan with transform := .dht .inverse }
    let cosine := { fftPlan with transform := .r2r (fun _ => .dctII) .none }
    globalTransform dhtPlan .forward (fun _ => 1) (fun _ => 0) = 1 ∧
    globalTransform dhtPlan .inverse (fun _ => 1) (fun _ => 0) = 1 ∧
    globalTransform cosine .forward (fun _ => 1) (fun _ => 0) = 16 := by
  norm_num [globalTransform, fftPlan, Plan.scale, Plan.factor, R2rNorm.scale, effectiveKind,
    PencilSpec.Spec.R2cNd.applyAxisList, PencilSpec.Spec.R2cNd.applyAxis,
    r2rCoeff, dftKernel, Finset.sum_range_succ]

theorem invalid_plan :
    inputError sourceLayout = none ∧ inputError (targetLayout (Equiv.refl _)) = some .invalidInputLayout ∧
    r2rError (fun _ : Fin 2 => 1) [0] none [.dctI] = some .invalidShape ∧
    r2rError (fun _ : Fin 2 => 2) [0, 1] none [.dctII] = none ∧
    r2rError (fun _ : Fin 2 => 2) [0] none [] = some .invalidKinds := by
  simp [inputError, sourceLayout, targetLayout, slab, Canonical, r2rError,
    R2rKind.ValidLen, List.replicate_succ]

theorem engine_options :
    let e : Engine := ⟨1, .fftw false 2 (by decide)⟩
    EngineAgreement (fun _ : Fin 2 => e) ∧
    ¬ EngineAgreement (fun _ : Fin 2 => { e with cpuThreads := 2 }) ∧
    ¬ EngineAgreement (fun r : Fin 2 => if r = 0 then e else ⟨1, .fftw true 2 (by decide)⟩) ∧
    OverlapContract false true .pointToPoint none ∧
    OverlapContract false true .allToAllv (some .unsupported) ∧
    OverlapContract true true .pointToPoint (some .unsupported) := by
  intro e
  exact ⟨⟨fun _ => rfl, fun _ => rfl⟩, fun h => absurd (h.1 0) (by decide),
    (fun h => by cases h.2 1), rfl, rfl, rfl⟩

theorem local_times :
    let times := fun r : Fin 2 => r.val + 4
    TimingContract true true times (fun r => some (times r)) 8 8 ∧
    TimingContract true false times (fun _ => none) 9 8 ∧
    ¬ TimingContract true true times (fun _ => some 9) 8 8 ∧
    ¬ TimingContract true true times (fun r => some (times r)) 7 8 := by
  intro times
  exact ⟨⟨fun _ => rfl, fun _ => rfl⟩, ⟨by simp, fun _ => rfl⟩,
    fun h => absurd (h.2 0) (by decide), fun h => absurd (h.1 rfl) (by decide)⟩

theorem workspace_reuse :
    RunContract oop .sameType 10 .oopStageErr initialMember doneMember workspace scratch ∧
    RunContract oop .sameType 10 .success initialMember doneMember scratch workspace ∧
    RunContract { oop with overlap := true } .sameType 10 .oopOverlapPanic
      initialMember doneMember workspace dead ∧
    ¬ RunContract oop .sameType 10 .success initialMember doneMember dead workspace := by
  simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, Completed, oop, initialMember,
    doneMember, workspace, scratch, dead]

theorem rank_failures :
    let localErrors := fun r : Fin 2 => RankFailure.localError r.val
    let panic := fun r : Fin 2 => if r = 0 then RankFailure.unwind else .peerPanicked
    AgreedFailure ip .sameType (fun _ => 10) .ipExecErr localErrors (fun _ => initialMember)
      (fun _ => poisonedMember) (fun _ => workspace) (fun _ => scratch) ∧
    AgreedFailure { oop with overlap := true } .sameType (fun _ => 10) .oopOverlapPanic panic
      (fun _ => initialMember) (fun _ => doneMember) (fun _ => workspace) (fun _ => dead) ∧
    ¬ AgreedFailure ip .sameType (fun _ => 10) .ipExecErr localErrors (fun _ => initialMember)
      (fun r => if r = 0 then poisonedMember else initialMember) (fun _ => workspace)
      (fun _ => scratch) := by
  intro localErrors panic
  refine ⟨⟨fun _ => ?_, fun r => ⟨r.val, rfl⟩⟩,
    ⟨fun _ => workspace_reuse.2.2.1, ⟨0, rfl⟩, ?_⟩, ?_⟩
  · simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, ip, oop,
      initialMember, workspace, scratch, poisonedMember]
  · intro r; fin_cases r; exact .inl rfl; exact .inr rfl
  · intro h; have wrong := h.1 1
    simp [RunContract, initialMember] at wrong

theorem carrier_poison :
    RunContract ip .sameType 10 .success initialMember { doneMember with carrier := .active .inverse }
      workspace scratch ∧
    RunContract ip .sameType 10 .ipExecErr initialMember poisonedMember workspace scratch ∧
    ¬ RunContract ip .sameType 10 .success poisonedMember doneMember workspace scratch ∧
    ¬ carrierSystem.Allowed .poisoned (.active .inverse) := by
  refine ⟨?_, ?_, ?_, poisoned_never_recovers _⟩ <;>
    simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, Completed, ip, oop, initialMember,
      doneMember, workspace, scratch, poisonedMember, ApiDir.flip]

theorem owner_rejection :
    resourceError ip true { initialMember with carrierOwner := 0 } workspace = some .workspaceMismatch ∧
    resourceError ip true poisonedMember workspace = some .invalidCarrierState ∧
    resourceError { ip with dir := .inverse } true initialMember workspace = some .invalidCarrierState ∧
    resourceError ip false initialMember workspace = some .unsupported ∧
    resourceError oop true initialMember { workspace with inPlaceOnly := true } = some .workspaceMismatch ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .invalidCarrierState)
      poisonedMember poisonedMember workspace scratch := by
  simp [resourceError, overlapUnsupported, OwnershipContract, RunContract, PreflightFailurePreservesState,
    ip, oop, initialMember, workspace, scratch, poisonedMember]

theorem preflight_order :
    let only := { workspace with inPlaceOnly := true }
    resourceError oop true initialMember only (some .invalidInputLayout) = some .invalidInputLayout ∧
    resourceError oop true initialMember { only with owner := 1 } (some .invalidInputLayout) =
      some .workspaceMismatch ∧
    RunContract oop .sameType 10 (.preflightErr .otherPreflight) initialMember initialMember only only ∧
    ¬ RunContract oop .sameType 10 (.preflightErr .workspaceMismatch) initialMember initialMember dead dead := by
  exact ⟨rfl, rfl, ⟨rfl, .inr rfl, rfl⟩, unusable_outside_contract _ _ _ _ _ _ _ _ rfl⟩

private def asymmetricStandaloneMembers : Fin 2 → Member ℕ := fun _ => initialMember
private def asymmetricStandaloneWorkspaces : Fin 2 → Workspace := fun r =>
  if r = 0 then { workspace with owner := 4 } else workspace
private def noStandaloneStructural : Fin 2 → Option Error := fun _ => none
private def asymmetricStandaloneErrors : Fin 2 → Error := fun r =>
  if r = 0 then .workspaceMismatch else .otherPreflight
private def mutatedStandaloneMembers : Fin 2 → Member ℕ := fun r =>
  if r = 0 then initialMember else { initialMember with dst := 99 }
private def structuralPrecedenceWorkspace : Fin 2 → Workspace := fun r =>
  if r = 0 then { workspace with inPlaceOnly := true } else workspace
private def structuralPrecedence : Fin 2 → Option Error := fun r =>
  if r = 0 then some .otherPreflight else none
private def overlapPrecedenceRun : Run := { oop with overlap := true, method := .allToAllv }

private def standaloneWitnessEncode (dir : ApiDir) (inPlace timing overlap : Bool) : ℕ :=
  (if dir = .inverse then 8 else 0) + (if inPlace then 4 else 0) +
    (if timing then 2 else 0) + (if overlap then 1 else 0)

private theorem standaloneWitnessEncode_injective : StandaloneOpEncodeInjective standaloneWitnessEncode := by
  intro d1 i1 t1 o1 d2 i2 t2 o2 h
  cases d1 <;> cases d2 <;> cases i1 <;> cases i2 <;>
    cases t1 <;> cases t2 <;> cases o1 <;> cases o2 <;>
    simp [standaloneWitnessEncode] at h ⊢

private def standaloneWitnessHeader : StandaloneHeader :=
  ⟨.single, standaloneWitnessEncode .forward false false false, 2, 2, 0⟩
private def standaloneWitnessHeaders : Fin 2 → StandaloneHeader := fun _ => standaloneWitnessHeader
private def standaloneWitnessMembers : Fin 2 → Member ℕ := fun _ => initialMember
private def standaloneWitnessOutputs : Fin 2 → Member ℕ := fun _ => Completed oop initialMember 10
private def standaloneWitnessWorkspaces : Fin 2 → Workspace := fun _ => workspace
private def inconsistentStandaloneHeaders : Fin 2 → StandaloneHeader := fun r =>
  if r = 0 then standaloneWitnessHeader
  else { standaloneWitnessHeader with operation := standaloneWitnessHeader.operation + 1 }
private def constantStandaloneEncode (_ : ApiDir) (_ _ _ : Bool) : ℕ := 0
private def inconsistentStandaloneRun : Run := { oop with dir := .inverse }
private def unwoundStandaloneOutputs : Fin 2 → Member ℕ := fun r =>
  if r = 0 then { initialMember with carrier := .poisoned }
  else { initialMember with dst := 99 }
private def unwoundStandaloneWorkspaces : Fin 2 → Workspace := fun r =>
  if r = 0 then workspace else dead

private theorem asymmetricStandalone_preflight_errors :
    standalonePreflightErrors oop .sameType asymmetricStandaloneMembers
      asymmetricStandaloneWorkspaces noStandaloneStructural true = some asymmetricStandaloneErrors := by
  decide

private theorem unwindStandalone_no_preflight :
    standalonePreflightErrors ip .sameType (fun _ : Fin 2 => initialMember)
      (fun _ => workspace) noStandaloneStructural true = none := by
  decide

private theorem standaloneWitness_entry :
    standaloneEntryError standaloneWitnessHeaders .agreed = none := by
  simp [standaloneEntryError, standaloneWitnessHeaders, standaloneWitnessHeader]

private theorem standaloneWitness_no_preflight :
    standalonePreflightErrors oop .sameType standaloneWitnessMembers
      standaloneWitnessWorkspaces noStandaloneStructural true = none := by
  decide

theorem checked_standalone_fft_preflight :
    standalonePreflightErrors oop .sameType asymmetricStandaloneMembers
      asymmetricStandaloneWorkspaces noStandaloneStructural true = some asymmetricStandaloneErrors ∧
    CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.preflightRejected asymmetricStandaloneErrors) asymmetricStandaloneMembers
      asymmetricStandaloneMembers asymmetricStandaloneWorkspaces asymmetricStandaloneWorkspaces ∧
    RunContract oop .sameType 10 (.preflightErr .workspaceMismatch) initialMember initialMember
      (asymmetricStandaloneWorkspaces 0) (asymmetricStandaloneWorkspaces 0) ∧
    RunContract oop .sameType 10 (.preflightErr .otherPreflight) initialMember initialMember
      (asymmetricStandaloneWorkspaces 0) (asymmetricStandaloneWorkspaces 0) ∧
    ¬ CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.preflightRejected (fun _ => .workspaceMismatch)) asymmetricStandaloneMembers
      asymmetricStandaloneMembers asymmetricStandaloneWorkspaces asymmetricStandaloneWorkspaces ∧
    ¬ CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.preflightRejected (fun _ => .otherPreflight)) asymmetricStandaloneMembers
      asymmetricStandaloneMembers asymmetricStandaloneWorkspaces asymmetricStandaloneWorkspaces ∧
    ¬ CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.preflightRejected asymmetricStandaloneErrors) asymmetricStandaloneMembers
      mutatedStandaloneMembers asymmetricStandaloneWorkspaces asymmetricStandaloneWorkspaces ∧
    (standalonePreflightErrors oop .sameType (fun _ : Fin 2 => initialMember)
      structuralPrecedenceWorkspace structuralPrecedence true).map (fun errs => errs 0) =
        some .otherPreflight ∧
    resourceError oop true initialMember (structuralPrecedenceWorkspace 0) none true =
      some .workspaceMismatch ∧
    (standalonePreflightErrors overlapPrecedenceRun .sameType
      (fun _ : Fin 2 => initialMember) structuralPrecedenceWorkspace structuralPrecedence true).map
      (fun errs => errs 0) = some .unsupported ∧
    ¬ CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.completed .success) asymmetricStandaloneMembers asymmetricStandaloneMembers
      (fun _ => dead) (fun _ => dead) ∧
    ¬ CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10)
      (fun _ => some .invalidShape) true (.completed .success) asymmetricStandaloneMembers
      asymmetricStandaloneMembers asymmetricStandaloneWorkspaces asymmetricStandaloneWorkspaces ∧
    CheckedStandaloneRun ip .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.unwound 0) (fun _ => initialMember) unwoundStandaloneOutputs
      (fun _ => workspace) unwoundStandaloneWorkspaces ∧
    standaloneEntryError standaloneWitnessHeaders .agreed = none ∧
    CheckedStandaloneCall standaloneWitnessEncode standaloneWitnessHeaders .agreed oop .sameType
      (fun _ : Fin 2 => 10) noStandaloneStructural (.completed .success)
      standaloneWitnessMembers standaloneWitnessOutputs standaloneWitnessWorkspaces
      standaloneWitnessWorkspaces ∧
    standaloneEntryError standaloneWitnessHeaders .mismatch = some .otherPreflight ∧
    resourceError oop true (standaloneWitnessMembers 0) (asymmetricStandaloneWorkspaces 0) =
      some .workspaceMismatch ∧
    standalonePreflightErrors oop .sameType standaloneWitnessMembers asymmetricStandaloneWorkspaces
      noStandaloneStructural false = some (fun _ => .otherPreflight) ∧
    ¬ CheckedStandaloneCall standaloneWitnessEncode standaloneWitnessHeaders .mismatch oop .sameType
      (fun _ : Fin 2 => 10) noStandaloneStructural
      (.preflightRejected asymmetricStandaloneErrors) standaloneWitnessMembers
      standaloneWitnessMembers asymmetricStandaloneWorkspaces asymmetricStandaloneWorkspaces ∧
    ¬ CheckedStandaloneCall standaloneWitnessEncode standaloneWitnessHeaders .mismatch oop .sameType
      (fun _ : Fin 2 => 10) noStandaloneStructural (.completed .success)
      standaloneWitnessMembers standaloneWitnessOutputs asymmetricStandaloneWorkspaces
      asymmetricStandaloneWorkspaces ∧
    ¬ CheckedStandaloneRun ip .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.completed .ipPanic) (fun _ => initialMember) (fun _ => poisonedMember)
      (fun _ => workspace) (fun _ => workspace) ∧
    ¬ CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural true
      (.completed (.preflightErr .otherPreflight)) standaloneWitnessMembers
      standaloneWitnessMembers standaloneWitnessWorkspaces standaloneWitnessWorkspaces ∧
    standaloneEntryError inconsistentStandaloneHeaders .agreed = some .otherPreflight ∧
    ¬ CheckedStandaloneCall constantStandaloneEncode standaloneWitnessHeaders .agreed oop .sameType
      (fun _ : Fin 2 => 10) noStandaloneStructural (.completed .success)
      standaloneWitnessMembers standaloneWitnessOutputs standaloneWitnessWorkspaces
      standaloneWitnessWorkspaces ∧
    ¬ CheckedStandaloneCall standaloneWitnessEncode standaloneWitnessHeaders .agreed
      inconsistentStandaloneRun .sameType (fun _ : Fin 2 => 10) noStandaloneStructural
      (.completed .success) standaloneWitnessMembers standaloneWitnessOutputs
      standaloneWitnessWorkspaces standaloneWitnessWorkspaces := by
  have hAsymmetric := asymmetricStandalone_preflight_errors
  have hAsymChecked : CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10)
      noStandaloneStructural true (.preflightRejected asymmetricStandaloneErrors)
      asymmetricStandaloneMembers asymmetricStandaloneMembers asymmetricStandaloneWorkspaces
      asymmetricStandaloneWorkspaces := by
    simp [CheckedStandaloneRun, hAsymmetric, PreflightFailurePreservesState,
      asymmetricStandaloneMembers, asymmetricStandaloneWorkspaces, noStandaloneStructural,
      workspace]
  have hUnwindChecked : CheckedStandaloneRun ip .sameType (fun _ : Fin 2 => 10)
      noStandaloneStructural true (.unwound 0) (fun _ => initialMember)
      unwoundStandaloneOutputs (fun _ => workspace) unwoundStandaloneWorkspaces := by
    unfold CheckedStandaloneRun
    rw [unwindStandalone_no_preflight]
    constructor
    · intro r; simp [workspace]
    · constructor
      · intro r; exact Or.inl rfl
      · simp [RunContract, resourceError, OwnershipContract, overlapUnsupported,
          unwoundStandaloneOutputs, unwoundStandaloneWorkspaces, ip, oop, initialMember, workspace]
  have hGoodEntry := standaloneWitness_entry
  have hGoodRun : CheckedStandaloneRun oop .sameType (fun _ : Fin 2 => 10)
      noStandaloneStructural true (.completed .success) standaloneWitnessMembers
      standaloneWitnessOutputs standaloneWitnessWorkspaces standaloneWitnessWorkspaces := by
    unfold CheckedStandaloneRun
    rw [standaloneWitness_no_preflight]
    constructor
    · intro r; simp [standaloneWitnessWorkspaces, workspace]
    · constructor
      · intro r; exact Or.inl rfl
      · simp [RunContract, resourceError, OwnershipContract, overlapUnsupported,
          standaloneWitnessMembers, standaloneWitnessOutputs, standaloneWitnessWorkspaces,
          oop, initialMember, workspace, Completed]
  have hDeadReject := checkedStandaloneRun_unusable_rejected oop .sameType
    (fun _ : Fin 2 => 10) noStandaloneStructural true (.completed .success)
    asymmetricStandaloneMembers asymmetricStandaloneMembers (fun _ => dead) (fun _ => dead) 0 rfl
  have hInvalidStructural := checkedStandaloneRun_invalid_structural_rejected oop .sameType
    (fun _ : Fin 2 => 10) (fun _ => some .invalidShape) true (.completed .success)
    asymmetricStandaloneMembers asymmetricStandaloneMembers asymmetricStandaloneWorkspaces
    asymmetricStandaloneWorkspaces 0 ⟨by decide, by decide⟩
  have hPrecedence := checkedStandaloneRun_pins_structural_before_inPlaceOnly oop
    overlapPrecedenceRun .sameType 0 (fun _ : Fin 2 => initialMember)
    structuralPrecedenceWorkspace structuralPrecedence rfl rfl rfl rfl rfl (by decide)
  have hGoodCall : CheckedStandaloneCall standaloneWitnessEncode standaloneWitnessHeaders .agreed
      oop .sameType (fun _ : Fin 2 => 10) noStandaloneStructural (.completed .success)
      standaloneWitnessMembers standaloneWitnessOutputs standaloneWitnessWorkspaces
      standaloneWitnessWorkspaces := by
    refine ⟨standaloneWitnessEncode_injective, ?_, ?_⟩
    · intro _
      exact ⟨rfl, ⟨false, rfl⟩⟩
    · simpa [hGoodEntry] using hGoodRun
  have hMismatchEntry : standaloneEntryError standaloneWitnessHeaders .mismatch =
      some .otherPreflight := by
    simp [standaloneEntryError, standaloneWitnessHeaders, standaloneWitnessHeader]
  have hMismatchLocal : resourceError oop true (standaloneWitnessMembers 0)
      (asymmetricStandaloneWorkspaces 0) = some .workspaceMismatch := by
    decide
  have hMismatchPreflight : standalonePreflightErrors oop .sameType standaloneWitnessMembers
      asymmetricStandaloneWorkspaces noStandaloneStructural false = some (fun _ => .otherPreflight) := by
    decide
  refine ⟨hAsymmetric, hAsymChecked, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hDeadReject,
    hInvalidStructural, hUnwindChecked, hGoodEntry, hGoodCall, hMismatchEntry, hMismatchLocal,
    hMismatchPreflight, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold RunContract
    refine ⟨rfl, Or.inl ?_, ?_⟩
    · simp [resourceError, OwnershipContract, overlapUnsupported,
        asymmetricStandaloneWorkspaces, oop, initialMember, workspace]
    · rfl
  · unfold RunContract
    refine ⟨rfl, Or.inr ?_, ?_⟩
    · simp [resourceError, oop]
    · rfl
  · intro h
    simp [CheckedStandaloneRun, hAsymmetric] at h
    rcases h with ⟨_, _, ⟨herrors, _⟩⟩
    have h1 := congrFun herrors 1
    simp [asymmetricStandaloneErrors] at h1
  · intro h
    simp [CheckedStandaloneRun, hAsymmetric] at h
    rcases h with ⟨_, _, ⟨herrors, _⟩⟩
    have h0 := congrFun herrors 0
    simp [asymmetricStandaloneErrors] at h0
  · intro h
    simp only [CheckedStandaloneRun, hAsymmetric] at h
    rcases h with ⟨_, _, ⟨_, hpreserves⟩⟩
    have h1 := hpreserves 1
    unfold PreflightFailurePreservesState at h1
    change (mutatedStandaloneMembers 1, asymmetricStandaloneWorkspaces 1) =
      (asymmetricStandaloneMembers 1, asymmetricStandaloneWorkspaces 1) at h1
    have hdst := congrArg (fun p : Member ℕ × Workspace => p.1.dst) h1
    norm_num [mutatedStandaloneMembers, asymmetricStandaloneMembers, initialMember] at hdst
  · simpa using hPrecedence.1
  · simpa using hPrecedence.2.1
  · simpa using hPrecedence.2.2
  · intro h
    have hrun := h.2.2
    simp [CheckedStandaloneRun, hMismatchEntry, hMismatchPreflight] at hrun
    rcases hrun with ⟨_, _, ⟨herrors, _⟩⟩
    have h0 := congrFun herrors 0
    simp [asymmetricStandaloneErrors] at h0
  · intro h
    have hrun := h.2.2
    simp [CheckedStandaloneRun, hMismatchEntry, hMismatchPreflight] at hrun
  · intro h
    have hrun := h.2.2
    simp [unwindStandalone_no_preflight] at hrun
  · intro h
    have hrun := h.2.2
    simp [standaloneWitness_no_preflight] at hrun
  · simp [standaloneEntryError, inconsistentStandaloneHeaders, standaloneWitnessHeader]
  · intro h
    have hbad : ¬ StandaloneOpEncodeInjective constantStandaloneEncode := by
      intro henc
      have hcode := henc .forward false false false .inverse false false false rfl
      exact (by decide : ApiDir.forward ≠ ApiDir.inverse) hcode.1
    exact hbad h.1
  · intro h
    have hconsistent := h.2.1 hGoodEntry
    rcases hconsistent with ⟨_, ⟨timing, hoperation⟩⟩
    have hencoded : standaloneWitnessEncode .forward false false false =
        standaloneWitnessEncode .inverse false timing false := by
      simpa [standaloneWitnessHeaders, standaloneWitnessHeader,
        inconsistentStandaloneRun, oop] using hoperation
    have hflags := standaloneWitnessEncode_injective .forward false false false
      .inverse false timing false hencoded
    exact (by decide : ApiDir.forward ≠ ApiDir.inverse) hflags.1

private def badMember := { poisonedMember with carrierOwner := 0 }
private def overlapIp : Run := { ip with overlap := true }

/-- #371: a failed descriptor re-agreement (`descriptorReady = false`) reports
`otherPreflight` ahead of the overlap, ownership and carrier checks, but never for
an in-place run of a plan that is not same-type, and changes nothing. With the
descriptor ready, the resource order and a structural error are unchanged. -/
theorem pre_resource_preparation_failed :
    resourceError ip true { initialMember with carrierOwner := 0 } workspace none false =
      some .otherPreflight ∧
    resourceError ip true poisonedMember workspace none false = some .otherPreflight ∧
    resourceError overlapIp true badMember workspace none false = some .otherPreflight ∧
    resourceError ip false initialMember workspace none false = some .unsupported ∧
    resourceError overlapIp true badMember workspace (descriptorReady := true) = some .unsupported ∧
    resourceError ip true badMember workspace (descriptorReady := true) = some .workspaceMismatch ∧
    resourceError oop true initialMember workspace (some .invalidInputLayout)
      (descriptorReady := true) = some .invalidInputLayout ∧
    RunContract overlapIp .sameType 10 (.preflightErr .otherPreflight) badMember badMember
      workspace workspace ∧
    RunContract overlapIp .sameType 10 (.preflightErr .unsupported) badMember badMember
      workspace workspace ∧
    ¬ RunContract overlapIp .sameType 10 (.preflightErr .workspaceMismatch) badMember badMember
      workspace workspace ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .invalidCarrierState) badMember badMember
      workspace workspace ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .otherPreflight) poisonedMember initialMember
      workspace workspace ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .otherPreflight) poisonedMember poisonedMember
      workspace scratch ∧
    ¬ RunContract ip .sameType 10 (.preflightErr .otherPreflight) poisonedMember poisonedMember
      dead dead ∧
    ¬ RunContract ip .realToComplex 10 (.preflightErr .otherPreflight) initialMember initialMember
      workspace workspace := by
  simp [resourceError, overlapUnsupported, OwnershipContract, RunContract,
    PreflightFailurePreservesState, ip, oop, overlapIp, initialMember, poisonedMember, badMember,
    workspace, scratch, dead]

theorem misplaced_real_axis :
    let p := { fftPlan with transform := .r2c 0 .backward }
    ∀ planes x y ws next, ¬ SingleRun p oop 0 0 planes .success x y ws next := by
  intro p planes x y ws next h
  obtain ⟨listed, shape, _, resolved, _, axes, _, eq, last, _⟩ := h.1.2
  rw [resolved] at eq
  cases Option.some.inj eq
  exact Fin.zero_ne_one last

theorem invalid_spectrum :
    RunContract oop (.complexToReal false) 10 .invalidSpectrum initialMember initialMember
      workspace scratch ∧
    ¬ RunContract oop (.complexToReal false) 10 .invalidSpectrum initialMember doneMember
      workspace scratch ∧
    ¬ RunContract oop (.complexToReal false) 10 .success initialMember doneMember workspace scratch := by
  simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, oop, initialMember, doneMember, workspace, scratch]

private def zeroPlane : Plane := ⟨true, 0, 0, 0⟩
private def badPlane : Plane := ⟨true, 1, 0, 1⟩

theorem endpoint_planes :
    SpectrumAccepted 1 2 0 0 (fun _ _ => zeroPlane) ∧
    ¬ SpectrumAccepted 1 2 0 0 (fun b _ => if b = 1 then badPlane else zeroPlane) ∧
    ¬ SpectrumAccepted 4 1 0 0 (fun _ k => if k = 2 then badPlane else zeroPlane) ∧
    SpectrumAccepted 5 1 0 0 (fun _ k => if k = 2 then badPlane else zeroPlane) ∧
    ¬ SpectrumAccepted 1 1 0 0 (fun _ _ => { zeroPlane with finite := false }) := by
  have good : SpectrumPlaneAccepted 0 0 0 0 0 := exactHermitian_accepted 0 0 0 le_rfl le_rfl le_rfl
  have bad : ¬ SpectrumPlaneAccepted 0 0 1 0 1 := by norm_num [SpectrumPlaneAccepted]
  refine ⟨fun _ _ _ => ⟨rfl, good⟩, fun h => bad (h 1 0 (.inl ⟨by decide, rfl⟩)).2,
    fun h => bad (h 0 2 (.inr ⟨by decide, by decide, rfl⟩)).2, ?_, ?_⟩
  · intro b k hk
    obtain ⟨_, rfl⟩ := (odd_gt_one_only_dc 5 k (by decide)).mp hk
    exact ⟨rfl, good⟩
  · intro h; exact Bool.noConfusion (h 0 0 (.inl ⟨by decide, rfl⟩)).1

private def headers (src dst : ℕ) : Fin 2 → Header := fun _ => ⟨.collection, 7, 1, src, dst⟩

theorem count_rejection :
    let c : PencilSpec.Spec.DistributedFft.Collection 2 1 ℕ :=
      ⟨oop, headers 1 0, rfl, .agreed, fun _ _ => none, fun _ _ => .sameType, fun _ _ => 10⟩
    ∀ b, CollectionStep c .enter (.rejected (fun _ => .countMismatch)) (.ready b) (.returned b) ∧
      ¬ CollectionStep c .enter .accepted (.ready b) (.running b) := by
  intro c b
  have err : entryError c.headers c.descriptor c.run = some .countMismatch := by
    simp [c, headers, entryError]
  refine ⟨.entryFailure err, ?_⟩
  intro step
  cases step with | begin ok => exact absurd ok.1 (by rw [err]; simp)

theorem single_spectrum :
    let p : Plan 2 := ⟨fun _ => 1, [0], by decide, by decide, .c2r 0 .backward, []⟩
    let data : Member (Fin p.extra.prod → Field 2) :=
      ⟨fun _ _ => Complex.I, fun _ _ => 0, 3, .active .forward⟩
    SingleRun p oop 0 0 (fun _ _ => badPlane) .invalidSpectrum data data workspace scratch ∧
    ¬ SingleRun p oop 0 0 (fun _ _ => badPlane) .success data data workspace scratch := by
  intro p data
  have rejected : ¬ SpectrumAccepted 1 p.extra.prod 0 0 (fun _ _ => badPlane) := by
    intro h
    have := (h ⟨0, by decide⟩ 0 (.inl ⟨by decide, rfl⟩)).2
    norm_num [SpectrumPlaneAccepted, badPlane] at this
  constructor
  · have valid : ValidTransform p := by
      refine ⟨fun _ => Nat.zero_lt_succ _, [0], some [1], [], rfl, [0], [1],
        by decide, rfl, rfl, rfl, rfl, ?_, ?_⟩
      · intro i hi
        have eq : i = 0 := by change i < 1 at hi; omega
        subst i; exact ⟨Nat.zero_lt_succ _, rfl⟩
      · intro a; fin_cases a <;> rfl
    refine ⟨valid, .complexToReal false, ⟨?_, false, rfl, iff_of_false (by decide) rejected⟩, ?_⟩
    · intro b k hk _
      obtain ⟨_, rfl⟩ := (odd_gt_one_only_dc 1 k (by decide)).mp hk
      refine ⟨{fun _ => 0}, ?_, ?_⟩
      · intro g
        simp only [Finset.mem_singleton]
        constructor
        · rintro rfl; exact ⟨rfl, fun _ => Nat.zero_lt_succ _⟩
        · intro h; funext i; exact Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ (h.2 i))
      · simp [boundaryValues, p, data, oop, badPlane, FftNorm.backwardScale, transverseInverse,
          PencilSpec.Spec.R2cNd.applyAxisList]
    · simp [RunContract, resourceError, overlapUnsupported, OwnershipContract, oop, workspace, scratch]
  · rintro ⟨_, kind, ⟨_, accepted, rfl, ha⟩, ok⟩
    have hf : accepted = false := Bool.eq_false_iff.mpr (fun h => rejected (ha.mp h))
    subst accepted
    exact ok.2.2.2.2.2.2.1 rfl

theorem entry_precedence :
    entryError (headers 0 1) .mismatch oop = some .countMismatch ∧
    entryError (headers 0 0) .mismatch oop = some .empty ∧
    entryError (headers 2 2) .mismatch oop = some .headerMismatch ∧
    entryError (headers 2 2) .preparationError oop = some .descriptor ∧
    entryError (headers 2 2) .agreed { ip with overlap := true } = some (.member 0 .unsupported) ∧
    entryError (fun r : Fin 2 => { headers 0 1 r with call := if r = 0 then .collection else .single })
      .agreed oop = some .headerMismatch := by
  unfold entryError; decide

private def calls : PencilSpec.Spec.DistributedFft.Collection 2 3 ℕ :=
  ⟨oop, headers 3 3, rfl, .agreed, fun _ _ => none, fun _ _ => .sameType, fun _ _ => 10⟩
theorem collection_dc :
    let c : PencilSpec.Spec.DistributedFft.Collection 2 3 ℂ :=
      ⟨oop, headers 3 3, rfl, .agreed, fun _ _ => none, fun _ _ => .sameType, fun _ _ => 4⟩
    let project := fun (_ : Fin 2) (field : Fin fftPlan.extra.prod → PencilSpec.Spec.DistributedFft.Field 2) =>
      field ⟨0, by decide⟩ (fun _ => 0)
    let values := fun config => CollectionValues fftPlan config (fun _ _ _ => 1) project
      0 0 (fun _ _ _ => zeroPlane)
    values c ∧ ¬ values { c with expected := fun _ _ => 1 } := by
  intro c project values
  have valid : ValidTransform fftPlan := (legal_route (Equiv.refl _)).1.2.2.2.2.2
  refine ⟨⟨valid, fun _ _ => ⟨rfl, two_layouts.2.2.symm⟩⟩, ?_⟩
  intro h
  have bad : (1 : ℂ) = 4 := (h.2 0 0).2.trans two_layouts.2.2
  norm_num at bad

private def batch : Batch 2 3 ℕ := ⟨fun _ _ => initialMember, fun _ => workspace⟩
private def afterFailure : Batch 2 3 ℕ :=
  ⟨fun _ i => if i = 2 then initialMember else doneMember, fun _ => scratch⟩
private def failure : Fin 2 → CollectionError := fun _ => .member 1 .stage

private theorem canRun : Prepared calls batch := by
  refine ⟨?_, fun _ => rfl, fun _ _ => ?_⟩
  · simp [entryError, calls, headers, oop, overlapUnsupported]
  · rfl

theorem member_panic : (collectionSystem calls).Reachable .aborted ∧
    ∀ t, ¬ (collectionSystem calls).next .aborted t :=
  ⟨panic_reachable calls batch canRun 1 (by intro _ _ _ h; cases h), aborted_terminal calls⟩

theorem member_preflight :
    let check : Fin 2 → Fin 3 → Option PencilSpec.Spec.DistributedFft.Error :=
      fun r i => if r = 1 ∧ i = 2 then some .invalidInputLayout else none
    let rejected := { calls with checks := check }
    let errors : Fin 2 → CollectionError := fun r =>
      if r = 1 then .member 2 .invalidInputLayout else .peerPreflight 2
    CollectionStep rejected .enter (.rejected errors) (.ready batch) (.returned batch) ∧
    ¬ Prepared rejected batch := by
  intro check rejected errors
  have first : FirstRejected rejected batch 2 := by
    refine ⟨?_, ⟨1, by intro h; cases h⟩⟩
    intro i hi r
    fin_cases i <;> fin_cases r <;> first | rfl | contradiction
  have eq : errors = memberError rejected batch 2 := by funext r; fin_cases r <;> rfl
  rw [eq]
  exact ⟨.memberFailure canRun.1 first, (by intro h; cases h.2.2 1 2)⟩

theorem execution_prefix :
    CollectionStep calls (.fail 1) (.rejected failure) (.running batch) (.returned afterFailure) ∧
    ¬ FailureAt calls 1 batch batch failure ∧
    ¬ FailureAt calls 1 batch { afterFailure with member := fun _ _ => doneMember } failure ∧
    ¬ FailureAt calls 1 batch afterFailure (fun _ => .peerExecution 1) := by
  refine ⟨.fail canRun ⟨⟨0, .stage, rfl⟩, fun _ => ⟨?_, ?_⟩,
    .inr fun _ => .inr ⟨rfl, .inr (.inl ⟨rfl, workspace_reuse.1⟩)⟩⟩, ?_, ?_, ?_⟩
  · intro j hj
    have eq : j = 0 := Fin.ext (by change j.val < 1 at hj; omega)
    subst j; exact ⟨rfl, by intro h; cases h⟩
  · intro j hj
    have eq : j = 2 := Fin.ext (by change 1 < j.val at hj; change _ = 2; omega)
    subst j; rfl
  · intro h; exact absurd (h.2.1 0 |>.1 0 (by decide)).1 (by decide)
  · intro h; exact absurd ((h.2.1 0).2 2 (by decide)) (by decide)
  · rintro ⟨⟨_, _, eq⟩, _⟩; cases eq

private def ipCalls : PencilSpec.Spec.DistributedFft.Collection 2 3 ℕ := { calls with run := ip }
private def ipDone : Batch 2 3 ℕ :=
  ⟨fun _ i => if i = 0 then { doneMember with carrier := .active .inverse } else initialMember,
    fun _ => workspace⟩
private def oopDone : Batch 2 3 ℕ :=
  ⟨fun _ i => if i = 0 then doneMember else initialMember, fun _ => workspace⟩
private def written (b : Batch 2 3 ℕ) : Batch 2 3 ℕ :=
  { b with member := fun r i => if i = 1 then doneMember else b.member r i }
private def unready : Fin 2 → CollectionError := fun _ => .member 1 .otherPreflight

/-- #358: member 1 fails before its transaction, on every rank, after member 0
committed. In place the carriers stay active. Changing member 1 or the workspace,
in place or out of place, or naming a preflight error other than `otherPreflight`
is still rejected. -/
theorem member_before_transaction :
    CollectionStep ipCalls (.fail 1) (.rejected unready) (.running batch) (.returned ipDone) ∧
    CollectionStep calls (.fail 1) (.rejected unready) (.running batch) (.returned oopDone) ∧
    ¬ FailureAt ipCalls 1 batch (written ipDone) unready ∧
    ¬ FailureAt calls 1 batch (written oopDone) unready ∧
    ¬ FailureAt ipCalls 1 batch ipDone (fun _ => .member 1 .workspaceMismatch) ∧
    ¬ FailureAt ipCalls 1 batch { ipDone with work := fun _ => scratch } unready ∧
    ¬ FailureAt calls 1 batch { oopDone with work := fun _ => scratch } unready := by
  have head (c : PencilSpec.Spec.DistributedFft.Collection 2 3 ℕ) (after : Batch 2 3 ℕ)
      (done : ∀ r, after.member r 0 = Completed c.run initialMember 10)
      (kinds : ∀ r i, c.kinds r i = .sameType) (expected : ∀ r i, c.expected r i = 10) (r) :
      ∀ i < (1 : Fin 3), after.member r i = Completed c.run (batch.member r i) (c.expected r i) ∧
        c.kinds r i ≠ .complexToReal false := by
    intro i hi
    have eq : i = 0 := Fin.ext (by change i.val < 1 at hi; omega)
    subst i
    rw [kinds, expected]
    exact ⟨done r, by intro h; cases h⟩
  have tail (after : Batch 2 3 ℕ) (r) (same : after.member r 2 = initialMember) :
      ∀ i > (1 : Fin 3), after.member r i = batch.member r i := by
    intro i hi
    have eq : i = 2 := Fin.ext (by change 1 < i.val at hi; change _ = 2; omega)
    subst i; exact same
  have canRunIp : Prepared ipCalls batch := by
    refine ⟨?_, fun _ => rfl, fun _ _ => ?_⟩
    · simp [entryError, ipCalls, calls, headers, ip, oop, overlapUnsupported]
    · rfl
  refine ⟨.fail canRunIp ⟨⟨0, _, rfl⟩, fun r => ⟨head ipCalls ipDone (fun _ => rfl)
      (fun _ _ => rfl) (fun _ _ => rfl) r, tail ipDone r rfl⟩,
      .inl fun _ => ⟨_, rfl, rfl, .inr rfl, rfl⟩⟩,
    .fail canRun ⟨⟨0, _, rfl⟩, fun r => ⟨head calls oopDone (fun _ => rfl)
      (fun _ _ => rfl) (fun _ _ => rfl) r, tail oopDone r rfl⟩,
      .inl fun _ => ⟨_, rfl, rfl, .inr rfl, rfl⟩⟩, ?_, ?_, ?_, ?_, ?_⟩
  · intro h
    rcases h.2.2 with pre | failed
    · obtain ⟨-, -, -, -, same⟩ := pre 0
      exact absurd (congrArg Prod.fst same) (by decide)
    rcases failed 0 with ⟨-, -, rc⟩ | ⟨op, -⟩
    · exact absurd rc.2.2.2.2.2.2.2.1 (by decide)
    · exact absurd op (by decide)
  · intro h
    rcases h.2.2 with pre | failed
    · obtain ⟨-, -, -, -, same⟩ := pre 0
      exact absurd (congrArg Prod.fst same) (by decide)
    rcases failed 0 with ⟨ip, -⟩ | ⟨-, ⟨e, -⟩ | ⟨e, -⟩ | ⟨e, -⟩⟩
    · exact absurd ip (by decide)
    · exact absurd e (by decide)
    · exact absurd e (by decide)
    · exact absurd e (by decide)
  · intro h
    rcases h.2.2 with pre | failed
    · obtain ⟨e, he, -, err, -⟩ := pre 0
      obtain ⟨-, rfl⟩ := CollectionError.member.inj he
      revert err
      decide
    rcases failed 0 with ⟨-, -, rc⟩ | ⟨op, -⟩
    · exact absurd rc.2.2.2.2.2.2.2.1 (by decide)
    · exact absurd op (by decide)
  · intro h
    rcases h.2.2 with pre | failed
    · obtain ⟨-, -, -, -, same⟩ := pre 0
      exact absurd (congrArg Prod.snd same) (by decide)
    rcases failed 0 with ⟨-, -, rc⟩ | ⟨op, -⟩
    · exact absurd rc.2.2.2.2.2.2.2.1 (by decide)
    · exact absurd op (by decide)
  · intro h
    rcases h.2.2 with pre | failed
    · obtain ⟨-, -, -, -, same⟩ := pre 0
      exact absurd (congrArg Prod.snd same) (by decide)
    rcases failed 0 with ⟨ip, -⟩ | ⟨-, ⟨e, -⟩ | ⟨e, -⟩ | ⟨e, -⟩⟩
    · exact absurd ip (by decide)
    · exact absurd e (by decide)
    · exact absurd e (by decide)
    · exact absurd e (by decide)

private def mixedIp : Batch 2 3 ℕ :=
  { ipDone with member := fun r i =>
      if r = 0 ∧ i = 1 then { initialMember with carrier := .poisoned } else ipDone.member r i }
private def mixedErrors : Fin 2 → CollectionError :=
  fun r => if r = 0 then .member 1 .stage else .member 1 .otherPreflight

/-- #358: rank 0's poisoned member 1 and rank 1's pre-transaction failure each
satisfy their own predicate, and the prefix and suffix hold, but Rust agrees
both failures across ranks, so `FailureAt` rejects the mix. -/
theorem mixed_member_outcome :
    (∀ r, (∀ i < (1 : Fin 3), mixedIp.member r i = Completed ip (batch.member r i) 10 ∧
        ipCalls.kinds r i ≠ .complexToReal false) ∧
      ∀ i > (1 : Fin 3), mixedIp.member r i = batch.member r i) ∧
    FailedMember ip .sameType 10 1 initialMember (mixedIp.member 0 1) workspace workspace
      (mixedErrors 0) ∧
    PreTransactionFailure ip .sameType 10 1 initialMember (mixedIp.member 1 1) workspace workspace
      (mixedErrors 1) ∧
    ¬ FailureAt ipCalls 1 batch mixedIp mixedErrors := by
  refine ⟨fun r => ⟨fun i hi => ?_, fun i hi => ?_⟩,
    .inl ⟨rfl, ⟨_, rfl⟩, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩,
    ⟨_, rfl, rfl, .inr rfl, rfl⟩, fun h => ?_⟩
  · have eq : i = 0 := Fin.ext (by change i.val < 1 at hi; omega)
    subst i
    fin_cases r <;> exact ⟨rfl, by intro h; cases h⟩
  · have eq : i = 2 := Fin.ext (by change 1 < i.val at hi; change _ = 2; omega)
    subst i
    fin_cases r <;> rfl
  rcases h.2.2 with pre | failed
  · obtain ⟨-, -, -, -, same⟩ := pre 0
    exact absurd (congrArg Prod.fst same) (by decide)
  rcases failed 1 with ⟨-, -, rc⟩ | ⟨op, -⟩
  · exact absurd rc.2.2.2.2.2.2.2.1 (by decide)
  · exact absurd op (by decide)

end Distributed

open PencilSpec.Spec.IoPersistence PencilSpec.Spec.Collectives

/-! ## pencil-io pre-agreement and catalog scalar contracts -/

private def primaryAgreed : Fin 2 → PrimaryDescriptorInput Nat :=
  fun _ => ⟨7, true, true, 104, 9, true⟩

private theorem primary_agreement_reduction :
    DescriptorAgreement .single (fun r => (primaryAgreed r).payload) (fun _ => .proceed) := by
  have hOp : Agrees (fun r => (primaryAgreed r).operation) := by
    simp [Agrees, CollectiveAgree, primaryAgreed]
  have hValid : ∀ r, (primaryAgreed r).osBytesOk = true ∧ (primaryAgreed r).hasNoNul = true := by
    intro r; simp [primaryAgreed]
  have hLen : Agrees (fun r => (primaryAgreed r).byteLen) ∧
      ∀ r, (primaryAgreed r).byteLen ≤ PublicPerRankDescriptorMax := by
    constructor
    · simp [Agrees, CollectiveAgree, primaryAgreed]
    · intro r; simp [primaryAgreed, PublicPerRankDescriptorMax]
  have hTotal : 2 * (primaryAgreed 0).byteLen ≤ PublicTotalDescriptorMax := by decide
  have hAlloc : ∀ r, (primaryAgreed r).gatherAllocOk = true := by intro r; rfl
  have reduction := fullDescriptorAgreement_reduces_to_descriptorAgreement
    .single primaryAgreed (fun _ => .proceed) hOp hValid hLen hTotal hAlloc
  apply reduction.mp
  refine ⟨fun _ => .proceed, ?_, ?_⟩
  · intro r
    simp [fullDescriptorGate, primaryAgreed, PrimaryDescriptorInput.localError,
      PrimaryDescriptorInput.header, Agrees, CollectiveAgree,
      PublicPerRankDescriptorMax, PublicTotalDescriptorMax]
  · intro r; rfl

private def mixedPrimary : Fin 2 → PrimaryDescriptorInput Nat := fun r =>
  if r.val = 0 then ⟨7, true, true, 104, 9, true⟩ else ⟨7, true, false, 104, 9, true⟩

private theorem mixed_primary_preflight :
    FullDescriptorAgreementContract .single mixedPrimary
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectiveDescriptorMismatch
        else .rejectBefore .fileOpen .invalidPath) := by
  intro r
  fin_cases r <;> simp [fullDescriptorGate, mixedPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary,
    PublicPerRankDescriptorMax]

private def heterogeneousPrimary : Fin 2 → PrimaryDescriptorInput Nat := fun r =>
  if r.val = 0 then ⟨7, false, true, 104, 9, true⟩ else ⟨7, true, true, 65537, 9, true⟩

private theorem heterogeneous_primary_errors :
    FullDescriptorAgreementContract .single heterogeneousPrimary
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .invalidPath
        else .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  fin_cases r <;> simp [fullDescriptorGate, heterogeneousPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary,
    PublicPerRankDescriptorMax]

private def allocationFailurePrimary : Fin 2 → PrimaryDescriptorInput Nat := fun r =>
  if r.val = 0 then ⟨7, true, true, 104, 9, true⟩ else ⟨7, true, true, 104, 9, false⟩

private theorem primary_gather_reservation_failure :
    FullDescriptorAgreementContract .single allocationFailurePrimary
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectivePrecondition
        else .rejectBefore .fileOpen .allocationFailed) := by
  intro r
  fin_cases r <;> simp [fullDescriptorGate, allocationFailurePrimary,
    PrimaryDescriptorInput.localError, PrimaryDescriptorInput.header, Agrees, CollectiveAgree,
    Access.boundary, PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

private def mixedOptions : Fin 2 → OptionsControlInput Nat := fun r =>
  if r.val = 0 then ⟨some 1, true, true, 3, true⟩ else ⟨none, true, true, 3, true⟩

private theorem mixed_options_preflight :
    OptionsControlAgreementContract mixedOptions
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectivePrecondition
        else .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  fin_cases r <;> simp [optionsControlGate, mixedOptions, OptionsControlInput.localError,
    PublicPerRankDescriptorMax]

private def mismatchPathBytes : List UInt8 := List.replicate 520 97
private def mismatchPathBytes' : List UInt8 :=
  List.replicate 515 97 ++ (98 : UInt8) :: List.replicate 4 97
private def mismatchedCatalogPaths : Fin 2 → CatalogPathInput :=
  Fin.cases ⟨1, some mismatchPathBytes⟩ (fun _ => ⟨1, some mismatchPathBytes'⟩)

private theorem mismatched_catalog_paths_rejected :
    CatalogPathAgreementContract mismatchedCatalogPaths
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    ¬ ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) ∧
    (ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) ↔
      Agrees (catalogPathValues mismatchedCatalogPaths)) := by
  have bytesNe : mismatchPathBytes ≠ mismatchPathBytes' := by
    have absent : (98 : UInt8) ∉ mismatchPathBytes := by
      change (98 : UInt8) ∉ List.replicate 520 97
      simp only [List.mem_replicate]
      norm_num
    have present : (98 : UInt8) ∈ mismatchPathBytes' := by
      change (98 : UInt8) ∈ List.replicate 515 97 ++ (98 : UInt8) :: List.replicate 4 97
      exact List.mem_append_right _ List.mem_cons_self
    intro equal
    have presentBase : (98 : UInt8) ∈ mismatchPathBytes :=
      Eq.mp (congrArg (fun xs : List UInt8 => (98 : UInt8) ∈ xs) equal).symm present
    exact absent presentBase
  have input0 : mismatchedCatalogPaths 0 = ⟨1, some mismatchPathBytes⟩ := rfl
  have input1 : mismatchedCatalogPaths 1 = ⟨1, some mismatchPathBytes'⟩ := rfl
  have length0 : mismatchPathBytes.length = 520 := by
    simp only [mismatchPathBytes, List.length_replicate]
  have length1 : mismatchPathBytes'.length = 520 := by
    change (List.replicate 515 97 ++ (98 : UInt8) :: List.replicate 4 97).length = 520
    simp only [List.length_append, List.length_cons, List.length_replicate]
  have noMem0 : (0 : UInt8) ∉ mismatchPathBytes := by
    change (0 : UInt8) ∉ List.replicate 520 97
    simp only [List.mem_replicate]
    norm_num
  have noMem1 : (0 : UInt8) ∉ mismatchPathBytes' := by
    change (0 : UInt8) ∉ List.replicate 515 97 ++ (98 : UInt8) :: List.replicate 4 97
    simp only [List.mem_append, List.mem_replicate, List.mem_cons]
    norm_num
  have noNul0 : mismatchPathBytes.contains 0 = false := by
    cases h : mismatchPathBytes.contains 0 with
    | false => rfl
    | true => exact False.elim (noMem0 (List.contains_iff_mem.mp h))
  have noNul1 : mismatchPathBytes'.contains 0 = false := by
    cases h : mismatchPathBytes'.contains 0 with
    | false => rfl
    | true => exact False.elim (noMem1 (List.contains_iff_mem.mp h))
  have nonempty0 : mismatchPathBytes ≠ [] := by
    intro h
    have := congrArg List.length h
    rw [length0] at this
    simp at this
  have nonempty1 : mismatchPathBytes' ≠ [] := by
    intro h
    have := congrArg List.length h
    rw [length1] at this
    simp at this
  have noAgree : ¬ Agrees (catalogPathValues mismatchedCatalogPaths) := by
    intro h
    have pairwise : ∀ r s, catalogPathValues mismatchedCatalogPaths r =
        catalogPathValues mismatchedCatalogPaths s := by
      simpa [Agrees, CollectiveAgree] using h
    have different := pairwise 0 1
    change mismatchPathBytes = mismatchPathBytes' at different
    exact bytesNe different
  have noChunk : ¬ ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) :=
    fun h => noAgree ((chunkedByteAgrees_iff_agrees _).mp h)
  have ops : Agrees (fun r => (mismatchedCatalogPaths r).operation) := by
    apply (show Agrees (fun r => (mismatchedCatalogPaths r).operation) ↔
      ∀ r s, (mismatchedCatalogPaths r).operation = (mismatchedCatalogPaths s).operation from
      by simp [Agrees, CollectiveAgree]).2
    intro r s
    fin_cases r <;> fin_cases s <;> simp [input0, input1]
  have valid : ∀ r, (mismatchedCatalogPaths r).valid = true := by
    intro r
    fin_cases r
    · change (!mismatchPathBytes.isEmpty &&
        mismatchPathBytes.length ≤ PublicPerRankDescriptorMax &&
        !mismatchPathBytes.contains 0) = true
      rw [List.isEmpty_eq_false_iff.mpr nonempty0, length0, noNul0]
      norm_num [PublicPerRankDescriptorMax]
    · change (!mismatchPathBytes'.isEmpty &&
        mismatchPathBytes'.length ≤ PublicPerRankDescriptorMax &&
        !mismatchPathBytes'.contains 0) = true
      rw [List.isEmpty_eq_false_iff.mpr nonempty1, length1, noNul1]
      norm_num [PublicPerRankDescriptorMax]
  have lengths : Agrees (fun r => (catalogPathValues mismatchedCatalogPaths r).length) := by
    apply (show Agrees (fun r => (catalogPathValues mismatchedCatalogPaths r).length) ↔
      ∀ r s, (catalogPathValues mismatchedCatalogPaths r).length =
        (catalogPathValues mismatchedCatalogPaths s).length from
      by simp [Agrees, CollectiveAgree]).2
    intro r s
    fin_cases r <;> fin_cases s <;> simp [catalogPathValues, input0, input1, length0, length1]
  refine ⟨?_, noChunk, chunkedByteAgrees_iff_agrees _⟩
  intro r
  change .rejectBefore .fileOpen .collectiveDescriptorMismatch =
    catalogPathGate mismatchedCatalogPaths r
  have pathGate : catalogPathGate mismatchedCatalogPaths r =
      .rejectBefore .fileOpen .collectiveDescriptorMismatch := by
    simp [catalogPathGate, ops, valid, lengths, noChunk]
  exact pathGate.symm

private def exactLimitPrimary : Fin 1024 → PrimaryDescriptorInput Nat :=
  fun _ => ⟨7, true, true, 65536, 9, true⟩

private theorem exact_descriptor_limits_pass :
    FullDescriptorAgreementContract .single exactLimitPrimary (fun _ => .proceed) := by
  intro r
  simp [fullDescriptorGate, exactLimitPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, PublicPerRankDescriptorMax,
    PublicTotalDescriptorMax]

private def totalLimitExceededPrimary : Fin 1613 → PrimaryDescriptorInput Nat :=
  fun _ => ⟨7, true, true, 41605, 9, true⟩

private theorem total_descriptor_limit_rejects :
    FullDescriptorAgreementContract .single totalLimitExceededPrimary
      (fun _ => .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  simp [fullDescriptorGate, totalLimitExceededPrimary, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary,
    PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

private def primary1025Ranks : Fin 1025 → PrimaryDescriptorInput Nat :=
  fun _ => ⟨7, true, true, 65536, 9, true⟩

private theorem primary_1025_rank_total_limit_rejects :
    FullDescriptorAgreementContract .single primary1025Ranks
      (fun _ => .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  simp [fullDescriptorGate, primary1025Ranks, PrimaryDescriptorInput.localError,
    PrimaryDescriptorInput.header, Agrees, CollectiveAgree, Access.boundary,
    PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

private def largePathBytes : List UInt8 := List.replicate 65536 97
private def largeCatalogPath : Fin 1025 → CatalogPathInput :=
  fun _ => ⟨1, some largePathBytes⟩

private theorem large_path_is_valid :
    CatalogPathInput.valid ⟨1, some largePathBytes⟩ = true := by
  have pathLength : largePathBytes.length = 65536 := by
    simp only [largePathBytes, List.length_replicate]
  have pathNonempty : largePathBytes ≠ [] := by
    intro h
    have hlen := congrArg List.length h
    rw [pathLength] at hlen
    simp at hlen
  have noNul : largePathBytes.contains 0 = false := by
    have noZero : (0 : UInt8) ∉ largePathBytes := by
      change (0 : UInt8) ∉ List.replicate 65536 97
      simp only [List.mem_replicate]
      norm_num
    cases h : largePathBytes.contains 0 with
    | false => rfl
    | true => exact False.elim (noZero (List.contains_iff_mem.mp h))
  change (!largePathBytes.isEmpty && largePathBytes.length ≤ PublicPerRankDescriptorMax &&
    !largePathBytes.contains 0) = true
  rw [List.isEmpty_eq_false_iff.mpr pathNonempty, pathLength, noNul]
  norm_num [PublicPerRankDescriptorMax]

private theorem large_catalog_path_has_no_total_cap :
    CatalogPathAgreementContract largeCatalogPath (fun _ => .proceed) := by
  have ops : Agrees (fun r => (largeCatalogPath r).operation) := by
    simp [Agrees, CollectiveAgree, largeCatalogPath]
  have valid : ∀ r, (largeCatalogPath r).valid = true := by
    intro r
    simpa [largeCatalogPath] using large_path_is_valid
  have lengths : Agrees (fun r => (catalogPathValues largeCatalogPath r).length) := by
    simp [Agrees, CollectiveAgree, catalogPathValues, largeCatalogPath]
  have bytes : Agrees (catalogPathValues largeCatalogPath) := by
    simp [Agrees, CollectiveAgree, catalogPathValues, largeCatalogPath]
  have chunks : ChunkedByteAgreement (catalogPathValues largeCatalogPath) :=
    (chunkedByteAgrees_iff_agrees _).2 bytes
  intro r
  simp [catalogPathGate, ops, valid, lengths, chunks]

private theorem options_local_error_precedence :
    OptionsControlInput.localError ⟨none, false, false, 0, true⟩ = some .sizeLimit ∧
    OptionsControlInput.localError ⟨some 1, false, false, 0, true⟩ = some .allocationFailed ∧
    OptionsControlInput.localError ⟨some 1, true, false, 0, true⟩ = some .invalidInput := by
  decide

private def embeddedNulCatalogPaths : Fin 2 → CatalogPathInput :=
  fun r => if r.val = 0 then ⟨1, some [97]⟩ else ⟨1, some [97, 0, 98]⟩

private theorem embedded_nul_catalog_path_asymmetry :
    CatalogPathAgreementContract embeddedNulCatalogPaths
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectiveDescriptorMismatch
        else .rejectBefore .fileOpen .invalidPath) ∧
    ¬ CatalogPathAgreementContract embeddedNulCatalogPaths
      (fun _ => .rejectBefore .fileOpen .invalidPath) := by
  constructor
  · intro r
    fin_cases r <;> simp [catalogPathGate, embeddedNulCatalogPaths,
      CatalogPathInput.valid, Agrees, CollectiveAgree, PublicPerRankDescriptorMax]
  · intro hall
    have h0 := hall 0
    simp [catalogPathGate, embeddedNulCatalogPaths, CatalogPathInput.valid,
      Agrees, CollectiveAgree, PublicPerRankDescriptorMax] at h0

private def optionsLengthMismatch : Fin 2 → OptionsControlInput Nat :=
  fun r => if r.val = 0 then ⟨some 1, true, true, 0, true⟩ else ⟨some 2, true, true, 0, true⟩

private theorem options_length_stage_rejects :
    OptionsControlAgreementContract optionsLengthMismatch
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) := by
  intro r
  fin_cases r <;> simp [optionsControlGate, optionsLengthMismatch, OptionsControlInput.localError,
    Agrees, CollectiveAgree, PublicPerRankDescriptorMax]

private def optionsTotalLimitExceeded : Fin 1025 → OptionsControlInput Nat :=
  fun _ => ⟨some 65536, true, true, 0, true⟩

private theorem options_total_limit_rejects :
    OptionsControlAgreementContract optionsTotalLimitExceeded
      (fun _ => .rejectBefore .fileOpen .sizeLimit) := by
  intro r
  simp [optionsControlGate, optionsTotalLimitExceeded, OptionsControlInput.localError,
    Agrees, CollectiveAgree, PublicPerRankDescriptorMax, PublicTotalDescriptorMax]

theorem pre_agreement_descriptor_gates :
    Gate.proceed.toPreAgreement = some .proceed ∧
    (Gate.rejectBefore .fileOpen .invalidFile).toPreAgreement = none ∧
    CatalogPathInput.valid ⟨1, none⟩ = false ∧
    CatalogPathInput.valid ⟨1, some []⟩ = false ∧
    CatalogPathInput.valid ⟨1, some [97]⟩ = true ∧
    CatalogPathInput.valid ⟨1, some [97, 0, 98]⟩ = false ∧
    PublicPerRankDescriptorMax = 65536 ∧ PublicTotalDescriptorMax = 67108864 ∧
    PublicAgreementChunkBytes = 512 ∧ 1613 * 41605 = PublicTotalDescriptorMax + 1 ∧
    1025 * 65536 = 67174400 ∧
    DescriptorAgreement .single (fun r => (primaryAgreed r).payload) (fun _ => .proceed) ∧
    FullDescriptorAgreementContract .single mixedPrimary
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectiveDescriptorMismatch
        else .rejectBefore .fileOpen .invalidPath) ∧
    FullDescriptorAgreementContract .single heterogeneousPrimary
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .invalidPath
        else .rejectBefore .fileOpen .sizeLimit) ∧
    FullDescriptorAgreementContract .single allocationFailurePrimary
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectivePrecondition
        else .rejectBefore .fileOpen .allocationFailed) ∧
    OptionsControlAgreementContract mixedOptions
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectivePrecondition
        else .rejectBefore .fileOpen .sizeLimit) ∧
    FullDescriptorAgreementContract .single exactLimitPrimary (fun _ => .proceed) ∧
    FullDescriptorAgreementContract .single totalLimitExceededPrimary
      (fun _ => .rejectBefore .fileOpen .sizeLimit) ∧
    FullDescriptorAgreementContract .single primary1025Ranks
      (fun _ => .rejectBefore .fileOpen .sizeLimit) ∧
    CatalogPathAgreementContract largeCatalogPath (fun _ => .proceed) ∧
    CatalogPathAgreementContract mismatchedCatalogPaths
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    CatalogPathAgreementContract embeddedNulCatalogPaths
      (fun r => if r.val = 0 then .rejectBefore .fileOpen .collectiveDescriptorMismatch
        else .rejectBefore .fileOpen .invalidPath) ∧
    ¬ CatalogPathAgreementContract embeddedNulCatalogPaths
      (fun _ => .rejectBefore .fileOpen .invalidPath) ∧
    ¬ ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) ∧
    (ChunkedByteAgreement (catalogPathValues mismatchedCatalogPaths) ↔
      Agrees (catalogPathValues mismatchedCatalogPaths)) ∧
    OptionsControlInput.localError ⟨none, false, false, 0, true⟩ = some .sizeLimit ∧
    OptionsControlInput.localError ⟨some 1, false, false, 0, true⟩ = some .allocationFailed ∧
    OptionsControlInput.localError ⟨some 1, true, false, 0, true⟩ = some .invalidInput ∧
    PrimaryDescriptorInput.localError ⟨7, true, false, 65537, 0, true⟩ = some .invalidPath ∧
    OptionsControlAgreementContract optionsLengthMismatch
      (fun _ => .rejectBefore .fileOpen .collectiveDescriptorMismatch) ∧
    OptionsControlAgreementContract optionsTotalLimitExceeded
      (fun _ => .rejectBefore .fileOpen .sizeLimit) := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    primary_agreement_reduction, mixed_primary_preflight, heterogeneous_primary_errors,
    primary_gather_reservation_failure, mixed_options_preflight, exact_descriptor_limits_pass,
    total_descriptor_limit_rejects, primary_1025_rank_total_limit_rejects,
    large_catalog_path_has_no_total_cap, mismatched_catalog_paths_rejected.1,
    embedded_nul_catalog_path_asymmetry.1, embedded_nul_catalog_path_asymmetry.2,
    mismatched_catalog_paths_rejected.2.1, mismatched_catalog_paths_rejected.2.2,
    options_local_error_precedence.1, options_local_error_precedence.2.1,
    options_local_error_precedence.2.2, rfl, options_length_stage_rejects,
    options_total_limit_rejects⟩

theorem catalog_scalar_contracts :
    (CatalogScalarContract .mpiV1 5 4 true .accept ∧
     CatalogScalarContract .chunked 5 4 true .accept ∧
     CatalogScalarContract .namedMpiPath 5 4 true .accept ∧
     CatalogScalarContract .namedMpiSession 5 4 true .accept ∧
     CatalogScalarContract .parallelHdf5 5 4 true .accept ∧
     CatalogScalarContract .hdf5Session 5 4 true .accept) ∧
    (CatalogScalarContract .mpiV1 1 1 true .unsupportedScalar ∧
     CatalogScalarContract .chunked 1 1 true .unsupportedScalar ∧
     CatalogScalarContract .namedMpiPath 1 1 true .unsupportedScalar ∧
     CatalogScalarContract .namedMpiSession 1 1 true .unsupportedScalar ∧
     CatalogScalarContract .parallelHdf5 1 1 true .unsupportedScalar ∧
     CatalogScalarContract .hdf5Session 1 1 true .unsupportedScalar) ∧
    (let cap := 2 ^ 64 - 1
     NamedCatalogRecordContract .namedMpiPath cap true true [] [97] [cap, 2, 0] []
       40 0 1 1 true .invalidTail ∧
     NamedCatalogRecordContract .namedMpiPath cap true true [] [97] [0, cap, 2] []
       40 0 1 1 true .unsupportedScalar ∧
     NamedCatalogRecordContract .namedMpiSession cap true true [[97]] [97] [1] []
       24 1 1 1 true .invalidTail ∧
     NamedCatalogRecordContract .namedMpiPath cap true true [] [97] [1] []
       24 1 1 1 true .unsupportedScalar ∧
     NamedCatalogRecordContract .namedMpiPath cap true true [] [97] [1] []
       24 2 1 2 true .invalidTail ∧
     NamedCatalogRecordContract .namedMpiPath cap true true [] [97] [1] []
       24 0 1 1 true .invalidTail ∧
     NamedCatalogRecordContract .namedMpiPath cap true true [] [97] [1] []
       24 1 1 1 false .invalidTail) ∧
    CatalogScalarContract .mpiV1 0 4 true .malformedType ∧
    PublicScalarDecoder .mpiV1 0 4 false .invalidFile ∧
    CatalogScalarContract .namedMpiPath 0 4 true .invalidTail ∧
    CatalogScalarContract .namedMpiSession 0 4 true .invalidTail ∧
    PublicScalarDecoder .namedMpi 0 4 true .stopAtTail ∧
    CatalogScalarContract .parallelHdf5 0 4 true .collectivePrecondition ∧
    CatalogScalarContract .hdf5Session 0 4 true .collectivePrecondition ∧
    PublicScalarDecoder .parallelHdf5 0 4 false .metadataMismatch ∧
    CatalogScalarContract .chunked 0 4 true .invalidFile ∧
    PublicScalarDecoder .chunked 0 4 false .invalidFile := by
  norm_num [CatalogScalarContract, CatalogKind.format, PublicScalarCodes,
    PublicScalarDecoder, ScalarDecoderContract, NamedCatalogRecordContract,
    namedCatalogRecordValid, checkedPrefixProduct, PublicPerRankDescriptorMax,
    PublicTotalDescriptorMax]

private def twoRankLocal : Fin 2 → Except String Nat := fun rank =>
  if rank.val = 0 then .error "rank-local" else .ok 5

private def twoRankAgreed : Fin 2 → Except String Nat := fun rank =>
  agreePreflightWithPeer Finset.univ "peer" twoRankLocal rank

private def allRanksFail : Fin 2 → Except String Nat := fun rank =>
  .error (if rank.val = 0 then "zero" else "one")

private def allRanksFailAgreed : Fin 2 → Except String Nat := fun rank =>
  agreePreflightWithPeer Finset.univ "peer" allRanksFail rank

private def clobberedAllRanks : Fin 2 → Except String Nat := fun _ => .error "peer"

private def mixedCollectiveGate : Fin 2 → Except String Unit := fun rank =>
  if rank.val = 0 then .ok () else .error "peer"

private def mixedCollectiveResult : Fin 2 → Except String Nat := fun rank =>
  if rank.val = 0 then .ok 7 else .error "peer"

private def preparationHeader : Fin 2 → Nat := fun _ => 9
private def preparationReady : Fin 2 → Bool := fun _ => false
private def preparationDescriptor : Fin 2 → Nat := fun _ => 1
private def preparationOutcome : Fin 2 → Except String Unit := fun _ => .error "preparation"

private def mismatchHeader : Fin 2 → Nat := fun rank => rank.val
private def mismatchOutcome : Fin 2 → Except String Unit := fun _ => .error "mismatch"

private theorem uniform_preparation_preflight :
    CollectivePreflightContract "mismatch" "preparation" "peer"
      preparationHeader preparationReady preparationDescriptor
      (fun _ => Except.ok ()) preparationOutcome := by
  classical
  simp [CollectivePreflightContract, CollectiveAgree, CollectiveAllValid,
    preparationHeader, preparationReady, preparationDescriptor, preparationOutcome]

private theorem uniform_descriptor_mismatch_preflight :
    CollectivePreflightContract "mismatch" "preparation" "peer"
      mismatchHeader (fun _ => true) (fun _ => 1)
      (fun _ => Except.ok ()) mismatchOutcome := by
  classical
  simp [CollectivePreflightContract, CollectiveAgree, CollectiveAllValid,
    mismatchHeader, mismatchOutcome]

theorem asymmetric_preflight :
    AsymmetricPreflightContract "peer" twoRankLocal twoRankAgreed ∧
    twoRankAgreed 0 = .error "rank-local" ∧ twoRankAgreed 1 = .error "peer" ∧
    AsymmetricPreflightContract "peer" allRanksFail allRanksFailAgreed ∧
    CollectivePreflightContract "mismatch" "preparation" "peer"
      preparationHeader preparationReady preparationDescriptor (fun _ => .ok ()) preparationOutcome ∧
    CollectivePreflightContract "mismatch" "preparation" "peer"
      mismatchHeader (fun _ => true) (fun _ => 1) (fun _ => .ok ()) mismatchOutcome ∧
    AsymmetricNormContract
      ⟨false, false, true⟩ (fun _ : Nat => (0 : NNReal)) [[]]
      (fun _ => (Except.ok () : Except String Unit))
      (fun _ => (Except.ok (.zero, some 0) : Except String (NormEdge × Option Real))) ∧
    AsymmetricMapReduceContract (fun x : Nat => x) (· + ·) 0 [[2, 3], []]
      (fun _ => (Except.ok () : Except String Unit))
      (fun _ => (Except.ok 5 : Except String Nat)) ∧
    ¬ AsymmetricCollectiveResult mixedCollectiveGate 7 mixedCollectiveResult ∧
    ¬ AsymmetricPreflightContract "peer" allRanksFail clobberedAllRanks ∧
    ¬ PreflightPreservesStateOnError twoRankAgreed (fun r => r.val) (fun _ => 99) := by
  constructor
  · exact agreePreflightWithPeer_satisfies_contract "peer" twoRankLocal
  · constructor
    · decide
    · constructor
      · decide
      · constructor
        · exact agreePreflightWithPeer_satisfies_contract "peer" allRanksFail
        · constructor
          · exact uniform_preparation_preflight
          · constructor
            · exact uniform_descriptor_mismatch_preflight
            · constructor
              · simp [AsymmetricNormContract, AsymmetricCollectiveResult, normEdge, normSq,
                  foldShards, foldMonoid, Except.map]
              · constructor
                · simp [AsymmetricMapReduceContract, AsymmetricCollectiveResult,
                    foldShards, foldMonoid, Except.map]
                · constructor
                  · intro h
                    have hstatus := h.1 0 1
                    simp [mixedCollectiveGate, Except.isOk, Except.toBool] at hstatus
                  · constructor
                    · intro h
                      classical
                      have hinvalid : CollectiveAllValid Finset.univ
                          (fun r => (allRanksFail r).isOk) false := by
                        simp [CollectiveAllValid, allRanksFail, Except.isOk, Except.toBool]
                      have hzero := h.2 hinvalid 0
                      simp [allRanksFail, clobberedAllRanks] at hzero
                    · intro h
                      have herror : (twoRankAgreed 0).isOk = false := by
                        have hnotAll : ¬ ∀ r, (twoRankLocal r).isOk = true := by
                          intro hall
                          have h := hall 0
                          simp [twoRankLocal, Except.isOk, Except.toBool] at h
                        have hinvalid : CollectiveAllValid Finset.univ
                            (fun r => (twoRankLocal r).isOk) false := by
                          constructor
                          · intro h
                            cases h
                          · intro hall
                            exact False.elim (hnotAll fun r => hall r (Finset.mem_univ r))
                        have hresult :=
                          (agreePreflightWithPeer_satisfies_contract "peer" twoRankLocal).2
                            hinvalid 0
                        have hresult' : twoRankAgreed 0 = .error "rank-local" := by
                          simpa [twoRankAgreed, twoRankLocal] using hresult
                        rw [hresult']
                        rfl
                      have hstate := h 0 herror
                      change 99 = 0 at hstate
                      omega

def oneDimensionalDecomposition : { f : Fin 1 → Fin 1 // Function.Injective f } :=
  ⟨fun _ => 0, fun _ _ _ => Subsingleton.elim _ _⟩

private def threeCycle : Equiv.Perm (Fin 3) :=
  match validatePermutation 3 [2, 0, 1] (by decide) with
  | .ok permutation => permutation
  | .error _ => Equiv.refl _

theorem axis_and_decomposition_priority :
    (validateSpatialAxis 2 2 = .error (.outOfBounds 2 2) ∧
      firstAxisError 3 [0, 0, 9] = some (.duplicate 0) ∧
      firstAxisError 3 [3, 0, 0] = some (.outOfBounds 3 3)) ∧
    (permute threeCycle (fun axis => axis.val + 10) 0 = 12 ∧
      permute threeCycle (fun axis => axis.val + 10) 1 = 10 ∧
      permute threeCycle (fun axis => axis.val + 10) 2 = 11) ∧
    inversePosition threeCycle 0 = 1 ∧ inversePosition threeCycle 1 = 2 ∧
    inversePosition threeCycle 2 = 0 ∧
    validateDecomposition 2 3 [9, 0, 0] (by decide) =
      .error (.invalidDecompositionRank 2 3) ∧
    (validateDecomposition 3 3 [2, 0, 1] (by decide)).isOk = true ∧
    completeProcessGrid (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => 4) 1 = 1 ∧
    completeProcessCoords (fun _ : Fin 1 => (0 : Fin 2)) (fun _ => 4) 1 = 0 ∧
    validateExtraShape 5 [5, 2, 0] = some 0 ∧ validateExtraShape 5 [5, 2] = none := by
  decide

private def topoDifferentDimensions : Fin 2 → Nat := fun rank =>
  if rank.val = 0 then 1 else 2

private def topoDifferentDimensionGrids : Fin 2 → List Nat := fun rank =>
  if rank.val = 0 then [1] else [1, 1]

private def topoGridFailure : Fin 2 → List Nat := fun rank =>
  if rank.val = 0 then [0] else [1]

private def topoInconsistentGrids : Fin 2 → List Nat := fun rank =>
  if rank.val = 0 then [1, 2] else [2, 1]

noncomputable def topoStageOne := topologyNewOutcome (ranks := 2) 100 10 true
  (fun _ => 1) 1 (fun _ => [1]) (by intro _; rfl)

noncomputable def topoStageTwo := topologyNewOutcome (ranks := 2) 100 10 false
  topoDifferentDimensions 1 topoDifferentDimensionGrids (by intro r; fin_cases r <;> rfl)

noncomputable def topoStageThree := topologyNewOutcome (ranks := 2) 100 10 false
  (fun _ => 0) 1 (fun _ => []) (by intro _; rfl)

noncomputable def topoStageFour := topologyNewOutcome (ranks := 2) 100 0 false
  (fun _ => 1) 1 (fun _ => [1]) (by intro _; rfl)

noncomputable def topoStageFive := topologyNewOutcome (ranks := 2) 100 10 false
  (fun _ => 1) 1 topoGridFailure (by intro r; fin_cases r <;> rfl)

noncomputable def topoStageSix := topologyNewOutcome (ranks := 2) 100 10 false
  (fun _ => 2) 2 topoInconsistentGrids (by intro r; fin_cases r <;> rfl)

theorem topology_construction_order :
    (∀ r, topoStageOne r = .error .interCommunicatorUnsupported) ∧
    (∀ r, topoStageTwo r = .error .inconsistentDimensions) ∧
    (∀ r, topoStageThree r = .error .zeroDimensions) ∧
    (∀ r, topoStageFour r = .error .dimCountOverflow) ∧
    topoStageFive 0 = .error (.localGrid (.zeroExtent 0)) ∧
    topoStageFive 1 = .error .collectivePreconditionFailed ∧
    (∀ r, topoStageSix r = .error .inconsistentProcessGrid) ∧
    TopologyNewError.toPublic .dimCountOverflow = .countOverflow ∧
    TopologyNewError.toPublic (.localGrid .countOverflow) = .countOverflow ∧
    subcommunicatorSizeOutcome 2 3 2 = .error (.axisOutOfBounds 2 2) ∧
    subcommunicatorSizeOutcome 2 (-1) 2 = .error (.axisOutOfBounds 2 2) ∧
    validateRankCoords 1 [2] [2] (by decide) =
      some (.coordinateOutOfBounds 0 2 2) ∧
    validateRankCoords 1 [2, 2] [0, 2] (by decide) =
      some (.coordinateOutOfBounds 1 2 2) ∧
    validateRankCoords 2 [4, 1] [3, 1] (by decide) = some .countOverflow ∧
    rankAtOutcome 10 [2] [1] (fun _ => 42) = .ok 42 := by
  classical
  simp [topoStageOne, topoStageTwo, topoStageThree, topoStageFour, topoStageFive, topoStageSix,
    topologyNewOutcome, topoDifferentDimensions, topoGridFailure,
    topoInconsistentGrids, CollectiveAgree, CollectiveAllValid, validateGridLocal,
    firstZeroAxis, TopologyNewError.toPublic, subcommunicatorSizeOutcome,
    validateRankCoords, validateRankCoordsAux, rankAtOutcome]

example :
    validateRankCoords 2147483647 [2] [2] (by decide) =
      some (.coordinateOutOfBounds 0 2 2) ∧
    validateRankCoordsWithOutputLength 2147483647 [2] [2] 0 = some .lengthMismatch :=
  validateRankCoords_output_length_counterexample

theorem pencil_construction_order :
    validatePencilNew 5 2 3 [0, 9] [0, 0, 9] (by decide) (by decide) =
      some (.invalidDimensionRelation 2 3) ∧
    validatePencilNew 100 2 2 [4, 6] [1, 0] (by decide) (by decide) = none ∧
    validatePencilNew 5 3 1 [5, 2, 0] [0] (by decide) (by decide) =
      some (.zeroGlobalExtent 2) ∧
    validatePencilNew 5 2 1 [5, 2] [2] (by decide) (by decide) =
      some .sizeOverflow ∧
    validatePencilNew 5 2 1 [5, 1] [2] (by decide) (by decide) =
      some (.invalidDecomposition (.outOfBounds 2 2)) ∧
    (validateDecomposition 2 2 [1, 0] (by decide)).isOk = true ∧
    defaultDecomposition 4 2 = [2, 3] ∧
    (pencilRangesAtOutcome 10 1 1 (fun _ => 1) [2] (by decide)
      oneDimensionalDecomposition [0] (by decide)).map (fun ranges => ranges 0) = .ok (0, 0) ∧
    (pencilRangesAtOutcome 10 1 1 (fun _ => 3) [2] (by decide)
      oneDimensionalDecomposition [1] (by decide)).map (fun ranges => ranges 0) = .ok (1, 3) ∧
    (pencilRangesAtOutcome 10 2 1 (fun axis => if axis.val = 0 then 3 else 7)
      [2] (by decide) (show { f : Fin 1 → Fin 2 // Function.Injective f } from
        ⟨fun _ => (0 : Fin 2), fun _ _ _ => Subsingleton.elim _ _⟩) [0] (by decide)).map
      (fun ranges => ranges 1) = .ok (0, 7) ∧
    pencilRangesAtOutcome 10 1 1 (fun _ => 3) [2] (by decide)
      oneDimensionalDecomposition [2] (by decide) =
        .error (.topology (.coordinateOutOfBounds 0 2 2)) ∧
    pencilNewPermutedOutcome 100 10 2 1 [4, 6] [0] (by decide) (by decide)
      [1] [0] (by decide) (by decide) = none ∧
    pencilNewOutcome 100 10 2 1 [4, 6] [0] (by decide) (by decide)
      [1] [0] (by decide) (by decide) = none ∧
    pencilNewDefaultOutcome 100 10 2 1 [4, 6] (by decide)
      [1] [0] (by decide) (by decide) = none ∧
    pencilReconfiguredOutcome 100 10 2 1 [4, 6] [0] (by decide) (by decide)
      [1] [0] (by decide) (by decide) = none := by
  decide

private def transposeThreePeers : List PeerSpatialSegment :=
  [⟨3, 3, 0, 0⟩, ⟨3, 3, 3, 3⟩, ⟨1, 1, 6, 6⟩]

private def transposeAsymmetricPeers : List PeerSpatialSegment :=
  [⟨1, 2, 0, 0⟩, ⟨3, 1, 1, 2⟩]

private def transposeReceiveOverflowPeers : List PeerSpatialSegment :=
  [⟨1, 4, 0, 0⟩]

private def transposeAccumulationOverflowPeers : List PeerSpatialSegment :=
  [⟨3, 3, 0, 0⟩, ⟨3, 3, 0, 0⟩, ⟨3, 3, 0, 0⟩]

private def transposeLargeTotalPeers : List PeerSpatialSegment :=
  [⟨3, 3, 0, 0⟩, ⟨3, 3, 3, 3⟩]

private def transposeGoodPeers : List PlanPeerDescriptor :=
  [⟨0, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨1, 1, ⟨1, 1, 1, 1⟩, true⟩]

private def transposeBadRankPeers : List PlanPeerDescriptor :=
  [⟨2, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨1, 1, ⟨1, 1, 1, 1⟩, true⟩]

private def transposeDuplicateRankPeers : List PlanPeerDescriptor :=
  [⟨0, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨0, 1, ⟨1, 1, 1, 1⟩, true⟩]

private def transposeDuplicateCoordPeers : List PlanPeerDescriptor :=
  [⟨0, 0, ⟨1, 1, 0, 0⟩, true⟩, ⟨1, 0, ⟨1, 1, 1, 1⟩, true⟩]

private def transposeBadRegionPeers : List PlanPeerDescriptor :=
  [⟨0, 0, ⟨1, 1, 0, 0⟩, false⟩, ⟨1, 1, ⟨1, 1, 1, 1⟩, true⟩]

private def transposeWorkspacePeers : List PlanPeerDescriptor :=
  [⟨0, 0, ⟨2, 1, 0, 0⟩, true⟩]

private def transposeOverflowPeers : List PlanPeerDescriptor :=
  [⟨0, 0, ⟨4, 1, 0, 0⟩, true⟩]

private def transposeShortWorkspace : WorkspaceLengths := ⟨1, 100, 1, 100⟩
private def transposeReceiveShortWorkspace : WorkspaceLengths := ⟨2, 100, 0, 100⟩
private def transposeEnoughWorkspace : WorkspaceLengths := ⟨2, 100, 1, 100⟩

private def transposeGoodWfpPostCounts : Prop :=
  (∀ p ∈ transposeGoodPeers,
    p.peerRank < transposeGoodPeers.length ∧ p.peerCoord < 2) ∧
  (∃ p ∈ transposeGoodPeers, p.peerCoord = 0) ∧
  (∀ p ∈ transposeGoodPeers,
    scaledSegmentValid 7 3 .allToAllv p.seg.sendSpatialLen p.seg.sendSpatialDisp 1 = true ∧
    scaledSegmentValid 7 3 .allToAllv p.seg.recvSpatialLen p.seg.recvSpatialDisp 1 = true ∧
    p.seg.sendSpatialLen + p.seg.sendSpatialDisp ≤ 2 ∧
    p.seg.recvSpatialLen + p.seg.recvSpatialDisp ≤ 2) ∧
  (transposeGoodPeers.map (fun p => p.seg.sendSpatialLen)).sum = 2 ∧
  (transposeGoodPeers.map (fun p => p.seg.recvSpatialLen)).sum = 2 ∧
  (∀ p ∈ transposeGoodPeers, p.regionBoundsOk = true)

private def transposeCountAndWorkspaceChecks : Prop :=
  scaledSegmentValid 7 3 .allToAllv 2 6 1 = false ∧
  scaledSegmentValid 7 3 .pointToPoint 2 6 1 = false ∧
  scaledSegmentValid 7 3 .allToAllv 99 99 0 = true ∧
  workspaceRequirementsSpec 7 3 .pointToPoint transposeThreePeers 1 = some (7, 7) ∧
  workspaceRequirementsSpec 7 3 .allToAllv transposeThreePeers 1 = none ∧
  workspaceRequirementsSpec 7 3 .pointToPoint transposeLargeTotalPeers 1 = some (6, 6) ∧
  workspaceRequirementsSpec 7 3 .allToAllv transposeLargeTotalPeers 1 = some (6, 6) ∧
  workspaceRequirementsSpec 7 3 .allToAllv transposeReceiveOverflowPeers 1 = none ∧
  workspaceRequirementsSpec 7 3 .pointToPoint transposeAccumulationOverflowPeers 1 = none ∧
  (¬ WorkspaceSufficient (2, 1) transposeShortWorkspace) ∧
  transposeShortWorkspace.sendCap ≥ 2 ∧ transposeShortWorkspace.recvCap ≥ 1 ∧
  (¬ WorkspaceSufficient (2, 1) transposeReceiveShortWorkspace) ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 20 11 21 [1] [2] 1 transposeShortWorkspace false =
      .error .sourceLayoutMismatch ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 20 10 21 [1] [2] 1 transposeShortWorkspace false =
      .error .destinationLayoutMismatch ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeOverflowPeers
    10 20 10 20 [1] [2] 1 transposeShortWorkspace false =
      .error .extraShapeMismatch ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeOverflowPeers
    10 20 10 20 [1] [1] 1 transposeShortWorkspace false =
      .error .countOverflow ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 20 10 20 [1] [1] 1 transposeShortWorkspace false =
      .error (.workspaceTooSmall 2 1 1 1) ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 20 10 20 [1] [1] 1 transposeReceiveShortWorkspace false =
      .error (.workspaceTooSmall 2 2 1 0) ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 20 10 20 [1] [1] 1 transposeEnoughWorkspace false =
      .error .preparationFailed ∧
  transposeViewsLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 20 10 20 [1] [1] 1 transposeEnoughWorkspace true = .ok (2, 1) ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 10 true false 1 transposeShortWorkspace false = .error .poisoned ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 11 true false 1 transposeShortWorkspace false = .error .poisoned ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 11 false false 1 transposeShortWorkspace false =
      .error .sourceLayoutMismatch ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 10 false false 1 transposeShortWorkspace false =
      .error .destinationLayoutMismatch ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeOverflowPeers
    10 10 false true 1 transposeShortWorkspace false =
      .error .countOverflow ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 10 false true 1 transposeShortWorkspace false =
      .error (.workspaceTooSmall 2 1 1 1) ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 10 false true 1 transposeEnoughWorkspace false =
      .error .preparationFailed ∧
  transposeInPlaceLocalPreflight 7 3 .allToAllv transposeWorkspacePeers
    10 10 false true 1 transposeEnoughWorkspace true = .ok (2, 1)

private def transposeMismatchHeader (r : Fin 2) : Nat := r.val
private def transposeCommonHeader (_r : Fin 2) : Nat := 19
private def transposeCommonDescriptor (_r : Fin 2) : List Nat := [4]
private def transposeMismatchLocal (r : Fin 2) : Except TransposePreflightError Unit :=
  if r.val = 0 then .error .sourceLayoutMismatch else .ok ()
private def transposeMismatchReserved (_r : Fin 2) : Bool := false
private def transposeMismatchAgreed (_r : Fin 2) : Except TransposePreflightError Unit :=
  .error .collectiveDescriptorMismatch

private def transposeStage4Local := transposeMismatchLocal
private def transposeStage4Reserved := transposeMismatchReserved
private def transposeStage4Agreed (r : Fin 2) : Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeStage4Local r

private def transposeStage4Input : PencilSpec.Spec.P2pTransposeContract.Input 2 where
  preflight := fun r => (transposeStage4Local r).isOk
  reserve := fun r => (transposeStage4Local r).isOk && transposeStage4Reserved r
  receives := fun _ => false
  sends := fun _ => false

private def transposeStage5Local (_r : Fin 2) : Except TransposePreflightError Unit := .ok ()
private def transposeStage5Reserved (r : Fin 2) : Bool := r.val = 1
private def transposeStage5Selected (r : Fin 2) : Except TransposePreflightError Unit :=
  match transposeStage5Local r with
  | .error error => .error error
  | .ok value => if transposeStage5Reserved r then .ok value else .error .preparationFailed
private def transposeStage5Agreed (r : Fin 2) : Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeStage5Selected r

private def transposeStage5Input : PencilSpec.Spec.P2pTransposeContract.Input 2 where
  preflight := fun r => (transposeStage5Local r).isOk
  reserve := fun r => (transposeStage5Local r).isOk && transposeStage5Reserved r
  receives := fun _ => false
  sends := fun _ => false

private def transposeAllPassLocal (_r : Fin 2) : Except TransposePreflightError Unit := .ok ()
private def transposeAllReserved (_r : Fin 2) : Bool := true
private def transposeAllPassSelected (r : Fin 2) : Except TransposePreflightError Unit :=
  match transposeAllPassLocal r with
  | .error error => .error error
  | .ok value => if transposeAllReserved r then .ok value else .error .preparationFailed
private def transposeAllPass (r : Fin 2) : Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeAllPassSelected r

private def transposeAllToAllvMismatchContract : Prop :=
  AllToAllvExecutionPreflightContract transposeMismatchHeader transposeCommonDescriptor
    transposeMismatchLocal transposeMismatchAgreed

private def transposeP2pMismatchContract : Prop :=
  PointToPointExecutionPreflightContract transposeMismatchHeader transposeCommonDescriptor
    transposeMismatchLocal transposeMismatchReserved transposeMismatchAgreed

private def transposeStage4Contract : Prop :=
  PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeStage4Local transposeStage4Reserved transposeStage4Agreed

private def transposeStage5Contract : Prop :=
  PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeStage5Local transposeStage5Reserved transposeStage5Agreed

private def transposeAllPassContract : Prop :=
  PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeAllPassLocal transposeAllReserved transposeAllPass

private def transposeAllToAllvPeerAgreed (r : Fin 2) : Except TransposePreflightError Unit :=
  agreePreflightWithPeer Finset.univ .collectivePreconditionFailed transposeMismatchLocal r

private def transposeAllToAllvPeerContract : Prop :=
  AllToAllvExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeMismatchLocal transposeAllToAllvPeerAgreed

private def transposeUniformPreparationFailed (_r : Fin 2) :
    Except TransposePreflightError Unit := .error .preparationFailed

private def transposeAllToAllvUniformPreparationRejected : Prop :=
  ¬ AllToAllvExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeAllPassLocal transposeUniformPreparationFailed

private def transposeP2pUniformPreparationRejected : Prop :=
  ¬ PointToPointExecutionPreflightContract transposeCommonHeader transposeCommonDescriptor
    transposeAllPassLocal transposeAllReserved transposeUniformPreparationFailed

private theorem transposeMismatchHeader_not_agree :
    ¬ CollectiveAgree Finset.univ transposeMismatchHeader true := by
  intro h
  have h01 := h.mp rfl (0 : Fin 2) (Finset.mem_univ _) (1 : Fin 2) (Finset.mem_univ _)
  norm_num [transposeMismatchHeader] at h01

private theorem transposeCommonHeader_agrees :
    CollectiveAgree Finset.univ transposeCommonHeader true := by
  simp [CollectiveAgree, transposeCommonHeader]

private theorem transposeCommonDescriptor_agrees :
    CollectiveAgree Finset.univ transposeCommonDescriptor true := by
  simp [CollectiveAgree, transposeCommonDescriptor]

private theorem transposeReady_false_impossible :
    ¬ CollectiveAllValid Finset.univ (fun _ : Fin 2 => true) false := by
  simp [CollectiveAllValid]

private theorem transposeStage4Local_not_all_valid :
    ¬ ∀ r : Fin 2, (transposeStage4Local r).isOk = true := by
  intro h
  have h0 := h (0 : Fin 2)
  simp [transposeStage4Local, transposeMismatchLocal, Except.isOk, Except.toBool] at h0

private theorem transposeStage5Local_valid :
    CollectiveAllValid Finset.univ (fun r => (transposeStage5Local r).isOk) true := by
  simp [CollectiveAllValid, transposeStage5Local, Except.isOk, Except.toBool]

private theorem transposeStage4_asymmetric :
    AsymmetricPreflightContract .collectivePreconditionFailed
      transposeStage4Local transposeStage4Agreed := by
  unfold transposeStage4Agreed
  exact agreePreflightWithPeer_satisfies_contract (k := 2)
    .collectivePreconditionFailed transposeStage4Local

private theorem transposeStage5_asymmetric :
    AsymmetricPreflightContract .collectivePreconditionFailed
      (fun r => match transposeStage5Local r with
        | .error error => .error error
        | .ok value => if transposeStage5Reserved r then .ok value else .error .preparationFailed)
      transposeStage5Agreed := by
  unfold transposeStage5Agreed transposeStage5Selected
  exact agreePreflightWithPeer_satisfies_contract (k := 2)
    .collectivePreconditionFailed (fun r => match transposeStage5Local r with
      | .error error => .error error
      | .ok value => if transposeStage5Reserved r then .ok value else .error .preparationFailed)

private theorem transposeAllPass_asymmetric :
    AsymmetricPreflightContract .collectivePreconditionFailed
      (fun r => match transposeAllPassLocal r with
        | .error error => .error error
        | .ok value => if transposeAllReserved r then .ok value else .error .preparationFailed)
      transposeAllPass := by
  unfold transposeAllPass transposeAllPassSelected
  exact agreePreflightWithPeer_satisfies_contract (k := 2)
    .collectivePreconditionFailed (fun r => match transposeAllPassLocal r with
      | .error error => .error error
      | .ok value => if transposeAllReserved r then .ok value else .error .preparationFailed)

private theorem transposeAllToAllvMismatchContract_proof :
    transposeAllToAllvMismatchContract := by
  unfold transposeAllToAllvMismatchContract AllToAllvExecutionPreflightContract
  unfold PencilSpec.Spec.Collectives.CollectivePreflightContract
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro _ r
    rfl
  · intro hHeader _ r
    exact False.elim (transposeMismatchHeader_not_agree hHeader)
  · intro hHeader _ _ r
    exact False.elim (transposeMismatchHeader_not_agree hHeader)
  · intro hHeader _ _
    exact False.elim (transposeMismatchHeader_not_agree hHeader)

private theorem transposeP2pMismatchContract_proof : transposeP2pMismatchContract := by
  unfold transposeP2pMismatchContract PointToPointExecutionPreflightContract
  unfold PencilSpec.Spec.Collectives.P2pExecutionPreflightContract
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro _ r
    rfl
  · intro hHeader _ r
    exact False.elim (transposeMismatchHeader_not_agree hHeader)
  · intro hHeader _ _ r
    exact False.elim (transposeMismatchHeader_not_agree hHeader)
  · intro hHeader _ _ _
    exact False.elim (transposeMismatchHeader_not_agree hHeader)
  · intro hHeader _ _ _
    exact False.elim (transposeMismatchHeader_not_agree hHeader)

private theorem transposeStage4Contract_proof : transposeStage4Contract := by
  unfold transposeStage4Contract PointToPointExecutionPreflightContract
  unfold PencilSpec.Spec.Collectives.P2pExecutionPreflightContract
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hNotHeader r
    exact False.elim (hNotHeader transposeCommonHeader_agrees)
  · intro _ hNotReady r
    exact False.elim (transposeReady_false_impossible hNotReady)
  · intro _ _ hNotDesc r
    exact False.elim (hNotDesc transposeCommonDescriptor_agrees)
  · intro _ _ _ hInvalid
    exact transposeStage4_asymmetric
  · intro _ _ _ hValid
    have hAll := hValid.mp rfl
    exact False.elim (transposeStage4Local_not_all_valid
      (fun r => hAll r (Finset.mem_univ r)))

private theorem transposeStage5Contract_proof : transposeStage5Contract := by
  unfold transposeStage5Contract PointToPointExecutionPreflightContract
  unfold PencilSpec.Spec.Collectives.P2pExecutionPreflightContract
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hNotHeader r
    exact False.elim (hNotHeader transposeCommonHeader_agrees)
  · intro _ hNotReady r
    exact False.elim (transposeReady_false_impossible hNotReady)
  · intro _ _ hNotDesc r
    exact False.elim (hNotDesc transposeCommonDescriptor_agrees)
  · intro _ _ _ hInvalid
    have hAll := transposeStage5Local_valid.mp rfl
    cases hInvalid.mpr hAll
  · intro _ _ _ hValid
    exact transposeStage5_asymmetric

private theorem transposeAllPassContract_proof : transposeAllPassContract := by
  unfold transposeAllPassContract PointToPointExecutionPreflightContract
  unfold PencilSpec.Spec.Collectives.P2pExecutionPreflightContract
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hNotHeader r
    exact False.elim (hNotHeader transposeCommonHeader_agrees)
  · intro _ hNotReady r
    exact False.elim (transposeReady_false_impossible hNotReady)
  · intro _ _ hNotDesc r
    exact False.elim (hNotDesc transposeCommonDescriptor_agrees)
  · intro _ _ _ hInvalid
    have hAll : ∀ r ∈ Finset.univ, (transposeAllPassLocal r).isOk = true := by
      intro r hr
      simp [transposeAllPassLocal, Except.isOk, Except.toBool]
    cases hInvalid.mpr hAll
  · intro _ _ _ hValid
    exact transposeAllPass_asymmetric

private def transposeP2pPreflightChecks : Prop :=
  (transposeMismatchHeader 0 ≠ transposeMismatchHeader 1) ∧
  (transposeMismatchLocal 0 = .error .sourceLayoutMismatch) ∧
  (transposeMismatchReserved 0 = false) ∧
  (∀ r : Fin 2, transposeMismatchAgreed r = .error .collectiveDescriptorMismatch) ∧
  transposeAllToAllvMismatchContract ∧ transposeP2pMismatchContract ∧
  transposeStage4Contract ∧ transposeStage5Contract ∧
  (p2pExecutionPreflightResult transposeStage4Local transposeStage4Reserved 0 =
    .error .sourceLayoutMismatch) ∧
  (p2pExecutionPreflightResult transposeStage4Local transposeStage4Reserved 1 =
    .error .collectivePreconditionFailed) ∧
  (PencilSpec.Spec.P2pTransposeContract.failure transposeStage4Input 0 = .localPreflightErr) ∧
  (PencilSpec.Spec.P2pTransposeContract.failure transposeStage4Input 1 = .peerPreflightErr) ∧
  (p2pOutcomeToError .sourceLayoutMismatch
    (PencilSpec.Spec.P2pTransposeContract.failure transposeStage4Input 0) =
      some .sourceLayoutMismatch) ∧
  (p2pOutcomeToError .preparationFailed
    (PencilSpec.Spec.P2pTransposeContract.failure transposeStage4Input 1) =
      some .collectivePreconditionFailed) ∧
  (p2pExecutionPreflightResult transposeStage5Local transposeStage5Reserved 0 =
    .error .preparationFailed) ∧
  (p2pExecutionPreflightResult transposeStage5Local transposeStage5Reserved 1 =
    .error .collectivePreconditionFailed) ∧
  (PencilSpec.Spec.P2pTransposeContract.failure transposeStage5Input 0 = .localReserveErr) ∧
  (PencilSpec.Spec.P2pTransposeContract.failure transposeStage5Input 1 = .peerReserveErr) ∧
  (p2pOutcomeToError .preparationFailed
    (PencilSpec.Spec.P2pTransposeContract.failure transposeStage5Input 0) =
      some .preparationFailed) ∧
  (p2pOutcomeToError .preparationFailed
    (PencilSpec.Spec.P2pTransposeContract.failure transposeStage5Input 1) =
      some .collectivePreconditionFailed) ∧
  transposeAllPassContract ∧
  transposeAllToAllvPeerContract ∧
  transposeAllToAllvUniformPreparationRejected ∧
  transposeP2pUniformPreparationRejected

private theorem transposeThreePeers_prefix : PrefixConsistentPeers transposeThreePeers := by
  intro i hi
  have hi3 : i < 3 := by simpa [transposeThreePeers] using hi
  interval_cases i <;> simp [transposeThreePeers]

private theorem transposeAsymmetricPeers_prefix :
    PrefixConsistentPeers transposeAsymmetricPeers := by
  intro i hi
  have hi2 : i < 2 := by simpa [transposeAsymmetricPeers] using hi
  interval_cases i <;> simp [transposeAsymmetricPeers]

private theorem transposeAllToAllvPeerContract_proof : transposeAllToAllvPeerContract := by
  unfold transposeAllToAllvPeerContract AllToAllvExecutionPreflightContract
  unfold PencilSpec.Spec.Collectives.CollectivePreflightContract
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hNotHeader r
    exact False.elim (hNotHeader transposeCommonHeader_agrees)
  · intro _ hNotReady r
    exact False.elim (transposeReady_false_impossible hNotReady)
  · intro _ _ hNotDesc r
    exact False.elim (hNotDesc transposeCommonDescriptor_agrees)
  · intro _ _ _
    exact agreePreflightWithPeer_satisfies_contract (k := 2)
      .collectivePreconditionFailed transposeMismatchLocal

private theorem transposeAllToAllvUniformPreparationRejected_proof :
    transposeAllToAllvUniformPreparationRejected := by
  unfold transposeAllToAllvUniformPreparationRejected
  intro hContract
  have hHeader := transposeCommonHeader_agrees
  have hReady : CollectiveAllValid Finset.univ (fun _ : Fin 2 => true) true := by
    simp [CollectiveAllValid]
  have hDescriptor := transposeCommonDescriptor_agrees
  have hValid : CollectiveAllValid Finset.univ
      (fun r => (transposeAllPassLocal r).isOk) true := by
    simp [CollectiveAllValid, transposeAllPassLocal, Except.isOk, Except.toBool]
  have hAsymmetric := hContract.2.2.2 hHeader hReady hDescriptor
  have hExpected := hAsymmetric.1 hValid (0 : Fin 2)
  simp [transposeUniformPreparationFailed, transposeAllPassLocal] at hExpected

private theorem transposeP2pUniformPreparationRejected_proof :
    transposeP2pUniformPreparationRejected := by
  unfold transposeP2pUniformPreparationRejected PointToPointExecutionPreflightContract
  intro hContract
  have hHeader := transposeCommonHeader_agrees
  have hReady : CollectiveAllValid Finset.univ (fun _ : Fin 2 => true) true := by
    simp [CollectiveAllValid]
  have hDescriptor := transposeCommonDescriptor_agrees
  have hValid : CollectiveAllValid Finset.univ
      (fun r => (transposeAllPassLocal r).isOk) true := by
    simp [CollectiveAllValid, transposeAllPassLocal, Except.isOk, Except.toBool]
  have hAsymmetric := hContract.2.2.2.2 hHeader hReady hDescriptor hValid
  have hStage4Valid : CollectiveAllValid Finset.univ
      (fun r => (transposeAllPassSelected r).isOk) true := by
    simp [CollectiveAllValid, transposeAllPassSelected, transposeAllPassLocal,
      transposeAllReserved, Except.isOk, Except.toBool]
  have hExpected := hAsymmetric.1 hStage4Valid (0 : Fin 2)
  simp [transposeUniformPreparationFailed, transposeAllPassLocal,
    transposeAllReserved] at hExpected

theorem transpose_count_and_workspace_limits :
    transposeCountAndWorkspaceChecks ∧
    PrefixConsistentPeers transposeThreePeers ∧
    PrefixConsistentPeers transposeAsymmetricPeers ∧
    WellFormedPlanPeers 2 2 2 0 transposeGoodPeers ∧
    transposeGoodWfpPostCounts ∧
    (∀ p ∈ transposeBadRankPeers, p.peerCoord < 2) ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeBadRankPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeBadRegionPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeDuplicateRankPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 0 transposeDuplicateCoordPeers ∧
    ¬ WellFormedPlanPeers 2 2 2 2 transposeGoodPeers ∧
    ¬ WellFormedPlanPeers 2 3 2 0 transposeGoodPeers ∧
    ¬ WellFormedPlanPeers 3 2 2 0 transposeGoodPeers ∧
    transposeP2pPreflightChecks := by
  have hGoodWf : WellFormedPlanPeers 2 2 2 0 transposeGoodPeers := by
    unfold WellFormedPlanPeers
    refine ⟨by simp [transposeGoodPeers], by decide, ?_, by decide, ?_, by decide,
      ?_, by decide, by decide, ?_⟩
    · intro i hi
      have hi2 : i < 2 := by simpa [transposeGoodPeers] using hi
      interval_cases i <;> simp [transposeGoodPeers]
    · intro p hp
      simp [transposeGoodPeers] at hp
      rcases hp with rfl | rfl <;> decide
    · intro p hp
      simp [transposeGoodPeers] at hp
      rcases hp with rfl | rfl <;> decide
    · intro p hp
      simp [transposeGoodPeers] at hp
      rcases hp with rfl | rfl <;> decide
  have hGoodReq : workspaceRequirementsSpec 7 3 .allToAllv
      (transposeGoodPeers.map PlanPeerDescriptor.seg) 1 = some (2, 2) := by decide
  have hPost := wellFormedPlanPeers_discharges_postCountsChecks
    7 3 2 2 2 0 1 2 2 2 2 .allToAllv transposeGoodPeers hGoodWf
    (by decide) (by decide) hGoodReq
  have hExpectedPost : transposeGoodWfpPostCounts := by
    simpa [transposeGoodWfpPostCounts, transposeGoodPeers] using hPost
  have hBadRank : ¬ WellFormedPlanPeers 2 2 2 0 transposeBadRankPeers := by
    intro hWF
    rcases hWF with ⟨_, _, _, _, hRankBound, _, _, _, _, _⟩
    have hbad := hRankBound ⟨2, 0, ⟨1, 1, 0, 0⟩, true⟩ (by simp [transposeBadRankPeers])
    norm_num [transposeBadRankPeers] at hbad
  have hBadRegion : ¬ WellFormedPlanPeers 2 2 2 0 transposeBadRegionPeers := by
    intro hWF
    rcases hWF with ⟨_, _, _, _, _, _, _, _, _, hRegion⟩
    have hbad := hRegion ⟨0, 0, ⟨1, 1, 0, 0⟩, false⟩ (by simp [transposeBadRegionPeers])
    norm_num at hbad
  have hBadDuplicateRank :
      ¬ WellFormedPlanPeers 2 2 2 0 transposeDuplicateRankPeers := by
    intro hWF
    rcases hWF with ⟨_, _, _, hRanksNodup, _, _, _, _, _, _⟩
    norm_num [transposeDuplicateRankPeers] at hRanksNodup
  have hBadDuplicateCoord :
      ¬ WellFormedPlanPeers 2 2 2 0 transposeDuplicateCoordPeers := by
    intro hWF
    rcases hWF with ⟨_, _, _, _, _, hCoordsNodup, _, _, _, _⟩
    norm_num [transposeDuplicateCoordPeers] at hCoordsNodup
  have hBadLocalCoord : ¬ WellFormedPlanPeers 2 2 2 2 transposeGoodPeers := by
    intro hWF
    rcases hWF with ⟨_, hLocal, _, _, _, _, _, _, _, _⟩
    norm_num at hLocal
  have hBadSendTotal : ¬ WellFormedPlanPeers 2 3 2 0 transposeGoodPeers := by
    intro hWF
    rcases hWF with ⟨_, _, _, _, _, _, _, hSendTotal, _, _⟩
    norm_num [transposeGoodPeers] at hSendTotal
  have hBadPeerLength : ¬ WellFormedPlanPeers 3 2 2 0 transposeGoodPeers := by
    intro hWF
    rcases hWF with ⟨hLength, _, _, _, _, _, _, _, _, _⟩
    norm_num [transposeGoodPeers] at hLength
  have hCountChecks : transposeCountAndWorkspaceChecks := by
    unfold transposeCountAndWorkspaceChecks
    repeat' apply And.intro
    all_goals decide
  have hP2pChecks : transposeP2pPreflightChecks := by
    unfold transposeP2pPreflightChecks
    refine ⟨by decide, by decide, by decide, by decide,
      transposeAllToAllvMismatchContract_proof, transposeP2pMismatchContract_proof,
      transposeStage4Contract_proof, transposeStage5Contract_proof,
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
      transposeAllPassContract_proof, transposeAllToAllvPeerContract_proof,
      transposeAllToAllvUniformPreparationRejected_proof,
      transposeP2pUniformPreparationRejected_proof⟩
    all_goals decide
  exact ⟨hCountChecks, transposeThreePeers_prefix, transposeAsymmetricPeers_prefix,
    hGoodWf, hExpectedPost, by decide, hBadRank, hBadRegion,
    hBadDuplicateRank, hBadDuplicateCoord,
    hBadLocalCoord, hBadSendTotal, hBadPeerLength, hP2pChecks⟩

private def transposeTimedFieldsAllToAllv (rank : Fin 2) : TransposeTimingFields :=
  { pack := if rank.val = 0 then 2 else 5
    postReceive := 0
    receiveWait := 0
    collectiveWait := 3
    unpack := 4
    sendWait := 0
    total := if rank.val = 0 then 9 else 12 }

private def transposeTimedAllToAllv (rank : Fin 2) : TransposeTimingObs :=
  { timedCall := true
    operationWord := 20
    execValid := true
    preflightRejected := false
    result := .ok ()
    stateBefore := 3
    stateAfter := 4
    timing := some (transposeTimedFieldsAllToAllv rank) }

private def transposeUntimedAllToAllv (_rank : Fin 2) : TransposeTimingObs :=
  { timedCall := false
    operationWord := 19
    execValid := true
    preflightRejected := false
    result := .ok ()
    stateBefore := 3
    stateAfter := 4
    timing := none }

private def transposeMixedTiming (rank : Fin 2) : TransposeTimingObs :=
  { timedCall := rank.val = 0
    operationWord := if rank.val = 0 then 20 else 19
    execValid := true
    preflightRejected := false
    result := .error .collectiveDescriptorMismatch
    stateBefore := 3
    stateAfter := 3
    timing := none }

private def transposeFailedTiming (_rank : Fin 2) : TransposeTimingObs :=
  { timedCall := true
    operationWord := 20
    execValid := false
    preflightRejected := true
    result := .error (.workspaceTooSmall 4 1 2 0)
    stateBefore := 3
    stateAfter := 3
    timing := none }

private def transposeFailedWithTiming (rank : Fin 2) : TransposeTimingObs :=
  { timedCall := true
    operationWord := 20
    execValid := rank.val = 0
    preflightRejected := false
    result := .error .preparationFailed
    stateBefore := 3
    stateAfter := 3
    timing := if rank.val = 0 then some (transposeTimedFieldsAllToAllv rank) else none }

private def transposeNonzeroSendWait (rank : Fin 2) : TransposeTimingObs :=
  { transposeTimedAllToAllv rank with
    timing := some ({ transposeTimedFieldsAllToAllv rank with sendWait := 1 }) }

private def transposeMixedMutatedState (rank : Fin 2) : TransposeTimingObs :=
  { transposeMixedTiming rank with
    stateAfter := if rank.val = 0 then 4 else 3 }

private def transposeUntimedSomeTiming (rank : Fin 2) : TransposeTimingObs :=
  { timedCall := false
    operationWord := 19
    execValid := rank.val = 0
    preflightRejected := false
    result := if rank.val = 0 then .ok () else .error .sourceLayoutMismatch
    stateBefore := 3
    stateAfter := 3
    timing := if rank.val = 0 then some (transposeTimedFieldsAllToAllv rank) else none }

private def transposeRejectedMutatesState (_rank : Fin 2) : TransposeTimingObs :=
  { timedCall := true
    operationWord := 20
    execValid := false
    preflightRejected := true
    result := .error .preparationFailed
    stateBefore := 3
    stateAfter := 4
    timing := none }

private def transposeSuccessfulInvalid (_rank : Fin 2) : TransposeTimingObs :=
  { timedCall := false
    operationWord := 19
    execValid := false
    preflightRejected := false
    result := .ok ()
    stateBefore := 3
    stateAfter := 3
    timing := none }

private def transposeAllTimedOneFailed (rank : Fin 2) : TransposeTimingObs :=
  { timedCall := true
    operationWord := 20
    execValid := true
    preflightRejected := false
    result := if rank.val = 0 then .ok () else .error .sourceLayoutMismatch
    stateBefore := 3
    stateAfter := 3
    timing := if rank.val = 0 then some (transposeTimedFieldsAllToAllv rank) else none }

private def transposeTimedFieldsP2p (rank : Fin 2) : TransposeTimingFields :=
  { pack := if rank.val = 0 then 2 else 6
    postReceive := 3
    receiveWait := 4
    collectiveWait := 0
    unpack := 5
    sendWait := 7
    total := if rank.val = 0 then 21 else 25 }

private def transposeTimedP2p (rank : Fin 2) : TransposeTimingObs :=
  { timedCall := true
    operationWord := 30
    execValid := true
    preflightRejected := false
    result := .ok ()
    stateBefore := 3
    stateAfter := 4
    timing := some (transposeTimedFieldsP2p rank) }

private def transposeNonzeroCollectiveWait (rank : Fin 2) : TransposeTimingObs :=
  { transposeTimedP2p rank with
    timing := some ({ transposeTimedFieldsP2p rank with collectiveWait := 1 }) }

theorem transpose_timing_observations :
    TransposeTimingContract .allToAllv 19 20 transposeTimedAllToAllv ∧
    ¬ TransposeTimingContract .allToAllv 20 20 transposeTimedAllToAllv ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeFailedWithTiming ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeNonzeroSendWait ∧
    ¬ TransposeTimingContract .pointToPoint 29 30 transposeNonzeroCollectiveWait ∧
    (transposeTimedFieldsAllToAllv 0).pack ≠ (transposeTimedFieldsAllToAllv 1).pack ∧
    TransposeTimingContract .allToAllv 19 20 transposeUntimedAllToAllv ∧
    TransposeTimingContract .allToAllv 19 20 transposeMixedTiming ∧
    (∀ r : Fin 2, (transposeMixedTiming r).result = .error .collectiveDescriptorMismatch ∧
      (transposeMixedTiming r).stateAfter = (transposeMixedTiming r).stateBefore ∧
      (transposeMixedTiming r).timing = none) ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeMixedMutatedState ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeUntimedSomeTiming ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeRejectedMutatesState ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeSuccessfulInvalid ∧
    ¬ TransposeTimingContract .allToAllv 19 20 transposeAllTimedOneFailed ∧
    TransposeTimingContract .allToAllv 19 20 transposeFailedTiming ∧
    TransposeTimingContract .pointToPoint 29 30 transposeTimedP2p ∧
    (transposeTimedFieldsP2p 0).pack ≠ (transposeTimedFieldsP2p 1).pack := by
  simp [TransposeTimingContract, TransposeTimingObs.validForMode,
    transposeTimedFieldsAllToAllv, transposeTimedAllToAllv, transposeUntimedAllToAllv,
    transposeMixedTiming, transposeFailedTiming, transposeTimedFieldsP2p,
    transposeTimedP2p, transposeFailedWithTiming, transposeNonzeroSendWait,
    transposeNonzeroCollectiveWait, transposeMixedMutatedState, transposeUntimedSomeTiming,
    transposeRejectedMutatesState, transposeSuccessfulInvalid, transposeAllTimedOneFailed,
    Except.isOk, Except.toBool]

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
    ``rank_ordered_map,
    ``scalar_widths, ``retired_widths, ``named_prefix, ``zero_first, ``reversed_axes,
    ``competing_defects, ``commit_errors, ``short_chunked_prefix, ``cross_grid, ``serial_shape,
    ``chunked_layout_errors,
    ``chunked_no_repartition, ``raw_components, ``raw_column_major, ``filter_values, ``publication,
    ``descriptor_boundary, ``key_errors, ``byte_boundary, ``combined_limit, ``metadata_mixed,
    ``flat_key, ``prefix_read, ``bounded_scan, ``flush_retry, ``mpi_reset,
    ``uncertain_append, ``mpi_no_overwrite, ``mpi_open_modes, ``mpi_permissions, ``mpi_shutdown,
    ``options_and_identity, ``public_tree_limits, ``path_rules, ``graph_rejection, ``tree_bounds,
    ``validTree, ``freshLeaf, ``hdf5_insert, ``read_alias_not_orphan, ``unknown_object,
    ``hdf5_inspection_scope, ``hdf5_failure,
    ``hdf5_no_unrelated_insert, ``hdf5_shutdown,
    ``collection_first_error, ``collection_shape, ``collection_atomic, ``named_collection,
    ``legal_route, ``two_layouts, ``illegal_route, ``real_direction, ``real_shapes,
    ``real_dc, ``real_boundary, ``r2r_factors, ``r2r_representable_factor,
    ``dht_and_r2r_values, ``invalid_plan, ``checked_standalone_fft_preflight,
    ``engine_options, ``local_times, ``workspace_reuse, ``carrier_poison,
    ``rank_failures, ``owner_rejection, ``preflight_order, ``pre_resource_preparation_failed,
    ``misplaced_real_axis,
    ``invalid_spectrum, ``endpoint_planes,
    ``count_rejection, ``single_spectrum, ``entry_precedence,
    ``collection_dc, ``canRun, ``member_panic, ``member_preflight, ``execution_prefix,
    ``member_before_transaction, ``mixed_member_outcome,
    ``pre_agreement_descriptor_gates, ``catalog_scalar_contracts,
    ``asymmetric_preflight, ``axis_and_decomposition_priority,
    ``topology_construction_order, ``pencil_construction_order,
    ``transpose_count_and_workspace_limits, ``transpose_timing_observations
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
