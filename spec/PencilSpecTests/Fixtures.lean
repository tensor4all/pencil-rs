import PencilSpec.Spec.Array.Distribution
import PencilSpec.Spec.Array.Remap
import PencilSpec.Spec.Array.Transpose
import PencilSpec.Spec.Array.Collectives
import PencilSpec.Spec.Array.ArrayOps
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Spec.Io.IoSession
import PencilSpec.Spec.Fft.DistributedFftExecution
import PencilSpec.Spec.Protocol
import PencilSpec.Spec.Fft.Dft
import PencilSpec.Spec.Fft.R2cNd
import PencilSpec.Spec.Fft.FftApi
import Mathlib.Tactic.FinCases
import PencilSpec.Spec.Array.CollectiveOperationContract
import PencilSpec.Spec.Array.P2pTransposeContract
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith
import Lean

namespace PencilSpecTests.Fixtures

open PencilSpec.Spec.Array.Distribution
open PencilSpec.Spec.Array.Remap
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Array.ArrayConstruction
open PencilSpec.Spec.Fft.FftApi
open PencilSpec.Spec.Io.IoSession

@[simp] def twoRank {α} (a b : α) (r : Fin 2) : α := if r.val = 0 then a else b

/-! ## Side 1: Alternative valid implementations (Spec is not over-specified) -/

/-- Alternative 1-D partition: remainder-first block distribution. -/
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

/-- Remainder-first partition satisfies `Spec.Array.Distribution.Partition1D`. -/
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

/-- Unbalanced all-on-rank-0 partition satisfies `Partition1D` (`Balanced` not required). -/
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

/-- Row-major 2-D bijection satisfies `LocalStorageLayout`. -/
def rowMajor2D (m n : ℕ) : LocalStorageLayout (Fin m × Fin n) (m * n) 1 where
  slot :=
    (finProdFinEquiv (m := m) (n := n)).trans
      (Equiv.cast (by simp))

def square : PencilDist 2 1 where
  globalShape _ := 2
  grid _ := 2
  decomp _ := 0
  decomp_inj := fun _ _ _ => Subsingleton.elim _ _
  axisPart _ := allOnRank0 2 2 (by decide)

def oldRec : Rec := { value := 7, spatialRank := 1 }
def newRec : Rec := { value := 9, spatialRank := 1 }

end PencilSpecTests.Fixtures
