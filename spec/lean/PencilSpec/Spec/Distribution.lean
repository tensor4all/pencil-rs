import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Logic.Equiv.Basic
import Mathlib.Order.Interval.Finset.Nat

/-!
# First-principles spatial distribution and storage contracts

Defines the implementation-independent mathematical requirements for
distributing an array across ranks and indexing its local storage:

- `Partition1D length parts`: any half-open interval family `[lo c, hi c)`
  within `0 ..< length` that assigns every global index `i < length` to a
  unique owner `c < parts`. Empty rank ranges are permitted, and load balance
  (`Balanced`) is defined separately rather than required for algebraic
  equivalence. Total length conservation (`sum_lengths`) is derived from
  bounds and unique ownership rather than redundantly assumed.
- `PencilDist`: an N-dimensional product of `Partition1D`s on the decomposed
  axes and full extents on the remaining axes, guaranteeing a unique owning
  topology coordinate for every global spatial coordinate.
- `LocalStorageLayout`: an abstract bijection between a rank's owned
  `(spatial, extra)` points and `Fin (localLen * extra)`.
- `PublicFloorColMajor`: the concrete public API contract (`partition_range`
  floor rule and column-major layout) kept distinct from the abstract
  distribution contract above.

This module imports nothing from `Algorithm` or `Impl`.
-/

namespace PencilSpec.Spec.Distribution

open Finset

/-! ## Abstract 1-D partition -/

/-- A 1-D half-open partition of `0 ..< length` across `parts` ranks.
No formula (such as floor division) or load balance is prescribed here: any
disjoint complete cover with unique ownership suffices for algebraic
equivalence. -/
structure Partition1D (length parts : ℕ) where
  lo : ℕ → ℕ
  hi : ℕ → ℕ
  lo_le_hi : ∀ c < parts, lo c ≤ hi c
  hi_le_length : ∀ c < parts, hi c ≤ length
  unique_owner : ∀ i < length, ∃! c, c < parts ∧ lo c ≤ i ∧ i < hi c

namespace Partition1D

/-- Local extent owned by rank `c`. -/
def len {length parts : ℕ} (P : Partition1D length parts) (c : ℕ) : ℕ :=
  P.hi c - P.lo c

/-- Ownership predicate: rank `c` owns global index `i`. -/
def owns {length parts : ℕ} (P : Partition1D length parts) (c i : ℕ) : Prop :=
  c < parts ∧ P.lo c ≤ i ∧ i < P.hi c

/-- Optional per-axis load-balance predicate: rank extents differ by at most 1
(empty ranges remain allowed when `length < parts`). Not required by
`Partition1D` itself. -/
def Balanced {length parts : ℕ} (P : Partition1D length parts) : Prop :=
  ∀ c₁ < parts, ∀ c₂ < parts, P.len c₁ ≤ P.len c₂ + 1

/-- Every owned index lies below `length`. -/
theorem owned_lt_length {length parts : ℕ} (P : Partition1D length parts)
    {c i : ℕ} (h : P.owns c i) : i < length :=
  lt_of_lt_of_le h.2.2 (P.hi_le_length c h.1)

/-- Distinct ranks own disjoint index sets. -/
theorem owns_disjoint {length parts : ℕ} (P : Partition1D length parts)
    {c₁ c₂ i : ℕ} (h₁ : P.owns c₁ i) (h₂ : P.owns c₂ i) : c₁ = c₂ := by
  have hi : i < length := P.owned_lt_length h₁
  obtain ⟨_, _, huniq⟩ := P.unique_owner i hi
  exact (huniq c₁ h₁).trans (huniq c₂ h₂).symm

/-- Total length conservation derived from bounds and unique ownership
(no redundant assumption in `Partition1D`). -/
theorem sum_lengths {length parts : ℕ} (P : Partition1D length parts) :
    ∑ c ∈ Finset.range parts, P.len c = length := by
  have hcard : ∀ c ∈ Finset.range parts, (Finset.Ico (P.lo c) (P.hi c)).card = P.len c := by
    intro c _
    simp [len, Nat.card_Ico]
  rw [← Finset.sum_congr rfl hcard]
  have hdisj : Set.PairwiseDisjoint (Finset.range parts : Set ℕ)
      (fun c => Finset.Ico (P.lo c) (P.hi c)) := by
    intro c₁ hc₁ c₂ hc₂ hne
    dsimp [Function.onFun]
    rw [Finset.disjoint_left]
    intro i hi₁ hi₂
    simp only [Finset.mem_coe, Finset.mem_range] at hc₁ hc₂
    simp only [Finset.mem_Ico] at hi₁ hi₂
    exact hne (P.owns_disjoint ⟨hc₁, hi₁.1, hi₁.2⟩ ⟨hc₂, hi₂.1, hi₂.2⟩)
  rw [← Finset.card_biUnion hdisj]
  have heq : (Finset.range parts).biUnion (fun c => Finset.Ico (P.lo c) (P.hi c)) =
      Finset.range length := by
    ext i
    simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_Ico]
    constructor
    · rintro ⟨c, hc, hlo, hhi⟩
      exact lt_of_lt_of_le hhi (P.hi_le_length c hc)
    · intro hi
      obtain ⟨c, ⟨hc, hlo, hhi⟩, _⟩ := P.unique_owner i hi
      exact ⟨c, hc, hlo, hhi⟩
  rw [heq, Finset.card_range]

end Partition1D

/-! ## Abstract N-D pencil distribution -/

/-- An N-dimensional array distributed across an M-dimensional process grid
using arbitrary `Partition1D`s on the decomposed axes. -/
structure PencilDist (N M : ℕ) where
  globalShape : Fin N → ℕ
  grid : Fin M → ℕ
  decomp : Fin M → Fin N
  decomp_inj : Function.Injective decomp
  axisPart : (t : Fin M) → Partition1D (globalShape (decomp t)) (grid t)

namespace PencilDist

/-- Valid global spatial coordinate. -/
def ValidGlobal {N M : ℕ} (P : PencilDist N M) (g : Fin N → ℕ) : Prop :=
  ∀ a, g a < P.globalShape a

/-- Valid topology coordinate. -/
def ValidCoord {N M : ℕ} (P : PencilDist N M) (c : Fin M → ℕ) : Prop :=
  ∀ t, c t < P.grid t

/-- Topology coordinate `c` owns global spatial coordinate `g`. -/
def Owns {N M : ℕ} (P : PencilDist N M) (c : Fin M → ℕ) (g : Fin N → ℕ) : Prop :=
  P.ValidCoord c ∧ P.ValidGlobal g ∧
    ∀ t, (P.axisPart t).lo (c t) ≤ g (P.decomp t) ∧ g (P.decomp t) < (P.axisPart t).hi (c t)

/-- Every valid global spatial coordinate is owned by a unique topology coordinate. -/
theorem unique_owner {N M : ℕ} (P : PencilDist N M) (g : Fin N → ℕ) (hg : P.ValidGlobal g) :
    ∃! c, P.Owns c g := by
  have hex : ∀ t : Fin M, ∃! ct, ct < P.grid t ∧
      (P.axisPart t).lo ct ≤ g (P.decomp t) ∧ g (P.decomp t) < (P.axisPart t).hi ct :=
    fun t => (P.axisPart t).unique_owner (g (P.decomp t)) (hg (P.decomp t))
  choose owner howner huniq using hex
  refine ⟨owner, ⟨fun t => (howner t).1, hg, fun t => (howner t).2⟩, ?_⟩
  intro c hc
  funext t
  exact huniq t (c t) ⟨hc.1 t, (hc.2.2 t).1, (hc.2.2 t).2⟩

end PencilDist

/-! ## Abstract local storage bijection -/

/-- An implementation-independent local storage layout: a bijection between
owned local `(spatial, extra)` points and flat slots `Fin (localLen * extra)`.
Does not prescribe column-major or row-major ordering. -/
structure LocalStorageLayout (Point : Type) (localLen extra : ℕ) where
  slot : Point ≃ Fin (localLen * extra)

/-! ## Concrete public API contract (kept distinct from abstract `Partition1D`) -/

/-- The concrete floor-rule partition contract publicly promised by
`pencil_array::partition_range` and `Pencil::local_ranges`. -/
def PublicFloorRule (length parts : ℕ) (lo hi : ℕ → ℕ) : Prop :=
  ∀ c < parts, lo c = (length * c) / parts ∧ hi c = (length * (c + 1)) / parts

/-- Concrete column-major storage contract (first physical axis fastest). -/
def PublicColMajorContract (shape : List ℕ) (offset : List ℕ → ℕ) : Prop :=
  ∀ coords, List.Forall₂ (· < ·) coords shape →
    offset coords =
      (coords.zipWith (fun i s => (i, s)) shape).foldr (fun p acc => p.1 + p.2 * acc) 0

end PencilSpec.Spec.Distribution
