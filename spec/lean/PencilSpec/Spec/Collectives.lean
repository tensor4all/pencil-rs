import Mathlib.Data.Finset.Basic
import Mathlib.Data.List.Perm.Basic
import PencilSpec.Spec.Distribution

/-!
# First-principles collective agreement, reduction, and gather contracts

Defines what collective preflight, global reductions, and root gather must
guarantee independently of complemented-MAX (`!value`), chunked exchanges,
or rank visitation order:

- `CollectiveAgree` ("all ranks supplied identical values") vs
  `CollectiveAllValid` ("all ranks passed `true`"): explicitly separated;
  `agree_ne_allValid_on_all_false` witnesses that all-`false` satisfies
  `CollectiveAgree` with `true` and `CollectiveAllValid` with `false`.
- `MonoidReductionSpec`: partition invariance holds for exact associative,
  commutative monoid operations (such as exact ordered min/max and Boolean
  `any`/`all`). It is intentionally **not** stated for checked integer sums or
  floating-point sums, whose overflow/rounding depends on grouping.
- `CheckedSumContract`: separates exactness on success (`res = some v → v = exactSum`)
  from order-dependent overflow failure.
- `GatherPreservesValues`: root gather recovers every global `(g, e)` value
  from its owning rank's local storage.

This module imports only `Mathlib` and `Spec.Distribution`.
-/

namespace PencilSpec.Spec.Collectives

open PencilSpec.Spec.Distribution

/-! ## Collective agreement vs collective validity -/

/-- Agreement contract: returns `true` iff every pair of ranks in `R` supplied
equal values. -/
def CollectiveAgree {ι α : Type} (R : Finset ι) (f : ι → α) (res : Bool) : Prop :=
  res = true ↔ ∀ r₁ ∈ R, ∀ r₂ ∈ R, f r₁ = f r₂

/-- Validity contract: returns `true` iff every rank in `R` supplied `true`. -/
def CollectiveAllValid {ι : Type} (R : Finset ι) (ok : ι → Bool) (res : Bool) : Prop :=
  res = true ↔ ∀ r ∈ R, ok r = true

/-- Any single `false` rank forces `CollectiveAllValid` to `false`. -/
theorem allValid_false_of_mem_false {ι : Type} {R : Finset ι} {ok : ι → Bool} {res : Bool}
    (h : CollectiveAllValid R ok res) {r : ι} (hr : r ∈ R) (hf : ok r = false) :
    res = false := by
  cases hres : res with
  | false => rfl
  | true =>
      have hall := h.mp hres r hr
      rw [hf] at hall
      cases hall

/-- Agreement and validity are distinct contracts: when every rank supplies
`false` on a nonempty communicator, all ranks agree (`true`), yet collective
validity is `false`. -/
theorem agree_ne_allValid_on_all_false {ι : Type} {R : Finset ι} (H : R.Nonempty) :
    CollectiveAgree R (fun _ : ι => false) true ∧
    CollectiveAllValid R (fun _ : ι => false) false := by
  constructor
  · simp [CollectiveAgree]
  · refine ⟨fun h => Bool.noConfusion h, ?_⟩
    intro hall
    obtain ⟨r, hr⟩ := H
    exact Bool.noConfusion (hall r hr)

/-! ## Partition invariance for exact associative-commutative monoids -/

/-- Exact fold of a partitioned sequence under an associative-commutative
monoid operation. -/
def foldMonoid {α : Type} (op : α → α → α) (unit : α) (xs : List α) : α :=
  xs.foldl op unit

/-- Fold over nested per-rank shards by folding each shard and then folding
the shard results. -/
def foldShards {α : Type} (op : α → α → α) (unit : α) (rs : List (List α)) : α :=
  (rs.map (foldMonoid op unit)).foldl op unit

private theorem foldl_op_shift {α : Type} (op : α → α → α)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (a : α) (xs : List α) :
    ∀ b, xs.foldl op (op a b) = op a (xs.foldl op b) := by
  induction xs with
  | nil => intro b; rfl
  | cons x xs ih =>
      intro b
      simp only [List.foldl_cons, hassoc]
      exact ih (op b x)

/-- Partition invariance for any associative monoid with right identity. -/
theorem foldShards_eq_foldMonoid {α : Type} (op : α → α → α) (unit : α)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hrid : ∀ a, op a unit = a)
    (rs : List (List α)) :
    foldShards op unit rs = foldMonoid op unit rs.flatten := by
  unfold foldShards foldMonoid
  suffices h : ∀ acc (rs : List (List α)),
      (rs.map (List.foldl op unit)).foldl op acc = rs.flatten.foldl op acc by
    exact h unit rs
  intro acc rs
  induction rs generalizing acc with
  | nil => rfl
  | cons r rs ih =>
      simp only [List.map_cons, List.foldl_cons, List.flatten_cons, List.foldl_append]
      rw [← ih]
      congr 1
      have hshift := foldl_op_shift op hassoc acc r unit
      rw [hrid] at hshift
      exact hshift.symm

theorem foldMonoid_perm {α : Type} (op : α → α → α) (unit : α)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hcomm : ∀ a b, op a b = op b a)
    {xs ys : List α} (hp : xs.Perm ys) :
    foldMonoid op unit xs = foldMonoid op unit ys := by
  unfold foldMonoid
  suffices h : ∀ acc, xs.foldl op acc = ys.foldl op acc from h unit
  induction hp with
  | nil => intro _; rfl
  | cons x _ ih => intro acc; simp only [List.foldl_cons]; exact ih (op acc x)
  | swap x y l =>
      intro acc
      simp only [List.foldl_cons]
      have : op (op acc y) x = op (op acc x) y := by
        rw [hassoc, hassoc, hcomm y x]
      rw [this]
  | trans _ _ ih₁ ih₂ => intro acc; exact (ih₁ acc).trans (ih₂ acc)

/-- Full partition invariance for any exact associative-commutative monoid. -/
theorem monoid_partition_invariant {α : Type} (op : α → α → α) (unit : α)
    (hassoc : ∀ a b c, op (op a b) c = op a (op b c))
    (hcomm : ∀ a b, op a b = op b a)
    (hrid : ∀ a, op a unit = a)
    {rs ss : List (List α)} (hperm : rs.flatten.Perm ss.flatten) :
    foldShards op unit rs = foldShards op unit ss := by
  rw [foldShards_eq_foldMonoid op unit hassoc hrid rs,
      foldShards_eq_foldMonoid op unit hassoc hrid ss]
  exact foldMonoid_perm op unit hassoc hcomm hperm

/-! ## Checked integer sums: exact value on success without false partition invariance -/

/-- Exactness contract for checked integer summation: when it succeeds, it
returns the exact mathematical integer sum. Overflow failure may legitimately
depend on shard grouping and is not claimed to be partition-invariant. -/
def CheckedSumExactOnSuccess (eval : List (List ℤ) → Option ℤ) : Prop :=
  ∀ rs v, eval rs = some v → v = rs.flatten.sum

/-! ## Root gather value preservation -/

/-- Root gather recovers every global `(g, e)` value from its owning rank's
local storage, independently of rank iteration order or wire framing. -/
def GatherPreservesValues {N M : ℕ} {α : Type}
    (P : PencilDist N M)
    (srcSlot : (Fin M → ℕ) → (Fin N → ℕ) → ℕ → ℕ)
    (srcBuf : (Fin M → ℕ) → ℕ → α)
    (gathered : (Fin N → ℕ) → ℕ → α)
    (extra : ℕ) : Prop :=
  ∀ g, P.ValidGlobal g →
    ∀ c, P.Owns c g →
      ∀ e < extra, gathered g e = srcBuf c (srcSlot c g e)

end PencilSpec.Spec.Collectives
