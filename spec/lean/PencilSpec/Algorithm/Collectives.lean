import PencilSpec.Algorithm.RegionWalk
import PencilSpec.Algorithm.SpatialRemap
import PencilSpec.Spec.Collectives

/-!
# `gather_layout` in `crates/pencil-array/src/collectives.rs`

`advance_coordinates` visits the last grid axis fastest. Its ordinal is not an
MPI rank: `build_gather_metadata` stores each visited block in `slots[rank_at(c)]`.
The common descriptor fixes the pencil and extra count. `RankOrder` models the
common Cartesian bijection, and scalar reductions return exact MIN and MAX.

For `unpack_block` the model starts with physical offsets, divides out the extra
index and inverts the memory permutation. It assumes the tagged block transfers
preserve the values. It does not model message scheduling, allocation, machine
integer conversions, or failures of the MPI implementation.
-/

namespace PencilSpec.Algorithm.Collectives

open PencilSpec.Algorithm.ArrayLayout PencilSpec.Algorithm.Transpose PencilSpec.Algorithm.TransposeBuffer PencilSpec.Algorithm.TransposeDistributed PencilSpec.Algorithm.TransposeExchange PencilSpec.Algorithm.RegionWalk PencilSpec.Algorithm.SpatialRemap

namespace Gather

open Finset SpatialRemapRouting

section Grid

variable {M : ℕ}

def lastFirst (v : Fin M → ℕ) : Fin M → ℕ := fun i => v i.rev

theorem reverse_twice (v : Fin M → ℕ) : lastFirst (lastFirst v) = v := by
  funext i
  simp [lastFirst]

def gridSize (g : Fin M → ℕ) : ℕ := ∏ i, g i

theorem prod_lastFirst (g : Fin M → ℕ) : ∏ i, lastFirst g i = gridSize g := by
  simpa [lastFirst, gridSize] using Equiv.prod_comp (Fin.revPerm (n := M)) g

def ordinal (g c : Fin M → ℕ) : ℕ := finColOff M (lastFirst g) (lastFirst c)

/-- Reverse the axes to reuse the first-axis-fastest carry in `advanceOuter`.
The offset component is unused. -/
def advance (g c : Fin M → ℕ) : Fin M → ℕ :=
  lastFirst (RegionWalk.advanceOuter M (lastFirst g) (fun _ => 0) ⟨lastFirst c, 0⟩).counter

def coordsAt (g : Fin M → ℕ) : ℕ → (Fin M → ℕ)
  | 0 => fun _ => 0
  | k + 1 => advance g (coordsAt g k)

theorem coordsAt_spec (g : Fin M → ℕ) (hpos : ∀ a, 0 < g a) (k : ℕ)
    (hk : k < gridSize g) : (∀ a, coordsAt g k a < g a) ∧ ordinal g (coordsAt g k) = k := by
  induction k with
  | zero => exact ⟨hpos, RegionWalk.finColOff_zero M (lastFirst g)⟩
  | succ k ih =>
    obtain ⟨hb, hr⟩ := ih (by omega)
    have hnext : finColOff M (lastFirst g) (lastFirst (coordsAt g k)) + 1 < ∏ j, lastFirst g j := by
      rw [prod_lastFirst, ← ordinal, hr]; exact hk
    obtain ⟨h, hoff, -⟩ := RegionWalk.advanceOuter_spec M (lastFirst g) (fun _ => 0)
      ⟨lastFirst (coordsAt g k), 0⟩ 0 (fun i => hb i.rev) hnext (by simp)
    refine ⟨fun a => ?_, ?_⟩
    · simpa [coordsAt, advance, lastFirst] using h a.rev
    · simp only [coordsAt, ordinal, advance, reverse_twice]
      exact hoff.trans (congrArg Nat.succ hr)

private theorem carry_wrap : (n : ℕ) → (ext : Fin n → ℕ) → (cur : RegionWalk.Cursor n) →
    (∀ j, cur.counter j + 1 = ext j) →
      (RegionWalk.advanceOuter n ext (fun _ => 0) cur).counter = fun _ => 0
  | 0, _, _, _ => by funext j; exact j.elim0
  | n + 1, ext, cur, hc => by
    have noNext : ¬ (cur.counter 0 + 1 < ext 0) := by rw [hc]; exact Nat.lt_irrefl _
    have ih := carry_wrap n (fun i => ext i.succ)
      ⟨fun i => cur.counter i.succ, cur.offset - cur.counter 0 * 0⟩ (fun i => hc i.succ)
    simp only [RegionWalk.advanceOuter, noNext, ↓reduceIte, ih]
    funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> rfl

private theorem ordinal_last (n : ℕ) (d : Fin n → ℕ) (hd : ∀ i, 0 < d i) :
    finColOff n d (fun i => d i - 1) + 1 = ∏ i, d i := by
  induction n with
  | zero => simp [finColOff]
  | succ n ih =>
    rw [finColOff, Fin.prod_univ_succ, ← ih (fun i => d i.succ) (fun i => hd i.succ), Nat.mul_succ]
    have := hd 0
    omega

/-- At the last visit every digit wraps. Before it, `coordsAt_spec` gives
strictly increasing ordinals, so the loop never terminates early. -/
theorem coordsAt_last (g : Fin M → ℕ) (hpos : ∀ a, 0 < g a) (k : ℕ)
    (hk : k + 1 = gridSize g) : advance g (coordsAt g k) = fun _ => 0 := by
  obtain ⟨hb, hr⟩ := coordsAt_spec g hpos k (by omega)
  have hd : ∀ i, 0 < lastFirst g i := fun i => hpos i.rev
  have hm := ordinal_last M (lastFirst g) hd
  rw [prod_lastFirst, ← hk] at hm
  have h := finColOff_inj M (lastFirst g) (lastFirst (coordsAt g k)) (fun i => lastFirst g i - 1)
    (fun i => hb i.rev) (fun i => Nat.sub_lt (hd i) one_pos) (hr.trans (Nat.succ.inj hm).symm)
  have wrap := carry_wrap M (lastFirst g) ⟨lastFirst (coordsAt g k), 0⟩
    (fun i => by change lastFirst (coordsAt g k) i + 1 = _; rw [h]; exact Nat.sub_add_cancel (hd i))
  simp only [advance, wrap]
  rfl

end Grid

variable {N M R : ℕ} (p : Pencil N M) (order : RankOrder p R)

/-- The actual loop on the process grid enumerates the valid coordinates once. -/
noncomputable def walk : Fin (gridSize p.parts) ≃ {c // p.Valid c} where
  toFun k := ⟨coordsAt p.parts k, (coordsAt_spec _ p.parts_pos k k.isLt).1⟩
  invFun c := ⟨ordinal p.parts c.val, by
    rw [← prod_lastFirst]
    exact finColOff_lt M _ _ (fun i => c.prop i.rev)⟩
  left_inv k := Fin.ext (coordsAt_spec _ p.parts_pos k k.isLt).2
  right_inv c := by
    have hb := finColOff_lt M (lastFirst p.parts) (lastFirst c.val) (fun i => c.prop i.rev)
    rw [prod_lastFirst] at hb
    obtain ⟨h, he⟩ := coordsAt_spec p.parts p.parts_pos (ordinal p.parts c.val) hb
    have hinj := finColOff_inj M (lastFirst p.parts) _ _ (fun i => h i.rev)
      (fun i => c.prop i.rev) he
    apply Subtype.ext
    funext i
    simpa using congrFun hinj i.rev

/-- `rank_at` acts after the walk, not in place of it. -/
noncomputable def visitRank : Fin (gridSize p.parts) ≃ Fin R := (walk p).trans order.symm

def blockCount (extra : ℕ) (c : Fin M → ℕ) := (p.box c).size * extra

def tableCount (extra : ℕ) (r : Fin R) := blockCount p extra (order r).val

/-- The only constraint on each observer's table is what the loop writes
at each walk step. No two observers need be assumed to agree. -/
def Filled (extra : ℕ) (table : Fin R → ℕ) : Prop :=
  ∀ k, table (visitRank p order k) = blockCount p extra (coordsAt p.parts k)

theorem table_unique (extra : ℕ) {table : Fin R → ℕ} (h : Filled p order extra table) :
    table = tableCount p order extra := by
  funext r
  obtain ⟨k, rfl⟩ := (visitRank p order).surjective r
  rw [h, tableCount, visitRank, Equiv.trans_apply, Equiv.apply_symm_apply]
  rfl

def localFirst (counts : Fin R → ℕ) (r : Fin R) := if counts r = 0 then R else r.val

/-- The minimum of the rank-or-size scalars is the first nonempty block,
with `R` as the all-empty sentinel. -/
noncomputable def first (counts : Fin R → ℕ) (root : Fin R) : ℕ :=
  univ.inf' ⟨root, mem_univ _⟩ (localFirst counts)

theorem first_empty (counts : Fin R → ℕ) (root : Fin R) (h : ∀ r, counts r = 0) :
    first counts root = R :=
  Finset.inf'_eq_of_forall _ _ (fun r _ => by simp [localFirst, h r])

theorem first_nonempty (counts : Fin R → ℕ) (root r : Fin R) (hr : counts r ≠ 0)
    (hmin : ∀ i, counts i ≠ 0 → r ≤ i) : first counts root = r.val := by
  refine le_antisymm ?_ ?_
  · have h := Finset.inf'_le (s := univ) (localFirst counts) (mem_univ r)
    simpa [first, localFirst, hr] using h
  · apply Finset.le_inf'
    intro i _
    by_cases hi : counts i = 0
    · simp [localFirst, hi]
    · simpa [localFirst, hi] using (show r.val ≤ i.val from hmin i hi)

theorem reductions_match (extra : ℕ) (tables : Fin R → Fin R → ℕ) (viewLen : Fin R → ℕ)
    (filled : ∀ r, Filled p order extra (tables r)) (own : ∀ r, tables r r = viewLen r)
    (root observer : Fin R) :
    univ.sup viewLen = univ.sup (tables observer) ∧ first viewLen root = first (tables observer) root := by
  have all := fun r => table_unique p order extra (filled r)
  have h : viewLen = tables observer := by
    funext r
    rw [← own r, all r, all observer]
  rw [h]
  exact ⟨rfl, rfl⟩

/-! ## `unpack_block` -/

def globalLen := ∏ a, p.globalShape a

noncomputable def globalOffset (pos : ∀ a, 0 < p.globalShape a) : Global p ≃ Fin (globalLen p) :=
  Equiv.ofBijective (fun g => ⟨requestIndex p g, requestIndex_lt p g⟩) <| by
    constructor
    · intro g h he
      exact Subtype.ext (finColOff_inj N _ _ _ g.prop h.prop (congrArg Fin.val he))
    · intro i
      obtain ⟨g,hg,he⟩ := finColOff_exists N p.globalShape pos i.val i.isLt
      exact ⟨⟨g,hg⟩, Fin.ext he⟩

abbrev Physical (extra : ℕ) := Σ r, Fin (extra * localLen p order r)

/-- Add the extra index to the spatial ownership bijection. -/
noncomputable def physical (extra : ℕ) : Global p × Fin extra ≃ Physical p order extra :=
  ((pencilSlots p order).prodCongr (Equiv.refl _)).trans
    ((Equiv.sigmaProdDistrib _ _).trans (Equiv.sigmaCongrRight fun _ =>
      (Equiv.prodComm _ _).trans finProdFinEquiv))

noncomputable def logical (pos : ∀ a, 0 < p.globalShape a) (extra : ℕ) :
    Global p × Fin extra ≃ Fin (extra * globalLen p) :=
  (Equiv.prodComm _ _).trans (((Equiv.refl _).prodCongr (globalOffset p pos)).trans finProdFinEquiv)

theorem physical_owned {extra : ℕ} (r : Fin R) (g : Local p order r) (e : Fin extra) :
    physical p order extra (g.val,e) = ⟨r, finProdFinEquiv (e, localSlot p order r g)⟩ := by
  unfold physical
  rw [Equiv.trans_apply, Equiv.prodCongr_apply]
  dsimp only [Prod.map]
  rw [pencilSlots_owned p order r g]
  rfl

theorem table_total (pos : ∀ a, 0 < p.globalShape a) (extra : ℕ) :
    ∑ r, tableCount p order extra r = globalLen p * extra := by
  have h := Fintype.card_congr ((physical p order extra).symm.trans (logical p pos extra))
  simp only [Physical, Fintype.card_sigma, Fintype.card_fin] at h
  simp_rw [Nat.mul_comm extra] at h
  exact h

/-- The physical inner loop decodes memory coordinates, then undoes the
memory permutation and adds the rank's lower bounds. -/
def unpackCoord (L : Layout N) (i : ℕ) : Fin N → ℕ :=
  fun a => L.lo a + finColDecode N L.memExt i (L.perm.symm a)

theorem unpackCoord_off (L : Layout N) {g : Fin N → ℕ} (hg : L.inBox g) :
    unpackCoord L (L.off g) = g := by
  have hb : ∀ j, L.memIdx g j < L.memExt j := by
    intro j
    have := hg (L.perm j)
    simp only [Layout.memIdx, Layout.memExt, Layout.ext]
    omega
  funext a
  unfold unpackCoord
  rw [Layout.off_eq_finColMajor_mem, ← finColOff_eq_finColMajor,
      finColDecode_finColOff N L.memExt (L.memIdx g) hb]
  have := hg a
  simp only [Layout.memIdx, Equiv.apply_symm_apply]
  omega

def unpackIndex {extra : ℕ} (w : Physical p order extra) : ℕ :=
  let L := p.layout (order w.1).val
  let g := unpackCoord L (w.2.val % L.localLen)
  finColOff N p.globalShape g + w.2.val / L.localLen * globalLen p

theorem unpack_index (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ} (g : Global p) (e : Fin extra) :
    unpackIndex p order (physical p order extra (g,e)) = (logical p pos extra (g,e)).val := by
  obtain ⟨c,hc,_⟩ := p.owns_existsUnique g.val g.prop
  let r := order.symm ⟨c,hc.1⟩
  have hr : p.Owns g.val (order r).val := by simp [r, hc]
  let x : Local p order r := ⟨g, hr⟩
  have hx : physical p order extra (g,e) = ⟨r, finProdFinEquiv (e,localSlot p order r x)⟩ :=
    physical_owned p order r x e
  rw [hx]
  let L := p.layout (order r).val
  have hlt : L.off g.val < L.localLen := L.off_lt_localLen _ hr.2
  have hpos := Nat.zero_lt_of_lt hlt
  change finColOff N p.globalShape (unpackCoord L ((finProdFinEquiv (e,localSlot p order r x)).val % L.localLen)) +
    (finProdFinEquiv (e,localSlot p order r x)).val / L.localLen * globalLen p =
    (finProdFinEquiv (e,globalOffset p pos g)).val
  rw [finProdFinEquiv_apply_val, finProdFinEquiv_apply_val, localSlot_index]
  change finColOff _ _ (unpackCoord L ((L.off g.val + L.localLen * e.val) % L.localLen)) +
    (L.off g.val + L.localLen * e.val) / L.localLen * globalLen p =
    finColOff N p.globalShape g.val + globalLen p * e.val
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt, unpackCoord_off L hr.2,
    Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt hlt, Nat.zero_add, Nat.mul_comm e.val]

theorem unpack_in_bounds (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ}
    (w : Physical p order extra) : unpackIndex p order w < extra * globalLen p := by
  obtain ⟨⟨g,e⟩,rfl⟩ := (physical p order extra).surjective w
  rw [unpack_index p order pos]
  exact Fin.isLt _

/-- Every root slot has exactly one physical writer, including when some
ranks have no elements. This is derived from the loop's computed index. -/
theorem unpack_once (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ} (i : Fin (extra * globalLen p)) :
    ∃! w : Physical p order extra, unpackIndex p order w = i.val := by
  obtain ⟨⟨g,e⟩,rfl⟩ := (logical p pos extra).surjective i
  refine ⟨physical p order extra (g,e), unpack_index p order pos g e, ?_⟩
  intro w hw
  obtain ⟨⟨g',e'⟩,rfl⟩ := (physical p order extra).surjective w
  rw [unpack_index p order pos] at hw
  exact congrArg _ ((logical p pos extra).injective (Fin.ext hw))

/-- A seeded slot keeps its seed only if no iteration writes it. -/
noncomputable def unpack {α : Type} {extra : ℕ} (src : Physical p order extra → α) (seed : α)
    (i : Fin (extra * globalLen p)) : α := by
  classical
  exact if h : ∃ w, unpackIndex p order w = i.val then src h.choose else seed

theorem gather_root_value {α : Type} (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ}
    (src : Physical p order extra → α) (seed : α) (r : Fin R) (g : Local p order r) (e : Fin extra) :
    unpack p order src seed (logical p pos extra (g.val,e)) =
      src ⟨r, finProdFinEquiv (e,localSlot p order r g)⟩ := by
  have h := unpack_once p order pos (logical p pos extra (g.val,e))
  unfold unpack
  rw [dite_eq_left h.exists, h.unique h.exists.choose_spec (unpack_index p order pos g.val e),
    physical_owned p order r g e]

theorem unpack_seed_independent {α : Type} (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ}
    (src : Physical p order extra → α) (a b : α) : unpack p order src a = unpack p order src b := by
  funext i
  unfold unpack
  rw [dite_eq_left (unpack_once p order pos i).exists, dite_eq_left (unpack_once p order pos i).exists]

/-- Materialize the computed slots only on the root. -/
noncomputable def result {α : Type} {extra : ℕ} (src : Physical p order extra → α)
    (seed : α) (root r : Fin R) : Option (List α) :=
  if r = root then some (List.ofFn (unpack p order src seed)) else none

theorem unpack_empty {α : Type} (root r : Fin R) (src : Physical p order 0 → α) (seed : α) :
    IsEmpty (Physical p order 0) ∧ result p order src seed root root = some [] ∧
      (r ≠ root → result p order src seed root r = none) := by
  refine ⟨⟨fun w => by have := w.2.isLt; simp at this⟩, ?_, ?_⟩
  · simp [result]
  · intro h; simp [result, h]

/-- Omitting the batch term aliases two different slots of a one-point box. -/
example : ∃ e e' : Fin 2, e ≠ e' ∧
    finProdFinEquiv (e, (0 : Fin 1)) ≠ finProdFinEquiv (e', (0 : Fin 1)) ∧
    (finProdFinEquiv (e, (0 : Fin 1))).val % 1 = (finProdFinEquiv (e', (0 : Fin 1))).val % 1 :=
  ⟨0, 1, by decide, by decide, by decide⟩

end Gather

/-!
# Checked signed sums in `crates/pencil-array/src/collectives.rs`

A block is a rank's input in physical storage order. The outer list is in
communicator rank order. `none` represents `IntegerOverflow`, not a preparation
or allocation failure. `mapM` models the collective outcome of the local
folds; it does not model when individual ranks finish. On success, MPI must
deliver each partial at its rank index. No reassociation is assumed.
-/

namespace Reduction

/-- The signed domain with `bits` value bits and one sign bit. -/
def fits (bits : ℕ) (x : ℤ) : Prop := -(2 ^ bits : ℤ) ≤ x ∧ x < 2 ^ bits

instance (bits : ℕ) (x : ℤ) : Decidable (fits bits x) := by unfold fits; infer_instance

theorem i32_fits (x : Int32) : fits 31 x.toInt := ⟨x.le_toInt, x.toInt_lt⟩
theorem i64_fits (x : Int64) : fits 63 x.toInt := ⟨x.le_toInt, x.toInt_lt⟩

/-- `checked_add` tests the next accumulator, not just the final sum. -/
def checkedAdd (bits : ℕ) (acc x : ℤ) : Option ℤ :=
  if fits bits (acc + x) then some (acc + x) else none

def checkedSum (bits : ℕ) (xs : List ℤ) : Option ℤ := xs.foldlM (checkedAdd bits) 0

private theorem fold_sound (bits : ℕ) (xs : List ℤ) (acc s : ℤ)
    (h : xs.foldlM (checkedAdd bits) acc = some s) : s = acc + xs.sum := by
  induction xs generalizing acc with
  | nil => simpa [eq_comm] using h
  | cons x xs ih =>
    rw [List.foldlM_cons] at h
    unfold checkedAdd at h
    split at h
    · rw [List.sum_cons, ← add_assoc]; exact ih (acc + x) h
    · contradiction

theorem checkedSum_sound {bits : ℕ} {xs : List ℤ} {s : ℤ}
    (h : checkedSum bits xs = some s) : s = xs.sum := by
  simpa using fold_sound bits xs 0 s h

/-- `agree_sum_result` rejects the entire operation if any local fold failed. -/
theorem partials_fail_iff (bits : ℕ) (blocks : List (List ℤ)) :
    blocks.mapM (checkedSum bits) = none ↔ ∃ xs ∈ blocks, checkedSum bits xs = none :=
  List.mapM_eq_none_iff

private theorem partials_exact {bits : ℕ} {blocks : List (List ℤ)} {parts : List ℤ}
    (h : blocks.mapM (checkedSum bits) = some parts) : parts = blocks.map List.sum := by
  apply List.mapM_eq_some_iff_forall₂.mp at h
  induction h with
  | nil => rfl
  | cons h₁ _ ih => exact congrArg₂ List.cons (checkedSum_sound h₁) ih

/-- First fold each local block. Only successful partials enter the second
checked fold, in the order returned by `all_gather_into`. -/
def twoStage (bits : ℕ) (blocks : List (List ℤ)) : Option ℤ :=
  (blocks.mapM (checkedSum bits)).bind (checkedSum bits)

theorem twoStage_sound {bits : ℕ} {blocks : List (List ℤ)} {s : ℤ}
    (h : twoStage bits blocks = some s) : s = blocks.flatten.sum := by
  obtain ⟨parts, hp, hs⟩ := Option.bind_eq_some_iff.mp h
  rw [checkedSum_sound hs, partials_exact hp, List.sum_flatten]

/-- The transfer contract is pointwise: each receiver gets exactly one
partial per sender, in sender rank order. No result agreement is assumed. -/
def rankResult (bits : ℕ) (blocks : List (List ℤ)) (received : List ℤ) : Option ℤ :=
  (blocks.mapM (checkedSum bits)).bind (fun _ => checkedSum bits received)

theorem rankResult_eq (bits : ℕ) (blocks : List (List ℤ)) (received : List ℤ)
    (transfer : ∀ parts, blocks.mapM (checkedSum bits) = some parts →
      ∀ i : ℕ, received[i]? = parts[i]?) :
    rankResult bits blocks received = twoStage bits blocks := by
  unfold rankResult twoStage
  cases h : blocks.mapM (checkedSum bits) with
  | none => rfl
  | some parts => rw [List.ext_getElem? (transfer parts h)]; rfl

theorem rankResult_sound (bits : ℕ) (blocks : List (List ℤ)) (received : List ℤ)
    (transfer : ∀ parts, blocks.mapM (checkedSum bits) = some parts →
      ∀ i : ℕ, received[i]? = parts[i]?) {s : ℤ} (h : rankResult bits blocks received = some s)
    {values : List ℤ} (partition : blocks.flatten.Perm values) : s = values.sum := by
  rw [rankResult_eq _ _ _ transfer] at h
  exact (twoStage_sound h).trans partition.sum_eq

theorem ranks_agree (bits : ℕ) (blocks : List (List ℤ))
    (received : Fin blocks.length → List ℤ)
    (transfer : ∀ r parts, blocks.mapM (checkedSum bits) = some parts →
      ∀ i : ℕ, (received r)[i]? = parts[i]?) (r s : Fin blocks.length) :
    rankResult bits blocks (received r) = rankResult bits blocks (received s) := by
  rw [rankResult_eq _ _ _ (transfer r), rankResult_eq _ _ _ (transfer s)]

/-- The same three values in the same order. A local overflow, a rank-fold
failure with all local folds successful, and a successful two-rank split. -/
theorem partition_counterexample (bits : ℕ) (h : 0 < bits) :
    let m : ℤ := 2 ^ bits - 1
    checkedSum bits [m, 1, -1] = none ∧
    [[m], [1], [-1]].mapM (checkedSum bits) = some [m, 1, -1] ∧
    twoStage bits [[m], [1], [-1]] = none ∧
    twoStage bits [[m], [1, -1]] = some m := by
  have hpow : (1 : ℤ) < 2 ^ bits := one_lt_pow₀ (by decide) (Nat.ne_of_gt h)
  have hm : fits bits (2 ^ bits - 1) := by unfold fits; omega
  have h1 : fits bits 1 := by unfold fits; omega
  have hn : fits bits (-1) := by unfold fits; omega
  have hz : fits bits 0 := by unfold fits; omega
  simp [checkedSum, twoStage, checkedAdd, List.mapM_cons, List.foldlM_cons, hm, h1, hn, hz,
    show ¬ fits bits (2 ^ bits) by simp [fits]]

example : twoStage 31 [[Int32.maxValue.toInt], [1], [-1]] = none ∧
    twoStage 31 [[Int32.maxValue.toInt], [1, -1]] = some Int32.maxValue.toInt := by
  rw [Int32.toInt_maxValue]; exact (partition_counterexample 31 (by decide)).2.2

example : twoStage 63 [[Int64.maxValue.toInt], [1], [-1]] = none ∧
    twoStage 63 [[Int64.maxValue.toInt], [1, -1]] = some Int64.maxValue.toInt := by
  rw [Int64.toInt_maxValue]; exact (partition_counterexample 63 (by decide)).2.2

example : twoStage 31 [[], [], []] = some 0 := by decide
example : twoStage 31 [[Int32.minValue.toInt], [], [-1, 1]] = some Int32.minValue.toInt := by
  decide
example : twoStage 63 [[Int64.minValue.toInt], [-1], [1]] = none := by decide

/-! ## Extrema and truth values

`mapped_extreme_layout` starts each local `min` at the greatest value and
`max` at the least. `collective_extreme` reduces the partials and the global
count distinguishes empty input from a real result equal to the identity.
`by_truth_layout` reduces the local truth values as zero or one. These claims
concern fixed input values, not NaNs, signed-zero bit patterns or effects of
calling a stateful predicate. `List.Perm` allows empty ranks, repartitioning,
and different local orders without losing repeated elements.
-/

variable {α : Type}

def extreme (op : α → α → α) (s : α) (blocks : List (List α)) : Option α :=
  if blocks.flatten = [] then none
  else some (blocks.foldl (fun acc block => op acc (block.foldl op s)) s)

private theorem extreme_eq (op : α → α → α) [Std.Associative op] (s : α)
    (hid : ∀ a, op a s = a) (blocks : List (List α)) :
    extreme op s blocks =
      if blocks.flatten = [] then none else some (blocks.flatten.foldl op s) := by
  have step : (fun (acc : α) (block : List α) => op acc (block.foldl op s)) =
      (fun acc block => block.foldl op acc) := by
    funext acc block
    rw [← List.foldl_assoc (op := op) (a₁ := acc) (a₂ := s), hid]
  rw [extreme, step, List.foldl_flatten]

private theorem extreme_perm (op : α → α → α) [Std.Associative op] [Std.Commutative op]
    (s : α) (hid : ∀ a, op a s = a) {rs ss : List (List α)} (h : rs.flatten.Perm ss.flatten) :
    extreme op s rs = extreme op s ss := by
  have empty : rs.flatten = [] ↔ ss.flatten = [] := by
    rw [← List.length_eq_zero_iff, ← List.length_eq_zero_iff, h.length_eq]
  rw [extreme_eq op s hid, extreme_eq op s hid, h.foldl_eq s]
  simp only [empty]

section Bounds

variable [LinearOrder α]

def globalMin [OrderTop α] (rs : List (List α)) : Option α := extreme min ⊤ rs
def globalMax [OrderBot α] (rs : List (List α)) : Option α := extreme max ⊥ rs

theorem globalMin_perm [OrderTop α] {rs ss : List (List α)} (h : rs.flatten.Perm ss.flatten) :
    globalMin rs = globalMin ss := extreme_perm min ⊤ (fun _ => min_eq_left le_top) h

theorem globalMax_perm [OrderBot α] {rs ss : List (List α)} (h : rs.flatten.Perm ss.flatten) :
    globalMax rs = globalMax ss := extreme_perm max ⊥ (fun _ => max_eq_left bot_le) h

theorem globalMin_some [OrderTop α] (rs : List (List α)) (h : rs.flatten ≠ []) :
    globalMin rs = some (rs.flatten.foldl min ⊤) := by
  rw [globalMin, extreme_eq min ⊤ (fun _ => min_eq_left le_top), ite_eq_right h]

theorem globalMax_some [OrderBot α] (rs : List (List α)) (h : rs.flatten ≠ []) :
    globalMax rs = some (rs.flatten.foldl max ⊥) := by
  rw [globalMax, extreme_eq max ⊥ (fun _ => max_eq_left bot_le), ite_eq_right h]

theorem globalMin_none [OrderTop α] (rs : List (List α)) :
    globalMin rs = none ↔ rs.flatten = [] := by simp [globalMin, extreme]

theorem globalMax_none [OrderBot α] (rs : List (List α)) :
    globalMax rs = none ↔ rs.flatten = [] := by simp [globalMax, extreme]

end Bounds

/-- A nonempty block of sentinel values must not be treated as empty. -/
example : globalMin [[], [(⊤ : Fin 3)]] = some ⊤ ∧
    globalMax [[(⊥ : Fin 3)], []] = some ⊥ := by decide

def globalAny (rs : List (List Bool)) : Bool := rs.any (fun r => r.any id)
def globalAll (rs : List (List Bool)) : Bool := rs.all (fun r => r.all id)

theorem globalAny_true (rs : List (List Bool)) : globalAny rs = true ↔ true ∈ rs.flatten := by
  simp [globalAny, List.mem_flatten]

theorem globalAll_false (rs : List (List Bool)) : globalAll rs = false ↔ false ∈ rs.flatten := by
  simp [globalAll, List.mem_flatten]

theorem globalAny_perm {rs ss : List (List Bool)} (h : rs.flatten.Perm ss.flatten) :
    globalAny rs = globalAny ss := by
  simpa only [List.any_flatten, globalAny] using (h.any_eq (f := id))

theorem globalAll_perm {rs ss : List (List Bool)} (h : rs.flatten.Perm ss.flatten) :
    globalAll rs = globalAll ss := by
  simpa only [List.all_flatten, globalAll] using (h.all_eq (f := id))

theorem truth_empty {rs : List (List Bool)} (h : rs.flatten = []) :
    globalAny rs = false ∧ globalAll rs = true := by
  unfold globalAny globalAll
  rw [← List.any_flatten, ← List.all_flatten, h]
  exact ⟨rfl, rfl⟩

/-- MPI MAX on the local `any` flags is OR, and MIN on `all` is AND. -/
theorem truth_flags (a b : Bool) :
    max a.toNat b.toNat = (a || b).toNat ∧ min a.toNat b.toNat = (a && b).toNat := by
  cases a <;> cases b <;> decide

/-! ## Refinement to `PencilSpec.Spec.Collectives` -/

/-- Checked two-stage signed summation satisfies `Spec.Collectives.CheckedSumExactOnSuccess`. -/
theorem twoStage_refines_checkedSum (bits : ℕ) :
    PencilSpec.Spec.Collectives.CheckedSumExactOnSuccess (twoStage bits) :=
  fun _ _ h => twoStage_sound h

/-- `globalAny` agrees with `Spec.Collectives.foldShards` for Boolean disjunction. -/
theorem globalAny_eq_foldShards (rs : List (List Bool)) :
    globalAny rs = PencilSpec.Spec.Collectives.foldShards (· || ·) false rs := by
  have hor : ∀ xs : List Bool, xs.any id = PencilSpec.Spec.Collectives.foldMonoid (· || ·) false xs := by
    intro xs
    unfold PencilSpec.Spec.Collectives.foldMonoid
    suffices h : ∀ acc, (acc || xs.any id) = xs.foldl (· || ·) acc by
      simpa using h false
    induction xs with
    | nil => intro acc; simp
    | cons x xs ih =>
        intro acc
        simp only [List.any_cons, id_eq, List.foldl_cons, ← ih, Bool.or_assoc]
  rw [PencilSpec.Spec.Collectives.foldShards_eq_foldMonoid (· || ·) false
    Bool.or_assoc Bool.or_false]
  rw [← hor rs.flatten]
  unfold globalAny
  rw [List.any_flatten]

/-- `globalAll` agrees with `Spec.Collectives.foldShards` for Boolean conjunction. -/
theorem globalAll_eq_foldShards (rs : List (List Bool)) :
    globalAll rs = PencilSpec.Spec.Collectives.foldShards (· && ·) true rs := by
  have hand : ∀ xs : List Bool, xs.all id = PencilSpec.Spec.Collectives.foldMonoid (· && ·) true xs := by
    intro xs
    unfold PencilSpec.Spec.Collectives.foldMonoid
    suffices h : ∀ acc, (acc && xs.all id) = xs.foldl (· && ·) acc by
      simpa using h true
    induction xs with
    | nil => intro acc; simp
    | cons x xs ih =>
        intro acc
        simp only [List.all_cons, id_eq, List.foldl_cons, ← ih, Bool.and_assoc]
  rw [PencilSpec.Spec.Collectives.foldShards_eq_foldMonoid (· && ·) true
    Bool.and_assoc Bool.and_true]
  rw [← hand rs.flatten]
  unfold globalAll
  rw [List.all_flatten]

/-- Nonempty `globalMin` agrees with `Spec.Collectives.foldShards min ⊤`. -/
theorem globalMin_eq_foldShards [LinearOrder α] [OrderTop α] (rs : List (List α))
    (hne : rs.flatten ≠ []) :
    globalMin rs = some (PencilSpec.Spec.Collectives.foldShards min ⊤ rs) := by
  rw [globalMin_some rs hne,
    PencilSpec.Spec.Collectives.foldShards_eq_foldMonoid min ⊤ min_assoc
      (fun _ => min_eq_left le_top)]
  rfl

/-- Nonempty `globalMax` agrees with `Spec.Collectives.foldShards max ⊥`. -/
theorem globalMax_eq_foldShards [LinearOrder α] [OrderBot α] (rs : List (List α))
    (hne : rs.flatten ≠ []) :
    globalMax rs = some (PencilSpec.Spec.Collectives.foldShards max ⊥ rs) := by
  rw [globalMax_some rs hne,
    PencilSpec.Spec.Collectives.foldShards_eq_foldMonoid max ⊥ max_assoc
      (fun _ => max_eq_left bot_le)]
  rfl

end Reduction

/-! ## Gather refinement to `PencilSpec.Spec.Collectives` -/

namespace Gather

open SpatialRemapRouting

/-- Source storage adapter for `Gather.gather_refines_spec`. -/
noncomputable def gatherSrcBuf {N M R : ℕ} {α : Type}
    (p : Pencil N M) (order : RankOrder p R) {extra : ℕ}
    (src : Gather.Physical p order extra → α) (fallback : α)
    (c : Fin M → ℕ) (slot : ℕ) : α := by
  classical
  exact if hc : p.Valid c then
    let r := order.symm ⟨c, hc⟩
    if hlt : slot < extra * localLen p order r then
      src ⟨r, ⟨slot, hlt⟩⟩
    else
      fallback
  else
    fallback

/-- Root-gathered output adapter for `Gather.gather_refines_spec`. -/
noncomputable def gatherOut {N M R : ℕ} {α : Type}
    (p : Pencil N M) (order : RankOrder p R)
    (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ}
    (src : Gather.Physical p order extra → α) (seed : α) (fallback : α)
    (g : Fin N → ℕ) (e : ℕ) : α := by
  classical
  exact if h : (∀ a, g a < p.globalShape a) ∧ e < extra then
    Gather.unpack p order src seed (Gather.logical p pos extra (⟨g, h.1⟩, ⟨e, h.2⟩))
  else
    fallback

theorem gather_refines_spec {N M R : ℕ} {α : Type}
    (p : Pencil N M) (order : RankOrder p R)
    (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ}
    (src : Gather.Physical p order extra → α) (seed : α) (fallback : α) :
    PencilSpec.Spec.Collectives.GatherPreservesValues
      p.toPencilDist
      (fun c g e => e * (p.layout c).localLen + (p.layout c).off g)
      (gatherSrcBuf p order src fallback)
      (gatherOut p order pos src seed fallback)
      extra := by
  intro g hg c hc e he
  have howns : p.Owns g c := (Pencil.toPencilDist_owns_iff p c g).mp hc
  let r : Fin R := order.symm ⟨c, howns.1⟩
  have hrc : (order r).val = c := by
    simp [r]
  have howns_r : p.Owns g (order r).val := hrc.symm ▸ howns
  have hslot_val :
      (finProdFinEquiv (⟨e, he⟩, localSlot p order r ⟨⟨g, hg⟩, howns_r⟩)).val =
        e * (p.layout c).localLen + (p.layout c).off g := by
    rw [finProdFinEquiv_apply_val, localSlot_index]
    change (p.layout (order r).val).off g + (p.layout (order r).val).localLen * e = _
    rw [hrc, Nat.add_comm, Nat.mul_comm]
  have hlt : e * (p.layout c).localLen + (p.layout c).off g < extra * localLen p order r := by
    rw [← hslot_val]
    exact (finProdFinEquiv (⟨e, he⟩, localSlot p order r ⟨⟨g, hg⟩, howns_r⟩)).isLt
  have hval := Gather.gather_root_value p order pos src seed r ⟨⟨g, hg⟩, howns_r⟩ ⟨e, he⟩
  have hcond : (∀ a, g a < p.globalShape a) ∧ e < extra := ⟨hg, he⟩
  unfold gatherOut gatherSrcBuf
  rw [dite_eq_left hcond, dite_eq_left howns.1, dite_eq_left hlt]
  rw [hval]
  congr 1
  refine Sigma.ext rfl (heq_of_eq (Fin.ext ?_))
  exact hslot_val

end Gather

end PencilSpec.Algorithm.Collectives
