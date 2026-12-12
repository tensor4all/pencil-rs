import PencilSpec.RegionWalk
import PencilSpec.SpatialRemap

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

namespace PencilSpec.Gather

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

end PencilSpec.Gather
