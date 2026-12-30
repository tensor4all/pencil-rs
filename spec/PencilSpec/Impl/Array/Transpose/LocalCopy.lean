import Aeneas
import PencilSpec.Algorithm.Array.RegionWalk.Oblivious
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared

/-! Element copies of the local transpose kernel (`fused_copy` in `transpose_kernel.rs`): a run,
a leaf rectangle and the cache-oblivious 2D copy replayed on an explicit stack. Each result is
the destination after an ordered list of writes `dst[d] = src[s]`. -/
namespace PencilSpec.Impl.Array.Transpose.LocalCopy

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.RegionWalk.Oblivious

/-! ## Ordered writes -/

section Writes

variable {T : Type}

/-- `acc` after `acc[w.2] = src[w.1]` (unchanged when `w.1` is out of range). -/
def writeOne (src acc : List T) (w : ℕ × ℕ) : List T :=
  match src[w.1]? with
  | some v => acc.set w.2 v
  | none => acc

/-- `dst` after the writes `dst[d] = src[s]` for the pairs `(s, d)` of `ws`, in order. -/
def writeAll (src dst : List T) (ws : List (ℕ × ℕ)) : List T :=
  ws.foldl (writeOne src) dst

@[simp] lemma writeAll_nil (src dst : List T) : writeAll src dst [] = dst := rfl

lemma writeAll_cons (src dst : List T) (w : ℕ × ℕ) (ws : List (ℕ × ℕ)) :
    writeAll src dst (w :: ws) = writeAll src (writeOne src dst w) ws := rfl

lemma writeAll_append (src dst : List T) (a b : List (ℕ × ℕ)) :
    writeAll src dst (a ++ b) = writeAll src (writeAll src dst a) b := List.foldl_append ..

@[simp] lemma length_writeOne (src acc : List T) (w : ℕ × ℕ) :
    (writeOne src acc w).length = acc.length := by
  unfold writeOne; split <;> simp

@[simp] lemma length_writeAll (src dst : List T) (ws : List (ℕ × ℕ)) :
    (writeAll src dst ws).length = dst.length := by
  induction ws generalizing dst with
  | nil => rfl
  | cons w ws ih => rw [writeAll_cons, ih, length_writeOne]

lemma writeOne_of_lt (src acc : List T) (s d : ℕ) (hs : s < src.length) :
    writeOne src acc (s, d) = acc.set d src[s] := by
  simp [writeOne, List.getElem?_eq_getElem hs]

/-- Writes whose source holds `f d` for each destination `d` leave `f x` at every written `x`
inside `dst` and `dst` elsewhere, whatever their order. -/
lemma writeAll_getElem? (f : ℕ → T) (src dst : List T) (ws : List (ℕ × ℕ))
    (h : ∀ w ∈ ws, src[w.1]? = some (f w.2)) (x : ℕ) :
    (writeAll src dst ws)[x]? =
      if x ∈ ws.map Prod.snd ∧ x < dst.length then some (f x) else dst[x]? := by
  induction ws generalizing dst with
  | nil => simp
  | cons w ws ih =>
    rw [writeAll_cons, ih _ fun v hv => h v (List.mem_cons_of_mem _ hv), length_writeOne]
    have hw := h w List.mem_cons_self
    simp only [writeOne, hw, List.map_cons, List.mem_cons, List.getElem?_set]
    by_cases hx : x ∈ ws.map Prod.snd <;> by_cases hd : x = w.2 <;> by_cases hl : x < dst.length <;>
      simp_all [eq_comm]

/-- Reading `src` through the window `src[o..o+n]` shifts the source offsets by `o`. -/
lemma writeAll_src_slice (src dst : List T) (o n : ℕ) (hn : o + n ≤ src.length)
    (ws : List (ℕ × ℕ)) (hws : ∀ w ∈ ws, w.1 < n) :
    writeAll (src.slice o (o + n)) dst ws = writeAll src dst (ws.map fun w => (o + w.1, w.2)) := by
  induction ws generalizing dst with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.map_cons, writeAll_cons]
    rw [ih _ fun v hv => hws v (List.mem_cons_of_mem _ hv)]
    congr 1
    simp only [writeOne]
    rw [List.getElem?_slice _ _ _ _ ⟨hn, by have := hws w List.mem_cons_self; omega⟩]

lemma setSlice_set (l l1 : List T) (o j : ℕ) (v : T) (hj : j < l1.length)
    (hl : o + l1.length ≤ l.length) :
    l.setSlice! o (l1.set j v) = (l.setSlice! o l1).set (o + j) v := by
  apply List.ext_getElem?
  intro x
  rw [List.getElem?_set]
  by_cases hlo : x < o
  · rw [List.setSlice!_getElem?_prefix _ _ _ _ hlo, List.setSlice!_getElem?_prefix _ _ _ _ hlo]
    simp; omega
  by_cases hhi : o + l1.length ≤ x
  · rw [List.setSlice!_getElem?_suffix _ _ _ _ (by simpa using hhi),
      List.setSlice!_getElem?_suffix _ _ _ _ hhi]
    simp; omega
  · rw [List.setSlice!_getElem?_middle _ _ _ _ ⟨by omega, by simp; omega, by omega⟩,
      List.setSlice!_getElem?_middle _ _ _ _ ⟨by omega, by omega, by omega⟩, List.getElem?_set]
    simp only [List.length_setSlice!]
    split_ifs <;> first | rfl | omega

/-- Writing through the window `dst[o..o+n]` and storing it back shifts the destination offsets
by `o`. -/
lemma setSlice_writeAll (src l l1 : List T) (o : ℕ) (hl : o + l1.length ≤ l.length)
    (ws : List (ℕ × ℕ)) (hws : ∀ w ∈ ws, w.2 < l1.length) :
    l.setSlice! o (writeAll src l1 ws) =
      writeAll src (l.setSlice! o l1) (ws.map fun w => (w.1, o + w.2)) := by
  induction ws generalizing l1 with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.map_cons, writeAll_cons]
    have hw := hws w List.mem_cons_self
    rw [ih _ (by simpa using hl) fun v hv => by simpa using hws v (List.mem_cons_of_mem _ hv)]
    congr 1
    simp only [writeOne]
    split
    · exact setSlice_set l l1 o w.2 _ hw hl
    · rfl

lemma setSlice_slice (l : List T) (o n : ℕ) (hn : o + n ≤ l.length) :
    l.setSlice! o (l.slice o (o + n)) = l := by
  apply List.ext_getElem?
  intro x
  by_cases hlo : x < o
  · rw [List.setSlice!_getElem?_prefix _ _ _ _ hlo]
  by_cases hhi : o + n ≤ x
  · rw [List.setSlice!_getElem?_suffix _ _ _ _ (by simp [List.slice_length]; omega)]
  · rw [List.setSlice!_getElem?_middle _ _ _ _ ⟨by omega, by simp [List.slice_length]; omega,
      by omega⟩, List.getElem?_slice _ _ _ _ ⟨hn, by omega⟩]
    congr 1; omega

end Writes

/-! ## Runs -/

section Run

variable {T : Type} (inst : core.clone.Clone T)

/-- `T::clone_from(a, b)` makes `a` equal to `b`: the `Clone` contract that the extracted element
copies rely on. -/
def CloneFromValid : Prop := ∀ a b : T, inst.clone_from a b = ok b

variable {inst}

lemma clone_from_spec (hclone : CloneFromValid inst) (a b : T) :
    inst.clone_from a b ⦃ r => r = b ⦄ := by
  rw [hclone]; exact (WP.spec_ok _).2 rfl

/-- One element copy `dst[i] = src[j]` as the extraction writes it. -/
lemma copy_elem_spec (hclone : CloneFromValid inst) (src dst : Slice T) (i j : Std.Usize)
    (hi : i.val < dst.length) (hj : j.val < src.length) :
    (do
      let (t, back) ← Slice.index_mut_usize dst i
      let t1 ← Slice.index_usize src j
      let t2 ← inst.clone_from t t1
      ok (back t2)) ⦃ d => d.val = writeOne src.val dst.val (j.val, i.val) ⦄ := by
  wp_idx_mut dst i as ⟨t, back⟩ ⟨rfl, rfl⟩
  wp_idx src j as t1 rfl
  wp_bind (clone_from_spec hclone _ _) as t2 rfl
  wp_ok
  simp [writeOne_of_lt _ _ _ _ (show j.val < src.val.length from hj)]

/-- The writes of `copy_run`: `len` consecutive elements from `so` to `do_`. -/
def runWrites (so do_ len : ℕ) : List (ℕ × ℕ) := (List.range len).map fun k => (so + k, do_ + k)

lemma runWrites_succ (so do_ n : ℕ) :
    runWrites so do_ (n + 1) = runWrites so do_ n ++ [(so + n, do_ + n)] := by
  simp [runWrites, List.range_succ]

lemma writeAll_snoc (src dst : List T) (ws : List (ℕ × ℕ)) (s d : ℕ) (hs : s < src.length) :
    writeAll src dst (ws ++ [(s, d)]) = (writeAll src dst ws).set d src[s] := by
  rw [writeAll_append]; simp [writeAll, writeOne_of_lt _ _ _ _ hs]

lemma copy_run_loop_spec (hclone : CloneFromValid inst) (len : Std.Usize) (src dst : Slice T)
    (hs : len.val ≤ src.length) (hd : len.val ≤ dst.length) :
    copy_run_loop inst len src dst 0#usize ⦃ d =>
      d.val = writeAll src.val dst.val (runWrites 0 0 len.val) ⦄ := by
  wp_loop copy_run_loop
    measure (fun st : Slice T × Std.Usize => len.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ len.val ∧
      st.1.val = writeAll src.val dst.val (runWrites 0 0 st.2.val))
  · have := slice_len_le_max src
    rintro ⟨d, i⟩ ⟨hl, hi, hv⟩
    dsimp only at hl hi hv
    unfold copy_run_loop.body
    by_cases hlt : i < len
    · have hlt' : i.val < len.val := hlt
      simp only [hlt, ↓reduceIte]
      wp_idx_mut d i as ⟨t, back⟩ ⟨rfl, rfl⟩
      wp_idx src i as t1 rfl
      wp_bind (clone_from_spec hclone _ _) as t2 rfl
      wp_add_one i as i1 hi1
      wp_ok
      refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
      rw [Slice.set_val_eq, hv, hi1, runWrites_succ, writeAll_snoc _ _ _ _ _ (by
        simp only [Slice.length] at hs; simp; omega)]
      simp
    · have hge : len.val ≤ i.val := Nat.le_of_not_lt hlt
      simp only [hlt, ↓reduceIte]
      wp_ok
      rw [hv, show i.val = len.val by omega]
  · exact ⟨rfl, Nat.zero_le _, rfl⟩

lemma copy_run_spec (hclone : CloneFromValid inst) (src dst : Slice T) (so do_ len : Std.Usize)
    (hs : so.val + len.val ≤ src.length) (hd : do_.val + len.val ≤ dst.length) :
    copy_run inst src dst so do_ len ⦃ d =>
      d.val = writeAll src.val dst.val (runWrites so.val do_.val len.val) ⦄ := by
  unfold copy_run
  have hsm := slice_len_le_max src
  have hdm := slice_len_le_max dst
  simp only [Slice.length] at hs hd hsm hdm
  wp_bind (Usize.add_spec (x := so) (y := len) (by omega)) as i hi
  wp_bind (core.slice.index.SliceIndexRangeUsizeSlice.index.step_spec _ src
    (by simp; omega) (by simp; omega)) as src1 ⟨hsrc1, hsrc1l⟩
  wp_bind (Usize.add_spec (x := do_) (y := len) (by omega)) as i1 hi1
  wp_bind (core.slice.index.SliceIndexRangeUsizeSlice.index_mut.step_spec _ dst
    (by simp; omega) (by simp; omega)) as ⟨dst1, back⟩ ⟨hdst1, hdst1l, hback⟩
  simp only at hsrc1 hsrc1l hdst1 hdst1l hback
  wp_bind (copy_run_loop_spec hclone len src1 dst1 (by rw [hsrc1l]; omega)
    (by rw [hdst1l]; omega)) as d2 hd2
  wp_ok
  rw [hback, Slice.setSlice!_val, hd2, hsrc1, hdst1, show i.val = so.val + len.val by simpa using hi,
    show i1.val = do_.val + len.val by simpa using hi1,
    writeAll_src_slice _ _ _ _ (by simpa using hs) _ (by simp [runWrites]),
    setSlice_writeAll _ _ _ _ (by simp [List.slice_length]; omega) _
      (by simp [runWrites, List.slice_length]; omega),
    setSlice_slice _ _ _ (by simpa using hd)]
  simp [runWrites, Function.comp_def]

end Run

/-! ## Leaf rectangles -/

section Leaf

variable {T : Type} {inst : core.clone.Clone T}

/-- The writes of a rectangle of cells `(r, c)` of a `Strided2d` copy: `dst[db + r * drs + c] =
src[sb + r + c * scs]`, in the order of `cells`. -/
def tileWrites (sb db scs drs : ℕ) (cells : List (ℕ × ℕ)) : List (ℕ × ℕ) :=
  cells.map fun p => strided2dOffsets sb db scs drs p.1 p.2

lemma writeAll_snoc' (src dst : List T) (ws : List (ℕ × ℕ)) (s d : ℕ) (v : T)
    (hs : src[s]? = some v) :
    writeAll src dst (ws ++ [(s, d)]) = (writeAll src dst ws).set d v := by
  rw [writeAll_append]; simp [writeAll, writeOne, hs]

/-- **One step of `copy_leaf`'s cell loop.** On a row that holds the writes of its first `k`
cells, step `k` copies cell `k` from source offset `ss + k * scs` and moves to `k + 1`; at
`k = dc` the loop ends with the row unchanged. Cells are written in increasing `k`. -/
lemma copy_leaf_cell_step (hclone : CloneFromValid inst) (src : Slice T) (scs dc ss : Std.Usize)
    (row0 row : Slice T) (k : Std.Usize) (hdc : dc.val ≤ row0.length)
    (hsrc : ∀ j < dc.val, ss.val + j * scs.val < src.length) (hl : row.length = row0.length)
    (hk : k.val ≤ dc.val)
    (hv : row.val = writeAll src.val row0.val
      ((List.range k.val).map fun j => (ss.val + j * scs.val, j))) :
    copy_leaf_loop0_loop0.body inst src scs dc ss row k ⦃ cf => match cf with
      | .cont (row', k') => k.val < dc.val ∧ k'.val = k.val + 1 ∧ row'.length = row0.length ∧
          row'.val = writeAll src.val row0.val
            ((List.range k'.val).map fun j => (ss.val + j * scs.val, j))
      | .done row' => k.val = dc.val ∧ row' = row ⦄ := by
  unfold copy_leaf_loop0_loop0.body
  by_cases hlt : k < dc
  · have hlt' : k.val < dc.val := hlt
    have hs := hsrc k.val hlt'
    have hsm := slice_len_le_max src
    have := slice_len_le_max row0
    simp only [hlt, ↓reduceIte]
    wp_idx_mut row k as ⟨t, back⟩ ⟨rfl, rfl⟩
    wp_bind (Usize.mul_spec (x := k) (y := scs) (by omega)) as i hi
    wp_bind (Usize.add_spec (x := ss) (y := i) (by rw [hi]; omega)) as i1 hi1
    have hi1' : i1.val = ss.val + k.val * scs.val := by rw [hi1, hi]
    have hi1lt : i1.val < src.val.length := by rw [hi1']; simp only [Slice.length] at hs; exact hs
    wp_idx src i1 as t1 rfl
    wp_bind (clone_from_spec hclone _ _) as t2 rfl
    wp_add_one k as k1 hk1
    wp_ok
    refine ⟨hlt', hk1, by simp [hl], ?_⟩
    rw [Slice.set_val_eq, hv, hk1, List.range_succ, List.map_append, List.map_singleton,
      writeAll_snoc' _ _ _ _ _ (src.val[i1.val]'hi1lt)
        (by rw [← hi1']; exact List.getElem?_eq_getElem hi1lt)]
  · simp only [hlt, ↓reduceIte]
    wp_ok
    exact ⟨by have := Nat.le_of_not_lt hlt; omega, rfl⟩

lemma copy_leaf_row_spec (hclone : CloneFromValid inst) (src : Slice T) (scs dc ss : Std.Usize)
    (row : Slice T) (hdc : dc.val ≤ row.length)
    (hsrc : ∀ k < dc.val, ss.val + k * scs.val < src.length) :
    copy_leaf_loop0_loop0 inst src scs dc row ss 0#usize ⦃ d =>
      d.val = writeAll src.val row.val
        ((List.range dc.val).map fun k => (ss.val + k * scs.val, k)) ⦄ := by
  wp_loop copy_leaf_loop0_loop0
    measure (fun st : Slice T × Std.Usize => dc.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = row.length ∧ st.2.val ≤ dc.val ∧
      st.1.val = writeAll src.val row.val
        ((List.range st.2.val).map fun k => (ss.val + k * scs.val, k)))
  · rintro ⟨d, k⟩ ⟨hl, hk, hv⟩
    dsimp only at hl hk hv ⊢
    apply WP.spec_mono (copy_leaf_cell_step hclone src scs dc ss row d k hdc hsrc hl hk hv)
    rintro (⟨d', k'⟩ | d') h <;> dsimp only at h ⊢
    · obtain ⟨hlt, hk', hl', hv'⟩ := h
      exact ⟨⟨hl', by omega, hv'⟩, by omega⟩
    · obtain ⟨hk', rfl⟩ := h
      rw [hv, hk']
  · exact ⟨rfl, Nat.zero_le _, rfl⟩

lemma tileWrites_append (sb db scs drs : ℕ) (a b : List (ℕ × ℕ)) :
    tileWrites sb db scs drs (a ++ b) = tileWrites sb db scs drs a ++ tileWrites sb db scs drs b :=
  List.map_append ..

lemma rectCoords_one_map (sb db scs drs r c0 dc : ℕ) :
    tileWrites sb db scs drs (rectCoords r 1 c0 dc) =
      (List.range dc).map fun k => ((sb + r + c0 * scs) + k * scs, (db + r * drs + c0) + k) := by
  simp only [tileWrites, rectCoords, List.range_one, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, Nat.add_zero, List.map_map]
  congr 1
  funext j
  simp only [Function.comp_apply, strided2dOffsets, Nat.add_mul]
  ext <;> simp only <;> omega

/-- **One step of `copy_leaf`'s row loop.** On a destination that holds the writes of rows
`r0 ..< r` of the leaf, step `r` copies the cells of row `r` (at their `strided2dOffsets`) and moves
to `r + 1`; at `r = r0 + dr` the loop ends with the destination unchanged. Rows are written in
increasing `r`. -/
lemma copy_leaf_row_step (hclone : CloneFromValid inst) (src dst d : Slice T)
    (sb db scs drs r0 dr c0 dc r : Std.Usize) (hdc : 0 < dc.val)
    (hin : ∀ i < dr.val, ∀ j < dc.val,
      sb.val + (r0.val + i) + (c0.val + j) * scs.val < src.length ∧
        db.val + (r0.val + i) * drs.val + (c0.val + j) < dst.length)
    (hl : d.length = dst.length) (hr0 : r0.val ≤ r.val) (hr1 : r.val ≤ r0.val + dr.val)
    (hv : d.val = writeAll src.val dst.val
      (tileWrites sb.val db.val scs.val drs.val (rectCoords r0.val (r.val - r0.val) c0.val dc.val))) :
    copy_leaf_loop0.body inst src sb db scs drs r0 dr c0 dc d r ⦃ cf => match cf with
      | .cont (d', r') => r.val < r0.val + dr.val ∧ r'.val = r.val + 1 ∧ d'.length = dst.length ∧
          d'.val = writeAll src.val dst.val
            (tileWrites sb.val db.val scs.val drs.val
              (rectCoords r0.val (r'.val - r0.val) c0.val dc.val))
      | .done d' => r.val = r0.val + dr.val ∧ d' = d ⦄ := by
  have hsm := slice_len_le_max src
  have hdm := slice_len_le_max dst
  have hend : r0.val + dr.val ≤ Usize.max := by
    rcases Nat.eq_zero_or_pos dr.val with h0 | hpos
    · rw [h0]; exact usize_val_le_max r0
    · have := (hin (dr.val - 1) (by omega) 0 hdc).1; omega
  unfold copy_leaf_loop0.body
  wp_bind (Usize.add_spec (x := r0) (y := dr) hend) as e he
  by_cases hlt : r < e
  · have hlt' : r.val < r0.val + dr.val := by rw [← he]; exact hlt
    simp only [hlt, ↓reduceIte]
    obtain ⟨rd, hrd⟩ : ∃ rd, r.val = r0.val + rd := ⟨r.val - r0.val, by omega⟩
    have hrow : ∀ j < dc.val, sb.val + r.val + c0.val * scs.val + j * scs.val < src.length ∧
        db.val + r.val * drs.val + c0.val + j < dst.length := fun j hj => by
      have h := hin rd (by omega) j hj
      rw [← hrd, Nat.add_mul] at h
      omega
    have hfirst := hrow 0 hdc
    have hlast := hrow (dc.val - 1) (by omega)
    simp only [Nat.zero_mul, Nat.add_zero] at hfirst
    have hdl : dst.length = d.length := hl.symm
    wp_bind (Usize.mul_spec (x := r) (y := drs) (by omega)) as i1 hi1
    wp_bind (Usize.add_spec (x := db) (y := i1) (by rw [hi1]; omega)) as i2 hi2
    wp_bind (Usize.add_spec (x := i2) (y := c0) (by rw [hi2, hi1]; omega)) as ds hds
    have hdsv : ds.val = db.val + r.val * drs.val + c0.val := by rw [hds, hi2, hi1]
    wp_bind (Usize.add_spec (x := ds) (y := dc) (by rw [hdsv]; omega)) as i3 hi3
    have hi3v : i3.val = ds.val + dc.val := hi3
    wp_bind (core.slice.index.SliceIndexRangeUsizeSlice.index_mut.step_spec _ d
      (by simp; omega) (by simp only [hi3v, hdsv]; rw [← hdl]; omega))
      as ⟨row, back⟩ ⟨hrowv, hrowl, hback⟩
    simp only at hrowv hrowl hback
    wp_bind (Usize.add_spec (x := sb) (y := r) (by omega)) as i4 hi4
    wp_bind (Usize.mul_spec (x := c0) (y := scs) (by omega)) as i5 hi5
    wp_bind (Usize.add_spec (x := i4) (y := i5) (by rw [hi4, hi5]; omega)) as ss hss
    have hssv : ss.val = sb.val + r.val + c0.val * scs.val := by rw [hss, hi4, hi5]
    wp_bind (copy_leaf_row_spec hclone src scs dc ss row (by rw [hrowl, hi3v]; omega)
      (fun k hk => by rw [hssv]; exact (hrow k hk).1)) as row' hrow'
    wp_add_one r as r1 hr1'
    wp_ok
    have hlen : row.val.length = dc.val := by
      have := hrowl; simp only [Slice.length] at this; rw [this, hi3v]; omega
    have hdlen : d.val.length = dst.val.length := hl
    have hl2 : db.val + r.val * drs.val + c0.val + (dc.val - 1) < dst.val.length := hlast.2
    refine ⟨hlt', hr1', by simp [hback, hl], ?_⟩
    rw [hback, Slice.setSlice!_val, hrow', setSlice_writeAll _ _ _ _
        (by rw [hlen, hdsv]; omega) _ (by simp [hlen]),
      hrowv, hi3v, setSlice_slice _ _ _ (by rw [hdsv]; omega),
      hv, hr1', show r.val + 1 - r0.val = (r.val - r0.val) + 1 by omega, rectCoords_row_split,
      tileWrites_append, writeAll_append, show r0.val + (r.val - r0.val) = r.val by omega,
      rectCoords_one_map, List.map_map]
    congr 2
    funext k
    simp only [Function.comp_apply, hssv, hdsv]
  · simp only [hlt, ↓reduceIte]
    wp_ok
    have : ¬ r.val < r0.val + dr.val := fun h => hlt (by rw [← he] at h; exact h)
    exact ⟨by omega, rfl⟩

/-- `copy_leaf` copies the cells of `[r0, r0 + dr) x [c0, c0 + dc)` row by row. -/
lemma copy_leaf_spec (hclone : CloneFromValid inst) (src dst : Slice T)
    (sb db scs drs r0 dr c0 dc : Std.Usize) (hdc : 0 < dc.val)
    (hin : ∀ i < dr.val, ∀ j < dc.val,
      sb.val + (r0.val + i) + (c0.val + j) * scs.val < src.length ∧
        db.val + (r0.val + i) * drs.val + (c0.val + j) < dst.length) :
    copy_leaf inst src dst sb db scs drs r0 dr c0 dc ⦃ d =>
      d.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val (rectCoords r0.val dr.val c0.val dc.val)) ⦄ := by
  unfold copy_leaf
  wp_loop copy_leaf_loop0
    measure (fun st : Slice T × Std.Usize => r0.val + dr.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ r0.val ≤ st.2.val ∧
      st.2.val ≤ r0.val + dr.val ∧
      st.1.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val
          (rectCoords r0.val (st.2.val - r0.val) c0.val dc.val)))
  · rintro ⟨d, r⟩ ⟨hl, hr0, hr1, hv⟩
    dsimp only at hl hr0 hr1 hv ⊢
    apply WP.spec_mono (copy_leaf_row_step hclone src dst d sb db scs drs r0 dr c0 dc r hdc hin hl
      hr0 hr1 hv)
    rintro (⟨d', r'⟩ | d') h <;> dsimp only at h ⊢
    · obtain ⟨hlt, hr', hl', hv'⟩ := h
      exact ⟨⟨hl', by omega, by omega, hv'⟩, by omega⟩
    · obtain ⟨hr', rfl⟩ := h
      rw [hv, show r.val - r0.val = dr.val by omega]
  · exact ⟨rfl, le_refl _, Nat.le_add_right _ _, by simp [tileWrites, rectCoords]⟩

end Leaf

/-! ## The cache-oblivious traversal on an explicit stack -/

section Stack

/-- Halvings of a side longer than `16`, taking the longer half each time, until it is at most
`16`: the splits that one side of a rectangle adds to the traversal's nesting. -/
def halvings (x : ℕ) : ℕ := if x ≤ 16 then 0 else halvings (x - x / 2) + 1
termination_by x
decreasing_by omega

lemma halvings_of_le {x : ℕ} (h : x ≤ 16) : halvings x = 0 := by rw [halvings]; simp [h]

lemma halvings_of_gt {x : ℕ} (h : 16 < x) : halvings x = halvings (x - x / 2) + 1 := by
  rw [halvings]; simp [show ¬ x ≤ 16 by omega]

lemma halvings_mono (y : ℕ) : ∀ x ≤ y, halvings x ≤ halvings y := by
  induction y using Nat.strong_induction_on with
  | _ y ih =>
    intro x hxy
    by_cases hx : x ≤ 16
    · rw [halvings_of_le hx]; exact Nat.zero_le _
    · rw [halvings_of_gt (show 16 < x by omega), halvings_of_gt (show 16 < y by omega)]
      exact Nat.succ_le_succ (ih _ (by omega) _ (by omega))

lemma halvings_le_of_le : ∀ (k x : ℕ), x ≤ 16 * 2 ^ k → halvings x ≤ k
  | 0, x, h => by rw [halvings_of_le (by simpa using h)]
  | k + 1, x, h => by
    by_cases hx : x ≤ 16
    · rw [halvings_of_le hx]; omega
    · rw [halvings_of_gt (by omega)]
      have := halvings_le_of_le k (x - x / 2) (by rw [pow_succ] at h; omega)
      omega

lemma lt_of_halvings : ∀ (a x : ℕ), halvings x = a + 1 → 16 * 2 ^ a < x
  | 0, x, h => by
    by_cases hx : x ≤ 16
    · rw [halvings_of_le hx] at h; omega
    · simp only [pow_zero, Nat.mul_one]; omega
  | a + 1, x, h => by
    by_cases hx : x ≤ 16
    · rw [halvings_of_le hx] at h; omega
    · rw [halvings_of_gt (by omega)] at h
      have := lt_of_halvings a (x - x / 2) (by omega)
      rw [pow_succ]; omega

/-- A rectangle of at most `2^64 - 1` cells nests at most `60` splits deep. -/
lemma halvings_add_le (r c : ℕ) (h : r * c ≤ 2 ^ 64 - 1) (hr : 1 ≤ r) (hc : 1 ≤ c) :
    halvings r + halvings c ≤ 60 := by
  have hr' : r ≤ 2 ^ 64 - 1 := le_trans (Nat.le_mul_of_pos_right r hc) h
  have hc' : c ≤ 2 ^ 64 - 1 := le_trans (Nat.le_mul_of_pos_left c hr) h
  have h60 : ∀ x ≤ 2 ^ 64 - 1, halvings x ≤ 60 := fun x hx =>
    halvings_le_of_le 60 x (le_trans hx (by norm_num))
  rcases hra : halvings r with _ | a
  · simpa using h60 c hc'
  rcases hcb : halvings c with _ | b
  · simpa [hra] using h60 r hr'
  have h1 := lt_of_halvings a r hra
  have h2 := lt_of_halvings b c hcb
  have hlt : (16 * 2 ^ a) * (16 * 2 ^ b) < 2 ^ 64 := by
    have := Nat.mul_lt_mul'' h1 h2; omega
  have hab : a + b < 56 := by
    by_contra hge
    have : 2 ^ 64 ≤ (16 * 2 ^ a) * (16 * 2 ^ b) := by
      rw [show (16 * 2 ^ a) * (16 * 2 ^ b) = 2 ^ (a + b + 8) by ring]
      exact Nat.pow_le_pow_right (by norm_num) (by omega)
    omega
  omega

/-- A pending rectangle `(r0, dr, c0, dc)` of the traversal. -/
abbrev Rect := ℕ × ℕ × ℕ × ℕ

/-- Splits below a rectangle. -/
def depth (q : Rect) : ℕ := halvings q.2.1 + halvings q.2.2.2

/-- The cells of a rectangle in the order of `copy_2d_oblivious_with`. -/
def ovCells (q : Rect) : List (ℕ × ℕ) := obliviousVisit q.1 q.2.1 q.2.2.1 q.2.2.2

/-- The cells that the pending rectangles `P` (bottom first) still cover, in visiting order. -/
def pendingCells (P : List Rect) : List (ℕ × ℕ) := P.reverse.flatMap ovCells

lemma pendingCells_snoc (P : List Rect) (q : Rect) :
    pendingCells (P ++ [q]) = ovCells q ++ pendingCells P := by
  simp [pendingCells]

/-- The rectangle stored in words `4 * i .. 4 * i + 3` of the stack. -/
def rectAt (st : List ℕ) (i : ℕ) : Rect := (st[4 * i]!, st[4 * i + 1]!, st[4 * i + 2]!, st[4 * i + 3]!)

/-- The `top` rectangles of the stack, bottom first. -/
def pending (st : List ℕ) (top : ℕ) : List Rect := (List.range top).map (rectAt st)

@[simp] lemma length_pending (st : List ℕ) (top : ℕ) : (pending st top).length = top := by
  simp [pending]

lemma pending_succ (st : List ℕ) (top : ℕ) :
    pending st (top + 1) = pending st top ++ [rectAt st top] := by
  simp [pending, List.range_succ]

/-- The stack after pushing `(a, b, c, d)` at slot `top`. -/
def push4 (st : List ℕ) (top a b c d : ℕ) : List ℕ :=
  (((st.set (4 * top) a).set (4 * top + 1) b).set (4 * top + 2) c).set (4 * top + 3) d

lemma push4_get (st : List ℕ) (top a b c d : ℕ) (h : 4 * top + 3 < st.length) (j : ℕ) :
    (push4 st top a b c d)[j]! =
      if j = 4 * top then a else if j = 4 * top + 1 then b else if j = 4 * top + 2 then c
      else if j = 4 * top + 3 then d else st[j]! := by
  simp only [push4]
  rw [getElem!_set_eq _ (4 * top + 3) _ _ (by simp; omega),
    getElem!_set_eq _ (4 * top + 2) _ _ (by simp; omega),
    getElem!_set_eq _ (4 * top + 1) _ _ (by simp; omega),
    getElem!_set_eq _ (4 * top) _ _ (by omega)]
  split_ifs <;> first | rfl | omega

@[simp] lemma length_push4 (st : List ℕ) (top a b c d : ℕ) :
    (push4 st top a b c d).length = st.length := by simp [push4]

lemma rectAt_push4_lt (st : List ℕ) (top a b c d i : ℕ) (h : 4 * top + 3 < st.length)
    (hi : i < top) : rectAt (push4 st top a b c d) i = rectAt st i := by
  simp only [rectAt, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rw [push4_get _ _ _ _ _ _ h] <;> split_ifs <;> first | rfl | omega

lemma rectAt_push4_top (st : List ℕ) (top a b c d : ℕ) (h : 4 * top + 3 < st.length) :
    rectAt (push4 st top a b c d) top = (a, b, c, d) := by
  simp only [rectAt, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rw [push4_get _ _ _ _ _ _ h] <;> split_ifs <;> first | rfl | omega

lemma pending_push (st : List ℕ) (top a b c d : ℕ) (h : 4 * top + 3 < st.length) :
    pending (push4 st top a b c d) (top + 1) = pending st top ++ [(a, b, c, d)] := by
  rw [pending_succ, rectAt_push4_top _ _ _ _ _ _ h]
  congr 1
  exact List.map_congr_left fun i hi => rectAt_push4_lt _ _ _ _ _ _ _ h (List.mem_range.mp hi)

/-- A nonempty rectangle inside `rows x cols`. -/
def rectOk (rows cols : ℕ) (q : Rect) : Prop :=
  1 ≤ q.2.1 ∧ 1 ≤ q.2.2.2 ∧ q.1 + q.2.1 ≤ rows ∧ q.2.2.1 + q.2.2.2 ≤ cols

/-- The invariant of the pending stack: at most 60 rectangles, each with room for its splits,
all inside `rows x cols`. -/
def StackOk (rows cols : ℕ) (P : List Rect) : Prop :=
  P.length ≤ 60 ∧ (∀ i (h : i < P.length), i + depth P[i] ≤ 60) ∧ ∀ q ∈ P, rectOk rows cols q

lemma stackOk_snoc {rows cols : ℕ} {P : List Rect} {q : Rect} (hP : StackOk rows cols P)
    (hlen : P.length < 60) (hq : P.length + depth q ≤ 60) (hok : rectOk rows cols q) :
    StackOk rows cols (P ++ [q]) := by
  refine ⟨by simp; omega, fun i hi => ?_, fun x hx => ?_⟩
  · rcases Nat.lt_or_ge i P.length with h | h
    · rw [List.getElem_append_left h]; exact hP.2.1 i h
    · simp only [List.length_append, List.length_singleton] at hi
      obtain rfl : i = P.length := by omega
      simpa using hq
  · rcases List.mem_append.mp hx with h | h
    · exact hP.2.2 x h
    · rw [List.mem_singleton.mp h]; exact hok

lemma stackOk_init {rows cols : ℕ} {P : List Rect} {q : Rect} (h : StackOk rows cols (P ++ [q])) :
    StackOk rows cols P ∧ P.length + depth q ≤ 60 ∧ rectOk rows cols q := by
  obtain ⟨hl, hd, hok⟩ := h
  refine ⟨⟨by simp at hl; omega, fun i hi => ?_, fun x hx => hok x (by simp [hx])⟩, ?_,
    hok q (by simp)⟩
  · have := hd i (by simp; omega); rwa [List.getElem_append_left hi] at this
  · simpa using hd P.length (by simp)

lemma ovCells_leaf {q : Rect} (h : q.2.1 ≤ 16 ∧ q.2.2.2 ≤ 16) :
    ovCells q = rectCoords q.1 q.2.1 q.2.2.1 q.2.2.2 := by
  rw [ovCells, obliviousVisit]; simp [h]

/-- With at most 16 columns every halving of `obliviousVisit` splits rows, so it visits the
rectangle in row-major order. -/
lemma obliviousVisit_narrow (r0 dr c0 dc : ℕ) (h : dc ≤ 16) :
    obliviousVisit r0 dr c0 dc = rectCoords r0 dr c0 dc := by
  induction dr using Nat.strong_induction_on generalizing r0 with
  | _ dr ih =>
    rw [obliviousVisit]
    by_cases hl : dr ≤ 16
    · simp [hl, h]
    · rw [if_neg (by omega), if_pos (by omega)]
      simp only
      rw [ih (dr / 2) (by omega) r0, ih (dr - dr / 2) (by omega) (r0 + dr / 2),
        ← rectCoords_row_split]
      congr 1; omega

lemma ovCells_split_rows (r0 dr c0 dc : ℕ) (h : ¬ (dr ≤ 16 ∧ dc ≤ 16)) (hge : dc ≤ dr) :
    ovCells (r0, dr, c0, dc) = ovCells (r0, dr / 2, c0, dc) ++ ovCells (r0 + dr / 2, dr - dr / 2, c0, dc) := by
  simp only [ovCells]; rw [obliviousVisit]; simp [h, hge]

lemma ovCells_split_cols (r0 dr c0 dc : ℕ) (h : ¬ (dr ≤ 16 ∧ dc ≤ 16)) (hlt : dr < dc) :
    ovCells (r0, dr, c0, dc) = ovCells (r0, dr, c0, dc / 2) ++ ovCells (r0, dr, c0 + dc / 2, dc - dc / 2) := by
  simp only [ovCells]; rw [obliviousVisit]; simp [h, show ¬ dc ≤ dr by omega]

lemma oblivious_leaf_val : OBLIVIOUS_LEAF.val = 16 := by unfold OBLIVIOUS_LEAF; rfl

lemma depth_split_rows (r0 dr c0 dc : ℕ) (h : 16 < dr) :
    depth (r0 + dr / 2, dr - dr / 2, c0, dc) + 1 = depth (r0, dr, c0, dc) ∧
      depth (r0, dr / 2, c0, dc) + 1 ≤ depth (r0, dr, c0, dc) := by
  have h1 := halvings_of_gt h
  have h2 := halvings_mono (dr - dr / 2) (dr / 2) (by omega)
  simp only [depth]; omega

lemma depth_split_cols (r0 dr c0 dc : ℕ) (h : 16 < dc) :
    depth (r0, dr, c0 + dc / 2, dc - dc / 2) + 1 = depth (r0, dr, c0, dc) ∧
      depth (r0, dr, c0, dc / 2) + 1 ≤ depth (r0, dr, c0, dc) := by
  have h1 := halvings_of_gt h
  have h2 := halvings_mono (dc - dc / 2) (dc / 2) (by omega)
  simp only [depth]; omega

/-- The invariant of `next_oblivious_tile`'s split loop for the popped rectangle's cells: the
current rectangle `(r0, dr, c0, dc)` comes next, then the pending rectangles. -/
def TileInv (rows cols : ℕ) (P : List Rect) (r0 c0 : ℕ)
    (st : Slice Std.Usize × Std.Usize × Std.Usize × Std.Usize) : Prop :=
  StackOk rows cols (pending (vals st.1) st.2.1.val) ∧
    st.2.1.val + depth (r0, st.2.2.1.val, c0, st.2.2.2.val) ≤ 60 ∧
    rectOk rows cols (r0, st.2.2.1.val, c0, st.2.2.2.val) ∧
    pendingCells P = ovCells (r0, st.2.2.1.val, c0, st.2.2.2.val) ++
      pendingCells (pending (vals st.1) st.2.1.val)

lemma next_tile_loop_spec (rows cols : ℕ) (hrows : rows ≤ Usize.max) (hcols : cols ≤ Usize.max)
    (P : List Rect)
    (r0 c0 : Std.Usize) (stack : Slice Std.Usize) (top dr dc : Std.Usize)
    (hlen : 240 ≤ stack.length) (hinv : TileInv rows cols P r0.val c0.val (stack, top, dr, dc)) :
    next_oblivious_tile_loop stack top r0 dr c0 dc ⦃ res =>
      res.1.length = stack.length ∧ res.2.2.1.val ≤ 16 ∧ res.2.2.2.val ≤ 16 ∧
      StackOk rows cols (pending (vals res.1) res.2.1.val) ∧
      rectOk rows cols (r0.val, res.2.2.1.val, c0.val, res.2.2.2.val) ∧
      pendingCells P = rectCoords r0.val res.2.2.1.val c0.val res.2.2.2.val ++
        pendingCells (pending (vals res.1) res.2.1.val) ⦄ := by
  have hleafv := oblivious_leaf_val
  wp_loop next_oblivious_tile_loop
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize × Std.Usize =>
      st.2.2.1.val + st.2.2.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize × Std.Usize × Std.Usize =>
      st.1.length = stack.length ∧ TileInv rows cols P r0.val c0.val st)
  · rintro ⟨st, t, r, c⟩ ⟨hl, hok, hcur, hcurok, hcells⟩
    dsimp only at hl hok hcur hcurok hcells ⊢
    unfold next_oblivious_tile_loop.body
    by_cases hnl : 16 < r.val ∨ 16 < c.val
    · rw [if_pos (by simp [hleafv]; omega)]
      have hnleaf : ¬ (r.val ≤ 16 ∧ c.val ≤ 16) := by omega
      obtain ⟨hr1, hc1, hrr, hcc⟩ := hcurok
      dsimp only at hr1 hc1 hrr hcc
      have hd1 : 1 ≤ depth (r0.val, r.val, c0.val, c.val) := by
        rcases hnl with h | h
        · have := halvings_of_gt h; simp only [depth]; omega
        · have := halvings_of_gt h; simp only [depth]; omega
      have ht : 4 * t.val + 3 < st.length := by omega
      have htm : t.val < 60 := by omega
      have hsl := slice_len_le_max st
      simp only [Slice.length] at ht hsl
      by_cases hge : c.val ≤ r.val
      · have hr16 : 16 < r.val := by omega
        have hsplit := depth_split_rows r0.val r.val c0.val c.val hr16
        apply WP.spec_bind (Pₘ := fun x : Slice Std.Usize × Std.Usize × Std.Usize =>
          x.1.length = st.length ∧ x.2.1.val = r.val / 2 ∧ x.2.2 = c ∧
          vals x.1 = push4 (vals st) t.val (r0.val + r.val / 2) (r.val - r.val / 2) c0.val c.val)
        · rw [if_pos (show r ≥ c from hge)]
          wp_bind (Usize.div_spec r (y := 2#usize) (by simp)) as mid hmid
          try simp at hmid
          wp_bind (Usize.add_spec (x := r0) (y := mid) (by omega)) as i hi
          wp_bind (Usize.mul_spec (x := 4#usize) (y := t) (by simp; omega)) as i1 hi1
          try simp at hi1
          wp_bind (Slice.update_spec st i1 i (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s2 rfl
          wp_bind (Usize.sub_spec (x := r) (y := mid) (by omega)) as i2 ⟨hi2, -⟩
          wp_add_one i1 as i3 hi3
          wp_bind (Slice.update_spec (st.set i1 i) i3 i2 (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s3 rfl
          wp_bind (Usize.add_spec (x := i1) (y := 2#usize) (by simp; omega)) as i4 hi4
          try simp at hi4
          wp_bind (Slice.update_spec ((st.set i1 i).set i3 i2) i4 c0 (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s4 rfl
          wp_bind (Usize.add_spec (x := i1) (y := 3#usize) (by simp; omega)) as i5 hi5
          try simp at hi5
          wp_bind (Slice.update_spec (((st.set i1 i).set i3 i2).set i4 c0) i5 c (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s5 rfl
          wp_ok
          refine ⟨by simp, hmid, rfl, ?_⟩
          simp only [vals_set, push4, hi1, hi3, hi4, hi5, hi, hmid, hi2]
        · rintro ⟨s', dr', dc'⟩ ⟨hl', hdr', hdc', hv'⟩
          dsimp only at hl' hdr' hdc' hv' ⊢
          rw [hdc']
          wp_add_one t as t1 ht1
          wp_ok
          have hpend : pending (vals s') t1.val =
              pending (vals st) t.val ++ [(r0.val + r.val / 2, r.val - r.val / 2, c0.val, c.val)] := by
            rw [hv', ht1, pending_push _ _ _ _ _ _ (by rw [vals_length]; omega)]
          refine ⟨⟨by simp [hl', hl], ?_, ?_, ?_, ?_⟩, by rw [hdr']; omega⟩
          · dsimp only; rw [hpend]
            exact stackOk_snoc hok (by rw [length_pending]; exact htm)
              (by rw [length_pending]; have := hsplit.1; omega)
              ⟨by dsimp only; omega, hc1, by dsimp only; omega, hcc⟩
          · dsimp only; rw [ht1, hdr']; omega
          · exact ⟨by dsimp only; omega, hc1, by dsimp only; omega, hcc⟩
          · dsimp only; rw [hpend, pendingCells_snoc, hcells, hdr', ovCells_split_rows _ _ _ _ hnleaf hge,
              List.append_assoc]
      · have hc16 : 16 < c.val := by omega
        have hsplit := depth_split_cols r0.val r.val c0.val c.val hc16
        apply WP.spec_bind (Pₘ := fun x : Slice Std.Usize × Std.Usize × Std.Usize =>
          x.1.length = st.length ∧ x.2.1 = r ∧ x.2.2.val = c.val / 2 ∧
          vals x.1 = push4 (vals st) t.val r0.val r.val (c0.val + c.val / 2) (c.val - c.val / 2))
        · rw [if_neg (show ¬ (r ≥ c) from hge)]
          wp_bind (Usize.div_spec c (y := 2#usize) (by simp)) as mid hmid
          try simp at hmid
          wp_bind (Usize.mul_spec (x := 4#usize) (y := t) (by simp; omega)) as i hi
          try simp at hi
          wp_bind (Slice.update_spec st i r0 (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s2 rfl
          wp_add_one i as i1 hi1
          wp_bind (Slice.update_spec (st.set i r0) i1 r (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s3 rfl
          wp_bind (Usize.add_spec (x := c0) (y := mid) (by omega)) as i2 hi2
          wp_bind (Usize.add_spec (x := i) (y := 2#usize) (by simp; omega)) as i3 hi3
          try simp at hi3
          wp_bind (Slice.update_spec ((st.set i r0).set i1 r) i3 i2 (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s4 rfl
          wp_bind (Usize.sub_spec (x := c) (y := mid) (by omega)) as i4 ⟨hi4, -⟩
          wp_bind (Usize.add_spec (x := i) (y := 3#usize) (by simp; omega)) as i5 hi5
          try simp at hi5
          wp_bind (Slice.update_spec (((st.set i r0).set i1 r).set i3 i2) i5 i4 (by
            simp only [Slice.length, Slice.set_val_eq, List.length_set] at *; omega)) as s5 rfl
          wp_ok
          refine ⟨by simp, rfl, hmid, ?_⟩
          simp only [vals_set, push4, hi1, hi3, hi5, hi, hmid, hi2, hi4]
        · rintro ⟨s', dr', dc'⟩ ⟨hl', hdr', hdc', hv'⟩
          dsimp only at hl' hdr' hdc' hv' ⊢
          rw [hdr']
          wp_add_one t as t1 ht1
          wp_ok
          have hpend : pending (vals s') t1.val =
              pending (vals st) t.val ++ [(r0.val, r.val, c0.val + c.val / 2, c.val - c.val / 2)] := by
            rw [hv', ht1, pending_push _ _ _ _ _ _ (by rw [vals_length]; omega)]
          refine ⟨⟨by simp [hl', hl], ?_, ?_, ?_, ?_⟩, by rw [hdc']; omega⟩
          · dsimp only; rw [hpend]
            exact stackOk_snoc hok (by rw [length_pending]; exact htm)
              (by rw [length_pending]; have := hsplit.1; omega)
              ⟨hr1, by dsimp only; omega, hrr, by dsimp only; omega⟩
          · dsimp only; rw [ht1, hdc']; omega
          · exact ⟨hr1, by dsimp only; omega, hrr, by dsimp only; omega⟩
          · dsimp only; rw [hpend, pendingCells_snoc, hcells, hdc',
              ovCells_split_cols _ _ _ _ hnleaf (by omega), List.append_assoc]
    · have hleaf : r.val ≤ 16 ∧ c.val ≤ 16 := by omega
      rw [if_neg (by simp [hleafv]; omega)]
      wp_ok
      exact ⟨hl, hleaf.1, hleaf.2, hok, hcurok, by rw [hcells, ovCells_leaf hleaf]⟩
  · exact ⟨rfl, hinv⟩

/-- `next_oblivious_tile` pops the top rectangle and splits it down to the next leaf, pushing the
second halves: the pending cells are that leaf's cells followed by the new pending cells. -/
lemma next_oblivious_tile_spec (rows cols : ℕ) (hrows : rows ≤ Usize.max) (hcols : cols ≤ Usize.max)
    (stack : Slice Std.Usize) (top : Std.Usize) (hlen : 240 ≤ stack.length) (htop : 1 ≤ top.val)
    (hok : StackOk rows cols (pending (vals stack) top.val)) :
    next_oblivious_tile stack top ⦃ res =>
      res.2.length = stack.length ∧ res.1.2.2.1.val ≤ 16 ∧ res.1.2.2.2.2.val ≤ 16 ∧
      StackOk rows cols (pending (vals res.2) res.1.1.val) ∧
      rectOk rows cols (res.1.2.1.val, res.1.2.2.1.val, res.1.2.2.2.1.val, res.1.2.2.2.2.val) ∧
      pendingCells (pending (vals stack) top.val) =
        rectCoords res.1.2.1.val res.1.2.2.1.val res.1.2.2.2.1.val res.1.2.2.2.2.val ++
          pendingCells (pending (vals res.2) res.1.1.val) ⦄ := by
  have hP : pending (vals stack) top.val =
      pending (vals stack) (top.val - 1) ++ [rectAt (vals stack) (top.val - 1)] := by
    rw [← pending_succ, Nat.sub_add_cancel htop]
  obtain ⟨hQ, hx, hxok⟩ := stackOk_init (hP ▸ hok)
  rw [length_pending] at hx
  have htop60 : top.val ≤ 60 := by have := hok.1; rwa [length_pending] at this
  have h4 : 4 * (top.val - 1) + 3 < stack.length := by omega
  have hsl := slice_len_le_max stack
  have h4' : 4 * (top.val - 1) + 3 < stack.val.length := h4
  unfold next_oblivious_tile
  wp_bind (Usize.sub_spec (x := top) (y := 1#usize) (by simp; omega)) as t1 ⟨ht1, -⟩
  try simp at ht1
  wp_bind (Usize.mul_spec (x := 4#usize) (y := t1) (by simp; omega)) as i hi
  try simp at hi
  wp_bind (Slice.index_usize_spec stack i (by simp only [Slice.length]; omega)) as r0 hr0
  wp_add_one i as i1 hi1
  wp_bind (Slice.index_usize_spec stack i1 (by simp only [Slice.length]; omega)) as dr hdr
  wp_bind (Usize.add_spec (x := i) (y := 2#usize) (by simp; omega)) as i2 hi2
  try simp at hi2
  wp_bind (Slice.index_usize_spec stack i2 (by simp only [Slice.length]; omega)) as c0 hc0
  wp_bind (Usize.add_spec (x := i) (y := 3#usize) (by simp; omega)) as i3 hi3
  try simp at hi3
  wp_bind (Slice.index_usize_spec stack i3 (by simp only [Slice.length]; omega)) as dc hdc
  have hx' : rectAt (vals stack) (top.val - 1) = (r0.val, dr.val, c0.val, dc.val) := by
    simp only [rectAt]
    rw [show 4 * (top.val - 1) = i.val by omega, show i.val + 1 = i1.val by omega,
      show i.val + 2 = i2.val by omega, show i.val + 3 = i3.val by omega,
      vals_get stack i.val (by omega), vals_get stack i1.val (by omega),
      vals_get stack i2.val (by omega), vals_get stack i3.val (by omega), hr0, hdr, hc0, hdc]
  wp_bind (next_tile_loop_spec rows cols hrows hcols (pending (vals stack) top.val) _ _ stack t1 _ _ hlen
    ⟨by rw [ht1]; exact hQ, by rw [ht1, ← hx']; exact hx, by rw [← hx']; exact hxok,
      by rw [ht1, hP, pendingCells_snoc, hx']⟩) as ⟨st', top2, dr1, dc1⟩ hres
  wp_ok
  exact hres

/-- The stack that `copy_oblivious` starts its loop with on a wide tile: the one rectangle
`(0, rows, 0, cols)`, whose cells are `obliviousVisit 0 rows 0 cols`. -/
lemma oblivious_root (rows cols : ℕ) (st : List ℕ) (hrows : 1 ≤ rows) (hcols : 1 ≤ cols)
    (hprod : rows * cols ≤ Usize.max) (hlen : 4 ≤ st.length) :
    StackOk rows cols (pending (push4 st 0 0 rows 0 cols) 1) ∧
      pendingCells (pending (push4 st 0 0 rows 0 cols) 1) = obliviousVisit 0 rows 0 cols := by
  rw [show (1 : ℕ) = 0 + 1 from rfl, pending_push _ _ _ _ _ _ (by omega)]
  refine ⟨⟨by simp, fun i hi => ?_, fun q hq => ?_⟩, by simp [pendingCells, ovCells, pending]⟩
  · simp only [pending, List.range_zero, List.map_nil, List.nil_append, List.length_singleton] at hi ⊢
    obtain rfl : i = 0 := by omega
    simp only [List.getElem_singleton, depth, Nat.zero_add]
    exact halvings_add_le _ _ (le_trans hprod usize_max_le) hrows hcols
  · simp only [pending, List.range_zero, List.map_nil, List.nil_append, List.mem_singleton] at hq
    subst hq; exact ⟨hrows, hcols, by simp, by simp⟩

/-- **One step of `copy_oblivious`'s leaf loop.** On a destination that holds the writes of a
prefix `done` of `obliviousVisit 0 rows 0 cols` whose rest is the pending stack, a step pops the
next leaf with `next_oblivious_tile`, copies it with `copy_leaf`, and leaves the writes of a longer
prefix `done'`; with no rectangle pending the loop ends with the destination unchanged. Every
state the loop passes through holds the writes of a prefix of `obliviousVisit`. -/
lemma copy_oblivious_leaf_step {T : Type} {inst : core.clone.Clone T} (hclone : CloneFromValid inst)
    (src dst d : Slice T) (sb db scs drs rows cols : Std.Usize) (st : Slice Std.Usize)
    (t : Std.Usize) (done : List (ℕ × ℕ)) (hlen : 240 ≤ st.length)
    (hin : ∀ r < rows.val, ∀ c < cols.val,
      sb.val + r + c * scs.val < src.length ∧ db.val + r * drs.val + c < dst.length)
    (hl : d.length = dst.length) (hok : StackOk rows.val cols.val (pending (vals st) t.val))
    (hV : obliviousVisit 0 rows.val 0 cols.val = done ++ pendingCells (pending (vals st) t.val))
    (hv : d.val = writeAll src.val dst.val (tileWrites sb.val db.val scs.val drs.val done)) :
    copy_oblivious_loop.body inst src sb db scs drs d st t ⦃ cf => match cf with
      | .cont (d', st', t') => ∃ done', obliviousVisit 0 rows.val 0 cols.val =
            done' ++ pendingCells (pending (vals st') t'.val) ∧ done.length < done'.length ∧
          st'.length = st.length ∧ d'.length = dst.length ∧
          StackOk rows.val cols.val (pending (vals st') t'.val) ∧
          d'.val = writeAll src.val dst.val (tileWrites sb.val db.val scs.val drs.val done')
      | .done (d', st') => t.val = 0 ∧ d' = d ∧ st' = st ⦄ := by
  have hrmax := usize_val_le_max rows
  have hcmax := usize_val_le_max cols
  unfold copy_oblivious_loop.body
  by_cases ht : 0 < t.val
  · rw [if_pos (show t > 0#usize by simp; omega)]
    wp_bind (next_oblivious_tile_spec rows.val cols.val hrmax hcmax st t hlen ht hok)
      as ⟨⟨nt, r0, dr, c0, dc⟩, st1⟩ ⟨hl1, -, -, hok1, ⟨hdr1, hdc1, hrr, hcc⟩, hcells⟩
    dsimp only at hl1 hok1 hdr1 hdc1 hrr hcc hcells ⊢
    wp_bind (copy_leaf_spec hclone src d sb db scs drs r0 dr c0 dc (by omega)
      (fun i hi j hj => by
        have := hin (r0.val + i) (by omega) (c0.val + j) (by omega)
        simp only [Slice.length] at this hl ⊢
        exact ⟨this.1, by have := this.2; omega⟩)) as d1 hd1
    wp_ok
    refine ⟨done ++ rectCoords r0.val dr.val c0.val dc.val, by rw [hV, hcells, List.append_assoc],
      ?_, hl1, by simp [Slice.length, hd1] at hl ⊢; exact hl, hok1, ?_⟩
    · have : 0 < (rectCoords r0.val dr.val c0.val dc.val).length := by
        simp [rectCoords]; exact ⟨by omega, by omega⟩
      simp only [List.length_append]; omega
    · rw [hd1, hv, ← writeAll_append, tileWrites_append]
  · rw [if_neg (show ¬ (t > 0#usize) by simp; omega)]
    wp_ok
    exact ⟨by omega, rfl, rfl⟩

/-- `copy_oblivious` copies `rows x cols` cells in the order of `copy_2d_oblivious_with`. -/
lemma copy_oblivious_spec {T : Type} {inst : core.clone.Clone T} (hclone : CloneFromValid inst)
    (src dst : Slice T) (sb db scs drs rows cols : Std.Usize) (stack : Slice Std.Usize)
    (hrows : 1 ≤ rows.val) (hcols : 1 ≤ cols.val) (hprod : rows.val * cols.val ≤ Usize.max)
    (hlen : 240 ≤ stack.length)
    (hin : ∀ r < rows.val, ∀ c < cols.val,
      sb.val + r + c * scs.val < src.length ∧ db.val + r * drs.val + c < dst.length) :
    copy_oblivious inst src dst sb db scs drs rows cols stack ⦃ res =>
      res.1.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val (obliviousVisit 0 rows.val 0 cols.val)) ∧
      res.2.length = stack.length ⦄ := by
  unfold copy_oblivious
  have hlen' : 240 ≤ stack.val.length := hlen
  obtain ⟨hroot, hcells⟩ := oblivious_root rows.val cols.val (vals stack) hrows hcols hprod
    (by rw [vals_length]; omega)
  wp_bind (Slice.update_spec stack 0#usize 0#usize (by simp only [Slice.length]; simp; omega)) as s1 rfl
  wp_bind (Slice.update_spec (stack.set 0#usize 0#usize) 1#usize rows (by
    simp only [Slice.length, Slice.set_val_eq, List.length_set]; simp; omega)) as s2 rfl
  wp_bind (Slice.update_spec ((stack.set 0#usize 0#usize).set 1#usize rows) 2#usize 0#usize (by
    simp only [Slice.length, Slice.set_val_eq, List.length_set]; simp; omega)) as s3 rfl
  wp_bind (Slice.update_spec (((stack.set 0#usize 0#usize).set 1#usize rows).set 2#usize 0#usize)
    3#usize cols (by simp only [Slice.length, Slice.set_val_eq, List.length_set]; simp; omega))
    as s4 rfl
  have hv4 : vals ((((stack.set 0#usize 0#usize).set 1#usize rows).set 2#usize 0#usize).set
      3#usize cols) = push4 (vals stack) 0 0 rows.val 0 cols.val := by
    simp [vals_set, push4]
  generalize hs4 : (((stack.set 0#usize 0#usize).set 1#usize rows).set 2#usize 0#usize).set
    3#usize cols = s4 at hv4
  have hs4l : s4.length = stack.length := by rw [← hs4]; simp [Slice.length]
  wp_loop copy_oblivious_loop
    measure (fun st : Slice T × Slice Std.Usize × Std.Usize =>
      (pendingCells (pending (vals st.2.1) st.2.2.val)).length)
    inv (fun st : Slice T × Slice Std.Usize × Std.Usize =>
      st.2.1.length = stack.length ∧ st.1.length = dst.length ∧
      StackOk rows.val cols.val (pending (vals st.2.1) st.2.2.val) ∧
      ∃ done, obliviousVisit 0 rows.val 0 cols.val =
          done ++ pendingCells (pending (vals st.2.1) st.2.2.val) ∧
        st.1.val = writeAll src.val dst.val (tileWrites sb.val db.val scs.val drs.val done))
  · rintro ⟨d, st, t⟩ ⟨hl, hdl, hok, done, hV, hw⟩
    dsimp only at hl hdl hok hV hw ⊢
    apply WP.spec_mono (copy_oblivious_leaf_step hclone src dst d sb db scs drs rows cols st t done
      (by rw [hl]; exact hlen) hin hdl hok hV hw)
    rintro (⟨d', st', t'⟩ | ⟨d', st'⟩) h <;> dsimp only at h ⊢
    · obtain ⟨done', hV', hlt, hl', hdl', hok', hw'⟩ := h
      refine ⟨⟨by rw [hl', hl], hdl', hok', done', hV', hw'⟩, ?_⟩
      have h1 := congrArg List.length hV
      have h2 := congrArg List.length hV'
      simp only [List.length_append] at h1 h2
      omega
    · obtain ⟨ht, rfl, rfl⟩ := h
      refine ⟨?_, hl⟩
      rw [hw, hV, show t.val = 0 from ht]
      simp [pending, pendingCells]
  · refine ⟨hs4l, rfl, by rw [hv4]; exact hroot, [], ?_, rfl⟩
    rw [hv4, show (1#usize : Std.Usize).val = 1 from rfl, hcells]; rfl

/-- `copy_tile` copies `rows x cols` cells in the order of `copy_2d_oblivious_with`: a tile of at
most 16 columns as one leaf, without the stack, and a wider one with `copy_oblivious`. -/
lemma copy_tile_spec {T : Type} {inst : core.clone.Clone T} (hclone : CloneFromValid inst)
    (src dst : Slice T) (sb db scs drs rows cols : Std.Usize) (stack : Slice Std.Usize)
    (hrows : 1 ≤ rows.val) (hcols : 1 ≤ cols.val) (hprod : rows.val * cols.val ≤ Usize.max)
    (hstack : cols.val ≤ 16 ∨ 240 ≤ stack.length)
    (hin : ∀ r < rows.val, ∀ c < cols.val,
      sb.val + r + c * scs.val < src.length ∧ db.val + r * drs.val + c < dst.length) :
    copy_tile inst src dst sb db scs drs rows cols stack ⦃ res =>
      res.1.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val (obliviousVisit 0 rows.val 0 cols.val)) ∧
      res.2.length = stack.length ⦄ := by
  have hleafv := oblivious_leaf_val
  unfold copy_tile
  by_cases hleaf : cols.val ≤ 16
  · rw [if_pos (by simp [hleafv]; omega)]
    wp_bind (copy_leaf_spec hclone src dst sb db scs drs 0#usize rows 0#usize cols hcols
      (fun i hi j hj => by simpa using hin i hi j hj)) as d hd
    wp_ok
    refine ⟨?_, rfl⟩
    rw [hd, obliviousVisit_narrow 0 rows.val 0 cols.val hleaf]
    rfl
  · rw [if_neg (by simp [hleafv]; omega)]
    exact copy_oblivious_spec hclone src dst sb db scs drs rows cols stack hrows hcols hprod
      (by omega) hin

end Stack

end PencilSpec.Impl.Array.Transpose.LocalCopy
