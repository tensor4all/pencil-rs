import Aeneas
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.LocalCopy
import PencilSpec.Impl.Array.Transpose.RegionWalk
import PencilSpec.Algorithm.Array.TransposeDistributed

/-! Element copies of the distributed region copy (`copy_region` in `transpose_kernel.rs`), which
assigns `Copy` values instead of calling `Clone::clone_from`: a strided or contiguous run, a leaf
rectangle and the cache-oblivious 2D tile. Each result is the destination after an ordered list of
writes `dst[d] = src[s]` (`LocalCopy.writeAll`). -/
namespace PencilSpec.Impl.Array.Transpose.RegionCopy

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.RegionWalk.Oblivious
open PencilSpec.Impl.Array.Transpose.LocalCopy
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Impl.Array.Transpose.RegionWalk

variable {T : Type} {inst : core.marker.Copy T}

/-! ## Runs -/

/-- The writes of `assign_run`: lane `i` reads `so + i * ss` and writes `do_ + i * ds`. -/
def stridedWrites (so ss do_ ds len : ℕ) : List (ℕ × ℕ) :=
  (List.range len).map fun i => (so + i * ss, do_ + i * ds)

lemma stridedWrites_succ (so ss do_ ds n : ℕ) :
    stridedWrites so ss do_ ds (n + 1) = stridedWrites so ss do_ ds n ++ [(so + n * ss, do_ + n * ds)] := by
  simp [stridedWrites, List.range_succ]

lemma assign_strided_spec (src dst : Slice T) (so ss do_ ds len : Std.Usize)
    (hin : ∀ i < len.val, so.val + i * ss.val < src.length ∧ do_.val + i * ds.val < dst.length) :
    assign_strided inst src dst so ss do_ ds len ⦃ d =>
      d.val = writeAll src.val dst.val (stridedWrites so.val ss.val do_.val ds.val len.val) ⦄ := by
  unfold assign_strided
  have hsm := slice_len_le_max src
  have hdm := slice_len_le_max dst
  wp_loop assign_strided_loop
    measure (fun st : Slice T × Std.Usize => len.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ len.val ∧
      st.1.val = writeAll src.val dst.val (stridedWrites so.val ss.val do_.val ds.val st.2.val))
  · rintro ⟨d, i⟩ ⟨hl, hi, hv⟩
    dsimp only at hl hi hv
    unfold assign_strided_loop.body
    by_cases hlt : i < len
    · have hlt' : i.val < len.val := hlt
      obtain ⟨hs, hd⟩ := hin i.val hlt'
      simp only [hlt, ↓reduceIte]
      wp_bind (Usize.mul_spec (x := i) (y := ss) (by omega)) as i1 hi1
      wp_bind (Usize.add_spec (x := so) (y := i1) (by rw [hi1]; omega)) as i2 hi2
      have hi2v : i2.val = so.val + i.val * ss.val := by rw [hi2, hi1]
      wp_idx src i2 as t rfl
      wp_bind (Usize.mul_spec (x := i) (y := ds) (by omega)) as i3 hi3
      wp_bind (Usize.add_spec (x := do_) (y := i3) (by rw [hi3]; omega)) as i4 hi4
      have hi4v : i4.val = do_.val + i.val * ds.val := by rw [hi4, hi3]
      wp_upd d i4 _ as s rfl
      have := usize_val_le_max len
      wp_add_one i as i5 hi5
      wp_ok
      refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
      rw [Slice.set_val_eq, hv, hi5, stridedWrites_succ, ← hi2v, ← hi4v,
        writeAll_snoc _ _ _ _ _ (by simp only [Slice.length] at hs; omega)]
    · simp only [hlt, ↓reduceIte]
      wp_ok
      rw [hv, show i.val = len.val by have := Nat.le_of_not_lt hlt; omega]
  · exact ⟨rfl, Nat.zero_le _, rfl⟩

lemma assign_contiguous_spec (src dst : Slice T) (so do_ len : Std.Usize)
    (hs : so.val + len.val ≤ src.length) (hd : do_.val + len.val ≤ dst.length) :
    assign_contiguous inst src dst so do_ len ⦃ d =>
      d.val = writeAll src.val dst.val (runWrites so.val do_.val len.val) ⦄ := by
  unfold assign_contiguous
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
  have hloop : assign_contiguous_loop len src1 dst1 0#usize ⦃ d =>
      d.val = writeAll src1.val dst1.val (runWrites 0 0 len.val) ⦄ := by
    wp_loop assign_contiguous_loop
      measure (fun st : Slice T × Std.Usize => len.val - st.2.val)
      inv (fun st : Slice T × Std.Usize => st.1.length = dst1.length ∧ st.2.val ≤ len.val ∧
        st.1.val = writeAll src1.val dst1.val (runWrites 0 0 st.2.val))
    · rintro ⟨d, k⟩ ⟨hl, hk, hv⟩
      dsimp only at hl hk hv
      unfold assign_contiguous_loop.body
      by_cases hlt : k < len
      · have hlt' : k.val < len.val := hlt
        have hk1 : k.val < src1.length := by rw [hsrc1l]; omega
        have hk2 : k.val < d.length := by rw [hl, hdst1l]; omega
        have := usize_val_le_max len
        simp only [hlt, ↓reduceIte]
        wp_idx src1 k as t rfl
        wp_upd d k _ as s rfl
        wp_add_one k as k1 hk1'
        wp_ok
        refine ⟨⟨by simp [hl], by omega, ?_⟩, by omega⟩
        rw [Slice.set_val_eq, hv, hk1', runWrites_succ,
          writeAll_snoc _ _ _ _ _ (by simp only [Slice.length] at hk1; simpa using hk1)]
        simp
      · simp only [hlt, ↓reduceIte]
        wp_ok
        rw [hv, show k.val = len.val by have := Nat.le_of_not_lt hlt; omega]
    · exact ⟨rfl, Nat.zero_le _, rfl⟩
  wp_bind hloop as d2 hd2
  wp_ok
  rw [hback, Slice.setSlice!_val, hd2, hsrc1, hdst1, show i.val = so.val + len.val by simpa using hi,
    show i1.val = do_.val + len.val by simpa using hi1,
    writeAll_src_slice _ _ _ _ (by simpa using hs) _ (by simp [runWrites]),
    setSlice_writeAll _ _ _ _ (by simp [List.slice_length]; omega) _
      (by simp [runWrites, List.slice_length]; omega),
    setSlice_slice _ _ _ (by simpa using hd)]
  simp [runWrites, Function.comp_def]

lemma runWrites_add (so do_ a b : ℕ) :
    runWrites so do_ (a + b) = runWrites so do_ a ++ runWrites (so + a) (do_ + a) b := by
  simp only [runWrites, List.range_add, List.map_append, List.map_map]
  congr 1
  refine List.map_congr_left fun k _ => ?_
  simp only [Function.comp_apply]; ext <;> simp <;> omega

lemma dense_chunk_val : DENSE_CHUNK.val = 512 := by unfold DENSE_CHUNK; rfl

/-- `assign_chunks` copies `len` consecutive elements in pieces: one run of `runWrites`. -/
lemma assign_chunks_spec (src dst : Slice T) (so do_ len chunk : Std.Usize) (hc : 0 < chunk.val)
    (hs : so.val + len.val ≤ src.length) (hd : do_.val + len.val ≤ dst.length) :
    assign_chunks inst src dst so do_ len chunk ⦃ d =>
      d.val = writeAll src.val dst.val (runWrites so.val do_.val len.val) ⦄ := by
  unfold assign_chunks
  have hsm := slice_len_le_max src
  have hdm := slice_len_le_max dst
  wp_loop assign_chunks_loop
    measure (fun st : Slice T × Std.Usize => len.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ len.val ∧
      st.1.val = writeAll src.val dst.val (runWrites so.val do_.val st.2.val))
  · rintro ⟨d, k⟩ ⟨hl, hk, hv⟩
    dsimp only at hl hk hv
    unfold assign_chunks_loop.body
    by_cases hlt : k < len
    · have hlt' : k.val < len.val := hlt
      simp only [hlt, ↓reduceIte]
      wp_bind (Usize.sub_spec (x := len) (y := k) (by omega)) as rest ⟨hrest, -⟩
      wp_bind (ite_spec (rest < chunk) rest chunk) as step hstep
      have hstepv : step.val = min (len.val - k.val) chunk.val := by
        rw [hstep]; split <;> rename_i h <;> simp only [UScalar.lt_equiv] at h <;> omega
      wp_bind (Usize.add_spec (x := so) (y := k) (by omega)) as i hi
      wp_bind (Usize.add_spec (x := do_) (y := k) (by omega)) as i1 hi1
      wp_bind (assign_contiguous_spec src d i i1 step (by omega) (by rw [hl]; omega)) as d1 hd1
      wp_bind (Usize.add_spec (x := k) (y := step) (by omega)) as k1 hk1
      wp_ok
      refine ⟨⟨by simp only [Slice.length, hd1, length_writeAll] at hl ⊢; exact hl, by omega, ?_⟩,
        by omega⟩
      rw [hd1, hv, hk1, runWrites_add, writeAll_append, hi, hi1]
    · simp only [hlt, ↓reduceIte]
      wp_ok
      rw [hv, show k.val = len.val by have := Nat.le_of_not_lt hlt; omega]
  · exact ⟨rfl, Nat.zero_le _, by simp [runWrites]⟩

lemma runWrites_eq_strided (so do_ len : ℕ) :
    runWrites so do_ len = stridedWrites so 1 do_ 1 len := by
  simp [runWrites, stridedWrites]

/-- `assign_run` copies the lanes of `stridedWrites` in order, as one contiguous run when both
strides are one. -/
lemma assign_run_spec (src dst : Slice T) (so ss do_ ds len : Std.Usize) (hlen : 0 < len.val)
    (hin : ∀ i < len.val, so.val + i * ss.val < src.length ∧ do_.val + i * ds.val < dst.length) :
    assign_run inst src dst so ss do_ ds len ⦃ d =>
      d.val = writeAll src.val dst.val (stridedWrites so.val ss.val do_.val ds.val len.val) ⦄ := by
  unfold assign_run
  by_cases h1 : ss = 1#usize ∧ ds = 1#usize
  · obtain ⟨rfl, rfl⟩ := h1
    simp only [decide_true, Bool.and_self, ↓reduceIte]
    have := hin (len.val - 1) (by omega)
    simp only [show (1#usize : Std.Usize).val = 1 from rfl, Nat.mul_one] at this
    apply WP.spec_mono (assign_contiguous_spec src dst so do_ len (by omega) (by omega))
    intro d hd; rw [hd, runWrites_eq_strided]; rfl
  · rw [ite_eq_right_iff.mpr (fun h => absurd (by simpa using h) h1)]
    exact assign_strided_spec src dst so ss do_ ds len hin

/-! ## Leaf rectangles and the cache-oblivious tile -/

/-- **One step of `assign_leaf`'s cell loop.** On a row that holds the writes of its first `k`
cells, step `k` copies cell `k` from source offset `ss + k * scs` and moves to `k + 1`; at
`k = dc` the loop ends with the row unchanged. Cells are written in increasing `k`. -/
lemma assign_leaf_cell_step (src : Slice T) (scs dc ss : Std.Usize)
    (row0 row : Slice T) (k : Std.Usize) (hdc : dc.val ≤ row0.length)
    (hsrc : ∀ j < dc.val, ss.val + j * scs.val < src.length) (hl : row.length = row0.length)
    (hk : k.val ≤ dc.val)
    (hv : row.val = writeAll src.val row0.val
      ((List.range k.val).map fun j => (ss.val + j * scs.val, j))) :
    assign_leaf_loop0_loop0.body src scs dc ss row k ⦃ cf => match cf with
      | .cont (row', k') => k.val < dc.val ∧ k'.val = k.val + 1 ∧ row'.length = row0.length ∧
          row'.val = writeAll src.val row0.val
            ((List.range k'.val).map fun j => (ss.val + j * scs.val, j))
      | .done row' => k.val = dc.val ∧ row' = row ⦄ := by
  unfold assign_leaf_loop0_loop0.body
  by_cases hlt : k < dc
  · have hlt' : k.val < dc.val := hlt
    have hs := hsrc k.val hlt'
    have hsm := slice_len_le_max src
    have := slice_len_le_max row0
    simp only [hlt, ↓reduceIte]
    wp_bind (Usize.mul_spec (x := k) (y := scs) (by omega)) as i hi
    wp_bind (Usize.add_spec (x := ss) (y := i) (by rw [hi]; omega)) as i1 hi1
    have hi1' : i1.val = ss.val + k.val * scs.val := by rw [hi1, hi]
    have hi1lt : i1.val < src.val.length := by rw [hi1']; simp only [Slice.length] at hs; exact hs
    wp_idx src i1 as t1 rfl
    wp_upd row k _ as s rfl
    wp_add_one k as k1 hk1
    wp_ok
    refine ⟨hlt', hk1, by simp [hl], ?_⟩
    rw [Slice.set_val_eq, hv, hk1, List.range_succ, List.map_append, List.map_singleton,
      writeAll_snoc' _ _ _ _ _ (src.val[i1.val]'hi1lt)
        (by rw [← hi1']; exact List.getElem?_eq_getElem hi1lt)]
  · simp only [hlt, ↓reduceIte]
    wp_ok
    exact ⟨by have := Nat.le_of_not_lt hlt; omega, rfl⟩

lemma assign_leaf_row_spec (src : Slice T) (scs dc ss : Std.Usize)
    (row : Slice T) (hdc : dc.val ≤ row.length)
    (hsrc : ∀ k < dc.val, ss.val + k * scs.val < src.length) :
    assign_leaf_loop0_loop0 src scs dc row ss 0#usize ⦃ d =>
      d.val = writeAll src.val row.val
        ((List.range dc.val).map fun k => (ss.val + k * scs.val, k)) ⦄ := by
  wp_loop assign_leaf_loop0_loop0
    measure (fun st : Slice T × Std.Usize => dc.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = row.length ∧ st.2.val ≤ dc.val ∧
      st.1.val = writeAll src.val row.val
        ((List.range st.2.val).map fun k => (ss.val + k * scs.val, k)))
  · rintro ⟨d, k⟩ ⟨hl, hk, hv⟩
    dsimp only at hl hk hv ⊢
    apply WP.spec_mono (assign_leaf_cell_step src scs dc ss row d k hdc hsrc hl hk hv)
    rintro (⟨d', k'⟩ | d') h <;> dsimp only at h ⊢
    · obtain ⟨hlt, hk', hl', hv'⟩ := h
      exact ⟨⟨hl', by omega, hv'⟩, by omega⟩
    · obtain ⟨hk', rfl⟩ := h
      rw [hv, hk']
  · exact ⟨rfl, Nat.zero_le _, rfl⟩


/-- **One step of `assign_leaf`'s row loop.** On a destination that holds the writes of rows
`r0 ..< r` of the leaf, step `r` copies the cells of row `r` (at their `strided2dOffsets`) and moves
to `r + 1`; at `r = r0 + dr` the loop ends with the destination unchanged. Rows are written in
increasing `r`. -/
lemma assign_leaf_row_step (src dst d : Slice T)
    (sb db scs drs r0 dr c0 dc r : Std.Usize) (hdc : 0 < dc.val)
    (hin : ∀ i < dr.val, ∀ j < dc.val,
      sb.val + (r0.val + i) + (c0.val + j) * scs.val < src.length ∧
        db.val + (r0.val + i) * drs.val + (c0.val + j) < dst.length)
    (hl : d.length = dst.length) (hr0 : r0.val ≤ r.val) (hr1 : r.val ≤ r0.val + dr.val)
    (hv : d.val = writeAll src.val dst.val
      (tileWrites sb.val db.val scs.val drs.val (rectCoords r0.val (r.val - r0.val) c0.val dc.val))) :
    assign_leaf_loop0.body src sb db scs drs r0 dr c0 dc d r ⦃ cf => match cf with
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
  unfold assign_leaf_loop0.body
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
    wp_bind (assign_leaf_row_spec src scs dc ss row (by rw [hrowl, hi3v]; omega)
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

/-- `assign_leaf` copies the cells of `[r0, r0 + dr) x [c0, c0 + dc)` row by row. -/
lemma assign_leaf_spec (src dst : Slice T)
    (sb db scs drs r0 dr c0 dc : Std.Usize) (hdc : 0 < dc.val)
    (hin : ∀ i < dr.val, ∀ j < dc.val,
      sb.val + (r0.val + i) + (c0.val + j) * scs.val < src.length ∧
        db.val + (r0.val + i) * drs.val + (c0.val + j) < dst.length) :
    assign_leaf inst src dst sb db scs drs r0 dr c0 dc ⦃ d =>
      d.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val (rectCoords r0.val dr.val c0.val dc.val)) ⦄ := by
  unfold assign_leaf
  wp_loop assign_leaf_loop0
    measure (fun st : Slice T × Std.Usize => r0.val + dr.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ r0.val ≤ st.2.val ∧
      st.2.val ≤ r0.val + dr.val ∧
      st.1.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val
          (rectCoords r0.val (st.2.val - r0.val) c0.val dc.val)))
  · rintro ⟨d, r⟩ ⟨hl, hr0, hr1, hv⟩
    dsimp only at hl hr0 hr1 hv ⊢
    apply WP.spec_mono (assign_leaf_row_step src dst d sb db scs drs r0 dr c0 dc r hdc hin hl
      hr0 hr1 hv)
    rintro (⟨d', r'⟩ | d') h <;> dsimp only at h ⊢
    · obtain ⟨hlt, hr', hl', hv'⟩ := h
      exact ⟨⟨hl', by omega, by omega, hv'⟩, by omega⟩
    · obtain ⟨hr', rfl⟩ := h
      rw [hv, show r.val - r0.val = dr.val by omega]
  · exact ⟨rfl, le_refl _, Nat.le_add_right _ _, by simp [tileWrites, rectCoords]⟩


/-- **One step of `assign_oblivious`'s leaf loop.** On a destination that holds the writes of a
prefix `done` of `obliviousVisit 0 rows 0 cols` whose rest is the pending stack, a step pops the
next leaf with `next_oblivious_tile`, copies it with `assign_leaf`, and leaves the writes of a longer
prefix `done'`; with no rectangle pending the loop ends with the destination unchanged. Every
state the loop passes through holds the writes of a prefix of `obliviousVisit`. -/
lemma assign_oblivious_leaf_step
    (src dst d : Slice T) (sb db scs drs rows cols : Std.Usize) (st : Slice Std.Usize)
    (t : Std.Usize) (done : List (ℕ × ℕ)) (hlen : 240 ≤ st.length)
    (hin : ∀ r < rows.val, ∀ c < cols.val,
      sb.val + r + c * scs.val < src.length ∧ db.val + r * drs.val + c < dst.length)
    (hl : d.length = dst.length) (hok : StackOk rows.val cols.val (pending (vals st) t.val))
    (hV : obliviousVisit 0 rows.val 0 cols.val = done ++ pendingCells (pending (vals st) t.val))
    (hv : d.val = writeAll src.val dst.val (tileWrites sb.val db.val scs.val drs.val done)) :
    assign_oblivious_loop.body inst src sb db scs drs d st t ⦃ cf => match cf with
      | .cont (d', st', t') => ∃ done', obliviousVisit 0 rows.val 0 cols.val =
            done' ++ pendingCells (pending (vals st') t'.val) ∧ done.length < done'.length ∧
          st'.length = st.length ∧ d'.length = dst.length ∧
          StackOk rows.val cols.val (pending (vals st') t'.val) ∧
          d'.val = writeAll src.val dst.val (tileWrites sb.val db.val scs.val drs.val done')
      | .done (d', st') => t.val = 0 ∧ d' = d ∧ st' = st ⦄ := by
  have hrmax := usize_val_le_max rows
  have hcmax := usize_val_le_max cols
  unfold assign_oblivious_loop.body
  by_cases ht : 0 < t.val
  · rw [if_pos (show t > 0#usize by simp; omega)]
    wp_bind (next_oblivious_tile_spec rows.val cols.val hrmax hcmax st t hlen ht hok)
      as ⟨⟨nt, r0, dr, c0, dc⟩, st1⟩ ⟨hl1, -, -, hok1, ⟨hdr1, hdc1, hrr, hcc⟩, hcells⟩
    dsimp only at hl1 hok1 hdr1 hdc1 hrr hcc hcells ⊢
    wp_bind (assign_leaf_spec src d sb db scs drs r0 dr c0 dc (by omega)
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

/-- `assign_oblivious` copies `rows x cols` cells in the order of `copy_2d_oblivious_with`. -/
lemma assign_oblivious_spec
    (src dst : Slice T) (sb db scs drs rows cols : Std.Usize) (stack : Slice Std.Usize)
    (hrows : 1 ≤ rows.val) (hcols : 1 ≤ cols.val) (hprod : rows.val * cols.val ≤ Usize.max)
    (hlen : 240 ≤ stack.length)
    (hin : ∀ r < rows.val, ∀ c < cols.val,
      sb.val + r + c * scs.val < src.length ∧ db.val + r * drs.val + c < dst.length) :
    assign_oblivious inst src dst sb db scs drs rows cols stack ⦃ res =>
      res.1.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val (obliviousVisit 0 rows.val 0 cols.val)) ∧
      res.2.length = stack.length ⦄ := by
  unfold assign_oblivious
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
  wp_loop assign_oblivious_loop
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
    apply WP.spec_mono (assign_oblivious_leaf_step src dst d sb db scs drs rows cols st t done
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

/-- `assign_tile` copies `rows x cols` cells in the order of `copy_2d_oblivious_with`: a tile of at
most 16 columns as one leaf, without the stack, and a wider one with `assign_oblivious`. -/
lemma assign_tile_spec
    (src dst : Slice T) (sb db scs drs rows cols : Std.Usize) (stack : Slice Std.Usize)
    (hrows : 1 ≤ rows.val) (hcols : 1 ≤ cols.val) (hprod : rows.val * cols.val ≤ Usize.max)
    (hstack : cols.val ≤ 16 ∨ 240 ≤ stack.length)
    (hin : ∀ r < rows.val, ∀ c < cols.val,
      sb.val + r + c * scs.val < src.length ∧ db.val + r * drs.val + c < dst.length) :
    assign_tile inst src dst sb db scs drs rows cols stack ⦃ res =>
      res.1.val = writeAll src.val dst.val
        (tileWrites sb.val db.val scs.val drs.val (obliviousVisit 0 rows.val 0 cols.val)) ∧
      res.2.length = stack.length ⦄ := by
  have hleafv := oblivious_leaf_val
  unfold assign_tile
  by_cases hleaf : cols.val ≤ 16
  · rw [if_pos (by simp [hleafv]; omega)]
    wp_bind (assign_leaf_spec src dst sb db scs drs 0#usize rows 0#usize cols hcols
      (fun i hi j hj => by simpa using hin i hi j hj)) as d hd
    wp_ok
    refine ⟨?_, rfl⟩
    rw [hd, obliviousVisit_narrow 0 rows.val 0 cols.val hleaf]
    rfl
  · rw [if_neg (by simp [hleafv]; omega)]
    exact assign_oblivious_spec src dst sb db scs drs rows cols stack hrows hcols hprod
      (by omega) hin


/-! ## The run loop -/

section Runs

variable {n : ℕ}

/-- Index of lane `i` of run `p` on one side of `copy_region`: payload order when the side is
packed, else the walk's run at its cursor. -/
def sideIdx (packed : Bool) (w : Walk n) (p i : ℕ) : ℕ :=
  if packed then payloadStart w.runLen p + i else runIndex w.runStride (w.cursorAt p).offset i

/-- The lanes of `copy_region` in run order: lane `i` of run `p` reads the source side and writes
the destination side. -/
def laneWrites (sp : Bool) (ws : Walk n) (dp : Bool) (wd : Walk n) : List (ℕ × ℕ) :=
  (List.range ws.outerLen).flatMap fun p =>
    (List.range ws.runLen).map fun i => (sideIdx sp ws p i, sideIdx dp wd p i)

/-- The kernel state of one side at run `p`: the payload offset when packed, else the walk's
cursor in the offset and the outer counters. -/
def SideAt (packed : Bool) (w : Walk n) (counter : Slice Std.Usize) (off : Std.Usize) (p : ℕ) :
    Prop :=
  counter.length = n + 1 ∧
    if packed then off.val = payloadStart w.runLen p
    else off.val = (w.cursorAt p).offset ∧
      ∀ j : Fin n, (vals counter)[j.val + 1]! = (w.cursorAt p).counter j

/-- The bound a side's slice satisfies: the payload of `outerLen * runLen` slots when packed, else
the walk's largest offset. -/
def SideBound (packed : Bool) (w : Walk n) (len : ℕ) : Prop :=
  if packed then w.outerLen * w.runLen ≤ len
  else w.start + ∑ a, (w.extent a - 1) * w.stride a < len

lemma outerLen_pos (w : Walk n) (hpos : ∀ a, 0 < w.extent a) : 0 < w.outerLen :=
  Finset.prod_pos fun j _ => hpos j.succ

lemma runLen_pos (w : Walk n) (hpos : ∀ a, 0 < w.extent a) : 0 < w.runLen := hpos 0

/-- Every lane of a side lies inside its slice. -/
lemma sideIdx_lt (packed : Bool) (w : Walk n) (len : ℕ) (hb : SideBound packed w len) (p i : ℕ)
    (hp : p < w.outerLen) (hi : i < w.runLen) : sideIdx packed w p i < len := by
  unfold sideIdx SideBound at *
  cases packed
  · simp only [Bool.false_eq_true, ↓reduceIte] at hb ⊢
    obtain ⟨hc, -, ho⟩ := w.cursorAt_spec p hp
    rw [runIndex_eq, ho, Fin.sum_univ_succ] at *
    have hsum : ∑ j : Fin n, (w.cursorAt p).counter j * w.outerStride j ≤
        ∑ j : Fin n, (w.extent j.succ - 1) * w.stride j.succ :=
      Finset.sum_le_sum fun j _ => Nat.mul_le_mul_right _ (by have := hc j; simp only [Walk.outerExt] at this; omega)
    have h0 : i * w.runStride ≤ (w.extent 0 - 1) * w.stride 0 :=
      Nat.mul_le_mul (by simp only [Walk.runLen] at hi; omega) le_rfl
    simp only [Walk.outerStride, Walk.runStride] at hsum h0 ⊢
    omega
  · simp only [↓reduceIte] at hb ⊢
    rw [payloadStart_eq]
    have := Nat.mul_le_mul_right w.runLen (Nat.succ_le_of_lt hp)
    rw [Nat.succ_mul] at this
    omega

lemma sideAt_zero (packed : Bool) (w : Walk n) (counter : Slice Std.Usize) (start : Std.Usize)
    (hcl : counter.length = n + 1) (hz : ∀ j : Fin n, (vals counter)[j.val + 1]! = 0)
    (hstart : start.val = w.start) :
    SideAt packed w counter (if packed then 0#usize else start) 0 := by
  refine ⟨hcl, ?_⟩
  cases packed
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨hstart, fun j => by rw [hz]; rfl⟩
  · simp [payloadStart]

/-- An unpacked side's `advance_region_outer` moves it from run `p` to run `p + 1`. -/
lemma advance_walk_side (w : Walk n) (extent stride counter : Slice Std.Usize) (off : Std.Usize)
    (p len : ℕ) (he : vals extent = List.ofFn w.extent) (hs : vals stride = List.ofFn w.stride)
    (hb : SideBound false w len) (hlen : len ≤ Usize.max) (hp : p + 1 < w.outerLen)
    (hat : SideAt false w counter off p) :
    ∃ next counter', advance_region_outer extent stride counter off = ok (.Ok next, counter') ∧
      SideAt false w counter' next (p + 1) := by
  obtain ⟨hcl, hoff, hcnt⟩ := hat
  simp only [SideBound, Bool.false_eq_true, ↓reduceIte] at hb
  obtain ⟨hc, hfin, ho⟩ := w.cursorAt_spec p (by omega)
  have hsplit : w.start + ∑ j, (w.outerExt j - 1) * w.outerStride j ≤ Usize.max := by
    rw [Fin.sum_univ_succ] at hb
    simp only [Walk.outerExt, Walk.outerStride]
    omega
  obtain ⟨next, c', hrun, hv, hcnt', -⟩ := advance_region_outer_walk_advance w (w.cursorAt p)
    extent stride counter off w.start he hs hcl hcnt hoff hc (by rw [hfin]; exact hp) ho hsplit
  obtain ⟨res, c'', hr, hl⟩ := advance_region_outer_total extent stride counter off
  rw [hrun, ok.injEq, Prod.mk.injEq] at hr
  obtain ⟨-, rfl⟩ := hr
  exact ⟨next, c', hrun, by rw [hl, hcl], hv, hcnt'⟩

lemma extent_zero_val (w : Walk n) (extent : Slice Std.Usize) (he : vals extent = List.ofFn w.extent) :
    ∃ h : 0 < extent.val.length, (extent.val[0]'h).val = w.runLen := by
  have hel : extent.val.length = n + 1 := by
    have := congrArg List.length he; simp only [vals, List.length_map, List.length_ofFn] at this; exact this
  refine ⟨by omega, ?_⟩
  have := congrArg (fun l => l[0]?) he
  simp only [vals, List.getElem?_map, List.getElem?_ofFn] at this
  rw [List.getElem?_eq_getElem (by omega)] at this
  simpa [Walk.runLen] using this

/-- `advance_offsets` moves both sides from run `p` to run `p + 1`. -/
lemma advance_offsets_spec (sp dp : Bool) (ws wd : Walk n) (hext : wd.extent = ws.extent)
    (extent src_stride dst_stride sc dc : Slice Std.Usize) (so do_ : Std.Usize) (p : ℕ)
    (srcLen dstLen : ℕ) (he : vals extent = List.ofFn ws.extent)
    (hsS : vals src_stride = List.ofFn ws.stride) (hsD : vals dst_stride = List.ofFn wd.stride)
    (hbS : SideBound sp ws srcLen) (hbD : SideBound dp wd dstLen)
    (hlS : srcLen ≤ Usize.max) (hlD : dstLen ≤ Usize.max) (hp : p + 1 < ws.outerLen)
    (hS : SideAt sp ws sc so p) (hD : SideAt dp wd dc do_ p) :
    advance_offsets extent sp src_stride sc so dp dst_stride dc do_ ⦃ r =>
      ∃ so' do', r.1 = .Ok (so', do') ∧ SideAt sp ws r.2.1 so' (p + 1) ∧
        SideAt dp wd r.2.2 do' (p + 1) ⦄ := by
  have heD : vals extent = List.ofFn wd.extent := by rw [hext]; exact he
  have hpD : p + 1 < wd.outerLen := by simpa [Walk.outerLen, Walk.outerExt, hext] using hp
  obtain ⟨h0, he0⟩ := extent_zero_val ws extent he
  have hrl : wd.runLen = ws.runLen := by simp [Walk.runLen, hext]
  have hol : wd.outerLen = ws.outerLen := by simp [Walk.outerLen, Walk.outerExt, hext]
  have packed_next : ∀ (w : Walk n) (len : ℕ) (off : Std.Usize) (c : Slice Std.Usize),
      w.runLen = ws.runLen → w.outerLen = ws.outerLen → SideBound true w len → len ≤ Usize.max →
      SideAt true w c off p →
      (off + extent.val[0]'h0) ⦃ next => SideAt true w c next (p + 1) ⦄ := by
    intro w len off c hr ho hb hl hat
    obtain ⟨hcl, hoff⟩ := hat
    simp only [SideBound, ↓reduceIte] at hb hoff
    have hb' : payloadStart w.runLen (p + 1) ≤ len := by
      rw [payloadStart_eq]
      exact le_trans (Nat.mul_le_mul_right _ (by omega)) hb
    have hsum : off.val + (extent.val[0]'h0).val = payloadStart w.runLen (p + 1) := by
      rw [hoff, he0, ← hr]; rfl
    apply WP.spec_mono (Usize.add_spec (x := off) (y := extent.val[0]'h0) (by omega))
    intro next hn
    exact ⟨hcl, by simp only [↓reduceIte]; omega⟩
  unfold advance_offsets
  cases sp <;> cases dp
  · obtain ⟨n1, c1, hr1, hat1⟩ := advance_walk_side ws extent src_stride sc so p srcLen he hsS hbS
      hlS hp hS
    obtain ⟨n2, c2, hr2, hat2⟩ := advance_walk_side wd extent dst_stride dc do_ p dstLen heD hsD
      hbD hlD hpD hD
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine wp_bind_ok hr1 ?_
    wp_try_ok n1
    refine wp_bind_ok hr2 ?_
    wp_try_ok n2
    wp_ok
    exact ⟨n1, n2, rfl, hat1, hat2⟩
  · obtain ⟨n1, c1, hr1, hat1⟩ := advance_walk_side ws extent src_stride sc so p srcLen he hsS hbS
      hlS hp hS
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine wp_bind_ok hr1 ?_
    wp_try_ok n1
    wp_idx extent 0#usize as e0 rfl
    wp_bind (packed_next wd dstLen do_ dc hrl hol hbD hlD hD) as n2 hat2
    wp_ok
    exact ⟨n1, n2, rfl, hat1, hat2⟩
  · obtain ⟨n2, c2, hr2, hat2⟩ := advance_walk_side wd extent dst_stride dc do_ p dstLen heD hsD
      hbD hlD hpD hD
    simp only [Bool.false_eq_true, ↓reduceIte]
    wp_idx extent 0#usize as e0 rfl
    wp_bind (packed_next ws srcLen so sc rfl rfl hbS hlS hS) as n1 hat1
    refine wp_bind_ok hr2 ?_
    wp_try_ok n2
    wp_ok
    exact ⟨n1, n2, rfl, hat1, hat2⟩
  · simp only [↓reduceIte]
    wp_idx extent 0#usize as e0 rfl
    wp_bind (packed_next ws srcLen so sc rfl rfl hbS hlS hS) as n1 hat1
    wp_bind (packed_next wd dstLen do_ dc hrl hol hbD hlD hD) as n2 hat2
    wp_ok
    exact ⟨n1, n2, rfl, hat1, hat2⟩

/-- Lane `i` of run `p` of a side at its kernel state: the run offset plus `i` run strides. -/
lemma sideAt_lane (packed : Bool) (w : Walk n) (counter : Slice Std.Usize) (off run : Std.Usize)
    (p : ℕ) (hat : SideAt packed w counter off p)
    (hrun : run.val = if packed then 1 else w.runStride) (i : ℕ) :
    off.val + i * run.val = sideIdx packed w p i := by
  obtain ⟨-, hat⟩ := hat
  unfold sideIdx
  cases packed
  · simp only [Bool.false_eq_true, ↓reduceIte] at hat hrun ⊢
    rw [runIndex_eq, hat.1, hrun]
  · simp only [↓reduceIte] at hat hrun ⊢
    rw [hat, hrun, Nat.mul_one]

/-- The first `k` runs of `laneWrites`. -/
def lanePrefix (sp : Bool) (ws : Walk n) (dp : Bool) (wd : Walk n) (k : ℕ) : List (ℕ × ℕ) :=
  (List.range k).flatMap fun p =>
    (List.range ws.runLen).map fun i => (sideIdx sp ws p i, sideIdx dp wd p i)

lemma lanePrefix_succ (sp : Bool) (ws : Walk n) (dp : Bool) (wd : Walk n) (k : ℕ) :
    lanePrefix sp ws dp wd (k + 1) = lanePrefix sp ws dp wd k ++
      (List.range ws.runLen).map fun i => (sideIdx sp ws k i, sideIdx dp wd k i) := by
  simp [lanePrefix, List.range_succ, List.flatMap_append]

/-- **The run loop.** From zero outer counters, `copy_region_runs` copies the lanes of every run in
order (`laneWrites`): run `p` is `assign_run` at both sides' states, then `advance_offsets` moves
them to run `p + 1`. -/
lemma copy_region_runs_spec (sp dp : Bool) (ws wd : Walk n) (hext : wd.extent = ws.extent)
    (hpos : ∀ a, 0 < ws.extent a)
    (extent src_stride dst_stride sc dc : Slice Std.Usize) (outer_len src_start dst_start
      src_run dst_run : Std.Usize) (src dst : Slice T)
    (he : vals extent = List.ofFn ws.extent) (hol : outer_len.val = ws.outerLen)
    (hsS : vals src_stride = List.ofFn ws.stride) (hsD : vals dst_stride = List.ofFn wd.stride)
    (hstS : src_start.val = ws.start) (hstD : dst_start.val = wd.start)
    (hrunS : src_run.val = if sp then 1 else ws.runStride)
    (hrunD : dst_run.val = if dp then 1 else wd.runStride)
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hbS : SideBound sp ws src.length) (hbD : SideBound dp wd dst.length) :
    copy_region_runs inst extent outer_len sp src_start src_stride sc dp dst_start dst_stride dc
        src_run dst_run src dst ⦃ r =>
      r.1 = .Ok () ∧ r.2.2.2.val = writeAll src.val dst.val (laneWrites sp ws dp wd) ⦄ := by
  have hOL := outerLen_pos ws hpos
  have hRL := runLen_pos ws hpos
  have hrl : wd.runLen = ws.runLen := by simp [Walk.runLen, hext]
  have hold : wd.outerLen = ws.outerLen := by simp [Walk.outerLen, Walk.outerExt, hext]
  have hlS := slice_len_le_max src
  have hlD := slice_len_le_max dst
  obtain ⟨h0, he0⟩ := extent_zero_val ws extent he
  unfold copy_region_runs
  rw [if_neg (by rw [usize_eq_iff]; simp only [hol, show (0#usize : Std.Usize).val = 0 from rfl]; omega)]
  wp_idx extent 0#usize as rl rfl
  wp_bind (ite_spec (sp = true) (0#usize) src_start) as so hso
  wp_bind (ite_spec (dp = true) (0#usize) dst_start) as do0 hdo
  have hat0S : SideAt sp ws sc so 0 := by
    have := sideAt_zero sp ws sc src_start hcS hzS hstS; cases sp <;> simp_all
  have hat0D : SideAt dp wd dc do0 0 := by
    have := sideAt_zero dp wd dc dst_start hcD hzD hstD; cases dp <;> simp_all
  wp_loop copy_region_runs_loop
    measure (fun st : Slice Std.Usize × Slice Std.Usize × Slice T × Std.Usize × Std.Usize ×
      Std.Usize => ws.outerLen - st.2.2.2.2.2.val)
    inv (fun st : Slice Std.Usize × Slice Std.Usize × Slice T × Std.Usize × Std.Usize ×
      Std.Usize => st.2.2.2.2.2.val < ws.outerLen ∧ st.2.2.1.length = dst.length ∧
      st.2.2.1.val = writeAll src.val dst.val (lanePrefix sp ws dp wd st.2.2.2.2.2.val) ∧
      SideAt sp ws st.1 st.2.2.2.1 st.2.2.2.2.2.val ∧ SideAt dp wd st.2.1 st.2.2.2.2.1 st.2.2.2.2.2.val)
  · rintro ⟨c1, c2, d, o1, o2, pos⟩ ⟨hp, hdl, hv, hatS, hatD⟩
    dsimp only at hp hdl hv hatS hatD ⊢
    unfold copy_region_runs_loop.body
    have hlane : ∀ i < ws.runLen, o1.val + i * src_run.val < src.length ∧
        o2.val + i * dst_run.val < d.length := fun i hi => by
      rw [sideAt_lane sp ws c1 o1 src_run _ hatS hrunS, sideAt_lane dp wd c2 o2 dst_run _ hatD hrunD,
        hdl]
      exact ⟨sideIdx_lt sp ws _ hbS _ _ hp hi,
        sideIdx_lt dp wd _ hbD _ _ (by omega) (by omega)⟩
    have := usize_val_le_max outer_len
    wp_bind (assign_run_spec src d o1 src_run o2 dst_run (extent.val[0]'h0) (by omega)
      (fun i hi => hlane i (by omega))) as d1 hd1
    wp_add_one pos as pos1 hpos1
    have hrun : stridedWrites o1.val src_run.val o2.val dst_run.val (extent.val[0]'h0).val =
        (List.range ws.runLen).map fun i => (sideIdx sp ws pos.val i, sideIdx dp wd pos.val i) := by
      rw [he0]
      simp only [stridedWrites]
      congr 1; funext i
      rw [sideAt_lane sp ws c1 o1 src_run _ hatS hrunS, sideAt_lane dp wd c2 o2 dst_run _ hatD hrunD]
    have hd1' : d1.val = writeAll src.val dst.val (lanePrefix sp ws dp wd (pos.val + 1)) := by
      rw [hd1, hv, hrun, lanePrefix_succ, writeAll_append]
    have hd1l : d1.length = dst.length := by
      simp only [Slice.length]; rw [hd1', length_writeAll]
    by_cases hlast : pos1 = outer_len
    · rw [if_pos hlast]
      wp_ok
      refine ⟨rfl, ?_⟩
      rw [hd1']
      have : pos.val + 1 = ws.outerLen := by rw [← hpos1, ← hol, hlast]
      rw [this]; rfl
    · rw [if_neg hlast]
      have hp1 : pos.val + 1 < ws.outerLen := by
        have : pos1.val ≠ outer_len.val := fun h => hlast (by rw [usize_eq_iff]; exact h)
        omega
      wp_bind (advance_offsets_spec sp dp ws wd hext extent src_stride dst_stride c1 c2 o1 o2 pos.val
        src.length dst.length he hsS hsD hbS hbD hlS hlD hp1 hatS hatD)
        as ⟨r, c1', c2'⟩ ⟨so', do', hr, hatS', hatD'⟩
      dsimp only at hr hatS' hatD'
      subst hr
      wp_try_ok (so', do')
      wp_ok
      refine ⟨⟨by omega, hd1l, by rw [hpos1]; exact hd1', by rw [hpos1]; exact hatS',
        by rw [hpos1]; exact hatD'⟩, by omega⟩
  · exact ⟨hOL, rfl, by simp [lanePrefix], hat0S, hat0D⟩

end Runs

/-! ## The tiles -/

section TileCoords

/-- The affine offset of a 3D tile coordinate on one side: `base` plus each coordinate times that
side's tile stride (`tile_strides`). -/
def tileF (base : ℕ) (t : ℕ → ℕ) (x : ℕ × ℕ × ℕ) : ℕ :=
  base + x.1 * t 0 + x.2.1 * t 1 + x.2.2 * t 2

/-- The tile coordinate of lane `i` of run `p`: the run position on axis `0` and the two digits of
`p` (base `e1`) on axes `1` and `2`. -/
def laneCoord (e1 p i : ℕ) : ℕ × ℕ × ℕ := (i, p % e1, p / e1)

def laneCoords (e0 e1 ol : ℕ) : List (ℕ × ℕ × ℕ) :=
  (List.range ol).flatMap fun p => (List.range e0).map fun i => laneCoord e1 p i

/-- The tile coordinate of cell `(r, c)` at outer position `idx`: `r` on the source unit axis `s`,
`c` on the destination unit axis `d`, `idx` on the remaining axis. -/
def place (s d r c idx : ℕ) : ℕ × ℕ × ℕ :=
  (if 0 = s then r else if 0 = d then c else idx,
    if 1 = s then r else if 1 = d then c else idx,
    if 2 = s then r else if 2 = d then c else idx)

def tileCoords (s d es ed eo : ℕ) : List (ℕ × ℕ × ℕ) :=
  (List.range eo).flatMap fun idx => (obliviousVisit 0 es 0 ed).map fun rc => place s d rc.1 rc.2 idx

/-- The pairs `unit_pair` tries, in order. -/
def unitPairs : List (ℕ × ℕ) := [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]

def InBox3 (e : ℕ → ℕ) (x : ℕ × ℕ × ℕ) : Prop := x.1 < e 0 ∧ x.2.1 < e 1 ∧ x.2.2 < e 2

lemma mem_laneCoords (e0 e1 e2 : ℕ) (h1 : 0 < e1) (x : ℕ × ℕ × ℕ) :
    x ∈ laneCoords e0 e1 (e1 * e2) ↔ x.1 < e0 ∧ x.2.1 < e1 ∧ x.2.2 < e2 := by
  obtain ⟨a, b, c⟩ := x
  simp only [laneCoords, laneCoord, List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨p, hp, i, hi, rfl, rfl, rfl⟩
    refine ⟨hi, Nat.mod_lt _ h1, Nat.div_lt_of_lt_mul hp⟩
  · rintro ⟨ha, hb, hc⟩
    refine ⟨b + e1 * c, ?_, a, ha, rfl, ?_, ?_⟩
    · have := Nat.mul_le_mul_left e1 (Nat.succ_le_of_lt hc)
      rw [Nat.mul_succ] at this; omega
    · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb]
    · rw [Nat.add_mul_div_left _ _ h1, Nat.div_eq_of_lt hb, Nat.zero_add]

lemma nodup_laneCoords (e0 e1 ol : ℕ) (_h1 : 0 < e1) : (laneCoords e0 e1 ol).Nodup := by
  unfold laneCoords
  rw [List.nodup_flatMap]
  refine ⟨fun p _ => (List.nodup_range).map fun i j h => by simpa [laneCoord] using h,
    List.nodup_range.pairwise_of_forall_ne fun p _ q _ hpq x hx hy => ?_⟩
  · simp only [List.mem_map, List.mem_range, laneCoord] at hx hy
    obtain ⟨i, -, rfl⟩ := hx
    obtain ⟨j, -, hj⟩ := hy
    simp only [Prod.mk.injEq] at hj
    apply hpq
    rw [← Nat.mod_add_div p e1, ← Nat.mod_add_div q e1, hj.2.1, hj.2.2]

lemma place_mem (s d : ℕ) (hp : (s, d) ∈ unitPairs) (e : ℕ → ℕ) (r c idx : ℕ) :
    InBox3 e (place s d r c idx) ↔ r < e s ∧ c < e d ∧ idx < e (3 - s - d) := by
  simp only [unitPairs, List.mem_cons, Prod.mk.injEq, List.mem_nil_iff, or_false] at hp
  rcases hp with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp [place, InBox3] <;> tauto

lemma place_inj (s d : ℕ) (hp : (s, d) ∈ unitPairs) {r c idx r' c' idx' : ℕ}
    (h : place s d r c idx = place s d r' c' idx') : r = r' ∧ c = c' ∧ idx = idx' := by
  simp only [unitPairs, List.mem_cons, Prod.mk.injEq, List.mem_nil_iff, or_false] at hp
  rcases hp with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp [place] at h <;> tauto

/-- Coordinate `k` of a tile coordinate. -/
def coordAt (x : ℕ × ℕ × ℕ) (k : ℕ) : ℕ := if k = 0 then x.1 else if k = 1 then x.2.1 else x.2.2

lemma place_coordAt (s d : ℕ) (hp : (s, d) ∈ unitPairs) (x : ℕ × ℕ × ℕ) :
    place s d (coordAt x s) (coordAt x d) (coordAt x (3 - s - d)) = x := by
  obtain ⟨a, b, c⟩ := x
  simp only [unitPairs, List.mem_cons, Prod.mk.injEq, List.mem_nil_iff, or_false] at hp
  rcases hp with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp [place, coordAt]

lemma mem_tileCoords (s d : ℕ) (hp : (s, d) ∈ unitPairs) (e : ℕ → ℕ) (x : ℕ × ℕ × ℕ) :
    x ∈ tileCoords s d (e s) (e d) (e (3 - s - d)) ↔ InBox3 e x := by
  constructor
  · intro hx
    simp only [tileCoords, List.mem_flatMap, List.mem_range, List.mem_map] at hx
    obtain ⟨idx, hidx, ⟨r, c⟩, hrc, rfl⟩ := hx
    rw [obliviousVisit_mem_iff] at hrc
    exact (place_mem s d hp e r c idx).2 ⟨by omega, by omega, hidx⟩
  · intro hx
    have hx' := (place_mem s d hp e _ _ _).1 (by rwa [place_coordAt s d hp x])
    simp only [tileCoords, List.mem_flatMap, List.mem_range, List.mem_map]
    exact ⟨coordAt x (3 - s - d), hx'.2.2, (coordAt x s, coordAt x d),
      (obliviousVisit_mem_iff _ _ _ _ _ _).2 ⟨by omega, by omega, by omega, by omega⟩,
      place_coordAt s d hp x⟩

lemma nodup_tileCoords (s d es ed eo : ℕ) (hp : (s, d) ∈ unitPairs) :
    (tileCoords s d es ed eo).Nodup := by
  unfold tileCoords
  rw [List.nodup_flatMap]
  refine ⟨fun idx _ => (obliviousVisit_nodup 0 es 0 ed).map_on fun x _ y _ h => ?_, ?_⟩
  · obtain ⟨h1, h2, -⟩ := place_inj s d hp h
    exact Prod.ext h1 h2
  · exact List.nodup_range.pairwise_of_forall_ne fun p _ q _ hpq x hx hy => by
      simp only [List.mem_map] at hx hy
      obtain ⟨rc, -, rfl⟩ := hx
      obtain ⟨rc', -, h⟩ := hy
      exact hpq (place_inj s d hp h).2.2.symm

end TileCoords

section TileLanes

variable {n : ℕ}

lemma decide_one_two : decide ((1 : ℕ) = 2) = false := rfl

/-- The tile strides `tile_strides` computes for a side of a two- or three-axis walk. -/
def tileStr (three packed : Bool) (w : Walk n) : ℕ → ℕ
  | 0 => if packed then 1 else (List.ofFn w.stride)[0]!
  | 1 => if packed then (List.ofFn w.extent)[0]! else (List.ofFn w.stride)[1]!
  | _ => if three then
      (if packed then (List.ofFn w.extent)[0]! * (List.ofFn w.extent)[1]! else (List.ofFn w.stride)[2]!)
    else 0

/-- The tile extents of a two- or three-axis walk; axis `2` has extent `1` for two axes. -/
def tileExt (three : Bool) (w : Walk n) : ℕ → ℕ
  | 0 => (List.ofFn w.extent)[0]!
  | 1 => (List.ofFn w.extent)[1]!
  | _ => if three then (List.ofFn w.extent)[2]! else 1

lemma outerLen_tile (w : Walk n) (hn : n = 1 ∨ n = 2) :
    w.outerLen = tileExt (n = 2) w 1 * tileExt (n = 2) w 2 := by
  rcases hn with rfl | rfl <;>
    simp [Walk.outerLen, Walk.outerExt, tileExt, Fin.prod_univ_two]

lemma runLen_tile (w : Walk n) : w.runLen = tileExt (n = 2) w 0 := by
  simp [Walk.runLen, tileExt]

/-- **The lanes are tile coordinates.** Lane `i` of run `p` of a two- or three-axis side is that
side's affine tile offset of the coordinate `(i, p % e1, p / e1)`. -/
lemma sideIdx_tileF (packed : Bool) (w : Walk n) (hn : n = 1 ∨ n = 2) (p i : ℕ)
    (hp : p < w.outerLen) :
    sideIdx packed w p i = tileF (if packed then 0 else w.start) (tileStr (n = 2) packed w)
      (laneCoord (tileExt (n = 2) w 1) p i) := by
  have hpos : ∀ j, 0 < w.outerExt j := w.outerExt_pos (by omega)
  have hcnt := w.cursorAt_counter p hp
  have hoff := (w.cursorAt_spec p hp).2.2
  rw [outerLen_tile w hn] at hp
  unfold sideIdx
  rcases hn with rfl | rfl
  · have h1 := hpos 0
    simp only [Walk.outerExt] at h1
    have hp' : p < w.extent 1 := by
      simpa [tileExt, list_ofFn_get!, List.getElem!_eq_getElem?_getD] using hp
    simp only [tileExt, tileStr, laneCoord, tileF, decide_one_two, Bool.false_eq_true, ↓reduceIte,
      list_ofFn_get! _ _ (show 0 < 2 by omega), list_ofFn_get! _ _ (show 1 < 2 by omega),
      Fin.zero_eta, Fin.mk_one, Nat.mod_eq_of_lt hp', Nat.div_eq_of_lt hp']
    cases packed
    · simp only [Bool.false_eq_true, ↓reduceIte, runIndex_eq, hoff, hcnt, Fin.sum_univ_one,
        finColDecode, Fin.cons_zero, Walk.outerStride, Walk.runStride, Walk.outerExt,
        Fin.succ_zero_eq_one, Nat.mod_eq_of_lt hp']
      ring
    · simp only [↓reduceIte, payloadStart_eq, Walk.runLen]; ring
  · have h1 := hpos 0
    have h2 := hpos 1
    simp only [Walk.outerExt, Fin.succ_zero_eq_one, Fin.succ_one_eq_two] at h1 h2
    have hp' : p < w.extent 1 * w.extent 2 := by
      simpa [tileExt, list_ofFn_get!, List.getElem!_eq_getElem?_getD] using hp
    simp only [tileExt, tileStr, laneCoord, tileF, decide_true, ↓reduceIte,
      list_ofFn_get! _ _ (show 0 < 3 by omega), list_ofFn_get! _ _ (show 1 < 3 by omega),
      list_ofFn_get! _ _ (show 2 < 3 by omega),
      Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk]
    cases packed
    · simp only [Bool.false_eq_true, ↓reduceIte, runIndex_eq, hoff, hcnt, Fin.sum_univ_two,
        finColDecode, Fin.cons_zero, Fin.cons_one, Walk.outerStride, Walk.runStride, Walk.outerExt,
        Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
      rw [Nat.mod_eq_of_lt (Nat.div_lt_of_lt_mul hp')]
      ring
    · simp only [↓reduceIte, payloadStart_eq, Walk.runLen]
      have := Nat.mod_add_div p (w.extent 1)
      nlinarith

end TileLanes

section Reorder

variable {n : ℕ}

/-- A tile at outer position `idx` writes the cells of `place s d` at both sides' affine offsets,
when the source stride of axis `s` and the destination stride of axis `d` are one. -/
lemma tileWrites_place (s d : ℕ) (hp : (s, d) ∈ unitPairs) (sb db : ℕ) (t u : ℕ → ℕ)
    (ht : t s = 1) (hu : u d = 1) (idx : ℕ) (cells : List (ℕ × ℕ)) :
    tileWrites (sb + idx * t (3 - s - d)) (db + idx * u (3 - s - d)) (t d) (u s) cells =
      cells.map fun rc => (tileF sb t (place s d rc.1 rc.2 idx), tileF db u (place s d rc.1 rc.2 idx)) := by
  unfold tileWrites
  congr 1; funext rc
  simp only [unitPairs, List.mem_cons, Prod.mk.injEq, List.mem_nil_iff, or_false] at hp
  rcases hp with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp only [strided2dOffsets, tileF, place] at * <;> norm_num <;> rw [ht, hu] <;>
    constructor <;> ring

/-- Writes in another order give the same destination when no two write the same slot. -/
lemma writeAll_perm {T : Type} (src dst : List T) {l₁ l₂ : List (ℕ × ℕ)} (hp : l₁.Perm l₂)
    (hnd : (l₁.map Prod.snd).Nodup) : writeAll src dst l₁ = writeAll src dst l₂ := by
  unfold writeAll
  refine hp.foldl_eq' (fun x hx y hy z => ?_) dst
  by_cases hxy : x = y
  · rw [hxy]
  · have hne : x.2 ≠ y.2 := by
      intro h
      exact hxy ((List.nodup_map_iff_inj_on (hnd.of_map Prod.snd)).1 hnd x hx y hy h)
    unfold writeOne
    rcases src[x.1]? with _ | a <;> rcases src[y.1]? with _ | b <;> simp only
    exact List.set_comm _ _ hne

end Reorder

/-! ## The tile kernels -/

section TileKernels

variable {n : ℕ}

lemma assign_tiles_spec (src dst : Slice T) (sb so scs db do_ drs rows cols count : Std.Usize)
    (stack : Slice Std.Usize) (hrows : 1 ≤ rows.val) (hcols : 1 ≤ cols.val)
    (hprod : rows.val * cols.val ≤ Usize.max) (hstack : cols.val ≤ 16 ∨ 240 ≤ stack.length)
    (hin : ∀ idx < count.val, ∀ r < rows.val, ∀ c < cols.val,
      sb.val + idx * so.val + r + c * scs.val < src.length ∧
        db.val + idx * do_.val + r * drs.val + c < dst.length) :
    assign_tiles inst src dst sb so scs db do_ drs rows cols count stack ⦃ res =>
      res.1.val = writeAll src.val dst.val ((List.range count.val).flatMap fun idx =>
        tileWrites (sb.val + idx * so.val) (db.val + idx * do_.val) scs.val drs.val
          (obliviousVisit 0 rows.val 0 cols.val)) ⦄ := by
  unfold assign_tiles
  have hsm := slice_len_le_max src
  have hdm := slice_len_le_max dst
  have hcm := usize_val_le_max count
  wp_loop assign_tiles_loop
    measure (fun st : Slice T × Slice Std.Usize × Std.Usize => count.val - st.2.2.val)
    inv (fun st : Slice T × Slice Std.Usize × Std.Usize => st.1.length = dst.length ∧
      st.2.1.length = stack.length ∧ st.2.2.val ≤ count.val ∧
      st.1.val = writeAll src.val dst.val ((List.range st.2.2.val).flatMap fun idx =>
        tileWrites (sb.val + idx * so.val) (db.val + idx * do_.val) scs.val drs.val
          (obliviousVisit 0 rows.val 0 cols.val)))
  · rintro ⟨d, st, idx⟩ ⟨hl, hsl, hidx, hv⟩
    dsimp only at hl hsl hidx hv ⊢
    unfold assign_tiles_loop.body
    by_cases hlt : idx < count
    · have hlt' : idx.val < count.val := hlt
      have h00 := hin idx.val hlt' 0 hrows 0 hcols
      simp only [Nat.add_zero, Nat.zero_mul] at h00
      simp only [hlt, ↓reduceIte]
      wp_bind (Usize.mul_spec (x := idx) (y := so) (by omega)) as i hi
      wp_bind (Usize.add_spec (x := sb) (y := i) (by rw [hi]; omega)) as i1 hi1
      wp_bind (Usize.mul_spec (x := idx) (y := do_) (by omega)) as i2 hi2
      wp_bind (Usize.add_spec (x := db) (y := i2) (by rw [hi2]; omega)) as i3 hi3
      have hi1v : i1.val = sb.val + idx.val * so.val := by rw [hi1, hi]
      have hi3v : i3.val = db.val + idx.val * do_.val := by rw [hi3, hi2]
      wp_bind (assign_tile_spec src d i1 i3 scs drs rows cols st hrows hcols hprod
        (by rw [hsl]; exact hstack) (fun r hr c hc => by
          rw [hi1v, hi3v, hl]; exact hin idx.val hlt' r hr c hc)) as ⟨d1, st1⟩ ⟨hd1, hst1⟩
      wp_add_one idx as idx1 hidx1
      wp_ok
      refine ⟨⟨by simp only [Slice.length, hd1, length_writeAll]; exact hl, by rw [hst1, hsl], by omega, ?_⟩,
        by omega⟩
      rw [hd1, hv, hidx1, List.range_succ, List.flatMap_append, writeAll_append, hi1v, hi3v]
      simp
    · simp only [hlt, ↓reduceIte]
      wp_ok
      rw [hv, show idx.val = count.val by have := Nat.le_of_not_lt hlt; omega]
  · exact ⟨rfl, rfl, Nat.zero_le _, by simp⟩

lemma tile_strides_spec (packed : Bool) (w : Walk n) (hn : n = 1 ∨ n = 2)
    (stride extent : Slice Std.Usize) (he : vals extent = List.ofFn w.extent)
    (hs : vals stride = List.ofFn w.stride)
    (hov : packed = true → n = 2 → w.extent 0 * w.extent 1 ≤ Usize.max) :
    tile_strides packed stride extent ⦃ arr => ∀ k < 3, (arr.val[k]!).val = tileStr (n = 2) packed w k ⦄ := by
  have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
  have hsl : stride.length = n + 1 := by rw [← vals_length, hs, List.length_ofFn]
  have ge : ∀ k (hk : k < extent.val.length), (extent.val[k]'hk).val = (List.ofFn w.extent)[k]! :=
    fun k hk => by rw [← he, vals_get extent k hk]
  have gs : ∀ k (hk : k < stride.val.length), (stride.val[k]'hk).val = (List.ofFn w.stride)[k]! :=
    fun k hk => by rw [← hs, vals_get stride k hk]
  simp only [Slice.length] at hel hsl
  unfold tile_strides
  have hk3 : (Slice.len extent = 3#usize) ↔ n = 2 := by
    rw [usize_eq_iff]; simp [hel]
  rcases hn with rfl | rfl
  · have hne : ¬ (Slice.len extent = 3#usize) := by rw [hk3]; omega
    cases packed
    · simp only [Bool.false_eq_true, ↓reduceIte]
      wp_bind (Slice.index_usize_spec stride 0#usize (by simp [Slice.length, hsl])) as a rfl
      wp_bind (Slice.index_usize_spec stride 1#usize (by simp [Slice.length, hsl])) as b rfl
      rw [if_neg hne]
      wp_ok
      intro k hk
      interval_cases k <;> simp [Array.make, tileStr, gs]
    · simp only [↓reduceIte]
      wp_bind (Slice.index_usize_spec extent 0#usize (by simp [Slice.length, hel])) as a rfl
      rw [if_neg hne]
      wp_ok
      intro k hk
      interval_cases k <;> simp [Array.make, tileStr, ge]
  · have hyes : Slice.len extent = 3#usize := by rw [hk3]
    cases packed
    · simp only [Bool.false_eq_true, ↓reduceIte]
      wp_bind (Slice.index_usize_spec stride 0#usize (by simp [Slice.length, hsl])) as a rfl
      wp_bind (Slice.index_usize_spec stride 1#usize (by simp [Slice.length, hsl])) as b rfl
      rw [if_pos hyes]
      wp_bind (Slice.index_usize_spec stride 2#usize (by simp [Slice.length, hsl])) as c rfl
      wp_ok
      intro k hk
      interval_cases k <;> simp [Array.make, tileStr, gs]
    · simp only [↓reduceIte]
      wp_bind (Slice.index_usize_spec extent 0#usize (by simp [Slice.length, hel])) as a rfl
      rw [if_pos hyes]
      wp_bind (Slice.index_usize_spec extent 1#usize (by simp [Slice.length, hel])) as b rfl
      have g0 := ge 0 (by omega)
      have g1 := ge 1 (by omega)
      rw [list_ofFn_get! _ _ (by omega)] at g0 g1
      have hov' := hov rfl rfl
      wp_bind (Usize.mul_spec (x := extent.val[(0#usize).val]'(by simp; omega))
        (y := extent.val[(1#usize).val]'(by simp; omega)) (by simp only [Fin.zero_eta, Fin.mk_one] at g0 g1; simp [g0, g1, hov']))
        as m hm
      wp_ok
      intro k hk
      interval_cases k <;> simp [Array.make, tileStr, ge, hm]

set_option hygiene false in
/-- Closes a branch of `unit_pair`: a returned pair is one of `unitPairs` whose strides are one. -/
local macro "close_pair" : tactic => `(tactic| (wp_ok; intro s d h; first
    | (simp only [Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl⟩ := h
       refine ⟨by decide, g s3 _ (by simp [hs3]) ?_, g d3 _ (by simp [hd3]) ?_⟩ <;> simp_all)
    | cases h))

lemma unit_pair_spec (s3 d3 : Std.Array Std.Usize 3#usize) :
    unit_pair s3 d3 ⦃ r => ∀ s d, r = some (s, d) → (s.val, d.val) ∈ unitPairs ∧
      (s3.val[s.val]!).val = 1 ∧ (d3.val[d.val]!).val = 1 ⦄ := by
  have hs3 : s3.val.length = 3 := by rw [Array.length_eq]; rfl
  have hd3 : d3.val.length = 3 := by rw [Array.length_eq]; rfl
  have g : ∀ (v : Std.Array Std.Usize 3#usize) (k : ℕ) (hk : k < v.val.length),
      (v.val[k]'hk = 1#usize) → (v.val[k]!).val = 1 := fun v k hk h => by
    rw [← getElem_eq_getElem! v.val k hk, h]; rfl
  unfold unit_pair
  wp_bind (Array.index_usize_spec s3 0#usize (by simp [hs3])) as a rfl
  wp_bind (Array.index_usize_spec d3 1#usize (by simp [hd3])) as b rfl
  split_ifs
  · close_pair
  wp_bind (Array.index_usize_spec s3 1#usize (by simp [hs3])) as c rfl
  wp_bind (Array.index_usize_spec d3 0#usize (by simp [hd3])) as e rfl
  split_ifs
  · close_pair
  wp_bind (Array.index_usize_spec d3 2#usize (by simp [hd3])) as f rfl
  split_ifs <;> try close_pair
  all_goals
    wp_bind (Array.index_usize_spec s3 2#usize (by simp [hs3])) as k rfl
    split_ifs <;> close_pair

end TileKernels

/-! ## `copy_region` -/

section CopyRegion

variable {n : ℕ}

/-- No two lanes write the same destination slot. -/
def WritesInj (dp : Bool) (ws wd : Walk n) : Prop :=
  ∀ p i p' i', p < ws.outerLen → i < ws.runLen → p' < ws.outerLen → i' < ws.runLen →
    sideIdx dp wd p i = sideIdx dp wd p' i' → p = p' ∧ i = i'

lemma laneWrites_snd_nodup (sp dp : Bool) (ws wd : Walk n) (h : WritesInj dp ws wd) :
    ((laneWrites sp ws dp wd).map Prod.snd).Nodup := by
  simp only [laneWrites, List.map_flatMap, List.map_map]
  rw [List.nodup_flatMap]
  refine ⟨fun p hp => (List.nodup_range).map_on fun i hi j hj hij => ?_,
    List.nodup_range.pairwise_of_forall_ne fun p hp q hq hpq x hx hy => ?_⟩
  · simp only [List.mem_range] at hp hi hj
    exact (h p i p j hp hi hp hj hij).2
  · simp only [List.mem_range] at hp hq
    simp only [List.mem_map, List.mem_range, Function.comp_apply] at hx hy
    obtain ⟨i, hi, rfl⟩ := hx
    obtain ⟨j, hj, hij⟩ := hy
    exact hpq (h q j p i hq hj hp hi hij).1.symm

/-- The lanes of a two- or three-axis copy are the tile coordinates in run order, at both sides'
affine tile offsets. -/
lemma laneWrites_tile (sp dp : Bool) (ws wd : Walk n) (hext : wd.extent = ws.extent)
    (hn : n = 1 ∨ n = 2) :
    laneWrites sp ws dp wd =
      (laneCoords (tileExt (n = 2) ws 0) (tileExt (n = 2) ws 1)
        (tileExt (n = 2) ws 1 * tileExt (n = 2) ws 2)).map fun x =>
          (tileF (if sp then 0 else ws.start) (tileStr (n = 2) sp ws) x,
            tileF (if dp then 0 else wd.start) (tileStr (n = 2) dp wd) x) := by
  have hE : tileExt (n = 2) wd = tileExt (n = 2) ws := by
    funext k; rcases k with _ | _ | k <;> simp [tileExt, hext]
  have hol : wd.outerLen = ws.outerLen := by simp [Walk.outerLen, Walk.outerExt, hext]
  rw [laneWrites, laneCoords, ← outerLen_tile ws hn, ← runLen_tile ws, List.map_flatMap]
  refine List.flatMap_congr fun p hp => ?_
  rw [List.mem_range] at hp
  rw [List.map_map]
  refine List.map_congr_left fun i _ => ?_
  simp only [Function.comp_apply]
  rw [sideIdx_tileF sp ws hn p i hp, sideIdx_tileF dp wd hn p i (by rwa [hol]), hE]

/-- The writes of `assign_tiles` are the tile coordinates in tile order. -/
lemma tiles_tile (s d : ℕ) (hp : (s, d) ∈ unitPairs) (sb db : ℕ) (t u E : ℕ → ℕ)
    (ht : t s = 1) (hu : u d = 1) :
    ((List.range (E (3 - s - d))).flatMap fun idx =>
        tileWrites (sb + idx * t (3 - s - d)) (db + idx * u (3 - s - d)) (t d) (u s)
          (obliviousVisit 0 (E s) 0 (E d))) =
      (tileCoords s d (E s) (E d) (E (3 - s - d))).map fun x => (tileF sb t x, tileF db u x) := by
  rw [tileCoords, List.map_flatMap]
  refine List.flatMap_congr fun idx _ => ?_
  rw [tileWrites_place s d hp sb db t u ht hu idx, List.map_map]
  rfl

lemma laneCoords_perm (E : ℕ → ℕ) (hpos : ∀ k < 3, 0 < E k) (s d : ℕ) (hp : (s, d) ∈ unitPairs) :
    (laneCoords (E 0) (E 1) (E 1 * E 2)).Perm (tileCoords s d (E s) (E d) (E (3 - s - d))) :=
  (List.perm_ext_iff_of_nodup (nodup_laneCoords _ _ _ (hpos 1 (by omega)))
    (nodup_tileCoords s d _ _ _ hp)).2 fun x => by
      rw [mem_laneCoords _ _ _ (hpos 1 (by omega)), mem_tileCoords s d hp E]; rfl

lemma array_get_val (v : Std.Array Std.Usize 3#usize) (f : ℕ → ℕ)
    (hv : ∀ k < 3, (v.val[k]!).val = f k) (k : ℕ) (hk : k < v.val.length) :
    (v.val[k]'hk).val = f k := by
  have : v.val.length = 3 := by rw [Array.length_eq]; rfl
  rw [getElem_eq_getElem! v.val k hk]; exact hv k (by omega)

lemma make3_val (a b c : Std.Usize) (f : ℕ → ℕ) (ha : a.val = f 0) (hb : b.val = f 1)
    (hc : c.val = f 2) : ∀ k < 3, ((Array.make 3#usize [a, b, c]).val[k]!).val = f k := by
  intro k hk
  interval_cases k <;> simp [Array.make, ha, hb, hc]

/-- One cell of a tile at both sides' affine tile offsets. -/
lemma tile_cell_eq (s d : ℕ) (hp : (s, d) ∈ unitPairs) (sb db : ℕ) (t u : ℕ → ℕ)
    (ht : t s = 1) (hu : u d = 1) (idx r c : ℕ) :
    sb + idx * t (3 - s - d) + r + c * t d = tileF sb t (place s d r c idx) ∧
      db + idx * u (3 - s - d) + r * u s + c = tileF db u (place s d r c idx) := by
  have := tileWrites_place s d hp sb db t u ht hu idx [(r, c)]
  simp only [tileWrites, List.map_cons, List.map_nil, strided2dOffsets, List.cons.injEq,
    Prod.mk.injEq, and_true] at this
  exact this

/-- **The tiled copy.** On a two- or three-axis region whose lanes write distinct slots, a found
unit-stride pair makes `copy_region_tiles` write exactly the lanes of `laneWrites` (in tile
order, the same destination); no pair returns `false` with the destination unchanged. -/
lemma copy_region_tiles_spec (sp dp : Bool) (ws wd : Walk n) (hext : wd.extent = ws.extent)
    (hpos : ∀ a, 0 < ws.extent a) (hn : n = 1 ∨ n = 2)
    (extent src_stride dst_stride : Slice Std.Usize) (src_start dst_start : Std.Usize)
    (src dst : Slice T) (he : vals extent = List.ofFn ws.extent)
    (hsS : vals src_stride = List.ofFn ws.stride) (hsD : vals dst_stride = List.ofFn wd.stride)
    (hstS : src_start.val = ws.start) (hstD : dst_start.val = wd.start)
    (hbS : SideBound sp ws src.length) (hbD : SideBound dp wd dst.length)
    (hinj : WritesInj dp ws wd) (hsize : ws.outerLen * ws.runLen ≤ Usize.max) :
    copy_region_tiles inst extent sp src_start src_stride dp dst_start dst_stride src dst ⦃ r =>
      (r.1 = false → r.2 = dst) ∧
        (r.1 = true → r.2.val = writeAll src.val dst.val (laneWrites sp ws dp wd)) ⦄ := by
  have heD : vals extent = List.ofFn wd.extent := by rw [hext]; exact he
  have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
  set E := tileExt (n = 2) ws with hEdef
  have hEpos : ∀ k < 3, 0 < E k := by
    intro k hk
    rcases hn with rfl | rfl <;> interval_cases k <;> simp [E, tileExt, hpos]
  have hOL : ws.outerLen = E 1 * E 2 := outerLen_tile ws hn
  have hRL : ws.runLen = E 0 := runLen_tile ws
  have hov : ∀ (w : Walk n), w.extent = ws.extent → ∀ (pk : Bool), pk = true → n = 2 →
      w.extent 0 * w.extent 1 ≤ Usize.max := by
    intro w hw pk _ h2; subst h2; rw [hw]
    have h0 : ws.extent 0 = E 0 := by simp [E, tileExt]
    have h1 : ws.extent 1 = E 1 := by simp [E, tileExt]
    rw [h0, h1]; rw [hOL, hRL] at hsize
    have := Nat.mul_le_mul_left (E 0 * E 1) (hEpos 2 (by omega))
    nlinarith
  set t := tileStr (n = 2) sp ws
  set u := tileStr (n = 2) dp wd
  unfold copy_region_tiles
  wp_bind (tile_strides_spec sp ws hn src_stride extent he hsS (hov ws rfl sp)) as s3 hs3
  wp_bind (tile_strides_spec dp wd hn dst_stride extent heD hsD (hov wd hext dp)) as d3 hd3
  wp_bind (unit_pair_spec s3 d3) as o ho
  rcases o with _ | ⟨sU, dU⟩
  · wp_ok; exact ⟨fun _ => rfl, fun h => absurd h (by simp)⟩
  obtain ⟨hpair, hs1, hd1⟩ := ho sU dU rfl
  have hsd : sU.val < 3 ∧ dU.val < 3 ∧ sU.val + dU.val ≤ 3 ∧ 1 ≤ sU.val + dU.val := by
    simp only [unitPairs, List.mem_cons, Prod.mk.injEq, List.mem_nil_iff, or_false] at hpair
    omega
  have hgE : ∀ k (hk : k < extent.val.length), (extent.val[k]'hk).val = (List.ofFn ws.extent)[k]! :=
    fun k hk => by rw [← he, vals_get extent k hk]
  simp only [Slice.length] at hel
  -- every tile coordinate of the box is a lane on both sides
  have hlane : ∀ x, InBox3 E x →
      tileF (if sp then 0 else ws.start) t x < src.length ∧
        tileF (if dp then 0 else wd.start) u x < dst.length := by
    intro x hx
    have hx' := (mem_laneCoords (E 0) (E 1) (E 2) (hEpos 1 (by omega)) x).2 hx
    simp only [laneCoords, List.mem_flatMap, List.mem_range, List.mem_map] at hx'
    obtain ⟨p, hp, i, hi, rfl⟩ := hx'
    have hol : wd.outerLen = ws.outerLen := by simp [Walk.outerLen, Walk.outerExt, hext]
    have hE : tileExt (n = 2) wd = E := by
      funext k; rcases k with _ | _ | k <;> simp [E, tileExt, hext]
    rw [← hOL] at hp; rw [← hRL] at hi
    have h1 := sideIdx_tileF sp ws hn p i hp
    have h2 := sideIdx_tileF dp wd hn p i (by rwa [hol])
    rw [hE] at h2
    rw [← h1, ← h2]
    exact ⟨sideIdx_lt sp ws _ hbS p i hp hi,
      sideIdx_lt dp wd _ hbD p i (by rwa [hol]) (by simpa [Walk.runLen, hext] using hi)⟩
  have hs1' : t sU.val = 1 := by have := hs3 _ hsd.1; rw [hs1] at this; exact this.symm
  have hd1' : u dU.val = 1 := by have := hd3 _ hsd.2.1; rw [hd1] at this; exact this.symm
  have hlen3 : ∀ (v : Std.Array Std.Usize 3#usize), v.val.length = 3 := fun v => by
    rw [Array.length_eq]; rfl
  wp_bind (Slice.index_usize_spec extent 0#usize (by simp only [Slice.length, hel]; simp)) as e0 rfl
  wp_bind (Slice.index_usize_spec extent 1#usize (by simp only [Slice.length, hel]; simp; omega))
    as e1 rfl
  have h3 : (if Slice.len extent = 3#usize then Slice.index_usize extent 2#usize else ok 1#usize)
      ⦃ x => x.val = E 2 ⦄ := by
    rcases hn with rfl | rfl
    · rw [if_neg (by rw [usize_eq_iff]; simp [hel])]
      wp_ok; simp [E, tileExt]
    · rw [if_pos (by rw [usize_eq_iff]; simp [hel])]
      apply WP.spec_mono (Slice.index_usize_spec extent 2#usize (by simp only [Slice.length, hel]; simp))
      intro x hx; rw [hx, hgE]; simp [E, tileExt]
  wp_bind h3 as e2 he2
  wp_bind (Usize.sub_spec (x := 3#usize) (y := sU) (by simp; omega)) as i4 ⟨hi4, -⟩
  wp_bind (Usize.sub_spec (x := i4) (y := dU) (by simp at hi4; omega)) as o1 ⟨ho1, -⟩
  have ho1v : o1.val = 3 - sU.val - dU.val := by simp at hi4; omega
  have ho1lt : o1.val < 3 := by omega
  wp_bind (ite_spec (sp = true) (0#usize) src_start) as sb hsb
  wp_bind (ite_spec (dp = true) (0#usize) dst_start) as db hdb
  have hsbv : sb.val = if sp then 0 else ws.start := by cases sp <;> simp_all
  have hdbv : db.val = if dp then 0 else wd.start := by cases dp <;> simp_all
  generalize hM : Array.make 3#usize [extent.val[(0#usize).val]'(by simp; omega),
    extent.val[(1#usize).val]'(by simp; omega), e2] (by simp) = M
  have hm3 : ∀ k < 3, (M.val[k]!).val = E k := by
    rw [← hM]
    exact make3_val _ _ e2 E (by rw [hgE]; simp [E, tileExt]) (by rw [hgE]; simp [E, tileExt]) he2
  wp_bind (Array.index_usize_spec M dU (by simp only [Array.length, hlen3]; omega)) as i5 hi5
  have hi5v : i5.val = E dU.val := by rw [hi5]; exact array_get_val _ E hm3 _ _
  have hprod : E sU.val * E dU.val ≤ Usize.max := by
    rw [hOL, hRL] at hsize
    have hle : E sU.val * E dU.val ≤ E sU.val * E dU.val * E (3 - sU.val - dU.val) :=
      Nat.le_mul_of_pos_right _ (hEpos _ (by omega))
    have hP : E sU.val * E dU.val * E (3 - sU.val - dU.val) = E 1 * E 2 * E 0 := by
      have hp := hpair
      simp only [unitPairs, List.mem_cons, Prod.mk.injEq, List.mem_nil_iff, or_false] at hp
      rcases hp with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
        simp only [h1, h2] <;> ring
    omega
  have hcells : ∀ idx < E (3 - sU.val - dU.val), ∀ r < E sU.val, ∀ c < E dU.val,
      sb.val + idx * t (3 - sU.val - dU.val) + r + c * t dU.val < src.length ∧
        db.val + idx * u (3 - sU.val - dU.val) + r * u sU.val + c < dst.length := by
    intro idx hidx r hr c hc
    have hX := (place_mem sU.val dU.val hpair E r c idx).2 ⟨hr, hc, hidx⟩
    obtain ⟨h1, h2⟩ := tile_cell_eq sU.val dU.val hpair sb.val db.val t u hs1' hd1' idx r c
    rw [h1, h2, hsbv, hdbv]
    exact hlane _ hX
  have hfinal : writeAll src.val dst.val ((List.range (E (3 - sU.val - dU.val))).flatMap fun idx =>
        tileWrites (sb.val + idx * t (3 - sU.val - dU.val)) (db.val + idx * u (3 - sU.val - dU.val))
          (t dU.val) (u sU.val) (obliviousVisit 0 (E sU.val) 0 (E dU.val))) =
      writeAll src.val dst.val (laneWrites sp ws dp wd) := by
    have hperm := (laneCoords_perm E hEpos sU.val dU.val hpair).map fun x =>
      (tileF (if sp then 0 else ws.start) t x, tileF (if dp then 0 else wd.start) u x)
    have hnd := laneWrites_snd_nodup sp dp ws wd hinj
    rw [tiles_tile sU.val dU.val hpair _ _ t u E hs1' hd1', hsbv, hdbv]
    rw [laneWrites_tile sp dp ws wd hext hn] at hnd ⊢
    exact (writeAll_perm src.val dst.val hperm hnd).symm
  split_ifs with hbig
  all_goals
    wp_bind (Array.index_usize_spec s3 o1 (by simp only [Array.length, hlen3]; omega)) as i6 hi6
    wp_bind (Array.index_usize_spec s3 dU (by simp only [Array.length, hlen3]; omega)) as i7 hi7
    wp_bind (Array.index_usize_spec d3 o1 (by simp only [Array.length, hlen3]; omega)) as i8 hi8
    wp_bind (Array.index_usize_spec d3 sU (by simp only [Array.length, hlen3]; omega)) as i9 hi9
    wp_bind (Array.index_usize_spec M sU (by simp only [Array.length, hlen3]; omega)) as i10 hi10
    wp_bind (Array.index_usize_spec M o1 (by simp only [Array.length, hlen3]; omega)) as i11 hi11
    have v6 : i6.val = t (3 - sU.val - dU.val) := by rw [hi6, ← ho1v]; exact array_get_val _ _ hs3 _ _
    have v7 : i7.val = t dU.val := by rw [hi7]; exact array_get_val _ _ hs3 _ _
    have v8 : i8.val = u (3 - sU.val - dU.val) := by rw [hi8, ← ho1v]; exact array_get_val _ _ hd3 _ _
    have v9 : i9.val = u sU.val := by rw [hi9]; exact array_get_val _ _ hd3 _ _
    have v10 : i10.val = E sU.val := by rw [hi10]; exact array_get_val _ E hm3 _ _
    have v11 : i11.val = E (3 - sU.val - dU.val) := by
      rw [hi11, ← ho1v]; exact array_get_val _ E hm3 _ _
  · wp_bind (Array.to_slice_mut_spec (Array.repeat 240#usize 0#usize)) as ⟨stk, back⟩ ⟨hsv, -⟩
    wp_bind (assign_tiles_spec src dst sb i6 i7 db i8 i9 i10 i5 i11 stk
      (by rw [v10]; exact hEpos _ hsd.1) (by rw [hi5v]; exact hEpos _ hsd.2.1)
      (by rw [v10, hi5v]; exact hprod)
      (Or.inr (by rw [Slice.length, hsv, Array.repeat_val, List.length_replicate]; rfl))
      (fun idx hidx r hr c hc => by
        rw [v6, v7, v8, v9]; rw [v11] at hidx; rw [v10] at hr; rw [hi5v] at hc
        exact hcells idx hidx r hr c hc)) as ⟨dst1, st1⟩ hdst1
    wp_ok
    refine ⟨fun h => absurd h (by simp), fun _ => ?_⟩
    dsimp only at hdst1 ⊢
    rw [hdst1, v6, v7, v8, v9, v10, v11, hi5v]
    exact hfinal
  · wp_bind (Array.to_slice_mut_spec (Std.Array.empty Std.Usize)) as ⟨stk, back⟩ -
    have hsmall : E dU.val ≤ 16 := by
      have := oblivious_leaf_val; simp only [gt_iff_lt, UScalar.lt_equiv] at hbig; omega
    wp_bind (assign_tiles_spec src dst sb i6 i7 db i8 i9 i10 i5 i11 stk
      (by rw [v10]; exact hEpos _ hsd.1) (by rw [hi5v]; exact hEpos _ hsd.2.1)
      (by rw [v10, hi5v]; exact hprod) (Or.inl (by rw [hi5v]; exact hsmall))
      (fun idx hidx r hr c hc => by
        rw [v6, v7, v8, v9]; rw [v11] at hidx; rw [v10] at hr; rw [hi5v] at hc
        exact hcells idx hidx r hr c hc)) as ⟨dst1, st1⟩ hdst1
    wp_ok
    refine ⟨fun h => absurd h (by simp), fun _ => ?_⟩
    dsimp only at hdst1 ⊢
    rw [hdst1, v6, v7, v8, v9, v10, v11, hi5v]
    exact hfinal

/-! ### The dense form -/

/-- A walk whose run stride is one and whose every next stride is the previous stride times the
previous extent: the region is one contiguous range in run order. -/
def Dense (w : Walk n) : Prop :=
  (List.ofFn w.stride)[0]! = 1 ∧
    ∀ k < n, (List.ofFn w.stride)[k + 1]! = (List.ofFn w.stride)[k]! * (List.ofFn w.extent)[k]!

lemma take_succ_prod (l : List ℕ) (j : ℕ) (hj : j < l.length) :
    (l.take (j + 1)).prod = (l.take j).prod * l[j]! := by
  rw [list_take_succ l j hj, List.prod_append, List.prod_singleton, getElem_eq_getElem! l j hj]

lemma dense_side_spec (packed : Bool) (w : Walk n) (stride extent : Slice Std.Usize)
    (he : vals extent = List.ofFn w.extent) (hs : vals stride = List.ofFn w.stride)
    (hpos : ∀ a, 0 < w.extent a) (hsize : w.outerLen * w.runLen ≤ Usize.max) :
    dense_side packed stride extent ⦃ b => b = true → packed = true ∨ Dense w ⦄ := by
  unfold dense_side
  cases packed
  · simp only [Bool.false_eq_true, ↓reduceIte, false_or]
    have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
    have hsl : stride.length = n + 1 := by rw [← vals_length, hs, List.length_ofFn]
    have hEl : (List.ofFn w.extent).length = n + 1 := List.length_ofFn
    have hnz : 0 ∉ List.ofFn w.extent := by
      simp only [List.mem_ofFn, not_exists]; intro a h; have := hpos a; omega
    have hprod : (List.ofFn w.extent).prod ≤ Usize.max := by
      have : (List.ofFn w.extent).prod = w.outerLen * w.runLen := by
        simp only [List.prod_ofFn, Walk.outerLen, Walk.runLen, Walk.outerExt]
        rw [Fin.prod_univ_succ, Nat.mul_comm]
      omega
    have hlenv : (Slice.len extent).val = n + 1 := by simp only [Slice.len_val]; exact hel
    have hlm := slice_len_le_max extent
    wp_loop dense_side_loop
      measure (fun st : Std.Usize × Std.Usize => n + 1 - st.2.val)
      inv (fun st : Std.Usize × Std.Usize => st.2.val ≤ n + 1 ∧
        (st.2.val < n + 1 → st.1.val = ((List.ofFn w.extent).take st.2.val).prod) ∧
        ∀ k < st.2.val, (List.ofFn w.stride)[k]! = ((List.ofFn w.extent).take k).prod)
    · rintro ⟨span, axis⟩ ⟨hax, hspan, hk⟩
      dsimp only at hax hspan hk ⊢
      unfold dense_side_loop.body
      by_cases hlt : axis < Slice.len extent
      · have hlt' : axis.val < n + 1 := by rw [← hlenv]; exact hlt
        simp only [hlt, ↓reduceIte]
        wp_bind (Slice.index_usize_spec stride axis (by omega)) as sv hsv
        have hsvv : sv.val = (List.ofFn w.stride)[axis.val]! := by
          rw [hsv, ← hs, vals_get stride _ (by omega)]
        by_cases hne : sv = span
        · rw [show (sv != span) = false by simp [hne]]
          simp only [Bool.false_eq_true, ↓reduceIte]
          wp_add_one axis as a1 ha1
          have hcur : (List.ofFn w.stride)[axis.val]! = ((List.ofFn w.extent).take axis.val).prod := by
            rw [← hsvv, hne, hspan hlt']
          have hsp : (if a1 < Slice.len extent then (do
                let i4 ← Slice.index_usize extent axis
                span * i4) else ok span) ⦃ x =>
              a1.val < n + 1 → x.val = ((List.ofFn w.extent).take a1.val).prod ⦄ := by
            by_cases hnext : a1 < Slice.len extent
            · rw [if_pos hnext]
              have hnext' : a1.val < n + 1 := by rw [← hlenv]; exact hnext
              wp_bind (Slice.index_usize_spec extent axis (by omega)) as ev hev
              have hevv : ev.val = (List.ofFn w.extent)[axis.val]! := by
                rw [hev, ← he, vals_get extent _ (by omega)]
              have hp1 := take_succ_prod (List.ofFn w.extent) axis.val (by omega)
              have hle := prod_take_le_of_no_zero _ hnz (axis.val + 1)
              apply WP.spec_mono (Usize.mul_spec (x := span) (y := ev) (by
                rw [hspan hlt', hevv, ← hp1]; omega))
              intro x hx _
              rw [hx, hspan hlt', hevv, ha1, hp1]
            · rw [if_neg hnext]
              wp_ok
              intro h; exact absurd (by rw [← hlenv] at h; exact h) hnext
          wp_bind hsp as sp1 hsp1
          wp_ok
          refine ⟨⟨by omega, hsp1, fun k hk' => ?_⟩, by omega⟩
          rcases Nat.lt_or_ge k axis.val with h | h
          · exact hk k h
          · rw [show k = axis.val by omega]; exact hcur
        · rw [show (sv != span) = true by simpa using hne]
          simp only [↓reduceIte]
          wp_ok
          intro h; cases h
      · simp only [hlt, ↓reduceIte]
        wp_ok
        intro _
        have hax' : axis.val = n + 1 := by
          have : ¬ axis.val < n + 1 := fun h => hlt (by rw [← hlenv] at h; exact h)
          omega
        refine ⟨by rw [hk 0 (by omega)]; simp, fun k hk' => ?_⟩
        rw [hk (k + 1) (by omega), hk k (by omega), take_succ_prod _ k (by omega)]
    · exact ⟨by simp, fun _ => by simp, fun k hk => absurd hk (by simp)⟩
  · simp only [↓reduceIte]
    wp_ok
    exact fun _ => Or.inl trivial

lemma dense_region_spec (unit_runs sp dp : Bool) (ws wd : Walk n) (hext : wd.extent = ws.extent)
    (extent src_stride dst_stride : Slice Std.Usize) (he : vals extent = List.ofFn ws.extent)
    (hsS : vals src_stride = List.ofFn ws.stride) (hsD : vals dst_stride = List.ofFn wd.stride)
    (hpos : ∀ a, 0 < ws.extent a) (hsize : ws.outerLen * ws.runLen ≤ Usize.max) :
    dense_region unit_runs sp src_stride dp dst_stride extent ⦃ b =>
      b = true → unit_runs = true ∧ (sp = true ∨ Dense ws) ∧ (dp = true ∨ Dense wd) ⦄ := by
  have heD : vals extent = List.ofFn wd.extent := by rw [hext]; exact he
  have hposD : ∀ a, 0 < wd.extent a := by rw [hext]; exact hpos
  have hsizeD : wd.outerLen * wd.runLen ≤ Usize.max := by
    simpa [Walk.outerLen, Walk.outerExt, Walk.runLen, hext] using hsize
  unfold dense_region
  cases unit_runs
  · simp only [Bool.false_eq_true, ↓reduceIte]; wp_ok; intro h; cases h
  · simp only [↓reduceIte]
    wp_bind (dense_side_spec sp ws src_stride extent he hsS hpos hsize) as b hb
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte]; wp_ok; intro h; cases h
    · simp only [↓reduceIte]
      apply WP.spec_mono (dense_side_spec dp wd dst_stride extent heD hsD hposD hsizeD)
      intro b2 hb2 h2
      exact ⟨trivial, hb rfl, hb2 h2⟩

/-- Strides that are prefix products of the extents weigh the outer digits by the run length. -/
lemma sum_prefix_strides : ∀ (n : ℕ) (e : ℕ → ℕ) (c : Fin n → ℕ),
    ∑ j : Fin n, c j * (Finset.range (j.val + 1)).prod e = e 0 * finColOff n (fun j => e (j.val + 1)) c
  | 0, e, c => by simp [finColOff]
  | n + 1, e, c => by
    rw [Fin.sum_univ_succ, finColOff]
    have ih := sum_prefix_strides n (fun b => e (b + 1)) (fun j => c j.succ)
    simp only [Fin.val_zero, Fin.val_succ] at ih ⊢
    have hsplit : ∀ j : Fin n, (Finset.range (j.val + 1 + 1)).prod e =
        e 0 * (Finset.range (j.val + 1)).prod (fun b => e (b + 1)) := fun j => by
      rw [Finset.prod_range_succ' e (j.val + 1)]; ring
    simp only [hsplit]
    have : ∑ j : Fin n, c j.succ * (e 0 * (Finset.range (j.val + 1)).prod (fun b => e (b + 1))) =
        e 0 * ∑ j : Fin n, c j.succ * (Finset.range (j.val + 1)).prod (fun b => e (b + 1)) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
    rw [this, ih]
    simp only [Finset.range_one, Finset.prod_singleton, zero_add]
    ring

/-- On a dense side, lane `i` of run `p` is `start + p * runLen + i`. -/
lemma sideIdx_dense (w : Walk n) (hd : Dense w) (p i : ℕ) (hp : p < w.outerLen) :
    sideIdx false w p i = w.start + p * w.runLen + i := by
  obtain ⟨h0, hstep⟩ := hd
  set e : ℕ → ℕ := fun k => (List.ofFn w.extent)[k]!
  set s : ℕ → ℕ := fun k => (List.ofFn w.stride)[k]!
  have hs : ∀ k ≤ n, s k = (Finset.range k).prod e := by
    intro k hk
    induction k with
    | zero => simpa [s] using h0
    | succ k ih => rw [Finset.prod_range_succ, ← ih (by omega)]; exact hstep k (by omega)
  have hstride : ∀ a : Fin (n + 1), w.stride a = s a.val := fun a => by
    simp only [s, list_ofFn_get! _ _ a.isLt]
  have hext : ∀ a : Fin (n + 1), w.extent a = e a.val := fun a => by
    simp only [e, list_ofFn_get! _ _ a.isLt]
  obtain ⟨-, hfin, ho⟩ := w.cursorAt_spec p hp
  simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq, ho]
  have hrs : w.runStride = 1 := by rw [Walk.runStride, hstride]; simpa [s] using h0
  have houter : ∀ j : Fin n, w.outerStride j = (Finset.range (j.val + 1)).prod e := fun j => by
    rw [Walk.outerStride, hstride, hs _ (by simp only [Fin.val_succ]; omega), Fin.val_succ]
  have hoe : w.outerExt = fun j : Fin n => e (j.val + 1) := by
    funext j; rw [Walk.outerExt, hext]; rfl
  simp only [houter, hrs, Nat.mul_one]
  rw [sum_prefix_strides n e, ← hoe, hfin]
  have : e 0 = w.runLen := by rw [Walk.runLen, hext]; rfl
  rw [this]; ring

/-- A packed or dense side's lane `i` of run `p` is its base plus `p * runLen + i`. -/
lemma sideIdx_dense_base (pk : Bool) (w : Walk n) (rl : ℕ) (hr : w.runLen = rl)
    (h : pk = true ∨ Dense w) (p i : ℕ) (hp : p < w.outerLen) :
    sideIdx pk w p i = (if pk then 0 else w.start) + (p * rl + i) := by
  cases pk
  · simp only [Bool.false_eq_true, false_or] at h
    rw [sideIdx_dense w h p i hp, hr]; simp; ring
  · simp [sideIdx, payloadStart_eq, hr]

/-- The lanes of a copy dense on both sides are one run of `outerLen * runLen` lanes. -/
lemma laneWrites_dense (sp dp : Bool) (ws wd : Walk n) (hext : wd.extent = ws.extent)
    (hS : sp = true ∨ Dense ws) (hD : dp = true ∨ Dense wd) :
    laneWrites sp ws dp wd = runWrites (if sp then 0 else ws.start) (if dp then 0 else wd.start)
      (ws.outerLen * ws.runLen) := by
  have hol : wd.outerLen = ws.outerLen := by simp [Walk.outerLen, Walk.outerExt, hext]
  have hrl : wd.runLen = ws.runLen := by simp [Walk.runLen, hext]
  unfold laneWrites runWrites
  have key : ∀ m ≤ ws.outerLen, (List.range m).flatMap (fun p => (List.range ws.runLen).map
      fun i => (sideIdx sp ws p i, sideIdx dp wd p i)) =
      (List.range (m * ws.runLen)).map fun k =>
        ((if sp then 0 else ws.start) + k, (if dp then 0 else wd.start) + k) := by
    intro m hm
    induction m with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.flatMap_append, ih (by omega), Nat.succ_mul, List.range_add,
        List.map_append, List.flatMap_singleton, List.map_map]
      congr 1
      refine List.map_congr_left fun i _ => ?_
      simp only [Function.comp_apply]
      rw [sideIdx_dense_base sp ws _ rfl hS m i (by omega),
        sideIdx_dense_base dp wd _ hrl hD m i (by omega)]
  exact key _ le_rfl

/-- The base of a packed or dense side plus all its lanes fits in the side's slice. -/
lemma dense_bound (pk : Bool) (w : Walk n) (len : ℕ) (h : pk = true ∨ Dense w)
    (hb : SideBound pk w len) (hpos : ∀ a, 0 < w.extent a) :
    (if pk then 0 else w.start) + w.outerLen * w.runLen ≤ len := by
  have hOL := outerLen_pos w hpos
  have hRL := runLen_pos w hpos
  have hlast := sideIdx_lt pk w len hb (w.outerLen - 1) (w.runLen - 1) (by omega) (by omega)
  rw [sideIdx_dense_base pk w _ rfl h _ _ (by omega)] at hlast
  have : (w.outerLen - 1) * w.runLen + (w.runLen - 1) + 1 = w.outerLen * w.runLen := by
    cases h' : w.outerLen with
    | zero => omega
    | succ m => simp [Nat.succ_mul]; omega
  omega

/-- **`copy_region`.** For two walks over the same nonempty extents, with zero outer counters,
in-slice sides and destination lanes that write distinct slots, `copy_region` returns `Ok` and the
destination after the lanes of `laneWrites` in run order: lane `i` of run `p` reads the source
side's index and writes the destination side's (`sideIdx`: the walk's run at its cursor, or the
payload order of a packed side). The tiled form writes the same lanes in another order. -/
theorem copy_region_spec (sp dp : Bool) (ws wd : Walk n) (hext : wd.extent = ws.extent)
    (hpos : ∀ a, 0 < ws.extent a)
    (extent src_stride dst_stride sc dc : Slice Std.Usize)
    (outer_len src_start src_rs dst_start dst_rs : Std.Usize) (src dst : Slice T)
    (he : vals extent = List.ofFn ws.extent) (hol : outer_len.val = ws.outerLen)
    (hsS : vals src_stride = List.ofFn ws.stride) (hsD : vals dst_stride = List.ofFn wd.stride)
    (hstS : src_start.val = ws.start) (hstD : dst_start.val = wd.start)
    (hrsS : src_rs.val = ws.runStride) (hrsD : dst_rs.val = wd.runStride)
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hbS : SideBound sp ws src.length) (hbD : SideBound dp wd dst.length)
    (hinj : WritesInj dp ws wd) (hsize : ws.outerLen * ws.runLen ≤ Usize.max) :
    copy_region inst extent outer_len sp src_start src_rs src_stride sc dp dst_start dst_rs
        dst_stride dc src dst ⦃ r =>
      r.1 = .Ok () ∧ r.2.2.2.val = writeAll src.val dst.val (laneWrites sp ws dp wd) ⦄ := by
  have hel : extent.length = n + 1 := by rw [← vals_length, he, List.length_ofFn]
  have hsl : src_stride.length = n + 1 := by rw [← vals_length, hsS, List.length_ofFn]
  have hdl : dst_stride.length = n + 1 := by rw [← vals_length, hsD, List.length_ofFn]
  obtain ⟨h0, he0⟩ := extent_zero_val ws extent he
  have hRL := runLen_pos ws hpos
  unfold copy_region
  rw [if_neg (by rw [usize_eq_iff]; simp [hel]),
    if_neg (by rw [slice_len_bne_iff]; simp [hsl, hel]),
    if_neg (by rw [slice_len_bne_iff]; simp [hdl, hel]),
    if_neg (by rw [slice_len_bne_iff]; simp [hcS, hel]),
    if_neg (by rw [slice_len_bne_iff]; simp [hcD, hel])]
  wp_bind (Slice.index_usize_spec extent 0#usize (by simp only [Slice.length] at hel ⊢; simp; omega))
    as rl hrl
  have hrlv : rl.val = ws.runLen := by rw [hrl]; exact he0
  rw [if_neg (by rw [usize_eq_iff, hrlv]; simp only [show (0#usize : Std.Usize).val = 0 from rfl]; omega)]
  wp_bind (ite_spec (sp = true) (1#usize) src_rs) as sr hsr
  wp_bind (ite_spec (dp = true) (1#usize) dst_rs) as dr hdr
  have hsrv : sr.val = if sp then 1 else ws.runStride := by cases sp <;> simp_all
  have hdrv : dr.val = if dp then 1 else wd.runStride := by cases dp <;> simp_all
  have hext' : vals extent = List.ofFn ws.extent := he
  wp_bind (dense_region_spec _ sp dp ws wd hext extent src_stride dst_stride he hsS hsD hpos hsize)
    as b hb
  cases b
  case true =>
    obtain ⟨-, hS, hD⟩ := hb rfl
    simp only [↓reduceIte]
    wp_bind (ite_spec (sp = true) (0#usize) src_start) as so hso
    wp_bind (ite_spec (dp = true) (0#usize) dst_start) as do0 hdo
    have hsov : so.val = if sp then 0 else ws.start := by cases sp <;> simp_all
    have hdov : do0.val = if dp then 0 else wd.start := by cases dp <;> simp_all
    wp_bind (ite_spec (rl < DENSE_CHUNK) DENSE_CHUNK rl) as ch hch
    have hchp : 0 < ch.val := by
      have := dense_chunk_val; rw [hch]; split <;> omega
    wp_bind (Usize.mul_spec (x := outer_len) (y := rl) (by rw [hol, hrlv]; exact hsize)) as tot htot
    have htotv : tot.val = ws.outerLen * ws.runLen := by rw [htot, hol, hrlv]
    have hol' : wd.outerLen * wd.runLen = ws.outerLen * ws.runLen := by
      simp [Walk.outerLen, Walk.outerExt, Walk.runLen, hext]
    have hposD : ∀ a, 0 < wd.extent a := by rw [hext]; exact hpos
    have hbS' := dense_bound sp ws _ hS hbS hpos
    have hbD' := dense_bound dp wd _ hD hbD hposD
    wp_bind (assign_chunks_spec src dst so do0 tot ch hchp (by rw [hsov, htotv]; exact hbS')
      (by rw [hdov, htotv, ← hol']; exact hbD')) as d1 hd1
    wp_ok
    refine ⟨rfl, ?_⟩
    rw [hd1, laneWrites_dense sp dp ws wd hext hS hD, hsov, hdov, htotv]
  case false =>
  simp only [Bool.false_eq_true, ↓reduceIte]
  have runs := fun (d : Slice T) (hd : SideBound dp wd d.length) =>
    copy_region_runs_spec (inst := inst) sp dp ws wd hext hpos extent src_stride dst_stride sc dc
      outer_len src_start dst_start sr dr src d he hol hsS hsD hstS hstD hsrv hdrv hcS hcD hzS hzD
      hbS hd
  have hlenv : (Slice.len extent).val = n + 1 := by simp only [Slice.len_val]; exact hel
  by_cases hn : n = 1 ∨ n = 2
  · rw [if_pos (by
      rw [Bool.or_eq_true, decide_eq_true_eq, decide_eq_true_eq, usize_eq_iff, usize_eq_iff, hlenv]
      simp only [show (2#usize : Std.Usize).val = 2 from rfl, show (3#usize : Std.Usize).val = 3 from rfl]
      omega)]
    split_ifs with hone
    · exact runs dst hbD
    · wp_bind (copy_region_tiles_spec (inst := inst) sp dp ws wd hext hpos hn extent src_stride
        dst_stride src_start dst_start src dst he hsS hsD hstS hstD hbS hbD hinj hsize)
        as ⟨b, dst1⟩ ⟨hf, ht⟩
      cases b
      · dsimp only at hf
        rw [hf rfl]
        exact runs dst hbD
      · wp_ok
        exact ⟨rfl, ht rfl⟩
  · rw [if_neg (by
      rw [Bool.or_eq_true, decide_eq_true_eq, decide_eq_true_eq, usize_eq_iff, usize_eq_iff, hlenv]
      simp only [show (2#usize : Std.Usize).val = 2 from rfl, show (3#usize : Std.Usize).val = 3 from rfl]
      omega)]
    exact runs dst hbD

end CopyRegion

/-! ## Walks of a preflighted region -/

section RegionWalks

open PencilSpec.Algorithm.Array.TransposeDistributed

variable {n : ℕ}

/-- `writeAll` with distinct write slots: each write's slot holds its source value, every other
slot keeps the destination's. -/
lemma writeAll_nodup_get {T : Type} (src dst : List T) (ws : List (ℕ × ℕ))
    (hnd : (ws.map Prod.snd).Nodup) (hin : ∀ w ∈ ws, w.1 < src.length ∧ w.2 < dst.length) :
    (∀ w ∈ ws, (writeAll src dst ws)[w.2]? = src[w.1]?) ∧
      ∀ x, x ∉ ws.map Prod.snd → (writeAll src dst ws)[x]? = dst[x]? := by
  induction ws generalizing dst with
  | nil => simp
  | cons w ws ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    have hw := hin w List.mem_cons_self
    obtain ⟨ih1, ih2⟩ := ih (writeOne src dst w) hnd.2 fun v hv => by
      rw [length_writeOne]; exact hin v (List.mem_cons_of_mem _ hv)
    rw [writeAll_cons]
    refine ⟨fun v hv => ?_, fun x hx => ?_⟩
    · rcases List.mem_cons.1 hv with rfl | hv
      · rw [ih2 _ hnd.1, writeOne, List.getElem?_eq_getElem hw.1]
        simp [hw.2]
      · exact ih1 v hv
    · simp only [List.map_cons, List.mem_cons, not_or] at hx
      rw [ih2 x hx.2, writeOne, List.getElem?_eq_getElem hw.1]
      simp [Ne.symm hx.1]

/-- A preflighted region has at most the box's elements. -/
lemma preflight_size_le {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r) :
    r.size ≤ L.localLen :=
  Finset.prod_le_prod' fun a _ => by
    have := h.lo_le a; have := h.hi_le a; unfold Region.ext Layout.ext; omega

/-- The largest storage offset of a preflighted region's walk is inside the box. -/
lemma sideBound_storage {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r) (len : ℕ)
    (hlen : L.localLen ≤ len) : SideBound false (regionWalk L r) len := by
  simp only [SideBound, Bool.false_eq_true, ↓reduceIte]
  have hoff := off_add L r.lo (fun a => r.ext a - 1) h.lo_le
  have hin : L.inBox (fun a => r.lo a + (r.ext a - 1)) := fun a => by
    have := h.nonempty a; have := h.lo_le a; have := h.hi_le a
    unfold Region.ext; dsimp only; constructor <;> omega
  have := Layout.off_lt_localLen L _ hin
  simp only [regionWalk] at hoff ⊢
  omega

lemma sideBound_payload (L : Layout (n + 1)) (r : Region (n + 1)) (len : ℕ) (hlen : r.size ≤ len) :
    SideBound true (regionWalk L r) len := by
  simp only [SideBound, ↓reduceIte]; rw [regionWalk_size]; exact hlen

lemma writesInj_payload (w : Walk n) : WritesInj true w w := by
  intro p i p' i' _ hi _ hi' heq
  simp only [sideIdx, ↓reduceIte, payloadStart_eq] at heq
  have hpos : 0 < w.runLen := by omega
  have h1 := congrArg (· / w.runLen) heq
  have h2 := congrArg (· % w.runLen) heq
  simp only [Nat.mul_comm _ w.runLen, Nat.mul_add_div hpos, Nat.div_eq_of_lt hi, Nat.div_eq_of_lt hi',
    Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hi', Nat.add_zero] at h1 h2
  exact ⟨h1, h2⟩

lemma writesInj_storage {L : Layout (n + 1)} {r : Region (n + 1)} (h : Preflight L r)
    (ws : Walk n) (hext : ws.extent = r.ext) : WritesInj false ws (regionWalk L r) := by
  intro p i p' i' hp hi hp' hi' heq
  have hOL : ws.outerLen = (regionWalk L r).outerLen := by
    simp [Walk.outerLen, Walk.outerExt, hext, regionWalk]
  have hRL : ws.runLen = (regionWalk L r).runLen := by simp [Walk.runLen, hext, regionWalk]
  rw [hOL] at hp hp'; rw [hRL] at hi hi'
  simp only [sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq] at heq
  rw [cursorAt_off h p i hp hi, cursorAt_off h p' i' hp' hi'] at heq
  exact storage_inj h hp hi hp' hi' heq

/-- The destination after the lanes, slot by slot: each lane's slot holds its source value and
every slot no lane writes keeps the destination's. -/
lemma laneWrites_get {T : Type} (sp dp : Bool) (ws wd : Walk n) (src dst : List T)
    (hinj : WritesInj dp ws wd) (hbS : SideBound sp ws src.length)
    (hbD : SideBound dp wd dst.length) (hol : wd.outerLen = ws.outerLen)
    (hrl : wd.runLen = ws.runLen) :
    (∀ p < ws.outerLen, ∀ i < ws.runLen,
      (writeAll src dst (laneWrites sp ws dp wd))[sideIdx dp wd p i]? = src[sideIdx sp ws p i]?) ∧
    ∀ x, (∀ p < ws.outerLen, ∀ i < ws.runLen, x ≠ sideIdx dp wd p i) →
      (writeAll src dst (laneWrites sp ws dp wd))[x]? = dst[x]? := by
  have hmem : ∀ q ∈ laneWrites sp ws dp wd, ∃ p < ws.outerLen, ∃ i < ws.runLen,
      q = (sideIdx sp ws p i, sideIdx dp wd p i) := by
    intro q hq
    simp only [laneWrites, List.mem_flatMap, List.mem_range, List.mem_map] at hq
    obtain ⟨p, hp, i, hi, rfl⟩ := hq
    exact ⟨p, hp, i, hi, rfl⟩
  obtain ⟨h1, h2⟩ := writeAll_nodup_get src dst _ (laneWrites_snd_nodup sp dp ws wd hinj)
    fun q hq => by
      obtain ⟨p, hp, i, hi, rfl⟩ := hmem q hq
      exact ⟨sideIdx_lt sp ws _ hbS p i hp hi, sideIdx_lt dp wd _ hbD p i (by omega) (by omega)⟩
  refine ⟨fun p hp i hi => h1 (sideIdx sp ws p i, sideIdx dp wd p i) ?_, fun x hx => h2 x fun hm => ?_⟩
  · simp only [laneWrites, List.mem_flatMap, List.mem_range, List.mem_map]
    exact ⟨p, hp, i, hi, rfl⟩
  · simp only [List.mem_map] at hm
    obtain ⟨q, hq, rfl⟩ := hm
    obtain ⟨p, hp, i, hi, rfl⟩ := hmem q hq
    exact hx p hp i hi rfl

end RegionWalks

/-! ## Coverage finals (#445, 6b2b) -/

section Finals

open PencilSpec.Algorithm.Array.TransposeDistributed

variable {n : ℕ}

/-- **`copy_region_payload` runs the walk's lanes.** On the walk `build_region_walk` returns for a
preflighted region (`RegionWalk::start`, `stride`, `extent`, `outer_len`, `run_stride`; zero
counters), `copy_region` packs (`b = true`: storage to payload) or unpacks (`b = false`) every lane
`i` of every run `p`: the storage side is `runIndex` at the run offset of `Walk.cursorAt p`, the
payload side is `payloadStart p + i`. It returns `Ok`, and slots that no lane writes keep their
values. -/
theorem copy_region_lanes_final (b : Bool) (L : Layout (n + 1)) (r : Region (n + 1))
    (h : Preflight L r) (hmax : L.localLen ≤ Usize.max)
    (extent stride sc dc : Slice Std.Usize) (outer_len start rs : Std.Usize) (src dst : Slice T)
    (he : vals extent = List.ofFn (regionWalk L r).extent)
    (hs : vals stride = List.ofFn (regionWalk L r).stride)
    (hst : start.val = (regionWalk L r).start) (hrs : rs.val = (regionWalk L r).runStride)
    (hol : outer_len.val = (regionWalk L r).outerLen)
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hsrc : (if b then L.localLen else r.size) ≤ src.length)
    (hdst : (if b then r.size else L.localLen) ≤ dst.length) :
    ∃ c1 c2 dst', copy_region inst extent outer_len (!b) start rs stride sc b start rs stride dc
        src dst = ok (.Ok (), c1, c2, dst') ∧
      (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
        dst'.val[if b then payloadStart (regionWalk L r).runLen p + i
            else runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i]? =
          src.val[if b then runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i
            else payloadStart (regionWalk L r).runLen p + i]?) ∧
      ∀ x, (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
          x ≠ if b then payloadStart (regionWalk L r).runLen p + i
            else runIndex (regionWalk L r).runStride ((regionWalk L r).cursorAt p).offset i) →
        dst'.val[x]? = dst.val[x]? := by
  have hsize : (regionWalk L r).outerLen * (regionWalk L r).runLen ≤ Usize.max := by
    rw [regionWalk_size]; exact le_trans (preflight_size_le h) hmax
  have hbS : SideBound (!b) (regionWalk L r) src.length := by
    cases b
    · exact sideBound_payload L r _ (by simpa using hsrc)
    · exact sideBound_storage h _ (by simpa using hsrc)
  have hbD : SideBound b (regionWalk L r) dst.length := by
    cases b
    · exact sideBound_storage h _ (by simpa using hdst)
    · exact sideBound_payload L r _ (by simpa using hdst)
  have hinj : WritesInj b (regionWalk L r) (regionWalk L r) := by
    cases b
    · exact writesInj_storage h _ rfl
    · exact writesInj_payload _
  obtain ⟨⟨res, c1, c2, dst'⟩, hrun, hres, hv⟩ := wp_spec_to_exists
    (copy_region_spec (inst := inst) (!b) b (regionWalk L r) (regionWalk L r) rfl h.ext_pos extent
      stride stride sc dc outer_len start rs start rs src dst he hol hs hs hst hst hrs hrs hcS hcD
      hzS hzD hbS hbD hinj hsize)
  dsimp only at hres hv
  subst hres
  obtain ⟨g1, g2⟩ := laneWrites_get (!b) b _ _ src.val dst.val hinj hbS hbD rfl rfl
  refine ⟨c1, c2, dst', hrun, fun p hp i hi => ?_, fun x hx => ?_⟩
  · have := g1 p hp i hi
    rw [← hv] at this
    cases b <;> simpa only [sideIdx, Bool.not_false, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      using this
  · rw [hv]
    exact g2 x fun p hp i hi => by have := hx p hp i hi; cases b <;> simpa [sideIdx] using this

/-- **`copy_region_payload` copies along `payloadCopy`.** The same copy as
`copy_region_lanes_final`, stated with the model's lane pairs: lane `i` of run `p` reads
`(payloadCopy w b p i).1` and writes `(payloadCopy w b p i).2`; other slots are untouched. -/
theorem copy_region_payloadCopy_final (b : Bool) (L : Layout (n + 1)) (r : Region (n + 1))
    (h : Preflight L r) (hmax : L.localLen ≤ Usize.max)
    (extent stride sc dc : Slice Std.Usize) (outer_len start rs : Std.Usize) (src dst : Slice T)
    (he : vals extent = List.ofFn (regionWalk L r).extent)
    (hs : vals stride = List.ofFn (regionWalk L r).stride)
    (hst : start.val = (regionWalk L r).start) (hrs : rs.val = (regionWalk L r).runStride)
    (hol : outer_len.val = (regionWalk L r).outerLen)
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hsrc : (if b then L.localLen else r.size) ≤ src.length)
    (hdst : (if b then r.size else L.localLen) ≤ dst.length) :
    ∃ c1 c2 dst', copy_region inst extent outer_len (!b) start rs stride sc b start rs stride dc
        src dst = ok (.Ok (), c1, c2, dst') ∧
      (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
        dst'.val[(payloadCopy (regionWalk L r) b p i).2]? =
          src.val[(payloadCopy (regionWalk L r) b p i).1]?) ∧
      ∀ x, (∀ p < (regionWalk L r).outerLen, ∀ i < (regionWalk L r).runLen,
          x ≠ (payloadCopy (regionWalk L r) b p i).2) → dst'.val[x]? = dst.val[x]? := by
  obtain ⟨c1, c2, dst', hrun, h1, h2⟩ := copy_region_lanes_final (inst := inst) b L r h hmax extent
    stride sc dc outer_len start rs src dst he hs hst hrs hol hcS hcD hzS hzD hsrc hdst
  refine ⟨c1, c2, dst', hrun, fun p hp i hi => ?_, fun x hx => h2 x fun p hp i hi => ?_⟩
  · have := h1 p hp i hi; cases b <;> simpa [payloadCopy] using this
  · have := hx p hp i hi; cases b <;> simpa [payloadCopy] using this

/-- **`copy_region_between` copies along `betweenCopy`.** For two layouts that both contain the
preflighted region `r` and the walks `build_region_walk` returns for them, `copy_region` (neither
side packed) copies every lane `i` of every run `p` from `(betweenCopy ws wd p i).1` in the source
storage to `(betweenCopy ws wd p i).2` in the destination storage, returns `Ok`, and leaves every
other destination slot untouched. -/
theorem copy_region_betweenCopy_final (Ls Ld : Layout (n + 1)) (r : Region (n + 1))
    (hs : Preflight Ls r) (hd : Preflight Ld r) (hmax : Ls.localLen ≤ Usize.max)
    (extent sstride dstride sc dc : Slice Std.Usize) (outer_len sstart srs dstart drs : Std.Usize)
    (src dst : Slice T)
    (he : vals extent = List.ofFn (regionWalk Ls r).extent)
    (hsS : vals sstride = List.ofFn (regionWalk Ls r).stride)
    (hsD : vals dstride = List.ofFn (regionWalk Ld r).stride)
    (hstS : sstart.val = (regionWalk Ls r).start) (hstD : dstart.val = (regionWalk Ld r).start)
    (hrsS : srs.val = (regionWalk Ls r).runStride) (hrsD : drs.val = (regionWalk Ld r).runStride)
    (hol : outer_len.val = (regionWalk Ls r).outerLen)
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ j : Fin n, (vals sc)[j.val + 1]! = 0) (hzD : ∀ j : Fin n, (vals dc)[j.val + 1]! = 0)
    (hsrc : Ls.localLen ≤ src.length) (hdst : Ld.localLen ≤ dst.length) :
    ∃ c1 c2 dst', copy_region inst extent outer_len false sstart srs sstride sc false dstart drs
        dstride dc src dst = ok (.Ok (), c1, c2, dst') ∧
      (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
        dst'.val[(betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).2]? =
          src.val[(betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).1]?) ∧
      ∀ x, (∀ p < (regionWalk Ls r).outerLen, ∀ i < (regionWalk Ls r).runLen,
          x ≠ (betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i).2) →
        dst'.val[x]? = dst.val[x]? := by
  have hsize : (regionWalk Ls r).outerLen * (regionWalk Ls r).runLen ≤ Usize.max := by
    rw [regionWalk_size]; exact le_trans (preflight_size_le hs) hmax
  have hbS := sideBound_storage hs _ hsrc
  have hbD := sideBound_storage hd _ hdst
  have hinj : WritesInj false (regionWalk Ls r) (regionWalk Ld r) := writesInj_storage hd _ rfl
  obtain ⟨⟨res, c1, c2, dst'⟩, hrun, hres, hv⟩ := wp_spec_to_exists
    (copy_region_spec (inst := inst) false false (regionWalk Ls r) (regionWalk Ld r) rfl hs.ext_pos
      extent sstride dstride sc dc outer_len sstart srs dstart drs src dst he hol hsS hsD hstS hstD
      hrsS hrsD hcS hcD hzS hzD hbS hbD hinj hsize)
  dsimp only at hres hv
  subst hres
  obtain ⟨g1, g2⟩ := laneWrites_get false false _ _ src.val dst.val hinj hbS hbD rfl rfl
  have hbc : ∀ p i, betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i =
      (sideIdx false (regionWalk Ls r) p i, sideIdx false (regionWalk Ld r) p i) := fun p i => by
    simp only [betweenCopy, sideIdx, Bool.false_eq_true, ↓reduceIte, runIndex_eq]
    split <;> simp_all
  refine ⟨c1, c2, dst', hrun, fun p hp i hi => ?_, fun x hx => ?_⟩
  · rw [hbc, hv]; exact g1 p hp i hi
  · rw [hv]
    exact g2 x fun p hp i hi => by have := hx p hp i hi; rwa [hbc] at this

end Finals

end PencilSpec.Impl.Array.Transpose.RegionCopy
