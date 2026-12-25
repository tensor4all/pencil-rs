import Aeneas
import PencilSpec.Spec.IoPersistence
import PencilSpec.Algorithm.IoFormat
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Rust-to-Algorithm-to-Spec refinement for the `pencil-io` schema kernel

Connects the Aeneas extraction of `crates/pencil-io/src/schema_kernel.rs` to
`Algorithm.IoFormat` and `Spec.IoPersistence`. Every theorem holds for both 32-bit and
64-bit `usize` and proves the outer Aeneas `ok` (no panic, no overflow):
- `commit_state_exhaustive`: the commit word splits `u64` into the commit marker, the
  incomplete marker and every other value, and readers accept only the commit marker.
- `combined_rank_in_range_iff`: the rank bound `rank + extra_rank ≤ 1024`, with a `u64`
  overflow rejected.
- `same_extents_iff`: stored `u64` extents equal the expected `usize` extents.
- `check_writer_grid_refines_both_backends`: the MPI v1 `Overflow`/`Invalid` split and the
  HDF5 acceptance rule.
- `native_axis_slot_bijection_reverse`: native positions enumerate `(global ++ extra).reverse`,
  the order of `mpiSubarrayDims` and HDF5 native dataspaces.
-/

namespace PencilSpec.Impl.SchemaKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.IoPersistence PencilSpec.Algorithm.IoFormat
open PencilSpec.Impl.SchemaKernel
open PencilSpec.Impl.RefinementCommon

/-! ## Commit marker -/

/-- The `Spec.IoPersistence` marker a kernel commit state stands for. -/
def marker : CommitStateKernel → Marker
  | .Complete => .committed
  | .Incomplete => .incomplete
  | .Invalid => .invalid

private lemma commit_marker_val : COMMIT_MARKER.val = 0x434f_4d4d_4954_5445 := by
  simp [COMMIT_MARKER]

private lemma incomplete_marker_val : INCOMPLETE_MARKER.val = 0x494e_434f_4d50_4c45 := by
  simp [INCOMPLETE_MARKER]

/-- `commit_state` partitions `u64` exactly into the commit marker, the incomplete marker
and every other value, and every reader of `CommitContract` accepts a stored word (no
failure) exactly when it is the commit marker. -/
theorem commit_state_exhaustive (value : Std.U64) :
    (commit_state value = ok .Complete ↔ value.val = 0x434f_4d4d_4954_5445) ∧
    (commit_state value = ok .Incomplete ↔ value.val = 0x494e_434f_4d50_4c45) ∧
    (commit_state value = ok .Invalid ↔
      value.val ≠ 0x434f_4d4d_4954_5445 ∧ value.val ≠ 0x494e_434f_4d50_4c45) ∧
    ∀ reader : Reader, ∃ s, commit_state value = ok s ∧
      (CommitContract reader (marker s) none ↔ value.val = 0x434f_4d4d_4954_5445) := by
  have hci : (0x434f_4d4d_4954_5445 : ℕ) ≠ 0x494e_434f_4d50_4c45 := by norm_num
  have hok : ∀ s, (s = .Complete ↔ value.val = 0x434f_4d4d_4954_5445) →
      ∀ reader : Reader, CommitContract reader (marker s) none ↔ value.val = 0x434f_4d4d_4954_5445 := by
    intro s hs reader; cases reader <;> cases s <;> simp_all [CommitContract, marker]
  unfold commit_state
  by_cases hc : value.val = 0x434f_4d4d_4954_5445
  · simp only [eq_true ((u64_eq_iff value COMMIT_MARKER).2 (by rw [hc, commit_marker_val])), ↓reduceIte]
    exact ⟨by simp [hc], by simp [hc, hci], by simp [hc], fun r => ⟨_, rfl, hok _ (by simp [hc]) r⟩⟩
  · simp only [eq_false (fun h : value = COMMIT_MARKER => hc (by rw [h, commit_marker_val])), ↓reduceIte]
    by_cases hi : value.val = 0x494e_434f_4d50_4c45
    · simp only [eq_true ((u64_eq_iff value INCOMPLETE_MARKER).2 (by rw [hi, incomplete_marker_val])), ↓reduceIte]
      exact ⟨by simp [hc], by simp [hi], by simp [hi], fun r => ⟨_, rfl, hok _ (by simp [hc]) r⟩⟩
    · simp only [eq_false (fun h : value = INCOMPLETE_MARKER => hi (by rw [h, incomplete_marker_val])), ↓reduceIte]
      exact ⟨by simp [hc], by simp [hi], by simp [hc, hi], fun r => ⟨_, rfl, hok _ (by simp [hc]) r⟩⟩

/-! ## Rank bounds -/

private lemma rank_in_range_eq (rank : Std.U64) :
    rank_in_range rank = ok (decide (rank.val ≤ 1024)) := by
  unfold rank_in_range
  simp [lift, MAX_PROTOCOL_RANK]

/-- The combined rank bound: `rank_in_range r` holds exactly for `r ≤ 1024`, and
`combined_rank_in_range r e` holds exactly for `r + e ≤ 1024`, so a `u64` overflow of
`r + e` is rejected. -/
theorem combined_rank_in_range_iff (rank extra_rank : Std.U64) :
    rank_in_range rank = ok (decide (rank.val ≤ 1024)) ∧
    combined_rank_in_range rank extra_rank = ok (decide (rank.val + extra_rank.val ≤ 1024)) ∧
    (combined_rank_in_range rank extra_rank = ok true ↔ rank.val + extra_rank.val ≤ 1024) := by
  have hc : combined_rank_in_range rank extra_rank =
      ok (decide (rank.val + extra_rank.val ≤ 1024)) := by
    unfold combined_rank_in_range
    have hchk := U64.checked_add_bv_spec rank extra_rank
    cases ho : U64.checked_add rank extra_rank with
    | none =>
      rw [ho, u64_max_eq] at hchk
      simp [lift]
      omega
    | some total =>
      rw [ho] at hchk
      simp [lift, rank_in_range_eq, hchk.2.1]
  refine ⟨rank_in_range_eq rank, hc, ?_⟩
  rw [hc]
  simp

/-! ## Extent comparison -/

private lemma same_extents_loop_spec (stored : Slice Std.U64) (expected : Slice Std.Usize)
    (hlen : stored.length = expected.length) :
    same_extents_loop stored expected 0#usize ⦃ b =>
      b = decide (stored.val.map (·.val) = expected.val.map (·.val)) ⦄ := by
  wp_slice_loop' same_extents_loop body same_extents_loop.body
    measure (fun a : Std.Usize => stored.length - a.val)
    inv (fun a => a.val ≤ stored.length ∧
      ∀ i (hi : i < a.val) (h1 : i < stored.length) (h2 : i < expected.length),
        stored.val[i].val = expected.val[i].val)
    as a ⟨ha, hpre⟩ if hlt | hge
  · have hlt2 : a.val < expected.length := hlen ▸ hlt
    wp_idx stored a as x hx
    wp_idx expected a as y hy
    wp_bind (lift_wp _) => z hz
    have hzv : z.val = y.val := by rw [← hz, cast_u64_val]
    by_cases hne : x.val = z.val
    · simp only [u64_bne_false hne, Bool.false_eq_true, ↓reduceIte]
      wp_step_i stored a as a1 ha1'
      wp_ok; refine ⟨⟨by omega, fun i hi h1 h2 => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 (ha1' ▸ hi) with hi | hi
      · exact hpre i hi h1 h2
      · subst hi hx hy; rw [hne, hzv]
    · simp only [u64_bne_true hne, ↓reduceIte, WP.spec_ok]
      refine (decide_eq_false fun heq => hne ?_).symm
      have hat := congrArg (·[a.val]?) heq
      simp only [List.getElem?_map, List.getElem?_eq_getElem hlt,
        List.getElem?_eq_getElem hlt2, Option.map_some, Option.some.injEq] at hat
      subst hx hy; rw [hat, hzv]
  · wp_ok
    symm; simp only [decide_eq_true_eq]
    apply List.ext_getElem (by simp [hlen])
    intro i h1 h2
    simp only [List.length_map, Slice.length] at h1 h2 hge
    simpa using hpre i (by omega) h1 h2
  · exact ⟨by simp, fun i hi => absurd hi (by simp)⟩

/-- `same_extents` holds exactly when the stored `u64` extents equal the expected `usize`
extents as natural numbers; a `usize` never truncates when widened to `u64`. -/
theorem same_extents_iff (stored : Slice Std.U64) (expected : Slice Std.Usize) :
    same_extents stored expected =
      ok (decide (stored.val.map (·.val) = expected.val.map (·.val))) ∧
    (same_extents stored expected = ok true ↔
      stored.val.map (·.val) = expected.val.map (·.val)) := by
  have h : same_extents stored expected =
      ok (decide (stored.val.map (·.val) = expected.val.map (·.val))) := by
    unfold same_extents
    by_cases hlen : stored.length = expected.length
    · obtain ⟨v, hv, hP⟩ := wp_spec_to_exists (same_extents_loop_spec stored expected hlen)
      simp [slice_len_eq_false hlen, hv, hP]
    · simp only [slice_len_ne_true hlen, ↓reduceIte, Result.ok.injEq]
      exact (decide_eq_false fun e => hlen (by simpa using congrArg List.length e)).symm
  exact ⟨h, by rw [h]; simp⟩

/-! ## Writer grid -/

private lemma left_product_fits_spec (values : Slice Std.U64) :
    left_product_fits values ⦃ b =>
      b = (checkedPrefix U64.max 1 (values.val.map (·.val))).isSome ⦄ := by
  wp_slice_loop left_product_fits left_product_fits_loop body left_product_fits_loop.body
    measure (fun st : Std.U64 × Std.Usize => values.length - st.2.val)
    inv (fun st => st.2.val ≤ values.length ∧
      checkedPrefix U64.max 1 (values.val.map (·.val)) =
        checkedPrefix U64.max st.1.val ((values.val.map (·.val)).drop st.2.val))
    as ⟨p, a⟩ ⟨ha, hp⟩ if hlt | hge
  · wp_idx values a as x hx
    have hdrop := hx ▸ slice_map_drop values (·.val) a.val hlt
    wp_u64_checked_mul hchk | next hnext hle
    · wp_ok (by rw [hp, hdrop]; simp [checkedPrefix, not_le.2 hchk])
    · wp_step_i values a as a1 ha1'
      wp_ok ⟨⟨by omega, by rw [hp, hdrop]; simp [checkedPrefix, hle, ha1', hnext]⟩, by omega⟩
  · wp_ok (by rw [hp, slice_map_drop_eq_nil values _ hge]; simp [checkedPrefix])

private lemma all_positive_spec (values : Slice Std.U64) :
    all_positive values ⦃ b => b = decide (∀ v ∈ values.val.map (·.val), 0 < v) ⦄ := by
  wp_slice_loop all_positive all_positive_loop body all_positive_loop.body
    measure (fun a : Std.Usize => values.length - a.val)
    inv (fun a => a.val ≤ values.length ∧ ∀ y ∈ values.val.take a.val, y.val ≠ 0)
    as a ⟨ha, hpre⟩ if hlt | hge
  · wp_idx values a as x hx
    by_cases hz : x.val = 0
    · simp only [(u64_eq_zero_iff x).2 hz, ↓reduceIte, WP.spec_ok]
      refine (decide_eq_false fun hall => ?_).symm
      exact Nat.ne_of_gt (hall _ (List.mem_map.2 ⟨x, hx ▸ List.getElem_mem hlt, rfl⟩)) hz
    · simp only [mt (u64_eq_zero_iff x).1 hz, ↓reduceIte]
      wp_step_i values a as a1 ha1'
      wp_ok; refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [ha1', List.take_add_one, List.getElem?_eq_getElem hlt]
      intro y hy; rcases List.mem_append.1 hy with hy | hy
      · exact hpre y hy
      · simp at hy; exact hy ▸ hx ▸ hz
  · rw [slice_take_eq_self values hge] at hpre
    wp_ok (decide_eq_true fun _ h => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 h; exact Nat.pos_of_ne_zero (hpre y hy)).symm

private lemma checkedPrefix_pos {g : List ℕ} (hz : 0 ∉ g) :
    checkedPrefix U64.max 1 g = if g.prod ≤ U64.max then some g.prod else none := by
  have h := elementCountImpl_refines_spec u64_max_pos g
  unfold ZeroFirstCheckedProductSpec elementCountImpl at h
  simpa [hz] using h

private lemma check_writer_grid_spec (grid : Slice Std.U64) (spatial_rank : Std.Usize) :
    check_writer_grid grid spatial_rank ⦃ res =>
      res = if (checkedPrefix U64.max 1 (grid.val.map (·.val))).isSome then
        (if grid.val ≠ [] ∧ grid.length ≤ spatial_rank.val ∧
            ∀ v ∈ grid.val.map (·.val), 0 < v then .Ok () else .Err .Invalid)
      else .Err .Overflow ⦄ := by
  unfold check_writer_grid
  wp_bind (left_product_fits_spec grid) => b hb
  cases hf : (checkedPrefix U64.max 1 (grid.val.map (·.val))).isSome
  · simp [hb, hf, WP.spec_ok]
  · simp only [hb, hf, ↓reduceIte]
    wp_bind (core.slice.Slice.is_empty_spec grid) => e he
    by_cases hemp : grid.val = []
    · simp [show e = true by simpa [hemp] using he, hemp, WP.spec_ok]
    · have hef : e = false := Bool.eq_false_iff.2 fun h =>
        hemp (List.eq_nil_of_length_eq_zero (by simpa [h] using he))
      simp only [hef, Bool.false_eq_true, ↓reduceIte]
      by_cases hr : grid.length ≤ spatial_rank.val
      · simp only [show ¬ Slice.len grid > spatial_rank by
          simp [gt_iff_lt, UScalar.lt_equiv, not_lt]; exact hr, ↓reduceIte]
        wp_bind (all_positive_spec grid) => p hp
        cases hpos : decide (∀ v ∈ grid.val.map (·.val), 0 < v)
        · simp [hp, show ¬ ∀ a ∈ grid.val, 0 < a.val by simpa using hpos]
        · have hc : grid.val ≠ [] ∧ grid.length ≤ spatial_rank.val ∧
              ∀ v ∈ grid.val.map (·.val), 0 < v := ⟨hemp, hr, of_decide_eq_true hpos⟩
          simp only [eq_true hc, ↓reduceIte, hp, hpos, WP.spec_ok]
      · have hgt : Slice.len grid > spatial_rank := by
          simp only [gt_iff_lt, UScalar.lt_equiv, Slice.len_val]; omega
        simp [hgt, hr]

/-- The writer-grid check refines both backends. MPI v1 (`mpi_io.rs`) reports `Overflow`
exactly when the left-to-right checked `u64` product (`Algorithm.IoFormat.checkedPrefix`,
which also overflows before a later zero) fails, and `Invalid` exactly when that product
fits but the grid is empty, longer than the spatial rank, or has a zero extent. HDF5
(`hdf5_schema.rs`) accepts exactly the non-empty, rank-bounded, positive grids whose
product satisfies `Spec.IoPersistence.ZeroFirstCheckedProductSpec` at `u64::MAX`. -/
theorem check_writer_grid_refines_both_backends (grid : Slice Std.U64)
    (spatial_rank : Std.Usize) :
    ∃ res, check_writer_grid grid spatial_rank = ok res ∧
      (res = .Err .Overflow ↔ checkedPrefix U64.max 1 (grid.val.map (·.val)) = none) ∧
      (res = .Err .Invalid ↔ (checkedPrefix U64.max 1 (grid.val.map (·.val))).isSome ∧
        ¬ (grid.val ≠ [] ∧ grid.length ≤ spatial_rank.val ∧
          ∀ v ∈ grid.val.map (·.val), 0 < v)) ∧
      (res = .Ok () ↔ grid.val ≠ [] ∧ grid.length ≤ spatial_rank.val ∧
        (∀ v ∈ grid.val.map (·.val), 0 < v) ∧
        ZeroFirstCheckedProductSpec U64.max (grid.val.map (·.val))
          (some (grid.val.map (·.val)).prod)) := by
  obtain ⟨res, hres, hP⟩ := wp_spec_to_exists (check_writer_grid_spec grid spatial_rank)
  refine ⟨res, hres, ?_⟩
  subst hP
  have hzf : (∀ v ∈ grid.val.map (·.val), 0 < v) →
      (ZeroFirstCheckedProductSpec U64.max (grid.val.map (·.val))
        (some (grid.val.map (·.val)).prod) ↔
        (checkedPrefix U64.max 1 (grid.val.map (·.val))).isSome) := by
    intro hpos
    have hz : 0 ∉ grid.val.map (·.val) := fun h => Nat.lt_irrefl 0 (hpos 0 h)
    rw [checkedPrefix_pos hz]
    unfold ZeroFirstCheckedProductSpec
    by_cases h : (grid.val.map (·.val)).prod ≤ U64.max <;> simp [hz, h]
  cases hf : (checkedPrefix U64.max 1 (grid.val.map (·.val))).isSome
  · have hn : checkedPrefix U64.max 1 (grid.val.map (·.val)) = none := by simpa using hf
    refine ⟨by simp [hn], by simp, ?_⟩
    simp only [Bool.false_eq_true, ↓reduceIte, reduceCtorEq, false_iff, not_and]
    exact fun _ _ hpos hz => by simpa [hf] using (hzf hpos).1 hz
  · have hn : checkedPrefix U64.max 1 (grid.val.map (·.val)) ≠ none := by
      simpa [Option.isSome_iff_ne_none] using hf
    by_cases hc : grid.val ≠ [] ∧ grid.length ≤ spatial_rank.val ∧
        ∀ v ∈ grid.val.map (·.val), 0 < v
    · simp only [eq_true hc, ↓reduceIte]
      exact ⟨by simp [hn], by simp, by simp only [true_iff]; exact ⟨hc.1, hc.2.1, hc.2.2, (hzf hc.2.2).2 hf⟩⟩
    · simp only [eq_false hc, ↓reduceIte]
      exact ⟨by simp [hn], by simp, by simp only [reduceCtorEq, false_iff]; exact fun h => hc ⟨h.1, h.2.1, h.2.2.1⟩⟩

/-! ## Reversed logical-axis mapping -/

/-- The index of a slot in the logical `[spatial..., extra...]` axis list. -/
def logicalIndex (spatialRank : ℕ) : NativeAxisSlot → ℕ
  | .Spatial axis => axis.val
  | .Extra axis => spatialRank + axis.val

/-- The extent a slot selects from the spatial and extra axis lists. -/
def slotExtent {α : Type} (global extra : List α) : NativeAxisSlot → Option α
  | .Spatial axis => global[axis.val]?
  | .Extra axis => extra[axis.val]?

private lemma native_axis_slot_spec (s e pos : Std.Usize) :
    native_axis_slot s e pos ⦃ o => match o with
      | none => Usize.max < s.val + e.val ∨ s.val + e.val ≤ pos.val
      | some slot => pos.val < s.val + e.val ∧ s.val + e.val ≤ Usize.max ∧
          (match slot with
            | .Spatial axis => axis.val < s.val
            | .Extra axis => axis.val < e.val) ∧
          logicalIndex s.val slot = s.val + e.val - 1 - pos.val ⦄ := by
  unfold native_axis_slot
  wp_checked_add' hchk | total htot hle
  · simp [WP.spec_ok, hchk]
  · by_cases hge : pos.val ≥ total.val
    · simp only [show pos ≥ total by simpa using hge, ↓reduceIte, WP.spec_ok]; omega
    · simp only [show ¬ pos ≥ total by simpa using hge, ↓reduceIte]
      wp_bind (Usize.sub_spec (x := total) (y := 1#usize) (by simp; omega)) => i hi
      wp_bind (Usize.sub_spec (x := i) (y := pos) (by simp at hi; omega)) => logical hl
      have hl' : logical.val = total.val - 1 - pos.val := by
        have : i.val = total.val - 1 := by simpa using hi.1
        rw [hl.1, this]
      wp_if_ult hsp | hsp
      · simp only [WP.spec_ok, logicalIndex]; omega
      · wp_bind (Usize.sub_spec (x := logical) (y := s) (by omega)) => a ha
        simp only [WP.spec_ok, logicalIndex]; have := ha.1; omega

/-- `native_axis_slot` is total. It returns `none` exactly when `spatial_rank + extra_rank`
overflows `usize` or `native_pos` is out of range. Otherwise native position `p` maps to
logical index `total - 1 - p`, an involution of `[0, total)`, so the map is a bijection
onto the valid slots, and the selected extents list `(global ++ extra).reverse`: the order
of `Algorithm.IoFormat.mpiSubarrayDims` (before its trailing width) and of HDF5 native
dataspaces. -/
theorem native_axis_slot_bijection_reverse {α : Type} (global extra : List α)
    (s e : Std.Usize) (hs : global.length = s.val) (he : extra.length = e.val) :
    (∀ pos : Std.Usize, ∃ o, native_axis_slot s e pos = ok o ∧
      (o = none ↔ Usize.max < s.val + e.val ∨ s.val + e.val ≤ pos.val)) ∧
    (s.val + e.val ≤ Usize.max → ∀ pos : Std.Usize, pos.val < s.val + e.val →
      ∃ slot, native_axis_slot s e pos = ok (some slot) ∧
        logicalIndex s.val slot = s.val + e.val - 1 - pos.val ∧
        logicalIndex s.val slot < s.val + e.val ∧
        slotExtent global extra slot = (global ++ extra).reverse[pos.val]?) ∧
    (∀ p q : Std.Usize, ∀ slot, native_axis_slot s e p = ok (some slot) →
      native_axis_slot s e q = ok (some slot) → p = q) := by
  have hspec := fun p => wp_spec_to_exists (native_axis_slot_spec s e p)
  refine ⟨fun pos => ?_, fun hfit pos hpos => ?_, fun p q slot hp hq => ?_⟩
  · obtain ⟨o, ho, hP⟩ := hspec pos
    exact ⟨o, ho, by cases o <;> [simpa using hP; (simp; omega)]⟩
  · obtain ⟨o, ho, hP⟩ := hspec pos
    cases o with
    | none => dsimp only at hP; omega
    | some slot =>
      obtain ⟨_, _, hbound, hidx⟩ := hP
      refine ⟨slot, ho, hidx, by omega, ?_⟩
      rw [List.getElem?_reverse (by simp; omega), List.length_append, hs, he, ← hidx]
      cases slot <;> simp only [logicalIndex, slotExtent] at hbound ⊢
      · rw [List.getElem?_append_left (by omega)]
      · rw [List.getElem?_append_right (by omega), hs, Nat.add_sub_cancel_left]
  · obtain ⟨_, ho, hP⟩ := hspec p; obtain ⟨_, ho', hP'⟩ := hspec q
    rw [hp, ok.injEq] at ho; rw [hq, ok.injEq] at ho'; subst ho ho'
    exact UScalar.eq_of_val_eq (by omega)

/-- On natural-number extents the native slots enumerate `mpiSubarrayDims global extra w`
up to its trailing element width. -/
theorem native_axis_slot_mpiSubarrayDims (global extra : List ℕ) (width : ℕ)
    (s e : Std.Usize) (hs : global.length = s.val) (he : extra.length = e.val)
    (hfit : s.val + e.val ≤ Usize.max) (pos : Std.Usize) (hpos : pos.val < s.val + e.val) :
    ∃ slot, native_axis_slot s e pos = ok (some slot) ∧
      slotExtent global extra slot = (mpiSubarrayDims global extra width)[pos.val]? := by
  obtain ⟨-, h, -⟩ := native_axis_slot_bijection_reverse global extra s e hs he
  obtain ⟨slot, hslot, -, -, hext⟩ := h hfit pos hpos
  refine ⟨slot, hslot, ?_⟩
  rw [hext, mpiSubarrayDims, List.getElem?_append_left (by simp; omega)]

end PencilSpec.Impl.SchemaKernelRefinement
