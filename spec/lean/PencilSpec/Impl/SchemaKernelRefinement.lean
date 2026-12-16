import Aeneas
import PencilSpec.Spec.IoPersistence
import PencilSpec.Algorithm.IoFormat
import PencilSpec.Impl.SchemaKernel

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

/-! ## WP helpers -/

private lemma wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma lift_wp {α : Type} (x : α) : lift x ⦃ y => x = y ⦄ := by
  simp [lift, WP.spec_ok]

private lemma u64_max_pos : 0 < U64.max := by
  simp only [U64.max, U64.numBits, UScalarTy.U64_numBits_eq]; norm_num

private lemma u64_max_eq : U64.max = 2 ^ 64 - 1 := by
  simp [U64.max, U64.numBits]

private lemma u64_val_le_max (x : Std.U64) : x.val ≤ U64.max := by
  have h : x.val < 2 ^ 64 := by simpa using x.hBounds
  simp only [U64.max, U64.numBits, UScalarTy.U64_numBits_eq]
  omega

private lemma usize_lt_two_pow_64 (x : Std.Usize) : x.val < 2 ^ 64 := by
  have h1 : x.val < 2 ^ System.Platform.numBits := x.hBounds
  cases System.Platform.numBits_eq with
  | inl h32 => rw [h32] at h1; omega
  | inr h64 => rw [h64] at h1; omega

private lemma usize_val_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma cast_u64_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  exact Nat.mod_eq_of_lt (by simpa using usize_lt_two_pow_64 x)

private lemma u64_eq_iff (x y : Std.U64) : x = y ↔ x.val = y.val :=
  ⟨fun h => h ▸ rfl, fun h => UScalar.eq_of_val_eq h⟩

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
  unfold commit_state
  by_cases hc : value.val = 0x434f_4d4d_4954_5445
  · have hc' : value = COMMIT_MARKER := (u64_eq_iff _ _).2 (by rw [hc, commit_marker_val])
    simp only [eq_true hc', ↓reduceIte]
    refine ⟨by simp [hc], by simp [hc, hci], by simp [hc], fun reader => ⟨_, rfl, ?_⟩⟩
    cases reader <;> simp [CommitContract, marker, hc]
  · have hc' : value ≠ COMMIT_MARKER := fun h => hc (by rw [h, commit_marker_val])
    simp only [eq_false hc', ↓reduceIte]
    by_cases hi : value.val = 0x494e_434f_4d50_4c45
    · have hi' : value = INCOMPLETE_MARKER :=
        (u64_eq_iff _ _).2 (by rw [hi, incomplete_marker_val])
      simp only [eq_true hi', ↓reduceIte]
      refine ⟨by simp [hc], by simp [hi], by simp [hi], fun reader => ⟨_, rfl, ?_⟩⟩
      cases reader <;> simp [CommitContract, marker, hc]
    · have hi' : value ≠ INCOMPLETE_MARKER := fun h => hi (by rw [h, incomplete_marker_val])
      simp only [eq_false hi', ↓reduceIte]
      refine ⟨by simp [hc], by simp [hi], by simp [hc, hi], fun reader => ⟨_, rfl, ?_⟩⟩
      cases reader <;> simp [CommitContract, marker, hc]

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
  unfold same_extents_loop
  apply loop.spec_decr_nat (measure := fun a : Std.Usize => stored.length - a.val)
    (inv := fun a => a.val ≤ stored.length ∧
      ∀ i (hi : i < a.val) (h1 : i < stored.length) (h2 : i < expected.length),
        stored.val[i].val = expected.val[i].val)
  · rintro a ⟨ha, hpre⟩
    unfold same_extents_loop.body
    by_cases hlt : a.val < stored.length
    · have hlt' : a < Slice.len stored := by simpa using hlt
      have hlt2 : a.val < expected.length := hlen ▸ hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec stored a hlt)
      intro x hx
      apply WP.spec_bind (Slice.index_usize_spec expected a hlt2)
      intro y hy
      apply WP.spec_bind (lift_wp _)
      intro z hz
      have hzv : z.val = y.val := by rw [← hz, cast_u64_val]
      by_cases hne : x.val = z.val
      · have : ¬ (x != z) = true := by simp [(u64_eq_iff x z).2 hne]
        simp only [this, Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq stored; have h2 : a.val < stored.val.length := hlt
              simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        refine ⟨⟨by omega, fun i hi h1 h2 => ?_⟩, by omega⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 (ha1' ▸ hi) with hi | hi
        · exact hpre i hi h1 h2
        · subst hi hx hy
          rw [hne, hzv]
      · have : (x != z) = true := by simp [(u64_eq_iff x z).not.2 hne]
        simp only [this, ↓reduceIte, WP.spec_ok]
        symm
        simp only [decide_eq_false_iff_not]
        intro heq
        have hat := congrArg (fun l => l[a.val]?) heq
        simp only [List.getElem?_map] at hat
        rw [List.getElem?_eq_getElem hlt, List.getElem?_eq_getElem hlt2] at hat
        simp only [Option.map_some, Option.some.injEq] at hat
        subst hx hy
        exact hne (by rw [hat, hzv])
    · have hge : ¬ a < Slice.len stored := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      symm
      simp only [decide_eq_true_eq]
      apply List.ext_getElem (by simp [hlen])
      intro i h1 h2
      simp only [List.getElem_map]
      have h3 : stored.val.length = stored.length := rfl
      have h4 : expected.val.length = expected.length := rfl
      simp only [List.length_map] at h1 h2
      exact hpre i (by omega) (by omega) (by omega)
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
    · have hne : ¬ (Slice.len stored != Slice.len expected) = true := by
        simp only [bne_iff_ne, ne_eq, Decidable.not_not]
        exact UScalar.eq_of_val_eq (by simpa using hlen)
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      obtain ⟨v, hv, hP⟩ := wp_spec_to_exists (same_extents_loop_spec stored expected hlen)
      rw [hv, hP]
    · have hne : (Slice.len stored != Slice.len expected) = true := by
        simp only [bne_iff_ne, ne_eq]
        intro h
        exact hlen (by simpa using congrArg UScalar.val h)
      simp only [hne, ↓reduceIte]
      congr 1
      symm
      simp only [decide_eq_false_iff_not]
      intro h
      exact hlen (by simpa using congrArg List.length h)
  exact ⟨h, by rw [h]; simp⟩

/-! ## Writer grid -/

private lemma left_product_fits_spec (values : Slice Std.U64) :
    left_product_fits values ⦃ b =>
      b = (checkedPrefix U64.max 1 (values.val.map (·.val))).isSome ⦄ := by
  unfold left_product_fits left_product_fits_loop
  apply loop.spec_decr_nat (measure := fun st : Std.U64 × Std.Usize => values.length - st.2.val)
    (inv := fun st => st.2.val ≤ values.length ∧
      checkedPrefix U64.max 1 (values.val.map (·.val)) =
        checkedPrefix U64.max st.1.val ((values.val.map (·.val)).drop st.2.val))
  · rintro ⟨p, a⟩ ⟨ha, hp⟩
    dsimp only at ha hp ⊢
    unfold left_product_fits_loop.body
    by_cases hlt : a.val < values.length
    · have hlt' : a < Slice.len values := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values a hlt)
      intro x hx
      apply WP.spec_bind (lift_wp _)
      intro o ho
      have hchk := U64.checked_mul_bv_spec p x
      rw [ho] at hchk
      have hlen : a.val < (values.val.map (·.val)).length := by simpa using hlt
      have hdrop : (values.val.map (·.val)).drop a.val =
          x.val :: (values.val.map (·.val)).drop (a.val + 1) := by
        rw [List.drop_eq_getElem_cons hlen, List.getElem_map, hx]
      cases o with
      | none =>
        simp only [WP.spec_ok]
        rw [hp, hdrop]
        simp [checkedPrefix, not_le.2 hchk]
      | some next =>
        obtain ⟨hle, hnext, _⟩ := hchk
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq values; have h2 : a.val < values.val.length := hlt
              simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hp, hdrop]
        simp only [checkedPrefix, hle, ↓reduceIte]
        rw [ha1', hnext]
    · have hge : ¬ a < Slice.len values := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hall : (values.val.map (·.val)).drop a.val = [] :=
        List.drop_of_length_le (by simp at *; omega)
      rw [hp, hall]
      simp [checkedPrefix]
  · exact ⟨by simp, by simp⟩

private lemma all_positive_spec (values : Slice Std.U64) :
    all_positive values ⦃ b => b = decide (∀ v ∈ values.val.map (·.val), 0 < v) ⦄ := by
  unfold all_positive all_positive_loop
  apply loop.spec_decr_nat (measure := fun a : Std.Usize => values.length - a.val)
    (inv := fun a => a.val ≤ values.length ∧ ∀ y ∈ values.val.take a.val, y.val ≠ 0)
  · rintro a ⟨ha, hpre⟩
    unfold all_positive_loop.body
    by_cases hlt : a.val < values.length
    · have hlt' : a < Slice.len values := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values a hlt)
      intro x hx
      by_cases hz : x.val = 0
      · simp only [(u64_eq_iff x 0#u64).2 hz, ↓reduceIte, WP.spec_ok]
        symm
        simp only [decide_eq_false_iff_not, List.mem_map, not_forall]
        exact ⟨x.val, ⟨x, hx ▸ List.getElem_mem hlt, rfl⟩, by omega⟩
      · simp only [mt (u64_eq_iff x 0#u64).1 hz, ↓reduceIte]
        apply WP.spec_bind (Usize.add_spec (x := a) (y := 1#usize)
          (by have h1 := Slice.length_ineq values; have h2 : a.val < values.val.length := hlt
              simp; omega))
        intro a1 ha1
        simp only [WP.spec_ok]
        have ha1' : a1.val = a.val + 1 := by simpa using ha1
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [ha1', List.take_add_one, List.getElem?_eq_getElem hlt]
        intro y hy
        rcases List.mem_append.1 hy with hy | hy
        · exact hpre y hy
        · simp only [Option.toList_some, List.mem_singleton] at hy
          exact hy ▸ hx ▸ hz
    · have hge : ¬ a < Slice.len values := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hall : values.val.take a.val = values.val := List.take_of_length_le (by simp at *; omega)
      rw [hall] at hpre
      symm
      simp only [decide_eq_true_eq, List.mem_map]
      rintro _ ⟨y, hy, rfl⟩
      exact Nat.pos_of_ne_zero (hpre y hy)
  · exact ⟨by simp, by simp⟩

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
  apply WP.spec_bind (left_product_fits_spec grid)
  intro b hb
  cases hf : (checkedPrefix U64.max 1 (grid.val.map (·.val))).isSome
  · simp [hb, hf, WP.spec_ok]
  · simp only [hb, hf, ↓reduceIte]
    apply WP.spec_bind (core.slice.Slice.is_empty_spec grid)
    intro e he
    by_cases hemp : grid.val = []
    · have : e = true := by simpa [hemp] using he
      simp [this, hemp, WP.spec_ok]
    · have : e = false := by
        cases e
        · rfl
        · have : grid.length = 0 := by simpa using he
          exact absurd (List.eq_nil_of_length_eq_zero this) hemp
      simp only [this, Bool.false_eq_true, ↓reduceIte]
      by_cases hr : grid.length ≤ spatial_rank.val
      · have hgt : ¬ Slice.len grid > spatial_rank := by
          simp only [gt_iff_lt, UScalar.lt_equiv, Slice.len_val, not_lt]; exact hr
        simp only [hgt, ↓reduceIte]
        apply WP.spec_bind (all_positive_spec grid)
        intro p hp
        cases hpos : decide (∀ v ∈ grid.val.map (·.val), 0 < v)
        · have : ¬ ∀ a ∈ grid.val, 0 < a.val := by simpa using hpos
          simp [hp, this]
        · have hc : grid.val ≠ [] ∧ grid.length ≤ spatial_rank.val ∧
              ∀ v ∈ grid.val.map (·.val), 0 < v := ⟨hemp, hr, of_decide_eq_true hpos⟩
          simp only [eq_true hc, ↓reduceIte, hp, hpos, WP.spec_ok]
      · have hgt : Slice.len grid > spatial_rank := by
          simp only [gt_iff_lt, UScalar.lt_equiv, Slice.len_val]; omega
        simp [hgt, hr, WP.spec_ok]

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
  · have hn : checkedPrefix U64.max 1 (grid.val.map (·.val)) = none := by
      simpa using hf
    refine ⟨by simp [hn], by simp, ?_⟩
    simp only [Bool.false_eq_true, ↓reduceIte, reduceCtorEq, false_iff, not_and]
    intro _ _ hpos hz
    simpa [hf] using (hzf hpos).1 hz
  · have hn : checkedPrefix U64.max 1 (grid.val.map (·.val)) ≠ none := by
      simpa [Option.isSome_iff_ne_none] using hf
    by_cases hc : grid.val ≠ [] ∧ grid.length ≤ spatial_rank.val ∧
        ∀ v ∈ grid.val.map (·.val), 0 < v
    · simp only [eq_true hc, ↓reduceIte]
      refine ⟨by simp [hn], by simp, ?_⟩
      simp only [true_iff]
      exact ⟨hc.1, hc.2.1, hc.2.2, (hzf hc.2.2).2 hf⟩
    · simp only [eq_false hc, ↓reduceIte]
      refine ⟨by simp [hn], ?_, ?_⟩
      · simp
      simp only [reduceCtorEq, false_iff]
      exact fun h => hc ⟨h.1, h.2.1, h.2.2.1⟩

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
  apply WP.spec_bind (lift_wp _)
  intro o ho
  have hchk := Usize.checked_add_bv_spec s e
  rw [ho] at hchk
  cases o with
  | none => simp [WP.spec_ok, hchk]
  | some total =>
    obtain ⟨hle, htot, _⟩ := hchk
    by_cases hge : pos.val ≥ total.val
    · have : pos ≥ total := by simpa using hge
      simp only [this, ↓reduceIte, WP.spec_ok]
      omega
    · have : ¬ pos ≥ total := by simpa using hge
      simp only [this, ↓reduceIte]
      apply WP.spec_bind (Usize.sub_spec (x := total) (y := 1#usize) (by simp; omega))
      intro i hi
      apply WP.spec_bind (Usize.sub_spec (x := i) (y := pos) (by simp at hi; omega))
      intro logical hl
      have hi' : i.val = total.val - 1 := by simpa using hi.1
      have hl' : logical.val = total.val - 1 - pos.val := by rw [hl.1, hi']
      by_cases hsp : logical.val < s.val
      · have : logical < s := by simpa using hsp
        simp only [this, ↓reduceIte, WP.spec_ok, logicalIndex]
        omega
      · have : ¬ logical < s := by simpa using hsp
        simp only [this, ↓reduceIte]
        apply WP.spec_bind (Usize.sub_spec (x := logical) (y := s) (by omega))
        intro a ha
        simp only [WP.spec_ok, logicalIndex]
        have ha' : a.val = logical.val - s.val := ha.1
        omega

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
  have hspec := native_axis_slot_spec s e
  refine ⟨fun pos => ?_, fun hfit pos hpos => ?_, fun p q slot hp hq => ?_⟩
  · obtain ⟨o, ho, hP⟩ := wp_spec_to_exists (hspec pos)
    refine ⟨o, ho, ?_⟩
    cases o with
    | none => simpa using hP
    | some slot => simp only [reduceCtorEq, false_iff, not_or, not_lt, not_le]; omega
  · obtain ⟨o, ho, hP⟩ := wp_spec_to_exists (hspec pos)
    cases o with
    | none => dsimp only at hP; omega
    | some slot =>
      obtain ⟨_, _, hbound, hidx⟩ := hP
      refine ⟨slot, ho, hidx, by omega, ?_⟩
      have hlen : pos.val < (global ++ extra).length := by simp; omega
      rw [List.getElem?_reverse hlen, List.length_append, hs, he, ← hidx]
      cases slot with
      | Spatial axis =>
        simp only [logicalIndex, slotExtent] at hbound ⊢
        rw [List.getElem?_append_left (by omega)]
      | Extra axis =>
        simp only [logicalIndex, slotExtent] at hbound ⊢
        rw [List.getElem?_append_right (by omega), hs, Nat.add_sub_cancel_left]
  · obtain ⟨o, ho, hP⟩ := wp_spec_to_exists (hspec p)
    obtain ⟨o', ho', hP'⟩ := wp_spec_to_exists (hspec q)
    rw [hp, ok.injEq] at ho
    rw [hq, ok.injEq] at ho'
    subst ho ho'
    obtain ⟨hp1, _, _, hpi⟩ := hP
    obtain ⟨hq1, _, _, hqi⟩ := hP'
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
