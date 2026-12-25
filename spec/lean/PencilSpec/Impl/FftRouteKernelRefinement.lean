import Aeneas
import PencilSpec.Spec.FftApi
import PencilSpec.Spec.DistributedFft
import PencilSpec.Algorithm.DistributedFftRoute
import PencilSpec.Algorithm.SpectrumValidation
import PencilSpec.Algorithm.FftCollectionProtocol.Model
import PencilSpec.Algorithm.R2rRequest
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon

/-!
# Rust-to-Algorithm-to-Spec refinement for `crates/pencil-fft/src/route_kernel.rs`

Connects the Aeneas extraction `PencilSpec.Impl.FftRouteKernel` to `Spec.FftApi`,
`Algorithm.DistributedFftRoute`, `Algorithm.SpectrumValidation`, `Algorithm.R2rRequest` and
`Algorithm.FftCollectionProtocol.Model`. Every theorem holds for 32-bit and 64-bit `usize`
and proves the outer Aeneas `ok` (no panic, no overflow) with exact results and slice
post-states:
- `resolve_axis_refines_spec`: `Spec.FftApi.resolveAxis`, plus rejection of every negative
  axis when `rank > isize::MAX`. `resolve_axes_into_first_error` gives the resolved prefix,
  the unchanged rest of `out`, the `seen` flags and the first failure in listed order
  (`listedScan`); `resolve_axes_into_refines_spec` is `Spec.FftApi.resolveAxes` when
  `rank ≤ isize::MAX`; wrong buffer lengths return `LengthMismatch` with both buffers unchanged.
- `half_spectrum_len_refines_spec` and `operation_word_refines_spec`, with
  `operation_word_injective_impl` from `Model.operationWord_injective`.
- `move_to_front_perm_spec` / `move_to_front_perm_refines_spec`: `moveToFrontPerm`.
  `route_step_decomp_spec` / `route_step_decomp_refines_routeStep`: one `routeStep` of
  `buildRouteOrdered`, failure included; `route_step_decomp_refines_spec` succeeds under the
  route invariants. `out` and `decomp` are unchanged on `Err`.
- `fold_dims_spec`, `fold_strides_spec`, `fold_len_spec`: left-to-right checked products
  (`checkedProd`, not zero first: `fold_len_left_to_right`) and separate `isize` range checks;
  `fold_dims_refines_foldDims` is `Algorithm.DistributedFftRoute.foldDims`.
- `endpoint_chunk_refines_spec`, `endpoint_chunk_caller_safe`: `chunkCount`, `chunkBatches`,
  and no caller overflow even at `batch_count = usize::MAX`.
- `parse_boundary_endpoint_layout_refines_spec`: exactly
  `Algorithm.SpectrumValidation.parseBoundaryEndpointLayout`; `_err_iff`, `_empty` and `_sound`
  spell out the error cases and the successful layout.
- `assign_r2r_kind_indices_spec` / `assign_dht_axes_spec`: `InvalidKinds`, then
  `InvalidAxisIndex`, with the output unchanged, or the exact per-axis kind index and flag.
  `assign_r2r_kind_indices_refines_r2rRequest` and `assign_dht_axes_refines_dhtRequest` compose
  them with `Algorithm.R2rRequest.r2rRequestValidate` (the `bindKinds` kind of every axis) and
  `dhtRequestValidate`; `checkedProd_eq_checkedFoldLen` ties `fold_len` to its `checkedFoldLen`.
-/

namespace PencilSpec.Impl.FftRouteKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon

/-! ## Helpers -/

/-- The values of a `usize` slice. -/
abbrev vals (s : Slice Std.Usize) : List ℕ := s.val.map (·.val)

/-- The values of a `usize` array. -/
abbrev avals {n : Std.Usize} (s : Std.Array Std.Usize n) : List ℕ := s.val.map (·.val)

private lemma platform : ∃ B : Int, Isize.max = B - 1 ∧ Isize.min = -B ∧
    (Usize.max : Int) = 2 * B - 1 ∧ (2 : Int) ^ (IScalarTy.Isize.numBits - 1) = B ∧
    (((2 : Nat) ^ UScalarTy.Usize.numBits : Nat) : Int) = 2 * B ∧ 2 ^ 31 ≤ B := by
  simp only [Isize.max, Isize.min, Usize.max, Isize.numBits, Usize.numBits,
    IScalarTy.Isize_numBits_eq, UScalarTy.Usize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; exact ⟨2 ^ 31, by norm_num⟩
  | inr h => rw [h]; exact ⟨2 ^ 63, by norm_num⟩

private lemma isize_checked_add_ok (x y : Std.Isize)
    (h : Isize.min ≤ x.val + y.val ∧ x.val + y.val ≤ Isize.max) :
    ∃ z, Isize.checked_add x y = some z ∧ z.val = x.val + y.val := by
  have hs := Isize.checked_add_bv_spec x y
  simp only [Isize.checked_add] at *
  split at hs
  · next z hz => exact ⟨z, hz, hs.2.2.1⟩
  · exact absurd h hs

theorem resolve_axis_refines_spec (rank : Std.Usize) (axis : Std.Isize) :
    ∃ r, resolve_axis rank axis = ok r ∧
      r.map (·.val) = if Isize.max < rank.val ∧ axis.val < 0 then none
        else (PencilSpec.Spec.FftApi.resolveAxis rank.val axis.val).map (·.val) := by
  obtain ⟨B, hImax, hImin, hUmax, hIb, hUb, hB⟩ := platform
  have hmax := hcast_isize_max
  have hab := axis.hBounds
  have hrb := rank.hBounds
  rw [hIb] at hab
  apply wp_spec_to_exists
  have hrb' : (rank.val : Int) < 2 * B := by rw [← hUb]; exact_mod_cast hrb
  unfold resolve_axis
  by_cases hneg : axis.val < 0
  · have h0 : axis < 0#isize := by rw [IScalar.lt_equiv]; simpa using hneg
    simp only [h0, ↓reduceIte, lift, bind_ok]
    by_cases hbig : Isize.max < rank.val
    · have : rank > IScalar.hcast .Usize core.num.Isize.MAX := by
        rw [gt_iff_lt, UScalar.lt_equiv]; omega
      simp only [this, ↓reduceIte, hbig, hneg, and_self, WP.spec_ok, Option.map_none]
    · have : ¬ rank > IScalar.hcast .Usize core.num.Isize.MAX := by
        rw [gt_iff_lt, UScalar.lt_equiv]; omega
      have hc := hcast_usize_isize rank (by omega)
      obtain ⟨z, hz, hzv⟩ := isize_checked_add_ok (UScalar.hcast .Isize rank) axis
        (by rw [hc]; constructor <;> omega)
      rw [hc] at hzv
      simp only [this, ↓reduceIte, hz, hbig, false_and, PencilSpec.Spec.FftApi.resolveAxis, hneg]
      by_cases hzn : z.val < 0
      · have : z < 0#isize := by rw [IScalar.lt_equiv]; simpa using hzn
        simp only [this, ↓reduceIte, WP.spec_ok]
        split <;> simp_all
        omega
      · have : ¬ z < 0#isize := by rw [IScalar.lt_equiv]; simpa using hzn
        have hzc := hcast_isize_usize z (by omega)
        by_cases hge : (rank.val : Int) ≤ z.val
        · have : IScalar.hcast .Usize z ≥ rank := by
            rw [ge_iff_le, UScalar.le_equiv]; omega
          simp only [↓reduceIte, WP.spec_ok, *]
          split <;> simp_all
          omega
        · have : ¬ IScalar.hcast .Usize z ≥ rank := by
            rw [ge_iff_le, UScalar.le_equiv]; omega
          simp only [↓reduceIte, WP.spec_ok, *]
          split
          · simp only [Option.map_some, Option.some.injEq]; omega
          · omega
  · have h0 : ¬ axis < 0#isize := by rw [IScalar.lt_equiv]; simpa using hneg
    have hc := hcast_isize_usize axis (by omega)
    simp only [h0, ↓reduceIte, lift, bind_ok, hneg, and_false,
      PencilSpec.Spec.FftApi.resolveAxis]
    by_cases hlt : axis.val < rank.val
    · have : IScalar.hcast .Usize axis < rank := by rw [UScalar.lt_equiv]; omega
      simp only [this, ↓reduceIte, WP.spec_ok]
      split
      · simp only [Option.map_some, Option.some.injEq]; omega
      · omega
    · have : ¬ IScalar.hcast .Usize axis < rank := by rw [UScalar.lt_equiv]; omega
      simp only [this, ↓reduceIte, WP.spec_ok]
      split
      · omega
      · rfl

/-! ## `half_spectrum_len`, `operation_word` -/

theorem half_spectrum_len_refines_spec (n : Std.Usize) :
    ∃ r, half_spectrum_len n = ok r ∧ r.val = PencilSpec.Spec.FftApi.halfSpectrumLen n.val := by
  apply wp_spec_to_exists
  unfold half_spectrum_len
  step*
  simp [PencilSpec.Spec.FftApi.halfSpectrumLen]; scalar_tac

theorem operation_word_refines_spec (op : Std.U32) (t o : Bool) :
    ∃ w, operation_word op t o = ok w ∧
      w.bv = PencilSpec.Algorithm.FftCollectionProtocol.Model.operationWord op.bv t o := by
  apply wp_spec_to_exists
  unfold operation_word
  cases t <;> cases o <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> step* <;>
    simp_all [PencilSpec.Algorithm.FftCollectionProtocol.Model.operationWord]

/-- Distinct operations and flags give distinct agreed words. -/
theorem operation_word_injective_impl (a b : Std.U32) (t t' o o' : Bool) (w : Std.U64)
    (ha : operation_word a t o = ok w) (hb : operation_word b t' o' = ok w) :
    a = b ∧ t = t' ∧ o = o' := by
  obtain ⟨wa, hwa, hba⟩ := operation_word_refines_spec a t o
  obtain ⟨wb, hwb, hbb⟩ := operation_word_refines_spec b t' o'
  rw [ha, ok.injEq] at hwa
  rw [hb, ok.injEq] at hwb
  subst hwa hwb
  obtain ⟨h1, h2, h3⟩ :=
    PencilSpec.Algorithm.FftCollectionProtocol.Model.operationWord_injective (hba.symm.trans hbb)
  exact ⟨(UScalar.eq_equiv_bv_eq a b).2 h1, h2, h3⟩

/-! ## Axis resolution -/

/-- `resolve_axis` on values: `Spec.FftApi.resolveAxis`, except that a negative axis is
rejected when `rank` exceeds `isize::MAX`. -/
def resolveOne (rank : ℕ) (a : ℤ) : Option ℕ :=
  if Isize.max < rank ∧ a < 0 then none
  else (PencilSpec.Spec.FftApi.resolveAxis rank a).map (·.val)

/-- The first failure of the listed-axes loop. -/
inductive ResolveFailure where
  | invalid (a : ℤ)
  | duplicate (a : ℕ)

/-- The listed-axes loop of `resolve_axes_into` on values: the axes it writes, in order,
and the failure it stops at. -/
def listedScan (rank : ℕ) : List ℕ → List ℤ → List ℕ × Option ResolveFailure
  | acc, [] => (acc, none)
  | acc, a :: rest =>
    match resolveOne rank a with
    | none => (acc, some (.invalid a))
    | some r => if r ∈ acc then (acc, some (.duplicate r)) else listedScan rank (acc ++ [r]) rest

/-- The kernel error a failure is returned as. -/
def ResolveFailure.Returns : ResolveFailure → RouteKernelError → Prop
  | .invalid a, .InvalidAxis x => x.val = a
  | .duplicate a, .DuplicateAxis x => x.val = a
  | _, _ => False


private lemma resolveOne_lt {rank : ℕ} {a : ℤ} {r : ℕ} (h : resolveOne rank a = some r) :
    r < rank := by
  unfold resolveOne at h
  split at h
  · simp at h
  · obtain ⟨i, _, rfl⟩ := Option.map_eq_some_iff.1 h
    exact i.isLt

private lemma clear_flags_spec (flags : Slice Bool) :
    clear_flags flags ⦃ s => s.val = List.replicate flags.val.length false ⦄ := by
  have hfl : flags.length = flags.val.length := rfl
  wp_slice_loop clear_flags clear_flags_loop body clear_flags_loop.body
    measure (fun st : Slice Bool × Std.Usize => flags.length - st.2.val)
    inv (fun st => st.2.val ≤ flags.length ∧ st.1.length = flags.length ∧
      st.1.val = List.replicate st.2.val false ++ flags.val.drop st.2.val)
    as ⟨s, i⟩ ⟨hi, hl, hs⟩ if hlt | hlt
  · wp_upd s i false as s1 hs1
    wp_step_i s i as i1 hi1'
    wp_ok; refine ⟨⟨by omega, by simp [hs1, hl], ?_⟩, by omega⟩
    have h := set_append_drop (List.replicate i.val false) flags.val false (by simp; omega)
    simp only [List.length_replicate] at h
    rw [hs1, Slice.set_val_eq, hs, h, hi1', List.replicate_succ']; simp
  · wp_ok (by rw [hs, show i.val = flags.val.length by omega, List.drop_of_length_le (by simp), List.append_nil])

private lemma fill_identity_spec (out : Slice Std.Usize) :
    fill_identity out ⦃ s => vals s = List.range out.val.length ⦄ := by
  have hol : out.length = out.val.length := rfl
  wp_slice_loop fill_identity fill_identity_loop body fill_identity_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => out.length - st.2.val)
    inv (fun st => st.2.val ≤ out.length ∧ st.1.length = out.length ∧
      vals st.1 = List.range st.2.val ++ (vals out).drop st.2.val)
    as ⟨s, i⟩ ⟨hi, hl, hs⟩ if hlt | hlt
  · wp_upd s i i as s1 hs1
    wp_step_i s i as i1 hi1'
    wp_ok; refine ⟨⟨by omega, by simp [hs1, hl], ?_⟩, by omega⟩
    have h := set_append_drop (List.range i.val) (vals out) i.val (by simp; omega)
    simp only [List.length_range, vals] at h hs
    simp only [hs1, vals, Slice.set_val_eq, List.map_set]
    rw [hs, h, hi1', List.range_succ]; simp
  · wp_ok (by rw [hs, show i.val = out.val.length by omega, List.drop_of_length_le (by simp), List.append_nil])

private lemma resolve_axis_spec (rank : Std.Usize) (axis : Std.Isize) :
    resolve_axis rank axis ⦃ o => o.map (·.val) = resolveOne rank.val axis.val ⦄ := by
  obtain ⟨o, ho, hov⟩ := resolve_axis_refines_spec rank axis
  rw [ho, WP.spec_ok]
  exact hov

private lemma resolve_listed_spec (rank : Std.Usize) (axes : Slice Std.Isize)
    (seen0 : Slice Bool) (out0 : Slice Std.Usize)
    (hseen : seen0.val = List.replicate rank.val false)
    (hout : out0.val.length = axes.val.length) :
    resolve_listed rank axes seen0 out0 ⦃ res =>
      vals res.2.2 = (listedScan rank.val [] (axes.val.map (·.val))).1 ++
        (vals out0).drop (listedScan rank.val [] (axes.val.map (·.val))).1.length ∧
      res.2.1.val = (List.range rank.val).map
        (fun a => decide (a ∈ (listedScan rank.val [] (axes.val.map (·.val))).1)) ∧
      match (listedScan rank.val [] (axes.val.map (·.val))).2 with
      | none => res.1 = .Ok (Slice.len axes)
      | some f => ∃ e, res.1 = .Err e ∧ f.Returns e ⦄ := by
  wp_loop resolve_listed resolve_listed_loop
    measure (fun st : Slice Bool × Slice Std.Usize × Std.Usize => axes.val.length - st.2.2.val)
    inv (fun st => st.2.2.val ≤ axes.val.length ∧ st.1.val.length = rank.val ∧
      st.2.1.val.length = axes.val.length ∧ ∃ acc : List ℕ, acc.length = st.2.2.val ∧
      listedScan rank.val [] (axes.val.map (·.val)) =
        listedScan rank.val acc ((axes.val.map (·.val)).drop st.2.2.val) ∧
      vals st.2.1 = acc ++ (vals out0).drop st.2.2.val ∧
      st.1.val = (List.range rank.val).map (fun a => decide (a ∈ acc)))
  · rintro ⟨s, o, i⟩ ⟨hi, hsl, hol, acc, hacc, hscan, hov, hsv⟩
    dsimp only at hi hsl hol hacc hscan hov hsv ⊢
    have haxl : axes.length = axes.val.length := rfl
    have hsl' : s.length = s.val.length := rfl
    have hol' : o.length = o.val.length := rfl
    unfold resolve_listed_loop.body
    wp_if_lt hlt | hlt
    · wp_idx axes i as x hx
      have hdrop : (axes.val.map (·.val)).drop i.val =
          x.val :: (axes.val.map (·.val)).drop (i.val + 1) := by
        rw [List.drop_eq_getElem_cons (by simpa using hlt)]
        simp [hx]
      wp_bind (resolve_axis_spec rank x) => r hr
      cases r with
      | none =>
        wp_ok
        have hres : resolveOne rank.val x.val = none := by simpa using hr.symm
        rw [hscan, hdrop, listedScan, hres]
        simp only [hacc]
        exact ⟨hov, hsv, _, rfl, rfl⟩
      | some y =>
        have hres : resolveOne rank.val x.val = some y.val := by simpa using hr.symm
        have hy := resolveOne_lt hres
        wp_idx s y as b hb
        have hbv : b = decide (y.val ∈ acc) := by simp [hb, hsv]
        by_cases hmem : y.val ∈ acc
        · simp only [hbv, hmem, decide_true, ↓reduceIte, WP.spec_ok]
          rw [hscan, hdrop, listedScan, hres]
          simp only [hmem, ↓reduceIte, hacc]
          exact ⟨hov, hsv, _, rfl, rfl⟩
        · simp only [hbv, hmem, decide_false, Bool.false_eq_true, ↓reduceIte]
          have : y.val < s.length := by rw [hsl', hsl]; exact hy
          have : i.val < o.length := by rw [hol', hol, ← haxl]; exact hlt
          wp_upd s y true as s1 hs1
          wp_upd o i y as o1 ho1
          wp_step_i axes i as i1 hi1'
          wp_ok
          refine ⟨⟨by omega, by simp [hs1, hsl], by simp [ho1, hol], acc ++ [y.val],
            by simp [hacc, hi1'], ?_, ?_, ?_⟩, by omega⟩
          · rw [hscan, hdrop, listedScan, hres, hi1']
            simp only [hmem, ↓reduceIte]
          · have h := set_append_drop acc (vals out0) y.val (by simp [vals, hout, hacc]; exact hlt)
            simp only [vals] at h hov
            simp only [ho1, vals, Slice.set_val_eq, List.map_set]
            rw [hov, ← hacc, h, hi1', hacc]
            simp
          · rw [hs1, Slice.set_val_eq, hsv]
            apply List.ext_getElem (by simp)
            intro n h1 h2
            simp only [List.getElem_set, List.getElem_map, List.getElem_range, List.mem_append,
              List.mem_singleton]
            split
            · simp_all
            · have : ¬ n = y.val := fun h => ‹¬ y.val = n› h.symm
              simp_all
    · wp_ok
      have hi' : i.val = axes.val.length := by omega
      rw [hi', List.drop_of_length_le (by simp), listedScan] at hscan
      rw [hscan]
      rw [hi'] at hov
      refine ⟨?_, hsv, rfl⟩
      rw [hov, hacc, hi']
  · refine ⟨by simp, by simp [hseen], hout, [], rfl, by simp, by simp, ?_⟩
    rw [hseen]
    simp

theorem resolve_axes_into_length_mismatch (rank : Std.Usize) (axes : Slice Std.Isize)
    (seen : Slice Bool) (out : Slice Std.Usize)
    (h : ¬ (seen.length = rank.val ∧
      out.length = if axes.length = 0 then rank.val else axes.length)) :
    resolve_axes_into rank axes seen out = ok (.Err .LengthMismatch, seen, out) := by
  unfold resolve_axes_into
  simp only [core.slice.Slice.is_empty, bind_ok]
  by_cases hs : seen.length = rank.val
  · have hs' := usize_bne_false (x := seen.len) (y := rank) (by simpa using hs)
    by_cases hax : axes.length = 0
    · simp only [hax, decide_true, ↓reduceIte, hs',
        usize_bne_true (x := out.len) (y := rank) (by simp_all), bind_ok, Bool.false_eq_true]
    · simp only [hax, decide_false, Bool.false_eq_true, ↓reduceIte, hs',
        slice_len_ne_true (a := out) (b := axes) (by simp_all), bind_ok]
  · simp only [usize_bne_true (x := seen.len) (y := rank) (by simpa using hs), ↓reduceIte]
    split <;> simp only [bind_ok]

/-- Empty `axes`: `0 ..< rank` and cleared flags. -/
theorem resolve_axes_into_empty (rank : Std.Usize) (axes : Slice Std.Isize)
    (seen : Slice Bool) (out : Slice Std.Usize) (hax : axes.length = 0)
    (hseen : seen.length = rank.val) (hout : out.length = rank.val) :
    ∃ seen' out', resolve_axes_into rank axes seen out = ok (.Ok rank, seen', out') ∧
      vals out' = List.range rank.val ∧ seen'.val = List.replicate rank.val false := by
  unfold resolve_axes_into
  simp only [core.slice.Slice.is_empty, bind_ok, hax, decide_true, ↓reduceIte,
    usize_bne_false (x := seen.len) (y := rank) (by simpa using hseen),
    usize_bne_false (x := out.len) (y := rank) (by simpa using hout), Bool.false_eq_true]
  obtain ⟨s, hs, hsv⟩ := wp_spec_to_exists (clear_flags_spec seen)
  obtain ⟨o, hoe, hov⟩ := wp_spec_to_exists (fill_identity_spec out)
  rw [hs, bind_ok, hoe, bind_ok]
  exact ⟨s, o, rfl, hov.trans (congrArg List.range hout), hsv.trans (by rw [show seen.val.length = rank.val from hseen])⟩

/-- Listed `axes`, any `rank`: the resolved prefix is written in order, the rest of `out` is
unchanged, `seen'` flags exactly the prefix, and the result is the first failure. -/
theorem resolve_axes_into_first_error (rank : Std.Usize) (axes : Slice Std.Isize)
    (seen : Slice Bool) (out : Slice Std.Usize) (hax : axes.length ≠ 0)
    (hseen : seen.length = rank.val) (hout : out.length = axes.length) :
    ∃ r seen' out', resolve_axes_into rank axes seen out = ok (r, seen', out') ∧
      vals out' = (listedScan rank.val [] (axes.val.map (·.val))).1 ++
        (vals out).drop (listedScan rank.val [] (axes.val.map (·.val))).1.length ∧
      seen'.val = (List.range rank.val).map
        (fun a => decide (a ∈ (listedScan rank.val [] (axes.val.map (·.val))).1)) ∧
      match (listedScan rank.val [] (axes.val.map (·.val))).2 with
      | none => r = .Ok (Slice.len axes)
      | some f => ∃ e, r = .Err e ∧ f.Returns e := by
  unfold resolve_axes_into
  simp only [core.slice.Slice.is_empty, bind_ok, hax, decide_false, Bool.false_eq_true, ↓reduceIte,
    usize_bne_false (x := seen.len) (y := rank) (by simpa using hseen), slice_len_eq_false hout]
  obtain ⟨s, hs, hsv⟩ := wp_spec_to_exists (clear_flags_spec seen)
  rw [hs, bind_ok]
  obtain ⟨⟨r, s', o'⟩, he, hp⟩ := wp_spec_to_exists (resolve_listed_spec rank axes s out
    (by rw [hsv, show seen.val.length = rank.val from hseen]) hout)
  exact ⟨r, s', o', he, hp⟩

private lemma resolveOne_eq {rank : ℕ} (h : (rank : ℤ) ≤ Isize.max) (a : ℤ) :
    resolveOne rank a = (PencilSpec.Spec.FftApi.resolveAxis rank a).map (·.val) := by
  have h1 : ¬ Isize.max < (rank : ℤ) := by omega
  simp [resolveOne, h1]

theorem listedScan_dup_example (rank : ℕ) (h0 : 0 < rank) (h : (rank : ℤ) ≤ Isize.max) :
    listedScan rank [] [0, 0, rank] = ([0], some (.duplicate 0)) := by
  have h1 : ¬ Isize.max < (rank : ℤ) := by omega
  simp [listedScan, resolveOne, PencilSpec.Spec.FftApi.resolveAxis, h0, h1]

theorem listedScan_invalid_example (rank : ℕ) (h : (rank : ℤ) ≤ Isize.max) :
    listedScan rank [] [rank, 0, 0] = ([], some (.invalid rank)) := by
  have h0 : ¬ (rank : ℤ) < 0 := by omega
  have h1 : resolveOne rank rank = none := by
    simp [resolveOne_eq h, PencilSpec.Spec.FftApi.resolveAxis, h0]
  simp [listedScan, h1]

theorem listedScan_rank_zero (a : ℤ) (rest : List ℤ) :
    listedScan 0 [] (a :: rest) = ([], some (.invalid a)) := by
  have h : resolveOne 0 a = none := by
    unfold resolveOne PencilSpec.Spec.FftApi.resolveAxis
    split <;> simp
  simp [listedScan, h]

private lemma listedScan_length (rank : ℕ) (L : List ℤ) :
    ∀ acc : List ℕ, (listedScan rank acc L).2 = none →
      (listedScan rank acc L).1.length = acc.length + L.length := by
  induction L with
  | nil => intro acc _; simp [listedScan]
  | cons a rest ih =>
    intro acc h
    simp only [listedScan] at h ⊢
    split at h
    · simp at h
    · next r _ =>
      split at h
      · simp at h
      · next =>
        simp only [*, ↓reduceIte] at h ⊢
        simp only [List.length_append, List.length_cons, List.length_nil]
        omega

private lemma foldlM_listedScan (rank : ℕ) (h : (rank : ℤ) ≤ Isize.max) (L : List ℤ) :
    ∀ acc : List (Fin rank),
      (L.foldlM
        (fun acc a =>
          match PencilSpec.Spec.FftApi.resolveAxis rank a with
          | none => none
          | some idx => if idx ∈ acc then none else some (acc ++ [idx]))
        acc).map (List.map (fun i : Fin rank => i.val)) =
        match listedScan rank (acc.map (·.val)) L with
        | (l, none) => some l
        | (_, some _) => none := by
  induction L with
  | nil => intro acc; simp [listedScan]
  | cons a rest ih =>
    intro acc
    rw [List.foldlM_cons, listedScan, resolveOne_eq h]
    cases hr : PencilSpec.Spec.FftApi.resolveAxis rank a with
    | none => simp
    | some idx =>
      have hm : idx.val ∈ acc.map (·.val) ↔ idx ∈ acc :=
        List.mem_map_of_injective Fin.val_injective
      by_cases hin : idx ∈ acc
      · simp [hin, hm.2 hin]
      · simp only [hin, ↓reduceIte, Option.map_some, mt hm.1 hin]
        rw [show acc.map (fun i : Fin rank => i.val) ++ [idx.val] =
          (acc ++ [idx]).map (fun i : Fin rank => i.val) by simp]
        exact ih (acc ++ [idx])

/-- Exact agreement with `Spec.FftApi.resolveAxes` when `rank ≤ isize::MAX`. -/
theorem resolve_axes_into_refines_spec (rank : Std.Usize) (axes : Slice Std.Isize)
    (seen : Slice Bool) (out : Slice Std.Usize) (hrank : (rank.val : ℤ) ≤ Isize.max)
    (hseen : seen.length = rank.val)
    (hout : out.length = if axes.length = 0 then rank.val else axes.length) :
    ∃ r seen' out', resolve_axes_into rank axes seen out = ok (r, seen', out') ∧
      match PencilSpec.Spec.FftApi.resolveAxes rank.val (axes.val.map (·.val)) with
      | some l => r = .Ok (if axes.length = 0 then rank else Slice.len axes) ∧
          vals out' = l.map (·.val) ∧
          seen'.val = (List.range rank.val).map
            (fun a => decide (axes.length ≠ 0 ∧ a ∈ l.map (·.val)))
      | none => ∃ (f : ResolveFailure) (e : RouteKernelError), r = .Err e ∧ f.Returns e := by
  by_cases hax : axes.length = 0
  · obtain ⟨s', o', he, ho, hs⟩ :=
      resolve_axes_into_empty rank axes seen out hax hseen (by simpa [hax] using hout)
    refine ⟨_, s', o', he, ?_⟩
    have hnil : axes.val = [] := List.eq_nil_of_length_eq_zero hax
    simp only [hnil, List.map_nil, PencilSpec.Spec.FftApi.resolveAxes_empty]
    refine ⟨by simp [hax], ?_, ?_⟩
    · rw [ho]; simp
    · rw [hs]; simp [hax]
  · obtain ⟨r, s', o', he, ho, hs, hr⟩ :=
      resolve_axes_into_first_error rank axes seen out hax hseen (by simpa [hax] using hout)
    refine ⟨r, s', o', he, ?_⟩
    have hspec := foldlM_listedScan rank.val hrank (axes.val.map (·.val)) []
    have hne : (axes.val.map (·.val)).isEmpty = false := by simpa using hax
    have hlen := listedScan_length rank.val (axes.val.map (·.val)) []
    simp only [List.map_nil] at hspec
    simp only [PencilSpec.Spec.FftApi.resolveAxes, hne, Bool.false_eq_true, ↓reduceIte]
    generalize listedScan rank.val [] (axes.val.map (·.val)) = sc at ho hs hr hspec hlen
    obtain ⟨l, f⟩ := sc
    cases f with
    | none =>
      simp only at hspec hr hlen ho hs
      have hl : l.length = axes.val.length := by simpa using hlen trivial
      split
      · next l' hl' =>
        have h2 : Option.map (List.map (fun i : Fin rank.val => i.val)) (some l') = some l := by
          rw [← hl']; exact hspec
        simp only [Option.map_some, Option.some.injEq] at h2
        refine ⟨by simp [hax, hr], ?_, ?_⟩
        · rw [ho, List.drop_of_length_le
            (by simp [hl, show out.val.length = _ from hout, hax]), ← h2]
          simp
        · rw [hs, ← h2]
          simp [hax]
      · next hl' =>
        have h2 : Option.map (List.map (fun i : Fin rank.val => i.val)) none = some l := by
          rw [← hl']; exact hspec
        simp at h2
    | some f =>
      simp only at hspec hr
      split
      · next l' hl' =>
        have h2 : Option.map (List.map (fun i : Fin rank.val => i.val)) (some l') = none := by
          rw [← hl']; exact hspec
        simp at h2
      · exact ⟨f, hr⟩

/-! ## Route step -/

private lemma vals_take_succ (s : Slice Std.Usize) (i : ℕ) (x : Std.Usize) (h : i < s.length)
    (hx : x = s.val[i]) : (vals s).take (i + 1) = (vals s).take i ++ [x.val] := by
  simpa [hx] using slice_map_take_succ s (·.val) i h

private lemma count_occurrences_spec (values : Slice Std.Usize) (value : Std.Usize) :
    count_occurrences values value ⦃ c => c.val = (vals values).count value.val ⦄ := by
  have hmax := Slice.length_ineq values
  have hvl : values.length = values.val.length := rfl
  wp_slice_loop count_occurrences count_occurrences_loop body count_occurrences_loop.body
    measure (fun st : Std.Usize × Std.Usize => values.length - st.2.val)
    inv (fun st => st.2.val ≤ values.length ∧
      st.1.val = ((vals values).take st.2.val).count value.val)
    as ⟨c, i⟩ ⟨hi, hc⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := vals_take_succ values i.val x hlt hx
    have hcle : ((vals values).take i.val).count value.val ≤ i.val :=
      List.count_le_length.trans (by simp)
    by_cases hxv : x = value
    · simp only [hxv, ↓reduceIte]
      have : c.val < Usize.max := by omega
      wp_add_one c as c1 hc1'
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by rw [hi1', htake, List.count_append, hc1', hc, hxv]; simp⟩, by omega⟩
    · simp only [hxv, ↓reduceIte, bind_ok]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by
        rw [hi1', htake, List.count_append, hc]
        simp [show x.val ≠ value.val from fun h => hxv (UScalar.eq_of_val_eq h)]⟩, by omega⟩
  · wp_ok (by rw [hc, slice_map_take_eq_self values _ hlt])

private lemma length_filter_add_count (l : List ℕ) (a : ℕ) :
    (l.filter (· ≠ a)).length + l.count a = l.length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    by_cases h : x = a
    · simp [h] at ih ⊢
      omega
    · simp [h] at ih ⊢
      omega

private lemma vals_length (s : Slice Std.Usize) : (vals s).length = s.length := List.length_map _

private lemma copy_others_spec (prev out : Slice Std.Usize) (axis : Std.Usize)
    (hlen : out.length = prev.length) (hcount : (vals prev).count axis.val = 1)
    (hhead : (vals out).take 1 = [axis.val]) :
    copy_others prev axis out ⦃ o => vals o = axis.val :: (vals prev).filter (· ≠ axis.val) ⦄ := by
  wp_loop copy_others copy_others_loop
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => prev.length - st.2.2.val)
    inv (fun st => st.2.2.val ≤ prev.length ∧ st.1.length = prev.length ∧
      st.2.1.val = 1 + (((vals prev).take st.2.2.val).filter (· ≠ axis.val)).length ∧
      (vals st.1).take st.2.1.val = axis.val :: ((vals prev).take st.2.2.val).filter (· ≠ axis.val))
  · rintro ⟨o, p, i⟩ ⟨hi, ho, hp, htk⟩
    dsimp only at hi ho hp htk ⊢
    unfold copy_others_loop.body
    have hfl := length_filter_add_count (vals prev) axis.val
    have hmax := Slice.length_ineq prev
    have hpl' : prev.length = prev.val.length := rfl
    have hol' : o.length = o.val.length := rfl
    wp_if_lt hlt | hlt
    · wp_idx prev i as x hx
      have htake := vals_take_succ prev i.val x hlt hx
      have hsub : (((vals prev).take (i.val + 1)).filter (· ≠ axis.val)).length ≤
          ((vals prev).filter (· ≠ axis.val)).length :=
        ((List.take_sublist _ _).filter _).length_le
      rw [htake, List.filter_append] at hsub
      by_cases hxa : x.val = axis.val
      · have hf1 : List.filter (fun y => decide (y ≠ axis.val)) [x.val] = [] := by simp [hxa]
        simp only [usize_bne_false hxa, Bool.false_eq_true, ↓reduceIte, bind_ok]
        wp_step_i prev i as i1 hi1'
        wp_ok ⟨⟨by omega, ho, by rw [hi1', htake, List.filter_append, hf1, List.append_nil]; exact hp,
          by rw [hi1', htake, List.filter_append, hf1, List.append_nil]; exact htk⟩, by omega⟩
      · simp only [usize_bne_true hxa, ↓reduceIte]
        have hf1 : List.filter (fun y => decide (y ≠ axis.val)) [x.val] = [x.val] := by simp [hxa]
        have hpl : p.val < o.length := by
          rw [hf1, List.length_append, List.length_singleton] at hsub
          rw [hcount, vals_length] at hfl
          omega
        apply WP.spec_bind (Pₘ := fun r : Slice Std.Usize × Std.Usize =>
          r.1 = o.set p x ∧ r.2.val = p.val + 1)
        · wp_upd o p x as s hs
          wp_bind
            (Usize.add_spec (x := p) (y := 1#usize)
            (by have h2 : p.val < prev.length := ho ▸ hpl
                have h3 : prev.length ≤ Usize.max := hmax
                simp; omega))
            => p1 hp1
          exact (WP.spec_ok _).2 ⟨hs, by simpa using hp1⟩
        rintro ⟨s, p1⟩ ⟨hs, hp1'⟩
        dsimp only at hs hp1' ⊢
        wp_add_one i as i1 hi1'
        wp_ok
        have hpl' : p.val < (vals o).length := by simpa using hpl
        refine ⟨⟨by omega, by simp [hs, ho], ?_, ?_⟩, by omega⟩
        · rw [hi1', htake, List.filter_append, hf1, List.length_append, hp1', hp]
          simp only [List.length_singleton]
          omega
        · rw [hi1', htake, List.filter_append, hf1, hp1', hs]
          simp only [vals, Slice.set_val_eq, List.map_set] at htk hpl' ⊢
          rw [List.take_add_one, List.take_set_of_le (le_refl _), htk,
            List.getElem?_set_self hpl']
          rfl
    · wp_ok
      have hiv : i.val = (vals prev).length := by rw [vals_length]; omega
      rw [hiv, List.take_length] at hp htk
      rw [hcount] at hfl
      have hpo : (vals o).length ≤ p.val := by rw [vals_length] at hfl ⊢; omega
      rw [List.take_of_length_le hpo] at htk
      exact htk
  · refine ⟨by simp, by simpa using hlen, by simp, by simpa using hhead⟩

/-- `move_to_front_perm` on values. -/
theorem move_to_front_perm_spec (prev out : Slice Std.Usize) (axis : Std.Usize) :
    ∃ r out', move_to_front_perm prev axis out = ok (r, out') ∧
      if prev.length ≠ out.length then r = .Err .LengthMismatch ∧ out' = out
      else if (vals prev).count axis.val ≠ 1 then r = .Err .PreparationFailed ∧ out' = out
      else r = .Ok () ∧ vals out' = axis.val :: (vals prev).filter (· ≠ axis.val) := by
  apply wp_spec_to_exists2
  unfold move_to_front_perm
  by_cases hl : prev.length = out.length
  · simp only [slice_len_eq_false hl, Bool.false_eq_true, ↓reduceIte]
    wp_bind (count_occurrences_spec prev axis) => c hc
    by_cases h1 : (vals prev).count axis.val = 1
    · simp only [usize_bne_false (x := c) (y := 1#usize) (by simp [hc, h1]), Bool.false_eq_true, ↓reduceIte]
      have hpos : 0 < out.length := by
        have := List.count_le_length (a := axis.val) (l := vals prev)
        rw [h1, vals_length] at this; omega
      wp_bind (Slice.update_spec out 0#usize axis (by simpa using hpos)) => o1 ho1
      have hhead : (vals o1).take 1 = [axis.val] := by
        obtain ⟨y, ys, hys⟩ := List.exists_cons_of_length_pos hpos
        simp [ho1, vals, hys]
      wp_bind (copy_others_spec prev o1 axis (by simp [ho1, hl]) h1 hhead) => o2 ho2
      wp_ok (by simp [hl, h1, ho2])
    · simp only [usize_bne_true (x := c) (y := 1#usize) (by simpa [hc] using h1), ↓reduceIte, WP.spec_ok]
      simp [hl, h1]
  · simp only [slice_len_ne_true hl, ↓reduceIte, WP.spec_ok]; simp [hl]

theorem move_to_front_perm_refines_spec {N : ℕ} [NeZero N] (σ : Equiv.Perm (Fin N)) (a : Fin N)
    (prev out : Slice Std.Usize) (axis : Std.Usize)
    (hprev : vals prev = List.ofFn (fun i => (σ i).val)) (haxis : axis.val = a.val)
    (hout : out.length = prev.length) :
    ∃ out', move_to_front_perm prev axis out = ok (.Ok (), out') ∧
      vals out' = List.ofFn (fun i =>
        (PencilSpec.Algorithm.DistributedFftRoute.moveToFrontPerm σ a i).val) := by
  obtain ⟨r, out', hm, hpost⟩ := move_to_front_perm_spec prev out axis
  have hcount : (vals prev).count axis.val = 1 := by
    rw [hprev, haxis]
    apply List.count_eq_one_of_mem
    · exact List.nodup_ofFn.2 fun i j h => σ.injective (Fin.ext h)
    · exact List.mem_ofFn.2 ⟨σ.symm a, by simp⟩
  have hl : (prev.length ≠ out.length) = False := eq_false (by omega)
  have hc : ((vals prev).count axis.val ≠ 1) = False := eq_false (not_not.2 hcount)
  rw [ite_eq_right_of_eq_false _ _ hl, ite_eq_right_of_eq_false _ _ hc] at hpost
  obtain ⟨rfl, hv⟩ := hpost
  refine ⟨out', hm, ?_⟩
  have e1 : List.ofFn (fun i => (PencilSpec.Algorithm.DistributedFftRoute.moveToFrontPerm σ a i).val) =
      (List.ofFn (PencilSpec.Algorithm.DistributedFftRoute.moveToFrontPerm σ a)).map Fin.val :=
    List.map_ofFn.symm
  have e2 : List.ofFn (fun i => (σ i).val) = (List.ofFn σ).map Fin.val := List.map_ofFn.symm
  rw [e1, PencilSpec.Algorithm.DistributedFftRoute.moveToFrontPerm_spec, List.map_cons, hv, hprev,
    haxis, e2, List.filter_map]
  simp [Function.comp_def, Fin.val_inj]

private lemma all_below_spec (values : Slice Std.Usize) (bound : Std.Usize) :
    all_below values bound ⦃ b => (b = true ↔ ∀ x ∈ vals values, x < bound.val) ⦄ := by
  wp_slice_loop all_below all_below_loop body all_below_loop.body
    measure (fun i : Std.Usize => values.length - i.val)
    inv (fun i => i.val ≤ values.length ∧ ∀ x ∈ (vals values).take i.val, x < bound.val)
    as i ⟨hi, hpre⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := vals_take_succ values i.val x hlt hx
    by_cases hge : bound.val ≤ x.val
    · simp only [show x ≥ bound by simpa using hge, ↓reduceIte, WP.spec_ok,
        Bool.false_eq_true, false_iff, not_forall, not_lt]
      exact ⟨x.val, List.mem_of_mem_take (htake ▸ List.mem_append_right _ (List.mem_singleton_self _)), hge⟩
    · simp only [show ¬ x ≥ bound by simpa using hge, ↓reduceIte]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, fun y hy => by
        rw [hi1', htake] at hy
        rcases List.mem_append.1 hy with hy | hy
        · exact hpre y hy
        · rw [List.mem_singleton.1 hy]; omega⟩, by omega⟩
  · simp only [WP.spec_ok, true_iff]
    rwa [slice_map_take_eq_self values _ hlt] at hpre

private lemma all_below_cases {β : Type} (s : Slice Std.Usize) (b : Std.Usize)
    (k : Bool → Result β) (P : β → Prop)
    (ht : (∀ a ∈ vals s, a < b.val) → (¬ ∃ a ∈ vals s, b.val ≤ a) → k true ⦃ P ⦄)
    (hf : (∃ a ∈ vals s, b.val ≤ a) → k false ⦃ P ⦄) :
    Std.bind (all_below s b) k ⦃ P ⦄ := by
  wp_bind (all_below_spec s b) => c hc
  by_cases hall : ∀ a ∈ vals s, a < b.val
  · rw [hc.2 hall]; exact ht hall fun ⟨a, ha, hle⟩ => absurd (hall a ha) (by omega)
  · have hex : ∃ a ∈ vals s, b.val ≤ a := by push Not at hall; exact hall
    have hcf : c = false := Bool.eq_false_iff.2 fun h => by
      obtain ⟨a, ha, hle⟩ := hex; exact absurd (hc.1 h a ha) (by omega)
    rw [hcf]; exact hf hex

private lemma find_slot_spec (values : Slice Std.Usize) (value : Std.Usize) :
    find_slot values value ⦃ o => o.map (·.val) = (vals values).idxOf? value.val ⦄ := by
  wp_slice_loop find_slot find_slot_loop body find_slot_loop.body
    measure (fun i : Std.Usize => values.length - i.val)
    inv (fun i => i.val ≤ values.length ∧ value.val ∉ (vals values).take i.val)
    as i ⟨hi, hpre⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := vals_take_succ values i.val x hlt hx
    by_cases heq : x.val = value.val
    · simp only [UScalar.eq_of_val_eq heq, ↓reduceIte, WP.spec_ok, Option.map_some]
      symm; rw [List.idxOf?, List.findIdx?_eq_some_iff_getElem]
      refine ⟨by rw [vals_length]; exact hlt, by simp [vals, ← hx, heq], fun j hj hb => hpre ?_⟩
      rw [← beq_iff_eq.1 hb, List.mem_iff_getElem]
      exact ⟨j, by rw [List.length_take, vals_length]; omega, by simp⟩
    · simp only [show ¬ x = value from fun h => heq (h ▸ rfl), ↓reduceIte]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by
        rw [hi1', htake, List.mem_append, List.mem_singleton]
        exact fun h => h.elim hpre fun h => heq h.symm⟩, by omega⟩
  · simp only [WP.spec_ok, Option.map_none]
    rw [slice_map_take_eq_self values _ hlt] at hpre
    exact (List.idxOf?_eq_none_iff.2 hpre).symm

private lemma first_free_axis_spec (rank : Std.Usize) (decomp : Slice Std.Usize) :
    first_free_axis rank decomp ⦃ o =>
      o.map (·.val) = (List.range rank.val).find? (· ∉ vals decomp) ⦄ := by
  have hrmax := usize_val_le_max rank
  wp_loop first_free_axis first_free_axis_loop
    measure (fun c : Std.Usize => rank.val - c.val)
    inv (fun c => c.val ≤ rank.val ∧ ∀ k < c.val, k ∈ vals decomp)
  · rintro c ⟨hc, hpre⟩
    unfold first_free_axis_loop.body
    wp_if_ult hlt | hlt
    · wp_bind (find_slot_spec decomp c) => o ho
      cases o with
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte, WP.spec_ok,
          Option.map_some]
        have hnot : c.val ∉ vals decomp := List.idxOf?_eq_none_iff.1 (by simpa using ho.symm)
        symm; rw [List.find?_range_eq_some]
        exact ⟨by simpa using hnot, List.mem_range.2 hlt, fun j hj => by simpa using hpre j hj⟩
      | some _ =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
        have hmem : c.val ∈ vals decomp := by
          by_contra h; rw [List.idxOf?_eq_none_iff.2 h] at ho; simp at ho
        have : c.val < Usize.max := by omega
        wp_add_one c as c1 hc1'
        wp_ok ⟨⟨by omega, fun k hk =>
          (Nat.lt_succ_iff_lt_or_eq.1 (by omega : k < c.val + 1)).elim (hpre k) (· ▸ hmem)⟩, by omega⟩
    · simp only [WP.spec_ok, Option.map_none]
      symm; rw [List.find?_range_eq_none]
      exact fun i hi => by simpa using hpre i (by omega)
  · exact ⟨by simp, by simp⟩
/-- `route_step_decomp` on values: `none` is `PreparationFailed`. -/
def stepDecomp (rank stage prevAxis axis : ℕ) (d : List ℕ) : Option (Bool × List ℕ) :=
  if rank ≤ axis ∨ ∃ x ∈ d, rank ≤ x then none
  else
    match d.idxOf? axis with
    | none => some (false, d)
    | some slot =>
      let repl := if stage = 0 then (List.range rank).find? (· ∉ d)
        else if prevAxis < rank ∧ prevAxis ∉ d then some prevAxis else none
      repl.map fun c => (true, d.set slot c)

private lemma stepDecomp_none_of_bad {r s p a : ℕ} {d : List ℕ} (h : r ≤ a ∨ ∃ x ∈ d, r ≤ x) :
    stepDecomp r s p a d = none := ite_eq_left h

private lemma stepDecomp_of_ok {r s p a : ℕ} {d : List ℕ} (ha : a < r) (hd : ∀ x ∈ d, x < r) :
    stepDecomp r s p a d = match d.idxOf? a with
      | none => some (false, d)
      | some slot => (if s = 0 then (List.range r).find? (· ∉ d)
          else if p < r ∧ p ∉ d then some p else none).map fun c => (true, d.set slot c) :=
  ite_eq_right fun h => h.elim (by omega) fun ⟨x, hx, hrx⟩ => absurd (hd x hx) (by omega)

theorem route_step_decomp_spec (rank stage_index axis prev_axis : Std.Usize)
    (decomp : Slice Std.Usize) :
    ∃ r d', route_step_decomp rank stage_index axis prev_axis decomp = ok (r, d') ∧
      match stepDecomp rank.val stage_index.val prev_axis.val axis.val (vals decomp) with
      | none => r = .Err .PreparationFailed ∧ d' = decomp
      | some (b, l) => r = .Ok b ∧ vals d' = l := by
  apply wp_spec_to_exists2
  unfold route_step_decomp
  by_cases hax : rank.val ≤ axis.val
  · simp only [show axis ≥ rank by simpa using hax, ↓reduceIte, WP.spec_ok,
      stepDecomp_none_of_bad (Or.inl hax), and_self]
  simp only [show ¬ axis ≥ rank by simpa using hax, ↓reduceIte]
  refine all_below_cases decomp rank _ _ (fun hall _ => ?_) (fun hex => ?_)
  swap
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, stepDecomp_none_of_bad (Or.inr hex), and_self]
  simp only [↓reduceIte, stepDecomp_of_ok (Nat.lt_of_not_le hax) hall]
  wp_bind (find_slot_spec decomp axis) => o ho
  rw [← ho]
  cases o with
  | none => wp_ok ⟨rfl, rfl⟩
  | some slot =>
    have hslot : slot.val < decomp.length := by
      have h := ho.symm
      rw [List.idxOf?, Option.map_some, List.findIdx?_eq_some_iff_getElem] at h
      obtain ⟨h, -⟩ := h; rwa [vals_length] at h
    have hset (c : Std.Usize) : vals (decomp.set slot c) = (vals decomp).set slot.val c.val := by
      simp only [vals, Slice.set_val_eq, List.map_set]
    simp only [Option.map_some]
    by_cases hs0 : stage_index.val = 0
    · simp only [(usize_eq_zero_iff stage_index).2 hs0, ↓reduceIte]
      wp_bind (first_free_axis_spec rank decomp) => o1 ho1
      rw [← ho1]
      cases o1 with
      | none => wp_ok ⟨rfl, rfl⟩
      | some c =>
        wp_upd decomp slot c as d1 hd1
        wp_ok ⟨rfl, by rw [hd1, hset]⟩
    · simp only [mt (usize_eq_zero_iff stage_index).1 hs0, ↓reduceIte, hs0]
      by_cases hpa : rank.val ≤ prev_axis.val
      · simp only [show prev_axis ≥ rank by simpa using hpa, ↓reduceIte, WP.spec_ok,
          show ¬ (prev_axis.val < rank.val ∧ prev_axis.val ∉ vals decomp) by omega,
          Option.map_none, and_self]
      simp only [show ¬ prev_axis ≥ rank by simpa using hpa, ↓reduceIte]
      wp_bind (find_slot_spec decomp prev_axis) => o1 ho1
      cases o1 with
      | none =>
        have hnm : prev_axis.val ∉ vals decomp := List.idxOf?_eq_none_iff.1 (by simpa using ho1.symm)
        simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true, ↓reduceIte,
          show prev_axis.val < rank.val ∧ prev_axis.val ∉ vals decomp from ⟨by omega, hnm⟩]
        wp_upd decomp slot prev_axis as d1 hd1
        wp_ok ⟨rfl, by rw [hd1, hset]⟩
      | some _ =>
        have hm : prev_axis.val ∈ vals decomp := by
          by_contra h; rw [List.idxOf?_eq_none_iff.2 h] at ho1; simp at ho1
        simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte, WP.spec_ok,
          show ¬ (prev_axis.val < rank.val ∧ prev_axis.val ∉ vals decomp) from fun h => h.2 hm,
          Option.map_none, and_self]


private lemma findIdx?_ofFn {M : ℕ} (f : Fin M → ℕ) (p : ℕ → Bool) :
    (List.ofFn f).findIdx? p = ((List.finRange M).find? fun t => p (f t)).map Fin.val := by
  induction M with
  | zero => simp
  | succ M ih =>
    rw [List.ofFn_succ, List.finRange_succ, List.findIdx?_cons, List.find?_cons,
      ih (fun i => f i.succ), List.find?_map]
    cases p (f 0) <;> simp [Option.map_map, Function.comp_def]

private lemma ofFn_update {N M : ℕ} (f : Fin M → Fin N) (s : Fin M) (c : Fin N) :
    List.ofFn (fun t => (Function.update f s c t).val) =
      (List.ofFn fun t => (f t).val).set s.val c.val := by
  apply List.ext_getElem (by simp)
  intro i h1 h2
  simp only [List.getElem_ofFn, List.getElem_set, Function.update_apply, Fin.ext_iff, eq_comm]
  split_ifs <;> rfl

open PencilSpec.Algorithm.DistributedFftRoute in
private lemma stepDecomp_routeStep {N M : ℕ} [NeZero N] (pd : Bool) (prev : Option (Fin N))
    (cur : StageLayout N M) (a : Fin N) (stage pv : ℕ)
    (hstage : stage = 0 ↔ prev = none) (hpv : ∀ p ∈ prev, pv = p.val) :
    stepDecomp N stage pv a.val (List.ofFn fun t => (cur.decomp t).val) =
      (routeStep pd prev cur a).map fun s =>
        (s.distributed, List.ofFn fun t => (s.output.decomp t).val) := by
  have hmemv : ∀ c : Fin N,
      (c.val ∈ List.ofFn fun t => (cur.decomp t).val) ↔ c ∈ List.ofFn cur.decomp :=
    fun c => by simp [List.mem_ofFn, Fin.ext_iff]
  have hidx : (List.ofFn fun t => (cur.decomp t).val).idxOf? a.val =
      ((List.finRange M).find? fun t => cur.decomp t = a).map Fin.val := by
    rw [List.idxOf?, findIdx?_ofFn]; congr
  rw [stepDecomp_of_ok a.isLt (fun x hx => by obtain ⟨t, rfl⟩ := List.mem_ofFn.1 hx; exact (cur.decomp t).isLt), hidx]
  unfold routeStep
  cases hslot : (List.finRange M).find? (fun t => cur.decomp t = a) with
  | none => rfl
  | some slot =>
    cases prev with
    | none =>
      have h0 : stage = 0 := hstage.2 rfl
      have hfree : (List.range N).find? (· ∉ List.ofFn fun t => (cur.decomp t).val) =
          (freeAxis cur.decomp).map Fin.val := by
        rw [freeAxis, ← List.map_coe_finRange_eq_range, List.find?_map]
        apply congrArg (Option.map Fin.val)
        apply congrArg (fun q => List.find? q (List.finRange N))
        funext c
        simp [Fin.val_inj]
      simp only [Option.map_some, h0, ↓reduceIte, hfree, Option.none_or]
      cases hf : freeAxis cur.decomp with
      | none => rfl
      | some c =>
        have hc : c ∉ List.ofFn cur.decomp := by simpa using List.find?_some hf
        simp [hc, ofFn_update]
    | some p =>
      have h0 : stage ≠ 0 := fun h => by simpa using hstage.1 h
      have hp : pv = p.val := hpv p rfl
      subst hp
      by_cases hm : p ∈ List.ofFn cur.decomp
      · simp [h0, hm, hmemv]
      · simp [h0, hm, hmemv, ofFn_update]
/-- Exact agreement with one `routeStep` of `buildRouteOrdered`: `stage_index = 0` is
`prev = none`, and `prev_axis` is the previous stage axis otherwise. -/
theorem route_step_decomp_refines_routeStep {N M : ℕ} [NeZero N] (pd : Bool)
    (prev : Option (Fin N)) (cur : PencilSpec.Algorithm.DistributedFftRoute.StageLayout N M)
    (a : Fin N) (rank stage_index axis prev_axis : Std.Usize) (decomp : Slice Std.Usize)
    (hrank : rank.val = N) (haxis : axis.val = a.val)
    (hstage : stage_index.val = 0 ↔ prev = none)
    (hprevAxis : ∀ p ∈ prev, prev_axis.val = p.val)
    (hdecomp : vals decomp = List.ofFn (fun t => (cur.decomp t).val)) :
    ∃ r d', route_step_decomp rank stage_index axis prev_axis decomp = ok (r, d') ∧
      match PencilSpec.Algorithm.DistributedFftRoute.routeStep pd prev cur a with
      | none => r = .Err .PreparationFailed ∧ d' = decomp
      | some s => r = .Ok s.distributed ∧ vals d' = List.ofFn (fun t => (s.output.decomp t).val) := by
  obtain ⟨r, d', hm, hpost⟩ := route_step_decomp_spec rank stage_index axis prev_axis decomp
  refine ⟨r, d', hm, ?_⟩
  rw [hdecomp, hrank, haxis, stepDecomp_routeStep pd prev cur a _ _ hstage hprevAxis] at hpost
  cases hs : PencilSpec.Algorithm.DistributedFftRoute.routeStep pd prev cur a with
  | none =>
    rw [hs] at hpost
    exact hpost
  | some s =>
    rw [hs] at hpost
    exact hpost

/-- Under the route invariants (`M < N`, injective decomposition, previous axis local) the
step succeeds and emits a valid stage. -/
theorem route_step_decomp_refines_spec {N M : ℕ} [NeZero N] (hMN : M < N) (pd : Bool)
    (prev : Option (Fin N)) (cur : PencilSpec.Algorithm.DistributedFftRoute.StageLayout N M)
    (a : Fin N) (rank stage_index axis prev_axis : Std.Usize) (decomp : Slice Std.Usize)
    (hinj : Function.Injective cur.decomp) (hlocal : ∀ p ∈ prev, ∀ t, cur.decomp t ≠ p)
    (hrank : rank.val = N) (haxis : axis.val = a.val)
    (hstage : stage_index.val = 0 ↔ prev = none)
    (hprevAxis : ∀ p ∈ prev, prev_axis.val = p.val)
    (hdecomp : vals decomp = List.ofFn (fun t => (cur.decomp t).val)) :
    ∃ s d', PencilSpec.Algorithm.DistributedFftRoute.routeStep pd prev cur a = some s ∧
      PencilSpec.Algorithm.DistributedFftRoute.StageValid pd s ∧
      route_step_decomp rank stage_index axis prev_axis decomp = ok (.Ok s.distributed, d') ∧
      vals d' = List.ofFn (fun t => (s.output.decomp t).val) := by
  obtain ⟨s, hs, -, -, hv⟩ :=
    PencilSpec.Algorithm.DistributedFftRoute.routeStep_valid hMN pd prev cur a hinj hlocal
  obtain ⟨r, d', hm, hpost⟩ := route_step_decomp_refines_routeStep pd prev cur a rank stage_index
    axis prev_axis decomp hrank haxis hstage hprevAxis hdecomp
  rw [hs] at hpost
  exact ⟨s, d', hs, hv, hpost.1 ▸ hm, hpost.2⟩

/-! ## Stage folds -/

/-- Left-to-right checked `usize` product from `acc`; `none` at the first overflow. -/
def checkedProd (acc : ℕ) : List ℕ → Option ℕ
  | [] => some acc
  | x :: xs => if acc * x ≤ Usize.max then checkedProd (acc * x) xs else none

private lemma checkedProd_eq_mul_prod (l : List ℕ) (a p : ℕ) (h : checkedProd a l = some p) :
    p = a * l.prod := by
  induction l generalizing a with
  | nil => simp only [checkedProd, Option.some.injEq] at h; simp [h]
  | cons x xs ih =>
    simp only [checkedProd] at h
    split at h
    · rw [ih _ h, List.prod_cons, Nat.mul_assoc]
    · exact absurd h (by simp)

theorem checkedProd_eq_prod {l : List ℕ} {p : ℕ} (h : checkedProd 1 l = some p) : p = l.prod := by
  simpa using checkedProd_eq_mul_prod l 1 p h

private lemma checked_product_loop_spec (values : Slice Std.Usize) (e product index : Std.Usize)
    (he : e.val ≤ values.length) :
    checked_product_loop values e product index ⦃ r =>
      checkedProd product.val (((vals values).take e.val).drop index.val) = r.map (·.val) ⦄ := by
  have hmax := Slice.length_ineq values
  wp_loop checked_product_loop
    measure (fun st : Std.Usize × Std.Usize => e.val - st.2.val)
    inv (fun st => checkedProd product.val (((vals values).take e.val).drop index.val) =
      checkedProd st.1.val (((vals values).take e.val).drop st.2.val))
  · rintro ⟨p, i⟩ hinv
    dsimp only at hinv ⊢
    unfold checked_product_loop.body
    wp_if_ult hlt | hge
    · have hil : i.val < values.length := by omega
      wp_idx values i as x hx
      have hdrop : ((vals values).take e.val).drop i.val =
          x.val :: ((vals values).take e.val).drop (i.val + 1) := by
        rw [List.drop_eq_getElem_cons (by simp only [List.length_take, List.length_map, Slice.length] at he ⊢; omega)]
        simp [hx]
      wp_checked_mul' hchk | next hnext hle
      · wp_ok (by rw [hinv, hdrop]; simp [checkedProd, not_le.2 hchk])
      · wp_step_i values i as i1 hi1
        wp_ok ⟨by rw [hinv, hdrop]; simp [checkedProd, hle, hnext, hi1], by omega⟩
    · wp_ok (by rw [hinv, List.drop_of_length_le (by simp; omega), checkedProd]; rfl)
  · rfl

theorem fold_dims_spec (ms : Slice Std.Usize) (position extra : Std.Usize) :
    ∃ r, fold_dims ms position extra = ok r ∧
      if ms.length ≤ position.val then r = .Err .PreparationFailed
      else
        match checkedProd 1 ((vals ms).take position.val),
          checkedProd 1 ((vals ms).drop (position.val + 1)) with
        | some lead, some trail =>
          if trail * extra.val ≤ Usize.max then
            ∃ d, r = .Ok d ∧ d.val.map (·.val) =
              [lead, (vals ms)[position.val]!, trail * extra.val]
          else r = .Err .PreparationFailed
        | _, _ => r = .Err .PreparationFailed := by
  apply wp_spec_to_exists
  have hlen := Slice.length_ineq ms
  unfold fold_dims
  by_cases hpos : ms.length ≤ position.val
  · simp only [show position ≥ Slice.len ms by rw [ge_iff_le, UScalar.le_equiv, Slice.len_val]; exact hpos,
      ↓reduceIte, hpos, WP.spec_ok]
  · simp only [show ¬ position ≥ Slice.len ms by rw [ge_iff_le, UScalar.le_equiv, Slice.len_val]; exact hpos,
      ↓reduceIte, hpos]
    wp_bind (checked_product_loop_spec ms position 1#usize 0#usize (by omega)) => o ho
    rw [show checkedProd 1 ((vals ms).take position.val) = o.map (·.val) by simpa using ho]
    cases o with
    | none => simp only [Option.map_none, WP.spec_ok]
    | some lead =>
      simp only [Option.map_some]
      wp_step_i ms position as i1 hi1
      wp_bind (checked_product_loop_spec ms (Slice.len ms) 1#usize i1 (by simp)) => o1 ho1
      rw [show checkedProd 1 ((vals ms).drop (position.val + 1)) = o1.map (·.val) by
        simpa [hi1, slice_map_take_eq_self ms (·.val) (le_refl _)] using ho1]
      cases o1 with
      | none => simp only [Option.map_none, WP.spec_ok]
      | some trail =>
        simp only [Option.map_some]
        wp_checked_mul' hchk | t1 ht1 hle
        · wp_ok (by simp [not_le.2 hchk])
        · simp only [hle, ↓reduceIte]
          have : position.val < ms.length := by omega
          wp_idx ms position as x hx
          apply (WP.spec_ok _).2
          exact ⟨_, rfl, by simp [hx, ht1, List.getElem?_eq_getElem (show position.val < ms.val.length by omega)]⟩

private lemma prod_drop_ofFn : ∀ {N : ℕ} (f : Fin N → ℕ) (k : ℕ),
    ((List.ofFn f).drop k).prod = ∏ j : Fin N, if k ≤ j.val then f j else 1
  | 0, _, _ => by simp
  | _ + 1, f, 0 => by simp [List.prod_ofFn, Fin.prod_univ_succ]
  | _ + 1, f, k + 1 => by
    rw [List.ofFn_succ, List.drop_succ_cons, prod_drop_ofFn, Fin.prod_univ_succ]
    simp

/-- A successful `fold_dims` is `Algorithm.DistributedFftRoute.foldDims`. -/
theorem fold_dims_refines_foldDims {N : ℕ} (ms : Fin N → ℕ) (p : Fin N) (memory : Slice Std.Usize)
    (position extra : Std.Usize) (hms : vals memory = List.ofFn ms) (hp : position.val = p.val)
    (d : Array Std.Usize 3#usize) (h : fold_dims memory position extra = ok (.Ok d)) :
    (d.val.map (·.val)) = [(PencilSpec.Algorithm.DistributedFftRoute.foldDims ms p extra.val).1,
      (PencilSpec.Algorithm.DistributedFftRoute.foldDims ms p extra.val).2.1,
      (PencilSpec.Algorithm.DistributedFftRoute.foldDims ms p extra.val).2.2] := by
  obtain ⟨r, hr, hs⟩ := fold_dims_spec memory position extra
  rw [h] at hr
  cases Result.ok_injective hr
  have hlen : memory.length = N := by simpa using congrArg List.length hms
  simp only [hp, show ¬ memory.length ≤ p.val by omega, ↓reduceIte, hms] at hs
  split at hs
  · next lead trail hl ht =>
    split_ifs at hs
    obtain ⟨d', hd', hdv⟩ := hs
    cases hd'
    rw [hdv, checkedProd_eq_prod hl, checkedProd_eq_prod ht, List.prod_take_ofFn, prod_drop_ofFn,
      Finset.prod_filter]
    simp [PencilSpec.Algorithm.DistributedFftRoute.foldDims,
      PencilSpec.Algorithm.DistributedFftRoute.maskBelow,
      PencilSpec.Algorithm.DistributedFftRoute.maskAbove]
  · cases hs

private lemma array3_eq (dims : Array Std.Usize 3#usize) : ∃ a b c, dims.val = [a, b, c] := by
  have hl : dims.val.length = 3 := dims.property
  rcases hv : dims.val with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨_, _⟩⟩⟩⟩ <;> simp_all

private lemma array3_idx {β : Type} (dims : Array Std.Usize 3#usize) (a b c : Std.Usize)
    (hd : dims.val = [a, b, c]) (i v : Std.Usize) (P : β → Prop) (k : Std.Usize → Result β)
    (hi : i.val < 3) (hv : [a, b, c][i.val] = v) (hk : k v ⦃ P ⦄) :
    Std.bind (Array.index_usize dims i) k ⦃ P ⦄ := by
  wp_bind (Array.index_usize_spec dims i (by simp [hd]; exact hi)) => x hx
  simpa [hx, hd, hv] using hk

local macro "wp_arr3" d:ident a:ident b:ident c:ident hd:ident i:term:max v:ident : tactic =>
  `(tactic| refine array3_idx $d $a $b $c $hd $i $v _ _ (by decide) rfl ?_)

theorem fold_strides_spec (dims : Array Std.Usize 3#usize) :
    ∃ r, fold_strides dims = ok r ∧
      if Isize.max < ((avals dims)[0]! : ℤ) ∨ Isize.max < ((avals dims)[1]! : ℤ) ∨
          Isize.max < ((avals dims)[0]! * (avals dims)[1]! : ℤ)
      then r = .Err .PreparationFailed
      else ∃ s, r = .Ok s ∧ s.val.map (fun x : Std.Isize => x.val) =
        ([1, ((avals dims)[0]! : ℤ), ((avals dims)[0]! * (avals dims)[1]! : ℤ)] : List ℤ) := by
  obtain ⟨B, hImax, hImin, hUmax, hIb, hUb, hB⟩ := platform
  have hmax := hcast_isize_max
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  apply wp_spec_to_exists
  unfold fold_strides
  wp_arr3 dims a b c hd 0#usize a
  simp only [avals, hd, lift, bind_ok]
  by_cases ha : Isize.max < (a.val : ℤ)
  · simp [show a > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega, ha]
  · simp only [show ¬ a > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega, ↓reduceIte]
    wp_arr3 dims a b c hd 1#usize b
    by_cases hb : Isize.max < (b.val : ℤ)
    · simp [show b > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega, hb]
    · simp only [show ¬ b > IScalar.hcast .Usize core.num.Isize.MAX by rw [gt_iff_lt, UScalar.lt_equiv]; omega,
        ↓reduceIte]
      have hca := hcast_usize_isize a (by omega)
      have hcb := hcast_usize_isize b (by omega)
      have hchk := Isize.checked_mul_bv_spec (UScalar.hcast .Isize a) (UScalar.hcast .Isize b)
      rw [hca, hcb] at hchk
      have hab0 : (0 : ℤ) ≤ (a.val : ℤ) * b.val := Int.mul_nonneg (by omega) (by omega)
      simp only [Isize.checked_mul]
      cases hm : core.num.checked_mul_IScalar (UScalar.hcast .Isize a) (UScalar.hcast .Isize b) with
      | none =>
        rw [hm] at hchk
        simp [show Isize.max < (a.val : ℤ) * b.val by by_contra hc; exact hchk ⟨by omega, by omega⟩]
      | some z =>
        rw [hm] at hchk
        obtain ⟨-, hle, hz, -⟩ := hchk
        simp [ha, hb, not_lt.2 hle, hca, hz]

theorem fold_len_spec (dims : Array Std.Usize 3#usize) :
    ∃ r, fold_len dims = ok r ∧
      match checkedProd 1 (avals dims) with
      | some n => ∃ len, r = .Ok len ∧ len.val = n
      | none => r = .Err .PreparationFailed := by
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  apply wp_spec_to_exists
  unfold fold_len
  wp_arr3 dims a b c hd 0#usize a
  wp_arr3 dims a b c hd 1#usize b
  simp only [avals, hd, List.map_cons, List.map_nil, checkedProd, Nat.one_mul,
    usize_val_le_max a, ↓reduceIte]
  wp_checked_mul' hab | ab hab' hle
  · wp_ok (by simp [not_le.2 hab])
  · simp only [hle, ↓reduceIte]
    wp_arr3 dims a b c hd 2#usize c
    wp_checked_mul' habc | n hn hle2
    · rw [hab'] at habc; wp_ok (by simp [not_le.2 habc])
    · rw [hab'] at hn hle2; wp_ok (by simp [hle2, hn])

/-- `fold_len_spec`'s checked product is `Algorithm.R2rRequest.checkedFoldLen`, the
`Fold::len` failure that `r2rRequest_and_prepare_refines_r2rError` excludes. -/
theorem checkedProd_eq_checkedFoldLen (a b c : ℕ) (ha : a ≤ Usize.max) :
    checkedProd 1 [a, b, c] = PencilSpec.Algorithm.R2rRequest.checkedFoldLen Usize.max (a, b, c) := by
  simp only [checkedProd, Nat.one_mul, ha, ↓reduceIte,
    PencilSpec.Algorithm.R2rRequest.checkedFoldLen]
  by_cases h1 : a * b ≤ Usize.max <;> by_cases h2 : a * b * c ≤ Usize.max <;> simp [h1, h2]

theorem fold_len_zero_iff (dims : Array Std.Usize 3#usize) (len : Std.Usize)
    (h : fold_len dims = ok (.Ok len)) :
    len.val = 0 ↔ ∃ x ∈ dims.val, x.val = 0 := by
  obtain ⟨a, b, c, hd⟩ := array3_eq dims
  obtain ⟨r, hr, hs⟩ := fold_len_spec dims
  rw [h] at hr
  cases Result.ok_injective hr
  split at hs
  · next n hn =>
    obtain ⟨len', hl', hlen⟩ := hs
    cases hl'
    rw [hlen, checkedProd_eq_prod hn]
    simp [avals, hd]
  · cases hs

/-- Left to right, not zero first: `[usize::MAX, 2, 0]` overflows before the zero. -/
theorem fold_len_left_to_right (dims : Array Std.Usize 3#usize)
    (h : avals dims = [Usize.max, 2, 0]) :
    fold_len dims = ok (.Err .PreparationFailed) := by
  obtain ⟨B, hImax, hImin, hUmax, hIb, hUb, hB⟩ := platform
  obtain ⟨r, hr, hs⟩ := fold_len_spec dims
  rw [h] at hs
  simp only [checkedProd, Nat.one_mul, le_refl, ↓reduceIte,
    show ¬ Usize.max * 2 ≤ Usize.max by omega] at hs
  rw [hr, hs]

/-! ## Endpoint chunks and layout -/

theorem endpoint_chunk_refines_spec (batch_count chunk_start : Std.Usize) :
    (∃ c, endpoint_chunk_count batch_count = ok c ∧
      c.val = PencilSpec.Algorithm.Preflight.chunkCount
        PencilSpec.Algorithm.SpectrumValidation.endpointBatchChunk batch_count.val) ∧
    (if chunk_start.val ≤ batch_count.val then
      ∃ len, endpoint_chunk_len batch_count chunk_start = ok (.Ok len) ∧
        len.val = min (batch_count.val - chunk_start.val) 1024
    else endpoint_chunk_len batch_count chunk_start = ok (.Err .PreparationFailed)) := by
  have hc : ENDPOINT_BATCH_CHUNK.val = 1024 := by simp [ENDPOINT_BATCH_CHUNK]
  constructor
  · obtain ⟨z, hz, hzv⟩ := wp_spec_to_exists
      (core.num.Usize.div_ceil.spec batch_count ENDPOINT_BATCH_CHUNK (by omega))
    refine ⟨z, hz, ?_⟩
    rw [hzv, Nat.ceilDiv_eq_add_pred_div, hc]
    rfl
  · unfold endpoint_chunk_len
    by_cases hle : chunk_start.val ≤ batch_count.val
    · have hng : ¬ chunk_start > batch_count := by rw [gt_iff_lt, UScalar.lt_equiv]; omega
      obtain ⟨z, hz, hzv, -⟩ := wp_spec_to_exists (UScalar.sub_spec (x := batch_count)
        (y := chunk_start) hle)
      simp only [hle, ↓reduceIte, hng, hz, lift, bind_ok]
      refine ⟨_, rfl, ?_⟩
      simp [hzv, hc]
    · have hg : chunk_start > batch_count := by rw [gt_iff_lt, UScalar.lt_equiv]; omega
      simp only [hle, ↓reduceIte, hg]

/-- The caller's `chunk_index * ENDPOINT_BATCH_CHUNK` and `chunk_start + chunk_len` never
overflow, even at `batch_count = usize::MAX`, and each chunk is `chunkBatches`. -/
theorem endpoint_chunk_caller_safe (B : ℕ) (hB : B ≤ Usize.max) (c : ℕ)
    (hc : c < PencilSpec.Algorithm.Preflight.chunkCount
      PencilSpec.Algorithm.SpectrumValidation.endpointBatchChunk B) :
    c * 1024 ≤ Usize.max ∧ c * 1024 ≤ B ∧ c * 1024 + min (B - c * 1024) 1024 ≤ B ∧
      (PencilSpec.Algorithm.SpectrumValidation.chunkBatches B c).length =
        min (B - c * 1024) 1024 := by
  simp only [PencilSpec.Algorithm.Preflight.chunkCount,
    PencilSpec.Algorithm.SpectrumValidation.endpointBatchChunk,
    PencilSpec.Algorithm.SpectrumValidation.chunkBatches, List.length_range', and_true] at hc ⊢
  omega

private lemma parse_alg_error_iff (v l a g s r : ℕ) (hl : l ≤ Usize.max) (hr : r ≤ Usize.max)
    (hmax : 2 ≤ Usize.max) :
    PencilSpec.Algorithm.SpectrumValidation.parseBoundaryEndpointLayout v l a g s r = .error () ↔
      0 < v ∧ (l = 0 ∨ a = 0 ∨ s = 0 ∨ r = 0 ∨ v % l ≠ 0 ∨ Usize.max < g + a ∨
        Usize.max < a * s ∨ r / 2 + 1 < g + a ∨ l % (a * s) ≠ 0) := by
  have hm : Usize.max < a * s → l % (a * s) = l := fun h => Nat.mod_eq_of_lt (by omega)
  unfold PencilSpec.Algorithm.SpectrumValidation.parseBoundaryEndpointLayout
  split_ifs <;> simp <;> omega

/-- The kernel layout of a parsed algorithm layout. -/
def LayoutMatches (k : BoundaryEndpointLayoutKernel)
    (l : PencilSpec.Algorithm.SpectrumValidation.Layout) : Prop :=
  k.complex_len.val = l.complexLen ∧ k.axis_end.val = l.axisEnd ∧
    k.line_block.val = l.lineBlock ∧ k.outer_count.val = l.outerCount ∧
    k.batch_count.val = l.batchCount ∧ k.plane_count.val = l.planeCount

theorem parse_boundary_endpoint_layout_refines_spec (values_len local_len local_axis_len
    global_axis_start stride real_len : Std.Usize) :
    ∃ r, parse_boundary_endpoint_layout values_len local_len local_axis_len global_axis_start
        stride real_len = ok r ∧
      match PencilSpec.Algorithm.SpectrumValidation.parseBoundaryEndpointLayout values_len.val
          local_len.val local_axis_len.val global_axis_start.val stride.val real_len.val with
      | .ok none => r = .Ok none
      | .ok (some l) => ∃ k, r = .Ok (some k) ∧ LayoutMatches k l
      | .error () => r = .Err .PreparationFailed := by
  have hrb : real_len.val ≤ Usize.max := usize_val_le_max real_len
  have hlb : local_len.val ≤ Usize.max := usize_val_le_max local_len
  apply wp_spec_to_exists
  unfold parse_boundary_endpoint_layout
  simp only [usize_eq_zero_iff, PencilSpec.Algorithm.SpectrumValidation.parseBoundaryEndpointLayout]
  by_cases hv : values_len.val = 0
  · simp [hv]
  by_cases hl0 : local_len.val = 0; · simp [hv, hl0]
  by_cases ha0 : local_axis_len.val = 0; · simp [hv, hl0, ha0]
  by_cases hs0 : stride.val = 0; · simp [hv, hl0, ha0, hs0]
  by_cases hr0 : real_len.val = 0; · simp [hv, hl0, ha0, hs0, hr0]
  simp only [hv, hl0, ha0, hs0, hr0, ↓reduceIte, core.num.Usize.is_multiple_of,
    UScalar.is_multiple_of, bind_ok, false_or]
  by_cases hvm : values_len.val % local_len.val = 0
  swap
  · simp [hvm]
  obtain ⟨cl, hcl, hclv⟩ := half_spectrum_len_refines_spec real_len
  have hcl' : cl.val = real_len.val / 2 + 1 := hclv
  simp only [hvm, beq_self_eq_true, ↓reduceIte, hcl, bind_ok, ne_eq, not_true_eq_false]
  wp_checked_add' hadd | axis_end hae' _hle
  · wp_ok (by simp [show real_len.val / 2 + 1 < global_axis_start.val + local_axis_len.val by omega])
  · wp_checked_mul' hmul | line_block hlb2 _hle2
    · wp_ok (by simp [show local_len.val % (local_axis_len.val * stride.val) ≠ 0 by
        rw [Nat.mod_eq_of_lt (by omega)]; exact hl0])
    · by_cases hgt : real_len.val / 2 + 1 < global_axis_start.val + local_axis_len.val
      · simp [show axis_end > cl by rw [gt_iff_lt, UScalar.lt_equiv]; omega, hgt]
      have hlb0 : line_block.val ≠ 0 := by rw [hlb2]; exact Nat.mul_ne_zero ha0 hs0
      simp only [show ¬ axis_end > cl by rw [gt_iff_lt, UScalar.lt_equiv]; omega, hlb0,
        ↓reduceIte, hgt, false_or]
      by_cases hlm : local_len.val % (local_axis_len.val * stride.val) = 0
      swap
      · simp [hlb2, hlm]
      obtain ⟨q, hq, hqv⟩ := UScalar.div_spec local_len hlb0
      obtain ⟨q2, hq2, hq2v⟩ := UScalar.div_spec values_len hl0
      simp only [hlb2, hlm, beq_self_eq_true, ↓reduceIte, hq, hq2, bind_ok]
      by_cases h2 : real_len.val % 2 = 0 <;>
        simp [h2, LayoutMatches, PencilSpec.Algorithm.SpectrumValidation.layoutOf,
          PencilSpec.Algorithm.SpectrumValidation.planeCount, hcl', hae', hlb2, hqv, hq2v]

private lemma parse_layout_alg_iff (v l a g s r : Std.Usize) :
    (parse_boundary_endpoint_layout v l a g s r = ok (.Err .PreparationFailed) ↔
      PencilSpec.Algorithm.SpectrumValidation.parseBoundaryEndpointLayout
        v.val l.val a.val g.val s.val r.val = .error ()) ∧
    ∀ k, parse_boundary_endpoint_layout v l a g s r = ok (.Ok (some k)) →
      ∃ lo, PencilSpec.Algorithm.SpectrumValidation.parseBoundaryEndpointLayout
        v.val l.val a.val g.val s.val r.val = .ok (some lo) ∧ LayoutMatches k lo := by
  obtain ⟨res, hr, hm⟩ := parse_boundary_endpoint_layout_refines_spec v l a g s r
  rw [hr]
  rcases halg : PencilSpec.Algorithm.SpectrumValidation.parseBoundaryEndpointLayout
      v.val l.val a.val g.val s.val r.val with _ | _ | lo <;>
    rw [halg] at hm
  · exact ⟨by simp [hm], fun k hk => by simp [hm] at hk⟩
  · exact ⟨by simp [hm], fun k hk => by simp [hm] at hk⟩
  · obtain ⟨k', hk', hmatch⟩ := hm
    exact ⟨by simp [hk'], fun k hk => ⟨lo, rfl, by
      have heq := Result.ok_injective hk
      rw [hk'] at heq; cases heq; exact hmatch⟩⟩

/-- Error completeness: `values_len = 0` wins, then every failing check, `real_len = 0`
and both checked overflows included. -/
theorem parse_boundary_endpoint_layout_err_iff (values_len local_len local_axis_len
    global_axis_start stride real_len : Std.Usize) :
    parse_boundary_endpoint_layout values_len local_len local_axis_len global_axis_start
        stride real_len = ok (.Err .PreparationFailed) ↔
      0 < values_len.val ∧ (local_len.val = 0 ∨ local_axis_len.val = 0 ∨ stride.val = 0 ∨
        real_len.val = 0 ∨ values_len.val % local_len.val ≠ 0 ∨
        Usize.max < global_axis_start.val + local_axis_len.val ∨
        Usize.max < local_axis_len.val * stride.val ∨
        real_len.val / 2 + 1 < global_axis_start.val + local_axis_len.val ∨
        local_len.val % (local_axis_len.val * stride.val) ≠ 0) := by
  have := usize_max_ge
  exact (parse_layout_alg_iff _ _ _ _ _ _).1.trans
    (parse_alg_error_iff _ _ _ _ _ _ (usize_val_le_max _) (usize_val_le_max _) (by omega))

theorem parse_boundary_endpoint_layout_empty (local_len local_axis_len global_axis_start
    stride real_len : Std.Usize) :
    parse_boundary_endpoint_layout 0#usize local_len local_axis_len global_axis_start stride
      real_len = ok (.Ok none) := by
  unfold parse_boundary_endpoint_layout; simp

theorem parse_boundary_endpoint_layout_sound (values_len local_len local_axis_len
    global_axis_start stride real_len : Std.Usize) (k : BoundaryEndpointLayoutKernel)
    (h : parse_boundary_endpoint_layout values_len local_len local_axis_len global_axis_start
      stride real_len = ok (.Ok (some k))) :
    0 < real_len.val ∧
      k.complex_len.val = PencilSpec.Spec.FftApi.halfSpectrumLen real_len.val ∧
      k.plane_count.val = (if 2 ∣ real_len.val then 2 else 1) ∧
      LayoutMatches k (PencilSpec.Algorithm.SpectrumValidation.layoutOf values_len.val
        local_len.val local_axis_len.val global_axis_start.val stride.val real_len.val) := by
  obtain ⟨lo, halg, hmatch⟩ := (parse_layout_alg_iff _ _ _ _ _ _).2 k h
  obtain ⟨-, -, -, -, hr0, -, -, -, rfl⟩ :=
    PencilSpec.Algorithm.SpectrumValidation.parse_eq_some halg
  refine ⟨hr0, hmatch.1, ?_, hmatch⟩
  rw [hmatch.2.2.2.2.2]
  simp [PencilSpec.Algorithm.SpectrumValidation.layoutOf,
    PencilSpec.Algorithm.SpectrumValidation.planeCount, Nat.dvd_iff_mod_eq_zero]

/-! ## R2R kind indices and DHT axes -/

/-- The values of a slice of optional `usize` kind indices. -/
abbrev kvals (s : Slice (Option Std.Usize)) : List (Option ℕ) := s.val.map (Option.map (·.val))

private lemma clear_option_usize_spec (out : Slice (Option Std.Usize)) :
    clear_option_usize out ⦃ s => s.val = List.replicate out.val.length none ⦄ := by
  have hol : out.length = out.val.length := rfl
  wp_slice_loop clear_option_usize clear_option_usize_loop body clear_option_usize_loop.body
    measure (fun st : Slice (Option Std.Usize) × Std.Usize => out.length - st.2.val)
    inv (fun st => st.2.val ≤ out.length ∧ st.1.length = out.length ∧
      st.1.val = List.replicate st.2.val none ++ out.val.drop st.2.val)
    as ⟨s, i⟩ ⟨hi, hl, hs⟩ if hlt | hlt
  · wp_bind (Slice.index_mut_usize_spec s i hlt) as ⟨o, back⟩ ⟨-, hback⟩
    simp only [core.option.Option.take]
    wp_step_i s i as i1 hi1'
    simp only [WP.spec_ok, hback]
    refine ⟨⟨by omega, by simp [hl], ?_⟩, by omega⟩
    have h := set_append_drop (List.replicate i.val (none : Option Std.Usize)) out.val none (by simp; omega)
    simp only [List.length_replicate] at h
    rw [Slice.set_val_eq, hs, h, hi1', List.replicate_succ']; simp
  · wp_ok (by rw [hs, show i.val = out.val.length by omega, List.drop_of_length_le (by simp), List.append_nil])

private lemma bind_kind_indices_spec (listed : Slice Std.Usize) (single : Bool)
    (out : Slice (Option Std.Usize)) (hin : ∀ a ∈ vals listed, a < out.length) :
    bind_kind_indices listed single out ⦃ s => s.length = out.length ∧
      ((vals listed).Nodup → ∀ j (hj : j < listed.length),
        (kvals s)[(vals listed)[j]'(by simpa using hj)]? = some (some (if single then 0 else j))) ∧
      ∀ a, a ∉ vals listed → (kvals s)[a]? = (kvals out)[a]? ⦄ := by
  wp_slice_loop' bind_kind_indices bind_kind_indices_loop body bind_kind_indices_loop.body
    measure (fun st : Slice (Option Std.Usize) × Std.Usize => listed.length - st.2.val)
    inv (fun st => st.2.val ≤ listed.length ∧ st.1.length = out.length ∧
      ((vals listed).Nodup → ∀ j (hj : j < listed.length), j < st.2.val →
        (kvals st.1)[(vals listed)[j]'(by simpa using hj)]? = some (some (if single then 0 else j))) ∧
      ∀ a, a ∉ (vals listed).take st.2.val → (kvals st.1)[a]? = (kvals out)[a]?)
    as ⟨s, i⟩ ⟨hi, hl, hset, hrest⟩ if hlt | hlt
  · obtain ⟨v, hvok, hvv⟩ : ∃ v : Std.Usize,
        (if single then ok 0#usize else ok i : Result Std.Usize) = ok v ∧
          v.val = if single then 0 else i.val := by cases single <;> simp
    rw [hvok, bind_ok]
    wp_idx listed i as x hx
    have hxv : x.val = (vals listed)[i.val]'(by simpa using hlt) := by simp [hx]
    have hxo : x.val < out.length := hin _ (by rw [hxv]; exact List.getElem_mem _)
    have : x.val < s.length := hl ▸ hxo
    wp_upd s x _ as s1 hs1
    wp_step_i listed i as i1 hi1'
    wp_ok
    have htake := vals_take_succ listed i.val x hlt hx
    have hkv : kvals s1 = (kvals s).set x.val (some (if single then 0 else i.val)) := by
      rw [hs1, kvals, Slice.set_val_eq, List.map_set, Option.map_some, hvv]
    refine ⟨⟨by omega, by simp [hs1, hl], fun hnd j hj hji1 => ?_, fun a ha => ?_⟩, by omega⟩
    · rw [hkv, List.getElem?_set]
      by_cases hji : j = i.val
      · subst hji; simp [← hxv, hl, hxo]
      · have hne : (vals listed)[j]'(by simpa using hj) ≠ x.val :=
          fun h => hji ((hnd.getElem_inj_iff).mp (hxv ▸ h))
        simp only [Ne.symm hne, ↓reduceIte]; exact hset hnd j hj (by omega)
    · rw [hi1', htake] at ha
      have hax : a ≠ x.val := fun h => ha (by simp [h])
      rw [hkv, List.getElem?_set, ite_eq_right (Ne.symm hax)]
      exact hrest a (fun h => ha (List.mem_append_left _ h))
  · wp_ok ⟨hl, fun hnd j hj => hset hnd j hj (by omega), fun a ha =>
      hrest a (by rwa [slice_map_take_eq_self listed _ hlt])⟩
  · exact ⟨by simp, rfl, fun _ j _ hj => absurd hj (by simp), fun a _ => rfl⟩

private lemma set_listed_flags_spec (listed : Slice Std.Usize) (out : Slice Bool)
    (hin : ∀ a ∈ vals listed, a < out.length) (hout : out.val = List.replicate out.length false) :
    set_listed_flags listed out ⦃ s =>
      s.val = (List.range out.length).map (fun a => decide (a ∈ vals listed)) ⦄ := by
  wp_slice_loop' set_listed_flags set_listed_flags_loop body set_listed_flags_loop.body
    measure (fun st : Slice Bool × Std.Usize => listed.length - st.2.val)
    inv (fun st => st.2.val ≤ listed.length ∧ st.1.length = out.length ∧
      st.1.val = (List.range out.length).map (fun a => decide (a ∈ (vals listed).take st.2.val)))
    as ⟨s, i⟩ ⟨hi, hsl, hs⟩ if hlt | hlt
  · wp_idx listed i as x hx
    have htake := vals_take_succ listed i.val x hlt hx
    have hxo : x.val < out.length := hin _ (List.mem_of_mem_take
      (by rw [htake]; simp : x.val ∈ (vals listed).take (i.val + 1)))
    have : x.val < s.length := hsl ▸ hxo
    wp_upd s x true as s1 hs1
    wp_step_i listed i as i1 hi1'
    wp_ok; refine ⟨⟨by omega, by simp [hs1, hsl], ?_⟩, by omega⟩
    rw [hs1, Slice.set_val_eq, hs, hi1', htake]
    apply List.ext_getElem (by simp); intro n h1 h2
    simp only [List.getElem_set, List.getElem_map, List.getElem_range, List.mem_append,
      List.mem_singleton]
    by_cases hn : x.val = n <;> simp [hn, Ne.symm]
  · wp_ok (by rw [hs, slice_map_take_eq_self listed _ hlt])
  · refine ⟨by simp, rfl, ?_⟩
    rw [hout]; apply List.ext_getElem (by simp); intro n _ _; simp

/-- `assign_r2r_kind_indices` on all inputs: `InvalidKinds` first, then `InvalidAxisIndex`, both
with `out_kind_index` unchanged; on `Ok` every listed axis at position `j` takes index `0` for
one shared kind and `j` otherwise, and every other axis `None`. -/
theorem assign_r2r_kind_indices_spec (listed : Slice Std.Usize) (kinds_len : Std.Usize)
    (out : Slice (Option Std.Usize)) :
    ∃ r out', assign_r2r_kind_indices listed kinds_len out = ok (r, out') ∧
      if kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length then
        r = .Err (.InvalidKinds (Slice.len listed) kinds_len) ∧ out' = out
      else if ∃ a ∈ vals listed, out.length ≤ a then r = .Err .InvalidAxisIndex ∧ out' = out
      else r = .Ok () ∧ out'.length = out.length ∧ ((vals listed).Nodup →
        (∀ j (hj : j < listed.length), (kvals out')[(vals listed)[j]'(by simpa using hj)]? =
          some (some (if kinds_len.val = 1 then 0 else j))) ∧
        ∀ a < out.length, a ∉ vals listed → (kvals out')[a]? = some none) := by
  apply wp_spec_to_exists2
  unfold assign_r2r_kind_indices
  have hbody : ∀ (single : Bool), (single = true ↔ kinds_len.val = 1) →
      (do
        let b ← all_below listed (Slice.len out)
        if b then
          let out1 ← clear_option_usize out
          let out2 ← bind_kind_indices listed single out1
          ok (core.result.Result.Ok (), out2)
        else ok (core.result.Result.Err RouteKernelError.InvalidAxisIndex, out)) ⦃ v =>
        if ∃ a ∈ vals listed, out.length ≤ a then v.1 = .Err .InvalidAxisIndex ∧ v.2 = out
        else v.1 = .Ok () ∧ v.2.length = out.length ∧ ((vals listed).Nodup →
          (∀ j (hj : j < listed.length), (kvals v.2)[(vals listed)[j]'(by simpa using hj)]? =
            some (some (if kinds_len.val = 1 then 0 else j))) ∧
          ∀ a < out.length, a ∉ vals listed → (kvals v.2)[a]? = some none) ⦄ := by
    intro single hsingle
    refine all_below_cases listed (Slice.len out) _ _ (fun hall hex => ?_) (fun hex => ?_)
    · simp only [Slice.len_val] at hall hex
      have hex' : ¬ ∃ a ∈ vals listed, out.length ≤ a := hex
      simp only [↓reduceIte, hex']
      wp_bind (clear_option_usize_spec out) => s hs
      have hsl : s.length = out.length := by simp [Slice.length, hs]
      wp_bind (bind_kind_indices_spec listed single s (by rw [hsl]; exact hall)) as s2 ⟨hl2, hset, hrest⟩
      wp_ok; refine ⟨rfl, by rw [hl2, hsl], fun hnd => ⟨fun j hj => ?_, fun a ha hna => ?_⟩⟩
      · rw [hset hnd j hj]
        by_cases h1 : single = true <;> simp [h1, hsingle.1, mt hsingle.2]
      · rw [hrest a hna, kvals, hs, List.map_replicate]
        simp [show a < out.val.length from ha]
    · simp only [Slice.len_val] at hex
      have hex' : ∃ a ∈ vals listed, out.length ≤ a := hex
      simp only [Bool.false_eq_true, ↓reduceIte, hex', WP.spec_ok, and_self]
  by_cases h1 : kinds_len.val = 1
  · simp only [usize_bne_false (x := kinds_len) (y := 1#usize) h1, Bool.false_eq_true,
      ↓reduceIte, show ¬ (kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length) by omega]
    exact hbody _ (by simp [UScalar.eq_equiv, h1])
  · simp only [usize_bne_true (x := kinds_len) (y := 1#usize) h1, ↓reduceIte]
    by_cases h2 : kinds_len.val = listed.length
    · simp only [usize_bne_false (x := kinds_len) (y := Slice.len listed) (by simpa using h2),
        Bool.false_eq_true, ↓reduceIte, show ¬ (kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length) by omega]
      exact hbody _ (by simp [h1])
    · simp only [usize_bne_true (x := kinds_len) (y := Slice.len listed) (by simpa using h2),
        ↓reduceIte, WP.spec_ok, ne_eq, h1, not_false_eq_true, h2, and_self]


/-- `assign_dht_axes` on all inputs: `InvalidAxisIndex` with `out_selected` unchanged, or
exactly the listed axes flagged. -/
theorem assign_dht_axes_spec (listed : Slice Std.Usize) (out : Slice Bool) :
    ∃ r out', assign_dht_axes listed out = ok (r, out') ∧
      if ∃ a ∈ vals listed, out.length ≤ a then r = .Err .InvalidAxisIndex ∧ out' = out
      else r = .Ok () ∧
        out'.val = (List.range out.length).map (fun a => decide (a ∈ vals listed)) := by
  apply wp_spec_to_exists2
  unfold assign_dht_axes
  refine all_below_cases listed (Slice.len out) _ _ (fun hall hex => ?_) (fun hex => ?_)
  · simp only [Slice.len_val] at hall hex
    have hex' : ¬ ∃ a ∈ vals listed, out.length ≤ a := hex
    simp only [↓reduceIte, hex']
    wp_bind (clear_flags_spec out) => s hs
    have hsl : s.length = out.length := by simp [Slice.length, hs]
    wp_bind (set_listed_flags_spec listed s (by rw [hsl]; exact hall) (by rw [hs, hsl])) => s2 hs2
    wp_ok ⟨rfl, by rw [hs2, hsl]⟩
  · simp only [Slice.len_val] at hex
    have hex' : ∃ a ∈ vals listed, out.length ≤ a := hex
    simp only [Bool.false_eq_true, ↓reduceIte, hex', WP.spec_ok, and_self]

private lemma vals_resolved {N : ℕ} {listed : Slice Std.Usize} {resolved : List (Fin N)}
    (hl : vals listed = resolved.map (·.val)) (hnd : resolved.Nodup) :
    (vals listed).Nodup ∧ listed.length = resolved.length ∧ ∀ a ∈ vals listed, a < N := by
  refine ⟨hl ▸ hnd.map Fin.val_injective, by rw [← vals_length, hl, List.length_map], ?_⟩
  intro a ha
  rw [hl] at ha
  obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha
  exact x.isLt

/-- With resolved axes and no shape, the kernel plus `r2r_request`'s `kinds[index]` lookup is
`Algorithm.R2rRequest.r2rRequestValidate`: `InvalidKinds` exactly when it rejects the kind count
(`out_kind_index` unchanged), and otherwise index `0` for one shared kind and `j` at listed
position `j`, `None` elsewhere, so every axis gets the kind
`Algorithm.DistributedFftRoute.bindKinds` binds to it. -/
theorem assign_r2r_kind_indices_refines_r2rRequest {N : ℕ} (rawAxes : List ℤ)
    (kinds : List PencilSpec.Spec.Fft.R2rKind) (resolved : List (Fin N)) (listed : Slice Std.Usize)
    (kinds_len : Std.Usize) (out : Slice (Option Std.Usize))
    (hres : PencilSpec.Spec.FftApi.resolveAxes N rawAxes = some resolved)
    (hl : vals listed = resolved.map (·.val)) (hk : kinds_len.val = kinds.length)
    (hN : out.length = N) :
    ∃ r out', assign_r2r_kind_indices listed kinds_len out = ok (r, out') ∧
      match PencilSpec.Algorithm.R2rRequest.r2rRequestValidate N rawAxes none kinds with
      | .error e => e = .invalidKinds ∧
          r = .Err (.InvalidKinds (Slice.len listed) kinds_len) ∧ out' = out
      | .ok (_, bound) => r = .Ok () ∧ out'.length = N ∧
          (∀ j (hj : j < listed.length), (kvals out')[(vals listed)[j]'(by simpa using hj)]? =
            some (some (if kinds_len.val = 1 then 0 else j))) ∧
          (∀ a < N, a ∉ vals listed → (kvals out')[a]? = some none) ∧
          ∀ a : Fin N, (((kvals out')[a.val]?).getD none).bind (kinds[·]?) = bound a := by
  have hnd := PencilSpec.Spec.FftApi.resolveAxes_nodup N rawAxes resolved hres
  obtain ⟨hlnd, hlen, hin⟩ := vals_resolved hl hnd
  obtain ⟨r, out', he, hs⟩ := assign_r2r_kind_indices_spec listed kinds_len out
  refine ⟨r, out', he, ?_⟩
  have hex : ¬ ∃ a ∈ vals listed, out.length ≤ a := by
    rintro ⟨a, ha, hle⟩
    exact absurd (hin a ha) (by omega)
  unfold PencilSpec.Algorithm.R2rRequest.r2rRequestValidate
  simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte, hres]
  by_cases hbad : kinds.length ≠ 1 ∧ kinds.length ≠ resolved.length
  · have hbad' : kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length := by omega
    rw [ite_eq_left hbad'] at hs
    rw [ite_eq_left hbad]
    exact ⟨rfl, hs⟩
  · have hgood : ¬ (kinds_len.val ≠ 1 ∧ kinds_len.val ≠ listed.length) := by omega
    rw [ite_eq_right hgood, ite_eq_right hex] at hs
    obtain ⟨hr, hol, hcontent⟩ := hs
    obtain ⟨hset, hrest⟩ := hcontent hlnd
    rw [ite_eq_right hbad]
    refine ⟨hr, hol.trans hN, hset, fun a ha hna => hrest a (hN ▸ ha) hna, fun a => ?_⟩
    have hlen' : kinds.length = 1 ∨ kinds.length = resolved.length := by omega
    by_cases ha : a ∈ resolved
    · obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp ha
      have hj' : j < listed.length := by omega
      have hv : (vals listed)[j]'(by simpa using hj') = resolved[j].val := by simp [hl]
      rw [PencilSpec.Algorithm.R2rRequest.bindKinds_getElem resolved hnd kinds hlen' j hj, ← hv,
        hset j hj', hk]
      rfl
    · have hna : a.val ∉ vals listed := by
        rw [hl]
        intro h
        obtain ⟨b, hb, hba⟩ := List.mem_map.1 h
        exact ha (Fin.ext hba ▸ hb)
      rw [hrest a.val (hN ▸ a.isLt) hna]
      simp only [Option.getD_some, Option.bind_none,
        PencilSpec.Algorithm.DistributedFftRoute.bindKinds]
      rw [List.idxOf?_eq_none_iff.mpr ha, Option.bind_none]

/-- With resolved axes and no shape, `assign_dht_axes` succeeds and flags exactly the axes
`Algorithm.R2rRequest.dhtRequestValidate` selects. -/
theorem assign_dht_axes_refines_dhtRequest {N : ℕ} (rawAxes : List ℤ) (resolved : List (Fin N))
    (listed : Slice Std.Usize) (out : Slice Bool)
    (hres : PencilSpec.Spec.FftApi.resolveAxes N rawAxes = some resolved)
    (hl : vals listed = resolved.map (·.val)) (hN : out.length = N) :
    ∃ out', assign_dht_axes listed out = ok (.Ok (), out') ∧
      (∀ a < out.length, out'.val[a]? = some true ↔ a ∈ vals listed) ∧
      ∃ sel, PencilSpec.Algorithm.R2rRequest.dhtRequestValidate N rawAxes none = .ok sel ∧
        ∀ a : Fin N, out'.val[a.val]? = some (sel a) := by
  have hnd := PencilSpec.Spec.FftApi.resolveAxes_nodup N rawAxes resolved hres
  obtain ⟨-, -, hin⟩ := vals_resolved hl hnd
  obtain ⟨r, out', he, hs⟩ := assign_dht_axes_spec listed out
  have hex : ¬ ∃ a ∈ vals listed, out.length ≤ a := by
    rintro ⟨a, ha, hle⟩
    exact absurd (hin a ha) (by omega)
  simp only [hex, ↓reduceIte] at hs
  obtain ⟨rfl, hv⟩ := hs
  refine ⟨out', he, fun a ha => by simp [hv, ha], fun a => decide (a ∈ resolved), ?_, fun a => ?_⟩
  · simp [PencilSpec.Algorithm.R2rRequest.dhtRequestValidate, hres]
  · have hmem : a.val ∈ vals listed ↔ a ∈ resolved := by
      rw [hl, List.mem_map]
      exact ⟨fun ⟨b, hb, hba⟩ => Fin.ext hba ▸ hb, fun h => ⟨a, h, rfl⟩⟩
    simp only [hv, hN, List.getElem?_map, List.getElem?_range a.isLt, Option.map_some, hmem]

end PencilSpec.Impl.FftRouteKernelRefinement
