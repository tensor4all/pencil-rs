import Aeneas
import PencilSpec.Spec.Fft.FftApi
import PencilSpec.Spec.Fft.DistributedFft
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageTransitions
import PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute
import PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold
import PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun
import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection
import PencilSpec.Algorithm.Fft.R2rRequest
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon

/-! Refinement of axis resolution, `half_spectrum_len` and `operation_word` of
`crates/pencil-fft/src/route_kernel.rs` to `Spec.Fft.FftApi` and `WireEntry`. -/
namespace PencilSpec.Impl.Fft.FftRoute.Axis

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon

/-! ## Helpers -/

/-- The values of a `usize` array. -/
abbrev avals {n : Std.Usize} (s : Std.Array Std.Usize n) : List ℕ := s.val.map (·.val)

lemma platform : ∃ B : Int, Isize.max = B - 1 ∧ Isize.min = -B ∧
    (Usize.max : Int) = 2 * B - 1 ∧ (2 : Int) ^ (IScalarTy.Isize.numBits - 1) = B ∧
    (((2 : Nat) ^ UScalarTy.Usize.numBits : Nat) : Int) = 2 * B ∧ 2 ^ 31 ≤ B := by
  simp only [Isize.max, Isize.min, Usize.max, Isize.numBits, Usize.numBits,
    IScalarTy.Isize_numBits_eq, UScalarTy.Usize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; exact ⟨2 ^ 31, by norm_num⟩
  | inr h => rw [h]; exact ⟨2 ^ 63, by norm_num⟩

theorem resolve_axis_refines_spec (rank : Std.Usize) (axis : Std.Isize) :
    ∃ r, resolve_axis rank axis = ok r ∧
      r.map (·.val) = if Isize.max < rank.val ∧ axis.val < 0 then none
        else (PencilSpec.Spec.Fft.FftApi.resolveAxis rank.val axis.val).map (·.val) := by
  obtain ⟨B, hImax, hImin, _, hIb, hUb, _⟩ := platform
  have hmax := hcast_isize_max
  have hab := axis.hBounds; rw [hIb] at hab
  apply wp_spec_to_exists; unfold resolve_axis PencilSpec.Spec.Fft.FftApi.resolveAxis
  by_cases hneg : axis.val < 0
  · simp only [show (axis < 0#isize) ↔ True by rw [IScalar.lt_equiv]; simpa using hneg, hneg,
      ↓reduceIte, lift, bind_ok, and_true]
    by_cases hbig : Isize.max < rank.val
    · simp [show ¬ (rank <= IScalar.hcast .Usize core.num.Isize.MAX) by rw [UScalar.le_equiv]; omega, hbig]
    · have hc := hcast_usize_isize rank (by omega)
      simp only [show rank <= IScalar.hcast .Usize core.num.Isize.MAX by rw [UScalar.le_equiv]; omega,
        hbig, ↓reduceIte]
      wp_bind (Isize.add_spec (x := UScalar.hcast .Isize rank) (y := axis) (by rw [hc]; omega) (by rw [hc]; omega)) => z hz
      rw [hc] at hz
      by_cases hzn : 0 ≤ z.val
      · have hzc := hcast_isize_usize z hzn
        simp only [show z >= 0#isize by rw [ge_iff_le, IScalar.le_equiv]; simpa using hzn, ↓reduceIte, WP.spec_ok]
        split <;> [ (simp only [Option.map_some, Option.some.injEq]; omega) ; omega ]
      · simp only [show ¬ (z >= 0#isize) by rw [ge_iff_le, IScalar.le_equiv]; simpa using hzn, ↓reduceIte, WP.spec_ok]
        split <;> [ omega ; rfl ]
  · have hc := hcast_isize_usize axis (by omega)
    simp only [show ¬ (axis < 0#isize) by rw [IScalar.lt_equiv]; simpa using hneg, hneg,
      ↓reduceIte, lift, bind_ok, and_false]
    by_cases hlt : axis.val < rank.val
    · simp only [show IScalar.hcast .Usize axis < rank by rw [UScalar.lt_equiv]; omega, ↓reduceIte, WP.spec_ok]
      split <;> [ (simp only [Option.map_some, Option.some.injEq]; omega) ; omega ]
    · simp only [show ¬ (IScalar.hcast .Usize axis < rank) by rw [UScalar.lt_equiv]; omega, ↓reduceIte, WP.spec_ok]
      split <;> [ omega ; rfl ]

/-! ## `half_spectrum_len`, `operation_word` -/

theorem half_spectrum_len_refines_spec (n : Std.Usize) :
    ∃ r, half_spectrum_len n = ok r ∧ r.val = PencilSpec.Spec.Fft.FftApi.halfSpectrumLen n.val := by
  apply wp_spec_to_exists
  unfold half_spectrum_len
  step*
  simp [PencilSpec.Spec.Fft.FftApi.halfSpectrumLen]; scalar_tac

theorem operation_word_refines_spec (op : Std.U32) (t o : Bool) :
    ∃ w, operation_word op t o = ok w ∧
      w.bv = PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.operationWord op.bv t o := by
  apply wp_spec_to_exists
  unfold operation_word
  cases t <;> cases o <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> step* <;>
    simp_all [PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.operationWord]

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
    PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry.operationWord_injective (hba.symm.trans hbb)
  exact ⟨(UScalar.eq_equiv_bv_eq a b).2 h1, h2, h3⟩

/-! ## Axis resolution -/

/-- `resolve_axis` on values: `Spec.Fft.FftApi.resolveAxis`, except that a negative axis is
rejected when `rank` exceeds `isize::MAX`. -/
def resolveOne (rank : ℕ) (a : ℤ) : Option ℕ :=
  if Isize.max < rank ∧ a < 0 then none
  else (PencilSpec.Spec.Fft.FftApi.resolveAxis rank a).map (·.val)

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

lemma clear_flags_spec (flags : Slice Bool) :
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
    resolveOne rank a = (PencilSpec.Spec.Fft.FftApi.resolveAxis rank a).map (·.val) := by
  have h1 : ¬ Isize.max < (rank : ℤ) := by omega
  simp [resolveOne, h1]

theorem listedScan_dup_example (rank : ℕ) (h0 : 0 < rank) (h : (rank : ℤ) ≤ Isize.max) :
    listedScan rank [] [0, 0, rank] = ([0], some (.duplicate 0)) := by
  have h1 : ¬ Isize.max < (rank : ℤ) := by omega
  simp [listedScan, resolveOne, PencilSpec.Spec.Fft.FftApi.resolveAxis, h0, h1]

theorem listedScan_invalid_example (rank : ℕ) (h : (rank : ℤ) ≤ Isize.max) :
    listedScan rank [] [rank, 0, 0] = ([], some (.invalid rank)) := by
  have h0 : ¬ (rank : ℤ) < 0 := by omega
  have h1 : resolveOne rank rank = none := by
    simp [resolveOne_eq h, PencilSpec.Spec.Fft.FftApi.resolveAxis, h0]
  simp [listedScan, h1]

theorem listedScan_rank_zero (a : ℤ) (rest : List ℤ) :
    listedScan 0 [] (a :: rest) = ([], some (.invalid a)) := by
  have h : resolveOne 0 a = none := by
    unfold resolveOne PencilSpec.Spec.Fft.FftApi.resolveAxis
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
          match PencilSpec.Spec.Fft.FftApi.resolveAxis rank a with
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
    cases hr : PencilSpec.Spec.Fft.FftApi.resolveAxis rank a with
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

/-- Exact agreement with `Spec.Fft.FftApi.resolveAxes` when `rank ≤ isize::MAX`. -/
theorem resolve_axes_into_refines_spec (rank : Std.Usize) (axes : Slice Std.Isize)
    (seen : Slice Bool) (out : Slice Std.Usize) (hrank : (rank.val : ℤ) ≤ Isize.max)
    (hseen : seen.length = rank.val)
    (hout : out.length = if axes.length = 0 then rank.val else axes.length) :
    ∃ r seen' out', resolve_axes_into rank axes seen out = ok (r, seen', out') ∧
      match PencilSpec.Spec.Fft.FftApi.resolveAxes rank.val (axes.val.map (·.val)) with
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
    simp only [hnil, List.map_nil, PencilSpec.Spec.Fft.FftApi.resolveAxes_empty]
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
    simp only [PencilSpec.Spec.Fft.FftApi.resolveAxes, hne, Bool.false_eq_true, ↓reduceIte]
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

end PencilSpec.Impl.Fft.FftRoute.Axis
