import Aeneas
import PencilSpec.Algorithm.Fft.PlanBuild
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Axis
import PencilSpec.Impl.Fft.FftRoute.Step
import PencilSpec.Impl.Fft.FftRoute.Fold
import PencilSpec.Impl.Fft.FftRoute.Route
import PencilSpec.Impl.Fft.FftRoute.Request

/-! Refinement of the route planning kernels `route_geometry`, `route_plan` and `fold_new`
(`crates/pencil-fft/src/route_kernel.rs`), called by `build_route_ordered`
(`crates/pencil-fft/src/distributed.rs`) and `Fold::new`
(`crates/pencil-fft/src/distributed/unified.rs`), to `PlanRequest.geometryError`,
`StageRoute.buildRouteOrdered`, `StageRoute.routeLoop` and `StageFold.stageFold`. -/
namespace PencilSpec.Impl.Fft.FftRoute.Plan

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StageRoute
open FftRoute.Axis (clear_flags_spec)
open FftRoute.Fold (checkedProd)

variable {N M : ℕ}

/-! ## Scans -/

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

private lemma find_slot_spec (values : Slice Std.Usize) (value : Std.Usize) :
    find_slot values value ⦃ o => o.map (·.val) = (vals values).idxOf? value.val ⦄ := by
  wp_slice_loop find_slot find_slot_loop body find_slot_loop.body
    measure (fun i : Std.Usize => values.length - i.val)
    inv (fun i => i.val ≤ values.length ∧ value.val ∉ (vals values).take i.val)
    as i ⟨hi, hpre⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := hx ▸ vals_take_succ values i.val hlt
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
    rw [vals_take_eq_self values hlt] at hpre
    exact (List.idxOf?_eq_none_iff.2 hpre).symm

private lemma is_identity_spec (values : Slice Std.Usize) :
    is_identity values ⦃ b => (b = true ↔ vals values = List.range values.length) ⦄ := by
  wp_slice_loop is_identity is_identity_loop body is_identity_loop.body
    measure (fun i : Std.Usize => values.length - i.val)
    inv (fun i => i.val ≤ values.length ∧ (vals values).take i.val = List.range i.val)
    as i ⟨hi, hpre⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := hx ▸ vals_take_succ values i.val hlt
    by_cases heq : x.val = i.val
    · simp only [usize_bne_false heq, Bool.false_eq_true, ↓reduceIte]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by rw [hi1', htake, hpre, heq, List.range_succ]⟩, by omega⟩
    · simp only [usize_bne_true heq, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
      intro h
      have := congrArg (·[i.val]?) h
      simp only [List.getElem?_range (show i.val < values.length by omega)] at this
      rw [List.getElem?_eq_getElem (by simp; omega), vals_getElem] at this
      exact heq (by simpa [← hx] using this)
  · simp only [WP.spec_ok, true_iff]
    rw [vals_take_eq_self values hlt] at hpre
    rw [hpre]; congr 1; omega

private lemma is_consecutive_spec (values : Slice Std.Usize) (first : Std.Usize)
    (hfit : first.val + values.length ≤ Usize.max) :
    is_consecutive values first ⦃ b =>
      (b = true ↔ vals values = (List.range values.length).map (first.val + ·)) ⦄ := by
  wp_slice_loop is_consecutive is_consecutive_loop body is_consecutive_loop.body
    measure (fun i : Std.Usize => values.length - i.val)
    inv (fun i => i.val ≤ values.length ∧
      (vals values).take i.val = (List.range i.val).map (first.val + ·))
    as i ⟨hi, hpre⟩ if hlt | hlt
  · wp_idx values i as x hx
    have htake := hx ▸ vals_take_succ values i.val hlt
    wp_bind (Usize.add_spec (x := first) (y := i) (by omega)) => s hs
    by_cases heq : x.val = s.val
    · simp only [usize_bne_false heq, Bool.false_eq_true, ↓reduceIte]
      wp_step_i values i as i1 hi1'
      wp_ok ⟨⟨by omega, by rw [hi1', htake, hpre, heq, hs, List.range_succ]; simp⟩, by omega⟩
    · simp only [usize_bne_true heq, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
      intro h
      have := congrArg (·[i.val]?) h
      simp only [List.getElem?_map, List.getElem?_range (show i.val < values.length by omega),
        Option.map_some] at this
      rw [List.getElem?_eq_getElem (by simp; omega), vals_getElem] at this
      exact heq (by simp [← hx, hs] at this ⊢; omega)
  · simp only [WP.spec_ok, true_iff]
    rw [vals_take_eq_self values hlt] at hpre
    rw [hpre, show i.val = values.length by omega]

/-! ## `route_geometry` -/

/-- The value rows of a stage layout's decomposition and memory order. -/
def decompRow (l : StageLayout N M) : List ℕ := List.ofFn fun t => (l.decomp t).val

def permRow (l : StageLayout N M) : List ℕ := List.ofFn fun i => (l.perm i).val

private lemma ofFn_eq_range {K : ℕ} (f : Fin K → ℕ) :
    List.ofFn f = List.range K ↔ ∀ i, f i = i.val := by
  constructor
  · intro h i
    have := congrArg (·[i.val]?) h
    simpa [List.getElem?_range i.isLt] using this
  · intro h
    apply List.ext_getElem (by simp)
    intro i h1 h2
    simp [h ⟨i, by simpa using h1⟩]

private lemma ofFn_eq_offset {K : ℕ} (f : Fin K → ℕ) (c : ℕ) :
    List.ofFn f = (List.range K).map (c + ·) ↔ ∀ i, f i = c + i.val := by
  constructor
  · intro h i
    have := congrArg (·[i.val]?) h
    simpa [List.getElem?_range i.isLt] using this
  · intro h
    apply List.ext_getElem (by simp)
    intro i h1 h2
    simp [h ⟨i, by simpa using h1⟩]

private lemma mem_ofFn_zero {K : ℕ} (f : Fin K → ℕ) :
    (∃ a, f a = 0) ↔ (List.ofFn f).idxOf? 0 ≠ none := by
  rw [ne_eq, List.idxOf?_eq_none_iff, not_not, List.mem_ofFn]

/-- `build_route_ordered`'s geometry checks: `InvalidDimensions`, then the first zero extent,
then `PreparationFailed` unless the input is the caller's own (`same_input`), then
`InvalidInputLayout` for a non-canonical layout. With `same_input` this is
`geometryError`. -/
theorem route_geometry_geometryError_final (input : StageLayout N M)
    (global decomp perm : Slice Std.Usize) (sameInput : Bool)
    (hg : vals global = List.ofFn input.shape) (hd : vals decomp = decompRow input)
    (hp : vals perm = permRow input) :
    ∃ r, route_geometry global decomp perm sameInput = ok r ∧
      match PencilSpec.Algorithm.Fft.PlanRequest.geometryError input with
      | some .invalidDimensions => r = .Err .InvalidDimensions
      | some .zeroGlobalExtent => ∃ a, r = .Err (.ZeroGlobalExtent a) ∧
          (List.ofFn input.shape).idxOf? 0 = some a.val
      | some .invalidInputLayout =>
          r = .Err (if sameInput then .InvalidInputLayout else .PreparationFailed)
      | some _ => False
      | none => r = if sameInput then .Ok () else .Err .PreparationFailed := by
  have hgl : global.length = N := by simpa using congrArg List.length hg
  have hdl : decomp.length = M := by simpa [decompRow] using congrArg List.length hd
  have hpl : perm.length = N := by simpa [permRow] using congrArg List.length hp
  apply wp_spec_to_exists
  unfold route_geometry PencilSpec.Algorithm.Fft.PlanRequest.geometryError
  by_cases hdim : N < 2 ∨ M = 0 ∨ N ≤ M
  · rw [ite_eq_left hdim]
    rcases hdim with h | h | h
    · simp [show Slice.len global < 2#usize by scalar_tac]
    · by_cases h2 : Slice.len global < 2#usize
      · simp [h2]
      · simp [h2, show Slice.len decomp = 0#usize by scalar_tac]
    · by_cases h2 : Slice.len global < 2#usize
      · simp [h2]
      · by_cases h3 : Slice.len decomp = 0#usize
        · simp [h2, h3]
        · simp [h2, h3, show Slice.len decomp ≥ Slice.len global by scalar_tac]
  rw [ite_eq_right hdim]
  simp only [show ¬ Slice.len global < 2#usize by scalar_tac,
    show ¬ Slice.len decomp = 0#usize by scalar_tac,
    show ¬ Slice.len decomp ≥ Slice.len global by scalar_tac, ↓reduceIte]
  wp_bind (find_slot_spec global 0#usize) => o ho
  rw [hg, show (0#usize : Std.Usize).val = 0 from rfl] at ho
  cases o with
  | some a =>
    have hz : ∃ a, input.shape a = 0 := (mem_ofFn_zero _).2 (by rw [← ho]; simp)
    simp only [hz, ↓reduceIte, WP.spec_ok]
    exact ⟨a, rfl, by simpa using ho.symm⟩
  | none =>
    have hz : ¬ ∃ a, input.shape a = 0 := fun h => (mem_ofFn_zero _).1 h (by rw [← ho]; simp)
    simp only [hz, ↓reduceIte]
    have hcanon : (input.perm ≠ Equiv.refl _ ∨ ∃ t, (input.decomp t).val ≠ N - M + t.val) ↔
        ¬ (vals perm = List.range perm.length ∧
          vals decomp = (List.range decomp.length).map ((N - M) + ·)) := by
      rw [hp, hd, hpl, hdl, permRow, decompRow, ofFn_eq_range, ofFn_eq_offset, not_and_or]
      refine or_congr ?_ ?_
      · rw [ne_eq, Equiv.ext_iff, not_iff_not]
        exact forall_congr' fun i => by simp [Fin.ext_iff]
      · simp
    cases sameInput
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      split_ifs <;> trivial
    · simp only [↓reduceIte]
      wp_bind (is_identity_spec perm) => b hb
      by_cases hid : vals perm = List.range perm.length
      · simp only [hb.2 hid, ↓reduceIte]
        wp_bind (Usize.sub_spec (x := Slice.len global) (y := Slice.len decomp) (by scalar_tac)) =>
          first hfirst
        have hfirst' : first.val = N - M := by simp [hfirst, hgl, hdl]
        wp_bind (is_consecutive_spec decomp first (by
          rw [hfirst', hdl]; have : global.length ≤ Usize.max := Slice.length_ineq global
          omega)) => c hc
        rw [hfirst'] at hc
        by_cases hcon : vals decomp = (List.range decomp.length).map ((N - M) + ·)
        · have hn : ¬ (input.perm ≠ Equiv.refl _ ∨ ∃ t, (input.decomp t).val ≠ N - M + t.val) := by
            rw [hcanon]; exact not_not.2 ⟨hid, hcon⟩
          simp only [hc.2 hcon, ↓reduceIte, hn, WP.spec_ok]
        · have hc' : c = false := Bool.eq_false_iff.2 fun h => hcon (hc.1 h)
          have hy : input.perm ≠ Equiv.refl _ ∨ ∃ t, (input.decomp t).val ≠ N - M + t.val := by
            rw [hcanon]; exact fun h => hcon h.2
          simp only [hc', Bool.false_eq_true, ↓reduceIte, hy, WP.spec_ok]
      · have hb' : b = false := Bool.eq_false_iff.2 fun h => hid (hb.1 h)
        have hy : input.perm ≠ Equiv.refl _ ∨ ∃ t, (input.decomp t).val ≠ N - M + t.val := by
          rw [hcanon]; exact fun h => hid h.1
        simp only [hb', Bool.false_eq_true, ↓reduceIte, hy, WP.spec_ok]

/-! ## `route_plan` -/

private lemma copy_row_spec (src dst : Slice Std.Usize) (at' : Std.Usize)
    (h : at'.val + src.length ≤ dst.length) :
    copy_row src dst at' ⦃ d => d.length = dst.length ∧
      vals d = (vals dst).take at'.val ++ vals src ++ (vals dst).drop (at'.val + src.length) ⦄ := by
  have hdl : dst.length = (vals dst).length := by simp
  wp_slice_loop copy_row copy_row_loop body copy_row_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => src.length - st.2.val)
    inv (fun st => st.2.val ≤ src.length ∧ st.1.length = dst.length ∧
      vals st.1 = (vals dst).take at'.val ++ (vals src).take st.2.val ++
        (vals dst).drop (at'.val + st.2.val))
    as ⟨d, i⟩ ⟨hi, hl, hd⟩ if hlt | hlt
  · have e1 : src.length = src.val.length := rfl
    have e2 : dst.length = dst.val.length := rfl
    have e3 : d.length = d.val.length := rfl
    have hmax : dst.length ≤ Usize.max := Slice.length_ineq dst
    wp_idx src i as x hx
    wp_bind (Usize.add_spec (x := at') (y := i) (by omega)) => j hj
    wp_bind (Slice.update_spec d j x (by omega)) => d1 hd1
    wp_step_i src i as i1 hi1'
    wp_ok
    refine ⟨⟨by omega, by simp [hd1, hl], ?_⟩, by omega⟩
    have hacc : ((vals dst).take at'.val ++ (vals src).take i.val).length = at'.val + i.val := by
      simp; omega
    have h1 := set_append_drop ((vals dst).take at'.val ++ (vals src).take i.val) (vals dst) x.val
      (by rw [hacc]; omega)
    rw [hacc] at h1
    rw [hd1, vals_set, hd, hj, h1, hi1', vals_take_succ src i.val hlt, ← hx]
    simp [Nat.add_assoc]
  · wp_ok
    refine ⟨hl, ?_⟩
    rw [hd, vals_take_eq_self src (by omega), show i.val = src.length by omega]

private lemma mark_distinct_spec (axes : Slice Std.Usize) (seen : Slice Bool) :
    mark_distinct axes seen ⦃ r =>
      (r.1 = true ↔ (vals axes).Nodup ∧ ∀ a ∈ vals axes, a < seen.length) ⦄ := by
  unfold mark_distinct
  wp_bind (clear_flags_spec seen) => s0 hs0
  have hl0 : s0.length = seen.length := by simp [Slice.length, hs0]
  wp_slice_loop' mark_distinct_loop body mark_distinct_loop.body
    measure (fun st : Slice Bool × Std.Usize => axes.length - st.2.val)
    inv (fun st => st.2.val ≤ axes.length ∧ st.1.length = seen.length ∧
      ((vals axes).take st.2.val).Nodup ∧ (∀ a ∈ (vals axes).take st.2.val, a < seen.length) ∧
      st.1.val = (List.range seen.length).map fun a => decide (a ∈ (vals axes).take st.2.val))
    as ⟨sn, i⟩ ⟨hi, hl, hnd, hlt', hflags⟩ if hlt | hlt
  · have e1 : seen.length = seen.val.length := rfl
    have e2 : sn.length = sn.val.length := rfl
    have e3 : axes.length = axes.val.length := rfl
    wp_idx axes i as x hx
    have htake := hx ▸ vals_take_succ axes i.val hlt
    by_cases hge : seen.length ≤ x.val
    · simp only [show x ≥ Slice.len sn by scalar_tac, ↓reduceIte, WP.spec_ok, Bool.false_eq_true,
        false_iff, not_and]
      intro _ hall
      exact absurd (hall x.val (List.mem_of_mem_take (htake ▸ List.mem_append_right _
        (List.mem_singleton_self _)))) (by omega)
    · simp only [show ¬ x ≥ Slice.len sn by scalar_tac, ↓reduceIte]
      wp_bind (Slice.index_usize_spec sn x (by omega)) => b hb
      have hbv : b = decide (x.val ∈ (vals axes).take i.val) := by
        have hx' : x.val < ((List.range seen.length).map
            fun a => decide (a ∈ (vals axes).take i.val)).length := by simp; omega
        rw [hb]
        simp only [hflags] at hx' ⊢
        simp
      by_cases hin : x.val ∈ (vals axes).take i.val
      · simp only [hbv, hin, decide_true, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff,
          not_and]
        intro hnd' _
        have := List.Nodup.sublist (List.take_sublist (i.val + 1) _) hnd'
        rw [htake, List.nodup_append] at this
        exact this.2.2 _ hin _ (List.mem_singleton_self _) rfl
      · simp only [hbv, hin, decide_false, Bool.false_eq_true, ↓reduceIte]
        wp_bind (Slice.update_spec sn x true (by omega)) => s1 hs1
        wp_step_i axes i as i1 hi1'
        wp_ok
        refine ⟨⟨by omega, by simp [hs1, hl], ?_, ?_, ?_⟩, by omega⟩
        · rw [hi1', htake, List.nodup_append]
          exact ⟨hnd, List.nodup_singleton _, fun a ha b hb => by
            rw [List.mem_singleton] at hb; subst hb; exact fun h => hin (h ▸ ha)⟩
        · intro a ha
          rw [hi1', htake, List.mem_append, List.mem_singleton] at ha
          rcases ha with ha | rfl
          · exact hlt' a ha
          · omega
        · rw [hs1, Slice.set_val_eq, hflags, hi1', htake]
          apply List.ext_getElem (by simp)
          intro j h1 h2
          simp only [List.getElem_set, List.getElem_map, List.getElem_range, List.mem_append,
            List.mem_singleton]
          split_ifs with hj <;> simp [hj]
          omega
  · simp only [WP.spec_ok, true_iff]
    rw [vals_take_eq_self axes (by omega)] at hnd hlt'
    exact ⟨hnd, hlt'⟩
  · refine ⟨by simp, hl0, by simp, by simp, by simp [hs0]⟩

/-- `routeLoop`'s previous axis after `k` stages of `A`. -/
private def prevAt (A : List (Fin N)) (k : ℕ) : Option (Fin N) :=
  if k = 0 then none else A[k - 1]?

private lemma prevAt_eq_none_iff (A : List (Fin N)) (k : ℕ) (hk : k ≤ A.length) :
    prevAt A k = none ↔ k = 0 := by
  unfold prevAt
  split_ifs with h
  · simp [h]
  · simp only [h, iff_false, List.getElem?_eq_none_iff, not_le]; omega

private lemma routeLoop_drop [NeZero N] (pd : Bool) (A : List (Fin N)) (k : ℕ) (hk : k < A.length)
    (cur : StageLayout N M) :
    routeLoop pd (prevAt A k) cur (A.drop k) =
      (routeStep pd (prevAt A k) cur A[k]).bind fun s =>
        (routeLoop pd (prevAt A (k + 1)) s.output (A.drop (k + 1))).map (s :: ·) := by
  rw [List.drop_eq_getElem_cons hk, routeLoop]
  have : prevAt A (k + 1) = some A[k] := by simp [prevAt, List.getElem?_eq_getElem hk]
  rw [this]

private lemma take_splice {α : Type} (old row : List α) (k : ℕ)
    (hk : k + row.length ≤ old.length) :
    (old.take k ++ row ++ old.drop (k + row.length)).take (k + row.length) = old.take k ++ row := by
  have hlen : (old.take k ++ row).length = k + row.length := by simp; omega
  rw [List.take_append_of_le_length (by rw [hlen]), List.take_of_length_le (by rw [hlen])]

private lemma flatten_length {α : Type} (rows : List (List α)) (w : ℕ)
    (hw : ∀ r ∈ rows, r.length = w) : rows.flatten.length = rows.length * w := by
  induction rows with
  | nil => simp
  | cons r rs ih =>
    simp only [List.flatten_cons, List.length_append, List.length_cons]
    rw [hw r (by simp), ih fun x hx => hw x (by simp [hx])]
    ring

private lemma decompRow_length (l : StageLayout N M) : (decompRow l).length = M := by
  simp [decompRow]

private lemma permRow_length (l : StageLayout N M) : (permRow l).length = N := by
  simp [permRow]

/-- `route_stages`: one `routeStep` per axis in order (`route_step_decomp`, then
`move_to_front_perm` or the identity), each stage's output decomposition and memory order
written as row `index` of `decomps` and `perms`, its redistribution flag to
`distributed[index]`; the first failed step returns its error. -/
private lemma route_stages_spec [NeZero N] (pd : Bool) (input : StageLayout N M)
    (A : List (Fin N)) (hA : A.length ≤ N) (axes : Slice Std.Usize) (ha : vals axes = A.map (·.val))
    (dc pm nx dcs pms : Slice Std.Usize) (ds : Slice Bool)
    (hdc : vals dc = decompRow input) (hpm : vals pm = permRow input) (hnx : nx.length = N)
    (hdcs : dcs.length = A.length * M) (hpms : pms.length = A.length * N) (hds : ds.length = A.length) :
    route_stages axes pd dc pm nx dcs pms ds ⦃ res =>
      match routeLoop pd none input A with
      | none => res.1 = .Err .PreparationFailed
      | some stages => res.1 = .Ok () ∧ stages.length = A.length ∧
          (vals res.2.2.2.2.1).take (A.length * M) =
            (stages.map fun s => decompRow s.output).flatten ∧
          (vals res.2.2.2.2.2.1).take (A.length * N) =
            (stages.map fun s => permRow s.output).flatten ∧
          res.2.2.2.2.2.2.val.take A.length = stages.map (·.distributed) ⦄ := by
  have hdl : dc.length = M := by simpa [decompRow] using congrArg List.length hdc
  have hpl : pm.length = N := by simpa [permRow] using congrArg List.length hpm
  have hal : axes.length = A.length := by simpa using congrArg List.length ha
  have hmaxN : A.length * N ≤ Usize.max := hpms ▸ Slice.length_ineq pms
  have hmaxM : A.length * M ≤ Usize.max := hdcs ▸ Slice.length_ineq dcs
  unfold route_stages
  simp only
  wp_loop route_stages_loop
    measure (fun st : Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Slice Std.Usize ×
      Slice Std.Usize × Slice Bool × Std.Usize => axes.length - st.2.2.2.2.2.2.val)
    inv (fun st => st.2.2.2.2.2.2.val ≤ A.length ∧ st.1.length = M ∧ st.2.1.length = N ∧
      st.2.2.1.length = N ∧ st.2.2.2.1.length = A.length * M ∧ st.2.2.2.2.1.length = A.length * N ∧
      st.2.2.2.2.2.1.length = A.length ∧
      ∃ (done : List (RouteStage N M)) (cur : StageLayout N M),
        done.length = st.2.2.2.2.2.2.val ∧
        routeLoop pd none input A =
          (routeLoop pd (prevAt A st.2.2.2.2.2.2.val) cur (A.drop st.2.2.2.2.2.2.val)).map
            (done ++ ·) ∧
        vals st.1 = decompRow cur ∧ vals st.2.1 = permRow cur ∧
        (vals st.2.2.2.1).take (st.2.2.2.2.2.2.val * M) =
          (done.map fun s => decompRow s.output).flatten ∧
        (vals st.2.2.2.2.1).take (st.2.2.2.2.2.2.val * N) =
          (done.map fun s => permRow s.output).flatten ∧
        st.2.2.2.2.2.1.val.take st.2.2.2.2.2.2.val = done.map (·.distributed))
  · rintro ⟨dc', pm', nx', dcs', pms', ds', i⟩
      ⟨hi, hdcl, hpml, hnxl, hdcsl, hpmsl, hdsl, done, cur, hdone, hloop, hdcv, hpmv, hdcst, hpmst,
        hdst⟩
    dsimp only at *
    unfold route_stages_loop.body
    wp_if_lt hlt | hlt
    · have hiA : i.val < A.length := by omega
      have e1 : axes.length = axes.val.length := rfl
      wp_idx axes i as x hx
      have hxv : x.val = A[i.val].val := by
        have := congrArg (·[i.val]?) ha
        simp only [List.getElem?_map, List.getElem?_eq_getElem hiA, Option.map_some,
          vals, List.getElem?_eq_getElem (show i.val < axes.val.length by omega)] at this
        rw [hx]; exact Option.some.inj this
      apply WP.spec_bind (Pₘ := fun p : Std.Usize => ∀ q ∈ prevAt A i.val, p.val = q.val)
      · by_cases hi0 : i.val = 0
        · simp only [(usize_eq_zero_iff i).2 hi0, ↓reduceIte, WP.spec_ok, prevAt]
          simp
        · simp only [mt (usize_eq_zero_iff i).1 hi0, ↓reduceIte]
          wp_bind (Usize.sub_spec (x := i) (y := 1#usize) (by simp; omega)) => j hj
          apply WP.spec_mono (Slice.index_usize_spec axes j (by simp at hj; omega))
          intro y hy q hq
          simp only [prevAt, hi0, ↓reduceIte, Option.mem_def] at hq
          have := congrArg (·[i.val - 1]?) ha
          simp only [List.getElem?_map, hq, Option.map_some, vals,
            List.getElem?_eq_getElem (show i.val - 1 < axes.val.length by omega)] at this
          have key : ∀ k (hk : k < axes.val.length), k = i.val - 1 → (axes.val[k]).val = q.val := by
            rintro k hk rfl; exact Option.some.inj this
          rw [hy]; exact key _ _ (by simp at hj; omega)
      intro prev hprev
      obtain ⟨r, d', hrsd, hpost⟩ := FftRoute.Step.routeStep_final pd (prevAt A i.val) cur
        A[i.val] (Slice.len pm) i x prev dc' pm' nx' (by simp [hpl]) hxv
        (by rw [prevAt_eq_none_iff A i.val (by omega)]) hprev hdcv hpmv (by omega)
      rw [hrsd]
      simp only [bind_ok]
      have hstep := routeLoop_drop pd A i.val hiA cur
      cases hs : routeStep pd (prevAt A i.val) cur A[i.val] with
      | none =>
        rw [hs] at hpost
        obtain ⟨rfl, rfl⟩ := hpost
        wp_try_err_ok Unit RouteKernelError RouteKernelError.PreparationFailed
        rw [hloop, hstep, hs]
        simp
      | some st =>
        rw [hs] at hpost
        obtain ⟨rfl, hd', hax, hsrc, hperm'⟩ := hpost
        wp_try_ok st.distributed
        cases pd
        · simp only [Bool.false_eq_true, ↓reduceIte] at hperm' ⊢
          wp_bind (fill_identity_spec pm') => p1 hp1
          have hp1l : p1.length = N := by simpa [hpml] using congrArg List.length hp1
          have hp1v : vals p1 = permRow st.output := by
            rw [hp1, permRow, hperm']
            simp [show pm'.val.length = N from hpml, List.ofFn_eq_map, List.map_coe_finRange_eq_range]

          have hmul1 : i.val * M ≤ A.length * M := Nat.mul_le_mul_right M (by omega)
          have hmul2 : i.val * N ≤ A.length * N := Nat.mul_le_mul_right N (by omega)
          have hk1 : i.val * M + M ≤ A.length * M := by
            have := Nat.mul_le_mul_right M (show i.val + 1 ≤ A.length by omega)
            rw [Nat.succ_mul] at this; exact this
          have hk2 : i.val * N + N ≤ A.length * N := by
            have := Nat.mul_le_mul_right N (show i.val + 1 ≤ A.length by omega)
            rw [Nat.succ_mul] at this; exact this
          have hd'l : d'.length = M := by simpa [decompRow_length] using congrArg List.length hd'
          have hlenD : (Slice.len d').val = M := by rw [Slice.len_val]; exact hd'l
          have hlenP : (Slice.len pm).val = N := by rw [Slice.len_val]; exact hpl
          have hmx : UScalar.max UScalarTy.Usize = Usize.max := UScalar.max_USize_eq
          wp_bind (UScalar.mul_spec (x := i) (y := Slice.len d') (by rw [hlenD, hmx]; omega)) => k hk
          rw [hlenD] at hk
          wp_bind (copy_row_spec d' dcs' k (by rw [hk, hd'l, hdcsl]; omega)) => D hD
          wp_bind (UScalar.mul_spec (x := i) (y := Slice.len pm) (by rw [hlenP, hmx]; omega)) =>
            k2 hk2'
          rw [hlenP] at hk2'
          wp_bind (copy_row_spec p1 pms' k2 (by rw [hk2', hp1l, hpmsl]; omega)) => P hP
          wp_bind (Slice.update_spec ds' i st.distributed (by
            have : ds'.length = ds'.val.length := rfl; omega)) => s1 hs1
          wp_add_one i as i1 hi1
          wp_ok
          refine ⟨⟨by omega, hd'l, hp1l, ?_, by rw [hD.1, hdcsl], by rw [hP.1, hpmsl],
            by simp [hs1, Slice.length, hdsl], done ++ [st], st.output, by simp [hdone, hi1], ?_,
            hd', hp1v, ?_, ?_, ?_⟩, by omega⟩
          · exact hnxl
          · rw [hloop, hstep, hs, hi1]
            simp only [Option.bind_some, Option.map_map]
            congr 1
            funext l
            simp
          · have hvd : (vals d').length = M := by simp [hd'l]
            have hvD : (vals dcs').length = A.length * M := by simp [hdcsl]
            have hsplice := take_splice (vals dcs') (vals d') (i.val * M) (by rw [hvd]; omega)
            rw [hvd] at hsplice
            rw [hD.2, hk, hi1, Nat.succ_mul, show d'.length = M from hd'l, hsplice, hdcst, hd']
            simp [decompRow]
          · have hvp : (vals p1).length = N := by simp [hp1l]
            have hvP : (vals pms').length = A.length * N := by simp [hpmsl]
            have hsplice := take_splice (vals pms') (vals p1) (i.val * N) (by rw [hvp]; omega)
            rw [hvp] at hsplice
            rw [hP.2, hk2', hi1, Nat.succ_mul, show p1.length = N from hp1l, hsplice, hpmst, hp1v]
            simp [permRow]
          · rw [hs1, hi1, Slice.set_val_eq, List.take_add_one, List.take_set_of_le (le_refl _), hdst,
              List.getElem?_set_self (by simp [Slice.length] at hdsl ⊢; omega)]
            simp
        · simp only [↓reduceIte] at hperm' ⊢
          obtain ⟨out', hm, hout'⟩ := hperm'
          rw [hm]
          simp only [bind_ok]
          wp_try_ok ()
          have hout'l : out'.length = N := by simpa [permRow_length] using congrArg List.length hout'
          wp_bind (copy_row_spec out' pm' 0#usize (by simp [hout'l, hpml])) => p1 hp1
          have hp1l : p1.length = N := by rw [hp1.1, hpml]
          have hp1v : vals p1 = permRow st.output := by
            rw [hp1.2, show permRow st.output = vals out' from hout'.symm]
            simp [show (vals pm').length = N by simp [hpml], hout'l]

          have hmul1 : i.val * M ≤ A.length * M := Nat.mul_le_mul_right M (by omega)
          have hmul2 : i.val * N ≤ A.length * N := Nat.mul_le_mul_right N (by omega)
          have hk1 : i.val * M + M ≤ A.length * M := by
            have := Nat.mul_le_mul_right M (show i.val + 1 ≤ A.length by omega)
            rw [Nat.succ_mul] at this; exact this
          have hk2 : i.val * N + N ≤ A.length * N := by
            have := Nat.mul_le_mul_right N (show i.val + 1 ≤ A.length by omega)
            rw [Nat.succ_mul] at this; exact this
          have hd'l : d'.length = M := by simpa [decompRow_length] using congrArg List.length hd'
          have hlenD : (Slice.len d').val = M := by rw [Slice.len_val]; exact hd'l
          have hlenP : (Slice.len pm).val = N := by rw [Slice.len_val]; exact hpl
          have hmx : UScalar.max UScalarTy.Usize = Usize.max := UScalar.max_USize_eq
          wp_bind (UScalar.mul_spec (x := i) (y := Slice.len d') (by rw [hlenD, hmx]; omega)) => k hk
          rw [hlenD] at hk
          wp_bind (copy_row_spec d' dcs' k (by rw [hk, hd'l, hdcsl]; omega)) => D hD
          wp_bind (UScalar.mul_spec (x := i) (y := Slice.len pm) (by rw [hlenP, hmx]; omega)) =>
            k2 hk2'
          rw [hlenP] at hk2'
          wp_bind (copy_row_spec p1 pms' k2 (by rw [hk2', hp1l, hpmsl]; omega)) => P hP
          wp_bind (Slice.update_spec ds' i st.distributed (by
            have : ds'.length = ds'.val.length := rfl; omega)) => s1 hs1
          wp_add_one i as i1 hi1
          wp_ok
          refine ⟨⟨by omega, hd'l, hp1l, ?_, by rw [hD.1, hdcsl], by rw [hP.1, hpmsl],
            by simp [hs1, Slice.length, hdsl], done ++ [st], st.output, by simp [hdone, hi1], ?_,
            hd', hp1v, ?_, ?_, ?_⟩, by omega⟩
          · exact hout'l
          · rw [hloop, hstep, hs, hi1]
            simp only [Option.bind_some, Option.map_map]
            congr 1
            funext l
            simp
          · have hvd : (vals d').length = M := by simp [hd'l]
            have hvD : (vals dcs').length = A.length * M := by simp [hdcsl]
            have hsplice := take_splice (vals dcs') (vals d') (i.val * M) (by rw [hvd]; omega)
            rw [hvd] at hsplice
            rw [hD.2, hk, hi1, Nat.succ_mul, show d'.length = M from hd'l, hsplice, hdcst, hd']
            simp [decompRow]
          · have hvp : (vals p1).length = N := by simp [hp1l]
            have hvP : (vals pms').length = A.length * N := by simp [hpmsl]
            have hsplice := take_splice (vals pms') (vals p1) (i.val * N) (by rw [hvp]; omega)
            rw [hvp] at hsplice
            rw [hP.2, hk2', hi1, Nat.succ_mul, show p1.length = N from hp1l, hsplice, hpmst, hp1v]
            simp [permRow]
          · rw [hs1, hi1, Slice.set_val_eq, List.take_add_one, List.take_set_of_le (le_refl _), hdst,
              List.getElem?_set_self (by simp [Slice.length] at hdsl ⊢; omega)]
            simp
    · wp_ok
      have hiA : i.val = A.length := by omega
      rw [hiA, List.drop_length, routeLoop, Option.map_some] at hloop
      rw [hloop]
      refine ⟨rfl, by rw [List.length_append, List.length_nil, hdone, hiA, Nat.add_zero], ?_, ?_, ?_⟩
      · rw [List.append_nil, ← hdcst, hiA]
      · rw [List.append_nil, ← hpmst, hiA]
      · rw [List.append_nil, ← hdst, hiA]
  · refine ⟨by simp, hdl, hpl, hnx, hdcs, hpms, hds, [], input, rfl, ?_, hdc, hpm, by simp,
      by simp, by simp⟩
    simp [prevAt]

/-- `route_len`: a repeated axis, or one at or above `seen.length = N`, is `PreparationFailed`;
otherwise the stage count, one per axis and one for no axis. -/
private lemma route_len_spec (axes : List (Fin N)) (axesS : Slice Std.Usize) (seen : Slice Bool)
    (ha : vals axesS = axes.map (·.val)) (hseen : seen.length = N) :
    route_len axesS seen ⦃ r => if axes.Nodup then
      ∃ rows : Std.Usize, r.1 = .Ok rows ∧ rows.val = max axes.length 1
      else r.1 = .Err .PreparationFailed ⦄ := by
  unfold route_len
  wp_bind (mark_distinct_spec axesS seen) as ⟨b, seen1⟩ hb
  have hnd : (vals axesS).Nodup ↔ axes.Nodup := by
    rw [ha]; exact List.nodup_map_iff Fin.val_injective
  have hall : ∀ a ∈ vals axesS, a < seen.length := by
    intro a h; rw [ha] at h; obtain ⟨x, -, rfl⟩ := List.mem_map.1 h; rw [hseen]; exact x.isLt
  have hal : axesS.length = axes.length := by simpa using congrArg List.length ha
  by_cases hdup : axes.Nodup
  · have hb' : b = true := hb.2 ⟨hnd.2 hdup, hall⟩
    simp only [hb', ↓reduceIte, hdup, core.slice.Slice.is_empty, bind_ok]
    by_cases hz : axesS.length = 0
    · simp only [hz, decide_true, ↓reduceIte]
      wp_ok ⟨1#usize, rfl, by simp; omega⟩
    · simp only [hz, decide_false, Bool.false_eq_true, ↓reduceIte]
      wp_ok ⟨Slice.len axesS, rfl, by rw [Slice.len_val]; omega⟩
  · have hb' : b = false := Bool.eq_false_iff.2 fun h => hdup (hnd.1 (hb.1 h).1)
    subst hb'
    simp only [hdup, ↓reduceIte]
    exact (WP.spec_ok _).2 rfl

/-- `route_plan` on value rows and distinct axes: the length checks pass for rows of
`max |axes| 1` stages, and the stages are `routeLoop`'s, or the input layout as one stage for no
axis. -/
private lemma route_plan_spec [NeZero N] (input : StageLayout N M) (axes : List (Fin N)) (pd : Bool)
    (hnd : axes.Nodup) (inDecomp inPerm axesS : Slice Std.Usize)
    (decomp perm next decomps perms : Slice Std.Usize) (dist : Slice Bool)
    (hd : vals inDecomp = decompRow input) (hp : vals inPerm = permRow input)
    (ha : vals axesS = axes.map (·.val)) (hdecomp : decomp.length = M)
    (hperm : perm.length = N) (hnext : next.length = N)
    (hdecomps : decomps.length = max axes.length 1 * M)
    (hperms : perms.length = max axes.length 1 * N) (hdist : dist.length = max axes.length 1) :
    route_plan inDecomp inPerm axesS pd decomp perm next decomps perms dist ⦃ res =>
      match buildRouteOrdered input axes pd with
      | none => res.1 = .Err .PreparationFailed
      | some stages => res.1 = .Ok () ∧ stages.length = max axes.length 1 ∧
          (vals res.2.2.2.2.1).take (stages.length * M) =
            (stages.map fun s => decompRow s.output).flatten ∧
          (vals res.2.2.2.2.2.1).take (stages.length * N) =
            (stages.map fun s => permRow s.output).flatten ∧
          res.2.2.2.2.2.2.val.take stages.length = stages.map (·.distributed) ⦄ := by
  have hN : 0 < N := Nat.pos_of_ne_zero (NeZero.ne N)
  have hil : inPerm.length = N := by simpa [permRow] using congrArg List.length hp
  have hdl : inDecomp.length = M := by simpa [decompRow] using congrArg List.length hd
  have hlenI : (Slice.len inPerm).val = N := by rw [Slice.len_val]; exact hil
  have hlenD : (Slice.len inDecomp).val = M := by rw [Slice.len_val]; exact hdl
  have hne0 : ¬ Slice.len inPerm = 0#usize := by
    intro h; have := congrArg UScalar.val h; rw [hlenI] at this; simp at this; omega
  have hmaxM : max axes.length 1 * M ≤ Usize.max := hdecomps ▸ Slice.length_ineq decomps
  have hmaxN : max axes.length 1 * N ≤ Usize.max := hperms ▸ Slice.length_ineq perms
  have hlenA : axes.length ≤ N := by simpa using hnd.length_le_card
  have hal : axesS.length = axes.length := by simpa using congrArg List.length ha
  unfold route_plan buildRouteOrdered
  simp only [hnd, ↓reduceIte, core.slice.Slice.is_empty, bind_ok]
  cases axes with
  | nil =>
    have hz : axesS.length = 0 := by simpa using hal
    simp only [List.length_nil, Nat.zero_le, Nat.max_eq_right, Nat.one_mul] at hdecomps hperms
    simp only [List.length_nil, Nat.zero_le, Nat.max_eq_right] at hdist
    simp only [hz, decide_true, ↓reduceIte, hne0, bind_ok,
      usize_bne_false (x := Slice.len decomp) (y := Slice.len inDecomp) (by simp [hdecomp, hdl]),
      usize_bne_false (x := Slice.len perm) (y := Slice.len inPerm) (by simp [hperm, hil]),
      usize_bne_false (x := Slice.len next) (y := Slice.len inPerm) (by simp [hnext, hil]),
      usize_bne_false (x := Slice.len dist) (y := 1#usize) (by simp [hdist]),
      Bool.false_eq_true]
    wp_checked_mul' hov | w hw hle
    · have h1 : M ≤ Usize.max := by simpa using hmaxM
      rw [hlenD] at hov; simp at hov; omega
    wp_checked_mul' hov | w1 hw1 hle1
    · have h1 : N ≤ Usize.max := by simpa using hmaxN
      rw [hlenI] at hov; simp at hov; omega
    simp only [usize_bne_false (x := Slice.len decomps) (y := w) (by simp [hw, hlenD, hdecomps]),
      usize_bne_false (x := Slice.len perms) (y := w1) (by simp [hw1, hlenI, hperms]),
      Bool.false_eq_true, ↓reduceIte]
    wp_bind (copy_row_spec inDecomp decomp 0#usize (by simp [hdl, hdecomp])) => dc0 hdc0
    wp_bind (copy_row_spec inPerm perm 0#usize (by simp [hil, hperm])) => pm0 hpm0
    have hdc0v : vals dc0 = decompRow input := by
      rw [hdc0.2, ← hd]; simp [show (vals decomp).length = M by simp [hdecomp], hdl]
    have hpm0v : vals pm0 = permRow input := by
      rw [hpm0.2, ← hp]; simp [show (vals perm).length = N by simp [hperm], hil]
    wp_bind (copy_row_spec dc0 decomps 0#usize (by simp [hdc0.1, hdecomp, hdecomps])) => D hD
    wp_bind (copy_row_spec pm0 perms 0#usize (by simp [hpm0.1, hperm, hperms])) => P hP
    wp_bind (Slice.update_spec dist 0#usize false (by simp [hdist])) => d1 hd1
    wp_ok
    refine ⟨rfl, by simp, ?_, ?_, ?_⟩
    · rw [hD.2]; simp [hdc0v]; exact List.take_left' (by simp [decompRow])
    · rw [hP.2]; simp [hpm0v]; exact List.take_left' (by simp [permRow])
    · rw [hd1]
      obtain ⟨y, ys, hys⟩ := List.exists_cons_of_length_pos (show 0 < dist.val.length by
        simp [Slice.length] at hdist; omega)
      simp [hys]
  | cons a rest =>
    have hz : ¬ axesS.length = 0 := by rw [hal]; simp
    have hmx : max (a :: rest).length 1 = (a :: rest).length := Nat.max_eq_left (by simp)
    rw [hmx] at hdecomps hperms hdist hmaxM hmaxN
    have hrows : (Slice.len axesS).val = (a :: rest).length := by rw [Slice.len_val]; exact hal
    simp only [hz, decide_false, Bool.false_eq_true, ↓reduceIte, hne0, bind_ok,
      usize_bne_false (x := Slice.len decomp) (y := Slice.len inDecomp) (by simp [hdecomp, hdl]),
      usize_bne_false (x := Slice.len perm) (y := Slice.len inPerm) (by simp [hperm, hil]),
      usize_bne_false (x := Slice.len next) (y := Slice.len inPerm) (by simp [hnext, hil]),
      usize_bne_false (x := Slice.len dist) (y := Slice.len axesS) (by rw [hrows]; simp [hdist])]
    wp_checked_mul' hov | w hw hle
    · rw [hlenD, hrows] at hov; omega
    wp_checked_mul' hov | w1 hw1 hle1
    · rw [hlenI, hrows] at hov; omega
    simp only [usize_bne_false (x := Slice.len decomps) (y := w)
        (by simp only [Slice.len_val, hw, hlenD, hrows, hdecomps]),
      usize_bne_false (x := Slice.len perms) (y := w1)
        (by simp only [Slice.len_val, hw1, hlenI, hrows, hperms]),
      Bool.false_eq_true, ↓reduceIte]
    wp_bind (copy_row_spec inDecomp decomp 0#usize (by simp [hdl, hdecomp])) => dc0 hdc0
    wp_bind (copy_row_spec inPerm perm 0#usize (by simp [hil, hperm])) => pm0 hpm0
    have hdc0v : vals dc0 = decompRow input := by
      rw [hdc0.2, ← hd]; simp [show (vals decomp).length = M by simp [hdecomp], hdl]
    have hpm0v : vals pm0 = permRow input := by
      rw [hpm0.2, ← hp]; simp [show (vals perm).length = N by simp [hperm], hil]
    apply WP.spec_mono (route_stages_spec pd input (a :: rest) hlenA axesS ha dc0 pm0 next
      decomps perms dist hdc0v hpm0v hnext hdecomps hperms hdist)
    rintro ⟨r, d2, p2, n2, D, P, ds2⟩ hpost
    simp only at hpost ⊢
    cases hl : routeLoop pd none input (a :: rest) with
    | none => rw [hl] at hpost; exact hpost
    | some stages =>
      rw [hl] at hpost
      obtain ⟨hr, hlen, hD, hP, hds⟩ := hpost
      refine ⟨hr, by rw [hlen, hmx], ?_, ?_, ?_⟩
      · rw [hlen]; exact hD
      · rw [hlen]; exact hP
      · rw [hlen]; exact hds

/-! ## Coverage finals (#445) -/

/-- `build_route_ordered`'s planning after `route_geometry`: `route_len` on `N` flags rejects a
repeated axis as `PreparationFailed`, exactly when `buildRouteOrdered` rejects the axis list;
on distinct axes it returns the stage count `max |axes| 1`, and `route_plan` on `M`
decomposition slots, `N` memory-order words and rows for that many stages (`M` and `N` words and
one flag each) is `PreparationFailed` exactly when `buildRouteOrdered` is `none`; otherwise the
count is the number of stages (at most `N`) and row `i` holds stage `i`'s output decomposition,
memory order and redistribution flag. -/
theorem route_plan_buildRouteOrdered_final [NeZero N] (input : StageLayout N M)
    (axes : List (Fin N)) (pd : Bool) (inDecomp inPerm axesS : Slice Std.Usize)
    (seen : Slice Bool) (hd : vals inDecomp = decompRow input) (hp : vals inPerm = permRow input)
    (ha : vals axesS = axes.map (·.val)) (hseen : seen.length = N) :
    ∃ r, route_len axesS seen = ok r ∧
      if axes.Nodup then
        ∃ rows : Std.Usize, r.1 = .Ok rows ∧ rows.val = max axes.length 1 ∧
        ∀ (decomp perm next decomps perms : Slice Std.Usize) (dist : Slice Bool),
          decomp.length = M → perm.length = N → next.length = N →
          decomps.length = rows.val * M → perms.length = rows.val * N → dist.length = rows.val →
          ∃ res, route_plan inDecomp inPerm axesS pd decomp perm next decomps perms dist = ok res ∧
            match buildRouteOrdered input axes pd with
            | none => res.1 = .Err .PreparationFailed
            | some stages => res.1 = .Ok () ∧ stages.length = rows.val ∧
                (vals res.2.2.2.2.1).take (stages.length * M) =
                  (stages.map fun s => decompRow s.output).flatten ∧
                (vals res.2.2.2.2.2.1).take (stages.length * N) =
                  (stages.map fun s => permRow s.output).flatten ∧
                res.2.2.2.2.2.2.val.take stages.length = stages.map (·.distributed)
      else r.1 = .Err .PreparationFailed ∧ buildRouteOrdered input axes pd = none := by
  obtain ⟨r, hr, hpost⟩ := wp_spec_to_exists (route_len_spec axes axesS seen ha hseen)
  refine ⟨r, hr, ?_⟩
  by_cases hnd : axes.Nodup
  · simp only [hnd, ↓reduceIte] at hpost ⊢
    obtain ⟨rows, hrows, hv⟩ := hpost
    refine ⟨rows, hrows, hv, fun decomp perm next decomps perms dist hdc hpm hnx hdcs hpms hds => ?_⟩
    rw [hv] at hdcs hpms hds
    obtain ⟨res, hres, hpost⟩ := wp_spec_to_exists (route_plan_spec input axes pd hnd inDecomp
      inPerm axesS decomp perm next decomps perms dist hd hp ha hdc hpm hnx hdcs hpms hds)
    refine ⟨res, hres, ?_⟩
    rw [← hv] at hpost
    exact hpost
  · simp only [hnd, ↓reduceIte] at hpost ⊢
    exact ⟨hpost, by unfold buildRouteOrdered; simp only [hnd, ↓reduceIte]⟩

/-- `build_route_ordered`'s stage loop (`route_stages` inside `route_plan`) on distinct
non-empty axes: `route_len` returns one stage per axis, and on rows for them `route_plan` runs
one `routeStep` per axis from the input layout, so the stages are `routeLoop`'s, written row by
row; a failed step is `PreparationFailed`. -/
theorem route_plan_routeLoop_final [NeZero N] (input : StageLayout N M) (axes : List (Fin N))
    (pd : Bool) (hne : axes ≠ []) (hnd : axes.Nodup) (inDecomp inPerm axesS : Slice Std.Usize)
    (seen : Slice Bool) (hd : vals inDecomp = decompRow input) (hp : vals inPerm = permRow input)
    (ha : vals axesS = axes.map (·.val)) (hseen : seen.length = N) :
    ∃ r, route_len axesS seen = ok r ∧
      ∃ rows : Std.Usize, r.1 = .Ok rows ∧ rows.val = axes.length ∧
      ∀ (decomp perm next decomps perms : Slice Std.Usize) (dist : Slice Bool),
        decomp.length = M → perm.length = N → next.length = N →
        decomps.length = rows.val * M → perms.length = rows.val * N → dist.length = rows.val →
        ∃ res, route_plan inDecomp inPerm axesS pd decomp perm next decomps perms dist = ok res ∧
          match routeLoop pd none input axes with
          | none => res.1 = .Err .PreparationFailed
          | some stages => res.1 = .Ok () ∧ stages.length = axes.length ∧
              (vals res.2.2.2.2.1).take (stages.length * M) =
                (stages.map fun s => decompRow s.output).flatten ∧
              (vals res.2.2.2.2.2.1).take (stages.length * N) =
                (stages.map fun s => permRow s.output).flatten ∧
              res.2.2.2.2.2.2.val.take stages.length = stages.map (·.distributed) := by
  obtain ⟨r, hr, hpost⟩ := route_plan_buildRouteOrdered_final input axes pd inDecomp inPerm
    axesS seen hd hp ha hseen
  simp only [hnd, ↓reduceIte] at hpost
  obtain ⟨rows, hrows, hv, hplan⟩ := hpost
  have hlen : max axes.length 1 = axes.length :=
    Nat.max_eq_left (Nat.one_le_iff_ne_zero.2 (mt List.length_eq_zero_iff.1 hne))
  refine ⟨r, hr, rows, hrows, hv.trans hlen,
    fun decomp perm next decomps perms dist hdc hpm hnx hdcs hpms hds => ?_⟩
  obtain ⟨res, hres, hpost⟩ := hplan decomp perm next decomps perms dist hdc hpm hnx hdcs hpms hds
  refine ⟨res, hres, ?_⟩
  have hb : buildRouteOrdered input axes pd = routeLoop pd none input axes := by
    unfold buildRouteOrdered
    rw [ite_eq_left hnd]
    cases axes with
    | nil => exact absurd rfl hne
    | cons => rfl
  rw [hb] at hpost
  cases hl : routeLoop pd none input axes with
  | none => rw [hl] at hpost; exact hpost
  | some stages =>
    rw [hl] at hpost
    obtain ⟨hr, hc, hD, hP, hds⟩ := hpost
    exact ⟨hr, hc.trans (hv.trans hlen), hD, hP, hds⟩

/-! ## `fold_new` -/

private lemma idxOf?_perm (σ : Equiv.Perm (Fin N)) (a : Fin N) :
    (List.ofFn fun p => (σ p).val).idxOf? a.val = some (σ.symm a).val := by
  rw [List.idxOf?, List.findIdx?_eq_some_iff_getElem]
  refine ⟨by simp, by simp, fun j hj => ?_⟩
  simp only [List.getElem_ofFn, beq_iff_eq]
  intro h
  have h1 : σ ⟨j, by have := (σ.symm a).isLt; omega⟩ = a := Fin.ext h
  rw [← h1, Equiv.symm_apply_apply] at hj
  exact absurd hj (lt_irrefl _)

private lemma idxOf?_perm_none (σ : Equiv.Perm (Fin N)) (x : ℕ) (hx : N ≤ x) :
    (List.ofFn fun p => (σ p).val).idxOf? x = none := by
  rw [List.idxOf?_eq_none_iff, List.mem_ofFn]
  rintro ⟨p, hp⟩
  have := (σ p).isLt
  omega

/-- `Fold::new` on a stage pencil's layout `L`: the memory-order axes are `L.perm` and the
memory shape `L.memExt` (`local_shape_memory`). An axis below `N` folds at its memory position
`L.perm.symm a` (`inverse_position`), so the dims are `stageFold` unless a checked product
overflows; an axis at or above `N` is `InvalidAxisIndex`. -/
theorem fold_new_stageFold_final (L : PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal.Layout N)
    (memAxes memory : Slice Std.Usize) (axis extra : Std.Usize)
    (hax : vals memAxes = List.ofFn fun p => (L.perm p).val) (hms : vals memory = List.ofFn L.memExt) :
    ∃ r, fold_new memAxes axis memory extra = ok r ∧
      if h : axis.val < N then
        match checkedProd 1 ((vals memory).take (L.perm.symm ⟨axis.val, h⟩).val),
          checkedProd 1 ((vals memory).drop ((L.perm.symm ⟨axis.val, h⟩).val + 1)) with
        | some _, some trail =>
          if trail * extra.val ≤ Usize.max then
            ∃ d, r = .Ok d ∧ d.val.map (·.val) =
              [(PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold L ⟨axis.val, h⟩
                  extra.val).1,
                (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold L ⟨axis.val, h⟩
                  extra.val).2.1,
                (PencilSpec.Algorithm.Fft.DistributedFftRoute.StageFold.stageFold L ⟨axis.val, h⟩
                  extra.val).2.2]
          else r = .Err .PreparationFailed
        | _, _ => r = .Err .PreparationFailed
      else r = .Err .InvalidAxisIndex := by
  apply wp_spec_to_exists
  unfold fold_new
  wp_bind (find_slot_spec memAxes axis) => o ho
  rw [hax] at ho
  by_cases h : axis.val < N
  · simp only [h, ↓reduceDIte]
    have hidx := idxOf?_perm L.perm ⟨axis.val, h⟩
    simp only at hidx
    rw [hidx] at ho
    obtain ⟨pos, rfl, hpos⟩ : ∃ pos, o = some pos ∧ pos.val = (L.perm.symm ⟨axis.val, h⟩).val := by
      cases o with
      | none => simp at ho
      | some pos => exact ⟨pos, rfl, by simpa using ho⟩
    obtain ⟨r, hr, hs⟩ := FftRoute.Fold.fold_dims_final L.memExt (L.perm.symm ⟨axis.val, h⟩)
      memory pos extra hms hpos
    simp only
    rw [hr, WP.spec_ok, ← hpos]
    exact hs
  · simp only [h, ↓reduceDIte]
    rw [idxOf?_perm_none L.perm axis.val (by omega)] at ho
    cases o with
    | none => simp
    | some _ => simp at ho

/-! ## `build_route` -/

open PencilSpec.Algorithm.Fft.DistributedFftRoute

open PencilSpec.Algorithm.Fft.DistributedFftRoute.UnifiedBuildRoute (routeAxes unifiedBuildRoute
  routeAxes_nodup routeAxes_ne_nil buildRouteOrdered_reshape)
open FftRoute.Route (kernelOrientation)

/-- `route_plan`'s result records `stages`: success, and each stage's output decomposition,
memory order and redistribution flag, row by row. -/
def StageRows (stages : List (RouteStage N M))
    (res : core.result.Result Unit RouteKernelError × Slice Std.Usize × Slice Std.Usize ×
      Slice Std.Usize × Slice Std.Usize × Slice Std.Usize × Slice Bool) : Prop :=
  res.1 = .Ok () ∧
    (vals res.2.2.2.2.1).take (stages.length * M) =
      (stages.map fun s => decompRow s.output).flatten ∧
    (vals res.2.2.2.2.2.1).take (stages.length * N) =
      (stages.map fun s => permRow s.output).flatten ∧
    res.2.2.2.2.2.2.val.take stages.length = stages.map (·.distributed)

private lemma stageRows_congr {stages stages' : List (RouteStage N M)} {res}
    (hd : stages'.map (fun s => decompRow s.output) = stages.map (fun s => decompRow s.output))
    (hp : stages'.map (fun s => permRow s.output) = stages.map (fun s => permRow s.output))
    (hb : stages'.map (·.distributed) = stages.map (·.distributed))
    (h : StageRows stages res) : StageRows stages' res := by
  have hl : stages'.length = stages.length := by simpa using congrArg List.length hb
  obtain ⟨h1, h3, h4, h5⟩ := h
  exact ⟨h1, by rw [hl, hd]; exact h3, by rw [hl, hp]; exact h4, by rw [hl, hb]; exact h5⟩

/-- The half-spectrum shape of an R2C plan on `input`: the real axis (last listed) has
`n / 2 + 1` entries. -/
def complexShapeOf (input : StageLayout N M) (resolved : List (Fin N)) (hne : resolved ≠ []) :
    Fin N → ℕ :=
  Function.update input.shape (resolved.getLast hne)
    (PencilSpec.Spec.Fft.FftApi.halfSpectrumLen (input.shape (resolved.getLast hne)))

/-- The shape of a stage's output: the half spectrum for R2C, the input's shape otherwise. -/
def stageShape (input : StageLayout N M) (resolved : List (Fin N)) (hne : resolved ≠ []) :
    Option UnifiedBuildRoute.Orientation → Fin N → ℕ
  | some .r2c => complexShapeOf input resolved hne
  | _ => input.shape

private lemma geometry_reshape (input : StageLayout N M) (shape : Fin N → ℕ)
    (hpos : ∀ a, 0 < shape a) (h : PencilSpec.Algorithm.Fft.PlanRequest.geometryError input = none) :
    PencilSpec.Algorithm.Fft.PlanRequest.geometryError (input.reshape shape) = none := by
  unfold PencilSpec.Algorithm.Fft.PlanRequest.geometryError at h ⊢
  split_ifs at h with h1 h2 h3
  have h2' : ¬ ∃ a, shape a = 0 := fun ⟨a, ha⟩ => by have := hpos a; omega
  simp only [h1, h2', h3, StageLayout.reshape, ↓reduceIte]

private lemma stageLayout_reshape_self (l : StageLayout N M) : l.reshape l.shape = l := rfl

/-- `build_route` on an input that passed `route_geometry`: `route_axes` writes the route axes,
`route_len` counts one stage per route axis, `route_plan` on rows for them gives the stage rows
of the input layout (an R2C plan calls `route_geometry`,
`route_len` and `route_plan` again on the half-spectrum input `Pencil::new_default` builds, with the same
decomposition, memory order and axes, hence the same rows), and the stages, initial target and
real side are `unifiedBuildRoute`'s: every stage pencil has its row's layout on the stage shape;
an R2C plan's stage 0 reads the input and its real side and initial target are stage 0's layout
on the real shape; a C2R plan's real side is the last stage's layout on the real shape. -/
theorem build_route_unifiedBuildRoute_final [NeZero N] (input : StageLayout N M)
    (resolved : List (Fin N)) (hne : resolved ≠ []) (o : Option UnifiedBuildRoute.Orientation)
    (n : ℕ) (pd : Bool) (hgeo : PencilSpec.Algorithm.Fft.PlanRequest.geometryError input = none)
    (mask : Slice Bool) (realAxis : Std.Usize) (axesOut : Slice Std.Usize)
    (hmask : mask.val = List.ofFn fun a : Fin N => decide (a ∈ resolved))
    (hreal : o ≠ none → realAxis.val = (resolved.getLast hne).val) (hout : axesOut.length = N)
    (global decomp perm axesS : Slice Std.Usize) (seen : Slice Bool)
    (hg : vals global = List.ofFn input.shape)
    (hd : vals decomp = decompRow input) (hp : vals perm = permRow input)
    (haS : vals axesS = (routeAxes resolved hne o).map (·.val)) (hseen : seen.length = N) :
    ∃ count ra, route_axes mask (kernelOrientation o) realAxis axesOut = ok (.Ok count, ra) ∧
      (vals ra).take count.val = (routeAxes resolved hne o).map (·.val) ∧
      route_geometry global decomp perm true = ok (.Ok ()) ∧
      (∀ complexGlobal : Slice Std.Usize, o = some .r2c →
        vals complexGlobal = List.ofFn (complexShapeOf input resolved hne) →
        route_geometry complexGlobal decomp perm true = ok (.Ok ())) ∧
      ∃ rows seen', route_len axesS seen = ok (.Ok rows, seen') ∧
      rows.val = (routeAxes resolved hne o).length ∧
      ∀ (dc pm nx dcs pms : Slice Std.Usize) (ds : Slice Bool),
        dc.length = M → pm.length = N → nx.length = N →
        dcs.length = rows.val * M → pms.length = rows.val * N → ds.length = rows.val →
      ∃ res parts first last,
        route_plan decomp perm axesS pd dc pm nx dcs pms ds = ok res ∧
        unifiedBuildRoute input resolved hne o n pd = some parts ∧ StageRows parts.stages res ∧
        parts.stages.length = rows.val ∧
        parts.stages.head? = some first ∧ parts.stages.getLast? = some last ∧
        Chained input parts.stages ∧
        (∀ s ∈ parts.stages, s.output.shape = stageShape input resolved hne o) ∧
        parts.initialTarget = (match o with
          | some .r2c => first.output.reshape input.shape
          | _ => first.output) ∧
        parts.realLayout = (match o with
          | none => none
          | some .r2c => some (first.output.reshape input.shape)
          | some .c2r =>
            some (last.output.reshape (Function.update input.shape (resolved.getLast hne) n))) := by
  obtain ⟨-, hMN, hposIn, hcan⟩ := PencilSpec.Algorithm.Fft.PlanRequest.geometryError_none input hgeo
  obtain ⟨r, hr, count, hc, hlen, hle, -, htk⟩ :=
    FftRoute.Route.route_axes_routeAxes_final resolved hne o mask realAxis axesOut hmask hreal hout
  obtain ⟨rg, hrg, hpg⟩ := route_geometry_geometryError_final input global decomp perm true hg hd hp
  rw [hgeo] at hpg
  set A := routeAxes resolved hne o with hA
  obtain ⟨stages, hrun, hch, hmap, hall, -⟩ :=
    buildRouteOrdered_rust_valid hMN input hcan A (routeAxes_nodup resolved hne o) pd
  have hAne : A ≠ [] := routeAxes_ne_nil resolved hne o
  rw [ite_eq_right hAne] at hmap
  obtain ⟨rl, hrl, hplan⟩ := route_plan_buildRouteOrdered_final input A pd decomp perm axesS seen
    hd hp haS hseen
  have hndA : A.Nodup := routeAxes_nodup resolved hne o
  simp only [hndA, ↓reduceIte] at hplan
  obtain ⟨rows, hrows1, hrv, hplan⟩ := hplan
  have hrv' : rows.val = A.length :=
    hrv.trans (Nat.max_eq_left (Nat.one_le_iff_ne_zero.2 (mt List.length_eq_zero_iff.1 hAne)))
  obtain ⟨first, rest, rfl⟩ : ∃ first rest, stages = first :: rest := by
    cases stages with
    | nil => exact absurd (by simpa using hmap.symm) hAne
    | cons f r => exact ⟨f, r, rfl⟩
  obtain ⟨last, hlast⟩ : ∃ last, (first :: rest).getLast? = some last :=
    ⟨_, List.getLast?_eq_some_getLast (List.cons_ne_nil _ _)⟩
  have hshape := PencilSpec.Algorithm.Fft.PlanBuild.chained_shape _ input hch hall
  have hfsrc : first.source = input := hch.1
  refine ⟨count, r.2, by rw [hr, ← hc], htk, by rw [hrg, hpg]; rfl, ?_, rows, rl.2,
    by rw [hrl, ← hrows1], hrv', ?_⟩
  · intro complexGlobal ho hcg
    have hcpos : ∀ a, 0 < complexShapeOf input resolved hne a := by
      intro a
      unfold complexShapeOf
      by_cases ha : a = resolved.getLast hne
      · subst ha; simp [PencilSpec.Spec.Fft.FftApi.halfSpectrumLen]
      · rw [Function.update_of_ne ha]; exact hposIn a
    obtain ⟨rg', hrg', hpg'⟩ := route_geometry_geometryError_final
      (input.reshape (complexShapeOf input resolved hne)) complexGlobal decomp perm true hcg hd hp
    rw [geometry_reshape input _ hcpos hgeo] at hpg'
    rw [hrg', hpg']; rfl
  intro dc pm nx dcs pms ds hdc hpm hnx hdcs hpms hds
  obtain ⟨res, hres, hpost⟩ := hplan dc pm nx dcs pms ds hdc hpm hnx hdcs hpms hds
  rw [hrun] at hpost
  have hrows : StageRows (first :: rest) res := by
    obtain ⟨h1, -, h3, h4, h5⟩ := hpost
    exact ⟨h1, h3, h4, h5⟩
  have hlen2 : (first :: rest).length = rows.val := hpost.2.1
  rcases o with _ | _ | _
  · refine ⟨res, ⟨first :: rest, first.output, none⟩, first, last, hres, ?_, hrows, hlen2, rfl,
      hlast, hch, fun s hs => hshape s hs, rfl, rfl⟩
    simp [unifiedBuildRoute, ← hA, hrun]
  · set cs := complexShapeOf input resolved hne with hcs
    have hcr := buildRouteOrdered_reshape input A pd cs
    rw [hrun] at hcr
    let first' : RouteStage N M := { first.reshape cs with source := input, distributed := first.distributed }
    refine ⟨res, ⟨first' :: rest.map (RouteStage.reshape cs), first.output, some first.output⟩,
      first', (first' :: rest.map (RouteStage.reshape cs)).getLast (List.cons_ne_nil _ _), hres, ?_,
      ?_, by simpa using hlen2, rfl, List.getLast?_eq_some_getLast _, ?_, ?_, ?_, ?_⟩
    · simp only [hcs, complexShapeOf] at hcr
      simp [unifiedBuildRoute, ← hA, hrun, hcr, first', complexShapeOf, cs]
    · refine stageRows_congr ?_ ?_ ?_ hrows <;> simp [first', RouteStage.reshape, StageLayout.reshape,
        decompRow, permRow, Function.comp_def]
    · exact ⟨rfl, UnifiedBuildRoute.Chained.reshape cs first.output rest hch.2⟩
    · intro s hs
      rcases List.mem_cons.mp hs with rfl | hs
      · rfl
      · obtain ⟨s', -, rfl⟩ := List.mem_map.mp hs; rfl
    · show first.output = (first.output.reshape cs).reshape input.shape
      rw [show (first.output.reshape cs).reshape input.shape = first.output.reshape input.shape from rfl,
        ← hshape first (by simp)]
      rfl
    · show some first.output = some ((first.output.reshape cs).reshape input.shape)
      rw [show (first.output.reshape cs).reshape input.shape = first.output.reshape input.shape from rfl,
        ← hshape first (by simp)]
      rfl
  · refine ⟨res, ⟨first :: rest, first.output, some (last.output.reshape
      (Function.update input.shape (resolved.getLast hne) n))⟩, first, last, hres, ?_, hrows, hlen2,
      rfl, hlast, hch, fun s hs => hshape s hs, rfl, rfl⟩
    simp [unifiedBuildRoute, ← hA, hrun, hlast]

open PencilSpec.Algorithm.Fft.PlanBuild (Call)
open PencilSpec.Algorithm.Fft.PlanRequest (Request geometryError)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute (layoutOf)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (orientationOf)

/-- `build_route` for one rank's call `c` and its agreed request `q` (the mask holds exactly
the listed axes, the real axis is the last listed one): `route_geometry` on the input decides
first, and a rejection is `Call.route`'s error (`map_route_error`). After it, the route kernels
succeed, so the result is the first pencil-construction or allocation failure `fault`
(`build_route_ordered`'s `try_vec` and `reconfigured`, `Pencil::new_default` for R2C,
`Pencil::new_permuted` for C2R), or else the route whose rows `route_plan` writes. -/
theorem build_route_route_final [NeZero N] (c : Call N M) (q : Request N)
    (fault : Option PencilSpec.Spec.Fft.DistributedFft.Error) (hq : 2 ≤ N → q.listed ≠ [])
    (mask : Slice Bool) (realAxis : Std.Usize) (axesOut : Slice Std.Usize)
    (hmask : mask.val = List.ofFn fun a : Fin N => decide (a ∈ q.listed))
    (hreal : ∀ ne : q.listed ≠ [], orientationOf q.transform ≠ none →
      realAxis.val = (q.listed.getLast ne).val)
    (hout : axesOut.length = N) (global decomp perm : Slice Std.Usize)
    (hg : vals global = List.ofFn (layoutOf c.input).shape)
    (hd : vals decomp = decompRow (layoutOf c.input)) (hp : vals perm = permRow (layoutOf c.input)) :
    ∃ rg, route_geometry global decomp perm true = ok rg ∧
      match c.route q fault with
      | .error e => (∃ ke, rg = .Err ke ∧ Request.kernelError ke = e) ∨ (rg = .Ok () ∧ fault = some e)
      | .ok parts => rg = .Ok () ∧ fault = none ∧ ∃ ne : q.listed ≠ [],
          (∃ count ra, route_axes mask (kernelOrientation (orientationOf q.transform)) realAxis
              axesOut = ok (.Ok count, ra) ∧
            (vals ra).take count.val = (routeAxes q.listed ne (orientationOf q.transform)).map (·.val)) ∧
          unifiedBuildRoute (layoutOf c.input) q.listed ne (orientationOf q.transform)
            (q.full (q.listed.getLast ne)) c.permuteDims = some parts ∧
          ∀ (axesS : Slice Std.Usize) (seen : Slice Bool),
            vals axesS = (routeAxes q.listed ne (orientationOf q.transform)).map (·.val) →
            seen.length = N →
            ∃ rows seen', route_len axesS seen = ok (.Ok rows, seen') ∧
            ∀ (dc pm nx dcs pms : Slice Std.Usize) (ds : Slice Bool),
              dc.length = M → pm.length = N → nx.length = N →
              dcs.length = rows.val * M → pms.length = rows.val * N → ds.length = rows.val →
              ∃ res, route_plan decomp perm axesS c.permuteDims dc pm nx dcs pms ds = ok res ∧
                StageRows parts.stages res ∧ parts.stages.length = rows.val := by
  obtain ⟨rg, hrg, hpg⟩ := route_geometry_geometryError_final (layoutOf c.input) global decomp perm
    true hg hd hp
  refine ⟨rg, hrg, ?_⟩
  cases hgeo : geometryError (layoutOf c.input) with
  | some e =>
    have hroute : c.route q fault = .error e := by
      unfold Call.route; rw [hgeo]
    rw [hroute]
    rw [hgeo] at hpg
    left
    rcases e <;> simp only at hpg
    · exact ⟨_, hpg, rfl⟩
    · obtain ⟨a, ha, -⟩ := hpg; exact ⟨_, ha, rfl⟩
    · exact ⟨_, hpg, rfl⟩
  | none =>
    rw [hgeo] at hpg
    simp only [↓reduceIte] at hpg
    obtain ⟨hM, hMN, -, -⟩ := PencilSpec.Algorithm.Fft.PlanRequest.geometryError_none _ hgeo
    have ne : q.listed ≠ [] := hq (by omega)
    obtain ⟨parts, hparts⟩ := PencilSpec.Algorithm.Fft.PlanBuild.route_total c q ne hgeo
    cases fault with
    | some e =>
      have hroute : c.route q (some e) = .error e := by unfold Call.route; rw [hgeo]
      rw [hroute]
      exact Or.inr ⟨hpg, rfl⟩
    | none =>
      rw [hparts]
      obtain ⟨-, -, ne', hu⟩ := (PencilSpec.Algorithm.Fft.PlanBuild.route_ok c q none parts).1 hparts
      refine ⟨hpg, rfl, ne', ?_, hu, ?_⟩
      · obtain ⟨r, hr, count, hc, -, -, -, htk⟩ := FftRoute.Route.route_axes_routeAxes_final q.listed
          ne' _ mask realAxis axesOut hmask (hreal ne') hout
        exact ⟨count, r.2, by rw [hr, ← hc], htk⟩
      · intro axesS seen haS hseen
        obtain ⟨-, -, -, -, -, -, rows, seen', hrl, -, hplan⟩ :=
          build_route_unifiedBuildRoute_final (layoutOf c.input) q.listed ne'
            (orientationOf q.transform) (q.full (q.listed.getLast ne')) c.permuteDims hgeo mask
            realAxis axesOut hmask (hreal ne') hout global decomp perm axesS seen hg hd hp haS hseen
        refine ⟨rows, seen', hrl, fun dc pm nx dcs pms ds hdc hpm hnx hdcs hpms hds => ?_⟩
        obtain ⟨res, parts', -, -, hres, hu', hrows, hlen, -⟩ :=
          hplan dc pm nx dcs pms ds hdc hpm hnx hdcs hpms hds
        rw [hu] at hu'
        cases Option.some.inj hu'
        exact ⟨res, hres, hrows, hlen⟩

end PencilSpec.Impl.Fft.FftRoute.Plan
