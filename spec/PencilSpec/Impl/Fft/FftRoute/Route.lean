import Aeneas
import PencilSpec.Algorithm.Fft.PlanBuild
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon

/-! Refinement of `transition_kind` and `route_axes` of `crates/pencil-fft/src/route_kernel.rs` to
the stage transitions and the route axes of `build_route`. -/
namespace PencilSpec.Impl.Fft.FftRoute.Route

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Fft.DistributedFftRoute
open StageRoute (RouteStage)
open StageTransitions (Transition classify)
open UnifiedBuildRoute (RouteParts transverse routeAxes)
open PencilSpec.Algorithm.Fft.PlanBuild (transitionKindAt)

variable {N M : ℕ}

/-! ## Stage transitions -/

/-- The model transition of a kernel transition kind. -/
def transitionOf : TransitionKind → Transition
  | .Identity => .identity
  | .Local => .local
  | .Distributed => .distributed

/-- `build_transitions` passes the stage's distributed flag and `Pencil::same_layout` of its two
layouts. -/
theorem transition_kind_classify_final (s : RouteStage N M) :
    ∃ k, transition_kind s.distributed (decide (s.source = s.output)) = ok k ∧
      transitionOf k = classify s := by
  unfold transition_kind classify
  cases s.distributed <;> by_cases h : s.source = s.output <;> simp [h, transitionOf]

/-- The transition of slot `slot`: `build_core` passes `[stages[0].source, initial_target]` with
`distributed[0]` to `build_transitions` for slot `0`, then the stage outputs with
`distributed[1..]`, so slot `i > 0` joins `stages[i - 1].output` to `stages[i].output` with
`distributed[i]`. There is no transition from slot `stages.len()` on. -/
theorem transition_kind_transitionKindAt_final (parts : RouteParts N M) (slot : ℕ) :
    (transitionKindAt parts slot = none ↔ parts.stages.length ≤ slot) ∧
    ∀ h : slot < parts.stages.length,
      ∃ k, transition_kind parts.stages[slot].distributed
          (decide ((if slot = 0 then (parts.stages[0]'(by omega)).source
              else (parts.stages[slot - 1]'(by omega)).output) =
            (if slot = 0 then parts.initialTarget else parts.stages[slot].output))) = ok k ∧
        transitionKindAt parts slot = some (transitionOf k) := by
  obtain ⟨stages, it, rl⟩ := parts
  have tk : ∀ (d : Bool) (b : Bool), ∃ k, transition_kind d b = ok k ∧
      transitionOf k = if d then .distributed else if b then .identity else .local := by
    intro d b; cases d <;> cases b <;> simp [transition_kind, transitionOf]
  cases stages with
  | nil => simp [transitionKindAt]
  | cons f rest =>
    dsimp only at *
    refine ⟨?_, fun h => ?_⟩
    · rcases Nat.eq_zero_or_pos slot with rfl | h0
      · simp [transitionKindAt]
      · simp only [transitionKindAt, Nat.pos_iff_ne_zero.1 h0, ↓reduceIte]
        by_cases hs : slot < (f :: rest).length
        · rw [List.getElem?_eq_getElem (l := f :: rest) (i := slot - 1) (by omega),
            List.getElem?_eq_getElem hs]
          simp only [List.length_cons] at hs
          simp only [reduceCtorEq, false_iff, List.length_cons]; omega
        · rw [List.getElem?_eq_none (l := f :: rest) (i := slot) (by omega)]
          simp only [List.length_cons] at hs
          constructor
          · intro; simp only [List.length_cons]; omega
          · intro; split <;> simp_all
    · rcases Nat.eq_zero_or_pos slot with rfl | h0
      · obtain ⟨k, hk, hk'⟩ := tk f.distributed (decide (f.source = it))
        refine ⟨k, by simpa using hk, ?_⟩
        simp [transitionKindAt, hk', classify]
      · have h1 : slot ≠ 0 := by omega
        obtain ⟨k, hk, hk'⟩ := tk (f :: rest)[slot].distributed
          (decide ((f :: rest)[slot - 1].output = (f :: rest)[slot].output))
        refine ⟨k, by simpa [h1] using hk, ?_⟩
        simp only [transitionKindAt, h1, ↓reduceIte]
        rw [List.getElem?_eq_getElem (l := f :: rest) (i := slot - 1) (by simp at h ⊢; omega),
          List.getElem?_eq_getElem h, hk']
        simp [classify]

/-! ## Route axes -/

/-- The axes among `axes` that `push_ascending` and `push_descending` write: set in `mask` and
not `skip`. -/
private def picked (mask : Slice Bool) (skip : ℕ) (axes : List ℕ) : List ℕ :=
  axes.filter fun a => mask.val[a]! && a != skip

private lemma picked_le (mask : Slice Bool) (skip : ℕ) {l l' : List ℕ} (h : List.Sublist l l') :
    (picked mask skip l).length ≤ (picked mask skip l').length := (h.filter _).length_le

private lemma push_ascending_spec (mask : Slice Bool) (skip : Std.Usize) (out : Slice Std.Usize)
    (start : Std.Usize)
    (h : start.val + (picked mask skip.val (List.range mask.length)).length ≤ out.length) :
    push_ascending mask skip out start ⦃ r =>
      r.1.val = start.val + (picked mask skip.val (List.range mask.length)).length ∧
      r.2.length = out.length ∧
      (vals r.2).take r.1.val =
        (vals out).take start.val ++ picked mask skip.val (List.range mask.length) ⦄ := by
  unfold push_ascending
  have hmax : mask.length ≤ Usize.max := Slice.length_ineq mask
  have hml : mask.length = mask.val.length := rfl
  wp_loop push_ascending_loop
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => mask.length - st.2.2.val)
    inv (fun st => st.2.2.val ≤ mask.length ∧ st.1.length = out.length ∧
      st.2.1.val = start.val + (picked mask skip.val (List.range st.2.2.val)).length ∧
      (vals st.1).take st.2.1.val =
        (vals out).take start.val ++ picked mask skip.val (List.range st.2.2.val))
  · rintro ⟨o, c, ax⟩ ⟨hax, ho, hc, htk⟩
    dsimp only at hax ho hc htk ⊢
    have hol : o.length = o.val.length := rfl
    unfold push_ascending_loop.body
    wp_if_lt hlt | hge
    · wp_idx mask ax as b hb
      have hr : List.range (ax.val + 1) = List.range ax.val ++ [ax.val] := List.range_succ
      have hmono := picked_le mask skip.val
        (List.range_sublist.2 (show ax.val + 1 ≤ mask.length by omega))
      have hb' : (mask.val[ax.val]?).getD false = b := by
        rw [List.getElem?_eq_getElem hlt]; exact hb.symm
      by_cases hp : b = true ∧ ax.val ≠ skip.val
      · obtain ⟨rfl, hne⟩ := hp
        have hpk : picked mask skip.val (List.range (ax.val + 1)) =
            picked mask skip.val (List.range ax.val) ++ [ax.val] := by
          simp [picked, hr, List.filter_append, hb', hne]
        rw [hpk, List.length_append, List.length_singleton] at hmono
        have hco : c.val < o.length := by omega
        simp only [usize_bne_true hne, ↓reduceIte]
        apply WP.spec_bind (Pₘ := fun r : Slice Std.Usize × Std.Usize =>
          r.1 = o.set c ax ∧ r.2.val = c.val + 1)
        · wp_upd o c ax as s hs
          have : o.length ≤ Usize.max := Slice.length_ineq o
          wp_bind (add_one_val_spec c (by omega)) => c1 hc1
          wp_ok ⟨hs, hc1⟩
        rintro ⟨s, c1⟩ ⟨hs, hc1⟩
        dsimp only at hs hc1 ⊢
        wp_bind (add_one_val_spec ax (by omega)) => ax1 hax1
        wp_ok
        refine ⟨⟨by omega, by simp [hs, ho], by rw [hax1, hpk]; simp; omega, ?_⟩, by omega⟩
        rw [hax1, hpk, hc1, hs, vals_set, list_take_set _ _ _ (by simpa using hco), htk,
          List.append_assoc]
      · have hpk : picked mask skip.val (List.range (ax.val + 1)) =
            picked mask skip.val (List.range ax.val) := by
          simp only [picked, hr, List.filter_append]
          by_cases hbt : b = true
          · have : ax.val = skip.val := by tauto
            simp [this]
          · simp [hb', hbt]
        have hstep : (if b then (if (ax != skip) = true then
              (do let s ← Slice.update o c ax; let c2 ← c + 1#usize; ok (s, c2))
              else ok (o, c)) else ok (o, c)) = ok (o, c) := by
          by_cases hbt : b = true
          · have : ax.val = skip.val := by tauto
            simp [hbt, usize_bne_false this]
          · simp [hbt]
        rw [hstep, bind_ok]
        wp_bind (add_one_val_spec ax (by omega)) => ax1 hax1
        wp_ok
        exact ⟨⟨by omega, ho, by rw [hax1, hpk]; exact hc, by rw [hax1, hpk]; exact htk⟩, by omega⟩
    · have he : ax.val = mask.length := by omega
      wp_ok
      rw [he] at hc htk
      exact ⟨hc, ho, htk⟩
  · simp [picked]

private lemma push_descending_spec (mask : Slice Bool) (skip : Std.Usize) (out : Slice Std.Usize)
    (h : (picked mask skip.val (List.range mask.length)).length ≤ out.length) :
    push_descending mask skip out ⦃ r =>
      r.1.val = (picked mask skip.val (List.range mask.length)).length ∧
      r.2.length = out.length ∧
      (vals r.2).take r.1.val = (picked mask skip.val (List.range mask.length)).reverse ⦄ := by
  unfold push_descending
  have hmax : mask.length ≤ Usize.max := Slice.length_ineq mask
  have hml : mask.length = mask.val.length := rfl
  wp_loop push_descending_loop
    measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => st.2.2.val)
    inv (fun st => st.2.2.val ≤ mask.length ∧ st.1.length = out.length ∧
      st.2.1.val = (picked mask skip.val ((List.range mask.length).drop st.2.2.val)).length ∧
      (vals st.1).take st.2.1.val =
        (picked mask skip.val ((List.range mask.length).drop st.2.2.val)).reverse)
  · rintro ⟨o, c, ax⟩ ⟨hax, ho, hc, htk⟩
    dsimp only at hax ho hc htk ⊢
    have hol : o.length = o.val.length := rfl
    unfold push_descending_loop.body
    by_cases hpos : ax > 0#usize
    · have hpos' : 0 < ax.val := by simpa using hpos
      simp only [hpos, ↓reduceIte]
      wp_bind (Usize.sub_spec (x := ax) (y := 1#usize) (by simp; omega)) => ax1 hax1
      replace hax1 : ax1.val = ax.val - 1 := by simp at hax1; omega
      wp_bind (Slice.index_usize_spec mask ax1 (by omega)) => b hb
      have hdr : (List.range mask.length).drop (ax.val - 1) =
          (ax.val - 1) :: (List.range mask.length).drop ax.val := by
        rw [List.drop_eq_getElem_cons (by simp; omega), List.getElem_range,
          Nat.sub_add_cancel hpos']
      have hmono := picked_le mask skip.val
        (List.drop_sublist (ax.val - 1) (List.range mask.length))
      have hb' : (mask.val[ax.val - 1]?).getD false = b := by
        rw [List.getElem?_eq_getElem (by omega)]; simp [hb, hax1]
      by_cases hp : b = true ∧ ax1.val ≠ skip.val
      · obtain ⟨rfl, hne⟩ := hp
        have hpk : picked mask skip.val ((List.range mask.length).drop ax1.val) =
            (ax.val - 1) :: picked mask skip.val ((List.range mask.length).drop ax.val) := by
          rw [hax1] at hne ⊢
          simp [picked, hdr, hb', hne]
        rw [← hax1, hpk, List.length_cons] at hmono
        have hco : c.val < o.length := by omega
        simp only [usize_bne_true hne, ↓reduceIte]
        wp_upd o c ax1 as s hs
        have : o.length ≤ Usize.max := Slice.length_ineq o
        wp_bind (add_one_val_spec c (by omega)) => c1 hc1
        wp_ok
        refine ⟨⟨by omega, by simp [hs, ho], by rw [hpk, List.length_cons]; omega, ?_⟩, by omega⟩
        rw [hpk, hc1, hs, vals_set, list_take_set _ _ _ (by simpa using hco), htk, hax1]
        simp
      · have hpk : picked mask skip.val ((List.range mask.length).drop ax1.val) =
            picked mask skip.val ((List.range mask.length).drop ax.val) := by
          rw [hax1]
          simp only [picked, hdr, List.filter_cons]
          by_cases hbt : b = true
          · have : ax.val - 1 = skip.val := by rw [← hax1]; tauto
            simp [this]
          · simp [hb', hbt]
        by_cases hbt : b = true
        · have : ax1.val = skip.val := by tauto
          simp only [hbt, usize_bne_false this, Bool.false_eq_true, ↓reduceIte]
          wp_ok
          exact ⟨⟨by omega, ho, by rw [hpk]; exact hc, by rw [hpk]; exact htk⟩, by omega⟩
        · simp only [hbt, Bool.false_eq_true, ↓reduceIte]
          wp_ok
          exact ⟨⟨by omega, ho, by rw [hpk]; exact hc, by rw [hpk]; exact htk⟩, by omega⟩
    · have he : ax.val = 0 := by simp at hpos; omega
      simp only [hpos, ↓reduceIte]
      wp_ok
      rw [he, List.drop_zero] at hc htk
      exact ⟨hc, ho, htk⟩
  · simp [picked]

private lemma picked_transverse (resolved : List (Fin N)) (mask : Slice Bool)
    (hmask : mask.val = List.ofFn fun a : Fin N => decide (a ∈ resolved))
    (s : ℕ) (r : Option (Fin N)) (hs : ∀ a : Fin N, a.val = s ↔ some a = r) :
    picked mask s (List.range mask.length) = (transverse resolved r).map (·.val) := by
  have hl : mask.length = N := by simp [Slice.length, hmask]
  rw [hl, ← List.map_coe_finRange_eq_range, picked, List.filter_map, transverse]
  congr 1
  apply List.filter_congr
  intro a _
  simp only [Function.comp, hmask, list_ofFn_get_fin]
  by_cases h : some a = r
  · simp [h, (hs a).2 h]
  · simp [h, show a.val ≠ s from fun e => h ((hs a).1 e)]


/-- The kernel orientation of a model orientation. -/
def kernelOrientation : Option UnifiedBuildRoute.Orientation → Option Orientation
  | none => none
  | some .r2c => some .R2c
  | some .c2r => some .C2r

private lemma route_axes_spec (resolved : List (Fin N)) (hne : resolved ≠ [])
    (o : Option UnifiedBuildRoute.Orientation) (mask : Slice Bool) (realAxis : Std.Usize)
    (out : Slice Std.Usize)
    (hmask : mask.val = List.ofFn fun a : Fin N => decide (a ∈ resolved))
    (hreal : o ≠ none → realAxis.val = (resolved.getLast hne).val) (hout : out.length = N) :
    ∃ r, route_axes mask (kernelOrientation o) realAxis out = ok r ∧
      ∃ count : Std.Usize, r.1 = .Ok count ∧ r.2.length = N ∧ count.val ≤ N ∧
        (vals r.2).take count.val = match o with
          | none => (transverse resolved none).map (·.val)
          | some .r2c =>
            realAxis.val :: (transverse resolved (some (resolved.getLast hne))).map (·.val)
          | some .c2r =>
            (transverse resolved (some (resolved.getLast hne))).reverse.map (·.val) ++
              [realAxis.val] := by
  have hml : mask.length = N := by simp [Slice.length, hmask]
  have hN : 0 < N := (resolved.getLast hne).pos
  have hmv : mask.val.length = N := hml
  have hov : out.val.length = N := hout
  apply wp_spec_to_exists
  unfold route_axes
  simp only [slice_len_eq_false (show out.length = mask.length by omega), Bool.false_eq_true,
    ↓reduceIte]
  rcases o with _ | _ | _
  · simp only [kernelOrientation]
    have hp := picked_transverse resolved mask hmask (Slice.len mask).val none
      (fun a => by simp only [Slice.len_val, reduceCtorEq, iff_false]; omega)
    have hb : (picked mask (Slice.len mask).val (List.range mask.length)).length ≤ N := by
      rw [hp, List.length_map, transverse]
      exact (List.length_filter_le _ _).trans (by simp)
    wp_bind (push_ascending_spec mask (Slice.len mask) out 0#usize
      (by rw [show (0#usize : Std.Usize).val = 0 from rfl]; omega))
      as ⟨cnt, o1⟩ ⟨hc, hl1, htk⟩
    wp_ok
    simp only at hc hl1 htk
    refine ⟨cnt, rfl, by omega, by rw [show (0#usize : Std.Usize).val = 0 from rfl] at hc; omega, ?_⟩
    rw [htk, hp]
    simp
  all_goals
    have hr : realAxis.val = (resolved.getLast hne).val := hreal (by simp)
    have hp := picked_transverse resolved mask hmask realAxis.val (some (resolved.getLast hne))
      (fun a => by rw [hr, Option.some_inj, Fin.val_inj])
    have hlt : (transverse resolved (some (resolved.getLast hne))).length < N := by
      rw [transverse]
      refine lt_of_lt_of_le (List.length_filter_lt_length_iff_exists.2
        ⟨resolved.getLast hne, List.mem_finRange _, by simp⟩) (by simp)
    simp only [kernelOrientation, show ¬ realAxis ≥ Slice.len mask by simp; omega, ↓reduceIte]
  · wp_bind (Slice.update_spec out 0#usize realAxis (by simp; omega)) as o1 ho1
    have hl0 : (picked mask realAxis.val (List.range mask.length)).length < N := by rw [hp]; simpa
    have ho1l : o1.length = N := by simp [ho1, Slice.length, hov]
    wp_bind (push_ascending_spec mask realAxis o1 1#usize
      (by rw [show (1#usize : Std.Usize).val = 1 from rfl, ho1l]; omega))
      as ⟨cnt, o2⟩ ⟨hc, hl2, htk⟩
    wp_ok
    simp only at hc hl2 htk
    refine ⟨cnt, rfl, by omega, by rw [show (1#usize : Std.Usize).val = 1 from rfl] at hc; omega, ?_⟩
    rw [htk, hp, ho1, vals_set]
    obtain ⟨y, ys, hys⟩ :=
      List.exists_cons_of_length_pos (show 0 < (vals out).length by simp; omega)
    simp [hys]
  · have hl0 : (picked mask realAxis.val (List.range mask.length)).length < N := by rw [hp]; simpa
    wp_bind (push_descending_spec mask realAxis out (by omega)) as ⟨cnt, o1⟩ ⟨hc, hl1, htk⟩
    simp only at hc hl1 htk ⊢
    rw [hp, List.length_map] at hc
    have hol : o1.length = o1.val.length := rfl
    wp_upd o1 cnt realAxis as o2 ho2
    have : o1.val.length ≤ Usize.max := Slice.length_ineq o1
    wp_bind (add_one_val_spec cnt (by omega)) => c1 hc1
    wp_ok
    refine ⟨c1, rfl, by simp [ho2, Slice.length]; omega, by omega, ?_⟩
    rw [hc1, ho2, vals_set, list_take_set _ _ _ (by simp; omega), htk, hp]
    simp [List.map_reverse]

/-- The count a `route_axes` call returns is the length of the axes it wrote, so it is at most the
buffer's length. -/
private lemma count_eq_length {out : Slice Std.Usize} {count : Std.Usize} {l : List ℕ}
    (hle : count.val ≤ out.length) (htk : (vals out).take count.val = l) : count.val = l.length := by
  rw [← htk, List.length_take, vals, List.length_map]
  exact (Nat.min_eq_left hle).symm

/-- `build_route` passes the request's axis mask (set exactly on the resolved axes), the real
plan's orientation, its real axis (the last resolved axis) and `[0; N]`, and keeps the first
`count` axes: `count` is the number of route axes, at most `N`, so `&axes[..count]` is in
bounds. -/
theorem route_axes_routeAxes_final (resolved : List (Fin N)) (hne : resolved ≠ [])
    (o : Option UnifiedBuildRoute.Orientation) (mask : Slice Bool) (realAxis : Std.Usize)
    (out : Slice Std.Usize)
    (hmask : mask.val = List.ofFn fun a : Fin N => decide (a ∈ resolved))
    (hreal : o ≠ none → realAxis.val = (resolved.getLast hne).val) (hout : out.length = N) :
    ∃ r, route_axes mask (kernelOrientation o) realAxis out = ok r ∧
      ∃ count : Std.Usize, r.1 = .Ok count ∧ r.2.length = N ∧ count.val ≤ N ∧
        count.val = (routeAxes resolved hne o).length ∧
        (vals r.2).take count.val = (routeAxes resolved hne o).map (·.val) := by
  obtain ⟨r, hr, count, hc, hlen, hle, htk⟩ :=
    route_axes_spec resolved hne o mask realAxis out hmask hreal hout
  have htk' : (vals r.2).take count.val = (routeAxes resolved hne o).map (·.val) := by
    rw [htk]
    rcases o with _ | _ | _ <;> simp [routeAxes, hreal]
  refine ⟨r, hr, count, hc, hlen, hle, ?_, htk'⟩
  rw [count_eq_length (by omega) htk', List.length_map]

/-- The same call through `transverse`: the ascending selected axes, after the real axis for R2C
and reversed before it for C2R; `count` is the length of that list, at most `N`. -/
theorem route_axes_transverse_final (resolved : List (Fin N)) (hne : resolved ≠ [])
    (o : Option UnifiedBuildRoute.Orientation) (mask : Slice Bool) (realAxis : Std.Usize)
    (out : Slice Std.Usize)
    (hmask : mask.val = List.ofFn fun a : Fin N => decide (a ∈ resolved))
    (hreal : o ≠ none → realAxis.val = (resolved.getLast hne).val) (hout : out.length = N) :
    ∃ r, route_axes mask (kernelOrientation o) realAxis out = ok r ∧
      ∃ count : Std.Usize, r.1 = .Ok count ∧ r.2.length = N ∧ count.val ≤ N ∧
        count.val = (match o with
          | none => transverse resolved none
          | some _ => transverse resolved (some (resolved.getLast hne))).length +
            (if o = none then 0 else 1) ∧
        (vals r.2).take count.val = match o with
          | none => (transverse resolved none).map (·.val)
          | some .r2c =>
            realAxis.val :: (transverse resolved (some (resolved.getLast hne))).map (·.val)
          | some .c2r =>
            (transverse resolved (some (resolved.getLast hne))).reverse.map (·.val) ++
              [realAxis.val] := by
  obtain ⟨r, hr, count, hc, hlen, hle, htk⟩ :=
    route_axes_spec resolved hne o mask realAxis out hmask hreal hout
  refine ⟨r, hr, count, hc, hlen, hle, ?_, htk⟩
  rw [count_eq_length (by omega) htk]
  rcases o with _ | _ | _ <;> simp

end PencilSpec.Impl.Fft.FftRoute.Route
