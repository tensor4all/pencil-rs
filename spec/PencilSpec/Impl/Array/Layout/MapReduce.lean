import Aeneas
import PencilSpec.Algorithm.Array.MapReduce
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.Arithmetic
import PencilSpec.Impl.Array.Layout.Pointwise

/-!
# Map-reduce shapes, counts, alignment and the visit loop

`collectives.rs` broadcasts the input extents with `broadcast_shape_into` (in place in
`prepare_map_reduce_many`, on a copy in `broadcast_shape_dims`), counts the plan with
`checked_product` and `plan_counts`, checks the inputs with `all_aligned` and writes every input's
base of each block with `block_bases` (`for_each_many`, `broadcast_bases`).
-/

namespace PencilSpec.Impl.Array.Layout.MapReduce

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Algorithm.Array.MapReduce
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon

variable {α β : Type}

/-! ## `broadcast_shape_into` -/

private lemma broadcastShape_length {a b s : List ℕ} (h : broadcastShape a b = some s) :
    a.length = b.length := by
  induction a generalizing b s with
  | nil => cases b <;> simp_all [broadcastShape]
  | cons x xs ih =>
    cases b with
    | nil => simp [broadcastShape] at h
    | cons y ys =>
      unfold broadcastShape at h
      split_ifs at h
      · obtain ⟨t, ht, -⟩ := Option.map_eq_some_iff.mp h; simp [ih ht]
      · obtain ⟨t, ht, -⟩ := Option.map_eq_some_iff.mp h; simp [ih ht]

/-- One axis: `broadcastShape` of the two lists is the merged head before the merged tails. -/
private lemma broadcastShape_cons (x y : ℕ) (xs ys : List ℕ) :
    broadcastShape (x :: xs) (y :: ys) =
      if x = 1 then (broadcastShape xs ys).map (y :: ·)
      else if x = y ∨ y = 1 then (broadcastShape xs ys).map (x :: ·) else none := by
  rw [show broadcastShape (x :: xs) (y :: ys) =
    if x = y ∨ y = 1 then (broadcastShape xs ys).map (x :: ·)
    else if x = 1 then (broadcastShape xs ys).map (y :: ·) else none from rfl]
  by_cases hx : x = 1
  · subst hx
    by_cases hy : y = 1
    · subst hy; simp
    · simp [hy, Ne.symm hy]
  · simp only [hx, ↓reduceIte]

private lemma bs_loop_spec (shape dims : Slice Std.Usize) (hlen : shape.length = dims.length) :
    broadcast_shape_into_loop shape dims 0#usize ⦃ r =>
      broadcastShape (vals shape) (vals dims) = if r.1 then some (vals r.2) else none ⦄ := by
  wp_slice_loop' broadcast_shape_into_loop body broadcast_shape_into_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => dims.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize =>
      st.1.length = shape.length ∧ st.2.val ≤ dims.length ∧ ∃ P : List ℕ, P.length = st.2.val ∧
        vals st.1 = P ++ (vals shape).drop st.2.val ∧
        broadcastShape (vals shape) (vals dims) =
          (broadcastShape ((vals shape).drop st.2.val) ((vals dims).drop st.2.val)).map (P ++ ·))
    as ⟨s, j⟩ ⟨hsl, hj, P, hP, hs, hbs⟩ if hlt' | hge
  · have hjs : j.val < shape.length := by omega
    have hsv : j.val < s.val.length := by have := hsl; simp only [Slice.length] at this hjs; omega
    have hjv : j.val < (vals s).length := by simpa using hsv
    wp_idx s j as x rfl
    wp_idx dims j as y rfl
    have hx : (s.val[j.val]'hsv).val = (vals shape)[j.val]'(by simp; omega) := by
      rw [← vals_getElem s j.val hjv]
      simp only [hs]
      rw [List.getElem_append_right (by omega)]
      simp [hP]
    have hds : (vals shape).drop j.val = (s.val[j.val]'hsv).val :: (vals shape).drop (j.val + 1) := by
      rw [hx]; exact List.drop_eq_getElem_cons _
    have hdd := vals_drop dims j.val hlt'
    rw [hds, hdd, broadcastShape_cons] at hbs
    by_cases h1 : s.val[j.val] = 1#usize
    · have h1v : (s.val[j.val]'hsv).val = 1 := by rw [h1]; rfl
      simp only [h1, ↓reduceIte]
      wp_upd s j (dims.val[j.val]) as s1 rfl
      wp_add_one_slice dims j hlt' as j1 hj1
      wp_ok
      refine ⟨⟨by simp [hsl], by omega, P ++ [(dims.val[j.val]'hlt').val], by simp [hP, hj1], ?_, ?_⟩,
        by omega⟩
      · rw [vals_set, hs, List.set_append_right _ _ (by omega), hP, Nat.sub_self, hds, hj1]
        simp
      · rw [hbs, ite_eq_left h1v, Option.map_map, hj1]
        congr 1; funext x; simp
    · have h1v : (s.val[j.val]'hsv).val ≠ 1 := fun h => h1 (by
        rw [usize_eq_iff]; exact h)
      simp only [h1, ↓reduceIte]
      by_cases hne : s.val[j.val] != dims.val[j.val]
      · have hne' : (s.val[j.val]'hsv).val ≠ (dims.val[j.val]'hlt').val := by
          simpa [usize_eq_iff] using hne
        simp only [hne, ↓reduceIte]
        by_cases hy : dims.val[j.val] != 1#usize
        · have hy' : (dims.val[j.val]'hlt').val ≠ 1 := by simpa [usize_eq_iff] using hy
          simp only [hy, ↓reduceIte]
          wp_ok
          rw [hbs, ite_eq_right h1v, ite_eq_right (by tauto)]; rfl
        · have hy' : (dims.val[j.val]'hlt').val = 1 := by simpa [usize_eq_iff] using hy
          simp only [hy, Bool.false_eq_true, ↓reduceIte]
          wp_add_one_slice dims j hlt' as j1 hj1
          wp_ok
          refine ⟨⟨hsl, by omega, P ++ [(s.val[j.val]'hsv).val], by simp [hP, hj1], ?_, ?_⟩,
            by omega⟩
          · rw [hs, hj1, hds]; simp
          · rw [hbs, ite_eq_right h1v, ite_eq_left (Or.inr hy'), Option.map_map, hj1]
            congr 1; funext x; simp
      · have heq : (s.val[j.val]'hsv).val = (dims.val[j.val]'hlt').val := by
          simpa [usize_eq_iff] using hne
        simp only [hne, Bool.false_eq_true, ↓reduceIte]
        wp_add_one_slice dims j hlt' as j1 hj1
        wp_ok
        refine ⟨⟨hsl, by omega, P ++ [(s.val[j.val]'hsv).val], by simp [hP, hj1], ?_, ?_⟩,
          by omega⟩
        · rw [hs, hj1, hds]; simp
        · rw [hbs, ite_eq_right h1v, ite_eq_left (Or.inl heq), Option.map_map, hj1]
          congr 1; funext x; simp
  · have hje : j.val = dims.length := by omega
    have hd1 : (vals shape).drop j.val = [] := List.drop_of_length_le (by rw [vals_length]; omega)
    have hd2 : (vals dims).drop j.val = [] := List.drop_of_length_le (by rw [vals_length]; omega)
    wp_ok
    rw [hbs, hd1, hd2, hs, hd1]
    simp [broadcastShape]
  · exact ⟨rfl, by simp, [], rfl, by simp, by simp⟩

/-- **`MapReduce.broadcastShape`** for `broadcast_shape_into` on every input: it reports whether
the extents broadcast, and on success leaves the broadcast shape in place. -/
theorem broadcastShape_final (shape dims : Slice Std.Usize) :
    ∃ merged shape', broadcast_shape_into shape dims = ok (merged, shape') ∧
      broadcastShape (vals shape) (vals dims) = if merged then some (vals shape') else none := by
  by_cases hlen : shape.length = dims.length
  · obtain ⟨⟨merged, shape'⟩, hr, h⟩ := wp_spec_to_exists (bs_loop_spec shape dims hlen)
    exact ⟨merged, shape', by simpa [broadcast_shape_into, slice_len_eq_false hlen] using hr, h⟩
  · refine ⟨false, shape, by simp [broadcast_shape_into, slice_len_ne_true hlen], ?_⟩
    rw [ite_eq_right Bool.false_ne_true]
    cases h : broadcastShape (vals shape) (vals dims) with
    | none => rfl
    | some s => exact absurd (by simpa using broadcastShape_length h) hlen


/-! ## The broadcast shape of several inputs -/

/-- The loop over the inputs after the first: once one fails to broadcast, the loop has
returned. -/
private lemma shape_loop (rest : List (Slice Std.Usize)) (acc : Option (Slice Std.Usize)) :
    ∃ r, rest.foldlM (fun acc dims => match acc with
        | none => (ok none : Result (Option (Slice Std.Usize)))
        | some shape => do
          let (merged, shape') ← broadcast_shape_into shape dims
          ok (if merged then some shape' else none)) acc = ok r ∧
      r.map vals = acc.bind fun a => (rest.map vals).foldlM broadcastShape (vals a) := by
  induction rest generalizing acc with
  | nil => exact ⟨acc, rfl, by cases acc <;> rfl⟩
  | cons d ds ih =>
    cases acc with
    | none =>
      obtain ⟨r, hr, h⟩ := ih none
      exact ⟨r, by simpa using hr, by simpa using h⟩
    | some a =>
      obtain ⟨merged, a', hk, hm⟩ := broadcastShape_final a d
      obtain ⟨r, hr, h⟩ := ih (if merged then some a' else none)
      refine ⟨r, by simpa [hk] using hr, ?_⟩
      rw [h]
      simp only [Option.bind_some, List.map_cons, List.foldlM_cons, hm]
      cases merged <;> rfl

/-- **`MapReduce.Rank.shape?`** for `prepare_map_reduce_many`: the shape starts as a copy of the
first input's extents, and `broadcast_shape_into` merges each later input's extents in place;
the first `false` returns `CollectivePreconditionFailed`. An empty slice returns that error
before the shape step. -/
theorem shape?_final (c : Rank α β) (first : Slice Std.Usize) (rest : List (Slice Std.Usize))
    (hext : c.extents = vals first :: rest.map vals) :
    ∃ r : Option (Slice Std.Usize),
      rest.foldlM (fun acc dims => match acc with
        | none => (ok none : Result (Option (Slice Std.Usize)))
        | some shape => do
          let (merged, shape') ← broadcast_shape_into shape dims
          ok (if merged then some shape' else none)) (some first) = ok r ∧
      c.shape? = r.map vals := by
  obtain ⟨r, hr, h⟩ := shape_loop rest (some first)
  exact ⟨r, hr, by rw [Rank.shape?, hext, h]; rfl⟩

/-- **`MapReduce.fixedShape`** for `prepare_map_reduce_fixed` (`map_reduce2`, `map_reduce3`):
`broadcast_shape_dims` returns `None` on unequal lengths before allocating, else runs
`broadcast_shape_into` on a copy of the left extents; with a third input a first-pair mismatch
is `CollectivePreconditionFailed` and the pair's shape is broadcast with the third extents. -/
theorem fixedShape_final (a b : Slice Std.Usize) (third : Option (Slice Std.Usize)) :
    ∃ r : Except PencilSpec.Algorithm.Array.LayoutPreflight.Error (Option (Slice Std.Usize)),
      (do
        let step := fun (l r : Slice Std.Usize) =>
          if l.length = r.length then do
            let (merged, shape) ← broadcast_shape_into l r
            ok (if merged then some shape else none)
          else (ok none : Result (Option (Slice Std.Usize)))
        let first ← step a b
        match third, first with
        | none, s => ok (.ok s)
        | some _, none => ok (.error .preconditionFailed)
        | some d, some s => do let t ← step s d; ok (.ok t)) = ok r ∧
      fixedShape (vals a :: vals b :: (third.map vals).toList) = r.map (Option.map vals) := by
  have step (l r : Slice Std.Usize) : ∃ x : Option (Slice Std.Usize),
      (if l.length = r.length then do
          let (merged, shape) ← broadcast_shape_into l r
          ok (if merged then some shape else none)
        else (ok none : Result (Option (Slice Std.Usize)))) = ok x ∧
      broadcastShape (vals l) (vals r) = x.map vals := by
    obtain ⟨merged, shape, hk, hm⟩ := broadcastShape_final l r
    by_cases hlen : l.length = r.length
    · refine ⟨if merged then some shape else none, by simp [hlen, hk], ?_⟩
      rw [hm]; cases merged <;> rfl
    · refine ⟨none, by simp [hlen], ?_⟩
      rw [hm]
      cases merged
      · rfl
      · simp only [↓reduceIte] at hm
        exact absurd (by simpa using broadcastShape_length hm) hlen
  obtain ⟨x, hx, hxm⟩ := step a b
  cases third with
  | none => exact ⟨.ok x, by simp only []; rw [hx, bind_ok], by simp [fixedShape, hxm]; rfl⟩
  | some d =>
    cases x with
    | none =>
      exact ⟨.error .preconditionFailed, by simp only []; rw [hx, bind_ok],
        by simp [fixedShape, hxm]; rfl⟩
    | some sh =>
      obtain ⟨y, hy, hym⟩ := step sh d
      exact ⟨.ok y, by simp only []; rw [hx, bind_ok]; dsimp only; rw [hy, bind_ok],
        by simp [fixedShape, hxm, hym]; rfl⟩

/-! ## Stride tables and counts -/

private lemma findSome_congr {γ δ : Type} {l : List γ} {f g : γ → Option δ}
    (h : ∀ x ∈ l, f x = g x) : l.findSome? f = l.findSome? g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.findSome?_cons, h x List.mem_cons_self,
      ih fun y hy => h y (List.mem_cons_of_mem _ hy)]

private lemma compat_take_prod_le {t shape : List ℕ} (h : BroadcastCompatible t shape)
    (hz : 0 ∉ shape) (i : ℕ) : (t.take i).prod ≤ shape.prod :=
  le_trans (Pointwise.compat_prod_le (List.forall₂_take i h)
    fun h' => hz (List.mem_of_mem_take h')) (prod_take_le_of_no_zero _ hz i)

/-- Every stride table of a broadcast plan with a nonzero count that fits: the extents and the
shape broadcast to the shape, whose product fits, so every prefix product of a table fits. -/
private lemma tables_fit (c : Rank α β) (hshape : c.shape?.isSome) (hz : c.shape.prod ≠ 0)
    (hfit : c.shape.prod ≤ Usize.max) (t : List ℕ) (ht : t ∈ c.extents ++ [c.shape]) (i : ℕ) :
    (t.take i).prod ≤ Usize.max := by
  have hz' : 0 ∉ c.shape := fun h => hz (List.prod_eq_zero h)
  have compat : BroadcastCompatible t c.shape := by
    rcases List.mem_append.mp ht with ht | ht
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
      exact shape_compatible c hshape x hx
    · rw [List.mem_singleton.mp ht]; exact compatible_refl _
  exact le_trans (compat_take_prod_le compat hz' i) hfit

/-- With every stride table fitting, `firstStrides` is the first table whose reservation
failed. -/
private lemma firstStrides_fault (c : Rank α β)
    (fault : ℕ → Option PencilSpec.Algorithm.Array.LayoutPreflight.Error)
    (hshape : c.shape?.isSome) (hz : c.shape.prod ≠ 0) (hfit : c.shape.prod ≤ Usize.max) :
    c.firstStrides Usize.max fault =
      match (List.range (c.inputs.length + 1)).findSome? fault with
      | some e => .error e
      | none => .ok () := by
  have hnone (t : List ℕ) (ht : t ∈ c.extents ++ [c.shape]) : stridesError Usize.max t = none := by
    unfold stridesError; exact ite_eq_left fun i _ => tables_fit c hshape hz hfit t ht i
  unfold Rank.firstStrides
  have hlen : c.inputs.length + 1 = (c.extents ++ [c.shape]).length := by simp [Rank.extents]
  have hfind : (c.extents ++ [c.shape]).zipIdx.findSome?
      (fun p => (fault p.2).or (stridesError Usize.max p.1)) =
      (List.range (c.inputs.length + 1)).findSome? fault := by
    rw [hlen, List.range_eq_range', ← List.zipIdx_map_snd 0, List.findSome?_map]
    apply findSome_congr
    intro p hp
    rw [hnone p.1 (List.fst_mem_of_mem_zipIdx hp), Option.or_none]
    rfl
  rw [hfind]
  cases List.findSome? fault (List.range (c.inputs.length + 1)) <;> rfl

/-- **`MapReduce.Rank.firstStrides`** for `prepare_map_reduce_many` (a nonzero extra count): the
stride tables are the inputs' extents in order, then the broadcast shape; `strides_for_dims`
allocates each table with its extents' length and fills it with `write_strides`. Every table
broadcasts to a shape whose product fits, so `write_strides` returns `extraStrides` on each, and
the first stride error is the first table whose reservation failed (`fault 0` also covers the
reservation of the table vector before table `0`). -/
theorem firstStrides_final (c : Rank α β)
    (fault : ℕ → Option PencilSpec.Algorithm.Array.LayoutPreflight.Error)
    (hshape : c.shape?.isSome) (hz : c.shape.prod ≠ 0) (hfit : c.shape.prod ≤ Usize.max)
    (tables : List (Slice Std.Usize)) (htables : tables.map vals = c.extents ++ [c.shape]) :
    (∀ t ∈ tables, ∀ out : Slice Std.Usize, t.length = out.length →
      ∃ s : Slice Std.Usize, write_strides t out = ok (.Ok (), s) ∧
        vals s = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals t)) ∧
    c.firstStrides Usize.max fault =
      match (List.range tables.length).findSome? fault with
      | some e => .error e
      | none => .ok () := by
  refine ⟨fun t ht out hlen => Arithmetic.write_strides_refines_spec t out hlen
    fun i _ => tables_fit c hshape hz hfit (vals t) (htables ▸ List.mem_map_of_mem ht) i, ?_⟩
  have hlen : tables.length = c.inputs.length + 1 := by
    rw [← List.length_map (f := vals), htables]; simp [Rank.extents]
  rw [hlen]
  exact firstStrides_fault c fault hshape hz hfit

/-- `plan_counts` on every input: `SizeOverflow` unless both `spatial * extra` and
`global_len * extra` fit, and then the global count. -/
theorem plan_counts_spec (extra spatial global_len : Std.Usize) :
    ∃ r, plan_counts extra spatial global_len = ok r ∧
      match r with
      | .Ok count => spatial.val * extra.val ≤ Usize.max ∧
          global_len.val * extra.val ≤ Usize.max ∧ count.val = global_len.val * extra.val
      | .Err e => e = .SizeOverflow ∧
          ¬ (spatial.val * extra.val ≤ Usize.max ∧ global_len.val * extra.val ≤ Usize.max) := by
  have h1 := Usize.checked_mul_bv_spec spatial extra
  have h2 := Usize.checked_mul_bv_spec global_len extra
  cases m1 : Usize.checked_mul spatial extra with
  | none =>
    rw [m1] at h1
    exact ⟨.Err .SizeOverflow, by simp [plan_counts, m1, lift], rfl, by omega⟩
  | some z1 =>
    rw [m1] at h1
    cases m2 : Usize.checked_mul global_len extra with
    | none =>
      rw [m2] at h2
      exact ⟨.Err .SizeOverflow, by simp [plan_counts, m1, m2, lift], rfl, by omega⟩
    | some z2 =>
      rw [m2] at h2
      exact ⟨.Ok z2, by simp [plan_counts, m1, m2, lift], h1.1, h2.1, h2.2.1⟩

/-- **`MapReduce.Rank.counts`** for `prepare_map_reduce_many`: `extra_count` (`checked_product`
of the broadcast shape; `CountOverflow` on overflow), then `plan_counts` of that count with the
first input's local and global spatial lengths. -/
theorem counts_final (c : Rank α β) (shape : Slice Std.Usize) (hshape : vals shape = c.shape)
    (spatial global_len : Std.Usize) (hsp : spatial.val = c.spatial)
    (hgl : global_len.val = c.globalLen) :
    ∃ r, checked_product shape = ok r ∧
      match r with
      | .Ok extra => extra.val = c.shape.prod ∧ ∃ q, plan_counts extra spatial global_len = ok q ∧
          c.counts Usize.max = match q with
            | .Ok _ => .ok ()
            | .Err _ => .error .countOverflow
      | .Err _ => c.counts Usize.max = .error .countOverflow := by
  obtain ⟨r, hr, h⟩ := Arithmetic.checked_product_refines_spec shape
  refine ⟨r, hr, ?_⟩
  rw [hshape] at h
  rcases r with extra | e
  · obtain ⟨hfit, hextra⟩ := h
    refine ⟨hextra, ?_⟩
    obtain ⟨q, hq, hqs⟩ := plan_counts_spec extra spatial global_len
    refine ⟨q, hq, ?_⟩
    unfold Rank.counts
    rcases q with count | e
    · obtain ⟨h1, h2, -⟩ := hqs
      rw [hextra, hsp, hgl] at *
      exact ite_eq_left ⟨hfit, h1, h2⟩
    · obtain ⟨-, hn⟩ := hqs
      rw [hextra, hsp, hgl] at hn
      exact ite_eq_right fun h => hn ⟨h.2.1, h.2.2⟩
  · obtain ⟨hover, -⟩ := h
    unfold Rank.counts
    exact ite_eq_right fun h => by omega

/-! ## Alignment -/

private lemma all_aligned_spec {A : Type} (inst : InputAlignment A) (inputs : A)
    (count : Std.Usize) (answer : ℕ → Bool)
    (hcall : ∀ i : Std.Usize, i.val < count.val → inst.aligned inputs i = ok (answer i.val)) :
    all_aligned inst inputs count = ok (decide (∀ i < count.val, answer i = true)) := by
  have hcmax := usize_val_le_max count
  apply eq_ok_of_spec
  wp_usize_loop all_aligned all_aligned_loop body all_aligned_loop.body
    measure (fun i : Std.Usize => count.val - i.val)
    inv (fun i => i.val ≤ count.val ∧ ∀ k < i.val, answer k = true)
    as i ⟨hi, hpre⟩ if hlt | hge
  · rw [hcall i hlt, bind_ok]
    cases hc : answer i.val
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      symm
      simp only [decide_eq_false_iff_not, not_forall]
      exact ⟨i.val, hlt, by simp [hc]⟩
    · simp only [↓reduceIte]
      wp_add_one i as i1 hi1
      apply (WP.spec_ok _).2
      refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 (show k < i.val + 1 by omega) with hk' | hk'
      · exact hpre k hk'
      · subst hk'; exact hc
  · simp only [WP.spec_ok]
    symm
    simp only [decide_eq_true_iff]
    exact fun k hk => hpre k (by omega)
  · exact ⟨by simp, fun k hk => by simp at hk⟩

/-- **`MapReduce.Rank.aligned`** for `prepare_map_reduce_many`: the wrapper's `InputAlignment`
instance answers input `i` with `same_layout(inputs[i], inputs[0]) && is_congruent(c, inputs[i]'s
communicator)` (`callback` glue). `same_layout` holds when the topology object is shared and the
global shape, decomposition and permutation are equal; `shared i` is the shared topology with a
congruent communicator, the `related` flag of the model holds when every input has it, and a
shared topology has the first input's process grid. -/
theorem aligned_final {A : Type} (inst : InputAlignment A) (inputs : A) (c : Rank α β)
    (hne : c.inputs ≠ []) (count : Std.Usize) (hcount : count.val = c.inputs.length)
    (answer : ℕ → Bool)
    (hcall : ∀ i : Std.Usize, i.val < count.val → inst.aligned inputs i = ok (answer i.val))
    (shared : ℕ → Prop)
    (hanswer : ∀ i (hi : i < c.inputs.length), answer i = true ↔ shared i ∧
      c.inputs[i].call.shape = (c.inputs.head hne).call.shape ∧
      c.inputs[i].call.decomp = (c.inputs.head hne).call.decomp ∧
      c.inputs[i].call.perm = (c.inputs.head hne).call.perm)
    (hrelated : c.related = true ↔ ∀ i < c.inputs.length, shared i)
    (hgrid : ∀ i (hi : i < c.inputs.length), shared i →
      c.inputs[i].call.grid = (c.inputs.head hne).call.grid) :
    all_aligned inst inputs count = ok c.aligned := by
  rw [all_aligned_spec inst inputs count answer hcall]
  congr 1
  rw [Bool.eq_iff_iff, decide_eq_true_iff, hcount]
  have hhead : c.inputs.head? = some (c.inputs.head hne) := List.head?_eq_some_head hne
  simp only [Rank.aligned, hhead, Option.all_some, Bool.and_eq_true, List.all_eq_true,
    beq_iff_eq, hrelated]
  constructor
  · intro h
    refine ⟨fun i hi => ((hanswer i hi).1 (h i hi)).1, fun x hx => ?_⟩
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
    obtain ⟨hs, h1, h2, h3⟩ := (hanswer i hi).1 (h i hi)
    exact ⟨⟨⟨h1, h2⟩, h3⟩, hgrid i hi hs⟩
  · rintro ⟨hs, h⟩ i hi
    obtain ⟨⟨⟨h1, h2⟩, h3⟩, -⟩ := h _ (List.getElem_mem hi)
    exact (hanswer i hi).2 ⟨hs i hi, h1, h2, h3⟩


/-! ## `block_bases` -/

/-- The term input `q` gets from output axis `a` of block `out`: nothing on a singleton axis of
the input, else the block's coordinate on that axis times the input's stride. -/
def baseTerm (out : ℕ) (od os D S : List ℕ) (a : ℕ) : ℕ :=
  if D.getD a 0 = 1 then 0 else out / os.getD a 0 % od.getD a 0 * S.getD a 0

/-- An input's broadcast linear index: its terms over the output axes. -/
def baseLinear (out : ℕ) (od os D S : List ℕ) : ℕ :=
  ∑ a ∈ Finset.range od.length, baseTerm out od os D S a

private lemma bb_zero_spec (m : Slice Std.Usize) :
    zero_prefix m (Slice.len m) ⦃ m' => m'.length = m.length ∧
      ∀ q < m.length, (vals m')[q]! = 0 ⦄ := by
  wp_usize_loop zero_prefix zero_prefix_loop body zero_prefix_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => m.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = m.length ∧ st.2.val ≤ m.length ∧
      ∀ q < st.2.val, (vals st.1)[q]! = 0)
    as ⟨m1, j⟩ ⟨hl, hj, hv⟩ if hlt | hge
  · have hjm : j.val < m.length := by simpa using hlt
    wp_upd m1 j 0#usize as m2 rfl
    have := slice_len_le_max m
    wp_add_one j as j1 hj1
    wp_ok
    refine ⟨⟨by simp [hl], by omega, fun q hq => ?_⟩, by omega⟩
    rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length, hl]; exact hjm)]
    split_ifs with h
    · rfl
    · exact hv q (by omega)
  · have : m.length ≤ j.val := by simpa using hge
    wp_ok ⟨hl, fun q hq => hv q (by omega)⟩
  · exact ⟨rfl, by simp, fun q hq => by simp at hq⟩

/-- One output axis: input `q` gets `term q`, its coordinate term on that axis times `spatial`. -/
private lemma bb_axis_spec {I : Type} (inst : BroadcastInputs I) (inputs : I)
    (index axis spatial : Std.Usize) (bases : Slice Std.Usize) (D S : ℕ → Slice Std.Usize)
    (hdims : ∀ i : Std.Usize, i.val < bases.length → inst.dims inputs i = ok (D i.val))
    (hstrides : ∀ i : Std.Usize, i.val < bases.length → inst.strides inputs i = ok (S i.val))
    (hax : ∀ q < bases.length, axis.val < (D q).length ∧ axis.val < (S q).length)
    (term : ℕ → ℕ)
    (hterm : ∀ q < bases.length, term q = if (vals (D q)).getD axis.val 0 = 1 then 0
      else index.val * (vals (S q)).getD axis.val 0 * spatial.val)
    (hmul : ∀ q < bases.length, (vals (D q)).getD axis.val 0 ≠ 1 →
      index.val * (vals (S q)).getD axis.val 0 ≤ Usize.max)
    (hfit : ∀ q < bases.length, (vals bases)[q]! + term q ≤ Usize.max) :
    add_axis_terms inst index axis spatial inputs bases ⦃ b' => b'.length = bases.length ∧
      ∀ q < bases.length, (vals b')[q]! = (vals bases)[q]! + term q ⦄ := by
  wp_slice_loop' add_axis_terms add_axis_terms_loop body add_axis_terms_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => bases.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = bases.length ∧
      st.2.val ≤ bases.length ∧ ∀ q < bases.length,
        (vals st.1)[q]! = (vals bases)[q]! + if q < st.2.val then term q else 0)
    as ⟨b, j⟩ ⟨hl, hj, hv⟩ if hlt' | hge
  · have hjb : j.val < bases.length := by omega
    obtain ⟨hda, hsa⟩ := hax j.val hjb
    rw [hdims j hjb, bind_ok]
    wp_idx (D j.val) axis as x rfl
    have hbj : (vals b)[j.val]! = (vals bases)[j.val]! := by
      rw [hv j.val hjb, ite_eq_right (Nat.lt_irrefl _), Nat.add_zero]
    by_cases hx1 : (D j.val).val[axis.val] = 1#usize
    · have hx1' : ((D j.val).val[axis.val]'hda).val = 1 := by rw [hx1]; rfl
      simp only [hx1, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, bind_ok]
      have ht : term j.val = 0 := by
        rw [hterm j.val hjb, vals_getD _ _ hda, ite_eq_left hx1']
      have := slice_len_le_max bases
      wp_add_one j as j1 hj1
      wp_ok
      refine ⟨⟨hl, by omega, fun q hq => ?_⟩, by omega⟩
      rw [hv q hq, hj1]
      rcases Nat.lt_or_ge q j.val with h | h
      · rw [ite_eq_left h, ite_eq_left (by omega)]
      · rcases Nat.eq_or_lt_of_le h with h | h
        · subst h; rw [ite_eq_right (Nat.lt_irrefl _), ite_eq_left (by omega), ht]
        · rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    · have hx1' : ((D j.val).val[axis.val]'hda).val ≠ 1 := fun h => hx1 (by
        rw [usize_eq_iff]; exact h)
      have hne : ((D j.val).val[axis.val] != 1#usize) = true := by simpa using hx1
      simp only [hne, ↓reduceIte, Std.bind_assoc, hstrides j hjb, bind_ok]
      wp_idx (S j.val) axis as y rfl
      have ht : term j.val = index.val * ((S j.val).val[axis.val]'hsa).val * spatial.val := by
        rw [hterm j.val hjb, vals_getD _ _ hda, ite_eq_right hx1', vals_getD _ _ hsa]
      have hf := hfit j.val hjb
      have hm := hmul j.val hjb (by rw [vals_getD _ _ hda]; exact hx1')
      rw [vals_getD _ _ hsa] at hm
      wp_bind (Usize.mul_spec (x := index) (y := (S j.val).val[axis.val]) hm) => z0 hz0
      wp_bind (Usize.mul_spec (x := z0) (y := spatial) (by rw [hz0, ← ht]; omega)) => z hz
      wp_idx b j as w rfl
      have hw : (b.val[j.val]'(by omega)).val = (vals bases)[j.val]! := by
        rw [← hbj, vals_get b j.val (by omega)]
      wp_bind (Usize.add_spec (x := b.val[j.val]) (y := z) (by rw [hw, hz, hz0, ← ht]; exact hf))
        => t ht'
      wp_upd b j t as b2 rfl
      have := slice_len_le_max bases
      wp_add_one j as j1 hj1
      wp_ok
      refine ⟨⟨by simp [hl], by omega, fun q hq => ?_⟩, by omega⟩
      rw [vals_set, getElem!_set_eq _ _ _ _ (by rw [vals_length, hl]; exact hjb), hj1]
      by_cases h : j.val = q
      · subst h
        rw [ite_eq_left rfl, ite_eq_left (by omega), ht', hw, hz, hz0, ← ht]
      · rw [ite_eq_right h, hv q hq]
        rcases Nat.lt_or_ge q j.val with h' | h'
        · rw [ite_eq_left h', ite_eq_left (by omega)]
        · rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  · wp_ok ⟨hl, fun q hq => by rw [hv q hq, ite_eq_left (by omega)]⟩
  · exact ⟨rfl, by simp, fun q hq => by simp⟩

/-- `block_bases` on a plan whose output strides are the column-major strides (`extraStrides`) of
positive output extents, with block `out` in range, whose inputs (`dims`/`strides` callbacks
answering input `q` with `D q`/`S q`) have the output rank, and whose linear indices and bases fit:
input `q`'s base is `baseLinear * spatial`. The loop visits the axes from the last; before axis
`k` the rest of `out` is `out` modulo the stride of axis `k + 1`, so one division by axis `k`'s
stride gives the axis's coordinate and the next rest. -/
theorem block_bases_spec {I : Type} (inst : BroadcastInputs I) (inputs : I)
    (out spatial : Std.Usize) (output_dims output_strides bases : Slice Std.Usize)
    (D S : ℕ → Slice Std.Usize)
    (hdims : ∀ i : Std.Usize, i.val < bases.length → inst.dims inputs i = ok (D i.val))
    (hstrides : ∀ i : Std.Usize, i.val < bases.length → inst.strides inputs i = ok (S i.val))
    (hos : vals output_strides =
      PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals output_dims))
    (hz : 0 ∉ vals output_dims) (hout : out.val < (vals output_dims).prod)
    (hrank : ∀ q < bases.length, output_dims.length ≤ (D q).length ∧
      output_dims.length ≤ (S q).length)
    (hfit : ∀ q < bases.length, baseLinear out.val (vals output_dims) (vals output_strides)
      (vals (D q)) (vals (S q)) ≤ Usize.max ∧
      baseLinear out.val (vals output_dims) (vals output_strides) (vals (D q)) (vals (S q)) *
        spatial.val ≤ Usize.max) :
    ∃ bases' : Slice Std.Usize,
      block_bases inst out spatial output_dims output_strides inputs bases = ok bases' ∧
      bases'.length = bases.length ∧ ∀ q < bases.length, (vals bases')[q]! =
        baseLinear out.val (vals output_dims) (vals output_strides) (vals (D q)) (vals (S q)) *
          spatial.val := by
  let r := output_dims.length
  let T := fun q a => baseTerm out.val (vals output_dims) (vals output_strides) (vals (D q))
    (vals (S q)) a
  let L := fun q k => ∑ a ∈ Finset.Ico k r, T q a
  let P := fun k => ((vals output_dims).take k).prod
  have hL0 (q : ℕ) : L q 0 = baseLinear out.val (vals output_dims) (vals output_strides)
      (vals (D q)) (vals (S q)) := by
    simp only [L, T, baseLinear, vals_length, Finset.range_eq_Ico, r]
  have hLle (q : ℕ) (k : ℕ) : L q k ≤ L q 0 :=
    Finset.sum_le_sum_of_subset (Finset.Ico_subset_Ico_left (Nat.zero_le k))
  have hLstep (q : ℕ) (k : ℕ) (hk : k < r) : L q k = T q k + L q (k + 1) :=
    Finset.sum_eq_sum_Ico_succ_bot hk _
  have hlen : output_strides.length = r := by
    rw [← vals_length, hos, PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides_length,
      vals_length]
  have hPpos (k : ℕ) : 0 < P k :=
    List.prod_pos fun x hx => Nat.pos_of_ne_zero fun h => hz (h ▸ List.mem_of_mem_take hx)
  have hPsucc (k : ℕ) (hk : k < r) :
      P (k + 1) = P k * (output_dims.val[k]'hk).val := by
    simp only [P, List.prod_take_succ (vals output_dims) k (by simpa using hk), vals_getElem]
  have hstride (k : ℕ) (hk : k < r) :
      (output_strides.val[k]'(show k < output_strides.length by omega)).val = P k := by
    rw [← vals_get _ _ (show k < output_strides.length by omega), hos, getElem!_pos _ _ (by simpa using hk),
      PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides_get _ _ (by simpa using hk)]
  have hT (q : ℕ) (k : ℕ) (hk : k < r) : T q k = if (vals (D q)).getD k 0 = 1 then 0
      else out.val / P k % (output_dims.val[k]'hk).val * (vals (S q)).getD k 0 := by
    simp only [T, baseTerm, vals_getD _ _ hk, vals_getD _ _ (show k < output_strides.length by omega),
      hstride k hk]
  have hloop (b0 : Slice Std.Usize) (hb0 : b0.length = bases.length)
      (hz0 : ∀ q < bases.length, (vals b0)[q]! = 0) :
      block_bases_loop inst spatial output_strides inputs b0 out (Slice.len output_dims) ⦃ b' =>
        b'.length = bases.length ∧ ∀ q < bases.length, (vals b')[q]! = L q 0 * spatial.val ⦄ := by
    wp_loop block_bases_loop
      measure (fun st : Slice Std.Usize × Std.Usize × Std.Usize => st.2.2.val)
      inv (fun st : Slice Std.Usize × Std.Usize × Std.Usize => st.1.length = bases.length ∧
        st.2.2.val ≤ r ∧ st.2.1.val = out.val % P st.2.2.val ∧
        ∀ q < bases.length, (vals st.1)[q]! = L q st.2.2.val * spatial.val)
    · rintro ⟨b, rest, k⟩ ⟨hl, hk, hrest, hv⟩
      dsimp only at hl hk hrest hv ⊢
      unfold block_bases_loop.body
      by_cases hpos : k > 0#usize
      · have hpos' : 0 < k.val := by simpa using hpos
        simp only [hpos, ↓reduceIte]
        wp_bind (Usize.sub_spec (x := k) (y := 1#usize) (by simp; omega)) => k1 hk1
        have hk1' : k1.val = k.val - 1 := by simpa using hk1.1
        have hkr : k1.val < r := by omega
        have hko : k1.val < output_strides.length := by omega
        wp_idx output_strides k1 as o rfl
        have hP := hPpos k1.val
        wp_bind (Usize.div_spec rest (y := output_strides.val[k1.val]) (by
          rw [hstride k1.val hkr]; omega)) => i hi
        have hPk : P k.val = P k1.val * (output_dims.val[k1.val]'hkr).val := by
          rw [show k.val = k1.val + 1 by omega]; exact hPsucc k1.val hkr
        have hiv : i.val = out.val / P k1.val % (output_dims.val[k1.val]'hkr).val := by
          rw [hi, hstride k1.val hkr, hrest, hPk, Nat.mod_mul_right_div_self]
        have hsplit (q : ℕ) : L q k1.val = T q k1.val + L q k.val := by
          rw [hLstep q k1.val hkr, show k1.val + 1 = k.val by omega]
        wp_bind (bb_axis_spec inst inputs i k1 spatial b D S (hl ▸ hdims) (hl ▸ hstrides)
          (fun q hq => ⟨by have := (hrank q (hl ▸ hq)).1; omega,
            by have := (hrank q (hl ▸ hq)).2; omega⟩)
          (fun q => T q k1.val * spatial.val)
          (fun q hq => by rw [hT q k1.val hkr, hiv]; split_ifs <;> simp [Nat.mul_assoc])
          (fun q hq hne => by
            have h1 := (hfit q (hl ▸ hq)).1
            rw [← hL0] at h1
            have h2 : T q k1.val ≤ L q 0 := by
              have := hLle q k1.val; rw [hsplit q] at this; omega
            rw [hT q k1.val hkr, ite_eq_right hne, ← hiv] at h2
            omega)
          (fun q hq => by
            rw [hv q (hl ▸ hq), ← Nat.add_mul, Nat.add_comm, ← hsplit q]
            have h1 := (hfit q (hl ▸ hq)).2
            rw [← hL0] at h1
            exact le_trans (Nat.mul_le_mul_right _ (hLle q k1.val)) h1)) => b2 ⟨hl2, hv2⟩
        wp_bind (Usize.rem_spec rest (y := output_strides.val[k1.val]) (by
          rw [hstride k1.val hkr]; omega)) => rest1 hrest1
        wp_ok
        refine ⟨⟨by rw [hl2, hl], by omega, ?_, fun q hq => ?_⟩, by omega⟩
        · rw [hrest1, hstride k1.val hkr, hrest, hPk]
          exact Nat.mod_mod_of_dvd _ (Dvd.intro _ rfl)
        · rw [hv2 q (hl ▸ hq), hv q hq, hsplit q, Nat.add_mul, Nat.add_comm]
      · have hk0 : k.val = 0 := by
          have : ¬ 0 < k.val := fun h => hpos (by simpa using h)
          omega
        simp only [hpos, ↓reduceIte]
        wp_ok ⟨hl, fun q hq => by rw [hv q hq, hk0]⟩
    · have hr : (Slice.len output_dims).val = r := by simp [r]
      dsimp only
      refine ⟨hb0, by omega, ?_, fun q hq => by rw [hz0 q hq, hr]; simp [L]⟩
      have : P (Slice.len output_dims).val = (vals output_dims).prod := by
        simp only [P, Slice.len_val, ← vals_length, List.take_length]
      rw [this, Nat.mod_eq_of_lt hout]
  apply wp_spec_to_exists
  unfold block_bases
  dsimp only
  wp_bind (bb_zero_spec bases) as b1 ⟨hl1, hz1⟩
  apply WP.spec_mono (hloop b1 hl1 hz1)
  rintro b2 ⟨hl2, hv2⟩
  exact ⟨hl2, fun q hq => by rw [hv2 q hq, hL0]⟩

/-- On a broadcast plan an input's `baseLinear` is its `inputSlot`. -/
lemma baseLinear_inputSlot (out : ℕ) {D od : List ℕ} (h : BroadcastCompatible D od) :
    baseLinear out od (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides od) D
      (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides D) = inputSlot D od out := by
  rw [inputSlot, dite_eq_left h.length_eq]
  unfold baseLinear PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastSlot
    PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust
  rw [← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro a _
  have ha : a.val < D.length := by rw [h.length_eq]; exact a.isLt
  rw [baseTerm, List.getD_eq_getElem _ _ ha,
    List.getD_eq_getElem _ _ (by simp), List.getD_eq_getElem _ _ a.isLt,
    List.getD_eq_getElem _ _ (by simpa using ha)]
  split_ifs <;> simp

/-- **`MapReduce.inputSlot`** for the block bases of `for_each_many` (`map_reduce_many`): on the
plan of `prepare_map_reduce_many` (inputs broadcast to the shape, `strides_for_dims` tables, a
block in range) `block_bases` writes input `q`'s slot of the block times the local spatial length,
when the wrapper's `BroadcastInputs` instance answers input `q` with its extents `D q` and stride
table `S q` (`callback` glue). -/
theorem inputSlot_final {I : Type} (inst : BroadcastInputs I) (inputs : I)
    (out spatial : Std.Usize) (shape output_strides bases : Slice Std.Usize)
    (D S : ℕ → Slice Std.Usize)
    (hdims : ∀ i : Std.Usize, i.val < bases.length → inst.dims inputs i = ok (D i.val))
    (hstrides : ∀ i : Std.Usize, i.val < bases.length → inst.strides inputs i = ok (S i.val))
    (hcompat : ∀ q < bases.length, BroadcastCompatible (vals (D q)) (vals shape))
    (hs : ∀ q < bases.length,
      vals (S q) = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals (D q)))
    (hos : vals output_strides =
      PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals shape))
    (hout : out.val < (vals shape).prod) (hshapefit : (vals shape).prod ≤ Usize.max)
    (hfit : ∀ q < bases.length, (vals (D q)).prod * spatial.val ≤ Usize.max) :
    ∃ bases' : Slice Std.Usize,
      block_bases inst out spatial shape output_strides inputs bases = ok bases' ∧
      bases'.length = bases.length ∧ ∀ q < bases.length,
        (vals bases')[q]! = inputSlot (vals (D q)) (vals shape) out.val * spatial.val := by
  have hz : 0 ∉ vals shape := fun h => by rw [List.prod_eq_zero h] at hout; omega
  have hlin (q : ℕ) (hq : q < bases.length) :
      baseLinear out.val (vals shape) (vals output_strides) (vals (D q)) (vals (S q)) =
        inputSlot (vals (D q)) (vals shape) out.val := by
    rw [hos, hs q hq]; exact baseLinear_inputSlot out.val (hcompat q hq)
  obtain ⟨b, hb, hl, hv⟩ := block_bases_spec inst inputs out spatial shape output_strides bases D S
    hdims hstrides hos hz hout
    (fun q hq => by
      have h1 := (hcompat q hq).length_eq
      have h2 := hs q hq
      rw [vals_length, vals_length] at h1
      refine ⟨by omega, ?_⟩
      have : (vals (S q)).length = (vals (D q)).length := by rw [h2]; simp
      rw [vals_length, vals_length] at this
      omega)
    (fun q hq => by
      rw [hlin q hq]
      have hlt := (PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust_eq_colMajorOffset
        (hcompat q hq) hout).2
      have hslot : inputSlot (vals (D q)) (vals shape) out.val <
          (vals (D q)).prod := by
        rw [inputSlot, dite_eq_left (hcompat q hq).length_eq]; exact hlt
      have hle := Pointwise.compat_prod_le (hcompat q hq) hz
      exact ⟨by omega, le_trans (Nat.mul_le_mul_right _ hslot.le) (hfit q hq)⟩)
  exact ⟨b, hb, hl, fun q hq => by rw [hv q hq, hlin q hq]⟩

/-! ## The visit loop -/

/-- **`MapReduce.visits`** for `for_each_many` (`map_reduce_many`): on the plan of
`prepare_map_reduce_many` (inputs broadcast to the shape, `strides_for_dims` tables when the extra
count is nonzero, extra count `checked_product` of the shape), `block_bases` writes every input's
base of each block, `inputSlot * spatial`; the callback (`callback` glue: called once per visit
with references to these elements) sees blocks in order and the local spatial slots inside each
block, with one element per input in input order. A rank without local points returns before the
loop. -/
theorem visits_final {I : Type} (inst : BroadcastInputs I) (inputs : I) (c : Rank α β)
    (spatial : Std.Usize) (hsp : spatial.val = c.spatial)
    (shape output_strides bases : Slice Std.Usize) (hshape : c.shape? = some (vals shape))
    (hshapefit : (vals shape).prod ≤ Usize.max) (hbases : bases.length = c.inputs.length)
    (D S : ℕ → Slice Std.Usize)
    (hdims : ∀ i : Std.Usize, i.val < bases.length → inst.dims inputs i = ok (D i.val))
    (hstrides : (vals shape).prod ≠ 0 →
      ∀ i : Std.Usize, i.val < bases.length → inst.strides inputs i = ok (S i.val))
    (hd : ∀ q (hq : q < c.inputs.length), vals (D q) = (c.inputs[q]'hq).call.extra)
    (hos : (vals shape).prod ≠ 0 →
      vals output_strides = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals shape))
    (hs : (vals shape).prod ≠ 0 → ∀ q < c.inputs.length,
      vals (S q) = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals (D q)))
    (hfit : ∀ q (hq : q < c.inputs.length), (c.inputs[q]'hq).call.extra.prod * c.spatial ≤
      Usize.max) :
    (∀ n : Std.Usize, n.val < (vals shape).prod → ∃ bases' : Slice Std.Usize,
      block_bases inst n spatial shape output_strides inputs bases = ok bases' ∧
      ∀ q (hq : q < c.inputs.length), (vals bases')[q]! =
        inputSlot (c.inputs[q]'hq).call.extra (vals shape) n.val * c.spatial) ∧
    visits c = (List.range (vals shape).prod).flatMap fun n => (List.range c.spatial).map fun j =>
      List.ofFn fun i : Fin c.inputs.length =>
        c.inputs[i].src (inputSlot c.inputs[i].call.extra (vals shape) n * c.spatial + j) := by
  have hc : c.shape = vals shape := by simp [Rank.shape, hshape]
  have compat (q : ℕ) (hq : q < c.inputs.length) :
      BroadcastCompatible (c.inputs[q]'hq).call.extra (vals shape) :=
    hc ▸ shape_compatible c (by simp [hshape]) _ (List.getElem_mem hq)
  refine ⟨fun n hn => ?_, ?_⟩
  · have h0 : (vals shape).prod ≠ 0 := by omega
    obtain ⟨b, hb, -, hv⟩ := inputSlot_final inst inputs n spatial shape output_strides bases D S
      hdims (hstrides h0) (fun q hq => hd q (hbases ▸ hq) ▸ compat q (hbases ▸ hq))
      (fun q hq => hs h0 q (hbases ▸ hq)) (hos h0) hn hshapefit
      (fun q hq => by rw [hd q (hbases ▸ hq), hsp]; exact hfit q (hbases ▸ hq))
    exact ⟨b, hb, fun q hq => by rw [hv q (hbases ▸ hq), hd q hq, hsp]⟩
  · unfold visits
    rw [hc]
    congr 1
    funext n
    congr 1
    funext j
    exact (List.ofFn_getElem_eq_map c.inputs fun i =>
      i.src (inputSlot i.call.extra (vals shape) n * c.spatial + j)).symm

/-! ## The local preparation of `map_reduce_many` -/

/-- Support for `MapReduce.manyLocal` (the local preparation of `prepare_map_reduce_many`,
`map_reduce_many`), in Rust's order: an empty slice is `CollectivePreconditionFailed`; then the
`lengths` reservation, the descriptor length (`Rank.expected`, taken from the model here: its
`descriptor_len` producer is a pending 7f row, so this is not the row's final), the combined
descriptor and the shape reservation (each a fault input), the shape loop of
`broadcast_shape_into` (`shape?_final`), `extra_count` (`checked_product`; `CountOverflow`), the
stride tables when the count is nonzero (`firstStrides_final`: every `write_strides` succeeds, so
the first failed table reservation decides), then `plan_counts` (`CountOverflow`), and the
descriptor length on success. -/
theorem manyLocal_stages {k : ℕ} (bits : β → List ℕ) (ranks : Fin k → Rank α β)
    (m : Resources k) (s : Fin k) (hmax : m.usizeMax = Usize.max) :
    ((ranks s).inputs = [] → manyLocal bits ranks m s = .error .preconditionFailed) ∧
    ∀ (first : Slice Std.Usize) (rest : List (Slice Std.Usize)),
      (ranks s).extents = vals first :: rest.map vals →
    ∀ (spatial global_len : Std.Usize), spatial.val = (ranks s).spatial →
      global_len.val = (ranks s).globalLen →
    ∀ shape : Option (Slice Std.Usize),
      rest.foldlM (fun acc dims => match acc with
        | none => (ok none : Result (Option (Slice Std.Usize)))
        | some shape => do
          let (merged, shape') ← broadcast_shape_into shape dims
          ok (if merged then some shape' else none)) (some first) = ok shape →
    ∀ extra : Slice Std.Usize → core.result.Result Std.Usize LayoutKernelError,
      (∀ sh, checked_product sh = ok (extra sh)) →
    ∀ count : Std.Usize → core.result.Result Std.Usize LayoutKernelError,
      (∀ e, plan_counts e spatial global_len = ok (count e)) →
    manyLocal bits ranks m s =
      unlessFault (m.lengths s) (match (ranks s).expected bits m.usizeMax with
        | none => .error .countOverflow
        | some expected => unlessFault (m.descriptor s) <| unlessFault (m.shape s) <|
          match shape with
          | none => .error .preconditionFailed
          | some sh => match extra sh with
            | .Err _ => .error .countOverflow
            | .Ok e =>
              ((if e.val = 0 then .ok () else
                  match (List.range ((ranks s).inputs.length + 1)).findSome? (m.strides s) with
                  | some err => .error err
                  | none => .ok ()) : Except PencilSpec.Algorithm.Array.LayoutPreflight.Error Unit).bind
                fun _ => match count e with
                  | .Ok _ => .ok expected
                  | .Err _ => .error .countOverflow) := by
  refine ⟨fun h => by simp [manyLocal, h], ?_⟩
  intro first rest hext spatial global_len hsp hgl shape hshape extra hextra count hcount
  have hne : (ranks s).inputs ≠ [] := by
    intro h; simp [Rank.extents, h] at hext
  obtain ⟨r, hr, hsh⟩ := shape_loop rest (some first)
  obtain rfl := Result.ok_injective (hr.symm.trans hshape)
  have hshape? : (ranks s).shape? = r.map vals := by
    rw [Rank.shape?, hext, hsh]; rfl
  unfold manyLocal
  simp only [hne, ↓reduceIte, hshape?]
  cases (ranks s).expected bits m.usizeMax with
  | none => rfl
  | some expected =>
    cases r with
    | none => rfl
    | some sh =>
      simp only [Option.map_some]
      obtain ⟨x, hx, hspec⟩ := Arithmetic.checked_product_refines_spec sh
      rw [hextra sh] at hx
      obtain rfl := Result.ok_injective hx
      have hcs : (ranks s).shape = vals sh := by simp [Rank.shape, hshape?]
      rcases hxe : extra sh with e | err
      · rw [hxe] at hspec
        obtain ⟨hfit, he⟩ := hspec
        have hstr : ((if (vals sh).prod = 0 then .ok () else
            (ranks s).firstStrides Usize.max (m.strides s)) :
              Except PencilSpec.Algorithm.Array.LayoutPreflight.Error Unit) =
            if e.val = 0 then .ok () else
              match (List.range ((ranks s).inputs.length + 1)).findSome? (m.strides s) with
              | some err => .error err
              | none => .ok () := by
          rw [he]
          by_cases h0 : (vals sh).prod = 0
          · rw [ite_eq_left h0, ite_eq_left h0]
          · rw [ite_eq_right h0, ite_eq_right h0,
              firstStrides_fault (ranks s) (m.strides s) (by simp [hshape?]) (by rw [hcs]; exact h0)
                (by rw [hcs]; exact hfit)]
        have hcnt : Except.map (fun _ => expected) ((ranks s).counts Usize.max) =
            match count e with
            | .Ok _ => .ok expected
            | .Err _ => .error .countOverflow := by
          obtain ⟨q, hq, hqs⟩ := plan_counts_spec e spatial global_len
          rw [hcount e] at hq
          obtain rfl := Result.ok_injective hq
          unfold Rank.counts
          rw [hcs]
          rcases hce : count e with g | err
          · rw [hce] at hqs
            obtain ⟨h1, h2, -⟩ := hqs
            rw [he, hsp] at h1
            rw [he, hgl] at h2
            rw [ite_eq_left ⟨hfit, h1, h2⟩]; rfl
          · rw [hce] at hqs
            obtain ⟨-, hn⟩ := hqs
            rw [he, hsp, hgl] at hn
            rw [ite_eq_right fun h => hn ⟨h.2.1, h.2.2⟩]; rfl
        rw [hmax, ite_eq_right (not_not.mpr hfit), hstr]
        simp only [hcnt]
      · rw [hxe] at hspec
        obtain ⟨hover, -⟩ := hspec
        rw [hmax, ite_eq_left (not_le.mpr hover)]

end PencilSpec.Impl.Array.Layout.MapReduce
