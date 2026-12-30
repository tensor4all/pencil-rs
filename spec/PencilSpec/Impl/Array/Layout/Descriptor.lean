import Aeneas
import PencilSpec.Algorithm.Array.MapReduce
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.MapReduce

/-!
# Collective layout descriptors

`build_descriptor` (`collectives.rs`) allocates `descriptor_len` zeroed halves and passes the view's
shape, decomposition, permutation, extra shape and process grid, the operation and root words, the
element and result sizes and alignments and the three type names to the extracted
`fill_layout_descriptor`, which writes each word as its two `u32` halves (`word_halves`).
-/

namespace PencilSpec.Impl.Array.Layout.Descriptor

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array

/-- The values of a `u32` slice. -/
abbrev hvals (s : Slice Std.U32) : List ℕ := s.val.map (·.val)

/-- The values of a byte slice. -/
abbrev bvals (s : Slice Std.U8) : List ℕ := s.val.map (·.val)

private lemma hvals_length (s : Slice Std.U32) : (hvals s).length = s.length := by
  simp [Slice.length]

private lemma hvals_set (s : Slice Std.U32) (j : Std.Usize) (x : Std.U32) :
    hvals (s.set j x) = (hvals s).set j.val x.val := slice_map_set s (·.val) j x

lemma halves_append (a b : List ℕ) : halves (a ++ b) = halves a ++ halves b := by
  simp [halves]

lemma halves_singleton (w : ℕ) : halves [w] = [w % 2 ^ 32, w / 2 ^ 32] := by
  simp [halves]

/-- **`LayoutPreflight.halves`** for `word_halves` on every word: the low half, then the high
half. -/
theorem word_halves_final (v : Std.U64) :
    ∃ a : Std.Array Std.U32 2#usize, word_halves v = ok a ∧ a.val.map (·.val) = halves [v.val] := by
  obtain ⟨z, hz, hzv, -⟩ := wp_spec_to_exists
    (UScalar.ShiftRight_IScalar_spec v (32#i32) (by simp) (by simp))
  refine ⟨Array.make 2#usize [UScalar.cast .U32 v, UScalar.cast .U32 z], by
    simp [word_halves, lift, hz], ?_⟩
  have hlt : v.val < 2 ^ 64 := by have := v.hBounds; simpa using this
  have hz' : z.val = v.val / 2 ^ 32 := by rw [hzv, Nat.shiftRight_eq_div_pow]; rfl
  show [(UScalar.cast .U32 v).val, (UScalar.cast .U32 z).val] = halves [v.val]
  simp only [UScalar.cast_val_eq, UScalarTy.numBits, hz', halves_singleton, List.cons.injEq,
    and_true, true_and]
  omega

private lemma set_two (P R : List ℕ) (x y : ℕ) (h : 2 ≤ R.length) :
    ((P ++ R).set P.length x).set (P.length + 1) y = (P ++ [x, y]) ++ R.drop 2 := by
  match R, h with
  | _ :: _ :: R, _ => simp [List.set_append_right]

private lemma put_word_spec (out : Slice Std.U32) (pos : Std.Usize) (v : Std.U64) (P R : List ℕ)
    (hout : hvals out = P ++ R) (hpos : pos.val = P.length) (hR : 2 ≤ R.length) :
    put_word out pos v ⦃ r => r.1.val = P.length + 2 ∧
      hvals r.2 = (P ++ halves [v.val]) ++ R.drop 2 ⦄ := by
  have hol : out.length = P.length + R.length := by
    rw [← hvals_length, hout, List.length_append]
  have hmax : out.length ≤ Usize.max := slice_len_le_max out
  obtain ⟨a, ha, hav⟩ := word_halves_final v
  have hl : a.val.length = 2 := by simp
  unfold put_word
  rw [ha, bind_ok]
  wp_bind (Array.index_usize_spec a 0#usize (by simp)) => x hx
  wp_bind (Slice.update_spec out pos x (by omega)) as o1 ho1
  wp_bind (Array.index_usize_spec a 1#usize (by simp)) => y hy
  wp_bind (Usize.add_spec (x := pos) (y := 1#usize) (by simp; omega)) => p1 hp1
  have ho1l : o1.length = out.length := by rw [ho1]; simp [Slice.length]
  wp_bind (Slice.update_spec o1 p1 y (by simp at hp1; omega)) as o2 ho2
  wp_bind (Usize.add_spec (x := pos) (y := 2#usize) (by simp; omega)) => p2 hp2
  wp_ok
  refine ⟨by simp [hp2, hpos], ?_⟩
  have h2 : a.val.map (·.val) = [x.val, y.val] := by
    match ha' : a.val, hl with
    | [x', y'], _ =>
      simp only [hx, hy, ha', List.map_cons, List.map_nil]
      rfl
  rw [ho2, hvals_set, ho1, hvals_set, hout, hp1, hpos, ← hav, h2]
  simp only [hpos] at *
  exact set_two P R x.val y.val hR

private lemma step_eq (P R E : List ℕ) (i x : ℕ) (hE : E.take (i + 1) = E.take i ++ [x]) :
    ((P ++ halves (E.take i)) ++ halves [x]) ++ (R.drop (2 * i)).drop 2 =
      (P ++ halves (E.take (i + 1))) ++ R.drop (2 * (i + 1)) := by
  rw [hE, halves_append, List.drop_drop, List.append_assoc P]
  congr 2

private lemma halves_take_length (E : List ℕ) (i : ℕ) (h : i ≤ E.length) :
    (halves (E.take i)).length = 2 * i := by
  rw [halves_length, List.length_take, Nat.min_eq_left h]

/-- `put_words`: the halves of `values` from `pos` on. -/
private lemma put_words_spec (values : Slice Std.U64) (out : Slice Std.U32) (pos : Std.Usize)
    (P R : List ℕ) (hout : hvals out = P ++ R) (hpos : pos.val = P.length)
    (hR : 2 * values.length ≤ R.length) :
    put_words values out pos ⦃ r => r.1.val = P.length + 2 * values.length ∧
      hvals r.2 = (P ++ halves (values.val.map (·.val))) ++ R.drop (2 * values.length) ⦄ := by
  have hol : out.length = P.length + R.length := by
    rw [← hvals_length, hout, List.length_append]
  have hmax : out.length ≤ Usize.max := slice_len_le_max out
  have hvl : values.length = (values.val.map (·.val)).length := by simp [Slice.length]
  unfold put_words
  wp_loop put_words_loop
    measure (fun st : Slice Std.U32 × Std.Usize × Std.Usize => values.length - st.2.2.val)
    inv (fun st : Slice Std.U32 × Std.Usize × Std.Usize => st.2.2.val ≤ values.length ∧
      st.2.1.val = P.length + 2 * st.2.2.val ∧ st.1.length = out.length ∧
      hvals st.1 = (P ++ halves ((values.val.map (·.val)).take st.2.2.val)) ++
        R.drop (2 * st.2.2.val))
  · rintro ⟨o, n, i⟩ ⟨hi, hn, hol', ho⟩
    dsimp only at hi hn hol' ho ⊢
    unfold put_words_loop.body
    wp_if_lt hlt | hge
    · wp_idx values i as x hx
      have hlt' : i.val < values.length := hlt
      wp_bind (put_word_spec o n x _ _ ho
        (by rw [hn, List.length_append, halves_take_length _ _ (by omega)])
        (by rw [List.length_drop]; omega)) as ⟨n1, o1⟩ ⟨hn1, ho1⟩
      dsimp only at hn1 ho1
      wp_step_i values i as i1 hi1
      wp_ok
      have hl1 : o1.length = out.length := by
        rw [← hvals_length, ho1, ← hol', ← hvals_length o, ho]
        simp only [List.length_append, List.length_drop, halves_length, List.length_singleton]
        omega
      refine ⟨⟨by omega, ?_, hl1, ?_⟩, by omega⟩
      · rw [hn1, List.length_append, halves_take_length _ _ (by omega), hi1]; ring
      · rw [ho1, hi1, step_eq P R _ i.val x.val
          (by rw [slice_map_take_succ values (·.val) i.val hlt', hx])]
    · wp_ok
      have hie : i.val = values.length := by omega
      refine ⟨by rw [hn, hie], ?_⟩
      rw [ho, hie, slice_map_take_eq_self values (·.val) le_rfl]
  · refine ⟨by simp, by simp [hpos], rfl, by simp [hout, halves]⟩

/-- `put_usizes`: the halves of `values` from `pos` on. -/
private lemma put_usizes_spec (values : Slice Std.Usize) (out : Slice Std.U32) (pos : Std.Usize)
    (P R : List ℕ) (hout : hvals out = P ++ R) (hpos : pos.val = P.length)
    (hR : 2 * values.length ≤ R.length) :
    put_usizes values out pos ⦃ r => r.1.val = P.length + 2 * values.length ∧
      hvals r.2 = (P ++ halves (vals values)) ++ R.drop (2 * values.length) ⦄ := by
  have hol : out.length = P.length + R.length := by
    rw [← hvals_length, hout, List.length_append]
  have hmax : out.length ≤ Usize.max := slice_len_le_max out
  unfold put_usizes
  wp_loop put_usizes_loop
    measure (fun st : Slice Std.U32 × Std.Usize × Std.Usize => values.length - st.2.2.val)
    inv (fun st : Slice Std.U32 × Std.Usize × Std.Usize => st.2.2.val ≤ values.length ∧
      st.2.1.val = P.length + 2 * st.2.2.val ∧ st.1.length = out.length ∧
      hvals st.1 = (P ++ halves ((vals values).take st.2.2.val)) ++ R.drop (2 * st.2.2.val))
  · rintro ⟨o, n, i⟩ ⟨hi, hn, hol', ho⟩
    dsimp only at hi hn hol' ho ⊢
    unfold put_usizes_loop.body
    wp_if_lt hlt | hge
    · wp_idx values i as x hx
      have hlt' : i.val < values.length := hlt
      simp only [lift, bind_ok]
      wp_bind (put_word_spec o n (UScalar.cast .U64 x) _ _ ho
        (by rw [hn, List.length_append, halves_take_length _ _ (by simp; omega)])
        (by rw [List.length_drop]; omega)) as ⟨n1, o1⟩ ⟨hn1, ho1⟩
      dsimp only at hn1 ho1
      wp_step_i values i as i1 hi1
      wp_ok
      have hl1 : o1.length = out.length := by
        rw [← hvals_length, ho1, ← hol', ← hvals_length o, ho]
        simp only [List.length_append, List.length_drop, halves_length, List.length_singleton]
        omega
      refine ⟨⟨by omega, ?_, hl1, ?_⟩, by omega⟩
      · rw [hn1, List.length_append, halves_take_length _ _ (by simp; omega), hi1]; ring
      · rw [ho1, hi1, cast_u64_val, step_eq P R _ i.val x.val
          (by rw [vals_take_succ values i.val hlt', hx])]
    · wp_ok
      have hie : i.val = values.length := by omega
      refine ⟨by rw [hn, hie], ?_⟩
      rw [ho, hie, vals_take_eq_self values le_rfl]
  · refine ⟨by simp, by simp [hpos], rfl, by simp [hout, halves]⟩

/-- `put_name`: the halves of the name's length and bytes from `pos` on. -/
private lemma put_name_spec (bytes : Slice Std.U8) (out : Slice Std.U32) (pos : Std.Usize)
    (P R : List ℕ) (hout : hvals out = P ++ R) (hpos : pos.val = P.length)
    (hR : 2 * (bytes.length + 1) ≤ R.length) :
    put_name bytes out pos ⦃ r => r.1.val = P.length + 2 * (bytes.length + 1) ∧
      hvals r.2 = (P ++ halves (bytes.length :: bvals bytes)) ++ R.drop (2 * (bytes.length + 1)) ⦄ := by
  have hol : out.length = P.length + R.length := by
    rw [← hvals_length, hout, List.length_append]
  have hmax : out.length ≤ Usize.max := slice_len_le_max out
  unfold put_name
  simp only [lift, bind_ok]
  wp_bind (put_word_spec out pos (UScalar.cast .U64 (Slice.len bytes)) P R hout hpos (by omega))
    as ⟨n0, o0⟩ ⟨hn0, ho0⟩
  dsimp only at hn0 ho0
  rw [cast_u64_val, Slice.len_val] at ho0
  have hol0 : o0.length = out.length := by
    rw [← hvals_length, ho0, hol]
    simp only [List.length_append, List.length_drop, halves_length, List.length_singleton]
    omega
  wp_loop put_name_loop
    measure (fun st : Slice Std.U32 × Std.Usize × Std.Usize => bytes.length - st.2.2.val)
    inv (fun st : Slice Std.U32 × Std.Usize × Std.Usize => st.2.2.val ≤ bytes.length ∧
      st.2.1.val = P.length + 2 + 2 * st.2.2.val ∧ st.1.length = out.length ∧
      hvals st.1 = (P ++ halves [bytes.length] ++ halves ((bvals bytes).take st.2.2.val)) ++
        (R.drop 2).drop (2 * st.2.2.val))
  · rintro ⟨o, n, i⟩ ⟨hi, hn, hol', ho⟩
    dsimp only at hi hn hol' ho ⊢
    unfold put_name_loop.body
    wp_if_lt hlt | hge
    · wp_idx bytes i as x hx
      have hlt' : i.val < bytes.length := hlt
      simp only [lift, bind_ok]
      wp_bind (put_word_spec o n (UScalar.cast .U64 x) _ _ ho
        (by rw [hn, List.length_append, List.length_append, halves_length,
          halves_take_length _ _ (by simp [Slice.length] at hlt' ⊢; omega)]; simp)
        (by rw [List.length_drop, List.length_drop]; omega)) as ⟨n1, o1⟩ ⟨hn1, ho1⟩
      dsimp only at hn1 ho1
      wp_step_i bytes i as i1 hi1
      wp_ok
      have hl1 : o1.length = out.length := by
        rw [← hvals_length, ho1, ← hol', ← hvals_length o, ho]
        simp only [List.length_append, List.length_drop, halves_length, List.length_singleton]
        omega
      refine ⟨⟨by omega, ?_, hl1, ?_⟩, by omega⟩
      · rw [hn1, List.length_append, List.length_append, halves_length,
          halves_take_length _ _ (by simp [Slice.length] at hlt' ⊢; omega), hi1]; simp; ring
      · have hcast : (UScalar.cast .U64 x).val = x.val := by
          rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (by have := x.hBounds; simp at this ⊢; omega)
        rw [ho1, hi1, hcast, step_eq (P ++ halves [bytes.length]) (R.drop 2) _ i.val x.val
          (by rw [slice_map_take_succ bytes (·.val) i.val hlt', hx])]
    · wp_ok
      have hie : i.val = bytes.length := by omega
      refine ⟨by rw [hn, hie]; ring, ?_⟩
      rw [ho, hie, slice_map_take_eq_self bytes (·.val) le_rfl, List.drop_drop,
        show halves (bytes.length :: bvals bytes) = halves [bytes.length] ++ halves (bvals bytes) from
          halves_append [bytes.length] (bvals bytes)]
      rw [show 2 + 2 * bytes.length = 2 * (bytes.length + 1) by ring]
      simp only [List.append_assoc]
  · refine ⟨by simp, by simp [hn0], hol0, by simpa [halves] using ho0⟩

/-! ## `fill_layout_descriptor` -/

/-- The arguments `build_descriptor` passes to `fill_layout_descriptor`. -/
structure FillArgs where
  shape : Slice Std.Usize
  decomposition : Slice Std.Usize
  permutation : Slice Std.Usize
  extra : Slice Std.Usize
  grid : Slice Std.Usize
  operation : Std.U64
  root : Std.U64
  layouts : Std.Array Std.Usize 4#usize
  element : Slice Std.U8
  result : Slice Std.U8
  callback : Slice Std.U8

/-- The arguments carry the fields of `c`. -/
def FillArgs.Describes (a : FillArgs) (c : Call) : Prop :=
  vals a.shape = c.shape ∧ vals a.decomposition = c.decomp ∧ vals a.permutation = c.perm ∧
    vals a.extra = c.extra ∧ vals a.grid = c.grid ∧ a.operation.val = c.operation ∧
    a.root.val = c.root ∧ a.layouts.val.map (·.val) = List.ofFn c.layouts ∧
    bvals a.element = c.names 0 ∧ bvals a.result = c.names 1 ∧ bvals a.callback = c.names 2

/-- `Call.words` in the order `fill_layout_descriptor` writes it. -/
private lemma words_split (c : Call) : c.words =
    [4, 0x434d0001, c.operation, c.shape.length, c.decomp.length] ++ c.shape ++ c.decomp ++
      c.perm ++ [c.extra.length] ++ c.extra ++ c.grid ++ [c.root] ++ List.ofFn c.layouts ++
      ((c.names 0).length :: c.names 0) ++ ((c.names 1).length :: c.names 1) ++
      ((c.names 2).length :: c.names 2) := by
  simp [Call.words, List.ofFn_succ]

lemma words_length (c : Call) : c.words.length = 14 + c.shape.length + c.decomp.length +
    c.perm.length + c.extra.length + c.grid.length + (c.names 0).length + (c.names 1).length +
    (c.names 2).length := by
  rw [words_split]; simp; omega

/-- A write step of `fill_layout_descriptor`: the halves of the words `W` written so far, then the
untouched rest of the output. -/
private lemma acc_of {m : Result (Std.Usize × Slice Std.U32)} {W E R : List ℕ} {n : ℕ}
    (hn : n = E.length)
    (h : m ⦃ r => r.1.val = (halves W).length + 2 * n ∧
      hvals r.2 = (halves W ++ halves E) ++ (R.drop (2 * W.length)).drop (2 * n) ⦄) :
    m ⦃ r => r.1.val = 2 * (W ++ E).length ∧
      hvals r.2 = halves (W ++ E) ++ R.drop (2 * (W ++ E).length) ⦄ := by
  refine WP.spec_mono h fun r ⟨h1, h2⟩ => ⟨?_, ?_⟩
  · rw [h1, halves_length, hn, List.length_append]; ring
  · rw [h2, halves_append, List.drop_drop, hn, List.length_append]; congr 2; ring

lemma bvals_length (s : Slice Std.U8) : (bvals s).length = s.length := by
  simp [Slice.length]

private lemma cast_u128_val (x : Std.Usize) : (UScalar.cast .U128 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  exact Nat.mod_eq_of_lt (by have := usize_lt_two_pow_64 x; simp; omega)

private lemma u128_bne_iff (x y : Std.U128) : (x != y) = true ↔ x.val ≠ y.val := by
  rw [bne_iff_ne, ne_eq, UScalar.eq_equiv]

private lemma u128_lits : (2#u128).val = 2 ∧ (14#u128).val = 14 := ⟨rfl, rfl⟩

local macro "wp_add128" x:ident h:ident : tactic =>
  `(tactic| (refine WP.spec_bind (U128.add_spec ?_) ?_
             · (try simp only [cast_u128_val, Slice.len_val, u128_lits]); omega
             intro $x:ident $h:ident
             try simp only [cast_u128_val, Slice.len_val, u128_lits] at $h:ident))

local macro "len_tac" : tactic =>
  `(tactic| (simp only [List.length_append, List.length_cons, List.length_nil, List.length_drop, List.length_ofFn, vals_length, bvals_length, halves_length, List.length_singleton, List.length_map]; omega))

local macro "put_step" h:term "as" p:ident o:ident hp:ident g:ident : tactic =>
  `(tactic| (refine WP.spec_bind (acc_of ?_ $h) ?_
             · simp [bvals_length]
             · len_tac
             · len_tac
             rintro ⟨$p, $o⟩ ⟨$hp, $g⟩
             simp only [List.length_append, List.length_cons, List.length_nil, List.length_ofFn, vals_length, bvals_length, List.length_singleton, List.length_map] at $hp:ident
             try dsimp only))

private lemma put_word_one (out : Slice Std.U32) (pos : Std.Usize) (v : Std.U64) (P R : List ℕ)
    (hout : hvals out = P ++ R) (hpos : pos.val = P.length) (hR : 2 * 1 ≤ R.length) :
    put_word out pos v ⦃ r => r.1.val = P.length + 2 * 1 ∧
      hvals r.2 = (P ++ halves [v.val]) ++ R.drop (2 * 1) ⦄ :=
  put_word_spec out pos v P R hout hpos hR

set_option maxHeartbeats 1000000 in
private lemma fill_spec (a : FillArgs) (c : Call) (h : a.Describes c) (out : Slice Std.U32) :
    fill_layout_descriptor a.shape a.decomposition a.permutation a.extra a.grid a.operation a.root
        a.layouts a.element a.result a.callback out ⦃ r =>
      if out.length = 2 * c.words.length then r.1 = .Ok () ∧ hvals r.2 = halves c.words
      else r.1 = .Err .LengthMismatch ∧ r.2 = out ⦄ := by
  obtain ⟨hs, hd, hp, he, hg, hop, hroot, hlay, hn0, hn1, hn2⟩ := h
  have ls : a.shape.length = c.shape.length := by rw [← vals_length, hs]
  have ld : a.decomposition.length = c.decomp.length := by rw [← vals_length, hd]
  have lp : a.permutation.length = c.perm.length := by rw [← vals_length, hp]
  have le : a.extra.length = c.extra.length := by rw [← vals_length, he]
  have lg : a.grid.length = c.grid.length := by rw [← vals_length, hg]
  have l0 : a.element.length = (c.names 0).length := by rw [← bvals_length, hn0]
  have l1 : a.result.length = (c.names 1).length := by rw [← bvals_length, hn1]
  have l2 : a.callback.length = (c.names 2).length := by rw [← bvals_length, hn2]
  have hwl := words_length c
  have hb1 := slice_len_le_max a.shape
  have hb2 := slice_len_le_max a.decomposition
  have hb3 := slice_len_le_max a.permutation
  have hb4 := slice_len_le_max a.extra
  have hb5 := slice_len_le_max a.grid
  have hb6 := slice_len_le_max a.element
  have hb7 := slice_len_le_max a.result
  have hb8 := slice_len_le_max a.callback
  have hb9 := slice_len_le_max out
  have hmax := usize_max_le
  have hm128 : U128.max = 2 ^ 128 - 1 := by simp [U128.max, U128.numBits]
  unfold fill_layout_descriptor
  simp only [lift, bind_ok]
  wp_add128 a1 h1
  wp_add128 a2 h2
  wp_add128 a3 h3
  wp_add128 a4 h4
  wp_add128 a5 h5
  wp_add128 a6 h6
  wp_add128 a7 h7
  wp_add128 a8 h8
  wp_bind (U128.mul_spec (by simp only [u128_lits]; omega)) => b hb
  simp only [u128_lits] at hb
  by_cases hout : out.length = 2 * c.words.length
  swap
  · rw [(u128_bne_iff _ _).2 (by rw [cast_u128_val, Slice.len_val]; omega)]
    simp only [↓reduceIte, WP.spec_ok, hout]
    exact ⟨trivial, trivial⟩
  rw [show (UScalar.cast .U128 (Slice.len out) != b) = false by
    rw [Bool.eq_false_iff]; intro h; rw [u128_bne_iff, cast_u128_val, Slice.len_val] at h; omega]
  simp only [Bool.false_eq_true, ↓reduceIte, hout]
  set R := hvals out with hRdef
  have hR : R.length = 2 * c.words.length := by rw [hRdef, hvals_length, hout]
  have g0 : hvals out = halves [] ++ R.drop (2 * ([] : List ℕ).length) := by simp [halves, hRdef]
  refine WP.spec_bind (acc_of ?_ (put_words_spec _ out 0#usize _ _ g0 ?_ ?_)) ?_
  · simp [Slice.length]
  · simp [halves]
  · simp [Array.to_slice, Slice.length]; omega
  rintro ⟨p1, o1⟩ ⟨hp1, g1⟩
  have hhead : (Array.to_slice (Array.make 5#usize [COLLECTIVE_SCHEMA, LAYOUT_COLUMN_MAJOR,
      a.operation, UScalar.cast UScalarTy.U64 a.shape.len,
      UScalar.cast UScalarTy.U64 a.decomposition.len] (by simp))).val.map (·.val) =
      [4, 0x434d0001, c.operation, c.shape.length, c.decomp.length] := by
    simp [Array.to_slice, Array.make, COLLECTIVE_SCHEMA, LAYOUT_COLUMN_MAJOR, hop, ls, ld]
  simp only [List.nil_append, hhead] at hp1 g1
  simp only [List.length_cons, List.length_nil] at hp1
  have hl4 : (Array.to_slice a.layouts).length = 4 := by simp [Array.to_slice, Slice.length]
  have e0 : a.element.val.length = (c.names 0).length := l0
  have e1 : a.result.val.length = (c.names 1).length := l1
  have e2 : a.callback.val.length = (c.names 2).length := l2
  put_step (put_usizes_spec a.shape o1 p1 _ _ g1 ?_ ?_) as p2 o2 hp2 g2
  put_step (put_usizes_spec a.decomposition o2 p2 _ _ g2 ?_ ?_) as p3 o3 hp3 g3
  put_step (put_usizes_spec a.permutation o3 p3 _ _ g3 ?_ ?_) as p4 o4 hp4 g4
  put_step (put_word_one o4 p4 (UScalar.cast UScalarTy.U64 a.extra.len) _ _ g4 ?_ ?_)
    as p5 o5 hp5 g5
  put_step (put_usizes_spec a.extra o5 p5 _ _ g5 ?_ ?_) as p6 o6 hp6 g6
  put_step (put_usizes_spec a.grid o6 p6 _ _ g6 ?_ ?_) as p7 o7 hp7 g7
  put_step (put_word_one o7 p7 a.root _ _ g7 ?_ ?_) as p8 o8 hp8 g8
  put_step (put_usizes_spec (Array.to_slice a.layouts) o8 p8 _ _ g8 ?_ ?_) as p9 o9 hp9 g9
  put_step (put_name_spec a.element o9 p9 _ _ g9 ?_ ?_) as p10 o10 hp10 g10
  put_step (put_name_spec a.result o10 p10 _ _ g10 ?_ ?_) as p11 o11 hp11 g11
  put_step (put_name_spec a.callback o11 p11 _ _ g11 ?_ ?_) as p12 o12 hp12 g12
  apply (WP.spec_ok _).2
  have hlv : vals (Array.to_slice a.layouts) = List.ofFn c.layouts := by
    rw [← hlay]; simp [vals, Array.to_slice]
  have hW : [4, 0x434d0001, c.operation, c.shape.length, c.decomp.length] ++ vals a.shape ++
      vals a.decomposition ++ vals a.permutation ++ [(UScalar.cast UScalarTy.U64 a.extra.len).val] ++
      vals a.extra ++ vals a.grid ++ [a.root.val] ++ vals (Array.to_slice a.layouts) ++
      (a.element.length :: bvals a.element) ++ (a.result.length :: bvals a.result) ++
      (a.callback.length :: bvals a.callback) = c.words := by
    rw [words_split, hs, hd, hp, he, hg, hlv, hn0, hn1, hn2, l0, l1, l2, cast_u64_val, Slice.len_val,
      le, hroot]
  refine ⟨rfl, ?_⟩
  rw [g12, hW, List.drop_eq_nil_of_le (by rw [hR]), List.append_nil]

/-- **`LayoutPreflight.Call.words`** for `fill_layout_descriptor` (`build_descriptor` of
`prepare_layout`): on arguments carrying the fields of `c`, an output of two halves per word of
`c.words` gets `Ok` and the halves of `c.words`; any other output length gets `LengthMismatch` and
stays unchanged. -/
theorem fill_layout_descriptor_words_final (a : FillArgs) (c : Call) (h : a.Describes c)
    (out : Slice Std.U32) :
    ∃ r out', fill_layout_descriptor a.shape a.decomposition a.permutation a.extra a.grid
        a.operation a.root a.layouts a.element a.result a.callback out = ok (r, out') ∧
      if out.length = 2 * c.words.length then r = .Ok () ∧ hvals out' = halves c.words
      else r = .Err .LengthMismatch ∧ out' = out :=
  wp_spec_to_exists2 (fill_spec a c h out)

/-- **`LayoutPreflight.Call.payload`** for `fill_layout_descriptor`: `build_descriptor` allocates
`descriptor_len` halves, so the output has the payload's length and receives `c.payload`. -/
theorem fill_layout_descriptor_payload_final (a : FillArgs) (c : Call) (h : a.Describes c)
    (out : Slice Std.U32) (hlen : out.length = c.payload.length) :
    ∃ out', fill_layout_descriptor a.shape a.decomposition a.permutation a.extra a.grid
        a.operation a.root a.layouts a.element a.result a.callback out = ok (.Ok (), out') ∧
      hvals out' = c.payload := by
  obtain ⟨r, out', hk, hr⟩ := fill_layout_descriptor_words_final a c h out
  have hl : out.length = 2 * c.words.length := by rw [hlen, Call.payload, halves_length]
  rw [ite_eq_left hl] at hr
  obtain ⟨rfl, ho⟩ := hr
  exact ⟨out', hk, ho⟩

/-! ## Lengths, header, count and readiness -/

/-- The field lengths `descriptor_len` passes to `layout_descriptor_len`. -/
structure LenArgs where
  shape : Std.Usize
  decomposition : Std.Usize
  permutation : Std.Usize
  extra : Std.Usize
  grid : Std.Usize
  names : Std.Array Std.Usize 3#usize

/-- The lengths are those of the fields of `c`. -/
def LenArgs.Describes (a : LenArgs) (c : Call) : Prop :=
  a.shape.val = c.shape.length ∧ a.decomposition.val = c.decomp.length ∧
    a.permutation.val = c.perm.length ∧ a.extra.val = c.extra.length ∧
    a.grid.val = c.grid.length ∧
    a.names.val.map (·.val) = [(c.names 0).length, (c.names 1).length, (c.names 2).length]

private lemma array3 (x : Std.Array Std.Usize 3#usize) {a b d : ℕ}
    (h : x.val.map (·.val) = [a, b, d]) :
    ∃ x0 x1 x2 : Std.Usize, x.val = [x0, x1, x2] ∧ x0.val = a ∧ x1.val = b ∧ x2.val = d := by
  match hx : x.val, h with
  | [x0, x1, x2], h => simp at h; exact ⟨x0, x1, x2, rfl, h.1, h.2.1, h.2.2⟩

private lemma len_spec (a : LenArgs) (c : Call) (h : a.Describes c) :
    layout_descriptor_len a.shape a.decomposition a.permutation a.extra a.grid a.names ⦃ r =>
      r.map (·.val) = c.expected Usize.max ⦄ := by
  obtain ⟨hs, hd, hp, he, hg, hn⟩ := h
  obtain ⟨x0, x1, x2, hx, hx0, hx1, hx2⟩ := array3 a.names hn
  have hwl := words_length c
  have hb := usize_lt_two_pow_64
  have hmax := usize_max_le
  have hm128 : U128.max = 2 ^ 128 - 1 := by simp [U128.max, U128.numBits]
  have b0 := hb a.shape
  have b1 := hb a.decomposition
  have b2 := hb a.permutation
  have b3 := hb a.extra
  have b4 := hb a.grid
  have b5 := hb x0
  have b6 := hb x1
  have b7 := hb x2
  unfold layout_descriptor_len
  simp only [lift, bind_ok]
  wp_add128 a1 h1
  wp_add128 a2 h2'
  wp_add128 a3 h3
  wp_add128 a4 h4
  wp_add128 a4' h4'
  wp_bind (Array.index_usize_spec a.names 0#usize (by simp)) => y0 hy0
  have ey0 : y0.val = (c.names 0).length := by rw [hy0]; simp [hx, hx0]
  have := hb y0
  wp_add128 a5 h5
  wp_bind (Array.index_usize_spec a.names 1#usize (by simp)) => y1 hy1
  have ey1 : y1.val = (c.names 1).length := by rw [hy1]; simp [hx, hx1]
  have := hb y1
  wp_add128 a6 h6
  wp_bind (Array.index_usize_spec a.names 2#usize (by simp)) => y2 hy2
  have ey2 : y2.val = (c.names 2).length := by rw [hy2]; simp [hx, hx2]
  have := hb y2
  wp_add128 a7 h7
  wp_bind (U128.mul_spec (by simp only [u128_lits]; omega)) => w hw
  simp only [u128_lits] at hw
  have hM : (UScalar.cast .U128 core.num.Usize.MAX).val = Usize.max := by rw [cast_u128_val]; rfl
  have hwv : w.val = 2 * c.words.length := by omega
  unfold Call.expected
  by_cases hfit : 2 * c.words.length ≤ Usize.max
  · rw [ite_eq_right (by rw [gt_iff_lt, UScalar.lt_equiv, hM]; omega), ite_eq_left hfit]
    apply (WP.spec_ok _).2
    simp only [Option.map_some, Option.some.injEq, UScalar.cast_val_eq, UScalarTy.numBits]
    rw [hwv]; exact mod_usize_pow _ hfit
  · rw [ite_eq_left (by rw [gt_iff_lt, UScalar.lt_equiv, hM]; omega), ite_eq_right hfit]
    exact (WP.spec_ok _).2 rfl

/-- **`LayoutPreflight.Call.expected`** for `layout_descriptor_len` (`descriptor_len` of
`prepare_layout`): two halves per word of `c.words`, or `None` past `usize::MAX`. -/
theorem layout_descriptor_len_final (a : LenArgs) (c : Call) (h : a.Describes c) :
    ∃ r, layout_descriptor_len a.shape a.decomposition a.permutation a.extra a.grid a.names = ok r ∧
      r.map (·.val) = c.expected Usize.max :=
  wp_spec_to_exists (len_spec a c h)

/-- **`LayoutPreflight.Call.header`** for `descriptor_header` (`agree_descriptor` of
`prepare_layout`): the schema, the operation, `N`, `M` and the length from `layout_descriptor_len`,
`u64::MAX` when it overflowed. `N` and `M` are the lengths of the shape and of the decomposition. -/
theorem descriptor_header_final (operation : Std.U64) (n m : Std.Usize) (a : LenArgs) (c : Call)
    (hop : operation.val = c.operation) (hn : n.val = c.shape.length)
    (hm : m.val = c.decomp.length) (h : a.Describes c) :
    ∃ e hd, layout_descriptor_len a.shape a.decomposition a.permutation a.extra a.grid a.names =
        ok e ∧ descriptor_header operation n m e = ok hd ∧
      hd.val.map (·.val) = List.ofFn (c.header Usize.max) := by
  obtain ⟨e, he, hev⟩ := layout_descriptor_len_final a c h
  have hu : core.num.U64.MAX.val = 2 ^ 64 - 1 := rfl
  cases e with
  | none =>
    refine ⟨none, Array.make 5#usize [COLLECTIVE_SCHEMA, operation, UScalar.cast .U64 n,
      UScalar.cast .U64 m, core.num.U64.MAX] (by simp), he, by simp [descriptor_header, lift], ?_⟩
    simp [Call.header, ← hev, COLLECTIVE_SCHEMA, hop, hn, hm, hu, List.ofFn_succ,
      Array.make]
  | some len =>
    refine ⟨some len, Array.make 5#usize [COLLECTIVE_SCHEMA, operation, UScalar.cast .U64 n,
      UScalar.cast .U64 m, UScalar.cast .U64 len] (by simp), he, by simp [descriptor_header, lift],
      ?_⟩
    simp [Call.header, ← hev, COLLECTIVE_SCHEMA, hop, hn, hm, List.ofFn_succ,
      Array.make]

/-- **`LayoutPreflight.Call.count`** for `global_count` (`prepare_layout`): the checked product of
the extra element count (`ExtraShape::element_count`, the product of the extra extents) and the
global length (`Pencil::global_len`, the product of the global shape). -/
theorem global_count_final (extra_count global_len : Std.Usize) (c : Call)
    (hextra : extra_count.val = c.extra.prod) (hglobal : global_len.val = c.shape.prod) :
    ∃ r, global_count extra_count global_len = ok r ∧
      c.count Usize.max = match r with
        | some n => .ok n.val
        | none => .error .countOverflow := by
  refine ⟨_, rfl, ?_⟩
  have hc := Usize.checked_mul_bv_spec extra_count global_len
  unfold Call.count
  cases hk : Usize.checked_mul extra_count global_len with
  | none => rw [hk, hextra, hglobal] at hc; simp only; rw [ite_eq_right (by omega)]
  | some z => rw [hk, hextra, hglobal] at hc; simp only; rw [ite_eq_left (by omega), hc.2.1]

private lemma count_max_val : COUNT_MAX.val = 2 ^ 31 - 1 := by simp [COUNT_MAX]

/-- **`LayoutPreflight.descriptorReady`** for `descriptor_ready` (`collective_descriptor` of
`prepare_layout`): a built descriptor of `words` halves is ready when the length is known, the
descriptor has it, MPI can count it and the two reduction buffers are allocated. `built` is the
length of the built descriptor, `none` when none was built (a failed reservation, or no expected
length); then the kernel does not run and no length exists, since the payload may exceed
`usize::MAX`. `zeros` is the allocation of the two buffers. -/
theorem descriptor_ready_final (built : Option Std.Usize) (expected : Option Std.Usize)
    (payload : List ℕ) (hwords : ∀ words, built = some words → words.val = payload.length)
    (zeros : Bool) :
    match built with
    | none => descriptorReady (expected.map (·.val)) payload false = false
    | some words => ∃ r, descriptor_ready words expected = ok r ∧
        descriptorReady (expected.map (·.val)) payload zeros = (r && zeros) := by
  cases built with
  | none => cases expected <;> simp [descriptorReady]
  | some words =>
  have hwords := hwords words rfl
  cases expected with
  | none => exact ⟨false, rfl, by simp [descriptorReady]⟩
  | some len =>
    by_cases heq : words = len
    · refine ⟨decide (len ≤ COUNT_MAX), by simp [descriptor_ready, heq], ?_⟩
      have : (len ≤ COUNT_MAX) ↔ len.val < 2 ^ 31 := by
        rw [UScalar.le_equiv, count_max_val]; omega
      subst heq
      cases zeros <;> simp [descriptorReady, ← hwords, this]
    · refine ⟨false, by simp [descriptor_ready, heq], ?_⟩
      have : payload.length ≠ len.val := fun h => heq (by rw [usize_eq_iff, hwords, h])
      cases zeros <;> simp [descriptorReady, this]

/-! ## Combined descriptors of `prepare_map_reduce_many` -/

private lemma map_ok {γ δ : Type} (f : γ → δ) (x : γ) : f <$> (ok x : Result γ) = ok (f x) := by
  show f <$> (pure x : Result γ) = pure (f x)
  exact map_pure f x

private lemma sum_take_succ (l : List ℕ) (i : ℕ) (h : i < l.length) :
    (l.take (i + 1)).sum = (l.take i).sum + l[i] :=
  List.sum_take_succ l i h

private lemma sum_take_le (l : List ℕ) (i : ℕ) : (l.take i).sum ≤ l.sum := by
  have := List.sum_take_add_sum_drop l i
  omega

private lemma total_spec (neutral : Std.Usize) (lengths : Slice Std.Usize) :
    descriptor_total neutral lengths ⦃ r => r.map (·.val) =
      if 2 * neutral.val + (vals lengths).sum ≤ Usize.max then
        some (2 * neutral.val + (vals lengths).sum) else none ⦄ := by
  unfold descriptor_total
  have h2 : (2#usize).val = 2 := rfl
  wp_checked_mul' hn | t ht hle
  · apply (WP.spec_ok _).2
    rw [h2] at hn
    rw [ite_eq_right (by omega)]; rfl
  rw [h2] at ht
  dsimp only
  wp_slice_loop' descriptor_total_loop body descriptor_total_loop.body
    measure (fun st : Std.Usize × Std.Usize => lengths.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize => st.2.val ≤ lengths.length ∧
      st.1.val = 2 * neutral.val + ((vals lengths).take st.2.val).sum)
    as ⟨total, i⟩ ⟨hi, htot⟩ if hlt | hge
  · wp_idx lengths i as x hx
    have hxv : x.val = (vals lengths)[i.val]'(by simpa using hlt) := by
      rw [hx, vals_getElem]
    have hs := sum_take_succ (vals lengths) i.val (by simpa using hlt)
    have hle' := sum_take_le (vals lengths) (i.val + 1)
    wp_checked_add' hn2 | t1 ht1 hle1
    · apply (WP.spec_ok _).2
      rw [ite_eq_right (by omega)]; rfl
    · wp_add_one_slice lengths i hlt as i1 hi1
      wp_ok
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [ht1, htot, hi1, hs, hxv]; ring
  · apply (WP.spec_ok _).2
    rw [vals_take_eq_self lengths hge] at htot
    rw [ite_eq_left (by rw [← htot]; exact usize_val_le_max total)]
    simp [htot]
  · exact ⟨by simp, by simp [ht]; ring⟩

private lemma rank_words_length {α β : Type} (c : MapReduce.Rank α β) (bits : β → List ℕ) :
    (c.words bits).length = (c.inputs.map fun i => i.call.words.length).sum +
      (bits c.neutral).length := by
  have hw (i : MapReduce.Input α) :
      ({ i.call with operation := c.operation, root := 0 } : Call).words.length =
        i.call.words.length := by
    simp only [words_length]
  simp [MapReduce.Rank.words, List.length_flatten, Function.comp_def, hw]

private lemma lens_spec {α : Type} (args : List LenArgs) (inputs : List (MapReduce.Input α))
    (h : List.Forall₂ (fun a i => a.Describes (MapReduce.Input.call i)) args inputs) :
    ∃ lens, args.mapM (fun a => layout_descriptor_len a.shape a.decomposition a.permutation
        a.extra a.grid a.names) = ok lens ∧
      lens.map (Option.map (·.val)) = inputs.map fun i => i.call.expected Usize.max := by
  induction h with
  | nil => exact ⟨[], rfl, rfl⟩
  | cons hd _ ih =>
    obtain ⟨r, hr, hrv⟩ := layout_descriptor_len_final _ _ hd
    obtain ⟨lens, hl, hlv⟩ := ih
    exact ⟨r :: lens, by simp [List.mapM_cons, hr, hl, map_ok], by simp [hrv, hlv]⟩

private lemma some_lengths {α : Type} {l : List ℕ} {inputs : List (MapReduce.Input α)}
    (h : l.map some = inputs.map fun i => i.call.expected Usize.max) :
    l = inputs.map (fun i => 2 * i.call.words.length) := by
  induction inputs generalizing l with
  | nil => simpa using h
  | cons i is ih =>
    cases l with
    | nil => simp at h
    | cons x xs =>
      simp only [List.map_cons, List.cons.injEq] at h
      obtain ⟨hx, hxs⟩ := h
      unfold Call.expected at hx
      split_ifs at hx with hfit
      · simp only [Option.some.injEq] at hx
        simp [hx, ih hxs]

private lemma none_expected {α : Type} {inputs : List (MapReduce.Input α)}
    (h : none ∈ inputs.map fun i => i.call.expected Usize.max) :
    Usize.max < 2 * (inputs.map fun i => i.call.words.length).sum := by
  obtain ⟨i, hi, he⟩ := List.mem_map.mp h
  unfold Call.expected at he
  split_ifs at he with hfit
  have := List.le_sum_of_mem (List.mem_map_of_mem (f := fun i : MapReduce.Input α =>
    i.call.words.length) hi)
  omega

/-- **`MapReduce.Rank.expected`** for `layout_descriptor_len` and `descriptor_total`
(`prepare_map_reduce_many`): each input's `descriptor_len` (`layout_descriptor_len` of its field
lengths; `CountOverflow` at the first `None`), then `descriptor_total` of the neutral value's byte
count and those lengths. The lengths are pure, so evaluating them all (`mapM`) agrees with Rust's
loop, which stops at the first `None`. -/
theorem rank_expected_final {α β : Type} (c : MapReduce.Rank α β) (bits : β → List ℕ)
    (size : Std.Usize) (hsize : (bits c.neutral).length = size.val) (args : List LenArgs)
    (hargs : List.Forall₂ (fun a i => a.Describes (MapReduce.Input.call i)) args c.inputs) :
    ∃ lens : List (Option Std.Usize),
      args.mapM (fun a => layout_descriptor_len a.shape a.decomposition a.permutation a.extra
        a.grid a.names) = ok lens ∧
      (none ∈ lens → c.expected bits Usize.max = none) ∧
      ∀ lengths : Slice Std.Usize, lens = lengths.val.map some →
        ∃ t, descriptor_total size lengths = ok t ∧ t.map (·.val) = c.expected bits Usize.max := by
  obtain ⟨lens, hl, hlv⟩ := lens_spec args c.inputs hargs
  have hwl := rank_words_length c bits
  refine ⟨lens, hl, fun hn => ?_, fun lengths hlen => ?_⟩
  · have : none ∈ lens.map (Option.map (·.val)) := List.mem_map.mpr ⟨none, hn, rfl⟩
    rw [hlv] at this
    have := none_expected this
    unfold MapReduce.Rank.expected
    rw [ite_eq_right (by omega)]
  · obtain ⟨t, ht, htv⟩ := wp_spec_to_exists (total_spec size lengths)
    refine ⟨t, ht, ?_⟩
    have hv : (vals lengths).map some = c.inputs.map fun i => i.call.expected Usize.max := by
      rw [← hlv, hlen]; simp [vals, Function.comp_def]
    have hsum : (vals lengths).sum = 2 * (c.inputs.map fun i => i.call.words.length).sum := by
      rw [some_lengths hv, List.sum_map_mul_left]
    rw [htv, hsum]
    unfold MapReduce.Rank.expected
    rw [hwl, hsize]
    by_cases hfit : 2 * size.val + 2 * (c.inputs.map fun i => i.call.words.length).sum ≤ Usize.max
    · rw [ite_eq_left hfit, ite_eq_left (by omega)]; congr 1; ring
    · rw [ite_eq_right hfit, ite_eq_right (by omega)]

private lemma halves_flatten (L : List (List ℕ)) : halves L.flatten = (L.map halves).flatten := by
  induction L with
  | nil => rfl
  | cons l L ih => simp [halves_append, ih]

private lemma bytes_halves (l : List Std.U8) :
    ∃ hs : List (Std.Array Std.U32 2#usize),
      l.mapM (fun b => word_halves (UScalar.cast .U64 b)) = ok hs ∧
      (hs.map fun h => h.val.map (·.val)).flatten = halves (l.map (·.val)) := by
  induction l with
  | nil => exact ⟨[], rfl, rfl⟩
  | cons b bs ih =>
    obtain ⟨a, ha, hav⟩ := word_halves_final (UScalar.cast .U64 b)
    obtain ⟨hs, hh, hhv⟩ := ih
    have hcast : (UScalar.cast .U64 b).val = b.val := by
      rw [UScalar.cast_val_eq]
      exact Nat.mod_eq_of_lt (by have := b.hBounds; simp at this ⊢; omega)
    refine ⟨a :: hs, by simp [List.mapM_cons, ha, hh, map_ok], ?_⟩
    rw [List.map_cons, List.flatten_cons, hav, hhv, hcast, List.map_cons,
      show b.val :: bs.map (·.val) = [b.val] ++ bs.map (·.val) from rfl, halves_append]

private lemma fill_bufs {α : Type} (op : ℕ) (args : List FillArgs)
    (inputs : List (MapReduce.Input α))
    (hargs : List.Forall₂ (fun a i => a.Describes
      { (MapReduce.Input.call i) with operation := op, root := 0 }) args inputs)
    (bufs : List (Slice Std.U32))
    (hbufs : List.Forall₂ (fun i buf =>
      buf.length =
        ({ (MapReduce.Input.call i) with operation := op, root := 0 } : Call).payload.length)
      inputs bufs) :
    ∃ outs, List.Forall₂ (fun (ab : FillArgs × Slice Std.U32) o =>
        fill_layout_descriptor ab.1.shape ab.1.decomposition ab.1.permutation ab.1.extra ab.1.grid
          ab.1.operation ab.1.root ab.1.layouts ab.1.element ab.1.result ab.1.callback ab.2 =
            ok (.Ok (), o)) (args.zip bufs) outs ∧
      outs.map hvals = inputs.map fun i =>
        halves ({ i.call with operation := op, root := 0 } : Call).words := by
  induction hargs generalizing bufs with
  | nil => cases hbufs; exact ⟨[], .nil, rfl⟩
  | cons hd _ ih =>
    cases hbufs with
    | cons hlen hrest =>
      obtain ⟨out, hk, ho⟩ := fill_layout_descriptor_payload_final _ _ hd _ hlen
      obtain ⟨outs, hf, hm⟩ := ih _ hrest
      exact ⟨out :: outs, .cons hk hf, by simp [ho, hm, Call.payload]⟩

/-- **`MapReduce.Rank.words`** for `fill_layout_descriptor` and `word_halves`
(`combine_descriptors` of `prepare_map_reduce_many`): every input's descriptor is built with the
call's operation and root word `0` into a buffer of its payload's length and appended in input
order (`Vec::extend`), then each byte of the neutral value is appended as its two halves; every
fill returns `Ok` and the result is the halves of `c.words bits`. -/
theorem rank_words_final {α β : Type} (c : MapReduce.Rank α β) (bits : β → List ℕ)
    (args : List FillArgs)
    (hargs : List.Forall₂ (fun a i => a.Describes
      { (MapReduce.Input.call i) with operation := c.operation, root := 0 }) args c.inputs)
    (bufs : List (Slice Std.U32))
    (hbufs : List.Forall₂ (fun i buf => buf.length =
      ({ (MapReduce.Input.call i) with operation := c.operation, root := 0 } : Call).payload.length)
      c.inputs bufs)
    (bytes : Slice Std.U8) (hbytes : bvals bytes = bits c.neutral) :
    ∃ (outs : List (Slice Std.U32)) (hs : List (Std.Array Std.U32 2#usize)),
      List.Forall₂ (fun (ab : FillArgs × Slice Std.U32) o =>
        fill_layout_descriptor ab.1.shape ab.1.decomposition ab.1.permutation ab.1.extra ab.1.grid
          ab.1.operation ab.1.root ab.1.layouts ab.1.element ab.1.result ab.1.callback ab.2 =
            ok (.Ok (), o)) (args.zip bufs) outs ∧
      bytes.val.mapM (fun b => word_halves (UScalar.cast .U64 b)) = ok hs ∧
      (outs.map hvals).flatten ++ (hs.map fun h => h.val.map (·.val)).flatten =
        halves (c.words bits) := by
  obtain ⟨outs, hf, houts⟩ := fill_bufs c.operation args c.inputs hargs bufs hbufs
  obtain ⟨hs, hh, hhv⟩ := bytes_halves bytes.val
  refine ⟨outs, hs, hf, hh, ?_⟩
  rw [houts, hhv, MapReduce.Rank.words, halves_append, halves_flatten, List.map_map]
  congr 1
  exact congrArg halves hbytes

/-! ## The local preparation of `map_reduce_many` -/

open PencilSpec.Impl.LayoutKernel in
/-- **`MapReduce.manyLocal`** for `prepare_map_reduce_many` (`map_reduce_many`), in Rust's order:
an empty slice is `CollectivePreconditionFailed`; then the `lengths` reservation (a fault input);
each input's `layout_descriptor_len`, `CountOverflow` at the first `None`; `descriptor_total` of
the neutral byte count and the lengths, `CountOverflow` on `None`; then, as in
`MapReduce.manyLocal_stages`, the combined descriptor and the shape reservations (fault inputs),
the `broadcast_shape_into` loop, `checked_product`, the stride tables when the count is nonzero,
`plan_counts`, and the descriptor length on success. -/
theorem manyLocal_final {α β : Type} {k : ℕ} (bits : β → List ℕ)
    (ranks : Fin k → MapReduce.Rank α β) (m : MapReduce.Resources k) (s : Fin k)
    (hmax : m.usizeMax = Usize.max) :
    ((ranks s).inputs = [] → MapReduce.manyLocal bits ranks m s = .error .preconditionFailed) ∧
    ∀ (args : List LenArgs),
      List.Forall₂ (fun a i => a.Describes (MapReduce.Input.call i)) args (ranks s).inputs →
    ∀ size : Std.Usize, (bits (ranks s).neutral).length = size.val →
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
    ∃ lens : List (Option Std.Usize),
      args.mapM (fun a => layout_descriptor_len a.shape a.decomposition a.permutation a.extra
        a.grid a.names) = ok lens ∧
      (none ∈ lens → MapReduce.manyLocal bits ranks m s =
        MapReduce.unlessFault (m.lengths s) (.error .countOverflow)) ∧
      ∀ lengths : Slice Std.Usize, lens = lengths.val.map some →
        ∃ total, descriptor_total size lengths = ok total ∧
          MapReduce.manyLocal bits ranks m s = MapReduce.unlessFault (m.lengths s) (match total with
            | none => .error .countOverflow
            | some expected => MapReduce.unlessFault (m.descriptor s) <|
              MapReduce.unlessFault (m.shape s) <|
              match shape with
              | none => .error .preconditionFailed
              | some sh => match extra sh with
                | .Err _ => .error .countOverflow
                | .Ok e =>
                  ((if e.val = 0 then .ok () else
                      match (List.range ((ranks s).inputs.length + 1)).findSome? (m.strides s) with
                      | some err => .error err
                      | none => .ok ()) : Except LayoutPreflight.Error Unit).bind
                    fun _ => match count e with
                      | .Ok _ => .ok expected.val
                      | .Err _ => .error .countOverflow) := by
  obtain ⟨hempty, hstages⟩ := PencilSpec.Impl.Array.Layout.MapReduce.manyLocal_stages bits ranks m s
    hmax
  refine ⟨hempty, fun args hargs size hsize first rest hext spatial global_len hsp hgl shape hshape
    extra hextra count hcount => ?_⟩
  have hst := hstages first rest hext spatial global_len hsp hgl shape hshape extra hextra count
    hcount
  rw [hmax] at hst
  obtain ⟨lens, hl, hnone, hsome⟩ := rank_expected_final (ranks s) bits size hsize args hargs
  refine ⟨lens, hl, fun hn => by rw [hst, hnone hn], fun lengths hlen => ?_⟩
  obtain ⟨t, ht, htv⟩ := hsome lengths hlen
  refine ⟨t, ht, ?_⟩
  rw [hst, ← htv]
  cases t <;> rfl

end PencilSpec.Impl.Array.Layout.Descriptor
