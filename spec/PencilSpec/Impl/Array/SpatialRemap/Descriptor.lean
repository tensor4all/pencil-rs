import Aeneas
import PencilSpec.Algorithm.Array.SpatialRemap.Agreement
import PencilSpec.Impl.SpatialRemapKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.SpatialRemap.Coords

/-!
# The plan descriptor: `offset_words` and `fill_plan_descriptor`

`build_descriptor` (`spatial_remap.rs`) allocates `descriptor_length` zeroed words and passes them,
with the topology size, the process grid, the shape, decomposition and permutation of both pencils,
the extra shape, the signs, the raw offsets, the element size and alignment and the two type names,
to the extracted `fill_plan_descriptor`. `fill_plan_descriptor_final` shows that the words are
`Agreement.RemapCall.words` of the call those inputs describe, with the element words
`elementWords`; `offset_words_final` shows that each offset's two words are `Agreement.offsetWords`.
-/

namespace PencilSpec.Impl.Array.SpatialRemap.Descriptor

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.SpatialRemapKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Array.SpatialRemap.Agreement

/-- `offset_words` on every `i128`: the low and high halves of `offsetBits`, which are the two
`offsetWords`. -/
theorem offset_words_final (o : Std.I128) :
    ∃ lo hi : Std.U64, offset_words o = ok (lo, hi) ∧
      [lo.val, hi.val] = offsetWords o.val ∧ lo.val + 2 ^ 64 * hi.val = offsetBits o.val := by
  obtain ⟨z, hz, hzv, -⟩ := wp_spec_to_exists
    (UScalar.ShiftRight_IScalar_spec (IScalar.hcast .U128 o) (64#i32) (by simp) (by simp))
  have hbits : (IScalar.hcast .U128 o).val = offsetBits o.val := by
    simp [offsetBits]
  have hlt : offsetBits o.val < 2 ^ 128 := by
    rw [← hbits]; have := (IScalar.hcast .U128 o).hBounds; simpa using this
  have hz' : z.val = offsetBits o.val / 2 ^ 64 := by
    rw [hzv, hbits, Nat.shiftRight_eq_div_pow]; rfl
  refine ⟨UScalar.cast .U64 (IScalar.hcast .U128 o), UScalar.cast .U64 z,
    by simp [offset_words, lift, hz], ?_, ?_⟩
  · simp only [offsetWords, UScalar.cast_val_eq, hbits, hz', UScalarTy.numBits]
    simp only [List.cons.injEq, and_true, true_and]
    omega
  · simp only [UScalar.cast_val_eq, hbits, hz', UScalarTy.numBits]
    omega

/-- The element words of `build_descriptor`: the size and alignment of `T`, then each type name's
length and bytes. -/
def elementWords (size align : ℕ) (tyName outName : List ℕ) : List ℕ :=
  [size, align, tyName.length] ++ tyName ++ [outName.length] ++ outName

private abbrev uvals (s : Slice Std.U64) : List ℕ := s.val.map (·.val)

private lemma uvals_length (s : Slice Std.U64) : (uvals s).length = s.length := by
  simp [Slice.length]

private lemma uvals_set (s : Slice Std.U64) (j : Std.Usize) (x : Std.U64) :
    uvals (s.set j x) = (uvals s).set j.val x.val := slice_map_set s (·.val) j x

private lemma splice_step (P E R : List ℕ) (i x : ℕ) (hi : i < E.length) (hR : i < R.length)
    (hx : x = E[i]) :
    (P ++ (E.take i ++ R.drop i)).set (P.length + i) x =
      P ++ (E.take (i + 1) ++ R.drop (i + 1)) := by
  rw [List.set_append_right _ _ (by omega), Nat.add_sub_cancel_left,
    list_set_step E R i x hi hR hx]

private lemma set_mid (P R : List ℕ) (x : ℕ) (h : 0 < R.length) :
    (P ++ R).set P.length x = (P ++ [x]) ++ R.drop 1 := by
  rw [List.set_append_right _ _ le_rfl, Nat.sub_self]
  cases R with
  | nil => simp at h
  | cons r R => simp

private lemma copy_usizes_spec (values : Slice Std.Usize) (out : Slice Std.U64) (pos : Std.Usize)
    (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : values.length ≤ R.length) :
    copy_usizes values out pos ⦃ r => r.1.val = P.length + values.length ∧
      uvals r.2 = P ++ (vals values ++ R.drop values.length) ⦄ := by
  have hmax := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hvl : values.length = values.val.length := rfl
  have hol : out.length = P.length + R.length := by
    rw [← uvals_length, hout, List.length_append]
  unfold copy_usizes
  apply WP.spec_bind (Pₘ := fun o : Slice Std.U64 =>
    uvals o = P ++ (vals values ++ R.drop values.length))
  · wp_loop copy_usizes_loop
      measure (fun st : Slice Std.U64 × Std.Usize => values.length - st.2.val)
      inv (fun st => st.2.val ≤ values.length ∧
        uvals st.1 = P ++ ((vals values).take st.2.val ++ R.drop st.2.val))
    · rintro ⟨s, i⟩ ⟨hi, hs⟩
      dsimp only at hi hs ⊢
      unfold copy_usizes_loop.body
      wp_if_lt hlt | hge
      · wp_idx values i as x hx
        have hsl : s.length = out.length := by
          rw [← uvals_length, hs, hol]
          simp only [List.length_append, List.length_take, List.length_drop, vals_length]; omega
        wp_bind (Usize.add_spec (x := pos) (y := i) (by omega)) => j hj
        simp only [lift, bind_ok]
        have hjs : j.val < s.length := by omega
        wp_upd s j (UScalar.cast .U64 x) as s1 hs1
        wp_step_i values i as i1 hi1
        wp_ok
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hs1, uvals_set, hs, hj, hpos, hi1, cast_u64_val]
        exact splice_step P (vals values) R i.val x.val (by simpa using hlt) (by omega)
          (by simp [hx, vals_getElem])
      · wp_ok (by rw [hs, vals_take_eq_self values hge,
          show i.val = values.length by omega])
    · simp [hout]
  · intro o ho
    wp_bind (Usize.add_spec (x := pos) (y := Slice.len values) (by simp; omega)) => j hj
    wp_ok ⟨by simp [hj, hpos], ho⟩

private lemma copy_bytes_spec (bytes : Slice Std.U8) (out : Slice Std.U64) (pos : Std.Usize)
    (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : bytes.length ≤ R.length) :
    copy_bytes bytes out pos ⦃ r => r.1.val = P.length + bytes.length ∧
      uvals r.2 = P ++ (bytes.val.map (·.val) ++ R.drop bytes.length) ⦄ := by
  have hmax := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hvl : bytes.length = bytes.val.length := rfl
  have hol : out.length = P.length + R.length := by
    rw [← uvals_length, hout, List.length_append]
  unfold copy_bytes
  apply WP.spec_bind (Pₘ := fun o : Slice Std.U64 =>
    uvals o = P ++ (bytes.val.map (·.val) ++ R.drop bytes.length))
  · wp_loop copy_bytes_loop
      measure (fun st : Slice Std.U64 × Std.Usize => bytes.length - st.2.val)
      inv (fun st => st.2.val ≤ bytes.length ∧
        uvals st.1 = P ++ ((bytes.val.map (·.val)).take st.2.val ++ R.drop st.2.val))
    · rintro ⟨s, i⟩ ⟨hi, hs⟩
      dsimp only at hi hs ⊢
      unfold copy_bytes_loop.body
      wp_if_lt hlt | hge
      · wp_idx bytes i as x hx
        have hsl : s.length = out.length := by
          rw [← uvals_length, hs, hol]
          simp only [List.length_append, List.length_take, List.length_drop, List.length_map]
          omega
        wp_bind (Usize.add_spec (x := pos) (y := i) (by omega)) => j hj
        simp only [lift, bind_ok]
        have hjs : j.val < s.length := by omega
        wp_upd s j (UScalar.cast .U64 x) as s1 hs1
        wp_step_i bytes i as i1 hi1
        wp_ok
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hs1, uvals_set, hs, hj, hpos, hi1]
        exact splice_step P _ R i.val _ (by simpa using hlt) (by omega)
          (by simp [hx])
      · wp_ok (by rw [hs, List.take_of_length_le (by simp; omega),
          show i.val = bytes.length by omega])
    · simp [hout]
  · intro o ho
    wp_bind (Usize.add_spec (x := pos) (y := Slice.len bytes) (by simp; omega)) => j hj
    wp_ok ⟨by simp [hj, hpos], ho⟩

private lemma copy_signs_spec (signs : Slice Std.I8) (out : Slice Std.U64) (pos : Std.Usize)
    (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : signs.length ≤ R.length) :
    copy_signs signs out pos ⦃ r => r.1.val = P.length + signs.length ∧
      uvals r.2 = P ++ (signs.val.map (fun s => signWord s.val) ++ R.drop signs.length) ⦄ := by
  have hmax := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hvl : signs.length = signs.val.length := rfl
  have hol : out.length = P.length + R.length := by
    rw [← uvals_length, hout, List.length_append]
  unfold copy_signs
  apply WP.spec_bind (Pₘ := fun o : Slice Std.U64 =>
    uvals o = P ++ (signs.val.map (fun s => signWord s.val) ++ R.drop signs.length))
  · wp_loop copy_signs_loop
      measure (fun st : Slice Std.U64 × Std.Usize => signs.length - st.2.val)
      inv (fun st => st.2.val ≤ signs.length ∧
        uvals st.1 = P ++ ((signs.val.map (fun s => signWord s.val)).take st.2.val ++
          R.drop st.2.val))
    · rintro ⟨s, i⟩ ⟨hi, hs⟩
      dsimp only at hi hs ⊢
      unfold copy_signs_loop.body
      wp_if_lt hlt | hge
      · wp_idx signs i as x hx
        have hsl : s.length = out.length := by
          rw [← uvals_length, hs, hol]
          simp only [List.length_append, List.length_take, List.length_drop, List.length_map]
          omega
        obtain ⟨w, hw, hwv⟩ := PencilSpec.Impl.Array.SpatialRemap.Coords.sign_word_final x
        rw [hw, bind_ok]
        wp_bind (Usize.add_spec (x := pos) (y := i) (by omega)) => j hj
        have hjs : j.val < s.length := by omega
        wp_upd s j w as s1 hs1
        wp_step_i signs i as i1 hi1
        wp_ok
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hs1, uvals_set, hs, hj, hpos, hi1]
        exact splice_step P _ R i.val _ (by simpa using hlt) (by omega)
          (by simp [hx, hwv])
      · wp_ok (by rw [hs, List.take_of_length_le (by simp; omega),
          show i.val = signs.length by omega])
    · simp [hout]
  · intro o ho
    wp_bind (Usize.add_spec (x := pos) (y := Slice.len signs) (by simp; omega)) => j hj
    wp_ok ⟨by simp [hj, hpos], ho⟩


private lemma offset_flatten_length (l : List Std.I128) :
    (l.map (fun o => offsetWords o.val)).flatten.length = 2 * l.length := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.map_cons, List.flatten_cons, List.length_append, ih]
    simp [offsetWords]
    omega

private lemma copy_offsets_spec (offsets : Slice Std.I128) (out : Slice Std.U64) (pos : Std.Usize)
    (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : 2 * offsets.length ≤ R.length) :
    copy_offsets offsets out pos ⦃ r => r.1.val = P.length + 2 * offsets.length ∧
      uvals r.2 = P ++ ((offsets.val.map (fun o => offsetWords o.val)).flatten ++
        R.drop (2 * offsets.length)) ⦄ := by
  have hmax := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hvl : offsets.length = offsets.val.length := rfl
  have hol : out.length = P.length + R.length := by
    rw [← uvals_length, hout, List.length_append]
  have flen := offset_flatten_length
  unfold copy_offsets
  apply WP.spec_bind (Pₘ := fun o : Slice Std.U64 =>
    uvals o = P ++ ((offsets.val.map (fun o => offsetWords o.val)).flatten ++
        R.drop (2 * offsets.length)))
  · wp_loop copy_offsets_loop
      measure (fun st : Slice Std.U64 × Std.Usize => offsets.length - st.2.val)
      inv (fun st => st.2.val ≤ offsets.length ∧
        uvals st.1 = (P ++ ((offsets.val.take st.2.val).map (fun o => offsetWords o.val)).flatten)
          ++ R.drop (2 * st.2.val))
    · rintro ⟨s, i⟩ ⟨hi, hs⟩
      dsimp only at hi hs ⊢
      unfold copy_offsets_loop.body
      wp_if_lt hlt | hge
      · wp_idx offsets i as x hx
        have hsl : s.length = out.length := by
          rw [← uvals_length, hs, hol]
          simp only [List.length_append, flen, List.length_take, List.length_drop]
          omega
        obtain ⟨lo, hi', hw, hwv, -⟩ := offset_words_final x
        rw [hw, bind_ok]
        wp_bind (Usize.mul_spec (x := 2#usize) (y := i) (by simp; omega)) => k hk
        wp_bind (Usize.add_spec (x := pos) (y := k) (by simp at hk; omega)) => j hj
        have hjs : j.val < s.length := by simp at hk; omega
        wp_upd s j lo as s1 hs1
        wp_bind (Usize.add_spec (x := pos) (y := k) (by simp at hk; omega)) => j' hj'
        wp_bind (add_one_val_spec j' (by simp at hk; omega)) => j1 hj1
        have hs1l : s1.length = s.length := by rw [hs1]; simp
        simp at hk
        have hj1s : j1.val < s1.length := by omega
        wp_upd s1 j1 hi' as s2 hs2
        wp_step_i offsets i as i1 hi1
        wp_ok
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        have htake : offsets.val.take i1.val = offsets.val.take i.val ++ [x] := by
          rw [hi1, List.take_add_one, List.getElem?_eq_getElem (by omega), hx]; rfl
        have hA : ((offsets.val.take i.val).map (fun o => offsetWords o.val)).flatten.length =
            2 * i.val := by rw [flen, List.length_take]; omega
        have hRl : 2 * i.val + 2 ≤ R.length := by omega
        rw [hs2, uvals_set, hs1, uvals_set, hs,
          show j.val = (P ++ ((offsets.val.take i.val).map (fun o => offsetWords o.val)).flatten).length
            by simp only [List.length_append, hA]; omega,
          set_mid _ _ _ (by simp; omega),
          show j1.val = (P ++ ((offsets.val.take i.val).map (fun o => offsetWords o.val)).flatten
            ++ [lo.val]).length by simp only [List.length_append, hA, List.length_singleton]; omega,
          set_mid _ _ _ (by simp; omega), htake, List.map_append, List.flatten_append]
        simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil,
          List.append_nil, ← hwv, List.drop_drop, List.append_assoc, List.cons_append,
          List.nil_append, hi1]
        rw [show 2 * (i.val + 1) = 2 * i.val + 1 + 1 by omega]
      · wp_ok (by rw [hs, List.take_of_length_le (by omega),
          show i.val = offsets.length by omega, List.append_assoc])
    · simp [hout]
  · intro o ho
    wp_bind (Usize.mul_spec (x := 2#usize) (y := Slice.len offsets) (by simp; omega)) => k hk
    wp_bind (Usize.add_spec (x := pos) (y := k) (by simp at hk ⊢; omega)) => j hj
    wp_ok ⟨by simp at hk; simp [hj, hpos, hk], ho⟩

private lemma words_parts {N M : ℕ} (c : RemapCall N M) :
    c.words.take c.front.length = c.front ∧
    (c.words.drop (6 + M)).take (2 * N + M) = RemapCall.pencil c.source ∧
    (c.words.drop (6 + M + (2 * N + M))).take (2 * N + M) = RemapCall.pencil c.destination := by
  have hp (p : PencilWords N M) : (RemapCall.pencil p).length = 2 * N + M := by
    simp [RemapCall.pencil]; omega
  refine ⟨by simp [RemapCall.words], ?_, ?_⟩
  · obtain ⟨T, hT⟩ : ∃ T, c.words = ([2, 0x434d0001, 0x3601, N, M, c.ranks] ++ List.ofFn c.grid) ++
        (RemapCall.pencil c.source ++ T) :=
      ⟨_, by simp only [RemapCall.words, RemapCall.front, List.append_assoc]; rfl⟩
    rw [hT, List.drop_left' (by simp; omega), List.take_left' (hp _)]
  · obtain ⟨T, hT⟩ : ∃ T, c.words = (([2, 0x434d0001, 0x3601, N, M, c.ranks] ++
        List.ofFn c.grid) ++ RemapCall.pencil c.source) ++ (RemapCall.pencil c.destination ++ T) :=
      ⟨_, by simp only [RemapCall.words, RemapCall.front, List.append_assoc]; rfl⟩
    rw [hT, List.drop_left' (by simp [hp]; omega), List.take_left' (hp _)]

private lemma header6 (l : List ℕ) (h : 6 ≤ l.length) (a b c d e f : ℕ) :
    ((((((l.set 0 a).set 1 b).set 2 c).set 3 d).set 4 e).set 5 f) =
      [a, b, c, d, e, f] ++ l.drop 6 := by
  match l, h with
  | _ :: _ :: _ :: _ :: _ :: _ :: _, _ => rfl

private lemma cast_u128_val (x : Std.Usize) : (UScalar.cast .U128 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  exact Nat.mod_eq_of_lt (by have := usize_lt_two_pow_64 x; simp; omega)

private lemma u128_bne_iff (x y : Std.U128) : (x != y) = true ↔ x.val ≠ y.val := by
  rw [bne_iff_ne, ne_eq, UScalar.eq_equiv]

private lemma u128_lits : (1#u128).val = 1 ∧ (2#u128).val = 2 ∧ (3#u128).val = 3 ∧
    (6#u128).val = 6 := ⟨rfl, rfl, rfl, rfl⟩

local macro "wp_add128" x:ident h:ident : tactic =>
  `(tactic| (apply WP.spec_bind (U128.add_spec (by (try simp only [cast_u128_val, Slice.len_val, u128_lits]); omega)); intro $x:ident $h:ident; try simp only [cast_u128_val, Slice.len_val, u128_lits] at $h:ident))

private lemma upd_step (s : Slice Std.U64) (j : Std.Usize) (x : Std.U64) (P R : List ℕ)
    (hs : uvals s = P ++ R) (hj : j.val = P.length) (hR : 0 < R.length) :
    uvals (s.set j x) = (P ++ [x.val]) ++ R.drop 1 := by
  rw [uvals_set, hs, hj, set_mid _ _ _ hR]

private lemma usize_lits : (1#usize).val = 1 ∧ (2#usize).val = 2 ∧ (3#usize).val = 3 := by simp

local macro "len_tac" : tactic =>
  `(tactic| ((try simp only [List.length_append, List.length_cons, List.length_nil, List.length_drop,
    List.length_map, vals_length, List.length_singleton, usize_lits, Slice.length] at *); omega))

/-- The slice lengths of a call's inputs, and the length of its words. -/
private lemma call_lengths {N M : ℕ} (c : RemapCall N M)
    (grid sShape sDec sPerm dShape dDec dPerm extra : Slice Std.Usize) (signs : Slice Std.I8)
    (offsets : Slice Std.I128) (size align : Std.Usize) (tyName outName : Slice Std.U8)
    (hgrid : vals grid = List.ofFn c.grid)
    (hsShape : vals sShape = List.ofFn c.source.shape)
    (hsDec : vals sDec = List.ofFn c.source.decomp)
    (hsPerm : vals sPerm = List.ofFn c.source.perm)
    (hdShape : vals dShape = List.ofFn c.destination.shape)
    (hdDec : vals dDec = List.ofFn c.destination.decomp)
    (hdPerm : vals dPerm = List.ofFn c.destination.perm)
    (hextra : vals extra = c.extra)
    (hsigns : signs.val.map (·.val) = List.ofFn c.signs)
    (hoffsets : offsets.val.map (·.val) = List.ofFn c.offsets)
    (helement : c.element = elementWords size.val align.val (tyName.val.map (·.val))
      (outName.val.map (·.val))) :
    grid.length = M ∧ sShape.length = N ∧ sDec.length = M ∧ sPerm.length = N ∧
      dShape.length = N ∧ dDec.length = M ∧ dPerm.length = N ∧ extra.length = c.extra.length ∧
      signs.length = N ∧ offsets.length = N ∧
      c.words.length = 6 + M + 2 * (2 * N + M) + 1 + c.extra.length + N + 2 * N + 3 +
        tyName.length + 1 + outName.length := by
  have hsl' (s : Slice Std.Usize) : s.length = (vals s).length := by simp
  refine ⟨by rw [hsl', hgrid, List.length_ofFn], by rw [hsl', hsShape, List.length_ofFn],
    by rw [hsl', hsDec, List.length_ofFn], by rw [hsl', hsPerm, List.length_ofFn],
    by rw [hsl', hdShape, List.length_ofFn], by rw [hsl', hdDec, List.length_ofFn],
    by rw [hsl', hdPerm, List.length_ofFn], by rw [hsl', hextra], ?_, ?_, ?_⟩
  · show signs.val.length = N
    rw [← List.length_map (f := (·.val)), hsigns, List.length_ofFn]
  · show offsets.val.length = N
    rw [← List.length_map (f := (·.val)), hoffsets, List.length_ofFn]
  · have hfl := flatten_length (fun a => offsetWords (c.offsets a)) (fun _ => rfl)
    have htl : tyName.length = tyName.val.length := rfl
    have hql : outName.length = outName.val.length := rfl
    simp only [RemapCall.words, RemapCall.front, RemapCall.pencil, helement, elementWords,
      List.length_append, List.length_cons, List.length_ofFn, hfl, List.length_nil,
      List.length_map]
    omega

set_option maxHeartbeats 1000000 in
private lemma tail_spec (extra : Slice Std.Usize) (signs : Slice Std.I8)
    (offsets : Slice Std.I128) (size align : Std.Usize) (tyName outName : Slice Std.U8)
    (out13 : Slice Std.U64) (at6 : Std.Usize) (F R : List ℕ) (hs : uvals out13 = F ++ R)
    (hat : at6.val = F.length)
    (hR : R.length = 1 + extra.length + signs.length + 2 * offsets.length + 3 + tyName.length + 1 +
      outName.length) :
    (do
      let out14 ← out13.update at6 (UScalar.cast UScalarTy.U64 extra.len)
      let i48 ← at6 + 1#usize
      let (at7, out15) ← copy_usizes extra out14 i48
      let (at8, out16) ← copy_signs signs out15 at7
      let (at9, out17) ← copy_offsets offsets out16 at8
      let out18 ← out17.update at9 (UScalar.cast UScalarTy.U64 size)
      let i50 ← at9 + 1#usize
      let out19 ← out18.update i50 (UScalar.cast UScalarTy.U64 align)
      let i53 ← at9 + 2#usize
      let out20 ← out19.update i53 (UScalar.cast UScalarTy.U64 tyName.len)
      let i55 ← at9 + 3#usize
      let (at10, out21) ← copy_bytes tyName out20 i55
      let out22 ← out21.update at10 (UScalar.cast UScalarTy.U64 outName.len)
      let i58 ← at10 + 1#usize
      let (_, out23) ← copy_bytes outName out22 i58
      ok (core.result.Result.Ok (), out23) :
        Result (core.result.Result Unit SpatialRemapKernelError × Slice Std.U64))
      ⦃ v => v.1 = .Ok () ∧ uvals v.2 = F ++ ([extra.length] ++ vals extra ++
        signs.val.map (fun s => signWord s.val) ++
        (offsets.val.map (fun o => offsetWords o.val)).flatten ++
        [size.val, align.val, tyName.length] ++ tyName.val.map (·.val) ++ [outName.length] ++
        outName.val.map (·.val)) ⦄ := by
  have hO := Slice.length_ineq out13
  have hol' : out13.length = out13.val.length := rfl
  have htl : tyName.length = tyName.val.length := rfl
  have hql : outName.length = outName.val.length := rfl
  have hsl : signs.length = signs.val.length := rfl
  have hfo : (offsets.val.map (fun o => offsetWords o.val)).flatten.length =
      2 * offsets.length := offset_flatten_length offsets.val
  have hlo (s : Slice Std.U64) (P R : List ℕ) (h : uvals s = P ++ R) :
      s.length = P.length + R.length := by rw [← uvals_length, h, List.length_append]
  have hl13 := hlo _ _ _ hs
  wp_bind (Slice.update_spec out13 at6 _ (by len_tac)) as o14 e14
  have g14 := upd_step out13 at6 (UScalar.cast .U64 (Slice.len extra)) _ _ hs (by len_tac) (by len_tac)
  rw [← e14] at g14
  wp_bind (add_one_val_spec at6 (by len_tac)) => i48 hi48
  wp_bind (copy_usizes_spec extra o14 i48 _ _ g14 (by len_tac) (by len_tac)) as ⟨a8, o15⟩ ⟨ha8, g15⟩
  dsimp only at ha8 g15
  rw [← List.append_assoc] at g15
  wp_bind (copy_signs_spec signs o15 a8 _ _ g15 (by len_tac) (by len_tac)) as ⟨a9, o16⟩ ⟨ha9, g16⟩
  dsimp only at ha9 g16
  rw [← List.append_assoc] at g16
  wp_bind (copy_offsets_spec offsets o16 a9 _ _ g16 (by len_tac) (by len_tac))
    as ⟨a10, o17⟩ ⟨ha10, g17⟩
  dsimp only at ha10 g17
  rw [← List.append_assoc] at g17
  have hl17 := hlo _ _ _ g17
  wp_bind (Slice.update_spec o17 a10 _ (by len_tac)) as o18 e18
  have g18 := upd_step o17 a10 (UScalar.cast .U64 size) _ _ g17 (by len_tac) (by len_tac)
  rw [← e18] at g18
  have hl18 := hlo _ _ _ g18
  wp_bind (Usize.add_spec (x := a10) (y := 1#usize) (by len_tac)) => i50 hi50
  wp_bind (Slice.update_spec o18 i50 _ (by len_tac)) as o19 e19
  have g19 := upd_step o18 i50 (UScalar.cast .U64 align) _ _ g18 (by len_tac) (by len_tac)
  rw [← e19] at g19
  have hl19 := hlo _ _ _ g19
  wp_bind (Usize.add_spec (x := a10) (y := 2#usize) (by len_tac)) => i53 hi53
  wp_bind (Slice.update_spec o19 i53 _ (by len_tac)) as o20 e20
  have g20 := upd_step o19 i53 (UScalar.cast .U64 (Slice.len tyName)) _ _ g19 (by len_tac)
    (by len_tac)
  rw [← e20] at g20
  wp_bind (Usize.add_spec (x := a10) (y := 3#usize) (by len_tac)) => i55 hi55
  wp_bind (copy_bytes_spec tyName o20 i55 _ _ g20 (by len_tac) (by len_tac))
    as ⟨a11, o21⟩ ⟨ha11, g21⟩
  dsimp only at ha11 g21
  rw [← List.append_assoc] at g21
  have hl21 := hlo _ _ _ g21
  wp_bind (Slice.update_spec o21 a11 _ (by len_tac)) as o22 e22
  have g22 := upd_step o21 a11 (UScalar.cast .U64 (Slice.len outName)) _ _ g21 (by len_tac)
    (by len_tac)
  rw [← e22] at g22
  wp_bind (add_one_val_spec a11 (by len_tac)) => i58 hi58
  wp_bind (copy_bytes_spec outName o22 i58 _ _ g22 (by len_tac) (by len_tac))
    as ⟨a12, o23⟩ ⟨-, g23⟩
  dsimp only at g23
  wp_ok
  refine ⟨rfl, ?_⟩
  rw [g23, List.drop_eq_nil_of_le (by len_tac)]
  simp

private lemma writes_spec {N M : ℕ} (c : RemapCall N M) (ranks : Std.Usize)
    (grid sShape sDec sPerm dShape dDec dPerm extra : Slice Std.Usize) (signs : Slice Std.I8)
    (offsets : Slice Std.I128) (size align : Std.Usize) (tyName outName : Slice Std.U8)
    (out : Slice Std.U64)
    (hranks : ranks.val = c.ranks) (hgrid : vals grid = List.ofFn c.grid)
    (hsShape : vals sShape = List.ofFn c.source.shape)
    (hsDec : vals sDec = List.ofFn c.source.decomp)
    (hsPerm : vals sPerm = List.ofFn c.source.perm)
    (hdShape : vals dShape = List.ofFn c.destination.shape)
    (hdDec : vals dDec = List.ofFn c.destination.decomp)
    (hdPerm : vals dPerm = List.ofFn c.destination.perm)
    (hextra : vals extra = c.extra)
    (hsigns : signs.val.map (·.val) = List.ofFn c.signs)
    (hoffsets : offsets.val.map (·.val) = List.ofFn c.offsets)
    (helement : c.element = elementWords size.val align.val (tyName.val.map (·.val))
      (outName.val.map (·.val)))
    (hout : out.length = c.words.length) :
    (do
      let out1 ← out.update 0#usize DESCRIPTOR_SCHEMA
      let out2 ← out1.update 1#usize LAYOUT_COLUMN_MAJOR
      let out3 ← out2.update 2#usize OP_PREPARE
      let out4 ← out3.update 3#usize (UScalar.cast UScalarTy.U64 sShape.len)
      let out5 ← out4.update 4#usize (UScalar.cast UScalarTy.U64 grid.len)
      let out6 ← out5.update 5#usize (UScalar.cast UScalarTy.U64 ranks)
      let («at», out7) ← copy_usizes grid out6 6#usize
      let (at1, out8) ← copy_usizes sShape out7 «at»
      let (at2, out9) ← copy_usizes sDec out8 at1
      let (at3, out10) ← copy_usizes sPerm out9 at2
      let (at4, out11) ← copy_usizes dShape out10 at3
      let (at5, out12) ← copy_usizes dDec out11 at4
      let (at6, out13) ← copy_usizes dPerm out12 at5
      let out14 ← out13.update at6 (UScalar.cast UScalarTy.U64 extra.len)
      let i48 ← at6 + 1#usize
      let (at7, out15) ← copy_usizes extra out14 i48
      let (at8, out16) ← copy_signs signs out15 at7
      let (at9, out17) ← copy_offsets offsets out16 at8
      let out18 ← out17.update at9 (UScalar.cast UScalarTy.U64 size)
      let i50 ← at9 + 1#usize
      let out19 ← out18.update i50 (UScalar.cast UScalarTy.U64 align)
      let i53 ← at9 + 2#usize
      let out20 ← out19.update i53 (UScalar.cast UScalarTy.U64 tyName.len)
      let i55 ← at9 + 3#usize
      let (at10, out21) ← copy_bytes tyName out20 i55
      let out22 ← out21.update at10 (UScalar.cast UScalarTy.U64 outName.len)
      let i58 ← at10 + 1#usize
      let (_, out23) ← copy_bytes outName out22 i58
      ok (core.result.Result.Ok (), out23) :
        Result (core.result.Result Unit SpatialRemapKernelError × Slice Std.U64))
      ⦃ v => v.1 = .Ok () ∧ uvals v.2 = c.words ⦄ := by
  obtain ⟨hgl, hssl, hsdl, hspl, hdsl, hddl, hdpl, hel, hsgl, hofl, hwl⟩ :=
    call_lengths c grid sShape sDec sPerm dShape dDec dPerm extra signs offsets size align tyName
      outName hgrid hsShape hsDec hsPerm hdShape hdDec hdPerm hextra hsigns hoffsets helement
  have htl : tyName.length = tyName.val.length := rfl
  have hql : outName.length = outName.val.length := rfl
  have hfo : (offsets.val.map (fun o => offsetWords o.val)).flatten.length =
      2 * offsets.length := offset_flatten_length offsets.val
  have hO := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hU : (uvals out).length = c.words.length := by rw [uvals_length]; exact hout
  have hl (s : Slice Std.U64) (j : Std.Usize) (x : Std.U64) : (s.set j x).length = s.length := by
    simp [Slice.length]
  have hlo (s : Slice Std.U64) (P R : List ℕ) (h : uvals s = P ++ R) :
      s.length = P.length + R.length := by rw [← uvals_length, h, List.length_append]
  wp_bind (Slice.update_spec out 0#usize _ (by simp; omega)) as o1 e1
  wp_bind (Slice.update_spec o1 1#usize _ (by rw [e1, hl]; simp; omega)) as o2 e2
  wp_bind (Slice.update_spec o2 2#usize _ (by rw [e2, hl, e1, hl]; simp; omega)) as o3 e3
  wp_bind (Slice.update_spec o3 3#usize _ (by rw [e3, hl, e2, hl, e1, hl]; simp; omega)) as o4 e4
  wp_bind (Slice.update_spec o4 4#usize _ (by rw [e4, hl, e3, hl, e2, hl, e1, hl]; simp; omega))
    as o5 e5
  wp_bind (Slice.update_spec o5 5#usize _
    (by rw [e5, hl, e4, hl, e3, hl, e2, hl, e1, hl]; simp; omega)) as o6 e6
  have g6 : uvals o6 = [2, 0x434d0001, 0x3601, N, M, c.ranks] ++ (uvals out).drop 6 := by
    rw [e6, uvals_set, e5, uvals_set, e4, uvals_set, e3, uvals_set, e2, uvals_set, e1, uvals_set]
    simp only [cast_u64_val, Slice.len_val, hssl, hgl, hranks]
    rw [← header6 _ (by omega)]
    simp [DESCRIPTOR_SCHEMA, LAYOUT_COLUMN_MAJOR, OP_PREPARE]
  have hl6 := hlo _ _ _ g6
  simp only [List.length_cons, List.length_nil, List.length_drop, hU] at hl6
  wp_bind (copy_usizes_spec grid o6 6#usize _ _ g6 (by simp) (by len_tac))
    as ⟨a1, o7⟩ ⟨ha1, g7⟩
  dsimp only at ha1 g7
  rw [← List.append_assoc] at g7
  wp_bind (copy_usizes_spec sShape o7 a1 _ _ g7 (by len_tac) (by len_tac))
    as ⟨a2, o8⟩ ⟨ha2, g8⟩
  dsimp only at ha2 g8
  rw [← List.append_assoc] at g8
  wp_bind (copy_usizes_spec sDec o8 a2 _ _ g8 (by len_tac) (by len_tac))
    as ⟨a3, o9⟩ ⟨ha3, g9⟩
  dsimp only at ha3 g9
  rw [← List.append_assoc] at g9
  wp_bind (copy_usizes_spec sPerm o9 a3 _ _ g9 (by len_tac) (by len_tac))
    as ⟨a4, o10⟩ ⟨ha4, g10⟩
  dsimp only at ha4 g10
  rw [← List.append_assoc] at g10
  wp_bind (copy_usizes_spec dShape o10 a4 _ _ g10 (by len_tac) (by len_tac))
    as ⟨a5, o11⟩ ⟨ha5, g11⟩
  dsimp only at ha5 g11
  rw [← List.append_assoc] at g11
  wp_bind (copy_usizes_spec dDec o11 a5 _ _ g11 (by len_tac) (by len_tac))
    as ⟨a6, o12⟩ ⟨ha6, g12⟩
  dsimp only at ha6 g12
  rw [← List.append_assoc] at g12
  wp_bind (copy_usizes_spec dPerm o12 a6 _ _ g12 (by len_tac) (by len_tac))
    as ⟨a7, o13⟩ ⟨ha7, g13⟩
  dsimp only at ha7 g13
  rw [← List.append_assoc] at g13
  refine WP.spec_mono (tail_spec extra signs offsets size align tyName outName o13 a7 _ _ g13
    (by len_tac) (by len_tac)) ?_
  rintro ⟨r, o⟩ ⟨hr, ho⟩
  refine ⟨hr, ho.trans ?_⟩
  have hsw : signs.val.map (fun s => signWord s.val) = List.ofFn fun a => signWord (c.signs a) := by
    have := congrArg (List.map signWord) hsigns
    simpa [List.map_map, List.map_ofFn, Function.comp_def] using this
  have how : offsets.val.map (fun o => offsetWords o.val) =
      List.ofFn fun a => offsetWords (c.offsets a) := by
    have := congrArg (List.map offsetWords) hoffsets
    simpa [List.map_map, List.map_ofFn, Function.comp_def] using this
  rw [hsw, how, hgrid, hsShape, hsDec, hsPerm, hdShape, hdDec, hdPerm, hextra, hel]
  simp [RemapCall.words, RemapCall.front, RemapCall.pencil, helement, elementWords, Slice.length]

set_option maxHeartbeats 1000000 in
/-- `fill_plan_descriptor` on the words of a remap call `c`: with an output of `c.words.length`
words it returns `Ok` and writes `c.words`, whose fixed front is `c.front` and whose two pencil
segments are `RemapCall.pencil` of the source and destination; with any other output length it
returns `StructuralInconsistency` and leaves the output unchanged. -/
theorem fill_plan_descriptor_final {N M : ℕ} (c : RemapCall N M) (ranks : Std.Usize)
    (grid sShape sDec sPerm dShape dDec dPerm extra : Slice Std.Usize) (signs : Slice Std.I8)
    (offsets : Slice Std.I128) (size align : Std.Usize) (tyName outName : Slice Std.U8)
    (out : Slice Std.U64)
    (hranks : ranks.val = c.ranks) (hgrid : vals grid = List.ofFn c.grid)
    (hsShape : vals sShape = List.ofFn c.source.shape)
    (hsDec : vals sDec = List.ofFn c.source.decomp)
    (hsPerm : vals sPerm = List.ofFn c.source.perm)
    (hdShape : vals dShape = List.ofFn c.destination.shape)
    (hdDec : vals dDec = List.ofFn c.destination.decomp)
    (hdPerm : vals dPerm = List.ofFn c.destination.perm)
    (hextra : vals extra = c.extra)
    (hsigns : signs.val.map (·.val) = List.ofFn c.signs)
    (hoffsets : offsets.val.map (·.val) = List.ofFn c.offsets)
    (helement : c.element = elementWords size.val align.val (tyName.val.map (·.val))
      (outName.val.map (·.val))) :
    ∃ r out', fill_plan_descriptor ranks grid sShape sDec sPerm dShape dDec dPerm extra signs
        offsets size align tyName outName out = ok (r, out') ∧
      (out.length = c.words.length →
        r = .Ok () ∧ out'.val.map (·.val) = c.words ∧
        (out'.val.map (·.val)).take c.front.length = c.front ∧
        ((out'.val.map (·.val)).drop (6 + M)).take (2 * N + M) = RemapCall.pencil c.source ∧
        ((out'.val.map (·.val)).drop (6 + M + (2 * N + M))).take (2 * N + M) =
          RemapCall.pencil c.destination) ∧
      (out.length ≠ c.words.length → r = .Err .StructuralInconsistency ∧ out' = out) := by
  obtain ⟨hgl, hssl, hsdl, hspl, hdsl, hddl, hdpl, hel, hsgl, hofl, hwl⟩ :=
    call_lengths c grid sShape sDec sPerm dShape dDec dPerm extra signs offsets size align tyName
      outName hgrid hsShape hsDec hsPerm hdShape hdDec hdPerm hextra hsigns hoffsets helement
  have hb1 := slice_len_le_max grid
  have hb2 := slice_len_le_max sShape
  have hb3 := slice_len_le_max sDec
  have hb4 := slice_len_le_max sPerm
  have hb5 := slice_len_le_max dShape
  have hb6 := slice_len_le_max dDec
  have hb7 := slice_len_le_max dPerm
  have hb8 := slice_len_le_max extra
  have hb9 := slice_len_le_max signs
  have hb10 := slice_len_le_max offsets
  have hb11 := slice_len_le_max tyName
  have hb12 := slice_len_le_max outName
  have hb13 := slice_len_le_max out
  have hmax := usize_max_le
  have hm128 : U128.max = 2 ^ 128 - 1 := by simp [U128.max, U128.numBits]
  apply wp_spec_to_exists2
  unfold fill_plan_descriptor
  simp only [lift, bind_ok]
  wp_add128 a1 h1
  wp_add128 a2 h2
  wp_add128 a3 h3
  wp_add128 a4 h4
  wp_add128 a5 h5
  wp_add128 a6 h6
  wp_add128 a7 h7
  wp_add128 a8 h8
  wp_add128 a9 h9
  wp_add128 a10 h10
  wp_bind (U128.mul_spec (by simp only [cast_u128_val, Slice.len_val, u128_lits]; omega)) => b b1
  simp only [cast_u128_val, Slice.len_val, u128_lits] at b1
  wp_add128 a11 h11
  wp_add128 a12 h12
  wp_add128 a13 h13
  wp_add128 a14 h14
  wp_add128 len hlen
  by_cases hout : out.length = c.words.length
  swap
  · rw [(u128_bne_iff _ _).2 (by rw [cast_u128_val, Slice.len_val]; omega)]
    simp only [↓reduceIte, WP.spec_ok]
    exact ⟨fun h => absurd h hout, fun _ => by simp⟩
  rw [show (len != UScalar.cast .U128 (Slice.len out)) = false by
    rw [Bool.eq_false_iff]; intro h; rw [u128_bne_iff, cast_u128_val, Slice.len_val] at h; omega]
  simp only [Bool.false_eq_true, ↓reduceIte]
  refine WP.spec_mono (writes_spec c ranks grid sShape sDec sPerm dShape dDec dPerm extra signs
    offsets size align tyName outName out hranks hgrid hsShape hsDec hsPerm hdShape hdDec hdPerm
    hextra hsigns hoffsets helement hout) ?_
  rintro ⟨r, o⟩ ⟨hr, ho⟩
  have ho' : o.val.map (·.val) = c.words := ho
  obtain ⟨p1, p2, p3⟩ := words_parts c
  exact ⟨fun _ => ⟨hr, ho', by rw [ho']; exact p1, by rw [ho']; exact p2, by rw [ho']; exact p3⟩,
    fun h => absurd hout h⟩

end PencilSpec.Impl.Array.SpatialRemap.Descriptor
