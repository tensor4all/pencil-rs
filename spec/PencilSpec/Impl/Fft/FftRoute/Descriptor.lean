import Aeneas
import PencilSpec.Algorithm.Fft.PlanBuild
import PencilSpec.Impl.FftRouteKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Fft.FftRoute.Words
import PencilSpec.Impl.Fft.FftRoute.Route

/-! Refinement of `fill_descriptor` of `crates/pencil-fft/src/route_kernel.rs` to the descriptor
words (`WireEntry.DescriptorFields.words`) and to the descriptor of a plan (`PlanBuild.descriptor`),
and the `norm_word` transcription (`glue:foreign-enum`). -/
namespace PencilSpec.Impl.Fft.FftRoute.Descriptor

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Spec.Fft.Dft (R2rKind)
open PencilSpec.Spec.Fft.FftApi (FftNorm R2rNorm)
open PencilSpec.Spec.Fft.DistributedFft (Transform Provider Method)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry (DescriptorFields methodWord)
open PencilSpec.Algorithm.Fft.PlanBuild (Call descriptor kindWord fftNormWord)
open PencilSpec.Algorithm.Fft.PlanRequest (Request)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (orientationOf)
open FftRoute.Route (kernelOrientation)

/-! ## `norm_word` (`glue:foreign-enum`) -/

/-- Transcription of `norm_word` (`crates/pencil-fft/src/distributed/unified.rs`), a `match` on
`tenferro_fft::FftNorm`, which single-file extraction cannot import. -/
def normWordGlue : FftNorm → ℕ
  | .backward => 0
  | .forward => 1
  | .ortho => 2

theorem normWordGlue_fftNormWord_final (norm : FftNorm) : normWordGlue norm = fftNormWord norm := by
  cases norm <;> rfl

/-! ## Descriptor words -/

/-- The word `axis_word` writes for one axis record. -/
def axisWordVal : AxisTransform → ℕ
  | .Untransformed => 0
  | .Fourier => 1
  | .R2r kind => 2 + kind.val
  | .Hartley => 10

/-- The two value words `value_words` writes. -/
def valueWordsVal : Option Orientation → Bool → ℕ × ℕ
  | some .R2c, _ => (2, 1)
  | some .C2r, _ => (1, 2)
  | none, true => (2, 2)
  | none, false => (1, 1)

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

private lemma copy_counts_spec (values : Slice Std.Usize) (out : Slice Std.U64) (pos : Std.Usize)
    (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : values.length ≤ R.length) :
    copy_counts values out pos ⦃ r => r.1.val = P.length + values.length ∧
      uvals r.2 = P ++ (vals values ++ R.drop values.length) ⦄ := by
  have hmax := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hvl : values.length = values.val.length := rfl
  have hol : out.length = P.length + R.length := by
    rw [← uvals_length, hout, List.length_append]
  unfold copy_counts
  apply WP.spec_bind (Pₘ := fun o : Slice Std.U64 =>
    uvals o = P ++ (vals values ++ R.drop values.length))
  · wp_loop copy_counts_loop
      measure (fun st : Slice Std.U64 × Std.Usize => values.length - st.2.val)
      inv (fun st => st.2.val ≤ values.length ∧
        uvals st.1 = P ++ ((vals values).take st.2.val ++ R.drop st.2.val))
    · rintro ⟨s, i⟩ ⟨hi, hs⟩
      dsimp only at hi hs ⊢
      unfold copy_counts_loop.body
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

private lemma axis_word_spec (a : AxisTransform) (h : ∀ kind, a = .R2r kind → kind.val ≤ 7) :
    axis_word a ⦃ w => w.val = axisWordVal a ⦄ := by
  cases a with
  | R2r kind =>
    have hk := h kind rfl
    unfold axis_word
    exact WP.spec_mono (U64.add_spec (by simp [u64_max_eq]; omega))
      (fun _ hw => by simpa [axisWordVal] using hw)
  | _ => simp [axis_word, axisWordVal, WP.spec_ok]

private lemma copy_axis_words_spec (axes : Slice AxisTransform) (out : Slice Std.U64)
    (pos : Std.Usize) (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : axes.length ≤ R.length) (hkinds : ∀ kind, AxisTransform.R2r kind ∈ axes.val → kind.val ≤ 7) :
    copy_axis_words axes out pos ⦃ r => r.1.val = P.length + axes.length ∧
      uvals r.2 = P ++ (axes.val.map axisWordVal ++ R.drop axes.length) ⦄ := by
  have hmax := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hvl : axes.length = axes.val.length := rfl
  have hol : out.length = P.length + R.length := by
    rw [← uvals_length, hout, List.length_append]
  unfold copy_axis_words
  apply WP.spec_bind (Pₘ := fun o : Slice Std.U64 =>
    uvals o = P ++ (axes.val.map axisWordVal ++ R.drop axes.length))
  · wp_loop copy_axis_words_loop
      measure (fun st : Slice Std.U64 × Std.Usize => axes.length - st.2.val)
      inv (fun st => st.2.val ≤ axes.length ∧
        uvals st.1 = P ++ ((axes.val.map axisWordVal).take st.2.val ++ R.drop st.2.val))
    · rintro ⟨s, i⟩ ⟨hi, hs⟩
      dsimp only at hi hs ⊢
      unfold copy_axis_words_loop.body
      wp_if_lt hlt | hge
      · wp_idx axes i as x hx
        have hsl : s.length = out.length := by
          rw [← uvals_length, hs, hol]
          simp only [List.length_append, List.length_take, List.length_drop, List.length_map]
          omega
        wp_bind (axis_word_spec x (fun kind hk => hkinds kind (by rw [← hk, hx]; simp))) => w hw
        wp_bind (Usize.add_spec (x := pos) (y := i) (by omega)) => j hj
        have hjs : j.val < s.length := by omega
        wp_upd s j w as s1 hs1
        wp_step_i axes i as i1 hi1
        wp_ok
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hs1, uvals_set, hs, hj, hpos, hi1]
        exact splice_step P _ R i.val w.val (by simpa using hlt) (by omega)
          (by simp [hx, hw])
      · wp_ok (by rw [hs, List.take_of_length_le (by simp; omega),
          show i.val = axes.length by omega])
    · simp [hout]
  · intro o ho
    wp_bind (Usize.add_spec (x := pos) (y := Slice.len axes) (by simp; omega)) => j hj
    wp_ok ⟨by simp [hj, hpos], ho⟩

private lemma copy_trailing_loop_spec (words : Std.Array Std.U64 11#usize) (out : Slice Std.U64)
    (pos : Std.Usize) (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : 11 ≤ R.length) :
    copy_trailing_loop out pos words 0#usize ⦃ o =>
      uvals o = P ++ (words.val.map (·.val) ++ R.drop 11) ⦄ := by
  have hmax := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hwl : words.val.length = 11 := by simp
  have hol : out.length = P.length + R.length := by
    rw [← uvals_length, hout, List.length_append]
  wp_loop copy_trailing_loop
    measure (fun st : Slice Std.U64 × Std.Usize => 11 - st.2.val)
    inv (fun st => st.2.val ≤ 11 ∧
      uvals st.1 = P ++ ((words.val.map (·.val)).take st.2.val ++ R.drop st.2.val))
  · rintro ⟨s, i⟩ ⟨hi, hs⟩
    dsimp only at hi hs ⊢
    unfold copy_trailing_loop.body
    wp_if_ult hlt | hge
    · have hlt' : i.val < 11 := by simpa using hlt
      wp_bind (Array.index_usize_spec words i (by simp; omega)) => x hx
      have hsl : s.length = out.length := by
        rw [← uvals_length, hs, hol]
        simp only [List.length_append, List.length_take, List.length_drop, List.length_map]
        omega
      wp_bind (Usize.add_spec (x := pos) (y := i) (by omega)) => j hj
      have hjs : j.val < s.length := by omega
      wp_upd s j x as s1 hs1
      wp_add_one i as i1 hi1
      wp_ok
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [hs1, uvals_set, hs, hj, hpos, hi1]
      exact splice_step P _ R i.val x.val (by simp; omega) (by omega) (by simp [hx])
    · have hge' : 11 ≤ i.val := by simpa using hge
      wp_ok (by rw [hs, List.take_of_length_le (by simp; omega), show i.val = 11 by omega])
  · simp [hout]

/-- The eleven words `copy_trailing` writes. -/
private def trailWords (o : DescriptorOptions) : List ℕ :=
  (valueWordsVal o.orientation o.complex).1 :: (valueWordsVal o.orientation o.complex).2 ::
    o.real_axis.val :: o.real_len.val :: o.norm.val :: o.method.val :: o.permute.toNat ::
    (o.backend.val.map (·.val) ++ [o.tag.val])

private lemma list_two {α : Type} (l : List α) (h : l.length = 2) : l = [l[0], l[1]] := by
  match l, h with | [_, _], _ => rfl

private lemma list_three {α : Type} (l : List α) (h : l.length = 3) : l = [l[0], l[1], l[2]] := by
  match l, h with | [_, _, _], _ => rfl

private lemma value_words_eq (o : Option Orientation) (c : Bool) :
    ∃ v, value_words o c = ok v ∧
      v.val.map (·.val) = [(valueWordsVal o c).1, (valueWordsVal o c).2] := by
  rcases o with _ | _ | _ <;> cases c <;> simp [value_words, valueWordsVal, Array.repeat]

private lemma copy_trailing_spec (options : DescriptorOptions) (out : Slice Std.U64)
    (pos : Std.Usize) (P R : List ℕ) (hout : uvals out = P ++ R) (hpos : pos.val = P.length)
    (hlen : 11 ≤ R.length) :
    copy_trailing options out pos ⦃ o => uvals o = P ++ (trailWords options ++ R.drop 11) ⦄ := by
  obtain ⟨v, hv, hvv⟩ := value_words_eq options.orientation options.complex
  rw [list_two v.val (by simp)] at hvv
  simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hvv
  have hb := list_three options.backend.val (by simp)
  unfold copy_trailing
  simp only [hv, bind_ok]
  wp_bind (Array.index_usize_spec _ 0#usize (by simp)) => v0 hv0
  wp_bind (Array.index_usize_spec _ 1#usize (by simp)) => v1 hv1
  simp only [lift, bind_ok]
  have hp : (if options.permute = true then ok 1#u64 else ok 0#u64 : Result Std.U64) =
      ok (if options.permute then 1#u64 else 0#u64) := by cases options.permute <;> rfl
  rw [hp, bind_ok]
  wp_bind (Array.index_usize_spec _ 0#usize (by simp)) => c0 hc0
  wp_bind (Array.index_usize_spec _ 1#usize (by simp)) => c1 hc1
  wp_bind (Array.index_usize_spec _ 2#usize (by simp)) => c2 hc2
  refine WP.spec_mono (copy_trailing_loop_spec _ out pos P R hout hpos hlen) fun o ho => ?_
  rw [ho, trailWords, hb]
  subst hv0 hv1 hc0 hc1 hc2
  simp [hvv]
  cases options.permute <;> rfl

private lemma descriptor_len_spec (n m e : Std.Usize) :
    descriptor_len n m e ⦃ o => match o with
      | none => Usize.max < 2 * n.val + m.val + e.val + 13
      | some len => len.val = 2 * n.val + m.val + e.val + 13 ⦄ := by
  unfold descriptor_len
  wp_checked_add' h1 | a ha hle
  · wp_ok (by omega)
  dsimp only
  wp_checked_add' h2 | b hb hle2
  · wp_ok (by omega)
  dsimp only
  wp_checked_add' h3 | c hc hle3
  · wp_ok (by omega)
  dsimp only
  have hd := Usize.checked_add_bv_spec c 13#usize
  cases hk : Usize.checked_add c 13#usize <;> rw [hk] at hd <;> simp only [WP.spec_ok] <;>
    simp at hd <;> omega

/-- `fill_descriptor` writes the descriptor of the fields its arguments record, in push order, when
there is one axis record per shape extent and `out` has the descriptor length; otherwise it
returns `LengthMismatch` and leaves `out` unchanged. R2R kinds are `R2rKind` discriminants. -/
theorem fill_descriptor_words_final (shape grid extra : Slice Std.Usize) (scalarWidth : Std.Usize)
    (axes : Slice AxisTransform) (options : DescriptorOptions) (out : Slice Std.U64)
    (d : DescriptorFields)
    (hshape : vals shape = d.shape) (hgrid : vals grid = d.grid) (hextra : vals extra = d.extra)
    (hwidth : scalarWidth.val = d.scalarWidth) (haxes : axes.val.map axisWordVal = d.axes)
    (hkinds : ∀ kind, AxisTransform.R2r kind ∈ axes.val → kind.val ≤ 7)
    (hvalues : valueWordsVal options.orientation options.complex = d.values)
    (hrealAxis : options.real_axis.val = d.realAxis) (hrealLen : options.real_len.val = d.realLen)
    (hnorm : options.norm.val = d.norm) (hmethod : options.method.val = methodWord d.method)
    (hpermute : options.permute = d.permute)
    (hbackend : options.backend.val.map (·.val) = d.backend) (htag : options.tag.val = d.tag) :
    ∃ r, fill_descriptor shape grid extra scalarWidth axes options out = ok r ∧
      if axes.length = shape.length ∧
          out.length = 2 * shape.length + grid.length + extra.length + 13 then
        r.1 = .Ok () ∧ r.2.val.map (·.val) = d.words
      else r = (.Err .LengthMismatch, out) := by
  apply wp_spec_to_exists
  have hmaxo := Slice.length_ineq out
  have hol' : out.length = out.val.length := rfl
  have hsl' : shape.length = shape.val.length := rfl
  have hgl' : grid.length = grid.val.length := rfl
  have hel' : extra.length = extra.val.length := rfl
  have hal' : axes.length = axes.val.length := rfl
  unfold fill_descriptor
  by_cases hax : axes.length = shape.length
  swap
  · simp only [slice_len_ne_true hax, ↓reduceIte, WP.spec_ok, hax, false_and]
  simp only [slice_len_eq_false hax, Bool.false_eq_true, ↓reduceIte]
  wp_bind (descriptor_len_spec (Slice.len shape) (Slice.len grid) (Slice.len extra)) => o ho
  rcases o with _ | len
  · simp only [Slice.len_val] at ho
    simp only [WP.spec_ok]
    split_ifs
    omega
  simp only [Slice.len_val] at ho
  by_cases hlen : out.length = 2 * shape.length + grid.length + extra.length + 13
  swap
  · simp only [usize_bne_true (show len.val ≠ (Slice.len out).val by simp; omega), ↓reduceIte,
      WP.spec_ok, hlen, and_false]
  simp only [usize_bne_false (show len.val = (Slice.len out).val by simp; omega),
    Bool.false_eq_true, ↓reduceIte]
  have hR0 : (uvals out).length = 2 * shape.length + grid.length + extra.length + 13 := by
    rw [uvals_length]; exact hlen
  wp_bind (copy_counts_spec shape out 0#usize [] (uvals out) (by simp) (by simp)
    (by rw [hR0]; omega)) as ⟨a1, out1⟩ ⟨ha1, h1⟩
  simp only [List.nil_append, List.length_nil, zero_add] at ha1 h1
  wp_bind (copy_counts_spec grid out1 a1 (vals shape) ((uvals out).drop shape.length) h1
    (by simp [ha1]) (by simp [hR0]; omega)) as ⟨a2, out2⟩ ⟨ha2, h2⟩
  simp only [vals_length] at ha2
  rw [← List.append_assoc] at h2
  have hl2 : out2.length = out.length := by
    rw [← uvals_length, h2, ← uvals_length out]; simp; omega
  simp only [lift, bind_ok]
  have ha2s : a2.val < out2.length := by omega
  wp_upd out2 a2 (UScalar.cast .U64 (Slice.len extra)) as out3 h3
  have h3' : uvals out3 = (vals shape ++ vals grid ++ [extra.length]) ++
      (((uvals out).drop shape.length).drop grid.length).drop 1 := by
    rw [h3, uvals_set, h2, cast_u64_val, Slice.len_val,
      show a2.val = (vals shape ++ vals grid).length by simp [ha2], set_mid _ _ _ (by simp; omega)]
  have hl3 : out3.length = out.length := by
    rw [← uvals_length, h3', ← uvals_length out]; simp; omega
  wp_add_one a2 as a3 ha3
  wp_bind (copy_counts_spec extra out3 a3 _ _ h3' (by simp [ha3, ha2]; omega)
    (by simp [hR0]; omega)) as ⟨a4, out4⟩ ⟨ha4, h4⟩
  rw [← List.append_assoc] at h4
  have hl4 : out4.length = out.length := by
    rw [← uvals_length, h4, ← uvals_length out]; simp; omega
  simp only [List.length_append, vals_length, List.length_singleton] at ha4
  have ha4s : a4.val < out4.length := by omega
  wp_upd out4 a4 (UScalar.cast .U64 scalarWidth) as out5 h5
  have h5' : uvals out5 = (vals shape ++ vals grid ++ [extra.length] ++ vals extra ++
      [scalarWidth.val]) ++
      (((((uvals out).drop shape.length).drop grid.length).drop 1).drop extra.length).drop 1 := by
    rw [h5, uvals_set, h4, cast_u64_val,
      show a4.val = (vals shape ++ vals grid ++ [extra.length] ++ vals extra).length by
        simp only [List.length_append, vals_length, List.length_singleton]; omega,
      set_mid _ _ _ (by simp; omega)]
  have hl5 : out5.length = out.length := by
    rw [← uvals_length, h5', ← uvals_length out]; simp; omega
  wp_add_one a4 as a5 ha5
  wp_bind (copy_axis_words_spec axes out5 a5 _ _ h5' (by simp [ha5, ha4]; omega)
    (by simp [hR0]; omega) hkinds) as ⟨a6, out6⟩ ⟨ha6, h6⟩
  rw [← List.append_assoc] at h6
  wp_bind (copy_trailing_spec options out6 a6 _ _ h6 (by simp [ha6]; omega)
    (by simp [hR0]; omega)) => out7 h7
  wp_ok
  split_ifs with hc
  swap
  · exact absurd ⟨hax, hlen⟩ hc
  refine ⟨rfl, ?_⟩
  show uvals out7 = d.words
  rw [h7, List.drop_eq_nil_of_le (by simp [hR0]; omega)]
  simp [DescriptorFields.words, trailWords, ← hshape, ← hgrid, ← hextra, ← hwidth, ← haxes,
    ← hvalues, ← hrealAxis, ← hrealLen, ← hnorm, ← hmethod, ← hpermute, ← hbackend, ← htag]

/-! ## The descriptor of a plan -/

/-- `kind as u64`: the `R2rKind` discriminant, `kindWord` (`trusted:tenferro`). -/
def kindU64 (kind : R2rKind) : Std.U64 :=
  UScalar.ofNat (kindWord kind) (by cases kind <;> decide)

/-- The axis record `build_descriptor` passes for axis `a`: `Fourier` on a selected axis of an FFT
request (its mask), and the R2R kind or `Hartley` on a selected axis of an R2R or DHT request. -/
def axisRecord {N : ℕ} (q : Request N) (a : Fin N) : AxisTransform :=
  if a ∈ q.listed then
    match q.transform with
    | .r2r kind _ => .R2r (kindU64 (kind a))
    | .dht _ => .Hartley
    | _ => .Fourier
  else .Untransformed

/-- The norm word `build_descriptor` passes: `norm_word` of an FFT request, and
`u64::from(norm == R2rNorm::Inverse)` of an R2R or DHT request. -/
def normWordOf {N : ℕ} : Transform N → ℕ
  | .c2c norm | .r2c _ norm | .c2r _ norm => normWordGlue norm
  | .r2r _ norm | .dht norm => if norm = .inverse then 1 else 0

private lemma fill_descriptor_descriptor_spec {N M : ℕ} (c : Call N M) (q : Request N) (b : Provider)
    (shape grid extra : Slice Std.Usize) (scalarWidth : Std.Usize) (axes : Slice AxisTransform)
    (complex : Bool) (realAxis realLen : Std.Usize) (norm : Std.U64) (spec : BackendSpec)
    (tag : Std.U64) (out : Slice Std.U64)
    (hshape : vals shape = List.ofFn c.input.globalShape) (hgrid : vals grid = List.ofFn c.input.parts)
    (hextra : vals extra = c.extra) (hwidth : scalarWidth.val = c.scalarWidth)
    (haxes : axes.val = List.ofFn (axisRecord q))
    (hcomplex : complex = match q.transform with
      | .r2r .. | .dht _ => c.complexValues
      | _ => false)
    (hrealAxis : realAxis.val = match q.transform.realAxis with
      | some a => a.val
      | none => 0)
    (hrealLen : realLen.val = match q.transform.realAxis with
      | some a => q.full a
      | none => 0)
    (hnorm : norm.val = normWordOf q.transform) (hspec : Words.SpecOf spec b)
    (htag : tag.val = 0x0000120011001100) (hout : out.length = 2 * N + M + c.extra.length + 13) :
    ∃ method backend r, method_word (decide (c.method = .pointToPoint)) = ok method ∧
      backend_words spec = ok backend ∧
      fill_descriptor shape grid extra scalarWidth axes
        ⟨kernelOrientation (orientationOf q.transform), complex, realAxis, realLen, norm, method,
          c.permuteDims, backend, tag⟩ out = ok r ∧
      r.1 = .Ok () ∧ r.2.val.map (·.val) = (descriptor c q b).words := by
  have hk : ∀ kind : R2rKind, (kindU64 kind).val = kindWord kind := by
    intro kind; cases kind <;> rfl
  obtain ⟨method, hm, hmv⟩ := Words.method_word_methodWord_final c.method
  obtain ⟨backend, hb, -, hbv⟩ := Words.backend_words_backendWords_final spec
  have haxes' : axes.val.map axisWordVal = (descriptor c q b).axes := by
    rw [haxes, List.map_ofFn]
    simp only [descriptor]
    congr 1; funext a
    simp only [Function.comp, axisRecord]
    split_ifs
    · cases q.transform <;> simp [axisWordVal, hk]
    · rfl
  have hkinds : ∀ kind, AxisTransform.R2r kind ∈ axes.val → kind.val ≤ 7 := by
    intro kind hmem
    rw [haxes, List.mem_ofFn] at hmem
    obtain ⟨a, ha⟩ := hmem
    simp only [axisRecord] at ha
    split_ifs at ha
    · cases ht : q.transform with
      | r2r kinds _ =>
        rw [ht] at ha
        cases ha
        rw [hk]; cases kinds a <;> decide
      | _ => rw [ht] at ha; cases ha
  have hvalues : valueWordsVal (kernelOrientation (orientationOf q.transform)) complex =
      (descriptor c q b).values := by
    subst hcomplex
    simp only [descriptor]
    cases q.transform <;> simp [valueWordsVal, kernelOrientation, orientationOf] <;>
      cases c.complexValues <;> rfl
  have hnorm' : norm.val = (descriptor c q b).norm := by
    rw [hnorm]
    simp only [descriptor]
    cases q.transform <;> simp [normWordOf, normWordGlue_fftNormWord_final]
  obtain ⟨r, hr, hres⟩ := fill_descriptor_words_final shape grid extra scalarWidth axes
    ⟨kernelOrientation (orientationOf q.transform), complex, realAxis, realLen, norm, method,
      c.permuteDims, backend, tag⟩ out (descriptor c q b) hshape hgrid hextra hwidth haxes'
    hkinds hvalues hrealAxis hrealLen hnorm' hmv rfl (hbv b hspec) htag
  refine ⟨method, backend, r, hm, hb, hr, ?_⟩
  have hsl : shape.length = N := by rw [← vals_length, hshape, List.length_ofFn]
  have hgl : grid.length = M := by rw [← vals_length, hgrid, List.length_ofFn]
  have hel : extra.length = c.extra.length := by rw [← vals_length, hextra]
  have hal : axes.length = N := by
    show axes.val.length = N
    rw [haxes, List.length_ofFn]
  split_ifs at hres with hc
  · exact hres
  · exact absurd ⟨by rw [hal, hsl], by rw [hout, hsl, hgl, hel]⟩ hc

/-- `build_descriptor`: `descriptor_len` of `N`, `M` and the extra rank is the descriptor length;
on the `vec![0; len]` buffer, the method word (`TransposeMethod::descriptor_word`), the backend
words (`BackendSpec::words`) and `fill_descriptor` on the plan's shape, process grid, extra shape,
scalar width, axis records, real axis and length, norm word, permutation flag and revision tag give
the descriptor of the call. -/
theorem fill_descriptor_descriptor_final {N M : ℕ} (c : Call N M) (q : Request N) (b : Provider)
    (n m extraRank : Std.Usize) (shape grid extra : Slice Std.Usize) (scalarWidth : Std.Usize)
    (axes : Slice AxisTransform) (complex : Bool) (realAxis realLen : Std.Usize) (norm : Std.U64)
    (spec : BackendSpec) (tag : Std.U64)
    (hn : n.val = N) (hm : m.val = M) (hrank : extraRank.val = c.extra.length)
    (hfit : 2 * N + M + c.extra.length + 13 ≤ Usize.max)
    (hshape : vals shape = List.ofFn c.input.globalShape) (hgrid : vals grid = List.ofFn c.input.parts)
    (hextra : vals extra = c.extra) (hwidth : scalarWidth.val = c.scalarWidth)
    (haxes : axes.val = List.ofFn (axisRecord q))
    (hcomplex : complex = match q.transform with
      | .r2r .. | .dht _ => c.complexValues
      | _ => false)
    (hrealAxis : realAxis.val = match q.transform.realAxis with
      | some a => a.val
      | none => 0)
    (hrealLen : realLen.val = match q.transform.realAxis with
      | some a => q.full a
      | none => 0)
    (hnorm : norm.val = normWordOf q.transform) (hspec : Words.SpecOf spec b)
    (htag : tag.val = 0x0000120011001100) :
    ∃ len, descriptor_len n m extraRank = ok (some len) ∧
      len.val = 2 * N + M + c.extra.length + 13 ∧
      ∀ out : Slice Std.U64, out.length = len.val →
        ∃ method backend r, method_word (decide (c.method = .pointToPoint)) = ok method ∧
          backend_words spec = ok backend ∧
          fill_descriptor shape grid extra scalarWidth axes
            ⟨kernelOrientation (orientationOf q.transform), complex, realAxis, realLen, norm, method,
              c.permuteDims, backend, tag⟩ out = ok r ∧
          r.1 = .Ok () ∧ r.2.val.map (·.val) = (descriptor c q b).words := by
  obtain ⟨o, ho, hlen⟩ := wp_spec_to_exists (descriptor_len_spec n m extraRank)
  cases o with
  | none => simp only at hlen; omega
  | some len =>
    simp only at hlen
    refine ⟨len, ho, by omega, fun out hout => ?_⟩
    exact fill_descriptor_descriptor_spec c q b shape grid extra scalarWidth axes complex realAxis
      realLen norm spec tag out hshape hgrid hextra hwidth haxes hcomplex hrealAxis hrealLen hnorm
      hspec htag (by omega)

/-- The constructor's fixed `Pencil` arrays (shape and decomposition) and the
`ExtraShape` slice fit Rust's signed object-size limit, separately. Even two
copies of the shape count plus the grid, extra rank and 13 fields fit `usize`. -/
lemma descriptor_len_storage_fit (n m extra : Nat)
    (pencil : (n + m) * (System.Platform.numBits / 8) ≤ Isize.max.toNat)
    (extras : extra * (System.Platform.numBits / 8) ≤ Isize.max.toNat) :
    2 * n + m + extra + 13 ≤ Usize.max := by
  rw [usize_max_eq]
  rcases System.Platform.numBits_eq with h | h <;>
    simp [Isize.max, Isize.numBits, h] at pencil extras ⊢ <;> omega

lemma descriptor_len_fit (n m extra : Std.Usize)
    (fit : 2 * n.val + m.val + extra.val + 13 ≤ Usize.max) :
    ∃ len, descriptor_len n m extra = ok (some len) ∧
      len.val = 2 * n.val + m.val + extra.val + 13 := by
  obtain ⟨out, hr, h⟩ := wp_spec_to_exists (descriptor_len_spec n m extra)
  cases out with
  | none => simp only at h; omega
  | some len => exact ⟨len, hr, h⟩

end PencilSpec.Impl.Fft.FftRoute.Descriptor
