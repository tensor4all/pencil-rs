import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement

/-!
# MPI byte subarray: `mpi_protocol_kernel::{mpi_subarray_words, subarray_empty}`
Connects `format::native_subarray` and `mpi_io::build_layout` (32/64-bit `usize`,
panic/overflow-free `ok`) to `Algorithm.Io.IoFormat.{mpiSubarrayDims, mpiSubarrayLocal,
mpiSubarrayStarts, buildMpiLayout}`.
-/

namespace PencilSpec.Impl.Io.MpiSubarrayRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.MpiProtocolKernel PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Io.IoCommon PencilSpec.Impl.Io.MpiProtocolKernelRefinement

/-- The first subarray word above `c_int` (`PublicMpiByteLimit`) in `mpi_subarray_words`'s order:
per native position its global, local and start word, then the element width. `dims`, `locals`
and `starts` are the native-order words without the element byte axis. -/
def subarrayCheck (dims locals starts : List ℕ) (width : ℕ) :
    core.result.Result Unit SubarrayWordError :=
  match (dims.zip (locals.zip starts)).find? fun t =>
      ¬ (t.1 ≤ PublicMpiByteLimit ∧ t.2.1 ≤ PublicMpiByteLimit ∧ t.2.2 ≤ PublicMpiByteLimit) with
  | some (g, l, _) =>
    .Err (if PublicMpiByteLimit < g then .GlobalDimension
      else if PublicMpiByteLimit < l then .LocalDimension else .Start)
  | none => if PublicMpiByteLimit < width then .Err .ElementWidth else .Ok ()

/-- The `c_int` words of an `i32` slice as integers, so a negative word is visible. -/
private abbrev ints (l : List ℕ) : List ℤ := l.map (↑)

private lemma cint_ok {v : Std.Usize} (h : v.val ≤ PublicMpiByteLimit) :
    ∃ w : Std.I32, checked_mpi_c_int v = ok (.Ok w) ∧ w.val = (v.val : ℤ) := by
  obtain ⟨r, hr, hv⟩ := checked_mpi_c_int_spec v
  simp only [show v.val ≤ 2 ^ 31 - 1 from h, ↓reduceIte] at hv
  cases r with
  | Ok w => exact ⟨w, hr, by simpa [resultVal] using hv⟩
  | Err e => simp [resultVal] at hv

private lemma cint_err {v : Std.Usize} (h : PublicMpiByteLimit < v.val) :
    ∃ e, checked_mpi_c_int v = ok (.Err e) := by
  obtain ⟨r, hr, hv⟩ := checked_mpi_c_int_spec v
  simp only [show ¬ v.val ≤ 2 ^ 31 - 1 from Nat.not_le.2 h, ↓reduceIte] at hv
  cases r with
  | Ok w => simp [resultVal] at hv
  | Err e => exact ⟨e, hr⟩

private lemma check_cons (a b c : ℕ) (xs ys zs : List ℕ) (w : ℕ) :
    subarrayCheck (a :: xs) (b :: ys) (c :: zs) w =
      if a ≤ PublicMpiByteLimit ∧ b ≤ PublicMpiByteLimit ∧ c ≤ PublicMpiByteLimit then
        subarrayCheck xs ys zs w
      else .Err (if PublicMpiByteLimit < a then .GlobalDimension
        else if PublicMpiByteLimit < b then .LocalDimension else .Start) := by
  unfold subarrayCheck
  simp only [List.zip_cons_cons, List.find?_cons]
  split_ifs <;> simp_all <;> split_ifs <;> first | rfl | omega

private lemma check_nil (w : ℕ) : subarrayCheck [] [] [] w =
    if PublicMpiByteLimit < w then .Err .ElementWidth else .Ok () := rfl

private lemma rev_drop (l : List ℕ) (pos : ℕ) (h : pos < l.length) :
    l.reverse.drop pos = l[l.length - 1 - pos] :: l.reverse.drop (pos + 1) := by
  rw [List.drop_eq_getElem_cons (by simpa using h), List.getElem_reverse]

private lemma rev_drop_left (A B : List ℕ) (pos j : ℕ) (hj : j < A.length)
    (h : A.length + B.length - 1 - pos = j) (hp : pos < A.length + B.length) :
    (A ++ B).reverse.drop pos = A[j] :: (A ++ B).reverse.drop (pos + 1) := by
  rw [rev_drop _ _ (by simpa using hp)]
  simp only [List.length_append, h, List.getElem_append_left hj]

private lemma rev_drop_right (A B : List ℕ) (pos j : ℕ) (hj : j < B.length)
    (h : A.length + B.length - 1 - pos = A.length + j) (hp : pos < A.length + B.length) :
    (A ++ B).reverse.drop pos = B[j] :: (A ++ B).reverse.drop (pos + 1) := by
  rw [rev_drop _ _ (by simpa using hp)]
  simp only [List.length_append, h, List.getElem_append_right (Nat.le_add_right _ _),
    Nat.add_sub_cancel_left]

private lemma take_set {α : Type} (l : List α) (k : ℕ) (x : α) (hk : k < l.length) :
    (l.set k x).take (k + 1) = l.take k ++ [x] := by
  simp [List.take_add_one, hk, List.take_set, List.set_eq_of_length_le]

private lemma set_last {α : Type} (l : List α) (k : ℕ) (x : α) (h : l.length = k + 1) :
    l.set k x = l.take k ++ [x] := by
  rw [← take_set l k x (by omega), List.take_of_length_le (by simp; omega)]

private theorem words_loop (global extra «local» starts : Slice Std.Usize)
    (width spatial total : Std.Usize)
    (hlocal : «local».length = global.length) (hstarts : starts.length = global.length)
    (hsp : spatial.val = global.length) (htot : total.val = global.length + extra.length) :
    ∀ k (pos : Std.Usize) (go lo so : Slice Std.I32), total.val - pos.val = k →
      pos.val ≤ total.val → go.length = total.val + 1 → lo.length = total.val + 1 →
      so.length = total.val + 1 →
      mpi_subarray_words_loop global extra «local» starts width go lo so spatial total pos ⦃ x =>
        x.1 = subarrayCheck ((vals global ++ vals extra).reverse.drop pos.val)
          ((vals «local» ++ vals extra).reverse.drop pos.val)
          ((vals starts ++ List.replicate extra.length 0).reverse.drop pos.val) width.val ∧
        (x.1 = .Ok () →
          ivals x.2.1 = (ivals go).take pos.val ++
            ints ((vals global ++ vals extra).reverse.drop pos.val ++ [width.val]) ∧
          ivals x.2.2.1 = (ivals lo).take pos.val ++
            ints ((vals «local» ++ vals extra).reverse.drop pos.val ++ [width.val]) ∧
          ivals x.2.2.2 = (ivals so).take pos.val ++
            ints ((vals starts ++ List.replicate extra.length 0).reverse.drop pos.val ++ [0])) ⦄ := by
  intro k
  induction k with
  | zero =>
    intro pos go lo so hk hle hgo hlo hso
    have hpos : pos.val = total.val := by omega
    rw [mpi_subarray_words_loop]; apply loop_step
    simp only [mpi_subarray_words_loop.body, show ¬ pos < total by scalar_tac, ↓reduceIte]
    have hd : ∀ l : List ℕ, l.length = total.val → l.reverse.drop pos.val = [] :=
      fun l hl => by simp [hpos, hl]
    rw [hd _ (by rw [List.length_append, vals_length, vals_length]; omega),
      hd _ (by rw [List.length_append, vals_length, vals_length]; omega),
      hd _ (by rw [List.length_append, vals_length, List.length_replicate]; omega), check_nil]
    by_cases hw : width.val ≤ PublicMpiByteLimit
    · obtain ⟨w, hw', hwv⟩ := cint_ok hw
      rw [hw', bind_ok]
      simp only [slice_update_ok _ total _ (show total.val < go.length by omega),
        slice_update_ok _ total _ (show total.val < lo.length by omega),
        slice_update_ok _ total _ (show total.val < so.length by omega), bind_ok, WP.spec_ok,
        ivals_set, Nat.not_lt.2 hw, ↓reduceIte, true_and, forall_const, hwv, hpos,
        ints, List.map_cons, List.map_nil, List.nil_append]
      refine ⟨set_last _ _ _ ?_, set_last _ _ _ ?_, set_last _ _ _ ?_⟩ <;> simp <;> omega
    · obtain ⟨e, he⟩ := cint_err (Nat.lt_of_not_le hw)
      rw [he, bind_ok]
      simp [WP.spec_ok, Nat.lt_of_not_le hw]
  | succ k ih =>
    intro pos go lo so hk hle hgo hlo hso
    have hlt : pos.val < total.val := by omega
    rw [mpi_subarray_words_loop]; apply loop_step
    simp only [mpi_subarray_words_loop.body, show pos < total from hlt, ↓reduceIte]
    step as ⟨i, hi⟩
    step as ⟨logical, hlog⟩
    have hn : (vals global).length + (vals extra).length = total.val := by
      rw [vals_length, vals_length]; omega
    refine WP.spec_bind (Pₘ := fun x : Std.Usize × Std.Usize × Std.Usize =>
      (vals global ++ vals extra).reverse.drop pos.val =
          x.1.val :: (vals global ++ vals extra).reverse.drop (pos.val + 1) ∧
      (vals «local» ++ vals extra).reverse.drop pos.val =
          x.2.1.val :: (vals «local» ++ vals extra).reverse.drop (pos.val + 1) ∧
      (vals starts ++ List.replicate extra.length 0).reverse.drop pos.val =
          x.2.2.val :: (vals starts ++ List.replicate extra.length 0).reverse.drop (pos.val + 1))
      ?_ ?_
    · split
      · step as ⟨gx, hgx⟩
        step as ⟨lx, hlx⟩
        step as ⟨sx, hsx⟩
        refine ⟨?_, ?_, ?_⟩
        · rw [rev_drop_left _ _ pos logical (by simp; scalar_tac) (by omega) (by omega)]
          simp [vals, hgx]
        · rw [rev_drop_left _ _ pos logical (by simp; scalar_tac)
            (by rw [vals_length] at hn ⊢; omega) (by rw [vals_length] at hn ⊢; omega)]
          simp [vals, hlx]
        · rw [rev_drop_left _ _ pos logical (by simp; scalar_tac)
            (by rw [vals_length, List.length_replicate, hstarts]; omega)
            (by rw [vals_length, List.length_replicate, hstarts]; omega)]
          simp [vals, hsx]
      · step as ⟨j, hj⟩
        step as ⟨ex, hex⟩
        refine ⟨?_, ?_, ?_⟩
        · rw [rev_drop_right _ _ pos j (by simp; scalar_tac)
            (by simp only [vals_length] at hn ⊢; omega) (by omega)]
          simp [vals, hex]
        · rw [rev_drop_right _ _ pos j (by simp; scalar_tac)
            (by simp only [vals_length] at hn ⊢; omega) (by simp only [vals_length] at hn ⊢; omega)]
          simp [vals, hex]
        · rw [rev_drop_right _ _ pos j (by simp; scalar_tac)
            (by rw [vals_length, List.length_replicate, hstarts]; omega)
            (by rw [vals_length, List.length_replicate, hstarts]; omega)]
          simp
    · rintro ⟨gx, lx, sx⟩ ⟨hgd, hld, hsd⟩
      simp only [uncurry] at hgd hld hsd ⊢
      rw [hgd, hld, hsd, check_cons]
      by_cases h1 : gx.val ≤ PublicMpiByteLimit
      · obtain ⟨w1, e1, v1⟩ := cint_ok h1
        simp only [e1, bind_ok]
        by_cases h2 : lx.val ≤ PublicMpiByteLimit
        · obtain ⟨w2, e2, v2⟩ := cint_ok h2
          simp only [e2, bind_ok]
          by_cases h3 : sx.val ≤ PublicMpiByteLimit
          · obtain ⟨w3, e3, v3⟩ := cint_ok h3
            simp only [e3, bind_ok, slice_update_ok _ pos _ (show pos.val < go.length by omega),
              slice_update_ok _ pos _ (show pos.val < lo.length by omega),
              slice_update_ok _ pos _ (show pos.val < so.length by omega)]
            step as ⟨pos1, hpos1⟩
            simp only [h1, h2, h3, and_self, ↓reduceIte]
            refine WP.spec_mono (ih pos1 _ _ _ (by omega) (by omega) (by simp [hgo])
              (by simp [hlo]) (by simp [hso])) ?_
            rintro ⟨r, g', l', s'⟩ ⟨hr, hout⟩
            refine ⟨by simpa [hpos1] using hr, fun hok => ?_⟩
            obtain ⟨o1, o2, o3⟩ := hout hok
            simp only [hpos1, ivals_set] at o1 o2 o3
            rw [take_set (ivals go) pos.val _ (by rw [ivals_length]; omega)] at o1
            rw [take_set (ivals lo) pos.val _ (by rw [ivals_length]; omega)] at o2
            rw [take_set (ivals so) pos.val _ (by rw [ivals_length]; omega)] at o3
            refine ⟨?_, ?_, ?_⟩ <;> simp_all
          · obtain ⟨e, e3⟩ := cint_err (Nat.lt_of_not_le h3)
            simp [e3, WP.spec_ok, h1, h2, h3, Nat.not_lt.2 h1, Nat.not_lt.2 h2]
        · obtain ⟨e, e2⟩ := cint_err (Nat.lt_of_not_le h2)
          simp [e2, WP.spec_ok, h1, h2, Nat.not_lt.2 h1, Nat.lt_of_not_le h2]
      · obtain ⟨e, e1⟩ := cint_err (Nat.lt_of_not_le h1)
        simp [e1, WP.spec_ok, h1, Nat.lt_of_not_le h1]

/-- `format::native_subarray` (`mpi_subarray_words` into the three `rank`-word buffers the wrapper
reserves, then the starts it copies from the ranges): the result is `subarrayCheck` of the
native-order words, and on success the buffers hold exactly `mpiSubarrayDims`, `mpiSubarrayLocal`
and `mpiSubarrayStarts` as `c_int` words. The `∀` over the buffers is the reservation-success scope
of the three `try_vec_zeroed(rank)` calls; an `AllocationFailed` exit returns before the starts are
copied (`allocation`). -/
theorem mpiSubarray_final (global extra «local» : Slice Std.Usize) (width : Std.Usize)
    (hlocal : «local».length = global.length) :
    ∀ global_out local_out starts_out : Slice Std.I32,
      global_out.length = global.length + extra.length + 1 →
      local_out.length = global.length + extra.length + 1 →
      starts_out.length = global.length + extra.length + 1 →
    ∀ starts : Slice Std.Usize, starts.length = global.length →
    ∃ (r : core.result.Result Unit SubarrayWordError) (g' l' s' : Slice Std.I32),
      mpi_subarray_words global extra «local» starts width global_out local_out starts_out =
        ok (r, g', l', s') ∧
      r = subarrayCheck (vals global ++ vals extra).reverse (vals «local» ++ vals extra).reverse
        (vals starts ++ List.replicate extra.length 0).reverse width.val ∧
      (r = .Ok () →
        ivals g' = (mpiSubarrayDims (vals global) (vals extra) width.val).map (↑) ∧
        ivals l' = (mpiSubarrayLocal (vals «local») (vals extra) width.val).map (↑) ∧
        ivals s' = (mpiSubarrayStarts (vals starts) extra.length).map (↑)) := by
  intro global_out local_out starts_out hg hl hs starts hstarts
  have hmax := slice_len_le_max global_out
  have h : mpi_subarray_words global extra «local» starts width global_out local_out starts_out ⦃ x =>
      x.1 = subarrayCheck (vals global ++ vals extra).reverse (vals «local» ++ vals extra).reverse
        (vals starts ++ List.replicate extra.length 0).reverse width.val ∧
      (x.1 = .Ok () →
        ivals x.2.1 = (mpiSubarrayDims (vals global) (vals extra) width.val).map (↑) ∧
        ivals x.2.2.1 = (mpiSubarrayLocal (vals «local») (vals extra) width.val).map (↑) ∧
        ivals x.2.2.2 = (mpiSubarrayStarts (vals starts) extra.length).map (↑)) ⦄ := by
    unfold mpi_subarray_words
    step as ⟨total, htot⟩
    refine WP.spec_mono (words_loop global extra «local» starts width _ total hlocal hstarts
      (by simp) (by simpa using htot) _ 0#usize _ _ _ rfl (by simp) (by simp [htot]; omega)
      (by simp [htot]; omega) (by simp [htot]; omega)) ?_
    rintro ⟨r, g', l', s'⟩ ⟨hr, hout⟩
    simp only [show (0#usize : Std.Usize).val = 0 from rfl, List.drop_zero, List.take_zero,
      List.nil_append] at hr hout
    exact ⟨hr, hout⟩
  obtain ⟨⟨r, g', l', s'⟩, he, hp⟩ := wp_spec_to_exists h
  exact ⟨r, g', l', s', he, hp⟩

private lemma check_ok_iff (w : ℕ) : ∀ (d l s : List ℕ), l.length = d.length → s.length = d.length →
    (subarrayCheck d l s w = .Ok () ↔
      (d ++ [w] ++ (l ++ [w]) ++ (s ++ [0])).all (· ≤ PublicMpiByteLimit) = true)
  | [], [], [], _, _ => by
    rw [check_nil]; split_ifs <;> simp_all
  | a :: d, b :: l, c :: s, h1, h2 => by
    have ih := check_ok_iff w d l s (by simpa using h1) (by simpa using h2)
    simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_eq_true,
      decide_eq_true_eq, Bool.and_true] at ih ⊢
    rw [check_cons]
    split_ifs with h <;> simp_all

private lemma empty_loop (extra : Slice Std.Usize) : ∀ k (axis : Std.Usize),
    extra.length - axis.val = k → axis.val ≤ extra.length →
    subarray_empty_loop extra axis ⦃ b => b = decide (0 ∈ (vals extra).drop axis.val) ⦄ := by
  intro k
  induction k with
  | zero =>
    intro axis hk hle
    rw [subarray_empty_loop]; apply loop_step
    simp only [subarray_empty_loop.body, show ¬ axis < Slice.len extra by scalar_tac, ↓reduceIte,
      WP.spec_ok]
    simp [List.drop_of_length_le (show (vals extra).length ≤ axis.val by rw [vals_length]; omega)]
  | succ k ih =>
    intro axis hk hle
    rw [subarray_empty_loop]; apply loop_step
    simp only [subarray_empty_loop.body, show axis < Slice.len extra by scalar_tac, ↓reduceIte]
    step as ⟨x, hx⟩
    rw [vals_drop extra axis.val (by omega)]
    split
    · rename_i h0
      subst hx
      simp [WP.spec_ok, h0]
    · step as ⟨a1, ha1⟩
      refine WP.spec_mono (ih a1 (by omega) (by omega)) ?_
      rintro b rfl
      simp_all

private lemma subarray_empty_spec (bytes : Std.Usize) (extra : Slice Std.Usize) :
    subarray_empty bytes extra = ok (decide (bytes.val = 0 ∨ 0 ∈ vals extra)) := by
  unfold subarray_empty
  split
  · simp_all
  · apply eq_ok_of_spec
    refine WP.spec_mono (empty_loop extra _ 0#usize rfl (by simp)) ?_
    rintro b rfl
    simp_all

/-- `mpi_io::build_layout` on its whole domain (production limit `c_int::MAX`): the local byte
count, the subarray rank, `native_subarray`'s words into the three `rank`-word buffers it reserves
(with the range starts it copies only after those reservations), and the empty flag. Every failing
check is a `none` of `IoFormat.buildMpiLayout`; on success the buffers hold exactly the layout's
words as `c_int`s and the flag is its `empty`. -/
theorem buildMpiLayout_final {N : ℕ} (global spatial starts : Fin N → ℕ) (extra : List ℕ)
    (globalS extraS localS : Slice Std.Usize) (n : Std.Usize) (hn : n.val = N)
    (hglobal : vals globalS = List.ofFn global) (hlocal : vals localS = List.ofFn spatial)
    (hextra : vals extraS = extra)
    (elements width limit : Std.Usize) (hlimit : limit.val = PublicMpiByteLimit) :
    ∃ b, checked_local_byte_count elements width limit = ok b ∧
      match b with
      | .Err _ => buildMpiLayout global spatial starts extra elements.val width.val = none
      | .Ok bytes => ∃ rk, mpi_subarray_rank n (Slice.len extraS) = ok rk ∧
        match rk with
        | .Err _ => buildMpiLayout global spatial starts extra elements.val width.val = none
        | .Ok rank => ∀ g0 l0 s0 : Slice Std.I32,
            g0.length = rank.val → l0.length = rank.val → s0.length = rank.val →
            ∀ startsS : Slice Std.Usize, vals startsS = List.ofFn starts →
            ∃ (r : core.result.Result Unit SubarrayWordError) (g' l' s' : Slice Std.I32),
              mpi_subarray_words globalS extraS localS startsS width g0 l0 s0 = ok (r, g', l', s') ∧
              match r with
              | .Err _ => buildMpiLayout global spatial starts extra elements.val width.val = none
              | .Ok () => ∃ empty, subarray_empty bytes extraS = ok empty ∧
                  ∃ layout, buildMpiLayout global spatial starts extra elements.val width.val =
                    some layout ∧ ivals g' = layout.global.map (↑) ∧
                    ivals l' = layout.spatial.map (↑) ∧ ivals s' = layout.starts.map (↑) ∧
                    layout.empty = empty := by
  have hN : globalS.length = N := by rw [← vals_length, hglobal, List.length_ofFn]
  have hL : localS.length = N := by rw [← vals_length, hlocal, List.length_ofFn]
  have hE : extraS.length = extra.length := by rw [← vals_length, hextra]
  obtain ⟨b, hb, hbv⟩ := checked_local_byte_count_spec elements width limit
  refine ⟨b, hb, ?_⟩
  rw [hlimit] at hbv
  cases b with
  | Err e =>
    split_ifs at hbv with hle
    · simp [resultVal] at hbv
    · unfold buildMpiLayout; simp [hle]
  | Ok bytes =>
    split_ifs at hbv with hle
    swap; · simp [resultVal] at hbv
    simp only [resultVal, core.result.Result.Ok.injEq] at hbv
    obtain ⟨rk, hrk, hrkv⟩ := mpi_subarray_rank_spec n (Slice.len extraS)
    refine ⟨rk, hrk, ?_⟩
    simp only [Slice.len_val, hn, hE] at hrkv
    cases rk with
    | Err e =>
      split_ifs at hrkv with hrank
      · simp [resultVal] at hrkv
      · unfold buildMpiLayout; simp [hrank]
    | Ok rank =>
      split_ifs at hrkv with hrank
      swap; · simp [resultVal] at hrkv
      simp only [resultVal, core.result.Result.Ok.injEq] at hrkv
      intro g0 l0 s0 hg0 hl0 hs0 startsS hstarts
      have hS : startsS.length = N := by rw [← vals_length, hstarts, List.length_ofFn]
      obtain ⟨r, g', l', s', hw, hr, hok⟩ := mpiSubarray_final globalS extraS localS width
        (by omega) g0 l0 s0 (by omega) (by omega) (by omega) startsS (by omega)
      refine ⟨r, g', l', s', hw, ?_⟩
      rw [hglobal, hlocal, hstarts, hextra, hE] at hr hok
      have hall := check_ok_iff width.val (List.ofFn global ++ extra).reverse
        (List.ofFn spatial ++ extra).reverse (List.ofFn starts ++ List.replicate extra.length 0).reverse
        (by simp) (by simp)
      cases r with
      | Err e =>
        unfold buildMpiLayout
        dsimp only
        split_ifs with hc
        · exact absurd (hall.2 hc.2.2) (by rw [← hr]; simp)
        · rfl
      | Ok u =>
        cases u
        obtain ⟨h1, h2, h3⟩ := hok rfl
        refine ⟨_, subarray_empty_spec bytes extraS, ?_⟩
        unfold buildMpiLayout
        dsimp only
        split_ifs with hc
        · refine ⟨_, rfl, h1, h2, h3, ?_⟩
          simp only [hbv, hextra]
          cases h : (elements.val * width.val == 0) <;> simp_all
        · exact absurd ⟨hle, hrank, hall.1 hr.symm⟩ hc

end PencilSpec.Impl.Io.MpiSubarrayRefinement
