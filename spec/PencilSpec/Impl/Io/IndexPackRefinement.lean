import Aeneas
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Impl.IndexDecodeKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.IntegerCodecRefinement

/-!
# Logical-order pack and collection staging: `index_decode_kernel::{pack_logical, concat_members}`
Connects `format::pack_view` (the rank, count and byte-size kernels, then `pack_logical`) to
`Algorithm.Io.IoFormat.packView`, and `collections::prepare`'s staging (`concat_members`) to
`Algorithm.Io.IoFormat.collectionPack` (32/64-bit `usize`, panic/overflow-free `ok`). The wrapper's
`LeEncode` instance (`IoElement::encode_le`) is the extracted `encode_i32_le` / `encode_i64_le` for
the integer scalars and enters as the `codec` hypothesis `EncodeValid` only for the floating-point
ones; its `MemberSlices` instance is the `callback` hypothesis of `collectionPack_final`. Each `∀`
over a buffer is the reservation-success scope of the `try_vec_*` / `try_reserve_exact` call that
creates it: an `AllocationFailed` exit returns before that buffer exists and is not an outcome of
the model (`allocation`).
-/

namespace PencilSpec.Impl.Io.IndexPackRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.IndexDecodeKernel PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.Io.IntegerCodecRefinement

variable {N : ℕ}

private theorem offset_snoc {ds xs : List ℕ} (h : ds.length = xs.length) (d x : ℕ) :
    colMajorOffset (ds ++ [d]) (xs ++ [x]) = colMajorOffset ds xs + ds.prod * x := by
  induction ds generalizing xs with
  | nil => cases xs with
    | nil => simp [colMajorOffset]
    | cons => simp at h
  | cons d' ds ih => cases xs with
    | nil => simp at h
    | cons x' xs =>
      simp only [List.cons_append, colMajorOffset, List.prod_cons, ih (by simpa using h)]
      ring

/-- `memory_offset`'s logical axis for memory axis `a`. -/
private def gidx (M : Slice Std.Usize) (a : ℕ) : ℕ := if a < M.length then (vals M).getD a 0 else a

/-- The entries of `L` in memory-axis order. -/
private def gather (M : Slice Std.Usize) (r : ℕ) (L : List ℕ) : List ℕ :=
  (List.range r).map fun a => L.getD (gidx M a) 0

private theorem gather_getElem (M : Slice Std.Usize) (r : ℕ) (L : Slice Std.Usize) (a j : ℕ)
    (ha : a < (gather M r (vals L)).length) (hj : gidx M a = j) (hg : j < L.length) :
    (gather M r (vals L))[a] = (L.val[j]'hg).val := by
  subst hj; simp [gather, vals, hg]

private theorem memory_offset_spec (L M I : Slice Std.Usize) (hI : I.length = L.length)
    (hM : ∀ a (ha : a < M.length), (M.val[a]).val < L.length)
    (hvalid : List.Forall₂ (· < ·) (vals I) (vals L))
    (hfit : (gather M L.length (vals L)).prod ≤ Usize.max) :
    memory_offset L M I ⦃ o =>
      o.val = colMajorOffset (gather M L.length (vals L)) (gather M L.length (vals I)) ∧
      o.val < (gather M L.length (vals L)).prod ⦄ := by
  have hg : ∀ a, a < L.length → gidx M a < L.length := fun a ha => by
    unfold gidx; split
    · rename_i h; rw [vals_getD M a h]; exact hM a h
    · exact ha
  have hPl : (gather M L.length (vals L)).length = L.length := by simp [gather]
  have hCl : (gather M L.length (vals I)).length = L.length := by simp [gather]
  have hLI := List.forall₂_iff_get.mp hvalid
  have hb : List.Forall₂ (· < ·) (gather M L.length (vals I)) (gather M L.length (vals L)) := by
    refine List.forall₂_iff_get.mpr ⟨by rw [hPl, hCl], fun a h1 h2 => ?_⟩
    have hga := hg a (by omega)
    simp only [List.get_eq_getElem]
    rw [gather_getElem M _ L a _ h2 rfl hga, gather_getElem M _ I a _ h1 rfl (by rw [hI]; exact hga)]
    have := hLI.2 (gidx M a) (by rw [vals_length, hI]; exact hga) (by rw [vals_length]; exact hga)
    simpa [vals] using this
  have hnz : 0 ∉ gather M L.length (vals L) := fun h0 => by
    obtain ⟨a, ha, h⟩ := List.getElem_of_mem h0
    have := (List.forall₂_iff_get.mp hb).2 a (by omega) ha
    simp only [List.get_eq_getElem, h] at this
    omega
  set P := gather M L.length (vals L)
  set C := gather M L.length (vals I)
  unfold memory_offset
  refine loop.spec_decr_nat
    (fun st : Std.Usize × Std.Usize × Std.Usize => L.length - st.2.2.val)
    (fun st => st.2.2.val ≤ L.length ∧
      st.1.val = colMajorOffset (P.take st.2.2.val) (C.take st.2.2.val) ∧
      st.2.1.val = (P.take st.2.2.val).prod) _ _ _ ?_ ?_
  · rintro ⟨off, str, a⟩ ⟨ha, hoff, hstr⟩
    dsimp only at *
    unfold memory_offset_loop.body
    wp_if_lt hlt | hge
    · have hla : (if a < Slice.len M then Slice.index_usize M a else ok a) ⦃ la =>
          la.val = gidx M a.val ⦄ := by
        by_cases h : a < Slice.len M
        · have h' : a.val < M.length := by simpa using h
          simp only [h, ↓reduceIte]
          apply WP.spec_mono (Slice.index_usize_spec M a h')
          intro x hx
          unfold gidx
          rw [hx, ite_eq_left h', vals_getD M _ h']
        · have h' : ¬ a.val < M.length := by simpa using h
          simp only [h, ↓reduceIte]
          wp_ok (by unfold gidx; rw [ite_eq_right h'])
      wp_bind hla => la hla'
      have hga := hg a.val hlt
      have hlaI : la.val < I.length := by rw [hla', hI]; exact hga
      have hlaL : la.val < L.length := by rw [hla']; exact hga
      have haP : a.val < P.length := by omega
      have haC : a.val < C.length := by omega
      have hCa : C[a.val] = (I.val[la.val]'hlaI).val :=
        gather_getElem M _ I a.val _ haC hla'.symm hlaI
      have hPa : P[a.val] = (L.val[la.val]'hlaL).val :=
        gather_getElem M _ L a.val _ haP hla'.symm hlaL
      have hcp : C[a.val] < P[a.val] := (List.forall₂_iff_get.mp hb).2 a.val haC haP
      have hprod : (P.take (a.val + 1)).prod = (P.take a.val).prod * P[a.val] := by
        rw [List.take_succ_eq_append_getElem haP, List.prod_append]; simp
      have hle : (P.take (a.val + 1)).prod ≤ Usize.max :=
        (prod_take_le_of_no_zero P hnz _).trans hfit
      have hofflt : colMajorOffset (P.take a.val) (C.take a.val) < (P.take a.val).prod :=
        colMajorOffset_lt_prod _ _ (List.forall₂_take _ hb)
      have hoffs : colMajorOffset (P.take (a.val + 1)) (C.take (a.val + 1)) =
          colMajorOffset (P.take a.val) (C.take a.val) + (P.take a.val).prod * C[a.val] := by
        rw [List.take_succ_eq_append_getElem haP, List.take_succ_eq_append_getElem haC,
          offset_snoc (by simp; omega)]
      have hmono : C[a.val] * (P.take a.val).prod + (P.take a.val).prod ≤
          (P.take a.val).prod * P[a.val] := by
        rw [← Nat.succ_mul, Nat.mul_comm (P.take a.val).prod]
        exact Nat.mul_le_mul_right _ hcp
      wp_idx I la as x hx
      wp_bind (Usize.mul_spec (x := x) (y := str) (by rw [hx, ← hCa, hstr]; omega)) => i3 hi3
      wp_bind (Usize.add_spec (x := off) (y := i3) (by rw [hi3, hx, ← hCa, hstr, hoff]; omega)) => o1 ho1
      wp_idx L la as d hd
      wp_bind (Usize.mul_spec (x := str) (y := d) (by rw [hd, ← hPa, hstr]; omega)) => s1 hs1
      wp_step_i L a as a1 ha1
      wp_ok
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · rw [ho1, hi3, hx, ← hCa, hstr, hoff, ha1, hoffs, Nat.mul_comm]
      · rw [hs1, hd, ← hPa, hstr, ha1, hprod]
    · rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)] at hoff
      wp_ok ⟨hoff, hoff ▸ colMajorOffset_lt_prod _ _ hb⟩
  · exact ⟨by simp, by simp [colMajorOffset], by simp⟩

private theorem gidx_perm (p : PhysicalDecodePlan N) (M : Slice Std.Usize) (hMl : M.length = N)
    (haxes : ∀ a : Fin N, (vals M)[a.val]? = some (p.perm a).val) (a : ℕ) :
    gidx M a = if h : a < N then (p.perm ⟨a, h⟩).val else a := by
  unfold gidx
  by_cases h : a < N
  · rw [ite_eq_left (by omega), dite_eq_left h, List.getD_eq_getElem?_getD, haxes ⟨a, h⟩]; rfl
  · rw [ite_eq_right (by omega), dite_eq_right h]

private theorem gather_physical (p : PhysicalDecodePlan N) (M : Slice Std.Usize)
    (hMl : M.length = N) (haxes : ∀ a : Fin N, (vals M)[a.val]? = some (p.perm a).val) :
    gather M p.logical.length p.logical = p.physical := by
  apply List.ext_getElem (by simp [gather, PhysicalDecodePlan.physical, PhysicalDecodePlan.logical])
  intro a h1 h2
  simp only [gather, PhysicalDecodePlan.logical, List.length_append, List.length_ofFn] at h1
  simp only [gather, List.getElem_map, List.getElem_range, gidx_perm p M hMl haxes,
    PhysicalDecodePlan.physical, PhysicalDecodePlan.logical]
  by_cases h : a < N
  · simp only [h, ↓reduceDIte, List.getD_eq_getElem?_getD]
    rw [List.getElem?_append_left (by simp), List.getElem?_ofFn,
      List.getElem_append_left (by simp; omega), List.getElem_ofFn]
    simp
  · simp only [h, ↓reduceDIte, List.getD_eq_getElem?_getD, List.length_map, List.length_range] at h1 ⊢
    rw [List.getElem_append_right (by simp; omega), List.getElem?_append_right (by simp; omega)]
    simp only [List.length_ofFn]
    rw [List.getElem?_eq_getElem (by omega)]
    rfl

private theorem gather_reorder (p : PhysicalDecodePlan N) (M : Slice Std.Usize)
    (hMl : M.length = N) (haxes : ∀ a : Fin N, (vals M)[a.val]? = some (p.perm a).val)
    (I : List ℕ) (hI : I.length = p.logical.length) :
    gather M p.logical.length I = reorder p.perm I := by
  have hr : p.logical.length = N + p.extra.length := by simp [PhysicalDecodePlan.logical]
  apply List.ext_getElem (by simp [gather, reorder]; omega)
  intro a h1 h2
  simp only [gather, List.length_map, List.length_range] at h1
  simp only [gather, List.getElem_map, List.getElem_range, gidx_perm p M hMl haxes, reorder]
  by_cases h : a < N
  · simp [h, List.getElem_append_left, List.getD_eq_getElem?_getD]
  · simp only [h, ↓reduceDIte, List.getD_eq_getElem?_getD]
    rw [List.getElem_append_right (by simp; omega), List.getElem_drop, List.getElem?_eq_getElem (by omega)]
    simp only [List.length_ofFn, Option.getD_some]
    congr 1; omega

private theorem vecBytes_length (v : alloc.vec.Vec Std.U8) : (vecBytes v).length = v.length := by
  simp [vecBytes]

private theorem pack_loop_spec {T : Type} (inst : LeEncode T) (encode : T → Bytes) (width : ℕ)
    (hcodec : EncodeValid inst encode width) (p : PhysicalDecodePlan N)
    (L M : Slice Std.Usize) (hL : vals L = p.logical) (hMl : M.length = N)
    (haxes : ∀ a : Fin N, (vals M)[a.val]? = some (p.perm a).val)
    (src : Slice T) (f : ℕ → T) (hf : ∀ k (hk : k < src.length), src.val[k] = f k)
    (hsrc : src.length = p.logical.prod) (hfit : src.length * width ≤ Usize.max)
    (indices : Slice Std.Usize) (out : alloc.vec.Vec Std.U8)
    (hind : indices.length = L.length) (hout : out.length = 0) :
    pack_logical_loop inst L M indices src out 0#usize ⦃ r => r.1 = .Ok () ∧
      r.2.2.length = src.length * width ∧
      vecBytes r.2.2 = (List.range src.length).flatMap fun n => encode (f (colMajorOffset
        p.physical (reorder p.perm (colMajorDecode p.logical n)))) ⦄ := by
  have hLl : L.length = p.logical.length := by rw [← vals_length, hL]
  have hMl' : ∀ a (ha : a < M.length), (M.val[a]).val < L.length := fun a ha => by
    have h := haxes ⟨a, by omega⟩
    rw [List.getElem?_eq_getElem (by simpa using ha), vals_getElem] at h
    rw [Option.some_inj.mp h, hLl]
    simp only [PhysicalDecodePlan.logical, List.length_append, List.length_ofFn]
    have := (p.perm ⟨a, by omega⟩).isLt
    omega
  have hgP : gather M L.length (vals L) = p.physical := by rw [hL, hLl]; exact gather_physical p M hMl haxes
  have hmax := slice_len_le_max src
  have hw := hcodec.1
  refine loop.spec_decr_nat
    (fun st : Slice Std.Usize × alloc.vec.Vec Std.U8 × Std.Usize => src.length - st.2.2.val)
    (fun st => st.2.2.val ≤ src.length ∧ st.1.length = L.length ∧
      st.2.1.length = st.2.2.val * width ∧
      vecBytes st.2.1 = (List.range st.2.2.val).flatMap fun n => encode (f (colMajorOffset
        p.physical (reorder p.perm (colMajorDecode p.logical n))))) _ _ _ ?_ ?_
  · rintro ⟨ind, o, k⟩ ⟨hk, hil, hol, hob⟩
    dsimp only at *
    unfold pack_logical_loop.body
    wp_if_lt hlt | hge
    · have hpos : ∀ d ∈ L.val, 0 < d.val := fun d hd => by
        refine Nat.pos_of_ne_zero fun h0 => ?_
        have : (vals L).prod = 0 := List.prod_eq_zero (List.mem_map.2 ⟨d, hd, h0⟩)
        rw [hL] at this; omega
      obtain ⟨ind', hset, hdec, -⟩ :=
        (FormatKernelRefinement.set_indices_column_major_refines_colMajorDecode k L ind).2.2 hil.symm hpos
      have hdec' : vals ind' = colMajorDecode p.logical k.val := by rw [← hL]; exact hdec
      rw [hset, bind_ok]
      wp_try_ok ()
      have hkL : k.val < (vals L).prod := by rw [hL]; omega
      have hvalid : List.Forall₂ (· < ·) (vals ind') (vals L) := by
        rw [hdec', ← hL]; exact colMajorDecode_inBounds _ _ hkL
      have hil' : ind'.length = L.length := by rw [← vals_length, hvalid.length_eq, vals_length]
      wp_bind (memory_offset_spec L M ind' hil' hMl' hvalid
        (by rw [hgP, p.same_count, ← hsrc]; exact hmax)) as off ⟨hoffv, hofflt⟩
      rw [hgP, hLl, gather_reorder p M hMl haxes _ (by rw [vals_length, hil', hLl]),
        hdec'] at hoffv
      rw [hgP, p.same_count, ← hsrc] at hofflt
      wp_idx src off as t ht
      have hroom : o.length + width ≤ Usize.max := by
        rw [hol, ← Nat.succ_mul]; exact (Nat.mul_le_mul_right _ hlt).trans hfit
      obtain ⟨v', hv', hvb⟩ := hcodec.2 t o hroom
      rw [hv', bind_ok]
      wp_step_i src k as k1 hk1
      wp_ok
      refine ⟨⟨by omega, hil', ?_, ?_⟩, by omega⟩
      · rw [← vecBytes_length, hvb, List.length_append, vecBytes_length, hol, hw, hk1, Nat.succ_mul]
      · rw [hvb, hob, hk1, List.range_succ, List.flatMap_append, ht, hf _ hofflt, hoffv]
        simp
    · wp_ok ⟨rfl, by rw [hol, show k.val = src.length by omega],
        by rw [hob, show k.val = src.length by omega]⟩
  · exact ⟨by simp, hind, by simp [hout], by simp [vecBytes, List.length_eq_zero_iff.mp hout]⟩

private theorem logical_rank_ok {a b rank : Std.Usize}
    (h : logical_rank a b = ok (.Ok rank)) : rank.val = a.val + b.val := by
  have hc := Usize.checked_add_bv_spec a b
  unfold logical_rank at h
  cases ho : Usize.checked_add a b with
  | none => simp [ho, lift] at h
  | some z =>
    rw [ho] at hc
    simp only [ho, lift, bind_ok] at h
    split_ifs at h with h1 h2
    · simp [Result.ok.injEq] at h
    · simp [Result.ok.injEq] at h
    · simp only [Result.ok.injEq, core.result.Result.Ok.injEq] at h
      rw [← h]; exact hc.2.1

private theorem elementCountImpl_append_comm (a b : List ℕ) :
    elementCountImpl Usize.max (a ++ b) = elementCountImpl Usize.max (b ++ a) := by
  unfold elementCountImpl
  by_cases h : 0 ∈ a ++ b
  · rw [ite_eq_left h, ite_eq_left (by simp at h ⊢; tauto)]
  · have h' : 0 ∉ b ++ a := by simp at h ⊢; tauto
    rw [ite_eq_right h, ite_eq_right h', checkedPrefix_eq usize_max_pos h,
      checkedPrefix_eq usize_max_pos h', List.prod_append, List.prod_append, Nat.mul_comm a.prod]

private theorem elementCountImpl_some {dims : List ℕ} {n : ℕ}
    (h : elementCountImpl Usize.max dims = some n) : n = dims.prod := by
  unfold elementCountImpl at h
  split_ifs at h with hz
  · cases h; exact (List.prod_eq_zero hz).symm
  · rw [checkedPrefix_eq usize_max_pos hz] at h
    split_ifs at h
    cases h; exact Nat.one_mul _

private theorem checked_pack_bytes_spec (elements len width : Std.Usize) :
    ∃ r, checked_pack_bytes elements len width = ok r ∧
      match r with
      | .Ok bytes => elements.val = len.val ∧ bytes.val = elements.val * width.val ∧
          elements.val * width.val ≤ Usize.max
      | .Err _ => elements.val ≠ len.val ∨ Usize.max < elements.val * width.val := by
  unfold checked_pack_bytes
  by_cases he : elements = len
  · subst he
    have hm := Usize.checked_mul_bv_spec elements width
    simp only [bne_self_eq_false, Bool.false_eq_true, ite_false, lift, bind_ok]
    cases hc : elements.checked_mul width with
    | none => rw [hc] at hm; exact ⟨_, rfl, Or.inr hm⟩
    | some b => rw [hc] at hm; exact ⟨_, rfl, trivial, hm.2.1, hm.1⟩
  · have hne : (elements != len) = true := by simpa using he
    simp only [hne, ite_true]
    exact ⟨_, rfl, Or.inl fun h => he (UScalar.eq_of_val_eq h)⟩

/-- `format::pack_view` on its whole domain: `logical_dims_with` (`logical_rank`, then
`concat_dims` into the `rank` words the wrapper reserves), `element_count`, `checked_pack_bytes`
of the count, `view.len()` (`src.length`) and `T::WIDTH`, then `pack_logical` into the empty
reserved vector with the index scratch and the `memory_to_logical` words that Rust builds only
after those checks and reservations. Each failing check is a `none` of `IoFormat.packView`, and
the packed bytes, of the checked byte count, are its `some`. -/
theorem packView_final {T : Type} (inst : LeEncode T) (copyInst : core.marker.Copy T)
    (encode : T → Bytes) (width : Std.Usize)
    (hcodec : EncodeValid inst encode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeEncode.mk encode_i32_le) ∧ HEq encode encodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeEncode.mk encode_i64_le) ∧ HEq encode encodeI64 ∧
        width.val = 8))
    (p : PhysicalDecodePlan N) (spatial extra : Slice Std.Usize)
    (hspatial : vals spatial = List.ofFn p.spatial) (hextra : vals extra = p.extra)
    (src : Slice T) (f : ℕ → T) (hf : ∀ k (hk : k < src.length), src.val[k] = f k) :
    ∃ r, logical_rank (Slice.len spatial) (Slice.len extra) = ok r ∧
      match r with
      | .Err _ => packView p encode f src.length width.val Usize.max = none
      | .Ok rank => ∀ dims0 : Slice Std.Usize, dims0.length = rank.val →
        ∃ dims, concat_dims spatial extra dims0 = ok (.Ok (), dims) ∧
        ∃ c, PencilSpec.Impl.FormatKernel.element_count dims = ok c ∧
        match c with
        | .Err _ => packView p encode f src.length width.val Usize.max = none
        | .Ok elements =>
          ∃ b, checked_pack_bytes elements (Slice.len src) width = ok b ∧
          match b with
          | .Err _ => packView p encode f src.length width.val Usize.max = none
          | .Ok bytes => ∀ out : alloc.vec.Vec Std.U8, out.length = 0 →
            ∀ indices : Slice Std.Usize, indices.length = rank.val →
            ∀ memory_to_logical : Slice Std.Usize, memory_to_logical.length = N →
              (∀ a : Fin N, (vals memory_to_logical)[a.val]? = some (p.perm a).val) →
              ∃ (indices' : Slice Std.Usize) (out' : alloc.vec.Vec Std.U8),
                pack_logical inst copyInst dims memory_to_logical indices src out =
                  ok (.Ok (), indices', out') ∧
                out'.length = bytes.val ∧
                packView p encode f src.length width.val Usize.max = some (vecBytes out') := by
  have hcodec := encodeValid_of hcodec
  obtain ⟨r, hr, hm⟩ := IoDecisionsRefinement.logicalDims_final extra spatial
  refine ⟨r, hr, ?_⟩
  rw [hextra, hspatial] at hm
  cases r with
  | Err e =>
    have hm : logicalDims p.extra (List.ofFn p.spatial) = none := hm
    unfold logicalDims at hm
    simp [packView, Option.map_eq_none_iff.mp hm]
  | Ok rank =>
    intro dims0 hdims0
    obtain ⟨dims, hc, hlog⟩ := hm dims0 hdims0
    refine ⟨dims, hc, ?_⟩
    have hcanon : canonicalDimsWith p.extra (List.ofFn p.spatial) =
        some (p.extra ++ List.ofFn p.spatial) := by
      unfold logicalDims canonicalDimsWith at hlog
      unfold canonicalDimsWith
      dsimp only at hlog ⊢
      split_ifs at hlog with hbad
      · cases hlog
      · rw [ite_eq_right hbad]
    have hdims : vals dims = p.logical := by
      unfold logicalDims at hlog
      rw [hcanon, Option.map_some, rotateLeft_canonicalDims] at hlog
      exact (Option.some_inj.mp hlog).symm
    have hcount : elementCountImpl Usize.max (p.extra ++ List.ofFn p.spatial) =
        elementCountImpl Usize.max p.logical := elementCountImpl_append_comm _ _
    obtain ⟨c, hc', hcv⟩ := wp_spec_to_exists (FormatKernelRefinement.element_count_spec dims)
    have hcv : FormatKernelRefinement.okVal c = elementCountImpl Usize.max p.logical := by
      rw [hcv, ← hdims]; rfl
    refine ⟨c, hc', ?_⟩
    have hpv : packView p encode f src.length width.val Usize.max =
        match FormatKernelRefinement.okVal c with
        | none => none
        | some elements =>
          if elements ≠ src.length ∨ elements * width.val > Usize.max then none else
            some ((List.range elements).flatMap fun n => encode (f (colMajorOffset p.physical
              (reorder p.perm (colMajorDecode p.logical n))))) := by
      rw [packView, hcanon, hcv, ← hcount]
      rfl
    cases c with
    | Err e => rw [hpv]; rfl
    | Ok elements =>
      rw [hpv]
      simp only [FormatKernelRefinement.okVal]
      obtain ⟨b, hb, hbv⟩ := checked_pack_bytes_spec elements (Slice.len src) width
      refine ⟨b, hb, ?_⟩
      rw [Slice.len_val] at hbv
      cases b with
      | Err e => exact ite_eq_left (by omega)
      | Ok bytes =>
        obtain ⟨heq, hbytes, hle⟩ := hbv
        intro out hout indices hind memory_to_logical haxes_length haxes
        have hsrc : src.length = p.logical.prod := by
          rw [← heq]; exact elementCountImpl_some (hcv ▸ rfl : elementCountImpl Usize.max p.logical = some elements.val)
        have hrank := logical_rank_ok hr
        have hind' : indices.length = dims.length := by
          rw [hind, hrank, ← vals_length dims, hdims]
          simp [PhysicalDecodePlan.logical, ← hspatial, ← hextra]
        obtain ⟨⟨r1, ind', out'⟩, hv, h1, hl, h2⟩ := wp_spec_to_exists
          (pack_loop_spec inst encode width.val hcodec p dims memory_to_logical hdims haxes_length
            haxes src f hf hsrc (heq ▸ hle) indices out hind' hout)
        dsimp only at h1 hl h2
        subst h1
        refine ⟨ind', out', hv, by rw [hl, hbytes, heq], ?_⟩
        rw [ite_eq_right (by omega), h2, heq]

private theorem extend_spec {T : Type} (cloneInst : core.clone.Clone T)
    (hclone : ∀ x : T, cloneInst.clone x = ok x) (v : alloc.vec.Vec T) (s : Slice T)
    (h : v.length + s.length ≤ Usize.max) :
    alloc.vec.Vec.extend_from_slice cloneInst v s ⦃ v' => v'.val = v.val ++ s.val ⦄ := by
  unfold alloc.vec.Vec.extend_from_slice
  rw [dite_eq_left h]
  apply WP.spec_bind (List.clone_spec (fun x _ => hclone x))
  rintro l' ⟨hl, -⟩
  exact (WP.spec_ok _).2 (by simp [hl])

private theorem collection_index {T : Type} {m : ℕ → ℕ → T} {perMember i flat : ℕ}
    {acc s : List T} (hacc : acc.length = i * perMember) (hs : s.length = perMember)
    (hold : ∀ k (hk : k < acc.length), acc[k] = collectionPack m perMember k)
    (hnew : ∀ j (hj : j < s.length), s[j] = m i j) (h : flat < (acc ++ s).length) :
    (acc ++ s)[flat] = collectionPack m perMember flat := by
  by_cases hlt : flat < acc.length
  · rw [List.getElem_append_left hlt, hold]
  · rw [List.getElem_append_right (by omega), hnew _ (by simp at h; omega)]
    simp only [List.length_append] at h
    obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt hlt)
    have hpm : 0 < perMember := by omega
    rw [hacc, collectionPack, Nat.add_comm, Nat.add_mul_div_right _ _ hpm,
      Nat.add_mul_mod_self_right, Nat.div_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    simp

/-- `collections::prepare`'s staging: once `stage_collection`'s checked `count * perMember` fits and
its `try_reserve_exact` returned the empty storage (the `∀ storage`), `concat_members` appends the
`count` members (each of `perMember` values, as the wrapper's `MemberSlices` instance returns them),
and the storage then holds `IoFormat.collectionPack` at every flat index. `Clone` is the identity on
the copied values. -/
theorem collectionPack_final {T S : Type} (cloneInst : core.clone.Clone T)
    (hclone : ∀ x : T, cloneInst.clone x = ok x)
    (inst : MemberSlices S T) (members : S) (count : Std.Usize) (perMember : ℕ)
    (m : ℕ → ℕ → T)
    (hmember : ∀ i : Std.Usize, i.val < count.val → ∃ s : Slice T,
      inst.member members i = ok s ∧ s.length = perMember ∧
        ∀ j (hj : j < s.length), s.val[j] = m i.val j)
    (hfit : count.val * perMember ≤ Usize.max) :
    ∀ storage : alloc.vec.Vec T, storage.length = 0 →
    ∃ storage' : alloc.vec.Vec T,
      concat_members cloneInst inst members count storage = ok storage' ∧
      storage'.length = count.val * perMember ∧
      ∀ flat (h : flat < storage'.length), storage'.val[flat] = collectionPack m perMember flat := by
  intro storage hstorage
  have hspec : concat_members cloneInst inst members count storage ⦃ v =>
      v.length = count.val * perMember ∧
      ∀ flat (h : flat < v.length), v.val[flat] = collectionPack m perMember flat ⦄ := by
    wp_usize_loop concat_members concat_members_loop body concat_members_loop.body
      measure (fun st : alloc.vec.Vec T × Std.Usize => count.val - st.2.val)
      inv (fun st => st.2.val ≤ count.val ∧ st.1.length = st.2.val * perMember ∧
        ∀ flat (h : flat < st.1.length), st.1.val[flat] = collectionPack m perMember flat)
      as ⟨v, i⟩ ⟨hi, hlen, hv⟩ if hlt | hge
    · obtain ⟨s, hs, hsl, hsm⟩ := hmember i hlt
      rw [hs, bind_ok]
      have hroom : v.length + s.length ≤ Usize.max := by
        rw [hlen, hsl, ← Nat.succ_mul]
        exact (Nat.mul_le_mul_right _ hlt).trans hfit
      wp_bind (extend_spec cloneInst hclone v s hroom) => v' hv'
      wp_bind (add_one_val_spec i (by have := usize_val_le_max count; omega)) => i1 hi1
      wp_ok
      refine ⟨⟨by omega, by simp only [alloc.vec.Vec.length, hv', List.length_append] at hlen ⊢; rw [hlen,
        hi1, Nat.succ_mul]; simpa using hsl, fun flat h => ?_⟩, by omega⟩
      simp only [alloc.vec.Vec.length, hv'] at h ⊢
      exact collection_index hlen hsl hv hsm h
    · wp_ok ⟨by rw [hlen]; congr 1; omega, hv⟩
    · exact ⟨by simp, by simp [hstorage], fun flat h => by simp [hstorage] at h⟩
  obtain ⟨v, hv, hl, hm⟩ := wp_spec_to_exists hspec
  exact ⟨v, hv, hl, hm⟩

end PencilSpec.Impl.Io.IndexPackRefinement
