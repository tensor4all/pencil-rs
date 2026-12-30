import Aeneas
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Impl.IndexDecodeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.IntegerCodecRefinement

/-!
# Physical-order decode: `index_decode_kernel::{decode_at, decode_run, decode_members}`
Connects the extracted decode kernels (32/64-bit `usize`, panic/overflow-free `ok`) to
`Algorithm.Io.IoFormat.PhysicalDecodePlan.{decodeAt, decodeInto, decodeIntoMembers}` and
`Algorithm.Io.Collections.commitMembers`. The wrapper's `LeDecode` instance
(`IoElement::decode_le`) is the extracted `decode_i32_le` / `decode_i64_le` for the integer scalars
and enters as the `codec` hypothesis `DecodeValid` only for the floating-point ones; its
`MemberSlicesMut` instance is the `callback` hypothesis `MembersMut` of the member loop.
-/

namespace PencilSpec.Impl.Io.IndexDecodeRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Impl.IndexDecodeKernel PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.ScalarCodeKernel PencilSpec.Impl.Io.IntegerCodecRefinement
open PencilSpec.Impl.Io.IoCommon (toBytes toBytes_length)
open PencilSpec.Impl.Io.FormatKernelRefinement (set_indices_column_major_refines_colMajorDecode)

variable {N : ℕ}

private lemma loop0_spec (perm : Equiv.Perm (Fin N)) (m2l pidx ls : Slice Std.Usize)
    (hlen : m2l.length = N) (haxes : ∀ a : Fin N, (vals m2l)[a.val]? = some (perm a).val)
    (hpi : N ≤ pidx.length) (hls : ls.length = N) :
    decode_at_loop0 m2l pidx ls 0#usize ⦃ ls' => ls'.length = N ∧
      ∀ i : Fin N, (ls'.val[i.val]!).val = (pidx.val[(perm.symm i).val]!).val ⦄ := by
  wp_slice_loop' decode_at_loop0 body decode_at_loop0.body
    measure (fun st : Slice Std.Usize × Std.Usize => N - st.2.val)
    inv (fun st => st.2.val ≤ N ∧ st.1.length = N ∧
      ∀ j : Fin N, j.val < st.2.val → (st.1.val[(perm j).val]!).val = (pidx.val[j.val]!).val)
    as ⟨s, m⟩ ⟨hm, hsl, hinv⟩ if hlt | hge
  · wp_idx pidx m as x hx
    wp_idx m2l m as y hy
    have hyv : y.val = (perm ⟨m.val, by omega⟩).val := by
      have := haxes ⟨m.val, by omega⟩
      simp only [vals, List.getElem?_map, List.getElem?_eq_getElem hlt, Option.map_some,
        Option.some.injEq] at this
      rw [hy]; exact this
    have hyl : y.val < s.length := by rw [hyv, hsl]; exact (perm _).isLt
    wp_bind (Slice.update_spec s y x hyl) as s1 hs1
    wp_step_i m2l m as m1 hm1
    wp_ok
    refine ⟨⟨by omega, by simp [hs1, hsl], fun j hj => ?_⟩, by omega⟩
    rw [hs1, Slice.set_val_eq, getElem!_set_eq _ _ _ _ (by simpa [Slice.length] using hyl)]
    by_cases hjm : j.val = m.val
    · have hj' : j = ⟨m.val, by omega⟩ := Fin.ext hjm
      rw [ite_eq_left (by rw [hyv, hj']), hx, hjm, getElem!_pos]
    · have hne : y.val ≠ (perm j).val := by
        rw [hyv]; intro h; exact hjm (by simpa using congrArg Fin.val (perm.injective (Fin.ext h)).symm)
      rw [ite_eq_right hne]
      exact hinv j (by omega)
  · wp_ok
    refine ⟨hsl, fun i => ?_⟩
    have := hinv (perm.symm i) (by omega)
    simpa using this
  · exact ⟨by simp, hls, fun j hj => by simp at hj⟩

private lemma loop1_spec (dims m2l pidx ls : Slice Std.Usize) (coords : List ℕ)
    (hls : ls.length = m2l.length) (hpi : pidx.length = dims.length)
    (hc : ∀ a < dims.length, coords[a]! =
      if a < m2l.length then (ls.val[a]!).val else (pidx.val[a]!).val)
    (hb : List.Forall₂ (· < ·) coords (vals dims))
    (hprod : (vals dims).prod ≤ Usize.max) :
    decode_at_loop1 dims m2l pidx ls 0#usize 1#usize 0#usize ⦃ r =>
      r.val = colMajorOffset (vals dims) coords ⦄ := by
  have hcl : coords.length = dims.length := by simpa using hb.length_eq
  have hnz : 0 ∉ vals dims := fun h0 => by
    obtain ⟨i, hi, hi0⟩ := List.getElem_of_mem h0
    have := List.forall₂_iff_get.1 hb |>.2 i (by simp [Slice.length] at hi hcl ⊢; omega) hi
    simp only [List.get_eq_getElem] at this; omega
  wp_slice_loop' decode_at_loop1 body decode_at_loop1.body
    measure (fun st : Std.Usize × Std.Usize × Std.Usize => dims.length - st.2.2.val)
    inv (fun st => st.2.2.val ≤ dims.length ∧
      st.1.val = colMajorOffset ((vals dims).take st.2.2.val) (coords.take st.2.2.val) ∧
      st.2.1.val = ((vals dims).take st.2.2.val).prod)
    as ⟨off, stride, a⟩ ⟨ha, hoff, hstride⟩ if hlt | hge
  · have hca := hc a.val hlt
    have hidx : (if a < Slice.len m2l then Slice.index_usize ls a else Slice.index_usize pidx a)
        ⦃ v => v.val = coords[a.val]! ⦄ := by
      wp_if_lt hlt2 hlt2' | hge2
      · exact WP.spec_mono (Slice.index_usize_spec ls a (by omega)) fun v hv => by
          rw [hca, ite_eq_left hlt2', hv, getElem!_pos]
      · exact WP.spec_mono (Slice.index_usize_spec pidx a (by omega)) fun v hv => by
          rw [hca, ite_eq_right (by omega), hv, getElem!_pos]
    wp_bind hidx => v hv
    have htake : List.Forall₂ (· < ·) (coords.take (a.val + 1)) ((vals dims).take (a.val + 1)) :=
      List.forall₂_take _ hb
    have hlt1 := colMajorOffset_lt_prod _ _ htake
    have hle1 := prod_take_le_of_no_zero _ hnz (a.val + 1)
    have happ : colMajorOffset ((vals dims).take (a.val + 1)) (coords.take (a.val + 1)) =
        off.val + v.val * stride.val := by
      rw [vals_take_succ dims a.val hlt, list_take_succ coords a.val (by omega),
        colMajorOffset_append _ _ _ _ (by simp [Slice.length] at hcl hlt ⊢; omega), hoff, hstride, hv, getElem!_pos]
    have hprod1 : ((vals dims).take (a.val + 1)).prod = stride.val * (dims.val[a.val]'hlt).val := by
      rw [vals_take_succ dims a.val hlt, List.prod_append, hstride]; simp
    wp_bind (Usize.mul_spec (x := v) (y := stride) (by omega)) => i2 hi2
    wp_bind (Usize.add_spec (x := off) (y := i2) (by omega)) => f1 hf1
    wp_idx dims a as d hd
    wp_bind (Usize.mul_spec (x := stride) (y := d) (by subst hd; omega)) => s1 hs1
    wp_step_i dims a as a1 ha1
    wp_ok
    refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
    · rw [ha1, happ, hf1, hi2]
    · rw [ha1, hprod1, hs1, hd]
  · wp_ok
    rw [hoff, vals_take_eq_self dims hge, List.take_of_length_le (by omega)]
  · exact ⟨by simp, by simp [colMajorOffset], by simp⟩

private lemma coords_eq (perm : Equiv.Perm (Fin N)) (D : List ℕ) (ls pidx : Slice Std.Usize)
    (hpv : vals pidx = D) (hls : ∀ i : Fin N, (ls.val[i.val]!).val = (pidx.val[(perm.symm i).val]!).val)
    (hND : N ≤ D.length) (a : ℕ) (ha : a < D.length) :
    (reorder perm.symm D)[a]! = if a < N then (ls.val[a]!).val else (pidx.val[a]!).val := by
  have hpl : pidx.val.length = D.length := by rw [← hpv]; simp [vals]
  have hget : ∀ j (hj : j < D.length), (pidx.val[j]!).val = D[j] := fun j hj => by
    subst hpv; rw [getElem!_pos _ _ (by simpa using hj)]; simp [vals]
  by_cases h : a < N
  · rw [ite_eq_left h, hls ⟨a, h⟩, hget _ (by omega), reorder,
      getElem!_pos _ _ (by simp; omega), List.getElem_append_left (by simpa using h),
      List.getElem_ofFn, List.getElem?_eq_getElem (by omega)]
    rfl
  · rw [ite_eq_right h, hget _ ha, reorder, getElem!_pos _ _ (by simp; omega),
      List.getElem_append_right (by simpa using h)]
    simp; congr 1; omega

private lemma reorder_bounds (p : PhysicalDecodePlan N) (flat : ℕ) (hflat : flat < p.physical.prod) :
    List.Forall₂ (· < ·) (reorder p.perm.symm (colMajorDecode p.physical flat)) p.logical := by
  have hD := colMajorDecode_inBounds p.physical flat hflat
  have hlen := hD.length_eq
  have hpl : p.physical.length = N + p.extra.length := by simp [PhysicalDecodePlan.physical]
  refine logical_bounds p (fun i => ?_) ?_
  · have hj : (p.perm.symm i).val < (colMajorDecode p.physical flat).length := by
      have := (p.perm.symm i).isLt; omega
    have := (List.forall₂_iff_get.1 hD).2 _ hj (by omega)
    simp only [List.get_eq_getElem] at this
    rw [List.getElem?_eq_getElem hj, Option.getD_some]
    refine lt_of_lt_of_eq this ?_
    simp [PhysicalDecodePlan.physical, List.getElem_append_left]
  · have := List.forall₂_drop N hD
    simpa [PhysicalDecodePlan.physical, PencilSpec.Spec.Array.ArrayOps.ValidExtra] using this

/-- The plan slices that `format::prepare_physical_decode_with` builds for `p`: the physical dims
`[local_spatial_memory_shape..., extra...]`, the logical dims `[local_shape_logical..., extra...]`
and `memory_to_logical[a] = permutation().axes()[a].index()`. -/
structure PlanSlices (p : PhysicalDecodePlan N)
    (physical_dims logical_dims memory_to_logical : Slice Std.Usize) : Prop where
  physical : vals physical_dims = p.physical
  logical : vals logical_dims = p.logical
  axes_length : memory_to_logical.length = N
  axes : ∀ a : Fin N, (vals memory_to_logical)[a.val]? = some (p.perm a).val

variable {T : Type} (inst : LeDecode T) (decode : Bytes → T) (width : Std.Usize)
  (physical_dims logical_dims memory_to_logical physical_indices logical_spatial : Slice Std.Usize)
  (packed : Slice Std.U8)

private lemma decodeAt_spec (hcodec : DecodeValid inst decode width.val) (p : PhysicalDecodePlan N)
    (hplan : PlanSlices p physical_dims logical_dims memory_to_logical)
    (hprod : p.logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = p.logical.prod * width.val)
    (flat : Std.Usize) (hflat : flat.val < p.physical.prod) :
    decode_at inst physical_dims logical_dims memory_to_logical physical_indices logical_spatial
        width packed flat ⦃ r =>
      r.1 = .Ok (p.decodeAt decode (toBytes packed) width.val flat.val) ∧
      r.2.1.length = physical_indices.length ∧ r.2.2.length = logical_spatial.length ⦄ := by
  have hnz : 0 ∉ p.physical := fun h => by rw [List.prod_eq_zero h] at hflat; omega
  have hpos : ∀ d ∈ physical_dims.val, 0 < d.val := fun d hd => Nat.pos_of_ne_zero fun h0 =>
    hnz (hplan.physical ▸ List.mem_map.2 ⟨d, hd, h0⟩)
  obtain ⟨pidx, hset, hpv, -⟩ :=
    (set_indices_column_major_refines_colMajorDecode flat physical_dims physical_indices).2.2
      hpi.symm hpos
  have hDb := colMajorDecode_inBounds p.physical flat.val hflat
  have hcb := reorder_bounds p flat.val hflat
  have hpv' : vals pidx = colMajorDecode p.physical flat.val := by
    rw [vals, hpv, ← vals, hplan.physical]
  generalize hD : colMajorDecode p.physical flat.val = D at hpv' hDb hcb
  have hDl : D.length = N + p.extra.length := by
    rw [hDb.length_eq]; simp [PhysicalDecodePlan.physical]
  have hpl : pidx.length = physical_indices.length := by
    rw [hpi, ← vals_length, ← vals_length, hpv', hplan.physical, hDb.length_eq]
  unfold decode_at
  rw [hset, bind_ok]
  wp_try_ok ()
  have hm2l := hplan.axes_length
  wp_bind (loop0_spec p.perm memory_to_logical pidx logical_spatial hm2l hplan.axes
    (by rw [← vals_length, hpv', hDl]; omega) hls) as ls' ⟨hls', hlsv⟩
  have hll : (vals logical_dims).length = D.length := by
    rw [hplan.logical, ← hcb.length_eq]; simp [reorder]; omega
  wp_bind (loop1_spec logical_dims memory_to_logical pidx ls' (reorder p.perm.symm D)
    (by rw [hls', hm2l]) (by rw [← vals_length pidx, ← vals_length logical_dims, hpv', hll])
    (fun a ha => by
      rw [hm2l]
      exact coords_eq p.perm D ls' pidx hpv' hlsv (by omega) a (by simp [Slice.length] at hll ha; omega))
    (hplan.logical ▸ hcb) (hplan.logical ▸ hprod)) as off hoff
  rw [hplan.logical] at hoff
  have hO := colMajorOffset_lt_prod _ _ hcb
  rw [← hoff] at hO
  have hmax := slice_len_le_max packed
  have hle : (off.val + 1) * width.val ≤ packed.length := by
    rw [hpacked]; exact Nat.mul_le_mul_right _ hO
  rw [Nat.add_one_mul] at hle
  wp_bind (Usize.mul_spec (x := off) (y := width) (by omega)) => st hst
  wp_bind (Usize.add_spec (x := st) (y := width) (by omega)) => en hen
  rw [Slice.index_SliceIndexRangeUsizeSliceInst]
  wp_bind (core.slice.index.SliceIndexRangeUsizeSlice.index.step_spec _ packed
    ((UScalar.le_equiv _ _).2 (by dsimp only; omega)) (by dsimp only; omega)) as sl ⟨hsv, hsl⟩
  dsimp only at hsv hsl
  rw [hcodec sl (by omega), bind_ok]
  wp_ok
  refine ⟨?_, hpl, hls'.trans hls.symm⟩
  simp only [PhysicalDecodePlan.decodeAt, hD, ← hoff, toBytes, hsv, List.slice, List.map_take,
    List.map_drop, Nat.mul_comm width.val]
  rw [hen, hst, Nat.add_sub_cancel_left]

private lemma decodeRun_spec (hcodec : DecodeValid inst decode width.val) (p : PhysicalDecodePlan N)
    (hplan : PlanSlices p physical_dims logical_dims memory_to_logical)
    (hprod : p.logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = p.logical.prod * width.val)
    (first : Std.Usize) (destination : Slice T)
    (hrange : first.val + destination.length ≤ p.physical.prod) :
    decode_run inst physical_dims logical_dims memory_to_logical physical_indices logical_spatial
        width packed first destination ⦃ r =>
      r.1 = .Ok () ∧ r.2.2.2.val = (List.range' first.val destination.length).map
        (p.decodeAt decode (toBytes packed) width.val) ∧
      r.2.1.length = physical_indices.length ∧ r.2.2.1.length = logical_spatial.length ⦄ := by
  have hsame := p.same_count
  wp_slice_loop' decode_run decode_run_loop body decode_run_loop.body
    measure (fun st : Slice Std.Usize × Slice Std.Usize × Slice T × Std.Usize =>
      destination.length - st.2.2.2.val)
    inv (fun st => st.2.2.2.val ≤ destination.length ∧
      st.1.length = physical_indices.length ∧ st.2.1.length = logical_spatial.length ∧
      st.2.2.1.val = (List.range' first.val st.2.2.2.val).map
        (p.decodeAt decode (toBytes packed) width.val) ++ destination.val.drop st.2.2.2.val)
    as ⟨pi, ls, dst, k⟩ ⟨hk, hpil, hlsl, hdst⟩ if hlt | hge
  · have hdl : dst.length = destination.length := by
      simp only [Slice.length, hdst, List.length_append, List.length_map, List.length_range',
        List.length_drop]; simp [Slice.length] at hk; omega
    wp_bind (Usize.add_spec (x := first) (y := k) (by omega)) => j hj
    wp_bind (decodeAt_spec inst decode width physical_dims logical_dims memory_to_logical pi ls
      packed hcodec p hplan hprod (by omega) (by omega) hpacked j (by omega))
      as ⟨r, pi1, ls1⟩ ⟨hr, hpi1, hls1⟩
    dsimp only at hr hpi1 hls1 ⊢
    subst hr
    wp_try_ok (p.decodeAt decode (toBytes packed) width.val j.val)
    wp_bind (Slice.index_mut_usize_spec dst k hlt) as ⟨t, back⟩ ⟨-, hback⟩
    subst hback
    wp_bind (Slice.update_spec (dst.set k t) k _ (by simpa using hlt)) as s1 hs1
    wp_step_i dst k as k1 hk1
    wp_ok
    refine ⟨⟨by omega, by omega, by omega, ?_⟩, by omega⟩
    rw [hs1, hk1, Slice.set_val_eq, Slice.set_val_eq, List.set_set, hdst]
    have hacc := set_append_drop ((List.range' first.val k.val).map
      (p.decodeAt decode (toBytes packed) width.val)) destination.val
      (p.decodeAt decode (toBytes packed) width.val j.val) (by simp [Slice.length] at hdl hlt ⊢; omega)
    simp only [List.length_map, List.length_range'] at hacc
    rw [hacc, List.range'_1_concat, List.map_append, hj]
    simp
  · have hdl : dst.length = destination.length := by
      simp only [Slice.length, hdst, List.length_append, List.length_map, List.length_range',
        List.length_drop]; simp [Slice.length] at hk; omega
    have hkd : k.val = destination.length := by omega
    wp_ok
    refine ⟨rfl, ?_, hpil, hlsl⟩
    rw [hdst, hkd, List.drop_of_length_le (by simp [Slice.length]), List.append_nil]
  · exact ⟨by simp, rfl, rfl, by simp⟩

/-- `decode_at` on its whole domain: below the physical extent product it decodes exactly
`PhysicalDecodePlan.decodeAt`. -/
theorem decodeAt_final
    (hcodec : DecodeValid inst decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8)) (p : PhysicalDecodePlan N)
    (hplan : PlanSlices p physical_dims logical_dims memory_to_logical)
    (hprod : p.logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = p.logical.prod * width.val)
    (flat : Std.Usize) (hflat : flat.val < p.physical.prod) :
    ∃ pi' ls' : Slice Std.Usize,
      decode_at inst physical_dims logical_dims memory_to_logical physical_indices logical_spatial
          width packed flat =
        ok (.Ok (p.decodeAt decode (toBytes packed) width.val flat.val), pi', ls') ∧
      pi'.length = physical_indices.length ∧ ls'.length = logical_spatial.length := by
  have hcodec := decodeValid_of hcodec
  obtain ⟨⟨r, pi', ls'⟩, h, hr, hpi', hls'⟩ := wp_spec_to_exists (decodeAt_spec inst decode width
    physical_dims logical_dims memory_to_logical physical_indices logical_spatial packed hcodec p
    hplan hprod hpi hls hpacked flat hflat)
  dsimp only at hr
  exact ⟨pi', ls', by rw [h, hr], hpi', hls'⟩

/-- `decode_run` writes the physical flat indices `first ..` of the destination in order. -/
theorem decode_run_spec (hcodec : DecodeValid inst decode width.val) (p : PhysicalDecodePlan N)
    (hplan : PlanSlices p physical_dims logical_dims memory_to_logical)
    (hprod : p.logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = p.logical.prod * width.val)
    (first : Std.Usize) (destination : Slice T)
    (hrange : first.val + destination.length ≤ p.physical.prod) :
    ∃ (pi' ls' : Slice Std.Usize) (dst' : Slice T),
      decode_run inst physical_dims logical_dims memory_to_logical physical_indices logical_spatial
          width packed first destination = ok (.Ok (), pi', ls', dst') ∧
      dst'.val = (List.range' first.val destination.length).map
        (p.decodeAt decode (toBytes packed) width.val) ∧
      pi'.length = physical_indices.length ∧ ls'.length = logical_spatial.length := by
  obtain ⟨⟨r, pi', ls', dst'⟩, h, hr, hdst, hpi', hls'⟩ := wp_spec_to_exists (decodeRun_spec inst
    decode width physical_dims logical_dims memory_to_logical physical_indices logical_spatial
    packed hcodec p hplan hprod hpi hls hpacked first destination hrange)
  dsimp only at hr
  exact ⟨pi', ls', dst', by rw [h, hr], hdst, hpi', hls'⟩

/-- `PhysicalDecodePlan::decode_into` (`decode_run` from physical index 0 over the whole
destination) writes exactly `PhysicalDecodePlan.decodeInto`. -/
theorem decodeInto_final
    (hcodec : DecodeValid inst decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8)) (p : PhysicalDecodePlan N)
    (hplan : PlanSlices p physical_dims logical_dims memory_to_logical)
    (hprod : p.logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = p.logical.prod * width.val)
    (destination : Slice T) (hdst : destination.length = p.physical.prod) :
    ∃ (pi' ls' : Slice Std.Usize) (dst' : Slice T),
      decode_run inst physical_dims logical_dims memory_to_logical physical_indices logical_spatial
          width packed 0#usize destination = ok (.Ok (), pi', ls', dst') ∧
      dst'.val = p.decodeInto decode (toBytes packed) width.val := by
  have hcodec := decodeValid_of hcodec
  obtain ⟨pi', ls', dst', h, hdst', -⟩ := decode_run_spec inst decode width physical_dims
    logical_dims memory_to_logical physical_indices logical_spatial packed hcodec p hplan hprod hpi
    hls hpacked 0#usize destination (by simp [hdst])
  refine ⟨pi', ls', dst', h, ?_⟩
  rw [hdst', hdst, PhysicalDecodePlan.decodeInto, List.range_eq_range']
  rfl

/-- `callback`: the wrapper's `MemberSlicesMut` instance (`self[index].as_mut_slice()` on
`&mut [PencilArrayViewMut]`) hands out the storage `view s i` of member `i < count` and writes a
slice of the same length back into member `i` alone. -/
def MembersMut {S : Type} (minst : MemberSlicesMut S T) (view : S → ℕ → List T) (count : ℕ) :
    Prop :=
  ∀ (s : S) (i : Std.Usize), i.val < count → ∃ sl back, minst.member_mut s i = ok (sl, back) ∧
    sl.val = view s i.val ∧
    ∀ d : Slice T, d.length = sl.length → view (back d) = Function.update (view s) i.val d.val

private lemma decodeMembers_spec (hcodec : DecodeValid inst decode width.val)
    (p : PhysicalDecodePlan N) (count perMember : Std.Usize)
    (hplan : PlanSlices (p.combined count.val) physical_dims logical_dims memory_to_logical)
    (hprod : (p.combined count.val).logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = (p.combined count.val).logical.prod * width.val)
    (htotal : perMember.val * count.val = (p.combined count.val).physical.prod)
    {S : Type} (minst : MemberSlicesMut S T) (view : S → ℕ → List T)
    (hview : MembersMut minst view count.val) (members : S)
    (hlen : ∀ i, i < count.val → (view members i).length = perMember.val) :
    decode_members inst minst physical_dims logical_dims memory_to_logical physical_indices
        logical_spatial width packed members count perMember ⦃ r => r.1 = .Ok () ∧
      ∀ i, i < count.val → view r.2.2.2 i = (List.range' (i * perMember.val) perMember.val).map
        ((p.combined count.val).decodeAt decode (toBytes packed) width.val) ⦄ := by
  have hsame := (p.combined count.val).same_count
  set dec := (p.combined count.val).decodeAt decode (toBytes packed) width.val
  unfold decode_members
  refine loop.spec_decr_nat
    (fun st : Slice Std.Usize × Slice Std.Usize × S × Std.Usize => count.val - st.2.2.2.val)
    (fun st => st.2.2.2.val ≤ count.val ∧ st.1.length = physical_indices.length ∧
      st.2.1.length = logical_spatial.length ∧
      ∀ j, view st.2.2.1 j = if j < st.2.2.2.val then
        (List.range' (j * perMember.val) perMember.val).map dec else view members j) _ _ _ ?_ ?_
  · rintro ⟨pi, ls, m, k⟩ ⟨hk, hpil, hlsl, hm⟩
    dsimp only at *
    unfold decode_members_loop.body
    by_cases hlt : k < count
    · have hlt' : k.val < count.val := by scalar_tac
      simp only [hlt, ↓reduceIte]
      obtain ⟨sl, back, hmm, hsl, hback⟩ := hview m k hlt'
      rw [hmm, bind_ok]
      have hslv : sl.val = view members k.val := by rw [hsl, hm, ite_eq_right (by omega)]
      have hsll : sl.length = perMember.val := by
        rw [Slice.length, hslv, hlen _ hlt']
      have hne : (Slice.len sl != perMember) = false := by
        simp [usize_eq_iff, hsll]
      show (if (sl.len != perMember) = true then _ else _) ⦃ _ ⦄
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      have hk1 : (k.val + 1) * perMember.val ≤ count.val * perMember.val :=
        Nat.mul_le_mul_right _ hlt'
      have hmax : count.val * perMember.val ≤ Usize.max := by
        rw [Nat.mul_comm, htotal, hsame]; exact hprod
      wp_bind (Usize.mul_spec (x := k) (y := perMember) (by rw [Nat.add_one_mul] at hk1; omega))
        => first hfirst
      wp_bind (decodeRun_spec inst decode width physical_dims logical_dims memory_to_logical pi ls
        packed hcodec (p.combined count.val) hplan hprod (by omega) (by omega) hpacked first sl
        (by rw [hfirst, hsll, ← htotal, Nat.mul_comm perMember.val]; rw [Nat.add_one_mul] at hk1;
            exact hk1))
        as ⟨r, pi1, ls1, sl1⟩ ⟨hr, hsl1, hpi1, hls1⟩
      dsimp only at hr hsl1 hpi1 hls1 ⊢
      subst hr
      wp_try_ok ()
      wp_bind (add_one_val_spec k (by scalar_tac)) => k1 hk1v
      wp_ok
      have hl1 : sl1.length = sl.length := by
        rw [Slice.length, hsl1]; simp [hsll, Slice.length]
      refine ⟨⟨by omega, by omega, by omega, fun j => ?_⟩, by omega⟩
      rw [hback sl1 hl1, hk1v]
      by_cases hjk : j = k.val
      · subst hjk
        rw [Function.update_self, ite_eq_left (by omega), hsl1, hfirst, hsll]
      · rw [Function.update_of_ne hjk, hm j]
        by_cases hj : j < k.val
        · rw [ite_eq_left hj, ite_eq_left (by omega)]
        · rw [ite_eq_right hj, ite_eq_right (by omega)]
    · have hge : count.val ≤ k.val := by scalar_tac
      simp only [hlt, ↓reduceIte]
      wp_ok
      refine ⟨rfl, fun i hi => ?_⟩
      rw [hm i, ite_eq_left (by omega)]
  · exact ⟨by simp, rfl, rfl, fun j => by simp⟩

/-- `PhysicalDecodePlan::decode_into_members` (`decode_members` over the `count` members, each of
`perMember` values, of a plan prepared for the combined `[extra..., count]` shape): every member
`i < count` ends holding `PhysicalDecodePlan.decodeIntoMembers` of the member plan `p`. -/
theorem decodeIntoMembers_final
    (hcodec : DecodeValid inst decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8))
    (p : PhysicalDecodePlan N) (count perMember : Std.Usize)
    (hplan : PlanSlices (p.combined count.val) physical_dims logical_dims memory_to_logical)
    (hprod : (p.combined count.val).logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = (p.combined count.val).logical.prod * width.val)
    (htotal : perMember.val * count.val = (p.combined count.val).physical.prod)
    {S : Type} (minst : MemberSlicesMut S T) (view : S → ℕ → List T)
    (hview : MembersMut minst view count.val) (members : S)
    (hlen : ∀ i : Fin count.val, (view members i.val).length = perMember.val) :
    ∃ (pi' ls' : Slice Std.Usize) (members' : S),
      decode_members inst minst physical_dims logical_dims memory_to_logical physical_indices
          logical_spatial width packed members count perMember = ok (.Ok (), pi', ls', members') ∧
      ∀ i : Fin count.val, view members' i.val = (List.range perMember.val).map
        (p.decodeIntoMembers decode (toBytes packed) width.val perMember.val i) := by
  have hcodec := decodeValid_of hcodec
  obtain ⟨⟨r, pi', ls', m'⟩, h, hr, hm⟩ := wp_spec_to_exists (decodeMembers_spec inst decode width
    physical_dims logical_dims memory_to_logical physical_indices logical_spatial packed hcodec p
    count perMember hplan hprod hpi hls hpacked htotal minst view hview members
    (fun i hi => hlen ⟨i, hi⟩))
  dsimp only at hr hm
  refine ⟨pi', ls', m', by rw [h, hr], fun i => ?_⟩
  rw [hm i.val i.isLt, List.range'_eq_map_range, List.map_map]
  rfl

/-- `ReadTarget::commit`, `Collection` branch (the only one that runs the member loop; the `Single`
branch is `decode_into`, the `decodeInto` row): after the length assertions, `decode_members` leaves
every member `i` holding what `Collections.commitMembers` leaves in member `i` of the state
`before` it read. -/
theorem commitMembers_final
    (hcodec : DecodeValid inst decode width.val ∨
      (∃ _ : T = Std.I32, HEq inst (LeDecode.mk decode_i32_le) ∧ HEq decode decodeI32 ∧
        width.val = 4) ∨
      (∃ _ : T = Std.I64, HEq inst (LeDecode.mk decode_i64_le) ∧ HEq decode decodeI64 ∧
        width.val = 8))
    (p : PhysicalDecodePlan N) (count perMember : Std.Usize)
    (hplan : PlanSlices (p.combined count.val) physical_dims logical_dims memory_to_logical)
    (hprod : (p.combined count.val).logical.prod ≤ Usize.max)
    (hpi : physical_indices.length = physical_dims.length) (hls : logical_spatial.length = N)
    (hpacked : packed.length = (p.combined count.val).logical.prod * width.val)
    (htotal : perMember.val * count.val = (p.combined count.val).physical.prod)
    {S : Type} (minst : MemberSlicesMut S T) (view : S → ℕ → List T)
    (hview : MembersMut minst view count.val) (members : S) (before : Fin count.val → List T)
    (hbefore : ∀ i : Fin count.val, view members i.val = before i)
    (hlen : ∀ i : Fin count.val, (before i).length = perMember.val) :
    ∃ (pi' ls' : Slice Std.Usize) (members' : S),
      decode_members inst minst physical_dims logical_dims memory_to_logical physical_indices
          logical_spatial width packed members count perMember = ok (.Ok (), pi', ls', members') ∧
      ∀ i : Fin count.val, view members' i.val =
        ((PencilSpec.Algorithm.Io.Collections.commitMembers p decode (toBytes packed)
          width.val perMember.val).run before).2 i := by
  obtain ⟨pi', ls', m', h, hm⟩ := decodeIntoMembers_final inst decode width
    physical_dims logical_dims memory_to_logical physical_indices logical_spatial packed hcodec p
    count perMember hplan hprod hpi hls hpacked htotal minst view hview members
    (fun i => by rw [hbefore, hlen])
  refine ⟨pi', ls', m', h, fun i => ?_⟩
  rw [hm, PencilSpec.Algorithm.Io.Collections.commitMembers_run,
    PencilSpec.Algorithm.Io.Collections.decodedMember]
  apply List.ext_getElem (by simp [hlen])
  intro n h1 h2
  simp

end PencilSpec.Impl.Io.IndexDecodeRefinement
