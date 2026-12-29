import Aeneas
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.SpatialRemapKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.SpatialRemap.Coords
import PencilSpec.Impl.Array.SpatialRemap.AffineCoordinate

/-!
# Request words and source offsets: one `build_owner_routes` step, `incoming_source_offsets`

One step of the `build_owner_routes` loop (`spatial_remap.rs`) at destination logical slot `k`:
`destination_coordinate` gives the destination global coordinate (column-major digits of `k` in the
local logical shape plus the local range starts), `affine_coordinate` its affine source coordinate,
`column_major_offset` (`geometry.rs`) the request word in the source global shape, and
`local_source_offset` the destination slot. `pencilRequestWord_final` shows that the slot is the
coordinate's `localSlot` and the request word is `Routing.pencilRequestWord` of that slot;
`pencilAddresses_owner` shows that the slot's address in the source pencil has the owner of the
affine source coordinate (`owner_rank`, `OwnerRoutes.owner_coordinates_final`).

`incoming_source_offsets` decodes each received request word with `decode_global_coordinate` and
takes its `local_source_offset` in the source pencil's local box; a coordinate outside the box is
`WrongOwner` (the boxes partition the global shape, so the box check is the ownership check).
`sourceOffset_final` states this for every word and shows that a received request of the routes
(`Routes.receivedRequests` of the request words, the request `MPI_Alltoallv`) gets the offset
`Routes.sourceOffset`.
-/

namespace PencilSpec.Impl.Array.SpatialRemap.RouteWords

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (Layout)
open PencilSpec.Algorithm.Array.SpatialRemap.Routing
open PencilSpec.Impl.SpatialRemapKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (finColDecode finColDecode_lt finColMajor
  finColOff_eq_finColMajor finColOff_finColDecode ofFn_finColDecode)

variable {N M ranks : ℕ}

/-! ## Helpers -/

open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal in
open PencilSpec.Algorithm.Array.ArrayLayout in
/-- Every box end of a valid rank lies within the global extent (`Routing.valid_box_global`). -/
private lemma box_hi_le (p : Pencil N M) {c : Fin M → ℕ} (hc : p.Valid c) (a : Fin N) :
    (p.layout c).hi a ≤ p.globalShape a := by
  change (p.box c).hi a ≤ p.globalShape a
  by_cases h : ∃ t, p.dec t = a
  · obtain ⟨t, rfl⟩ := h
    rw [p.box_hi_dec]
    exact partEnd_le_length _ _ _ (p.parts_pos t) (hc t)
  · rw [p.box_hi_of_notMem c a (fun t ht => h ⟨t, ht⟩)]

/-- One factor of a product of positive naturals is at most the product. -/
private lemma le_prod_of_pos (G : Fin N → ℕ) (hG : ∀ a, 0 < G a) (a : Fin N) :
    G a ≤ ∏ b, G b :=
  Nat.le_of_dvd (Finset.prod_pos fun b _ => hG b) (Finset.dvd_prod_of_mem G (Finset.mem_univ a))

/-- A positive product of naturals has positive factors. -/
private lemma pos_of_prod_pos (G : Fin N → ℕ) (h : 0 < ∏ b, G b) (a : Fin N) : 0 < G a :=
  Nat.pos_of_ne_zero ((Finset.prod_ne_zero_iff.1 (Nat.pos_iff_ne_zero.1 h)) a (Finset.mem_univ a))

/-- An entry of a list whose image is `List.ofFn F`. -/
private lemma map_get_ofFn {α β : Type} [Inhabited α] (l : List α) (f : α → β) (F : Fin N → β)
    (h : l.map f = List.ofFn F) (a : ℕ) (ha : a < N) : f l[a]! = F ⟨a, ha⟩ := by
  have hlen := congrArg List.length h
  simp only [List.length_map, List.length_ofFn] at hlen
  have hla : a < l.length := by omega
  rw [getElem!_pos l a hla]
  have e := List.getElem_of_eq h (by simpa using hla)
  simpa using e

private lemma vals_eq_ofFn (s : Slice Std.Usize) (F : Fin N → ℕ) (hl : s.length = N)
    (h : ∀ a (ha : a < N), (s.val[a]!).val = F ⟨a, ha⟩) : vals s = List.ofFn F := by
  apply List.ext_getElem (by simp [hl])
  intro i h1 h2
  have hi : i < N := by simpa using h2
  rw [List.getElem_ofFn, vals_getElem, getElem_eq_getElem!]
  exact h i hi

/-- `destination_coordinate_loop` from axis `0` without overflow: `starts` added axis by axis. -/
private lemma dc_loop_spec (starts out : Slice Std.Usize) (hlen : starts.length = out.length)
    (hfit : ∀ a < out.length, (vals starts)[a]! + (vals out)[a]! ≤ Usize.max) :
    destination_coordinate_loop starts out 0#usize ⦃ r =>
      r.1 = .Ok () ∧ r.2.length = out.length ∧
        ∀ a < out.length, (vals r.2)[a]! = (vals starts)[a]! + (vals out)[a]! ⦄ := by
  wp_slice_loop' destination_coordinate_loop body destination_coordinate_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => out.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.2.val ≤ out.length ∧
      st.1.length = out.length ∧
      (∀ a < st.2.val, (vals st.1)[a]! = (vals starts)[a]! + (vals out)[a]!) ∧
      ∀ a, st.2.val ≤ a → (vals st.1)[a]! = (vals out)[a]!)
    as ⟨s, k⟩ ⟨hk, hs, hdone, hrest⟩ if hlt | hge
  · have hko : k.val < out.length := by omega
    have hks : k.val < starts.length := by omega
    wp_idx starts k as x hx
    wp_idx s k as y hy
    have hxv : x.val = (vals starts)[k.val]! := by rw [vals_get _ _ hks, hx]
    have hyv : y.val = (vals out)[k.val]! := by rw [← hrest k.val le_rfl, vals_get _ _ hlt, hy]
    wp_checked_add' hn | z hz hle
    · exfalso; have := hfit k.val hko; omega
    · wp_upd s k z as s1 rfl
      have := slice_len_le_max s
      wp_add_one k as k1 hk1
      wp_ok
      have hset : ∀ a, (vals (s.set k z))[a]! = if k.val = a then z.val else (vals s)[a]! := by
        intro a; rw [vals_set]; exact getElem!_set_eq _ _ _ _ (by simpa using hlt)
      refine ⟨⟨by omega, by simp [hs], fun a ha => ?_, fun a ha => ?_⟩, by omega⟩
      · rcases Nat.lt_succ_iff_lt_or_eq.1 (hk1 ▸ ha) with ha | rfl
        · rw [hset, ite_eq_right (by omega)]; exact hdone a ha
        · rw [hset, ite_eq_left rfl, hz, hxv, hyv]
      · rw [hset, ite_eq_right (by omega)]; exact hrest a (by omega)
  · wp_ok ⟨rfl, hs, fun a ha => hdone a (by omega)⟩
  · exact ⟨by simp, rfl, by simp, fun a _ => rfl⟩

open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal in
open PencilSpec.Algorithm.Array.ArrayLayout in
/-- `destination_coordinate` at logical slot `k` of a layout whose box ends lie within a global
shape that fits `usize`: the box start plus the column-major digits of `k` in the extents. -/
private lemma destination_coordinate_layout (L : Layout N) (G : Fin N → ℕ)
    (hG : ∀ a, 0 < G a) (hhi : ∀ a, L.hi a ≤ G a) (hfit : ∏ a, G a ≤ Usize.max)
    (k len : Std.Usize) (logicalShape starts out0 : Slice Std.Usize)
    (hk : k.val < L.localLen) (hlen : len.val = L.localLen)
    (hlogical : vals logicalShape = List.ofFn L.ext) (hstarts : vals starts = List.ofFn L.lo)
    (hout0 : out0.length = N) :
    ∃ out1, destination_coordinate k len logicalShape starts out0 = ok (.Ok (), out1) ∧
      vals out1 = List.ofFn (fun a => L.lo a + finColDecode N L.ext k.val a) := by
  have hls : logicalShape.length = N := by rw [← vals_length, hlogical, List.length_ofFn]
  have hst : starts.length = N := by rw [← vals_length, hstarts, List.length_ofFn]
  have hext : ∀ a, 0 < L.ext a := Layout.ext_pos L (by omega)
  obtain ⟨r, o1, hdec, hacc, -⟩ :=
    Coords.decode_local_logical_refines_colMajorDecode k len logicalShape out0
  have hA : Coords.DecodeAccepts k.val len.val (vals logicalShape) out0.length := by
    refine ⟨by rw [vals_length, hls, hout0], by omega, ?_, ?_⟩
    · intro e he
      rw [hlogical, List.mem_ofFn] at he
      obtain ⟨a, rfl⟩ := he
      exact hext a
    · rw [hlogical, List.prod_ofFn]; exact hk
  obtain ⟨rfl, ho1⟩ := hacc hA
  rw [hlogical, ← ofFn_finColDecode] at ho1
  have hdl := finColDecode_lt N L.ext hext k.val hk
  have hl1 : o1.length = N := by rw [← vals_length, ho1, List.length_ofFn]
  have hfit' : ∀ a < o1.length, (vals starts)[a]! + (vals o1)[a]! ≤ Usize.max := by
    intro a ha
    rw [hstarts, ho1, list_ofFn_get! _ _ (by omega), list_ofFn_get! _ _ (by omega)]
    have h1 : finColDecode N L.ext k.val ⟨a, by omega⟩ < L.hi ⟨a, by omega⟩ - L.lo ⟨a, by omega⟩ :=
      hdl _
    have h2 := hhi ⟨a, by omega⟩
    have h3 := le_prod_of_pos G hG ⟨a, by omega⟩
    omega
  obtain ⟨⟨r2, out1⟩, hloop, hr2, hlen1, hval1⟩ :=
    wp_spec_to_exists (dc_loop_spec starts o1 (by omega) hfit')
  dsimp only at hr2 hlen1 hval1
  subst hr2
  refine ⟨out1, ?_, ?_⟩
  · unfold destination_coordinate
    simp only [slice_len_eq_false (hst.trans hout0.symm), Bool.false_eq_true, ↓reduceIte, hdec,
      bind_ok, core.result.Result.Insts.CoreOpsTry.branch]
    simpa using hloop
  · apply List.ext_getElem (by simp [hlen1, hl1])
    intro i h1 h2
    have hi : i < N := by simpa using h2
    rw [List.getElem_ofFn, ← getElem!_pos (vals out1) i h1, hval1 i (by omega), hstarts, ho1,
      list_ofFn_get! _ _ hi, list_ofFn_get! _ _ hi]

/-- The address of a destination slot in the source pencil names the owner of the slot's affine
source coordinate. -/
theorem pencilAddresses_owner (ps pd : Pencil N M) (rank : RankOrder ps ranks)
    (grid : ps.parts = pd.parts) (affine : Global pd ≃ Global ps) (d : Fin ranks)
    (g : Local pd (sameRankOrder rank grid) d) :
    (pencilAddresses ps pd rank grid affine ⟨d, localSlot pd (sameRankOrder rank grid) d g⟩).1 =
      owner ps rank (affine g.val) := by
  have h : (pencilSlots pd (sameRankOrder rank grid)).symm
      ⟨d, localSlot pd (sameRankOrder rank grid) d g⟩ = g.val := by
    rw [← pencilSlots_owned]; exact Equiv.symm_apply_apply _ _
  unfold pencilAddresses
  simp only [Equiv.trans_apply, h]
  rfl

/-- One `build_owner_routes` step at destination logical slot `k` of rank `d`, with the destination
layout's logical extents, range starts, range ends, permutation axes and memory extents, the source
global shape, and the agreed signs and offsets: `destination_coordinate` returns an owned destination
coordinate `g` whose logical offset is `k`; `affine_coordinate` returns its affine source coordinate;
`column_major_offset` returns `pencilRequestWord` of `g`'s slot, and `local_source_offset` that slot
(`localSlot`). -/
theorem pencilRequestWord_final (ps pd : Pencil N M) (rank : RankOrder ps ranks)
    (grid : ps.parts = pd.parts) (hshape : pd.globalShape = ps.globalShape)
    (sign offset : Fin N → ℤ) (he : ∀ a, 0 < ps.globalShape a)
    (hs : ∀ a, sign a = 1 ∨ sign a = -1) (d : Fin ranks) (k len : Std.Usize)
    (logicalShape starts out0 srcShape src0 lo hi perm mem : Slice Std.Usize)
    (signs : Slice Std.I8) (offsets : Slice Std.I128)
    (hk : k.val < localLen pd (sameRankOrder rank grid) d)
    (hlen : len.val = localLen pd (sameRankOrder rank grid) d)
    (hlogical : vals logicalShape = List.ofFn (pd.layout (sameRankOrder rank grid d).val).ext)
    (hstarts : vals starts = List.ofFn (pd.layout (sameRankOrder rank grid d).val).lo)
    (hout0 : out0.length = N) (hsrc0 : src0.length = N)
    (hsrc : vals srcShape = List.ofFn ps.globalShape)
    (hsigns : signs.val.map (·.val) = List.ofFn sign)
    (hoffsets : offsets.val.map (·.val) = List.ofFn offset)
    (hlo : vals lo = List.ofFn (pd.layout (sameRankOrder rank grid d).val).lo)
    (hhi : vals hi = List.ofFn (pd.layout (sameRankOrder rank grid d).val).hi)
    (hperm : vals perm =
      List.ofFn fun q => ((pd.layout (sameRankOrder rank grid d).val).perm q).val)
    (hmem : vals mem = List.ofFn (pd.layout (sameRankOrder rank grid d).val).memExt)
    (hfit : ∏ a, ps.globalShape a ≤ Usize.max) :
    ∃ (g : Local pd (sameRankOrder rank grid) d) (out1 src1 : Slice Std.Usize) (w v : Std.Usize),
      destination_coordinate k len logicalShape starts out0 = ok (.Ok (), out1) ∧
      vals out1 = List.ofFn g.val.val ∧
      (pd.layout (sameRankOrder rank grid d).val).logicalOff g.val.val = k.val ∧
      PencilSpec.Impl.ScalarKernel.affine_coordinate out1 srcShape signs offsets src0 =
        ok (.Ok (), src1) ∧
      vals src1 = List.ofFn (requestedAffineEquiv ps pd hshape sign offset he hs g.val).val ∧
      PencilSpec.Impl.LayoutKernel.column_major_offset srcShape src1 = ok (.Ok w) ∧
      local_source_offset out1 lo hi perm mem = ok (.Ok v) ∧
      v.val = (localSlot pd (sameRankOrder rank grid) d g).val ∧
      w.val = pencilRequestWord (rank := rank) (grid := grid)
        (affine := requestedAffineEquiv ps pd hshape sign offset he hs) d
        (localSlot pd (sameRankOrder rank grid) d g) := by
  have hGpd : ∀ a, 0 < pd.globalShape a := fun a => hshape ▸ he a
  have hfitpd : ∏ a, pd.globalShape a ≤ Usize.max := hshape ▸ hfit
  have hvalid := (sameRankOrder rank grid d).prop
  obtain ⟨out1, hdc, hout1⟩ := destination_coordinate_layout
    (pd.layout (sameRankOrder rank grid d).val) pd.globalShape hGpd (box_hi_le pd hvalid) hfitpd
    k len logicalShape starts out0 hk hlen hlogical hstarts hout0
  set L := pd.layout (sameRankOrder rank grid d).val with hL
  have hext : ∀ a, 0 < L.ext a := Layout.ext_pos L (Nat.zero_lt_of_lt hk)
  have hdl := finColDecode_lt N L.ext hext k.val hk
  have hin : L.inBox (fun a => L.lo a + finColDecode N L.ext k.val a) := fun a => by
    have h1 : finColDecode N L.ext k.val a < L.hi a - L.lo a := hdl a
    constructor <;> dsimp only <;> omega
  let g : Local pd (sameRankOrder rank grid) d :=
    ⟨⟨fun a => L.lo a + finColDecode N L.ext k.val a,
      fun a => lt_of_lt_of_le (hin a).2 (box_hi_le pd hvalid a)⟩, hvalid, hin⟩
  have hlogOff : L.logicalOff g.val.val = k.val := by
    change finColMajor L.ext (fun a => L.lo a + finColDecode N L.ext k.val a - L.lo a) = k.val
    simp only [Nat.add_sub_cancel_left]
    rw [← finColOff_eq_finColMajor]
    exact finColOff_finColDecode N L.ext hext k.val hk
  have hl_out1 : out1.length = N := by rw [← vals_length, hout1, List.length_ofFn]
  have hl_src : srcShape.length = N := by rw [← vals_length, hsrc, List.length_ofFn]
  have hl_sg : signs.length = N := by simpa [Slice.length] using congrArg List.length hsigns
  have hl_of : offsets.length = N := by simpa [Slice.length] using congrArg List.length hoffsets
  have hshape_a : ∀ a (ha : a < N), (srcShape.val[a]!).val = ps.globalShape ⟨a, ha⟩ :=
    map_get_ofFn srcShape.val (fun x : Std.Usize => x.val) _ hsrc
  have hsign_a : ∀ a (ha : a < N), (signs.val[a]!).val = sign ⟨a, ha⟩ :=
    map_get_ofFn signs.val (fun x : Std.I8 => x.val) _ hsigns
  have hoff_a : ∀ a (ha : a < N), (offsets.val[a]!).val = offset ⟨a, ha⟩ :=
    map_get_ofFn offsets.val (fun x : Std.I128 => x.val) _ hoffsets
  have hout_a : ∀ a (ha : a < N), (out1.val[a]!).val = g.val.val ⟨a, ha⟩ :=
    map_get_ofFn out1.val (fun x : Std.Usize => x.val) _ hout1
  obtain ⟨res, src1, haff, hcase⟩ :=
    AffineCoordinate.affineCoordEquiv_final out1 srcShape signs offsets src0
  rw [ite_eq_right (by omega)] at hcase
  dsimp only at hcase
  rcases hcase with ⟨a, hbad, -, -⟩ | ⟨-, hok, hlen1, hval, -⟩
  · exfalso
    unfold AffineCoordinate.BadAxis at hbad
    rw [hshape_a a.val (by omega), hsign_a a.val (by omega)] at hbad
    have := he ⟨a.val, by omega⟩
    have := hs ⟨a.val, by omega⟩
    omega
  subst hok
  have hsrc1 : vals src1 =
      List.ofFn (requestedAffineEquiv ps pd hshape sign offset he hs g.val).val := by
    refine vals_eq_ofFn src1 _ (by omega) fun a ha => ?_
    have hv := hval ⟨a, by omega⟩
    dsimp only at hv
    rw [hv, hout_a a ha, hshape_a a ha, hsign_a a ha, hoff_a a ha]
    rfl
  obtain ⟨w, hw, hwv⟩ := Coords.column_major_offset_requestIndex ps
    (requestedAffineEquiv ps pd hshape sign offset he hs g.val) srcShape src1 hsrc hsrc1 hfit
  obtain ⟨v, hv, hvv⟩ := Coords.local_source_offset_localSlot pd (sameRankOrder rank grid) d g
    out1 lo hi perm mem hout1 hlo hhi hperm hmem (by have := usize_val_le_max len; omega)
  refine ⟨g, out1, src1, w, v, hdc, hout1, hlogOff, haff, hsrc1, hw, hv, hvv, ?_⟩
  rw [hwv]
  unfold pencilRequestWord
  rw [← pencilSlots_owned pd (sameRankOrder rank grid) d g, Equiv.symm_apply_apply]

/-- `incoming_source_offsets` at source rank `s` (global length and shape of the source pencil,
then its layout's range starts and ends, permutation axes and memory extents). For every request
word: below the global length it decodes to the global coordinate `g` whose request index it is,
and `local_source_offset` is `Ok` with `g`'s `localSlot` exactly when rank `s` owns `g` (otherwise
an error, `WrongOwner`); at or above the global length the decode fails (`WrongOwner`). The request
of destination `d` at ordinal `k`, received through the request exchange
(`Routes.receivedRequests` of the request words), gets the offset `Routes.sourceOffset d s k`. -/
theorem sourceOffset_final (ps pd : Pencil N M) (rank : RankOrder ps ranks)
    (grid : ps.parts = pd.parts) (affine : Global pd ≃ Global ps)
    (routes : Routes (pencilAddresses ps pd rank grid affine)) (s : Fin ranks) (word : Std.U64)
    (globalLen : Std.Usize) (shape out0 lo hi perm mem : Slice Std.Usize)
    (hglobalLen : globalLen.val = ∏ a, ps.globalShape a)
    (hshape : vals shape = List.ofFn ps.globalShape) (hout0 : out0.length = N)
    (hlo : vals lo = List.ofFn (ps.layout (rank s).val).lo)
    (hhi : vals hi = List.ofFn (ps.layout (rank s).val).hi)
    (hperm : vals perm = List.ofFn fun q => ((ps.layout (rank s).val).perm q).val)
    (hmem : vals mem = List.ofFn (ps.layout (rank s).val).memExt)
    (hlocal : localLen ps rank s ≤ Usize.max) :
    (word.val < globalLen.val →
      ∃ (g : Global ps) (out' : Slice Std.Usize),
        decode_global_coordinate word globalLen shape out0 = ok (.Ok (), out') ∧
        vals out' = List.ofFn g.val ∧ requestIndex ps g = word.val ∧
        (∀ h : ps.Owns g.val (rank s).val, ∃ v, local_source_offset out' lo hi perm mem =
          ok (.Ok v) ∧ v.val = (localSlot ps rank s ⟨g, h⟩).val) ∧
        (¬ ps.Owns g.val (rank s).val → ∃ e, local_source_offset out' lo hi perm mem = ok (.Err e))) ∧
    (globalLen.val ≤ word.val →
      ∃ out', decode_global_coordinate word globalLen shape out0 =
        ok (.Err .StructuralInconsistency, out')) ∧
    ∀ (d : Fin ranks) (k : Fin (routes.count d s)),
      word.val = routes.receivedRequests (pencilRequestWord (rank := rank) (grid := grid)
        (affine := affine)) s
          (PeerSlot.peerEquiv ranks 1 (routes.replyCount s)
            ⟨d, 0, Fin.cast (routes.replyCount_at s d).symm k⟩) →
      ∃ (out' : Slice Std.Usize) (v : Std.Usize),
        decode_global_coordinate word globalLen shape out0 = ok (.Ok (), out') ∧
        local_source_offset out' lo hi perm mem = ok (.Ok v) ∧
        v.val = (routes.sourceOffset d s k).val := by
  have hsl : shape.length = N := by rw [← vals_length, hshape, List.length_ofFn]
  have part1 : word.val < globalLen.val →
      ∃ (g : Global ps) (out' : Slice Std.Usize),
        decode_global_coordinate word globalLen shape out0 = ok (.Ok (), out') ∧
        vals out' = List.ofFn g.val ∧ requestIndex ps g = word.val ∧
        (∀ h : ps.Owns g.val (rank s).val, ∃ v, local_source_offset out' lo hi perm mem =
          ok (.Ok v) ∧ v.val = (localSlot ps rank s ⟨g, h⟩).val) ∧
        (¬ ps.Owns g.val (rank s).val →
          ∃ e, local_source_offset out' lo hi perm mem = ok (.Err e)) := by
    intro hw
    have hG : ∀ a, 0 < ps.globalShape a := pos_of_prod_pos _ (by omega)
    have hwG : word.val < ∏ a, ps.globalShape a := by omega
    obtain ⟨r, o, hdec, hacc, -⟩ :=
      Coords.decode_global_coordinate_refines_colMajorDecode word globalLen shape out0
    have hA : word.val ≤ Usize.max ∧
        Coords.DecodeAccepts word.val globalLen.val (vals shape) out0.length := by
      refine ⟨by have := usize_val_le_max globalLen; omega,
        by rw [vals_length, hsl, hout0], hw, ?_, ?_⟩
      · intro e he
        rw [hshape, List.mem_ofFn] at he
        obtain ⟨a, rfl⟩ := he
        exact hG a
      · rw [hshape, List.prod_ofFn]; exact hwG
    obtain ⟨rfl, ho⟩ := hacc hA
    rw [hshape, ← ofFn_finColDecode] at ho
    let g : Global ps := ⟨finColDecode N ps.globalShape word.val, finColDecode_lt N _ hG _ hwG⟩
    refine ⟨g, o, hdec, ho, finColOff_finColDecode N _ hG _ hwG, fun h => ?_, fun h => ?_⟩
    · exact Coords.local_source_offset_localSlot ps rank s ⟨g, h⟩ o lo hi perm mem ho hlo hhi
        hperm hmem hlocal
    · refine ⟨_, Coords.local_source_offset_structural o lo hi perm mem fun hb =>
        h ⟨(rank s).prop, fun a => ?_⟩⟩
      obtain ⟨-, -, -, -, hall⟩ := hb
      have := hall a.val (by rw [vals_length, ← vals_length, ho, List.length_ofFn]; exact a.isLt)
      rw [ho, hlo, hhi, list_ofFn_get_fin, list_ofFn_get_fin, list_ofFn_get_fin] at this
      exact ⟨this.1, this.2.1⟩
  have part2 : globalLen.val ≤ word.val →
      ∃ out', decode_global_coordinate word globalLen shape out0 =
        ok (.Err .StructuralInconsistency, out') := by
    intro hw
    obtain ⟨r, o, hdec, -, hrej⟩ :=
      Coords.decode_global_coordinate_refines_colMajorDecode word globalLen shape out0
    obtain ⟨rfl, -⟩ := hrej (fun h => by have := h.2.2.1; omega)
    exact ⟨o, hdec⟩
  refine ⟨part1, part2, fun d k hword => ?_⟩
  have hrecv := received_request_offset (ps := ps) (pd := pd) (rank := rank) (grid := grid)
    (affine := affine) routes d s k
  dsimp only at hrecv
  rw [← hword] at hrecv
  have hlt : word.val < globalLen.val := by
    rw [hword, routes.receivedRequests_value, hglobalLen]
    exact requestIndex_lt _ _
  obtain ⟨g, o, hdec, -, hidx, hown, -⟩ := part1 hlt
  have hgv : g.val = finColDecode N ps.globalShape word.val := by rw [← hidx, decode_request]
  rw [← hgv] at hrecv
  obtain ⟨v, hv, hvv⟩ := hown hrecv.1
  exact ⟨o, v, hdec, hv, hvv.trans hrecv.2⟩

end PencilSpec.Impl.Array.SpatialRemap.RouteWords
