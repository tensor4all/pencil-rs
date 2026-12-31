import Aeneas
import PencilSpec.Algorithm.Array.RegionWalk.Distributed
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared
import PencilSpec.Impl.Array.Transpose.Axes
import PencilSpec.Impl.Array.Transpose.RegionWalk

/-! The walks of a distributed transpose's peers: `permute_walk_axes` re-indexes a walk's inputs
by the wire axis order (`RegionWalk.Distributed.permuteLayout`, `permuteRegion`), and
`build_region_walk` on the peer table's send and receive regions gives `sendWalk`, `recvWalk`
and their wire-permuted forms. -/
namespace PencilSpec.Impl.Array.Transpose.PeerWalks

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
  PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.RegionWalk.Core PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open Transpose.Shared
open PencilSpec.Impl.Array.Transpose.Axes PencilSpec.Impl.Array.Transpose.RegionWalk

/-! ## `permute_walk_axes` -/

local instance : Inhabited AxisRange := ⟨⟨0#usize, 0#usize⟩⟩

lemma gather_ranges_spec (ranges : Slice AxisRange) (axes : Slice Std.Usize) (out : Slice AxisRange)
    (hb : ∀ k < axes.length, (vals axes)[k]! < ranges.length) (hl : out.length = axes.length) :
    gather_ranges ranges axes out ⦃ out' => out'.length = out.length ∧
      ∀ k < axes.length, out'.val[k]! = ranges.val[(vals axes)[k]!]! ⦄ := by
  unfold gather_ranges
  wp_loop gather_ranges_loop
    measure (fun st : Slice AxisRange × Std.Usize => axes.length - st.2.val)
    inv (fun st : Slice AxisRange × Std.Usize => st.1.length = out.length ∧ st.2.val ≤ axes.length ∧
      ∀ k < st.2.val, st.1.val[k]! = ranges.val[(vals axes)[k]!]!)
  · rintro ⟨o, k⟩ ⟨hol, hk, hv⟩
    dsimp only at hol hk hv
    unfold gather_ranges_loop.body
    by_cases hlt : k < Slice.len axes
    · have hlt' : k.val < axes.length := by simpa [Slice.len_val] using hlt
      have hax := hb k.val hlt'
      rw [vals_get axes k.val hlt'] at hax
      simp only [hlt, ↓reduceIte]
      wp_idx axes k as a rfl
      wp_bind (Slice.index_usize_spec ranges _ (by simpa using hax)) as v rfl
      wp_bind (Slice.update_spec o k _ (by rw [hol, hl]; exact hlt')) as o2 rfl
      have := slice_len_le_max axes
      wp_add_one k as k1 hk1
      wp_ok
      have hkl : k.val < o.val.length := by simp only [Slice.length] at hol hl hlt' ⊢; omega
      refine ⟨⟨by simp only [Slice.length, Slice.set_val_eq, List.length_set] at hol ⊢; exact hol,
        by omega, fun j hj => ?_⟩, by omega⟩
      rw [Slice.set_val_eq]
      by_cases hjk : j = k.val
      · subst hjk
        rw [List.getElem!_eq_getElem?_getD, List.getElem?_set_self hkl, Option.getD_some,
          vals_get axes _ hlt', List.getElem!_eq_getElem?_getD,
          List.getElem?_eq_getElem (by simpa [Slice.length] using hax), Option.getD_some]
      · rw [List.getElem!_eq_getElem?_getD, List.getElem?_set_ne (fun h => hjk h.symm),
          ← List.getElem!_eq_getElem?_getD]
        exact hv j (by omega)
    · simp only [hlt, ↓reduceIte]
      wp_ok
      exact ⟨hol, fun j hj => hv j (by simp only [Slice.length] at hj; simp at hlt; omega)⟩
  · exact ⟨rfl, Nat.zero_le _, fun j hj => absurd hj (Nat.not_lt_zero _)⟩

lemma permute_loop_spec (perm_axes wire_inv perm_out : Slice Std.Usize) (n : Std.Usize)
    (hn : n.val = perm_axes.length)
    (hb : ∀ m < perm_axes.length, (vals perm_axes)[m]! < wire_inv.length)
    (hl : perm_out.length = n.val) :
    permute_walk_axes_loop perm_axes wire_inv perm_out n 0#usize ⦃ po =>
      po.length = perm_out.length ∧
        ∀ m < n.val, (vals po)[m]! = (vals wire_inv)[(vals perm_axes)[m]!]! ⦄ := by
  wp_loop permute_walk_axes_loop
    measure (fun st : Slice Std.Usize × Std.Usize => n.val - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = perm_out.length ∧ st.2.val ≤ n.val ∧
      ∀ m < st.2.val, (vals st.1)[m]! = (vals wire_inv)[(vals perm_axes)[m]!]!)
  · rintro ⟨o, k⟩ ⟨hol, hk, hv⟩
    dsimp only at hol hk hv
    unfold permute_walk_axes_loop.body
    by_cases hlt : k < n
    · have hlt' : k.val < n.val := hlt
      have hax := hb k.val (by omega)
      rw [vals_get perm_axes k.val (by omega)] at hax
      simp only [hlt, ↓reduceIte]
      wp_bind (Slice.index_usize_spec perm_axes k (by omega)) as a rfl
      wp_bind (Slice.index_usize_spec wire_inv _ hax) as v rfl
      wp_bind (Slice.update_spec o k _ (by omega)) as o2 rfl
      have := usize_val_le_max n
      wp_add_one k as k1 hk1
      wp_ok
      refine ⟨⟨by simp only [Slice.length, Slice.set_val_eq, List.length_set] at hol ⊢; exact hol,
        by omega, fun j hj => ?_⟩, by omega⟩
      rw [vals_set]
      by_cases hjk : j = k.val
      · subst hjk
        rw [getElem!_set_eq _ _ _ _ (by rw [vals_length]; omega)]
        simp only [↓reduceIte]
        rw [vals_get perm_axes _ (by omega), vals_get wire_inv _ hax]
      · rw [List.getElem!_eq_getElem?_getD, List.getElem?_set_ne (fun h => hjk h.symm),
          ← List.getElem!_eq_getElem?_getD]
        exact hv j (by omega)
    · simp only [hlt, ↓reduceIte]
      wp_ok
      exact ⟨hol, fun j hj => hv j (by have : ¬ k.val < n.val := hlt; omega)⟩
  · exact ⟨rfl, Nat.zero_le _, fun j hj => absurd hj (Nat.not_lt_zero _)⟩

lemma ofFn_ext_get {N : ℕ} (l : List ℕ) (f : Fin N → ℕ) (hl : l.length = N)
    (h : ∀ k (hk : k < N), l[k]! = f ⟨k, hk⟩) : l = List.ofFn f := by
  apply List.ext_getElem (by simp [hl])
  intro k h1 h2
  rw [List.getElem_ofFn, ← h k (by omega), getElem_eq_getElem!]

lemma gathered_bounds {N : ℕ} (out src : Slice AxisRange) (f : Fin N → ℕ) (hl : out.length = N)
    (hsrc : ∀ k (hk : k < N), f ⟨k, hk⟩ < src.length)
    (hget : ∀ k (hk : k < N), out.val[k]! = src.val[f ⟨k, hk⟩]!) :
    starts out = List.ofFn (fun k => (starts src)[f k]!) ∧
      ends out = List.ofFn (fun k => (ends src)[f k]!) := by
  have hl' : out.val.length = N := hl
  constructor <;> refine ofFn_ext_get _ _ (by simp [starts, ends, hl']) fun k hk => ?_
  · rw [starts_get out k (by omega), starts_get src _ (hsrc k hk), getElem_eq_getElem! out.val k (by omega),
      getElem_eq_getElem! src.val _ (hsrc k hk), hget k hk]
  · rw [ends_get out k (by omega), ends_get src _ (hsrc k hk), getElem_eq_getElem! out.val k (by omega),
      getElem_eq_getElem! src.val _ (hsrc k hk), hget k hk]

/-- **`permute_walk_axes` re-indexes by `permuteLayout` and `permuteRegion`.** With the wire order
`wire_perm` of a permutation `w` (`choose_wire_permutation` returns one of the two pencils'
validated permutations) and `N`-entry outputs, `permute_walk_axes` returns `Ok`, the local box and
the memory permutation of `permuteLayout w L` and the region `permuteRegion w r`. -/
theorem permute_walk_axes_final {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) (r : Region N)
    (local_ranges region : Slice AxisRange) (perm_axes wire_perm wire_inv : Slice Std.Usize)
    (ranges_out region_out : Slice AxisRange) (perm_out : Slice Std.Usize)
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm) (hw : vals wire_perm = permVals w)
    (hwi : wire_inv.length = N) (hro : ranges_out.length = N) (hrg : region_out.length = N)
    (hpo : perm_out.length = N) :
    ∃ wi ro rgo po, permute_walk_axes local_ranges region perm_axes wire_perm wire_inv ranges_out
        region_out perm_out = ok (.Ok (), wi, ro, rgo, po) ∧
      starts ro = List.ofFn (permuteLayout w L).lo ∧ ends ro = List.ofFn (permuteLayout w L).hi ∧
      starts rgo = List.ofFn (permuteRegion w r).lo ∧ ends rgo = List.ofFn (permuteRegion w r).hi ∧
      vals po = permVals (permuteLayout w L).perm := by
  have hlr : local_ranges.length = N := by rw [← starts_length, hls, List.length_ofFn]
  have hrl : region.length = N := by rw [← starts_length, hrs, List.length_ofFn]
  have hpl : perm_axes.length = N := by rw [← vals_length, hperm]; simp [permVals]
  have hwl : wire_perm.length = N := by rw [← vals_length, hw]; simp [permVals]
  have hwget : ∀ k (hk : k < N), (vals wire_perm)[k]! = (w ⟨k, hk⟩).val := fun k hk => by
    rw [hw, permVals, list_ofFn_get! (fun p => (w p).val) k hk]
  have hpget : ∀ k (hk : k < N), (vals perm_axes)[k]! = (L.perm ⟨k, hk⟩).val := fun k hk => by
    rw [hperm, permVals, list_ofFn_get! (fun p => (L.perm p).val) k hk]
  obtain ⟨wi, hwrun, hwlen, hwi2⟩ := wp_spec_to_exists (pa_write_inverse_spec wire_perm wire_inv
    (fun a ha => by
      rw [hw, permVals, List.mem_ofFn] at ha
      obtain ⟨p, rfl⟩ := ha; rw [hwi]; exact (w p).isLt)
    (by rw [hw, permVals]; exact List.nodup_ofFn.2 (fun a b h => w.injective (Fin.ext h))))
  have hinv : ∀ (a : Fin N), (vals wi)[a.val]! = (w.symm a).val := fun a => by
    have := hwi2 (w.symm a).val (by omega)
    rwa [hwget _ (w.symm a).isLt, Fin.eta, Equiv.apply_symm_apply] at this
  obtain ⟨ro, hrorun, hrolen, hro3⟩ := wp_spec_to_exists (gather_ranges_spec local_ranges wire_perm
    ranges_out (fun k hk => by rw [hwget k (by omega), hlr]; exact Fin.isLt _) (by omega))
  obtain ⟨rgo, hrgrun, hrglen, hrg3⟩ := wp_spec_to_exists (gather_ranges_spec region wire_perm
    region_out (fun k hk => by rw [hwget k (by omega), hrl]; exact Fin.isLt _) (by omega))
  obtain ⟨po, hporun, hpolen, hpo3⟩ := wp_spec_to_exists (permute_loop_spec perm_axes wi perm_out
    (Slice.len wire_perm) (by simp [hwl, hpl])
    (fun m hm => by rw [hpget m (by omega), hwlen, hwi]; exact Fin.isLt _)
    (by simp [hwl, hpo]))
  have hlenN : (Slice.len wire_perm).val = N := by simp [hwl]
  refine ⟨wi, ro, rgo, po, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold permute_walk_axes
    dsimp only
    rw [slice_len_eq_false (by omega), slice_len_eq_false (by omega),
      slice_len_eq_false (by omega), slice_len_eq_false (by omega),
      slice_len_eq_false (by omega), slice_len_eq_false (by omega),
      slice_len_eq_false (by omega)]
    simp only [Bool.false_eq_true, ↓reduceIte, hwrun, hrorun, hrgrun, bind_ok, hporun]
  · obtain ⟨h1, -⟩ := gathered_bounds ro local_ranges (fun k => (w k).val) (by omega)
      (fun k hk => by rw [hlr]; exact (w _).isLt) (fun k hk => by rw [hro3 k (by omega), hwget k hk])
    rw [h1]; congr 1; funext k; rw [hls, list_ofFn_get! _ _ (w k).isLt]; rfl
  · obtain ⟨-, h1⟩ := gathered_bounds ro local_ranges (fun k => (w k).val) (by omega)
      (fun k hk => by rw [hlr]; exact (w _).isLt) (fun k hk => by rw [hro3 k (by omega), hwget k hk])
    rw [h1]; congr 1; funext k; rw [hle, list_ofFn_get! _ _ (w k).isLt]; rfl
  · obtain ⟨h1, -⟩ := gathered_bounds rgo region (fun k => (w k).val) (by omega)
      (fun k hk => by rw [hrl]; exact (w _).isLt) (fun k hk => by rw [hrg3 k (by omega), hwget k hk])
    rw [h1]; congr 1; funext k; rw [hrs, list_ofFn_get! _ _ (w k).isLt]; rfl
  · obtain ⟨-, h1⟩ := gathered_bounds rgo region (fun k => (w k).val) (by omega)
      (fun k hk => by rw [hrl]; exact (w _).isLt) (fun k hk => by rw [hrg3 k (by omega), hwget k hk])
    rw [h1]; congr 1; funext k; rw [hre, list_ofFn_get! _ _ (w k).isLt]; rfl
  · refine ofFn_ext_get _ _ (by rw [vals_length, hpolen, hpo]) fun m hm => ?_
    rw [hpo3 m (by omega), hpget m hm, hinv]
    rfl

/-! ## Coverage finals (#445, 6b2b): the peers' walks -/

section Walks

variable {n M : ℕ}

lemma permuteLayout_memExt {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) :
    (permuteLayout w L).memExt = L.memExt := by
  funext p; simp [Layout.memExt, Layout.ext, permuteLayout]

lemma permuteLayout_localLen {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) :
    (permuteLayout w L).localLen = L.localLen := by
  rw [Layout.localLen_eq_memProd, Layout.localLen_eq_memProd, permuteLayout_memExt]

/-- A peer region with elements passes the walk preflight against the box it was cut from. -/
lemma send_preflight (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ)
    (hpos : 0 < sendSize PS PD t c k) : Preflight (PS.layout c) (sendRegion PS PD t c k) :=
  preflight_inter_left _ _ _ (lo_lt_hi_of_size_pos _ hpos)

lemma recv_preflight (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (j : ℕ)
    (hpos : 0 < recvSize PS PD t c j) : Preflight (PD.layout c) (recvRegion PS PD t c j) :=
  preflight_inter_right _ _ _ (lo_lt_hi_of_size_pos _ hpos)

/-- **`region_walk` of the send region is `sendWalk`.** On the pencil's local box, memory shape
and permutation and the send region `build_peer_metadata` stores for peer coordinate `k`
(`PeerTable.peer_regions_final`), a nonempty region makes `build_region_walk` return the walk
`sendWalk`: start, run and outer counts, run stride, strides, extents and the largest offset,
which is inside the local box. -/
theorem send_walk_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ)
    (local_ranges region : Slice AxisRange) (shape_memory perm_axes stride_out extent_out : Slice Std.Usize)
    (hls : starts local_ranges = List.ofFn (PS.box c).lo)
    (hle : ends local_ranges = List.ofFn (PS.box c).hi)
    (hrs : starts region = List.ofFn (sendRegion PS PD t c k).lo)
    (hre : ends region = List.ofFn (sendRegion PS PD t c k).hi)
    (hperm : vals perm_axes = permVals PS.perm)
    (hshape : vals shape_memory = List.ofFn (PS.layout c).memExt)
    (hso : stride_out.length = n + 1) (heo : extent_out.length = n + 1)
    (hmax : (PS.layout c).localLen ≤ Usize.max) (hpos : 0 < sendSize PS PD t c k) :
    ∃ summary s e, build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out = ok (.Ok summary, s, e) ∧
      summary.start.val = (sendWalk PS PD t c k).start ∧
      summary.outer_len.val = (sendWalk PS PD t c k).outerLen ∧
      summary.run_len.val = (sendWalk PS PD t c k).runLen ∧
      summary.run_stride.val = (sendWalk PS PD t c k).runStride ∧
      vals s = List.ofFn (sendWalk PS PD t c k).stride ∧
      vals e = List.ofFn (sendWalk PS PD t c k).extent ∧
      summary.max_offset.val = (sendWalk PS PD t c k).start +
        ∑ a, ((sendWalk PS PD t c k).extent a - 1) * (sendWalk PS PD t c k).stride a ∧
      summary.max_offset.val < (PS.layout c).localLen :=
  build_region_walk_refines_regionWalk local_ranges shape_memory perm_axes region stride_out
    extent_out (PS.layout c) (sendRegion PS PD t c k) hls hle hrs hre hperm hshape hso heo
    (send_preflight PS PD t c k hpos) hmax

/-- **`region_walk` of the receive region is `recvWalk`.** As `send_walk_final`, on the
destination pencil's box and the receive region of peer coordinate `j`. -/
theorem recv_walk_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (j : ℕ)
    (local_ranges region : Slice AxisRange) (shape_memory perm_axes stride_out extent_out : Slice Std.Usize)
    (hls : starts local_ranges = List.ofFn (PD.box c).lo)
    (hle : ends local_ranges = List.ofFn (PD.box c).hi)
    (hrs : starts region = List.ofFn (recvRegion PS PD t c j).lo)
    (hre : ends region = List.ofFn (recvRegion PS PD t c j).hi)
    (hperm : vals perm_axes = permVals PD.perm)
    (hshape : vals shape_memory = List.ofFn (PD.layout c).memExt)
    (hso : stride_out.length = n + 1) (heo : extent_out.length = n + 1)
    (hmax : (PD.layout c).localLen ≤ Usize.max) (hpos : 0 < recvSize PS PD t c j) :
    ∃ summary s e, build_region_walk local_ranges shape_memory perm_axes region stride_out
        extent_out = ok (.Ok summary, s, e) ∧
      summary.start.val = (recvWalk PS PD t c j).start ∧
      summary.outer_len.val = (recvWalk PS PD t c j).outerLen ∧
      summary.run_len.val = (recvWalk PS PD t c j).runLen ∧
      summary.run_stride.val = (recvWalk PS PD t c j).runStride ∧
      vals s = List.ofFn (recvWalk PS PD t c j).stride ∧
      vals e = List.ofFn (recvWalk PS PD t c j).extent ∧
      summary.max_offset.val = (recvWalk PS PD t c j).start +
        ∑ a, ((recvWalk PS PD t c j).extent a - 1) * (recvWalk PS PD t c j).stride a ∧
      summary.max_offset.val < (PD.layout c).localLen :=
  build_region_walk_refines_regionWalk local_ranges shape_memory perm_axes region stride_out
    extent_out (PD.layout c) (recvRegion PS PD t c j) hls hle hrs hre hperm hshape hso heo
    (recv_preflight PS PD t c j hpos) hmax

/-- The walk of a permuted layout and region from `permute_walk_axes`'s outputs. -/
lemma permuted_walk {N : ℕ} (w : Equiv.Perm (Fin (N + 1))) (L : Layout (N + 1)) (r : Region (N + 1))
    (h : Preflight L r) (hmax : L.localLen ≤ Usize.max)
    (local_ranges region : Slice AxisRange) (shape_memory perm_axes wire_perm wire_inv : Slice Std.Usize)
    (ranges_out region_out : Slice AxisRange) (perm_out stride_out extent_out : Slice Std.Usize)
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm) (hshape : vals shape_memory = List.ofFn L.memExt)
    (hw : vals wire_perm = permVals w)
    (hwi : wire_inv.length = N + 1) (hro : ranges_out.length = N + 1)
    (hrg : region_out.length = N + 1) (hpo : perm_out.length = N + 1)
    (hso : stride_out.length = N + 1) (heo : extent_out.length = N + 1) :
    ∃ wi ro rgo po, permute_walk_axes local_ranges region perm_axes wire_perm wire_inv ranges_out
        region_out perm_out = ok (.Ok (), wi, ro, rgo, po) ∧
      ∃ summary s e, build_region_walk ro shape_memory po rgo stride_out extent_out =
          ok (.Ok summary, s, e) ∧
        summary.start.val = (regionWalk (permuteLayout w L) (permuteRegion w r)).start ∧
        summary.outer_len.val = (regionWalk (permuteLayout w L) (permuteRegion w r)).outerLen ∧
        summary.run_len.val = (regionWalk (permuteLayout w L) (permuteRegion w r)).runLen ∧
        summary.run_stride.val = (regionWalk (permuteLayout w L) (permuteRegion w r)).runStride ∧
        vals s = List.ofFn (regionWalk (permuteLayout w L) (permuteRegion w r)).stride ∧
        vals e = List.ofFn (regionWalk (permuteLayout w L) (permuteRegion w r)).extent ∧
        summary.max_offset.val = (regionWalk (permuteLayout w L) (permuteRegion w r)).start +
          ∑ a, ((regionWalk (permuteLayout w L) (permuteRegion w r)).extent a - 1) *
            (regionWalk (permuteLayout w L) (permuteRegion w r)).stride a ∧
        summary.max_offset.val < L.localLen := by
  obtain ⟨wi, ro, rgo, po, hrun, h1, h2, h3, h4, h5⟩ := permute_walk_axes_final w L r local_ranges
    region perm_axes wire_perm wire_inv ranges_out region_out perm_out hls hle hrs hre hperm hw hwi
    hro hrg hpo
  refine ⟨wi, ro, rgo, po, hrun, ?_⟩
  have hb := build_region_walk_refines_regionWalk ro shape_memory po rgo stride_out extent_out
    (permuteLayout w L) (permuteRegion w r) h1 h2 h3 h4 h5
    (by rw [hshape, permuteLayout_memExt]) hso heo (Preflight.permute w h)
    (by rw [permuteLayout_localLen]; exact hmax)
  rwa [permuteLayout_localLen] at hb

/-- **`permuted_region_walk` of the send region is `permutedSendWalk`.** `permute_walk_axes` on
the source pencil's box and permutation and the send region of peer coordinate `k` under the wire
order `w`, then `build_region_walk` on its outputs, gives the walk `permutedSendWalk` of a
nonempty region, whose largest offset is inside the local box. -/
theorem permuted_send_walk_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ)
    (w : Equiv.Perm (Fin (n + 1)))
    (local_ranges region : Slice AxisRange) (shape_memory perm_axes wire_perm wire_inv : Slice Std.Usize)
    (ranges_out region_out : Slice AxisRange) (perm_out stride_out extent_out : Slice Std.Usize)
    (hls : starts local_ranges = List.ofFn (PS.box c).lo)
    (hle : ends local_ranges = List.ofFn (PS.box c).hi)
    (hrs : starts region = List.ofFn (sendRegion PS PD t c k).lo)
    (hre : ends region = List.ofFn (sendRegion PS PD t c k).hi)
    (hperm : vals perm_axes = permVals PS.perm)
    (hshape : vals shape_memory = List.ofFn (PS.layout c).memExt)
    (hw : vals wire_perm = permVals w)
    (hwi : wire_inv.length = n + 1) (hro : ranges_out.length = n + 1)
    (hrg : region_out.length = n + 1) (hpo : perm_out.length = n + 1)
    (hso : stride_out.length = n + 1) (heo : extent_out.length = n + 1)
    (hmax : (PS.layout c).localLen ≤ Usize.max) (hpos : 0 < sendSize PS PD t c k) :
    ∃ wi ro rgo po, permute_walk_axes local_ranges region perm_axes wire_perm wire_inv ranges_out
        region_out perm_out = ok (.Ok (), wi, ro, rgo, po) ∧
      ∃ summary s e, build_region_walk ro shape_memory po rgo stride_out extent_out =
          ok (.Ok summary, s, e) ∧
        summary.start.val = (permutedSendWalk PS PD t w c k).start ∧
        summary.outer_len.val = (permutedSendWalk PS PD t w c k).outerLen ∧
        summary.run_len.val = (permutedSendWalk PS PD t w c k).runLen ∧
        summary.run_stride.val = (permutedSendWalk PS PD t w c k).runStride ∧
        vals s = List.ofFn (permutedSendWalk PS PD t w c k).stride ∧
        vals e = List.ofFn (permutedSendWalk PS PD t w c k).extent ∧
        summary.max_offset.val = (permutedSendWalk PS PD t w c k).start +
          ∑ a, ((permutedSendWalk PS PD t w c k).extent a - 1) *
            (permutedSendWalk PS PD t w c k).stride a ∧
        summary.max_offset.val < (PS.layout c).localLen :=
  permuted_walk w (PS.layout c) (sendRegion PS PD t c k) (send_preflight PS PD t c k hpos) hmax
    local_ranges region shape_memory perm_axes wire_perm wire_inv ranges_out region_out perm_out
    stride_out extent_out hls hle hrs hre hperm hshape hw hwi hro hrg hpo hso heo

/-- **`permuted_region_walk` of the receive region is `permutedRecvWalk`.** As
`permuted_send_walk_final`, on the destination pencil's box and the receive region of peer
coordinate `j`. -/
theorem permuted_recv_walk_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (j : ℕ)
    (w : Equiv.Perm (Fin (n + 1)))
    (local_ranges region : Slice AxisRange) (shape_memory perm_axes wire_perm wire_inv : Slice Std.Usize)
    (ranges_out region_out : Slice AxisRange) (perm_out stride_out extent_out : Slice Std.Usize)
    (hls : starts local_ranges = List.ofFn (PD.box c).lo)
    (hle : ends local_ranges = List.ofFn (PD.box c).hi)
    (hrs : starts region = List.ofFn (recvRegion PS PD t c j).lo)
    (hre : ends region = List.ofFn (recvRegion PS PD t c j).hi)
    (hperm : vals perm_axes = permVals PD.perm)
    (hshape : vals shape_memory = List.ofFn (PD.layout c).memExt)
    (hw : vals wire_perm = permVals w)
    (hwi : wire_inv.length = n + 1) (hro : ranges_out.length = n + 1)
    (hrg : region_out.length = n + 1) (hpo : perm_out.length = n + 1)
    (hso : stride_out.length = n + 1) (heo : extent_out.length = n + 1)
    (hmax : (PD.layout c).localLen ≤ Usize.max) (hpos : 0 < recvSize PS PD t c j) :
    ∃ wi ro rgo po, permute_walk_axes local_ranges region perm_axes wire_perm wire_inv ranges_out
        region_out perm_out = ok (.Ok (), wi, ro, rgo, po) ∧
      ∃ summary s e, build_region_walk ro shape_memory po rgo stride_out extent_out =
          ok (.Ok summary, s, e) ∧
        summary.start.val = (permutedRecvWalk PS PD t w c j).start ∧
        summary.outer_len.val = (permutedRecvWalk PS PD t w c j).outerLen ∧
        summary.run_len.val = (permutedRecvWalk PS PD t w c j).runLen ∧
        summary.run_stride.val = (permutedRecvWalk PS PD t w c j).runStride ∧
        vals s = List.ofFn (permutedRecvWalk PS PD t w c j).stride ∧
        vals e = List.ofFn (permutedRecvWalk PS PD t w c j).extent ∧
        summary.max_offset.val = (permutedRecvWalk PS PD t w c j).start +
          ∑ a, ((permutedRecvWalk PS PD t w c j).extent a - 1) *
            (permutedRecvWalk PS PD t w c j).stride a ∧
        summary.max_offset.val < (PD.layout c).localLen :=
  permuted_walk w (PD.layout c) (recvRegion PS PD t c j) (recv_preflight PS PD t c j hpos) hmax
    local_ranges region shape_memory perm_axes wire_perm wire_inv ranges_out region_out perm_out
    stride_out extent_out hls hle hrs hre hperm hshape hw hwi hro hrg hpo hso heo

end Walks

end PencilSpec.Impl.Array.Transpose.PeerWalks
