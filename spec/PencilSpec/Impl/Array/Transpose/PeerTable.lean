import Aeneas
import PencilSpec.Impl.Array.Transpose.PreflightCommon

/-! Refinement of the peer table that `build_peer_metadata` (`transpose.rs`) builds: the
`intersect_ranges` calls on the local and peer boxes give `TransposeDistributed.{sendRegion,
recvRegion}`; `fill_peer_segments` gives the region sizes `sendSize`/`recvSize`, the
coordinate-order displacements `sendDisp`/`recvDisp`, and `TransposeExecution.{planPeers,
Setting.peers}` under the F4 premise `RankIsCoord`; `workspace_requirements` on that table gives
the workspace lengths `sendLen`/`recvLen`. -/
namespace PencilSpec.Impl.Array.Transpose.PeerTable

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeExecution
open Transpose.Regions Transpose.Shared Transpose.PreflightCounts Transpose.PreflightCommon

/-! ## `peer_segment` and `fill_peer_segments` -/

/-- `region_spatial_len` of a region whose size fits `usize` is that size. -/
lemma region_len_ok {N : ℕ} (region : Slice AxisRange) (r : Region N)
    (hs : starts region = List.ofFn r.lo) (he : ends region = List.ofFn r.hi)
    (hle : ∀ a, r.lo a ≤ r.hi a) (hmax : r.size ≤ Usize.max) :
    ∃ v : Std.Usize, region_spatial_len region = ok (.Ok v) ∧ v.val = r.size := by
  obtain ⟨res, hres, hspec, -, hval⟩ := region_spatial_len_refines_spec region r hs he hle
  cases res with
  | Ok v => exact ⟨v, hres, hval v rfl⟩
  | Err e =>
    exfalso
    have hprod : (List.ofFn r.ext).prod = r.size := by rw [List.prod_ofFn]; rfl
    unfold PencilSpec.Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec at hspec
    rw [hprod] at hspec
    split_ifs at hspec

theorem peer_segment_spec {N : ℕ} (sr rr : Slice AxisRange) (rs rv : Region N)
    (hss : starts sr = List.ofFn rs.lo) (hse : ends sr = List.ofFn rs.hi)
    (hrs : starts rr = List.ofFn rv.lo) (hre : ends rr = List.ofFn rv.hi)
    (hsle : ∀ a, rs.lo a ≤ rs.hi a) (hrle : ∀ a, rv.lo a ≤ rv.hi a)
    (rank coord sd rd : Std.Usize)
    (hs : sd.val + rs.size ≤ Usize.max) (hr : rd.val + rv.size ≤ Usize.max) :
    ∃ sl rl ns nr : Std.Usize, peer_segment sr rr rank coord sd rd =
        ok (.Ok (⟨rank, coord, sl, rl, sd, rd⟩, ns, nr)) ∧
      sl.val = rs.size ∧ rl.val = rv.size ∧ ns.val = sd.val + rs.size ∧
      nr.val = rd.val + rv.size := by
  obtain ⟨sl, hsl, hslv⟩ := region_len_ok sr rs hss hse hsle (by omega)
  obtain ⟨rl, hrl, hrlv⟩ := region_len_ok rr rv hrs hre hrle (by omega)
  have hs' := Usize.checked_add_bv_spec sd sl
  have hr' := Usize.checked_add_bv_spec rd rl
  cases hsa : Usize.checked_add sd sl with
  | none => rw [hsa] at hs'; omega
  | some ns =>
    rw [hsa] at hs'
    cases hra : Usize.checked_add rd rl with
    | none => rw [hra] at hr'; omega
    | some nr =>
      rw [hra] at hr'
      refine ⟨sl, rl, ns, nr, ?_, hslv, hrlv, by rw [hs'.2.1, hslv], by rw [hr'.2.1, hrlv]⟩
      unfold peer_segment
      simp [hsl, hrl, hsa, hra, lift, core.result.Result.Insts.CoreOpsTry.branch]

/-- The send (or receive) regions of the first `count` peers: peer `i`'s region is
`s[i * N..(i + 1) * N]`. -/
def RegionsAt {N : ℕ} (s : Slice AxisRange) (rs : ℕ → Region N) (count : ℕ) : Prop :=
  ∀ i < count, starts (sub s (i * N) (i * N + N)) = List.ofFn (rs i).lo ∧
    ends (sub s (i * N) (i * N + N)) = List.ofFn (rs i).hi

/-- Peer `i` of a filled table: rank `i`, the coordinate it had, the sizes of its two regions and
the prefix sums of the earlier peers' sizes. -/
def SegAt {N : ℕ} (rs rv : ℕ → Region N) (coord : Std.Usize) (i : ℕ) (s : PeerSegment) : Prop :=
  s.rank.val = i ∧ s.coordinate = coord ∧ s.send_len.val = (rs i).size ∧
    s.receive_len.val = (rv i).size ∧
    s.send_displacement.val = PeerSlot.disp (fun j => (rs j).size) i ∧
    s.receive_displacement.val = PeerSlot.disp (fun j => (rv j).size) i

private lemma disp_step (size : ℕ → ℕ) {i n : ℕ} (hi : i < n) :
    PeerSlot.disp size i + size i ≤ PeerSlot.disp size n := by
  rw [← PeerSlot.disp_succ]; exact PeerSlot.disp_mono size (by omega)

theorem fill_peer_segments_spec {N : ℕ} (send recv : Slice AxisRange) (n : Std.Usize)
    (segs : Slice PeerSegment) (rs rv : ℕ → Region N) (hn : n.val = N)
    (hsl : send.length = segs.length * N) (hrl : recv.length = segs.length * N)
    (hs : RegionsAt send rs segs.length) (hr : RegionsAt recv rv segs.length)
    (hsle : ∀ i a, (rs i).lo a ≤ (rs i).hi a) (hrle : ∀ i a, (rv i).lo a ≤ (rv i).hi a)
    (hst : PeerSlot.disp (fun j => (rs j).size) segs.length ≤ Usize.max)
    (hrt : PeerSlot.disp (fun j => (rv j).size) segs.length ≤ Usize.max) :
    ∃ out, fill_peer_segments send recv n segs = ok (.Ok (), out) ∧
      out.length = segs.length ∧
      ∀ i (h : i < out.val.length) (h' : i < segs.val.length),
        SegAt rs rv (segs.val[i]).coordinate i (out.val[i]) := by
  have hmax : segs.length * N ≤ Usize.max := hsl ▸ slice_len_le_max send
  unfold fill_peer_segments
  have hc := Usize.checked_mul_bv_spec (Slice.len segs) n
  cases hm : Usize.checked_mul (Slice.len segs) n with
  | none => rw [hm] at hc; simp [Slice.length, hn] at hc hmax; omega
  | some axes =>
  rw [hm] at hc
  have ha : axes.val = segs.length * N := by simpa [Slice.length, hn] using hc.2.1
  have n1 : (Slice.len send != axes) = false := usize_bne_false (by rw [ha, ← hsl]; rfl)
  have n2 : (Slice.len recv != axes) = false := usize_bne_false (by rw [ha, ← hrl]; rfl)
  simp only [lift, bind_ok]
  rw [hm]
  simp only [n1, n2, Bool.false_eq_true, ite_false]
  suffices hloop : fill_peer_segments_loop send recv n segs 0#usize 0#usize 0#usize 0#usize ⦃ p =>
      p.1 = .Ok () ∧ p.2.length = segs.length ∧ ∀ i (h : i < p.2.val.length)
        (h' : i < segs.val.length), SegAt rs rv (segs.val[i]).coordinate i (p.2.val[i]) ⦄ by
    obtain ⟨⟨r, out⟩, hrun, hr1, hpost⟩ := wp_spec_to_exists hloop
    dsimp only at hr1
    subst hr1
    exact ⟨out, hrun, hpost⟩
  wp_slice_loop' fill_peer_segments_loop body fill_peer_segments_loop.body
    measure (fun st : Slice PeerSegment × Std.Usize × Std.Usize × Std.Usize × Std.Usize =>
      segs.length - st.2.2.2.2.val)
    inv (fun st : Slice PeerSegment × Std.Usize × Std.Usize × Std.Usize × Std.Usize =>
      st.2.2.2.2.val ≤ segs.length ∧ st.1.length = segs.length ∧
      st.2.2.2.1.val = st.2.2.2.2.val * N ∧
      st.2.1.val = PeerSlot.disp (fun j => (rs j).size) st.2.2.2.2.val ∧
      st.2.2.1.val = PeerSlot.disp (fun j => (rv j).size) st.2.2.2.2.val ∧
      (∀ j (h : j < st.1.val.length) (h' : j < segs.val.length), j < st.2.2.2.2.val →
        SegAt rs rv (segs.val[j]).coordinate j (st.1.val[j])) ∧
      (∀ j (h : j < st.1.val.length) (h' : j < segs.val.length), st.2.2.2.2.val ≤ j →
        st.1.val[j] = segs.val[j]))
    as ⟨segs1, sd, rd, at', i⟩ ⟨hi, hlen1, hat, hsd, hrd, hdone, hrest⟩ if hlt | hge
  · have hlt' : i.val < segs.length := by rw [← hlen1]; exact hlt
    have hstep : (i.val + 1) * N ≤ segs.length * N := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hstep
    have hnext : at'.val + n.val ≤ Usize.max := by rw [hat, hn]; omega
    wp_bind (Usize.add_spec hnext) as next hnextv
    have hnv : next.val = i.val * N + N := by rw [hnextv, hat, hn]
    rw [range_index_eq send at' next (by omega) (by rw [hnv, hsl]; omega),
      range_index_eq recv at' next (by omega) (by rw [hnv, hrl]; omega)]
    simp only [bind_ok]
    wp_idx segs1 i as x rfl
    obtain ⟨hss, hse⟩ := hs i.val hlt'
    obtain ⟨hrs, hre⟩ := hr i.val hlt'
    have hnv' : at'.val + N = next.val := by rw [hnv, hat]
    rw [← hat, hnv'] at hss hse hrs hre
    obtain ⟨sl, rl, ns, nr, hseg, hslv, hrlv, hnsv, hnrv⟩ := peer_segment_spec _ _ (rs i.val)
      (rv i.val) hss hse hrs hre (hsle i.val) (hrle i.val) i (segs1.val[i.val]).coordinate sd rd
      (by rw [hsd]; exact le_trans (disp_step _ hlt') hst)
      (by rw [hrd]; exact le_trans (disp_step _ hlt') hrt)
    rw [hseg]
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    simp only [slice_update_ok _ _ _ hlt, bind_ok]
    wp_step_i segs1 i as j hj
    simp only [WP.spec_ok]
    have hcoord : (segs1.val[i.val]).coordinate = (segs.val[i.val]'(by
        simpa [Slice.length] using hlt')).coordinate := by
      rw [hrest i.val hlt _ (le_refl _)]
    refine ⟨⟨by omega, by simp [Slice.length] at hlen1 ⊢; exact hlen1, by rw [hj, hnv, Nat.add_mul,
      Nat.one_mul], by rw [hj, hnsv, hsd, PeerSlot.disp_succ], by rw [hj, hnrv, hrd,
      PeerSlot.disp_succ], fun k hk hk' hki => ?_, fun k hk hk' hki => ?_⟩, by omega⟩
    · simp only [Slice.set_val_eq, List.getElem_set] at hk ⊢
      by_cases hk2 : i.val = k
      · subst hk2
        simp only [↓reduceIte]
        exact ⟨rfl, hcoord, hslv, hrlv, by rw [← hsd], by rw [← hrd]⟩
      · simp only [hk2, ↓reduceIte]
        exact hdone k (by simpa using hk) hk' (by omega)
    · simp only [Slice.set_val_eq, List.getElem_set] at hk ⊢
      have hik : ¬ i.val = k := by omega
      simp only [hik, ↓reduceIte]
      exact hrest k (by simpa using hk) hk' (by omega)
  · simp only [WP.spec_ok]
    have hge' : segs.length ≤ i.val := by rw [← hlen1]; exact hge
    refine ⟨trivial, hlen1, fun k hk hk' => hdone k hk hk' ?_⟩
    simp [Slice.length] at hge'; omega
  · refine ⟨by simp, rfl, by simp, by simp [PeerSlot.disp], by simp [PeerSlot.disp],
      fun k _ _ hk => absurd hk (by simp), fun k _ _ _ => rfl⟩

/-! ## The peer table of a pencil pair -/

lemma inter_lo_le {N : ℕ} (r₁ r₂ : Region N) (a : Fin N) :
    (r₁.inter r₂).lo a ≤ (r₁.inter r₂).hi a := by
  simp only [Region.inter]; split_ifs <;> omega

/-- The send sizes in coordinate order add up to the disps' total, the source box. -/
lemma sendSize_total {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t)
    (c : Fin M → ℕ) (hc : PD.Valid c) :
    PeerSlot.disp (sendSize PS PD t c) (PS.parts t) = (PS.layout c).localLen := by
  rw [← sum_sendSize PS PD t h c hc]
  unfold PeerSlot.disp
  rw [Finset.sum_range]

lemma recvSize_total {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t)
    (c : Fin M → ℕ) (hc : PD.Valid c) :
    PeerSlot.disp (recvSize PS PD t c) (PS.parts t) = (PD.layout c).localLen := by
  rw [← sum_recvSize PS PD t h c hc]
  unfold PeerSlot.disp
  rw [Finset.sum_range]

/-- `fill_peer_segments` on the regions `build_peer_metadata` wrote, peer `j` with its coordinate
`lookup j`: every peer gets its rank, its coordinate, the sizes of its regions and, by
`RankIsCoord`, the coordinate-order displacements. -/
theorem fill_peer_table_spec {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c)
    (lookup : Fin (PS.parts t) → ℕ) (rankIsCoord : RankIsCoord lookup)
    (send recv : Slice AxisRange) (n : Std.Usize) (segs : Slice PeerSegment) (hn : n.val = N)
    (hcoord : segs.val.map (·.coordinate.val) = List.ofFn lookup)
    (hsl : send.length = PS.parts t * N) (hrl : recv.length = PS.parts t * N)
    (hs : ∀ j : Fin (PS.parts t),
      starts (sub send (j * N) (j * N + N)) = List.ofFn (sendRegion PS PD t c (lookup j)).lo ∧
      ends (sub send (j * N) (j * N + N)) = List.ofFn (sendRegion PS PD t c (lookup j)).hi)
    (hr : ∀ j : Fin (PS.parts t),
      starts (sub recv (j * N) (j * N + N)) = List.ofFn (recvRegion PS PD t c (lookup j)).lo ∧
      ends (sub recv (j * N) (j * N + N)) = List.ofFn (recvRegion PS PD t c (lookup j)).hi)
    (hsrc : (PS.layout c).localLen ≤ Usize.max) (hdst : (PD.layout c).localLen ≤ Usize.max) :
    ∃ out, fill_peer_segments send recv n segs = ok (.Ok (), out) ∧
      out.length = PS.parts t ∧
      ∀ i (hi : i < out.val.length), ∃ hp : i < PS.parts t,
        (out.val[i]).rank.val = i ∧ (out.val[i]).coordinate.val = lookup ⟨i, hp⟩ ∧
        (out.val[i]).send_len.val = sendSize PS PD t c (lookup ⟨i, hp⟩) ∧
        (out.val[i]).receive_len.val = recvSize PS PD t c (lookup ⟨i, hp⟩) ∧
        (out.val[i]).send_displacement.val = sendDisp PS PD t c (lookup ⟨i, hp⟩) ∧
        (out.val[i]).receive_displacement.val = recvDisp PS PD t c (lookup ⟨i, hp⟩) := by
  have hlen : segs.length = PS.parts t := by
    simpa [Slice.length] using congrArg List.length hcoord
  have hlk (j : Fin (PS.parts t)) : lookup j = j.val := rankIsCoord j
  have hsAt : RegionsAt send (sendRegion PS PD t c) segs.length := by
    intro i hi
    have := hs ⟨i, hlen ▸ hi⟩
    rwa [hlk] at this
  have hrAt : RegionsAt recv (recvRegion PS PD t c) segs.length := by
    intro i hi
    have := hr ⟨i, hlen ▸ hi⟩
    rwa [hlk] at this
  obtain ⟨out, hrun, hout, hseg⟩ := fill_peer_segments_spec send recv n segs
    (sendRegion PS PD t c) (recvRegion PS PD t c) hn (by rw [hlen]; exact hsl)
    (by rw [hlen]; exact hrl) hsAt hrAt (fun _ _ => inter_lo_le _ _ _) (fun _ _ => inter_lo_le _ _ _)
    (by rw [hlen]; exact le_trans (le_of_eq (sendSize_total PS PD t h c hc)) hsrc)
    (by rw [hlen]; exact le_trans (le_of_eq (recvSize_total PS PD t h c hc)) hdst)
  refine ⟨out, hrun, hout.trans hlen, fun i hi => ?_⟩
  have hi' : i < segs.val.length := by
    have : out.val.length = segs.val.length := by simpa [Slice.length] using hout
    omega
  have hp : i < PS.parts t := by rw [← hlen]; simpa [Slice.length] using hi'
  obtain ⟨hrank, hco, hsl', hrl', hsd, hrd⟩ := hseg i hi hi'
  have hc' : (segs.val[i]).coordinate.val = lookup ⟨i, hp⟩ := by
    have := congrArg (fun l => l[i]?) hcoord
    simp only [List.getElem?_map, List.getElem?_ofFn] at this
    rw [List.getElem?_eq_getElem hi'] at this
    simpa [hp] using this
  refine ⟨hp, hrank, by rw [hco, hc'], ?_, ?_, ?_, ?_⟩ <;> rw [hlk ⟨i, hp⟩]
  · exact hsl'
  · exact hrl'
  · exact hsd
  · exact hrd

/-! ## The workspace lengths -/

private lemma requirementsStep_some {usizeMax countMax : ℕ} {mode : TransportMode} {batch : ℕ}
    {acc x : ℕ × ℕ} {seg : PeerSpatialSegment}
    (h : requirementsStep usizeMax countMax mode batch acc seg = some x) :
    x = (acc.1 + seg.sendSpatialLen * batch, acc.2 + seg.recvSpatialLen * batch) := by
  rw [requirementsStep_eq] at h
  unfold workspaceRequirementsStep at h
  split_ifs at h
  exact (Option.some.inj h).symm

private lemma requirements_fold_some {usizeMax countMax : ℕ} {mode : TransportMode} {batch : ℕ}
    (peers : List PeerSpatialSegment) (acc x : ℕ × ℕ)
    (h : peers.foldlM (requirementsStep usizeMax countMax mode batch) acc = some x) :
    x = (acc.1 + (peers.map (·.sendSpatialLen)).sum * batch,
      acc.2 + (peers.map (·.recvSpatialLen)).sum * batch) := by
  induction peers generalizing acc with
  | nil => simp at h; subst h; simp
  | cons p ps ih =>
    simp only [List.foldlM_cons] at h
    cases hstep : requirementsStep usizeMax countMax mode batch acc p with
    | none => rw [hstep] at h; cases h
    | some y =>
      rw [hstep] at h
      have := ih y h
      rw [requirementsStep_some hstep] at this
      rw [this]
      simp only [List.map_cons, List.sum_cons, Prod.mk.injEq]
      constructor <;> ring

/-- The model's send and receive spatial lengths of `planPeers`, in rank order, add up to the
displacement totals. -/
private lemma planPeers_sums {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (lookup : Fin (PS.parts t) → ℕ) (rankIsCoord : RankIsCoord lookup) :
    ((planPeers PS PD t c lookup).map (·.seg.sendSpatialLen)).sum =
        PeerSlot.disp (sendSize PS PD t c) (PS.parts t) ∧
      ((planPeers PS PD t c lookup).map (·.seg.recvSpatialLen)).sum =
        PeerSlot.disp (recvSize PS PD t c) (PS.parts t) := by
  obtain rfl : lookup = fun j => j.val := funext rankIsCoord
  simp only [planPeers, List.map_ofFn, Function.comp_def, List.sum_ofFn, PeerSlot.disp]
  exact ⟨(Finset.sum_range _).symm, (Finset.sum_range _).symm⟩

/-! ## Coverage finals (#445, 6b2a) -/

/-- The two reservations of `build_peer_metadata`, each with `?`: `try_with_capacity(peer_count)`
for the segments, then `try_with_capacity(2 * peer_count)` for the regions. `allocation` glue:
`allocSegments` and `allocRegions` say whether each `try_reserve_exact` succeeds; `error-mapping`:
`try_with_capacity` maps its error to `PreparationFailed`. A failed reservation returns before any
kernel runs and before any segment or region exists. -/
def reservePeers (allocSegments allocRegions : Bool) :
    core.result.Result Unit TransposeKernelError :=
  if !allocSegments then .Err .PreparationFailed
  else if !allocRegions then .Err .PreparationFailed
  else .Ok ()

/-- The staged outcome of `build_peer_metadata`: a failed reservation is `PreparationFailed`;
`P`, which states the kernels on the reserved table, is required only after both succeed. -/
lemma reservePeers_staged (allocSegments allocRegions : Bool) {P : Prop}
    (hp : allocSegments = true → allocRegions = true → P) :
    (allocSegments = false ∨ allocRegions = false →
      reservePeers allocSegments allocRegions = .Err .PreparationFailed) ∧
    (allocSegments = true → allocRegions = true →
      reservePeers allocSegments allocRegions = .Ok () ∧ P) := by
  refine ⟨fun h => ?_, fun ha hb => ⟨by simp [reservePeers, ha, hb], hp ha hb⟩⟩
  rcases h with h | h <;> simp [reservePeers, h]

/-- `build_peer_metadata`'s two `intersect_ranges` calls for the peer at coordinate `k`. A failed
reservation returns `PreparationFailed` before them. After both reservations, with the peer's
boxes and the peer's two `N`-entry entries of the reserved regions vector, this rank's source box
with the peer's destination box is `TransposeDistributed.sendRegion`, and the peer's source box
with this rank's destination box is `recvRegion`. -/
theorem peer_regions_final {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ)
    (sourceLocal destinationLocal : Slice AxisRange)
    (hsl : starts sourceLocal = List.ofFn (PS.box c).lo)
    (hsh : ends sourceLocal = List.ofFn (PS.box c).hi)
    (hdl : starts destinationLocal = List.ofFn (PD.box c).lo)
    (hdh : ends destinationLocal = List.ofFn (PD.box c).hi)
    (allocSegments allocRegions : Bool) :
    (allocSegments = false ∨ allocRegions = false →
      reservePeers allocSegments allocRegions = .Err .PreparationFailed) ∧
    (allocSegments = true → allocRegions = true →
      reservePeers allocSegments allocRegions = .Ok () ∧
      ∀ sourcePeer destinationPeer sendOut recvOut : Slice AxisRange,
        starts sourcePeer = List.ofFn (PS.box (Function.update c t k)).lo →
        ends sourcePeer = List.ofFn (PS.box (Function.update c t k)).hi →
        starts destinationPeer = List.ofFn (PD.box (Function.update c t k)).lo →
        ends destinationPeer = List.ofFn (PD.box (Function.update c t k)).hi →
        sendOut.length = N → recvOut.length = N →
        (∃ out, intersect_ranges sourceLocal destinationPeer sendOut = ok (.Ok (), out) ∧
          starts out = List.ofFn (sendRegion PS PD t c k).lo ∧
          ends out = List.ofFn (sendRegion PS PD t c k).hi) ∧
        (∃ out, intersect_ranges sourcePeer destinationLocal recvOut = ok (.Ok (), out) ∧
          starts out = List.ofFn (recvRegion PS PD t c k).lo ∧
          ends out = List.ofFn (recvRegion PS PD t c k).hi)) :=
  reservePeers_staged allocSegments allocRegions fun _ _ _ _ sendOut recvOut hsp hsq hdp hdq hso
    hro =>
    ⟨intersect_ranges_final sourceLocal _ sendOut _ _ hsl hsh hdp hdq hso,
      intersect_ranges_final _ destinationLocal recvOut _ _ hsp hsq hdl hdh hro⟩

/-- `fill_peer_segments` on the regions `build_peer_metadata` wrote. A failed reservation returns
`PreparationFailed` before it. After both reservations, on the reserved segments (peer `j` with
coordinate `lookup j`) and the two halves of the reserved regions vector, peer `j`'s spatial
lengths are `sendSize`/`recvSize` and its displacements `sendDisp`/`recvDisp` of its coordinate
`lookup j`, in coordinate order by `RankIsCoord`. -/
theorem peer_segments_final {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c)
    (lookup : Fin (PS.parts t) → ℕ) (rankIsCoord : RankIsCoord lookup)
    (n : Std.Usize) (hn : n.val = N)
    (hsrc : (PS.layout c).localLen ≤ Usize.max) (hdst : (PD.layout c).localLen ≤ Usize.max)
    (allocSegments allocRegions : Bool) :
    (allocSegments = false ∨ allocRegions = false →
      reservePeers allocSegments allocRegions = .Err .PreparationFailed) ∧
    (allocSegments = true → allocRegions = true →
      reservePeers allocSegments allocRegions = .Ok () ∧
      ∀ (send recv : Slice AxisRange) (segs : Slice PeerSegment),
        segs.val.map (·.coordinate.val) = List.ofFn lookup →
        send.length = PS.parts t * N → recv.length = PS.parts t * N →
        (∀ j : Fin (PS.parts t),
          starts (sub send (j * N) (j * N + N)) = List.ofFn (sendRegion PS PD t c (lookup j)).lo ∧
          ends (sub send (j * N) (j * N + N)) = List.ofFn (sendRegion PS PD t c (lookup j)).hi) →
        (∀ j : Fin (PS.parts t),
          starts (sub recv (j * N) (j * N + N)) = List.ofFn (recvRegion PS PD t c (lookup j)).lo ∧
          ends (sub recv (j * N) (j * N + N)) = List.ofFn (recvRegion PS PD t c (lookup j)).hi) →
        ∃ out, fill_peer_segments send recv n segs = ok (.Ok (), out) ∧
          out.length = PS.parts t ∧
          ∀ i (hi : i < out.val.length), ∃ hp : i < PS.parts t,
            (out.val[i]).send_len.val = sendSize PS PD t c (lookup ⟨i, hp⟩) ∧
            (out.val[i]).receive_len.val = recvSize PS PD t c (lookup ⟨i, hp⟩) ∧
            (out.val[i]).send_displacement.val = sendDisp PS PD t c (lookup ⟨i, hp⟩) ∧
            (out.val[i]).receive_displacement.val = recvDisp PS PD t c (lookup ⟨i, hp⟩)) :=
  reservePeers_staged allocSegments allocRegions fun _ _ send recv segs hcoord hsl hrl hs hr => by
    obtain ⟨out, hrun, hlen, hseg⟩ := fill_peer_table_spec PS PD t h c hc lookup rankIsCoord send
      recv n segs hn hcoord hsl hrl hs hr hsrc hdst
    refine ⟨out, hrun, hlen, fun i hi => ?_⟩
    obtain ⟨hp, -, -, h1, h2, h3, h4⟩ := hseg i hi
    exact ⟨hp, h1, h2, h3, h4⟩

/-- `fill_peer_segments` on the regions `build_peer_metadata` wrote. A failed reservation returns
`PreparationFailed` before it. After both reservations, the table gives the ranks, coordinates and
segments of `TransposeExecution.planPeers`. `regionBoundsOk` is outside this construction-time
final: the table has no such field, and `prepare_full` derives the verdict later from each
execution's key (`check_peer_regions`), so this final does not establish it. -/
theorem plan_peers_final {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c)
    (lookup : Fin (PS.parts t) → ℕ) (rankIsCoord : RankIsCoord lookup)
    (n : Std.Usize) (hn : n.val = N)
    (hsrc : (PS.layout c).localLen ≤ Usize.max) (hdst : (PD.layout c).localLen ≤ Usize.max)
    (allocSegments allocRegions : Bool) :
    (allocSegments = false ∨ allocRegions = false →
      reservePeers allocSegments allocRegions = .Err .PreparationFailed) ∧
    (allocSegments = true → allocRegions = true →
      reservePeers allocSegments allocRegions = .Ok () ∧
      ∀ (send recv : Slice AxisRange) (segs : Slice PeerSegment),
        segs.val.map (·.coordinate.val) = List.ofFn lookup →
        send.length = PS.parts t * N → recv.length = PS.parts t * N →
        (∀ j : Fin (PS.parts t),
          starts (sub send (j * N) (j * N + N)) = List.ofFn (sendRegion PS PD t c (lookup j)).lo ∧
          ends (sub send (j * N) (j * N + N)) = List.ofFn (sendRegion PS PD t c (lookup j)).hi) →
        (∀ j : Fin (PS.parts t),
          starts (sub recv (j * N) (j * N + N)) = List.ofFn (recvRegion PS PD t c (lookup j)).lo ∧
          ends (sub recv (j * N) (j * N + N)) = List.ofFn (recvRegion PS PD t c (lookup j)).hi) →
        ∃ out, fill_peer_segments send recv n segs = ok (.Ok (), out) ∧
          out.val.map (fun s => (s.rank.val, s.coordinate.val, segModel s)) =
            (planPeers PS PD t c lookup).map (fun p => (p.peerRank, p.peerCoord, p.seg))) :=
  reservePeers_staged allocSegments allocRegions fun _ _ send recv segs hcoord hsl hrl hs hr => by
    obtain ⟨out, hrun, hlen, hseg⟩ := fill_peer_table_spec PS PD t h c hc lookup rankIsCoord send
      recv n segs hn hcoord hsl hrl hs hr hsrc hdst
    refine ⟨out, hrun, ?_⟩
    have hl : out.val.length = PS.parts t := by simpa [Slice.length] using hlen
    apply List.ext_getElem (by simp [planPeers, hl])
    intro i h1 h2
    have hi : i < out.val.length := by simpa using h1
    obtain ⟨hp, h0, h1', h2', h3, h4, h5⟩ := hseg i hi
    simp only [List.getElem_map, planPeers, List.getElem_ofFn, segModel, h0, h1', h2', h3, h4, h5]

/-- `TransposeExecution.Setting.peers` of rank `r` is the table `build_peer_metadata` builds there
after both reservations (`plan_peers_final` on the setting's pencils, changed axis, coordinates and
lookup); a failed reservation returns `PreparationFailed`. As in `plan_peers_final`,
`regionBoundsOk` is outside this final. -/
theorem setting_peers_final {N M k : ℕ} (T : Setting N M k) (r : Fin k)
    (rankIsCoord : RankIsCoord T.lookup) (n : Std.Usize) (hn : n.val = N)
    (hsrc : (T.source.layout (T.coords r)).localLen ≤ Usize.max)
    (hdst : (T.destination.layout (T.coords r)).localLen ≤ Usize.max)
    (allocSegments allocRegions : Bool) :
    (allocSegments = false ∨ allocRegions = false →
      reservePeers allocSegments allocRegions = .Err .PreparationFailed) ∧
    (allocSegments = true → allocRegions = true →
      reservePeers allocSegments allocRegions = .Ok () ∧
      ∀ (send recv : Slice AxisRange) (segs : Slice PeerSegment),
        segs.val.map (·.coordinate.val) = List.ofFn T.lookup →
        send.length = T.source.parts T.axis * N → recv.length = T.source.parts T.axis * N →
        (∀ j : Fin (T.source.parts T.axis),
          starts (sub send (j * N) (j * N + N)) =
              List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.lookup j)).lo ∧
            ends (sub send (j * N) (j * N + N)) =
              List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.lookup j)).hi) →
        (∀ j : Fin (T.source.parts T.axis),
          starts (sub recv (j * N) (j * N + N)) =
              List.ofFn (recvRegion T.source T.destination T.axis (T.coords r) (T.lookup j)).lo ∧
            ends (sub recv (j * N) (j * N + N)) =
              List.ofFn (recvRegion T.source T.destination T.axis (T.coords r) (T.lookup j)).hi) →
        ∃ out, fill_peer_segments send recv n segs = ok (.Ok (), out) ∧
          out.val.map (fun s => (s.rank.val, s.coordinate.val, segModel s)) =
            (T.peers r).map (fun p => (p.peerRank, p.peerCoord, p.seg))) :=
  plan_peers_final T.source T.destination T.axis T.change (T.coords r) (T.valid r) T.lookup
    rankIsCoord n hn hsrc hdst allocSegments allocRegions

/-- `workspace_requirements` on the plan's table (`plan_peers_final`) is
`TransposePreflight.requirements` of the `planPeers` segments, `CountOverflow` for `none`, and a
success returns the workspace lengths `TransposeDistributed.sendLen` and `recvLen`. -/
theorem workspace_lengths_final {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (lookup : Fin (PS.parts t) → ℕ) (rankIsCoord : RankIsCoord lookup)
    (segs : Slice PeerSegment)
    (hsegs : segs.val.map segModel = (planPeers PS PD t c lookup).map (·.seg))
    (batch countMax : Std.Usize) (mode : TransportMode) :
    ∃ res, workspace_requirements segs batch (decide (mode = .allToAllv)) countMax = ok res ∧
      resModel (fun p => (p.1.val, p.2.val)) res = some (countOr (requirements Usize.max
        countMax.val mode ((planPeers PS PD t c lookup).map (·.seg)) batch.val)) ∧
      ∀ s r, res = .Ok (s, r) →
        s.val = sendLen PS PD t c batch.val ∧ r.val = recvLen PS PD t c batch.val := by
  obtain ⟨res, hrun, hmodel⟩ := workspace_requirements_final segs batch countMax mode
  rw [hsegs] at hmodel
  refine ⟨res, hrun, hmodel, fun s r hres => ?_⟩
  subst hres
  have hreq : requirements Usize.max countMax.val mode ((planPeers PS PD t c lookup).map (·.seg))
      batch.val = some (s.val, r.val) := by
    cases hq : requirements Usize.max countMax.val mode
        ((planPeers PS PD t c lookup).map (·.seg)) batch.val with
    | none => rw [hq] at hmodel; simp [resModel, countOr] at hmodel
    | some x => rw [hq] at hmodel; simp [resModel, countOr] at hmodel; rw [hmodel]
  have := requirements_fold_some _ (0, 0) _ hreq
  obtain ⟨hsend, hrecv⟩ := planPeers_sums PS PD t c lookup rankIsCoord
  simp only [List.map_map, Function.comp_def, Prod.mk.injEq, Nat.zero_add] at this
  rw [hsend, hrecv] at this
  exact ⟨this.1, this.2⟩

end PencilSpec.Impl.Array.Transpose.PeerTable
