import Aeneas
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Impl.ScalarKernel
import PencilSpec.Impl.SpatialRemapKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ScalarKernelRefinement
import PencilSpec.Impl.Array.SpatialRemap.Partition
import PencilSpec.Impl.Array.SpatialRemap.RequestBuffer

/-!
# Owners and owner routes: `owner_coordinates`, `count_owners`

`owner_rank` (`spatial_remap.rs`) passes a source global coordinate, the source global shape, the
spatial axis of each topology axis and the process grid to the extracted `owner_coordinates`, then
maps the coordinates to a rank with `MpiTopology::rank_at` (native `MPI_Cart_rank`, modelled by the
inverse of `Routing.RankOrder`). `owner_coordinates_final` shows the coordinates are those of
`Routing.owner`.

`build_owner_routes` makes one route per destination slot, sorts the routes by
`(owner, destination_offset)` with `sort_unstable_by_key` (`sort` glue: a permutation whose owners
are nondecreasing), counts them per owner with the extracted `count_owners` and takes the exclusive
prefix sums with `prefix_displacements`. `sorted_routes_permutation` turns one route per slot and
the sort into the `permutation` of `Routes.ofPermutation`; `count_owners_ofPermutation_final` shows
that the counts, the displacements and the sorted destination slots are the `count` and `order` of
`Routes.ofPermutation`.
-/

namespace PencilSpec.Impl.Array.SpatialRemap.OwnerRoutes

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed (Pencil)
open PencilSpec.Algorithm.Array.SpatialRemap.Routing
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Array.SpatialRemap.AffineAndOwner (partitionOwner)

/-- `axis_owner` on an in-range spatial axis whose coordinate `i` lies inside the extent `e`:
`Ok`, with the owner that `partitionOwner` finds. -/
private lemma axis_owner_ok (global shape : Slice Std.Usize) (spatial parts : Std.Usize)
    (i e : ℕ) (hsp : spatial.val < global.length) (hsh : spatial.val < shape.length)
    (hi : (global.val[spatial.val]!).val = i) (he : (shape.val[spatial.val]!).val = e)
    (hp : parts.val ≠ 0) (hlt : i < e) :
    ∃ owner : Std.Usize,
      PencilSpec.Impl.ScalarKernel.axis_owner global shape spatial parts = ok (.Ok owner) ∧
      partitionOwner i e parts.val = some owner.val := by
  obtain ⟨r, hr, hcase⟩ := ScalarKernelRefinement.partition_owner_final
    global.val[spatial.val]! shape.val[spatial.val]! parts
  rw [ite_eq_right hp, ite_eq_right (by omega)] at hcase
  obtain ⟨owner, rfl, hown, -⟩ := hcase
  refine ⟨owner, ?_, hi ▸ he ▸ hown⟩
  have hnot : ¬ (spatial ≥ Slice.len global) := by
    rw [ge_iff_le, not_le, lt_slice_len_iff]; exact hsp
  rw [← getElem_eq_getElem! _ _ hsp, ← getElem_eq_getElem! _ _ hsh] at hr
  simp only [PencilSpec.Impl.ScalarKernel.axis_owner, hnot, ↓reduceIte,
    slice_index_ok global spatial hsp, slice_index_ok shape spatial hsh, bind_ok]
  exact hr

/-- The `owner_coordinates` loop from axis `0` on matching lengths: every axis succeeds and
writes the owner's topology coordinate. -/
private lemma owner_loop_spec {N M ranks : ℕ} (p : Pencil N M) (rank : RankOrder p ranks)
    (g : Global p) (global shape decomposition grid out : Slice Std.Usize)
    (hg : vals global = List.ofFn g.val) (hs : vals shape = List.ofFn p.globalShape)
    (hd : vals decomposition = List.ofFn fun t => (p.dec t).val)
    (hgrid : vals grid = List.ofFn p.parts) (hout : out.length = M) :
    PencilSpec.Impl.ScalarKernel.owner_coordinates_loop global shape decomposition grid out
      (Slice.len out) 0#usize ⦃ r => r.1 = .Ok () ∧ r.2.length = M ∧
        ∀ t : Fin M, (r.2.val[t.val]!).val = (rank (owner p rank g)).val t ⦄ := by
  have hgl : global.length = N := by simpa using congrArg List.length hg
  have hsl : shape.length = N := by simpa using congrArg List.length hs
  have hdl : decomposition.length = M := by simpa using congrArg List.length hd
  have hrl : grid.length = M := by simpa using congrArg List.length hgrid
  wp_usize_loop PencilSpec.Impl.ScalarKernel.owner_coordinates_loop
    body PencilSpec.Impl.ScalarKernel.owner_coordinates_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => M - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.2.val ≤ M ∧ st.1.length = M ∧
      ∀ t : Fin M, t.val < st.2.val → (st.1.val[t.val]!).val = (rank (owner p rank g)).val t)
    as ⟨s, k⟩ ⟨hk, hsM, hpre⟩ if hlt | hge
  · have hkM : k.val < M := by simpa [hout] using hlt
    have : k.val < decomposition.length := by omega
    have : k.val < grid.length := by omega
    have hks : k.val < s.length := by omega
    wp_idx decomposition k as x hx
    wp_idx grid k as y hy
    have hxv : x.val = (p.dec ⟨k.val, hkM⟩).val := by
      rw [hx, ← vals_get decomposition k.val (by omega), hd, list_ofFn_get! _ _ hkM]
    have hyv : y.val = p.parts ⟨k.val, hkM⟩ := by
      rw [hy, ← vals_get grid k.val (by omega), hgrid, list_ofFn_get! _ _ hkM]
    have hxN : x.val < global.length := by rw [hxv, hgl]; exact (p.dec _).isLt
    have hxS : x.val < shape.length := by rw [hxv, hsl]; exact (p.dec _).isLt
    have hgv : (global.val[x.val]!).val = g.val (p.dec ⟨k.val, hkM⟩) := by
      have h : (vals global)[x.val]! = g.val (p.dec ⟨k.val, hkM⟩) := by
        rw [hg, hxv, list_ofFn_get_fin]
      rwa [vals_get global x.val hxN, getElem_eq_getElem!] at h
    have hsv : (shape.val[x.val]!).val = p.globalShape (p.dec ⟨k.val, hkM⟩) := by
      have h : (vals shape)[x.val]! = p.globalShape (p.dec ⟨k.val, hkM⟩) := by
        rw [hs, hxv, list_ofFn_get_fin]
      rwa [vals_get shape x.val hxS, getElem_eq_getElem!] at h
    obtain ⟨o, ho, hown⟩ := axis_owner_ok global shape x y _ _ hxN hxS hgv hsv
      (by rw [hyv]; exact (p.parts_pos _).ne') (g.prop _)
    rw [hyv] at hown
    have hov : o.val = (rank (owner p rank g)).val ⟨k.val, hkM⟩ :=
      Option.some.inj (hown.symm.trans (owner_search p rank g _))
    simp only [ho, bind_ok]
    wp_try_ok o
    wp_upd s k o as s1 rfl
    have := slice_len_le_max s
    wp_add_one k as k1 hk1
    wp_ok
    refine ⟨⟨by omega, by simp [hsM], fun a ha => ?_⟩, by omega⟩
    have hset : (s.set k o).val[a.val]! = if k.val = a.val then o else s.val[a.val]! := by
      rw [Slice.set_val_eq]; exact getElem!_set_eq _ _ _ _ hks
    rcases Nat.lt_succ_iff_lt_or_eq.1 (hk1 ▸ ha) with ha | ha
    · rw [hset, ite_eq_right (by omega)]; exact hpre a ha
    · obtain rfl : a = ⟨k.val, hkM⟩ := Fin.ext ha
      rw [hset, ite_eq_left rfl, hov]
  · have : M ≤ k.val := by simpa [hout] using hge
    wp_ok ⟨rfl, hsM, fun t => hpre t (by omega)⟩
  · exact ⟨by simp, hout, fun t ht => by simp at ht⟩

/-- `owner_coordinates` of an in-range global coordinate `g` of pencil `p` (its global shape, the
spatial axis of each topology axis and the process grid): `Ok`, with the topology coordinates of
`Routing.owner p rank g`; any `rank_at` that inverts the rank order maps them to that owner. -/
theorem owner_coordinates_final {N M ranks : ℕ} (p : Pencil N M) (rank : RankOrder p ranks)
    (g : Global p) (global shape decomposition grid out : Slice Std.Usize)
    (hg : vals global = List.ofFn g.val) (hs : vals shape = List.ofFn p.globalShape)
    (hd : vals decomposition = List.ofFn fun t => (p.dec t).val)
    (hgrid : vals grid = List.ofFn p.parts) (hout : out.length = M) :
    ∃ out', PencilSpec.Impl.ScalarKernel.owner_coordinates global shape decomposition grid out =
        ok (.Ok (), out') ∧
      vals out' = List.ofFn (rank (owner p rank g)).val ∧
      ∀ rankAt : (Fin M → ℕ) → ℕ, (∀ r : Fin ranks, rankAt (rank r).val = r.val) →
        rankAt (fun t => (vals out')[t.val]!) = (owner p rank g).val := by
  have hgl : global.length = N := by simpa using congrArg List.length hg
  have hsl : shape.length = N := by simpa using congrArg List.length hs
  have hdl : decomposition.length = M := by simpa using congrArg List.length hd
  have hrl : grid.length = M := by simpa using congrArg List.length hgrid
  have hcall : PencilSpec.Impl.ScalarKernel.owner_coordinates global shape decomposition grid out =
      PencilSpec.Impl.ScalarKernel.owner_coordinates_loop global shape decomposition grid out
        (Slice.len out) 0#usize := by
    simp only [PencilSpec.Impl.ScalarKernel.owner_coordinates,
      slice_len_eq_false (hdl.trans hout.symm), slice_len_eq_false (hrl.trans hout.symm),
      slice_len_eq_false (hsl.trans hgl.symm), Bool.false_eq_true, ↓reduceIte]
  obtain ⟨⟨res, out'⟩, hres, hok, hlen, hval⟩ := wp_spec_to_exists
    (owner_loop_spec p rank g global shape decomposition grid out hg hs hd hgrid hout)
  dsimp only at hok hlen hval
  subst hok
  have hv : vals out' = List.ofFn (rank (owner p rank g)).val := by
    refine List.ext_getElem (by simp [hlen]) fun i h1 h2 => ?_
    have hi : i < M := by simpa using h2
    rw [vals_getElem, List.getElem_ofFn, ← hval ⟨i, hi⟩, getElem_eq_getElem!]
  refine ⟨out', hcall.trans hres, hv, fun rankAt hrank => ?_⟩
  have hfun : (fun t : Fin M => (vals out')[t.val]!) = (rank (owner p rank g)).val := by
    funext t; rw [hv, list_ofFn_get_fin]
  rw [hfun]; exact hrank _

/-- `build_owner_routes` up to the sort: route `k` (`k < dstLen d`) serves the destination slot
`slot k` with that slot's owner and request word, distinct routes serve distinct slots, and the sort
`σ` makes the owners nondecreasing. Then the sorted routes serve the slots of a permutation, as
`Routes.ofPermutation` and `RequestBuffer.requestBuffer_final` take them. -/
theorem sorted_routes_permutation {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ}
    (address : Addresses ranks srcLen dstLen) (word : ∀ d, Fin (dstLen d) → ℕ) (d : Fin ranks)
    (slot : Fin (dstLen d) → Fin (dstLen d)) (hslot : Function.Injective slot)
    (route : Fin (dstLen d) → PencilSpec.Impl.SpatialRemapKernel.RequestRoute)
    (hroute : ∀ k, (route k).owner.val = (address ⟨d, slot k⟩).1.val ∧
      (route k).global_index.val = word d (slot k) ∧
      (route k).destination_offset.val = (slot k).val)
    (σ : Equiv.Perm (Fin (dstLen d))) (sorted : Slice PencilSpec.Impl.SpatialRemapKernel.RequestRoute)
    (hlen : sorted.length = dstLen d)
    (hsorted : ∀ j : Fin (dstLen d), sorted.val[j.val]? = some (route (σ j)))
    (hmono : Monotone fun j : Fin (dstLen d) => (route (σ j)).owner.val) :
    ∃ permutation : Equiv.Perm (Fin (dstLen d)),
      sorted.length = dstLen d ∧
      (∀ k : Fin (dstLen d),
        (sorted.val[k.val]!).owner.val = (address ⟨d, permutation k⟩).1.val ∧
        (sorted.val[k.val]!).global_index.val = word d (permutation k) ∧
        (sorted.val[k.val]!).destination_offset.val = (permutation k).val) ∧
      Monotone fun k : Fin (dstLen d) => (sorted.val[k.val]!).owner.val := by
  have hget : ∀ j : Fin (dstLen d), sorted.val[j.val]! = route (σ j) := fun j => by
    rw [getElem!_def, hsorted j]
  refine ⟨σ.trans (Equiv.ofBijective slot (Finite.injective_iff_bijective.mp hslot)), hlen,
    fun k => ?_, fun a b hab => ?_⟩
  · rw [hget k]; exact hroute (σ k)
  · simp only [hget]; exact hmono hab

open Finset in
/-- In a monotone sequence, the indices whose value is below `s` are the first `card` indices. -/
private lemma lt_iff_lt_card {n : ℕ} {f : Fin n → ℕ} (hf : Monotone f) (s : ℕ) (k : Fin n) :
    f k < s ↔ k.val < (univ.filter fun j => f j < s).card := by
  constructor
  · intro hk
    have hsub : Iic k ⊆ univ.filter fun j => f j < s := fun j hj => by
      simp only [mem_filter, mem_univ, true_and]; exact (hf (mem_Iic.1 hj)).trans_lt hk
    have h := card_le_card hsub
    rw [Fin.card_Iic] at h; omega
  · intro hk
    by_contra hns
    have hsub : (univ.filter fun j => f j < s) ⊆ Iio k := fun j hj => by
      simp only [mem_filter, mem_univ, true_and] at hj
      exact mem_Iio.2 (lt_of_not_ge fun hkj => hns ((hf hkj).trans_lt hj))
    have h := card_le_card hsub
    rw [Fin.card_Iio] at h; omega

open Finset in
private lemma card_lt_succ {n : ℕ} (f : Fin n → ℕ) (s : ℕ) :
    (univ.filter fun j => f j < s + 1).card =
      (univ.filter fun j => f j < s).card + (univ.filter fun j => f j = s).card := by
  rw [← card_union_of_disjoint (disjoint_filter.2 fun j _ h1 h2 => by omega)]
  congr 1; ext j; simp only [mem_filter, mem_univ, true_and, mem_union]; omega

open Finset in
/-- The `k`-th element of an interval `[m, m + card)` of `Fin n` is `m + k`. -/
private lemma orderEmbOfFin_interval {n m : ℕ} (S : Finset (Fin n)) (hle : m + S.card ≤ n)
    (hS : ∀ j : Fin n, j ∈ S ↔ m ≤ j.val ∧ j.val < m + S.card) (k : Fin S.card) :
    (S.orderEmbOfFin rfl k).val = m + k.val := by
  have h := orderEmbOfFin_unique (s := S) rfl
    (f := fun k : Fin S.card => (⟨m + k.val, by omega⟩ : Fin n))
    (fun k => (hS _).2 ⟨by simp, by simp [k.isLt]⟩) (fun a b hab => by simpa using hab)
  rw [← h]

private lemma prefixSum_succ (c : List ℤ) (p : ℕ) :
    Partition.prefixSum c (p + 1) = Partition.prefixSum c p + c[p]! := by
  unfold Partition.prefixSum
  rw [List.take_add_one]
  cases h : c[p]? <;> simp [h, List.getElem!_eq_getElem?_getD]

open PencilSpec.Impl.SpatialRemapKernel in
/-- The number of routes among the first `i` whose owner is `s`. -/
private def ownerCount (routes : Slice RequestRoute) (i s : ℕ) : ℕ :=
  ((Finset.range i).filter fun j => (routes.val[j]!).owner.val = s).card

open PencilSpec.Impl.SpatialRemapKernel in
private lemma ownerCount_succ (routes : Slice RequestRoute) (i s : ℕ) :
    ownerCount routes (i + 1) s =
      ownerCount routes i s + if (routes.val[i]!).owner.val = s then 1 else 0 := by
  unfold ownerCount
  rw [Finset.range_add_one, Finset.filter_insert]
  split_ifs
  · rw [Finset.card_insert_of_notMem (by simp)]
  · rfl

open PencilSpec.Impl.SpatialRemapKernel in
private lemma ownerCount_mono (routes : Slice RequestRoute) (s : ℕ) {i n : ℕ} (h : i ≤ n) :
    ownerCount routes i s ≤ ownerCount routes n s :=
  Finset.card_le_card (Finset.filter_subset_filter _ (Finset.range_mono h))

open PencilSpec.Impl.SpatialRemapKernel in
/-- The `count_owners` loop on routes whose owners are below `ranks` and a zeroed count buffer of
`ranks` entries: `Ok` with the owner counts, or `MpiCountOverflow` when some owner count exceeds
`i32::MAX`. -/
private lemma count_loop_spec (routes : Slice RequestRoute) (counts : Slice Std.I32) (ranks : ℕ)
    (hown : ∀ j < routes.length, (routes.val[j]!).owner.val < ranks)
    (hcounts : counts.length = ranks) (hzero : ∀ i < ranks, (ivals counts)[i]! = 0) :
    count_owners_loop routes counts 0#usize ⦃ r =>
      (r.1 = .Ok () ∧ r.2.length = ranks ∧
        ∀ s < ranks, (ivals r.2)[s]! = (ownerCount routes routes.length s : ℤ)) ∨
      (r.1 = .Err .MpiCountOverflow ∧
        ∃ s < ranks, I32.max < (ownerCount routes routes.length s : ℤ)) ⦄ := by
  wp_usize_loop count_owners_loop body count_owners_loop.body
    measure (fun st : Slice Std.I32 × Std.Usize => routes.length - st.2.val)
    inv (fun st : Slice Std.I32 × Std.Usize => st.2.val ≤ routes.length ∧ st.1.length = ranks ∧
      ∀ s < ranks, (ivals st.1)[s]! = (ownerCount routes st.2.val s : ℤ))
    as ⟨c, i⟩ ⟨hi, hc, hpre⟩ if hlt | hge
  · have hn : i.val < routes.length := by simpa using hlt
    wp_idx routes i as rr hrr
    have hroi : (routes.val[i.val]!).owner.val = rr.owner.val := by
      rw [hrr, getElem_eq_getElem!]
    have hro : rr.owner.val < ranks := hroi ▸ hown _ hn
    have hoc : rr.owner.val < c.length := by omega
    have hnot : ¬ (rr.owner ≥ Slice.len c) := by
      rw [ge_iff_le, not_le, lt_slice_len_iff]; exact hoc
    rw [ite_eq_right hnot]
    wp_idx c rr.owner as x hx
    have hxv : x.val = (ownerCount routes i.val rr.owner.val : ℤ) := by
      rw [hx, ← ivals_get c _ hoc, hpre _ hro]
    have hsucc := ownerCount_succ routes i.val rr.owner.val
    rw [ite_eq_left hroi] at hsucc
    by_cases hmax : x = core.num.I32.MAX
    · rw [ite_eq_left hmax]
      have hxm : x.val = I32.max := by
        rw [hmax]; simp [core.num.I32.MAX, I32.rMax, I32.max_eq]
      have hmono := ownerCount_mono routes rr.owner.val (show i.val + 1 ≤ routes.length by omega)
      apply (WP.spec_ok _).2
      refine Or.inr ⟨rfl, rr.owner.val, hro, ?_⟩
      omega
    · rw [ite_eq_right hmax]
      have hxm : x.val ≠ I32.max := fun h => hmax (IScalar.eq_of_val_eq (by
        rw [h]; simp [core.num.I32.MAX, I32.rMax, I32.max_eq]))
      have hx0 : 0 ≤ x.val := by omega
      have hxle : x.val ≤ I32.max := by scalar_tac
      wp_bind (I32.add_spec (x := x) (y := 1#i32) (by scalar_tac) (by scalar_tac)) as y hy
      wp_upd c rr.owner y as c1 rfl
      have := slice_len_le_max routes
      wp_add_one i as i1 hi1
      wp_ok
      refine ⟨⟨by omega, by simp [hc], fun s hs => ?_⟩, by omega⟩
      rw [ivals_set, getElem!_set_eq _ _ _ _ (by simpa using hoc), hi1, ownerCount_succ, hroi]
      split_ifs with h
      · subst h; rw [hy, hxv]; simp
      · rw [hpre s hs]; simp
  · have : routes.length ≤ i.val := by simpa using hge
    wp_ok (Or.inl ⟨rfl, hc, fun s hs => by rw [hpre s hs, show i.val = routes.length by omega]⟩)
  · exact ⟨by simp, hcounts, fun s hs => by rw [hzero s hs]; simp [ownerCount]⟩

/-- `count_owners` and `prefix_displacements` on the owner-sorted routes of destination rank `d`
(route `k` serves slot `permutation d k` with that slot's owner) and a zeroed count buffer of one
entry per rank: if every owner count fits `i32`, the counts are the `count` of
`Routes.ofPermutation`, otherwise the result is `MpiCountOverflow`. With the counts in place,
`prefix_displacements` returns the route total `dstLen d` and the displacements
`PeerSlot.disp (reqCount d)` when every displacement fits `i32` (otherwise `MpiCountOverflow`), and
the sorted route at displacement `disp s + k` serves the slot `order d s k`. -/
theorem count_owners_ofPermutation_final {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ}
    {address : Addresses ranks srcLen dstLen} (permutation : ∀ d, Equiv.Perm (Fin (dstLen d)))
    (d : Fin ranks) (routes : Slice PencilSpec.Impl.SpatialRemapKernel.RequestRoute)
    (counts disps : Slice Std.I32) (hlen : routes.length = dstLen d)
    (hroute : ∀ k : Fin (dstLen d),
      (routes.val[k.val]!).owner.val = (address ⟨d, permutation d k⟩).1.val ∧
      (routes.val[k.val]!).destination_offset.val = (permutation d k).val)
    (hsorted : Monotone fun k : Fin (dstLen d) => (routes.val[k.val]!).owner.val)
    (hcounts : counts.length = ranks) (hzero : ∀ i < ranks, (ivals counts)[i]! = 0)
    (hdisps : disps.length = ranks) :
    ∃ r counts', PencilSpec.Impl.SpatialRemapKernel.count_owners routes counts = ok (r, counts') ∧
      ((∀ s : Fin ranks,
          (Routes.ofPermutation (address := address) permutation).count d s ≤ I32.max) →
        r = .Ok () ∧
        (∀ s : Fin ranks, (ivals counts')[s.val]! =
          (Routes.ofPermutation (address := address) permutation).count d s) ∧
        ∃ r' disps', PencilSpec.Impl.SpatialRemapKernel.prefix_displacements counts' disps =
            ok (r', disps') ∧
          ((∀ s : Fin ranks, PeerSlot.disp
              ((Routes.ofPermutation (address := address) permutation).reqCount d) s.val ≤
                I32.max) →
            ∃ total : Std.Usize, r' = .Ok total ∧ total.val = dstLen d ∧
              (∀ s : Fin ranks, (ivals disps')[s.val]! = PeerSlot.disp
                ((Routes.ofPermutation (address := address) permutation).reqCount d) s.val) ∧
              ∀ (s : Fin ranks)
                (k : Fin ((Routes.ofPermutation (address := address) permutation).count d s)),
                (routes.val[PeerSlot.disp
                    ((Routes.ofPermutation (address := address) permutation).reqCount d) s.val +
                    k.val]!).destination_offset.val =
                  ((Routes.ofPermutation (address := address) permutation).order d s k).val.val) ∧
          (¬ (∀ s : Fin ranks, PeerSlot.disp
              ((Routes.ofPermutation (address := address) permutation).reqCount d) s.val ≤
                I32.max) →
            r' = .Err .MpiCountOverflow)) ∧
      (¬ (∀ s : Fin ranks,
          (Routes.ofPermutation (address := address) permutation).count d s ≤ I32.max) →
        r = .Err .MpiCountOverflow) := by
  set R := Routes.ofPermutation (address := address) permutation with hR
  have hown : ∀ j < routes.length, (routes.val[j]!).owner.val < ranks := fun j hj => by
    rw [(hroute ⟨j, by omega⟩).1]; exact (address _).1.isLt
  obtain ⟨⟨r, counts'⟩, hres, hpost⟩ :=
    wp_spec_to_exists (count_loop_spec routes counts ranks hown hcounts hzero)
  dsimp only at hpost
  have hcnt : ∀ s : Fin ranks, ownerCount routes routes.length s.val = R.count d s := by
    intro s
    change _ = (Routes.positions (address := address) permutation d s).card
    unfold ownerCount Routes.positions
    refine Finset.card_bij (fun j hj => (⟨j, by
      have := (Finset.mem_filter.1 hj).1; rw [Finset.mem_range] at this; omega⟩ :
        Fin (dstLen d))) ?_ ?_ ?_
    · intro j hj
      simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_univ, true_and] at hj ⊢
      apply Fin.ext; rw [← (hroute _).1]; exact hj.2
    · intro a _ b _ h; simpa using congrArg Fin.val h
    · intro k hk
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
      refine ⟨k.val, ?_, rfl⟩
      simp only [Finset.mem_filter, Finset.mem_range]
      exact ⟨by omega, by rw [(hroute k).1, hk]⟩
  refine ⟨r, counts', hres, fun hfit => ?_, fun hnfit => ?_⟩
  swap
  · rcases hpost with ⟨-, hlen', hval⟩ | ⟨hover, -⟩
    · refine absurd (fun s => ?_) hnfit
      rw [← hcnt s, ← hval s s.isLt, ivals_get counts' s.val (by omega)]
      scalar_tac
    · exact hover
  rcases hpost with ⟨hok, hlen', hval⟩ | ⟨-, s, hs, hover⟩
  swap
  · have := hfit ⟨s, hs⟩; rw [← hcnt ⟨s, hs⟩] at this; dsimp only at this; omega
  have hcv : ∀ s : Fin ranks, (ivals counts')[s.val]! = (R.count d s : ℤ) := fun s => by
    rw [hval s s.isLt, hcnt]
  refine ⟨hok, hcv, ?_⟩
  -- Sorted segments of the routes (as in `RequestBuffer.requestBuffer_final`).
  let f : Fin (dstLen d) → ℕ := fun k => (address ⟨d, permutation d k⟩).1.val
  have hf : Monotone f := fun a b hab => by
    have h := hsorted hab
    simp only [(hroute a).1, (hroute b).1] at h
    exact h
  have hmem : ∀ (s : Fin ranks) (j : Fin (dstLen d)),
      j ∈ Routes.positions (address := address) permutation d s ↔ f j = s.val := by
    intro s j; simp [Routes.positions, f, Fin.ext_iff]
  have hcount : ∀ t, R.reqCount d t = (Finset.univ.filter fun j => f j = t).card := by
    intro t
    by_cases ht : t < ranks
    · simp only [Routes.reqCount, ht, ↓reduceDIte]
      change (Routes.positions (address := address) permutation d ⟨t, ht⟩).card = _
      congr 1
    · simp only [Routes.reqCount, ht, ↓reduceDIte]
      symm; rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro j _ hj; exact ht (hj ▸ (address ⟨d, permutation d j⟩).1.isLt)
  have hdisp : ∀ t,
      PeerSlot.disp (R.reqCount d) t = (Finset.univ.filter fun j => f j < t).card := by
    intro t
    induction t with
    | zero => simp [PeerSlot.disp]
    | succ t ih => rw [PeerSlot.disp_succ, ih, hcount, card_lt_succ]
  have htotR : PeerSlot.disp (R.reqCount d) ranks = dstLen d := by
    rw [hdisp, Finset.filter_true_of_mem (fun j _ => (address ⟨d, permutation d j⟩).1.isLt),
      Finset.card_univ, Fintype.card_fin]
  have hps : ∀ p ≤ ranks,
      Partition.prefixSum (ivals counts') p = (PeerSlot.disp (R.reqCount d) p : ℤ) := by
    intro p hp
    induction p with
    | zero => simp [Partition.prefixSum, PeerSlot.disp]
    | succ p ih =>
      rw [prefixSum_succ, ih (by omega), PeerSlot.disp_succ, hcv ⟨p, by omega⟩,
        (R.reqCount_at d ⟨p, by omega⟩ : R.reqCount d p = _)]
      push_cast; rfl
  obtain ⟨r', disps', hrun, -, hokp, herr⟩ :=
    Partition.prefix_displacements_spec counts' disps (by omega)
  refine ⟨r', disps', hrun, fun hdfit => ?_, fun hndfit => ?_⟩
  · have hall : ∀ p < counts'.length, Partition.PrefixPeerOk (ivals counts') p := fun p hp =>
      ⟨by rw [hcv ⟨p, by omega⟩]; omega,
        by rw [hps p (by omega)]; exact hdfit ⟨p, by omega⟩⟩
    obtain ⟨total, hr', htot, hdv⟩ := hokp hall
    have hsum : (ivals counts').sum = Partition.prefixSum (ivals counts') ranks := by
      rw [Partition.prefixSum, List.take_of_length_le (by rw [ivals_length]; omega)]
    refine ⟨total, hr', ?_, fun s => ?_, fun s k => ?_⟩
    · have := hps ranks le_rfl; omega
    · rw [hdv, getElem!_pos _ _ (by simp only [List.length_map, List.length_range]; omega), List.getElem_map, List.getElem_range]
      exact hps s.val s.isLt.le
    · have hS : ∀ j : Fin (dstLen d), j ∈ Routes.positions (address := address) permutation d s ↔
          PeerSlot.disp (R.reqCount d) s.val ≤ j.val ∧
            j.val < PeerSlot.disp (R.reqCount d) s.val +
              (Routes.positions (address := address) permutation d s).card := by
        intro j
        have h1 := lt_iff_lt_card hf s.val j
        have h2 := lt_iff_lt_card hf (s.val + 1) j
        have hc := hcount s.val
        rw [card_lt_succ] at h2
        rw [hmem, hdisp]
        simp only [Routes.reqCount_at] at hc
        change (Routes.positions (address := address) permutation d s).card = _ at hc
        rw [hc]; omega
      have hle : PeerSlot.disp (R.reqCount d) s.val +
          (Routes.positions (address := address) permutation d s).card ≤ dstLen d := by
        have := Finset.card_le_univ (Finset.univ.filter fun j => f j < s.val + 1)
        rw [card_lt_succ, Fintype.card_fin, ← hdisp, ← hcount, Routes.reqCount_at] at this
        exact this
      have horder := orderEmbOfFin_interval _ hle hS k
      have hidx : PeerSlot.disp (R.reqCount d) s.val + k.val < dstLen d := by
        have := k.isLt
        change k.val < (Routes.positions (address := address) permutation d s).card at this
        omega
      refine (hroute ⟨_, hidx⟩).2.trans ?_
      change _ = (permutation d ((Routes.positions (address := address) permutation d s
        ).orderEmbOfFin rfl k)).val
      exact congrArg (fun j => (permutation d j).val) (Fin.ext horder.symm)
  · have hnall : ¬ ∀ p < counts'.length, Partition.PrefixPeerOk (ivals counts') p := fun h =>
      hndfit fun s => by
        have := (h s.val (by omega)).2; rwa [hps s.val s.isLt.le] at this
    obtain ⟨k, hk, hnk, hpre⟩ := Partition.pc_first_fail hnall
    exact (herr k hk hnk hpre).1

end PencilSpec.Impl.Array.SpatialRemap.OwnerRoutes
