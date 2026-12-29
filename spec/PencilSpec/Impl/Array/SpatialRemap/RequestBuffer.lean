import Aeneas
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Impl.SpatialRemapKernel
import PencilSpec.Impl.RefinementCommon

/-!
# The request send buffer: `fill_request_buffers`

`build_owner_routes` (`spatial_remap.rs`) makes one route per destination slot and sorts the routes
by owner (`sort_unstable_by_key` on `(owner, destination_offset)`); `allocate_request_buffers`
allocates `max(len, 1)` zeroed request words and `len` destination offsets and passes them with
the sorted routes to the extracted `fill_request_buffers`.

`Routing.Routes.ofPermutation` is the model of that sorted list: route `k` serves destination slot
`permutation d k`. `requestBuffer_final` shows that the kernel's request words, read as the peer
buffer of the request exchange, are `Routes.requestBuffer` of these routes: owner-sorted routes
place the `k`-th request for owner `s` at the peer slot `(s, 0, k)`.

Premises (from the wrapper): route `k` carries the owner `(address ⟨d, permutation d k⟩).1`, the
request word `word d (permutation d k)` and the slot `permutation d k` (`build_owner_routes`); the
owners are sorted (the `sort` glue of `sort_unstable_by_key`); the buffers have the allocated
lengths.
-/

namespace PencilSpec.Impl.Array.SpatialRemap.RequestBuffer

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.SpatialRemap.Routing
open PencilSpec.Impl.SpatialRemapKernel
open PencilSpec.Impl.RefinementCommon

deriving instance Inhabited for RequestRoute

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

private lemma fill_loop_spec (routes : Slice RequestRoute) (send : Slice Std.U64)
    (dest : Slice Std.Usize) (len : Std.Usize) (hlen : len.val = routes.length)
    (hsend : routes.length ≤ send.length) (hdest : routes.length ≤ dest.length) :
    fill_request_buffers_loop routes send dest len 0#usize ⦃ r =>
      r.1.length = send.length ∧ r.2.length = dest.length ∧
      (∀ j < routes.length, r.1.val[j]! = (routes.val[j]!).global_index ∧
        r.2.val[j]! = (routes.val[j]!).destination_offset) ∧
      (routes.length = 0 → r.1 = send) ⦄ := by
  wp_loop fill_request_buffers_loop measure (fun st => len.val - st.2.2.val)
    inv (fun st => st.1.length = send.length ∧ st.2.1.length = dest.length ∧
      st.2.2.val ≤ len.val ∧
      (∀ j < st.2.2.val, st.1.val[j]! = (routes.val[j]!).global_index ∧
        st.2.1.val[j]! = (routes.val[j]!).destination_offset) ∧
      (routes.length = 0 → st.1 = send))
  · rintro ⟨s, t, i⟩ ⟨hs, ht, hi, hpre, hz⟩
    dsimp only at hs ht hi hpre hz
    unfold fill_request_buffers_loop.body
    wp_if_ult hlt hiv | hge
    · have hir : i.val < routes.length := by omega
      have his : i.val < s.length := by omega
      have hit : i.val < t.length := by omega
      wp_bind (Slice.index_usize_spec routes i hir) as rr hrr
      wp_bind (Slice.update_spec s i rr.global_index his) as s1 hs1
      wp_bind (Slice.update_spec t i rr.destination_offset hit) as t1 ht1
      wp_bind (add_one_spec routes i hir) => i1 hi1
      wp_ok
      subst hs1 ht1 hrr
      refine ⟨⟨by simp [hs], by simp [ht], by omega, fun j hj => ?_, fun h0 => by omega⟩, by omega⟩
      simp only [Slice.set_val_eq, getElem!_set_eq _ _ _ _ his, getElem!_set_eq _ _ _ _ hit]
      by_cases hji : i.val = j
      · subst hji; simp [getElem_eq_getElem! routes.val i.val hir]
      · simp only [hji, ↓reduceIte]; exact hpre j (by omega)
    · wp_ok ⟨hs, ht, fun j hj => hpre j (by omega), hz⟩
  · exact ⟨rfl, rfl, by simp, fun j hj => by simp at hj, fun _ => rfl⟩

private lemma fill_spec (routes : Slice RequestRoute) (send : Slice Std.U64)
    (dest : Slice Std.Usize) (hsend : send.length = max routes.length 1)
    (hdest : dest.length = routes.length) :
    ∃ send' dest', fill_request_buffers routes send dest = ok (.Ok (), send', dest') ∧
      send'.length = send.length ∧ dest'.length = dest.length ∧
      (∀ j < routes.length, send'.val[j]! = (routes.val[j]!).global_index ∧
        dest'.val[j]! = (routes.val[j]!).destination_offset) ∧
      (routes.length = 0 → send' = send) := by
  have hspec : fill_request_buffers routes send dest ⦃ r => ∃ send' dest',
      r = (.Ok (), send', dest') ∧ send'.length = send.length ∧ dest'.length = dest.length ∧
      (∀ j < routes.length, send'.val[j]! = (routes.val[j]!).global_index ∧
        dest'.val[j]! = (routes.val[j]!).destination_offset) ∧
      (routes.length = 0 → send' = send) ⦄ := by
    unfold fill_request_buffers
    wp_bind (ite_spec _ _ _) => padded hpad
    have hp : (Slice.len send != padded) = false := usize_bne_false (by
      subst hpad
      by_cases h : routes.length = 0
      · have h0 : Slice.len routes = 0#usize := (usize_eq_zero_iff _).2 (by simpa using h)
        simp [h0, hsend, h]
      · have h0 : ¬ Slice.len routes = 0#usize := fun e =>
          h (by simpa using (usize_eq_zero_iff _).1 e)
        simp only [h0, ↓reduceIte, Slice.len_val, hsend]; omega)
    simp only [hp, slice_len_eq_false hdest, Bool.false_eq_true, ↓reduceIte]
    wp_bind (fill_loop_spec routes send dest (Slice.len routes) (by simp) (by omega) (by omega))
      as ⟨s, t⟩ ⟨hs, ht, hcopy, hz⟩
    wp_ok ⟨s, t, rfl, hs, ht, hcopy, hz⟩
  obtain ⟨_, hres, send', dest', rfl, h⟩ := wp_spec_to_exists hspec
  exact ⟨send', dest', hres, h⟩

/-- `fill_request_buffers` on owner-sorted routes of destination rank `d`: `Ok`, the request words
are `requestBuffer word d` of `Routes.ofPermutation permutation` at every flat index of the
request buffer (whose length is the route count), the destination offsets are the routes' slots,
and an empty route list leaves the padding word unchanged. -/
theorem requestBuffer_final {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ}
    {address : Addresses ranks srcLen dstLen}
    (permutation : ∀ d, Equiv.Perm (Fin (dstLen d))) (word : ∀ d, Fin (dstLen d) → ℕ)
    (d : Fin ranks) (routes : Slice RequestRoute) (sendIndices : Slice Std.U64)
    (destinationOffsets : Slice Std.Usize)
    (hlen : routes.length = dstLen d)
    (hroute : ∀ k : Fin (dstLen d),
      (routes.val[k.val]!).owner.val = (address ⟨d, permutation d k⟩).1.val ∧
      (routes.val[k.val]!).global_index.val = word d (permutation d k) ∧
      (routes.val[k.val]!).destination_offset.val = (permutation d k).val)
    (hsorted : Monotone fun k : Fin (dstLen d) => (routes.val[k.val]!).owner.val)
    (hsend : sendIndices.length = max (dstLen d) 1)
    (hdest : destinationOffsets.length = dstLen d) :
    ∃ send' dest', fill_request_buffers routes sendIndices destinationOffsets =
        ok (.Ok (), send', dest') ∧
      PeerSlot.len ranks 1 ((Routes.ofPermutation (address := address) permutation).reqCount d) =
        dstLen d ∧
      (∀ i (hi : i < PeerSlot.len ranks 1
          ((Routes.ofPermutation (address := address) permutation).reqCount d)),
        (send'.val[i]!).val =
          (Routes.ofPermutation (address := address) permutation).requestBuffer word d ⟨i, hi⟩) ∧
      (∀ k : Fin (dstLen d), (dest'.val[k.val]!).val = (permutation d k).val) ∧
      send'.length = sendIndices.length ∧ dest'.length = destinationOffsets.length ∧
      (dstLen d = 0 → send' = sendIndices) := by
  set R := Routes.ofPermutation (address := address) permutation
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
  have hlenR : PeerSlot.len ranks 1 (R.reqCount d) = dstLen d := by
    rw [PeerSlot.len, Nat.mul_one, hdisp,
      Finset.filter_true_of_mem (fun j _ => (address ⟨d, permutation d j⟩).1.isLt),
      Finset.card_univ, Fintype.card_fin]
  have hval : ∀ i (hi : i < PeerSlot.len ranks 1 (R.reqCount d)),
      R.requestBuffer word d ⟨i, hi⟩ = word d (permutation d ⟨i, by omega⟩) := by
    intro i hi
    unfold Routes.requestBuffer
    have hidx := congrArg Fin.val
      ((PeerSlot.peerEquiv ranks 1 (R.reqCount d)).apply_symm_apply ⟨i, hi⟩)
    generalize (PeerSlot.peerEquiv ranks 1 (R.reqCount d)).symm ⟨i, hi⟩ = w at hidx ⊢
    obtain ⟨s, e, k⟩ := w
    change PeerSlot.disp (R.reqCount d) s.val * 1 + e.val * R.reqCount d s.val + k.val = i at hidx
    have he : e.val = 0 := by omega
    simp only [he, Nat.zero_mul, Nat.add_zero, Nat.mul_one] at hidx
    have hS : ∀ j : Fin (dstLen d), j ∈ Routes.positions (address := address) permutation d s ↔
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
    have horder := orderEmbOfFin_interval _ hle hS (Fin.cast (R.reqCount_at d s) k)
    unfold Routes.requestValue
    change word d (permutation d ((Routes.positions (address := address) permutation d s
      ).orderEmbOfFin rfl (Fin.cast (R.reqCount_at d s) k))) = _
    exact congrArg (fun j => word d (permutation d j)) (Fin.ext (horder.trans hidx))
  obtain ⟨send', dest', hrun, hslen, hdlen, hcopy, hzero⟩ :=
    fill_spec routes sendIndices destinationOffsets (by omega) (by omega)
  refine ⟨send', dest', hrun, hlenR, fun i hi => ?_, fun k => ?_, hslen, hdlen,
    fun h0 => hzero (by omega)⟩
  · rw [hval, (hcopy i (by omega)).1, ← (hroute ⟨i, by omega⟩).2.1]
  · rw [(hcopy k.val (by omega)).2, (hroute k).2.2]

end PencilSpec.Impl.Array.SpatialRemap.RequestBuffer
