import Aeneas
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Impl.SpatialRemapKernel
import PencilSpec.Impl.RefinementCommon

/-!
# The payload copies of `apply_views`: `pack_payload` and `unpack_payload`

`apply_views` (`spatial_remap.rs`) packs the requested source values into the payload send buffer
with the extracted `pack_payload`, exchanges the payload with one `MPI_Alltoallv`, and places the
received values with `unpack_payload`. `prepare` validated every index these copies use: the request
partitions and the scaled payload partitions (`validate_payload_layout`,
`fill_scaled_payload_layout`), the offset tables against the local lengths (`check_offsets_below`),
and `apply_views` checks the view lengths (`validate_views`). Under those facts both copies return
`ok` (`pack_payload_spec`, `unpack_payload_spec`).

`pack_payload_sendBuffer_final` shows that the packed buffer is `Routes.sendBuffer` (each slot is
`Routes.sendValue`), and `unpack_payload_unpack_final` that the destination view written from any
received buffer holds the received value of each slot's `destinationSlot`, which is `Routes.unpack`
when the received buffer is `Routes.exchangedBuffer`.
-/

namespace PencilSpec.Impl.Array.SpatialRemap.Transfer

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.SpatialRemap.Routing
open PencilSpec.Impl.SpatialRemapKernel
open PencilSpec.Impl.RefinementCommon

/-! ## Helpers: range subslices, flat offsets, and the three copy loops -/

private lemma range_index_spec {α : Type} [Inhabited α] (s : Slice α) (a b : Std.Usize)
    (hab : a.val ≤ b.val) (hb : b.val ≤ s.length) :
    core.slice.index.Slice.index (core.slice.index.SliceIndexRangeUsizeSlice α) s
        { start := a, «end» := b } ⦃ s1 =>
      s1.length = b.val - a.val ∧ ∀ i < b.val - a.val, s1.val[i]! = s.val[a.val + i]! ⦄ := by
  rw [Slice.index_SliceIndexRangeUsizeSliceInst]
  apply WP.spec_mono (core.slice.index.SliceIndexRangeUsizeSlice.index.step_spec _ s
    ((UScalar.le_equiv _ _).2 hab) hb)
  rintro s1 ⟨hv, hl⟩
  dsimp only at hv hl
  refine ⟨hl, fun i hi => ?_⟩
  rw [hv]
  exact List.getElem!_slice _ _ _ _ ⟨hb, by omega⟩

private lemma range_index_mut_spec {α : Type} [Inhabited α] (s : Slice α) (a b : Std.Usize)
    (hab : a.val ≤ b.val) (hb : b.val ≤ s.length) :
    core.slice.index.Slice.index_mut (core.slice.index.SliceIndexRangeUsizeSlice α) s
        { start := a, «end» := b } ⦃ p =>
      p.1.length = b.val - a.val ∧ (∀ i < b.val - a.val, p.1.val[i]! = s.val[a.val + i]!) ∧
      ∀ s2 : Slice α, s2.length = b.val - a.val → (p.2 s2).length = s.length ∧
        (∀ i, a.val ≤ i → i < b.val → (p.2 s2).val[i]! = s2.val[i - a.val]!) ∧
        ∀ i, (i < a.val ∨ b.val ≤ i) → (p.2 s2).val[i]! = s.val[i]! ⦄ := by
  rw [Slice.index_mut_SliceIndexRangeUsizeSliceInst]
  apply WP.spec_mono (core.slice.index.SliceIndexRangeUsizeSlice.index_mut.step_spec _ s
    ((UScalar.le_equiv _ _).2 hab) hb)
  rintro ⟨s1, back⟩ ⟨hv, hl, hbk⟩
  dsimp only at hv hl hbk ⊢
  refine ⟨hl, fun i hi => ?_, fun s2 hs2 => ?_⟩
  · rw [hv]
    exact List.getElem!_slice _ _ _ _ ⟨hb, by omega⟩
  · have hs2' : s2.val.length = b.val - a.val := hs2
    have hb' : b.val ≤ s.val.length := hb
    rw [hbk s2]
    refine ⟨by simp, fun i h1 h2 => ?_, fun i h => ?_⟩
    · rw [Slice.setSlice!_val]
      exact List.getElem!_setSlice!_middle _ _ _ _ ⟨h1, by omega, by omega⟩
    · rw [Slice.setSlice!_val]
      exact List.getElem!_setSlice!_same _ _ _ _ (by omega)

private lemma meta_cast (s : Slice Std.I32) (p : Std.Usize) (n : ℕ) (hp : p.val < s.length)
    (h : (ivals s)[p.val]! = (n : ℤ)) :
    (IScalar.hcast .Usize (s.val[p.val]'hp) : Std.Usize).val = n := by
  rw [ivals_get s p.val hp] at h
  rw [hcast_i32_usize _ (by omega), h, Int.toNat_natCast]

private lemma index_eq {ranks extra : ℕ} {count : ℕ → ℕ} (w : PeerSlot ranks extra count) :
    PeerSlot.index w =
      PeerSlot.disp count w.1.val * extra + w.2.1.val * count w.1.val + w.2.2.val := rfl

private lemma mul_add_lt {e E L o : ℕ} (he : e < E) (ho : o < L) : e * L + o < E * L := by
  have := Nat.mul_le_mul_right L (Nat.succ_le_of_lt he)
  rw [Nat.succ_mul] at this
  omega

private lemma mul_add_inj {L e e' a b : ℕ} (ha : a < L) (hb : b < L)
    (h : e * L + a = e' * L + b) : e = e' ∧ a = b := by
  rcases lt_trichotomy e e' with h1 | rfl | h1
  · have := Nat.mul_le_mul_right L (Nat.succ_le_of_lt h1)
    rw [Nat.succ_mul] at this
    omega
  · omega
  · have := Nat.mul_le_mul_right L (Nat.succ_le_of_lt h1)
    rw [Nat.succ_mul] at this
    omega

/-- Every offset-table position below `disp size n` lies in one peer's segment. -/
private lemma disp_decomp (size : ℕ → ℕ) (n i : ℕ) (h : i < PeerSlot.disp size n) :
    ∃ p < n, ∃ k < size p, i = PeerSlot.disp size p + k := by
  induction n with
  | zero => simp [PeerSlot.disp] at h
  | succ n ih =>
    rw [PeerSlot.disp_succ] at h
    by_cases hi : i < PeerSlot.disp size n
    · obtain ⟨p, hp, k, hk, rfl⟩ := ih hi
      exact ⟨p, by omega, k, hk, rfl⟩
    · exact ⟨n, by omega, i - PeerSlot.disp size n, by omega, by omega⟩

private lemma pack_inner_spec {T : Type} [Inhabited T] (reqCount : Std.Usize)
    (offs : Slice Std.Usize) (block segment : Slice T) (hoffs : offs.length = reqCount.val)
    (hseg : segment.length = reqCount.val)
    (hoff : ∀ k < reqCount.val, (vals offs)[k]! < block.length) :
    pack_payload_loop0_loop0_loop0 reqCount offs block segment 0#usize ⦃ r =>
      r.length = reqCount.val ∧ ∀ k < reqCount.val, r.val[k]! = block.val[(vals offs)[k]!]! ⦄ := by
  wp_loop pack_payload_loop0_loop0_loop0
    measure (fun st : Slice T × Std.Usize => reqCount.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = reqCount.val ∧ st.2.val ≤ reqCount.val ∧
      ∀ k < st.2.val, st.1.val[k]! = block.val[(vals offs)[k]!]!)
  · rintro ⟨sg, j⟩ ⟨hsg, hj, hpre⟩
    dsimp only at hsg hj hpre ⊢
    unfold pack_payload_loop0_loop0_loop0.body
    wp_if_ult hlt hlt' | hge
    · have hjo : j.val < offs.length := by omega
      have hsg' : sg.val.length = reqCount.val := hsg
      have hbo := hoff j.val hlt'
      rw [vals_get offs j.val hjo] at hbo
      wp_bind (Slice.index_usize_spec offs j hjo) as i hi
      subst hi
      wp_bind (Slice.index_usize_spec block _ hbo) as t ht
      subst ht
      wp_bind (Slice.update_spec sg j _ (by omega)) as s1 hs1
      subst hs1
      wp_bind (add_one_spec offs j hjo) => j1 hj1
      wp_ok
      refine ⟨⟨by simp [hsg], by omega, fun k hk => ?_⟩, by omega⟩
      rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ (by omega)]
      by_cases hkj : j.val = k
      · subst hkj
        rw [ite_taken rfl, vals_get offs j.val hjo]
        exact getElem_eq_getElem! _ _ _
      · rw [ite_not_taken hkj]
        exact hpre k (by omega)
    · wp_ok ⟨hsg, fun k hk => hpre k (by omega)⟩
  · exact ⟨hseg, by simp, fun k hk => by simp at hk⟩

private lemma pack_middle_spec {T : Type} [Inhabited T]
    (extraCount localLen reqCount payStart : Std.Usize) (offs : Slice Std.Usize) (src dst : Slice T)
    (hoffs : offs.length = reqCount.val) (hoff : ∀ k < reqCount.val, (vals offs)[k]! < localLen.val)
    (hsrc : extraCount.val * localLen.val ≤ src.length)
    (hdst : payStart.val + extraCount.val * reqCount.val ≤ dst.length) :
    pack_payload_loop0_loop0 extraCount localLen src dst reqCount payStart offs 0#usize ⦃ r =>
      r.length = dst.length ∧
      (∀ e < extraCount.val, ∀ k < reqCount.val, r.val[payStart.val + e * reqCount.val + k]! =
        src.val[e * localLen.val + (vals offs)[k]!]!) ∧
      ∀ i, (i < payStart.val ∨ payStart.val + extraCount.val * reqCount.val ≤ i) →
        r.val[i]! = dst.val[i]! ⦄ := by
  have hms := slice_len_le_max src
  have hmd := slice_len_le_max dst
  have hmE := usize_val_le_max extraCount
  wp_loop pack_payload_loop0_loop0
    measure (fun st : Slice T × Std.Usize => extraCount.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ extraCount.val ∧
      (∀ e < st.2.val, ∀ k < reqCount.val, st.1.val[payStart.val + e * reqCount.val + k]! =
        src.val[e * localLen.val + (vals offs)[k]!]!) ∧
      ∀ i, (i < payStart.val ∨ payStart.val + st.2.val * reqCount.val ≤ i) →
        st.1.val[i]! = dst.val[i]!)
  · rintro ⟨d, e⟩ ⟨hd, he, hdone, hrest⟩
    dsimp only at hd he hdone hrest ⊢
    unfold pack_payload_loop0_loop0.body
    wp_if_ult hlt hlt' | hge
    · have hL1 : (e.val + 1) * localLen.val ≤ extraCount.val * localLen.val :=
        Nat.mul_le_mul_right _ hlt'
      have hc1 : (e.val + 1) * reqCount.val ≤ extraCount.val * reqCount.val :=
        Nat.mul_le_mul_right _ hlt'
      rw [Nat.succ_mul] at hL1 hc1
      wp_bind (Usize.mul_spec (x := e) (y := localLen) (by omega)) => lo hlo
      wp_bind (Usize.add_spec (x := lo) (y := localLen) (by omega)) => hi hhi
      wp_bind (range_index_spec src lo hi (by omega) (by omega)) as blk ⟨hbl, hbv⟩
      wp_bind (Usize.mul_spec (x := e) (y := reqCount) (by omega)) => m1 hm1
      wp_bind (Usize.add_spec (x := payStart) (y := m1) (by omega)) => pay hpay
      wp_bind (Usize.add_spec (x := pay) (y := reqCount) (by omega)) => pe hpe
      wp_bind (range_index_mut_spec d pay pe (by omega) (by omega)) as ⟨seg, back⟩ ⟨hsl, -, hbk⟩
      dsimp only at hsl hbk
      wp_bind (pack_inner_spec reqCount offs blk seg hoffs (by omega)
        (fun k hk => by have := hoff k hk; omega)) as seg1 ⟨hs1l, hs1v⟩
      wp_add_one e as e1 he1
      wp_ok
      obtain ⟨hbl', hmid, hout⟩ := hbk seg1 (by omega)
      refine ⟨⟨by omega, by omega, fun e' he' k hk => ?_, fun i hi => ?_⟩, by omega⟩
      · rcases Nat.lt_or_ge e' e.val with h | h
        · have hc2 : (e' + 1) * reqCount.val ≤ e.val * reqCount.val := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at hc2
          rw [hout _ (Or.inl (by omega))]
          exact hdone e' h k hk
        · have hee : e' = e.val := by omega
          subst hee
          have hok := hoff k hk
          rw [hmid _ (by omega) (by omega),
            show payStart.val + e.val * reqCount.val + k - pay.val = k by omega, hs1v k hk,
            hbv _ (by omega), hlo]
      · have hi' : i < payStart.val ∨ payStart.val + e.val * reqCount.val + reqCount.val ≤ i := by
          rw [he1, Nat.succ_mul] at hi; omega
        rw [hout _ (by omega)]
        exact hrest i (by omega)
    · wp_ok ⟨hd, fun e' he' k hk => hdone e' (by omega) k hk,
        fun i hi => hrest i (by have : e.val = extraCount.val := by omega
                                rw [this]; exact hi)⟩
  · exact ⟨rfl, by simp, fun e he => by simp at he, fun _ _ => rfl⟩

private lemma unpack_inner_spec {T : Type} [Inhabited T] (reqCount : Std.Usize)
    (offs : Slice Std.Usize) (segment block : Slice T) (hoffs : offs.length = reqCount.val)
    (hseg : segment.length = reqCount.val)
    (hoff : ∀ k < reqCount.val, (vals offs)[k]! < block.length)
    (hinj : ∀ k < reqCount.val, ∀ k' < reqCount.val, (vals offs)[k]! = (vals offs)[k']! → k = k') :
    unpack_payload_loop0_loop0_loop0 reqCount offs segment block 0#usize ⦃ r =>
      r.length = block.length ∧ (∀ k < reqCount.val, r.val[(vals offs)[k]!]! = segment.val[k]!) ∧
      ∀ i, (∀ k < reqCount.val, i ≠ (vals offs)[k]!) → r.val[i]! = block.val[i]! ⦄ := by
  wp_loop unpack_payload_loop0_loop0_loop0
    measure (fun st : Slice T × Std.Usize => reqCount.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = block.length ∧ st.2.val ≤ reqCount.val ∧
      (∀ k < st.2.val, st.1.val[(vals offs)[k]!]! = segment.val[k]!) ∧
      ∀ i, (∀ k < st.2.val, i ≠ (vals offs)[k]!) → st.1.val[i]! = block.val[i]!)
  · rintro ⟨b, j⟩ ⟨hb, hj, hpre, hrest⟩
    dsimp only at hb hj hpre hrest ⊢
    unfold unpack_payload_loop0_loop0_loop0.body
    wp_if_ult hlt hlt' | hge
    · have hjo : j.val < offs.length := by omega
      have hjs : j.val < segment.length := by omega
      have hbo := hoff j.val hlt'
      have hvj := vals_get offs j.val hjo
      wp_bind (Slice.index_usize_spec segment j hjs) as t ht
      wp_bind (Slice.index_usize_spec offs j hjo) as i hi
      have hiv : i.val = (vals offs)[j.val]! := by rw [hvj, hi]
      have hib : i.val < b.length := by rw [hiv, hb]; exact hbo
      have hib' : i.val < b.val.length := hib
      wp_bind (Slice.update_spec b i t hib) as b1 hb1
      wp_bind (add_one_spec offs j hjo) => j1 hj1
      wp_ok
      subst hb1
      refine ⟨⟨by simp [hb], by omega, fun k hk => ?_, fun x hx => ?_⟩, by omega⟩
      · rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ hib']
        by_cases hkj : k = j.val
        · subst hkj
          rw [ite_taken hiv, ht]
          exact getElem_eq_getElem! _ _ _
        · rw [ite_not_taken (fun h => hkj (hinj k (by omega) j.val hlt' (h.symm.trans hiv)))]
          exact hpre k (by omega)
      · rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ hib',
          ite_not_taken (fun h => hx j.val (by omega) (h.symm.trans hiv))]
        exact hrest x (fun k hk => hx k (by omega))
    · wp_ok ⟨hb, fun k hk => hpre k (by omega), fun x hx => hrest x (fun k hk => hx k (by omega))⟩
  · exact ⟨rfl, by simp, fun k hk => by simp at hk, fun _ _ => rfl⟩

private lemma unpack_middle_spec {T : Type} [Inhabited T]
    (extraCount localLen reqCount payStart : Std.Usize) (offs : Slice Std.Usize) (src dst : Slice T)
    (hoffs : offs.length = reqCount.val) (hoff : ∀ k < reqCount.val, (vals offs)[k]! < localLen.val)
    (hinj : ∀ k < reqCount.val, ∀ k' < reqCount.val, (vals offs)[k]! = (vals offs)[k']! → k = k')
    (hsrc : payStart.val + extraCount.val * reqCount.val ≤ src.length)
    (hdst : extraCount.val * localLen.val ≤ dst.length) :
    unpack_payload_loop0_loop0 extraCount localLen src dst reqCount payStart offs 0#usize ⦃ r =>
      r.length = dst.length ∧
      (∀ e < extraCount.val, ∀ k < reqCount.val, r.val[e * localLen.val + (vals offs)[k]!]! =
        src.val[payStart.val + e * reqCount.val + k]!) ∧
      ∀ i, (∀ e < extraCount.val, ∀ k < reqCount.val, i ≠ e * localLen.val + (vals offs)[k]!) →
        r.val[i]! = dst.val[i]! ⦄ := by
  have hms := slice_len_le_max src
  have hmd := slice_len_le_max dst
  have hmE := usize_val_le_max extraCount
  wp_loop unpack_payload_loop0_loop0
    measure (fun st : Slice T × Std.Usize => extraCount.val - st.2.val)
    inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ extraCount.val ∧
      (∀ e < st.2.val, ∀ k < reqCount.val, st.1.val[e * localLen.val + (vals offs)[k]!]! =
        src.val[payStart.val + e * reqCount.val + k]!) ∧
      ∀ i, (∀ e < st.2.val, ∀ k < reqCount.val, i ≠ e * localLen.val + (vals offs)[k]!) →
        st.1.val[i]! = dst.val[i]!)
  · rintro ⟨d, e⟩ ⟨hd, he, hdone, hrest⟩
    dsimp only at hd he hdone hrest ⊢
    unfold unpack_payload_loop0_loop0.body
    wp_if_ult hlt hlt' | hge
    · have hL1 : (e.val + 1) * localLen.val ≤ extraCount.val * localLen.val :=
        Nat.mul_le_mul_right _ hlt'
      have hc1 : (e.val + 1) * reqCount.val ≤ extraCount.val * reqCount.val :=
        Nat.mul_le_mul_right _ hlt'
      rw [Nat.succ_mul] at hL1 hc1
      wp_bind (Usize.mul_spec (x := e) (y := reqCount) (by omega)) => m1 hm1
      wp_bind (Usize.add_spec (x := payStart) (y := m1) (by omega)) => pay hpay
      wp_bind (Usize.add_spec (x := pay) (y := reqCount) (by omega)) => pe hpe
      wp_bind (range_index_spec src pay pe (by omega) (by omega)) as seg ⟨hsl, hsv⟩
      wp_bind (Usize.mul_spec (x := e) (y := localLen) (by omega)) => lo hlo
      wp_bind (Usize.add_spec (x := lo) (y := localLen) (by omega)) => hi hhi
      wp_bind (range_index_mut_spec d lo hi (by omega) (by omega)) as ⟨blk, back⟩ ⟨hbl, hbv, hbk⟩
      dsimp only at hbl hbv hbk
      wp_bind (unpack_inner_spec reqCount offs seg blk hoffs (by omega)
        (fun k hk => by have := hoff k hk; omega) hinj) as blk1 ⟨hb1l, hb1v, hb1r⟩
      wp_add_one e as e1 he1
      wp_ok
      obtain ⟨hbl', hmid, hout⟩ := hbk blk1 (by omega)
      refine ⟨⟨by omega, by omega, fun e' he' k hk => ?_, fun x hx => ?_⟩, by omega⟩
      · have hok := hoff k hk
        rcases Nat.lt_or_ge e' e.val with h | h
        · have hL2 : (e' + 1) * localLen.val ≤ e.val * localLen.val := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at hL2
          rw [hout _ (Or.inl (by omega))]
          exact hdone e' h k hk
        · have hee : e' = e.val := by omega
          subst hee
          rw [hmid _ (by omega) (by omega),
            show e.val * localLen.val + (vals offs)[k]! - lo.val = (vals offs)[k]! by omega,
            hb1v k hk, hsv k (by omega), hpay, hm1]
      · have hx' : ∀ e' < e.val, ∀ k < reqCount.val, x ≠ e' * localLen.val + (vals offs)[k]! :=
          fun e' h' k hk => hx e' (by omega) k hk
        rcases Nat.lt_or_ge x lo.val with h | h
        · rw [hout _ (Or.inl h)]
          exact hrest x hx'
        · rcases Nat.lt_or_ge x hi.val with h2 | h2
          · rw [hmid _ h h2, hb1r _ (fun k hk heq => hx e.val (by omega) k hk (by omega)),
              hbv _ (by omega), show lo.val + (x - lo.val) = x by omega]
            exact hrest x hx'
          · rw [hout _ (Or.inr h2)]
            exact hrest x hx'
    · wp_ok ⟨hd, fun e' he' k hk => hdone e' (by omega) k hk,
        fun x hx => hrest x (fun e' h' k hk => hx e' (by omega) k hk)⟩
  · exact ⟨rfl, by simp, fun e he => by simp at he, fun _ _ => rfl⟩

/-- `check_offsets_below` on every input: `Ok` exactly when every offset is below the bound. -/
theorem check_offsets_below_spec (offsets : Slice Std.Usize) (bound : Std.Usize) :
    check_offsets_below offsets bound =
      ok (if ∀ i < offsets.length, (vals offsets)[i]! < bound.val then .Ok ()
        else .Err .StructuralInconsistency) := by
  apply eq_ok_of_spec
  wp_loop check_offsets_below check_offsets_below_loop
    measure (fun i : Std.Usize => offsets.length - i.val)
    inv (fun i : Std.Usize => i.val ≤ offsets.length ∧ ∀ k < i.val, (vals offsets)[k]! < bound.val)
  · rintro i ⟨hi, hpre⟩
    unfold check_offsets_below_loop.body
    dsimp only
    wp_if_lt hlt hlt' | hge
    · wp_bind (Slice.index_usize_spec offsets i hlt') as x hx
      have hxv : (vals offsets)[i.val]! = x.val := by rw [vals_get offsets i.val hlt', hx]
      by_cases hb : bound.val ≤ x.val
      · rw [ite_taken (show x >= bound from (UScalar.le_equiv _ _).2 hb)]
        wp_ok
        rw [ite_not_taken (fun hall => by have := hall i.val hlt'; omega)]
      · rw [ite_not_taken (show ¬ x >= bound from fun h => hb ((UScalar.le_equiv _ _).1 h))]
        wp_bind (add_one_spec offsets i hlt') => j hj
        wp_ok
        refine ⟨⟨by omega, fun k hk => ?_⟩, by omega⟩
        rcases Nat.lt_or_ge k i.val with h | h
        · exact hpre k h
        · rw [show k = i.val by omega]; omega
    · wp_ok
      rw [ite_taken (fun k hk => hpre k (by omega))]
  · exact ⟨by simp, fun k hk => by simp at hk⟩

/-- `pack_payload` under the validated layout of one direction: peer `p < ranks` has `count p`
requests at displacement `PeerSlot.disp count p` of the offset table and payload displacement
`PeerSlot.disp count p * extra`; every offset is below the local length. Each payload slot `w` gets
the source value at its extra block and offset; the rest of the buffer is unchanged. -/
theorem pack_payload_spec {T : Type} [Inhabited T] (inst : core.marker.Copy T)
    (ranks extra localLen : ℕ) (count : ℕ → ℕ) (extraCount localLenU : Std.Usize)
    (reqCounts reqDispls payDispls : Slice Std.I32) (offsets : Slice Std.Usize) (src dst : Slice T)
    (hextra : extraCount.val = extra) (hlocal : localLenU.val = localLen)
    (hrc : reqCounts.length = ranks) (hrd : reqDispls.length = ranks) (hpd : payDispls.length = ranks)
    (hcount : ∀ p < ranks, (ivals reqCounts)[p]! = count p)
    (hdisp : ∀ p < ranks, (ivals reqDispls)[p]! = PeerSlot.disp count p)
    (hpay : ∀ p < ranks, (ivals payDispls)[p]! = PeerSlot.disp count p * extra)
    (hoffLen : PeerSlot.disp count ranks ≤ offsets.length)
    (hoff : ∀ i < PeerSlot.disp count ranks, (vals offsets)[i]! < localLen)
    (hsrc : extra * localLen ≤ src.length) (hdst : PeerSlot.len ranks extra count ≤ dst.length) :
    ∃ dst', pack_payload inst extraCount localLenU reqCounts reqDispls payDispls offsets src dst =
        ok dst' ∧ dst'.length = dst.length ∧
      (∀ w : PeerSlot ranks extra count, dst'.val[PeerSlot.index w]! =
        src.val[w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!]!) ∧
      ∀ i, PeerSlot.len ranks extra count ≤ i → dst'.val[i]! = dst.val[i]! := by
  have hspec : pack_payload inst extraCount localLenU reqCounts reqDispls payDispls offsets src dst
      ⦃ r => r.length = dst.length ∧
        (∀ w : PeerSlot ranks extra count, r.val[PeerSlot.index w]! =
          src.val[w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!]!) ∧
        ∀ i, PeerSlot.len ranks extra count ≤ i → r.val[i]! = dst.val[i]! ⦄ := by
    have hmo := slice_len_le_max offsets
    wp_loop pack_payload pack_payload_loop0
      measure (fun st : Slice T × Std.Usize => ranks - st.2.val)
      inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ ranks ∧
        (∀ w : PeerSlot ranks extra count, w.1.val < st.2.val → st.1.val[PeerSlot.index w]! =
          src.val[w.2.1.val * localLen +
            (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!]!) ∧
        ∀ i, PeerSlot.disp count st.2.val * extra ≤ i → st.1.val[i]! = dst.val[i]!)
    · rintro ⟨d, peer⟩ ⟨hd, hp, hdone, hrest⟩
      dsimp only at hd hp hdone hrest ⊢
      unfold pack_payload_loop0.body
      dsimp only
      wp_if_lt hlt hlt' | hge
      · have hpr : peer.val < ranks := by omega
        wp_bind (Slice.index_usize_spec reqCounts peer hlt') as x1 hx1
        wp_bind (lift_spec _) => rc hrc
        have hrcv : rc.val = count peer.val := by
          rw [hrc, hx1]; exact meta_cast _ _ _ hlt' (hcount _ hpr)
        by_cases hc0 : count peer.val = 0
        · rw [usize_bne_false (show rc.val = (0#usize).val by simp [hrcv, hc0])]
          simp only [Bool.false_eq_true, ↓reduceIte]
          wp_bind (add_one_spec reqCounts peer hlt') => p1 hp1
          wp_ok
          refine ⟨⟨hd, by omega, fun w hw => hdone w ?_, fun i hi => hrest i ?_⟩, by omega⟩
          · rcases Nat.lt_or_ge w.1.val peer.val with h | h
            · exact h
            · exfalso
              have hk : w.2.2.val < count w.1.val := w.2.2.isLt
              have h0 : count w.1.val = 0 := by rw [show w.1.val = peer.val by omega]; exact hc0
              omega
          · rw [hp1, PeerSlot.disp_succ, hc0, Nat.add_zero] at hi
            exact hi
        · rw [usize_bne_true (show rc.val ≠ (0#usize).val by simp [hrcv, hc0])]
          simp only [↓reduceIte]
          wp_bind (Slice.index_usize_spec reqDispls peer (by omega)) as x2 hx2
          wp_bind (lift_spec _) => rs hrs
          wp_bind (Slice.index_usize_spec payDispls peer (by omega)) as x3 hx3
          wp_bind (lift_spec _) => ps hps
          have hrsv : rs.val = PeerSlot.disp count peer.val := by
            rw [hrs, hx2]; exact meta_cast _ _ _ _ (hdisp _ hpr)
          have hpsv : ps.val = PeerSlot.disp count peer.val * extra := by
            rw [hps, hx3]; exact meta_cast _ _ _ _ (by rw [hpay _ hpr, Nat.cast_mul])
          have hsucc : PeerSlot.disp count (peer.val + 1) ≤ PeerSlot.disp count ranks :=
            PeerSlot.disp_mono count (by omega)
          have hmul : PeerSlot.disp count (peer.val + 1) * extra ≤
              PeerSlot.disp count ranks * extra := Nat.mul_le_mul_right _ hsucc
          rw [PeerSlot.disp_succ] at hsucc
          rw [PeerSlot.disp_succ, Nat.add_mul] at hmul
          have hlen : PeerSlot.disp count ranks * extra ≤ dst.length := hdst
          have hcomm : extraCount.val * rc.val = count peer.val * extra := by
            rw [hextra, hrcv, Nat.mul_comm]
          wp_bind (Usize.add_spec (x := rs) (y := rc) (by omega)) => re hre
          wp_bind (range_index_spec offsets rs re (by omega) (by omega)) as offs ⟨hol, hov⟩
          have hov' : ∀ k < count peer.val,
              (vals offs)[k]! = (vals offsets)[PeerSlot.disp count peer.val + k]! := by
            intro k hk
            rw [vals_get offs k (by omega), vals_get offsets _ (by omega), getElem_eq_getElem!,
              getElem_eq_getElem!, hov k (by omega), hrsv]
          wp_bind (pack_middle_spec extraCount localLenU rc ps offs src d (by omega)
            (fun k hk => by rw [hov' k (by omega), hlocal]; exact hoff _ (by omega))
            (by rw [hextra, hlocal]; exact hsrc) (by omega)) as r ⟨hrl, hrw, hro⟩
          wp_bind (add_one_spec reqCounts peer hlt') => p1 hp1
          wp_ok
          refine ⟨⟨by omega, by omega, fun w hw => ?_, fun i hi => ?_⟩, by omega⟩
          · have hk := w.2.2.isLt
            have he := w.2.1.isLt
            rcases Nat.lt_or_ge w.1.val peer.val with h | h
            · have hle := PeerSlot.start_add_size_le_start (extra := extra) (size := count)
                (k := w.1.val) (e := w.2.1.val) w.2.1.isLt (k' := peer.val) (e' := 0) (by omega)
              unfold PeerSlot.start at hle
              rw [Nat.zero_mul, Nat.add_zero] at hle
              rw [hro _ (Or.inl (by rw [index_eq]; omega))]
              exact hdone w h
            · have hw' : w.1.val = peer.val := by omega
              have hcw : count w.1.val = count peer.val := congrArg count hw'
              have hdw : PeerSlot.disp count w.1.val = PeerSlot.disp count peer.val :=
                congrArg _ hw'
              have hidx : PeerSlot.index w = ps.val + w.2.1.val * rc.val + w.2.2.val := by
                have h1 : w.2.1.val * count w.1.val = w.2.1.val * rc.val :=
                  congrArg (fun x => w.2.1.val * x) (hcw.trans hrcv.symm)
                have h2 : PeerSlot.disp count w.1.val * extra = ps.val := by rw [hdw, hpsv]
                rw [index_eq]; omega
              rw [hidx, hrw _ (by omega) _ (by omega), hdw, hov' _ (by omega), hlocal]
          · rw [hp1, PeerSlot.disp_succ, Nat.add_mul] at hi
            rw [hro _ (Or.inr (by omega))]
            exact hrest i (by omega)
      · have hpe : peer.val = ranks := by omega
        wp_ok ⟨hd, fun w => hdone w (by have := w.1.isLt; omega),
          fun i hi => hrest i (by rw [hpe]; exact hi)⟩
    · exact ⟨rfl, by simp, fun w hw => by simp at hw, fun i _ => rfl⟩
  obtain ⟨r, hr, h⟩ := wp_spec_to_exists hspec
  exact ⟨r, hr, h⟩

/-- `unpack_payload` under the same validated layout: for each slot `w`, the destination value at
its extra block and offset is the payload value at `PeerSlot.index w`. A destination position that
no slot names is unchanged. -/
theorem unpack_payload_spec {T : Type} [Inhabited T] (inst : core.marker.Copy T)
    (ranks extra localLen : ℕ) (count : ℕ → ℕ) (extraCount localLenU : Std.Usize)
    (reqCounts reqDispls payDispls : Slice Std.I32) (offsets : Slice Std.Usize) (src dst : Slice T)
    (hextra : extraCount.val = extra) (hlocal : localLenU.val = localLen)
    (hrc : reqCounts.length = ranks) (hrd : reqDispls.length = ranks) (hpd : payDispls.length = ranks)
    (hcount : ∀ p < ranks, (ivals reqCounts)[p]! = count p)
    (hdisp : ∀ p < ranks, (ivals reqDispls)[p]! = PeerSlot.disp count p)
    (hpay : ∀ p < ranks, (ivals payDispls)[p]! = PeerSlot.disp count p * extra)
    (hoffLen : PeerSlot.disp count ranks ≤ offsets.length)
    (hoff : ∀ i < PeerSlot.disp count ranks, (vals offsets)[i]! < localLen)
    (hinj : ∀ i < PeerSlot.disp count ranks, ∀ j < PeerSlot.disp count ranks,
      (vals offsets)[i]! = (vals offsets)[j]! → i = j)
    (hsrc : PeerSlot.len ranks extra count ≤ src.length) (hdst : extra * localLen ≤ dst.length) :
    ∃ dst', unpack_payload inst extraCount localLenU reqCounts reqDispls payDispls offsets src dst =
        ok dst' ∧ dst'.length = dst.length ∧
      (∀ w : PeerSlot ranks extra count,
        dst'.val[w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!]! =
          src.val[PeerSlot.index w]!) ∧
      ∀ i, (∀ w : PeerSlot ranks extra count,
          i ≠ w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!) →
        dst'.val[i]! = dst.val[i]! := by
  have hspec : unpack_payload inst extraCount localLenU reqCounts reqDispls payDispls offsets src dst
      ⦃ r => r.length = dst.length ∧
        (∀ w : PeerSlot ranks extra count,
          r.val[w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!]! =
            src.val[PeerSlot.index w]!) ∧
        ∀ i, (∀ w : PeerSlot ranks extra count,
            i ≠ w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!) →
          r.val[i]! = dst.val[i]! ⦄ := by
    have hmo := slice_len_le_max offsets
    wp_loop unpack_payload unpack_payload_loop0
      measure (fun st : Slice T × Std.Usize => ranks - st.2.val)
      inv (fun st : Slice T × Std.Usize => st.1.length = dst.length ∧ st.2.val ≤ ranks ∧
        (∀ w : PeerSlot ranks extra count, w.1.val < st.2.val →
          st.1.val[w.2.1.val * localLen +
            (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!]! =
            src.val[PeerSlot.index w]!) ∧
        ∀ i, (∀ w : PeerSlot ranks extra count, w.1.val < st.2.val →
            i ≠ w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]!) →
          st.1.val[i]! = dst.val[i]!)
    · rintro ⟨d, peer⟩ ⟨hd, hp, hdone, hrest⟩
      dsimp only at hd hp hdone hrest ⊢
      unfold unpack_payload_loop0.body
      dsimp only
      wp_if_lt hlt hlt' | hge
      · have hpr : peer.val < ranks := by omega
        wp_bind (Slice.index_usize_spec reqCounts peer hlt') as x1 hx1
        wp_bind (lift_spec _) => rc hrc
        have hrcv : rc.val = count peer.val := by
          rw [hrc, hx1]; exact meta_cast _ _ _ hlt' (hcount _ hpr)
        by_cases hc0 : count peer.val = 0
        · rw [usize_bne_false (show rc.val = (0#usize).val by simp [hrcv, hc0])]
          simp only [Bool.false_eq_true, ↓reduceIte]
          wp_bind (add_one_spec reqCounts peer hlt') => p1 hp1
          have hlow : ∀ w : PeerSlot ranks extra count, w.1.val < p1.val → w.1.val < peer.val := by
            intro w hw
            rcases Nat.lt_or_ge w.1.val peer.val with h | h
            · exact h
            · exfalso
              have hk : w.2.2.val < count w.1.val := w.2.2.isLt
              have h0 : count w.1.val = 0 := by rw [show w.1.val = peer.val by omega]; exact hc0
              omega
          wp_ok
          refine ⟨⟨hd, by omega, fun w hw => hdone w (hlow w hw),
            fun x hx => hrest x (fun w hw => hx w (by omega))⟩, by omega⟩
        · rw [usize_bne_true (show rc.val ≠ (0#usize).val by simp [hrcv, hc0])]
          simp only [↓reduceIte]
          wp_bind (Slice.index_usize_spec reqDispls peer (by omega)) as x2 hx2
          wp_bind (lift_spec _) => rs hrs
          wp_bind (Slice.index_usize_spec payDispls peer (by omega)) as x3 hx3
          wp_bind (lift_spec _) => ps hps
          have hrsv : rs.val = PeerSlot.disp count peer.val := by
            rw [hrs, hx2]; exact meta_cast _ _ _ _ (hdisp _ hpr)
          have hpsv : ps.val = PeerSlot.disp count peer.val * extra := by
            rw [hps, hx3]; exact meta_cast _ _ _ _ (by rw [hpay _ hpr, Nat.cast_mul])
          have hsucc : PeerSlot.disp count (peer.val + 1) ≤ PeerSlot.disp count ranks :=
            PeerSlot.disp_mono count (by omega)
          have hmul : PeerSlot.disp count (peer.val + 1) * extra ≤
              PeerSlot.disp count ranks * extra := Nat.mul_le_mul_right _ hsucc
          rw [PeerSlot.disp_succ] at hsucc
          rw [PeerSlot.disp_succ, Nat.add_mul] at hmul
          have hlen : PeerSlot.disp count ranks * extra ≤ src.length := hsrc
          have hcomm : extraCount.val * rc.val = count peer.val * extra := by
            rw [hextra, hrcv, Nat.mul_comm]
          wp_bind (Usize.add_spec (x := rs) (y := rc) (by omega)) => re hre
          wp_bind (range_index_spec offsets rs re (by omega) (by omega)) as offs ⟨hol, hov⟩
          have hov' : ∀ k < count peer.val,
              (vals offs)[k]! = (vals offsets)[PeerSlot.disp count peer.val + k]! := by
            intro k hk
            rw [vals_get offs k (by omega), vals_get offsets _ (by omega), getElem_eq_getElem!,
              getElem_eq_getElem!, hov k (by omega), hrsv]
          wp_bind (unpack_middle_spec extraCount localLenU rc ps offs src d (by omega)
            (fun k hk => by rw [hov' k (by omega), hlocal]; exact hoff _ (by omega))
            (fun k hk k' hk' h => by
              rw [hov' k (by omega), hov' k' (by omega)] at h
              have := hinj _ (by omega) _ (by omega) h
              omega)
            (by omega) (by rw [hextra, hlocal]; omega)) as r ⟨hrl, hrw, hro⟩
          wp_bind (add_one_spec reqCounts peer hlt') => p1 hp1
          have hsep : ∀ w : PeerSlot ranks extra count, w.1.val < peer.val →
              ∀ e < extraCount.val, ∀ k < rc.val,
                w.2.1.val * localLen + (vals offsets)[PeerSlot.disp count w.1.val + w.2.2.val]! ≠
                  e * localLenU.val + (vals offs)[k]! := by
            intro w hw e he k hk heq
            have hkw : w.2.2.val < count w.1.val := w.2.2.isLt
            have hsw : PeerSlot.disp count (w.1.val + 1) ≤ PeerSlot.disp count peer.val :=
              PeerSlot.disp_mono count (by omega)
            rw [PeerSlot.disp_succ] at hsw
            have hiw : PeerSlot.disp count w.1.val + w.2.2.val < PeerSlot.disp count ranks := by
              have := PeerSlot.disp_mono count (show peer.val ≤ ranks by omega)
              omega
            rw [hov' k (by omega), hlocal] at heq
            obtain ⟨-, ho⟩ := mul_add_inj (hoff _ hiw) (hoff _ (by omega)) heq
            have := hinj _ hiw _ (by omega) ho
            omega
          wp_ok
          refine ⟨⟨by omega, by omega, fun w hw => ?_, fun x hx => ?_⟩, by omega⟩
          · rcases Nat.lt_or_ge w.1.val peer.val with h | h
            · rw [hro _ (fun e he k hk => hsep w h e he k hk)]
              exact hdone w h
            · have hw' : w.1.val = peer.val := by omega
              have hcw : count w.1.val = count peer.val := congrArg count hw'
              have hdw : PeerSlot.disp count w.1.val = PeerSlot.disp count peer.val :=
                congrArg _ hw'
              have hk := w.2.2.isLt
              have he := w.2.1.isLt
              have hidx : PeerSlot.index w = ps.val + w.2.1.val * rc.val + w.2.2.val := by
                have h1 : w.2.1.val * count w.1.val = w.2.1.val * rc.val :=
                  congrArg (fun x => w.2.1.val * x) (hcw.trans hrcv.symm)
                have h2 : PeerSlot.disp count w.1.val * extra = ps.val := by rw [hdw, hpsv]
                rw [index_eq]; omega
              rw [hdw, ← hov' w.2.2.val (by omega), ← hlocal, hrw _ (by omega) _ (by omega), hidx]
          · rw [hro x (fun e he k hk heq => hx ⟨⟨peer.val, hpr⟩, ⟨e, show e < extra by omega⟩,
                ⟨k, show k < count peer.val by omega⟩⟩ (show peer.val < p1.val by omega)
                (by rw [heq, hov' k (by omega), hlocal]))]
            exact hrest x (fun w hw => hx w (by omega))
      · have hpe : peer.val = ranks := by omega
        wp_ok ⟨hd, fun w => hdone w (by have := w.1.isLt; omega),
          fun i hi => hrest i (fun w _ => hi w)⟩
    · exact ⟨rfl, by simp, fun w hw => by simp at hw, fun i _ => rfl⟩
  obtain ⟨r, hr, h⟩ := wp_spec_to_exists hspec
  exact ⟨r, hr, h⟩

/-- `pack_payload` at source rank `s` with the prepared metadata of the routes: the request counts
`count p s` received from each peer, their displacements, the payload displacements scaled by
`extra`, and the source offsets of each received request (`incoming_source_offsets`). Every payload
slot `w` holds `Routes.sendValue`, so the logical buffer is `Routes.sendBuffer`; the rest of the
physical buffer is unchanged. -/
theorem pack_payload_sendBuffer_final {T : Type} [Inhabited T] (inst : core.marker.Copy T)
    {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ} {address : Addresses ranks srcLen dstLen}
    (routes : Routes address) (s : Fin ranks) (extra : ℕ) (src : ∀ s, Fin (extra * srcLen s) → T)
    (extraCount localLen : Std.Usize) (reqCounts reqDispls payDispls : Slice Std.I32)
    (offsets : Slice Std.Usize) (srcS dst : Slice T)
    (hextra : extraCount.val = extra) (hlocal : localLen.val = srcLen s)
    (hrc : reqCounts.length = ranks) (hrd : reqDispls.length = ranks) (hpd : payDispls.length = ranks)
    (hcount : ∀ p : Fin ranks, (ivals reqCounts)[p.val]! = routes.count p s)
    (hdisp : ∀ p : Fin ranks, (ivals reqDispls)[p.val]! = PeerSlot.disp (routes.replyCount s) p.val)
    (hpay : ∀ p : Fin ranks,
      (ivals payDispls)[p.val]! = PeerSlot.disp (routes.replyCount s) p.val * extra)
    (hoffLen : offsets.length = srcLen s)
    (hoff : ∀ (p : Fin ranks) (k : Fin (routes.count p s)),
      (vals offsets)[PeerSlot.disp (routes.replyCount s) p.val + k.val]! =
        (routes.sourceOffset p s k).val)
    (hsrcLen : srcS.length = extra * srcLen s)
    (hsrc : ∀ i (hi : i < extra * srcLen s), srcS.val[i]! = src s ⟨i, hi⟩)
    (hdst : PeerSlot.len ranks extra (routes.replyCount s) ≤ dst.length) :
    ∃ dst', pack_payload inst extraCount localLen reqCounts reqDispls payDispls offsets srcS dst =
        ok dst' ∧ dst'.length = dst.length ∧
      (∀ w : PeerSlot ranks extra (routes.replyCount s),
        dst'.val[(PeerSlot.peerEquiv ranks extra (routes.replyCount s) w).val]! =
          routes.sendValue src s w) ∧
      (∀ i (hi : i < PeerSlot.len ranks extra (routes.replyCount s)),
        dst'.val[i]! = routes.sendBuffer src s ⟨i, hi⟩) ∧
      ∀ i, PeerSlot.len ranks extra (routes.replyCount s) ≤ i → dst'.val[i]! = dst.val[i]! := by
  have hcnt : ∀ p < ranks, (ivals reqCounts)[p]! = (routes.replyCount s p : ℤ) := by
    intro p hp
    rw [hcount ⟨p, hp⟩]
    exact congrArg _ (routes.replyCount_at s ⟨p, hp⟩).symm
  have htot : PeerSlot.disp (routes.replyCount s) ranks = srcLen s := by
    have h : PeerSlot.disp (routes.replyCount s) ranks =
        ∑ i : Fin ranks, routes.replyCount s i.val :=
      (Fin.sum_univ_eq_sum_range (routes.replyCount s) ranks).symm
    rw [h, Finset.sum_congr rfl (fun i _ => routes.replyCount_at s i)]
    exact routes.received_request_total s
  have hoffv : ∀ i < PeerSlot.disp (routes.replyCount s) ranks, (vals offsets)[i]! < srcLen s := by
    intro i hi
    obtain ⟨p, hp, k, hk, rfl⟩ := disp_decomp _ ranks i hi
    have hk' : k < routes.count ⟨p, hp⟩ s := lt_of_lt_of_eq hk (routes.replyCount_at s ⟨p, hp⟩)
    rw [hoff ⟨p, hp⟩ ⟨k, hk'⟩]
    exact Fin.isLt _
  obtain ⟨dst', hres, hlen, hval, hrest⟩ := pack_payload_spec inst ranks extra (srcLen s)
    (routes.replyCount s) extraCount localLen reqCounts reqDispls payDispls offsets srcS dst
    hextra hlocal hrc hrd hpd hcnt (fun p hp => hdisp ⟨p, hp⟩) (fun p hp => hpay ⟨p, hp⟩)
    (by rw [htot, hoffLen]) hoffv (le_of_eq hsrcLen.symm) hdst
  have hslot : ∀ w : PeerSlot ranks extra (routes.replyCount s),
      dst'.val[(PeerSlot.peerEquiv ranks extra (routes.replyCount s) w).val]! =
        routes.sendValue src s w := by
    intro w
    have ho : (vals offsets)[PeerSlot.disp (routes.replyCount s) w.1.val + w.2.2.val]! =
        (routes.sourceOffset w.1 s (Fin.cast (routes.replyCount_at s w.1) w.2.2)).val :=
      hoff w.1 (Fin.cast (routes.replyCount_at s w.1) w.2.2)
    have hlt : w.2.1.val * srcLen s +
        (routes.sourceOffset w.1 s (Fin.cast (routes.replyCount_at s w.1) w.2.2)).val <
          extra * srcLen s := mul_add_lt w.2.1.isLt (Fin.isLt _)
    show dst'.val[PeerSlot.index w]! = _
    rw [hval w, ho, hsrc _ hlt]
    unfold Routes.sendValue
    exact congrArg (src s) (Fin.ext (by simp only [finProdFinEquiv_apply_val]; ring))
  refine ⟨dst', hres, hlen, hslot, fun i hi => ?_, hrest⟩
  have h := hslot ((PeerSlot.peerEquiv ranks extra (routes.replyCount s)).symm ⟨i, hi⟩)
  rw [Equiv.apply_symm_apply] at h
  exact h

/-- `unpack_payload` at destination rank `d` with the prepared metadata of the routes: the route
counts `count d s` per owner, their displacements, the payload displacements scaled by `extra`, and
the destination offsets of the owner-sorted routes (`(order d s k)`, `fill_request_buffers`). For
any received buffer, the destination view holds at `destinationSlot d w` the received value at
`PeerSlot.index w`; when the received buffer is `Routes.exchangedBuffer` (the payload
`MPI_Alltoallv`), every destination value is `Routes.unpack`. -/
theorem unpack_payload_unpack_final {T : Type} [Inhabited T] (inst : core.marker.Copy T)
    {ranks : ℕ} {srcLen dstLen : Fin ranks → ℕ} {address : Addresses ranks srcLen dstLen}
    (routes : Routes address) (d : Fin ranks) (extra : ℕ)
    (extraCount localLen : Std.Usize) (reqCounts reqDispls payDispls : Slice Std.I32)
    (offsets : Slice Std.Usize) (recv dst : Slice T)
    (hextra : extraCount.val = extra) (hlocal : localLen.val = dstLen d)
    (hrc : reqCounts.length = ranks) (hrd : reqDispls.length = ranks) (hpd : payDispls.length = ranks)
    (hcount : ∀ s : Fin ranks, (ivals reqCounts)[s.val]! = routes.count d s)
    (hdisp : ∀ s : Fin ranks, (ivals reqDispls)[s.val]! = PeerSlot.disp (routes.reqCount d) s.val)
    (hpay : ∀ s : Fin ranks,
      (ivals payDispls)[s.val]! = PeerSlot.disp (routes.reqCount d) s.val * extra)
    (hoffLen : offsets.length = dstLen d)
    (hoff : ∀ (s : Fin ranks) (k : Fin (routes.count d s)),
      (vals offsets)[PeerSlot.disp (routes.reqCount d) s.val + k.val]! = (routes.order d s k).val.val)
    (hrecvLen : PeerSlot.len ranks extra (routes.reqCount d) ≤ recv.length)
    (hdstLen : dst.length = extra * dstLen d) :
    ∃ dst', unpack_payload inst extraCount localLen reqCounts reqDispls payDispls offsets recv dst =
        ok dst' ∧ dst'.length = dst.length ∧
      (∀ w : PeerSlot ranks extra (routes.reqCount d),
        dst'.val[(routes.destinationSlot d w).val]! =
          recv.val[(PeerSlot.peerEquiv ranks extra (routes.reqCount d) w).val]!) ∧
      ∀ src : ∀ s, Fin (extra * srcLen s) → T,
        (∀ j (hj : j < PeerSlot.len ranks extra (routes.reqCount d)),
          recv.val[j]! = routes.exchangedBuffer src d ⟨j, hj⟩) →
        ∀ i (hi : i < extra * dstLen d), dst'.val[i]! = routes.unpack src d ⟨i, hi⟩ := by
  have hcnt : ∀ s < ranks, (ivals reqCounts)[s]! = (routes.reqCount d s : ℤ) := by
    intro s hs
    rw [hcount ⟨s, hs⟩]
    exact congrArg _ (routes.reqCount_at d ⟨s, hs⟩).symm
  have htot : PeerSlot.disp (routes.reqCount d) ranks = dstLen d := by
    have h : PeerSlot.disp (routes.reqCount d) ranks =
        ∑ i : Fin ranks, routes.reqCount d i.val :=
      (Fin.sum_univ_eq_sum_range (routes.reqCount d) ranks).symm
    have hcard := Fintype.card_congr (routes.requestSlots d)
    simp only [Fintype.card_sigma, Fintype.card_fin] at hcard
    rw [h, Finset.sum_congr rfl (fun i _ => routes.reqCount_at d i)]
    exact hcard
  have hdec : ∀ i < PeerSlot.disp (routes.reqCount d) ranks,
      ∃ (s : Fin ranks) (k : Fin (routes.count d s)),
        i = PeerSlot.disp (routes.reqCount d) s.val + k.val := by
    intro i hi
    obtain ⟨p, hp, k, hk, rfl⟩ := disp_decomp _ ranks i hi
    exact ⟨⟨p, hp⟩, ⟨k, lt_of_lt_of_eq hk (routes.reqCount_at d ⟨p, hp⟩)⟩, rfl⟩
  have hoffv : ∀ i < PeerSlot.disp (routes.reqCount d) ranks, (vals offsets)[i]! < dstLen d := by
    intro i hi
    obtain ⟨s, k, rfl⟩ := hdec i hi
    rw [hoff s k]
    exact Fin.isLt _
  have hinj : ∀ i < PeerSlot.disp (routes.reqCount d) ranks,
      ∀ j < PeerSlot.disp (routes.reqCount d) ranks,
        (vals offsets)[i]! = (vals offsets)[j]! → i = j := by
    intro i hi j hj hij
    obtain ⟨s, k, rfl⟩ := hdec i hi
    obtain ⟨s', k', rfl⟩ := hdec j hj
    rw [hoff s k, hoff s' k'] at hij
    have hq : (routes.order d s k).val = (routes.order d s' k').val := Fin.ext hij
    have hss : s = s' := by
      have h1 := (routes.order d s k).prop
      have h2 := (routes.order d s' k').prop
      rw [hq] at h1
      exact h1.symm.trans h2
    subst hss
    have hkk := (routes.order d s).injective (Subtype.ext hq)
    subst hkk
    rfl
  obtain ⟨dst', hres, hlen, hval, -⟩ := unpack_payload_spec inst ranks extra (dstLen d)
    (routes.reqCount d) extraCount localLen reqCounts reqDispls payDispls offsets recv dst
    hextra hlocal hrc hrd hpd hcnt (fun s hs => hdisp ⟨s, hs⟩) (fun s hs => hpay ⟨s, hs⟩)
    (by rw [htot, hoffLen]) hoffv hinj hrecvLen (le_of_eq hdstLen.symm)
  have hslot : ∀ w : PeerSlot ranks extra (routes.reqCount d),
      dst'.val[(routes.destinationSlot d w).val]! =
        recv.val[(PeerSlot.peerEquiv ranks extra (routes.reqCount d) w).val]! := by
    intro w
    have ho : (vals offsets)[PeerSlot.disp (routes.reqCount d) w.1.val + w.2.2.val]! =
        (routes.order d w.1 (Fin.cast (routes.reqCount_at d w.1) w.2.2)).val.val :=
      hoff w.1 (Fin.cast (routes.reqCount_at d w.1) w.2.2)
    have hds : (routes.destinationSlot d w).val = w.2.1.val * dstLen d +
        (vals offsets)[PeerSlot.disp (routes.reqCount d) w.1.val + w.2.2.val]! := by
      rw [ho]
      show (finProdFinEquiv (w.2.1, routes.requestSlots d
        ⟨w.1, Fin.cast (routes.reqCount_at d w.1) w.2.2⟩)).val = _
      rw [finProdFinEquiv_apply_val]
      show (routes.order d w.1 (Fin.cast (routes.reqCount_at d w.1) w.2.2)).val.val +
        dstLen d * w.2.1.val = _
      ring
    rw [hds]
    exact hval w
  refine ⟨dst', hres, hlen, hslot, fun src hrecv i hi => ?_⟩
  have h := hslot ((routes.destinationSlot d).symm ⟨i, hi⟩)
  rw [Equiv.apply_symm_apply] at h
  refine h.trans ?_
  rw [hrecv _ (Fin.isLt _)]
  rfl

end PencilSpec.Impl.Array.SpatialRemap.Transfer
