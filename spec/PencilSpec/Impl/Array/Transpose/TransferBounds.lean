import Aeneas
import PencilSpec.Algorithm.Array.RegionWalk.Distributed
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.SlabCopy

/-! Refinement of `peer_transfer_slice` and `batch_block_bounds` (`transpose_kernel.rs`),
wire-slot bijections (`wireSlot`, `wireSendEquiv`, `wireRecvEquiv`), and the three
`TransposeDistributed` segment/slot finals (`sendSegStart`, `recvSegStart`, `dstSlot`),
covering both `Serial` and `Exec<'_>` (multi-batch and single-batch slab-split). -/
namespace PencilSpec.Impl.Array.Transpose.TransferBounds

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Impl.Array.Transpose.RegionWalk
open PencilSpec.Impl.Array.Transpose.RegionCopy
open PencilSpec.Impl.Array.Transpose.SlabCopy

/-! ## `peer_transfer_slice` and `batch_block_bounds` -/

private theorem peer_transfer_slice_tail
    (useB : Bool) (spU dispU extra_count : Std.Usize) :
    if dispU.val * extra_count.val + spU.val * extra_count.val ≤ Usize.max then
      ∃ sl : PeerTransferSlice,
        (do
          let o ← lift (Usize.checked_mul dispU extra_count)
          match o with
          | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
          | some v =>
            let o1 ← lift (Usize.checked_mul spU extra_count)
            match o1 with
            | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
            | some v1 =>
              let o2 ← lift (Usize.checked_add v v1)
              match o2 with
              | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
              | some v2 =>
                ok (core.result.Result.Ok (some (PeerTransferSlice.mk useB spU v v2)))) =
          ok (core.result.Result.Ok (some sl)) ∧
        sl.use_send_source = useB ∧
        sl.spatial_len.val = spU.val ∧
        sl.segment_start.val = dispU.val * extra_count.val ∧
        sl.segment_end.val = dispU.val * extra_count.val + spU.val * extra_count.val
    else
      (do
        let o ← lift (Usize.checked_mul dispU extra_count)
        match o with
        | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
        | some v =>
          let o1 ← lift (Usize.checked_mul spU extra_count)
          match o1 with
          | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
          | some v1 =>
            let o2 ← lift (Usize.checked_add v v1)
            match o2 with
            | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
            | some v2 =>
              ok (core.result.Result.Ok (some (PeerTransferSlice.mk useB spU v v2)))) =
        ok (core.result.Result.Err TransposeKernelError.CountOverflow) := by
  have hm1 := Usize.checked_mul_bv_spec dispU extra_count
  have hm2 := Usize.checked_mul_bv_spec spU extra_count
  by_cases hbound : dispU.val * extra_count.val + spU.val * extra_count.val ≤ Usize.max
  · rw [ite_eq_left hbound]
    cases hc1 : Usize.checked_mul dispU extra_count with
    | none => rw [hc1] at hm1; omega
    | some v =>
      rw [hc1] at hm1
      cases hc2 : Usize.checked_mul spU extra_count with
      | none => rw [hc2] at hm2; omega
      | some v1 =>
        rw [hc2] at hm2
        have ha := Usize.checked_add_bv_spec v v1
        cases hc3 : Usize.checked_add v v1 with
        | none => rw [hc3, hm1.2.1, hm2.2.1] at ha; omega
        | some v2 =>
          rw [hc3] at ha
          refine ⟨⟨useB, spU, v, v2⟩, ?_, rfl, rfl, hm1.2.1, ?_⟩
          · simp [lift, hc3]
          · rw [ha.2.1, hm1.2.1, hm2.2.1]
  · rw [ite_eq_right hbound]
    cases hc1 : Usize.checked_mul dispU extra_count with
    | none => simp [lift]
    | some v =>
      rw [hc1] at hm1
      cases hc2 : Usize.checked_mul spU extra_count with
      | none => simp [lift]
      | some v1 =>
        rw [hc2] at hm2
        have ha := Usize.checked_add_bv_spec v v1
        cases hc3 : Usize.checked_add v v1 with
        | none => simp [lift, hc3]
        | some v2 => rw [hc3, hm1.2.1, hm2.2.1] at ha; omega

private theorem peer_transfer_slice_body
    (peer : PeerSegment) (is_pack : Bool) (packed_self_coord : Option Std.Usize)
    (extra_count spU : Std.Usize) :
    let useSend := packed_self_coord = some peer.coordinate ∧ is_pack = false
    let disp := if is_pack ∨ useSend then peer.send_displacement.val else peer.receive_displacement.val
    if disp * extra_count.val + spU.val * extra_count.val ≤ Usize.max then
      ∃ sl : PeerTransferSlice,
        (do
          let use_send_source ←
            match packed_self_coord with
            | none => ok false
            | some coord => if is_pack then ok false else ok (decide (coord = peer.coordinate))
          let displacement ←
            if is_pack then ok peer.send_displacement
            else if use_send_source then ok peer.send_displacement
            else ok peer.receive_displacement
          let o ← lift (Usize.checked_mul displacement extra_count)
          match o with
          | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
          | some v =>
            let o1 ← lift (Usize.checked_mul spU extra_count)
            match o1 with
            | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
            | some v1 =>
              let o2 ← lift (Usize.checked_add v v1)
              match o2 with
              | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
              | some v2 =>
                ok (core.result.Result.Ok (some (PeerTransferSlice.mk use_send_source spU v v2)))) =
          ok (core.result.Result.Ok (some sl)) ∧
        sl.use_send_source = decide useSend ∧
        sl.spatial_len.val = spU.val ∧
        sl.segment_start.val = disp * extra_count.val ∧
        sl.segment_end.val = disp * extra_count.val + spU.val * extra_count.val
    else
      (do
        let use_send_source ←
          match packed_self_coord with
          | none => ok false
          | some coord => if is_pack then ok false else ok (decide (coord = peer.coordinate))
        let displacement ←
          if is_pack then ok peer.send_displacement
          else if use_send_source then ok peer.send_displacement
          else ok peer.receive_displacement
        let o ← lift (Usize.checked_mul displacement extra_count)
        match o with
        | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
        | some v =>
          let o1 ← lift (Usize.checked_mul spU extra_count)
          match o1 with
          | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
          | some v1 =>
            let o2 ← lift (Usize.checked_add v v1)
            match o2 with
            | none => ok (core.result.Result.Err TransposeKernelError.CountOverflow)
            | some v2 =>
              ok (core.result.Result.Ok (some (PeerTransferSlice.mk use_send_source spU v v2)))) =
        ok (core.result.Result.Err TransposeKernelError.CountOverflow) := by
  cases packed_self_coord with
  | none =>
    cases is_pack <;>
    · dsimp only
      simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, false_or, true_or,
        reduceCtorEq, false_and, decide_false]
      exact peer_transfer_slice_tail false spU _ extra_count
  | some coord =>
    cases is_pack with
    | true =>
      dsimp only
      simp only [bind_ok, Bool.true_eq_false, ↓reduceIte, true_or, and_false, decide_false]
      exact peer_transfer_slice_tail false spU peer.send_displacement extra_count
    | false =>
      dsimp only
      by_cases hceq : coord = peer.coordinate
      · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, false_or, hceq,
          decide_true, and_self]
        exact peer_transfer_slice_tail true spU peer.send_displacement extra_count
      · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, false_or, hceq,
          Option.some.injEq, decide_false, and_true]
        exact peer_transfer_slice_tail false spU peer.receive_displacement extra_count

/-- Exact total specification of `peer_transfer_slice` across all inputs and both 32- and 64-bit
`usize`. -/
theorem peer_transfer_slice_spec (peer : PeerSegment) (is_pack : Bool)
    (skip_coord packed_self_coord : Option Std.Usize) (extra_count : Std.Usize) :
    let spatialLen := if is_pack then peer.send_len.val else peer.receive_len.val
    let skipped := extra_count.val = 0 ∨ spatialLen = 0 ∨ skip_coord = some peer.coordinate
    let useSend := packed_self_coord = some peer.coordinate ∧ is_pack = false
    let disp := if is_pack ∨ useSend then peer.send_displacement.val else peer.receive_displacement.val
    if skipped then
      peer_transfer_slice peer is_pack skip_coord packed_self_coord extra_count = ok (.Ok none)
    else if disp * extra_count.val + spatialLen * extra_count.val ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer is_pack skip_coord packed_self_coord extra_count =
          ok (.Ok (some sl)) ∧
        sl.use_send_source = decide useSend ∧
        sl.spatial_len.val = spatialLen ∧
        sl.segment_start.val = disp * extra_count.val ∧
        sl.segment_end.val = disp * extra_count.val + spatialLen * extra_count.val
    else
      peer_transfer_slice peer is_pack skip_coord packed_self_coord extra_count =
        ok (.Err .CountOverflow) := by
  intro spatialLen skipped useSend disp
  unfold peer_transfer_slice
  by_cases he : extra_count = 0#usize
  · have hev : extra_count.val = 0 := by rw [he]; rfl
    have hsk : skipped := Or.inl hev
    simp [he, hsk]
  · have hev : extra_count.val ≠ 0 := fun h => he (by apply UScalar.eq_of_val_eq; exact h)
    simp only [he, ↓reduceIte]
    set spU : Std.Usize := if is_pack then peer.send_len else peer.receive_len
    have hsp_eq : spU.val = spatialLen := by cases is_pack <;> rfl
    have hsp_bind : (if is_pack then (ok peer.send_len : Result Std.Usize) else ok peer.receive_len) =
        ok spU := by cases is_pack <;> rfl
    rw [hsp_bind, bind_ok]
    by_cases hsp0 : spU = 0#usize
    · have hspv : spatialLen = 0 := by rw [← hsp_eq, hsp0]; rfl
      have hsk : skipped := Or.inr (Or.inl hspv)
      simp [hsp0, hsk]
    · have hspv : spatialLen ≠ 0 := fun h => hsp0 (by apply UScalar.eq_of_val_eq; rw [hsp_eq]; exact h)
      simp only [hsp0, ↓reduceIte]
      by_cases hskip : skip_coord = some peer.coordinate
      · have hsk : skipped := Or.inr (Or.inr hskip)
        rw [ite_eq_left hsk, hskip]; simp
      · have hnsk : ¬ skipped := by
          intro h; rcases h with h | h | h
          · exact hev h
          · exact hspv h
          · exact hskip h
        rw [ite_eq_right hnsk, ← hsp_eq]
        cases skip_coord with
        | none => exact peer_transfer_slice_body peer is_pack packed_self_coord extra_count spU
        | some skip =>
          have hne : skip ≠ peer.coordinate := fun h => hskip (congrArg some h)
          simp only [hne, ↓reduceIte]
          exact peer_transfer_slice_body peer is_pack packed_self_coord extra_count spU

/-- Exact total specification of `batch_block_bounds` across all inputs and both 32- and 64-bit
`usize`. -/
theorem batch_block_bounds_spec
    (src_batch src_segment_start src_block dst_batch dst_segment_start dst_block : Std.Usize) :
    let srcOk := src_segment_start.val + src_batch.val * src_block.val + src_block.val ≤ Usize.max
    let dstOk := dst_segment_start.val + dst_batch.val * dst_block.val + dst_block.val ≤ Usize.max
    if srcOk ∧ dstOk then
      ∃ b, batch_block_bounds src_batch src_segment_start src_block dst_batch dst_segment_start
          dst_block = ok (.Ok b) ∧
        b.src_start.val = src_segment_start.val + src_batch.val * src_block.val ∧
        b.src_end.val = b.src_start.val + src_block.val ∧
        b.dst_start.val = dst_segment_start.val + dst_batch.val * dst_block.val ∧
        b.dst_end.val = b.dst_start.val + dst_block.val
    else
      batch_block_bounds src_batch src_segment_start src_block dst_batch dst_segment_start
        dst_block = ok (.Err .CountOverflow) := by
  intro srcOk dstOk
  unfold batch_block_bounds
  have hmS := Usize.checked_mul_bv_spec src_batch src_block
  have hmD := Usize.checked_mul_bv_spec dst_batch dst_block
  by_cases hok : srcOk ∧ dstOk
  · rw [ite_eq_left hok]
    obtain ⟨hS, hD⟩ := hok
    cases hc0 : Usize.checked_mul src_batch src_block with
    | none => rw [hc0] at hmS; omega
    | some v =>
      rw [hc0] at hmS
      have ha1 := Usize.checked_add_bv_spec src_segment_start v
      cases hc1 : Usize.checked_add src_segment_start v with
      | none => rw [hc1] at ha1; omega
      | some v1 =>
        rw [hc1] at ha1
        have ha2 := Usize.checked_add_bv_spec v1 src_block
        cases hc2 : Usize.checked_add v1 src_block with
        | none => rw [hc2] at ha2; omega
        | some v2 =>
          rw [hc2] at ha2
          cases hc3 : Usize.checked_mul dst_batch dst_block with
          | none => rw [hc3] at hmD; omega
          | some v3 =>
            rw [hc3] at hmD
            have ha4 := Usize.checked_add_bv_spec dst_segment_start v3
            cases hc4 : Usize.checked_add dst_segment_start v3 with
            | none => rw [hc4] at ha4; omega
            | some v4 =>
              rw [hc4] at ha4
              have ha5 := Usize.checked_add_bv_spec v4 dst_block
              cases hc5 : Usize.checked_add v4 dst_block with
              | none => rw [hc5] at ha5; omega
              | some v5 =>
                rw [hc5] at ha5
                refine ⟨⟨v1, v2, v4, v5⟩, ?_, by dsimp only; omega, by dsimp only; omega,
                  by dsimp only; omega, by dsimp only; omega⟩
                simp [lift, hc1, hc2, hc4, hc5]
  · rw [ite_eq_right hok]
    cases hc0 : Usize.checked_mul src_batch src_block with
    | none => simp [lift]
    | some v =>
      rw [hc0] at hmS
      have ha1 := Usize.checked_add_bv_spec src_segment_start v
      cases hc1 : Usize.checked_add src_segment_start v with
      | none => simp [lift, hc1]
      | some v1 =>
        rw [hc1] at ha1
        have ha2 := Usize.checked_add_bv_spec v1 src_block
        cases hc2 : Usize.checked_add v1 src_block with
        | none => simp [lift, hc1, hc2]
        | some v2 =>
          rw [hc2] at ha2
          cases hc3 : Usize.checked_mul dst_batch dst_block with
          | none => simp [lift, hc1, hc2]
          | some v3 =>
            rw [hc3] at hmD
            have ha4 := Usize.checked_add_bv_spec dst_segment_start v3
            cases hc4 : Usize.checked_add dst_segment_start v3 with
            | none => simp [lift, hc1, hc2, hc4]
            | some v4 =>
              rw [hc4] at ha4
              have ha5 := Usize.checked_add_bv_spec v4 dst_block
              cases hc5 : Usize.checked_add v4 dst_block with
              | none => simp [lift, hc1, hc2, hc4, hc5]
              | some v5 =>
                rw [hc5] at ha5
                exfalso; exact hok ⟨by omega, by omega⟩

/-! ## Wire-slot bijections (`wire_perm`) -/

section WireBijection

variable {n M : ℕ}

private lemma region_ext_pos {N : ℕ} {r : Region N} (hpos : 0 < r.size) (a : Fin N) :
    0 < r.ext a := by
  have := lo_lt_hi_of_size_pos r hpos a
  unfold Region.ext; omega

/-- Bijection between logical payload slots `Fin r.size` and wire-permuted payload slots under
`w : Equiv.Perm (Fin (n + 1))`. Collapses to `Equiv.refl` when `w = Equiv.refl _`. -/
def wireSlot (w : Equiv.Perm (Fin (n + 1))) (r : Region (n + 1)) (hpos : 0 < r.size) :
    Fin r.size ≃ Fin r.size where
  toFun s :=
    let g := r.payloadCoord s.val
    ⟨(permuteRegion w r).payload (g ∘ w), by
      have hg : g ∈ r.toSet := Region.payloadCoord_mem r (region_ext_pos hpos) s.val s.isLt
      have hlt := Region.payload_lt (permuteRegion w r) (g ∘ w) (mem_permuteRegion_toSet w hg)
      rwa [permuteRegion_size w r] at hlt⟩
  invFun s :=
    let g : Fin (n + 1) → ℕ := fun a => (permuteRegion w r).payloadCoord s.val (w.symm a)
    ⟨r.payload g, by
      have hpos' : 0 < (permuteRegion w r).size := by rw [permuteRegion_size]; exact hpos
      have hgw := Region.payloadCoord_mem (permuteRegion w r) (region_ext_pos hpos') s.val
        (by rw [permuteRegion_size]; exact s.isLt)
      have hg : g ∈ r.toSet := fun a => by
        simpa [g, permuteRegion] using hgw (w.symm a)
      exact Region.payload_lt r g hg⟩
  left_inv s := by
    apply Fin.ext
    dsimp only
    have hpos' : 0 < (permuteRegion w r).size := by rw [permuteRegion_size]; exact hpos
    have hg := Region.payloadCoord_mem r (region_ext_pos hpos) s.val s.isLt
    have hgw := mem_permuteRegion_toSet w hg
    have hcoord : (fun a => (permuteRegion w r).payloadCoord
        ((permuteRegion w r).payload (r.payloadCoord s.val ∘ w)) (w.symm a)) =
        r.payloadCoord s.val := by
      funext a
      rw [Region.payloadCoord_payload (permuteRegion w r) _ hgw]
      simp
    rw [hcoord, Region.payload_payloadCoord r (region_ext_pos hpos) s.val s.isLt]
  right_inv s := by
    apply Fin.ext
    dsimp only
    have hpos' : 0 < (permuteRegion w r).size := by rw [permuteRegion_size]; exact hpos
    have hs' : s.val < (permuteRegion w r).size := by rw [permuteRegion_size]; exact s.isLt
    have hgw := Region.payloadCoord_mem (permuteRegion w r) (region_ext_pos hpos') s.val hs'
    have hg : (fun a => (permuteRegion w r).payloadCoord s.val (w.symm a)) ∈ r.toSet := fun a => by
      simpa [permuteRegion] using hgw (w.symm a)
    have hcoord : (r.payloadCoord (r.payload fun a =>
        (permuteRegion w r).payloadCoord s.val (w.symm a))) ∘ w =
        (permuteRegion w r).payloadCoord s.val := by
      funext a
      rw [Function.comp_apply, Region.payloadCoord_payload r _ hg]
      simp
    rw [hcoord, Region.payload_payloadCoord (permuteRegion w r) (region_ext_pos hpos') s.val hs']

theorem wireSlot_payload (w : Equiv.Perm (Fin (n + 1))) (r : Region (n + 1))
    {g : Fin (n + 1) → ℕ} (hg : g ∈ r.toSet) :
    (wireSlot w r (Nat.lt_of_le_of_lt (Nat.zero_le _) (Region.payload_lt r g hg))
      ⟨r.payload g, Region.payload_lt r g hg⟩).val =
      (permuteRegion w r).payload (g ∘ w) := by
  change (permuteRegion w r).payload (r.payloadCoord (r.payload g) ∘ w) = _
  rw [Region.payloadCoord_payload r g hg]

theorem wireSlot_refl (r : Region (n + 1)) (hpos : 0 < r.size) :
    wireSlot (Equiv.refl (Fin (n + 1))) r hpos = Equiv.refl (Fin r.size) := by
  ext s
  change (permuteRegion (Equiv.refl (Fin (n + 1))) r).payload
    (r.payloadCoord s.val ∘ Equiv.refl (Fin (n + 1))) = s.val
  have hcomp : r.payloadCoord s.val ∘ Equiv.refl (Fin (n + 1)) = r.payloadCoord s.val := rfl
  have hreg : permuteRegion (Equiv.refl (Fin (n + 1))) r = r := rfl
  rw [hcomp, hreg, Region.payload_payloadCoord r (region_ext_pos hpos) s.val s.isLt]

/-- Per-segment wire-slot permutation on `PeerSlot`: keeps peer `k` and trailing batch `e` fixed
and permutes payload slot `s` by `wireSlot w (region k)`. -/
def wirePeerSlotEquiv (w : Equiv.Perm (Fin (n + 1))) (parts extra : ℕ)
    (reg : ℕ → Region (n + 1)) :
    PeerSlot parts extra (fun k => (reg k).size) ≃ PeerSlot parts extra (fun k => (reg k).size) where
  toFun p := ⟨p.1, p.2.1, wireSlot w (reg p.1.val) (Nat.lt_of_le_of_lt (Nat.zero_le _) p.2.2.isLt) p.2.2⟩
  invFun p := ⟨p.1, p.2.1, (wireSlot w (reg p.1.val) (Nat.lt_of_le_of_lt (Nat.zero_le _) p.2.2.isLt)).symm p.2.2⟩
  left_inv p := by
    rcases p with ⟨k, e, s⟩
    simp only [Equiv.symm_apply_apply]
  right_inv p := by
    rcases p with ⟨k, e, s⟩
    simp only [Equiv.apply_symm_apply]

theorem wirePeerSlotEquiv_refl (parts extra : ℕ) (reg : ℕ → Region (n + 1)) :
    wirePeerSlotEquiv (Equiv.refl (Fin (n + 1))) parts extra reg = Equiv.refl _ := by
  apply Equiv.ext
  rintro ⟨k, e, s⟩
  change (⟨k, e, wireSlot (Equiv.refl (Fin (n + 1))) (reg k.val) _ s⟩ :
    PeerSlot parts extra (fun k => (reg k).size)) = ⟨k, e, s⟩
  rw [wireSlot_refl]
  rfl

/-- Generic flat-buffer bijection induced by wire axis permutation `w` on any peer region table. -/
noncomputable def wireBufEquiv (w : Equiv.Perm (Fin (n + 1))) (parts extra : ℕ)
    (reg : ℕ → Region (n + 1)) :
    Fin (PeerSlot.len parts extra (fun k => (reg k).size)) ≃
      Fin (PeerSlot.len parts extra (fun k => (reg k).size)) :=
  (PeerSlot.peerEquiv parts extra (fun k => (reg k).size)).symm.trans
    ((wirePeerSlotEquiv w parts extra reg).trans
      (PeerSlot.peerEquiv parts extra (fun k => (reg k).size)))

theorem wireBufEquiv_refl (parts extra : ℕ) (reg : ℕ → Region (n + 1)) :
    wireBufEquiv (Equiv.refl (Fin (n + 1))) parts extra reg = Equiv.refl _ := by
  apply Equiv.ext
  intro i
  simp only [wireBufEquiv, Equiv.trans_apply, wirePeerSlotEquiv_refl, Equiv.refl_apply,
    Equiv.apply_symm_apply]

/-- Flat send-buffer bijection induced by wire axis permutation `w`. -/
noncomputable abbrev wireSendEquiv (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (extra : ℕ) :
    Fin (sendLen PS PD t c extra) ≃ Fin (sendLen PS PD t c extra) :=
  wireBufEquiv w (PS.parts t) extra (sendRegion PS PD t c)

/-- Flat receive-buffer bijection induced by wire axis permutation `w`. -/
noncomputable abbrev wireRecvEquiv (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (extra : ℕ) :
    Fin (recvLen PS PD t c extra) ≃ Fin (recvLen PS PD t c extra) :=
  wireBufEquiv w (PS.parts t) extra (recvRegion PS PD t c)

theorem wireSendEquiv_peerEquiv (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (extra : ℕ)
    (k : Fin (PS.parts t)) (e : Fin extra) (s : Fin (sendSize PS PD t c k)) :
    (wireSendEquiv PS PD t w c extra
      (PeerSlot.peerEquiv (PS.parts t) extra (sendSize PS PD t c) ⟨k, e, s⟩)).val =
      sendSegStart PS PD t c extra k.val e.val +
        (wireSlot w (sendRegion PS PD t c k.val)
          (Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt) s).val := by
  unfold wireSendEquiv wireBufEquiv
  change ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (sendRegion PS PD t c k).size))
    (wirePeerSlotEquiv w (PS.parts t) extra (sendRegion PS PD t c)
      ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (sendRegion PS PD t c k).size)).symm
        ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (sendRegion PS PD t c k).size))
          ⟨k, e, s⟩)))).val = _
  rw [Equiv.symm_apply_apply]
  exact sendIndex_seg PS PD t c extra k e _

theorem wireRecvEquiv_unpackIndex (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (extra : ℕ)
    (j : Fin (PS.parts t)) (e : Fin extra) {g : Fin (n + 1) → ℕ}
    (hg : g ∈ (recvRegion PS PD t c j.val).toSet) :
    (wireRecvEquiv PS PD t w c extra (unpackIndex PS PD t c extra j e g hg)).val =
      recvSegStart PS PD t c extra j.val e.val +
        (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) := by
  rw [unpackIndex_eq]
  let slot : PeerSlot (PS.parts t) extra (fun k => (recvRegion PS PD t c k).size) :=
    ⟨j, e, ⟨(recvRegion PS PD t c j.val).payload g, Region.payload_lt _ g hg⟩⟩
  unfold wireRecvEquiv wireBufEquiv
  change ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (recvRegion PS PD t c k).size))
    (wirePeerSlotEquiv w (PS.parts t) extra (recvRegion PS PD t c)
      ((PeerSlot.peerEquiv (PS.parts t) extra (fun k => (recvRegion PS PD t c k).size)).symm
        ⟨PeerSlot.index slot, PeerSlot.index_lt_len slot⟩))).val = _
  rw [PeerSlot.peerEquiv_symm_index slot]
  exact (recvIndex_seg PS PD t c extra j e _).trans
    (by rw [wireSlot_payload w (recvRegion PS PD t c j.val) hg])

theorem wireSendEquiv_refl (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ) :
    wireSendEquiv PS PD t (Equiv.refl (Fin (n + 1))) c extra = Equiv.refl _ :=
  wireBufEquiv_refl (PS.parts t) extra (sendRegion PS PD t c)

theorem wireRecvEquiv_refl (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ) :
    wireRecvEquiv PS PD t (Equiv.refl (Fin (n + 1))) c extra = Equiv.refl _ :=
  wireBufEquiv_refl (PS.parts t) extra (recvRegion PS PD t c)

end WireBijection

/-! ## `TransposeDistributed` coverage finals (#445, 6b2b2) -/

section DistributedFinals

variable {n M : ℕ}

/-- **`TransposeDistributed.sendSegStart` (`transfer_region_regions`).**
For any peer segment matching `sendSize`/`sendDisp`, `peer_transfer_slice` skips when `extra = 0`,
`sendSize = 0`, or `skip_coord = some peer.coordinate`, and otherwise returns `segment_start =
sendDisp * extra`; `batch_block_bounds` then gives `sendSegStart PS PD t c extra k e` on both the
pack path (`is_pack = true`, `dst_start`) and the in-place packed-self unpack path (`is_pack =
false`, `packed_self_coord = some peer.coordinate`, `src_start`). -/
theorem send_seg_start_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ)
    (peer : PeerSegment) (is_pack : Bool) (skip_coord packed_self_coord : Option Std.Usize)
    (extra_count batch local_len : Std.Usize)
    (hsl : peer.send_len.val = sendSize PS PD t c k)
    (hsd : peer.send_displacement.val = sendDisp PS PD t c k)
    (hrl : is_pack = false → peer.receive_len.val = sendSize PS PD t c k)
    (hself : is_pack = false → packed_self_coord = some peer.coordinate) :
    let skipped := extra_count.val = 0 ∨ sendSize PS PD t c k = 0 ∨ skip_coord = some peer.coordinate
    if skipped then
      peer_transfer_slice peer is_pack skip_coord packed_self_coord extra_count = ok (.Ok none)
    else if sendDisp PS PD t c k * extra_count.val + sendSize PS PD t c k * extra_count.val ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer is_pack skip_coord packed_self_coord extra_count =
          ok (.Ok (some sl)) ∧
        sl.use_send_source = !is_pack ∧
        sl.spatial_len.val = sendSize PS PD t c k ∧
        sl.segment_start.val = sendDisp PS PD t c k * extra_count.val ∧
        sl.segment_end.val = sendDisp PS PD t c k * extra_count.val + sendSize PS PD t c k * extra_count.val ∧
        (batch.val < extra_count.val →
          (if is_pack then
            batch.val * local_len.val + local_len.val ≤ Usize.max →
            ∃ b, batch_block_bounds batch 0#usize local_len batch sl.segment_start sl.spatial_len =
                ok (.Ok b) ∧
              b.src_start.val = batch.val * local_len.val ∧
              b.dst_start.val = sendSegStart PS PD t c extra_count.val k batch.val ∧
              b.dst_end.val = sendSegStart PS PD t c extra_count.val k batch.val + sendSize PS PD t c k
          else
            ∀ (dst_batch : Std.Usize),
              dst_batch.val * local_len.val + local_len.val ≤ Usize.max →
              ∃ b, batch_block_bounds batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len =
                  ok (.Ok b) ∧
                b.src_start.val = sendSegStart PS PD t c extra_count.val k batch.val ∧
                b.src_end.val = sendSegStart PS PD t c extra_count.val k batch.val + sendSize PS PD t c k ∧
                b.dst_start.val = dst_batch.val * local_len.val))
    else
      peer_transfer_slice peer is_pack skip_coord packed_self_coord extra_count =
        ok (.Err .CountOverflow) := by
  have hsp : (if is_pack then peer.send_len.val else peer.receive_len.val) = sendSize PS PD t c k := by
    cases is_pack with
    | true => exact hsl
    | false => exact hrl rfl
  have hdisp : (if is_pack = true ∨ (packed_self_coord = some peer.coordinate ∧ is_pack = false)
      then peer.send_displacement.val else peer.receive_displacement.val) = sendDisp PS PD t c k := by
    cases is_pack <;> simp [hsd, hself]
  have hspec := peer_transfer_slice_spec peer is_pack skip_coord packed_self_coord extra_count
  dsimp only at hspec
  rw [hsp, hdisp] at hspec
  intro skipped
  by_cases hsk : skipped
  · rw [ite_eq_left hsk]
    simpa [skipped, hsk] using hspec
  · rw [ite_eq_right hsk]
    by_cases hbound : sendDisp PS PD t c k * extra_count.val + sendSize PS PD t c k * extra_count.val ≤ Usize.max
    · rw [ite_eq_left hbound]
      have hspec' := hspec
      rw [ite_eq_right hsk, ite_eq_left hbound] at hspec'
      obtain ⟨sl, hrun, huse', hsl', hst', hend'⟩ := hspec'
      refine ⟨sl, hrun, ?_, hsl', hst', hend', fun hbe => ?_⟩
      · rw [huse']; cases is_pack <;> simp [hself]
      · have hseg_fit : sl.segment_start.val + batch.val * sl.spatial_len.val + sl.spatial_len.val ≤ Usize.max := by
          rw [hst', hsl']
          have hmul : (batch.val + 1) * sendSize PS PD t c k ≤ extra_count.val * sendSize PS PD t c k :=
            Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hbe)
          rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
          omega
        cases is_pack with
        | true =>
          intro hloc
          have hbb := batch_block_bounds_spec batch 0#usize local_len batch sl.segment_start sl.spatial_len
          dsimp only at hbb
          rw [ite_eq_left ⟨by simpa using hloc, hseg_fit⟩] at hbb
          obtain ⟨b, hbrun, hbs, -, hbd, hbde⟩ := hbb
          exact ⟨b, hbrun, by simpa using hbs, by rw [hbd, hst', hsl']; rfl,
            by rw [hbde, hbd, hst', hsl']; rfl⟩
        | false =>
          intro dst_batch hloc
          have hbb := batch_block_bounds_spec batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len
          dsimp only at hbb
          rw [ite_eq_left ⟨hseg_fit, by simpa using hloc⟩] at hbb
          obtain ⟨b, hbrun, hbs, hbse, hbd, -⟩ := hbb
          exact ⟨b, hbrun, by rw [hbs, hst', hsl']; rfl, by rw [hbse, hbs, hst', hsl']; rfl,
            by simpa using hbd⟩
    · rw [ite_eq_right hbound]
      simpa [skipped, hsk, hbound] using hspec

/-- **`TransposeDistributed.recvSegStart` (`transfer_region_regions`, `Region::blocks`, `Exec::copy`).**
For any non-packed-self peer segment matching `recvSize`/`recvDisp`, `peer_transfer_slice(is_pack =
false)` skips when `extra = 0`, `recvSize = 0`, or `skip_coord = some peer.coordinate`, and
otherwise returns `use_send_source = false` and `segment_start = recvDisp * extra`;
`batch_block_bounds` then gives `src_start = recvSegStart PS PD t c extra j e` for every trailing
batch `e < extra` (both `Region::blocks` for `Serial`/`Exec` multi-batch and `Exec::copy`
single-batch at `e = 0`). -/
theorem recv_seg_start_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ) (j : ℕ)
    (peer : PeerSegment) (skip_coord packed_self_coord : Option Std.Usize)
    (extra_count batch dst_batch local_len : Std.Usize)
    (hrl : peer.receive_len.val = recvSize PS PD t c j)
    (hrd : peer.receive_displacement.val = recvDisp PS PD t c j)
    (hnotSelf : packed_self_coord ≠ some peer.coordinate) :
    let skipped := extra_count.val = 0 ∨ recvSize PS PD t c j = 0 ∨ skip_coord = some peer.coordinate
    if skipped then
      peer_transfer_slice peer false skip_coord packed_self_coord extra_count = ok (.Ok none)
    else if recvDisp PS PD t c j * extra_count.val + recvSize PS PD t c j * extra_count.val ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer false skip_coord packed_self_coord extra_count =
          ok (.Ok (some sl)) ∧
        sl.use_send_source = false ∧
        sl.spatial_len.val = recvSize PS PD t c j ∧
        sl.segment_start.val = recvDisp PS PD t c j * extra_count.val ∧
        sl.segment_end.val = recvDisp PS PD t c j * extra_count.val + recvSize PS PD t c j * extra_count.val ∧
        (batch.val < extra_count.val →
          dst_batch.val * local_len.val + local_len.val ≤ Usize.max →
          ∃ b, batch_block_bounds batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len =
              ok (.Ok b) ∧
            b.src_start.val = recvSegStart PS PD t c extra_count.val j batch.val ∧
            b.src_end.val = recvSegStart PS PD t c extra_count.val j batch.val + recvSize PS PD t c j ∧
            b.dst_start.val = dst_batch.val * local_len.val)
    else
      peer_transfer_slice peer false skip_coord packed_self_coord extra_count =
        ok (.Err .CountOverflow) := by
  have hspec := peer_transfer_slice_spec peer false skip_coord packed_self_coord extra_count
  dsimp only at hspec
  simp only [Bool.false_eq_true, ↓reduceIte, hrl, hnotSelf, false_and, or_self, hrd,
    decide_false] at hspec
  intro skipped
  by_cases hsk : skipped
  · rw [ite_eq_left hsk]
    simpa [skipped, hsk] using hspec
  · rw [ite_eq_right hsk]
    by_cases hbound : recvDisp PS PD t c j * extra_count.val + recvSize PS PD t c j * extra_count.val ≤ Usize.max
    · rw [ite_eq_left hbound]
      have hspec' := hspec
      rw [ite_eq_right hsk, ite_eq_left hbound] at hspec'
      obtain ⟨sl, hrun, huse', hsl', hst', hend'⟩ := hspec'
      refine ⟨sl, hrun, huse', hsl', hst', hend', fun hbe hloc => ?_⟩
      have hseg_fit : sl.segment_start.val + batch.val * sl.spatial_len.val + sl.spatial_len.val ≤ Usize.max := by
        rw [hst', hsl']
        have hmul : (batch.val + 1) * recvSize PS PD t c j ≤ extra_count.val * recvSize PS PD t c j :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hbe)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
        omega
      have hbb := batch_block_bounds_spec batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len
      dsimp only at hbb
      rw [ite_eq_left ⟨hseg_fit, by simpa using hloc⟩] at hbb
      obtain ⟨b, hbrun, hbs, hbse, hbd, -⟩ := hbb
      exact ⟨b, hbrun, by rw [hbs, hst', hsl']; rfl, by rw [hbse, hbs, hst', hsl']; rfl,
        by simpa using hbd⟩
    · rw [ite_eq_right hbound]
      simpa [skipped, hsk, hbound] using hspec

/-- Helper: `permuteLayout w L` has the same `localLen` as `L`. -/
theorem permuteLayout_localLen {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) :
    (permuteLayout w L).localLen = L.localLen := by
  unfold Layout.localLen Layout.ext permuteLayout
  exact Fintype.prod_equiv w _ _ (fun _ => rfl)

/-- Helper: every coordinate `g ∈ r.toSet` has an unpack lane reading `(permuteRegion w r).payload
(g ∘ w)` and writing `L.off g`. -/
theorem permuted_unpack_lane (w : Equiv.Perm (Fin (n + 1))) {L : Layout (n + 1)}
    {r : Region (n + 1)} (h : Preflight L r) {g : Fin (n + 1) → ℕ} (hg : g ∈ r.toSet) :
    let rw := permuteRegion w r
    let walk := regionWalk (permuteLayout w L) rw
    let s := rw.payload (g ∘ w)
    s / walk.runLen < walk.outerLen ∧
    s % walk.runLen < walk.runLen ∧
    payloadCopy walk false (s / walk.runLen) (s % walk.runLen) = (s, L.off g) := by
  intro rw walk s
  have hgw : g ∘ w ∈ rw.toSet := mem_permuteRegion_toSet w hg
  have hpw : Preflight (permuteLayout w L) rw := Preflight.permute w h
  obtain ⟨hp, hi, -⟩ := slot_run hpw s (Region.payload_lt rw (g ∘ w) hgw)
  refine ⟨hp, hi, ?_⟩
  rw [payloadCopy_unpack_swap, payloadCopy_pack_coord hpw hgw, permuteLayout_off]
  rfl

/-- Helper: any destination offset `x` of an unpack lane `(p, i)` is `L.off g` for some `g ∈ r.toSet`. -/
theorem permuted_unpack_coord (w : Equiv.Perm (Fin (n + 1))) {L : Layout (n + 1)}
    {r : Region (n + 1)} (h : Preflight L r) {p i : ℕ}
    (hp : p < (regionWalk (permuteLayout w L) (permuteRegion w r)).outerLen)
    (hi : i < (regionWalk (permuteLayout w L) (permuteRegion w r)).runLen) :
    ∃ g ∈ r.toSet,
      (payloadCopy (regionWalk (permuteLayout w L) (permuteRegion w r)) false p i).2 = L.off g := by
  have hpw : Preflight (permuteLayout w L) (permuteRegion w r) := Preflight.permute w h
  have hlt := slot_lt (permuteLayout w L) p i hp hi
  let rw := permuteRegion w r
  let gw := rw.payloadCoord (p * (regionWalk (permuteLayout w L) rw).runLen + i)
  have hgw : gw ∈ rw.toSet := Region.payloadCoord_mem rw hpw.ext_pos _ hlt
  let g : Fin (n + 1) → ℕ := fun a => gw (w.symm a)
  have hg : g ∈ r.toSet := fun a => by simpa [g, rw, permuteRegion] using hgw (w.symm a)
  have hcomp : g ∘ w = gw := by funext a; simp [g]
  refine ⟨g, hg, ?_⟩
  have hpc := payloadCopy_pack hpw p i hp hi
  rw [payloadCopy_unpack_swap, hpc]
  change (permuteLayout w L).off gw = L.off g
  rw [← hcomp, permuteLayout_off]

/-- **`TransposeDistributed.dstSlot` (`Region::blocks` + `Exec::copy` single-batch slab-split).**
Covers both `Serial` / `Exec` multi-batch `Region::blocks` and `Exec::copy` single-batch parallel
slab-split under any wire axis permutation `w`:
1. In `Region::blocks` (`Serial::copy` and `Exec::copy` serial, small, multi-batch, or unsplit),
   `batch_block_bounds` slices batch `e = first + i` at `dst_start = i * localLen` inside the slab
   starting at `first * localLen`, and `copy_region` writes every `g ∈ recvRegion` at offset
   `(PD.layout c).off g` within that block — global index `first * localLen + b.dst_start + off =
   dstSlot PD c (first + i) g` — while preserving every slot outside `recvRegion`.
2. In `Exec::copy` single-batch (`extra = 1`, `e = 0`), `select_slab_split` either returns
   `Ok none` (falling back to (1)) or `Ok (some split)` where `batch_block_bounds(0, ...)` slices
   batch `0`, `packed_walk_strides` + `slab_walk` + `copy_region(false, false)` run per slab, and
   reassembly over any `CoversSlabs` writes every `g ∈ recvRegion` at `dstSlot PD c 0 g`,
   preserving every slot outside `recvRegion`. -/
theorem dst_slot_final {T : Type} {inst : core.marker.Copy T}
    (PS PD : Pencil (n + 1) M) (t : Fin M) (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ)
    (j : ℕ) (hpos : 0 < recvSize PS PD t c j)
    (hmax : (PD.layout c).localLen ≤ Usize.max)
    (extent stride pstride_buf sc dc : Slice Std.Usize)
    (outer_len run_len start rs max_off : Std.Usize)
    (he : vals extent = List.ofFn (permutedRecvWalk PS PD t w c j).extent)
    (hs : vals stride = List.ofFn (permutedRecvWalk PS PD t w c j).stride)
    (hpsb : pstride_buf.length = n + 1)
    (hst : start.val = (permutedRecvWalk PS PD t w c j).start)
    (hrs : rs.val = (permutedRecvWalk PS PD t w c j).runStride)
    (hol : outer_len.val = (permutedRecvWalk PS PD t w c j).outerLen)
    (hrl : run_len.val = (permutedRecvWalk PS PD t w c j).runLen)
    (hmo : max_off.val = walkMaxOffset (permutedRecvWalk PS PD t w c j))
    (hcS : sc.length = n + 1) (hcD : dc.length = n + 1)
    (hzS : ∀ q : Fin n, (vals sc)[q.val + 1]! = 0)
    (hzD : ∀ q : Fin n, (vals dc)[q.val + 1]! = 0) :
    -- (1) Whole-block `Region::blocks` (`Serial::copy` and `Exec::copy` serial/small/multi-batch/unsplit):
    (∀ (first : ℕ) (src_batch src_seg src_block dst_batch dst_block : Std.Usize)
       (src_block_s dst_block_s : Slice T),
      src_batch.val = first + dst_batch.val →
      src_seg.val + src_batch.val * src_block.val + src_block.val ≤ Usize.max →
      dst_batch.val * dst_block.val + dst_block.val ≤ Usize.max →
      dst_block.val = (PD.layout c).localLen →
      recvSize PS PD t c j ≤ src_block_s.length →
      (PD.layout c).localLen ≤ dst_block_s.length →
      ∃ b c1 c2 dst',
        batch_block_bounds src_batch src_seg src_block dst_batch 0#usize dst_block = ok (.Ok b) ∧
        copy_region inst extent outer_len true start rs stride sc false start rs stride dc
          src_block_s dst_block_s = ok (.Ok (), c1, c2, dst') ∧
        (∀ g ∈ (recvRegion PS PD t c j).toSet,
          first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
            dstSlot PD c src_batch.val g ∧
          dst'.val[(PD.layout c).off g]? =
            src_block_s.val[(permuteRegion w (recvRegion PS PD t c j)).payload (g ∘ w)]?) ∧
        (∀ x, (∀ g ∈ (recvRegion PS PD t c j).toSet,
            first * (PD.layout c).localLen + b.dst_start.val + x ≠ dstSlot PD c src_batch.val g) →
          dst'.val[x]? = dst_block_s.val[x]?)) ∧
    -- (2) Single-batch parallel `Exec::copy` slab-split (`e = 0`):
    (∀ (src_seg src_block dst_block : Std.Usize) (src_block_s dst_block_s : Slice T),
      src_seg.val + src_block.val ≤ Usize.max →
      dst_block.val = (PD.layout c).localLen →
      recvSize PS PD t c j ≤ src_block_s.length →
      (PD.layout c).localLen ≤ dst_block_s.length →
      ∃ b, batch_block_bounds 0#usize src_seg src_block 0#usize 0#usize dst_block = ok (.Ok b) ∧
        ∃ splitOpt, select_slab_split extent stride start = ok (.Ok splitOpt) ∧
          ∀ split, splitOpt = some split →
            split.dst_start.val + split.dst_len.val ≤ (PD.layout c).localLen ∧
            ∃ pmax pstride, packed_walk_strides extent pstride_buf = ok (.Ok pmax, pstride) ∧
              ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                (∀ (first count base : Std.Usize) (part : Slice T),
                  0 < count.val → first.val + count.val ≤ (permuteRegion w (recvRegion PS PD t c j)).ext ax →
                  base.val = split.dst_start.val + first.val * split.slab.val →
                  part.length = count.val * split.slab.val →
                  ∃ ssum sext dsum dext c1 c2 part',
                    slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                      first count 0#usize = ok (.Ok ssum, sext) ∧
                    slab_walk extent stride start outer_len run_len rs max_off split.axis
                      first count base = ok (.Ok dsum, dext) ∧
                    copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                      false dsum.start dsum.run_stride stride dc src_block_s part =
                        ok (.Ok (), c1, c2, part') ∧
                    part'.length = part.length) ∧
                ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List T),
                  CoversSlabs ((permuteRegion w (recvRegion PS PD t c j)).ext ax) slabs →
                  (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                    dstFinal[x]? = dst_block_s.val[x]?) →
                  (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice T),
                    first.val = s.1 → count.val = s.2 →
                    base.val = split.dst_start.val + s.1 * split.slab.val →
                    part.length = s.2 * split.slab.val →
                    (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                    ∀ ssum sext dsum dext c1 c2 part',
                      slab_walk extent pstride 0#usize outer_len run_len 1#usize pmax split.axis
                        first count 0#usize = ok (.Ok ssum, sext) →
                      slab_walk extent stride start outer_len run_len rs max_off split.axis
                        first count base = ok (.Ok dsum, dext) →
                      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride sc
                        false dsum.start dsum.run_stride stride dc src_block_s part =
                          ok (.Ok (), c1, c2, part') →
                      ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                  (∀ g ∈ (recvRegion PS PD t c j).toSet,
                    dstFinal[dstSlot PD c 0 g]? =
                      src_block_s.val[(permuteRegion w (recvRegion PS PD t c j)).payload (g ∘ w)]?) ∧
                  (∀ x, (∀ g ∈ (recvRegion PS PD t c j).toSet, x ≠ dstSlot PD c 0 g) →
                    dstFinal[x]? = dst_block_s.val[x]?)) := by
  have hp0 : Preflight (PD.layout c) (recvRegion PS PD t c j) :=
    preflight_inter_right _ _ _ (lo_lt_hi_of_size_pos _ hpos)
  have hpw : Preflight (permuteLayout w (PD.layout c)) (permuteRegion w (recvRegion PS PD t c j)) :=
    Preflight.permute w hp0
  have hmaxw : (permuteLayout w (PD.layout c)).localLen ≤ Usize.max := by
    rw [permuteLayout_localLen]; exact hmax
  have hsz : (permuteRegion w (recvRegion PS PD t c j)).size = recvSize PS PD t c j :=
    permuteRegion_size w _
  constructor
  · intro first src_batch src_seg src_block dst_batch dst_block src_block_s dst_block_s
      hbatch hsrcOk hdstOk hdstBlock hsrcLen hdstLen
    have hbb := batch_block_bounds_spec src_batch src_seg src_block dst_batch 0#usize dst_block
    dsimp only at hbb
    rw [ite_eq_left ⟨hsrcOk, by simpa using hdstOk⟩] at hbb
    obtain ⟨b, hbrun, -, -, hbdst, -⟩ := hbb
    have hbdst' : b.dst_start.val = dst_batch.val * (PD.layout c).localLen := by
      simpa [hdstBlock] using hbdst
    obtain ⟨⟨c1, c2, dst', hcopy, hlanes, hpres⟩, -⟩ :=
      SlabCopy.copy_region_payloadCopy_final (inst := inst) false
        (permuteLayout w (PD.layout c)) (permuteRegion w (recvRegion PS PD t c j)) hpw hmaxw
        extent stride pstride_buf sc dc outer_len run_len start rs max_off src_block_s dst_block_s
        he hs hpsb hst hrs hol hrl hmo hcS hcD hzS hzD
        (by simpa [hsz] using hsrcLen) (by simpa [permuteLayout_localLen] using hdstLen)
    refine ⟨b, c1, c2, dst', hbrun, hcopy, ?_, ?_⟩
    · intro g hg
      have hslot : first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
          dstSlot PD c src_batch.val g := by
        rw [hbdst', hbatch, dstSlot, Nat.add_mul]
      obtain ⟨hp, hi, hl⟩ := permuted_unpack_lane w hp0 hg
      have hget := hlanes _ hp _ hi
      rw [hl] at hget
      exact ⟨hslot, hget⟩
    · intro x hx
      refine hpres x fun p hp i hi hxeq => ?_
      obtain ⟨g, hg, hgoff⟩ := permuted_unpack_coord w hp0 hp hi
      rw [hgoff] at hxeq
      exact hx g hg (by rw [hbdst', hbatch, dstSlot, Nat.add_mul, hxeq])
  · intro src_seg src_block dst_block src_block_s dst_block_s hsrcOk hdstBlock hsrcLen hdstLen
    have hbb := batch_block_bounds_spec 0#usize src_seg src_block 0#usize 0#usize dst_block
    dsimp only at hbb
    rw [ite_eq_left ⟨by simpa using hsrcOk, by simpa [hdstBlock] using hmax⟩] at hbb
    obtain ⟨b, hbrun, -, -, -, -⟩ := hbb
    obtain ⟨-, hslab⟩ :=
      SlabCopy.copy_region_payloadCopy_final (inst := inst) false
        (permuteLayout w (PD.layout c)) (permuteRegion w (recvRegion PS PD t c j)) hpw hmaxw
        extent stride pstride_buf sc dc outer_len run_len start rs max_off src_block_s dst_block_s
        he hs hpsb hst hrs hol hrl hmo hcS hcD hzS hzD
        (by simpa [hsz] using hsrcLen) (by simpa [permuteLayout_localLen] using hdstLen)
    obtain ⟨splitOpt, hsel, hrest⟩ := hslab rfl
    refine ⟨b, hbrun, splitOpt, hsel, fun split hsome => ?_⟩
    obtain ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, hreas⟩ := hrest split hsome
    rw [permuteLayout_localLen] at hbnd
    refine ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, fun slabs dstFinal hcov hout hin => ?_⟩
    obtain ⟨g1, g2⟩ := hreas slabs dstFinal hcov hout hin
    refine ⟨fun g hg => ?_, fun x hx => ?_⟩
    · obtain ⟨hp, hi, hl⟩ := permuted_unpack_lane w hp0 hg
      have hget := g1 _ hp _ hi
      rw [hl] at hget
      simpa [dstSlot] using hget
    · refine g2 x fun p hp i hi hxeq => ?_
      obtain ⟨g, hg, hgoff⟩ := permuted_unpack_coord w hp0 hp hi
      rw [hgoff] at hxeq
      exact hx g hg (by simpa [dstSlot] using hxeq)

end DistributedFinals

end PencilSpec.Impl.Array.Transpose.TransferBounds
