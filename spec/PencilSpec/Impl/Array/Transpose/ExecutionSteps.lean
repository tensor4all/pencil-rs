import Aeneas
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.Array.ManyStateRefinement
import PencilSpec.Impl.Array.Transpose.PreflightCommon
import PencilSpec.Impl.Array.Transpose.ExchangeBuffers

/-! Refinement of `TransposeExecution` (`Setting.check`, `Setting.pack`, `selfCopy`, `selfPacked`,
`Setting.self`, `unpackFrom`, `Setting.unpack`) across `prepare_execution`, `prepare_in_place`,
`pack_source`, `copy_self_region_regions`, `unpack_views`, `unpack_in_place`, and
`timed_finish_in_place`, covering both `Serial` and `Exec<'_>` (multi-batch `Region::blocks` and
single-batch parallel `Exec::copy` slab-split). -/
namespace PencilSpec.Impl.Array.Transpose.ExecutionSteps

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Impl.Array.ManyStateRefinement
open PencilSpec.Impl.Array.Transpose.RegionWalk
open PencilSpec.Impl.Array.Transpose.RegionCopy
open PencilSpec.Impl.Array.Transpose.SlabCopy
open PencilSpec.Impl.Array.Transpose.Regions
open PencilSpec.Impl.Array.Transpose.Shared
open PencilSpec.Impl.Array.Transpose.PreflightCounts
open PencilSpec.Impl.Array.Transpose.PreflightCommon
open PencilSpec.Impl.Array.Transpose.TransferBounds
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers

private def mkUsize (v : ℕ) (hv : v ≤ Usize.max) : Std.Usize :=
  Usize.ofNatCore v (by
    have h1 := usize_max_eq
    have h2 : 0 < 2 ^ System.Platform.numBits := Nat.two_pow_pos _
    change v < 2 ^ System.Platform.numBits
    omega)

private theorem mkUsize_val (v : ℕ) (hv : v ≤ Usize.max) : (mkUsize v hv).val = v := rfl

private theorem result_ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have h1 := congrArg (fun r : Result α => r ⦃ fun x => x = b ⦄) h
  simpa using h1

private theorem usize_le_max (u : Std.Usize) : u.val ≤ Usize.max := by
  rw [usize_max_eq]
  have hb := u.hBounds
  change u.val < 2 ^ System.Platform.numBits at hb
  omega

private theorem wireSendEquiv_val_congr {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) {e₁ e₂ : ℕ} (he : e₁ = e₂)
    (i₁ : Fin (sendLen PS PD t c e₁)) (i₂ : Fin (sendLen PS PD t c e₂)) (hi : i₁.val = i₂.val) :
    (wireSendEquiv PS PD t w c e₁ i₁).val = (wireSendEquiv PS PD t w c e₂ i₂).val := by
  subst he
  have : i₁ = i₂ := Fin.ext hi
  subst this; rfl

private theorem wireRecvEquiv_val_congr {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) {e₁ e₂ : ℕ} (he : e₁ = e₂)
    (i₁ : Fin (recvLen PS PD t c e₁)) (i₂ : Fin (recvLen PS PD t c e₂)) (hi : i₁.val = i₂.val) :
    (wireRecvEquiv PS PD t w c e₁ i₁).val = (wireRecvEquiv PS PD t w c e₂ i₂).val := by
  subst he
  have : i₁ = i₂ := Fin.ext hi
  subst this; rfl

private theorem sendPeer_symm_congr {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) {e₁ e₂ : ℕ} (he : e₁ = e₂)
    (i₁ : Fin (sendLen PS PD t c e₁)) (i₂ : Fin (sendLen PS PD t c e₂)) (hi : i₁.val = i₂.val) :
    ((PeerSlot.peerEquiv (PS.parts t) e₁ (sendSize PS PD t c)).symm i₁).1 =
      ((PeerSlot.peerEquiv (PS.parts t) e₂ (sendSize PS PD t c)).symm i₂).1 := by
  subst he; have : i₁ = i₂ := Fin.ext hi; subst this; rfl

private theorem recvPeer_symm_congr {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) {e₁ e₂ : ℕ} (he : e₁ = e₂)
    (i₁ : Fin (recvLen PS PD t c e₁)) (i₂ : Fin (recvLen PS PD t c e₂)) (hi : i₁.val = i₂.val) :
    ((PeerSlot.peerEquiv (PS.parts t) e₁ (recvSize PS PD t c)).symm i₁).1 =
      ((PeerSlot.peerEquiv (PS.parts t) e₂ (recvSize PS PD t c)).symm i₂).1 := by
  subst he; have : i₁ = i₂ := Fin.ext hi; subst this; rfl

private theorem sendBuffer_congr {n M : ℕ} {α : Type} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (c : Fin M → ℕ) (src : (Fin M → ℕ) → ℕ → α) {e₁ e₂ : ℕ} (he : e₁ = e₂)
    (i₁ : Fin (sendLen PS PD t c e₁)) (i₂ : Fin (sendLen PS PD t c e₂)) (hi : i₁.val = i₂.val) :
    sendBuffer PS PD t c e₁ src i₁ = sendBuffer PS PD t c e₂ src i₂ := by
  subst he; have : i₁ = i₂ := Fin.ext hi; subst this; rfl

private theorem peerEquiv_val_congr {parts : ℕ} {size : ℕ → ℕ} {e₁ e₂ : ℕ} (he : e₁ = e₂)
    (k : Fin parts) (b₁ : Fin e₁) (b₂ : Fin e₂) (hb : b₁.val = b₂.val) (s : Fin (size k.val)) :
    (PeerSlot.peerEquiv parts e₁ size ⟨k, b₁, s⟩).val =
      (PeerSlot.peerEquiv parts e₂ size ⟨k, b₂, s⟩).val := by
  subst he; have : b₁ = b₂ := Fin.ext hb; subst this; rfl

private theorem unpackFrom_congr_extra {n M : ℕ} {α : Type} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c)
    (selfFn : ℕ → (Fin (n + 1) → ℕ) → α) (recvVal : ℕ → α) (before : ℕ → α)
    {e₁ e₂ : ℕ} (he : e₁ = e₂) (slot : ℕ) :
    unpackFrom PS PD t h e₁ c hc selfFn (fun i => recvVal i.val) before slot =
      unpackFrom PS PD t h e₂ c hc selfFn (fun i => recvVal i.val) before slot := by
  subst he; rfl

/-! ## `TransposeExecution.Setting.check` (`prepare_execution` / `prepare_in_place`) -/

section SettingCheck

/-- **`TransposeExecution.Setting.check` out-of-place (`TransposePlanCore::prepare_execution`).**
Staged identically to `PreflightCommon.prepare_execution_final` (`views_gate`, then `cache_hit`,
then `ensure_workspace` or `exchange_requirements` + `fill_exchange_counts` + `check_peer_regions`),
refining `T.check r s` whenever `T.inPlace = false`. -/
theorem setting_check_views_final {N M k : ℕ} {α : Type} (T : Setting N M k) (r : Fin k)
    (hinPlace : T.inPlace = false)
    (sourceMatches destinationMatches : Bool) (sourceExtra destinationExtra : Slice Std.Usize)
    (hs : sourceMatches = decide ((T.locals r).views.1 = (T.locals r).planSource))
    (hd : destinationMatches = decide ((T.locals r).views.2 = (T.locals r).planDestination))
    (hse : vals sourceExtra = (T.locals r).extras.1)
    (hde : vals destinationExtra = (T.locals r).extras.2) :
    ∃ g, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
      (∀ e, g = .Err e → ∀ s : RankState α,
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
          some (T.check r s)) ∧
      (g = .Ok () → ∀ (s : RankState α) (a : CommonCall), a.Valid → a.common = T.common r s →
        ∃ hit, cache_hit a.cached a.key = ok hit ∧
          (hit = true → ∃ w,
            ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
            resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
              some (T.check r s) ∧
            a.cached.map keyModel = cacheAfter (T.common r s)) ∧
          (hit = false →
            ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
            (∀ e, r1 = .Err e →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                some (T.check r s) ∧ a.cached.map keyModel = cacheAfter (T.common r s)) ∧
            (∀ r', r1 = .Ok r' → a.allocates = false →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                (.Err .PreparationFailed) = some (T.check r s) ∧
                cacheAfter (T.common r s) = none) ∧
            (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
              ∃ r2 r3,
                fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                  a.selfIndex sc sd rc rd = ok r2 ∧
                check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                  a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                  a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                  (fullTail a.key r' r2.1 r3).1 = some (T.check r s) ∧
                (fullTail a.key r' r2.1 r3).2.map keyModel = cacheAfter (T.common r s)))) := by
  have hcheck : ∀ s : RankState α, T.check r s =
      prepareViews (T.common r s) (T.locals r).planSource (T.locals r).planDestination
        (T.locals r).views.1 (T.locals r).views.2 (vals sourceExtra) (vals destinationExtra) := by
    intro s; simp [Setting.check, hinPlace, hse, hde]
  obtain ⟨g, hg, herr, hok⟩ := prepare_execution_final sourceMatches destinationMatches
    sourceExtra destinationExtra (T.locals r).planSource (T.locals r).planDestination
    (T.locals r).views.1 (T.locals r).views.2 hs hd
  refine ⟨g, hg, fun e he s => by rw [hcheck s]; exact herr e he (T.common r s),
    fun hgok s a hv hcom => ?_⟩
  rw [hcheck s, ← hcom]
  exact hok hgok a hv

/-- **`TransposeExecution.Setting.check` in-place (`TransposePlanCore::prepare_in_place`).**
Staged identically to `PreflightCommon.prepare_in_place_final` (`ArrayControlKernel.active_layout`,
then `in_place_gate`, then `cache_hit`, then `ensure_workspace` or `exchange_requirements` +
`fill_exchange_counts` + `check_peer_regions`), refining `T.check r s` whenever `T.inPlace = true`. -/
theorem setting_check_in_place_final {N M k : ℕ} {α : Type} (T : Setting N M k) (r : Fin k)
    (hinPlace : T.inPlace = true)
    (state : LayoutState) (count : Std.Usize) (sourceMatches : Bool)
    (hstate : ∀ i, state = .Valid i → i.val < count.val)
    (hs : ∀ i, state = .Valid i → sourceMatches = decide (i.val = (T.locals r).planSource)) :
    ∃ act, active_layout state count = ok act ∧
      (∀ e, act = .Err e → e = .Poisoned ∧ ∀ s : RankState α,
        s.data.active = layoutActive state → T.check r s = .error .poisoned) ∧
      (∀ i, act = .Ok i → ∃ g, in_place_gate sourceMatches (T.locals r).registered = ok g ∧
        (∀ e, g = .Err e → ∀ s : RankState α, s.data.active = layoutActive state →
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
            some (T.check r s)) ∧
        (g = .Ok () → (T.locals r).registered = true ∧
          ∀ (s : RankState α) (a : CommonCall), a.Valid →
            s.data.active = layoutActive state → a.common = T.common r s →
            ∃ hit, cache_hit a.cached a.key = ok hit ∧
              (hit = true → ∃ w,
                ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                  some (T.check r s) ∧
                a.cached.map keyModel = cacheAfter (T.common r s)) ∧
              (hit = false →
                ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                (∀ e, r1 = .Err e →
                  resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                    some (T.check r s) ∧ a.cached.map keyModel = cacheAfter (T.common r s)) ∧
                (∀ r', r1 = .Ok r' → a.allocates = false →
                  resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                    (.Err .PreparationFailed) = some (T.check r s) ∧
                    cacheAfter (T.common r s) = none) ∧
                (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                  ∃ r2 r3,
                    fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                      a.selfIndex sc sd rc rd = ok r2 ∧
                    check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                      a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                      a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                      (fullTail a.key r' r2.1 r3).1 = some (T.check r s) ∧
                    (fullTail a.key r' r2.1 r3).2.map keyModel = cacheAfter (T.common r s))))) := by
  have hcheck : ∀ s : RankState α, s.data.active = layoutActive state →
      T.check r s = prepareInPlace (T.common r s) (T.locals r).planSource (layoutActive state)
        (T.locals r).registered := by
    intro s hact; simp [Setting.check, hinPlace, hact]
  obtain ⟨act, hact, herr, hok⟩ := prepare_in_place_final state count sourceMatches
    (T.locals r).registered (T.locals r).planSource hstate hs
  refine ⟨act, hact, fun e he => ⟨(herr e he).1, fun s hactS => by
      rw [hcheck s hactS]; exact (herr e he).2 (T.common r s)⟩,
    fun i hi => ?_⟩
  obtain ⟨g, hg, hgerr, hgok⟩ := hok i hi
  refine ⟨g, hg, fun e he s hactS => by
      rw [hcheck s hactS]; exact hgerr e he (T.common r s),
    fun hgok' => ⟨(hgok hgok').1, fun s a hv hactS hcom => ?_⟩⟩
  rw [hcheck s hactS, ← hcom]
  exact (hgok hgok').2 a hv

end SettingCheck

/-! ## `TransposeExecution.Setting.pack` (`pack_source`, F13) -/

section SettingPack

variable {n M k : ℕ} {α : Type} {inst : core.marker.Copy α}

/-- **`TransposeExecution.Setting.pack` (`TransposePlanCore::pack_source`, F13).**
Covers both out-of-place (`T.inPlace = false`, `skip_self = true` leaves the self send segment
stale as `d.send`) and in-place (`T.inPlace = true`, `skip_self = false` packs all peers including
self) under any wire axis permutation `w` (`wireSendEquiv`, identity when `w = Equiv.refl _`),
preserving tail slots `≥ sendLen` and all other `Buffers` fields. -/
theorem setting_pack_final (T : Setting (n + 1) M k) (r : Fin k)
    (w : Equiv.Perm (Fin (n + 1))) (before : Fin k → RankState α) (d : Buffers α)
    (selfCoord : Std.Usize) (peers : Fin (T.source.parts T.axis) → PeerSegment)
    (extra_count local_len : Std.Usize)
    (hex : extra_count.val = T.extra)
    (hloc : local_len.val = (T.source.layout (T.coords r)).localLen)
    (hpeers : ∀ p : Fin (T.source.parts T.axis),
      (peers p).send_len.val = sendSize T.source T.destination T.axis (T.coords r) p.val ∧
      (peers p).send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) p.val ∧
      ((peers p).coordinate = selfCoord ↔ p.val = T.coords r T.axis))
    (hsendFit : sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max)
    (hsrcFit : (T.source.layout (T.coords r)).localLen * T.extra ≤ Usize.max) :
    let skipCoord : Option Std.Usize := if T.inPlace then none else some selfCoord
    (∀ p : Fin (T.source.parts T.axis),
      if T.extra = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) p.val = 0 ∨
          (T.inPlace = false ∧ p.val = T.coords r T.axis) then
        peer_transfer_slice (peers p) true skipCoord none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers p) true skipCoord none extra_count = ok (.Ok (some sl)) ∧
          sl.spatial_len.val = sendSize T.source T.destination T.axis (T.coords r) p.val ∧
          sl.segment_start.val = sendDisp T.source T.destination T.axis (T.coords r) p.val * T.extra ∧
          sl.segment_end.val = sendDisp T.source T.destination T.axis (T.coords r) p.val * T.extra +
            sendSize T.source T.destination T.axis (T.coords r) p.val * T.extra) ∧
    (∀ (src_buf : List α) (buf : Fin (T.source.parts T.axis + 1) → List α),
      (T.source.layout (T.coords r)).localLen * T.extra ≤ src_buf.length →
      (∀ i < (T.source.layout (T.coords r)).localLen * T.extra,
        src_buf[i]? = some (T.sources before (T.coords r) i)) →
      (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
        (buf 0)[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
          some (d.send i.val)) →
      (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
        x < (buf 0).length → (buf 0)[x]? = some (d.send x)) →
      (∀ p : Fin (T.source.parts T.axis),
        sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ (buf p.castSucc).length) →
      (∀ p : Fin (T.source.parts T.axis),
        (peer_transfer_slice (peers p) true skipCoord none extra_count = ok (.Ok none) →
          buf p.succ = buf p.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers p) true skipCoord none extra_count = ok (.Ok (some sl)) →
          ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w (T.coords r) p ∧
            (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
              (buf p.succ)[x]? = (buf p.castSucc)[x]?) ∧
            ∀ (batch : Std.Usize), batch.val < T.extra →
              ∀ b, batch_block_bounds batch 0#usize local_len batch sl.segment_start sl.spatial_len =
                ok (.Ok b) →
              ∀ (src_s dst_s : Slice α),
                src_s.length = (T.source.layout (T.coords r)).localLen →
                dst_s.length = sl.spatial_len.val →
                (∀ i < src_s.length, src_s.val[i]? = src_buf[b.src_start.val + i]?) →
                (∀ i < dst_s.length, dst_s.val[i]? = (buf p.castSucc)[b.dst_start.val + i]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len false inp.start
                    inp.rs inp.stride inp.sc true 0#usize 1#usize
                    inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ i < sl.spatial_len.val, (buf p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
      (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
        (buf (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
          some ((T.pack before r d).send i.val)) ∧
      (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
        x < (buf 0).length →
        (buf (Fin.last (T.source.parts T.axis)))[x]? = some ((T.pack before r d).send x)) ∧
      (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
        (buf (Fin.last (T.source.parts T.axis)))[x]? = (buf 0)[x]?) ∧
      (T.pack before r d).source = d.source ∧
      (T.pack before r d).storage = d.storage ∧
      (T.pack before r d).active = d.active ∧
      (T.pack before r d).receive = d.receive) := by
  intro skipCoord
  have hskip_iff : ∀ p : Fin (T.source.parts T.axis),
      (skipCoord = some (peers p).coordinate) ↔ (T.inPlace = false ∧ p.val = T.coords r T.axis) := by
    intro p
    cases hip : T.inPlace
    · simp [skipCoord, hip, eq_comm (a := selfCoord), (hpeers p).2.2]
    · simp [skipCoord, hip]
  obtain ⟨h1, h2⟩ := pack_loop_refines (inst := inst) T.source T.destination T.axis w (T.coords r)
    peers skipCoord extra_count local_len (T.sources before)
    (fun p => ⟨(hpeers p).1, (hpeers p).2.1⟩) hloc (by rwa [hex]) (by rwa [hex])
  refine ⟨fun p => ?_, fun src_buf buf hslen hsval h0in h0out hblen hsteps => ?_⟩
  · have hp := h1 p
    by_cases hsk : T.extra = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) p.val = 0 ∨
        (T.inPlace = false ∧ p.val = T.coords r T.axis)
    · have hsk' : extra_count.val = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) p.val = 0 ∨
          skipCoord = some (peers p).coordinate := by
        simpa only [hex, hskip_iff p] using hsk
      rw [ite_eq_left hsk'] at hp
      rw [ite_eq_left hsk]; exact hp
    · have hsk' : ¬ (extra_count.val = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) p.val = 0 ∨
          skipCoord = some (peers p).coordinate) := by
        simpa only [hex, hskip_iff p] using hsk
      rw [ite_eq_right hsk'] at hp
      rw [ite_eq_right hsk]; simpa only [hex] using hp
  · have hsteps' : ∀ p : Fin (T.source.parts T.axis),
        (peer_transfer_slice (peers p) true skipCoord none extra_count = ok (.Ok none) →
          buf p.succ = buf p.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers p) true skipCoord none extra_count = ok (.Ok (some sl)) →
          ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w (T.coords r) p ∧
            (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
              (buf p.succ)[x]? = (buf p.castSucc)[x]?) ∧
            ∀ (batch : Std.Usize), batch.val < extra_count.val →
              ∀ b, batch_block_bounds batch 0#usize local_len batch sl.segment_start sl.spatial_len =
                ok (.Ok b) →
              ∀ (src_s dst_s : Slice α),
                src_s.length = (T.source.layout (T.coords r)).localLen →
                dst_s.length = sl.spatial_len.val →
                (∀ i < src_s.length, src_s.val[i]? = src_buf[b.src_start.val + i]?) →
                (∀ i < dst_s.length, dst_s.val[i]? = (buf p.castSucc)[b.dst_start.val + i]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len false inp.start
                    inp.rs inp.stride inp.sc true 0#usize 1#usize
                    inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ i < sl.spatial_len.val, (buf p.succ)[b.dst_start.val + i]? = dst'.val[i]?) := by
      simpa only [hex] using hsteps
    obtain ⟨hin, hout⟩ := h2 src_buf buf (by rwa [hex]) (by simpa [hex] using hsval)
      (by simpa [hex] using hblen) hsteps'
    refine ⟨fun i => ?_, fun x hx hxlen => ?_, fun x hx => hout x (by rwa [hex]), rfl, rfl, rfl, rfl⟩
    · have hi' : i.val < sendLen T.source T.destination T.axis (T.coords r) extra_count.val := by
        rw [hex]; exact i.isLt
      have hres := hin ⟨i.val, hi'⟩
      have hrew := wireSendEquiv_val_congr T.source T.destination T.axis w (T.coords r) hex
        ⟨i.val, hi'⟩ i rfl
      have hpeer_eq := sendPeer_symm_congr T.source T.destination T.axis (T.coords r) hex
        ⟨i.val, hi'⟩ i rfl
      have hsb_eq := sendBuffer_congr T.source T.destination T.axis (T.coords r)
        (T.sources before) hex ⟨i.val, hi'⟩ i rfl
      rw [hrew, hpeer_eq, hsb_eq] at hres
      dsimp only at hres
      dsimp only [Setting.pack]
      rw [dite_eq_left i.isLt]
      simp only [Fin.eta]
      split_ifs at hres ⊢ with h1 h2 h3
      · exact hres.trans (h0in i)
      · exact absurd ((hskip_iff _).mpr h1) h2
      · exact absurd ((hskip_iff _).mp h3) h1
      · exact hres
    · have hres := hout x (by rwa [hex])
      dsimp only [Setting.pack]
      rw [dite_eq_right (not_lt.mpr hx)]
      exact hres.trans (h0out x hx hxlen)

end SettingPack

/-! ## `TransposeExecution.selfCopy`, `selfPacked`, and `Setting.self` -/

section SelfAndPacked

variable {n M k : ℕ} {α : Type} {inst : core.marker.Copy α}

/-- **`TransposeExecution.selfCopy` (`copy_self_region_regions`).**
Direct specialization of `ExchangeBuffers.self_copy_value_final` covering BOTH `Serial`/multi-batch
`Region::blocks` and single-batch parallel `Exec::copy` slab-split. -/
theorem self_copy_final (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ)
    (extra_count src_local_len dst_local_len : Std.Usize)
    (self_ranges : Slice AxisRange) (src : (Fin M → ℕ) → ℕ → α)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : src_local_len.val = (PS.layout c).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen) :
    let selfReg := sendRegion PS PD t c (c t)
    0 < extra_count.val →
      ∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧ spU.val = selfReg.size ∧
        (0 < selfReg.size →
          ∀ (inp : SelfCopyInputs n), inp.Valid PS PD t c →
          (PS.layout c).localLen ≤ Usize.max → (PD.layout c).localLen ≤ Usize.max →
          (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice α),
            src_batch.val = first + dst_batch.val →
            src_batch.val * src_local_len.val + src_local_len.val ≤ Usize.max →
            dst_batch.val * dst_local_len.val + dst_local_len.val ≤ Usize.max →
            (PS.layout c).localLen ≤ src_block_s.length →
            (PD.layout c).localLen ≤ dst_block_s.length →
            (∀ i < (PS.layout c).localLen,
              src_block_s.val[i]? = some (src c (src_batch.val * (PS.layout c).localLen + i))) →
            ∃ b c1 c2 dst',
              batch_block_bounds src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len =
                ok (.Ok b) ∧
              copy_region inst inp.extent inp.outer_len false inp.sstart inp.srs inp.sstride inp.sc
                false inp.dstart inp.drs inp.dstride inp.dc src_block_s dst_block_s =
                ok (.Ok (), c1, c2, dst') ∧
              (∀ g ∈ selfReg.toSet,
                first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
                  dstSlot PD c src_batch.val g ∧
                dst'.val[(PD.layout c).off g]? = some (selfCopy PS src c src_batch.val g)) ∧
              (∀ x, (∀ g ∈ selfReg.toSet,
                  first * (PD.layout c).localLen + b.dst_start.val + x ≠
                    dstSlot PD c src_batch.val g) →
                dst'.val[x]? = dst_block_s.val[x]?)) ∧
          (extra_count.val = 1 →
            ∀ (src_block_s dst_block_s : Slice α),
              (PS.layout c).localLen ≤ src_block_s.length →
              (PD.layout c).localLen ≤ dst_block_s.length →
              (∀ i < (PS.layout c).localLen, src_block_s.val[i]? = some (src c i)) →
              ∃ b, batch_block_bounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
                  ok (.Ok b) ∧
                ∃ splitOpt, select_slab_split inp.extent inp.dstride inp.dstart = ok (.Ok splitOpt) ∧
                  ∀ split, splitOpt = some split →
                    split.dst_start.val + split.dst_len.val ≤ (PD.layout c).localLen ∧
                    ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                      (∀ (first count base : Std.Usize) (part : Slice α),
                        0 < count.val → first.val + count.val ≤ selfReg.ext ax →
                        base.val = split.dst_start.val + first.val * split.slab.val →
                        part.length = count.val * split.slab.val →
                        ∃ ssum sext dsum dext c1 c2 part',
                          slab_walk inp.extent inp.sstride inp.sstart inp.outer_len inp.run_len
                            inp.srs inp.smax split.axis first count 0#usize = ok (.Ok ssum, sext) ∧
                          slab_walk inp.extent inp.dstride inp.dstart inp.outer_len inp.run_len
                            inp.drs inp.dmax split.axis first count base = ok (.Ok dsum, dext) ∧
                          copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                            inp.sstride inp.sc false dsum.start dsum.run_stride inp.dstride inp.dc
                            src_block_s part = ok (.Ok (), c1, c2, part') ∧
                          part'.length = part.length) ∧
                      ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List α),
                        CoversSlabs (selfReg.ext ax) slabs →
                        (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                          dstFinal[x]? = dst_block_s.val[x]?) →
                        (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                          first.val = s.1 → count.val = s.2 →
                          base.val = split.dst_start.val + s.1 * split.slab.val →
                          part.length = s.2 * split.slab.val →
                          (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                          ∀ ssum sext dsum dext c1 c2 part',
                            slab_walk inp.extent inp.sstride inp.sstart inp.outer_len inp.run_len
                              inp.srs inp.smax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                            slab_walk inp.extent inp.dstride inp.dstart inp.outer_len inp.run_len
                              inp.drs inp.dmax split.axis first count base = ok (.Ok dsum, dext) →
                            copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                              inp.sstride inp.sc false dsum.start dsum.run_stride inp.dstride inp.dc
                              src_block_s part = ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                        (∀ g ∈ selfReg.toSet,
                          dstFinal[dstSlot PD c 0 g]? = some (selfCopy PS src c 0 g)) ∧
                        (∀ x, (∀ g ∈ selfReg.toSet, x ≠ dstSlot PD c 0 g) →
                          dstFinal[x]? = dst_block_s.val[x]?))) := by
  intro selfReg hex
  obtain ⟨spU, hspRun, hspVal, hbody⟩ := self_copy_value_final (inst := inst) PS PD t c extra_count
    src_local_len dst_local_len self_ranges src hstarts hends hszFit hsrcLoc hdstLoc hex
  refine ⟨spU, hspRun, hspVal, fun hpos inp hinp hmaxS hmaxD => ?_⟩
  obtain ⟨he, hsS, hsD, hstS, hstD, hrsS, hrsD, hol, hrl, hmoS, hmoD, hcS, hcD, hzS, hzD⟩ := hinp
  obtain ⟨hbl, hsl⟩ := hbody hpos inp.extent inp.sstride inp.dstride inp.sc inp.dc
    inp.outer_len inp.run_len inp.sstart inp.srs inp.smax inp.dstart inp.drs inp.dmax hmaxS hmaxD
    he hsS hsD hstS hstD hrsS hrsD hol hrl hmoS hmoD hcS hcD hzS hzD
  refine ⟨fun first sb db sbs dbs hb hsf hdf hslen hdlen hsval => ?_, hsl⟩
  obtain ⟨b, c1, c2, dst', hbb, -, hcopy, hw, hp⟩ :=
    hbl first sb db sbs dbs hb hsf hdf hslen hdlen hsval
  exact ⟨b, c1, c2, dst', hbb, hcopy, hw, hp⟩

/-- Shared helper for the in-place self peer in `unpack_in_place`: `peer_transfer_slice` selects
`use_send_source = true` and `send_displacement`, and both `Region::blocks` and single-batch
`Exec::copy` slab-split read `send_buf` at `wireSendEquiv` of the self peer slot and write
`dstSlot PD c e g` verbatim. -/
theorem packed_self_peer_refines (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hct : c t < PS.parts t)
    (peer : PeerSegment) (extra_count local_len : Std.Usize) (sendModel : ℕ → α)
    (send_buf : List α)
    (hsl : peer.send_len.val = sendSize PS PD t c (c t))
    (hsd : peer.send_displacement.val = sendDisp PS PD t c (c t))
    (hrl : peer.receive_len.val = recvSize PS PD t c (c t))
    (hloc : local_len.val = (PD.layout c).localLen)
    (hsendVal : ∀ i : Fin (sendLen PS PD t c extra_count.val),
      send_buf[(wireSendEquiv PS PD t w c extra_count.val i).val]? = some (sendModel i.val)) :
    let selfReg := sendRegion PS PD t c (c t)
    let skipped := extra_count.val = 0 ∨ sendSize PS PD t c (c t) = 0
    if skipped then
      peer_transfer_slice peer false none (some peer.coordinate) extra_count = ok (.Ok none)
    else if sendDisp PS PD t c (c t) * extra_count.val +
        sendSize PS PD t c (c t) * extra_count.val ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer false none (some peer.coordinate) extra_count =
          ok (.Ok (some sl)) ∧
        sl.use_send_source = true ∧
        sl.spatial_len.val = sendSize PS PD t c (c t) ∧
        sl.segment_start.val = sendDisp PS PD t c (c t) * extra_count.val ∧
        sl.segment_end.val = sendDisp PS PD t c (c t) * extra_count.val +
          sendSize PS PD t c (c t) * extra_count.val ∧
        (0 < sendSize PS PD t c (c t) →
          ∀ (inp : UnpackPeerInputs n), inp.Valid PS PD t w c ⟨c t, hct⟩ →
            (PD.layout c).localLen ≤ Usize.max →
            (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice α),
              src_batch.val = first + dst_batch.val →
              ∀ (hbe : src_batch.val < extra_count.val),
              dst_batch.val * local_len.val + local_len.val ≤ Usize.max →
              sendSize PS PD t c (c t) ≤ src_block_s.length →
              (PD.layout c).localLen ≤ dst_block_s.length →
              (∀ s < sendSize PS PD t c (c t),
                src_block_s.val[s]? = send_buf[sl.segment_start.val + src_batch.val * sl.spatial_len.val + s]?) →
              ∃ b c1 c2 dst',
                batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len =
                  ok (.Ok b) ∧
                copy_region inst inp.extent inp.outer_len true inp.start inp.rs inp.stride inp.sc
                  false inp.start inp.rs inp.stride inp.dc src_block_s dst_block_s =
                  ok (.Ok (), c1, c2, dst') ∧
                (∀ g (hg : g ∈ selfReg.toSet),
                  let i := PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t c)
                    ⟨⟨c t, hct⟩, ⟨src_batch.val, hbe⟩, ⟨selfReg.payload g, Region.payload_lt _ g hg⟩⟩
                  first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
                    dstSlot PD c src_batch.val g ∧
                  dst'.val[(PD.layout c).off g]? = some (sendModel i.val)) ∧
                (∀ x, (∀ g ∈ selfReg.toSet,
                    first * (PD.layout c).localLen + b.dst_start.val + x ≠
                      dstSlot PD c src_batch.val g) →
                  dst'.val[x]? = dst_block_s.val[x]?)) ∧
            (∀ (hex1 : extra_count.val = 1),
              ∀ (src_block_s dst_block_s : Slice α),
                sendSize PS PD t c (c t) ≤ src_block_s.length →
                (PD.layout c).localLen ≤ dst_block_s.length →
                (∀ s < sendSize PS PD t c (c t),
                  src_block_s.val[s]? = send_buf[sl.segment_start.val + s]?) →
                ∃ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize local_len =
                    ok (.Ok b) ∧
                  ∃ splitOpt, select_slab_split inp.extent inp.stride inp.start = ok (.Ok splitOpt) ∧
                    ∀ split, splitOpt = some split →
                      split.dst_start.val + split.dst_len.val ≤ (PD.layout c).localLen ∧
                      ∃ pmax pstride, packed_walk_strides inp.extent inp.pstride_buf =
                          ok (.Ok pmax, pstride) ∧
                        ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                          (∀ (first count base : Std.Usize) (part : Slice α),
                            0 < count.val →
                            first.val + count.val ≤ (permuteRegion w selfReg).ext ax →
                            base.val = split.dst_start.val + first.val * split.slab.val →
                            part.length = count.val * split.slab.val →
                            ∃ ssum sext dsum dext c1 c2 part',
                              slab_walk inp.extent pstride 0#usize inp.outer_len inp.run_len 1#usize
                                pmax split.axis first count 0#usize = ok (.Ok ssum, sext) ∧
                              slab_walk inp.extent inp.stride inp.start inp.outer_len inp.run_len
                                inp.rs inp.max_off split.axis first count base = ok (.Ok dsum, dext) ∧
                              copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                pstride inp.sc false dsum.start dsum.run_stride inp.stride inp.dc
                                src_block_s part = ok (.Ok (), c1, c2, part') ∧
                              part'.length = part.length) ∧
                          ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List α),
                            CoversSlabs ((permuteRegion w selfReg).ext ax) slabs →
                            (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                              dstFinal[x]? = dst_block_s.val[x]?) →
                            (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                              first.val = s.1 → count.val = s.2 →
                              base.val = split.dst_start.val + s.1 * split.slab.val →
                              part.length = s.2 * split.slab.val →
                              (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                              ∀ ssum sext dsum dext c1 c2 part',
                                slab_walk inp.extent pstride 0#usize inp.outer_len inp.run_len 1#usize
                                  pmax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                                slab_walk inp.extent inp.stride inp.start inp.outer_len inp.run_len
                                  inp.rs inp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                  pstride inp.sc false dsum.start dsum.run_stride inp.stride inp.dc
                                  src_block_s part = ok (.Ok (), c1, c2, part') →
                                ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                            (∀ g (hg : g ∈ selfReg.toSet),
                              let i := PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t c)
                                ⟨⟨c t, hct⟩, ⟨0, by omega⟩, ⟨selfReg.payload g, Region.payload_lt _ g hg⟩⟩
                              dstFinal[dstSlot PD c 0 g]? = some (sendModel i.val)) ∧
                            (∀ x, (∀ g ∈ selfReg.toSet, x ≠ dstSlot PD c 0 g) →
                              dstFinal[x]? = dst_block_s.val[x]?)))
    else
      peer_transfer_slice peer false none (some peer.coordinate) extra_count =
        ok (.Err .CountOverflow) := by
  intro selfReg skipped
  have hsr : sendRegion PS PD t c (c t) = recvRegion PS PD t c (c t) := by
    have h := sendRegion_of_recv PS PD t c (c t)
    rwa [Function.update_eq_self] at h
  have hsz_eq : recvSize PS PD t c (c t) = sendSize PS PD t c (c t) := by
    unfold recvSize sendSize; rw [hsr]
  have hseg := send_seg_start_final PS PD t c (c t) peer false none (some peer.coordinate)
    extra_count 0#usize local_len hsl hsd (fun _ => by rw [hrl, hsz_eq]) (fun _ => rfl)
  dsimp only at hseg
  by_cases hsk : skipped
  · have hsk' : extra_count.val = 0 ∨ sendSize PS PD t c (c t) = 0 ∨ none = some peer.coordinate :=
      by rcases hsk with h | h; exact Or.inl h; exact Or.inr (Or.inl h)
    rw [ite_eq_left hsk]
    rw [ite_eq_left hsk'] at hseg
    exact hseg
  · rw [ite_eq_right hsk]
    have hsk' : ¬ (extra_count.val = 0 ∨ sendSize PS PD t c (c t) = 0 ∨ none = some peer.coordinate) := by
      intro h; rcases h with h | h | h
      · exact hsk (Or.inl h)
      · exact hsk (Or.inr h)
      · cases h
    by_cases hbound : sendDisp PS PD t c (c t) * extra_count.val +
        sendSize PS PD t c (c t) * extra_count.val ≤ Usize.max
    · rw [ite_eq_left hbound]
      rw [ite_eq_right hsk', ite_eq_left hbound] at hseg
      obtain ⟨sl, hrun, huse, hsl', hst', hend', -⟩ := hseg
      refine ⟨sl, hrun, huse, hsl', hst', hend', fun hpos inp hinp hmax => ?_⟩
      obtain ⟨he, hs, hpsb, hst, hrs, hol, hrl', hmo, hcS, hcD, hzS, hzD⟩ := hinp
      obtain ⟨hblocks, hslab⟩ := dst_slot_final (inst := inst) PS PD t w c (c t)
        (by rw [hsz_eq]; exact hpos) hmax inp.extent inp.stride inp.pstride_buf inp.sc inp.dc
        inp.outer_len inp.run_len inp.start inp.rs inp.max_off
        he hs hpsb hst hrs hol hrl' hmo hcS hcD hzS hzD
      have hpay_idx : ∀ (e : Fin extra_count.val) (g : Fin (n + 1) → ℕ) (hg : g ∈ selfReg.toSet),
          let i := PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t c)
            ⟨⟨c t, hct⟩, e, ⟨selfReg.payload g, Region.payload_lt _ g hg⟩⟩
          sendDisp PS PD t c (c t) * extra_count.val + e.val * sendSize PS PD t c (c t) +
            (permuteRegion w selfReg).payload (g ∘ w) =
            (wireSendEquiv PS PD t w c extra_count.val i).val := fun e g hg => by
        dsimp only
        rw [wireSendEquiv_peerEquiv]
        dsimp only [sendSegStart]
        congr 1
        exact (wireSlot_payload w selfReg hg).symm
      constructor
      · intro first src_batch dst_batch src_block_s dst_block_s hbatch hbe hdstFit hsrcLen hdstLen hsrcVal
        have hseg_fit : sl.segment_start.val + src_batch.val * sl.spatial_len.val +
            sl.spatial_len.val ≤ Usize.max := by
          rw [hst', hsl']
          have hmul : (src_batch.val + 1) * sendSize PS PD t c (c t) ≤
              extra_count.val * sendSize PS PD t c (c t) :=
            Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hbe)
          rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
          omega
        obtain ⟨b, c1, c2, dst', hbb, hcopy, hw, hp⟩ :=
          hblocks first src_batch sl.segment_start sl.spatial_len dst_batch local_len
            src_block_s dst_block_s hbatch hseg_fit hdstFit hloc (by rw [hsz_eq]; exact hsrcLen) hdstLen
        refine ⟨b, c1, c2, dst', hbb, hcopy, fun g hg => ?_, fun x hx => hp x (by simpa [← hsr] using hx)⟩
        obtain ⟨hslot, hval⟩ := hw g (by rwa [← hsr])
        rw [← hsr] at hval
        have hpay_lt : (permuteRegion w selfReg).payload (g ∘ w) < sendSize PS PD t c (c t) := by
          unfold sendSize; rw [← permuteRegion_size w]
          exact Region.payload_lt _ _ (mem_permuteRegion_toSet w hg)
        refine ⟨hslot, ?_⟩
        rw [hval, hsrcVal _ hpay_lt, hst', hsl', hpay_idx ⟨src_batch.val, hbe⟩ g hg]
        exact hsendVal _
      · intro hex1 src_block_s dst_block_s hsrcLen hdstLen hsrcVal
        have hseg_fit : sl.segment_start.val + sl.spatial_len.val ≤ Usize.max := by
          rw [hst', hsl', hex1, Nat.mul_one]
          rw [hex1, Nat.mul_one, Nat.mul_one] at hbound
          exact hbound
        obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ :=
          hslab sl.segment_start sl.spatial_len local_len src_block_s dst_block_s
            hseg_fit hloc (by rw [hsz_eq]; exact hsrcLen) hdstLen
        refine ⟨b, hbb, splitOpt, hsel, fun split hsome => ?_⟩
        obtain ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, hreas⟩ := hrest split hsome
        rw [← hsr] at hcalls hreas
        refine ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, fun slabs dstFinal hcov hout hin => ?_⟩
        obtain ⟨hw, hp⟩ := hreas slabs dstFinal hcov hout hin
        refine ⟨fun g hg => ?_, hp⟩
        have hpay_lt : (permuteRegion w selfReg).payload (g ∘ w) < sendSize PS PD t c (c t) := by
          unfold sendSize; rw [← permuteRegion_size w]
          exact Region.payload_lt _ _ (mem_permuteRegion_toSet w hg)
        rw [hw g hg, hsrcVal _ hpay_lt, hst']
        have hidx0 := hpay_idx ⟨0, by omega⟩ g hg
        simp only [Nat.zero_mul, Nat.add_zero] at hidx0
        rw [hidx0]
        exact hsendVal _
    · rw [ite_eq_right hbound]
      rw [ite_eq_right hsk', ite_eq_right hbound] at hseg
      exact hseg

/-- **`TransposeExecution.selfPacked` (`TransposePlanCore::unpack_in_place`).**
On the in-place self peer, `peer_transfer_slice` returns `sl.use_send_source = true` and
`sl.segment_start = sendDisp * extra`, and BOTH `Region::blocks` (`Serial`/multi-batch `Exec`)
and single-batch parallel `Exec::copy` slab-split read `send_buf` (holding `sendBuffer` under
`wireSendEquiv`) and write `selfPacked PS PD t extra src c hct e g` verbatim at `dstSlot PD c e g`. -/
theorem self_packed_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (hct : c t < PS.parts t)
    (peer : PeerSegment) (extra_count local_len : Std.Usize) (src : (Fin M → ℕ) → ℕ → α)
    (send_buf : List α)
    (hsl : peer.send_len.val = sendSize PS PD t c (c t))
    (hsd : peer.send_displacement.val = sendDisp PS PD t c (c t))
    (hrl : peer.receive_len.val = recvSize PS PD t c (c t))
    (hloc : local_len.val = (PD.layout c).localLen)
    (hsendVal : ∀ i : Fin (sendLen PS PD t c extra_count.val),
      send_buf[(wireSendEquiv PS PD t w c extra_count.val i).val]? =
        some (sendBuffer PS PD t c extra_count.val src i)) :
    let selfReg := sendRegion PS PD t c (c t)
    let skipped := extra_count.val = 0 ∨ sendSize PS PD t c (c t) = 0
    if skipped then
      peer_transfer_slice peer false none (some peer.coordinate) extra_count = ok (.Ok none)
    else if sendDisp PS PD t c (c t) * extra_count.val +
        sendSize PS PD t c (c t) * extra_count.val ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer false none (some peer.coordinate) extra_count =
          ok (.Ok (some sl)) ∧
        sl.use_send_source = true ∧
        sl.spatial_len.val = sendSize PS PD t c (c t) ∧
        sl.segment_start.val = sendDisp PS PD t c (c t) * extra_count.val ∧
        sl.segment_end.val = sendDisp PS PD t c (c t) * extra_count.val +
          sendSize PS PD t c (c t) * extra_count.val ∧
        (0 < sendSize PS PD t c (c t) →
          ∀ (inp : UnpackPeerInputs n), inp.Valid PS PD t w c ⟨c t, hct⟩ →
            (PD.layout c).localLen ≤ Usize.max →
            (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice α),
              src_batch.val = first + dst_batch.val →
              src_batch.val < extra_count.val →
              dst_batch.val * local_len.val + local_len.val ≤ Usize.max →
              sendSize PS PD t c (c t) ≤ src_block_s.length →
              (PD.layout c).localLen ≤ dst_block_s.length →
              (∀ s < sendSize PS PD t c (c t),
                src_block_s.val[s]? = send_buf[sl.segment_start.val + src_batch.val * sl.spatial_len.val + s]?) →
              ∃ b c1 c2 dst',
                batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len =
                  ok (.Ok b) ∧
                copy_region inst inp.extent inp.outer_len true inp.start inp.rs inp.stride inp.sc
                  false inp.start inp.rs inp.stride inp.dc src_block_s dst_block_s =
                  ok (.Ok (), c1, c2, dst') ∧
                (∀ g ∈ selfReg.toSet,
                  first * (PD.layout c).localLen + b.dst_start.val + (PD.layout c).off g =
                    dstSlot PD c src_batch.val g ∧
                  dst'.val[(PD.layout c).off g]? =
                    some (selfPacked PS PD t extra_count.val src c hct src_batch.val g)) ∧
                (∀ x, (∀ g ∈ selfReg.toSet,
                    first * (PD.layout c).localLen + b.dst_start.val + x ≠
                      dstSlot PD c src_batch.val g) →
                  dst'.val[x]? = dst_block_s.val[x]?)) ∧
            (extra_count.val = 1 →
              ∀ (src_block_s dst_block_s : Slice α),
                sendSize PS PD t c (c t) ≤ src_block_s.length →
                (PD.layout c).localLen ≤ dst_block_s.length →
                (∀ s < sendSize PS PD t c (c t),
                  src_block_s.val[s]? = send_buf[sl.segment_start.val + s]?) →
                ∃ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize local_len =
                    ok (.Ok b) ∧
                  ∃ splitOpt, select_slab_split inp.extent inp.stride inp.start = ok (.Ok splitOpt) ∧
                    ∀ split, splitOpt = some split →
                      split.dst_start.val + split.dst_len.val ≤ (PD.layout c).localLen ∧
                      ∃ pmax pstride, packed_walk_strides inp.extent inp.pstride_buf =
                          ok (.Ok pmax, pstride) ∧
                        ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                          (∀ (first count base : Std.Usize) (part : Slice α),
                            0 < count.val →
                            first.val + count.val ≤ (permuteRegion w selfReg).ext ax →
                            base.val = split.dst_start.val + first.val * split.slab.val →
                            part.length = count.val * split.slab.val →
                            ∃ ssum sext dsum dext c1 c2 part',
                              slab_walk inp.extent pstride 0#usize inp.outer_len inp.run_len 1#usize
                                pmax split.axis first count 0#usize = ok (.Ok ssum, sext) ∧
                              slab_walk inp.extent inp.stride inp.start inp.outer_len inp.run_len
                                inp.rs inp.max_off split.axis first count base = ok (.Ok dsum, dext) ∧
                              copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                pstride inp.sc false dsum.start dsum.run_stride inp.stride inp.dc
                                src_block_s part = ok (.Ok (), c1, c2, part') ∧
                              part'.length = part.length) ∧
                          ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List α),
                            CoversSlabs ((permuteRegion w selfReg).ext ax) slabs →
                            (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                              dstFinal[x]? = dst_block_s.val[x]?) →
                            (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                              first.val = s.1 → count.val = s.2 →
                              base.val = split.dst_start.val + s.1 * split.slab.val →
                              part.length = s.2 * split.slab.val →
                              (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                              ∀ ssum sext dsum dext c1 c2 part',
                                slab_walk inp.extent pstride 0#usize inp.outer_len inp.run_len 1#usize
                                  pmax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                                slab_walk inp.extent inp.stride inp.start inp.outer_len inp.run_len
                                  inp.rs inp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                  pstride inp.sc false dsum.start dsum.run_stride inp.stride inp.dc
                                  src_block_s part = ok (.Ok (), c1, c2, part') →
                                ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                            (∀ g ∈ selfReg.toSet,
                              dstFinal[dstSlot PD c 0 g]? =
                                some (selfPacked PS PD t extra_count.val src c hct 0 g)) ∧
                            (∀ x, (∀ g ∈ selfReg.toSet, x ≠ dstSlot PD c 0 g) →
                              dstFinal[x]? = dst_block_s.val[x]?)))
    else
      peer_transfer_slice peer false none (some peer.coordinate) extra_count =
        ok (.Err .CountOverflow) := by
  intro selfReg skipped
  let sendModel : ℕ → α := fun x =>
    if hx : x < sendLen PS PD t c extra_count.val then
      sendBuffer PS PD t c extra_count.val src ⟨x, hx⟩
    else src c 0
  have hp := packed_self_peer_refines (inst := inst) PS PD t w c hct peer extra_count local_len
    sendModel send_buf hsl hsd hrl hloc (fun i => by simp [sendModel, i.isLt, hsendVal i])
  dsimp only at hp
  by_cases hsk : skipped
  · rw [ite_eq_left hsk] at hp ⊢; exact hp
  · rw [ite_eq_right hsk] at hp ⊢
    by_cases hbound : sendDisp PS PD t c (c t) * extra_count.val +
        sendSize PS PD t c (c t) * extra_count.val ≤ Usize.max
    · rw [ite_eq_left hbound] at hp ⊢
      obtain ⟨sl, hrun, huse, hsl', hst', hend', hbody⟩ := hp
      refine ⟨sl, hrun, huse, hsl', hst', hend', fun hpos inp hinp hmax => ?_⟩
      obtain ⟨hbl, hsl⟩ := hbody hpos inp hinp hmax
      constructor
      · intro first sb db sbs dbs hb hbe hdf hslen hdlen hsval
        obtain ⟨b, c1, c2, dst', hbb, hcopy, hw, hpr⟩ :=
          hbl first sb db sbs dbs hb hbe hdf hslen hdlen hsval
        refine ⟨b, c1, c2, dst', hbb, hcopy, fun g hg => ?_, hpr⟩
        obtain ⟨hslot, hval⟩ := hw g hg
        refine ⟨hslot, ?_⟩
        rw [hval]
        dsimp only [sendModel, selfPacked]
        split_ifs with h1 h2
        · rfl
        · exact absurd ⟨hbe, hg⟩ h2
        · exact absurd (Fin.isLt _) h1
        · exact absurd (Fin.isLt _) h1
      · intro hex1 sbs dbs hslen hdlen hsval
        obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ := hsl hex1 sbs dbs hslen hdlen hsval
        refine ⟨b, hbb, splitOpt, hsel, fun split hsome => ?_⟩
        obtain ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, hreas⟩ := hrest split hsome
        refine ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, fun slabs dstFinal hcov hout hin => ?_⟩
        obtain ⟨hw, hpr⟩ := hreas slabs dstFinal hcov hout hin
        refine ⟨fun g hg => ?_, hpr⟩
        rw [hw g hg]
        have h0 : 0 < extra_count.val := by omega
        dsimp only [sendModel, selfPacked]
        split_ifs with h1 h2
        · rfl
        · exact absurd ⟨h0, hg⟩ h2
        · exact absurd (Fin.isLt _) h1
        · exact absurd (Fin.isLt _) h1
    · rw [ite_eq_right hbound] at hp ⊢; exact hp

/-- **`TransposeExecution.Setting.self` out-of-place (`TransposePlanCore::unpack_views`).**
When `T.inPlace = false`, `copy_self_region_regions` (`region_spatial_len`, `batch_block_bounds`,
`copy_region`, and for single-batch `Exec::copy`, `select_slab_split` + `slab_walk`) writes
`T.self r d e g` verbatim at `dstSlot T.destination (T.coords r) e g` and preserves all other slots. -/
theorem setting_self_views_final (T : Setting (n + 1) M k) (r : Fin k) (d : Buffers α)
    (hinPlace : T.inPlace = false)
    (extra_count src_local_len dst_local_len : Std.Usize) (self_ranges : Slice AxisRange)
    (hex : extra_count.val = T.extra)
    (hstarts : starts self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).hi)
    (hszFit : (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size ≤ Usize.max)
    (hsrcLoc : src_local_len.val = (T.source.layout (T.coords r)).localLen)
    (hdstLoc : dst_local_len.val = (T.destination.layout (T.coords r)).localLen) :
    let selfReg := sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)
    0 < T.extra →
      ∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧ spU.val = selfReg.size ∧
        (0 < selfReg.size →
          ∀ (inp : SelfCopyInputs n), inp.Valid T.source T.destination T.axis (T.coords r) →
          (T.source.layout (T.coords r)).localLen ≤ Usize.max →
          (T.destination.layout (T.coords r)).localLen ≤ Usize.max →
          (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice α),
            src_batch.val = first + dst_batch.val →
            src_batch.val * src_local_len.val + src_local_len.val ≤ Usize.max →
            dst_batch.val * dst_local_len.val + dst_local_len.val ≤ Usize.max →
            (T.source.layout (T.coords r)).localLen ≤ src_block_s.length →
            (T.destination.layout (T.coords r)).localLen ≤ dst_block_s.length →
            (∀ i < (T.source.layout (T.coords r)).localLen,
              src_block_s.val[i]? =
                some (d.source (src_batch.val * (T.source.layout (T.coords r)).localLen + i))) →
            ∃ b c1 c2 dst',
              batch_block_bounds src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len =
                ok (.Ok b) ∧
              copy_region inst inp.extent inp.outer_len false inp.sstart inp.srs inp.sstride inp.sc
                false inp.dstart inp.drs inp.dstride inp.dc src_block_s dst_block_s =
                ok (.Ok (), c1, c2, dst') ∧
              (∀ g ∈ selfReg.toSet,
                first * (T.destination.layout (T.coords r)).localLen + b.dst_start.val +
                  (T.destination.layout (T.coords r)).off g =
                  dstSlot T.destination (T.coords r) src_batch.val g ∧
                dst'.val[(T.destination.layout (T.coords r)).off g]? =
                  some (T.self r d src_batch.val g)) ∧
              (∀ x, (∀ g ∈ selfReg.toSet,
                  first * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + x ≠
                    dstSlot T.destination (T.coords r) src_batch.val g) →
                dst'.val[x]? = dst_block_s.val[x]?)) ∧
          (T.extra = 1 →
            ∀ (src_block_s dst_block_s : Slice α),
              (T.source.layout (T.coords r)).localLen ≤ src_block_s.length →
              (T.destination.layout (T.coords r)).localLen ≤ dst_block_s.length →
              (∀ i < (T.source.layout (T.coords r)).localLen, src_block_s.val[i]? = some (d.source i)) →
              ∃ b, batch_block_bounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
                  ok (.Ok b) ∧
                ∃ splitOpt, select_slab_split inp.extent inp.dstride inp.dstart = ok (.Ok splitOpt) ∧
                  ∀ split, splitOpt = some split →
                    split.dst_start.val + split.dst_len.val ≤ (T.destination.layout (T.coords r)).localLen ∧
                    ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                      (∀ (first count base : Std.Usize) (part : Slice α),
                        0 < count.val → first.val + count.val ≤ selfReg.ext ax →
                        base.val = split.dst_start.val + first.val * split.slab.val →
                        part.length = count.val * split.slab.val →
                        ∃ ssum sext dsum dext c1 c2 part',
                          slab_walk inp.extent inp.sstride inp.sstart inp.outer_len inp.run_len
                            inp.srs inp.smax split.axis first count 0#usize = ok (.Ok ssum, sext) ∧
                          slab_walk inp.extent inp.dstride inp.dstart inp.outer_len inp.run_len
                            inp.drs inp.dmax split.axis first count base = ok (.Ok dsum, dext) ∧
                          copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                            inp.sstride inp.sc false dsum.start dsum.run_stride inp.dstride inp.dc
                            src_block_s part = ok (.Ok (), c1, c2, part') ∧
                          part'.length = part.length) ∧
                      ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List α),
                        CoversSlabs (selfReg.ext ax) slabs →
                        (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                          dstFinal[x]? = dst_block_s.val[x]?) →
                        (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                          first.val = s.1 → count.val = s.2 →
                          base.val = split.dst_start.val + s.1 * split.slab.val →
                          part.length = s.2 * split.slab.val →
                          (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                          ∀ ssum sext dsum dext c1 c2 part',
                            slab_walk inp.extent inp.sstride inp.sstart inp.outer_len inp.run_len
                              inp.srs inp.smax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                            slab_walk inp.extent inp.dstride inp.dstart inp.outer_len inp.run_len
                              inp.drs inp.dmax split.axis first count base = ok (.Ok dsum, dext) →
                            copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                              inp.sstride inp.sc false dsum.start dsum.run_stride inp.dstride inp.dc
                              src_block_s part = ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                        (∀ g ∈ selfReg.toSet,
                          dstFinal[dstSlot T.destination (T.coords r) 0 g]? = some (T.self r d 0 g)) ∧
                        (∀ x, (∀ g ∈ selfReg.toSet, x ≠ dstSlot T.destination (T.coords r) 0 g) →
                          dstFinal[x]? = dst_block_s.val[x]?))) := by
  intro selfReg hexT
  have hself_eq : ∀ e g, T.self r d e g = selfCopy T.source (fun _ => d.source) (T.coords r) e g :=
    fun e g => by simp [Setting.self, hinPlace, selfCopy, selfCopyValue]
  obtain ⟨spU, hspRun, hspVal, hbody⟩ := self_copy_final (inst := inst) T.source T.destination
    T.axis (T.coords r) extra_count src_local_len dst_local_len self_ranges (fun _ => d.source)
    hstarts hends hszFit hsrcLoc hdstLoc (by rwa [hex])
  refine ⟨spU, hspRun, hspVal, ?_⟩
  simpa only [hex, hself_eq] using hbody

/-- **`TransposeExecution.Setting.self` in-place (`TransposePlanCore::unpack_in_place`).**
When `T.inPlace = true`, `transfer_region_regions` with `packed_self = some (selfCoord, send)` gets
`sl.use_send_source = true` from `peer_transfer_slice` on the self peer, and BOTH `Region::blocks`
and single-batch `Exec::copy` slab-split read `send_buf` (representing `d.send` under
`wireSendEquiv`) and write `T.self r d e g` verbatim at `dstSlot T.destination (T.coords r) e g`. -/
theorem setting_self_in_place_final (T : Setting (n + 1) M k) (r : Fin k) (d : Buffers α)
    (hinPlace : T.inPlace = true) (w : Equiv.Perm (Fin (n + 1)))
    (peer : PeerSegment) (extra_count local_len : Std.Usize) (send_buf : List α)
    (hex : extra_count.val = T.extra)
    (hsl : peer.send_len.val = sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis))
    (hsd : peer.send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) (T.coords r T.axis))
    (hrl : peer.receive_len.val = recvSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis))
    (hloc : local_len.val = (T.destination.layout (T.coords r)).localLen)
    (hsendVal : ∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
      send_buf[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        some (d.send i.val)) :
    let selfReg := sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)
    let skipped := T.extra = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) = 0
    if skipped then
      peer_transfer_slice peer false none (some peer.coordinate) extra_count = ok (.Ok none)
    else if sendDisp T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * T.extra +
        sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * T.extra ≤ Usize.max then
      ∃ sl, peer_transfer_slice peer false none (some peer.coordinate) extra_count =
          ok (.Ok (some sl)) ∧
        sl.use_send_source = true ∧
        sl.spatial_len.val = sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) ∧
        sl.segment_start.val = sendDisp T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * T.extra ∧
        sl.segment_end.val = sendDisp T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * T.extra +
          sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * T.extra ∧
        (0 < sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) →
          ∀ (inp : UnpackPeerInputs n),
            inp.Valid T.source T.destination T.axis w (T.coords r) ⟨T.coords r T.axis, T.onGrid r⟩ →
            (T.destination.layout (T.coords r)).localLen ≤ Usize.max →
            (∀ (first : ℕ) (src_batch dst_batch : Std.Usize) (src_block_s dst_block_s : Slice α),
              src_batch.val = first + dst_batch.val →
              src_batch.val < T.extra →
              dst_batch.val * local_len.val + local_len.val ≤ Usize.max →
              sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) ≤ src_block_s.length →
              (T.destination.layout (T.coords r)).localLen ≤ dst_block_s.length →
              (∀ s < sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis),
                src_block_s.val[s]? = send_buf[sl.segment_start.val + src_batch.val * sl.spatial_len.val + s]?) →
              ∃ b c1 c2 dst',
                batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len =
                  ok (.Ok b) ∧
                copy_region inst inp.extent inp.outer_len true inp.start inp.rs inp.stride inp.sc
                  false inp.start inp.rs inp.stride inp.dc src_block_s dst_block_s =
                  ok (.Ok (), c1, c2, dst') ∧
                (∀ g ∈ selfReg.toSet,
                  first * (T.destination.layout (T.coords r)).localLen + b.dst_start.val +
                    (T.destination.layout (T.coords r)).off g =
                    dstSlot T.destination (T.coords r) src_batch.val g ∧
                  dst'.val[(T.destination.layout (T.coords r)).off g]? =
                    some (T.self r d src_batch.val g)) ∧
                (∀ x, (∀ g ∈ selfReg.toSet,
                    first * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + x ≠
                      dstSlot T.destination (T.coords r) src_batch.val g) →
                  dst'.val[x]? = dst_block_s.val[x]?)) ∧
            (T.extra = 1 →
              ∀ (src_block_s dst_block_s : Slice α),
                sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) ≤ src_block_s.length →
                (T.destination.layout (T.coords r)).localLen ≤ dst_block_s.length →
                (∀ s < sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis),
                  src_block_s.val[s]? = send_buf[sl.segment_start.val + s]?) →
                ∃ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize local_len =
                    ok (.Ok b) ∧
                  ∃ splitOpt, select_slab_split inp.extent inp.stride inp.start = ok (.Ok splitOpt) ∧
                    ∀ split, splitOpt = some split →
                      split.dst_start.val + split.dst_len.val ≤ (T.destination.layout (T.coords r)).localLen ∧
                      ∃ pmax pstride, packed_walk_strides inp.extent inp.pstride_buf =
                          ok (.Ok pmax, pstride) ∧
                        ∃ (ax : Fin (n + 1)), split.axis.val = ax.val ∧
                          (∀ (first count base : Std.Usize) (part : Slice α),
                            0 < count.val →
                            first.val + count.val ≤ (permuteRegion w selfReg).ext ax →
                            base.val = split.dst_start.val + first.val * split.slab.val →
                            part.length = count.val * split.slab.val →
                            ∃ ssum sext dsum dext c1 c2 part',
                              slab_walk inp.extent pstride 0#usize inp.outer_len inp.run_len 1#usize
                                pmax split.axis first count 0#usize = ok (.Ok ssum, sext) ∧
                              slab_walk inp.extent inp.stride inp.start inp.outer_len inp.run_len
                                inp.rs inp.max_off split.axis first count base = ok (.Ok dsum, dext) ∧
                              copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                pstride inp.sc false dsum.start dsum.run_stride inp.stride inp.dc
                                src_block_s part = ok (.Ok (), c1, c2, part') ∧
                              part'.length = part.length) ∧
                          ∀ (slabs : List (ℕ × ℕ)) (dstFinal : List α),
                            CoversSlabs ((permuteRegion w selfReg).ext ax) slabs →
                            (∀ x, x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                              dstFinal[x]? = dst_block_s.val[x]?) →
                            (∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                              first.val = s.1 → count.val = s.2 →
                              base.val = split.dst_start.val + s.1 * split.slab.val →
                              part.length = s.2 * split.slab.val →
                              (∀ y < part.length, part.val[y]? = dst_block_s.val[base.val + y]?) →
                              ∀ ssum sext dsum dext c1 c2 part',
                                slab_walk inp.extent pstride 0#usize inp.outer_len inp.run_len 1#usize
                                  pmax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                                slab_walk inp.extent inp.stride inp.start inp.outer_len inp.run_len
                                  inp.rs inp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                  pstride inp.sc false dsum.start dsum.run_stride inp.stride inp.dc
                                  src_block_s part = ok (.Ok (), c1, c2, part') →
                                ∀ y < part.length, dstFinal[base.val + y]? = part'.val[y]?) →
                            (∀ g ∈ selfReg.toSet,
                              dstFinal[dstSlot T.destination (T.coords r) 0 g]? =
                                some (T.self r d 0 g)) ∧
                            (∀ x, (∀ g ∈ selfReg.toSet, x ≠ dstSlot T.destination (T.coords r) 0 g) →
                              dstFinal[x]? = dst_block_s.val[x]?)))
    else
      peer_transfer_slice peer false none (some peer.coordinate) extra_count =
        ok (.Err .CountOverflow) := by
  intro selfReg skipped
  have hsendVal' : ∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) extra_count.val),
      send_buf[(wireSendEquiv T.source T.destination T.axis w (T.coords r) extra_count.val i).val]? =
        some (d.send i.val) := fun i => by
    have hi : i.val < sendLen T.source T.destination T.axis (T.coords r) T.extra := by
      rw [← hex]; exact i.isLt
    rw [wireSendEquiv_val_congr T.source T.destination T.axis w (T.coords r) hex i ⟨i.val, hi⟩ rfl]
    exact hsendVal ⟨i.val, hi⟩
  have hp := packed_self_peer_refines (inst := inst) T.source T.destination T.axis w (T.coords r)
    (T.onGrid r) peer extra_count local_len d.send send_buf hsl hsd hrl hloc hsendVal'
  dsimp only at hp
  by_cases hsk : skipped
  · have hsk' : extra_count.val = 0 ∨
        sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) = 0 := by
      simpa only [hex] using hsk
    rw [ite_eq_left hsk'] at hp
    rw [ite_eq_left hsk]; exact hp
  · have hsk' : ¬ (extra_count.val = 0 ∨
        sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) = 0) := by
      simpa only [hex] using hsk
    rw [ite_eq_right hsk'] at hp
    rw [ite_eq_right hsk]
    by_cases hbound : sendDisp T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * T.extra +
        sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * T.extra ≤ Usize.max
    · have hbound' : sendDisp T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * extra_count.val +
          sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * extra_count.val ≤ Usize.max := by
        simpa only [hex] using hbound
      rw [ite_eq_left hbound'] at hp
      rw [ite_eq_left hbound]
      obtain ⟨sl, hrun, huse, hsl', hst', hend', hbody⟩ := hp
      refine ⟨sl, hrun, huse, hsl', by rwa [hex] at hst', by rwa [hex] at hend', fun hpos inp hinp hmax => ?_⟩
      obtain ⟨hbl, hsl⟩ := hbody hpos inp hinp hmax
      constructor
      · intro first sb db sbs dbs hb hbe hdf hslen hdlen hsval
        obtain ⟨b, c1, c2, dst', hbb, hcopy, hw, hpr⟩ :=
          hbl first sb db sbs dbs hb (by rwa [hex]) hdf hslen hdlen hsval
        refine ⟨b, c1, c2, dst', hbb, hcopy, fun g hg => ?_, hpr⟩
        obtain ⟨hslot, hval⟩ := hw g hg
        refine ⟨hslot, ?_⟩
        rw [hval]
        dsimp only [Setting.self]
        rw [ite_eq_left hinPlace, dite_eq_left ⟨hbe, hg⟩]
        congr 1
        exact congrArg d.send (peerEquiv_val_congr hex ⟨T.coords r T.axis, T.onGrid r⟩
          ⟨sb.val, by rwa [hex]⟩ ⟨sb.val, hbe⟩ rfl _)
      · intro hex1 sbs dbs hslen hdlen hsval
        obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ := hsl (by rwa [hex]) sbs dbs hslen hdlen hsval
        refine ⟨b, hbb, splitOpt, hsel, fun split hsome => ?_⟩
        obtain ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, hreas⟩ := hrest split hsome
        refine ⟨hbnd, pmax, pstride, hpack, ax, hax, hcalls, fun slabs dstFinal hcov hout hin => ?_⟩
        obtain ⟨hw, hpr⟩ := hreas slabs dstFinal hcov hout hin
        refine ⟨fun g hg => ?_, hpr⟩
        rw [hw g hg]
        have h0 : 0 < T.extra := by omega
        dsimp only [Setting.self]
        rw [ite_eq_left hinPlace, dite_eq_left ⟨h0, hg⟩]
        congr 1
        exact congrArg d.send (peerEquiv_val_congr hex ⟨T.coords r T.axis, T.onGrid r⟩
          ⟨0, by omega⟩ ⟨0, h0⟩ rfl _)
    · have hbound' : ¬ (sendDisp T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * extra_count.val +
          sendSize T.source T.destination T.axis (T.coords r) (T.coords r T.axis) * extra_count.val ≤ Usize.max) := by
        simpa only [hex] using hbound
      rw [ite_eq_right hbound'] at hp
      rw [ite_eq_right hbound]; exact hp

end SelfAndPacked

/-! ## `TransposeExecution.unpackFrom` & `Setting.unpack` (full multi-peer composition) -/

section FullUnpack

variable {n M k : ℕ} {α : Type} {inst : core.marker.Copy α}

/-- Helper: if every peer step `j` writes `selfFn`/`recvFn` on peer `j`'s destination slots and
preserves all other slots, the fold produces `unpackFrom` on every slot (active and tail). -/
theorem unpack_peer_fold_step {PS PD : Pencil (n + 1) M} {t : Fin M}
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra : ℕ) (selfFn : ℕ → (Fin (n + 1) → ℕ) → α)
    (recvFn : Fin (recvLen PS PD t c extra) → α) (before : ℕ → α)
    (buf : Fin (PS.parts t + 1) → List α)
    (h0 : ∀ x < (buf 0).length, (buf 0)[x]? = some (before x))
    (hstep : ∀ j : Fin (PS.parts t),
      (∀ e (he : e < extra), ∀ g (hg : g ∈ (recvRegion PS PD t c j.val).toSet),
        (buf j.succ)[dstSlot PD c e g]? =
          some (if j.val = c t then selfFn e g
            else recvFn (unpackIndex PS PD t c extra j ⟨e, he⟩ g hg))) ∧
      (∀ x, (∀ e < extra, ∀ g ∈ (recvRegion PS PD t c j.val).toSet, x ≠ dstSlot PD c e g) →
        (buf j.succ)[x]? = (buf j.castSucc)[x]?)) :
    (∀ slot < (PD.layout c).localLen * extra,
      (buf (Fin.last (PS.parts t)))[slot]? =
        some (unpackFrom PS PD t h extra c hc selfFn recvFn before slot)) ∧
    (∀ slot, (PD.layout c).localLen * extra ≤ slot →
      (buf (Fin.last (PS.parts t)))[slot]? = (buf 0)[slot]?) ∧
    (∀ slot < (buf 0).length,
      (buf (Fin.last (PS.parts t)))[slot]? =
        some (unpackFrom PS PD t h extra c hc selfFn recvFn before slot)) := by
  let owned (j : Fin (PS.parts t)) (x : ℕ) : Prop :=
    ∃ e < extra, ∃ g ∈ (recvRegion PS PD t c j.val).toSet, x = dstSlot PD c e g
  let target (slot : ℕ) : α := unpackFrom PS PD t h extra c hc selfFn recvFn before slot
  have hdisj : ∀ j₁ j₂ : Fin (PS.parts t), j₁ ≠ j₂ → ∀ x, owned j₁ x → ¬ owned j₂ x :=
    fun j₁ j₂ hne x h1 h2 => recv_slot_peer_disjoint PS PD t h c hc extra hne h1 h2
  have hfold := disjoint_pass_fold owned target hdisj buf (fun j => by
    obtain ⟨hw, hp⟩ := hstep j
    refine ⟨fun x hx => ?_, fun x hnx => hp x (fun e he g hg hxeq => hnx ⟨e, he, g, hg, hxeq⟩)⟩
    obtain ⟨e, he, g, hg, rfl⟩ := hx
    have hlt : dstSlot PD c e g < (PD.layout c).localLen * extra :=
      dstSlot_lt PD c (recvRegion_subset PS PD t c j.val hg) he
    have hwr : unpackWriter PS PD t h c hc extra (dstSlot PD c e g) hlt = (j, ⟨e, he⟩, g) :=
      unpackSlot_writer PS PD t h c hc extra j hg ⟨e, he⟩ hlt
    rw [hw e he g hg]
    dsimp only [target, unpackFrom]
    rw [dite_eq_left hlt]
    have hval_eq :
        (let w := unpackWriter PS PD t h c hc extra (dstSlot PD c e g) hlt
         if w.1.val = c t then selfFn w.2.1.val w.2.2
         else recvFn (unpackIndex PS PD t c extra w.1 w.2.1 w.2.2
           (unpackWriter_spec PS PD t h c hc extra (dstSlot PD c e g) hlt).1)) =
        (if j.val = c t then selfFn e g
         else recvFn (unpackIndex PS PD t c extra j ⟨e, he⟩ g hg)) := by
      generalize_proofs hspec
      revert hspec
      rw [hwr]
      intro _; rfl
    rw [hval_eq])
  have hact : ∀ slot < (PD.layout c).localLen * extra,
      (buf (Fin.last (PS.parts t)))[slot]? =
        some (unpackFrom PS PD t h extra c hc selfFn recvFn before slot) := fun slot hlt => by
    obtain ⟨hg, hslot⟩ := unpackWriter_spec PS PD t h c hc extra slot hlt
    set w := unpackWriter PS PD t h c hc extra slot hlt
    exact hfold.1 w.1 slot ⟨w.2.1.val, w.2.1.isLt, w.2.2, hg, hslot⟩
  have htail : ∀ slot, (PD.layout c).localLen * extra ≤ slot →
      (buf (Fin.last (PS.parts t)))[slot]? = (buf 0)[slot]? := fun slot hge => by
    have hno : ∀ j : Fin (PS.parts t), ¬ owned j slot := by
      rintro j ⟨e, he, g, hg, rfl⟩
      exact absurd (dstSlot_lt PD c (recvRegion_subset PS PD t c j.val hg) he) (not_lt.mpr hge)
    exact hfold.2 slot hno
  refine ⟨hact, htail, fun slot hlen => ?_⟩
  by_cases hlt : slot < (PD.layout c).localLen * extra
  · exact hact slot hlt
  · rw [htail slot (not_lt.mp hlt), h0 slot hlen]
    dsimp only [unpackFrom]
    rw [dite_eq_right hlt]

/-- A single peer's `Unpack::copy` (`transfer_region_regions::<false>`) executed via EITHER
`Region::blocks` (`Serial::copy` or multi-batch / unsplit `Exec::copy`) OR single-batch parallel
`Exec::copy` slab-split (`extra = 1`) updates `dstBefore → dstAfter` identically. -/
private theorem unpack_peer_step_of_kernels (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (j : Fin (PS.parts t))
    (extra_count local_len : Std.Usize) (src_eff : List α)
    (inp : UnpackPeerInputs n) (dstBefore dstAfter : List α)
    (sl : PeerTransferSlice)
    (hpos : 0 < recvSize PS PD t c j.val)
    (hmaxD : (PD.layout c).localLen ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hloc : local_len.val = (PD.layout c).localLen)
    (hslLen : sl.spatial_len.val = recvSize PS PD t c j.val)
    (hslFit : sl.segment_start.val + sl.spatial_len.val * extra_count.val ≤ Usize.max)
    (hsrcLen : sl.segment_start.val + sl.spatial_len.val * extra_count.val ≤ src_eff.length)
    (hdstLen : (PD.layout c).localLen * extra_count.val ≤ dstBefore.length)
    (hinp : inp.Valid PS PD t w c j)
    (hrun :
      ((∀ x, (PD.layout c).localLen * extra_count.val ≤ x → dstAfter[x]? = dstBefore[x]?) ∧
        ∃ chunks : List (ℕ × ℕ),
          CoversSlabs extra_count.val chunks ∧
          ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
            ∀ (src_batch dst_batch : Std.Usize),
              src_batch.val = ch.1 + i → dst_batch.val = i →
              ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize local_len =
                ok (.Ok b) →
              ∀ (src_s dst_s : Slice α),
                src_s.length = sl.spatial_len.val →
                dst_s.length = (PD.layout c).localLen →
                (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                (∀ y < dst_s.length, dst_s.val[y]? =
                  dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len true inp.start inp.rs inp.stride inp.sc
                    false inp.start inp.rs inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ y < (PD.layout c).localLen,
                    dstAfter[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
      ∨
      (extra_count.val = 1 ∧
        (∀ x, (PD.layout c).localLen ≤ x → dstAfter[x]? = dstBefore[x]?) ∧
        ∃ split, select_slab_split inp.extent inp.stride inp.start = ok (.Ok (some split)) ∧
        ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize local_len =
          ok (.Ok b) →
        ∀ pmax pstride, packed_walk_strides inp.extent inp.pstride_buf = ok (.Ok pmax, pstride) →
        ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
        ∃ slabs : List (ℕ × ℕ),
          CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
          (∀ x < (PD.layout c).localLen,
            x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
            dstAfter[x]? = dstBefore[x]?) ∧
          ∀ (src_s dst_s : Slice α),
            src_s.length = sl.spatial_len.val →
            dst_s.length = (PD.layout c).localLen →
            (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
            (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
            ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
              first.val = s.1 → count.val = s.2 →
              base.val = split.dst_start.val + s.1 * split.slab.val →
              part.length = s.2 * split.slab.val →
              (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
              ∀ ssum sext dsum dext c1 c2 part',
                slab_walk inp.extent pstride 0#usize inp.outer_len inp.run_len 1#usize pmax split.axis
                  first count 0#usize = ok (.Ok ssum, sext) →
                slab_walk inp.extent inp.stride inp.start inp.outer_len inp.run_len inp.rs inp.max_off
                  split.axis first count base = ok (.Ok dsum, dext) →
                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride inp.sc
                  false dsum.start dsum.run_stride inp.stride inp.dc src_s part =
                    ok (.Ok (), c1, c2, part') →
                ∀ y < part.length, dstAfter[base.val + y]? = part'.val[y]?)) :
    (∀ e < extra_count.val, ∀ g ∈ (recvRegion PS PD t c j.val).toSet,
      dstAfter[dstSlot PD c e g]? =
        src_eff[sl.segment_start.val + e * sl.spatial_len.val +
          (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w)]?) ∧
    (∀ x, (∀ e < extra_count.val, ∀ g ∈ (recvRegion PS PD t c j.val).toSet, x ≠ dstSlot PD c e g) →
      dstAfter[x]? = dstBefore[x]?) := by
  obtain ⟨he, hs, hpsb, hst, hrs, hol, hrl', hmo, hcS, hcD, hzS, hzD⟩ := hinp
  obtain ⟨hblocks, hslab⟩ := dst_slot_final (inst := inst) PS PD t w c j.val hpos hmaxD
    inp.extent inp.stride inp.pstride_buf inp.sc inp.dc inp.outer_len inp.run_len inp.start
    inp.rs inp.max_off he hs hpsb hst hrs hol hrl' hmo hcS hcD hzS hzD
  rcases hrun with ⟨htail, chunks, hcov_ch, hmodeA⟩ | ⟨hex1, htail, split0, hsel0, hmodeB⟩
  · have hbatch_do : ∀ (e : ℕ) (he : e < extra_count.val),
        (∀ g ∈ (recvRegion PS PD t c j.val).toSet,
          dstAfter[dstSlot PD c e g]? =
            src_eff[sl.segment_start.val + e * sl.spatial_len.val +
              (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w)]?) ∧
        (∀ y < (PD.layout c).localLen,
          (∀ g ∈ (recvRegion PS PD t c j.val).toSet,
            e * (PD.layout c).localLen + y ≠ dstSlot PD c e g) →
          dstAfter[e * (PD.layout c).localLen + y]? =
            dstBefore[e * (PD.layout c).localLen + y]?) := fun e he => by
      obtain ⟨ch, hch, hle_ch, hlt_ch⟩ := hcov_ch.2 e he
      let i := e - ch.1
      have hi_lt : i < ch.2 := by omega
      have hch_eq : ch.1 + i = e := by omega
      have he_fit : e ≤ Usize.max := le_trans (Nat.le_of_lt he) (usize_le_max extra_count)
      have hi_fit : i ≤ Usize.max := le_trans (by omega : i ≤ e) he_fit
      let srcU : Std.Usize := mkUsize e he_fit
      let dstU : Std.Usize := mkUsize i hi_fit
      have hsrc_val : srcU.val = e := mkUsize_val e he_fit
      have hdst_val : dstU.val = i := mkUsize_val i hi_fit
      have hseg_fit : sl.segment_start.val + srcU.val * sl.spatial_len.val + sl.spatial_len.val ≤ Usize.max := by
        rw [hsrc_val]
        have hmul : (e + 1) * sl.spatial_len.val ≤ extra_count.val * sl.spatial_len.val :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      have hdst_fit : dstU.val * local_len.val + local_len.val ≤ Usize.max := by
        rw [hdst_val, hloc]
        have hmul : (i + 1) * (PD.layout c).localLen ≤ extra_count.val * (PD.layout c).localLen :=
          Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      have hsrc_slice_fit : sl.segment_start.val + e * sl.spatial_len.val + sl.spatial_len.val ≤
          src_eff.length := by
        have hmul : (e + 1) * sl.spatial_len.val ≤ extra_count.val * sl.spatial_len.val :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      have hdst_slice_fit : e * (PD.layout c).localLen + (PD.layout c).localLen ≤ dstBefore.length := by
        have hmul : (e + 1) * (PD.layout c).localLen ≤ extra_count.val * (PD.layout c).localLen :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      have hsz_max : sl.spatial_len.val ≤ Usize.max := usize_le_max sl.spatial_len
      let src_s := listSubSlice src_eff (sl.segment_start.val + e * sl.spatial_len.val)
        sl.spatial_len.val hsrc_slice_fit hsz_max
      let dst_s := listSubSlice dstBefore (e * (PD.layout c).localLen)
        (PD.layout c).localLen hdst_slice_fit hmaxD
      obtain ⟨b, c1, c2, dst', hbb, hcopy, hw, hp⟩ :=
        hblocks ch.1 srcU sl.segment_start sl.spatial_len dstU local_len src_s dst_s
          (by omega) hseg_fit hdst_fit hloc
          (by rw [listSubSlice_len, hslLen]) (by rw [listSubSlice_len])
      have hbb_spec := batch_block_bounds_spec srcU sl.segment_start sl.spatial_len dstU 0#usize local_len
      dsimp only at hbb_spec
      rw [ite_eq_left ⟨hseg_fit, by simpa using hdst_fit⟩] at hbb_spec
      obtain ⟨b', hbb', hbs', -, hbd', -⟩ := hbb_spec
      have hbeq : b' = b := core.result.Result.Ok.inj (result_ok_inj (hbb'.symm.trans hbb))
      subst hbeq
      have hbs_eq : b'.src_start.val = sl.segment_start.val + e * sl.spatial_len.val := by
        rw [hbs', hsrc_val]
      have hbd_eq : ch.1 * (PD.layout c).localLen + b'.dst_start.val = e * (PD.layout c).localLen := by
        have hbd1 : b'.dst_start.val = i * (PD.layout c).localLen := by
          simpa [hdst_val, hloc] using hbd'
        rw [hbd1, ← Nat.add_mul, hch_eq]
      have hagree := hmodeA ch hch i hi_lt srcU dstU (by omega) hdst_val b' hbb src_s dst_s
        (listSubSlice_len _ _ _ _ _) (listSubSlice_len _ _ _ _ _)
        (fun s hs' => by rw [listSubSlice_len] at hs'; rw [listSubSlice_get _ _ _ _ _ hs', hbs_eq])
        (fun y hy' => by rw [listSubSlice_len] at hy'; rw [listSubSlice_get _ _ _ _ _ hy', hbd_eq])
        c1 c2 dst' hcopy
      refine ⟨fun g hg => ?_, fun y hy hnot => ?_⟩
      · obtain ⟨-, hval⟩ := hw g hg
        have hoff_lt : (PD.layout c).off g < (PD.layout c).localLen := by
          have := dstSlot_lt PD c (recvRegion_subset PS PD t c j.val hg) (by omega : 0 < 1)
          simp only [dstSlot, Nat.zero_mul, Nat.zero_add, Nat.mul_one] at this; exact this
        have hpay_lt : (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) <
            sl.spatial_len.val := by
          rw [hslLen]; unfold recvSize; rw [← permuteRegion_size w]
          exact Region.payload_lt _ _ (mem_permuteRegion_toSet w hg)
        have hslot_eq : dstSlot PD c e g = ch.1 * (PD.layout c).localLen + b'.dst_start.val + (PD.layout c).off g := by
          rw [hbd_eq]; rfl
        rw [hslot_eq, hagree _ hoff_lt, hval, listSubSlice_get _ _ _ _ _ hpay_lt]
      · rw [← hbd_eq, hagree y hy, hp y (fun g hg => by
            simpa [hbd_eq, hsrc_val] using hnot g hg), hbd_eq, listSubSlice_get _ _ _ _ _ hy]
    refine ⟨fun e he g hg => (hbatch_do e he).1 g hg, fun x hx => ?_⟩
    by_cases hlt : x < (PD.layout c).localLen * extra_count.val
    · have hloc_pos : 0 < (PD.layout c).localLen := by
        by_contra h0; simp only [not_lt, Nat.le_zero] at h0; rw [h0, Nat.zero_mul] at hlt; omega
      have he_lt : x / (PD.layout c).localLen < extra_count.val := by
        rw [Nat.div_lt_iff_lt_mul hloc_pos, Nat.mul_comm]; exact hlt
      have hy_lt : x % (PD.layout c).localLen < (PD.layout c).localLen := Nat.mod_lt x hloc_pos
      have hx_eq : x = (x / (PD.layout c).localLen) * (PD.layout c).localLen +
          x % (PD.layout c).localLen := by
        have := (Nat.div_add_mod x (PD.layout c).localLen).symm
        rw [Nat.mul_comm] at this; exact this
      rw [hx_eq]
      exact (hbatch_do (x / (PD.layout c).localLen) he_lt).2 _ hy_lt
        (fun g hg => by rw [← hx_eq]; exact hx _ he_lt g hg)
    · exact htail x (not_lt.mp hlt)
  · have hseg_fit : sl.segment_start.val + sl.spatial_len.val ≤ Usize.max := by
      simpa [hex1] using hslFit
    have hsrc_slice_fit : sl.segment_start.val + sl.spatial_len.val ≤ src_eff.length := by
      simpa [hex1] using hsrcLen
    have hdst_slice_fit : 0 + (PD.layout c).localLen ≤ dstBefore.length := by
      simpa [hex1] using hdstLen
    let src_s := listSubSlice src_eff sl.segment_start.val sl.spatial_len.val
      hsrc_slice_fit (usize_le_max sl.spatial_len)
    let dst_s := listSubSlice dstBefore 0 (PD.layout c).localLen hdst_slice_fit hmaxD
    obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ :=
      hslab sl.segment_start sl.spatial_len local_len src_s dst_s
        hseg_fit hloc (by rw [listSubSlice_len, hslLen]) (by rw [listSubSlice_len])
    have hopt_eq : splitOpt = some split0 :=
      core.result.Result.Ok.inj (result_ok_inj (hsel.symm.trans hsel0))
    subst hopt_eq
    obtain ⟨-, pmax, pstride, hpack, ax, hax, -, hreas⟩ := hrest split0 rfl
    obtain ⟨slabs, hcov, hout, hin⟩ := hmodeB b hbb pmax pstride hpack ax hax
    have hbb_spec := batch_block_bounds_spec 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize local_len
    dsimp only at hbb_spec
    rw [ite_eq_left ⟨by simpa using hseg_fit, by simpa [hloc] using hmaxD⟩] at hbb_spec
    obtain ⟨b', hbb', hbs', -⟩ := hbb_spec
    have hbeq : b' = b := core.result.Result.Ok.inj (result_ok_inj (hbb'.symm.trans hbb))
    subst hbeq
    have hbs_eq : b'.src_start.val = sl.segment_start.val := by simpa using hbs'
    have hsrc_get : ∀ s < src_s.length, src_s.val[s]? = src_eff[b'.src_start.val + s]? := fun s hs' => by
      rw [listSubSlice_len] at hs'; rw [listSubSlice_get _ _ _ _ _ hs', hbs_eq]
    have hdst_get : ∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]? := fun y hy' => by
      rw [listSubSlice_len] at hy'
      have h := listSubSlice_get dstBefore 0 (PD.layout c).localLen hdst_slice_fit hmaxD hy'
      simpa only [Nat.zero_add] using h
    let dstPrefix : List α := dstAfter.take (PD.layout c).localLen
    have hpre_get : ∀ x < (PD.layout c).localLen, dstPrefix[x]? = dstAfter[x]? := fun x hx => by
      simp [dstPrefix, hx]
    have hpre_out : ∀ x, (PD.layout c).localLen ≤ x → dstPrefix[x]? = none := fun x hx => by
      simp [dstPrefix, not_lt.mpr hx]
    have hdsts_out : ∀ x, (PD.layout c).localLen ≤ x → dst_s.val[x]? = none := fun x hx =>
      List.getElem?_eq_none (by rw [show dst_s.val.length = dst_s.length from rfl, listSubSlice_len]; exact hx)
    obtain ⟨hw, hp⟩ := hreas slabs dstPrefix hcov
      (fun x hx => by
        by_cases hlt : x < (PD.layout c).localLen
        · rw [hpre_get x hlt, hout x hlt hx, hdst_get x (by rw [listSubSlice_len]; exact hlt)]
        · rw [hpre_out x (not_lt.mp hlt), hdsts_out x (not_lt.mp hlt)])
      (fun s hs' first count base part h1 h2 h3 h4 h5 ssum sext dsum dext c1 c2 part' hs1 hs2 hc y hy => by
        have hsome : (dst_s.val[base.val + y]?).isSome := by
          rw [← h5 y hy]
          exact Option.isSome_iff_exists.mpr ⟨part.val[y]'(by simpa [Slice.length] using hy),
            List.getElem?_eq_getElem (by simpa [Slice.length] using hy)⟩
        have hlt_ds : base.val + y < dst_s.val.length := by
          by_contra hge
          rw [List.getElem?_eq_none (not_lt.mp hge)] at hsome
          cases hsome
        have hlen_ds : dst_s.val.length = (PD.layout c).localLen := listSubSlice_len _ _ _ _ _
        rw [hpre_get _ (by omega)]
        exact hin src_s dst_s (listSubSlice_len _ _ _ _ _) (listSubSlice_len _ _ _ _ _)
          hsrc_get hdst_get s hs' first count base part h1 h2 h3 h4 h5 ssum sext dsum dext
          c1 c2 part' hs1 hs2 hc y hy)
    refine ⟨fun e he g hg => ?_, fun x hx => ?_⟩
    · have he0 : e = 0 := by omega
      subst he0
      have hslot_lt : dstSlot PD c 0 g < (PD.layout c).localLen := by
        have := dstSlot_lt PD c (recvRegion_subset PS PD t c j.val hg) (by omega : 0 < 1)
        simpa [Nat.mul_one] using this
      have hpay_lt : (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) <
          sl.spatial_len.val := by
        rw [hslLen]; unfold recvSize; rw [← permuteRegion_size w]
        exact Region.payload_lt _ _ (mem_permuteRegion_toSet w hg)
      rw [← hpre_get _ hslot_lt, hw g hg, listSubSlice_get _ _ _ _ _ hpay_lt]
      simp
    · by_cases hlt : x < (PD.layout c).localLen
      · rw [← hpre_get x hlt, hp x (fun g hg => hx 0 (by omega) g hg),
          hdst_get x (by rw [listSubSlice_len]; exact hlt)]
      · exact htail x (not_lt.mp hlt)

/-- A single `copy_self_region_regions` call executed via EITHER `Region::blocks` (`Serial::copy`
or multi-batch / unsplit `Exec::copy`) OR single-batch parallel `Exec::copy` slab-split
(`extra = 1`) updates `dstBefore → dstAfter` identically. -/
private theorem self_copy_step_of_kernels (PS PD : Pencil (n + 1) M) (t : Fin M) (c : Fin M → ℕ)
    (extra_count src_local_len dst_local_len : Std.Usize) (self_ranges : Slice AxisRange)
    (src : (Fin M → ℕ) → ℕ → α) (src_buf dstBefore dstAfter : List α)
    (inp : SelfCopyInputs n)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : src_local_len.val = (PS.layout c).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpos : 0 < (sendRegion PS PD t c (c t)).size)
    (hexPos : 0 < extra_count.val)
    (hsrcFit : (PS.layout c).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hsrcLen : (PS.layout c).localLen * extra_count.val ≤ src_buf.length)
    (hsrcVal : ∀ i < (PS.layout c).localLen * extra_count.val, src_buf[i]? = some (src c i))
    (hdstLen : (PD.layout c).localLen * extra_count.val ≤ dstBefore.length)
    (hinp : inp.Valid PS PD t c)
    (hrun :
      ((∀ x, (PD.layout c).localLen * extra_count.val ≤ x → dstAfter[x]? = dstBefore[x]?) ∧
        ∃ chunks : List (ℕ × ℕ),
          CoversSlabs extra_count.val chunks ∧
          ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
            ∀ (src_batch dst_batch : Std.Usize),
              src_batch.val = ch.1 + i → dst_batch.val = i →
              ∀ b, batch_block_bounds src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len =
                ok (.Ok b) →
              ∀ (src_s dst_s : Slice α),
                src_s.length = (PS.layout c).localLen →
                dst_s.length = (PD.layout c).localLen →
                (∀ i < src_s.length, src_s.val[i]? = src_buf[b.src_start.val + i]?) →
                (∀ y < dst_s.length, dst_s.val[y]? =
                  dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                ∀ c1 c2 dst',
                  copy_region inst inp.extent inp.outer_len false inp.sstart inp.srs inp.sstride inp.sc
                    false inp.dstart inp.drs inp.dstride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                  ∀ y < (PD.layout c).localLen,
                    dstAfter[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
      ∨
      (extra_count.val = 1 ∧
        (∀ x, (PD.layout c).localLen ≤ x → dstAfter[x]? = dstBefore[x]?) ∧
        ∃ split, select_slab_split inp.extent inp.dstride inp.dstart = ok (.Ok (some split)) ∧
        ∀ b, batch_block_bounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
          ok (.Ok b) →
        ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
        ∃ slabs : List (ℕ × ℕ),
          CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs ∧
          (∀ x < (PD.layout c).localLen,
            x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
            dstAfter[x]? = dstBefore[x]?) ∧
          ∀ (src_s dst_s : Slice α),
            src_s.length = (PS.layout c).localLen →
            dst_s.length = (PD.layout c).localLen →
            (∀ i < src_s.length, src_s.val[i]? = src_buf[i]?) →
            (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
            ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
              first.val = s.1 → count.val = s.2 →
              base.val = split.dst_start.val + s.1 * split.slab.val →
              part.length = s.2 * split.slab.val →
              (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
              ∀ ssum sext dsum dext c1 c2 part',
                slab_walk inp.extent inp.sstride inp.sstart inp.outer_len inp.run_len inp.srs inp.smax
                  split.axis first count 0#usize = ok (.Ok ssum, sext) →
                slab_walk inp.extent inp.dstride inp.dstart inp.outer_len inp.run_len inp.drs inp.dmax
                  split.axis first count base = ok (.Ok dsum, dext) →
                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride inp.sstride inp.sc
                  false dsum.start dsum.run_stride inp.dstride inp.dc src_s part =
                    ok (.Ok (), c1, c2, part') →
                ∀ y < part.length, dstAfter[base.val + y]? = part'.val[y]?)) :
    (∀ e < extra_count.val, ∀ g ∈ (sendRegion PS PD t c (c t)).toSet,
      dstAfter[dstSlot PD c e g]? = some (selfCopy PS src c e g)) ∧
    (∀ x, (∀ e < extra_count.val, ∀ g ∈ (sendRegion PS PD t c (c t)).toSet, x ≠ dstSlot PD c e g) →
      dstAfter[x]? = dstBefore[x]?) := by
  have hmaxS : (PS.layout c).localLen ≤ Usize.max :=
    le_trans (Nat.le_mul_of_pos_right _ hexPos) hsrcFit
  have hmaxD : (PD.layout c).localLen ≤ Usize.max :=
    le_trans (Nat.le_mul_of_pos_right _ hexPos) hdstFit
  obtain ⟨-, -, -, hbody⟩ := self_copy_final (inst := inst) PS PD t c extra_count src_local_len
    dst_local_len self_ranges src hstarts hends hszFit hsrcLoc hdstLoc hexPos
  obtain ⟨hblocks, hslab⟩ := hbody hpos inp hinp hmaxS hmaxD
  have hsr : sendRegion PS PD t c (c t) = recvRegion PS PD t c (c t) := by
    have h := sendRegion_of_recv PS PD t c (c t)
    rwa [Function.update_eq_self] at h
  rcases hrun with ⟨htail, chunks, hcov_ch, hmodeA⟩ | ⟨hex1, htail, split0, hsel0, hmodeB⟩
  · have hbatch_do : ∀ (e : ℕ) (he : e < extra_count.val),
        (∀ g ∈ (sendRegion PS PD t c (c t)).toSet,
          dstAfter[dstSlot PD c e g]? = some (selfCopy PS src c e g)) ∧
        (∀ y < (PD.layout c).localLen,
          (∀ g ∈ (sendRegion PS PD t c (c t)).toSet,
            e * (PD.layout c).localLen + y ≠ dstSlot PD c e g) →
          dstAfter[e * (PD.layout c).localLen + y]? =
            dstBefore[e * (PD.layout c).localLen + y]?) := fun e he => by
      obtain ⟨ch, hch, hle_ch, hlt_ch⟩ := hcov_ch.2 e he
      let i := e - ch.1
      have hi_lt : i < ch.2 := by omega
      have hch_eq : ch.1 + i = e := by omega
      have he_fit : e ≤ Usize.max := le_trans (Nat.le_of_lt he) (usize_le_max extra_count)
      have hi_fit : i ≤ Usize.max := le_trans (by omega : i ≤ e) he_fit
      let srcU : Std.Usize := mkUsize e he_fit
      let dstU : Std.Usize := mkUsize i hi_fit
      have hsrc_val : srcU.val = e := mkUsize_val e he_fit
      have hdst_val : dstU.val = i := mkUsize_val i hi_fit
      have hsrc_fit : srcU.val * src_local_len.val + src_local_len.val ≤ Usize.max := by
        rw [hsrc_val, hsrcLoc]
        have hmul : (e + 1) * (PS.layout c).localLen ≤ extra_count.val * (PS.layout c).localLen :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      have hdst_fit : dstU.val * dst_local_len.val + dst_local_len.val ≤ Usize.max := by
        rw [hdst_val, hdstLoc]
        have hmul : (i + 1) * (PD.layout c).localLen ≤ extra_count.val * (PD.layout c).localLen :=
          Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      have hsrc_slice_fit : e * (PS.layout c).localLen + (PS.layout c).localLen ≤ src_buf.length := by
        have hmul : (e + 1) * (PS.layout c).localLen ≤ extra_count.val * (PS.layout c).localLen :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      have hdst_slice_fit : e * (PD.layout c).localLen + (PD.layout c).localLen ≤ dstBefore.length := by
        have hmul : (e + 1) * (PD.layout c).localLen ≤ extra_count.val * (PD.layout c).localLen :=
          Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul; omega
      let src_s := listSubSlice src_buf (e * (PS.layout c).localLen)
        (PS.layout c).localLen hsrc_slice_fit hmaxS
      let dst_s := listSubSlice dstBefore (e * (PD.layout c).localLen)
        (PD.layout c).localLen hdst_slice_fit hmaxD
      obtain ⟨b, c1, c2, dst', hbb, hcopy, hw, hp⟩ :=
        hblocks ch.1 srcU dstU src_s dst_s (by omega) hsrc_fit hdst_fit
          (by rw [listSubSlice_len]) (by rw [listSubSlice_len])
          (fun j hj => by
            rw [listSubSlice_get _ _ _ _ _ hj, hsrc_val]
            have hmul : (e + 1) * (PS.layout c).localLen ≤ extra_count.val * (PS.layout c).localLen :=
              Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
            rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm extra_count.val] at hmul
            exact hsrcVal _ (by omega))
      have hbb_spec := batch_block_bounds_spec srcU 0#usize src_local_len dstU 0#usize dst_local_len
      dsimp only at hbb_spec
      rw [ite_eq_left ⟨by simpa using hsrc_fit, by simpa using hdst_fit⟩] at hbb_spec
      obtain ⟨b', hbb', hbs', -, hbd', -⟩ := hbb_spec
      have hbeq : b' = b := core.result.Result.Ok.inj (result_ok_inj (hbb'.symm.trans hbb))
      subst hbeq
      have hbs_eq : b'.src_start.val = e * (PS.layout c).localLen := by
        simpa [hsrc_val, hsrcLoc] using hbs'
      have hbd_eq : ch.1 * (PD.layout c).localLen + b'.dst_start.val = e * (PD.layout c).localLen := by
        have hbd1 : b'.dst_start.val = i * (PD.layout c).localLen := by
          simpa [hdst_val, hdstLoc] using hbd'
        rw [hbd1, ← Nat.add_mul, hch_eq]
      have hagree := hmodeA ch hch i hi_lt srcU dstU (by omega) hdst_val b' hbb src_s dst_s
        (listSubSlice_len _ _ _ _ _) (listSubSlice_len _ _ _ _ _)
        (fun j hj => by rw [listSubSlice_len] at hj; rw [listSubSlice_get _ _ _ _ _ hj, hbs_eq])
        (fun y hy => by rw [listSubSlice_len] at hy; rw [listSubSlice_get _ _ _ _ _ hy, hbd_eq])
        c1 c2 dst' hcopy
      refine ⟨fun g hg => ?_, fun y hy hnot => ?_⟩
      · obtain ⟨-, hval⟩ := hw g hg
        have hoff_lt : (PD.layout c).off g < (PD.layout c).localLen := by
          have := dstSlot_lt PD c (recvRegion_subset PS PD t c (c t) (by rwa [← hsr])) (by omega : 0 < 1)
          simp only [dstSlot, Nat.zero_mul, Nat.zero_add, Nat.mul_one] at this; exact this
        have hslot_eq : dstSlot PD c e g = ch.1 * (PD.layout c).localLen + b'.dst_start.val + (PD.layout c).off g := by
          rw [hbd_eq]; rfl
        rw [hslot_eq, hagree _ hoff_lt, hval, hsrc_val]
      · rw [← hbd_eq, hagree y hy, hp y (fun g hg => by
            simpa [hbd_eq, hsrc_val] using hnot g hg), hbd_eq, listSubSlice_get _ _ _ _ _ hy]
    refine ⟨fun e he g hg => (hbatch_do e he).1 g hg, fun x hx => ?_⟩
    by_cases hlt : x < (PD.layout c).localLen * extra_count.val
    · have hloc_pos : 0 < (PD.layout c).localLen := by
        by_contra h0; simp only [not_lt, Nat.le_zero] at h0; rw [h0, Nat.zero_mul] at hlt; omega
      have he_lt : x / (PD.layout c).localLen < extra_count.val := by
        rw [Nat.div_lt_iff_lt_mul hloc_pos, Nat.mul_comm]; exact hlt
      have hy_lt : x % (PD.layout c).localLen < (PD.layout c).localLen := Nat.mod_lt x hloc_pos
      have hx_eq : x = (x / (PD.layout c).localLen) * (PD.layout c).localLen +
          x % (PD.layout c).localLen := by
        have := (Nat.div_add_mod x (PD.layout c).localLen).symm
        rw [Nat.mul_comm] at this; exact this
      rw [hx_eq]
      exact (hbatch_do (x / (PD.layout c).localLen) he_lt).2 _ hy_lt
        (fun g hg => by rw [← hx_eq]; exact hx _ he_lt g hg)
    · exact htail x (not_lt.mp hlt)
  · have hsrc_slice_fit : 0 + (PS.layout c).localLen ≤ src_buf.length := by
      simpa [hex1] using hsrcLen
    have hdst_slice_fit : 0 + (PD.layout c).localLen ≤ dstBefore.length := by
      simpa [hex1] using hdstLen
    let src_s := listSubSlice src_buf 0 (PS.layout c).localLen hsrc_slice_fit hmaxS
    let dst_s := listSubSlice dstBefore 0 (PD.layout c).localLen hdst_slice_fit hmaxD
    have hsrc_get : ∀ i < src_s.length, src_s.val[i]? = src_buf[i]? := fun i hi => by
      rw [listSubSlice_len] at hi
      have h := listSubSlice_get src_buf 0 (PS.layout c).localLen hsrc_slice_fit hmaxS hi
      simpa only [Nat.zero_add] using h
    have hdst_get : ∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]? := fun y hy => by
      rw [listSubSlice_len] at hy
      have h := listSubSlice_get dstBefore 0 (PD.layout c).localLen hdst_slice_fit hmaxD hy
      simpa only [Nat.zero_add] using h
    obtain ⟨b, hbb, splitOpt, hsel, hrest⟩ :=
      hslab hex1 src_s dst_s (by rw [listSubSlice_len]) (by rw [listSubSlice_len])
        (fun i hi => by
          rw [hsrc_get i (by rw [listSubSlice_len]; exact hi)]
          exact hsrcVal i (by simpa [hex1] using hi))
    have hopt_eq : splitOpt = some split0 :=
      core.result.Result.Ok.inj (result_ok_inj (hsel.symm.trans hsel0))
    subst hopt_eq
    obtain ⟨-, ax, hax, -, hreas⟩ := hrest split0 rfl
    obtain ⟨slabs, hcov, hout, hin⟩ := hmodeB b hbb ax hax
    let dstPrefix : List α := dstAfter.take (PD.layout c).localLen
    have hpre_get : ∀ x < (PD.layout c).localLen, dstPrefix[x]? = dstAfter[x]? := fun x hx => by
      simp [dstPrefix, hx]
    have hpre_out : ∀ x, (PD.layout c).localLen ≤ x → dstPrefix[x]? = none := fun x hx => by
      simp [dstPrefix, not_lt.mpr hx]
    have hdsts_out : ∀ x, (PD.layout c).localLen ≤ x → dst_s.val[x]? = none := fun x hx =>
      List.getElem?_eq_none (by rw [show dst_s.val.length = dst_s.length from rfl, listSubSlice_len]; exact hx)
    obtain ⟨hw, hp⟩ := hreas slabs dstPrefix hcov
      (fun x hx => by
        by_cases hlt : x < (PD.layout c).localLen
        · rw [hpre_get x hlt, hout x hlt hx, hdst_get x (by rw [listSubSlice_len]; exact hlt)]
        · rw [hpre_out x (not_lt.mp hlt), hdsts_out x (not_lt.mp hlt)])
      (fun s hs' first count base part h1 h2 h3 h4 h5 ssum sext dsum dext c1 c2 part' hs1 hs2 hc y hy => by
        have hsome : (dst_s.val[base.val + y]?).isSome := by
          rw [← h5 y hy]
          exact Option.isSome_iff_exists.mpr ⟨part.val[y]'(by simpa [Slice.length] using hy),
            List.getElem?_eq_getElem (by simpa [Slice.length] using hy)⟩
        have hlt_ds : base.val + y < dst_s.val.length := by
          by_contra hge
          rw [List.getElem?_eq_none (not_lt.mp hge)] at hsome
          cases hsome
        have hlen_ds : dst_s.val.length = (PD.layout c).localLen := listSubSlice_len _ _ _ _ _
        rw [hpre_get _ (by omega)]
        exact hin src_s dst_s (listSubSlice_len _ _ _ _ _) (listSubSlice_len _ _ _ _ _)
          hsrc_get hdst_get s hs' first count base part h1 h2 h3 h4 h5 ssum sext dsum dext
          c1 c2 part' hs1 hs2 hc y hy)
    refine ⟨fun e he g hg => ?_, fun x hx => ?_⟩
    · have he0 : e = 0 := by omega
      subst he0
      have hslot_lt : dstSlot PD c 0 g < (PD.layout c).localLen := by
        have := dstSlot_lt PD c (recvRegion_subset PS PD t c (c t) (by rwa [← hsr])) (by omega : 0 < 1)
        simpa [Nat.mul_one] using this
      rw [← hpre_get _ hslot_lt, hw g hg]
    · by_cases hlt : x < (PD.layout c).localLen
      · rw [← hpre_get x hlt, hp x (fun g hg => hx 0 (by omega) g hg),
          hdst_get x (by rw [listSubSlice_len]; exact hlt)]
      · exact htail x (not_lt.mp hlt)

/-- **`TransposeExecution.unpackFrom` out-of-place (`TransposePlanCore::unpack_views`).**
Composes `copy_self_region_regions` (step 1) followed by `transfer_region_regions` with
`skip_coord = some selfCoord` across all peers `j : Fin (PS.parts t)` (step 2), where every copy
runs under EITHER `Region::blocks` (`Serial::copy` or multi-batch / unsplit `Exec::copy`) OR
single-batch parallel `Exec::copy` slab-split (`select_slab_split` + `packed_walk_strides` +
`slab_walk` + `copy_region`). Proves that EVERY destination slot (both `< localLen * extra` and
tail `≥ localLen * extra`) equals `unpackFrom PS PD t h extra c hc (selfCopy PS src c) recvModel before`. -/
theorem unpack_from_views_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    (h : DecompChange PS PD t) (w : Equiv.Perm (Fin (n + 1)))
    (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count src_local_len dst_local_len : Std.Usize)
    (self_ranges : Slice AxisRange) (selfCoord : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment)
    (src : (Fin M → ℕ) → ℕ → α) (recvModel : Fin (recvLen PS PD t c extra_count.val) → α)
    (before : ℕ → α)
    (hstarts : starts self_ranges = List.ofFn (sendRegion PS PD t c (c t)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion PS PD t c (c t)).hi)
    (hszFit : (sendRegion PS PD t c (c t)).size ≤ Usize.max)
    (hsrcLoc : src_local_len.val = (PS.layout c).localLen)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).receive_len.val = recvSize PS PD t c j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t))
    (hsrcFit : (PS.layout c).localLen * extra_count.val ≤ Usize.max)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max) :
    (0 < extra_count.val →
      ∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧
        spU.val = (sendRegion PS PD t c (c t)).size) ∧
    (∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨ j.val = c t then
        peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = false ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_start.val = recvDisp PS PD t c j.val * extra_count.val ∧
          sl.segment_end.val = recvDisp PS PD t c j.val * extra_count.val +
            recvSize PS PD t c j.val * extra_count.val) ∧
    (∀ (src_buf recv_buf : List α) (dstBefore dstAfterSelf : List α)
       (dstBuf : Fin (PS.parts t + 1) → List α),
      dstBuf 0 = dstAfterSelf →
      (PS.layout c).localLen * extra_count.val ≤ src_buf.length →
      (∀ i < (PS.layout c).localLen * extra_count.val, src_buf[i]? = some (src c i)) →
      recvLen PS PD t c extra_count.val ≤ recv_buf.length →
      (∀ i : Fin (recvLen PS PD t c extra_count.val),
        ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val ≠ c t →
        recv_buf[(wireRecvEquiv PS PD t w c extra_count.val i).val]? = some (recvModel i)) →
      (PD.layout c).localLen * extra_count.val ≤ dstBefore.length →
      (∀ x < dstBefore.length, dstBefore[x]? = some (before x)) →
      (∀ j : Fin (PS.parts t), (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length) →
      (extra_count.val = 0 → dstAfterSelf = dstBefore) →
      (∀ spU, 0 < extra_count.val → region_spatial_len self_ranges = ok (.Ok spU) →
        (spU.val = 0 → dstAfterSelf = dstBefore) ∧
        (0 < spU.val →
          ∃ (selfInp : SelfCopyInputs n), selfInp.Valid PS PD t c ∧
            (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∃ chunks : List (ℕ × ℕ),
                CoversSlabs extra_count.val chunks ∧
                ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                  ∀ (src_batch dst_batch : Std.Usize),
                    src_batch.val = ch.1 + i → dst_batch.val = i →
                    ∀ b, batch_block_bounds src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len =
                      ok (.Ok b) →
                    ∀ (src_s dst_s : Slice α),
                      src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                      (∀ i < src_s.length, src_s.val[i]? = src_buf[b.src_start.val + i]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? =
                        dstBefore[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                      ∀ c1 c2 dst',
                        copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
                          selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
                          selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                        ∀ y < (PD.layout c).localLen,
                          dstAfterSelf[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
            ∨
            (extra_count.val = 1 ∧
              (∀ x, (PD.layout c).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                  ok (.Ok (some split)) ∧
              ∀ b, batch_block_bounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
                ok (.Ok b) →
              ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
              ∃ slabs : List (ℕ × ℕ),
                CoversSlabs ((sendRegion PS PD t c (c t)).ext ax) slabs ∧
                (∀ x < (PD.layout c).localLen,
                  x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  dstAfterSelf[x]? = dstBefore[x]?) ∧
                ∀ (src_s dst_s : Slice α),
                  src_s.length = (PS.layout c).localLen → dst_s.length = (PD.layout c).localLen →
                  (∀ i < src_s.length, src_s.val[i]? = src_buf[i]?) →
                  (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                  ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                    first.val = s.1 → count.val = s.2 →
                    base.val = split.dst_start.val + s.1 * split.slab.val →
                    part.length = s.2 * split.slab.val →
                    (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                    ∀ ssum sext dsum dext c1 c2 part',
                      slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                        selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                        ok (.Ok ssum, sext) →
                      slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                        selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                        ok (.Ok dsum, dext) →
                      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                        selfInp.sstride selfInp.sc false dsum.start dsum.run_stride selfInp.dstride
                        selfInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                      ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?)))) →
      (∀ j : Fin (PS.parts t),
        (peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none) →
          dstBuf j.succ = dstBuf j.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok (some sl)) →
          ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
            (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ chunks : List (ℕ × ℕ),
                CoversSlabs extra_count.val chunks ∧
                ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                  ∀ (src_batch dst_batch : Std.Usize),
                    src_batch.val = ch.1 + i → dst_batch.val = i →
                    ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                      dst_local_len = ok (.Ok b) →
                    ∀ (src_s dst_s : Slice α),
                      src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                      (∀ s < src_s.length, src_s.val[s]? = recv_buf[b.src_start.val + s]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? =
                        (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                      ∀ c1 c2 dst',
                        copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                          peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                          peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                          ok (.Ok (), c1, c2, dst') →
                        ∀ y < (PD.layout c).localLen,
                          (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
            ∨
            (extra_count.val = 1 ∧
              (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                  ok (.Ok (some split)) ∧
              ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                dst_local_len = ok (.Ok b) →
              ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                ok (.Ok pmax, pstride) →
              ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
              ∃ slabs : List (ℕ × ℕ),
                CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
                (∀ x < (PD.layout c).localLen,
                  x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∀ (src_s dst_s : Slice α),
                  src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                  (∀ s < src_s.length, src_s.val[s]? = recv_buf[b.src_start.val + s]?) →
                  (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                  ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                    first.val = s.1 → count.val = s.2 →
                    base.val = split.dst_start.val + s.1 * split.slab.val →
                    part.length = s.2 * split.slab.val →
                    (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                    ∀ ssum sext dsum dext c1 c2 part',
                      slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                        peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                        ok (.Ok ssum, sext) →
                      slab_walk peerInp.extent peerInp.stride peerInp.start
                        peerInp.outer_len peerInp.run_len peerInp.rs
                        peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                        peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                        peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                      ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
      (∀ slot < dstBefore.length, (dstBuf (Fin.last (PS.parts t)))[slot]? =
        some (unpackFrom PS PD t h extra_count.val c hc (selfCopy PS src c) recvModel before slot)) ∧
      (∀ slot, (PD.layout c).localLen * extra_count.val ≤ slot →
        (dstBuf (Fin.last (PS.parts t)))[slot]? = dstBefore[slot]?)) := by
  have hsr : sendRegion PS PD t c (c t) = recvRegion PS PD t c (c t) := by
    have h1 := sendRegion_of_recv PS PD t c (c t)
    rwa [Function.update_eq_self] at h1
  have hskip_iff : ∀ j : Fin (PS.parts t),
      (some selfCoord = some (peers j).coordinate) ↔ j.val = c t := fun j => by
    simp only [Option.some.injEq, eq_comm (a := selfCoord), (hpeers j).2.2]
  have hfitPeer : ∀ j : Fin (PS.parts t),
      recvDisp PS PD t c j.val * extra_count.val +
        recvSize PS PD t c j.val * extra_count.val ≤ Usize.max := fun j =>
    le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvFit
  have hselfAll := self_copy_final (inst := inst) PS PD t c extra_count
    src_local_len dst_local_len self_ranges src hstarts hends hszFit hsrcLoc hdstLoc
  have hstep2_ctl : ∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨ j.val = c t then
        peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = false ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_start.val = recvDisp PS PD t c j.val * extra_count.val ∧
          sl.segment_end.val = recvDisp PS PD t c j.val * extra_count.val +
            recvSize PS PD t c j.val * extra_count.val := fun j => by
    have hu := unpack_index_final (inst := inst) PS PD t w c j (peers j) (some selfCoord) none
      extra_count dst_local_len (hpeers j).1 (hpeers j).2.1 (by simp) hdstLoc
    dsimp only at hu
    by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨ j.val = c t
    · have hsk' : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨
          some selfCoord = some (peers j).coordinate := by simpa [hskip_iff j] using hsk
      rw [ite_eq_left hsk'] at hu; rw [ite_eq_left hsk]; exact hu
    · have hsk' : ¬ (extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨
          some selfCoord = some (peers j).coordinate) := by simpa [hskip_iff j] using hsk
      rw [ite_eq_right hsk', ite_eq_left (hfitPeer j)] at hu
      rw [ite_eq_right hsk]
      obtain ⟨sl, h1, h2, h3, h4, h5, -⟩ := hu
      exact ⟨sl, h1, h2, h3, h4, h5⟩
  refine ⟨fun hexPos => let ⟨spU, hspRun, hspVal, _⟩ := hselfAll hexPos; ⟨spU, hspRun, hspVal⟩,
    hstep2_ctl,
    fun src_buf recv_buf dstBefore dstAfterSelf dstBuf hbuf0 hsrcBufLen hsrcBufVal hrecvBufLen
      hrecvBufVal hdstBeforeLen hdstBeforeVal hbufLen hselfZero hselfRun hpeerSteps => ?_⟩
  by_cases h0 : extra_count.val = 0
  · have hself_eq : dstAfterSelf = dstBefore := hselfZero h0
    have hconst : ∀ j : Fin (PS.parts t), dstBuf j.succ = dstBuf j.castSucc := fun j => by
      have hnone := hstep2_ctl j; rw [ite_eq_left (Or.inl h0)] at hnone
      exact (hpeerSteps j).1 hnone
    have hfold := disjoint_pass_fold (fun _ _ => False) (fun _ => before 0)
      (fun _ _ _ _ hf => False.elim hf) dstBuf
      (fun j => ⟨fun _ hf => False.elim hf, fun _ _ => by rw [hconst j]⟩)
    refine ⟨fun slot hlen => ?_, fun slot _ => ?_⟩
    · rw [hfold.2 slot (fun _ hf => hf), hbuf0, hself_eq, hdstBeforeVal slot hlen]
      simp [unpackFrom, h0]
    · rw [hfold.2 slot (fun _ hf => hf), hbuf0, hself_eq]
  · have hexPos : 0 < extra_count.val := Nat.pos_of_ne_zero h0
    have hmaxD : (PD.layout c).localLen ≤ Usize.max :=
      le_trans (Nat.le_mul_of_pos_right _ hexPos) hdstFit
    obtain ⟨spU, hspRun, hspVal, -⟩ := hselfAll hexPos
    have hself_eff :
        (∀ e < extra_count.val, ∀ g ∈ (recvRegion PS PD t c (c t)).toSet,
          dstAfterSelf[dstSlot PD c e g]? = some (selfCopy PS src c e g)) ∧
        (∀ x, (∀ e < extra_count.val, ∀ g ∈ (recvRegion PS PD t c (c t)).toSet,
            x ≠ dstSlot PD c e g) →
          dstAfterSelf[x]? = dstBefore[x]?) := by
      by_cases hsz0 : (sendRegion PS PD t c (c t)).size = 0
      · have hself_eq := (hselfRun spU hexPos hspRun).1 (by rw [hspVal]; exact hsz0)
        refine ⟨fun e _ g hg => ?_, fun x _ => by rw [hself_eq]⟩
        rw [← hsr] at hg
        have := Region.payload_lt _ g hg; omega
      · have hpos : 0 < (sendRegion PS PD t c (c t)).size := Nat.pos_of_ne_zero hsz0
        obtain ⟨selfInp, hselfValid, hselfStep⟩ :=
          (hselfRun spU hexPos hspRun).2 (by rw [hspVal]; exact hpos)
        obtain ⟨hw, hp⟩ := self_copy_step_of_kernels (inst := inst) PS PD t c extra_count
          src_local_len dst_local_len self_ranges src src_buf dstBefore dstAfterSelf selfInp
          hstarts hends hszFit hsrcLoc hdstLoc hpos hexPos hsrcFit hdstFit hsrcBufLen hsrcBufVal
          hdstBeforeLen hselfValid hselfStep
        simpa [← hsr] using And.intro hw hp
    let owned (j : Fin (PS.parts t)) (x : ℕ) : Prop :=
      j.val ≠ c t ∧ ∃ e < extra_count.val, ∃ g ∈ (recvRegion PS PD t c j.val).toSet,
        x = dstSlot PD c e g
    let target (slot : ℕ) : α :=
      unpackFrom PS PD t h extra_count.val c hc (selfCopy PS src c) recvModel before slot
    have hdisj : ∀ j₁ j₂ : Fin (PS.parts t), j₁ ≠ j₂ → ∀ x, owned j₁ x → ¬ owned j₂ x :=
      fun j₁ j₂ hne x h1 h2 => recv_slot_peer_disjoint PS PD t h c hc extra_count.val hne h1.2 h2.2
    have hfold := disjoint_pass_fold owned target hdisj dstBuf (fun j => by
      by_cases hsk : recvSize PS PD t c j.val = 0 ∨ j.val = c t
      · have hnone := hstep2_ctl j
        rw [ite_eq_left (by rcases hsk with h1 | h2; exact Or.inr (Or.inl h1); exact Or.inr (Or.inr h2))] at hnone
        have heq := (hpeerSteps j).1 hnone
        refine ⟨fun x hx => ?_, fun x _ => by rw [heq]⟩
        rcases hsk with hsz0 | hself
        · obtain ⟨-, e, _, g, hg, -⟩ := hx
          have := Region.payload_lt _ g hg
          unfold recvSize at hsz0; omega
        · exact absurd hself hx.1
      · push Not at hsk
        obtain ⟨hsz_ne, hne_self⟩ := hsk
        have hpos : 0 < recvSize PS PD t c j.val := Nat.pos_of_ne_zero hsz_ne
        have hns : ¬ (extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨ j.val = c t) := by
          intro h1; rcases h1 with h1 | h1 | h1; exact h0 h1; exact hsz_ne h1; exact hne_self h1
        have hctl := hstep2_ctl j; rw [ite_eq_right hns] at hctl
        obtain ⟨sl, hslRun, -, hslLen, hslStart, -⟩ := hctl
        have hslFit : sl.segment_start.val + sl.spatial_len.val * extra_count.val ≤ Usize.max := by
          rw [hslStart, hslLen]; exact hfitPeer j
        have hsrcLen' : sl.segment_start.val + sl.spatial_len.val * extra_count.val ≤ recv_buf.length := by
          rw [hslStart, hslLen]
          exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvBufLen
        obtain ⟨peerInp, hpeerValid, hpeerStep⟩ := (hpeerSteps j).2 sl hslRun
        obtain ⟨hw, hp⟩ := unpack_peer_step_of_kernels (inst := inst) PS PD t w c j extra_count
          dst_local_len recv_buf peerInp (dstBuf j.castSucc) (dstBuf j.succ) sl hpos hmaxD
          hdstFit hdstLoc hslLen hslFit hsrcLen' (hbufLen j) hpeerValid hpeerStep
        refine ⟨fun x hx => ?_, fun x hnx => hp x (fun e he g hg hxeq => hnx ⟨hne_self, e, he, g, hg, hxeq⟩)⟩
        obtain ⟨-, e, he, g, hg, rfl⟩ := hx
        rw [hw e he g hg]
        have hidx := wireRecvEquiv_unpackIndex PS PD t w c extra_count.val j ⟨e, he⟩ hg
        have hidx_eq : sl.segment_start.val + e * sl.spatial_len.val +
            (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) =
            (wireRecvEquiv PS PD t w c extra_count.val
              (unpackIndex PS PD t c extra_count.val j ⟨e, he⟩ g hg)).val := by
          rw [hslStart, hslLen, hidx]; rfl
        have hpeer_ne : ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm
            (unpackIndex PS PD t c extra_count.val j ⟨e, he⟩ g hg)).1.val ≠ c t := by
          have hpe : ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm
              (unpackIndex PS PD t c extra_count.val j ⟨e, he⟩ g hg)).1 = j := by
            rw [unpackIndex_eq]
            exact congrArg Sigma.fst (PeerSlot.peerEquiv_symm_index (size := recvSize PS PD t c) _)
          rw [hpe]; exact hne_self
        rw [hidx_eq, hrecvBufVal _ hpeer_ne]
        have hlt : dstSlot PD c e g < (PD.layout c).localLen * extra_count.val :=
          dstSlot_lt PD c (recvRegion_subset PS PD t c j.val hg) he
        have hwr := unpackSlot_writer PS PD t h c hc extra_count.val j hg ⟨e, he⟩ hlt
        dsimp only [target, unpackFrom]
        rw [dite_eq_left hlt]
        have hval_eq :
            (let w := unpackWriter PS PD t h c hc extra_count.val (dstSlot PD c e g) hlt
             if w.1.val = c t then selfCopy PS src c w.2.1.val w.2.2
             else recvModel (unpackIndex PS PD t c extra_count.val w.1 w.2.1 w.2.2
               (unpackWriter_spec PS PD t h c hc extra_count.val (dstSlot PD c e g) hlt).1)) =
            recvModel (unpackIndex PS PD t c extra_count.val j ⟨e, he⟩ g hg) := by
          generalize_proofs hspec
          revert hspec
          rw [hwr]
          intro _
          simp [hne_self]
        rw [hval_eq])
    have htail : ∀ slot, (PD.layout c).localLen * extra_count.val ≤ slot →
        (dstBuf (Fin.last (PS.parts t)))[slot]? = dstBefore[slot]? := fun slot hge => by
      have hno : ∀ j : Fin (PS.parts t), ¬ owned j slot := by
        rintro j ⟨-, e, he, g, hg, rfl⟩
        exact absurd (dstSlot_lt PD c (recvRegion_subset PS PD t c j.val hg) he) (not_lt.mpr hge)
      rw [hfold.2 slot hno, hbuf0, hself_eff.2 slot (fun e he g hg hxeq =>
        absurd (by rw [hxeq]; exact dstSlot_lt PD c (recvRegion_subset PS PD t c (c t) hg) he)
          (not_lt.mpr hge))]
    refine ⟨fun slot hlen => ?_, htail⟩
    by_cases hlt : slot < (PD.layout c).localLen * extra_count.val
    · obtain ⟨hg, hslot⟩ := unpackWriter_spec PS PD t h c hc extra_count.val slot hlt
      set wr := unpackWriter PS PD t h c hc extra_count.val slot hlt
      by_cases hself : wr.1.val = c t
      · have hno : ∀ j : Fin (PS.parts t), ¬ owned j slot := by
          rintro j ⟨hne, e', he', g', hg', heq⟩
          rw [hslot] at heq
          have h1 := recvRegion_subset PS PD t c wr.1.val hg
          have h2 := recvRegion_subset PS PD t c j.val hg'
          obtain ⟨rfl, rfl⟩ := dstSlot_inj PD c h1 h2 heq
          have hj : j = wr.1 := ((recvRegion_existsUnique PS PD t h c hc wr.2.2).mp h1).unique hg' hg
          exact hne (by rw [hj, hself])
        rw [hfold.2 slot hno, hbuf0, hslot, hself_eff.1 wr.2.1.val wr.2.1.isLt wr.2.2 (by rwa [← hself])]
        dsimp only [unpackFrom]
        rw [← hslot, dite_eq_left hlt]
        simp only [wr, hself, ↓reduceIte]
      · exact hfold.1 wr.1 slot ⟨hself, wr.2.1.val, wr.2.1.isLt, wr.2.2, hg, hslot⟩
    · rw [htail slot (not_lt.mp hlt), hdstBeforeVal slot hlen]
      dsimp only [unpackFrom]
      rw [dite_eq_right hlt]

/-- Shared multi-peer in-place unpack theorem for `TransposePlanCore::unpack_in_place` parameterized
by `sendModel : ℕ → α` (instantiated with `sendBuffer` for `unpack_from_in_place_final` and with
`d.send` for `setting_unpack_in_place_final`). Covers BOTH `Serial`/multi-batch `Region::blocks`
and single-batch parallel `Exec::copy` slab-split. -/
theorem unpack_in_place_loop_refines (PS PD : Pencil (n + 1) M) (t : Fin M)
    (h : DecompChange PS PD t) (w : Equiv.Perm (Fin (n + 1)))
    (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count dst_local_len : Std.Usize) (selfCoord : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment)
    (sendModel : ℕ → α) (selfFn : ℕ → (Fin (n + 1) → ℕ) → α)
    (recvModel : Fin (recvLen PS PD t c extra_count.val) → α) (before : ℕ → α)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).send_len.val = sendSize PS PD t c j.val ∧
      (peers j).send_displacement.val = sendDisp PS PD t c j.val ∧
      (peers j).receive_len.val = recvSize PS PD t c j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t))
    (hselfFn : ∀ e (he : e < extra_count.val), ∀ g (hg : g ∈ (sendRegion PS PD t c (c t)).toSet),
      selfFn e g = sendModel (PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t c)
        ⟨⟨c t, valid_of_change h hc t⟩, ⟨e, he⟩, ⟨_, Region.payload_lt _ g hg⟩⟩).val)
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hsendFit : sendLen PS PD t c extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max) :
    (∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 then
        peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = decide (j.val = c t) ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_start.val =
            (if j.val = c t then sendDisp PS PD t c j.val else recvDisp PS PD t c j.val) *
              extra_count.val) ∧
    (∀ (send_buf recv_buf : List α) (dstBuf : Fin (PS.parts t + 1) → List α),
      sendLen PS PD t c extra_count.val ≤ send_buf.length →
      (∀ i : Fin (sendLen PS PD t c extra_count.val),
        send_buf[(wireSendEquiv PS PD t w c extra_count.val i).val]? = some (sendModel i.val)) →
      recvLen PS PD t c extra_count.val ≤ recv_buf.length →
      (∀ i : Fin (recvLen PS PD t c extra_count.val),
        ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val ≠ c t →
        recv_buf[(wireRecvEquiv PS PD t w c extra_count.val i).val]? = some (recvModel i)) →
      (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some (before x)) →
      (∀ j : Fin (PS.parts t), (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length) →
      (∀ j : Fin (PS.parts t),
        (peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none) →
          dstBuf j.succ = dstBuf j.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok (some sl)) →
          let src_eff := if sl.use_send_source then send_buf else recv_buf
          ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
            (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ chunks : List (ℕ × ℕ),
                CoversSlabs extra_count.val chunks ∧
                ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                  ∀ (src_batch dst_batch : Std.Usize),
                    src_batch.val = ch.1 + i → dst_batch.val = i →
                    ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                      dst_local_len = ok (.Ok b) →
                    ∀ (src_s dst_s : Slice α),
                      src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                      (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? =
                        (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                      ∀ c1 c2 dst',
                        copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                          peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                          peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                          ok (.Ok (), c1, c2, dst') →
                        ∀ y < (PD.layout c).localLen,
                          (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
            ∨
            (extra_count.val = 1 ∧
              (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                  ok (.Ok (some split)) ∧
              ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                dst_local_len = ok (.Ok b) →
              ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                ok (.Ok pmax, pstride) →
              ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
              ∃ slabs : List (ℕ × ℕ),
                CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
                (∀ x < (PD.layout c).localLen,
                  x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∀ (src_s dst_s : Slice α),
                  src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                  (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                  (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                  ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                    first.val = s.1 → count.val = s.2 →
                    base.val = split.dst_start.val + s.1 * split.slab.val →
                    part.length = s.2 * split.slab.val →
                    (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                    ∀ ssum sext dsum dext c1 c2 part',
                      slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                        peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                        ok (.Ok ssum, sext) →
                      slab_walk peerInp.extent peerInp.stride peerInp.start
                        peerInp.outer_len peerInp.run_len peerInp.rs
                        peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                        peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                        peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                      ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
      (∀ slot < (dstBuf 0).length, (dstBuf (Fin.last (PS.parts t)))[slot]? =
        some (unpackFrom PS PD t h extra_count.val c hc selfFn recvModel before slot)) ∧
      (∀ slot, (PD.layout c).localLen * extra_count.val ≤ slot →
        (dstBuf (Fin.last (PS.parts t)))[slot]? = (dstBuf 0)[slot]?)) := by
  have hct : c t < PS.parts t := valid_of_change h hc t
  have hsr : sendRegion PS PD t c (c t) = recvRegion PS PD t c (c t) := by
    have h1 := sendRegion_of_recv PS PD t c (c t)
    rwa [Function.update_eq_self] at h1
  have hsz_self : recvSize PS PD t c (c t) = sendSize PS PD t c (c t) := by
    unfold recvSize sendSize; rw [hsr]
  have hself_iff : ∀ j : Fin (PS.parts t),
      (some selfCoord = some (peers j).coordinate) ↔ j.val = c t := fun j => by
    simp only [Option.some.injEq, eq_comm (a := selfCoord), (hpeers j).2.2.2.2]
  have hctl : ∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 then
        peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = decide (j.val = c t) ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_start.val =
            (if j.val = c t then sendDisp PS PD t c j.val else recvDisp PS PD t c j.val) *
              extra_count.val := fun j => by
    have hs := peer_transfer_slice_spec (peers j) false none (some selfCoord) extra_count
    dsimp only at hs
    simp only [Bool.false_eq_true, ↓reduceIte, false_or, and_true, (hpeers j).2.2.1] at hs
    have hdisp : (if some selfCoord = some (peers j).coordinate
        then (peers j).send_displacement.val else (peers j).receive_displacement.val) =
        if j.val = c t then sendDisp PS PD t c j.val else recvDisp PS PD t c j.val := by
      by_cases hjs : j.val = c t
      · rw [ite_eq_left hjs, ite_eq_left ((hself_iff j).mpr hjs), (hpeers j).2.1]
      · rw [ite_eq_right hjs, ite_eq_right (fun h1 => hjs ((hself_iff j).mp h1)), (hpeers j).2.2.2.1]
    have hfit : (if j.val = c t then sendDisp PS PD t c j.val else recvDisp PS PD t c j.val) *
        extra_count.val + recvSize PS PD t c j.val * extra_count.val ≤ Usize.max := by
      by_cases hjs : j.val = c t
      · rw [ite_eq_left hjs, hjs, hsz_self]
        exact le_trans (send_peer_seg_le_sendLen PS PD t c extra_count.val ⟨c t, hct⟩) hsendFit
      · rw [ite_eq_right hjs]
        exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvFit
    by_cases hsk : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0
    · have hsk' : extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨
          none = some (peers j).coordinate := by
        rcases hsk with h1 | h1; exact Or.inl h1; exact Or.inr (Or.inl h1)
      rw [ite_eq_left hsk'] at hs; rw [ite_eq_left hsk]; exact hs
    · have hsk' : ¬ (extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 ∨
          none = some (peers j).coordinate) := by
        intro h1; rcases h1 with h1 | h1 | h1
        · exact hsk (Or.inl h1)
        · exact hsk (Or.inr h1)
        · cases h1
      rw [ite_eq_right hsk', hdisp, ite_eq_left hfit] at hs
      rw [ite_eq_right hsk]
      obtain ⟨sl, h1, h2, h3, h4, -⟩ := hs
      refine ⟨sl, h1, ?_, h3, h4⟩
      rw [h2]; exact decide_eq_decide.mpr (hself_iff j)
  refine ⟨hctl, fun send_buf recv_buf dstBuf hsendBufLen hsendBufVal hrecvBufLen hrecvBufVal
      hbuf0 hbufLen hpeerSteps => ?_⟩
  by_cases h0 : extra_count.val = 0
  · have hconst : ∀ j : Fin (PS.parts t), dstBuf j.succ = dstBuf j.castSucc := fun j => by
      have hnone := hctl j; rw [ite_eq_left (Or.inl h0)] at hnone
      exact (hpeerSteps j).1 hnone
    have hfold := disjoint_pass_fold (fun _ _ => False) (fun _ => before 0)
      (fun _ _ _ _ hf => False.elim hf) dstBuf
      (fun j => ⟨fun _ hf => False.elim hf, fun _ _ => by rw [hconst j]⟩)
    refine ⟨fun slot hlen => ?_, fun slot _ => hfold.2 slot (fun _ hf => hf)⟩
    rw [hfold.2 slot (fun _ hf => hf), hbuf0 slot hlen]
    simp [unpackFrom, h0]
  · have hexPos : 0 < extra_count.val := Nat.pos_of_ne_zero h0
    have hmaxD : (PD.layout c).localLen ≤ Usize.max :=
      le_trans (Nat.le_mul_of_pos_right _ hexPos) hdstFit
    have hres := unpack_peer_fold_step h c hc extra_count.val selfFn recvModel before dstBuf hbuf0 (fun j => by
      by_cases hsz0 : recvSize PS PD t c j.val = 0
      · have hnone := hctl j; rw [ite_eq_left (Or.inr hsz0)] at hnone
        have heq := (hpeerSteps j).1 hnone
        refine ⟨fun e _ g hg => ?_, fun x _ => by rw [heq]⟩
        have := Region.payload_lt _ g hg; unfold recvSize at hsz0; omega
      · have hpos : 0 < recvSize PS PD t c j.val := Nat.pos_of_ne_zero hsz0
        have hns : ¬ (extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0) := by
          intro h1; rcases h1 with h1 | h1; exact h0 h1; exact hsz0 h1
        have hc' := hctl j; rw [ite_eq_right hns] at hc'
        obtain ⟨sl, hslRun, huse, hslLen, hslStart⟩ := hc'
        let src_eff := if sl.use_send_source then send_buf else recv_buf
        have hslFit : sl.segment_start.val + sl.spatial_len.val * extra_count.val ≤ Usize.max := by
          rw [hslStart, hslLen]
          by_cases hjs : j.val = c t
          · rw [ite_eq_left hjs, hjs, hsz_self]
            exact le_trans (send_peer_seg_le_sendLen PS PD t c extra_count.val ⟨c t, hct⟩) hsendFit
          · rw [ite_eq_right hjs]
            exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvFit
        have hsrcLen' : sl.segment_start.val + sl.spatial_len.val * extra_count.val ≤ src_eff.length := by
          rw [hslStart, hslLen]
          by_cases hjs : j.val = c t
          · have huseT : sl.use_send_source = true := by rw [huse]; simp [hjs]
            simp only [src_eff, huseT, ↓reduceIte, hjs, hsz_self]
            exact le_trans (send_peer_seg_le_sendLen PS PD t c extra_count.val ⟨c t, hct⟩) hsendBufLen
          · have huseF : sl.use_send_source = false := by rw [huse]; simp [hjs]
            simp only [src_eff, huseF, Bool.false_eq_true, ↓reduceIte, hjs]
            exact le_trans (recv_peer_seg_le_recvLen PS PD t c extra_count.val j) hrecvBufLen
        obtain ⟨peerInp, hpeerValid, hpeerStep⟩ := (hpeerSteps j).2 sl hslRun
        obtain ⟨hw, hp⟩ := unpack_peer_step_of_kernels (inst := inst) PS PD t w c j extra_count
          dst_local_len src_eff peerInp (dstBuf j.castSucc) (dstBuf j.succ) sl hpos hmaxD
          hdstFit hdstLoc hslLen hslFit hsrcLen' (hbufLen j) hpeerValid hpeerStep
        refine ⟨fun e he g hg => ?_, hp⟩
        rw [hw e he g hg]
        by_cases hjs : j.val = c t
        · rw [ite_eq_left hjs]
          have huseT : sl.use_send_source = true := by rw [huse]; simp [hjs]
          simp only [src_eff, huseT, ↓reduceIte]
          have hg_send : g ∈ (sendRegion PS PD t c (c t)).toSet := by rw [hsr, ← hjs]; exact hg
          let i := PeerSlot.peerEquiv (PS.parts t) extra_count.val (sendSize PS PD t c)
            ⟨⟨c t, hct⟩, ⟨e, he⟩, ⟨(sendRegion PS PD t c (c t)).payload g, Region.payload_lt _ g hg_send⟩⟩
          have hidx_eq : sl.segment_start.val + e * sl.spatial_len.val +
              (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) =
              (wireSendEquiv PS PD t w c extra_count.val i).val := by
            rw [hslStart, hslLen, ite_eq_left hjs, hjs, hsz_self, ← hsr]
            rw [wireSendEquiv_peerEquiv]
            dsimp only [sendSegStart]
            congr 1
            exact (wireSlot_payload w (sendRegion PS PD t c (c t)) hg_send).symm
          rw [hidx_eq, hsendBufVal i, hselfFn e he g hg_send]
        · rw [ite_eq_right hjs]
          have huseF : sl.use_send_source = false := by rw [huse]; simp [hjs]
          simp only [src_eff, huseF, Bool.false_eq_true, ↓reduceIte]
          have hidx := wireRecvEquiv_unpackIndex PS PD t w c extra_count.val j ⟨e, he⟩ hg
          have hidx_eq : sl.segment_start.val + e * sl.spatial_len.val +
              (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) =
              (wireRecvEquiv PS PD t w c extra_count.val
                (unpackIndex PS PD t c extra_count.val j ⟨e, he⟩ g hg)).val := by
            rw [hslStart, hslLen, ite_eq_right hjs, hidx]; rfl
          have hpeer_ne : ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm
              (unpackIndex PS PD t c extra_count.val j ⟨e, he⟩ g hg)).1.val ≠ c t := by
            have hpe : ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm
                (unpackIndex PS PD t c extra_count.val j ⟨e, he⟩ g hg)).1 = j := by
              rw [unpackIndex_eq]
              exact congrArg Sigma.fst (PeerSlot.peerEquiv_symm_index (size := recvSize PS PD t c) _)
            rw [hpe]; exact hjs
          rw [hidx_eq, hrecvBufVal _ hpeer_ne])
    exact ⟨hres.2.2, hres.2.1⟩

/-- **`TransposeExecution.unpackFrom` in-place (`TransposePlanCore::unpack_in_place`).**
Runs `transfer_region_regions` with `skip_coord = none` and `packed_self = some (selfCoord, send)`
across all peers `j : Fin (PS.parts t)` under BOTH `Serial`/multi-batch `Region::blocks` and
single-batch parallel `Exec::copy` slab-split. Proves every slot (active and tail) equals
`unpackFrom PS PD t h extra c hc (selfPacked PS PD t extra src c hct) recvModel before`. -/
theorem unpack_from_in_place_final (PS PD : Pencil (n + 1) M) (t : Fin M)
    (h : DecompChange PS PD t) (w : Equiv.Perm (Fin (n + 1)))
    (c : Fin M → ℕ) (hc : PD.Valid c)
    (extra_count dst_local_len : Std.Usize) (selfCoord : Std.Usize)
    (peers : Fin (PS.parts t) → PeerSegment)
    (src : (Fin M → ℕ) → ℕ → α) (recvModel : Fin (recvLen PS PD t c extra_count.val) → α)
    (before : ℕ → α)
    (hdstLoc : dst_local_len.val = (PD.layout c).localLen)
    (hpeers : ∀ j : Fin (PS.parts t),
      (peers j).send_len.val = sendSize PS PD t c j.val ∧
      (peers j).send_displacement.val = sendDisp PS PD t c j.val ∧
      (peers j).receive_len.val = recvSize PS PD t c j.val ∧
      (peers j).receive_displacement.val = recvDisp PS PD t c j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = c t))
    (hdstFit : (PD.layout c).localLen * extra_count.val ≤ Usize.max)
    (hsendFit : sendLen PS PD t c extra_count.val ≤ Usize.max)
    (hrecvFit : recvLen PS PD t c extra_count.val ≤ Usize.max) :
    (∀ j : Fin (PS.parts t),
      if extra_count.val = 0 ∨ recvSize PS PD t c j.val = 0 then
        peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = decide (j.val = c t) ∧
          sl.spatial_len.val = recvSize PS PD t c j.val ∧
          sl.segment_start.val =
            (if j.val = c t then sendDisp PS PD t c j.val else recvDisp PS PD t c j.val) *
              extra_count.val) ∧
    (∀ (send_buf recv_buf : List α) (dstBuf : Fin (PS.parts t + 1) → List α),
      sendLen PS PD t c extra_count.val ≤ send_buf.length →
      (∀ i : Fin (sendLen PS PD t c extra_count.val),
        send_buf[(wireSendEquiv PS PD t w c extra_count.val i).val]? =
          some (sendBuffer PS PD t c extra_count.val src i)) →
      recvLen PS PD t c extra_count.val ≤ recv_buf.length →
      (∀ i : Fin (recvLen PS PD t c extra_count.val),
        ((PeerSlot.peerEquiv (PS.parts t) extra_count.val (recvSize PS PD t c)).symm i).1.val ≠ c t →
        recv_buf[(wireRecvEquiv PS PD t w c extra_count.val i).val]? = some (recvModel i)) →
      (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some (before x)) →
      (∀ j : Fin (PS.parts t), (PD.layout c).localLen * extra_count.val ≤ (dstBuf j.castSucc).length) →
      (∀ j : Fin (PS.parts t),
        (peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none) →
          dstBuf j.succ = dstBuf j.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok (some sl)) →
          let src_eff := if sl.use_send_source then send_buf else recv_buf
          ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid PS PD t w c j ∧
            (((∀ x, (PD.layout c).localLen * extra_count.val ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ chunks : List (ℕ × ℕ),
                CoversSlabs extra_count.val chunks ∧
                ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                  ∀ (src_batch dst_batch : Std.Usize),
                    src_batch.val = ch.1 + i → dst_batch.val = i →
                    ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                      dst_local_len = ok (.Ok b) →
                    ∀ (src_s dst_s : Slice α),
                      src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                      (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? =
                        (dstBuf j.castSucc)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]?) →
                      ∀ c1 c2 dst',
                        copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                          peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                          peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                          ok (.Ok (), c1, c2, dst') →
                        ∀ y < (PD.layout c).localLen,
                          (dstBuf j.succ)[ch.1 * (PD.layout c).localLen + b.dst_start.val + y]? = dst'.val[y]?)
            ∨
            (extra_count.val = 1 ∧
              (∀ x, (PD.layout c).localLen ≤ x → (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                  ok (.Ok (some split)) ∧
              ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                dst_local_len = ok (.Ok b) →
              ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                ok (.Ok pmax, pstride) →
              ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
              ∃ slabs : List (ℕ × ℕ),
                CoversSlabs ((permuteRegion w (recvRegion PS PD t c j.val)).ext ax) slabs ∧
                (∀ x < (PD.layout c).localLen,
                  x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∀ (src_s dst_s : Slice α),
                  src_s.length = sl.spatial_len.val → dst_s.length = (PD.layout c).localLen →
                  (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                  (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                  ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                    first.val = s.1 → count.val = s.2 →
                    base.val = split.dst_start.val + s.1 * split.slab.val →
                    part.length = s.2 * split.slab.val →
                    (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                    ∀ ssum sext dsum dext c1 c2 part',
                      slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                        peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                        ok (.Ok ssum, sext) →
                      slab_walk peerInp.extent peerInp.stride peerInp.start
                        peerInp.outer_len peerInp.run_len peerInp.rs
                        peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                        peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                        peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                      ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
      (∀ slot < (dstBuf 0).length, (dstBuf (Fin.last (PS.parts t)))[slot]? =
        some (unpackFrom PS PD t h extra_count.val c hc
          (selfPacked PS PD t extra_count.val src c (valid_of_change h hc t)) recvModel before slot)) ∧
      (∀ slot, (PD.layout c).localLen * extra_count.val ≤ slot →
        (dstBuf (Fin.last (PS.parts t)))[slot]? = (dstBuf 0)[slot]?)) := by
  let sendModel : ℕ → α := fun x =>
    if hx : x < sendLen PS PD t c extra_count.val then
      sendBuffer PS PD t c extra_count.val src ⟨x, hx⟩
    else src c 0
  have hloop := unpack_in_place_loop_refines (inst := inst) PS PD t h w c hc extra_count
    dst_local_len selfCoord peers sendModel
    (selfPacked PS PD t extra_count.val src c (valid_of_change h hc t)) recvModel before
    hdstLoc hpeers
    (fun e he g hg => by
      dsimp only [selfPacked, sendModel]
      split_ifs with h1 h2
      · rfl
      · exact absurd (Fin.isLt _) h2
      · exact absurd ⟨he, hg⟩ h1
      · exact absurd ⟨he, hg⟩ h1)
    hdstFit hsendFit hrecvFit
  refine ⟨hloop.1, fun send_buf recv_buf dstBuf hsLen hsVal hrLen hrVal h0 hbLen hsteps =>
    hloop.2 send_buf recv_buf dstBuf hsLen (fun i => by simpa [sendModel, i.isLt] using hsVal i)
      hrLen hrVal h0 hbLen hsteps⟩

/-- **`TransposeExecution.Setting.unpack` out-of-place (`TransposePlanCore::unpack_views`).**
When `T.inPlace = false`, `active` is unchanged (`(T.unpack r d).active = d.active`), and
`unpack_views` (both `Serial`/multi-batch `Region::blocks` and single-batch `Exec::copy` slab-split)
writes `(T.unpack r d).storage` at every slot (active and tail) while leaving `source`, `send`, and
`receive` unchanged. -/
theorem setting_unpack_views_final (T : Setting (n + 1) M k) (r : Fin k) (d : Buffers α)
    (hinPlace : T.inPlace = false) (w : Equiv.Perm (Fin (n + 1)))
    (extra_count src_local_len dst_local_len : Std.Usize)
    (self_ranges : Slice AxisRange) (selfCoord : Std.Usize)
    (peers : Fin (T.source.parts T.axis) → PeerSegment)
    (hex : extra_count.val = T.extra)
    (hstarts : starts self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).lo)
    (hends : ends self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).hi)
    (hszFit : (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size ≤ Usize.max)
    (hsrcLoc : src_local_len.val = (T.source.layout (T.coords r)).localLen)
    (hdstLoc : dst_local_len.val = (T.destination.layout (T.coords r)).localLen)
    (hpeers : ∀ j : Fin (T.source.parts T.axis),
      (peers j).receive_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
      (peers j).receive_displacement.val = recvDisp T.source T.destination T.axis (T.coords r) j.val ∧
      ((peers j).coordinate = selfCoord ↔ j.val = T.coords r T.axis))
    (hsrcFit : (T.source.layout (T.coords r)).localLen * T.extra ≤ Usize.max)
    (hdstFit : (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max)
    (hrecvFit : recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max) :
    (T.unpack r d).active = d.active ∧
    (T.unpack r d).source = d.source ∧
    (T.unpack r d).send = d.send ∧
    (T.unpack r d).receive = d.receive ∧
    (0 < T.extra →
      ∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧
        spU.val = (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size) ∧
    (∀ j : Fin (T.source.parts T.axis),
      if T.extra = 0 ∨ recvSize T.source T.destination T.axis (T.coords r) j.val = 0 ∨
          j.val = T.coords r T.axis then
        peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none)
      else
        ∃ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count =
            ok (.Ok (some sl)) ∧
          sl.use_send_source = false ∧
          sl.spatial_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
          sl.segment_start.val = recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra ∧
          sl.segment_end.val = recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
            recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra) ∧
    (∀ (src_buf recv_buf : List α) (dstBefore dstAfterSelf : List α)
       (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
      dstBuf 0 = dstAfterSelf →
      (T.source.layout (T.coords r)).localLen * T.extra ≤ src_buf.length →
      (∀ i < (T.source.layout (T.coords r)).localLen * T.extra, src_buf[i]? = some (d.source i)) →
      recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ recv_buf.length →
      (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
        ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
          (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
        recv_buf[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
          some (d.receive i.val)) →
      (T.destination.layout (T.coords r)).localLen * T.extra ≤ dstBefore.length →
      (∀ x < dstBefore.length, dstBefore[x]? = some (d.storage x)) →
      (∀ j : Fin (T.source.parts T.axis),
        (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
      (T.extra = 0 → dstAfterSelf = dstBefore) →
      (∀ spU, 0 < T.extra → region_spatial_len self_ranges = ok (.Ok spU) →
        (spU.val = 0 → dstAfterSelf = dstBefore) ∧
        (0 < spU.val →
          ∃ (selfInp : SelfCopyInputs n), selfInp.Valid T.source T.destination T.axis (T.coords r) ∧
            (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∃ chunks : List (ℕ × ℕ),
                CoversSlabs T.extra chunks ∧
                ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                  ∀ (src_batch dst_batch : Std.Usize),
                    src_batch.val = ch.1 + i → dst_batch.val = i →
                    ∀ b, batch_block_bounds src_batch 0#usize src_local_len dst_batch 0#usize dst_local_len =
                      ok (.Ok b) →
                    ∀ (src_s dst_s : Slice α),
                      src_s.length = (T.source.layout (T.coords r)).localLen →
                      dst_s.length = (T.destination.layout (T.coords r)).localLen →
                      (∀ i < src_s.length, src_s.val[i]? = src_buf[b.src_start.val + i]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? =
                        dstBefore[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]?) →
                      ∀ c1 c2 dst',
                        copy_region inst selfInp.extent selfInp.outer_len false selfInp.sstart selfInp.srs
                          selfInp.sstride selfInp.sc false selfInp.dstart selfInp.drs selfInp.dstride
                          selfInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                        ∀ y < (T.destination.layout (T.coords r)).localLen,
                          dstAfterSelf[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]? = dst'.val[y]?)
            ∨
            (T.extra = 1 ∧
              (∀ x, (T.destination.layout (T.coords r)).localLen ≤ x → dstAfterSelf[x]? = dstBefore[x]?) ∧
              ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                  ok (.Ok (some split)) ∧
              ∀ b, batch_block_bounds 0#usize 0#usize src_local_len 0#usize 0#usize dst_local_len =
                ok (.Ok b) →
              ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
              ∃ slabs : List (ℕ × ℕ),
                CoversSlabs ((sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).ext ax) slabs ∧
                (∀ x < (T.destination.layout (T.coords r)).localLen,
                  x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  dstAfterSelf[x]? = dstBefore[x]?) ∧
                ∀ (src_s dst_s : Slice α),
                  src_s.length = (T.source.layout (T.coords r)).localLen →
                  dst_s.length = (T.destination.layout (T.coords r)).localLen →
                  (∀ i < src_s.length, src_s.val[i]? = src_buf[i]?) →
                  (∀ y < dst_s.length, dst_s.val[y]? = dstBefore[y]?) →
                  ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                    first.val = s.1 → count.val = s.2 →
                    base.val = split.dst_start.val + s.1 * split.slab.val →
                    part.length = s.2 * split.slab.val →
                    (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                    ∀ ssum sext dsum dext c1 c2 part',
                      slab_walk selfInp.extent selfInp.sstride selfInp.sstart selfInp.outer_len
                        selfInp.run_len selfInp.srs selfInp.smax split.axis first count 0#usize =
                        ok (.Ok ssum, sext) →
                      slab_walk selfInp.extent selfInp.dstride selfInp.dstart selfInp.outer_len
                        selfInp.run_len selfInp.drs selfInp.dmax split.axis first count base =
                        ok (.Ok dsum, dext) →
                      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                        selfInp.sstride selfInp.sc false dsum.start dsum.run_stride selfInp.dstride
                        selfInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                      ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?)))) →
      (∀ j : Fin (T.source.parts T.axis),
        (peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok none) →
          dstBuf j.succ = dstBuf j.castSucc) ∧
        (∀ sl, peer_transfer_slice (peers j) false (some selfCoord) none extra_count = ok (.Ok (some sl)) →
          ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
            (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ chunks : List (ℕ × ℕ),
                CoversSlabs T.extra chunks ∧
                ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                  ∀ (src_batch dst_batch : Std.Usize),
                    src_batch.val = ch.1 + i → dst_batch.val = i →
                    ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                      dst_local_len = ok (.Ok b) →
                    ∀ (src_s dst_s : Slice α),
                      src_s.length = sl.spatial_len.val →
                      dst_s.length = (T.destination.layout (T.coords r)).localLen →
                      (∀ s < src_s.length, src_s.val[s]? = recv_buf[b.src_start.val + s]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? =
                        (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]?) →
                      ∀ c1 c2 dst',
                        copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                          peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                          peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                          ok (.Ok (), c1, c2, dst') →
                        ∀ y < (T.destination.layout (T.coords r)).localLen,
                          (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]? = dst'.val[y]?)
            ∨
            (T.extra = 1 ∧
              (∀ x, (T.destination.layout (T.coords r)).localLen ≤ x →
                (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
              ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                  ok (.Ok (some split)) ∧
              ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                dst_local_len = ok (.Ok b) →
              ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                ok (.Ok pmax, pstride) →
              ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
              ∃ slabs : List (ℕ × ℕ),
                CoversSlabs ((permuteRegion w (recvRegion T.source T.destination T.axis (T.coords r) j.val)).ext ax) slabs ∧
                (∀ x < (T.destination.layout (T.coords r)).localLen,
                  x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                  (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                ∀ (src_s dst_s : Slice α),
                  src_s.length = sl.spatial_len.val →
                  dst_s.length = (T.destination.layout (T.coords r)).localLen →
                  (∀ s < src_s.length, src_s.val[s]? = recv_buf[b.src_start.val + s]?) →
                  (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                  ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                    first.val = s.1 → count.val = s.2 →
                    base.val = split.dst_start.val + s.1 * split.slab.val →
                    part.length = s.2 * split.slab.val →
                    (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                    ∀ ssum sext dsum dext c1 c2 part',
                      slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                        peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                        ok (.Ok ssum, sext) →
                      slab_walk peerInp.extent peerInp.stride peerInp.start
                        peerInp.outer_len peerInp.run_len peerInp.rs
                        peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                      copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                        peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                        peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                      ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
      (∀ slot < dstBefore.length, (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
        some ((T.unpack r d).storage slot)) ∧
      (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
        (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = dstBefore[slot]?)) := by
  have hself_eq : T.self r d = selfCopy T.source (fun _ => d.source) (T.coords r) := by
    funext e g; simp [Setting.self, hinPlace, selfCopy, selfCopyValue]
  have hu := unpack_from_views_final (inst := inst) T.source T.destination T.axis T.change w
    (T.coords r) (T.valid r) extra_count src_local_len dst_local_len self_ranges selfCoord peers
    (fun _ => d.source) (fun i => d.receive i.val) d.storage hstarts hends hszFit
    hsrcLoc hdstLoc hpeers (by rwa [hex]) (by rwa [hex]) (by rwa [hex])
  refine ⟨by simp [Setting.unpack, hinPlace], rfl, rfl, rfl, fun hexT => hu.1 (by rwa [hex]), ?_, ?_⟩
  · intro j; simpa only [hex] using hu.2.1 j
  · intro src_buf recv_buf dstBefore dstAfterSelf dstBuf h0 hsLen hsVal hrLen hrVal hdLen hdVal
      hbLen hselfZero hselfRun hpeerSteps
    have hrVal' : ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) extra_count.val),
        ((PeerSlot.peerEquiv (T.source.parts T.axis) extra_count.val
          (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
        recv_buf[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) extra_count.val i).val]? =
          some (d.receive i.val) := fun i hne => by
      have hi : i.val < recvLen T.source T.destination T.axis (T.coords r) T.extra := by
        rw [← hex]; exact i.isLt
      rw [wireRecvEquiv_val_congr T.source T.destination T.axis w (T.coords r) hex i ⟨i.val, hi⟩ rfl]
      exact hrVal ⟨i.val, hi⟩ (by
        rw [← recvPeer_symm_congr T.source T.destination T.axis (T.coords r) hex i ⟨i.val, hi⟩ rfl]
        exact hne)
    obtain ⟨hvals, htail⟩ := hu.2.2 src_buf recv_buf dstBefore dstAfterSelf dstBuf h0
      (by rwa [hex]) (by simpa only [hex] using hsVal)
      (by rwa [hex]) hrVal'
      (by rwa [hex]) hdVal (by simpa only [hex] using hbLen)
      (by simpa only [hex] using hselfZero) (by simpa only [hex] using hselfRun)
      (by simpa only [hex] using hpeerSteps)
    refine ⟨fun slot hlen => ?_, fun slot hge => htail slot (by rwa [hex])⟩
    dsimp only [Setting.unpack]
    rw [hself_eq, ← unpackFrom_congr_extra T.source T.destination T.axis T.change (T.coords r)
      (T.valid r) _ d.receive d.storage hex slot]
    exact hvals slot hlen

/-- **`TransposeExecution.Setting.unpack` in-place (`TransposePlanCore::timed_finish_in_place`).**
Staged cleanly on `ArrayControlKernel.begin_write` (`begin_in_place_write`):
1. On a poisoned state (`state = .Poisoned`), `begin_write` returns `Err Poisoned` before any
   unpack or buffer binding runs.
2. On a valid state (`state = .Valid i` with `i.val < count.val`), `begin_write` returns
   `Ok .Poisoned`, whose active view is `layoutActive .Poisoned = none = (T.unpack r d).active`,
   and ONLY inside that branch does `unpack_in_place` (`peer_transfer_slice` + `batch_block_bounds`
   + `copy_region`, and for single-batch `Exec::copy` `select_slab_split` + `packed_walk_strides`
   + `slab_walk`) run across all peers to write `(T.unpack r d).storage` at every slot (active and
   tail). -/
theorem setting_unpack_in_place_final (T : Setting (n + 1) M k) (r : Fin k) (d : Buffers α)
    (hinPlace : T.inPlace = true) (state : LayoutState) (count : Std.Usize)
    (hstate : ∀ i, state = .Valid i → i.val < count.val) :
    ∃ bw, begin_write state count = ok bw ∧
      (∀ e, bw = .Err e → e = .Poisoned ∧ state = .Poisoned) ∧
      (∀ next, bw = .Ok next →
        next = .Poisoned ∧
        layoutActive next = (T.unpack r d).active ∧
        (T.unpack r d).source = d.source ∧
        (T.unpack r d).send = d.send ∧
        (T.unpack r d).receive = d.receive ∧
        ∀ (w : Equiv.Perm (Fin (n + 1))) (extra_count dst_local_len selfCoord : Std.Usize)
          (peers : Fin (T.source.parts T.axis) → PeerSegment),
          extra_count.val = T.extra →
          dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
          (∀ j : Fin (T.source.parts T.axis),
            (peers j).send_len.val = sendSize T.source T.destination T.axis (T.coords r) j.val ∧
            (peers j).send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) j.val ∧
            (peers j).receive_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
            (peers j).receive_displacement.val = recvDisp T.source T.destination T.axis (T.coords r) j.val ∧
            ((peers j).coordinate = selfCoord ↔ j.val = T.coords r T.axis)) →
          (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
          sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
          recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
          (∀ j : Fin (T.source.parts T.axis),
            if T.extra = 0 ∨ recvSize T.source T.destination T.axis (T.coords r) j.val = 0 then
              peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none)
            else
              ∃ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count =
                  ok (.Ok (some sl)) ∧
                sl.use_send_source = decide (j.val = T.coords r T.axis) ∧
                sl.spatial_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
                sl.segment_start.val =
                  (if j.val = T.coords r T.axis then
                      sendDisp T.source T.destination T.axis (T.coords r) j.val
                    else recvDisp T.source T.destination T.axis (T.coords r) j.val) * T.extra) ∧
          (∀ (send_buf recv_buf : List α) (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
            sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ send_buf.length →
            (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
              send_buf[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                some (d.send i.val)) →
            recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ recv_buf.length →
            (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
              ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
              recv_buf[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                some (d.receive i.val)) →
            (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some (d.storage x)) →
            (∀ j : Fin (T.source.parts T.axis),
              (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
            (∀ j : Fin (T.source.parts T.axis),
              (peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok none) →
                dstBuf j.succ = dstBuf j.castSucc) ∧
              (∀ sl, peer_transfer_slice (peers j) false none (some selfCoord) extra_count = ok (.Ok (some sl)) →
                let src_eff := if sl.use_send_source then send_buf else recv_buf
                ∃ (peerInp : UnpackPeerInputs n), peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                  (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ chunks : List (ℕ × ℕ),
                      CoversSlabs T.extra chunks ∧
                      ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                        ∀ (src_batch dst_batch : Std.Usize),
                          src_batch.val = ch.1 + i → dst_batch.val = i →
                          ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch 0#usize
                            dst_local_len = ok (.Ok b) →
                          ∀ (src_s dst_s : Slice α),
                            src_s.length = sl.spatial_len.val →
                            dst_s.length = (T.destination.layout (T.coords r)).localLen →
                            (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                            (∀ y < dst_s.length, dst_s.val[y]? =
                              (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]?) →
                            ∀ c1 c2 dst',
                              copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                                peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                                peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                                ok (.Ok (), c1, c2, dst') →
                              ∀ y < (T.destination.layout (T.coords r)).localLen,
                                (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]? = dst'.val[y]?)
                  ∨
                  (T.extra = 1 ∧
                    (∀ x, (T.destination.layout (T.coords r)).localLen ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ split, select_slab_split peerInp.extent peerInp.stride peerInp.start =
                        ok (.Ok (some split)) ∧
                    ∀ b, batch_block_bounds 0#usize sl.segment_start sl.spatial_len 0#usize 0#usize
                      dst_local_len = ok (.Ok b) →
                    ∀ pmax pstride, packed_walk_strides peerInp.extent peerInp.pstride_buf =
                      ok (.Ok pmax, pstride) →
                    ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
                    ∃ slabs : List (ℕ × ℕ),
                      CoversSlabs ((permuteRegion w (recvRegion T.source T.destination T.axis (T.coords r) j.val)).ext ax) slabs ∧
                      (∀ x < (T.destination.layout (T.coords r)).localLen,
                        x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                        (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                      ∀ (src_s dst_s : Slice α),
                        src_s.length = sl.spatial_len.val →
                        dst_s.length = (T.destination.layout (T.coords r)).localLen →
                        (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                        (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                        ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                          first.val = s.1 → count.val = s.2 →
                          base.val = split.dst_start.val + s.1 * split.slab.val →
                          part.length = s.2 * split.slab.val →
                          (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                          ∀ ssum sext dsum dext c1 c2 part',
                            slab_walk peerInp.extent pstride 0#usize peerInp.outer_len
                              peerInp.run_len 1#usize pmax split.axis first count 0#usize =
                              ok (.Ok ssum, sext) →
                            slab_walk peerInp.extent peerInp.stride peerInp.start
                              peerInp.outer_len peerInp.run_len peerInp.rs
                              peerInp.max_off split.axis first count base = ok (.Ok dsum, dext) →
                            copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride pstride
                              peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                              peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
            (∀ slot < (dstBuf 0).length, (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
              some ((T.unpack r d).storage slot)) ∧
            (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
              (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = (dstBuf 0)[slot]?))) := by
  refine ⟨_, begin_write_eq state count, ?_, ?_⟩
  · intro e he
    cases state with
    | Poisoned =>
      simp only [core.result.Result.Err.injEq] at he
      exact ⟨he.symm, rfl⟩
    | Valid i =>
      simp [hstate i rfl] at he
  · intro next hnext
    have hnext_eq : next = .Poisoned := by
      cases state with
      | Poisoned => simp at hnext
      | Valid i =>
        simp only [hstate i rfl, ite_true, core.result.Result.Ok.injEq] at hnext
        exact hnext.symm
    subst hnext_eq
    refine ⟨rfl, by simp [layoutActive, Setting.unpack, hinPlace], rfl, rfl, rfl, ?_⟩
    intro w extra_count dst_local_len selfCoord peers hex hdstLoc hpeers
      hdstFit hsendFit hrecvFit
    have hloop := unpack_in_place_loop_refines (inst := inst) T.source T.destination T.axis
      T.change w (T.coords r) (T.valid r) extra_count dst_local_len selfCoord peers d.send
      (T.self r d) (fun i => d.receive i.val) d.storage hdstLoc hpeers
      (fun e he g hg => by
        have he' : e < T.extra := by rwa [← hex]
        dsimp only [Setting.self]
        rw [ite_eq_left hinPlace, dite_eq_left ⟨he', hg⟩]
        exact congrArg d.send (peerEquiv_val_congr hex.symm ⟨T.coords r T.axis, T.onGrid r⟩
          ⟨e, he'⟩ ⟨e, he⟩ rfl _))
      (by rwa [hex]) (by rwa [hex]) (by rwa [hex])
    refine ⟨fun j => by simpa only [hex] using hloop.1 j, ?_⟩
    intro send_buf recv_buf dstBuf hsLen hsVal hrLen hrVal h0 hbLen hsteps
    have hsVal' : ∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) extra_count.val),
        send_buf[(wireSendEquiv T.source T.destination T.axis w (T.coords r) extra_count.val i).val]? =
          some (d.send i.val) := fun i => by
      have hi : i.val < sendLen T.source T.destination T.axis (T.coords r) T.extra := by
        rw [← hex]; exact i.isLt
      rw [wireSendEquiv_val_congr T.source T.destination T.axis w (T.coords r) hex i ⟨i.val, hi⟩ rfl]
      exact hsVal ⟨i.val, hi⟩
    have hrVal' : ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) extra_count.val),
        ((PeerSlot.peerEquiv (T.source.parts T.axis) extra_count.val
          (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
        recv_buf[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) extra_count.val i).val]? =
          some (d.receive i.val) := fun i hne => by
      have hi : i.val < recvLen T.source T.destination T.axis (T.coords r) T.extra := by
        rw [← hex]; exact i.isLt
      rw [wireRecvEquiv_val_congr T.source T.destination T.axis w (T.coords r) hex i ⟨i.val, hi⟩ rfl]
      exact hrVal ⟨i.val, hi⟩ (by
        rw [← recvPeer_symm_congr T.source T.destination T.axis (T.coords r) hex i ⟨i.val, hi⟩ rfl]
        exact hne)
    obtain ⟨hvals, htail⟩ := hloop.2 send_buf recv_buf dstBuf
      (by rwa [hex]) hsVal' (by rwa [hex]) hrVal'
      h0 (by simpa only [hex] using hbLen) (by simpa only [hex] using hsteps)
    refine ⟨fun slot hlen => ?_, fun slot hge => htail slot (by rwa [hex])⟩
    dsimp only [Setting.unpack]
    rw [← unpackFrom_congr_extra T.source T.destination T.axis T.change (T.coords r)
      (T.valid r) _ d.receive d.storage hex slot]
    exact hvals slot hlen

end FullUnpack

end PencilSpec.Impl.Array.Transpose.ExecutionSteps
