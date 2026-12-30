import Aeneas
import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Regions
import PencilSpec.Impl.Array.Transpose.RegionBounds

/-! Refinement of the workspace and count kernels of `transpose_kernel.rs` to
`TransposePreflight`: `requirements_step` and `workspace_requirements` (`requirementsStep`,
`requirements`), `ensure_workspace` (`ensureWorkspace`), the cache-aware `exchange_requirements`,
`peer_counts` (`peerChecks`) and the count fill `fill_exchange_counts`. Every kernel returns an
outer `ok` on all inputs (or on the stated lengths) and both `usize` widths. -/
namespace PencilSpec.Impl.Array.Transpose.PreflightCounts

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Algorithm.Array.TransposePreflight
open Transpose.Regions Transpose.Shared Transpose.RegionBounds

/-! ## Encodings -/

/-- The model segment of a `PeerSegment`. -/
def segModel (s : PeerSegment) : PeerSpatialSegment :=
  ⟨s.send_len.val, s.receive_len.val, s.send_displacement.val, s.receive_displacement.val⟩

/-- The public error of a kernel error: `kernel_error`, read in the model's names. `none` for the
variants that `kernel_error` maps to `unreachable!`. -/
def errModel : TransposeKernelError → Option TransposePreflightError
  | .CountOverflow => some .countOverflow
  | .PreparationFailed => some .preparationFailed
  | .SourceLayoutMismatch => some .sourceLayoutMismatch
  | .DestinationLayoutMismatch => some .destinationLayoutMismatch
  | .ExtraShapeMismatch => some .extraShapeMismatch
  | .WorkspaceTooSmall a b c d => some (.workspaceTooSmall a.val b.val c.val d.val)
  | _ => none

/-- A kernel result read as a model result through `f` and `errModel`. -/
def resModel {α β : Type} (f : α → β) : core.result.Result α TransposeKernelError →
    Option (Except TransposePreflightError β)
  | .Ok a => some (.ok (f a))
  | .Err e => (errModel e).map .error

/-- `None` of the requirement fold is `CountOverflow`. -/
def countOr {α : Type} : Option α → Except TransposePreflightError α
  | some a => .ok a
  | none => .error .countOverflow

/-- The transport of a `check_displacement` flag. -/
def modeOf (checkDisplacement : Bool) : TransportMode :=
  if checkDisplacement then .allToAllv else .pointToPoint

lemma modeOf_eq (chk : Bool) : (modeOf chk = .allToAllv) = (chk = true) := by
  cases chk <;> simp [modeOf]

/-! ## `requirements_step` and `workspace_requirements` -/

private lemma count_ok (count disp cmax : Std.Usize) (chk : Bool) :
    checked_mpi_count count disp chk cmax =
      ok (match checkedCount Usize.max cmax.val (modeOf chk) count.val disp.val with
        | some _ => .Ok count
        | none => .Err .CountOverflow) := by
  have h := checked_mpi_count_final count disp cmax (modeOf chk)
  have e : decide (modeOf chk = TransportMode.allToAllv) = chk := by cases chk <;> rfl
  rwa [e] at h

private lemma checkedMul_usize (a b : Std.Usize) :
    checkedMul Usize.max a.val b.val = if a.val * b.val ≤ Usize.max then some (a.val * b.val)
      else none := rfl

theorem requirements_step_spec (sendTotal recvTotal : Std.Usize) (seg : PeerSegment)
    (batch cmax : Std.Usize) (chk : Bool) :
    ∃ res, requirements_step sendTotal recvTotal seg batch chk cmax = ok res ∧
      resModel (fun p => (p.1.val, p.2.val)) res = some (countOr
        (requirementsStep Usize.max cmax.val (modeOf chk) batch.val (sendTotal.val, recvTotal.val)
          (segModel seg))) := by
  obtain ⟨scaled, hrun, hok, hvalues, herr⟩ := peer_scaled_spec seg.send_len seg.receive_len
    seg.send_displacement seg.receive_displacement batch
  unfold requirements_step
  rw [hrun]
  simp only [bind_ok]
  cases scaled with
  | Err e =>
    obtain rfl := herr e rfl
    have hnot : ¬ (seg.send_len.val * batch.val ≤ Usize.max ∧
        seg.receive_len.val * batch.val ≤ Usize.max ∧
        seg.send_displacement.val * batch.val ≤ Usize.max ∧
        seg.receive_displacement.val * batch.val ≤ Usize.max) := fun h => by
      obtain ⟨v, hv⟩ := hok.mpr h; cases hv
    refine ⟨.Err .CountOverflow, by
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_⟩
    simp only [resModel, errModel, Option.map_some]
    unfold requirementsStep
    simp only [segModel, checkedMul_usize]
    split_ifs <;> simp_all [countOr]
  | Ok v =>
    obtain ⟨sc, rc, sd, rd⟩ := v
    obtain ⟨hsc, hrc, hsd, hrd⟩ := hvalues sc rc sd rd rfl
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, count_ok]
    unfold requirementsStep
    simp only [segModel, checkedMul_usize, ← hsc, ← hrc, ← hsd, ← hrd, usize_val_le_max,
      ite_true, Option.bind_eq_bind, Option.bind_some]
    cases h5 : checkedCount Usize.max cmax.val (modeOf chk) sc.val sd.val
    · refine ⟨.Err .CountOverflow, by
        simp [h5, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_⟩
      simp [resModel, errModel, countOr]
    cases h6 : checkedCount Usize.max cmax.val (modeOf chk) rc.val rd.val
    · refine ⟨.Err .CountOverflow, by
        simp [h5, h6, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual],
        ?_⟩
      simp [resModel, errModel, countOr]
    have hs := Usize.checked_add_bv_spec sendTotal sc
    have hr := Usize.checked_add_bv_spec recvTotal rc
    simp only [Option.bind_some]
    cases hsa : Usize.checked_add sendTotal sc <;> rw [hsa] at hs
    · refine ⟨.Err .CountOverflow, by simp [h5, h6, hsa, lift], ?_⟩
      simp [resModel, errModel, countOr, checkedAdd, Nat.not_le.mpr hs]
    rename_i s
    cases hra : Usize.checked_add recvTotal rc <;> rw [hra] at hr
    · refine ⟨.Err .CountOverflow, by simp [h5, h6, hsa, hra, lift], ?_⟩
      simp [resModel, errModel, countOr, checkedAdd, hs.1, Nat.not_le.mpr hr]
    rename_i r
    refine ⟨.Ok (s, r), by simp [h5, h6, hsa, hra, lift], ?_⟩
    simp [resModel, countOr, checkedAdd, hs.1, hr.1, hs.2.1, hr.2.1]

/-- The requirements of the peers from `i` on, starting from the running totals. -/
private def reqFrom (segs : Slice PeerSegment) (cmax : ℕ) (mode : TransportMode) (batch : ℕ)
    (acc : ℕ × ℕ) (i : ℕ) : Option (ℕ × ℕ) :=
  ((segs.val.map segModel).drop i).foldlM (requirementsStep Usize.max cmax mode batch) acc

private lemma reqFrom_step (segs : Slice PeerSegment) (cmax : ℕ) (mode : TransportMode)
    (batch : ℕ) (acc : ℕ × ℕ) (i : ℕ) (hi : i < segs.length) :
    reqFrom segs cmax mode batch acc i =
      (requirementsStep Usize.max cmax mode batch acc (segModel segs.val[i])).bind
        fun next => reqFrom segs cmax mode batch next (i + 1) := by
  unfold reqFrom
  rw [List.drop_eq_getElem_cons (by simpa [Slice.length] using hi)]
  simp [List.foldlM_cons]

theorem workspace_requirements_spec (segs : Slice PeerSegment) (batch cmax : Std.Usize)
    (chk : Bool) :
    ∃ res, workspace_requirements segs batch chk cmax = ok res ∧
      resModel (fun p => (p.1.val, p.2.val)) res = some (countOr
        (requirements Usize.max cmax.val (modeOf chk) (segs.val.map segModel) batch.val)) := by
  have whole : requirements Usize.max cmax.val (modeOf chk) (segs.val.map segModel) batch.val =
      reqFrom segs cmax.val (modeOf chk) batch.val (0, 0) 0 := by simp [requirements, reqFrom]
  rw [whole]
  apply wp_spec_to_exists
  wp_slice_loop' workspace_requirements workspace_requirements_loop
    body workspace_requirements_loop.body
    measure (fun st : Std.Usize × Std.Usize × Std.Usize => segs.length - st.2.2.val)
    inv (fun st : Std.Usize × Std.Usize × Std.Usize => st.2.2.val ≤ segs.length ∧
      reqFrom segs cmax.val (modeOf chk) batch.val (st.1.val, st.2.1.val) st.2.2.val =
        reqFrom segs cmax.val (modeOf chk) batch.val (0, 0) 0)
    as ⟨sendAcc, recvAcc, i⟩ ⟨hi, hinv⟩ if hlt | hge
  · wp_idx segs i as x rfl
    obtain ⟨res, hres, hmodel⟩ := requirements_step_spec sendAcc recvAcc segs.val[i.val] batch
      cmax chk
    rw [hres]
    simp only [bind_ok]
    rw [reqFrom_step _ _ _ _ _ _ hlt] at hinv
    cases res with
    | Err e =>
      have hstep : requirementsStep Usize.max cmax.val (modeOf chk) batch.val
          (sendAcc.val, recvAcc.val) (segModel segs.val[i.val]) = none := by
        cases h : requirementsStep Usize.max cmax.val (modeOf chk) batch.val
          (sendAcc.val, recvAcc.val) (segModel segs.val[i.val])
        · rfl
        · rw [h] at hmodel; cases e <;> simp [resModel, errModel, countOr] at hmodel
      rw [hstep] at hinv hmodel
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
      rw [← hinv]
      simpa [countOr] using hmodel
    | Ok v =>
      obtain ⟨a, b⟩ := v
      have hstep : requirementsStep Usize.max cmax.val (modeOf chk) batch.val
          (sendAcc.val, recvAcc.val) (segModel segs.val[i.val]) = some (a.val, b.val) := by
        cases h : requirementsStep Usize.max cmax.val (modeOf chk) batch.val
          (sendAcc.val, recvAcc.val) (segModel segs.val[i.val])
        · rw [h] at hmodel; simp [resModel, countOr] at hmodel
        · rw [h] at hmodel; simp [resModel, countOr] at hmodel; rw [hmodel]
      rw [hstep] at hinv
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      wp_step_i segs i as j hj
      simp only [WP.spec_ok]
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [hj]; simpa using hinv
  · simp only [WP.spec_ok]
    rw [← hinv]
    have : (segs.val.map segModel).drop i.val = [] :=
      List.drop_of_length_le (by simpa [Slice.length] using hge)
    simp [reqFrom, this, resModel, countOr]
  · exact ⟨by simp, by simp⟩

/-! ## `ensure_workspace` and `exchange_requirements` -/

theorem ensure_workspace_spec (sendReq sendLen recvReq recvLen : Std.Usize)
    (ws : WorkspaceLengths) (hs : ws.sendLen = sendLen.val) (hr : ws.recvLen = recvLen.val) :
    ∃ res, ensure_workspace sendReq sendLen recvReq recvLen = ok res ∧
      resModel (fun _ => ()) res = some (ensureWorkspace (sendReq.val, recvReq.val) ws) := by
  unfold ensure_workspace ensureWorkspace
  simp only [hs, hr]
  by_cases h1 : sendLen.val < sendReq.val
  · exact ⟨.Err (.WorkspaceTooSmall sendReq sendLen recvReq recvLen),
      by simp [show sendLen < sendReq from h1], by simp [resModel, errModel, h1]⟩
  by_cases h2 : recvLen.val < recvReq.val
  · exact ⟨.Err (.WorkspaceTooSmall sendReq sendLen recvReq recvLen),
      by simp [show ¬ sendLen < sendReq from h1, show recvLen < recvReq from h2],
      by simp [resModel, errModel, h2]⟩
  exact ⟨.Ok (), by simp [show ¬ sendLen < sendReq from h1, show ¬ recvLen < recvReq from h2],
    by simp [resModel, h1, h2]⟩

/-- The model key of an `ExchangeKey`: extra count, source and destination storage lengths. -/
def keyModel (k : ExchangeKey) : ℕ × ℕ × ℕ :=
  (k.extra_count.val, k.source_len.val, k.destination_len.val)

/-- The requirements of `prepare_common` before the count vectors are reset: the cached key's
lengths on a hit, the computed requirements otherwise, each after the workspace check. -/
def requirementsModel (c : Common) : Except TransposePreflightError (ℕ × ℕ) :=
  if c.cached = some (c.batch, c.sourceLen, c.destinationLen) then
    (ensureWorkspace (c.sourceLen, c.destinationLen) c.workspace).map fun _ =>
      (c.sourceLen, c.destinationLen)
  else match requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
    | none => .error .countOverflow
    | some req => (ensureWorkspace req c.workspace).map fun _ => req

lemma cache_hit_eq (cached : Option ExchangeKey) (key : ExchangeKey) :
    cache_hit cached key = ok (decide (cached.map keyModel = some (keyModel key))) := by
  unfold cache_hit
  cases cached with
  | none => simp
  | some old =>
    simp only [Option.map_some, Option.some.injEq, keyModel, Prod.mk.injEq]
    by_cases e1 : old.extra_count = key.extra_count <;>
    by_cases e2 : old.source_len = key.source_len <;>
    by_cases e3 : old.destination_len = key.destination_len <;>
    simp_all [usize_eq_iff]

theorem exchange_requirements_spec (cached : Option ExchangeKey) (key : ExchangeKey)
    (segs : Slice PeerSegment) (chk : Bool) (cmax wsSend wsRecv : Std.Usize) (c : Common)
    (hmax : c.usizeMax = Usize.max) (hcmax : c.countMax = cmax.val) (hmode : c.mode = modeOf chk)
    (hpeers : c.peers.map (·.seg) = segs.val.map segModel)
    (hkey : (c.batch, c.sourceLen, c.destinationLen) = keyModel key)
    (hcached : c.cached = cached.map keyModel)
    (hs : c.workspace.sendLen = wsSend.val) (hr : c.workspace.recvLen = wsRecv.val) :
    ∃ res, exchange_requirements cached key segs chk cmax wsSend wsRecv = ok res ∧
      resModel (fun r => (r.send_len.val, r.receive_len.val)) res = some (requirementsModel c) ∧
      ∀ r, res = .Ok r → (r.cached = true ↔
        c.cached = some (c.batch, c.sourceLen, c.destinationLen)) := by
  unfold requirementsModel
  rw [hcached, hkey]
  simp only [keyModel, Prod.mk.injEq] at hkey
  obtain ⟨hb, hsl, hdl⟩ := hkey
  unfold exchange_requirements
  rw [cache_hit_eq]
  simp only [bind_ok]
  by_cases hit : cached.map keyModel = some (keyModel key)
  · rw [ite_eq_left hit]
    obtain ⟨res, hres, hm⟩ := ensure_workspace_spec key.source_len wsSend key.destination_len
      wsRecv c.workspace hs hr
    cases res with
    | Ok u =>
      refine ⟨.Ok ⟨key.source_len, key.destination_len, true⟩,
        by simp [hit, hres, core.result.Result.Insts.CoreOpsTry.branch], ?_,
        fun r h => by cases h; simpa [keyModel] using hit⟩
      simp only [resModel] at hm ⊢
      cases h : ensureWorkspace (key.source_len.val, key.destination_len.val) c.workspace <;>
        simp_all [Except.map]
    | Err e =>
      refine ⟨.Err e, by simp [hit, hres, core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_,
        fun r h => by cases h⟩
      simp only [resModel] at hm ⊢
      cases h : ensureWorkspace (key.source_len.val, key.destination_len.val) c.workspace <;>
        simp_all [Except.map]
  · rw [ite_eq_right hit]
    obtain ⟨req, hreq, hmreq⟩ := workspace_requirements_spec segs key.extra_count cmax chk
    rw [hmax, hcmax, hmode, hpeers, hb]
    cases req with
    | Err e =>
      refine ⟨.Err e, by simp [hit, hreq, core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_,
        fun r h => by cases h⟩
      simp only [resModel] at hmreq ⊢
      cases h : requirements Usize.max cmax.val (modeOf chk) (segs.val.map segModel)
        key.extra_count.val <;> simp_all [countOr]
    | Ok v =>
      obtain ⟨sl, rl⟩ := v
      have hreqv : requirements Usize.max cmax.val (modeOf chk) (segs.val.map segModel)
          key.extra_count.val = some (sl.val, rl.val) := by
        cases h : requirements Usize.max cmax.val (modeOf chk) (segs.val.map segModel)
          key.extra_count.val <;> simp_all [resModel, countOr]
      obtain ⟨res, hres, hm⟩ := ensure_workspace_spec sl wsSend rl wsRecv c.workspace hs hr
      rw [hreqv]
      cases res with
      | Ok u =>
        refine ⟨.Ok ⟨sl, rl, false⟩, by simp [hit, hreq, hres,
          core.result.Result.Insts.CoreOpsTry.branch], ?_, fun r h => by
            cases h; simpa [keyModel] using hit⟩
        simp only [resModel] at hm ⊢
        cases h : ensureWorkspace (sl.val, rl.val) c.workspace <;> simp_all [Except.map]
      | Err e =>
        refine ⟨.Err e, by simp [hit, hreq, hres, core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_,
          fun r h => by cases h⟩
        simp only [resModel] at hm ⊢
        cases h : ensureWorkspace (sl.val, rl.val) c.workspace <;> simp_all [Except.map]

/-! ## `peer_counts` -/

/-- The model peer of a segment, with `ok` the verdict of its region checks. -/
def peerModel (ok : Bool) (s : PeerSegment) : PlanPeerDescriptor :=
  ⟨s.rank.val, s.coordinate.val, segModel s, ok⟩

/-- What `peer_counts` returns: the scaled counts and displacements, within the count limit. -/
def ScaledOf (seg : PeerSegment) (batch cmax : ℕ) (chk : Bool)
    (q : Std.Usize × Std.Usize × Std.Usize × Std.Usize) : Prop :=
  q.1.val = seg.send_len.val * batch ∧ q.2.1.val = seg.receive_len.val * batch ∧
    q.2.2.1.val = seg.send_displacement.val * batch ∧
    q.2.2.2.val = seg.receive_displacement.val * batch ∧ q.1.val ≤ cmax ∧ q.2.1.val ≤ cmax ∧
    (chk = true → q.2.2.1.val ≤ cmax ∧ q.2.2.2.val ≤ cmax)

private lemma checkedCount_some {cmax count disp : ℕ} {mode : TransportMode} {v : ℕ}
    (h : checkedCount Usize.max cmax mode count disp = some v) :
    count ≤ cmax ∧ (mode = .allToAllv → disp ≤ cmax) ∧ count + disp ≤ Usize.max := by
  unfold checkedCount checkedAdd at h
  by_cases h1 : count > cmax
  · simp [h1] at h
  by_cases h2 : mode = .allToAllv ∧ disp > cmax
  · simp [h1, h2] at h
  by_cases h3 : count + disp ≤ Usize.max
  · exact ⟨by omega, fun hm => by by_contra hc; exact h2 ⟨hm, by omega⟩, h3⟩
  · simp [h1, h2, h3] at h

theorem peer_counts_spec (seg : PeerSegment) (batch peerCount extent cmax sreq rreq : Std.Usize)
    (chk ok' : Bool) :
    ∃ res, peer_counts seg batch peerCount extent chk cmax sreq rreq = ok res ∧
      resModel (fun _ => ()) res = some (peerChecks Usize.max cmax.val (modeOf chk) extent.val
        batch.val peerCount.val (sreq.val, rreq.val) (peerModel ok' seg)) ∧
      ∀ q, res = .Ok q → ScaledOf seg batch.val cmax.val chk q := by
  unfold peer_counts peerChecks
  simp only [peerModel]
  by_cases hrank : peerCount.val ≤ seg.rank.val
  · refine ⟨.Err .PreparationFailed, by simp [show seg.rank >= peerCount from hrank], ?_,
      fun q h => by cases h⟩
    simp [resModel, errModel, hrank]
  by_cases hcoord : extent.val ≤ seg.coordinate.val
  · refine ⟨.Err .PreparationFailed, by
      simp [show ¬ seg.rank >= peerCount from hrank, show seg.coordinate >= extent from hcoord],
      ?_, fun q h => by cases h⟩
    simp [resModel, errModel, hcoord]
  have hpre : ¬ (seg.rank.val ≥ peerCount.val ∨ seg.coordinate.val ≥ extent.val) := by omega
  simp only [show ¬ seg.rank >= peerCount from hrank, show ¬ seg.coordinate >= extent from hcoord,
    ite_false, hpre]
  obtain ⟨scaled, hrun, hok, hvalues, herr⟩ := peer_scaled_spec seg.send_len seg.receive_len
    seg.send_displacement seg.receive_displacement batch
  rw [hrun]
  simp only [bind_ok, segModel, checkedMul_usize]
  cases scaled with
  | Err e =>
    obtain rfl := herr e rfl
    have hnot : ¬ (seg.send_len.val * batch.val ≤ Usize.max ∧
        seg.receive_len.val * batch.val ≤ Usize.max ∧
        seg.send_displacement.val * batch.val ≤ Usize.max ∧
        seg.receive_displacement.val * batch.val ≤ Usize.max) := fun h => by
      obtain ⟨v, hv⟩ := hok.mpr h; cases hv
    refine ⟨.Err .CountOverflow, by
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_,
      fun q h => by cases h⟩
    simp only [resModel, errModel, Option.map_some]
    split_ifs <;> simp_all
  | Ok v =>
    obtain ⟨sc, rc, sd, rd⟩ := v
    obtain ⟨hsc, hrc, hsd, hrd⟩ := hvalues sc rc sd rd rfl
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, count_ok, ← hsc, ← hrc,
      ← hsd, ← hrd, usize_val_le_max, ite_true]
    have hc1 := checked_mpi_count_spec sc sd chk cmax
    have hc2 := checked_mpi_count_spec rc rd chk cmax
    cases h5 : checkedCount Usize.max cmax.val (modeOf chk) sc.val sd.val
    · refine ⟨.Err .CountOverflow, by
        simp [h5, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_,
        fun q h => by cases h⟩
      simp [resModel, errModel]
    cases h6 : checkedCount Usize.max cmax.val (modeOf chk) rc.val rd.val
    · refine ⟨.Err .CountOverflow, by
        simp [h5, h6, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual],
        ?_, fun q h => by cases h⟩
      simp [resModel, errModel]
    -- Both counts passed, so their sums fit `usize` and the counts fit `count_max`.
    have hk1 : sc.val ≤ cmax.val ∧ (chk = true → sd.val ≤ cmax.val) ∧
        sc.val + sd.val ≤ Usize.max := by
      obtain ⟨x1, x2, x3⟩ := checkedCount_some h5
      exact ⟨x1, fun hc => x2 (by simp [modeOf, hc]), x3⟩
    have hk2 : rc.val ≤ cmax.val ∧ (chk = true → rd.val ≤ cmax.val) ∧
        rc.val + rd.val ≤ Usize.max := by
      obtain ⟨x1, x2, x3⟩ := checkedCount_some h6
      exact ⟨x1, fun hc => x2 (by simp [modeOf, hc]), x3⟩
    have hadd1 : (sc + sd : Result Std.Usize) ⦃ z => z.val = sc.val + sd.val ⦄ :=
      WP.spec_mono (Usize.add_spec (by omega)) (fun z hz => hz)
    obtain ⟨z1, hz1, hz1v⟩ := wp_spec_to_exists hadd1
    have hadd2 : (rc + rd : Result Std.Usize) ⦃ z => z.val = rc.val + rd.val ⦄ :=
      WP.spec_mono (Usize.add_spec (by omega)) (fun z hz => hz)
    obtain ⟨z2, hz2, hz2v⟩ := wp_spec_to_exists hadd2
    have scaled : ScaledOf seg batch.val cmax.val chk (sc, rc, sd, rd) :=
      ⟨hsc, hrc, hsd, hrd, hk1.1, hk2.1, fun h => ⟨hk1.2.1 h, hk2.2.1 h⟩⟩
    by_cases t1 : sreq.val < sc.val + sd.val
    · refine ⟨.Err .PreparationFailed, by
        simp [h5, h6, hz1, hz1v, t1], ?_, fun q h => by cases h⟩
      simp [resModel, errModel, t1]
    by_cases t2 : rreq.val < rc.val + rd.val
    · refine ⟨.Err .PreparationFailed, by
        simp [h5, h6, hz1, hz2, hz1v, hz2v, t1, t2], ?_, fun q h => by cases h⟩
      simp [resModel, errModel, t1, t2]
    refine ⟨.Ok (sc, rc, sd, rd), by
      simp [h5, h6, hz1, hz2, hz1v, hz2v, t1, t2], ?_, fun q h => by cases h; exact scaled⟩
    simp [resModel, t1, t2]

/-! ## `write_peer_counts` -/

/-- The error of the first peer, in order, whose `check` fails. -/
def firstFailure (segs : List PeerSegment)
    (check : PeerSegment → Except TransposePreflightError Unit) : Option TransposePreflightError :=
  segs.findSome? fun s => match check s with
    | .error e => some e
    | .ok _ => none

lemma firstFailure_drop (segs : List PeerSegment)
    (check : PeerSegment → Except TransposePreflightError Unit) (i : ℕ)
    (hok : ∀ j (hj : j < i) (hjn : j < segs.length), check segs[j] = .ok ()) :
    firstFailure segs check = firstFailure (segs.drop i) check := by
  induction i generalizing segs with
  | zero => rfl
  | succ i ih =>
    cases segs with
    | nil => simp [firstFailure]
    | cons x rest =>
      have hx := hok 0 (by omega) (by simp)
      simp only [List.getElem_cons_zero] at hx
      simp only [firstFailure, List.findSome?_cons, hx, List.drop_succ_cons] at ih ⊢
      exact ih rest fun j hj hjn => by
        have := hok (j + 1) (by omega) (by simpa using hjn)
        rwa [List.getElem_cons_succ] at this

/-- The per-peer counts `write_peer_counts` writes at each rank: the scaled send and receive
counts, and with `chk` the scaled displacements. -/
def CountsAt (segs : Slice PeerSegment) (batch : ℕ) (chk : Bool) (i : ℕ)
    (sc sd rc rd : Slice Std.I32) : Prop :=
  ∀ j (hj : j < i) (hjn : j < segs.length),
    (ivals sc)[(segs.val[j]'hjn).rank.val]! = ((segs.val[j]'hjn).send_len.val * batch : ℕ) ∧
    (ivals rc)[(segs.val[j]'hjn).rank.val]! = ((segs.val[j]'hjn).receive_len.val * batch : ℕ) ∧
    (chk = true →
      (ivals sd)[(segs.val[j]'hjn).rank.val]! =
        ((segs.val[j]'hjn).send_displacement.val * batch : ℕ) ∧
      (ivals rd)[(segs.val[j]'hjn).rank.val]! =
        ((segs.val[j]'hjn).receive_displacement.val * batch : ℕ))

private lemma ivals_set_get (s : Slice Std.I32) (j : Std.Usize) (x : Std.I32) (k : ℕ) :
    (ivals (s.set j x))[k]! = if k = j.val ∧ k < s.length then x.val else (ivals s)[k]! := by
  rw [ivals_set]
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_set]
  by_cases h1 : k = j.val <;> by_cases h2 : k < s.length <;>
    simp_all [ivals, Slice.length] <;> split_ifs <;> simp_all

theorem write_peer_counts_spec (segs : Slice PeerSegment) (batch extent cmax sreq rreq : Std.Usize)
    (chk : Bool) (sc sd rc rd : Slice Std.I32) (hsc : sc.length = segs.length)
    (hrc : rc.length = segs.length) (hsd : sd.length = if chk then segs.length else 0)
    (hrd : rd.length = if chk then segs.length else 0) (hcmax : cmax.val ≤ 2147483647)
    (hnodup : (segs.val.map (·.rank.val)).Nodup) :
    ∃ res sc' sd' rc' rd', write_peer_counts segs batch extent chk cmax sreq rreq sc sd rc rd =
        ok (res, sc', sd', rc', rd') ∧
      sc'.length = segs.length ∧ rc'.length = segs.length ∧
      sd'.length = (if chk then segs.length else 0) ∧ rd'.length = (if chk then segs.length else 0) ∧
      resModel (fun _ => ()) res = some (match firstFailure segs.val (fun s =>
          peerChecks Usize.max cmax.val (modeOf chk) extent.val batch.val segs.length
            (sreq.val, rreq.val) (peerModel false s)) with
        | some e => .error e
        | none => .ok ()) ∧
      (res = .Ok () → CountsAt segs batch.val chk segs.length sc' sd' rc' rd') := by
  let check := fun s => peerChecks Usize.max cmax.val (modeOf chk) extent.val batch.val
    segs.length (sreq.val, rreq.val) (peerModel false s)
  have post := (show write_peer_counts segs batch extent chk cmax sreq rreq sc sd rc rd ⦃ out =>
      out.2.1.length = segs.length ∧ out.2.2.2.1.length = segs.length ∧
      out.2.2.1.length = (if chk then segs.length else 0) ∧
      out.2.2.2.2.length = (if chk then segs.length else 0) ∧
      resModel (fun _ => ()) out.1 = some (match firstFailure segs.val check with
        | some e => .error e
        | none => .ok ()) ∧
      (out.1 = .Ok () → CountsAt segs batch.val chk segs.length out.2.1 out.2.2.1 out.2.2.2.1
        out.2.2.2.2) ⦄ from ?_)
  · obtain ⟨⟨res, sc', sd', rc', rd'⟩, h, p⟩ := wp_spec_to_exists post
    exact ⟨res, sc', sd', rc', rd', h, p⟩
  wp_slice_loop' write_peer_counts write_peer_counts_loop body write_peer_counts_loop.body
    measure (fun st : Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Std.Usize =>
      segs.length - st.2.2.2.2.val)
    inv (fun st : Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Std.Usize =>
      st.2.2.2.2.val ≤ segs.length ∧ st.1.length = segs.length ∧ st.2.2.1.length = segs.length ∧
      st.2.1.length = (if chk then segs.length else 0) ∧
      st.2.2.2.1.length = (if chk then segs.length else 0) ∧
      (∀ j (hj : j < st.2.2.2.2.val) (hjn : j < segs.length), check segs.val[j] = .ok ()) ∧
      CountsAt segs batch.val chk st.2.2.2.2.val st.1 st.2.1 st.2.2.1 st.2.2.2.1)
    as ⟨sc1, sd1, rc1, rd1, i⟩ ⟨hi, hl1, hl2, hl3, hl4, hok, hcounts⟩ if hlt | hge
  · wp_idx segs i as x rfl
    obtain ⟨res, hres, hmodel, hscaled⟩ := peer_counts_spec segs.val[i.val] batch segs.len extent
      cmax sreq rreq chk false
    dsimp only
    rw [hres]
    simp only [bind_ok]
    have hfirst : firstFailure segs.val check = firstFailure (segs.val.drop i.val) check :=
      firstFailure_drop _ _ _ fun j hj hjn => hok j hj hjn
    rw [List.drop_eq_getElem_cons (by simpa [Slice.length] using hlt)] at hfirst
    cases res with
    | Err e =>
      wp_try_err Unit TransposeKernelError e
      apply (WP.spec_ok _).2
      refine ⟨hl1, hl2, hl3, hl4, ?_, fun h => by cases h⟩
      rw [hfirst]
      have hlen : (Slice.len segs).val = segs.length := by simp [Slice.length]
      simp only [resModel, hlen] at hmodel ⊢
      unfold firstFailure
      simp only [List.findSome?_cons]
      cases hc : check segs.val[i.val] with
      | error e' =>
        have : peerChecks Usize.max cmax.val (modeOf chk) extent.val batch.val segs.length
            (sreq.val, rreq.val) (peerModel false segs.val[i.val]) = .error e' := hc
        rw [this] at hmodel; simpa using hmodel
      | ok u =>
        have : peerChecks Usize.max cmax.val (modeOf chk) extent.val batch.val segs.length
            (sreq.val, rreq.val) (peerModel false segs.val[i.val]) = .ok u := hc
        rw [this] at hmodel; cases e <;> simp [errModel] at hmodel
    | Ok q =>
      obtain ⟨a, b, d, e⟩ := q
      obtain ⟨ha, hb, hd, he, hac, hbc, hdc⟩ := hscaled _ rfl
      simp only at ha hb hd he hac hbc hdc
      have hcheck : check segs.val[i.val] = .ok () := by
        have hlen : (Slice.len segs).val = segs.length := by simp [Slice.length]
        simp only [resModel, hlen] at hmodel
        cases hc : peerChecks Usize.max cmax.val (modeOf chk) extent.val batch.val segs.length
          (sreq.val, rreq.val) (peerModel false segs.val[i.val]) <;> rw [hc] at hmodel <;>
          simp at hmodel
        exact hc
      have hrank : (segs.val[i.val]).rank.val < segs.length := by
        have hlen : (Slice.len segs).val = segs.length := by simp [Slice.length]
        by_contra hr
        have : check segs.val[i.val] = .error .preparationFailed := by
          show peerChecks _ _ _ _ _ _ _ _ = _
          unfold peerChecks; simp [peerModel, show (segs.val[i.val]).rank.val ≥ segs.length by omega]
        rw [this] at hcheck; cases hcheck
      wp_try_ok (a, b, d, e)
      simp only [bind_ok, lift]
      wp_upd sc1 (segs.val[i.val]).rank (UScalar.hcast .I32 a) as sc2 rfl
      wp_upd rc1 (segs.val[i.val]).rank (UScalar.hcast .I32 b) as rc2 rfl
      have hav : (UScalar.hcast .I32 a : Std.I32).val = a.val := hcast_usize_i32 a (by omega)
      have hbv : (UScalar.hcast .I32 b : Std.I32).val = b.val := hcast_usize_i32 b (by omega)
      -- the other peers' ranks differ from this one
      have hother : ∀ j (hj : j < i.val) (hjn : j < segs.length),
          (segs.val[j]'hjn).rank.val ≠ (segs.val[i.val]).rank.val := by
        intro j hj hjn heq
        have := (List.Nodup.getElem_inj_iff hnodup (i := j) (j := i.val)
          (hi := by simpa [Slice.length] using hjn) (hj := by simpa [Slice.length] using hlt)).mp
          (by simpa using heq)
        omega
      cases chk with
      | false =>
        simp only [Bool.false_eq_true, ite_false, bind_ok]
        wp_step_i segs i as i1 hi1
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, by simp [Slice.length, hl1], by simp [Slice.length, hl2], hl3, hl4,
          fun j hj hjn => ?_, fun j hj hjn => ?_⟩, by omega⟩
        · by_cases hji : j = i.val
          · subst hji; exact hcheck
          · exact hok j (by omega) hjn
        · simp only [ivals_set_get]
          by_cases hji : j = i.val
          · subst hji
            simp [hl1, hl2, hrank, hav, hbv, ha, hb]
          · have hne := hother j (by omega) hjn
            obtain ⟨c1, c2, c3⟩ := hcounts j (by omega) hjn
            simp only [hne, false_and, ite_false]
            exact ⟨c1, c2, c3⟩
      | true =>
        simp only [ite_true]
        have hrd' : (segs.val[i.val]).rank.val < sd1.length := by simpa [hl3] using hrank
        have hrr' : (segs.val[i.val]).rank.val < rd1.length := by simpa [hl4] using hrank
        rw [slice_update_ok sd1 _ _ hrd', slice_update_ok rd1 _ _ hrr']
        simp only [bind_ok]
        have hdv : (UScalar.hcast .I32 d : Std.I32).val = d.val :=
          hcast_usize_i32 d (le_trans (hdc rfl).1 hcmax)
        have hev : (UScalar.hcast .I32 e : Std.I32).val = e.val :=
          hcast_usize_i32 e (le_trans (hdc rfl).2 hcmax)
        wp_bind (add_one_spec segs i hlt) => i1 hi1
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, by simp [Slice.length, hl1], by simp [Slice.length, hl2],
          by simp [Slice.length]; simpa using hl3, by simp [Slice.length]; simpa using hl4,
          fun j hj hjn => ?_, fun j hj hjn => ?_⟩, by omega⟩
        · by_cases hji : j = i.val
          · subst hji; exact hcheck
          · exact hok j (by omega) hjn
        · simp only [ivals_set_get]
          by_cases hji : j = i.val
          · subst hji
            simp [hl1, hl2, hrank, hrd', hrr', hav, hbv, hdv, hev, ha, hb, hd, he]
          · have hne := hother j (by omega) hjn
            obtain ⟨c1, c2, c3⟩ := hcounts j (by omega) hjn
            simp only [hne, false_and, ite_false]
            exact ⟨c1, c2, fun _ => c3 rfl⟩
  · simp only [WP.spec_ok]
    have hall : ∀ j (hj : j < segs.length), check segs.val[j] = .ok () :=
      fun j hj => hok j (by omega) hj
    have hnone : firstFailure segs.val check = none := by
      rw [firstFailure_drop segs.val check segs.length (fun j _ hjn => hall j hjn)]
      simp [firstFailure, List.drop_of_length_le (show segs.val.length ≤ segs.length from
        le_refl _)]
    refine ⟨hl1, hl2, hl3, hl4, by simp [resModel, hnone], fun _ => ?_⟩
    intro j hj hjn
    exact hcounts j (by omega) hjn
  · exact ⟨by simp, hsc, hrc, hsd, hrd, fun j hj => absurd hj (by simp),
      fun j hj => absurd hj (by simp)⟩

/-! ## `counts_total` -/

/-- `counts_total` over the first `i` counts: their sum, all of them nonnegative. -/
private def TotalSoFar (counts : Slice Std.I32) (i total : ℕ) : Prop :=
  (∀ x ∈ (ivals counts).take i, 0 ≤ x) ∧ (((ivals counts).take i).map Int.toNat).sum = total

theorem counts_total_spec (counts : Slice Std.I32) (target : Std.Usize) :
    ∃ r, counts_total counts = ok r ∧
      ((r.elim False fun t => t.val = target.val) ↔
        (∀ x ∈ ivals counts, 0 ≤ x) ∧ ((ivals counts).map Int.toNat).sum = target.val) := by
  have hlen : (ivals counts).length = counts.length := by simp [ivals, Slice.length]
  apply wp_spec_to_exists
  wp_slice_loop' counts_total counts_total_loop body counts_total_loop.body
    measure (fun st : Std.Usize × Std.Usize => counts.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize => st.2.val ≤ counts.length ∧
      TotalSoFar counts st.2.val st.1.val)
    as ⟨total, i⟩ ⟨hi, hneg, hsum⟩ if hlt | hge
  · wp_idx counts i as x rfl
    have hx : (ivals counts)[i.val]! = (counts.val[i.val]).val := ivals_get counts i.val hlt
    have hilt : i.val < (ivals counts).length := by omega
    have htake : (ivals counts).take (i.val + 1) = (ivals counts).take i.val ++
        [(counts.val[i.val]).val] := by
      rw [← hx, List.take_add_one, List.getElem?_eq_getElem hilt]
      simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hilt]
    have hmem : (counts.val[i.val]).val ∈ ivals counts := by
      rw [← hx, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hilt]
      exact List.getElem_mem hilt
    split_ifs with hn
    · simp only [WP.spec_ok]
      refine ⟨fun h => h.elim, fun ⟨hall, _⟩ => ?_⟩
      have := hall _ hmem
      have hnv : (counts.val[i.val]).val < 0 := by simpa using hn
      omega
    · have hnn : 0 ≤ (counts.val[i.val]).val := by
        have : ¬ (counts.val[i.val]).val < 0 := by simpa using hn
        omega
      wp_bind (lift_spec _) as c rfl
      have hcv := hcast_i32_usize (counts.val[i.val]) hnn
      have hstep : (((ivals counts).take (i.val + 1)).map Int.toNat).sum =
          total.val + (counts.val[i.val]).val.toNat := by
        rw [htake, List.map_append, List.sum_append, hsum]; simp
      apply checked_add_cases
      · intro hover
        simp only [WP.spec_ok]
        refine ⟨fun h => h.elim, fun ⟨_, hs⟩ => ?_⟩
        have hle : (((ivals counts).take (i.val + 1)).map Int.toNat).sum ≤
            ((ivals counts).map Int.toNat).sum := by
          rw [List.map_take]
          conv_rhs => rw [← List.take_append_drop (i.val + 1) ((ivals counts).map Int.toNat)]
          rw [List.sum_append]; omega
        have := usize_val_le_max target
        omega
      · intro z hz
        wp_step_i counts i as j hj
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, fun y hy => ?_, ?_⟩, by omega⟩
        · rw [hj, htake] at hy
          rcases List.mem_append.mp hy with hy | hy
          · exact hneg y hy
          · simp at hy; omega
        · rw [hj, hstep, hz, hcv]
  · simp only [WP.spec_ok]
    have htk : (ivals counts).take i.val = ivals counts :=
      List.take_of_length_le (by omega)
    rw [htk] at hneg hsum
    constructor
    · intro h; exact ⟨hneg, by rw [hsum]; exact h⟩
    · rintro ⟨-, h⟩; show total.val = target.val; rw [← hsum, h]
  · exact ⟨by simp, by simp [TotalSoFar]⟩

/-! ## `fill_exchange_counts` -/

/-- With distinct ranks below `n`, the values written at the ranks fill every slot: the slots sum
to the values' sum. -/
lemma slots_sum_nat (L : List ℕ) (n : ℕ) (hL : L.length = n) (rank : Fin n → ℕ) (a : Fin n → ℕ)
    (hr : ∀ j, rank j < n) (hinj : Function.Injective rank)
    (hv : ∀ j, L[rank j]! = a j) : (∀ k (_ : k < n), ∃ j, rank j = k) ∧ L.sum = ∑ j, a j := by
  let σ : Fin n → Fin n := fun j => ⟨rank j, hr j⟩
  have hσi : Function.Injective σ := fun x y h => hinj (by simpa [σ] using congrArg Fin.val h)
  have hσ : Function.Bijective σ := Finite.injective_iff_bijective.mp hσi
  refine ⟨fun k hk => ?_, ?_⟩
  · obtain ⟨j, hj⟩ := hσ.2 ⟨k, hk⟩
    exact ⟨j, by simpa [σ] using congrArg Fin.val hj⟩
  have hsum : L.sum = ∑ k : Fin n, L[k.val]! := by
    subst hL
    conv_lhs => rw [← List.ofFn_getElem (xs := L)]
    rw [List.sum_ofFn]
    exact Finset.sum_congr rfl fun k _ => by simp
  rw [hsum, ← (Equiv.ofBijective σ hσ).sum_comp]
  exact Finset.sum_congr rfl fun j _ => by simp [σ, hv]

/-- The counts written at distinct ranks below the peer count fill the count vector: every entry
is nonnegative and they sum to the peers' scaled lengths. -/
lemma slots_sum (segs : Slice PeerSegment) (counts : Slice Std.I32) (val : PeerSegment → ℕ)
    (hlen : counts.length = segs.length) (hnodup : (segs.val.map (·.rank.val)).Nodup)
    (hrank : ∀ j (hj : j < segs.length), (segs.val[j]'hj).rank.val < segs.length)
    (hat : ∀ j (hj : j < segs.length),
      (ivals counts)[(segs.val[j]'hj).rank.val]! = (val (segs.val[j]'hj) : ℤ)) :
    (∀ x ∈ ivals counts, 0 ≤ x) ∧ ((ivals counts).map Int.toNat).sum = (segs.val.map val).sum := by
  have hn : segs.val.length = segs.length := rfl
  have hl : (ivals counts).length = segs.length := by simp [ivals, Slice.length] at hlen ⊢; omega
  have hinj : Function.Injective fun j : Fin segs.length => (segs.val[j.val]'j.isLt).rank.val := by
    intro x y h
    exact Fin.ext ((List.Nodup.getElem_inj_iff hnodup (hi := by simpa using x.isLt)
      (hj := by simpa using y.isLt)).mp (by simpa using h))
  obtain ⟨hsurj, hsum⟩ := slots_sum_nat ((ivals counts).map Int.toNat) segs.length
    (by simp [hl]) (fun j => (segs.val[j.val]'j.isLt).rank.val)
    (fun j => val (segs.val[j.val]'j.isLt)) (fun j => hrank j.val j.isLt) hinj
    (fun j => by
      have h := hat j.val j.isLt
      have hk : (segs.val[j.val]'j.isLt).rank.val < (ivals counts).length := by
        rw [hl]; exact hrank j.val j.isLt
      rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hk] at h
      rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa using hk)]
      simp only [Option.getD_some] at h
      simp [h])
  refine ⟨fun x hx => ?_, ?_⟩
  · obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hx
    obtain ⟨j, hj⟩ := hsurj k (by omega)
    have h := hat j.val j.isLt
    rw [hj, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hk] at h
    simp only [Option.getD_some] at h
    rw [h]; exact Int.natCast_nonneg _
  · rw [hsum, ← Fin.sum_univ_getElem]
    exact Fintype.sum_equiv (finCongr (by simp)) _ _ fun j => by simp

private lemma total_matches (o : Option Std.Usize) (t : Std.Usize) (P : Prop) [Decidable P]
    (h : (o.elim False fun x => x.val = t.val) ↔ P) :
    ((match o with
      | none => ok false
      | some total => ok (decide (total = t))) : Result Bool) = ok (decide P) := by
  cases o with
  | none => simp only [Option.elim_none, false_iff] at h; simp [h]
  | some x => simp only [Option.elim_some] at h; simp [usize_eq_iff, h]

/-- The count stage of `prepareFull`, after the reset: the first failing peer check, then the
requirements against the storage lengths, then the counts' sums. -/
def countsModel (segs : List PeerSegment) (check : PeerSegment → Except TransposePreflightError Unit)
    (batch : ℕ) (req : ℕ × ℕ) (sourceLen destinationLen : ℕ) : Except TransposePreflightError Unit :=
  match firstFailure segs check with
  | some e => .error e
  | none =>
    if req.1 ≠ sourceLen ∨ req.2 ≠ destinationLen then .error .preparationFailed
    else if (segs.map fun s => s.send_len.val * batch).sum ≠ sourceLen ∨
        (segs.map fun s => s.receive_len.val * batch).sum ≠ destinationLen then
      .error .preparationFailed
    else .ok ()

theorem fill_exchange_counts_spec (segs : Slice PeerSegment) (key : ExchangeKey)
    (extent cmax sreq rreq selfIndex : Std.Usize) (chk : Bool) (sc sd rc rd : Slice Std.I32)
    (hsc : sc.length = segs.length) (hrc : rc.length = segs.length)
    (hsd : sd.length = if chk then segs.length else 0)
    (hrd : rd.length = if chk then segs.length else 0) (hself : selfIndex.val < segs.length)
    (hcmax : cmax.val ≤ 2147483647) (hnodup : (segs.val.map (·.rank.val)).Nodup) :
    ∃ res sc' sd' rc' rd', fill_exchange_counts segs key extent chk cmax sreq rreq selfIndex sc sd
        rc rd = ok (res, sc', sd', rc', rd') ∧
      resModel (fun _ => ()) res = some (countsModel segs.val (fun s =>
          peerChecks Usize.max cmax.val (modeOf chk) extent.val key.extra_count.val segs.length
            (sreq.val, rreq.val) (peerModel false s)) key.extra_count.val (sreq.val, rreq.val)
        key.source_len.val key.destination_len.val) := by
  obtain ⟨res, sc', sd', rc', rd', hw, hl1, hl2, hl3, hl4, hmodel, hcounts⟩ :=
    write_peer_counts_spec segs key.extra_count extent cmax sreq rreq chk sc sd rc rd hsc hrc hsd
      hrd hcmax hnodup
  have hdisp : (if chk then Slice.len segs else 0#usize).val = if chk then segs.length else 0 := by
    cases chk <;> simp [Slice.length]
  unfold fill_exchange_counts
  simp only [slice_len_eq_false (show sc.length = segs.length from hsc),
    slice_len_eq_false (show rc.length = segs.length from hrc), ite_false]
  have e1 : (Slice.len sd != (if chk then Slice.len segs else 0#usize)) = false := by
    cases chk <;> simp_all [usize_bne_false, Slice.length]
  have e2 : (Slice.len rd != (if chk then Slice.len segs else 0#usize)) = false := by
    cases chk <;> simp_all [usize_bne_false, Slice.length]
  have e3 : ¬ selfIndex >= Slice.len segs := by simp [Slice.length] at hself ⊢; omega
  have hd : (if chk = true then ok (Slice.len segs) else ok 0#usize : Result Std.Usize) =
      ok (if chk then Slice.len segs else 0#usize) := by cases chk <;> rfl
  rw [hd]
  simp only [bind_ok, e1, e2, e3, Bool.false_eq_true, ite_false, hw]
  cases res with
  | Err e =>
    refine ⟨.Err e, sc', sd', rc', rd', by
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual], ?_⟩
    unfold countsModel
    simp only [resModel] at hmodel ⊢
    cases h : firstFailure segs.val (fun s => peerChecks Usize.max cmax.val (modeOf chk)
      extent.val key.extra_count.val segs.length (sreq.val, rreq.val) (peerModel false s)) <;>
      rw [h] at hmodel <;> simp_all
  | Ok u =>
    have hnone : firstFailure segs.val (fun s => peerChecks Usize.max cmax.val (modeOf chk)
        extent.val key.extra_count.val segs.length (sreq.val, rreq.val) (peerModel false s)) =
        none := by
      cases h : firstFailure segs.val (fun s => peerChecks Usize.max cmax.val (modeOf chk)
        extent.val key.extra_count.val segs.length (sreq.val, rreq.val) (peerModel false s)) <;>
        rw [h] at hmodel <;> simp_all [resModel]
    have hall : ∀ s ∈ segs.val, peerChecks Usize.max cmax.val (modeOf chk) extent.val
        key.extra_count.val segs.length (sreq.val, rreq.val) (peerModel false s) = .ok () := by
      intro s hs
      have := List.findSome?_eq_none_iff.mp hnone s hs
      cases h : peerChecks Usize.max cmax.val (modeOf chk) extent.val key.extra_count.val
        segs.length (sreq.val, rreq.val) (peerModel false s) <;> simp_all
    have hrank : ∀ j (hj : j < segs.length), (segs.val[j]'hj).rank.val < segs.length := by
      intro j hj
      have := hall _ (List.getElem_mem hj)
      by_contra hr
      unfold peerChecks at this
      simp [peerModel, show (segs.val[j]'hj).rank.val ≥ segs.length by omega] at this
    have hc := hcounts rfl
    obtain ⟨sendPos, sendSum⟩ := slots_sum segs sc' (fun s => s.send_len.val * key.extra_count.val)
      hl1 hnodup hrank fun j hj => (hc j hj hj).1
    obtain ⟨recvPos, recvSum⟩ := slots_sum segs rc'
      (fun s => s.receive_len.val * key.extra_count.val) hl2 hnodup hrank
      fun j hj => (hc j hj hj).2.1
    obtain ⟨st, hst, hstm⟩ := counts_total_spec sc' key.source_len
    obtain ⟨rt, hrt, hrtm⟩ := counts_total_spec rc' key.destination_len
    -- `st`, `rt` are the totals: `some` exactly when the sum fits, and then that sum.
    have hS : ((st.elim False fun t => t.val = key.source_len.val) ↔
        (segs.val.map fun s => s.send_len.val * key.extra_count.val).sum = key.source_len.val) := by
      rw [hstm, sendSum]; exact ⟨fun h => h.2, fun h => ⟨sendPos, h⟩⟩
    have hR : ((rt.elim False fun t => t.val = key.destination_len.val) ↔
        (segs.val.map fun s => s.receive_len.val * key.extra_count.val).sum =
          key.destination_len.val) := by
      rw [hrtm, recvSum]; exact ⟨fun h => h.2, fun h => ⟨recvPos, h⟩⟩
    clear hstm hrtm hmodel hcounts hall hc sendPos sendSum recvPos recvSum
    unfold countsModel
    rw [hnone]
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, usize_bne_iff, ne_eq]
    by_cases r1 : sreq.val = key.source_len.val
    swap
    · exact ⟨.Err .PreparationFailed, sc', sd', rc', rd', by simp [r1],
        by simp [resModel, errModel, r1]⟩
    by_cases r2 : rreq.val = key.destination_len.val
    swap
    · exact ⟨.Err .PreparationFailed, sc', sd', rc', rd', by simp [r1, r2],
        by simp [resModel, errModel, r1, r2]⟩
    have hsr : (segs.val[selfIndex.val]'hself).rank.val < sc'.length := by
      rw [hl1]; exact hrank _ hself
    have hrr : (segs.val[selfIndex.val]'hself).rank.val < rc'.length := by
      rw [hl2]; exact hrank _ hself
    simp only [r1, r2, not_true_eq_false, or_self, ite_false]
    by_cases s1 : (segs.val.map fun s => s.send_len.val * key.extra_count.val).sum =
      key.source_len.val <;>
    by_cases s2 : (segs.val.map fun s => s.receive_len.val * key.extra_count.val).sum =
      key.destination_len.val <;>
    rcases st with _ | t <;> rcases rt with _ | t' <;>
      simp only [Option.elim_none, Option.elim_some, false_iff, usize_eq_iff] at hS hR <;>
      cases chk <;>
      simp [hst, hrt, hS, hR, s1, s2, usize_eq_iff, resModel, errModel,
        slice_index_ok segs selfIndex hself, slice_update_ok sc' _ _ hsr,
        slice_update_ok rc' _ _ hrr] <;>
      first | exact absurd s1 hS | exact absurd s2 hR

/-! ## Coverage finals (#445, 6b) -/

lemma modeOf_decide (mode : TransportMode) : modeOf (decide (mode = .allToAllv)) = mode := by
  cases mode <;> rfl

/-- `requirements_step` on every input is `TransposePreflight.requirementsStep`, with
`CountOverflow` for `none`. -/
theorem requirements_step_final (sendTotal recvTotal : Std.Usize) (seg : PeerSegment)
    (batch countMax : Std.Usize) (mode : TransportMode) :
    ∃ res, requirements_step sendTotal recvTotal seg batch (decide (mode = .allToAllv)) countMax =
        ok res ∧
      resModel (fun p => (p.1.val, p.2.val)) res = some (countOr (requirementsStep Usize.max
        countMax.val mode batch.val (sendTotal.val, recvTotal.val) (segModel seg))) := by
  have := requirements_step_spec sendTotal recvTotal seg batch countMax (decide (mode = .allToAllv))
  rwa [modeOf_decide] at this

/-- `workspace_requirements` on every peer slice is `TransposePreflight.requirements`, with
`CountOverflow` for `none`. -/
theorem workspace_requirements_final (segs : Slice PeerSegment) (batch countMax : Std.Usize)
    (mode : TransportMode) :
    ∃ res, workspace_requirements segs batch (decide (mode = .allToAllv)) countMax = ok res ∧
      resModel (fun p => (p.1.val, p.2.val)) res = some (countOr
        (requirements Usize.max countMax.val mode (segs.val.map segModel) batch.val)) := by
  have := workspace_requirements_spec segs batch countMax (decide (mode = .allToAllv))
  rwa [modeOf_decide] at this

/-- `peer_counts` on every peer is `TransposePreflight.peerChecks` (whatever the region verdict),
and on success returns the scaled counts and displacements within the count limit. -/
theorem peer_counts_final (seg : PeerSegment) (batch peerCount extent countMax sendReq recvReq :
    Std.Usize) (mode : TransportMode) (regionsOk : Bool) :
    ∃ res, peer_counts seg batch peerCount extent (decide (mode = .allToAllv)) countMax sendReq
        recvReq = ok res ∧
      resModel (fun _ => ()) res = some (peerChecks Usize.max countMax.val mode extent.val batch.val
        peerCount.val (sendReq.val, recvReq.val) (peerModel regionsOk seg)) ∧
      ∀ q, res = .Ok q → ScaledOf seg batch.val countMax.val (decide (mode = .allToAllv)) q := by
  have := peer_counts_spec seg batch peerCount extent countMax sendReq recvReq
    (decide (mode = .allToAllv)) regionsOk
  rwa [modeOf_decide] at this

/-- `ensure_workspace` on every input is `TransposePreflight.ensureWorkspace` of the requirements
and the workspace's initialized lengths, `WorkspaceTooSmall` carrying all four values. -/
theorem ensure_workspace_final (sendReq sendLen recvReq recvLen : Std.Usize)
    (ws : WorkspaceLengths) (hs : ws.sendLen = sendLen.val) (hr : ws.recvLen = recvLen.val) :
    ∃ res, ensure_workspace sendReq sendLen recvReq recvLen = ok res ∧
      resModel (fun _ => ()) res = some (ensureWorkspace (sendReq.val, recvReq.val) ws) :=
  ensure_workspace_spec sendReq sendLen recvReq recvLen ws hs hr


end PencilSpec.Impl.Array.Transpose.PreflightCounts
