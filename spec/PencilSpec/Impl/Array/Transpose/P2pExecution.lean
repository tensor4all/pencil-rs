import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ManyStateRefinement
import PencilSpec.Impl.Array.Transpose.PreflightCommon
import PencilSpec.Impl.Array.Transpose.ExecutionSteps
import PencilSpec.Impl.Array.Transpose.P2pPreflight
import PencilSpec.Impl.Array.Transpose.P2pExchange

/-!
# End-to-end point-to-point transpose execution refinement (#445, 10c1)

Composes the staged point-to-point preflight (`P2pPreflight.agreement_p2p_final`), local
preparation (`ExecutionSteps.setting_check_{views,in_place}_final`), packing
(`ExecutionSteps.setting_pack_final`), subcommunicator point-to-point exchange under
`MpiSemantics.p2pRecv` (`P2pExchange.p2p_exchange_wire_bridge`), unpacking
(`ExecutionSteps.setting_unpack_{views,in_place}_final`), and in-place layout commit
(`ManyStateRefinement.settingCommit_final`) for both `PointToPointTransposePlan::execute_views`
and `PointToPointTransposePlan::execute_in_place`:

- `setting_agreed_views_final`, `setting_agreed_in_place_final`:
  `TransposeExecution.Setting.agreed` (obs `result`)
- `setting_program_views_final`, `setting_program_in_place_final`:
  `TransposeExecution.Setting.program` (obs `trace`)
- `setting_run_views_result_final`, `setting_run_views_state_final`,
  `setting_run_in_place_result_final`, `setting_run_in_place_state_final`:
  `TransposeExecution.Setting.run` (obs `result` and `state`)
-/

namespace PencilSpec.Impl.Array.Transpose.P2pExecution

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Spec.Array.Collectives (PreflightPreservesStateOnError)
open PencilSpec.Spec.Array.Transpose (TransposePreflightError WorkspaceLengths)
open PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Impl.Array.PreflightKernelRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.ExecutionPreflightRefinement
open PencilSpec.Impl.Array.ManyStateRefinement
open PencilSpec.Impl.Array.Transpose.Regions
open PencilSpec.Impl.Array.Transpose.Shared
open PencilSpec.Impl.Array.Transpose.SlabCopy
open PencilSpec.Impl.Array.Transpose.PreflightCounts
open PencilSpec.Impl.Array.Transpose.PreflightCommon
open PencilSpec.Impl.Array.Transpose.TransferBounds
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers
open PencilSpec.Impl.Array.Transpose.ExecutionSteps
open PencilSpec.Impl.Array.Transpose.P2pPreflight
open PencilSpec.Impl.Array.Transpose.P2pExchange

/-! ## Workspace-capacity normalization (`CommonCall` vs `Setting.common`) and ordinary-path trace -/

/-- Normalize workspace capacities to `0` while keeping `sendLen` and `recvLen`. `ensureWorkspace`,
`prepareCommon`, and `cacheAfter` read only the initialized lengths, never capacities. -/
def normalizeCommonWorkspace (c : Common) : Common :=
  { c with workspace := ⟨c.workspace.sendLen, 0, c.workspace.recvLen, 0⟩ }

lemma ensureWorkspace_normalize (req : ℕ × ℕ) (ws : WorkspaceLengths) :
    ensureWorkspace req ⟨ws.sendLen, 0, ws.recvLen, 0⟩ = ensureWorkspace req ws := rfl

lemma prepareFull_normalize (c : Common) :
    prepareFull (normalizeCommonWorkspace c) = prepareFull c := by
  unfold prepareFull normalizeCommonWorkspace
  cases requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
  | none => rfl
  | some req => rfl

lemma prepareCommon_normalize (c : Common) :
    prepareCommon (normalizeCommonWorkspace c) = prepareCommon c := by
  unfold prepareCommon
  by_cases hit : c.cached = some (c.batch, c.sourceLen, c.destinationLen)
  · simp only [normalizeCommonWorkspace, hit, ↓reduceIte, ensureWorkspace_normalize]
  · simp only [normalizeCommonWorkspace, hit, ↓reduceIte]
    exact prepareFull_normalize c

lemma cacheAfter_normalize (c : Common) :
    cacheAfter (normalizeCommonWorkspace c) = cacheAfter c := by
  unfold cacheAfter
  by_cases hit : c.cached = some (c.batch, c.sourceLen, c.destinationLen)
  · simp [normalizeCommonWorkspace, hit]
  · simp only [normalizeCommonWorkspace, hit, ↓reduceIte]
    cases hreq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
    | none => rfl
    | some req =>
      dsimp only
      rw [ensureWorkspace_normalize]
      cases ensureWorkspace req c.workspace with
      | error _ => rfl
      | ok _ =>
        dsimp only
        have hpf := prepareFull_normalize c
        unfold normalizeCommonWorkspace at hpf
        rw [hpf]

/-- Ordered protocol events on the ordinary point-to-point transpose path
(`execute_views` / `execute_in_place`): Cartesian wire Allreduces (`begin_execute_agreement` +
`agree_descriptor_and_bits`), pack (`pack_source`), rank-ordered receive posts via
`receive_tail.split_at_mut`, rotated send posts (`from_self ++ before`), receive waits, send
waits (draining sends before unpack because `after_receive` is a no-op on the ordinary wrapper),
and finally unpack (plus `begin_in_place_write` / `commit` for in-place). -/
inductive P2pEvent (parts : ℕ) where
  | allreduceHeader (words : ℕ)
  | allreducePrefixChunk (chunkIdx words : ℕ)
  | allreduceTailBits (words : ℕ)
  | pack (skipSelf : Bool) (sendLen : ℕ)
  | postRecv (peer : Fin parts) (start stop : ℕ)
  | postSend (peer : Fin parts) (start stop : ℕ)
  | waitRecv (peer : Fin parts) (start stop : ℕ)
  | waitSend (peer : Fin parts) (start stop : ℕ)
  | beginWrite
  | unpack (inPlace : Bool) (recvLen : ℕ)
  | commit (dstIdx : ℕ)
  deriving DecidableEq

/-- Prefix-chunk Cartesian Allreduce events (`2 * 64 = 128` `u64` words each) for a descriptor
of length `wordLen`. -/
def prefixChunkEvents {parts : ℕ} (wordLen : ℕ) : List (P2pEvent parts) :=
  (List.range (descriptorChunks wordLen)).map fun c => .allreducePrefixChunk c 128

/-- Cartesian wire events after header agreement (`header` + prefix chunks + fused `tail+2bits`). -/
def preflightWireEvents {parts : ℕ} (wordLen : ℕ) : List (P2pEvent parts) :=
  [.allreduceHeader 10] ++ prefixChunkEvents wordLen ++
    [.allreduceTailBits (2 + 2 * descriptorTailLen wordLen)]

/-- Payload events on the ordinary views wrapper after agreement succeeds:
`pack (skipSelf := true)` -> rank-ordered `postRecv` -> rotated `postSend` ->
rank-ordered `waitRecv` -> rotated `waitSend` -> `unpack (inPlace := false)`. -/
def ordinaryViewsPayloadEvents {parts : ℕ} (sendLen recvLen : ℕ)
    (recvs sends : List (Fin parts × ℕ × ℕ)) : List (P2pEvent parts) :=
  [.pack true sendLen] ++
    recvs.map (fun p => .postRecv p.1 p.2.1 p.2.2) ++
    sends.map (fun p => .postSend p.1 p.2.1 p.2.2) ++
    recvs.map (fun p => .waitRecv p.1 p.2.1 p.2.2) ++
    sends.map (fun p => .waitSend p.1 p.2.1 p.2.2) ++
    [.unpack false recvLen]

/-- Payload events on the ordinary in-place wrapper after agreement succeeds:
`pack (skipSelf := false)` -> rank-ordered `postRecv` -> rotated `postSend` ->
rank-ordered `waitRecv` -> rotated `waitSend` -> `beginWrite` -> `unpack (inPlace := true)` ->
`commit dstIdx`. -/
def ordinaryInPlacePayloadEvents {parts : ℕ} (sendLen recvLen dstIdx : ℕ)
    (recvs sends : List (Fin parts × ℕ × ℕ)) : List (P2pEvent parts) :=
  [.pack false sendLen] ++
    recvs.map (fun p => .postRecv p.1 p.2.1 p.2.2) ++
    sends.map (fun p => .postSend p.1 p.2.1 p.2.2) ++
    recvs.map (fun p => .waitRecv p.1 p.2.1 p.2.2) ++
    sends.map (fun p => .waitSend p.1 p.2.1 p.2.2) ++
    [.beginWrite, .unpack true recvLen, .commit dstIdx]

/-- Staged `prepare_common` helper: relates `CommonCall` to any `Common` (independent of
workspace capacities via `normalizeCommonWorkspace`) and stages `check_peer_regions` strictly
after `fill_exchange_counts` returns `Ok ()`, matching `transpose.rs:592-622`. -/
private lemma prepare_common_staged (a : CommonCall) (hv : a.Valid) (c : Common)
    (hcom : a.common = normalizeCommonWorkspace c) :
    ∃ hit, cache_hit a.cached a.key = ok hit ∧
      (hit = true → ∃ w,
        ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
        resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
          some (prepareCommon c) ∧
        a.cached.map keyModel = cacheAfter c) ∧
      (hit = false →
        ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
        (∀ e, r1 = .Err e →
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
            some (prepareCommon c) ∧
          a.cached.map keyModel = cacheAfter c) ∧
        (∀ r', r1 = .Ok r' → a.allocates = false →
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
            (.Err .PreparationFailed) = some (prepareCommon c) ∧
          cacheAfter c = none) ∧
        (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
          ∃ r2,
            fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
              a.selfIndex sc sd rc rd = ok r2 ∧
            (∀ e, r2.1 = .Err e →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                some (prepareCommon c) ∧
              cacheAfter c = none) ∧
            (r2.1 = .Ok () →
              ∃ r3,
                check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                  a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                  a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                (∀ e, r3 = .Err e →
                  resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                    some (prepareCommon c) ∧
                  cacheAfter c = none) ∧
                (r3 = .Ok () →
                  resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                    some (prepareCommon c) ∧
                  some (keyModel a.key) = cacheAfter c)))) := by
  have hp : prepareCommon a.common = prepareCommon c := by
    rw [hcom, prepareCommon_normalize]
  have hc : cacheAfter a.common = cacheAfter c := by
    rw [hcom, cacheAfter_normalize]
  obtain ⟨hit, hhit, htrue, hfalse⟩ := prepare_common_spec a hv
  rw [hp, hc] at htrue hfalse
  refine ⟨hit, hhit, htrue, fun hf => ?_⟩
  obtain ⟨r1, hr1, he1, ha0, ha1⟩ := hfalse hf
  refine ⟨r1, hr1, he1, ha0, fun r' hr' ha sc sd rc rd hrc => ?_⟩
  obtain ⟨r2, r3, h2, h3, hres, hkey⟩ := ha1 r' hr' ha sc sd rc rd hrc
  refine ⟨r2, h2, fun e he2 => ?_, fun hok2 => ?_⟩
  · rw [he2] at hres hkey
    simpa [fullTail] using And.intro hres hkey.symm
  · refine ⟨r3, h3, fun e he3 => ?_, fun hok3 => ?_⟩
    · rw [hok2, he3] at hres hkey
      simpa [fullTail] using And.intro hres hkey.symm
    · rw [hok2, hok3] at hres hkey
      simpa [fullTail] using And.intro hres hkey

/-! ## Helper lemmas for `Setting.reaches` and `Setting.cached` -/

private lemma reaches_of_views_gate {N M k : ℕ} {α : Type} (T : Setting N M k) (r : Fin k)
    (s : RankState α) (hinPlace : T.inPlace = false)
    (sourceMatches destinationMatches : Bool) (sourceExtra destinationExtra : Slice Std.Usize)
    (hs : sourceMatches = decide ((T.locals r).views.1 = (T.locals r).planSource))
    (hd : destinationMatches = decide ((T.locals r).views.2 = (T.locals r).planDestination))
    (hse : vals sourceExtra = (T.locals r).extras.1)
    (hde : vals destinationExtra = (T.locals r).extras.2)
    (g : core.result.Result Unit TransposeKernelError)
    (hg : views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g) :
    (∀ e, g = .Err e → T.reaches r s = false) ∧
    (g = .Ok () → T.reaches r s = true) := by
  have heq := views_gate_eq sourceMatches destinationMatches sourceExtra destinationExtra
  rw [hg] at heq
  have hgval : g = if !sourceMatches then .Err .SourceLayoutMismatch
      else if !destinationMatches then .Err .DestinationLayoutMismatch
      else if vals sourceExtra != vals destinationExtra then .Err .ExtraShapeMismatch
      else .Ok () := by
    simp only [Result.ok.injEq] at heq
    simpa [bne_iff_ne] using heq
  rw [hs, hd, hse, hde] at hgval
  unfold Setting.reaches
  rw [hinPlace]
  dsimp only
  by_cases e1 : (T.locals r).views.1 = (T.locals r).planSource
  · by_cases e2 : (T.locals r).views.2 = (T.locals r).planDestination
    · by_cases e3 : (T.locals r).extras.1 = (T.locals r).extras.2
      · simp [hgval, e1, e2, e3]
      · simp [hgval, e1, e2, e3]
    · simp [hgval, e1, e2]
  · simp [hgval, e1]

private lemma reaches_of_in_place_gate {N M k : ℕ} {α : Type} (T : Setting N M k) (r : Fin k)
    (s : RankState α) (hinPlace : T.inPlace = true)
    (state : LayoutState) (count : Std.Usize) (sourceMatches : Bool)
    (hstate : ∀ i, state = .Valid i → i.val < count.val)
    (hact : layoutActive state = s.data.active)
    (hs : ∀ i, state = .Valid i → sourceMatches = decide (i.val = (T.locals r).planSource))
    (act : core.result.Result Std.Usize ManyKernelError)
    (hactEq : active_layout state count = ok act) :
    (∀ e, act = .Err e → T.reaches r s = false) ∧
    (∀ i, act = .Ok i → ∀ g, in_place_gate sourceMatches (T.locals r).registered = ok g →
      (∀ e, g = .Err e → T.reaches r s = false) ∧
      (g = .Ok () → T.reaches r s = true)) := by
  have heq := active_layout_eq state count
  rw [hactEq] at heq
  simp only [Result.ok.injEq] at heq
  have hactVal := heq
  unfold Setting.reaches
  rw [hinPlace, ← hact]
  dsimp only
  constructor
  · intro e he
    cases state with
    | Poisoned => simp [layoutActive]
    | Valid j =>
      have hj := hstate j rfl
      simp [hj] at hactVal
      rw [hactVal] at he; cases he
  · intro i hi g hg
    cases state with
    | Poisoned =>
      simp at hactVal; rw [hactVal] at hi; cases hi
    | Valid j =>
      have hj := hstate j rfl
      simp [hj] at hactVal
      rw [hactVal] at hi
      obtain rfl := core.result.Result.Ok.inj hi
      have hgeq := in_place_gate_eq sourceMatches (T.locals r).registered
      rw [hg] at hgeq
      simp only [Result.ok.injEq] at hgeq
      have hgVal := hgeq
      rw [hs j rfl] at hgVal
      simp only [layoutActive, ↓reduceIte]
      by_cases e1 : j.val = (T.locals r).planSource
      · cases hr : (T.locals r).registered <;> simp [hgVal, e1, hr]
      · simp [hgVal, e1]

private lemma cached_of_header_mismatch {N M k : ℕ} [NeZero k] {α : Type}
    (T : Setting N M k) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hbad : ¬ headersEqual fun s => (calls s).header) :
    T.cached calls before r = (before r).cache := by
  unfold Setting.cached
  rw [ite_eq_left hbad]

private lemma cached_of_header_ok {N M k : ℕ} [NeZero k] {α : Type}
    (T : Setting N M k) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hok : headersEqual fun s => (calls s).header) :
    (T.reaches r (before r) = false → T.cached calls before r = (before r).cache) ∧
    (T.reaches r (before r) = true → T.cached calls before r = cacheAfter (T.common r (before r))) := by
  unfold Setting.cached
  constructor <;> intro h <;> simp [hok, h]

private lemma in_place_ok_state_valid {N M k : ℕ} [NeZero k] {α : Type}
    (T : Setting N M k) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = true)
    (state : LayoutState) (hact : layoutActive state = (before r).data.active)
    {v : ℕ × ℕ} (hag : T.agreed calls before r = .ok v) :
    (∃ i, state = .Valid i ∧ i.val = (T.locals r).planSource) ∧
    (T.locals r).registered = true := by
  have hchk : T.check r (before r) = .ok v := by
    unfold Setting.agreed agreement at hag
    rw [hmode] at hag
    dsimp only at hag
    unfold pointToPointPreflight at hag
    by_cases hh : headersEqual fun s => (calls s).header
    · rw [ite_eq_right (not_not.mpr hh)] at hag
      split at hag
      · cases hag
      · rename_i failed _
        by_cases h0 : failed 0 ≠ 0
        · rw [ite_eq_left h0] at hag
          cases hcr : T.check r (before r) <;> simp [hcr] at hag
        · rw [ite_eq_right h0] at hag
          by_cases h1 : failed 1 ≠ 0
          · rw [ite_eq_left h1] at hag
            split_ifs at hag
          · rw [ite_eq_right h1] at hag
            exact hag
    · rw [ite_eq_left hh] at hag; cases hag
  unfold Setting.check prepareInPlace at hchk
  rw [hinPlace, ← hact] at hchk
  dsimp only at hchk
  cases state with
  | Poisoned => simp [layoutActive] at hchk
  | Valid i =>
    simp only [layoutActive] at hchk
    by_cases hi : i.val = (T.locals r).planSource
    · cases hreg : (T.locals r).registered with
      | false => simp [hi, hreg] at hchk
      | true => exact ⟨⟨i, rfl, hi⟩, rfl⟩
    · simp [hi] at hchk

/-! ## `TransposeExecution.Setting.agreed` (`execute_views` and `execute_in_place`) -/

/-- **`TransposeExecution.Setting.agreed`** (`PointToPointTransposePlan::execute_views`,
observation `result`): strictly staged under `MpiSemantics.allreduceMax`:
1. Header stage (`begin_execute_agreement`): `expand_for_max` -> `sem.allreduceMax` ->
   `paired_max_agrees` decides `headersEqual`.
2. Header mismatch branch: returns `T.agreed calls before r = .error .collectiveDescriptorMismatch`
   and leaves the cached key unchanged (`T.cached calls before r = (before r).cache`), without
   invoking `prepare_execution`, reservation, or descriptor-chunk/bits reduction.
3. Agreed-header continuation:
   - `prepare_execution` (`views_gate`, then `cache_hit`, then `ensure_workspace` or
     `exchange_requirements` + `fill_exchange_counts` + `check_peer_regions`) produces
     `T.check r (before r)` and updates the cached key to `T.cached calls before r`;
   - `local_reservation_failed` (`local_reservation_stage`) computes each rank's reservation
     failure flag;
   - prefix descriptor chunks and the final tail+2-bits chunk (`expand_for_max` ->
     `sem.allreduceMax` -> `paired_max_agrees` -> `preflight_outcome` -> `finishOutcome`)
     compute `T.agreed calls before r`. -/
theorem setting_agreed_views_final {N M k : ℕ} [NeZero k] {α : Type}
    (sem : MpiSemantics k) (T : Setting N M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = false)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        T.agreed calls before r = .error .collectiveDescriptorMismatch ∧
        T.cached calls before r = (before r).cache) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (sourceMatches destinationMatches : Bool) (sourceExtra destinationExtra : Slice Std.Usize),
          sourceMatches = decide ((T.locals r).views.1 = (T.locals r).planSource) →
          destinationMatches = decide ((T.locals r).views.2 = (T.locals r).planDestination) →
          vals sourceExtra = (T.locals r).extras.1 →
          vals destinationExtra = (T.locals r).extras.2 →
          ∃ g, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                some (T.check r (before r)) ∧
              T.cached calls before r = (before r).cache) ∧
            (g = .Ok () → ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
              ∃ hit, cache_hit a.cached a.key = ok hit ∧
                (hit = true → ∃ w,
                  ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                  resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                    some (T.check r (before r)) ∧
                  a.cached.map keyModel = T.cached calls before r) ∧
                (hit = false →
                  ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                  (∀ e, r1 = .Err e →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                      some (T.check r (before r)) ∧
                    a.cached.map keyModel = T.cached calls before r) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = false →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                      (.Err .PreparationFailed) = some (T.check r (before r)) ∧
                    T.cached calls before r = none) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                    ∃ r2,
                      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                        a.selfIndex sc sd rc rd = ok r2 ∧
                      (∀ e, r2.1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r)) ∧
                        T.cached calls before r = none) ∧
                      (r2.1 = .Ok () →
                        ∃ r3,
                          check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                            a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                            a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                          (∀ e, r3 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r)) ∧
                            T.cached calls before r = none) ∧
                          (r3 = .Ok () →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                              some (T.check r (before r)) ∧
                            some (keyModel a.key) = T.cached calls before r)))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r)) =
                  T.agreed calls before r)) := by
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    agreement_p2p_final sem calls r headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ⟨?_, ?_⟩⟩
  · refine ⟨?_, cached_of_header_mismatch T calls before r hbad⟩
    unfold Setting.agreed; rw [hmode]
    exact hheadBad hbad (fun s => T.check s (before s)) (fun s => (T.locals s).reserved)
  · intro sourceMatches destinationMatches sourceExtra destinationExtra hs hd hse hde
    obtain ⟨g, hg, herr, hgood⟩ :=
      setting_check_views_final T r hinPlace sourceMatches destinationMatches
        sourceExtra destinationExtra hs hd hse hde
    obtain ⟨hreachErr, hreachOk⟩ :=
      reaches_of_views_gate T r (before r) hinPlace sourceMatches destinationMatches
        sourceExtra destinationExtra hs hd hse hde g hg
    obtain ⟨hcFalse, hcTrue⟩ := cached_of_header_ok T calls before r hok
    refine ⟨g, hg, fun e he => ⟨herr e he (before r), hcFalse (hreachErr e he)⟩, fun hgok a hv hcom => ?_⟩
    have hreach := hreachOk hgok
    rw [hcTrue hreach]
    have hchkEq : T.check r (before r) = prepareCommon (T.common r (before r)) := by
      simp only [Setting.reaches, hinPlace, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true,
        beq_iff_eq] at hreach
      obtain ⟨⟨h1, h2⟩, h3⟩ := hreach
      simp [Setting.check, hinPlace, prepareViews, h1, h2, h3]
    rw [hchkEq]
    exact prepare_common_staged a hv (T.common r (before r)) hcom
  · intro chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
      htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    obtain ⟨resFailed, chunkSent, tailSent, hres, hcs, hts, hcont⟩ :=
      hheadOk hok (fun s => T.check s (before s)) (fun s => (T.locals s).reserved)
        chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
        htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    refine ⟨resFailed, chunkSent, tailSent, fun s => (hres s).1, hcs, hts,
      fun chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq => ?_⟩
    obtain ⟨chunkOk, tailOk, out, h1, h2, h3, h4⟩ :=
      hcont chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq
    refine ⟨chunkOk, tailOk, out, h1, h2, h3, ?_⟩
    unfold Setting.agreed; rw [hmode]; exact h4

/-- **`TransposeExecution.Setting.agreed`** (`PointToPointTransposePlan::execute_in_place`,
observation `result`): strictly staged counterpart of `setting_agreed_views_final` using
`active_layout` + `in_place_gate` + `prepare_common` (`setting_check_in_place_final`) after header
agreement, then `local_reservation_failed` + descriptor chunks + tail/bits agreement. -/
theorem setting_agreed_in_place_final {N M k : ℕ} [NeZero k] {α : Type}
    (sem : MpiSemantics k) (T : Setting N M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = true)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        T.agreed calls before r = .error .collectiveDescriptorMismatch ∧
        T.cached calls before r = (before r).cache) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (state : LayoutState) (count : Std.Usize) (sourceMatches : Bool),
          (∀ i, state = .Valid i → i.val < count.val) →
          layoutActive state = (before r).data.active →
          (∀ i, state = .Valid i → sourceMatches = decide (i.val = (T.locals r).planSource)) →
          ∃ act, active_layout state count = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧
              T.check r (before r) = .error .poisoned ∧
              T.cached calls before r = (before r).cache) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate sourceMatches (T.locals r).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                  some (T.check r (before r)) ∧
                T.cached calls before r = (before r).cache) ∧
              (g = .Ok () → (T.locals r).registered = true ∧
                ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check r (before r)) ∧
                      a.cached.map keyModel = T.cached calls before r) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r)) ∧
                        a.cached.map keyModel = T.cached calls before r) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check r (before r)) ∧
                        T.cached calls before r = none) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e, r2.1 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r)) ∧
                            T.cached calls before r = none) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e, r3 = .Err e →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                                  some (T.check r (before r)) ∧
                                T.cached calls before r = none) ∧
                              (r3 = .Ok () →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                                  some (T.check r (before r)) ∧
                                some (keyModel a.key) = T.cached calls before r))))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r)) =
                  T.agreed calls before r)) := by
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    agreement_p2p_final sem calls r headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ⟨?_, ?_⟩⟩
  · refine ⟨?_, cached_of_header_mismatch T calls before r hbad⟩
    unfold Setting.agreed; rw [hmode]
    exact hheadBad hbad (fun s => T.check s (before s)) (fun s => (T.locals s).reserved)
  · intro state count sourceMatches hstate hact hs
    obtain ⟨act, hactEq, hactErr, hactOk⟩ :=
      setting_check_in_place_final T r hinPlace state count sourceMatches hstate hs
    obtain ⟨hreachErr, hreachOk⟩ :=
      reaches_of_in_place_gate T r (before r) hinPlace state count sourceMatches
        hstate hact hs act hactEq
    obtain ⟨hcFalse, hcTrue⟩ := cached_of_header_ok T calls before r hok
    refine ⟨act, hactEq, fun e he => ?_, fun i hi => ?_⟩
    · obtain ⟨he1, he2⟩ := hactErr e he
      exact ⟨he1, he2 (before r) hact.symm, hcFalse (hreachErr e he)⟩
    · obtain ⟨g, hg, hgErr, hgOk⟩ := hactOk i hi
      refine ⟨g, hg, fun e he => ⟨hgErr e he (before r) hact.symm, hcFalse ((hreachOk i hi g hg).1 e he)⟩,
        fun hgok => ?_⟩
      obtain ⟨hreg, _⟩ := hgOk hgok
      refine ⟨hreg, fun a hv hcom => ?_⟩
      have hreach := (hreachOk i hi g hg).2 hgok
      rw [hcTrue hreach]
      have hchkEq : T.check r (before r) = prepareCommon (T.common r (before r)) := by
        simp only [Setting.reaches, hinPlace, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at hreach
        obtain ⟨hactEq', hregEq'⟩ := hreach
        simp [Setting.check, hinPlace, prepareInPlace, hactEq', hregEq']
      rw [hchkEq]
      exact prepare_common_staged a hv (T.common r (before r)) hcom
  · intro chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
      htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    obtain ⟨resFailed, chunkSent, tailSent, hres, hcs, hts, hcont⟩ :=
      hheadOk hok (fun s => T.check s (before s)) (fun s => (T.locals s).reserved)
        chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
        htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    refine ⟨resFailed, chunkSent, tailSent, fun s => (hres s).1, hcs, hts,
      fun chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq => ?_⟩
    obtain ⟨chunkOk, tailOk, out, h1, h2, h3, h4⟩ :=
      hcont chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq
    refine ⟨chunkOk, tailOk, out, h1, h2, h3, ?_⟩
    unfold Setting.agreed; rw [hmode]; exact h4

/-! ## Shared payload-stage bridges (`pack` -> `subSem.p2pRecv` -> `unpack` [-> `commit`]) -/

private lemma setting_pack_to_exchange_bridge {n M k : ℕ} {α : Type} {inst : core.marker.Copy α}
    (T : Setting (n + 1) M k) (before : Fin k → RankState α) (r : Fin k)
    (subSem : MpiSemantics (T.source.parts T.axis))
    (w : Equiv.Perm (Fin (n + 1))) (extra_count : Std.Usize)
    (src_local_len : Fin (T.source.parts T.axis) → Std.Usize)
    (peers : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → PeerSegment)
    (selfCoord : Fin (T.source.parts T.axis) → Std.Usize)
    (hex : extra_count.val = T.extra)
    (hfibre : ∀ j : Fin (T.source.parts T.axis),
      T.coords (T.rankAt (Function.update (T.coords r) T.axis j.val)) =
        Function.update (T.coords r) T.axis j.val)
    (hsrcLoc : ∀ j : Fin (T.source.parts T.axis),
      (src_local_len j).val = (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen)
    (hpeers : ∀ (j p : Fin (T.source.parts T.axis)),
      let cj := Function.update (T.coords r) T.axis j.val
      (peers j p).send_len.val = sendSize T.source T.destination T.axis cj p.val ∧
      (peers j p).send_displacement.val = sendDisp T.source T.destination T.axis cj p.val ∧
      (peers j p).receive_len.val = recvSize T.source T.destination T.axis cj p.val ∧
      (peers j p).receive_displacement.val = recvDisp T.source T.destination T.axis cj p.val ∧
      ((peers j p).coordinate = selfCoord j ↔ p.val = j.val))
    (hsendFit : ∀ j : Fin (T.source.parts T.axis),
      sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) T.extra ≤ Usize.max)
    (hsrcFit : ∀ j : Fin (T.source.parts T.axis),
      (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤ Usize.max)
    (hrecvFit : recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max)
    (srcBuf : Fin (T.source.parts T.axis) → List α)
    (sendBufSeq : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis + 1) → List α)
    (sendSlices : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → List α)
    (recvBefore recvAfter : List α)
    (hsrcBufLen : ∀ j : Fin (T.source.parts T.axis),
      (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤ (srcBuf j).length)
    (hsrcBufVal : ∀ j : Fin (T.source.parts T.axis),
      ∀ i < (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra,
        (srcBuf j)[i]? = some (T.sources before (Function.update (T.coords r) T.axis j.val) i))
    (hsendBuf0 : ∀ j : Fin (T.source.parts T.axis),
      let rj := T.rankAt (Function.update (T.coords r) T.axis j.val)
      (∀ i : Fin (sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) T.extra),
        (sendBufSeq j 0)[(wireSendEquiv T.source T.destination T.axis w
          (Function.update (T.coords r) T.axis j.val) T.extra i).val]? =
          some ((before rj).data.send i.val)) ∧
      (∀ x, sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) T.extra ≤ x →
        x < (sendBufSeq j 0).length → (sendBufSeq j 0)[x]? = some ((before rj).data.send x)))
    (hsendBufLen : ∀ (j p : Fin (T.source.parts T.axis)),
      sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) T.extra ≤
        (sendBufSeq j p.castSucc).length)
    (hpackSteps : ∀ (j p : Fin (T.source.parts T.axis)),
      let skipCoord : Option Std.Usize := if T.inPlace then none else some (selfCoord j)
      (peer_transfer_slice (peers j p) true skipCoord none extra_count = ok (.Ok none) →
        sendBufSeq j p.succ = sendBufSeq j p.castSucc) ∧
      (∀ sl, peer_transfer_slice (peers j p) true skipCoord none extra_count = ok (.Ok (some sl)) →
        ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w
            (Function.update (T.coords r) T.axis j.val) p ∧
          (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
            (sendBufSeq j p.succ)[x]? = (sendBufSeq j p.castSucc)[x]?) ∧
          ∀ (batch : Std.Usize), batch.val < T.extra →
            ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
              sl.spatial_len = ok (.Ok b) →
            ∀ (src_s dst_s : Slice α),
              src_s.length = (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen →
              dst_s.length = sl.spatial_len.val →
              (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
              (∀ i < dst_s.length, dst_s.val[i]? = (sendBufSeq j p.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 dst',
                copy_region inst inp.extent inp.outer_len false inp.start
                  inp.rs inp.stride inp.sc true 0#usize 1#usize
                  inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                ∀ i < sl.spatial_len.val, (sendBufSeq j p.succ)[b.dst_start.val + i]? = dst'.val[i]?))
    (hsliceSend : ∀ (j p : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
        ok (.Ok (some sl)) →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        (sendSlices j p)[off]? = (sendBufSeq j (Fin.last (T.source.parts T.axis)))[sl.segment_start.val + off]?)
    (hrecvBeforeIn : ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
      recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        some ((before r).data.receive i.val))
    (hrecvBeforeOut : ∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
      x < recvBefore.length → recvBefore[x]? = some ((before r).data.receive x))
    (hsliceRecv : ∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
      peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
        (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count = ok (.Ok (some sl)) →
      sl.use_send_source = false →
      ∀ off < sl.segment_end.val - sl.segment_start.val,
        recvAfter[sl.segment_start.val + off]? =
          (subSem.p2pRecv sendSlices ⟨T.coords r T.axis, T.onGrid r⟩ j)[off]?)
    (hrecvPres : ∀ x,
      (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
        peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
          (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count = ok (.Ok (some sl)) →
        sl.use_send_source = false →
        x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
      recvAfter[x]? = recvBefore[x]?) :
    let selfIdx : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
    let dExch := T.exchange before r (T.pack before r (before r).data)
    (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
      (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        some (dExch.send i.val)) ∧
    (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
      x < (sendBufSeq selfIdx 0).length →
      (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis)))[x]? = some (dExch.send x)) ∧
    (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
      (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis)))[x]? = (sendBufSeq selfIdx 0)[x]?) ∧
    (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
      recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        some (dExch.receive i.val)) ∧
    (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
      ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
      recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]?) ∧
    (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
      x < recvBefore.length → recvAfter[x]? = some (dExch.receive x)) ∧
    (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
      recvAfter[x]? = recvBefore[x]?) := by
  intro selfIdx dExch
  have hcr : Function.update (T.coords r) T.axis selfIdx.val = T.coords r :=
    Function.update_eq_self T.axis (T.coords r)
  have hrSelf : T.rankAt (Function.update (T.coords r) T.axis selfIdx.val) = r := by
    rw [hcr]; exact T.own r
  have hpackAll : ∀ j : Fin (T.source.parts T.axis),
      let cj := Function.update (T.coords r) T.axis j.val
      let rj := T.rankAt cj
      ∀ i : Fin (sendLen T.source T.destination T.axis cj T.extra),
        (sendBufSeq j (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w cj T.extra i).val]? =
          some ((T.pack before rj (before rj).data).send i.val) := by
    intro j
    have hpackAux : ∀ (cj : Fin M → ℕ) (rj : Fin k),
        T.coords rj = cj →
        cj T.axis = j.val →
        (src_local_len j).val = (T.source.layout cj).localLen →
        (∀ p : Fin (T.source.parts T.axis),
          (peers j p).send_len.val = sendSize T.source T.destination T.axis cj p.val ∧
          (peers j p).send_displacement.val = sendDisp T.source T.destination T.axis cj p.val ∧
          ((peers j p).coordinate = selfCoord j ↔ p.val = j.val)) →
        sendLen T.source T.destination T.axis cj T.extra ≤ Usize.max →
        (T.source.layout cj).localLen * T.extra ≤ Usize.max →
        (T.source.layout cj).localLen * T.extra ≤ (srcBuf j).length →
        (∀ i < (T.source.layout cj).localLen * T.extra, (srcBuf j)[i]? = some (T.sources before cj i)) →
        (∀ i : Fin (sendLen T.source T.destination T.axis cj T.extra),
          (sendBufSeq j 0)[(wireSendEquiv T.source T.destination T.axis w cj T.extra i).val]? =
            some ((before rj).data.send i.val)) →
        (∀ x, sendLen T.source T.destination T.axis cj T.extra ≤ x →
          x < (sendBufSeq j 0).length → (sendBufSeq j 0)[x]? = some ((before rj).data.send x)) →
        (∀ p : Fin (T.source.parts T.axis),
          sendLen T.source T.destination T.axis cj T.extra ≤ (sendBufSeq j p.castSucc).length) →
        (∀ p : Fin (T.source.parts T.axis),
          let skipCoord : Option Std.Usize := if T.inPlace then none else some (selfCoord j)
          (peer_transfer_slice (peers j p) true skipCoord none extra_count = ok (.Ok none) →
            sendBufSeq j p.succ = sendBufSeq j p.castSucc) ∧
          (∀ sl, peer_transfer_slice (peers j p) true skipCoord none extra_count = ok (.Ok (some sl)) →
            ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w cj p ∧
              (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
                (sendBufSeq j p.succ)[x]? = (sendBufSeq j p.castSucc)[x]?) ∧
              ∀ (batch : Std.Usize), batch.val < T.extra →
                ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
                  sl.spatial_len = ok (.Ok b) →
                ∀ (src_s dst_s : Slice α),
                  src_s.length = (T.source.layout cj).localLen →
                  dst_s.length = sl.spatial_len.val →
                  (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
                  (∀ i < dst_s.length, dst_s.val[i]? = (sendBufSeq j p.castSucc)[b.dst_start.val + i]?) →
                  ∀ c1 c2 dst',
                    copy_region inst inp.extent inp.outer_len false inp.start
                      inp.rs inp.stride inp.sc true 0#usize 1#usize
                      inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                    ∀ i < sl.spatial_len.val, (sendBufSeq j p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
        ∀ i : Fin (sendLen T.source T.destination T.axis cj T.extra),
          (sendBufSeq j (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w cj T.extra i).val]? =
            some ((T.pack before rj (before rj).data).send i.val) := by
      intro cj rj hcj hct hloc hp hsf hsr hbl hbv hb0a hb0b hblp hps
      subst hcj
      exact ((setting_pack_final (inst := inst) T rj w before (before rj).data (selfCoord j) (peers j)
        extra_count (src_local_len j) hex hloc
        (fun p => by
          obtain ⟨h1, h2, h3⟩ := hp p
          exact ⟨h1, h2, by rwa [hct]⟩)
        hsf hsr).2 (srcBuf j) (sendBufSeq j) hbl hbv hb0a hb0b hblp hps).1
    exact hpackAux (Function.update (T.coords r) T.axis j.val)
      (T.rankAt (Function.update (T.coords r) T.axis j.val))
      (hfibre j) (Function.update_self T.axis j.val (T.coords r)) (hsrcLoc j)
      (fun p => let h := hpeers j p; ⟨h.1, h.2.1, h.2.2.2.2⟩)
      (hsendFit j) (hsrcFit j) (hsrcBufLen j) (hsrcBufVal j)
      (hsendBuf0 j).1 (hsendBuf0 j).2 (hsendBufLen j) (hpackSteps j)
  have hpackNonSelf : ∀ j : Fin (T.source.parts T.axis),
      ∀ i : Fin (sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) extra_count.val),
        ((PeerSlot.peerEquiv (T.source.parts T.axis) extra_count.val
          (sendSize T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val))).symm i).1.val ≠ j.val →
        (sendBufSeq j (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w (Function.update (T.coords r) T.axis j.val) extra_count.val i).val]? =
          some (sendBuffer T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) extra_count.val
            (T.sources before) i) := by
    intro j
    have haux : ∀ (e1 e2 : ℕ) (he : e1 = e2),
        (∀ i : Fin (sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) e2),
          (sendBufSeq j (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w
            (Function.update (T.coords r) T.axis j.val) e2 i).val]? =
            some ((T.pack before (T.rankAt (Function.update (T.coords r) T.axis j.val))
              (before (T.rankAt (Function.update (T.coords r) T.axis j.val))).data).send i.val)) →
        e2 = T.extra →
        ∀ i : Fin (sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) e1),
          ((PeerSlot.peerEquiv (T.source.parts T.axis) e1
            (sendSize T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val))).symm i).1.val ≠ j.val →
          (sendBufSeq j (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w
            (Function.update (T.coords r) T.axis j.val) e1 i).val]? =
            some (sendBuffer T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) e1
              (T.sources before) i) := by
      rintro e1 _ rfl hall he2 i hne
      rw [hall i]
      congr 1
      have hcj : T.coords (T.rankAt (Function.update (T.coords r) T.axis j.val)) =
          Function.update (T.coords r) T.axis j.val := hfibre j
      have hct : (Function.update (T.coords r) T.axis j.val) T.axis = j.val :=
        Function.update_self T.axis j.val (T.coords r)
      have hpackEq : ∀ (e : ℕ), e = T.extra →
          ∀ (i' : Fin (sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) e)),
          ((PeerSlot.peerEquiv (T.source.parts T.axis) e
            (sendSize T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val))).symm i').1.val ≠ j.val →
          (T.pack before (T.rankAt (Function.update (T.coords r) T.axis j.val))
            (before (T.rankAt (Function.update (T.coords r) T.axis j.val))).data).send i'.val =
          sendBuffer T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) e
            (T.sources before) i' := by
        intro e he i' hne'
        have hlt : i'.val < sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) T.extra := by
          rw [← he]; exact i'.isLt
        unfold Setting.pack
        simp only [hcj, hlt, ↓reduceDIte, hct]
        have haux2 : ∀ (c' : Fin M → ℕ) (hc' : c' = Function.update (T.coords r) T.axis j.val)
            (e' : ℕ) (he' : e = e')
            (a : Fin (sendLen T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) e))
            (b : Fin (sendLen T.source T.destination T.axis c' e')),
            a.val = b.val →
            ((PeerSlot.peerEquiv (T.source.parts T.axis) e
              (sendSize T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val))).symm a).1.val ≠ j.val →
            (if T.inPlace = false ∧
                ((PeerSlot.peerEquiv (T.source.parts T.axis) e'
                  (sendSize T.source T.destination T.axis c')).symm b).1.val = j.val
              then (before (T.rankAt (Function.update (T.coords r) T.axis j.val))).data.send b.val
              else sendBuffer T.source T.destination T.axis c' e' (T.sources before) b) =
            sendBuffer T.source T.destination T.axis (Function.update (T.coords r) T.axis j.val) e
              (T.sources before) a := by
          rintro _ rfl _ rfl a b hab hne0
          have : a = b := Fin.ext hab
          subst this
          simp [hne0]
        exact haux2 _ hcj T.extra he i' ⟨i'.val, by rwa [hcj]⟩ rfl hne'
      exact hpackEq e1 he2 i hne
    exact haux extra_count.val T.extra hex (hpackAll j) rfl
  obtain ⟨_, _, hbridge⟩ :=
    p2p_exchange_wire_bridge T.source T.destination T.axis subSem w (T.coords r) (T.onGrid r)
      extra_count (T.sources before) peers selfCoord hpeers
      (fun j => by rw [hex]; exact hsendFit j) (by rw [hex]; exact hrecvFit)
  obtain ⟨hrecvPeer, hrecvSelf, hrecvTail⟩ :=
    hbridge (fun j => sendBufSeq j (Fin.last (T.source.parts T.axis))) sendSlices recvBefore recvAfter
      hpackNonSelf hsliceSend hsliceRecv hrecvPres
  have hpackTailSelf :
      (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
        x < (sendBufSeq selfIdx 0).length →
        (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis)))[x]? = some (dExch.send x)) ∧
      (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
        (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis)))[x]? = (sendBufSeq selfIdx 0)[x]?) := by
    have hsend0Self :
        ∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
          (sendBufSeq selfIdx 0)[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
            some ((before r).data.send i.val) := by
      have haux : ∀ (c0 : Fin M → ℕ), c0 = T.coords r →
          (∀ i : Fin (sendLen T.source T.destination T.axis c0 T.extra),
            (sendBufSeq selfIdx 0)[(wireSendEquiv T.source T.destination T.axis w c0 T.extra i).val]? =
              some ((before (T.rankAt c0)).data.send i.val)) →
          ∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
            (sendBufSeq selfIdx 0)[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
              some ((before r).data.send i.val) := by
        rintro _ rfl h i; simpa [T.own r] using h i
      exact haux (Function.update (T.coords r) T.axis selfIdx.val) hcr (hsendBuf0 selfIdx).1
    have hsp := (setting_pack_final (inst := inst) T r w before (before r).data (selfCoord selfIdx)
      (peers selfIdx) extra_count (src_local_len selfIdx) hex
      (by simpa [hcr] using hsrcLoc selfIdx)
      (fun p => by
        obtain ⟨h1, h2, _, _, h3⟩ := hpeers selfIdx p
        rw [hcr] at h1 h2
        exact ⟨h1, h2, by simpa [selfIdx] using h3⟩)
      (by simpa [hcr] using hsendFit selfIdx)
      (by simpa [hcr] using hsrcFit selfIdx)).2
      (srcBuf selfIdx) (sendBufSeq selfIdx)
      (by simpa [hcr] using hsrcBufLen selfIdx)
      (by simpa [hcr] using hsrcBufVal selfIdx)
      hsend0Self
      (by simpa [hcr, T.own r] using (hsendBuf0 selfIdx).2)
      (by simpa [hcr] using hsendBufLen selfIdx)
      (by simpa [hcr] using hpackSteps selfIdx)
    exact ⟨fun x hx hlt => by simpa [dExch, Setting.exchange] using hsp.2.1 x hx hlt, hsp.2.2.1⟩
  have hselfRecv : ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
      ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
      recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? := by
    have hselfRecvAux : ∀ (e1 e2 : ℕ) (he : e1 = e2),
        (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) e1),
          ((PeerSlot.peerEquiv (T.source.parts T.axis) e1
            (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
          recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) e1 i).val]? =
            recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) e1 i).val]?) →
        ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) e2),
          ((PeerSlot.peerEquiv (T.source.parts T.axis) e2
            (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
          recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) e2 i).val]? =
            recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) e2 i).val]? := by
      rintro e1 _ rfl h; exact h
    exact hselfRecvAux extra_count.val T.extra hex hrecvSelf
  have hrecvTail' : ∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
      recvAfter[x]? = recvBefore[x]? := fun x hx => hrecvTail x (by rw [hex]; exact hx)
  refine ⟨?_, hpackTailSelf.1, hpackTailSelf.2, ?_, hselfRecv, ?_, hrecvTail'⟩
  · have hselfAux : ∀ (c0 : Fin M → ℕ), c0 = T.coords r →
        (∀ i : Fin (sendLen T.source T.destination T.axis c0 T.extra),
          (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w c0 T.extra i).val]? =
            some ((T.pack before (T.rankAt c0) (before (T.rankAt c0)).data).send i.val)) →
        ∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
          (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis)))[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
            some (dExch.send i.val) := by
      rintro _ rfl hall i
      simpa [dExch, Setting.exchange, T.own r] using hall i
    exact hselfAux (Function.update (T.coords r) T.axis selfIdx.val) hcr (hpackAll selfIdx)
  · intro i
    by_cases hself : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis
    · rw [hselfRecv i hself, hrecvBeforeIn i, T.exchange_receive_self before r _ i.val i.isLt hself]
      rfl
    · have hpeerAux : ∀ (e1 e2 : ℕ) (he : e1 = e2),
          (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) e1),
            ((PeerSlot.peerEquiv (T.source.parts T.axis) e1
              (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
            recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) e1 i).val]? =
              some (exchangedBuffer T.source T.destination T.axis (T.coords r) (T.onGrid r) e1
                (T.sources before) i)) →
          ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) e2),
            ((PeerSlot.peerEquiv (T.source.parts T.axis) e2
              (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
            recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) e2 i).val]? =
              some (exchangedBuffer T.source T.destination T.axis (T.coords r) (T.onGrid r) e2
                (T.sources before) i) := by
        rintro e1 _ rfl h; exact h
      rw [hpeerAux extra_count.val T.extra hex hrecvPeer i hself,
        T.exchange_receive_peer before r _ i.val i.isLt hself]
  · intro x hx hlt
    rw [hrecvTail' x hx, hrecvBeforeOut x hx hlt]
    simp [dExch, Setting.exchange, Setting.pack, not_lt.mpr hx]

/-! ## `TransposeExecution.Setting.program` (`execute_views` and `execute_in_place`) -/

/-- **`TransposeExecution.Setting.program`** (`PointToPointTransposePlan::execute_views`,
observation `trace`): full staged monadic trace of `(T.program calls before r).run (before r)`
under `MpiSemantics`:
1. Header agreement (`expand_for_max` -> `sem.allreduceMax` -> `paired_max_agrees`).
   - Header mismatch exits immediately with `(.error .collectiveDescriptorMismatch, before r)`.
2. Agreed-header continuation:
   - `prepare_execution` (`views_gate`, `cache_hit`, `ensure_workspace` / `exchange_requirements` +
     `fill_exchange_counts` + `check_peer_regions`) + `local_reservation_failed` + descriptor chunks
     and tail/bits reduction (`expand_for_max` -> `sem.allreduceMax` -> `paired_max_agrees` ->
     `preflight_outcome` -> `finishOutcome`) determine `T.agreed calls before r` and
     `T.cached calls before r`.
   - On `T.agreed calls before r = .error e`: exits with
     `(.error e, ⟨(before r).data, T.cached calls before r⟩)`, leaving caller buffers and layout
     unchanged before any pack or exchange post.
   - On `T.agreed calls before r = .ok v`: exits with
     `(.ok (), ⟨T.commit r (T.unpack r (T.exchange before r (T.pack before r (before r).data))),
      T.cached calls before r⟩)`, and stages `pack_source` (`skip_self = true`) ->
     `subSem.p2pRecv` -> `unpack_views` (`Serial` and parallel `Exec` slab-split) writing every
     active and tail slot of the post-state storage while keeping `active` and `source` unchanged. -/
theorem setting_program_views_final {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}
    (sem : MpiSemantics k) (T : Setting (n + 1) M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = false)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        ∃ trace : List (P2pEvent (T.source.parts T.axis)),
          trace = [.allreduceHeader 10] ∧
          (T.program calls before r).run (before r) =
            (.error .collectiveDescriptorMismatch, before r) ∧
          PreflightPreservesStateOnError (T.agreed calls before)
            (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (sourceMatches destinationMatches : Bool) (sourceExtra destinationExtra : Slice Std.Usize),
          sourceMatches = decide ((T.locals r).views.1 = (T.locals r).planSource) →
          destinationMatches = decide ((T.locals r).views.2 = (T.locals r).planDestination) →
          vals sourceExtra = (T.locals r).extras.1 →
          vals destinationExtra = (T.locals r).extras.2 →
          ∃ g, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                some (T.check r (before r)) ∧
              T.cached calls before r = (before r).cache) ∧
            (g = .Ok () → ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
              ∃ hit, cache_hit a.cached a.key = ok hit ∧
                (hit = true → ∃ w,
                  ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                  resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                    some (T.check r (before r)) ∧
                  a.cached.map keyModel = T.cached calls before r) ∧
                (hit = false →
                  ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                  (∀ e, r1 = .Err e →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                      some (T.check r (before r)) ∧
                    a.cached.map keyModel = T.cached calls before r) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = false →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                      (.Err .PreparationFailed) = some (T.check r (before r)) ∧
                    T.cached calls before r = none) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                    ∃ r2,
                      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                        a.selfIndex sc sd rc rd = ok r2 ∧
                      (∀ e, r2.1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r)) ∧
                        T.cached calls before r = none) ∧
                      (r2.1 = .Ok () →
                        ∃ r3,
                          check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                            a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                            a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                          (∀ e, r3 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r)) ∧
                            T.cached calls before r = none) ∧
                          (r3 = .Ok () →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                              some (T.check r (before r)) ∧
                            some (keyModel a.key) = T.cached calls before r)))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r)) =
                  T.agreed calls before r) ∧
        (∀ e, T.agreed calls before r = .error e →
          ∃ trace : List (P2pEvent (T.source.parts T.axis)),
            trace = preflightWireEvents (calls r).words.length ∧
            (T.program calls before r).run (before r) =
              (.error e, ⟨(before r).data, T.cached calls before r⟩) ∧
            PreflightPreservesStateOnError (T.agreed calls before)
              (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
        (∀ v, T.agreed calls before r = .ok v →
          (T.program calls before r).run (before r) =
            (.ok (), ⟨T.commit r (T.unpack r (T.exchange before r (T.pack before r (before r).data))),
              T.cached calls before r⟩) ∧
          ((T.program calls before r).run (before r)).2.data.active = (before r).data.active ∧
          ((T.program calls before r).run (before r)).2.data.source = (before r).data.source ∧
          ∀ (subSem : MpiSemantics (T.source.parts T.axis)) (w : Equiv.Perm (Fin (n + 1)))
            (extra_count dst_local_len : Std.Usize)
            (src_local_len : Fin (T.source.parts T.axis) → Std.Usize)
            (self_ranges : Slice AxisRange)
            (peers : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → PeerSegment)
            (selfCoord : Fin (T.source.parts T.axis) → Std.Usize),
            extra_count.val = T.extra →
            (∀ j : Fin (T.source.parts T.axis),
              T.coords (T.rankAt (Function.update (T.coords r) T.axis j.val)) =
                Function.update (T.coords r) T.axis j.val) →
            starts self_ranges =
              List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).lo →
            ends self_ranges =
              List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).hi →
            (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size ≤ Usize.max →
            (∀ j : Fin (T.source.parts T.axis),
              (src_local_len j).val =
                (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen) →
            dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
            (∀ (j p : Fin (T.source.parts T.axis)),
              let cj := Function.update (T.coords r) T.axis j.val
              (peers j p).send_len.val = sendSize T.source T.destination T.axis cj p.val ∧
              (peers j p).send_displacement.val = sendDisp T.source T.destination T.axis cj p.val ∧
              (peers j p).receive_len.val = recvSize T.source T.destination T.axis cj p.val ∧
              (peers j p).receive_displacement.val = recvDisp T.source T.destination T.axis cj p.val ∧
              ((peers j p).coordinate = selfCoord j ↔ p.val = j.val)) →
            (∀ j : Fin (T.source.parts T.axis),
              sendLen T.source T.destination T.axis
                (Function.update (T.coords r) T.axis j.val) T.extra ≤ Usize.max) →
            (∀ j : Fin (T.source.parts T.axis),
              (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                Usize.max) →
            (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
            recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
            ∀ (srcBuf : Fin (T.source.parts T.axis) → List α)
              (sendBufSeq : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis + 1) → List α)
              (sendSlices : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → List α)
              (recvBefore recvAfter dstBefore dstAfterSelf : List α)
              (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
              (∀ j : Fin (T.source.parts T.axis),
                (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                  (srcBuf j).length) →
              (∀ j : Fin (T.source.parts T.axis),
                ∀ i < (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra,
                  (srcBuf j)[i]? =
                    some (T.sources before (Function.update (T.coords r) T.axis j.val) i)) →
              (∀ j : Fin (T.source.parts T.axis),
                let rj := T.rankAt (Function.update (T.coords r) T.axis j.val)
                (∀ i : Fin (sendLen T.source T.destination T.axis
                    (Function.update (T.coords r) T.axis j.val) T.extra),
                  (sendBufSeq j 0)[(wireSendEquiv T.source T.destination T.axis w
                    (Function.update (T.coords r) T.axis j.val) T.extra i).val]? =
                    some ((before rj).data.send i.val)) ∧
                (∀ x, sendLen T.source T.destination T.axis
                    (Function.update (T.coords r) T.axis j.val) T.extra ≤ x →
                  x < (sendBufSeq j 0).length →
                  (sendBufSeq j 0)[x]? = some ((before rj).data.send x))) →
              (∀ (j p : Fin (T.source.parts T.axis)),
                sendLen T.source T.destination T.axis
                  (Function.update (T.coords r) T.axis j.val) T.extra ≤
                  (sendBufSeq j p.castSucc).length) →
              (∀ (j p : Fin (T.source.parts T.axis)),
                (peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                    ok (.Ok none) →
                  sendBufSeq j p.succ = sendBufSeq j p.castSucc) ∧
                (∀ sl, peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                    ok (.Ok (some sl)) →
                  ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w
                      (Function.update (T.coords r) T.axis j.val) p ∧
                    (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
                      (sendBufSeq j p.succ)[x]? = (sendBufSeq j p.castSucc)[x]?) ∧
                    ∀ (batch : Std.Usize), batch.val < T.extra →
                      ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
                        sl.spatial_len = ok (.Ok b) →
                      ∀ (src_s dst_s : Slice α),
                        src_s.length =
                          (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen →
                        dst_s.length = sl.spatial_len.val →
                        (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
                        (∀ i < dst_s.length,
                          dst_s.val[i]? = (sendBufSeq j p.castSucc)[b.dst_start.val + i]?) →
                        ∀ c1 c2 dst',
                          copy_region inst inp.extent inp.outer_len false inp.start
                            inp.rs inp.stride inp.sc true 0#usize 1#usize
                            inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                          ∀ i < sl.spatial_len.val,
                            (sendBufSeq j p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
              (∀ (j p : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                  ok (.Ok (some sl)) →
                ∀ off < sl.segment_end.val - sl.segment_start.val,
                  (sendSlices j p)[off]? =
                    (sendBufSeq j (Fin.last (T.source.parts T.axis)))[sl.segment_start.val + off]?) →
              recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ recvAfter.length →
              (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  some ((before r).data.receive i.val)) →
              (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                x < recvBefore.length → recvBefore[x]? = some ((before r).data.receive x)) →
              (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                  (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                  ok (.Ok (some sl)) →
                sl.use_send_source = false →
                ∀ off < sl.segment_end.val - sl.segment_start.val,
                  recvAfter[sl.segment_start.val + off]? =
                    (subSem.p2pRecv sendSlices ⟨T.coords r T.axis, T.onGrid r⟩ j)[off]?) →
              (∀ x,
                (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                  peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                    ok (.Ok (some sl)) →
                  sl.use_send_source = false →
                  x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
                recvAfter[x]? = recvBefore[x]?) →
              dstBuf 0 = dstAfterSelf →
              (T.destination.layout (T.coords r)).localLen * T.extra ≤ dstBefore.length →
              (∀ x < dstBefore.length, dstBefore[x]? = some ((before r).data.storage x)) →
              (∀ j : Fin (T.source.parts T.axis),
                (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
              (T.extra = 0 → dstAfterSelf = dstBefore) →
              (∀ spU, 0 < T.extra → region_spatial_len self_ranges = ok (.Ok spU) →
                (spU.val = 0 → dstAfterSelf = dstBefore) ∧
                (0 < spU.val →
                  ∃ (selfInp : SelfCopyInputs n),
                    selfInp.Valid T.source T.destination T.axis (T.coords r) ∧
                    (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                        dstAfterSelf[x]? = dstBefore[x]?) ∧
                      ∃ chunks : List (ℕ × ℕ),
                        CoversSlabs T.extra chunks ∧
                        ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                          ∀ (src_batch dst_batch : Std.Usize),
                            src_batch.val = ch.1 + i → dst_batch.val = i →
                            ∀ b, batch_block_bounds src_batch 0#usize
                                (src_local_len ⟨T.coords r T.axis, T.onGrid r⟩) dst_batch 0#usize
                                dst_local_len = ok (.Ok b) →
                              ∀ (src_s dst_s : Slice α),
                                src_s.length = (T.source.layout (T.coords r)).localLen →
                                dst_s.length = (T.destination.layout (T.coords r)).localLen →
                                (∀ i < src_s.length,
                                  src_s.val[i]? =
                                    (srcBuf ⟨T.coords r T.axis, T.onGrid r⟩)[b.src_start.val + i]?) →
                                (∀ y < dst_s.length, dst_s.val[y]? =
                                  dstBefore[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                    b.dst_start.val + y]?) →
                                ∀ c1 c2 dst',
                                  copy_region inst selfInp.extent selfInp.outer_len false
                                    selfInp.sstart selfInp.srs selfInp.sstride selfInp.sc false
                                    selfInp.dstart selfInp.drs selfInp.dstride selfInp.dc src_s dst_s =
                                    ok (.Ok (), c1, c2, dst') →
                                  ∀ y < (T.destination.layout (T.coords r)).localLen,
                                    dstAfterSelf[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                      b.dst_start.val + y]? = dst'.val[y]?)
                    ∨
                    (T.extra = 1 ∧
                      (∀ x, (T.destination.layout (T.coords r)).localLen ≤ x →
                        dstAfterSelf[x]? = dstBefore[x]?) ∧
                      ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                          ok (.Ok (some split)) ∧
                      ∀ b, batch_block_bounds 0#usize 0#usize
                          (src_local_len ⟨T.coords r T.axis, T.onGrid r⟩) 0#usize 0#usize
                          dst_local_len = ok (.Ok b) →
                      ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
                      ∃ slabs : List (ℕ × ℕ),
                        CoversSlabs
                          ((sendRegion T.source T.destination T.axis (T.coords r)
                            (T.coords r T.axis)).ext ax) slabs ∧
                        (∀ x < (T.destination.layout (T.coords r)).localLen,
                          x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                          dstAfterSelf[x]? = dstBefore[x]?) ∧
                        ∀ (src_s dst_s : Slice α),
                          src_s.length = (T.source.layout (T.coords r)).localLen →
                          dst_s.length = (T.destination.layout (T.coords r)).localLen →
                          (∀ i < src_s.length,
                            src_s.val[i]? = (srcBuf ⟨T.coords r T.axis, T.onGrid r⟩)[i]?) →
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
                                selfInp.sstride selfInp.sc false dsum.start dsum.run_stride
                                selfInp.dstride selfInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                              ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?)))) →
              (∀ j : Fin (T.source.parts T.axis),
                (peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) none extra_count =
                    ok (.Ok none) →
                  dstBuf j.succ = dstBuf j.castSucc) ∧
                (∀ sl, peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) none extra_count =
                    ok (.Ok (some sl)) →
                  ∃ (peerInp : UnpackPeerInputs n),
                    peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                    (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                        (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                      ∃ chunks : List (ℕ × ℕ),
                        CoversSlabs T.extra chunks ∧
                        ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                          ∀ (src_batch dst_batch : Std.Usize),
                            src_batch.val = ch.1 + i → dst_batch.val = i →
                            ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len
                                dst_batch 0#usize dst_local_len = ok (.Ok b) →
                              ∀ (src_s dst_s : Slice α),
                                src_s.length = sl.spatial_len.val →
                                dst_s.length = (T.destination.layout (T.coords r)).localLen →
                                (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                                (∀ y < dst_s.length, dst_s.val[y]? =
                                  (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                    b.dst_start.val + y]?) →
                                ∀ c1 c2 dst',
                                  copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                                    peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                                    peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                                    ok (.Ok (), c1, c2, dst') →
                                  ∀ y < (T.destination.layout (T.coords r)).localLen,
                                    (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                      b.dst_start.val + y]? = dst'.val[y]?)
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
                        CoversSlabs
                          ((permuteRegion w (recvRegion T.source T.destination T.axis (T.coords r)
                            j.val)).ext ax) slabs ∧
                        (∀ x < (T.destination.layout (T.coords r)).localLen,
                          x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                          (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                        ∀ (src_s dst_s : Slice α),
                          src_s.length = sl.spatial_len.val →
                          dst_s.length = (T.destination.layout (T.coords r)).localLen →
                          (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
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
                              slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                                peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                                ok (.Ok dsum, dext) →
                              copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                                peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                              ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
              (∃ trace : List (P2pEvent (T.source.parts T.axis)),
                trace = preflightWireEvents (calls r).words.length ++
                  ordinaryViewsPayloadEvents
                  (sendLen T.source T.destination T.axis (T.coords r) T.extra)
                  (recvLen T.source T.destination T.axis (T.coords r) T.extra)
                  (orderedRecvPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                    (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count)
                  (orderedSendPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                    (T.coords r T.axis) (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count) ∧
                (∀ j : Fin (T.source.parts T.axis),
                  recvTailCursor (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                    (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count j.val =
                    recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra) ∧
                recvTailCursor (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                  (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count (T.source.parts T.axis) =
                  recvLen T.source T.destination T.axis (T.coords r) T.extra ∧
                orderedRecvPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                  (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count =
                  ((List.finRange (T.source.parts T.axis)).filterMap fun j =>
                    if j.val ≠ T.coords r T.axis ∧
                        recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
                      some (j, recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                               recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                                 recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
                    else none) ∧
                orderedSendPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                  (T.coords r T.axis) (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count =
                  ((rotatedPeerOrder (T.source.parts T.axis) (T.coords r T.axis)).filterMap fun j =>
                    if j.val ≠ T.coords r T.axis ∧
                        sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
                      some (j, sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                               sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                                 sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
                    else none)) ∧
              (∀ slot < dstBefore.length,
                (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
                  some (((T.program calls before r).run (before r)).2.data.storage slot)) ∧
              (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
                (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = dstBefore[slot]?) ∧
              (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
                (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[
                  (wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  some (((T.program calls before r).run (before r)).2.data.send i.val)) ∧
              (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                x < (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0).length →
                (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                  some (((T.program calls before r).run (before r)).2.data.send x)) ∧
              (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0)[x]?) ∧
              (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  some (((T.program calls before r).run (before r)).2.data.receive i.val)) ∧
              (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                  (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
                recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]?) ∧
              (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                x < recvBefore.length → recvAfter[x]? = some (((T.program calls before r).run (before r)).2.data.receive x)) ∧
              (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                recvAfter[x]? = recvBefore[x]?))) := by
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    setting_agreed_views_final sem T hmode hinPlace calls before r
      headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ?_⟩
  · have hrun := T.run_error calls before r (hheadBad hbad).1
    unfold Setting.run at hrun
    exact ⟨[.allreduceHeader 10], rfl, by rw [hrun, (hheadBad hbad).2],
      T.run_preserves_on_error calls before⟩
  · refine ⟨(hheadOk hok).1, (hheadOk hok).2, fun e herr => ?_, fun v hv => ?_⟩
    · exact ⟨preflightWireEvents (calls r).words.length, rfl,
        T.run_error calls before r herr, T.run_preserves_on_error calls before⟩
    · have hrun : (T.program calls before r).run (before r) =
          (.ok (), ⟨T.commit r (T.unpack r (T.exchange before r (T.pack before r (before r).data))),
            T.cached calls before r⟩) := T.run_ok calls before r hv
      refine ⟨hrun, by rw [hrun]; simp [Setting.commit, Setting.unpack, Setting.exchange, Setting.pack, hinPlace],
        by rw [hrun]; simp [Setting.commit, Setting.unpack, Setting.exchange, Setting.pack], ?_⟩
      intro subSem w extra_count dst_local_len src_local_len self_ranges peers selfCoord
        hex hfibre hstarts hends hszFit hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit
        srcBuf sendBufSeq sendSlices recvBefore recvAfter dstBefore dstAfterSelf dstBuf
        hsrcBufLen hsrcBufVal hsendBuf0 hsendBufLen hpackSteps hsliceSend hrecvLen
        hrecvBeforeIn hrecvBeforeOut hsliceRecv hrecvPres hdst0 hdstBeforeLen hdstBeforeVal
        hdstBufLen hselfZero hselfStep hunpackSteps
      set selfIdx : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
      have hcr : Function.update (T.coords r) T.axis selfIdx.val = T.coords r :=
        Function.update_eq_self T.axis (T.coords r)
      have hpeersSelf : ∀ j : Fin (T.source.parts T.axis),
          (peers selfIdx j).send_len.val = sendSize T.source T.destination T.axis (T.coords r) j.val ∧
          (peers selfIdx j).send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) j.val ∧
          (peers selfIdx j).receive_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
          (peers selfIdx j).receive_displacement.val = recvDisp T.source T.destination T.axis (T.coords r) j.val ∧
          ((peers selfIdx j).coordinate = selfCoord selfIdx ↔ j.val = T.coords r T.axis) := by
        intro j
        obtain ⟨h1, h2, h3, h4, h5⟩ := hpeers selfIdx j
        rw [hcr] at h1 h2 h3 h4
        exact ⟨h1, h2, h3, h4, by simpa [selfIdx] using h5⟩
      obtain ⟨hsendActive, hsendTailVal, hsendTailFrame, hrecvAll, hrecvSelfFrame,
          hrecvTailVal, hrecvTailFrame⟩ :=
        setting_pack_to_exchange_bridge (inst := inst) T before r subSem w extra_count
          src_local_len peers selfCoord hex hfibre hsrcLoc hpeers hsendFit hsrcFit hrecvFit
          srcBuf sendBufSeq sendSlices recvBefore recvAfter hsrcBufLen hsrcBufVal hsendBuf0
          hsendBufLen (by simpa [hinPlace] using hpackSteps) hsliceSend
          hrecvBeforeIn hrecvBeforeOut hsliceRecv hrecvPres
      set dExch := T.exchange before r (T.pack before r (before r).data)
      have hsrcSelf : ∀ i < (T.source.layout (T.coords r)).localLen * T.extra,
          (srcBuf selfIdx)[i]? = some (dExch.source i) := by
        intro i hi
        have h1 := hsrcBufVal selfIdx i (by simpa [hcr] using hi)
        rw [hcr] at h1
        simpa [dExch, Setting.exchange, Setting.pack, Setting.sources, T.own r,
          Setting.input, hinPlace] using h1
      have hrecvPeer : ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
          ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
            (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
          recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
            some (dExch.receive i.val) := fun i _ => hrecvAll i
      have hunp := (setting_unpack_views_final (inst := inst) T r dExch hinPlace w extra_count
        (src_local_len selfIdx) dst_local_len self_ranges (selfCoord selfIdx) (peers selfIdx)
        hex hstarts hends hszFit (by simpa [hcr] using hsrcLoc selfIdx) hdstLoc
        (fun j => by
          obtain ⟨_, _, hrl, hrd, hsc⟩ := hpeersSelf j
          exact ⟨hrl, hrd, hsc⟩)
        (by simpa [hcr] using hsrcFit selfIdx) hdstFit hrecvFit).2.2.2.2.2.2
        (srcBuf selfIdx) recvAfter dstBefore dstAfterSelf dstBuf hdst0
        (by simpa [hcr] using hsrcBufLen selfIdx) hsrcSelf hrecvLen hrecvPeer
        hdstBeforeLen (by simpa [dExch, Setting.exchange, Setting.pack] using hdstBeforeVal)
        hdstBufLen hselfZero hselfStep hunpackSteps
      have hcur : ∀ k ≤ T.source.parts T.axis,
          recvTailCursor (peers selfIdx) (selfCoord selfIdx) extra_count k =
            PeerSlot.disp (recvSize T.source T.destination T.axis (T.coords r)) k * T.extra := by
        intro k hk
        simpa [hex] using recvTailCursor_eq T.source T.destination T.axis (T.coords r) extra_count
          (peers selfIdx) (selfCoord selfIdx) hpeersSelf
          (by rw [hex, ← hcr]; exact hsendFit selfIdx) (by rw [hex]; exact hrecvFit) k hk
      have hrecvOrd : orderedRecvPosts (peers selfIdx) (selfCoord selfIdx) extra_count =
          ((List.finRange (T.source.parts T.axis)).filterMap fun j =>
            if j.val ≠ T.coords r T.axis ∧
                recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
              some (j, recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                       recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                         recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
            else none) := by
        simpa [hex] using orderedRecvPosts_eq_coord T.source T.destination T.axis (T.coords r)
          extra_count (peers selfIdx) (selfCoord selfIdx) hpeersSelf
          (by rw [hex, ← hcr]; exact hsendFit selfIdx) (by rw [hex]; exact hrecvFit)
      have hsendOrd : orderedSendPosts (peers selfIdx) (T.coords r T.axis) (selfCoord selfIdx) extra_count =
          ((rotatedPeerOrder (T.source.parts T.axis) (T.coords r T.axis)).filterMap fun j =>
            if j.val ≠ T.coords r T.axis ∧
                sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
              some (j, sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                       sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                         sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
            else none) := by
        simpa [hex] using orderedSendPosts_eq_coord T.source T.destination T.axis (T.coords r)
          (T.coords r T.axis) extra_count (peers selfIdx) (selfCoord selfIdx) hpeersSelf
          (by rw [hex, ← hcr]; exact hsendFit selfIdx)
      refine ⟨⟨_, rfl, fun j => hcur j.val (Nat.le_of_lt j.isLt),
          hcur (T.source.parts T.axis) (Nat.le_refl _), hrecvOrd, hsendOrd⟩,
        fun slot hlen => by rw [hrun]; simpa [Setting.commit, dExch] using hunp.1 slot hlen,
        hunp.2,
        fun i => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hsendActive i,
        fun x hx hlt => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hsendTailVal x hx hlt,
        hsendTailFrame,
        fun i => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hrecvAll i,
        hrecvSelfFrame,
        fun x hx hlt => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hrecvTailVal x hx hlt,
        hrecvTailFrame⟩

/-- **`TransposeExecution.Setting.program`** (`PointToPointTransposePlan::execute_in_place`,
observation `trace`): full staged monadic trace of `(T.program calls before r).run (before r)`
under `MpiSemantics`, composing `begin_execute_agreement` -> `prepare_in_place` (`active_layout`,
`in_place_gate`, `prepare_common`) -> `local_reservation_failed` + descriptor/bits agreement ->
(`pack_source` with `skip_self = false`) -> `subSem.p2pRecv` -> `begin_write` -> `unpack_in_place`
(`Serial` and parallel `Exec` slab-split) -> `commit_layout`. -/
theorem setting_program_in_place_final {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}
    (sem : MpiSemantics k) (T : Setting (n + 1) M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = true)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        ∃ trace : List (P2pEvent (T.source.parts T.axis)),
          trace = [.allreduceHeader 10] ∧
          (T.program calls before r).run (before r) =
            (.error .collectiveDescriptorMismatch, before r) ∧
          PreflightPreservesStateOnError (T.agreed calls before)
            (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (state : LayoutState) (count : Std.Usize) (sourceMatches : Bool),
          (∀ i, state = .Valid i → i.val < count.val) →
          layoutActive state = (before r).data.active →
          (∀ i, state = .Valid i → sourceMatches = decide (i.val = (T.locals r).planSource)) →
          ∃ act, active_layout state count = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧
              T.check r (before r) = .error .poisoned ∧
              T.cached calls before r = (before r).cache) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate sourceMatches (T.locals r).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                  some (T.check r (before r)) ∧
                T.cached calls before r = (before r).cache) ∧
              (g = .Ok () → (T.locals r).registered = true ∧
                ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check r (before r)) ∧
                      a.cached.map keyModel = T.cached calls before r) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r)) ∧
                        a.cached.map keyModel = T.cached calls before r) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check r (before r)) ∧
                        T.cached calls before r = none) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e, r2.1 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r)) ∧
                            T.cached calls before r = none) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e, r3 = .Err e →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                                  some (T.check r (before r)) ∧
                                T.cached calls before r = none) ∧
                              (r3 = .Ok () →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                                  some (T.check r (before r)) ∧
                                some (keyModel a.key) = T.cached calls before r))))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r)) =
                  T.agreed calls before r) ∧
        (∀ e, T.agreed calls before r = .error e →
          ∃ trace : List (P2pEvent (T.source.parts T.axis)),
            trace = preflightWireEvents (calls r).words.length ∧
            (T.program calls before r).run (before r) =
              (.error e, ⟨(before r).data, T.cached calls before r⟩) ∧
            PreflightPreservesStateOnError (T.agreed calls before)
              (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
        (∀ v, T.agreed calls before r = .ok v →
          (T.program calls before r).run (before r) =
            (.ok (), ⟨T.commit r (T.unpack r (T.exchange before r (T.pack before r (before r).data))),
              T.cached calls before r⟩) ∧
          ((T.program calls before r).run (before r)).2.data.source = (before r).data.source ∧
          ∀ (state : LayoutState) (count dstIndex : Std.Usize),
            (∀ i, state = .Valid i → i.val < count.val) →
            layoutActive state = (before r).data.active →
            dstIndex.val = (T.locals r).planDestination →
            dstIndex.val < count.val →
            begin_write state count = ok (.Ok .Poisoned) ∧
            (∃ committed, commit_layout dstIndex count = ok (.Ok committed) ∧
              layoutActive committed =
                ((T.program calls before r).run (before r)).2.data.active) ∧
            ∀ (subSem : MpiSemantics (T.source.parts T.axis)) (w : Equiv.Perm (Fin (n + 1)))
              (extra_count dst_local_len : Std.Usize)
              (src_local_len : Fin (T.source.parts T.axis) → Std.Usize)
              (peers : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → PeerSegment)
              (selfCoord : Fin (T.source.parts T.axis) → Std.Usize),
              extra_count.val = T.extra →
              (∀ j : Fin (T.source.parts T.axis),
                T.coords (T.rankAt (Function.update (T.coords r) T.axis j.val)) =
                  Function.update (T.coords r) T.axis j.val) →
              (∀ j : Fin (T.source.parts T.axis),
                (src_local_len j).val =
                  (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen) →
              dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
              (∀ (j p : Fin (T.source.parts T.axis)),
                let cj := Function.update (T.coords r) T.axis j.val
                (peers j p).send_len.val = sendSize T.source T.destination T.axis cj p.val ∧
                (peers j p).send_displacement.val = sendDisp T.source T.destination T.axis cj p.val ∧
                (peers j p).receive_len.val = recvSize T.source T.destination T.axis cj p.val ∧
                (peers j p).receive_displacement.val = recvDisp T.source T.destination T.axis cj p.val ∧
                ((peers j p).coordinate = selfCoord j ↔ p.val = j.val)) →
              (∀ j : Fin (T.source.parts T.axis),
                sendLen T.source T.destination T.axis
                  (Function.update (T.coords r) T.axis j.val) T.extra ≤ Usize.max) →
              (∀ j : Fin (T.source.parts T.axis),
                (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                  Usize.max) →
              (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
              recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
              ∀ (srcBuf : Fin (T.source.parts T.axis) → List α)
                (sendBufSeq : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis + 1) → List α)
                (sendSlices : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → List α)
                (recvBefore recvAfter : List α)
                (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
                (∀ j : Fin (T.source.parts T.axis),
                  (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                    (srcBuf j).length) →
                (∀ j : Fin (T.source.parts T.axis),
                  ∀ i < (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra,
                    (srcBuf j)[i]? =
                      some (T.sources before (Function.update (T.coords r) T.axis j.val) i)) →
                (∀ j : Fin (T.source.parts T.axis),
                  let rj := T.rankAt (Function.update (T.coords r) T.axis j.val)
                  (∀ i : Fin (sendLen T.source T.destination T.axis
                      (Function.update (T.coords r) T.axis j.val) T.extra),
                    (sendBufSeq j 0)[(wireSendEquiv T.source T.destination T.axis w
                      (Function.update (T.coords r) T.axis j.val) T.extra i).val]? =
                      some ((before rj).data.send i.val)) ∧
                  (∀ x, sendLen T.source T.destination T.axis
                      (Function.update (T.coords r) T.axis j.val) T.extra ≤ x →
                    x < (sendBufSeq j 0).length →
                    (sendBufSeq j 0)[x]? = some ((before rj).data.send x))) →
                (∀ (j p : Fin (T.source.parts T.axis)),
                  sendLen T.source T.destination T.axis
                    (Function.update (T.coords r) T.axis j.val) T.extra ≤
                    (sendBufSeq j p.castSucc).length) →
                sendLen T.source T.destination T.axis (T.coords r) T.extra ≤
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩
                    (Fin.last (T.source.parts T.axis))).length →
                (∀ (j p : Fin (T.source.parts T.axis)),
                  (peer_transfer_slice (peers j p) true none none extra_count = ok (.Ok none) →
                    sendBufSeq j p.succ = sendBufSeq j p.castSucc) ∧
                  (∀ sl, peer_transfer_slice (peers j p) true none none extra_count =
                      ok (.Ok (some sl)) →
                    ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w
                        (Function.update (T.coords r) T.axis j.val) p ∧
                      (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
                        (sendBufSeq j p.succ)[x]? = (sendBufSeq j p.castSucc)[x]?) ∧
                      ∀ (batch : Std.Usize), batch.val < T.extra →
                        ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
                          sl.spatial_len = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice α),
                          src_s.length =
                            (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen →
                          dst_s.length = sl.spatial_len.val →
                          (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
                          (∀ i < dst_s.length,
                            dst_s.val[i]? = (sendBufSeq j p.castSucc)[b.dst_start.val + i]?) →
                          ∀ c1 c2 dst',
                            copy_region inst inp.extent inp.outer_len false inp.start
                              inp.rs inp.stride inp.sc true 0#usize 1#usize
                              inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                            ∀ i < sl.spatial_len.val,
                              (sendBufSeq j p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
                (∀ (j p : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                  peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                    ok (.Ok (some sl)) →
                  ∀ off < sl.segment_end.val - sl.segment_start.val,
                    (sendSlices j p)[off]? =
                      (sendBufSeq j (Fin.last (T.source.parts T.axis)))[sl.segment_start.val + off]?) →
                recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ recvAfter.length →
                (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                  recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    some ((before r).data.receive i.val)) →
                (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  x < recvBefore.length → recvBefore[x]? = some ((before r).data.receive x)) →
                (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                  peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                    ok (.Ok (some sl)) →
                  sl.use_send_source = false →
                  ∀ off < sl.segment_end.val - sl.segment_start.val,
                    recvAfter[sl.segment_start.val + off]? =
                      (subSem.p2pRecv sendSlices ⟨T.coords r T.axis, T.onGrid r⟩ j)[off]?) →
                (∀ x,
                  (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                    peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                      (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                      ok (.Ok (some sl)) →
                    sl.use_send_source = false →
                    x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
                  recvAfter[x]? = recvBefore[x]?) →
                (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some ((before r).data.storage x)) →
                (∀ j : Fin (T.source.parts T.axis),
                  (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
                (∀ j : Fin (T.source.parts T.axis),
                  (peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                      (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                      ok (.Ok none) →
                    dstBuf j.succ = dstBuf j.castSucc) ∧
                  (∀ sl, peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                      (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                      ok (.Ok (some sl)) →
                    let src_eff :=
                      if sl.use_send_source then
                        sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis))
                      else recvAfter
                    ∃ (peerInp : UnpackPeerInputs n),
                      peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                      (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                          (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                        ∃ chunks : List (ℕ × ℕ),
                          CoversSlabs T.extra chunks ∧
                          ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                            ∀ (src_batch dst_batch : Std.Usize),
                              src_batch.val = ch.1 + i → dst_batch.val = i →
                              ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len
                                  dst_batch 0#usize dst_local_len = ok (.Ok b) →
                                ∀ (src_s dst_s : Slice α),
                                  src_s.length = sl.spatial_len.val →
                                  dst_s.length = (T.destination.layout (T.coords r)).localLen →
                                  (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                                  (∀ y < dst_s.length, dst_s.val[y]? =
                                    (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                      b.dst_start.val + y]?) →
                                  ∀ c1 c2 dst',
                                    copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                                      peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                                      peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                                      ok (.Ok (), c1, c2, dst') →
                                    ∀ y < (T.destination.layout (T.coords r)).localLen,
                                      (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                        b.dst_start.val + y]? = dst'.val[y]?)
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
                          CoversSlabs
                            ((permuteRegion w (recvRegion T.source T.destination T.axis (T.coords r)
                              j.val)).ext ax) slabs ∧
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
                                slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                                  peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                                  ok (.Ok dsum, dext) →
                                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                  pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                                  peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                                ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
                (∃ trace : List (P2pEvent (T.source.parts T.axis)),
                  trace = preflightWireEvents (calls r).words.length ++
                    ordinaryInPlacePayloadEvents
                    (sendLen T.source T.destination T.axis (T.coords r) T.extra)
                    (recvLen T.source T.destination T.axis (T.coords r) T.extra)
                    (T.locals r).planDestination
                    (orderedRecvPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                      (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count)
                    (orderedSendPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                      (T.coords r T.axis) (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count) ∧
                  (∀ j : Fin (T.source.parts T.axis),
                    recvTailCursor (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                      (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count j.val =
                      recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra) ∧
                  recvTailCursor (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                    (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count (T.source.parts T.axis) =
                    recvLen T.source T.destination T.axis (T.coords r) T.extra ∧
                  orderedRecvPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                    (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count =
                    ((List.finRange (T.source.parts T.axis)).filterMap fun j =>
                      if j.val ≠ T.coords r T.axis ∧
                          recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
                        some (j, recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                                 recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                                   recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
                      else none) ∧
                  orderedSendPosts (peers ⟨T.coords r T.axis, T.onGrid r⟩)
                    (T.coords r T.axis) (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩) extra_count =
                    ((rotatedPeerOrder (T.source.parts T.axis) (T.coords r T.axis)).filterMap fun j =>
                      if j.val ≠ T.coords r T.axis ∧
                          sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
                        some (j, sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                                 sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                                   sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
                      else none)) ∧
                (∀ slot < (dstBuf 0).length,
                  (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
                    some (((T.program calls before r).run (before r)).2.data.storage slot)) ∧
                (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
                  (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = (dstBuf 0)[slot]?) ∧
                (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[
                    (wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    some (((T.program calls before r).run (before r)).2.data.send i.val)) ∧
                (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  x < (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0).length →
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                    some (((T.program calls before r).run (before r)).2.data.send x)) ∧
                (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                    (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0)[x]?) ∧
                (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                  recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    some (((T.program calls before r).run (before r)).2.data.receive i.val)) ∧
                (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                  ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                    (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
                  recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]?) ∧
                (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  x < recvBefore.length → recvAfter[x]? = some (((T.program calls before r).run (before r)).2.data.receive x)) ∧
                (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  recvAfter[x]? = recvBefore[x]?))) := by
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    setting_agreed_in_place_final sem T hmode hinPlace calls before r
      headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ?_⟩
  · have hrun := T.run_error calls before r (hheadBad hbad).1
    unfold Setting.run at hrun
    exact ⟨[.allreduceHeader 10], rfl, by rw [hrun, (hheadBad hbad).2],
      T.run_preserves_on_error calls before⟩
  · refine ⟨(hheadOk hok).1, (hheadOk hok).2, fun e herr => ?_, fun v hv => ?_⟩
    · exact ⟨preflightWireEvents (calls r).words.length, rfl,
        T.run_error calls before r herr, T.run_preserves_on_error calls before⟩
    · have hrun : (T.program calls before r).run (before r) =
          (.ok (), ⟨T.commit r (T.unpack r (T.exchange before r (T.pack before r (before r).data))),
            T.cached calls before r⟩) := T.run_ok calls before r hv
      refine ⟨hrun, by rw [hrun]; simp [Setting.commit, Setting.unpack, Setting.exchange, Setting.pack], ?_⟩
      intro state count dstIndex hstate hact hdstIdx hdstLt
      obtain ⟨⟨iValid, hstateEq, _⟩, _⟩ :=
        in_place_ok_state_valid T calls before r hmode hinPlace state hact hv
      set dExch := T.exchange before r (T.pack before r (before r).data)
      obtain ⟨bw, hbwEq, _, hbwOk⟩ :=
        setting_unpack_in_place_final (inst := inst) T r dExch hinPlace state count hstate
      have hbwVal : bw = .Ok .Poisoned := by
        have h1 := begin_write_eq state count
        rw [hbwEq] at h1
        simp only [Result.ok.injEq] at h1
        have h2 := h1
        rw [hstateEq] at h2
        simpa [hstate iValid hstateEq] using h2
      have hbw : begin_write state count = ok (.Ok .Poisoned) := by rwa [hbwVal] at hbwEq
      obtain ⟨committed, hcomEq, hcomAct⟩ :=
        settingCommit_final T r (T.unpack r dExch) dstIndex count hinPlace hdstIdx hdstLt
      refine ⟨hbw, ⟨committed, hcomEq, by rw [hrun]; exact hcomAct⟩, ?_⟩
      intro subSem w extra_count dst_local_len src_local_len peers selfCoord
        hex hfibre hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit
        srcBuf sendBufSeq sendSlices recvBefore recvAfter dstBuf
        hsrcBufLen hsrcBufVal hsendBuf0 hsendBufLen hselfSendLen hpackSteps hsliceSend
        hrecvLen hrecvBeforeIn hrecvBeforeOut hsliceRecv hrecvPres hdst0Val hdstBufLen hunpackSteps
      set selfIdx : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
      have hcr : Function.update (T.coords r) T.axis selfIdx.val = T.coords r :=
        Function.update_eq_self T.axis (T.coords r)
      have hpeersSelf : ∀ j : Fin (T.source.parts T.axis),
          (peers selfIdx j).send_len.val = sendSize T.source T.destination T.axis (T.coords r) j.val ∧
          (peers selfIdx j).send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) j.val ∧
          (peers selfIdx j).receive_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
          (peers selfIdx j).receive_displacement.val = recvDisp T.source T.destination T.axis (T.coords r) j.val ∧
          ((peers selfIdx j).coordinate = selfCoord selfIdx ↔ j.val = T.coords r T.axis) := by
        intro j
        obtain ⟨h1, h2, h3, h4, h5⟩ := hpeers selfIdx j
        rw [hcr] at h1 h2 h3 h4
        exact ⟨h1, h2, h3, h4, by simpa [selfIdx] using h5⟩
      obtain ⟨hsendSelf, hsendTailVal, hsendTailFrame, hrecvAll, hrecvSelfFrame,
          hrecvTailVal, hrecvTailFrame⟩ :=
        setting_pack_to_exchange_bridge (inst := inst) T before r subSem w extra_count
          src_local_len peers selfCoord hex hfibre hsrcLoc hpeers hsendFit hsrcFit hrecvFit
          srcBuf sendBufSeq sendSlices recvBefore recvAfter hsrcBufLen hsrcBufVal hsendBuf0
          hsendBufLen (by simpa [hinPlace] using hpackSteps) hsliceSend
          hrecvBeforeIn hrecvBeforeOut hsliceRecv hrecvPres
      have hrecvPeer : ∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
          ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
            (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
          recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
            some (dExch.receive i.val) := fun i _ => hrecvAll i
      have hunp := (hbwOk .Poisoned hbwVal).2.2.2.2.2 w extra_count dst_local_len
        (selfCoord selfIdx) (peers selfIdx) hex hdstLoc hpeersSelf
        hdstFit (by simpa [hcr] using hsendFit selfIdx) hrecvFit
      obtain ⟨hvals, htail⟩ := hunp.2
        (sendBufSeq selfIdx (Fin.last (T.source.parts T.axis))) recvAfter dstBuf
        hselfSendLen hsendSelf hrecvLen hrecvPeer
        (by simpa [dExch, Setting.exchange, Setting.pack] using hdst0Val)
        hdstBufLen hunpackSteps
      have hcur : ∀ k ≤ T.source.parts T.axis,
          recvTailCursor (peers selfIdx) (selfCoord selfIdx) extra_count k =
            PeerSlot.disp (recvSize T.source T.destination T.axis (T.coords r)) k * T.extra := by
        intro k hk
        simpa [hex] using recvTailCursor_eq T.source T.destination T.axis (T.coords r) extra_count
          (peers selfIdx) (selfCoord selfIdx) hpeersSelf
          (by rw [hex, ← hcr]; exact hsendFit selfIdx) (by rw [hex]; exact hrecvFit) k hk
      have hrecvOrd : orderedRecvPosts (peers selfIdx) (selfCoord selfIdx) extra_count =
          ((List.finRange (T.source.parts T.axis)).filterMap fun j =>
            if j.val ≠ T.coords r T.axis ∧
                recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
              some (j, recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                       recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                         recvSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
            else none) := by
        simpa [hex] using orderedRecvPosts_eq_coord T.source T.destination T.axis (T.coords r)
          extra_count (peers selfIdx) (selfCoord selfIdx) hpeersSelf
          (by rw [hex, ← hcr]; exact hsendFit selfIdx) (by rw [hex]; exact hrecvFit)
      have hsendOrd : orderedSendPosts (peers selfIdx) (T.coords r T.axis) (selfCoord selfIdx) extra_count =
          ((rotatedPeerOrder (T.source.parts T.axis) (T.coords r T.axis)).filterMap fun j =>
            if j.val ≠ T.coords r T.axis ∧
                sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra ≠ 0 then
              some (j, sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra,
                       sendDisp T.source T.destination T.axis (T.coords r) j.val * T.extra +
                         sendSize T.source T.destination T.axis (T.coords r) j.val * T.extra)
            else none) := by
        simpa [hex] using orderedSendPosts_eq_coord T.source T.destination T.axis (T.coords r)
          (T.coords r T.axis) extra_count (peers selfIdx) (selfCoord selfIdx) hpeersSelf
          (by rw [hex, ← hcr]; exact hsendFit selfIdx)
      refine ⟨⟨_, rfl, fun j => hcur j.val (Nat.le_of_lt j.isLt),
          hcur (T.source.parts T.axis) (Nat.le_refl _), hrecvOrd, hsendOrd⟩,
        fun slot hlen => by rw [hrun]; simpa [Setting.commit, dExch] using hvals slot hlen,
        htail,
        fun i => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hsendSelf i,
        fun x hx hlt => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hsendTailVal x hx hlt,
        hsendTailFrame,
        fun i => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hrecvAll i,
        hrecvSelfFrame,
        fun x hx hlt => by rw [hrun]; simpa [Setting.commit, Setting.unpack, dExch] using hrecvTailVal x hx hlt,
        hrecvTailFrame⟩

/-! ## `TransposeExecution.Setting.run` (`execute_views` and `execute_in_place`, `result` and `state`) -/

/-- **`TransposeExecution.Setting.run` (`result`)** (`PointToPointTransposePlan::execute_views`):
staged header -> `prepare_execution` -> `local_reservation_failed` -> descriptor/bits agreement
determining `(T.run calls before r).1`. -/
theorem setting_run_views_result_final {N M k : ℕ} [NeZero k] {α : Type}
    (sem : MpiSemantics k) (T : Setting N M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = false)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        (T.run calls before r).1 = .error .collectiveDescriptorMismatch) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (sourceMatches destinationMatches : Bool) (sourceExtra destinationExtra : Slice Std.Usize),
          sourceMatches = decide ((T.locals r).views.1 = (T.locals r).planSource) →
          destinationMatches = decide ((T.locals r).views.2 = (T.locals r).planDestination) →
          vals sourceExtra = (T.locals r).extras.1 →
          vals destinationExtra = (T.locals r).extras.2 →
          ∃ g, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                some (T.check r (before r))) ∧
            (g = .Ok () → ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
              ∃ hit, cache_hit a.cached a.key = ok hit ∧
                (hit = true → ∃ w,
                  ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                  resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                    some (T.check r (before r))) ∧
                (hit = false →
                  ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                  (∀ e, r1 = .Err e →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                      some (T.check r (before r))) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = false →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                      (.Err .PreparationFailed) = some (T.check r (before r))) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                    ∃ r2,
                      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                        a.selfIndex sc sd rc rd = ok r2 ∧
                      (∀ e, r2.1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r))) ∧
                      (r2.1 = .Ok () →
                        ∃ r3,
                          check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                            a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                            a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                          (∀ e, r3 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r))) ∧
                          (r3 = .Ok () →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                              some (T.check r (before r)))))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                (finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r))).map (fun _ => ()) =
                  (T.run calls before r).1)) := by
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    setting_agreed_views_final sem T hmode hinPlace calls before r
      headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ⟨?_, ?_⟩⟩
  · rw [T.run_error calls before r (hheadBad hbad).1]
  · intro sm dm se de hsm hdm hse hde
    obtain ⟨g, hg, herr, hgood⟩ := (hheadOk hok).1 sm dm se de hsm hdm hse hde
    refine ⟨g, hg, fun e he => (herr e he).1, fun hgok a hv hcom => ?_⟩
    obtain ⟨hit, hhit, htrue, hfalse⟩ := hgood hgok a hv hcom
    refine ⟨hit, hhit, fun ht => ?_, fun hf => ?_⟩
    · obtain ⟨w, hw, hres, _⟩ := htrue ht; exact ⟨w, hw, hres⟩
    · obtain ⟨r1, hr1, he1, ha0, ha1⟩ := hfalse hf
      refine ⟨r1, hr1, fun e he => (he1 e he).1, fun r' hr' ha => (ha0 r' hr' ha).1,
        fun r' hr' ha sc sd rc rd hrc => ?_⟩
      obtain ⟨r2, h2, h2err, h2ok⟩ := ha1 r' hr' ha sc sd rc rd hrc
      refine ⟨r2, h2, fun e he2 => (h2err e he2).1, fun hok2 => ?_⟩
      obtain ⟨r3, h3, h3err, h3ok⟩ := h2ok hok2
      exact ⟨r3, h3, fun e he3 => (h3err e he3).1, fun hok3 => (h3ok hok3).1⟩
  · intro chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
      htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    obtain ⟨resFailed, chunkSent, tailSent, hres, hcs, hts, hcont⟩ :=
      (hheadOk hok).2 chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
        htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    refine ⟨resFailed, chunkSent, tailSent, hres, hcs, hts,
      fun chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq => ?_⟩
    obtain ⟨chunkOk, tailOk, out, h1, h2, h3, h4⟩ :=
      hcont chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq
    refine ⟨chunkOk, tailOk, out, h1, h2, h3, ?_⟩
    rw [h4]
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag]; rfl
    | ok v => rw [T.run_ok calls before r hag]; rfl

/-- **`TransposeExecution.Setting.run` (`result`)** (`PointToPointTransposePlan::execute_in_place`):
staged header -> `prepare_in_place` -> `local_reservation_failed` -> descriptor/bits agreement
determining `(T.run calls before r).1`, plus verifying `begin_write` and `commit_layout` succeed
when agreement succeeds. -/
theorem setting_run_in_place_result_final {N M k : ℕ} [NeZero k] {α : Type}
    (sem : MpiSemantics k) (T : Setting N M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = true)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        (T.run calls before r).1 = .error .collectiveDescriptorMismatch) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (state : LayoutState) (count : Std.Usize) (sourceMatches : Bool),
          (∀ i, state = .Valid i → i.val < count.val) →
          layoutActive state = (before r).data.active →
          (∀ i, state = .Valid i → sourceMatches = decide (i.val = (T.locals r).planSource)) →
          ∃ act, active_layout state count = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ T.check r (before r) = .error .poisoned) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate sourceMatches (T.locals r).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                  some (T.check r (before r))) ∧
              (g = .Ok () → (T.locals r).registered = true ∧
                ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check r (before r))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check r (before r))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e, r2.1 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r))) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e, r3 = .Err e →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                                  some (T.check r (before r))) ∧
                              (r3 = .Ok () →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                                  some (T.check r (before r))))))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                (finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r))).map (fun _ => ()) =
                  (T.run calls before r).1) ∧
        (∀ v, T.agreed calls before r = .ok v →
          (T.run calls before r).1 = .ok () ∧
          ∀ (state : LayoutState) (count dstIndex : Std.Usize),
            (∀ i, state = .Valid i → i.val < count.val) →
            layoutActive state = (before r).data.active →
            dstIndex.val = (T.locals r).planDestination →
            dstIndex.val < count.val →
            begin_write state count = ok (.Ok .Poisoned) ∧
            ∃ committed, commit_layout dstIndex count = ok (.Ok committed))) := by
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    setting_agreed_in_place_final sem T hmode hinPlace calls before r
      headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ⟨?_, ?_, ?_⟩⟩
  · rw [T.run_error calls before r (hheadBad hbad).1]
  · intro state count sourceMatches hstate hact hs
    obtain ⟨act, hactEq, herr, hgood⟩ := (hheadOk hok).1 state count sourceMatches hstate hact hs
    refine ⟨act, hactEq, fun e he => ⟨(herr e he).1, (herr e he).2.1⟩, fun i hi => ?_⟩
    obtain ⟨g, hg, hgErr, hgOk⟩ := hgood i hi
    refine ⟨g, hg, fun e he => (hgErr e he).1, fun hgok => ?_⟩
    obtain ⟨hreg, hrest⟩ := hgOk hgok
    refine ⟨hreg, fun a hv hcom => ?_⟩
    obtain ⟨hit, hhit, htrue, hfalse⟩ := hrest a hv hcom
    refine ⟨hit, hhit, fun ht => ?_, fun hf => ?_⟩
    · obtain ⟨w, hw, hres, _⟩ := htrue ht; exact ⟨w, hw, hres⟩
    · obtain ⟨r1, hr1, he1, ha0, ha1⟩ := hfalse hf
      refine ⟨r1, hr1, fun e he => (he1 e he).1, fun r' hr' ha => (ha0 r' hr' ha).1,
        fun r' hr' ha sc sd rc rd hrc => ?_⟩
      obtain ⟨r2, h2, h2err, h2ok⟩ := ha1 r' hr' ha sc sd rc rd hrc
      refine ⟨r2, h2, fun e he2 => (h2err e he2).1, fun hok2 => ?_⟩
      obtain ⟨r3, h3, h3err, h3ok⟩ := h2ok hok2
      exact ⟨r3, h3, fun e he3 => (h3err e he3).1, fun hok3 => (h3ok hok3).1⟩
  · intro chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
      htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    obtain ⟨resFailed, chunkSent, tailSent, hres, hcs, hts, hcont⟩ :=
      (hheadOk hok).2 chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
        htailPairs hcvLen hcvEq hcpLen htvLen htvEq htpLen hb0 hb1
    refine ⟨resFailed, chunkSent, tailSent, hres, hcs, hts,
      fun chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq => ?_⟩
    obtain ⟨chunkOk, tailOk, out, h1, h2, h3, h4⟩ :=
      hcont chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hcRed htwsLen htwsPre htwsPost htwRed htpRLen htpREq
    refine ⟨chunkOk, tailOk, out, h1, h2, h3, ?_⟩
    rw [h4]
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag]; rfl
    | ok v => rw [T.run_ok calls before r hag]; rfl
  · intro v hv
    refine ⟨by rw [T.run_ok calls before r hv], ?_⟩
    intro state count dstIndex hstate hact hdstIdx hdstLt
    obtain ⟨⟨iValid, hstateEq, _⟩, _⟩ :=
      in_place_ok_state_valid T calls before r hmode hinPlace state hact hv
    refine ⟨by rw [begin_write_eq, hstateEq]; simp [hstate iValid hstateEq],
      .Valid dstIndex, by rw [commit_layout_eq]; simp [hdstLt]⟩

/-- **`TransposeExecution.Setting.run` (`state`)** (`PointToPointTransposePlan::execute_views`):
end-to-end post-state refinement `(T.run calls before r).2` (cache + buffers), directly
specializing `setting_program_views_final` through `Setting.run`. -/
theorem setting_run_views_state_final {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}
    (sem : MpiSemantics k) (T : Setting (n + 1) M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = false)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        (T.run calls before r).2 = before r ∧
        PreflightPreservesStateOnError (T.agreed calls before)
          (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (sourceMatches destinationMatches : Bool) (sourceExtra destinationExtra : Slice Std.Usize),
          sourceMatches = decide ((T.locals r).views.1 = (T.locals r).planSource) →
          destinationMatches = decide ((T.locals r).views.2 = (T.locals r).planDestination) →
          vals sourceExtra = (T.locals r).extras.1 →
          vals destinationExtra = (T.locals r).extras.2 →
          ∃ g, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                some (T.check r (before r)) ∧
              (T.run calls before r).2.cache = (before r).cache) ∧
            (g = .Ok () → ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
              ∃ hit, cache_hit a.cached a.key = ok hit ∧
                (hit = true → ∃ w,
                  ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                  resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                    some (T.check r (before r)) ∧
                  a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                (hit = false →
                  ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                  (∀ e, r1 = .Err e →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                      some (T.check r (before r)) ∧
                    a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = false →
                    resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                      (.Err .PreparationFailed) = some (T.check r (before r)) ∧
                    (T.run calls before r).2.cache = none) ∧
                  (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                    ∃ r2,
                      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                        a.selfIndex sc sd rc rd = ok r2 ∧
                      (∀ e, r2.1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r)) ∧
                        (T.run calls before r).2.cache = none) ∧
                      (r2.1 = .Ok () →
                        ∃ r3,
                          check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                            a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                            a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                          (∀ e, r3 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r)) ∧
                            (T.run calls before r).2.cache = none) ∧
                          (r3 = .Ok () →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                              some (T.check r (before r)) ∧
                            some (keyModel a.key) = (T.run calls before r).2.cache)))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r)) =
                  T.agreed calls before r) ∧
        (∀ e, T.agreed calls before r = .error e →
          (T.run calls before r).2 = ⟨(before r).data, T.cached calls before r⟩ ∧
          PreflightPreservesStateOnError (T.agreed calls before)
            (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
        (∀ v, T.agreed calls before r = .ok v →
          (T.run calls before r).2.data.active = (before r).data.active ∧
          (T.run calls before r).2.data.source = (before r).data.source ∧
          (T.run calls before r).2.cache = T.cached calls before r ∧
          ∀ (subSem : MpiSemantics (T.source.parts T.axis)) (w : Equiv.Perm (Fin (n + 1)))
            (extra_count dst_local_len : Std.Usize)
            (src_local_len : Fin (T.source.parts T.axis) → Std.Usize)
            (self_ranges : Slice AxisRange)
            (peers : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → PeerSegment)
            (selfCoord : Fin (T.source.parts T.axis) → Std.Usize),
            extra_count.val = T.extra →
            (∀ j : Fin (T.source.parts T.axis),
              T.coords (T.rankAt (Function.update (T.coords r) T.axis j.val)) =
                Function.update (T.coords r) T.axis j.val) →
            starts self_ranges =
              List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).lo →
            ends self_ranges =
              List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).hi →
            (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size ≤ Usize.max →
            (∀ j : Fin (T.source.parts T.axis),
              (src_local_len j).val =
                (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen) →
            dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
            (∀ (j p : Fin (T.source.parts T.axis)),
              let cj := Function.update (T.coords r) T.axis j.val
              (peers j p).send_len.val = sendSize T.source T.destination T.axis cj p.val ∧
              (peers j p).send_displacement.val = sendDisp T.source T.destination T.axis cj p.val ∧
              (peers j p).receive_len.val = recvSize T.source T.destination T.axis cj p.val ∧
              (peers j p).receive_displacement.val = recvDisp T.source T.destination T.axis cj p.val ∧
              ((peers j p).coordinate = selfCoord j ↔ p.val = j.val)) →
            (∀ j : Fin (T.source.parts T.axis),
              sendLen T.source T.destination T.axis
                (Function.update (T.coords r) T.axis j.val) T.extra ≤ Usize.max) →
            (∀ j : Fin (T.source.parts T.axis),
              (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                Usize.max) →
            (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
            recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
            ∀ (srcBuf : Fin (T.source.parts T.axis) → List α)
              (sendBufSeq : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis + 1) → List α)
              (sendSlices : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → List α)
              (recvBefore recvAfter dstBefore dstAfterSelf : List α)
              (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
              (∀ j : Fin (T.source.parts T.axis),
                (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                  (srcBuf j).length) →
              (∀ j : Fin (T.source.parts T.axis),
                ∀ i < (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra,
                  (srcBuf j)[i]? =
                    some (T.sources before (Function.update (T.coords r) T.axis j.val) i)) →
              (∀ j : Fin (T.source.parts T.axis),
                let rj := T.rankAt (Function.update (T.coords r) T.axis j.val)
                (∀ i : Fin (sendLen T.source T.destination T.axis
                    (Function.update (T.coords r) T.axis j.val) T.extra),
                  (sendBufSeq j 0)[(wireSendEquiv T.source T.destination T.axis w
                    (Function.update (T.coords r) T.axis j.val) T.extra i).val]? =
                    some ((before rj).data.send i.val)) ∧
                (∀ x, sendLen T.source T.destination T.axis
                    (Function.update (T.coords r) T.axis j.val) T.extra ≤ x →
                  x < (sendBufSeq j 0).length →
                  (sendBufSeq j 0)[x]? = some ((before rj).data.send x))) →
              (∀ (j p : Fin (T.source.parts T.axis)),
                sendLen T.source T.destination T.axis
                  (Function.update (T.coords r) T.axis j.val) T.extra ≤
                  (sendBufSeq j p.castSucc).length) →
              (∀ (j p : Fin (T.source.parts T.axis)),
                (peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                    ok (.Ok none) →
                  sendBufSeq j p.succ = sendBufSeq j p.castSucc) ∧
                (∀ sl, peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                    ok (.Ok (some sl)) →
                  ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w
                      (Function.update (T.coords r) T.axis j.val) p ∧
                    (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
                      (sendBufSeq j p.succ)[x]? = (sendBufSeq j p.castSucc)[x]?) ∧
                    ∀ (batch : Std.Usize), batch.val < T.extra →
                      ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
                        sl.spatial_len = ok (.Ok b) →
                      ∀ (src_s dst_s : Slice α),
                        src_s.length =
                          (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen →
                        dst_s.length = sl.spatial_len.val →
                        (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
                        (∀ i < dst_s.length,
                          dst_s.val[i]? = (sendBufSeq j p.castSucc)[b.dst_start.val + i]?) →
                        ∀ c1 c2 dst',
                          copy_region inst inp.extent inp.outer_len false inp.start
                            inp.rs inp.stride inp.sc true 0#usize 1#usize
                            inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                          ∀ i < sl.spatial_len.val,
                            (sendBufSeq j p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
              (∀ (j p : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                  ok (.Ok (some sl)) →
                ∀ off < sl.segment_end.val - sl.segment_start.val,
                  (sendSlices j p)[off]? =
                    (sendBufSeq j (Fin.last (T.source.parts T.axis)))[sl.segment_start.val + off]?) →
              recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ recvAfter.length →
              (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  some ((before r).data.receive i.val)) →
              (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                x < recvBefore.length → recvBefore[x]? = some ((before r).data.receive x)) →
              (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                  (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                  ok (.Ok (some sl)) →
                sl.use_send_source = false →
                ∀ off < sl.segment_end.val - sl.segment_start.val,
                  recvAfter[sl.segment_start.val + off]? =
                    (subSem.p2pRecv sendSlices ⟨T.coords r T.axis, T.onGrid r⟩ j)[off]?) →
              (∀ x,
                (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                  peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                    ok (.Ok (some sl)) →
                  sl.use_send_source = false →
                  x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
                recvAfter[x]? = recvBefore[x]?) →
              dstBuf 0 = dstAfterSelf →
              (T.destination.layout (T.coords r)).localLen * T.extra ≤ dstBefore.length →
              (∀ x < dstBefore.length, dstBefore[x]? = some ((before r).data.storage x)) →
              (∀ j : Fin (T.source.parts T.axis),
                (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
              (T.extra = 0 → dstAfterSelf = dstBefore) →
              (∀ spU, 0 < T.extra → region_spatial_len self_ranges = ok (.Ok spU) →
                (spU.val = 0 → dstAfterSelf = dstBefore) ∧
                (0 < spU.val →
                  ∃ (selfInp : SelfCopyInputs n),
                    selfInp.Valid T.source T.destination T.axis (T.coords r) ∧
                    (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                        dstAfterSelf[x]? = dstBefore[x]?) ∧
                      ∃ chunks : List (ℕ × ℕ),
                        CoversSlabs T.extra chunks ∧
                        ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                          ∀ (src_batch dst_batch : Std.Usize),
                            src_batch.val = ch.1 + i → dst_batch.val = i →
                            ∀ b, batch_block_bounds src_batch 0#usize
                                (src_local_len ⟨T.coords r T.axis, T.onGrid r⟩) dst_batch 0#usize
                                dst_local_len = ok (.Ok b) →
                              ∀ (src_s dst_s : Slice α),
                                src_s.length = (T.source.layout (T.coords r)).localLen →
                                dst_s.length = (T.destination.layout (T.coords r)).localLen →
                                (∀ i < src_s.length,
                                  src_s.val[i]? =
                                    (srcBuf ⟨T.coords r T.axis, T.onGrid r⟩)[b.src_start.val + i]?) →
                                (∀ y < dst_s.length, dst_s.val[y]? =
                                  dstBefore[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                    b.dst_start.val + y]?) →
                                ∀ c1 c2 dst',
                                  copy_region inst selfInp.extent selfInp.outer_len false
                                    selfInp.sstart selfInp.srs selfInp.sstride selfInp.sc false
                                    selfInp.dstart selfInp.drs selfInp.dstride selfInp.dc src_s dst_s =
                                    ok (.Ok (), c1, c2, dst') →
                                  ∀ y < (T.destination.layout (T.coords r)).localLen,
                                    dstAfterSelf[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                      b.dst_start.val + y]? = dst'.val[y]?)
                    ∨
                    (T.extra = 1 ∧
                      (∀ x, (T.destination.layout (T.coords r)).localLen ≤ x →
                        dstAfterSelf[x]? = dstBefore[x]?) ∧
                      ∃ split, select_slab_split selfInp.extent selfInp.dstride selfInp.dstart =
                          ok (.Ok (some split)) ∧
                      ∀ b, batch_block_bounds 0#usize 0#usize
                          (src_local_len ⟨T.coords r T.axis, T.onGrid r⟩) 0#usize 0#usize
                          dst_local_len = ok (.Ok b) →
                      ∀ (ax : Fin (n + 1)), split.axis.val = ax.val →
                      ∃ slabs : List (ℕ × ℕ),
                        CoversSlabs
                          ((sendRegion T.source T.destination T.axis (T.coords r)
                            (T.coords r T.axis)).ext ax) slabs ∧
                        (∀ x < (T.destination.layout (T.coords r)).localLen,
                          x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                          dstAfterSelf[x]? = dstBefore[x]?) ∧
                        ∀ (src_s dst_s : Slice α),
                          src_s.length = (T.source.layout (T.coords r)).localLen →
                          dst_s.length = (T.destination.layout (T.coords r)).localLen →
                          (∀ i < src_s.length,
                            src_s.val[i]? = (srcBuf ⟨T.coords r T.axis, T.onGrid r⟩)[i]?) →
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
                                selfInp.sstride selfInp.sc false dsum.start dsum.run_stride
                                selfInp.dstride selfInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                              ∀ y < part.length, dstAfterSelf[base.val + y]? = part'.val[y]?)))) →
              (∀ j : Fin (T.source.parts T.axis),
                (peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) none extra_count =
                    ok (.Ok none) →
                  dstBuf j.succ = dstBuf j.castSucc) ∧
                (∀ sl, peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) none extra_count =
                    ok (.Ok (some sl)) →
                  ∃ (peerInp : UnpackPeerInputs n),
                    peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                    (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                        (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                      ∃ chunks : List (ℕ × ℕ),
                        CoversSlabs T.extra chunks ∧
                        ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                          ∀ (src_batch dst_batch : Std.Usize),
                            src_batch.val = ch.1 + i → dst_batch.val = i →
                            ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len
                                dst_batch 0#usize dst_local_len = ok (.Ok b) →
                              ∀ (src_s dst_s : Slice α),
                                src_s.length = sl.spatial_len.val →
                                dst_s.length = (T.destination.layout (T.coords r)).localLen →
                                (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
                                (∀ y < dst_s.length, dst_s.val[y]? =
                                  (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                    b.dst_start.val + y]?) →
                                ∀ c1 c2 dst',
                                  copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                                    peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                                    peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                                    ok (.Ok (), c1, c2, dst') →
                                  ∀ y < (T.destination.layout (T.coords r)).localLen,
                                    (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                      b.dst_start.val + y]? = dst'.val[y]?)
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
                        CoversSlabs
                          ((permuteRegion w (recvRegion T.source T.destination T.axis (T.coords r)
                            j.val)).ext ax) slabs ∧
                        (∀ x < (T.destination.layout (T.coords r)).localLen,
                          x < split.dst_start.val ∨ split.dst_start.val + split.dst_len.val ≤ x →
                          (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                        ∀ (src_s dst_s : Slice α),
                          src_s.length = sl.spatial_len.val →
                          dst_s.length = (T.destination.layout (T.coords r)).localLen →
                          (∀ s < src_s.length, src_s.val[s]? = recvAfter[b.src_start.val + s]?) →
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
                              slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                                peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                                ok (.Ok dsum, dext) →
                              copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                                peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                              ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
              (∀ slot < dstBefore.length,
                (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
                  some ((T.run calls before r).2.data.storage slot)) ∧
              (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
                (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = dstBefore[slot]?) ∧
              (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
                (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[
                  (wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  some ((T.run calls before r).2.data.send i.val)) ∧
              (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                x < (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0).length →
                (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                  some ((T.run calls before r).2.data.send x)) ∧
              (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0)[x]?) ∧
              (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  some ((T.run calls before r).2.data.receive i.val)) ∧
              (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                  (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
                recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                  recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]?) ∧
              (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                x < recvBefore.length → recvAfter[x]? = some ((T.run calls before r).2.data.receive x)) ∧
              (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                recvAfter[x]? = recvBefore[x]?))) := by
  have hcacheEq : (T.run calls before r).2.cache = T.cached calls before r := by
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag]
    | ok v => rw [T.run_ok calls before r hag]
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    setting_program_views_final (inst := inst) sem T hmode hinPlace calls before r
      headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ?_⟩
  · obtain ⟨_, _, hrunB, hpresB⟩ := hheadBad hbad
    exact ⟨congrArg Prod.snd hrunB, hpresB⟩
  · obtain ⟨hprep, hagree, herr, hgood⟩ := hheadOk hok
    refine ⟨by simpa only [hcacheEq] using hprep, hagree, fun e he => ?_, fun v hv => ?_⟩
    · obtain ⟨_, _, hrunE, hpresE⟩ := herr e he
      exact ⟨congrArg Prod.snd hrunE, hpresE⟩
    · obtain ⟨_, hact, hsrc, hpay⟩ := hgood v hv
      refine ⟨hact, hsrc, hcacheEq, fun subSem w extra_count dst_local_len src_local_len
        self_ranges peers selfCoord hex hfibre hstarts hends hszFit hsrcLoc hdstLoc hpeers
        hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq sendSlices recvBefore recvAfter
        dstBefore dstAfterSelf dstBuf hsrcBufLen hsrcBufVal hsendBuf0 hsendBufLen hpackSteps
        hsliceSend hrecvLen hrecvBeforeIn hrecvBeforeOut hsliceRecv hrecvPres hdst0 hdstBeforeLen
        hdstBeforeVal hdstBufLen hselfZero hselfStep hunpackSteps => ?_⟩
      exact (hpay subSem w extra_count dst_local_len src_local_len
        self_ranges peers selfCoord hex hfibre hstarts hends hszFit hsrcLoc hdstLoc hpeers
        hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq sendSlices recvBefore recvAfter
        dstBefore dstAfterSelf dstBuf hsrcBufLen hsrcBufVal hsendBuf0 hsendBufLen hpackSteps
        hsliceSend hrecvLen hrecvBeforeIn hrecvBeforeOut hsliceRecv hrecvPres hdst0 hdstBeforeLen
        hdstBeforeVal hdstBufLen hselfZero hselfStep hunpackSteps).2

/-- **`TransposeExecution.Setting.run` (`state`)** (`PointToPointTransposePlan::execute_in_place`):
end-to-end post-state refinement `(T.run calls before r).2` (cache + buffers + active layout),
directly specializing `setting_program_in_place_final` through `Setting.run`. -/
theorem setting_run_in_place_state_final {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}
    (sem : MpiSemantics k) (T : Setting (n + 1) M k)
    (hmode : T.mode = .pointToPoint) (hinPlace : T.inPlace = true)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        (T.run calls before r).2 = before r ∧
        PreflightPreservesStateOnError (T.agreed calls before)
          (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
      (headersEqual (fun s => (calls s).header) →
        (∀ (state : LayoutState) (count : Std.Usize) (sourceMatches : Bool),
          (∀ i, state = .Valid i → i.val < count.val) →
          layoutActive state = (before r).data.active →
          (∀ i, state = .Valid i → sourceMatches = decide (i.val = (T.locals r).planSource)) →
          ∃ act, active_layout state count = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧
              T.check r (before r) = .error .poisoned ∧
              (T.run calls before r).2.cache = (before r).cache) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate sourceMatches (T.locals r).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                  some (T.check r (before r)) ∧
                (T.run calls before r).2.cache = (before r).cache) ∧
              (g = .Ok () → (T.locals r).registered = true ∧
                ∀ a : CommonCall, a.Valid → a.common = normalizeCommonWorkspace (T.common r (before r)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check r (before r)) ∧
                      a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                          some (T.check r (before r)) ∧
                        a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check r (before r)) ∧
                        (T.run calls before r).2.cache = none) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e, r2.1 = .Err e →
                            resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                              some (T.check r (before r)) ∧
                            (T.run calls before r).2.cache = none) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e, r3 = .Err e →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                                  some (T.check r (before r)) ∧
                                (T.run calls before r).2.cache = none) ∧
                              (r3 = .Ok () →
                                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Ok r') =
                                  some (T.check r (before r)) ∧
                                some (keyModel a.key) = (T.run calls before r).2.cache))))))) ∧
        (∀ (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(T.check s (before s)).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (T.check s (before s)) ((T.check s (before s)).isOk && !(T.locals s).reserved)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (T.check s (before s)).isOk (T.locals s).reserved =
              ok (resFailed s)) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (out : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                  (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                    tailOk = true))
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[0]! else 0#u64)
                  (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true
                    then tailWireReduced.val[1]! else 0#u64)
                  (applyLocalReservation TransposePreflightError.preparationFailed
                    (T.check r (before r)) (resFailed r)).isOk = ok out ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                  .preparationFailed out (T.check r (before r)) =
                  T.agreed calls before r) ∧
        (∀ e, T.agreed calls before r = .error e →
          (T.run calls before r).2 = ⟨(before r).data, T.cached calls before r⟩ ∧
          PreflightPreservesStateOnError (T.agreed calls before)
            (fun s => (before s).data) (fun s => (T.run calls before s).2.data)) ∧
        (∀ v, T.agreed calls before r = .ok v →
          (T.run calls before r).2.data.source = (before r).data.source ∧
          (T.run calls before r).2.cache = T.cached calls before r ∧
          ∀ (state : LayoutState) (count dstIndex : Std.Usize),
            (∀ i, state = .Valid i → i.val < count.val) →
            layoutActive state = (before r).data.active →
            dstIndex.val = (T.locals r).planDestination →
            dstIndex.val < count.val →
            begin_write state count = ok (.Ok .Poisoned) ∧
            (∃ committed, commit_layout dstIndex count = ok (.Ok committed) ∧
              layoutActive committed = (T.run calls before r).2.data.active) ∧
            ∀ (subSem : MpiSemantics (T.source.parts T.axis)) (w : Equiv.Perm (Fin (n + 1)))
              (extra_count dst_local_len : Std.Usize)
              (src_local_len : Fin (T.source.parts T.axis) → Std.Usize)
              (peers : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → PeerSegment)
              (selfCoord : Fin (T.source.parts T.axis) → Std.Usize),
              extra_count.val = T.extra →
              (∀ j : Fin (T.source.parts T.axis),
                T.coords (T.rankAt (Function.update (T.coords r) T.axis j.val)) =
                  Function.update (T.coords r) T.axis j.val) →
              (∀ j : Fin (T.source.parts T.axis),
                (src_local_len j).val =
                  (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen) →
              dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
              (∀ (j p : Fin (T.source.parts T.axis)),
                let cj := Function.update (T.coords r) T.axis j.val
                (peers j p).send_len.val = sendSize T.source T.destination T.axis cj p.val ∧
                (peers j p).send_displacement.val = sendDisp T.source T.destination T.axis cj p.val ∧
                (peers j p).receive_len.val = recvSize T.source T.destination T.axis cj p.val ∧
                (peers j p).receive_displacement.val = recvDisp T.source T.destination T.axis cj p.val ∧
                ((peers j p).coordinate = selfCoord j ↔ p.val = j.val)) →
              (∀ j : Fin (T.source.parts T.axis),
                sendLen T.source T.destination T.axis
                  (Function.update (T.coords r) T.axis j.val) T.extra ≤ Usize.max) →
              (∀ j : Fin (T.source.parts T.axis),
                (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                  Usize.max) →
              (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
              recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
              ∀ (srcBuf : Fin (T.source.parts T.axis) → List α)
                (sendBufSeq : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis + 1) → List α)
                (sendSlices : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → List α)
                (recvBefore recvAfter : List α)
                (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
                (∀ j : Fin (T.source.parts T.axis),
                  (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra ≤
                    (srcBuf j).length) →
                (∀ j : Fin (T.source.parts T.axis),
                  ∀ i < (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen * T.extra,
                    (srcBuf j)[i]? =
                      some (T.sources before (Function.update (T.coords r) T.axis j.val) i)) →
                (∀ j : Fin (T.source.parts T.axis),
                  let rj := T.rankAt (Function.update (T.coords r) T.axis j.val)
                  (∀ i : Fin (sendLen T.source T.destination T.axis
                      (Function.update (T.coords r) T.axis j.val) T.extra),
                    (sendBufSeq j 0)[(wireSendEquiv T.source T.destination T.axis w
                      (Function.update (T.coords r) T.axis j.val) T.extra i).val]? =
                      some ((before rj).data.send i.val)) ∧
                  (∀ x, sendLen T.source T.destination T.axis
                      (Function.update (T.coords r) T.axis j.val) T.extra ≤ x →
                    x < (sendBufSeq j 0).length →
                    (sendBufSeq j 0)[x]? = some ((before rj).data.send x))) →
                (∀ (j p : Fin (T.source.parts T.axis)),
                  sendLen T.source T.destination T.axis
                    (Function.update (T.coords r) T.axis j.val) T.extra ≤
                    (sendBufSeq j p.castSucc).length) →
                sendLen T.source T.destination T.axis (T.coords r) T.extra ≤
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩
                    (Fin.last (T.source.parts T.axis))).length →
                (∀ (j p : Fin (T.source.parts T.axis)),
                  (peer_transfer_slice (peers j p) true none none extra_count = ok (.Ok none) →
                    sendBufSeq j p.succ = sendBufSeq j p.castSucc) ∧
                  (∀ sl, peer_transfer_slice (peers j p) true none none extra_count =
                      ok (.Ok (some sl)) →
                    ∃ (inp : PackPeerInputs n), inp.Valid T.source T.destination T.axis w
                        (Function.update (T.coords r) T.axis j.val) p ∧
                      (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
                        (sendBufSeq j p.succ)[x]? = (sendBufSeq j p.castSucc)[x]?) ∧
                      ∀ (batch : Std.Usize), batch.val < T.extra →
                        ∀ b, batch_block_bounds batch 0#usize (src_local_len j) batch sl.segment_start
                          sl.spatial_len = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice α),
                          src_s.length =
                            (T.source.layout (Function.update (T.coords r) T.axis j.val)).localLen →
                          dst_s.length = sl.spatial_len.val →
                          (∀ i < src_s.length, src_s.val[i]? = (srcBuf j)[b.src_start.val + i]?) →
                          (∀ i < dst_s.length,
                            dst_s.val[i]? = (sendBufSeq j p.castSucc)[b.dst_start.val + i]?) →
                          ∀ c1 c2 dst',
                            copy_region inst inp.extent inp.outer_len false inp.start
                              inp.rs inp.stride inp.sc true 0#usize 1#usize
                              inp.stride inp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                            ∀ i < sl.spatial_len.val,
                              (sendBufSeq j p.succ)[b.dst_start.val + i]? = dst'.val[i]?)) →
                (∀ (j p : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                  peer_transfer_slice (peers j p) true (some (selfCoord j)) none extra_count =
                    ok (.Ok (some sl)) →
                  ∀ off < sl.segment_end.val - sl.segment_start.val,
                    (sendSlices j p)[off]? =
                      (sendBufSeq j (Fin.last (T.source.parts T.axis)))[sl.segment_start.val + off]?) →
                recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ recvAfter.length →
                (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                  recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    some ((before r).data.receive i.val)) →
                (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  x < recvBefore.length → recvBefore[x]? = some ((before r).data.receive x)) →
                (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                  peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                    (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                    ok (.Ok (some sl)) →
                  sl.use_send_source = false →
                  ∀ off < sl.segment_end.val - sl.segment_start.val,
                    recvAfter[sl.segment_start.val + off]? =
                      (subSem.p2pRecv sendSlices ⟨T.coords r T.axis, T.onGrid r⟩ j)[off]?) →
                (∀ x,
                  (∀ (j : Fin (T.source.parts T.axis)) (sl : PeerTransferSlice),
                    peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                      (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                      ok (.Ok (some sl)) →
                    sl.use_send_source = false →
                    x < sl.segment_start.val ∨ sl.segment_end.val ≤ x) →
                  recvAfter[x]? = recvBefore[x]?) →
                (∀ x < (dstBuf 0).length, (dstBuf 0)[x]? = some ((before r).data.storage x)) →
                (∀ j : Fin (T.source.parts T.axis),
                  (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
                (∀ j : Fin (T.source.parts T.axis),
                  (peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                      (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                      ok (.Ok none) →
                    dstBuf j.succ = dstBuf j.castSucc) ∧
                  (∀ sl, peer_transfer_slice (peers ⟨T.coords r T.axis, T.onGrid r⟩ j) false none
                      (some (selfCoord ⟨T.coords r T.axis, T.onGrid r⟩)) extra_count =
                      ok (.Ok (some sl)) →
                    let src_eff :=
                      if sl.use_send_source then
                        sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis))
                      else recvAfter
                    ∃ (peerInp : UnpackPeerInputs n),
                      peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                      (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                          (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                        ∃ chunks : List (ℕ × ℕ),
                          CoversSlabs T.extra chunks ∧
                          ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                            ∀ (src_batch dst_batch : Std.Usize),
                              src_batch.val = ch.1 + i → dst_batch.val = i →
                              ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len
                                  dst_batch 0#usize dst_local_len = ok (.Ok b) →
                                ∀ (src_s dst_s : Slice α),
                                  src_s.length = sl.spatial_len.val →
                                  dst_s.length = (T.destination.layout (T.coords r)).localLen →
                                  (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                                  (∀ y < dst_s.length, dst_s.val[y]? =
                                    (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                      b.dst_start.val + y]?) →
                                  ∀ c1 c2 dst',
                                    copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                                      peerInp.rs peerInp.stride peerInp.sc false peerInp.start
                                      peerInp.rs peerInp.stride peerInp.dc src_s dst_s =
                                      ok (.Ok (), c1, c2, dst') →
                                    ∀ y < (T.destination.layout (T.coords r)).localLen,
                                      (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen +
                                        b.dst_start.val + y]? = dst'.val[y]?)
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
                          CoversSlabs
                            ((permuteRegion w (recvRegion T.source T.destination T.axis (T.coords r)
                              j.val)).ext ax) slabs ∧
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
                                slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                                  peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                                  ok (.Ok dsum, dext) →
                                copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                                  pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                                  peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                                ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
                (∀ slot < (dstBuf 0).length,
                  (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
                    some ((T.run calls before r).2.data.storage slot)) ∧
                (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
                  (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = (dstBuf 0)[slot]?) ∧
                (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[
                    (wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    some ((T.run calls before r).2.data.send i.val)) ∧
                (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  x < (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0).length →
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                    some ((T.run calls before r).2.data.send x)) ∧
                (∀ x, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ (Fin.last (T.source.parts T.axis)))[x]? =
                    (sendBufSeq ⟨T.coords r T.axis, T.onGrid r⟩ 0)[x]?) ∧
                (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                  recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    some ((T.run calls before r).2.data.receive i.val)) ∧
                (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
                  ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                    (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
                  recvAfter[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                    recvBefore[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]?) ∧
                (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  x < recvBefore.length → recvAfter[x]? = some ((T.run calls before r).2.data.receive x)) ∧
                (∀ x, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ x →
                  recvAfter[x]? = recvBefore[x]?))) := by
  have hcacheEq : (T.run calls before r).2.cache = T.cached calls before r := by
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag]
    | ok v => rw [T.run_ok calls before r hag]
  obtain ⟨headerSent, hheadExp, hheadRed, hheadBad, hheadOk⟩ :=
    setting_program_in_place_final (inst := inst) sem T hmode hinPlace calls before r
      headerValues headerPaired hheadLen hheadEq hheadPLen
  refine ⟨headerSent, hheadExp, hheadRed, fun hbad => ?_, fun hok => ?_⟩
  · obtain ⟨_, _, hrunB, hpresB⟩ := hheadBad hbad
    exact ⟨congrArg Prod.snd hrunB, hpresB⟩
  · obtain ⟨hprep, hagree, herr, hgood⟩ := hheadOk hok
    refine ⟨by simpa only [hcacheEq] using hprep, hagree, fun e he => ?_, fun v hv => ?_⟩
    · obtain ⟨_, _, hrunE, hpresE⟩ := herr e he
      exact ⟨congrArg Prod.snd hrunE, hpresE⟩
    · obtain ⟨_, hsrc, hpay⟩ := hgood v hv
      refine ⟨hsrc, hcacheEq, fun state count dstIndex hstate hact hdstIdx hdstLt => ?_⟩
      obtain ⟨hbw, hcom, hpay2⟩ := hpay state count dstIndex hstate hact hdstIdx hdstLt
      refine ⟨hbw, hcom, fun subSem w extra_count dst_local_len src_local_len peers selfCoord
        hex hfibre hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq
        sendSlices recvBefore recvAfter dstBuf hsrcBufLen hsrcBufVal hsendBuf0 hsendBufLen
        hselfSendLen hpackSteps hsliceSend hrecvLen hrecvBeforeIn hrecvBeforeOut hsliceRecv
        hrecvPres hdst0Val hdstBufLen hunpackSteps => ?_⟩
      exact (hpay2 subSem w extra_count dst_local_len src_local_len peers selfCoord
        hex hfibre hsrcLoc hdstLoc hpeers hsendFit hsrcFit hdstFit hrecvFit srcBuf sendBufSeq
        sendSlices recvBefore recvAfter dstBuf hsrcBufLen hsrcBufVal hsendBuf0 hsendBufLen
        hselfSendLen hpackSteps hsliceSend hrecvLen hrecvBeforeIn hrecvBeforeOut hsliceRecv
        hrecvPres hdst0Val hdstBufLen hunpackSteps).2

end PencilSpec.Impl.Array.Transpose.P2pExecution
