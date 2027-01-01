import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.Array.Transpose.AlltoallvPreflight
import PencilSpec.Impl.Array.Transpose.AlltoallvExchange
import PencilSpec.Impl.Array.Transpose.ExecutionSteps
import PencilSpec.Impl.Array.ManyStateRefinement

/-!
# Refinement of `TransposeExecution.Setting` for `AllToAllvTransposePlan` (`10d1`)

Composes:
- `AlltoallvPreflight` (`agree_execute_preflight`: header, descriptor prefix chunks, fused tail
  with 1 failure bit, `MpiSemantics.allreduceMax`),
- `PreflightCommon` (`views_gate` / `active_layout` + `in_place_gate`, staged `cache_hit`,
  `ensure_workspace`, `exchange_requirements`, `fill_exchange_counts`, and `check_peer_regions`
  staged strictly inside `fill_exchange_counts = Ok ()`, with explicit workspace capacity
  normalization so positive `sendCap`/`recvCap` are directly satisfiable),
- `ExecutionSteps` (`pack_source`, `unpack_views`, `begin_write` + `unpack_in_place` +
  `commit_layout`, covering both `Serial`/multi-batch `Region::blocks` and single-batch parallel
  `Exec::copy` slab-split),
- `AlltoallvExchange` (`fill_exchange_counts` + pairwise `MpiSemantics.alltoallv` on the
  subcommunicator along `T.axis`, allowing uneven per-rank send totals and preserving both the
  skipped self-receive segment and receive tail).

Closes the 10 `Setting.{agreed, run, program}` rows for `AllToAllvTransposePlan::execute_views`
and `AllToAllvTransposePlan::execute_in_place`.
-/

namespace PencilSpec.Impl.Array.Transpose.AlltoallvExecution

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Spec.Array.Collectives
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Algorithm.Array.TransposeBuffer
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.TransposeExchange
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Algorithm.Array.RegionWalk.Distributed
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.PreflightKernelRefinement
open PencilSpec.Impl.Array.ExecutionPreflightRefinement
open PencilSpec.Impl.Array.ManyStateRefinement
open PencilSpec.Impl.Array.Transpose.Shared
open PencilSpec.Impl.Array.Transpose.PreflightCounts
open PencilSpec.Impl.Array.Transpose.PreflightCommon
open PencilSpec.Impl.Array.Transpose.RegionCopy
open PencilSpec.Impl.Array.Transpose.SlabCopy
open PencilSpec.Impl.Array.Transpose.Regions
open PencilSpec.Impl.Array.Transpose.TransferBounds
open PencilSpec.Impl.Array.Transpose.ExchangeBuffers
open PencilSpec.Impl.Array.Transpose.ExecutionSteps
open PencilSpec.Impl.Array.Transpose.AlltoallvPreflight
open PencilSpec.Impl.Array.Transpose.AlltoallvExchange

/-! ## Workspace capacity normalization

`CommonCall.common` sets `workspace := ⟨a.wsSend.val, 0, a.wsRecv.val, 0⟩` because Rust's
`ensure_workspace` checks lengths (`Vec::len`), not capacities. Normalizing `sendCap`/`recvCap`
to `0` preserves every preflight function (`ensureWorkspace`, `prepareFull`, `prepareCommon`,
`cacheAfter`, `prepareViews`, `prepareInPlace`, `Setting.check`) so callers with positive
workspace capacities satisfy `a.common = normalizeCommonWorkspace (T.common r (before r))`. -/

def normalizeWorkspace (w : WorkspaceLengths) : WorkspaceLengths :=
  ⟨w.sendLen, 0, w.recvLen, 0⟩

def normalizeCommonWorkspace (c : Common) : Common :=
  { c with workspace := normalizeWorkspace c.workspace }

lemma ensureWorkspace_normalize (req : ℕ × ℕ) (w : WorkspaceLengths) :
    ensureWorkspace req (normalizeWorkspace w) = ensureWorkspace req w := rfl

lemma prepareFull_normalize (c : Common) :
    prepareFull (normalizeCommonWorkspace c) = prepareFull c := rfl

lemma prepareCommon_normalize (c : Common) :
    prepareCommon (normalizeCommonWorkspace c) = prepareCommon c := rfl

lemma cacheAfter_normalize (c : Common) :
    cacheAfter (normalizeCommonWorkspace c) = cacheAfter c := rfl

lemma prepareViews_normalize (c : Common) (ps pd s d : ℕ) (se de : List ℕ) :
    prepareViews (normalizeCommonWorkspace c) ps pd s d se de =
      prepareViews c ps pd s d se de := rfl

lemma prepareInPlace_normalize (c : Common) (ps : ℕ) (act : Option ℕ) (reg : Bool) :
    prepareInPlace (normalizeCommonWorkspace c) ps act reg =
      prepareInPlace c ps act reg := rfl

lemma cacheAfter_of_prepareCommon_ok (c : Common) {v : ℕ × ℕ}
    (hok : prepareCommon c = .ok v) :
    cacheAfter c = some (c.batch, c.sourceLen, c.destinationLen) := by
  unfold prepareCommon at hok
  unfold cacheAfter
  by_cases hhit : c.cached = some (c.batch, c.sourceLen, c.destinationLen)
  · rw [ite_eq_left hhit]; exact hhit
  · rw [ite_eq_right hhit] at hok ⊢
    unfold prepareFull at hok
    cases hreq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
    | none => simp [hreq] at hok
    | some req =>
      simp only [hreq] at hok ⊢
      cases hws : ensureWorkspace req c.workspace with
      | error e => simp [hws, Except.bind] at hok
      | ok _ =>
        have hfull : prepareFull c = .ok v := by
          unfold prepareFull; simpa [hreq, hws] using hok
        simp [hws, hfull]

lemma reaches_and_cacheAfter_of_check_ok {N M k : ℕ} {α : Type} (T : Setting N M k) (r : Fin k)
    (s : RankState α) {v : ℕ × ℕ} (hok : T.check r s = .ok v) :
    T.reaches r s = true ∧
      cacheAfter (T.common r s) =
        some (T.extra, (T.source.layout (T.coords r)).localLen * T.extra,
          (T.destination.layout (T.coords r)).localLen * T.extra) := by
  unfold Setting.check at hok
  unfold Setting.reaches
  cases hip : T.inPlace with
  | false =>
    simp only [hip, Bool.false_eq_true, ite_false] at hok ⊢
    by_cases h1 : (T.locals r).views.1 = (T.locals r).planSource
    · by_cases h2 : (T.locals r).views.2 = (T.locals r).planDestination
      · by_cases h3 : (T.locals r).extras.1 = (T.locals r).extras.2
        · simp only [prepareViews, h1, h2, h3, ne_eq, not_true_eq_false, ite_false] at hok
          refine ⟨by simp [h1, h2, h3], ?_⟩
          simpa [Setting.common] using cacheAfter_of_prepareCommon_ok (T.common r s) hok
        · simp [prepareViews, h1, h2, h3] at hok
      · simp [prepareViews, h1, h2] at hok
    · simp [prepareViews, h1] at hok
  | true =>
    simp only [hip, ite_true] at hok ⊢
    cases hact : s.data.active with
    | none => simp [prepareInPlace, hact] at hok
    | some i =>
      by_cases h1 : i = (T.locals r).planSource
      · by_cases h2 : (T.locals r).registered = true
        · simp only [prepareInPlace, hact, h1, h2, ne_eq, not_true_eq_false, Bool.not_true,
            Bool.false_eq_true, ite_false] at hok
          refine ⟨by simp [hact, h1, h2], ?_⟩
          simpa [Setting.common] using cacheAfter_of_prepareCommon_ok (T.common r s) hok
        · simp [prepareInPlace, hact, h1, h2] at hok
      · simp [prepareInPlace, hact, h1] at hok

lemma setting_cached_of_agreed_ok [NeZero k] {N M : ℕ} {α : Type} (T : Setting N M k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) {v : ℕ × ℕ} (hok : T.agreed calls before r = .ok v) :
    T.cached calls before r =
      some (T.extra, (T.source.layout (T.coords r)).localLen * T.extra,
        (T.destination.layout (T.coords r)).localLen * T.extra) := by
  unfold Setting.agreed agreement at hok
  rw [hmode] at hok
  unfold allToAllPreflight at hok
  by_cases hh : headersEqual (fun s => (calls s).header)
  · simp only [hh, not_true_eq_false, ite_false] at hok
    cases hf : fusedBits (fun s => (calls s).words) (fun s (_ : Fin 1) => !(T.check s (before s)).isOk) r with
    | none => simp [hf] at hok
    | some bits =>
      simp only [hf] at hok
      by_cases hb : bits 0 = 0
      · simp [hb] at hok
        obtain ⟨hreach, hcache⟩ := reaches_and_cacheAfter_of_check_ok T r (before r) hok
        unfold Setting.cached
        simp [hh, hreach, hcache]
      · simp [hb] at hok
        cases hc : T.check r (before r) <;> simp [hc] at hok
  · rw [ite_eq_left hh] at hok; cases hok

/-! ## Staged `prepare_common` helper

Derives branch-by-branch staging of `check_peer_regions` strictly inside `fill_exchange_counts`
returning `Ok ()` from `PreflightCommon.prepare_common_spec`, matching `transpose.rs:592-622`. -/

private lemma prepare_common_staged {a : CommonCall} {T : Except TransposePreflightError (ℕ × ℕ)}
    {K : Option (ℕ × ℕ × ℕ)} (ho : CommonOutcome a T K) :
    ∃ hit, cache_hit a.cached a.key = ok hit ∧
      (hit = true → ∃ w,
        ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
        resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w = some T ∧
        a.cached.map keyModel = K) ∧
      (hit = false →
        ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
        (∀ e, r1 = .Err e →
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
            some T ∧ a.cached.map keyModel = K) ∧
        (∀ r', r1 = .Ok r' → a.allocates = false →
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
            (.Err .PreparationFailed) = some T ∧ K = none) ∧
        (∀ r', r1 = .Ok r' → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
          ∃ r2,
            fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
              a.selfIndex sc sd rc rd = ok r2 ∧
            (∀ e2, r2.1 = .Err e2 →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                (.Err e2) = some T ∧ K = none) ∧
            (r2.1 = .Ok () →
              ∃ r3,
                check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                  a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                  a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                (∀ e3, r3 = .Err e3 →
                  resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                    (.Err e3) = some T ∧ K = none) ∧
                (r3 = .Ok () →
                  resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                    (.Ok r') = some T ∧ some (keyModel a.key) = K)))) := by
  obtain ⟨hit, hhit, htrue, hfalse⟩ := ho
  refine ⟨hit, hhit, htrue, fun hf => ?_⟩
  obtain ⟨r1, hr1, herr1, hnoalloc, halloc⟩ := hfalse hf
  refine ⟨r1, hr1, herr1, hnoalloc, fun r' hr1' ha sc sd rc rd hrc => ?_⟩
  obtain ⟨r2, r3, hr2, hr3, hm, hk⟩ := halloc r' hr1' ha sc sd rc rd hrc
  refine ⟨r2, hr2, fun e2 he2 => ?_, fun hok2 => ?_⟩
  · simp [fullTail, he2] at hm hk
    exact ⟨hm, hk.symm⟩
  · refine ⟨r3, hr3, fun e3 he3 => ?_, fun hok3 => ?_⟩
    · simp [fullTail, hok2, he3] at hm hk
      exact ⟨hm, hk.symm⟩
    · simp [fullTail, hok2, hok3] at hm hk
      exact ⟨hm, hk⟩

/-! ## Concrete ordered Alltoallv execution event trace (`Setting.program`) -/

/-- Exact ordered wire and local-stage events of `AllToAllvTransposePlan::execute_views` and
`AllToAllvTransposePlan::execute_in_place`. -/
inductive AlltoallvEvent where
  | headerMax (words : ℕ)
  | descriptorChunkMax (words : ℕ)
  | localPreflight
  | fusedTailMax (words : ℕ)
  | pack (skipSelf : Bool) (sendLen : ℕ)
  | alltoallv (subcommSize : ℕ) (sendLen recvLen : ℕ)
  | unpackViews (recvLen dstLen : ℕ)
  | beginWrite
  | unpackInPlace (sendLen recvLen dstLen : ℕ)
  | commit (dstLayout : ℕ)
  deriving DecidableEq, Repr

def AlltoallvEvent.isPayload : AlltoallvEvent → Bool
  | .pack .. | .alltoallv .. | .unpackViews .. | .beginWrite
  | .unpackInPlace .. | .commit .. => true
  | _ => false

/-- Trace on header mismatch: single 10-word MAX allreduce, no local preflight, no payload. -/
def headerMismatchTrace : List AlltoallvEvent :=
  [.headerMax 10]

/-- Trace when headers agree and preflight runs: 10-word header MAX, `descriptorChunks` 128-word
prefix chunk MAXes, local preflight, and one fused tail MAX (`1 + 2 * tailLen` words). -/
def preflightAgreedTrace (descLen : ℕ) : List AlltoallvEvent :=
  [.headerMax 10] ++
    List.replicate (descriptorChunks descLen) (.descriptorChunkMax 128) ++
    [.localPreflight, .fusedTailMax (1 + 2 * descriptorTailLen descLen)]

/-- Trace of an accepted out-of-place `AllToAllvTransposePlan::execute_views` call. -/
def alltoallvViewsTrace (descLen sendLen subcommSize recvLen dstLen : ℕ) : List AlltoallvEvent :=
  preflightAgreedTrace descLen ++
    [.pack true sendLen, .alltoallv subcommSize sendLen recvLen, .unpackViews recvLen dstLen]

/-- Trace of an accepted in-place `AllToAllvTransposePlan::execute_in_place` call. -/
def alltoallvInPlaceTrace (descLen sendLen subcommSize recvLen dstLen dstLayout : ℕ) :
    List AlltoallvEvent :=
  preflightAgreedTrace descLen ++
    [.pack false sendLen, .alltoallv subcommSize sendLen recvLen,
      .beginWrite, .unpackInPlace sendLen recvLen dstLen, .commit dstLayout]

lemma headerMismatchTrace_no_payload :
    ∀ ev ∈ headerMismatchTrace, ev.isPayload = false := by
  intro ev hev; simp [headerMismatchTrace] at hev; subst hev; rfl

lemma preflightAgreedTrace_no_payload (descLen : ℕ) :
    ∀ ev ∈ preflightAgreedTrace descLen, ev.isPayload = false := by
  intro ev hev
  simp only [preflightAgreedTrace, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
    List.mem_replicate] at hev
  rcases hev with (rfl | ⟨_, rfl⟩) | rfl | rfl <;> rfl

lemma headerMismatchTrace_no_local :
    AlltoallvEvent.localPreflight ∉ headerMismatchTrace := by
  simp [headerMismatchTrace]

/-! ## Subcommunicator rank coordinate helper -/

/-- Rank in `Fin k` corresponding to subcommunicator peer `s` along `T.axis` from base rank `r`. -/
def subRank {n M k : ℕ} (T : Setting (n + 1) M k) (r : Fin k)
    (s : Fin (T.source.parts T.axis)) : Fin k :=
  T.rankAt (subCoord T.source T.axis (T.coords r) s)

lemma subRank_self {n M k : ℕ} (T : Setting (n + 1) M k) (r : Fin k) :
    subRank T r ⟨T.coords r T.axis, T.onGrid r⟩ = r := by
  unfold subRank subCoord
  simp [Function.update_eq_self, T.own r]

/-! ## `TransposeExecution.Setting.agreed` (`execute_views` and `execute_in_place`) -/

section SettingAgreed

variable {N M k : ℕ} [NeZero k] {α : Type}

/-- **`TransposeExecution.Setting.agreed` (`AllToAllvTransposePlan::execute_views`).**
Composes `AlltoallvPreflight.agreement_alltoallv_final` (`expand_for_max`, `MpiSemantics.allreduceMax`,
`paired_max_agrees`, `preflight_outcome`) with `views_gate` and staged `prepare_common`
(`cache_hit`, `ensure_workspace`, `exchange_requirements`, `fill_exchange_counts`, and
`check_peer_regions` staged strictly inside `fill_exchange_counts = Ok ()`) with normalized
workspace capacities so positive `sendCap`/`recvCap` are directly satisfiable. -/
theorem setting_agreed_views_final (T : Setting N M k) (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = false)
    (sourceMatches destinationMatches : Fin k → Bool)
    (sourceExtra destinationExtra : Fin k → Slice Std.Usize)
    (hs : ∀ s, sourceMatches s = decide ((T.locals s).views.1 = (T.locals s).planSource))
    (hd : ∀ s, destinationMatches s = decide ((T.locals s).views.2 = (T.locals s).planDestination))
    (hse : ∀ s, vals (sourceExtra s) = (T.locals s).extras.1)
    (hde : ∀ s, vals (destinationExtra s) = (T.locals s).extras.2)
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          T.agreed calls before r = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ g, views_gate (sourceMatches s) (destinationMatches s)
              (sourceExtra s) (destinationExtra s) = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                (.Err e) = some (T.check s (before s)) ∧
              T.reaches s (before s) = false) ∧
            (g = .Ok () → T.reaches s (before s) = true ∧
              ∀ a : CommonCall, a.Valid →
                a.common = normalizeCommonWorkspace (T.common s (before s)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                      some (T.check s (before s)) ∧
                    a.cached.map keyModel = cacheAfter (T.common s (before s))) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err e) = some (T.check s (before s)) ∧
                      a.cached.map keyModel = cacheAfter (T.common s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err .PreparationFailed) = some (T.check s (before s)) ∧
                      cacheAfter (T.common s (before s)) = none) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e2) = some (T.check s (before s)) ∧
                          cacheAfter (T.common s (before s)) = none) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e3) = some (T.check s (before s)) ∧
                              cacheAfter (T.common s (before s)) = none) ∧
                            (r3 = .Ok () →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Ok r') = some (T.check s (before s)) ∧
                              some (keyModel a.key) = cacheAfter (T.common s (before s)))))))) ∧
          ∀ (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (T.check r (before r)) =
                    T.agreed calls before r) := by
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    agreement_alltoallv_final (γ := ℕ × ℕ) sem calls (fun s => (T.locals s).reserved) r
      header headerPaired hhLen hhEq hhPairLen
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => ?_, fun heq => ⟨fun s => ?_, ?_⟩⟩
  · unfold Setting.agreed
    rw [hmode]
    exact hmis hne (fun s => T.check s (before s))
  · have hcheck : T.check s (before s) =
        prepareViews (T.common s (before s)) (T.locals s).planSource (T.locals s).planDestination
          (T.locals s).views.1 (T.locals s).views.2 (T.locals s).extras.1 (T.locals s).extras.2 := by
      simp [Setting.check, hinPlace]
    have hreach : T.reaches s (before s) =
        ((T.locals s).views.1 == (T.locals s).planSource &&
          (T.locals s).views.2 == (T.locals s).planDestination &&
          (T.locals s).extras.1 == (T.locals s).extras.2) := by
      simp [Setting.reaches, hinPlace]
    obtain ⟨g, hg, hgerr, hgok⟩ :=
      prepare_execution_final (sourceMatches s) (destinationMatches s)
        (sourceExtra s) (destinationExtra s) (T.locals s).planSource (T.locals s).planDestination
        (T.locals s).views.1 (T.locals s).views.2 (hs s) (hd s)
    refine ⟨g, hg, fun e he => ⟨?_, ?_⟩, fun hok => ⟨?_, fun a hv hcom => ?_⟩⟩
    · rw [hcheck, ← hse s, ← hde s]; exact hgerr e he (T.common s (before s))
    · have hgval := views_gate_eq (sourceMatches s) (destinationMatches s) (sourceExtra s) (destinationExtra s)
      rw [hg] at hgval
      have hge := Result.ok_injective hgval
      rw [he] at hge
      rw [hreach, ← hse s, ← hde s]
      rw [hs s, hd s] at hge
      by_cases e1 : (T.locals s).views.1 = (T.locals s).planSource
      · by_cases e2 : (T.locals s).views.2 = (T.locals s).planDestination
        · by_cases e3 : vals (sourceExtra s) = vals (destinationExtra s)
          · simp [e1, e2, e3] at hge
          · simp [e1, e2, e3]
        · simp [e1, e2]
      · simp [e1]
    · have hgval := views_gate_eq (sourceMatches s) (destinationMatches s) (sourceExtra s) (destinationExtra s)
      rw [hg] at hgval
      have hge := Result.ok_injective hgval
      rw [hok] at hge
      rw [hreach, ← hse s, ← hde s]
      rw [hs s, hd s] at hge
      by_cases e1 : (T.locals s).views.1 = (T.locals s).planSource
      · by_cases e2 : (T.locals s).views.2 = (T.locals s).planDestination
        · by_cases e3 : vals (sourceExtra s) = vals (destinationExtra s)
          · simp [e1, e2, e3]
          · simp [e1, e2, e3] at hge
        · simp [e1, e2] at hge
      · simp [e1] at hge
    · have ho := hgok hok a hv
      rw [hcom, prepareViews_normalize, cacheAfter_normalize, hse s, hde s, ← hcheck] at ho
      exact prepare_common_staged ho
  · intro tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    have hrun := hmatch heq (fun s => T.check s (before s))
      tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    simpa only [Setting.agreed, hmode] using hrun

/-- **`TransposeExecution.Setting.agreed` (`AllToAllvTransposePlan::execute_in_place`).**
Composes `AlltoallvPreflight.agreement_alltoallv_final` with `active_layout`, `in_place_gate`, and
staged `prepare_common` (`cache_hit`, `ensure_workspace`, `exchange_requirements`,
`fill_exchange_counts`, `check_peer_regions`) under normalized workspace capacities. -/
theorem setting_agreed_in_place_final (T : Setting N M k) (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = true)
    (state : Fin k → ArrayControlKernel.LayoutState) (count : Fin k → Std.Usize)
    (sourceMatches : Fin k → Bool)
    (hact : ∀ s, (before s).data.active = layoutActive (state s))
    (hstate : ∀ s i, state s = .Valid i → i.val < (count s).val)
    (hs : ∀ s i, state s = .Valid i → sourceMatches s = decide (i.val = (T.locals s).planSource))
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          T.agreed calls before r = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ act, ArrayControlKernel.active_layout (state s) (count s) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ T.check s (before s) = .error .poisoned ∧
              T.reaches s (before s) = false) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                  (.Err e) = some (T.check s (before s)) ∧
                T.reaches s (before s) = false) ∧
              (g = .Ok () → (T.locals s).registered = true ∧ T.reaches s (before s) = true ∧
                ∀ a : CommonCall, a.Valid →
                  a.common = normalizeCommonWorkspace (T.common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check s (before s)) ∧
                      a.cached.map keyModel = cacheAfter (T.common s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some (T.check s (before s)) ∧
                        a.cached.map keyModel = cacheAfter (T.common s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check s (before s)) ∧
                        cacheAfter (T.common s (before s)) = none) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some (T.check s (before s)) ∧
                            cacheAfter (T.common s (before s)) = none) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some (T.check s (before s)) ∧
                                cacheAfter (T.common s (before s)) = none) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some (T.check s (before s)) ∧
                                some (keyModel a.key) = cacheAfter (T.common s (before s))))))))) ∧
          ∀ (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (T.check r (before r)) =
                    T.agreed calls before r) := by
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    agreement_alltoallv_final (γ := ℕ × ℕ) sem calls (fun s => (T.locals s).reserved) r
      header headerPaired hhLen hhEq hhPairLen
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => ?_, fun heq => ⟨fun s => ?_, ?_⟩⟩
  · unfold Setting.agreed
    rw [hmode]
    exact hmis hne (fun s => T.check s (before s))
  · have hcheck : T.check s (before s) =
        prepareInPlace (T.common s (before s)) (T.locals s).planSource (layoutActive (state s))
          (T.locals s).registered := by
      simp [Setting.check, hinPlace, hact s]
    have hreach : T.reaches s (before s) =
        (layoutActive (state s) == some (T.locals s).planSource && (T.locals s).registered) := by
      simp [Setting.reaches, hinPlace, hact s]
    obtain ⟨act, hactEq, haerr, haok⟩ :=
      prepare_in_place_final (state s) (count s) (sourceMatches s) (T.locals s).registered
        (T.locals s).planSource (hstate s) (hs s)
    refine ⟨act, hactEq, fun e he => ?_, fun i hi => ?_⟩
    · obtain ⟨heP, hprep⟩ := haerr e he
      have hstP : state s = .Poisoned := by
        have hv := active_layout_eq (state s) (count s)
        rw [hactEq] at hv
        have heq' := Result.ok_injective hv
        rw [he] at heq'
        cases hs' : state s with
        | Poisoned => rfl
        | Valid j => simp [hs', hstate s j hs'] at heq'
      refine ⟨heP, by rw [hcheck]; exact hprep (T.common s (before s)), ?_⟩
      rw [hreach, hstP]; rfl
    · obtain ⟨g, hg, hgerr, hgok⟩ := haok i hi
      have hstV : state s = .Valid i := by
        have hv := active_layout_eq (state s) (count s)
        rw [hactEq] at hv
        have heq' := Result.ok_injective hv
        rw [hi] at heq'
        cases hs' : state s with
        | Poisoned => simp [hs'] at heq'
        | Valid j =>
          simp only [hs', hstate s j hs', ↓reduceIte, core.result.Result.Ok.injEq] at heq'
          subst heq'; rfl
      refine ⟨g, hg, fun e he => ⟨by rw [hcheck]; exact hgerr e he (T.common s (before s)), ?_⟩,
        fun hok => ⟨(hgok hok).1, ?_, fun a hv hcom => ?_⟩⟩
      · have hgv := in_place_gate_eq (sourceMatches s) (T.locals s).registered
        rw [hg] at hgv
        have hge := Result.ok_injective hgv
        rw [he, hs s i hstV] at hge
        rw [hreach, hstV]
        by_cases e1 : i.val = (T.locals s).planSource
        · cases hreg : (T.locals s).registered <;> simp [layoutActive, e1, hreg] at hge ⊢
        · simp [layoutActive, e1]
      · have hgv := in_place_gate_eq (sourceMatches s) (T.locals s).registered
        rw [hg] at hgv
        have hge := Result.ok_injective hgv
        rw [hok, hs s i hstV] at hge
        rw [hreach, hstV]
        by_cases e1 : i.val = (T.locals s).planSource
        · cases hreg : (T.locals s).registered <;> simp [layoutActive, e1, hreg] at hge ⊢
        · simp [layoutActive, e1] at hge
      · have ho := (hgok hok).2 a hv
        rw [hcom, prepareInPlace_normalize, cacheAfter_normalize, ← hcheck] at ho
        exact prepare_common_staged ho
  · intro tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    have hrun := hmatch heq (fun s => T.check s (before s))
      tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    simpa only [Setting.agreed, hmode] using hrun

end SettingAgreed

/-! ## `TransposeExecution.Setting.run` (`result` and `cache` observations) -/

section SettingRunResultCache

variable {N M k : ℕ} [NeZero k] {α : Type}

private lemma run_fst_eq_map_agreed (T : Setting N M k) (calls : Fin k → ExecCall)
    (before : Fin k → RankState α) (r : Fin k) :
    (T.run calls before r).1 = (T.agreed calls before r).map (fun _ => ()) := by
  cases h : T.agreed calls before r with
  | error e => rw [T.run_error calls before r h]; rfl
  | ok v => rw [T.run_ok calls before r h]; rfl

private lemma run_cache_eq_cached (T : Setting N M k) (calls : Fin k → ExecCall)
    (before : Fin k → RankState α) (r : Fin k) :
    (T.run calls before r).2.cache = T.cached calls before r := by
  cases h : T.agreed calls before r with
  | error e => rw [T.run_error calls before r h]
  | ok v => rw [T.run_ok calls before r h]

/-- **`TransposeExecution.Setting.run` (`result`, `AllToAllvTransposePlan::execute_views`).**
Refines `(T.run calls before r).1` through the full preflight agreement (`views_gate`, staged
`cache_hit` / `ensure_workspace` / `exchange_requirements` / `fill_exchange_counts` /
`check_peer_regions`, `expand_for_max`, `MpiSemantics.allreduceMax`, `paired_max_agrees`,
`preflight_outcome`). -/
theorem setting_run_views_result_final (T : Setting N M k) (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = false)
    (sourceMatches destinationMatches : Fin k → Bool)
    (sourceExtra destinationExtra : Fin k → Slice Std.Usize)
    (hs : ∀ s, sourceMatches s = decide ((T.locals s).views.1 = (T.locals s).planSource))
    (hd : ∀ s, destinationMatches s = decide ((T.locals s).views.2 = (T.locals s).planDestination))
    (hse : ∀ s, vals (sourceExtra s) = (T.locals s).extras.1)
    (hde : ∀ s, vals (destinationExtra s) = (T.locals s).extras.2)
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (T.run calls before r).1 = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ g, views_gate (sourceMatches s) (destinationMatches s)
              (sourceExtra s) (destinationExtra s) = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                (.Err e) = some (T.check s (before s))) ∧
            (g = .Ok () →
              ∀ a : CommonCall, a.Valid →
                a.common = normalizeCommonWorkspace (T.common s (before s)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                      some (T.check s (before s))) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err e) = some (T.check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err .PreparationFailed) = some (T.check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e2) = some (T.check s (before s))) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e3) = some (T.check s (before s))) ∧
                            (r3 = .Ok () →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Ok r') = some (T.check s (before s)))))))) ∧
          ∀ (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  (finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (T.check r (before r))).map (fun _ => ()) =
                    (T.run calls before r).1) := by
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    setting_agreed_views_final T sem calls before r hmode hinPlace sourceMatches destinationMatches
      sourceExtra destinationExtra hs hd hse hde header headerPaired hhLen hhEq hhPairLen
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => by rw [run_fst_eq_map_agreed, hmis hne]; rfl, fun heq => ?_⟩
  obtain ⟨hloc, htail⟩ := hmatch heq
  refine ⟨fun s => ?_, fun tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair => ?_⟩
  · obtain ⟨g, hg, hgerr, hgok⟩ := hloc s
    refine ⟨g, hg, fun e he => (hgerr e he).1, fun hok a hv hcom => ?_⟩
    obtain ⟨hit, hhit, htrue, hfalse⟩ := (hgok hok).2 a hv hcom
    refine ⟨hit, hhit, fun ht => by obtain ⟨w, hw, hm, _⟩ := htrue ht; exact ⟨w, hw, hm⟩,
      fun hf => ?_⟩
    obtain ⟨r1, hr1, herr1, hno, hall⟩ := hfalse hf
    refine ⟨r1, hr1, fun e he => (herr1 e he).1, fun r' hr' ha => (hno r' hr' ha).1,
      fun r' hr' ha sc sd rc rd hrc => ?_⟩
    obtain ⟨r2, hr2, herr2, hok2⟩ := hall r' hr' ha sc sd rc rd hrc
    refine ⟨r2, hr2, fun e2 he2 => (herr2 e2 he2).1, fun hok2' => ?_⟩
    obtain ⟨r3, hr3, herr3, hok3⟩ := hok2 hok2'
    exact ⟨r3, hr3, fun e3 he3 => (herr3 e3 he3).1, fun hok3' => (hok3 hok3').1⟩
  · obtain ⟨cs, ts, hcs, hts, hrest⟩ :=
      htail tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
        htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    refine ⟨cs, ts, hcs, hts, fun cr tws twr tr hcr htwsL htws0 htwsI htwr htrL htrI => ?_⟩
    obtain ⟨cok, tok, o, hcok, htok, hout, hfin⟩ :=
      hrest cr tws twr tr hcr htwsL htws0 htwsI htwr htrL htrI
    exact ⟨cok, tok, o, hcok, htok, hout, by rw [hfin, run_fst_eq_map_agreed]⟩

/-- **`TransposeExecution.Setting.run` (`result`, `AllToAllvTransposePlan::execute_in_place`).**
Refines `(T.run calls before r).1` through `active_layout`, `in_place_gate`, staged
`prepare_common`, and the fused Alltoallv preflight agreement. -/
theorem setting_run_in_place_result_final (T : Setting N M k) (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = true)
    (state : Fin k → ArrayControlKernel.LayoutState) (count : Fin k → Std.Usize)
    (sourceMatches : Fin k → Bool)
    (hact : ∀ s, (before s).data.active = layoutActive (state s))
    (hstate : ∀ s i, state s = .Valid i → i.val < (count s).val)
    (hs : ∀ s i, state s = .Valid i → sourceMatches s = decide (i.val = (T.locals s).planSource))
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (T.run calls before r).1 = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ act, ArrayControlKernel.active_layout (state s) (count s) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ T.check s (before s) = .error .poisoned) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                  (.Err e) = some (T.check s (before s))) ∧
              (g = .Ok () → (T.locals s).registered = true ∧
                ∀ a : CommonCall, a.Valid →
                  a.common = normalizeCommonWorkspace (T.common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some (T.check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some (T.check s (before s))) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some (T.check s (before s))) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some (T.check s (before s))))))))) ∧
          ∀ (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  (finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (T.check r (before r))).map (fun _ => ()) =
                    (T.run calls before r).1) := by
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    setting_agreed_in_place_final T sem calls before r hmode hinPlace state count sourceMatches
      hact hstate hs header headerPaired hhLen hhEq hhPairLen
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => by rw [run_fst_eq_map_agreed, hmis hne]; rfl, fun heq => ?_⟩
  obtain ⟨hloc, htail⟩ := hmatch heq
  refine ⟨fun s => ?_, fun tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair => ?_⟩
  · obtain ⟨act, hactEq, haerr, haok⟩ := hloc s
    refine ⟨act, hactEq, fun e he => ⟨(haerr e he).1, (haerr e he).2.1⟩, fun i hi => ?_⟩
    obtain ⟨g, hg, hgerr, hgok⟩ := haok i hi
    refine ⟨g, hg, fun e he => (hgerr e he).1, fun hok => ⟨(hgok hok).1, fun a hv hcom => ?_⟩⟩
    obtain ⟨hit, hhit, htrue, hfalse⟩ := (hgok hok).2.2 a hv hcom
    refine ⟨hit, hhit, fun ht => by obtain ⟨w, hw, hm, _⟩ := htrue ht; exact ⟨w, hw, hm⟩,
      fun hf => ?_⟩
    obtain ⟨r1, hr1, herr1, hno, hall⟩ := hfalse hf
    refine ⟨r1, hr1, fun e he => (herr1 e he).1, fun r' hr' ha => (hno r' hr' ha).1,
      fun r' hr' ha sc sd rc rd hrc => ?_⟩
    obtain ⟨r2, hr2, herr2, hok2⟩ := hall r' hr' ha sc sd rc rd hrc
    refine ⟨r2, hr2, fun e2 he2 => (herr2 e2 he2).1, fun hok2' => ?_⟩
    obtain ⟨r3, hr3, herr3, hok3⟩ := hok2 hok2'
    exact ⟨r3, hr3, fun e3 he3 => (herr3 e3 he3).1, fun hok3' => (hok3 hok3').1⟩
  · obtain ⟨cs, ts, hcs, hts, hrest⟩ :=
      htail tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
        htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    refine ⟨cs, ts, hcs, hts, fun cr tws twr tr hcr htwsL htws0 htwsI htwr htrL htrI => ?_⟩
    obtain ⟨cok, tok, o, hcok, htok, hout, hfin⟩ :=
      hrest cr tws twr tr hcr htwsL htws0 htwsI htwr htrL htrI
    exact ⟨cok, tok, o, hcok, htok, hout, by rw [hfin, run_fst_eq_map_agreed]⟩

/-- **`TransposeExecution.Setting.run` (`cache`, `AllToAllvTransposePlan::execute_views`).**
Refines `(T.run calls before r).2.cache` across header mismatch (untouched), layout-gate failure
(untouched), staged `prepare_common` (`cache_hit` / `ensure_workspace` / `exchange_requirements` /
`fill_exchange_counts` / `check_peer_regions`), proves `CacheOk` preservation, and proves that
every accepted call (including `T.extra = 0`) caches `some (T.extra, srcLen, dstLen)`. -/
theorem setting_run_views_cache_final (T : Setting N M k) (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = false)
    (sourceMatches destinationMatches : Fin k → Bool)
    (sourceExtra destinationExtra : Fin k → Slice Std.Usize)
    (hs : ∀ s, sourceMatches s = decide ((T.locals s).views.1 = (T.locals s).planSource))
    (hd : ∀ s, destinationMatches s = decide ((T.locals s).views.2 = (T.locals s).planDestination))
    (hse : ∀ s, vals (sourceExtra s) = (T.locals s).extras.1)
    (hde : ∀ s, vals (destinationExtra s) = (T.locals s).extras.2)
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    (T.CacheOk r (before r).cache → T.CacheOk r (T.run calls before r).2.cache) ∧
    ((T.run calls before r).1 = .ok () →
      (T.run calls before r).2.cache =
        some (T.extra, (T.source.layout (T.coords r)).localLen * T.extra,
          (T.destination.layout (T.coords r)).localLen * T.extra)) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (T.run calls before r).2.cache = (before r).cache) ∧
        (headersEqual (fun s => (calls s).header) →
          ∃ g, views_gate (sourceMatches r) (destinationMatches r)
              (sourceExtra r) (destinationExtra r) = ok g ∧
            (∀ e, g = .Err e → (T.run calls before r).2.cache = (before r).cache) ∧
            (g = .Ok () →
              ∀ a : CommonCall, a.Valid →
                a.common = normalizeCommonWorkspace (T.common r (before r)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e → a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      (T.run calls before r).2.cache = none) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 → (T.run calls before r).2.cache = none) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 → (T.run calls before r).2.cache = none) ∧
                            (r3 = .Ok () →
                              some (keyModel a.key) = (T.run calls before r).2.cache)))))) := by
  refine ⟨fun hok => by rw [run_cache_eq_cached]; exact T.cached_ok calls before r hok,
    fun hok => ?_, ?_⟩
  · rw [run_cache_eq_cached]
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag] at hok; cases hok
    | ok v => exact setting_cached_of_agreed_ok T calls before r hmode hag
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      setting_agreed_views_final T sem calls before r hmode hinPlace sourceMatches destinationMatches
        sourceExtra destinationExtra hs hd hse hde header headerPaired hhLen hhEq hhPairLen
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, -, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ?_, fun heq => ?_⟩
    · rw [run_cache_eq_cached]; unfold Setting.cached; simp [hne]
    · obtain ⟨g, hg, hgerr, hgok⟩ := (hmatch heq).1 r
      refine ⟨g, hg, fun e he => ?_, fun hok a hv hcom => ?_⟩
      · rw [run_cache_eq_cached]; unfold Setting.cached
        simp [heq, (hgerr e he).2]
      · have hrunC : (T.run calls before r).2.cache = cacheAfter (T.common r (before r)) := by
          rw [run_cache_eq_cached]; unfold Setting.cached; simp [heq, (hgok hok).1]
        rw [hrunC]
        obtain ⟨hit, hhit, htrue, hfalse⟩ := (hgok hok).2 a hv hcom
        refine ⟨hit, hhit, fun ht => by obtain ⟨w, hw, _, hc⟩ := htrue ht; exact ⟨w, hw, hc⟩,
          fun hf => ?_⟩
        obtain ⟨r1, hr1, herr1, hno, hall⟩ := hfalse hf
        refine ⟨r1, hr1, fun e he => (herr1 e he).2, fun r' hr' ha => (hno r' hr' ha).2,
          fun r' hr' ha sc sd rc rd hrc => ?_⟩
        obtain ⟨r2, hr2, herr2, hok2⟩ := hall r' hr' ha sc sd rc rd hrc
        refine ⟨r2, hr2, fun e2 he2 => (herr2 e2 he2).2, fun hok2' => ?_⟩
        obtain ⟨r3, hr3, herr3, hok3⟩ := hok2 hok2'
        exact ⟨r3, hr3, fun e3 he3 => (herr3 e3 he3).2, fun hok3' => (hok3 hok3').2⟩

/-- **`TransposeExecution.Setting.run` (`cache`, `AllToAllvTransposePlan::execute_in_place`).**
Refines `(T.run calls before r).2.cache` across header mismatch, `active_layout` / `in_place_gate`,
and staged `prepare_common`, proves `CacheOk` preservation, and proves that every accepted call
(including `T.extra = 0`) caches `some (T.extra, srcLen, dstLen)`. -/
theorem setting_run_in_place_cache_final (T : Setting N M k) (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = true)
    (state : Fin k → ArrayControlKernel.LayoutState) (count : Fin k → Std.Usize)
    (sourceMatches : Fin k → Bool)
    (hact : ∀ s, (before s).data.active = layoutActive (state s))
    (hstate : ∀ s i, state s = .Valid i → i.val < (count s).val)
    (hs : ∀ s i, state s = .Valid i → sourceMatches s = decide (i.val = (T.locals s).planSource))
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    (T.CacheOk r (before r).cache → T.CacheOk r (T.run calls before r).2.cache) ∧
    ((T.run calls before r).1 = .ok () →
      (T.run calls before r).2.cache =
        some (T.extra, (T.source.layout (T.coords r)).localLen * T.extra,
          (T.destination.layout (T.coords r)).localLen * T.extra)) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (T.run calls before r).2.cache = (before r).cache) ∧
        (headersEqual (fun s => (calls s).header) →
          ∃ act, ArrayControlKernel.active_layout (state r) (count r) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ (T.run calls before r).2.cache = (before r).cache) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches r) (T.locals r).registered = ok g ∧
              (∀ e, g = .Err e → (T.run calls before r).2.cache = (before r).cache) ∧
              (g = .Ok () → (T.locals r).registered = true ∧
                ∀ a : CommonCall, a.Valid →
                  a.common = normalizeCommonWorkspace (T.common r (before r)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e → a.cached.map keyModel = (T.run calls before r).2.cache) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        (T.run calls before r).2.cache = none) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 → (T.run calls before r).2.cache = none) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 → (T.run calls before r).2.cache = none) ∧
                              (r3 = .Ok () →
                                some (keyModel a.key) = (T.run calls before r).2.cache))))))) := by
  refine ⟨fun hok => by rw [run_cache_eq_cached]; exact T.cached_ok calls before r hok,
    fun hok => ?_, ?_⟩
  · rw [run_cache_eq_cached]
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag] at hok; cases hok
    | ok v => exact setting_cached_of_agreed_ok T calls before r hmode hag
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      setting_agreed_in_place_final T sem calls before r hmode hinPlace state count sourceMatches
        hact hstate hs header headerPaired hhLen hhEq hhPairLen
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, -, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ?_, fun heq => ?_⟩
    · rw [run_cache_eq_cached]; unfold Setting.cached; simp [hne]
    · obtain ⟨act, hactEq, haerr, haok⟩ := (hmatch heq).1 r
      refine ⟨act, hactEq, fun e he => ⟨(haerr e he).1, ?_⟩, fun i hi => ?_⟩
      · rw [run_cache_eq_cached]; unfold Setting.cached; simp [heq, (haerr e he).2.2]
      · obtain ⟨g, hg, hgerr, hgok⟩ := haok i hi
        refine ⟨g, hg, fun e he => ?_, fun hok => ⟨(hgok hok).1, fun a hv hcom => ?_⟩⟩
        · rw [run_cache_eq_cached]; unfold Setting.cached; simp [heq, (hgerr e he).2]
        · have hrunC : (T.run calls before r).2.cache = cacheAfter (T.common r (before r)) := by
            rw [run_cache_eq_cached]; unfold Setting.cached; simp [heq, (hgok hok).2.1]
          rw [hrunC]
          obtain ⟨hit, hhit, htrue, hfalse⟩ := (hgok hok).2.2 a hv hcom
          refine ⟨hit, hhit, fun ht => by obtain ⟨w, hw, _, hc⟩ := htrue ht; exact ⟨w, hw, hc⟩,
            fun hf => ?_⟩
          obtain ⟨r1, hr1, herr1, hno, hall⟩ := hfalse hf
          refine ⟨r1, hr1, fun e he => (herr1 e he).2, fun r' hr' ha => (hno r' hr' ha).2,
            fun r' hr' ha sc sd rc rd hrc => ?_⟩
          obtain ⟨r2, hr2, herr2, hok2⟩ := hall r' hr' ha sc sd rc rd hrc
          refine ⟨r2, hr2, fun e2 he2 => (herr2 e2 he2).2, fun hok2' => ?_⟩
          obtain ⟨r3, hr3, herr3, hok3⟩ := hok2 hok2'
          exact ⟨r3, hr3, fun e3 he3 => (herr3 e3 he3).2, fun hok3' => (hok3 hok3').2⟩

end SettingRunResultCache

/-! ## Concrete payload helpers for `Setting.run` (`state`) and `Setting.program` (`trace`) -/

section PayloadBridge

variable {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}

private lemma recv_coord_transport {n M : ℕ} {α : Type} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {c₁ c₂ : Fin M → ℕ} (hc : c₁ = c₂) (hc₁ : c₁ t < PS.parts t) (hc₂ : c₂ t < PS.parts t)
    (i₁ : Fin (recvLen PS PD t c₁ extra)) (i₂ : Fin (recvLen PS PD t c₂ extra))
    (hi : i₁.val = i₂.val) :
    ((PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c₁)).symm i₁).1.val =
      ((PeerSlot.peerEquiv (PS.parts t) extra (recvSize PS PD t c₂)).symm i₂).1.val ∧
    (wireRecvEquiv PS PD t w c₁ extra i₁).val = (wireRecvEquiv PS PD t w c₂ extra i₂).val ∧
    exchangedBuffer PS PD t c₁ hc₁ extra src i₁ = exchangedBuffer PS PD t c₂ hc₂ extra src i₂ := by
  subst hc
  have : i₁ = i₂ := Fin.ext hi
  subst this
  exact ⟨rfl, rfl, rfl⟩

private lemma send_coord_transport {n M : ℕ} {α : Type} (PS PD : Pencil (n + 1) M) (t : Fin M)
    (w : Equiv.Perm (Fin (n + 1))) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {c₁ c₂ : Fin M → ℕ} (hc : c₁ = c₂)
    (i₁ : Fin (sendLen PS PD t c₁ extra)) (i₂ : Fin (sendLen PS PD t c₂ extra))
    (hi : i₁.val = i₂.val) :
    (wireSendEquiv PS PD t w c₁ extra i₁).val = (wireSendEquiv PS PD t w c₂ extra i₂).val ∧
    sendBuffer PS PD t c₁ extra src i₁ = sendBuffer PS PD t c₂ extra src i₂ := by
  subst hc
  have : i₁ = i₂ := Fin.ext hi
  subst this
  exact ⟨rfl, rfl⟩

/-- Composes concrete `fill_exchange_counts` + pairwise `MpiSemantics.alltoallv` on the axis
subcommunicator to prove that rank `r`'s post-exchange receive buffer matches
`(T.exchange before r (T.pack before r (before r).data)).receive` on non-self active slots,
preserves `(before r).data.receive` on the skipped self-receive segment, and preserves
`(before r).data.receive` on tail slots `≥ recvLen`. -/
private theorem setting_alltoallv_recv_bridge (T : Setting (n + 1) M k)
    [NeZero (T.source.parts T.axis)] (semSub : MpiSemantics (T.source.parts T.axis))
    (before : Fin k → RankState α) (r : Fin k)
    (w : Equiv.Perm (Fin (n + 1)))
    (extra_count : Std.Usize) (hex : extra_count.val = T.extra)
    (segs : Fin (T.source.parts T.axis) → Slice PeerSegment)
    (keys : Fin (T.source.parts T.axis) → ExchangeKey)
    (extent cmax : Std.Usize)
    (sreq rreq selfIndex : Fin (T.source.parts T.axis) → Std.Usize)
    (sc sd rc rd sc' sd' rc' rd' : Fin (T.source.parts T.axis) → Slice Std.I32)
    (hsegsLen : ∀ s, (segs s).length = T.source.parts T.axis)
    (hscLen : ∀ s, (sc s).length = (segs s).length)
    (hrcLen : ∀ s, (rc s).length = (segs s).length)
    (hsdLen : ∀ s, (sd s).length = (segs s).length)
    (hrdLen : ∀ s, (rd s).length = (segs s).length)
    (hself : ∀ s, (selfIndex s).val < (segs s).length)
    (hcmax : cmax.val ≤ 2147483647)
    (hnodup : ∀ s, ((segs s).val.map (·.rank.val)).Nodup)
    (hkeyExtra : ∀ s, (keys s).extra_count = extra_count)
    (hsegGeo : ∀ s (j : Fin (T.source.parts T.axis)),
      let ps := (segs s).val[j.val]'(by rw [← Slice.length, hsegsLen s]; exact j.isLt)
      ps.rank.val = j.val ∧
      ps.send_len.val = sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
      ps.receive_len.val = recvSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
      ps.send_displacement.val = sendDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
      ps.receive_displacement.val = recvDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val)
    (hselfRank : ∀ s,
      ((segs s).val[(selfIndex s).val]'(by rw [← Slice.length]; exact hself s)).rank.val = s.val)
    (hfill : ∀ s, fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
        (selfIndex s) (sc s) (sd s) (rc s) (rd s) =
      ok (.Ok (), sc' s, sd' s, rc' s, rd' s))
    (sendBuf recvBefore : Fin (T.source.parts T.axis) → List α)
    (hsendLen : ∀ s, sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (sendBuf s).length)
    (hsendVal : ∀ s (i : Fin (sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra)),
      ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s))).symm i).1 ≠ s →
      (sendBuf s)[(wireSendEquiv T.source T.destination T.axis w (subCoord T.source T.axis (T.coords r) s) T.extra i).val]? =
        some (sendBuffer T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra (T.sources before) i))
    (hrecvLen : ∀ s, recvLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (recvBefore s).length)
    (hrecvBind : ∀ i < (recvBefore ⟨T.coords r T.axis, T.onGrid r⟩).length,
      (recvBefore ⟨T.coords r T.axis, T.onGrid r⟩)[i]? = some ((before r).data.receive i)) :
    let rSub : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
    let recvAfter := semSub.alltoallv sendBuf
      (fun s p => ((sc' s).val[p.val]!).val.toNat)
      (fun s p => ((sd' s).val[p.val]!).val.toNat)
      (fun s p => ((rc' s).val[p.val]!).val.toNat)
      (fun s p => ((rd' s).val[p.val]!).val.toNat)
      recvBefore
    (recvAfter rSub).length = (recvBefore rSub).length ∧
    (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
      ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val ≠ T.coords r T.axis →
      (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        some ((T.exchange before r (T.pack before r (before r).data)).receive i.val)) ∧
    (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
      ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
      (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
        some ((before r).data.receive (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)) ∧
    (∀ idx, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
      idx < (recvBefore rSub).length →
      (recvAfter rSub)[idx]? = some ((before r).data.receive idx)) := by
  intro rSub recvAfter
  have hcoordSub : subCoord T.source T.axis (T.coords r) rSub = T.coords r := by
    unfold subCoord rSub; simp [Function.update_eq_self]
  have hscEq : (fun s p => ((sc' s).val[p.val]!).val.toNat) =
      a2aSendCounts T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    obtain ⟨_, _, _, _, hall⟩ := fill_exchange_counts_alltoallv_values (segs s) (keys s) extent cmax
      (sreq s) (rreq s) (selfIndex s) (sc s) (sd s) (rc s) (rd s) (hscLen s) (hrcLen s)
      (hsdLen s) (hrdLen s) (hself s) hcmax (hnodup s) (sc' s) (sd' s) (rc' s) (rd' s) (hfill s)
    obtain ⟨_, hscP, _, _, _⟩ := hall p.val (by rw [hsegsLen s]; exact p.isLt)
    have hg := hsegGeo s p
    have hsr := hselfRank s
    rw [hg.1, hsr, hg.2.1, hkeyExtra s, hex] at hscP
    unfold a2aSendCounts
    by_cases hps : p = s
    · subst hps; simp only [ite_true] at hscP ⊢; rw [hscP]; rfl
    · have hne : p.val ≠ s.val := fun h => hps (Fin.ext h)
      simp only [hps, hne, ite_false] at hscP ⊢; rw [hscP]; exact Int.toNat_natCast _
  have hsdEq : (fun s p => ((sd' s).val[p.val]!).val.toNat) =
      a2aSendDisps T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    obtain ⟨_, _, _, _, hall⟩ := fill_exchange_counts_alltoallv_values (segs s) (keys s) extent cmax
      (sreq s) (rreq s) (selfIndex s) (sc s) (sd s) (rc s) (rd s) (hscLen s) (hrcLen s)
      (hsdLen s) (hrdLen s) (hself s) hcmax (hnodup s) (sc' s) (sd' s) (rc' s) (rd' s) (hfill s)
    obtain ⟨_, _, _, hsdP, _⟩ := hall p.val (by rw [hsegsLen s]; exact p.isLt)
    have hg := hsegGeo s p
    rw [hg.1, hg.2.2.2.1, hkeyExtra s, hex] at hsdP
    unfold a2aSendDisps; rw [hsdP]; exact Int.toNat_natCast _
  have hrcEq : (fun s p => ((rc' s).val[p.val]!).val.toNat) =
      a2aRecvCounts T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    obtain ⟨_, _, _, _, hall⟩ := fill_exchange_counts_alltoallv_values (segs s) (keys s) extent cmax
      (sreq s) (rreq s) (selfIndex s) (sc s) (sd s) (rc s) (rd s) (hscLen s) (hrcLen s)
      (hsdLen s) (hrdLen s) (hself s) hcmax (hnodup s) (sc' s) (sd' s) (rc' s) (rd' s) (hfill s)
    obtain ⟨_, _, hrcP, _, _⟩ := hall p.val (by rw [hsegsLen s]; exact p.isLt)
    have hg := hsegGeo s p
    have hsr := hselfRank s
    rw [hg.1, hsr, hg.2.2.1, hkeyExtra s, hex] at hrcP
    unfold a2aRecvCounts
    by_cases hps : p = s
    · subst hps; simp only [ite_true] at hrcP ⊢; rw [hrcP]; rfl
    · have hne : p.val ≠ s.val := fun h => hps (Fin.ext h)
      simp only [hps, hne, ite_false] at hrcP ⊢; rw [hrcP]; exact Int.toNat_natCast _
  have hrdEq : (fun s p => ((rd' s).val[p.val]!).val.toNat) =
      a2aRecvDisps T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    obtain ⟨_, _, _, _, hall⟩ := fill_exchange_counts_alltoallv_values (segs s) (keys s) extent cmax
      (sreq s) (rreq s) (selfIndex s) (sc s) (sd s) (rc s) (rd s) (hscLen s) (hrcLen s)
      (hsdLen s) (hrdLen s) (hself s) hcmax (hnodup s) (sc' s) (sd' s) (rc' s) (rd' s) (hfill s)
    obtain ⟨_, _, _, _, hrdP⟩ := hall p.val (by rw [hsegsLen s]; exact p.isLt)
    have hg := hsegGeo s p
    rw [hg.1, hg.2.2.2.2, hkeyExtra s, hex] at hrdP
    unfold a2aRecvDisps; rw [hrdP]; exact Int.toNat_natCast _
  have hrecvEq : recvAfter = semSub.alltoallv sendBuf
      (a2aSendCounts T.source T.destination T.axis (T.coords r) T.extra)
      (a2aSendDisps T.source T.destination T.axis (T.coords r) T.extra)
      (a2aRecvCounts T.source T.destination T.axis (T.coords r) T.extra)
      (a2aRecvDisps T.source T.destination T.axis (T.coords r) T.extra)
      recvBefore := by
    simp only [recvAfter, hscEq, hsdEq, hrcEq, hrdEq]
  have hbridge := alltoallv_exchange_wire_bridge T.source T.destination T.axis semSub w
    (T.coords r) T.extra (T.sources before) sendBuf recvBefore hsendLen hsendVal hrecvLen rSub
  rw [hrecvEq]
  obtain ⟨hlenA, hpeerA, hselfA, htailA⟩ := hbridge
  refine ⟨hlenA, fun i hne => ?_, fun i hselfEq => ?_, fun idx hge hlt => ?_⟩
  · have hi' : i.val < recvLen T.source T.destination T.axis
        (subCoord T.source T.axis (T.coords r) rSub) T.extra := by rw [hcoordSub]; exact i.isLt
    obtain ⟨hcongr, hwr, hexchEq⟩ := recv_coord_transport T.source T.destination T.axis w T.extra
      (T.sources before) hcoordSub (by simp [subCoord]) (T.onGrid r) ⟨i.val, hi'⟩ i rfl
    have hne' : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis
          (subCoord T.source T.axis (T.coords r) rSub))).symm ⟨i.val, hi'⟩).1 ≠ rSub := by
      intro heq
      apply hne
      exact hcongr.symm.trans (congrArg Fin.val heq)
    have hp := hpeerA ⟨i.val, hi'⟩ hne'
    rw [← hwr, hp, hexchEq, T.exchange_receive_peer before r _ i.val i.isLt hne]
  · have hi' : i.val < recvLen T.source T.destination T.axis
        (subCoord T.source T.axis (T.coords r) rSub) T.extra := by rw [hcoordSub]; exact i.isLt
    obtain ⟨hcongr, hwr, -⟩ := recv_coord_transport T.source T.destination T.axis w T.extra
      (T.sources before) hcoordSub (by simp [subCoord]) (T.onGrid r) ⟨i.val, hi'⟩ i rfl
    have hself' : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
        (recvSize T.source T.destination T.axis
          (subCoord T.source T.axis (T.coords r) rSub))).symm ⟨i.val, hi'⟩).1 = rSub :=
      Fin.ext (hcongr.trans hselfEq)
    have hs := hselfA ⟨i.val, hi'⟩ hself'
    have hltW : (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val <
        (recvBefore rSub).length :=
      Nat.lt_of_lt_of_le (Fin.isLt _) (by simpa [hcoordSub] using hrecvLen rSub)
    rw [← hwr, hs, hwr, hrecvBind _ hltW]
  · have ht := htailA idx (by simpa [hcoordSub] using hge) hlt
    rw [ht, hrecvBind idx hlt]

end PayloadBridge

/-! ## `TransposeExecution.Setting.run` (`state` observation) -/

section SettingRunState

variable {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}

/-- **`TransposeExecution.Setting.run` (`state`, `AllToAllvTransposePlan::execute_views`).**
Full end-to-end state refinement of `AllToAllvTransposePlan::execute_views`:
- On rejection: `PreflightPreservesStateOnError` holds — `(T.run calls before r).2.data = (before r).data`
  (no caller buffers, active layout, or workspace data are written; no payload communication occurs).
- On acceptance: binds `sendBefore`/`recvBefore` to `(before r).data.{send,receive}`, composes
  `pack_source` (`skip_self = true`, preserving self send segment and send tail),
  `fill_exchange_counts` + pairwise `MpiSemantics.alltoallv` (preserving skipped self-receive
  segment and receive tail), and `unpack_views` (`copy_self_region_regions` +
  `transfer_region_regions`, both `Serial`/multi-batch `Region::blocks` and single-batch parallel
  `Exec::copy` slab-split), proving `(T.run calls before r).2.data` matches the concrete final
  buffers and satisfies `InPlaceSuccessPreservesTail` with `Expected`. -/
theorem setting_run_views_state_final (T : Setting (n + 1) M k) (sem : MpiSemantics k)
    [NeZero (T.source.parts T.axis)] (semSub : MpiSemantics (T.source.parts T.axis))
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = false)
    (sourceMatches destinationMatches : Fin k → Bool)
    (sourceExtra destinationExtra : Fin k → Slice Std.Usize)
    (hs : ∀ s, sourceMatches s = decide ((T.locals s).views.1 = (T.locals s).planSource))
    (hd : ∀ s, destinationMatches s = decide ((T.locals s).views.2 = (T.locals s).planDestination))
    (hse : ∀ s, vals (sourceExtra s) = (T.locals s).extras.1)
    (hde : ∀ s, vals (destinationExtra s) = (T.locals s).extras.2)
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    PreflightPreservesStateOnError (T.agreed calls before) (fun s => (before s).data)
      (fun s => (T.run calls before s).2.data) ∧
    (∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (T.run calls before r).1 = .error .collectiveDescriptorMismatch ∧
          (T.run calls before r).2.data = (before r).data) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ g, views_gate (sourceMatches s) (destinationMatches s)
              (sourceExtra s) (destinationExtra s) = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                (.Err e) = some (T.check s (before s))) ∧
            (g = .Ok () →
              ∀ a : CommonCall, a.Valid →
                a.common = normalizeCommonWorkspace (T.common s (before s)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                      some (T.check s (before s))) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err e) = some (T.check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err .PreparationFailed) = some (T.check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e2) = some (T.check s (before s))) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e3) = some (T.check s (before s))) ∧
                            (r3 = .Ok () →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Ok r') = some (T.check s (before s)))))))) ∧
          ∀ (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  (finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (T.check r (before r))).map (fun _ => ()) =
                    (T.run calls before r).1)) ∧
    ((T.run calls before r).1 = .ok () →
      ∀ (w : Equiv.Perm (Fin (n + 1)))
        (extra_count src_local_len dst_local_len : Std.Usize)
        (self_ranges : Slice AxisRange) (selfCoord : Std.Usize)
        (segs : Fin (T.source.parts T.axis) → Slice PeerSegment)
        (keys : Fin (T.source.parts T.axis) → ExchangeKey)
        (extent cmax : Std.Usize)
        (sreq rreq selfIndex : Fin (T.source.parts T.axis) → Std.Usize)
        (sc sd rc rd sc' sd' rc' rd' : Fin (T.source.parts T.axis) → Slice Std.I32),
        extra_count.val = T.extra →
        src_local_len.val = (T.source.layout (T.coords r)).localLen →
        dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
        starts self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).lo →
        ends self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).hi →
        (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size ≤ Usize.max →
        ∀ (hsegsLen : ∀ s, (segs s).length = T.source.parts T.axis),
        (∀ s, (sc s).length = (segs s).length) →
        (∀ s, (rc s).length = (segs s).length) →
        (∀ s, (sd s).length = (segs s).length) →
        (∀ s, (rd s).length = (segs s).length) →
        ∀ (hself : ∀ s, (selfIndex s).val < (segs s).length),
        cmax.val ≤ 2147483647 →
        (∀ s, ((segs s).val.map (·.rank.val)).Nodup) →
        (∀ s, (keys s).extra_count = extra_count) →
        (∀ s (j : Fin (T.source.parts T.axis)),
          let ps := (segs s).val[j.val]'(by rw [← Slice.length, hsegsLen s]; exact j.isLt)
          ps.rank.val = j.val ∧
          ps.send_len.val = sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
          ps.receive_len.val = recvSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
          ps.send_displacement.val = sendDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
          ps.receive_displacement.val = recvDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val) →
        (∀ (j : Fin (T.source.parts T.axis)),
          (((segs ⟨T.coords r T.axis, T.onGrid r⟩).val[j.val]'(by
            rw [← Slice.length, hsegsLen _]; exact j.isLt)).coordinate =
            selfCoord ↔ j.val = T.coords r T.axis)) →
        (∀ s, ((segs s).val[(selfIndex s).val]'(by rw [← Slice.length]; exact hself s)).rank.val = s.val) →
        (∀ s, fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
            (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s)) →
        (T.source.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
        (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
        sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
        recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
        let rSub : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
        let peersR : Fin (T.source.parts T.axis) → PeerSegment := fun j =>
          (segs rSub).val[j.val]'(by rw [← Slice.length, hsegsLen rSub]; exact j.isLt)
        (0 < T.extra →
          ∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧
            spU.val = (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size) ∧
        (∀ p : Fin (T.source.parts T.axis),
          if T.extra = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) p.val = 0 ∨
              p.val = T.coords r T.axis then
            peer_transfer_slice (peersR p) true (some selfCoord) none extra_count = ok (.Ok none)
          else
            ∃ sl, peer_transfer_slice (peersR p) true (some selfCoord) none extra_count = ok (.Ok (some sl)) ∧
              sl.spatial_len.val = sendSize T.source T.destination T.axis (T.coords r) p.val ∧
              sl.segment_start.val = sendDisp T.source T.destination T.axis (T.coords r) p.val * T.extra) ∧
        (∀ j : Fin (T.source.parts T.axis),
          if T.extra = 0 ∨ recvSize T.source T.destination T.axis (T.coords r) j.val = 0 ∨
              j.val = T.coords r T.axis then
            peer_transfer_slice (peersR j) false (some selfCoord) none extra_count = ok (.Ok none)
          else
            ∃ sl, peer_transfer_slice (peersR j) false (some selfCoord) none extra_count = ok (.Ok (some sl)) ∧
              sl.use_send_source = false ∧
              sl.spatial_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
              sl.segment_start.val = recvDisp T.source T.destination T.axis (T.coords r) j.val * T.extra) ∧
        (∀ (sendBeforeR : List α) (sendBuf : Fin (T.source.parts T.axis) → List α)
           (recvBefore : Fin (T.source.parts T.axis) → List α)
           (srcBuf dstBefore dstAfterSelf : List α)
           (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
          let recvAfter := semSub.alltoallv sendBuf
            (fun s p => ((sc' s).val[p.val]!).val.toNat)
            (fun s p => ((sd' s).val[p.val]!).val.toNat)
            (fun s p => ((rc' s).val[p.val]!).val.toNat)
            (fun s p => ((rd' s).val[p.val]!).val.toNat)
            recvBefore
          (sendBuf rSub).length = sendBeforeR.length →
          (∀ i < sendBeforeR.length, sendBeforeR[i]? = some ((before r).data.send i)) →
          (∀ s, sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (sendBuf s).length) →
          (∀ s (i : Fin (sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra)),
            ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
              (sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s))).symm i).1 ≠ s →
            (sendBuf s)[(wireSendEquiv T.source T.destination T.axis w (subCoord T.source T.axis (T.coords r) s) T.extra i).val]? =
              some (sendBuffer T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra (T.sources before) i)) →
          (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
            ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
              (sendSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
            (sendBuf rSub)[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
              sendBeforeR[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]?) →
          (∀ idx, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
            (sendBuf rSub)[idx]? = sendBeforeR[idx]?) →
          (∀ s, recvLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (recvBefore s).length) →
          (∀ i < (recvBefore rSub).length, (recvBefore rSub)[i]? = some ((before r).data.receive i)) →
          dstBuf 0 = dstAfterSelf →
          (T.source.layout (T.coords r)).localLen * T.extra ≤ srcBuf.length →
          (∀ i < (T.source.layout (T.coords r)).localLen * T.extra, srcBuf[i]? = some ((before r).data.source i)) →
          (T.destination.layout (T.coords r)).localLen * T.extra ≤ dstBefore.length →
          (∀ i < dstBefore.length, dstBefore[i]? = some ((before r).data.storage i)) →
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
                          (∀ s < src_s.length, src_s.val[s]? = srcBuf[b.src_start.val + s]?) →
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
                      (∀ s < src_s.length, src_s.val[s]? = srcBuf[s]?) →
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
            (peer_transfer_slice (peersR j) false (some selfCoord) none extra_count = ok (.Ok none) →
              dstBuf j.succ = dstBuf j.castSucc) ∧
            (∀ sl, peer_transfer_slice (peersR j) false (some selfCoord) none extra_count = ok (.Ok (some sl)) →
              ∃ peerInp : UnpackPeerInputs n,
                peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                    (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                  ∃ chunks : List (ℕ × ℕ),
                    CoversSlabs T.extra chunks ∧
                    ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                      ∀ (src_batch dst_batch : Std.Usize),
                        src_batch.val = ch.1 + i → dst_batch.val = i →
                        ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch
                            0#usize dst_local_len = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice α),
                          src_s.length = sl.spatial_len.val →
                          dst_s.length = (T.destination.layout (T.coords r)).localLen →
                          (∀ s < src_s.length, src_s.val[s]? = (recvAfter rSub)[b.src_start.val + s]?) →
                          (∀ y < dst_s.length, dst_s.val[y]? =
                            (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]?) →
                          ∀ c1 c2 dst',
                            copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                              peerInp.rs peerInp.stride peerInp.sc false peerInp.start peerInp.rs
                              peerInp.stride peerInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                            ∀ y < (T.destination.layout (T.coords r)).localLen,
                              (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]? =
                                dst'.val[y]?)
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
                      (∀ s < src_s.length, src_s.val[s]? = (recvAfter rSub)[b.src_start.val + s]?) →
                      (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                      ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                        first.val = s.1 → count.val = s.2 →
                        base.val = split.dst_start.val + s.1 * split.slab.val →
                        part.length = s.2 * split.slab.val →
                        (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                        ∀ ssum sext dsum dext c1 c2 part',
                          slab_walk peerInp.extent pstride 0#usize peerInp.outer_len peerInp.run_len
                            1#usize pmax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                          slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                            peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                            ok (.Ok dsum, dext) →
                          copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                            pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                            peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                          ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
          let after := (T.run calls before r).2.data
          (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
            ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
              (sendSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
            (sendBuf rSub)[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
              some ((before r).data.send (wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)) ∧
          (∀ idx, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
            idx < sendBeforeR.length →
            (sendBuf rSub)[idx]? = some ((before r).data.send idx)) ∧
          (recvAfter rSub).length = (recvBefore rSub).length ∧
          (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
            ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
              (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
            (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
              some ((before r).data.receive (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)) ∧
          (∀ idx, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
            idx < (recvBefore rSub).length →
            (recvAfter rSub)[idx]? = some ((before r).data.receive idx)) ∧
          (∀ slot < dstBefore.length,
            (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = some (after.storage slot)) ∧
          (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
            (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = dstBefore[slot]?) ∧
          after.source = (before r).data.source ∧
          after.active = (before r).data.active ∧
          (∀ expected, Expected T.source T.destination T.extra (T.sources before) (T.coords r) expected →
            InPlaceSuccessPreservesTail ((T.destination.layout (T.coords r)).localLen * T.extra)
              dstBefore.length (before r).data.storage after.storage expected))) := by
  refine ⟨T.run_preserves_on_error calls before, ?_, ?_⟩
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      setting_run_views_result_final T sem calls before r hmode hinPlace sourceMatches
        destinationMatches sourceExtra destinationExtra hs hd hse hde header headerPaired
        hhLen hhEq hhPairLen
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ⟨hmis hne, ?_⟩, hmatch⟩
    have hag : T.agreed calls before r = .error .collectiveDescriptorMismatch := by
      unfold Setting.agreed agreement
      rw [hmode]; exact ite_eq_left hne
    rw [T.run_error calls before r hag]
  · intro hok w extra_count src_local_len dst_local_len self_ranges selfCoord
      segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd'
      hex hsrcLoc hdstLoc hstarts hends hszFit hsegsLen hscLen hrcLen hsdLen hrdLen hself hcmax
      hnodup hkeyExtra hsegGeo hselfCoord hselfRank hfill hsrcFit hdstFit hsendFit hrecvFit
    intro rSub peersR
    have hcoordSub : subCoord T.source T.axis (T.coords r) rSub = T.coords r := by
      unfold subCoord rSub; simp [Function.update_eq_self]
    have hpeersSend : ∀ p : Fin (T.source.parts T.axis),
        (peersR p).send_len.val = sendSize T.source T.destination T.axis (T.coords r) p.val ∧
        (peersR p).send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) p.val ∧
        ((peersR p).coordinate = selfCoord ↔ p.val = T.coords r T.axis) := fun p => by
      have hg := hsegGeo rSub p
      rw [hcoordSub] at hg
      exact ⟨hg.2.1, hg.2.2.2.1, hselfCoord p⟩
    have hpeersRecv : ∀ j : Fin (T.source.parts T.axis),
        (peersR j).receive_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
        (peersR j).receive_displacement.val = recvDisp T.source T.destination T.axis (T.coords r) j.val ∧
        ((peersR j).coordinate = selfCoord ↔ j.val = T.coords r T.axis) := fun j => by
      have hg := hsegGeo rSub j
      rw [hcoordSub] at hg
      exact ⟨hg.2.2.1, hg.2.2.2.2, hselfCoord j⟩
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag] at hok; cases hok
    | ok v =>
      have hrunEq := T.run_ok calls before r hag
      set dPacked := T.pack before r (before r).data
      set dExch := T.exchange before r dPacked
      have hpack := setting_pack_final (inst := inst) T r w before (before r).data selfCoord peersR
        extra_count src_local_len hex hsrcLoc hpeersSend hsendFit hsrcFit
      have hunpack := setting_unpack_views_final (inst := inst) T r dExch hinPlace w extra_count
        src_local_len dst_local_len self_ranges selfCoord peersR hex hstarts hends hszFit hsrcLoc
        hdstLoc hpeersRecv hsrcFit hdstFit hrecvFit
      refine ⟨hunpack.2.2.2.2.1, fun p => ?_, fun j => ?_, ?_⟩
      · have hp := hpack.1 p
        simp only [hinPlace, Bool.false_eq_true, ite_false, true_and] at hp
        split_ifs with hcond
        · rw [ite_eq_left hcond] at hp; exact hp
        · rw [ite_eq_right hcond] at hp
          obtain ⟨sl, hsl, h1, h2, -⟩ := hp
          exact ⟨sl, hsl, h1, h2⟩
      · have hj := hunpack.2.2.2.2.2.1 j
        split_ifs with hcond
        · rw [ite_eq_left hcond] at hj; exact hj
        · rw [ite_eq_right hcond] at hj
          obtain ⟨sl, hsl, h1, h2, h3, -⟩ := hj
          exact ⟨sl, hsl, h1, h2, h3⟩
      · intro sendBeforeR sendBuf recvBefore srcBuf dstBefore dstAfterSelf dstBuf recvAfter
          hsbLen hsbBind hsendLen hsendVal hsendSelf hsendTail hrecvLen hrecvBind h0 hsrcLen
          hsrcVal hdstLen hdstVal hbLen hselfZero hselfRun hpeerSteps after
        have hbridge := setting_alltoallv_recv_bridge T semSub before r w extra_count
          hex segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd' hsegsLen
          hscLen hrcLen hsdLen hrdLen hself hcmax hnodup hkeyExtra hsegGeo hselfRank hfill sendBuf
          recvBefore hsendLen hsendVal hrecvLen hrecvBind
        obtain ⟨hrecvAfterLen, hrecvPeer, hrecvSelf, hrecvTail⟩ := hbridge
        have hdExchSrc : dExch.source = (before r).data.source := rfl
        have hdExchStor : dExch.storage = (before r).data.storage := rfl
        obtain ⟨hfinalVals, hfinalTail⟩ := hunpack.2.2.2.2.2.2 srcBuf (recvAfter rSub) dstBefore
          dstAfterSelf dstBuf h0 hsrcLen (by simpa [hdExchSrc] using hsrcVal)
          (by rw [hrecvAfterLen]; simpa [hcoordSub] using hrecvLen rSub)
          hrecvPeer hdstLen (by simpa [hdExchStor] using hdstVal) hbLen hselfZero hselfRun hpeerSteps
        have hafterStor : after.storage = (T.unpack r dExch).storage := by
          simp [after, hrunEq, Setting.commit, dExch, dPacked]
        have hafterSrc : after.source = (before r).data.source := by
          simp [after, hrunEq, Setting.commit, Setting.unpack, Setting.exchange, Setting.pack, dExch, dPacked]
        have hafterAct : after.active = (before r).data.active := by
          simp [after, hrunEq, Setting.commit, Setting.unpack, Setting.exchange, Setting.pack, dExch, dPacked, hinPlace]
        refine ⟨fun i hselfI => ?_, fun idx hge hlt => ?_, hrecvAfterLen, hrecvSelf, hrecvTail,
          fun slot hslot => by rw [hafterStor]; exact hfinalVals slot hslot, hfinalTail,
          hafterSrc, hafterAct, fun expected hexp => ?_⟩
        · have hltW : (wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val <
              sendBeforeR.length := by
            rw [← hsbLen]; exact Nat.lt_of_lt_of_le (Fin.isLt _) (by simpa [hcoordSub] using hsendLen rSub)
          rw [hsendSelf i hselfI, hsbBind _ hltW]
        · rw [hsendTail idx hge, hsbBind idx hlt]
        · exact (T.run_values calls before r hok hexp dstBefore.length).1

/-- **`TransposeExecution.Setting.run` (`state`, `AllToAllvTransposePlan::execute_in_place`).**
Full end-to-end state refinement of `AllToAllvTransposePlan::execute_in_place`:
- On rejection: `PreflightPreservesStateOnError` holds — caller buffers, active layout, and
  workspace are completely preserved; no payload communication occurs.
- On acceptance: binds `sendBefore`/`recvBefore` to `(before r).data.{send,receive}`, composes
  `pack_source` (`skip_self = false`, packing self too while preserving send tail),
  `fill_exchange_counts` + pairwise `MpiSemantics.alltoallv` (preserving skipped self-receive
  segment and receive tail), `begin_write` (poisoning active layout), `unpack_in_place` (both
  `Serial`/multi-batch `Region::blocks` and single-batch parallel `Exec::copy` slab-split), and
  `commit_layout` (committing to `Valid dstIdx` even when `T.extra = 0`), proving
  `InPlaceSuccessPreservesTail` with `Expected`. -/
theorem setting_run_in_place_state_final (T : Setting (n + 1) M k) (sem : MpiSemantics k)
    [NeZero (T.source.parts T.axis)] (semSub : MpiSemantics (T.source.parts T.axis))
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = true)
    (state : Fin k → ArrayControlKernel.LayoutState) (count : Fin k → Std.Usize)
    (sourceMatches : Fin k → Bool)
    (hact : ∀ s, (before s).data.active = layoutActive (state s))
    (hstate : ∀ s i, state s = .Valid i → i.val < (count s).val)
    (hs : ∀ s i, state s = .Valid i → sourceMatches s = decide (i.val = (T.locals s).planSource))
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    PreflightPreservesStateOnError (T.agreed calls before) (fun s => (before s).data)
      (fun s => (T.run calls before s).2.data) ∧
    (∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (T.run calls before r).1 = .error .collectiveDescriptorMismatch ∧
          (T.run calls before r).2.data = (before r).data) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ act, ArrayControlKernel.active_layout (state s) (count s) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ T.check s (before s) = .error .poisoned) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                  (.Err e) = some (T.check s (before s))) ∧
              (g = .Ok () → (T.locals s).registered = true ∧
                ∀ a : CommonCall, a.Valid →
                  a.common = normalizeCommonWorkspace (T.common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some (T.check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some (T.check s (before s))) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some (T.check s (before s))) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some (T.check s (before s))))))))) ∧
          ∀ (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  (finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (T.check r (before r))).map (fun _ => ()) =
                    (T.run calls before r).1)) ∧
    ((T.run calls before r).1 = .ok () →
      ∀ (dstIndex : Std.Usize) (hdstIdx : dstIndex.val = (T.locals r).planDestination)
        (hdstReg : dstIndex.val < (count r).val)
        (w : Equiv.Perm (Fin (n + 1)))
        (extra_count src_local_len dst_local_len : Std.Usize) (selfCoord : Std.Usize)
        (segs : Fin (T.source.parts T.axis) → Slice PeerSegment)
        (keys : Fin (T.source.parts T.axis) → ExchangeKey)
        (extent cmax : Std.Usize)
        (sreq rreq selfIndex : Fin (T.source.parts T.axis) → Std.Usize)
        (sc sd rc rd sc' sd' rc' rd' : Fin (T.source.parts T.axis) → Slice Std.I32),
        extra_count.val = T.extra →
        src_local_len.val = (T.source.layout (T.coords r)).localLen →
        dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
        ∀ (hsegsLen : ∀ s, (segs s).length = T.source.parts T.axis),
        (∀ s, (sc s).length = (segs s).length) →
        (∀ s, (rc s).length = (segs s).length) →
        (∀ s, (sd s).length = (segs s).length) →
        (∀ s, (rd s).length = (segs s).length) →
        ∀ (hself : ∀ s, (selfIndex s).val < (segs s).length),
        cmax.val ≤ 2147483647 →
        (∀ s, ((segs s).val.map (·.rank.val)).Nodup) →
        (∀ s, (keys s).extra_count = extra_count) →
        (∀ s (j : Fin (T.source.parts T.axis)),
          let ps := (segs s).val[j.val]'(by rw [← Slice.length, hsegsLen s]; exact j.isLt)
          ps.rank.val = j.val ∧
          ps.send_len.val = sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
          ps.receive_len.val = recvSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
          ps.send_displacement.val = sendDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
          ps.receive_displacement.val = recvDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val) →
        (∀ (j : Fin (T.source.parts T.axis)),
          (((segs ⟨T.coords r T.axis, T.onGrid r⟩).val[j.val]'(by
            rw [← Slice.length, hsegsLen _]; exact j.isLt)).coordinate =
            selfCoord ↔ j.val = T.coords r T.axis)) →
        (∀ s, ((segs s).val[(selfIndex s).val]'(by rw [← Slice.length]; exact hself s)).rank.val = s.val) →
        (∀ s, fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
            (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s)) →
        (T.source.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
        (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
        sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
        recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
        let rSub : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
        let peersR : Fin (T.source.parts T.axis) → PeerSegment := fun j =>
          (segs rSub).val[j.val]'(by rw [← Slice.length, hsegsLen rSub]; exact j.isLt)
        (∃ poisoned, begin_write (state r) (count r) = ok (.Ok poisoned) ∧
          poisoned = .Poisoned ∧ layoutActive poisoned = none) ∧
        (∃ committed, commit_layout dstIndex (count r) = ok (.Ok committed) ∧
          committed = .Valid dstIndex ∧
          layoutActive committed = (T.run calls before r).2.data.active) ∧
        (∀ p : Fin (T.source.parts T.axis),
          if T.extra = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) p.val = 0 then
            peer_transfer_slice (peersR p) true none none extra_count = ok (.Ok none)
          else
            ∃ sl, peer_transfer_slice (peersR p) true none none extra_count = ok (.Ok (some sl)) ∧
              sl.spatial_len.val = sendSize T.source T.destination T.axis (T.coords r) p.val ∧
              sl.segment_start.val = sendDisp T.source T.destination T.axis (T.coords r) p.val * T.extra) ∧
        (∀ j : Fin (T.source.parts T.axis),
          if T.extra = 0 ∨ recvSize T.source T.destination T.axis (T.coords r) j.val = 0 then
            peer_transfer_slice (peersR j) false none (some selfCoord) extra_count = ok (.Ok none)
          else
            ∃ sl, peer_transfer_slice (peersR j) false none (some selfCoord) extra_count = ok (.Ok (some sl)) ∧
              sl.use_send_source = decide (j.val = T.coords r T.axis) ∧
              sl.spatial_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
              sl.segment_start.val = (if j.val = T.coords r T.axis then
                sendDisp T.source T.destination T.axis (T.coords r) j.val
              else recvDisp T.source T.destination T.axis (T.coords r) j.val) * T.extra) ∧
        (∀ (sendBeforeR : List α) (sendBuf : Fin (T.source.parts T.axis) → List α)
           (recvBefore : Fin (T.source.parts T.axis) → List α)
           (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
          let recvAfter := semSub.alltoallv sendBuf
            (fun s p => ((sc' s).val[p.val]!).val.toNat)
            (fun s p => ((sd' s).val[p.val]!).val.toNat)
            (fun s p => ((rc' s).val[p.val]!).val.toNat)
            (fun s p => ((rd' s).val[p.val]!).val.toNat)
            recvBefore
          (sendBuf rSub).length = sendBeforeR.length →
          (∀ i < sendBeforeR.length, sendBeforeR[i]? = some ((before r).data.send i)) →
          (∀ s, sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (sendBuf s).length) →
          (∀ s (i : Fin (sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra)),
            (sendBuf s)[(wireSendEquiv T.source T.destination T.axis w (subCoord T.source T.axis (T.coords r) s) T.extra i).val]? =
              some (sendBuffer T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra (T.sources before) i)) →
          (∀ idx, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
            (sendBuf rSub)[idx]? = sendBeforeR[idx]?) →
          (∀ s, recvLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (recvBefore s).length) →
          (∀ i < (recvBefore rSub).length, (recvBefore rSub)[i]? = some ((before r).data.receive i)) →
          (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf 0).length →
          (∀ i < (dstBuf 0).length, (dstBuf 0)[i]? = some ((before r).data.storage i)) →
          (∀ j : Fin (T.source.parts T.axis),
            (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
          (∀ j : Fin (T.source.parts T.axis),
            (peer_transfer_slice (peersR j) false none (some selfCoord) extra_count = ok (.Ok none) →
              dstBuf j.succ = dstBuf j.castSucc) ∧
            (∀ sl, peer_transfer_slice (peersR j) false none (some selfCoord) extra_count = ok (.Ok (some sl)) →
              let src_eff := if sl.use_send_source then sendBuf rSub else recvAfter rSub
              ∃ peerInp : UnpackPeerInputs n,
                peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                    (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                  ∃ chunks : List (ℕ × ℕ),
                    CoversSlabs T.extra chunks ∧
                    ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                      ∀ (src_batch dst_batch : Std.Usize),
                        src_batch.val = ch.1 + i → dst_batch.val = i →
                        ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch
                            0#usize dst_local_len = ok (.Ok b) →
                        ∀ (src_s dst_s : Slice α),
                          src_s.length = sl.spatial_len.val →
                          dst_s.length = (T.destination.layout (T.coords r)).localLen →
                          (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                          (∀ y < dst_s.length, dst_s.val[y]? =
                            (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]?) →
                          ∀ c1 c2 dst',
                            copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                              peerInp.rs peerInp.stride peerInp.sc false peerInp.start peerInp.rs
                              peerInp.stride peerInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                            ∀ y < (T.destination.layout (T.coords r)).localLen,
                              (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]? =
                                dst'.val[y]?)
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
                          slab_walk peerInp.extent pstride 0#usize peerInp.outer_len peerInp.run_len
                            1#usize pmax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                          slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                            peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                            ok (.Ok dsum, dext) →
                          copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                            pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                            peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                          ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
          let after := (T.run calls before r).2.data
          (∀ idx, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
            idx < sendBeforeR.length →
            (sendBuf rSub)[idx]? = some ((before r).data.send idx)) ∧
          (recvAfter rSub).length = (recvBefore rSub).length ∧
          (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
            ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
              (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
            (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
              some ((before r).data.receive (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)) ∧
          (∀ idx, recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
            idx < (recvBefore rSub).length →
            (recvAfter rSub)[idx]? = some ((before r).data.receive idx)) ∧
          (∀ slot < (dstBuf 0).length,
            (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = some (after.storage slot)) ∧
          (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
            (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = (dstBuf 0)[slot]?) ∧
          after.source = (before r).data.source ∧
          after.active = some (T.locals r).planDestination ∧
          (∀ expected, Expected T.source T.destination T.extra (T.sources before) (T.coords r) expected →
            InPlaceSuccessPreservesTail ((T.destination.layout (T.coords r)).localLen * T.extra)
              (dstBuf 0).length (before r).data.storage after.storage expected))) := by
  refine ⟨T.run_preserves_on_error calls before, ?_, ?_⟩
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      setting_run_in_place_result_final T sem calls before r hmode hinPlace state count
        sourceMatches hact hstate hs header headerPaired hhLen hhEq hhPairLen
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ⟨hmis hne, ?_⟩, hmatch⟩
    have hag : T.agreed calls before r = .error .collectiveDescriptorMismatch := by
      unfold Setting.agreed agreement
      rw [hmode]; exact ite_eq_left hne
    rw [T.run_error calls before r hag]
  · intro hok dstIndex hdstIdx hdstReg w extra_count src_local_len dst_local_len
      selfCoord segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd'
      hex hsrcLoc hdstLoc hsegsLen hscLen hrcLen hsdLen hrdLen hself hcmax hnodup hkeyExtra
      hsegGeo hselfCoord hselfRank hfill hsrcFit hdstFit hsendFit hrecvFit
    intro rSub peersR
    have hcoordSub : subCoord T.source T.axis (T.coords r) rSub = T.coords r := by
      unfold subCoord rSub; simp [Function.update_eq_self]
    have hpeersSend : ∀ p : Fin (T.source.parts T.axis),
        (peersR p).send_len.val = sendSize T.source T.destination T.axis (T.coords r) p.val ∧
        (peersR p).send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) p.val ∧
        ((peersR p).coordinate = selfCoord ↔ p.val = T.coords r T.axis) := fun p => by
      have hg := hsegGeo rSub p
      rw [hcoordSub] at hg
      exact ⟨hg.2.1, hg.2.2.2.1, hselfCoord p⟩
    have hpeersBoth : ∀ j : Fin (T.source.parts T.axis),
        (peersR j).send_len.val = sendSize T.source T.destination T.axis (T.coords r) j.val ∧
        (peersR j).send_displacement.val = sendDisp T.source T.destination T.axis (T.coords r) j.val ∧
        (peersR j).receive_len.val = recvSize T.source T.destination T.axis (T.coords r) j.val ∧
        (peersR j).receive_displacement.val = recvDisp T.source T.destination T.axis (T.coords r) j.val ∧
        ((peersR j).coordinate = selfCoord ↔ j.val = T.coords r T.axis) := fun j => by
      have hg := hsegGeo rSub j
      rw [hcoordSub] at hg
      exact ⟨hg.2.1, hg.2.2.2.1, hg.2.2.1, hg.2.2.2.2, hselfCoord j⟩
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag] at hok; cases hok
    | ok v =>
      have hrunEq := T.run_ok calls before r hag
      have hstValid : ∃ idx, state r = .Valid idx := by
        unfold Setting.agreed agreement at hag
        rw [hmode] at hag
        unfold allToAllPreflight at hag
        by_cases hh : headersEqual (fun s => (calls s).header)
        · simp only [hh, not_true_eq_false, ite_false] at hag
          cases hf : fusedBits (fun s => (calls s).words) (fun s (_ : Fin 1) => !(T.check s (before s)).isOk) r with
          | none => simp [hf] at hag
          | some bits =>
            simp only [hf] at hag
            by_cases hb : bits 0 = 0
            · simp [hb] at hag
              unfold Setting.check at hag
              simp only [hinPlace, ite_true, hact r] at hag
              cases hs' : state r with
              | Poisoned => simp [hs', layoutActive, prepareInPlace] at hag
              | Valid idx => exact ⟨idx, rfl⟩
            · simp [hb] at hag
              cases hc : T.check r (before r) <;> simp [hc] at hag
        · rw [ite_eq_left hh] at hag; cases hag
      obtain ⟨srcIdx, hstValid⟩ := hstValid
      set dPacked := T.pack before r (before r).data
      set dExch := T.exchange before r dPacked
      have hpack := setting_pack_final (inst := inst) T r w before (before r).data selfCoord peersR
        extra_count src_local_len hex hsrcLoc hpeersSend hsendFit hsrcFit
      obtain ⟨bw, hbw, -, hbwOk⟩ :=
        setting_unpack_in_place_final (inst := inst) T r dExch hinPlace (state r) (count r) (hstate r)
      have hbwVal : bw = .Ok .Poisoned := by
        have h1 := begin_write_eq (state r) (count r)
        rw [hbw] at h1
        have h2 := Result.ok_injective h1
        rw [hstValid] at h2
        simp [hstate r srcIdx hstValid] at h2
        exact h2
      obtain ⟨-, -, -, -, -, hunpack⟩ := hbwOk .Poisoned hbwVal
      obtain ⟨hptsInPlace, hloopInPlace⟩ :=
        hunpack w extra_count dst_local_len selfCoord peersR hex hdstLoc hpeersBoth hdstFit hsendFit hrecvFit
      obtain ⟨committed, hcommEq, hcommAct⟩ :=
        settingCommit_final T r (T.unpack r dExch) dstIndex (count r) hinPlace hdstIdx hdstReg
      have hcommVal : committed = .Valid dstIndex := by
        have h1 := commit_layout_eq dstIndex (count r)
        rw [hcommEq] at h1
        have h2 := Result.ok_injective h1
        simp [hdstReg] at h2
        exact h2
      refine ⟨⟨.Poisoned, by rwa [← hbwVal], rfl, rfl⟩,
        ⟨committed, hcommEq, hcommVal, by rw [hcommAct]; simp [hrunEq, dExch, dPacked]⟩,
        fun p => ?_, hptsInPlace, ?_⟩
      · have hp := hpack.1 p
        simp only [hinPlace, ite_true, Bool.true_eq_false, false_and, or_false] at hp
        split_ifs with hcond
        · rw [ite_eq_left hcond] at hp; exact hp
        · rw [ite_eq_right hcond] at hp
          obtain ⟨sl, hsl, h1, h2, -⟩ := hp
          exact ⟨sl, hsl, h1, h2⟩
      · intro sendBeforeR sendBuf recvBefore dstBuf recvAfter
          hsbLen hsbBind hsendLen hsendVal hsendTail hrecvLen hrecvBind hdstLen hdstVal hbLen
          hpeerSteps after
        have hbridge := setting_alltoallv_recv_bridge T semSub before r w extra_count
          hex segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd' hsegsLen
          hscLen hrcLen hsdLen hrdLen hself hcmax hnodup hkeyExtra hsegGeo hselfRank hfill sendBuf
          recvBefore hsendLen (fun s i _ => hsendVal s i) hrecvLen hrecvBind
        obtain ⟨hrecvAfterLen, hrecvPeer, hrecvSelf, hrecvTail⟩ := hbridge
        have hdExchSend : ∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
            (sendBuf rSub)[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
              some (dExch.send i.val) := fun i => by
          have hi' : i.val < sendLen T.source T.destination T.axis
              (subCoord T.source T.axis (T.coords r) rSub) T.extra := by rw [hcoordSub]; exact i.isLt
          have hv := hsendVal rSub ⟨i.val, hi'⟩
          obtain ⟨hwr, hsbEq⟩ := send_coord_transport T.source T.destination T.axis w T.extra
            (T.sources before) hcoordSub ⟨i.val, hi'⟩ i rfl
          have hpackEq : sendBuffer T.source T.destination T.axis (T.coords r) T.extra
                (T.sources before) i = dExch.send i.val := by
            change _ = (T.pack before r (before r).data).send i.val
            unfold Setting.pack
            simp [i.isLt, hinPlace]
          rw [← hwr, hv, hsbEq, hpackEq]
        have hdExchStor : dExch.storage = (before r).data.storage := rfl
        obtain ⟨hfinalVals, hfinalTail⟩ := hloopInPlace (sendBuf rSub) (recvAfter rSub) dstBuf
          (by simpa [hcoordSub] using hsendLen rSub) hdExchSend
          (by rw [hrecvAfterLen]; simpa [hcoordSub] using hrecvLen rSub) hrecvPeer
          (by simpa [hdExchStor] using hdstVal) hbLen hpeerSteps
        have hafterStor : after.storage = (T.unpack r dExch).storage := by
          simp [after, hrunEq, Setting.commit, dExch, dPacked]
        have hafterSrc : after.source = (before r).data.source := by
          simp [after, hrunEq, Setting.commit, Setting.unpack, Setting.exchange, Setting.pack, dExch, dPacked]
        have hafterAct : after.active = some (T.locals r).planDestination := by
          simp [after, hrunEq, Setting.commit, hinPlace]
        refine ⟨fun idx hge hlt => by rw [hsendTail idx hge, hsbBind idx hlt],
          hrecvAfterLen, hrecvSelf, hrecvTail,
          fun slot hslot => by rw [hafterStor]; exact hfinalVals slot hslot, hfinalTail,
          hafterSrc, hafterAct, fun expected hexp => ?_⟩
        exact (T.run_values calls before r hok hexp (dstBuf 0).length).1

end SettingRunState

/-! ## `TransposeExecution.Setting.program` (`trace` observation) -/

section SettingProgram

variable {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}

/-- **`TransposeExecution.Setting.program` (`trace`, `AllToAllvTransposePlan::execute_views`).**
Refines `(T.program calls before r).run (before r)` together with its exact ordered
`AlltoallvEvent` trace across all three execution branches:
1. Header mismatch → `headerMismatchTrace` (`[.headerMax 10]`, no local preflight, no payload,
   buffers and cache untouched).
2. Agreed header & preflight rejection → `preflightAgreedTrace (calls r).words.length` (no payload
   events; `PreflightPreservesStateOnError` preserves all buffers and layout).
3. Agreed header & acceptance → `alltoallvViewsTrace` (`headerMax` → `descriptorChunkMax`×chunks
   → `localPreflight` → `fusedTailMax` → `pack true` → `alltoallv` → `unpackViews`), with concrete
   `sendAfter`/`recvAfter`/`dstFinal` buffers (including self-receive and tail frames) and
   `validated` cache updated. -/
theorem setting_program_views_final (T : Setting (n + 1) M k) (sem : MpiSemantics k)
    [NeZero (T.source.parts T.axis)] (semSub : MpiSemantics (T.source.parts T.axis))
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = false)
    (sourceMatches destinationMatches : Fin k → Bool)
    (sourceExtra destinationExtra : Fin k → Slice Std.Usize)
    (hs : ∀ s, sourceMatches s = decide ((T.locals s).views.1 = (T.locals s).planSource))
    (hd : ∀ s, destinationMatches s = decide ((T.locals s).views.2 = (T.locals s).planDestination))
    (hse : ∀ s, vals (sourceExtra s) = (T.locals s).extras.1)
    (hde : ∀ s, vals (destinationExtra s) = (T.locals s).extras.2)
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ tr : List AlltoallvEvent,
      (¬ headersEqual (fun s => (calls s).header) →
        tr = headerMismatchTrace ∧
        AlltoallvEvent.localPreflight ∉ tr ∧
        (∀ ev ∈ tr, ev.isPayload = false) ∧
        (T.program calls before r).run (before r) =
          (.error .collectiveDescriptorMismatch, before r)) ∧
      (headersEqual (fun s => (calls s).header) →
        ∀ e, (T.program calls before r).run (before r) =
            (.error e, ⟨(before r).data, T.cached calls before r⟩) →
          tr = preflightAgreedTrace (calls r).words.length ∧
          (∀ ev ∈ tr, ev.isPayload = false)) ∧
      ((T.program calls before r).run (before r) =
          (.ok (), ((T.program calls before r).run (before r)).2) →
        tr = alltoallvViewsTrace (calls r).words.length
          (sendLen T.source T.destination T.axis (T.coords r) T.extra)
          (T.source.parts T.axis)
          (recvLen T.source T.destination T.axis (T.coords r) T.extra)
          ((T.destination.layout (T.coords r)).localLen * T.extra) ∧
        ((T.program calls before r).run (before r)).2.cache =
          some (T.extra, (T.source.layout (T.coords r)).localLen * T.extra,
            (T.destination.layout (T.coords r)).localLen * T.extra)) ∧
      (∃ headerSent : Fin k → Slice Std.U64,
        (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
        ∀ headerReduced : Slice Std.U64,
          wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
          paired_max_agrees headerReduced 5#usize =
            ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
          (headersEqual (fun s => (calls s).header) →
            (∀ s, ∃ g, views_gate (sourceMatches s) (destinationMatches s)
                (sourceExtra s) (destinationExtra s) = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                  (.Err e) = some (T.check s (before s))) ∧
              (g = .Ok () →
                ∀ a : CommonCall, a.Valid →
                  a.common = normalizeCommonWorkspace (T.common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some (T.check s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some (T.check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some (T.check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some (T.check s (before s))) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some (T.check s (before s))) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some (T.check s (before s)))))))) ∧
            ∀ (tailPairs : Std.Usize)
              (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
              (tailPrefix : Fin k → Fin 1 → Std.U64)
              (tailValues tailPaired : Fin k → Slice Std.U64),
              tailPairs.val = descriptorTailLen (calls r).words.length →
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                (chunkValues c s).length = 64) →
              (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
                ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                (chunkPaired c s).length = 128) →
              (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
              (∀ s, (tailValues s).length = tailPairs.val) →
              (∀ s i, i < tailPairs.val →
                ((tailValues s).val[i]!).val =
                  (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
              (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
              ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                  expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
                (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
                ∀ (chunkReduced : ℕ → Slice Std.U64)
                  (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                  (∀ c < descriptorChunks (calls r).words.length,
                    wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                  (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                  (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                  (∀ s i, i < 2 * tailPairs.val →
                    (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                  wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                  tailReduced.length = 2 * tailPairs.val →
                  (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                  ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                    (∀ c < descriptorChunks (calls r).words.length,
                      paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                    paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                    preflight_outcome
                        (decide ((∀ c < descriptorChunks (calls r).words.length,
                          chunkOk c = true) ∧ tailOk = true))
                        (if (∀ c < descriptorChunks (calls r).words.length,
                          chunkOk c = true) ∧ tailOk = true
                          then tailWireReduced.val[0]! else 0#u64)
                        0#u64 true = ok o ∧
                    (finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                        (T.check r (before r))).map (fun _ => ()) =
                      ((T.program calls before r).run (before r)).1)) ∧
      (((T.program calls before r).run (before r)).1 = .ok () →
        ∀ (w : Equiv.Perm (Fin (n + 1)))
          (extra_count src_local_len dst_local_len : Std.Usize)
          (self_ranges : Slice AxisRange) (selfCoord : Std.Usize)
          (segs : Fin (T.source.parts T.axis) → Slice PeerSegment)
          (keys : Fin (T.source.parts T.axis) → ExchangeKey)
          (extent cmax : Std.Usize)
          (sreq rreq selfIndex : Fin (T.source.parts T.axis) → Std.Usize)
          (sc sd rc rd sc' sd' rc' rd' : Fin (T.source.parts T.axis) → Slice Std.I32),
          extra_count.val = T.extra →
          src_local_len.val = (T.source.layout (T.coords r)).localLen →
          dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
          starts self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).lo →
          ends self_ranges = List.ofFn (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).hi →
          (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size ≤ Usize.max →
          ∀ (hsegsLen : ∀ s, (segs s).length = T.source.parts T.axis),
          (∀ s, (sc s).length = (segs s).length) →
          (∀ s, (rc s).length = (segs s).length) →
          (∀ s, (sd s).length = (segs s).length) →
          (∀ s, (rd s).length = (segs s).length) →
          ∀ (hself : ∀ s, (selfIndex s).val < (segs s).length),
          cmax.val ≤ 2147483647 →
          (∀ s, ((segs s).val.map (·.rank.val)).Nodup) →
          (∀ s, (keys s).extra_count = extra_count) →
          (∀ s (j : Fin (T.source.parts T.axis)),
            let ps := (segs s).val[j.val]'(by rw [← Slice.length, hsegsLen s]; exact j.isLt)
            ps.rank.val = j.val ∧
            ps.send_len.val = sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
            ps.receive_len.val = recvSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
            ps.send_displacement.val = sendDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
            ps.receive_displacement.val = recvDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val) →
          (∀ (j : Fin (T.source.parts T.axis)),
            (((segs ⟨T.coords r T.axis, T.onGrid r⟩).val[j.val]'(by
              rw [← Slice.length, hsegsLen _]; exact j.isLt)).coordinate =
              selfCoord ↔ j.val = T.coords r T.axis)) →
          (∀ s, ((segs s).val[(selfIndex s).val]'(by rw [← Slice.length]; exact hself s)).rank.val = s.val) →
          (∀ s, fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
              (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s)) →
          (T.source.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
          (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
          sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
          recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
          let rSub : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
          let peersR : Fin (T.source.parts T.axis) → PeerSegment := fun j =>
            (segs rSub).val[j.val]'(by rw [← Slice.length, hsegsLen rSub]; exact j.isLt)
          (0 < T.extra →
            ∃ spU, region_spatial_len self_ranges = ok (.Ok spU) ∧
              spU.val = (sendRegion T.source T.destination T.axis (T.coords r) (T.coords r T.axis)).size) ∧
          (∀ p : Fin (T.source.parts T.axis),
            if T.extra = 0 ∨ sendSize T.source T.destination T.axis (T.coords r) p.val = 0 ∨
                p.val = T.coords r T.axis then
              peer_transfer_slice (peersR p) true (some selfCoord) none extra_count = ok (.Ok none)
            else
              ∃ sl, peer_transfer_slice (peersR p) true (some selfCoord) none extra_count = ok (.Ok (some sl)) ∧
                sl.spatial_len.val = sendSize T.source T.destination T.axis (T.coords r) p.val ∧
                sl.segment_start.val = sendDisp T.source T.destination T.axis (T.coords r) p.val * T.extra) ∧
          (∀ (sendBeforeR : List α) (sendBuf : Fin (T.source.parts T.axis) → List α)
             (recvBefore : Fin (T.source.parts T.axis) → List α)
             (srcBuf dstBefore dstAfterSelf : List α)
             (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
            let recvAfter := semSub.alltoallv sendBuf
              (fun s p => ((sc' s).val[p.val]!).val.toNat)
              (fun s p => ((sd' s).val[p.val]!).val.toNat)
              (fun s p => ((rc' s).val[p.val]!).val.toNat)
              (fun s p => ((rd' s).val[p.val]!).val.toNat)
              recvBefore
            (sendBuf rSub).length = sendBeforeR.length →
            (∀ i < sendBeforeR.length, sendBeforeR[i]? = some ((before r).data.send i)) →
            (∀ s, sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (sendBuf s).length) →
            (∀ s (i : Fin (sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra)),
              ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s))).symm i).1 ≠ s →
              (sendBuf s)[(wireSendEquiv T.source T.destination T.axis w (subCoord T.source T.axis (T.coords r) s) T.extra i).val]? =
                some (sendBuffer T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra (T.sources before) i)) →
            (∀ i : Fin (sendLen T.source T.destination T.axis (T.coords r) T.extra),
              ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (sendSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
              (sendBuf rSub)[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                sendBeforeR[(wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]?) →
            (∀ idx, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
              (sendBuf rSub)[idx]? = sendBeforeR[idx]?) →
            (∀ s, recvLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (recvBefore s).length) →
            (∀ i < (recvBefore rSub).length, (recvBefore rSub)[i]? = some ((before r).data.receive i)) →
            dstBuf 0 = dstAfterSelf →
            (T.source.layout (T.coords r)).localLen * T.extra ≤ srcBuf.length →
            (∀ i < (T.source.layout (T.coords r)).localLen * T.extra, srcBuf[i]? = some ((before r).data.source i)) →
            (T.destination.layout (T.coords r)).localLen * T.extra ≤ dstBefore.length →
            (∀ i < dstBefore.length, dstBefore[i]? = some ((before r).data.storage i)) →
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
                            (∀ s < src_s.length, src_s.val[s]? = srcBuf[b.src_start.val + s]?) →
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
                        (∀ s < src_s.length, src_s.val[s]? = srcBuf[s]?) →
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
              (peer_transfer_slice (peersR j) false (some selfCoord) none extra_count = ok (.Ok none) →
                dstBuf j.succ = dstBuf j.castSucc) ∧
              (∀ sl, peer_transfer_slice (peersR j) false (some selfCoord) none extra_count = ok (.Ok (some sl)) →
                ∃ peerInp : UnpackPeerInputs n,
                  peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                  (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ chunks : List (ℕ × ℕ),
                      CoversSlabs T.extra chunks ∧
                      ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                        ∀ (src_batch dst_batch : Std.Usize),
                          src_batch.val = ch.1 + i → dst_batch.val = i →
                          ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch
                              0#usize dst_local_len = ok (.Ok b) →
                          ∀ (src_s dst_s : Slice α),
                            src_s.length = sl.spatial_len.val →
                            dst_s.length = (T.destination.layout (T.coords r)).localLen →
                            (∀ s < src_s.length, src_s.val[s]? = (recvAfter rSub)[b.src_start.val + s]?) →
                            (∀ y < dst_s.length, dst_s.val[y]? =
                              (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]?) →
                            ∀ c1 c2 dst',
                              copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                                peerInp.rs peerInp.stride peerInp.sc false peerInp.start peerInp.rs
                                peerInp.stride peerInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                              ∀ y < (T.destination.layout (T.coords r)).localLen,
                                (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]? =
                                  dst'.val[y]?)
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
                        (∀ s < src_s.length, src_s.val[s]? = (recvAfter rSub)[b.src_start.val + s]?) →
                        (∀ y < dst_s.length, dst_s.val[y]? = (dstBuf j.castSucc)[y]?) →
                        ∀ s ∈ slabs, ∀ (first count base : Std.Usize) (part : Slice α),
                          first.val = s.1 → count.val = s.2 →
                          base.val = split.dst_start.val + s.1 * split.slab.val →
                          part.length = s.2 * split.slab.val →
                          (∀ y < part.length, part.val[y]? = dst_s.val[base.val + y]?) →
                          ∀ ssum sext dsum dext c1 c2 part',
                            slab_walk peerInp.extent pstride 0#usize peerInp.outer_len peerInp.run_len
                              1#usize pmax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                            slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                              peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                              ok (.Ok dsum, dext) →
                            copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                              pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                              peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
            (∀ slot < dstBefore.length,
              (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
                some (((T.program calls before r).run (before r)).2.data.storage slot)) ∧
            (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
              (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = dstBefore[slot]?) ∧
            (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
              ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
              (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                some ((before r).data.receive (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)))) := by
  let tr : List AlltoallvEvent :=
    if ¬ headersEqual (fun s => (calls s).header) then headerMismatchTrace
    else if (T.agreed calls before r).isOk then
      alltoallvViewsTrace (calls r).words.length
        (sendLen T.source T.destination T.axis (T.coords r) T.extra)
        (T.source.parts T.axis)
        (recvLen T.source T.destination T.axis (T.coords r) T.extra)
        ((T.destination.layout (T.coords r)).localLen * T.extra)
    else preflightAgreedTrace (calls r).words.length
  obtain ⟨-, hpre, hpay⟩ :=
    setting_run_views_state_final (inst := inst) T sem semSub calls before r hmode hinPlace
      sourceMatches destinationMatches sourceExtra destinationExtra hs hd hse hde
      header headerPaired hhLen hhEq hhPairLen
  refine ⟨tr, fun hne => ?_, fun heq e herr => ?_, fun hok => ?_, ?_, ?_⟩
  · have hag : T.agreed calls before r = .error .collectiveDescriptorMismatch := by
      unfold Setting.agreed agreement; rw [hmode]; exact ite_eq_left hne
    have hrun := T.run_error calls before r hag
    have hcache : T.cached calls before r = (before r).cache := by
      unfold Setting.cached; simp [hne]
    refine ⟨by simp [tr, hne], by simp [tr, hne, headerMismatchTrace_no_local],
      by simpa [tr, hne] using headerMismatchTrace_no_payload, ?_⟩
    change T.run calls before r = _
    rw [hrun, hcache]
  · have hnotOk : (T.agreed calls before r).isOk = false := by
      cases hag : T.agreed calls before r with
      | error _ => rfl
      | ok v =>
        have hok := T.run_ok calls before r hag
        change T.run calls before r = _ at herr
        rw [hok] at herr; cases herr
    exact ⟨by simp [tr, heq, hnotOk],
      by simpa [tr, heq, hnotOk] using preflightAgreedTrace_no_payload (calls r).words.length⟩
  · have hrun1 : (T.run calls before r).1 = .ok () := congrArg Prod.fst hok
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag] at hrun1; cases hrun1
    | ok v =>
      have heq : headersEqual (fun s => (calls s).header) := by
        by_contra hne
        have : T.agreed calls before r = .error .collectiveDescriptorMismatch := by
          unfold Setting.agreed agreement; rw [hmode]; exact ite_eq_left hne
        rw [this] at hag; cases hag
      refine ⟨by simp [tr, heq, hag, Except.isOk, Except.toBool], ?_⟩
      change (T.run calls before r).2.cache = _
      rw [run_cache_eq_cached]
      exact setting_cached_of_agreed_ok T calls before r hmode hag
  · obtain ⟨headerSent, hhOk, hhCont⟩ := hpre
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, -, hmatch⟩ := hhCont headerReduced hhRed
    exact ⟨hpag, hmatch⟩
  · intro hok w extra_count src_local_len dst_local_len self_ranges selfCoord
      segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd'
      hex hsrcLoc hdstLoc hstarts hends hszFit hsegsLen hscLen hrcLen hsdLen hrdLen hself hcmax
      hnodup hkeyExtra hsegGeo hselfCoord hselfRank hfill hsrcFit hdstFit hsendFit hrecvFit
    obtain ⟨hsp, hpk, -, hrest⟩ :=
      hpay hok w extra_count src_local_len dst_local_len self_ranges selfCoord
        segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd'
        hex hsrcLoc hdstLoc hstarts hends hszFit hsegsLen hscLen hrcLen hsdLen hrdLen hself hcmax
        hnodup hkeyExtra hsegGeo hselfCoord hselfRank hfill hsrcFit hdstFit hsendFit hrecvFit
    refine ⟨hsp, hpk, fun sendBeforeR sendBuf recvBefore srcBuf dstBefore dstAfterSelf dstBuf
        hsbLen hsbBind hsendLen hsendVal hsendSelf hsendTail hrecvLen hrecvBind h0 hsrcLen hsrcVal
        hdstLen hdstVal hbLen hselfZero hselfRun hpeerSteps => ?_⟩
    have hr := hrest sendBeforeR sendBuf recvBefore srcBuf dstBefore dstAfterSelf dstBuf
      hsbLen hsbBind hsendLen hsendVal hsendSelf hsendTail hrecvLen hrecvBind h0 hsrcLen hsrcVal
      hdstLen hdstVal hbLen hselfZero hselfRun hpeerSteps
    exact ⟨hr.2.2.2.2.2.1, hr.2.2.2.2.2.2.1, hr.2.2.2.1⟩

/-- **`TransposeExecution.Setting.program` (`trace`, `AllToAllvTransposePlan::execute_in_place`).**
Refines `(T.program calls before r).run (before r)` together with its exact ordered
`AlltoallvEvent` trace across all three branches, including `beginWrite` → `unpackInPlace` →
`commit` on acceptance and zero payload events on rejection. -/
theorem setting_program_in_place_final (T : Setting (n + 1) M k) (sem : MpiSemantics k)
    [NeZero (T.source.parts T.axis)] (semSub : MpiSemantics (T.source.parts T.axis))
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hinPlace : T.inPlace = true)
    (state : Fin k → ArrayControlKernel.LayoutState) (count : Fin k → Std.Usize)
    (sourceMatches : Fin k → Bool)
    (hact : ∀ s, (before s).data.active = layoutActive (state s))
    (hstate : ∀ s i, state s = .Valid i → i.val < (count s).val)
    (hs : ∀ s i, state s = .Valid i → sourceMatches s = decide (i.val = (T.locals s).planSource))
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ tr : List AlltoallvEvent,
      (¬ headersEqual (fun s => (calls s).header) →
        tr = headerMismatchTrace ∧
        AlltoallvEvent.localPreflight ∉ tr ∧
        (∀ ev ∈ tr, ev.isPayload = false) ∧
        (T.program calls before r).run (before r) =
          (.error .collectiveDescriptorMismatch, before r)) ∧
      (headersEqual (fun s => (calls s).header) →
        ∀ e, (T.program calls before r).run (before r) =
            (.error e, ⟨(before r).data, T.cached calls before r⟩) →
          tr = preflightAgreedTrace (calls r).words.length ∧
          (∀ ev ∈ tr, ev.isPayload = false)) ∧
      ((T.program calls before r).run (before r) =
          (.ok (), ((T.program calls before r).run (before r)).2) →
        tr = alltoallvInPlaceTrace (calls r).words.length
          (sendLen T.source T.destination T.axis (T.coords r) T.extra)
          (T.source.parts T.axis)
          (recvLen T.source T.destination T.axis (T.coords r) T.extra)
          ((T.destination.layout (T.coords r)).localLen * T.extra)
          (T.locals r).planDestination ∧
        ((T.program calls before r).run (before r)).2.cache =
          some (T.extra, (T.source.layout (T.coords r)).localLen * T.extra,
            (T.destination.layout (T.coords r)).localLen * T.extra)) ∧
      (∃ headerSent : Fin k → Slice Std.U64,
        (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
        ∀ headerReduced : Slice Std.U64,
          wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
          paired_max_agrees headerReduced 5#usize =
            ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
          (headersEqual (fun s => (calls s).header) →
            (∀ s, ∃ act, ArrayControlKernel.active_layout (state s) (count s) = ok act ∧
              (∀ e, act = .Err e → e = .Poisoned ∧ T.check s (before s) = .error .poisoned) ∧
              (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
                (∀ e, g = .Err e →
                  resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                    (.Err e) = some (T.check s (before s))) ∧
                (g = .Ok () → (T.locals s).registered = true ∧
                  ∀ a : CommonCall, a.Valid →
                    a.common = normalizeCommonWorkspace (T.common s (before s)) →
                    ∃ hit, cache_hit a.cached a.key = ok hit ∧
                      (hit = true → ∃ w,
                        ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                        resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                          some (T.check s (before s))) ∧
                      (hit = false →
                        ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                        (∀ e, r1 = .Err e →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e) = some (T.check s (before s))) ∧
                        (∀ r', r1 = .Ok r' → a.allocates = false →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err .PreparationFailed) = some (T.check s (before s))) ∧
                        (∀ r', r1 = .Ok r' → a.allocates = true →
                          ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                          ∃ r2,
                            fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                              a.selfIndex sc sd rc rd = ok r2 ∧
                            (∀ e2, r2.1 = .Err e2 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e2) = some (T.check s (before s))) ∧
                            (r2.1 = .Ok () →
                              ∃ r3,
                                check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                  a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                  a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                                (∀ e3, r3 = .Err e3 →
                                  resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                    (.Err e3) = some (T.check s (before s))) ∧
                                (r3 = .Ok () →
                                  resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                    (.Ok r') = some (T.check s (before s))))))))) ∧
            ∀ (tailPairs : Std.Usize)
              (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
              (tailPrefix : Fin k → Fin 1 → Std.U64)
              (tailValues tailPaired : Fin k → Slice Std.U64),
              tailPairs.val = descriptorTailLen (calls r).words.length →
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                (chunkValues c s).length = 64) →
              (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
                ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                (chunkPaired c s).length = 128) →
              (∀ s, (tailPrefix s 0).val = indicator (!(T.check s (before s)).isOk)) →
              (∀ s, (tailValues s).length = tailPairs.val) →
              (∀ s i, i < tailPairs.val →
                ((tailValues s).val[i]!).val =
                  (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
              (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
              ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                  expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
                (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
                ∀ (chunkReduced : ℕ → Slice Std.U64)
                  (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                  (∀ c < descriptorChunks (calls r).words.length,
                    wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                  (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                  (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                  (∀ s i, i < 2 * tailPairs.val →
                    (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                  wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                  tailReduced.length = 2 * tailPairs.val →
                  (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                  ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                    (∀ c < descriptorChunks (calls r).words.length,
                      paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                    paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                    preflight_outcome
                        (decide ((∀ c < descriptorChunks (calls r).words.length,
                          chunkOk c = true) ∧ tailOk = true))
                        (if (∀ c < descriptorChunks (calls r).words.length,
                          chunkOk c = true) ∧ tailOk = true
                          then tailWireReduced.val[0]! else 0#u64)
                        0#u64 true = ok o ∧
                    (finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                        (T.check r (before r))).map (fun _ => ()) =
                      ((T.program calls before r).run (before r)).1)) ∧
      (((T.program calls before r).run (before r)).1 = .ok () →
        ∀ (dstIndex : Std.Usize) (hdstIdx : dstIndex.val = (T.locals r).planDestination)
          (hdstReg : dstIndex.val < (count r).val)
          (w : Equiv.Perm (Fin (n + 1)))
          (extra_count src_local_len dst_local_len : Std.Usize) (selfCoord : Std.Usize)
          (segs : Fin (T.source.parts T.axis) → Slice PeerSegment)
          (keys : Fin (T.source.parts T.axis) → ExchangeKey)
          (extent cmax : Std.Usize)
          (sreq rreq selfIndex : Fin (T.source.parts T.axis) → Std.Usize)
          (sc sd rc rd sc' sd' rc' rd' : Fin (T.source.parts T.axis) → Slice Std.I32),
          extra_count.val = T.extra →
          src_local_len.val = (T.source.layout (T.coords r)).localLen →
          dst_local_len.val = (T.destination.layout (T.coords r)).localLen →
          ∀ (hsegsLen : ∀ s, (segs s).length = T.source.parts T.axis),
          (∀ s, (sc s).length = (segs s).length) →
          (∀ s, (rc s).length = (segs s).length) →
          (∀ s, (sd s).length = (segs s).length) →
          (∀ s, (rd s).length = (segs s).length) →
          ∀ (hself : ∀ s, (selfIndex s).val < (segs s).length),
          cmax.val ≤ 2147483647 →
          (∀ s, ((segs s).val.map (·.rank.val)).Nodup) →
          (∀ s, (keys s).extra_count = extra_count) →
          (∀ s (j : Fin (T.source.parts T.axis)),
            let ps := (segs s).val[j.val]'(by rw [← Slice.length, hsegsLen s]; exact j.isLt)
            ps.rank.val = j.val ∧
            ps.send_len.val = sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
            ps.receive_len.val = recvSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
            ps.send_displacement.val = sendDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val ∧
            ps.receive_displacement.val = recvDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) j.val) →
          (∀ (j : Fin (T.source.parts T.axis)),
            (((segs ⟨T.coords r T.axis, T.onGrid r⟩).val[j.val]'(by
              rw [← Slice.length, hsegsLen _]; exact j.isLt)).coordinate =
              selfCoord ↔ j.val = T.coords r T.axis)) →
          (∀ s, ((segs s).val[(selfIndex s).val]'(by rw [← Slice.length]; exact hself s)).rank.val = s.val) →
          (∀ s, fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
              (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s)) →
          (T.source.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
          (T.destination.layout (T.coords r)).localLen * T.extra ≤ Usize.max →
          sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
          recvLen T.source T.destination T.axis (T.coords r) T.extra ≤ Usize.max →
          let rSub : Fin (T.source.parts T.axis) := ⟨T.coords r T.axis, T.onGrid r⟩
          let peersR : Fin (T.source.parts T.axis) → PeerSegment := fun j =>
            (segs rSub).val[j.val]'(by rw [← Slice.length, hsegsLen rSub]; exact j.isLt)
          (∃ poisoned, begin_write (state r) (count r) = ok (.Ok poisoned) ∧
            poisoned = .Poisoned ∧ layoutActive poisoned = none) ∧
          (∃ committed, commit_layout dstIndex (count r) = ok (.Ok committed) ∧
            committed = .Valid dstIndex ∧
            layoutActive committed = ((T.program calls before r).run (before r)).2.data.active) ∧
          (∀ (sendBeforeR : List α) (sendBuf : Fin (T.source.parts T.axis) → List α)
             (recvBefore : Fin (T.source.parts T.axis) → List α)
             (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
            let recvAfter := semSub.alltoallv sendBuf
              (fun s p => ((sc' s).val[p.val]!).val.toNat)
              (fun s p => ((sd' s).val[p.val]!).val.toNat)
              (fun s p => ((rc' s).val[p.val]!).val.toNat)
              (fun s p => ((rd' s).val[p.val]!).val.toNat)
              recvBefore
            (sendBuf rSub).length = sendBeforeR.length →
            (∀ i < sendBeforeR.length, sendBeforeR[i]? = some ((before r).data.send i)) →
            (∀ s, sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (sendBuf s).length) →
            (∀ s (i : Fin (sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra)),
              (sendBuf s)[(wireSendEquiv T.source T.destination T.axis w (subCoord T.source T.axis (T.coords r) s) T.extra i).val]? =
                some (sendBuffer T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra (T.sources before) i)) →
            (∀ idx, sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ idx →
              (sendBuf rSub)[idx]? = sendBeforeR[idx]?) →
            (∀ s, recvLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (recvBefore s).length) →
            (∀ i < (recvBefore rSub).length, (recvBefore rSub)[i]? = some ((before r).data.receive i)) →
            (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf 0).length →
            (∀ i < (dstBuf 0).length, (dstBuf 0)[i]? = some ((before r).data.storage i)) →
            (∀ j : Fin (T.source.parts T.axis),
              (T.destination.layout (T.coords r)).localLen * T.extra ≤ (dstBuf j.castSucc).length) →
            (∀ j : Fin (T.source.parts T.axis),
              (peer_transfer_slice (peersR j) false none (some selfCoord) extra_count = ok (.Ok none) →
                dstBuf j.succ = dstBuf j.castSucc) ∧
              (∀ sl, peer_transfer_slice (peersR j) false none (some selfCoord) extra_count = ok (.Ok (some sl)) →
                let src_eff := if sl.use_send_source then sendBuf rSub else recvAfter rSub
                ∃ peerInp : UnpackPeerInputs n,
                  peerInp.Valid T.source T.destination T.axis w (T.coords r) j ∧
                  (((∀ x, (T.destination.layout (T.coords r)).localLen * T.extra ≤ x →
                      (dstBuf j.succ)[x]? = (dstBuf j.castSucc)[x]?) ∧
                    ∃ chunks : List (ℕ × ℕ),
                      CoversSlabs T.extra chunks ∧
                      ∀ ch ∈ chunks, ∀ (i : ℕ), i < ch.2 →
                        ∀ (src_batch dst_batch : Std.Usize),
                          src_batch.val = ch.1 + i → dst_batch.val = i →
                          ∀ b, batch_block_bounds src_batch sl.segment_start sl.spatial_len dst_batch
                              0#usize dst_local_len = ok (.Ok b) →
                          ∀ (src_s dst_s : Slice α),
                            src_s.length = sl.spatial_len.val →
                            dst_s.length = (T.destination.layout (T.coords r)).localLen →
                            (∀ s < src_s.length, src_s.val[s]? = src_eff[b.src_start.val + s]?) →
                            (∀ y < dst_s.length, dst_s.val[y]? =
                              (dstBuf j.castSucc)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]?) →
                            ∀ c1 c2 dst',
                              copy_region inst peerInp.extent peerInp.outer_len true peerInp.start
                                peerInp.rs peerInp.stride peerInp.sc false peerInp.start peerInp.rs
                                peerInp.stride peerInp.dc src_s dst_s = ok (.Ok (), c1, c2, dst') →
                              ∀ y < (T.destination.layout (T.coords r)).localLen,
                                (dstBuf j.succ)[ch.1 * (T.destination.layout (T.coords r)).localLen + b.dst_start.val + y]? =
                                  dst'.val[y]?)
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
                            slab_walk peerInp.extent pstride 0#usize peerInp.outer_len peerInp.run_len
                              1#usize pmax split.axis first count 0#usize = ok (.Ok ssum, sext) →
                            slab_walk peerInp.extent peerInp.stride peerInp.start peerInp.outer_len
                              peerInp.run_len peerInp.rs peerInp.max_off split.axis first count base =
                              ok (.Ok dsum, dext) →
                            copy_region inst sext ssum.outer_len false ssum.start ssum.run_stride
                              pstride peerInp.sc false dsum.start dsum.run_stride peerInp.stride
                              peerInp.dc src_s part = ok (.Ok (), c1, c2, part') →
                            ∀ y < part.length, (dstBuf j.succ)[base.val + y]? = part'.val[y]?)))) →
            (∀ slot < (dstBuf 0).length,
              (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? =
                some (((T.program calls before r).run (before r)).2.data.storage slot)) ∧
            (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
              (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = (dstBuf 0)[slot]?) ∧
            (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
              ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
              (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                some ((before r).data.receive (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)))) := by
  let tr : List AlltoallvEvent :=
    if ¬ headersEqual (fun s => (calls s).header) then headerMismatchTrace
    else if (T.agreed calls before r).isOk then
      alltoallvInPlaceTrace (calls r).words.length
        (sendLen T.source T.destination T.axis (T.coords r) T.extra)
        (T.source.parts T.axis)
        (recvLen T.source T.destination T.axis (T.coords r) T.extra)
        ((T.destination.layout (T.coords r)).localLen * T.extra)
        (T.locals r).planDestination
    else preflightAgreedTrace (calls r).words.length
  obtain ⟨-, hpre, hpay⟩ :=
    setting_run_in_place_state_final (inst := inst) T sem semSub calls before r hmode hinPlace
      state count sourceMatches hact hstate hs header headerPaired hhLen hhEq hhPairLen
  refine ⟨tr, fun hne => ?_, fun heq e herr => ?_, fun hok => ?_, ?_, ?_⟩
  · have hag : T.agreed calls before r = .error .collectiveDescriptorMismatch := by
      unfold Setting.agreed agreement; rw [hmode]; exact ite_eq_left hne
    have hrun := T.run_error calls before r hag
    have hcache : T.cached calls before r = (before r).cache := by
      unfold Setting.cached; simp [hne]
    refine ⟨by simp [tr, hne], by simp [tr, hne, headerMismatchTrace_no_local],
      by simpa [tr, hne] using headerMismatchTrace_no_payload, ?_⟩
    change T.run calls before r = _
    rw [hrun, hcache]
  · have hnotOk : (T.agreed calls before r).isOk = false := by
      cases hag : T.agreed calls before r with
      | error _ => rfl
      | ok v =>
        have hok := T.run_ok calls before r hag
        change T.run calls before r = _ at herr
        rw [hok] at herr; cases herr
    exact ⟨by simp [tr, heq, hnotOk],
      by simpa [tr, heq, hnotOk] using preflightAgreedTrace_no_payload (calls r).words.length⟩
  · have hrun1 : (T.run calls before r).1 = .ok () := congrArg Prod.fst hok
    cases hag : T.agreed calls before r with
    | error e => rw [T.run_error calls before r hag] at hrun1; cases hrun1
    | ok v =>
      have heq : headersEqual (fun s => (calls s).header) := by
        by_contra hne
        have : T.agreed calls before r = .error .collectiveDescriptorMismatch := by
          unfold Setting.agreed agreement; rw [hmode]; exact ite_eq_left hne
        rw [this] at hag; cases hag
      refine ⟨by simp [tr, heq, hag, Except.isOk, Except.toBool], ?_⟩
      change (T.run calls before r).2.cache = _
      rw [run_cache_eq_cached]
      exact setting_cached_of_agreed_ok T calls before r hmode hag
  · obtain ⟨headerSent, hhOk, hhCont⟩ := hpre
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, -, hmatch⟩ := hhCont headerReduced hhRed
    exact ⟨hpag, hmatch⟩
  · intro hok dstIndex hdstIdx hdstReg w extra_count src_local_len dst_local_len
      selfCoord segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd'
      hex hsrcLoc hdstLoc hsegsLen hscLen hrcLen hsdLen hrdLen hself hcmax hnodup hkeyExtra
      hsegGeo hselfCoord hselfRank hfill hsrcFit hdstFit hsendFit hrecvFit
    obtain ⟨hbw, hcm, -, -, hrest⟩ :=
      hpay hok dstIndex hdstIdx hdstReg w extra_count src_local_len dst_local_len
        selfCoord segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd'
        hex hsrcLoc hdstLoc hsegsLen hscLen hrcLen hsdLen hrdLen hself hcmax hnodup hkeyExtra
        hsegGeo hselfCoord hselfRank hfill hsrcFit hdstFit hsendFit hrecvFit
    refine ⟨hbw, hcm, fun sendBeforeR sendBuf recvBefore dstBuf
        hsbLen hsbBind hsendLen hsendVal hsendTail hrecvLen hrecvBind hdstLen hdstVal hbLen
        hpeerSteps => ?_⟩
    have hr := hrest sendBeforeR sendBuf recvBefore dstBuf
      hsbLen hsbBind hsendLen hsendVal hsendTail hrecvLen hrecvBind hdstLen hdstVal hbLen
      hpeerSteps
    exact ⟨hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.1⟩

end SettingProgram

end PencilSpec.Impl.Array.Transpose.AlltoallvExecution
