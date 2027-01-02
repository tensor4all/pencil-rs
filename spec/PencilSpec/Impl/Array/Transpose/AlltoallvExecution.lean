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
open PencilSpec.Impl.Array.Transpose.RegionBounds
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

/-- Geometry from the constructed peer table and the execution's actual local storage.
No predicate in this record calls a Rust checker. Empty intersections can lie outside
one local box, but are accepted before the box check. -/
structure RegionGeometry (lr box : Slice AxisRange) (shape perm : Slice Std.Usize)
    (localLen storage batch segment : Std.Usize) (L : Layout N) (region : Region N) : Prop where
  localStarts : starts lr = List.ofFn L.lo
  localEnds : ends lr = List.ofFn L.hi
  starts_eq : starts box = List.ofFn region.lo
  ends_eq : ends box = List.ofFn region.hi
  shape_eq : vals shape = List.ofFn L.memExt
  perm_eq : vals perm = permVals L.perm
  localLen_eq : localLen.val = L.localLen
  storage_eq : storage.val = localLen.val * batch.val
  size_eq : segment.val = region.size
  ordered : ∀ i, region.lo i ≤ region.hi i
  inside : (∀ i, region.lo i < region.hi i) → Preflight L region

private theorem regionGeometry_checks {N : ℕ} {L : Layout N} {region : Region N}
    (h : RegionGeometry lr box shape perm localLen storage batch segment L region) :
    region_spatial_len box = ok (.Ok segment) ∧
      validate_region_offsets lr shape perm localLen storage box batch = ok (.Ok ()) := by
  obtain ⟨res, hres, hproduct, _, hvalue⟩ :=
    region_spatial_len_refines_spec box region h.starts_eq h.ends_eq h.ordered
  have hsize : (List.ofFn region.ext).prod = region.size := by rw [Fin.prod_ofFn]; rfl
  have hfit : (List.ofFn region.ext).prod ≤ Usize.max := by
    rw [hsize, ← h.size_eq]; exact usize_val_le_max segment
  refine ⟨?_, ?_⟩
  · cases res with
    | Err err =>
      simp only [PencilSpec.Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec, ite_eq_left hfit] at hproduct
      split at hproduct <;> cases hproduct
    | Ok actual =>
      have heq : actual = segment := UScalar.eq_of_val_eq ((hvalue actual rfl).trans h.size_eq.symm)
      simpa [heq] using hres
  · have hb : box.length = N := by rw [← starts_length, h.starts_eq, List.length_ofFn]
    have hl : lr.length = box.length := by rw [← starts_length lr, h.localStarts, List.length_ofFn, hb]
    have hs : shape.length = box.length := by rw [← vals_length, h.shape_eq, List.length_ofFn, hb]
    have hp : perm.length = box.length := by rw [← vals_length, h.perm_eq, permVals, List.length_ofFn, hb]
    by_cases hz : batch.val = 0
    · have heq : batch = 0#usize := UScalar.eq_of_val_eq hz
      rw [heq]; exact validate_region_offsets_extra_zero _ _ _ _ _ _ hl hs hp
    by_cases he : ∃ i, region.lo i = region.hi i
    · apply validate_region_offsets_empty_region lr shape perm localLen storage box batch hl hs hp hz
      · intro i hi
        have hiN : i < N := hb ▸ hi
        rw [h.starts_eq, h.ends_eq, list_ofFn_get! _ _ hiN, list_ofFn_get! _ _ hiN]
        exact h.ordered _
      · obtain ⟨i, hi⟩ := he
        refine ⟨i.val, hb.symm ▸ i.isLt, ?_⟩
        rw [h.starts_eq, h.ends_eq, list_ofFn_get! _ _ i.isLt, list_ofFn_get! _ _ i.isLt, hi]
    · have hpre := h.inside fun i => lt_of_le_of_ne (h.ordered i) fun heq => he ⟨i, heq⟩
      have hloff := L.off_lt_localLen (fun a => region.hi a - 1) (fun a => by
        have h1 := hpre.lo_le a; have h2 := hpre.hi_le a; have h3 := hpre.nonempty a
        change L.lo a ≤ region.hi a - 1 ∧ region.hi a - 1 < L.hi a
        constructor <;> omega)
      apply validate_region_offsets_complete lr shape perm localLen storage box batch L region
        h.localStarts h.localEnds h.starts_eq h.ends_eq h.perm_eq h.shape_eq (by omega) hpre
      · rw [← h.localLen_eq]; exact usize_val_le_max localLen
      · rw [h.localLen_eq]
      · rw [h.storage_eq, h.localLen_eq]
        calc
          _ < (batch.val - 1) * L.localLen + L.localLen := Nat.add_lt_add_left hloff _
          _ = ((batch.val - 1) + 1) * L.localLen := by simp [Nat.add_mul]
          _ = _ := by rw [Nat.sub_add_cancel (by omega : 1 ≤ batch.val), Nat.mul_comm]

/-- Raw preflight inputs match the rank's plan and storage; bounds flags are derived below. -/
structure CommonMatches {N : ℕ} (a : CommonCall) (c : Common) : Prop where
  raw : { a.common with peers := peersOf a.segs (fun _ => true) } = normalizeCommonWorkspace c
  send : ∀ i (hi : i < a.segs.length), ∃ (L : Layout N) (region : Region N),
    RegionGeometry a.sourceRanges (sub a.send (i * a.sourceRanges.length) (i * a.sourceRanges.length + a.sourceRanges.length))
      a.sourceShape a.sourcePerm a.sourceLocalLen a.key.source_len a.key.extra_count a.segs.val[i].send_len L region
  recv : ∀ i (hi : i < a.segs.length), ∃ (L : Layout N) (region : Region N),
    RegionGeometry a.destinationRanges (sub a.recv (i * a.sourceRanges.length) (i * a.sourceRanges.length + a.sourceRanges.length))
      a.destinationShape a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count a.segs.val[i].receive_len L region

private theorem CommonMatches.peerOk {a : CommonCall} {c : Common} (h : CommonMatches (N := N) a c)
    (i : ℕ) (hi : i < a.segs.length) : a.regionOk i = true := by
  classical
  obtain ⟨sl, sr, hs⟩ := h.send i hi
  obtain ⟨dl, dr, hd⟩ := h.recv i hi
  have hsend := regionGeometry_checks hs
  have hrecv := regionGeometry_checks hd
  unfold CommonCall.regionOk regionsOkAt
  exact decide_eq_true ⟨hi, hsend.1, hrecv.1, hsend.2, hrecv.2⟩

private theorem CommonMatches.common_eq {a : CommonCall} {c : Common}
    (h : CommonMatches (N := N) a c) : a.common = normalizeCommonWorkspace c := by
  have hh : peersOf a.segs a.regionOk = peersOf a.segs (fun _ => true) := by
    unfold peersOf
    apply congrArg List.ofFn
    funext i
    rw [h.peerOk i (by simpa [Slice.length] using i.isLt)]
  exact (show a.common = { a.common with peers := peersOf a.segs (fun _ => true) } by
    simp only [CommonCall.common, hh]).trans h.raw

/-- The region scan accepts a constructed peer table whose regions fit the local layout
and batch storage. This is a fact about the scan's actual return value. -/
theorem check_peer_regions_of_geometry {N : ℕ} {a : CommonCall} {c : Common}
    (hv : a.Valid) (h : CommonMatches (N := N) a c) :
    check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
      a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
      a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok (.Ok ()) := by
  rw [check_peer_regions_spec a.segs a.send a.recv a.sourceRanges a.destinationRanges
    a.sourceShape a.sourcePerm a.destinationShape a.destinationPerm a.sourceLocalLen
    a.key.source_len a.destinationLocalLen a.key.destination_len a.key.extra_count
    hv.layouts hv.send hv.recv]
  exact congrArg ok (ite_eq_left h.peerOk)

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
  | alltoallv (fibre : List ℕ) (subRank sendLen recvLen : ℕ)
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
def alltoallvViewsTrace (descLen sendLen : ℕ) (fibre : List ℕ) (subRank recvLen dstLen : ℕ) : List AlltoallvEvent :=
  preflightAgreedTrace descLen ++
    [.pack true sendLen, .alltoallv fibre subRank sendLen recvLen, .unpackViews recvLen dstLen]

/-- Trace of an accepted in-place `AllToAllvTransposePlan::execute_in_place` call. -/
def alltoallvInPlaceTrace (descLen sendLen : ℕ) (fibre : List ℕ) (subRank recvLen dstLen dstLayout : ℕ) :
    List AlltoallvEvent :=
  preflightAgreedTrace descLen ++
    [.pack false sendLen, .alltoallv fibre subRank sendLen recvLen,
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

/-- The batch and two local storage lengths of `prepare_common` belong to the current
rank's call. In the Rust entry the batch is the product of that call's extra shape. -/
def rankSetting (T : Setting N M k) (batch : Fin k → ℕ) (r : Fin k) : Setting N M k :=
  { T with extra := batch r }

@[simp] private lemma rankSetting_reaches (T : Setting N M k) (batch : Fin k → ℕ)
    (r : Fin k) (s : RankState α) : (rankSetting T batch r).reaches r s = T.reaches r s := rfl

def rankAgreed [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ) (calls : Fin k → ExecCall)
    (before : Fin k → RankState α) (r : Fin k) : Except TransposePreflightError (ℕ × ℕ) :=
  agreement T.mode calls (fun s => (rankSetting T batch s).check s (before s))
    (fun s => (T.locals s).reserved) r

def rankCached [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ) (calls : Fin k → ExecCall)
    (before : Fin k → RankState α) (r : Fin k) : Option (ℕ × ℕ × ℕ) :=
  (rankSetting T batch r).cached calls before r

private lemma rankAgreed_uniform [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (h : ∀ s, batch s = T.extra) : rankAgreed T batch calls before r = T.agreed calls before r := by
  unfold rankAgreed Setting.agreed
  congr 1
  funext s
  have hs : rankSetting T batch s = T := by cases T; cases h s; rfl
  rw [hs]

private lemma run_cache_eq_cached [NeZero k] (T : Setting N M k) (calls : Fin k → ExecCall)
    (before : Fin k → RankState α) (r : Fin k) :
    (T.run calls before r).2.cache = T.cached calls before r := by
  cases h : T.agreed calls before r with
  | error e => rw [T.run_error calls before r h]
  | ok v => rw [T.run_ok calls before r h]

private lemma rankCached_uniform [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (h : batch r = T.extra) : rankCached T batch calls before r = (T.run calls before r).2.cache := by
  rw [run_cache_eq_cached]
  unfold rankCached rankSetting
  cases T
  cases h
  rfl

private lemma rankCached_of_agreed_ok [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) {v : ℕ × ℕ}
    (hok : rankAgreed T batch calls before r = .ok v) :
    rankCached T batch calls before r =
      some (batch r, (T.source.layout (T.coords r)).localLen * batch r,
        (T.destination.layout (T.coords r)).localLen * batch r) := by
  unfold rankAgreed agreement at hok
  rw [hmode] at hok
  unfold allToAllPreflight at hok
  by_cases hh : headersEqual (fun s => (calls s).header)
  · simp only [hh, not_true_eq_false, ite_false] at hok
    cases hf : fusedBits (fun s => (calls s).words)
      (fun s (_ : Fin 1) => !((rankSetting T batch s).check s (before s)).isOk) r with
    | none => simp [hf] at hok
    | some bits =>
      simp only [hf] at hok
      by_cases hb : bits 0 = 0
      · simp [hb] at hok
        obtain ⟨hreach, hcache⟩ := reaches_and_cacheAfter_of_check_ok (rankSetting T batch r) r (before r) hok
        unfold rankCached Setting.cached
        simp only [hh, not_true_eq_false, ite_false, hreach, ite_true]
        exact hcache
      · simp [hb] at hok
        cases hc : (rankSetting T batch r).check r (before r) <;> simp [hc] at hok
  · rw [ite_eq_left hh] at hok; cases hok

section SettingAgreed

variable {N M k : ℕ} [NeZero k] {α : Type}

/-- **`TransposeExecution.Setting.agreed` (`AllToAllvTransposePlan::execute_views`).**
Composes `AlltoallvPreflight.agreement_alltoallv_final` (`expand_for_max`, `MpiSemantics.allreduceMax`,
`paired_max_agrees`, `preflight_outcome`) with `views_gate` and staged `prepare_common`
(`cache_hit`, `ensure_workspace`, `exchange_requirements`, `fill_exchange_counts`, and
`check_peer_regions` staged strictly inside `fill_exchange_counts = Ok ()`) with normalized
workspace capacities so positive `sendCap`/`recvCap` are directly satisfiable. -/
theorem setting_agreed_views_final (T : Setting N M k) (sem : MpiSemantics k)
    (batch : Fin k → ℕ)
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
    ((∀ s, batch s = T.extra) → rankAgreed T batch calls before r = T.agreed calls before r) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          rankAgreed T batch calls before r = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ g, views_gate (sourceMatches s) (destinationMatches s)
              (sourceExtra s) (destinationExtra s) = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                (.Err e) = some ((rankSetting T batch s).check s (before s)) ∧
              T.reaches s (before s) = false) ∧
            (g = .Ok () → T.reaches s (before s) = true ∧
              ∀ a : CommonCall, a.Valid →
                CommonMatches (N := N) a ((rankSetting T batch s).common s (before s)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                      some ((rankSetting T batch s).check s (before s)) ∧
                    a.cached.map keyModel = cacheAfter ((rankSetting T batch s).common s (before s))) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err e) = some ((rankSetting T batch s).check s (before s)) ∧
                      a.cached.map keyModel = cacheAfter ((rankSetting T batch s).common s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s)) ∧
                      cacheAfter ((rankSetting T batch s).common s (before s)) = none) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e2) = some ((rankSetting T batch s).check s (before s)) ∧
                          cacheAfter ((rankSetting T batch s).common s (before s)) = none) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e3) = some ((rankSetting T batch s).check s (before s)) ∧
                              cacheAfter ((rankSetting T batch s).common s (before s)) = none) ∧
                            (r3 = .Ok () →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Ok r') = some ((rankSetting T batch s).check s (before s)) ∧
                              some (keyModel a.key) = cacheAfter ((rankSetting T batch s).common s (before s)))))))) ∧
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
            (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                      ((rankSetting T batch r).check r (before r)) =
                    rankAgreed T batch calls before r) := by
  refine ⟨rankAgreed_uniform T batch calls before r, ?_⟩
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    agreement_alltoallv_final (γ := ℕ × ℕ) sem calls (fun s => (T.locals s).reserved) r
      header headerPaired hhLen hhEq hhPairLen
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => ?_, fun heq => ⟨fun s => ?_, ?_⟩⟩
  · unfold rankAgreed
    rw [hmode]
    exact hmis hne (fun s => (rankSetting T batch s).check s (before s))
  · have hcheck : (rankSetting T batch s).check s (before s) =
        prepareViews ((rankSetting T batch s).common s (before s)) (T.locals s).planSource (T.locals s).planDestination
          (T.locals s).views.1 (T.locals s).views.2 (T.locals s).extras.1 (T.locals s).extras.2 := by
      simp [Setting.check, rankSetting, hinPlace]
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
    · rw [hcheck, ← hse s, ← hde s]; exact hgerr e he ((rankSetting T batch s).common s (before s))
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
      rw [hcom.common_eq, prepareViews_normalize, cacheAfter_normalize, hse s, hde s, ← hcheck] at ho
      exact prepare_common_staged ho
  · intro tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    have hrun := hmatch heq (fun s => (rankSetting T batch s).check s (before s))
      tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    simpa only [rankAgreed, hmode] using hrun

/-- **`TransposeExecution.Setting.agreed` (`AllToAllvTransposePlan::execute_in_place`).**
Composes `AlltoallvPreflight.agreement_alltoallv_final` with `active_layout`, `in_place_gate`, and
staged `prepare_common` (`cache_hit`, `ensure_workspace`, `exchange_requirements`,
`fill_exchange_counts`, `check_peer_regions`) under normalized workspace capacities. -/
theorem setting_agreed_in_place_final (T : Setting N M k) (sem : MpiSemantics k)
    (batch : Fin k → ℕ)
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
    ((∀ s, batch s = T.extra) → rankAgreed T batch calls before r = T.agreed calls before r) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          rankAgreed T batch calls before r = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ act, ArrayControlKernel.active_layout (state s) (count s) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ (rankSetting T batch s).check s (before s) = .error .poisoned ∧
              T.reaches s (before s) = false) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                  (.Err e) = some ((rankSetting T batch s).check s (before s)) ∧
                T.reaches s (before s) = false) ∧
              (g = .Ok () → (T.locals s).registered = true ∧ T.reaches s (before s) = true ∧
                ∀ a : CommonCall, a.Valid →
                  CommonMatches (N := N) a ((rankSetting T batch s).common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some ((rankSetting T batch s).check s (before s)) ∧
                      a.cached.map keyModel = cacheAfter ((rankSetting T batch s).common s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some ((rankSetting T batch s).check s (before s)) ∧
                        a.cached.map keyModel = cacheAfter ((rankSetting T batch s).common s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s)) ∧
                        cacheAfter ((rankSetting T batch s).common s (before s)) = none) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some ((rankSetting T batch s).check s (before s)) ∧
                            cacheAfter ((rankSetting T batch s).common s (before s)) = none) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some ((rankSetting T batch s).check s (before s)) ∧
                                cacheAfter ((rankSetting T batch s).common s (before s)) = none) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some ((rankSetting T batch s).check s (before s)) ∧
                                some (keyModel a.key) = cacheAfter ((rankSetting T batch s).common s (before s))))))))) ∧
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
            (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                      ((rankSetting T batch r).check r (before r)) =
                    rankAgreed T batch calls before r) := by
  refine ⟨rankAgreed_uniform T batch calls before r, ?_⟩
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    agreement_alltoallv_final (γ := ℕ × ℕ) sem calls (fun s => (T.locals s).reserved) r
      header headerPaired hhLen hhEq hhPairLen
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => ?_, fun heq => ⟨fun s => ?_, ?_⟩⟩
  · unfold rankAgreed
    rw [hmode]
    exact hmis hne (fun s => (rankSetting T batch s).check s (before s))
  · have hcheck : (rankSetting T batch s).check s (before s) =
        prepareInPlace ((rankSetting T batch s).common s (before s)) (T.locals s).planSource (layoutActive (state s))
          (T.locals s).registered := by
      simp [Setting.check, rankSetting, hinPlace, hact s]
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
      refine ⟨heP, by rw [hcheck]; exact hprep ((rankSetting T batch s).common s (before s)), ?_⟩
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
      refine ⟨g, hg, fun e he => ⟨by rw [hcheck]; exact hgerr e he ((rankSetting T batch s).common s (before s)), ?_⟩,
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
        rw [hcom.common_eq, prepareInPlace_normalize, cacheAfter_normalize, ← hcheck] at ho
        exact prepare_common_staged ho
  · intro tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    have hrun := hmatch heq (fun s => (rankSetting T batch s).check s (before s))
      tailPairs chunkValues chunkPaired tailPrefix tailValues tailPaired
      htp hcLen hcEq hcPair hpref htvLen htvEq htvPair
    simpa only [rankAgreed, hmode] using hrun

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


/-- **`TransposeExecution.Setting.run` (`result`, `AllToAllvTransposePlan::execute_views`).**
Refines `(T.run calls before r).1` through the full preflight agreement (`views_gate`, staged
`cache_hit` / `ensure_workspace` / `exchange_requirements` / `fill_exchange_counts` /
`check_peer_regions`, `expand_for_max`, `MpiSemantics.allreduceMax`, `paired_max_agrees`,
`preflight_outcome`). -/
theorem setting_run_views_result_final (T : Setting N M k) (sem : MpiSemantics k)
    (batch : Fin k → ℕ)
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
    ((∀ s, batch s = T.extra) → (rankAgreed T batch calls before r).map (fun _ => ()) =
      (T.run calls before r).1) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          ((rankAgreed T batch calls before r).map (fun _ => ())) = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ g, views_gate (sourceMatches s) (destinationMatches s)
              (sourceExtra s) (destinationExtra s) = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
            (g = .Ok () →
              ∀ a : CommonCall, a.Valid →
                CommonMatches (N := N) a ((rankSetting T batch s).common s (before s)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                      some ((rankSetting T batch s).check s (before s))) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e2) = some ((rankSetting T batch s).check s (before s))) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e3) = some ((rankSetting T batch s).check s (before s))) ∧
                            (r3 = .Ok () →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Ok r') = some ((rankSetting T batch s).check s (before s)))))))) ∧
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
            (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                      ((rankSetting T batch r).check r (before r))).map (fun _ => ()) =
                    ((rankAgreed T batch calls before r).map (fun _ => ()))) := by
  refine ⟨fun h => by rw [rankAgreed_uniform T batch calls before r h, run_fst_eq_map_agreed], ?_⟩
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    (setting_agreed_views_final T sem batch calls before r hmode hinPlace sourceMatches destinationMatches
      sourceExtra destinationExtra hs hd hse hde header headerPaired hhLen hhEq hhPairLen).2
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => by rw [hmis hne]; rfl, fun heq => ?_⟩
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
    exact ⟨cok, tok, o, hcok, htok, hout, by rw [hfin]⟩

/-- **`TransposeExecution.Setting.run` (`result`, `AllToAllvTransposePlan::execute_in_place`).**
Refines `(T.run calls before r).1` through `active_layout`, `in_place_gate`, staged
`prepare_common`, and the fused Alltoallv preflight agreement. -/
theorem setting_run_in_place_result_final (T : Setting N M k) (sem : MpiSemantics k)
    (batch : Fin k → ℕ)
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
    ((∀ s, batch s = T.extra) → (rankAgreed T batch calls before r).map (fun _ => ()) =
      (T.run calls before r).1) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          ((rankAgreed T batch calls before r).map (fun _ => ())) = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ act, ArrayControlKernel.active_layout (state s) (count s) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ (rankSetting T batch s).check s (before s) = .error .poisoned) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                  (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
              (g = .Ok () → (T.locals s).registered = true ∧
                ∀ a : CommonCall, a.Valid →
                  CommonMatches (N := N) a ((rankSetting T batch s).common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some ((rankSetting T batch s).check s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some ((rankSetting T batch s).check s (before s))) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some ((rankSetting T batch s).check s (before s))) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some ((rankSetting T batch s).check s (before s))))))))) ∧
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
            (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                      ((rankSetting T batch r).check r (before r))).map (fun _ => ()) =
                    ((rankAgreed T batch calls before r).map (fun _ => ()))) := by
  refine ⟨fun h => by rw [rankAgreed_uniform T batch calls before r h, run_fst_eq_map_agreed], ?_⟩
  obtain ⟨headerSent, hhOk, hhCont⟩ :=
    (setting_agreed_in_place_final T sem batch calls before r hmode hinPlace state count sourceMatches
      hact hstate hs header headerPaired hhLen hhEq hhPairLen).2
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
  refine ⟨hpag, fun hne => by rw [hmis hne]; rfl, fun heq => ?_⟩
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
    exact ⟨cok, tok, o, hcok, htok, hout, by rw [hfin]⟩

/-- **`TransposeExecution.Setting.run` (`cache`, `AllToAllvTransposePlan::execute_views`).**
Refines `(T.run calls before r).2.cache` across header mismatch (untouched), layout-gate failure
(untouched), staged `prepare_common` (`cache_hit` / `ensure_workspace` / `exchange_requirements` /
`fill_exchange_counts` / `check_peer_regions`), proves `CacheOk` preservation, and proves that
every accepted call (including `T.extra = 0`) caches `some (T.extra, srcLen, dstLen)`. -/
theorem setting_run_views_cache_final (T : Setting N M k) (sem : MpiSemantics k)
    (batch : Fin k → ℕ)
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
    (batch r = T.extra → rankCached T batch calls before r = (T.run calls before r).2.cache) ∧
    (T.CacheOk r (before r).cache → T.CacheOk r (rankCached T batch calls before r)) ∧
    ((rankAgreed T batch calls before r).map (fun _ => ()) = .ok () →
      rankCached T batch calls before r =
        some (batch r, (T.source.layout (T.coords r)).localLen * batch r,
          (T.destination.layout (T.coords r)).localLen * batch r)) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          rankCached T batch calls before r = (before r).cache) ∧
        (headersEqual (fun s => (calls s).header) →
          ∃ g, views_gate (sourceMatches r) (destinationMatches r)
              (sourceExtra r) (destinationExtra r) = ok g ∧
            (∀ e, g = .Err e → rankCached T batch calls before r = (before r).cache) ∧
            (g = .Ok () →
              ∀ a : CommonCall, a.Valid →
                CommonMatches (N := N) a ((rankSetting T batch r).common r (before r)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    a.cached.map keyModel = rankCached T batch calls before r) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e → a.cached.map keyModel = rankCached T batch calls before r) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      rankCached T batch calls before r = none) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 → rankCached T batch calls before r = none) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 → rankCached T batch calls before r = none) ∧
                            (r3 = .Ok () →
                              some (keyModel a.key) = rankCached T batch calls before r)))))) := by
  refine ⟨rankCached_uniform T batch calls before r,
    fun hok => (rankSetting T batch r).cached_ok calls before r hok, fun hok => ?_, ?_⟩
  · cases hag : rankAgreed T batch calls before r with
    | error e => rw [hag] at hok; cases hok
    | ok v => exact rankCached_of_agreed_ok T batch calls before r hmode hag
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      (setting_agreed_views_final T sem batch calls before r hmode hinPlace sourceMatches destinationMatches
        sourceExtra destinationExtra hs hd hse hde header headerPaired hhLen hhEq hhPairLen).2
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, -, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ?_, fun heq => ?_⟩
    · unfold rankCached Setting.cached; simp [hne]
    · obtain ⟨g, hg, hgerr, hgok⟩ := (hmatch heq).1 r
      refine ⟨g, hg, fun e he => ?_, fun hok a hv hcom => ?_⟩
      · unfold rankCached Setting.cached
        simp [heq, (hgerr e he).2]
      · have hrunC : rankCached T batch calls before r = cacheAfter ((rankSetting T batch r).common r (before r)) := by
          unfold rankCached Setting.cached; simp [heq, (hgok hok).1]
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
    (batch : Fin k → ℕ)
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
    (batch r = T.extra → rankCached T batch calls before r = (T.run calls before r).2.cache) ∧
    (T.CacheOk r (before r).cache → T.CacheOk r (rankCached T batch calls before r)) ∧
    ((rankAgreed T batch calls before r).map (fun _ => ()) = .ok () →
      rankCached T batch calls before r =
        some (batch r, (T.source.layout (T.coords r)).localLen * batch r,
          (T.destination.layout (T.coords r)).localLen * batch r)) ∧
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          rankCached T batch calls before r = (before r).cache) ∧
        (headersEqual (fun s => (calls s).header) →
          ∃ act, ArrayControlKernel.active_layout (state r) (count r) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ rankCached T batch calls before r = (before r).cache) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches r) (T.locals r).registered = ok g ∧
              (∀ e, g = .Err e → rankCached T batch calls before r = (before r).cache) ∧
              (g = .Ok () → (T.locals r).registered = true ∧
                ∀ a : CommonCall, a.Valid →
                  CommonMatches (N := N) a ((rankSetting T batch r).common r (before r)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      a.cached.map keyModel = rankCached T batch calls before r) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e → a.cached.map keyModel = rankCached T batch calls before r) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        rankCached T batch calls before r = none) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 → rankCached T batch calls before r = none) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 → rankCached T batch calls before r = none) ∧
                              (r3 = .Ok () →
                                some (keyModel a.key) = rankCached T batch calls before r))))))) := by
  refine ⟨rankCached_uniform T batch calls before r,
    fun hok => (rankSetting T batch r).cached_ok calls before r hok, fun hok => ?_, ?_⟩
  · cases hag : rankAgreed T batch calls before r with
    | error e => rw [hag] at hok; cases hok
    | ok v => exact rankCached_of_agreed_ok T batch calls before r hmode hag
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      (setting_agreed_in_place_final T sem batch calls before r hmode hinPlace state count sourceMatches
        hact hstate hs header headerPaired hhLen hhEq hhPairLen).2
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, -, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ?_, fun heq => ?_⟩
    · unfold rankCached Setting.cached; simp [hne]
    · obtain ⟨act, hactEq, haerr, haok⟩ := (hmatch heq).1 r
      refine ⟨act, hactEq, fun e he => ⟨(haerr e he).1, ?_⟩, fun i hi => ?_⟩
      · unfold rankCached Setting.cached; simp [heq, (haerr e he).2.2]
      · obtain ⟨g, hg, hgerr, hgok⟩ := haok i hi
        refine ⟨g, hg, fun e he => ?_, fun hok => ⟨(hgok hok).1, fun a hv hcom => ?_⟩⟩
        · unfold rankCached Setting.cached; simp [heq, (hgerr e he).2]
        · have hrunC : rankCached T batch calls before r = cacheAfter ((rankSetting T batch r).common r (before r)) := by
            unfold rankCached Setting.cached; simp [heq, (hgok hok).2.1]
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

/-- Finite storage threaded through the serial pack loop on each rank of one Cartesian fibre.
`steps s 0` is the initialized workspace, not a packed buffer. -/
structure FibrePacking (T : Setting (n + 1) M k) (r : Fin k)
    (w : Equiv.Perm (Fin (n + 1))) (before : Fin k → RankState α)
    (extra : Std.Usize) (peers : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → PeerSegment)
    (inst : core.marker.Copy α) where
  source : Fin (T.source.parts T.axis) → List α
  steps : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis + 1) → List α
  localLen : Fin (T.source.parts T.axis) → Std.Usize
  localLen_eq : ∀ s, (localLen s).val = (T.source.layout (subCoord T.source T.axis (T.coords r) s)).localLen
  sourceFit : ∀ s, (localLen s).val * extra.val ≤ Usize.max
  sourceLen : ∀ s, (localLen s).val * extra.val ≤ (source s).length
  sourceVal : ∀ s i, i < (localLen s).val * extra.val →
    (source s)[i]? = some (T.input (before (subRank T r s)).data i)
  sendFit : ∀ s, sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s)
    extra.val ≤ Usize.max
  sendLen : ∀ s, PencilSpec.Algorithm.Array.TransposeDistributed.sendLen T.source T.destination T.axis
    (subCoord T.source T.axis (T.coords r) s) extra.val ≤ (steps s 0).length
  capacity : ∀ s p, (steps s p).length = (steps s 0).length
  workspace : ∀ s, (steps s 0).length = (T.locals (subRank T r s)).workspace.sendLen
  initial : ∀ s i, i < (steps s 0).length →
    (steps s 0)[i]? = some ((before (subRank T r s)).data.send i)
  coordinate : ∀ s p, (peers s p).coordinate.val = p.val
  step : ∀ s p,
    let c := subCoord T.source T.axis (T.coords r) s
    let skip := if T.inPlace then none else some (peers s s).coordinate
    (peer_transfer_slice (peers s p) true skip none extra = ok (.Ok none) →
      steps s p.succ = steps s p.castSucc) ∧
    (∀ sl, peer_transfer_slice (peers s p) true skip none extra = ok (.Ok (some sl)) →
      ∃ inp : PackPeerInputs n, inp.Valid T.source T.destination T.axis w c p ∧
        (∀ x, x < sl.segment_start.val ∨ sl.segment_end.val ≤ x →
          (steps s p.succ)[x]? = (steps s p.castSucc)[x]?) ∧
        ∀ (batch : Std.Usize), batch.val < extra.val →
          ∀ b, batch_block_bounds batch 0#usize (localLen s) batch sl.segment_start sl.spatial_len = ok (.Ok b) →
            ∀ (src dst : Slice α), src.length = (T.source.layout c).localLen → dst.length = sl.spatial_len.val →
              (∀ i < src.length, src.val[i]? = (source s)[b.src_start.val + i]?) →
              (∀ i < dst.length, dst.val[i]? = (steps s p.castSucc)[b.dst_start.val + i]?) →
              ∀ c1 c2 out,
                copy_region inst inp.extent inp.outer_len false inp.start inp.rs inp.stride inp.sc
                  true 0#usize 1#usize inp.stride inp.dc src dst = ok (.Ok (), c1, c2, out) →
                ∀ i < sl.spatial_len.val, (steps s p.succ)[b.dst_start.val + i]? = out.val[i]?)

private theorem fibre_pack (T : Setting (n + 1) M k) (r : Fin k)
    (w : Equiv.Perm (Fin (n + 1))) (before : Fin k → RankState α)
    (extra : Std.Usize) (peers : Fin (T.source.parts T.axis) → Fin (T.source.parts T.axis) → PeerSegment)
    (pack : FibrePacking T r w before extra peers inst)
    (hgeo : ∀ s p,
      (peers s p).send_len.val = sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) p.val ∧
      (peers s p).send_displacement.val = sendDisp T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) p.val)
    (hex : extra.val = T.extra) :
    let send := fun s => pack.steps s (Fin.last (T.source.parts T.axis))
    ∀ s : Fin (T.source.parts T.axis),
      let c := subCoord T.source T.axis (T.coords r) s
      sendLen T.source T.destination T.axis c T.extra ≤ (send s).length ∧
      (∀ i : Fin (sendLen T.source T.destination T.axis c T.extra),
        let p := ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra (sendSize T.source T.destination T.axis c)).symm i).1
        let physical := (wireSendEquiv T.source T.destination T.axis w c T.extra i).val
        if T.inPlace = false ∧ p = s then
          (send s)[physical]? = (pack.steps s 0)[physical]?
        else
          (send s)[physical]? = some (sendBuffer T.source T.destination T.axis c T.extra (T.sources before) i)) ∧
      (∀ i, sendLen T.source T.destination T.axis c T.extra ≤ i →
        (send s)[i]? = (pack.steps s 0)[i]?) := by
  intro send s c
  have hs : (T.source.layout c).localLen * extra.val ≤ Usize.max := by
    rw [← pack.localLen_eq s]; exact pack.sourceFit s
  have h := (pack_loop_refines (inst := inst) T.source T.destination T.axis w c (peers s)
    (if T.inPlace then none else some (peers s s).coordinate) extra (pack.localLen s)
    (T.sources before) (hgeo s) (pack.localLen_eq s) (pack.sendFit s) hs).2
    (pack.source s) (pack.steps s)
    (by rw [← pack.localLen_eq s]; exact pack.sourceLen s)
    (fun i hi => pack.sourceVal s i (by rwa [pack.localLen_eq s]))
    (fun p => by rw [pack.capacity]; exact pack.sendLen s) (pack.step s)
  suffices hs : ∀ p, ((if T.inPlace then none else some (peers s s).coordinate) =
      some (peers s p).coordinate) ↔ (T.inPlace = false ∧ p = s) by
    refine ⟨?_, ?_, ?_⟩
    · change _ ≤ (pack.steps s _).length
      rw [pack.capacity, ← hex]; exact pack.sendLen s
    · generalize hE : T.extra = e
      rw [← hex] at hE
      subst e
      simpa only [hs, send] using h.1
    · simpa only [hex, send] using h.2
  intro p
  cases hip : T.inPlace with
  | true => simp
  | false =>
    simp only [Bool.false_eq_true, ite_false, Option.some.injEq, true_and]
    constructor
    · intro h; exact Fin.ext ((pack.coordinate s p).symm.trans ((congrArg (·.val) h).symm.trans (pack.coordinate s s)))
    · rintro rfl; rfl

inductive PayloadPhase where
  | packed | exchanged | writing | unpacked | done

/-- Outputs and events of the executed payload prefix. The phase index prevents unpack
from consuming a buffer that has not gone through the native exchange. -/
structure PayloadRun (p : ℕ) (α : Type) (phase : PayloadPhase) where
  send : Fin p → List α
  receive : Fin p → List α
  storage : List α
  trace : List AlltoallvEvent

def packPayload (preflight : List AlltoallvEvent) (skip : Bool) (sendLen : ℕ)
    (send receive : Fin p → List α) : PayloadRun p α .packed :=
  ⟨send, receive, [], preflight ++ [.pack skip sendLen]⟩

def exchangePayload [NeZero p] (sem : MpiSemantics p) (fibre : List ℕ) (index sendLen recvLen : ℕ)
    (sc sd rc rd : Fin p → Slice Std.I32) (pack : PayloadRun p α .packed) : PayloadRun p α .exchanged :=
  ⟨pack.send, sem.alltoallv pack.send (fun s t => ((sc s).val[t.val]!).val.toNat)
    (fun s t => ((sd s).val[t.val]!).val.toNat) (fun s t => ((rc s).val[t.val]!).val.toNat)
    (fun s t => ((rd s).val[t.val]!).val.toNat) pack.receive,
    [], pack.trace ++ [.alltoallv fibre index sendLen recvLen]⟩

def unpackViewsPayload (recvLen dstLen : ℕ) (dst : List α)
    (payload : PayloadRun p α .exchanged) : PayloadRun p α .done :=
  ⟨payload.send, payload.receive, dst, payload.trace ++ [.unpackViews recvLen dstLen]⟩

def beginWritePayload (payload : PayloadRun p α .exchanged) : PayloadRun p α .writing :=
  ⟨payload.send, payload.receive, [], payload.trace ++ [.beginWrite]⟩

def unpackInPlacePayload (sendLen recvLen dstLen : ℕ) (dst : List α)
    (payload : PayloadRun p α .writing) : PayloadRun p α .unpacked :=
  ⟨payload.send, payload.receive, dst, payload.trace ++ [.unpackInPlace sendLen recvLen dstLen]⟩

def commitPayload (layout : ℕ) (payload : PayloadRun p α .unpacked) : PayloadRun p α .done :=
  ⟨payload.send, payload.receive, payload.storage, payload.trace ++ [.commit layout]⟩

/-- Cartesian members in the order used by the subcommunicator counts. -/
def fibreRanks (T : Setting (n + 1) M k) (r : Fin k) : List ℕ :=
  List.ofFn fun s => (subRank T r s).val

noncomputable def executePayloadExchange (T : Setting (n + 1) M k) (r : Fin k)
    [NeZero (T.source.parts T.axis)] (sem : MpiSemantics (T.source.parts T.axis)) (descriptorLen : ℕ)
    (send receive : Fin (T.source.parts T.axis) → List α)
    (sc sd rc rd : Fin (T.source.parts T.axis) → Slice Std.I32) :
    PayloadRun (T.source.parts T.axis) α .exchanged :=
  let sn := sendLen T.source T.destination T.axis (T.coords r) T.extra
  let rn := recvLen T.source T.destination T.axis (T.coords r) T.extra
  exchangePayload sem (fibreRanks T r) (T.coords r T.axis) sn rn sc sd rc rd
    (packPayload (preflightAgreedTrace descriptorLen) (!T.inPlace) sn send receive)

/-- The vector contents installed with a validated key. A hit reuses these four slices.
A miss reads the slices from the current fill, not from the old cached key. -/
def LiveCounts (before : Option (ℕ × ℕ × ℕ)) (key : ExchangeKey)
    (cacheInvariant filled : Prop) : Prop :=
  ∃ previous : Option ExchangeKey, previous.map keyModel = before ∧
    ((cache_hit previous key = ok true ∧ cacheInvariant) ∨
     (cache_hit previous key = ok false ∧ filled))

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
    (hfill : ∀ s, LiveCounts (before (subRank T r s)).cache (keys s)
          (CountLayout T.source T.destination T.axis (T.coords r) T.extra s (sc' s) (sd' s) (rc' s) (rd' s))
          (fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
            (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s)))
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
  have hlive (s : Fin (T.source.parts T.axis)) :
      CountLayout T.source T.destination T.axis (T.coords r) T.extra s (sc' s) (sd' s) (rc' s) (rd' s) := by
    obtain ⟨_, _, hcached | hfilled⟩ := hfill s
    · exact hcached.2
    obtain ⟨hsc, hsd, hrc, hrd, hall⟩ := fill_exchange_counts_alltoallv_values (segs s) (keys s) extent cmax
      (sreq s) (rreq s) (selfIndex s) (sc s) (sd s) (rc s) (rd s) (hscLen s) (hrcLen s)
      (hsdLen s) (hrdLen s) (hself s) hcmax (hnodup s) (sc' s) (sd' s) (rc' s) (rd' s) hfilled.2
    refine ⟨hsc.trans (hsegsLen s), hsd.trans (hsegsLen s), hrc.trans (hsegsLen s), hrd.trans (hsegsLen s), ?_⟩
    intro p
    obtain ⟨_, hscP, hrcP, hsdP, hrdP⟩ := hall p.val (by rw [hsegsLen s]; exact p.isLt)
    have hg := hsegGeo s p
    rw [hg.1, hselfRank s, hg.2.1, hkeyExtra s, hex] at hscP
    rw [hg.1, hselfRank s, hg.2.2.1, hkeyExtra s, hex] at hrcP
    rw [hg.1, hg.2.2.2.1, hkeyExtra s, hex] at hsdP
    rw [hg.1, hg.2.2.2.2, hkeyExtra s, hex] at hrdP
    refine ⟨?_, hsdP, ?_, hrdP⟩
    · rw [hscP]; unfold a2aSendCounts
      by_cases hps : p = s
      · subst p; simp
      · have hne : p.val ≠ s.val := fun hh => hps (Fin.ext hh)
        simp [hps, hne]
    · rw [hrcP]; unfold a2aRecvCounts
      by_cases hps : p = s
      · subst p; simp
      · have hne : p.val ≠ s.val := fun hh => hps (Fin.ext hh)
        simp [hps, hne]
  have hscEq : (fun s p => ((sc' s).val[p.val]!).val.toNat) =
      a2aSendCounts T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    rw [((hlive s).2.2.2.2 p).1, Int.toNat_natCast]
  have hsdEq : (fun s p => ((sd' s).val[p.val]!).val.toNat) =
      a2aSendDisps T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    rw [((hlive s).2.2.2.2 p).2.1, Int.toNat_natCast]
  have hrcEq : (fun s p => ((rc' s).val[p.val]!).val.toNat) =
      a2aRecvCounts T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    rw [((hlive s).2.2.2.2 p).2.2.1, Int.toNat_natCast]
  have hrdEq : (fun s p => ((rd' s).val[p.val]!).val.toNat) =
      a2aRecvDisps T.source T.destination T.axis (T.coords r) T.extra := by
    funext s p
    rw [((hlive s).2.2.2.2 p).2.2.2, Int.toNat_natCast]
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

/-- Rejection keeps the caller's data but can install a rank-local key. Only an accepted
call uses the shared batch and executes the payload from `Setting.program`. -/
noncomputable def rankRun [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k) :
    Except TransposePreflightError Unit × RankState α :=
  match rankAgreed T batch calls before r with
  | .error e => (.error e, ⟨(before r).data, rankCached T batch calls before r⟩)
  | .ok _ => (.ok (), ⟨T.commit r (T.unpack r (T.exchange before r (T.pack before r
      (before r).data))), rankCached T batch calls before r⟩)

private lemma rankRun_fst [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k) :
    (rankRun T batch calls before r).1 = (rankAgreed T batch calls before r).map (fun _ => ()) := by
  cases h : rankAgreed T batch calls before r <;> simp [rankRun, h] <;> rfl

private lemma rankRun_cache [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k) :
    (rankRun T batch calls before r).2.cache = rankCached T batch calls before r := by
  unfold rankRun
  split <;> rfl

private lemma rankRun_error [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    {e : TransposePreflightError} (he : rankAgreed T batch calls before r = .error e) :
    rankRun T batch calls before r = (.error e, ⟨(before r).data, rankCached T batch calls before r⟩) := by
  simp only [rankRun, he]

private lemma rankRun_ok [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    {v : ℕ × ℕ} (h : rankAgreed T batch calls before r = .ok v) :
    rankRun T batch calls before r = (.ok (), ⟨T.commit r (T.unpack r (T.exchange before r
      (T.pack before r (before r).data))), rankCached T batch calls before r⟩) := by
  simp only [rankRun, h]

private lemma rankRun_uniform [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (h : ∀ s, batch s = T.extra) : rankRun T batch calls before r = T.run calls before r := by
  have hg := rankAgreed_uniform T batch calls before r h
  have hc := rankCached_uniform T batch calls before r (h r)
  rw [run_cache_eq_cached] at hc
  cases ha : T.agreed calls before r with
  | error e => rw [rankRun_error T batch calls before r (hg.trans ha), T.run_error calls before r ha, hc]
  | ok v => rw [rankRun_ok T batch calls before r (hg.trans ha), T.run_ok calls before r ha, hc]

private lemma rankRun_preserves_on_error [NeZero k] (T : Setting N M k) (batch : Fin k → ℕ)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) :
    PreflightPreservesStateOnError (rankAgreed T batch calls before) (fun r => (before r).data)
      (fun r => (rankRun T batch calls before r).2.data) := by
  intro r he
  cases h : rankAgreed T batch calls before r with
  | error e => simp only [rankRun_error T batch calls before r h]
  | ok => rw [h] at he; cases he

private lemma execCall_srcExtra_eq {a b : ExecCall} (hp : a.plan.length = b.plan.length)
    (hw : a.words = b.words) : a.srcExtra = b.srcExtra := by
  have hd (c : ExecCall) : c.words.drop (4 + c.plan.length) =
      (c.srcExtra.length :: c.srcExtra) ++ (c.dstExtra.length :: c.dstExtra) ++ c.element := by
    have hw : c.words = ([2, c.operation, c.dims.1, c.dims.2] ++ c.plan) ++
        ((c.srcExtra.length :: c.srcExtra) ++ (c.dstExtra.length :: c.dstExtra) ++ c.element) := by
      simp only [ExecCall.words, List.append_assoc]
    rw [hw, List.drop_left' (by simp; omega)]
  have h := (hd a).symm.trans ((congrArg (List.drop (4 + a.plan.length)) hw).trans (by rw [hp, hd b]))
  simp only [List.cons_append, List.cons.injEq] at h
  have ht := congrArg (List.take a.srcExtra.length) h.2
  simp only [List.append_assoc] at ht
  rw [List.take_left, h.1, List.take_left] at ht
  exact ht

private theorem rankAgreed_uniform_batch [NeZero k] (T : Setting N M k)
    (batch : Fin k → ℕ) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hmode : T.mode = .allToAllv) (hbounded : ∀ s, (calls s).Bounded)
    (hplan : ∀ s, (calls s).plan.length = (calls r).plan.length)
    (hbatch : ∀ s, batch s = (calls s).srcExtra.prod) (hroot : batch r = T.extra)
    {v : ℕ × ℕ} (hok : rankAgreed T batch calls before r = .ok v) : ∀ s, batch s = T.extra := by
  unfold rankAgreed agreement at hok
  rw [hmode] at hok
  change allToAllPreflight calls (fun s => (rankSetting T batch s).check s (before s)) r = .ok v at hok
  unfold allToAllPreflight at hok
  by_cases hh : headersEqual fun s => (calls s).header
  · rw [ite_eq_right (not_not.mpr hh), fused_iff calls hbounded _ ((headers_iff calls hbounded).mp hh)] at hok
    have heq : ∀ s, (calls s).words = (calls 0).words := by
      by_contra hne
      rw [ite_eq_right hne] at hok
      cases hok
    intro s
    rw [hbatch s, execCall_srcExtra_eq (hplan s) ((heq s).trans (heq r).symm), ← hbatch r, hroot]
  · rw [ite_eq_left hh] at hok; cases hok

section SettingRunState

variable {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}

/-- **`TransposeExecution.Setting.run` (`state`, `AllToAllvTransposePlan::execute_views`).**
Full end-to-end state refinement of `AllToAllvTransposePlan::execute_views`:
- On rejection: `PreflightPreservesStateOnError` holds — `(rankRun T batch calls before r).2.data = (before r).data`
  (no caller buffers, active layout, or workspace data are written; no payload communication occurs).
- On acceptance: binds `sendBefore`/`recvBefore` to `(before r).data.{send,receive}`, composes
  `pack_source` (`skip_self = true`, preserving self send segment and send tail),
  `fill_exchange_counts` + pairwise `MpiSemantics.alltoallv` (preserving skipped self-receive
  segment and receive tail), and `unpack_views` (`copy_self_region_regions` +
  `transfer_region_regions`, both `Serial`/multi-batch `Region::blocks` and single-batch parallel
  `Exec::copy` slab-split), proving `(rankRun T batch calls before r).2.data` matches the concrete final
  buffers and satisfies `InPlaceSuccessPreservesTail` with `Expected`. -/
theorem setting_run_views_state_final (T : Setting (n + 1) M k) (sem : MpiSemantics k)
    [NeZero (T.source.parts T.axis)] (semSub : MpiSemantics (T.source.parts T.axis))
    (batch : Fin k → ℕ) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hbounded : ∀ s, (calls s).Bounded)
    (hplan : ∀ s, (calls s).plan.length = (calls r).plan.length)
    (hbatch : ∀ s, batch s = (calls s).srcExtra.prod) (hroot : batch r = T.extra)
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
    ((∀ s, batch s = T.extra) → rankRun T batch calls before r = T.run calls before r) ∧
    PreflightPreservesStateOnError (rankAgreed T batch calls before) (fun s => (before s).data)
      (fun s => (rankRun T batch calls before s).2.data) ∧
    (∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (rankRun T batch calls before r).1 = .error .collectiveDescriptorMismatch ∧
          (rankRun T batch calls before r).2.data = (before r).data) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ g, views_gate (sourceMatches s) (destinationMatches s)
              (sourceExtra s) (destinationExtra s) = ok g ∧
            (∀ e, g = .Err e →
              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
            (g = .Ok () →
              ∀ a : CommonCall, a.Valid →
                CommonMatches (N := n + 1) a ((rankSetting T batch s).common s (before s)) →
                ∃ hit, cache_hit a.cached a.key = ok hit ∧
                  (hit = true → ∃ w,
                    ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                    resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                      some ((rankSetting T batch s).check s (before s))) ∧
                  (hit = false →
                    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                    (∀ e, r1 = .Err e →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = false →
                      resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                        (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s))) ∧
                    (∀ r', r1 = .Ok r' → a.allocates = true →
                      ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                      ∃ r2,
                        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                          a.selfIndex sc sd rc rd = ok r2 ∧
                        (∀ e2, r2.1 = .Err e2 →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e2) = some ((rankSetting T batch s).check s (before s))) ∧
                        (r2.1 = .Ok () →
                          ∃ r3,
                            check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                              a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                              a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                            (∀ e3, r3 = .Err e3 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e3) = some ((rankSetting T batch s).check s (before s))) ∧
                            (r3 = .Ok () →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Ok r') = some ((rankSetting T batch s).check s (before s)))))))) ∧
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
            (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                      ((rankSetting T batch r).check r (before r))).map (fun _ => ()) =
                    (rankRun T batch calls before r).1)) ∧
    ((rankRun T batch calls before r).1 = .ok () →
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
        (∀ s, LiveCounts (before (subRank T r s)).cache (keys s)
          (CountLayout T.source T.destination T.axis (T.coords r) T.extra s (sc' s) (sd' s) (rc' s) (rd' s))
          (fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
            (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))) →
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
        (∀ (pack : FibrePacking T r w before extra_count
             (fun s p => (segs s).val[p.val]'(by rw [← Slice.length, hsegsLen s]; exact p.isLt)) inst)
           (recvBefore : Fin (T.source.parts T.axis) → List α)
           (dstBefore dstAfterSelf : List α)
           (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
          let sendBuf := fun s => pack.steps s (Fin.last (T.source.parts T.axis))
          let sendBeforeR := pack.steps rSub 0
          let srcBuf := pack.source rSub
          let exchanged := executePayloadExchange T r semSub (calls r).words.length sendBuf recvBefore sc' sd' rc' rd'
          let recvAfter := exchanged.receive
          (∀ s, recvLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (recvBefore s).length) →
          (∀ i < (recvBefore rSub).length, (recvBefore rSub)[i]? = some ((before r).data.receive i)) →
          dstBuf 0 = dstAfterSelf →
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
          let after := (rankRun T batch calls before r).2.data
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
  refine ⟨rankRun_uniform T batch calls before r,
    rankRun_preserves_on_error T batch calls before, ?_, ?_⟩
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      by
        have h := (setting_run_views_result_final T sem batch calls before r hmode hinPlace sourceMatches
        destinationMatches sourceExtra destinationExtra hs hd hse hde header headerPaired
        hhLen hhEq hhPairLen).2
        simpa only [← rankRun_fst] using h
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ⟨hmis hne, ?_⟩, hmatch⟩
    have hag : rankAgreed T batch calls before r = .error .collectiveDescriptorMismatch := by
      unfold rankAgreed agreement
      rw [hmode]; exact ite_eq_left hne
    rw [rankRun_error T batch calls before r hag]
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
    cases hag : rankAgreed T batch calls before r with
    | error e => rw [rankRun_error T batch calls before r hag] at hok; cases hok
    | ok v =>
      have hrunEq := rankRun_ok T batch calls before r hag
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
      · intro pack recvBefore dstBefore dstAfterSelf dstBuf sendBuf sendBeforeR srcBuf exchanged recvAfter
          hrecvLen hrecvBind h0 hdstLen hdstVal hbLen hselfZero hselfRun hpeerSteps after
        have hpacked := fibre_pack T r w before extra_count _ pack
          (fun s p => ⟨(hsegGeo s p).2.1, (hsegGeo s p).2.2.2.1⟩) hex
        have hsendLen := fun s => (hpacked s).1
        have hsendTail := fun i (hi : sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ i) =>
          (hpacked rSub).2.2 i (by simpa only [hcoordSub] using hi)
        have hrank : subRank T r rSub = r := subRank_self T r
        have hsbBind (i : ℕ) (hi : i < sendBeforeR.length) :
            sendBeforeR[i]? = some ((before r).data.send i) := by
          simpa only [hrank] using pack.initial rSub i hi
        have hsendVal (s : Fin (T.source.parts T.axis))
            (i : Fin (sendLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra))
            (hne : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
              (sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s))).symm i).1 ≠ s) :
            (sendBuf s)[(wireSendEquiv T.source T.destination T.axis w (subCoord T.source T.axis (T.coords r) s) T.extra i).val]? =
              some (sendBuffer T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra (T.sources before) i) := by
          simpa only [hinPlace, true_and, ite_eq_right hne] using (hpacked s).2.1 i
        have hsrcLen : (T.source.layout (T.coords r)).localLen * T.extra ≤ srcBuf.length := by
          simpa only [pack.localLen_eq, hex, hcoordSub] using pack.sourceLen rSub
        have hsrcVal : ∀ i < (T.source.layout (T.coords r)).localLen * T.extra,
            srcBuf[i]? = some ((before r).data.source i) := by
          intro i hi
          have h := pack.sourceVal rSub i (by rwa [pack.localLen_eq, hcoordSub, hex])
          simpa only [srcBuf, hrank, Setting.input, hinPlace, Bool.false_eq_true, ite_false] using h
        have hbridge := setting_alltoallv_recv_bridge T semSub before r w extra_count
          hex segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd' hsegsLen
          hscLen hrcLen hsdLen hrdLen hself hcmax hnodup hkeyExtra hsegGeo hselfRank hfill sendBuf
          recvBefore hsendLen hsendVal hrecvLen hrecvBind
        obtain ⟨hRecvLength, hrecvPeer, hrecvSelf, hrecvTail⟩ := hbridge
        have hrecvAfterLen : (recvAfter rSub).length = (recvBefore rSub).length := hRecvLength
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
        · have hi' : i.val < sendLen T.source T.destination T.axis
              (subCoord T.source T.axis (T.coords r) rSub) T.extra := by rw [hcoordSub]; exact i.isLt
          let i' : Fin (sendLen T.source T.destination T.axis
              (subCoord T.source T.axis (T.coords r) rSub) T.extra) := ⟨i.val, hi'⟩
          have hp' : ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (sendSize T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) rSub))).symm
                i').1 = rSub := by
            apply Fin.ext
            generalize hc : subCoord T.source T.axis (T.coords r) rSub = c at hi' i' ⊢
            rw [hcoordSub] at hc
            subst c
            exact hselfI
          have hv := (hpacked rSub).2.1 i'
          simp only [hinPlace, hp', and_self, if_true] at hv
          have hw := (send_coord_transport T.source T.destination T.axis w T.extra
            (T.sources before) hcoordSub i' i rfl).1
          have hltW : (wireSendEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val <
              sendBeforeR.length := by
            have hl := hsendLen rSub
            change _ ≤ (pack.steps rSub (Fin.last _)).length at hl
            rw [pack.capacity, hcoordSub] at hl
            exact Nat.lt_of_lt_of_le (Fin.isLt _) hl
          rw [hw] at hv
          exact hv.trans (hsbBind _ hltW)
        · rw [hsendTail idx hge, hsbBind idx hlt]
        · have hu := rankRun_uniform T batch calls before r
            (rankAgreed_uniform_batch T batch calls before r hmode hbounded hplan hbatch hroot hag)
          have hok' : (T.run calls before r).1 = .ok () := by rwa [← hu]
          simpa only [← hu] using (T.run_values calls before r hok' hexp dstBefore.length).1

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
    (batch : Fin k → ℕ) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hbounded : ∀ s, (calls s).Bounded)
    (hplan : ∀ s, (calls s).plan.length = (calls r).plan.length)
    (hbatch : ∀ s, batch s = (calls s).srcExtra.prod) (hroot : batch r = T.extra)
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
    ((∀ s, batch s = T.extra) → rankRun T batch calls before r = T.run calls before r) ∧
    PreflightPreservesStateOnError (rankAgreed T batch calls before) (fun s => (before s).data)
      (fun s => (rankRun T batch calls before s).2.data) ∧
    (∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          (rankRun T batch calls before r).1 = .error .collectiveDescriptorMismatch ∧
          (rankRun T batch calls before r).2.data = (before r).data) ∧
        (headersEqual (fun s => (calls s).header) →
          (∀ s, ∃ act, ArrayControlKernel.active_layout (state s) (count s) = ok act ∧
            (∀ e, act = .Err e → e = .Poisoned ∧ (rankSetting T batch s).check s (before s) = .error .poisoned) ∧
            (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
              (∀ e, g = .Err e →
                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                  (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
              (g = .Ok () → (T.locals s).registered = true ∧
                ∀ a : CommonCall, a.Valid →
                  CommonMatches (N := n + 1) a ((rankSetting T batch s).common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some ((rankSetting T batch s).check s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some ((rankSetting T batch s).check s (before s))) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some ((rankSetting T batch s).check s (before s))) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some ((rankSetting T batch s).check s (before s))))))))) ∧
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
            (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                      ((rankSetting T batch r).check r (before r))).map (fun _ => ()) =
                    (rankRun T batch calls before r).1)) ∧
    ((rankRun T batch calls before r).1 = .ok () →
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
        (∀ s, LiveCounts (before (subRank T r s)).cache (keys s)
          (CountLayout T.source T.destination T.axis (T.coords r) T.extra s (sc' s) (sd' s) (rc' s) (rd' s))
          (fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
            (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))) →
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
          layoutActive committed = (rankRun T batch calls before r).2.data.active) ∧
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
        (∀ (pack : FibrePacking T r w before extra_count
             (fun s p => (segs s).val[p.val]'(by rw [← Slice.length, hsegsLen s]; exact p.isLt)) inst)
           (recvBefore : Fin (T.source.parts T.axis) → List α)
           (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
          let sendBuf := fun s => pack.steps s (Fin.last (T.source.parts T.axis))
          let sendBeforeR := pack.steps rSub 0
          let exchanged := executePayloadExchange T r semSub (calls r).words.length sendBuf recvBefore sc' sd' rc' rd'
          let recvAfter := exchanged.receive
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
          let after := (rankRun T batch calls before r).2.data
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
  refine ⟨rankRun_uniform T batch calls before r,
    rankRun_preserves_on_error T batch calls before, ?_, ?_⟩
  · obtain ⟨headerSent, hhOk, hhCont⟩ :=
      by
        have h := (setting_run_in_place_result_final T sem batch calls before r hmode hinPlace state count
        sourceMatches hact hstate hs header headerPaired hhLen hhEq hhPairLen).2
        simpa only [← rankRun_fst] using h
    refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
    obtain ⟨hpag, hmis, hmatch⟩ := hhCont headerReduced hhRed
    refine ⟨hpag, fun hne => ⟨hmis hne, ?_⟩, hmatch⟩
    have hag : rankAgreed T batch calls before r = .error .collectiveDescriptorMismatch := by
      unfold rankAgreed agreement
      rw [hmode]; exact ite_eq_left hne
    rw [rankRun_error T batch calls before r hag]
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
    cases hag : rankAgreed T batch calls before r with
    | error e => rw [rankRun_error T batch calls before r hag] at hok; cases hok
    | ok v =>
      have hrunEq := rankRun_ok T batch calls before r hag
      have hstValid : ∃ idx, state r = .Valid idx := by
        unfold rankAgreed agreement at hag
        rw [hmode] at hag
        unfold allToAllPreflight at hag
        by_cases hh : headersEqual (fun s => (calls s).header)
        · simp only [hh, not_true_eq_false, ite_false] at hag
          cases hf : fusedBits (fun s => (calls s).words) (fun s (_ : Fin 1) => !((rankSetting T batch s).check s (before s)).isOk) r with
          | none => simp [hf] at hag
          | some bits =>
            simp only [hf] at hag
            by_cases hb : bits 0 = 0
            · simp [hb] at hag
              unfold Setting.check at hag
              simp only [rankSetting, hinPlace, ite_true, hact r] at hag
              cases hs' : state r with
              | Poisoned => simp [hs', layoutActive, prepareInPlace] at hag
              | Valid idx => exact ⟨idx, rfl⟩
            · simp [hb] at hag
              cases hc : (rankSetting T batch r).check r (before r) <;> simp [hc] at hag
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
      · intro pack recvBefore dstBuf sendBuf sendBeforeR exchanged recvAfter hrecvLen hrecvBind hdstLen
          hdstVal hbLen hpeerSteps after
        have hpacked := fibre_pack T r w before extra_count _ pack
          (fun s p => ⟨(hsegGeo s p).2.1, (hsegGeo s p).2.2.2.1⟩) hex
        have hsendLen := fun s => (hpacked s).1
        have hsendTail := fun i (hi : sendLen T.source T.destination T.axis (T.coords r) T.extra ≤ i) =>
          (hpacked rSub).2.2 i (by simpa only [hcoordSub] using hi)
        have hrank : subRank T r rSub = r := subRank_self T r
        have hsbBind (i : ℕ) (hi : i < sendBeforeR.length) :
            sendBeforeR[i]? = some ((before r).data.send i) := by
          simpa only [hrank] using pack.initial rSub i hi
        have hsendVal := fun s i => by
          have h := (hpacked s).2.1 i
          simpa only [hinPlace, Bool.true_eq_false, false_and, if_false] using h
        have hbridge := setting_alltoallv_recv_bridge T semSub before r w extra_count
          hex segs keys extent cmax sreq rreq selfIndex sc sd rc rd sc' sd' rc' rd' hsegsLen
          hscLen hrcLen hsdLen hrdLen hself hcmax hnodup hkeyExtra hsegGeo hselfRank hfill sendBuf
          recvBefore hsendLen (fun s i _ => hsendVal s i) hrecvLen hrecvBind
        obtain ⟨hRecvLength, hrecvPeer, hrecvSelf, hrecvTail⟩ := hbridge
        have hrecvAfterLen : (recvAfter rSub).length = (recvBefore rSub).length := hRecvLength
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
        have hu := rankRun_uniform T batch calls before r
          (rankAgreed_uniform_batch T batch calls before r hmode hbounded hplan hbatch hroot hag)
        have hok' : (T.run calls before r).1 = .ok () := by rwa [← hu]
        simpa only [← hu] using (T.run_values calls before r hok' hexp (dstBuf 0).length).1

end SettingRunState

/-! ## `TransposeExecution.Setting.program` (`trace` observation) -/

section SettingProgram

variable {n M k : ℕ} [NeZero k] {α : Type} {inst : core.marker.Copy α}

/-- **`TransposeExecution.Setting.program` (`trace`, `AllToAllvTransposePlan::execute_views`).**
Refines `rankRun T batch calls before r` together with its exact ordered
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
    (batch : Fin k → ℕ) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hbounded : ∀ s, (calls s).Bounded)
    (hplan : ∀ s, (calls s).plan.length = (calls r).plan.length)
    (hbatch : ∀ s, batch s = (calls s).srcExtra.prod) (hroot : batch r = T.extra)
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
    ((∀ s, batch s = T.extra) → rankRun T batch calls before r = (T.program calls before r).run (before r)) ∧
    ∃ tr : List AlltoallvEvent,
      (¬ headersEqual (fun s => (calls s).header) →
        tr = headerMismatchTrace ∧
        AlltoallvEvent.localPreflight ∉ tr ∧
        (∀ ev ∈ tr, ev.isPayload = false) ∧
        rankRun T batch calls before r =
          (.error .collectiveDescriptorMismatch, before r)) ∧
      (headersEqual (fun s => (calls s).header) →
        ∀ e, rankRun T batch calls before r =
            (.error e, ⟨(before r).data, rankCached T batch calls before r⟩) →
          tr = preflightAgreedTrace (calls r).words.length ∧
          (∀ ev ∈ tr, ev.isPayload = false)) ∧
      (rankRun T batch calls before r =
          (.ok (), (rankRun T batch calls before r).2) →
        (rankRun T batch calls before r).2.cache =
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
                  (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
              (g = .Ok () →
                ∀ a : CommonCall, a.Valid →
                  CommonMatches (N := n + 1) a ((rankSetting T batch s).common s (before s)) →
                  ∃ hit, cache_hit a.cached a.key = ok hit ∧
                    (hit = true → ∃ w,
                      ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                      resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                        some ((rankSetting T batch s).check s (before s))) ∧
                    (hit = false →
                      ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                      (∀ e, r1 = .Err e →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = false →
                        resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                          (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s))) ∧
                      (∀ r', r1 = .Ok r' → a.allocates = true →
                        ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                        ∃ r2,
                          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                            a.selfIndex sc sd rc rd = ok r2 ∧
                          (∀ e2, r2.1 = .Err e2 →
                            resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                              (.Err e2) = some ((rankSetting T batch s).check s (before s))) ∧
                          (r2.1 = .Ok () →
                            ∃ r3,
                              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                              (∀ e3, r3 = .Err e3 →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Err e3) = some ((rankSetting T batch s).check s (before s))) ∧
                              (r3 = .Ok () →
                                resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                  (.Ok r') = some ((rankSetting T batch s).check s (before s)))))))) ∧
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
              (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                        ((rankSetting T batch r).check r (before r))).map (fun _ => ()) =
                      (rankRun T batch calls before r).1)) ∧
      ((rankRun T batch calls before r).1 = .ok () →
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
          (∀ s, LiveCounts (before (subRank T r s)).cache (keys s)
          (CountLayout T.source T.destination T.axis (T.coords r) T.extra s (sc' s) (sd' s) (rc' s) (rd' s))
          (fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
            (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))) →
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
          (∀ (pack : FibrePacking T r w before extra_count
               (fun s p => (segs s).val[p.val]'(by rw [← Slice.length, hsegsLen s]; exact p.isLt)) inst)
             (recvBefore : Fin (T.source.parts T.axis) → List α)
             (dstBefore dstAfterSelf : List α)
             (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
            let sendBuf := fun s => pack.steps s (Fin.last (T.source.parts T.axis))
            let sendBeforeR := pack.steps rSub 0
            let srcBuf := pack.source rSub
            let exchanged := executePayloadExchange T r semSub (calls r).words.length sendBuf recvBefore sc' sd' rc' rd'
            let recvAfter := exchanged.receive
            (∀ s, recvLen T.source T.destination T.axis (subCoord T.source T.axis (T.coords r) s) T.extra ≤ (recvBefore s).length) →
            (∀ i < (recvBefore rSub).length, (recvBefore rSub)[i]? = some ((before r).data.receive i)) →
            dstBuf 0 = dstAfterSelf →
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
            let sn := sendLen T.source T.destination T.axis (T.coords r) T.extra
            let rn := recvLen T.source T.destination T.axis (T.coords r) T.extra
            let dn := (T.destination.layout (T.coords r)).localLen * T.extra
            let dst := dstBuf (Fin.last (T.source.parts T.axis))
            let done := unpackViewsPayload rn dn dst exchanged
            done.trace = alltoallvViewsTrace (calls r).words.length sn (fibreRanks T r)
              (T.coords r T.axis) rn dn ∧
            (∀ slot < dstBefore.length,
              done.storage[slot]? =
                some ((rankRun T batch calls before r).2.data.storage slot)) ∧
            (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
              (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = dstBefore[slot]?) ∧
            (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
              ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
              (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                some ((before r).data.receive (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)))) := by
  let tr : List AlltoallvEvent :=
    if ¬ headersEqual (fun s => (calls s).header) then headerMismatchTrace
    else preflightAgreedTrace (calls r).words.length
  obtain ⟨hprogram, -, hpre, hpay⟩ :=
    setting_run_views_state_final (inst := inst) T sem semSub batch calls before r hbounded hplan hbatch hroot hmode hinPlace
      sourceMatches destinationMatches sourceExtra destinationExtra hs hd hse hde
      header headerPaired hhLen hhEq hhPairLen
  refine ⟨hprogram, tr, fun hne => ?_, fun heq e herr => ?_, fun hok => ?_, ?_, ?_⟩
  · have hag : rankAgreed T batch calls before r = .error .collectiveDescriptorMismatch := by
      unfold rankAgreed agreement; rw [hmode]; exact ite_eq_left hne
    have hrun := rankRun_error T batch calls before r hag
    have hcache : rankCached T batch calls before r = (before r).cache := by
      unfold rankCached Setting.cached; simp [hne]
    refine ⟨by simp [tr, hne], by simp [tr, hne, headerMismatchTrace_no_local],
      by simpa [tr, hne] using headerMismatchTrace_no_payload, ?_⟩
    change rankRun T batch calls before r = _
    rw [hrun, hcache]
  · exact ⟨by simp [tr, heq],
      by simpa [tr, heq] using preflightAgreedTrace_no_payload (calls r).words.length⟩
  · have hrun1 : (rankRun T batch calls before r).1 = .ok () := congrArg Prod.fst hok
    cases hag : rankAgreed T batch calls before r with
    | error e => rw [rankRun_error T batch calls before r hag] at hrun1; cases hrun1
    | ok v =>
      change (rankRun T batch calls before r).2.cache = _
      rw [rankRun_cache]
      simpa only [hroot] using rankCached_of_agreed_ok T batch calls before r hmode hag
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
    refine ⟨hsp, hpk, fun pack recvBefore dstBefore dstAfterSelf dstBuf
        hrecvLen hrecvBind h0 hdstLen hdstVal hbLen hselfZero hselfRun hpeerSteps => ?_⟩
    have hr := hrest pack recvBefore dstBefore dstAfterSelf dstBuf
      hrecvLen hrecvBind h0 hdstLen hdstVal hbLen hselfZero hselfRun hpeerSteps
    refine ⟨?_, hr.2.2.2.2.2.1, hr.2.2.2.2.2.2.1, hr.2.2.2.1⟩
    simp [executePayloadExchange, packPayload, exchangePayload, unpackViewsPayload,
      alltoallvViewsTrace, hinPlace, List.append_assoc]

/-- **`TransposeExecution.Setting.program` (`trace`, `AllToAllvTransposePlan::execute_in_place`).**
Refines `rankRun T batch calls before r` together with its exact ordered
`AlltoallvEvent` trace across all three branches, including `beginWrite` → `unpackInPlace` →
`commit` on acceptance and zero payload events on rejection. -/
theorem setting_program_in_place_final (T : Setting (n + 1) M k) (sem : MpiSemantics k)
    [NeZero (T.source.parts T.axis)] (semSub : MpiSemantics (T.source.parts T.axis))
    (batch : Fin k → ℕ) (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k)
    (hbounded : ∀ s, (calls s).Bounded)
    (hplan : ∀ s, (calls s).plan.length = (calls r).plan.length)
    (hbatch : ∀ s, batch s = (calls s).srcExtra.prod) (hroot : batch r = T.extra)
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
    ((∀ s, batch s = T.extra) → rankRun T batch calls before r = (T.program calls before r).run (before r)) ∧
    ∃ tr : List AlltoallvEvent,
      (¬ headersEqual (fun s => (calls s).header) →
        tr = headerMismatchTrace ∧
        AlltoallvEvent.localPreflight ∉ tr ∧
        (∀ ev ∈ tr, ev.isPayload = false) ∧
        rankRun T batch calls before r =
          (.error .collectiveDescriptorMismatch, before r)) ∧
      (headersEqual (fun s => (calls s).header) →
        ∀ e, rankRun T batch calls before r =
            (.error e, ⟨(before r).data, rankCached T batch calls before r⟩) →
          tr = preflightAgreedTrace (calls r).words.length ∧
          (∀ ev ∈ tr, ev.isPayload = false)) ∧
      (rankRun T batch calls before r =
          (.ok (), (rankRun T batch calls before r).2) →
        (rankRun T batch calls before r).2.cache =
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
              (∀ e, act = .Err e → e = .Poisoned ∧ (rankSetting T batch s).check s (before s) = .error .poisoned) ∧
              (∀ i, act = .Ok i → ∃ g, in_place_gate (sourceMatches s) (T.locals s).registered = ok g ∧
                (∀ e, g = .Err e →
                  resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                    (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
                (g = .Ok () → (T.locals s).registered = true ∧
                  ∀ a : CommonCall, a.Valid →
                    CommonMatches (N := n + 1) a ((rankSetting T batch s).common s (before s)) →
                    ∃ hit, cache_hit a.cached a.key = ok hit ∧
                      (hit = true → ∃ w,
                        ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
                        resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                          some ((rankSetting T batch s).check s (before s))) ∧
                      (hit = false →
                        ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
                        (∀ e, r1 = .Err e →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err e) = some ((rankSetting T batch s).check s (before s))) ∧
                        (∀ r', r1 = .Ok r' → a.allocates = false →
                          resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                            (.Err .PreparationFailed) = some ((rankSetting T batch s).check s (before s))) ∧
                        (∀ r', r1 = .Ok r' → a.allocates = true →
                          ∀ sc sd rc rd, a.ResetCounts sc sd rc rd →
                          ∃ r2,
                            fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r'.send_len r'.receive_len
                              a.selfIndex sc sd rc rd = ok r2 ∧
                            (∀ e2, r2.1 = .Err e2 →
                              resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                (.Err e2) = some ((rankSetting T batch s).check s (before s))) ∧
                            (r2.1 = .Ok () →
                              ∃ r3,
                                check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                                  a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                                  a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                                (∀ e3, r3 = .Err e3 →
                                  resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                    (.Err e3) = some ((rankSetting T batch s).check s (before s))) ∧
                                (r3 = .Ok () →
                                  resModel (fun req : ExchangeRequirements => (req.send_len.val, req.receive_len.val))
                                    (.Ok r') = some ((rankSetting T batch s).check s (before s))))))))) ∧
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
              (∀ s, (tailPrefix s 0).val = indicator (!((rankSetting T batch s).check s (before s)).isOk)) →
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
                        ((rankSetting T batch r).check r (before r))).map (fun _ => ()) =
                      (rankRun T batch calls before r).1)) ∧
      ((rankRun T batch calls before r).1 = .ok () →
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
          (∀ s, LiveCounts (before (subRank T r s)).cache (keys s)
          (CountLayout T.source T.destination T.axis (T.coords r) T.extra s (sc' s) (sd' s) (rc' s) (rd' s))
          (fill_exchange_counts (segs s) (keys s) extent true cmax (sreq s) (rreq s)
            (selfIndex s) (sc s) (sd s) (rc s) (rd s) = ok (.Ok (), sc' s, sd' s, rc' s, rd' s))) →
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
            layoutActive committed = (rankRun T batch calls before r).2.data.active) ∧
          (∀ (pack : FibrePacking T r w before extra_count
               (fun s p => (segs s).val[p.val]'(by rw [← Slice.length, hsegsLen s]; exact p.isLt)) inst)
             (recvBefore : Fin (T.source.parts T.axis) → List α)
             (dstBuf : Fin (T.source.parts T.axis + 1) → List α),
            let sendBuf := fun s => pack.steps s (Fin.last (T.source.parts T.axis))
            let sendBeforeR := pack.steps rSub 0
            let exchanged := executePayloadExchange T r semSub (calls r).words.length sendBuf recvBefore sc' sd' rc' rd'
            let recvAfter := exchanged.receive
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
            let sn := sendLen T.source T.destination T.axis (T.coords r) T.extra
            let rn := recvLen T.source T.destination T.axis (T.coords r) T.extra
            let dn := (T.destination.layout (T.coords r)).localLen * T.extra
            let dst := dstBuf (Fin.last (T.source.parts T.axis))
            let done := commitPayload dstIndex.val
              (unpackInPlacePayload sn rn dn dst (beginWritePayload exchanged))
            done.trace = alltoallvInPlaceTrace (calls r).words.length sn (fibreRanks T r)
              (T.coords r T.axis) rn dn (T.locals r).planDestination ∧
            (∀ slot < (dstBuf 0).length,
              done.storage[slot]? =
                some ((rankRun T batch calls before r).2.data.storage slot)) ∧
            (∀ slot, (T.destination.layout (T.coords r)).localLen * T.extra ≤ slot →
              (dstBuf (Fin.last (T.source.parts T.axis)))[slot]? = (dstBuf 0)[slot]?) ∧
            (∀ i : Fin (recvLen T.source T.destination T.axis (T.coords r) T.extra),
              ((PeerSlot.peerEquiv (T.source.parts T.axis) T.extra
                (recvSize T.source T.destination T.axis (T.coords r))).symm i).1.val = T.coords r T.axis →
              (recvAfter rSub)[(wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val]? =
                some ((before r).data.receive (wireRecvEquiv T.source T.destination T.axis w (T.coords r) T.extra i).val)))) := by
  let tr : List AlltoallvEvent :=
    if ¬ headersEqual (fun s => (calls s).header) then headerMismatchTrace
    else preflightAgreedTrace (calls r).words.length
  obtain ⟨hprogram, -, hpre, hpay⟩ :=
    setting_run_in_place_state_final (inst := inst) T sem semSub batch calls before r hbounded hplan hbatch hroot hmode hinPlace
      state count sourceMatches hact hstate hs header headerPaired hhLen hhEq hhPairLen
  refine ⟨hprogram, tr, fun hne => ?_, fun heq e herr => ?_, fun hok => ?_, ?_, ?_⟩
  · have hag : rankAgreed T batch calls before r = .error .collectiveDescriptorMismatch := by
      unfold rankAgreed agreement; rw [hmode]; exact ite_eq_left hne
    have hrun := rankRun_error T batch calls before r hag
    have hcache : rankCached T batch calls before r = (before r).cache := by
      unfold rankCached Setting.cached; simp [hne]
    refine ⟨by simp [tr, hne], by simp [tr, hne, headerMismatchTrace_no_local],
      by simpa [tr, hne] using headerMismatchTrace_no_payload, ?_⟩
    change rankRun T batch calls before r = _
    rw [hrun, hcache]
  · exact ⟨by simp [tr, heq],
      by simpa [tr, heq] using preflightAgreedTrace_no_payload (calls r).words.length⟩
  · have hrun1 : (rankRun T batch calls before r).1 = .ok () := congrArg Prod.fst hok
    cases hag : rankAgreed T batch calls before r with
    | error e => rw [rankRun_error T batch calls before r hag] at hrun1; cases hrun1
    | ok v =>
      change (rankRun T batch calls before r).2.cache = _
      rw [rankRun_cache]
      simpa only [hroot] using rankCached_of_agreed_ok T batch calls before r hmode hag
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
    refine ⟨hbw, hcm, fun pack recvBefore dstBuf hrecvLen hrecvBind hdstLen hdstVal hbLen hpeerSteps => ?_⟩
    have hr := hrest pack recvBefore dstBuf hrecvLen hrecvBind hdstLen hdstVal hbLen hpeerSteps
    refine ⟨?_, hr.2.2.2.2.1, hr.2.2.2.2.2.1, hr.2.2.1⟩
    simp [executePayloadExchange, packPayload, exchangePayload, beginWritePayload, unpackInPlacePayload,
      commitPayload, alltoallvInPlaceTrace, hinPlace, hdstIdx, List.append_assoc]

end SettingProgram

end PencilSpec.Impl.Array.Transpose.AlltoallvExecution
