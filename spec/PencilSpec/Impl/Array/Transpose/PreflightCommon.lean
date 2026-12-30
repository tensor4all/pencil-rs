import Aeneas
import PencilSpec.Impl.Array.Transpose.PreflightCounts
import PencilSpec.Impl.Array.ManyStateRefinement

/-! Refinement of `prepare_full`, `prepare_common`, `prepare_execution` and `prepare_in_place` of
`transpose.rs` to `TransposePreflight.{prepareFull, prepareCommon, cacheAfter, prepareViews,
prepareInPlace}` through their kernels: `cache_hit`, `ensure_workspace`, `exchange_requirements`,
`fill_exchange_counts`, `check_peer_regions` and the layout gates `views_gate` and `in_place_gate`,
composed as the wrappers do with the reset's allocation; and `intersect_ranges` against the
normalized `Region.inter`. -/
namespace PencilSpec.Impl.Array.Transpose.PreflightCommon

open Aeneas Aeneas.Std Result
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Algorithm.Array.TransposePreflight
open Transpose.Regions Transpose.Shared Transpose.RegionBounds
open Transpose.PreflightCounts

/-! ## `check_peer_regions` -/

/-- `s[a..b]`, as `core::slice::index` returns it. -/
def sub (s : Slice AxisRange) (a b : ℕ) : Slice AxisRange :=
  Slice.from (s.val.slice a b) (le_trans (s.val.slice_length_le a b) (slice_len_le_max s))

private lemma range_index_eq (s : Slice AxisRange) (a b : Std.Usize) (hab : a.val ≤ b.val)
    (hb : b.val ≤ s.length) :
    core.slice.index.Slice.index (core.slice.index.SliceIndexRangeUsizeSlice AxisRange) s
      { start := a, «end» := b } = ok (sub s a.val b.val) := by
  rw [Slice.index_SliceIndexRangeUsizeSliceInst]
  simp only [core.slice.index.SliceIndexRangeUsizeSlice.index]
  rw [ite_eq_left ⟨by scalar_tac, hb⟩]
  rfl

lemma region_spatial_len_total (region : Slice AxisRange) :
    ∃ r, region_spatial_len region = ok r := by
  unfold region_spatial_len
  rw [pb_region_has_zero_spec]
  unfold pb_hz
  split_ifs with hinv
  · exact ⟨.Err .PreparationFailed, by simp⟩
  · simp only [List.drop_zero, Bool.not_eq_true, List.any_eq_false, decide_eq_true_eq,
      not_lt] at hinv
    obtain ⟨r, hr, -⟩ := wp_spec_to_exists (pb_product_spec region fun a ha => by
      rw [starts_get _ _ ha, ends_get _ _ ha]
      exact hinv _ (List.getElem_mem ha))
    cases h : false || (region.val.drop 0).any (fun x => decide (x.«end».val = x.start.val))
    · exact ⟨r, by simp only [bind_ok]; simpa [h] using hr⟩
    · exact ⟨.Ok 0#usize, by simp⟩

/-- What `peer_regions_ok` accepts: both regions have the segment's spatial lengths
(`region_spatial_len`, refined to `Region.size` by `region_spatial_len_refines_spec`) and
`validate_region_offsets` (refined by `validate_region_offsets_refines_spec` and `_complete`)
accepts the send region in the source layout and the receive region in the destination layout. -/
def RegionPairOk (seg : PeerSegment) (send recv sr dr : Slice AxisRange)
    (ssm sp dsm dp : Slice Std.Usize) (sll sl dll dl ec : Std.Usize) : Prop :=
  region_spatial_len send = ok (.Ok seg.send_len) ∧
  region_spatial_len recv = ok (.Ok seg.receive_len) ∧
  validate_region_offsets sr ssm sp sll sl send ec = ok (.Ok ()) ∧
  validate_region_offsets dr dsm dp dll dl recv ec = ok (.Ok ())

lemma peer_regions_ok_spec (seg : PeerSegment) (send recv sr dr : Slice AxisRange)
    (ssm sp dsm dp : Slice Std.Usize) (sll sl dll dl ec : Std.Usize) :
    ∃ b, peer_regions_ok seg send recv sr ssm sp sll sl dr dsm dp dll dl ec = ok b ∧
      (b = true ↔ RegionPairOk seg send recv sr dr ssm sp dsm dp sll sl dll dl ec) := by
  obtain ⟨r1, h1⟩ := region_spatial_len_total send
  obtain ⟨r2, h2⟩ := region_spatial_len_total recv
  obtain ⟨v1, hv1, -⟩ := validate_region_offsets_total sr ssm sp sll sl send ec
  obtain ⟨v2, hv2, -⟩ := validate_region_offsets_total dr dsm dp dll dl recv ec
  unfold peer_regions_ok RegionPairOk
  cases r1 <;> cases r2 <;> cases v1 <;> cases v2 <;> simp [h1, h2, hv1, hv2]
  split_ifs <;> simp_all [UScalar.eq_equiv]

lemma peer_regions_ok_total (seg : PeerSegment) (send recv sr dr : Slice AxisRange)
    (ssm sp dsm dp : Slice Std.Usize) (sll sl dll dl ec : Std.Usize) :
    ∃ b, peer_regions_ok seg send recv sr ssm sp sll sl dr dsm dp dll dl ec = ok b :=
  let ⟨b, hb, _⟩ := peer_regions_ok_spec seg send recv sr dr ssm sp dsm dp sll sl dll dl ec
  ⟨b, hb⟩

open Classical in
/-- Peer `i`'s region verdict in `check_peer_regions`: `RegionPairOk` on its `n`-axis send and
receive regions. -/
noncomputable def regionsOkAt (segs : Slice PeerSegment) (send recv sr dr : Slice AxisRange)
    (ssm sp dsm dp : Slice Std.Usize) (sll sl dll dl ec : Std.Usize) (n i : ℕ) : Bool :=
  decide (∃ h : i < segs.length, RegionPairOk (segs.val[i]'h) (sub send (i * n) (i * n + n))
    (sub recv (i * n) (i * n + n)) sr dr ssm sp dsm dp sll sl dll dl ec)

theorem check_peer_regions_spec (segs : Slice PeerSegment) (send recv sr dr : Slice AxisRange)
    (ssm sp dsm dp : Slice Std.Usize) (sll sl dll dl ec : Std.Usize)
    (hd : dr.length = sr.length) (hs : send.length = segs.length * sr.length)
    (hr : recv.length = segs.length * sr.length) :
    check_peer_regions segs send recv sr ssm sp sll sl dr dsm dp dll dl ec = ok
      (if ∀ i < segs.length, regionsOkAt segs send recv sr dr ssm sp dsm dp sll sl dll dl ec
          sr.length i = true then .Ok () else .Err .PreparationFailed) := by
  apply eq_ok_of_spec
  have hmul : segs.length * sr.length ≤ Usize.max := by rw [← hs]; exact slice_len_le_max send
  unfold check_peer_regions
  have hc := Usize.checked_mul_bv_spec (Slice.len segs) (Slice.len sr)
  cases hm : Usize.checked_mul (Slice.len segs) (Slice.len sr) <;> rw [hm] at hc
  · simp [Slice.length] at hc hmul; omega
  rename_i axes
  have ha : axes.val = segs.length * sr.length := by simpa [Slice.length] using hc.2.1
  have n1 : (Slice.len send != axes) = false := usize_bne_false (by
    rw [ha, ← hs]; rfl)
  have n2 : (Slice.len recv != axes) = false := usize_bne_false (by
    rw [ha, ← hr]; rfl)
  have n3 : (Slice.len dr != Slice.len sr) = false := usize_bne_false (by
    show dr.length = sr.length; exact hd)
  simp only [lift, bind_ok]
  rw [hm]
  simp only [n1, n2, n3, Bool.false_eq_true, ite_false]
  have hn : (Slice.len sr).val = sr.length := Slice.len_val sr
  wp_slice_loop' check_peer_regions_loop body check_peer_regions_loop.body
    measure (fun st : Std.Usize × Std.Usize => segs.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize => st.2.val ≤ segs.length ∧
      st.1.val = st.2.val * sr.length ∧
      ∀ j < st.2.val, regionsOkAt segs send recv sr dr ssm sp dsm dp sll sl dll dl ec sr.length j =
        true)
    as ⟨at', i⟩ ⟨hi, hat, hok⟩ if hlt | hge
  · have hnext : at'.val + (Slice.len sr).val ≤ Usize.max := by
      rw [hat, hn]
      have : (i.val + 1) * sr.length ≤ segs.length * sr.length :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    wp_bind (Usize.add_spec hnext) as next hnextv
    wp_idx segs i as x rfl
    have hrange : next.val ≤ send.length ∧ next.val ≤ recv.length := by
      have : (i.val + 1) * sr.length ≤ segs.length * sr.length :=
        Nat.mul_le_mul_right _ (by omega)
      rw [Nat.add_mul, Nat.one_mul] at this
      rw [hnextv, hat, hn, hs, hr]; exact ⟨by omega, by omega⟩
    rw [range_index_eq send at' next (by omega) hrange.1,
      range_index_eq recv at' next (by omega) hrange.2]
    simp only [bind_ok]
    obtain ⟨b, hb, hbiff⟩ := peer_regions_ok_spec segs.val[i.val] (sub send at'.val next.val)
      (sub recv at'.val next.val) sr dr ssm sp dsm dp sll sl dll dl ec
    rw [hb]
    simp only [bind_ok]
    have hsub : next.val = at'.val + sr.length := by rw [hnextv, hn]
    have hverdict : regionsOkAt segs send recv sr dr ssm sp dsm dp sll sl dll dl ec sr.length
        i.val = b := by
      unfold regionsOkAt
      rw [← hat, ← hsub]
      cases b
      · simp only [decide_eq_false_iff_not, not_exists]
        intro h hh; exact absurd (hbiff.2 hh) (by simp)
      · simp only [decide_eq_true_eq]; exact ⟨hlt, hbiff.1 rfl⟩
    cases b
    · simp only [Bool.false_eq_true, ite_false, WP.spec_ok]
      rw [ite_eq_right]
      exact fun h => by rw [h i.val hlt] at hverdict; cases hverdict
    · simp only [ite_true]
      wp_step_i segs i as j hj
      simp only [WP.spec_ok]
      refine ⟨⟨by omega, by rw [hsub, hj, hat, Nat.add_mul, Nat.one_mul], fun k hk => ?_⟩, by omega⟩
      by_cases hki : k = i.val
      · rw [hki]; exact hverdict
      · exact hok k (by omega)
  · simp only [WP.spec_ok]
    rw [ite_eq_left fun k hk => hok k (by omega)]
  · exact ⟨by simp, by simp, fun j hj => absurd hj (by simp)⟩

/-! ## The layout gates -/

theorem same_extents_eq (a b : Slice Std.Usize) :
    same_extents a b = ok (decide (vals a = vals b)) := by
  unfold same_extents
  by_cases hl : a.length = b.length
  swap
  · rw [ite_eq_left (slice_len_ne_true hl)]
    congr 1
    have hne : ¬ vals a = vals b := fun h =>
      hl (by simpa [vals, Slice.length] using congrArg List.length h)
    exact (decide_eq_false hne).symm
  simp only [slice_len_eq_false hl, Bool.false_eq_true, ite_false]
  have hall : vals a = vals b ↔ ∀ k < a.length, (vals a)[k]! = (vals b)[k]! := by
    constructor
    · intro h k _; rw [h]
    · intro h
      apply List.ext_getElem (by simpa [vals, Slice.length] using hl)
      intro k h1 h2
      have := h k (by simpa [vals, Slice.length] using h1)
      rwa [List.getElem!_eq_getElem?_getD, List.getElem!_eq_getElem?_getD,
        List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2] at this
  rw [show decide (vals a = vals b) = decide (∀ k < a.length, (vals a)[k]! = (vals b)[k]!) from
    decide_eq_decide.mpr hall]
  apply eq_ok_of_spec
  wp_slice_loop' same_extents_loop body same_extents_loop.body
    measure (fun st : Bool × Std.Usize => a.length - st.2.val)
    inv (fun st : Bool × Std.Usize => st.2.val ≤ a.length ∧
      st.1 = decide (∀ k < st.2.val, (vals a)[k]! = (vals b)[k]!))
    as ⟨same, i⟩ ⟨hi, hsame⟩ if hlt | hge
  · wp_idx a i as x rfl
    wp_idx b i as y rfl
    have ha := vals_get a i.val hlt
    have hb := vals_get b i.val (by omega)
    wp_bind (ite_spec _ _ _) as s1 rfl
    wp_bind (add_one_spec a i hlt) => j hj
    simp only [WP.spec_ok]
    refine ⟨⟨by omega, ?_⟩, by omega⟩
    rw [hj, hsame]
    by_cases he : (a.val[i.val]).val = (b.val[i.val]'(by simp [Slice.length] at hl hlt ⊢; omega)).val
    · have : (a.val[i.val] != b.val[i.val]'(by simp [Slice.length] at hl hlt ⊢; omega)) = false := by
        simp [UScalar.eq_of_val_eq he]
      simp only [this, Bool.false_eq_true, ite_false]
      congr 1
      refine propext ⟨fun h k hk => ?_, fun h k hk => h k (by omega)⟩
      by_cases hki : k = i.val
      · subst hki; rw [ha, hb, he]
      · exact h k (by omega)
    · have : (a.val[i.val] != b.val[i.val]'(by simp [Slice.length] at hl hlt ⊢; omega)) = true := by
        simp only [bne_iff_ne, ne_eq]; exact fun h => he (by rw [h])
      simp only [this, ite_true]
      symm
      simp only [decide_eq_false_iff_not, not_forall]
      exact ⟨i.val, by omega, by rw [ha, hb]; exact_mod_cast he⟩
  · simp only [WP.spec_ok]
    rw [hsame]
    congr 1
    exact propext ⟨fun h k hk => h k (by omega), fun h k hk => h k (by omega)⟩
  · exact ⟨by simp, by simp⟩

theorem views_gate_eq (sm dm : Bool) (se de : Slice Std.Usize) :
    views_gate sm dm se de = ok (if !sm then .Err .SourceLayoutMismatch
      else if !dm then .Err .DestinationLayoutMismatch
      else if vals se ≠ vals de then .Err .ExtraShapeMismatch else .Ok ()) := by
  unfold views_gate
  cases sm <;> cases dm <;> simp only [same_extents_eq, bind_ok] <;> try rfl
  by_cases h : vals se = vals de <;> simp [h]

theorem in_place_gate_eq (sm reg : Bool) :
    in_place_gate sm reg = ok (if !sm then .Err .SourceLayoutMismatch
      else if !reg then .Err .DestinationLayoutMismatch else .Ok ()) := by
  unfold in_place_gate
  cases sm <;> cases reg <;> rfl

/-! ## `prepare_common` -/

/-- `prepare_full` after its `exchange_requirements` returned `r` and the reset allocated: the
results of `fill_exchange_counts` and `check_peer_regions`, and `validated` of the counts
afterwards (the reset cleared it; a full pass stores the key). -/
def fullTail (key : ExchangeKey) (r : ExchangeRequirements)
    (counts regions : core.result.Result Unit TransposeKernelError) :
    core.result.Result ExchangeRequirements TransposeKernelError × Option ExchangeKey :=
  match counts with
  | .Err e => (.Err e, none)
  | .Ok () => match regions with
    | .Err e => (.Err e, none)
    | .Ok () => (.Ok r, some key)

/-- `prepare_full` over the results of its kernels and of the reset's allocation: its result and
`validated` afterwards. An error of `exchange_requirements` keeps the key; the reset clears it. -/
def fullRust (cached : Option ExchangeKey) (key : ExchangeKey) (allocates : Bool)
    (req : core.result.Result ExchangeRequirements TransposeKernelError)
    (counts regions : core.result.Result Unit TransposeKernelError) :
    core.result.Result ExchangeRequirements TransposeKernelError × Option ExchangeKey :=
  match req with
  | .Err e => (.Err e, cached)
  | .Ok r => if !allocates then (.Err .PreparationFailed, none) else fullTail key r counts regions

/-- `validated` after `prepare_full` in the model: an error of the requirements or of their
workspace check keeps the cached key, the other errors of `prepareFull` clear it, and a pass stores
the key. On a miss it is `cacheAfter`. -/
def fullKey (c : Common) : Option (ℕ × ℕ × ℕ) :=
  match requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
  | none => c.cached
  | some req =>
    match ensureWorkspace req c.workspace with
    | .error _ => c.cached
    | .ok _ => match prepareFull c with
      | .error _ => none
      | .ok _ => some (c.batch, c.sourceLen, c.destinationLen)

lemma cacheAfter_miss (c : Common) (h : c.cached ≠ some (c.batch, c.sourceLen, c.destinationLen)) :
    cacheAfter c = fullKey c := by
  unfold cacheAfter fullKey
  rw [ite_eq_right h]
  cases requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
  | none => rfl
  | some req =>
    dsimp only
    cases ensureWorkspace req c.workspace with
    | error _ => rfl
    | ok _ => dsimp only; cases prepareFull c <;> rfl

/-- The requirements `fill_exchange_counts` receives: those of a successful
`exchange_requirements`. -/
def reqOf : core.result.Result ExchangeRequirements TransposeKernelError → ExchangeRequirements
  | .Ok r => r
  | .Err _ => ⟨0#usize, 0#usize⟩

/-- The model peers of a plan: each segment, with the verdict of its region checks. -/
noncomputable def peersOf (segs : Slice PeerSegment) (ok' : ℕ → Bool) : List PlanPeerDescriptor :=
  List.ofFn fun i : Fin segs.val.length => peerModel (ok' i.val) segs.val[i.val]

lemma peersOf_seg (segs : Slice PeerSegment) (ok' : ℕ → Bool) :
    (peersOf segs ok').map (·.seg) = segs.val.map segModel := by
  apply List.ext_getElem (by simp [peersOf])
  intro i h1 h2
  simp [peersOf, peerModel]

lemma peersOf_length (segs : Slice PeerSegment) (ok' : ℕ → Bool) :
    (peersOf segs ok').length = segs.length := by simp [peersOf, Slice.length]

lemma peerChecks_ok_irrel (usizeMax cmax : ℕ) (mode : TransportMode) (extent batch count : ℕ)
    (req : ℕ × ℕ) (s : PeerSegment) (a b : Bool) :
    peerChecks usizeMax cmax mode extent batch count req (peerModel a s) =
      peerChecks usizeMax cmax mode extent batch count req (peerModel b s) := rfl

lemma peersOf_firstFailure (segs : Slice PeerSegment) (ok' : ℕ → Bool) (usizeMax cmax : ℕ)
    (mode : TransportMode) (extent batch : ℕ) (req : ℕ × ℕ) :
    (peersOf segs ok').findSome? (fun p => match peerChecks usizeMax cmax mode extent batch
        (peersOf segs ok').length req p with
      | .error e => some e
      | .ok _ => none) =
      firstFailure segs.val (fun s => peerChecks usizeMax cmax mode extent batch segs.length req
        (peerModel false s)) := by
  rw [peersOf_length]
  unfold firstFailure peersOf
  rw [List.ofFn_eq_map, List.findSome?_map]
  conv_rhs => rw [← List.map_getElem_finRange segs.val, List.findSome?_map]
  rfl

lemma peersOf_regions (segs : Slice PeerSegment) (ok' : ℕ → Bool) :
    (∃ p ∈ peersOf segs ok', p.regionBoundsOk = false) ↔ ¬ ∀ i < segs.length, ok' i = true := by
  simp only [peersOf, List.mem_ofFn, not_forall, Bool.not_eq_true]
  constructor
  · rintro ⟨p, ⟨i, rfl⟩, hp⟩; exact ⟨i.val, by simp [Slice.length], hp⟩
  · rintro ⟨i, hi, hp⟩; exact ⟨_, ⟨⟨i, by simpa [Slice.length] using hi⟩, rfl⟩, hp⟩

lemma peersOf_sum (segs : Slice PeerSegment) (ok' : ℕ → Bool) (f : PeerSpatialSegment → ℕ) :
    ((peersOf segs ok').map fun p => f p.seg).sum = (segs.val.map fun s => f (segModel s)).sum := by
  have := congrArg (List.map f) (peersOf_seg segs ok')
  simp only [List.map_map] at this
  simpa [Function.comp_def] using congrArg List.sum this

/-- The arguments of one `prepare_common` call and of its kernels: the plan's peer table and
layouts, the cached key and the call's key and workspace lengths. `cached` is `validated` of the
`ExchangeCounts` the call took from the plan's slot (the empty default in a call nested in another
execution of the same plan), not necessarily the key the plan keeps afterwards. -/
structure CommonCall where
  segs : Slice PeerSegment
  send : Slice AxisRange
  recv : Slice AxisRange
  sourceRanges : Slice AxisRange
  sourceShape : Slice Std.Usize
  sourcePerm : Slice Std.Usize
  sourceLocalLen : Std.Usize
  destinationRanges : Slice AxisRange
  destinationShape : Slice Std.Usize
  destinationPerm : Slice Std.Usize
  destinationLocalLen : Std.Usize
  extent : Std.Usize
  selfIndex : Std.Usize
  chk : Bool
  cmax : Std.Usize
  cached : Option ExchangeKey
  key : ExchangeKey
  wsSend : Std.Usize
  wsRecv : Std.Usize
  allocates : Bool

namespace CommonCall

/-- Peer `i`'s region verdict in this call. -/
noncomputable def regionOk (a : CommonCall) (i : ℕ) : Bool :=
  regionsOkAt a.segs a.send a.recv a.sourceRanges a.destinationRanges a.sourceShape a.sourcePerm
    a.destinationShape a.destinationPerm a.sourceLocalLen a.key.source_len a.destinationLocalLen
    a.key.destination_len a.key.extra_count a.sourceRanges.length i

/-- The `TransposePreflight.Common` of the call. -/
noncomputable def common (a : CommonCall) : Common where
  usizeMax := Usize.max
  countMax := a.cmax.val
  mode := modeOf a.chk
  peers := peersOf a.segs a.regionOk
  extent := a.extent.val
  batch := a.key.extra_count.val
  sourceLen := a.key.source_len.val
  destinationLen := a.key.destination_len.val
  cached := a.cached.map keyModel
  workspace := ⟨a.wsSend.val, 0, a.wsRecv.val, 0⟩
  allocates := a.allocates

/-- What a constructed plan gives every call: distinct ranks, a self peer, MPI count limits within
`i32`, and `n`-axis regions per peer. -/
structure Valid (a : CommonCall) : Prop where
  cmax : a.cmax.val ≤ 2147483647
  ranks : (a.segs.val.map (·.rank.val)).Nodup
  self : a.selfIndex.val < a.segs.length
  layouts : a.destinationRanges.length = a.sourceRanges.length
  send : a.send.length = a.segs.length * a.sourceRanges.length
  recv : a.recv.length = a.segs.length * a.sourceRanges.length

/-- The count vectors as `ExchangeCounts::reset` leaves them for `fill_exchange_counts`: one count
per peer, and one displacement per peer for Alltoallv or none. Only a miss whose reset allocated
reaches them. -/
structure ResetCounts (a : CommonCall) (sc sd rc rd : Slice Std.I32) : Prop where
  sc : sc.length = a.segs.length
  rc : rc.length = a.segs.length
  sd : sd.length = if a.chk then a.segs.length else 0
  rd : rd.length = if a.chk then a.segs.length else 0

/-- Zero vectors of the reset's lengths, for the stages a proof does not follow. -/
lemma resetCounts_exist (a : CommonCall) : ∃ sc sd rc rd, a.ResetCounts sc sd rc rd := by
  have hmax := slice_len_le_max a.segs
  have hd : (if a.chk then a.segs.length else 0) ≤ Usize.max := by split <;> omega
  let n := if a.chk then a.segs.length else 0
  exact ⟨Slice.from (List.replicate a.segs.length 0#i32) (by simpa only [List.length_replicate]),
    Slice.from (List.replicate n 0#i32) (by simpa only [List.length_replicate]),
    Slice.from (List.replicate a.segs.length 0#i32) (by simpa only [List.length_replicate]),
    Slice.from (List.replicate n 0#i32) (by simpa only [List.length_replicate]),
    ⟨by simp [Slice.length], by simp [Slice.length], by simp [Slice.length, n],
      by simp [Slice.length, n]⟩⟩

end CommonCall

private theorem full_run (a : CommonCall) (v : a.Valid) (sc sd rc rd : Slice Std.I32)
    (hr : a.ResetCounts sc sd rc rd) :
    ∃ r1 r2 r3,
      exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax (reqOf r1).send_len
        (reqOf r1).receive_len a.selfIndex sc sd rc rd = ok r2 ∧
      check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
        a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
        a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
      resModel (fun r => (r.send_len.val, r.receive_len.val))
          (fullRust a.cached a.key a.allocates r1 r2.1 r3).1 = some (prepareFull a.common) ∧
      (fullRust a.cached a.key a.allocates r1 r2.1 r3).2.map keyModel = fullKey a.common := by
  have hpeers : a.common.peers.map (·.seg) = a.segs.val.map segModel := peersOf_seg _ _
  obtain ⟨r1, h1, m1⟩ := exchange_requirements_spec a.key a.segs a.chk a.cmax a.wsSend a.wsRecv
    a.common rfl rfl rfl hpeers rfl rfl rfl
  obtain ⟨res, sc', sd', rc', rd', h2, m2⟩ := fill_exchange_counts_spec a.segs a.key a.extent a.cmax
    (reqOf r1).send_len (reqOf r1).receive_len a.selfIndex a.chk sc sd rc rd hr.sc hr.rc hr.sd
    hr.rd v.self v.cmax v.ranks
  have h3 := check_peer_regions_spec a.segs a.send a.recv a.sourceRanges a.destinationRanges
    a.sourceShape a.sourcePerm a.destinationShape a.destinationPerm a.sourceLocalLen
    a.key.source_len a.destinationLocalLen a.key.destination_len a.key.extra_count v.layouts v.send
    v.recv
  refine ⟨r1, (res, sc', sd', rc', rd'), _, h1, h2, h3, ?_⟩
  -- The model's stages over this call.
  have hfirst := peersOf_firstFailure a.segs a.regionOk Usize.max a.cmax.val (modeOf a.chk)
    a.extent.val a.key.extra_count.val
  have hregions := peersOf_regions a.segs a.regionOk
  have hsend := peersOf_sum a.segs a.regionOk (fun g => g.sendSpatialLen * a.key.extra_count.val)
  have hrecv := peersOf_sum a.segs a.regionOk (fun g => g.recvSpatialLen * a.key.extra_count.val)
  simp only [segModel] at hsend hrecv
  set c := a.common with hc
  have cmax : c.countMax = a.cmax.val := rfl
  have cmode : c.mode = modeOf a.chk := rfl
  have cpeers : c.peers = peersOf a.segs a.regionOk := rfl
  have cbatch : c.batch = a.key.extra_count.val := rfl
  have csrc : c.sourceLen = a.key.source_len.val := rfl
  have cdst : c.destinationLen = a.key.destination_len.val := rfl
  have ccache : c.cached = a.cached.map keyModel := rfl
  have cext : c.extent = a.extent.val := rfl
  have calloc : c.allocates = a.allocates := rfl
  have cmaxu : c.usizeMax = Usize.max := rfl
  clear_value c
  have full_eq : ∀ req, requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch =
      some req → ensureWorkspace req c.workspace = .ok () →
      prepareFull c = if !c.allocates then .error .preparationFailed
        else match firstFailure a.segs.val (fun s => peerChecks Usize.max a.cmax.val (modeOf a.chk)
            a.extent.val a.key.extra_count.val a.segs.length req (peerModel false s)) with
          | some e => .error e
          | none => if req.1 ≠ c.sourceLen ∨ req.2 ≠ c.destinationLen then .error .preparationFailed
            else if (a.segs.val.map fun s => s.send_len.val * a.key.extra_count.val).sum ≠
                c.sourceLen ∨ (a.segs.val.map fun s => s.receive_len.val * a.key.extra_count.val).sum ≠
                c.destinationLen then .error .preparationFailed
            else if ¬ ∀ i < a.segs.length, a.regionOk i = true then .error .preparationFailed
            else .ok req := by
    intro req hq hw
    unfold prepareFull
    rw [hq]
    simp only [hw, Except.bind]
    rw [cpeers, cmaxu, cmax, cmode, cext, cbatch, hsend, hrecv]
    simp only [hregions]
    have key := hfirst req
    split
    · rfl
    · split
      · rename_i e heq
        rw [show firstFailure a.segs.val (fun s => peerChecks Usize.max a.cmax.val (modeOf a.chk)
          a.extent.val a.key.extra_count.val a.segs.length req (peerModel false s)) = some e from
          key.symm.trans heq]
      · rename_i heq
        rw [show firstFailure a.segs.val (fun s => peerChecks Usize.max a.cmax.val (modeOf a.chk)
          a.extent.val a.key.extra_count.val a.segs.length req (peerModel false s)) = none from
          key.symm.trans heq]
  cases r1 with
  | Err e =>
    have hE : ∃ E, errModel e = some E ∧ requirementsModel c = .error E := by
      simp only [resModel] at m1
      cases he : errModel e <;> rw [he] at m1 <;> simp at m1
      exact ⟨_, rfl, m1.symm⟩
    obtain ⟨E, he, hm⟩ := hE
    unfold requirementsModel at hm
    have hfull : prepareFull c = .error E := by
      unfold prepareFull
      cases hq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch <;>
        rw [hq] at hm
      · exact hm
      · simp only [Except.map] at hm; split at hm <;> simp_all [Except.bind]
    refine ⟨by simp [fullRust, resModel, he, hfull], ?_⟩
    simp only [fullRust]
    rw [← ccache]
    unfold fullKey
    cases hq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
    | none => rfl
    | some req =>
      rw [hq] at hm
      dsimp only
      cases hw : ensureWorkspace req c.workspace with
      | error _ => rfl
      | ok _ => simp [hw, Except.map] at hm
  | Ok r =>
    have hok : requirementsModel c = .ok (r.send_len.val, r.receive_len.val) := by
      simpa [resModel] using m1.symm
    unfold requirementsModel at hok
    cases hq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
    | none => simp only [hq] at hok; cases hok
    | some req =>
      simp only [hq] at hok
      cases hw : ensureWorkspace req c.workspace with
      | error _ => simp [hw, Except.map] at hok
      | ok u =>
        simp only [hw, Except.map, Except.ok.injEq] at hok
        have hf := full_eq req hq (by rw [hw])
        unfold fullKey
        simp only [hq, hw]
        rw [hf]
        simp only [reqOf] at m2
        unfold countsModel at m2
        rw [← hok] at m2
        have hreg : (if ∀ i < a.segs.length, regionsOkAt a.segs a.send a.recv a.sourceRanges
            a.destinationRanges a.sourceShape a.sourcePerm a.destinationShape a.destinationPerm
            a.sourceLocalLen a.key.source_len a.destinationLocalLen a.key.destination_len
            a.key.extra_count a.sourceRanges.length i = true then
            (core.result.Result.Ok () : core.result.Result Unit TransposeKernelError)
          else .Err .PreparationFailed) =
          if ∀ i < a.segs.length, a.regionOk i = true then .Ok () else .Err .PreparationFailed :=
          rfl
        rw [hreg]
        rw [calloc]
        cases halloc : a.allocates
        · simp [fullRust, resModel, errModel]
        simp only [Bool.not_true, Bool.false_eq_true, ite_false]
        cases hff : firstFailure a.segs.val (fun s => peerChecks Usize.max a.cmax.val
            (modeOf a.chk) a.extent.val a.key.extra_count.val a.segs.length req
            (peerModel false s)) with
        | some e =>
          rw [hff] at m2
          cases res with
          | Ok _ => simp [resModel] at m2
          | Err e' =>
            have he' : errModel e' = some e := by simpa [resModel] using m2
            simp [fullRust, fullTail, resModel, he']
        | none =>
          rw [hff] at m2
          simp only at m2
          by_cases q1 : req.1 ≠ c.sourceLen ∨ req.2 ≠ c.destinationLen
          · rw [ite_eq_left (by rw [csrc, cdst] at q1; exact q1)] at m2
            rw [ite_eq_left q1]
            cases res with
            | Ok _ => simp [resModel] at m2
            | Err e' =>
              have he' : errModel e' = some .preparationFailed := by simpa [resModel] using m2
              simp [fullRust, fullTail, resModel, he']
          rw [ite_eq_right (by rw [csrc, cdst] at q1; exact q1)] at m2
          rw [ite_eq_right q1]
          by_cases q2 : (a.segs.val.map fun s => s.send_len.val * a.key.extra_count.val).sum ≠
              c.sourceLen ∨ (a.segs.val.map fun s => s.receive_len.val * a.key.extra_count.val).sum ≠
              c.destinationLen
          · rw [ite_eq_left (by rw [csrc, cdst] at q2; exact q2)] at m2
            rw [ite_eq_left q2]
            cases res with
            | Ok _ => simp [resModel] at m2
            | Err e' =>
              have he' : errModel e' = some .preparationFailed := by simpa [resModel] using m2
              simp [fullRust, fullTail, resModel, he']
          rw [ite_eq_right (by rw [csrc, cdst] at q2; exact q2)] at m2
          rw [ite_eq_right q2]
          cases res with
          | Err e' => cases e' <;> simp [resModel, errModel] at m2
          | Ok _ =>
            by_cases q3 : ∀ i < a.segs.val.length, a.regionOk i = true
            · have e1 : (∀ i < a.segs.val.length, a.regionOk i = true) = True :=
                propext ⟨fun _ => trivial, fun _ => q3⟩
              simp [Slice.length, fullRust, fullTail, resModel, e1, hok, keyModel, cbatch, csrc,
                cdst]
            · have e1 : (∀ i < a.segs.val.length, a.regionOk i = true) = False :=
                propext ⟨q3, False.elim⟩
              simp [Slice.length, fullRust, fullTail, resModel, e1, errModel]

/-- `prepare_full`, which ignores the cached key: `exchange_requirements`, the reset's allocation,
then `fill_exchange_counts` on the reset vectors and `check_peer_regions`. -/
theorem prepare_full_spec (a : CommonCall) (v : a.Valid) :
    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      (∀ e, r1 = .Err e →
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
          some (prepareFull a.common)) ∧
      (∀ r, r1 = .Ok r → a.allocates = false →
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
          (.Err .PreparationFailed) = some (prepareFull a.common)) ∧
      (∀ r, r1 = .Ok r → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd → ∃ r2 r3,
        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r.send_len r.receive_len a.selfIndex
          sc sd rc rd = ok r2 ∧
        check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
          a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
          a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
          (fullTail a.key r r2.1 r3).1 = some (prepareFull a.common)) := by
  obtain ⟨sc0, sd0, rc0, rd0, h0⟩ := a.resetCounts_exist
  obtain ⟨r1, r2, r3, h1, -, -, m, -⟩ := full_run a v sc0 sd0 rc0 rd0 h0
  refine ⟨r1, h1, ?_, ?_, ?_⟩
  · rintro e rfl
    exact m
  · rintro r rfl halloc
    simpa [fullRust, halloc] using m
  · rintro r rfl halloc sc sd rc rd hr
    obtain ⟨r1', r2', r3', h1', h2', h3', m', -⟩ := full_run a v sc sd rc rd hr
    rw [h1] at h1'
    obtain rfl := Result.ok_injective h1'
    simp only [fullRust, halloc, Bool.not_true, Bool.false_eq_true, ite_false] at m'
    exact ⟨r2', r3', h2', h3', m'⟩

/-- The outcome of `prepare_common` stage by stage, for a model result `T` and key `K`: the
continuation after each stage is required only where Rust reaches it. -/
def CommonOutcome (a : CommonCall) (T : Except TransposePreflightError (ℕ × ℕ))
    (K : Option (ℕ × ℕ × ℕ)) : Prop :=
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
      (∀ r, r1 = .Ok r → a.allocates = false →
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
          (.Err .PreparationFailed) = some T ∧ K = none) ∧
      (∀ r, r1 = .Ok r → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd → ∃ r2 r3,
        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r.send_len r.receive_len a.selfIndex
          sc sd rc rd = ok r2 ∧
        check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
          a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
          a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
          (fullTail a.key r r2.1 r3).1 = some T ∧ (fullTail a.key r r2.1 r3).2.map keyModel = K))

theorem prepare_common_spec (a : CommonCall) (v : a.Valid) :
    CommonOutcome a (prepareCommon a.common) (cacheAfter a.common) := by
  refine ⟨_, cache_hit_eq a.cached a.key, fun hh => ?_, fun hh => ?_⟩
  · have hit : a.common.cached = some (a.common.batch, a.common.sourceLen,
        a.common.destinationLen) := of_decide_eq_true hh
    obtain ⟨w, hw, hm⟩ := ensure_workspace_spec a.key.source_len a.wsSend a.key.destination_len
      a.wsRecv a.common.workspace rfl rfl
    refine ⟨w, hw, ?_, ?_⟩
    · unfold prepareCommon
      rw [ite_eq_left hit]
      have hm' : resModel (fun _ : Unit => ()) w = some (ensureWorkspace
          (a.common.sourceLen, a.common.destinationLen) a.common.workspace) := hm
      cases w with
      | Ok u =>
        have he : ensureWorkspace (a.common.sourceLen, a.common.destinationLen)
            a.common.workspace = .ok () := by simpa [resModel] using hm'.symm
        rw [he]
        rfl
      | Err e =>
        simp only [resModel] at hm' ⊢
        cases he : errModel e with
        | none => rw [he] at hm'; cases hm'
        | some E =>
          rw [he] at hm'
          simp only [Option.map_some, Option.some.injEq] at hm'
          rw [← hm']
          rfl
    · unfold cacheAfter
      rw [ite_eq_left hit]
      rfl
  · have miss : a.common.cached ≠ some (a.common.batch, a.common.sourceLen,
        a.common.destinationLen) := of_decide_eq_false hh
    have hT : prepareCommon a.common = prepareFull a.common := by
      unfold prepareCommon
      rw [ite_eq_right miss]
    rw [hT, cacheAfter_miss _ miss]
    obtain ⟨sc0, sd0, rc0, rd0, h0⟩ := a.resetCounts_exist
    obtain ⟨r1, r2, r3, h1, -, -, m, k⟩ := full_run a v sc0 sd0 rc0 rd0 h0
    refine ⟨r1, h1, ?_, ?_, ?_⟩
    · rintro e rfl
      exact ⟨m, k⟩
    · rintro r rfl halloc
      simp only [fullRust, halloc, Bool.not_false, ite_true] at m k
      exact ⟨m, k.symm⟩
    · rintro r rfl halloc sc sd rc rd hr
      obtain ⟨r1', r2', r3', h1', h2', h3', m', k'⟩ := full_run a v sc sd rc rd hr
      rw [h1] at h1'
      obtain rfl := Result.ok_injective h1'
      simp only [fullRust, halloc, Bool.not_true, Bool.false_eq_true, ite_false] at m' k'
      exact ⟨r2', r3', h2', h3', m', k'⟩

private lemma outcome_congr {a : CommonCall} {T T' : Except TransposePreflightError (ℕ × ℕ)}
    {K : Option (ℕ × ℕ × ℕ)} (h : T = T') (o : CommonOutcome a T K) : CommonOutcome a T' K :=
  h ▸ o

/-! ## Coverage finals (#445, 6b) -/

/-- `prepare_full`: `exchange_requirements`, the reset's allocation, then `fill_exchange_counts` on
the vectors the reset produced and `check_peer_regions`, give `TransposePreflight.prepareFull` of
the call; each stage is required only where Rust reaches it. -/
theorem prepare_full_final (a : CommonCall) (v : a.Valid) :
    ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      (∀ e, r1 = .Err e →
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
          some (prepareFull a.common)) ∧
      (∀ r, r1 = .Ok r → a.allocates = false →
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
          (.Err .PreparationFailed) = some (prepareFull a.common)) ∧
      (∀ r, r1 = .Ok r → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd → ∃ r2 r3,
        fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r.send_len r.receive_len a.selfIndex
          sc sd rc rd = ok r2 ∧
        check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
          a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
          a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
          (fullTail a.key r r2.1 r3).1 = some (prepareFull a.common)) :=
  prepare_full_spec a v

/-- `prepare_common`: `cache_hit` of the cached key; a hit checks only the workspace against the
key's storage lengths and keeps the key, and a miss runs `prepare_full`. The result is
`TransposePreflight.prepareCommon` of the call, and the key left in the borrowed counts, which their
drop puts back into the plan's slot, is `cacheAfter`. -/
theorem prepare_common_final (a : CommonCall) (v : a.Valid) :
    ∃ hit, cache_hit a.cached a.key = ok hit ∧
      (hit = true → ∃ w,
        ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
        resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
          some (prepareCommon a.common) ∧
        a.cached.map keyModel = cacheAfter a.common) ∧
      (hit = false →
        ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
        (∀ e, r1 = .Err e →
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
            some (prepareCommon a.common) ∧ a.cached.map keyModel = cacheAfter a.common) ∧
        (∀ r, r1 = .Ok r → a.allocates = false →
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
            (.Err .PreparationFailed) = some (prepareCommon a.common) ∧ cacheAfter a.common = none) ∧
        (∀ r, r1 = .Ok r → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd → ∃ r2 r3,
          fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r.send_len r.receive_len
            a.selfIndex sc sd rc rd = ok r2 ∧
          check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
            a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
            a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
            (fullTail a.key r r2.1 r3).1 = some (prepareCommon a.common) ∧
          (fullTail a.key r r2.1 r3).2.map keyModel = cacheAfter a.common)) :=
  prepare_common_spec a v

/-- `prepare_execution`: `views_gate`; its error is `TransposePreflight.prepareViews` of any call,
and only when it passes do the stages of `prepare_common` give `prepareViews`. -/
theorem prepare_execution_final (sourceMatches destinationMatches : Bool)
    (sourceExtra destinationExtra : Slice Std.Usize)
    (planSource planDestination source destination : ℕ)
    (hs : sourceMatches = decide (source = planSource))
    (hd : destinationMatches = decide (destination = planDestination)) :
    ∃ g, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
      (∀ e, g = .Err e → ∀ c : Common,
        resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
          some (prepareViews c planSource planDestination source destination (vals sourceExtra)
            (vals destinationExtra))) ∧
      (g = .Ok () → ∀ a : CommonCall, a.Valid →
        ∃ hit, cache_hit a.cached a.key = ok hit ∧
          (hit = true → ∃ w,
            ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
            resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
              some (prepareViews a.common planSource planDestination source destination (vals sourceExtra)
                  (vals destinationExtra)) ∧
            a.cached.map keyModel = cacheAfter a.common) ∧
          (hit = false →
            ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
            (∀ e, r1 = .Err e →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                some (prepareViews a.common planSource planDestination source destination (vals sourceExtra)
                  (vals destinationExtra)) ∧ a.cached.map keyModel = cacheAfter a.common) ∧
            (∀ r, r1 = .Ok r → a.allocates = false →
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                (.Err .PreparationFailed) = some (prepareViews a.common planSource planDestination source destination (vals sourceExtra)
                  (vals destinationExtra)) ∧ cacheAfter a.common = none) ∧
            (∀ r, r1 = .Ok r → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd → ∃ r2 r3,
              fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r.send_len r.receive_len
                a.selfIndex sc sd rc rd = ok r2 ∧
              check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
              resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                (fullTail a.key r r2.1 r3).1 = some (prepareViews a.common planSource planDestination source destination (vals sourceExtra)
                  (vals destinationExtra)) ∧
              (fullTail a.key r r2.1 r3).2.map keyModel = cacheAfter a.common))) := by
  refine ⟨_, views_gate_eq _ _ _ _, ?_, ?_⟩
  · intro e he c
    unfold prepareViews
    subst hs hd
    by_cases e1 : source = planSource
    · by_cases e2 : destination = planDestination
      · by_cases e3 : vals sourceExtra = vals destinationExtra
        · simp [e1, e2, e3] at he
        · simp [e1, e2, e3] at he; subst he; simp [e1, e2, e3, resModel, errModel]
      · simp [e1, e2] at he; subst he; simp [e1, e2, resModel, errModel]
    · simp [e1] at he; subst he; simp [e1, resModel, errModel]
  · intro hg a v
    have heq : prepareCommon a.common = prepareViews a.common planSource planDestination source
        destination (vals sourceExtra) (vals destinationExtra) := by
      unfold prepareViews
      subst hs hd
      by_cases e1 : source = planSource
      · by_cases e2 : destination = planDestination
        · by_cases e3 : vals sourceExtra = vals destinationExtra
          · simp [e1, e2, e3]
          · simp [e1, e2, e3] at hg
        · simp [e1, e2] at hg
      · simp [e1] at hg
    exact outcome_congr heq (prepare_common_spec a v)

/-- `prepare_in_place`: `active_layout` (`active_index`), then `in_place_gate` on the active layout
and the registered destination; each error is `TransposePreflight.prepareInPlace` of any call, and
only when both pass (the destination is registered) do the stages of `prepare_common` on the
storage lengths of both layouts give `prepareInPlace`. -/
theorem prepare_in_place_final (state : ArrayControlKernel.LayoutState) (count : Std.Usize)
    (sourceMatches registered : Bool) (planSource : ℕ)
    (hstate : ∀ i, state = .Valid i → i.val < count.val)
    (hs : ∀ i, state = .Valid i → sourceMatches = decide (i.val = planSource)) :
    ∃ act, ArrayControlKernel.active_layout state count = ok act ∧
      (∀ e, act = .Err e → e = .Poisoned ∧ ∀ c : Common,
        prepareInPlace c planSource (ManyStateRefinement.layoutActive state) registered =
          .error .poisoned) ∧
      (∀ i, act = .Ok i → ∃ g, in_place_gate sourceMatches registered = ok g ∧
        (∀ e, g = .Err e → ∀ c : Common,
          resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
            some (prepareInPlace c planSource (ManyStateRefinement.layoutActive state) registered)) ∧
        (g = .Ok () → registered = true ∧ ∀ a : CommonCall, a.Valid →
          ∃ hit, cache_hit a.cached a.key = ok hit ∧
            (hit = true → ∃ w,
              ensure_workspace a.key.source_len a.wsSend a.key.destination_len a.wsRecv = ok w ∧
              resModel (fun _ : Unit => (a.key.source_len.val, a.key.destination_len.val)) w =
                some (prepareInPlace a.common planSource (ManyStateRefinement.layoutActive state)
                    registered) ∧
              a.cached.map keyModel = cacheAfter a.common) ∧
            (hit = false →
              ∃ r1, exchange_requirements a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
              (∀ e, r1 = .Err e →
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val)) (.Err e) =
                  some (prepareInPlace a.common planSource (ManyStateRefinement.layoutActive state)
                    registered) ∧ a.cached.map keyModel = cacheAfter a.common) ∧
              (∀ r, r1 = .Ok r → a.allocates = false →
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                  (.Err .PreparationFailed) = some (prepareInPlace a.common planSource (ManyStateRefinement.layoutActive state)
                    registered) ∧ cacheAfter a.common = none) ∧
              (∀ r, r1 = .Ok r → a.allocates = true → ∀ sc sd rc rd, a.ResetCounts sc sd rc rd → ∃ r2 r3,
                fill_exchange_counts a.segs a.key a.extent a.chk a.cmax r.send_len r.receive_len
                  a.selfIndex sc sd rc rd = ok r2 ∧
                check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
                  a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
                  a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
                resModel (fun r : ExchangeRequirements => (r.send_len.val, r.receive_len.val))
                  (fullTail a.key r r2.1 r3).1 = some (prepareInPlace a.common planSource (ManyStateRefinement.layoutActive state)
                    registered) ∧
                (fullTail a.key r r2.1 r3).2.map keyModel = cacheAfter a.common)))) := by
  refine ⟨_, ManyStateRefinement.active_layout_eq state count, ?_, ?_⟩
  · intro e he
    cases state with
    | Poisoned =>
      simp only [core.result.Result.Err.injEq] at he
      exact ⟨he.symm, fun c => rfl⟩
    | Valid i => simp [hstate i rfl] at he
  · intro i hi
    cases state with
    | Poisoned => simp at hi
    | Valid j =>
      have hj := hstate j rfl
      simp only [hj, ite_true, core.result.Result.Ok.injEq] at hi
      subst hi
      rw [hs j rfl]
      refine ⟨_, in_place_gate_eq _ _, ?_, ?_⟩
      · intro e he c
        unfold prepareInPlace
        simp only [ManyStateRefinement.layoutActive]
        by_cases e1 : j.val = planSource
        · cases registered
          · simp [e1] at he; subst he; simp [e1, resModel, errModel]
          · simp [e1] at he
        · simp [e1] at he; subst he; simp [e1, resModel, errModel]
      · intro hg
        by_cases e1 : j.val = planSource
        · cases registered
          · simp [e1] at hg
          refine ⟨rfl, fun a v => outcome_congr ?_ (prepare_common_spec a v)⟩
          simp [prepareInPlace, ManyStateRefinement.layoutActive, e1]
        · simp [e1] at hg

/-- `intersect_ranges` writes exactly `TransposeDistributed.Region.inter`, endpoints included. -/
theorem intersect_ranges_final {N : ℕ} (left right out : Slice AxisRange)
    (rl rr : PencilSpec.Algorithm.Array.TransposeDistributed.Region N)
    (hls : starts left = List.ofFn rl.lo) (hle : ends left = List.ofFn rl.hi)
    (hrs : starts right = List.ofFn rr.lo) (hre : ends right = List.ofFn rr.hi)
    (ho : out.length = N) :
    ∃ out', intersect_ranges left right out = ok (.Ok (), out') ∧
      starts out' = List.ofFn (rl.inter rr).lo ∧ ends out' = List.ofFn (rl.inter rr).hi := by
  have hl : left.length = N := by rw [← starts_length, hls, List.length_ofFn]
  have hr : right.length = N := by rw [← starts_length, hrs, List.length_ofFn]
  obtain ⟨o, hint, hlen, hc⟩ := intersect_ranges_exact left right out (by omega) (by omega)
  refine ⟨o, hint, ?_, ?_⟩ <;>
    refine List.ext_getElem (by simp [starts_length, ends_length, hlen, hl]) fun i h1 h2 => ?_
  · have := (hc i (by rw [hl]; simpa using h2)).1
    rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h1] at this
    simp only [Option.getD_some] at this
    rw [this, hls, hrs, list_ofFn_get! _ _ (by simpa using h2), list_ofFn_get! _ _ (by simpa using h2)]
    simp [PencilSpec.Algorithm.Array.TransposeDistributed.Region.inter]
  · have := (hc i (by rw [hl]; simpa using h2)).2
    rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h1] at this
    simp only [Option.getD_some] at this
    rw [this, hls, hrs, hle, hre, list_ofFn_get! _ _ (by simpa using h2),
      list_ofFn_get! _ _ (by simpa using h2), list_ofFn_get! _ _ (by simpa using h2),
      list_ofFn_get! _ _ (by simpa using h2)]
    simp [PencilSpec.Algorithm.Array.TransposeDistributed.Region.inter]

end PencilSpec.Impl.Array.Transpose.PreflightCommon
