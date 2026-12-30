import Aeneas
import PencilSpec.Impl.Array.Transpose.PreflightCounts
import PencilSpec.Impl.Array.ManyStateRefinement

/-! Refinement of `prepare_common`, `prepare_execution` and `prepare_in_place` of
`transpose.rs` to `TransposePreflight.{prepareFull, prepareCommon, cacheAfter, prepareViews,
prepareInPlace}` through their kernels: `exchange_requirements`, `fill_exchange_counts`,
`check_peer_regions` and the layout gates `views_gate` and `in_place_gate`, composed as the wrappers
do with the reset's allocation; and `intersect_ranges` against the normalized `Region.inter`. -/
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
    · exact ⟨.Ok 0#usize, by simp [h]⟩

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
  cases r1 <;> cases r2 <;> cases v1 <;> cases v2 <;> simp [h1, h2, hv1, hv2] <;> split_ifs <;>
    simp_all [UScalar.eq_equiv]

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

/-- `prepare_common` over the results of its kernels and of the reset's allocation: its result
and `ExchangeCounts::validated` afterwards. An error of `exchange_requirements` and a cache hit
keep the key; the reset clears it; a full pass stores the new key. -/
def prepareCommonRust (cached : Option ExchangeKey) (key : ExchangeKey) (allocates : Bool)
    (req : core.result.Result ExchangeRequirements TransposeKernelError)
    (counts regions : core.result.Result Unit TransposeKernelError) :
    core.result.Result ExchangeRequirements TransposeKernelError × Option ExchangeKey :=
  match req with
  | .Err e => (.Err e, cached)
  | .Ok r =>
    if r.cached then (.Ok r, cached)
    else if !allocates then (.Err .PreparationFailed, none)
    else match counts with
      | .Err e => (.Err e, none)
      | .Ok () => match regions with
        | .Err e => (.Err e, none)
        | .Ok () => (.Ok r, some key)

/-- The requirements `fill_exchange_counts` receives: those of a successful
`exchange_requirements`. -/
def reqOf : core.result.Result ExchangeRequirements TransposeKernelError → ExchangeRequirements
  | .Ok r => r
  | .Err _ => ⟨0#usize, 0#usize, false⟩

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
  · rintro ⟨p, ⟨i, rfl⟩, hp⟩; exact ⟨i.val, by simpa [Slice.length] using i.isLt, hp⟩
  · rintro ⟨i, hi, hp⟩; exact ⟨_, ⟨⟨i, by simpa [Slice.length] using hi⟩, rfl⟩, hp⟩

lemma peersOf_sum (segs : Slice PeerSegment) (ok' : ℕ → Bool) (f : PeerSpatialSegment → ℕ) :
    ((peersOf segs ok').map fun p => f p.seg).sum = (segs.val.map fun s => f (segModel s)).sum := by
  have := congrArg (List.map f) (peersOf_seg segs ok')
  simp only [List.map_map] at this
  simpa [Function.comp_def] using congrArg List.sum this

/-- The arguments of one `prepare_common` call and of its kernels: the plan's peer table and
layouts, the reset count vectors, the cached key and the call's key and workspace lengths. -/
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
  sc : Slice Std.I32
  sd : Slice Std.I32
  rc : Slice Std.I32
  rd : Slice Std.I32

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

/-- What a constructed plan and the reset give every call: distinct ranks, a self peer, MPI count
limits within `i32`, count vectors of the peers' length, and `n`-axis regions per peer. -/
structure Valid (a : CommonCall) : Prop where
  cmax : a.cmax.val ≤ 2147483647
  ranks : (a.segs.val.map (·.rank.val)).Nodup
  self : a.selfIndex.val < a.segs.length
  sc : a.sc.length = a.segs.length
  rc : a.rc.length = a.segs.length
  sd : a.sd.length = if a.chk then a.segs.length else 0
  rd : a.rd.length = if a.chk then a.segs.length else 0
  layouts : a.destinationRanges.length = a.sourceRanges.length
  send : a.send.length = a.segs.length * a.sourceRanges.length
  recv : a.recv.length = a.segs.length * a.sourceRanges.length

end CommonCall

theorem prepare_common_spec (a : CommonCall) (v : a.Valid) :
    ∃ r1 r2 r3,
      exchange_requirements a.cached a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax (reqOf r1).send_len
        (reqOf r1).receive_len a.selfIndex a.sc a.sd a.rc a.rd = ok r2 ∧
      check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
        a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
        a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
      resModel (fun r => (r.send_len.val, r.receive_len.val))
          (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1 =
        some (prepareCommon a.common) ∧
      (a.common.cached ≠ some (a.common.batch, a.common.sourceLen, a.common.destinationLen) →
        resModel (fun r => (r.send_len.val, r.receive_len.val))
          (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1 =
        some (prepareFull a.common)) ∧
      (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).2.map keyModel =
        cacheAfter a.common := by
  have hpeers : a.common.peers.map (·.seg) = a.segs.val.map segModel := peersOf_seg _ _
  obtain ⟨r1, h1, m1, c1⟩ := exchange_requirements_spec a.cached a.key a.segs a.chk a.cmax a.wsSend
    a.wsRecv a.common rfl rfl rfl hpeers rfl rfl rfl rfl
  obtain ⟨res, sc', sd', rc', rd', h2, m2⟩ := fill_exchange_counts_spec a.segs a.key a.extent a.cmax
    (reqOf r1).send_len (reqOf r1).receive_len a.selfIndex a.chk a.sc a.sd a.rc a.rd v.sc v.rc v.sd
    v.rd v.self v.cmax v.ranks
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
    have hout : ∀ x y, resModel (fun r => (r.send_len.val, r.receive_len.val))
        (prepareCommonRust a.cached a.key a.allocates (.Err e) x y).1 = some (.error E) := by
      intro x y; simp [prepareCommonRust, resModel, he]
    unfold requirementsModel at hm
    unfold prepareCommon cacheAfter
    by_cases hit : c.cached = some (c.batch, c.sourceLen, c.destinationLen)
    · simp only [hit, ite_true] at hm ⊢
      refine ⟨by rw [hout, hm], fun h => (h rfl).elim, by simp [prepareCommonRust, ← hit, ccache]⟩
    · simp only [hit, ite_false] at hm ⊢
      have hfull : prepareFull c = .error E := by
        unfold prepareFull
        cases hq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch <;>
          rw [hq] at hm
        · exact hm
        · simp only [Except.map] at hm; split at hm <;> simp_all [Except.bind]
      refine ⟨by rw [hout, hfull], fun _ => by rw [hout, hfull], ?_⟩
      simp only [prepareCommonRust, ccache]
      cases hq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
      | none => rfl
      | some req =>
        rw [hq] at hm
        cases hw : ensureWorkspace req c.workspace with
        | error _ => simp only [hw]
        | ok _ => simp [hw, Except.map] at hm
  | Ok r =>
    have hok : requirementsModel c = .ok (r.send_len.val, r.receive_len.val) := by
      simpa [resModel] using m1.symm
    unfold requirementsModel at hok
    unfold prepareCommon cacheAfter
    by_cases hit : c.cached = some (c.batch, c.sourceLen, c.destinationLen)
    · have hr : r.cached = true := (c1 r rfl).mpr hit
      simp only [hit, ite_true] at hok ⊢
      refine ⟨by simp [prepareCommonRust, hr, resModel, hok], fun h => (h rfl).elim, ?_⟩
      simp [prepareCommonRust, hr, ← hit, ccache]
    · have hr : r.cached = false := by
        cases h : r.cached
        · rfl
        · exact absurd ((c1 r rfl).mp h) hit
      simp only [hit, ite_false] at hok ⊢
      cases hq : requirements c.usizeMax c.countMax c.mode (c.peers.map (·.seg)) c.batch with
      | none => simp only [hq] at hok; cases hok
      | some req =>
        simp only [hq] at hok ⊢
        cases hw : ensureWorkspace req c.workspace with
        | error _ => simp [hw, Except.map] at hok
        | ok u =>
          simp only [hw, Except.map, Except.ok.injEq] at hok
          have hf := full_eq req hq (by rw [hw])
          simp only [hw]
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
          · simp [prepareCommonRust, hr, halloc, resModel, errModel]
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
              simp [prepareCommonRust, hr, halloc, resModel, he']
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
                simp [prepareCommonRust, hr, halloc, resModel, he']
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
                simp [prepareCommonRust, hr, halloc, resModel, he']
            rw [ite_eq_right (by rw [csrc, cdst] at q2; exact q2)] at m2
            rw [ite_eq_right q2]
            cases res with
            | Err e' => cases e' <;> simp [resModel, errModel] at m2
            | Ok _ =>
              by_cases q3 : ∀ i < a.segs.val.length, a.regionOk i = true
              · have e1 : (∀ i < a.segs.val.length, a.regionOk i = true) = True :=
                  propext ⟨fun _ => trivial, fun _ => q3⟩
                have e2 : (∃ x < a.segs.val.length, a.regionOk x = false) = False := by
                  refine propext ⟨fun h => ?_, False.elim⟩
                  obtain ⟨x, hx, h⟩ := h
                  rw [q3 x hx] at h; cases h
                simp [Slice.length, prepareCommonRust, hr, halloc, resModel, e1, e2, hok, keyModel,
                  cbatch, csrc, cdst]
              · have e1 : (∀ i < a.segs.val.length, a.regionOk i = true) = False :=
                  propext ⟨q3, False.elim⟩
                have e2 : (∃ x < a.segs.val.length, a.regionOk x = false) = True :=
                  propext ⟨fun _ => trivial, fun _ => by
                    simp only [not_forall, Bool.not_eq_true] at q3; obtain ⟨x, hx, h⟩ := q3
                    exact ⟨x, hx, h⟩⟩
                simp [Slice.length, prepareCommonRust, hr, halloc, resModel, e1, e2, errModel]

/-! ## `prepare_execution` and `prepare_in_place` -/

/-- `prepare_execution`: the layout gate, then `prepare_common`. -/
def viewsRust (gate : core.result.Result Unit TransposeKernelError)
    (common : core.result.Result ExchangeRequirements TransposeKernelError) :
    core.result.Result ExchangeRequirements TransposeKernelError :=
  match gate with
  | .Err e => .Err e
  | .Ok () => common

theorem prepare_execution_spec (a : CommonCall) (v : a.Valid) (sourceMatches destinationMatches : Bool)
    (sourceExtra destinationExtra : Slice Std.Usize)
    (planSource planDestination source destination : ℕ)
    (hs : sourceMatches = decide (source = planSource))
    (hd : destinationMatches = decide (destination = planDestination)) :
    ∃ g r1 r2 r3, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
      exchange_requirements a.cached a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax (reqOf r1).send_len
        (reqOf r1).receive_len a.selfIndex a.sc a.sd a.rc a.rd = ok r2 ∧
      check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
        a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
        a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
      resModel (fun r => (r.send_len.val, r.receive_len.val))
          (viewsRust g (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1) =
        some (prepareViews a.common planSource planDestination source destination
          (vals sourceExtra) (vals destinationExtra)) := by
  obtain ⟨r1, r2, r3, h1, h2, h3, hc, -⟩ := prepare_common_spec a v
  refine ⟨_, r1, r2, r3, views_gate_eq _ _ _ _, h1, h2, h3, ?_⟩
  unfold prepareViews
  subst hs hd
  by_cases e1 : source = planSource
  · by_cases e2 : destination = planDestination
    · by_cases e3 : vals sourceExtra = vals destinationExtra
      · simpa [viewsRust, e1, e2, e3] using hc
      · simp [viewsRust, e1, e2, e3, resModel, errModel]
    · simp [viewsRust, e1, e2, resModel, errModel]
  · simp [viewsRust, e1, resModel, errModel]

/-- `prepare_in_place`: the active layout (`active_index`), the layout gate, then
`prepare_common` on the storage lengths of both layouts. -/
def inPlaceRust (active : core.result.Result Std.Usize ArrayControlKernel.ManyKernelError)
    (gate : core.result.Result Unit TransposeKernelError)
    (common : core.result.Result ExchangeRequirements TransposeKernelError) :
    Option (Except TransposePreflightError (ℕ × ℕ)) :=
  match active with
  | .Err .Poisoned => some (.error .poisoned)
  | .Err _ => none
  | .Ok _ => resModel (fun r => (r.send_len.val, r.receive_len.val)) (viewsRust gate common)

theorem prepare_in_place_spec (a : CommonCall) (v : a.Valid)
    (state : ArrayControlKernel.LayoutState) (count : Std.Usize) (sourceMatches registered : Bool)
    (planSource : ℕ)
    (hstate : ∀ i, state = .Valid i → i.val < count.val)
    (hs : ∀ i, state = .Valid i → sourceMatches = decide (i.val = planSource)) :
    ∃ act g r1 r2 r3, ArrayControlKernel.active_layout state count = ok act ∧
      in_place_gate sourceMatches registered = ok g ∧
      exchange_requirements a.cached a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax (reqOf r1).send_len
        (reqOf r1).receive_len a.selfIndex a.sc a.sd a.rc a.rd = ok r2 ∧
      check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
        a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
        a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
      inPlaceRust act g (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1 =
        some (prepareInPlace a.common planSource
          (ManyStateRefinement.layoutActive state) registered) := by
  obtain ⟨r1, r2, r3, h1, h2, h3, hc, -⟩ := prepare_common_spec a v
  refine ⟨_, _, r1, r2, r3, ManyStateRefinement.active_layout_eq state count,
    in_place_gate_eq _ _, h1, h2, h3, ?_⟩
  unfold prepareInPlace
  cases state with
  | Poisoned => simp [inPlaceRust, ManyStateRefinement.layoutActive]
  | Valid i =>
    have hi := hstate i rfl
    rw [hs i rfl]
    simp only [ManyStateRefinement.layoutActive, hi, ite_true, inPlaceRust]
    by_cases e1 : i.val = planSource
    · by_cases e2 : registered = true
      · simpa [viewsRust, e1, e2] using hc
      · simp [viewsRust, e1, e2, resModel, errModel]
    · simp [viewsRust, e1, resModel, errModel]

/-! ## Coverage finals (#445, 6b) -/

/-- `prepare_common`: its kernels `exchange_requirements`, `fill_exchange_counts` and
`check_peer_regions`, composed as the wrapper does with the reset's allocation, give
`TransposePreflight.prepareCommon` of the call, `prepareFull` on a cache miss, and the cached key
`cacheAfter`. -/
theorem prepare_common_final (a : CommonCall) (v : a.Valid) :
    ∃ r1 r2 r3,
      exchange_requirements a.cached a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax (reqOf r1).send_len
        (reqOf r1).receive_len a.selfIndex a.sc a.sd a.rc a.rd = ok r2 ∧
      check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
        a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
        a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
      resModel (fun r => (r.send_len.val, r.receive_len.val))
          (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1 =
        some (prepareCommon a.common) ∧
      (a.common.cached ≠ some (a.common.batch, a.common.sourceLen, a.common.destinationLen) →
        resModel (fun r => (r.send_len.val, r.receive_len.val))
          (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1 =
        some (prepareFull a.common)) ∧
      (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).2.map keyModel =
        cacheAfter a.common :=
  prepare_common_spec a v

/-- `prepare_execution`: `views_gate`, then the kernels of `prepare_common`, give
`TransposePreflight.prepareViews`. -/
theorem prepare_execution_final (a : CommonCall) (v : a.Valid)
    (sourceMatches destinationMatches : Bool) (sourceExtra destinationExtra : Slice Std.Usize)
    (planSource planDestination source destination : ℕ)
    (hs : sourceMatches = decide (source = planSource))
    (hd : destinationMatches = decide (destination = planDestination)) :
    ∃ g r1 r2 r3, views_gate sourceMatches destinationMatches sourceExtra destinationExtra = ok g ∧
      exchange_requirements a.cached a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax (reqOf r1).send_len
        (reqOf r1).receive_len a.selfIndex a.sc a.sd a.rc a.rd = ok r2 ∧
      check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
        a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
        a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
      resModel (fun r => (r.send_len.val, r.receive_len.val))
          (viewsRust g (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1) =
        some (prepareViews a.common planSource planDestination source destination
          (vals sourceExtra) (vals destinationExtra)) :=
  prepare_execution_spec a v sourceMatches destinationMatches sourceExtra destinationExtra
    planSource planDestination source destination hs hd

/-- `prepare_in_place`: `active_layout` (`active_index`), `in_place_gate`, then the kernels of
`prepare_common`, give `TransposePreflight.prepareInPlace` of the active layout. -/
theorem prepare_in_place_final (a : CommonCall) (v : a.Valid)
    (state : ArrayControlKernel.LayoutState) (count : Std.Usize) (sourceMatches registered : Bool)
    (planSource : ℕ)
    (hstate : ∀ i, state = .Valid i → i.val < count.val)
    (hs : ∀ i, state = .Valid i → sourceMatches = decide (i.val = planSource)) :
    ∃ act g r1 r2 r3, ArrayControlKernel.active_layout state count = ok act ∧
      in_place_gate sourceMatches registered = ok g ∧
      exchange_requirements a.cached a.key a.segs a.chk a.cmax a.wsSend a.wsRecv = ok r1 ∧
      fill_exchange_counts a.segs a.key a.extent a.chk a.cmax (reqOf r1).send_len
        (reqOf r1).receive_len a.selfIndex a.sc a.sd a.rc a.rd = ok r2 ∧
      check_peer_regions a.segs a.send a.recv a.sourceRanges a.sourceShape a.sourcePerm
        a.sourceLocalLen a.key.source_len a.destinationRanges a.destinationShape
        a.destinationPerm a.destinationLocalLen a.key.destination_len a.key.extra_count = ok r3 ∧
      inPlaceRust act g (prepareCommonRust a.cached a.key a.allocates r1 r2.1 r3).1 =
        some (prepareInPlace a.common planSource
          (ManyStateRefinement.layoutActive state) registered) :=
  prepare_in_place_spec a v state count sourceMatches registered planSource hstate hs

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
