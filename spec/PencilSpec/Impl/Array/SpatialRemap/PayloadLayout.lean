import Aeneas
import PencilSpec.Spec.Array.Remap
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.SpatialRemapKernel
import PencilSpec.Impl.Array.SpatialRemap.Partition

/-! Refinement of `validate_payload_layout` and `fill_scaled_payload_layout`: the check order and
the exact scaled `ValidPartition`s of the payload send and receive buffers. -/
namespace PencilSpec.Impl.Array.SpatialRemap.PayloadLayout

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Algorithm.Array.SpatialRemap.Routing PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.SpatialRemapKernel
open SpatialRemap.Partition

/-! ## Payload layout -/

/-- The error, if any, of scaling one segment by `e` in `scale_segment`. -/
def scaleErr (c d e : ℕ) : Option SpatialRemapKernelError :=
  if Usize.max < c * e ∨ Usize.max < d * e then some .SizeOverflow
  else if I32.max < ((c * e : ℕ) : ℤ) ∨ I32.max < ((d * e : ℕ) : ℤ) then some .MpiCountOverflow
  else none

/-- Peer `p`'s failure in `fill_scaled_payload_layout`'s scaling loop, and whether its
payload send segment was written before the failure. -/
def peerFailure (a b c d : List ℤ) (e p : ℕ) : Option (SpatialRemapKernelError × Bool) :=
  if a[p]! < 0 ∨ b[p]! < 0 ∨ c[p]! < 0 ∨ d[p]! < 0 then some (.MpiCountOverflow, false)
  else match scaleErr (a[p]!).toNat (b[p]!).toNat e with
    | some err => some (err, false)
    | none =>
      match scaleErr (c[p]!).toNat (d[p]!).toNat e with
      | some err => some (err, true)
      | none => none

/-- Entries `0 ..< k` scaled by `e`, then the original entries from `k` on. -/
def scaledPrefix (src old : List ℤ) (e k : ℕ) : List ℤ :=
  (src.take k).map (· * (e : ℤ)) ++ old.drop k

private lemma pd_scale_segment_spec (c d e : Std.Usize) :
    scale_segment c d e ⦃ r =>
      match scaleErr c.val d.val e.val with
      | some err => r = .Err err
      | none => ∃ x y : Std.I32, r = .Ok (x, y) ∧ (x.val : ℤ) = c.val * e.val ∧
          (y.val : ℤ) = d.val * e.val ⦄ := by
  unfold scale_segment
  wp_checked_mul' h1 | v h1b h1a
  · simp only [WP.spec_ok, scaleErr, h1, true_or, ↓reduceIte]
  · wp_checked_mul' h2 | w h2b h2a
    · simp only [WP.spec_ok, scaleErr, h2, or_true, ↓reduceIte]
    · have hs1 : ¬ (Usize.max < c.val * e.val ∨ Usize.max < d.val * e.val) := by omega
      wp_bind (lift_spec _) as i rfl
      by_cases hv : v > IScalar.hcast UScalarTy.Usize core.num.I32.MAX
      · have hv' : I32.max < ((c.val * e.val : ℕ) : ℤ) := by
          have : v.val > 2147483647 := by rw [← i32_max_usize]; exact hv
          rw [I32.max_eq]; omega
        simp only [hv, ↓reduceIte, WP.spec_ok, scaleErr, hs1, hv', true_or]
      · simp only [hv, ↓reduceIte]
        wp_bind (lift_spec _) as i rfl
        have hv2 : v.val ≤ 2147483647 := by
          have := i32_max_usize; rw [gt_iff_lt, UScalar.lt_equiv] at hv; omega
        by_cases hw : w > IScalar.hcast UScalarTy.Usize core.num.I32.MAX
        · have hw' : I32.max < ((d.val * e.val : ℕ) : ℤ) := by
            have : w.val > 2147483647 := by rw [← i32_max_usize]; exact hw
            rw [I32.max_eq]; omega
          simp only [hw, ↓reduceIte, WP.spec_ok, scaleErr, hs1, hw', or_true]
        · have hw2 : w.val ≤ 2147483647 := by
            have := i32_max_usize; rw [gt_iff_lt, UScalar.lt_equiv] at hw; omega
          simp only [hw, ↓reduceIte]
          wp_bind (UScalar.hcast_inBounds_spec .I32 v (by rw [IScalar.max_IScalarTy_I32_eq, I32.max_eq]; omega)) => x hx
          wp_bind (UScalar.hcast_inBounds_spec .I32 w (by rw [IScalar.max_IScalarTy_I32_eq, I32.max_eq]; omega)) => y hy
          have hs2 : ¬ (I32.max < ((c.val * e.val : ℕ) : ℤ) ∨ I32.max < ((d.val * e.val : ℕ) : ℤ)) := by
            rw [I32.max_eq]; omega
          simp only [WP.spec_ok, scaleErr, hs1, hs2, ↓reduceIte]
          exact ⟨x, y, rfl, by rw [hx, h1b]; push_cast; ring, by rw [hy, h2b]; push_cast; ring⟩

private lemma pd_scaledPrefix_succ (src old : List ℤ) (e k : ℕ) (hs : k < src.length)
    (ho : k < old.length) :
    (scaledPrefix src old e k).set k (src[k]! * e) = scaledPrefix src old e (k + 1) := by
  unfold scaledPrefix
  rw [List.take_add_one, List.getElem?_eq_getElem hs,
    List.set_append, List.map_append, List.append_assoc]
  simp only [List.length_map, List.length_take, Nat.min_eq_left hs.le, lt_irrefl, ↓reduceIte,
    Nat.sub_self, getElem!_pos src k hs, Option.toList_some, List.map_cons, List.map_nil,
    List.singleton_append]
  rw [List.drop_eq_getElem_cons ho]
  rfl

private lemma pd_scaledPrefix_zero (src old : List ℤ) (e : ℕ) : scaledPrefix src old e 0 = old := by
  simp [scaledPrefix]

private def pd_ScalePost (a b c d A B C D : List ℤ) (e n : ℕ)
    (res : core.result.Result Unit SpatialRemapKernelError) (A' B' C' D' : List ℤ) : Prop :=
  ∃ k ≤ n, (∀ p < k, peerFailure a b c d e p = none) ∧
    (k = n → res = .Ok () ∧ A' = scaledPrefix a A e n ∧ B' = scaledPrefix b B e n ∧
      C' = scaledPrefix c C e n ∧ D' = scaledPrefix d D e n) ∧
    (k < n → ∃ err sent, peerFailure a b c d e k = some (err, sent) ∧ res = .Err err ∧
      A' = scaledPrefix a A e (if sent then k + 1 else k) ∧
      B' = scaledPrefix b B e (if sent then k + 1 else k) ∧
      C' = scaledPrefix c C e k ∧ D' = scaledPrefix d D e k)

private abbrev pd_St :=
  Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Std.Usize

private abbrev pd_Out :=
  core.result.Result Unit SpatialRemapKernelError × Slice Std.I32 × Slice Std.I32 ×
    Slice Std.I32 × Slice Std.I32

private structure pd_Ctx where
  (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32)

private def pd_Ctx.SameLen (q : pd_Ctx) : Prop :=
  q.rrd.length = q.rrc.length ∧ q.rc.length = q.rrc.length ∧ q.rd.length = q.rrc.length ∧
    q.sc.length = q.rrc.length ∧ q.sd.length = q.rrc.length ∧ q.rcc.length = q.rrc.length ∧
    q.rcd.length = q.rrc.length

private def pd_Inv (q : pd_Ctx) (e : ℕ) (st : pd_St) : Prop :=
  st.2.2.2.2.val ≤ q.rrc.length ∧
    (∀ p < st.2.2.2.2.val,
      peerFailure (ivals q.rrc) (ivals q.rrd) (ivals q.rc) (ivals q.rd) e p = none) ∧
    st.1.length = q.rrc.length ∧ st.2.1.length = q.rrc.length ∧ st.2.2.1.length = q.rrc.length ∧
    st.2.2.2.1.length = q.rrc.length ∧
    ivals st.1 = scaledPrefix (ivals q.rrc) (ivals q.sc) e st.2.2.2.2.val ∧
    ivals st.2.1 = scaledPrefix (ivals q.rrd) (ivals q.sd) e st.2.2.2.2.val ∧
    ivals st.2.2.1 = scaledPrefix (ivals q.rc) (ivals q.rcc) e st.2.2.2.2.val ∧
    ivals st.2.2.2.1 = scaledPrefix (ivals q.rd) (ivals q.rcd) e st.2.2.2.2.val

private def pd_Post (q : pd_Ctx) (e : ℕ) (r : pd_Out) : Prop :=
  pd_ScalePost (ivals q.rrc) (ivals q.rrd) (ivals q.rc) (ivals q.rd) (ivals q.sc) (ivals q.sd)
    (ivals q.rcc) (ivals q.rcd) e q.rrc.length r.1 (ivals r.2.1) (ivals r.2.2.1)
    (ivals r.2.2.2.1) (ivals r.2.2.2.2)

private def pd_BodyPost (q : pd_Ctx) (e peer : ℕ) (r : ControlFlow pd_St pd_Out) : Prop :=
  match r with
  | .done y => pd_Post q e y
  | .cont x => pd_Inv q e x ∧ q.rrc.length - x.2.2.2.2.val < q.rrc.length - peer

private lemma pd_fail_post (q : pd_Ctx) (e peer : ℕ) (hp : peer < q.rrc.length)
    (hnone : ∀ p < peer,
      peerFailure (ivals q.rrc) (ivals q.rrd) (ivals q.rc) (ivals q.rd) e p = none)
    (err : SpatialRemapKernelError) (sent : Bool)
    (hf : peerFailure (ivals q.rrc) (ivals q.rrd) (ivals q.rc) (ivals q.rd) e peer =
      some (err, sent))
    (a b c d : Slice Std.I32)
    (hA : ivals a = scaledPrefix (ivals q.rrc) (ivals q.sc) e (if sent then peer + 1 else peer))
    (hB : ivals b = scaledPrefix (ivals q.rrd) (ivals q.sd) e (if sent then peer + 1 else peer))
    (hC : ivals c = scaledPrefix (ivals q.rc) (ivals q.rcc) e peer)
    (hD : ivals d = scaledPrefix (ivals q.rd) (ivals q.rcd) e peer) :
    pd_BodyPost q e peer (.done (.Err err, a, b, c, d)) :=
  ⟨peer, by omega, hnone, fun h => absurd h (by omega), fun _ => ⟨err, sent, hf, rfl, hA, hB, hC, hD⟩⟩

private lemma pd_set_scaled (src old : List ℤ) (e k : ℕ) (s : Slice Std.I32) (i : Std.Usize)
    (y : Std.I32) (hk : i.val = k) (hs : k < src.length) (ho : k < old.length)
    (hv : ivals s = scaledPrefix src old e k) (hnn : 0 ≤ src[k]!)
    (hy : (y.val : ℤ) = ((src[k]!).toNat : ℤ) * (e : ℤ)) :
    ivals (s.set i y) = scaledPrefix src old e (k + 1) := by
  rw [ivals_set, hv, hk, hy, Int.toNat_of_nonneg hnn, pd_scaledPrefix_succ _ _ _ _ hs ho]

private lemma pd_cast_spec (x : Std.I32) (hx : 0 ≤ x.val) :
    lift (IScalar.hcast .Usize x) ⦃ y => y.val = x.val.toNat ⦄ := by
  have hI32 := i32_max_le_usize
  apply WP.spec_mono (IScalar.hcast_inBounds_spec .Usize x ⟨hx, ?_⟩)
  · intro y hy; omega
  · have : x.val ≤ I32.max := by scalar_tac
    simp only [UScalar.max_USize_eq]; omega

private lemma pd_body_spec (q : pd_Ctx) (extra : Std.Usize) (hlen : q.SameLen)
    (st : pd_St) (hinv : pd_Inv q extra.val st) :
    scale_peers_loop.body q.rrc q.rrd q.rc q.rd extra st.1 st.2.1 st.2.2.1 st.2.2.2.1 st.2.2.2.2
      ⦃ pd_BodyPost q extra.val st.2.2.2.2.val ⦄ := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hlen
  obtain ⟨s1, s2, s3, s4, peer⟩ := st
  obtain ⟨hle, hnone, hl1, hl2, hl3, hl4, hv1, hv2, hv3, hv4⟩ := hinv
  dsimp only at hle hnone hl1 hl2 hl3 hl4 hv1 hv2 hv3 hv4 ⊢
  unfold scale_peers_loop.body
  wp_if_lt hlt hp | hge
  · wp_bind (Slice.index_usize_spec q.rrc peer hp) => x1 hx1
    wp_bind (Slice.index_usize_spec q.rrd peer (by omega)) => x2 hx2
    wp_bind (Slice.index_usize_spec q.rc peer (by omega)) => x3 hx3
    wp_bind (Slice.index_usize_spec q.rd peer (by omega)) => x4 hx4
    have ha := hx1 ▸ ivals_get q.rrc peer.val hp
    have hb := hx2 ▸ ivals_get q.rrd peer.val (by omega)
    have hc := hx3 ▸ ivals_get q.rc peer.val (by omega)
    have hd := hx4 ▸ ivals_get q.rd peer.val (by omega)
    have hfail := pd_fail_post q extra.val peer.val hp hnone
    by_cases hn1 : x1 < 0#i32
    · have hn1' : x1.val < 0 := by rw [IScalar.lt_equiv] at hn1; simpa using hn1
      simp only [hn1, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, ha, hn1']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp1 : 0 ≤ x1.val := by rw [IScalar.lt_equiv] at hn1; simpa using hn1
    simp only [hn1, ↓reduceIte]
    by_cases hn2 : x2 < 0#i32
    · have hn2' : x2.val < 0 := by rw [IScalar.lt_equiv] at hn2; simpa using hn2
      simp only [hn2, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, hb, hn2']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp2 : 0 ≤ x2.val := by rw [IScalar.lt_equiv] at hn2; simpa using hn2
    simp only [hn2, ↓reduceIte]
    by_cases hn3 : x3 < 0#i32
    · have hn3' : x3.val < 0 := by rw [IScalar.lt_equiv] at hn3; simpa using hn3
      simp only [hn3, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, hc, hn3']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp3 : 0 ≤ x3.val := by rw [IScalar.lt_equiv] at hn3; simpa using hn3
    simp only [hn3, ↓reduceIte]
    by_cases hn4 : x4 < 0#i32
    · have hn4' : x4.val < 0 := by rw [IScalar.lt_equiv] at hn4; simpa using hn4
      simp only [hn4, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, hd, hn4']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp4 : 0 ≤ x4.val := by rw [IScalar.lt_equiv] at hn4; simpa using hn4
    simp only [hn4, ↓reduceIte]
    have hneg : ¬ ((ivals q.rrc)[peer.val]! < 0 ∨ (ivals q.rrd)[peer.val]! < 0 ∨
        (ivals q.rc)[peer.val]! < 0 ∨ (ivals q.rd)[peer.val]! < 0) := by
      rw [ha, hb, hc, hd]; omega
    wp_bind (pd_cast_spec x1 hp1) => i1 hi1
    wp_bind (pd_cast_spec x2 hp2) => i2 hi2
    wp_bind (pd_scale_segment_spec i1 i2 extra) => r hr
    rw [hi1, hi2, ← ha, ← hb] at hr
    cases hse : scaleErr ((ivals q.rrc)[peer.val]!).toNat ((ivals q.rrd)[peer.val]!).toNat
        extra.val with
    | some err =>
      rw [hse] at hr; subst hr
      wp_try_err_ok Unit SpatialRemapKernelError err
      exact hfail _ false (by unfold peerFailure; simp only [hneg, ↓reduceIte, hse])
        _ _ _ _ hv1 hv2 hv3 hv4
    | none =>
      rw [hse] at hr
      obtain ⟨y1, y2, rfl, hy1, hy2⟩ := hr
      wp_try_ok (y1, y2)
      have hsend1 := pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [ivals_length]; omega)
        (by rw [ivals_length]; omega) hv1 (by rw [ha]; exact hp1) hy1
      have hsend2 := pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [ivals_length]; omega)
        (by rw [ivals_length]; omega) hv2 (by rw [hb]; exact hp2) hy2
      have hpf : peerFailure (ivals q.rrc) (ivals q.rrd) (ivals q.rc) (ivals q.rd)
          extra.val peer.val =
          match scaleErr ((ivals q.rc)[peer.val]!).toNat ((ivals q.rd)[peer.val]!).toNat
            extra.val with
          | some err => some (err, true) | none => none := by
        unfold peerFailure; simp only [hneg, ↓reduceIte, hse]
      wp_bind (Slice.index_mut_usize_spec s1 peer (by omega)) as ⟨_, bk1⟩ ⟨-, rfl⟩
      wp_bind (Slice.index_mut_usize_spec s2 peer (by omega)) as ⟨_, bk2⟩ ⟨-, rfl⟩
      wp_bind (pd_cast_spec x3 hp3) => i3 hi3
      wp_bind (pd_cast_spec x4 hp4) => i4 hi4
      wp_bind (pd_scale_segment_spec i3 i4 extra) => r1 hr1
      rw [hi3, hi4, ← hc, ← hd] at hr1
      cases hse2 : scaleErr ((ivals q.rc)[peer.val]!).toNat ((ivals q.rd)[peer.val]!).toNat
          extra.val with
      | some err =>
        rw [hse2] at hr1 hpf; subst hr1
        wp_try_err_ok Unit SpatialRemapKernelError err
        exact hfail err true hpf _ _ _ _ hsend1 hsend2 hv3 hv4
      | none =>
        rw [hse2] at hr1 hpf
        obtain ⟨z1, z2, rfl, hz1, hz2⟩ := hr1
        wp_try_ok (z1, z2)
        wp_bind (Slice.update_spec s3 peer z1 (by omega)) as s3' rfl
        wp_bind (Slice.update_spec s4 peer z2 (by omega)) as s4' rfl
        wp_add_one_slice q.rrc peer hp as peer1 hpeer1'
        wp_ok
        dsimp only [pd_BodyPost, pd_Inv]
        refine ⟨⟨by omega, ?_, by simpa using hl1, by simpa using hl2, by simpa using hl3,
          by simpa using hl4, hpeer1' ▸ hsend1, hpeer1' ▸ hsend2, ?_, ?_⟩, by omega⟩
        · intro p hp'
          rcases Nat.lt_succ_iff_lt_or_eq.1 (hpeer1' ▸ hp') with hlt' | rfl
          · exact hnone p hlt'
          · exact hpf
        · rw [hpeer1']
          exact pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [ivals_length]; omega)
            (by rw [ivals_length]; omega) hv3 (by rw [hc]; exact hp3) hz1
        · rw [hpeer1']
          exact pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [ivals_length]; omega)
            (by rw [ivals_length]; omega) hv4 (by rw [hd]; exact hp4) hz2
  · have hpe : peer.val = q.rrc.length := by omega
    simp only [WP.spec_ok]
    refine ⟨q.rrc.length, le_rfl, fun p hp => hnone p (by omega), fun _ => ?_,
      fun h => absurd h (lt_irrefl _)⟩
    rw [hpe] at hv1 hv2 hv3 hv4
    exact ⟨rfl, hv1, hv2, hv3, hv4⟩

private lemma pd_scale_peers_loop_spec (q : pd_Ctx) (extra : Std.Usize) (hlen : q.SameLen) :
    scale_peers_loop q.rrc q.rrd q.rc q.rd extra q.sc q.sd q.rcc q.rcd 0#usize
      ⦃ pd_Post q extra.val ⦄ := by
  wp_loop scale_peers_loop
    measure (fun st : pd_St => q.rrc.length - st.2.2.2.2.val)
    inv (pd_Inv q extra.val)
  · rintro ⟨s1, s2, s3, s4, peer⟩ hst
    apply WP.spec_mono (pd_body_spec q extra hlen (s1, s2, s3, s4, peer) hst)
    rintro (y | y) hy <;> exact hy
  · obtain ⟨_, _, _, h4, h5, h6, h7⟩ := hlen
    refine ⟨by simp, fun p hp => absurd hp (by simp), h4, h5, h6, h7, ?_, ?_, ?_, ?_⟩ <;>
      simp [pd_scaledPrefix_zero]

private def pd_FillPost (q : pd_Ctx) (e : ℕ) (sendLen recvLen : Std.Usize) (r : pd_Out) : Prop :=
  ∃ r0, pd_Post q e (r0, r.2) ∧
    (r0 = .Ok () → ∃ r₁ r₂, validate_partition_layout r.2.1 r.2.2.1 sendLen = ok r₁ ∧
        validate_partition_layout r.2.2.2.1 r.2.2.2.2 recvLen = ok r₂ ∧
        r.1 = (match r₁ with
          | .Err e => .Err e
          | .Ok _ => match r₂ with
            | .Err e => .Err e
            | .Ok _ => .Ok ())) ∧
    (∀ err, r0 = .Err err → r.1 = .Err err)

private lemma pd_fill_spec (q : pd_Ctx) (extra sendLen recvLen : Std.Usize) (hlen : q.SameLen) :
    fill_scaled_payload_layout q.rrc q.rrd q.rc q.rd extra sendLen recvLen q.sc q.sd q.rcc q.rcd
      ⦃ pd_FillPost q extra.val sendLen recvLen ⦄ := by
  have hloop := pd_scale_peers_loop_spec q extra hlen
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hlen
  unfold fill_scaled_payload_layout scale_peers
  simp only [(slice_len_eq_iff q.rrd q.rrc).2 h1, (slice_len_eq_iff q.rc q.rrc).2 h2,
    (slice_len_eq_iff q.rd q.rrc).2 h3, (slice_len_eq_iff q.sc q.rrc).2 h4,
    (slice_len_eq_iff q.sd q.rrc).2 h5, (slice_len_eq_iff q.rcc q.rrc).2 h6,
    (slice_len_eq_iff q.rcd q.rrc).2 h7, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
  wp_bind hloop as ⟨r0, a, b, c, d⟩ hpost
  cases r0 with
  | Err err =>
    wp_try_err_ok Unit SpatialRemapKernelError err
    exact ⟨_, hpost, fun h => (by cases h), fun _ h => (by cases h; rfl)⟩
  | Ok u =>
    wp_try_ok u
    obtain ⟨r₁, hr₁, -⟩ := validate_partition_layout_spec a b sendLen
    obtain ⟨r₂, hr₂, -⟩ := validate_partition_layout_spec c d recvLen
    rw [hr₁]
    wp_bind ((WP.spec_ok r₁).2 rfl) => x hx
    rw [← hx]
    cases r₁ with
    | Err err =>
      wp_try_err_ok Unit SpatialRemapKernelError err
      exact ⟨_, hpost, fun _ => ⟨_, _, hr₁, hr₂, rfl⟩, fun _ h => (by cases h)⟩
    | Ok v =>
      wp_try_ok v
      rw [hr₂]
      wp_bind ((WP.spec_ok r₂).2 rfl) => y hy
      rw [← hy]
      cases r₂ with
      | Err err =>
        wp_try_err_ok Unit SpatialRemapKernelError err
        exact ⟨_, hpost, fun _ => ⟨_, _, hr₁, hr₂, rfl⟩, fun _ h => (by cases h)⟩
      | Ok w =>
        wp_try_ok w
        wp_ok ⟨_, hpost, fun _ => ⟨_, _, hr₁, hr₂, rfl⟩, fun _ h => (by cases h)⟩

private lemma pd_scaledPrefix_full (src old : List ℤ) (e n : ℕ) (hs : src.length = n)
    (ho : old.length = n) : scaledPrefix src old e n = src.map (· * (e : ℤ)) := by
  unfold scaledPrefix
  rw [List.take_of_length_le (by omega), List.drop_of_length_le (by omega), List.append_nil]

theorem fill_scaled_payload_layout_length_mismatch (rrc rrd rc rd : Slice Std.I32)
    (extra sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (h : ¬ (rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)) :
    fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
      ok (.Err .StructuralInconsistency, sc, sd, rcc, rcd) := by
  simp only [fill_scaled_payload_layout, slice_len_bne_iff, ne_eq]
  split_ifs with e1 e2 e3 e4 e5 e6 e7 <;> first | rfl | exact absurd ⟨e1, e2, e3, e4, e5, e6, e7⟩ h

theorem fill_scaled_payload_layout_peer_failure (rrc rrd rc rd : Slice Std.I32)
    (extra sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)
    (k : ℕ) (hk : k < rrc.length) (err : SpatialRemapKernelError) (sent : Bool)
    (hfail : peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val k =
      some (err, sent))
    (hbefore : ∀ p < k, peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p =
      none) :
    ∃ sc' sd' rcc' rcd',
      fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
        ok (.Err err, sc', sd', rcc', rcd') ∧
      ivals sc' = scaledPrefix (ivals rrc) (ivals sc) extra.val (if sent then k + 1 else k) ∧
      ivals sd' = scaledPrefix (ivals rrd) (ivals sd) extra.val (if sent then k + 1 else k) ∧
      ivals rcc' = scaledPrefix (ivals rc) (ivals rcc) extra.val k ∧
      ivals rcd' = scaledPrefix (ivals rd) (ivals rcd) extra.val k := by
  obtain ⟨⟨r, a, b, c, d⟩, hr, r0, hpost, -, herr⟩ :=
    wp_spec_to_exists (pd_fill_spec ⟨rrc, rrd, rc, rd, sc, sd, rcc, rcd⟩ extra sendLen recvLen hlen)
  obtain ⟨k', -, hnone', -, hpart⟩ := hpost
  dsimp only at hr hnone' hpart herr
  have hkk : k' = k := by
    rcases lt_trichotomy k' k with h | h | h
    · obtain ⟨_, _, hf', -⟩ := hpart (by omega)
      rw [hbefore k' h] at hf'; cases hf'
    · exact h
    · rw [hnone' k h] at hfail; cases hfail
  subst hkk
  obtain ⟨err', sent', hf', hr0, hA, hB, hC, hD⟩ := hpart hk
  rw [hfail] at hf'; cases hf'
  exact ⟨a, b, c, d, by rw [hr, herr _ hr0], hA, hB, hC, hD⟩

theorem fill_scaled_payload_layout_scaled (rrc rrd rc rd : Slice Std.I32)
    (extra sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)
    (hall : ∀ p < rrc.length,
      peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p = none) :
    ∃ r sc' sd' rcc' rcd',
      fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
        ok (r, sc', sd', rcc', rcd') ∧
      ivals sc' = (ivals rrc).map (· * (extra.val : ℤ)) ∧
      ivals sd' = (ivals rrd).map (· * (extra.val : ℤ)) ∧
      ivals rcc' = (ivals rc).map (· * (extra.val : ℤ)) ∧
      ivals rcd' = (ivals rd).map (· * (extra.val : ℤ)) ∧
      ∃ r₁ r₂, validate_partition_layout sc' sd' sendLen = ok r₁ ∧
        validate_partition_layout rcc' rcd' recvLen = ok r₂ ∧
        r = (match r₁ with
          | .Err e => .Err e
          | .Ok _ => match r₂ with
            | .Err e => .Err e
            | .Ok _ => .Ok ()) := by
  obtain ⟨⟨r, a, b, c, d⟩, hr, r0, hpost, hok, -⟩ :=
    wp_spec_to_exists (pd_fill_spec ⟨rrc, rrd, rc, rd, sc, sd, rcc, rcd⟩ extra sendLen recvLen hlen)
  obtain ⟨k', hk', -, hfull, hpart⟩ := hpost
  dsimp only at hr hk' hfull hpart hok
  have hkn : k' = rrc.length := by
    by_contra hne
    obtain ⟨_, _, hf', -⟩ := hpart (by omega)
    rw [hall k' (by omega)] at hf'; cases hf'
  obtain ⟨hr0, hA, hB, hC, hD⟩ := hfull hkn
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hlen
  have hf {s o : Slice Std.I32} (hs : s.length = rrc.length) (ho : o.length = rrc.length) :=
    pd_scaledPrefix_full (ivals s) (ivals o) extra.val rrc.length (by simp [hs]) (by simp [ho])
  obtain ⟨r₁, r₂, hr₁, hr₂, hrr⟩ := hok hr0
  exact ⟨r, a, b, c, d, hr, hA.trans (hf rfl h4), hB.trans (hf h1 h5), hC.trans (hf h2 h6),
    hD.trans (hf h3 h7), r₁, r₂, hr₁, hr₂, hrr⟩

theorem validate_payload_layout_spec (rrc rrd rc rd : Slice Std.I32)
    (rel ssl dsl extra esz cs : Std.Usize) :
    ∃ r, validate_payload_layout rrc rrd rc rd rel ssl dsl extra esz cs = ok r ∧
      (esz.val = 0 → r = .Err .UnsupportedDatatype) ∧
      (esz.val ≠ 0 → ¬ (rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
          rrd.length = cs.val ∧ rel = dsl) → r = .Err .StructuralInconsistency) ∧
      (esz.val ≠ 0 → rc.length = cs.val → rd.length = cs.val → rrc.length = cs.val →
        rrd.length = cs.val → rel = dsl →
        (∀ e, validate_partition_layout rc rd rel = ok (.Err e) → r = .Err e) ∧
        (validate_partition_layout rc rd rel = ok (.Ok rel) →
          ∀ e, validate_partition_layout rrc rrd ssl = ok (.Err e) → r = .Err e) ∧
        (validate_partition_layout rc rd rel = ok (.Ok rel) →
          validate_partition_layout rrc rrd ssl = ok (.Ok ssl) →
          ((ssl.val * extra.val ≤ Usize.max ∧ dsl.val * extra.val ≤ Usize.max ∧
              ssl.val * extra.val * esz.val ≤ Usize.max ∧
              dsl.val * extra.val * esz.val ≤ Usize.max) →
            ∃ s d : Std.Usize, r = .Ok (s, d) ∧ s.val = ssl.val * extra.val ∧
              d.val = dsl.val * extra.val) ∧
          (¬ (ssl.val * extra.val ≤ Usize.max ∧ dsl.val * extra.val ≤ Usize.max ∧
              ssl.val * extra.val * esz.val ≤ Usize.max ∧
              dsl.val * extra.val * esz.val ≤ Usize.max) →
            r = .Err .SizeOverflow))) := by
  apply wp_spec_to_exists
  unfold validate_payload_layout
  by_cases hz : esz = 0#usize
  · simp only [hz, ↓reduceIte]; wp_ok ⟨fun _ => rfl, fun h => absurd (by simp) h, fun h => absurd (by simp) h⟩
  have hz' : esz.val ≠ 0 := fun h => hz (UScalar.eq_of_val_eq (by simpa using h))
  simp only [hz, ↓reduceIte]
  by_cases hstr : rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
      rrd.length = cs.val ∧ rel = dsl
  swap
  · simp only [usize_bne_iff]; simp only [Slice.len_val, ne_eq]
    split_ifs with e1 e2 e3 e4 e5 <;> first
      | (rw [WP.spec_ok]; exact ⟨fun h => absurd h hz', fun _ _ => rfl,
          fun _ a b c d e => absurd ⟨a, b, c, d, e⟩ hstr⟩)
      | exact absurd ⟨e1, e2, e3, e4, UScalar.eq_of_val_eq e5⟩ hstr
  obtain ⟨e1, e2, e3, e4, rfl⟩ := hstr
  simp only [usize_bne_false (x := Slice.len rc) (y := cs) (by simpa using e1),
    usize_bne_false (x := Slice.len rd) (y := cs) (by simpa using e2),
    usize_bne_false (x := Slice.len rrc) (y := cs) (by simpa using e3),
    usize_bne_false (x := Slice.len rrd) (y := cs) (by simpa using e4),
    bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
  have hstr : rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
      rrd.length = cs.val ∧ True := ⟨e1, e2, e3, e4, trivial⟩
  obtain ⟨r1, hr1, -⟩ := validate_partition_layout_spec rc rd rel
  obtain ⟨r2, hr2, -⟩ := validate_partition_layout_spec rrc rrd ssl
  wp_bind (show validate_partition_layout rc rd rel ⦃ x => x = r1 ⦄ by
    rw [hr1]; exact (WP.spec_ok _).2 rfl) => x hx; rw [hx]
  cases r1 with
  | Err err =>
    wp_try_err_mono (Std.Usize × Std.Usize) SpatialRemapKernelError err
    refine ⟨fun h => absurd h hz', fun _ h => absurd hstr h, fun _ _ _ _ _ _ => ⟨?_, ?_, ?_⟩⟩ <;>
      (intro a; rw [hr1] at *; first | (intro he; rw [hr1] at he; cases Result.ok_injective he; rfl) | cases Result.ok_injective a)
  | Ok v =>
    obtain rfl := validate_partition_layout_ok_eq rc rd rel v hr1
    wp_try_ok v
    wp_bind (show validate_partition_layout rrc rrd ssl ⦃ x => x = r2 ⦄ by
      rw [hr2]; exact (WP.spec_ok _).2 rfl) => y hy; rw [hy]
    cases r2 with
    | Err err =>
      wp_try_err_mono (Std.Usize × Std.Usize) SpatialRemapKernelError err
      refine ⟨fun h => absurd h hz', fun _ h => absurd hstr h, fun _ _ _ _ _ _ => ⟨?_, ?_, ?_⟩⟩
      · intro _ he; rw [hr1] at he; cases Result.ok_injective he
      · intro _ _ he; rw [hr2] at he; cases Result.ok_injective he; rfl
      · intro _ he; rw [hr2] at he; cases Result.ok_injective he
    | Ok w =>
      obtain rfl := validate_partition_layout_ok_eq rrc rrd ssl w hr2
      wp_try_ok w
      refine WP.spec_mono (P₀ := fun r =>
        ((w.val * extra.val ≤ Usize.max ∧ v.val * extra.val ≤ Usize.max ∧
            w.val * extra.val * esz.val ≤ Usize.max ∧
            v.val * extra.val * esz.val ≤ Usize.max) →
          ∃ s d : Std.Usize, r = .Ok (s, d) ∧ s.val = w.val * extra.val ∧
            d.val = v.val * extra.val) ∧
        (¬ (w.val * extra.val ≤ Usize.max ∧ v.val * extra.val ≤ Usize.max ∧
            w.val * extra.val * esz.val ≤ Usize.max ∧
            v.val * extra.val * esz.val ≤ Usize.max) →
          r = .Err .SizeOverflow)) ?_ (fun r ⟨hA, hB⟩ => ?_)
      · wp_checked_mul' h | s hs hsm
        · wp_ok ⟨fun hb => absurd hb.1 (by omega), fun _ => rfl⟩
        · wp_checked_mul' h | d hd hdm
          · wp_ok ⟨fun hb => absurd hb.2.1 (by omega), fun _ => rfl⟩
          · wp_checked_mul' h | t ht htm
            · simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
              rw [hs] at h; wp_ok ⟨fun hb => absurd hb.2.2.1 (by omega), fun _ => rfl⟩
            · simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte]
              wp_checked_mul' h | u hu hum
              · simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
                rw [hd] at h; wp_ok ⟨fun hb => absurd hb.2.2.2 (by omega), fun _ => rfl⟩
              · simp only [Option.isSome_some, ↓reduceIte]
                rw [hs] at ht htm; rw [hd] at hu hum
                wp_ok ⟨fun _ => ⟨s, d, rfl, hs, hd⟩, fun h => absurd ⟨hsm, hdm, htm, hum⟩ h⟩
      · refine ⟨fun h => absurd h hz', fun _ h => absurd hstr h, fun _ _ _ _ _ _ => ⟨?_, ?_, fun _ _ => ⟨hA, hB⟩⟩⟩
        · intro _ he; rw [hr1] at he; cases Result.ok_injective he
        · intro _ _ he; rw [hr2] at he; cases Result.ok_injective he

private lemma pd_vp_bound {n : ℕ} {cnt disp : ℕ → ℕ} {len : ℕ} (h : ValidPartition n cnt disp len)
    (p : ℕ) (hp : p < n) : disp p + cnt p ≤ len := by
  have mono : ∀ j, p + 1 + j ≤ n → disp (p + 1) ≤ disp (p + 1 + j) := by
    intro j
    induction j with
    | zero => intro _; exact le_rfl
    | succ j ih =>
      intro hj
      rw [← Nat.add_assoc, h.next (p + 1 + j) (by omega)]
      exact le_trans (ih (by omega)) (Nat.le_add_right _ _)
  have := mono (n - (p + 1)) (by omega)
  rw [show p + 1 + (n - (p + 1)) = n by omega, h.last, h.next p hp] at this
  exact this

private lemma pd_vp_scale {n : ℕ} {cnt disp : ℕ → ℕ} {len : ℕ} (h : ValidPartition n cnt disp len)
    (e : ℕ) (cnt' disp' : ℕ → ℕ) (len' : ℕ) (hc : ∀ p < n, cnt' p = cnt p * e)
    (hd : ∀ p ≤ n, disp' p = disp p * e) (hl : len' = len * e) :
    ValidPartition n cnt' disp' len' where
  first := by rw [hd 0 (Nat.zero_le _), h.first, Nat.zero_mul]
  next p hp := by rw [hd (p + 1) hp, hd p hp.le, hc p hp, h.next p hp, Nat.add_mul]
  last := by rw [hd n le_rfl, h.last, hl]

private lemma pd_map_get (l : List ℤ) (e : ℕ) (p : ℕ) (hp : p < l.length) :
    (l.map (· * (e : ℤ)))[p]! = l[p]! * e := by
  rw [getElem!_pos _ p (by simpa using hp), getElem!_pos l p hp, List.getElem_map]

private lemma pd_toNat_mul (x : ℤ) (e : ℕ) (hx : 0 ≤ x) : (x * e).toNat = x.toNat * e := by
  apply Int.ofNat_inj.1
  push_cast
  rw [Int.toNat_of_nonneg (mul_nonneg hx (by positivity)), Int.toNat_of_nonneg hx]

private lemma pd_scaleErr_none (x y e : ℕ) (hx : ((x * e : ℕ) : ℤ) ≤ I32.max)
    (hy : ((y * e : ℕ) : ℤ) ≤ I32.max) : scaleErr x y e = none := by
  have hU := i32_max_le_usize
  have s1 : ¬ (Usize.max < x * e ∨ Usize.max < y * e) := by
    rintro (h | h) <;> have := (Nat.cast_lt (α := ℤ)).2 h <;> omega
  have s2 : ¬ (I32.max < ((x * e : ℕ) : ℤ) ∨ I32.max < ((y * e : ℕ) : ℤ)) := by omega
  simp only [scaleErr, s1, s2, ↓reduceIte]

private lemma pd_cast_toNat (x : ℤ) (e : ℕ) (hx : 0 ≤ x) : ((x.toNat * e : ℕ) : ℤ) = x * e := by
  push_cast
  rw [Int.toNat_of_nonneg hx]

private lemma pd_peer_none (a b c d : List ℤ) (e p : ℕ) (ha : 0 ≤ a[p]!) (hb : 0 ≤ b[p]!)
    (hc : 0 ≤ c[p]!) (hd : 0 ≤ d[p]!) (hA : a[p]! * e ≤ I32.max) (hB : b[p]! * e ≤ I32.max)
    (hC : c[p]! * e ≤ I32.max) (hD : d[p]! * e ≤ I32.max) :
    peerFailure a b c d e p = none := by
  have h1 : ¬ (a[p]! < 0 ∨ b[p]! < 0 ∨ c[p]! < 0 ∨ d[p]! < 0) := by omega
  unfold peerFailure
  rw [pd_scaleErr_none _ _ _ (by rw [pd_cast_toNat _ _ ha]; exact hA)
      (by rw [pd_cast_toNat _ _ hb]; exact hB),
    pd_scaleErr_none _ _ _ (by rw [pd_cast_toNat _ _ hc]; exact hC)
      (by rw [pd_cast_toNat _ _ hd]; exact hD)]
  simp only [h1, ↓reduceIte]

private lemma pd_peer_mpi (a b c d : List ℤ) (e p : ℕ) (ha : 0 ≤ a[p]!) (hb : 0 ≤ b[p]!)
    (hc : 0 ≤ c[p]!) (hd : 0 ≤ d[p]!) (hA : (a[p]!).toNat * e ≤ Usize.max)
    (hB : (b[p]!).toNat * e ≤ Usize.max) (hC : (c[p]!).toNat * e ≤ Usize.max)
    (hD : (d[p]!).toNat * e ≤ Usize.max)
    (hnot : ¬ (a[p]! * e ≤ I32.max ∧ b[p]! * e ≤ I32.max ∧ c[p]! * e ≤ I32.max ∧
      d[p]! * e ≤ I32.max)) :
    ∃ sent, peerFailure a b c d e p = some (.MpiCountOverflow, sent) := by
  have h1 : ¬ (a[p]! < 0 ∨ b[p]! < 0 ∨ c[p]! < 0 ∨ d[p]! < 0) := by omega
  have sab : ¬ (Usize.max < (a[p]!).toNat * e ∨ Usize.max < (b[p]!).toNat * e) := by omega
  have scd : ¬ (Usize.max < (c[p]!).toNat * e ∨ Usize.max < (d[p]!).toNat * e) := by omega
  have ka := pd_cast_toNat _ e ha
  have kb := pd_cast_toNat _ e hb
  have kc := pd_cast_toNat _ e hc
  have kd := pd_cast_toNat _ e hd
  unfold peerFailure scaleErr
  by_cases hab : a[p]! * e ≤ I32.max ∧ b[p]! * e ≤ I32.max
  · have tab : ¬ (I32.max < (((a[p]!).toNat * e : ℕ) : ℤ) ∨
        I32.max < (((b[p]!).toNat * e : ℕ) : ℤ)) := by rw [ka, kb]; omega
    have tcd : I32.max < (((c[p]!).toNat * e : ℕ) : ℤ) ∨
        I32.max < (((d[p]!).toNat * e : ℕ) : ℤ) := by rw [kc, kd]; omega
    exact ⟨true, by simp only [h1, sab, tab, scd, tcd, ↓reduceIte]⟩
  · have tab : I32.max < (((a[p]!).toNat * e : ℕ) : ℤ) ∨
        I32.max < (((b[p]!).toNat * e : ℕ) : ℤ) := by rw [ka, kb]; omega
    exact ⟨false, by simp only [h1, sab, tab, ↓reduceIte]⟩

private lemma pd_scaled_vp {n base : ℕ} {sc sd a b : Slice Std.I32} {outLen : Std.Usize} {e : ℕ}
    (hsc : sc.length = n) (hsd : sd.length = n) (hout : outLen.val = base * e)
    (hnn : ∀ p < n, 0 ≤ (ivals sc)[p]! ∧ 0 ≤ (ivals sd)[p]!)
    (hvp : ValidPartition n (fun p => ((ivals sc)[p]!).toNat) (sentinelDisp (ivals sd) n base) base)
    (hA : ivals a = (ivals sc).map (· * (e : ℤ))) (hB : ivals b = (ivals sd).map (· * (e : ℤ))) :
    ValidPartition n (fun p => ((ivals a)[p]!).toNat)
        (sentinelDisp (ivals b) n outLen.val) outLen.val ∧
      validate_partition_layout a b outLen = ok (.Ok outLen) := by
  have hla : a.length = n := by simpa [hsc] using congrArg List.length hA
  have hlb : b.length = n := by simpa [hsd] using congrArg List.length hB
  have hgA : ∀ p < n, (ivals a)[p]! = (ivals sc)[p]! * e := fun p hp => by
    rw [hA, pd_map_get _ _ _ (by simp [hsc, hp])]
  have hgB : ∀ p < n, (ivals b)[p]! = (ivals sd)[p]! * e := fun p hp => by
    rw [hB, pd_map_get _ _ _ (by simp [hsd, hp])]
  have hvp' : ValidPartition n (fun p => ((ivals a)[p]!).toNat)
      (sentinelDisp (ivals b) n outLen.val) outLen.val := by
    refine pd_vp_scale hvp e _ _ _ (fun p hp => ?_) (fun p _ => ?_) hout
    · rw [hgA p hp, pd_toNat_mul _ _ (hnn p hp).1]
    · unfold sentinelDisp
      split_ifs with hpn
      · rw [hgB p hpn, pd_toNat_mul _ _ (hnn p hpn).2]
      · exact hout
  refine ⟨hvp', (validate_partition_layout_iff_validPartition a b outLen).2
    ⟨by omega, fun p hp => ?_, hla ▸ hvp'⟩⟩
  rw [hgA p (hla ▸ hp), hgB p (hla ▸ hp)]
  exact ⟨mul_nonneg (hnn p (hla ▸ hp)).1 (by positivity),
    mul_nonneg (hnn p (hla ▸ hp)).2 (by positivity)⟩

/-- After `validate_payload_layout` accepts, `fill_scaled_payload_layout` either reports
`MpiCountOverflow` for a scaled entry above `i32::MAX` or writes the scaled request
partitions, which are exact `ValidPartition`s of the payload send buffer
`[0, source_spatial_len * extra_count)` and receive buffer
`[0, destination_spatial_len * extra_count)`. -/
theorem payload_layout_refines_spec (rrc rrd rc rd : Slice Std.I32)
    (rel ssl dsl extra esz cs sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (hv : validate_payload_layout rrc rrd rc rd rel ssl dsl extra esz cs =
      ok (.Ok (sendLen, recvLen)))
    (hout : sc.length = cs.val ∧ sd.length = cs.val ∧ rcc.length = cs.val ∧
      rcd.length = cs.val) :
    esz.val ≠ 0 ∧ sendLen.val = ssl.val * extra.val ∧ recvLen.val = dsl.val * extra.val ∧
      sendLen.val * esz.val ≤ Usize.max ∧ recvLen.val * esz.val ≤ Usize.max ∧
      ∃ r sc' sd' rcc' rcd',
        fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
          ok (r, sc', sd', rcc', rcd') ∧
        ((∀ p < cs.val, (ivals rrc)[p]! * extra.val ≤ I32.max ∧
            (ivals rrd)[p]! * extra.val ≤ I32.max ∧ (ivals rc)[p]! * extra.val ≤ I32.max ∧
            (ivals rd)[p]! * extra.val ≤ I32.max) →
          r = .Ok () ∧
            ivals sc' = (ivals rrc).map (· * (extra.val : ℤ)) ∧
            ivals sd' = (ivals rrd).map (· * (extra.val : ℤ)) ∧
            ivals rcc' = (ivals rc).map (· * (extra.val : ℤ)) ∧
            ivals rcd' = (ivals rd).map (· * (extra.val : ℤ)) ∧
            ValidPartition cs.val (fun p => ((ivals sc')[p]!).toNat)
              (sentinelDisp (ivals sd') cs.val sendLen.val) sendLen.val ∧
            ValidPartition cs.val (fun p => ((ivals rcc')[p]!).toNat)
              (sentinelDisp (ivals rcd') cs.val recvLen.val) recvLen.val) ∧
        (¬ (∀ p < cs.val, (ivals rrc)[p]! * extra.val ≤ I32.max ∧
            (ivals rrd)[p]! * extra.val ≤ I32.max ∧ (ivals rc)[p]! * extra.val ≤ I32.max ∧
            (ivals rd)[p]! * extra.val ≤ I32.max) →
          r = .Err .MpiCountOverflow) := by
  obtain ⟨r, hr, hP1, hP2, hP3⟩ := validate_payload_layout_spec rrc rrd rc rd rel ssl dsl extra esz cs
  rw [hv] at hr
  have hr' := Result.ok_injective hr
  subst hr'
  have hz : esz.val ≠ 0 := fun h => by cases hP1 h
  have hs : rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
      rrd.length = cs.val ∧ rel = dsl := by
    by_contra h
    cases hP2 hz h
  obtain ⟨e1, e2, e3, e4, e5⟩ := hs
  obtain ⟨hA, hB, hC⟩ := hP3 hz e1 e2 e3 e4 e5
  have hr1 : validate_partition_layout rc rd rel = ok (.Ok rel) := by
    obtain ⟨r1, hr1, -⟩ := validate_partition_layout_spec rc rd rel
    cases r1 with
    | Err e => cases hA e hr1
    | Ok v => rw [hr1, validate_partition_layout_ok_eq rc rd rel v hr1]
  have hr2 : validate_partition_layout rrc rrd ssl = ok (.Ok ssl) := by
    obtain ⟨r2, hr2, -⟩ := validate_partition_layout_spec rrc rrd ssl
    cases r2 with
    | Err e => cases hB hr1 e hr2
    | Ok v => rw [hr2, validate_partition_layout_ok_eq rrc rrd ssl v hr2]
  obtain ⟨hC1, hC2⟩ := hC hr1 hr2
  have hb : ssl.val * extra.val ≤ Usize.max ∧ dsl.val * extra.val ≤ Usize.max ∧
      ssl.val * extra.val * esz.val ≤ Usize.max ∧ dsl.val * extra.val * esz.val ≤ Usize.max := by
    by_contra h
    cases hC2 h
  obtain ⟨s, d, hsd, hs, hd⟩ := hC1 hb
  simp only [core.result.Result.Ok.injEq, Prod.mk.injEq] at hsd
  obtain ⟨rfl, rfl⟩ := hsd
  refine ⟨hz, hs, hd, by rw [hs]; exact hb.2.2.1, by rw [hd]; exact hb.2.2.2, ?_⟩
  subst e5
  obtain ⟨-, hnn1, hvp1⟩ := (validate_partition_layout_iff_validPartition rc rd rel).1 hr1
  obtain ⟨-, hnn2, hvp2⟩ := (validate_partition_layout_iff_validPartition rrc rrd ssl).1 hr2
  obtain ⟨o1, o2, o3, o4⟩ := hout
  have hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length := by omega
  obtain ⟨⟨r', a', b', c', d'⟩, hfill, -⟩ :=
    wp_spec_to_exists (pd_fill_spec ⟨rrc, rrd, rc, rd, sc, sd, rcc, rcd⟩ extra sendLen recvLen hlen)
  have hn1 : ∀ p < cs.val, 0 ≤ (ivals rc)[p]! ∧ 0 ≤ (ivals rd)[p]! :=
    fun p hp => hnn1 p (by omega)
  have hn2 : ∀ p < cs.val, 0 ≤ (ivals rrc)[p]! ∧ 0 ≤ (ivals rrd)[p]! :=
    fun p hp => hnn2 p (by omega)
  rw [e1] at hvp1
  rw [e3] at hvp2
  refine ⟨r', a', b', c', d', hfill, ?_, ?_⟩
  · intro hall
    have hnone : ∀ p < rrc.length,
        peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p = none := by
      intro p hp
      obtain ⟨q1, q2, q3, q4⟩ := hall p (by omega)
      exact pd_peer_none _ _ _ _ _ _ (hn2 p (by omega)).1 (hn2 p (by omega)).2
        (hn1 p (by omega)).1 (hn1 p (by omega)).2 q1 q2 q3 q4
    obtain ⟨r'', a'', b'', c'', d'', hf2, hA', hB', hC', hD', r₁, r₂, hr₁, hr₂, hrr⟩ :=
      fill_scaled_payload_layout_scaled rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd hlen hnone
    rw [hfill] at hf2
    have heq := Result.ok_injective hf2
    simp only [Prod.mk.injEq] at heq
    obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := heq
    obtain ⟨hvpS, hvS⟩ := pd_scaled_vp e3 e4 hs hn2 hvp2 hA' hB'
    obtain ⟨hvpR, hvR⟩ := pd_scaled_vp e1 e2 hd hn1 hvp1 hC' hD'
    rw [hvS] at hr₁; rw [hvR] at hr₂
    cases Result.ok_injective hr₁; cases Result.ok_injective hr₂
    exact ⟨hrr, hA', hB', hC', hD', hvpS, hvpR⟩
  · intro hnot
    classical
    have hex : ∃ k, k < cs.val ∧ ¬ ((ivals rrc)[k]! * extra.val ≤ I32.max ∧
        (ivals rrd)[k]! * extra.val ≤ I32.max ∧ (ivals rc)[k]! * extra.val ≤ I32.max ∧
        (ivals rd)[k]! * extra.val ≤ I32.max) := by
      by_contra hne
      exact hnot fun p hp => by
        by_contra hc
        exact hne ⟨p, hp, hc⟩
    obtain ⟨hk, hkc⟩ := Nat.find_spec hex
    have hmin := fun p (hp : p < Nat.find hex) => Nat.find_min hex hp
    have hbd : ∀ p < cs.val, ((ivals rrc)[p]!).toNat * extra.val ≤ Usize.max ∧
        ((ivals rrd)[p]!).toNat * extra.val ≤ Usize.max ∧
        ((ivals rc)[p]!).toNat * extra.val ≤ Usize.max ∧
        ((ivals rd)[p]!).toNat * extra.val ≤ Usize.max := by
      intro p hp
      have q2 := pd_vp_bound hvp2 p hp
      have q1 := pd_vp_bound hvp1 p hp
      simp only [sentinelDisp, hp, ↓reduceIte] at q1 q2
      exact ⟨le_trans (Nat.mul_le_mul_right _ (by omega)) hb.1,
        le_trans (Nat.mul_le_mul_right _ (by omega)) hb.1,
        le_trans (Nat.mul_le_mul_right _ (by omega)) hb.2.1,
        le_trans (Nat.mul_le_mul_right _ (by omega)) hb.2.1⟩
    obtain ⟨sent, hfk⟩ := pd_peer_mpi _ _ _ _ _ _ (hn2 _ hk).1 (hn2 _ hk).2 (hn1 _ hk).1
      (hn1 _ hk).2 (hbd _ hk).1 (hbd _ hk).2.1 (hbd _ hk).2.2.1 (hbd _ hk).2.2.2 hkc
    have hbefore : ∀ p < Nat.find hex,
        peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p = none := by
      intro p hp
      have hpc : p < cs.val := by omega
      have hcond := hmin p hp
      simp only [hpc, true_and, not_not] at hcond
      obtain ⟨q1, q2, q3, q4⟩ := hcond
      exact pd_peer_none _ _ _ _ _ _ (hn2 p hpc).1 (hn2 p hpc).2 (hn1 p hpc).1 (hn1 p hpc).2
        q1 q2 q3 q4
    obtain ⟨a'', b'', c'', d'', hf2, -⟩ :=
      fill_scaled_payload_layout_peer_failure rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd hlen
        (Nat.find hex) (by omega) _ sent hfk hbefore
    rw [hfill] at hf2
    have heq := Result.ok_injective hf2
    simp only [Prod.mk.injEq] at heq
    exact heq.1

end PencilSpec.Impl.Array.SpatialRemap.PayloadLayout
