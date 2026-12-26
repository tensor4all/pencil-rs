import Aeneas
import PencilSpec.Spec.Array.Remap
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.SpatialRemap.Routing
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.SpatialRemapKernel

/-! Refinement of `prefix_displacements` to the exclusive prefix sums, and of
`validate_partition_layout` to acceptance exactly for `ValidPartition` with nonnegative entries. -/
namespace PencilSpec.Impl.Array.SpatialRemap.Partition

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Algorithm.Array.SpatialRemap.Routing PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.SpatialRemapKernel

/-! ## Partition predicates and prefix sums -/

/-- The exclusive prefix sum of the first `p` entries. -/
def prefixSum (c : List ℤ) (p : ℕ) : ℤ := (c.take p).sum

/-- Peer `p` passes `prefix_displacements`' checks: a nonnegative count and a displacement
that fits `i32`. -/
def PrefixPeerOk (c : List ℤ) (p : ℕ) : Prop := 0 ≤ c[p]! ∧ prefixSum c p ≤ I32.max

/-- Peer `q` passes every check of `validate_partition_layout`: nonnegative entries, the
displacement is the prefix sum, and the segment ends within `len`. -/
def SegmentOk (c d : List ℤ) (len : ℕ) (q : ℕ) : Prop :=
  0 ≤ c[q]! ∧ 0 ≤ d[q]! ∧ d[q]! = prefixSum c q ∧ prefixSum c (q + 1) ≤ len

/-- The displacement function with the sentinel `len` at `n`, as in `ValidPartition`. -/
def sentinelDisp (d : List ℤ) (n len : ℕ) (p : ℕ) : ℕ := if p < n then (d[p]!).toNat else len

private lemma pc_prefixSum_succ (c : List ℤ) (p : ℕ) :
    prefixSum c (p + 1) = prefixSum c p + c[p]! := by
  unfold prefixSum
  rw [List.take_add_one]
  cases h : c[p]? <;> simp [h, List.getElem!_eq_getElem?_getD]

private lemma pc_set_append_drop (l1 l2 : List ℤ) (k : ℕ) (x : ℤ) (h1 : l1.length = k)
    (h2 : k < l2.length) : (l1 ++ l2.drop k).set k x = l1 ++ x :: l2.drop (k + 1) := by
  subst h1
  rw [List.set_append_right _ _ (le_refl _), Nat.sub_self, List.drop_eq_getElem_cons h2]
  rfl

private lemma pc_write_prefix_spec (counts disps : Slice Std.I32)
    (h : counts.length = disps.length) :
    write_prefix counts disps ⦃ res =>
      res.2.length = disps.length ∧
      (((∀ p < counts.length, PrefixPeerOk (ivals counts) p) ∧ ∃ total : Std.Usize,
          res.1 = .Ok total ∧ (total.val : ℤ) = (ivals counts).sum ∧
          ivals res.2 = (List.range counts.length).map (prefixSum (ivals counts))) ∨
        (∃ k < counts.length, ¬ PrefixPeerOk (ivals counts) k ∧
          (∀ p < k, PrefixPeerOk (ivals counts) p) ∧ res.1 = .Err .MpiCountOverflow ∧
          ivals res.2 = (List.range k).map (prefixSum (ivals counts)) ++
            (ivals disps).drop k)) ⦄ := by
  wp_loop write_prefix write_prefix_loop
    measure (fun st : Slice Std.I32 × Std.Usize × Std.Usize => counts.length - st.2.2.val)
    inv (fun st => st.2.2.val ≤ counts.length ∧ st.1.length = disps.length ∧
      (st.2.1.val : ℤ) = prefixSum (ivals counts) st.2.2.val ∧
      (∀ p < st.2.2.val, PrefixPeerOk (ivals counts) p) ∧
      ivals st.1 = (List.range st.2.2.val).map (prefixSum (ivals counts)) ++
        (ivals disps).drop st.2.2.val)
  · rintro ⟨s, total, i⟩ ⟨hi, hsl, htot, hok, hs⟩
    dsimp only at hi hsl htot hok hs ⊢
    unfold write_prefix_loop.body
    by_cases hlt : i.val < counts.length
    · have hlt' : i < Slice.len counts := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      wp_bind (Slice.index_usize_spec counts i hlt) => x hx
      have hc : (ivals counts)[i.val]! = x.val := by rw [hx]; exact ivals_get counts i.val hlt
      have hxb : x.val ≤ I32.max := by scalar_tac
      by_cases hneg : x.val < 0
      · have h0 : x < 0#i32 := by simpa using hneg
        simp only [h0, ↓reduceIte, WP.spec_ok]
        exact ⟨hsl, Or.inr ⟨i.val, hlt, fun hp => by have := hp.1; omega, hok, trivial, hs⟩⟩
      have h0 : ¬ x < 0#i32 := by simpa using hneg
      simp only [h0, ↓reduceIte, lift, bind_ok]
      have hmax := hcast_i32_max_int
      by_cases hbig : I32.max < (total.val : ℤ)
      · have h1 : total > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv]; omega
        simp only [h1, ↓reduceIte, WP.spec_ok]
        exact ⟨hsl, Or.inr ⟨i.val, hlt, fun hp => by have := hp.2; omega, hok, trivial, hs⟩⟩
      have h1 : ¬ total > IScalar.hcast .Usize core.num.I32.MAX := by
        rw [gt_iff_lt, UScalar.lt_equiv]; omega
      simp only [h1, ↓reduceIte]
      wp_bind
        (Slice.index_mut_usize_spec s i (by
        have h1 : s.val.length = disps.val.length := hsl
        have h2 : counts.val.length = disps.val.length := h
        have h3 : i.val < counts.val.length := hlt
        show i.val < s.val.length; omega))
        as ⟨_, back⟩ ⟨_, rfl⟩
      have hcnt := hcast_i32_usize_int x (by omega)
      have hw := hcast_usize_i32_int total (by omega)
      have hc2 := Usize.checked_add_bv_spec total (IScalar.hcast .Usize x)
      cases hm : Usize.checked_add total (IScalar.hcast .Usize x) with
      | none =>
        rw [hm] at hc2
        have := usize_max_ge
        have := I32.max_eq
        omega
      | some v =>
        rw [hm] at hc2
        obtain ⟨_, hv, _⟩ := hc2
        simp only
        wp_add_one_slice counts i hlt as i1 hi1'
        simp only [WP.spec_ok]
        refine ⟨⟨by omega, by simpa using hsl, ?_, ?_, ?_⟩, by omega⟩
        · rw [hi1', pc_prefixSum_succ, hc, ← htot]; push_cast [hv]; omega
        · intro p hp
          rcases Nat.lt_succ_iff_lt_or_eq.1 (hi1' ▸ hp) with hp | rfl
          · exact hok p hp
          · exact ⟨by rw [hc]; omega, by omega⟩
        · rw [hi1', List.range_succ, List.map_append, List.append_assoc]
          have hdl : i.val < (ivals disps).length := by rw [ivals_length]; omega
          rw [ivals_set, hs, pc_set_append_drop _ _ _ _ (by simp) hdl, hw, htot]
          rfl
    · have hge : ¬ i < Slice.len counts := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hi' : i.val = counts.length := by omega
      have hn : (ivals counts).take counts.length = ivals counts := by
        rw [List.take_of_length_le (by rw [ivals_length])]
      refine ⟨hsl, Or.inl ⟨fun p hp => hok p (by omega), total, rfl, ?_, ?_⟩⟩
      · rw [htot, hi', prefixSum, hn]
      · rw [hs, hi', List.drop_of_length_le (by rw [ivals_length]; omega), List.append_nil]
  · exact ⟨by simp, rfl, by simp [prefixSum], by simp, by simp⟩

private lemma pc_partition_end_spec (counts disps : Slice Std.I32) (len : Std.Usize)
    (h : counts.length = disps.length) :
    partition_end counts disps len ⦃ r =>
      ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
        ∃ v : Std.Usize, r = .Ok v ∧ (v.val : ℤ) = prefixSum (ivals counts) counts.length) ∨
      (∃ k < counts.length, (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
        ¬ SegmentOk (ivals counts) (ivals disps) len.val k ∧
        (((ivals counts)[k]! < 0 ∨ (ivals disps)[k]! < 0) ∧ r = .Err .MpiCountOverflow ∨
          0 ≤ (ivals counts)[k]! ∧ 0 ≤ (ivals disps)[k]! ∧ r = .Err .StructuralInconsistency)) ⦄ := by
  wp_loop partition_end partition_end_loop
    measure (fun st : Std.Usize × Std.Usize => counts.length - st.2.val)
    inv (fun st => st.2.val ≤ counts.length ∧
      (st.1.val : ℤ) = prefixSum (ivals counts) st.2.val ∧
      (∀ q < st.2.val, SegmentOk (ivals counts) (ivals disps) len.val q))
  · rintro ⟨next, i⟩ ⟨hi, hnext, hok⟩
    dsimp only at hi hnext hok ⊢
    unfold partition_end_loop.body
    by_cases hlt : i.val < counts.length
    · have hlt' : i < Slice.len counts := by simpa using hlt
      have hlt2 : i.val < disps.val.length := by
        have h2 : counts.val.length = disps.val.length := h
        have h3 : i.val < counts.val.length := hlt
        omega
      simp only [hlt', ↓reduceIte]
      wp_bind (Slice.index_usize_spec counts i hlt) => x hx
      wp_bind (Slice.index_usize_spec disps i hlt2) => y hy
      have hc : (ivals counts)[i.val]! = x.val := by rw [hx]; exact ivals_get counts i.val hlt
      have hd : (ivals disps)[i.val]! = y.val := by rw [hy]; exact ivals_get disps i.val hlt2
      have hxb : x.val ≤ I32.max := by scalar_tac
      have hyb : y.val ≤ I32.max := by scalar_tac
      by_cases hneg : x.val < 0
      · have h0 : x < 0#i32 := by simpa using hneg
        simp only [h0, ↓reduceIte, WP.spec_ok]
        exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.1; omega,
          Or.inl ⟨Or.inl (by omega), trivial⟩⟩
      have h0 : ¬ x < 0#i32 := by simpa using hneg
      simp only [h0, ↓reduceIte]
      by_cases hneg' : y.val < 0
      · have h1 : y < 0#i32 := by simpa using hneg'
        simp only [h1, ↓reduceIte, WP.spec_ok]
        exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.2.1; omega,
          Or.inl ⟨Or.inr (by omega), trivial⟩⟩
      have h1 : ¬ y < 0#i32 := by simpa using hneg'
      simp only [h1, ↓reduceIte, lift, bind_ok]
      have hyc := hcast_i32_usize_int y (by omega)
      have hxc := hcast_i32_usize_int x (by omega)
      by_cases hne : y.val = (next.val : ℤ)
      · have h2 : IScalar.hcast .Usize y = next := UScalar.eq_of_val_eq (by omega)
        simp only [h2, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
        have hc2 := Usize.checked_add_bv_spec next (IScalar.hcast .Usize x)
        cases hm : Usize.checked_add next (IScalar.hcast .Usize x) with
        | none =>
          rw [hm] at hc2
          have := usize_max_ge
          have := I32.max_eq
          omega
        | some v =>
          rw [hm] at hc2
          obtain ⟨_, hv, _⟩ := hc2
          have hsucc : prefixSum (ivals counts) (i.val + 1) = v.val := by
            rw [pc_prefixSum_succ, hc, ← hnext]; push_cast [hv]; omega
          simp only
          by_cases hbig : len.val < v.val
          · have h3 : v > len := by rw [gt_iff_lt, UScalar.lt_equiv]; exact hbig
            simp only [h3, ↓reduceIte, WP.spec_ok]
            exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.2.2.2; omega,
              Or.inr ⟨by omega, by omega, trivial⟩⟩
          · have h3 : ¬ v > len := by rw [gt_iff_lt, UScalar.lt_equiv]; exact hbig
            simp only [h3, ↓reduceIte]
            wp_add_one_slice counts i hlt as i1 hi1'
            simp only [WP.spec_ok]
            refine ⟨⟨by omega, by rw [hi1', hsucc], ?_⟩, by omega⟩
            intro q hq
            rcases Nat.lt_succ_iff_lt_or_eq.1 (hi1' ▸ hq) with hq | rfl
            · exact hok q hq
            · exact ⟨by omega, by omega, by omega, by omega⟩
      · have h2 : IScalar.hcast .Usize y ≠ next := fun e => hne (by rw [← hyc, e])
        simp only [bne_iff_ne, ne_eq, h2, not_false_eq_true, ↓reduceIte, WP.spec_ok]
        exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.2.2.1; omega,
          Or.inr ⟨by omega, by omega, trivial⟩⟩
    · have hge : ¬ i < Slice.len counts := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hi' : i.val = counts.length := by omega
      exact Or.inl ⟨fun q hq => hok q (by omega), next, rfl, by rw [hnext, hi']⟩
  · exact ⟨by simp, by simp [prefixSum], by simp⟩

private lemma pc_first_unique {P : ℕ → Prop} {k k' : ℕ} (hk : ¬ P k) (hpk : ∀ p < k, P p)
    (hk' : ¬ P k') (hpk' : ∀ p < k', P p) : k = k' := by
  rcases lt_trichotomy k k' with hlt | heq | hgt
  · exact absurd (hpk' k hlt) hk
  · exact heq
  · exact absurd (hpk k' hgt) hk'

private lemma pc_first_fail {P : ℕ → Prop} {n : ℕ} (h : ¬ ∀ p < n, P p) :
    ∃ k < n, ¬ P k ∧ ∀ p < k, P p := by
  classical
  push Not at h
  refine ⟨Nat.find h, (Nat.find_spec h).1, (Nat.find_spec h).2, fun p hp => ?_⟩
  have := Nat.find_min h hp
  push Not at this
  exact this (by have := (Nat.find_spec h).1; omega)

private lemma pc_nonneg_all {c : List ℤ} (h : ∀ p < c.length, 0 ≤ c[p]!) (p : ℕ) : 0 ≤ c[p]! := by
  by_cases hp : p < c.length
  · exact h p hp
  · rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_none (Nat.not_lt.1 hp)]
    rfl

private lemma pc_prefixSum_mono {c : List ℤ} (h : ∀ p : ℕ, 0 ≤ c[p]!) {a b : ℕ} (hab : a ≤ b) :
    prefixSum c a ≤ prefixSum c b := by
  induction b, hab using Nat.le_induction with
  | base => exact le_refl _
  | succ b _ ih => rw [pc_prefixSum_succ]; have := h b; omega

private lemma pc_prefixSum_length (c : List ℤ) : prefixSum c c.length = c.sum := by
  rw [prefixSum, List.take_length]

private lemma pc_vpl_spec (counts disps : Slice Std.I32) (len : Std.Usize) :
    validate_partition_layout counts disps len ⦃ r =>
      (counts.length ≠ disps.length → r = .Err .StructuralInconsistency) ∧
      (counts.length = disps.length →
        ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
          (prefixSum (ivals counts) counts.length = len.val → r = .Ok len) ∧
          (prefixSum (ivals counts) counts.length ≠ len.val →
            r = .Err .StructuralInconsistency)) ∨
        (∃ k < counts.length, (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
          ¬ SegmentOk (ivals counts) (ivals disps) len.val k ∧
          (((ivals counts)[k]! < 0 ∨ (ivals disps)[k]! < 0) ∧ r = .Err .MpiCountOverflow ∨
            0 ≤ (ivals counts)[k]! ∧ 0 ≤ (ivals disps)[k]! ∧
              r = .Err .StructuralInconsistency))) ⦄ := by
  unfold validate_partition_layout
  by_cases h : counts.length = disps.length
  · have h' := (slice_len_eq_iff counts disps).2 h
    simp only [h', bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    wp_bind (pc_partition_end_spec counts disps len h) => r hr
    cases r with
    | Ok v =>
      wp_try_ok v
      rcases hr with ⟨hall, v', hv', hvs⟩ | ⟨k, hk, hpre, hnk, hr⟩
      · cases hv'
        by_cases hvl : v = len
        · subst hvl
          simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨fun hn => absurd h hn, fun _ => Or.inl ⟨hall, fun _ => trivial,
            fun hn => absurd (by rw [← hvs]) hn⟩⟩
        · simp only [bne_iff_ne, ne_eq, hvl, not_false_eq_true, ↓reduceIte, WP.spec_ok]
          refine ⟨fun hn => absurd h hn, fun _ => Or.inl ⟨hall, fun he => ?_, fun _ => trivial⟩⟩
          exact absurd (UScalar.eq_of_val_eq (by omega)) hvl
      · rcases hr with ⟨_, hr⟩ | ⟨_, _, hr⟩ <;> cases hr
    | Err e =>
      wp_try_err_mono Std.Usize SpatialRemapKernelError e
      refine ⟨fun hn => absurd h hn, fun _ => ?_⟩
      rcases hr with ⟨_, v', hv', _⟩ | ⟨k, hk, hpre, hnk, hr⟩
      · cases hv'
      · refine Or.inr ⟨k, hk, hpre, hnk, ?_⟩
        rcases hr with ⟨hneg, hr⟩ | ⟨h1, h2, hr⟩
        · cases hr; exact Or.inl ⟨hneg, rfl⟩
        · cases hr; exact Or.inr ⟨h1, h2, rfl⟩
  · have h' : Slice.len counts ≠ Slice.len disps := fun e => h ((slice_len_eq_iff counts disps).1 e)
    simp only [bne_iff_ne, ne_eq, h', not_false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨fun _ => trivial, fun hn => absurd hn h⟩

/-! ## `prefix_displacements` -/

theorem prefix_displacements_length_mismatch (counts disps : Slice Std.I32)
    (h : counts.length ≠ disps.length) :
    prefix_displacements counts disps = ok (.Err .StructuralInconsistency, disps) := by
  simp [prefix_displacements, slice_len_ne_true h]

theorem prefix_displacements_spec (counts disps : Slice Std.I32)
    (h : counts.length = disps.length) :
    ∃ r d', prefix_displacements counts disps = ok (r, d') ∧ d'.length = disps.length ∧
      ((∀ p < counts.length, PrefixPeerOk (ivals counts) p) →
        ∃ total : Std.Usize, r = .Ok total ∧ (total.val : ℤ) = (ivals counts).sum ∧
          ivals d' = (List.range counts.length).map (prefixSum (ivals counts))) ∧
      (∀ k < counts.length, ¬ PrefixPeerOk (ivals counts) k →
        (∀ p < k, PrefixPeerOk (ivals counts) p) →
        r = .Err .MpiCountOverflow ∧
          ivals d' = (List.range k).map (prefixSum (ivals counts)) ++ (ivals disps).drop k) := by
  have h' := (slice_len_eq_iff counts disps).2 h
  obtain ⟨⟨r, d'⟩, hres, hl, hpost⟩ := wp_spec_to_exists (pc_write_prefix_spec counts disps h)
  refine ⟨r, d', ?_, hl, ?_, ?_⟩
  · simp only [prefix_displacements, h', bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    exact hres
  · intro hall
    rcases hpost with ⟨_, hok⟩ | ⟨k, hk, hnk, _⟩
    · exact hok
    · exact absurd (hall k hk) hnk
  · intro k hk hnk hpre
    rcases hpost with ⟨hall, _⟩ | ⟨k', _, hnk', hpre', hr, hd⟩
    · exact absurd (hall k hk) hnk
    · obtain rfl := pc_first_unique hnk hpre hnk' hpre'
      exact ⟨hr, hd⟩

theorem prefix_displacements_valid_partition (counts disps d' : Slice Std.I32)
    (total : Std.Usize) (h : prefix_displacements counts disps = ok (.Ok total, d')) :
    (∀ p < counts.length, (ivals d')[p]! = prefixSum (ivals counts) p) ∧
      (total.val : ℤ) = (ivals counts).sum ∧
      validate_partition_layout counts d' total = ok (.Ok total) := by
  by_cases hlen : counts.length = disps.length
  swap
  · rw [prefix_displacements_length_mismatch _ _ hlen] at h
    cases Result.ok_injective h
  obtain ⟨r, d'', hres, hl, hall, hfail⟩ := prefix_displacements_spec counts disps hlen
  rw [hres] at h
  obtain ⟨rfl, hdd⟩ := Prod.mk.inj (Result.ok_injective h)
  subst d''
  have hok : ∀ p < counts.length, PrefixPeerOk (ivals counts) p := by
    by_contra hne
    obtain ⟨k, hk, hnk, hpre⟩ := pc_first_fail hne
    cases (hfail k hk hnk hpre).1
  obtain ⟨t, ht, hsum, hd⟩ := hall hok
  cases ht
  have hnn : ∀ p : ℕ, 0 ≤ (ivals counts)[p]! := pc_nonneg_all (fun p hp =>
    (hok p (by rw [ivals_length] at hp; exact hp)).1)
  have hdp : ∀ p < counts.length, (ivals d')[p]! = prefixSum (ivals counts) p := by
    intro p hp
    rw [hd]
    simp [hp]
  refine ⟨hdp, hsum, ?_⟩
  obtain ⟨r, hr, _, heq⟩ := wp_spec_to_exists (pc_vpl_spec counts d' total)
  have hl' : counts.length = d'.length := by rw [hl, hlen]
  have hlast : prefixSum (ivals counts) counts.length = total.val := by
    rw [hsum, ← ivals_length, pc_prefixSum_length]
  have hseg : ∀ q < counts.length, SegmentOk (ivals counts) (ivals d') total.val q := by
    intro q hq
    have hmono := pc_prefixSum_mono hnn (by omega : q + 1 ≤ counts.length)
    have h0 := pc_prefixSum_mono hnn (Nat.zero_le q)
    simp only [prefixSum, List.take_zero, List.sum_nil] at h0
    refine ⟨(hok q hq).1, ?_, hdp q hq, by omega⟩
    rw [hdp q hq]
    exact h0
  rw [hr]
  rcases heq hl' with ⟨_, hok', _⟩ | ⟨k, hk, _, hnk, _⟩
  · rw [hok' hlast]
  · exact absurd (hseg k hk) hnk

/-! ## `validate_partition_layout` -/

theorem validate_partition_layout_spec (counts disps : Slice Std.I32) (len : Std.Usize) :
    ∃ r, validate_partition_layout counts disps len = ok r ∧
      (counts.length ≠ disps.length → r = .Err .StructuralInconsistency) ∧
      (counts.length = disps.length →
        ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) →
          prefixSum (ivals counts) counts.length = len.val → r = .Ok len) ∧
        ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) →
          prefixSum (ivals counts) counts.length ≠ len.val → r = .Err .StructuralInconsistency) ∧
        (∀ k < counts.length, ((ivals counts)[k]! < 0 ∨ (ivals disps)[k]! < 0) →
          (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) →
          r = .Err .MpiCountOverflow) ∧
        (∀ k < counts.length, 0 ≤ (ivals counts)[k]! → 0 ≤ (ivals disps)[k]! →
          ¬ SegmentOk (ivals counts) (ivals disps) len.val k →
          (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) →
          r = .Err .StructuralInconsistency)) := by
  obtain ⟨r, hr, hne, heq⟩ := wp_spec_to_exists (pc_vpl_spec counts disps len)
  refine ⟨r, hr, hne, fun h => ?_⟩
  rcases heq h with ⟨hall, hok, hbad⟩ | ⟨k', hk', hpre', hnk', hr'⟩
  · refine ⟨fun _ => hok, fun _ => hbad, fun k hk hneg _ => ?_, fun k hk _ _ hnk _ => ?_⟩
    · exact absurd (hall k hk) (fun hs => by have := hs.1; have := hs.2.1; omega)
    · exact absurd (hall k hk) hnk
  · refine ⟨fun hall => absurd (hall k' hk') hnk', fun hall => absurd (hall k' hk') hnk',
      fun k _ hneg hpre => ?_, fun k _ h1 h2 hnk hpre => ?_⟩
    · have hnk : ¬ SegmentOk (ivals counts) (ivals disps) len.val k :=
        fun hs => by have := hs.1; have := hs.2.1; omega
      obtain rfl := pc_first_unique hnk hpre hnk' hpre'
      rcases hr' with ⟨_, hr'⟩ | ⟨h1, h2, _⟩
      · exact hr'
      · omega
    · obtain rfl := pc_first_unique hnk hpre hnk' hpre'
      rcases hr' with ⟨hneg, _⟩ | ⟨_, _, hr'⟩
      · omega
      · exact hr'

theorem validate_partition_layout_ok_eq (counts disps : Slice Std.I32) (len v : Std.Usize)
    (h : validate_partition_layout counts disps len = ok (.Ok v)) : v = len := by
  obtain ⟨r, hr, hne, heq⟩ := wp_spec_to_exists (pc_vpl_spec counts disps len)
  rw [hr] at h
  cases Result.ok_injective h
  by_cases hl : counts.length = disps.length
  · rcases heq hl with ⟨_, hok, hbad⟩ | ⟨_, _, _, _, ⟨_, hr'⟩ | ⟨_, _, hr'⟩⟩
    · by_cases hs : prefixSum (ivals counts) counts.length = len.val
      · cases hok hs; rfl
      · cases hbad hs
    · cases hr'
    · cases hr'
  · cases hne hl

theorem validate_partition_layout_iff_validPartition (counts disps : Slice Std.I32)
    (len : Std.Usize) :
    validate_partition_layout counts disps len = ok (.Ok len) ↔
      counts.length = disps.length ∧
        (∀ p < counts.length, 0 ≤ (ivals counts)[p]! ∧ 0 ≤ (ivals disps)[p]!) ∧
        ValidPartition counts.length (fun p => ((ivals counts)[p]!).toNat)
          (sentinelDisp (ivals disps) counts.length len.val) len.val := by
  obtain ⟨r, hr, hne, heq⟩ := wp_spec_to_exists (pc_vpl_spec counts disps len)
  rw [hr]
  constructor
  · intro h
    cases Result.ok_injective h
    by_cases hl : counts.length = disps.length
    · rcases heq hl with ⟨hall, _, hbad⟩ | ⟨_, _, _, _, ⟨_, hr'⟩ | ⟨_, _, hr'⟩⟩
      · have hsum : prefixSum (ivals counts) counts.length = len.val := by
          by_contra hs; cases hbad hs
        have hnn : ∀ p : ℕ, 0 ≤ (ivals counts)[p]! := pc_nonneg_all (fun p hp =>
          (hall p (by rw [ivals_length] at hp; exact hp)).1)
        refine ⟨hl, fun p hp => ⟨(hall p hp).1, (hall p hp).2.1⟩, ⟨?_, ?_, ?_⟩⟩
        · simp only [sentinelDisp]
          split
          · rename_i hp; rw [(hall 0 hp).2.2.1]; simp [prefixSum]
          · rename_i hp
            have h0 : counts.length = 0 := by omega
            rw [h0] at hsum
            simp only [prefixSum, List.take_zero, List.sum_nil] at hsum
            omega
        · intro p hp
          obtain ⟨_, _, _, _⟩ := hall p hp
          simp only [sentinelDisp, hp, ↓reduceIte]
          have h1 := pc_prefixSum_succ (ivals counts) p
          split
          · rename_i hp1
            obtain ⟨_, _, _, _⟩ := hall (p + 1) hp1
            omega
          · rename_i hp1
            have : p + 1 = counts.length := by omega
            rw [this] at h1
            omega
        · simp [sentinelDisp]
      · cases hr'
      · cases hr'
    · cases hne hl
  · rintro ⟨hl, hnn, hvp⟩
    have hnn' : ∀ p : ℕ, 0 ≤ (ivals counts)[p]! := pc_nonneg_all (fun p hp =>
      (hnn p (by rw [ivals_length] at hp; exact hp)).1)
    have hdisp : ∀ p ≤ counts.length,
        (sentinelDisp (ivals disps) counts.length len.val p : ℤ) = prefixSum (ivals counts) p := by
      intro p hp
      induction p with
      | zero => rw [hvp.first]; simp [prefixSum]
      | succ p ih =>
        rw [hvp.next p (by omega), pc_prefixSum_succ, ← ih (by omega)]
        have := hnn' p
        push_cast
        omega
    have hall : ∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q := by
      intro q hq
      have hq1 := hdisp q (by omega)
      have hq2 := hdisp (q + 1) (by omega)
      have hlast := hdisp counts.length le_rfl
      have hmono := pc_prefixSum_mono hnn' (by omega : q + 1 ≤ counts.length)
      simp only [sentinelDisp, hq, ↓reduceIte] at hq1
      simp only [sentinelDisp, lt_irrefl, ↓reduceIte] at hlast
      refine ⟨(hnn q hq).1, (hnn q hq).2, ?_, by omega⟩
      have := (hnn q hq).2
      omega
    have hsum : prefixSum (ivals counts) counts.length = len.val := by
      have hlast := hdisp counts.length le_rfl
      simp only [sentinelDisp, lt_irrefl, ↓reduceIte] at hlast
      omega
    rcases heq hl with ⟨_, hok, _⟩ | ⟨k, hk, _, hnk, _⟩
    · rw [hok hsum]
    · exact absurd (hall k hk) hnk

end PencilSpec.Impl.Array.SpatialRemap.Partition
