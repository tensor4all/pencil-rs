import Aeneas
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Spec.Array.ArrayConstruction
import PencilSpec.Spec.Array.Transpose
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Algorithm.Array.TransposeDistributed
import PencilSpec.Algorithm.Array.TransposeExchange
import PencilSpec.Algorithm.Array.RegionWalk.Core
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.Transpose.Shared
import PencilSpec.Impl.Array.Transpose.Regions

/-! Refinement of `validate_region_offsets`: early accepts, soundness and completeness against
`Layout.off`, transport limits, and verified execution peers. -/
namespace PencilSpec.Impl.Array.Transpose.RegionBounds

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
  PencilSpec.Algorithm.Array.Transpose.FusedPlan PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.RegionWalk.Core
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.TransposeKernel
open Transpose.Shared Transpose.Regions

/-! ## `region_has_zero`, `region_product`, and `region_spatial_len` -/

private lemma pe_has_zero_spec (region : Slice AxisRange) :
    region_has_zero region ⦃ res =>
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      (res = .Ok false → ∀ a < region.length, (starts region)[a]! < (ends region)[a]!) ∧
      ((∀ a < region.length, (starts region)[a]! ≤ (ends region)[a]!) →
        res = .Ok (decide (∃ a < region.length, (ends region)[a]! = (starts region)[a]!))) ⦄ := by
  rw [pb_region_has_zero_spec, WP.spec_ok]; unfold pb_hz
  split_ifs with hinv
  · refine ⟨(fun _ he => by cases he; rfl), (fun h => by cases h), fun hall => ?_⟩
    obtain ⟨_, hx, hlt⟩ := List.any_eq_true.1 hinv
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem (by simpa using hx)
    have := hall i hi; rw [starts_get _ _ hi, ends_get _ _ hi] at this; simp at hlt; omega
  · refine ⟨(fun _ he => by cases he), (fun h a ha => ?_), fun _ => ?_⟩
    · simp only [Bool.false_or, core.result.Result.Ok.injEq, List.drop_zero,
        Bool.not_eq_true, List.any_eq_false, decide_eq_true_eq] at h hinv
      have h1 := hinv (region.val[a]'ha) (List.getElem_mem ha)
      have h2 := h (region.val[a]'ha) (List.getElem_mem ha)
      rw [starts_get _ _ ha, ends_get _ _ ha]; omega
    simp only [Bool.false_or, core.result.Result.Ok.injEq]
    refine Bool.eq_iff_iff.2 ?_
    simp only [List.drop_zero, List.any_eq_true, decide_eq_true_eq]
    exact ⟨fun ⟨_, hx, he⟩ => let ⟨i, hi, hxi⟩ := List.getElem_of_mem hx
        ⟨i, hi, by rw [ends_get _ _ hi, starts_get _ _ hi]; simpa [← hxi] using he⟩,
      fun ⟨i, hi, he⟩ => ⟨_, List.getElem_mem hi,
        by rwa [ends_get _ _ hi, starts_get _ _ hi] at he⟩⟩

private lemma pe_spatial_spec (region : Slice AxisRange) :
    region_spatial_len region ⦃ res =>
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      ((∀ a < region.length, (starts region)[a]! ≤ (ends region)[a]!) →
        (∃ a < region.length, (ends region)[a]! = (starts region)[a]!) → res = .Ok 0#usize) ∧
      ((∀ a < region.length, (starts region)[a]! < (ends region)[a]!) →
        match res with
        | .Ok v => v.val = (pb_exts region).prod
        | .Err _ => Usize.max < (pb_exts region).prod) ∧
      (∀ v, res = .Ok v → v ≠ 0#usize →
        ∀ a < region.length, (starts region)[a]! < (ends region)[a]!) ⦄ := by
  unfold region_spatial_len
  wp_bind (pe_has_zero_spec region) as res ⟨hr1, hr0, hr2⟩
  have hnz (hall : ∀ a < region.length, (starts region)[a]! < (ends region)[a]!) :
      res = .Ok false := by
    rw [hr2 fun a ha => (hall a ha).le]
    simp only [core.result.Result.Ok.injEq, decide_eq_false_iff_not, not_exists, not_and]
    exact fun a ha h => absurd (hall a ha) (by omega)
  rcases res with (_ | _) | e
  · simp only [Bool.false_eq_true, ↓reduceIte]
    refine WP.spec_mono (pb_product_spec region fun a ha => (hr0 rfl a ha).le) fun res hres =>
      ⟨fun _ he => by subst he; exact hres.1,
        fun hle hz => absurd hz (by simpa [false_eq_decide_iff] using hr2 hle),
        fun _ => ?_, fun _ _ _ => hr0 rfl⟩
    cases res <;> [exact hres; exact hres.2 ‹_›]
  · simp only [↓reduceIte]
    wp_ok ⟨(fun _ h => by cases h), (fun _ _ => rfl), (fun hall => by cases hnz hall),
      fun _ h hne => absurd (by cases h; rfl) hne⟩
  · wp_ok ⟨(fun _ he => by cases he; exact hr1 e rfl),
      (fun hle _ => by cases hr2 hle), (fun hall => by cases hnz hall), fun _ h => by cases h⟩

/-! ## `region_inside` -/

private lemma pe_inside_spec (lr region : Slice AxisRange) (hl : lr.length = region.length) :
    region_inside lr region ⦃ res =>
      (∀ e, res = .Err e → e = .PreparationFailed) ∧
      ((∀ a < region.length, (starts lr)[a]! ≤ (starts region)[a]! ∧
        (ends region)[a]! ≤ (ends lr)[a]!) → res = .Ok ()) ∧
      (res = .Ok () → ∀ a < region.length, (starts lr)[a]! ≤ (starts region)[a]! ∧
        (ends region)[a]! ≤ (ends lr)[a]!) ⦄ := by
  wp_loop region_inside region_inside_loop
    measure (fun j : Std.Usize => region.length - j.val)
    inv (fun j => ∀ a < j.val, (starts lr)[a]! ≤ (starts region)[a]! ∧
      (ends region)[a]! ≤ (ends lr)[a]!)
  · intro j hprev
    unfold region_inside_loop.body
    wp_if_lt hlt hlt' | hge
    · have hlt2 : j.val < lr.length := by omega
      wp_bind (Slice.index_usize_spec lr j hlt2) as x rfl
      wp_bind (Slice.index_usize_spec region j hlt') as y rfl
      have h1 := starts_get lr j.val hlt2
      have h2 := starts_get region j.val hlt'
      have h3 := ends_get lr j.val hlt2
      have h4 := ends_get region j.val hlt'
      by_cases hs : region.val[j.val].start < lr.val[j.val].start
      · simp only [hs, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨fun e he => by cases he; rfl, fun hall => ?_, fun h => by cases h⟩
        have := (hall j.val hlt').1
        have : region.val[j.val].start.val < lr.val[j.val].start.val := by simpa using hs
        omega
      simp only [hs, ↓reduceIte]
      by_cases he : region.val[j.val].end > lr.val[j.val].end
      · simp only [he, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨fun e he => by cases he; rfl, fun hall => ?_, fun h => by cases h⟩
        have := (hall j.val hlt').2
        have : lr.val[j.val].end.val < region.val[j.val].end.val := by simpa using he
        omega
      simp only [he, ↓reduceIte]
      wp_bind (add_one_spec region j hlt') => j1 hj1
      simp only [WP.spec_ok]
      refine ⟨fun a ha => ?_, by omega⟩
      rw [hj1] at ha
      rcases Nat.lt_succ_iff_lt_or_eq.1 ha with ha | rfl
      · exact hprev a ha
      · have : ¬ region.val[j.val].start.val < lr.val[j.val].start.val := by simpa using hs
        have : ¬ lr.val[j.val].end.val < region.val[j.val].end.val := by simpa using he
        omega
    · exact (WP.spec_ok _).2 ⟨fun _ h => (nomatch h), fun _ => rfl,
        fun _ a ha => hprev a (by omega)⟩
  · intro _ h; exact absurd h (Nat.not_lt_zero _)

/-! ## The layout facts behind `validate_region_offsets` -/

/-- The slices encode the layout `L` and the region `r`, and `r` passes the preflight. -/
private structure pe_Hyp {N : ℕ} (lr : Slice AxisRange) (lsm pa : Slice Std.Usize)
    (region : Slice AxisRange) (L : Layout N) (r : Region N) : Prop where
  ls : starts lr = List.ofFn L.lo
  le : ends lr = List.ofFn L.hi
  rs : starts region = List.ofFn r.lo
  re : ends region = List.ofFn r.hi
  perm : vals pa = permVals L.perm
  shape : vals lsm = List.ofFn L.memExt
  pre : Preflight L r

private lemma pe_len {α : Type} {N : ℕ} {s : Slice α} {g : α → ℕ} {f : Fin N → ℕ}
    (h : s.val.map g = List.ofFn f) : s.length = N := by
  simpa using congrArg List.length h

private lemma pe_at {α : Type} {N : ℕ} {s : Slice α} {g : α → ℕ} {f : Fin N → ℕ}
    (h : s.val.map g = List.ofFn f) (i : ℕ) (hi : i < s.length) (a : Fin N) (hia : i = a.val) :
    g (s.val[i]'hi) = f a := by
  subst hia
  have := List.getElem_of_eq h (by simpa using hi)
  simpa using this

/-- Memory extents of the layout. -/
private def pe_E {N : ℕ} (L : Layout N) : List ℕ := List.ofFn L.memExt

/-- The stride of memory position `k`: the product of the memory extents before it. -/
private def pe_P {N : ℕ} (L : Layout N) (k : ℕ) : ℕ := ((pe_E L).take k).prod

/-- The terms of the last corner's column-major offset, in memory order. -/
private def pe_terms {N : ℕ} (L : Layout N) (r : Region N) : List ℕ :=
  List.ofFn (fun p => L.memIdx (fun a => r.hi a - 1) p * pe_P L p.val)

/-- The offset of the last corner over the first `k` memory positions. -/
private def pe_S {N : ℕ} (L : Layout N) (r : Region N) (k : ℕ) : ℕ := ((pe_terms L r).take k).sum

private lemma pe_S_full {N : ℕ} (L : Layout N) (r : Region N) (k : ℕ) (hk : N ≤ k) :
    pe_S L r k = L.off (fun a => r.hi a - 1) := by
  rw [pe_S, List.take_of_length_le (by simp [pe_terms, hk]), pe_terms, List.sum_ofFn,
    Layout.off_eq_finColMajor_mem]
  simp [finColMajor, pe_P, pe_E, List.prod_take_ofFn]

private lemma pe_step {N : ℕ} (L : Layout N) (r : Region N) (hpre : Preflight L r) (k : ℕ)
    (hk : k < N) (hS : pe_S L r k < pe_P L k) :
    pe_S L r (k + 1) = pe_S L r k + L.memIdx (fun a => r.hi a - 1) ⟨k, hk⟩ * pe_P L k ∧
    pe_P L (k + 1) = pe_P L k * L.memExt ⟨k, hk⟩ ∧
    pe_S L r (k + 1) < pe_P L (k + 1) ∧ pe_P L (k + 1) ≤ L.localLen := by
  have h1 : pe_S L r (k + 1) = pe_S L r k + L.memIdx (fun a => r.hi a - 1) ⟨k, hk⟩ * pe_P L k := by
    simp [pe_S, pe_terms, List.sum_take_succ, hk]
  have h2 : pe_P L (k + 1) = pe_P L k * L.memExt ⟨k, hk⟩ := by
    simp [pe_P, pe_E, List.prod_take_succ, hk]
  have hlt : L.memIdx (fun a => r.hi a - 1) ⟨k, hk⟩ + 1 ≤ L.memExt ⟨k, hk⟩ := by
    have := hpre.lo_le (L.perm ⟨k, hk⟩); have := hpre.hi_le (L.perm ⟨k, hk⟩)
    have := hpre.nonempty (L.perm ⟨k, hk⟩)
    simp only [Layout.memIdx, Layout.memExt, Layout.ext]; omega
  have h3 := Nat.mul_le_mul_right (pe_P L k) hlt
  rw [Nat.add_mul, Nat.one_mul] at h3
  have hnz : 0 ∉ pe_E L := by
    simp only [pe_E, List.mem_ofFn, not_exists]; intro p hp
    have := hpre.lo_le (L.perm p); have := hpre.hi_le (L.perm p); have := hpre.nonempty (L.perm p)
    simp only [Layout.memExt, Layout.ext] at hp; omega
  refine ⟨h1, h2, by rw [h1, h2, Nat.mul_comm (pe_P L k)]; omega, ?_⟩
  rw [Layout.localLen_eq_memProd, ← List.prod_ofFn]
  exact prod_take_le_of_no_zero _ hnz _

/-! ## `last_corner_offset` -/

private lemma pe_corner_spec {N : ℕ} (L : Layout N) (r : Region N) (lr : Slice AxisRange)
    (lsm pa : Slice Std.Usize) (region : Slice AxisRange) (hl : lr.length = region.length)
    (hs : lsm.length = pa.length)
    (hlr_lt : ∀ a < region.length, (starts lr)[a]! < (ends region)[a]!) :
    last_corner_offset lr lsm pa region ⦃ res =>
      match res with
      | .Ok v => pe_Hyp lr lsm pa region L r → v.val = L.off (fun a => r.hi a - 1)
      | .Err e => e = .PreparationFailed ∧
          (pe_Hyp lr lsm pa region L r → Usize.max < L.localLen) ⦄ := by
  wp_loop last_corner_offset last_corner_offset_loop
    measure (fun st : Std.Usize × Std.Usize × Std.Usize => pa.length - st.2.2.val)
    inv (fun st : Std.Usize × Std.Usize × Std.Usize => pe_Hyp lr lsm pa region L r →
      st.1.val = pe_S L r st.2.2.val ∧ st.1.val < pe_P L st.2.2.val ∧
      (st.2.2.val < N → st.2.1.val = pe_P L st.2.2.val))
  · rintro ⟨off, st, k⟩ hinv
    dsimp only at hinv
    unfold last_corner_offset_loop.body
    wp_if_lt hlt hlt' | hge
    · have hk2 : k.val < lsm.length := by omega
      wp_bind (Slice.index_usize_spec pa k hlt') as x rfl
      have hpa (hH : pe_Hyp lr lsm pa region L r) :
          ∃ hkN : k.val < N, (pa.val[k.val]).val = (L.perm ⟨k.val, hkN⟩).val ∧
            region.length = N ∧ pa.length = N := by
        have hN : pa.length = N := pe_len hH.perm
        exact ⟨by omega, pe_at hH.perm k.val hlt' ⟨k.val, by omega⟩ rfl, pe_len hH.rs, hN⟩
      by_cases hax : pa.val[k.val] >= Slice.len region
      · simp only [hax, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        obtain ⟨hkN, h1, h2, -⟩ := hpa hH
        have : region.length ≤ (pa.val[k.val]).val := by simpa using hax
        have := (L.perm ⟨k.val, hkN⟩).isLt; omega
      have hx : (pa.val[k.val]).val < region.length := by simpa using hax
      have hx2 : (pa.val[k.val]).val < lr.length := by omega
      simp only [hax, ↓reduceIte]
      have G (hH : pe_Hyp lr lsm pa region L r) :
          (lr.val[(pa.val[k.val]).val]'hx2).start.val <
            (region.val[(pa.val[k.val]).val]'hx).end.val ∧
          (region.val[(pa.val[k.val]).val]'hx).end.val - 1 -
            (lr.val[(pa.val[k.val]).val]'hx2).start.val < (lsm.val[k.val]'hk2).val ∧
          off.val = pe_S L r k.val ∧ st.val = pe_P L k.val ∧
          pe_S L r (k.val + 1) = pe_S L r k.val + ((region.val[(pa.val[k.val]).val]'hx).end.val -
            1 - (lr.val[(pa.val[k.val]).val]'hx2).start.val) * pe_P L k.val ∧
          pe_P L (k.val + 1) = pe_P L k.val * (lsm.val[k.val]'hk2).val ∧
          pe_S L r (k.val + 1) < pe_P L (k.val + 1) ∧ pe_P L (k.val + 1) ≤ L.localLen ∧
          pa.length = N := by
        obtain ⟨hkN, hxa, -, hN⟩ := hpa hH
        obtain ⟨hoff, hoffP, hst⟩ := hinv hH
        have hE := pe_at hH.re _ hx _ hxa; have hS := pe_at hH.ls _ hx2 _ hxa
        have hX := pe_at hH.shape k.val hk2 ⟨k.val, hkN⟩ rfl
        obtain ⟨s1, s2, s3, s4⟩ := pe_step L r hH.pre k.val hkN (hoff ▸ hoffP)
        have := hH.pre.lo_le (L.perm ⟨k.val, hkN⟩); have := hH.pre.hi_le (L.perm ⟨k.val, hkN⟩)
        have := hH.pre.nonempty (L.perm ⟨k.val, hkN⟩)
        have hidx : L.memIdx (fun a => r.hi a - 1) ⟨k.val, hkN⟩ =
            r.hi (L.perm ⟨k.val, hkN⟩) - 1 - L.lo (L.perm ⟨k.val, hkN⟩) := rfl
        have hext : L.memExt ⟨k.val, hkN⟩ =
            L.hi (L.perm ⟨k.val, hkN⟩) - L.lo (L.perm ⟨k.val, hkN⟩) := rfl
        rw [hE, hS, hX, hoff, hst hkN]; rw [hidx] at s1; rw [hext] at s2 ⊢
        exact ⟨by omega, by omega, rfl, rfl, s1, s2, s3, s4, hN⟩
      wp_bind (Slice.index_usize_spec region _ hx) as ar rfl
      have hlt_ax : (lr.val[(pa.val[k.val]).val]'hx2).start.val <
          (region.val[(pa.val[k.val]).val]'hx).«end».val := by
        have := hlr_lt (pa.val[k.val]).val hx
        rwa [starts_get _ _ hx2, ends_get _ _ hx] at this
      wp_bind (Usize.sub_spec (y := 1#usize) (by simp; omega)) => v hv_pair
      have hv : v.val = (region.val[(pa.val[k.val]).val]'hx).«end».val - 1 := by simpa using hv_pair.1
      wp_bind (Slice.index_usize_spec lr _ hx2) as ar1 rfl
      wp_bind (Usize.sub_spec (show (lr.val[(pa.val[k.val]).val]'hx2).start.val ≤ v.val by omega)) => v1 hv1_pair
      have hv1 := hv1_pair.1
      wp_bind (Slice.index_usize_spec lsm k hk2) as ext rfl
      by_cases hge : v1 >= lsm.val[k.val]
      · simp only [hge, ↓reduceIte]
        refine (WP.spec_ok _).2 ⟨rfl, fun hH => ?_⟩
        have := (G hH).2.1; have : (lsm.val[k.val]).val ≤ v1.val := by simpa using hge
        omega
      simp only [hge, ↓reduceIte]
      wp_checked_mul hm | v2 hv2
      · exact (WP.spec_ok _).2 ⟨rfl, fun hH => by
          obtain ⟨-, -, -, hst, hs1, -, hs3, hs4, -⟩ := G hH; rw [hv1, hv, hst] at hm; omega⟩
      · wp_checked_add hm | v3 hv3
        · exact (WP.spec_ok _).2 ⟨rfl, fun hH => by
            obtain ⟨-, -, hoff, hst, hs1, -, hs3, hs4, -⟩ := G hH
            rw [hv2, hv1, hv, hst, hoff] at hm; omega⟩
        · wp_add_one_slice pa k hlt' as k1 hk1
          wp_if_lt hk1l _hlt | hk1l'
          · wp_checked_mul hm | v4 hv4
            · exact (WP.spec_ok _).2 ⟨rfl, fun hH => by
                obtain ⟨-, -, -, hst, -, hs2, -, hs4, -⟩ := G hH; rw [hst] at hm; omega⟩
            · refine (WP.spec_ok _).2 ⟨fun hH => ?_, by simp only; omega⟩
              obtain ⟨-, -, hoff, hst, hs1, hs2, hs3, -, -⟩ := G hH
              rw [hk1, hv3, hv2, hv1, hv, hoff, hst]
              exact ⟨hs1.symm, by omega, fun _ => by rw [hv4, hst, hs2]⟩
          · refine (WP.spec_ok _).2 ⟨fun hH => ?_, by simp only; omega⟩
            obtain ⟨-, -, hoff, hst, hs1, -, hs3, -, hN⟩ := G hH
            rw [hk1, hv3, hv2, hv1, hv, hoff, hst]
            exact ⟨hs1.symm, by omega, fun h => by omega⟩
    · refine (WP.spec_ok _).2 (fun hH => ?_)
      rw [(hinv hH).1]; exact pe_S_full L r k.val (by rw [← pe_len hH.perm]; exact hge)
  · intro _; simp [pe_S, pe_P]

/-! ## The whole check -/

private lemma pe_region_facts {N : ℕ} {lr : Slice AxisRange} {lsm pa : Slice Std.Usize}
    {region : Slice AxisRange} {L : Layout N} {r : Region N} (hH : pe_Hyp lr lsm pa region L r) :
    (∀ a < region.length, (starts region)[a]! < (ends region)[a]!) ∧
    (∀ a < region.length, (starts lr)[a]! ≤ (starts region)[a]! ∧
      (ends region)[a]! ≤ (ends lr)[a]!) ∧
    (pb_exts region).prod = r.size ∧ 0 < r.size ∧ r.size ≤ L.localLen ∧
    L.off (fun a => r.hi a - 1) < L.localLen := by
  have hN := pe_len hH.rs
  have hpre := hH.pre
  refine ⟨fun a ha => ?_, fun a ha => ?_, ?_, Finset.prod_pos (fun a _ => hpre.ext_pos a), ?_, ?_⟩
  · rw [hH.rs, hH.re, list_ofFn_get! _ a (by omega), list_ofFn_get! _ a (by omega)]
    exact hpre.nonempty _
  · rw [hH.rs, hH.re, hH.ls, hH.le, list_ofFn_get! _ a (by omega), list_ofFn_get! _ a (by omega),
      list_ofFn_get! _ a (by omega), list_ofFn_get! _ a (by omega)]
    exact ⟨hpre.lo_le _, hpre.hi_le _⟩
  · have : pb_exts region = List.ofFn r.ext := by
      apply List.ext_getElem (by simp [pb_exts, hN])
      intro i h1 h2
      simp only [pb_exts, List.getElem_map, List.getElem_ofFn]
      have hi : i < region.length := by simpa [pb_exts] using h1
      rw [pe_at hH.re i hi ⟨i, by omega⟩ rfl, pe_at hH.rs i hi ⟨i, by omega⟩ rfl]
      rfl
    rw [this, List.prod_ofFn]
    rfl
  · refine Finset.prod_le_prod (fun a _ => ?_)
    have := hpre.lo_le a
    have := hpre.hi_le a
    simp only [Region.ext, Layout.ext]
    omega
  · refine Layout.off_lt_localLen L _ (hpre.inBox (fun a => ?_))
    have := hpre.nonempty a
    omega

private lemma pe_main {N : ℕ} (L : Layout N) (r : Region N) (lr : Slice AxisRange)
    (lsm pa : Slice Std.Usize) (ll sl : Std.Usize) (region : Slice AxisRange) (ec : Std.Usize) :
    validate_region_offsets lr lsm pa ll sl region ec ⦃ res =>
      (∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed) ∧
      (pe_Hyp lr lsm pa region L r → 0 < ec.val →
        (res = .Ok () → L.off (fun a => r.hi a - 1) < ll.val ∧
          (ec.val - 1) * ll.val + L.off (fun a => r.hi a - 1) < sl.val) ∧
        (L.localLen ≤ Usize.max → L.localLen ≤ ll.val →
          (ec.val - 1) * ll.val + L.off (fun a => r.hi a - 1) < sl.val → res = .Ok ())) ⦄ := by
  have hlen (hH : pe_Hyp lr lsm pa region L r) : lr.length = region.length ∧
      lsm.length = region.length ∧ pa.length = region.length := by
    rw [pe_len hH.ls, pe_len hH.shape, pe_len hH.perm, pe_len hH.rs]
    exact ⟨rfl, rfl, rfl⟩
  unfold validate_region_offsets
  simp only [bne_iff_ne, ne_eq, slice_len_eq_iff]
  by_cases h1 : lr.length = region.length
  swap
  · simp only [h1, not_false_eq_true, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inl rfl,
      fun hH => absurd (hlen hH).1 h1⟩
  by_cases h2 : lsm.length = region.length
  swap
  · simp only [h1, h2, not_true_eq_false, not_false_eq_true, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inl rfl,
      fun hH => absurd (hlen hH).2.1 h2⟩
  by_cases h3 : pa.length = region.length
  swap
  · simp only [h1, h2, h3, not_true_eq_false, not_false_eq_true, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inl rfl,
      fun hH => absurd (hlen hH).2.2 h3⟩
  simp only [h1, h2, h3, not_true_eq_false, ↓reduceIte]
  by_cases hec : ec = 0#usize
  · simp only [hec, ↓reduceIte]
    exact (WP.spec_ok _).2 ⟨fun _ h => (nomatch h), fun _ hx => absurd hx (by simp)⟩
  simp only [hec, ↓reduceIte]
  have hec' : 1 ≤ ec.val := by
    have : ec.val ≠ 0 := fun h => hec (UScalar.eq_of_val_eq (by simpa using h))
    omega
  wp_bind (pe_spatial_spec region) as res ⟨hr1, -, hr3, hr4⟩
  cases res with
  | Err e =>
    refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr (hr1 _ rfl),
      fun hH _ => ⟨fun h => (nomatch h), fun hmax _ _ => ?_⟩⟩
    obtain ⟨hlt, -, hprod, -, hle, -⟩ := pe_region_facts hH
    have := hr3 hlt
    omega
  | Ok v =>
    dsimp only
    split
    · next hv0 =>
      refine (WP.spec_ok _).2 ⟨fun _ h => (nomatch h), fun hH _ => ⟨fun _ => ?_, fun _ _ _ => rfl⟩⟩
      obtain ⟨hlt, -, hprod, hpos, -⟩ := pe_region_facts hH
      have := hr3 hlt
      simp only at this
      omega
    next hv0 =>
    wp_bind (pe_inside_spec lr region h1) as res ⟨hi1, hi2, hi3⟩
    cases res with
    | Err e =>
      wp_try_err_mono Unit TransposeKernelError e
      refine ⟨fun _ h => by cases h; exact Or.inr (hi1 _ rfl),
        fun hH _ => ⟨fun h => (nomatch h), fun _ _ _ => ?_⟩⟩
      exact nomatch hi2 (pe_region_facts hH).2.1
    | Ok u =>
      wp_try_ok u
      wp_bind (pe_corner_spec L r lr lsm pa region h1 (by omega)
        (fun a ha => lt_of_le_of_lt (hi3 rfl a ha).1
          (hr4 v rfl (fun h => hv0 (by simp [h])) a ha))) as res hres
      cases res with
      | Err e =>
        wp_try_err_mono Unit TransposeKernelError e
        refine ⟨fun _ h => by cases h; exact Or.inr hres.1,
          fun hH _ => ⟨fun h => (nomatch h), fun hmax _ _ => ?_⟩⟩
        have := hres.2 hH
        omega
      | Ok w =>
        wp_try_ok w
        by_cases hge : w >= ll
        · simp only [hge, ↓reduceIte]
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ hll _ => ?_⟩⟩
          have := hres hH
          have := (pe_region_facts hH).2.2.2.2.2
          have : ll.val ≤ w.val := by simpa using hge
          omega
        have hwl : w.val < ll.val := by simpa using hge
        simp only [hge, ↓reduceIte]
        wp_bind (Usize.sub_spec (y := 1#usize) (by simpa using hec')) as i4 ⟨hi4, -⟩
        apply checked_mul_cases
        · intro hm
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ _ hst => ?_⟩⟩
          have : sl.val ≤ Usize.max := usize_val_le_max sl
          simp only [hi4, show (1#usize : Std.Usize).val = 1 by simp] at hm
          omega
        intro z hz
        apply checked_add_cases
        · intro hm
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ _ hst => ?_⟩⟩
          have : sl.val ≤ Usize.max := usize_val_le_max sl
          have := hres hH
          simp only [hz, hi4, show (1#usize : Std.Usize).val = 1 by simp] at hm
          omega
        intro z1 hz1
        simp only [hi4, show (1#usize : Std.Usize).val = 1 by simp] at hz
        by_cases hge2 : z1 >= sl
        · simp only [hge2, ↓reduceIte]
          refine (WP.spec_ok _).2 ⟨fun _ h => by cases h; exact Or.inr rfl,
            fun hH _ => ⟨fun h => (nomatch h), fun _ _ hst => ?_⟩⟩
          have := hres hH
          have : sl.val ≤ z1.val := by simpa using hge2
          omega
        have : z1.val < sl.val := by simpa using hge2
        simp only [hge2, ↓reduceIte]
        refine (WP.spec_ok _).2
          ⟨fun _ h => (nomatch h), fun hH _ => ⟨fun _ => ?_, fun _ _ _ => rfl⟩⟩
        have := hres hH
        refine ⟨by omega, by omega⟩

/-! ## `validate_region_offsets` -/

theorem validate_region_offsets_length_mismatch (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize)
    (h : ¬(local_ranges.length = region.length ∧ local_shape_memory.length = region.length ∧
      perm_axes.length = region.length)) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      extra_count = ok (.Err .LengthMismatch) := by
  simp only [validate_region_offsets, slice_len_bne_iff, ne_eq]
  split_ifs with h1 h2 h3 <;> first | rfl | exact absurd ⟨h1, h2, h3⟩ h

/-- Panic freedom on every input; the only errors are `LengthMismatch` and `PreparationFailed`. -/
theorem validate_region_offsets_total (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) :
    ∃ res, validate_region_offsets local_ranges local_shape_memory perm_axes local_len
        storage_len region extra_count = ok res ∧
      ∀ err, res = .Err err → err = .LengthMismatch ∨ err = .PreparationFailed :=
  let ⟨res, hres, h1, _⟩ := wp_spec_to_exists (pe_main (N := 0) ⟨fun _ => 0, fun _ => 0, 1⟩
    ⟨fun _ => 0, fun _ => 0⟩ local_ranges local_shape_memory perm_axes local_len storage_len
    region extra_count)
  ⟨res, hres, h1⟩

/-- No extra block: accepted before any region check. -/
theorem validate_region_offsets_extra_zero (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (hl : local_ranges.length = region.length)
    (hs : local_shape_memory.length = region.length) (hp : perm_axes.length = region.length) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      0#usize = ok (.Ok ()) := by
  unfold validate_region_offsets
  simp [slice_len_eq_iff, hl, hs, hp]

/-- An empty, non-inverted region is accepted before the box check. -/
theorem validate_region_offsets_empty_region (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) (hl : local_ranges.length = region.length)
    (hs : local_shape_memory.length = region.length) (hp : perm_axes.length = region.length)
    (hx : extra_count.val ≠ 0)
    (hle : ∀ a < region.length, (starts region)[a]! ≤ (ends region)[a]!)
    (hz : ∃ a < region.length, (ends region)[a]! = (starts region)[a]!) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      extra_count = ok (.Ok ()) := by
  obtain ⟨res, hres, -, h2, -⟩ := wp_spec_to_exists (pe_spatial_spec region)
  rw [h2 hle hz] at hres
  have hx' : extra_count ≠ 0#usize := fun h => hx (by simp [h])
  unfold validate_region_offsets
  simp [slice_len_eq_iff, hl, hs, hp, hx', hres]

/-- **Soundness.** An accepted nonempty in-box region of a valid layout has every element of
every extra block inside the storage. -/
theorem validate_region_offsets_refines_spec {N : ℕ} (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) (L : Layout N) (r : Region N)
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm)
    (hshape : vals local_shape_memory = List.ofFn L.memExt)
    (hx : 0 < extra_count.val) (hpre : Preflight L r)
    (hok : validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len
      region extra_count = ok (.Ok ())) :
    ∀ g ∈ r.toSet, ∀ e < extra_count.val, e * local_len.val + L.off g < storage_len.val := by
  obtain ⟨res, hres, -, h2⟩ := wp_spec_to_exists (pe_main L r local_ranges local_shape_memory perm_axes
    local_len storage_len region extra_count)
  rw [hok] at hres
  obtain ⟨-, hlt⟩ := (h2 ⟨hls, hle, hrs, hre, hperm, hshape, hpre⟩ hx).1 (by simpa using hres.symm)
  intro g hg e he
  have hoff : L.off g ≤ L.off (fun a => r.hi a - 1) :=
    Finset.sum_le_sum (fun a _ => Nat.mul_le_mul_right _ (Nat.sub_le_sub_right (by
      show g a ≤ r.hi a - 1
      have := hg a
      omega) _))
  have : e * local_len.val ≤ (extra_count.val - 1) * local_len.val :=
    Nat.mul_le_mul_right _ (by omega)
  omega

/-- **Completeness.** If the local block fits `usize`, `local_len` covers it, and the last
element of the last extra block lies inside the storage, the region is accepted. -/
theorem validate_region_offsets_complete {N : ℕ} (local_ranges : Slice AxisRange)
    (local_shape_memory perm_axes : Slice Std.Usize) (local_len storage_len : Std.Usize)
    (region : Slice AxisRange) (extra_count : Std.Usize) (L : Layout N) (r : Region N)
    (hls : starts local_ranges = List.ofFn L.lo) (hle : ends local_ranges = List.ofFn L.hi)
    (hrs : starts region = List.ofFn r.lo) (hre : ends region = List.ofFn r.hi)
    (hperm : vals perm_axes = permVals L.perm)
    (hshape : vals local_shape_memory = List.ofFn L.memExt)
    (hx : 0 < extra_count.val) (hpre : Preflight L r) (hmax : L.localLen ≤ Usize.max)
    (hll : L.localLen ≤ local_len.val)
    (hstore : (extra_count.val - 1) * local_len.val + L.off (fun a => r.hi a - 1) <
      storage_len.val) :
    validate_region_offsets local_ranges local_shape_memory perm_axes local_len storage_len region
      extra_count = ok (.Ok ()) := by
  obtain ⟨res, hres, -, h2⟩ := wp_spec_to_exists (pe_main L r local_ranges local_shape_memory perm_axes
    local_len storage_len region extra_count)
  rw [hres, (h2 ⟨hls, hle, hrs, hre, hperm, hshape, hpre⟩ hx).2 hmax hll hstore]

/-! ## Transport limits and verified execution peers -/

private lemma scaledSegmentValid_overflow_iff (count displacement countMax : Std.Usize)
    (mode : PencilSpec.Spec.Array.Transpose.TransportMode) :
    (countMax.val < count.val ∨
      (decide (mode = .allToAllv) = true ∧ countMax.val < displacement.val) ∨
      Usize.max < count.val + displacement.val) ↔
    ¬ PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
      count.val displacement.val 1 = true := by
  have h1 := usize_val_le_max count; have h2 := usize_val_le_max displacement
  cases mode <;> simp [PencilSpec.Spec.Array.Transpose.scaledSegmentValid, h1, h2] <;> omega

private lemma scaledSegmentValid_products {count disp batch countMax : ℕ}
    {mode : PencilSpec.Spec.Array.Transpose.TransportMode}
    (h : PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax mode count disp batch = true) :
    count * batch ≤ Usize.max ∧ disp * batch ≤ Usize.max := by
  have hp := of_decide_eq_true (by simpa [PencilSpec.Spec.Array.Transpose.scaledSegmentValid] using h)
  exact ⟨hp.1, hp.2.1⟩

theorem checked_mpi_count_refines_scaledSegmentValid (count displacement countMax : Std.Usize)
    (mode : PencilSpec.Spec.Array.Transpose.TransportMode) :
    checked_mpi_count count displacement (mode = .allToAllv) countMax =
      ok (if PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
          count.val displacement.val 1 then .Ok count else .Err .CountOverflow) := by
  rw [checked_mpi_count_spec]
  have hOv := scaledSegmentValid_overflow_iff count displacement countMax mode
  by_cases hv : PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
      count.val displacement.val 1 = true
  · rw [ite_eq_right (mt hOv.mp (not_not.mpr hv)), ite_eq_left hv]
  · rw [ite_eq_left (hOv.mpr hv), ite_eq_right hv]

theorem checked_partition_count_refines_scaledSegmentValid
    (count displacement total countMax : Std.Usize)
    (mode : PencilSpec.Spec.Array.Transpose.TransportMode) :
    checked_partition_count count displacement total (mode = .allToAllv) countMax =
      ok (if PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
          count.val displacement.val 1 then
          if count.val + displacement.val ≤ total.val then .Ok count else .Err .PreparationFailed
        else .Err .CountOverflow) := by
  rw [checked_partition_count_spec]
  have hOv := scaledSegmentValid_overflow_iff count displacement countMax mode
  by_cases hv : PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
      count.val displacement.val 1 = true
  · rw [ite_eq_right (mt hOv.mp (not_not.mpr hv)), ite_eq_left hv]
    by_cases ht : count.val + displacement.val ≤ total.val
    · rw [ite_eq_right (Nat.not_lt.mpr ht), ite_eq_left ht]
    · rw [ite_eq_left (Nat.lt_of_not_le ht), ite_eq_right ht]
  · rw [ite_eq_left (hOv.mpr hv), ite_eq_right hv]

theorem peer_scaled_refines_scaledSegmentValid
    (sendLen recvLen sendDisp recvDisp batch countMax : Std.Usize)
    (mode : PencilSpec.Spec.Array.Transpose.TransportMode) :
    ∃ scaled, peer_scaled sendLen recvLen sendDisp recvDisp batch = ok scaled ∧
      (∀ error, scaled = .Err error → error = .CountOverflow) ∧
      (∀ sendCount recvCount sendDisplacement recvDisplacement,
        scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) →
          sendCount.val = sendLen.val * batch.val ∧
          recvCount.val = recvLen.val * batch.val ∧
          sendDisplacement.val = sendDisp.val * batch.val ∧
          recvDisplacement.val = recvDisp.val * batch.val) ∧
      (PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
          sendLen.val sendDisp.val batch.val = true →
       PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
          recvLen.val recvDisp.val batch.val = true →
        ∃ sendCount recvCount sendDisplacement recvDisplacement,
          scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) ∧
          sendCount.val = sendLen.val * batch.val ∧
          recvCount.val = recvLen.val * batch.val ∧
          sendDisplacement.val = sendDisp.val * batch.val ∧
          recvDisplacement.val = recvDisp.val * batch.val) := by
  obtain ⟨scaled, hrun, hok, hvalues, herr⟩ :=
    peer_scaled_spec sendLen recvLen sendDisp recvDisp batch
  refine ⟨scaled, hrun, herr, hvalues, fun hSend hRecv => ?_⟩
  have hs := scaledSegmentValid_products hSend; have hr := scaledSegmentValid_products hRecv
  obtain ⟨⟨sc, rc, sd, rd⟩, hscaled⟩ := hok.mpr ⟨hs.1, hr.1, hs.2, hr.2⟩
  exact ⟨sc, rc, sd, rd, hscaled, hvalues sc rc sd rd hscaled⟩

theorem checked_partition_count_refines_prefixConsistent
    (segments : List PencilSpec.Spec.Array.Transpose.PeerSpatialSegment)
    (i : Nat) (hi : i < segments.length) (batch : Nat)
    (countMax : Std.Usize) (mode : PencilSpec.Spec.Array.Transpose.TransportMode)
    (sendCount sendDisplacement sendTotal recvCount recvDisplacement recvTotal : Std.Usize)
    (hPrefix : PencilSpec.Spec.Array.Transpose.PrefixConsistentPeers segments)
    (hSendCount : sendCount.val = (segments[i]'hi).sendSpatialLen * batch)
    (hSendDisplacement : sendDisplacement.val = (segments[i]'hi).sendSpatialDisp * batch)
    (hSendTotal : sendTotal.val =
      (segments.map PencilSpec.Spec.Array.Transpose.PeerSpatialSegment.sendSpatialLen).sum * batch)
    (hSendValid : PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
      sendCount.val sendDisplacement.val 1 = true)
    (hRecvCount : recvCount.val = (segments[i]'hi).recvSpatialLen * batch)
    (hRecvDisplacement : recvDisplacement.val = (segments[i]'hi).recvSpatialDisp * batch)
    (hRecvTotal : recvTotal.val =
      (segments.map PencilSpec.Spec.Array.Transpose.PeerSpatialSegment.recvSpatialLen).sum * batch)
    (hRecvValid : PencilSpec.Spec.Array.Transpose.scaledSegmentValid Usize.max countMax.val mode
      recvCount.val recvDisplacement.val 1 = true) :
    checked_partition_count sendCount sendDisplacement sendTotal (mode = .allToAllv) countMax =
      ok (.Ok sendCount) /\
    checked_partition_count recvCount recvDisplacement recvTotal (mode = .allToAllv) countMax =
      ok (.Ok recvCount) := by
  have hBounds := PencilSpec.Spec.Array.Transpose.prefixConsistent_implies_partition_bounds hPrefix
  have hSendEnd : sendCount.val + sendDisplacement.val ≤ sendTotal.val := by
    calc
      sendCount.val + sendDisplacement.val =
          (segments[i]'hi).sendSpatialLen * batch +
            (segments[i]'hi).sendSpatialDisp * batch := by rw [hSendCount, hSendDisplacement]
      _ = ((segments[i]'hi).sendSpatialDisp + (segments[i]'hi).sendSpatialLen) * batch := by
        rw [Nat.add_mul]
        omega
      _ ≤ (segments.map PencilSpec.Spec.Array.Transpose.PeerSpatialSegment.sendSpatialLen).sum * batch :=
        Nat.mul_le_mul_right batch (hBounds.1 i hi)
      _ = sendTotal.val := hSendTotal.symm
  have hRecvEnd : recvCount.val + recvDisplacement.val ≤ recvTotal.val := by
    calc
      recvCount.val + recvDisplacement.val =
          (segments[i]'hi).recvSpatialLen * batch +
            (segments[i]'hi).recvSpatialDisp * batch := by rw [hRecvCount, hRecvDisplacement]
      _ = ((segments[i]'hi).recvSpatialDisp + (segments[i]'hi).recvSpatialLen) * batch := by
        rw [Nat.add_mul]
        omega
      _ ≤ (segments.map PencilSpec.Spec.Array.Transpose.PeerSpatialSegment.recvSpatialLen).sum * batch :=
        Nat.mul_le_mul_right batch (hBounds.2 i hi)
      _ = recvTotal.val := hRecvTotal.symm
  constructor
  · simpa [hSendValid, hSendEnd] using
      checked_partition_count_refines_scaledSegmentValid sendCount sendDisplacement sendTotal
        countMax mode
  · simpa [hRecvValid, hRecvEnd] using
      checked_partition_count_refines_scaledSegmentValid recvCount recvDisplacement recvTotal
        countMax mode

structure ImplRegionLayout where
  localRanges : Slice AxisRange
  localShapeMemory : Slice Std.Usize
  permAxes : Slice Std.Usize
  localLen : Std.Usize
  storageLen : Std.Usize

structure ImplPeerInput where
  peerRank : Std.Usize
  peerCoord : Std.Usize
  sendSpatialLen : Std.Usize
  recvSpatialLen : Std.Usize
  sendSpatialDisp : Std.Usize
  recvSpatialDisp : Std.Usize
  sendRegion : Slice AxisRange
  recvRegion : Slice AxisRange

def ImplPeerInput.segment (peer : ImplPeerInput) :
    PencilSpec.Spec.Array.Transpose.PeerSpatialSegment :=
  ⟨peer.sendSpatialLen.val, peer.recvSpatialLen.val,
    peer.sendSpatialDisp.val, peer.recvSpatialDisp.val⟩

private theorem sum_map_mul_right_impl (values : List Nat) (batch : Nat) :
    (values.map (· * batch)).sum = values.sum * batch := by
  induction values with
  | nil => simp
  | cons value values ih => simp [ih, Nat.add_mul]

theorem implPeerInput_segment_refines_peer_scaled (peer : ImplPeerInput)
    (batch : Nat) (extraCount : Std.Usize) (hBatch : extraCount.val = batch) :
    ∃ scaled, peer_scaled peer.sendSpatialLen peer.recvSpatialLen peer.sendSpatialDisp
      peer.recvSpatialDisp extraCount = ok scaled ∧
      (∀ sendCount recvCount sendDisplacement recvDisplacement,
        scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) →
          sendCount.val = peer.segment.sendSpatialLen * batch ∧
          recvCount.val = peer.segment.recvSpatialLen * batch ∧
          sendDisplacement.val = peer.segment.sendSpatialDisp * batch ∧
          recvDisplacement.val = peer.segment.recvSpatialDisp * batch) := by
  obtain ⟨scaled, hrun, -, hvalues, -⟩ :=
    peer_scaled_spec peer.sendSpatialLen peer.recvSpatialLen peer.sendSpatialDisp
      peer.recvSpatialDisp extraCount
  refine ⟨scaled, hrun, ?_⟩
  intro sendCount recvCount sendDisplacement recvDisplacement hscaled
  obtain ⟨hSend, hRecv, hSendDisp, hRecvDisp⟩ :=
    hvalues sendCount recvCount sendDisplacement recvDisplacement hscaled
  exact ⟨by simpa [ImplPeerInput.segment, hBatch] using hSend,
    by simpa [ImplPeerInput.segment, hBatch] using hRecv,
    by simpa [ImplPeerInput.segment, hBatch] using hSendDisp,
    by simpa [ImplPeerInput.segment, hBatch] using hRecvDisp⟩

def regionLenMatches (region : Slice AxisRange) (expected : Std.Usize) : Bool :=
  match Aeneas.Std.Result.match (region_spatial_len region) with
  | Aeneas.Std.MatchResult.ok (.Ok actual) => actual == expected
  | Aeneas.Std.MatchResult.ok (.Err _) => false
  | Aeneas.Std.MatchResult.vis _ _ => false
  | Aeneas.Std.MatchResult.div => false

def regionOffsetsValid (layout : ImplRegionLayout) (region : Slice AxisRange)
    (extraCount : Std.Usize) : Bool :=
  match Aeneas.Std.Result.match
      (validate_region_offsets layout.localRanges layout.localShapeMemory layout.permAxes
        layout.localLen layout.storageLen region extraCount) with
  | Aeneas.Std.MatchResult.ok (.Ok ()) => true
  | Aeneas.Std.MatchResult.ok (.Err _) => false
  | Aeneas.Std.MatchResult.vis _ _ => false
  | Aeneas.Std.MatchResult.div => false

theorem regionLenMatches_exact (region : Slice AxisRange) (expected : Std.Usize) :
    regionLenMatches region expected = true ↔
      region_spatial_len region = ok (.Ok expected) := by
  cases h : region_spatial_len region with
  | ret result =>
    cases result with
    | Ok actual => simp [regionLenMatches, h]
    | Err error => simp [regionLenMatches, h]
  | vis effect continuation => simp [regionLenMatches, h]
  | div => simp [regionLenMatches, h]

theorem regionOffsetsValid_exact (layout : ImplRegionLayout)
    (region : Slice AxisRange) (extraCount : Std.Usize) :
    regionOffsetsValid layout region extraCount = true ↔
      validate_region_offsets layout.localRanges layout.localShapeMemory layout.permAxes
        layout.localLen layout.storageLen region extraCount = ok (.Ok ()) := by
  cases h : validate_region_offsets layout.localRanges layout.localShapeMemory layout.permAxes
      layout.localLen layout.storageLen region extraCount with
  | ret result =>
    cases result with
    | Ok _ => simp [regionOffsetsValid, h]
    | Err error => simp [regionOffsetsValid, h]
  | vis effect continuation => simp [regionOffsetsValid, h]
  | div => simp [regionOffsetsValid, h]

/-- The send proof follows `intersect_ranges(local_ranges, peer_ranges)` before
checking the returned region against the same local layout. -/
theorem plan_peer_send_region_checks_succeed
    (sourceLayout : ImplRegionLayout) (peerRanges intersectionBuffer region : Slice AxisRange)
    (extraCount sendSpatialLen : Std.Usize)
    (_hIntersection : intersect_ranges sourceLayout.localRanges peerRanges intersectionBuffer =
      ok (.Ok (), region))
    (hLength : region_spatial_len region = ok (.Ok sendSpatialLen))
    (hOffsets : validate_region_offsets sourceLayout.localRanges sourceLayout.localShapeMemory
      sourceLayout.permAxes sourceLayout.localLen sourceLayout.storageLen region extraCount =
        ok (.Ok ())) :
    regionLenMatches region sendSpatialLen = true /\
    regionOffsetsValid sourceLayout region extraCount = true := by
  exact ⟨(regionLenMatches_exact region sendSpatialLen).2 hLength,
    (regionOffsetsValid_exact sourceLayout region extraCount).2 hOffsets⟩

/-- The receive proof follows `intersect_ranges(peer_ranges, local_ranges)` and
checks the returned region against the destination layout. -/
theorem plan_peer_recv_region_checks_succeed
    (destinationLayout : ImplRegionLayout) (peerRanges intersectionBuffer region : Slice AxisRange)
    (extraCount recvSpatialLen : Std.Usize)
    (_hIntersection : intersect_ranges peerRanges destinationLayout.localRanges
      intersectionBuffer = ok (.Ok (), region))
    (hLength : region_spatial_len region = ok (.Ok recvSpatialLen))
    (hOffsets : validate_region_offsets destinationLayout.localRanges
      destinationLayout.localShapeMemory destinationLayout.permAxes destinationLayout.localLen
      destinationLayout.storageLen region extraCount = ok (.Ok ())) :
    regionLenMatches region recvSpatialLen = true /\
    regionOffsetsValid destinationLayout region extraCount = true := by
  exact ⟨(regionLenMatches_exact region recvSpatialLen).2 hLength,
    (regionOffsetsValid_exact destinationLayout region extraCount).2 hOffsets⟩

def mkVerifiedPlanPeer (sourceLayout destinationLayout : ImplRegionLayout)
    (extraCount : Std.Usize) (peer : ImplPeerInput) :
    PencilSpec.Spec.Array.Transpose.PlanPeerDescriptor :=
  { peerRank := peer.peerRank.val
    peerCoord := peer.peerCoord.val
    seg := peer.segment
    regionBoundsOk :=
      regionLenMatches peer.sendRegion peer.sendSpatialLen &&
      regionLenMatches peer.recvRegion peer.recvSpatialLen &&
      regionOffsetsValid sourceLayout peer.sendRegion extraCount &&
      regionOffsetsValid destinationLayout peer.recvRegion extraCount }

theorem mkVerifiedPlanPeer_regionBoundsOk
    (sourceLayout destinationLayout : ImplRegionLayout) (extraCount : Std.Usize)
    (peer : ImplPeerInput)
    (hSend : regionLenMatches peer.sendRegion peer.sendSpatialLen = true /\
      regionOffsetsValid sourceLayout peer.sendRegion extraCount = true)
    (hRecv : regionLenMatches peer.recvRegion peer.recvSpatialLen = true /\
      regionOffsetsValid destinationLayout peer.recvRegion extraCount = true) :
    (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount peer).regionBoundsOk = true := by
  simp [mkVerifiedPlanPeer, hSend.1, hSend.2, hRecv.1, hRecv.2]

theorem mkVerifiedPlanPeer_rejects_mismatched_stored_len
    (sourceLayout destinationLayout : ImplRegionLayout) (extraCount : Std.Usize)
    (peer : ImplPeerInput) (actualLen : Std.Usize)
    (hLength : region_spatial_len peer.sendRegion = ok (.Ok actualLen))
    (hMismatch : actualLen ≠ peer.sendSpatialLen) :
    (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount peer).regionBoundsOk = false := by
  cases hsend : regionLenMatches peer.sendRegion peer.sendSpatialLen with
  | false => simp [mkVerifiedPlanPeer, hsend]
  | true =>
    have hr := (regionLenMatches_exact peer.sendRegion peer.sendSpatialLen).1 hsend
    rw [hLength] at hr; cases Result.ok_injective hr; exact absurd rfl hMismatch

/-- The constructed-plan bridge is conditional on the exact execution metadata:
all peers share one batch and the two initialized storage lengths. -/
theorem verifiedPlanPeers_satisfy_execution_guards
    (axisExtent localCoord batch sourceLen destinationLen : Nat)
    (extraCount : Std.Usize) (sourceLayout destinationLayout : ImplRegionLayout)
    (peers : List ImplPeerInput)
    (hBatch : extraCount.val = batch)
    (hSrcStorage : sourceLayout.storageLen.val = sourceLen)
    (hDstStorage : destinationLayout.storageLen.val = destinationLen)
    (hSrcLen : sourceLen = sourceLayout.localLen.val * batch)
    (hDstLen : destinationLen = destinationLayout.localLen.val * batch)
    (hPeerCount : peers.length = axisExtent) (hLocalCoord : localCoord < axisExtent)
    (hRanksNodup : (peers.map (fun peer => peer.peerRank.val)).Nodup)
    (hRanksBound : ∀ peer ∈ peers, peer.peerRank.val < peers.length)
    (hCoordsNodup : (peers.map (fun peer => peer.peerCoord.val)).Nodup)
    (hCoordsBound : ∀ peer ∈ peers, peer.peerCoord.val < axisExtent)
    (hPrefix : PencilSpec.Spec.Array.Transpose.PrefixConsistentPeers
      (peers.map ImplPeerInput.segment))
    (hSendTotal : (peers.map (fun peer => peer.sendSpatialLen.val)).sum = sourceLayout.localLen.val)
    (hRecvTotal : (peers.map (fun peer => peer.recvSpatialLen.val)).sum =
      destinationLayout.localLen.val)
    (hSendLength : ∀ peer ∈ peers,
      region_spatial_len peer.sendRegion = ok (.Ok peer.sendSpatialLen))
    (hRecvLength : ∀ peer ∈ peers,
      region_spatial_len peer.recvRegion = ok (.Ok peer.recvSpatialLen))
    (hSendOffsets : ∀ peer ∈ peers,
      validate_region_offsets sourceLayout.localRanges sourceLayout.localShapeMemory
        sourceLayout.permAxes sourceLayout.localLen sourceLayout.storageLen peer.sendRegion
        extraCount = ok (.Ok ()))
    (hRecvOffsets : ∀ peer ∈ peers,
      validate_region_offsets destinationLayout.localRanges destinationLayout.localShapeMemory
        destinationLayout.permAxes destinationLayout.localLen destinationLayout.storageLen
        peer.recvRegion extraCount = ok (.Ok ())) :
    PencilSpec.Spec.Array.Transpose.WellFormedPlanPeers axisExtent sourceLayout.localLen.val
      destinationLayout.localLen.val localCoord
      (peers.map (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount)) /\
    sourceLayout.storageLen.val =
      (peers.map (fun peer => peer.sendSpatialLen.val * batch)).sum /\
    destinationLayout.storageLen.val =
      (peers.map (fun peer => peer.recvSpatialLen.val * batch)).sum /\
    (∀ peer ∈ peers,
      ∃ scaled, peer_scaled peer.sendSpatialLen peer.recvSpatialLen peer.sendSpatialDisp
        peer.recvSpatialDisp extraCount = ok scaled ∧
        (∀ sendCount recvCount sendDisplacement recvDisplacement,
          scaled = .Ok (sendCount, recvCount, sendDisplacement, recvDisplacement) →
            sendCount.val = peer.segment.sendSpatialLen * batch ∧
            recvCount.val = peer.segment.recvSpatialLen * batch ∧
            sendDisplacement.val = peer.segment.sendSpatialDisp * batch ∧
            recvDisplacement.val = peer.segment.recvSpatialDisp * batch)) := by
  have hRegions : ∀ peer ∈ peers,
      (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount peer).regionBoundsOk = true := by
    intro peer hpeer
    have hSendChecks : regionLenMatches peer.sendRegion peer.sendSpatialLen = true /\
        regionOffsetsValid sourceLayout peer.sendRegion extraCount = true :=
      ⟨(regionLenMatches_exact peer.sendRegion peer.sendSpatialLen).2 (hSendLength peer hpeer),
        (regionOffsetsValid_exact sourceLayout peer.sendRegion extraCount).2
          (hSendOffsets peer hpeer)⟩
    have hRecvChecks : regionLenMatches peer.recvRegion peer.recvSpatialLen = true /\
        regionOffsetsValid destinationLayout peer.recvRegion extraCount = true :=
      ⟨(regionLenMatches_exact peer.recvRegion peer.recvSpatialLen).2 (hRecvLength peer hpeer),
        (regionOffsetsValid_exact destinationLayout peer.recvRegion extraCount).2
          (hRecvOffsets peer hpeer)⟩
    exact mkVerifiedPlanPeer_regionBoundsOk sourceLayout destinationLayout extraCount peer
      hSendChecks hRecvChecks
  have hSegmentMap :
      (peers.map (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount)).map
        PencilSpec.Spec.Array.Transpose.PlanPeerDescriptor.seg =
        peers.map ImplPeerInput.segment := by
    simp [mkVerifiedPlanPeer, ImplPeerInput.segment, List.map_map, Function.comp_def]
  have hWF : PencilSpec.Spec.Array.Transpose.WellFormedPlanPeers axisExtent
      sourceLayout.localLen.val destinationLayout.localLen.val localCoord
      (peers.map (mkVerifiedPlanPeer sourceLayout destinationLayout extraCount)) := by
    refine ⟨by simp [hPeerCount], hLocalCoord, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hSegmentMap]
      exact hPrefix
    · simpa [List.map_map, Function.comp_def, mkVerifiedPlanPeer] using hRanksNodup
    · intro descriptor hdescriptor
      rcases List.mem_map.mp hdescriptor with ⟨peer, hpeer, rfl⟩
      simpa [mkVerifiedPlanPeer] using hRanksBound peer hpeer
    · simpa [List.map_map, Function.comp_def, mkVerifiedPlanPeer] using hCoordsNodup
    · intro descriptor hdescriptor
      rcases List.mem_map.mp hdescriptor with ⟨peer, hpeer, rfl⟩
      simpa [mkVerifiedPlanPeer] using hCoordsBound peer hpeer
    · simpa [List.map_map, Function.comp_def, ImplPeerInput.segment,
        mkVerifiedPlanPeer] using hSendTotal
    · simpa [List.map_map, Function.comp_def, ImplPeerInput.segment,
        mkVerifiedPlanPeer] using hRecvTotal
    · intro descriptor hdescriptor
      rcases List.mem_map.mp hdescriptor with ⟨peer, hpeer, rfl⟩
      exact hRegions peer hpeer
  have hSourceStorage : sourceLayout.storageLen.val =
      (peers.map (fun peer => peer.sendSpatialLen.val * batch)).sum := by
    rw [hSrcStorage, hSrcLen, ← hSendTotal, ← sum_map_mul_right_impl]
    simp [List.map_map, Function.comp_def]
  have hDestinationStorage : destinationLayout.storageLen.val =
      (peers.map (fun peer => peer.recvSpatialLen.val * batch)).sum := by
    rw [hDstStorage, hDstLen, ← hRecvTotal, ← sum_map_mul_right_impl]
    simp [List.map_map, Function.comp_def]
  exact ⟨hWF, hSourceStorage, hDestinationStorage, fun peer _ =>
    implPeerInput_segment_refines_peer_scaled peer batch extraCount hBatch⟩

private def singletonAxisRange (start finish : Std.Usize) : Slice AxisRange :=
  Slice.from [⟨start, finish⟩] (by simp; exact usize_max_pos)

private theorem singleton_unit_region_spatial_len (start finish : Std.Usize)
    (hgap : finish.val = start.val + 1) :
    region_spatial_len (singletonAxisRange start finish) = ok (.Ok 1#usize) := by
  let logical : PencilSpec.Algorithm.Array.TransposeDistributed.Region 1 :=
    ⟨fun _ => start.val, fun _ => finish.val⟩
  have hstarts : starts (singletonAxisRange start finish) = List.ofFn logical.lo := by
    simp [starts, singletonAxisRange, logical]
  have hends : ends (singletonAxisRange start finish) = List.ofFn logical.hi := by
    simp [ends, singletonAxisRange, logical]
  have hle : ∀ axis, logical.lo axis ≤ logical.hi axis := by
    intro axis; fin_cases axis; simp [logical]; omega
  obtain ⟨res, hrun, hproduct, -, -⟩ :=
    region_spatial_len_refines_spec (singletonAxisRange start finish) logical hstarts hends hle
  have hExtent : logical.ext 0 = 1 := by
    simp [logical, PencilSpec.Algorithm.Array.TransposeDistributed.Region.ext, hgap]
  have h1 : 1 ≤ Usize.max := usize_max_pos
  cases res with
  | Ok value =>
    rw [hrun, UScalar.eq_of_val_eq (show value.val = (1#usize : Std.Usize).val by
      simpa [PencilSpec.Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec, hExtent, h1] using
        hproduct)]
  | Err error =>
    simp [PencilSpec.Spec.Io.IoPersistence.ZeroFirstCheckedProductSpec, hExtent, h1] at hproduct

private def outOfBoxSourceLayout : ImplRegionLayout :=
  { localRanges := singletonAxisRange 0#usize 1#usize
    localShapeMemory := Slice.from [1#usize] (by simp; exact usize_max_pos)
    permAxes := Slice.from [0#usize] (by simp; exact usize_max_pos)
    localLen := 1#usize
    storageLen := 1#usize }

private def outOfBoxPeer : ImplPeerInput :=
  { peerRank := 0#usize
    peerCoord := 0#usize
    sendSpatialLen := 1#usize
    recvSpatialLen := 1#usize
    sendSpatialDisp := 0#usize
    recvSpatialDisp := 0#usize
    sendRegion := singletonAxisRange 1#usize 2#usize
    recvRegion := singletonAxisRange 0#usize 1#usize }

private theorem out_of_box_region_inside_exact :
    region_inside outOfBoxSourceLayout.localRanges outOfBoxPeer.sendRegion =
      ok (.Err .PreparationFailed) := by
  apply eq_ok_of_spec
  change region_inside (singletonAxisRange 0#usize 1#usize)
      (singletonAxisRange 1#usize 2#usize) ⦃ fun result => result = .Err .PreparationFailed ⦄
  wp_loop region_inside region_inside_loop
    measure (fun j : Std.Usize => 1 - j.val)
    inv (fun j : Std.Usize => j.val = 0)
  · intro j hj
    unfold region_inside_loop.body
    have hj0 : j = 0#usize := UScalar.eq_of_val_eq (by simpa using hj)
    have hlt : j < Slice.len (singletonAxisRange 1#usize 2#usize) := by
      simp [hj0, singletonAxisRange]
    simp only [hlt, ↓reduceIte]
    wp_bind (Slice.index_usize_spec (singletonAxisRange 0#usize 1#usize) j
      (by simp [hj0, singletonAxisRange])) as _ rfl
    wp_bind (Slice.index_usize_spec (singletonAxisRange 1#usize 2#usize) j
      (by simp [hj0, singletonAxisRange])) as _ rfl
    simp [hj0, singletonAxisRange]
  · simp

private theorem out_of_box_zero_offsets_valid (s f : Std.Usize) :
    regionOffsetsValid outOfBoxSourceLayout (singletonAxisRange s f) 0#usize = true :=
  (regionOffsetsValid_exact _ _ _).2 <| by
    apply validate_region_offsets_extra_zero <;> simp [outOfBoxSourceLayout, singletonAxisRange]

private theorem out_of_box_send_offsets_rejected :
    validate_region_offsets outOfBoxSourceLayout.localRanges
      outOfBoxSourceLayout.localShapeMemory outOfBoxSourceLayout.permAxes
      outOfBoxSourceLayout.localLen outOfBoxSourceLayout.storageLen
      outOfBoxPeer.sendRegion 1#usize = ok (.Err .PreparationFailed) := by
  have hspatial : region_spatial_len outOfBoxPeer.sendRegion = ok (.Ok 1#usize) :=
    singleton_unit_region_spatial_len 1#usize 2#usize (by decide)
  unfold validate_region_offsets; dsimp only
  rw [slice_len_eq_false (by simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange]),
    slice_len_eq_false (by simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange]),
    slice_len_eq_false (by simp [outOfBoxSourceLayout, outOfBoxPeer, singletonAxisRange])]
  simp [hspatial, out_of_box_region_inside_exact, bind_ok,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]

theorem mkVerifiedPlanPeer_batch_zero_vs_one_out_of_box :
    (mkVerifiedPlanPeer outOfBoxSourceLayout outOfBoxSourceLayout 0#usize outOfBoxPeer).regionBoundsOk = true /\
    regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion 1#usize = false /\
    (mkVerifiedPlanPeer outOfBoxSourceLayout outOfBoxSourceLayout 1#usize outOfBoxPeer).regionBoundsOk =
      false := by
  have hSendLen := (regionLenMatches_exact outOfBoxPeer.sendRegion 1#usize).2
    (singleton_unit_region_spatial_len 1#usize 2#usize (by decide))
  have hRecvLen := (regionLenMatches_exact outOfBoxPeer.recvRegion 1#usize).2
    (singleton_unit_region_spatial_len 0#usize 1#usize (by decide))
  have hAtZero := mkVerifiedPlanPeer_regionBoundsOk outOfBoxSourceLayout
    outOfBoxSourceLayout 0#usize outOfBoxPeer
    ⟨hSendLen, out_of_box_zero_offsets_valid 1#usize 2#usize⟩
    ⟨hRecvLen, out_of_box_zero_offsets_valid 0#usize 1#usize⟩
  have hSendOffsetOne : regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion
      1#usize = false := by
    cases hvalid : regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion 1#usize with
    | false => rfl
    | true =>
      have hok := (regionOffsetsValid_exact outOfBoxSourceLayout outOfBoxPeer.sendRegion
        1#usize).1 hvalid
      rw [out_of_box_send_offsets_rejected] at hok
      cases Result.ok_injective hok
  refine ⟨hAtZero, hSendOffsetOne, ?_⟩
  change (regionLenMatches outOfBoxPeer.sendRegion 1#usize &&
    regionLenMatches outOfBoxPeer.recvRegion 1#usize &&
    regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.sendRegion 1#usize &&
    regionOffsetsValid outOfBoxSourceLayout outOfBoxPeer.recvRegion 1#usize) = false
  rw [hSendLen, hRecvLen, hSendOffsetOne]
  simp

end PencilSpec.Impl.Array.Transpose.RegionBounds
