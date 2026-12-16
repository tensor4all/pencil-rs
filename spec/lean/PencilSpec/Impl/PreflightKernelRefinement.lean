import Aeneas
import PencilSpec.Algorithm.Preflight
import PencilSpec.Spec.Collectives
import PencilSpec.Impl.PreflightKernel

/-!
# End-to-end Rust-to-Algorithm-to-Spec refinement for `preflight_kernel.rs`

Connects the Aeneas-extracted `expand_for_max` and `split_min_max` in
`PencilSpec.Impl.PreflightKernel` to `PencilSpec.Algorithm.Preflight` and
`PencilSpec.Spec.Collectives.CollectiveAgree`.

- `u64_not_val`: the extracted `~~~` on a `U64` is `complement 64`, via
  `toNat_add_toNat_not_64`.
- `expand_for_max_spec` / `expand_for_max_err`: both outcomes return Aeneas `ok`.
  When `paired.length = 2 * values.length` the result is `Ok` and `paired'` holds
  `[values, !values]` (`Expanded`); otherwise it is `LengthMismatch` with `paired`
  unchanged.
- `split_min_max_spec` / `split_min_max_err`: the same for `split_min_max`. On
  `maximum.length = minimum.length` and `reduced.length = 2 * minimum.length` it
  returns `Ok` with the first half in `maximum'` and the complemented second half
  in `minimum'` (`SplitMinMax`). On any other lengths it returns
  `LengthMismatch` with both outputs unchanged.
- `agree_header_end_to_end`: per-rank `expand_for_max`, an elementwise MAX over
  any nonempty rank set, then `split_min_max` give `minimum' = maximum'` iff all
  ranks supplied the same header (`agreeHeader_complement_iff`,
  `CollectiveAgree`).

The MPI all-reduce itself is not extracted. The theorem takes its result as any
slice whose words are the rank-wise maxima.
-/

namespace PencilSpec.Impl.PreflightKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Preflight
open PencilSpec.Impl.PreflightKernel

private lemma wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

/-- Rust's `!x` on a `u64` is the arithmetic `complement 64` of `Algorithm.Preflight`. -/
theorem u64_not_val (x : Std.U64) : (~~~x).val = complement 64 x.val := by
  have h := toNat_add_toNat_not_64 x.bv
  have hx : x.val < 2 ^ 64 := x.hBounds
  have hv : x.val = x.bv.toNat := rfl
  have hn : (~~~x).val = (~~~x.bv).toNat := rfl
  unfold complement
  omega

private lemma set_getElem! (s : Slice Std.U64) (i : Std.Usize) (x : Std.U64) (j : ℕ)
    (h : i.val < s.length) :
    (s.set i x).val[j]! = if j = i.val then x else s.val[j]! := by
  simp [Slice.set_val_eq, List.getElem?_set]
  by_cases hj : j = i.val
  · subst hj; simp [h]
  · simp [hj, Ne.symm hj]

private lemma getElem_eq_getElem! (s : Slice Std.U64) (i : ℕ) (h : i < s.val.length) :
    s.val[i] = s.val[i]! := by
  simp [getElem!_pos s.val i h]

private lemma half_max :
    ∃ half : Std.Usize, core.num.Usize.MAX / 2#usize = ok half ∧ half.val = Usize.max / 2 := by
  obtain ⟨half, hok, hval⟩ :=
    wp_spec_to_exists (Usize.div_spec core.num.Usize.MAX (y := 2#usize) (by decide))
  exact ⟨half, hok, by simpa [core.num.Usize.MAX] using hval⟩

private lemma double_len (len : Std.Usize) (h : len.val ≤ Usize.max / 2) :
    ∃ m : Std.Usize, len * 2#usize = ok m ∧ m.val = 2 * len.val := by
  obtain ⟨m, hok, hval⟩ :=
    wp_spec_to_exists (Usize.mul_spec (x := len) (y := 2#usize) (by simp; omega))
  exact ⟨m, hok, by simp at hval; omega⟩

/-- What `expand_for_max` leaves in a buffer of `2 * values.length` words. -/
def Expanded (values paired : Slice Std.U64) : Prop :=
  ∀ i < values.length, paired.val[i]! = values.val[i]! ∧
    (paired.val[values.length + i]!).val = complement 64 (values.val[i]!).val

private lemma expand_for_max_loop_spec (values paired : Slice Std.U64) (len : Std.Usize)
    (hlen : len.val = values.length) (hpaired : paired.length = 2 * values.length) :
    expand_for_max_loop values paired len 0#usize ⦃ p =>
      p.length = paired.length ∧ Expanded values p ⦄ := by
  unfold expand_for_max_loop
  apply loop.spec_decr_nat
    (measure := fun st => len.val - st.2.val)
    (inv := fun st => st.1.length = paired.length ∧ st.2.val ≤ len.val ∧
      ∀ j < st.2.val, st.1.val[j]! = values.val[j]! ∧
        (st.1.val[values.length + j]!).val = complement 64 (values.val[j]!).val)
  · rintro ⟨p, k⟩ ⟨hp, hk, hpre⟩
    dsimp only at hp hk hpre
    have hmax := paired.property
    simp only [Slice.length] at hlen hpaired hp hpre ⊢
    unfold expand_for_max_loop.body
    by_cases hlt : k < len
    · have hkv : k.val < len.val := hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec values k (by simp only [Slice.length]; omega))
      intro v hv
      apply WP.spec_bind (Slice.update_spec p k v (by simp only [Slice.length]; omega))
      intro p1 hp1
      apply WP.spec_bind (Usize.add_spec (x := len) (y := k) (by omega))
      intro k2 hk2
      apply WP.spec_bind (UScalar.not_spec v)
      intro nv hnv
      have hp1len : p1.val.length = paired.val.length := by rw [hp1]; simpa using hp
      apply WP.spec_bind (Slice.update_spec p1 k2 nv (by simp only [Slice.length]; omega))
      intro p2 hp2
      apply WP.spec_bind (Usize.add_spec (x := k) (y := 1#usize) (by simp; omega))
      intro k3 hk3
      simp only [WP.spec_ok]
      have hk3v : k3.val = k.val + 1 := by simpa using hk3
      have hb1 : k.val < p.length := by simp only [Slice.length]; omega
      have hb2 : k2.val < p1.length := by simp only [Slice.length]; omega
      have hv! : v = values.val[k.val]! := by
        rw [hv]; exact getElem_eq_getElem! values k.val (by omega)
      refine ⟨⟨?_, by omega, ?_⟩, by omega⟩
      · rw [hp2]; simpa using hp1len
      · intro j hj
        rw [hp2, set_getElem! p1 k2 nv _ hb2, set_getElem! p1 k2 nv _ hb2, hp1,
          set_getElem! p k v _ hb1, set_getElem! p k v _ hb1]
        by_cases hjk : j = k.val
        · subst hjk
          simp only [show k.val ≠ k2.val by omega, show values.val.length + k.val = k2.val by omega,
            ↓reduceIte, hnv, u64_not_val, hv!, and_self]
        · simp only [show j ≠ k2.val by omega, show values.val.length + j ≠ k2.val by omega,
            show values.val.length + j ≠ k.val by omega, hjk, ↓reduceIte]
          exact hpre j (by omega)
    · have hkv : ¬ k.val < len.val := hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      exact ⟨hp, fun j hj => hpre j (by simp only [Slice.length] at hj; omega)⟩
  · exact ⟨rfl, by simp, fun j hj => by simp at hj⟩

/-- On exact lengths, `expand_for_max` returns `Ok` and writes `[values, !values]`. -/
theorem expand_for_max_spec (values paired : Slice Std.U64)
    (hlen : paired.length = 2 * values.length) :
    ∃ paired' : Slice Std.U64,
      expand_for_max values paired = ok (core.result.Result.Ok (), paired') ∧
      paired'.length = paired.length ∧ Expanded values paired' := by
  have hmax := paired.property
  simp only [Slice.length] at hlen hmax
  obtain ⟨half, hhalf, hhalfv⟩ := half_max
  have hle : ¬ Slice.len values > half := by
    change ¬ half.val < (Slice.len values).val
    simp only [Slice.len_val, Slice.length] at hlen hmax ⊢; omega
  obtain ⟨m, hm, hmv⟩ := double_len (Slice.len values) (by
    simp only [Slice.len_val, Slice.length] at hlen hmax ⊢; omega)
  have hne : (Slice.len paired != m) = false := by
    simp only [Slice.len_val, Slice.length] at hmv
    simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val, Slice.length]
    omega
  have hspec : expand_for_max values paired ⦃ r =>
      ∃ paired', r = (core.result.Result.Ok (), paired') ∧
        paired'.length = paired.length ∧ Expanded values paired' ⦄ := by
    unfold expand_for_max
    simp only [hhalf, hle, hm, hne, bind_ok, ↓reduceIte, Bool.false_eq_true]
    apply WP.spec_bind (expand_for_max_loop_spec values paired (Slice.len values) (by simp) hlen)
    rintro p ⟨hplen, hp⟩
    simp only [WP.spec_ok]
    exact ⟨p, rfl, hplen, hp⟩
  obtain ⟨_, hres, paired', rfl, hl, hp⟩ := wp_spec_to_exists hspec
  exact ⟨paired', hres, hl, hp⟩

/-- On any other length, `expand_for_max` returns `LengthMismatch` and leaves
`paired` unchanged. -/
theorem expand_for_max_err (values paired : Slice Std.U64)
    (hlen : paired.length ≠ 2 * values.length) :
    expand_for_max values paired =
      ok (core.result.Result.Err PreflightKernelError.LengthMismatch, paired) := by
  simp only [Slice.length] at hlen
  obtain ⟨half, hhalf, hhalfv⟩ := half_max
  unfold expand_for_max
  simp only [hhalf, bind_ok]
  by_cases hgt : Slice.len values > half
  · simp only [hgt, ↓reduceIte]
  · have hgtv : ¬ half.val < values.val.length := by
      have : ¬ half.val < (Slice.len values).val := hgt
      rwa [Slice.len_val] at this
    obtain ⟨m, hm, hmv⟩ := double_len (Slice.len values) (by simp only [Slice.len_val, Slice.length]; omega)
    have hne : (Slice.len paired != m) = true := by
      simp only [Slice.len_val, Slice.length] at hmv
      simp only [bne_iff_ne, ne_eq, UScalar.eq_equiv, Slice.len_val, Slice.length]
      omega
    simp only [hgt, hm, hne, bind_ok, ↓reduceIte]

/-- What `split_min_max` leaves in `minimum` and `maximum`: the first half of
`reduced` as the maximum and the complemented second half as the minimum. -/
def SplitMinMax (reduced minimum maximum : Slice Std.U64) : Prop :=
  ∀ i < minimum.length, maximum.val[i]! = reduced.val[i]! ∧
    (minimum.val[i]!).val = complement 64 (reduced.val[minimum.length + i]!).val

private lemma split_min_max_loop_spec (reduced minimum maximum : Slice Std.U64) (len : Std.Usize)
    (hlen : len.val = minimum.length) (hmax : maximum.length = minimum.length)
    (hreduced : reduced.length = 2 * minimum.length) :
    split_min_max_loop reduced minimum maximum len 0#usize ⦃ r =>
      r.1.length = minimum.length ∧ r.2.length = maximum.length ∧
        SplitMinMax reduced r.1 r.2 ⦄ := by
  unfold split_min_max_loop
  apply loop.spec_decr_nat
    (measure := fun st => len.val - st.2.2.val)
    (inv := fun st => st.1.length = minimum.length ∧ st.2.1.length = maximum.length ∧
      st.2.2.val ≤ len.val ∧
      ∀ j < st.2.2.val, st.2.1.val[j]! = reduced.val[j]! ∧
        (st.1.val[j]!).val = complement 64 (reduced.val[minimum.length + j]!).val)
  · rintro ⟨mn, mx, k⟩ ⟨hmn, hmx, hk, hpre⟩
    dsimp only at hmn hmx hk hpre
    have hbound := reduced.property
    simp only [Slice.length] at hlen hmax hreduced hmn hmx hpre ⊢
    unfold split_min_max_loop.body
    by_cases hlt : k < len
    · have hkv : k.val < len.val := hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec reduced k (by simp only [Slice.length]; omega))
      intro v hv
      apply WP.spec_bind (Slice.update_spec mx k v (by simp only [Slice.length]; omega))
      intro mx1 hmx1
      apply WP.spec_bind (Usize.add_spec (x := len) (y := k) (by omega))
      intro k2 hk2
      apply WP.spec_bind (Slice.index_usize_spec reduced k2 (by simp only [Slice.length]; omega))
      intro w hw
      apply WP.spec_bind (UScalar.not_spec w)
      intro nw hnw
      apply WP.spec_bind (Slice.update_spec mn k nw (by simp only [Slice.length]; omega))
      intro mn1 hmn1
      apply WP.spec_bind (Usize.add_spec (x := k) (y := 1#usize) (by simp; omega))
      intro k3 hk3
      simp only [WP.spec_ok]
      have hk3v : k3.val = k.val + 1 := by simpa using hk3
      have hbmx : k.val < mx.length := by simp only [Slice.length]; omega
      have hbmn : k.val < mn.length := by simp only [Slice.length]; omega
      have hv! : v = reduced.val[k.val]! := by
        rw [hv]; exact getElem_eq_getElem! reduced k.val (by omega)
      have hw! : w = reduced.val[minimum.val.length + k.val]! := by
        rw [hw, getElem_eq_getElem! reduced k2.val (by omega),
          show k2.val = minimum.val.length + k.val by omega]
      refine ⟨⟨by rw [hmn1]; simpa using hmn, by rw [hmx1]; simpa using hmx, by omega, ?_⟩,
        by omega⟩
      intro j hj
      rw [hmn1, hmx1, set_getElem! mx k v _ hbmx, set_getElem! mn k nw _ hbmn]
      by_cases hjk : j = k.val
      · subst hjk
        simp only [↓reduceIte, hnw, u64_not_val, hv!, hw!, and_self]
      · simp only [hjk, ↓reduceIte]
        exact hpre j (by omega)
    · have hkv : ¬ k.val < len.val := hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      refine ⟨hmn, hmx, ?_⟩
      intro j hj
      simp only [Slice.length] at hj ⊢
      rw [hmn]
      exact hpre j (by omega)
  · exact ⟨rfl, rfl, by simp, fun j hj => by simp at hj⟩

/-- On exact lengths, `split_min_max` returns `Ok`, copies the first half of
`reduced` into `maximum` and the complemented second half into `minimum`. -/
theorem split_min_max_spec (reduced minimum maximum : Slice Std.U64)
    (hmax : maximum.length = minimum.length) (hreduced : reduced.length = 2 * minimum.length) :
    ∃ minimum' maximum' : Slice Std.U64,
      split_min_max reduced minimum maximum =
        ok (core.result.Result.Ok (), minimum', maximum') ∧
      minimum'.length = minimum.length ∧ maximum'.length = maximum.length ∧
      SplitMinMax reduced minimum' maximum' := by
  have hbound := reduced.property
  simp only [Slice.length] at hmax hreduced hbound
  obtain ⟨half, hhalf, hhalfv⟩ := half_max
  have heq : (Slice.len maximum != Slice.len minimum) = false := by
    simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val, Slice.length]
    omega
  have hle : ¬ Slice.len minimum > half := by
    change ¬ half.val < (Slice.len minimum).val
    simp only [Slice.len_val, Slice.length]; omega
  obtain ⟨m, hm, hmv⟩ := double_len (Slice.len minimum) (by
    simp only [Slice.len_val, Slice.length]; omega)
  have hne : (Slice.len reduced != m) = false := by
    simp only [Slice.len_val, Slice.length] at hmv
    simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val, Slice.length]
    omega
  have hspec : split_min_max reduced minimum maximum ⦃ r =>
      ∃ minimum' maximum', r = (core.result.Result.Ok (), minimum', maximum') ∧
        minimum'.length = minimum.length ∧ maximum'.length = maximum.length ∧
        SplitMinMax reduced minimum' maximum' ⦄ := by
    unfold split_min_max
    simp only [heq, hhalf, hle, hm, hne, bind_ok, ↓reduceIte, Bool.false_eq_true]
    apply WP.spec_bind (split_min_max_loop_spec reduced minimum maximum (Slice.len minimum)
      (by simp) hmax hreduced)
    rintro ⟨mn, mx⟩ ⟨hmn, hmx, hp⟩
    exact (WP.spec_ok _).2 ⟨mn, mx, rfl, hmn, hmx, hp⟩
  obtain ⟨_, hres, minimum', maximum', rfl, hmn, hmx, hp⟩ := wp_spec_to_exists hspec
  exact ⟨minimum', maximum', hres, hmn, hmx, hp⟩

/-- On any other lengths, `split_min_max` returns `LengthMismatch` and leaves
`minimum` and `maximum` unchanged. -/
theorem split_min_max_err (reduced minimum maximum : Slice Std.U64)
    (hlen : ¬ (maximum.length = minimum.length ∧ reduced.length = 2 * minimum.length)) :
    split_min_max reduced minimum maximum =
      ok (core.result.Result.Err PreflightKernelError.LengthMismatch, minimum, maximum) := by
  simp only [Slice.length] at hlen
  unfold split_min_max
  by_cases hmm : maximum.val.length = minimum.val.length
  · have heq : (Slice.len maximum != Slice.len minimum) = false := by
      simp only [bne_eq_false_iff_eq, UScalar.eq_equiv, Slice.len_val, Slice.length]
      exact hmm
    obtain ⟨half, hhalf, hhalfv⟩ := half_max
    simp only [heq, hhalf, bind_ok, Bool.false_eq_true, ↓reduceIte]
    by_cases hgt : Slice.len minimum > half
    · simp only [hgt, ↓reduceIte]
    · have hgtv : ¬ half.val < minimum.val.length := by
        have : ¬ half.val < (Slice.len minimum).val := hgt
        rwa [Slice.len_val] at this
      obtain ⟨m, hm, hmv⟩ := double_len (Slice.len minimum) (by
        simp only [Slice.len_val, Slice.length]; omega)
      have hne : (Slice.len reduced != m) = true := by
        simp only [Slice.len_val, Slice.length] at hmv
        simp only [bne_iff_ne, ne_eq, UScalar.eq_equiv, Slice.len_val, Slice.length]
        omega
      simp only [hgt, hm, hne, bind_ok, ↓reduceIte]
  · have hne : (Slice.len maximum != Slice.len minimum) = true := by
      simp only [bne_iff_ne, ne_eq, UScalar.eq_equiv, Slice.len_val, Slice.length]
      exact hmm
    simp only [hne, ↓reduceIte]

/-! ## End to end: `agree_header` -/

private lemma slice_eq_iff (a b : Slice Std.U64) (n : ℕ) (ha : a.length = n) (hb : b.length = n) :
    a = b ↔ ∀ i < n, (a.val[i]!).val = (b.val[i]!).val := by
  constructor
  · rintro rfl i _
    rfl
  · intro h
    rw [Slice.eq_iff]
    simp only [Slice.length] at ha hb
    apply List.ext_getElem (by omega)
    intro i h1 h2
    rw [getElem_eq_getElem! a i h1, getElem_eq_getElem! b i h2]
    exact UScalar.eq_of_val_eq (h i (by omega))

/-- `agree_header`'s word path from end to end. Every rank runs `expand_for_max`
on its `k`-word header, the MAX all-reduce combines the paired buffers word by
word (any `reduced` with those values), and `split_min_max` splits the result.
The two outputs are equal exactly when every rank supplied the same header, which
is `Spec.Collectives.CollectiveAgree`. `agree_header` runs this with
`k = HEADER_WORDS = 5`. -/
theorem agree_header_end_to_end {ι : Type} (R : Finset ι) (H : R.Nonempty) (k : ℕ)
    (header paired : ι → Slice Std.U64) (hheader : ∀ r, (header r).length = k)
    (hpaired : ∀ r, (paired r).length = 2 * k)
    (minimum maximum : Slice Std.U64) (hmin : minimum.length = k) (hmax : maximum.length = k) :
    ∃ paired' : ι → Slice Std.U64,
      (∀ r, expand_for_max (header r) (paired r) = ok (core.result.Result.Ok (), paired' r)) ∧
      ∀ reduced : Slice Std.U64, reduced.length = 2 * k →
        (∀ j < 2 * k, (reduced.val[j]!).val = R.sup' H fun r => ((paired' r).val[j]!).val) →
        ∃ minimum' maximum' : Slice Std.U64,
          split_min_max reduced minimum maximum =
            ok (core.result.Result.Ok (), minimum', maximum') ∧
          (minimum' = maximum' ↔ ∀ r ∈ R, ∀ s ∈ R, header r = header s) ∧
          PencilSpec.Spec.Collectives.CollectiveAgree R header (decide (minimum' = maximum')) := by
  choose paired' hok _ hexp using fun r =>
    expand_for_max_spec (header r) (paired r) (by rw [hpaired r, hheader r])
  refine ⟨paired', hok, fun reduced hred hsup => ?_⟩
  obtain ⟨minimum', maximum', hsplit, hmn, hmx, hsm⟩ :=
    split_min_max_spec reduced minimum maximum (by rw [hmax, hmin]) (by rw [hred, hmin])
  have hword : ∀ r ∈ R, ∀ i : Fin k, ((header r).val[i.val]!).val < 2 ^ 64 :=
    fun r _ i => ((header r).val[i.val]!).hBounds
  have hmaxv : ∀ i : Fin k, (maximum'.val[i.val]!).val =
      R.sup' H fun r => ((header r).val[i.val]!).val := by
    intro i
    rw [(hsm i.val (by rw [hmn, hmin]; exact i.isLt)).1, hsup i.val (by omega)]
    congr 1
    funext r
    rw [(hexp r i.val (by rw [hheader r]; exact i.isLt)).1]
  have hminv : ∀ i : Fin k, (minimum'.val[i.val]!).val =
      complement 64 (R.sup' H fun r => complement 64 ((header r).val[i.val]!).val) := by
    intro i
    rw [(hsm i.val (by rw [hmn, hmin]; exact i.isLt)).2, hmn, hmin, hsup (k + i.val) (by omega)]
    congr 2
    funext r
    have h := (hexp r i.val (by rw [hheader r]; exact i.isLt)).2
    rw [hheader r] at h
    exact h
  have hiff : minimum' = maximum' ↔ ∀ r ∈ R, ∀ s ∈ R, header r = header s := by
    rw [slice_eq_iff minimum' maximum' k (by rw [hmn, hmin]) (by rw [hmx, hmax])]
    have hcmp : (∀ i < k, (minimum'.val[i]!).val = (maximum'.val[i]!).val) ↔
        ∀ i : Fin k, complement 64 (R.sup' H fun r => complement 64 ((header r).val[i.val]!).val)
          = R.sup' H fun r => ((header r).val[i.val]!).val :=
      ⟨fun h i => by rw [← hminv i, ← hmaxv i]; exact h i.val i.isLt,
        fun h i hi => by rw [hminv ⟨i, hi⟩, hmaxv ⟨i, hi⟩]; exact h ⟨i, hi⟩⟩
    rw [hcmp, agreeHeader_complement_iff 64 H k (fun r i => ((header r).val[i.val]!).val) hword]
    refine forall_congr' fun r => forall_congr' fun _ => forall_congr' fun s =>
      forall_congr' fun _ => ⟨fun h => ?_, fun h => by rw [h]⟩
    exact (slice_eq_iff (header r) (header s) k (hheader r) (hheader s)).2
      fun i hi => congrFun h ⟨i, hi⟩
  refine ⟨minimum', maximum', hsplit, hiff, ?_⟩
  rw [PencilSpec.Spec.Collectives.CollectiveAgree, decide_eq_true_eq]
  exact hiff

end PencilSpec.Impl.PreflightKernelRefinement
