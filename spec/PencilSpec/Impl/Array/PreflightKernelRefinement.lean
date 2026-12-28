import Aeneas
import PencilSpec.Algorithm.Array.Preflight
import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Spec.Array.Collectives
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon

/-!
# End-to-end Rust-to-Algorithm-to-Spec refinement for `preflight_kernel.rs`

Connects the Aeneas-extracted `expand_for_max`, `split_min_max` and `paired_max_agrees`
in `PencilSpec.Impl.PreflightKernel` to `PencilSpec.Algorithm.Array.Preflight`,
`PencilSpec.Algorithm.Array.LayoutPreflight`, `PencilSpec.Algorithm.Array.TransposePreflight`
and `PencilSpec.Spec.Array.Collectives.CollectiveAgree`.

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
- `paired_max_agrees_spec`: the inline comparison that `reduce_max_with_prefix`
  uses: on a paired buffer of `2 * pairs` words it returns `true` iff each
  `max` word is the complement of its paired `!min` word; other lengths are
  `LengthMismatch`.
- `pairedMaxAgrees` with `pairedMaxAgrees_sup_iff`: per-rank agreement of a
  reduced paired buffer, and the bridge to the all-rank `sup'` equality.
- `headersEqual_final`, `wordEqual_final` and `fusedBits_final`: the
  `paired_max_agrees` bridges to `headersEqual` and
  `wordEqual` / `fusedBits` for given reduced buffers.
- `agree_header_end_to_end`: the `expand_for_max` -> MAX -> `split_min_max`
  word path (the path of `collectives.rs`'s `split_min_max` callers), with
  `minimum' = maximum'` iff all ranks supplied the same header
  (`agreeHeader_complement_iff`, `CollectiveAgree`). `agree_header` itself now
  uses the inline `paired_max_agrees` path.

The MPI all-reduce itself is not extracted. Each theorem takes its result as any
slice whose words are the rank-wise maxima.
-/

namespace PencilSpec.Impl.Array.PreflightKernelRefinement

open Aeneas Aeneas.Std Result ControlFlow
open Finset
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon

/-- Rust's `!x` on a `u64` is the arithmetic `complement 64` of `Algorithm.Array.Preflight`. -/
theorem u64_not_val (x : Std.U64) : (~~~x).val = complement 64 x.val := by
  have h := toNat_add_toNat_not_64 x.bv
  have : x.val < 2 ^ 64 := x.hBounds
  have : x.val = x.bv.toNat := rfl
  have : (~~~x).val = (~~~x.bv).toNat := rfl
  unfold complement; omega

private lemma set_getElem! (s : Slice Std.U64) (i : Std.Usize) (x : Std.U64) (j : ℕ)
    (h : i.val < s.length) :
    (s.set i x).val[j]! = if j = i.val then x else s.val[j]! := by
  rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ h]; split <;> simp_all [eq_comm]

private lemma half_max :
    ∃ half : Std.Usize, core.num.Usize.MAX / 2#usize = ok half ∧ half.val = Usize.max / 2 := by
  obtain ⟨half, hok, hval⟩ := wp_spec_to_exists (Usize.div_spec core.num.Usize.MAX (y := 2#usize) (by decide))
  exact ⟨half, hok, by simpa [core.num.Usize.MAX] using hval⟩

private lemma double_len (len : Std.Usize) (h : len.val ≤ Usize.max / 2) :
    ∃ m : Std.Usize, len * 2#usize = ok m ∧ m.val = 2 * len.val := by
  obtain ⟨m, hok, hval⟩ := wp_spec_to_exists (Usize.mul_spec (x := len) (y := 2#usize) (by simp; omega))
  exact ⟨m, hok, by simp at hval; omega⟩

private lemma check_double_ok {v p : Slice Std.U64} (hp : p.length = 2 * v.length) :
    ∃ half m : Std.Usize, core.num.Usize.MAX / 2#usize = ok half ∧ ¬ Slice.len v > half ∧
      Slice.len v * 2#usize = ok m ∧ (Slice.len p != m) = false := by
  have hb := p.property; obtain ⟨half, hhalf, hhv⟩ := half_max
  have hle : (Slice.len v).val ≤ Usize.max / 2 := by simp only [Slice.len_val, Slice.length] at hp hb ⊢; omega
  obtain ⟨m, hm, hmv⟩ := double_len (Slice.len v) hle
  refine ⟨half, m, hhalf, by change ¬ half.val < _; omega, hm, usize_bne_false ?_⟩
  simp only [Slice.len_val, Slice.length] at hp hmv ⊢; omega

private lemma check_double_err {α : Type} {v p : Slice Std.U64} {k : Result α} {r : α}
    (hp : p.length ≠ 2 * v.length) :
    (do
      let half ← core.num.Usize.MAX / 2#usize
      if Slice.len v > half then ok r
      else do let m ← Slice.len v * 2#usize; if Slice.len p != m then ok r else k) = ok r := by
  obtain ⟨half, hhalf, hhv⟩ := half_max; simp only [hhalf, bind_ok]
  by_cases hgt : Slice.len v > half
  · simp only [hgt, ↓reduceIte]
  · have hle : (Slice.len v).val ≤ Usize.max / 2 := by change ¬ half.val < _ at hgt; omega
    obtain ⟨m, hm, hmv⟩ := double_len (Slice.len v) hle
    have hne : (Slice.len p != m) = true := usize_bne_true (by
      simp only [Slice.len_val, Slice.length] at hp hmv ⊢; omega)
    simp only [hgt, hm, hne, bind_ok, ↓reduceIte]

/-- What `expand_for_max` leaves in a buffer of `2 * values.length` words. -/
def Expanded (values paired : Slice Std.U64) : Prop :=
  ∀ i < values.length, paired.val[i]! = values.val[i]! ∧
    (paired.val[values.length + i]!).val = complement 64 (values.val[i]!).val

private lemma expand_for_max_loop_spec (values paired : Slice Std.U64) (len : Std.Usize)
    (hlen : len.val = values.length) (hpaired : paired.length = 2 * values.length) :
    expand_for_max_loop values paired len 0#usize ⦃ p =>
      p.length = paired.length ∧ Expanded values p ⦄ := by
  wp_loop expand_for_max_loop measure (fun st => len.val - st.2.val)
    inv (fun st => st.1.length = paired.length ∧ st.2.val ≤ len.val ∧
      ∀ j < st.2.val, st.1.val[j]! = values.val[j]! ∧
        (st.1.val[values.length + j]!).val = complement 64 (values.val[j]!).val)
  · rintro ⟨p, k⟩ ⟨hp, hk, hpre⟩
    dsimp only at hp hk hpre
    have hmax := paired.property
    simp only [Slice.length] at hlen hpaired hp hpre ⊢
    unfold expand_for_max_loop.body
    wp_if_ult hlt hkv | hge
    · wp_idx values k as v hv
      wp_upd p k v as p1 hp1
      wp_bind (Usize.add_spec (x := len) (y := k) (by omega)) => k2 hk2
      wp_bind (UScalar.not_spec v) => nv hnv
      have hp1len : p1.val.length = paired.val.length := by rw [hp1]; simpa using hp
      wp_upd p1 k2 nv as p2 hp2
      wp_add_one k as k3 hk3v
      wp_ok
      have hb1 : k.val < p.length := by simp only [Slice.length]; omega
      have hb2 : k2.val < p1.length := by simp only [Slice.length]; omega
      have hv! : v = values.val[k.val]! := by rw [hv]; exact getElem_eq_getElem! values.val k.val (by omega)
      refine ⟨⟨by rw [hp2]; simpa using hp1len, by omega, fun j hj => ?_⟩, by omega⟩
      rw [hp2, set_getElem! p1 k2 nv _ hb2, set_getElem! p1 k2 nv _ hb2, hp1,
        set_getElem! p k v _ hb1, set_getElem! p k v _ hb1]
      by_cases hjk : j = k.val
      · subst hjk
        simp only [show k.val ≠ k2.val by omega, show values.val.length + k.val = k2.val by omega,
          ↓reduceIte, hnv, u64_not_val, hv!, and_self]
      · simp only [show j ≠ k2.val by omega, show values.val.length + j ≠ k2.val by omega,
          show values.val.length + j ≠ k.val by omega, hjk, ↓reduceIte]
        exact hpre j (by omega)
    · wp_ok ⟨hp, fun j hj => hpre j (by simp only [Slice.length] at hj; omega)⟩
  · exact ⟨rfl, by simp, fun j hj => by simp at hj⟩

/-- On exact lengths, `expand_for_max` returns `Ok` and writes `[values, !values]`. -/
theorem expand_for_max_spec (values paired : Slice Std.U64)
    (hlen : paired.length = 2 * values.length) :
    ∃ paired' : Slice Std.U64,
      expand_for_max values paired = ok (core.result.Result.Ok (), paired') ∧
      paired'.length = paired.length ∧ Expanded values paired' := by
  obtain ⟨half, m, hhalf, hle, hm, hne⟩ := check_double_ok hlen
  have hspec : expand_for_max values paired ⦃ r =>
      ∃ paired', r = (core.result.Result.Ok (), paired') ∧
        paired'.length = paired.length ∧ Expanded values paired' ⦄ := by
    unfold expand_for_max
    simp only [hhalf, hle, hm, hne, bind_ok, ↓reduceIte, Bool.false_eq_true]
    wp_bind (expand_for_max_loop_spec values paired (Slice.len values) (by simp) hlen) as p ⟨hplen, hp⟩
    wp_ok ⟨p, rfl, hplen, hp⟩
  obtain ⟨_, hres, paired', rfl, hl, hp⟩ := wp_spec_to_exists hspec
  exact ⟨paired', hres, hl, hp⟩

/-- On any other length, `expand_for_max` returns `LengthMismatch` and leaves
`paired` unchanged. -/
theorem expand_for_max_err (values paired : Slice Std.U64)
    (hlen : paired.length ≠ 2 * values.length) :
    expand_for_max values paired =
      ok (core.result.Result.Err PreflightKernelError.LengthMismatch, paired) := by
  unfold expand_for_max; exact check_double_err hlen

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
  wp_loop split_min_max_loop measure (fun st => len.val - st.2.2.val)
    inv (fun st => st.1.length = minimum.length ∧ st.2.1.length = maximum.length ∧
      st.2.2.val ≤ len.val ∧
      ∀ j < st.2.2.val, st.2.1.val[j]! = reduced.val[j]! ∧
        (st.1.val[j]!).val = complement 64 (reduced.val[minimum.length + j]!).val)
  · rintro ⟨mn, mx, k⟩ ⟨hmn, hmx, hk, hpre⟩
    dsimp only at hmn hmx hk hpre
    have hbound := reduced.property
    simp only [Slice.length] at hlen hmax hreduced hmn hmx hpre ⊢
    unfold split_min_max_loop.body
    wp_if_ult hlt hkv | hge
    · wp_idx reduced k as v hv
      wp_upd mx k v as mx1 hmx1
      wp_bind (Usize.add_spec (x := len) (y := k) (by omega)) => k2 hk2
      wp_idx reduced k2 as w hw
      wp_bind (UScalar.not_spec w) => nw hnw
      wp_upd mn k nw as mn1 hmn1
      wp_add_one k as k3 hk3v
      wp_ok
      have hbmx : k.val < mx.length := by simp only [Slice.length]; omega
      have hbmn : k.val < mn.length := by simp only [Slice.length]; omega
      have hv! : v = reduced.val[k.val]! := by rw [hv]; exact getElem_eq_getElem! reduced.val k.val (by omega)
      have hw! : w = reduced.val[minimum.val.length + k.val]! := by
        rw [hw, getElem_eq_getElem! reduced.val k2.val (by omega),
          show k2.val = minimum.val.length + k.val by omega]
      refine ⟨⟨by rw [hmn1]; simpa using hmn, by rw [hmx1]; simpa using hmx, by omega, fun j hj => ?_⟩,
        by omega⟩
      rw [hmn1, hmx1, set_getElem! mx k v _ hbmx, set_getElem! mn k nw _ hbmn]
      by_cases hjk : j = k.val
      · subst hjk; simp only [↓reduceIte, hnw, u64_not_val, hv!, hw!, and_self]
      · simp only [hjk, ↓reduceIte]; exact hpre j (by omega)
    · wp_ok ⟨hmn, hmx, fun j hj => by simp only [Slice.length] at hj ⊢; rw [hmn]; exact hpre j (by omega)⟩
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
  have heq := slice_len_eq_false hmax
  obtain ⟨half, m, hhalf, hle, hm, hne⟩ := check_double_ok hreduced
  have hspec : split_min_max reduced minimum maximum ⦃ r =>
      ∃ minimum' maximum', r = (core.result.Result.Ok (), minimum', maximum') ∧
        minimum'.length = minimum.length ∧ maximum'.length = maximum.length ∧
        SplitMinMax reduced minimum' maximum' ⦄ := by
    unfold split_min_max
    simp only [heq, hhalf, hle, hm, hne, bind_ok, ↓reduceIte, Bool.false_eq_true]
    wp_bind (split_min_max_loop_spec reduced minimum maximum (Slice.len minimum)
      (by simp) hmax hreduced) as ⟨mn, mx⟩ ⟨hmn, hmx, hp⟩
    wp_ok ⟨mn, mx, rfl, hmn, hmx, hp⟩
  obtain ⟨_, hres, minimum', maximum', rfl, hmn, hmx, hp⟩ := wp_spec_to_exists hspec
  exact ⟨minimum', maximum', hres, hmn, hmx, hp⟩

/-- On any other lengths, `split_min_max` returns `LengthMismatch` and leaves
`minimum` and `maximum` unchanged. -/
theorem split_min_max_err (reduced minimum maximum : Slice Std.U64)
    (hlen : ¬ (maximum.length = minimum.length ∧ reduced.length = 2 * minimum.length)) :
    split_min_max reduced minimum maximum =
      ok (core.result.Result.Err PreflightKernelError.LengthMismatch, minimum, maximum) := by
  unfold split_min_max
  by_cases hmm : maximum.length = minimum.length
  · simp only [slice_len_eq_false hmm, Bool.false_eq_true, ↓reduceIte]
    exact check_double_err (v := minimum) (p := reduced) fun h => hlen ⟨hmm, h⟩
  · simp only [slice_len_ne_true hmm, ↓reduceIte]

/-! ## End to end: `agree_header` -/

private lemma slice_eq_iff (a b : Slice Std.U64) (n : ℕ) (ha : a.length = n) (hb : b.length = n) :
    a = b ↔ ∀ i < n, (a.val[i]!).val = (b.val[i]!).val := by
  refine ⟨by rintro rfl _ _; rfl, fun h => (Slice.eq_iff a b).2
    (List.ext_getElem (by simp only [Slice.length] at *; omega) fun i h1 h2 => ?_)⟩
  rw [getElem_eq_getElem! a.val i h1, getElem_eq_getElem! b.val i h2]
  exact UScalar.eq_of_val_eq (h i (by simp only [Slice.length] at ha; omega))

/-- `agree_header`'s word path from end to end. Every rank runs `expand_for_max`
on its `k`-word header, the MAX all-reduce combines the paired buffers word by
word (any `reduced` with those values), and `split_min_max` splits the result.
The two outputs are equal exactly when every rank supplied the same header, which
is `Spec.Array.Collectives.CollectiveAgree`. `agree_header` runs this with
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
          PencilSpec.Spec.Array.Collectives.CollectiveAgree R header (decide (minimum' = maximum')) := by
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
    rw [slice_eq_iff minimum' maximum' k (by rw [hmn, hmin]) (by rw [hmx, hmax]),
      show (∀ i < k, (minimum'.val[i]!).val = (maximum'.val[i]!).val) ↔
        ∀ i : Fin k, complement 64 (R.sup' H fun r => complement 64 ((header r).val[i.val]!).val)
          = R.sup' H fun r => ((header r).val[i.val]!).val from
        ⟨fun h i => by rw [← hminv i, ← hmaxv i]; exact h i.val i.isLt,
          fun h i hi => by rw [hminv ⟨i, hi⟩, hmaxv ⟨i, hi⟩]; exact h ⟨i, hi⟩⟩,
      agreeHeader_complement_iff 64 H k (fun r i => ((header r).val[i.val]!).val) hword]
    simp [funext_iff, Fin.forall_iff, slice_eq_iff _ _ k (hheader _) (hheader _)]
  exact ⟨minimum', maximum', hsplit, hiff, by simpa [PencilSpec.Spec.Array.Collectives.CollectiveAgree] using hiff⟩


/-! ## Inline paired-max agreement: `paired_max_agrees` -/

/-- A reduced paired buffer agrees when each of its first `pairs` words equals the complement
of the paired word at `pairs + i`. -/
def pairedMaxAgrees (reduced : List ℕ) (pairs : ℕ) : Prop :=
  ∀ i < pairs, reduced[i]! = complement 64 reduced[pairs + i]!

instance (reduced : List ℕ) (pairs : ℕ) : Decidable (pairedMaxAgrees reduced pairs) := by
  unfold pairedMaxAgrees; infer_instance

private lemma getElem!_map_val (s : Slice Std.U64) (i : ℕ) :
    (s.val.map (·.val))[i]! = (s.val[i]!).val := by
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_map]
  cases h : s.val[i]? with
  | none => rfl
  | some x => rfl

private lemma paired_max_agrees_loop_spec (reduced : Slice Std.U64) (pairs : Std.Usize)
    (hlen : reduced.length = 2 * pairs.val) (hpairs : pairs.val ≤ Usize.max / 2) :
    paired_max_agrees_loop reduced pairs 0#usize ⦃ b =>
      b = decide (pairedMaxAgrees (reduced.val.map (·.val)) pairs.val) ⦄ := by
  wp_usize_loop paired_max_agrees_loop body paired_max_agrees_loop.body
    measure (fun i : Std.Usize => pairs.val - i.val)
    inv (fun i : Std.Usize => i.val ≤ pairs.val ∧
      ∀ j < i.val, (reduced.val.map (·.val))[j]! =
        complement 64 (reduced.val.map (·.val))[pairs.val + j]!)
    as i ⟨hi, hpre⟩ if hlt | hge
  · have hb1 : i.val < reduced.length := by simp only [Slice.length] at hlen ⊢; omega
    wp_idx reduced i as v hv
    wp_bind (Usize.add_spec (x := pairs) (y := i) (by omega)) => i2 hi2
    have hidx : i2.val = pairs.val + i.val := by omega
    have hb2 : i2.val < reduced.length := by simp only [Slice.length] at hlen ⊢; omega
    wp_idx reduced i2 as w hw
    wp_bind (UScalar.not_spec w) => nw hnw
    have hv! : v = reduced.val[i.val]! := by
      rw [hv]; exact getElem_eq_getElem! reduced.val i.val (by omega)
    have hw! : w = reduced.val[pairs.val + i.val]! := by
      rw [hw, getElem_eq_getElem! reduced.val i2.val (by omega), hidx]
    have hnwv : nw.val = complement 64 w.val := by rw [hnw, u64_not_val]
    by_cases heq : v.val = complement 64 w.val
    · have hbeq : (v != nw) = false := u64_bne_false (by rw [heq, hnwv])
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      wp_add_one i as i1 hi1
      wp_ok
      refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hi1 ▸ hj) with hj | rfl
      · exact hpre j hj
      · rw [getElem!_map_val, getElem!_map_val, ← hv!, ← hw!]
        exact heq
    · have hbne : (v != nw) = true := u64_bne_true (fun h => heq (h.trans hnwv))
      simp only [hbne, ↓reduceIte]
      wp_ok
      symm; rw [decide_eq_false_iff_not]
      intro hall
      have h := hall i.val hlt
      rw [getElem!_map_val, getElem!_map_val, ← hv!, ← hw!] at h
      exact heq h
  · wp_ok
    symm
    apply decide_eq_true
    intro j hj
    exact hpre j (by omega)
  · exact ⟨by simp, fun j hj => by simp at hj⟩

/-- `paired_max_agrees` on every input: a reduced buffer of `2 * pairs` words returns `Ok b`
with `b = decide (pairedMaxAgrees ...)`; any other length returns `LengthMismatch`. -/
theorem paired_max_agrees_spec (reduced : Slice Std.U64) (pairs : Std.Usize) :
    ∃ res, PencilSpec.Impl.PreflightKernel.paired_max_agrees reduced pairs = ok res ∧
      (res = .Err .LengthMismatch ↔ pairs.val > Usize.max / 2 ∨ reduced.length ≠ 2 * pairs.val) ∧
      (pairs.val ≤ Usize.max / 2 → reduced.length = 2 * pairs.val →
        res = .Ok (decide (pairedMaxAgrees (reduced.val.map (·.val)) pairs.val))) := by
  have hspec : PencilSpec.Impl.PreflightKernel.paired_max_agrees reduced pairs ⦃ res =>
      (res = .Err .LengthMismatch ↔
        pairs.val > Usize.max / 2 ∨ reduced.length ≠ 2 * pairs.val) ∧
      (pairs.val ≤ Usize.max / 2 → reduced.length = 2 * pairs.val →
        res = .Ok (decide (pairedMaxAgrees (reduced.val.map (·.val)) pairs.val))) ⦄ := by
    unfold PencilSpec.Impl.PreflightKernel.paired_max_agrees
    obtain ⟨half, hhalf, hhalv⟩ := half_max
    simp only [hhalf, bind_ok]
    by_cases hgt : pairs.val > Usize.max / 2
    · have hgt' : pairs > half := by change half.val < pairs.val; omega
      simp only [hgt', ↓reduceIte, WP.spec_ok]
      refine ⟨?_, fun hle => absurd hle (by omega)⟩
      simp [hgt]
    · have hle : pairs.val ≤ Usize.max / 2 := by omega
      have hge' : ¬ pairs > half := by change ¬ half.val < pairs.val; omega
      simp only [hge', ↓reduceIte]
      obtain ⟨m, hm, hmv⟩ := double_len pairs hle
      simp only [hm, bind_ok]
      by_cases hlen : reduced.length = 2 * pairs.val
      · have hne : (Slice.len reduced != m) = false := usize_bne_false (by
          simp only [Slice.len_val, Slice.length] at hlen hmv ⊢; omega)
        simp only [hne, Bool.false_eq_true, ↓reduceIte]
        wp_bind (paired_max_agrees_loop_spec reduced pairs hlen hle) => b hb
        simp only [hb, WP.spec_ok]
        refine ⟨?_, fun _ _ => ?_⟩
        · simp [hgt, hlen]
        · trivial
      · have hne : (Slice.len reduced != m) = true := usize_bne_true (by
          simp only [Slice.len_val, Slice.length] at hlen hmv ⊢; omega)
        simp only [hne, ↓reduceIte, WP.spec_ok]
        refine ⟨?_, fun _ hlen' => absurd hlen' hlen⟩
        simp [hgt, hlen]
  obtain ⟨res, hres, hP⟩ := wp_spec_to_exists hspec
  exact ⟨res, hres, hP⟩

/-- The all-rank bridge: if a reduced buffer holds the rank-wise maxima of the `k` values in
`values` and of their complements, then the per-rank paired agreement is the all-rank word
equality `sup' !values = !sup' values`. -/
theorem pairedMaxAgrees_sup_iff {ι : Type} (R : Finset ι) (H : R.Nonempty) (k : ℕ)
    (values : ι → ℕ → ℕ) (reduced : List ℕ)
    (hmax : ∀ i < k, reduced[i]! = R.sup' H fun r => values r i)
    (hmin : ∀ i < k, reduced[k + i]! = R.sup' H fun r => complement 64 (values r i)) :
    pairedMaxAgrees reduced k ↔
      ∀ i < k, complement 64 (R.sup' H fun r => complement 64 (values r i)) =
        R.sup' H fun r => values r i := by
  unfold pairedMaxAgrees
  constructor
  · intro h i hi
    have h1 := hmax i hi
    have h2 := hmin i hi
    have h3 := h i hi
    rw [h1, h2] at h3
    exact h3.symm
  · intro h i hi
    have h1 := hmax i hi
    have h2 := hmin i hi
    have h3 := h i hi
    rw [h1, h2]
    exact h3.symm

/-- The `paired_max_agrees` bridge to `headersEqual` for a given reduced
buffer of header pairs. -/
theorem pairedMaxAgrees_iff_headersEqual {k : ℕ} [NeZero k]
    (header : Fin k → Fin 5 → ℕ) (reduced : List ℕ)
    (hmax : ∀ i : Fin 5, reduced[i.val]! =
      univ.sup' univ_nonempty fun r => header r i)
    (hmin : ∀ i : Fin 5, reduced[5 + i.val]! =
      univ.sup' univ_nonempty fun r => complement 64 (header r i)) :
    pairedMaxAgrees reduced 5 ↔ headersEqual header := by
  unfold pairedMaxAgrees headersEqual
  constructor
  · intro hall i
    have h1 := hmax i
    have h2 := hmin i
    have h3 := hall i.val i.isLt
    rw [h1, h2] at h3
    exact h3.symm
  · intro hall i hi
    have h1 := hmax ⟨i, hi⟩
    have h2 := hmin ⟨i, hi⟩
    have h3 := hall ⟨i, hi⟩
    rw [h1, h2]
    exact h3.symm

/-- The `paired_max_agrees` bridge to `wordEqual` for a given reduced
pair of one descriptor word position. -/
theorem pairedMaxAgrees_iff_wordEqual {k : ℕ} [NeZero k]
    (payload : Fin k → List ℕ) (i : ℕ) (reduced : List ℕ)
    (hmax : reduced[0]! = univ.sup' univ_nonempty fun r => (payload r).getD i 0)
    (hmin : reduced[1]! = univ.sup' univ_nonempty fun r =>
      complement 64 ((payload r).getD i 0)) :
    pairedMaxAgrees reduced 1 ↔ wordEqual payload i := by
  unfold wordEqual
  have hiff := pairedMaxAgrees_sup_iff (univ : Finset (Fin k)) univ_nonempty 1
    (fun r _ => (payload r).getD i 0) reduced
    (fun j hj => by
      have hj0 : j = 0 := by omega
      rw [hj0]
      simpa using hmax)
    (fun j hj => by
      have hj0 : j = 0 := by omega
      rw [hj0]
      simpa using hmin)
  simpa using hiff

/-- Prefix chunks of 64 words before the final descriptor chunk (`DescriptorAgreement::begin`). -/
def descriptorChunks (n : ℕ) : ℕ := (n - 1) / 64

/-- The start of the final descriptor chunk (`DescriptorAgreement::begin`). -/
def descriptorFront (n : ℕ) : ℕ := descriptorChunks n * 64

/-- Words in the final descriptor chunk. -/
def descriptorTailLen (n : ℕ) : ℕ := n - descriptorFront n

private lemma chunk_decompose (q i : ℕ) (hi : i < q * 64) :
    i / 64 < q ∧ i % 64 < 64 ∧ i = i / 64 * 64 + i % 64 := by
  have hmod : i % 64 < 64 := Nat.mod_lt _ (by norm_num)
  have hdm : 64 * (i / 64) + i % 64 = i := Nat.div_add_mod i 64
  refine ⟨?_, hmod, by omega⟩
  by_contra hge
  have hge' : q ≤ i / 64 := Nat.le_of_not_lt hge
  have : q * 64 ≤ i / 64 * 64 := Nat.mul_le_mul_right 64 hge'
  omega

private lemma usize_half_ge_64 : 64 ≤ Usize.max / 2 := by
  have h2 : (2 ^ 32 - 1) / 2 ≤ Usize.max / 2 := Nat.div_le_div_right usize_max_ge
  norm_num at h2 ⊢
  omega

private lemma descriptorTailLen_le (n : ℕ) : descriptorTailLen n ≤ 64 := by
  unfold descriptorTailLen descriptorFront descriptorChunks
  have hmod := Nat.mod_lt (n - 1) (by norm_num : 0 < 64)
  have hdm := Nat.div_add_mod (n - 1) 64
  cases n with
  | zero => simp
  | succ m =>
    have hm : m + 1 - 1 = m := by omega
    rw [hm] at hdm hmod ⊢
    have hmul : 64 * (m / 64) = m / 64 * 64 := Nat.mul_comm _ _
    omega

/-- The `paired_max_agrees` bridge to `fusedBits`: with one reduced paired
buffer per descriptor chunk (prefix chunks of 64 words and the final tail), the kernel's per-chunk
agreement results decide `fusedBits` and the reduced failure bits. -/
theorem pairedMaxAgrees_iff_fusedBits {k b : ℕ} [NeZero k]
    (payload : Fin k → List ℕ) (bits : Fin k → Fin b → Bool) (r : Fin k)
    (_lengths : ∀ s, (payload s).length = (payload r).length)
    (chunkReduced : ℕ → List ℕ) (tailReduced : List ℕ)
    (hchunk : ∀ c < descriptorChunks (payload r).length,
      (chunkReduced c).length = 128 ∧
      ∀ i < 64,
        (chunkReduced c)[i]! =
          univ.sup' univ_nonempty (fun s => (payload s).getD (c * 64 + i) 0) ∧
        (chunkReduced c)[64 + i]! =
          univ.sup' univ_nonempty (fun s =>
            complement 64 ((payload s).getD (c * 64 + i) 0)))
    (htail : tailReduced.length = 2 * descriptorTailLen (payload r).length ∧
      ∀ i < descriptorTailLen (payload r).length,
        tailReduced[i]! =
          univ.sup' univ_nonempty (fun s =>
            (payload s).getD (descriptorFront (payload r).length + i) 0) ∧
        tailReduced[descriptorTailLen (payload r).length + i]! =
          univ.sup' univ_nonempty (fun s =>
            complement 64 ((payload s).getD (descriptorFront (payload r).length + i) 0))) :
    fusedBits payload bits r =
      if (∀ c < descriptorChunks (payload r).length, pairedMaxAgrees (chunkReduced c) 64) ∧
          pairedMaxAgrees tailReduced (descriptorTailLen (payload r).length)
      then some (fun (j : Fin b) => univ.sup' univ_nonempty fun s => indicator (bits s j))
      else none := by
  unfold fusedBits
  dsimp only
  have hprefix : (∀ i < descriptorFront (payload r).length,
      wordEqual payload i) ↔
      ∀ c < descriptorChunks (payload r).length, pairedMaxAgrees (chunkReduced c) 64 := by
    constructor
    · intro hall c hc
      have hred := hchunk c hc
      have hciff := pairedMaxAgrees_sup_iff (univ : Finset (Fin k)) univ_nonempty 64
        (fun s j => (payload s).getD (c * 64 + j) 0) (chunkReduced c)
        (fun j hj => (hred.2 j hj).1) (fun j hj => (hred.2 j hj).2)
      refine hciff.mpr fun j hj => ?_
      apply hall (c * 64 + j)
      have hc' : (c + 1) * 64 ≤ descriptorChunks (payload r).length * 64 :=
        Nat.mul_le_mul_right 64 (Nat.succ_le_of_lt hc)
      have hfront : descriptorFront (payload r).length =
          descriptorChunks (payload r).length * 64 := rfl
      rw [hfront]
      have : (c + 1) * 64 = c * 64 + 64 := by ring
      omega
    · intro hall i hi
      have hfront : descriptorFront (payload r).length =
          descriptorChunks (payload r).length * 64 := rfl
      obtain ⟨hc, hj, he⟩ := chunk_decompose (descriptorChunks (payload r).length) i
        (by rw [← hfront]; exact hi)
      have hred := hchunk (i / 64) hc
      have hciff := pairedMaxAgrees_sup_iff (univ : Finset (Fin k)) univ_nonempty 64
        (fun s j => (payload s).getD (i / 64 * 64 + j) 0) (chunkReduced (i / 64))
        (fun j hj => (hred.2 j hj).1) (fun j hj => (hred.2 j hj).2)
      rw [he]
      exact (hciff.mp (hall (i / 64) hc)) (i % 64) hj
  have htailiff : (∀ i < descriptorTailLen (payload r).length,
      wordEqual payload (descriptorFront (payload r).length + i)) ↔
      pairedMaxAgrees tailReduced (descriptorTailLen (payload r).length) := by
    have hciff := pairedMaxAgrees_sup_iff (univ : Finset (Fin k)) univ_nonempty
      (descriptorTailLen (payload r).length)
      (fun s j => (payload s).getD (descriptorFront (payload r).length + j) 0) tailReduced
      (fun j hj => (htail.2 j hj).1) (fun j hj => (htail.2 j hj).2)
    simpa [wordEqual] using hciff.symm
  have hlenTail : (payload r).length - ((payload r).length - 1) / 64 * 64 =
      descriptorTailLen (payload r).length := rfl
  have hfrontEq : ((payload r).length - 1) / 64 * 64 =
      descriptorFront (payload r).length := rfl
  rw [hlenTail, hfrontEq]
  by_cases hboth : (∀ i < descriptorFront (payload r).length,
      wordEqual payload i) ∧
      (∀ i < descriptorTailLen (payload r).length,
        wordEqual payload (descriptorFront (payload r).length + i))
  · have hboth' : ((∀ c < descriptorChunks (payload r).length,
        pairedMaxAgrees (chunkReduced c) 64) ∧
        pairedMaxAgrees tailReduced (descriptorTailLen (payload r).length)) := by
      rw [← hprefix, ← htailiff]; exact hboth
    rw [ite_eq_left hboth, ite_eq_left hboth']
  · have hboth' : ¬ ((∀ c < descriptorChunks (payload r).length,
        pairedMaxAgrees (chunkReduced c) 64) ∧
        pairedMaxAgrees tailReduced (descriptorTailLen (payload r).length)) := by
      rw [← hprefix, ← htailiff]; exact hboth
    rw [ite_eq_right hboth, ite_eq_right hboth']

/-- `paired_max_agrees` decides `headersEqual` on every header set and every
reduced paired header buffer. -/
theorem headersEqual_final {k : ℕ} [NeZero k] (header : Fin k → Fin 5 → ℕ)
    (reduced : Slice Std.U64)
    (hred : reduced.length = 10)
    (hmax : ∀ i : Fin 5, (reduced.val[i.val]!).val =
      univ.sup' univ_nonempty fun r => header r i)
    (hmin : ∀ i : Fin 5, (reduced.val[5 + i.val]!).val =
      univ.sup' univ_nonempty fun r => complement 64 (header r i)) :
    PencilSpec.Impl.PreflightKernel.paired_max_agrees reduced 5#usize =
      ok (.Ok (decide (headersEqual header))) := by
  obtain ⟨res, hres, -, hok⟩ := paired_max_agrees_spec reduced 5#usize
  have hle : (5#usize : Std.Usize).val ≤ Usize.max / 2 := by
    change 5 ≤ Usize.max / 2; have := usize_half_ge_64; omega
  have hlen : reduced.length = 2 * (5#usize : Std.Usize).val := by simpa using hred
  rw [hres, hok hle hlen]
  congr 2
  apply decide_eq_decide.mpr
  exact pairedMaxAgrees_iff_headersEqual header (reduced.val.map (·.val))
    (fun i => by rw [getElem!_map_val]; exact hmax i)
    (fun i => by rw [getElem!_map_val]; exact hmin i)

/-- `paired_max_agrees` decides `wordEqual` on every descriptor payload
and every reduced paired word buffer. -/
theorem wordEqual_final {k : ℕ} [NeZero k]
    (payload : Fin k → List ℕ) (i : ℕ) (reduced : Slice Std.U64)
    (hred : reduced.length = 2)
    (hmax : (reduced.val[0]!).val =
      univ.sup' univ_nonempty fun r => (payload r).getD i 0)
    (hmin : (reduced.val[1]!).val =
      univ.sup' univ_nonempty fun r => complement 64 ((payload r).getD i 0)) :
    PencilSpec.Impl.PreflightKernel.paired_max_agrees reduced 1#usize =
      ok (.Ok (decide (wordEqual payload i))) := by
  obtain ⟨res, hres, -, hok⟩ := paired_max_agrees_spec reduced 1#usize
  have hle : (1#usize : Std.Usize).val ≤ Usize.max / 2 := by
    change 1 ≤ Usize.max / 2; have := usize_half_ge_64; omega
  have hlen : reduced.length = 2 * (1#usize : Std.Usize).val := by simpa using hred
  rw [hres, hok hle hlen]
  congr 2
  apply decide_eq_decide.mpr
  exact pairedMaxAgrees_iff_wordEqual payload i (reduced.val.map (·.val))
    (by rw [getElem!_map_val]; exact hmax)
    (by rw [getElem!_map_val]; exact hmin)

/-- The `paired_max_agrees` per-chunk results decide `fusedBits` for given reduced paired
descriptor buffers: the bits are reported exactly when every chunk kernel call returns
`Ok true`. -/
theorem fusedBits_final {k b : ℕ} [NeZero k]
    (payload : Fin k → List ℕ) (bits : Fin k → Fin b → Bool) (r : Fin k)
    (lengths : ∀ s, (payload s).length = (payload r).length)
    (chunkReduced : ℕ → Slice Std.U64) (tailReduced : Slice Std.U64)
    (tailPairs : Std.Usize)
    (htailPairs : tailPairs.val = descriptorTailLen (payload r).length)
    (hchunkLen : ∀ c < descriptorChunks (payload r).length,
      (chunkReduced c).length = 128)
    (hchunkVal : ∀ c < descriptorChunks (payload r).length, ∀ i < 64,
      ((chunkReduced c).val[i]!).val =
          univ.sup' univ_nonempty (fun s => (payload s).getD (c * 64 + i) 0) ∧
      ((chunkReduced c).val[64 + i]!).val =
          univ.sup' univ_nonempty (fun s =>
            complement 64 ((payload s).getD (c * 64 + i) 0)))
    (htailLen : tailReduced.length = 2 * tailPairs.val)
    (htailVal : ∀ i < tailPairs.val,
      (tailReduced.val[i]!).val =
          univ.sup' univ_nonempty (fun s =>
            (payload s).getD (descriptorFront (payload r).length + i) 0) ∧
      (tailReduced.val[tailPairs.val + i]!).val =
          univ.sup' univ_nonempty (fun s =>
            complement 64 ((payload s).getD (descriptorFront (payload r).length + i) 0))) :
    fusedBits payload bits r =
      some (fun (j : Fin b) => univ.sup' univ_nonempty fun s => indicator (bits s j)) ↔
      (∀ c < descriptorChunks (payload r).length,
          PencilSpec.Impl.PreflightKernel.paired_max_agrees (chunkReduced c) 64#usize =
            ok (.Ok true)) ∧
        PencilSpec.Impl.PreflightKernel.paired_max_agrees tailReduced tailPairs =
          ok (.Ok true) := by
  have hbridge := pairedMaxAgrees_iff_fusedBits payload bits r lengths
    (fun c => (chunkReduced c).val.map (·.val)) (tailReduced.val.map (·.val))
    (fun c hc => ⟨by simp only [List.length_map]; exact hchunkLen c hc,
      fun i hi => by
        constructor
        · rw [getElem!_map_val]; exact (hchunkVal c hc i hi).1
        · rw [getElem!_map_val]; exact (hchunkVal c hc i hi).2⟩)
    ⟨by
      have h := htailLen
      simp only [List.length_map, Slice.length] at h ⊢
      omega,
     fun i hi => by
       have hi' : i < tailPairs.val := htailPairs ▸ hi
       constructor
       · rw [getElem!_map_val]; exact (htailVal i hi').1
       · rw [getElem!_map_val, ← htailPairs]; exact (htailVal i hi').2⟩
  have hkchunk : ∀ c < descriptorChunks (payload r).length,
      (PencilSpec.Impl.PreflightKernel.paired_max_agrees (chunkReduced c) 64#usize =
          ok (.Ok true)) ↔
        pairedMaxAgrees ((chunkReduced c).val.map (·.val)) 64 := by
    intro c hc
    obtain ⟨res, hres, -, hok⟩ := paired_max_agrees_spec (chunkReduced c) 64#usize
    have hle : (64#usize : Std.Usize).val ≤ Usize.max / 2 := by
      change 64 ≤ Usize.max / 2; exact usize_half_ge_64
    have hlen : (chunkReduced c).length = 2 * (64#usize : Std.Usize).val := by
      rw [show (64#usize : Std.Usize).val = 64 from rfl]
      simpa using hchunkLen c hc
    rw [hres, hok hle hlen]
    simp
  have hktail : (PencilSpec.Impl.PreflightKernel.paired_max_agrees tailReduced tailPairs =
      ok (.Ok true)) ↔
      pairedMaxAgrees (tailReduced.val.map (·.val)) (descriptorTailLen (payload r).length) := by
    have hle : tailPairs.val ≤ Usize.max / 2 := by
      rw [htailPairs]
      have hbound := descriptorTailLen_le (payload r).length
      have := usize_half_ge_64; omega
    obtain ⟨res, hres, -, hok⟩ := paired_max_agrees_spec tailReduced tailPairs
    rw [hres, hok hle htailLen]
    simp only [htailPairs]
    simp
  have hcond : ((∀ c < descriptorChunks (payload r).length,
        PencilSpec.Impl.PreflightKernel.paired_max_agrees (chunkReduced c) 64#usize =
          ok (.Ok true)) ∧
      PencilSpec.Impl.PreflightKernel.paired_max_agrees tailReduced tailPairs =
        ok (.Ok true)) ↔
      ((∀ c < descriptorChunks (payload r).length,
          pairedMaxAgrees ((chunkReduced c).val.map (·.val)) 64) ∧
        pairedMaxAgrees (tailReduced.val.map (·.val))
          (descriptorTailLen (payload r).length)) := by
    constructor
    · rintro ⟨h1, h2⟩
      exact ⟨fun c hc => (hkchunk c hc).mp (h1 c hc), hktail.mp h2⟩
    · rintro ⟨h1, h2⟩
      exact ⟨fun c hc => (hkchunk c hc).mpr (h1 c hc), hktail.mpr h2⟩
  rw [hbridge]
  by_cases h : ((∀ c < descriptorChunks (payload r).length,
      pairedMaxAgrees ((chunkReduced c).val.map (·.val)) 64) ∧
      pairedMaxAgrees (tailReduced.val.map (·.val)) (descriptorTailLen (payload r).length))
  · have hk := hcond.mpr h
    rw [ite_eq_left h]
    exact ⟨fun _ => hk, fun _ => rfl⟩
  · have hk : ¬ ((∀ c < descriptorChunks (payload r).length,
        PencilSpec.Impl.PreflightKernel.paired_max_agrees (chunkReduced c) 64#usize =
          ok (.Ok true)) ∧
      PencilSpec.Impl.PreflightKernel.paired_max_agrees tailReduced tailPairs =
        ok (.Ok true)) := fun x => h (hcond.mp x)
    rw [ite_eq_right h]
    constructor
    · intro h1; cases h1
    · intro h2; exact absurd h2 hk

end PencilSpec.Impl.Array.PreflightKernelRefinement
