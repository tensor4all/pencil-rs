import Aeneas
import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.Array.ManyStateRefinement
import PencilSpec.Impl.RefinementCommon

/-!
# Refinement of the `ManyPencilArray` registry kernels of `array_control_kernel.rs`

`validate_registry` writes one row per pencil into three tables: `sharedRow` (topology address and
global shape), `layoutRow` (decomposition and `logical_to_memory`, which is `perm.symm`) and the
local lengths. `registry_storage_len` checks them in `validateRegistryRust`'s order and
`check_storage_len` compares the storage length.

- `validateRegistryRust_final`: both kernels on every `RegistryInput` and both `usize` widths give
  `validateRegistryRust`'s result, with the exact error payloads the wrapper maps.
- `fromVecPreserving_final`: the same for `ManyPencilArray::from_vec_preserving`, which also
  returns the storage unchanged.
-/

namespace PencilSpec.Impl.Array.ManyRegistryRefinement

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.ManyStateRefinement (check_layout_index_eq)
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards

/-- Rows `a` and `b` of the width-`w` table `l` agree in every column from `c` on. -/
def AgreeFrom (l : List ℕ) (w a b c : ℕ) : Prop :=
  ∀ t, c ≤ t → t < w → l.getD (a * w + t) 0 = l.getD (b * w + t) 0

private lemma agreeFrom_step (l : List ℕ) (w a b c : ℕ) (hc : c < w) :
    AgreeFrom l w a b c ↔
      l.getD (a * w + c) 0 = l.getD (b * w + c) 0 ∧ AgreeFrom l w a b (c + 1) := by
  constructor
  · intro h; exact ⟨h c le_rfl hc, fun t ht htw => h t (by omega) htw⟩
  · rintro ⟨h0, h⟩ t ht htw
    rcases Nat.eq_or_lt_of_le ht with rfl | hlt
    · exact h0
    · exact h t hlt htw

private lemma agreeFrom_done (l : List ℕ) (w a b c : ℕ) (hc : w ≤ c) : AgreeFrom l w a b c :=
  fun _ ht htw => absurd htw (by omega)

private lemma row_fits {q rows w len : ℕ} (hq : q < rows) (hlen : rows * w = len) :
    q * w + w ≤ len := by
  rw [← hlen, ← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hq

/-! ## Loops -/

theorem rows_fit_eq (len rows width : Std.Usize) :
    rows_fit len rows width = ok (decide (rows.val * width.val = len.val)) := by
  unfold rows_fit
  apply eq_ok_of_spec
  wp_checked_mul hn | z hz
  · wp_ok
    have := usize_val_le_max len
    simp only [Bool.false_eq, decide_eq_false_iff_not]; omega
  · wp_ok
    simp [usize_eq_iff, hz]

private lemma rows_equal_loop_spec (words : Slice Std.Usize) (width first second : Std.Usize)
    (hf : first.val * width.val + width.val ≤ words.length)
    (hs : second.val * width.val + width.val ≤ words.length) (column : Std.Usize) :
    rows_equal_loop words width first second column ⦃ b =>
      (b = true ↔ AgreeFrom (vals words) width.val first.val second.val column.val) ⦄ := by
  have hmax := slice_len_le_max words
  wp_usize_loop rows_equal_loop body rows_equal_loop.body
    measure (fun c : Std.Usize => width.val - c.val)
    inv (fun c : Std.Usize =>
      (AgreeFrom (vals words) width.val first.val second.val c.val ↔
        AgreeFrom (vals words) width.val first.val second.val column.val))
    as c hc if hlt | hge
  · wp_bind (Usize.mul_spec (x := first) (y := width) (by omega)) => i hi
    wp_bind (Usize.add_spec (x := i) (y := c) (by omega)) => i1 hi1
    have hb1 : i1.val < words.length := by rw [hi1, hi]; omega
    wp_idx words i1 as x rfl
    wp_bind (Usize.mul_spec (x := second) (y := width) (by omega)) => i3 hi3
    wp_bind (Usize.add_spec (x := i3) (y := c) (by omega)) => i4 hi4
    have hb4 : i4.val < words.length := by rw [hi4, hi3]; omega
    wp_idx words i4 as y rfl
    have hx' : (vals words).getD (first.val * width.val + c.val) 0 = (words.val[i1.val]'hb1).val := by
      rw [← vals_getD words i1.val hb1, hi1, hi]
    have hy' : (vals words).getD (second.val * width.val + c.val) 0 =
        (words.val[i4.val]'hb4).val := by
      rw [← vals_getD words i4.val hb4, hi4, hi3]
    have step := agreeFrom_step (vals words) width.val first.val second.val c.val hlt
    by_cases hne : (words.val[i1.val]'hb1).val = (words.val[i4.val]'hb4).val
    · simp only [usize_bne_false hne, Bool.false_eq_true, ↓reduceIte]
      wp_add_one c as c1 hc1
      wp_ok
      refine ⟨?_, by omega⟩
      rw [← hc, hc1, step, hx', hy']
      simp [hne]
    · simp only [usize_bne_true hne, ↓reduceIte]
      wp_ok
      rw [← hc, step, hx', hy']
      simp [hne]
  · wp_ok
    rw [← hc]
    simp [agreeFrom_done _ _ _ _ _ hge]
  · exact Iff.rfl

private lemma rows_equal_spec (words : Slice Std.Usize) (width first second : Std.Usize)
    (hf : first.val * width.val + width.val ≤ words.length)
    (hs : second.val * width.val + width.val ≤ words.length) :
    rows_equal words width first second ⦃ b =>
      (b = true ↔ AgreeFrom (vals words) width.val first.val second.val 0) ⦄ :=
  rows_equal_loop_spec words width first second hf hs 0#usize

private lemma rows_match_first_loop_spec (words : Slice Std.Usize) (width rows : Std.Usize)
    (hlen : rows.val * width.val = words.length) (row : Std.Usize) :
    rows_match_first_loop words width rows row ⦃ b =>
      (b = true ↔ ∀ q, row.val ≤ q → q < rows.val → AgreeFrom (vals words) width.val q 0 0) ⦄ := by
  have hmax := usize_val_le_max rows
  wp_usize_loop rows_match_first_loop body rows_match_first_loop.body
    measure (fun c : Std.Usize => rows.val - c.val)
    inv (fun c : Std.Usize => row.val ≤ c.val ∧
      ∀ q, row.val ≤ q → q < c.val → AgreeFrom (vals words) width.val q 0 0)
    as c ⟨hrc, hpre⟩ if hlt | hge
  · wp_bind (rows_equal_spec words width c 0#usize (row_fits hlt hlen)
      (by simpa using row_fits (show 0 < rows.val by omega) hlen)) as b hb
    by_cases hag : AgreeFrom (vals words) width.val c.val 0 0
    · simp only [show b = true from hb.mpr (by simpa using hag), ↓reduceIte]
      wp_add_one c as c1 hc1
      wp_ok
      refine ⟨⟨by omega, fun q hq hqc => ?_⟩, by omega⟩
      rcases Nat.lt_or_ge q c.val with h | h
      · exact hpre q hq h
      · exact (show q = c.val by omega) ▸ hag
    · simp only [show b = false from Bool.eq_false_iff.mpr (fun h => hag (by simpa using hb.mp h)),
        Bool.false_eq_true, ↓reduceIte]
      wp_ok
      simp only [Bool.false_eq_true, false_iff, not_forall]
      exact ⟨c.val, hrc, hlt, hag⟩
  · wp_ok
    simp only [true_iff]
    exact fun q hq hqr => hpre q hq (by omega)
  · exact ⟨le_rfl, fun q hq hqc => absurd hqc (by omega)⟩

private lemma matches_earlier_row_loop_spec (words : Slice Std.Usize) (width rows row : Std.Usize)
    (hlen : rows.val * width.val = words.length) (hrow : row.val < rows.val)
    (earlier : Std.Usize) :
    matches_earlier_row_loop words width row earlier ⦃ b =>
      (b = true ↔ ∃ e, earlier.val ≤ e ∧ e < row.val ∧
        AgreeFrom (vals words) width.val e row.val 0) ⦄ := by
  have hmax := usize_val_le_max row
  wp_usize_loop matches_earlier_row_loop body matches_earlier_row_loop.body
    measure (fun c : Std.Usize => row.val - c.val)
    inv (fun c : Std.Usize => earlier.val ≤ c.val ∧
      ∀ e, earlier.val ≤ e → e < c.val → ¬ AgreeFrom (vals words) width.val e row.val 0)
    as c ⟨hec, hpre⟩ if hlt | hge
  · wp_bind (rows_equal_spec words width c row (row_fits (by omega) hlen)
      (row_fits hrow hlen)) as b hb
    by_cases hag : AgreeFrom (vals words) width.val c.val row.val 0
    · simp only [show b = true from hb.mpr hag, ↓reduceIte]
      wp_ok
      simp only [true_iff]
      exact ⟨c.val, hec, hlt, hag⟩
    · simp only [show b = false from Bool.eq_false_iff.mpr (fun h => hag (hb.mp h)),
        Bool.false_eq_true, ↓reduceIte]
      wp_add_one c as c1 hc1
      wp_ok
      refine ⟨⟨by omega, fun e he hec1 => ?_⟩, by omega⟩
      rcases Nat.lt_or_ge e c.val with h | h
      · exact hpre e he h
      · exact (show e = c.val by omega) ▸ hag
  · wp_ok
    simp only [Bool.false_eq_true, false_iff, not_exists, not_and]
    exact fun e he her => hpre e he (by omega)
  · exact ⟨le_rfl, fun e he hec => absurd hec (by omega)⟩

private lemma has_equal_rows_loop_spec (words : Slice Std.Usize) (width rows : Std.Usize)
    (hlen : rows.val * width.val = words.length) (row : Std.Usize) :
    has_equal_rows_loop words width rows row ⦃ b =>
      (b = true ↔ ∃ q, row.val ≤ q ∧ q < rows.val ∧ ∃ e < q,
        AgreeFrom (vals words) width.val e q 0) ⦄ := by
  have hmax := usize_val_le_max rows
  wp_usize_loop has_equal_rows_loop body has_equal_rows_loop.body
    measure (fun c : Std.Usize => rows.val - c.val)
    inv (fun c : Std.Usize => row.val ≤ c.val ∧
      ∀ q, row.val ≤ q → q < c.val → ∀ e < q, ¬ AgreeFrom (vals words) width.val e q 0)
    as c ⟨hrc, hpre⟩ if hlt | hge
  · unfold matches_earlier_row
    wp_bind (matches_earlier_row_loop_spec words width rows c hlen hlt 0#usize) as b hb
    by_cases hm : ∃ e, e < c.val ∧ AgreeFrom (vals words) width.val e c.val 0
    · simp only [show b = true from hb.mpr (by
        obtain ⟨e, he, hag⟩ := hm; exact ⟨e, Nat.zero_le _, he, hag⟩), ↓reduceIte]
      wp_ok
      simp only [true_iff]
      obtain ⟨e, he, hag⟩ := hm
      exact ⟨c.val, hrc, hlt, e, he, hag⟩
    · simp only [show b = false from Bool.eq_false_iff.mpr (fun h => hm (by
        obtain ⟨e, -, he, hag⟩ := hb.mp h; exact ⟨e, he, hag⟩)), Bool.false_eq_true, ↓reduceIte]
      wp_add_one c as c1 hc1
      wp_ok
      refine ⟨⟨by omega, fun q hq hqc1 e he hag => ?_⟩, by omega⟩
      rcases Nat.lt_or_ge q c.val with h | h
      · exact hpre q hq h e he hag
      · obtain rfl : q = c.val := by omega
        exact hm ⟨e, he, hag⟩
  · wp_ok
    simp only [Bool.false_eq_true, false_iff, not_exists, not_and]
    exact fun q hq hqr e he hag => hpre q hq (by omega) e he hag
  · exact ⟨le_rfl, fun q hq hqc => absurd hqc (by omega)⟩

private lemma max_value_loop_spec (values : Slice Std.Usize) (m i : Std.Usize) :
    max_value_loop values m i ⦃ r => r.val = ((vals values).drop i.val).foldl max m.val ⦄ := by
  wp_slice_loop' max_value_loop body max_value_loop.body
    measure (fun st : Std.Usize × Std.Usize => values.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize =>
      ((vals values).drop st.2.val).foldl max st.1.val =
        ((vals values).drop i.val).foldl max m.val)
    as ⟨q, j⟩ hq if hlt' | hge
  · wp_idx values j as x rfl
    rw [vals_drop values j.val hlt', List.foldl_cons] at hq
    have hnext : ∀ q1 : Std.Usize, q1.val = max q.val (values.val[j.val]).val →
        ∀ j1 : Std.Usize, j1.val = j.val + 1 →
          ((vals values).drop j1.val).foldl max q1.val =
            ((vals values).drop i.val).foldl max m.val := by
      intro q1 hq1 j1 hj1; rw [hj1, hq1, ← hq]
    by_cases hgt : values.val[j.val] > q
    · simp only [hgt, ↓reduceIte, bind_ok]
      wp_add_one_slice values j hlt' as j1 hj1
      wp_ok ⟨hnext _ (by have : q.val < (values.val[j.val]).val := hgt; omega) _ hj1, by omega⟩
    · simp only [hgt, ↓reduceIte, bind_ok]
      wp_add_one_slice values j hlt' as j1 hj1
      wp_ok ⟨hnext _ (by have : ¬ q.val < (values.val[j.val]).val := hgt; omega) _ hj1, by omega⟩
  · wp_ok
    rw [← hq, List.drop_of_length_le (by simpa using hge)]; rfl
  · rfl

private lemma foldl_max_le_iff (l : List ℕ) (a c : ℕ) :
    l.foldl max a ≤ c ↔ a ≤ c ∧ ∀ x ∈ l, x ≤ c := by
  induction l generalizing a with
  | nil => simp
  | cons x l ih => simp [List.foldl_cons, ih, max_le_iff, and_assoc]

private lemma foldl_max_ofFn {k : ℕ} (f : Fin k → ℕ) :
    (List.ofFn f).foldl max 0 = Finset.univ.sup f := by
  apply le_antisymm
  · rw [foldl_max_le_iff]
    refine ⟨Nat.zero_le _, fun x hx => ?_⟩
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx
    exact Finset.le_sup (f := f) (Finset.mem_univ i)
  · refine Finset.sup_le fun i _ => ((foldl_max_le_iff _ _ _).mp le_rfl).2 _ ?_
    exact List.mem_ofFn.mpr ⟨i, rfl⟩

/-! ## Tables of rows -/

private lemma length_flatten_ofFn {k w : ℕ} (rows : Fin k → List ℕ)
    (hw : ∀ i, (rows i).length = w) : ((List.ofFn rows).flatten).length = k * w := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.ofFn_succ, List.flatten_cons, List.length_append, hw 0,
      ih (fun i => rows i.succ) (fun i => hw _), Nat.succ_mul]; omega

private lemma getD_flatten_ofFn {k w : ℕ} (rows : Fin k → List ℕ) (hw : ∀ i, (rows i).length = w)
    (i : Fin k) (t : ℕ) (ht : t < w) :
    ((List.ofFn rows).flatten).getD (i.val * w + t) 0 = (rows i).getD t 0 := by
  induction k with
  | zero => exact i.elim0
  | succ k ih =>
    rw [List.ofFn_succ, List.flatten_cons]
    cases i using Fin.cases with
    | zero => rw [List.getD_append _ _ _ _ (by simp [hw 0, ht])]; simp
    | succ j =>
      rw [List.getD_append_right _ _ _ _ (by rw [hw 0, Fin.val_succ, Nat.succ_mul]; omega), hw 0,
        show (j.succ.val * w + t) - w = j.val * w + t by rw [Fin.val_succ, Nat.succ_mul]; omega]
      exact ih (fun i => rows i.succ) (fun i => hw _) j

private lemma agreeFrom_flatten_iff {k w : ℕ} (rows : Fin k → List ℕ)
    (hw : ∀ i, (rows i).length = w) (i j : Fin k) :
    AgreeFrom ((List.ofFn rows).flatten) w i.val j.val 0 ↔ rows i = rows j := by
  constructor
  · intro h
    apply List.ext_getElem (by rw [hw, hw])
    intro t hti htj
    have := h t (Nat.zero_le _) (by rw [← hw i]; exact hti)
    rw [getD_flatten_ofFn rows hw i t (by rw [← hw i]; exact hti),
      getD_flatten_ofFn rows hw j t (by rw [← hw i]; exact hti),
      List.getD_eq_getElem _ _ hti, List.getD_eq_getElem _ _ htj] at this
    exact this
  · rintro h t - ht
    rw [getD_flatten_ofFn rows hw i t ht, getD_flatten_ofFn rows hw j t ht, h]

variable {N M k : ℕ}

/-- `validate_registry`'s `shared` row of a pencil: its topology address and global shape. -/
def sharedRow (L : Layout N M) : List ℕ := L.topoId :: List.ofFn L.dist.globalShape

/-- `validate_registry`'s `layouts` row of a pencil: its decomposition and `logical_to_memory`. -/
def layoutRow (L : Layout N M) : List ℕ :=
  List.ofFn (fun t => (L.dist.decomp t).val) ++ List.ofFn (fun a => (L.perm.symm a).val)

private lemma sharedRow_length (L : Layout N M) : (sharedRow L).length = N + 1 := by
  simp [sharedRow]

private lemma layoutRow_length (L : Layout N M) : (layoutRow L).length = M + N := by
  simp [layoutRow]

private lemma sharedRow_eq_iff (a b : Layout N M) :
    sharedRow a = sharedRow b ↔ a.topoId = b.topoId ∧ a.dist.globalShape = b.dist.globalShape := by
  simp [sharedRow, List.ofFn_inj]

private lemma layoutRow_eq_iff (a b : Layout N M) :
    layoutRow a = layoutRow b ↔ (a.dist.decomp, a.perm) = (b.dist.decomp, b.perm) := by
  constructor
  · intro h
    obtain ⟨hd, hp⟩ := List.append_inj h (by simp)
    have hd' := List.ofFn_inj.mp hd
    have hp' := List.ofFn_inj.mp hp
    refine Prod.ext (funext fun t => Fin.ext (congrFun hd' t)) ?_
    have hsymm : a.perm.symm = b.perm.symm := Equiv.ext fun x => Fin.ext (congrFun hp' x)
    simpa using congrArg Equiv.symm hsymm
  · intro h
    obtain ⟨hd, hp⟩ := Prod.ext_iff.mp h
    simp only at hd hp
    simp [layoutRow, hd, hp]

/-! ## The registry decision -/

/-- `registry_storage_len` on `validate_registry`'s tables, then `check_storage_len` against
`len`, give `validateRegistryRust` with `cap = usize::MAX`, pairing each Rust outcome with the
model's: `IncompatiblePencils`, `InvalidActiveLayout active count` (`count = k`), `SizeOverflow`,
then `Ok required` (the model's length) followed by `StorageLengthMismatch required len` or
`Ok ()`. Premises: the tables hold one row per registered pencil, in order. -/
theorem validateRegistryRust_final (r : RegistryInput N M k)
    (shared layouts lens : Slice Std.Usize) (sharedWidth layoutWidth active extra len : Std.Usize)
    (hshared : vals shared = (List.ofFn fun i => sharedRow (r.layouts i)).flatten)
    (hlayouts : vals layouts = (List.ofFn fun i => layoutRow (r.layouts i)).flatten)
    (hlens : vals lens = List.ofFn r.localLen) (hextra : extra.val = r.extra.prod)
    (hsw : sharedWidth.val = N + 1) (hlw : layoutWidth.val = M + N) :
    ∃ res, registry_storage_len shared sharedWidth layouts layoutWidth lens active extra = ok res ∧
      match res, validateRegistryRust r active.val Usize.max len.val with
      | .Err .IncompatiblePencils, .error .incompatible => True
      | .Err (.InvalidActiveLayout index count), .error .invalidActive =>
          index = active ∧ count.val = k
      | .Err .SizeOverflow, .error .size => True
      | .Ok required, .error .wrongLength =>
          required.val = Finset.univ.sup r.localLen * r.extra.prod ∧
          check_storage_len required len = ok (.Err (.StorageLengthMismatch required len))
      | .Ok required, .ok model =>
          required.val = model ∧ check_storage_len required len = ok (.Ok ())
      | _, _ => False := by
  classical
  have hk : lens.length = k := by rw [← vals_length, hlens, List.length_ofFn]
  have hsl : shared.length = k * (N + 1) := by
    rw [← vals_length, hshared, length_flatten_ofFn _ (fun i => sharedRow_length _)]
  have hll : layouts.length = k * (M + N) := by
    rw [← vals_length, hlayouts, length_flatten_ofFn _ (fun i => layoutRow_length _)]
  have hlenk : (Slice.len lens).val = k := by simpa using hk
  -- the two table predicates
  have hsharedIff : (∀ q, 1 ≤ q → q < k → AgreeFrom (vals shared) (N + 1) q 0 0) ↔
      ∀ i j, (r.layouts i).topoId = (r.layouts j).topoId ∧
        (r.layouts i).dist.globalShape = (r.layouts j).dist.globalShape := by
    rw [hshared]
    constructor
    · intro h i j
      have hk0 : 0 < k := Nat.zero_lt_of_lt i.isLt
      have row0 : ∀ i : Fin k, sharedRow (r.layouts i) = sharedRow (r.layouts ⟨0, hk0⟩) := by
        intro i
        rcases Nat.eq_zero_or_pos i.val with h0 | hpos
        · exact congrArg _ (congrArg _ (Fin.ext h0))
        · exact (agreeFrom_flatten_iff (fun i => sharedRow (r.layouts i))
            (fun _ => sharedRow_length _) i ⟨0, hk0⟩).mp (h i.val hpos i.isLt)
      exact (sharedRow_eq_iff _ _).mp ((row0 i).trans (row0 j).symm)
    · intro h q hq hqk
      exact (agreeFrom_flatten_iff (fun i => sharedRow (r.layouts i))
        (fun _ => sharedRow_length _) ⟨q, hqk⟩ ⟨0, by omega⟩).mpr ((sharedRow_eq_iff _ _).mpr (h _ _))
  have hdupIff : (∃ q, 0 ≤ q ∧ q < k ∧ ∃ e < q, AgreeFrom (vals layouts) (M + N) e q 0) ↔
      ¬ Function.Injective fun i => ((r.layouts i).dist.decomp, (r.layouts i).perm) := by
    rw [hlayouts]
    constructor
    · rintro ⟨q, -, hqk, e, heq, hag⟩ inj
      have := (agreeFrom_flatten_iff (fun i => layoutRow (r.layouts i))
        (fun _ => layoutRow_length _) ⟨e, by omega⟩ ⟨q, hqk⟩).mp hag
      have := inj ((layoutRow_eq_iff _ _).mp this)
      exact absurd (congrArg Fin.val this) (by simp; omega)
    · intro ninj
      simp only [Function.Injective, not_forall] at ninj
      obtain ⟨i, j, heq, hne⟩ := ninj
      have hrow := (layoutRow_eq_iff _ _).mpr heq
      rcases Nat.lt_or_gt_of_ne (Fin.val_ne_of_ne hne) with h | h
      · exact ⟨j.val, Nat.zero_le _, j.isLt, i.val, h,
          (agreeFrom_flatten_iff _ (fun _ => layoutRow_length _) i j).mpr hrow⟩
      · exact ⟨i.val, Nat.zero_le _, i.isLt, j.val, h,
          (agreeFrom_flatten_iff _ (fun _ => layoutRow_length _) j i).mpr hrow.symm⟩
  have hmaxv : ∀ m : Std.Usize, m.val = (vals lens).foldl max 0 →
      m.val = Finset.univ.sup r.localLen := by
    intro m hm; rw [hm, hlens, foldl_max_ofFn]
  apply wp_spec_to_exists
  unfold registry_storage_len
  simp only [rows_fit_eq, bind_ok, Slice.len_val, hk, hsw, hlw, hsl, hll, decide_true, ↓reduceIte]
  unfold validateRegistryRust
  by_cases hk0 : k = 0
  · have h0 : Slice.len lens = 0#usize := (usize_eq_iff _ _).mpr (by rw [hlenk, hk0]; rfl)
    simp only [h0, iff_true_intro hk0, ↓reduceIte]; wp_ok
  have h0 : ¬ Slice.len lens = 0#usize := fun h => hk0 (by
    have := (usize_eq_iff _ _).mp h; rw [hlenk] at this; exact this)
  simp only [h0, hk0, ↓reduceIte]
  have hcheck := check_layout_index_eq active (Slice.len lens)
  rw [hcheck]
  by_cases hact : k ≤ active.val
  · simp only [show ¬ active.val < (Slice.len lens).val by omega, ↓reduceIte, hact, bind_ok]
    wp_try_err_mono Std.Usize ManyKernelError (ManyKernelError.InvalidActiveLayout active (Slice.len lens))
    exact ⟨rfl, hlenk⟩
  simp only [show active.val < (Slice.len lens).val by omega, ↓reduceIte, hact, bind_ok]
  wp_try_ok active
  unfold rows_match_first
  wp_bind (rows_match_first_loop_spec shared sharedWidth (Slice.len lens)
    (by rw [hlenk, hsw, hsl]) 1#usize) as b1 hb1
  simp only [hlenk, hsw, show (1#usize : Std.Usize).val = 1 from rfl] at hb1
  by_cases hsh : ∀ q, 1 ≤ q → q < k → AgreeFrom (vals shared) (N + 1) q 0 0
  · simp only [hb1.mpr hsh, ↓reduceIte, eq_true (hsharedIff.mp hsh), not_true_eq_false]
    unfold has_equal_rows
    wp_bind (has_equal_rows_loop_spec layouts layoutWidth (Slice.len lens)
      (by rw [hlenk, hlw, hll]) 0#usize) as b2 hb2
    simp only [hlenk, hlw, show (0#usize : Std.Usize).val = 0 from rfl] at hb2
    by_cases hdup : ∃ q, 0 ≤ q ∧ q < k ∧ ∃ e < q, AgreeFrom (vals layouts) (M + N) e q 0
    · simp only [hb2.mpr hdup, ↓reduceIte, eq_false (hdupIff.mp hdup), not_false_eq_true]
      wp_ok
    · have hinj : Function.Injective fun i => ((r.layouts i).dist.decomp, (r.layouts i).perm) :=
        not_not.mp (fun h => hdup (hdupIff.mpr h))
      simp only [show b2 = false from Bool.eq_false_iff.mpr (fun h => hdup (hb2.mp h)),
        Bool.false_eq_true, ↓reduceIte, eq_true hinj, not_true_eq_false]
      unfold max_value
      wp_bind (max_value_loop_spec lens 0#usize 0#usize) as m hm
      have hm' := hmaxv m (by simpa using hm)
      wp_checked_mul hn | z hz
      · rw [hm', hextra] at hn
        simp only [hn, ↓reduceIte]
        wp_ok
      · have hzv : z.val = Finset.univ.sup r.localLen * r.extra.prod := by rw [hz, hm', hextra]
        have hfit : ¬ Usize.max < Finset.univ.sup r.localLen * r.extra.prod := by
          have := usize_val_le_max z; omega
        simp only [hfit, ↓reduceIte]
        wp_ok
        by_cases hlen : len.val = Finset.univ.sup r.localLen * r.extra.prod
        · simp only [hlen, ne_eq, not_true_eq_false, ↓reduceIte]
          refine ⟨hzv, ?_⟩
          unfold check_storage_len
          simp [show len = z from (usize_eq_iff _ _).mpr (by omega)]
        · simp only [hlen, ne_eq, not_false_eq_true, ↓reduceIte]
          refine ⟨hzv, ?_⟩
          unfold check_storage_len
          simp [show ¬ len = z from fun h => hlen (by rw [h, hzv])]
  · simp only [show b1 = false from Bool.eq_false_iff.mpr (fun h => hsh (hb1.mp h)),
      Bool.false_eq_true, ↓reduceIte,
      show ¬ ∀ i j, (r.layouts i).topoId = (r.layouts j).topoId ∧
        (r.layouts i).dist.globalShape = (r.layouts j).dist.globalShape from
        fun h => hsh (hsharedIff.mpr h), not_false_eq_true]
    wp_ok

/-- `ManyPencilArray::from_vec_preserving` (premises of `validateRegistryRust_final`, with
`len` the storage length): the kernels give `fromVecPreserving`'s result, and every error returns
the storage unchanged. -/
theorem fromVecPreserving_final {α : Type} (r : RegistryInput N M k)
    (shared layouts lens : Slice Std.Usize) (sharedWidth layoutWidth active extra len : Std.Usize)
    (hshared : vals shared = (List.ofFn fun i => sharedRow (r.layouts i)).flatten)
    (hlayouts : vals layouts = (List.ofFn fun i => layoutRow (r.layouts i)).flatten)
    (hlens : vals lens = List.ofFn r.localLen) (hextra : extra.val = r.extra.prod)
    (hsw : sharedWidth.val = N + 1) (hlw : layoutWidth.val = M + N)
    (storage : List α) (hlen : len.val = storage.length) :
    ∃ res, registry_storage_len shared sharedWidth layouts layoutWidth lens active extra = ok res ∧
      (fromVecPreserving r active.val Usize.max storage).2 = storage ∧
      match res, (fromVecPreserving r active.val Usize.max storage).1 with
      | .Err .IncompatiblePencils, .error .incompatible => True
      | .Err (.InvalidActiveLayout index count), .error .invalidActive =>
          index = active ∧ count.val = k
      | .Err .SizeOverflow, .error .size => True
      | .Ok required, .error .wrongLength =>
          required.val = Finset.univ.sup r.localLen * r.extra.prod ∧
          check_storage_len required len = ok (.Err (.StorageLengthMismatch required len))
      | .Ok required, .ok model =>
          required.val = model ∧ check_storage_len required len = ok (.Ok ())
      | _, _ => False := by
  obtain ⟨res, hres, h⟩ := validateRegistryRust_final r shared layouts lens sharedWidth layoutWidth
    active extra len hshared hlayouts hlens hextra hsw hlw
  refine ⟨res, hres, rfl, ?_⟩
  simpa only [fromVecPreserving, ← hlen] using h

end PencilSpec.Impl.Array.ManyRegistryRefinement
