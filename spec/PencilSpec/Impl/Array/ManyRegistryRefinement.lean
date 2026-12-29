import Aeneas
import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.Array.ManyStateRefinement
import PencilSpec.Impl.RefinementCommon

/-!
# Refinement of the `ManyPencilArray` registry kernels of `array_control_kernel.rs`

`validate_registry` passes the registered pencils to `registry_storage_len` in place, through its
`RegistryRows` instance: `word i c` is column `c` of `registryRow` of pencil `i` (`sharedRow`:
topology address and global shape, then `layoutRow`: decomposition and `logical_to_memory`, which
is `perm.symm`), and `local_len i` is its local length. Nothing is copied or allocated.
`registry_storage_len` checks the rows in `validateRegistryRust`'s order and `check_storage_len`
compares the storage length.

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

/-- Rows `a` and `b` of `w` agree on the columns `c ≤ t < e`. -/
def AgreeOn (w : ℕ → ℕ → ℕ) (a b c e : ℕ) : Prop :=
  ∀ t, c ≤ t → t < e → w a t = w b t

private lemma agreeOn_step (w : ℕ → ℕ → ℕ) (a b c e : ℕ) (hc : c < e) :
    AgreeOn w a b c e ↔ w a c = w b c ∧ AgreeOn w a b (c + 1) e := by
  constructor
  · intro h; exact ⟨h c le_rfl hc, fun t ht hte => h t (by omega) hte⟩
  · rintro ⟨h0, h⟩ t ht hte
    rcases Nat.eq_or_lt_of_le ht with rfl | hlt
    · exact h0
    · exact h t hlt hte

private lemma agreeOn_done (w : ℕ → ℕ → ℕ) (a b c e : ℕ) (hc : e ≤ c) : AgreeOn w a b c e :=
  fun _ ht hte => absurd hte (by omega)

/-- A `RegistryRows` instance answers every row below `count` and column below `width` with `w`. -/
def Answers {R : Type} (inst : RegistryRows R) (rows : R) (count width : ℕ) (w : ℕ → ℕ → ℕ) :
    Prop :=
  ∀ i c : Std.Usize, i.val < count → c.val < width →
    ∃ x, inst.word rows i c = ok x ∧ x.val = w i.val c.val

/-! ## Loops -/

section Loops

variable {R : Type} (inst : RegistryRows R) (rows : R) {width : ℕ} {w : ℕ → ℕ → ℕ}

private lemma rows_equal_loop_spec (count : ℕ) (hw : Answers inst rows count width w)
    (first second «end» : Std.Usize) (hf : first.val < count) (hs : second.val < count)
    (he : «end».val ≤ width) (column : Std.Usize) :
    rows_equal_loop inst rows first second «end» column ⦃ b =>
      (b = true ↔ AgreeOn w first.val second.val column.val «end».val) ⦄ := by
  have hmax := usize_val_le_max «end»
  wp_usize_loop rows_equal_loop body rows_equal_loop.body
    measure (fun c : Std.Usize => «end».val - c.val)
    inv (fun c : Std.Usize =>
      (AgreeOn w first.val second.val c.val «end».val ↔
        AgreeOn w first.val second.val column.val «end».val))
    as c hc if hlt | hge
  · obtain ⟨x, hx, hxv⟩ := hw first c hf (by omega)
    obtain ⟨y, hy, hyv⟩ := hw second c hs (by omega)
    simp only [hx, hy, bind_ok]
    have step := agreeOn_step w first.val second.val c.val «end».val hlt
    by_cases hne : x.val = y.val
    · simp only [usize_bne_false hne, Bool.false_eq_true, ↓reduceIte]
      wp_add_one c as c1 hc1
      wp_ok
      refine ⟨?_, by omega⟩
      rw [← hc, hc1, step, ← hxv, ← hyv]
      simp [hne]
    · simp only [usize_bne_true hne, ↓reduceIte]
      wp_ok
      rw [← hc, step, ← hxv, ← hyv]
      simp [hne]
  · wp_ok
    rw [← hc]
    simp [agreeOn_done _ _ _ _ _ hge]
  · exact Iff.rfl

private lemma rows_match_first_loop_spec (count «end» : Std.Usize)
    (hw : Answers inst rows count.val width w) (he : «end».val ≤ width) (row : Std.Usize) :
    rows_match_first_loop inst rows count «end» row ⦃ b =>
      (b = true ↔ ∀ q, row.val ≤ q → q < count.val → AgreeOn w q 0 0 «end».val) ⦄ := by
  have hmax := usize_val_le_max count
  wp_usize_loop rows_match_first_loop body rows_match_first_loop.body
    measure (fun c : Std.Usize => count.val - c.val)
    inv (fun c : Std.Usize => row.val ≤ c.val ∧
      ∀ q, row.val ≤ q → q < c.val → AgreeOn w q 0 0 «end».val)
    as c ⟨hrc, hpre⟩ if hlt | hge
  · wp_bind (rows_equal_loop_spec inst rows count.val hw c 0#usize «end» hlt
      (by simp; omega) he 0#usize) as b hb
    simp only [show (0#usize : Std.Usize).val = 0 from rfl] at hb
    by_cases hag : AgreeOn w c.val 0 0 «end».val
    · simp only [show b = true from hb.mpr hag, ↓reduceIte]
      wp_add_one c as c1 hc1
      wp_ok
      refine ⟨⟨by omega, fun q hq hqc => ?_⟩, by omega⟩
      rcases Nat.lt_or_ge q c.val with h | h
      · exact hpre q hq h
      · exact (show q = c.val by omega) ▸ hag
    · simp only [show b = false from Bool.eq_false_iff.mpr (fun h => hag (hb.mp h)),
        Bool.false_eq_true, ↓reduceIte]
      wp_ok
      simp only [Bool.false_eq_true, false_iff, not_forall]
      exact ⟨c.val, hrc, hlt, hag⟩
  · wp_ok
    simp only [true_iff]
    exact fun q hq hqr => hpre q hq (by omega)
  · exact ⟨le_rfl, fun q hq hqc => absurd hqc (by omega)⟩

private lemma matches_earlier_row_loop_spec (count : ℕ) (hw : Answers inst rows count width w)
    (row start «end» : Std.Usize) (hrow : row.val < count) (he : «end».val ≤ width)
    (earlier : Std.Usize) :
    matches_earlier_row_loop inst rows row start «end» earlier ⦃ b =>
      (b = true ↔ ∃ e, earlier.val ≤ e ∧ e < row.val ∧
        AgreeOn w e row.val start.val «end».val) ⦄ := by
  have hmax := usize_val_le_max row
  wp_usize_loop matches_earlier_row_loop body matches_earlier_row_loop.body
    measure (fun c : Std.Usize => row.val - c.val)
    inv (fun c : Std.Usize => earlier.val ≤ c.val ∧
      ∀ e, earlier.val ≤ e → e < c.val → ¬ AgreeOn w e row.val start.val «end».val)
    as c ⟨hec, hpre⟩ if hlt | hge
  · wp_bind (rows_equal_loop_spec inst rows count hw c row «end» (by omega) hrow he start)
      as b hb
    by_cases hag : AgreeOn w c.val row.val start.val «end».val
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

private lemma has_equal_rows_loop_spec (count start «end» : Std.Usize)
    (hw : Answers inst rows count.val width w) (he : «end».val ≤ width) (row : Std.Usize) :
    has_equal_rows_loop inst rows count start «end» row ⦃ b =>
      (b = true ↔ ∃ q, row.val ≤ q ∧ q < count.val ∧ ∃ e < q,
        AgreeOn w e q start.val «end».val) ⦄ := by
  have hmax := usize_val_le_max count
  wp_usize_loop has_equal_rows_loop body has_equal_rows_loop.body
    measure (fun c : Std.Usize => count.val - c.val)
    inv (fun c : Std.Usize => row.val ≤ c.val ∧
      ∀ q, row.val ≤ q → q < c.val → ∀ e < q, ¬ AgreeOn w e q start.val «end».val)
    as c ⟨hrc, hpre⟩ if hlt | hge
  · unfold matches_earlier_row
    wp_bind (matches_earlier_row_loop_spec inst rows count.val hw c start «end» hlt he 0#usize)
      as b hb
    by_cases hm : ∃ e, e < c.val ∧ AgreeOn w e c.val start.val «end».val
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

private lemma max_local_len_loop_spec (count : Std.Usize) (l : Fin count.val → ℕ)
    (hl : ∀ (i : Std.Usize) (hi : i.val < count.val),
      ∃ x, inst.local_len rows i = ok x ∧ x.val = l ⟨i.val, hi⟩)
    (m i : Std.Usize) :
    max_local_len_loop inst rows count m i ⦃ r =>
      r.val = ((List.ofFn l).drop i.val).foldl max m.val ⦄ := by
  have hmax := usize_val_le_max count
  wp_usize_loop max_local_len_loop body max_local_len_loop.body
    measure (fun st : Std.Usize × Std.Usize => count.val - st.2.val)
    inv (fun st : Std.Usize × Std.Usize =>
      ((List.ofFn l).drop st.2.val).foldl max st.1.val = ((List.ofFn l).drop i.val).foldl max m.val)
    as ⟨q, j⟩ hq if hlt | hge
  · obtain ⟨x, hx, hxv⟩ := hl j hlt
    simp only [hx, bind_ok]
    rw [List.drop_eq_getElem_cons (by simpa using hlt), List.getElem_ofFn, List.foldl_cons,
      ← hxv] at hq
    have hnext : ∀ q1 : Std.Usize, q1.val = max q.val x.val →
        ∀ j1 : Std.Usize, j1.val = j.val + 1 →
          ((List.ofFn l).drop j1.val).foldl max q1.val =
            ((List.ofFn l).drop i.val).foldl max m.val := by
      intro q1 hq1 j1 hj1; rw [hj1, hq1, ← hq]
    by_cases hgt : x > q
    · simp only [hgt, ↓reduceIte, bind_ok]
      wp_add_one j as j1 hj1
      wp_ok ⟨hnext _ (by have : q.val < x.val := hgt; omega) _ hj1, by omega⟩
    · simp only [hgt, ↓reduceIte, bind_ok]
      wp_add_one j as j1 hj1
      wp_ok ⟨hnext _ (by have : ¬ q.val < x.val := hgt; omega) _ hj1, by omega⟩
  · wp_ok
    rw [← hq, List.drop_of_length_le (by simpa using hge)]; rfl
  · rfl

end Loops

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

/-- `validate_registry`'s row of a pencil (`RegistryRows::word`'s columns): `sharedRow`, then
`layoutRow`. -/
def registryRow (L : Layout N M) : List ℕ := sharedRow L ++ layoutRow L

private lemma list_eq_iff_getD {l₁ l₂ : List ℕ} {n : ℕ} (h₁ : l₁.length = n) (h₂ : l₂.length = n) :
    l₁ = l₂ ↔ ∀ t < n, l₁.getD t 0 = l₂.getD t 0 := by
  constructor
  · rintro rfl _ _; rfl
  · intro h
    apply List.ext_getElem (by rw [h₁, h₂])
    intro t ht1 ht2
    have := h t (h₁ ▸ ht1)
    rwa [List.getD_eq_getElem _ _ ht1, List.getD_eq_getElem _ _ ht2] at this

private lemma registryRow_shared_iff (a b : Layout N M) :
    (∀ t, 0 ≤ t → t < N + 1 → (registryRow a).getD t 0 = (registryRow b).getD t 0) ↔
      sharedRow a = sharedRow b := by
  rw [list_eq_iff_getD (sharedRow_length a) (sharedRow_length b)]
  refine forall_congr' fun t => ?_
  constructor
  · intro h ht
    have := h (Nat.zero_le _) ht
    rwa [registryRow, registryRow, List.getD_append _ _ _ _ (by rw [sharedRow_length]; exact ht),
      List.getD_append _ _ _ _ (by rw [sharedRow_length]; exact ht)] at this
  · rintro h - ht
    rw [registryRow, registryRow, List.getD_append _ _ _ _ (by rw [sharedRow_length]; exact ht),
      List.getD_append _ _ _ _ (by rw [sharedRow_length]; exact ht)]
    exact h ht

private lemma registryRow_layout_iff (a b : Layout N M) :
    (∀ t, N + 1 ≤ t → t < N + 1 + (M + N) →
        (registryRow a).getD t 0 = (registryRow b).getD t 0) ↔
      layoutRow a = layoutRow b := by
  rw [list_eq_iff_getD (layoutRow_length a) (layoutRow_length b)]
  have hshift : ∀ (L : Layout N M) t, N + 1 ≤ t →
      (registryRow L).getD t 0 = (layoutRow L).getD (t - (N + 1)) 0 := by
    intro L t ht
    rw [registryRow, List.getD_append_right _ _ _ _ (by rw [sharedRow_length]; exact ht),
      sharedRow_length]
  constructor
  · intro h u hu
    have := h (N + 1 + u) (by omega) (by omega)
    rwa [hshift a _ (by omega), hshift b _ (by omega), Nat.add_sub_cancel_left] at this
  · intro h t ht hte
    rw [hshift a t ht, hshift b t ht]
    exact h _ (by omega)

/-! ## The registry decision -/

/-- `registry_storage_len` on `validate_registry`'s `RegistryRows` instance, then
`check_storage_len` against `len`, give `validateRegistryRust` with `cap = usize::MAX`, pairing each
Rust outcome with the model's: `IncompatiblePencils`, `InvalidActiveLayout active count`
(`count = k`), `SizeOverflow`, then `Ok required` (the model's length) followed by
`StorageLengthMismatch required len` or `Ok ()`. Premises: the instance answers each registered
pencil's `registryRow` words and local length (the wrapper's `word`/`local_len`, which read the
pencil in place), and the column bounds are `N + 1` and `2 * N + M + 1`. -/
theorem validateRegistryRust_final {R : Type} (inst : RegistryRows R) (rows : R)
    (r : RegistryInput N M k) (count active sharedEnd rowEnd extra len : Std.Usize)
    (hcount : count.val = k)
    (hword : ∀ (i c : Std.Usize) (hi : i.val < k), c.val < N + 1 + (M + N) →
      ∃ x, inst.word rows i c = ok x ∧ x.val = (registryRow (r.layouts ⟨i.val, hi⟩)).getD c.val 0)
    (hlocal : ∀ (i : Std.Usize) (hi : i.val < k),
      ∃ x, inst.local_len rows i = ok x ∧ x.val = r.localLen ⟨i.val, hi⟩)
    (hextra : extra.val = r.extra.prod) (hse : sharedEnd.val = N + 1)
    (hre : rowEnd.val = N + 1 + (M + N)) :
    ∃ res, registry_storage_len inst rows count active sharedEnd rowEnd extra = ok res ∧
      match res, validateRegistryRust r active.val Usize.max len.val with
      | .Err .IncompatiblePencils, .error .incompatible => True
      | .Err (.InvalidActiveLayout index count'), .error .invalidActive =>
          index = active ∧ count'.val = k
      | .Err .SizeOverflow, .error .size => True
      | .Ok required, .error .wrongLength =>
          required.val = Finset.univ.sup r.localLen * r.extra.prod ∧
          check_storage_len required len = ok (.Err (.StorageLengthMismatch required len))
      | .Ok required, .ok model =>
          required.val = model ∧ check_storage_len required len = ok (.Ok ())
      | _, _ => False := by
  classical
  subst hcount
  -- the instance's words as a function of row and column
  let w : ℕ → ℕ → ℕ := fun i c =>
    if hi : i < count.val then (registryRow (r.layouts ⟨i, hi⟩)).getD c 0 else 0
  have hw : Answers inst rows count.val (N + 1 + (M + N)) w := by
    intro i c hi hc
    obtain ⟨x, hx, hxv⟩ := hword i c hi hc
    exact ⟨x, hx, by simp only [w, hi, ↓reduceDIte, hxv]⟩
  have hwrow : ∀ i : Fin count.val, w i.val = fun c => (registryRow (r.layouts i)).getD c 0 := by
    intro i; funext c; simp only [w, i.isLt, ↓reduceDIte]
  have hsharedIff : (∀ q, 1 ≤ q → q < count.val → AgreeOn w q 0 0 (N + 1)) ↔
      ∀ i j, (r.layouts i).topoId = (r.layouts j).topoId ∧
        (r.layouts i).dist.globalShape = (r.layouts j).dist.globalShape := by
    have hrow : ∀ i j : Fin count.val, AgreeOn w i.val j.val 0 (N + 1) ↔
        sharedRow (r.layouts i) = sharedRow (r.layouts j) := by
      intro i j
      rw [← registryRow_shared_iff, AgreeOn, hwrow i, hwrow j]
    constructor
    · intro h i j
      have hk0 : 0 < count.val := Nat.zero_lt_of_lt i.isLt
      have row0 : ∀ i : Fin count.val,
          sharedRow (r.layouts i) = sharedRow (r.layouts ⟨0, hk0⟩) := by
        intro i
        rcases Nat.eq_zero_or_pos i.val with h0 | hpos
        · exact congrArg _ (congrArg _ (Fin.ext h0))
        · exact (hrow i ⟨0, hk0⟩).mp (h i.val hpos i.isLt)
      exact (sharedRow_eq_iff _ _).mp ((row0 i).trans (row0 j).symm)
    · intro h q hq hqk
      exact (hrow ⟨q, hqk⟩ ⟨0, by omega⟩).mpr ((sharedRow_eq_iff _ _).mpr (h _ _))
  have hdupIff : (∃ q, 0 ≤ q ∧ q < count.val ∧ ∃ e < q, AgreeOn w e q (N + 1) (N + 1 + (M + N))) ↔
      ¬ Function.Injective fun i => ((r.layouts i).dist.decomp, (r.layouts i).perm) := by
    have hrow : ∀ i j : Fin count.val, AgreeOn w i.val j.val (N + 1) (N + 1 + (M + N)) ↔
        layoutRow (r.layouts i) = layoutRow (r.layouts j) := by
      intro i j
      rw [← registryRow_layout_iff, AgreeOn, hwrow i, hwrow j]
    constructor
    · rintro ⟨q, -, hqk, e, heq, hag⟩ inj
      have := (hrow ⟨e, by omega⟩ ⟨q, hqk⟩).mp hag
      have := inj ((layoutRow_eq_iff _ _).mp this)
      exact absurd (congrArg Fin.val this) (by simp; omega)
    · intro ninj
      simp only [Function.Injective, not_forall] at ninj
      obtain ⟨i, j, heq, hne⟩ := ninj
      have hrowij := (layoutRow_eq_iff _ _).mpr heq
      rcases Nat.lt_or_gt_of_ne (Fin.val_ne_of_ne hne) with h | h
      · exact ⟨j.val, Nat.zero_le _, j.isLt, i.val, h, (hrow i j).mpr hrowij⟩
      · exact ⟨i.val, Nat.zero_le _, i.isLt, j.val, h, (hrow j i).mpr hrowij.symm⟩
  apply wp_spec_to_exists
  unfold registry_storage_len
  unfold validateRegistryRust
  by_cases hk0 : count.val = 0
  · have h0 : count = 0#usize := (usize_eq_iff _ _).mpr (by rw [hk0]; rfl)
    simp only [iff_true_intro h0, iff_true_intro hk0, ↓reduceIte]; wp_ok
  have h0 : ¬ count = 0#usize := fun h => hk0 (by
    have := (usize_eq_iff _ _).mp h; exact this)
  simp only [h0, hk0, ↓reduceIte]
  rw [check_layout_index_eq active count]
  by_cases hact : count.val ≤ active.val
  · simp only [show ¬ active.val < count.val by omega, ↓reduceIte, hact, bind_ok]
    wp_try_err_mono Std.Usize ManyKernelError (ManyKernelError.InvalidActiveLayout active count)
    exact ⟨rfl, rfl⟩
  simp only [show active.val < count.val by omega, ↓reduceIte, hact, bind_ok]
  wp_try_ok active
  unfold rows_match_first
  wp_bind (rows_match_first_loop_spec inst rows count sharedEnd hw (by omega) 1#usize) as b1 hb1
  simp only [hse, show (1#usize : Std.Usize).val = 1 from rfl] at hb1
  by_cases hsh : ∀ q, 1 ≤ q → q < count.val → AgreeOn w q 0 0 (N + 1)
  · simp only [hb1.mpr hsh, ↓reduceIte, eq_true (hsharedIff.mp hsh), not_true_eq_false]
    unfold has_equal_rows
    wp_bind (has_equal_rows_loop_spec inst rows count sharedEnd rowEnd hw (by omega) 0#usize)
      as b2 hb2
    simp only [hse, hre, show (0#usize : Std.Usize).val = 0 from rfl] at hb2
    by_cases hdup : ∃ q, 0 ≤ q ∧ q < count.val ∧ ∃ e < q,
        AgreeOn w e q (N + 1) (N + 1 + (M + N))
    · simp only [hb2.mpr hdup, ↓reduceIte, eq_false (hdupIff.mp hdup), not_false_eq_true]
      wp_ok
    · have hinj : Function.Injective fun i => ((r.layouts i).dist.decomp, (r.layouts i).perm) :=
        not_not.mp (fun h => hdup (hdupIff.mpr h))
      simp only [show b2 = false from Bool.eq_false_iff.mpr (fun h => hdup (hb2.mp h)),
        Bool.false_eq_true, ↓reduceIte, eq_true hinj, not_true_eq_false]
      unfold max_local_len
      wp_bind (max_local_len_loop_spec inst rows count r.localLen hlocal 0#usize 0#usize) as m hm
      have hm' : m.val = Finset.univ.sup r.localLen := by
        rw [hm]; simpa using foldl_max_ofFn r.localLen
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
theorem fromVecPreserving_final {α : Type} {R : Type} (inst : RegistryRows R) (rows : R)
    (r : RegistryInput N M k) (count active sharedEnd rowEnd extra len : Std.Usize)
    (hcount : count.val = k)
    (hword : ∀ (i c : Std.Usize) (hi : i.val < k), c.val < N + 1 + (M + N) →
      ∃ x, inst.word rows i c = ok x ∧ x.val = (registryRow (r.layouts ⟨i.val, hi⟩)).getD c.val 0)
    (hlocal : ∀ (i : Std.Usize) (hi : i.val < k),
      ∃ x, inst.local_len rows i = ok x ∧ x.val = r.localLen ⟨i.val, hi⟩)
    (hextra : extra.val = r.extra.prod) (hse : sharedEnd.val = N + 1)
    (hre : rowEnd.val = N + 1 + (M + N))
    (storage : List α) (hlen : len.val = storage.length) :
    ∃ res, registry_storage_len inst rows count active sharedEnd rowEnd extra = ok res ∧
      (fromVecPreserving r active.val Usize.max storage).2 = storage ∧
      match res, (fromVecPreserving r active.val Usize.max storage).1 with
      | .Err .IncompatiblePencils, .error .incompatible => True
      | .Err (.InvalidActiveLayout index count'), .error .invalidActive =>
          index = active ∧ count'.val = k
      | .Err .SizeOverflow, .error .size => True
      | .Ok required, .error .wrongLength =>
          required.val = Finset.univ.sup r.localLen * r.extra.prod ∧
          check_storage_len required len = ok (.Err (.StorageLengthMismatch required len))
      | .Ok required, .ok model =>
          required.val = model ∧ check_storage_len required len = ok (.Ok ())
      | _, _ => False := by
  obtain ⟨res, hres, h⟩ := validateRegistryRust_final inst rows r count active sharedEnd rowEnd
    extra len hcount hword hlocal hextra hse hre
  refine ⟨res, hres, rfl, ?_⟩
  simpa only [fromVecPreserving, ← hlen] using h

end PencilSpec.Impl.Array.ManyRegistryRefinement
