import Aeneas
import PencilSpec.Algorithm.Array.Collectives
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.Arithmetic

/-!
# Gather unpack kernels of `layout_kernel.rs`

`gather_layout`'s root copies every rank's block into the global buffer with `unpack_block`. The
block is visited in runs along its first memory axis: a run is contiguous in the block and one
global stride of that axis apart in the buffer. `next_run` steps the global coordinates of a run's
first entry, and `column_major_offset` gives that entry's offset.

- `unpackCoord_final`: `next_run` steps the coordinates (`Collectives.Gather.unpackCoord`) of one
  run's first entry to those of the next, wrapping at the end of an extra block; the other entries
  of a run differ only along the first memory axis.
- `unpackIndex_final`: `unpack_block` writes entry `k` of block `r` at `unpackIndex ⟨r, k⟩` and
  leaves every other slot unchanged.
- `unpack_final`: the root loop of `unpack_block` over every rank in rank order gives
  `Collectives.Gather.unpack`.
-/

namespace PencilSpec.Impl.Array.Layout.GatherUnpack

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Algorithm.Array.Collectives.Gather
open PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Algorithm.Array.TransposeDistributed
  PencilSpec.Algorithm.Array.SpatialRemap.Routing

/-! ## Mixed-radix digits -/

/-- One first-axis-fastest step of the digits `v` in the extents `d`: the first digit that can
grow steps, every digit before it wraps to zero, the later ones stay. -/
def bump {n : ℕ} (d v : Fin n → ℕ) (p : Fin n) : ℕ :=
  if ∃ j < p, v j + 1 < d j then v p else if v p + 1 < d p then v p + 1 else 0

private lemma succ_mod_div (x d : ℕ) (hd : 0 < d) :
    (x + 1) % d = (if x % d + 1 < d then x % d + 1 else 0) ∧
      (x + 1) / d = (if x % d + 1 < d then x / d else x / d + 1) := by
  have h := Nat.div_add_mod x d
  have hr := Nat.mod_lt x hd
  split_ifs with hc
  · have e : x + 1 = (x % d + 1) + d * (x / d) := by omega
    rw [e, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc, Nat.add_mul_div_left _ _ hd,
      Nat.div_eq_of_lt hc]
    omega
  · have e : x + 1 = 0 + d * (x / d + 1) := by
      have : x % d + 1 = d := by omega
      rw [Nat.mul_add, Nat.mul_one]; omega
    rw [e, Nat.add_mul_mod_self_left, Nat.add_mul_div_left _ _ hd]
    simp

/-- Decoding `x + 1` steps the digits of `x` once. -/
theorem finColDecode_succ (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (x : ℕ) (p : Fin n) :
    finColDecode n d (x + 1) p = bump d (finColDecode n d x) p := by
  induction n generalizing x with
  | zero => exact p.elim0
  | succ n ih =>
    obtain ⟨hm, hq⟩ := succ_mod_div x (d 0) (hd 0)
    refine Fin.cases ?_ (fun k => ?_) p
    · simp only [finColDecode, Fin.cons_zero, bump, Fin.not_lt_zero, false_and, exists_false,
        ↓reduceIte, hm]
    · simp only [finColDecode, Fin.cons_succ, bump, hq]
      by_cases hc : x % d 0 + 1 < d 0
      · rw [ite_taken hc, ite_taken ⟨0, Fin.succ_pos k, by simpa using hc⟩]
      · rw [ite_not_taken hc, ih (fun i => d i.succ) (fun i => hd i.succ), bump]
        refine if_congr ⟨fun ⟨j, hj, h⟩ => ⟨j.succ, Fin.succ_lt_succ_iff.2 hj, by simpa using h⟩,
          fun ⟨j, hj, h⟩ => ?_⟩ rfl rfl
        refine Fin.cases (fun _ h => absurd (by simpa using h) hc) (fun j hj h => ?_) j hj h
        exact ⟨j, Fin.succ_lt_succ_iff.1 hj, by simpa using h⟩

/-- Decoding is periodic in the product of the extents. -/
theorem finColDecode_mod (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (x : ℕ) :
    finColDecode n d (x % ∏ p, d p) = finColDecode n d x := by
  induction n generalizing x with
  | zero => funext p; exact p.elim0
  | succ n ih =>
    funext p
    have h0 := hd 0
    have hrest : 0 < ∏ i : Fin n, d i.succ := Finset.prod_pos fun i _ => hd i.succ
    rw [Fin.prod_univ_succ]
    refine Fin.cases ?_ (fun k => ?_) p
    · simp [finColDecode]
    · simp only [finColDecode, Fin.cons_succ]
      rw [Nat.mod_mul_right_div_self, ih (fun i => d i.succ) (fun i => hd i.succ)]

lemma finColOff_zero' (n : ℕ) (d : Fin n → ℕ) : finColOff n d (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finColOff, ih]

lemma finColDecode_zero (n : ℕ) (d : Fin n → ℕ) : finColDecode n d 0 = fun _ => 0 := by
  induction n with
  | zero => funext p; exact p.elim0
  | succ n ih =>
    funext p
    refine Fin.cases (by simp [finColDecode]) (fun k => ?_) p
    simp [finColDecode, ih]

/-- The digits wrap to zero exactly when `x + 1` is a multiple of the product. -/
theorem finColDecode_succ_zero (n : ℕ) (d : Fin n → ℕ) (hd : ∀ p, 0 < d p) (x : ℕ) :
    (∀ p, ¬ finColDecode n d x p + 1 < d p) ↔ (x + 1) % ∏ p, d p = 0 := by
  have hzero : (finColDecode n d (x + 1) = fun _ => 0) ↔
      (∀ p, ¬ finColDecode n d x p + 1 < d p) := by
    constructor
    · intro h p
      induction p using WellFoundedLT.induction with
      | _ p ih =>
        intro hp
        have := congrFun h p
        rw [finColDecode_succ n d hd, bump] at this
        by_cases hj : ∃ j < p, finColDecode n d x j + 1 < d j
        · obtain ⟨j, hj, hg⟩ := hj
          exact ih j hj hg
        · rw [ite_not_taken hj, ite_taken hp] at this
          omega
    · intro h
      funext p
      rw [finColDecode_succ n d hd, bump, ite_not_taken (fun ⟨i, _, hg⟩ => h i hg),
        ite_not_taken (h p)]
  have hpos : 0 < ∏ p, d p := Finset.prod_pos fun p _ => hd p
  rw [← hzero]
  constructor
  · intro h
    have e := finColOff_finColDecode n d hd ((x + 1) % ∏ p, d p) (Nat.mod_lt _ hpos)
    rw [finColDecode_mod n d hd, h, finColOff_zero'] at e
    exact e.symm
  · intro h
    rw [← finColDecode_mod n d hd, h, finColDecode_zero]

/-! ## Coordinates of a block's entries -/

section Layout

variable {n : ℕ} (L : Layout (n + 1))

lemma memExt_pos (hpos : ∀ a, 0 < L.ext a) (p : Fin (n + 1)) : 0 < L.memExt p := hpos (L.perm p)

lemma localLen_split : L.localLen = L.memExt 0 * ∏ k : Fin n, L.memExt k.succ := by
  rw [Layout.localLen_eq_memProd, Fin.prod_univ_succ]

/-- Coordinates repeat with the block length. -/
theorem unpackCoord_mod (hpos : ∀ a, 0 < L.ext a) (i : ℕ) :
    unpackCoord L (i % L.localLen) = unpackCoord L i := by
  funext a
  simp only [unpackCoord]
  rw [Layout.localLen_eq_memProd, finColDecode_mod _ _ (memExt_pos L hpos)]

/-- Inside a run, entry `i + j` differs from the run's first entry `i` only on the first memory
axis, by `j`. -/
theorem unpackCoord_run (hpos : ∀ a, 0 < L.ext a) (i j : ℕ) (hi : i % L.memExt 0 = 0)
    (hj : j < L.memExt 0) :
    unpackCoord L (i + j) =
      Function.update (unpackCoord L i) (L.perm 0) (unpackCoord L i (L.perm 0) + j) := by
  have h0 := memExt_pos L hpos 0
  have hm : (i + j) % L.memExt 0 = j := by
    rw [Nat.add_mod, hi, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hj]
  have hd : (i + j) / L.memExt 0 = i / L.memExt 0 := by
    obtain ⟨q, rfl⟩ : ∃ q, i = L.memExt 0 * q := ⟨i / L.memExt 0, by
      have := Nat.div_add_mod i (L.memExt 0); omega⟩
    rw [Nat.mul_add_div h0, Nat.div_eq_of_lt hj, Nat.add_zero, Nat.mul_div_cancel_left _ h0]
  funext a
  by_cases ha : a = L.perm 0
  · subst ha
    simp [unpackCoord, finColDecode, hm, hi]
  · rw [Function.update_of_ne ha]
    have hs : L.perm.symm a ≠ 0 := fun h => ha (by rw [← h, Equiv.apply_symm_apply])
    obtain ⟨k, hk⟩ := Fin.exists_succ_eq.2 hs
    simp only [unpackCoord, finColDecode, ← hk, Fin.cons_succ, hd]

/-- The first entry of the next run: the memory digits after the first step once. -/
theorem unpackCoord_next (hpos : ∀ a, 0 < L.ext a) (i : ℕ) (hi : i % L.memExt 0 = 0) :
    finColDecode (n + 1) L.memExt (i + L.memExt 0) =
      Fin.cons (finColDecode (n + 1) L.memExt i 0)
        (bump (fun k => L.memExt k.succ) (fun k => finColDecode (n + 1) L.memExt i k.succ)) := by
  have h0 := memExt_pos L hpos 0
  have hd : (i + L.memExt 0) / L.memExt 0 = i / L.memExt 0 + 1 := Nat.add_div_right i h0
  funext p
  refine Fin.cases ?_ (fun k => ?_) p
  · simp [finColDecode, hi]
  · simp only [finColDecode, Fin.cons_succ, hd]
    exact finColDecode_succ n _ (fun k => memExt_pos L hpos k.succ) _ k

/-- The digits after the first memory axis all wrap exactly at the end of an extra block. -/
theorem unpackCoord_wrap (hpos : ∀ a, 0 < L.ext a) (i : ℕ) (hi : i % L.memExt 0 = 0) :
    (∀ k : Fin n, ¬ finColDecode (n + 1) L.memExt i k.succ + 1 < L.memExt k.succ) ↔
      (i + L.memExt 0) % L.localLen = 0 := by
  have h0 := memExt_pos L hpos 0
  have e : i = L.memExt 0 * (i / L.memExt 0) := by
    have := Nat.div_add_mod i (L.memExt 0); omega
  simp only [finColDecode, Fin.cons_succ]
  rw [finColDecode_succ_zero n _ (fun k => memExt_pos L hpos k.succ), localLen_split]
  conv_rhs => rw [e, ← Nat.mul_add_one, Nat.mul_mod_mul_left]
  constructor
  · intro h; rw [h, Nat.mul_zero]
  · intro h
    rcases Nat.mul_eq_zero.1 h with h | h
    · omega
    · exact h

/-- The extra block of the next run's first entry. -/
theorem unpack_next_block (hpos : ∀ a, 0 < L.ext a) (i : ℕ) (hi : i % L.memExt 0 = 0) :
    (i + L.memExt 0) / L.localLen =
      i / L.localLen + if (i + L.memExt 0) % L.localLen = 0 then 1 else 0 := by
  have h0 := memExt_pos L hpos 0
  have hT : 0 < ∏ k : Fin n, L.memExt k.succ :=
    Finset.prod_pos fun k _ => memExt_pos L hpos k.succ
  obtain ⟨q, rfl⟩ : ∃ q, i = L.memExt 0 * q := ⟨i / L.memExt 0, by
    have := Nat.div_add_mod i (L.memExt 0); omega⟩
  rw [localLen_split, ← Nat.mul_add_one, Nat.mul_mod_mul_left, Nat.mul_div_mul_left _ _ h0,
    Nat.mul_div_mul_left _ _ h0]
  obtain ⟨hm, hq⟩ := succ_mod_div q _ hT
  rw [hm, hq]
  split_ifs with h1 h2 h2 <;> simp_all

end Layout

/-- Moving coordinate `a` by `j` moves the column-major offset by `j` times its stride. -/
theorem finColOff_update {N : ℕ} (G c : Fin N → ℕ) (a : Fin N) (j : ℕ) :
    finColOff N G (Function.update c a (c a + j)) =
      finColOff N G c + j * ∏ q ∈ Finset.univ.filter (fun q => q < a), G q := by
  rw [finColOff_eq_finColMajor, finColOff_eq_finColMajor, finColMajor, finColMajor]
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a), ← Finset.add_sum_erase _ _ (Finset.mem_univ a)]
  rw [Function.update_self, Finset.sum_congr rfl fun q hq => by
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hq)]]
  ring

/-! ## Writes in order -/

/-- `xs[j]` written at `idx (k + j)`, in order. -/
def writes {α : Type} (idx : ℕ → ℕ) (k : ℕ) : List α → List α → List α
  | [], d => d
  | x :: xs, d => writes idx (k + 1) xs (d.set (idx k) x)

@[simp] lemma writes_nil {α : Type} (idx : ℕ → ℕ) (k : ℕ) (d : List α) : writes idx k [] d = d :=
  rfl

lemma writes_length {α : Type} (idx : ℕ → ℕ) (k : ℕ) (xs d : List α) :
    (writes idx k xs d).length = d.length := by
  induction xs generalizing k d with
  | nil => rfl
  | cons x xs ih => simp [writes, ih]

lemma writes_append {α : Type} (idx : ℕ → ℕ) (k : ℕ) (xs ys d : List α) :
    writes idx k (xs ++ ys) d = writes idx (k + xs.length) ys (writes idx k xs d) := by
  induction xs generalizing k d with
  | nil => rfl
  | cons x xs ih => simp [writes, ih, Nat.add_assoc, Nat.add_comm 1]

lemma writes_congr {α : Type} (f g : ℕ → ℕ) (k k' : ℕ) (xs d : List α)
    (h : ∀ j < xs.length, f (k + j) = g (k' + j)) : writes f k xs d = writes g k' xs d := by
  induction xs generalizing k k' d with
  | nil => rfl
  | cons x xs ih =>
    simp only [writes]
    rw [show f k = g k' by simpa using h 0 (by simp)]
    exact ih (k + 1) (k' + 1) _ fun j hj => by
      simpa [Nat.add_assoc, Nat.add_comm 1] using h (j + 1) (by simp; omega)

lemma writes_snoc {α : Type} (idx : ℕ → ℕ) (k : ℕ) (xs : List α) (x : α) (d : List α) :
    writes idx k (xs ++ [x]) d = (writes idx k xs d).set (idx (k + xs.length)) x := by
  rw [writes_append]; rfl

/-! ## Kernel loops -/

private lemma stride_before_spec (shape : Slice Std.Usize) (k : Std.Usize)
    (hk : k.val ≤ shape.length) (hnz : 0 ∉ vals shape) (hfit : (vals shape).prod ≤ Usize.max) :
    stride_before shape k ⦃ s => s.val = ((vals shape).take k.val).prod ⦄ := by
  unfold stride_before
  wp_usize_loop stride_before_loop body stride_before_loop.body
    measure (fun st : Std.Usize × Std.Usize => k.val - st.2.val)
    inv (fun st : Std.Usize × Std.Usize =>
      st.2.val ≤ k.val ∧ st.1.val = ((vals shape).take st.2.val).prod)
    as ⟨q, j⟩ ⟨hj, hq⟩ if hlt' | hge
  · have hjs : j.val < shape.length := by omega
    wp_idx shape j as x rfl
    have htake : ((vals shape).take (j.val + 1)).prod = q.val * (shape.val[j.val]).val := by
      rw [List.prod_take_succ _ _ (by simpa using hjs), vals_getElem, hq]
    have hle := prod_take_le_of_no_zero (vals shape) hnz (j.val + 1)
    wp_bind (Usize.mul_spec (x := q) (y := shape.val[j.val]) (by rw [← htake]; omega)) => z hz
    have := usize_val_le_max k
    wp_add_one j as j1 hj1
    wp_ok ⟨⟨by omega, by rw [hj1, htake, hz]⟩, by omega⟩
  · wp_ok (by rw [hq, show j.val = k.val by omega])
  · exact ⟨Nat.zero_le _, by simp⟩

private lemma copy_coords_spec (starts coords : Slice Std.Usize)
    (h : starts.length = coords.length) :
    copy_coords starts coords ⦃ c => c.length = coords.length ∧
      ∀ a : ℕ, c.val[a]! = starts.val[a]! ⦄ := by
  unfold copy_coords
  wp_slice_loop copy_coords_loop body copy_coords_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => starts.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = coords.length ∧
      st.2.val ≤ starts.length ∧
      ∀ a : ℕ, st.1.val[a]! = if a < st.2.val then starts.val[a]! else coords.val[a]!)
    as ⟨c, j⟩ ⟨hcl, hj, hc⟩ if hlt' | hge
  · wp_idx starts j as x rfl
    wp_upd c j (starts.val[j.val]) as c1 rfl
    wp_add_one_slice starts j hlt' as j1 hj1
    wp_ok
    refine ⟨⟨by simp [hcl], by omega, fun a => ?_⟩, by omega⟩
    rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ (by simp only [Slice.length] at *; omega), hc a,
      getElem_eq_getElem! _ _ hlt']
    by_cases ha : j.val = a
    · subst ha; rw [ite_taken rfl, ite_taken (by omega)]
    · rw [ite_not_taken ha]; split_ifs <;> first | rfl | omega
  · wp_ok ⟨hcl, fun a => by
      rw [hc a]; split_ifs with ha
      · rfl
      · have h1 : starts.val.length ≤ a := by simp at hge; omega
        have h2 : coords.val.length ≤ a := by simp at h hge; omega
        simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_none h1, List.getElem?_eq_none h2]⟩

lemma bump_of_none {n : ℕ} (d v : Fin n → ℕ) (h : ∀ k, ¬ v k + 1 < d k) (j : Fin n) :
    bump d v j = 0 := by
  rw [bump, ite_not_taken (fun ⟨i, _, hi⟩ => h i hi), ite_not_taken (h j)]

lemma bump_of_first {n : ℕ} (d v : Fin n → ℕ) (k : Fin n) (hk : v k + 1 < d k)
    (hpre : ∀ j < k, ¬ v j + 1 < d j) (j : Fin n) :
    bump d v j = if j < k then 0 else if j = k then v k + 1 else v j := by
  rw [bump]
  rcases lt_trichotomy j k with h | rfl | h
  · rw [ite_not_taken (fun ⟨i, hi, hg⟩ => hpre i (hi.trans h) hg), ite_not_taken (hpre j h),
      ite_taken h]
  · rw [ite_not_taken (fun ⟨i, hi, hg⟩ => hpre i hi hg), ite_taken hk, ite_not_taken (lt_irrefl _),
      ite_taken rfl]
  · rw [ite_taken ⟨k, h, hk⟩, ite_not_taken (not_lt.2 h.le), ite_not_taken (ne_of_gt h)]

/-- The memory digits while `next_run` scans: the axes after the first and before `m` already
wrapped to zero. -/
private def carried {n : ℕ} (v : Fin (n + 1) → ℕ) (m : ℕ) (p : Fin (n + 1)) : ℕ :=
  if 0 < p.val ∧ p.val < m then 0 else v p

private lemma next_run_spec {n : ℕ} (L : Layout (n + 1))
    (coords starts extents axes : Slice Std.Usize)
    (hcl : coords.length = n + 1) (hal : axes.length = n + 1)
    (hs : ∀ a : Fin (n + 1), (starts.val[a.val]!).val = L.lo a) (hsl : starts.length = n + 1)
    (he : ∀ a : Fin (n + 1), (extents.val[a.val]!).val = L.ext a) (hel : extents.length = n + 1)
    (ha : ∀ p : Fin (n + 1), (axes.val[p.val]!).val = (L.perm p).val)
    (hfit : ∀ a, L.lo a + L.ext a ≤ Usize.max)
    (v : Fin (n + 1) → ℕ) (hv : ∀ p, v p < L.memExt p)
    (hc : ∀ a : Fin (n + 1), (coords.val[a.val]!).val = L.lo a + v (L.perm.symm a)) :
    next_run coords starts extents axes ⦃ r =>
      r.2.length = n + 1 ∧
      r.1 = decide (∀ k : Fin n, ¬ v k.succ + 1 < L.memExt k.succ) ∧
      ∀ a : Fin (n + 1), (r.2.val[a.val]!).val =
        L.lo a + (Fin.cons (v 0) (bump (fun k : Fin n => L.memExt k.succ) (fun k => v k.succ)) :
          Fin (n + 1) → ℕ) (L.perm.symm a) ⦄ := by
  unfold next_run
  wp_slice_loop' next_run_loop body next_run_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => axes.length - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = n + 1 ∧ 1 ≤ st.2.val ∧
      st.2.val ≤ n + 1 ∧
      (∀ k : Fin n, k.val + 1 < st.2.val → ¬ v k.succ + 1 < L.memExt k.succ) ∧
      ∀ a : Fin (n + 1), (st.1.val[a.val]!).val = L.lo a + carried v st.2.val (L.perm.symm a))
    as ⟨cs, m⟩ ⟨hcs, hm1, hmn, hmax, hval⟩ if hlt' | hge
  · obtain ⟨k, hk⟩ : ∃ k : Fin n, k.val + 1 = m.val := ⟨⟨m.val - 1, by omega⟩, by simp; omega⟩
    have hpk : (k.succ : Fin (n + 1)).val = m.val := by simp [hk]
    set A := L.perm k.succ with hA
    wp_idx axes m as axis rfl
    have hax : (axes.val[m.val]).val = A.val := by
      rw [getElem_eq_getElem!, ← hpk, ha k.succ]
    have hAc : (axes.val[m.val]).val < cs.length := by rw [hax, hcs]; exact A.isLt
    have hAs : (axes.val[m.val]).val < starts.length := by rw [hax, hsl]; exact A.isLt
    have hAe : (axes.val[m.val]).val < extents.length := by rw [hax, hel]; exact A.isLt
    have hcA : (cs.val[(axes.val[m.val]).val]'hAc).val = L.lo A + v k.succ := by
      rw [getElem_eq_getElem!, hax, hval A, hA, Equiv.symm_apply_apply, carried,
        ite_not_taken (by simp only [hpk]; omega)]
    have hsA : (starts.val[(axes.val[m.val]).val]'hAs).val = L.lo A := by
      rw [getElem_eq_getElem!, hax, hs A]
    have heA : (extents.val[(axes.val[m.val]).val]'hAe).val = L.memExt k.succ := by
      rw [getElem_eq_getElem!, hax, he A]; rfl
    have hvk := hv k.succ
    have hfA := hfit A
    have hme : L.memExt k.succ = L.ext A := rfl
    wp_idx cs (axes.val[m.val]) as ci rfl
    have h1 : (1#usize : Std.Usize).val = 1 := rfl
    have hlen := slice_len_le_max axes
    wp_bind (Usize.add_spec (x := cs.val[(axes.val[m.val]).val]) (y := 1#usize)
      (by rw [hcA, h1]; omega)) => i2 hi2
    wp_idx starts (axes.val[m.val]) as si rfl
    wp_idx extents (axes.val[m.val]) as ei rfl
    wp_bind (Usize.add_spec (x := starts.val[(axes.val[m.val]).val])
      (y := extents.val[(axes.val[m.val]).val]) (by rw [hsA, heA, hme]; omega)) => i5 hi5
    have hi2v : i2.val = L.lo A + v k.succ + 1 := by rw [hi2, hcA, h1]
    have hi5v : i5.val = L.lo A + L.memExt k.succ := by rw [hi5, hsA, heA]
    by_cases hg : v k.succ + 1 < L.memExt k.succ
    · have hlt : i2 < i5 := by show i2.val < i5.val; omega
      simp only [hlt, ↓reduceIte]
      wp_bind (Usize.add_spec (x := cs.val[(axes.val[m.val]).val]) (y := 1#usize)
        (by rw [hcA, h1]; omega)) => i6 hi6
      rw [hcA, h1] at hi6
      wp_upd cs (axes.val[m.val]) i6 as cs1 rfl
      wp_ok
      refine ⟨by simp [hcs], ?_, fun a => ?_⟩
      · exact (decide_eq_false fun h => h k hg).symm
      · rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ (by simpa using hAc)]
        have hpre : ∀ j < k, ¬ v j.succ + 1 < L.memExt j.succ := fun j hj =>
          hmax j (by rw [← hk]; exact Nat.succ_lt_succ hj)
        by_cases haA : (axes.val[m.val]).val = a.val
        · have ha' : a = A := Fin.ext (haA.symm.trans hax)
          rw [ite_taken haA, ha', hA, Equiv.symm_apply_apply, Fin.cons_succ,
            bump_of_first _ _ k hg hpre, ite_not_taken (lt_irrefl _), ite_taken rfl, hi6, ← hA]
          omega
        · rw [ite_not_taken haA, hval a]
          congr 1
          rcases Fin.eq_zero_or_eq_succ (L.perm.symm a) with h0 | ⟨j, hj⟩
          · rw [h0]; simp [carried]
          · rw [hj, Fin.cons_succ, bump_of_first _ _ k hg hpre, carried]
            have hjk : j ≠ k := fun h => haA (by
              rw [hax, hA, ← h, ← hj, Equiv.apply_symm_apply])
            rcases lt_or_gt_of_ne hjk with h | h
            · rw [ite_taken (by simp; omega), ite_taken h]
            · rw [ite_not_taken (by simp; omega), ite_not_taken (not_lt.2 h.le),
                ite_not_taken hjk]
    · have hlt : ¬ i2 < i5 := by show ¬ i2.val < i5.val; omega
      simp only [hlt, ↓reduceIte]
      wp_upd cs (axes.val[m.val]) (starts.val[(axes.val[m.val]).val]) as cs1 rfl
      wp_add_one m as m1 hm1'
      wp_ok
      refine ⟨⟨by simp [hcs], by omega, by omega, fun j hj => ?_, fun a => ?_⟩, by omega⟩
      · by_cases hjk : j = k
        · subst hjk; exact hg
        · exact hmax j (by have : j.val ≠ k.val := fun h => hjk (Fin.ext h); omega)
      · rw [Slice.set_val_eq, getElem!_set_eq _ _ _ _ (by simpa using hAc)]
        by_cases haA : (axes.val[m.val]).val = a.val
        · have ha' : a = A := Fin.ext (haA.symm.trans hax)
          rw [ite_taken haA, hsA, ha', hA, Equiv.symm_apply_apply, carried,
            ite_taken (by simp only [Fin.val_succ]; omega)]
          simp
        · rw [ite_not_taken haA, hval a, carried, carried]
          congr 1
          have hne : (L.perm.symm a).val ≠ m.val := fun h => haA (by
            rw [hax, hA, ← Fin.ext (h.trans hpk.symm), Equiv.apply_symm_apply])
          exact if_congr (by omega) rfl rfl
  · have hm : m.val = n + 1 := by have := hal; simp only [Slice.length] at this hge; omega
    wp_ok
    refine ⟨hcs, (decide_eq_true fun k => hmax k (by omega)).symm, fun a => ?_⟩
    rw [hval a, carried]
    congr 1
    rcases Fin.eq_zero_or_eq_succ (L.perm.symm a) with h0 | ⟨j, hj⟩
    · rw [h0]; simp
    · rw [hj, Fin.cons_succ, bump_of_none _ _ (fun k => hmax k (by omega)),
        ite_taken (by simp; omega)]
  · refine ⟨hcl, by simp, by simp, fun k hk => absurd hk (by simp), fun a => ?_⟩
    rw [hc a, carried, ite_not_taken (by simp; omega)]

private lemma copy_run_spec {α : Type} (inst : core.marker.Copy α) (dst run : Slice α)
    (base step : Std.Usize) (hb : ∀ j < run.length, base.val + j * step.val < dst.length) :
    copy_run inst dst run base step ⦃ d =>
      d.val = writes (fun j => base.val + j * step.val) 0 run.val dst.val ⦄ := by
  unfold copy_run
  have hmax := slice_len_le_max dst
  wp_slice_loop copy_run_loop body copy_run_loop.body
    measure (fun st : Slice α × Std.Usize => run.length - st.2.val)
    inv (fun st : Slice α × Std.Usize => st.2.val ≤ run.length ∧
      st.1.val = writes (fun j => base.val + j * step.val) 0 (run.val.take st.2.val) dst.val)
    as ⟨d, j⟩ ⟨hj, hd⟩ if hlt' | hge
  · wp_idx run j as t rfl
    have hbj := hb j.val hlt'
    have hdl : d.length = dst.length := by
      rw [Slice.length, hd, writes_length]
    wp_bind (Usize.mul_spec (x := j) (y := step) (by omega)) => i1 hi1
    wp_bind (Usize.add_spec (x := base) (y := i1) (by rw [hi1]; omega)) => i2 hi2
    wp_upd d i2 (run.val[j.val]) as d1 rfl
    wp_add_one_slice run j hlt' as j1 hj1
    wp_ok
    refine ⟨⟨by omega, ?_⟩, by omega⟩
    rw [hj1, List.take_succ_eq_append_getElem hlt', writes_snoc, Slice.set_val_eq, hd, hi2, hi1,
      List.length_take_of_le (by omega), Nat.zero_add]
  · wp_ok
    rw [hd, List.take_of_length_le (by simpa using hge)]

/-! ## Root-buffer offsets of a block -/

/-- Where `unpack_block` writes entry `k` of a block with layout `L` in the global shape `G`. -/
def blockIndex {N : ℕ} (L : Layout N) (G : Fin N → ℕ) (k : ℕ) : ℕ :=
  finColOff N G (unpackCoord L (k % L.localLen)) + k / L.localLen * ∏ a, G a

section Offsets

variable {n : ℕ} (L : Layout (n + 1)) (G : Fin (n + 1) → ℕ)

lemma digit_lt (hpos : ∀ a, 0 < L.ext a) (f : ℕ) (p : Fin (n + 1)) :
    finColDecode (n + 1) L.memExt f p < L.memExt p := by
  rw [← finColDecode_mod _ _ (memExt_pos L hpos)]
  exact finColDecode_lt _ _ (memExt_pos L hpos) _
    (Nat.mod_lt _ (Finset.prod_pos fun p _ => memExt_pos L hpos p)) p

lemma unpackCoord_lt (hpos : ∀ a, 0 < L.ext a) (f : ℕ) (a : Fin (n + 1)) :
    unpackCoord L f a < L.lo a + L.ext a := by
  have h := digit_lt L hpos f (L.perm.symm a)
  simp only [Layout.memExt, Equiv.apply_symm_apply] at h
  simp only [unpackCoord]
  omega

lemma blockIndex_eq (hpos : ∀ a, 0 < L.ext a) (f : ℕ) :
    blockIndex L G f = finColOff (n + 1) G (unpackCoord L f) + f / L.localLen * ∏ a, G a := by
  rw [blockIndex, unpackCoord_mod L hpos]

lemma blockIndex_lt (hpos : ∀ a, 0 < L.ext a) (hbox : ∀ a, L.lo a + L.ext a ≤ G a) (extra k : ℕ)
    (hk : k < extra * L.localLen) : blockIndex L G k < extra * ∏ a, G a := by
  rw [blockIndex_eq L G hpos]
  have hoff := finColOff_lt (n + 1) G (unpackCoord L k) fun a =>
    lt_of_lt_of_le (unpackCoord_lt L hpos k a) (hbox a)
  have hq : k / L.localLen < extra := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have : (k / L.localLen + 1) * ∏ a, G a ≤ extra * ∏ a, G a := Nat.mul_le_mul_right _ hq
  rw [Nat.add_mul, Nat.one_mul] at this
  omega

lemma blockIndex_run (hpos : ∀ a, 0 < L.ext a) (f j : ℕ) (hf : f % L.memExt 0 = 0)
    (hj : j < L.memExt 0) :
    blockIndex L G (f + j) =
      blockIndex L G f + j * ∏ q ∈ Finset.univ.filter (fun q => q < L.perm 0), G q := by
  rw [blockIndex_eq L G hpos, blockIndex_eq L G hpos, unpackCoord_run L hpos f j hf hj,
    finColOff_update]
  have hdiv : (f + j) / L.localLen = f / L.localLen := by
    have hlen := localLen_split L
    have h0 := memExt_pos L hpos 0
    have hT : 0 < ∏ k : Fin n, L.memExt k.succ :=
      Finset.prod_pos fun k _ => memExt_pos L hpos k.succ
    have hL : 0 < L.localLen := by rw [hlen]; exact Nat.mul_pos h0 hT
    have hdvd : L.memExt 0 ∣ f % L.localLen :=
      (Nat.dvd_mod_iff ⟨_, hlen⟩).2 (Nat.dvd_of_mod_eq_zero hf)
    have hlt := Nat.mod_lt f hL
    have hle : f % L.localLen + L.memExt 0 ≤ L.localLen := by
      obtain ⟨c, hc⟩ := hdvd
      rw [hc, hlen, ← Nat.mul_add_one]
      rw [hc, hlen] at hlt
      exact Nat.mul_le_mul_left _ (Nat.lt_of_mul_lt_mul_left hlt)
    have e : f + j = (f % L.localLen + j) + L.localLen * (f / L.localLen) := by
      have := Nat.div_add_mod f L.localLen; omega
    rw [e, Nat.add_mul_div_left _ _ hL, Nat.div_eq_of_lt (by omega), Nat.zero_add]
  rw [hdiv]
  ring

end Offsets

/-! ## `unpack_block` -/

private lemma index_ok' {α : Type} [Inhabited α] (s : Slice α) (i : Std.Usize)
    (h : i.val < s.length) : Slice.index_usize s i = ok (s.val[i.val]!) := by
  rw [slice_index_ok s i h, getElem_eq_getElem!]

private lemma vals_ofFn {N : ℕ} (s : Slice Std.Usize) (f : Fin N → ℕ) (hlen : s.length = N)
    (h : ∀ a : Fin N, (s.val[a.val]!).val = f a) : vals s = List.ofFn f := by
  apply List.ext_getElem (by simp [hlen])
  intro i hi _
  rw [vals_getElem, List.getElem_ofFn, ← h, getElem_eq_getElem!]

/-- `unpack_block` on a block with layout `L` and `extra * L.localLen` entries, inside the global
shape `G` and a root buffer of `extra * ∏ G` entries: `Ok`, and entry `k` is written at
`blockIndex L G k`, in order. -/
theorem unpack_block_spec {α : Type} (inst : core.marker.Copy α) {n : ℕ} (L : Layout (n + 1))
    (G : Fin (n + 1) → ℕ) (extra : ℕ) (dst phys : Slice α)
    (starts extents axes shape coords : Slice Std.Usize)
    (hsl : starts.length = n + 1) (hs : ∀ a : Fin (n + 1), (starts.val[a.val]!).val = L.lo a)
    (hel : extents.length = n + 1) (he : ∀ a : Fin (n + 1), (extents.val[a.val]!).val = L.ext a)
    (hal : axes.length = n + 1) (ha : ∀ p : Fin (n + 1), (axes.val[p.val]!).val = (L.perm p).val)
    (hgl : shape.length = n + 1) (hg : ∀ a : Fin (n + 1), (shape.val[a.val]!).val = G a)
    (hcl : coords.length = n + 1) (hbox : ∀ a, L.lo a + L.ext a ≤ G a)
    (hphys : phys.length = extra * L.localLen) (hdst : dst.length = extra * ∏ a, G a) :
    unpack_block inst dst phys starts extents axes shape coords ⦃ r =>
      r.1 = .Ok () ∧ r.2.1.val = writes (blockIndex L G) 0 phys.val dst.val ∧
        r.2.2.length = n + 1 ⦄ := by
  unfold unpack_block
  simp only [core.slice.Slice.is_empty, bind_ok]
  by_cases h0 : phys.length = 0
  · rw [ite_taken (decide_eq_true h0)]
    apply (WP.spec_ok _).2
    refine ⟨rfl, ?_, hcl⟩
    rw [List.eq_nil_of_length_eq_zero (show phys.val.length = 0 from h0)]
    rfl
  rw [ite_not_taken (by simpa using h0)]
  have hL : 0 < L.localLen := by
    rcases Nat.eq_zero_or_pos L.localLen with h | h
    · rw [h, Nat.mul_zero] at hphys; exact absurd hphys h0
    · exact h
  have hpos : ∀ a, 0 < L.ext a := L.ext_pos hL
  have hextra : 0 < extra := by
    rcases Nat.eq_zero_or_pos extra with h | h
    · rw [h, Nat.zero_mul] at hphys; exact absurd hphys h0
    · exact h
  have hG : ∀ a, 0 < G a := fun a => lt_of_lt_of_le (hpos a) (by have := hbox a; omega)
  have hgv : vals shape = List.ofFn G := vals_ofFn shape G hgl hg
  have hnz : 0 ∉ vals shape := by
    rw [hgv, List.mem_ofFn]; rintro ⟨a, ha⟩; exact absurd ha (Nat.pos_iff_ne_zero.1 (hG a))
  have hmaxd := slice_len_le_max dst
  have hmaxp := slice_len_le_max phys
  have hGL : (vals shape).prod ≤ Usize.max := by
    rw [hgv, List.prod_ofFn]
    have : ∏ a, G a ≤ extra * ∏ a, G a := Nat.le_mul_of_pos_left _ hextra
    omega
  have hz : (0#usize : Std.Usize).val = 0 := rfl
  rw [index_ok' axes 0#usize (by rw [hz, hal]; omega), bind_ok, hz]
  have hA0 : (axes.val[0]!).val = (L.perm 0).val := ha 0
  rw [index_ok' extents _ (by rw [hA0, hel]; exact (L.perm 0).isLt), bind_ok, hA0]
  have hrun : (extents.val[(L.perm 0).val]!).val = L.memExt 0 := he (L.perm 0)
  wp_bind (stride_before_spec shape (axes.val[0]!) (by rw [hA0, hgl]; exact (L.perm 0).isLt.le)
    hnz hGL) => step hstep
  wp_bind (stride_before_spec shape (Slice.len shape) (by simp) hnz hGL) => gs hgs
  wp_bind (copy_coords_spec starts coords (by rw [hsl, hcl])) as c0 ⟨hc0l, hc0⟩
  have hstep' : step.val = ∏ q ∈ Finset.univ.filter (fun q => q < L.perm 0), G q := by
    rw [hstep, hgv, hA0, List.prod_take_ofFn]; rfl
  have hgs' : gs.val = ∏ a, G a := by
    rw [hgs, hgv, Slice.len_val, hgl, List.take_of_length_le (by simp), List.prod_ofFn]
  have he0 : 0 < L.memExt 0 := memExt_pos L hpos 0
  have hGle : ∀ a, G a ≤ ∏ a, G a := fun a =>
    Finset.single_le_prod (fun b _ => Nat.one_le_iff_ne_zero.2 (hG b).ne') (Finset.mem_univ a)
  have hGL' : ∏ a, G a ≤ Usize.max := by rw [hgv, List.prod_ofFn] at hGL; exact hGL
  have hfit : ∀ a, L.lo a + L.ext a ≤ Usize.max := fun a => (hbox a).trans ((hGle a).trans hGL')
  wp_slice_loop' unpack_block_loop body unpack_block_loop.body
    measure (fun st : Slice α × Slice Std.Usize × Std.Usize × Std.Usize =>
      phys.length - st.2.2.2.val)
    inv (fun st : Slice α × Slice Std.Usize × Std.Usize × Std.Usize =>
      st.2.2.2.val ≤ phys.length ∧ st.2.2.2.val % L.memExt 0 = 0 ∧ st.2.1.length = n + 1 ∧
      (∀ a : Fin (n + 1), (st.2.1.val[a.val]!).val = unpackCoord L st.2.2.2.val a) ∧
      st.2.2.1.val = st.2.2.2.val / L.localLen * ∏ a, G a ∧
      st.1.val = writes (blockIndex L G) 0 (phys.val.take st.2.2.2.val) dst.val)
    as ⟨d, c, eb, f⟩ ⟨hf, hfm, hcl', hc, heb, hd⟩ if hlt' | hge
  · have hcv : vals c = List.ofFn (unpackCoord L f.val) := vals_ofFn c _ hcl' hc
    obtain ⟨off, hoff, hoffv⟩ := Arithmetic.column_major_offset_complete_of_prod shape c (by rw [hgl, hcl'])
      (fun a ha' => by
        have ha'' : a < n + 1 := by rw [hgl] at ha'; exact ha'
        simp only [hcv, hgv, List.getD_eq_getElem?_getD, List.getElem?_ofFn, ha'',
          ↓reduceDIte, Option.getD_some]
        exact lt_of_lt_of_le (unpackCoord_lt L hpos _ _) (hbox _)) hGL
    rw [hoff, bind_ok]
    wp_try_ok off
    have hoffv' : off.val = finColOff (n + 1) G (unpackCoord L f.val) := by
      rw [hoffv, hgv, hcv, finColOff_eq_colMajorOffset]
    have hbase : off.val + eb.val = blockIndex L G f.val := by
      rw [blockIndex_eq L G hpos, hoffv', heb]
    have hflt : f.val < extra * L.localLen := by rw [← hphys]; exact hlt'
    have hbl := blockIndex_lt L G hpos hbox extra f.val hflt
    wp_bind (Usize.add_spec (x := off) (y := eb) (by rw [hbase]; omega)) => base hbase'
    have hfe : f.val + L.memExt 0 ≤ phys.length := by
      obtain ⟨q, hq⟩ : ∃ q, f.val = L.memExt 0 * q :=
        ⟨f.val / L.memExt 0, by have := Nat.div_add_mod f.val (L.memExt 0); omega⟩
      have hm : phys.length = L.memExt 0 * (extra * ∏ k : Fin n, L.memExt k.succ) := by
        rw [hphys, localLen_split]; ring
      rw [hm, hq, ← Nat.mul_add_one]
      rw [hm, hq] at hlt'
      exact Nat.mul_le_mul_left _ (Nat.lt_of_mul_lt_mul_left hlt')
    wp_bind (Usize.add_spec (x := f) (y := extents.val[(L.perm 0).val]!) (by rw [hrun]; omega))
      => i1 hi1
    have hi1v : i1.val = f.val + L.memExt 0 := by rw [hi1, hrun]
    simp only [Slice.index_SliceIndexRangeUsizeSliceInst,
      core.slice.index.SliceIndexRangeUsizeSlice.index]
    rw [ite_taken ⟨by show f.val ≤ i1.val; omega, by simp only [Slice.length] at hfe ⊢; omega⟩,
      bind_ok]
    have hdl : d.length = dst.length := by rw [Slice.length, hd, writes_length]
    have hsl' : (phys.val.slice f.val i1.val).length = L.memExt 0 := by
      rw [List.slice_length]; simp only [Slice.length] at hfe; omega
    have hrunidx (j : ℕ) (hj : j < L.memExt 0) :
        base.val + j * step.val = blockIndex L G (f.val + j) := by
      rw [hbase', hbase, hstep', blockIndex_run L G hpos f.val j hfm hj]
    wp_bind (copy_run_spec inst d _ base step (fun j hj => by
      rw [Slice.length, Slice.from_val, hsl'] at hj
      rw [hdl, hrunidx j hj, hdst]
      exact blockIndex_lt L G hpos hbox extra _ (by rw [← hphys]; omega))) => d1 hd1
    have hv := digit_lt L hpos f.val
    wp_bind (next_run_spec L c starts extents axes hcl' hal hs hsl he hel ha hfit _ hv
      (fun a => hc a)) as ⟨b, c1⟩ ⟨hc1l, hb, hc1⟩
    simp only at hc1l hb hc1
    have hnext := unpack_next_block L hpos f.val hfm
    have hb' : b = decide ((f.val + L.memExt 0) % L.localLen = 0) := by
      rw [hb]; exact decide_eq_decide.2 (unpackCoord_wrap L hpos f.val hfm)
    have hq : f.val / L.localLen < extra := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hqle : (f.val / L.localLen + 1) * ∏ a, G a ≤ extra * ∏ a, G a :=
      Nat.mul_le_mul_right _ hq
    have hqle' : f.val / L.localLen * ∏ a, G a + ∏ a, G a ≤ extra * ∏ a, G a := by
      rw [← Nat.succ_mul]; exact hqle
    wp_bind (show (if b then eb + gs else ok eb) ⦃ e =>
        e.val = (f.val + L.memExt 0) / L.localLen * ∏ a, G a ⦄ by
      rw [hnext, Nat.add_mul]
      by_cases hw : (f.val + L.memExt 0) % L.localLen = 0
      · rw [show b = true by rw [hb']; simpa using hw, ite_taken rfl, ite_taken hw, Nat.one_mul]
        apply WP.spec_mono (Usize.add_spec (x := eb) (y := gs) (by rw [heb, hgs']; omega))
        intro e he'
        rw [he', heb, hgs']
      · rw [show b = false by rw [hb']; simpa using hw, ite_not_taken (by simp),
          ite_not_taken hw, Nat.zero_mul, Nat.add_zero]
        exact (WP.spec_ok _).2 heb) => eb1 heb1
    wp_ok
    refine ⟨⟨by omega, by rw [hi1v, Nat.add_mod_right, hfm], hc1l, fun a => ?_, by rw [heb1, hi1v],
      ?_⟩, by omega⟩
    · rw [hc1 a, hi1v]
      simp only [unpackCoord]
      rw [unpackCoord_next L hpos f.val hfm]
    · have hsl'' : (phys.val.slice f.val (f.val + L.memExt 0)).length = L.memExt 0 := by
        rw [← hi1v]; exact hsl'
      rw [hd1, Slice.from_val, hi1v]
      rw [writes_congr _ (blockIndex L G) 0 f.val _ _ (fun j hj => by
        rw [Nat.zero_add, hrunidx j (by rw [hsl''] at hj; exact hj)]), hd, List.take_add,
        writes_append, List.length_take_of_le (by simp only [Slice.length] at hf; omega),
        Nat.zero_add, List.slice, Nat.add_sub_cancel_left]
  · wp_ok ⟨rfl, by rw [hd, List.take_of_length_le (by simpa using hge)], hcl'⟩
  · refine ⟨Nat.zero_le _, Nat.zero_mod _, by rw [hc0l, hcl], fun a => ?_, by simp, by simp⟩
    rw [hc0 a.val, hs a]
    simp [unpackCoord, finColDecode_zero]

/-! ## Writes at distinct offsets -/

lemma writes_get {α : Type} (idx : ℕ → ℕ) (k : ℕ) (xs d : List α)
    (hinj : ∀ i < xs.length, ∀ j < xs.length, idx (k + i) = idx (k + j) → i = j)
    (hlt : ∀ i < xs.length, idx (k + i) < d.length) :
    (∀ j (hj : j < xs.length), (writes idx k xs d)[idx (k + j)]? = some xs[j]) ∧
      ∀ t, (∀ j < xs.length, idx (k + j) ≠ t) → (writes idx k xs d)[t]? = d[t]? := by
  induction xs generalizing k d with
  | nil => exact ⟨fun j hj => absurd hj (by simp), fun t _ => rfl⟩
  | cons x xs ih =>
    have ih' := ih (k + 1) (d.set (idx k) x)
      (fun i hi j hj h => by
        have := hinj (i + 1) (by simp; omega) (j + 1) (by simp; omega)
          (by simpa [Nat.add_assoc, Nat.add_comm 1] using h)
        omega)
      (fun i hi => by
        rw [List.length_set]
        simpa [Nat.add_assoc, Nat.add_comm 1] using hlt (i + 1) (by simp; omega))
    simp only [writes]
    refine ⟨fun j hj => ?_, fun t ht => ?_⟩
    · rcases j with _ | j
      · rw [ih'.2 (idx (k + 0)) (fun i hi h => by
          have := hinj (i + 1) (by simp; omega) 0 (by simp)
            (by simpa [Nat.add_assoc, Nat.add_comm 1] using h)
          omega)]
        simp only [Nat.add_zero, List.getElem_cons_zero]
        exact List.getElem?_set_self (by simpa using hlt 0 (by simp))
      · have := ih'.1 j (by simpa using hj)
        simpa [Nat.add_assoc, Nat.add_comm 1] using this
    · rw [ih'.2 t (fun j hj h => ht (j + 1) (by simp; omega)
        (by simpa [Nat.add_assoc, Nat.add_comm 1] using h)),
        List.getElem?_set_ne (by simpa using ht 0 (by simp))]

/-! ## Finals -/

/-- **`Collectives.Gather.unpackCoord`** for `gather` (`unpack_block`'s cursor). `unpack_block`
starts the cursor at the box starts, the coordinates of entry `0`. From the coordinates of the
first entry `i` of a run (a multiple of the first memory extent), `next_run` returns the
coordinates of the next run's first entry `i + memExt 0` in a cursor of the same length, wrapping
to entry `0` at the end of an extra block, and `true` exactly then. The other entries of a run have the coordinates of its first
entry moved along the first memory axis, which `unpack_block` reaches through the offset step. -/
theorem unpackCoord_final {n : ℕ} (L : Layout (n + 1))
    (coords starts extents axes : Slice Std.Usize)
    (hsl : starts.length = n + 1) (hs : ∀ a : Fin (n + 1), (starts.val[a.val]!).val = L.lo a)
    (hel : extents.length = n + 1) (he : ∀ a : Fin (n + 1), (extents.val[a.val]!).val = L.ext a)
    (hal : axes.length = n + 1) (ha : ∀ p : Fin (n + 1), (axes.val[p.val]!).val = (L.perm p).val)
    (hpos : ∀ a, 0 < L.ext a) (hfit : ∀ a, L.lo a + L.ext a ≤ Usize.max)
    (i : ℕ) (hi : i % L.memExt 0 = 0) (hcl : coords.length = n + 1)
    (hc : ∀ a : Fin (n + 1), (coords.val[a.val]!).val = unpackCoord L i a) :
    unpackCoord L 0 = L.lo ∧
    (∃ coords', next_run coords starts extents axes =
        ok (decide ((i + L.memExt 0) % L.localLen = 0), coords') ∧ coords'.length = n + 1 ∧
      ∀ a : Fin (n + 1), (coords'.val[a.val]!).val =
        unpackCoord L ((i + L.memExt 0) % L.localLen) a) ∧
    ∀ j < L.memExt 0, unpackCoord L (i + j) =
      Function.update (unpackCoord L i) (L.perm 0) (unpackCoord L i (L.perm 0) + j) := by
  refine ⟨by funext a; simp [unpackCoord, finColDecode_zero], ?_,
    fun j hj => unpackCoord_run L hpos i j hi hj⟩
  obtain ⟨⟨b, c1⟩, hok, hc1l, hb, hc1⟩ := wp_spec_to_exists
    (next_run_spec L coords starts extents axes hcl hal hs hsl he hel ha hfit _
      (digit_lt L hpos i) (fun a => hc a))
  simp only at hb hc1
  refine ⟨c1, ?_, hc1l, fun a => ?_⟩
  · rw [hok, hb, decide_eq_decide.2 (unpackCoord_wrap L hpos i hi)]
  · rw [hc1 a, unpackCoord_mod L hpos]
    simp only [unpackCoord]
    rw [unpackCoord_next L hpos i hi]

section Pencil

variable {α : Type} {n M R : ℕ} (p : Pencil (n + 1) M) (order : RankOrder p R)

private lemma layout_fits {c : Fin M → ℕ} (hc : p.Valid c) (a : Fin (n + 1)) :
    (p.layout c).lo a + (p.layout c).ext a ≤ p.globalShape a := by
  simp only [Pencil.layout, Region.layout, Layout.ext]
  have hle : (p.box c).lo a ≤ (p.box c).hi a := partStart_le_partEnd _ _ _
  have hhi : (p.box c).hi a ≤ p.globalShape a := by
    by_cases h : ∃ t, p.dec t = a
    · obtain ⟨t, rfl⟩ := h
      rw [Pencil.box_hi_dec]
      exact partEnd_le_length _ _ _ (p.parts_pos t) (hc t)
    · rw [Pencil.box_hi_of_notMem p c a (fun t ht => h ⟨t, ht⟩)]
  omega

private lemma unpackIndex_inj (pos : ∀ a, 0 < p.globalShape a) {extra : ℕ}
    (w w' : Physical p order extra) (h : unpackIndex p order w = unpackIndex p order w') :
    w = w' :=
  (unpack_once p order pos ⟨_, unpack_in_bounds p order pos w⟩).unique rfl h.symm

/-- **`Collectives.Gather.unpackIndex`** for `gather` (`unpack_block`, the root's copy of block
`r`): with block `r`'s box (that of `order r`), the memory permutation, the global shape, `extra *
localLen` entries and the `extra * globalLen` root buffer, `unpack_block` returns `Ok`, writes entry
`k` at `unpackIndex ⟨r, k⟩` and leaves every other slot unchanged. -/
theorem unpackIndex_final (pos : ∀ a, 0 < p.globalShape a) (extra : ℕ) (r : Fin R)
    (inst : core.marker.Copy α) (dst phys : Slice α)
    (starts extents axes shape coords : Slice Std.Usize)
    (hsl : starts.length = n + 1)
    (hs : ∀ a : Fin (n + 1), (starts.val[a.val]!).val = (p.box (order r).val).lo a)
    (hel : extents.length = n + 1)
    (he : ∀ a : Fin (n + 1), (extents.val[a.val]!).val = (p.box (order r).val).ext a)
    (hal : axes.length = n + 1) (ha : ∀ q : Fin (n + 1), (axes.val[q.val]!).val = (p.perm q).val)
    (hgl : shape.length = n + 1) (hg : ∀ a : Fin (n + 1), (shape.val[a.val]!).val = p.globalShape a)
    (hcl : coords.length = n + 1)
    (hphys : phys.length = extra * localLen p order r) (hdst : dst.length = extra * globalLen p) :
    ∃ dst' coords', unpack_block inst dst phys starts extents axes shape coords =
        ok (.Ok (), dst', coords') ∧ dst'.length = dst.length ∧ coords'.length = n + 1 ∧
      (∀ k (hk : k < extra * localLen p order r),
        dst'.val[unpackIndex p order ⟨r, ⟨k, hk⟩⟩]? = phys.val[k]?) ∧
      ∀ t, (∀ k (hk : k < extra * localLen p order r), unpackIndex p order ⟨r, ⟨k, hk⟩⟩ ≠ t) →
        dst'.val[t]? = dst.val[t]? := by
  obtain ⟨⟨res, dst', coords'⟩, hok, hres, hval, hcl'⟩ := wp_spec_to_exists
    (unpack_block_spec inst (p.layout (order r).val) p.globalShape extra dst phys starts extents
      axes shape coords hsl hs hel he hal ha hgl hg hcl (layout_fits p (order r).prop) hphys hdst)
  simp only at hres hval hcl'
  subst hres
  have hidx (k : ℕ) (hk : k < extra * localLen p order r) :
      blockIndex (p.layout (order r).val) p.globalShape (0 + k) =
        unpackIndex p order ⟨r, ⟨k, hk⟩⟩ := by
    rw [Nat.zero_add]; rfl
  have hw := writes_get (blockIndex (p.layout (order r).val) p.globalShape) 0 phys.val dst.val
    (fun i hi j hj h => by
      rw [hidx i (by rw [← hphys]; exact hi), hidx j (by rw [← hphys]; exact hj)] at h
      have := congrArg (fun w : Physical p order extra => w.2.val) (unpackIndex_inj p order pos _ _ h)
      simpa using this)
    (fun i hi => by
      rw [hidx i (by rw [← hphys]; exact hi), ← Slice.length, hdst]
      exact unpack_in_bounds p order pos _)
  refine ⟨dst', coords', hok, by rw [Slice.length, hval, writes_length], hcl', fun k hk => ?_,
    fun t ht => ?_⟩
  · have hk' : k < phys.val.length := by rw [← Slice.length, hphys]; exact hk
    rw [hval, ← hidx k hk, hw.1 k hk', List.getElem?_eq_getElem hk']
  · rw [hval]
    exact hw.2 t (fun j hj h => ht j (by rw [← hphys]; exact hj) (by rw [← hidx j _, h]))

private lemma unpackRanks_spec (pos : ∀ a, 0 < p.globalShape a) (extra : ℕ)
    (inst : core.marker.Copy α) (blocks : Fin R → Slice α) (starts extents : Fin R → Slice Std.Usize)
    (axes shape : Slice Std.Usize)
    (hsl : ∀ r, (starts r).length = n + 1)
    (hs : ∀ r (a : Fin (n + 1)), ((starts r).val[a.val]!).val = (p.box (order r).val).lo a)
    (hel : ∀ r, (extents r).length = n + 1)
    (he : ∀ r (a : Fin (n + 1)), ((extents r).val[a.val]!).val = (p.box (order r).val).ext a)
    (hal : axes.length = n + 1) (ha : ∀ q : Fin (n + 1), (axes.val[q.val]!).val = (p.perm q).val)
    (hgl : shape.length = n + 1) (hg : ∀ a : Fin (n + 1), (shape.val[a.val]!).val = p.globalShape a)
    (hblocks : ∀ r, (blocks r).length = extra * localLen p order r)
    (rs : List (Fin R)) (hnd : rs.Nodup) (dst : Slice α) (coords : Slice Std.Usize)
    (hcl : coords.length = n + 1) (hdst : dst.length = extra * globalLen p) :
    ∃ dst' coords', rs.foldlM (fun (st : Slice α × Slice Std.Usize) r => do
        let (res, d, c) ← unpack_block inst st.1 (blocks r) (starts r) (extents r) axes shape st.2
        match res with
        | .Ok () => ok (d, c)
        | .Err _ => fail .panic) (dst, coords) = ok (dst', coords') ∧ dst'.length = dst.length ∧
      (∀ w : Physical p order extra, w.1 ∈ rs →
        dst'.val[unpackIndex p order w]? = (blocks w.1).val[w.2.val]?) ∧
      ∀ t, (∀ w : Physical p order extra, w.1 ∈ rs → unpackIndex p order w ≠ t) →
        dst'.val[t]? = dst.val[t]? := by
  induction rs generalizing dst coords with
  | nil => exact ⟨dst, coords, rfl, rfl, fun w hw => absurd hw (by simp), fun _ _ => rfl⟩
  | cons r rest ih =>
    obtain ⟨d1, c1, hok, hd1l, hc1l, hwr, hkeep⟩ := unpackIndex_final p order pos extra r inst dst
      (blocks r) (starts r) (extents r) axes shape coords (hsl r) (hs r) (hel r) (he r) hal ha hgl hg
      hcl (hblocks r) hdst
    obtain ⟨d2, c2, hok2, hd2l, hwr2, hkeep2⟩ := ih (List.nodup_cons.1 hnd).2 d1 c1 hc1l
      (by rw [hd1l, hdst])
    refine ⟨d2, c2, by simp [List.foldlM_cons, hok, hok2], by rw [hd2l, hd1l], fun w hw => ?_,
      fun t ht => ?_⟩
    · rcases List.mem_cons.1 hw with h | h
      · obtain ⟨r', k⟩ := w
        simp only at h
        subst h
        rw [hkeep2 _ (fun w' hw' he => (List.nodup_cons.1 hnd).1
          (by rw [unpackIndex_inj p order pos _ _ he] at hw'; exact hw')), hwr k.val k.isLt]
      · exact hwr2 w h
    · rw [hkeep2 t (fun w hw => ht w (List.mem_cons_of_mem _ hw)),
        hkeep t (fun k hk => ht ⟨r, ⟨k, hk⟩⟩ (List.mem_cons_self))]

/-- **`Collectives.Gather.unpack`** for `gather` (the root's buffer after its unpack loop):
`gather_layout`'s root loop runs `unpack_block` on every rank's block in rank order on one root
buffer of `extra * globalLen` entries (`unreachable!` on an `Err`). With each block's box (that of
`order r`), the loop gives `unpack` of the blocks' entries for every seed and any initial contents:
every slot is written. -/
theorem unpack_final (pos : ∀ a, 0 < p.globalShape a) (extra : ℕ) (seed : α)
    (inst : core.marker.Copy α) (blocks : Fin R → Slice α) (starts extents : Fin R → Slice Std.Usize)
    (axes shape : Slice Std.Usize)
    (hsl : ∀ r, (starts r).length = n + 1)
    (hs : ∀ r (a : Fin (n + 1)), ((starts r).val[a.val]!).val = (p.box (order r).val).lo a)
    (hel : ∀ r, (extents r).length = n + 1)
    (he : ∀ r (a : Fin (n + 1)), ((extents r).val[a.val]!).val = (p.box (order r).val).ext a)
    (hal : axes.length = n + 1) (ha : ∀ q : Fin (n + 1), (axes.val[q.val]!).val = (p.perm q).val)
    (hgl : shape.length = n + 1) (hg : ∀ a : Fin (n + 1), (shape.val[a.val]!).val = p.globalShape a)
    (hblocks : ∀ r, (blocks r).length = extra * localLen p order r)
    (dst : Slice α) (coords : Slice Std.Usize) (hcl : coords.length = n + 1)
    (hdst : dst.length = extra * globalLen p) :
    ∃ dst' coords', (List.finRange R).foldlM (fun (st : Slice α × Slice Std.Usize) r => do
        let (res, d, c) ← unpack_block inst st.1 (blocks r) (starts r) (extents r) axes shape st.2
        match res with
        | .Ok () => ok (d, c)
        | .Err _ => fail .panic) (dst, coords) = ok (dst', coords') ∧
      dst'.val = List.ofFn (unpack p order (fun w : Physical p order extra =>
        (blocks w.1).val.getD w.2.val seed) seed) := by
  obtain ⟨d, c, hok, hdl, hwr, -⟩ := unpackRanks_spec p order pos extra inst blocks starts extents
    axes shape hsl hs hel he hal ha hgl hg hblocks (List.finRange R) (List.nodup_finRange R) dst
    coords hcl hdst
  refine ⟨d, c, hok, List.ext_getElem? fun t => ?_⟩
  by_cases ht : t < extra * globalLen p
  · obtain ⟨w, hw, -⟩ := unpack_once p order pos ⟨t, ht⟩
    have hk : w.2.val < (blocks w.1).val.length := by
      rw [← Slice.length, hblocks]; exact w.2.isLt
    have hw' : unpackIndex p order w = t := hw
    simp only [List.getElem?_ofFn, ht, ↓reduceDIte]
    conv_lhs => rw [← hw']
    rw [hwr w (List.mem_finRange _), List.getElem?_eq_getElem hk]
    unfold unpack
    split
    · next h =>
      have e := congrArg (fun w : Physical p order extra => (blocks w.1).val.getD w.2.val seed)
        ((unpack_once p order pos ⟨t, ht⟩).unique h.choose_spec hw)
      simp only at e ⊢
      rw [e, List.getD_eq_getElem _ _ hk]
    · next h => exact absurd ⟨w, hw⟩ h
  · simp only [List.getElem?_ofFn, ht, ↓reduceDIte]
    rw [List.getElem?_eq_none]
    rw [← Slice.length, hdl, hdst]; omega

end Pencil

end PencilSpec.Impl.Array.Layout.GatherUnpack
