import Aeneas
import Mathlib.Tactic.Linarith

/-!
# Shared WP, scalar-width, slice, and list helpers for the refinement modules

Collects platform-width bounds (`usize`, `isize`, `u64`, `i32`, `i64`), Aeneas `WP`
combinators, slice contents and length comparisons, and list lemmas reused across the
refinement modules. It depends on `Aeneas` and `Mathlib` only.
-/

namespace PencilSpec.Impl.RefinementCommon

open Aeneas Aeneas.Std Result ControlFlow

/-! ## WP and control-flow combinators -/

lemma wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v => rw [hm] at h; exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k => rw [hm, WP.spec_vis] at h; exact False.elim h
  | div => rw [hm, WP.spec_div] at h; exact False.elim h

lemma wp_spec_to_exists2 {α β : Type} {m : Result (α × β)} {P : α → β → Prop}
    (h : m ⦃ v => P v.1 v.2 ⦄) : ∃ a b, m = ok (a, b) ∧ P a b := by
  obtain ⟨⟨a, b⟩, hm, hp⟩ := wp_spec_to_exists h
  exact ⟨a, b, hm, hp⟩

lemma eq_ok_of_spec {α : Type} {m : Result α} {x : α} (h : m ⦃ r => r = x ⦄) : m = ok x := by
  obtain ⟨v, hv, rfl⟩ := wp_spec_to_exists h
  exact hv

lemma lift_spec {α : Type} (x : α) : lift x ⦃ y => y = x ⦄ := by
  simp [lift, WP.spec_ok]

lemma lift_wp {α : Type} (x : α) : lift x ⦃ y => x = y ⦄ := by
  simp [lift, WP.spec_ok]

lemma ite_spec {α : Type} (c : Prop) [Decidable c] (a b : α) :
    (if c then ok a else ok b) ⦃ v => v = if c then a else b ⦄ := by
  split <;> simp [WP.spec_ok]

lemma ite_taken {α : Type} {c : Prop} [Decidable c] {a b : α} (h : c) :
    (if c then a else b) = a := by simp [h]

lemma ite_not_taken {α : Type} {c : Prop} [Decidable c] {a b : α} (h : ¬ c) :
    (if c then a else b) = b := by simp [h]

lemma loop_step {α β : Type} (body : α → Result (ControlFlow α β)) (x : α) (P : β → Prop)
    (h : body x ⦃ r => match r with | .done y => P y | .cont x' => loop body x' ⦃ P ⦄ ⦄) :
    loop body x ⦃ P ⦄ := by
  rw [loop]
  apply WP.spec_bind h
  intro r hr
  cases r with
  | cont x' => exact hr
  | done y => exact (WP.spec_ok y).2 hr

lemma checked_sub_cases {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : x.val < y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val - y.val → y.val ≤ x.val → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_sub x y)) k ⦃ P ⦄ := by
  have hc := Usize.checked_sub_bv_spec x y
  apply WP.spec_bind (lift_spec _)
  rintro o rfl
  cases ho : Usize.checked_sub x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1 hc.1

lemma checked_mul_cases {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : Usize.max < x.val * y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val * y.val → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_mul x y)) k ⦃ P ⦄ := by
  have hc := Usize.checked_mul_bv_spec x y
  apply WP.spec_bind (lift_spec _)
  rintro o rfl
  cases ho : Usize.checked_mul x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1

lemma checked_add_cases {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : Usize.max < x.val + y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val + y.val → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_add x y)) k ⦃ P ⦄ := by
  have hc := Usize.checked_add_bv_spec x y
  apply WP.spec_bind (lift_spec _)
  rintro o rfl
  cases ho : Usize.checked_add x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1

lemma wp_bind_ok {α β : Type} {m : Result α} {v : α} {k : α → Result β} {P : β → Prop}
    (hm : m = ok v) (hk : k v ⦃ P ⦄) : Std.bind m k ⦃ P ⦄ := by
  rw [hm, bind_ok]; exact hk

lemma wp_if_slice_lt {α β : Type} {j : Std.Usize} {s : Slice α} {t e : Result β} {P : β → Prop}
    (ht : j < Slice.len s → j.val < s.length → t ⦃ P ⦄)
    (he : ¬ j < Slice.len s → s.length ≤ j.val → e ⦃ P ⦄) :
    (if j < Slice.len s then t else e) ⦃ P ⦄ := by
  by_cases h : j < Slice.len s
  · simp only [h, ↓reduceIte]; exact ht h (by simpa using h)
  · simp only [h, ↓reduceIte]; exact he h (Nat.le_of_not_lt (by simpa using h))

lemma wp_if_usize_lt {β : Type} {j n : Std.Usize} {t e : Result β} {P : β → Prop}
    (ht : j < n → j.val < n.val → t ⦃ P ⦄)
    (he : ¬ j < n → n.val ≤ j.val → e ⦃ P ⦄) :
    (if j < n then t else e) ⦃ P ⦄ := by
  by_cases h : j < n
  · simp only [h, ↓reduceIte]; exact ht h h
  · simp only [h, ↓reduceIte]; exact he h (Nat.le_of_not_lt h)

/-! ## Platform width and scalar-cast bounds -/

lemma usize_max_eq : Usize.max = 2 ^ System.Platform.numBits - 1 := by
  simp [Usize.max, Usize.numBits]

lemma usize_max_ge : 2 ^ 32 - 1 ≤ Usize.max := by
  rw [usize_max_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]
  | inr h => rw [h]; norm_num

lemma usize_max_le : Usize.max ≤ 2 ^ 64 - 1 := by
  rw [usize_max_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]

lemma usize_max_pos : 0 < Usize.max := by have := usize_max_ge; omega

lemma usize_max_gt_i32_max : 2147483647 < Usize.max := by have := usize_max_ge; omega

lemma usize_val_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  rw [usize_max_eq]
  omega

lemma checked_mul_cases' {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : Usize.max < x.val * y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val * y.val → x.val * y.val ≤ Usize.max → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_mul x y)) k ⦃ P ⦄ :=
  checked_mul_cases x y k P hn fun z hz => hs z hz (hz ▸ usize_val_le_max z)

lemma checked_add_cases' {β : Type} (x y : Std.Usize) (k : Option Std.Usize → Result β)
    (P : β → Prop) (hn : Usize.max < x.val + y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.Usize, z.val = x.val + y.val → x.val + y.val ≤ Usize.max → k (some z) ⦃ P ⦄) :
    Std.bind (lift (Usize.checked_add x y)) k ⦃ P ⦄ :=
  checked_add_cases x y k P hn fun z hz => hs z hz (hz ▸ usize_val_le_max z)

lemma usize_lt_two_pow_64 (x : Std.Usize) : x.val < 2 ^ 64 := by
  have := usize_val_le_max x; have := usize_max_le; omega

lemma u64_max_eq : U64.max = 2 ^ 64 - 1 := by simp [U64.max, U64.numBits]

lemma u64_max_pos : 0 < U64.max := by rw [u64_max_eq]; norm_num

lemma u64_val_le (x : Std.U64) : x.val ≤ 2 ^ 64 - 1 := by
  have h : x.val < 2 ^ 64 := by simpa using x.hBounds
  omega

lemma u64_val_le_max (x : Std.U64) : x.val ≤ U64.max := by
  rw [u64_max_eq]; exact u64_val_le x

lemma usize_val_le_u64_max (x : Std.Usize) : x.val ≤ U64.max := by
  rw [u64_max_eq]; have := usize_lt_two_pow_64 x; omega

lemma usize_val_le_u128_max (x : Std.Usize) : x.val ≤ UScalar.max .U128 := by
  have h := usize_val_le_u64_max x
  simp only [UScalar.max, U64.max, U64.numBits, UScalarTy.U64_numBits_eq,
    UScalarTy.U128_numBits_eq] at h ⊢
  omega

lemma usize_val_le_i128_max (x : Std.Usize) : (x.val : ℤ) ≤ IScalar.max .I128 := by
  have h := usize_val_le_u64_max x
  simp only [IScalar.max, U64.max, U64.numBits, UScalarTy.U64_numBits_eq,
    IScalarTy.I128_numBits_eq] at h ⊢
  omega

lemma usize_mul_le_u128_max (a b : ℕ) (ha : a ≤ U64.max) (hb : b ≤ U64.max) :
    a * b ≤ U128.max := by
  have hmul : a * b ≤ U64.max * U64.max := Nat.mul_le_mul ha hb
  have hbound : U64.max * U64.max ≤ U128.max := by
    simp only [U64.max, U128.max, U64.numBits, U128.numBits]
    norm_num
  exact le_trans hmul hbound

lemma cast_u64_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  exact Nat.mod_eq_of_lt (by simpa using usize_lt_two_pow_64 x)

lemma cast_to_usize_val (x : Std.U64) (h : x.val ≤ Usize.max) :
    (UScalar.cast .Usize x).val = x.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have := Nat.one_le_two_pow (n := System.Platform.numBits)
  rw [usize_max_eq] at h
  simp; omega

lemma i64_max_val : (IScalar.hcast .U64 core.num.I64.MAX).val = 2 ^ 63 - 1 := by
  simp [core.num.I64.MAX, I64.rMax]

lemma i32_max_le_usize : I32.max ≤ (Usize.max : ℤ) := by
  have := usize_max_ge; rw [I32.max_eq]; omega

lemma hcast_i32_usize_int (c : Std.I32) (hc : 0 ≤ c.val) :
    ((IScalar.hcast .Usize c : Std.Usize).val : ℤ) = c.val := by
  have h := IScalar.hcast_inBounds_spec (tgt_ty := .Usize) c
    ⟨hc, by have := c.hBounds; have := usize_max_ge; rw [UScalar.max_USize_eq]; scalar_tac⟩
  simpa [lift, WP.spec_ok] using h

lemma hcast_i32_usize (c : Std.I32) (hc : 0 ≤ c.val) :
    (IScalar.hcast .Usize c : Std.Usize).val = c.val.toNat := by
  have := hcast_i32_usize_int c hc; omega

lemma i32_max_usize : (IScalar.hcast .Usize core.num.I32.MAX : Std.Usize).val = 2147483647 := by
  have h := hcast_i32_usize_int core.num.I32.MAX (by simp [core.num.I32.MAX, I32.rMax])
  have h2 : ((IScalar.hcast .Usize core.num.I32.MAX : Std.Usize).val : ℤ) = 2147483647 := by
    rw [h]; simp [core.num.I32.MAX, I32.rMax]
  omega

lemma hcast_i32_max_int : ((IScalar.hcast .Usize core.num.I32.MAX : Std.Usize).val : ℤ) = I32.max := by
  rw [i32_max_usize, I32.max_eq]; norm_num

lemma hcast_usize_i32_int (x : Std.Usize) (hx : (x.val : ℤ) ≤ I32.max) :
    (UScalar.hcast .I32 x : Std.I32).val = x.val := by
  have h := UScalar.hcast_inBounds_spec (tgt_ty := .I32) x (by simpa using hx)
  simpa [lift, WP.spec_ok] using h

lemma hcast_usize_i32 (x : Std.Usize) (hx : x.val ≤ 2147483647) :
    (UScalar.hcast .I32 x : Std.I32).val = x.val :=
  hcast_usize_i32_int x (by rw [I32.max_eq]; omega)

lemma isize_max_lt_usize_max : Isize.max < (Usize.max : ℤ) := by
  simp only [Isize.max, Usize.max, Isize.numBits, Usize.numBits, IScalarTy.Isize_numBits_eq,
    UScalarTy.Usize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]; norm_num

lemma isize_max_nonneg : (0 : ℤ) ≤ Isize.max := by
  simp only [Isize.max, Isize.numBits, IScalarTy.Isize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]; norm_num

lemma isize_max_toNat_le_usize_max : Isize.max.toNat ≤ Usize.max := by
  have := isize_max_nonneg; have := isize_max_lt_usize_max; omega

lemma hcast_isize_usize (x : Std.Isize) (hx : 0 ≤ x.val) :
    ((IScalar.hcast .Usize x : Std.Usize).val : ℤ) = x.val := by
  have h := IScalar.hcast_inBounds_spec (tgt_ty := .Usize) x
    ⟨hx, by have := x.hBounds; have := isize_max_lt_usize_max; scalar_tac⟩
  simpa [lift, WP.spec_ok] using h

lemma hcast_isize_max :
    ((IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val : ℤ) = Isize.max := by
  rw [hcast_isize_usize _ (by simpa [core.num.Isize.MAX] using isize_max_nonneg)]
  simp [core.num.Isize.MAX]

lemma hcast_isize_max_toNat :
    (IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val = Isize.max.toNat := by
  have := hcast_isize_max; have := isize_max_nonneg; omega

lemma hcast_usize_isize (x : Std.Usize) (hx : (x.val : ℤ) ≤ Isize.max) :
    (UScalar.hcast .Isize x : Std.Isize).val = x.val := by
  have h := UScalar.hcast_inBounds_spec (tgt_ty := .Isize) x (by rw [IScalar.max_ISize_eq]; exact hx)
  simpa [lift, WP.spec_ok] using h

/-! ## Scalar equality and slice comparisons -/

lemma usize_eq_zero_iff (x : Std.Usize) : x = 0#usize ↔ x.val = 0 :=
  ⟨fun h => by subst h; rfl, fun h => UScalar.eq_of_val_eq (by simpa using h)⟩

lemma u64_eq_zero_iff (x : Std.U64) : x = 0#u64 ↔ x.val = 0 :=
  ⟨fun h => by subst h; rfl, fun h => UScalar.eq_of_val_eq (by simpa using h)⟩

lemma u64_eq_iff (x y : Std.U64) : x = y ↔ x.val = y.val :=
  ⟨fun h => h ▸ rfl, fun h => UScalar.eq_of_val_eq h⟩

lemma usize_bne_iff (x y : Std.Usize) : (x != y) = true ↔ x.val ≠ y.val := by
  rw [bne_iff_ne, ne_eq, UScalar.eq_equiv]

lemma u64_bne_iff (x y : Std.U64) : (x != y) = true ↔ x.val ≠ y.val := by
  rw [bne_iff_ne, ne_eq, UScalar.eq_equiv]

lemma usize_bne_true {x y : Std.Usize} (h : x.val ≠ y.val) : (x != y) = true :=
  (usize_bne_iff x y).2 h

lemma usize_bne_false {x y : Std.Usize} (h : x.val = y.val) : (x != y) = false := by
  have e : x = y := UScalar.eq_of_val_eq h
  simp [e]

lemma slice_len_le_max {α : Type} (s : Slice α) : s.length ≤ Usize.max :=
  Slice.length_ineq s

lemma slice_len_eq_iff {α β : Type} (a : Slice α) (b : Slice β) :
    Slice.len a = Slice.len b ↔ a.length = b.length :=
  ⟨fun h => by simpa using congrArg UScalar.val h, fun h => UScalar.eq_of_val_eq (by simpa using h)⟩

lemma slice_len_bne_iff {α β : Type} (a : Slice α) (b : Slice β) :
    (Slice.len a != Slice.len b) = true ↔ a.length ≠ b.length := by
  rw [bne_iff_ne, ne_eq, slice_len_eq_iff]

lemma slice_len_ne_true {α β : Type} {a : Slice α} {b : Slice β} (h : a.length ≠ b.length) :
    (Slice.len a != Slice.len b) = true :=
  (slice_len_bne_iff a b).2 h

lemma slice_len_eq_false {α β : Type} {a : Slice α} {b : Slice β} (h : a.length = b.length) :
    (Slice.len a != Slice.len b) = false := by
  rw [(slice_len_eq_iff a b).2 h]; simp

lemma lt_slice_len_iff {α : Type} (i : Std.Usize) (s : Slice α) :
    i < Slice.len s ↔ i.val < s.length := by simp

lemma add_one_val_spec (i : Std.Usize) (hi : i.val < Usize.max) :
    (i + 1#usize) ⦃ j => j.val = i.val + 1 ⦄ :=
  WP.spec_mono (Usize.add_spec (by simp; omega)) (fun _ hj => by simpa using hj)

lemma add_one_spec {α : Type} (s : Slice α) (i : Std.Usize) (hi : i.val < s.length) :
    (i + 1#usize) ⦃ j => j.val = i.val + 1 ⦄ :=
  add_one_val_spec i (lt_of_lt_of_le hi (Slice.length_ineq s))

lemma slice_index_ok {α : Type} (v : Slice α) (i : Std.Usize) (h : i.val < v.length) :
    Slice.index_usize v i = ok (v.val[i.val]'h) := by
  obtain ⟨x, hx, rfl⟩ := wp_spec_to_exists (Slice.index_usize_spec v i h)
  exact hx

lemma slice_update_ok {α : Type} (v : Slice α) (i : Std.Usize) (x : α) (h : i.val < v.length) :
    Slice.update v i x = ok (v.set i x) := by
  obtain ⟨y, hy, rfl⟩ := wp_spec_to_exists (Slice.update_spec v i x h)
  exact hy

/-! ## List helpers -/

lemma getElem!_set_eq {α : Type} [Inhabited α] (l : List α) (i j : ℕ) (x : α)
    (hi : i < l.length) : (l.set i x)[j]! = if i = j then x else l[j]! := by
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_set, hi, ↓reduceIte]
  split <;> rfl

lemma getElem_eq_getElem! {α : Type} [Inhabited α] (l : List α) (i : ℕ) (h : i < l.length) :
    l[i] = l[i]! := by simp [getElem!_pos l i h]

lemma prod_take_le_of_no_zero (l : List ℕ) (h : 0 ∉ l) (k : ℕ) : (l.take k).prod ≤ l.prod := by
  rw [← List.prod_take_mul_prod_drop l k]
  exact Nat.le_mul_of_pos_right _
    (List.prod_pos fun a ha => Nat.pos_of_ne_zero fun h0 => h (h0 ▸ List.mem_of_mem_drop ha))

lemma list_take_set (l : List ℕ) (k x : ℕ) (hk : k < l.length) :
    (l.set k x).take (k + 1) = l.take k ++ [x] := by
  simp [List.take_add_one, hk, List.take_set, List.set_eq_of_length_le]

lemma list_take_succ (l : List ℕ) (j : ℕ) (hj : j < l.length) :
    l.take (j + 1) = l.take j ++ [l[j]] := by
  rw [List.take_add_one, List.getElem?_eq_getElem hj]; rfl

lemma list_set_step (E O : List ℕ) (j x : ℕ) (hj : j < E.length) (hO : j < O.length)
    (hx : x = E[j]) : (E.take j ++ O.drop j).set j x = E.take (j + 1) ++ O.drop (j + 1) := by
  rw [List.set_append_right _ _ (by simp), List.drop_eq_getElem_cons hO, List.length_take,
    Nat.min_eq_left hj.le, Nat.sub_self, List.set_cons_zero, hx, List.take_add_one,
    List.getElem?_eq_getElem hj]
  simp only [Option.toList_some, List.append_assoc, List.singleton_append]

lemma list_ofFn_get! {N : ℕ} (f : Fin N → ℕ) (i : ℕ) (hi : i < N) :
    (List.ofFn f)[i]! = f ⟨i, hi⟩ := by
  rw [getElem!_pos (List.ofFn f) i (by simpa using hi), List.getElem_ofFn]

lemma list_ofFn_get_fin {α : Type} [Inhabited α] {N : ℕ} (f : Fin N → α) (a : Fin N) :
    (List.ofFn f)[a.val]! = f a := by
  rw [getElem!_pos (List.ofFn f) a.val (by simp), List.getElem_ofFn]

lemma slice_map_get! {α β : Type} [Inhabited β] (s : Slice α) (f : α → β) (i : ℕ)
    (hi : i < s.length) : (s.val.map f)[i]! = f (s.val[i]'hi) := by
  simp [Slice.length] at hi; simp [hi]

lemma slice_map_drop {α β : Type} (s : Slice α) (f : α → β) (j : ℕ) (hj : j < s.length) :
    (s.val.map f).drop j = f (s.val[j]'hj) :: (s.val.map f).drop (j + 1) := by
  rw [List.drop_eq_getElem_cons (by simpa [Slice.length] using hj), List.getElem_map]

lemma slice_map_set {α β : Type} (s : Slice α) (f : α → β) (j : Std.Usize) (x : α) :
    (s.set j x).val.map f = (s.val.map f).set j.val (f x) := by
  simp [List.map_set]

lemma slice_map_take_succ {α β : Type} (s : Slice α) (f : α → β) (j : ℕ) (hj : j < s.length) :
    (s.val.map f).take (j + 1) = (s.val.map f).take j ++ [f (s.val[j]'hj)] := by
  rw [List.take_add_one, List.getElem?_eq_getElem (by simpa [Slice.length] using hj),
    List.getElem_map]; rfl

lemma slice_take_eq_self {α : Type} (s : Slice α) {n : ℕ} (h : s.length ≤ n) :
    s.val.take n = s.val := List.take_of_length_le h

lemma slice_map_take_eq_self {α β : Type} (s : Slice α) (f : α → β) {n : ℕ} (h : s.length ≤ n) :
    (s.val.map f).take n = s.val.map f := List.take_of_length_le (by simpa [Slice.length] using h)

/-! ## Slice contents as lists of numbers -/

/-- The natural-number contents of a `usize` slice. -/
def vals (s : Slice Std.Usize) : List ℕ := s.val.map (·.val)

/-- The integer contents of an `i32` slice. -/
def ivals (s : Slice Std.I32) : List ℤ := s.val.map (·.val)

@[simp] lemma vals_length (s : Slice Std.Usize) : (vals s).length = s.length := by simp [vals]

@[simp] lemma ivals_length (s : Slice Std.I32) : (ivals s).length = s.length := by simp [ivals]

lemma vals_get (s : Slice Std.Usize) (i : ℕ) (hi : i < s.length) :
    (vals s)[i]! = (s.val[i]'hi).val := slice_map_get! s (·.val) i hi

lemma vals_getElem (s : Slice Std.Usize) (i : ℕ) (hi : i < (vals s).length) :
    (vals s)[i] = (s.val[i]'(by simpa using hi)).val := by simp [vals]

lemma vals_getD (s : Slice Std.Usize) (i : ℕ) (hi : i < s.length) :
    (vals s).getD i 0 = (s.val[i]'hi).val := by simp [vals, hi]

lemma ivals_get (s : Slice Std.I32) (i : ℕ) (hi : i < s.length) :
    (ivals s)[i]! = (s.val[i]'hi).val := slice_map_get! s (·.val) i hi

lemma vals_drop (s : Slice Std.Usize) (j : ℕ) (hj : j < s.length) :
    (vals s).drop j = (s.val[j]'hj).val :: (vals s).drop (j + 1) := slice_map_drop s (·.val) j hj

lemma vals_take_succ (s : Slice Std.Usize) (j : ℕ) (hj : j < s.length) :
    (vals s).take (j + 1) = (vals s).take j ++ [(s.val[j]'hj).val] :=
  slice_map_take_succ s (·.val) j hj

lemma vals_take_eq_self (s : Slice Std.Usize) {n : ℕ} (h : s.length ≤ n) :
    (vals s).take n = vals s := slice_map_take_eq_self s (·.val) h

lemma vals_set (s : Slice Std.Usize) (j x : Std.Usize) :
    vals (s.set j x) = (vals s).set j.val x.val := slice_map_set s (·.val) j x

lemma ivals_set (s : Slice Std.I32) (j : Std.Usize) (x : Std.I32) :
    ivals (s.set j x) = (ivals s).set j.val x.val := slice_map_set s (·.val) j x

/-! ## Tactics for extracted loops -/

scoped macro "wp_bind" h:term "as" p:(colGt rintroPat)* : tactic =>
  `(tactic| (apply WP.spec_bind $h; rintro $p*))

scoped macro "wp_bind" h:term "=>" xs:(colGt term:max)* : tactic =>
  `(tactic| (apply WP.spec_bind $h; intro $xs*))

scoped macro "wp_try_ok" u:term : tactic =>
  `(tactic| (
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec $u)
    intro cf hcf; subst hcf; try dsimp only))

scoped macro "wp_try_err" ty:term:max errTy:term:max e:term:max : tactic =>
  `(tactic| (
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec $e)
    intro cf hcf; subst hcf
    try dsimp only
    apply WP.spec_bind
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        $ty (core.convert.FromSame $errTy) $e $e (Eq.refl _))
    intro r1 hr1; subst hr1))

scoped macro "wp_try_err_ok" ty:term:max errTy:term:max e:term:max : tactic =>
  `(tactic| (wp_try_err $ty $errTy $e; apply (WP.spec_ok _).2))

scoped macro "wp_try_err_mono" ty:term:max errTy:term:max e:term:max : tactic =>
  `(tactic| (
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec $e)
    intro cf hcf; subst hcf
    try dsimp only
    apply WP.spec_mono
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        $ty (core.convert.FromSame $errTy) $e $e (Eq.refl _))
    intro r1 hr1; subst hr1))

scoped macro "wp_checked_mul" hn:ident "|" z:ident hz:ident : tactic =>
  `(tactic| refine checked_mul_cases _ _ _ _ (fun $hn => ?_) (fun $z $hz => ?_))

scoped macro "wp_checked_mul'" hn:ident "|" z:ident hz:ident hle:ident : tactic =>
  `(tactic| refine checked_mul_cases' _ _ _ _ (fun $hn => ?_) (fun $z $hz $hle => ?_))

scoped macro "wp_checked_add" hn:ident "|" z:ident hz:ident : tactic =>
  `(tactic| refine checked_add_cases _ _ _ _ (fun $hn => ?_) (fun $z $hz => ?_))

scoped macro "wp_checked_add'" hn:ident "|" z:ident hz:ident hle:ident : tactic =>
  `(tactic| refine checked_add_cases' _ _ _ _ (fun $hn => ?_) (fun $z $hz $hle => ?_))

scoped macro "wp_checked_sub" hn:ident "|" z:ident hz:ident hle:ident : tactic =>
  `(tactic| refine checked_sub_cases _ _ _ _ (fun $hn => ?_) (fun $z $hz $hle => ?_))

scoped macro "wp_add_one" i:term:max "as" j:ident hj:ident : tactic =>
  `(tactic| wp_bind (add_one_val_spec $i (by first | omega | (simp only [Slice.length] at *; omega))) => $j $hj)

scoped macro "wp_add_one_slice" s:term:max i:term:max h:term:max "as" j:ident hj:ident : tactic =>
  `(tactic| wp_bind (add_one_spec $s $i $h) => $j $hj)

scoped macro "wp_loop" ids:ident+ "measure" m:term "inv" inv:term : tactic =>
  `(tactic| (unfold $ids*; apply loop.spec_decr_nat (measure := $m) (inv := $inv)))

scoped macro "wp_if_lt" hlt:ident hlt':ident "|" hge:ident : tactic =>
  `(tactic| refine wp_if_slice_lt (fun $hlt $hlt' => ?_) (fun $hlt $hge => ?_))

scoped macro "wp_if_ult" hlt:ident hlt':ident "|" hge:ident : tactic =>
  `(tactic| refine wp_if_usize_lt (fun $hlt $hlt' => ?_) (fun $hlt $hge => ?_))

scoped macro "wp_ok" t:(colGt term) : tactic => `(tactic| (apply (WP.spec_ok _).2; (try dsimp only); exact $t))
scoped macro "wp_ok" : tactic => `(tactic| (apply (WP.spec_ok _).2; try dsimp only))

lemma set_append_drop {α : Type} (acc l : List α) (x : α) (h : acc.length < l.length) :
    (acc ++ l.drop acc.length).set acc.length x = acc ++ x :: l.drop (acc.length + 1) := by
  rw [List.set_append_right _ _ (le_refl _), Nat.sub_self, List.drop_eq_getElem_cons h]; rfl

lemma slice_map_drop_eq_nil {α β : Type} (s : Slice α) (f : α → β) {n : ℕ} (h : s.length ≤ n) :
    (s.val.map f).drop n = [] := List.drop_of_length_le (by simpa [Slice.length] using h)

lemma bmod_small_pow (n x : ℕ) (hx : 2 * x < 2 ^ n) : (x : ℤ).bmod (2 ^ n) = x := by
  have hlt : (x : ℤ) < ((2 ^ n : ℕ) : ℤ) := by exact_mod_cast (show x < 2 ^ n by omega)
  rw [Int.bmod_def, Int.emod_eq_of_lt (by omega) hlt]
  split_ifs <;> omega

lemma cast_u64_usize_max : (UScalar.cast .U64 core.num.Usize.MAX).val = Usize.max := by
  rw [cast_u64_val]; rfl

lemma mod_usize_pow (x : ℕ) (h : x ≤ Usize.max) : x % 2 ^ System.Platform.numBits = x := by
  have := Nat.one_le_two_pow (n := System.Platform.numBits)
  rw [usize_max_eq] at h; exact Nat.mod_eq_of_lt (by omega)

lemma usize_eq_iff (x y : Std.Usize) : x = y ↔ x.val = y.val :=
  ⟨fun h => h ▸ rfl, fun h => UScalar.eq_of_val_eq h⟩

lemma u64_bne_true {x y : Std.U64} (h : x.val ≠ y.val) : (x != y) = true :=
  (u64_bne_iff x y).2 h

lemma u64_bne_false {x y : Std.U64} (h : x.val = y.val) : (x != y) = false := by
  simp [(u64_eq_iff x y).2 h]

lemma u64_checked_mul_cases {β : Type} (x y : Std.U64) (k : Option Std.U64 → Result β)
    (P : β → Prop) (hn : U64.max < x.val * y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.U64, z.val = x.val * y.val → x.val * y.val ≤ U64.max → k (some z) ⦃ P ⦄) :
    Std.bind (lift (U64.checked_mul x y)) k ⦃ P ⦄ := by
  have hc := U64.checked_mul_bv_spec x y
  apply WP.spec_bind (lift_spec _); rintro o rfl
  cases ho : U64.checked_mul x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1 hc.1

lemma u64_checked_add_cases {β : Type} (x y : Std.U64) (k : Option Std.U64 → Result β)
    (P : β → Prop) (hn : U64.max < x.val + y.val → k none ⦃ P ⦄)
    (hs : ∀ z : Std.U64, z.val = x.val + y.val → x.val + y.val ≤ U64.max → k (some z) ⦃ P ⦄) :
    Std.bind (lift (U64.checked_add x y)) k ⦃ P ⦄ := by
  have hc := U64.checked_add_bv_spec x y
  apply WP.spec_bind (lift_spec _); rintro o rfl
  cases ho : U64.checked_add x y with
  | none => rw [ho] at hc; exact hn hc
  | some z => rw [ho] at hc; exact hs z hc.2.1 hc.1

scoped macro "wp_u64_checked_mul" hn:ident "|" z:ident hz:ident hle:ident : tactic =>
  `(tactic| refine u64_checked_mul_cases _ _ _ _ (fun $hn => ?_) (fun $z $hz $hle => ?_))

scoped macro "wp_u64_checked_add" hn:ident "|" z:ident hz:ident hle:ident : tactic =>
  `(tactic| refine u64_checked_add_cases _ _ _ _ (fun $hn => ?_) (fun $z $hz $hle => ?_))

scoped macro "wp_if_lt" hlt:ident "|" hge:ident : tactic =>
  `(tactic| refine wp_if_slice_lt (fun _ $hlt => ?_) (fun _ $hge => ?_))

scoped macro "wp_if_ult" hlt:ident "|" hge:ident : tactic =>
  `(tactic| refine wp_if_usize_lt (fun _ $hlt => ?_) (fun _ $hge => ?_))

scoped macro "wp_idx" s:term:max i:term:max "as" x:rintroPat hx:rintroPat : tactic =>
  `(tactic| wp_bind (Slice.index_usize_spec $s $i (by first | assumption | (simp only [Slice.length] at *; omega))) as $x $hx)

scoped macro "wp_idx_mut" s:term:max i:term:max "as" x:rintroPat hx:rintroPat : tactic =>
  `(tactic| wp_bind (Slice.index_mut_usize_spec $s $i (by first | assumption | (simp only [Slice.length] at *; omega))) as $x $hx)

scoped macro "wp_upd" s:term:max i:term:max v:term:max "as" y:rintroPat hy:rintroPat : tactic =>
  `(tactic| wp_bind (Slice.update_spec $s $i $v (by first | assumption | (simp only [Slice.length] at *; omega))) as $y $hy)

scoped macro "wp_step_i" s:term:max i:term:max "as" j:ident hj:ident : tactic =>
  `(tactic| wp_bind (add_one_spec $s $i (by first | assumption | (simp only [Slice.length] at *; omega))) => $j $hj)

scoped macro "wp_slice_loop'" ids:ident+ "body" bodyId:ident
    "measure" m:term:max "inv" iv:term:max "as" p:rintroPat+ "if" hlt:ident "|" hge:ident : tactic =>
  `(tactic| (
    wp_loop $ids* measure $m inv $iv
    on_goal 1 => (rintro $p*; (try dsimp only at *); unfold $bodyId; wp_if_lt $hlt | $hge)))

scoped macro "wp_usize_loop" ids:ident+ "body" bodyId:ident
    "measure" m:term:max "inv" iv:term:max "as" p:rintroPat+ "if" hlt:ident "|" hge:ident : tactic =>
  `(tactic| (
    wp_loop $ids* measure $m inv $iv
    on_goal 1 => (rintro $p*; (try dsimp only at *); unfold $bodyId; wp_if_ult $hlt | $hge)))

scoped macro "wp_slice_loop" ids:ident+ "body" bodyId:ident
    "measure" m:term:max "inv" iv:term:max "as" p:rintroPat+ "if" hlt:ident "|" hge:ident : tactic =>
  `(tactic| (
    wp_slice_loop' $ids* body $bodyId measure $m inv $iv as $p* if $hlt | $hge
    on_goal 3 => first | rfl | simp | refine ⟨by simp, by simp⟩ | refine ⟨by simp, by simp, by simp⟩))

scoped macro "kernel_result_finish" "[" sims:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (subst_vars; split_ifs <;> simp_all [$sims,*] <;>
    first | omega | scalar_tac | exact mod_usize_pow _ (by omega)))

end PencilSpec.Impl.RefinementCommon
