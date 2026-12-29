import Aeneas
import PencilSpec.Spec.Array.ArrayOps
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.RegionWalk.Core
import PencilSpec.Algorithm.Array.ArrayOps.Pointwise
import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Algorithm.Array.ArrayOps.Norms
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon

/-! Refinement of the index kernels of `layout_kernel.rs`.
- `advance_memory_indices`: `advanceMemoryIndices` and the zero-stride `advanceOuter`; every `Err`
  leaves the indices unchanged.
- `validate_extents`: `Spec.Array.ArrayOps.extentError`.
- `broadcast_linear_index`: `broadcastLinearRust`, in bounds for the input.
- `grid_step` with `advance_memory_indices`: the state step of `LocalGridIter::next`, which is
  `GridAndGuards.iterStep` on every iterator state that `LocalGrid::iter` can reach. -/
namespace PencilSpec.Impl.Array.Layout.IndexWalk

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Algorithm.Array.ArrayLayout
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon

/-! ## `advance_memory_indices` -/

private def ami_good (shape idx : Slice Std.Usize) (b : ℕ) : Prop :=
  0 < (vals shape).getD b 0 ∧ (vals idx).getD b 0 + 1 = (vals shape).getD b 0

private def ami_carry_post (shape idx : Slice Std.Usize) :
    core.result.Result Std.Usize LayoutKernelError → Prop
  | .Ok p => p.val ≤ shape.length ∧ (∀ b < p.val, ami_good shape idx b) ∧
      (p.val < shape.length →
        0 < (vals shape).getD p.val 0 ∧ (vals idx).getD p.val 0 + 1 < (vals shape).getD p.val 0)
  | .Err e => ∃ a < shape.length, (∀ b < a, ami_good shape idx b) ∧
      (((vals shape).getD a 0 = 0 ∧ e = .ZeroExtent) ∨
       (0 < (vals shape).getD a 0 ∧ (vals shape).getD a 0 ≤ (vals idx).getD a 0 ∧
        ∃ axis index extent : Std.Usize, axis.val = a ∧
          index.val = (vals idx).getD a 0 ∧ extent.val = (vals shape).getD a 0 ∧
          e = .IndexOutOfBounds axis index extent))

private lemma ami_carry_spec (shape idx : Slice Std.Usize) (hlen : shape.length = idx.length) :
    carry_position shape idx ⦃ ami_carry_post shape idx ⦄ := by
  wp_slice_loop carry_position carry_position_loop body carry_position_loop.body
    measure (fun j : Std.Usize => shape.length - j.val)
    inv (fun j : Std.Usize => j.val ≤ shape.length ∧ ∀ b < j.val, ami_good shape idx b)
    as j ⟨hj, hgood⟩ if hlt' | hge
  · wp_idx shape j as x rfl
    wp_idx idx j as y rfl
    have hS := vals_getD shape j.val hlt'
    have hI := vals_getD idx j.val (by omega)
    by_cases hz : shape.val[j.val] = 0#usize
    · simp only [hz, ↓reduceIte]
      wp_ok ⟨j.val, hlt', hgood, Or.inl ⟨by rw [hS, hz]; rfl, rfl⟩⟩
    · have hz' : 0 < (shape.val[j.val]).val :=
        Nat.pos_of_ne_zero (by rwa [ne_eq, ← usize_eq_zero_iff])
      simp only [hz, ↓reduceIte]
      by_cases hge : idx.val[j.val] ≥ shape.val[j.val]
      · have hge' : (shape.val[j.val]).val ≤ (idx.val[j.val]).val := by simpa using hge
        simp only [hge, ↓reduceIte]
        wp_ok ⟨j.val, hlt', hgood, Or.inr ⟨by omega, by omega, _, _, _, rfl, hI.symm, hS.symm,
          rfl⟩⟩
      · have hlt2 : (idx.val[j.val]).val < (shape.val[j.val]).val := by simpa using hge
        simp only [hge, ↓reduceIte]
        wp_bind (Usize.sub_spec (y := 1#usize) (by simp; omega)) => m hm
        have hm' : m.val = (shape.val[j.val]).val - 1 := by simp at hm; exact hm.1
        by_cases hl : idx.val[j.val] < m
        · have hl' : (idx.val[j.val]).val < m.val := by simpa using hl
          simp only [hl, ↓reduceIte]; wp_ok ⟨by omega, hgood, fun _ => ⟨by omega, by omega⟩⟩
        · have hl' : m.val ≤ (idx.val[j.val]).val := by simpa using hl
          simp only [hl, ↓reduceIte]
          wp_add_one_slice shape j hlt' as j1 hj1'
          wp_ok
          refine ⟨⟨by omega, fun b hb => ?_⟩, by omega⟩
          rcases Nat.lt_or_ge b j.val with h | h
          · exact hgood b h
          · exact (show b = j.val by omega) ▸ ⟨by omega, by omega⟩
  · wp_ok ⟨hj, hgood, fun h => absurd h (by omega)⟩

private lemma ami_zero_prefix_spec (m : Slice Std.Usize) (e : Std.Usize) (he : e.val ≤ m.length) :
    zero_prefix m e ⦃ m' => m'.length = m.length ∧
      vals m' = (List.replicate m.length 0).take e.val ++ (vals m).drop e.val ⦄ := by
  wp_usize_loop zero_prefix zero_prefix_loop body zero_prefix_loop.body
    measure (fun st : Slice Std.Usize × Std.Usize => e.val - st.2.val)
    inv (fun st : Slice Std.Usize × Std.Usize => st.1.length = m.length ∧ st.2.val ≤ e.val ∧
      vals st.1 = (List.replicate m.length 0).take st.2.val ++ (vals m).drop st.2.val)
    as ⟨m1, j⟩ ⟨hl, hj, hv⟩ if hlt' | hge
  · wp_upd m1 j 0#usize as m2 rfl
    have := usize_val_le_max e
    wp_add_one j as j1 hj1'
    have hjm : j.val < m.length := by omega
    wp_ok ⟨⟨by simp [hl], by omega, by
      rw [vals_set, hv, hj1']
      exact list_set_step _ _ _ _ (by simpa using hjm) (by simpa using hjm) (by simp)⟩, by omega⟩
  · rw [show j.val = e.val by omega] at hv; wp_ok ⟨hl, hv⟩
  · exact ⟨rfl, by simp, by simp⟩

/-- List-level odometer step: bump the first coordinate that is not last, zero the ones before. -/
private def ami_odo : List ℕ → List ℕ → List ℕ
  | e :: es, c :: cs => if c + 1 < e then (c + 1) :: cs else 0 :: ami_odo es cs
  | _, _ => []

private lemma ami_odo_eq (S I : List ℕ) (h : S.length = I.length) (p : ℕ) (hp : p ≤ S.length)
    (hgood : ∀ b < p, I.getD b 0 + 1 = S.getD b 0)
    (hstop : p < S.length → I.getD p 0 + 1 < S.getD p 0) :
    ami_odo S I = (List.replicate S.length 0).take p ++
      (if p < S.length then I.set p (I.getD p 0 + 1) else I).drop p := by
  induction S generalizing I p with
  | nil => cases I with | nil => simp [ami_odo] | cons _ _ => simp at h
  | cons e es ih =>
    cases I with
    | nil => simp at h
    | cons c cs =>
      cases p with
      | zero => have := hstop (by simp); simp [ami_odo, show c + 1 < e by simpa using this]
      | succ q =>
        have h0 : c + 1 = e := by simpa using hgood 0 (by omega)
        have hq := ih cs (by simpa using h) q (by simpa using hp)
          (fun b hb => by simpa using hgood (b + 1) (by omega))
          (fun hb => by simpa using hstop (by simpa using hb))
        simp only [ami_odo, show ¬ c + 1 < e by omega, ↓reduceIte, hq, List.length_cons,
          List.replicate_succ, List.take_succ_cons, List.cons_append, List.getD_cons_succ]
        congr 1; split_ifs <;> first | rfl | omega

private lemma ami_outer (n : ℕ) (ext cur : Fin n → ℕ) :
    PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter n ext (fun _ => 0) ⟨cur, 0⟩ =
      ⟨fun a => (ami_odo (List.ofFn ext) (List.ofFn cur)).getD a 0, 0⟩ := by
  induction n with
  | zero => simp only [PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter]; congr 1; funext a; exact a.elim0
  | succ n ih =>
    simp only [PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter, List.ofFn_succ, ami_odo,
      mul_zero, Nat.sub_zero, Nat.add_zero]
    split_ifs with h <;> (try rw [ih]) <;> congr 1 <;> funext a <;>
      exact Fin.cases (by simp) (fun _ => by simp) a

private lemma ami_ofFn (L : List ℕ) (n : ℕ) (h : L.length = n) :
    List.ofFn (fun a : Fin n => L.getD a 0) = L := by
  subst h; apply List.ext_getElem <;> simp

private def ami_post (shape idx : Slice Std.Usize) :
    core.result.Result Bool LayoutKernelError × Slice Std.Usize → Prop
  | (.Ok w, idx') => ∃ p ≤ shape.length, (∀ b < p, ami_good shape idx b) ∧
      (p < shape.length →
        0 < (vals shape).getD p 0 ∧ (vals idx).getD p 0 + 1 < (vals shape).getD p 0) ∧
      (w = true ↔ p = shape.length) ∧ idx'.length = shape.length ∧
      vals idx' = (List.replicate shape.length 0).take p ++
        (if p < shape.length then (vals idx).set p ((vals idx).getD p 0 + 1)
         else vals idx).drop p
  | (.Err e, idx') => idx' = idx ∧ ami_carry_post shape idx (.Err e)

private lemma ws_len_eq' (p : Std.Usize) (a : Slice Std.Usize) :
    p = Slice.len a ↔ p.val = a.length :=
  ⟨fun h => by simp [h], fun h => UScalar.eq_of_val_eq (by simpa using h)⟩

private lemma ami_step_spec (shape idx : Slice Std.Usize) (h : shape.length = idx.length) :
    step_first_axis shape idx ⦃ b idx1 =>
      (b = true ∧ 0 < shape.length ∧ 0 < (vals shape).getD 0 0 ∧
        (vals idx).getD 0 0 + 1 < (vals shape).getD 0 0 ∧ idx1.length = idx.length ∧
        vals idx1 = (vals idx).set 0 ((vals idx).getD 0 0 + 1)) ∨
      (b = false ∧ idx1 = idx) ⦄ := by
  unfold step_first_axis
  wp_bind (core.slice.Slice.is_empty_spec shape) as b hb
  by_cases he : shape.length = 0
  · simp only [(Iff.of_eq hb).2 he, ↓reduceIte]; wp_ok (Or.inr ⟨rfl, rfl⟩)
  have hbf : b = false := by cases b <;> simp_all
  simp only [hbf, Bool.false_eq_true, ↓reduceIte]
  have h0s : 0 < shape.length := Nat.pos_of_ne_zero he
  have h0i : 0 < idx.length := h ▸ h0s
  have hS := vals_getD shape 0 h0s
  have hI := vals_getD idx 0 h0i
  wp_idx shape 0#usize as e rfl
  by_cases hz : shape.val[(0#usize : Std.Usize).val] = 0#usize
  · simp only [hz, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]; wp_ok (Or.inr ⟨rfl, rfl⟩)
  have hz_val : (shape.val[0]'h0s).val ≠ 0 := fun h0 => hz ((usize_eq_zero_iff _).2 h0)
  simp only [bne_iff_ne, ne_eq, hz, not_false_eq_true, ↓reduceIte]
  wp_idx idx 0#usize as x rfl
  wp_bind (Usize.sub_spec (x := shape.val[(0#usize : Std.Usize).val]) (y := 1#usize)
    (by simp; omega)) => e1 he1
  have he1' : e1.val = (shape.val[0]'h0s).val - 1 := by simpa using he1.1
  by_cases hl : idx.val[(0#usize : Std.Usize).val] < e1
  · have hl' : (idx.val[0]'h0i).val < (shape.val[0]'h0s).val - 1 := by
      have : (idx.val[(0#usize : Std.Usize).val]).val < e1.val := hl
      simpa [he1'] using this
    simp only [hl, ↓reduceIte]
    have := usize_val_le_max (shape.val[0]'h0s)
    wp_bind (Usize.add_spec (y := 1#usize) (by simp; omega)) => i2 hi2
    wp_upd idx 0#usize i2 as m rfl
    wp_ok (Or.inl ⟨rfl, h0s, by omega, by omega, by simp, by rw [vals_set, hI]; simp [hi2]⟩)
  · simp only [hl, ↓reduceIte]; wp_ok (Or.inr ⟨rfl, rfl⟩)

private lemma ami_spec (shape idx : Slice Std.Usize) :
    advance_memory_indices shape idx ⦃ r => (shape.length ≠ idx.length ∧
      r = (.Err .LengthMismatch, idx)) ∨ (shape.length = idx.length ∧ ami_post shape idx r) ⦄ := by
  unfold advance_memory_indices
  by_cases h : shape.length = idx.length
  · simp only [slice_len_eq_false h, Bool.false_eq_true, ↓reduceIte]
    wp_bind (ami_step_spec shape idx h) as ⟨b, idx1⟩ hb
    rcases hb with ⟨rfl, hpos, h0, hlt, hl1, hv1⟩ | ⟨rfl, hid⟩
    · wp_ok (Or.inr ⟨h, 0, Nat.zero_le _, fun b hb => absurd hb (Nat.not_lt_zero b),
        fun _ => ⟨h0, hlt⟩, by simp only [Bool.false_eq_true, false_iff]; omega,
        by omega, by simp [hv1, hpos]⟩)
    subst idx1
    wp_bind (ami_carry_spec shape idx h) => r hr
    cases r with
    | Ok p =>
      wp_try_ok p
      obtain ⟨hp, hgood, hstop⟩ := hr
      apply WP.spec_bind (Pₘ := fun m1 : Slice Std.Usize => m1.length = idx.length ∧
        vals m1 = if p.val < shape.length then
          (vals idx).set p.val ((vals idx).getD p.val 0 + 1) else vals idx)
      · wp_if_lt hpl hps | hge
        · have hpl' : p.val < idx.length := h ▸ hps
          wp_idx idx p as x rfl
          obtain ⟨_, hlt⟩ := hstop hps
          have hI := vals_getD idx p.val hpl'
          have := usize_val_le_max (shape.val[p.val]'hps)
          have hS := vals_getD shape p.val hps
          wp_bind (Usize.add_spec (y := 1#usize) (by simp; omega)) => i4 h4
          apply WP.spec_mono (Slice.update_spec idx p i4 hpl')
          rintro m rfl
          simp only [hps, ↓reduceIte]
          exact ⟨by simp, by rw [vals_set, hI]; congr 1⟩
        · wp_ok ⟨rfl, by simp [Nat.not_lt.2 hge]⟩
      · rintro m1 ⟨hl1, hv1⟩
        wp_bind (ami_zero_prefix_spec m1 p (by omega)) as m2 ⟨hl2, hv2⟩
        wp_ok (Or.inr ⟨h, p.val, hp, hgood, hstop,
          by rw [decide_eq_true_iff, ws_len_eq' p shape], by omega, by rw [hv2, hv1, hl1, ← h]⟩)
    | Err e =>
      wp_try_err_ok Bool LayoutKernelError e
      exact Or.inr ⟨h, rfl, hr⟩
  · simp only [slice_len_ne_true h, ↓reduceIte]; wp_ok (Or.inl ⟨h, rfl⟩)

/-- `advance_memory_indices` always returns `ok`. -/
theorem advance_memory_indices_total (shape idx : Slice Std.Usize) :
    ∃ r, advance_memory_indices shape idx = ok r :=
  let ⟨r, hr, _⟩ := wp_spec_to_exists (ami_spec shape idx); ⟨r, hr⟩

/-- Every error leaves `memory_indices` unchanged and comes from the first visited bad axis. -/
theorem advance_memory_indices_err (shape idx idx' : Slice Std.Usize) (e : LayoutKernelError)
    (h : advance_memory_indices shape idx = ok (.Err e, idx')) :
    idx' = idx ∧
      ((shape.length ≠ idx.length ∧ e = .LengthMismatch) ∨
       (shape.length = idx.length ∧ ∃ a < shape.length,
          (∀ b < a, 0 < (vals shape).getD b 0 ∧
            (vals idx).getD b 0 + 1 = (vals shape).getD b 0) ∧
          (((vals shape).getD a 0 = 0 ∧ e = .ZeroExtent) ∨
           (0 < (vals shape).getD a 0 ∧ (vals shape).getD a 0 ≤ (vals idx).getD a 0 ∧
            ∃ axis index extent : Std.Usize, axis.val = a ∧
              index.val = (vals idx).getD a 0 ∧ extent.val = (vals shape).getD a 0 ∧
              e = .IndexOutOfBounds axis index extent)))) := by
  obtain ⟨r, hr, hspec⟩ := wp_spec_to_exists (ami_spec shape idx)
  obtain rfl := Result.ok_injective (hr.symm.trans h)
  rcases hspec with ⟨hne, hres⟩ | ⟨heq, hidx, hpost⟩
  · cases hres
    exact ⟨rfl, Or.inl ⟨hne, rfl⟩⟩
  · exact ⟨hidx, Or.inr ⟨heq, hpost⟩⟩

/-- Valid odometer state: exact agreement with `Algorithm.Array.ArrayOps.GridAndGuards.advanceMemoryIndices` and the
zero-stride `Algorithm.Array.RegionWalk.Core.advanceOuter`; `wrapped` iff every coordinate was last. -/
theorem advance_memory_indices_refines_spec (shape idx : Slice Std.Usize)
    (hlen : shape.length = idx.length)
    (hvalid : ∀ a < shape.length,
      0 < (vals shape).getD a 0 ∧ (vals idx).getD a 0 < (vals shape).getD a 0) :
    ∃ (wrapped : Bool) (idx' : Slice Std.Usize),
      advance_memory_indices shape idx = ok (.Ok wrapped, idx') ∧
      idx'.length = shape.length ∧
      (fun a : Fin shape.length => (vals idx').getD a 0) =
        PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards.advanceMemoryIndices
          (fun a : Fin shape.length => (vals shape).getD a 0)
          (fun a : Fin shape.length => (vals idx).getD a 0) ∧
      PencilSpec.Algorithm.Array.RegionWalk.Core.advanceOuter shape.length
          (fun a : Fin shape.length => (vals shape).getD a 0) (fun _ => 0)
          ⟨fun a => (vals idx).getD a 0, 0⟩ =
        ⟨fun a => (vals idx').getD a 0, 0⟩ ∧
      (wrapped = true ↔
        ∀ a < shape.length, (vals idx).getD a 0 = (vals shape).getD a 0 - 1) := by
  obtain ⟨⟨res, idx'⟩, hr, hspec⟩ := wp_spec_to_exists (ami_spec shape idx)
  rcases hspec with ⟨hne, _⟩ | ⟨_, hpost⟩
  · exact absurd hlen hne
  cases res with
  | Err e =>
    obtain ⟨_, a, ha, _, hbad⟩ := hpost
    have := hvalid a ha
    rcases hbad with ⟨h0, _⟩ | ⟨_, hle, _⟩ <;> omega
  | Ok w =>
    obtain ⟨p, hp, hgood, hstop, hw, hl, hv⟩ := hpost
    have hodo : ami_odo (vals shape) (vals idx) = vals idx' := by
      rw [hv, ami_odo_eq _ _ (by simp [hlen]) p (by simpa using hp)
        (fun b hb => (hgood b hb).2) (fun hb => (hstop (by simpa using hb)).2), vals_length]
    have hout := ami_outer shape.length (fun a => (vals shape).getD a 0)
      (fun a => (vals idx).getD a 0)
    rw [ami_ofFn _ _ (vals_length _), ami_ofFn _ _ (by simp [hlen]), hodo] at hout
    refine ⟨w, idx', hr, hl, ?_, hout, ?_⟩
    · rw [PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards.advanceMemoryIndices, hout]
    · rw [hw]
      constructor
      · intro hpn a ha
        have := (hgood a (by omega)).2
        omega
      · intro hall
        by_contra hpn
        have hlt : p < shape.length := by omega
        have := hall p hlt
        have := hstop hlt
        omega

/-! ## `validate_extents` -/

private def ve_step : (ℕ × ℕ) × ℕ → Option PencilSpec.Spec.Array.ArrayOps.PointwiseError :=
  fun ((i, o), axis) => if i = o ∨ i = 1 then none else some (.extent none axis i o)

private def ve_rest (input output : List ℕ) (j : ℕ) :
    Option PencilSpec.Spec.Array.ArrayOps.PointwiseError :=
  (((input.drop j).zip (output.drop j)).zipIdx j).findSome? ve_step

private def ve_post (t : Option PencilSpec.Spec.Array.ArrayOps.PointwiseError) :
    core.result.Result Unit LayoutKernelError → Prop
  | .Ok () => t = none
  | .Err (.ExtentMismatch axis out inp) => t = some (.extent none axis.val inp.val out.val)
  | .Err _ => False

private lemma ve_loop_spec (input output : Slice Std.Usize) (hlen : input.length = output.length)
    (j : Std.Usize) :
    validate_extents_loop input output j
      ⦃ ve_post (ve_rest (vals input) (vals output) j.val) ⦄ := by
  wp_slice_loop validate_extents_loop body validate_extents_loop.body
    measure (fun k : Std.Usize => input.length - k.val)
    inv (fun k : Std.Usize =>
      ve_rest (vals input) (vals output) k.val = ve_rest (vals input) (vals output) j.val)
    as k hk if hlt' | hge
  · have hlo : k.val < output.length := hlen ▸ hlt'
    wp_idx input k as x rfl
    wp_idx output k as y rfl
    have hcons : ve_rest (vals input) (vals output) k.val =
        (ve_step ((input.val[k.val].val, output.val[k.val].val), k.val)).or
          (ve_rest (vals input) (vals output) (k.val + 1)) := by
      rw [ve_rest, vals_drop input k.val hlt', vals_drop output k.val hlo, List.zip_cons_cons,
        List.zipIdx_cons, List.findSome?_cons]
      cases ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) <;> rfl
    have hmax : k.val + (1#usize : Std.Usize).val ≤ Usize.max := by
      have := slice_len_le_max input; simp; omega
    have hnext (hn : ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) = none) :
        (k + 1#usize) ⦃ k1 => ve_rest (vals input) (vals output) k1.val =
        ve_rest (vals input) (vals output) j.val ∧ input.length - k1.val < input.length - k.val ⦄
        := by
      apply WP.spec_mono (Usize.add_spec hmax)
      intro k1 hk1
      have hk1' : k1.val = k.val + 1 := by simpa using hk1
      refine ⟨?_, by omega⟩
      rw [← hk, hcons, hn, hk1', Option.none_or]
    by_cases heq : input.val[k.val] = output.val[k.val]
    · have hn : ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) = none := by
        simp [ve_step, heq]
      simp only [heq, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      exact WP.spec_bind (hnext hn) (fun k1 h => by simpa using h)
    · simp only [bne_iff_ne, ne_eq, heq, not_false_eq_true, ↓reduceIte]
      by_cases h1 : input.val[k.val] = 1#usize
      · have hn : ve_step ((input.val[k.val].val, output.val[k.val].val), k.val) = none := by
          simp [ve_step, h1]
        simp only [h1, not_true_eq_false, ↓reduceIte]
        exact WP.spec_bind (hnext hn) (fun k1 h => by simpa using h)
      · simp only [h1, not_false_eq_true, ↓reduceIte, WP.spec_ok]
        have hv : input.val[k.val].val ≠ output.val[k.val].val :=
          fun h => heq (UScalar.eq_of_val_eq h)
        have hv1 : input.val[k.val].val ≠ 1 :=
          fun h => h1 (UScalar.eq_of_val_eq (by simpa using h))
        rw [← hk, hcons]
        simp [ve_post, ve_step, hv, hv1]
  · simp only [WP.spec_ok]
    rw [← hk, ve_rest, List.drop_of_length_le (by simpa using hge)]
    simp [ve_post]

private lemma ve_rest_zero (input output : List ℕ) (h : input.length = output.length) :
    PencilSpec.Spec.Array.ArrayOps.extentError none input output = ve_rest input output 0 := by
  simp only [PencilSpec.Spec.Array.ArrayOps.extentError, h, ne_eq, not_true_eq_false,
    ↓reduceIte, ve_rest, List.drop_zero]
  rfl

/-- Exact agreement with `Spec.Array.ArrayOps.extentError` (no index tag). -/
theorem validate_extents_refines_spec (input output : Slice Std.Usize) :
    ∃ r, validate_extents input output = ok r ∧
      match r with
      | .Ok () =>
          PencilSpec.Spec.Array.ArrayOps.extentError none (vals input) (vals output) = none
      | .Err (.RankMismatch expected actual) =>
          PencilSpec.Spec.Array.ArrayOps.extentError none (vals input) (vals output) =
            some (.rank none expected.val actual.val)
      | .Err (.ExtentMismatch axis out inp) =>
          PencilSpec.Spec.Array.ArrayOps.extentError none (vals input) (vals output) =
            some (.extent none axis.val inp.val out.val)
      | .Err _ => False := by
  apply wp_spec_to_exists
  unfold validate_extents
  by_cases hl : input.length = output.length
  · simp only [slice_len_eq_false hl, Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_mono (ve_loop_spec input output hl 0#usize)
    intro r hr
    rw [ve_rest_zero _ _ (by simpa using hl)]
    rcases r with _ | e
    · exact hr
    · cases e <;> first | exact hr | exact hr.elim
  · simp only [slice_len_ne_true hl, ↓reduceIte, WP.spec_ok]
    simp [PencilSpec.Spec.Array.ArrayOps.extentError, hl]

/-- `validate_extents` succeeds exactly on broadcast-compatible extents. -/
theorem validate_extents_ok_iff (input output : Slice Std.Usize) :
    validate_extents input output = ok (.Ok ()) ↔
      PencilSpec.Spec.Array.ArrayOps.BroadcastCompatible (vals input) (vals output) := by
  obtain ⟨r, hr, hspec⟩ := validate_extents_refines_spec input output
  rw [hr, ← PencilSpec.Algorithm.Array.ArrayOps.Pointwise.validateExtents_ok none]
  rcases r with _ | e
  · simpa using hspec
  · cases e <;> simp_all

/-! ## `broadcast_linear_index` -/

/-- Any slice length differing from `output_dims` gives `LengthMismatch` before indexing. -/
theorem broadcast_linear_index_length_mismatch (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (h : ¬ (dims.length = output_dims.length ∧ strides.length = output_dims.length ∧
      output_strides.length = output_dims.length)) :
    broadcast_linear_index out output_dims dims strides output_strides =
      ok (.Err .LengthMismatch) := by
  unfold broadcast_linear_index
  by_cases hd : dims.length = output_dims.length <;>
    by_cases hs : strides.length = output_dims.length <;>
    by_cases ho : output_strides.length = output_dims.length
  · exact (h ⟨hd, hs, ho⟩).elim
  all_goals simp [slice_len_eq_false, slice_len_ne_true, *]

private def bl_term (out : ℕ) (od dims s os : List ℕ) (a : ℕ) : ℕ :=
  (if dims.getD a 0 = 1 then 0 else out / os.getD a 0 % od.getD a 0) * s.getD a 0

private lemma bl_coord_spec (dk idx : Std.Usize) :
    (if dk = 1#usize then ok 0#usize else ok idx : Result Std.Usize)
      ⦃ c => c.val = if dk.val = 1 then 0 else idx.val ⦄ := by
  by_cases h : dk = 1#usize
  · simp [h, WP.spec_ok]
  · simp [h, show dk.val ≠ 1 from fun e => h (UScalar.eq_of_val_eq (by simpa using e)), WP.spec_ok]

private lemma bl_body_spec (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hd : dims.length = output_dims.length) (hs : strides.length = output_dims.length)
    (ho : output_strides.length = output_dims.length) (lin k : Std.Usize) :
    broadcast_linear_sum_loop.body out output_dims dims strides output_strides lin k ⦃ r =>
      if k.val < output_dims.length then
        match r with
        | .cont (l1, k1) => k1.val = k.val + 1 ∧
            l1.val = lin.val + bl_term out.val (vals output_dims) (vals dims)
              (vals strides) (vals output_strides) k.val
        | .done _ => (vals output_dims).getD k.val 0 = 0 ∨
            (vals output_strides).getD k.val 0 = 0 ∨
            Usize.max < lin.val + bl_term out.val (vals output_dims) (vals dims)
              (vals strides) (vals output_strides) k.val
      else r = .done (.Ok lin) ⦄ := by
  unfold broadcast_linear_sum_loop.body
  wp_if_lt hlt hlt' | hge
  · simp only [hlt', ↓reduceIte]
    have hko : k.val < output_strides.length := ho ▸ hlt'
    have hkd : k.val < dims.length := hd ▸ hlt'
    have hks : k.val < strides.length := hs ▸ hlt'
    wp_idx output_dims k as e rfl
    wp_idx output_strides k as os rfl
    by_cases he0 : output_dims.val[k.val] = 0#usize
    · simp only [he0, ↓reduceIte]; wp_ok (Or.inl (by rw [vals_getD _ _ hlt', he0]; rfl))
    by_cases ho0 : output_strides.val[k.val] = 0#usize
    · simp only [he0, ho0, ↓reduceIte]; wp_ok (Or.inr (Or.inl (by rw [vals_getD _ _ hko, ho0]; rfl)))
    simp only [he0, ho0, ↓reduceIte]
    have he0' : output_dims.val[k.val].val ≠ 0 := by rwa [ne_eq, ← usize_eq_zero_iff]
    have ho0' : output_strides.val[k.val].val ≠ 0 := by rwa [ne_eq, ← usize_eq_zero_iff]
    wp_bind (Usize.div_spec out ho0') as q hq
    wp_bind (Usize.rem_spec q he0') as idx hidx
    wp_idx dims k as dk rfl
    wp_bind (bl_coord_spec dims.val[k.val] idx) as c hc
    wp_idx strides k as sk rfl
    have hterm : bl_term out.val (vals output_dims) (vals dims) (vals strides)
        (vals output_strides) k.val = c.val * strides.val[k.val].val := by
      rw [bl_term, vals_getD _ _ hlt', vals_getD _ _ hkd, vals_getD _ _ hks, vals_getD _ _ hko, hc,
        hidx, hq]
    wp_checked_mul hmul | t ht
    · wp_ok (Or.inr (Or.inr (by omega)))
    · wp_checked_add hadd | l1 hl1
      · wp_ok (Or.inr (Or.inr (by omega)))
      · wp_add_one_slice output_dims k hlt' as k1 hk1'
        wp_ok ⟨hk1', by rw [hl1, ht, hterm]⟩
  · simp [Nat.not_lt.2 hge, WP.spec_ok]

private lemma bl_loop_total (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hd : dims.length = output_dims.length) (hs : strides.length = output_dims.length)
    (ho : output_strides.length = output_dims.length) (linear axis : Std.Usize) :
    broadcast_linear_sum_loop out output_dims dims strides output_strides linear axis
      ⦃ _ => True ⦄ := by
  wp_loop broadcast_linear_sum_loop
    measure (fun st : Std.Usize × Std.Usize => output_dims.length - st.2.val)
    inv (fun _ => True)
  · rintro ⟨lin, k⟩ -
    apply WP.spec_mono (bl_body_spec out output_dims dims strides output_strides hd hs ho lin k)
    intro r hr; split_ifs at hr with hlt
    · rcases r with ⟨l1, k1⟩ | _
      · exact ⟨trivial, by dsimp only; omega⟩
      · trivial
    · subst hr; trivial
  · trivial

/-- `broadcast_linear_index` never panics or diverges, for arbitrary inputs. -/
theorem broadcast_linear_index_total (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize) :
    ∃ r, broadcast_linear_index out output_dims dims strides output_strides = ok r := by
  by_cases h : dims.length = output_dims.length ∧ strides.length = output_dims.length ∧
      output_strides.length = output_dims.length
  · obtain ⟨hd, hs, ho⟩ := h
    obtain ⟨r, hr, -⟩ := wp_spec_to_exists
      (bl_loop_total out output_dims dims strides output_strides hd hs ho 0#usize 0#usize)
    exact ⟨r, by simpa [broadcast_linear_index, slice_len_eq_false hd, slice_len_eq_false hs,
      slice_len_eq_false ho] using hr⟩
  · exact ⟨_, broadcast_linear_index_length_mismatch out output_dims dims strides output_strides h⟩

private lemma bl_ne_zero (s : Slice Std.Usize) (h : 0 ∉ vals s) (k : ℕ) (hk : k < s.length) :
    (s.val[k]'hk).val ≠ 0 := fun e =>
  h (e ▸ vals_getElem s k (by simpa using hk) ▸ List.getElem_mem _)

private lemma bl_loop_spec (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hd : dims.length = output_dims.length) (hs : strides.length = output_dims.length)
    (ho : output_strides.length = output_dims.length)
    (hzd : 0 ∉ vals output_dims) (hzo : 0 ∉ vals output_strides)
    (hbound : ∑ a ∈ Finset.range output_dims.length,
      bl_term out.val (vals output_dims) (vals dims) (vals strides) (vals output_strides) a ≤
        Usize.max) :
    broadcast_linear_sum_loop out output_dims dims strides output_strides 0#usize 0#usize
      ⦃ r => ∃ v : Std.Usize, r = .Ok v ∧ v.val = ∑ a ∈ Finset.range output_dims.length,
        bl_term out.val (vals output_dims) (vals dims) (vals strides) (vals output_strides) a ⦄
      := by
  set S := fun j => ∑ a ∈ Finset.range j,
    bl_term out.val (vals output_dims) (vals dims) (vals strides) (vals output_strides) a
    with hS
  have hmono : ∀ j ≤ output_dims.length, S j ≤ Usize.max := fun j hj =>
    (Finset.sum_le_sum_of_subset (Finset.range_subset_range.2 hj)).trans hbound
  wp_loop broadcast_linear_sum_loop
    measure (fun st : Std.Usize × Std.Usize => output_dims.length - st.2.val)
    inv (fun st : Std.Usize × Std.Usize => st.2.val ≤ output_dims.length ∧ st.1.val = S st.2.val)
  · rintro ⟨lin, k⟩ ⟨hkn, hlin⟩
    dsimp only at hkn hlin
    apply WP.spec_mono (bl_body_spec out output_dims dims strides output_strides hd hs ho lin k)
    intro r hr; split_ifs at hr with hlt
    · have hsucc : S (k.val + 1) = lin.val + bl_term out.val (vals output_dims) (vals dims)
          (vals strides) (vals output_strides) k.val := by
        rw [hlin]; simp only [hS, Finset.sum_range_succ]
      have hle := hmono (k.val + 1) (by omega)
      rcases r with ⟨l1, k1⟩ | y
      · exact ⟨⟨by dsimp only; omega, by dsimp only; rw [hr.1, hsucc, hr.2]⟩, by dsimp only; omega⟩
      · rcases hr with h0 | h0 | hov
        · rw [vals_getD _ _ hlt] at h0; exact (bl_ne_zero output_dims hzd k.val hlt h0).elim
        · rw [vals_getD _ _ (ho ▸ hlt)] at h0; exact (bl_ne_zero output_strides hzo k.val (ho ▸ hlt) h0).elim
        · omega
    · subst hr; exact ⟨lin, rfl, by rw [hlin, show k.val = output_dims.length by omega]⟩
  · exact ⟨by simp, by simp [hS]⟩

private lemma bl_rust_eq_range (out : ℕ) (od dims s os : List ℕ)
    (hd : dims.length = od.length) (hi : s.length = dims.length) (ho : os.length = od.length) :
    PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust out od dims s os hd hi ho =
      ∑ a ∈ Finset.range od.length, bl_term out od dims s os a := by
  rw [PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust, ← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro a _
  have ha : a.val < dims.length := by rw [hd]; exact a.isLt
  have hb : a.val < os.length := by rw [ho]; exact a.isLt
  have hc : a.val < s.length := by rw [hi]; exact ha
  rw [bl_term, List.getD_eq_getElem _ _ ha, List.getD_eq_getElem _ _ hb,
    List.getD_eq_getElem _ _ a.isLt, List.getD_eq_getElem _ _ hc]

private lemma bl_rust_eq_slot (out : ℕ) (od dims s os : List ℕ)
    (hd : dims.length = od.length) (hi : s.length = dims.length) (ho : os.length = od.length)
    (hs : s = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides dims)
    (hos : os = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides od) :
    PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust out od dims s os hd hi ho =
      PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastSlot dims od hd out := by
  subst hs hos
  rfl

private lemma bl_strides_ne_zero (l : List ℕ) (h : 0 ∉ l) :
    0 ∉ PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides l := by
  intro hm
  obtain ⟨i, hi, he⟩ := List.mem_iff_getElem.1 hm
  have hi' : i < l.length := by simpa using hi
  rw [PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides_get l i hi'] at he
  exact h (List.mem_of_mem_take (List.prod_eq_zero_iff.1 he))

/-- Exact agreement with `broadcastLinearRust`, and the result is the column-major offset of
the broadcast coordinate, in bounds for the input. -/
theorem broadcast_linear_index_refines_spec (out : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hcompat : PencilSpec.Spec.Array.ArrayOps.BroadcastCompatible (vals dims) (vals output_dims))
    (hs : vals strides = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals dims))
    (hos : vals output_strides = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals output_dims))
    (hout : out.val < (vals output_dims).prod) (hfit : (vals dims).prod ≤ Usize.max) :
    ∃ idx : Std.Usize,
      broadcast_linear_index out output_dims dims strides output_strides = ok (.Ok idx) ∧
      idx.val = PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust out.val (vals output_dims)
        (vals dims) (vals strides) (vals output_strides) hcompat.length_eq
        (by rw [hs]; simp) (by rw [hos]; simp) ∧
      idx.val = colMajorOffset (vals dims)
        (PencilSpec.Spec.Array.ArrayOps.broadcastIndex (vals dims)
          (colMajorDecode (vals output_dims) out.val)) ∧
      idx.val < (vals dims).prod := by
  have hd : dims.length = output_dims.length := by simpa using hcompat.length_eq
  have hsl : strides.length = output_dims.length := by
    rw [← hd, ← vals_length, hs]; simp
  have hol : output_strides.length = output_dims.length := by
    rw [← vals_length, hos]; simp
  have hzd : 0 ∉ vals output_dims := fun h => by
    rw [List.prod_eq_zero h] at hout; omega
  have hzo : 0 ∉ vals output_strides := hos ▸ bl_strides_ne_zero _ hzd
  have hslot := PencilSpec.Algorithm.Array.ArrayOps.Pointwise.broadcastLinearRust_eq_colMajorOffset hcompat hout
  have heq := bl_rust_eq_slot out.val (vals output_dims) (vals dims) (vals strides)
    (vals output_strides) hcompat.length_eq (by rw [hs]; simp) (by rw [hos]; simp) hs hos
  have hrange := (bl_rust_eq_range out.val (vals output_dims) (vals dims) (vals strides)
    (vals output_strides) hcompat.length_eq (by rw [hs]; simp) (by rw [hos]; simp)).trans
    (by rw [vals_length])
  obtain ⟨r, hr, v, rfl, hv⟩ := wp_spec_to_exists
    (bl_loop_spec out output_dims dims strides output_strides hd hsl hol hzd hzo
      (by rw [← hrange, heq]; omega))
  refine ⟨v, ?_, by rw [hv, hrange], ?_, ?_⟩
  · simpa [broadcast_linear_index, slice_len_eq_false hd, slice_len_eq_false hsl, slice_len_eq_false hol] using hr
  · rw [hv, ← hrange, heq, hslot.1]
  · rw [hv, ← hrange, heq]; exact hslot.2

/-! ## `LocalGridIter::next` -/

/-- `grid_step` stops at `0`; otherwise it returns the count left and whether it is nonzero. -/
theorem grid_step_spec (remaining : Std.Usize) :
    ∃ o, grid_step remaining = ok o ∧
      match o with
      | none => remaining.val = 0
      | some (left, advance) => remaining.val ≠ 0 ∧ left.val = remaining.val - 1 ∧
          (advance = true ↔ left.val ≠ 0) := by
  unfold grid_step
  by_cases h : remaining.val = 0
  · exact ⟨none, by simp [(usize_eq_zero_iff remaining).2 h], h⟩
  · simp only [show remaining ≠ 0#usize from fun e => h ((usize_eq_zero_iff remaining).1 e),
      ↓reduceIte]
    obtain ⟨left, hl, hleft⟩ := wp_spec_to_exists
      (Usize.sub_spec (x := remaining) (y := 1#usize) (by simp; omega))
    have hlv : left.val = remaining.val - 1 := by simpa using hleft.1
    refine ⟨some (left, left != 0#usize), by rw [hl]; simp, h, hlv, ?_⟩
    simp [show (0#usize : Std.Usize).val = 0 from rfl]

open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (finColOff) in
/-- Every digit at its last value is the last offset. -/
theorem finColOff_all_last (n : ℕ) (d v : Fin n → ℕ) (h : ∀ a, v a + 1 = d a) :
    finColOff n d v + 1 = ∏ a, d a := by
  induction n with
  | zero => simp [finColOff]
  | succ n ih =>
    rw [finColOff, Fin.prod_univ_succ, ← ih (fun i => d i.succ) (fun i => v i.succ)
      (fun i => h i.succ), ← h 0]
    ring

open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (finColOff) in
/-- The iterator state that `LocalGrid::iter` builds (`memory_indices = [0; N]`,
`remaining = local_len`, the product of the memory extents) satisfies `iterStep_final`'s
invariant. -/
theorem iterStep_init (shape idx : Slice Std.Usize) (remaining : Std.Usize)
    (hzero : ∀ a < shape.length, (vals idx).getD a 0 = 0)
    (hlen : remaining.val = ∏ a : Fin shape.length, (vals shape).getD a 0) :
    remaining.val ≠ 0 →
      (∀ a < shape.length, (vals idx).getD a 0 < (vals shape).getD a 0) ∧
      finColOff shape.length (fun a => (vals shape).getD a 0) (fun a => (vals idx).getD a 0) +
        remaining.val = ∏ a : Fin shape.length, (vals shape).getD a 0 := by
  intro h0
  refine ⟨fun a ha => ?_, ?_⟩
  · rw [hzero a ha]
    exact Nat.pos_of_ne_zero fun hz =>
      h0 (by rw [hlen]; exact Finset.prod_eq_zero (Finset.mem_univ ⟨a, ha⟩) hz)
  · have : (fun a : Fin shape.length => (vals idx).getD a 0) = fun _ => 0 :=
      funext fun a => hzero a a.isLt
    rw [this, PencilSpec.Algorithm.Array.RegionWalk.Core.finColOff_zero, hlen, Nat.zero_add]

open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards in
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (finColOff) in
open PencilSpec.Algorithm.Array.RegionWalk.Core (advanceOuter_spec) in
/-- The state step of `LocalGridIter::next` (`memory_indices`, `remaining`): `grid_step`, then
`advance_memory_indices` only when it says so. While items remain, the invariant holds: every
index is below its extent and the offset of the indices plus `remaining` is the product of the
extents (`iterStep_init`: `LocalGrid::iter` starts there). Then the result is the state of
`iterStep`: `None` when it stops, else the count left and the indices, unchanged after the last
item and advanced otherwise. An advance returns `Ok false` (so neither the `unreachable!` nor the
`debug_assert` on `wrapped` fires) and the next state satisfies the invariant again. -/
theorem iterStep_final {α : Type} (shape idx : Slice Std.Usize) (remaining : Std.Usize)
    (L : PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal.Layout shape.length)
    (axisCoord : Fin shape.length → ℕ → α) (s : LocalGridIterState shape.length)
    (hr : remaining.val = s.remaining)
    (hext : L.memExt = fun a : Fin shape.length => (vals shape).getD a 0)
    (hidx : s.memIdx = fun a : Fin shape.length => (vals idx).getD a 0)
    (hlen : shape.length = idx.length)
    (hinv : remaining.val ≠ 0 →
      (∀ a < shape.length, (vals idx).getD a 0 < (vals shape).getD a 0) ∧
      finColOff shape.length (fun a => (vals shape).getD a 0) (fun a => (vals idx).getD a 0) +
        remaining.val = ∏ a : Fin shape.length, (vals shape).getD a 0) :
    ∃ o, grid_step remaining = ok o ∧
      match o with
      | none => iterStep L axisCoord s = none
      | some (left, false) => left.val = 0 ∧
          (iterStep L axisCoord s).map Prod.snd = some ⟨s.memIdx, left.val⟩
      | some (left, true) => ∃ idx',
          advance_memory_indices shape idx = ok (.Ok false, idx') ∧ idx'.length = idx.length ∧
          (iterStep L axisCoord s).map Prod.snd =
            some ⟨fun a : Fin shape.length => (vals idx').getD a 0, left.val⟩ ∧
          (left.val ≠ 0 →
            (∀ a < shape.length, (vals idx').getD a 0 < (vals shape).getD a 0) ∧
            finColOff shape.length (fun a => (vals shape).getD a 0)
              (fun a => (vals idx').getD a 0) + left.val =
              ∏ a : Fin shape.length, (vals shape).getD a 0) := by
  obtain ⟨o, ho, hspec⟩ := grid_step_spec remaining
  refine ⟨o, ho, ?_⟩
  match o, hspec with
  | none, h0 => simp [iterStep, ← hr, h0]
  | some (left, false), ⟨h0, hl, hadv⟩ =>
    have hl0 : left.val = 0 := by simpa using hadv
    refine ⟨hl0, ?_⟩
    simp [iterStep, ← hr, h0, show remaining.val - 1 = 0 by omega, hl0]
  | some (left, true), ⟨h0, hl, hadv⟩ =>
    have hl0 : left.val ≠ 0 := by simpa using hadv
    obtain ⟨hvalid, hoff⟩ := hinv h0
    obtain ⟨w, idx', hami, hl', hmodel, hout, hwrap⟩ :=
      advance_memory_indices_refines_spec shape idx hlen
        (fun a ha => ⟨Nat.zero_lt_of_lt (hvalid a ha), hvalid a ha⟩)
    have hc : ∀ j : Fin shape.length, (vals idx).getD j 0 < (vals shape).getD j 0 :=
      fun j => hvalid j j.isLt
    have hnext : finColOff shape.length (fun a => (vals shape).getD a 0)
        (fun a => (vals idx).getD a 0) + 1 < ∏ a : Fin shape.length, (vals shape).getD a 0 := by
      omega
    have hw : w = false := by
      cases w
      · rfl
      · have hlast := hwrap.mp rfl
        have := finColOff_all_last shape.length (fun a => (vals shape).getD a 0)
          (fun a => (vals idx).getD a 0) (fun a => by have := hlast a a.isLt; have := hc a; omega)
        omega
    subst hw
    obtain ⟨hb', hoff', -⟩ := advanceOuter_spec shape.length (fun a => (vals shape).getD a 0)
      (fun _ => 0) ⟨fun a => (vals idx).getD a 0, 0⟩ 0 hc hnext (by simp)
    rw [hout] at hb' hoff'
    refine ⟨idx', hami, by omega, ?_, fun _ => ⟨fun a ha => hb' ⟨a, ha⟩, ?_⟩⟩
    · simp only [iterStep, ← hr, h0, show remaining.val - 1 ≠ 0 by omega, ↓reduceIte,
        Option.map_some, hl, hext, hidx]
      rw [← hmodel]
    · simp only at hoff'
      omega

open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards (advanceMemoryIndices) in
open PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal (finColOff) in
/-- **`GridAndGuards.advanceMemoryIndices`** through `LocalGridIter::next`, on every path of
`next` (premises as in `iterStep_final`: `iterStep_init` establishes them for `LocalGrid::iter`'s
start state and `iterStep_final` preserves them). `grid_step` returns `None` on an exhausted
iterator, an empty grid included, and `Some (0, false)` on the last item; on both paths `next`
does not call `advance_memory_indices` and the indices stay. Otherwise it returns
`Some (left, true)`, and `advance_memory_indices` returns `Ok false` with the indices of
`advanceMemoryIndices`. -/
theorem advanceMemoryIndices_final (shape idx : Slice Std.Usize) (remaining : Std.Usize)
    (hlen : shape.length = idx.length)
    (hinv : remaining.val ≠ 0 →
      (∀ a < shape.length, (vals idx).getD a 0 < (vals shape).getD a 0) ∧
      finColOff shape.length (fun a => (vals shape).getD a 0) (fun a => (vals idx).getD a 0) +
        remaining.val = ∏ a : Fin shape.length, (vals shape).getD a 0) :
    ∃ o, grid_step remaining = ok o ∧
      match o with
      | none => remaining.val = 0
      | some (left, false) => remaining.val = 1 ∧ left.val = 0
      | some (_, true) => ∃ idx',
          advance_memory_indices shape idx = ok (.Ok false, idx') ∧ idx'.length = idx.length ∧
          (fun a : Fin shape.length => (vals idx').getD a 0) =
            advanceMemoryIndices (fun a : Fin shape.length => (vals shape).getD a 0)
              (fun a : Fin shape.length => (vals idx).getD a 0) := by
  obtain ⟨o, ho, hspec⟩ := grid_step_spec remaining
  refine ⟨o, ho, ?_⟩
  match o, hspec with
  | none, h0 => exact h0
  | some (left, false), ⟨h0, hl, hadv⟩ =>
    have hl0 : left.val = 0 := by simpa using hadv
    exact ⟨by omega, hl0⟩
  | some (left, true), ⟨h0, hl, hadv⟩ =>
    have hl0 : left.val ≠ 0 := by simpa using hadv
    obtain ⟨hvalid, hoff⟩ := hinv h0
    obtain ⟨w, idx', hami, hl', hmodel, -, hwrap⟩ :=
      advance_memory_indices_refines_spec shape idx hlen
        (fun a ha => ⟨Nat.zero_lt_of_lt (hvalid a ha), hvalid a ha⟩)
    have hc : ∀ j : Fin shape.length, (vals idx).getD j 0 < (vals shape).getD j 0 :=
      fun j => hvalid j j.isLt
    have hw : w = false := by
      cases w
      · rfl
      · have hlast := hwrap.mp rfl
        have := finColOff_all_last shape.length (fun a => (vals shape).getD a 0)
          (fun a => (vals idx).getD a 0) (fun a => by have := hlast a a.isLt; have := hc a; omega)
        omega
    subst hw
    exact ⟨idx', hami, by omega, hmodel⟩

end PencilSpec.Impl.Array.Layout.IndexWalk
