import Aeneas
import PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed
import PencilSpec.Algorithm.Array.MapReduce
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.Layout.IndexWalk
import PencilSpec.Impl.Array.Layout.Arithmetic

/-!
# Pointwise validation, block bases and the pointwise write loop

`pointwise.rs` validates inputs with `input_error` (one input: layout, then extents) and
`two_input_error` (`validate_two_inputs`), builds its plan with `checked_product` and
`write_strides`, and reads each output block's input `i` at `broadcast_linear_index` times the
local spatial length (`for_each_output_point`).
-/

namespace PencilSpec.Impl.Array.Layout.Pointwise

open Aeneas Aeneas.Std Result ControlFlow
open PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Algorithm.Array.ArrayOps.Pointwise
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon

variable {N M : ℕ}

/-! ## Validation -/

/-- The model error a kernel validation result stands for, tagged with `index` as `tag_input`
does; `pointwise_error` maps only layout, rank and extent errors (`.emptyInputs` stands for the
others, which the validation kernels never return). -/
def pointwiseOutcome (index : Option ℕ) :
    core.result.Result Unit LayoutKernelError → Option PointwiseError
  | .Ok () => none
  | .Err .LayoutMismatch => some (.layout index)
  | .Err (.RankMismatch expected actual) => some (.rank index expected.val actual.val)
  | .Err (.ExtentMismatch axis output input) => some (.extent index axis.val input.val output.val)
  | .Err _ => some .emptyInputs

private def retag (index : Option ℕ) : PointwiseError → PointwiseError
  | .rank _ expected actual => .rank index expected actual
  | .extent _ axis input output => .extent index axis input output
  | e => e

private lemma map_findSome {α β γ : Type} (l : List α) (f : α → Option β) (g : β → γ) :
    (l.findSome? f).map g = l.findSome? fun x => (f x).map g := by
  induction l with
  | nil => rfl
  | cons x xs ih => cases h : f x <;> simp [h, ih]

private lemma extentError_retag (index : Option ℕ) (input output : List ℕ) :
    extentError index input output = (extentError none input output).map (retag index) := by
  unfold extentError
  split
  · rfl
  · rw [map_findSome]
    congr 1
    funext x
    split
    split_ifs <;> rfl

/-- `validate_extents` read with any index tag. -/
private lemma validate_extents_outcome (input output : Slice Std.Usize) (index : Option ℕ) :
    ∃ r, validate_extents input output = ok r ∧
      pointwiseOutcome index r = extentError index (vals input) (vals output) := by
  obtain ⟨r, hr, h⟩ := IndexWalk.validate_extents_refines_spec input output
  refine ⟨r, hr, ?_⟩
  rw [extentError_retag]
  rcases r with _ | e
  · simp only at h; rw [h]; rfl
  · cases e <;> simp only at h <;> (rw [h]; rfl)

/-- `input_error` on every input: the layout flag first, then `extentError` of the extents. -/
theorem input_error_outcome (layout_matches : Bool) (input output : Slice Std.Usize)
    (index : Option ℕ) :
    ∃ r, input_error layout_matches input output = ok r ∧
      pointwiseOutcome index r =
        if layout_matches then extentError index (vals input) (vals output)
        else some (.layout index) := by
  cases layout_matches
  · exact ⟨_, rfl, rfl⟩
  · obtain ⟨r, hr, h⟩ := validate_extents_outcome input output index
    exact ⟨r, by simpa [input_error] using hr, h⟩

/-- **`PointwiseFixed.inputError`** for `OutputPlan::new` and `OutputPlan::input`: the wrapper
passes `Pencil::same_layout` of the input and the output pencils and the two extra shapes;
`tag_input(index, ..)` adds the index. -/
theorem inputError_final (index : ℕ) (input output : Operand N M) (layout_matches : Bool)
    (hl : layout_matches = true ↔ SameLayout input.layout output.layout)
    (dims out : Slice Std.Usize) (hd : vals dims = input.extra) (ho : vals out = output.extra) :
    ∃ r, input_error layout_matches dims out = ok r ∧
      pointwiseOutcome (some index) r =
        PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.inputError index input output := by
  obtain ⟨r, hr, h⟩ := input_error_outcome layout_matches dims out (some index)
  refine ⟨r, hr, h.trans ?_⟩
  classical
  unfold PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.inputError
  rw [hd, ho]
  by_cases hs : SameLayout input.layout output.layout
  · rw [ite_eq_left (hl.2 hs), ite_eq_right (not_not.2 hs)]
  · rw [ite_eq_right (fun h => hs (hl.1 h)), ite_eq_left hs]

/-- `two_input_error` on every input: both layout flags, then the left and the right extents. -/
theorem two_input_error_outcome (left_right left_output : Bool) (left right output : Slice Std.Usize) :
    ∃ r, two_input_error left_right left_output left right output = ok r ∧
      pointwiseOutcome none r =
        if left_right && left_output then
          (extentError none (vals left) (vals output)).or (extentError none (vals right) (vals output))
        else some (.layout none) := by
  cases left_right
  · exact ⟨_, rfl, rfl⟩
  cases left_output
  · exact ⟨_, rfl, rfl⟩
  obtain ⟨r1, hr1, h1⟩ := validate_extents_outcome left output none
  obtain ⟨r2, hr2, h2⟩ := validate_extents_outcome right output none
  rcases r1 with _ | e
  · refine ⟨r2, ?_, ?_⟩
    · simp [two_input_error, hr1, hr2, core.result.Result.Insts.CoreOpsTry.branch]
    · rw [← h1, ← h2]; rfl
  · refine ⟨.Err e, ?_, ?_⟩
    · simp [two_input_error, hr1, core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
    · rw [Bool.and_self, ite_eq_left rfl, ← h1]
      cases e <;> rfl

/-- **`PointwiseFixed.twoError`** for `validate_two_inputs`: the wrapper passes
`same_layout(left, right)`, `same_layout(left, output)` and the three extra shapes. -/
theorem twoError_final (left right output : Operand N M) (left_right left_output : Bool)
    (hlr : left_right = true ↔ SameLayout left.layout right.layout)
    (hlo : left_output = true ↔ SameLayout left.layout output.layout)
    (l r o : Slice Std.Usize) (hl : vals l = left.extra) (hr : vals r = right.extra)
    (ho : vals o = output.extra) :
    ∃ res, two_input_error left_right left_output l r o = ok res ∧
      pointwiseOutcome none res =
        PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.twoError left right output := by
  obtain ⟨res, hres, h⟩ := two_input_error_outcome left_right left_output l r o
  refine ⟨res, hres, h.trans ?_⟩
  classical
  unfold PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.twoError
  rw [hl, hr, ho]
  by_cases hs : SameLayout left.layout right.layout ∧ SameLayout left.layout output.layout
  · have : (left_right && left_output) = true := by simp [hlr.2 hs.1, hlo.2 hs.2]
    rw [ite_eq_left this, ite_eq_right (by tauto)]
  · have : (left_right && left_output) = false := by
      cases h1 : left_right <;> cases h2 : left_output <;> simp_all
    rw [ite_eq_right (by simp [this]), ite_eq_left (by tauto)]

/-- **`Pointwise.validateTwoInputs`** for `validate_two_inputs`: the same kernel result, with
the second layout check read as `same_layout(right, output)` (`same_layout` is an equivalence). -/
theorem validateTwoInputs_final (inputs : Fin 2 → Operand N M) (output : Operand N M)
    (left_right left_output : Bool)
    (hlr : left_right = true ↔ SameLayout (inputs 0).layout (inputs 1).layout)
    (hlo : left_output = true ↔ SameLayout (inputs 0).layout output.layout)
    (l r o : Slice Std.Usize) (hl : vals l = (inputs 0).extra) (hr : vals r = (inputs 1).extra)
    (ho : vals o = output.extra) :
    ∃ res, two_input_error left_right left_output l r o = ok res ∧
      pointwiseOutcome none res = validateTwoInputs inputs output := by
  obtain ⟨res, hres, h⟩ := twoError_final (inputs 0) (inputs 1) output left_right left_output
    hlr hlo l r o hl hr ho
  exact ⟨res, hres, h.trans
    (PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.twoError_eq inputs output)⟩

/-- **`Pointwise.validateIndexed`** for `many_plan`: an empty slice is `EmptyInputs`; otherwise
`OutputPlan::new` checks input `0` and `OutputPlan::input` each later input in order, each with
`input_error`, and the first failure is returned with its index (`tag_input`). -/
theorem validateIndexed_final {k : ℕ} (inputs : Fin k → Operand N M) (output : Operand N M)
    (layout_matches : Fin k → Bool)
    (hl : ∀ i, layout_matches i = true ↔ SameLayout (inputs i).layout output.layout)
    (dims : Fin k → Slice Std.Usize) (out : Slice Std.Usize)
    (hd : ∀ i, vals (dims i) = (inputs i).extra) (ho : vals out = output.extra) :
    ∃ r : Fin k → core.result.Result Unit LayoutKernelError,
      (∀ i, input_error (layout_matches i) (dims i) out = ok (r i)) ∧
      validateIndexed 0 inputs output =
        if k = 0 then some .emptyInputs
        else (List.finRange k).findSome? fun i => pointwiseOutcome (some i.val) (r i) := by
  have each (i : Fin k) := inputError_final i.val (inputs i) output (layout_matches i) (hl i)
    (dims i) out (hd i) ho
  refine ⟨fun i => (each i).choose, fun i => (each i).choose_spec.1, ?_⟩
  rw [validateIndexed_refines_spec]
  by_cases hk : k = 0
  · subst hk; rw [ite_eq_left rfl]; rfl
  rw [ite_eq_right hk, PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.perInput_eq 0 inputs output hk]
  congr 1
  funext i
  rw [(each i).choose_spec.2, Nat.zero_add]

/-! ## Block bases -/

/-- A broadcast-compatible input has at most the elements of an output without zero extents. -/
lemma compat_prod_le {input output : List ℕ} (h : BroadcastCompatible input output)
    (hz : 0 ∉ output) : input.prod ≤ output.prod := by
  induction h with
  | nil => simp
  | @cons a b xs ys hab _ ih =>
    simp only [List.prod_cons]
    have hb : 0 < b := Nat.pos_of_ne_zero fun h => hz (h ▸ List.mem_cons_self ..)
    have hab' : a ≤ b := by rcases hab with rfl | rfl <;> omega
    exact Nat.mul_le_mul hab' (ih fun h => hz (List.mem_cons_of_mem _ h))

/-- `broadcast_linear_index` on a validated plan: the input's extents broadcast to the output's,
both stride tables are `extraStrides`, the block is in range, the output's element count fits (an
`ExtraShape`) and the input's storage `element_count * spatial` fits (a view's slice). The index
is `inputSlot`, and the wrapper's product with `spatial` fits. -/
theorem linear_index_spec (out spatial : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hcompat : BroadcastCompatible (vals dims) (vals output_dims))
    (hs : vals strides = extraStrides (vals dims))
    (hos : vals output_strides = extraStrides (vals output_dims))
    (hout : out.val < (vals output_dims).prod) (hodfit : (vals output_dims).prod ≤ Usize.max)
    (hfit : (vals dims).prod * spatial.val ≤ Usize.max) :
    ∃ idx : Std.Usize,
      broadcast_linear_index out output_dims dims strides output_strides = ok (.Ok idx) ∧
      idx.val = PencilSpec.Algorithm.Array.MapReduce.inputSlot (vals dims) (vals output_dims)
        out.val ∧ idx.val * spatial.val ≤ Usize.max := by
  have hz : 0 ∉ vals output_dims := fun h => by rw [List.prod_eq_zero h] at hout; omega
  obtain ⟨idx, hidx, -, hcol, hlt⟩ := IndexWalk.broadcast_linear_index_refines_spec out
    output_dims dims strides output_strides hcompat hs hos hout
    (le_trans (compat_prod_le hcompat hz) hodfit)
  refine ⟨idx, hidx, ?_, le_trans (Nat.mul_le_mul_right _ hlt.le) hfit⟩
  rw [hcol, PencilSpec.Algorithm.Array.MapReduce.inputSlot, dite_eq_left hcompat.length_eq,
    (broadcastLinearRust_eq_colMajorOffset hcompat hout).1]

/-- **`Pointwise.readRhs`** for `for_each_output_point` (`pointwise_many_views`): on the plan of
`many_plan`, input `i` of block `n` is read at `broadcast_linear_index` times the local spatial
length plus the lane `j`, and that product fits. -/
theorem readRhs_final {k : ℕ} {α : Type} (inputs : Fin k → Operand N M) (output : Operand N M)
    (i : Fin k) (n spatial : Std.Usize) (output_dims dims strides output_strides : Slice Std.Usize)
    (hod : vals output_dims = output.extra) (hd : vals dims = (inputs i).extra)
    (hcompat : BroadcastCompatible (inputs i).extra output.extra)
    (hs : vals strides = extraStrides (inputs i).extra)
    (hos : vals output_strides = extraStrides output.extra)
    (hn : n.val < output.extra.prod) (hodfit : output.extra.prod ≤ Usize.max)
    (hfit : (inputs i).extra.prod * spatial.val ≤ Usize.max) :
    ∃ idx : Std.Usize,
      broadcast_linear_index n output_dims dims strides output_strides = ok (.Ok idx) ∧
      idx.val * spatial.val ≤ Usize.max ∧
      ∀ (src : Fin k → ℕ → α) (j : ℕ),
        readRhs inputs output spatial.val src n.val j i = src i (idx.val * spatial.val + j) := by
  obtain ⟨idx, hidx, hv, hle⟩ := linear_index_spec n spatial output_dims dims strides
    output_strides (hd ▸ hod ▸ hcompat) (hd ▸ hs) (hod ▸ hos) (hod ▸ hn) (hod ▸ hodfit)
    (hd ▸ hfit)
  refine ⟨idx, hidx, hle, fun src j => ?_⟩
  rw [hv, hd, hod]
  simp only [readRhs, PencilSpec.Algorithm.Array.MapReduce.inputSlot,
    dite_eq_left hcompat.length_eq]

/-- **`PointwiseFixed.readInputs`** for `run_fixed` (`pointwise2_views` and the other fixed
entries): input `i` of block `n` is read at `broadcast_linear_index` times the local spatial
length plus the lane `j`, and that product fits. -/
theorem readInputs_final {k : ℕ} {A : Fin k → Type} (inputs : Fin k → Operand N M)
    (output : Operand N M) (i : Fin k) (n spatial : Std.Usize)
    (output_dims dims strides output_strides : Slice Std.Usize)
    (hod : vals output_dims = output.extra) (hd : vals dims = (inputs i).extra)
    (hcompat : BroadcastCompatible (inputs i).extra output.extra)
    (hs : vals strides = extraStrides (inputs i).extra)
    (hos : vals output_strides = extraStrides output.extra)
    (hn : n.val < output.extra.prod) (hodfit : output.extra.prod ≤ Usize.max)
    (hfit : (inputs i).extra.prod * spatial.val ≤ Usize.max) :
    ∃ idx : Std.Usize,
      broadcast_linear_index n output_dims dims strides output_strides = ok (.Ok idx) ∧
      idx.val * spatial.val ≤ Usize.max ∧
      ∀ (src : ∀ i, ℕ → A i) (j : ℕ),
        PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.readInputs inputs output spatial.val src
          n.val j i = src i (idx.val * spatial.val + j) := by
  obtain ⟨idx, hidx, hv, hle⟩ := linear_index_spec n spatial output_dims dims strides
    output_strides (hd ▸ hod ▸ hcompat) (hd ▸ hs) (hod ▸ hos) (hod ▸ hn) (hod ▸ hodfit)
    (hd ▸ hfit)
  refine ⟨idx, hidx, hle, fun src j => ?_⟩
  rw [hv, hd, hod]
  simp only [PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.readInputs,
    PencilSpec.Algorithm.Array.MapReduce.inputSlot, dite_eq_left hcompat.length_eq]

/-! ## The plan -/

/-- **`Pointwise.prepareLoop`** for `OutputPlan::new` (`many_plan` of `pointwise_many_views`): the
extra count is `checked_product` of the output extents; on a zero count both tables stay empty
(no stride buffer exists); on a nonzero count, with the first input's extents broadcast to the
output's (`validate_input` passed) and the buffers `strides` allocates with the extents' lengths,
the output and input stride tables are what `write_strides` writes. `apply_many_views` then
returns early on an empty spatial rank. -/
theorem prepareLoop_final (spatial : Std.Usize) (input output : List ℕ)
    (output_dims dims : Slice Std.Usize) (hod : vals output_dims = output) (hd : vals dims = input)
    (hodfit : output.prod ≤ Usize.max) :
    ∃ count : Std.Usize, checked_product output_dims = ok (.Ok count) ∧ count.val = output.prod ∧
      (count.val = 0 →
        prepareLoop spatial.val input output = ⟨[], [], spatial.val == 0, count.val⟩) ∧
      (count.val ≠ 0 → BroadcastCompatible input output →
        ∀ out_strides in_strides : Slice Std.Usize, output_dims.length = out_strides.length →
          dims.length = in_strides.length → ∃ os is : Slice Std.Usize,
        write_strides output_dims out_strides = ok (.Ok (), os) ∧
        write_strides dims in_strides = ok (.Ok (), is) ∧
        prepareLoop spatial.val input output = ⟨vals os, vals is, spatial.val == 0, count.val⟩) := by
  subst hod hd
  obtain ⟨r, hr, hspec⟩ := Arithmetic.checked_product_refines_spec output_dims
  rcases r with count | e
  · obtain ⟨-, hcount⟩ := hspec
    refine ⟨count, hr, hcount, fun h0 => ?_, fun h0 hcompat out_strides in_strides hol hil => ?_⟩
    · simp [prepareLoop, ← hcount, h0]
    · have hz : 0 ∉ vals output_dims := fun h => h0 (hcount.trans (List.prod_eq_zero h))
      have hofit (i : ℕ) : ((vals output_dims).take i).prod ≤ Usize.max :=
        le_trans (prod_take_le_of_no_zero _ hz i) hodfit
      obtain ⟨os, hos, hosv⟩ := Arithmetic.write_strides_refines_spec output_dims out_strides hol
        fun i _ => hofit i
      obtain ⟨is, his, hisv⟩ := Arithmetic.write_strides_refines_spec dims in_strides hil
        fun i _ => le_trans (compat_prod_le (List.forall₂_take i hcompat)
          fun h => hz (List.mem_of_mem_take h)) (hofit i)
      refine ⟨os, is, hos, his, ?_⟩
      simp [prepareLoop, ← hcount, h0, hosv, hisv]
  · obtain ⟨hover, -⟩ := hspec
    omega

/-! ## The write loop -/

/-- `for_each_output_point` with a pointwise callback (`callback` glue: the closure is called once
per slot and its value is written): slot `slot` lies in block `slot / spatial` at lane
`slot % spatial` and gets the callback's value on each input's element at the block base plus the
lane, with the old slot first in place; slots past `count * spatial` keep their value. -/
def blockWrites {k : ℕ} {A : Fin k → Type} {β : Type} (count spatial : ℕ)
    (base : ℕ → Fin k → ℕ) (src : ∀ i, ℕ → A i) (dst : ℕ → β) (inPlace : Bool)
    (f : Option β → (∀ i, A i) → β) (slot : ℕ) : β :=
  if slot < count * spatial then
    f (if inPlace then some (dst slot) else none)
      fun i => src i (base (slot / spatial) i + slot % spatial)
  else dst slot

/-- On a validated plan (every input broadcasts to the output, the strides are the plan's), every
block's `broadcast_linear_index` is `inputSlot`, and its product with `spatial` fits. -/
private lemma bases_of_compat {k : ℕ} (inputs : Fin k → Operand N M) (output : Operand N M)
    (spatial : Std.Usize) (output_dims output_strides : Slice Std.Usize)
    (dims strides : Fin k → Slice Std.Usize)
    (hod : vals output_dims = output.extra) (hd : ∀ i, vals (dims i) = (inputs i).extra)
    (hos : output.extra.prod ≠ 0 → vals output_strides = extraStrides output.extra)
    (hs : output.extra.prod ≠ 0 → ∀ i, vals (strides i) = extraStrides (inputs i).extra)
    (hodfit : output.extra.prod ≤ Usize.max)
    (hfit : ∀ i, (inputs i).extra.prod * spatial.val ≤ Usize.max)
    (compat : ∀ i, BroadcastCompatible (inputs i).extra output.extra) :
    ∀ n : Std.Usize, n.val < output.extra.prod → ∀ i, ∃ idx : Std.Usize,
      broadcast_linear_index n output_dims (dims i) (strides i) output_strides = ok (.Ok idx) ∧
      idx.val = PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n.val ∧
      idx.val * spatial.val ≤ Usize.max := by
  intro n hn i
  have h0 : output.extra.prod ≠ 0 := by omega
  obtain ⟨idx, hidx, hv, hle⟩ := linear_index_spec n spatial output_dims (dims i) (strides i)
    output_strides (hd i ▸ hod ▸ compat i) (hd i ▸ hs h0 i) (hod ▸ hos h0) (hod ▸ hn)
    (hod ▸ hodfit) (hd i ▸ hfit i)
  exact ⟨idx, hidx, by rw [hv, hd i, hod], hle⟩

/-- The model's buffer, read through `read`, is the write loop over `base` when `read n j i` is
input `i` at `base n i + j`. -/
private lemma writes_eq {k : ℕ} {A : Fin k → Type} {β : Type} (count spatial : ℕ)
    (base : ℕ → Fin k → ℕ) (src : ∀ i, ℕ → A i) (dst : ℕ → β) (inPlace : Bool)
    (f : Option β → (∀ i, A i) → β) (read : ℕ → ℕ → ∀ i, A i)
    (hread : ∀ n j i, read n j i = src i (base n i + j)) :
    (if (spatial == 0 || count == 0) = true then dst else fun slot =>
      if slot < count * spatial then
        f (if inPlace then some (dst slot) else none) (read (slot / spatial) (slot % spatial))
      else dst slot) = blockWrites count spatial base src dst inPlace f := by
  funext slot
  unfold blockWrites
  by_cases hs : slot < count * spatial
  · have hpos : (spatial == 0 || count == 0) = false := by
      have : 0 < count * spatial := by omega
      simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne, ne_eq]
      exact ⟨fun h => by simp [h] at this, fun h => by simp [h] at this⟩
    rw [hpos, ite_eq_right Bool.false_ne_true, ite_eq_left hs, ite_eq_left hs]
    congr 1
    funext i
    exact hread _ _ i
  · rw [ite_eq_right hs]
    split
    · rfl
    · exact ite_eq_right hs

/-- **`Pointwise.execPointwiseMany`** for `apply_many_views`: the buffer is unchanged on a
validation error, otherwise it is the write loop over the block bases; `spatial = 0` returns
before the loop, as does a zero extra count, whose loop is empty. After validation, with the plan
of `many_plan` (`prepareLoop`: the stride tables when the extra count is nonzero) and the views'
storage bound, every block's `broadcast_linear_index` is `inputSlot`, whose product with
`spatial` (the block base the wrapper computes) fits. -/
theorem execPointwiseMany_final {k : ℕ} {α β : Type} (inputs : Fin k → Operand N M)
    (output : Operand N M) (spatial : Std.Usize) (src : Fin k → ℕ → α) (dst : ℕ → β)
    (inPlace : Bool) (f : Option β → (Fin k → α) → β)
    (output_dims : Slice Std.Usize) (dims : Fin k → Slice Std.Usize)
    (hod : vals output_dims = output.extra) (hd : ∀ i, vals (dims i) = (inputs i).extra)
    (hodfit : output.extra.prod ≤ Usize.max) :
    (validateIndexed 0 inputs output = none →
      ∀ (output_strides : Slice Std.Usize) (strides : Fin k → Slice Std.Usize),
      (output.extra.prod ≠ 0 → vals output_strides = extraStrides output.extra) →
      (output.extra.prod ≠ 0 → ∀ i, vals (strides i) = extraStrides (inputs i).extra) →
      (∀ i, (inputs i).extra.prod * spatial.val ≤ Usize.max) →
      ∀ n : Std.Usize, n.val < output.extra.prod → ∀ i, ∃ idx : Std.Usize,
        broadcast_linear_index n output_dims (dims i) (strides i) output_strides = ok (.Ok idx) ∧
        idx.val = PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n.val ∧
        idx.val * spatial.val ≤ Usize.max) ∧
    (execPointwiseMany inputs output spatial.val src dst inPlace f).2 =
      if (validateIndexed 0 inputs output).isSome then dst
      else blockWrites (A := fun _ => α) output.extra.prod spatial.val
        (fun n i => PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n *
          spatial.val) src dst inPlace f := by
  refine ⟨fun hv output_strides strides hos hs hfit => bases_of_compat inputs output spatial
    output_dims output_strides dims strides hod hd hos hs hodfit hfit
    fun i => ((validateIndexed_ok 0 inputs output).mp hv).2 i |>.2, ?_⟩
  cases hv : validateIndexed 0 inputs output with
  | some e => simp [execPointwiseMany, hv]
  | none =>
    have compat i := ((validateIndexed_ok 0 inputs output).mp hv).2 i |>.2
    simp only [execPointwiseMany, hv, Option.isSome_none, Bool.false_or, Bool.false_eq_true,
      ↓reduceIte]
    exact writes_eq (A := fun _ => α) _ _ _ src dst inPlace f _ fun n j i => by
      simp only [readRhs, PencilSpec.Algorithm.Array.MapReduce.inputSlot,
        dite_eq_left (compat i).length_eq]

/-- **`Pointwise.execPointwiseManyOut`** for `pointwise_many_views`: `execPointwiseMany_final` with
the callback `*out = f(refs)`. -/
theorem execPointwiseManyOut_final {k : ℕ} {α β : Type} (inputs : Fin k → Operand N M)
    (output : Operand N M) (spatial : Std.Usize) (src : Fin k → ℕ → α) (dst : ℕ → β)
    (f : (Fin k → α) → β)
    (output_dims : Slice Std.Usize) (dims : Fin k → Slice Std.Usize)
    (hod : vals output_dims = output.extra) (hd : ∀ i, vals (dims i) = (inputs i).extra)
    (hodfit : output.extra.prod ≤ Usize.max) :
    (validateIndexed 0 inputs output = none →
      ∀ (output_strides : Slice Std.Usize) (strides : Fin k → Slice Std.Usize),
      (output.extra.prod ≠ 0 → vals output_strides = extraStrides output.extra) →
      (output.extra.prod ≠ 0 → ∀ i, vals (strides i) = extraStrides (inputs i).extra) →
      (∀ i, (inputs i).extra.prod * spatial.val ≤ Usize.max) →
      ∀ n : Std.Usize, n.val < output.extra.prod → ∀ i, ∃ idx : Std.Usize,
        broadcast_linear_index n output_dims (dims i) (strides i) output_strides = ok (.Ok idx) ∧
        idx.val = PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n.val ∧
        idx.val * spatial.val ≤ Usize.max) ∧
    (execPointwiseManyOut inputs output spatial.val src dst f).2 =
      if (validateIndexed 0 inputs output).isSome then dst
      else blockWrites (A := fun _ => α) output.extra.prod spatial.val
        (fun n i => PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n *
          spatial.val) src dst false fun _ => f :=
  execPointwiseMany_final inputs output spatial src dst false (fun _ => f) output_dims dims hod hd
    hodfit

/-- **`Pointwise.execPointwiseManyInPlace`** for `pointwise_many_in_place_views`:
`execPointwiseMany_final` with the callback `*out = f(out, refs)`. -/
theorem execPointwiseManyInPlace_final {k : ℕ} {α : Type} (inputs : Fin k → Operand N M)
    (output : Operand N M) (spatial : Std.Usize) (src : Fin k → ℕ → α) (dst : ℕ → α)
    (f : α → (Fin k → α) → α)
    (output_dims : Slice Std.Usize) (dims : Fin k → Slice Std.Usize)
    (hod : vals output_dims = output.extra) (hd : ∀ i, vals (dims i) = (inputs i).extra)
    (hodfit : output.extra.prod ≤ Usize.max) :
    (validateIndexed 0 inputs output = none →
      ∀ (output_strides : Slice Std.Usize) (strides : Fin k → Slice Std.Usize),
      (output.extra.prod ≠ 0 → vals output_strides = extraStrides output.extra) →
      (output.extra.prod ≠ 0 → ∀ i, vals (strides i) = extraStrides (inputs i).extra) →
      (∀ i, (inputs i).extra.prod * spatial.val ≤ Usize.max) →
      ∀ n : Std.Usize, n.val < output.extra.prod → ∀ i, ∃ idx : Std.Usize,
        broadcast_linear_index n output_dims (dims i) (strides i) output_strides = ok (.Ok idx) ∧
        idx.val = PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n.val ∧
        idx.val * spatial.val ≤ Usize.max) ∧
    (execPointwiseManyInPlace inputs output spatial.val src dst f).2 =
      if (validateIndexed 0 inputs output).isSome then dst
      else blockWrites (A := fun _ => α) output.extra.prod spatial.val
        (fun n i => PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n *
          spatial.val) src dst true fun left => f (left.getD (dst 0)) :=
  execPointwiseMany_final inputs output spatial src dst true (fun left => f (left.getD (dst 0)))
    output_dims dims hod hd hodfit

/-- **`PointwiseFixed.runFixed`** for `run_fixed` (`pointwise2_views` and the other
fixed entries, whose validation is `validationError order`): the buffer is unchanged on a
validation error, otherwise it is the write loop over the block bases. After validation, with the
plan's stride tables (when the extra count is nonzero) and the views' storage bound, every block's
`broadcast_linear_index` is `inputSlot`, whose product with `spatial` fits. -/
theorem runFixed_final {k : ℕ} {A : Fin k → Type} {β : Type} (inputs : Fin k → Operand N M)
    (output : Operand N M) (spatial : Std.Usize) (src : ∀ i, ℕ → A i) (dst : ℕ → β)
    (order : Order) (error : Option PointwiseError)
    (validated : error = validationError order inputs output) (inPlace : Bool)
    (f : Option β → (∀ i, A i) → β)
    (output_dims : Slice Std.Usize) (dims : Fin k → Slice Std.Usize)
    (hod : vals output_dims = output.extra) (hd : ∀ i, vals (dims i) = (inputs i).extra)
    (hodfit : output.extra.prod ≤ Usize.max) :
    (error = none →
      ∀ (output_strides : Slice Std.Usize) (strides : Fin k → Slice Std.Usize),
      (output.extra.prod ≠ 0 → vals output_strides = extraStrides output.extra) →
      (output.extra.prod ≠ 0 → ∀ i, vals (strides i) = extraStrides (inputs i).extra) →
      (∀ i, (inputs i).extra.prod * spatial.val ≤ Usize.max) →
      ∀ n : Std.Usize, n.val < output.extra.prod → ∀ i, ∃ idx : Std.Usize,
        broadcast_linear_index n output_dims (dims i) (strides i) output_strides = ok (.Ok idx) ∧
        idx.val = PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n.val ∧
        idx.val * spatial.val ≤ Usize.max) ∧
    PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.runFixed inputs output spatial.val src dst
        error inPlace f =
      if error.isSome then dst
      else blockWrites output.extra.prod spatial.val
        (fun n i => PencilSpec.Algorithm.Array.MapReduce.inputSlot (inputs i).extra output.extra n *
          spatial.val) src dst inPlace f := by
  have compat (he : error = none) i :=
    (PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.validation_none order inputs output
      (validated ▸ he)).2 i |>.2
  refine ⟨fun he output_strides strides hos hs hfit => bases_of_compat inputs output spatial
    output_dims output_strides dims strides hod hd hos hs hodfit hfit (compat he), ?_⟩
  cases he : error with
  | some e => simp [PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.runFixed]
  | none =>
    simp only [PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.runFixed, Option.isSome_none,
      Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    exact writes_eq _ _ _ src dst inPlace f _ fun n j i => by
      simp only [PencilSpec.Algorithm.Array.ArrayOps.PointwiseFixed.readInputs,
        PencilSpec.Algorithm.Array.MapReduce.inputSlot, dite_eq_left (compat he i).length_eq]

end PencilSpec.Impl.Array.Layout.Pointwise
