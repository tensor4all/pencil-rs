import PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards
import PencilSpec.Spec.Array.ArrayConstruction

/-! Local array views: the storage length check and the checked lookups of `view.rs`. -/
namespace PencilSpec.Algorithm.Array.LocalAccess

open PencilSpec.Spec.Array.ArrayOps PencilSpec.Spec.Array.ArrayConstruction ArrayLayout
open PencilSpec.Algorithm.Array.TransposeDistributed
open PencilSpec.Algorithm.Array.ArrayOps.GridAndGuards

variable {N M : ℕ} {α β : Type}

/-- The errors of an offset; every lookup turns them into `None`. -/
inductive OffsetError where
  | rankMismatch | outOfBounds | overflow
  deriving DecidableEq

/-! ## `column_major_offset` -/

/-- The loop of `layout_kernel::column_major_offset`. The stride product is checked only when
another axis follows. -/
def offsetLoop (usizeMax stride offset : ℕ) : List ℕ → List ℕ → Except OffsetError ℕ
  | extent :: extents, index :: indices =>
    if extent ≤ index then .error .outOfBounds
    else if usizeMax < index * stride then .error .overflow
    else if usizeMax < offset + index * stride then .error .overflow
    else if extents ≠ [] ∧ usizeMax < stride * extent then .error .overflow
    else offsetLoop usizeMax (stride * extent) (offset + index * stride) extents indices
  | _, _ => .ok offset

def columnMajorOffset (usizeMax : ℕ) (shape indices : List ℕ) : Except OffsetError ℕ :=
  if shape.length ≠ indices.length then .error .rankMismatch
  else offsetLoop usizeMax 1 0 shape indices

lemma offsetLoop_sound (usizeMax stride offset v : ℕ) (shape indices : List ℕ)
    (len : shape.length = indices.length)
    (ok : offsetLoop usizeMax stride offset shape indices = .ok v) :
    ValidExtra shape indices ∧ v = offset + stride * colMajorOffset shape indices := by
  induction shape generalizing indices stride offset with
  | nil => cases indices with
    | nil => cases ok; exact ⟨.nil, by simp [colMajorOffset]⟩
    | cons => simp at len
  | cons n ns ih => cases indices with
    | nil => simp at len
    | cons i is =>
      unfold offsetLoop at ok
      split_ifs at ok with h1 h2 h3 h4
      obtain ⟨valid, eq⟩ := ih _ _ _ (by simpa using len) ok
      exact ⟨.cons (not_le.mp h1) valid, by rw [eq, colMajorOffset]; ring⟩

lemma offsetLoop_complete (usizeMax stride offset : ℕ) (shape indices : List ℕ)
    (valid : ValidExtra shape indices) (small : offset < stride)
    (fits : stride * shape.prod ≤ usizeMax) :
    offsetLoop usizeMax stride offset shape indices =
      .ok (offset + stride * colMajorOffset shape indices) := by
  induction shape generalizing indices stride offset with
  | nil => cases valid; simp [offsetLoop, colMajorOffset]
  | cons n ns ih => cases valid with
    | cons hi his =>
      rename_i i is
      have pos : 0 < ns.prod := by
        have := colMajorOffset_lt_prod ns is his; omega
      have step : offset + i * stride < stride * n := by nlinarith
      have whole : stride * n ≤ stride * (n * ns.prod) :=
        Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ pos)
      rw [List.prod_cons] at fits
      unfold offsetLoop
      rw [ite_eq_right (not_le.mpr hi), ite_eq_right (by omega), ite_eq_right (by omega),
        ite_eq_right (by omega), ih _ _ _ his step (by rw [Nat.mul_assoc]; exact fits),
        colMajorOffset]
      congr 1; ring

/-- For a shape whose size fits, the checked offset succeeds exactly inside the shape. -/
theorem columnMajorOffset_ok (usizeMax : ℕ) (shape indices : List ℕ)
    (fits : shape.prod ≤ usizeMax) (v : ℕ) : columnMajorOffset usizeMax shape indices = .ok v ↔
      ValidExtra shape indices ∧ v = colMajorOffset shape indices := by
  unfold columnMajorOffset
  by_cases len : shape.length = indices.length
  swap
  · rw [ite_eq_left len]
    exact ⟨fun h => (by cases h), fun h => absurd h.1.length_eq.symm len⟩
  rw [ite_eq_right (not_not.mpr len)]
  constructor
  · intro ok
    obtain ⟨valid, eq⟩ := offsetLoop_sound _ _ _ _ _ _ len ok
    exact ⟨valid, by rw [eq]; ring⟩
  · rintro ⟨valid, rfl⟩
    rw [offsetLoop_complete _ _ _ _ _ valid Nat.one_pos (by rw [Nat.one_mul]; exact fits)]
    congr 1; ring

/-! ## Views -/

/-- `AxisPermutation::permute`: memory position `p` takes the value of the logical axis stored
there. -/
def memoryOrder {γ : Type} (axes : Equiv.Perm (Fin N)) (logical : Fin N → γ) : Fin N → γ :=
  fun p => logical (axes p)

theorem memoryOrder_eq {γ : Type} (axes : Equiv.Perm (Fin N)) (logical : Fin N → γ) :
    memoryOrder axes logical = permute axes logical := rfl

/-- A borrowed view on the rank with coordinates `c`. -/
structure View (N M : ℕ) (α : Type) where
  pencil : Pencil N M
  coord : Fin M → ℕ
  extra : List ℕ
  storage : List α

/-- `from_slice` and `from_slice_mut`: `pencil_storage_len`, then `check_storage_len`. -/
def fromSlice (usizeMax : ℕ) (P : Pencil N M) (c : Fin M → ℕ) (extra : List ℕ)
    (storage : List α) : Option (View N M α) :=
  if usizeMax < (P.layout c).localLen * extra.prod then none
  else if storage.length = (P.layout c).localLen * extra.prod then some ⟨P, c, extra, storage⟩
  else none

namespace View
variable (V : View N M α)

/-- `local_offset`: the extra rank, the extra offset, then the spatial offset in memory order. -/
def localOffset (usizeMax : ℕ) (e : List ℕ) (index : Fin N → ℕ) : Except OffsetError ℕ :=
  if e.length ≠ V.extra.length then .error .rankMismatch
  else (columnMajorOffset usizeMax V.extra e).bind fun extraOffset =>
    (columnMajorOffset usizeMax
      (List.ofFn (memoryOrder V.pencil.perm (V.pencil.layout V.coord).ext))
      (List.ofFn (memoryOrder V.pencil.perm index))).bind fun spatialOffset =>
        if usizeMax < extraOffset * (V.pencil.layout V.coord).localLen then .error .overflow
        else if usizeMax < extraOffset * (V.pencil.layout V.coord).localLen + spatialOffset then
          .error .overflow
        else .ok (extraOffset * (V.pencil.layout V.coord).localLen + spatialOffset)

/-- `global_offset`: every coordinate must lie in the local range. -/
def globalOffset (usizeMax : ℕ) (e : List ℕ) (g : Fin N → ℕ) : Option ℕ :=
  if ∀ a, (V.pencil.layout V.coord).lo a ≤ g a ∧ g a < (V.pencil.layout V.coord).hi a then
    match V.localOffset usizeMax e fun a => g a - (V.pencil.layout V.coord).lo a with
    | .ok offset => some offset
    | .error _ => none
  else none

/-- `get_global`. -/
def getGlobal (usizeMax : ℕ) (g : Fin N → ℕ) (e : List ℕ) : Option α :=
  (V.globalOffset usizeMax e g).bind fun offset => V.storage[offset]?

/-- `*get_global_mut(..)? = value`: the new storage, if the index is local. -/
def setGlobal (usizeMax : ℕ) (g : Fin N → ℕ) (e : List ℕ) (value : α) : Option (List α) :=
  (V.globalOffset usizeMax e g).bind fun offset =>
    if offset < V.storage.length then some (V.storage.set offset value) else none

end View

/-- **`ExternalViewLenContract`.** A slice is never longer than `usize::MAX`, so an overflowing
product cannot match. -/
theorem fromSlice_contract (usizeMax : ℕ) (P : Pencil N M) (c : Fin M → ℕ) (extra : List ℕ)
    (storage : List α) (slice : storage.length ≤ usizeMax) :
    ExternalViewLenContract (P.layout c).localLen extra storage.length
      (fromSlice usizeMax P c extra storage).isSome := by
  unfold ExternalViewLenContract fromSlice
  split_ifs with h1 h2 <;> simp <;> omega

lemma extraColMajor_eq (shape e : List ℕ) (valid : ValidExtra shape e) :
    extraColMajor shape e = colMajorOffset shape e := (colMajorOffset_public shape e valid).symm

/-- The checked offset of a view whose storage has the required length. -/
theorem View.globalOffset_some (V : View N M α) (usizeMax : ℕ) (slice : V.storage.length ≤ usizeMax)
    (length : V.storage.length = (V.pencil.layout V.coord).localLen * V.extra.prod)
    (e : List ℕ) (g : Fin N → ℕ) (offset : ℕ) :
    V.globalOffset usizeMax e g = some offset ↔
      ((V.pencil.layout V.coord).inBox g ∧ ValidExtra V.extra e) ∧
        offset = extraColMajor V.extra e * (V.pencil.layout V.coord).localLen +
          (V.pencil.layout V.coord).off g := by
  set L := V.pencil.layout V.coord with hL
  have memory : colMajorOffset (List.ofFn (memoryOrder V.pencil.perm L.ext))
      (List.ofFn (memoryOrder V.pencil.perm fun a => g a - L.lo a)) = L.off g := by
    rw [L.off_eq_finColMajor_mem, ← Transpose.LayoutAndLocal.finColOff_eq_finColMajor,
      Transpose.LayoutAndLocal.finColOff_eq_colMajorOffset]
    rfl
  have product : (List.ofFn (memoryOrder V.pencil.perm L.ext)).prod = L.localLen := by
    rw [List.prod_ofFn, L.localLen_eq_memProd]; rfl
  unfold View.globalOffset
  by_cases box : L.inBox g
  swap
  · rw [ite_eq_right (show ¬ ∀ a, L.lo a ≤ g a ∧ g a < L.hi a from box)]
    exact ⟨fun h => (by cases h), fun h => absurd h.1.1 box⟩
  rw [ite_eq_left (show ∀ a, L.lo a ≤ g a ∧ g a < L.hi a from box)]
  have spatialValid : ValidExtra (List.ofFn (memoryOrder V.pencil.perm L.ext))
      (List.ofFn (memoryOrder V.pencil.perm fun a => g a - L.lo a)) :=
    (Transpose.LayoutAndLocal.forall₂_ofFn _ _).mpr (L.memIdx_lt_memExt box)
  have offLt := L.off_lt_localLen g box
  have positive : 0 < L.localLen := Nat.zero_lt_of_lt offLt
  by_cases valid : ValidExtra V.extra e
  · have extraLt := colMajorOffset_lt_prod V.extra e valid
    have whole : colMajorOffset V.extra e * L.localLen + L.off g < V.storage.length := by
      rw [length, Nat.mul_comm L.localLen]
      have := Nat.mul_le_mul_right L.localLen (Nat.succ_le_of_lt extraLt)
      rw [Nat.succ_mul] at this; omega
    have extraFits : V.extra.prod ≤ usizeMax :=
      le_trans (Nat.le_mul_of_pos_left _ positive) (length ▸ slice)
    have spatialFits : L.localLen ≤ usizeMax :=
      le_trans (Nat.le_mul_of_pos_right _ (Nat.zero_lt_of_lt extraLt)) (length ▸ slice)
    have first := (columnMajorOffset_ok usizeMax V.extra e extraFits _).mpr ⟨valid, rfl⟩
    have second := (columnMajorOffset_ok usizeMax _ _ (product.symm ▸ spatialFits) _).mpr
      ⟨spatialValid, rfl⟩
    have run : V.localOffset usizeMax e (fun a => g a - L.lo a) =
        .ok (colMajorOffset V.extra e * L.localLen + L.off g) := by
      unfold View.localOffset
      rw [ite_eq_right (not_not.mpr valid.length_eq), first]
      simp only [Except.bind]
      rw [← hL, second, memory]
      dsimp only
      rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    rw [run, extraColMajor_eq _ _ valid]
    exact ⟨fun h => ⟨⟨box, valid⟩, (Option.some.inj h).symm⟩, fun h => by rw [h.2]⟩
  · have none : ∀ v, V.localOffset usizeMax e (fun a => g a - L.lo a) ≠ .ok v := by
      intro v ok
      unfold View.localOffset at ok
      split_ifs at ok with len
      cases first : columnMajorOffset usizeMax V.extra e with
      | error => rw [first] at ok; cases ok
      | ok x =>
        unfold columnMajorOffset at first
        split_ifs at first with same
        exact valid (offsetLoop_sound _ _ _ _ _ _ (not_not.mp same) first).1
    cases run : V.localOffset usizeMax e (fun a => g a - L.lo a) with
    | ok v => exact absurd run (none v)
    | error => exact ⟨fun h => (by cases h), fun h => absurd h.1.2 valid⟩

section Access
variable (P : Pencil N M) (c : Fin M → ℕ) (hc : P.Valid c) (extra : List ℕ) (storage : List α)
  (usizeMax : ℕ) (slice : storage.length ≤ usizeMax) (V : View N M α)
  (built : fromSlice usizeMax P c extra storage = some V)

include built in
lemma fromSlice_some : V = ⟨P, c, extra, storage⟩ ∧
    storage.length = (P.layout c).localLen * extra.prod := by
  unfold fromSlice at built
  split_ifs at built with h1 h2
  exact ⟨(Option.some.inj built).symm, h2⟩

/-- The grid of a view: `local_grid` checks the axis lengths and visits physical order. -/
def grid (P : Pencil N M) (c : Fin M → ℕ) (axes : Fin N → List β) :
    Option (Fin (P.layout c).localLen → Fin N → Option β) :=
  if validateAxisLengths P.globalShape axes then
    some fun i a => (fun a j => (axes a)[j]?) a ((P.layout c).lo a +
      (stateAt (P.layout c) (fun a j => (axes a)[j]?) i.val).memIdx ((P.layout c).perm.symm a))
  else none

include slice built hc in
/-- **`PublicLocalAccess`**, with `StorageFactorization` and `LocalLookupContract`: a constructed
view returns exactly the owned elements, from the slots that the storage order and the grid use. -/
theorem view_publicLocalAccess (axes : Fin N → List β) :
    ∃ (L : PencilSpec.Spec.Array.Distribution.LocalStorageLayout (Point P.toPencilDist c extra)
        (P.layout c).localLen extra.prod) (length : storage.length =
          (P.layout c).localLen * extra.prod),
      PublicLocalAccess P.perm (spatialOrder P c hc) L (fun i =>
          storage[i.val]'(by rw [length]; exact i.isLt))
        (V.getGlobal usizeMax) (fun a => (axes a).length) (fun a j => (axes a)[j]?)
        (grid P c axes) := by
  obtain ⟨rfl, length⟩ := fromSlice_some P c extra storage usizeMax V built
  obtain ⟨L, slots⟩ := factoredLayout_exists (spatialOrder P c hc) extra
  have spatial : PublicSpatialLayoutContract P.perm (spatialOrder P c hc) ∧
      LocalGridContract (spatialOrder P c hc) (fun a => (axes a).length)
        (fun a j => (axes a)[j]?) (grid P c axes) := by
    unfold grid
    by_cases ok : validateAxisLengths P.globalShape axes = true
    · rw [ite_eq_left ok]; exact localGridIter_refines_spec P c hc axes ok
    · rw [ite_eq_right ok]
      have shape : validateAxisLengths P.globalShape
          (fun a => List.replicate (P.globalShape a) ()) = true := by
        simp [validateAxisLengths]
      exact ⟨(localGridIter_refines_spec P c hc _ shape).1,
        axisLengthMismatch P c hc axes (Bool.eq_false_iff.mpr ok)⟩
  refine ⟨L, length, spatial.1, slots, fun g e v => ?_, spatial.2⟩
  unfold View.getGlobal
  rw [Option.bind_eq_some_iff]
  constructor
  · rintro ⟨offset, h, read⟩
    obtain ⟨⟨box, valid⟩, rfl⟩ :=
      (View.globalOffset_some ⟨P, c, extra, storage⟩ usizeMax slice length e g offset).mp h
    have own : P.toPencilDist.Owns c g := (P.toPencilDist_owns_iff c g).mpr ⟨hc, box⟩
    refine ⟨⟨own, valid⟩, ?_⟩
    have slot := slots ⟨(g, e), own, valid⟩
    obtain ⟨lt, read⟩ := List.getElem?_eq_some_iff.mp read
    rw [← read]
    congr 1
    exact slot.symm
  · rintro ⟨⟨own, valid⟩, rfl⟩
    have box := ((P.toPencilDist_owns_iff c g).mp own).2
    refine ⟨_, (View.globalOffset_some ⟨P, c, extra, storage⟩ usizeMax slice length e g _).mpr
      ⟨⟨box, valid⟩, rfl⟩, ?_⟩
    have slot := slots ⟨(g, e), own, valid⟩
    rw [List.getElem?_eq_some_iff]
    refine ⟨?_, ?_⟩
    · refine lt_of_eq_of_lt slot.symm (lt_of_lt_of_eq (L.slot _).isLt length.symm)
    · congr 1; exact slot.symm

include slice built hc in
/-- **`MutableViewWrite`**: a write through `get_global_mut` succeeds exactly at an owned index with
valid extra indices, and updates only its slot. -/
theorem view_write (g : Fin N → ℕ) (e : List ℕ) (value : α) :
    ∃ (L : PencilSpec.Spec.Array.Distribution.LocalStorageLayout (Point P.toPencilDist c extra)
        (P.layout c).localLen extra.prod) (length : storage.length =
          (P.layout c).localLen * extra.prod),
      StorageFactorization (spatialOrder P c hc) L ∧
      ((V.setGlobal usizeMax g e value).isSome ↔
        P.toPencilDist.Owns c g ∧ ValidExtra extra e) ∧
      ∀ after, V.setGlobal usizeMax g e value = some after →
        ∃ (h : P.toPencilDist.Owns c g ∧ ValidExtra extra e) (same : after.length = storage.length),
          MutableViewWrite L ⟨(g, e), h⟩ (fun i => storage[i.val]'(by rw [length]; exact i.isLt))
            (fun i => after[i.val]'(by rw [same, length]; exact i.isLt)) value := by
  obtain ⟨rfl, length⟩ := fromSlice_some P c extra storage usizeMax V built
  obtain ⟨L, slots⟩ := factoredLayout_exists (spatialOrder P c hc) extra
  have some_iff := View.globalOffset_some ⟨P, c, extra, storage⟩ usizeMax slice length e g
  have owned (box : (P.layout c).inBox g) : P.toPencilDist.Owns c g :=
    (P.toPencilDist_owns_iff c g).mpr ⟨hc, box⟩
  refine ⟨L, length, slots, ⟨fun h => ?_, fun h => ?_⟩, fun after h => ?_⟩
  · obtain ⟨after, h⟩ := Option.isSome_iff_exists.mp h
    obtain ⟨offset, h, -⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨box, valid⟩, -⟩ := (some_iff offset).mp h
    exact ⟨owned box, valid⟩
  · have box := ((P.toPencilDist_owns_iff c g).mp h.1).2
    have offset := (some_iff _).mpr ⟨⟨box, h.2⟩, rfl⟩
    have inside : extraColMajor extra e * (P.layout c).localLen + (P.layout c).off g <
        storage.length :=
      lt_of_eq_of_lt (slots ⟨(g, e), h⟩).symm (lt_of_lt_of_eq (L.slot _).isLt length.symm)
    unfold View.setGlobal
    rw [offset]
    simp [inside]
  · obtain ⟨offset, h, write⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨box, valid⟩, rfl⟩ := (some_iff offset).mp h
    split_ifs at write with inside
    obtain rfl := Option.some.inj write
    refine ⟨⟨owned box, valid⟩, List.length_set, ?_⟩
    have slot := slots ⟨(g, e), owned box, valid⟩
    funext i
    rw [List.getElem_set, Function.update_apply]
    have : (extraColMajor extra e * (P.layout c).localLen + (P.layout c).off g = i.val) ↔
        i = L.slot ⟨(g, e), owned box, valid⟩ :=
      ⟨fun h => Fin.ext (h.symm.trans slot.symm), fun h => by rw [h]; exact slot.symm⟩
    simp only [this]

end Access

end PencilSpec.Algorithm.Array.LocalAccess
