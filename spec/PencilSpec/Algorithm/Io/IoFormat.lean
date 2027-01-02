import PencilSpec.Spec.Array.Distribution
import PencilSpec.Spec.Array.ArrayOps
import PencilSpec.Spec.Io.IoPersistence
import PencilSpec.Algorithm.Array.ArrayLayout
import PencilSpec.Algorithm.Array.Transpose.LayoutAndLocal
import PencilSpec.Algorithm.Array.Transpose.FusedPlan
import PencilSpec.Algorithm.Array.TransposeDistributed
import PencilSpec.Algorithm.Array.Preflight

/-! The logical file order is independent of both the process grid and each rank's memory
permutation. -/
namespace PencilSpec.Algorithm.Io.IoFormat

open PencilSpec.Algorithm.Array

open PencilSpec.Spec.Array.Distribution PencilSpec.Spec.Array.ArrayOps PencilSpec.Spec.Io.IoPersistence
open ArrayLayout

variable {α : Type} {N Mw Mr count width cap : ℕ}

/-! ## Size checks -/

def elementCountImpl (cap : ℕ) (dims : List ℕ) :=
  if 0 ∈ dims then some 0 else checkedPrefixProduct cap 1 dims

theorem checkedPrefix_eq {acc : ℕ} (fits : acc ≤ cap) {ds : List ℕ} (nz : 0 ∉ ds) :
    checkedPrefixProduct cap acc ds = if acc * ds.prod ≤ cap then some (acc * ds.prod) else none := by
  induction ds generalizing acc with
  | nil => simp [checkedPrefixProduct, fits]
  | cons d ds ih =>
    have pos : 0 < ds.prod := Nat.pos_of_ne_zero (fun h => nz (List.mem_cons_of_mem _
      (List.prod_eq_zero_iff.mp h)))
    rw [checkedPrefixProduct, List.prod_cons, ← mul_assoc]
    split
    · exact ih (by assumption) (fun h => nz (List.mem_cons_of_mem _ h))
    · rename_i tooBig
      exact (ite_eq_right (fun h => tooBig ((Nat.le_mul_of_pos_right _ pos).trans h))).symm

theorem elementCountImpl_refines_spec (hc : 0 < cap) (dims : List ℕ) :
    ZeroFirstCheckedProductSpec cap dims (elementCountImpl cap dims) := by
  unfold elementCountImpl ZeroFirstCheckedProductSpec
  split
  · rfl
  · rename_i nz; rw [checkedPrefix_eq (acc := 1) hc nz, one_mul]

theorem overflowing_prefix :
    elementCountImpl (2^64 - 1) [2^32, 2^32, 0] = some 0 ∧
    checkedPrefixProduct (2^64 - 1) 1 [2^32, 2^32, 0] = none := by decide

/-- `format::canonical_dims_with`: the canonical `[extra..., spatial...]` dims, or `none` for
rank 0 or a rank above the protocol limit 1024 (`IoError::SizeLimit { what = "logical rank" }`). -/
def canonicalDimsWith (extra spatial : List ℕ) : Option (List ℕ) :=
  let rank := extra.length + spatial.length
  if rank = 0 ∨ 1024 < rank then none else some (extra ++ spatial)

def logicalDims (extra spatial : List ℕ) : Option (List ℕ) :=
  (canonicalDimsWith extra spatial).map fun dims => dims.rotateLeft extra.length

theorem rotateLeft_canonicalDims (extra spatial : List ℕ) :
    (extra ++ spatial).rotateLeft extra.length = spatial ++ extra := by
  unfold List.rotateLeft
  dsimp only
  cases spatial with
  | nil => simp
  | cons d ds =>
    rw [Nat.mod_eq_of_lt (by simp : extra.length < (extra ++ d :: ds).length),
      List.take_left, List.drop_left]
    split
    · rename_i h
      have : extra = [] := List.length_eq_zero_iff.mp (by simp at h; omega)
      simp [this]
    · rfl

theorem canonicalDimsWith_eq_some (extra spatial : List ℕ) :
    canonicalDimsWith extra spatial = some (extra ++ spatial) ↔
      0 < extra.length + spatial.length ∧ extra.length + spatial.length ≤ 1024 := by
  unfold canonicalDimsWith
  by_cases h : extra.length + spatial.length = 0 ∨ 1024 < extra.length + spatial.length
  · rw [ite_eq_left h]
    constructor
    · intro heq; cases heq
    · rintro ⟨hpos, hle⟩
      rcases h with hz | hhi <;> omega
  · rw [ite_eq_right h]
    constructor
    · intro _
      have hpos : ¬ extra.length + spatial.length ≤ 0 := by
        intro hle0; exact h (Or.inl (Nat.le_zero.mp hle0))
      have hle : ¬ 1024 < extra.length + spatial.length := fun hhi => h (Or.inr hhi)
      omega
    · intro _; rfl

theorem logicalDims_eq (extra spatial : List ℕ) (h0 : 0 < extra.length + spatial.length)
    (hle : extra.length + spatial.length ≤ 1024) :
    logicalDims extra spatial = some (spatial ++ extra) := by
  have h := (canonicalDimsWith_eq_some extra spatial).2 ⟨h0, hle⟩
  unfold logicalDims
  rw [h]
  exact congrArg some (rotateLeft_canonicalDims extra spatial)

theorem indices_roundTrip (dims : List ℕ) (n : ℕ) (hn : n < dims.prod) :
    ValidExtra dims (colMajorDecode dims n) ∧ colMajorOffset dims (colMajorDecode dims n) = n :=
  ⟨colMajorDecode_inBounds _ _ hn, colMajorOffset_decode _ _ hn⟩

theorem bounds_append {ds es xs ys : List ℕ} (left : ValidExtra ds xs)
    (right : ValidExtra es ys) : ValidExtra (ds ++ es) (xs ++ ys) := by
  induction left with
  | nil => exact right
  | cons h _ ih => exact .cons h ih

private theorem offset_append {ds xs : List ℕ} (h : ValidExtra ds xs) (es ys : List ℕ) :
    colMajorOffset (ds ++ es) (xs ++ ys) = colMajorOffset ds xs + ds.prod * colMajorOffset es ys := by
  induction h with
  | nil => simp [colMajorOffset]
  | cons h _ ih => simp only [List.cons_append, colMajorOffset, List.prod_cons, ih, mul_add,
      mul_assoc, add_assoc]

/-! ## Local packing and decode -/

abbrev Bytes := List UInt8

def CodecValid (width : ℕ) (encode : α → Bytes) (decode : Bytes → α) : Prop :=
  ∀ x, (encode x).length = width ∧ decode (encode x) = x

/-- The logical extents and permutation determine the physical shape by construction. The extra
indices always follow the spatial ones. -/
structure PhysicalDecodePlan (N : ℕ) where
  spatial : Fin N → ℕ
  perm : Equiv.Perm (Fin N)
  extra : List ℕ

namespace PhysicalDecodePlan

/-- The logical `[spatial..., extra...]` shape of a constructed plan; `packView` rejects a rank that
`canonicalDimsWith` rejects. -/
def logical (p : PhysicalDecodePlan N) := List.ofFn p.spatial ++ p.extra

def physical (p : PhysicalDecodePlan N) := List.ofFn (p.spatial ∘ p.perm) ++ p.extra

def slot (p : PhysicalDecodePlan N) (x : Fin N → ℕ) (e : List ℕ) :=
  colMajorOffset p.physical (List.ofFn (x ∘ p.perm) ++ e)

theorem same_count (p : PhysicalDecodePlan N) : p.physical.prod = p.logical.prod := by
  simp [physical, logical, List.prod_ofFn, Function.comp_def, Equiv.prod_comp]

end PhysicalDecodePlan

theorem spatial_bounds {d x : Fin N → ℕ} (h : ∀ i, x i < d i) :
    ValidExtra (List.ofFn d) (List.ofFn x) := by
  apply List.forall₂_iff_get.mpr
  exact ⟨by simp, fun i hi _ => by simp only [List.get_ofFn]; exact h ⟨i, by simpa using hi⟩⟩

private theorem physical_bounds (p : PhysicalDecodePlan N) {x : Fin N → ℕ} {e : List ℕ}
    (hx : ∀ i, x i < p.spatial i) (he : ValidExtra p.extra e) :
    ValidExtra p.physical (List.ofFn (x ∘ p.perm) ++ e) :=
  bounds_append (spatial_bounds (fun i => hx (p.perm i))) he

theorem PhysicalDecodePlan.slot_lt (p : PhysicalDecodePlan N) {x : Fin N → ℕ} {e : List ℕ}
    (hx : ∀ i, x i < p.spatial i) (he : ValidExtra p.extra e) : p.slot x e < p.logical.prod :=
  p.same_count ▸ colMajorOffset_lt_prod _ _ (physical_bounds p hx he)

def reorder (perm : Equiv.Perm (Fin N)) (indices : List ℕ) : List ℕ :=
  List.ofFn (fun i => indices[(perm i).val]?.getD 0) ++ indices.drop N

private theorem reorder_coord (perm : Equiv.Perm (Fin N)) (x : Fin N → ℕ) (e : List ℕ) :
    reorder perm (List.ofFn x ++ e) = List.ofFn (x ∘ perm) ++ e := by
  have drop : (List.ofFn x ++ e).drop N = e := by simp
  rw [reorder, drop]
  congr 2
  funext i
  rw [List.getElem?_append_left (by simp), List.getElem?_ofFn, dite_eq_left (perm i).isLt]
  rfl

def packView (p : PhysicalDecodePlan N) (encode : α → Bytes) (src : ℕ → α)
    (len width cap : ℕ) : Option Bytes :=
  match canonicalDimsWith p.extra (List.ofFn p.spatial) with
  | none => none
  | some dims =>
    match elementCountImpl cap dims with
    | none => none
    | some elements =>
      if elements ≠ len ∨ elements * width > cap then none else
        some ((List.range elements).flatMap fun n => encode (src (colMajorOffset p.physical
          (reorder p.perm (colMajorDecode p.logical n)))))

theorem packed_byte (f : ℕ → Bytes) (fixed : ∀ i, (f i).length = width)
    (start len i b : ℕ) (hi : i < len) (hb : b < width) :
    ((List.range' start len).flatMap f)[width * i + b]? = (f (start + i))[b]? := by
  induction len generalizing start i with
  | zero => omega
  | succ len ih =>
    rw [List.range'_succ, List.flatMap_cons]
    cases i with
    | zero => simp [List.getElem?_append_left, fixed, hb]
    | succ i =>
      rw [Nat.mul_succ, List.getElem?_append_right (by rw [fixed]; omega), fixed,
        show width * i + width + b - width = width * i + b by omega, ih _ _ (by omega)]
      congr 2; omega

variable {encode : α → Bytes} {decode : Bytes → α}

private theorem canonical_count (p : PhysicalDecodePlan N) (hc : 0 < cap)
    {dims : List ℕ} (hcanon : canonicalDimsWith p.extra (List.ofFn p.spatial) = some dims) :
    elementCountImpl cap dims = if p.logical.prod ≤ cap then some p.logical.prod else none := by
  have hdims : dims = p.extra ++ List.ofFn p.spatial := by
    by_cases hbad : p.extra.length + (List.ofFn p.spatial).length = 0 ∨
        1024 < p.extra.length + (List.ofFn p.spatial).length
    · simp only [canonicalDimsWith, hbad, ↓reduceIte] at hcanon
      cases hcanon
    · simp only [canonicalDimsWith, hbad, ↓reduceIte] at hcanon
      cases hcanon
      rfl
  subst hdims
  have eq : (p.extra ++ List.ofFn p.spatial).prod = p.logical.prod := by
    simp [PhysicalDecodePlan.logical, List.prod_append, mul_comm]
  rw [show elementCountImpl cap (p.extra ++ List.ofFn p.spatial) = _ from
    elementCountImpl_refines_spec hc _, eq]
  split
  · rename_i hz; rw [← eq, List.prod_eq_zero hz]; simp
  · rfl

/-- Valid storage and representable products suffice for a pack of exactly `elements * width`
bytes, including the empty payload. -/
theorem packView_exists (p : PhysicalDecodePlan N) (src : ℕ → α)
    (codec : CodecValid width encode decode) (hc : 0 < cap) (fits : p.logical.prod ≤ cap)
    (payload : p.logical.prod * width ≤ cap)
    (rankOk : 0 < N + p.extra.length ∧ N + p.extra.length ≤ 1024) :
    ∃ bytes, packView p encode src p.physical.prod width cap = some bytes ∧
      bytes.length = p.physical.prod * width := by
  have hlen : (List.ofFn p.spatial).length = N := by simp
  have hcanon : canonicalDimsWith p.extra (List.ofFn p.spatial) =
      some (p.extra ++ List.ofFn p.spatial) := by
    rw [canonicalDimsWith_eq_some, hlen]
    constructor <;> omega
  rw [PhysicalDecodePlan.same_count]
  simp only [packView, hcanon, canonical_count p hc hcanon, ite_eq_left fits,
    ne_eq, not_true_eq_false, false_or, not_lt.mpr payload, ↓reduceIte]
  refine ⟨_, rfl, ?_⟩
  simp only [List.length_flatMap, (codec _).1, List.map_const', List.length_range,
    List.sum_replicate_nat]

theorem logical_bounds (p : PhysicalDecodePlan N) {x : Fin N → ℕ} {e : List ℕ}
    (hx : ∀ i, x i < p.spatial i) (he : ValidExtra p.extra e) :
    ValidExtra p.logical (List.ofFn x ++ e) := by
  rw [PhysicalDecodePlan.logical]; exact bounds_append (spatial_bounds hx) he

theorem packView_at_logical_coord (p : PhysicalDecodePlan N) (src : ℕ → α)
    {len : ℕ} {bytes : Bytes} (codec : CodecValid width encode decode) (hc : 0 < cap)
    (packed : packView p encode src len width cap = some bytes)
    {x : Fin N → ℕ} {e : List ℕ} (hx : ∀ i, x i < p.spatial i) (he : ValidExtra p.extra e)
    {b : ℕ} (hb : b < width) :
    bytes[width * colMajorOffset p.logical (List.ofFn x ++ e) + b]? = (encode (src (p.slot x e)))[b]? := by
  have valid := logical_bounds p hx he
  rw [packView] at packed
  cases hcanon : canonicalDimsWith p.extra (List.ofFn p.spatial) with
  | none => simp [hcanon] at packed
  | some dims =>
    simp only [hcanon] at packed
    rw [canonical_count p hc hcanon] at packed
    by_cases hfit : p.logical.prod ≤ cap
    · rw [ite_eq_left hfit] at packed
      dsimp only at packed
      split at packed; · contradiction
      cases packed
      rw [List.range_eq_range', packed_byte _ (fun _ => (codec _).1) _ _ _ _
        (colMajorOffset_lt_prod _ _ valid) hb, zero_add,
        colMajorDecode_offset _ _ valid, reorder_coord]
      rfl
    · rw [ite_eq_right hfit] at packed
      cases packed

def PhysicalDecodePlan.decodeAt (p : PhysicalDecodePlan N) (decode : Bytes → α)
    (bytes : Bytes) (width flat : ℕ) : α :=
  let logicalCoord := reorder p.perm.symm (colMajorDecode p.physical flat)
  decode ((bytes.drop (width * colMajorOffset p.logical logicalCoord)).take width)

def PhysicalDecodePlan.decodeInto (p : PhysicalDecodePlan N) (decode : Bytes → α)
    (bytes : Bytes) (width : ℕ) : List α :=
  (List.range p.physical.prod).map (p.decodeAt decode bytes width)

theorem decodeFrom (p : PhysicalDecodePlan N) (codec : CodecValid width encode decode)
    {bytes : Bytes} {x : Fin N → ℕ} {e : List ℕ} (hx : ∀ i, x i < p.spatial i)
    (he : ValidExtra p.extra e) {v : α}
    (placed : ∀ b < width, bytes[width * colMajorOffset p.logical (List.ofFn x ++ e) + b]? =
      (encode v)[b]?) : p.decodeAt decode bytes width (p.slot x e) = v := by
  have unpermute : (x ∘ p.perm) ∘ p.perm.symm = x := by funext i; simp
  have slice : (bytes.drop (width * colMajorOffset p.logical (List.ofFn x ++ e))).take width =
      encode v := List.ext_getElem? fun b => by
    rw [List.getElem?_take, List.getElem?_drop]
    split
    · exact placed _ ‹_›
    · exact (List.getElem?_eq_none (by rw [(codec v).1]; omega)).symm
  simp only [PhysicalDecodePlan.decodeAt, PhysicalDecodePlan.slot,
    colMajorDecode_offset _ _ (physical_bounds p hx he),
    reorder_coord, unpermute, slice, (codec v).2]

private theorem decode_at_slot (p : PhysicalDecodePlan N) (decode : Bytes → α)
    (bytes : Bytes) (width : ℕ) {x : Fin N → ℕ} {e : List ℕ}
    (hx : ∀ i, x i < p.spatial i) (he : ValidExtra p.extra e) :
    (p.decodeInto decode bytes width)[p.slot x e]? = some (p.decodeAt decode bytes width (p.slot x e)) := by
  have lt : p.slot x e < p.physical.prod := colMajorOffset_lt_prod _ _ (physical_bounds p hx he)
  simp [PhysicalDecodePlan.decodeInto, lt]

theorem different_permutations :
    let writer : PhysicalDecodePlan 2 := ⟨fun _ => 2, Equiv.swap 0 1, []⟩
    let reader : PhysicalDecodePlan 2 := ⟨fun _ => 2, Equiv.refl _, []⟩
    packView writer (fun x => [x]) UInt8.ofNat 4 1 4 = some [0, 2, 1, 3] ∧
    reader.decodeInto (fun bytes => bytes.headD 0) [0, 2, 1, 3] 1 = [0, 2, 1, 3] ∧
    writer.decodeInto (fun bytes => bytes.headD 0) [0, 2, 1, 3] 1 = [0, 1, 2, 3] := by
  decide

theorem decodeInto_inverts_packView (writer reader : PhysicalDecodePlan N)
    (shape : writer.spatial = reader.spatial) (extra : writer.extra = reader.extra)
    {src : ℕ → α} {len : ℕ} {bytes : Bytes} (codec : CodecValid width encode decode) (hc : 0 < cap)
    (packed : packView writer encode src len width cap = some bytes)
    {x : Fin N → ℕ} {e : List ℕ} (hx : ∀ i, x i < writer.spatial i) (he : ValidExtra writer.extra e) :
    (reader.decodeInto decode bytes width)[reader.slot x e]? = some (src (writer.slot x e)) := by
  have hr : ∀ i, x i < reader.spatial i := shape ▸ hx
  have er : ValidExtra reader.extra e := extra ▸ he
  rw [decode_at_slot _ _ _ _ hr er]
  refine congrArg some (decodeFrom reader codec hr er fun b hb => ?_)
  rw [show reader.logical = writer.logical by simp [PhysicalDecodePlan.logical, shape, extra]]
  exact packView_at_logical_coord writer src codec hc packed hx he hb

def PhysicalDecodePlan.combined (p : PhysicalDecodePlan N) (count : ℕ) :=
  { p with extra := p.extra ++ [count] }

def PhysicalDecodePlan.decodeIntoMembers (p : PhysicalDecodePlan N) (decode : Bytes → α)
    (bytes : Bytes) (width perMember : ℕ) (i : Fin count) (slot : ℕ) : α :=
  (p.combined count).decodeAt decode bytes width (i.val * perMember + slot)

private theorem member_slot (p : PhysicalDecodePlan N) {x : Fin N → ℕ} {e : List ℕ}
    (hx : ∀ j, x j < p.spatial j) (he : ValidExtra p.extra e) (i : Fin count) :
    (p.combined count).slot x (e ++ [i.val]) = i.val * p.logical.prod + p.slot x e := by
  have h := p.same_count ▸ offset_append (physical_bounds p hx he) [count] [i.val]
  simp only [PhysicalDecodePlan.slot, PhysicalDecodePlan.physical, PhysicalDecodePlan.combined,
    List.append_assoc, colMajorOffset, mul_zero, add_zero] at h ⊢
  rw [h, Nat.add_comm, Nat.mul_comm]

/-- `members` is the concatenation of equal-length physical slices in member order. Accessors are
total, but the theorem only reads valid member slots. -/
def collectionPack (members : ℕ → ℕ → α) (perMember flat : ℕ) :=
  members (flat / perMember) (flat % perMember)

theorem decodeIntoMembers_inverts_collectionPack [NeZero count]
    (writers readers : Fin count → PhysicalDecodePlan N)
    (sameW : ∀ i, writers i = writers 0) (sameR : ∀ i, readers i = readers 0)
    (shape : (writers 0).spatial = (readers 0).spatial) (extra : (writers 0).extra = (readers 0).extra)
    (members : ℕ → ℕ → α) {perMember len : ℕ} {bytes : Bytes}
    (size : perMember = (writers 0).logical.prod) (total : perMember * count = len)
    (codec : CodecValid width encode decode) (hc : 0 < cap)
    (packed : packView ((writers 0).combined count) encode (collectionPack members perMember)
      len width cap = some bytes)
    (i : Fin count) {x : Fin N → ℕ} {e : List ℕ} (hx : ∀ j, x j < (writers 0).spatial j)
    (he : ValidExtra (writers 0).extra e) :
    (readers 0).decodeIntoMembers decode bytes width perMember i ((readers i).slot x e) =
      members i.val ((writers i).slot x e) := by
  subst len
  have hr : ∀ j, x j < (readers 0).spatial j := shape ▸ hx
  have er : ValidExtra (readers 0).extra e := extra ▸ he
  have hi : ValidExtra [count] [i.val] := .cons i.isLt .nil
  have h := decodeInto_inverts_packView ((writers 0).combined count) ((readers 0).combined count)
    shape (by simp [PhysicalDecodePlan.combined, extra]) codec hc packed hx (bounds_append he hi)
  have eq : (readers 0).logical.prod = perMember := by
    simp [size, PhysicalDecodePlan.logical, shape, extra]
  have bound : (writers 0).slot x e < perMember :=
    size ▸ (writers 0).same_count ▸ colMajorOffset_lt_prod _ _ (physical_bounds _ hx he)
  rw [decode_at_slot ((readers 0).combined count) _ _ _ hr (bounds_append er hi),
    member_slot _ hr er, member_slot _ hx he, eq, ← size, collectionPack,
    Nat.add_comm (i.val * perMember) ((writers 0).slot x e),
    Nat.add_mul_div_right _ _ (Nat.zero_lt_of_lt bound),
    Nat.div_eq_of_lt bound, Nat.zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt bound] at h
  rw [sameW i, sameR i]; exact Option.some.inj h

/-! ## Byte-axis placement and logical round-trip -/

def mpiSubarrayDims (global extra : List ℕ) (width : ℕ) := (global ++ extra).reverse ++ [width]

def mpiSubarrayLocal (spatial extra : List ℕ) (width : ℕ) := (spatial ++ extra).reverse ++ [width]

def mpiSubarrayStarts (starts : List ℕ) (extraRank : ℕ) :=
  (starts ++ List.replicate extraRank 0).reverse ++ [0]

theorem mpiSubarray_byte_offset {global extra g e : List ℕ} (hg : ValidExtra global g)
    (he : ValidExtra extra e) {b : ℕ} (_hb : b < width) :
    rowMajorOffset (mpiSubarrayDims global extra width) ((g ++ e).reverse ++ [b]) =
      width * colMajorOffset (global ++ extra) (g ++ e) + b := by
  have valid := bounds_append hg he
  have eq := hdf5_axis_reversal (colMajorOffset_public _) valid
  have lengths : (g ++ e).reverse.length = (global ++ extra).reverse.length := by
    rw [List.length_reverse, List.length_reverse]; exact valid.length_eq
  rw [eq, mpiSubarrayDims, rowMajorOffset, List.zipWith_append lengths, List.foldl_append, add_comm]
  rfl

private theorem add_zeros (e : List ℕ) :
    (List.replicate e.length 0).zipWith (· + ·) e = e := by
  induction e <;> simp_all [List.replicate_succ]

theorem mpiSubarray_starts (starts x : Fin N → ℕ) (e : List ℕ) (b : ℕ) :
    (mpiSubarrayStarts (List.ofFn starts) e.length).zipWith (· + ·)
      ((List.ofFn x ++ e).reverse ++ [b]) =
      (List.ofFn (fun i => starts i + x i) ++ e).reverse ++ [b] := by
  have eq : (List.ofFn starts).zipWith (· + ·) (List.ofFn x) =
      List.ofFn (fun i => starts i + x i) := by
    apply List.ext_getElem
    · simp
    intro i hi hj; simp only [List.getElem_zipWith, List.getElem_ofFn]
  rw [mpiSubarrayStarts, List.zipWith_append (by simp), ← List.reverse_zipWith (by simp),
    List.zipWith_append (by simp), eq, add_zeros]
  simp

structure MpiLayout where
  global : List ℕ
  spatial : List ℕ
  starts : List ℕ
  empty : Bool

def buildMpiLayout (global spatial starts : Fin N → ℕ) (extra : List ℕ)
    (localElements width : ℕ) : Option MpiLayout :=
  let bytes := localElements * width
  let g := mpiSubarrayDims (List.ofFn global) extra width
  let l := mpiSubarrayLocal (List.ofFn spatial) extra width
  let s := mpiSubarrayStarts (List.ofFn starts) extra.length
  if bytes ≤ PublicMpiByteLimit ∧ N + extra.length + 1 ≤ 1024 ∧
      (g ++ l ++ s).all (· ≤ PublicMpiByteLimit) then
    some ⟨g, l, s, bytes == 0 || extra.contains 0⟩
  else none

theorem mpiLayout_validated (global spatial starts : Fin N → ℕ) (extra : List ℕ)
    (localElements width : ℕ) (layout : MpiLayout)
    (built : buildMpiLayout global spatial starts extra localElements width = some layout) :
    let bytes := localElements * width
    bytes ≤ 2^31 - 1 ∧ N + extra.length + 1 ≤ 1024 ∧
    (∀ x ∈ layout.global ++ layout.spatial ++ layout.starts, x ≤ 2^31 - 1) ∧
    (layout.empty = true ↔ bytes = 0 ∨ 0 ∈ extra) := by
  unfold buildMpiLayout at built
  dsimp only at built
  split at built
  · rename_i h; cases built
    exact ⟨h.1, h.2.1, fun x hx => of_decide_eq_true (List.all_eq_true.mp h.2.2 x hx), by simp⟩
  · contradiction

theorem empty_still_checks_dimensions :
    buildMpiLayout (fun _ : Fin 1 => 2^31) (fun _ => 0) (fun _ => 0) [0] 0 4 = none ∧
    (buildMpiLayout (fun _ : Fin 1 => 5) (fun _ => 0) (fun _ => 5) [] 0 4).map MpiLayout.empty =
      some true := by decide

/-- The byte bound uses `local_elements`, not the product of the spatial and extra extents:
a unit local element fits even when the extents differ, and a local element count above the limit
is rejected. -/
theorem local_elements_bound :
    buildMpiLayout (fun _ : Fin 1 => 5) (fun _ => 1) (fun _ => 0) [] (2^31) 1 = none ∧
    (buildMpiLayout (fun _ : Fin 1 => 5) (fun _ => 1) (fun _ => 0) [] 1 1).isSome = true := by
  decide

/-- `canonical_dims_with` rejects rank 0 and rank above 1024, and accepts rank 1024. -/
theorem canonical_dims_rank_rejection :
    canonicalDimsWith [] [] = none ∧
    logicalDims [] [] = none ∧
    canonicalDimsWith (List.replicate 1025 1) [] = none ∧
    canonicalDimsWith (List.replicate 1024 1) [] = some (List.replicate 1024 1) ∧
    logicalDims [2] [3] = some [3, 2] := by
  refine ⟨rfl, by unfold logicalDims; rfl, ?_, ?_, by decide⟩
  · have hc : (List.replicate 1025 (1 : ℕ)).length + ([] : List ℕ).length = 0 ∨
        1024 < (List.replicate 1025 (1 : ℕ)).length + ([] : List ℕ).length := by
      rw [List.length_replicate, List.length_nil, Nat.add_zero]; omega
    unfold canonicalDimsWith
    dsimp only
    rw [ite_eq_left hc]
  · have hc : ¬ ((List.replicate 1024 (1 : ℕ)).length + ([] : List ℕ).length = 0 ∨
        1024 < (List.replicate 1024 (1 : ℕ)).length + ([] : List ℕ).length) := by
      rw [List.length_replicate, List.length_nil, Nat.add_zero]; omega
    unfold canonicalDimsWith
    dsimp only
    rw [ite_eq_right hc, List.append_nil]

section AcrossGrids
variable {M : ℕ} (P : PencilDist N M) (perm : Equiv.Perm (Fin N)) (extra : List ℕ)

/-- Use the actual interval for each decomposed axis, without assuming the floor partition rule.
This also covers the singleton serial distribution. -/
noncomputable def rankLayout (c : Fin M → ℕ) : Transpose.LayoutAndLocal.Layout N := by
  classical
  exact ⟨fun a => if h : ∃ t, P.decomp t = a then (P.axisPart h.choose).lo (c h.choose) else 0,
    fun a => if h : ∃ t, P.decomp t = a then (P.axisPart h.choose).hi (c h.choose) else P.globalShape a,
    perm⟩

noncomputable def localPlan (c : Fin M → ℕ) : PhysicalDecodePlan N :=
  ⟨(rankLayout P perm c).ext, perm, extra⟩

noncomputable def relative (c : Fin M → ℕ) (g : Fin N → ℕ) :=
  fun a => g a - (rankLayout P perm c).lo a

theorem relative_spec {c : Fin M → ℕ} {g : Fin N → ℕ} (h : P.Owns c g) (a : Fin N) :
    relative P perm c g a < (rankLayout P perm c).ext a ∧
    (rankLayout P perm c).lo a + relative P perm c g a = g a := by
  classical
  simp only [relative, Transpose.LayoutAndLocal.Layout.ext, rankLayout]
  split
  · rename_i ha
    have b := h.2.2 ha.choose
    rw [congrArg g ha.choose_spec] at b
    omega
  · exact ⟨by simpa using h.2.1 a, by simp⟩

noncomputable def readPhysical (src : (Fin M → ℕ) → ℕ → α) (c : Fin M → ℕ)
    (g : Fin N → ℕ) (e : Fin extra.prod) : α :=
  src c ((localPlan P perm extra c).slot (relative P perm c g) ((extraEquiv extra).symm e).val)

/-- A mathematical file image. Select the unique owner of the decoded global coordinate and fetch
its physical value. No C integer bound enters this step. -/
noncomputable def wireValue (src : (Fin M → ℕ) → ℕ → α) (flat : ℕ) : α := by
  classical
  let coords := colMajorDecode (List.ofFn P.globalShape ++ extra) flat
  let g := fun a : Fin N => coords[a.val]?.getD 0
  let e := coords.drop N
  let c := if h : P.ValidGlobal g then (P.unique_owner g h).exists.choose else fun _ => 0
  exact src c ((localPlan P perm extra c).slot (relative P perm c g) e)

private theorem wireValue_at (src : (Fin M → ℕ) → ℕ → α) {c g} (own : P.Owns c g)
    {e : List ℕ} (he : ValidExtra extra e) :
    wireValue P perm extra src (colMajorOffset (List.ofFn P.globalShape ++ extra) (List.ofFn g ++ e)) =
      src c ((localPlan P perm extra c).slot (relative P perm c g) e) := by
  classical
  have bounds := bounds_append (spatial_bounds own.2.1) he
  have project : (fun a : Fin N => (List.ofFn g ++ e)[a.val]?.getD 0) = g := by
    funext a; rw [List.getElem?_append_left (by simp), List.getElem?_ofFn, dite_eq_left a.isLt]; rfl
  have owner := P.unique_owner g own.2.1
  simp only [wireValue, colMajorDecode_offset _ _ bounds,
    project, dite_eq_left own.2.1, owner.unique owner.exists.choose_spec own]
  simp

/-- The byte displacement into the global MPI file of one local staging byte. -/
noncomputable def fileOffset (c : Fin M → ℕ) (width j : ℕ) : ℕ :=
  let p := localPlan P perm extra c
  let coords := colMajorDecode p.logical (j / width)
  let g := List.ofFn fun a : Fin N => (rankLayout P perm c).lo a + coords[a.val]?.getD 0
  rowMajorOffset (mpiSubarrayDims (List.ofFn P.globalShape) extra width)
    ((g ++ coords.drop N).reverse ++ [j % width])

theorem fileOffset_at {c g} (own : P.Owns c g) {e : List ℕ} (he : ValidExtra extra e)
    {b : ℕ} (hb : b < width) :
    let localIndex := colMajorOffset (localPlan P perm extra c).logical
      (List.ofFn (relative P perm c g) ++ e)
    fileOffset P perm extra c width (width * localIndex + b) =
      width * colMajorOffset (List.ofFn P.globalShape ++ extra) (List.ofFn g ++ e) + b := by
  intro localIndex
  let x := relative P perm c g
  have valid : ValidExtra (localPlan P perm extra c).logical (List.ofFn x ++ e) := by
    rw [PhysicalDecodePlan.logical]
    exact bounds_append (spatial_bounds (fun a => (relative_spec P perm own a).1)) he
  have project : (fun a : Fin N => (rankLayout P perm c).lo a +
      (List.ofFn x ++ e)[a.val]?.getD 0) = g := by
    funext a; rw [List.getElem?_append_left (by simp), List.getElem?_ofFn, dite_eq_left a.isLt]
    exact (relative_spec P perm own a).2
  have pos := Nat.zero_lt_of_lt hb
  have mod : (width * localIndex + b) % width = b := by
    rw [add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb]
  have back : colMajorDecode (localPlan P perm extra c).logical localIndex = List.ofFn x ++ e :=
    colMajorDecode_offset _ _ valid
  rw [fileOffset]
  simp only [mod, Nat.mul_add_div pos, Nat.div_eq_of_lt hb, add_zero, back, project]
  simpa using mpiSubarray_byte_offset (spatial_bounds own.2.1) he hb

noncomputable def wireByte (src : (Fin M → ℕ) → ℕ → α) (encode : α → Bytes)
    (width j : ℕ) := (encode (wireValue P perm extra src (j / width)))[j % width]?.getD 0

noncomputable def stage (c : Fin M → ℕ) (width : ℕ) (file : ℕ → UInt8) : Bytes :=
  List.ofFn fun j : Fin (width * (localPlan P perm extra c).logical.prod) =>
    file (fileOffset P perm extra c width j.val)

noncomputable def readFile (file : ℕ → UInt8) (width : ℕ) (decode : Bytes → α)
    (c : Fin M → ℕ) (g : Fin N → ℕ) (e : Fin extra.prod) :=
  let p := localPlan P perm extra c
  p.decodeAt decode (stage P perm extra c width file) width
    (p.slot (relative P perm c g) ((extraEquiv extra).symm e).val)

theorem wireByte_at (src : (Fin M → ℕ) → ℕ → α) (codec : CodecValid width encode decode)
    {c g} (own : P.Owns c g) {e : List ℕ} (he : ValidExtra extra e) {b : ℕ} (hb : b < width) :
    some (wireByte P perm extra src encode width
      (width * colMajorOffset (List.ofFn P.globalShape ++ extra) (List.ofFn g ++ e) + b)) =
      (encode (src c ((localPlan P perm extra c).slot (relative P perm c g) e)))[b]? := by
  have pos := Nat.zero_lt_of_lt hb
  rw [wireByte, Nat.mul_add_div pos, Nat.div_eq_of_lt hb, add_zero, wireValue_at P perm extra src own he,
    add_comm (width * _) b]
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb,
    List.getElem?_eq_getElem (by rw [(codec _).1]; exact hb)]
  rfl

/-- A successful writer's staged byte is precisely the byte selected by the subarray view. This
connects the mathematical file image to actual packing. -/
theorem mpi_write_placement (src : (Fin M → ℕ) → ℕ → α) (codec : CodecValid width encode decode)
    (hc : 0 < cap) {c g} (own : P.Owns c g) {e : List ℕ} (he : ValidExtra extra e)
    {bytes len} (packed : packView (localPlan P perm extra c) encode (src c) len width cap = some bytes)
    {b : ℕ} (hb : b < width) :
    let j := width * colMajorOffset (localPlan P perm extra c).logical
      (List.ofFn (relative P perm c g) ++ e) + b
    bytes[j]? = some (wireByte P perm extra src encode width (fileOffset P perm extra c width j)) := by
  intro j
  rw [show fileOffset P perm extra c width j = _ from fileOffset_at P perm extra own he hb,
    wireByte_at P perm extra src codec own he hb]
  exact packView_at_logical_coord _ _ codec hc packed (fun i => (relative_spec P perm own i).1) he hb

end AcrossGrids

/-- Successful bit-preserving transfer through the common byte image. No nonempty rank, fixed
grid, fixed permutation or native size bound is needed. -/
theorem mpiIo_roundTrip_refines_spec (PW : PencilDist N Mw) (PR : PencilDist N Mr)
    (shape : PW.globalShape = PR.globalShape) (permW permR : Equiv.Perm (Fin N)) (extra : List ℕ)
    (src : (Fin Mw → ℕ) → ℕ → α) (codec : CodecValid width encode decode) :
    LogicalPersistenceRoundTrip PW PR extra extra (readPhysical PW permW extra src)
      (readFile PR permR extra (wireByte PW permW extra src encode width) width decode) := by
  refine ⟨shape, rfl, ?_⟩
  intro g w r hw hr e he _
  simp only [readFile, readPhysical, Equiv.symm_apply_apply]
  let p := localPlan PR permR extra r
  let x := relative PR permR r g
  have hx : ∀ a, x a < p.spatial a := fun a => (relative_spec PR permR hr a).1
  apply decodeFrom p codec hx he
  intro b hb
  have idx := colMajorOffset_lt_prod _ _ (logical_bounds p hx he)
  have bound : width * colMajorOffset p.logical (List.ofFn x ++ e) + b < width * p.logical.prod := by
    have h := Nat.mul_le_mul_left width idx; rw [Nat.mul_succ] at h; omega
  rw [stage, List.getElem?_ofFn, dite_eq_left bound, fileOffset_at PR permR extra hr he hb, ← shape]
  exact wireByte_at PW permW extra src codec hw he hb

/-! ## Rank and scalar metadata -/

def checkAxes (n : ℕ) : List ℕ → List ℕ → Bool
  | _, [] => true
  | seen, x :: xs => decide (x < n ∧ x ∉ seen) && checkAxes n (x :: seen) xs

private theorem checkAxes_iff (n : ℕ) (seen xs : List ℕ) :
    checkAxes n seen xs = true ↔ xs.Nodup ∧ ∀ x ∈ xs, x < n ∧ x ∉ seen := by
  induction xs generalizing seen with
  | nil => simp [checkAxes]
  | cons a as ih =>
    rw [checkAxes, Bool.and_eq_true, decide_eq_true_eq, ih, List.nodup_cons, List.forall_mem_cons]
    constructor
    · rintro ⟨⟨lt, fresh⟩, nodup, tail⟩
      exact ⟨⟨fun h => (tail a h).2 List.mem_cons_self, nodup⟩, ⟨lt, fresh⟩,
        fun x hx => ⟨(tail x hx).1, fun h => (tail x hx).2 (List.mem_cons_of_mem _ h)⟩⟩
    · rintro ⟨⟨absent, nodup⟩, head, tail⟩
      refine ⟨head, nodup, fun x hx => ⟨(tail x hx).1, ?_⟩⟩
      rw [List.mem_cons]
      rintro (rfl | h)
      · exact absent hx
      · exact (tail x hx).2 h

def isPermutationImpl (n : ℕ) (vals : List ℕ) : Bool :=
  vals.length == n && decide (n ≤ 1024) && checkAxes n [] vals

theorem isPermutationImpl_iff_bijective (n : ℕ) (vals : List ℕ) :
    isPermutationImpl n vals = true ↔ n ≤ 1024 ∧ vals.length = n ∧ vals.Nodup ∧ ∀ x ∈ vals, x < n := by
  simp only [isPermutationImpl, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq,
    checkAxes_iff, List.not_mem_nil, not_false_eq_true, and_true]
  tauto

theorem permutation_limits : isPermutationImpl 0 [] = true ∧
    isPermutationImpl 1025 (List.range 1025) = false ∧ isPermutationImpl 2 [0, 0] = false := by
  simp [isPermutationImpl]
  decide

def supported : List (ℕ × ℕ) := [(5, 4), (7, 8), (9, 4), (10, 8), (11, 8), (12, 16)]
def retired : List (ℕ × ℕ) := [(1, 1), (2, 1), (3, 2), (4, 2), (6, 4), (8, 8)]

theorem scalarTables_disjoint : ∀ entry ∈ supported, entry.1 ∉ retired.map Prod.fst := by decide

theorem scalarTables_exact :
    [5, 7, 9, 10, 11, 12].map (fun c => supported.lookup c) =
      [some 4, some 8, some 4, some 8, some 8, some 16] ∧
    [1, 2, 3, 4, 6, 8].map (fun c => retired.lookup c) =
      [some 1, some 1, some 2, some 2, some 4, some 8] := by
  decide

/-- For HDF5 this is the v4 branch, after checking the version attribute. -/
def scalarStatusImpl (fmt : Format) (code width : ℕ) : ScalarStatus :=
  if supported.lookup code = some width then .supported
  else match retired.lookup code with
    | some historical => if fmt = .namedMpi ∧ width ≠ historical then .unknown else .retired
    | none => .unknown

theorem scalarStatus_refines_spec (fmt : Format) (code width : ℕ) :
    scalarStatusImpl fmt code width = PublicScalarCodes fmt code width := by
  match code with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 =>
    simp [scalarStatusImpl, PublicScalarCodes, supported, retired, List.lookup_cons, eq_comm]
  | _ + 13 => rfl

def catalogScalarOutcome (kind : CatalogKind) (code width : ℕ) (namedRecordValid : Bool) :
    CatalogScalarOutcome :=
  if (kind = .namedMpiPath ∨ kind = .namedMpiSession) ∧ namedRecordValid = false then
    .invalidTail
  else match scalarStatusImpl kind.format code width with
    | .supported => .accept
    | .retired => .unsupportedScalar
    | .unknown => match kind with
      | .mpiV1 => .malformedType
      | .chunked => .invalidFile
      | .namedMpiPath | .namedMpiSession => .invalidTail
      | .parallelHdf5 | .hdf5Session => .collectivePrecondition

theorem scalarStatus_refines_catalog_contract (kind : CatalogKind) (code width : ℕ)
    (namedRecordValid : Bool) :
    CatalogScalarContract kind code width namedRecordValid
      (catalogScalarOutcome kind code width namedRecordValid) := by
  cases kind <;> simp [CatalogScalarContract, catalogScalarOutcome, scalarStatus_refines_spec] <;> rfl

def hdf5Retired (version code : ℕ) := version == 4 && (retired.lookup code).isSome

theorem retired_v4_only : hdf5Retired 4 1 = true ∧ hdf5Retired 3 1 = false ∧
    hdf5Retired 4 5 = false := by decide

theorem named_retired_width :
    scalarStatusImpl .namedMpi 1 4 = .unknown ∧ scalarStatusImpl .mpiV1 1 4 = .retired ∧
    scalarStatusImpl .parallelHdf5 1 4 = .retired ∧
    PublicScalarDecoder .namedMpi 1 4 true .stopAtTail := by
  unfold PublicScalarDecoder ScalarDecoderContract; decide

/-! ## Parallel HDF5 metadata agreement -/

open Preflight
variable {ranks : ℕ} [NeZero ranks]

def anyOk (ok : Fin ranks → Bool) : Bool :=
  decide (0 < Finset.univ.sup' Finset.univ_nonempty (fun r => indicator (ok r)))

theorem anyOk_iff (ok : Fin ranks → Bool) : anyOk ok = true ↔ ∃ r, ok r = true := by
  have pos (b : Bool) : 0 < indicator b ↔ b = true := by cases b <;> decide
  simp [anyOk, Finset.lt_sup'_iff, pos]

def metadataGateImpl (mismatch : α) (ok : Fin ranks → Bool) (err : Fin ranks → Option α)
    (r : Fin ranks) : Option α :=
  if collectiveValid Finset.univ_nonempty ok then none
  else if anyOk ok then some mismatch else some ((err r).getD mismatch)

theorem metadataGateImpl_refines_spec (mismatch : α) (ok : Fin ranks → Bool)
    (err : Fin ranks → Option α) :
    MixedHdf5MetadataContract mismatch ok err (metadataGateImpl mismatch ok err) := by
  have all : collectiveValid Finset.univ_nonempty ok = true ↔ ∀ r, ok r = true := by
    simp [collectiveValid_iff]
  unfold MixedHdf5MetadataContract metadataGateImpl
  simp only [all, anyOk_iff]
  refine ⟨fun yes _ => ite_eq_left yes, ?_, ?_⟩
  · rintro yes ⟨r, no⟩ i
    have mixed : ¬ ∀ j, ok j = true := fun h => Bool.noConfusion (no.symm.trans (h r))
    simp only [mixed, yes, ↓reduceIte]
  · intro no i; simp [no]

/-! ## Collection preflight and publication -/

/-- `prepare_metadata`'s per-rank minimum: the first incompatible index, or `u64::MAX` when every
member is compatible. `compatible r i` is the local comparison with member zero, including the
communicator, layout, extra dimensions and slice length. -/
def firstBad (compatible : Fin count → Bool) : ℕ :=
  ((List.finRange count).findIdx? (fun i => !(compatible i))).getD (2 ^ 64 - 1)

def firstIncompatible (compatible : Fin ranks → Fin count → Bool) : ℕ :=
  Finset.univ.inf' Finset.univ_nonempty (fun r => firstBad (compatible r))

private theorem firstBad_le {flags : Fin count → Bool} {i : Fin count}
    (bad : flags i = false) : firstBad flags ≤ i.val := by
  unfold firstBad
  cases h : (List.finRange count).findIdx? (fun j => !(flags j)) with
  | none =>
    have yes := List.findIdx?_eq_none_iff.mp h i (List.mem_finRange i)
    simp [bad] at yes
  | some k =>
    obtain ⟨_, _, prior⟩ := List.findIdx?_eq_some_iff_getElem.mp h
    by_contra! lt
    have := prior i.val lt
    simp [List.getElem_finRange, bad] at this

theorem firstIncompatible_spec (compatible : Fin ranks → Fin count → Bool)
    (countBound : count < 2 ^ 64) :
    let bad := firstIncompatible compatible
    (bad = 2 ^ 64 - 1 ∧ ∀ r i, compatible r i = true) ∨
    ∃ i : Fin count, i.val = bad ∧ (∃ r, compatible r i = false) ∧
      ∀ j < i, ∀ r, compatible r j = true := by
  intro bad
  have minimal {r i} (fail : compatible r i = false) : bad ≤ i.val :=
    le_trans (Finset.inf'_le (fun r => firstBad (compatible r)) (Finset.mem_univ r))
      (firstBad_le fail)
  obtain ⟨r, _, h⟩ := Finset.exists_mem_eq_inf' (Finset.univ_nonempty (α := Fin ranks))
    (fun r => firstBad (compatible r))
  change bad = firstBad (compatible r) at h
  unfold firstBad at h
  cases hit : (List.finRange count).findIdx? (fun j => !(compatible r j)) with
  | none =>
    rw [hit] at h
    simp only [Option.getD_none] at h
    left; refine ⟨h, ?_⟩
    intro q j
    by_contra! fail
    have hge := le_trans (le_of_eq h.symm) (minimal (Bool.eq_false_iff.mpr fail))
    have hlt : j.val < 2 ^ 64 - 1 := by
      have := j.isLt
      norm_num at countBound ⊢
      omega
    exact Nat.not_le_of_lt hlt hge
  | some k =>
    rw [hit] at h
    obtain ⟨lt, invalid, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hit
    let i : Fin count := ⟨k, by simpa using lt⟩
    right; refine ⟨i, h.symm, ⟨r, ?_⟩, ?_⟩
    · rw [List.getElem_finRange, Bool.not_eq_true'] at invalid
      exact invalid
    · intro j hj q
      by_contra! fail
      exact (Nat.not_le_of_lt hj) (le_trans (le_of_eq h.symm) (minimal (Bool.eq_false_iff.mpr fail)))

/-- With every member compatible the minimum is the `u64::MAX` sentinel at any count. -/
theorem firstIncompatible_allCompatible (compatible : Fin ranks → Fin count → Bool)
    (all : ∀ r i, compatible r i = true) : firstIncompatible compatible = 2 ^ 64 - 1 := by
  have bad : (fun r => firstBad (compatible r)) = fun _ => 2 ^ 64 - 1 := by
    funext r
    unfold firstBad
    rw [List.findIdx?_eq_none_iff.mpr (by simp [all]), Option.getD_none]
  unfold firstIncompatible
  rw [bad]
  exact Finset.inf'_const _ _

/-- `firstBad` uses `u64::MAX` when every member is compatible and otherwise the first index. -/
theorem firstBad_sentinel :
    firstBad (fun _ : Fin 2 => true) = 2 ^ 64 - 1 ∧
    firstBad (fun i : Fin 2 => decide (i.val ≠ 1)) = 1 := by
  decide

inductive Path where
  | anonMpi | namedMpi | anonHdf5 | namedHdf5
  deriving DecidableEq

inductive IoStep where
  | header | empty | name | options | incompatible (index : ℕ) | sizeLimit | preparation
  | staging | validation | cleanup | publish
  deriving DecidableEq

/-- Agreed gate results. `optionsOk = true` also covers a call with no explicit controls. The
payload width and member count are shared by ranks. -/
structure Checks (ranks count : ℕ) where
  headerOk : Bool
  nameOk : Bool
  optionsOk : Bool
  compatible : Fin ranks → Fin count → Bool
  localElements : Fin ranks → ℕ
  width : ℕ
  stagingOk : Bool
  validationOk : Bool
  cleanupOk : Bool
  preparedOk : Bool := true

namespace Checks
variable (c : Checks ranks count)

def payload (r : Fin ranks) : MpiPayload := .collection count (c.localElements r * c.width)

def bytesOk : Bool := collectiveValid Finset.univ_nonempty fun r =>
  decide (c.localElements r * count * c.width ≤ PublicMpiByteLimit)

theorem bytesOk_iff : c.bytesOk = true ↔
    ∀ r, (c.payload r).localBytes ≤ PublicMpiByteLimit := by
  simp [bytesOk, collectiveValid_iff, payload, MpiPayload.localBytes, mul_comm, mul_left_comm]

/-- Terminal phase and whether staging was attempted. -/
def run (path : Path) : IoStep × Bool :=
  if !c.headerOk then (.header, false)
  else if count = 0 then (.empty, false)
  else if (path == .namedMpi || path == .namedHdf5) && !c.nameOk then (.name, false)
  else if (path == .namedMpi || path == .namedHdf5) && !c.optionsOk then (.options, false)
  else if firstIncompatible c.compatible ≠ 2 ^ 64 - 1 then
    (.incompatible (firstIncompatible c.compatible), false)
  else if (path == .anonMpi || path == .namedMpi) && !c.bytesOk then (.sizeLimit, false)
  else if !c.preparedOk then (.preparation, false)
  else if !c.stagingOk then (.staging, true)
  else if (path == .anonHdf5 || path == .anonMpi) && !c.optionsOk then (.options, true)
  else if !c.validationOk then (.validation, true)
  else if !c.cleanupOk then (.cleanup, true)
  else (.publish, true)

def read (path : Path) (before staged : Fin ranks → α) (r : Fin ranks) :=
  if (c.run path).1 = .publish then staged r else before r

theorem publication (path : Path) (before staged : Fin ranks → α) :
    ((c.run path).1 = .publish → (c.validationOk = true ∧ c.cleanupOk = true) ∧
      c.read path before staged = staged) ∧
    ((c.run path).1 ≠ .publish → c.read path before staged = before) := by
  constructor
  · intro success
    refine ⟨?_, by funext r; simp [read, success]⟩
    unfold run at success
    repeat' (split at success; next _ => cases success)
    rename_i _ _ _ _ _ _ _ _ _ valid cleanup
    simpa using And.intro valid cleanup
  · intro failed; funext r; simp [read, failed]

def limitResult (path : Path) (_r : Fin ranks) : Gate :=
  if (c.run path).1 = .sizeLimit then .rejectBefore .packingOrStaging .sizeLimit else .proceed

end Checks

private theorem mpi_limit (path : Path) (c : Checks ranks count)
    (mpi : path = .anonMpi ∨ path = .namedMpi) (header : c.headerOk = true) (nonempty : 0 < count)
    (named : path = .namedMpi → c.nameOk = true ∧ c.optionsOk = true)
    (compatible : ∀ r i, c.compatible r i = true) (before staged : Fin ranks → α) :
    PublicPayloadByteLimit c.payload (c.limitResult path) ∧
    ((∃ r, PublicMpiByteLimit < (c.payload r).localBytes) →
      c.run path = (.sizeLimit, false) ∧ c.read path before staged = before) := by
  have all := firstIncompatible_allCompatible c.compatible compatible
  have gate : (c.run path).1 = .sizeLimit ↔ c.bytesOk = false := by
    rcases mpi with rfl | rfl
    · simp [Checks.run, header, nonempty.ne', all]
      split_ifs <;> simp_all
    · obtain ⟨name, opts⟩ := named rfl
      simp [Checks.run, header, nonempty.ne', name, opts, all]
      split_ifs <;> simp_all
  have fail (large : ∃ r, PublicMpiByteLimit < (c.payload r).localBytes) : c.bytesOk = false := by
    obtain ⟨r, hr⟩ := large
    exact Bool.eq_false_iff.mpr fun ok => (not_le.mpr hr) ((c.bytesOk_iff.mp ok) r)
  refine ⟨⟨fun fits r => ?_, fun large r => ?_⟩, fun large => ?_⟩
  · simp [Checks.limitResult, gate, c.bytesOk_iff.mpr fits]
  · simp [Checks.limitResult, gate, fail large]
  · have no := fail large
    refine ⟨?_, (c.publication path before staged).2 (by rw [gate.mpr no]; simp)⟩
    rcases mpi with rfl | rfl
    · simp [Checks.run, header, nonempty.ne', all, no]
    · obtain ⟨name, opts⟩ := named rfl
      simp [Checks.run, header, nonempty.ne', all, no, name, opts]

theorem anonMpiCollection_byteLimit_refines_spec (c : Checks ranks count)
    (header : c.headerOk = true) (nonempty : 0 < count)
    (compatible : ∀ r i, c.compatible r i = true) (before staged : Fin ranks → α) :
    PublicPayloadByteLimit c.payload (c.limitResult .anonMpi) ∧
    ((∃ r, PublicMpiByteLimit < (c.payload r).localBytes) →
      c.run .anonMpi = (.sizeLimit, false) ∧ c.read .anonMpi before staged = before) :=
  mpi_limit _ _ (.inl rfl) header nonempty (by simp) compatible before staged

theorem namedMpiCollection_byteLimit_refines_spec (c : Checks ranks count)
    (header : c.headerOk = true) (nonempty : 0 < count)
    (name : c.nameOk = true) (options : c.optionsOk = true)
    (compatible : ∀ r i, c.compatible r i = true) (before staged : Fin ranks → α) :
    PublicPayloadByteLimit c.payload (c.limitResult .namedMpi) ∧
    ((∃ r, PublicMpiByteLimit < (c.payload r).localBytes) →
      c.run .namedMpi = (.sizeLimit, false) ∧ c.read .namedMpi before staged = before) :=
  mpi_limit _ _ (.inr rfl) header nonempty (fun _ => ⟨name, options⟩) compatible before staged

def exampleChecks : Checks 2 2 :=
  ⟨true, true, true, fun _ _ => true, fun r => if r = 0 then 0 else 2^28, 4, true, true, true, true⟩

theorem collection_order :
    let bad : Checks 2 2 := { exampleChecks with
      optionsOk := false
      compatible := fun r i => decide (r.val = i.val) }
    bad.run .anonMpi = (.incompatible 0, false) ∧
    bad.run .namedMpi = (.options, false) ∧
    bad.run .anonHdf5 = (.incompatible 0, false) ∧
    bad.run .namedHdf5 = (.options, false) ∧
    { exampleChecks with optionsOk := false }.run .anonHdf5 = (.options, true) := by
  decide

theorem collection_limit_scope :
    exampleChecks.run .anonMpi = (.sizeLimit, false) ∧
    exampleChecks.run .namedMpi = (.sizeLimit, false) ∧
    exampleChecks.run .anonHdf5 = (.publish, true) ∧
    exampleChecks.run .namedHdf5 = (.publish, true) ∧
    { exampleChecks with cleanupOk := false }.run .namedHdf5 = (.cleanup, true) := by
  decide

theorem collection_below_limit :
    let c := { exampleChecks with width := 1, localElements := fun _ => 1073741823 }
    c.run .anonMpi = (.publish, true) ∧ c.run .namedMpi = (.publish, true) ∧
      { c with nameOk := false, optionsOk := false }.run .namedMpi = (.name, false) ∧
      { c with nameOk := false, optionsOk := false }.run .namedHdf5 = (.name, false) := by
  decide

theorem empty_collection_first :
    let empty : Checks 1 0 := ⟨true, false, false, fun _ => Fin.elim0, fun _ => 0, 4, true, true, true, true⟩
    ∀ path, empty.run path = (.empty, false) := by
  intro empty path; rfl

end PencilSpec.Algorithm.Io.IoFormat
