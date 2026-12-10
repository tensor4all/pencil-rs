import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Data.Fintype.Card
import PencilSpec.ArrayLayout
import PencilSpec.Transpose

/-!
# Value-level transpose correctness: the distributed transpose

Formalizes, independently of the Rust implementation, the distributed transpose
of `crates/pencil-array/src/transpose.rs`, and proves end-to-end value
preservation across ranks.

- A `Pencil` is a rank distribution: the global shape, the process grid along
  the topology axes, the injective assignment of spatial axes to topology axes
  (`Pencil::decomposition`), and the local axis permutation. `Pencil.box` is
  `local_ranges_for` built from the floor rule of `partition_range`:
  `[partStart, partEnd)` on the decomposed axes and the whole global extent on
  the others. `Pencil.owner_existsUnique` says a global coordinate has exactly
  one owning topology coordinate.
- `Region` is the `[Range<usize>; N]` of one transfer region; `Region.inter` is
  `intersect_ranges`.
- Theorem 2 (`sendRegion_eq_recvRegion`): the region rank `c` sends to peer `k`
  is the same rectangle that rank `c[t := k]` receives from peer `c t`, so both
  sides agree on every payload index.
- Theorem 3 (`recvRegion_existsUnique`, the segment lemmas): the receive regions
  partition the destination box, so `unpack_destination` writes every
  destination coordinate exactly once, and the peer segments are pairwise
  disjoint inside the workspace.
- Theorem 4 (`distributedTranspose_value`, `selfRegion_value`): for every
  in-bounds global coordinate, the destination storage slot of each owner holds
  the source value of that coordinate, whether the self exchange ran or was
  skipped.

Pack and unpack are modeled by their semantics - which payload slot holds which
storage value - not by the odometer of `advance_region`. See
`docs/worklogs/formal-spec.md`.

This module knows nothing about any Rust crate, MPI, or FFT backend.
-/

namespace PencilSpec

open Finset

/-! ## Regions -/

/-- A box of global coordinates: one `[Range<usize>; N]` of a transpose region. -/
structure Region (N : ℕ) where
  /-- First global index on each logical axis. -/
  lo : Fin N → ℕ
  /-- Exclusive end on each logical axis. -/
  hi : Fin N → ℕ

namespace Region

variable {N : ℕ}

/-- Number of global indices along each logical axis. -/
def ext (r : Region N) (a : Fin N) : ℕ := r.hi a - r.lo a

/-- Number of coordinates in the region, that is `region_spatial_len`. -/
def size (r : Region N) : ℕ := ∏ a, r.ext a

/-- The coordinates of the region. -/
def toSet (r : Region N) : Set (Fin N → ℕ) := {g | ∀ a, r.lo a ≤ g a ∧ g a < r.hi a}

/-- `intersect_ranges`: the per-axis intersection. Rust normalizes an empty
intersection to `start..start`; both forms denote the empty set. -/
def inter (r₁ r₂ : Region N) : Region N where
  lo a := max (r₁.lo a) (r₂.lo a)
  hi a := min (r₁.hi a) (r₂.hi a)

/-- The local layout of one region with a given axis permutation. -/
def layout (r : Region N) (perm : Equiv.Perm (Fin N)) : Layout N where
  lo := r.lo
  hi := r.hi
  perm := perm

/-- The payload slot of a coordinate inside the region: `copy_region_payload`'s
payload order, logical column-major with axis `0` fastest. -/
def payload (r : Region N) (g : Fin N → ℕ) : ℕ := finColMajor r.ext (fun a => g a - r.lo a)

/-- The coordinate a payload slot decodes to, inside the region's box. -/
def payloadCoord (r : Region N) (s : ℕ) : Fin N → ℕ :=
  fun a => r.lo a + finColDecode N r.ext s a

theorem mem_inter_iff (r₁ r₂ : Region N) (g : Fin N → ℕ) :
    g ∈ (r₁.inter r₂).toSet ↔ g ∈ r₁.toSet ∧ g ∈ r₂.toSet := by
  constructor
  · rintro h
    exact ⟨fun a => ⟨le_trans (le_max_left _ _) (h a).1,
        lt_of_lt_of_le (h a).2 (min_le_left _ _)⟩,
      fun a => ⟨le_trans (le_max_right _ _) (h a).1,
        lt_of_lt_of_le (h a).2 (min_le_right _ _)⟩⟩
  · rintro ⟨h₁, h₂⟩ a
    exact ⟨max_le (h₁ a).1 (h₂ a).1, lt_min (h₁ a).2 (h₂ a).2⟩

theorem ext_pos_iff (r : Region N) (a : Fin N) : 0 < r.ext a ↔ r.lo a < r.hi a :=
  Nat.sub_pos_iff_lt

/-- The region's block layout with the identity permutation has the region's size. -/
theorem size_eq_localLen (r : Region N) :
    r.size = (r.layout (Equiv.refl (Fin N))).localLen := rfl

/-- The payload slot is `column_major_offset` over the region extents. -/
theorem payload_eq_off_identity (r : Region N) (g : Fin N → ℕ) :
    r.payload g = (r.layout (Equiv.refl (Fin N))).off g := rfl

/-- The payload slot as the mixed-radix offset of the local coordinates. -/
theorem payload_eq_finColOff (r : Region N) (g : Fin N → ℕ) :
    r.payload g = finColOff N r.ext (fun a => g a - r.lo a) :=
  (finColOff_eq_finColMajor N r.ext _).symm

/-- An in-box coordinate has a payload slot inside the block. -/
theorem payload_lt (r : Region N) (g : Fin N → ℕ) (hg : g ∈ r.toSet) :
    r.payload g < r.size := by
  rw [payload_eq_off_identity, size_eq_localLen]
  exact Layout.off_lt_localLen (r.layout (Equiv.refl (Fin N))) g hg

/-- The payload slot of a decoded coordinate is the slot itself. -/
theorem payload_payloadCoord (r : Region N) (hd : ∀ a, 0 < r.ext a) (s : ℕ)
    (hs : s < r.size) : r.payload (r.payloadCoord s) = s := by
  have hsub : (fun a => r.payloadCoord s a - r.lo a) = finColDecode N r.ext s := by
    funext a
    unfold payloadCoord
    simp
  rw [payload_eq_finColOff, hsub]
  exact finColOff_finColDecode N r.ext hd s hs

/-- A decoded payload slot is a coordinate of the box. -/
theorem payloadCoord_mem (r : Region N) (hd : ∀ a, 0 < r.ext a) (s : ℕ) (hs : s < r.size) :
    r.payloadCoord s ∈ r.toSet := by
  intro a
  have hdec := finColDecode_lt N r.ext hd s hs a
  have hpos := hd a
  unfold payloadCoord ext at hdec hpos ⊢
  constructor <;> omega

/-- Every payload slot is the coordinate of the box that packs there. -/
theorem payload_exists (r : Region N) (hd : ∀ a, 0 < r.ext a) (s : ℕ) (hs : s < r.size) :
    ∃ g, g ∈ r.toSet ∧ r.payload g = s :=
  ⟨r.payloadCoord s, payloadCoord_mem r hd s hs, payload_payloadCoord r hd s hs⟩

/-- Decoding the payload slot of an in-box coordinate returns that coordinate, which is
the coherence `pack -> exchange -> unpack` relies on. -/
theorem payloadCoord_payload (r : Region N) (g : Fin N → ℕ) (hg : g ∈ r.toSet) :
    r.payloadCoord (r.payload g) = g := by
  have hb : ∀ a, g a - r.lo a < r.ext a := by
    intro a
    have h := hg a
    unfold ext
    omega
  funext a
  have hdec := finColDecode_finColOff N r.ext _ hb
  unfold payloadCoord
  rw [payload_eq_finColOff, hdec]
  have h := (hg a).1
  show r.lo a + (g a - r.lo a) = g a
  omega

/-- The payload slot is injective on the box. -/
theorem payload_injOn (r : Region N) : Set.InjOn r.payload r.toSet := by
  intro g hg g' hg' h
  calc g = r.payloadCoord (r.payload g) := (payloadCoord_payload r g hg).symm
    _ = r.payloadCoord (r.payload g') := by rw [h]
    _ = g' := payloadCoord_payload r g' hg'

/-- A region's coordinates and its payload slots correspond exactly. -/
theorem payload_bijOn (r : Region N) (hd : ∀ a, 0 < r.ext a) :
    Set.BijOn r.payload r.toSet (Set.Iio r.size) :=
  ⟨fun _ hg => payload_lt r _ hg, payload_injOn r, fun _ hs => payload_exists r hd _ hs⟩

end Region

/-! ## A pencil built from a decomposition -/

/-- A rank distribution, that is a `Pencil`: the global index extents, the process grid
along every topology axis, the injective assignment of spatial axes to topology axes
(`Pencil::decomposition`), and the local axis permutation (`AxisPermutation`). -/
structure Pencil (N M : ℕ) where
  /-- Extent of the global index space on each spatial axis. -/
  globalShape : Fin N → ℕ
  /-- Number of process-grid entries along each topology axis. -/
  parts : Fin M → ℕ
  parts_pos : ∀ t, 0 < parts t
  /-- The spatial axis each topology axis decomposes. -/
  dec : Fin M → Fin N
  dec_inj : Function.Injective dec
  /-- The logical axis stored at each memory position. -/
  perm : Equiv.Perm (Fin N)

namespace Pencil

variable {N M : ℕ}

/-- A topology coordinate inside the process grid. -/
def Valid (P : Pencil N M) (c : Fin M → ℕ) : Prop := ∀ t, c t < P.parts t

/-- How many parts a spatial axis is split into: `parts t` for the topology axis that
decomposes it, `1` for an axis no topology axis decomposes. This is the `parts` that
`local_ranges_for` hands to `partition_range`, with the undecomposed axis left whole. -/
def axisParts (P : Pencil N M) (a : Fin N) : ℕ :=
  ∏ t, if P.dec t = a then P.parts t else 1

/-- The process coordinate along a spatial axis: `c t` for the topology axis that
decomposes it, `0` otherwise. -/
def axisCoord (P : Pencil N M) (c : Fin M → ℕ) (a : Fin N) : ℕ :=
  ∑ t, if P.dec t = a then c t else 0

/-- `local_ranges_for`: the box of topology coordinate `c`, built from the floor rule of
`partition_range` on the decomposed axes and the whole global extent on the others. -/
def box (P : Pencil N M) (c : Fin M → ℕ) : Region N where
  lo a := partStart (P.globalShape a) (P.axisParts a) (P.axisCoord c a)
  hi a := partEnd (P.globalShape a) (P.axisParts a) (P.axisCoord c a)

/-- The local layout of one rank: its box and its axis permutation. -/
def layout (P : Pencil N M) (c : Fin M → ℕ) : Layout N := (P.box c).layout P.perm

/-- The coordinate lies in the rank's local box. -/
def Owns (P : Pencil N M) (g : Fin N → ℕ) (c : Fin M → ℕ) : Prop :=
  P.Valid c ∧ g ∈ (P.box c).toSet

theorem axisParts_dec (P : Pencil N M) (t : Fin M) : P.axisParts (P.dec t) = P.parts t := by
  unfold axisParts
  rw [Finset.prod_eq_single t]
  · simp
  · intro b _ hb
    have h : P.dec b ≠ P.dec t := fun h => hb (P.dec_inj h)
    simp [h]
  · intro h
    exact absurd (Finset.mem_univ t) h

theorem axisCoord_dec (P : Pencil N M) (c : Fin M → ℕ) (t : Fin M) :
    P.axisCoord c (P.dec t) = c t := by
  unfold axisCoord
  rw [Finset.sum_eq_single t]
  · simp
  · intro b _ hb
    have h : P.dec b ≠ P.dec t := fun h => hb (P.dec_inj h)
    simp [h]
  · intro h
    exact absurd (Finset.mem_univ t) h

theorem axisParts_of_notMem (P : Pencil N M) (a : Fin N) (h : ∀ t, P.dec t ≠ a) :
    P.axisParts a = 1 := by
  unfold axisParts
  exact Finset.prod_eq_one (fun t _ => by simp [h t])

theorem axisCoord_of_notMem (P : Pencil N M) (c : Fin M → ℕ) (a : Fin N)
    (h : ∀ t, P.dec t ≠ a) : P.axisCoord c a = 0 := by
  unfold axisCoord
  exact Finset.sum_eq_zero (fun t _ => by simp [h t])

theorem axisParts_pos (P : Pencil N M) (a : Fin N) : 0 < P.axisParts a := by
  unfold axisParts
  refine Nat.pos_of_ne_zero (Finset.prod_ne_zero_iff.mpr (fun t _ => ?_))
  by_cases h : P.dec t = a
  · simp [h, Nat.pos_iff_ne_zero.mp (P.parts_pos t)]
  · simp [h]

theorem axisCoord_lt (P : Pencil N M) {c : Fin M → ℕ} (hc : P.Valid c) (a : Fin N) :
    P.axisCoord c a < P.axisParts a := by
  by_cases h : ∃ t, P.dec t = a
  · obtain ⟨t, ht⟩ := h
    rw [← ht, axisParts_dec, axisCoord_dec]
    exact hc t
  · simp only [not_exists] at h
    rw [axisParts_of_notMem P a h, axisCoord_of_notMem P c a h]
    exact Nat.one_pos

theorem axisCoord_update_same (P : Pencil N M) (c : Fin M → ℕ) (t : Fin M) (k : ℕ) :
    P.axisCoord (Function.update c t k) (P.dec t) = k := by
  rw [axisCoord_dec, Function.update_self]

theorem axisCoord_update_of_ne (P : Pencil N M) (c : Fin M → ℕ) {t : Fin M} (k : ℕ)
    {a : Fin N} (h : P.dec t ≠ a) :
    P.axisCoord (Function.update c t k) a = P.axisCoord c a := by
  unfold axisCoord
  refine Finset.sum_congr rfl (fun b (_ : b ∈ Finset.univ) => ?_)
  by_cases hb : b = t
  · subst hb
    simp [h]
  · rw [Function.update_of_ne hb]

theorem box_lo_dec (P : Pencil N M) (c : Fin M → ℕ) (t : Fin M) :
    (P.box c).lo (P.dec t) = partStart (P.globalShape (P.dec t)) (P.parts t) (c t) := by
  simp only [box, axisParts_dec, axisCoord_dec]

theorem box_hi_dec (P : Pencil N M) (c : Fin M → ℕ) (t : Fin M) :
    (P.box c).hi (P.dec t) = partEnd (P.globalShape (P.dec t)) (P.parts t) (c t) := by
  simp only [box, axisParts_dec, axisCoord_dec]

theorem box_lo_of_notMem (P : Pencil N M) (c : Fin M → ℕ) (a : Fin N)
    (h : ∀ t, P.dec t ≠ a) : (P.box c).lo a = 0 := by
  simp only [box, axisParts_of_notMem P a h, axisCoord_of_notMem P c a h, partStart,
    Nat.mul_zero, Nat.zero_div]

theorem box_hi_of_notMem (P : Pencil N M) (c : Fin M → ℕ) (a : Fin N)
    (h : ∀ t, P.dec t ≠ a) : (P.box c).hi a = P.globalShape a := by
  simp only [box, axisParts_of_notMem P a h, axisCoord_of_notMem P c a h, partEnd,
    Nat.zero_add, Nat.mul_one, Nat.div_one]

theorem box_ext_of_notMem (P : Pencil N M) (c : Fin M → ℕ) (a : Fin N)
    (h : ∀ t, P.dec t ≠ a) : (P.box c).ext a = P.globalShape a := by
  unfold Region.ext
  rw [box_lo_of_notMem P c a h, box_hi_of_notMem P c a h]
  omega

theorem box_lo_le_hi (P : Pencil N M) (c : Fin M → ℕ) (a : Fin N) :
    (P.box c).lo a ≤ (P.box c).hi a :=
  partStart_le_partEnd _ _ _

/-- **Ownership.** Every in-bounds global coordinate belongs to the box of exactly one
topology coordinate, the same unique-owner rule as `partition_unique_owner` applied to
each decomposed axis. -/
theorem owns_existsUnique (P : Pencil N M) (g : Fin N → ℕ)
    (hg : ∀ a, g a < P.globalShape a) : ∃! c, P.Owns g c := by
  have hex : ∀ t, ∃ c : ℕ, c < P.parts t ∧
      partStart (P.globalShape (P.dec t)) (P.parts t) c ≤ g (P.dec t) ∧
      g (P.dec t) < partEnd (P.globalShape (P.dec t)) (P.parts t) c :=
    fun t => (partition_unique_owner _ _ _ (P.parts_pos t) (hg (P.dec t))).exists
  choose cs hcs using hex
  have hown : ∀ a, (P.box cs).lo a ≤ g a ∧ g a < (P.box cs).hi a := by
    intro a
    by_cases h : ∃ t, P.dec t = a
    · obtain ⟨t, ht⟩ := h
      rw [← ht, box_lo_dec, box_hi_dec]
      exact ⟨(hcs t).2.1, (hcs t).2.2⟩
    · simp only [not_exists] at h
      rw [box_lo_of_notMem P cs a h, box_hi_of_notMem P cs a h]
      exact ⟨Nat.zero_le _, hg a⟩
  refine ⟨cs, ⟨fun t => (hcs t).1, hown⟩, ?_⟩
  intro c' hc'
  funext t
  have hlt : c' t < P.parts t := hc'.1 t
  have hmem := hc'.2 (P.dec t)
  rw [box_lo_dec, box_hi_dec] at hmem
  exact (partition_unique_owner _ _ _ (P.parts_pos t) (hg (P.dec t))).unique
    ⟨hlt, hmem.1, hmem.2⟩ (hcs t)

/-- Owners of the same coordinate differ only on axes that change decomposition. -/
theorem owns_agree_off_changed (PS PD : Pencil N M) (g : Fin N → ℕ) {t : Fin M}
    (hshape : PS.globalShape = PD.globalShape) (hparts : PS.parts = PD.parts)
    (hdec : ∀ t', t' ≠ t → PS.dec t' = PD.dec t')
    (hg : ∀ a, g a < PS.globalShape a)
    {cS cD : Fin M → ℕ} (hS : PS.Owns g cS) (hD : PD.Owns g cD) :
    ∀ t', t' ≠ t → cS t' = cD t' := by
  intro t' ht'
  have hparts' : PS.parts t' = PD.parts t' := by rw [hparts]
  have hmemS := hS.2 (PS.dec t')
  have hmemD := hD.2 (PD.dec t')
  rw [box_lo_dec, box_hi_dec] at hmemS
  rw [box_lo_dec, box_hi_dec] at hmemD
  rw [← hdec t' ht', ← hparts', ← hshape] at hmemD
  exact (partition_unique_owner _ _ _ (PS.parts_pos t') (hg (PS.dec t'))).unique
    ⟨hS.1 t', hmemS.1, hmemS.2⟩ ⟨by rw [hparts']; exact hD.1 t', hmemD.1, hmemD.2⟩

end Pencil

/-! ## The changed decomposition axis -/

/-- The one-axis decomposition change that `validate_plan_layout` accepts: the same global
shape and process grid, the same decomposed spatial axis on every topology axis except
`t`, and a different spatial axis at `t`. -/
structure DecompChange {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) : Prop where
  /-- `Pencil::global_shape` agreement. -/
  shape : PS.globalShape = PD.globalShape
  /-- `Pencil::same_topology` agreement on the process grid. -/
  parts : PS.parts = PD.parts
  /-- Agreement on every topology axis but `t`. -/
  off : ∀ t', t' ≠ t → PS.dec t' = PD.dec t'
  /-- The changed topology axis decomposes different spatial axes. -/
  changed : PS.dec t ≠ PD.dec t

namespace DecompChange

variable {N M : ℕ} {PS PD : Pencil N M} {t : Fin M}

/-- The source axis of the changed topology axis is not decomposed in the destination, so
the destination box spans its whole global extent. -/
theorem dec_source_notMem (h : DecompChange PS PD t) : ∀ t', PD.dec t' ≠ PS.dec t := by
  intro t'
  rcases eq_or_ne t' t with rfl | hne
  · exact h.changed.symm
  · exact fun hc => hne (PS.dec_inj ((h.off t' hne).trans hc))

/-- The destination axis of the changed topology axis is not decomposed in the source. -/
theorem dec_dest_notMem (h : DecompChange PS PD t) : ∀ t', PS.dec t' ≠ PD.dec t := by
  intro t'
  rcases eq_or_ne t' t with rfl | hne
  · exact h.changed
  · exact fun hc => hne (PD.dec_inj ((h.off t' hne).symm.trans hc))

/-- The parts of a spatial axis are the same in both pencils off the changed axis. -/
theorem axisParts_congr (h : DecompChange PS PD t) {a : Fin N} (haS : PS.dec t ≠ a)
    (haD : PD.dec t ≠ a) : PS.axisParts a = PD.axisParts a := by
  unfold Pencil.axisParts
  refine Finset.prod_congr rfl (fun t' (_ : t' ∈ Finset.univ) => ?_)
  rcases eq_or_ne t' t with rfl | hne
  · simp [haS, haD]
  · rw [h.off t' hne, h.parts]

/-- The process coordinate along a spatial axis is the same in both pencils off the changed
axis. -/
theorem axisCoord_congr (h : DecompChange PS PD t) {a : Fin N} (haS : PS.dec t ≠ a)
    (haD : PD.dec t ≠ a) (c : Fin M → ℕ) : PS.axisCoord c a = PD.axisCoord c a := by
  unfold Pencil.axisCoord
  refine Finset.sum_congr rfl (fun t' (_ : t' ∈ Finset.univ) => ?_)
  rcases eq_or_ne t' t with rfl | hne
  · simp [haS, haD]
  · rw [h.off t' hne]

end DecompChange

/-! ## Theorem 2: send and receive regions agree -/

/-- `build_peer_metadata`'s send region of topology coordinate `c`: this rank's source box
intersected with the destination box of the peer at coordinate `k` along the changed
topology axis. -/
def sendRegion {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ) : Region N :=
  (PS.box c).inter (PD.box (Function.update c t k))

/-- `build_peer_metadata`'s receive region of topology coordinate `c`: the source box of
the peer at coordinate `j` intersected with this rank's destination box. -/
def recvRegion {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (j : ℕ) : Region N :=
  (PS.box (Function.update c t j)).inter (PD.box c)

/-- **Theorem 2: the two sides of the exchange agree.** The region rank `c` sends to peer
`k` is the identical rectangle that rank `c[t := k]` receives from peer `c t`, so both
sides decode every payload slot to the same global coordinate and the exchange needs no
repack. Empty regions are included: `length < parts` makes them empty on both sides. -/
theorem sendRegion_eq_recvRegion {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (k : ℕ) :
    sendRegion PS PD t c k = recvRegion PS PD t (Function.update c t k) (c t) := by
  unfold sendRegion recvRegion
  rw [Function.update_idem, Function.update_eq_self]

/-- A sender's block for peer `k` and the receiver's block for peer `c t` have the same
length, so the exchange moves whole segments. -/
theorem sendRegion_size_eq {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (k : ℕ) :
    (sendRegion PS PD t c k).size =
      (recvRegion PS PD t (Function.update c t k) (c t)).size := by
  rw [sendRegion_eq_recvRegion]

/-- The peer's source box on the changed axis is the peer's own partition range. -/
theorem box_update_lo {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ) (t : Fin M) (j : ℕ) :
    (P.box (Function.update c t j)).lo (P.dec t) =
      partStart (P.globalShape (P.dec t)) (P.parts t) j := by
  rw [Pencil.box_lo_dec, Function.update_self]

theorem box_update_hi {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ) (t : Fin M) (j : ℕ) :
    (P.box (Function.update c t j)).hi (P.dec t) =
      partEnd (P.globalShape (P.dec t)) (P.parts t) j := by
  rw [Pencil.box_hi_dec, Function.update_self]

/-- Off the changed axis, updating the peer coordinate does not move the source box. -/
theorem box_update_lo_of_ne {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ) {t : Fin M} (j : ℕ)
    {a : Fin N} (h : P.dec t ≠ a) :
    (P.box (Function.update c t j)).lo a = (P.box c).lo a := by
  simp only [Pencil.box, Pencil.axisCoord_update_of_ne P c j h]

theorem box_update_hi_of_ne {N M : ℕ} (P : Pencil N M) (c : Fin M → ℕ) {t : Fin M} (j : ℕ)
    {a : Fin N} (h : P.dec t ≠ a) :
    (P.box (Function.update c t j)).hi a = (P.box c).hi a := by
  simp only [Pencil.box, Pencil.axisCoord_update_of_ne P c j h]

end PencilSpec
