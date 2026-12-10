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


/-! ## Theorem 3: disjointness and exactly-once writes -/

/-- A receive region lies inside the destination box. -/
theorem recvRegion_subset {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (j : ℕ) :
    (recvRegion PS PD t c j).toSet ⊆ (PD.box c).toSet :=
  fun _ hg => ((Region.mem_inter_iff _ _ _).mp hg).2

/-- **Theorem 3, disjointness.** The receive regions of rank `c` partition its destination
box: every coordinate of the box lies in exactly one of them. With `Region.payload_injOn`
this is the exactly-once write claim for `unpack_destination`. -/
theorem recvRegion_existsUnique {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (g : Fin N → ℕ) :
    g ∈ (PD.box c).toSet ↔ ∃! j : Fin (PS.parts t), g ∈ (recvRegion PS PD t c j).toSet := by
  constructor
  · intro hgD
    have hgs : g (PS.dec t) < PS.globalShape (PS.dec t) := by
      have hmem : ∀ a, (PD.box c).lo a ≤ g a ∧ g a < (PD.box c).hi a := hgD
      obtain ⟨-, hhi⟩ := hmem (PS.dec t)
      rw [PD.box_hi_of_notMem c (PS.dec t) h.dec_source_notMem] at hhi
      rw [← h.shape] at hhi
      exact hhi
    obtain ⟨j, hj⟩ := (partition_unique_owner (PS.globalShape (PS.dec t)) (PS.parts t)
      (g (PS.dec t)) (PS.parts_pos t) hgs).exists
    obtain ⟨hjlt, hjlo, hjhi⟩ := hj
    refine ⟨⟨j, hjlt⟩, ?_, ?_⟩
    · refine (Region.mem_inter_iff _ _ _).mpr ⟨?_, hgD⟩
      intro a
      by_cases haS : a = PS.dec t
      · rw [haS, box_update_lo, box_update_hi]
        exact ⟨hjlo, hjhi⟩
      · have haS' : PS.dec t ≠ a := fun hc => haS hc.symm
        by_cases haD : a = PD.dec t
        · rw [haD, Pencil.box_lo_of_notMem PS _ (PD.dec t) h.dec_dest_notMem,
            Pencil.box_hi_of_notMem PS _ (PD.dec t) h.dec_dest_notMem, h.shape]
          have hgA := hgD (PD.dec t)
          rw [Pencil.box_hi_dec] at hgA
          have hpos : 0 < PD.parts t := by rw [← h.parts]; exact PS.parts_pos t
          have hle := partEnd_le_length (PD.globalShape (PD.dec t)) (PD.parts t) (c t) hpos (hc t)
          exact ⟨Nat.zero_le _, by omega⟩
        · have haD' : PD.dec t ≠ a := fun hc => haD hc.symm
          have hpeq : PS.axisParts a = PD.axisParts a := h.axisParts_congr haS' haD'
          have hceq : PS.axisCoord c a = PD.axisCoord c a := h.axisCoord_congr haS' haD' c
          rw [box_update_lo_of_ne PS c j haS', box_update_hi_of_ne PS c j haS']
          simp only [Pencil.box, hpeq, hceq, h.shape]
          exact hgD a
    · intro j' hj'
      have hmemS' := ((Region.mem_inter_iff _ _ _).mp hj').1
      have hA := hmemS' (PS.dec t)
      rw [box_update_lo, box_update_hi] at hA
      exact Fin.ext ((partition_unique_owner (PS.globalShape (PS.dec t)) (PS.parts t)
        (g (PS.dec t)) (PS.parts_pos t) hgs).unique ⟨j'.isLt, hA.1, hA.2⟩
        ⟨hjlt, hjlo, hjhi⟩)
  · rintro ⟨j, hj, -⟩
    exact recvRegion_subset PS PD t c j hj


/-- The destination storage slot of a coordinate, as `unpack_destination` computes it:
the trailing `extra` block plus the local storage offset. -/
def dstSlot {N M : ℕ} (PD : Pencil N M) (c : Fin M → ℕ) (e : ℕ) (g : Fin N → ℕ) : ℕ :=
  e * (PD.layout c).localLen + (PD.layout c).off g

/-- **Theorem 3, exactly-once writes.** For a destination slot inside the written range, the
peer, the trailing index and the coordinate that write it are unique: `unpack_destination`
writes every destination storage slot of rank `c` exactly once across its peers. -/
theorem unpack_write_unique {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (extra : ℕ) {i : ℕ}
    (hi : i < (PD.layout c).localLen * extra) :
    ∃! w : Fin (PS.parts t) × Fin extra × (Fin N → ℕ),
      w.2.2 ∈ (recvRegion PS PD t c w.1).toSet ∧ i = dstSlot PD c w.2.1 w.2.2 := by
  have hlen : 0 < (PD.layout c).localLen := by
    rcases Nat.eq_zero_or_pos (PD.layout c).localLen with h0 | hpos
    · rw [h0, Nat.zero_mul] at hi
      exact absurd hi (Nat.not_lt_zero _)
    · exact hpos
  have hext : ∀ a, 0 < (PD.layout c).ext a := fun a => Layout.ext_pos _ hlen a
  have hes : i / (PD.layout c).localLen < extra := by
    rcases Nat.eq_zero_or_pos extra with h0 | hpos
    · rw [h0, Nat.mul_zero] at hi
      exact absurd hi (Nat.not_lt_zero _)
    · exact Nat.div_lt_of_lt_mul hi
  have hss : i % (PD.layout c).localLen < (PD.layout c).localLen := Nat.mod_lt _ hlen
  obtain ⟨g, hgin, hgoff⟩ := Layout.off_exists (PD.layout c) hext (i % (PD.layout c).localLen) hss
  have hgbox : g ∈ (PD.box c).toSet := hgin
  obtain ⟨j, hjrecv, hjun⟩ := (recvRegion_existsUnique PS PD t h c hc g).mp hgbox
  refine ⟨(j, ⟨i / (PD.layout c).localLen, hes⟩, g), ⟨hjrecv, ?_⟩, ?_⟩
  · show i = i / (PD.layout c).localLen * (PD.layout c).localLen + (PD.layout c).off g
    rw [hgoff, Nat.mul_comm, Nat.div_add_mod]
  · rintro ⟨j', e', g'⟩ ⟨hrecv', hval'⟩
    have hg'box : g' ∈ (PD.box c).toSet := recvRegion_subset PS PD t c j' hrecv'
    have hg'lt : (PD.layout c).off g' < (PD.layout c).localLen :=
      Layout.off_lt_localLen (PD.layout c) g' hg'box
    have hsplit : i = e'.val * (PD.layout c).localLen + (PD.layout c).off g' := hval'
    have hoffEq : (PD.layout c).off g' = i % (PD.layout c).localLen := by
      rw [hsplit, Nat.mul_comm e'.val, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hg'lt]
    have hg' : g' = g :=
      Layout.off_injOn (PD.layout c) hg'box hgbox (by rw [hoffEq, hgoff])
    have he' : e' = ⟨i / (PD.layout c).localLen, hes⟩ := by
      refine Fin.ext ?_
      show e'.val = i / (PD.layout c).localLen
      rw [hsplit, Nat.mul_comm e'.val, Nat.mul_add_div hlen, Nat.div_eq_of_lt hg'lt,
        Nat.add_zero]
    have hj' : j' = j := hjun j' (hg' ▸ hrecv')
    exact Prod.ext hj' (Prod.ext he' hg')

/-- `build_peer_metadata`'s send displacement: the prefix sum of the send region sizes in
peer-coordinate order. -/
def sendDisp {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ) : ℕ :=
  ∑ j ∈ Finset.range k, (sendRegion PS PD t c j).size

/-- The workspace length `pack_source_regions` fills, that is
`workspace_requirements_for_peers`'s `send_len`. -/
def sendLen {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ) : ℕ :=
  sendDisp PS PD t c (PS.parts t) * extra

/-- The send-buffer index of the first element of peer `k`'s block for trailing index `e`:
`displacement * extra + e * spatial_len`, as `transfer_region_regions` computes it. -/
def sendSegStart {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (extra : ℕ)
    (k e : ℕ) : ℕ :=
  sendDisp PS PD t c k * extra + e * (sendRegion PS PD t c k).size

theorem sendDisp_succ {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) (k : ℕ) :
    sendDisp PS PD t c (k + 1) = sendDisp PS PD t c k + (sendRegion PS PD t c k).size :=
  Finset.sum_range_succ _ _

theorem sendDisp_mono {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ) :
    Monotone (sendDisp PS PD t c) := by
  have hstep : ∀ n, sendDisp PS PD t c n ≤ sendDisp PS PD t c (n + 1) := fun n => by
    rw [sendDisp_succ]
    exact Nat.le_add_right _ _
  intro a b hab
  obtain ⟨d, hd⟩ : ∃ d, b = a + d := ⟨b - a, by omega⟩
  rw [hd]
  clear hd hab
  induction d with
  | zero => exact le_rfl
  | succ d ih =>
    refine ih.trans ?_
    rw [← Nat.add_assoc]
    exact hstep (a + d)

/-- **Theorem 3, buffer disjointness.** A peer's block ends before the next peer's block
starts: with `e < extra` the whole block `[disp k * extra, (disp k + size k) * extra)` lies
below `disp k' * extra` for every later peer `k'`. So the peer segments are pairwise
disjoint. -/
theorem sendSeg_disjoint {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (extra : ℕ) {j j' : ℕ} (hjj' : j < j') (e : ℕ) (he : e < extra) (e' : ℕ) :
    sendSegStart PS PD t c extra j e + (sendRegion PS PD t c j).size ≤
      sendSegStart PS PD t c extra j' e' := by
  have hstep : sendDisp PS PD t c j + (sendRegion PS PD t c j).size ≤ sendDisp PS PD t c j' := by
    have hmono := sendDisp_mono PS PD t c (Nat.succ_le_of_lt hjj')
    rw [sendDisp_succ] at hmono
    exact hmono
  have hblocks : (sendDisp PS PD t c j + (sendRegion PS PD t c j).size) * extra ≤
      sendDisp PS PD t c j' * extra := Nat.mul_le_mul_right _ hstep
  have hexp : (sendDisp PS PD t c j + (sendRegion PS PD t c j).size) * extra =
      sendDisp PS PD t c j * extra + extra * (sendRegion PS PD t c j).size := by
    rw [Nat.add_mul, Nat.mul_comm extra]
  have hlen : e * (sendRegion PS PD t c j).size + (sendRegion PS PD t c j).size ≤
      extra * (sendRegion PS PD t c j).size := by
    have := Nat.succ_le_of_lt he
    calc e * (sendRegion PS PD t c j).size + (sendRegion PS PD t c j).size
        = (e + 1) * (sendRegion PS PD t c j).size := (Nat.succ_mul _ _).symm
      _ ≤ extra * (sendRegion PS PD t c j).size := Nat.mul_le_mul_right _ this
  show sendDisp PS PD t c j * extra + e * (sendRegion PS PD t c j).size +
      (sendRegion PS PD t c j).size ≤ sendDisp PS PD t c j' * extra + e' * _
  omega

/-- The last peer's block ends exactly at the workspace length. -/
theorem sendSeg_lt_sendLen {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (extra : ℕ) {j : ℕ} (hj : j < PS.parts t) (e : ℕ) (he : e < extra) :
    sendSegStart PS PD t c extra j e + (sendRegion PS PD t c j).size ≤
      sendLen PS PD t c extra := by
  have hstep : sendDisp PS PD t c j + (sendRegion PS PD t c j).size ≤ sendDisp PS PD t c (PS.parts t) := by
    have hmono := sendDisp_mono PS PD t c (Nat.succ_le_of_lt hj)
    rw [sendDisp_succ] at hmono
    exact hmono
  have hblocks : (sendDisp PS PD t c j + (sendRegion PS PD t c j).size) * extra ≤
      sendLen PS PD t c extra := Nat.mul_le_mul_right _ hstep
  have hexp : (sendDisp PS PD t c j + (sendRegion PS PD t c j).size) * extra =
      sendDisp PS PD t c j * extra + extra * (sendRegion PS PD t c j).size := by
    rw [Nat.add_mul, Nat.mul_comm extra]
  have hlen : e * (sendRegion PS PD t c j).size + (sendRegion PS PD t c j).size ≤
      extra * (sendRegion PS PD t c j).size := by
    have := Nat.succ_le_of_lt he
    calc e * (sendRegion PS PD t c j).size + (sendRegion PS PD t c j).size
        = (e + 1) * (sendRegion PS PD t c j).size := (Nat.succ_mul _ _).symm
      _ ≤ extra * (sendRegion PS PD t c j).size := Nat.mul_le_mul_right _ this
  unfold sendSegStart
  omega

/-! ## Theorem 4: end-to-end value preservation -/

/-- `pack_source_regions` at the sender: the value the send buffer holds for peer `k`,
trailing index `e` and payload slot `s`, which is the sender's storage of the coordinate
that slot decodes to in the send region. -/
def packedSlot {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M) (cS : Fin M → ℕ)
    (k e s : ℕ) (src : (Fin M → ℕ) → ℕ → α) : α :=
  src cS (e * (PS.layout cS).localLen +
    (PS.layout cS).off (Region.payloadCoord (sendRegion PS PD t cS k) s))

/-- `exchange_payloads` plus `unpack_destination` at the receiver: rank `c` reads peer `j`'s
block and unpacks payload slot `s`. The sender is `c[t := j]`, which packed those very bytes
because the send and receive regions are the same rectangle (theorem 2). -/
def recvSlot {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (j e s : ℕ) (src : (Fin M → ℕ) → ℕ → α) : α :=
  packedSlot PS PD t (Function.update c t j) (c t) e s src

/-- The sender's send region for the peer that sends to rank `c` on `j` is the receiver's
receive region. -/
theorem sendRegion_of_recv {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (j : ℕ) :
    sendRegion PS PD t (Function.update c t j) (c t) = recvRegion PS PD t c j := by
  rw [sendRegion_eq_recvRegion]
  simp only [Function.update_idem, Function.update_self, Function.update_eq_self]

/-- **Theorem 4: end-to-end value preservation.** For a coordinate of the receive region of
peer `j` and a trailing index `e`, the value that reaches the receiver from that peer is the
sender's storage of the same coordinate, at the sender's own slot
`e * localLen + off layoutS g`. The sender is `c[t := j]`; nothing about the exchange is
assumed beyond theorem 2. -/
theorem recvSlot_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M) (c : Fin M → ℕ)
    (j e : ℕ) (src : (Fin M → ℕ) → ℕ → α) (g : Fin N → ℕ)
    (hg : g ∈ (recvRegion PS PD t c j).toSet) :
    recvSlot PS PD t c j e (Region.payload (recvRegion PS PD t c j) g) src =
      src (Function.update c t j) (e * (PS.layout (Function.update c t j)).localLen +
        (PS.layout (Function.update c t j)).off g) := by
  unfold recvSlot packedSlot
  rw [sendRegion_of_recv, Region.payloadCoord_payload _ _ hg]

/-- The `skip_self` path (`copy_self_region`) writes the same value: for the peer that is
this rank, the sender `c[t := c t]` is the rank itself, so the direct copy and the
pack/exchange/unpack path agree. -/
theorem selfRegion_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (c : Fin M → ℕ) (e : ℕ) (src : (Fin M → ℕ) → ℕ → α) (g : Fin N → ℕ) (hg : g ∈ (recvRegion PS PD t c (c t)).toSet) :
    recvSlot PS PD t c (c t) e (Region.payload (recvRegion PS PD t c (c t)) g) src =
      src c (e * (PS.layout c).localLen + (PS.layout c).off g) := by
  rw [recvSlot_value PS PD t c (c t) e src g hg, Function.update_eq_self]

/-- The unique writer of a destination slot, as `unpack_write_unique` names it. -/
noncomputable def unpackWriter {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (extra i : ℕ) (hi : i < (PD.layout c).localLen * extra) :
    Fin (PS.parts t) × Fin extra × (Fin N → ℕ) :=
  Classical.choose (unpack_write_unique PS PD t h c hc extra hi)

/-- The writer `unpackWriter` names really writes that slot from a receive region. -/
theorem unpackWriter_spec {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (extra i : ℕ)
    (hi : i < (PD.layout c).localLen * extra) :
    (unpackWriter PS PD t h c hc extra i hi).2.2 ∈
        (recvRegion PS PD t c (unpackWriter PS PD t h c hc extra i hi).1).toSet ∧
      i = dstSlot PD c (unpackWriter PS PD t h c hc extra i hi).2.1
        (unpackWriter PS PD t h c hc extra i hi).2.2 :=
  (Classical.choose_spec (unpack_write_unique PS PD t h c hc extra hi)).1

/-- The destination storage of rank `c` after `unpack_destination`, at a slot inside the
written range: `unpack_write_unique` names the single writer of the slot, and the value is
the one that writer unpacks. -/
noncomputable def unpackedStorage {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (extra i : ℕ)
    (hi : i < (PD.layout c).localLen * extra)
    (src : (Fin M → ℕ) → ℕ → α) : α :=
  let w := unpackWriter PS PD t h c hc extra i hi
  recvSlot PS PD t c w.1 (w.2.1 : ℕ) (Region.payload (recvRegion PS PD t c w.1) w.2.2) src

/-- **Theorem 4, storage form.** The destination storage slot `e * localLen + off layoutD g`
of rank `c` holds the source value at the sender's slot `e * localLen + off layoutS g`,
where the sender is the rank owning `g` on the peer `j` side, that is `c[t := j]`. -/
theorem distributedTranspose_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (c : Fin M → ℕ) (hc : PD.Valid c) (extra : ℕ)
    (src : (Fin M → ℕ) → ℕ → α) (e : ℕ) (he : e < extra) (g : Fin N → ℕ)
    (j : Fin (PS.parts t)) (hj : g ∈ (recvRegion PS PD t c j).toSet)
    (hlt : dstSlot PD c e g < (PD.layout c).localLen * extra) :
    unpackedStorage PS PD t h c hc extra (dstSlot PD c e g) hlt src =
      src (Function.update c t j) (e * (PS.layout (Function.update c t j)).localLen +
        (PS.layout (Function.update c t j)).off g) := by
  have hwriter : (j, (⟨e, he⟩ : Fin extra), g) =
      unpackWriter PS PD t h c hc extra (dstSlot PD c e g) hlt := by
    refine (unpack_write_unique PS PD t h c hc extra hlt).unique ⟨hj, rfl⟩
      (unpackWriter_spec PS PD t h c hc extra _ hlt)
  unfold unpackedStorage
  rw [← hwriter]
  show recvSlot PS PD t c j e (Region.payload (recvRegion PS PD t c j) g) src = _
  exact recvSlot_value PS PD t c j e src g hj

/-- The destination slot bound that `distributedTranspose_value` needs, discharged from the
`extra` index bound and the box: `unpack_destination` never leaves the written range. -/
theorem dstSlot_lt {N M : ℕ} (PD : Pencil N M) (c : Fin M → ℕ) {g : Fin N → ℕ}
    (hg : g ∈ (PD.box c).toSet) {e extra : ℕ} (he : e < extra) :
    dstSlot PD c e g < (PD.layout c).localLen * extra := by
  have hoff : (PD.layout c).off g < (PD.layout c).localLen :=
    Layout.off_lt_localLen (PD.layout c) g hg
  unfold dstSlot
  calc e * (PD.layout c).localLen + (PD.layout c).off g
      < e * (PD.layout c).localLen + (PD.layout c).localLen := Nat.add_lt_add_left hoff _
    _ = (e + 1) * (PD.layout c).localLen := (Nat.succ_mul _ _).symm
    _ ≤ extra * (PD.layout c).localLen := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
    _ = (PD.layout c).localLen * extra := Nat.mul_comm _ _

/-- The receive region that holds `g` names the source's owner on the changed axis: the
sender of the exchange is the rank that owns `g` in the source. -/
theorem recvRegion_peer_eq_owner {N M : ℕ} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) {g : Fin N → ℕ} (hg : ∀ a, g a < PS.globalShape a)
    {cS cD : Fin M → ℕ} (hS : PS.Owns g cS) (hD : PD.Owns g cD) {j : Fin (PS.parts t)}
    (hj : g ∈ (recvRegion PS PD t cD j).toSet) : j.val = cS t := by
  have hvalid : PS.Valid (Function.update cD t j.val) := by
    intro t'
    rcases eq_or_ne t' t with rfl | hne
    · rw [Function.update_self]
      exact j.isLt
    · rw [Function.update_of_ne hne, h.parts]
      exact hD.1 t'
  have hown : PS.Owns g (Function.update cD t j.val) :=
    ⟨hvalid, ((Region.mem_inter_iff _ _ _).mp hj).1⟩
  have heq : cS = Function.update cD t j.val :=
    (Pencil.owns_existsUnique PS g hg).unique hS hown
  have := congrFun heq t
  rw [Function.update_self] at this
  exact this.symm

/-- The sender the exchange names is the source's owner. -/
theorem owner_eq_update {N M : ℕ} (PS PD : Pencil N M) (t : Fin M) (h : DecompChange PS PD t)
    {g : Fin N → ℕ} (hg : ∀ a, g a < PS.globalShape a) {cS cD : Fin M → ℕ}
    (hS : PS.Owns g cS) (hD : PD.Owns g cD) : cS = Function.update cD t (cS t) := by
  have hagree := Pencil.owns_agree_off_changed PS PD g h.shape h.parts h.off hg hS hD
  funext t'
  rcases eq_or_ne t' t with rfl | ht'
  · rw [Function.update_self]
  · rw [Function.update_of_ne ht', hagree t' ht']

/-- **Theorem 4: end-to-end value preservation across ranks.** For every in-bounds global
coordinate `g`, destination owner `cD`, source owner `cS` and trailing index `e < extra`, the
destination storage slot `e * localLen + off layoutD g` of `cD` holds the value of the source
storage slot `e * localLen + off layoutS g` of `cS`. `unpack_write_unique` gives the
exactly-once half, `recvRegion_peer_eq_owner` identifies the sender, and the value itself is
`distributedTranspose_value`. -/
theorem distributedTranspose_owner_value {N M : ℕ} {α : Type} (PS PD : Pencil N M) (t : Fin M)
    (h : DecompChange PS PD t) (extra : ℕ) (src : (Fin M → ℕ) → ℕ → α)
    {g : Fin N → ℕ} (hg : ∀ a, g a < PS.globalShape a) {cS cD : Fin M → ℕ}
    (hS : PS.Owns g cS) (hD : PD.Owns g cD) (e : ℕ) (he : e < extra)
    (j : Fin (PS.parts t)) (hj : g ∈ (recvRegion PS PD t cD j).toSet)
    (hlt : dstSlot PD cD e g < (PD.layout cD).localLen * extra) :
    unpackedStorage PS PD t h cD hD.1 extra (dstSlot PD cD e g) hlt src =
      src cS (e * (PS.layout cS).localLen + (PS.layout cS).off g) := by
  rw [distributedTranspose_value PS PD t h cD hD.1 extra src e he g j hj hlt,
    recvRegion_peer_eq_owner PS PD t h hg hS hD hj, owner_eq_update PS PD t h hg hS hD]
  simp only [Function.update_self]

end PencilSpec
