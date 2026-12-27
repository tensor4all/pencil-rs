import PencilSpec.Algorithm.Io.IoFormat

/-! The payload of `serial_hdf5.rs`: one process packs and unpacks the whole logical array, first
axis fastest. The same bytes are the file image of any process grid. -/
namespace PencilSpec.Algorithm.Io.SerialPersistence

open PencilSpec.Spec.Array.Distribution PencilSpec.Spec.Array.ArrayOps
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm.Array.ArrayLayout

variable {α : Type} {N M width : ℕ} {encode : α → Bytes} {decode : Bytes → α}

/-- The logical shape of a serial slice. -/
def dims (shape : Fin N → ℕ) (extra : List ℕ) : List ℕ := List.ofFn shape ++ extra

/-- `write_hdf5_serial`: `encode_le` for each element of the slice, in order. -/
def serialPack (encode : α → Bytes) (values : ℕ → α) (count : ℕ) : Bytes :=
  (List.range count).flatMap fun k => encode (values k)

/-- `read_hdf5_serial`: `decode_le` of chunk `k`. -/
def serialRead (decode : Bytes → α) (packed : Bytes) (width k : ℕ) : α :=
  decode ((packed.drop (width * k)).take width)

/-- The one coordinate of a serial process owns every valid point. -/
lemma serial_owns (shape : Fin N → ℕ) (c : Fin 0 → ℕ) (g : Fin N → ℕ) :
    (serialDist shape).Owns c g ↔ ∀ a, g a < shape a :=
  ⟨fun h => h.2.1, fun h => ⟨fun t => t.elim0, h, fun t => t.elim0⟩⟩

/-- The memory slot of a serial process is the logical column-major index. -/
lemma serial_slot (shape : Fin N → ℕ) (extra : List ℕ) (c : Fin 0 → ℕ) (g : Fin N → ℕ)
    (e : List ℕ) : (localPlan (serialDist shape) 1 extra c).slot
      (relative (serialDist shape) 1 c g) e =
        colMajorOffset (dims shape extra) (List.ofFn g ++ e) := by
  classical
  have none (a : Fin N) : ¬ ∃ t : Fin 0, (serialDist shape).decomp t = a := fun ⟨t, _⟩ => t.elim0
  have lo (a : Fin N) : (rankLayout (serialDist shape) 1 c).lo a = 0 := by
    unfold rankLayout; dsimp only; rw [dite_eq_right (none a)]
  have hi (a : Fin N) : (rankLayout (serialDist shape) 1 c).hi a = shape a := by
    unfold rankLayout; dsimp only; rw [dite_eq_right (none a)]; rfl
  have spatial : (localPlan (serialDist shape) 1 extra c).spatial = shape := by
    funext a; change (rankLayout (serialDist shape) 1 c).hi a - _ = _; rw [hi, lo]; rfl
  have index : relative (serialDist shape) 1 c g = g := by
    funext a; change g a - (rankLayout (serialDist shape) 1 c).lo a = _; rw [lo]; rfl
  unfold PhysicalDecodePlan.slot PhysicalDecodePlan.physical dims
  rw [spatial, index]
  rfl

/-- The packed slice is the file image of the serial distribution. -/
theorem serialPack_image (shape : Fin N → ℕ) (extra : List ℕ) (values : ℕ → α)
    (codec : CodecValid width encode decode) (j : ℕ) (hj : j < width * (dims shape extra).prod) :
    (serialPack encode values (dims shape extra).prod)[j]? =
      some (wireByte (serialDist shape) 1 extra (fun _ => values) encode width j) := by
  have pos : 0 < width := Nat.pos_of_ne_zero fun h => by simp [h] at hj
  have hk : j / width < (dims shape extra).prod := Nat.div_lt_of_lt_mul hj
  have hb := Nat.mod_lt j pos
  obtain ⟨valid, back⟩ := indices_roundTrip _ _ hk
  obtain ⟨gs, e, hg, he, split⟩ : ∃ gs e, ValidExtra (List.ofFn shape) gs ∧ ValidExtra extra e ∧
      colMajorDecode (dims shape extra) (j / width) = gs ++ e :=
    ⟨_, _, List.forall₂_take_append _ _ _ valid, List.forall₂_drop_append _ _ _ valid,
      (List.take_append_drop _ _).symm⟩
  have len : gs.length = N := by simpa using hg.length_eq
  let g : Fin N → ℕ := fun a => gs[a.val]'(by rw [len]; exact a.isLt)
  have gsEq : List.ofFn g = gs := List.ext_getElem (by simp [len]) fun i _ _ => by simp [g]
  have own : (serialDist shape).Owns (fun t => t.elim0) g := (serial_owns shape _ g).mpr fun a => by
    have := List.forall₂_iff_get.mp hg
    simpa [g] using this.2 a.val (by rw [len]; exact a.isLt) (by simp)
  have placed := wireByte_at (serialDist shape) 1 extra (fun _ => values) codec own he hb
  have offset : colMajorOffset (dims shape extra) (List.ofFn g ++ e) = j / width := by
    rw [gsEq, ← split, back]
  rw [serial_slot, offset] at placed
  rw [show List.ofFn (serialDist shape).globalShape ++ extra = dims shape extra from rfl, offset,
    Nat.div_add_mod] at placed
  rw [placed]
  unfold serialPack
  conv_lhs => rw [← Nat.div_add_mod j width]
  rw [List.range_eq_range', packed_byte _ (fun k => (codec (values k)).1) _ _ _ _ hk hb, zero_add]

/-- **`serialDist`**: a parallel reader on any process grid finds each element of a serial slice. -/
theorem serial_write_roundTrip (shape : Fin N → ℕ) (extra : List ℕ) (PR : PencilDist N M)
    (same : shape = PR.globalShape) (perm : Equiv.Perm (Fin N)) (values : ℕ → α)
    (codec : CodecValid width encode decode) :
    LogicalPersistenceRoundTrip (serialDist shape) PR extra extra
      (fun _ g e => values (colMajorOffset (dims shape extra)
        (List.ofFn g ++ ((extraEquiv extra).symm e).val)))
      (readFile PR perm extra (wireByte (serialDist shape) 1 extra (fun _ => values) encode width)
        width decode) := by
  have round := mpiIo_roundTrip_refines_spec (serialDist shape) PR same 1 perm extra
    (fun _ => values) codec
  refine ⟨round.1, round.2.1, fun g w r hw hr e he he' => ?_⟩
  rw [round.2.2 g w r hw hr e he he']
  unfold readPhysical
  rw [serial_slot]

/-- **`serialDist`** as the reader: a serial slice receives each element that any process grid
wrote. `packed` is the whole payload of the file. -/
theorem serial_read_roundTrip (PW : PencilDist N M) (perm : Equiv.Perm (Fin N)) (extra : List ℕ)
    (src : (Fin M → ℕ) → ℕ → α) (codec : CodecValid width encode decode) (packed : Bytes)
    (payload : ∀ j < width * (dims PW.globalShape extra).prod,
      packed[j]? = some (wireByte PW perm extra src encode width j)) :
    LogicalPersistenceRoundTrip PW (serialDist PW.globalShape) extra extra
      (readPhysical PW perm extra src)
      (fun _ g e => serialRead decode packed width (colMajorOffset (dims PW.globalShape extra)
        (List.ofFn g ++ ((extraEquiv extra).symm e).val))) := by
  refine ⟨rfl, rfl, fun g w r hw hr e he he' => ?_⟩
  simp only [readPhysical, Equiv.symm_apply_apply]
  have valid : ValidExtra (dims PW.globalShape extra) (List.ofFn g ++ e) :=
    bounds_append (spatial_bounds hw.2.1) he
  have bound := colMajorOffset_lt_prod _ _ valid
  have chunk : (packed.drop (width * colMajorOffset (dims PW.globalShape extra)
      (List.ofFn g ++ e))).take width =
      encode (src w ((localPlan PW perm extra w).slot (relative PW perm w g) e)) :=
    List.ext_getElem? fun b => by
      rw [List.getElem?_take, List.getElem?_drop]
      split
      · rename_i hb
        rw [payload _ (by
          have h := Nat.mul_le_mul_left width bound
          rw [Nat.mul_succ] at h; omega)]
        exact wireByte_at PW perm extra src codec hw he hb
      · exact (List.getElem?_eq_none (by rw [(codec _).1]; omega)).symm
  unfold serialRead
  rw [chunk, (codec _).2]

end PencilSpec.Algorithm.Io.SerialPersistence
