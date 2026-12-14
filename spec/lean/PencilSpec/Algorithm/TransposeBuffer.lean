import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card
import Mathlib.Logic.Equiv.Basic

/-!
# The flat peer buffer of a packed exchange

`crates/pencil-array/src/transpose.rs` holds one payload buffer per direction. Peer `k`
occupies the block that starts at its spatial displacement, one `spatial_len` per trailing
index, and the payload slots of the peer's region follow inside it, so the flat index of a
payload is

`displacement k * extra + e * spatial_len k + slot`.

- `PeerSlot` is the triple that index encodes.
- `PeerSlot.index` is that formula, the `payload_offset` of `transfer_region_regions`.
- `PeerSlot.index_inj` and `PeerSlot.index_bijective` say the triples and the flat indices
  `0 ..< disp (parts) * extra` correspond exactly, and `PeerSlot.start_add_size_le_start` says
  a peer's block ends before the next peer's block starts.

Everything here is arithmetic over the payload counts: nothing knows about pencils, MPI or
which side of the exchange a buffer belongs to. `TransposeDistributed.lean` instantiates it
with the send and receive region sizes and `TransposeExchange.lean` with the two flat
buffers.
-/

namespace PencilSpec.Algorithm.TransposeBuffer


open Finset

/-- One element of a flat peer buffer: the peer, the trailing (`extra`) index, and the
payload slot inside the peer's spatial region. `transfer_region_regions` writes peer `k`
at `displacement k * extra` and blocks of `spatial_len k` per trailing index. -/
abbrev PeerSlot (parts extra : ℕ) (size : ℕ → ℕ) :=
  Σ peer : Fin parts, Σ _ : Fin extra, Fin (size peer.val)

namespace PeerSlot

variable {parts extra : ℕ} {size : ℕ → ℕ}

/-- `build_peer_metadata`'s displacement for peer `k`, that is
`send_spatial_displacement` and `receive_spatial_displacement`: the payload count of the
peers before `k`. -/
def disp (size : ℕ → ℕ) (k : ℕ) : ℕ := ∑ i ∈ Finset.range k, size i

/-- The buffer length, `workspace_requirements_for_peers`'s `send_len` and `receive_len`:
the whole displacement times the trailing extent. -/
def len (parts extra : ℕ) (size : ℕ → ℕ) : ℕ := disp size parts * extra

/-- Start of the block of peer `k` for trailing index `e`: `displacement * extra +
e * spatial_len`, which is the `payload_offset` of `transfer_region_regions`. -/
def start (extra : ℕ) (size : ℕ → ℕ) (k e : ℕ) : ℕ := disp size k * extra + e * size k

/-- The flat buffer index of one element. -/
def index (w : PeerSlot parts extra size) : ℕ :=
  start extra size w.1.val w.2.1.val + w.2.2.val

/-- The flat index is the segment start plus the payload slot. -/
theorem index_mk (k : Fin parts) (e : Fin extra) (s : Fin (size k.val)) :
    index ⟨k, e, s⟩ = disp size k.val * extra + e.val * size k.val + s.val := rfl

theorem disp_succ (size : ℕ → ℕ) (k : ℕ) :
    disp size (k + 1) = disp size k + size k :=
  Finset.sum_range_succ (fun i => size i) k

/-- The displacement is monotone, so the peer blocks appear in peer order. -/
theorem disp_mono (size : ℕ → ℕ) : Monotone (disp size) := by
  have hstep : ∀ n, disp size n ≤ disp size (n + 1) := fun n => by
    rw [disp_succ]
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

/-- **A peer's block ends before the next peer's block starts.** With `e < extra` the whole
block of peer `k` lies below the start of every later peer's block, which is what makes the
peer segments pairwise disjoint. -/
theorem start_add_size_le_start {k e : ℕ} (he : e < extra) {k' e' : ℕ} (hk : k + 1 ≤ k') :
    start extra size k e + size k ≤ start extra size k' e' := by
  have hstep : start extra size k e + size k ≤ start extra size (k + 1) 0 := by
    unfold start
    rw [Nat.zero_mul, Nat.add_zero, disp_succ, Nat.add_mul]
    have hmul : (e + 1) * size k ≤ size k * extra := by
      have h : (e + 1) * size k ≤ extra * size k := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt he)
      rwa [Nat.mul_comm extra (size k)] at h
    have hexp : disp size k * extra + e * size k + size k =
        disp size k * extra + (e + 1) * size k := by
      rw [Nat.succ_mul, Nat.add_assoc]
    rw [hexp]
    exact Nat.add_le_add_left hmul _
  have hnext : disp size (k + 1) * extra ≤ disp size k' * extra :=
    Nat.mul_le_mul_right _ (disp_mono size hk)
  unfold start at hstep ⊢
  omega

/-- Blocks of the same peer are ordered by the trailing index. -/
theorem start_le_start_of_le {k e e' : ℕ} (he : e ≤ e') :
    start extra size k e ≤ start extra size k e' := by
  unfold start
  have : e * size k ≤ e' * size k := Nat.mul_le_mul_right _ he
  omega

/-- A later trailing index of the same peer starts at or after the end of an earlier one. -/
theorem start_add_size_le_start_of_lt {k : ℕ} {e e' : ℕ} (he : e < e') :
    start extra size k e + size k ≤ start extra size k e' := by
  have hstep : start extra size k e + size k = start extra size k (e + 1) := by
    unfold start
    rw [Nat.succ_mul, Nat.add_assoc]
  rw [hstep]
  exact start_le_start_of_le (Nat.succ_le_of_lt he)

/-- A later peer's flat index is larger, so peer blocks do not overlap. -/
theorem index_lt_of_peer_lt {k k' : Fin parts} (hk : k < k') (e : Fin extra)
    (s : Fin (size k.val)) (e' : Fin extra) (s' : Fin (size k'.val)) :
    index ⟨k, e, s⟩ < index ⟨k', e', s'⟩ := by
  have hle := start_add_size_le_start (size := size) (extra := extra) e.isLt (k := k.val)
    (k' := k'.val) (e' := e'.val) (by omega)
  have h₁ : index ⟨k, e, s⟩ < start extra size k.val e.val + size k.val := by
    rw [index_mk]
    unfold start
    omega
  have h₂ : start extra size k'.val e'.val ≤ index ⟨k', e', s'⟩ := by
    rw [index_mk]
    unfold start
    omega
  omega

/-- A later trailing index of the same peer has a larger flat index. -/
theorem index_lt_of_trailing_lt {k : Fin parts} {e e' : Fin extra} (he : e < e')
    (s : Fin (size k.val)) (s' : Fin (size k.val)) :
    index ⟨k, e, s⟩ < index ⟨k, e', s'⟩ := by
  have hle := start_add_size_le_start_of_lt (size := size) (extra := extra) (k := k.val) he
  have h₁ : index ⟨k, e, s⟩ < start extra size k.val e.val + size k.val := by
    rw [index_mk]
    unfold start
    omega
  have h₂ : start extra size k.val e'.val ≤ index ⟨k, e', s'⟩ := by
    rw [index_mk]
    unfold start
    omega
  omega

/-- The flat index determines the element: two slots with the same index are the same slot.
So `pack_source_regions` and `unpack_destination` never write one slot from two peers. -/
theorem index_inj : Function.Injective (index (parts := parts) (extra := extra) (size := size)) := by
  rintro ⟨k, e, s⟩ ⟨k', e', s'⟩ h
  have hk : k = k' := by
    refine Fin.ext ?_
    rcases lt_trichotomy k.val k'.val with hlt | heq | hgt
    · exact absurd h (ne_of_lt (index_lt_of_peer_lt hlt e s e' s'))
    · exact heq
    · exact absurd h.symm (ne_of_lt (index_lt_of_peer_lt hgt e' s' e s))
  subst hk
  have he : e = e' := by
    refine Fin.ext ?_
    rcases lt_trichotomy e.val e'.val with hlt | heq | hgt
    · exact absurd h (ne_of_lt (index_lt_of_trailing_lt hlt s s'))
    · exact heq
    · exact absurd h.symm (ne_of_lt (index_lt_of_trailing_lt hgt s' s))
  subst he
  have hs : s = s' := by
    refine Fin.ext ?_
    rw [index_mk, index_mk] at h
    omega
  rw [hs]

/-- Every slot of the buffer lies inside it. -/
theorem index_lt_len (w : PeerSlot parts extra size) : index w < len parts extra size := by
  have hk : w.1.val + 1 ≤ parts := by have := w.1.isLt; omega
  have hle := start_add_size_le_start (size := size) (extra := extra) w.2.1.isLt
    (k := w.1.val) (k' := parts) (e' := 0) hk
  have hbound : disp size w.1.val * extra + w.2.1.val * size w.1.val + size w.1.val ≤
      disp size parts * extra := by
    unfold start at hle
    rw [Nat.zero_mul, Nat.add_zero] at hle
    exact hle
  have hpos : w.2.2.val < size w.1.val := w.2.2.isLt
  unfold index len start
  omega

/-- Finishing the last peer's block at trailing index zero gives the buffer length, which is
where `send_len` and `receive_len` stop. -/
theorem start_zero (parts extra : ℕ) (size : ℕ → ℕ) :
    start extra size parts 0 = len parts extra size := by
  unfold start len
  rw [Nat.zero_mul, Nat.add_zero]

/-- The buffer length counts the slots: the trailing extent times the peer payloads. -/
theorem card_peerSlot (parts extra : ℕ) (size : ℕ → ℕ) :
    Fintype.card (PeerSlot parts extra size) = len parts extra size := by
  have hinner : ∀ k : Fin parts,
      Fintype.card (Σ _ : Fin extra, Fin (size k.val)) = extra * size k.val := by
    intro k
    rw [Fintype.card_sigma]
    simp
  rw [Fintype.card_sigma]
  simp only [hinner]
  rw [← Finset.mul_sum, Fin.sum_univ_eq_sum_range, len, disp, Nat.mul_comm]

/-- Every slot of the buffer is one of its flat indices: `PeerSlot.index` bundled with the
bound covers `0 ..< len`. -/
theorem index_surjective :
    Function.Surjective (fun w : PeerSlot parts extra size =>
      (⟨index w, index_lt_len w⟩ : Fin (len parts extra size))) := by
  have himage : Finset.image (fun w : PeerSlot parts extra size => index w)
      (Finset.univ : Finset (PeerSlot parts extra size)) = Finset.range (len parts extra size) := by
    refine Finset.eq_of_subset_of_card_le ?_ ?_
    · intro i hi
      obtain ⟨w, -, rfl⟩ := Finset.mem_image.mp hi
      exact Finset.mem_range.mpr (index_lt_len w)
    · rw [Finset.card_range, Finset.card_image_of_injective _ index_inj, Finset.card_univ,
        card_peerSlot]
  intro i
  have hi : i.val ∈ Finset.image (fun w : PeerSlot parts extra size => index w) Finset.univ := by
    rw [himage]
    exact Finset.mem_range.mpr i.isLt
  obtain ⟨w, -, hw⟩ := Finset.mem_image.mp hi
  exact ⟨w, Fin.ext hw⟩

/-- The slot and the flat index correspond exactly. -/
theorem index_bijective :
    Function.Bijective (fun w : PeerSlot parts extra size =>
      (⟨index w, index_lt_len w⟩ : Fin (len parts extra size))) :=
  ⟨fun _a _b h => index_inj (congrArg Fin.val h), index_surjective⟩

/-- The slots of a buffer, as the flat indices they occupy. -/
noncomputable def peerEquiv (parts extra : ℕ) (size : ℕ → ℕ) :
    PeerSlot parts extra size ≃ Fin (len parts extra size) :=
  Equiv.ofBijective _ index_bijective

/-- The flat index of a slot is the value the equivalence gives it. -/
theorem peerEquiv_apply (w : PeerSlot parts extra size) :
    peerEquiv parts extra size w = ⟨index w, index_lt_len w⟩ := rfl

/-- Reading a flat buffer through the equivalence: the slot at a slot's own index is that
slot, so a buffer defined by `f ∘ (peerEquiv …).symm` reads back `f` at every slot. -/
theorem peerEquiv_symm_index (w : PeerSlot parts extra size) :
    (peerEquiv parts extra size).symm ⟨index w, index_lt_len w⟩ = w := by
  rw [← peerEquiv_apply]
  exact Equiv.symm_apply_apply _ _

end PeerSlot

end PencilSpec.Algorithm.TransposeBuffer
