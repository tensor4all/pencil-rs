import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Spec.Array.Remap

/-! `agree_plan_descriptor` (`spatial_remap.rs`): ranks that build a remap plan hold the same raw
offsets, not only the same map. -/
namespace PencilSpec.Algorithm.Array.SpatialRemap.Agreement

open Finset
open PencilSpec.Algorithm.Array.LayoutPreflight PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Spec.Array.Collectives PencilSpec.Spec.Array.Remap

variable {N M k : ℕ}

/-- The layout words of one pencil. -/
structure PencilWords (N M : ℕ) where
  shape : Fin N → ℕ
  decomp : Fin M → ℕ
  perm : Fin N → ℕ

/-- One rank's plan request. `N` and `M` are agreed by an earlier header. -/
structure RemapCall (N M : ℕ) where
  ranks : ℕ
  grid : Fin M → ℕ
  source : PencilWords N M
  destination : PencilWords N M
  extra : List ℕ
  signs : Fin N → ℤ
  offsets : Fin N → ℤ
  /-- Size, alignment and names of the element type. -/
  element : List ℕ

/-- `offset as u128`: two's complement. -/
def offsetBits (offset : ℤ) : ℕ := (offset % 2 ^ 128).toNat

/-- `bits as u64` and `(bits >> 64) as u64`. -/
def offsetWords (offset : ℤ) : List ℕ := [offsetBits offset % 2 ^ 64, offsetBits offset / 2 ^ 64]

/-- `sign_word`: `sign as u8 as u64` for an `i8`. -/
def signWord (sign : ℤ) : ℕ := (sign % 2 ^ 8).toNat

namespace RemapCall

def pencil (p : PencilWords N M) : List ℕ :=
  List.ofFn p.shape ++ List.ofFn p.decomp ++ List.ofFn p.perm

/-- The words of fixed length: the header, the process grid and both pencils. -/
def front (c : RemapCall N M) : List ℕ :=
  [2, 0x434d0001, 0x3601, N, M, c.ranks] ++ List.ofFn c.grid ++ pencil c.source ++
    pencil c.destination

/-- `build_descriptor`. -/
def words (c : RemapCall N M) : List ℕ :=
  c.front ++ (c.extra.length :: c.extra) ++ (List.ofFn fun a => signWord (c.signs a)) ++
    (List.ofFn fun a => offsetWords (c.offsets a)).flatten ++ c.element

/-- The offsets are `i128` values. -/
def InRange (c : RemapCall N M) : Prop := ∀ a, -2 ^ 127 ≤ c.offsets a ∧ c.offsets a < 2 ^ 127

end RemapCall

/-- `agree_plan_descriptor` on rank `r`: the length, the allocation, then MIN and MAX over the
words. A length that overflows `usize` is not modeled. -/
def agreePlan [NeZero k] (calls : Fin k → RemapCall N M) (allocates : Fin k → Bool) (r : Fin k) :
    Except Error Unit :=
  if univ.inf' univ_nonempty (fun s => (calls s).words.length) ≠
      univ.sup' univ_nonempty (fun s => (calls s).words.length) then .error .descriptorMismatch
  else (agree .preconditionFailed (fun s =>
      if allocates s then .ok () else .error .allocationFailed) r).bind fun _ =>
    if ¬ reductionsEqual (fun s => (calls s).words) (calls r).words.length then
      .error .descriptorMismatch
    else .ok ()

lemma offsetWords_injective {a b : ℤ} (ha : -2 ^ 127 ≤ a ∧ a < 2 ^ 127)
    (hb : -2 ^ 127 ≤ b ∧ b < 2 ^ 127) (h : offsetWords a = offsetWords b) : a = b := by
  simp only [offsetWords, List.cons.injEq, and_true] at h
  have bits : offsetBits a = offsetBits b := by
    rw [← Nat.mod_add_div (offsetBits a) (2 ^ 64), ← Nat.mod_add_div (offsetBits b) (2 ^ 64), h.1,
        h.2]
  unfold offsetBits at bits
  omega

lemma flatten_length (f : Fin N → List ℕ) (len : ∀ a, (f a).length = 2) :
    (List.ofFn f).flatten.length = 2 * N := by
  induction N with
  | zero => rfl
  | succ n ih =>
    rw [List.ofFn_succ, List.flatten_cons, List.length_append, len 0, ih _ fun a => len a.succ]
    omega

lemma flatten_injective {f g : Fin N → List ℕ} (len : ∀ a, (f a).length = (g a).length)
    (h : (List.ofFn f).flatten = (List.ofFn g).flatten) : f = g := by
  induction N with
  | zero => exact funext fun a => a.elim0
  | succ n ih =>
    simp only [List.ofFn_succ, List.flatten_cons] at h
    obtain ⟨h0, hs⟩ := List.append_inj h (len 0)
    have := ih (fun a => len a.succ) hs
    funext a
    refine Fin.cases h0 (fun a => congrFun this a) a

/-- Equal descriptors hold equal raw offsets. -/
theorem words_offsets {c d : RemapCall N M} (hc : c.InRange) (hd : d.InRange)
    (h : c.words = d.words) : RawOffsetAgreement c.offsets d.offsets := by
  have front : c.front.length = d.front.length := by
    simp [RemapCall.front, RemapCall.pencil]
  have offsets (e : RemapCall N M) :
      ((List.ofFn fun a => offsetWords (e.offsets a)).flatten).length = 2 * N := by
    exact flatten_length _ fun _ => rfl
  simp only [RemapCall.words, List.append_assoc, List.cons_append] at h
  obtain ⟨-, h⟩ := List.append_inj h front
  obtain ⟨extra, h⟩ := List.cons.inj h
  obtain ⟨-, h⟩ := List.append_inj h extra
  obtain ⟨-, h⟩ := List.append_inj h (by simp)
  obtain ⟨h, -⟩ := List.append_inj h ((offsets c).trans (offsets d).symm)
  have := flatten_injective (f := fun a => offsetWords (c.offsets a))
    (g := fun a => offsetWords (d.offsets a)) (fun _ => rfl) h
  exact funext fun a => offsetWords_injective (hc a) (hd a) (congrFun this a)

/-- **`RawOffsetAgreement`** after a successful descriptor agreement, for `i128` offsets. -/
theorem agreePlan_offsets [NeZero k] (calls : Fin k → RemapCall N M) (allocates : Fin k → Bool)
    (range : ∀ r, (calls r).InRange) (r : Fin k) (ok : agreePlan calls allocates r = .ok ())
    (s t : Fin k) : RawOffsetAgreement (calls s).offsets (calls t).offsets := by
  unfold agreePlan at ok
  by_cases lengths : univ.inf' univ_nonempty (fun s => (calls s).words.length) ≠
      univ.sup' univ_nonempty (fun s => (calls s).words.length)
  · rw [ite_eq_left lengths] at ok; cases ok
  rw [ite_eq_right lengths] at ok
  have len (s : Fin k) : (calls s).words.length = (calls r).words.length :=
    (inf'_eq_sup'_iff univ_nonempty _).mp (not_not.mp lengths) s (mem_univ s) r (mem_univ r)
  have same : reductionsEqual (fun s => (calls s).words) (calls r).words.length := by
    by_contra bad
    simp only [bad, not_false_eq_true, ite_true] at ok
    cases h : agree .preconditionFailed (fun s =>
      if allocates s then Except.ok () else .error Error.allocationFailed) r <;>
      rw [h] at ok <;> cases ok
  have eq := (reductionsEqual_iff _ _ len).mp same
  exact words_offsets (range s) (range t) (eq.mp rfl s (mem_univ s) t (mem_univ t))

end PencilSpec.Algorithm.Array.SpatialRemap.Agreement
