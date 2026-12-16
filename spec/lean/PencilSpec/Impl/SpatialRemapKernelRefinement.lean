import Aeneas
import PencilSpec.Spec.Remap
import PencilSpec.Algorithm.ArrayLayout
import PencilSpec.Algorithm.SpatialRemap
import PencilSpec.Impl.SpatialRemapKernel

/-!
# Refinement of the Aeneas-extracted `spatial_remap_kernel.rs`

Every public kernel returns an outer `ok` on all inputs and both `usize` widths. The theorems
give the exact `Ok` values, `Err` variants and mutable-slice post-states:
- `sign_word`: the two's-complement byte of the sign, injective on `i8`.
- `decode_local_logical`, `decode_global_coordinate`: `Algorithm.ArrayLayout.colMajorDecode`
  on acceptance, with `out` unchanged on every error; the errors are exactly an index at or
  past the length, a zero extent, or a nonzero residual (an index at or past the product).
- `local_source_offset`: `Algorithm.Transpose.Layout.off` of an in-box coordinate whose
  memory extents multiply within `usize`.
- `prefix_displacements`: the exclusive prefix sums, which `validate_partition_layout` then
  accepts; the first negative count or prefix above `i32::MAX` stops it.
- `validate_partition_layout`: acceptance exactly for
  `Algorithm.SpatialRemap.SpatialRemapRouting.ValidPartition` with nonnegative entries.
- `validate_payload_layout`, `fill_scaled_payload_layout`: the check order and the exact
  scaled `ValidPartition`s of the payload send and receive buffers.
-/

namespace PencilSpec.Impl.SpatialRemapKernelRefinement

open Aeneas Aeneas.Std Result
open PencilSpec.Algorithm.ArrayLayout
open PencilSpec.Algorithm.SpatialRemap.SpatialRemapRouting
open PencilSpec.Impl.SpatialRemapKernel

/-! ## Slice contents and reference predicates -/

/-- The natural-number contents of a `usize` slice. -/
def vals (s : Slice Std.Usize) : List ℕ := s.val.map (·.val)

/-- The integer contents of an `i32` slice. -/
def ivals (s : Slice Std.I32) : List ℤ := s.val.map (·.val)

/-- The checks `decode_local_logical` runs before it writes `out`. -/
def DecodeAccepts (idx len : ℕ) (shape : List ℕ) (outLen : ℕ) : Prop :=
  shape.length = outLen ∧ idx < len ∧ (∀ d ∈ shape, 0 < d) ∧ idx < shape.prod

/-- The pre-check of `local_source_offset`: equal lengths, `lo ≤ g < hi` on every axis, and
every memory position names an axis below the rank. -/
def BoxAccepts (g lo hi perm shapeMem : List ℕ) : Prop :=
  lo.length = g.length ∧ hi.length = g.length ∧ perm.length = g.length ∧
    shapeMem.length = g.length ∧
    ∀ i < g.length, lo[i]! ≤ g[i]! ∧ g[i]! < hi[i]! ∧ perm[i]! < g.length

/-- The local coordinates in memory order: position `pos` holds
`g[perm[pos]] - lo[perm[pos]]`. -/
def memCoords (g lo perm : List ℕ) : List ℕ := perm.map (fun a => g[a]! - lo[a]!)

/-- The exclusive prefix sum of the first `p` entries. -/
def prefixSum (c : List ℤ) (p : ℕ) : ℤ := (c.take p).sum

/-- Peer `p` passes `prefix_displacements`' checks: a nonnegative count and a displacement
that fits `i32`. -/
def PrefixPeerOk (c : List ℤ) (p : ℕ) : Prop := 0 ≤ c[p]! ∧ prefixSum c p ≤ I32.max

/-- Peer `q` passes every check of `validate_partition_layout`: nonnegative entries, the
displacement is the prefix sum, and the segment ends within `len`. -/
def SegmentOk (c d : List ℤ) (len : ℕ) (q : ℕ) : Prop :=
  0 ≤ c[q]! ∧ 0 ≤ d[q]! ∧ d[q]! = prefixSum c q ∧ prefixSum c (q + 1) ≤ len

/-- The displacement function with the sentinel `len` at `n`, as in `ValidPartition`. -/
def sentinelDisp (d : List ℤ) (n len : ℕ) (p : ℕ) : ℕ := if p < n then (d[p]!).toNat else len

/-- The error, if any, of scaling one segment by `e` in `scale_segment`. -/
def scaleErr (c d e : ℕ) : Option SpatialRemapKernelError :=
  if Usize.max < c * e ∨ Usize.max < d * e then some .SizeOverflow
  else if I32.max < ((c * e : ℕ) : ℤ) ∨ I32.max < ((d * e : ℕ) : ℤ) then some .MpiCountOverflow
  else none

/-- Peer `p`'s failure in `fill_scaled_payload_layout`'s scaling loop, and whether its
payload send segment was written before the failure. -/
def peerFailure (a b c d : List ℤ) (e p : ℕ) : Option (SpatialRemapKernelError × Bool) :=
  if a[p]! < 0 ∨ b[p]! < 0 ∨ c[p]! < 0 ∨ d[p]! < 0 then some (.MpiCountOverflow, false)
  else match scaleErr (a[p]!).toNat (b[p]!).toNat e with
    | some err => some (err, false)
    | none =>
      match scaleErr (c[p]!).toNat (d[p]!).toNat e with
      | some err => some (err, true)
      | none => none

/-- Entries `0 ..< k` scaled by `e`, then the original entries from `k` on. -/
def scaledPrefix (src old : List ℤ) (e k : ℕ) : List ℤ :=
  (src.take k).map (· * (e : ℤ)) ++ old.drop k

/-! ## Private helpers -/

private lemma pa_wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

@[local simp] private lemma pa_vals_length (s : Slice Std.Usize) :
    (vals s).length = s.length := by
  simp [vals]

private lemma pa_vals_get (s : Slice Std.Usize) (i : ℕ) (hi : i < s.length) :
    (vals s)[i]! = (s.val[i]'hi).val := by
  simp [vals, hi]

private lemma pa_vals_drop (s : Slice Std.Usize) (j : ℕ) (hj : j < s.length) :
    (vals s).drop j = (s.val[j]'hj).val :: (vals s).drop (j + 1) := by
  rw [List.drop_eq_getElem_cons (by simpa using hj)]
  simp [vals]

private lemma pa_vals_set (o : Slice Std.Usize) (j x : Std.Usize) :
    vals (o.set j x) = (vals o).set j.val x.val := by
  simp [vals, List.map_set]

private lemma pa_take_set (l : List ℕ) (k x : ℕ) (hk : k < l.length) :
    (l.set k x).take (k + 1) = l.take k ++ [x] := by
  simp [List.take_add_one, hk, List.take_set, List.set_eq_of_length_le]

private lemma pa_take_succ (l : List ℕ) (j : ℕ) (hj : j < l.length) :
    l.take (j + 1) = l.take j ++ [l[j]] := by
  rw [List.take_add_one, List.getElem?_eq_getElem hj]
  rfl

private lemma pa_add_one_spec {α : Type} (s : Slice α) (i : Std.Usize) (hi : i.val < s.length) :
    (i + 1#usize) ⦃ j => j.val = i.val + 1 ⦄ := by
  have hmax : i.val + (1#usize : Std.Usize).val ≤ Usize.max := by
    have : s.length ≤ Usize.max := Slice.length_ineq s
    simp; omega
  apply WP.spec_mono (Usize.add_spec hmax)
  intro j hj
  simpa using hj

private lemma pa_len_ne {s t : Slice Std.Usize} (h : s.length ≠ t.length) :
    (Slice.len s != Slice.len t) = true := by
  simp only [bne_iff_ne, ne_eq]
  exact fun e => h (by simpa using congrArg (·.val) e)

private lemma pa_len_eq {s t : Slice Std.Usize} (h : s.length = t.length) :
    (Slice.len s != Slice.len t) = false := by
  have e : Slice.len s = Slice.len t := UScalar.eq_of_val_eq (by simpa using h)
  simp [e]

private lemma pa_foldl_div (shape : List ℕ) (idx : ℕ) :
    shape.foldl (· / ·) idx = idx / shape.prod := by
  induction shape generalizing idx with
  | nil => simp
  | cons d ds ih => simp [ih, Nat.div_div_eq_div_mul]

/-- `radix_fits` accepts exactly positive extents with `v` below their product. -/
private lemma pa_radix_fits_spec (v : Std.Usize) (S : Slice Std.Usize) :
    radix_fits v S ⦃ b => b = true ↔ ((∀ d ∈ vals S, 0 < d) ∧ v.val < (vals S).prod) ⦄ := by
  unfold radix_fits radix_fits_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize => S.length - st.2.val)
    (inv := fun st : Std.Usize × Std.Usize =>
      st.2.val ≤ S.length ∧ (∀ d ∈ (vals S).take st.2.val, 0 < d) ∧
      st.1.val = v.val / ((vals S).take st.2.val).prod)
  · rintro ⟨r, k⟩ ⟨hk, hpos, hr⟩
    dsimp only at hk hpos hr ⊢
    unfold radix_fits_loop.body
    by_cases hlt : k < Slice.len S
    · have hlt' : k.val < S.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec S k hlt')
      rintro e rfl
      have hget := pa_vals_get S k.val hlt'
      by_cases h0 : S.val[k.val] = 0#usize
      · simp only [h0, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_and]
        intro hall
        have hmem : (vals S)[k.val]! ∈ vals S := by
          rw [getElem!_pos (vals S) k.val (by simpa using hlt')]
          exact List.getElem_mem _
        have := hall _ hmem
        rw [hget, h0] at this
        simp at this
      · have he : (S.val[k.val]).val ≠ 0 := fun e => h0 (UScalar.eq_of_val_eq (by simpa using e))
        simp only [h0, ↓reduceIte]
        apply WP.spec_bind (Usize.div_spec r he)
        intro r1 hr1
        apply WP.spec_bind (pa_add_one_spec S k hlt')
        intro k1 hk1
        simp only [WP.spec_ok]
        have htake := pa_take_succ (vals S) k.val (by simpa using hlt')
        rw [← getElem!_pos (vals S) k.val (by simpa using hlt'), hget] at htake
        refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
        · rw [hk1, htake]
          intro d hd
          rcases List.mem_append.1 hd with hd | hd
          · exact hpos d hd
          · rw [List.mem_singleton.1 hd]; omega
        · rw [hk1, htake, hr1, hr, List.prod_append, List.prod_singleton,
            Nat.div_div_eq_div_mul]
    · have hge : S.length ≤ k.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [List.take_of_length_le (by rw [pa_vals_length]; omega)] at hpos hr
      have hprod : 0 < (vals S).prod := List.prod_pos hpos
      have hrv : (r = 0#usize) ↔ r.val = 0 :=
        ⟨fun h => by rw [h]; rfl, fun h => UScalar.eq_of_val_eq (by simpa using h)⟩
      simp only [decide_eq_true_eq, hrv, hr, Nat.div_eq_zero_iff_lt hprod]
      exact ⟨fun h => ⟨hpos, h⟩, fun h => h.2⟩
  · simp

/-- `write_digits` writes `colMajorDecode` when every extent is nonzero. -/
private lemma pa_write_digits_spec (S out : Slice Std.Usize) (m : Std.Usize)
    (hlen : out.length = S.length) (hnz : ∀ i < S.length, (vals S)[i]! ≠ 0) :
    write_digits m S out ⦃ o => vals o = colMajorDecode (vals S) m.val ⦄ := by
  unfold write_digits write_digits_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.Usize × Std.Usize × Std.Usize => S.length - st.2.2.val)
    (inv := fun st : Slice Std.Usize × Std.Usize × Std.Usize =>
      st.1.length = out.length ∧ st.2.2.val ≤ S.length ∧
      (vals st.1).take st.2.2.val ++ colMajorDecode ((vals S).drop st.2.2.val) st.2.1.val =
        colMajorDecode (vals S) m.val)
  · rintro ⟨o, r, k⟩ ⟨hol, hk, hinv⟩
    dsimp only at hol hk hinv ⊢
    unfold write_digits_loop.body
    by_cases hlt : k < Slice.len S
    · have hlt' : k.val < S.length := by simpa using hlt
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec S k hlt')
      rintro e rfl
      have he : (S.val[k.val]).val ≠ 0 := by rw [← pa_vals_get]; exact hnz _ hlt'
      apply WP.spec_bind (Usize.rem_spec r he)
      intro i1 hi1
      apply WP.spec_bind (Slice.update_spec o k i1 (by omega))
      rintro s rfl
      apply WP.spec_bind (Usize.div_spec r he)
      intro r1 hr1
      apply WP.spec_bind (pa_add_one_spec S k hlt')
      intro k1 hk1
      simp only [WP.spec_ok]
      refine ⟨⟨by simp [hol], by omega, ?_⟩, by omega⟩
      rw [hk1, pa_vals_set, hi1, pa_take_set _ _ _ (by rw [pa_vals_length]; omega), hr1,
        List.append_assoc, List.singleton_append, ← hinv, pa_vals_drop S k.val hlt']
      rfl
    · have hge : S.length ≤ k.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok]
      rw [List.take_of_length_le (by rw [pa_vals_length]; omega),
        List.drop_of_length_le (by rw [pa_vals_length]; omega)] at hinv
      simpa [colMajorDecode] using hinv
  · simp

/-! ## `sign_word` -/

theorem sign_word_spec (s : Std.I8) : ∃ w, sign_word s = ok w ∧ w.val = (s.val % 256).toNat := by
  refine ⟨UScalar.cast .U64 (IScalar.hcast .U8 s), by simp [sign_word, lift], ?_⟩
  simp only [UScalar.cast_val_eq, IScalar.hcast_val_eq]
  simp
  omega

theorem sign_word_injective (s₁ s₂ : Std.I8) (h : sign_word s₁ = sign_word s₂) : s₁ = s₂ := by
  obtain ⟨w₁, h₁, hv₁⟩ := sign_word_spec s₁
  obtain ⟨w₂, h₂, hv₂⟩ := sign_word_spec s₂
  rw [h₁, h₂, Result.ok.injEq] at h
  subst h
  apply IScalar.eq_of_val_eq
  have b₁ := s₁.hBounds
  have b₂ := s₂.hBounds
  simp at b₁ b₂
  omega

/-! ## Coordinate decoding -/

/-- With positive extents, the residual of the radix division is zero exactly below the
product: the `rem == 0` check of `decode_local_logical` is the bound `idx < shape.prod`. -/
theorem radix_residual_zero_iff (shape : List ℕ) (idx : ℕ) (hpos : ∀ d ∈ shape, 0 < d) :
    shape.foldl (· / ·) idx = 0 ↔ idx < shape.prod := by
  rw [pa_foldl_div, Nat.div_eq_zero_iff_lt (List.prod_pos hpos)]

theorem decode_local_logical_refines_colMajorDecode (idx len : Std.Usize)
    (shape out : Slice Std.Usize) :
    ∃ r out', decode_local_logical idx len shape out = ok (r, out') ∧
      (DecodeAccepts idx.val len.val (vals shape) out.length →
        r = .Ok () ∧ vals out' = colMajorDecode (vals shape) idx.val) ∧
      (¬ DecodeAccepts idx.val len.val (vals shape) out.length →
        r = .Err .StructuralInconsistency ∧ out' = out) := by
  have key : decode_local_logical idx len shape out ⦃ p =>
      (DecodeAccepts idx.val len.val (vals shape) out.length →
        p.1 = .Ok () ∧ vals p.2 = colMajorDecode (vals shape) idx.val) ∧
      (¬ DecodeAccepts idx.val len.val (vals shape) out.length →
        p.1 = .Err .StructuralInconsistency ∧ p.2 = out) ⦄ := by
    unfold decode_local_logical
    by_cases hl : shape.length = out.length
    · simp only [pa_len_eq hl, Bool.false_eq_true, ↓reduceIte]
      by_cases hi : idx.val < len.val
      · have hi' : ¬ (idx ≥ len) := by scalar_tac
        simp only [hi', ↓reduceIte]
        apply WP.spec_bind (pa_radix_fits_spec idx shape)
        intro b hb
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          have hna : ¬ DecodeAccepts idx.val len.val (vals shape) out.length :=
            fun ⟨_, _, hp, hlt⟩ => absurd (hb.2 ⟨hp, hlt⟩) (by simp)
          exact ⟨fun h => absurd h hna, fun _ => by simp⟩
        · simp only [↓reduceIte]
          obtain ⟨hp, hlt⟩ := hb.1 rfl
          have hacc : DecodeAccepts idx.val len.val (vals shape) out.length :=
            ⟨by simpa using hl, hi, hp, hlt⟩
          have hnz : ∀ i < shape.length, (vals shape)[i]! ≠ 0 := by
            intro i hi2
            have := hp _ (List.getElem_mem (l := vals shape) (n := i) (by simpa using hi2))
            rw [← getElem!_pos (vals shape) i (by simpa using hi2)] at this
            omega
          apply WP.spec_bind (pa_write_digits_spec shape out idx hl.symm hnz)
          intro o ho
          simp only [WP.spec_ok]
          exact ⟨fun _ => ⟨trivial, ho⟩, fun h => absurd hacc h⟩
      · have hi' : idx ≥ len := by scalar_tac
        simp only [hi', ↓reduceIte, WP.spec_ok]
        have hna : ¬ DecodeAccepts idx.val len.val (vals shape) out.length :=
          fun ⟨_, h, _⟩ => hi h
        exact ⟨fun h => absurd h hna, fun _ => by simp⟩
    · simp only [pa_len_ne hl, ↓reduceIte, WP.spec_ok]
      have hna : ¬ DecodeAccepts idx.val len.val (vals shape) out.length :=
        fun ⟨h, _⟩ => hl (by simpa using h)
      exact ⟨fun h => absurd h hna, fun _ => by simp⟩
  obtain ⟨⟨r, o⟩, h, hp⟩ := pa_wp_spec_to_exists key
  exact ⟨r, o, h, hp⟩

/-- The decoded coordinate is in bounds and encodes back to the index. -/
theorem decode_local_logical_roundtrip (idx len : Std.Usize) (shape out out' : Slice Std.Usize)
    (h : decode_local_logical idx len shape out = ok (.Ok (), out')) :
    List.Forall₂ (· < ·) (vals out') (vals shape) ∧
      colMajorOffset (vals shape) (vals out') = idx.val ∧ idx.val < len.val := by
  obtain ⟨r, o, h', hacc, hrej⟩ := decode_local_logical_refines_colMajorDecode idx len shape out
  rw [h, Result.ok.injEq, Prod.mk.injEq] at h'
  obtain ⟨rfl, rfl⟩ := h'
  by_cases ha : DecodeAccepts idx.val len.val (vals shape) out.length
  · obtain ⟨-, hv⟩ := hacc ha
    obtain ⟨-, hlt, -, hprod⟩ := ha
    rw [hv]
    exact ⟨colMajorDecode_inBounds _ _ hprod, colMajorOffset_decode _ _ hprod, hlt⟩
  · exact absurd (hrej ha).1 (by simp)

theorem decode_global_coordinate_refines_colMajorDecode (gi : Std.U64) (len : Std.Usize)
    (shape out : Slice Std.Usize) :
    ∃ r out', decode_global_coordinate gi len shape out = ok (r, out') ∧
      (gi.val ≤ Usize.max ∧ DecodeAccepts gi.val len.val (vals shape) out.length →
        r = .Ok () ∧ vals out' = colMajorDecode (vals shape) gi.val) ∧
      (¬ (gi.val ≤ Usize.max ∧ DecodeAccepts gi.val len.val (vals shape) out.length) →
        r = .Err .StructuralInconsistency ∧ out' = out) := by
  have hmax : (UScalar.cast .U64 core.num.Usize.MAX).val = Usize.max := by
    rw [UScalar.cast_val_eq]
    apply Nat.mod_eq_of_lt
    rcases Usize.bounds_eq with h | h <;> simp [h, U32.max_eq, U64.max_eq]
  by_cases hg : gi.val ≤ Usize.max
  · have hgt : ¬ (gi > UScalar.cast .U64 core.num.Usize.MAX) := by
      scalar_tac
    obtain ⟨r, o, h, hacc, hrej⟩ := decode_local_logical_refines_colMajorDecode
      (UScalar.cast .Usize gi) len shape out
    have hc : (UScalar.cast .Usize gi).val = gi.val := by
      rw [UScalar.cast_val_eq]
      apply Nat.mod_eq_of_lt
      scalar_tac
    refine ⟨r, o, ?_, ?_, ?_⟩
    · simp only [decode_global_coordinate, lift, bind_ok, hgt, ↓reduceIte]
      exact h
    · rintro ⟨-, ha⟩
      rw [← hc]
      exact hacc (by rwa [hc])
    · intro hna
      exact hrej (fun ha => hna ⟨hg, by rwa [hc] at ha⟩)
  · have hgt : gi > UScalar.cast .U64 core.num.Usize.MAX := by
      scalar_tac
    refine ⟨.Err .StructuralInconsistency, out, ?_, fun h => absurd h.1 hg, fun _ => by simp⟩
    simp only [decode_global_coordinate, lift, bind_ok, hgt, ↓reduceIte]

/-! ## `local_source_offset` -/

private lemma pb_wp_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma pb_vals_length (s : Slice Std.Usize) : (vals s).length = s.length := by
  simp [vals]

private lemma pb_get (s : Slice Std.Usize) (i : ℕ) (hi : i < s.length) :
    (vals s)[i]! = (s.val[i]'hi).val := by
  have : i < (vals s).length := by rw [pb_vals_length]; exact hi
  rw [getElem!_pos (vals s) i this]
  simp [vals]

private lemma pb_usize_le_max (x : Std.Usize) : x.val ≤ Usize.max := by
  have h : x.val < 2 ^ System.Platform.numBits := x.hBounds
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  omega

private lemma pb_lift_spec {α : Type} (x : α) : lift x ⦃ y => y = x ⦄ := by
  simp [lift, WP.spec_ok]

/-- One axis of `inside_box_with_axes`' check. -/
private def pb_BoxStep (g lo hi perm : Slice Std.Usize) (i : ℕ) : Prop :=
  (vals lo)[i]! ≤ (vals g)[i]! ∧ (vals g)[i]! < (vals hi)[i]! ∧ (vals perm)[i]! < g.length

private lemma pb_box_loop_spec (g lo hi perm : Slice Std.Usize) (hlo : lo.length = g.length)
    (hhi : hi.length = g.length) (hpe : perm.length = g.length) :
    inside_box_with_axes_loop g lo hi perm (Slice.len g) 0#usize
      ⦃ b => (b = true ↔ ∀ i < g.length, pb_BoxStep g lo hi perm i) ⦄ := by
  unfold inside_box_with_axes_loop
  apply loop.spec_decr_nat (measure := fun i : Std.Usize => g.length - i.val)
    (inv := fun i : Std.Usize => i.val ≤ g.length ∧ ∀ j < i.val, pb_BoxStep g lo hi perm j)
  · rintro i ⟨hle, hprev⟩
    unfold inside_box_with_axes_loop.body
    by_cases hlt : i < Slice.len g
    · have hlt' : i.val < g.length := by simpa using hlt
      have hll : i.val < lo.val.length := by rw [← Slice.length, hlo]; exact hlt'
      have hhl : i.val < hi.val.length := by rw [← Slice.length, hhi]; exact hlt'
      have hpl : i.val < perm.val.length := by rw [← Slice.length, hpe]; exact hlt'
      have hg := pb_get g i.val hlt'
      have hl := pb_get lo i.val hll
      have hh := pb_get hi i.val hhl
      have hp := pb_get perm i.val hpl
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec g i hlt')
      rintro x rfl
      apply WP.spec_bind (Slice.index_usize_spec lo i hll)
      rintro y rfl
      by_cases h1 : g.val[i.val] < lo.val[i.val]
      · simp only [h1, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_forall]
        refine ⟨i.val, hlt', fun h => ?_⟩
        have := h.1
        rw [hl, hg] at this
        have h1' : (g.val[i.val]).val < (lo.val[i.val]).val := h1
        omega
      · simp only [h1, ↓reduceIte]
        apply WP.spec_bind (Slice.index_usize_spec hi i hhl)
        rintro z rfl
        by_cases h2 : g.val[i.val] ≥ hi.val[i.val]
        · simp only [h2, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_forall]
          refine ⟨i.val, hlt', fun h => ?_⟩
          have := h.2.1
          rw [hh, hg] at this
          have h2' : (hi.val[i.val]).val ≤ (g.val[i.val]).val := h2
          omega
        · simp only [h2, ↓reduceIte]
          apply WP.spec_bind (Slice.index_usize_spec perm i hpl)
          rintro w rfl
          by_cases h3 : perm.val[i.val] ≥ Slice.len g
          · simp only [h3, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff, not_forall]
            refine ⟨i.val, hlt', fun h => ?_⟩
            have := h.2.2
            rw [hp] at this
            have h3' : g.length ≤ (perm.val[i.val]).val := by simpa using h3
            omega
          · simp only [h3, ↓reduceIte]
            have hmax : i.val + (1#usize : Std.Usize).val ≤ Usize.max := by
              have h1 : g.val.length ≤ Usize.max := Slice.length_ineq g
              have h2 : i.val < g.val.length := hlt'
              have h3 : (1#usize : Std.Usize).val = 1 := by simp
              omega
            apply WP.spec_bind (Usize.add_spec hmax)
            intro j hj
            have hj' : j.val = i.val + 1 := by simpa using hj
            have hok : pb_BoxStep g lo hi perm i.val := by
              have h1' : ¬ (g.val[i.val]).val < (lo.val[i.val]).val := h1
              have h2' : ¬ (hi.val[i.val]).val ≤ (g.val[i.val]).val := h2
              have h3' : ¬ g.length ≤ (perm.val[i.val]).val := by simpa using h3
              unfold pb_BoxStep
              rw [hg, hl, hh, hp]
              omega
            simp only [WP.spec_ok]
            refine ⟨⟨by omega, fun b hb => ?_⟩, by omega⟩
            rcases Nat.lt_or_ge b i.val with h | h
            · exact hprev b h
            · exact (show b = i.val by omega) ▸ hok
    · have hge : g.length ≤ i.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok, true_iff]
      intro b hb
      exact hprev b (by omega)
  · exact ⟨by simp, by simp⟩

private lemma pb_memCoords_length (gl lol pl : List ℕ) :
    (memCoords gl lol pl).length = pl.length := by
  simp [memCoords]

private lemma pb_memCoords_get (gl lol pl : List ℕ) (b : ℕ) (hb : b < pl.length) :
    (memCoords gl lol pl)[b]! = gl[pl[b]!]! - lol[pl[b]!]! := by
  rw [getElem!_pos (memCoords gl lol pl) b (by rw [pb_memCoords_length]; exact hb),
    getElem!_pos pl b hb]
  simp [memCoords]

private lemma pb_take_succ (l : List ℕ) (b : ℕ) (hb : b < l.length) :
    l.take (b + 1) = l.take b ++ [l[b]!] := by
  rw [List.take_add_one, List.getElem?_eq_getElem hb, getElem!_pos l b hb]
  rfl

private lemma pb_cmo_append (s c : List ℕ) (d i : ℕ) (h : s.length = c.length) :
    colMajorOffset (s ++ [d]) (c ++ [i]) = colMajorOffset s c + i * s.prod := by
  induction s generalizing c with
  | nil =>
    cases c with
    | nil => simp [colMajorOffset]
    | cons _ _ => simp at h
  | cons d' s ih =>
    cases c with
    | nil => simp at h
    | cons i' c =>
      simp only [List.cons_append, colMajorOffset, List.prod_cons]
      rw [ih c (by simpa using h)]
      ring

private lemma pb_forall2_iff (C S : List ℕ) (h : C.length = S.length) :
    List.Forall₂ (· < ·) C S ↔ ∀ b < C.length, C[b]! < S[b]! := by
  rw [List.forall₂_iff_get]
  constructor
  · rintro ⟨_, hf⟩ b hb
    rw [getElem!_pos C b hb, getElem!_pos S b (h ▸ hb)]
    exact hf b hb (h ▸ hb)
  · intro hf
    refine ⟨h, fun b h1 h2 => ?_⟩
    have := hf b h1
    rwa [getElem!_pos C b h1, getElem!_pos S b h2] at this

private lemma pb_prod_pos {C S : List ℕ} (hF : List.Forall₂ (· < ·) C S) : 0 < S.prod := by
  induction hF with
  | nil => simp
  | cons hab _ ih =>
    rw [List.prod_cons]
    exact Nat.mul_pos (by omega) ih

private lemma pb_overflow_bound (C S : List ℕ) (hF : List.Forall₂ (· < ·) C S) (k : ℕ) :
    colMajorOffset (S.take k) (C.take k) < S.prod ∧ (S.take k).prod ≤ S.prod := by
  have hle : (S.take k).prod ≤ S.prod := by
    rw [← List.prod_take_mul_prod_drop S k]
    exact Nat.le_mul_of_pos_right _ (pb_prod_pos (List.forall₂_drop k hF))
  exact ⟨lt_of_lt_of_le (colMajorOffset_lt_prod _ _ (List.forall₂_take k hF)) hle, hle⟩

private def pb_MoPost (g lo perm shapeMem : Slice Std.Usize) :
    core.result.Result Std.Usize SpatialRemapKernelError → Prop
  | .Ok off => List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) ∧
      off.val = colMajorOffset (vals shapeMem) (memCoords (vals g) (vals lo) (vals perm))
  | .Err .StructuralInconsistency =>
      ¬ List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem)
  | .Err .SizeOverflow =>
      List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) →
        Usize.max < (vals shapeMem).prod
  | .Err _ => False

private def pb_MoInv (g lo perm shapeMem : Slice Std.Usize)
    (st : Std.Usize × Std.Usize × Std.Usize) : Prop :=
  st.2.2.val ≤ perm.length ∧
    (∀ b < st.2.2.val, (memCoords (vals g) (vals lo) (vals perm))[b]! < (vals shapeMem)[b]!) ∧
    st.1.val = colMajorOffset ((vals shapeMem).take st.2.2.val)
      ((memCoords (vals g) (vals lo) (vals perm)).take st.2.2.val) ∧
    (st.2.2.val < perm.length → st.2.1.val = ((vals shapeMem).take st.2.2.val).prod)

private lemma pb_mo_loop_spec (g lo hi perm shapeMem : Slice Std.Usize)
    (hbox : BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem)) :
    memory_offset_loop g lo perm shapeMem 0#usize 1#usize 0#usize
      ⦃ pb_MoPost g lo perm shapeMem ⦄ := by
  obtain ⟨hlo, -, hpe, hsm, hall⟩ := hbox
  simp only [pb_vals_length] at hlo hpe hsm hall
  have hCl : (memCoords (vals g) (vals lo) (vals perm)).length = perm.length := by
    rw [pb_memCoords_length, pb_vals_length]
  have hSl : (vals shapeMem).length = perm.length := by rw [pb_vals_length]; omega
  unfold memory_offset_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize × Std.Usize => perm.length - st.2.2.val)
    (inv := pb_MoInv g lo perm shapeMem)
  · rintro ⟨o, s, j⟩ ⟨hle, hprev, ho, hs⟩
    dsimp only at hle hprev ho hs ⊢
    unfold memory_offset_loop.body
    by_cases hlt : j < Slice.len perm
    · have hlt' : j.val < perm.length := by simpa using hlt
      have hs' := hs hlt'
      simp only [hlt, ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec perm j hlt')
      rintro ax rfl
      have hp := pb_get perm j.val hlt'
      have hax : (perm.val[j.val]).val < g.length := by
        have := (hall j.val (by omega)).2.2
        rwa [hp] at this
      have haxl : (perm.val[j.val]).val < lo.val.length := by
        rw [← Slice.length, hlo]; exact hax
      apply WP.spec_bind (Slice.index_usize_spec g _ hax)
      rintro x rfl
      apply WP.spec_bind (Slice.index_usize_spec lo _ haxl)
      rintro y rfl
      have hlog : (lo.val[(perm.val[j.val]).val]).val ≤ (g.val[(perm.val[j.val]).val]).val := by
        have := (hall _ hax).1
        rwa [pb_get lo _ haxl, pb_get g _ hax] at this
      apply WP.spec_bind (Usize.sub_spec hlog)
      rintro c ⟨hcv, -⟩
      have hC : (memCoords (vals g) (vals lo) (vals perm))[j.val]! = c.val := by
        rw [pb_memCoords_get _ _ _ _ (by rw [pb_vals_length]; exact hlt'), hp,
          pb_get g _ hax, pb_get lo _ haxl, hcv]
      have hjs : j.val < shapeMem.val.length := by rw [← Slice.length]; omega
      apply WP.spec_bind (Slice.index_usize_spec shapeMem j hjs)
      rintro e rfl
      have hS := pb_get shapeMem j.val hjs
      by_cases hge : c ≥ shapeMem.val[j.val]
      · simp only [hge, ↓reduceIte, WP.spec_ok, pb_MoPost]
        intro hF
        have := (pb_forall2_iff _ _ (by omega)).1 hF j.val (by omega)
        rw [hC, hS] at this
        have hge' : (shapeMem.val[j.val]).val ≤ c.val := hge
        omega
      · have hin : c.val < (shapeMem.val[j.val]).val := by
          have := hge; simp only [ge_iff_le, not_le] at this; exact this
        simp only [hge, ↓reduceIte]
        have hts := pb_take_succ (vals shapeMem) j.val (by omega)
        have htc := pb_take_succ (memCoords (vals g) (vals lo) (vals perm)) j.val (by omega)
        have hprodS : ((vals shapeMem).take (j.val + 1)).prod =
            s.val * (shapeMem.val[j.val]).val := by
          rw [hts, List.prod_append, List.prod_singleton, hS, hs']
        have hoffS : colMajorOffset ((vals shapeMem).take (j.val + 1))
            ((memCoords (vals g) (vals lo) (vals perm)).take (j.val + 1)) =
            o.val + c.val * s.val := by
          rw [hts, htc, pb_cmo_append _ _ _ _ (by simp [hCl, hSl]), ho, hC, hs']
        have hbd (hF : List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm))
            (vals shapeMem)) :
            o.val + c.val * s.val < (vals shapeMem).prod ∧
              s.val * (shapeMem.val[j.val]).val ≤ (vals shapeMem).prod := by
          have := pb_overflow_bound _ _ hF (j.val + 1)
          rw [hoffS, hprodS] at this
          exact this
        have hmax1 : j.val + (1#usize : Std.Usize).val ≤ Usize.max := by
          have h1 : perm.val.length ≤ Usize.max := Slice.length_ineq perm
          have h2 : j.val < perm.val.length := hlt'
          have h3 : (1#usize : Std.Usize).val = 1 := by simp
          omega
        apply WP.spec_bind (pb_lift_spec _)
        rintro m rfl
        have hc1 := Usize.checked_mul_bv_spec c s
        cases hm : Usize.checked_mul c s with
        | none =>
          rw [hm] at hc1
          simp only [WP.spec_ok, pb_MoPost]
          intro hF
          have := hbd hF
          have : c.val * s.val ≤ o.val + c.val * s.val := Nat.le_add_left _ _
          omega
        | some v =>
          rw [hm] at hc1
          obtain ⟨_, hv, _⟩ := hc1
          simp only
          apply WP.spec_bind (pb_lift_spec _)
          rintro m2 rfl
          have hc2 := Usize.checked_add_bv_spec o v
          cases hm2 : Usize.checked_add o v with
          | none =>
            rw [hm2, hv] at hc2
            simp only [WP.spec_ok, pb_MoPost]
            intro hF
            have := hbd hF
            omega
          | some w =>
            rw [hm2] at hc2
            obtain ⟨_, hw, _⟩ := hc2
            simp only
            apply WP.spec_bind (Usize.add_spec hmax1)
            intro j1 hj1
            have hj1' : j1.val = j.val + 1 := by simpa using hj1
            have hoffW : w.val = colMajorOffset ((vals shapeMem).take j1.val)
                ((memCoords (vals g) (vals lo) (vals perm)).take j1.val) := by
              rw [hj1', hoffS, hw, hv]
            have hprevW : ∀ b < j1.val,
                (memCoords (vals g) (vals lo) (vals perm))[b]! < (vals shapeMem)[b]! := by
              intro b hb
              rcases Nat.lt_or_ge b j.val with h | h
              · exact hprev b h
              · rw [show b = j.val by omega, hC, hS]; exact hin
            by_cases hlt2 : j1 < Slice.len perm
            · have hlt2' : j.val + 1 < perm.length := by
                have : j1.val < perm.length := by simpa using hlt2
                omega
              simp only [hlt2, ↓reduceIte]
              apply WP.spec_bind (pb_lift_spec _)
              rintro m3 rfl
              have hc3 := Usize.checked_mul_bv_spec s shapeMem.val[j.val]
              cases hm3 : Usize.checked_mul s shapeMem.val[j.val] with
              | none =>
                rw [hm3] at hc3
                simp only [WP.spec_ok, pb_MoPost]
                intro hF
                have := hbd hF
                omega
              | some z =>
                rw [hm3] at hc3
                obtain ⟨_, hz, _⟩ := hc3
                simp only [WP.spec_ok, pb_MoInv]
                refine ⟨⟨by omega, hprevW, hoffW, fun _ => ?_⟩, by omega⟩
                rw [hj1', hprodS, hz]
            · have hge2 : ¬ j.val + 1 < perm.length := by
                have : perm.length ≤ j1.val := by simpa using hlt2
                omega
              simp only [hlt2, ↓reduceIte, WP.spec_ok, pb_MoInv]
              exact ⟨⟨by omega, hprevW, hoffW, fun h => by omega⟩, by omega⟩
    · have hge : perm.length ≤ j.val := by simpa using hlt
      simp only [hlt, ↓reduceIte, WP.spec_ok, pb_MoPost]
      have hj : j.val = perm.length := by omega
      refine ⟨(pb_forall2_iff _ _ (by omega)).2 fun b hb => hprev b (by omega), ?_⟩
      rw [ho, List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
  · refine ⟨by simp, by simp, by simp [colMajorOffset], fun _ => by simp⟩


private lemma pb_box_iff (g lo hi perm shapeMem : Slice Std.Usize) (hlo : lo.length = g.length)
    (hhi : hi.length = g.length) (hpe : perm.length = g.length)
    (hsm : shapeMem.length = g.length) :
    BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ↔
      ∀ i < g.length, pb_BoxStep g lo hi perm i := by
  unfold BoxAccepts pb_BoxStep
  simp only [pb_vals_length, hlo, hhi, hpe, hsm, true_and]

private lemma pb_len_ne (a b : Slice Std.Usize) (h : a.length ≠ b.length) :
    (Slice.len a != Slice.len b) = true := by
  simp only [bne_iff_ne, ne_eq]
  intro he
  exact h (by simpa using congrArg UScalar.val he)

private lemma pb_len_eq (a b : Slice Std.Usize) (h : a.length = b.length) :
    (Slice.len a != Slice.len b) = false := by
  have heq : Slice.len a = Slice.len b := UScalar.eq_of_val_eq (by simp [h])
  simp [heq]

private def pb_Post (g lo hi perm shapeMem : Slice Std.Usize)
    (r : core.result.Result Std.Usize SpatialRemapKernelError) : Prop :=
  (BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ∧
      pb_MoPost g lo perm shapeMem r) ∨
    (¬ BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ∧
      r = .Err .StructuralInconsistency)

private lemma pb_main (g lo hi perm shapeMem : Slice Std.Usize) :
    ∃ r, local_source_offset g lo hi perm shapeMem = ok r ∧ pb_Post g lo hi perm shapeMem r := by
  unfold local_source_offset
  by_cases h1 : lo.length = g.length
  swap
  · refine ⟨_, by simp only [pb_len_ne lo g h1, ↓reduceIte], Or.inr ⟨fun hb => h1 ?_, rfl⟩⟩
    simpa [pb_vals_length] using hb.1
  simp only [pb_len_eq lo g h1, Bool.false_eq_true, ↓reduceIte]
  by_cases h2 : hi.length = g.length
  swap
  · refine ⟨_, by simp only [pb_len_ne hi g h2, ↓reduceIte], Or.inr ⟨fun hb => h2 ?_, rfl⟩⟩
    simpa [pb_vals_length] using hb.2.1
  simp only [pb_len_eq hi g h2, Bool.false_eq_true, ↓reduceIte]
  by_cases h3 : perm.length = g.length
  swap
  · refine ⟨_, by simp only [pb_len_ne perm g h3, ↓reduceIte], Or.inr ⟨fun hb => h3 ?_, rfl⟩⟩
    simpa [pb_vals_length] using hb.2.2.1
  simp only [pb_len_eq perm g h3, Bool.false_eq_true, ↓reduceIte]
  by_cases h4 : shapeMem.length = g.length
  swap
  · refine ⟨_, by simp only [pb_len_ne shapeMem g h4, ↓reduceIte], Or.inr ⟨fun hb => h4 ?_, rfl⟩⟩
    simpa [pb_vals_length] using hb.2.2.2.1
  simp only [pb_len_eq shapeMem g h4, Bool.false_eq_true, ↓reduceIte]
  obtain ⟨b, hb, hbiff⟩ := pb_wp_exists (pb_box_loop_spec g lo hi perm h1 h2 h3)
  have hbox := pb_box_iff g lo hi perm shapeMem h1 h2 h3 h4
  unfold inside_box_with_axes
  simp only [hb, bind_ok]
  cases b
  · refine ⟨_, by simp only [Bool.false_eq_true, ↓reduceIte], Or.inr ⟨fun h => ?_, rfl⟩⟩
    exact Bool.false_ne_true (hbiff.2 (hbox.1 h))
  · obtain ⟨r, hr, hp⟩ :=
      pb_wp_exists (pb_mo_loop_spec g lo hi perm shapeMem (hbox.2 (hbiff.1 rfl)))
    exact ⟨r, by simp only [↓reduceIte, memory_offset, hr], Or.inl ⟨hbox.2 (hbiff.1 rfl), hp⟩⟩

private lemma pb_ofFn_get {N : ℕ} (f : Fin N → ℕ) (i : ℕ) (hi : i < N) :
    (List.ofFn f)[i]! = f ⟨i, hi⟩ := by
  rw [getElem!_pos (List.ofFn f) i (by simpa using hi), List.getElem_ofFn]

private lemma pb_cmo_ofFn (n : ℕ) (d v : Fin n → ℕ) :
    colMajorOffset (List.ofFn d) (List.ofFn v) = PencilSpec.Algorithm.Transpose.finColOff n d v := by
  induction n with
  | zero => simp [colMajorOffset, PencilSpec.Algorithm.Transpose.finColOff]
  | succ n ih =>
    rw [List.ofFn_succ, List.ofFn_succ, colMajorOffset, ih,
      PencilSpec.Algorithm.Transpose.finColOff]

theorem local_source_offset_total (g lo hi perm shapeMem : Slice Std.Usize) :
    ∃ r, local_source_offset g lo hi perm shapeMem = ok r := by
  obtain ⟨r, hr, -⟩ := pb_main g lo hi perm shapeMem
  exact ⟨r, hr⟩

theorem local_source_offset_structural (g lo hi perm shapeMem : Slice Std.Usize)
    (h : ¬ BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem)) :
    local_source_offset g lo hi perm shapeMem = ok (.Err .StructuralInconsistency) := by
  obtain ⟨r, hr, hp⟩ := pb_main g lo hi perm shapeMem
  rw [hr]
  rcases hp with ⟨hb, -⟩ | ⟨-, rfl⟩
  · exact absurd hb h
  · rfl

theorem local_source_offset_sound (g lo hi perm shapeMem : Slice Std.Usize) (v : Std.Usize)
    (h : local_source_offset g lo hi perm shapeMem = ok (.Ok v)) :
    BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) ∧
      List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) ∧
      v.val = colMajorOffset (vals shapeMem) (memCoords (vals g) (vals lo) (vals perm)) := by
  obtain ⟨r, hr, hp⟩ := pb_main g lo hi perm shapeMem
  rw [hr] at h
  obtain rfl := Result.ok_injective h
  rcases hp with ⟨hb, hF, hv⟩ | ⟨-, h'⟩
  · exact ⟨hb, hF, hv⟩
  · cases h'

theorem local_source_offset_complete (g lo hi perm shapeMem : Slice Std.Usize)
    (hbox : BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem))
    (hb : List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem))
    (hprod : (vals shapeMem).prod ≤ Usize.max) :
    ∃ v, local_source_offset g lo hi perm shapeMem = ok (.Ok v) ∧
      v.val = colMajorOffset (vals shapeMem) (memCoords (vals g) (vals lo) (vals perm)) := by
  obtain ⟨r, hr, hp⟩ := pb_main g lo hi perm shapeMem
  rcases hp with ⟨-, hm⟩ | ⟨hn, -⟩
  · rcases r with v | e
    · exact ⟨v, hr, hm.2⟩
    · cases e <;> simp only [pb_MoPost] at hm
      · exact absurd hb hm
      · have := hm hb
        omega
  · exact absurd hbox hn

theorem local_source_offset_err (g lo hi perm shapeMem : Slice Std.Usize)
    (e : SpatialRemapKernelError) (h : local_source_offset g lo hi perm shapeMem = ok (.Err e)) :
    e = .StructuralInconsistency ∨ e = .SizeOverflow := by
  obtain ⟨r, hr, hp⟩ := pb_main g lo hi perm shapeMem
  rw [hr] at h
  obtain rfl := Result.ok_injective h
  rcases hp with ⟨-, hm⟩ | ⟨-, h'⟩
  · cases e <;> simp only [pb_MoPost] at hm
    · exact Or.inl rfl
    · exact Or.inr rfl
  · cases h'
    exact Or.inl rfl

theorem local_source_offset_refines_layout {N : ℕ} (L : PencilSpec.Algorithm.Transpose.Layout N)
    (gc : Fin N → ℕ) (g lo hi perm shapeMem : Slice Std.Usize)
    (hg : vals g = List.ofFn gc) (hlo : vals lo = List.ofFn L.lo) (hhi : vals hi = List.ofFn L.hi)
    (hperm : vals perm = List.ofFn (fun p => (L.perm p).val))
    (hmem : vals shapeMem = List.ofFn L.memExt)
    (hbox : L.inBox gc) (hprod : L.localLen ≤ Usize.max) :
    ∃ v, local_source_offset g lo hi perm shapeMem = ok (.Ok v) ∧ v.val = L.off gc := by
  have hcoords : memCoords (vals g) (vals lo) (vals perm) = List.ofFn (L.memIdx gc) := by
    rw [hg, hlo, hperm]
    unfold memCoords
    rw [List.map_ofFn]
    congr 1
    funext p
    simp only [Function.comp_apply, pb_ofFn_get _ _ (L.perm p).isLt]
    rfl
  have hB : BoxAccepts (vals g) (vals lo) (vals hi) (vals perm) (vals shapeMem) := by
    rw [hg, hlo, hhi, hperm, hmem]
    unfold BoxAccepts
    simp only [List.length_ofFn, true_and]
    intro i hi
    rw [pb_ofFn_get _ _ hi, pb_ofFn_get _ _ hi, pb_ofFn_get _ _ hi, pb_ofFn_get _ _ hi]
    exact ⟨(hbox ⟨i, hi⟩).1, (hbox ⟨i, hi⟩).2, (L.perm ⟨i, hi⟩).isLt⟩
  have hF : List.Forall₂ (· < ·) (memCoords (vals g) (vals lo) (vals perm)) (vals shapeMem) := by
    rw [hcoords, hmem, pb_forall2_iff _ _ (by simp)]
    intro i hi
    rw [List.length_ofFn] at hi
    rw [pb_ofFn_get _ _ hi, pb_ofFn_get _ _ hi]
    have := hbox (L.perm ⟨i, hi⟩)
    unfold PencilSpec.Algorithm.Transpose.Layout.memIdx PencilSpec.Algorithm.Transpose.Layout.memExt
      PencilSpec.Algorithm.Transpose.Layout.ext
    omega
  have hP : (vals shapeMem).prod ≤ Usize.max := by
    rw [hmem, List.prod_ofFn]
    unfold PencilSpec.Algorithm.Transpose.Layout.memExt
    rw [Equiv.prod_comp L.perm L.ext]
    exact hprod
  obtain ⟨v, hv, hvv⟩ := local_source_offset_complete g lo hi perm shapeMem hB hF hP
  refine ⟨v, hv, ?_⟩
  rw [hvv, hcoords, hmem, pb_cmo_ofFn, PencilSpec.Algorithm.Transpose.finColOff_eq_finColMajor,
    PencilSpec.Algorithm.Transpose.Layout.off_eq_finColMajor_mem]

private lemma pc_usize_max_ge : (4294967295 : ℕ) ≤ Usize.max := by
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; norm_num
  | inr h => rw [h]; norm_num

private lemma pc_hcast_i32_usize (x : Std.I32) (hx : 0 ≤ x.val) :
    ((IScalar.hcast .Usize x : Std.Usize).val : ℤ) = x.val := by
  have h := IScalar.hcast_inBounds_spec (tgt_ty := .Usize) x
    ⟨hx, by have := x.hBounds; have := pc_usize_max_ge; simp only [UScalar.max_USize_eq] ; scalar_tac⟩
  simpa [lift, WP.spec_ok] using h

private lemma pc_hcast_i32_max :
    ((IScalar.hcast .Usize core.num.I32.MAX : Std.Usize).val : ℤ) = I32.max := by
  rw [pc_hcast_i32_usize _ (by simp [core.num.I32.MAX, I32.rMax])]
  simp [core.num.I32.MAX, I32.rMax, I32.max_eq]

private lemma pc_hcast_usize_i32 (x : Std.Usize) (hx : (x.val : ℤ) ≤ I32.max) :
    (UScalar.hcast .I32 x : Std.I32).val = x.val := by
  have h := UScalar.hcast_inBounds_spec (tgt_ty := .I32) x (by simpa using hx)
  simpa [lift, WP.spec_ok] using h

private lemma pc_prefixSum_succ (c : List ℤ) (p : ℕ) :
    prefixSum c (p + 1) = prefixSum c p + c[p]! := by
  unfold prefixSum
  rw [List.take_add_one]
  cases h : c[p]? <;> simp [h, List.getElem!_eq_getElem?_getD]

private lemma pc_ivals_get (s : Slice Std.I32) (i : ℕ) (h : i < s.val.length) :
    (ivals s)[i]! = (s.val[i]).val := by
  simp [ivals, h]

private lemma pc_ivals_length (s : Slice Std.I32) : (ivals s).length = s.length := by
  simp [ivals]

private lemma pc_set_append_drop (l1 l2 : List ℤ) (k : ℕ) (x : ℤ) (h1 : l1.length = k)
    (h2 : k < l2.length) : (l1 ++ l2.drop k).set k x = l1 ++ x :: l2.drop (k + 1) := by
  subst h1
  rw [List.set_append_right _ _ (le_refl _), Nat.sub_self, List.drop_eq_getElem_cons h2]
  rfl

private lemma pc_ivals_set (s : Slice Std.I32) (i : Std.Usize) (y : Std.I32) :
    ivals (s.set i y) = (ivals s).set i.val y.val := by
  simp [ivals, List.map_set]

private lemma pc_write_prefix_spec (counts disps : Slice Std.I32)
    (h : counts.length = disps.length) :
    write_prefix counts disps ⦃ res =>
      res.2.length = disps.length ∧
      (((∀ p < counts.length, PrefixPeerOk (ivals counts) p) ∧ ∃ total : Std.Usize,
          res.1 = .Ok total ∧ (total.val : ℤ) = (ivals counts).sum ∧
          ivals res.2 = (List.range counts.length).map (prefixSum (ivals counts))) ∨
        (∃ k < counts.length, ¬ PrefixPeerOk (ivals counts) k ∧
          (∀ p < k, PrefixPeerOk (ivals counts) p) ∧ res.1 = .Err .MpiCountOverflow ∧
          ivals res.2 = (List.range k).map (prefixSum (ivals counts)) ++
            (ivals disps).drop k)) ⦄ := by
  unfold write_prefix write_prefix_loop
  apply loop.spec_decr_nat
    (measure := fun st : Slice Std.I32 × Std.Usize × Std.Usize => counts.length - st.2.2.val)
    (inv := fun st => st.2.2.val ≤ counts.length ∧ st.1.length = disps.length ∧
      (st.2.1.val : ℤ) = prefixSum (ivals counts) st.2.2.val ∧
      (∀ p < st.2.2.val, PrefixPeerOk (ivals counts) p) ∧
      ivals st.1 = (List.range st.2.2.val).map (prefixSum (ivals counts)) ++
        (ivals disps).drop st.2.2.val)
  · rintro ⟨s, total, i⟩ ⟨hi, hsl, htot, hok, hs⟩
    dsimp only at hi hsl htot hok hs ⊢
    unfold write_prefix_loop.body
    by_cases hlt : i.val < counts.length
    · have hlt' : i < Slice.len counts := by simpa using hlt
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec counts i hlt)
      intro x hx
      have hc : (ivals counts)[i.val]! = x.val := by rw [hx]; exact pc_ivals_get counts i.val hlt
      have hxb : x.val ≤ I32.max := by scalar_tac
      by_cases hneg : x.val < 0
      · have h0 : x < 0#i32 := by simpa using hneg
        simp only [h0, ↓reduceIte, WP.spec_ok]
        exact ⟨hsl, Or.inr ⟨i.val, hlt, fun hp => by have := hp.1; omega, hok, trivial, hs⟩⟩
      have h0 : ¬ x < 0#i32 := by simpa using hneg
      simp only [h0, ↓reduceIte, lift, bind_ok]
      have hmax := pc_hcast_i32_max
      by_cases hbig : I32.max < (total.val : ℤ)
      · have h1 : total > IScalar.hcast .Usize core.num.I32.MAX := by
          rw [gt_iff_lt, UScalar.lt_equiv]; omega
        simp only [h1, ↓reduceIte, WP.spec_ok]
        exact ⟨hsl, Or.inr ⟨i.val, hlt, fun hp => by have := hp.2; omega, hok, trivial, hs⟩⟩
      have h1 : ¬ total > IScalar.hcast .Usize core.num.I32.MAX := by
        rw [gt_iff_lt, UScalar.lt_equiv]; omega
      simp only [h1, ↓reduceIte]
      apply WP.spec_bind (Slice.index_mut_usize_spec s i (by
        have h1 : s.val.length = disps.val.length := hsl
        have h2 : counts.val.length = disps.val.length := h
        have h3 : i.val < counts.val.length := hlt
        show i.val < s.val.length; omega))
      rintro ⟨_, back⟩ ⟨_, rfl⟩
      have hcnt := pc_hcast_i32_usize x (by omega)
      have hw := pc_hcast_usize_i32 total (by omega)
      have hc2 := Usize.checked_add_bv_spec total (IScalar.hcast .Usize x)
      cases hm : Usize.checked_add total (IScalar.hcast .Usize x) with
      | none =>
        rw [hm] at hc2
        have := pc_usize_max_ge
        have := I32.max_eq
        omega
      | some v =>
        rw [hm] at hc2
        obtain ⟨_, hv, _⟩ := hc2
        simp only
        apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize)
 (by
          have := Slice.length_ineq counts
          have h3 : i.val < counts.val.length := hlt
          simp; omega))
        intro i1 hi1
        simp only [WP.spec_ok]
        have hi1' : i1.val = i.val + 1 := by simpa using hi1
        refine ⟨⟨by omega, by simpa using hsl, ?_, ?_, ?_⟩, by omega⟩
        · rw [hi1', pc_prefixSum_succ, hc, ← htot]; push_cast [hv]; omega
        · intro p hp
          rcases Nat.lt_succ_iff_lt_or_eq.1 (hi1' ▸ hp) with hp | rfl
          · exact hok p hp
          · exact ⟨by rw [hc]; omega, by omega⟩
        · rw [hi1', List.range_succ, List.map_append, List.append_assoc]
          have hdl : i.val < (ivals disps).length := by rw [pc_ivals_length]; omega
          rw [pc_ivals_set, hs, pc_set_append_drop _ _ _ _ (by simp) hdl, hw, htot]
          rfl
    · have hge : ¬ i < Slice.len counts := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hi' : i.val = counts.length := by omega
      have hn : (ivals counts).take counts.length = ivals counts := by
        rw [List.take_of_length_le (by rw [pc_ivals_length])]
      refine ⟨hsl, Or.inl ⟨fun p hp => hok p (by omega), total, rfl, ?_, ?_⟩⟩
      · rw [htot, hi', prefixSum, hn]
      · rw [hs, hi', List.drop_of_length_le (by rw [pc_ivals_length]; omega), List.append_nil]
  · exact ⟨by simp, rfl, by simp [prefixSum], by simp, by simp⟩

private lemma pc_partition_end_spec (counts disps : Slice Std.I32) (len : Std.Usize)
    (h : counts.length = disps.length) :
    partition_end counts disps len ⦃ r =>
      ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
        ∃ v : Std.Usize, r = .Ok v ∧ (v.val : ℤ) = prefixSum (ivals counts) counts.length) ∨
      (∃ k < counts.length, (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
        ¬ SegmentOk (ivals counts) (ivals disps) len.val k ∧
        (((ivals counts)[k]! < 0 ∨ (ivals disps)[k]! < 0) ∧ r = .Err .MpiCountOverflow ∨
          0 ≤ (ivals counts)[k]! ∧ 0 ≤ (ivals disps)[k]! ∧ r = .Err .StructuralInconsistency)) ⦄ := by
  unfold partition_end partition_end_loop
  apply loop.spec_decr_nat
    (measure := fun st : Std.Usize × Std.Usize => counts.length - st.2.val)
    (inv := fun st => st.2.val ≤ counts.length ∧
      (st.1.val : ℤ) = prefixSum (ivals counts) st.2.val ∧
      (∀ q < st.2.val, SegmentOk (ivals counts) (ivals disps) len.val q))
  · rintro ⟨next, i⟩ ⟨hi, hnext, hok⟩
    dsimp only at hi hnext hok ⊢
    unfold partition_end_loop.body
    by_cases hlt : i.val < counts.length
    · have hlt' : i < Slice.len counts := by simpa using hlt
      have hlt2 : i.val < disps.val.length := by
        have h2 : counts.val.length = disps.val.length := h
        have h3 : i.val < counts.val.length := hlt
        omega
      simp only [hlt', ↓reduceIte]
      apply WP.spec_bind (Slice.index_usize_spec counts i hlt)
      intro x hx
      apply WP.spec_bind (Slice.index_usize_spec disps i hlt2)
      intro y hy
      have hc : (ivals counts)[i.val]! = x.val := by rw [hx]; exact pc_ivals_get counts i.val hlt
      have hd : (ivals disps)[i.val]! = y.val := by rw [hy]; exact pc_ivals_get disps i.val hlt2
      have hxb : x.val ≤ I32.max := by scalar_tac
      have hyb : y.val ≤ I32.max := by scalar_tac
      by_cases hneg : x.val < 0
      · have h0 : x < 0#i32 := by simpa using hneg
        simp only [h0, ↓reduceIte, WP.spec_ok]
        exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.1; omega,
          Or.inl ⟨Or.inl (by omega), trivial⟩⟩
      have h0 : ¬ x < 0#i32 := by simpa using hneg
      simp only [h0, ↓reduceIte]
      by_cases hneg' : y.val < 0
      · have h1 : y < 0#i32 := by simpa using hneg'
        simp only [h1, ↓reduceIte, WP.spec_ok]
        exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.2.1; omega,
          Or.inl ⟨Or.inr (by omega), trivial⟩⟩
      have h1 : ¬ y < 0#i32 := by simpa using hneg'
      simp only [h1, ↓reduceIte, lift, bind_ok]
      have hyc := pc_hcast_i32_usize y (by omega)
      have hxc := pc_hcast_i32_usize x (by omega)
      by_cases hne : y.val = (next.val : ℤ)
      · have h2 : IScalar.hcast .Usize y = next := UScalar.eq_of_val_eq (by omega)
        simp only [h2, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
        have hc2 := Usize.checked_add_bv_spec next (IScalar.hcast .Usize x)
        cases hm : Usize.checked_add next (IScalar.hcast .Usize x) with
        | none =>
          rw [hm] at hc2
          have := pc_usize_max_ge
          have := I32.max_eq
          omega
        | some v =>
          rw [hm] at hc2
          obtain ⟨_, hv, _⟩ := hc2
          have hsucc : prefixSum (ivals counts) (i.val + 1) = v.val := by
            rw [pc_prefixSum_succ, hc, ← hnext]; push_cast [hv]; omega
          simp only
          by_cases hbig : len.val < v.val
          · have h3 : v > len := by rw [gt_iff_lt, UScalar.lt_equiv]; exact hbig
            simp only [h3, ↓reduceIte, WP.spec_ok]
            exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.2.2.2; omega,
              Or.inr ⟨by omega, by omega, trivial⟩⟩
          · have h3 : ¬ v > len := by rw [gt_iff_lt, UScalar.lt_equiv]; exact hbig
            simp only [h3, ↓reduceIte]
            apply WP.spec_bind (Usize.add_spec (x := i) (y := 1#usize) (by
              have := Slice.length_ineq counts
              have h3 : i.val < counts.val.length := hlt
              simp; omega))
            intro i1 hi1
            simp only [WP.spec_ok]
            have hi1' : i1.val = i.val + 1 := by simpa using hi1
            refine ⟨⟨by omega, by rw [hi1', hsucc], ?_⟩, by omega⟩
            intro q hq
            rcases Nat.lt_succ_iff_lt_or_eq.1 (hi1' ▸ hq) with hq | rfl
            · exact hok q hq
            · exact ⟨by omega, by omega, by omega, by omega⟩
      · have h2 : IScalar.hcast .Usize y ≠ next := fun e => hne (by rw [← hyc, e])
        simp only [bne_iff_ne, ne_eq, h2, not_false_eq_true, ↓reduceIte, WP.spec_ok]
        exact Or.inr ⟨i.val, hlt, hok, fun hs => by have := hs.2.2.1; omega,
          Or.inr ⟨by omega, by omega, trivial⟩⟩
    · have hge : ¬ i < Slice.len counts := by simpa using hlt
      simp only [hge, ↓reduceIte, WP.spec_ok]
      have hi' : i.val = counts.length := by omega
      exact Or.inl ⟨fun q hq => hok q (by omega), next, rfl, by rw [hnext, hi']⟩
  · exact ⟨by simp, by simp [prefixSum], by simp⟩

private lemma pc_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma pc_len_eq {α β : Type} (a : Slice α) (b : Slice β) :
    Slice.len a = Slice.len b ↔ a.length = b.length := by
  constructor
  · intro h; simpa using congrArg UScalar.val h
  · intro h; exact UScalar.eq_of_val_eq (by simpa using h)

private lemma pc_first_unique {P : ℕ → Prop} {k k' : ℕ} (hk : ¬ P k) (hpk : ∀ p < k, P p)
    (hk' : ¬ P k') (hpk' : ∀ p < k', P p) : k = k' := by
  rcases lt_trichotomy k k' with hlt | heq | hgt
  · exact absurd (hpk' k hlt) hk
  · exact heq
  · exact absurd (hpk k' hgt) hk'

private lemma pc_first_fail {P : ℕ → Prop} {n : ℕ} (h : ¬ ∀ p < n, P p) :
    ∃ k < n, ¬ P k ∧ ∀ p < k, P p := by
  classical
  push Not at h
  refine ⟨Nat.find h, (Nat.find_spec h).1, (Nat.find_spec h).2, fun p hp => ?_⟩
  have := Nat.find_min h hp
  push Not at this
  exact this (by have := (Nat.find_spec h).1; omega)

private lemma pc_nonneg_all {c : List ℤ} (h : ∀ p < c.length, 0 ≤ c[p]!) (p : ℕ) : 0 ≤ c[p]! := by
  by_cases hp : p < c.length
  · exact h p hp
  · rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_none (Nat.not_lt.1 hp)]
    rfl

private lemma pc_prefixSum_mono {c : List ℤ} (h : ∀ p : ℕ, 0 ≤ c[p]!) {a b : ℕ} (hab : a ≤ b) :
    prefixSum c a ≤ prefixSum c b := by
  induction b, hab using Nat.le_induction with
  | base => exact le_refl _
  | succ b _ ih => rw [pc_prefixSum_succ]; have := h b; omega

private lemma pc_prefixSum_length (c : List ℤ) : prefixSum c c.length = c.sum := by
  rw [prefixSum, List.take_length]

private lemma pc_vpl_spec (counts disps : Slice Std.I32) (len : Std.Usize) :
    validate_partition_layout counts disps len ⦃ r =>
      (counts.length ≠ disps.length → r = .Err .StructuralInconsistency) ∧
      (counts.length = disps.length →
        ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
          (prefixSum (ivals counts) counts.length = len.val → r = .Ok len) ∧
          (prefixSum (ivals counts) counts.length ≠ len.val →
            r = .Err .StructuralInconsistency)) ∨
        (∃ k < counts.length, (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) ∧
          ¬ SegmentOk (ivals counts) (ivals disps) len.val k ∧
          (((ivals counts)[k]! < 0 ∨ (ivals disps)[k]! < 0) ∧ r = .Err .MpiCountOverflow ∨
            0 ≤ (ivals counts)[k]! ∧ 0 ≤ (ivals disps)[k]! ∧
              r = .Err .StructuralInconsistency))) ⦄ := by
  unfold validate_partition_layout
  by_cases h : counts.length = disps.length
  · have h' := (pc_len_eq counts disps).2 h
    simp only [h', bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_bind (pc_partition_end_spec counts disps len h)
    intro r hr
    cases r with
    | Ok v =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec v)
      rintro cf rfl
      dsimp only
      rcases hr with ⟨hall, v', hv', hvs⟩ | ⟨k, hk, hpre, hnk, hr⟩
      · cases hv'
        by_cases hvl : v = len
        · subst hvl
          simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨fun hn => absurd h hn, fun _ => Or.inl ⟨hall, fun _ => trivial,
            fun hn => absurd (by rw [← hvs]) hn⟩⟩
        · simp only [bne_iff_ne, ne_eq, hvl, not_false_eq_true, ↓reduceIte, WP.spec_ok]
          refine ⟨fun hn => absurd h hn, fun _ => Or.inl ⟨hall, fun he => ?_, fun _ => trivial⟩⟩
          exact absurd (UScalar.eq_of_val_eq (by omega)) hvl
      · rcases hr with ⟨_, hr⟩ | ⟨_, _, hr⟩ <;> cases hr
    | Err e =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec e)
      rintro cf rfl
      dsimp only
      apply WP.spec_mono
        (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
          Std.Usize (core.convert.FromSame SpatialRemapKernelError) e e rfl)
      rintro r1 rfl
      refine ⟨fun hn => absurd h hn, fun _ => ?_⟩
      rcases hr with ⟨_, v', hv', _⟩ | ⟨k, hk, hpre, hnk, hr⟩
      · cases hv'
      · refine Or.inr ⟨k, hk, hpre, hnk, ?_⟩
        rcases hr with ⟨hneg, hr⟩ | ⟨h1, h2, hr⟩
        · cases hr; exact Or.inl ⟨hneg, rfl⟩
        · cases hr; exact Or.inr ⟨h1, h2, rfl⟩
  · have h' : Slice.len counts ≠ Slice.len disps := fun e => h ((pc_len_eq counts disps).1 e)
    simp only [bne_iff_ne, ne_eq, h', not_false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨fun _ => trivial, fun hn => absurd hn h⟩

/-! ## `prefix_displacements` -/

theorem prefix_displacements_length_mismatch (counts disps : Slice Std.I32)
    (h : counts.length ≠ disps.length) :
    prefix_displacements counts disps = ok (.Err .StructuralInconsistency, disps) := by
  have h' : Slice.len counts ≠ Slice.len disps := fun e => h ((pc_len_eq counts disps).1 e)
  simp only [prefix_displacements, bne_iff_ne, ne_eq, h', not_false_eq_true, ↓reduceIte]

theorem prefix_displacements_spec (counts disps : Slice Std.I32)
    (h : counts.length = disps.length) :
    ∃ r d', prefix_displacements counts disps = ok (r, d') ∧ d'.length = disps.length ∧
      ((∀ p < counts.length, PrefixPeerOk (ivals counts) p) →
        ∃ total : Std.Usize, r = .Ok total ∧ (total.val : ℤ) = (ivals counts).sum ∧
          ivals d' = (List.range counts.length).map (prefixSum (ivals counts))) ∧
      (∀ k < counts.length, ¬ PrefixPeerOk (ivals counts) k →
        (∀ p < k, PrefixPeerOk (ivals counts) p) →
        r = .Err .MpiCountOverflow ∧
          ivals d' = (List.range k).map (prefixSum (ivals counts)) ++ (ivals disps).drop k) := by
  have h' := (pc_len_eq counts disps).2 h
  obtain ⟨⟨r, d'⟩, hres, hl, hpost⟩ := pc_exists (pc_write_prefix_spec counts disps h)
  refine ⟨r, d', ?_, hl, ?_, ?_⟩
  · simp only [prefix_displacements, h', bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    exact hres
  · intro hall
    rcases hpost with ⟨_, hok⟩ | ⟨k, hk, hnk, _⟩
    · exact hok
    · exact absurd (hall k hk) hnk
  · intro k hk hnk hpre
    rcases hpost with ⟨hall, _⟩ | ⟨k', _, hnk', hpre', hr, hd⟩
    · exact absurd (hall k hk) hnk
    · obtain rfl := pc_first_unique hnk hpre hnk' hpre'
      exact ⟨hr, hd⟩

theorem prefix_displacements_valid_partition (counts disps d' : Slice Std.I32)
    (total : Std.Usize) (h : prefix_displacements counts disps = ok (.Ok total, d')) :
    (∀ p < counts.length, (ivals d')[p]! = prefixSum (ivals counts) p) ∧
      (total.val : ℤ) = (ivals counts).sum ∧
      validate_partition_layout counts d' total = ok (.Ok total) := by
  by_cases hlen : counts.length = disps.length
  swap
  · rw [prefix_displacements_length_mismatch _ _ hlen] at h
    cases Result.ok_injective h
  obtain ⟨r, d'', hres, hl, hall, hfail⟩ := prefix_displacements_spec counts disps hlen
  rw [hres] at h
  obtain ⟨rfl, hdd⟩ := Prod.mk.inj (Result.ok_injective h)
  subst d''
  have hok : ∀ p < counts.length, PrefixPeerOk (ivals counts) p := by
    by_contra hne
    obtain ⟨k, hk, hnk, hpre⟩ := pc_first_fail hne
    cases (hfail k hk hnk hpre).1
  obtain ⟨t, ht, hsum, hd⟩ := hall hok
  cases ht
  have hnn : ∀ p : ℕ, 0 ≤ (ivals counts)[p]! := pc_nonneg_all (fun p hp =>
    (hok p (by rw [pc_ivals_length] at hp; exact hp)).1)
  have hdp : ∀ p < counts.length, (ivals d')[p]! = prefixSum (ivals counts) p := by
    intro p hp
    rw [hd]
    simp [hp]
  refine ⟨hdp, hsum, ?_⟩
  obtain ⟨r, hr, _, heq⟩ := pc_exists (pc_vpl_spec counts d' total)
  have hl' : counts.length = d'.length := by rw [hl, hlen]
  have hlast : prefixSum (ivals counts) counts.length = total.val := by
    rw [hsum, ← pc_ivals_length, pc_prefixSum_length]
  have hseg : ∀ q < counts.length, SegmentOk (ivals counts) (ivals d') total.val q := by
    intro q hq
    have hmono := pc_prefixSum_mono hnn (by omega : q + 1 ≤ counts.length)
    have h0 := pc_prefixSum_mono hnn (Nat.zero_le q)
    simp only [prefixSum, List.take_zero, List.sum_nil] at h0
    refine ⟨(hok q hq).1, ?_, hdp q hq, by omega⟩
    rw [hdp q hq]
    exact h0
  rw [hr]
  rcases heq hl' with ⟨_, hok', _⟩ | ⟨k, hk, _, hnk, _⟩
  · rw [hok' hlast]
  · exact absurd (hseg k hk) hnk

/-! ## `validate_partition_layout` -/

theorem validate_partition_layout_spec (counts disps : Slice Std.I32) (len : Std.Usize) :
    ∃ r, validate_partition_layout counts disps len = ok r ∧
      (counts.length ≠ disps.length → r = .Err .StructuralInconsistency) ∧
      (counts.length = disps.length →
        ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) →
          prefixSum (ivals counts) counts.length = len.val → r = .Ok len) ∧
        ((∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q) →
          prefixSum (ivals counts) counts.length ≠ len.val → r = .Err .StructuralInconsistency) ∧
        (∀ k < counts.length, ((ivals counts)[k]! < 0 ∨ (ivals disps)[k]! < 0) →
          (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) →
          r = .Err .MpiCountOverflow) ∧
        (∀ k < counts.length, 0 ≤ (ivals counts)[k]! → 0 ≤ (ivals disps)[k]! →
          ¬ SegmentOk (ivals counts) (ivals disps) len.val k →
          (∀ q < k, SegmentOk (ivals counts) (ivals disps) len.val q) →
          r = .Err .StructuralInconsistency)) := by
  obtain ⟨r, hr, hne, heq⟩ := pc_exists (pc_vpl_spec counts disps len)
  refine ⟨r, hr, hne, fun h => ?_⟩
  rcases heq h with ⟨hall, hok, hbad⟩ | ⟨k', hk', hpre', hnk', hr'⟩
  · refine ⟨fun _ => hok, fun _ => hbad, fun k hk hneg _ => ?_, fun k hk _ _ hnk _ => ?_⟩
    · exact absurd (hall k hk) (fun hs => by have := hs.1; have := hs.2.1; omega)
    · exact absurd (hall k hk) hnk
  · refine ⟨fun hall => absurd (hall k' hk') hnk', fun hall => absurd (hall k' hk') hnk',
      fun k _ hneg hpre => ?_, fun k _ h1 h2 hnk hpre => ?_⟩
    · have hnk : ¬ SegmentOk (ivals counts) (ivals disps) len.val k :=
        fun hs => by have := hs.1; have := hs.2.1; omega
      obtain rfl := pc_first_unique hnk hpre hnk' hpre'
      rcases hr' with ⟨_, hr'⟩ | ⟨h1, h2, _⟩
      · exact hr'
      · omega
    · obtain rfl := pc_first_unique hnk hpre hnk' hpre'
      rcases hr' with ⟨hneg, _⟩ | ⟨_, _, hr'⟩
      · omega
      · exact hr'

theorem validate_partition_layout_ok_eq (counts disps : Slice Std.I32) (len v : Std.Usize)
    (h : validate_partition_layout counts disps len = ok (.Ok v)) : v = len := by
  obtain ⟨r, hr, hne, heq⟩ := pc_exists (pc_vpl_spec counts disps len)
  rw [hr] at h
  cases Result.ok_injective h
  by_cases hl : counts.length = disps.length
  · rcases heq hl with ⟨_, hok, hbad⟩ | ⟨_, _, _, _, ⟨_, hr'⟩ | ⟨_, _, hr'⟩⟩
    · by_cases hs : prefixSum (ivals counts) counts.length = len.val
      · cases hok hs; rfl
      · cases hbad hs
    · cases hr'
    · cases hr'
  · cases hne hl

theorem validate_partition_layout_iff_validPartition (counts disps : Slice Std.I32)
    (len : Std.Usize) :
    validate_partition_layout counts disps len = ok (.Ok len) ↔
      counts.length = disps.length ∧
        (∀ p < counts.length, 0 ≤ (ivals counts)[p]! ∧ 0 ≤ (ivals disps)[p]!) ∧
        ValidPartition counts.length (fun p => ((ivals counts)[p]!).toNat)
          (sentinelDisp (ivals disps) counts.length len.val) len.val := by
  obtain ⟨r, hr, hne, heq⟩ := pc_exists (pc_vpl_spec counts disps len)
  rw [hr]
  constructor
  · intro h
    cases Result.ok_injective h
    by_cases hl : counts.length = disps.length
    · rcases heq hl with ⟨hall, _, hbad⟩ | ⟨_, _, _, _, ⟨_, hr'⟩ | ⟨_, _, hr'⟩⟩
      · have hsum : prefixSum (ivals counts) counts.length = len.val := by
          by_contra hs; cases hbad hs
        have hnn : ∀ p : ℕ, 0 ≤ (ivals counts)[p]! := pc_nonneg_all (fun p hp =>
          (hall p (by rw [pc_ivals_length] at hp; exact hp)).1)
        refine ⟨hl, fun p hp => ⟨(hall p hp).1, (hall p hp).2.1⟩, ⟨?_, ?_, ?_⟩⟩
        · simp only [sentinelDisp]
          split
          · rename_i hp; rw [(hall 0 hp).2.2.1]; simp [prefixSum]
          · rename_i hp
            have h0 : counts.length = 0 := by omega
            rw [h0] at hsum
            simp only [prefixSum, List.take_zero, List.sum_nil] at hsum
            omega
        · intro p hp
          obtain ⟨_, _, _, _⟩ := hall p hp
          simp only [sentinelDisp, hp, ↓reduceIte]
          have h1 := pc_prefixSum_succ (ivals counts) p
          split
          · rename_i hp1
            obtain ⟨_, _, _, _⟩ := hall (p + 1) hp1
            omega
          · rename_i hp1
            have : p + 1 = counts.length := by omega
            rw [this] at h1
            omega
        · simp [sentinelDisp]
      · cases hr'
      · cases hr'
    · cases hne hl
  · rintro ⟨hl, hnn, hvp⟩
    have hnn' : ∀ p : ℕ, 0 ≤ (ivals counts)[p]! := pc_nonneg_all (fun p hp =>
      (hnn p (by rw [pc_ivals_length] at hp; exact hp)).1)
    have hdisp : ∀ p ≤ counts.length,
        (sentinelDisp (ivals disps) counts.length len.val p : ℤ) = prefixSum (ivals counts) p := by
      intro p hp
      induction p with
      | zero => rw [hvp.first]; simp [prefixSum]
      | succ p ih =>
        rw [hvp.next p (by omega), pc_prefixSum_succ, ← ih (by omega)]
        have := hnn' p
        push_cast
        omega
    have hall : ∀ q < counts.length, SegmentOk (ivals counts) (ivals disps) len.val q := by
      intro q hq
      have hq1 := hdisp q (by omega)
      have hq2 := hdisp (q + 1) (by omega)
      have hlast := hdisp counts.length le_rfl
      have hmono := pc_prefixSum_mono hnn' (by omega : q + 1 ≤ counts.length)
      simp only [sentinelDisp, hq, ↓reduceIte] at hq1
      simp only [sentinelDisp, lt_irrefl, ↓reduceIte] at hlast
      refine ⟨(hnn q hq).1, (hnn q hq).2, ?_, by omega⟩
      have := (hnn q hq).2
      omega
    have hsum : prefixSum (ivals counts) counts.length = len.val := by
      have hlast := hdisp counts.length le_rfl
      simp only [sentinelDisp, lt_irrefl, ↓reduceIte] at hlast
      omega
    rcases heq hl with ⟨_, hok, _⟩ | ⟨k, hk, _, hnk, _⟩
    · rw [hok hsum]
    · exact absurd (hall k hk) hnk

/-! ## Payload layout -/

private lemma pd_wp_spec_to_exists {α : Type} {m : Result α} {P : α → Prop} (h : m ⦃ P ⦄) :
    ∃ v, m = ok v ∧ P v := by
  cases hm : m with
  | ret v =>
    rw [hm] at h
    exact ⟨v, rfl, (WP.spec_ok v).1 h⟩
  | vis e k =>
    rw [hm, WP.spec_vis] at h
    exact False.elim h
  | div =>
    rw [hm, WP.spec_div] at h
    exact False.elim h

private lemma pd_usize_max_ge : 4294967295 ≤ Usize.max := by
  simp only [Usize.max, Usize.numBits, UScalarTy.Usize_numBits_eq]
  cases System.Platform.numBits_eq with
  | inl h => rw [h]; decide
  | inr h => rw [h]; decide

private lemma pd_i32_max_le_usize : I32.max ≤ (Usize.max : ℤ) := by
  have := pd_usize_max_ge
  rw [I32.max_eq]; omega

private lemma pd_lift_spec {α : Type} (x : α) : lift x ⦃ y => y = x ⦄ := by
  simp [lift, WP.spec_ok]

private lemma pd_i32max_usize :
    (IScalar.hcast UScalarTy.Usize core.num.I32.MAX).val = 2147483647 := by
  have hv : core.num.I32.MAX.val = 2147483647 := by decide
  have hm := pd_usize_max_ge
  have h := IScalar.hcast_inBounds_spec .Usize core.num.I32.MAX
    ⟨by rw [hv]; decide, by rw [hv]; simp only [UScalar.max_USize_eq]; omega⟩
  simp only [lift, WP.spec_ok, hv] at h
  omega

private lemma pd_scale_segment_spec (c d e : Std.Usize) :
    scale_segment c d e ⦃ r =>
      match scaleErr c.val d.val e.val with
      | some err => r = .Err err
      | none => ∃ x y : Std.I32, r = .Ok (x, y) ∧ (x.val : ℤ) = c.val * e.val ∧
          (y.val : ℤ) = d.val * e.val ⦄ := by
  unfold scale_segment
  have h1 := Usize.checked_mul_bv_spec c e
  have h2 := Usize.checked_mul_bv_spec d e
  apply WP.spec_bind (pd_lift_spec _)
  rintro o rfl
  cases hm1 : Usize.checked_mul c e with
  | none =>
    rw [hm1] at h1
    simp only [WP.spec_ok, scaleErr, h1, true_or, ↓reduceIte]
  | some v =>
    rw [hm1] at h1
    obtain ⟨h1a, h1b, -⟩ := h1
    apply WP.spec_bind (pd_lift_spec _)
    rintro o rfl
    cases hm2 : Usize.checked_mul d e with
    | none =>
      rw [hm2] at h2
      simp only [WP.spec_ok, scaleErr, h2, or_true, ↓reduceIte]
    | some w =>
      rw [hm2] at h2
      obtain ⟨h2a, h2b, -⟩ := h2
      have hs1 : ¬ (Usize.max < c.val * e.val ∨ Usize.max < d.val * e.val) := by omega
      apply WP.spec_bind (pd_lift_spec _)
      rintro i rfl
      by_cases hv : v > IScalar.hcast UScalarTy.Usize core.num.I32.MAX
      · have hv' : I32.max < ((c.val * e.val : ℕ) : ℤ) := by
          have : v.val > 2147483647 := by rw [← pd_i32max_usize]; exact hv
          rw [I32.max_eq]; omega
        simp only [hv, ↓reduceIte, WP.spec_ok, scaleErr, hs1, hv', true_or]
      · simp only [hv, ↓reduceIte]
        apply WP.spec_bind (pd_lift_spec _)
        rintro i rfl
        have hv2 : v.val ≤ 2147483647 := by
          have := pd_i32max_usize; rw [gt_iff_lt, UScalar.lt_equiv] at hv; omega
        by_cases hw : w > IScalar.hcast UScalarTy.Usize core.num.I32.MAX
        · have hw' : I32.max < ((d.val * e.val : ℕ) : ℤ) := by
            have : w.val > 2147483647 := by rw [← pd_i32max_usize]; exact hw
            rw [I32.max_eq]; omega
          simp only [hw, ↓reduceIte, WP.spec_ok, scaleErr, hs1, hw', or_true]
        · have hw2 : w.val ≤ 2147483647 := by
            have := pd_i32max_usize; rw [gt_iff_lt, UScalar.lt_equiv] at hw; omega
          simp only [hw, ↓reduceIte]
          apply WP.spec_bind (UScalar.hcast_inBounds_spec .I32 v (by rw [IScalar.max_IScalarTy_I32_eq, I32.max_eq]; omega))
          intro x hx
          apply WP.spec_bind (UScalar.hcast_inBounds_spec .I32 w (by rw [IScalar.max_IScalarTy_I32_eq, I32.max_eq]; omega))
          intro y hy
          have hs2 : ¬ (I32.max < ((c.val * e.val : ℕ) : ℤ) ∨ I32.max < ((d.val * e.val : ℕ) : ℤ)) := by
            rw [I32.max_eq]; omega
          simp only [WP.spec_ok, scaleErr, hs1, hs2, ↓reduceIte]
          exact ⟨x, y, rfl, by rw [hx, h1b]; push_cast; ring, by rw [hy, h2b]; push_cast; ring⟩

private lemma pd_ivals_set (s : Slice Std.I32) (i : Std.Usize) (x : Std.I32) :
    ivals (s.set i x) = (ivals s).set i.val x.val := by
  simp [ivals, Slice.set_val_eq, List.map_set]

private lemma pd_ivals_get (s : Slice Std.I32) (i : ℕ) (h : i < s.length) :
    (ivals s)[i]! = (s.val[i]'h).val := by
  simp [ivals, h]

private lemma pd_ivals_length (s : Slice Std.I32) : (ivals s).length = s.length := by
  simp [ivals]

private lemma pd_scaledPrefix_succ (src old : List ℤ) (e k : ℕ) (hs : k < src.length)
    (ho : k < old.length) :
    (scaledPrefix src old e k).set k (src[k]! * e) = scaledPrefix src old e (k + 1) := by
  unfold scaledPrefix
  rw [List.take_add_one, List.getElem?_eq_getElem hs,
    List.set_append, List.map_append, List.append_assoc]
  simp only [List.length_map, List.length_take, Nat.min_eq_left hs.le, lt_irrefl, ↓reduceIte,
    Nat.sub_self, getElem!_pos src k hs, Option.toList_some, List.map_cons, List.map_nil,
    List.singleton_append]
  rw [List.drop_eq_getElem_cons ho]
  rfl

private lemma pd_scaledPrefix_zero (src old : List ℤ) (e : ℕ) : scaledPrefix src old e 0 = old := by
  simp [scaledPrefix]

private def pd_ScalePost (a b c d A B C D : List ℤ) (e n : ℕ)
    (res : core.result.Result Unit SpatialRemapKernelError) (A' B' C' D' : List ℤ) : Prop :=
  ∃ k ≤ n, (∀ p < k, peerFailure a b c d e p = none) ∧
    (k = n → res = .Ok () ∧ A' = scaledPrefix a A e n ∧ B' = scaledPrefix b B e n ∧
      C' = scaledPrefix c C e n ∧ D' = scaledPrefix d D e n) ∧
    (k < n → ∃ err sent, peerFailure a b c d e k = some (err, sent) ∧ res = .Err err ∧
      A' = scaledPrefix a A e (if sent then k + 1 else k) ∧
      B' = scaledPrefix b B e (if sent then k + 1 else k) ∧
      C' = scaledPrefix c C e k ∧ D' = scaledPrefix d D e k)

private abbrev pd_St :=
  Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Slice Std.I32 × Std.Usize

private abbrev pd_Out :=
  core.result.Result Unit SpatialRemapKernelError × Slice Std.I32 × Slice Std.I32 ×
    Slice Std.I32 × Slice Std.I32

private def pd_Inv (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32) (e : ℕ) (st : pd_St) : Prop :=
  st.2.2.2.2.val ≤ rrc.length ∧
    (∀ p < st.2.2.2.2.val, peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) e p = none) ∧
    st.1.length = rrc.length ∧ st.2.1.length = rrc.length ∧ st.2.2.1.length = rrc.length ∧
    st.2.2.2.1.length = rrc.length ∧
    ivals st.1 = scaledPrefix (ivals rrc) (ivals sc) e st.2.2.2.2.val ∧
    ivals st.2.1 = scaledPrefix (ivals rrd) (ivals sd) e st.2.2.2.2.val ∧
    ivals st.2.2.1 = scaledPrefix (ivals rc) (ivals rcc) e st.2.2.2.2.val ∧
    ivals st.2.2.2.1 = scaledPrefix (ivals rd) (ivals rcd) e st.2.2.2.2.val

private def pd_Post (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32) (e : ℕ) (r : pd_Out) : Prop :=
  pd_ScalePost (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) (ivals sc) (ivals sd)
    (ivals rcc) (ivals rcd) e rrc.length r.1 (ivals r.2.1) (ivals r.2.2.1)
    (ivals r.2.2.2.1) (ivals r.2.2.2.2)

private def pd_BodyPost (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32) (e : ℕ) (peer : ℕ)
    (r : ControlFlow pd_St pd_Out) : Prop :=
  match r with
  | .done y => pd_Post rrc rrd rc rd sc sd rcc rcd e y
  | .cont x => pd_Inv rrc rrd rc rd sc sd rcc rcd e x ∧
      rrc.length - x.2.2.2.2.val < rrc.length - peer

private lemma pd_fail_post (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32) (e peer : ℕ)
    (hp : peer < rrc.length)
    (hnone : ∀ p < peer, peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) e p = none)
    (err : SpatialRemapKernelError) (sent : Bool)
    (hf : peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) e peer = some (err, sent))
    (a b c d : Slice Std.I32)
    (hA : ivals a = scaledPrefix (ivals rrc) (ivals sc) e (if sent then peer + 1 else peer))
    (hB : ivals b = scaledPrefix (ivals rrd) (ivals sd) e (if sent then peer + 1 else peer))
    (hC : ivals c = scaledPrefix (ivals rc) (ivals rcc) e peer)
    (hD : ivals d = scaledPrefix (ivals rd) (ivals rcd) e peer) :
    pd_BodyPost rrc rrd rc rd sc sd rcc rcd e peer (.done (.Err err, a, b, c, d)) :=
  ⟨peer, by omega, hnone, fun h => absurd h (by omega), fun _ => ⟨err, sent, hf, rfl, hA, hB, hC, hD⟩⟩

private lemma pd_set_scaled (src old : List ℤ) (e k : ℕ) (s : Slice Std.I32) (i : Std.Usize)
    (y : Std.I32) (hk : i.val = k) (hs : k < src.length) (ho : k < old.length)
    (hv : ivals s = scaledPrefix src old e k) (hnn : 0 ≤ src[k]!)
    (hy : (y.val : ℤ) = ((src[k]!).toNat : ℤ) * (e : ℤ)) :
    ivals (s.set i y) = scaledPrefix src old e (k + 1) := by
  rw [pd_ivals_set, hv, hk, hy, Int.toNat_of_nonneg hnn, pd_scaledPrefix_succ _ _ _ _ hs ho]

private lemma pd_cast_spec (x : Std.I32) (hx : 0 ≤ x.val) :
    lift (IScalar.hcast .Usize x) ⦃ y => y.val = x.val.toNat ⦄ := by
  have hI32 := pd_i32_max_le_usize
  apply WP.spec_mono (IScalar.hcast_inBounds_spec .Usize x ⟨hx, ?_⟩)
  · intro y hy; omega
  · have : x.val ≤ I32.max := by scalar_tac
    simp only [UScalar.max_USize_eq]; omega

private lemma pd_tail2 (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32) (extra : Std.Usize)
    (s1 s2 s3 s4 : Slice Std.I32) (peer : Std.Usize) (x3 x4 y1 y2 : Std.I32)
    (hp : peer.val < rrc.length) (hl3 : s3.length = rrc.length) (hl4 : s4.length = rrc.length)
    (hl1 : s1.length = rrc.length) (hl2 : s2.length = rrc.length)
    (hlen : rc.length = rrc.length ∧ rd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)
    (hnone : ∀ p < peer.val,
      peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p = none)
    (hv3 : ivals s3 = scaledPrefix (ivals rc) (ivals rcc) extra.val peer.val)
    (hv4 : ivals s4 = scaledPrefix (ivals rd) (ivals rcd) extra.val peer.val)
    (hsend1 : ivals (s1.set peer y1) = scaledPrefix (ivals rrc) (ivals sc) extra.val (peer.val + 1))
    (hsend2 : ivals (s2.set peer y2) = scaledPrefix (ivals rrd) (ivals sd) extra.val (peer.val + 1))
    (hc : (ivals rc)[peer.val]! = x3.val) (hd : (ivals rd)[peer.val]! = x4.val)
    (hp3 : 0 ≤ x3.val) (hp4 : 0 ≤ x4.val)
    (hpf : peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val peer.val =
      (match scaleErr ((ivals rc)[peer.val]!).toNat ((ivals rd)[peer.val]!).toNat extra.val with
        | some err => some (err, true)
        | none => none)) :
    (do
      let (_, index_mut_back) ← Slice.index_mut_usize s1 peer
      let (_, index_mut_back1) ← Slice.index_mut_usize s2 peer
      let i3 ← lift (IScalar.hcast .Usize x3)
      let i4 ← lift (IScalar.hcast .Usize x4)
      let r1 ← scale_segment i3 i4 extra
      let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
      match cf1 with
      | core.ops.control_flow.ControlFlow.Continue val1 =>
        let (count1, displacement1) := val1
        let s ← Slice.update s3 peer count1
        let s1' ← Slice.update s4 peer displacement1
        let peer1 ← peer + 1#usize
        let s2' := index_mut_back1 y2
        let s3' := index_mut_back y1
        ok (ControlFlow.cont (s3', s2', s, s1', peer1))
      | core.ops.control_flow.ControlFlow.Break residual =>
        let r2 ←
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            Unit (core.convert.FromSame SpatialRemapKernelError) residual
        let send_displacements1 := index_mut_back1 y2
        let send_counts1 := index_mut_back y1
        ok (ControlFlow.done (r2, send_counts1, send_displacements1, s3, s4)) :
      Result (ControlFlow pd_St pd_Out)) ⦃ r =>
      pd_BodyPost rrc rrd rc rd sc sd rcc rcd extra.val peer.val r ⦄ := by
  obtain ⟨h2, h3, h6, h7⟩ := hlen
  apply WP.spec_bind (Slice.index_mut_usize_spec s1 peer (by omega))
  rintro ⟨_, bk1⟩ ⟨-, rfl⟩
  apply WP.spec_bind (Slice.index_mut_usize_spec s2 peer (by omega))
  rintro ⟨_, bk2⟩ ⟨-, rfl⟩
  apply WP.spec_bind (pd_cast_spec x3 hp3)
  intro i3 hi3
  apply WP.spec_bind (pd_cast_spec x4 hp4)
  intro i4 hi4
  apply WP.spec_bind (pd_scale_segment_spec i3 i4 extra)
  intro r hr
  rw [hi3, hi4, ← hc, ← hd] at hr
  cases hse2 : scaleErr ((ivals rc)[peer.val]!).toNat ((ivals rd)[peer.val]!).toNat
      extra.val with
  | some err =>
    rw [hse2] at hr hpf
    subst hr
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec err)
    rintro cf rfl
    apply WP.spec_bind
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        Unit (core.convert.FromSame SpatialRemapKernelError) err err rfl)
    rintro r1 rfl
    rw [WP.spec_ok]
    exact pd_fail_post rrc rrd rc rd sc sd rcc rcd extra.val peer.val hp hnone err true hpf
      _ _ _ _ hsend1 hsend2 hv3 hv4
  | none =>
    rw [hse2] at hr hpf
    obtain ⟨z1, z2, rfl, hz1, hz2⟩ := hr
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec (z1, z2))
    rintro cf rfl
    apply WP.spec_bind (Slice.update_spec s3 peer z1 (by omega))
    rintro s3' rfl
    apply WP.spec_bind (Slice.update_spec s4 peer z2 (by omega))
    rintro s4' rfl
    apply WP.spec_bind (Usize.add_spec (x := peer) (y := 1#usize)
      (by have h' : rrc.length ≤ Usize.max := Slice.length_ineq rrc; simp; omega))
    intro peer1 hpeer1
    have hpeer1' : peer1.val = peer.val + 1 := by simpa using hpeer1
    rw [WP.spec_ok]
    dsimp only [pd_BodyPost, pd_Inv]
    refine ⟨⟨by omega, ?_, by simpa using hl1, by simpa using hl2, by simpa using hl3,
      by simpa using hl4, ?_, ?_, ?_, ?_⟩, by omega⟩
    · intro p hp'
      rcases Nat.lt_succ_iff_lt_or_eq.1 (hpeer1' ▸ hp') with hlt' | heq
      · exact hnone p hlt'
      · rw [heq]; exact hpf
    · rw [hpeer1']; exact hsend1
    · rw [hpeer1']; exact hsend2
    · rw [hpeer1']
      exact pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [pd_ivals_length]; omega)
        (by rw [pd_ivals_length]; omega) hv3 (by rw [hc]; exact hp3) hz1
    · rw [hpeer1']
      exact pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [pd_ivals_length]; omega)
        (by rw [pd_ivals_length]; omega) hv4 (by rw [hd]; exact hp4) hz2


private lemma pd_body_spec (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32) (extra : Std.Usize)
    (hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)
    (st : pd_St) (hinv : pd_Inv rrc rrd rc rd sc sd rcc rcd extra.val st) :
    scale_peers_loop.body rrc rrd rc rd extra st.1 st.2.1 st.2.2.1 st.2.2.2.1 st.2.2.2.2 ⦃ r =>
      pd_BodyPost rrc rrd rc rd sc sd rcc rcd extra.val st.2.2.2.2.val r ⦄ := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hlen
  obtain ⟨s1, s2, s3, s4, peer⟩ := st
  obtain ⟨hle, hnone, hl1, hl2, hl3, hl4, hv1, hv2, hv3, hv4⟩ := hinv
  dsimp only at hle hnone hl1 hl2 hl3 hl4 hv1 hv2 hv3 hv4 ⊢
  unfold scale_peers_loop.body
  by_cases hlt : peer < Slice.len rrc
  · have hp : peer.val < rrc.length := by simpa using hlt
    simp only [hlt, ↓reduceIte]
    apply WP.spec_bind (Slice.index_usize_spec rrc peer hp)
    intro x1 hx1
    apply WP.spec_bind (Slice.index_usize_spec rrd peer (by omega))
    intro x2 hx2
    apply WP.spec_bind (Slice.index_usize_spec rc peer (by omega))
    intro x3 hx3
    apply WP.spec_bind (Slice.index_usize_spec rd peer (by omega))
    intro x4 hx4
    have ha := pd_ivals_get rrc peer.val hp
    have hb := pd_ivals_get rrd peer.val (by omega)
    have hc := pd_ivals_get rc peer.val (by omega)
    have hd := pd_ivals_get rd peer.val (by omega)
    rw [← hx1] at ha
    rw [← hx2] at hb
    rw [← hx3] at hc
    rw [← hx4] at hd
    have hfail := pd_fail_post rrc rrd rc rd sc sd rcc rcd extra.val peer.val hp hnone
    by_cases hn1 : x1 < 0#i32
    · have hn1' : x1.val < 0 := by rw [IScalar.lt_equiv] at hn1; simpa using hn1
      simp only [hn1, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, ha, hn1']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp1 : 0 ≤ x1.val := by rw [IScalar.lt_equiv] at hn1; simpa using hn1
    simp only [hn1, ↓reduceIte]
    by_cases hn2 : x2 < 0#i32
    · have hn2' : x2.val < 0 := by rw [IScalar.lt_equiv] at hn2; simpa using hn2
      simp only [hn2, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, hb, hn2']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp2 : 0 ≤ x2.val := by rw [IScalar.lt_equiv] at hn2; simpa using hn2
    simp only [hn2, ↓reduceIte]
    by_cases hn3 : x3 < 0#i32
    · have hn3' : x3.val < 0 := by rw [IScalar.lt_equiv] at hn3; simpa using hn3
      simp only [hn3, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, hc, hn3']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp3 : 0 ≤ x3.val := by rw [IScalar.lt_equiv] at hn3; simpa using hn3
    simp only [hn3, ↓reduceIte]
    by_cases hn4 : x4 < 0#i32
    · have hn4' : x4.val < 0 := by rw [IScalar.lt_equiv] at hn4; simpa using hn4
      simp only [hn4, ↓reduceIte, WP.spec_ok]
      exact hfail _ false (by simp [peerFailure, hd, hn4']) _ _ _ _ hv1 hv2 hv3 hv4
    have hp4 : 0 ≤ x4.val := by rw [IScalar.lt_equiv] at hn4; simpa using hn4
    simp only [hn4, ↓reduceIte]
    have hneg : ¬ ((ivals rrc)[peer.val]! < 0 ∨ (ivals rrd)[peer.val]! < 0 ∨
        (ivals rc)[peer.val]! < 0 ∨ (ivals rd)[peer.val]! < 0) := by
      rw [ha, hb, hc, hd]; omega
    apply WP.spec_bind (pd_cast_spec x1 hp1)
    intro i1 hi1
    apply WP.spec_bind (pd_cast_spec x2 hp2)
    intro i2 hi2
    apply WP.spec_bind (pd_scale_segment_spec i1 i2 extra)
    intro r hr
    rw [hi1, hi2, ← ha, ← hb] at hr
    cases hse : scaleErr ((ivals rrc)[peer.val]!).toNat ((ivals rrd)[peer.val]!).toNat
        extra.val with
    | some err =>
      rw [hse] at hr
      subst hr
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec err)
      rintro cf rfl
      apply WP.spec_bind
        (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
          Unit (core.convert.FromSame SpatialRemapKernelError) err err rfl)
      rintro r1 rfl
      rw [WP.spec_ok]
      exact hfail _ false (by unfold peerFailure; simp only [hneg, ↓reduceIte, hse])
        _ _ _ _ hv1 hv2 hv3 hv4
    | none =>
      rw [hse] at hr
      obtain ⟨y1, y2, rfl, hy1, hy2⟩ := hr
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec (y1, y2))
      rintro cf rfl
      exact pd_tail2 rrc rrd rc rd sc sd rcc rcd extra s1 s2 s3 s4 peer x3 x4 y1 y2 hp hl3 hl4
        hl1 hl2 ⟨h2, h3, h6, h7⟩ hnone hv3 hv4
        (pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [pd_ivals_length]; omega)
          (by rw [pd_ivals_length]; omega) hv1 (by rw [ha]; exact hp1) hy1)
        (pd_set_scaled _ _ _ _ _ _ _ rfl (by rw [pd_ivals_length]; omega)
          (by rw [pd_ivals_length]; omega) hv2 (by rw [hb]; exact hp2) hy2)
        hc hd hp3 hp4 (by unfold peerFailure; simp only [hneg, ↓reduceIte, hse])
  · have hge : rrc.length ≤ peer.val := by simpa using hlt
    have hpe : peer.val = rrc.length := by omega
    simp only [hlt, ↓reduceIte, WP.spec_ok]
    refine ⟨rrc.length, le_rfl, fun p hp => hnone p (by omega), fun _ => ?_,
      fun h => absurd h (lt_irrefl _)⟩
    rw [hpe] at hv1 hv2 hv3 hv4
    exact ⟨rfl, hv1, hv2, hv3, hv4⟩

private lemma pd_scale_peers_loop_spec (rrc rrd rc rd : Slice Std.I32) (extra : Std.Usize)
    (sc sd rcc rcd : Slice Std.I32)
    (hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length) :
    scale_peers_loop rrc rrd rc rd extra sc sd rcc rcd 0#usize ⦃ r =>
      pd_Post rrc rrd rc rd sc sd rcc rcd extra.val r ⦄ := by
  unfold scale_peers_loop
  apply loop.spec_decr_nat (measure := fun st : pd_St => rrc.length - st.2.2.2.2.val)
    (inv := pd_Inv rrc rrd rc rd sc sd rcc rcd extra.val)
  · rintro ⟨s1, s2, s3, s4, peer⟩ hst
    have h := pd_body_spec rrc rrd rc rd sc sd rcc rcd extra hlen (s1, s2, s3, s4, peer) hst
    dsimp only at h ⊢
    apply WP.spec_mono h
    rintro (y | y) hy <;> exact hy
  · obtain ⟨_, _, _, h4, h5, h6, h7⟩ := hlen
    refine ⟨by simp, fun p hp => absurd hp (by simp), h4, h5, h6, h7, ?_, ?_, ?_, ?_⟩ <;>
      simp [pd_scaledPrefix_zero]

private lemma pd_len_eq {α β : Type} (a : Slice α) (b : Slice β) :
    Slice.len a = Slice.len b ↔ a.length = b.length := by
  constructor
  · intro h; simpa using congrArg UScalar.val h
  · intro h; exact UScalar.eq_of_val_eq (by simpa using h)

private lemma pd_ok_spec {α : Type} (x : α) : (ok x : Result α) ⦃ y => y = x ⦄ :=
  (WP.spec_ok _).2 rfl

private def pd_FillPost (rrc rrd rc rd sc sd rcc rcd : Slice Std.I32) (e : ℕ)
    (sendLen recvLen : Std.Usize) (r : pd_Out) : Prop :=
  ∃ r0, pd_Post rrc rrd rc rd sc sd rcc rcd e (r0, r.2) ∧
    (r0 = .Ok () → ∃ r₁ r₂, validate_partition_layout r.2.1 r.2.2.1 sendLen = ok r₁ ∧
        validate_partition_layout r.2.2.2.1 r.2.2.2.2 recvLen = ok r₂ ∧
        r.1 = (match r₁ with
          | .Err e => .Err e
          | .Ok _ => match r₂ with
            | .Err e => .Err e
            | .Ok _ => .Ok ())) ∧
    (∀ err, r0 = .Err err → r.1 = .Err err)

private lemma pd_fill_spec (rrc rrd rc rd : Slice Std.I32) (extra sendLen recvLen : Std.Usize)
    (sc sd rcc rcd : Slice Std.I32)
    (hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length) :
    fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd ⦃ r =>
      pd_FillPost rrc rrd rc rd sc sd rcc rcd extra.val sendLen recvLen r ⦄ := by
  have hloop := pd_scale_peers_loop_spec rrc rrd rc rd extra sc sd rcc rcd hlen
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hlen
  unfold fill_scaled_payload_layout scale_peers
  simp only [(pd_len_eq rrd rrc).2 h1, (pd_len_eq rc rrc).2 h2, (pd_len_eq rd rrc).2 h3,
    (pd_len_eq sc rrc).2 h4, (pd_len_eq sd rrc).2 h5, (pd_len_eq rcc rrc).2 h6,
    (pd_len_eq rcd rrc).2 h7, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
  apply WP.spec_bind hloop
  rintro ⟨r0, a, b, c, d⟩ hpost
  cases r0 with
  | Err err =>
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec err)
    rintro cf rfl
    apply WP.spec_bind
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        Unit (core.convert.FromSame SpatialRemapKernelError) err err rfl)
    rintro r1 rfl
    rw [WP.spec_ok]
    exact ⟨_, hpost, fun h => (by cases h), fun _ h => (by cases h; rfl)⟩
  | Ok u =>
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec u)
    rintro cf rfl
    obtain ⟨r₁, hr₁, -⟩ := validate_partition_layout_spec a b sendLen
    obtain ⟨r₂, hr₂, -⟩ := validate_partition_layout_spec c d recvLen
    dsimp only
    rw [hr₁]
    apply WP.spec_bind (pd_ok_spec r₁)
    intro x hx
    rw [hx]
    cases r₁ with
    | Err err =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec err)
      rintro cf rfl
      apply WP.spec_bind
        (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
          Unit (core.convert.FromSame SpatialRemapKernelError) err err rfl)
      rintro r1 rfl
      rw [WP.spec_ok]
      exact ⟨_, hpost, fun _ => ⟨_, _, hr₁, hr₂, rfl⟩, fun _ h => (by cases h)⟩
    | Ok v =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec v)
      rintro cf rfl
      dsimp only
      rw [hr₂]
      apply WP.spec_bind (pd_ok_spec r₂)
      intro y hy
      rw [hy]
      cases r₂ with
      | Err err =>
        apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec err)
        rintro cf rfl
        apply WP.spec_bind
          (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
            Unit (core.convert.FromSame SpatialRemapKernelError) err err rfl)
        rintro r1 rfl
        rw [WP.spec_ok]
        exact ⟨_, hpost, fun _ => ⟨_, _, hr₁, hr₂, rfl⟩, fun _ h => (by cases h)⟩
      | Ok w =>
        apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec w)
        rintro cf rfl
        rw [WP.spec_ok]
        exact ⟨_, hpost, fun _ => ⟨_, _, hr₁, hr₂, rfl⟩, fun _ h => (by cases h)⟩

private lemma pd_scaledPrefix_full (src old : List ℤ) (e n : ℕ) (hs : src.length = n)
    (ho : old.length = n) : scaledPrefix src old e n = src.map (· * (e : ℤ)) := by
  unfold scaledPrefix
  rw [List.take_of_length_le (by omega), List.drop_of_length_le (by omega), List.append_nil]

theorem fill_scaled_payload_layout_length_mismatch (rrc rrd rc rd : Slice Std.I32)
    (extra sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (h : ¬ (rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)) :
    fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
      ok (.Err .StructuralInconsistency, sc, sd, rcc, rcd) := by
  unfold fill_scaled_payload_layout
  simp only [bne_iff_ne, ne_eq]
  split_ifs with e1 e2 e3 e4 e5 e6 e7 <;> try rfl
  exact absurd ⟨(pd_len_eq _ _).1 e1, (pd_len_eq _ _).1 e2, (pd_len_eq _ _).1 e3,
    (pd_len_eq _ _).1 e4, (pd_len_eq _ _).1 e5, (pd_len_eq _ _).1 e6, (pd_len_eq _ _).1 e7⟩ h

theorem fill_scaled_payload_layout_peer_failure (rrc rrd rc rd : Slice Std.I32)
    (extra sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)
    (k : ℕ) (hk : k < rrc.length) (err : SpatialRemapKernelError) (sent : Bool)
    (hfail : peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val k =
      some (err, sent))
    (hbefore : ∀ p < k, peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p =
      none) :
    ∃ sc' sd' rcc' rcd',
      fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
        ok (.Err err, sc', sd', rcc', rcd') ∧
      ivals sc' = scaledPrefix (ivals rrc) (ivals sc) extra.val (if sent then k + 1 else k) ∧
      ivals sd' = scaledPrefix (ivals rrd) (ivals sd) extra.val (if sent then k + 1 else k) ∧
      ivals rcc' = scaledPrefix (ivals rc) (ivals rcc) extra.val k ∧
      ivals rcd' = scaledPrefix (ivals rd) (ivals rcd) extra.val k := by
  obtain ⟨⟨r, a, b, c, d⟩, hr, r0, hpost, -, herr⟩ :=
    pd_wp_spec_to_exists (pd_fill_spec rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd hlen)
  obtain ⟨k', -, hnone', -, hpart⟩ := hpost
  have hkk : k' = k := by
    rcases lt_trichotomy k' k with h | h | h
    · obtain ⟨_, _, hf', -⟩ := hpart (by omega)
      rw [hbefore k' h] at hf'
      cases hf'
    · exact h
    · rw [hnone' k h] at hfail
      cases hfail
  subst hkk
  obtain ⟨err', sent', hf', hr0, hA, hB, hC, hD⟩ := hpart hk
  rw [hfail] at hf'
  cases hf'
  have hre : r = .Err err := herr _ hr0
  exact ⟨a, b, c, d, by rw [hr, hre], hA, hB, hC, hD⟩

theorem fill_scaled_payload_layout_scaled (rrc rrd rc rd : Slice Std.I32)
    (extra sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length)
    (hall : ∀ p < rrc.length,
      peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p = none) :
    ∃ r sc' sd' rcc' rcd',
      fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
        ok (r, sc', sd', rcc', rcd') ∧
      ivals sc' = (ivals rrc).map (· * (extra.val : ℤ)) ∧
      ivals sd' = (ivals rrd).map (· * (extra.val : ℤ)) ∧
      ivals rcc' = (ivals rc).map (· * (extra.val : ℤ)) ∧
      ivals rcd' = (ivals rd).map (· * (extra.val : ℤ)) ∧
      ∃ r₁ r₂, validate_partition_layout sc' sd' sendLen = ok r₁ ∧
        validate_partition_layout rcc' rcd' recvLen = ok r₂ ∧
        r = (match r₁ with
          | .Err e => .Err e
          | .Ok _ => match r₂ with
            | .Err e => .Err e
            | .Ok _ => .Ok ()) := by
  obtain ⟨⟨r, a, b, c, d⟩, hr, r0, hpost, hok, -⟩ :=
    pd_wp_spec_to_exists (pd_fill_spec rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd hlen)
  obtain ⟨k', hk', -, hfull, hpart⟩ := hpost
  have hkn : k' = rrc.length := by
    by_contra hne
    obtain ⟨_, _, hf', -⟩ := hpart (by omega)
    rw [hall k' (by omega)] at hf'
    cases hf'
  obtain ⟨hr0, hA, hB, hC, hD⟩ := hfull hkn
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hlen
  have hl : ∀ s : Slice Std.I32, s.length = rrc.length → (ivals s).length = rrc.length :=
    fun s hs => by rw [pd_ivals_length, hs]
  obtain ⟨r₁, r₂, hr₁, hr₂, hrr⟩ := hok hr0
  exact ⟨r, a, b, c, d, hr,
    by rw [hA, pd_scaledPrefix_full _ _ _ _ (hl rrc rfl) (hl sc h4)],
    by rw [hB, pd_scaledPrefix_full _ _ _ _ (hl rrd h1) (hl sd h5)],
    by rw [hC, pd_scaledPrefix_full _ _ _ _ (hl rc h2) (hl rcc h6)],
    by rw [hD, pd_scaledPrefix_full _ _ _ _ (hl rd h3) (hl rcd h7)],
    r₁, r₂, hr₁, hr₂, hrr⟩

private lemma pd_bne_true {α : Type} (s : Slice α) (c : Std.Usize) (h : s.length ≠ c.val) :
    (Slice.len s != c) = true := by
  rw [bne_iff_ne]
  intro h'
  exact h (by simpa using congrArg UScalar.val h')

private lemma pd_bne_false {α : Type} (s : Slice α) (c : Std.Usize) (h : s.length = c.val) :
    (Slice.len s != c) = false := by
  have : Slice.len s = c := UScalar.eq_of_val_eq (by simpa using h)
  rw [this, bne_self_eq_false]

theorem validate_payload_layout_spec (rrc rrd rc rd : Slice Std.I32)
    (rel ssl dsl extra esz cs : Std.Usize) :
    ∃ r, validate_payload_layout rrc rrd rc rd rel ssl dsl extra esz cs = ok r ∧
      (esz.val = 0 → r = .Err .UnsupportedDatatype) ∧
      (esz.val ≠ 0 → ¬ (rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
          rrd.length = cs.val ∧ rel = dsl) → r = .Err .StructuralInconsistency) ∧
      (esz.val ≠ 0 → rc.length = cs.val → rd.length = cs.val → rrc.length = cs.val →
        rrd.length = cs.val → rel = dsl →
        (∀ e, validate_partition_layout rc rd rel = ok (.Err e) → r = .Err e) ∧
        (validate_partition_layout rc rd rel = ok (.Ok rel) →
          ∀ e, validate_partition_layout rrc rrd ssl = ok (.Err e) → r = .Err e) ∧
        (validate_partition_layout rc rd rel = ok (.Ok rel) →
          validate_partition_layout rrc rrd ssl = ok (.Ok ssl) →
          ((ssl.val * extra.val ≤ Usize.max ∧ dsl.val * extra.val ≤ Usize.max ∧
              ssl.val * extra.val * esz.val ≤ Usize.max ∧
              dsl.val * extra.val * esz.val ≤ Usize.max) →
            ∃ s d : Std.Usize, r = .Ok (s, d) ∧ s.val = ssl.val * extra.val ∧
              d.val = dsl.val * extra.val) ∧
          (¬ (ssl.val * extra.val ≤ Usize.max ∧ dsl.val * extra.val ≤ Usize.max ∧
              ssl.val * extra.val * esz.val ≤ Usize.max ∧
              dsl.val * extra.val * esz.val ≤ Usize.max) →
            r = .Err .SizeOverflow))) := by
  apply pd_wp_spec_to_exists
  unfold validate_payload_layout
  by_cases hz : esz = 0#usize
  · simp only [hz, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨fun _ => rfl, fun h => absurd (by simp) h, fun h => absurd (by simp) h⟩
  have hz' : esz.val ≠ 0 := fun h => hz (UScalar.eq_of_val_eq (by simpa using h))
  simp only [hz, ↓reduceIte]
  by_cases e1 : rc.length = cs.val
  swap
  · simp only [pd_bne_true _ _ e1, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨fun h => absurd h hz', fun _ _ => rfl, fun _ h => absurd h e1⟩
  simp only [pd_bne_false _ _ e1, Bool.false_eq_true, ↓reduceIte]
  by_cases e2 : rd.length = cs.val
  swap
  · simp only [pd_bne_true _ _ e2, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨fun h => absurd h hz', fun _ _ => rfl, fun _ _ h => absurd h e2⟩
  simp only [pd_bne_false _ _ e2, Bool.false_eq_true, ↓reduceIte]
  by_cases e3 : rrc.length = cs.val
  swap
  · simp only [pd_bne_true _ _ e3, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨fun h => absurd h hz', fun _ _ => rfl, fun _ _ _ h => absurd h e3⟩
  simp only [pd_bne_false _ _ e3, Bool.false_eq_true, ↓reduceIte]
  by_cases e4 : rrd.length = cs.val
  swap
  · simp only [pd_bne_true _ _ e4, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨fun h => absurd h hz', fun _ _ => rfl, fun _ _ _ _ h => absurd h e4⟩
  simp only [pd_bne_false _ _ e4, Bool.false_eq_true, ↓reduceIte]
  by_cases e5 : rel = dsl
  swap
  · have : (rel != dsl) = true := bne_iff_ne.2 e5
    simp only [this, ↓reduceIte]
    rw [WP.spec_ok]
    exact ⟨fun h => absurd h hz', fun _ _ => rfl, fun _ _ _ _ _ h => absurd h e5⟩
  subst e5
  simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
  have hstr : rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
      rrd.length = cs.val ∧ True := ⟨e1, e2, e3, e4, trivial⟩
  obtain ⟨r1, hr1, -⟩ := validate_partition_layout_spec rc rd rel
  obtain ⟨r2, hr2, -⟩ := validate_partition_layout_spec rrc rrd ssl
  apply WP.spec_bind (show validate_partition_layout rc rd rel ⦃ x => x = r1 ⦄ by
    rw [hr1]; exact pd_ok_spec r1)
  intro x hx
  rw [hx]
  cases r1 with
  | Err err =>
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec err)
    rintro cf rfl
    apply WP.spec_mono
      (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
        (Std.Usize × Std.Usize) (core.convert.FromSame SpatialRemapKernelError) err err rfl)
    rintro r rfl
    refine ⟨fun h => absurd h hz', fun _ h => absurd hstr h, fun _ _ _ _ _ _ => ⟨?_, ?_, ?_⟩⟩
    · intro e he
      rw [hr1] at he
      cases Result.ok_injective he
      rfl
    · intro he
      rw [hr1] at he
      cases Result.ok_injective he
    · intro he
      rw [hr1] at he
      cases Result.ok_injective he
  | Ok v =>
    have hv : v = rel := validate_partition_layout_ok_eq rc rd rel v hr1
    subst hv
    apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec v)
    rintro cf rfl
    dsimp only
    apply WP.spec_bind (show validate_partition_layout rrc rrd ssl ⦃ x => x = r2 ⦄ by
      rw [hr2]; exact pd_ok_spec r2)
    intro y hy
    rw [hy]
    cases r2 with
    | Err err =>
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Err.spec err)
      rintro cf rfl
      apply WP.spec_mono
        (core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual_Err.spec
          (Std.Usize × Std.Usize) (core.convert.FromSame SpatialRemapKernelError) err err rfl)
      rintro r rfl
      refine ⟨fun h => absurd h hz', fun _ h => absurd hstr h, fun _ _ _ _ _ _ => ⟨?_, ?_, ?_⟩⟩
      · intro e he
        rw [hr1] at he
        cases Result.ok_injective he
      · intro _ e he
        rw [hr2] at he
        cases Result.ok_injective he
        rfl
      · intro _ he
        rw [hr2] at he
        cases Result.ok_injective he
    | Ok w =>
      have hw : w = ssl := validate_partition_layout_ok_eq rrc rrd ssl w hr2
      subst hw
      apply WP.spec_bind (core.result.Result.Insts.CoreOpsTry.branch_Ok.spec w)
      rintro cf rfl
      dsimp only
      have hbase : ∀ r : core.result.Result (Std.Usize × Std.Usize) SpatialRemapKernelError,
          ((w.val * extra.val ≤ Usize.max ∧ v.val * extra.val ≤ Usize.max ∧
              w.val * extra.val * esz.val ≤ Usize.max ∧
              v.val * extra.val * esz.val ≤ Usize.max) →
            ∃ s d : Std.Usize, r = .Ok (s, d) ∧ s.val = w.val * extra.val ∧
              d.val = v.val * extra.val) →
          (¬ (w.val * extra.val ≤ Usize.max ∧ v.val * extra.val ≤ Usize.max ∧
              w.val * extra.val * esz.val ≤ Usize.max ∧
              v.val * extra.val * esz.val ≤ Usize.max) →
            r = .Err .SizeOverflow) →
          ((esz.val = 0 → r = .Err .UnsupportedDatatype) ∧
          (esz.val ≠ 0 → ¬ (rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
              rrd.length = cs.val ∧ True) → r = .Err .StructuralInconsistency) ∧
          (esz.val ≠ 0 → rc.length = cs.val → rd.length = cs.val → rrc.length = cs.val →
            rrd.length = cs.val → True →
            (∀ e, validate_partition_layout rc rd v = ok (.Err e) → r = .Err e) ∧
            (validate_partition_layout rc rd v = ok (.Ok v) →
              ∀ e, validate_partition_layout rrc rrd w = ok (.Err e) → r = .Err e) ∧
            (validate_partition_layout rc rd v = ok (.Ok v) →
              validate_partition_layout rrc rrd w = ok (.Ok w) →
              ((w.val * extra.val ≤ Usize.max ∧ v.val * extra.val ≤ Usize.max ∧
                  w.val * extra.val * esz.val ≤ Usize.max ∧
                  v.val * extra.val * esz.val ≤ Usize.max) →
                ∃ s d : Std.Usize, r = .Ok (s, d) ∧ s.val = w.val * extra.val ∧
                  d.val = v.val * extra.val) ∧
              (¬ (w.val * extra.val ≤ Usize.max ∧ v.val * extra.val ≤ Usize.max ∧
                  w.val * extra.val * esz.val ≤ Usize.max ∧
                  v.val * extra.val * esz.val ≤ Usize.max) →
                r = .Err .SizeOverflow)))) := by
        intro r hA hB
        refine ⟨fun h => absurd h hz', fun _ h => absurd hstr h, fun _ _ _ _ _ _ => ⟨?_, ?_, ?_⟩⟩
        · intro e he
          rw [hr1] at he
          cases Result.ok_injective he
        · intro _ e he
          rw [hr2] at he
          cases Result.ok_injective he
        · exact fun _ _ => ⟨hA, hB⟩
      apply WP.spec_bind (pd_lift_spec _)
      rintro o rfl
      have hm1 := Usize.checked_mul_bv_spec w extra
      cases hc1 : Usize.checked_mul w extra with
      | none =>
        rw [hc1] at hm1
        rw [WP.spec_ok]
        exact hbase _ (fun h => absurd h.1 (by omega)) (fun _ => rfl)
      | some s =>
        rw [hc1] at hm1
        obtain ⟨hs1, hs2, -⟩ := hm1
        apply WP.spec_bind (pd_lift_spec _)
        rintro o rfl
        have hm2 := Usize.checked_mul_bv_spec v extra
        cases hc2 : Usize.checked_mul v extra with
        | none =>
          rw [hc2] at hm2
          rw [WP.spec_ok]
          exact hbase _ (fun h => absurd h.2.1 (by omega)) (fun _ => rfl)
        | some d =>
          rw [hc2] at hm2
          obtain ⟨hd1, hd2, -⟩ := hm2
          apply WP.spec_bind (pd_lift_spec _)
          rintro o rfl
          have hm3 := Usize.checked_mul_bv_spec s esz
          cases hc3 : Usize.checked_mul s esz with
          | none =>
            rw [hc3] at hm3
            simp only [core.option.Option.is_some, Option.isSome_none, Bool.false_eq_true,
              ↓reduceIte]
            rw [WP.spec_ok]
            rw [hs2] at hm3
            exact hbase _ (fun h => absurd h.2.2.1 (by omega)) (fun _ => rfl)
          | some t =>
            rw [hc3] at hm3
            obtain ⟨ht1, -, -⟩ := hm3
            simp only [core.option.Option.is_some, Option.isSome_some, ↓reduceIte]
            apply WP.spec_bind (pd_lift_spec _)
            rintro o rfl
            have hm4 := Usize.checked_mul_bv_spec d esz
            cases hc4 : Usize.checked_mul d esz with
            | none =>
              rw [hc4] at hm4
              simp only [Option.isSome_none, Bool.false_eq_true,
                ↓reduceIte]
              rw [WP.spec_ok]
              rw [hd2] at hm4
              exact hbase _ (fun h => absurd h.2.2.2 (by omega)) (fun _ => rfl)
            | some u =>
              rw [hc4] at hm4
              obtain ⟨hu1, -, -⟩ := hm4
              simp only [Option.isSome_some, ↓reduceIte]
              rw [WP.spec_ok]
              rw [hs2] at ht1
              rw [hd2] at hu1
              exact hbase _ (fun _ => ⟨s, d, rfl, hs2, hd2⟩)
                (fun h => absurd ⟨hs1, hd1, ht1, hu1⟩ h)

private lemma pd_vp_bound {n : ℕ} {cnt disp : ℕ → ℕ} {len : ℕ} (h : ValidPartition n cnt disp len)
    (p : ℕ) (hp : p < n) : disp p + cnt p ≤ len := by
  have mono : ∀ j, p + 1 + j ≤ n → disp (p + 1) ≤ disp (p + 1 + j) := by
    intro j
    induction j with
    | zero => intro _; exact le_rfl
    | succ j ih =>
      intro hj
      rw [← Nat.add_assoc, h.next (p + 1 + j) (by omega)]
      exact le_trans (ih (by omega)) (Nat.le_add_right _ _)
  have := mono (n - (p + 1)) (by omega)
  rw [show p + 1 + (n - (p + 1)) = n by omega, h.last, h.next p hp] at this
  exact this

private lemma pd_vp_scale {n : ℕ} {cnt disp : ℕ → ℕ} {len : ℕ} (h : ValidPartition n cnt disp len)
    (e : ℕ) (cnt' disp' : ℕ → ℕ) (len' : ℕ) (hc : ∀ p < n, cnt' p = cnt p * e)
    (hd : ∀ p ≤ n, disp' p = disp p * e) (hl : len' = len * e) :
    ValidPartition n cnt' disp' len' where
  first := by rw [hd 0 (Nat.zero_le _), h.first, Nat.zero_mul]
  next p hp := by rw [hd (p + 1) hp, hd p hp.le, hc p hp, h.next p hp, Nat.add_mul]
  last := by rw [hd n le_rfl, h.last, hl]

private lemma pd_map_get (l : List ℤ) (e : ℕ) (p : ℕ) (hp : p < l.length) :
    (l.map (· * (e : ℤ)))[p]! = l[p]! * e := by
  rw [getElem!_pos _ p (by simpa using hp), getElem!_pos l p hp, List.getElem_map]

private lemma pd_toNat_mul (x : ℤ) (e : ℕ) (hx : 0 ≤ x) : (x * e).toNat = x.toNat * e := by
  apply Int.ofNat_inj.1
  push_cast
  rw [Int.toNat_of_nonneg (mul_nonneg hx (by positivity)), Int.toNat_of_nonneg hx]

private lemma pd_scaleErr_none (x y e : ℕ) (hx : ((x * e : ℕ) : ℤ) ≤ I32.max)
    (hy : ((y * e : ℕ) : ℤ) ≤ I32.max) : scaleErr x y e = none := by
  have hU := pd_i32_max_le_usize
  have s1 : ¬ (Usize.max < x * e ∨ Usize.max < y * e) := by
    rintro (h | h) <;> have := (Nat.cast_lt (α := ℤ)).2 h <;> omega
  have s2 : ¬ (I32.max < ((x * e : ℕ) : ℤ) ∨ I32.max < ((y * e : ℕ) : ℤ)) := by omega
  simp only [scaleErr, s1, s2, ↓reduceIte]

private lemma pd_cast_toNat (x : ℤ) (e : ℕ) (hx : 0 ≤ x) : ((x.toNat * e : ℕ) : ℤ) = x * e := by
  push_cast
  rw [Int.toNat_of_nonneg hx]

private lemma pd_peer_none (a b c d : List ℤ) (e p : ℕ) (ha : 0 ≤ a[p]!) (hb : 0 ≤ b[p]!)
    (hc : 0 ≤ c[p]!) (hd : 0 ≤ d[p]!) (hA : a[p]! * e ≤ I32.max) (hB : b[p]! * e ≤ I32.max)
    (hC : c[p]! * e ≤ I32.max) (hD : d[p]! * e ≤ I32.max) :
    peerFailure a b c d e p = none := by
  have h1 : ¬ (a[p]! < 0 ∨ b[p]! < 0 ∨ c[p]! < 0 ∨ d[p]! < 0) := by omega
  unfold peerFailure
  rw [pd_scaleErr_none _ _ _ (by rw [pd_cast_toNat _ _ ha]; exact hA)
      (by rw [pd_cast_toNat _ _ hb]; exact hB),
    pd_scaleErr_none _ _ _ (by rw [pd_cast_toNat _ _ hc]; exact hC)
      (by rw [pd_cast_toNat _ _ hd]; exact hD)]
  simp only [h1, ↓reduceIte]

private lemma pd_peer_mpi (a b c d : List ℤ) (e p : ℕ) (ha : 0 ≤ a[p]!) (hb : 0 ≤ b[p]!)
    (hc : 0 ≤ c[p]!) (hd : 0 ≤ d[p]!) (hA : (a[p]!).toNat * e ≤ Usize.max)
    (hB : (b[p]!).toNat * e ≤ Usize.max) (hC : (c[p]!).toNat * e ≤ Usize.max)
    (hD : (d[p]!).toNat * e ≤ Usize.max)
    (hnot : ¬ (a[p]! * e ≤ I32.max ∧ b[p]! * e ≤ I32.max ∧ c[p]! * e ≤ I32.max ∧
      d[p]! * e ≤ I32.max)) :
    ∃ sent, peerFailure a b c d e p = some (.MpiCountOverflow, sent) := by
  have h1 : ¬ (a[p]! < 0 ∨ b[p]! < 0 ∨ c[p]! < 0 ∨ d[p]! < 0) := by omega
  have sab : ¬ (Usize.max < (a[p]!).toNat * e ∨ Usize.max < (b[p]!).toNat * e) := by omega
  have scd : ¬ (Usize.max < (c[p]!).toNat * e ∨ Usize.max < (d[p]!).toNat * e) := by omega
  have ka := pd_cast_toNat _ e ha
  have kb := pd_cast_toNat _ e hb
  have kc := pd_cast_toNat _ e hc
  have kd := pd_cast_toNat _ e hd
  unfold peerFailure scaleErr
  by_cases hab : a[p]! * e ≤ I32.max ∧ b[p]! * e ≤ I32.max
  · have tab : ¬ (I32.max < (((a[p]!).toNat * e : ℕ) : ℤ) ∨
        I32.max < (((b[p]!).toNat * e : ℕ) : ℤ)) := by rw [ka, kb]; omega
    have tcd : I32.max < (((c[p]!).toNat * e : ℕ) : ℤ) ∨
        I32.max < (((d[p]!).toNat * e : ℕ) : ℤ) := by rw [kc, kd]; omega
    exact ⟨true, by simp only [h1, sab, tab, scd, tcd, ↓reduceIte]⟩
  · have tab : I32.max < (((a[p]!).toNat * e : ℕ) : ℤ) ∨
        I32.max < (((b[p]!).toNat * e : ℕ) : ℤ) := by rw [ka, kb]; omega
    exact ⟨false, by simp only [h1, sab, tab, ↓reduceIte]⟩

/-- After `validate_payload_layout` accepts, `fill_scaled_payload_layout` either reports
`MpiCountOverflow` for a scaled entry above `i32::MAX` or writes the scaled request
partitions, which are exact `ValidPartition`s of the payload send buffer
`[0, source_spatial_len * extra_count)` and receive buffer
`[0, destination_spatial_len * extra_count)`. -/
theorem payload_layout_refines_spec (rrc rrd rc rd : Slice Std.I32)
    (rel ssl dsl extra esz cs sendLen recvLen : Std.Usize) (sc sd rcc rcd : Slice Std.I32)
    (hv : validate_payload_layout rrc rrd rc rd rel ssl dsl extra esz cs =
      ok (.Ok (sendLen, recvLen)))
    (hout : sc.length = cs.val ∧ sd.length = cs.val ∧ rcc.length = cs.val ∧
      rcd.length = cs.val) :
    esz.val ≠ 0 ∧ sendLen.val = ssl.val * extra.val ∧ recvLen.val = dsl.val * extra.val ∧
      sendLen.val * esz.val ≤ Usize.max ∧ recvLen.val * esz.val ≤ Usize.max ∧
      ∃ r sc' sd' rcc' rcd',
        fill_scaled_payload_layout rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd =
          ok (r, sc', sd', rcc', rcd') ∧
        ((∀ p < cs.val, (ivals rrc)[p]! * extra.val ≤ I32.max ∧
            (ivals rrd)[p]! * extra.val ≤ I32.max ∧ (ivals rc)[p]! * extra.val ≤ I32.max ∧
            (ivals rd)[p]! * extra.val ≤ I32.max) →
          r = .Ok () ∧
            ivals sc' = (ivals rrc).map (· * (extra.val : ℤ)) ∧
            ivals sd' = (ivals rrd).map (· * (extra.val : ℤ)) ∧
            ivals rcc' = (ivals rc).map (· * (extra.val : ℤ)) ∧
            ivals rcd' = (ivals rd).map (· * (extra.val : ℤ)) ∧
            ValidPartition cs.val (fun p => ((ivals sc')[p]!).toNat)
              (sentinelDisp (ivals sd') cs.val sendLen.val) sendLen.val ∧
            ValidPartition cs.val (fun p => ((ivals rcc')[p]!).toNat)
              (sentinelDisp (ivals rcd') cs.val recvLen.val) recvLen.val) ∧
        (¬ (∀ p < cs.val, (ivals rrc)[p]! * extra.val ≤ I32.max ∧
            (ivals rrd)[p]! * extra.val ≤ I32.max ∧ (ivals rc)[p]! * extra.val ≤ I32.max ∧
            (ivals rd)[p]! * extra.val ≤ I32.max) →
          r = .Err .MpiCountOverflow) := by
  obtain ⟨r, hr, hP1, hP2, hP3⟩ := validate_payload_layout_spec rrc rrd rc rd rel ssl dsl extra esz cs
  rw [hv] at hr
  have hr' := Result.ok_injective hr
  subst hr'
  have hz : esz.val ≠ 0 := fun h => by cases hP1 h
  have hs : rc.length = cs.val ∧ rd.length = cs.val ∧ rrc.length = cs.val ∧
      rrd.length = cs.val ∧ rel = dsl := by
    by_contra h
    cases hP2 hz h
  obtain ⟨e1, e2, e3, e4, e5⟩ := hs
  obtain ⟨hA, hB, hC⟩ := hP3 hz e1 e2 e3 e4 e5
  have hr1 : validate_partition_layout rc rd rel = ok (.Ok rel) := by
    obtain ⟨r1, hr1, -⟩ := validate_partition_layout_spec rc rd rel
    cases r1 with
    | Err e => cases hA e hr1
    | Ok v => rw [hr1, validate_partition_layout_ok_eq rc rd rel v hr1]
  have hr2 : validate_partition_layout rrc rrd ssl = ok (.Ok ssl) := by
    obtain ⟨r2, hr2, -⟩ := validate_partition_layout_spec rrc rrd ssl
    cases r2 with
    | Err e => cases hB hr1 e hr2
    | Ok v => rw [hr2, validate_partition_layout_ok_eq rrc rrd ssl v hr2]
  obtain ⟨hC1, hC2⟩ := hC hr1 hr2
  have hb : ssl.val * extra.val ≤ Usize.max ∧ dsl.val * extra.val ≤ Usize.max ∧
      ssl.val * extra.val * esz.val ≤ Usize.max ∧ dsl.val * extra.val * esz.val ≤ Usize.max := by
    by_contra h
    cases hC2 h
  obtain ⟨s, d, hsd, hs, hd⟩ := hC1 hb
  simp only [core.result.Result.Ok.injEq, Prod.mk.injEq] at hsd
  obtain ⟨rfl, rfl⟩ := hsd
  refine ⟨hz, hs, hd, by rw [hs]; exact hb.2.2.1, by rw [hd]; exact hb.2.2.2, ?_⟩
  subst e5
  obtain ⟨-, hnn1, hvp1⟩ := (validate_partition_layout_iff_validPartition rc rd rel).1 hr1
  obtain ⟨-, hnn2, hvp2⟩ := (validate_partition_layout_iff_validPartition rrc rrd ssl).1 hr2
  obtain ⟨o1, o2, o3, o4⟩ := hout
  have hlen : rrd.length = rrc.length ∧ rc.length = rrc.length ∧ rd.length = rrc.length ∧
      sc.length = rrc.length ∧ sd.length = rrc.length ∧ rcc.length = rrc.length ∧
      rcd.length = rrc.length := by omega
  obtain ⟨⟨r', a', b', c', d'⟩, hfill, -⟩ :=
    pd_wp_spec_to_exists (pd_fill_spec rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd hlen)
  have hn1 : ∀ p < cs.val, 0 ≤ (ivals rc)[p]! ∧ 0 ≤ (ivals rd)[p]! :=
    fun p hp => hnn1 p (by omega)
  have hn2 : ∀ p < cs.val, 0 ≤ (ivals rrc)[p]! ∧ 0 ≤ (ivals rrd)[p]! :=
    fun p hp => hnn2 p (by omega)
  rw [e1] at hvp1
  rw [e3] at hvp2
  refine ⟨r', a', b', c', d', hfill, ?_, ?_⟩
  · intro hall
    have hnone : ∀ p < rrc.length,
        peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p = none := by
      intro p hp
      obtain ⟨q1, q2, q3, q4⟩ := hall p (by omega)
      exact pd_peer_none _ _ _ _ _ _ (hn2 p (by omega)).1 (hn2 p (by omega)).2
        (hn1 p (by omega)).1 (hn1 p (by omega)).2 q1 q2 q3 q4
    obtain ⟨r'', a'', b'', c'', d'', hf2, hA', hB', hC', hD', r₁, r₂, hr₁, hr₂, hrr⟩ :=
      fill_scaled_payload_layout_scaled rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd hlen hnone
    rw [hfill] at hf2
    have heq := Result.ok_injective hf2
    simp only [Prod.mk.injEq] at heq
    obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := heq
    have hla : a'.length = cs.val := by
      rw [← pd_ivals_length, hA', List.length_map, pd_ivals_length]; omega
    have hlb : b'.length = cs.val := by
      rw [← pd_ivals_length, hB', List.length_map, pd_ivals_length]; omega
    have hlc : c'.length = cs.val := by
      rw [← pd_ivals_length, hC', List.length_map, pd_ivals_length]; omega
    have hld : d'.length = cs.val := by
      rw [← pd_ivals_length, hD', List.length_map, pd_ivals_length]; omega
    have hgA : ∀ p < cs.val, (ivals a')[p]! = (ivals rrc)[p]! * extra.val := fun p hp => by
      rw [hA', pd_map_get _ _ _ (by rw [pd_ivals_length]; omega)]
    have hgB : ∀ p < cs.val, (ivals b')[p]! = (ivals rrd)[p]! * extra.val := fun p hp => by
      rw [hB', pd_map_get _ _ _ (by rw [pd_ivals_length]; omega)]
    have hgC : ∀ p < cs.val, (ivals c')[p]! = (ivals rc)[p]! * extra.val := fun p hp => by
      rw [hC', pd_map_get _ _ _ (by rw [pd_ivals_length]; omega)]
    have hgD : ∀ p < cs.val, (ivals d')[p]! = (ivals rd)[p]! * extra.val := fun p hp => by
      rw [hD', pd_map_get _ _ _ (by rw [pd_ivals_length]; omega)]
    have hvpS : ValidPartition cs.val (fun p => ((ivals a')[p]!).toNat)
        (sentinelDisp (ivals b') cs.val sendLen.val) sendLen.val := by
      refine pd_vp_scale hvp2 extra.val _ _ _ (fun p hp => ?_) (fun p hp => ?_) hs
      · rw [hgA p hp, pd_toNat_mul _ _ (hn2 p hp).1]
      · unfold sentinelDisp
        by_cases hpn : p < cs.val
        · simp only [hpn, ↓reduceIte]
          rw [hgB p hpn, pd_toNat_mul _ _ (hn2 p hpn).2]
        · simp only [hpn, ↓reduceIte]
          exact hs
    have hvpR : ValidPartition cs.val (fun p => ((ivals c')[p]!).toNat)
        (sentinelDisp (ivals d') cs.val recvLen.val) recvLen.val := by
      refine pd_vp_scale hvp1 extra.val _ _ _ (fun p hp => ?_) (fun p hp => ?_) hd
      · rw [hgC p hp, pd_toNat_mul _ _ (hn1 p hp).1]
      · unfold sentinelDisp
        by_cases hpn : p < cs.val
        · simp only [hpn, ↓reduceIte]
          rw [hgD p hpn, pd_toNat_mul _ _ (hn1 p hpn).2]
        · simp only [hpn, ↓reduceIte]
          exact hd
    have hvS : validate_partition_layout a' b' sendLen = ok (.Ok sendLen) := by
      apply (validate_partition_layout_iff_validPartition a' b' sendLen).2
      refine ⟨by omega, fun p hp => ?_, by rw [hla]; exact hvpS⟩
      rw [hgA p (by omega), hgB p (by omega)]
      exact ⟨mul_nonneg (hn2 p (by omega)).1 (by positivity),
        mul_nonneg (hn2 p (by omega)).2 (by positivity)⟩
    have hvR : validate_partition_layout c' d' recvLen = ok (.Ok recvLen) := by
      apply (validate_partition_layout_iff_validPartition c' d' recvLen).2
      refine ⟨by omega, fun p hp => ?_, by rw [hlc]; exact hvpR⟩
      rw [hgC p (by omega), hgD p (by omega)]
      exact ⟨mul_nonneg (hn1 p (by omega)).1 (by positivity),
        mul_nonneg (hn1 p (by omega)).2 (by positivity)⟩
    rw [hvS] at hr₁
    rw [hvR] at hr₂
    have h1 := Result.ok_injective hr₁
    have h2 := Result.ok_injective hr₂
    subst h1 h2
    exact ⟨hrr, hA', hB', hC', hD', hvpS, hvpR⟩
  · intro hnot
    classical
    have hex : ∃ k, k < cs.val ∧ ¬ ((ivals rrc)[k]! * extra.val ≤ I32.max ∧
        (ivals rrd)[k]! * extra.val ≤ I32.max ∧ (ivals rc)[k]! * extra.val ≤ I32.max ∧
        (ivals rd)[k]! * extra.val ≤ I32.max) := by
      by_contra hne
      exact hnot fun p hp => by
        by_contra hc
        exact hne ⟨p, hp, hc⟩
    obtain ⟨hk, hkc⟩ := Nat.find_spec hex
    have hmin := fun p (hp : p < Nat.find hex) => Nat.find_min hex hp
    have hbd : ∀ p < cs.val, ((ivals rrc)[p]!).toNat * extra.val ≤ Usize.max ∧
        ((ivals rrd)[p]!).toNat * extra.val ≤ Usize.max ∧
        ((ivals rc)[p]!).toNat * extra.val ≤ Usize.max ∧
        ((ivals rd)[p]!).toNat * extra.val ≤ Usize.max := by
      intro p hp
      have q2 := pd_vp_bound hvp2 p hp
      have q1 := pd_vp_bound hvp1 p hp
      simp only [sentinelDisp, hp, ↓reduceIte] at q1 q2
      exact ⟨le_trans (Nat.mul_le_mul_right _ (by omega)) hb.1,
        le_trans (Nat.mul_le_mul_right _ (by omega)) hb.1,
        le_trans (Nat.mul_le_mul_right _ (by omega)) hb.2.1,
        le_trans (Nat.mul_le_mul_right _ (by omega)) hb.2.1⟩
    obtain ⟨sent, hfk⟩ := pd_peer_mpi _ _ _ _ _ _ (hn2 _ hk).1 (hn2 _ hk).2 (hn1 _ hk).1
      (hn1 _ hk).2 (hbd _ hk).1 (hbd _ hk).2.1 (hbd _ hk).2.2.1 (hbd _ hk).2.2.2 hkc
    have hbefore : ∀ p < Nat.find hex,
        peerFailure (ivals rrc) (ivals rrd) (ivals rc) (ivals rd) extra.val p = none := by
      intro p hp
      have hpc : p < cs.val := by omega
      have hcond := hmin p hp
      simp only [hpc, true_and, not_not] at hcond
      obtain ⟨q1, q2, q3, q4⟩ := hcond
      exact pd_peer_none _ _ _ _ _ _ (hn2 p hpc).1 (hn2 p hpc).2 (hn1 p hpc).1 (hn1 p hpc).2
        q1 q2 q3 q4
    obtain ⟨a'', b'', c'', d'', hf2, -⟩ :=
      fill_scaled_payload_layout_peer_failure rrc rrd rc rd extra sendLen recvLen sc sd rcc rcd hlen
        (Nat.find hex) (by omega) _ sent hfk hbefore
    rw [hfill] at hf2
    have heq := Result.ok_injective hf2
    simp only [Prod.mk.injEq] at heq
    exact heq.1

end PencilSpec.Impl.SpatialRemapKernelRefinement
