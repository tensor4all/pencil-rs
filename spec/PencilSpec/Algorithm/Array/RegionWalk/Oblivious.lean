import PencilSpec.Algorithm.Array.RegionWalk.Core

/-! Three-dimensional payload tiles and cache-oblivious traversals visit the slots of the region
walk. -/
namespace PencilSpec.Algorithm.Array.RegionWalk.Oblivious

open ArrayLayout Transpose.LayoutAndLocal TransposeBuffer TransposeDistributed TransposeExchange

open Finset
open RegionWalk.Core

/-! ## Three-dimensional payload tiles (historical strip model) -/
section Tiles

variable {L : Layout 3} {r : Region 3} {width : ℕ}

/-- A valid strip and a lane in that strip determine one coordinate, including when the last strip
is shorter than `width`. -/
theorem strip_unique (hw : 0 < width) (z extent : ℕ) (hz : z < extent) :
    ∃! pair : ℕ × ℕ, pair.1 * width + pair.2 = z ∧
      pair.2 < min width (extent - pair.1 * width) := by
  have eq := Nat.div_add_mod' z width
  refine ⟨(z / width, z % width), ⟨eq, lt_min (Nat.mod_lt z hw) (by dsimp; omega)⟩, ?_⟩
  rintro ⟨tile, lane⟩ ⟨e, h⟩
  have hl : lane < width := (lt_min_iff.mp h).1
  dsimp at e ⊢
  rw [← e, Nat.mul_comm tile, Nat.mul_add_div hw, Nat.div_eq_of_lt hl,
    Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hl, Nat.add_zero]

private lemma walk3d_offsets {L : Layout 3} {r : Region 3} (h : Preflight L r)
    {x y z : ℕ} (hx : x < r.ext 0) (hy : y < r.ext 1) (hz : z < r.ext 2) :
    let p := z * r.ext 1 + y
    let st := L.off r.lo + x * L.stride 0 + y * L.stride 1 + z * L.stride 2
    let sl := p * r.ext 0 + x
    p < (regionWalk L r).outerLen ∧ sl < r.size ∧
      ((regionWalk L r).cursorAt p).offset + x * L.stride 0 = st ∧
      payloadCopy (regionWalk L r) true p x = (st, sl) ∧
      payloadCopy (regionWalk L r) false p x = (sl, st) := by
  intro p st sl
  have hp : p < (regionWalk L r).outerLen := by
    rw [Walk.outerLen, Fin.prod_univ_two]
    change z * r.ext 1 + y < r.ext 1 * r.ext 2
    have := Nat.mul_le_mul_right (r.ext 1) (Nat.succ_le_of_lt hz)
    rw [Nat.succ_mul] at this; rw [Nat.mul_comm (r.ext 1)]; omega
  have coord := (regionWalk L r).cursorAt_counter p hp
  have cy : ((regionWalk L r).cursorAt p).counter 0 = y := by
    rw [coord]; change (z * r.ext 1 + y) % r.ext 1 = y
    rw [Nat.mul_comm z, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hy]
  have cz : ((regionWalk L r).cursorAt p).counter 1 = z := by
    rw [coord]; change ((z * r.ext 1 + y) / r.ext 1) % r.ext 2 = z
    rw [Nat.mul_comm z, Nat.mul_add_div (h.ext_pos 1), Nat.div_eq_of_lt hy,
      Nat.add_zero, Nat.mod_eq_of_lt hz]
  have hoff : ((regionWalk L r).cursorAt p).offset + x * L.stride 0 = st := by
    rw [((regionWalk L r).cursorAt_spec p hp).2.2, Fin.sum_univ_two, cy, cz]
    change L.off r.lo + (y * L.stride 1 + z * L.stride 2) + x * L.stride 0 = st; omega
  refine ⟨hp, slot_lt L p x hp hx, hoff, ?_, ?_⟩ <;>
    simp only [payloadCopy, runIndex_eq, payloadStart_eq, Bool.false_eq_true, ↓reduceIte] <;>
    rw [show (regionWalk L r).runStride = L.stride 0 from rfl, hoff] <;> rfl

/-- A tile visits run `z * extent[1] + y`. Its computed storage index and payload index are
exactly those of the original walk in both directions. -/
theorem strip_offsets (h : Preflight L r) (unit : L.stride 2 = 1)
    (tile lane y x : ℕ) (clip : lane < min width (r.ext 2 - tile * width))
    (hy : y < r.ext 1) (hx : x < r.ext 0) :
    let z := tile * width + lane
    let p := z * r.ext 1 + y
    let slot := p * r.ext 0 + x
    let storage := L.off r.lo + y * L.stride 1 + x * L.stride 0 + z
    slot < r.size ∧ payloadCopy (regionWalk L r) true p x = (storage, slot) ∧
      payloadCopy (regionWalk L r) false p x = (slot, storage) := by
  intro z p slot storage
  have hz : z < r.ext 2 := by have := (lt_min_iff.mp clip).2; unfold z; omega
  obtain ⟨-, hsl, -, hp1, hp2⟩ := walk3d_offsets h hx hy hz
  have hst : L.off r.lo + x * L.stride 0 + y * L.stride 1 + z * L.stride 2 = storage := by
    rw [unit, Nat.mul_one]; unfold storage; omega
  exact ⟨hsl, hst ▸ hp1, hst ▸ hp2⟩

/-- Inverse of the flattened `(z,y,x)` index. Together with `strip_unique` this supplies the
unique tile visit for every slot. -/
theorem strip_decode (h : Preflight L r) (k : ℕ) (hk : k < r.size) :
    let p := k / r.ext 0
    p / r.ext 1 < r.ext 2 ∧ p % r.ext 1 < r.ext 1 ∧ k % r.ext 0 < r.ext 0 ∧
    (p / r.ext 1 * r.ext 1 + p % r.ext 1) * r.ext 0 + k % r.ext 0 = k := by
  intro p
  obtain ⟨hp, hx, eq⟩ := slot_run h k hk
  rw [Walk.outerLen, Fin.prod_univ_two] at hp
  change p < r.ext 1 * r.ext 2 at hp
  rw [Nat.div_add_mod' p, Nat.div_lt_iff_lt_mul (h.ext_pos 1), Nat.mul_comm (r.ext 2)]
  exact ⟨hp, Nat.mod_lt _ (h.ext_pos 1), hx, eq⟩

end Tiles

/-! ## Cache-oblivious 2D divide-and-conquer region transfers -/
section Oblivious2D

/-- Row-major coordinate list of the rectangle `[r0, r0 + dr) × [c0, c0 + dc)`. -/
def rectCoords (r0 dr c0 dc : ℕ) : List (ℕ × ℕ) :=
  (List.range dr).flatMap fun i => (List.range dc).map fun j => (r0 + i, c0 + j)

/-- Exact recursive visitation order of `copy_2d_oblivious_with` (`RECURSION_BASE = 16`). -/
def obliviousVisit (r0 dr c0 dc : ℕ) : List (ℕ × ℕ) :=
  if dr ≤ 16 ∧ dc ≤ 16 then
    rectCoords r0 dr c0 dc
  else if dr ≥ dc then
    let mid := dr / 2
    obliviousVisit r0 mid c0 dc ++ obliviousVisit (r0 + mid) (dr - mid) c0 dc
  else
    let mid := dc / 2
    obliviousVisit r0 dr c0 mid ++ obliviousVisit r0 dr (c0 + mid) (dc - mid)
termination_by dr + dc
decreasing_by all_goals omega

/-- Exact `(src_offset, dst_offset)` formula evaluated for each `(r, c)` in the base case of
`copy_2d_oblivious_with` for a `Strided2d` descriptor. -/
def strided2dOffsets (srcBase dstBase srcColStride dstRowStride r c : ℕ) : ℕ × ℕ :=
  (srcBase + r + c * srcColStride, dstBase + r * dstRowStride + c)

theorem rectCoords_row_split (r0 dr1 dr2 c0 dc : ℕ) :
    rectCoords r0 (dr1 + dr2) c0 dc =
      rectCoords r0 dr1 c0 dc ++ rectCoords (r0 + dr1) dr2 c0 dc := by
  unfold rectCoords
  rw [List.range_add (n := dr1) (m := dr2), List.flatMap_append, List.flatMap_map]
  simp only [← Nat.add_assoc]

theorem rectCoords_col_split_perm (r0 dr c0 dc1 dc2 : ℕ) :
    (rectCoords r0 dr c0 dc1 ++ rectCoords r0 dr (c0 + dc1) dc2).Perm
      (rectCoords r0 dr c0 (dc1 + dc2)) := by
  induction dr generalizing r0 with
  | zero => simp [rectCoords]
  | succ dr ih =>
    have h1 := rectCoords_row_split r0 1 dr c0 dc1
    have h2 := rectCoords_row_split r0 1 dr (c0 + dc1) dc2
    have h3 := rectCoords_row_split r0 1 dr c0 (dc1 + dc2)
    rw [Nat.add_comm 1 dr] at h1 h2 h3
    rw [h1, h2, h3]
    have hrow : rectCoords r0 1 c0 dc1 ++ rectCoords r0 1 (c0 + dc1) dc2 =
        rectCoords r0 1 c0 (dc1 + dc2) := by
      unfold rectCoords
      simp only [List.range_one, List.flatMap_cons, List.flatMap_nil, List.append_nil,
        Nat.add_zero, List.range_add (n := dc1) (m := dc2), List.map_append, List.map_map,
        Function.comp_def, ← Nat.add_assoc]
    have hswap :
        ((rectCoords r0 1 c0 dc1 ++ rectCoords (r0 + 1) dr c0 dc1) ++
          (rectCoords r0 1 (c0 + dc1) dc2 ++ rectCoords (r0 + 1) dr (c0 + dc1) dc2)).Perm
          ((rectCoords r0 1 c0 dc1 ++ rectCoords r0 1 (c0 + dc1) dc2) ++
            (rectCoords (r0 + 1) dr c0 dc1 ++ rectCoords (r0 + 1) dr (c0 + dc1) dc2)) := by
      simp only [List.append_assoc]
      refine List.Perm.append_left _ ?_
      rw [← List.append_assoc (rectCoords (r0 + 1) dr c0 dc1),
        ← List.append_assoc (rectCoords r0 1 (c0 + dc1) dc2)]
      exact List.Perm.append_right _ List.perm_append_comm
    rw [hrow] at hswap
    exact hswap.trans (List.Perm.append_left _ (ih (r0 + 1)))

/-- Full recursive completeness: `obliviousVisit` is a permutation of the row-major rectangle
`[r0, r0 + dr) × [c0, c0 + dc)`. -/
theorem obliviousVisit_perm (r0 dr c0 dc : ℕ) :
    (obliviousVisit r0 dr c0 dc).Perm (rectCoords r0 dr c0 dc) := by
  unfold obliviousVisit
  split_ifs with hbase hge
  · exact List.Perm.refl _
  · have h1 := obliviousVisit_perm r0 (dr / 2) c0 dc
    have h2 := obliviousVisit_perm (r0 + dr / 2) (dr - dr / 2) c0 dc
    have hsum : dr / 2 + (dr - dr / 2) = dr := by omega
    conv_rhs => rw [← hsum, rectCoords_row_split]
    exact h1.append h2
  · have h1 := obliviousVisit_perm r0 dr c0 (dc / 2)
    have h2 := obliviousVisit_perm r0 dr (c0 + dc / 2) (dc - dc / 2)
    have hsum : dc / 2 + (dc - dc / 2) = dc := by omega
    conv_rhs => rw [← hsum]
    exact (h1.append h2).trans (rectCoords_col_split_perm r0 dr c0 (dc / 2) (dc - dc / 2))
termination_by dr + dc
decreasing_by all_goals omega

theorem rectCoords_mem_iff (r0 dr c0 dc r c : ℕ) :
    (r, c) ∈ rectCoords r0 dr c0 dc ↔ r0 ≤ r ∧ r < r0 + dr ∧ c0 ≤ c ∧ c < c0 + dc := by
  unfold rectCoords
  simp only [List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨i, hi, j, hj, rfl, rfl⟩
    omega
  · intro ⟨hr1, hr2, hc1, hc2⟩
    exact ⟨r - r0, by omega, c - c0, by omega, by omega, by omega⟩

theorem rectCoords_nodup (r0 dr c0 dc : ℕ) : (rectCoords r0 dr c0 dc).Nodup := by
  induction dr generalizing r0 with
  | zero => simp [rectCoords]
  | succ dr ih =>
    have hsplit := rectCoords_row_split r0 1 dr c0 dc
    rw [Nat.add_comm 1 dr] at hsplit
    rw [hsplit, List.nodup_append]
    refine ⟨?_, ih (r0 + 1), ?_⟩
    · unfold rectCoords
      simp only [List.range_one, List.flatMap_cons, List.flatMap_nil, List.append_nil,
        Nat.add_zero]
      exact List.nodup_range.map (fun a b h => by
        have := (Prod.mk.inj h).2; omega)
    · intro p hp1 q hp2 heq
      subst heq
      rcases p with ⟨r, c⟩
      rw [rectCoords_mem_iff] at hp1 hp2
      omega

/-- Every coordinate in `[r0, r0 + dr) × [c0, c0 + dc)` is visited by `obliviousVisit`, and no
out-of-range coordinate is visited. -/
theorem obliviousVisit_mem_iff (r0 dr c0 dc r c : ℕ) :
    (r, c) ∈ obliviousVisit r0 dr c0 dc ↔ r0 ≤ r ∧ r < r0 + dr ∧ c0 ≤ c ∧ c < c0 + dc :=
  (obliviousVisit_perm r0 dr c0 dc).mem_iff.trans (rectCoords_mem_iff r0 dr c0 dc r c)

/-- `obliviousVisit` visits every coordinate at most once (no duplicate writes). -/
theorem obliviousVisit_nodup (r0 dr c0 dc : ℕ) : (obliviousVisit r0 dr c0 dc).Nodup :=
  (obliviousVisit_perm r0 dr c0 dc).nodup_iff.mpr (rectCoords_nodup r0 dr c0 dc)

/-- Recursive halving at `mid = lo + (hi - lo) / 2` partitions a non-singleton range `[lo, hi)`
into two strictly smaller, disjoint, exhaustive subranges. -/
theorem obliviousSplit_partition (lo hi : ℕ) (h : lo + 1 < hi) :
    let mid := lo + (hi - lo) / 2
    lo < mid ∧ mid < hi ∧
    ∀ i, (lo ≤ i ∧ i < hi) ↔ ((lo ≤ i ∧ i < mid) ∨ (mid ≤ i ∧ i < hi)) ∧
      ¬ ((lo ≤ i ∧ i < mid) ∧ (mid ≤ i ∧ i < hi)) := by
  intro mid
  have h1 : lo < mid := by unfold mid; omega
  have h2 : mid < hi := by unfold mid; omega
  refine ⟨h1, h2, fun i => ?_⟩
  omega

/-- 3D payload `copy_2d_oblivious_copy` with `stride[1] = 1` visits the exact same `(storage,
payload)` index pair as `payloadCopy (regionWalk L r)` in both packing (`true`) and unpacking
(`false`) directions. -/
theorem oblivious_payload_3d_stride1_offsets {L : Layout 3} {r : Region 3}
    (h : Preflight L r) (unit : L.stride 1 = 1)
    {x y z : ℕ} (hx : x < r.ext 0) (hy : y < r.ext 1) (hz : z < r.ext 2) :
    let p := z * r.ext 1 + y
    let plane := r.ext 0 * r.ext 1
    let pBase := z * plane
    let sBase := L.off r.lo + z * L.stride 2
    let srcPack := sBase + y + x * L.stride 0
    let dstPack := pBase + y * r.ext 0 + x
    let srcUnpack := pBase + x + y * r.ext 0
    let dstUnpack := sBase + x * L.stride 0 + y
    payloadCopy (regionWalk L r) true p x = (srcPack, dstPack) ∧
    payloadCopy (regionWalk L r) false p x = (srcUnpack, dstUnpack) := by
  intro p plane pBase sBase srcPack dstPack srcUnpack dstUnpack
  obtain ⟨-, -, -, hp1, hp2⟩ := walk3d_offsets h hx hy hz
  have hst : L.off r.lo + x * L.stride 0 + y * L.stride 1 + z * L.stride 2 = srcPack := by
    rw [unit, Nat.mul_one]; unfold srcPack sBase; omega
  have hsl : p * r.ext 0 + x = dstPack := by
    unfold dstPack pBase plane p; rw [Nat.add_mul, Nat.mul_comm (z * r.ext 1), Nat.mul_left_comm]
  refine ⟨by simpa only [p, hst, hsl] using hp1, ?_⟩
  dsimp only [p] at hsl ⊢
  rw [hp2, hst, hsl]; ext <;> dsimp [srcUnpack, dstPack, dstUnpack, srcPack] <;> omega

/-- 3D payload `copy_2d_oblivious_copy` with `stride[2] = 1` matches `payloadCopy`. -/
theorem oblivious_payload_3d_stride2_offsets {L : Layout 3} {r : Region 3}
    (h : Preflight L r) (unit : L.stride 2 = 1)
    {x y z : ℕ} (hx : x < r.ext 0) (hy : y < r.ext 1) (hz : z < r.ext 2) :
    let p := z * r.ext 1 + y
    let plane := r.ext 0 * r.ext 1
    let pBase := y * r.ext 0
    let sBase := L.off r.lo + y * L.stride 1
    let srcPack := sBase + z + x * L.stride 0
    let dstPack := pBase + z * plane + x
    let srcUnpack := pBase + x + z * plane
    let dstUnpack := sBase + x * L.stride 0 + z
    payloadCopy (regionWalk L r) true p x = (srcPack, dstPack) ∧
    payloadCopy (regionWalk L r) false p x = (srcUnpack, dstUnpack) := by
  intro p plane pBase sBase srcPack dstPack srcUnpack dstUnpack
  obtain ⟨-, -, -, hp1, hp2⟩ := walk3d_offsets h hx hy hz
  have hst : L.off r.lo + x * L.stride 0 + y * L.stride 1 + z * L.stride 2 = srcPack := by
    rw [unit, Nat.mul_one]; unfold srcPack sBase; omega
  have hsl : p * r.ext 0 + x = dstPack := by
    unfold dstPack pBase plane p
    rw [Nat.add_mul, Nat.mul_comm (z * r.ext 1), Nat.mul_left_comm]; omega
  refine ⟨by simpa only [p, hst, hsl] using hp1, ?_⟩
  dsimp only [p] at hsl ⊢
  rw [hp2, hst, hsl]; ext <;> dsimp [srcUnpack, dstPack, dstUnpack, srcPack] <;> omega

/-- 2D payload `copy_2d_oblivious_copy` with `stride[1] = 1` matches `payloadCopy`. -/
theorem oblivious_payload_2d_stride1_offsets {L : Layout 2} {r : Region 2}
    (unit : L.stride 1 = 1)
    {x y : ℕ} (hy : y < r.ext 1) :
    let srcPack := L.off r.lo + y + x * L.stride 0
    let dstPack := y * r.ext 0 + x
    let srcUnpack := x + y * r.ext 0
    let dstUnpack := L.off r.lo + x * L.stride 0 + y
    payloadCopy (regionWalk L r) true y x = (srcPack, dstPack) ∧
    payloadCopy (regionWalk L r) false y x = (srcUnpack, dstUnpack) := by
  intro srcPack dstPack srcUnpack dstUnpack
  have hp : y < (regionWalk L r).outerLen := by rwa [Walk.outerLen, Fin.prod_univ_one]
  have cy : ((regionWalk L r).cursorAt y).counter 0 = y := by
    rw [(regionWalk L r).cursorAt_counter y hp]; exact Nat.mod_eq_of_lt hy
  have hoff : ((regionWalk L r).cursorAt y).offset + x * L.stride 0 = srcPack := by
    rw [((regionWalk L r).cursorAt_spec y hp).2.2, Fin.sum_univ_one, cy]
    change L.off r.lo + y * L.stride 1 + x * L.stride 0 = srcPack; rw [unit, Nat.mul_one]
  have h1 : payloadCopy (regionWalk L r) true y x = (srcPack, dstPack) := by
    simp only [payloadCopy, runIndex_eq, payloadStart_eq, ↓reduceIte]
    rw [show (regionWalk L r).runStride = L.stride 0 from rfl, hoff]; rfl
  refine ⟨h1, ?_⟩
  rw [payloadCopy_unpack_swap, h1]; ext <;> dsimp [srcUnpack, dstPack, dstUnpack, srcPack] <;> omega

/-- All six 3D `copy_region_between` `copy_2d_oblivious_copy` paths visit the exact `(src_storage,
dst_storage)` offset pair of `betweenCopy`. -/
theorem oblivious_between_3d_offsets {Ls Ld : Layout 3} {r : Region 3}
    (hs : Preflight Ls r) (hd : Preflight Ld r)
    {x y z : ℕ} (hx : x < r.ext 0) (hy : y < r.ext 1) (hz : z < r.ext 2) :
    let p := z * r.ext 1 + y
    let srcOff := Ls.off r.lo + x * Ls.stride 0 + y * Ls.stride 1 + z * Ls.stride 2
    let dstOff := Ld.off r.lo + x * Ld.stride 0 + y * Ld.stride 1 + z * Ld.stride 2
    betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x = (srcOff, dstOff) := by
  intro p srcOff dstOff
  obtain ⟨-, -, hsrc, -⟩ := walk3d_offsets hs hx hy hz
  obtain ⟨-, -, hdst, -⟩ := walk3d_offsets hd hx hy hz
  unfold betweenCopy
  split
  · next hone =>
    change Ls.stride 0 = 1 ∧ Ld.stride 0 = 1 at hone
    simp_all [p, srcOff, dstOff]
  · rw [show (regionWalk Ls r).runStride = Ls.stride 0 from rfl,
      show (regionWalk Ld r).runStride = Ld.stride 0 from rfl, hsrc, hdst]

/-- Exact verification of all six `Strided2d` constructions in 3D
`transpose.rs::copy_region_between` (unified over all six distinct unit-stride axis pairs
`(0,1), (1,0), (0,2), (2,0), (1,2), (2,1)`) against `betweenCopy`. -/
theorem oblivious_between_3d_strided2d_offsets {Ls Ld : Layout 3} {r : Region 3}
    (hs : Preflight Ls r) (hd : Preflight Ld r)
    {x y z : ℕ} (hx : x < r.ext 0) (hy : y < r.ext 1) (hz : z < r.ext 2) :
    let p := z * r.ext 1 + y
    (Ls.stride 0 = 1 → Ld.stride 1 = 1 →
      strided2dOffsets (Ls.off r.lo + z * Ls.stride 2) (Ld.off r.lo + z * Ld.stride 2)
        (Ls.stride 1) (Ld.stride 0) x y = betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x) ∧
    (Ld.stride 0 = 1 → Ls.stride 1 = 1 →
      strided2dOffsets (Ls.off r.lo + z * Ls.stride 2) (Ld.off r.lo + z * Ld.stride 2)
        (Ls.stride 0) (Ld.stride 1) y x = betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x) ∧
    (Ls.stride 0 = 1 → Ld.stride 2 = 1 →
      strided2dOffsets (Ls.off r.lo + y * Ls.stride 1) (Ld.off r.lo + y * Ld.stride 1)
        (Ls.stride 2) (Ld.stride 0) x z = betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x) ∧
    (Ld.stride 0 = 1 → Ls.stride 2 = 1 →
      strided2dOffsets (Ls.off r.lo + y * Ls.stride 1) (Ld.off r.lo + y * Ld.stride 1)
        (Ls.stride 0) (Ld.stride 2) z x = betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x) ∧
    (Ls.stride 1 = 1 → Ld.stride 2 = 1 →
      strided2dOffsets (Ls.off r.lo + x * Ls.stride 0) (Ld.off r.lo + x * Ld.stride 0)
        (Ls.stride 2) (Ld.stride 1) y z = betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x) ∧
    (Ls.stride 2 = 1 → Ld.stride 1 = 1 →
      strided2dOffsets (Ls.off r.lo + x * Ls.stride 0) (Ld.off r.lo + x * Ld.stride 0)
        (Ls.stride 1) (Ld.stride 2) z y = betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x) := by
  intro p
  have hbase := oblivious_between_3d_offsets hs hd hx hy hz
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (intro h1 h2; rw [hbase]; simp only [strided2dOffsets, h1, h2, Nat.mul_one, Prod.mk.injEq]) <;> omega

end Oblivious2D

end PencilSpec.Algorithm.Array.RegionWalk.Oblivious
