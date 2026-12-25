import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import PencilSpec.Spec.IoPersistence
import PencilSpec.Algorithm.ArrayLayout

/-!
# Chunked MPI framing and raw MPI reads

Models `crates/pencil-io/src/chunked.rs` and `crates/pencil-io/src/raw.rs` on natural numbers.
The integer checks are in `crates/pencil-io/src/mpi_protocol_kernel.rs`, refined in
`Impl.ChunkedRawRefinement`.

- Chunked (`PNCHUNK4`) framing: the header has `chunkedHeaderWords n e m ranks` little-endian
  words. Each rank's count is the product of its `partition_range` lengths and the extra
  extents (`chunkedRankCount`), and its payload starts where the previous rank's ends
  (`chunkedRankOffsets`, one `chunkedRankStep` per rank). `chunked_offsets_disjoint_and_cover`
  proves that, over a Cartesian rank map, the rank intervals start after the header, are
  pairwise disjoint, hold exactly the global payload and end at the payload end.
- Chunked scan and read: `chunkedLayoutWords` holds the header words that identify a layout.
  `chunkedLayoutWords_inj` shows that equal words mean an equal layout and commit word, so the
  byte comparisons in `scan` and `read_inner` enforce the writer's grid, rank map,
  decomposition and permutation. `chunked_scan_and_read_refines_spec` refines
  `Spec.IoPersistence.ChunkedFileContract` and `ChunkedReadContract`, with the destination
  unchanged on error.
- Raw reads: `reverseChunks` reverses each component, `reverseChunks_involutive` and
  `reverseChunks_complex_preserves_re_im_order` give its basic laws, and `rawRead_refines_spec`
  decodes every logical element from the file bytes, refining
  `Spec.IoPersistence.RawReadContract`.

The scan model takes the framing checks and the stored layout as inputs and assumes a
supported scalar type equal to the reader's. The raw model reads the whole logical payload; the
MPI subarray transfer of each rank's part is assumed faithful.
-/

namespace PencilSpec.Algorithm.IoChunkedRaw

open Finset
open PencilSpec.Spec.ArrayOps PencilSpec.Spec.IoPersistence PencilSpec.Algorithm.ArrayLayout

/-! ## Chunked header size -/

/-- Twelve fixed words, the `global`, `extra`, grid, decomposition and permutation words, and
one record of coordinates, ranges, count and offset per rank. -/
def chunkedHeaderWords (n e m ranks : ℕ) : ℕ := 12 + 2 * n + e + 2 * m + ranks * (m + 2 * n + 2)

def chunkedHeaderBytes (n e m ranks : ℕ) : ℕ := 8 * chunkedHeaderWords n e m ranks

/-! ## Rank counts and offsets -/

/-- The length of the rank at `coords` along spatial axis `axis`: its `partition_range` along
the first grid axis that decomposes `axis`, or the whole axis. -/
def chunkedAxisLen (global grid decomp coords : List ℕ) (axis : ℕ) : ℕ :=
  if axis ∈ decomp then
    partLen global[axis]! grid[decomp.idxOf axis]! coords[decomp.idxOf axis]!
  else global[axis]!

def chunkedRankCount (global extra grid decomp coords : List ℕ) : ℕ :=
  extra.prod * ((List.range global.length).map (chunkedAxisLen global grid decomp coords)).prod

/-- `chunked_rank_step` without overflow. -/
def chunkedRankStep (offset count width : ℕ) : ℕ := offset + count * width

def chunkedRankOffsets (start width : ℕ) : List ℕ → List ℕ
  | [] => []
  | count :: counts => start :: chunkedRankOffsets (chunkedRankStep start count width) width counts

def chunkedFinalOffset (start width : ℕ) (counts : List ℕ) : ℕ :=
  counts.foldl (fun offset count => chunkedRankStep offset count width) start

theorem chunkedRankOffsets_length (start width : ℕ) (counts : List ℕ) :
    (chunkedRankOffsets start width counts).length = counts.length := by
  induction counts generalizing start with
  | nil => rfl
  | cons c cs ih => simp [chunkedRankOffsets, ih]

theorem chunkedRankOffsets_getElem (start width : ℕ) (counts : List ℕ) (r : ℕ)
    (hr : r < counts.length) :
    (chunkedRankOffsets start width counts)[r]! = start + (counts.take r).sum * width := by
  induction counts generalizing start r with
  | nil => simp at hr
  | cons c cs ih =>
    cases r with
    | zero => simp [chunkedRankOffsets]
    | succ r =>
      simp only [chunkedRankOffsets, List.getElem!_cons_succ, List.take_succ_cons, List.sum_cons]
      rw [ih _ r (by simpa using hr), chunkedRankStep]
      ring

theorem chunkedFinalOffset_eq (start width : ℕ) (counts : List ℕ) :
    chunkedFinalOffset start width counts = start + counts.sum * width := by
  induction counts generalizing start with
  | nil => simp [chunkedFinalOffset]
  | cons c cs ih =>
    simp only [chunkedFinalOffset, List.foldl_cons, List.sum_cons] at ih ⊢
    rw [ih, chunkedRankStep]
    ring

private lemma sum_take_le (l : List ℕ) {a b : ℕ} (h : a ≤ b) : (l.take a).sum ≤ (l.take b).sum := by
  have e := List.sum_take_add_sum_drop (l.take b) a
  rw [List.take_take, Nat.min_eq_left h] at e
  omega

private lemma list_sum_range (f : ℕ → ℕ) (n : ℕ) :
    ((List.range n).map f).sum = ∑ i ∈ range n, f i := by
  induction n with
  | zero => simp
  | succ n ih => rw [List.sum_range_succ, Finset.sum_range_succ, ih]

private lemma list_prod_range (f : ℕ → ℕ) (n : ℕ) :
    ((List.range n).map f).prod = ∏ i ∈ range n, f i := by
  induction n with
  | zero => simp
  | succ n ih => rw [List.prod_range_succ, Finset.prod_range_succ, ih]

private lemma prod_range_getElem (l : List ℕ) : ∏ i ∈ range l.length, l[i]! = l.prod := by
  rw [Finset.prod_range, ← Fin.prod_univ_getElem]
  congr 1
  ext i
  simp

/-- With decomposition axes `decomp` (distinct, in range), the axis product of the rank at
`c` splits into the undecomposed extents and one `partLen` per grid axis. -/
private lemma axis_prod (global grid decomp : List ℕ) (c : Fin decomp.length → ℕ)
    (hnd : decomp.Nodup) (hr : ∀ a ∈ decomp, a < global.length) :
    ∏ a ∈ range global.length, chunkedAxisLen global grid decomp (List.ofFn c) a =
      (∏ a ∈ range global.length \ univ.image (fun j : Fin decomp.length => decomp[j]),
          global[a]!) *
        ∏ j : Fin decomp.length, partLen global[decomp[j]]! grid[(j : ℕ)]! (c j) := by
  set D := univ.image (fun j : Fin decomp.length => decomp[j])
  have hmem : ∀ a, a ∈ D ↔ a ∈ decomp := by
    intro a
    simp only [D, Finset.mem_image, Finset.mem_univ, true_and, List.mem_iff_getElem]
    exact ⟨fun ⟨j, hj⟩ => ⟨j, j.isLt, hj⟩, fun ⟨j, hj, e⟩ => ⟨⟨j, hj⟩, e⟩⟩
  have hsub : D ⊆ range global.length := by
    intro a ha
    exact Finset.mem_range.2 (hr a ((hmem a).1 ha))
  rw [← Finset.prod_sdiff hsub]
  congr 1
  · apply Finset.prod_congr rfl
    intro a ha
    have hn : a ∉ decomp := fun h => (Finset.mem_sdiff.1 ha).2 ((hmem a).2 h)
    simp [chunkedAxisLen, hn]
  · rw [show D = univ.image (fun j : Fin decomp.length => decomp[j]) from rfl,
      Finset.prod_image (g := fun j : Fin decomp.length => decomp[j])
        (fun i _ j _ e => Fin.ext ((List.Nodup.getElem_inj_iff hnd).1 e))]
    apply Finset.prod_congr rfl
    intro j _
    have hj : decomp.idxOf decomp[(j : ℕ)] = j := List.Nodup.idxOf_getElem hnd j j.isLt
    simp [chunkedAxisLen, hj, List.getElem_mem]

private lemma sum_box (global grid decomp : List ℕ) (hlen : decomp.length = grid.length)
    (hg : 0 ∉ grid) :
    ∑ c ∈ Fintype.piFinset (fun j : Fin decomp.length => range grid[(j : ℕ)]!),
        ∏ j : Fin decomp.length, partLen global[decomp[j]]! grid[(j : ℕ)]! (c j) =
      ∏ j : Fin decomp.length, global[decomp[j]]! := by
  rw [← Finset.prod_univ_sum]
  apply Finset.prod_congr rfl
  intro j _
  apply partition_sum_lengths
  have hj : (j : ℕ) < grid.length := hlen ▸ j.isLt
  have hne : grid[(j : ℕ)] ≠ 0 := fun h => hg (h ▸ List.getElem_mem hj)
  simp only [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
  omega

/-- The sum over the Cartesian grid of the rank counts is the global payload. -/
private lemma sum_counts_box (global extra grid decomp : List ℕ)
    (hlen : decomp.length = grid.length) (hg : 0 ∉ grid) (hnd : decomp.Nodup)
    (hr : ∀ a ∈ decomp, a < global.length) :
    ∑ c ∈ Fintype.piFinset (fun j : Fin decomp.length => range grid[(j : ℕ)]!),
        chunkedRankCount global extra grid decomp (List.ofFn c) = global.prod * extra.prod := by
  simp only [chunkedRankCount, list_prod_range, axis_prod global grid decomp _ hnd hr,
    ← Finset.mul_sum, mul_left_comm _ (∏ a ∈ _ \ _, _), sum_box global grid decomp hlen hg]
  set D := univ.image (fun j : Fin decomp.length => decomp[j])
  have hsub : D ⊆ range global.length := by
    intro a ha
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.1 ha
    exact Finset.mem_range.2 (hr _ (List.getElem_mem _))
  have himg : ∏ a ∈ D, global[a]! = ∏ j : Fin decomp.length, global[decomp[j]]! :=
    Finset.prod_image (fun i _ j _ e => Fin.ext ((List.Nodup.getElem_inj_iff hnd).1 e))
  rw [← himg, mul_left_comm, Finset.prod_sdiff hsub, prod_range_getElem, mul_comm]

/-- Rank `r`'s payload occupies `[offsets[r], offsets[r] + counts[r] * width)`. Over a
bijective rank map onto the Cartesian grid, these intervals follow the header, are pairwise
disjoint, hold `global.prod * extra.prod` elements and end at the payload end. The rank
loop stays in `chunked.rs`; its steps are `ScalarKernel.partition_range_bounds` and
`chunked_rank_step`. -/
theorem chunked_offsets_disjoint_and_cover (global extra grid decomp : List ℕ)
    (ranks width headerLen : ℕ) (coords : ℕ → List ℕ)
    (hgrid : 0 ∉ grid) (hlen : decomp.length = grid.length) (hnd : decomp.Nodup)
    (hr : ∀ a ∈ decomp, a < global.length)
    (hcoords : ∀ r < ranks, (coords r).length = grid.length ∧
      ∀ j < grid.length, (coords r)[j]! < grid[j]!)
    (hinj : ∀ r < ranks, ∀ s < ranks, coords r = coords s → r = s)
    (hsurj : ∀ c : List ℕ, c.length = grid.length → (∀ j < grid.length, c[j]! < grid[j]!) →
      ∃ r < ranks, coords r = c) :
    let counts := (List.range ranks).map fun r => chunkedRankCount global extra grid decomp (coords r)
    let offsets := chunkedRankOffsets headerLen width counts
    (∀ r < ranks, headerLen ≤ offsets[r]!) ∧
    (∀ r < ranks, ∀ s < ranks, r ≠ s →
      offsets[r]! + counts[r]! * width ≤ offsets[s]! ∨
        offsets[s]! + counts[s]! * width ≤ offsets[r]!) ∧
    counts.sum = global.prod * extra.prod ∧
    chunkedFinalOffset headerLen width counts = headerLen + global.prod * extra.prod * width := by
  intro counts offsets
  have hcl : counts.length = ranks := by simp [counts]
  have hoff : ∀ r < ranks, offsets[r]! = headerLen + (counts.take r).sum * width :=
    fun r h => chunkedRankOffsets_getElem _ _ _ r (by omega)
  have hcnt : ∀ r < ranks, (counts.take (r + 1)).sum = (counts.take r).sum + counts[r]! := by
    intro r h
    rw [List.sum_take_succ _ _ (by omega)]
    simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (show r < counts.length by omega)]
  have hsum : counts.sum = global.prod * extra.prod := by
    rw [← sum_counts_box global extra grid decomp hlen hgrid hnd hr]
    simp only [counts, list_sum_range]
    have hof : ∀ r < ranks, coords r = List.ofFn (fun j : Fin decomp.length => (coords r)[(j : ℕ)]!) := by
      intro r h
      apply List.ext_getElem (by simp [(hcoords r h).1, hlen])
      intro j h1 h2
      simp [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem h1]
    apply Finset.sum_bij (fun r _ => fun j : Fin decomp.length => (coords r)[(j : ℕ)]!)
    · intro r h
      rw [Fintype.mem_piFinset]
      intro j
      exact Finset.mem_range.2 ((hcoords r (Finset.mem_range.1 h)).2 j (hlen ▸ j.isLt))
    · intro r hr' s hs e
      have er := hof r (Finset.mem_range.1 hr')
      have es := hof s (Finset.mem_range.1 hs)
      exact hinj r (Finset.mem_range.1 hr') s (Finset.mem_range.1 hs) (by rw [er, es, e])
    · intro c hc
      rw [Fintype.mem_piFinset] at hc
      obtain ⟨r, hrk, hrc⟩ := hsurj (List.ofFn c) (by simp [hlen]) (by
        intro j hj
        have := Finset.mem_range.1 (hc ⟨j, hlen ▸ hj⟩)
        simpa [List.getElem!_eq_getElem?_getD, hlen ▸ hj] using this)
      refine ⟨r, Finset.mem_range.2 hrk, ?_⟩
      funext j
      simp [hrc]
    · intro r h
      rw [← hof r (Finset.mem_range.1 h)]
  refine ⟨fun r h => by rw [hoff r h]; omega, ?_, hsum, ?_⟩
  · intro r h s hs hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
    · left
      rw [hoff r h, hoff s hs, add_assoc, ← add_mul, ← hcnt r h]
      have := sum_take_le counts (show r + 1 ≤ s by omega)
      have := Nat.mul_le_mul_right width this
      omega
    · right
      rw [hoff r h, hoff s hs, add_assoc, ← add_mul, ← hcnt s hs]
      have := sum_take_le counts (show s + 1 ≤ r by omega)
      have := Nat.mul_le_mul_right width this
      omega
  · rw [chunkedFinalOffset_eq, hsum]

/-- The hypotheses of `chunked_offsets_disjoint_and_cover` hold for a `2 × 2` grid over
`[3, 5]` with the column-major rank map. -/
theorem chunked_offsets_witness :
    let grid := [2, 2]
    let coords := fun r : ℕ => [r % 2, r / 2]
    0 ∉ grid ∧ [0, 1].length = grid.length ∧ [0, 1].Nodup ∧ (∀ a ∈ [0, 1], a < [3, 5].length) ∧
    (∀ r < 4, (coords r).length = grid.length ∧ ∀ j < grid.length, (coords r)[j]! < grid[j]!) ∧
    (∀ r < 4, ∀ s < 4, coords r = coords s → r = s) ∧
    (∀ c : List ℕ, c.length = grid.length → (∀ j < grid.length, c[j]! < grid[j]!) →
      ∃ r < 4, coords r = c) := by
  refine ⟨by decide, rfl, by decide, by decide, by decide, by decide, ?_⟩
  intro c hc hb
  match c, hc with
  | [a, b], _ =>
    have ha := hb 0 (by decide)
    have hb' := hb 1 (by decide)
    simp only [List.getElem!_cons_zero, List.getElem!_cons_succ] at ha hb'
    exact ⟨a + 2 * b, by omega, by simp only [List.cons.injEq, and_true]; omega⟩

/-! ## Chunked scan and read -/

variable {N M ranks : ℕ}

/-- The header words that identify a layout, with commit word `marker`: Rust's commit and `e`
words, then the `global`, `extra`, grid, decomposition and permutation words and each rank's
coordinates. For a fixed scalar type the other header words (magic, lengths, scalar code and
width, ranges, counts and offsets) are functions of these. -/
def chunkedLayoutWords (L : ChunkedLayout N M ranks) (marker : ℕ) : List ℕ :=
  marker :: L.extra.length :: (List.ofFn L.globalShape ++ (L.extra ++ (List.ofFn L.grid ++
    (List.ofFn (fun t => (L.decomp t : ℕ)) ++ (List.ofFn (fun i => (L.perm i : ℕ)) ++
      (List.ofFn fun r => List.ofFn (L.rankCoord r)).flatten)))))

private lemma flatten_ofFn_inj {k : ℕ} (F G : Fin k → Fin M → ℕ)
    (h : (List.ofFn fun r => List.ofFn (F r)).flatten = (List.ofFn fun r => List.ofFn (G r)).flatten) :
    F = G := by
  induction k with
  | zero => funext r; exact r.elim0
  | succ k ih =>
    simp only [List.ofFn_succ, List.flatten_cons] at h
    obtain ⟨h0, hs⟩ := List.append_inj h (by simp)
    have hs' := ih (fun r => F r.succ) (fun r => G r.succ) hs
    funext r
    refine Fin.cases ?_ (fun r => ?_) r
    · exact List.ofFn_inj.1 h0
    · exact congrFun hs' r

/-- Equal identifying words mean an equal layout and commit word. -/
theorem chunkedLayoutWords_inj (A B : ChunkedLayout N M ranks) (a b : ℕ) :
    chunkedLayoutWords A a = chunkedLayoutWords B b ↔ A = B ∧ a = b := by
  refine ⟨fun h => ?_, fun ⟨hA, hab⟩ => hA ▸ hab ▸ rfl⟩
  simp only [chunkedLayoutWords, List.cons.injEq] at h
  obtain ⟨hab, he, h⟩ := h
  obtain ⟨hg, h⟩ := List.append_inj h (by simp)
  obtain ⟨hx, h⟩ := List.append_inj h he
  obtain ⟨hgrid, h⟩ := List.append_inj h (by simp)
  obtain ⟨hd, h⟩ := List.append_inj h (by simp)
  obtain ⟨hp, hc⟩ := List.append_inj h (by simp)
  refine ⟨?_, hab⟩
  have hd' : A.decomp = B.decomp := funext fun t => Fin.ext (congrFun (List.ofFn_inj.1 hd) t)
  have hp' : A.perm = B.perm := Equiv.ext fun i => Fin.ext (congrFun (List.ofFn_inj.1 hp) i)
  cases A
  cases B
  simp only [ChunkedLayout.mk.injEq]
  exact ⟨List.ofFn_inj.1 hg, hx, List.ofFn_inj.1 hgrid, flatten_ofFn_inj _ _ hc, hd', hp'⟩

/-- What `chunked.rs::scan` sees of a file: its byte count, whether every framing check passes
(`framingOk`), the layout its header encodes and its commit word. `framingOk` covers the prefix,
length, file-size, scalar and rank words (`chunked_validate_prefix`, `chunked_parse_scalar_header`,
`chunked_parse_ranks`) and the stored layout's own checks in `chunked.rs::header`: the geometry,
each `partition_range`, each rank step and `offset == end`. -/
structure ChunkedFileView (N M ranks : ℕ) where
  available : ℕ
  framingOk : Bool
  writer : ChunkedLayout N M ranks
  marker : ℕ

/-- `L` with the rank coordinates of another communicator. -/
def withRankCoord (L : ChunkedLayout N M ranks) (rankCoord : Fin ranks → Fin M → ℕ) :
    ChunkedLayout N M ranks :=
  ⟨L.globalShape, L.extra, L.grid, rankCoord, L.decomp, L.perm⟩

/-- `scan` on a communicator with Cartesian `grid` and rank coordinates `rankCoord`: a short
prefix read fails collectively, then `parse` checks the framing, `header` compares the stored
grid with the communicator's, and the reconstructed header must equal the stored bytes. -/
def chunkedScan (f : ChunkedFileView N M ranks) (grid : Fin M → ℕ)
    (rankCoord : Fin ranks → Fin M → ℕ) : Option Failure :=
  if f.available < PublicChunkedPrefixBytes then some .collectivePrecondition
  else if f.framingOk = false then some .invalidFile
  else if f.writer.grid ≠ grid then some .invalidFile
  else if chunkedLayoutWords f.writer f.marker =
      chunkedLayoutWords (withRankCoord f.writer rankCoord) 1 then none
  else some .invalidFile

/-- `read_inner`: scan with the reader's communicator, then `found.bytes == h.bytes` against
the reader's own header, then the payload read. The destination changes only on success. -/
def chunkedRead {α : Type} (f : ChunkedFileView N M ranks) (reader : ChunkedLayout N M ranks)
    (before src : Fin ranks → List α) : Option Failure × (Fin ranks → List α) :=
  let error := match chunkedScan f reader.grid reader.rankCoord with
    | some e => some e
    | none =>
      if chunkedLayoutWords (withRankCoord f.writer reader.rankCoord) 1 =
          chunkedLayoutWords reader 1 then none
      else some .collectivePrecondition
  (error, if error = none then src else before)

def markerOf (word : ℕ) : Marker :=
  if word = 1 then .committed else if word = 0 then .incomplete else .invalid

def resultOf : Option Failure → Except Failure Unit
  | some e => .error e
  | none => .ok ()

private lemma eq_withRankCoord (L : ChunkedLayout N M ranks) (rc : Fin ranks → Fin M → ℕ) :
    L = withRankCoord L rc ↔ L.rankCoord = rc := by
  cases L
  simp [withRankCoord]

private lemma chunkedScan_eq (f : ChunkedFileView N M ranks) (grid : Fin M → ℕ)
    (rc : Fin ranks → Fin M → ℕ) :
    chunkedScan f grid rc = if f.available < PublicChunkedPrefixBytes then some .collectivePrecondition
      else if f.framingOk = true ∧ f.writer.grid = grid ∧ f.writer.rankCoord = rc ∧ f.marker = 1
      then none else some .invalidFile := by
  unfold chunkedScan
  simp only [chunkedLayoutWords_inj, eq_withRankCoord]
  by_cases ha : f.available < PublicChunkedPrefixBytes
  · simp [ha]
  · cases f.framingOk <;> by_cases hg : f.writer.grid = grid <;> simp [ha, hg]

/-- Scanning with the writer's own grid and rank map refines `ChunkedFileContract`, a framing
defect being `malformed`. With the prefix available, a read refines `ChunkedReadContract` with
`headerValid` the framing and commit checks, and leaves the destination unchanged on error. -/
theorem chunked_scan_and_read_refines_spec {α : Type} (f : ChunkedFileView N M ranks) :
    PublicChunkedFile f.available (if f.framingOk then none else some .malformed)
      (markerOf f.marker) (chunkedScan f f.writer.grid f.writer.rankCoord) ∧
    (PublicChunkedPrefixBytes ≤ f.available → ∀ (reader : ChunkedLayout N M ranks)
      (before src : Fin ranks → List α),
      ChunkedReadContract f.writer reader (f.framingOk && f.marker == 1) src
        (chunkedRead f reader before src).2 (chunkedRead f reader before src).1 ∧
      ReadErrorPreservesDestination (resultOf (chunkedRead f reader before src).1) before
        (chunkedRead f reader before src).2) := by
  have hm : ∀ k : ℕ, markerOf k = .committed ↔ k = 1 := by
    intro k; unfold markerOf; split_ifs <;> simp_all
  refine ⟨?_, fun havail reader before src => ⟨?_, ?_⟩⟩
  · unfold PublicChunkedFile ChunkedFileContract
    rw [chunkedScan_eq]
    by_cases ha : f.available < PublicChunkedPrefixBytes
    · simp [ha]
    · cases f.framingOk <;> simp [ha, hm]
  · have hna : ¬ f.available < PublicChunkedPrefixBytes := by omega
    unfold ChunkedReadContract chunkedRead
    rw [chunkedScan_eq]
    simp only [hna, ite_false, chunkedLayoutWords_inj, and_true]
    by_cases hf : f.framingOk = true
    · by_cases hg : f.writer.grid = reader.grid
      · by_cases hc : f.writer.rankCoord = reader.rankCoord
        · have hw : withRankCoord f.writer reader.rankCoord = f.writer :=
            ((eq_withRankCoord _ _).2 hc).symm
          by_cases hk : f.marker = 1
          · by_cases hwr : f.writer = reader
            · subst hwr
              simp [hf, hk, hw, ChunkedPersistenceContract]
            · simp [hf, hg, hc, hk, hw, hwr, chunkedLayoutWords_inj]
          · simp [hf, hg, hc, hk]
        · simp [hf, hg, hc]
      · simp [hf, hg]
    · simp [hf]
  · intro err herr
    unfold resultOf at herr
    split at herr
    · rename_i e he
      rw [show (chunkedRead f reader before src).2 =
        if (chunkedRead f reader before src).1 = none then src else before from rfl, he]
      simp
    · exact absurd herr (by simp)

/-! ## Raw reads -/

/-- The width of one real component: half of a complex scalar (codes 11 and 12). -/
def rawComponentWidth (code width : ℕ) : ℕ := if code = 11 ∨ code = 12 then width / 2 else width

def rawComponents (code : ℕ) : ℕ := if code = 11 ∨ code = 12 then 2 else 1

/-- Reverses each consecutive `cw`-byte chunk (a short last chunk too); `cw = 0` changes
nothing. -/
def reverseChunks {α : Type} (cw : ℕ) : List α → List α
  | [] => []
  | b :: bs =>
    if 0 < cw then ((b :: bs).take cw).reverse ++ reverseChunks cw ((b :: bs).drop cw)
    else b :: bs
termination_by l => l.length
decreasing_by simp only [List.length_drop, List.length_cons]; omega

theorem reverseChunks_append {α : Type} {cw : ℕ} (hcw : 0 < cw) (x rest : List α)
    (hx : x.length = cw) : reverseChunks cw (x ++ rest) = x.reverse ++ reverseChunks cw rest := by
  cases x with
  | nil => simp at hx; omega
  | cons b bs =>
    rw [List.cons_append, reverseChunks, ite_eq_left hcw, ← List.cons_append, ← hx, List.take_left,
      List.drop_left]

theorem reverseChunks_length {α : Type} (cw : ℕ) (l : List α) :
    (reverseChunks cw l).length = l.length := by
  cases l with
  | nil => simp [reverseChunks]
  | cons b bs =>
    rw [reverseChunks]
    split_ifs with h
    · rw [List.length_append, List.length_reverse, reverseChunks_length cw, List.length_take,
        List.length_drop]
      omega
    · rfl
termination_by l.length
decreasing_by simp only [List.length_drop, List.length_cons]; omega

/-- Byte `i` comes from the mirror position inside its chunk. -/
theorem reverseChunks_getElem {α : Type} [Inhabited α] {cw : ℕ} (hcw : 0 < cw) (l : List α)
    (hd : cw ∣ l.length) (i : ℕ) :
    (reverseChunks cw l)[i]! = l[i / cw * cw + (cw - 1 - i % cw)]! := by
  rcases Nat.eq_zero_or_pos l.length with h0 | hpos
  · rw [List.length_eq_zero_iff.1 h0]; simp [reverseChunks]
  have hle : cw ≤ l.length := Nat.le_of_dvd hpos hd
  have hx : (l.take cw).length = cw := by simp; omega
  have hrest : cw ∣ (l.drop cw).length := by
    rw [List.length_drop]; exact Nat.dvd_sub hd (dvd_refl cw)
  conv_lhs => rw [← List.take_append_drop cw l, reverseChunks_append hcw _ _ hx]
  by_cases hi : i < cw
  · have hq : i / cw = 0 := Nat.div_eq_of_lt hi
    have hr : i % cw = i := Nat.mod_eq_of_lt hi
    rw [hq, hr, zero_mul, zero_add]
    simp only [List.getElem!_eq_getElem?_getD]
    rw [List.getElem?_append_left (by simp; omega), List.getElem?_reverse (by simp; omega),
      List.getElem?_take, hx, ite_eq_left (by omega)]
  · obtain ⟨k, rfl⟩ : ∃ k, i = cw + k := ⟨i - cw, by omega⟩
    have hih := reverseChunks_getElem hcw (l.drop cw) hrest k
    simp only [List.getElem!_eq_getElem?_getD] at hih ⊢
    rw [List.getElem?_append_right (by rw [List.length_reverse, hx]; omega), List.length_reverse,
      hx, Nat.add_sub_cancel_left, hih, List.getElem?_drop, Nat.add_div_left _ hcw,
      Nat.add_mod_left, Nat.add_mul, one_mul]
    congr 2
    omega
termination_by l.length
decreasing_by simp only [List.length_drop]; omega

/-- Reversing every component twice restores the bytes. -/
theorem reverseChunks_involutive {α : Type} {cw : ℕ} (hcw : 0 < cw) (bytes : List α)
    (hd : cw ∣ bytes.length) : reverseChunks cw (reverseChunks cw bytes) = bytes := by
  rcases Nat.eq_zero_or_pos bytes.length with h0 | hpos
  · rw [List.length_eq_zero_iff.1 h0]; simp [reverseChunks]
  have hle : cw ≤ bytes.length := Nat.le_of_dvd hpos hd
  have hx : (bytes.take cw).length = cw := by simp; omega
  have hrest : cw ∣ (bytes.drop cw).length := by
    rw [List.length_drop]; exact Nat.dvd_sub hd (dvd_refl cw)
  conv_lhs => rw [← List.take_append_drop cw bytes]
  rw [reverseChunks_append hcw _ _ hx, reverseChunks_append hcw _ _ (by simpa using hx),
    List.reverse_reverse, reverseChunks_involutive hcw _ hrest, List.take_append_drop]
termination_by bytes.length
decreasing_by simp only [List.length_drop]; omega

/-- A complex number keeps its real part before its imaginary part; each part is reversed on
its own, not the whole number. -/
theorem reverseChunks_complex_preserves_re_im_order {α : Type} {cw : ℕ} (hcw : 0 < cw)
    (re im rest : List α) (hre : re.length = cw) (him : im.length = cw) :
    reverseChunks cw (re ++ im ++ rest) = re.reverse ++ im.reverse ++ reverseChunks cw rest := by
  rw [List.append_assoc, reverseChunks_append hcw _ _ hre, reverseChunks_append hcw _ _ him,
    List.append_assoc]

inductive RawLimit where
  | globalPayload | payloadEnd | offset
  deriving DecidableEq

/-- `raw_payload_bounds`: the `u64` payload, then its end, then the start and end against
`i64`. The result is the payload end. -/
def rawPayloadBounds (globalElements extraElements width offset : ℕ) : Except RawLimit ℕ :=
  if 2 ^ 64 - 1 < globalElements * extraElements ∨
      2 ^ 64 - 1 < globalElements * extraElements * width then .error .globalPayload
  else if 2 ^ 64 - 1 < offset + globalElements * extraElements * width then .error .payloadEnd
  else if 2 ^ 63 - 1 < offset then .error .offset
  else if 2 ^ 63 - 1 < offset + globalElements * extraElements * width then .error .payloadEnd
  else .ok (offset + globalElements * extraElements * width)

def rawFileSizeSufficient (fileSize : ℤ) (payloadEnd : ℕ) : Bool :=
  decide (0 ≤ fileSize ∧ (payloadEnd : ℤ) ≤ fileSize)

/-- The staged payload after the optional big-endian component swap. -/
def rawStage {α : Type} (order : ByteOrder) (cw : ℕ) (payload : List α) : List α :=
  match order with
  | .little => payload
  | .big => reverseChunks cw payload

/-- The `[spatial..., extra...]` column-major payload at `offset`, staged and decoded per
component. -/
def rawRead {α : Type} (global extra : List ℕ) (offset : ℕ) (order : ByteOrder) (code width : ℕ)
    (decodeLE : (Fin (rawComponents code) → Fin (rawComponentWidth code width) → UInt8) → α)
    (file : List UInt8) (p : Extra (global ++ extra)) : α :=
  let staged := rawStage order (rawComponentWidth code width)
    ((file.drop offset).take ((global ++ extra).prod * width))
  decodeLE fun c b => staged[((extraEquiv (global ++ extra) p).val * rawComponents code + c.val) *
    rawComponentWidth code width + b.val]!

private lemma components_mul_width (code width : ℕ) (hc : code = 11 ∨ code = 12 → 2 ∣ width) :
    rawComponents code * rawComponentWidth code width = width := by
  unfold rawComponents rawComponentWidth
  split_ifs with h
  · exact Nat.mul_div_cancel' (hc h)
  · exact one_mul width

private lemma rawStage_getElem (order : ByteOrder) {cw : ℕ} (hcw : 0 < cw)
    (payload : List UInt8) (hd : cw ∣ payload.length) (j : ℕ) :
    (rawStage order cw payload)[j]! = payload[match order with
      | .little => j
      | .big => j / cw * cw + (cw - 1 - j % cw)]! := by
  cases order with
  | little => rfl
  | big => exact reverseChunks_getElem hcw payload hd j

private lemma chunk_index_lt {q P k c cw b : ℕ} (hq : q < P) (hc : c < k) (hb : b < cw) :
    (q * k + c) * cw + b < P * k * cw := by
  have h1 : q * k + c + 1 ≤ P * k := by nlinarith
  calc (q * k + c) * cw + b < (q * k + c + 1) * cw := by nlinarith
    _ ≤ P * k * cw := Nat.mul_le_mul_right _ h1

private lemma payload_slice_get {file : List UInt8} {offset len j : ℕ}
    (hfile : offset + len ≤ file.length) (hj : j < len) :
    some (((file.drop offset).take len)[j]!) = file[offset + j]? := by
  simp [List.getElem!_eq_getElem?_getD, hj, List.getElem?_drop,
    List.getElem?_eq_getElem (show offset + j < file.length by omega)]

/-- Accepted bounds and file size give `RawReadContract`: each element's components come from
their file bytes, in order for little-endian files and mirrored within each component for
big-endian files. -/
theorem rawRead_refines_spec {α : Type} (global extra : List ℕ) (offset payloadEnd : ℕ)
    (order : ByteOrder) (code width : ℕ)
    (decodeLE : (Fin (rawComponents code) → Fin (rawComponentWidth code width) → UInt8) → α)
    (file : List UInt8) (hw : 0 < width) (hc : code = 11 ∨ code = 12 → 2 ∣ width)
    (hb : rawPayloadBounds global.prod extra.prod width offset = .ok payloadEnd)
    (hs : rawFileSizeSufficient file.length payloadEnd = true) :
    RawReadContract (global ++ extra) offset order (rawComponents code)
      (rawComponentWidth code width) decodeLE file
      (rawRead global extra offset order code width decodeLE file) := by
  have hkw := components_mul_width code width hc
  have hk : 0 < rawComponents code := by unfold rawComponents; split_ifs <;> omega
  have hcw : 0 < rawComponentWidth code width :=
    Nat.pos_of_ne_zero fun h => by rw [h, mul_zero] at hkw; omega
  have hfile : offset + (global ++ extra).prod * width ≤ file.length := by
    unfold rawPayloadBounds at hb; unfold rawFileSizeSufficient at hs
    rw [List.prod_append]; split_ifs at hb; cases hb; simp only [decide_eq_true_eq] at hs; omega
  refine ⟨hk, hcw, by rwa [mul_assoc, hkw], fun p => ⟨_, rfl, fun c b => ?_⟩⟩
  let slice := (file.drop offset).take ((global ++ extra).prod * width)
  have hslen : slice.length = (global ++ extra).prod * width := by
    simp only [slice, List.length_take, List.length_drop]; omega
  have hd : rawComponentWidth code width ∣ slice.length :=
    hslen ▸ Dvd.dvd.mul_left ⟨rawComponents code, by rw [mul_comm, hkw]⟩ _
  rw [rawStage_getElem order hcw slice hd]
  let b' := match order with | .little => b.val | .big => rawComponentWidth code width - 1 - b.val
  have hb' : b' < rawComponentWidth code width := by cases order <;> dsimp [b'] <;> omega
  have hidx : (match order with
      | .little => ((extraEquiv (global ++ extra) p).val * rawComponents code + c.val) *
          rawComponentWidth code width + b.val
      | .big => (((extraEquiv (global ++ extra) p).val * rawComponents code + c.val) *
          rawComponentWidth code width + b.val) / rawComponentWidth code width *
          rawComponentWidth code width + (rawComponentWidth code width - 1 -
          (((extraEquiv (global ++ extra) p).val * rawComponents code + c.val) *
          rawComponentWidth code width + b.val) % rawComponentWidth code width)) =
      ((extraEquiv (global ++ extra) p).val * rawComponents code + c.val) *
        rawComponentWidth code width + b' := by
    cases order with
    | little => rfl
    | big =>
      dsimp only [b']
      rw [Nat.add_comm _ b.val, Nat.add_mul_div_right _ _ hcw, Nat.div_eq_of_lt b.isLt, zero_add,
        Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt b.isLt]
  have hlt : ((extraEquiv (global ++ extra) p).val * rawComponents code + c.val) *
      rawComponentWidth code width + b' < (global ++ extra).prod * width := by
    have := chunk_index_lt (extraEquiv (global ++ extra) p).isLt c.isLt hb'
    rwa [mul_assoc, hkw] at this
  rw [hidx, payload_slice_get hfile hlt]
  cases order <;> (dsimp only [b']; congr 1; omega)

end PencilSpec.Algorithm.IoChunkedRaw
