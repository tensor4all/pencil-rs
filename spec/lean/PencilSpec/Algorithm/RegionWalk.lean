import PencilSpec.Algorithm.TransposeExchange

/-!
# The region walk of a transpose

`TransposeDistributed.lean` and `TransposeExchange.lean` specify which storage value each
payload slot holds. This module models the region-walk loops of
`crates/pencil-array/src/transpose.rs` and proves that each valid lane's read and write
indices agree with that specification.

The model has `N = n + 1` spatial axes. Axis `0` is the run; the outer axes `1 ..< n + 1`
are `Fin n`, reached through `Fin.succ`.

- `Walk` is `RegionWalk`: `start`, `extent` and `stride`. `regionWalk` is `region_walk`, with
  `start = Layout.off r.lo`, `extent = Region.ext` and `stride = Layout.stride`. `Preflight` is
  its checks: the region lies in the local box and is nonempty on every axis.
- `Cursor` is the moving state: the outer counters and the storage offset. `advanceOuter` is
  `advance_region` as a recursion over the outer axes. It bumps the first counter that can move
  and adds its stride, or it first subtracts `counter * stride`, resets the counter to `0` and
  carries into the remaining axes. `Walk.cursorAt p` is the cursor after `p` advances, the one
  run `p` uses: both copy loops `break` before advancing past the last run.
- `payloadCopy` is lane `i` of run `p` of `copy_region_payload` in either direction, with its
  `payload_offset` (`payloadStart`), and `betweenCopy` the same lane of `copy_region_between`.
  Each spells the contiguous `copy_from_slice` and the strided loop separately. `sendWalk` and
  `recvWalk` are the logical-order walks (`copy_self_region_regions` uses them for both
  out-of-place `AllToAllvTransposePlan` and `PointToPointTransposePlan` self-peer copies);
  production wire transfers (`transfer_region_regions`) use `permutedSendWalk` and
  `permutedRecvWalk` (`permuted_region_walk`) under an agreed wire axis permutation `w`.

The proofs.

- `advanceOuter_spec`: from an in-range cursor with a next run, one advance keeps the
  counters in range, adds one to their mixed-radix number, and preserves
  `offset = start + Σ counter * stride`. `cursorAt_spec` and `cursorAt_counter` iterate
  that result: the counters of run `p` are the outer digits of `p`.
- `cursorAt_off`: lane `i` of run `p` sits at `offset + i * runStride`, which is
  `Layout.off (payloadCoord (p * runLen + i))`. `cursorAt_runStart` is lane `0`, and
  `cursorAt_coord` reads that coordinate as `r.lo` plus the lane and the counters.
- `payloadCopy_pack`, `payloadCopy_unpack` (the same pairs swapped, `payloadCopy_unpack_swap`)
  and `betweenCopy_eq` give every lane's indices from that one coordinate. `slot_run`,
  `slot_inj`, `lane_coord` and `storage_inj` say each payload slot is one lane (by `/` and `%`),
  each lane is one coordinate, and distinct lanes write distinct storage positions.
- `pack_loop`, `unpack_loop` and `self_loop` add the trailing block `e * localLen` and the
  segment starts: the pack writes `PeerSlot.index` with `packValue`, the unpack reads
  `unpackIndex` and writes `dstSlot`, and the self copy reads `selfCopyValue`'s index and
  writes `dstSlot`.

The model uses `ℕ` indices and does not model sequential memory updates. `usize` overflow,
`max_offset`, the MPI `Count` limits, the `debug_assert`s and the `expect` paths are outside
it. Rust skips empty regions and zero extra counts. The nonempty-region proofs use
`Preflight` or an in-range slot; pack and unpack take `e : Fin extra`. The self-copy
formula takes `e : ℕ`; the Rust caller supplies its range.
-/

namespace PencilSpec.Algorithm.RegionWalk

open PencilSpec.Algorithm.ArrayLayout PencilSpec.Algorithm.Transpose PencilSpec.Algorithm.TransposeBuffer PencilSpec.Algorithm.TransposeDistributed PencilSpec.Algorithm.TransposeExchange

open Finset

/-! ## The loop -/

/-- The moving state of `advance_region`: the outer counters and the storage offset. Rust keeps
`counter` as `[usize; N]` and never touches entry `0`. -/
structure Cursor (n : ℕ) where
  /-- One counter per outer axis, the logical axes `1 ..< n + 1`. -/
  counter : Fin n → ℕ
  /-- The storage offset of the current run's first element. -/
  offset : ℕ

/-- `advance_region` over the outer axes, first axis first. An axis that can move counts up and
adds its stride; an axis that wraps first gives back `counter * stride`, resets to `0` and
carries into the rest. No outer axis left: nothing moves. -/
def advanceOuter : (n : ℕ) → (Fin n → ℕ) → (Fin n → ℕ) → Cursor n → Cursor n
  | 0, _, _, cur => cur
  | _ + 1, ext, stride, cur =>
    if cur.counter 0 + 1 < ext 0 then
      { counter := Fin.cons (cur.counter 0 + 1) (fun j => cur.counter j.succ)
        offset := cur.offset + stride 0 }
    else
      let rest := advanceOuter _ (fun j => ext j.succ) (fun j => stride j.succ)
        { counter := fun j => cur.counter j.succ
          offset := cur.offset - cur.counter 0 * stride 0 }
      { counter := Fin.cons 0 rest.counter
        offset := rest.offset }

/-- The fixed part of `RegionWalk` for `n + 1` spatial axes. -/
structure Walk (n : ℕ) where
  /-- Storage offset of the region's first corner inside one extra block. -/
  start : ℕ
  /-- Region extent along each logical axis. -/
  extent : Fin (n + 1) → ℕ
  /-- Storage stride of each logical axis. -/
  stride : Fin (n + 1) → ℕ

namespace Walk

variable {n : ℕ}

/-- `run_len`: the extent of logical axis `0`. -/
def runLen (w : Walk n) : ℕ := w.extent 0

/-- `run_stride`: the stride of logical axis `0`. -/
def runStride (w : Walk n) : ℕ := w.stride 0

/-- The extents of the outer axes `1 ..< n + 1`. -/
def outerExt (w : Walk n) : Fin n → ℕ := fun j => w.extent j.succ

/-- The strides of the outer axes `1 ..< n + 1`. -/
def outerStride (w : Walk n) : Fin n → ℕ := fun j => w.stride j.succ

/-- `outer_len`: the number of runs. -/
def outerLen (w : Walk n) : ℕ := ∏ j, w.outerExt j

/-- One call of `advance_region`. -/
def advance (w : Walk n) (cur : Cursor n) : Cursor n :=
  advanceOuter n w.outerExt w.outerStride cur

/-- The cursor of run `p`: zero counters at `start`, advanced `p` times. -/
def cursorAt (w : Walk n) : ℕ → Cursor n
  | 0 => { counter := fun _ => 0, offset := w.start }
  | p + 1 => w.advance (w.cursorAt p)

end Walk

/-- `region_walk`: the walk of region `r` inside the local layout `L`. -/
def regionWalk {n : ℕ} (L : Layout (n + 1)) (r : Region (n + 1)) : Walk n where
  start := L.off r.lo
  extent := r.ext
  stride := L.stride

/-- The checks `region_walk` makes before it builds a walk: the region lies inside the local
box and is nonempty on every axis. -/
structure Preflight {N : ℕ} (L : Layout N) (r : Region N) : Prop where
  /-- `requested.start >= local.start`. -/
  lo_le : ∀ a, L.lo a ≤ r.lo a
  /-- `requested.end <= local.end`. -/
  hi_le : ∀ a, r.hi a ≤ L.hi a
  /-- A zero length breaks the preflight. -/
  nonempty : ∀ a, r.lo a < r.hi a

/-- Storage index of lane `i` of the run at `offset`: `copy_from_slice` when the run is
contiguous, the strided loop otherwise. -/
def runIndex (runStride offset i : ℕ) : ℕ :=
  if runStride = 1 then offset + i else offset + i * runStride

/-- `copy_region_payload`'s `payload_offset` at run `p`: zero, then `+ run_len` per run. -/
def payloadStart (runLen : ℕ) : ℕ → ℕ
  | 0 => 0
  | p + 1 => payloadStart runLen p + runLen

/-- `copy_region_payload`, lane `i` of run `p`: the (read, write) indices inside the source and
destination slices. `payloadIsDestination` is `PAYLOAD_IS_DESTINATION`: `true` packs storage
into the payload, `false` unpacks the payload into storage. -/
def payloadCopy {n : ℕ} (w : Walk n) (payloadIsDestination : Bool) (p i : ℕ) : ℕ × ℕ :=
  if payloadIsDestination then
    (runIndex w.runStride (w.cursorAt p).offset i, payloadStart w.runLen p + i)
  else
    (payloadStart w.runLen p + i, runIndex w.runStride (w.cursorAt p).offset i)

/-- `copy_region_between`, lane `i` of run `p`: the source and destination indices.
Both walks advance between successive runs. The copy is contiguous only when both runs are. -/
def betweenCopy {n : ℕ} (ws wd : Walk n) (p i : ℕ) : ℕ × ℕ :=
  if ws.runStride = 1 ∧ wd.runStride = 1 then
    ((ws.cursorAt p).offset + i, (wd.cursorAt p).offset + i)
  else
    ((ws.cursorAt p).offset + i * ws.runStride, (wd.cursorAt p).offset + i * wd.runStride)

section Walks

variable {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)

/-- The logical-order `storage_walk` of the send region in the source layout.
`copy_self_region_regions` reads the self region with it; production wire
packing uses `permutedSendWalk` (`permuted_region_walk`) with an agreed wire
permutation `w`. -/
def sendWalk (c : Fin M → ℕ) (k : ℕ) : Walk n :=
  regionWalk (PS.layout c) (sendRegion PS PD t c k)

/-- The logical-order `storage_walk` of the receive region in the destination
layout. `copy_self_region_regions` writes the self region with it; production
wire unpacking uses `permutedRecvWalk` (`permuted_region_walk`) with an agreed
wire permutation `w`. -/
def recvWalk (c : Fin M → ℕ) (j : ℕ) : Walk n :=
  regionWalk (PD.layout c) (recvRegion PS PD t c j)

end Walks

/-! ## One advance -/

theorem finColOff_zero (n : ℕ) (d : Fin n → ℕ) : finColOff n d (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finColOff, ih]

/-- **One advance.** If the counters are in range and the current run is not the last, the
advance keeps the counters in range, moves to the next mixed-radix number, and keeps the offset
at `base + Σ counter * stride`. When an axis wraps, `counter + 1 = extent` and the next number
exists in the remaining axes, so the subtraction gives back exactly what that axis added. -/
theorem advanceOuter_spec (n : ℕ) (ext stride : Fin n → ℕ) (cur : Cursor n) (base : ℕ)
    (hc : ∀ j, cur.counter j < ext j) (hnext : finColOff n ext cur.counter + 1 < ∏ j, ext j)
    (ho : cur.offset = base + ∑ j, cur.counter j * stride j) :
    (∀ j, (advanceOuter n ext stride cur).counter j < ext j) ∧
      finColOff n ext (advanceOuter n ext stride cur).counter = finColOff n ext cur.counter + 1 ∧
      (advanceOuter n ext stride cur).offset =
        base + ∑ j, (advanceOuter n ext stride cur).counter j * stride j := by
  induction n generalizing base with
  | zero => simp [finColOff] at hnext
  | succ n ih =>
    obtain ⟨c, o⟩ := cur
    simp only at hc hnext ho ⊢
    rw [Fin.sum_univ_succ] at ho
    rw [finColOff, Fin.prod_univ_succ] at hnext
    by_cases hstep : c 0 + 1 < ext 0
    · simp only [advanceOuter, hstep, ↓reduceIte]
      refine ⟨?_, ?_, ?_⟩
      · intro j
        refine Fin.cases ?_ (fun j => ?_) j
        · simpa using hstep
        · simpa using hc j.succ
      · simp only [finColOff, Fin.cons_zero, Fin.cons_succ]
        omega
      · rw [Fin.sum_univ_succ]
        simp only [Fin.cons_zero, Fin.cons_succ]
        rw [ho, Nat.succ_mul]
        omega
    · have hc0 : c 0 + 1 = ext 0 := by have := hc 0; omega
      have htail : finColOff n (fun j => ext j.succ) (fun j => c j.succ) + 1 <
          ∏ j : Fin n, ext j.succ := by
        have h1 : ext 0 * (finColOff n (fun j => ext j.succ) (fun j => c j.succ) + 1) <
            ext 0 * ∏ j : Fin n, ext j.succ := by
          rw [Nat.mul_succ]; omega
        exact Nat.lt_of_mul_lt_mul_left h1
      obtain ⟨hb, hoff, hsum⟩ := ih (fun j => ext j.succ) (fun j => stride j.succ)
        ⟨fun j => c j.succ, o - c 0 * stride 0⟩ base (fun j => hc j.succ) htail
        (by simp only; omega)
      simp only [advanceOuter, hstep, ↓reduceIte]
      refine ⟨?_, ?_, ?_⟩
      · intro j
        refine Fin.cases ?_ (fun j => ?_) j
        · simp only [Fin.cons_zero]; omega
        · simpa using hb j
      · simp only [finColOff, Fin.cons_zero, Fin.cons_succ]
        simp only at hoff
        rw [hoff, Nat.mul_succ]
        omega
      · rw [Fin.sum_univ_succ]
        simp only [Fin.cons_zero, Fin.cons_succ, Nat.zero_mul, Nat.zero_add]
        exact hsum

/-- A length-1 outer axis carries at once: its counter stays `0` and its stride never enters
the offset, which is why `advance_region` subtracts before it adds. -/
theorem advanceOuter_unit (n : ℕ) (ext stride : Fin (n + 1) → ℕ) (cur : Cursor (n + 1))
    (hext : ext 0 = 1) (hc : cur.counter 0 = 0) :
    advanceOuter (n + 1) ext stride cur =
      { counter := Fin.cons 0 (advanceOuter n (fun j => ext j.succ) (fun j => stride j.succ)
            { counter := fun j => cur.counter j.succ, offset := cur.offset }).counter
        offset := (advanceOuter n (fun j => ext j.succ) (fun j => stride j.succ)
            { counter := fun j => cur.counter j.succ, offset := cur.offset }).offset } := by
  simp [advanceOuter, hext, hc]

/-- Rank 1: no outer axis, one run. -/
theorem outerLen_rank_one (w : Walk 0) : w.outerLen = 1 := by
  simp [Walk.outerLen]

/-! ## The cursor of run `p` -/

namespace Walk

variable {n : ℕ}

theorem outerExt_pos (w : Walk n) (h : 0 < w.outerLen) (j : Fin n) : 0 < w.outerExt j := by
  rcases Nat.eq_zero_or_pos (w.outerExt j) with h0 | hpos
  · have : w.outerLen = 0 := Finset.prod_eq_zero (Finset.mem_univ j) h0
    omega
  · exact hpos

/-- **The cursor of run `p`.** For every run, the counters are in range, their mixed-radix
number is `p`, and the offset is `start + Σ counter * stride`. -/
theorem cursorAt_spec (w : Walk n) (p : ℕ) (hp : p < w.outerLen) :
    (∀ j, (w.cursorAt p).counter j < w.outerExt j) ∧
      finColOff n w.outerExt (w.cursorAt p).counter = p ∧
      (w.cursorAt p).offset = w.start + ∑ j, (w.cursorAt p).counter j * w.outerStride j := by
  induction p with
  | zero =>
    refine ⟨fun j => w.outerExt_pos (by omega) j, finColOff_zero n _, ?_⟩
    simp [cursorAt]
  | succ p ih =>
    obtain ⟨hb, hoff, hsum⟩ := ih (by omega)
    obtain ⟨hb', hoff', hsum'⟩ := advanceOuter_spec n w.outerExt w.outerStride (w.cursorAt p)
      w.start hb (by rw [hoff]; exact hp) hsum
    exact ⟨hb', by rw [cursorAt, advance, hoff', hoff], hsum'⟩

/-- The counters of run `p` are the outer digits of `p`. -/
theorem cursorAt_counter (w : Walk n) (p : ℕ) (hp : p < w.outerLen) :
    (w.cursorAt p).counter = finColDecode n w.outerExt p := by
  obtain ⟨hb, hoff, -⟩ := w.cursorAt_spec p hp
  have hdec := finColDecode_finColOff n _ _ hb
  rw [hoff] at hdec
  exact hdec.symm

end Walk

/-! ## A run of `region_walk` -/

namespace Preflight

variable {N : ℕ} {L : Layout N} {r : Region N}

theorem ext_pos (h : Preflight L r) (a : Fin N) : 0 < r.ext a := by
  have := h.nonempty a
  unfold Region.ext
  omega

theorem inBox (h : Preflight L r) {g : Fin N → ℕ} (hg : g ∈ r.toSet) : L.inBox g :=
  fun a => ⟨le_trans (h.lo_le a) (hg a).1, lt_of_lt_of_le (hg a).2 (h.hi_le a)⟩

end Preflight

/-- The storage offset of a corner plus a local displacement. -/
theorem off_add {N : ℕ} (L : Layout N) (base d : Fin N → ℕ) (h : ∀ a, L.lo a ≤ base a) :
    L.off (fun a => base a + d a) = L.off base + ∑ a, d a * L.stride a := by
  unfold Layout.off
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun a _ => ?_)
  rw [Nat.sub_add_comm (h a), Nat.add_mul]

section Run

variable {n : ℕ} (L : Layout (n + 1)) (r : Region (n + 1))

/-- `outer_len * run_len` is the region's payload count. -/
theorem regionWalk_size : (regionWalk L r).outerLen * (regionWalk L r).runLen = r.size := by
  simp only [Walk.outerLen, Walk.outerExt, Walk.runLen, regionWalk, Region.size]
  rw [Fin.prod_univ_succ, Nat.mul_comm]

variable {L r}

/-- The coordinate of payload slot `p * runLen + i`: lane `i` on axis `0` and the outer
digits of `p` on the other axes. -/
theorem payloadCoord_run (h : Preflight L r) (p i : ℕ) (hi : i < (regionWalk L r).runLen) :
    r.payloadCoord (p * (regionWalk L r).runLen + i) =
      fun a => r.lo a + (Fin.cons i (finColDecode n (regionWalk L r).outerExt p) : Fin (n + 1) → ℕ) a := by
  have hrun : 0 < r.ext 0 := h.ext_pos 0
  change i < r.ext 0 at hi
  funext a
  simp only [Region.payloadCoord, finColDecode, Walk.runLen, regionWalk]
  rw [Nat.mul_comm p, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hi, Nat.mul_add_div hrun,
    Nat.div_eq_of_lt hi]
  rfl

/-- **The counters are the coordinate.** Payload slot `p * runLen + i` decodes to `r.lo` plus
lane `i` on axis `0` and the counters of run `p` on the outer axes. -/
theorem cursorAt_coord (h : Preflight L r) (p i : ℕ) (hp : p < (regionWalk L r).outerLen)
    (hi : i < (regionWalk L r).runLen) :
    r.payloadCoord (p * (regionWalk L r).runLen + i) =
      fun a => r.lo a + (Fin.cons i ((regionWalk L r).cursorAt p).counter : Fin (n + 1) → ℕ) a := by
  rw [payloadCoord_run h p i hi, (regionWalk L r).cursorAt_counter p hp]

/-- **The run of the walk.** The storage offset of lane `i` of run `p` is the storage offset of
the coordinate that payload slot `p * runLen + i` decodes to. -/
theorem cursorAt_off (h : Preflight L r) (p i : ℕ) (hp : p < (regionWalk L r).outerLen)
    (hi : i < (regionWalk L r).runLen) :
    ((regionWalk L r).cursorAt p).offset + i * (regionWalk L r).runStride =
      L.off (r.payloadCoord (p * (regionWalk L r).runLen + i)) := by
  rw [payloadCoord_run h p i hi, off_add L r.lo _ h.lo_le, Fin.sum_univ_succ]
  obtain ⟨-, -, hsum⟩ := (regionWalk L r).cursorAt_spec p hp
  rw [hsum, (regionWalk L r).cursorAt_counter p hp]
  simp only [Fin.cons_zero, Fin.cons_succ, Walk.outerStride, Walk.runStride, regionWalk]
  omega

/-- The offset of run `p` is the storage offset of the run's first coordinate. -/
theorem cursorAt_runStart (h : Preflight L r) (p : ℕ) (hp : p < (regionWalk L r).outerLen) :
    ((regionWalk L r).cursorAt p).offset = L.off (r.payloadCoord (p * (regionWalk L r).runLen)) := by
  have := cursorAt_off h p 0 hp (h.ext_pos 0)
  simpa using this

end Run

/-! ## The copies -/

theorem runIndex_eq (runStride offset i : ℕ) :
    runIndex runStride offset i = offset + i * runStride := by
  unfold runIndex
  split
  · subst runStride; rw [Nat.mul_one]
  · rfl

theorem payloadStart_eq (runLen p : ℕ) : payloadStart runLen p = p * runLen := by
  induction p with
  | zero => simp [payloadStart]
  | succ p ih => rw [payloadStart, ih, Nat.succ_mul]

/-- Pack and unpack use the same index pairs in opposite directions. -/
theorem payloadCopy_unpack_swap {n : ℕ} (w : Walk n) (p i : ℕ) :
    payloadCopy w false p i = (payloadCopy w true p i).swap := rfl

section Copy

variable {n : ℕ} {L : Layout (n + 1)} {r : Region (n + 1)}

/-- Lane `i` of run `p` is payload slot `p * runLen + i`, inside the region. -/
theorem slot_lt (L : Layout (n + 1)) (p i : ℕ) (hp : p < (regionWalk L r).outerLen)
    (hi : i < (regionWalk L r).runLen) : p * (regionWalk L r).runLen + i < r.size := by
  rw [← regionWalk_size L r]
  calc p * (regionWalk L r).runLen + i < p * (regionWalk L r).runLen + (regionWalk L r).runLen :=
        Nat.add_lt_add_left hi _
    _ = (p + 1) * (regionWalk L r).runLen := (Nat.succ_mul _ _).symm
    _ ≤ (regionWalk L r).outerLen * (regionWalk L r).runLen :=
        Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hp)

/-- Every payload slot `k` is lane `k % runLen` of run `k / runLen`. -/
theorem slot_run (h : Preflight L r) (k : ℕ) (hk : k < r.size) :
    k / (regionWalk L r).runLen < (regionWalk L r).outerLen ∧
      k % (regionWalk L r).runLen < (regionWalk L r).runLen ∧
      k / (regionWalk L r).runLen * (regionWalk L r).runLen + k % (regionWalk L r).runLen = k := by
  have hrun : 0 < (regionWalk L r).runLen := h.ext_pos 0
  rw [← regionWalk_size L r] at hk
  exact ⟨Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm]), Nat.mod_lt _ hrun, Nat.div_add_mod' k _⟩

/-- Distinct lanes are distinct payload slots. -/
theorem slot_inj (h : Preflight L r) {p i p' i' : ℕ} (hi : i < (regionWalk L r).runLen)
    (hi' : i' < (regionWalk L r).runLen)
    (heq : p * (regionWalk L r).runLen + i = p' * (regionWalk L r).runLen + i') :
    p = p' ∧ i = i' := by
  have hrun : 0 < (regionWalk L r).runLen := h.ext_pos 0
  have hdiv := congrArg (· / (regionWalk L r).runLen) heq
  have hmod := congrArg (· % (regionWalk L r).runLen) heq
  simp only [Nat.mul_comm _ (regionWalk L r).runLen, Nat.mul_add_div hrun, Nat.div_eq_of_lt hi,
    Nat.div_eq_of_lt hi', Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hi,
    Nat.mod_eq_of_lt hi'] at hdiv hmod
  exact ⟨by simpa using hdiv, hmod⟩

/-- Every lane is the lane of a coordinate of the region. -/
theorem lane_coord (h : Preflight L r) {p i : ℕ} (hp : p < (regionWalk L r).outerLen)
    (hi : i < (regionWalk L r).runLen) :
    ∃ g ∈ r.toSet, r.payload g / (regionWalk L r).runLen = p ∧
      r.payload g % (regionWalk L r).runLen = i := by
  have hk := slot_lt L p i hp hi
  have hrun : 0 < (regionWalk L r).runLen := h.ext_pos 0
  refine ⟨r.payloadCoord (p * (regionWalk L r).runLen + i),
    Region.payloadCoord_mem r h.ext_pos _ hk, ?_⟩
  rw [Region.payload_payloadCoord r h.ext_pos _ hk, Nat.mul_comm p, Nat.mul_add_div hrun,
    Nat.div_eq_of_lt hi, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hi]
  exact ⟨Nat.add_zero p, rfl⟩

/-- **The pack.** Lane `i` of run `p` reads the storage offset of the coordinate that payload
slot `p * runLen + i` decodes to and writes that payload slot, for both copy forms. -/
theorem payloadCopy_pack (h : Preflight L r) (p i : ℕ) (hp : p < (regionWalk L r).outerLen)
    (hi : i < (regionWalk L r).runLen) :
    payloadCopy (regionWalk L r) true p i =
      (L.off (r.payloadCoord (p * (regionWalk L r).runLen + i)),
        p * (regionWalk L r).runLen + i) := by
  simp only [payloadCopy, ↓reduceIte, runIndex_eq, payloadStart_eq, cursorAt_off h p i hp hi]

/-- **The unpack.** The same pair as the pack, read and write swapped. -/
theorem payloadCopy_unpack (h : Preflight L r) (p i : ℕ) (hp : p < (regionWalk L r).outerLen)
    (hi : i < (regionWalk L r).runLen) :
    payloadCopy (regionWalk L r) false p i =
      (p * (regionWalk L r).runLen + i,
        L.off (r.payloadCoord (p * (regionWalk L r).runLen + i))) := by
  rw [payloadCopy_unpack_swap, payloadCopy_pack h p i hp hi, Prod.swap_prod_mk]

/-- The lane that holds coordinate `g`: the pack reads `off g` and writes `payload g`. -/
theorem payloadCopy_pack_coord (h : Preflight L r) {g : Fin (n + 1) → ℕ} (hg : g ∈ r.toSet) :
    payloadCopy (regionWalk L r) true (r.payload g / (regionWalk L r).runLen)
        (r.payload g % (regionWalk L r).runLen) = (L.off g, r.payload g) := by
  obtain ⟨hp, hi, hk⟩ := slot_run h (r.payload g) (Region.payload_lt r g hg)
  rw [payloadCopy_pack h _ _ hp hi, hk, Region.payloadCoord_payload r g hg]

/-- Distinct lanes of one region have distinct storage offsets. -/
theorem storage_inj (h : Preflight L r) {p i p' i' : ℕ} (hp : p < (regionWalk L r).outerLen)
    (hi : i < (regionWalk L r).runLen) (hp' : p' < (regionWalk L r).outerLen)
    (hi' : i' < (regionWalk L r).runLen)
    (heq : L.off (r.payloadCoord (p * (regionWalk L r).runLen + i)) =
      L.off (r.payloadCoord (p' * (regionWalk L r).runLen + i'))) :
    p = p' ∧ i = i' := by
  have hk := slot_lt L p i hp hi
  have hk' := slot_lt L p' i' hp' hi'
  have hd : ∀ a, 0 < r.ext a := h.ext_pos
  have hcoord := Layout.off_injOn L (h.inBox (Region.payloadCoord_mem r hd _ hk))
    (h.inBox (Region.payloadCoord_mem r hd _ hk')) heq
  have hslot := congrArg r.payload hcoord
  rw [Region.payload_payloadCoord r hd _ hk, Region.payload_payloadCoord r hd _ hk'] at hslot
  exact slot_inj h hi hi' hslot

end Copy

/-! ## Three-dimensional payload tiles (historical strip model)

For a contiguous third storage axis, visiting a strip of adjacent `z` values at
each `(x,y)` keeps the logical payload column-major. Production
`copy_region_payload` and `copy_region_between` in `transpose.rs` now use the
cache-oblivious 2D divide-and-conquer paths formalized in `Oblivious2D` below. -/
section Tiles

variable {L : Layout 3} {r : Region 3} {width : ℕ}

/-- A valid strip and a lane in that strip determine one coordinate, including
when the last strip is shorter than `width`. -/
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

/-- A tile visits run `z * extent[1] + y`. Its computed storage index and
payload index are exactly those of the original walk in both directions. -/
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
  have hz : z < r.ext 2 := by
    have := (lt_min_iff.mp clip).2
    unfold z; omega
  have hp : p < (regionWalk L r).outerLen := by
    rw [Walk.outerLen, Fin.prod_univ_two]
    change z * r.ext 1 + y < r.ext 1 * r.ext 2
    rw [Nat.mul_comm (r.ext 1)]
    exact lt_of_lt_of_le (Nat.add_lt_add_left hy _) (by
      rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hz)
  have coord := (regionWalk L r).cursorAt_counter p hp
  have cy : ((regionWalk L r).cursorAt p).counter 0 = y := by
    rw [coord]; change (z * r.ext 1 + y) % r.ext 1 = y
    rw [Nat.mul_comm z, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hy]
  have cz : ((regionWalk L r).cursorAt p).counter 1 = z := by
    rw [coord]; change ((z * r.ext 1 + y) / r.ext 1) % r.ext 2 = z
    rw [Nat.mul_comm z, Nat.mul_add_div (h.ext_pos 1), Nat.div_eq_of_lt hy,
      Nat.add_zero, Nat.mod_eq_of_lt hz]
  have off : ((regionWalk L r).cursorAt p).offset + x * L.stride 0 = storage := by
    rw [((regionWalk L r).cursorAt_spec p hp).2.2, Fin.sum_univ_two, cy, cz]
    change L.off r.lo + (y * L.stride 1 + z * L.stride 2) + x * L.stride 0 = storage
    rw [unit, Nat.mul_one]; unfold storage; omega
  refine ⟨slot_lt L p x hp hx, ?_, ?_⟩ <;>
    simp only [payloadCopy, runIndex_eq, payloadStart_eq, ↓reduceIte] <;>
    rw [show (regionWalk L r).runStride = L.stride 0 from rfl, off] <;> rfl

/-- Inverse of the flattened `(z,y,x)` index. Together with `strip_unique`
this supplies the unique tile visit for every slot. -/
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

/-! ## Cache-oblivious 2D divide-and-conquer region transfers

Production `transpose.rs::copy_region_payload` and `transpose.rs::copy_region_between`
replace fixed strip tiling with recursive halving `copy_2d_oblivious_copy`
(via `copy_2d_oblivious_with`, `RECURSION_BASE = 16`). Below we model the full
recursive visitation order (`obliviousVisit`), prove it visits every
`(r, c) ∈ [r0, r0 + dr) × [c0, c0 + dc)` exactly once (`obliviousVisit_perm`,
`obliviousVisit_nodup`, `obliviousVisit_mem_iff`), and prove that every
`Strided2d` construction in `copy_region_payload` and `copy_region_between`
yields the exact `(storage, payload)` or `(src_storage, dst_storage)` offset
pair of `payloadCopy` / `betweenCopy`. -/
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

/-- Exact `(src_offset, dst_offset)` formula evaluated for each `(r, c)` in the
base case of `copy_2d_oblivious_with` for a `Strided2d` descriptor. -/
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

/-- Full recursive completeness: `obliviousVisit` is a permutation of the
row-major rectangle `[r0, r0 + dr) × [c0, c0 + dc)`. -/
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

/-- Every coordinate in `[r0, r0 + dr) × [c0, c0 + dc)` is visited by
`obliviousVisit`, and no out-of-range coordinate is visited. -/
theorem obliviousVisit_mem_iff (r0 dr c0 dc r c : ℕ) :
    (r, c) ∈ obliviousVisit r0 dr c0 dc ↔ r0 ≤ r ∧ r < r0 + dr ∧ c0 ≤ c ∧ c < c0 + dc :=
  (obliviousVisit_perm r0 dr c0 dc).mem_iff.trans (rectCoords_mem_iff r0 dr c0 dc r c)

/-- `obliviousVisit` visits every coordinate at most once (no duplicate writes). -/
theorem obliviousVisit_nodup (r0 dr c0 dc : ℕ) : (obliviousVisit r0 dr c0 dc).Nodup :=
  (obliviousVisit_perm r0 dr c0 dc).nodup_iff.mpr (rectCoords_nodup r0 dr c0 dc)

/-- Recursive halving at `mid = lo + (hi - lo) / 2` partitions a non-singleton
range `[lo, hi)` into two strictly smaller, disjoint, exhaustive subranges. -/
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

/-- 3D payload `copy_2d_oblivious_copy` with `stride[1] = 1` visits the exact same
`(storage, payload)` index pair as `payloadCopy (regionWalk L r)` in both
packing (`true`) and unpacking (`false`) directions. -/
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
  have hp : p < (regionWalk L r).outerLen := by
    rw [Walk.outerLen, Fin.prod_univ_two]
    change z * r.ext 1 + y < r.ext 1 * r.ext 2
    rw [Nat.mul_comm (r.ext 1)]
    exact lt_of_lt_of_le (Nat.add_lt_add_left hy _) (by
      rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hz)
  have coord := (regionWalk L r).cursorAt_counter p hp
  have cy : ((regionWalk L r).cursorAt p).counter 0 = y := by
    rw [coord]; change (z * r.ext 1 + y) % r.ext 1 = y
    rw [Nat.mul_comm z, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hy]
  have cz : ((regionWalk L r).cursorAt p).counter 1 = z := by
    rw [coord]; change ((z * r.ext 1 + y) / r.ext 1) % r.ext 2 = z
    rw [Nat.mul_comm z, Nat.mul_add_div (h.ext_pos 1), Nat.div_eq_of_lt hy,
      Nat.add_zero, Nat.mod_eq_of_lt hz]
  have hoff : ((regionWalk L r).cursorAt p).offset + x * L.stride 0 = srcPack := by
    rw [((regionWalk L r).cursorAt_spec p hp).2.2, Fin.sum_univ_two, cy, cz]
    change L.off r.lo + (y * L.stride 1 + z * L.stride 2) + x * L.stride 0 = srcPack
    rw [unit, Nat.mul_one]
    unfold srcPack sBase
    omega
  have hslot : p * r.ext 0 + x = dstPack := by
    unfold dstPack pBase plane p
    rw [Nat.add_mul, Nat.mul_comm (z * r.ext 1), Nat.mul_left_comm]
  have hsrcUnpack : srcUnpack = dstPack := by
    unfold srcUnpack dstPack; omega
  have hdstUnpack : dstUnpack = srcPack := by
    unfold dstUnpack srcPack; omega
  constructor
  · simp only [payloadCopy, runIndex_eq, payloadStart_eq, ↓reduceIte]
    rw [show (regionWalk L r).runStride = L.stride 0 from rfl, hoff]
    change (srcPack, p * r.ext 0 + x) = (srcPack, dstPack)
    rw [hslot]
  · simp only [payloadCopy, runIndex_eq, payloadStart_eq, Bool.false_eq_true, ↓reduceIte]
    rw [show (regionWalk L r).runStride = L.stride 0 from rfl, hoff]
    change (p * r.ext 0 + x, srcPack) = (srcUnpack, dstUnpack)
    rw [hslot, hsrcUnpack, hdstUnpack]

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
  have hstrip := strip_offsets (width := 1) h unit z 0 y x
    (by simp; omega) hy hx
  simp only [Nat.mul_one, Nat.add_zero] at hstrip
  have hst : L.off r.lo + y * L.stride 1 + x * L.stride 0 + z = srcPack := by
    unfold srcPack sBase; omega
  have hpl : (z * r.ext 1 + y) * r.ext 0 + x = dstPack := by
    unfold dstPack pBase plane
    rw [Nat.add_mul, Nat.mul_comm (z * r.ext 1), Nat.mul_left_comm]
    omega
  have hsu : srcUnpack = dstPack := by unfold srcUnpack dstPack; omega
  have hdu : dstUnpack = srcPack := by unfold dstUnpack srcPack; omega
  refine ⟨?_, ?_⟩
  · simpa only [p, hst, hpl] using hstrip.2.1
  · simpa only [p, hst, hpl, hsu, hdu] using hstrip.2.2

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
  have hp : y < (regionWalk L r).outerLen := by
    rw [Walk.outerLen, Fin.prod_univ_one]
    exact hy
  have coord := (regionWalk L r).cursorAt_counter y hp
  have cy : ((regionWalk L r).cursorAt y).counter 0 = y := by
    rw [coord]; change y % r.ext 1 = y; exact Nat.mod_eq_of_lt hy
  have hoff : ((regionWalk L r).cursorAt y).offset + x * L.stride 0 = srcPack := by
    rw [((regionWalk L r).cursorAt_spec y hp).2.2, Fin.sum_univ_one, cy]
    change L.off r.lo + y * L.stride 1 + x * L.stride 0 = srcPack
    rw [unit, Nat.mul_one]
  have hsu : srcUnpack = dstPack := by unfold srcUnpack dstPack; omega
  have hdu : dstUnpack = srcPack := by unfold dstUnpack srcPack; omega
  constructor
  · simp only [payloadCopy, runIndex_eq, payloadStart_eq, ↓reduceIte]
    rw [show (regionWalk L r).runStride = L.stride 0 from rfl, hoff]
    rfl
  · simp only [payloadCopy, runIndex_eq, payloadStart_eq, Bool.false_eq_true, ↓reduceIte]
    rw [show (regionWalk L r).runStride = L.stride 0 from rfl, hoff]
    change (dstPack, srcPack) = (srcUnpack, dstUnpack)
    rw [hsu, hdu]

/-- All six 3D `copy_region_between` `copy_2d_oblivious_copy` paths visit the exact
`(src_storage, dst_storage)` offset pair of `betweenCopy`. -/
theorem oblivious_between_3d_offsets {Ls Ld : Layout 3} {r : Region 3}
    (hs : Preflight Ls r) (hd : Preflight Ld r)
    {x y z : ℕ} (hx : x < r.ext 0) (hy : y < r.ext 1) (hz : z < r.ext 2) :
    let p := z * r.ext 1 + y
    let srcOff := Ls.off r.lo + x * Ls.stride 0 + y * Ls.stride 1 + z * Ls.stride 2
    let dstOff := Ld.off r.lo + x * Ld.stride 0 + y * Ld.stride 1 + z * Ld.stride 2
    betweenCopy (regionWalk Ls r) (regionWalk Ld r) p x = (srcOff, dstOff) := by
  intro p srcOff dstOff
  have hp : p < (regionWalk Ls r).outerLen := by
    rw [Walk.outerLen, Fin.prod_univ_two]
    change z * r.ext 1 + y < r.ext 1 * r.ext 2
    rw [Nat.mul_comm (r.ext 1)]
    exact lt_of_lt_of_le (Nat.add_lt_add_left hy _) (by
      rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hz)
  have hpD : p < (regionWalk Ld r).outerLen := hp
  have calcOff (L : Layout 3) (hL : Preflight L r) (hpL : p < (regionWalk L r).outerLen) :
      ((regionWalk L r).cursorAt p).offset + x * L.stride 0 =
        L.off r.lo + x * L.stride 0 + y * L.stride 1 + z * L.stride 2 := by
    have coord := (regionWalk L r).cursorAt_counter p hpL
    have cy : ((regionWalk L r).cursorAt p).counter 0 = y := by
      rw [coord]; change (z * r.ext 1 + y) % r.ext 1 = y
      rw [Nat.mul_comm z, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hy]
    have cz : ((regionWalk L r).cursorAt p).counter 1 = z := by
      rw [coord]; change ((z * r.ext 1 + y) / r.ext 1) % r.ext 2 = z
      rw [Nat.mul_comm z, Nat.mul_add_div (hL.ext_pos 1), Nat.div_eq_of_lt hy,
        Nat.add_zero, Nat.mod_eq_of_lt hz]
    rw [((regionWalk L r).cursorAt_spec p hpL).2.2, Fin.sum_univ_two, cy, cz]
    change L.off r.lo + (y * L.stride 1 + z * L.stride 2) + x * L.stride 0 = _
    omega
  unfold betweenCopy
  have hsrc := calcOff Ls hs hp
  have hdst := calcOff Ld hd hpD
  split
  · next hone =>
    change Ls.stride 0 = 1 ∧ Ld.stride 0 = 1 at hone
    rw [hone.1, Nat.mul_one] at hsrc
    rw [hone.2, Nat.mul_one] at hdst
    rw [hsrc, hdst]
    simp only [srcOff, dstOff, hone.1, hone.2, Nat.mul_one]
  · rw [show (regionWalk Ls r).runStride = Ls.stride 0 from rfl,
      show (regionWalk Ld r).runStride = Ld.stride 0 from rfl, hsrc, hdst]

/-- Exact verification of all six `Strided2d` constructions in 3D
`transpose.rs::copy_region_between` (unified over all six distinct unit-stride
axis pairs `(0,1), (1,0), (0,2), (2,0), (1,2), (2,1)`) against `betweenCopy`. -/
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
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro hs0 hd1
    rw [hbase]; simp only [strided2dOffsets, hs0, hd1, Nat.mul_one, Prod.mk.injEq]; omega
  · intro hd0 hs1
    rw [hbase]; simp only [strided2dOffsets, hd0, hs1, Nat.mul_one, Prod.mk.injEq]; omega
  · intro hs0 hd2
    rw [hbase]; simp only [strided2dOffsets, hs0, hd2, Nat.mul_one, Prod.mk.injEq]; omega
  · intro hd0 hs2
    rw [hbase]; simp only [strided2dOffsets, hd0, hs2, Nat.mul_one, Prod.mk.injEq]; omega
  · intro hs1 hd2
    rw [hbase]; simp only [strided2dOffsets, hs1, hd2, Nat.mul_one]
  · intro hs2 hd1
    rw [hbase]; simp only [strided2dOffsets, hs2, hd1, Nat.mul_one, Prod.mk.injEq]; omega

end Oblivious2D

section Between

variable {n : ℕ} {Ls Ld : Layout (n + 1)} {r : Region (n + 1)}

/-- **The direct copy.** Lane `i` of run `p` of `copy_region_between` reads the source storage
offset and writes the destination storage offset of the same coordinate, the one payload slot
`p * runLen + i` decodes to, for both copy forms. -/
theorem betweenCopy_eq (hs : Preflight Ls r) (hd : Preflight Ld r) (p i : ℕ)
    (hp : p < (regionWalk Ls r).outerLen) (hi : i < (regionWalk Ls r).runLen) :
    betweenCopy (regionWalk Ls r) (regionWalk Ld r) p i =
      (Ls.off (r.payloadCoord (p * (regionWalk Ls r).runLen + i)),
        Ld.off (r.payloadCoord (p * (regionWalk Ls r).runLen + i))) := by
  have hsrc := cursorAt_off hs p i hp hi
  have hdst := cursorAt_off hd p i hp hi
  unfold betweenCopy
  split
  · next hone =>
    rw [hone.1] at hsrc
    rw [hone.2] at hdst
    simp only [Nat.mul_one] at hsrc hdst
    rw [hsrc, hdst]
    rfl
  · rw [hsrc, hdst]
    rfl

/-- The lane that holds coordinate `g` copies `Ls.off g` to `Ld.off g`. -/
theorem betweenCopy_coord (hs : Preflight Ls r) (hd : Preflight Ld r) {g : Fin (n + 1) → ℕ}
    (hg : g ∈ r.toSet) :
    betweenCopy (regionWalk Ls r) (regionWalk Ld r) (r.payload g / (regionWalk Ls r).runLen)
        (r.payload g % (regionWalk Ls r).runLen) = (Ls.off g, Ld.off g) := by
  obtain ⟨hp, hi, hk⟩ := slot_run hs (r.payload g) (Region.payload_lt r g hg)
  rw [betweenCopy_eq hs hd _ _ hp hi, hk, Region.payloadCoord_payload r g hg]

end Between

/-! ## Wire-axis permutation invariance (`permuted_region_walk` / `choose_wire_permutation`)

Production `transpose.rs::permuted_region_walk` packs and unpacks each peer
rectangle in an agreed wire axis order `w` chosen from `(source.permutation(),
destination.permutation())` by `choose_wire_permutation`. Re-indexing both
layouts and the shared rectangle by `w` preserves storage offsets, preflight
validity, and elementwise pack/unpack round-trip, while ensuring `runStride = 1`
(contiguous `memcpy`) on the side matching `w`. -/
section WirePermutation

/-- Re-indexes a layout's logical axes by wire permutation `w`: wire axis `k`
denotes logical axis `w k`, and memory position `m` holds wire axis
`w.symm (L.perm m)`. -/
def permuteLayout {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) : Layout N where
  lo k := L.lo (w k)
  hi k := L.hi (w k)
  perm := L.perm.trans w.symm

/-- Re-indexes a region's logical axes by wire permutation `w`. -/
def permuteRegion {N : ℕ} (w : Equiv.Perm (Fin N)) (r : Region N) : Region N where
  lo k := r.lo (w k)
  hi k := r.hi (w k)

/-- Re-indexing by `w` leaves every logical coordinate's storage offset unchanged. -/
theorem permuteLayout_off {N : ℕ} (w : Equiv.Perm (Fin N)) (L : Layout N) (g : Fin N → ℕ) :
    (permuteLayout w L).off (g ∘ w) = L.off g := by
  rw [Layout.off_eq_finColMajor_mem, Layout.off_eq_finColMajor_mem]
  have hExt : (permuteLayout w L).memExt = L.memExt := by
    funext p; simp [Layout.memExt, Layout.ext, permuteLayout]
  have hIdx : (permuteLayout w L).memIdx (g ∘ w) = L.memIdx g := by
    funext p; simp [Layout.memIdx, permuteLayout]
  rw [hExt, hIdx]

/-- Re-indexing by `w` preserves `Preflight`. -/
theorem Preflight.permute {N : ℕ} (w : Equiv.Perm (Fin N)) {L : Layout N} {r : Region N}
    (h : Preflight L r) : Preflight (permuteLayout w L) (permuteRegion w r) where
  lo_le k := h.lo_le (w k)
  hi_le k := h.hi_le (w k)
  nonempty k := h.nonempty (w k)

/-- Re-indexing by `w` preserves the region's element count (`size`). -/
theorem permuteRegion_size {N : ℕ} (w : Equiv.Perm (Fin N)) (r : Region N) :
    (permuteRegion w r).size = r.size := by
  unfold Region.size Region.ext permuteRegion
  exact Fintype.prod_equiv w _ _ (fun _ => rfl)

/-- Membership in `r.toSet` transfers to `g ∘ w ∈ (permuteRegion w r).toSet`. -/
theorem mem_permuteRegion_toSet {N : ℕ} (w : Equiv.Perm (Fin N)) {r : Region N}
    {g : Fin N → ℕ} (hg : g ∈ r.toSet) : (g ∘ w) ∈ (permuteRegion w r).toSet :=
  fun k => hg (w k)

/-- Choosing `w = L.perm` makes wire axis `0` unit-stride (`runStride = 1`, contiguous `memcpy`). -/
theorem permuteLayout_self_stride_zero {n : ℕ} (L : Layout (n + 1)) :
    (permuteLayout L.perm L).stride 0 = 1 := by
  have hperm : (permuteLayout L.perm L).perm = Equiv.refl (Fin (n + 1)) := by
    ext p; simp [permuteLayout]
  have h0 : (permuteLayout L.perm L).stride ((permuteLayout L.perm L).perm 0) =
      ∏ q ∈ Finset.univ.filter (fun q : Fin (n + 1) => q < 0), (permuteLayout L.perm L).memExt q :=
    Layout.stride_perm (permuteLayout L.perm L) 0
  rw [hperm] at h0
  simpa using h0

/-- For any agreed wire permutation `w` and any logical point `g ∈ r.toSet`,
packing via `regionWalk (permuteLayout w Ls) (permuteRegion w r)` writes
`Ls.off g` to payload slot `s`, and unpacking via `regionWalk (permuteLayout w Ld)
(permuteRegion w r)` reads that exact payload slot `s` and writes `Ld.off g`. -/
theorem permuted_pack_unpack_roundtrip {n : ℕ} (w : Equiv.Perm (Fin (n + 1)))
    {Ls Ld : Layout (n + 1)} {r : Region (n + 1)}
    (hs : Preflight Ls r) (hd : Preflight Ld r) {g : Fin (n + 1) → ℕ} (hg : g ∈ r.toSet) :
    let rw := permuteRegion w r
    let ws := regionWalk (permuteLayout w Ls) rw
    let wd := regionWalk (permuteLayout w Ld) rw
    let s := rw.payload (g ∘ w)
    payloadCopy ws true (s / ws.runLen) (s % ws.runLen) = (Ls.off g, s) ∧
    payloadCopy wd false (s / wd.runLen) (s % wd.runLen) = (s, Ld.off g) := by
  intro rw ws wd s
  have hgw : g ∘ w ∈ rw.toSet := mem_permuteRegion_toSet w hg
  have hps : Preflight (permuteLayout w Ls) rw := hs.permute w
  have hpd : Preflight (permuteLayout w Ld) rw := hd.permute w
  constructor
  · rw [payloadCopy_pack_coord hps hgw, permuteLayout_off]
  · rw [payloadCopy_unpack_swap, payloadCopy_pack_coord hpd hgw, permuteLayout_off]
    rfl

end WirePermutation

/-! ## The walks of a distributed transpose -/

/-- A nonempty region is nonempty on every axis. -/
theorem lo_lt_hi_of_size_pos {N : ℕ} (r : Region N) (h : 0 < r.size) (a : Fin N) :
    r.lo a < r.hi a := by
  rcases Nat.eq_zero_or_pos (r.ext a) with h0 | hpos
  · have : r.size = 0 := Finset.prod_eq_zero (Finset.mem_univ a) h0
    omega
  · unfold Region.ext at hpos
    omega

theorem lo_lt_hi_of_mem {N : ℕ} (r : Region N) {g : Fin N → ℕ} (hg : g ∈ r.toSet) (a : Fin N) :
    r.lo a < r.hi a :=
  lt_of_le_of_lt (hg a).1 (hg a).2

/-- An intersection region passes the preflight against the left box. -/
theorem preflight_inter_left {N : ℕ} (R R' : Region N) (perm : Equiv.Perm (Fin N))
    (hne : ∀ a, (R.inter R').lo a < (R.inter R').hi a) : Preflight (R.layout perm) (R.inter R') :=
  ⟨fun _ => le_max_left _ _, fun _ => min_le_left _ _, hne⟩

/-- An intersection region passes the preflight against the right box. -/
theorem preflight_inter_right {N : ℕ} (R R' : Region N) (perm : Equiv.Perm (Fin N))
    (hne : ∀ a, (R.inter R').lo a < (R.inter R').hi a) : Preflight (R'.layout perm) (R.inter R') :=
  ⟨fun _ => le_max_right _ _, fun _ => min_le_right _ _, hne⟩

section Pencil

variable {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)

/-- Wire-permuted `storage_walk` (`transpose.rs::permuted_region_walk`) that
`transfer_region_regions` packs with under agreed wire axis order `w`. -/
def permutedSendWalk (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (k : ℕ) : Walk n :=
  regionWalk (permuteLayout w (PS.layout c)) (permuteRegion w (sendRegion PS PD t c k))

/-- Wire-permuted `storage_walk` (`transpose.rs::permuted_region_walk`) that
`transfer_region_regions` unpacks with under agreed wire axis order `w`. -/
def permutedRecvWalk (w : Equiv.Perm (Fin (n + 1))) (c : Fin M → ℕ) (j : ℕ) : Walk n :=
  regionWalk (permuteLayout w (PD.layout c)) (permuteRegion w (recvRegion PS PD t c j))

/-- The modeled pack lane for peer `k`, trailing index `e` and payload slot `s` reads
`packValue` from source storage and has the write index `PeerSlot.index` for that slot. -/
theorem pack_loop {α : Type} (cS : Fin M → ℕ) (extra : ℕ) (k : Fin (PS.parts t)) (e : Fin extra)
    (s : Fin (sendSize PS PD t cS k)) (src : (Fin M → ℕ) → ℕ → α) :
    s.val / (sendWalk PS PD t cS k).runLen < (sendWalk PS PD t cS k).outerLen ∧
      s.val % (sendWalk PS PD t cS k).runLen < (sendWalk PS PD t cS k).runLen ∧
      src cS (e.val * (PS.layout cS).localLen +
          (payloadCopy (sendWalk PS PD t cS k) true (s.val / (sendWalk PS PD t cS k).runLen)
            (s.val % (sendWalk PS PD t cS k).runLen)).1) =
        packValue PS PD t cS extra k e s src ∧
      sendSegStart PS PD t cS extra k.val e.val +
          (payloadCopy (sendWalk PS PD t cS k) true (s.val / (sendWalk PS PD t cS k).runLen)
            (s.val % (sendWalk PS PD t cS k).runLen)).2 =
        PeerSlot.index (⟨k, e, s⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t cS)) := by
  have hs : s.val < (sendRegion PS PD t cS k).size := s.isLt
  have h : Preflight (PS.layout cS) (sendRegion PS PD t cS k) :=
    preflight_inter_left _ _ _
      (lo_lt_hi_of_size_pos _ (Nat.lt_of_le_of_lt (Nat.zero_le _) hs))
  obtain ⟨hp, hi, hk⟩ := slot_run h s.val hs
  refine ⟨hp, hi, ?_, ?_⟩
  · simp only [sendWalk, payloadCopy_pack h _ _ hp hi, hk, packValue]
  · simp only [sendWalk, payloadCopy_pack h _ _ hp hi, hk, sendIndex_seg]

/-- The modeled unpack lane for peer `j`, trailing index `e` and coordinate `g` has read
index `unpackIndex` in the receive buffer and write index `dstSlot` in destination storage. -/
theorem unpack_loop (c : Fin M → ℕ) (extra : ℕ) (j : Fin (PS.parts t)) (e : Fin extra)
    {g : Fin (n + 1) → ℕ} (hg : g ∈ (recvRegion PS PD t c j).toSet) :
    (recvRegion PS PD t c j).payload g / (recvWalk PS PD t c j).runLen <
        (recvWalk PS PD t c j).outerLen ∧
      (recvRegion PS PD t c j).payload g % (recvWalk PS PD t c j).runLen <
        (recvWalk PS PD t c j).runLen ∧
      recvSegStart PS PD t c extra j.val e.val +
          (payloadCopy (recvWalk PS PD t c j) false
            ((recvRegion PS PD t c j).payload g / (recvWalk PS PD t c j).runLen)
            ((recvRegion PS PD t c j).payload g % (recvWalk PS PD t c j).runLen)).1 =
        (unpackIndex PS PD t c extra j e g hg).val ∧
      e.val * (PD.layout c).localLen +
          (payloadCopy (recvWalk PS PD t c j) false
            ((recvRegion PS PD t c j).payload g / (recvWalk PS PD t c j).runLen)
            ((recvRegion PS PD t c j).payload g % (recvWalk PS PD t c j).runLen)).2 =
        dstSlot PD c e.val g := by
  have h : Preflight (PD.layout c) (recvRegion PS PD t c j) :=
    preflight_inter_right _ _ _ (lo_lt_hi_of_mem _ hg)
  obtain ⟨hp, hi, -⟩ := slot_run h _ (Region.payload_lt _ g hg)
  refine ⟨hp, hi, ?_, ?_⟩
  · simp only [recvWalk, payloadCopy_unpack_swap, payloadCopy_pack_coord h hg, Prod.swap_prod_mk,
      unpackIndex]
  · simp only [recvWalk, payloadCopy_unpack_swap, payloadCopy_pack_coord h hg, Prod.swap_prod_mk,
      dstSlot]

/-- The self peer's send and receive regions are the same rectangle (theorem 2 at `k = c t`). -/
theorem selfRegion_eq (c : Fin M → ℕ) :
    sendRegion PS PD t c (c t) = recvRegion PS PD t c (c t) := by
  unfold sendRegion recvRegion
  rw [Function.update_eq_self]

/-- An in-place self lane unpacks the original value from the *send* segment.
The receive walk supplies the relative lane, not its receive displacement. -/
theorem packed_self_loop {α : Type} (c : Fin M → ℕ) (hc : c t < PS.parts t)
    (extra : ℕ) (e : Fin extra) {g : Fin (n + 1) → ℕ}
    (hg : g ∈ (recvRegion PS PD t c (c t)).toSet) (src : (Fin M → ℕ) → ℕ → α) :
    let w := recvWalk PS PD t c (c t)
    let slot := (recvRegion PS PD t c (c t)).payload g
    let lane := payloadCopy w false (slot / w.runLen) (slot % w.runLen)
    ∃ i : Fin (sendLen PS PD t c extra),
      i.val = sendSegStart PS PD t c extra (c t) e.val + lane.1 ∧
      sendBuffer PS PD t c extra src i = selfCopyValue PS c src e.val g ∧
      e.val * (PD.layout c).localLen + lane.2 = dstSlot PD c e.val g := by
  intro w slot lane
  let j : Fin (PS.parts t) := ⟨c t, hc⟩
  have hd : Preflight (PD.layout c) (recvRegion PS PD t c (c t)) :=
    preflight_inter_right _ _ _ (lo_lt_hi_of_mem _ hg)
  have hs : slot < sendSize PS PD t c j := by
    change slot < (sendRegion PS PD t c (c t)).size
    rw [selfRegion_eq]
    exact Region.payload_lt _ _ hg
  let s : Fin (sendSize PS PD t c j) := ⟨slot, hs⟩
  let peer : PeerSlot (PS.parts t) extra (sendSize PS PD t c) := ⟨j, e, s⟩
  refine ⟨⟨PeerSlot.index peer, PeerSlot.index_lt_len peer⟩, ?_, ?_, ?_⟩
  · have rel : lane.1 = slot := by
      simp only [lane, w, slot, recvWalk, payloadCopy_unpack_swap, payloadCopy_pack_coord hd hg,
        Prod.swap_prod_mk]
    rw [rel]
    exact sendIndex_seg PS PD t c extra j e s
  · rw [sendBuffer_index]
    change src c (e.val * (PS.layout c).localLen +
      (PS.layout c).off ((sendRegion PS PD t c (c t)).payloadCoord slot)) = _
    rw [selfRegion_eq, show (recvRegion PS PD t c (c t)).payloadCoord slot = g from
      Region.payloadCoord_payload _ _ hg]
    rfl
  · exact (unpack_loop PS PD t c extra j e hg).2.2.2

/-- The modeled self-copy lane for coordinate `g` and trailing index `e` reads
`selfCopyValue` from source storage and has the write index `dstSlot`. The Rust caller
supplies `e` in `0 ..< extra_count`, and both walks cover the same rectangle. -/
theorem self_loop {α : Type} (c : Fin M → ℕ) (e : ℕ) {g : Fin (n + 1) → ℕ}
    (hg : g ∈ (recvRegion PS PD t c (c t)).toSet) (src : (Fin M → ℕ) → ℕ → α) :
    (recvRegion PS PD t c (c t)).payload g / (sendWalk PS PD t c (c t)).runLen <
        (sendWalk PS PD t c (c t)).outerLen ∧
      (recvRegion PS PD t c (c t)).payload g % (sendWalk PS PD t c (c t)).runLen <
        (sendWalk PS PD t c (c t)).runLen ∧
      src c (e * (PS.layout c).localLen +
          (betweenCopy (sendWalk PS PD t c (c t)) (recvWalk PS PD t c (c t))
            ((recvRegion PS PD t c (c t)).payload g / (sendWalk PS PD t c (c t)).runLen)
            ((recvRegion PS PD t c (c t)).payload g % (sendWalk PS PD t c (c t)).runLen)).1) =
        selfCopyValue PS c src e g ∧
      e * (PD.layout c).localLen +
          (betweenCopy (sendWalk PS PD t c (c t)) (recvWalk PS PD t c (c t))
            ((recvRegion PS PD t c (c t)).payload g / (sendWalk PS PD t c (c t)).runLen)
            ((recvRegion PS PD t c (c t)).payload g % (sendWalk PS PD t c (c t)).runLen)).2 =
        dstSlot PD c e g := by
  have hsend : sendWalk PS PD t c (c t) =
      regionWalk (PS.layout c) (recvRegion PS PD t c (c t)) := by
    rw [sendWalk, selfRegion_eq]
  have hs0 : Preflight (PS.layout c) (sendRegion PS PD t c (c t)) :=
    preflight_inter_left _ _ _ (fun a => by
      have hlt := lo_lt_hi_of_mem _ hg a
      rw [← selfRegion_eq] at hlt
      exact hlt)
  have hs : Preflight (PS.layout c) (recvRegion PS PD t c (c t)) :=
    selfRegion_eq PS PD t c ▸ hs0
  have hd : Preflight (PD.layout c) (recvRegion PS PD t c (c t)) :=
    preflight_inter_right _ _ _ (lo_lt_hi_of_mem _ hg)
  obtain ⟨hp, hi, -⟩ := slot_run hs _ (Region.payload_lt _ g hg)
  rw [hsend]
  refine ⟨hp, hi, ?_, ?_⟩
  · simp only [recvWalk, betweenCopy_coord hs hd hg, selfCopyValue]
  · simp only [recvWalk, betweenCopy_coord hs hd hg, dstSlot]

/-- **Wire-permuted distributed pack/exchange/unpack composition.** Under any
agreed wire permutation `w` (`transpose.rs::choose_wire_permutation`), for every
destination rank `c`, sender peer `j`, trailing extra index `e`, and coordinate
`g ∈ recvRegion PS PD t c j`:
- the permuted payload slot `s` lies inside both the sender's and receiver's
  peer slice (`sendSize` / `recvSize`);
- the sender's `permutedSendWalk` reads `(PS.layout cS).off g` in extra block `e`
  and writes flat send-buffer index `sendSegStart ... + s = PeerSlot.index ⟨⟨c t, hct⟩, e, s⟩`;
- the receiver's `permutedRecvWalk` reads flat receive-buffer index
  `recvSegStart ... + s = PeerSlot.index ⟨j, e, s⟩` (the exact slot copied from
  the sender's `PeerSlot.index ⟨⟨c t, hct⟩, e, s⟩` by `exchange_payloads`) and
  writes `dstSlot PD c e.val g`. -/
theorem permuted_pack_unpack_exchange_loop {α : Type} (w : Equiv.Perm (Fin (n + 1)))
    (c : Fin M → ℕ) (hct : c t < PS.parts t) (extra : ℕ) (j : Fin (PS.parts t)) (e : Fin extra)
    {g : Fin (n + 1) → ℕ} (hg : g ∈ (recvRegion PS PD t c j.val).toSet)
    (src : (Fin M → ℕ) → ℕ → α) :
    let cS := Function.update c t j.val
    let k : Fin (PS.parts t) := ⟨c t, hct⟩
    let rw := permuteRegion w (recvRegion PS PD t c j.val)
    let ws := permutedSendWalk PS PD t w cS (c t)
    let wd := permutedRecvWalk PS PD t w c j.val
    let s := rw.payload (g ∘ w)
    let packLane := payloadCopy ws true (s / ws.runLen) (s % ws.runLen)
    let unpackLane := payloadCopy wd false (s / wd.runLen) (s % wd.runLen)
    ∃ (hsSend : s < sendSize PS PD t cS k) (hsRecv : s < recvSize PS PD t c j),
      s / ws.runLen < ws.outerLen ∧
      s % ws.runLen < ws.runLen ∧
      s / wd.runLen < wd.outerLen ∧
      s % wd.runLen < wd.runLen ∧
      src cS (e.val * (PS.layout cS).localLen + packLane.1) =
        src cS (e.val * (PS.layout cS).localLen + (PS.layout cS).off g) ∧
      sendSegStart PS PD t cS extra k.val e.val + packLane.2 =
        PeerSlot.index (⟨k, e, ⟨s, hsSend⟩⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t cS)) ∧
      recvSegStart PS PD t c extra j.val e.val + unpackLane.1 =
        PeerSlot.index (⟨j, e, ⟨s, hsRecv⟩⟩ : PeerSlot (PS.parts t) extra (recvSize PS PD t c)) ∧
      e.val * (PD.layout c).localLen + unpackLane.2 = dstSlot PD c e.val g := by
  intro cS k rw ws wd s packLane unpackLane
  have hreg : sendRegion PS PD t cS (c t) = recvRegion PS PD t c j.val :=
    sendRegion_of_recv PS PD t c j.val
  have hgw : g ∘ w ∈ rw.toSet := mem_permuteRegion_toSet w hg
  have hsRw : s < rw.size := Region.payload_lt rw (g ∘ w) hgw
  have hsRecv : s < recvSize PS PD t c j := by
    change s < (recvRegion PS PD t c j.val).size
    rwa [← permuteRegion_size w]
  have hsSend : s < sendSize PS PD t cS k := by
    change s < (sendRegion PS PD t cS (c t)).size
    rw [hreg]
    exact hsRecv
  have hps0 : Preflight (PS.layout cS) (recvRegion PS PD t c j.val) := by
    rw [← hreg]
    exact preflight_inter_left _ _ _ (fun a => by
      have hlt := lo_lt_hi_of_mem _ hg a
      rwa [← hreg] at hlt)
  have hpd0 : Preflight (PD.layout c) (recvRegion PS PD t c j.val) :=
    preflight_inter_right _ _ _ (lo_lt_hi_of_mem _ hg)
  have hps : Preflight (permuteLayout w (PS.layout cS)) rw := hps0.permute w
  have hpd : Preflight (permuteLayout w (PD.layout c)) rw := hpd0.permute w
  have hwsEq : ws = regionWalk (permuteLayout w (PS.layout cS)) rw := by
    simp only [ws, permutedSendWalk, rw, hreg]
  have hrt := permuted_pack_unpack_roundtrip w hps0 hpd0 hg
  obtain ⟨hps1, hps2, -⟩ := slot_run hps s hsRw
  obtain ⟨hpd1, hpd2, -⟩ := slot_run hpd s hsRw
  refine ⟨hsSend, hsRecv, ?_, ?_, hpd1, hpd2, ?_, ?_, ?_, ?_⟩
  · rwa [hwsEq]
  · rwa [hwsEq]
  · have hp : packLane = ((PS.layout cS).off g, s) := by
      simpa only [packLane, hwsEq] using hrt.1
    rw [hp]
  · have hp : packLane = ((PS.layout cS).off g, s) := by
      simpa only [packLane, hwsEq] using hrt.1
    rw [hp, sendIndex_seg]
  · have hu : unpackLane = (s, (PD.layout c).off g) := by
      simpa only [unpackLane, wd, permutedRecvWalk] using hrt.2
    rw [hu, recvIndex_seg]
  · have hu : unpackLane = (s, (PD.layout c).off g) := by
      simpa only [unpackLane, wd, permutedRecvWalk] using hrt.2
    rw [hu]; rfl

/-- **Wire-permuted in-place self-unpack composition.** Under any agreed wire
permutation `w`, packing the self peer (`k = c t`) with `permutedSendWalk`
reads `selfCopyValue` and writes flat send-buffer index `sendSegStart ... + s`,
and in-place unpacking with `permutedRecvWalk` reads that exact flat send-buffer
index and writes `dstSlot PD c e.val g`. -/
theorem permuted_packed_self_loop {α : Type} (w : Equiv.Perm (Fin (n + 1)))
    (c : Fin M → ℕ) (hc : c t < PS.parts t) (extra : ℕ) (e : Fin extra)
    {g : Fin (n + 1) → ℕ} (hg : g ∈ (recvRegion PS PD t c (c t)).toSet)
    (src : (Fin M → ℕ) → ℕ → α) :
    let j : Fin (PS.parts t) := ⟨c t, hc⟩
    let rw := permuteRegion w (recvRegion PS PD t c (c t))
    let ws := permutedSendWalk PS PD t w c (c t)
    let wd := permutedRecvWalk PS PD t w c (c t)
    let s := rw.payload (g ∘ w)
    let packLane := payloadCopy ws true (s / ws.runLen) (s % ws.runLen)
    let unpackLane := payloadCopy wd false (s / wd.runLen) (s % wd.runLen)
    ∃ (hsSend : s < sendSize PS PD t c j),
      let idx := PeerSlot.index (⟨j, e, ⟨s, hsSend⟩⟩ : PeerSlot (PS.parts t) extra (sendSize PS PD t c))
      idx < sendLen PS PD t c extra ∧
      src c (e.val * (PS.layout c).localLen + packLane.1) = selfCopyValue PS c src e.val g ∧
      sendSegStart PS PD t c extra (c t) e.val + packLane.2 = idx ∧
      sendSegStart PS PD t c extra (c t) e.val + unpackLane.1 = idx ∧
      e.val * (PD.layout c).localLen + unpackLane.2 = dstSlot PD c e.val g := by
  intro j rw ws wd s packLane unpackLane
  have hself := permuted_pack_unpack_exchange_loop PS PD t w c hc extra j e hg src
  have hupd : Function.update c t j.val = c := Function.update_eq_self t c
  obtain ⟨hsSend, -, -, -, -, -, hsrc, hsendIdx, -, hdst⟩ := hself
  have hsSend' : s < sendSize PS PD t c j := by
    change (permuteRegion w (recvRegion PS PD t c j.val)).payload (g ∘ w) < sendSize PS PD t c j
    rwa [hupd] at hsSend
  refine ⟨hsSend', PeerSlot.index_lt_len _, ?_, ?_, ?_, hdst⟩
  · simpa only [hupd, selfCopyValue] using hsrc
  · simpa only [hupd, sendIndex_seg] using hsendIdx
  · have hpd0 : Preflight (PD.layout c) (recvRegion PS PD t c (c t)) :=
      preflight_inter_right _ _ _ (lo_lt_hi_of_mem _ hg)
    have hps0 : Preflight (PS.layout c) (recvRegion PS PD t c (c t)) := by
      rw [← selfRegion_eq PS PD t c]
      exact preflight_inter_left _ _ _ (fun a => by
        have hlt := lo_lt_hi_of_mem _ hg a
        rwa [← selfRegion_eq PS PD t c] at hlt)
    have hu : unpackLane = (s, (PD.layout c).off g) :=
      (permuted_pack_unpack_roundtrip w hps0 hpd0 hg).2
    rw [hu, sendIndex_seg]

end Pencil

end PencilSpec.Algorithm.RegionWalk
