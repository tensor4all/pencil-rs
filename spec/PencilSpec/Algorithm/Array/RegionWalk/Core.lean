import PencilSpec.Algorithm.Array.TransposeExchange

/-! The region walk of a transpose. `TransposeDistributed.lean` and `TransposeExchange.lean`
specify which storage value each payload slot holds. -/
namespace PencilSpec.Algorithm.Array.RegionWalk.Core

open ArrayLayout Transpose.LayoutAndLocal TransposeBuffer TransposeDistributed TransposeExchange

open Finset

/-! ## The loop -/

/-- The moving state of `advance_region`: the outer counters and the storage offset. Rust keeps
`counter` as `[usize; N]` and never touches entry `0`. -/
structure Cursor (n : ℕ) where
  /-- One counter per outer axis, the logical axes `1 ..< n + 1`. -/
  counter : Fin n → ℕ
  /-- The storage offset of the current run's first element. -/
  offset : ℕ

/-- `advance_region` over the outer axes, first axis first. -/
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

/-- The checks `region_walk` makes before it builds a walk: the region lies inside the local box
and is nonempty on every axis. -/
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
destination slices. -/
def payloadCopy {n : ℕ} (w : Walk n) (payloadIsDestination : Bool) (p i : ℕ) : ℕ × ℕ :=
  if payloadIsDestination then
    (runIndex w.runStride (w.cursorAt p).offset i, payloadStart w.runLen p + i)
  else
    (payloadStart w.runLen p + i, runIndex w.runStride (w.cursorAt p).offset i)

/-- `copy_region_between`, lane `i` of run `p`: the source and destination indices. Both walks
advance between successive runs. The copy is contiguous only when both runs are. -/
def betweenCopy {n : ℕ} (ws wd : Walk n) (p i : ℕ) : ℕ × ℕ :=
  if ws.runStride = 1 ∧ wd.runStride = 1 then
    ((ws.cursorAt p).offset + i, (wd.cursorAt p).offset + i)
  else
    ((ws.cursorAt p).offset + i * ws.runStride, (wd.cursorAt p).offset + i * wd.runStride)

section Walks

variable {n M : ℕ} (PS PD : Pencil (n + 1) M) (t : Fin M)

/-- The logical-order `storage_walk` of the send region in the source layout. -/
def sendWalk (c : Fin M → ℕ) (k : ℕ) : Walk n :=
  regionWalk (PS.layout c) (sendRegion PS PD t c k)

/-- The logical-order `storage_walk` of the receive region in the destination layout. -/
def recvWalk (c : Fin M → ℕ) (j : ℕ) : Walk n :=
  regionWalk (PD.layout c) (recvRegion PS PD t c j)

end Walks

/-! ## One advance -/

theorem finColOff_zero (n : ℕ) (d : Fin n → ℕ) : finColOff n d (fun _ => 0) = 0 := by
  induction n <;> simp [finColOff, *]

/-- **One advance.** If the counters are in range and the current run is not the last, the advance
keeps the counters in range, moves to the next mixed-radix number, and keeps the offset at
`base + Σ counter * stride`. -/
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

/-- **The last advance.** From the last run every counter wraps to `0`. -/
theorem advanceOuter_wrap (n : ℕ) (ext stride : Fin n → ℕ) (cur : Cursor n)
    (hc : ∀ j, cur.counter j < ext j) (hlast : finColOff n ext cur.counter + 1 = ∏ j, ext j) :
    (advanceOuter n ext stride cur).counter = fun _ => 0 := by
  induction n with
  | zero => funext j; exact j.elim0
  | succ n ih =>
    rw [finColOff, Fin.prod_univ_succ] at hlast
    have h0 := hc 0
    have hlt := Nat.mul_le_mul_left (ext 0) (finColOff_lt n _ _ fun j => hc j.succ)
    rw [Nat.mul_succ] at hlt
    have hstep : ¬ cur.counter 0 + 1 < ext 0 := by omega
    have htail : finColOff n (fun j => ext j.succ) (fun j => cur.counter j.succ) + 1 =
        ∏ j : Fin n, ext j.succ :=
      Nat.eq_of_mul_eq_mul_left (Nat.zero_lt_of_lt h0) (by rw [Nat.mul_succ]; omega)
    simp only [advanceOuter, hstep, ↓reduceIte]
    funext j
    exact Fin.cases rfl (congrFun (ih _ _ ⟨_, _⟩ (fun j => hc j.succ) htail)) j

/-- A length-1 outer axis carries at once: its counter stays `0` and its stride never enters the
offset, which is why `advance_region` subtracts before it adds. -/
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

/-- **The cursor of run `p`.** For every run, the counters are in range, their mixed-radix number
is `p`, and the offset is `start + Σ counter * stride`. -/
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

/-- The coordinate of payload slot `p * runLen + i`: lane `i` on axis `0` and the outer digits of
`p` on the other axes. -/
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

/-- **The counters are the coordinate.** Payload slot `p * runLen + i` decodes to `r.lo` plus lane
`i` on axis `0` and the counters of run `p` on the outer axes. -/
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
  split <;> simp_all

theorem payloadStart_eq (runLen p : ℕ) : payloadStart runLen p = p * runLen := by
  induction p <;> simp [payloadStart, Nat.succ_mul, *]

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

/-- **The pack.** Lane `i` of run `p` reads the storage offset of the coordinate that payload slot
`p * runLen + i` decodes to and writes that payload slot, for both copy forms. -/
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

end PencilSpec.Algorithm.Array.RegionWalk.Core
