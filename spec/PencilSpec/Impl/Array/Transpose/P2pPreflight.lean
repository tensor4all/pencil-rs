import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.Preflight
import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.PreflightKernelRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.ExecutionPreflightRefinement

/-!
# Composed point-to-point transpose preflight refinement under `MpiSemantics` (#445, 10c1)

Composes the Aeneas-extracted preflight kernels (`expand_for_max`, `paired_max_agrees`,
`preflight_outcome`, `local_reservation_failed`) with `MpiSemantics.allreduceMax` for
`PointToPointTransposePlan::{execute_views, execute_in_place}` (`point_to_point_transpose.rs`,
`preflight.rs`, `transpose.rs`):

- `p2pReservationResult_final`: `local_reservation_stage` (`local_reservation_failed`) computes
  `Preflight.p2pReservationResult` on every input.
- `wordEqual_composed_final`: one chunk of `reduce_max_with_prefix` (`expand_for_max` ->
  `MPI_Allreduce(MAX)` -> `paired_max_agrees`) decides `TransposePreflight.wordEqual`.
- `pairedChunks_final`: prefix 64-word chunks plus the final `1..=64`-word tail chunk decide
  `Preflight.pairedChunks`.
- `flagPass_final`: the 2-word failure-bit prefix of `agree_descriptor_and_bits` decides
  `Preflight.flagPass` for preflight and reservation bits and drives `preflight_outcome`.
- `fusedBits_composed_final`: full prefix chunks plus fused tail+bits reduction refine
  `TransposePreflight.fusedBits` (observation `composed`).
- `pointToPointPreflight_composed_final`, `p2pFlagPassOutcome_final`, `agreement_p2p_final`:
  strictly staged header -> early mismatch or prefix chunks + `local_reservation_stage` +
  fused tail/bits + `preflight_outcome` refinement of `TransposePreflight.pointToPointPreflight`,
  `Preflight.p2pFlagPassOutcome`, and `TransposeExecution.agreement .pointToPoint`.
-/

namespace PencilSpec.Impl.Array.Transpose.P2pPreflight

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Spec.Array.Transpose (TransposePreflightError)
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.PreflightKernelRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.ExecutionPreflightRefinement

variable {k : ℕ} [NeZero k]

/-! ## `Preflight.p2pReservationResult` (`local_reservation_stage` / `local_reservation_failed`) -/

/-- Exact specification of `TransposeKernel.local_reservation_failed`. -/
theorem local_reservation_failed_spec (preflightOk reserved : Bool) :
    local_reservation_failed preflightOk reserved = ok (preflightOk && !reserved) := by
  unfold local_reservation_failed
  cases preflightOk <;> cases reserved <;> rfl

/-- The branch of `local_reservation_stage` on `local_reservation_failed`: replace `Ok` with
`Err localReserve` when `failed = true`, otherwise keep `localRes`. -/
def applyLocalReservation {Err α : Type} (localReserve : Err) (localRes : Except Err α) :
    Bool → Except Err α
  | true => .error localReserve
  | false => localRes

omit [NeZero k] in
/-- **`Preflight.p2pReservationResult`** (`point_to_point_transpose::local_reservation_stage`).
For every rank's local preflight result `localRes r` and request-vector reservation outcome
`reserved r`, `local_reservation_failed` followed by `applyLocalReservation` computes
`p2pReservationResult localReserve localRes reserved r` unconditionally. -/
theorem p2pReservationResult_final {Err α : Type} (localReserve : Err)
    (localRes : Fin k → Except Err α) (reserved : Fin k → Bool) (r : Fin k) :
    ∃ failed,
      local_reservation_failed (localRes r).isOk (reserved r) = ok failed ∧
      applyLocalReservation localReserve (localRes r) failed =
        p2pReservationResult localReserve localRes reserved r ∧
      (applyLocalReservation localReserve (localRes r) failed).isOk =
        ((localRes r).isOk && reserved r) := by
  refine ⟨(localRes r).isOk && !reserved r, local_reservation_failed_spec _ _, ?_, ?_⟩
  · cases h : localRes r <;> cases hr : reserved r <;>
      simp [h, hr, applyLocalReservation, p2pReservationResult, Except.isOk, Except.toBool]
  · cases localRes r <;> cases reserved r <;>
      simp [applyLocalReservation, Except.isOk, Except.toBool]

/-! ## `reduce_max_with_prefix` under `MpiSemantics.allreduceMax` -/

/-- One call to `reduce_max_with_prefix` with `b` prefix words and `pairs` value words
(`values s` of length `pairs`, `paired s` of length `2 * pairs`):
every rank's `expand_for_max` succeeds, and when each rank sends `wireSent s = prefixBuf s ++ sent s`
to `sem.allreduceMax`, the reduced buffer `wireReduced` holds the rankwise maxima of the prefix
words in `0..b` and the rankwise maxima of `values` and `complement 64 ∘ values` in the trailing
`2 * pairs` words (`pairedReduced`). -/
theorem reduceMaxWithPrefix_lanes (sem : MpiSemantics k) (b : ℕ) (pairs : Std.Usize)
    (prefixBuf : Fin k → Fin b → Std.U64)
    (values paired : Fin k → Slice Std.U64)
    (hvalLen : ∀ s, (values s).length = pairs.val)
    (hpairLen : ∀ s, (paired s).length = 2 * pairs.val) :
    ∃ sent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (values s) (paired s) = ok (.Ok (), sent s)) ∧
      (∀ s, (sent s).length = 2 * pairs.val) ∧
      ∀ (r : Fin k) (wireSent : Fin k → Slice Std.U64)
        (wireReduced pairedReduced : Slice Std.U64),
        (∀ s, (wireSent s).length = b + 2 * pairs.val) →
        (∀ s (j : Fin b), (wireSent s).val[j.val]! = prefixBuf s j) →
        (∀ s i, i < 2 * pairs.val → (wireSent s).val[b + i]! = (sent s).val[i]!) →
        wire wireReduced = sem.allreduceMax (fun s => wire (wireSent s)) r →
        pairedReduced.length = 2 * pairs.val →
        (∀ i < 2 * pairs.val, pairedReduced.val[i]! = wireReduced.val[b + i]!) →
        wireReduced.length = b + 2 * pairs.val ∧
        (∀ j : Fin b, (wireReduced.val[j.val]!).val =
          univ.sup' univ_nonempty fun s => (prefixBuf s j).val) ∧
        (∀ i < pairs.val,
          (pairedReduced.val[i]!).val =
            univ.sup' univ_nonempty (fun s => ((values s).val[i]!).val) ∧
          (pairedReduced.val[pairs.val + i]!).val =
            univ.sup' univ_nonempty (fun s => complement 64 ((values s).val[i]!).val)) := by
  choose sent hok hlen hexp using fun s =>
    expand_for_max_spec (values s) (paired s) (by rw [hpairLen s, hvalLen s])
  refine ⟨sent, hok, fun s => by rw [hlen s, hpairLen s],
    fun r wireSent wireReduced pairedReduced hwsLen hwsPre hwsPost hred hpLen hpEq => ?_⟩
  rw [sem.allreduceMax_lanes (b + 2 * pairs.val) _ (fun s => by rw [wire_length, hwsLen s])] at hred
  have hwLen : wireReduced.length = b + 2 * pairs.val := by
    have := congrArg List.length hred
    rwa [wire_length, List.length_ofFn] at this
  have hlane : ∀ m (hm : m < b + 2 * pairs.val),
      ((wireReduced.val[m]!).val : ℤ) =
        univ.sup' univ_nonempty fun s => (((wireSent s).val[m]!).val : ℤ) := by
    intro m hm
    have := congrArg (fun l => l.getD m 0) hred
    simp only [wire_getD] at this
    rw [this, List.getD_eq_getElem?_getD, List.getElem?_ofFn]
    simp [hm]
  refine ⟨hwLen, fun j => ?_, fun i hi => ?_⟩
  · have h := hlane j.val (by omega)
    rw [sup'_cast] at h
    rw [Nat.cast_inj.mp h]
    congr 1; funext s
    rw [hwsPre s j]
  · constructor
    · have h := hlane (b + i) (by omega)
      rw [sup'_cast] at h
      rw [hpEq i (by omega), Nat.cast_inj.mp h]
      congr 1; funext s
      rw [hwsPost s i (by omega)]
      exact congrArg (·.val) (hexp s i (by rw [hvalLen s]; exact hi)).1
    · have h := hlane (b + (pairs.val + i)) (by omega)
      rw [sup'_cast] at h
      rw [hpEq (pairs.val + i) (by omega), Nat.cast_inj.mp h]
      congr 1; funext s
      rw [hwsPost s (pairs.val + i) (by omega)]
      have h2 := (hexp s i (by rw [hvalLen s]; exact hi)).2
      rwa [hvalLen s] at h2

/-! ## `TransposePreflight.wordEqual` (observation `composed`) -/

/-- **`TransposePreflight.wordEqual`, composed** (`reduce_max_with_prefix` in
`agree_descriptor_words` with `b = 0` and `agree_descriptor_and_bits` with `b = 2`):
every rank calls `expand_for_max` on its `pairs`-word chunk (`pairs ≤ 64`), sends the
`b`-prefixed paired buffer through `sem.allreduceMax`, and passes the trailing `2 * pairs`
reduced words to `paired_max_agrees`, which decides `∀ j < pairs, wordEqual payload (base + j)`. -/
theorem wordEqual_composed_final (sem : MpiSemantics k)
    (payload : Fin k → List ℕ) (base b : ℕ) (pairs : Std.Usize)
    (hpairs : pairs.val ≤ 64)
    (prefixBuf : Fin k → Fin b → Std.U64)
    (values paired : Fin k → Slice Std.U64)
    (hvalLen : ∀ s, (values s).length = pairs.val)
    (hvalEq : ∀ s j, j < pairs.val → ((values s).val[j]!).val = (payload s).getD (base + j) 0)
    (hpairLen : ∀ s, (paired s).length = 2 * pairs.val) (r : Fin k) :
    ∃ sent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (values s) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ (wireSent : Fin k → Slice Std.U64) (wireReduced pairedReduced : Slice Std.U64),
        (∀ s, (wireSent s).length = b + 2 * pairs.val) →
        (∀ s (j : Fin b), (wireSent s).val[j.val]! = prefixBuf s j) →
        (∀ s i, i < 2 * pairs.val → (wireSent s).val[b + i]! = (sent s).val[i]!) →
        wire wireReduced = sem.allreduceMax (fun s => wire (wireSent s)) r →
        pairedReduced.length = 2 * pairs.val →
        (∀ i < 2 * pairs.val, pairedReduced.val[i]! = wireReduced.val[b + i]!) →
        paired_max_agrees pairedReduced pairs =
          ok (.Ok (decide (∀ j < pairs.val, wordEqual payload (base + j)))) := by
  obtain ⟨sent, hok, _, hred⟩ :=
    reduceMaxWithPrefix_lanes sem b pairs prefixBuf values paired hvalLen hpairLen
  refine ⟨sent, hok, fun wireSent wireReduced pairedReduced hwsLen hwsPre hwsPost hwire hpLen hpEq => ?_⟩
  obtain ⟨_, _, hpair⟩ := hred r wireSent wireReduced pairedReduced hwsLen hwsPre hwsPost hwire hpLen hpEq
  refine wordEqual_final payload base pairs pairedReduced hpairs hpLen ?_ ?_
  · intro j hj
    rw [(hpair j hj).1]
    congr 1; funext s
    exact hvalEq s j hj
  · intro j hj
    rw [(hpair j hj).2]
    congr 1; funext s
    rw [hvalEq s j hj]

/-! ## `TransposePreflight.fusedBits` (observation `composed`) -/

private theorem prefix_chunk_step (sem : MpiSemantics k)
    (payload : Fin k → List ℕ) (r : Fin k)
    (values paired : Fin k → Slice Std.U64) (c : ℕ)
    (hvLen : ∀ s, (values s).length = 64)
    (hvEq : ∀ s i, i < 64 → ((values s).val[i]!).val = (payload s).getD (c * 64 + i) 0)
    (hpLen : ∀ s, (paired s).length = 128) :
    ∃ sent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (values s) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ red : Slice Std.U64,
        wire red = sem.allreduceMax (fun s => wire (sent s)) r →
        red.length = 128 ∧
        ∀ i < 64,
          (red.val[i]!).val =
            univ.sup' univ_nonempty (fun s => (payload s).getD (c * 64 + i) 0) ∧
          (red.val[64 + i]!).val =
            univ.sup' univ_nonempty (fun s =>
              complement 64 ((payload s).getD (c * 64 + i) 0)) := by
  obtain ⟨sent, hok, hsentLen, hred⟩ :=
    reduceMaxWithPrefix_lanes sem 0 64#usize (fun _ j => Fin.elim0 j) values paired hvLen hpLen
  refine ⟨sent, hok, fun red hw => ?_⟩
  have hredLen : red.length = 128 := by
    rw [sem.allreduceMax_lanes 128 _ (fun s => by rw [wire_length]; exact hsentLen s)] at hw
    have := congrArg List.length hw
    rwa [wire_length, List.length_ofFn] at this
  obtain ⟨_, _, hpair⟩ :=
    hred r sent red red (fun s => by simpa using hsentLen s) (fun _ j => Fin.elim0 j)
      (fun _ _ _ => by simp) hw (by simpa using hredLen) (fun _ _ => by simp)
  refine ⟨hredLen, fun i hi => ?_⟩
  have hp := hpair i hi
  have hp2 : (red.val[64 + i]!).val =
      univ.sup' univ_nonempty (fun s => complement 64 ((values s).val[i]!).val) := by
    simpa using hp.2
  exact ⟨by rw [hp.1]; congr 1; funext s; exact hvEq s i hi,
         by rw [hp2]; congr 1; funext s; rw [hvEq s i hi]⟩

/-- **`TransposePreflight.fusedBits`, composed** (`DescriptorAgreement::begin` +
`agree_descriptor_and_bits`): on equal-length descriptors of positive length, every rank runs
`expand_for_max` on each 64-word prefix chunk and on the final `1..=64`-word tail chunk, sends
each prefix chunk (`b = 0`) and the `b`-bit-prefixed tail chunk through `sem.allreduceMax`, and
calls `paired_max_agrees` on every reduced paired slice; `(∀ c, chunkOk c) ∧ tailOk` together with
the reduced bit prefix equals `fusedBits payload bits r`. -/
theorem fusedBits_composed_final (sem : MpiSemantics k) {b : ℕ}
    (payload : Fin k → List ℕ) (bits : Fin k → Fin b → Bool) (r : Fin k)
    (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
    (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
    (bitsSend : Fin k → Fin b → Std.U64)
    (htailPairs : tailPairs.val = descriptorTailLen (payload r).length)
    (hchunkVLen : ∀ c < descriptorChunks (payload r).length, ∀ s, (chunkValues c s).length = 64)
    (hchunkVEq : ∀ c < descriptorChunks (payload r).length, ∀ s i, i < 64 →
      ((chunkValues c s).val[i]!).val = (payload s).getD (c * 64 + i) 0)
    (hchunkPLen : ∀ c < descriptorChunks (payload r).length, ∀ s, (chunkPaired c s).length = 128)
    (htailVLen : ∀ s, (tailValues s).length = tailPairs.val)
    (htailVEq : ∀ s i, i < tailPairs.val →
      ((tailValues s).val[i]!).val =
        (payload s).getD (descriptorFront (payload r).length + i) 0)
    (htailPLen : ∀ s, (tailPaired s).length = 2 * tailPairs.val)
    (hbitsSend : ∀ s (j : Fin b), (bitsSend s j).val = indicator (bits s j)) :
    ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
      (∀ c < descriptorChunks (payload r).length, ∀ s,
        expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
      (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
      ∀ (chunkReduced : ℕ → Slice Std.U64)
        (tailWireSent : Fin k → Slice Std.U64)
        (tailWireReduced tailPairedReduced : Slice Std.U64),
        (∀ c < descriptorChunks (payload r).length,
          wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
        (∀ s, (tailWireSent s).length = b + 2 * tailPairs.val) →
        (∀ s (j : Fin b), (tailWireSent s).val[j.val]! = bitsSend s j) →
        (∀ s i, i < 2 * tailPairs.val →
          (tailWireSent s).val[b + i]! = (tailSent s).val[i]!) →
        wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
        tailPairedReduced.length = 2 * tailPairs.val →
        (∀ i < 2 * tailPairs.val,
          tailPairedReduced.val[i]! = tailWireReduced.val[b + i]!) →
        ∃ (chunkOk : ℕ → Bool) (tailOk : Bool),
          (∀ c < descriptorChunks (payload r).length,
            paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
          paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
          fusedBits payload bits r =
            if (∀ c < descriptorChunks (payload r).length, chunkOk c = true) ∧ tailOk = true
            then some fun j => (tailWireReduced.val[j.val]!).val
            else none := by
  have hstep : ∀ c, c < descriptorChunks (payload r).length →
      ∃ sent : Fin k → Slice Std.U64,
        (∀ s, expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), sent s)) ∧
        ∀ red : Slice Std.U64,
          wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          red.length = 128 ∧
          ∀ i < 64,
            (red.val[i]!).val =
              univ.sup' univ_nonempty (fun s => (payload s).getD (c * 64 + i) 0) ∧
            (red.val[64 + i]!).val =
              univ.sup' univ_nonempty (fun s =>
                complement 64 ((payload s).getD (c * 64 + i) 0)) :=
    fun c hc => prefix_chunk_step sem payload r (chunkValues c) (chunkPaired c) c
      (hchunkVLen c hc) (hchunkVEq c hc) (hchunkPLen c hc)
  let chunkSent : ℕ → Fin k → Slice Std.U64 := fun c =>
    if hc : c < descriptorChunks (payload r).length then (hstep c hc).choose else chunkPaired c
  obtain ⟨tailSent, htailOk, _, htailRed⟩ :=
    reduceMaxWithPrefix_lanes sem b tailPairs bitsSend tailValues tailPaired htailVLen htailPLen
  refine ⟨chunkSent, tailSent, fun c hc s => ?_, htailOk,
    fun chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hchunkW htwsLen htwsPre htwsPost htwRed htpLen htpEq => ?_⟩
  · simp only [chunkSent, dite_eq_left hc]
    exact (hstep c hc).choose_spec.1 s
  · have hchunkData : ∀ c (hc : c < descriptorChunks (payload r).length),
        (chunkReduced c).length = 128 ∧
        ∀ i < 64,
          ((chunkReduced c).val[i]!).val =
            univ.sup' univ_nonempty (fun s => (payload s).getD (c * 64 + i) 0) ∧
          ((chunkReduced c).val[64 + i]!).val =
            univ.sup' univ_nonempty (fun s =>
              complement 64 ((payload s).getD (c * 64 + i) 0)) := by
      intro c hc
      have hwc := hchunkW c hc
      simp only [chunkSent, dite_eq_left hc] at hwc
      exact (hstep c hc).choose_spec.2 (chunkReduced c) hwc
    obtain ⟨_, hbitsR, htailPair⟩ :=
      htailRed r tailWireSent tailWireReduced tailPairedReduced
        htwsLen htwsPre htwsPost htwRed htpLen htpEq
    refine fusedBits_final payload bits r chunkReduced tailPairedReduced tailPairs
      (fun j => tailWireReduced.val[j.val]!) htailPairs
      (fun c hc => (hchunkData c hc).1)
      (fun c hc => (hchunkData c hc).2)
      htpLen
      (fun i hi => by
        have hp := htailPair i hi
        exact ⟨by rw [hp.1]; congr 1; funext s; exact htailVEq s i hi,
               by rw [hp.2]; congr 1; funext s; rw [htailVEq s i hi]⟩)
      (fun j => by rw [hbitsR j]; congr 1; funext s; exact hbitsSend s j)

/-! ## `Preflight.pairedChunks` (`DescriptorAgreement::begin` + `agree_descriptor_and_bits`) -/

private lemma pairedChunks_iff_wordEqual {n : ℕ} (hn : 0 < n) (word : Fin k → Fin n → ℕ) :
    pairedChunks (R := univ) univ_nonempty word ↔
      (∀ c < descriptorChunks n, ∀ i < 64,
        wordEqual (fun s => List.ofFn (word s)) (c * 64 + i)) ∧
      (∀ i < descriptorTailLen n,
        wordEqual (fun s => List.ofFn (word s)) (descriptorFront n + i)) := by
  have hgetD : ∀ (s : Fin k) (idx : ℕ) (hidx : idx < n),
      (List.ofFn (word s)).getD idx 0 = word s ⟨idx, hidx⟩ := by
    intro s idx hidx
    simp [List.getD, hidx]
  have hfront_le : descriptorFront n ≤ n := by
    unfold descriptorFront descriptorChunks; omega
  have hsum : descriptorFront n + descriptorTailLen n = n := by
    unfold descriptorTailLen descriptorFront descriptorChunks; omega
  have hfc : descriptorFront n = descriptorChunks n * 64 := rfl
  constructor
  · intro hp
    have hidx : ∀ idx (hidx : idx < n),
        wordEqual (fun s => List.ofFn (word s)) idx := by
      intro idx hidx
      let i : Fin n := ⟨idx, hidx⟩
      have hmem_trace : chunkSet 64 n (idx / 64) ∈ chunkTrace 64 n := by
        unfold chunkTrace
        rw [List.mem_map]
        exact ⟨idx / 64, List.mem_range.mpr (by unfold chunkCount; omega), rfl⟩
      have heq := hp (chunkSet 64 n (idx / 64)) hmem_trace i (by rw [mem_chunkSet])
      unfold wordEqual
      have h1 : (fun r => complement 64 ((List.ofFn (word r)).getD idx 0)) =
          fun r => complement 64 (word r i) := funext fun r => by rw [hgetD r idx hidx]
      have h2 : (fun r => (List.ofFn (word r)).getD idx 0) = fun r => word r i :=
        funext fun r => hgetD r idx hidx
      rw [h1, h2]
      exact heq
    exact ⟨fun c hc i hi => hidx (c * 64 + i) (by unfold descriptorChunks at hc; omega),
           fun i hi => hidx (descriptorFront n + i) (by omega)⟩
  · intro ⟨hpre, htail⟩ s hs i hi
    have hidx : wordEqual (fun r => List.ofFn (word r)) i.val := by
      by_cases hlt : i.val < descriptorFront n
      · have hc : i.val / 64 < descriptorChunks n := by
          unfold descriptorFront at hlt
          unfold descriptorChunks at hlt ⊢
          omega
        have hr : i.val % 64 < 64 := Nat.mod_lt _ (by decide)
        have h := hpre (i.val / 64) hc (i.val % 64) hr
        rwa [Nat.mul_comm, Nat.div_add_mod] at h
      · have := htail (i.val - descriptorFront n) (by omega)
        rwa [Nat.add_sub_cancel' (not_lt.mp hlt)] at this
    unfold wordEqual at hidx
    have h1 : (fun r => complement 64 ((List.ofFn (word r)).getD i.val 0)) =
        fun r => complement 64 (word r i) := funext fun r => by rw [hgetD r i.val i.isLt]
    have h2 : (fun r => (List.ofFn (word r)).getD i.val 0) = fun r => word r i :=
      funext fun r => hgetD r i.val i.isLt
    rw [h1, h2] at hidx
    exact hidx

/-- **`Preflight.pairedChunks`** (`PointToPointTransposePlan::execute_views`):
on any positive-length descriptor `word : Fin k → Fin n → ℕ`, the 64-word prefix chunks of
`DescriptorAgreement::begin` (`agree_descriptor_words`) and the final `1..=64`-word tail chunk of
`agree_descriptor_and_bits` (`expand_for_max` -> `sem.allreduceMax` -> `paired_max_agrees`)
decide `pairedChunks univ_nonempty word`. -/
theorem pairedChunks_final (sem : MpiSemantics k) {n b : ℕ} (hn : 0 < n)
    (word : Fin k → Fin n → ℕ) (r : Fin k)
    (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
    (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
    (bitsSend : Fin k → Fin b → Std.U64)
    (htailPairs : tailPairs.val = descriptorTailLen n)
    (hchunkVLen : ∀ c < descriptorChunks n, ∀ s, (chunkValues c s).length = 64)
    (hchunkVEq : ∀ c < descriptorChunks n, ∀ s i, i < 64 →
      ((chunkValues c s).val[i]!).val = (List.ofFn (word s)).getD (c * 64 + i) 0)
    (hchunkPLen : ∀ c < descriptorChunks n, ∀ s, (chunkPaired c s).length = 128)
    (htailVLen : ∀ s, (tailValues s).length = tailPairs.val)
    (htailVEq : ∀ s i, i < tailPairs.val →
      ((tailValues s).val[i]!).val = (List.ofFn (word s)).getD (descriptorFront n + i) 0)
    (htailPLen : ∀ s, (tailPaired s).length = 2 * tailPairs.val) :
    ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
      (∀ c < descriptorChunks n, ∀ s,
        expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
      (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
      ∀ (chunkReduced : ℕ → Slice Std.U64)
        (tailWireSent : Fin k → Slice Std.U64)
        (tailWireReduced tailPairedReduced : Slice Std.U64),
        (∀ c < descriptorChunks n,
          wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
        (∀ s, (tailWireSent s).length = b + 2 * tailPairs.val) →
        (∀ s (j : Fin b), (tailWireSent s).val[j.val]! = bitsSend s j) →
        (∀ s i, i < 2 * tailPairs.val →
          (tailWireSent s).val[b + i]! = (tailSent s).val[i]!) →
        wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
        tailPairedReduced.length = 2 * tailPairs.val →
        (∀ i < 2 * tailPairs.val,
          tailPairedReduced.val[i]! = tailWireReduced.val[b + i]!) →
        ∃ (chunkOk : ℕ → Bool) (tailOk : Bool),
          (∀ c < descriptorChunks n,
            paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
          paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
          ((∀ c < descriptorChunks n, chunkOk c = true) ∧ tailOk = true ↔
            pairedChunks (R := univ) univ_nonempty word) := by
  let payload : Fin k → List ℕ := fun s => List.ofFn (word s)
  have hstep : ∀ c, c < descriptorChunks n →
      ∃ sent : Fin k → Slice Std.U64,
        (∀ s, expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), sent s)) ∧
        ∀ red : Slice Std.U64,
          wire red = sem.allreduceMax (fun s => wire (sent s)) r →
          ∃ okc : Bool,
            paired_max_agrees red 64#usize = ok (.Ok okc) ∧
            (okc = true ↔ ∀ i < 64, wordEqual payload (c * 64 + i)) := by
    intro c hc
    obtain ⟨sent, hok, hdata⟩ :=
      prefix_chunk_step sem payload r (chunkValues c) (chunkPaired c) c
        (hchunkVLen c hc) (hchunkVEq c hc) (hchunkPLen c hc)
    refine ⟨sent, hok, fun red hw => ?_⟩
    obtain ⟨hlen, hvals⟩ := hdata red hw
    have hwf := wordEqual_final payload (c * 64) 64#usize red (by decide) hlen
      (fun j hj => (hvals j hj).1) (fun j hj => (hvals j hj).2)
    exact ⟨_, hwf, by simp⟩
  let chunkSent : ℕ → Fin k → Slice Std.U64 := fun c =>
    if hc : c < descriptorChunks n then (hstep c hc).choose else chunkPaired c
  obtain ⟨tailSent, hts, _, htailRed⟩ :=
    reduceMaxWithPrefix_lanes sem b tailPairs bitsSend tailValues tailPaired htailVLen htailPLen
  refine ⟨chunkSent, tailSent, fun c hc s => by simp only [chunkSent, dite_eq_left hc]; exact (hstep c hc).choose_spec.1 s,
    hts, fun chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hchunkW htwsLen htwsPre htwsPost htwRed htpLen htpEq => ?_⟩
  obtain ⟨_, _, htailPair⟩ :=
    htailRed r tailWireSent tailWireReduced tailPairedReduced
      htwsLen htwsPre htwsPost htwRed htpLen htpEq
  have htailDec : ∃ tailOk : Bool,
      paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
      (tailOk = true ↔ ∀ i < tailPairs.val, wordEqual payload (descriptorFront n + i)) := by
    have hwf := wordEqual_final payload (descriptorFront n) tailPairs tailPairedReduced
      (by rw [htailPairs]; unfold descriptorTailLen descriptorFront descriptorChunks; omega) htpLen
      (fun j hj => by rw [(htailPair j hj).1]; congr 1; funext s; exact htailVEq s j hj)
      (fun j hj => by rw [(htailPair j hj).2]; congr 1; funext s; rw [htailVEq s j hj])
    exact ⟨_, hwf, by simp⟩
  obtain ⟨tailOk, htailOkEq, htailOkIff⟩ := htailDec
  have hchunkOkAll : ∀ c, c < descriptorChunks n →
      ∃ okc : Bool,
        paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok okc) ∧
        (okc = true ↔ ∀ i < 64, wordEqual payload (c * 64 + i)) := by
    intro c hc
    have hwc := hchunkW c hc
    simp only [chunkSent, dite_eq_left hc] at hwc
    exact (hstep c hc).choose_spec.2 (chunkReduced c) hwc
  let chunkOk : ℕ → Bool := fun c =>
    if hc : c < descriptorChunks n then (hchunkOkAll c hc).choose else false
  refine ⟨chunkOk, tailOk, fun c hc => ?_, htailOkEq, ?_⟩
  · simp only [chunkOk, dite_eq_left hc]
    exact (hchunkOkAll c hc).choose_spec.1
  · have hcIff : (∀ c < descriptorChunks n, chunkOk c = true) ↔
        ∀ c < descriptorChunks n, ∀ i < 64, wordEqual payload (c * 64 + i) := by
      refine forall_congr' fun c => imp_congr_right fun hc => ?_
      simp only [chunkOk, dite_eq_left hc]
      exact (hchunkOkAll c hc).choose_spec.2
    rw [hcIff, htailOkIff, htailPairs]
    exact (pairedChunks_iff_wordEqual hn word).symm

/-! ## `Preflight.flagPass` (`agree_descriptor_and_bits` + `preflight_outcome`) -/

/-- **`Preflight.flagPass`** (`PointToPointTransposePlan::execute_views`):
in `agree_preflight_and_reservation` -> `agree_descriptor_and_bits`, each rank places
`[indicator (!ok0 s), indicator (!ok1 s)]` ahead of the expanded tail chunk in
`reduce_max_with_prefix` (`expand_for_max` -> `sem.allreduceMax` -> `paired_max_agrees`).
Each reduced failure lane is `0` iff `flagPass univ_nonempty` holds for that flag, and
`preflight_outcome` is guarded on `prefixOk && tailOk` (passing `0` lanes and returning
`DescriptorMismatch` when either prefix or tail fails, matching `preflight.rs:258-267` and
`point_to_point_transpose.rs:300-317`). -/
theorem flagPass_final (sem : MpiSemantics k)
    (prefixOk : Bool) (ok0 ok1 : Fin k → Bool) (localOk : Bool) (r : Fin k)
    (tailPairs : Std.Usize) (htailLe : tailPairs.val ≤ 64)
    (tailValues tailPaired : Fin k → Slice Std.U64)
    (bitsSend : Fin k → Fin 2 → Std.U64)
    (htailVLen : ∀ s, (tailValues s).length = tailPairs.val)
    (htailPLen : ∀ s, (tailPaired s).length = 2 * tailPairs.val)
    (hbit0 : ∀ s, (bitsSend s 0).val = indicator (!ok0 s))
    (hbit1 : ∀ s, (bitsSend s 1).val = indicator (!ok1 s)) :
    ∃ tailSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
      ∀ (tailWireSent : Fin k → Slice Std.U64)
        (tailWireReduced tailPairedReduced : Slice Std.U64),
        (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
        (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
        (∀ s i, i < 2 * tailPairs.val →
          (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
        wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
        tailPairedReduced.length = 2 * tailPairs.val →
        (∀ i < 2 * tailPairs.val,
          tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
        ∃ tailOk : Bool,
          paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
          decide ((tailWireReduced.val[0]!).val = 0) =
            flagPass (R := univ) univ_nonempty ok0 ∧
          decide ((tailWireReduced.val[1]!).val = 0) =
            flagPass (R := univ) univ_nonempty ok1 ∧
          preflight_outcome (prefixOk && tailOk)
              (if prefixOk && tailOk then tailWireReduced.val[0]! else 0#u64)
              (if prefixOk && tailOk then tailWireReduced.val[1]! else 0#u64) localOk =
            ok (if !(prefixOk && tailOk) then .DescriptorMismatch
                else if !flagPass (R := univ) univ_nonempty ok0 then .PreflightFailed
                else if !flagPass (R := univ) univ_nonempty ok1 then
                  (if localOk then .PeerReservationFailed else .LocalReservationFailed)
                else .Proceed) := by
  obtain ⟨tailSent, hok, _, hred⟩ :=
    reduceMaxWithPrefix_lanes sem 2 tailPairs bitsSend tailValues tailPaired htailVLen htailPLen
  refine ⟨tailSent, hok, fun tailWireSent tailWireReduced tailPairedReduced
      htwsLen htwsPre htwsPost htwRed htpLen htpEq => ?_⟩
  obtain ⟨_, hbitsR, _⟩ :=
    hred r tailWireSent tailWireReduced tailPairedReduced
      htwsLen htwsPre htwsPost htwRed htpLen htpEq
  obtain ⟨res, hres, _, hokp⟩ := paired_max_agrees_spec tailPairedReduced tailPairs
  have h64 : 64 ≤ Usize.max / 2 := by
    have hm : Usize.max = 2 ^ System.Platform.numBits - 1 := by
      simp [Usize.max, Usize.numBits]
    rcases System.Platform.numBits_eq with h | h <;> rw [hm, h] <;> omega
  have hle : tailPairs.val ≤ Usize.max / 2 := le_trans htailLe h64
  have h0 : (tailWireReduced.val[0]!).val = univ.sup' univ_nonempty fun s => indicator (!ok0 s) := by
    simpa [hbit0] using hbitsR 0
  have h1 : (tailWireReduced.val[1]!).val = univ.sup' univ_nonempty fun s => indicator (!ok1 s) := by
    simpa [hbit1] using hbitsR 1
  have hfp0 : decide ((tailWireReduced.val[0]!).val = 0) = flagPass (R := univ) univ_nonempty ok0 := by
    unfold flagPass; rw [h0]
  have hfp1 : decide ((tailWireReduced.val[1]!).val = 0) = flagPass (R := univ) univ_nonempty ok1 := by
    unfold flagPass; rw [h1]
  refine ⟨_, by rw [hres, hokp hle htpLen], hfp0, hfp1, ?_⟩
  rw [preflight_outcome_spec]
  congr 1
  by_cases hdesc : prefixOk = true ∧
      pairedMaxAgrees (List.map (fun x => x.val) tailPairedReduced.val) tailPairs.val
  · simp only [hdesc.1, hdesc.2, decide_true, Bool.and_true, Bool.not_true, Bool.false_eq_true,
      ↓reduceIte]
    rw [← hfp0, ← hfp1]
    by_cases hb0 : (tailWireReduced.val[0]!).val = 0
    · by_cases hb1 : (tailWireReduced.val[1]!).val = 0
      · simp only [hb0, hb1, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
          ne_eq, not_true_eq_false]
      · simp only [hb0, hb1, decide_true, decide_false, Bool.not_true, Bool.not_false,
          Bool.false_eq_true, ↓reduceIte, ne_eq, not_true_eq_false, not_false_eq_true]
    · simp only [hb0, decide_false, Bool.not_false, ↓reduceIte, ne_eq, not_false_eq_true]
  · have hbf : (prefixOk && decide (pairedMaxAgrees (List.map (fun x => x.val) tailPairedReduced.val)
        tailPairs.val)) = false := by
      cases hp : prefixOk
      · rfl
      · simp only [Bool.true_and, decide_eq_false_iff_not]
        intro h2
        exact hdesc ⟨hp, h2⟩
    simp only [hbf, Bool.not_false, ↓reduceIte]

/-! ## `TransposePreflight.pointToPointPreflight` (composed), `Preflight.p2pFlagPassOutcome`,
    and `TransposeExecution.agreement` -/

private lemma finishOutcome_p2p_aux {γ : Type}
    (P : Prop) [Decidable P] (okDesc : Bool) (b0 b1 : Std.U64) (resOk : Bool)
    (lr : Except TransposePreflightError γ) :
    (okDesc = true ↔ P) →
    (b0.val = 0 → ∃ v, lr = .ok v) →
    finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed .preparationFailed
      (if !okDesc then .DescriptorMismatch
        else if (if P then b0 else 0#u64).val ≠ 0 then .PreflightFailed
        else if (if P then b1 else 0#u64).val ≠ 0 then
          (if resOk = true then .PeerReservationFailed else .LocalReservationFailed)
        else .Proceed) lr =
      match (if P then some (fun j : Fin 2 => if j.val = 0 then b0.val else b1.val) else none) with
      | none => .error .collectiveDescriptorMismatch
      | some failed =>
        if failed 0 ≠ 0 then
          match lr with | .error e => .error e | .ok _ => .error .collectivePreconditionFailed
        else if failed 1 ≠ 0 then
          if resOk = true then .error .collectivePreconditionFailed else .error .preparationFailed
        else lr := by
  intro hP hlr
  cases okDesc
  · have hnP : ¬ P := fun hp => Bool.false_ne_true (hP.mpr hp)
    simp [hnP, finishOutcome]
  · have hPt : P := hP.mp rfl
    by_cases h0 : b0.val = 0
    · obtain ⟨v, rfl⟩ := hlr h0
      by_cases h1 : b1.val = 0
      · simp [hPt, h0, h1, finishOutcome]
      · cases resOk <;> simp [hPt, h0, h1, finishOutcome]
    · cases lr <;> simp [hPt, h0, finishOutcome]

/-- **`TransposePreflight.pointToPointPreflight`, composed**
(`PointToPointTransposePlan::{execute_views, execute_in_place}`):
strictly staged under `MpiSemantics.allreduceMax`:
1. Header stage (`begin_execute_agreement` -> `agree_header`): every rank runs `expand_for_max`
   on its 5 header words, `sem.allreduceMax` reduces the 10-word wire, and `paired_max_agrees`
   decides `headersEqual`.
2. Header mismatch branch: returns `.error .collectiveDescriptorMismatch` immediately —
   no descriptor chunks, local preparation, reservation, or tail/bit reduction are invoked.
3. Agreed-header continuation: every rank runs `local_reservation_failed` (`local_reservation_stage`)
   and `expand_for_max` on every 64-word prefix chunk and on the final `1..=64`-word tail chunk
   with the 2 failure-bit words `[!preflight_ok, !reservation_ok]`; after `sem.allreduceMax`,
   `paired_max_agrees`, `preflight_outcome`, and `finishOutcome` compute exactly
   `pointToPointPreflight calls localRes reserved r`. -/
theorem pointToPointPreflight_composed_final (sem : MpiSemantics k) {γ : Type}
    (calls : Fin k → ExecCall) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool),
          pointToPointPreflight calls localRes reserved r = .error .collectiveDescriptorMismatch) ∧
      (headersEqual (fun s => (calls s).header) →
        ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool)
          (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(localRes s).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (localRes s) ((localRes s).isOk && !reserved s)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (localRes s).isOk (reserved s) = ok (resFailed s) ∧
              applyLocalReservation TransposePreflightError.preparationFailed (localRes s)
                (resFailed s) =
                p2pReservationResult .preparationFailed localRes reserved s) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                    (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true))
                    (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                        tailOk = true
                      then tailWireReduced.val[0]! else 0#u64)
                    (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                        tailOk = true
                      then tailWireReduced.val[1]! else 0#u64)
                    (applyLocalReservation TransposePreflightError.preparationFailed (localRes r)
                      (resFailed r)).isOk = ok o ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                    .preparationFailed o (localRes r) =
                  pointToPointPreflight calls localRes reserved r) := by
  obtain ⟨headerSent, hheadOk, hheadDec⟩ :=
    headersEqual_composed_final sem headerValues headerPaired hheadLen hheadPLen r
  have hheadFun : (fun s (i : Fin 5) => ((headerValues s).val[i.val]!).val) =
      fun s i => (calls s).header i :=
    funext fun s => funext fun i => hheadEq s i
  refine ⟨headerSent, hheadOk, fun headerReduced hhr => ?_,
    fun hh localRes reserved => by unfold pointToPointPreflight; simp only [hh, not_false_eq_true, ↓reduceIte],
    fun hh localRes reserved chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
        htailPairs hchunkVLen hchunkVEq hchunkPLen htailVLen htailVEq htailPLen hbit0 hbit1 => ?_⟩
  · have h := hheadDec headerReduced hhr
    rwa [hheadFun] at h
  have hres : ∀ s, (applyLocalReservation TransposePreflightError.preparationFailed (localRes s)
      ((localRes s).isOk && !reserved s)).isOk = ((localRes s).isOk && reserved s) := fun s => by
    cases localRes s <;> cases reserved s <;> rfl
  have hbitsSend : ∀ s (j : Fin 2), (bitsSend s j).val =
      indicator (![!(localRes s).isOk, !((localRes s).isOk && reserved s)] j) := by
    intro s j
    fin_cases j
    · simpa only [Fin.zero_eta, Matrix.cons_val_zero] using hbit0 s
    · simpa only [Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero, hres s] using hbit1 s
  obtain ⟨chunkSent, tailSent, hcs, hts, hfused⟩ :=
    fusedBits_composed_final sem (fun s => (calls s).words)
      (fun s => ![!(localRes s).isOk, !((localRes s).isOk && reserved s)]) r
      chunkValues chunkPaired tailPairs tailValues tailPaired bitsSend
      htailPairs hchunkVLen hchunkVEq hchunkPLen htailVLen htailVEq htailPLen hbitsSend
  refine ⟨fun s => (localRes s).isOk && !reserved s, chunkSent, tailSent,
    fun s => ⟨local_reservation_failed_spec _ _, by
      cases hlr : localRes s <;> cases hr : reserved s <;>
        simp only [hlr, hr, applyLocalReservation, p2pReservationResult, Except.isOk, Except.toBool,
          Bool.and_true, Bool.and_false, Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte]⟩,
    hcs, hts, fun chunkReduced tailWireSent tailWireReduced tailPairedReduced
        hchunkW htwsLen htwsPre htwsPost htwRed htpLen htpEq => ?_⟩
  obtain ⟨chunkOk, tailOk, hco, hto, hfb⟩ :=
    hfused chunkReduced tailWireSent tailWireReduced tailPairedReduced
      hchunkW htwsLen htwsPre htwsPost htwRed htpLen htpEq
  have hbitsEq : ∀ j : Fin 2, (tailWireReduced.val[j.val]!).val =
      univ.sup' univ_nonempty fun s =>
        indicator (![!(localRes s).isOk, !((localRes s).isOk && reserved s)] j) := by
    intro j
    obtain ⟨tailSent', hts', _, htailRed'⟩ :=
      reduceMaxWithPrefix_lanes sem 2 tailPairs bitsSend tailValues tailPaired htailVLen htailPLen
    have htsEq : ∀ s, tailSent' s = tailSent s := fun s => by
      have h1 := (hts' s).symm.trans (hts s)
      simp only [Result.ok.injEq, Prod.mk.injEq] at h1
      exact h1.2
    obtain ⟨_, hbr, _⟩ :=
      htailRed' r tailWireSent tailWireReduced tailPairedReduced
        htwsLen htwsPre (fun s i hi => by rw [htwsPost s i hi, htsEq s]) htwRed htpLen htpEq
    rw [hbr j]
    congr 1; funext s
    exact hbitsSend s j
  refine ⟨chunkOk, tailOk, _, hco, hto, by rw [hres r]; exact preflight_outcome_spec _ _ _ _, ?_⟩
  unfold pointToPointPreflight
  rw [hfb]
  simp only [hh, not_true_eq_false, ↓reduceIte]
  have hokDescEq :
      (decide (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) && tailOk) = true ↔
        (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧ tailOk = true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]
  have hfunEq : (fun j : Fin 2 => (tailWireReduced.val[j.val]!).val) =
      (fun j : Fin 2 => if j.val = 0 then (tailWireReduced.val[0]!).val else (tailWireReduced.val[1]!).val) := by
    funext j; fin_cases j <;> rfl
  have hhlr : (tailWireReduced.val[0]!).val = 0 → ∃ v, localRes r = .ok v := by
    intro hb0
    have hall0 : ∀ s, (!(localRes s).isOk) = false :=
      (indicator_sup_zero (fun s => !(localRes s).isOk)).mp
        (by simpa only [Matrix.cons_val_zero, Fin.val_zero] using (hbitsEq 0).symm.trans hb0)
    cases hlr : localRes r with
    | error _ =>
      have hfalse := hall0 r
      rw [hlr] at hfalse
      cases hfalse
    | ok v => exact ⟨v, rfl⟩
  rw [hfunEq]
  exact finishOutcome_p2p_aux
    ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧ tailOk = true)
    (decide (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) && tailOk)
    (tailWireReduced.val[0]!) (tailWireReduced.val[1]!)
    ((localRes r).isOk && reserved r) (localRes r) hokDescEq hhlr

/-- **`Preflight.p2pFlagPassOutcome`** (`PointToPointTransposePlan::execute_views`):
composing `pointToPointPreflight_composed_final` with `TransposePreflight.pointToPointPreflight_eq`
shows that the strictly staged header -> prefix chunks + `local_reservation_stage` + fused
tail/bits + `preflight_outcome` protocol computes `Preflight.p2pFlagPassOutcome` on all bounded
execution calls (`descReady = fun _ => true`). -/
theorem p2pFlagPassOutcome_final (sem : MpiSemantics k) {γ : Type}
    (calls : Fin k → ExecCall) (hbound : ∀ s, (calls s).Bounded) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool),
          p2pFlagPassOutcome .collectiveDescriptorMismatch .preparationFailed .preparationFailed
            .collectivePreconditionFailed (fun s => (calls s).header) (fun _ => true)
            (fun s => (calls s).words) localRes reserved r =
            .error .collectiveDescriptorMismatch) ∧
      (headersEqual (fun s => (calls s).header) →
        ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool)
          (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(localRes s).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (localRes s) ((localRes s).isOk && !reserved s)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (localRes s).isOk (reserved s) = ok (resFailed s) ∧
              applyLocalReservation TransposePreflightError.preparationFailed (localRes s)
                (resFailed s) =
                p2pReservationResult .preparationFailed localRes reserved s) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                    (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true))
                    (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                        tailOk = true
                      then tailWireReduced.val[0]! else 0#u64)
                    (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                        tailOk = true
                      then tailWireReduced.val[1]! else 0#u64)
                    (applyLocalReservation TransposePreflightError.preparationFailed (localRes r)
                      (resFailed r)).isOk = ok o ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                    .preparationFailed o (localRes r) =
                  p2pFlagPassOutcome .collectiveDescriptorMismatch .preparationFailed
                    .preparationFailed .collectivePreconditionFailed
                    (fun s => (calls s).header) (fun _ => true)
                    (fun s => (calls s).words) localRes reserved r) := by
  have heq : ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool),
      p2pFlagPassOutcome .collectiveDescriptorMismatch .preparationFailed .preparationFailed
        .collectivePreconditionFailed (fun s => (calls s).header) (fun _ => true)
        (fun s => (calls s).words) localRes reserved r =
      pointToPointPreflight calls localRes reserved r := fun localRes reserved =>
    (congrFun (pointToPointPreflight_eq calls hbound localRes reserved) r).symm
  simpa only [heq] using
    pointToPointPreflight_composed_final sem calls r headerValues headerPaired hheadLen hheadEq hheadPLen

/-- **`TransposeExecution.agreement` for point-to-point**
(`PointToPointTransposePlan::{execute_views, execute_in_place}`):
direct instantiation of `pointToPointPreflight_composed_final` at `mode = .pointToPoint`. -/
theorem agreement_p2p_final (sem : MpiSemantics k) {γ : Type}
    (calls : Fin k → ExecCall) (r : Fin k)
    (headerValues headerPaired : Fin k → Slice Std.U64)
    (hheadLen : ∀ s, (headerValues s).length = 5)
    (hheadEq : ∀ s (i : Fin 5), ((headerValues s).val[i.val]!).val = (calls s).header i)
    (hheadPLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (headerValues s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      (∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header)))) ∧
      (¬ headersEqual (fun s => (calls s).header) →
        ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool),
          agreement .pointToPoint calls localRes reserved r = .error .collectiveDescriptorMismatch) ∧
      (headersEqual (fun s => (calls s).header) →
        ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool)
          (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
          (tailPairs : Std.Usize) (tailValues tailPaired : Fin k → Slice Std.U64)
          (bitsSend : Fin k → Fin 2 → Std.U64),
          tailPairs.val = descriptorTailLen (calls r).words.length →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkValues c s).length = 64) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
            ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
          (∀ c < descriptorChunks (calls r).words.length, ∀ s, (chunkPaired c s).length = 128) →
          (∀ s, (tailValues s).length = tailPairs.val) →
          (∀ s i, i < tailPairs.val →
            ((tailValues s).val[i]!).val =
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
          (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
          (∀ s, (bitsSend s 0).val = indicator (!(localRes s).isOk)) →
          (∀ s, (bitsSend s 1).val =
            indicator (!(applyLocalReservation TransposePreflightError.preparationFailed
              (localRes s) ((localRes s).isOk && !reserved s)).isOk)) →
          ∃ (resFailed : Fin k → Bool)
            (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
            (∀ s, local_reservation_failed (localRes s).isOk (reserved s) = ok (resFailed s) ∧
              applyLocalReservation TransposePreflightError.preparationFailed (localRes s)
                (resFailed s) =
                p2pReservationResult .preparationFailed localRes reserved s) ∧
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
            (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
            ∀ (chunkReduced : ℕ → Slice Std.U64)
              (tailWireSent : Fin k → Slice Std.U64)
              (tailWireReduced tailPairedReduced : Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length,
                wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
              (∀ s, (tailWireSent s).length = 2 + 2 * tailPairs.val) →
              (∀ s (j : Fin 2), (tailWireSent s).val[j.val]! = bitsSend s j) →
              (∀ s i, i < 2 * tailPairs.val →
                (tailWireSent s).val[2 + i]! = (tailSent s).val[i]!) →
              wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
              tailPairedReduced.length = 2 * tailPairs.val →
              (∀ i < 2 * tailPairs.val,
                tailPairedReduced.val[i]! = tailWireReduced.val[2 + i]!) →
              ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                (∀ c < descriptorChunks (calls r).words.length,
                  paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                paired_max_agrees tailPairedReduced tailPairs = ok (.Ok tailOk) ∧
                preflight_outcome
                    (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                      tailOk = true))
                    (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                        tailOk = true
                      then tailWireReduced.val[0]! else 0#u64)
                    (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
                        tailOk = true
                      then tailWireReduced.val[1]! else 0#u64)
                    (applyLocalReservation TransposePreflightError.preparationFailed (localRes r)
                      (resFailed r)).isOk = ok o ∧
                finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
                    .preparationFailed o (localRes r) =
                  agreement .pointToPoint calls localRes reserved r) :=
  pointToPointPreflight_composed_final sem calls r headerValues headerPaired hheadLen hheadEq hheadPLen

end PencilSpec.Impl.Array.Transpose.P2pPreflight
