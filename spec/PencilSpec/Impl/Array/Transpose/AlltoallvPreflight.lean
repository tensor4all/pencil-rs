import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.Array.PreflightKernelRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.ExecutionPreflightRefinement

/-!
# Composed Alltoallv transpose execution preflight under `MpiSemantics` (#445, 10d1)

Composes `MpiSemantics.allreduceMax` with `PreflightKernel.{expand_for_max, paired_max_agrees,
preflight_outcome}` across `AllToAllvTransposePlan::{execute_views, execute_in_place}` ->
`agree_execute_preflight` -> `begin_execute_agreement` / `agree_descriptor_and_preflight`:

- `wordEqual_composed_final`: one reduced descriptor chunk (`agree_descriptor_words` prefix chunk
  with `b = 0` or `agree_descriptor_and_bits` fused tail with `b` prefix words) from
  `expand_for_max` through `MpiSemantics.allreduceMax` to `paired_max_agrees`, deciding
  `TransposePreflight.wordEqual` across the chunk.
- `fusedBits_composed_final`: all prefix chunks (`64` words each) and the fused tail (`b` prefix
  bits + `1..=64` descriptor words) from `expand_for_max` through `MpiSemantics.allreduceMax` to
  `paired_max_agrees`, computing `TransposePreflight.fusedBits`.
- `allToAllPreflight_composed_final`: staged header agreement (`expand_for_max` + `allreduceMax` +
  `paired_max_agrees`), early exit on header mismatch before any descriptor or preflight work, and
  agreed-header continuation (`DescriptorAgreement::begin` + `agree_descriptor_and_preflight` ->
  `preflight_outcome` + `finishOneBit`), computing `TransposePreflight.allToAllPreflight`.
- `agreement_alltoallv_final`: `TransposeExecution.agreement .allToAllv` (independent of
  `reserved`, since Alltoallv has no request-vector reservation bit).
-/

namespace PencilSpec.Impl.Array.Transpose.AlltoallvPreflight

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Spec.Array.Transpose (TransposePreflightError)
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.Array.PreflightKernelRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.ExecutionPreflightRefinement

variable {k : ℕ} [NeZero k]

private lemma usize_half_ge_64 : 64 ≤ Usize.max / 2 := by
  have h2 : (2 ^ 32 - 1) / 2 ≤ Usize.max / 2 :=
    Nat.div_le_div_right PencilSpec.Impl.RefinementCommon.usize_max_ge
  norm_num at h2 ⊢
  omega

/-- Lane-by-lane MAX reduction of `[prefixBuf, expand_for_max values]` (`reduce_max_with_prefix`). -/
theorem reduce_max_with_prefix_lanes (sem : MpiSemantics k) {b : ℕ} (pairs : Std.Usize)
    (prefixBuf : Fin k → Fin b → Std.U64) (values paired : Fin k → Slice Std.U64)
    (hvalLen : ∀ s, (values s).length = pairs.val)
    (hpairLen : ∀ s, (paired s).length = 2 * pairs.val) :
    ∃ sent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (values s) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ (r : Fin k) (wireSent : Fin k → Slice Std.U64) (wireReduced pairedReduced : Slice Std.U64),
        (∀ s, (wireSent s).length = b + 2 * pairs.val) →
        (∀ s (j : Fin b), (wireSent s).val[j.val]! = prefixBuf s j) →
        (∀ s i, i < 2 * pairs.val → (wireSent s).val[b + i]! = (sent s).val[i]!) →
        wire wireReduced = sem.allreduceMax (fun s => wire (wireSent s)) r →
        pairedReduced.length = 2 * pairs.val →
        (∀ i < 2 * pairs.val, pairedReduced.val[i]! = wireReduced.val[b + i]!) →
        wireReduced.length = b + 2 * pairs.val ∧
        (∀ j : Fin b, (wireReduced.val[j.val]!).val =
          univ.sup' univ_nonempty fun s => (prefixBuf s j).val) ∧
        (∀ i < pairs.val, (pairedReduced.val[i]!).val =
          univ.sup' univ_nonempty fun s => ((values s).val[i]!).val) ∧
        (∀ i < pairs.val, (pairedReduced.val[pairs.val + i]!).val =
          univ.sup' univ_nonempty fun s => complement 64 ((values s).val[i]!).val) := by
  choose sent hok hlen hexp using fun s =>
    expand_for_max_spec (values s) (paired s) (by rw [hpairLen s, hvalLen s])
  refine ⟨sent, hok, fun r wireSent wireReduced pairedReduced
      hwLen hwPre hwTail hred hprLen hprEq => ?_⟩
  rw [sem.allreduceMax_lanes (b + 2 * pairs.val) _
    (fun s => by rw [wire_length, hwLen s])] at hred
  have hlenR : wireReduced.length = b + 2 * pairs.val := by
    have := congrArg List.length hred
    rwa [wire_length, List.length_ofFn] at this
  have lane : ∀ idx (hidx : idx < b + 2 * pairs.val),
      ((wireReduced.val[idx]!).val : ℤ) =
        univ.sup' univ_nonempty fun s => (((wireSent s).val[idx]!).val : ℤ) := by
    intro idx hidx
    have := congrArg (fun l => l.getD idx 0) hred
    simp only [wire_getD] at this
    rw [this, List.getD_eq_getElem?_getD, List.getElem?_ofFn]
    simp [hidx]
  refine ⟨hlenR, fun j => ?_, fun i hi => ?_, fun i hi => ?_⟩
  · have h := lane j.val (by omega)
    rw [sup'_cast] at h
    rw [Nat.cast_inj.mp h]
    congr 1; funext s
    rw [hwPre s j]
  · have h := lane (b + i) (by omega)
    rw [sup'_cast] at h
    rw [hprEq i (by omega), Nat.cast_inj.mp h]
    congr 1; funext s
    rw [hwTail s i (by omega)]
    exact congrArg (·.val) (hexp s i (by rw [hvalLen s]; exact hi)).1
  · have h := lane (b + (pairs.val + i)) (by omega)
    rw [sup'_cast] at h
    rw [hprEq (pairs.val + i) (by omega), Nat.cast_inj.mp h]
    congr 1; funext s
    rw [hwTail s (pairs.val + i) (by omega)]
    have := (hexp s i (by rw [hvalLen s]; exact hi)).2
    rwa [hvalLen s] at this

/-! ## Coverage finals (#445, 10d1) -/

/-- **`TransposePreflight.wordEqual`, composed** (`AllToAllvTransposePlan::{execute_views,
execute_in_place}` -> `agree_descriptor_words` / `agree_descriptor_and_bits` ->
`reduce_max_with_prefix`): on every chunk of `pairs ≤ 64` descriptor words starting at `base`
(with `b = 0` for prefix chunks and `b = 1` for the fused tail), every rank's `expand_for_max`
succeeds, and on the `MPI_Allreduce(MAX)` buffer `paired_max_agrees` decides `wordEqual` across
the chunk. -/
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
  obtain ⟨sent, hok, hlanes⟩ :=
    reduce_max_with_prefix_lanes sem pairs prefixBuf values paired hvalLen hpairLen
  refine ⟨sent, hok, fun wireSent wireReduced pairedReduced
      hwLen hwPre hwTail hred hprLen hprEq => ?_⟩
  obtain ⟨-, -, hmax, hmin⟩ :=
    hlanes r wireSent wireReduced pairedReduced hwLen hwPre hwTail hred hprLen hprEq
  exact wordEqual_final payload base pairs pairedReduced hpairs hprLen
    (fun j hj => by rw [hmax j hj]; congr 1; funext s; exact hvalEq s j hj)
    (fun j hj => by rw [hmin j hj]; congr 1; funext s; rw [hvalEq s j hj])

/-- **`TransposePreflight.fusedBits`, composed** (`AllToAllvTransposePlan::{execute_views,
execute_in_place}` -> `DescriptorAgreement::begin` + `agree_descriptor_and_bits`):
with every rank supplying its prefix chunks of 64 words (`b = 0`) and its final `1..=64`-word
descriptor tail prefixed by `b` failure-bit indicator words, every rank's `expand_for_max`
succeeds on every chunk and the tail, and on the `MPI_Allreduce(MAX)` buffers `paired_max_agrees`
and the reduced prefix bits compute `TransposePreflight.fusedBits`. -/
theorem fusedBits_composed_final {b : ℕ} (sem : MpiSemantics k)
    (payload : Fin k → List ℕ) (bits : Fin k → Fin b → Bool) (r : Fin k)
    (tailPairs : Std.Usize)
    (htailPairs : tailPairs.val = descriptorTailLen (payload r).length)
    (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
    (hchunkValLen : ∀ c < descriptorChunks (payload r).length, ∀ s,
      (chunkValues c s).length = 64)
    (hchunkValEq : ∀ c < descriptorChunks (payload r).length, ∀ s i, i < 64 →
      ((chunkValues c s).val[i]!).val = (payload s).getD (c * 64 + i) 0)
    (hchunkPairLen : ∀ c < descriptorChunks (payload r).length, ∀ s,
      (chunkPaired c s).length = 128)
    (tailPrefix : Fin k → Fin b → Std.U64)
    (htailPreEq : ∀ s (j : Fin b), (tailPrefix s j).val = indicator (bits s j))
    (tailValues tailPaired : Fin k → Slice Std.U64)
    (htailValLen : ∀ s, (tailValues s).length = tailPairs.val)
    (htailValEq : ∀ s i, i < tailPairs.val →
      ((tailValues s).val[i]!).val =
        (payload s).getD (descriptorFront (payload r).length + i) 0)
    (htailPairLen : ∀ s, (tailPaired s).length = 2 * tailPairs.val) :
    ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
      (∀ c < descriptorChunks (payload r).length, ∀ s,
        expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
      (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
      ∀ (chunkReduced : ℕ → Slice Std.U64)
        (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
        (∀ c < descriptorChunks (payload r).length,
          wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
        (∀ s, (tailWireSent s).length = b + 2 * tailPairs.val) →
        (∀ s (j : Fin b), (tailWireSent s).val[j.val]! = tailPrefix s j) →
        (∀ s i, i < 2 * tailPairs.val →
          (tailWireSent s).val[b + i]! = (tailSent s).val[i]!) →
        wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
        tailReduced.length = 2 * tailPairs.val →
        (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[b + i]!) →
        ∃ (chunkOk : ℕ → Bool) (tailOk : Bool),
          (∀ c < descriptorChunks (payload r).length,
            paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
          paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
          fusedBits payload bits r =
            if (∀ c < descriptorChunks (payload r).length, chunkOk c = true) ∧ tailOk = true
            then some fun j => (tailWireReduced.val[j.val]!).val
            else none := by
  have hchunkStep : ∀ c, ∃ sent : Fin k → Slice Std.U64,
      (c < descriptorChunks (payload r).length →
        (∀ s, expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), sent s)) ∧
        ∀ chunkRed : Slice Std.U64,
          wire chunkRed = sem.allreduceMax (fun s => wire (sent s)) r →
          chunkRed.length = 128 ∧
          ∀ i < 64,
            (chunkRed.val[i]!).val =
              univ.sup' univ_nonempty (fun s => (payload s).getD (c * 64 + i) 0) ∧
            (chunkRed.val[64 + i]!).val =
              univ.sup' univ_nonempty (fun s => complement 64 ((payload s).getD (c * 64 + i) 0))) := by
    intro c
    by_cases hc : c < descriptorChunks (payload r).length
    · obtain ⟨sent, hok, hlanes⟩ :=
        reduce_max_with_prefix_lanes sem 64#usize (fun _ (j : Fin 0) => Fin.elim0 j)
          (chunkValues c) (chunkPaired c) (hchunkValLen c hc) (hchunkPairLen c hc)
      refine ⟨sent, fun _ => ⟨hok, fun chunkRed hred => ?_⟩⟩
      have hlenSent : ∀ s, (sent s).length = 128 := fun s => by
        obtain ⟨sent', hok', hlen', _⟩ :=
          expand_for_max_spec (chunkValues c s) (chunkPaired c s)
            (by rw [hchunkPairLen c hc s, hchunkValLen c hc s])
        rw [hok s] at hok'
        have hEq : sent s = sent' := by
          have := Result.ok_injective hok'
          exact (Prod.mk.inj this).2
        rw [hEq, hlen', hchunkPairLen c hc s]
      have hlenRed : chunkRed.length = 128 := by
        rw [sem.allreduceMax_lanes 128 _ (fun s => by rw [wire_length, hlenSent s])] at hred
        have := congrArg List.length hred
        rwa [wire_length, List.length_ofFn] at this
      obtain ⟨-, -, hmax, hmin⟩ :=
        hlanes r sent chunkRed chunkRed
          (fun s => by simpa using hlenSent s) (fun _ j => Fin.elim0 j)
          (fun _ _ _ => by simp) hred hlenRed (fun _ _ => by simp)
      refine ⟨hlenRed, fun i hi => ⟨?_, ?_⟩⟩
      · rw [hmax i hi]; congr 1; funext s; exact hchunkValEq c hc s i hi
      · have h := hmin i hi
        change (chunkRed.val[64 + i]!).val = _ at h
        rw [h]; congr 1; funext s; rw [hchunkValEq c hc s i hi]
    · exact ⟨fun s => chunkPaired c s, fun h => absurd h hc⟩
  choose chunkSent hchunkSpec using hchunkStep
  obtain ⟨tailSent, htailOk, htailLanes⟩ :=
    reduce_max_with_prefix_lanes sem tailPairs tailPrefix tailValues tailPaired
      htailValLen htailPairLen
  refine ⟨chunkSent, tailSent, fun c hc => (hchunkSpec c hc).1, htailOk,
    fun chunkReduced tailWireSent tailWireReduced tailReduced
      hchunkRed htwLen htwPre htwTail htwRed htrLen htrEq => ?_⟩
  have hchunkMeta := fun c hc => (hchunkSpec c hc).2 (chunkReduced c) (hchunkRed c hc)
  obtain ⟨-, hbitsMax, htailMax, htailMin⟩ :=
    htailLanes r tailWireSent tailWireReduced tailReduced
      htwLen htwPre htwTail htwRed htrLen htrEq
  exact fusedBits_final payload bits r chunkReduced tailReduced tailPairs
    (fun j => tailWireReduced.val[j.val]!) htailPairs
    (fun c hc => (hchunkMeta c hc).1)
    (fun c hc => (hchunkMeta c hc).2)
    htrLen
    (fun i hi => ⟨by rw [htailMax i hi]; congr 1; funext s; exact htailValEq s i hi,
      by rw [htailMin i hi]; congr 1; funext s; rw [htailValEq s i hi]⟩)
    (fun j => by rw [hbitsMax j]; congr 1; funext s; exact htailPreEq s j)

/-- **`TransposePreflight.allToAllPreflight`, composed** (`AllToAllvTransposePlan::{execute_views,
execute_in_place}` -> `agree_execute_preflight`):
- Stage 1 (header): every rank runs `expand_for_max` on its 5-word header, MPI runs
  `allreduceMax`, and `paired_max_agrees` decides `headersEqual`. On mismatch,
  `begin_execute_agreement` returns `CollectiveDescriptorMismatch` = `allToAllPreflight` before
  any descriptor chunks, local preflight, or fused tail reduction.
- Stage 2 (agreed headers): every rank expands its 64-word descriptor chunks and its fused tail
  (prefixed with the one failure-bit indicator `!(localRes s).isOk`), MPI runs `allreduceMax`,
  `paired_max_agrees` checks every chunk and the tail, and `preflight_outcome` + `finishOneBit`
  compute `TransposePreflight.allToAllPreflight`. -/
theorem allToAllPreflight_composed_final {γ : Type} (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (r : Fin k)
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          ∀ localRes : Fin k → Except TransposePreflightError γ,
            allToAllPreflight calls localRes r = .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          ∀ (localRes : Fin k → Except TransposePreflightError γ)
            (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(localRes s).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (localRes r) =
                    allToAllPreflight calls localRes r) := by
  obtain ⟨headerSent, hhOk, hhLanes⟩ :=
    reduce_max_with_prefix_lanes sem 5#usize (fun _ (j : Fin 0) => Fin.elim0 j)
      header headerPaired hhLen hhPairLen
  refine ⟨headerSent, hhOk, fun headerReduced hhRed => ?_⟩
  have hlenSent : ∀ s, (headerSent s).length = 10 := fun s => by
    obtain ⟨sent', hok', hlen', _⟩ :=
      expand_for_max_spec (header s) (headerPaired s) (by rw [hhPairLen s, hhLen s])
    rw [hhOk s] at hok'
    have hEq : headerSent s = sent' := (Prod.mk.inj (Result.ok_injective hok')).2
    rw [hEq, hlen', hhPairLen s]
  have hhRedLen : headerReduced.length = 10 := by
    rw [sem.allreduceMax_lanes 10 _ (fun s => by rw [wire_length, hlenSent s])] at hhRed
    have := congrArg List.length hhRed
    rwa [wire_length, List.length_ofFn] at this
  obtain ⟨-, -, hhMax, hhMin⟩ :=
    hhLanes r headerSent headerReduced headerReduced
      (fun s => by simpa using hlenSent s) (fun _ j => Fin.elim0 j)
      (fun _ _ _ => by simp) hhRed hhRedLen (fun _ _ => by simp)
  have hLocal := allToAllPreflight_final (γ := γ) calls r headerReduced hhRedLen
    (fun i => by rw [hhMax i.val i.isLt]; congr 1; funext s; exact hhEq s i)
    (fun i => by
      have h := hhMin i.val i.isLt
      change (headerReduced.val[5 + i.val]!).val = _ at h
      rw [h]; congr 1; funext s; rw [hhEq s i])
  refine ⟨hLocal.1, hLocal.2.1, fun hAgree localRes tailPairs chunkValues chunkPaired
      tailPrefix tailValues tailPaired htp hcLen hcEq hcpLen hpre htvLen htvEq htpLen => ?_⟩
  obtain ⟨chunkSent, tailSent, hcOk, htOk, hFused⟩ :=
    fusedBits_composed_final (b := 1) sem (fun s => (calls s).words)
      (fun s (_ : Fin 1) => !(localRes s).isOk) r tailPairs htp chunkValues chunkPaired
      hcLen hcEq hcpLen tailPrefix (fun s j => by fin_cases j; exact hpre s)
      tailValues tailPaired htvLen htvEq htpLen
  refine ⟨chunkSent, tailSent, hcOk, htOk, fun chunkReduced tailWireSent tailWireReduced
      tailReduced hcRed htwLen htwPre htwTail htwRed htrLen htrEq => ?_⟩
  obtain ⟨chunkOk, tailOk, hcAgree, htAgree, hfused⟩ :=
    hFused chunkReduced tailWireSent tailWireReduced tailReduced
      hcRed htwLen (fun s j => by fin_cases j; exact htwPre s) htwTail htwRed htrLen htrEq
  obtain ⟨tailSent', htOk', htLanes⟩ :=
    reduce_max_with_prefix_lanes sem tailPairs tailPrefix tailValues tailPaired htvLen htpLen
  obtain ⟨-, hbitsMax, -, -⟩ :=
    htLanes r tailWireSent tailWireReduced tailReduced htwLen
      (fun s j => by fin_cases j; exact htwPre s)
      (fun s i hi => by
        have hEq : tailSent s = tailSent' s := by
          have h1 := htOk s
          have h2 := htOk' s
          rw [h1] at h2
          exact (Prod.mk.inj (Result.ok_injective h2)).2
        rw [← hEq]; exact htwTail s i hi)
      htwRed htrLen htrEq
  have hbit0 : (tailWireReduced.val[0]!).val =
      univ.sup' univ_nonempty fun s => indicator (!(localRes s).isOk) := by
    have h := hbitsMax 0
    change (tailWireReduced.val[0]!).val = _ at h
    rw [h]; congr 1; funext s; exact hpre s
  refine ⟨chunkOk, tailOk, _, hcAgree, htAgree, preflight_outcome_spec _ _ _ _, ?_⟩
  unfold allToAllPreflight
  rw [hfused]
  by_cases heq : (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
      tailOk = true
  · have hc := eq_true heq.1
    by_cases hb : (tailWireReduced.val[0]!).val = 0
    · have hall : ∀ s, (!(localRes s).isOk) = false :=
        (indicator_sup_zero (fun s => !(localRes s).isOk)).mp (hbit0.symm.trans hb)
      have hb' : ((tailWireReduced.val[0]?.getD default)).val = 0 := by
        simpa [List.getElem!_eq_getElem?_getD] using hb
      cases hlr : localRes r with
      | error e =>
        have := hall r; simp [hlr, Except.isOk, Except.toBool] at this
      | ok v =>
        simp [hAgree, heq, hc, hb', hlr, finishOneBit]
    · have hb' : ((tailWireReduced.val[0]?.getD default)).val ≠ 0 := by
        simpa [List.getElem!_eq_getElem?_getD] using hb
      cases localRes r with
      | error e =>
        simp [hAgree, heq, hc, hb', finishOneBit]
      | ok v =>
        simp [hAgree, heq, hc, hb', finishOneBit]
  · simp [hAgree, heq, finishOneBit]

/-- **`TransposeExecution.agreement` for Alltoallv** (`AllToAllvTransposePlan::{execute_views,
execute_in_place}` -> `agree_execute_preflight`): `agreement .allToAllv calls localRes reserved r`
equals `allToAllPreflight calls localRes r` (ignoring `reserved`), refined end-to-end under
`MpiSemantics` by `expand_for_max`, `paired_max_agrees`, `preflight_outcome`, and `finishOneBit`. -/
theorem agreement_alltoallv_final {γ : Type} (sem : MpiSemantics k)
    (calls : Fin k → ExecCall) (reserved : Fin k → Bool) (r : Fin k)
    (header headerPaired : Fin k → Slice Std.U64)
    (hhLen : ∀ s, (header s).length = 5)
    (hhEq : ∀ s (i : Fin 5), ((header s).val[i.val]!).val = (calls s).header i)
    (hhPairLen : ∀ s, (headerPaired s).length = 10) :
    ∃ headerSent : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (header s) (headerPaired s) = ok (.Ok (), headerSent s)) ∧
      ∀ headerReduced : Slice Std.U64,
        wire headerReduced = sem.allreduceMax (fun s => wire (headerSent s)) r →
        paired_max_agrees headerReduced 5#usize =
          ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
        (¬ headersEqual (fun s => (calls s).header) →
          ∀ localRes : Fin k → Except TransposePreflightError γ,
            agreement .allToAllv calls localRes reserved r =
              .error .collectiveDescriptorMismatch) ∧
        (headersEqual (fun s => (calls s).header) →
          ∀ (localRes : Fin k → Except TransposePreflightError γ)
            (tailPairs : Std.Usize)
            (chunkValues chunkPaired : ℕ → Fin k → Slice Std.U64)
            (tailPrefix : Fin k → Fin 1 → Std.U64)
            (tailValues tailPaired : Fin k → Slice Std.U64),
            tailPairs.val = descriptorTailLen (calls r).words.length →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkValues c s).length = 64) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s i, i < 64 →
              ((chunkValues c s).val[i]!).val = (calls s).words.getD (c * 64 + i) 0) →
            (∀ c < descriptorChunks (calls r).words.length, ∀ s,
              (chunkPaired c s).length = 128) →
            (∀ s, (tailPrefix s 0).val = indicator (!(localRes s).isOk)) →
            (∀ s, (tailValues s).length = tailPairs.val) →
            (∀ s i, i < tailPairs.val →
              ((tailValues s).val[i]!).val =
                (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) →
            (∀ s, (tailPaired s).length = 2 * tailPairs.val) →
            ∃ (chunkSent : ℕ → Fin k → Slice Std.U64) (tailSent : Fin k → Slice Std.U64),
              (∀ c < descriptorChunks (calls r).words.length, ∀ s,
                expand_for_max (chunkValues c s) (chunkPaired c s) = ok (.Ok (), chunkSent c s)) ∧
              (∀ s, expand_for_max (tailValues s) (tailPaired s) = ok (.Ok (), tailSent s)) ∧
              ∀ (chunkReduced : ℕ → Slice Std.U64)
                (tailWireSent : Fin k → Slice Std.U64) (tailWireReduced tailReduced : Slice Std.U64),
                (∀ c < descriptorChunks (calls r).words.length,
                  wire (chunkReduced c) = sem.allreduceMax (fun s => wire (chunkSent c s)) r) →
                (∀ s, (tailWireSent s).length = 1 + 2 * tailPairs.val) →
                (∀ s, (tailWireSent s).val[0]! = tailPrefix s 0) →
                (∀ s i, i < 2 * tailPairs.val →
                  (tailWireSent s).val[1 + i]! = (tailSent s).val[i]!) →
                wire tailWireReduced = sem.allreduceMax (fun s => wire (tailWireSent s)) r →
                tailReduced.length = 2 * tailPairs.val →
                (∀ i < 2 * tailPairs.val, tailReduced.val[i]! = tailWireReduced.val[1 + i]!) →
                ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
                  (∀ c < descriptorChunks (calls r).words.length,
                    paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
                  paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
                  preflight_outcome
                      (decide ((∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true))
                      (if (∀ c < descriptorChunks (calls r).words.length,
                        chunkOk c = true) ∧ tailOk = true
                        then tailWireReduced.val[0]! else 0#u64)
                      0#u64 true = ok o ∧
                  finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o
                      (localRes r) =
                    agreement .allToAllv calls localRes reserved r) :=
  allToAllPreflight_composed_final sem calls r header headerPaired hhLen hhEq hhPairLen

end PencilSpec.Impl.Array.Transpose.AlltoallvPreflight
