import Aeneas
import PencilSpec.Algorithm.Array.Preflight
import PencilSpec.Algorithm.Array.TransposePreflight
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.Array.PreflightKernelRefinement

/-!
# The transpose execution preflight decision: `preflight_outcome`

`agree_descriptor_and_preflight` (`preflight.rs`, Alltoallv) and `agree_preflight_and_reservation`
(`point_to_point_transpose.rs`) pass the descriptor comparison of `agree_descriptor_and_bits` and
its MAX-reduced failure bits to the extracted `preflight_outcome`, then map the outcome to a
result (`finishOneBit`, `finishOutcome`). Before that, `begin_execute_agreement` returns
`CollectiveDescriptorMismatch` when `paired_max_agrees` rejects the header.

- `preflight_outcome_spec`: the kernel's precedence.
- `allToAllPreflight_final`, `pointToPointPreflight_final` (observation `local`): the header
  result from the reduced header buffer alone, the early mismatch, and, once the headers agree,
  from the reduced descriptor chunk, tail and bit buffers, the extracted kernels and the two
  wrapper steps compute exactly `TransposePreflight.allToAllPreflight` and
  `pointToPointPreflight`.
- `agreePreflightAndReservation_spec`: `preflight_outcome` and its match on every call of
  `agree_preflight_and_reservation`, the flag-pass tail of `Preflight.p2pFlagPassOutcome` (10c).
-/

namespace PencilSpec.Impl.Array.ExecutionPreflightRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.TransposePreflight
open PencilSpec.Spec.Array.Transpose (TransposePreflightError)
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.Array.PreflightKernelRefinement

/-- The match of `agree_descriptor_and_preflight` on `preflight_outcome` (one failure bit, so
only `DescriptorMismatch`, `PreflightFailed` and `Proceed` occur). -/
def finishOneBit {Err α : Type} (mismatch peer : Err) :
    PreflightOutcome → Except Err α → Except Err α
  | .DescriptorMismatch, _ => .error mismatch
  | .PreflightFailed, .error e => .error e
  | .PreflightFailed, .ok _ => .error peer
  | _, res => res

/-- The match of `agree_preflight_and_reservation` on `preflight_outcome`: `mismatch` is
`CollectiveDescriptorMismatch`, `peer` and `localReserve` are its `peer_error` and
`local_reservation_error`. -/
def finishOutcome {Err α : Type} (mismatch peer localReserve : Err) :
    PreflightOutcome → Except Err α → Except Err α
  | .DescriptorMismatch, _ => .error mismatch
  | .PreflightFailed, .error e => .error e
  | .PreflightFailed, .ok _ => .error peer
  | .PeerReservationFailed, _ => .error peer
  | .LocalReservationFailed, _ => .error localReserve
  | .Proceed, res => res

/-- The kernel's precedence: mismatch, then the preflight bit, then the reservation bit, whose
error this rank's own reservation result selects. -/
theorem preflight_outcome_spec (equal : Bool) (preflightFailed reservationFailed : Std.U64)
    (localOk : Bool) :
    preflight_outcome equal preflightFailed reservationFailed localOk = ok
      (if !equal then .DescriptorMismatch
       else if preflightFailed.val ≠ 0 then .PreflightFailed
       else if reservationFailed.val ≠ 0 then
         (if localOk then .PeerReservationFailed else .LocalReservationFailed)
       else .Proceed) := by
  have e (x : Std.U64) : (x != 0#u64) = decide (x.val ≠ 0) := by
    by_cases h : x.val = 0
    · simp [UScalar.eq_of_val_eq (j := 0#u64) (by simpa using h)]
    · simp [show x ≠ 0#u64 from fun e => h (by simp [e]), h]
  unfold preflight_outcome
  simp only [e]
  cases equal <;> by_cases h1 : preflightFailed.val = 0 <;>
    by_cases h2 : reservationFailed.val = 0 <;> cases localOk <;> simp [h1, h2]

private lemma ok_of_isOk {Err α : Type} {res : Except Err α} (h : (!res.isOk) = false) :
    ∃ v, res = .ok v := by
  cases res with
  | error e => simp [Except.isOk, Except.toBool] at h
  | ok v => exact ⟨v, rfl⟩

/-- A reduced failure bit is zero exactly when no rank set it. -/
private lemma bit_zero_iff {k : ℕ} [NeZero k] (bad : Fin k → Bool) (w : Std.U64)
    (hw : w.val = univ.sup' univ_nonempty fun s => indicator (bad s)) :
    w.val = 0 ↔ ∀ s, bad s = false := by
  rw [hw]; exact indicator_sup_zero bad

/-- **Alltoallv (`agree_execute_preflight`).** From the reduced header buffer alone,
`paired_max_agrees` computes `headersEqual`, and on a mismatch `begin_execute_agreement` returns
`allToAllPreflight`'s error before any descriptor or preflight work. In the agreed-header
continuation, for the reduced chunk, tail and bit buffers (`fusedBits_final`'s premises with the
one failure bit `!(localRes s).isOk`), the descriptor kernels, `preflight_outcome` (with the
reduced bit, `0` when the descriptors differ, no reservation bit) and `finishOneBit` compute
`allToAllPreflight`. -/
theorem allToAllPreflight_final {k : ℕ} [NeZero k] {γ : Type}
    (calls : Fin k → ExecCall) (r : Fin k) (headerReduced : Slice Std.U64)
    (hhred : headerReduced.length = 10)
    (hhmax : ∀ i : Fin 5, (headerReduced.val[i.val]!).val =
      univ.sup' univ_nonempty fun s => (calls s).header i)
    (hhmin : ∀ i : Fin 5, (headerReduced.val[5 + i.val]!).val =
      univ.sup' univ_nonempty fun s => complement 64 ((calls s).header i)) :
    paired_max_agrees headerReduced 5#usize =
        ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
    (¬ headersEqual (fun s => (calls s).header) →
      ∀ localRes : Fin k → Except TransposePreflightError γ,
        allToAllPreflight calls localRes r = .error .collectiveDescriptorMismatch) ∧
    (headersEqual (fun s => (calls s).header) →
      ∀ (localRes : Fin k → Except TransposePreflightError γ)
        (chunkReduced : ℕ → Slice Std.U64) (tailReduced : Slice Std.U64)
        (tailPairs : Std.Usize) (bitsReduced : Fin 1 → Std.U64),
      tailPairs.val = descriptorTailLen (calls r).words.length →
      (∀ c < descriptorChunks (calls r).words.length, (chunkReduced c).length = 128) →
      (∀ c < descriptorChunks (calls r).words.length, ∀ i < 64,
        ((chunkReduced c).val[i]!).val =
            univ.sup' univ_nonempty (fun s => (calls s).words.getD (c * 64 + i) 0) ∧
        ((chunkReduced c).val[64 + i]!).val =
            univ.sup' univ_nonempty (fun s =>
              complement 64 ((calls s).words.getD (c * 64 + i) 0))) →
      tailReduced.length = 2 * tailPairs.val →
      (∀ i < tailPairs.val,
        (tailReduced.val[i]!).val =
            univ.sup' univ_nonempty (fun s =>
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) ∧
        (tailReduced.val[tailPairs.val + i]!).val =
            univ.sup' univ_nonempty (fun s =>
              complement 64
                ((calls s).words.getD (descriptorFront (calls r).words.length + i) 0))) →
      (∀ j, (bitsReduced j).val =
        univ.sup' univ_nonempty fun s => indicator (!(localRes s).isOk)) →
      ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
        (∀ c < descriptorChunks (calls r).words.length,
          paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
        paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
        preflight_outcome
            (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
              tailOk = true))
            (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧ tailOk = true
              then bitsReduced 0 else 0#u64)
            0#u64 true = ok o ∧
        finishOneBit .collectiveDescriptorMismatch .collectivePreconditionFailed o (localRes r) =
          allToAllPreflight calls localRes r) := by
  refine ⟨headersEqual_final (fun s => (calls s).header) headerReduced hhred hhmax hhmin,
    fun hh localRes => ?_, fun hh localRes chunkReduced tailReduced tailPairs bitsReduced
      htailPairs hchunkLen hchunkVal htailLen htailVal hbits => ?_⟩
  · simp [allToAllPreflight, hh]
  obtain ⟨chunkOk, tailOk, hchunk, htail, hfused⟩ := fusedBits_final (fun s => (calls s).words)
    (fun s (_ : Fin 1) => !(localRes s).isOk) r chunkReduced tailReduced tailPairs bitsReduced
    htailPairs hchunkLen hchunkVal htailLen htailVal hbits
  refine ⟨chunkOk, tailOk, _, hchunk, htail, preflight_outcome_spec _ _ _ _, ?_⟩
  unfold allToAllPreflight
  rw [hfused]
  by_cases heq : (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
      tailOk = true
  · have hc := eq_true heq.1
    by_cases hb : (bitsReduced 0).val = 0
    · obtain ⟨v, hv⟩ := ok_of_isOk ((bit_zero_iff _ (bitsReduced 0) (hbits 0)).mp hb r)
      simp [hh, heq, hc, hb, hv, finishOneBit]
    · cases localRes r <;> simp [hh, heq, hc, hb, finishOneBit]
  · simp [hh, heq, finishOneBit]

/-- **Point-to-point (`agree_preflight_and_reservation`), entries `execute_views` and
`execute_in_place`.** The header step as for Alltoallv; in the agreed-header continuation, the
same composition with the two bits `!(localRes s).isOk` and
`!((localRes s).isOk && reserved s)`, this rank's reservation result
`(localRes r).isOk && reserved r` and `finishOutcome` with `peer_error =
CollectivePreconditionFailed` and `local_reservation_error = PreparationFailed` computes
`pointToPointPreflight`. -/
theorem pointToPointPreflight_final {k : ℕ} [NeZero k] {γ : Type}
    (calls : Fin k → ExecCall) (r : Fin k) (headerReduced : Slice Std.U64)
    (hhred : headerReduced.length = 10)
    (hhmax : ∀ i : Fin 5, (headerReduced.val[i.val]!).val =
      univ.sup' univ_nonempty fun s => (calls s).header i)
    (hhmin : ∀ i : Fin 5, (headerReduced.val[5 + i.val]!).val =
      univ.sup' univ_nonempty fun s => complement 64 ((calls s).header i)) :
    paired_max_agrees headerReduced 5#usize =
        ok (.Ok (decide (headersEqual fun s => (calls s).header))) ∧
    (¬ headersEqual (fun s => (calls s).header) →
      ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool),
        pointToPointPreflight calls localRes reserved r = .error .collectiveDescriptorMismatch) ∧
    (headersEqual (fun s => (calls s).header) →
      ∀ (localRes : Fin k → Except TransposePreflightError γ) (reserved : Fin k → Bool)
        (chunkReduced : ℕ → Slice Std.U64) (tailReduced : Slice Std.U64)
        (tailPairs : Std.Usize) (bitsReduced : Fin 2 → Std.U64),
      tailPairs.val = descriptorTailLen (calls r).words.length →
      (∀ c < descriptorChunks (calls r).words.length, (chunkReduced c).length = 128) →
      (∀ c < descriptorChunks (calls r).words.length, ∀ i < 64,
        ((chunkReduced c).val[i]!).val =
            univ.sup' univ_nonempty (fun s => (calls s).words.getD (c * 64 + i) 0) ∧
        ((chunkReduced c).val[64 + i]!).val =
            univ.sup' univ_nonempty (fun s =>
              complement 64 ((calls s).words.getD (c * 64 + i) 0))) →
      tailReduced.length = 2 * tailPairs.val →
      (∀ i < tailPairs.val,
        (tailReduced.val[i]!).val =
            univ.sup' univ_nonempty (fun s =>
              (calls s).words.getD (descriptorFront (calls r).words.length + i) 0) ∧
        (tailReduced.val[tailPairs.val + i]!).val =
            univ.sup' univ_nonempty (fun s =>
              complement 64
                ((calls s).words.getD (descriptorFront (calls r).words.length + i) 0))) →
      (∀ j, (bitsReduced j).val = univ.sup' univ_nonempty fun s =>
        indicator (![!(localRes s).isOk, !((localRes s).isOk && reserved s)] j)) →
      ∃ (chunkOk : ℕ → Bool) (tailOk : Bool) (o : PreflightOutcome),
        (∀ c < descriptorChunks (calls r).words.length,
          paired_max_agrees (chunkReduced c) 64#usize = ok (.Ok (chunkOk c))) ∧
        paired_max_agrees tailReduced tailPairs = ok (.Ok tailOk) ∧
        preflight_outcome
            (decide ((∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
              tailOk = true))
            (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧ tailOk = true
              then bitsReduced 0 else 0#u64)
            (if (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧ tailOk = true
              then bitsReduced 1 else 0#u64)
            ((localRes r).isOk && reserved r) = ok o ∧
        finishOutcome .collectiveDescriptorMismatch .collectivePreconditionFailed
            .preparationFailed o (localRes r) =
          pointToPointPreflight calls localRes reserved r) := by
  refine ⟨headersEqual_final (fun s => (calls s).header) headerReduced hhred hhmax hhmin,
    fun hh localRes reserved => ?_, fun hh localRes reserved chunkReduced tailReduced tailPairs
      bitsReduced htailPairs hchunkLen hchunkVal htailLen htailVal hbits => ?_⟩
  · simp [pointToPointPreflight, hh]
  obtain ⟨chunkOk, tailOk, hchunk, htail, hfused⟩ := fusedBits_final (fun s => (calls s).words)
    (fun s => ![!(localRes s).isOk, !((localRes s).isOk && reserved s)]) r chunkReduced
    tailReduced tailPairs bitsReduced htailPairs hchunkLen hchunkVal htailLen htailVal hbits
  refine ⟨chunkOk, tailOk, _, hchunk, htail, preflight_outcome_spec _ _ _ _, ?_⟩
  unfold pointToPointPreflight
  rw [hfused]
  by_cases heq : (∀ c < descriptorChunks (calls r).words.length, chunkOk c = true) ∧
      tailOk = true
  · have hc := eq_true heq.1
    by_cases hb0 : (bitsReduced 0).val = 0
    · obtain ⟨v, hv⟩ := ok_of_isOk
        ((bit_zero_iff _ (bitsReduced 0) (by simpa using hbits 0)).mp hb0 r)
      by_cases hb1 : (bitsReduced 1).val = 0
      · simp [hh, heq, hc, hb0, hb1, hv, finishOutcome]
      · cases hres : reserved r <;>
          simp [hh, heq, hc, hb0, hb1, hv, finishOutcome, Except.isOk, Except.toBool]
    · cases localRes r <;> simp [hh, heq, hc, hb0, finishOutcome]
  · simp [hh, heq, finishOutcome]

/-- **`agree_preflight_and_reservation` on every call** (support for `p2pFlagPassOutcome`, PR
10c; not a refinement of `p2pReservationResult`, which Rust never returns on its own). For any
descriptor comparison `equal` and the MAX-reduced bits, `preflight_outcome` (fed
`reduced.unwrap_or_default()`) and `finishOutcome` give the flag-pass tail of
`p2pFlagPassOutcome`: the mismatch, then this rank's preflight error or `peer`, then
`p2pReservationResult` when no rank failed its reservation and otherwise its error or `peer`. -/
theorem agreePreflightAndReservation_spec {k : ℕ} [NeZero k] {Err α : Type}
    (mismatch peer localReserve : Err) (localRes : Fin k → Except Err α)
    (reserved : Fin k → Bool) (r : Fin k) (equal : Bool) (bitsReduced : Fin 2 → Std.U64)
    (hbits : ∀ j, (bitsReduced j).val = univ.sup' univ_nonempty fun s =>
      indicator (![!(localRes s).isOk, !((localRes s).isOk && reserved s)] j)) :
    ∃ o, preflight_outcome equal (if equal then bitsReduced 0 else 0#u64)
        (if equal then bitsReduced 1 else 0#u64) ((localRes r).isOk && reserved r) = ok o ∧
      finishOutcome mismatch peer localReserve o (localRes r) =
        if !equal then .error mismatch
        else if (bitsReduced 0).val ≠ 0 then
          (match localRes r with
            | .error e => .error e
            | .ok _ => .error peer)
        else if (bitsReduced 1).val = 0 then
          p2pReservationResult localReserve localRes reserved r
        else match p2pReservationResult localReserve localRes reserved r with
          | .error e => .error e
          | .ok _ => .error peer := by
  refine ⟨_, preflight_outcome_spec _ _ _ _, ?_⟩
  cases equal
  · simp [finishOutcome]
  by_cases hb0 : (bitsReduced 0).val = 0
  · have hall := (bit_zero_iff _ (bitsReduced 0) (by simpa using hbits 0)).mp hb0
    obtain ⟨v, hv⟩ : ∃ v, localRes r = .ok v := ok_of_isOk (hall r)
    by_cases hb1 : (bitsReduced 1).val = 0
    · have hall1 := (bit_zero_iff _ (bitsReduced 1) (by simpa using hbits 1)).mp hb1
      have hres : reserved r = true := by simpa [hv, Except.isOk, Except.toBool] using hall1 r
      simp [hb0, hb1, hres, hv, finishOutcome, p2pReservationResult]
    · cases hres : reserved r <;>
        simp [hb0, hb1, hres, hv, finishOutcome, p2pReservationResult, Except.isOk,
          Except.toBool]
  · cases localRes r <;> simp [hb0, finishOutcome]

end PencilSpec.Impl.Array.ExecutionPreflightRefinement
