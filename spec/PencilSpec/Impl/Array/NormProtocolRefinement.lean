import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.ArrayOps.Norms
import PencilSpec.Algorithm.Array.Reductions
import PencilSpec.Impl.ArrayControlKernel
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.ArrayControlKernelRefinement
import PencilSpec.Impl.Array.CollectiveDecisionRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.LayoutPreflightRefinement

/-!
# Norm protocols composed under `MpiSemantics`

Refines the deterministic flag-reduction, edge-resolution and preflight-composition protocols of
`Algorithm.Array.ArrayOps.Norms` and `Algorithm.Array.Reductions` (`l2_norm`, `norm_by`,
`finish_scaled_norm`, `collective_flags` in `collectives.rs`):
- `reduceFlags_final`: `collective_flags` (`MPI_Allreduce(MAX, u32, 6)`) followed by `norm_is_nan`
  and `norm_edge`.
- `dataFlags_final`: per-rank `merge_nonfinite_flags` fold from `[0; 6]`, then `collective_flags`,
  `norm_is_nan`, and `norm_edge`.
- `normValuesReduce_final`: `l2_norm`'s staged norm finish (`merge_nonfinite_flags` ->
  `MPI_Allreduce(MAX, u32, 6)` -> `norm_is_nan`; only if not NaN, `norm_edge` on the IEEE
  `dataScale` and `scaledSum`).
- `normStateFinish_final`: `norm_by`'s staged norm finish (`NormState::push` flag fold via
  `merge_nonfinite_flags` -> `MPI_Allreduce(MAX, u32, 6)` -> `norm_is_nan`; only if not NaN,
  `norm_edge` on the IEEE `reduceScale` and `streamedSum`).
- `l2Norm_final` and `normBy_final`: staged composition of `prepareLayout_final` with
  `normValuesReduce_final` and `normStateFinish_final`.
-/

namespace PencilSpec.Impl.Array.NormProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open scoped NNReal
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.ArrayOps.Norms
open PencilSpec.Algorithm.Array.Reductions
open PencilSpec.Impl.ArrayControlKernel
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.ArrayControlKernelRefinement
open PencilSpec.Impl.Array.CollectiveDecisionRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.Layout.Descriptor
open PencilSpec.Impl.Array.LayoutPreflightRefinement

variable {k : ℕ} [NeZero k]

/-- The six `u32` words an `MPI_UINT32_T` flag reduction carries. -/
def wireFlags (f : Flags) : List ℤ := f.val.map fun x => (x.val : ℤ)

private lemma wireFlags_length (f : Flags) : (wireFlags f).length = 6 := by
  simp [wireFlags, f.property]

private lemma wireFlags_getD (f : Flags) (i : ℕ) : (wireFlags f).getD i 0 = ((f.val[i]!).val : ℤ) := by
  unfold wireFlags
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
  cases f.val[i]? <;> rfl

private lemma wordFlags_eq_toFlags (f : Flags) : wordFlags f = toFlags f := rfl

private lemma fold_merge_nonfinite_flags (xs : List Flags) :
    ∃ acc : Flags, xs.foldlM merge_nonfinite_flags zeroFlags = ok acc ∧
      ∀ i : Fin 6, wordFlags acc i = xs.any (fun f => wordFlags f i) := by
  suffices h : ∀ (init : Flags), ∃ acc : Flags, xs.foldlM merge_nonfinite_flags init = ok acc ∧
      ∀ i : Fin 6, wordFlags acc i = (wordFlags init i || xs.any (fun f => wordFlags f i)) by
    obtain ⟨acc, hok, hval⟩ := h zeroFlags
    refine ⟨acc, hok, fun i => ?_⟩
    rw [hval i]
    have hz : wordFlags zeroFlags i = false := by
      simp only [wordFlags, zeroFlags, Std.Array.repeat_val]
      rw [List.getElem!_eq_getElem?_getD, List.getElem?_replicate]
      simp [i.isLt]
    rw [hz, Bool.false_or]
  induction xs with
  | nil =>
    intro init
    exact ⟨init, rfl, fun i => by simp⟩
  | cons x xs ih =>
    intro init
    obtain ⟨-, -, -, -, -, m, hm, hto, -⟩ := merge_nonfinite_flags_monoid init x x
    obtain ⟨acc, hacc, hval⟩ := ih m
    refine ⟨acc, ?_, fun i => ?_⟩
    · rw [List.foldlM_cons, hm, bind_tc_ok]; exact hacc
    · rw [hval i, wordFlags_eq_toFlags, hto]
      simp [wordFlags_eq_toFlags, Bool.or_assoc]

private lemma allreduceMax_wordFlags (sem : MpiSemantics k) (localFlags : Fin k → Flags)
    (r : Fin k) (reduced : Flags)
    (hred : wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r) :
    wordFlags reduced = reduceFlags univ (fun s => wordFlags (localFlags s)) := by
  rw [sem.allreduceMax_lanes 6 _ (fun s => wireFlags_length (localFlags s))] at hred
  funext i
  have hi : i.val < 6 := i.isLt
  have hget := congrArg (fun l => l.getD i.val 0) hred
  simp only [wireFlags_getD] at hget
  rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hi, Option.getD_some,
    Fin.val_mk] at hget
  have hlane : (reduced.val[i.val]!).val =
      univ.sup' univ_nonempty (fun s => ((localFlags s).val[i.val]!).val) := by
    have hsup := sup'_cast (fun s => ((localFlags s).val[i.val]!).val)
    rw [hsup] at hget
    exact Nat.cast_inj.mp hget
  simp only [wordFlags, reduceFlags, mem_univ, true_and]
  apply decide_eq_decide.mpr
  rw [hlane]
  constructor
  · intro hne
    by_contra hnone
    push Not at hnone
    have hzero : univ.sup' univ_nonempty (fun s => ((localFlags s).val[i.val]!).val) = 0 := by
      apply Nat.le_zero.mp
      exact Finset.sup'_le univ_nonempty _ fun s _ => Nat.le_zero.mpr (by
        have := hnone s; simpa using this)
    exact hne hzero
  · rintro ⟨s, hs⟩
    have hpos : 0 < ((localFlags s).val[i.val]!).val := Nat.pos_of_ne_zero (by simpa using hs)
    have hle : ((localFlags s).val[i.val]!).val ≤
        univ.sup' univ_nonempty (fun t => ((localFlags t).val[i.val]!).val) :=
      Finset.le_sup' (fun t => ((localFlags t).val[i.val]!).val) (mem_univ s)
    omega

/-- **`ArrayOps.Norms.reduceFlags`** (`finish_scaled_norm` -> `collective_flags`):
`MPI_Allreduce(MAX, u32, 6)` over each rank's 6 flag words yields `reduceFlags`; `norm_is_nan`
decides `nanFlag` on it, and when false, `norm_edge` decides `normEdge` on it. -/
theorem reduceFlags_final (sem : MpiSemantics k) (localFlags : Fin k → Flags) (r : Fin k) :
    let flags := reduceFlags univ (fun s => wordFlags (localFlags s))
    ∀ reduced : Flags,
      wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
      wordFlags reduced = flags ∧
      norm_is_nan reduced = ok (nanFlag flags) ∧
      (nanFlag flags = false → ∀ (scale : NormMag) (scaleInf scaleZero : Bool) (count : Std.Usize),
        scaleInf = decide (scale = .posInf) → scaleZero = decide (scale = .finite 0) →
        ∃ o, norm_edge reduced scaleInf scaleZero count = ok o ∧
          edgeOf o = normEdge flags scale count.val) := by
  intro flags reduced hred
  have hwf : wordFlags reduced = flags := allreduceMax_wordFlags sem localFlags r reduced hred
  obtain ⟨hnan, -, -⟩ := finish_final reduced 0#usize
  refine ⟨hwf, hwf ▸ hnan, fun hno scale scaleInf scaleZero count hinf hzero => ?_⟩
  obtain ⟨o, ho, hedge⟩ := normEdge_final reduced scaleInf scaleZero count scale hinf hzero
  exact ⟨o, ho, hwf ▸ hedge⟩

private lemma any_of_forall₂ {xs : List Flags} {ys : List NormScalar}
    (h : List.Forall₂ (fun f v => wordFlags f = v.flags) xs ys) (i : Fin 6) :
    xs.any (fun f => wordFlags f i) = ys.any (fun v => v.flags i) := by
  induction h with
  | nil => rfl
  | cons h1 _ ih => simp [h1, ih]

/-- **`ArrayOps.Norms.dataFlags`** (`l2_norm` -> `merge_nonfinite_flags`, `collective_flags`):
each rank folds its elements' flag words with `merge_nonfinite_flags` from `[0; 6]`,
`MPI_Allreduce(MAX, u32, 6)` reduces across ranks to `dataFlags`, and `norm_is_nan` / `norm_edge`
read the reduced flags. -/
theorem dataFlags_final (sem : MpiSemantics k) (shards : Fin k → List NormScalar)
    (rawFlags : Fin k → List Flags)
    (hmatch : ∀ s, List.Forall₂ (fun f v => wordFlags f = v.flags) (rawFlags s) (shards s))
    (r : Fin k) :
    ∃ localFlags : Fin k → Flags,
      (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
      ∀ reduced : Flags,
        wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        wordFlags reduced = dataFlags univ shards ∧
        norm_is_nan reduced = ok (nanFlag (dataFlags univ shards)) ∧
        (nanFlag (dataFlags univ shards) = false →
          ∀ (scale : NormMag) (scaleInf scaleZero : Bool) (count : Std.Usize),
            scaleInf = decide (scale = .posInf) → scaleZero = decide (scale = .finite 0) →
            ∃ o, norm_edge reduced scaleInf scaleZero count = ok o ∧
              edgeOf o = normEdge (dataFlags univ shards) scale count.val) := by
  choose localFlags hfold hlocal using fun s => fold_merge_nonfinite_flags (rawFlags s)
  have hflags : (fun s => wordFlags (localFlags s)) = fun s i => (shards s).any fun v => v.flags i := by
    funext s i
    rw [hlocal s i]
    exact any_of_forall₂ (hmatch s) i
  refine ⟨localFlags, hfold, fun reduced hred => ?_⟩
  have hrf := reduceFlags_final sem localFlags r reduced hred
  simpa [dataFlags, hflags] using hrf

/-- **`ArrayOps.Norms.normValuesReduce`** (`l2_norm` -> `finish_scaled_norm`):
staged composition of the per-rank `merge_nonfinite_flags` fold, `collective_flags`
(`MPI_Allreduce(MAX, u32, 6)`), `norm_is_nan` (returning `⟨.nan, 1, none⟩` before any scale or
sum reduction), and on non-NaN `norm_edge` on the IEEE `dataScale` and `scaledSum`. -/
theorem normValuesReduce_final (sem : MpiSemantics k) (shards : Fin k → List NormScalar)
    (rawFlags : Fin k → List Flags)
    (hmatch : ∀ s, List.Forall₂ (fun f v => wordFlags f = v.flags) (rawFlags s) (shards s))
    (count : Std.Usize) (r : Fin k) :
    ∃ localFlags : Fin k → Flags,
      (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
      ∀ reduced : Flags,
        wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        ∃ isNan, norm_is_nan reduced = ok isNan ∧
          match isNan with
          | true => normValuesReduce univ shards count.val = ⟨.nan, 1, none⟩
          | false =>
            ∀ (scaleInf scaleZero : Bool),
              scaleInf = decide (dataScale univ shards = .posInf) →
              scaleZero = decide (dataScale univ shards = .finite 0) →
              ∃ o, norm_edge reduced scaleInf scaleZero count = ok o ∧
                finishOf o ((dataScale univ shards).value *
                  NNReal.sqrt (scaledSum univ shards (dataScale univ shards).value)) =
                  normValuesReduce univ shards count.val := by
  obtain ⟨localFlags, hfold, hdf⟩ := dataFlags_final sem shards rawFlags hmatch r
  refine ⟨localFlags, hfold, fun reduced hred => ?_⟩
  obtain ⟨hwf, hnan, -⟩ := hdf reduced hred
  obtain ⟨-, hfinNan, hfinNo⟩ := finish_final reduced count
  rw [hwf] at hfinNan hfinNo
  refine ⟨nanFlag (dataFlags univ shards), hnan, ?_⟩
  cases hn : nanFlag (dataFlags univ shards) with
  | true => exact hfinNan hn (dataScale univ shards) (scaledSum univ shards)
  | false =>
    intro scaleInf scaleZero hinf hzero
    obtain ⟨o, ho, hfin⟩ := hfinNo hn (dataScale univ shards) scaleInf scaleZero hinf hzero
    exact ⟨o, ho, hfin (scaledSum univ shards)⟩

/-- **`ArrayOps.Norms.normStateFinish`** (`norm_by` -> `NormState::push`, `NormState::finish` ->
`finish_scaled_norm`): staged composition of each rank's `NormState` flag fold via
`merge_nonfinite_flags`, `collective_flags` (`MPI_Allreduce(MAX, u32, 6)`), `norm_is_nan`
(returning `⟨.nan, 1, none⟩` before any scale or sum reduction), and on non-NaN `norm_edge` on
the IEEE `reduceScale` of `(stream (shards s)).scale` and `streamedSum`. -/
theorem normStateFinish_final (sem : MpiSemantics k) (shards : Fin k → List NormScalar)
    (rawFlags : Fin k → List Flags)
    (hmatch : ∀ s, List.Forall₂ (fun f v => wordFlags f = v.flags) (rawFlags s) (shards s))
    (count : Std.Usize) (r : Fin k) :
    ∃ localFlags : Fin k → Flags,
      (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags = ok (localFlags s)) ∧
      ∀ reduced : Flags,
        wireFlags reduced = sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
        ∃ isNan, norm_is_nan reduced = ok isNan ∧
          match isNan with
          | true => normStateFinish univ shards count.val = ⟨.nan, 1, none⟩
          | false =>
            let scale := reduceScale univ fun s => (stream (shards s)).scale
            ∀ (scaleInf scaleZero : Bool),
              scaleInf = decide (scale = .posInf) →
              scaleZero = decide (scale = .finite 0) →
              ∃ o, norm_edge reduced scaleInf scaleZero count = ok o ∧
                finishOf o (scale.value * NNReal.sqrt (streamedSum univ shards scale.value)) =
                  normStateFinish univ shards count.val := by
  obtain ⟨localFlags, hfold, hdf⟩ := dataFlags_final sem shards rawFlags hmatch r
  refine ⟨localFlags, hfold, fun reduced hred => ?_⟩
  obtain ⟨hwf, hnan, -⟩ := hdf reduced hred
  obtain ⟨-, hfinNan, hfinNo⟩ := finish_final reduced count
  rw [hwf] at hfinNan hfinNo
  have hscale : (reduceScale univ fun s => (stream (shards s)).scale) = dataScale univ shards := by
    simp only [dataScale, (stream_summary _).1]
  refine ⟨nanFlag (dataFlags univ shards), hnan, ?_⟩
  cases hn : nanFlag (dataFlags univ shards) with
  | true =>
    rw [stream_reductions]
    exact hfinNan hn (dataScale univ shards) (streamedSum univ shards)
  | false =>
    intro scaleInf scaleZero hinf hzero
    rw [hscale] at hinf hzero ⊢
    obtain ⟨o, ho, hfin⟩ := hfinNo hn (dataScale univ shards) scaleInf scaleZero hinf hzero
    rw [stream_reductions]
    exact ⟨o, ho, hfin (streamedSum univ shards)⟩

/-- **`Reductions.l2Norm`** (`l2_norm`): staged composition of `prepareLayout_final` and
`normValuesReduce_final` under `MpiSemantics`. Any preflight failure exits before any element pass
or norm collective; on preflight success with `cnt`, `l2Norm` produces the `normValuesReduce`
edge and value. -/
theorem l2Norm_final (shards : List (List NormScalar)) [NeZero shards.length]
    (sem : MpiSemantics shards.length)
    (calls : Fin shards.length → Call) (m : Machine shards.length)
    (hmax : m.usizeMax = Usize.max)
    (lenArgs : Fin shards.length → LenArgs) (hlenArgs : ∀ s, (lenArgs s).Describes (calls s))
    (fillArgs : Fin shards.length → FillArgs) (hfillArgs : ∀ s, (fillArgs s).Describes (calls s))
    (operation : Fin shards.length → Std.U64) (n dim : Fin shards.length → Std.Usize)
    (hop : ∀ s, (operation s).val = (calls s).operation)
    (hn : ∀ s, (n s).val = (calls s).shape.length)
    (hdim : ∀ s, (dim s).val = (calls s).decomp.length)
    (paired : Fin shards.length → Slice Std.U64) (hpaired : ∀ s, (paired s).length = 10)
    (extraCount globalLen : Fin shards.length → Std.Usize)
    (hextra : ∀ s, (extraCount s).val = (calls s).extra.prod)
    (hglobal : ∀ s, (globalLen s).val = (calls s).shape.prod)
    (rawFlags : Fin shards.length → List Flags)
    (hmatch : ∀ s, List.Forall₂ (fun f v => wordFlags f = v.flags) (rawFlags s) (shards.get s))
    (r : Fin shards.length) :
    ∃ (expected : Fin shards.length → Option Std.Usize)
      (hdr : Fin shards.length → Std.Array Std.U64 5#usize)
      (sent : Fin shards.length → Slice Std.U64),
      (∀ s,
        layout_descriptor_len (lenArgs s).shape (lenArgs s).decomposition
          (lenArgs s).permutation (lenArgs s).extra (lenArgs s).grid (lenArgs s).names =
            ok (expected s) ∧
        descriptor_header (operation s) (n s) (dim s) (expected s) = ok (hdr s) ∧
        expand_for_max (Array.to_slice (hdr s)) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ reducedHdr : Slice Std.U64,
        wire reducedHdr = sem.allreduceMax (fun s => wire (sent s)) r →
        ∃ hdrOk, paired_max_agrees reducedHdr 5#usize = ok (.Ok hdrOk) ∧
          match hdrOk with
          | false => l2Norm shards calls m r = .error .descriptorMismatch
          | true =>
            ∀ (descBuf : Fin shards.length → Slice Std.U32),
              (∀ s len, expected s = some len → m.allocates s = true →
                (descBuf s).length = len.val) →
              ∃ (built : Fin shards.length → Option (Slice Std.U32))
                (ready : Fin shards.length → Bool)
                (wordReady : Fin shards.length → Std.I32),
                (∀ s, match expected s, m.allocates s with
                  | some _, true => ∃ words rd,
                      fill_layout_descriptor (fillArgs s).shape (fillArgs s).decomposition
                        (fillArgs s).permutation (fillArgs s).extra (fillArgs s).grid
                        (fillArgs s).operation (fillArgs s).root (fillArgs s).layouts
                        (fillArgs s).element (fillArgs s).result (fillArgs s).callback
                        (descBuf s) = ok (.Ok (), words) ∧
                      built s = some words ∧
                      descriptor_ready (Slice.len words) (expected s) = ok rd ∧
                      ready s = rd
                  | _, _ => built s = none ∧ ready s = false) ∧
                (∀ s, gate_word (ready s) = ok (wordReady s)) ∧
                ∀ reducedReady : Std.I32,
                  [reducedReady.val] = sem.allreduceMin (fun s => [(wordReady s).val]) r →
                  ∃ goReady, gate_outcome (ready r) reducedReady = ok goReady ∧
                    match goReady with
                    | .LocalFailed | .PeerFailed =>
                      l2Norm shards calls m r = .error .preparationFailed
                    | .Proceed =>
                      ∃ (send : Fin shards.length → Slice Std.U32),
                        (∀ s, built s = some (send s) ∧
                          (send s).length = (calls r).payload.length) ∧
                        ∀ (minimum maximum : Slice Std.U32),
                          wireU32 minimum = sem.allreduceMin (fun s => wireU32 (send s)) r →
                          wireU32 maximum = sem.allreduceMax (fun s => wireU32 (send s)) r →
                          ∃ eq, slices_equal_u32 minimum maximum = ok eq ∧
                            match eq with
                            | false => l2Norm shards calls m r = .error .descriptorMismatch
                            | true =>
                              ∃ (gc : Fin shards.length → Option Std.Usize)
                                (wordCnt : Fin shards.length → Std.I32),
                                (∀ s, global_count (extraCount s) (globalLen s) = ok (gc s) ∧
                                  gate_word (gc s).isSome = ok (wordCnt s)) ∧
                                ∀ reducedCnt : Std.I32,
                                  [reducedCnt.val] =
                                    sem.allreduceMin (fun s => [(wordCnt s).val]) r →
                                  ∃ goCnt, gate_outcome (gc r).isSome reducedCnt = ok goCnt ∧
                                    match goCnt with
                                    | .LocalFailed =>
                                      l2Norm shards calls m r = .error .countOverflow
                                    | .PeerFailed =>
                                      l2Norm shards calls m r = .error .preconditionFailed
                                    | .Proceed => ∃ cnt, gc r = some cnt ∧
                                      ∃ localFlags : Fin shards.length → Flags,
                                        (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags =
                                          ok (localFlags s)) ∧
                                        ∀ reducedFlags : Flags,
                                          wireFlags reducedFlags =
                                            sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
                                          ∃ isNan, norm_is_nan reducedFlags = ok isNan ∧
                                            match isNan with
                                            | true => l2Norm shards calls m r = .ok (.nan, none)
                                            | false =>
                                              ∀ (scaleInf scaleZero : Bool),
                                                scaleInf = decide
                                                  (dataScale univ shards.get = .posInf) →
                                                scaleZero = decide
                                                  (dataScale univ shards.get = .finite 0) →
                                                ∃ o, norm_edge reducedFlags scaleInf scaleZero cnt =
                                                    ok o ∧
                                                  let ans := finishOf o
                                                    ((dataScale univ shards.get).value *
                                                      NNReal.sqrt (scaledSum univ shards.get
                                                        (dataScale univ shards.get).value))
                                                  l2Norm shards calls m r =
                                                    .ok (ans.edge, ans.value.map (↑)) := by
  obtain ⟨expected, hdr, sent, hpre, hhdr⟩ :=
    prepareLayout_final sem calls m hmax lenArgs hlenArgs fillArgs hfillArgs operation n dim hop hn
      hdim paired hpaired extraCount globalLen hextra hglobal r
  refine ⟨expected, hdr, sent, hpre, fun reducedHdr hredHdr => ?_⟩
  obtain ⟨hdrOk, hpm, hbranch⟩ := hhdr reducedHdr hredHdr
  refine ⟨hdrOk, hpm, ?_⟩
  cases hdrOk with
  | false => simp [l2Norm, Except.map, hbranch]
  | true =>
    intro descBuf hdescBuf
    obtain ⟨built, ready, wordReady, hbSpec, hwr, hrg⟩ := hbranch descBuf hdescBuf
    refine ⟨built, ready, wordReady, hbSpec, hwr, fun reducedReady hredReady => ?_⟩
    obtain ⟨goReady, hgoReady, hcdBranch⟩ := hrg reducedReady hredReady
    refine ⟨goReady, hgoReady, ?_⟩
    cases goReady with
    | LocalFailed => simp [l2Norm, Except.map, hcdBranch]
    | PeerFailed => simp [l2Norm, Except.map, hcdBranch]
    | Proceed =>
      obtain ⟨send, hsend, hdesc⟩ := hcdBranch
      refine ⟨send, hsend, fun minimum maximum hminRed hmaxRed => ?_⟩
      obtain ⟨eq, heq, hcntBranch⟩ := hdesc minimum maximum hminRed hmaxRed
      refine ⟨eq, heq, ?_⟩
      cases eq with
      | false => simp [l2Norm, Except.map, hcntBranch]
      | true =>
        obtain ⟨gc, wordCnt, hgc, hcg⟩ := hcntBranch
        refine ⟨gc, wordCnt, hgc, fun reducedCnt hredCnt => ?_⟩
        obtain ⟨goCnt, hgoCnt, hres⟩ := hcg reducedCnt hredCnt
        refine ⟨goCnt, hgoCnt, ?_⟩
        cases goCnt with
        | LocalFailed => simp [l2Norm, Except.map, hres]
        | PeerFailed => simp [l2Norm, Except.map, hres]
        | Proceed =>
          obtain ⟨cnt, hcnt, hplOk⟩ := hres
          obtain ⟨localFlags, hfold, hnv⟩ :=
            normValuesReduce_final sem shards.get rawFlags hmatch cnt r
          refine ⟨cnt, hcnt, localFlags, hfold, fun reducedFlags hredFlags => ?_⟩
          obtain ⟨isNan, hnan, hnvBranch⟩ := hnv reducedFlags hredFlags
          refine ⟨isNan, hnan, ?_⟩
          cases isNan with
          | true =>
            unfold l2Norm
            rw [hplOk]; simp only [Except.map, hnvBranch]; rfl
          | false =>
            intro scaleInf scaleZero hinf hzero
            obtain ⟨o, ho, hfin⟩ := hnvBranch scaleInf scaleZero hinf hzero
            refine ⟨o, ho, ?_⟩
            unfold l2Norm
            rw [hplOk]; simp only [Except.map, hfin]

/-- **`Reductions.normBy`** (`norm_by`): staged composition of `prepareLayout_final` and
`normStateFinish_final` under `MpiSemantics`. Any preflight failure exits before invoking the
mapping callback, `NormState::push`, or any norm collective; on preflight success with `cnt`,
`normBy` produces the `normStateFinish` edge and value. -/
theorem normBy_final (shards : List (List NormScalar)) [NeZero shards.length]
    (sem : MpiSemantics shards.length)
    (calls : Fin shards.length → Call) (m : Machine shards.length)
    (hmax : m.usizeMax = Usize.max)
    (lenArgs : Fin shards.length → LenArgs) (hlenArgs : ∀ s, (lenArgs s).Describes (calls s))
    (fillArgs : Fin shards.length → FillArgs) (hfillArgs : ∀ s, (fillArgs s).Describes (calls s))
    (operation : Fin shards.length → Std.U64) (n dim : Fin shards.length → Std.Usize)
    (hop : ∀ s, (operation s).val = (calls s).operation)
    (hn : ∀ s, (n s).val = (calls s).shape.length)
    (hdim : ∀ s, (dim s).val = (calls s).decomp.length)
    (paired : Fin shards.length → Slice Std.U64) (hpaired : ∀ s, (paired s).length = 10)
    (extraCount globalLen : Fin shards.length → Std.Usize)
    (hextra : ∀ s, (extraCount s).val = (calls s).extra.prod)
    (hglobal : ∀ s, (globalLen s).val = (calls s).shape.prod)
    (rawFlags : Fin shards.length → List Flags)
    (hmatch : ∀ s, List.Forall₂ (fun f v => wordFlags f = v.flags) (rawFlags s) (shards.get s))
    (r : Fin shards.length) :
    ∃ (expected : Fin shards.length → Option Std.Usize)
      (hdr : Fin shards.length → Std.Array Std.U64 5#usize)
      (sent : Fin shards.length → Slice Std.U64),
      (∀ s,
        layout_descriptor_len (lenArgs s).shape (lenArgs s).decomposition
          (lenArgs s).permutation (lenArgs s).extra (lenArgs s).grid (lenArgs s).names =
            ok (expected s) ∧
        descriptor_header (operation s) (n s) (dim s) (expected s) = ok (hdr s) ∧
        expand_for_max (Array.to_slice (hdr s)) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ reducedHdr : Slice Std.U64,
        wire reducedHdr = sem.allreduceMax (fun s => wire (sent s)) r →
        ∃ hdrOk, paired_max_agrees reducedHdr 5#usize = ok (.Ok hdrOk) ∧
          match hdrOk with
          | false => normBy shards calls m r = .error .descriptorMismatch
          | true =>
            ∀ (descBuf : Fin shards.length → Slice Std.U32),
              (∀ s len, expected s = some len → m.allocates s = true →
                (descBuf s).length = len.val) →
              ∃ (built : Fin shards.length → Option (Slice Std.U32))
                (ready : Fin shards.length → Bool)
                (wordReady : Fin shards.length → Std.I32),
                (∀ s, match expected s, m.allocates s with
                  | some _, true => ∃ words rd,
                      fill_layout_descriptor (fillArgs s).shape (fillArgs s).decomposition
                        (fillArgs s).permutation (fillArgs s).extra (fillArgs s).grid
                        (fillArgs s).operation (fillArgs s).root (fillArgs s).layouts
                        (fillArgs s).element (fillArgs s).result (fillArgs s).callback
                        (descBuf s) = ok (.Ok (), words) ∧
                      built s = some words ∧
                      descriptor_ready (Slice.len words) (expected s) = ok rd ∧
                      ready s = rd
                  | _, _ => built s = none ∧ ready s = false) ∧
                (∀ s, gate_word (ready s) = ok (wordReady s)) ∧
                ∀ reducedReady : Std.I32,
                  [reducedReady.val] = sem.allreduceMin (fun s => [(wordReady s).val]) r →
                  ∃ goReady, gate_outcome (ready r) reducedReady = ok goReady ∧
                    match goReady with
                    | .LocalFailed | .PeerFailed =>
                      normBy shards calls m r = .error .preparationFailed
                    | .Proceed =>
                      ∃ (send : Fin shards.length → Slice Std.U32),
                        (∀ s, built s = some (send s) ∧
                          (send s).length = (calls r).payload.length) ∧
                        ∀ (minimum maximum : Slice Std.U32),
                          wireU32 minimum = sem.allreduceMin (fun s => wireU32 (send s)) r →
                          wireU32 maximum = sem.allreduceMax (fun s => wireU32 (send s)) r →
                          ∃ eq, slices_equal_u32 minimum maximum = ok eq ∧
                            match eq with
                            | false => normBy shards calls m r = .error .descriptorMismatch
                            | true =>
                              ∃ (gc : Fin shards.length → Option Std.Usize)
                                (wordCnt : Fin shards.length → Std.I32),
                                (∀ s, global_count (extraCount s) (globalLen s) = ok (gc s) ∧
                                  gate_word (gc s).isSome = ok (wordCnt s)) ∧
                                ∀ reducedCnt : Std.I32,
                                  [reducedCnt.val] =
                                    sem.allreduceMin (fun s => [(wordCnt s).val]) r →
                                  ∃ goCnt, gate_outcome (gc r).isSome reducedCnt = ok goCnt ∧
                                    match goCnt with
                                    | .LocalFailed =>
                                      normBy shards calls m r = .error .countOverflow
                                    | .PeerFailed =>
                                      normBy shards calls m r = .error .preconditionFailed
                                    | .Proceed => ∃ cnt, gc r = some cnt ∧
                                      ∃ localFlags : Fin shards.length → Flags,
                                        (∀ s, (rawFlags s).foldlM merge_nonfinite_flags zeroFlags =
                                          ok (localFlags s)) ∧
                                        ∀ reducedFlags : Flags,
                                          wireFlags reducedFlags =
                                            sem.allreduceMax (fun s => wireFlags (localFlags s)) r →
                                          ∃ isNan, norm_is_nan reducedFlags = ok isNan ∧
                                            match isNan with
                                            | true => normBy shards calls m r = .ok (.nan, none)
                                            | false =>
                                              let scale := reduceScale univ fun s =>
                                                (stream (shards.get s)).scale
                                              ∀ (scaleInf scaleZero : Bool),
                                                scaleInf = decide (scale = .posInf) →
                                                scaleZero = decide (scale = .finite 0) →
                                                ∃ o, norm_edge reducedFlags scaleInf scaleZero cnt =
                                                    ok o ∧
                                                  let ans := finishOf o
                                                    (scale.value * NNReal.sqrt
                                                      (streamedSum univ shards.get scale.value))
                                                  normBy shards calls m r =
                                                    .ok (ans.edge, ans.value.map (↑)) := by
  obtain ⟨expected, hdr, sent, hpre, hhdr⟩ :=
    prepareLayout_final sem calls m hmax lenArgs hlenArgs fillArgs hfillArgs operation n dim hop hn
      hdim paired hpaired extraCount globalLen hextra hglobal r
  refine ⟨expected, hdr, sent, hpre, fun reducedHdr hredHdr => ?_⟩
  obtain ⟨hdrOk, hpm, hbranch⟩ := hhdr reducedHdr hredHdr
  refine ⟨hdrOk, hpm, ?_⟩
  cases hdrOk with
  | false => simp [normBy, Except.map, hbranch]
  | true =>
    intro descBuf hdescBuf
    obtain ⟨built, ready, wordReady, hbSpec, hwr, hrg⟩ := hbranch descBuf hdescBuf
    refine ⟨built, ready, wordReady, hbSpec, hwr, fun reducedReady hredReady => ?_⟩
    obtain ⟨goReady, hgoReady, hcdBranch⟩ := hrg reducedReady hredReady
    refine ⟨goReady, hgoReady, ?_⟩
    cases goReady with
    | LocalFailed => simp [normBy, Except.map, hcdBranch]
    | PeerFailed => simp [normBy, Except.map, hcdBranch]
    | Proceed =>
      obtain ⟨send, hsend, hdesc⟩ := hcdBranch
      refine ⟨send, hsend, fun minimum maximum hminRed hmaxRed => ?_⟩
      obtain ⟨eq, heq, hcntBranch⟩ := hdesc minimum maximum hminRed hmaxRed
      refine ⟨eq, heq, ?_⟩
      cases eq with
      | false => simp [normBy, Except.map, hcntBranch]
      | true =>
        obtain ⟨gc, wordCnt, hgc, hcg⟩ := hcntBranch
        refine ⟨gc, wordCnt, hgc, fun reducedCnt hredCnt => ?_⟩
        obtain ⟨goCnt, hgoCnt, hres⟩ := hcg reducedCnt hredCnt
        refine ⟨goCnt, hgoCnt, ?_⟩
        cases goCnt with
        | LocalFailed => simp [normBy, Except.map, hres]
        | PeerFailed => simp [normBy, Except.map, hres]
        | Proceed =>
          obtain ⟨cnt, hcnt, hplOk⟩ := hres
          obtain ⟨localFlags, hfold, hns⟩ :=
            normStateFinish_final sem shards.get rawFlags hmatch cnt r
          refine ⟨cnt, hcnt, localFlags, hfold, fun reducedFlags hredFlags => ?_⟩
          obtain ⟨isNan, hnan, hnsBranch⟩ := hns reducedFlags hredFlags
          refine ⟨isNan, hnan, ?_⟩
          cases isNan with
          | true =>
            unfold normBy
            rw [hplOk]; simp only [Except.map, hnsBranch]; rfl
          | false =>
            intro scaleInf scaleZero hinf hzero
            obtain ⟨o, ho, hfin⟩ := hnsBranch scaleInf scaleZero hinf hzero
            refine ⟨o, ho, ?_⟩
            unfold normBy
            rw [hplOk]; simp only [Except.map, hfin]

end PencilSpec.Impl.Array.NormProtocolRefinement
