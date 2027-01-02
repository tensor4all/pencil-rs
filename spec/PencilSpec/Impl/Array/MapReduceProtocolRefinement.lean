import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.MapReduce
import PencilSpec.Impl.PreflightKernel
import PencilSpec.Impl.LayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Array.PreflightKernelRefinement
import PencilSpec.Impl.Array.HeaderGateRefinement
import PencilSpec.Impl.Array.Layout.MapReduce
import PencilSpec.Impl.Array.Layout.Descriptor
import PencilSpec.Impl.Array.LayoutPreflightRefinement

/-!
# Map-reduce preparation and fold protocols composed under `MpiSemantics`

Refines the four collective protocol definitions of `Algorithm.Array.MapReduce`
(`reserve_agreed_vec`, `prepare_map_reduce_fixed`, `prepare_map_reduce_many`, `map_reduce_many`
and `fold_rank_partials` in `collectives.rs`):
- `reservePartials_final`: `reserve_agreed_vec` (`collective_valid` -> `gate_word` ->
  `MPI_Allreduce(MIN, i32, 1)` -> `gate_outcome`).
- `prepareFixed_final`: `prepare_map_reduce_fixed` + `prepare_broadcast_plan` + `reserve_agreed_vec`
  (for both `common = false` (`map_reduce2`) and `common = true` (`map_reduce3`)).
- `prepareMany_final`: `prepare_map_reduce_many` + `reserve_partials_and_refs`, including the
  four-word `u64` MAX event (`many_length_words` -> `expand_for_max` -> `MPI_Allreduce(MAX, u64, 4)`
  -> `split_min_max` -> `many_length_outcome`).
- `mapReduce_final`: staged composition of preparation, `for_each_many` (`LayoutKernel.block_bases`),
  and `fold_rank_partials` (`MPI_Allgather` via `MpiSemantics.allgather`).
-/

namespace PencilSpec.Impl.Array.MapReduceProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.LayoutPreflight
open PencilSpec.Algorithm.Array.MapReduce
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.LayoutKernel
open PencilSpec.Impl.RefinementCommon
open PencilSpec.Impl.Array.PreflightKernelRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement
open PencilSpec.Impl.Array.Layout.Arithmetic
open PencilSpec.Impl.Array.Layout.Descriptor
open PencilSpec.Impl.Array.Layout.MapReduce
open PencilSpec.Impl.Array.LayoutPreflightRefinement

variable {k : ℕ} [NeZero k] {α β : Type}

private lemma usize_lt_u64 (x : Std.Usize) : x.val < 2 ^ 64 := by
  have h1 := x.hBounds
  rcases System.Platform.numBits_eq with h | h <;> simp [h] at h1 <;> omega

private lemma usize_cast_u64_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (usize_lt_u64 x)

/-! ## `many_length_words` and `many_length_outcome` -/

/-- `many_length_words` writes `[1, len]` for `some len` and `[0, 0]` for `none`. -/
theorem many_length_words_spec (expected : Option Std.Usize) :
    ∃ a : Std.Array Std.U64 2#usize, many_length_words expected = ok a ∧
      (a.val[0]!).val = indicator expected.isSome ∧
      (a.val[1]!).val = (expected.map (·.val)).getD 0 := by
  cases expected with
  | none =>
    refine ⟨Std.Array.repeat 2#usize 0#u64, rfl, ?_, ?_⟩
    · simp [indicator, Std.Array.repeat_val]
    · simp [Std.Array.repeat_val]
  | some len =>
    refine ⟨Std.Array.make 2#usize [1#u64, UScalar.cast .U64 len] (by simp),
      by simp [many_length_words, lift], ?_, ?_⟩
    · simp [indicator]
    · exact usize_cast_u64_val len

/-- `many_length_outcome` checks `min[0] == 0` (split by `local_ok`), then `min[1] != max[1]`,
else `Proceed`. -/
theorem many_length_outcome_spec (localOk : Bool) (min max : Std.Array Std.U64 2#usize) :
    many_length_outcome localOk min max =
      ok (if (min.val[0]!).val = 0 then
            if localOk then .PeerFailed else .LocalFailed
          else if (min.val[1]!).val ≠ (max.val[1]!).val then .LengthMismatch
          else .Proceed) := by
  have idx (a : Std.Array Std.U64 2#usize) (i : Std.Usize) (hi : i.val < 2) :
      a.index_usize i = ok (a.val[i.val]!) := by
    have h := Array.index_usize_spec a i (by simp [Std.Array.length, a.property, hi])
    rw [← getElem_eq_getElem! _ _ (by rw [a.property]; exact hi)]
    exact eq_ok_of_spec h
  unfold many_length_outcome
  rw [idx min 0#usize (by simp), bind_ok]
  change (if min.val[0]! = 0#u64 then _ else _) = _
  by_cases h0 : (min.val[0]!).val = 0
  · have hm0 : min.val[0]! = 0#u64 := UScalar.eq_of_val_eq h0
    rw [ite_eq_left hm0, ite_eq_left h0]
    cases localOk <;> rfl
  · have hm0 : min.val[0]! ≠ 0#u64 := fun h => h0 (congrArg UScalar.val h)
    rw [ite_eq_right hm0, ite_eq_right h0]
    rw [idx min 1#usize (by simp), bind_ok, idx max 1#usize (by simp), bind_ok]
    change (if (min.val[1]! != max.val[1]!) = true then _ else _) = _
    by_cases h1 : (min.val[1]!).val = (max.val[1]!).val
    · have hbne : (min.val[1]! != max.val[1]!) = false := by
        rw [bne_eq_false_iff_eq]; exact UScalar.eq_of_val_eq h1
      rw [hbne, ite_eq_right (by decide), ite_eq_right (not_not.mpr h1)]
    · have hbne : (min.val[1]! != max.val[1]!) = true := by
        rw [bne_iff_ne]; intro h; exact h1 (congrArg UScalar.val h)
      rw [hbne, ite_eq_left rfl, ite_eq_left h1]

/-! ## `MapReduce.reservePartials` -/

/-- **`MapReduce.reservePartials`** (`reserve_agreed_vec` / `reserve_partials_and_refs`):
each rank attempts its reservation (`m.partials s`), sends `gate_word (m.partials s).isNone` into
`MPI_Allreduce(MIN, i32, 1)`, and matches `gate_outcome`: `Proceed` returns `.ok ()`,
`LocalFailed` preserves the rank's own fault `e`, and `PeerFailed` returns
`CollectivePreconditionFailed`. -/
theorem reservePartials_final (sem : MpiSemantics k) (m : Resources k) (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (m.partials s).isNone = ok (word s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ go, gate_outcome (m.partials r).isNone reduced = ok go ∧
          match go with
          | .Proceed => reservePartials m r = .ok ()
          | .LocalFailed => ∃ e, m.partials r = some e ∧ reservePartials m r = .error e
          | .PeerFailed => reservePartials m r = .error .preconditionFailed := by
  obtain ⟨word, hword, hgate⟩ := gate_composed sem (fun s => (m.partials s).isNone) r
  refine ⟨word, hword, fun reduced hred => ⟨_, hgate reduced hred, ?_⟩⟩
  have hok : (fun s => (unlessFault (m.partials s) (Except.ok ())).isOk) =
      fun s => (m.partials s).isNone := by
    funext s; cases m.partials s <;> rfl
  unfold reservePartials agree
  rw [hok]
  by_cases hcv : collectiveValid (R := univ) univ_nonempty (fun s => (m.partials s).isNone) = true
  · simp only [hcv, ↓reduceIte]
    have hnr : (m.partials r).isNone = true :=
      (collectiveValid_iff univ_nonempty _).mp hcv r (mem_univ r)
    have hpr : m.partials r = none := Option.isNone_iff_eq_none.mp hnr
    simp [hpr, unlessFault]
  · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
    cases hp : m.partials r with
    | none => simp [unlessFault]
    | some e => exact ⟨e, rfl, rfl⟩

/-! ## Gate helper for `prepareFixed` and `prepareMany` -/

private lemma agree_gate_step {γ : Type} (sem : MpiSemantics k)
    (peer : LayoutPreflight.Error) (res : Fin k → Except LayoutPreflight.Error γ) (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, gate_word (res s).isOk = ok (word s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ go, gate_outcome (res r).isOk reduced = ok go ∧
          match go with
          | .Proceed => ∃ v, res r = .ok v ∧ agree peer res r = .ok v ∧
              ∀ s, (res s).isOk = true
          | .LocalFailed => ∃ e, res r = .error e ∧ agree peer res r = .error e
          | .PeerFailed => agree peer res r = .error peer := by
  obtain ⟨word, hword, hgate⟩ := gate_composed sem (fun s => (res s).isOk) r
  refine ⟨word, hword, fun reduced hred => ⟨_, hgate reduced hred, ?_⟩⟩
  unfold agree
  by_cases hcv : collectiveValid (R := univ) univ_nonempty (fun s => (res s).isOk) = true
  · simp only [hcv, ↓reduceIte]
    have hall : ∀ s, (res s).isOk = true := fun s =>
      (collectiveValid_iff univ_nonempty _).mp hcv s (mem_univ s)
    cases hr : res r with
    | error e => have := hall r; rw [hr] at this; cases this
    | ok v => exact ⟨v, rfl, rfl, hall⟩
  · simp only [hcv, Bool.false_eq_true, ↓reduceIte]
    cases hr : res r with
    | error e => exact ⟨e, rfl, rfl⟩
    | ok v => simp [Except.isOk, Except.toBool]

/-! ## `MapReduce.prepareFixed` -/

private lemma broadcastShape_length_eq {a b s : List ℕ} (h : broadcastShape a b = some s) :
    a.length = b.length := by
  induction a generalizing b s with
  | nil => cases b <;> simp_all [broadcastShape]
  | cons x xs ih =>
    cases b with
    | nil => simp [broadcastShape] at h
    | cons y ys =>
      unfold broadcastShape at h
      split_ifs at h
      · obtain ⟨t, ht, -⟩ := Option.map_eq_some_iff.mp h; simp [ih ht]
      · obtain ⟨t, ht, -⟩ := Option.map_eq_some_iff.mp h; simp [ih ht]

private lemma broadcast_shape_dims_step (l r : Slice Std.Usize)
    (alloc : Option LayoutPreflight.Error) :
    ∃ (res : Except LayoutPreflight.Error (Option (Slice Std.Usize)))
      (fault : Option LayoutPreflight.Error),
      (if l.length = r.length then
        match alloc with
        | some e => res = .error e ∧ fault = some e
        | none =>
          (do
            let (merged, sh) ← broadcast_shape_into l r
            ok (.ok (if merged then some sh else none))) = ok res ∧
          fault = none
      else res = .ok none ∧ fault = none) ∧
      unlessFault fault (.ok (broadcastShape (vals l) (vals r))) =
        res.map (Option.map vals) := by
  by_cases hlen : l.length = r.length
  · simp only [hlen, ↓reduceIte]
    cases alloc with
    | some e => exact ⟨.error e, some e, ⟨rfl, rfl⟩, rfl⟩
    | none =>
      obtain ⟨merged, sh, hk, hm⟩ := broadcastShape_final l r
      refine ⟨.ok (if merged then some sh else none), none, ⟨by simp [hk], rfl⟩, ?_⟩
      simp only [unlessFault, hm]
      cases merged <;> rfl
  · simp only [hlen, ↓reduceIte]
    refine ⟨.ok none, none, ⟨rfl, rfl⟩, ?_⟩
    simp only [unlessFault, Except.map, Option.map]
    cases hbs : broadcastShape (vals l) (vals r) with
    | none => rfl
    | some s =>
      have h := broadcastShape_length_eq hbs
      simp only [vals, List.length_map] at h
      exact absurd h hlen

/-- **`MapReduce.prepareFixed`** (`prepare_map_reduce_fixed`, `prepare_broadcast_plan`, and
`reserve_agreed_vec` in `map_reduce2` (`common = false`) and `map_reduce3` (`common = true`)):
staged composition under `MpiSemantics` of:
1. `agree_descriptor` (`descriptor_header`, `expand_for_max`, `MPI_Allreduce(MAX, u64, 10)`,
   `paired_max_agrees`, `descriptor_ready`, readiness gate, `MPI_Allreduce(MIN/MAX, u32)`,
   `slices_equal_u32`);
2. broadcast shape (`broadcast_shape_dims` / `broadcast_shape_into`) with per-merge shape
   reservations (`alloc1` before merge 1, `alloc2` before merge 2 when reached on a third input,
   deriving `m.shape` from the first reached failure) gated via `gate_word` / `gate_outcome`;
3. layout alignment + compatible shape gate;
4. stride tables (`checked_product`, `firstStrides_final`) gated via `gate_word` / `gate_outcome`;
5. `plan_counts` gated via `gate_word` / `gate_outcome`;
6. `reservePartials` (`reserve_agreed_vec`). -/
theorem prepareFixed_final (sem : MpiSemantics k) (bits : β → List ℕ)
    (ranks : Fin k → MapReduce.Rank α β) (m : Resources k) (hmax : m.usizeMax = Usize.max)
    (common : Bool)
    (operation : Fin k → Std.U64) (n dim : Fin k → Std.Usize)
    (hop : ∀ s, (operation s).val = (ranks s).operation)
    (hn : ∀ s, (n s).val = (ranks s).dims.1)
    (hdim : ∀ s, (dim s).val = (ranks s).dims.2)
    (expected : Fin k → Option Std.Usize)
    (hexp : ∀ s, (expected s).map (·.val) = (ranks s).expected bits m.usizeMax)
    (paired : Fin k → Slice Std.U64) (hpaired : ∀ s, (paired s).length = 10)
    (extA extB : Fin k → Slice Std.Usize) (extC : Fin k → Option (Slice Std.Usize))
    (hext : ∀ s, (ranks s).extents = vals (extA s) :: vals (extB s) :: ((extC s).map vals).toList)
    (spatial globalLen : Fin k → Std.Usize)
    (hsp : ∀ s, (spatial s).val = (ranks s).spatial)
    (hgl : ∀ s, (globalLen s).val = (ranks s).globalLen)
    (r : Fin k) :
    ∃ (hdr : Fin k → Std.Array Std.U64 5#usize) (sent : Fin k → Slice Std.U64),
      (∀ s, descriptor_header (operation s) (n s) (dim s) (expected s) = ok (hdr s) ∧
        expand_for_max (Array.to_slice (hdr s)) (paired s) = ok (.Ok (), sent s)) ∧
      ∀ reducedHdr : Slice Std.U64,
        wire reducedHdr = sem.allreduceMax (fun s => wire (sent s)) r →
        ∃ hdrOk, paired_max_agrees reducedHdr 5#usize = ok (.Ok hdrOk) ∧
          match hdrOk with
          | false => prepareFixed bits ranks m common r = .error .descriptorMismatch
          | true =>
            ∀ (built : Fin k → Option (Slice Std.U32)),
              (∀ s, (built s).isSome = ((expected s).isSome && (m.descriptor s).isNone)) →
              (∀ s words, built s = some words → hvals words = halves ((ranks s).words bits)) →
              let ready := fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
                (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s)
              (∀ s, match built s with
                | none => ready s = false
                | some words => ∃ rd, descriptor_ready (Slice.len words) (expected s) = ok rd ∧
                    ready s = (rd && m.buffers s)) ∧
              ∃ wordReady : Fin k → Std.I32, (∀ s, gate_word (ready s) = ok (wordReady s)) ∧
                ∀ reducedReady : Std.I32,
                  [reducedReady.val] = sem.allreduceMin (fun s => [(wordReady s).val]) r →
                  ∃ goReady, gate_outcome (ready r) reducedReady = ok goReady ∧
                    match goReady with
                    | .LocalFailed | .PeerFailed =>
                      prepareFixed bits ranks m common r = .error .preparationFailed
                    | .Proceed =>
                      ∃ (send : Fin k → Slice Std.U32),
                        (∀ s, built s = some (send s) ∧
                          (send s).length = (halves ((ranks r).words bits)).length) ∧
                        ∀ (minimum maximum : Slice Std.U32),
                          wireU32 minimum = sem.allreduceMin (fun s => wireU32 (send s)) r →
                          wireU32 maximum = sem.allreduceMax (fun s => wireU32 (send s)) r →
                          ∃ eq, slices_equal_u32 minimum maximum = ok eq ∧
                            match eq with
                            | false =>
                              prepareFixed bits ranks m common r = .error .descriptorMismatch
                            | true =>
                              ∀ (alloc1 : Fin k → Option LayoutPreflight.Error),
                                ∃ (firstRes : Fin k →
                                    Except LayoutPreflight.Error (Option (Slice Std.Usize))),
                                  (∀ s,
                                    if (extA s).length = (extB s).length then
                                      match alloc1 s with
                                      | some e => firstRes s = .error e
                                      | none =>
                                        (do
                                          let (merged, sh) ← broadcast_shape_into (extA s) (extB s)
                                          ok (.ok (if merged then some sh else none))) =
                                            ok (firstRes s)
                                    else firstRes s = .ok none) ∧
                                  ∀ (alloc2 : Fin k → Option LayoutPreflight.Error),
                                    ∃ (shapeRes : Fin k →
                                        Except LayoutPreflight.Error (Option (Slice Std.Usize)))
                                      (shapeFault : Fin k → Option LayoutPreflight.Error),
                                      (∀ s,
                                        match extC s, firstRes s with
                                        | _, .error e =>
                                          shapeRes s = .error e ∧ shapeFault s = some e
                                        | none, .ok sh =>
                                          shapeRes s = .ok sh ∧ shapeFault s = none
                                        | some _, .ok none =>
                                          shapeRes s = .error .preconditionFailed ∧
                                          shapeFault s = none
                                        | some d, .ok (some sh) =>
                                          if sh.length = d.length then
                                            match alloc2 s with
                                            | some e =>
                                              shapeRes s = .error e ∧ shapeFault s = some e
                                            | none =>
                                              (do
                                                let (merged, sh2) ← broadcast_shape_into sh d
                                                ok (.ok (if merged then some sh2 else none))) =
                                                  ok (shapeRes s) ∧
                                              shapeFault s = none
                                          else shapeRes s = .ok none ∧ shapeFault s = none) ∧
                                      ((∀ s, m.shape s = shapeFault s) →
                                        ∃ wordShape : Fin k → Std.I32,
                                          (∀ s, gate_word (shapeRes s).isOk = ok (wordShape s)) ∧
                                ∀ reducedShape : Std.I32,
                                  [reducedShape.val] =
                                    sem.allreduceMin (fun s => [(wordShape s).val]) r →
                                  ∃ goShape,
                                    gate_outcome (shapeRes r).isOk reducedShape = ok goShape ∧
                                  match goShape with
                                  | .LocalFailed => ∃ e,
                                      (let sh := unlessFault (m.shape r) (fixedShape (ranks r).extents)
                                       if common then withError .preconditionFailed sh else sh) =
                                        .error e ∧
                                      prepareFixed bits ranks m common r = .error e
                                  | .PeerFailed =>
                                      prepareFixed bits ranks m common r =
                                        .error .preconditionFailed
                                  | .Proceed =>
                                    let alignOk := fun s =>
                                      match (ranks s).aligned, shapeRes s with
                                      | true, .ok (some _) => true
                                      | _, _ => false
                                    ∃ wordAlign : Fin k → Std.I32,
                                      (∀ s, gate_word (alignOk s) = ok (wordAlign s)) ∧
                                      ∀ reducedAlign : Std.I32,
                                        [reducedAlign.val] =
                                          sem.allreduceMin (fun s => [(wordAlign s).val]) r →
                                        ∃ goAlign,
                                          gate_outcome (alignOk r) reducedAlign = ok goAlign ∧
                                          match goAlign with
                                          | .LocalFailed | .PeerFailed =>
                                            prepareFixed bits ranks m common r =
                                              .error .preconditionFailed
                                          | .Proceed =>
                                            ∃ (sh : Fin k → Slice Std.Usize)
                                              (extraRes : Fin k →
                                                core.result.Result Std.Usize LayoutKernelError),
                                              (∀ s, shapeRes s = .ok (some (sh s)) ∧
                                                LayoutKernel.checked_product (sh s) =
                                                  ok (extraRes s)) ∧
                                              let strideOk := fun s =>
                                                match extraRes s with
                                                | .Ok e =>
                                                  decide (e.val = 0) ||
                                                    ((ranks s).firstStrides m.usizeMax
                                                      (m.strides s)).isOk
                                                | .Err _ =>
                                                  if common then false
                                                  else ((ranks s).firstStrides m.usizeMax
                                                    (m.strides s)).isOk
                                              ∃ wordStr : Fin k → Std.I32,
                                                (∀ s, gate_word (strideOk s) = ok (wordStr s)) ∧
                                                ∀ reducedStr : Std.I32,
                                                  [reducedStr.val] =
                                                    sem.allreduceMin (fun s => [(wordStr s).val]) r →
                                                  ∃ goStr,
                                                    gate_outcome (strideOk r) reducedStr = ok goStr ∧
                                                    match goStr with
                                                    | .LocalFailed => ∃ e,
                                                        (let st := (ranks r).firstStrides m.usizeMax
                                                          (m.strides r)
                                                         if (ranks r).shape.prod = 0 then .ok ()
                                                         else if common then
                                                           if (ranks r).shape.prod ≤ m.usizeMax then
                                                             withError .preparationFailed st
                                                           else .error .preparationFailed
                                                         else st) = .error e ∧
                                                        prepareFixed bits ranks m common r =
                                                          .error e
                                                    | .PeerFailed =>
                                                        prepareFixed bits ranks m common r =
                                                          .error (if common then .preparationFailed
                                                            else .preconditionFailed)
                                                    | .Proceed =>
                                                      ∃ (cntRes : Fin k →
                                                          Option (core.result.Result Std.Usize
                                                            LayoutKernelError))
                                                        (wordCnt : Fin k → Std.I32),
                                                        (∀ s, match extraRes s with
                                                          | .Err _ => cntRes s = none
                                                          | .Ok e => ∃ cr,
                                                              plan_counts e (spatial s)
                                                                (globalLen s) = ok cr ∧
                                                              cntRes s = some cr) ∧
                                                        (∀ s, gate_word (match cntRes s with
                                                            | some (.Ok _) => true
                                                            | _ => false) = ok (wordCnt s)) ∧
                                                        ∀ reducedCnt : Std.I32,
                                                          [reducedCnt.val] =
                                                            sem.allreduceMin
                                                              (fun s => [(wordCnt s).val]) r →
                                                          ∃ goCnt,
                                                            gate_outcome (match cntRes r with
                                                              | some (.Ok _) => true
                                                              | _ => false) reducedCnt = ok goCnt ∧
                                                            match goCnt with
                                                            | .LocalFailed | .PeerFailed =>
                                                              prepareFixed bits ranks m common r =
                                                                .error .countOverflow
                                                            | .Proceed =>
                                                              ∃ wordPart : Fin k → Std.I32,
                                                                (∀ s, gate_word (m.partials s).isNone =
                                                                  ok (wordPart s)) ∧
                                                                ∀ reducedPart : Std.I32,
                                                                  [reducedPart.val] =
                                                                    sem.allreduceMin
                                                                      (fun s => [(wordPart s).val])
                                                                      r →
                                                                  ∃ goPart,
                                                                    gate_outcome
                                                                      (m.partials r).isNone
                                                                      reducedPart = ok goPart ∧
                                                                    match goPart with
                                                                    | .Proceed =>
                                                                      prepareFixed bits ranks m
                                                                        common r = .ok ()
                                                                    | .LocalFailed => ∃ e,
                                                                      m.partials r = some e ∧
                                                                      prepareFixed bits ranks m
                                                                        common r = .error e
                                                                    | .PeerFailed =>
                                                                      prepareFixed bits ranks m
                                                                        common r =
                                                                          .error
                                                                            .preconditionFailed) := by
  have had := agreeDescriptor_final sem operation n dim expected paired hpaired
    (fun s => halves ((ranks s).words bits)) r
  have hhdrEq : (fun s => ![4, (operation s).val, (n s).val, (dim s).val,
      ((expected s).map (·.val)).getD (2 ^ 64 - 1)]) =
      fun s => ![4, (ranks s).operation, (ranks s).dims.1, (ranks s).dims.2,
        ((ranks s).expected bits m.usizeMax).getD (2 ^ 64 - 1)] := by
    funext s; simp only [hop s, hn s, hdim s, hexp s]
  rw [hhdrEq] at had
  obtain ⟨hdr, sent, hhdrOk, hadRest⟩ := had
  refine ⟨hdr, sent, hhdrOk, fun reducedHdr hredHdr => ?_⟩
  obtain ⟨hdrOk, hpm, hadBranch⟩ := hadRest reducedHdr hredHdr
  refine ⟨hdrOk, hpm, ?_⟩
  cases hdrOk with
  | false =>
    unfold prepareFixed
    rw [hadBranch (fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
      (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s))]
    rfl
  | true =>
    intro built hbuiltSome hbuilt
    have hreadyEq : (fun s => descriptorReady ((expected s).map (·.val))
        (halves ((ranks s).words bits)) ((built s).isSome && m.buffers s)) =
        fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
          (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s) := by
      funext s
      rw [hbuiltSome s, ← hexp s]
      cases expected s <;> simp [descriptorReady]
    have hadT := hadBranch built hbuilt m.buffers
    rw [hreadyEq] at hadT
    obtain ⟨hready, wordReady, hwordReady, hrg⟩ := hadT
    refine ⟨hready, wordReady, hwordReady, fun reducedReady hredReady => ?_⟩
    obtain ⟨goReady, hgoReady, hcdBranch⟩ := hrg reducedReady hredReady
    refine ⟨goReady, hgoReady, ?_⟩
    cases goReady with
    | LocalFailed => unfold prepareFixed; rw [hcdBranch]; rfl
    | PeerFailed => unfold prepareFixed; rw [hcdBranch]; rfl
    | Proceed =>
      obtain ⟨send, hsend, hdesc⟩ := hcdBranch
      refine ⟨send, hsend, fun minimum maximum hminRed hmaxRed => ?_⟩
      obtain ⟨eq, heq, hcdRes⟩ := hdesc minimum maximum hminRed hmaxRed
      refine ⟨eq, heq, ?_⟩
      cases eq with
      | false => unfold prepareFixed; rw [hcdRes]; rfl
      | true =>
        -- Stage 2: per-merge shape reservations (alloc1 before merge 1, alloc2 before merge 2)
        intro alloc1
        have hstep1 : ∀ s, ∃ (fr : Except LayoutPreflight.Error (Option (Slice Std.Usize)))
            (f1 : Option LayoutPreflight.Error),
            (if (extA s).length = (extB s).length then
              match alloc1 s with
              | some e => fr = .error e ∧ f1 = some e
              | none =>
                (do
                  let (merged, sh) ← broadcast_shape_into (extA s) (extB s)
                  ok (.ok (if merged then some sh else none))) = ok fr ∧
                f1 = none
            else fr = .ok none ∧ f1 = none) ∧
            unlessFault f1 (.ok (broadcastShape (vals (extA s)) (vals (extB s)))) =
              fr.map (Option.map vals) :=
          fun s => broadcast_shape_dims_step (extA s) (extB s) (alloc1 s)
        choose firstRes fault1 hfirstK hfirstModel using hstep1
        refine ⟨firstRes, fun s => ?_, fun alloc2 => ?_⟩
        · have hk := hfirstK s
          split_ifs at hk ⊢
          · cases ha : alloc1 s with
            | some e => rw [ha] at hk; exact hk.1
            | none => rw [ha] at hk; exact hk.1
          · exact hk.1
        have hstep2 : ∀ s, ∃ (sr : Except LayoutPreflight.Error (Option (Slice Std.Usize)))
            (sf : Option LayoutPreflight.Error),
            (match extC s, firstRes s with
              | _, .error e => sr = .error e ∧ sf = some e
              | none, .ok sh => sr = .ok sh ∧ sf = none
              | some _, .ok none => sr = .error .preconditionFailed ∧ sf = none
              | some d, .ok (some sh) =>
                if sh.length = d.length then
                  match alloc2 s with
                  | some e => sr = .error e ∧ sf = some e
                  | none =>
                    (do
                      let (merged, sh2) ← broadcast_shape_into sh d
                      ok (.ok (if merged then some sh2 else none))) = ok sr ∧
                    sf = none
                else sr = .ok none ∧ sf = none) ∧
            unlessFault sf (fixedShape (ranks s).extents) =
              sr.map (Option.map vals) := by
          intro s
          have hfm := hfirstModel s
          cases hfr : firstRes s with
          | error e =>
            refine ⟨.error e, some e, ?_, rfl⟩
            cases extC s <;> exact ⟨rfl, rfl⟩
          | ok o =>
            rw [hfr] at hfm
            have hf1none : fault1 s = none := by
              cases hf1 : fault1 s with
              | none => rfl
              | some e => rw [hf1] at hfm; simp [unlessFault, Except.map] at hfm
            rw [hf1none] at hfm
            have hbs1 : broadcastShape (vals (extA s)) (vals (extB s)) = o.map vals := by
              simpa [unlessFault, Except.map] using hfm
            cases hec : extC s with
            | none =>
              refine ⟨.ok o, none, ⟨rfl, rfl⟩, ?_⟩
              simp only [unlessFault, hext s, hec, Option.map_none, Option.toList_none,
                fixedShape, hbs1, Except.map]
            | some d =>
              cases o with
              | none =>
                refine ⟨.error .preconditionFailed, none, ⟨rfl, rfl⟩, ?_⟩
                simp only [unlessFault, hext s, hec, Option.map_some, Option.toList_some,
                  fixedShape, hbs1, Option.map_none, Except.map]
              | some sh =>
                obtain ⟨sr, sf, h2k, h2m⟩ := broadcast_shape_dims_step sh d (alloc2 s)
                refine ⟨sr, sf, h2k, ?_⟩
                simp only [hext s, hec, Option.map_some, Option.toList_some, fixedShape,
                  hbs1, Option.map_some]
                exact h2m
        choose shapeRes shapeFault hshapeK hshapeModel using hstep2
        refine ⟨shapeRes, shapeFault, hshapeK, fun hmShape => ?_⟩
        let shAlg : Fin k → Except LayoutPreflight.Error (Option (List ℕ)) := fun s =>
          let sh := unlessFault (m.shape s) (fixedShape (ranks s).extents)
          if common then withError .preconditionFailed sh else sh
        have hshapeModelM : ∀ s, unlessFault (m.shape s) (fixedShape (ranks s).extents) =
            (shapeRes s).map (Option.map vals) := fun s => by
          rw [hmShape s]; exact hshapeModel s
        have hshIsOk : ∀ s, (shAlg s).isOk = (shapeRes s).isOk := by
          intro s
          simp only [shAlg, hshapeModelM s]
          cases shapeRes s with
          | error e => cases common <;> rfl
          | ok v => cases common <;> rfl
        obtain ⟨wordShape, hwordShape, hgateShape⟩ :=
          agree_gate_step sem .preconditionFailed shAlg r
        simp only [hshIsOk] at hwordShape hgateShape
        refine ⟨wordShape, hwordShape, fun reducedShape hredShape => ?_⟩
        obtain ⟨goShape, hgoShape, hshBranch⟩ := hgateShape reducedShape hredShape
        refine ⟨goShape, hgoShape, ?_⟩
        have hprep2 : prepareFixed bits ranks m common r =
            (agree .preconditionFailed shAlg r).bind fun _ =>
            (agree .preconditionFailed (fun s =>
              match (ranks s).aligned, fixedShape (ranks s).extents with
              | true, .ok (some _) => Except.ok ()
              | _, _ => .error .preconditionFailed) r).bind fun _ =>
            (agree (if common then .preparationFailed else .preconditionFailed) (fun s =>
              let strides := (ranks s).firstStrides m.usizeMax (m.strides s)
              if (ranks s).shape.prod = 0 then .ok ()
              else if common then
                if (ranks s).shape.prod ≤ m.usizeMax then withError .preparationFailed strides
                else .error .preparationFailed
              else strides) r).bind fun _ =>
            (agree .countOverflow (fun s => (ranks s).counts m.usizeMax) r).bind fun _ =>
            reservePartials m r := by
          unfold prepareFixed; rw [hcdRes]; rfl
        cases goShape with
        | LocalFailed =>
          obtain ⟨e, he, hag⟩ := hshBranch
          exact ⟨e, he, by rw [hprep2, hag]; rfl⟩
        | PeerFailed =>
          rw [hprep2, hshBranch]; rfl
        | Proceed =>
          obtain ⟨_, _, hag2, hallShape⟩ := hshBranch
          have hnoFault : ∀ s, m.shape s = none := by
            intro s
            have hok := hallShape s
            have hm := hshapeModelM s
            cases hms : m.shape s with
            | none => rfl
            | some e =>
              rw [hms] at hm
              cases hsr : shapeRes s with
              | error _ => rw [hsr] at hok; cases hok
              | ok _ => rw [hsr] at hm; simp [unlessFault, Except.map] at hm
          have hfixedModel : ∀ s, fixedShape (ranks s).extents =
              (shapeRes s).map (Option.map vals) := fun s => by
            have := hshapeModelM s
            rw [hnoFault s] at this
            exact this
          -- Stage 3: alignment + shape.isSome
          let alignAlg : Fin k → Except LayoutPreflight.Error Unit := fun s =>
            match (ranks s).aligned, fixedShape (ranks s).extents with
            | true, .ok (some _) => .ok ()
            | _, _ => .error .preconditionFailed
          let alignOk : Fin k → Bool := fun s =>
            match (ranks s).aligned, shapeRes s with
            | true, .ok (some _) => true
            | _, _ => false
          have halIsOk : ∀ s, (alignAlg s).isOk = alignOk s := by
            intro s
            simp only [alignAlg, alignOk, hfixedModel s]
            cases (ranks s).aligned <;> cases shapeRes s with
            | error _ => rfl
            | ok o => cases o <;> rfl
          obtain ⟨wordAlign, hwordAlign, hgateAlign⟩ :=
            agree_gate_step sem .preconditionFailed alignAlg r
          simp only [halIsOk] at hwordAlign hgateAlign
          refine ⟨wordAlign, hwordAlign, fun reducedAlign hredAlign => ?_⟩
          obtain ⟨goAlign, hgoAlign, halBranch⟩ := hgateAlign reducedAlign hredAlign
          refine ⟨goAlign, hgoAlign, ?_⟩
          cases goAlign with
          | LocalFailed =>
            obtain ⟨e, he, hag⟩ := halBranch
            have heq : e = .preconditionFailed := by
              simp only [alignAlg] at he
              split at he <;> cases he; rfl
            rw [hprep2, hag2, Except.bind, hag, heq]; rfl
          | PeerFailed =>
            rw [hprep2, hag2, Except.bind, halBranch]; rfl
          | Proceed =>
            obtain ⟨_, _, hag3, hallAlign⟩ := halBranch
            -- Extract each rank's broadcast shape slice sh s and checked_product
            have hshSome : ∀ s, ∃ sh : Slice Std.Usize, shapeRes s = .ok (some sh) ∧
                (ranks s).shape = vals sh := by
              intro s
              have ha := hallAlign s
              simp only [alignOk] at ha
              cases hsr : shapeRes s with
              | error _ =>
                rw [hsr] at ha
                cases h1 : (ranks s).aligned <;> simp [h1] at ha
              | ok o =>
                cases o with
                | none =>
                  rw [hsr] at ha
                  cases h1 : (ranks s).aligned <;> simp [h1] at ha
                | some sh =>
                  refine ⟨sh, rfl, ?_⟩
                  have hf := hfixedModel s
                  rw [hsr, hext s] at hf
                  have hshape? : (ranks s).shape? = some (vals sh) := by
                    rw [Rank.shape?, hext s]
                    cases hc : extC s with
                    | none =>
                      simp only [hc, Option.map_none, Option.toList_none] at hf ⊢
                      simp only [fixedShape, Except.map, Option.map_some, Except.ok.injEq] at hf
                      simpa [List.foldlM] using hf
                    | some d =>
                      simp only [hc, Option.map_some, Option.toList_some] at hf ⊢
                      simp only [fixedShape, Except.map, Option.map_some] at hf
                      cases h1 : broadcastShape (vals (extA s)) (vals (extB s)) with
                      | none => rw [h1] at hf; cases hf
                      | some ab =>
                        rw [h1] at hf
                        simp only [Except.ok.injEq] at hf
                        simp only [List.foldlM_cons, List.foldlM_nil, h1, Option.bind_eq_bind,
                          Option.bind_some, pure, Option.bind_fun_some]
                        exact hf
                  simp [Rank.shape, hshape?]
            choose sh hshOk hshEq using hshSome
            choose extraRes hextraK hextraSpec using fun s =>
              checked_product_refines_spec (sh s)
            -- Stage 4: strides gate
            let strAlg : Fin k → Except LayoutPreflight.Error Unit := fun s =>
              let strides := (ranks s).firstStrides m.usizeMax (m.strides s)
              if (ranks s).shape.prod = 0 then .ok ()
              else if common then
                if (ranks s).shape.prod ≤ m.usizeMax then withError .preparationFailed strides
                else .error .preparationFailed
              else strides
            let strideOk : Fin k → Bool := fun s =>
              match extraRes s with
              | .Ok e => decide (e.val = 0) ||
                  ((ranks s).firstStrides m.usizeMax (m.strides s)).isOk
              | .Err _ => if common then false
                  else ((ranks s).firstStrides m.usizeMax (m.strides s)).isOk
            have hstrIsOk : ∀ s, (strAlg s).isOk = strideOk s := by
              intro s
              have hsp' := hextraSpec s
              have hse := hshEq s
              simp only [strAlg, strideOk]
              cases he : extraRes s with
              | Ok e =>
                rw [he] at hsp'
                obtain ⟨hfit, hev⟩ := hsp'
                rw [hse, ← hev]
                by_cases hz : e.val = 0
                · simp [hz, Except.isOk]; rfl
                · simp only [hz, decide_false, Bool.false_or, ↓reduceIte]
                  rw [hmax, hev]
                  simp only [hfit, ↓reduceIte]
                  cases common <;> cases (ranks s).firstStrides Usize.max (m.strides s) <;> rfl
              | Err err =>
                rw [he] at hsp'
                obtain ⟨hover, -⟩ := hsp'
                have hnz : (ranks s).shape.prod ≠ 0 := by rw [hse]; omega
                have hgt : ¬ (ranks s).shape.prod ≤ m.usizeMax := by rw [hse, hmax]; omega
                simp only [hnz, hgt, ↓reduceIte]
                cases common <;> rfl
            obtain ⟨wordStr, hwordStr, hgateStr⟩ :=
              agree_gate_step sem (if common then .preparationFailed else .preconditionFailed)
                strAlg r
            simp only [hstrIsOk] at hwordStr hgateStr
            refine ⟨sh, extraRes, fun s => ⟨hshOk s, hextraK s⟩, wordStr, hwordStr,
              fun reducedStr hredStr => ?_⟩
            obtain ⟨goStr, hgoStr, hstBranch⟩ := hgateStr reducedStr hredStr
            refine ⟨goStr, hgoStr, ?_⟩
            cases goStr with
            | LocalFailed =>
              obtain ⟨e, he, hag⟩ := hstBranch
              exact ⟨e, he, by rw [hprep2, hag2, Except.bind, hag3, Except.bind, hag]; rfl⟩
            | PeerFailed =>
              rw [hprep2, hag2, Except.bind, hag3, Except.bind, hstBranch]; rfl
            | Proceed =>
              obtain ⟨_, _, hag4, _⟩ := hstBranch
              -- Stage 5: counts gate
              have hcntStep : ∀ s, ∃ cr : Option (core.result.Result Std.Usize LayoutKernelError),
                  (match extraRes s with
                    | .Err _ => cr = none
                    | .Ok e => ∃ q, plan_counts e (spatial s) (globalLen s) = ok q ∧
                        cr = some q) ∧
                  ((ranks s).counts m.usizeMax).isOk =
                    (match cr with | some (.Ok _) => true | _ => false) := by
                intro s
                have hsp' := hextraSpec s
                cases he : extraRes s with
                | Err err =>
                  rw [he] at hsp'
                  obtain ⟨hover, -⟩ := hsp'
                  refine ⟨none, rfl, ?_⟩
                  unfold Rank.counts
                  rw [hshEq s, hmax, ite_eq_right fun h => by omega]
                  rfl
                | Ok e =>
                  rw [he] at hsp'
                  obtain ⟨hfit, hev⟩ := hsp'
                  obtain ⟨q, hq, hqs⟩ := plan_counts_spec e (spatial s) (globalLen s)
                  refine ⟨some q, ⟨q, hq, rfl⟩, ?_⟩
                  unfold Rank.counts
                  rw [hshEq s, hmax]
                  cases q with
                  | Ok g =>
                    obtain ⟨h1, h2, -⟩ := hqs
                    rw [hev, hsp s] at h1
                    rw [hev, hgl s] at h2
                    rw [ite_eq_left ⟨hfit, h1, h2⟩]; rfl
                  | Err err =>
                    obtain ⟨-, hbad⟩ := hqs
                    rw [hev, hsp s, hgl s] at hbad
                    rw [ite_eq_right fun h => hbad ⟨h.2.1, h.2.2⟩]; rfl
              choose cntRes hcntK hcntIsOk using hcntStep
              obtain ⟨wordCnt, hwordCnt, hgateCnt⟩ :=
                agree_gate_step sem .countOverflow (fun s => (ranks s).counts m.usizeMax) r
              simp only [hcntIsOk] at hwordCnt hgateCnt
              refine ⟨cntRes, wordCnt, fun s => hcntK s, hwordCnt, fun reducedCnt hredCnt => ?_⟩
              obtain ⟨goCnt, hgoCnt, hcnBranch⟩ := hgateCnt reducedCnt hredCnt
              refine ⟨goCnt, hgoCnt, ?_⟩
              cases goCnt with
              | LocalFailed =>
                obtain ⟨e, he, hag⟩ := hcnBranch
                have heq : e = .countOverflow := by
                  unfold Rank.counts at he; split_ifs at he; cases he; rfl
                rw [hprep2, hag2, Except.bind, hag3, Except.bind, hag4, Except.bind, hag, heq]; rfl
              | PeerFailed =>
                rw [hprep2, hag2, Except.bind, hag3, Except.bind, hag4, Except.bind, hcnBranch]; rfl
              | Proceed =>
                obtain ⟨_, _, hag5, _⟩ := hcnBranch
                -- Stage 6: reservePartials
                obtain ⟨wordPart, hwordPart, hpart⟩ := reservePartials_final sem m r
                refine ⟨wordPart, hwordPart, fun reducedPart hredPart => ?_⟩
                obtain ⟨goPart, hgoPart, hpBranch⟩ := hpart reducedPart hredPart
                refine ⟨goPart, hgoPart, ?_⟩
                have hprep6 : prepareFixed bits ranks m common r = reservePartials m r := by
                  rw [hprep2, hag2, Except.bind, hag3, Except.bind, hag4, Except.bind, hag5]; rfl
                cases goPart with
                | Proceed => rw [hprep6, hpBranch]
                | LocalFailed => obtain ⟨e, he, hres⟩ := hpBranch; exact ⟨e, he, hprep6.trans hres⟩
                | PeerFailed => rw [hprep6, hpBranch]

/-! ## `MapReduce.prepareMany` -/

private lemma manyLocal_ok_props {k : ℕ} {α β : Type} (bits : β → List ℕ)
    (ranks : Fin k → MapReduce.Rank α β)
    (m : Resources k) (s : Fin k) (len : ℕ) (hok : manyLocal bits ranks m s = .ok len) :
    (ranks s).inputs ≠ [] ∧ (ranks s).expected bits m.usizeMax = some len ∧
      m.descriptor s = none := by
  unfold manyLocal at hok
  dsimp only at hok
  by_cases hempty : (ranks s).inputs = []
  · rw [ite_eq_left hempty] at hok; cases hok
  · rw [ite_eq_right hempty] at hok
    cases hl : m.lengths s with
    | some _ => rw [hl] at hok; cases hok
    | none =>
      rw [hl] at hok
      simp only [unlessFault] at hok
      cases hex : (ranks s).expected bits m.usizeMax with
      | none => rw [hex] at hok; cases hok
      | some e =>
        rw [hex] at hok
        dsimp only at hok
        cases hd : m.descriptor s with
        | some _ => rw [hd] at hok; cases hok
        | none =>
          rw [hd] at hok
          dsimp only [unlessFault] at hok
          cases hs : m.shape s with
          | some _ => rw [hs] at hok; cases hok
          | none =>
            rw [hs] at hok
            dsimp only [unlessFault] at hok
            cases hsh : (ranks s).shape? with
            | none => rw [hsh] at hok; cases hok
            | some sh =>
              rw [hsh] at hok
              dsimp only at hok
              by_cases hbig : ¬ sh.prod ≤ m.usizeMax
              · rw [ite_eq_left hbig] at hok; cases hok
              · rw [ite_eq_right hbig] at hok
                cases hstr : (if sh.prod = 0 then (Except.ok () : Except LayoutPreflight.Error Unit)
                    else (ranks s).firstStrides m.usizeMax (m.strides s)) with
                | error _ => rw [hstr] at hok; cases hok
                | ok _ =>
                  rw [hstr] at hok
                  simp only [Except.bind] at hok
                  cases hc : (ranks s).counts m.usizeMax with
                  | error _ => rw [hc] at hok; cases hok
                  | ok _ =>
                    rw [hc] at hok
                    simp only [Except.map] at hok
                    injection hok with heq
                    exact ⟨hempty, heq ▸ rfl, rfl⟩

private lemma complement_sup'_eq_inf' (f : Fin k → ℕ) (hbound : ∀ s, f s < 2 ^ 64) :
    complement 64 (univ.sup' univ_nonempty fun s => complement 64 (f s)) =
      univ.inf' univ_nonempty f := by
  have hle : univ.sup' univ_nonempty (fun s => complement 64 (f s)) =
      2 ^ 64 - 1 - univ.inf' univ_nonempty f := by
    apply le_antisymm
    · apply Finset.sup'_le univ_nonempty
      intro s _
      have h1 : univ.inf' univ_nonempty f ≤ f s := Finset.inf'_le f (mem_univ s)
      have h2 := hbound s
      unfold complement; omega
    · obtain ⟨s, -, hs⟩ := Finset.exists_mem_eq_inf' univ_nonempty f
      have h1 := Finset.le_sup' (fun t => complement 64 (f t)) (mem_univ s)
      rw [hs]; exact h1
  have hinf : univ.inf' univ_nonempty f < 2 ^ 64 := by
    obtain ⟨s, -, hs⟩ := Finset.exists_mem_eq_inf' univ_nonempty f
    rw [hs]; exact hbound s
  unfold complement at hle ⊢; omega

/-- **`MapReduce.prepareMany`** (`prepare_map_reduce_many` + `reserve_partials_and_refs` in
`map_reduce_many`): staged composition under `MpiSemantics` of:
1. 5-word header agreement (`expand_for_max`, `MPI_Allreduce(MAX, u64, 10)`, `paired_max_agrees`);
2. local preparation (`manyLocal`, refined by `Descriptor.manyLocal_final`) and the four-word
   `u64` MAX event (`many_length_words`, `expand_for_max`, `MPI_Allreduce(MAX, u64, 4)`,
   `split_min_max`, `many_length_outcome`);
3. `collective_descriptor` (`descriptor_ready`, readiness gate, `MPI_Allreduce(MIN/MAX, u32)`,
   `slices_equal_u32`);
4. `all_aligned` (`LayoutKernel.all_aligned`) gated via `gate_word` / `gate_outcome`;
5. `reservePartials` (`reserve_partials_and_refs`). -/
theorem prepareMany_final {A : Type} (inst : InputAlignment A) (alignInputs : Fin k → A)
    (sem : MpiSemantics k) (bits : β → List ℕ)
    (ranks : Fin k → MapReduce.Rank α β) (m : Resources k)
    (hdrSlice : Fin k → Slice Std.U64)
    (hhdrLen : ∀ s, (hdrSlice s).length = 5)
    (hhdrVal : ∀ s (i : Fin 5), ((hdrSlice s).val[i.val]!).val =
      ![4, (ranks s).operation, (ranks s).dims.1, (ranks s).dims.2, (ranks s).inputs.length] i)
    (pairedHdr : Fin k → Slice Std.U64) (hpairedHdr : ∀ s, (pairedHdr s).length = 10)
    (r : Fin k) :
    ∃ sentHdr : Fin k → Slice Std.U64,
      (∀ s, expand_for_max (hdrSlice s) (pairedHdr s) = ok (.Ok (), sentHdr s)) ∧
      ∀ reducedHdr : Slice Std.U64,
        wire reducedHdr = sem.allreduceMax (fun s => wire (sentHdr s)) r →
        ∃ hdrOk, paired_max_agrees reducedHdr 5#usize = ok (.Ok hdrOk) ∧
          match hdrOk with
          | false => prepareMany bits ranks m r = .error .descriptorMismatch
          | true =>
            ∀ (expectedLocal : Fin k → Option Std.Usize),
              (∀ s, (expectedLocal s).map (·.val) = (manyLocal bits ranks m s).toOption) →
              ∀ (pairedLen : Fin k → Slice Std.U64), (∀ s, (pairedLen s).length = 4) →
                ∃ (locWords : Fin k → Std.Array Std.U64 2#usize)
                  (sentLen : Fin k → Slice Std.U64),
                  (∀ s, many_length_words (expectedLocal s) = ok (locWords s) ∧
                    expand_for_max (Array.to_slice (locWords s)) (pairedLen s) =
                      ok (.Ok (), sentLen s)) ∧
                  ∀ (reducedLen : Slice Std.U64),
                    wire reducedLen = sem.allreduceMax (fun s => wire (sentLen s)) r →
                    ∀ (minBuf maxBuf : Slice Std.U64),
                      minBuf.length = 2 → maxBuf.length = 2 →
                      ∃ (minOut maxOut : Slice Std.U64)
                        (minArr maxArr : Std.Array Std.U64 2#usize)
                        (mlo : ManyLengthOutcome),
                        split_min_max reducedLen minBuf maxBuf = ok (.Ok (), minOut, maxOut) ∧
                        minArr.val = minOut.val ∧ maxArr.val = maxOut.val ∧
                        many_length_outcome (expectedLocal r).isSome minArr maxArr = ok mlo ∧
                        match mlo with
                        | .LocalFailed => ∃ e, manyLocal bits ranks m r = .error e ∧
                            prepareMany bits ranks m r = .error e
                        | .PeerFailed =>
                            prepareMany bits ranks m r = .error .preconditionFailed
                        | .LengthMismatch =>
                            prepareMany bits ranks m r = .error .descriptorMismatch
                        | .Proceed =>
                          ∀ (built : Fin k → Slice Std.U32),
                            (∀ s, hvals (built s) = halves ((ranks s).words bits)) →
                            let ready := fun s =>
                              descriptorReady ((ranks s).expected bits m.usizeMax)
                                (halves ((ranks s).words bits))
                                ((m.descriptor s).isNone && m.buffers s)
                            ∃ (rd : Fin k → Bool) (wordReady : Fin k → Std.I32),
                              (∀ s, descriptor_ready (Slice.len (built s)) (expectedLocal s) =
                                  ok (rd s) ∧
                                ready s = (rd s && m.buffers s) ∧
                                gate_word (ready s) = ok (wordReady s)) ∧
                              ∀ reducedReady : Std.I32,
                                [reducedReady.val] =
                                  sem.allreduceMin (fun s => [(wordReady s).val]) r →
                                ∃ goReady, gate_outcome (ready r) reducedReady = ok goReady ∧
                                  match goReady with
                                  | .LocalFailed | .PeerFailed =>
                                    prepareMany bits ranks m r = .error .preparationFailed
                                  | .Proceed =>
                                    ∀ (minimum maximum : Slice Std.U32),
                                      wireU32 minimum =
                                        sem.allreduceMin (fun s => wireU32 (built s)) r →
                                      wireU32 maximum =
                                        sem.allreduceMax (fun s => wireU32 (built s)) r →
                                      ∃ eq, slices_equal_u32 minimum maximum = ok eq ∧
                                        match eq with
                                        | false =>
                                          prepareMany bits ranks m r = .error .descriptorMismatch
                                        | true =>
                                          ∀ (count : Fin k → Std.Usize)
                                            (answer : Fin k → ℕ → Bool)
                                            (shared : Fin k → ℕ → Prop),
                                            (∀ s, (count s).val = (ranks s).inputs.length) →
                                            (∀ s (i : Std.Usize), i.val < (count s).val →
                                              inst.aligned (alignInputs s) i = ok (answer s i.val)) →
                                            (∀ s (hne : (ranks s).inputs ≠ []) i
                                              (hi : i < (ranks s).inputs.length),
                                              answer s i = true ↔ shared s i ∧
                                                ((ranks s).inputs[i]'hi).call.shape =
                                                  ((ranks s).inputs.head hne).call.shape ∧
                                                ((ranks s).inputs[i]'hi).call.decomp =
                                                  ((ranks s).inputs.head hne).call.decomp ∧
                                                ((ranks s).inputs[i]'hi).call.perm =
                                                  ((ranks s).inputs.head hne).call.perm) →
                                            (∀ s, (ranks s).related = true ↔
                                              ∀ i < (ranks s).inputs.length, shared s i) →
                                            (∀ s (hne : (ranks s).inputs ≠ []) i
                                              (hi : i < (ranks s).inputs.length),
                                              shared s i →
                                                ((ranks s).inputs[i]'hi).call.grid =
                                                  ((ranks s).inputs.head hne).call.grid) →
                                            ∃ (alOk : Fin k → Bool) (wordAl : Fin k → Std.I32),
                                              (∀ s, all_aligned inst (alignInputs s) (count s) =
                                                  ok (alOk s) ∧
                                                gate_word (alOk s) = ok (wordAl s)) ∧
                                              ∀ reducedAl : Std.I32,
                                                [reducedAl.val] =
                                                  sem.allreduceMin (fun s => [(wordAl s).val]) r →
                                                ∃ goAl,
                                                  gate_outcome (alOk r) reducedAl = ok goAl ∧
                                                  match goAl with
                                                  | .LocalFailed | .PeerFailed =>
                                                    prepareMany bits ranks m r =
                                                      .error .preconditionFailed
                                                  | .Proceed =>
                                                    ∃ wordPart : Fin k → Std.I32,
                                                      (∀ s, gate_word (m.partials s).isNone =
                                                        ok (wordPart s)) ∧
                                                      ∀ reducedPart : Std.I32,
                                                        [reducedPart.val] =
                                                          sem.allreduceMin
                                                            (fun s => [(wordPart s).val]) r →
                                                        ∃ goPart,
                                                          gate_outcome (m.partials r).isNone
                                                            reducedPart = ok goPart ∧
                                                          match goPart with
                                                          | .Proceed =>
                                                            prepareMany bits ranks m r = .ok ()
                                                          | .LocalFailed => ∃ e,
                                                            m.partials r = some e ∧
                                                            prepareMany bits ranks m r = .error e
                                                          | .PeerFailed =>
                                                            prepareMany bits ranks m r =
                                                              .error .preconditionFailed := by
  obtain ⟨sentHdr, hexpHdr, hhe⟩ :=
    headersEqual_composed_final sem hdrSlice pairedHdr hhdrLen hpairedHdr r
  refine ⟨sentHdr, hexpHdr, fun reducedHdr hredHdr => ?_⟩
  have hpm := hhe reducedHdr hredHdr
  have hhdrFn : (fun s (i : Fin 5) => ((hdrSlice s).val[i.val]!).val) =
      fun s => ![4, (ranks s).operation, (ranks s).dims.1, (ranks s).dims.2,
        (ranks s).inputs.length] := funext fun s => funext fun i => hhdrVal s i
  rw [hhdrFn] at hpm
  refine ⟨decide (headersEqual fun s => ![4, (ranks s).operation, (ranks s).dims.1,
    (ranks s).dims.2, (ranks s).inputs.length]), hpm, ?_⟩
  by_cases hh : headersEqual (fun s => ![4, (ranks s).operation, (ranks s).dims.1,
      (ranks s).dims.2, (ranks s).inputs.length])
  · simp only [hh, decide_true]
    intro expectedLocal hexpLocal pairedLen hpairedLen
    choose locWords hmlw hmlw0 hmlw1 using fun s => many_length_words_spec (expectedLocal s)
    choose sentLen hexpLen hlenSent hsentSpec using fun s =>
      expand_for_max_spec (Array.to_slice (locWords s)) (pairedLen s)
        (by simp [Array.to_slice, Slice.length, hpairedLen s])
    refine ⟨locWords, sentLen, fun s => ⟨hmlw s, hexpLen s⟩, fun reducedLen hredLen minBuf maxBuf
      hminBuf hmaxBuf => ?_⟩
    rw [sem.allreduceMax_lanes 4 _ (fun s => by rw [wire_length, hlenSent s, hpairedLen s])]
      at hredLen
    have hredLen4 : reducedLen.length = 4 := by
      have := congrArg List.length hredLen
      rwa [wire_length, List.length_ofFn] at this
    obtain ⟨minOut, maxOut, hsplit, hminLen, hmaxLen, hsplitSpec⟩ :=
      split_min_max_spec reducedLen minBuf maxBuf (by omega) (by omega)
    have hlane : ∀ j (hj : j < 4), (reducedLen.val[j]!).val =
        univ.sup' univ_nonempty fun s => ((sentLen s).val[j]!).val := by
      intro j hj
      have h1 := congrArg (fun l => l.getD j 0) hredLen
      simp only [wire_getD] at h1
      rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hj, Option.getD_some,
        Fin.val_mk] at h1
      have hsup := sup'_cast (fun s => ((sentLen s).val[j]!).val)
      rw [hsup] at h1
      exact Nat.cast_inj.mp h1
    have hmaxVal : ∀ i (hi : i < 2), (maxOut.val[i]!).val =
        univ.sup' univ_nonempty fun s => ((locWords s).val[i]!).val := by
      intro i hi
      have hmx := (hsplitSpec i (by omega)).1
      rw [hmx, hlane i (by omega)]
      congr 1; funext s
      have := (hsentSpec s i (by simp [Array.to_slice, Slice.length, hi])).1
      exact congrArg UScalar.val (by simpa [Array.to_slice] using this)
    have hminVal : ∀ i (hi : i < 2), (minOut.val[i]!).val =
        univ.inf' univ_nonempty fun s => ((locWords s).val[i]!).val := by
      intro i hi
      have hmn := (hsplitSpec i (by omega)).2
      rw [hminLen, hminBuf] at hmn
      rw [hmn, hlane (2 + i) (by omega)]
      have hcomp : (fun s => ((sentLen s).val[2 + i]!).val) =
          fun s => complement 64 (((locWords s).val[i]!).val) := by
        funext s
        have := (hsentSpec s i (by simp [Array.to_slice, Slice.length, hi])).2
        simpa [Array.to_slice, Slice.length] using this
      rw [hcomp]
      exact complement_sup'_eq_inf'
        (fun s => ((locWords s).val[i]!).val)
        (fun s => ((locWords s).val[i]!).hBounds)
    let minArr : Std.Array Std.U64 2#usize :=
      Std.Array.make 2#usize minOut.val (by simpa [Slice.length, hminBuf] using hminLen)
    let maxArr : Std.Array Std.U64 2#usize :=
      Std.Array.make 2#usize maxOut.val (by simpa [Slice.length, hmaxBuf] using hmaxLen)
    have hminArr : minArr.val = minOut.val := by simp [minArr]
    have hmaxArr : maxArr.val = maxOut.val := by simp [maxArr]
    refine ⟨minOut, maxOut, minArr, maxArr, _, hsplit, hminArr, hmaxArr,
      many_length_outcome_spec (expectedLocal r).isSome minArr maxArr, ?_⟩
    have hmin0 : (minArr.val[0]!).val =
        univ.inf' univ_nonempty fun s => indicator (manyLocal bits ranks m s).isOk := by
      rw [hminArr, hminVal 0 (by omega)]
      congr 1; funext s
      rw [hmlw0 s]
      have hok : (expectedLocal s).isSome = (manyLocal bits ranks m s).isOk := by
        have := hexpLocal s
        cases h1 : expectedLocal s <;> cases h2 : manyLocal bits ranks m s <;>
          simp [h1, h2, Option.isSome, Except.toOption, Except.isOk, Except.toBool] at this ⊢
      rw [hok]
    have hlocEq : (expectedLocal r).isSome = (manyLocal bits ranks m r).isOk := by
      have := hexpLocal r
      cases h1 : expectedLocal r <;> cases h2 : manyLocal bits ranks m r <;>
        simp [h1, h2, Option.isSome, Except.toOption, Except.isOk, Except.toBool] at this ⊢
    have hprep1 : prepareMany bits ranks m r =
        (agree .preconditionFailed (manyLocal bits ranks m) r).bind fun _ =>
          if univ.inf' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0) ≠
              univ.sup' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0) then
            .error .descriptorMismatch
          else (collectiveDescriptor
              (fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
                (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s))
              (fun s => halves ((ranks s).words bits)) r).bind fun _ =>
            (agree .preconditionFailed (fun s => if (ranks s).aligned then Except.ok ()
              else .error .preconditionFailed) r).bind fun _ =>
            reservePartials m r := by
      unfold prepareMany; rw [ite_eq_right (not_not.mpr hh)]
    by_cases h0 : (minArr.val[0]!).val = 0
    · rw [ite_eq_left h0]
      have hcvFalse : collectiveValid (R := univ) univ_nonempty
          (fun s => (manyLocal bits ranks m s).isOk) = false := by
        rw [collectiveValid, decide_eq_false_iff_not, ← hmin0]; omega
      cases hmlr : manyLocal bits ranks m r with
      | error e =>
        have hfr : (expectedLocal r).isSome = false := by rw [hlocEq, hmlr]; rfl
        simp only [hfr, Bool.false_eq_true, ↓reduceIte]
        exact ⟨e, rfl, by
          rw [hprep1]; unfold agree; simp only [hcvFalse, Bool.false_eq_true, ↓reduceIte, hmlr]; rfl⟩
      | ok v =>
        have htr : (expectedLocal r).isSome = true := by rw [hlocEq, hmlr]; rfl
        simp only [htr, ↓reduceIte]
        rw [hprep1]; unfold agree; simp only [hcvFalse, Bool.false_eq_true, ↓reduceIte, hmlr]; rfl
    · rw [ite_eq_right h0]
      have hcvTrue : collectiveValid (R := univ) univ_nonempty
          (fun s => (manyLocal bits ranks m s).isOk) = true := by
        rw [collectiveValid, decide_eq_true_eq, ← hmin0]; omega
      have hallMl : ∀ s, (manyLocal bits ranks m s).isOk = true := fun s =>
        (collectiveValid_iff univ_nonempty _).mp hcvTrue s (mem_univ s)
      have hallProps : ∀ s, ∃ len : Std.Usize,
          (ranks s).inputs ≠ [] ∧
          expectedLocal s = some len ∧
          manyLocal bits ranks m s = .ok len.val ∧
          (ranks s).expected bits m.usizeMax = some len.val ∧
          m.descriptor s = none := by
        intro s
        have h1 := hexpLocal s
        cases hml : manyLocal bits ranks m s with
        | error e => have := hallMl s; rw [hml] at this; cases this
        | ok len =>
          rw [hml] at h1
          cases hel : expectedLocal s with
          | none => simp [hel, Except.toOption] at h1
          | some l =>
            simp only [hel, Option.map_some, Except.toOption, Option.some.injEq] at h1
            subst h1
            obtain ⟨hne, he, hd⟩ := manyLocal_ok_props bits ranks m s l.val hml
            exact ⟨l, hne, rfl, rfl, he, hd⟩
      have hmin1 : (minArr.val[1]!).val =
          univ.inf' univ_nonempty fun s => ((ranks s).expected bits m.usizeMax).getD 0 := by
        rw [hminArr, hminVal 1 (by omega)]
        congr 1; funext s
        obtain ⟨l, -, hl, -, hex, -⟩ := hallProps s
        rw [hmlw1 s, hl, hex]; rfl
      have hmax1 : (maxArr.val[1]!).val =
          univ.sup' univ_nonempty fun s => ((ranks s).expected bits m.usizeMax).getD 0 := by
        rw [hmaxArr, hmaxVal 1 (by omega)]
        congr 1; funext s
        obtain ⟨l, -, hl, -, hex, -⟩ := hallProps s
        rw [hmlw1 s, hl, hex]; rfl
      have hagreeMl : agree .preconditionFailed (manyLocal bits ranks m) r =
          manyLocal bits ranks m r := by
        unfold agree; rw [hcvTrue, ite_eq_left rfl]
      obtain ⟨lr, -, -, hmlr, -, -⟩ := hallProps r
      by_cases hlenNe : (minArr.val[1]!).val ≠ (maxArr.val[1]!).val
      · rw [ite_eq_left hlenNe]
        rw [hprep1, hagreeMl, hmlr, Except.bind, ← hmin1, ← hmax1, ite_eq_left hlenNe]
      · rw [ite_eq_right hlenNe]
        have hlenEq : univ.inf' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0) =
            univ.sup' univ_nonempty (fun s => ((ranks s).expected bits m.usizeMax).getD 0) := by
          rw [← hmin1, ← hmax1]; exact not_not.mp hlenNe
        have hprep3 : prepareMany bits ranks m r =
            (collectiveDescriptor
              (fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
                (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s))
              (fun s => halves ((ranks s).words bits)) r).bind fun _ =>
            (agree .preconditionFailed (fun s => if (ranks s).aligned then Except.ok ()
              else .error .preconditionFailed) r).bind fun _ =>
            reservePartials m r := by
          rw [hprep1, hagreeMl, hmlr, Except.bind, ite_eq_right (not_not.mpr hlenEq)]
        -- Stage 3: collective_descriptor
        intro built hbuilt
        have heqlen : (∀ s, descriptorReady ((expectedLocal s).map (·.val))
            (halves ((ranks s).words bits)) ((some (built s)).isSome && m.buffers s) = true) →
            ∀ s t, (halves ((ranks s).words bits)).length =
              (halves ((ranks t).words bits)).length := by
          intro hall s t
          have hsame := (inf'_eq_sup'_iff univ_nonempty _).mp hlenEq s (mem_univ s) t (mem_univ t)
          obtain ⟨ls, -, hls, -, hexs, -⟩ := hallProps s
          obtain ⟨lt, -, hlt, -, hext, -⟩ := hallProps t
          have h4 : ((expectedLocal s).map (·.val)).getD (2 ^ 64 - 1) =
              ((expectedLocal t).map (·.val)).getD (2 ^ 64 - 1) := by
            rw [hls, hlt]; simp only [Option.map_some, Option.getD_some]
            simpa [hexs, hext] using hsame
          exact ready_length (hall s) (hall t) h4
        have hreadyEq : (fun s => descriptorReady ((expectedLocal s).map (·.val))
            (halves ((ranks s).words bits)) ((some (built s)).isSome && m.buffers s)) =
            fun s => descriptorReady ((ranks s).expected bits m.usizeMax)
              (halves ((ranks s).words bits)) ((m.descriptor s).isNone && m.buffers s) := by
          funext s
          obtain ⟨l, -, hl, -, hex, hd⟩ := hallProps s
          simp [hl, hex, hd]
        obtain ⟨hready, wordReady, hwordReady, hcd⟩ :=
          collectiveDescriptor_final sem expectedLocal (fun s => halves ((ranks s).words bits))
            (fun s => some (built s)) (fun s w hw => by cases hw; exact hbuilt s) m.buffers
            heqlen r
        rw [hreadyEq] at hready hwordReady hcd
        choose rd hrdOk hrdEq using fun s => hready s
        refine ⟨rd, wordReady, fun s => ⟨hrdOk s, hrdEq s, hwordReady s⟩,
          fun reducedReady hredReady => ?_⟩
        obtain ⟨goReady, hgoReady, hcdBranch⟩ := hcd reducedReady hredReady
        refine ⟨goReady, hgoReady, ?_⟩
        cases goReady with
        | LocalFailed => rw [hprep3, hcdBranch]; rfl
        | PeerFailed => rw [hprep3, hcdBranch]; rfl
        | Proceed =>
          obtain ⟨send, hsend, hdesc⟩ := hcdBranch
          have hsendEq : send = built := funext fun s => Option.some.inj (hsend s).1.symm
          subst hsendEq
          intro minimum maximum hminRed hmaxRed
          obtain ⟨eq, heq, hcdRes⟩ := hdesc minimum maximum hminRed hmaxRed
          refine ⟨eq, heq, ?_⟩
          cases eq with
          | false => rw [hprep3, hcdRes]; rfl
          | true =>
            -- Stage 4: all_aligned + gate
            intro count answer shared hcount hcall hanswer hrelated hgrid
            have halK : ∀ s, all_aligned inst (alignInputs s) (count s) = ok (ranks s).aligned := by
              intro s
              obtain ⟨-, hne, -, -, -, -⟩ := hallProps s
              exact aligned_final inst (alignInputs s) (ranks s) hne (count s) (hcount s)
                (answer s) (hcall s) (shared s) (hanswer s hne) (hrelated s) (hgrid s hne)
            let alAlg : Fin k → Except LayoutPreflight.Error Unit := fun s =>
              if (ranks s).aligned then .ok () else .error .preconditionFailed
            have halIsOk : ∀ s, (alAlg s).isOk = (ranks s).aligned := fun s => by
              simp only [alAlg]; cases (ranks s).aligned <;> rfl
            obtain ⟨wordAl, hwordAl, hgateAl⟩ :=
              agree_gate_step sem .preconditionFailed alAlg r
            simp only [halIsOk] at hwordAl hgateAl
            refine ⟨fun s => (ranks s).aligned, wordAl, fun s => ⟨halK s, hwordAl s⟩,
              fun reducedAl hredAl => ?_⟩
            obtain ⟨goAl, hgoAl, halBranch⟩ := hgateAl reducedAl hredAl
            refine ⟨goAl, hgoAl, ?_⟩
            cases goAl with
            | LocalFailed =>
              obtain ⟨e, he, hag⟩ := halBranch
              have heq : e = .preconditionFailed := by
                simp only [alAlg] at he; split_ifs at he; cases he; rfl
              rw [hprep3, hcdRes]; simp only [Except.bind]; rw [hag, heq]; rfl
            | PeerFailed =>
              rw [hprep3, hcdRes]; simp only [Except.bind]; rw [halBranch]; rfl
            | Proceed =>
              obtain ⟨_, _, hag4, _⟩ := halBranch
              -- Stage 5: reservePartials
              obtain ⟨wordPart, hwordPart, hpart⟩ := reservePartials_final sem m r
              refine ⟨wordPart, hwordPart, fun reducedPart hredPart => ?_⟩
              obtain ⟨goPart, hgoPart, hpBranch⟩ := hpart reducedPart hredPart
              refine ⟨goPart, hgoPart, ?_⟩
              have hprep5 : prepareMany bits ranks m r = reservePartials m r := by
                rw [hprep3, hcdRes]; simp only [Except.bind]; rw [hag4]; rfl
              cases goPart with
              | Proceed => rw [hprep5, hpBranch]
              | LocalFailed => obtain ⟨e, he, hres⟩ := hpBranch; exact ⟨e, he, hprep5.trans hres⟩
              | PeerFailed => rw [hprep5, hpBranch]
  · simp only [hh, decide_false]
    unfold prepareMany; rw [ite_eq_left hh]

/-! ## `MapReduce.mapReduce` -/

/-- **`MapReduce.mapReduce`** (`map_reduce_many` -> `for_each_many` -> `block_bases`,
`fold_rank_partials` -> `MPI_Allgather`):
- if preparation fails (`prepare r = .error e`), returns `.error e` before any element visit or
  `Allgather`;
- if preparation succeeds (`prepare r = .ok ()`), every rank `s` visits its broadcast blocks via
  `LayoutKernel.block_bases` (`visits_final`), folds them from `(ranks s).neutral` to `partial s`,
  `MPI_Allgather` (`sem.allgather`) delivers every rank's partial in rank order, and folding the
  gathered list from `(ranks r).neutral` produces `mapReduce prepare ranks f op r`. -/
theorem mapReduce_final {I : Type} (inst : BroadcastInputs I) (inputs : Fin k → I)
    (sem : MpiSemantics k) (prepare : Fin k → Except LayoutPreflight.Error Unit)
    (ranks : Fin k → MapReduce.Rank α β) (f : List α → β) (op : β → β → β) (r : Fin k) :
    (∀ e, prepare r = .error e → mapReduce prepare ranks f op r = .error e) ∧
    (prepare r = .ok () →
      ∀ (spatial : Fin k → Std.Usize), (∀ s, (spatial s).val = (ranks s).spatial) →
      ∀ (shape outputStrides bases : Fin k → Slice Std.Usize),
        (∀ s, (ranks s).shape? = some (vals (shape s))) →
        (∀ s, (vals (shape s)).prod ≤ Usize.max) →
        (∀ s, (bases s).length = (ranks s).inputs.length) →
        ∀ (D S : Fin k → ℕ → Slice Std.Usize),
          (∀ s (i : Std.Usize), i.val < (bases s).length →
            inst.dims (inputs s) i = ok (D s i.val)) →
          (∀ s, (vals (shape s)).prod ≠ 0 →
            ∀ (i : Std.Usize), i.val < (bases s).length →
              inst.strides (inputs s) i = ok (S s i.val)) →
          (∀ s q (hq : q < (ranks s).inputs.length),
            vals (D s q) = ((ranks s).inputs[q]'hq).call.extra) →
          (∀ s, (vals (shape s)).prod ≠ 0 →
            vals (outputStrides s) =
              PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals (shape s))) →
          (∀ s, (vals (shape s)).prod ≠ 0 → ∀ q < (ranks s).inputs.length,
            vals (S s q) =
              PencilSpec.Algorithm.Array.ArrayOps.Pointwise.extraStrides (vals (D s q))) →
          (∀ s q (hq : q < (ranks s).inputs.length),
            ((ranks s).inputs[q]'hq).call.extra.prod * (ranks s).spatial ≤ Usize.max) →
          (∀ s (n : Std.Usize), n.val < (vals (shape s)).prod →
            ∃ bases' : Slice Std.Usize,
              block_bases inst n (spatial s) (shape s) (outputStrides s) (inputs s) (bases s) =
                ok bases' ∧
              ∀ q (hq : q < (ranks s).inputs.length), (vals bases')[q]! =
                inputSlot ((ranks s).inputs[q]'hq).call.extra (vals (shape s)) n.val *
                  (ranks s).spatial) ∧
          let partialVal := fun s =>
            (visits (ranks s)).foldl (fun acc values => op acc (f values)) (ranks s).neutral
          ∀ gathered : List β, gathered = sem.allgather (fun s => [partialVal s]) r →
            mapReduce prepare ranks f op r = .ok (gathered.foldl op (ranks r).neutral)) := by
  refine ⟨fun e he => by simp [mapReduce, Except.map, he],
    fun hok spatial hsp shape outputStrides bases hshape hshapefit hbases D S hdims hstrides hd
      hos hs hfit => ?_⟩
  refine ⟨fun s n hn => ?_, fun gathered hgat => ?_⟩
  · exact (visits_final inst (inputs s) (ranks s) (spatial s) (hsp s) (shape s) (outputStrides s)
      (bases s) (hshape s) (hshapefit s) (hbases s) (D s) (S s) (hdims s) (hstrides s) (hd s)
      (hos s) (hs s) (hfit s)).1 n hn
  · rw [hgat, MpiSemantics.allgather_single]
    simp [mapReduce, Except.map, hok]

end PencilSpec.Impl.Array.MapReduceProtocolRefinement
