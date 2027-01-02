import PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values
import PencilSpec.Impl.Fft.FftRoute.Execution
import PencilSpec.Impl.RunCollectionProtocol

/-! Refinement of `Values.{withValues, setupWithValues}`:
Composes `9b2`'s storage/value execution theorems (`FftRoute/Execution.lean`: `Built.result`,
`OutOfPlaceRouteExec`, `RealRouteExec`) with `11a1`/`11a2`'s single-run (`RunRouteWalk`) and
collection (`RunCollectionProtocol`) protocols over `MpiSemantics`. -/
namespace PencilSpec.Impl.RunValuesProtocol

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.RouteExecution (bindKinds orientationOf stageFor)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRoute (legsOf)
open PencilSpec.Algorithm.Fft.DistributedFftRoute.StorageRun (rankLen)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.SingleRun
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Collection
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.Values
open PencilSpec.Impl.Fft.FftRoute.Execution
open PencilSpec.Impl.Fft.PlanBuildAgreement (collectiveMin flagWord gateWord minReply minReply_wire)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RunEntryChecks (EngineInput engineError)
open PencilSpec.Impl.RunEntryPreflight (Local localAndEngine job)
open PencilSpec.Impl.RunEntrySingle (HeaderInputs)
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Impl.RunRouteWalk
open PencilSpec.Impl.RunCollectionProtocol
open PencilSpec.Spec.Fft.DistributedFft (ApiDir Field globalTransform)
open PencilSpec.Spec.Fft.DistributedFftExecution (Member SingleRun CollectionValues)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {N M n m : Nat} [NeZero N] [NeZero n]

/-- **`Values.withValues`** (`same_type.rs::MpiFftPlan::execute_into`): composes the built-plan
storage/value kernels (`run_action`, `fft_stage_op`, `OutOfPlaceRouteExec` from `FftRoute/Execution`)
with the single-run entry & closing protocol (`plan_header_words`, `plan_gate_passed`, `MpiSemantics`).
Every kernel-executed single call produces `Values.withValues v j' x`, whose completed output
satisfies `SingleRun` and stores `globalTransform v.plan d` on every rank's output slice. -/
theorem withValues_final (sem : MpiSemantics n) (env : CommitEnv n) (v : Built N M n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (j : Job n (Nat → ℂ)) (x : Fin n → Member (Nat → ℂ)) (owners scratch : Fin n → Nat)
    (fields : Fin n → Local) (sc : Std.Usize) (hlen : sc.val = j.transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false)
    (hparts : sc.val = v.parts.stages.length) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let j' := job (j.withEntry calls) fields
    let jv := Values.withValues v j' x
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    -- Real kernels from entry, route schedule, local FFT op selection, and closing agreement:
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan) ∧
    (∃ act, run_action sc (decide (j'.run.dir = .inverse)) (mkStep 0 (by omega)) = .ok (.Ok act)) ∧
    fft_stage_op none (decide (j'.run.dir = .inverse)) false =
      .ok (if j'.run.dir = .inverse then .ComplexBackward else .ComplexForward) ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true ∧
    -- Value-to-protocol composition:
    (∀ (_hkind : ((calls 0).run j.run.plan).inPlace = true → kindOf (v.stages j'.run.dir) = .sameType)
      (_hmode : ∀ s, (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace)
      (_hknown : ∀ s, ¬ (raw s).unknown)
      (_hval : specDescriptor calls = .agreed → validate r = none),
      invokeViaKernel sem env p c h validate preflight jv x ws sc hfit r single =
        .ok (jv.invoke x ws) ∧
      -- On every completed run, `SingleRun` holds with stored logical fields:
      (∀ (_hob : Obliged j' ws) {out failure y next}
        (_hran : jv.invoke x ws = .done out failure y next)
        (Xs Xd : Fin v.plan.extra.prod → Field N)
        (_hinput : v.Stored j'.run.dir (fun s => inputOf j'.run (x s)) (if j'.run.inPlace then Xd else Xs)),
        ∃ Yd, v.Stored j'.run.dir.flip (fun s => (y s).dst) Yd ∧
          ∀ s, SingleRun v.plan j'.run out (lift Xs Xd (x s)) (lift Xs Yd (y s))
            (ws s).abs (next s).abs) ∧
      -- Storage-execution bridge: `OutOfPlaceRouteExec` yields rank `r`'s exact `jv.expected r` slice:
      (∀ (_hdir : j'.run.dir = .forward) (dstBefore srcBufs dstBufs : (Fin M → Nat) → List ℂ),
        (∀ coord, v.input.Valid coord →
          (v.input.layout coord).localLen * v.plan.extra.prod ≤ (srcBufs coord).length ∧
          ∀ slot < (v.input.layout coord).localLen * v.plan.extra.prod,
            (srcBufs coord)[slot]? = some (v.gather (fun s => inputOf j'.run (x s)) coord slot)) →
        OutOfPlaceRouteExec
          ⟨⟨PencilSpec.Impl.TransposeKernel.fused_copy,
            PencilSpec.Impl.TransposeKernel.fused_copy_block,
            PencilSpec.Impl.TransposeKernel.peer_transfer_slice,
            PencilSpec.Impl.TransposeKernel.batch_block_bounds,
            PencilSpec.Impl.TransposeKernel.copy_region,
            PencilSpec.Impl.TransposeKernel.select_slab_split,
            PencilSpec.Impl.TransposeKernel.packed_walk_strides,
            PencilSpec.Impl.TransposeKernel.slab_walk⟩,
            PencilSpec.Impl.TransposeKernel.region_spatial_len⟩
          ⟨⟨fold_len, fold_is_empty, fold_strides, fft_stage_op⟩, effective_kind⟩
          v.plan (bindKinds v.plan.axes v.kinds) v.input
          (legsOf (orientationOf v.plan.transform) v.parts) .forward sc
          dstBefore srcBufs dstBufs →
        let dst_buf := dstBufs (v.rank r).val
        let len := rankLen (v.pencil .inverse) (v.rank r).val * v.plan.extra.prod
        len ≤ dst_buf.length ∧
        (∀ k < len, dst_buf[k]? = some (jv.expected r k)))) := by
  let calls := fun s => attach (p s) (c s)
  let j' := job (j.withEntry calls) fields
  let j0 : Job n (Nat → ℂ) := { j with
    kind := kindOf (v.stages j'.run.dir)
    expected := v.result j'.run.dir fun s => inputOf j'.run (x s) }
  obtain ⟨h, preflight, hbuilds, hinv, -⟩ :=
    invokeViaKernel_core sem env p c dim grid hn hm raw j0 x owners scratch fields sc hlen hfit r single
  have hjvEq : job (j0.withEntry calls) fields = Values.withValues v j' x := by
    cases j; rfl
  have hact : ∃ act, run_action sc (decide (j'.run.dir = .inverse)) (mkStep 0 (by omega)) = .ok (.Ok act) := by
    cases j'.run.dir with
    | forward =>
      obtain ⟨t, ht, _⟩ := run_action_move_fwd sc 0 (by omega) (by omega)
      exact ⟨.Move t false, ht⟩
    | inverse =>
      obtain ⟨s, hs, _⟩ := run_action_stage_inv sc 0 (by omega) (by omega)
      exact ⟨.Stage s, hs⟩
  have hop : fft_stage_op none (decide (j'.run.dir = .inverse)) false =
      .ok (if j'.run.dir = .inverse then .ComplexBackward else .ComplexForward) := by
    cases j'.run.dir <;> simp [PencilSpec.Impl.Fft.FftRoute.Run.fft_stage_op_spec]
  have hgate : plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]; simp [Acc.start]
  refine ⟨h, preflight, fun s => ⟨(hbuilds s).1, (hbuilds s).2.1⟩, hact, hop, hgate,
    fun hkind hmode hknown hval => ?_⟩
  refine ⟨?_, ?_, ?_⟩
  · have hmain := hinv hkind hmode hknown hval
    rw [hjvEq] at hmain
    exact hmain
  · intro hob out failure y next hran Xs Xd hinput
    exact invoke_singleRun v j' x (fun s => (fields s).workspace (owners s) (scratch s))
      hob hran Xs Xd hinput
  · intro hdir dstBefore srcBufs dstBufs hsrc hexec
    have hf := same_type_forward_into_built_result_final v sc (fun s => inputOf j'.run (x s)) r
    have hres := (hf.2 hparts).2.2 (by omega) dstBefore srcBufs dstBufs hsrc hexec
    refine ⟨hres.1, fun k hk => ?_⟩
    simpa [Values.withValues, hdir] using hres.2.1 k hk

/-- **`Values.setupWithValues`** (`collections.rs::run_members`): composes `RunCollectionProtocol.system_final`
(`collection_header_words`, `plan_header_words`, `plan_gate_word`, `plan_gate_passed`, `MpiSemantics`)
with `Values.setupWithValues`, `Values.member_singleRun`, and `Values.collection_values`.
Every step of `run_members` simulates `Collection.system (Values.setupWithValues v s B)`, every
executed member satisfies `SingleRun`, and a completed collection stores `globalTransform v.plan s.run.dir (X i e)`
for every member `i < m`. -/
theorem setupWithValues_final (sem : MpiSemantics n) (v : Built N M n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (s : Setup n m (Nat → ℂ)) (B : CBatch n m (Nat → ℂ))
    (hcalls : s.calls = fun q => attach (p q) (c q))
    (r : Fin n) (coll : (c r).collection = true) :
    let sv := Values.setupWithValues v s B
    ∃ header : Fin n → Header.Output,
      (∀ q, Header.build (attach (p q) (c q)) (c q) dim grid (p q).length = .ok (header q) ∧
        ((if (c q).collection then
          collection_header_words (header q).operation (c q).sources (c q).destinations (c q).family
        else plan_header_words (header q).operation dim grid (some (p q).length)) = .ok (header q).first) ∧
        plan_header_words (header q).operation dim grid (some (p q).length) = .ok (header q).plan ∧
        plan_gate_word true = .ok (flagWord true)) ∧
      plan_gate_passed (minReply sem (fun _ => true) r) = .ok true ∧
      -- Every non-terminal kernel step simulates `Collection.system (Values.setupWithValues v s B)`:
      ((∀ q, ¬ (raw q).unknown) →
        ∀ st st', runMembersStep sem p c header raw sv st = .ok (some st') →
          (Collection.system sv).next st st') ∧
      -- Every reachable member execution is a `SingleRun`:
      (∀ (b : CBatch n m (Nat → ℂ)) (k : Fin m)
        (_hreach : (Collection.system sv).Reachable (.executing B b k))
        {out failure y next}
        (_hran : (sv.job k).invoke (b.column k) b.work = .done out failure y next)
        (Xs Xd : Fin v.plan.extra.prod → Field N)
        (_hinput : v.Stored s.run.dir (fun q => inputOf s.run (B.member q k)) (if s.run.inPlace then Xd else Xs)),
        ∃ Yd, v.Stored s.run.dir.flip (fun q => (y q).dst) Yd ∧
          ∀ q, SingleRun v.plan s.run out (lift Xs Xd (B.member q k)) (lift Xs Yd (y q))
            (b.work q).abs (next q).abs) ∧
      -- A completed collection satisfies `CollectionValues` and stores every transformed field:
      (∀ (b : CBatch n m (Nat → ℂ))
        (_hreach : (Collection.system sv).Reachable (.executing B b m))
        (X : Fin m → Fin v.plan.extra.prod → Field N)
        (_hinput : ∀ i, v.Stored s.run.dir (fun q => inputOf s.run (B.member q i)) (X i)),
        CollectionValues v.plan sv.spec X (v.slice s.run.dir.flip) ∧
        ∀ i, v.Stored s.run.dir.flip (fun q => (b.member q i).dst)
          fun e => globalTransform v.plan s.run.dir (X i e)) := by
  let sv := Values.setupWithValues v s B
  have hcalls' : sv.calls = fun q => attach (p q) (c q) := hcalls
  obtain ⟨header, hk, hgate, _, hstep, -⟩ :=
    system_final sem p c raw dim grid hn hm sv hcalls' r coll
  refine ⟨header, fun q => ⟨(hk q).1, (hk q).2.1, (hk q).2.2.1, (hk q).2.2.2.2.2⟩, hgate, hstep, ?_, ?_⟩
  · intro b k hreach out failure y next hran Xs Xd hinput
    exact member_singleRun v s B b k hreach hran Xs Xd hinput
  · intro b hreach X hinput
    exact collection_values v s B b hreach X hinput

end PencilSpec.Impl.RunValuesProtocol
