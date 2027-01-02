import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.TransposeExecution
import PencilSpec.Impl.TransposeKernel
import PencilSpec.Impl.Array.HeaderGateRefinement

/-! Clock reads are inputs, not assertions about latency. The extracted kernels choose the header
word and timing sinks. The wrapper runs the same checked payload as the ordinary entry; timing
samples are taken after each enclosed action returns. No sample is taken on rejected preflight. -/
namespace PencilSpec.Impl.Array.Transpose.Timing

open Aeneas Aeneas.Std Result Finset
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.LayoutPreflight (headersEqual)
open PencilSpec.Algorithm.Array.Preflight (complement)
open PencilSpec.Algorithm.Array.TransposeExecution
open PencilSpec.Algorithm.Array.TransposePreflight (ExecCall)
open PencilSpec.Spec.Array.Transpose
open PencilSpec.Impl.TransposeKernel
open PencilSpec.Impl.Array.HeaderGateRefinement (sup'_cast)

private theorem map_ok {α β : Type} (f : α → β) (a : α) :
    f <$> (ok a : Result α) = ok (f a) := bind_ok a (fun x => ok (f x))

private def alltoallv : TransportMode → Bool
  | .allToAllv => true
  | .pointToPoint => false

private def opPair (words : Std.U64 × Std.U64) : ℕ × ℕ := (words.1.val, words.2.val)

theorem operations_final (mode : TransportMode) (inPlace : Bool) :
    (opPair <$> execute_operations (alltoallv mode) inPlace) = ok (operations mode inPlace) := by
  cases mode <;> cases inPlace <;>
    simp only [alltoallv, execute_operations, Bool.false_eq_true, ite_false, ite_true, map_ok] <;> rfl

private def withWord (call : ExecCall) (word : Std.U64) : ExecCall :=
  { call with operation := word.val }

theorem exec_final (call : TimedCall) (mode : TransportMode) (inPlace : Bool) :
    (withWord call.call <$> execute_operation (alltoallv mode) inPlace call.timed) =
      ok (call.exec mode inPlace) ∧
    (opPair <$> execute_operations (alltoallv mode) inPlace) = ok (operations mode inPlace) := by
  refine ⟨?_, operations_final mode inPlace⟩
  obtain ⟨t, c, clock, total⟩ := call
  cases mode <;> cases inPlace <;> cases t <;>
    simp only [alltoallv, execute_operation, execute_operations, bind_ok, Bool.false_eq_true,
      ite_false, ite_true] <;>
    change (withWord c <$> ok _) = _ <;> rw [map_ok] <;> rfl

private def sink : Step → TimingStep
  | .pack => .Pack
  | .postReceive => .PostReceive
  | .receiveWait => .ReceiveWait
  | .collectiveWait => .CollectiveWait
  | .unpack => .Unpack
  | .sendWait => .SendWait

private def encodeFields (t : TransposeTimingFields) : TimingFields ℕ :=
  ⟨t.pack, t.postReceive, t.receiveWait, t.collectiveWait, t.unpack, t.sendWait, t.total⟩

private def decodeFields (t : TimingFields ℕ) : TransposeTimingFields :=
  ⟨t.pack, t.post_receive, t.receive_wait, t.collective_wait, t.unpack, t.send_wait, t.total⟩

private def zeros : TimingFields ℕ := ⟨0, 0, 0, 0, 0, 0, 0⟩

/-- The backward function of the returned mutable reference writes one field and frames the rest. -/
theorem record_final (clock : Step → ℕ) (t : TransposeTimingFields) (step : Step) :
    ((fun (_, write) => decodeFields (write (clock step))) <$>
      timing_field (encodeFields t) (sink step)) = ok (record clock t step) := by
  cases step <;> simp only [sink, timing_field, map_ok] <;> rfl

theorem alltoallv_steps_final : (Array.val <$> alltoallv_timing_steps) =
    ok ((steps .allToAllv).map sink) := by
  rw [alltoallv_timing_steps, map_ok]; rfl

theorem p2p_steps_final : (Array.val <$> p2p_timing_steps) =
    ok ((steps .pointToPoint).map sink) := by
  rw [p2p_timing_steps, map_ok]; rfl

/-- At this granularity preflight includes every descriptor/readiness round. Receive posting and
send posting are distinct: only receive posting is timed. Finish covers unpack, and for in-place
also the poison transition and layout commit. -/
inductive Event where
  | preflight | pack | collective | postReceive | postSend | receiveWait | sendWait | finish
  deriving DecidableEq, Repr

private def payloadTrace : TransportMode → List Event
  | .allToAllv => [.pack, .collective, .finish]
  | .pointToPoint => [.pack, .postReceive, .postSend, .receiveWait, .sendWait, .finish]

private def phase {δ : Type} (writeField : TimingFields ℕ → TimingStep →
    Result (ℕ × (ℕ → TimingFields ℕ))) (event : Event) (slot : TimingStep) (elapsed : ℕ)
    (action : δ → δ) (state : δ × TimingFields ℕ × List Event) :
    Result (δ × TimingFields ℕ × List Event) := do
  let next := action state.1
  let field ← writeField state.2.1 slot
  ok (next, field.2 elapsed, state.2.2 ++ [event])

/-- Bind the schedule's sinks to the actual closures, not to a fold that reads the clock at the
selected sink. In P2P the untimed send posts are between the receive-post and receive-wait
closures; the receive wait supplies the exchange's buffer and the send wait is read-only. -/
private def timedPayload {δ : Type} (schedule : Result (List TimingStep))
    (writeField : TimingFields ℕ → TimingStep → Result (ℕ × (ℕ → TimingFields ℕ)))
    (pack exchange finish : δ → δ) (clock : Step → ℕ) (total : ℕ) (before : δ) :
    Result (δ × TransposeTimingFields × List Event) := do
  let steps ← schedule
  let out ← match steps with
    | [p, w, u] => do
      let packed ← phase writeField .pack p (clock .pack) pack (before, zeros, [])
      let exchanged ← phase writeField .collective w (clock .collectiveWait) exchange packed
      phase writeField .finish u (clock .unpack) finish exchanged
    | [p, pr, wr, ws, u] => do
      let packed ← phase writeField .pack p (clock .pack) pack (before, zeros, [])
      let posted ← phase writeField .postReceive pr (clock .postReceive) id packed
      let sent := (posted.1, posted.2.1, posted.2.2 ++ [.postSend])
      let received ← phase writeField .receiveWait wr (clock .receiveWait) exchange sent
      let drained ← phase writeField .sendWait ws (clock .sendWait) id received
      phase writeField .finish u (clock .unpack) finish drained
    | _ => .fail .panic
  let field ← writeField out.2.1 .Total
  ok (out.1, decodeFields (field.2 total), out.2.2)

theorem alltoallv_measured_final {δ : Type} (pack exchange finish : δ → δ) (before : δ)
    (clock : Step → ℕ) (total : ℕ) :
    timedPayload (Array.val <$> alltoallv_timing_steps) timing_field
      pack exchange finish clock total before =
      ok (finish (exchange (pack before)), measured .allToAllv clock total,
        payloadTrace .allToAllv) := by
  rw [alltoallv_steps_final]
  simp only [timedPayload, steps, List.map_cons, List.map_nil, sink, phase, timing_field,
    bind_ok]
  rfl

theorem p2p_measured_final {δ : Type} (pack exchange finish : δ → δ) (before : δ)
    (clock : Step → ℕ) (total : ℕ) :
    timedPayload (Array.val <$> p2p_timing_steps) timing_field
      pack exchange finish clock total before =
      ok (finish (exchange (pack before)), measured .pointToPoint clock total,
        payloadTrace .pointToPoint) := by
  rw [p2p_steps_final]
  simp only [timedPayload, steps, List.map_cons, List.map_nil, sink, phase, timing_field,
    bind_ok]
  rfl

section Execution

variable {N M k : ℕ} {α : Type} [NeZero k]

private def headerMessage (call : ExecCall) : List ℤ :=
  List.ofFn fun i : Fin 10 => if h : i.val < 5 then (call.header ⟨i.val, h⟩ : ℤ)
    else complement 64 (call.header ⟨i.val - 5, by have := i.isLt; omega⟩)

private def headerPass (sem : MpiSemantics k) (calls : Fin k → ExecCall) (r : Fin k) : Prop :=
  let max := sem.allreduceMax (fun s => headerMessage (calls s)) r
  ∀ i : Fin 5, complement 64 (max.getD (5 + i.val) 0).toNat = (max.getD i.val 0).toNat

private theorem headerPass_iff (sem : MpiSemantics k) (calls : Fin k → ExecCall) (r : Fin k) :
    headerPass sem calls r ↔ headersEqual (fun s => (calls s).header) := by
  unfold headerPass headersEqual
  dsimp only
  rw [sem.allreduceMax_lanes 10 (fun s => headerMessage (calls s)) (fun _ => List.length_ofFn) r]
  have lane (j : ℕ) (hj : j < 10) :
      (List.ofFn (fun i : Fin 10 => univ.sup' univ_nonempty fun s =>
        (headerMessage (calls s)).getD i.val 0)).getD j 0 =
      univ.sup' univ_nonempty (fun s => (headerMessage (calls s)).getD j 0) := by
    simp only [List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left hj, Option.getD_some]
  have first (i : Fin 5) (s : Fin k) :
      (headerMessage (calls s)).getD i.val 0 = ((calls s).header i : ℤ) := by
    simp only [headerMessage, List.getD_eq_getElem?_getD, List.getElem?_ofFn,
      dite_eq_left (show i.val < 10 by have := i.isLt; omega), dite_eq_left i.isLt, Option.getD_some]
  have last (i : Fin 5) (s : Fin k) :
      (headerMessage (calls s)).getD (5 + i.val) 0 = (complement 64 ((calls s).header i) : ℤ) := by
    simp only [headerMessage, List.getD_eq_getElem?_getD, List.getElem?_ofFn,
      dite_eq_left (show 5 + i.val < 10 by have := i.isLt; omega),
      dite_eq_right (Nat.not_lt.mpr (Nat.le_add_right 5 i.val)), Nat.add_sub_cancel_left, Option.getD_some]
  refine forall_congr' fun i => ?_
  rw [lane _ (by have := i.isLt; omega), lane _ (by have := i.isLt; omega)]
  simp only [first, last, sup'_cast, Int.toNat_natCast]

/-- The timed entry stages the header before the rest of preflight. The continuation is the
already-refined `Setting.agreed` (descriptor chunks, local checks, and reservation bits where
applicable). Its own header predicate is redundant after `headerPass`, so the continuation does
not imply a second header collective. -/
private noncomputable def admitted (sem : MpiSemantics k) (T : Setting N M k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k) :
    Except TransposePreflightError (ℕ × ℕ) := by
  classical
  exact if headerPass sem calls r then T.agreed calls before r else .error .collectiveDescriptorMismatch

private theorem admitted_eq (sem : MpiSemantics k) (T : Setting N M k)
    (calls : Fin k → ExecCall) (before : Fin k → RankState α) (r : Fin k) :
    admitted sem T calls before r = T.agreed calls before r := by
  unfold admitted
  by_cases h : headerPass sem calls r
  · exact ite_eq_left h
  · rw [ite_eq_right h]
    have bad := mt (headerPass_iff sem calls r).mpr h
    unfold Setting.agreed agreement
    cases T.mode <;> exact (ite_eq_left bad).symm

structure TimedResult (α : Type) where
  execution : Except TransposePreflightError Unit
  data : Buffers α
  phases : List Event
  fields : TimingFields ℕ
  published : Option TransposeTimingFields

/-- Model the checked timed body. The only returned value on error is the preflight error;
`fields` represents the stack-local accumulator, which is discarded on this exit. -/
private noncomputable def timedRun (sem : MpiSemantics k) (T : Setting N M k)
    (select : TimedCall → Result ExecCall) (schedule : Result (List TimingStep))
    (writeField : TimingFields ℕ → TimingStep → Result (ℕ × (ℕ → TimingFields ℕ)))
    (calls : Fin k → TimedCall) (before : Fin k → RankState α) (r : Fin k) :
    Result (TimedResult α) := do
  let rawCalls ← (List.finRange k).mapM (fun s => select (calls s))
  let exec := fun s => rawCalls[s.val]?.getD (calls s).call
  match admitted sem T exec before r with
  | .error e => ok ⟨.error e, (before r).data, [.preflight], zeros, none⟩
  | .ok _ =>
    let (data, fields, trace) ← timedPayload schedule writeField (T.pack before r)
      (T.exchange before r) (fun d => T.commit r (T.unpack r d)) (calls r).clock (calls r).total
      (before r).data
    ok ⟨.ok (), data, .preflight :: trace, encodeFields fields, some fields⟩

private theorem mapM_ok_list {α β : Type} (l : List α) (f : α → Result β) (g : α → β)
    (h : ∀ a ∈ l, f a = ok (g a)) : l.mapM f = ok (l.map g) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.mapM_cons, h a (List.mem_cons_self), ih (fun b hb => h b (List.mem_cons_of_mem _ hb))]
    simp only [bind_tc_ok, pure_tc_eq, List.map_cons]

private theorem observe_eq (sem : MpiSemantics k) (T : Setting N M k)
    (select : TimedCall → Result ExecCall) (schedule : Result (List TimingStep))
    (calls : Fin k → TimedCall) (before : Fin k → RankState α) (encode : Buffers α → ℕ) (r : Fin k)
    (ht : (calls r).timed = true)
    (hselect : ∀ s, select (calls s) = ok ((calls s).exec T.mode T.inPlace))
    (hpayload : timedPayload schedule timing_field (T.pack before r) (T.exchange before r)
      (fun d => T.commit r (T.unpack r d)) (calls r).clock (calls r).total (before r).data =
        ok (T.commit r (T.unpack r (T.exchange before r (T.pack before r (before r).data))),
          measured T.mode (calls r).clock (calls r).total, payloadTrace T.mode)) :
    ∃ out, timedRun sem T select schedule timing_field calls before r = ok out ∧
      let obs := observe T calls before encode r
      out.execution = obs.result ∧ encode out.data = obs.stateAfter ∧ out.published = obs.timing ∧
      match out.execution with
      | .error _ => out.phases = [.preflight] ∧ out.fields = zeros
      | .ok () => out.phases = .preflight :: payloadTrace T.mode := by
  let exec := fun s => (calls s).exec T.mode T.inPlace
  have hc : (fun s : Fin k => ((List.finRange k).map exec)[s.val]?.getD (calls s).call) = exec := by
    funext s
    simp only [List.finRange, List.map_ofFn, List.getElem?_ofFn, dite_eq_left s.isLt, Option.getD_some]
    rfl
  unfold timedRun
  rw [mapM_ok_list _ _ exec (fun s _ => hselect s)]
  simp only [bind_ok, hc, admitted_eq]
  cases h : T.agreed exec before r with
  | error e =>
    refine ⟨_, rfl, ?_⟩
    unfold observe
    dsimp only
    rw [T.run_error exec before r h, ht]
    exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  | ok prepared =>
    rw [hpayload, bind_ok]
    refine ⟨_, rfl, ?_⟩
    unfold observe
    dsimp only
    rw [T.run_ok exec before r h, ht]
    exact ⟨rfl, rfl, rfl, rfl⟩

/-- `execute_views_with_timing` and `execute_in_place_with_timing` of Alltoallv; `T.inPlace`
selects whether the final timed closure is unpack or the complete in-place write. -/
theorem alltoallv_observe_final (sem : MpiSemantics k) (T : Setting N M k)
    (mode : T.mode = .allToAllv) (calls : Fin k → TimedCall) (before : Fin k → RankState α)
    (encode : Buffers α → ℕ) (r : Fin k) (ht : (calls r).timed = true) :
    (opPair <$> execute_operations true T.inPlace) = ok (operations .allToAllv T.inPlace) ∧
    ∃ out, timedRun sem T (fun c => withWord c.call <$> execute_operation true T.inPlace c.timed)
        (Array.val <$> alltoallv_timing_steps) timing_field calls before r = ok out ∧
      let obs := observe T calls before encode r
      out.execution = obs.result ∧ encode out.data = obs.stateAfter ∧ out.published = obs.timing ∧
      match out.execution with
      | .error _ => out.phases = [.preflight] ∧ out.fields = zeros
      | .ok () => out.phases = .preflight :: payloadTrace T.mode := by
  refine ⟨operations_final .allToAllv _, ?_⟩
  apply observe_eq sem T _ _ calls before encode r ht
  · intro s
    have h := (exec_final (calls s) T.mode T.inPlace).1
    rw [mode] at h ⊢
    exact h
  · rw [mode]; exact alltoallv_measured_final _ _ _ _ _ _

/-- The ordinary timed P2P entries drain sends before the timed final closure. -/
theorem p2p_observe_final (sem : MpiSemantics k) (T : Setting N M k)
    (mode : T.mode = .pointToPoint) (calls : Fin k → TimedCall) (before : Fin k → RankState α)
    (encode : Buffers α → ℕ) (r : Fin k) (ht : (calls r).timed = true) :
    (opPair <$> execute_operations false T.inPlace) = ok (operations .pointToPoint T.inPlace) ∧
    ∃ out, timedRun sem T (fun c => withWord c.call <$> execute_operation false T.inPlace c.timed)
        (Array.val <$> p2p_timing_steps) timing_field calls before r = ok out ∧
      let obs := observe T calls before encode r
      out.execution = obs.result ∧ encode out.data = obs.stateAfter ∧ out.published = obs.timing ∧
      match out.execution with
      | .error _ => out.phases = [.preflight] ∧ out.fields = zeros
      | .ok () => out.phases = .preflight :: payloadTrace T.mode := by
  refine ⟨operations_final .pointToPoint _, ?_⟩
  apply observe_eq sem T _ _ calls before encode r ht
  · intro s
    have h := (exec_final (calls s) T.mode T.inPlace).1
    rw [mode] at h ⊢
    exact h
  · rw [mode]; exact p2p_measured_final _ _ _ _ _ _

end Execution
end PencilSpec.Impl.Array.Transpose.Timing
