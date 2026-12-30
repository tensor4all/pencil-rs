import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Array.CollectiveProtocol.Model
import PencilSpec.Impl.Array.HeaderGateRefinement

/-!
# Global trace relation and simulation for the agreement phase of `CollectiveProtocol`

A Rust run of the agreement phase is a sequence of rank steps interleaved with MPI events
(#445 section 6):

- a rank step (`system`, first disjunct): one rank enters its current blocking `Allreduce` with
  the words its per-rank kernel wrote;
- an MPI event (second disjunct): once every rank waits in call `i` with the same operator and
  count (`Matched`), each rank receives what `MpiSemantics` specifies for that call and its
  per-rank kernel decides whether it continues (`after`).

`Rank` is one rank's program for this phase: the operator, the words it sends and the decision it
takes at each call, and the number of calls before it leaves the phase. The wrapper obligations
that tie `Rank` to the Rust code (which communicator, which operator, type and count, that the
kernel's output buffer is the send buffer and the receive buffer is the kernel's input, call
order) are `program-order`: the recording test `preflight.rs`
`header_and_gate_wire_calls_match_the_plan` pins the header and gate calls against
`Plan.header` and `Plan.gate`.

Results:
- `refines`: the run simulates `Model.protocol p` (`Model.lean`): rank steps project to stutters
  and each MPI event to the model's `join` at `check i`, given `Faithful` (every call is matched
  and every rank's decision on what MPI delivers is the model's).
- `eventually_after_checks`: the fairness lift for this phase. If the Rust trace is fair (some
  enabled rank step or MPI completion eventually happens), every rank leaves the phase and the
  projection reaches `afterChecks p`; no fairness of the projected trace is assumed. Each MPI
  event hides at most `n` rank steps, which bounds the measure.
- `header_continues` and `gate_continues`: the header and the gates are faithful. The header call
  continues exactly when no API differs (`mismatch p = false`), from `expand_for_max` and
  `paired_max_agrees` (`header_step_kernels`); a gate continues exactly when the model's fault does
  not fail it (`continue_iff_not_fails`), from `gate_word` and `gate_outcome`
  (`gate_step_kernels`). Descriptor, layout and API-specific calls are 10b's.
-/

namespace PencilSpec.Impl.Array.CollectiveProtocol.Lockstep

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Protocol
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
open PencilSpec.Algorithm.Array.CollectiveProtocol.Model
open PencilSpec.Impl.PreflightKernel
open PencilSpec.Impl.Array.PreflightKernelRefinement
open PencilSpec.Impl.Array.HeaderGateRefinement

/-- The operator of an `MPI_Allreduce`. -/
inductive Op where
  | min
  | max

/-- One rank's program for the agreement phase. -/
structure Rank where
  /-- Calls before the rank leaves the phase when every call passes. -/
  calls : ℕ
  op : ℕ → Op
  /-- The words the rank's kernel writes into the send buffer of call `i`. -/
  send : ℕ → List ℤ
  /-- The rank's kernel decision on the words MPI delivers in call `i`. -/
  continues : ℕ → List ℤ → Bool

/-- One rank's position: before call `i`, blocked in call `i`, or out of the phase. -/
inductive Local where
  | ready (i : ℕ)
  | waiting (i : ℕ)
  | stopped (passed : Bool)
  deriving DecidableEq

variable {n : ℕ} [NeZero n]

/-- What rank `r` receives in call `i`. -/
def receive (sem : MpiSemantics n) (prog : Fin n → Rank) (i : ℕ) (r : Fin n) : List ℤ :=
  match (prog r).op i with
  | .min => sem.allreduceMin (fun s => (prog s).send i) r
  | .max => sem.allreduceMax (fun s => (prog s).send i) r

/-- Where a rank goes after call `i`. -/
def after (q : Rank) (i : ℕ) (recv : List ℤ) : Local :=
  if q.continues i recv then (if i + 1 < q.calls then .ready (i + 1) else .stopped true)
  else .stopped false

/-- Call `i` is one collective instance: the same operator and count on every rank. -/
def Matched (prog : Fin n → Rank) (i : ℕ) : Prop :=
  ∀ r s, (prog r).op i = (prog s).op i ∧ ((prog r).send i).length = ((prog s).send i).length

/-- The Rust run of the agreement phase on `n` ranks. -/
def system (sem : MpiSemantics n) (prog : Fin n → Rank) : System (Fin n → Local) where
  init x := ∀ r, x r = .ready 0
  next x y :=
    (∃ r i, x r = .ready i ∧ y = Function.update x r (.waiting i)) ∨
    (∃ i, (∀ r, x r = .waiting i) ∧ Matched prog i ∧
      ∀ r, y r = after (prog r) i (receive sem prog i r))

/-- The model stage a Rust state projects to (all ranks share one position, `inv`). -/
def view (p : Inputs n) (x : Fin n → Local) : Stage n :=
  match x 0 with
  | .ready i | .waiting i => .check i
  | .stopped false => .rejected
  | .stopped true => afterChecks p

/-- Every rank's position after call `i` in the model. -/
def target (p : Inputs n) (i : ℕ) : Local :=
  if i + 1 < checks p then .ready (i + 1) else .stopped !(mismatch p || failed p)

/-- Every call of the phase is matched and every rank's decision is the model's. -/
structure Faithful (sem : MpiSemantics n) (prog : Fin n → Rank) (p : Inputs n) : Prop where
  matched : ∀ i < checks p, Matched prog i
  step : ∀ i < checks p, ∀ r, after (prog r) i (receive sem prog i r) = target p i

/-- The reachable states: all ranks at one call of the phase, or all out of it with the model's
verdict. -/
def Inv (p : Inputs n) (x : Fin n → Local) : Prop :=
  (∃ i < checks p, ∀ r, x r = .ready i ∨ x r = .waiting i) ∨
    ∀ r, x r = .stopped !(mismatch p || failed p)

variable {sem : MpiSemantics n} {prog : Fin n → Rank} {p : Inputs n}

theorem inv_reachable (hf : Faithful sem prog p) {x : Fin n → Local}
    (hx : (system sem prog).Reachable x) : Inv p x := by
  refine (system sem prog).invariant (I := Inv p) ?_ ?_ hx
  · intro a ha
    exact .inl ⟨0, checks_positive p, fun r => .inl (ha r)⟩
  · rintro a b (⟨i, hi, hall⟩ | hstop) (⟨r, j, hr, rfl⟩ | ⟨j, hw, -, hb⟩)
    · refine .inl ⟨i, hi, fun s => ?_⟩
      have hj : j = i := by
        rcases hall r with h | h <;> rw [hr] at h <;> cases h; rfl
      subst hj
      by_cases hs : s = r
      · subst hs; simp
      · simp [Function.update_of_ne hs, hall s]
    · have hj : j = i := by
        rcases hall 0 with h | h <;> rw [hw 0] at h <;> cases h; rfl
      subst hj
      have hb' : ∀ s, b s = target p j := fun s => (hb s).trans (hf.step j hi s)
      unfold target at hb'
      split at hb'
      · exact .inl ⟨j + 1, by assumption, fun s => .inl (hb' s)⟩
      · exact .inr hb'
    · cases (hstop r).symm.trans hr
    · cases (hstop 0).symm.trans (hw 0)

private lemma view_stopped (x : Fin n → Local) (hx : ∀ r, x r = .stopped !(mismatch p || failed p)) :
    view p x = afterChecks p := by
  unfold view
  rw [hx 0]
  cases h : (mismatch p || failed p)
  · rfl
  · simp [afterChecks, h]

/-- **Simulation.** The Rust run refines the model's protocol: rank steps are stutters, and the
MPI event of call `i` is the model's `join` at `check i`. -/
theorem refines (hf : Faithful sem prog p) (hs : scenario p = true) :
    (system sem prog).Refines (protocol p) (view p) where
  initial a ha := ⟨hs, by simp [view, ha 0]⟩
  simulate a b hreach hstep := by
    rcases inv_reachable hf hreach with ⟨i, hi, hall⟩ | hstop
    · rcases hstep with ⟨r, j, hr, rfl⟩ | ⟨j, hw, -, hb⟩
      · right
        have hj : j = i := by
          rcases hall r with h | h <;> rw [hr] at h <;> cases h; rfl
        subst hj
        by_cases h0 : (0 : Fin n) = r
        · subst h0; simp [view, hr]
        · simp [view, Function.update_of_ne h0]
      · left
        have hb' : ∀ s, b s = target p j := fun s => (hb s).trans (hf.step j (by
          rcases hall 0 with h | h <;> rw [hw 0] at h <;> cases h; exact hi) s)
        refine ⟨.join, ?_⟩
        have hva : view p a = .check j := by simp [view, hw 0]
        rw [hva]
        simp only [successors, List.mem_singleton, Prod.mk.injEq, true_and]
        unfold target at hb'
        split at hb'
        · rename_i hlt; simp [view, hb' 0, hlt]
        · rename_i hge; simp only [hge, ↓reduceIte]; exact view_stopped b hb'
    · rcases hstep with ⟨r, j, hr, -⟩ | ⟨j, hw, -, -⟩
      · cases (hstop r).symm.trans hr
      · cases (hstop 0).symm.trans (hw 0)

/-! ## Fairness lift -/

private def isReady : Local → Bool
  | .ready _ => true
  | _ => false

/-- Calls left, weighted by the hidden rank steps each one admits, plus the rank steps left in
the current call. -/
def measure (p : Inputs n) (x : Fin n → Local) : ℕ :=
  match x 0 with
  | .ready i | .waiting i => (checks p - i) * (n + 1) + (univ.filter fun r => isReady (x r)).card
  | .stopped _ => 0

/-- Every rank is out of the phase. -/
def Done (x : Fin n → Local) : Prop := ∀ r, ∃ b, x r = .stopped b

omit [NeZero n] in
private lemma card_ready_le (x : Fin n → Local) : (univ.filter fun r => isReady (x r)).card ≤ n := by
  simpa using card_filter_le univ fun r => isReady (x r)

theorem terminates (hf : Faithful sem prog p) :
    (system sem prog).Terminates Done (measure p) (· < ·) where
  wf := wellFounded_lt
  progress a hreach hnd := by
    rcases inv_reachable hf hreach with ⟨i, hi, hall⟩ | hstop
    · by_cases hr : ∃ r, a r = .ready i
      · obtain ⟨r, hr⟩ := hr
        refine ⟨Function.update a r (.waiting i), .inl ⟨r, i, hr, rfl⟩, fun h => ?_⟩
        have := congrFun h r
        simp [hr] at this
      · have hw : ∀ r, a r = .waiting i := fun r =>
          (hall r).resolve_left fun h => hr ⟨r, h⟩
        refine ⟨fun r => after (prog r) i (receive sem prog i r),
          .inr ⟨i, hw, hf.matched i hi, fun _ => rfl⟩, fun h => ?_⟩
        have := (congrFun h 0).trans (hf.step i hi 0)
        rw [hw 0] at this
        unfold target at this
        split at this <;> cases this
    · exact absurd (fun r => ⟨_, hstop r⟩) hnd
  decreases a b hreach hmove := by
    obtain ⟨hstep, hne⟩ := hmove
    rcases inv_reachable hf hreach with ⟨i, hi, hall⟩ | hstop
    · rcases hstep with ⟨r, j, hr, rfl⟩ | ⟨j, hw, -, hb⟩
      · have hj : j = i := by
          rcases hall r with h | h <;> rw [hr] at h <;> cases h; rfl
        subst hj
        have hpos : (Function.update a r (.waiting j)) 0 = .ready j ∨
            (Function.update a r (.waiting j)) 0 = .waiting j := by
          by_cases h0 : (0 : Fin n) = r
          · subst h0; simp
          · simp [Function.update_of_ne h0, hall 0]
        have hcard : (univ.filter fun s => isReady (Function.update a r (.waiting j) s)).card <
            (univ.filter fun s => isReady (a s)).card := by
          apply card_lt_card
          refine ⟨fun s hs => ?_, fun hsub => ?_⟩
          · simp only [mem_filter, mem_univ, true_and] at hs ⊢
            by_cases h : s = r
            · subst h; simp [isReady] at hs
            · simpa [Function.update_of_ne h] using hs
          · have : r ∈ univ.filter fun s => isReady (Function.update a r (.waiting j) s) :=
              hsub (by rw [mem_filter]; exact ⟨mem_univ _, by rw [hr]; rfl⟩)
            rw [mem_filter, Function.update_self] at this
            exact absurd this.2 (by simp [isReady])
        unfold measure
        rcases hpos with h | h <;> rw [h] <;> rcases hall 0 with h' | h' <;> rw [h'] <;>
          dsimp only <;> omega
      · have hj : j = i := by
          rcases hall 0 with h | h <;> rw [hw 0] at h <;> cases h; rfl
        subst hj
        have hb' : ∀ s, b s = target p j := fun s => (hb s).trans (hf.step j hi s)
        have hzero : (univ.filter fun s => isReady (a s)).card = 0 := by
          simp [hw, isReady]
        have hma : measure p a = (checks p - j) * (n + 1) := by
          simp only [measure, hw 0, hzero, add_zero]
        rw [hma]
        unfold target at hb'
        split at hb'
        · rename_i hlt
          have hmb : measure p b ≤ (checks p - (j + 1)) * (n + 1) + n := by
            simp only [measure, hb' 0]
            exact Nat.add_le_add_left (card_ready_le b) _
          have : (checks p - (j + 1)) * (n + 1) + n < (checks p - j) * (n + 1) := by
            have : checks p - j = (checks p - (j + 1)) + 1 := by omega
            rw [this, Nat.add_mul, one_mul]; omega
          omega
        · have hmb : measure p b = 0 := by simp [measure, hb' 0]
          rw [hmb]
          exact Nat.mul_pos (by omega) (by omega)
    · rcases hstep with ⟨r, j, hr, -⟩ | ⟨j, hw, -, -⟩
      · cases (hstop r).symm.trans hr
      · cases (hstop 0).symm.trans (hw 0)
  stable a b _ hdone hstep := by
    rcases hstep with ⟨r, j, hr, -⟩ | ⟨j, hw, -, -⟩
    · obtain ⟨c, hc⟩ := hdone r; cases hc.symm.trans hr
    · obtain ⟨c, hc⟩ := hdone 0; cases hc.symm.trans (hw 0)

/-- **Fairness lift.** On a fair Rust trace every rank eventually leaves the agreement phase with
the model's verdict, and the projection stays at `afterChecks p`. -/
theorem eventually_after_checks (hf : Faithful sem prog p) {x : ℕ → Fin n → Local}
    (htr : (system sem prog).Trace x) (fair : (system sem prog).Fair x) :
    ∃ i, ∀ j ≥ i, (∀ r, x j r = .stopped !(mismatch p || failed p)) ∧
      view p (x j) = afterChecks p := by
  obtain ⟨i, hi⟩ := (system sem prog).eventually_done (terminates hf) htr fair
  refine ⟨i, fun j hj => ?_⟩
  rcases inv_reachable hf ((system sem prog).reachable_at htr j) with ⟨c, -, hall⟩ | hstop
  · obtain ⟨b, hb⟩ := hi j hj 0
    rcases hall 0 with h | h <;> rw [hb] at h <;> cases h
  · exact ⟨hstop, view_stopped _ hstop⟩

/-! ## Faithfulness of the header and the gates -/

/-- The model's verdict at `check i`: continue to `check (i + 1)` or to a successful end. -/
def proceeds (p : Inputs n) (i : ℕ) : Bool := decide (i + 1 < checks p ∨ (mismatch p || failed p) = false)

/-- A decision equal to the model's verdict, with the rank's call count the model's, is a
faithful step. -/
theorem after_eq_target {q : Rank} {i : ℕ} {recv : List ℤ}
    (hcont : q.continues i recv = proceeds p i)
    (hcalls : checks p ≤ q.calls ∧ ((mismatch p || failed p) = false → q.calls = checks p)) :
    after q i recv = target p i := by
  unfold after target
  rw [hcont]
  by_cases hlt : i + 1 < checks p
  · have : i + 1 < q.calls := lt_of_lt_of_le hlt hcalls.1
    simp [proceeds, hlt, this]
  · cases hmf : (mismatch p || failed p)
    · have := hcalls.2 hmf
      simp [proceeds, hlt, hmf, this]
    · simp [proceeds, hlt, hmf]

/-- Faithfulness from per-call decisions. -/
theorem faithful_of (hmatched : ∀ i < checks p, Matched prog i)
    (hcalls : ∀ r, checks p ≤ (prog r).calls ∧
      ((mismatch p || failed p) = false → (prog r).calls = checks p))
    (hcont : ∀ i < checks p, ∀ r, (prog r).continues i (receive sem prog i r) = proceeds p i) :
    Faithful sem prog p :=
  ⟨hmatched, fun i hi r => after_eq_target (hcont i hi r) (hcalls r)⟩

/-- Whether the model's fault fails call `i` of the run's plan. -/
def failsAt (p : Inputs n) (i : ℕ) : Bool :=
  (trace p.shape (p.api 0) p.fault)[i]?.any (fails (p.api 0) p.fault)

/-- With one API on every rank, the model continues at `check i` exactly when the fault does not
fail call `i`. This holds for every call kind. -/
theorem continue_iff_not_fails (hmix : mismatch p = false) {i : ℕ} (hi : i < checks p) :
    proceeds p i = !failsAt p i := by
  have hlen : checks p ≤ (trace p.shape (p.api 0) p.fault).length := by
    unfold checks; rw [hmix]
    simp only [Bool.false_eq_true, ite_false]
    split
    · rename_i hf; simp only [failed, decide_eq_true_eq] at hf; omega
    · exact Nat.sub_le _ _
  have hil : i < (trace p.shape (p.api 0) p.fault).length := lt_of_lt_of_le hi hlen
  unfold failsAt
  rw [List.getElem?_eq_getElem hil]
  simp only [Option.any_some]
  unfold proceeds
  cases hf : failed p
  · have hle : ¬ firstFailure p.shape (p.api 0) p.fault < (trace p.shape (p.api 0) p.fault).length := by
      intro h; simp [failed, h] at hf
    have hall := List.findIdx_eq_length.mp (le_antisymm List.findIdx_le_length (Nat.le_of_not_lt hle))
    rw [hall _ (List.getElem_mem hil)]
    simp [hmix]
  · have hc : checks p = firstFailure p.shape (p.api 0) p.fault + 1 := by
      simp [checks, hmix, hf]
    have hlt : firstFailure p.shape (p.api 0) p.fault < (trace p.shape (p.api 0) p.fault).length := by
      simpa [failed] using hf
    by_cases hi' : i < firstFailure p.shape (p.api 0) p.fault
    · rw [List.not_of_lt_findIdx hi']
      simp [hc, hi']
    · have heq : i = firstFailure p.shape (p.api 0) p.fault := by omega
      have hfi : fails (p.api 0) p.fault (trace p.shape (p.api 0) p.fault)[i] = true := by
        have := List.findIdx_getElem (p := fails (p.api 0) p.fault)
          (xs := trace p.shape (p.api 0) p.fault) (w := hlt)
        simp only [firstFailure] at heq
        simp only [heq]; exact this
      rw [hfi]
      simp [hc, heq, hmix]

private lemma scenario_allowed (hs : scenario p = true) (hmix : mismatch p = false) :
    allowedFault p = true := by
  rw [mismatch_eq] at hmix
  simp only [scenario, hmix, Bool.false_eq_true, ite_false, Bool.and_eq_true] at hs
  exact hs.2.1

private lemma header_not_fault (a : Api) (shape : WireShape) (f : String)
    (hf : f = "none" ∨ f ∈ faultNames shape a) : fails a f header = false := by
  unfold fails
  by_cases hn : f = "none"
  · simp [hn]
  have hmem := hf.resolve_left hn
  have hh : f ≠ "header" := by
    rintro rfl
    simp only [faultNames, List.mem_append, List.mem_eraseDups, List.mem_filter, List.mem_map]
      at hmem
    rcases hmem with ⟨⟨c, -, -⟩, hx⟩ | hx
    · exact absurd hx (by decide)
    · cases a <;> simp at hx
  have hh' : ("header" == f) = false := by simp [Ne.symm hh]
  simp only [header, reduce, hn, ite_false]
  split_ifs <;> simp [hh']

/-- One header word or its complement: lane `j` of the words `expand_for_max` writes. -/
def expandedWord (h : Fin 5 → ℕ) (j : ℕ) : ℕ :=
  if hj : j < 5 then h ⟨j, hj⟩ else complement 64 (h ⟨(j - 5) % 5, Nat.mod_lt _ (by norm_num)⟩)

/-- `expand_for_max` writes the header words and their complements, as integers. -/
def expanded (h : Fin 5 → ℕ) : List ℤ := List.ofFn fun j : Fin 10 => (expandedWord h j : ℤ)

lemma expanded_getD (h : Fin 5 → ℕ) {j : ℕ} (hj : j < 10) :
    (expanded h).getD j 0 = (expandedWord h j : ℤ) := by
  rw [List.getD_eq_getElem _ _ (by simpa [expanded] using hj)]
  simp only [expanded, List.getElem_ofFn]

private lemma getElem!_map_ofFn {m : ℕ} (f : Fin m → ℤ) {j : ℕ} (hj : j < m) :
    ((List.ofFn f).map Int.toNat)[j]! = (f ⟨j, hj⟩).toNat := by
  rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa using hj)]
  simp

private lemma fault_named (hs : scenario p = true) (hmix : mismatch p = false) :
    p.fault = "none" ∨ p.fault ∈ faultNames p.shape (p.api 0) := by
  by_cases hn : p.fault = "none"
  · exact .inl hn
  · have hal := scenario_allowed hs hmix
    simp only [allowedFault, hn, ite_false, Bool.and_eq_true] at hal
    exact .inr (List.contains_iff_mem.mp hal.1.1.1)

private lemma bad_nonempty (hs : scenario p = true) (hmix : mismatch p = false)
    (hn : p.fault ≠ "none") : p.bad.Nonempty := by
  have hal := scenario_allowed hs hmix
  simp only [allowedFault, hn, ite_false, Bool.and_eq_true, bne_iff_ne] at hal
  exact Finset.nonempty_iff_ne_empty.mpr hal.1.1.2

/-- The model passes the header exactly when every rank runs the same API. -/
theorem proceeds_zero (hs : scenario p = true) : proceeds p 0 = !mismatch p := by
  cases hmix : mismatch p
  · have hnot : failsAt p 0 = false := by
      unfold failsAt trace
      rw [List.getElem?_cons_zero, Option.any_some]
      exact header_not_fault _ _ _ (fault_named hs hmix)
    rw [continue_iff_not_fails hmix (checks_positive p), hnot]
  · have : checks p = 1 := by simp [checks, hmix]
    simp [proceeds, this, hmix]

/-- The header's per-rank kernels compute `send 0` and `continues 0` of `header_continues`. -/
theorem header_step_kernels (header paired : Slice Std.U64) (hheader : header.length = 5)
    (hpaired : paired.length = 10) :
    (∃ sent, expand_for_max header paired = ok (.Ok (), sent) ∧
      wire sent = expanded fun i => (header.val[i.val]!).val) ∧
    ∀ reduced : Slice Std.U64, reduced.length = 10 →
      paired_max_agrees reduced 5#usize =
        ok (.Ok (decide (pairedMaxAgrees ((wire reduced).map Int.toNat) 5))) := by
  refine ⟨?_, fun reduced hred => ?_⟩
  · obtain ⟨sent, hok, hlen, hexp⟩ := expand_for_max_spec header paired (by rw [hpaired, hheader])
    refine ⟨sent, hok, List.ext_getElem ?_ fun j h1 h2 => ?_⟩
    · simp [wire_length, hlen, hpaired, expanded]
    · have hj : j < 10 := by simpa [wire_length, hlen, hpaired] using h1
      rw [← List.getD_eq_getElem _ 0 h1, ← List.getD_eq_getElem _ 0 h2, wire_getD,
        expanded_getD _ hj]
      congr 1
      unfold expandedWord
      split
      · rename_i hlt; rw [(hexp j (by rw [hheader]; exact hlt)).1]
      · rename_i hge
        have := (hexp (j - 5) (by rw [hheader]; omega)).2
        rw [hheader, show 5 + (j - 5) = j by omega] at this
        rw [this]
        simp [Nat.mod_eq_of_lt (show j - 5 < 5 by omega)]
  · obtain ⟨res, hres, -, hok⟩ := paired_max_agrees_spec reduced 5#usize
    have hle : (5#usize : Std.Usize).val ≤ Usize.max / 2 := by
      change 5 ≤ Usize.max / 2; have := PencilSpec.Impl.RefinementCommon.usize_max_ge; omega
    rw [hres, hok hle (by simpa using hred)]
    congr 3
    simp [wire, Function.comp_def]

/-- **The header is faithful.** If call 0 of every rank is the header (`MAX` over the words
`expand_for_max` writes, decided by `paired_max_agrees`) and the headers of two ranks agree
exactly when their APIs do, every rank continues after the header exactly as the model does. -/
theorem header_continues (hs : scenario p = true) (hdr : Fin n → Fin 5 → ℕ)
    (hbound : ∀ r i, hdr r i < 2 ^ 64)
    (hprog : ∀ r, (prog r).op 0 = .max ∧ (prog r).send 0 = expanded (hdr r) ∧
      ∀ recv, (prog r).continues 0 recv = decide (pairedMaxAgrees (recv.map Int.toNat) 5))
    (hkey : (∀ r s, hdr r = hdr s) ↔ mismatch p = false) (r : Fin n) :
    (prog r).continues 0 (receive sem prog 0 r) = proceeds p 0 := by
  have hrecv : receive sem prog 0 r = sem.allreduceMax (fun s => expanded (hdr s)) r := by
    simp only [receive, (hprog r).1]
    congr 1; funext s; exact (hprog s).2.1
  rw [(hprog r).2.2, hrecv, sem.allreduceMax_lanes 10 _ (fun s => by simp [expanded]),
    proceeds_zero hs]
  set red := (List.ofFn fun i : Fin 10 => univ.sup' univ_nonempty fun s =>
    (expanded (hdr s)).getD i 0).map Int.toNat with hred
  have lane : ∀ j < 10, red[j]! = univ.sup' univ_nonempty fun s => expandedWord (hdr s) j := by
    intro j hj
    have hfun : (fun s => (expanded (hdr s)).getD j 0) =
        fun s => ((expandedWord (hdr s) j : ℕ) : ℤ) := funext fun s => expanded_getD _ hj
    rw [hred, getElem!_map_ofFn _ hj, Fin.val_mk, hfun, sup'_cast, Int.toNat_natCast]
  have hagree := pairedMaxAgrees_sup_iff (univ : Finset (Fin n)) univ_nonempty 5
    (fun s i => expandedWord (hdr s) i) red (fun i hi => lane i (by omega))
    (fun i hi => by
      rw [lane (5 + i) (by omega)]
      congr 1; funext s
      simp [expandedWord, hi, Nat.mod_eq_of_lt hi])
  have hconv : (∀ i < 5, complement 64 (univ.sup' univ_nonempty fun s =>
      complement 64 (expandedWord (hdr s) i)) = univ.sup' univ_nonempty fun s =>
        expandedWord (hdr s) i) ↔
      ∀ i : Fin 5, complement 64 (univ.sup' univ_nonempty fun s => complement 64 (hdr s i)) =
        univ.sup' univ_nonempty fun s => hdr s i := by
    constructor
    · intro h i; simpa [expandedWord, i.isLt] using h i.val i.isLt
    · intro h i hi; simpa [expandedWord, hi] using h ⟨i, hi⟩
  rw [Bool.eq_iff_iff, decide_eq_true_eq, hagree, hconv,
    agreeHeader_complement_iff 64 univ_nonempty 5 hdr fun r _ i => hbound r i]
  simp only [mem_univ, true_implies, Bool.not_eq_true', hkey]

/-- The gate's per-rank kernels compute `send i` and `continues i` of `gate_continues`. -/
theorem gate_step_kernels (ok_ : Bool) :
    (∃ w, gate_word ok_ = ok w ∧ [w.val] = [(indicator ok_ : ℤ)]) ∧
    ∀ reduced : Std.I32, ∃ o, gate_outcome ok_ reduced = ok o ∧
      (o = .Proceed ↔ decide ([reduced.val].headD 0 ≠ 0) = true) := by
  refine ⟨?_, fun reduced => ⟨_, gate_outcome_spec ok_ reduced, ?_⟩⟩
  · obtain ⟨w, hw, hv⟩ := gate_word_spec ok_
    exact ⟨w, hw, by rw [hv]⟩
  · simp only [List.headD_cons]
    split_ifs <;> simp_all

/-- **The gates are faithful.** If call `i` of every rank is a gate (`MIN` over the indicator of
the rank's local check, continuing on a nonzero minimum) and the ranks whose check fails are the
model's bad ranks when the model's fault fails call `i`, every rank continues after call `i`
exactly as the model does. -/
theorem gate_continues (hs : scenario p = true) (hmix : mismatch p = false) {i : ℕ}
    (hi : i < checks p) (ok_ : Fin n → Bool)
    (hprog : ∀ r, (prog r).op i = .min ∧ (prog r).send i = [(indicator (ok_ r) : ℤ)] ∧
      ∀ recv, (prog r).continues i recv = decide (recv.headD 0 ≠ 0))
    (hflag : ∀ r, ok_ r = false ↔ failsAt p i = true ∧ r ∈ p.bad) (r : Fin n) :
    (prog r).continues i (receive sem prog i r) = proceeds p i := by
  have hrecv : receive sem prog i r =
      sem.allreduceMin (fun s => [(indicator (ok_ s) : ℤ)]) r := by
    simp only [receive, (hprog r).1]
    congr 1; funext s; exact (hprog s).2.1
  rw [(hprog r).2.2, hrecv, sem.allreduceMin_lanes 1 _ (fun _ => rfl),
    continue_iff_not_fails hmix hi]
  simp only [List.ofFn_succ, List.ofFn_zero, List.headD_cons]
  have hfun : (fun s => [((indicator (ok_ s) : ℕ) : ℤ)].getD ((0 : Fin 1) : ℕ) 0) =
      fun s => ((indicator (ok_ s) : ℕ) : ℤ) := by funext s; rfl
  rw [hfun, inf'_cast]
  have hall : (∀ s, ok_ s = true) ↔ failsAt p i = false := by
    constructor
    · intro h
      by_contra hf
      rw [Bool.not_eq_false] at hf
      have hnone : p.fault ≠ "none" := by
        intro hn
        have hnf : ∀ c, fails (p.api 0) p.fault c = false := fun c => by simp [fails, hn]
        unfold failsAt at hf
        cases hc : (trace p.shape (p.api 0) p.fault)[i]? <;> simp_all
      obtain ⟨s, hsb⟩ := bad_nonempty hs hmix hnone
      have := (hflag s).mpr ⟨hf, hsb⟩
      rw [h s] at this; cases this
    · intro h s
      by_contra hs'
      rw [Bool.not_eq_true] at hs'
      have := ((hflag s).mp hs').1
      rw [h] at this; cases this
  have hcv := collectiveValid_iff (R := (univ : Finset (Fin n))) univ_nonempty ok_
  simp only [collectiveValid, decide_eq_true_eq, mem_univ, true_implies] at hcv
  rw [Bool.eq_iff_iff, decide_eq_true_eq, Bool.not_eq_true', ← hall, ← hcv]
  omega

end PencilSpec.Impl.Array.CollectiveProtocol.Lockstep
