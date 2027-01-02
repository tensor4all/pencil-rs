import PencilSpec.Impl.RunEntryBegin
import PencilSpec.Impl.RunEntryStages
import PencilSpec.Impl.Fft.FftRoute.Run

/-! Refinement of `RouteWalk.{route, walk, Job.halt, Job.publish, Job.invoke}`:
- `route`: exact gate schedule emitted by `run_action` (and `boundary_stage` / `fft_stage_op` for real plans)
  in `same_type.rs::{execute_into, run_in_place}`, `unified.rs::{run_forward_tail, run_reverse_out_of_place}`,
  and `real.rs::{execute_real, run_r2c, run_c2r}`.
- `walk`, `Job.halt`, `Job.publish`, `Job.invoke`: kernel-driven gate walk composing `RunEntryBegin`
  (F15 built descriptor + F18 unknown provider) and `RunEntryStages` (`start_stage_error`, `stage_pending`,
  `commit_layout`, `plan_gate_word`, `plan_gate_passed`, `MpiSemantics`). -/
namespace PencilSpec.Impl.RunRouteWalk

open Aeneas Aeneas.Std
open PencilSpec.Algorithm (MpiSemantics)
open PencilSpec.Algorithm.Fft.FftCollectionProtocol
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.WireEntry
open PencilSpec.Algorithm.Fft.FftCollectionProtocol.RouteWalk
open PencilSpec.Impl.ArrayControlKernel (commit_layout)
open PencilSpec.Impl.Fft.FftRoute.Run (run_action_spec boundary_stage_spec fft_stage_op_spec)
open PencilSpec.Impl.Fft.PlanBuildAgreement (collectiveMin flagWord gateWord minReply minReply_wire)
open PencilSpec.Impl.FftRouteKernel
open PencilSpec.Impl.RefinementCommon (usize_max_eq usize_max_pos usize_max_ge)
open PencilSpec.Impl.RunEntryBegin
open PencilSpec.Impl.RunEntryChecks (EngineInput engineError mapMEq)
open PencilSpec.Impl.RunEntryPreflight (Local localCheck localAndEngine job)
open PencilSpec.Impl.RunEntrySingle (HeaderInputs runResultViaFused)
open PencilSpec.Impl.RunEntryStages (stageViaKernel stage_final failed_final codes_final closing)
open PencilSpec.Impl.RunEntryWire
open PencilSpec.Spec.Fft.DistributedFft (ApiDir)
open PencilSpec.Spec.Fft.DistributedFftExecution (Execution Member)

local notation "FftError" => PencilSpec.Spec.Fft.DistributedFft.Error
variable {n N M : Nat} [NeZero n] [NeZero N] {α : Type}

/-! ## Helpers for `Std.Usize` steps and `run_action` evaluation -/

def mkStep (k : Nat) (hk : k ≤ Usize.max) : Std.Usize :=
  UScalar.ofNatCore k (by
    rw [usize_max_eq] at hk
    have hpow : 1 ≤ 2 ^ System.Platform.numBits := Nat.one_le_two_pow
    have : UScalarTy.Usize.numBits = System.Platform.numBits := rfl
    rw [this]; omega)

@[simp] lemma mkStep_val (k : Nat) (hk : k ≤ Usize.max) : (mkStep k hk).val = k := rfl

lemma run_action_move_fwd (sc : Std.Usize) (k : Nat) (hk : k < sc.val) (hstep : 2 * k ≤ Usize.max) :
    ∃ t : Std.Usize, run_action sc false (mkStep (2 * k) hstep) = .ok (.Ok (.Move t false)) ∧ t.val = k := by
  obtain ⟨r, hr, hspec⟩ := run_action_spec sc false (mkStep (2 * k) hstep)
  have hpos : sc.val ≠ 0 := by omega
  have hdiv : (2 * k) / 2 = k := by omega
  have hmod : (2 * k) % 2 = 0 := by omega
  simp only [mkStep_val, hpos, ↓reduceIte, hdiv, Nat.not_le.mpr hk, Bool.not_false, hmod] at hspec
  obtain ⟨t, rfl, htv⟩ := hspec
  exact ⟨t, hr, htv⟩

lemma run_action_stage_fwd (sc : Std.Usize) (k : Nat) (hk : k < sc.val) (hstep : 2 * k + 1 ≤ Usize.max) :
    ∃ s : Std.Usize, run_action sc false (mkStep (2 * k + 1) hstep) = .ok (.Ok (.Stage s)) ∧ s.val = k := by
  obtain ⟨r, hr, hspec⟩ := run_action_spec sc false (mkStep (2 * k + 1) hstep)
  have hpos : sc.val ≠ 0 := by omega
  have hdiv : (2 * k + 1) / 2 = k := by omega
  have hmod : (2 * k + 1) % 2 = 1 := by omega
  simp only [mkStep_val, hpos, ↓reduceIte, hdiv, Nat.not_le.mpr hk, Bool.not_false, hmod,
    show (1 : Nat) ≠ 0 by decide] at hspec
  obtain ⟨s, rfl, hsv⟩ := hspec
  exact ⟨s, hr, hsv⟩

lemma run_action_stage_inv (sc : Std.Usize) (k : Nat) (hk : k < sc.val) (hstep : 2 * k ≤ Usize.max) :
    ∃ s : Std.Usize, run_action sc true (mkStep (2 * k) hstep) = .ok (.Ok (.Stage s)) ∧
      s.val = sc.val - 1 - k := by
  obtain ⟨r, hr, hspec⟩ := run_action_spec sc true (mkStep (2 * k) hstep)
  have hpos : sc.val ≠ 0 := by omega
  have hdiv : (2 * k) / 2 = k := by omega
  have hmod : (2 * k) % 2 = 0 := by omega
  simp only [mkStep_val, hpos, ↓reduceIte, hdiv, Nat.not_le.mpr hk, Bool.not_true, hmod] at hspec
  obtain ⟨s, rfl, hsv⟩ := hspec
  exact ⟨s, hr, hsv⟩

lemma run_action_move_inv (sc : Std.Usize) (k : Nat) (hk : k < sc.val) (hstep : 2 * k + 1 ≤ Usize.max) :
    ∃ t : Std.Usize, run_action sc true (mkStep (2 * k + 1) hstep) = .ok (.Ok (.Move t true)) ∧
      t.val = sc.val - 1 - k := by
  obtain ⟨r, hr, hspec⟩ := run_action_spec sc true (mkStep (2 * k + 1) hstep)
  have hpos : sc.val ≠ 0 := by omega
  have hdiv : (2 * k + 1) / 2 = k := by omega
  have hmod : (2 * k + 1) % 2 = 1 := by omega
  simp only [mkStep_val, hpos, ↓reduceIte, hdiv, Nat.not_le.mpr hk, Bool.not_true, hmod,
    show (1 : Nat) ≠ 0 by decide] at hspec
  obtain ⟨t, rfl, htv⟩ := hspec
  exact ⟨t, hr, htv⟩

/-! ## Gate-schedule decoders driven by `run_action` (`RouteWalk.route`) -/

def moveGate (overlap : Bool) (localMoves : List Nat) (i : Nat) (out : Bool) (site : Option Site) : Gate :=
  Gate.transition out (if overlap && !(localMoves.contains i) then site else none) (!(localMoves.contains i))

def initGates (overlap : Bool) (initial : Option Bool) (out : Bool) (site : Option Site) : List Gate :=
  initial.toList.map fun collective =>
    Gate.transition out (if overlap && collective then site else none) collective

/-- Loops `step ∈ [start .. start + count)` calling `run_action` (`same_type.rs::run_in_place`). -/
def runInPlaceLoop (sc : Std.Usize) (inverse : Bool) (initial : Option Bool) (localMoves : List Nat)
    (start count : Nat) (hfit : start + count ≤ Usize.max) : Result (List Gate) :=
  match count with
  | 0 => .ok []
  | k + 1 => do
    let act ← run_action sc inverse (mkStep start (by omega))
    let head ← match act with
      | .Ok (.Move tr _) =>
        if tr.val == 0 then .ok (initGates false initial false none)
        else .ok [moveGate false localMoves tr.val false none]
      | .Ok (.Stage _) => .ok [Gate.stage false false]
      | .Err _ => .fail .panic
    let tail ← runInPlaceLoop sc inverse initial localMoves (start + 1) k (by omega)
    .ok (head ++ tail)

def runInPlaceSchedule (sc : Std.Usize) (dir : ApiDir) (initial : Option Bool) (localMoves : List Nat)
    (hfit : 2 * sc.val ≤ Usize.max) : Result (List Gate) :=
  runInPlaceLoop sc (decide (dir = .inverse)) initial localMoves 0 (2 * sc.val) (by omega)

lemma runInPlaceLoop_fwd_pairs (sc : Std.Usize) (initial : Option Bool) (localMoves : List Nat)
    (start len : Nat) (hstart : 0 < start) (hle : start + len ≤ sc.val)
    (hfit : 2 * start + 2 * len ≤ Usize.max) :
    runInPlaceLoop sc false initial localMoves (2 * start) (2 * len) hfit =
      .ok (((List.range len).map (· + start)).flatMap fun i =>
        [moveGate false localMoves i false none, Gate.stage false false]) := by
  induction len generalizing start with
  | zero => simp [runInPlaceLoop]
  | succ m ih =>
    have hlt : start < sc.val := by omega
    obtain ⟨t, ht, htv⟩ := run_action_move_fwd sc start hlt (by omega)
    obtain ⟨s, hs, _⟩ := run_action_stage_fwd sc start hlt (by omega)
    have hne : (t.val == 0) = false := by simp [htv]; omega
    have hih := ih (start + 1) (by omega) (by omega) (by omega)
    rw [show runInPlaceLoop sc false initial localMoves (2 * start) (2 * (m + 1)) hfit =
        runInPlaceLoop sc false initial localMoves (2 * start) ((2 * m + 1) + 1) (by omega) from
      by congr 1]
    rw [runInPlaceLoop, ht, bind_ok]
    simp only [hne, Bool.false_eq_true, ↓reduceIte, bind_ok]
    rw [runInPlaceLoop, hs, bind_ok]
    dsimp only
    rw [bind_ok]
    rw [show runInPlaceLoop sc false initial localMoves (2 * start + 1 + 1) (2 * m) (by omega) =
        runInPlaceLoop sc false initial localMoves (2 * (start + 1)) (2 * m) (by omega) from rfl,
      hih, bind_ok, bind_ok]
    simp only [htv, List.range_succ_eq_map, List.map_cons, List.flatMap_cons, List.map_map,
      Function.comp_def, Nat.zero_add, List.cons_append, List.nil_append]
    have hmap : (List.range m).map (fun x => x + (start + 1)) =
        (List.range m).map (fun x => x.succ + start) := List.map_congr_left (fun x _ => by omega)
    rw [hmap]

lemma runInPlaceLoop_inv_tail (sc : Std.Usize) (initial : Option Bool) (localMoves : List Nat)
    (start len : Nat) (hlast : start + len + 1 = sc.val)
    (hfit : (2 * start + 1) + (2 * len + 1) ≤ Usize.max) :
    runInPlaceLoop sc true initial localMoves (2 * start + 1) (2 * len + 1) hfit =
      .ok ((((List.range len).map (fun j => sc.val - 1 - (start + j))).flatMap fun i =>
        [moveGate false localMoves i false none, Gate.stage false false]) ++
        initGates false initial false none) := by
  induction len generalizing start with
  | zero =>
    obtain ⟨tL, htL, htLv⟩ := run_action_move_inv sc start (by omega) (by omega)
    have hz : (tL.val == 0) = true := by simp [htLv]; omega
    rw [show runInPlaceLoop sc true initial localMoves (2 * start + 1) (2 * 0 + 1) hfit =
        runInPlaceLoop sc true initial localMoves (2 * start + 1) 1 (by omega) from rfl]
    rw [runInPlaceLoop, htL, bind_ok]
    simp only [hz, ↓reduceIte, bind_ok, runInPlaceLoop]
    simp
  | succ m ih =>
    have hlt : start < sc.val := by omega
    have hlt2 : start + 1 < sc.val := by omega
    obtain ⟨t, ht, htv⟩ := run_action_move_inv sc start hlt (by omega)
    obtain ⟨s, hs, _⟩ := run_action_stage_inv sc (start + 1) hlt2 (by omega)
    have hne : (t.val == 0) = false := by simp [htv]; omega
    have hih := ih (start + 1) (by omega) (by omega)
    rw [show runInPlaceLoop sc true initial localMoves (2 * start + 1) (2 * (m + 1) + 1) hfit =
        runInPlaceLoop sc true initial localMoves (2 * start + 1) ((2 * m + 1 + 1) + 1) (by omega) from
      by congr 1]
    rw [runInPlaceLoop, ht, bind_ok]
    simp only [hne, Bool.false_eq_true, ↓reduceIte, bind_ok]
    rw [runInPlaceLoop]
    rw [show mkStep (2 * start + 1 + 1) (by omega) = mkStep (2 * (start + 1)) (by omega) from rfl,
      hs, bind_ok]
    dsimp only
    rw [bind_ok]
    rw [show runInPlaceLoop sc true initial localMoves (2 * start + 1 + 1 + 1) (2 * m + 1) (by omega) =
        runInPlaceLoop sc true initial localMoves (2 * (start + 1) + 1) (2 * m + 1) (by omega) from rfl,
      hih, bind_ok, bind_ok]
    simp only [htv, List.range_succ_eq_map, List.map_cons, List.flatMap_cons, List.map_map,
      Function.comp_def, Nat.add_zero, List.cons_append, List.nil_append]
    have hmap : (List.range m).map (fun j => sc.val - 1 - (start + 1 + j)) =
        (List.range m).map (fun x => sc.val - 1 - (start + x.succ)) :=
      List.map_congr_left (fun x _ => by omega)
    rw [hmap]

/-- **`RouteWalk.route`** (`same_type.rs::MpiFftPlan::run_in_place`): stepping `run_action`
across `0 .. 2 * stage_count` emits the exact in-place gate list of `RouteWalk.route`. -/
theorem run_in_place_route_final (kind : Execution) (transitions : Nat) (directFinal : Bool)
    (dir : ApiDir) (initial : Option Bool) (localMoves : List Nat) (overlap : Bool)
    (stage_count : Std.Usize) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (dir = .inverse)) step = .ok (.Err .PreparationFailed)) ∧
    (stage_count.val = transitions + 1 →
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (dir = .inverse)) step = .ok (.Err .LengthMismatch)) ∧
      (∀ hfit : 2 * stage_count.val ≤ Usize.max,
        runInPlaceSchedule stage_count dir initial localMoves hfit =
          .ok (RouteWalk.route kind transitions directFinal dir true initial localMoves overlap))) := by
  refine ⟨fun h0 step => ?_, fun hlen => ⟨fun step hge => ?_, fun hfit => ?_⟩⟩
  · obtain ⟨r, hr, hs⟩ := run_action_spec stage_count (decide (dir = .inverse)) step
    rw [ite_eq_left h0] at hs; exact hs ▸ hr
  · obtain ⟨r, hr, hs⟩ := run_action_spec stage_count (decide (dir = .inverse)) step
    rw [ite_eq_right (by omega), ite_eq_left hge] at hs; exact hs ▸ hr
  · unfold runInPlaceSchedule RouteWalk.route
    cases dir with
    | forward =>
      have h0 : 0 < stage_count.val := by omega
      obtain ⟨t0, ht0, ht0v⟩ := run_action_move_fwd stage_count 0 h0 (by omega)
      obtain ⟨s0, hs0, _⟩ := run_action_stage_fwd stage_count 0 h0 (by omega)
      have htail := runInPlaceLoop_fwd_pairs stage_count initial localMoves 1 transitions
        (by omega) (by omega) (by omega)
      rw [show decide (ApiDir.forward = ApiDir.inverse) = false from rfl]
      rw [show runInPlaceLoop stage_count false initial localMoves 0 (2 * stage_count.val) (by omega) =
          runInPlaceLoop stage_count false initial localMoves 0 ((2 * transitions + 1) + 1) (by omega) from
        by congr 1; omega]
      rw [runInPlaceLoop, ht0, bind_ok]
      simp only [ht0v, beq_self_eq_true, ↓reduceIte, bind_ok]
      rw [runInPlaceLoop, hs0, bind_ok]
      dsimp only
      rw [bind_ok]
      rw [show runInPlaceLoop stage_count false initial localMoves (0 + 1 + 1) (2 * transitions) (by omega) =
          runInPlaceLoop stage_count false initial localMoves (2 * 1) (2 * transitions) (by omega) from rfl,
        htail, bind_ok, bind_ok]
      simp [initGates, moveGate, List.append_assoc]
    | inverse =>
      have h0 : 0 < stage_count.val := by omega
      obtain ⟨s0, hs0, _⟩ := run_action_stage_inv stage_count 0 h0 (by omega)
      have htail := runInPlaceLoop_inv_tail stage_count initial localMoves 0 transitions
        (by omega) (by omega)
      rw [show decide (ApiDir.inverse = ApiDir.inverse) = true from rfl]
      rw [show runInPlaceLoop stage_count true initial localMoves 0 (2 * stage_count.val) (by omega) =
          runInPlaceLoop stage_count true initial localMoves 0 ((2 * transitions + 1) + 1) (by omega) from
        by congr 1; omega]
      rw [runInPlaceLoop, hs0, bind_ok]
      dsimp only
      rw [bind_ok]
      rw [show runInPlaceLoop stage_count true initial localMoves (0 + 1) (2 * transitions + 1) (by omega) =
          runInPlaceLoop stage_count true initial localMoves (2 * 0 + 1) (2 * transitions + 1) (by omega) from rfl,
        htail, bind_ok]
      simp [initGates, moveGate, hlen]

/-- Forward tail loop (`unified.rs::UnifiedCore::run_forward_tail`), driven by `run_action`. -/
def forwardTailLoop (sc : Std.Usize) (directFinal overlap : Bool) (localMoves : List Nat)
    (start count : Nat) (hfit : 2 * (start + count) ≤ Usize.max) : Result (List Gate) :=
  match count with
  | 0 => .ok []
  | k + 1 => do
    let mAct ← run_action sc false (mkStep (2 * start) (by omega))
    let sAct ← run_action sc false (mkStep (2 * start + 1) (by omega))
    match mAct, sAct with
    | .Ok (.Move tr false), .Ok (.Stage next) =>
      let head :=
        if next.val == sc.val - 1 then
          [moveGate overlap localMoves tr.val directFinal (if directFinal then none else some .intermediate),
            Gate.stage false true]
        else
          [moveGate overlap localMoves tr.val false (some .intermediate), Gate.stage false false]
      let tail ← forwardTailLoop sc directFinal overlap localMoves (start + 1) k (by omega)
      .ok (head ++ tail)
    | _, _ => .fail .panic

lemma forwardTailLoop_eq (sc : Std.Usize) (directFinal overlap : Bool) (localMoves : List Nat)
    (start count : Nat) (hlast : start + count = sc.val) (hpos : 0 < count)
    (hfit : 2 * (start + count) ≤ Usize.max) :
    forwardTailLoop sc directFinal overlap localMoves start count hfit =
      .ok ((((List.range (count - 1)).map (· + start)).flatMap fun i =>
            [moveGate overlap localMoves i false (some .intermediate), Gate.stage false false]) ++
        [moveGate overlap localMoves (sc.val - 1) directFinal
            (if directFinal then none else some .intermediate),
          Gate.stage false true]) := by
  induction count generalizing start with
  | zero => omega
  | succ m ih =>
    have hlt : start < sc.val := by omega
    obtain ⟨t, ht, htv⟩ := run_action_move_fwd sc start hlt (by omega)
    obtain ⟨s, hs, hsv⟩ := run_action_stage_fwd sc start hlt (by omega)
    rw [forwardTailLoop, ht, bind_ok, hs, bind_ok]
    cases m with
    | zero =>
      have hEq : s.val = sc.val - 1 := by omega
      have htEq : t.val = sc.val - 1 := by omega
      simp [forwardTailLoop, hEq, htEq]
    | succ m' =>
      have hNe : (s.val == sc.val - 1) = false := by simp [hsv]; omega
      have hih := ih (start + 1) (by omega) (by omega) (by omega)
      simp only [hNe, Bool.false_eq_true, ↓reduceIte]
      rw [hih, bind_ok]
      simp only [htv, List.range_succ_eq_map, List.map_cons, List.flatMap_cons, List.map_map,
        Function.comp_def, Nat.zero_add, Nat.add_sub_cancel, List.cons_append, List.nil_append]
      have hmap : (List.range m').map (fun x => x + (start + 1)) =
          (List.range m').map (fun x => x.succ + start) := List.map_congr_left (fun x _ => by omega)
      rw [hmap]

lemma forwardTailLoop_zero (sc : Std.Usize) (directFinal overlap : Bool) (localMoves : List Nat)
    (start count : Nat) (h0 : count = 0) (hfit : 2 * (start + count) ≤ Usize.max) :
    forwardTailLoop sc directFinal overlap localMoves start count hfit = .ok [] := by
  subst h0; rfl

/-- Reverse out-of-place loop (`unified.rs::UnifiedCore::run_reverse_out_of_place`), driven by `run_action`. -/
def reverseOopLoop (sc : Std.Usize) (directFinal overlap : Bool) (initial : Option Bool)
    (localMoves : List Nat) (start count : Nat)
    (hfit : 2 * (start + count) + 1 ≤ Usize.max) : Result (List Gate) :=
  match count with
  | 0 => .ok []
  | k + 1 => do
    let mAct ← run_action sc true (mkStep (2 * start + 1) (by omega))
    let sAct ← run_action sc true (mkStep (2 * start + 2) (by omega))
    match mAct, sAct with
    | .Ok (.Move tr true), .Ok (.Stage _) =>
      let head :=
        if tr.val == 1 && directFinal && initial.isNone then
          [moveGate overlap localMoves tr.val true none, Gate.stage false true]
        else
          [moveGate overlap localMoves tr.val false (some .intermediate), Gate.stage false false]
      let tail ← reverseOopLoop sc directFinal overlap initial localMoves (start + 1) k (by omega)
      .ok (head ++ tail)
    | _, _ => .fail .panic

lemma reverseOopLoop_eq (sc : Std.Usize) (directFinal overlap : Bool) (initial : Option Bool)
    (localMoves : List Nat) (start count : Nat) (hlast : start + count = sc.val - 1) (hpos : 0 < count)
    (hfit : 2 * (start + count) + 1 ≤ Usize.max) :
    reverseOopLoop sc directFinal overlap initial localMoves start count hfit =
      .ok ((((List.range (count - 1)).map (fun j => sc.val - 1 - (start + j))).flatMap fun i =>
            [moveGate overlap localMoves i false (some .intermediate), Gate.stage false false]) ++
        (if directFinal && initial.isNone then
          [moveGate overlap localMoves 1 true none, Gate.stage false true]
        else
          [moveGate overlap localMoves 1 false (some .intermediate), Gate.stage false false])) := by
  induction count generalizing start with
  | zero => omega
  | succ m ih =>
    have hlt1 : start < sc.val := by omega
    have hlt2 : start + 1 < sc.val := by omega
    obtain ⟨t, ht, htv⟩ := run_action_move_inv sc start hlt1 (by omega)
    obtain ⟨s, hs, _⟩ := run_action_stage_inv sc (start + 1) hlt2 (by omega)
    rw [reverseOopLoop, ht, bind_ok]
    rw [show mkStep (2 * start + 2) (by omega) = mkStep (2 * (start + 1)) (by omega) from rfl, hs, bind_ok]
    cases m with
    | zero =>
      have ht1 : t.val = 1 := by omega
      simp [reverseOopLoop, ht1]
    | succ m' =>
      have hne : (t.val == 1) = false := by simp [htv]; omega
      have hih := ih (start + 1) (by omega) (by omega) (by omega)
      simp only [hne, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      rw [hih, bind_ok]
      simp only [htv, List.range_succ_eq_map, List.map_cons, List.flatMap_cons, List.map_map,
        Function.comp_def, Nat.add_zero, Nat.add_sub_cancel, List.cons_append, List.nil_append]
      have hmap : (List.range m').map (fun j => sc.val - 1 - (start + 1 + j)) =
          (List.range m').map (fun x => sc.val - 1 - (start + x.succ)) :=
        List.map_congr_left (fun x _ => by omega)
      rw [hmap]

lemma reverseOopLoop_zero (sc : Std.Usize) (directFinal overlap : Bool) (initial : Option Bool)
    (localMoves : List Nat) (start count : Nat) (h0 : count = 0)
    (hfit : 2 * (start + count) + 1 ≤ Usize.max) :
    reverseOopLoop sc directFinal overlap initial localMoves start count hfit = .ok [] := by
  subst h0; rfl

/-- Complete `run_reverse_out_of_place` schedule (`unified.rs`), driven by `run_action`. -/
def runReverseOopSchedule (sc : Std.Usize) (directFinal overlap : Bool) (initial : Option Bool)
    (localMoves : List Nat) (hfit : 2 * sc.val ≤ Usize.max) : Result (List Gate) := do
  let firstAct ← run_action sc true (mkStep 0 (by omega))
  match firstAct with
  | .Ok (.Stage _) =>
    if sc.val == 1 && initial.isNone then
      .ok [Gate.stage false true]
    else
      let mid ← reverseOopLoop sc directFinal overlap initial localMoves 0 (sc.val - 1)
        (by have := usize_max_pos; omega)
      let endAct ← run_action sc true (mkStep (2 * sc.val - 1) (by omega))
      match endAct with
      | .Ok (.Move tr true) =>
        if tr.val != 0 then .fail .panic
        else
          let tail :=
            if initial.isSome then initGates overlap initial true none
            else if directFinal && sc.val > 1 then []
            else [Gate.copyOut]
          .ok (Gate.stage true false :: (mid ++ tail))
      | _ => .fail .panic
  | _ => .fail .panic

lemma runReverseOopSchedule_eq (transitions : Nat) (directFinal overlap : Bool)
    (initial : Option Bool) (localMoves : List Nat) (sc : Std.Usize) (hlen : sc.val = transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) :
    runReverseOopSchedule sc directFinal overlap initial localMoves hfit =
      .ok (match transitions with
        | 0 => if initial.isNone then [Gate.stage false true]
          else Gate.stage true false :: initGates overlap initial true none
        | t + 1 => Gate.stage true false ::
            ((((List.range t).map (transitions - ·)).flatMap fun i =>
                [moveGate overlap localMoves i false (some .intermediate), Gate.stage false false]) ++
              if directFinal && initial.isNone then
                [moveGate overlap localMoves 1 true none, Gate.stage false true]
              else
                [moveGate overlap localMoves 1 false (some .intermediate), Gate.stage false false] ++
                  (if initial.isSome then initGates overlap initial true none else [Gate.copyOut]))) := by
  obtain ⟨s0, hs0, _⟩ := run_action_stage_inv sc 0 (by omega) (by omega)
  cases transitions with
  | zero =>
    unfold runReverseOopSchedule
    rw [hs0, bind_ok]
    cases initial with
    | none => simp [hlen]
    | some cl =>
      obtain ⟨t0, ht0, ht0v⟩ := run_action_move_inv sc 0 (by omega) (by omega)
      have h1 : (sc.val == 1 && (some cl).isNone) = false := by simp
      simp only [h1, Bool.false_eq_true, ↓reduceIte]
      have hzero := reverseOopLoop_zero sc directFinal overlap (some cl) localMoves 0 (sc.val - 1)
        (by omega) (by have := usize_max_pos; omega)
      rw [hzero, bind_ok]
      rw [show mkStep (2 * sc.val - 1) (by omega) = mkStep (2 * 0 + 1) (by omega) by
        congr 1; omega, ht0, bind_ok]
      have hz : t0.val = 0 := by omega
      simp [hz]
  | succ t =>
    unfold runReverseOopSchedule
    rw [hs0, bind_ok]
    have hne : (sc.val == 1) = false := by simp [hlen]
    have hloop := reverseOopLoop_eq sc directFinal overlap initial localMoves 0 (sc.val - 1)
      (by omega) (by omega) (by have := usize_max_pos; omega)
    obtain ⟨tEnd, htEnd, htEndv⟩ := run_action_move_inv sc (t + 1) (by omega) (by omega)
    simp only [hne, Bool.false_and, Bool.false_eq_true, ↓reduceIte, hloop, bind_ok]
    rw [show mkStep (2 * sc.val - 1) (by omega) = mkStep (2 * (t + 1) + 1) (by omega) by
      congr 1; omega, htEnd, bind_ok]
    have hz : tEnd.val = 0 := by omega
    cases initial <;> cases directFinal <;> simp [hz, hlen, List.append_assoc]

/-- Complete same-type `execute_into` schedule (`same_type.rs` + `unified.rs`). -/
def executeIntoSchedule (sc : Std.Usize) (directFinal overlap : Bool) (dir : ApiDir)
    (initial : Option Bool) (localMoves : List Nat) (hfit : 2 * sc.val ≤ Usize.max) :
    Result (List Gate) :=
  match dir with
  | .inverse => runReverseOopSchedule sc directFinal overlap initial localMoves hfit
  | .forward => do
    let m0 ← run_action sc false (mkStep 0 (by omega))
    let s0 ← run_action sc false (mkStep 1 (by have := usize_max_pos; omega))
    match m0, s0 with
    | .Ok (.Move tr0 false), .Ok (.Stage _) =>
      if tr0.val != 0 then .fail .panic
      else if sc.val == 1 && initial.isNone then
        .ok [Gate.stage false true]
      else
        let first := initGates overlap initial false (some .intermediate) ++ [Gate.stage false false]
        let tail ← forwardTailLoop sc directFinal overlap localMoves 1 (sc.val - 1)
          (by have := usize_max_ge; omega)
        let closing := if sc.val == 1 then [Gate.copyOut] else []
        .ok (first ++ tail ++ closing)
    | _, _ => .fail .panic

/-- **`RouteWalk.route`** (`same_type.rs::MpiFftPlan::execute_into`): driving `run_action`
through `execute_into` / `run_forward_tail` (forward) and `run_reverse_out_of_place` (inverse)
emits `RouteWalk.route .sameType ...` for every transition count, direction, initial move,
local-move set, overlap flag, and direct-final choice. -/
theorem execute_into_route_final (transitions : Nat) (directFinal : Bool) (dir : ApiDir)
    (initial : Option Bool) (localMoves : List Nat) (overlap : Bool) (stage_count : Std.Usize) :
    (stage_count.val = 0 → ∀ step : Std.Usize,
      run_action stage_count (decide (dir = .inverse)) step = .ok (.Err .PreparationFailed)) ∧
    (stage_count.val = transitions + 1 →
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (dir = .inverse)) step = .ok (.Err .LengthMismatch)) ∧
      (∀ hfit : 2 * stage_count.val ≤ Usize.max,
        executeIntoSchedule stage_count directFinal overlap dir initial localMoves hfit =
          .ok (RouteWalk.route .sameType transitions directFinal dir false initial localMoves overlap))) := by
  refine ⟨fun h0 step => ?_, fun hlen => ⟨fun step hge => ?_, fun hfit => ?_⟩⟩
  · obtain ⟨r, hr, hs⟩ := run_action_spec stage_count (decide (dir = .inverse)) step
    rw [ite_eq_left h0] at hs; exact hs ▸ hr
  · obtain ⟨r, hr, hs⟩ := run_action_spec stage_count (decide (dir = .inverse)) step
    rw [ite_eq_right (by omega), ite_eq_left hge] at hs; exact hs ▸ hr
  · cases dir with
    | inverse =>
      unfold executeIntoSchedule RouteWalk.route
      rw [runReverseOopSchedule_eq transitions directFinal overlap initial localMoves stage_count hlen hfit]
      cases transitions <;> simp [initGates, moveGate]
    | forward =>
      unfold executeIntoSchedule RouteWalk.route
      obtain ⟨t0, ht0, ht0v⟩ := run_action_move_fwd stage_count 0 (by omega) (by omega)
      obtain ⟨s0, hs0, _⟩ := run_action_stage_fwd stage_count 0 (by omega) (by omega)
      rw [ht0, bind_ok, hs0, bind_ok]
      cases transitions with
      | zero =>
        have hzero := forwardTailLoop_zero stage_count directFinal overlap localMoves 1 (stage_count.val - 1)
          (by omega) (by have := usize_max_ge; omega)
        cases initial with
        | none => simp [hlen, ht0v]
        | some cl =>
          simp only [ht0v, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, Option.isNone_some,
            Bool.and_false]
          rw [hzero, bind_ok]
          simp [hlen, initGates]
      | succ t =>
        have hne : (stage_count.val == 1) = false := by simp [hlen]
        have htail := forwardTailLoop_eq stage_count directFinal overlap localMoves 1 (stage_count.val - 1)
          (by omega) (by omega) (by have := usize_max_ge; omega)
        simp only [ht0v, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, hne, Bool.false_and,
          htail, bind_ok]
        simp [initGates, moveGate, List.append_assoc, hlen]

/-- Transverse C2R loop for `Orientation::R2c` inverse (`real.rs::UnifiedCore::run_c2r`). -/
def c2rR2cLoop (sc : Std.Usize) (overlap : Bool) (localMoves : List Nat) (boundary : Nat)
    (start count : Nat) (hfit : 2 * (start + count) + 1 ≤ Usize.max) : Result (List Gate) :=
  match count with
  | 0 => .ok []
  | k + 1 => do
    let mAct ← run_action sc true (mkStep (2 * start + 1) (by omega))
    let sAct ← run_action sc true (mkStep (2 * start + 2) (by omega))
    match mAct, sAct with
    | .Ok (.Move tr true), .Ok (.Stage next) =>
      let head :=
        if next.val != boundary then
          [moveGate overlap localMoves tr.val false (some .intermediate), Gate.stage false false]
        else
          [moveGate overlap localMoves tr.val false none]
      let tail ← c2rR2cLoop sc overlap localMoves boundary (start + 1) k (by omega)
      .ok (head ++ tail)
    | _, _ => .fail .panic

lemma c2rR2cLoop_eq (sc : Std.Usize) (overlap : Bool) (localMoves : List Nat)
    (start count : Nat) (hlast : start + count = sc.val - 1) (hpos : 0 < count)
    (hfit : 2 * (start + count) + 1 ≤ Usize.max) :
    c2rR2cLoop sc overlap localMoves 0 start count hfit =
      .ok ((((List.range (count - 1)).map (fun j => sc.val - 1 - (start + j))).flatMap fun i =>
            [moveGate overlap localMoves i false (some .intermediate), Gate.stage false false]) ++
        [moveGate overlap localMoves 1 false none]) := by
  induction count generalizing start with
  | zero => omega
  | succ m ih =>
    have hlt1 : start < sc.val := by omega
    have hlt2 : start + 1 < sc.val := by omega
    obtain ⟨t, ht, htv⟩ := run_action_move_inv sc start hlt1 (by omega)
    obtain ⟨s, hs, hsv⟩ := run_action_stage_inv sc (start + 1) hlt2 (by omega)
    rw [c2rR2cLoop, ht, bind_ok]
    rw [show mkStep (2 * start + 2) (by omega) = mkStep (2 * (start + 1)) (by omega) from rfl, hs, bind_ok]
    cases m with
    | zero =>
      have hs0 : s.val = 0 := by omega
      have ht1 : t.val = 1 := by omega
      simp [c2rR2cLoop, hs0, ht1]
    | succ m' =>
      have hsNe : (s.val != 0) = true := by simp [hsv]; omega
      have hih := ih (start + 1) (by omega) (by omega) (by omega)
      simp only [hsNe, ↓reduceIte]
      rw [hih, bind_ok]
      simp only [htv, List.range_succ_eq_map, List.map_cons, List.flatMap_cons, List.map_map,
        Function.comp_def, Nat.add_zero, Nat.add_sub_cancel, List.cons_append, List.nil_append]
      have hmap : (List.range m').map (fun j => sc.val - 1 - (start + 1 + j)) =
          (List.range m').map (fun x => sc.val - 1 - (start + x.succ)) :=
        List.map_congr_left (fun x _ => by omega)
      rw [hmap]

/-- Transverse C2R loop for `Orientation::C2r` forward (`real.rs::UnifiedCore::run_c2r`). -/
def c2rC2rLoop (sc : Std.Usize) (overlap : Bool) (initial : Option Bool) (localMoves : List Nat)
    (boundary start count : Nat) (hfit : 2 * (start + count) ≤ Usize.max) : Result (List Gate) :=
  match count with
  | 0 => .ok []
  | k + 1 => do
    let mAct ← run_action sc false (mkStep (2 * start) (by omega))
    let sAct ← run_action sc false (mkStep (2 * start + 1) (by omega))
    match mAct, sAct with
    | .Ok (.Move tr false), .Ok (.Stage st) =>
      let head :=
        if tr.val == 0 then
          let cl := initial.getD false
          if st.val != boundary then
            [Gate.transition false (if overlap && cl then some .intermediate else none) cl,
              Gate.stage false false]
          else [Gate.transition false none cl]
        else
          if st.val != boundary then
            [moveGate overlap localMoves tr.val false (some .intermediate), Gate.stage false false]
          else [moveGate overlap localMoves tr.val false none]
      let tail ← c2rC2rLoop sc overlap initial localMoves boundary (start + 1) k (by omega)
      .ok (head ++ tail)
    | _, _ => .fail .panic

lemma c2rC2rLoop_tail_eq (sc : Std.Usize) (overlap : Bool) (initial : Option Bool) (localMoves : List Nat)
    (start count : Nat) (hstart : 0 < start) (hlast : start + count = sc.val) (hpos : 0 < count)
    (hfit : 2 * (start + count) ≤ Usize.max) :
    c2rC2rLoop sc overlap initial localMoves (sc.val - 1) start count hfit =
      .ok ((((List.range (count - 1)).map (· + start)).flatMap fun i =>
            [moveGate overlap localMoves i false (some .intermediate), Gate.stage false false]) ++
        [moveGate overlap localMoves (sc.val - 1) false none]) := by
  induction count generalizing start with
  | zero => omega
  | succ m ih =>
    have hlt : start < sc.val := by omega
    obtain ⟨t, ht, htv⟩ := run_action_move_fwd sc start hlt (by omega)
    obtain ⟨s, hs, hsv⟩ := run_action_stage_fwd sc start hlt (by omega)
    have htNe : (t.val == 0) = false := by simp [htv]; omega
    rw [c2rC2rLoop, ht, bind_ok, hs, bind_ok]
    simp only [htNe, Bool.false_eq_true, ↓reduceIte]
    cases m with
    | zero =>
      have hsEq : s.val = sc.val - 1 := by omega
      have htEq : t.val = sc.val - 1 := by omega
      simp [c2rC2rLoop, hsEq, htEq]
    | succ m' =>
      have hsNe : (s.val != sc.val - 1) = true := by simp [hsv]; omega
      have hih := ih (start + 1) (by omega) (by omega) (by omega) (by omega)
      simp only [hsNe, ↓reduceIte]
      rw [hih, bind_ok]
      simp only [htv, List.range_succ_eq_map, List.map_cons, List.flatMap_cons, List.map_map,
        Function.comp_def, Nat.zero_add, Nat.add_sub_cancel, List.cons_append, List.nil_append]
      have hmap : (List.range m').map (fun x => x + (start + 1)) =
          (List.range m').map (fun x => x.succ + start) := List.map_congr_left (fun x _ => by omega)
      rw [hmap]

/-- Complete `real.rs::execute_real` schedule (`boundary_stage`, `fft_stage_op`, `run_action`). -/
def executeRealSchedule (orientation : FftRouteKernel.Orientation) (sc : Std.Usize)
    (directFinal overlap : Bool) (dir : ApiDir) (initial : Option Bool) (localMoves : List Nat)
    (hfit : 2 * sc.val ≤ Usize.max) : Result (List Gate) := do
  let bRes ← boundary_stage orientation sc
  match bRes with
  | .Err _ => .fail .panic
  | .Ok boundary =>
    let inverse := decide (dir = .inverse)
    let bOp ← fft_stage_op (some orientation) inverse true
    match bOp with
    | .RealToComplex =>
      match orientation with
      | .C2r => runReverseOopSchedule sc directFinal overlap initial localMoves hfit
      | .R2c =>
        let m0 ← run_action sc false (mkStep 0 (by omega))
        let s0 ← run_action sc false (mkStep 1 (by have := usize_max_pos; omega))
        match m0, s0 with
        | .Ok (.Move tr0 false), .Ok (.Stage _) =>
          if tr0.val != 0 then .fail .panic
          else
            let pre := initGates overlap initial false (some .staging)
            if sc.val == 1 then .ok (pre ++ [Gate.stage false true])
            else do
              let tail ← forwardTailLoop sc directFinal overlap localMoves 1 (sc.val - 1)
                (by have := usize_max_ge; omega)
              .ok (pre ++ (Gate.stage true false :: tail))
        | _, _ => .fail .panic
    | .ComplexToReal =>
      let before ← match orientation with
        | .R2c =>
          if sc.val > 1 then do
            let first ← run_action sc true (mkStep 0 (by omega))
            match first with
            | .Ok (.Stage _) =>
              let mid ← c2rR2cLoop sc overlap localMoves boundary.val 0 (sc.val - 1)
                (by have := usize_max_pos; omega)
              .ok (Gate.stage true false :: mid)
            | _ => .fail .panic
          else do
            let first ← run_action sc true (mkStep 0 (by omega))
            match first with
            | .Ok (.Stage st) => if st.val == boundary.val then .ok [] else .fail .panic
            | _ => .fail .panic
        | .C2r => c2rC2rLoop sc overlap initial localMoves boundary.val 0 sc.val (by omega)
      let after ← match orientation with
        | .R2c =>
          if initial.isSome then do
            let endAct ← run_action sc true (mkStep (2 * sc.val - 1) (by omega))
            match endAct with
            | .Ok (.Move tr true) =>
              if tr.val == 0 then .ok (Gate.stage true false :: initGates overlap initial true none)
              else .fail .panic
            | _ => .fail .panic
          else .ok [Gate.stage false true]
        | .C2r => .ok [Gate.stage false true]
      .ok (before ++ (Gate.check :: after))
    | _ => .fail .panic

/-- The execution class of a real plan given its orientation and call direction. -/
def realKind : FftRouteKernel.Orientation → ApiDir → Execution
  | .R2c, .forward | .C2r, .inverse => .realToComplex
  | .R2c, .inverse | .C2r, .forward => .complexToReal

/-- **`RouteWalk.route`** (`real.rs::execute_real`): `boundary_stage`, `fft_stage_op`, and
`run_action` emit the exact gate schedule of `RouteWalk.route` for both `rfftn` and `irfftn`
in both directions, including staged C2R `[check, stage true false, init true none]` and
single-stage direct C2R `[check, stage false true]`. -/
theorem execute_real_route_final (orientation : FftRouteKernel.Orientation) (transitions : Nat)
    (directFinal : Bool) (dir : ApiDir) (initial : Option Bool) (localMoves : List Nat)
    (overlap : Bool) (stage_count : Std.Usize) :
    (stage_count.val = 0 →
      boundary_stage orientation stage_count = .ok (.Err .PreparationFailed) ∧
      ∀ step : Std.Usize,
        run_action stage_count (decide (dir = .inverse)) step = .ok (.Err .PreparationFailed)) ∧
    (stage_count.val = transitions + 1 →
      (∃ b : Std.Usize, boundary_stage orientation stage_count = .ok (.Ok b) ∧
        b.val = match orientation with | .R2c => 0 | .C2r => transitions) ∧
      fft_stage_op (some orientation) (decide (dir = .inverse)) true =
        .ok (match realKind orientation dir with
          | .realToComplex => .RealToComplex
          | _ => .ComplexToReal) ∧
      (∀ step : Std.Usize, stage_count.val ≤ step.val / 2 →
        run_action stage_count (decide (dir = .inverse)) step = .ok (.Err .LengthMismatch)) ∧
      (∀ hfit : 2 * stage_count.val ≤ Usize.max,
        executeRealSchedule orientation stage_count directFinal overlap dir initial localMoves hfit =
          .ok (RouteWalk.route (realKind orientation dir) transitions directFinal dir false
            initial localMoves overlap))) := by
  refine ⟨fun h0 => ⟨?_, fun step => ?_⟩, fun hlen => ?_⟩
  · obtain ⟨r, hr, hs⟩ := boundary_stage_spec orientation stage_count
    rw [ite_eq_left h0] at hs; exact hs ▸ hr
  · obtain ⟨r, hr, hs⟩ := run_action_spec stage_count (decide (dir = .inverse)) step
    rw [ite_eq_left h0] at hs; exact hs ▸ hr
  · obtain ⟨rb, hrb, hrbs⟩ := boundary_stage_spec orientation stage_count
    rw [ite_eq_right (by omega)] at hrbs
    obtain ⟨b, rfl, hbv⟩ := hrbs
    have hbv' : b.val = (match (generalizing := false) orientation with | .R2c => 0 | .C2r => transitions) := by
      cases orientation <;> simp_all
    have hop : fft_stage_op (some orientation) (decide (dir = .inverse)) true =
        .ok (match realKind orientation dir with
          | .realToComplex => .RealToComplex
          | _ => .ComplexToReal) := by
      cases orientation <;> cases dir <;> simp [fft_stage_op_spec, realKind]
    refine ⟨⟨b, hrb, hbv'⟩, hop, fun step hge => ?_, fun hfit => ?_⟩
    · obtain ⟨r, hr, hs⟩ := run_action_spec stage_count (decide (dir = .inverse)) step
      rw [ite_eq_right (by omega), ite_eq_left hge] at hs; exact hs ▸ hr
    · unfold executeRealSchedule RouteWalk.route
      rw [hrb, bind_ok]
      dsimp only
      rw [hop, bind_ok]
      cases orientation with
      | R2c =>
        cases dir with
        | forward =>
          simp only [realKind]
          obtain ⟨t0, ht0, ht0v⟩ := run_action_move_fwd stage_count 0 (by omega) (by omega)
          obtain ⟨s0, hs0, _⟩ := run_action_stage_fwd stage_count 0 (by omega) (by omega)
          rw [ht0, bind_ok, hs0, bind_ok]
          cases transitions with
          | zero => simp [hlen, ht0v, initGates]
          | succ t =>
            have hne : (stage_count.val == 1) = false := by simp [hlen]
            have htail := forwardTailLoop_eq stage_count directFinal overlap localMoves 1 (stage_count.val - 1)
              (by omega) (by omega) (by have := usize_max_ge; omega)
            simp only [ht0v, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, hne, htail, bind_ok]
            simp [initGates, moveGate, hlen]
        | inverse =>
          simp only [realKind]
          obtain ⟨s0, hs0, hs0v⟩ := run_action_stage_inv stage_count 0 (by omega) (by omega)
          obtain ⟨tEnd, htEnd, htEndv⟩ := run_action_move_inv stage_count transitions (by omega) (by omega)
          cases transitions with
          | zero =>
            dsimp only at hbv'
            have hng : ¬ stage_count.val > 1 := by omega
            have hs0b : s0.val = b.val := by omega
            simp only [hng, ↓reduceIte, hs0, bind_ok, hs0b, beq_self_eq_true]
            cases initial with
            | none => simp
            | some cl =>
              simp only [Option.isSome_some, ↓reduceIte]
              rw [show mkStep (2 * stage_count.val - 1) (by omega) = mkStep (2 * 0 + 1) (by omega) by
                congr 1; omega, htEnd, bind_ok]
              have hz : tEnd.val = 0 := by omega
              simp [hz, initGates]
          | succ t =>
            have hgt : stage_count.val > 1 := by omega
            have hloop := c2rR2cLoop_eq stage_count overlap localMoves 0 (stage_count.val - 1)
              (by omega) (by omega) (by have := usize_max_pos; omega)
            simp only [hgt, ↓reduceIte, hs0, bind_ok]
            rw [show b.val = 0 from hbv', hloop, bind_ok]
            cases initial with
            | none =>
              simp [moveGate, hlen, List.append_assoc]
            | some cl =>
              simp only [Option.isSome_some, ↓reduceIte]
              rw [show mkStep (2 * stage_count.val - 1) (by omega) = mkStep (2 * (t + 1) + 1) (by omega) by
                congr 1; omega, htEnd, bind_ok]
              have hz : tEnd.val = 0 := by omega
              simp [hz, initGates, moveGate, hlen, List.append_assoc]
      | C2r =>
        cases dir with
        | inverse =>
          simp only [realKind]
          rw [runReverseOopSchedule_eq transitions directFinal overlap initial localMoves stage_count hlen hfit]
          cases transitions <;> simp [initGates, moveGate]
        | forward =>
          simp only [realKind]
          obtain ⟨t0, ht0, ht0v⟩ := run_action_move_fwd stage_count 0 (by omega) (by omega)
          obtain ⟨s0, hs0, hs0v⟩ := run_action_stage_fwd stage_count 0 (by omega) (by omega)
          cases transitions with
          | zero =>
            dsimp only at hbv'
            have hsb : s0.val = b.val := by omega
            have hloop : c2rC2rLoop stage_count overlap initial localMoves b.val 0 stage_count.val (by omega) =
                .ok [Gate.transition false none (initial.getD false)] := by
              have h1 : c2rC2rLoop stage_count overlap initial localMoves b.val 0 stage_count.val (by omega) =
                  c2rC2rLoop stage_count overlap initial localMoves b.val 0 1 (by omega) := by congr 1
              rw [h1, c2rC2rLoop, ht0, bind_ok, hs0, bind_ok]
              simp [c2rC2rLoop, ht0v, hsb]
            rw [hloop, bind_ok]
            simp [bind_ok]
          | succ t =>
            dsimp only at hbv'
            have htail := c2rC2rLoop_tail_eq stage_count overlap initial localMoves 1 (t + 1)
              (by omega) (by omega) (by omega) (by omega)
            have hloop : c2rC2rLoop stage_count overlap initial localMoves b.val 0 stage_count.val (by omega) =
                .ok (Gate.transition false (if overlap && initial.getD false then some .intermediate else none)
                    (initial.getD false) :: Gate.stage false false ::
                  ((((List.range t).map (· + 1)).flatMap fun i =>
                    [moveGate overlap localMoves i false (some .intermediate), Gate.stage false false]) ++
                  [moveGate overlap localMoves (t + 1) false none])) := by
              have hbeq : b.val = stage_count.val - 1 := by rw [hbv']; omega
              have h1 : c2rC2rLoop stage_count overlap initial localMoves b.val 0 stage_count.val (by omega) =
                  c2rC2rLoop stage_count overlap initial localMoves (stage_count.val - 1) 0 ((t + 1) + 1)
                    (by omega) := by
                rw [hbeq]; congr 1
              rw [h1, c2rC2rLoop, ht0, bind_ok, hs0, bind_ok]
              have hsNe' : (s0.val != stage_count.val - 1) = true := by simp [hs0v, hlen]
              simp only [ht0v, beq_self_eq_true, ↓reduceIte, hsNe', htail, bind_ok]
              simp [hlen]
            rw [hloop, bind_ok]
            simp [moveGate, List.append_assoc]

/-! ## Kernel-driven gate walk (`RouteWalk.{walk, Job.halt, Job.publish, Job.invoke}`) -/

/-- Valid layout target and label map used by committing stages (`write_stage_and_commit_layout`). -/
structure CommitEnv (n : Nat) where
  target : Fin n → Nat → Std.Usize
  registered : Fin n → Nat → Std.Usize
  key : Fin n → Nat → Nat → Nat
  valid : ∀ s p, (target s p).val < (registered s p).val
  label : ∀ s p, key s p (target s p).val = p

/-- Runs one gate list using the real extracted kernels:
- `.stage`: `stageViaKernel` (`stage_pending` + `commit_layout`) on every rank.
- `.transition`: checks layout agreement (`synced`), then transport error / overlapped callback panic.
- `.copyOut`: checks `stage_pending` on every rank before writing `dst`.
- `.check` / closing `[]`: runs `closing` (`plan_gate_word` + `plan_gate_passed` via `MpiSemantics`). -/
noncomputable def walkViaKernel (sem : MpiSemantics n) (env : CommitEnv n)
    (f : Faults n α) (overlapped : Bool) : Nat → List Gate → Acc n → Result (Halt n)
  | _, [], a => do
    let passed ← plan_gate_passed (minReply sem (fun s => (a.firstError s).isNone) 0)
    .ok (if passed then .success else .failed a.codes a.written)
  | p, .stage commit output :: gs, a => do
    let steps ← (List.finRange n).mapM fun s =>
      stageViaKernel (a.firstError s) (a.layout s) (a.written s) (f.stage s p)
        (env.target s p) (env.registered s p) (env.key s p) commit output
    let next : Acc n := {
      firstError := fun s => (steps.getD s.val (none, none, false)).1
      layout := fun s => (steps.getD s.val (none, none, false)).2.1
      written := fun s => (steps.getD s.val (none, none, false)).2.2 }
    walkViaKernel sem env f overlapped (p + 1) gs next
  | p, .transition out cb cl :: gs, a =>
    if a.synced then
      match (if cl then f.transition p else none) with
      | some codes => .ok (.failed codes a.written)
      | none =>
        match f.panicAt (overlapped && cl && cb.isSome) p with
        | some (o, _) => do
          let pending ← (List.finRange n).mapM fun s => stage_pending (a.firstError s)
          let output := match gs with | .stage _ o :: _ => o | _ => false
          .ok (.overlapPanic o (cb.getD .intermediate) fun s =>
            a.written s || (output && pending.getD s.val false))
        | none =>
          walkViaKernel sem env f overlapped (p + 1) gs
            { a with layout := fun _ => some p, written := fun s => a.written s || out }
    else .ok (.desync a.written)
  | p, .copyOut :: gs, a => do
    let pending ← (List.finRange n).mapM fun s => stage_pending (a.firstError s)
    walkViaKernel sem env f overlapped (p + 1) gs
      { a with written := fun s => a.written s || pending.getD s.val false }
  | p, .check :: gs, a => do
    let passed ← plan_gate_passed (minReply sem (fun s => (a.firstError s).isNone) 0)
    if !passed then .ok (.failed a.codes a.written)
    else walkViaKernel sem env f overlapped (p + 1) gs a

omit [NeZero n] in
lemma mapM_finRange {β : Type} (g : Fin n → Result β) (v : Fin n → β)
    (h : ∀ s, g s = .ok (v s)) : (List.finRange n).mapM g = .ok (List.ofFn v) := by
  rw [mapMEq (List.finRange n) g v (fun s _ => h s), List.ofFn_eq_map]

lemma walkViaKernel_eq (sem : MpiSemantics n) (env : CommitEnv n)
    (f : Faults n α) (overlapped : Bool) (p : Nat) (gs : List Gate) (a : Acc n) :
    walkViaKernel sem env f overlapped p gs a = .ok (RouteWalk.walk f overlapped p gs a) := by
  induction gs generalizing p a with
  | nil =>
    have hf := (failed_final sem a 0).2
    unfold walkViaKernel RouteWalk.walk
    rw [hf, bind_ok]
    cases a.failed <;> rfl
  | cons g gs ih =>
    cases g with
    | stage commit output =>
      have hstep (s : Fin n) := (stage_final sem a f s (env.target s p) (env.registered s p)
        (env.valid s p) (env.key s p) p (env.label s p) commit output).2.2.1
      unfold walkViaKernel RouteWalk.walk
      rw [mapM_finRange _ _ hstep, bind_ok]
      have hacc : ({
          firstError := fun s => ((List.ofFn fun t => ((a.stage f p commit output).firstError t,
            (a.stage f p commit output).layout t, (a.stage f p commit output).written t)).getD s.val
            (none, none, false)).1
          layout := fun s => ((List.ofFn fun t => ((a.stage f p commit output).firstError t,
            (a.stage f p commit output).layout t, (a.stage f p commit output).written t)).getD s.val
            (none, none, false)).2.1
          written := fun s => ((List.ofFn fun t => ((a.stage f p commit output).firstError t,
            (a.stage f p commit output).layout t, (a.stage f p commit output).written t)).getD s.val
            (none, none, false)).2.2 } : Acc n) = a.stage f p commit output := by
        cases h : a.stage f p commit output
        simp [List.getD]
      rw [hacc]
      exact ih (p + 1) _
    | transition out cb cl =>
      unfold walkViaKernel RouteWalk.walk
      by_cases hsync : a.synced = true
      · simp only [hsync, ↓reduceIte]
        cases htr : (if cl then f.transition p else none) with
        | some codes => rfl
        | none =>
          cases hp : f.panicAt (overlapped && cl && cb.isSome) p with
          | some o =>
            have hpend (s : Fin n) : stage_pending (a.firstError s) = .ok (a.firstError s).isNone := by
              cases a.firstError s <;> rfl
            dsimp only
            rw [mapM_finRange _ _ hpend, bind_ok]
            simp [List.getD]
            rfl
          | none => exact ih (p + 1) _
      · simp [hsync]
    | copyOut =>
      have hpend (s : Fin n) : stage_pending (a.firstError s) = .ok (a.firstError s).isNone := by
        cases a.firstError s <;> rfl
      unfold walkViaKernel RouteWalk.walk
      rw [mapM_finRange _ _ hpend, bind_ok]
      have hacc : ({ a with written := fun s => a.written s ||
          (List.ofFn fun t => (a.firstError t).isNone).getD s.val false } : Acc n) =
          { a with written := fun s => a.written s || (a.firstError s).isNone } := by
        simp [List.getD]
      rw [hacc]
      exact ih (p + 1) _
    | check =>
      have hf := (failed_final sem a 0).2
      unfold walkViaKernel RouteWalk.walk
      rw [hf, bind_ok]
      cases hfailed : a.failed with
      | true => rfl
      | false => exact ih (p + 1) a

/-- **`RouteWalk.walk`** (`unified.rs::execute_out_of_place`): kernel-driven gate execution
(`stage_pending`, `commit_layout`, `plan_gate_word`, `plan_gate_passed`, `MpiSemantics`)
computes `RouteWalk.walk` identically across every gate list and fault trace. -/
theorem walk_final (sem : MpiSemantics n) (env : CommitEnv n) (f : Faults n α)
    (overlapped : Bool) (p : Nat) (gs : List Gate) (a : Acc n) (r : Fin n) :
    (∀ s, stage_pending (a.firstError s) = .ok (a.firstError s).isNone ∧
      plan_gate_word (a.firstError s).isNone = .ok (flagWord (a.firstError s).isNone) ∧
      commit_layout (env.target s p) (env.registered s p) = .ok (.Ok (.Valid (env.target s p)))) ∧
    plan_gate_passed (minReply sem (fun s => (a.firstError s).isNone) r) = .ok (!a.failed) ∧
    walkViaKernel sem env f overlapped p gs a = .ok (RouteWalk.walk f overlapped p gs a) := by
  refine ⟨fun s => ?_, (failed_final sem a r).2, walkViaKernel_eq sem env f overlapped p gs a⟩
  have hstep := stage_final sem a f s (env.target s p) (env.registered s p) (env.valid s p)
    (env.key s p) p (env.label s p) true false
  exact ⟨hstep.1, gateWord _, hstep.2.1⟩

/-- Route schedule dispatched by `(j.run.inPlace, j.kind)` via `run_action`. -/
def jobRouteViaKernel (j : Job n α) (sc : Std.Usize) (hfit : 2 * sc.val ≤ Usize.max) :
    Result (List Gate) :=
  if j.run.inPlace then
    runInPlaceSchedule sc j.run.dir j.initial j.localMoves hfit
  else
    match j.kind with
    | .sameType => executeIntoSchedule sc j.directFinal j.run.overlap j.run.dir j.initial j.localMoves hfit
    | .realToComplex =>
      match j.run.dir with
      | .forward => executeRealSchedule .R2c sc j.directFinal j.run.overlap .forward j.initial j.localMoves hfit
      | .inverse => executeRealSchedule .C2r sc j.directFinal j.run.overlap .inverse j.initial j.localMoves hfit
    | .complexToReal =>
      match j.run.dir with
      | .forward => executeRealSchedule .C2r sc j.directFinal j.run.overlap .forward j.initial j.localMoves hfit
      | .inverse => executeRealSchedule .R2c sc j.directFinal j.run.overlap .inverse j.initial j.localMoves hfit

omit [NeZero n] in
lemma jobRouteViaKernel_eq (j : Job n α) (sc : Std.Usize) (hlen : sc.val = j.transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) :
    jobRouteViaKernel j sc hfit = .ok j.route := by
  unfold jobRouteViaKernel Job.route
  cases hip : j.run.inPlace with
  | true =>
    simpa [hip] using (run_in_place_route_final j.kind j.transitions j.directFinal j.run.dir
      j.initial j.localMoves j.run.overlap sc).2 hlen |>.2 hfit
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases hk : j.kind with
    | sameType =>
      exact (execute_into_route_final j.transitions j.directFinal j.run.dir
        j.initial j.localMoves j.run.overlap sc).2 hlen |>.2 hfit
    | realToComplex =>
      cases hd : j.run.dir with
      | forward =>
        simpa [realKind] using (execute_real_route_final .R2c j.transitions j.directFinal .forward
          j.initial j.localMoves j.run.overlap sc).2 hlen |>.2.2.2 hfit
      | inverse =>
        simpa [realKind] using (execute_real_route_final .C2r j.transitions j.directFinal .inverse
          j.initial j.localMoves j.run.overlap sc).2 hlen |>.2.2.2 hfit
    | complexToReal =>
      cases hd : j.run.dir with
      | forward =>
        simpa [realKind] using (execute_real_route_final .C2r j.transitions j.directFinal .forward
          j.initial j.localMoves j.run.overlap sc).2 hlen |>.2.2.2 hfit
      | inverse =>
        simpa [realKind] using (execute_real_route_final .R2c j.transitions j.directFinal .inverse
          j.initial j.localMoves j.run.overlap sc).2 hlen |>.2.2.2 hfit

/-- Executes a job from `StageOutcome::new` (`start_stage_error`) through `jobRouteViaKernel`
and `walkViaKernel`. -/
noncomputable def haltViaKernel (sem : MpiSemantics n) (env : CommitEnv n) (j : Job n α)
    (sc : Std.Usize) (hfit : 2 * sc.val ≤ Usize.max) : Result (Halt n) := do
  let init ← (List.finRange n).mapM fun _ => start_stage_error Nat
  let startAcc : Acc n := ⟨fun s => init.getD s.val none, fun _ => none, fun _ => false⟩
  let gs ← jobRouteViaKernel j sc hfit
  walkViaKernel sem env j.faults j.run.overlap 0 gs startAcc

lemma haltViaKernel_eq (sem : MpiSemantics n) (env : CommitEnv n) (j : Job n α)
    (sc : Std.Usize) (hlen : sc.val = j.transitions + 1) (hfit : 2 * sc.val ≤ Usize.max) :
    haltViaKernel sem env j sc hfit = .ok j.halt := by
  have hinit : (List.finRange n).mapM (fun _ => start_stage_error Nat) =
      .ok (List.ofFn fun _ : Fin n => (none : Option Nat)) :=
    mapM_finRange _ _ (fun _ => rfl)
  unfold haltViaKernel Job.halt
  rw [hinit, bind_ok, jobRouteViaKernel_eq j sc hlen hfit, bind_ok]
  have hstart : (⟨fun s => (List.ofFn fun _ : Fin n => (none : Option Nat)).getD s.val none,
      fun _ => none, fun _ => false⟩ : Acc n) = Acc.start := by
    simp [Acc.start, List.getD]
  rw [hstart]
  exact walkViaKernel_eq sem env j.faults j.run.overlap 0 j.route .start

/-- **`RouteWalk.Job.halt`** (`unified.rs::execute_out_of_place`): starting from
`start_stage_error`, stepping `run_action` through `walkViaKernel` (`stage_pending`,
`commit_layout`, `plan_gate_passed`, `MpiSemantics`) yields `j.halt`, which never desyncs. -/
theorem halt_final (sem : MpiSemantics n) (env : CommitEnv n) (j : Job n α)
    (sc : Std.Usize) (hlen : sc.val = j.transitions + 1) (hfit : 2 * sc.val ≤ Usize.max)
    (r : Fin n) :
    start_stage_error Nat = .ok ((Acc.start (n := n)).firstError r) ∧
    (∃ act, run_action sc (decide (j.run.dir = .inverse)) (mkStep 0 (by omega)) = .ok (.Ok act)) ∧
    stage_pending ((Acc.start (n := n)).firstError r) = .ok true ∧
    commit_layout (env.target r 0) (env.registered r 0) = .ok (.Ok (.Valid (env.target r 0))) ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true ∧
    haltViaKernel sem env j sc hfit = .ok j.halt ∧
    ∀ w, j.halt ≠ .desync w := by
  have hact : ∃ act, run_action sc (decide (j.run.dir = .inverse)) (mkStep 0 (by omega)) = .ok (.Ok act) := by
    cases j.run.dir with
    | forward =>
      obtain ⟨t, ht, _⟩ := run_action_move_fwd sc 0 (by omega) (by omega)
      exact ⟨.Move t false, ht⟩
    | inverse =>
      obtain ⟨s, hs, _⟩ := run_action_stage_inv sc 0 (by omega) (by omega)
      exact ⟨.Stage s, hs⟩
  have hstep := stage_final sem Acc.start j.faults r (env.target r 0) (env.registered r 0)
    (env.valid r 0) (env.key r 0) 0 (env.label r 0) true false
  refine ⟨rfl, hact, hstep.1, hstep.2.1, ?_, haltViaKernel_eq sem env j sc hlen hfit, halt_synced j⟩
  rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]
  simp [Acc.start]

/-- Closing publication after a route walk: agrees the final error accumulator via `MpiSemantics`
and commits the in-place carrier only when the closing MIN passes (`same_type.rs::execute_in_place`). -/
noncomputable def publishViaKernel (sem : MpiSemantics n) (j : Job n α)
    (x : Fin n → Member α) (ws : Fin n → Ws) (h : Halt n) : Result (Reply n α) :=
  match h with
  | .success => do
    let passed ← plan_gate_passed (minReply sem (fun _ => true) 0)
    if passed then .ok (j.publish x ws .success) else .fail .panic
  | .failed codes written => .ok (j.publish x ws (.failed codes written))
  | .desync written => .ok (j.publish x ws (.desync written))
  | .overlapPanic o site written => .ok (j.publish x ws (.overlapPanic o site written))

/-- **`RouteWalk.Job.publish`** (`same_type.rs::MpiFftPlan::execute_in_place`): the closing
scalar MIN (`plan_gate_word` + `plan_gate_passed` over `MpiSemantics`) commits `Completed`
(and flips an in-place carrier out of `Poisoned`) exclusively on `.success`, leaving the
carrier poisoned on every failure and poisoning the workspace on overlapped panic. -/
theorem publish_final (sem : MpiSemantics n) (j : Job n α)
    (x : Fin n → Member α) (ws : Fin n → Ws) (a : Acc n) (h : Halt n) (r : Fin n) :
    (∀ s, plan_gate_word (a.firstError s).isNone = .ok (flagWord (a.firstError s).isNone)) ∧
    plan_gate_passed (minReply sem (fun s => (a.firstError s).isNone) r) = .ok (!a.failed) ∧
    closing sem a.firstError r = .ok (if a.failed then .error (a.codes r) else .ok ()) ∧
    publishViaKernel sem j x ws h = .ok (j.publish x ws h) ∧
    (j.run.inPlace = true → match h with
      | .success => (j.publish x ws h).postStates x ws =
          (fun s => { x s with dst := j.expected s, carrier := .active j.run.dir.flip },
            fun s => (ws s).abs)
      | .failed _ _ | .desync _ =>
          ∀ s, (((j.publish x ws h).postStates x ws).1 s).carrier = .poisoned
      | .overlapPanic _ site _ =>
          ∀ s, (((j.publish x ws h).postStates x ws).1 s).carrier = .poisoned ∧
            ((j.publish x ws h).postStates x ws).2 s = ((ws s).poison site).abs) := by
  refine ⟨fun _ => gateWord _, (failed_final sem a r).2, (codes_final sem a r).2, ?_, ?_⟩
  · cases h with
    | success =>
      unfold publishViaKernel
      rw [collectiveMin sem _ 0 _ (minReply_wire sem _ 0)]
      simp
    | failed | desync | overlapPanic => rfl
  · intro hip
    cases h with
    | success =>
      simp [Job.publish, Reply.postStates, PencilSpec.Spec.Fft.DistributedFftExecution.Completed, hip]
    | failed | desync =>
      intro s; simp [Job.publish, Reply.postStates, failedMember, hip]
    | overlapPanic o site w =>
      intro s; simp [Job.publish, Reply.postStates, failedMember, hip]

/-- Full single-call invocation driven by `begin_run` (fused wire), `haltViaKernel`, and `publishViaKernel`. -/
noncomputable def invokeViaKernel (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (h : HeaderInputs p c) (validate preflight : Fin n → Option FftError)
    (j : Job n α) (x : Fin n → Member α) (ws : Fin n → Ws)
    (sc : Std.Usize) (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false) :
    Result (Reply n α) :=
  let calls := fun s => attach (p s) (c s)
  let j' := j.withEntry calls
  match runResultViaFused sem p c h validate preflight r single with
  | some _ =>
    if j'.static = false ∧ j'.descriptorAgreed = false then
      .ok (.rejected fun _ => .otherPreflight)
    else
      .ok (.rejected fun s => (preflight s).getD .otherPreflight)
  | none =>
    match j'.ipPanic with
    | some o => .ok (.unwound o)
    | none => do
      let halt ← haltViaKernel sem env j' sc hfit
      publishViaKernel sem j' x ws halt

/-- Core composition theorem for `Job.invoke` shared by out-of-place (`execute_out_of_place`)
and in-place (`execute_in_place`) entries, preserving F15 (built descriptor) and F18
(unknown execution provider rejection). -/
lemma invokeViaKernel_core (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (fields : Fin n → Local) (sc : Std.Usize) (hlen : sc.val = j.transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    let entryRes := runResultViaFused sem p c h validate preflight r single
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan ∧
      localAndEngine ((calls s).run j.run.plan) (x s) (owners s) (scratch s)
        (fields s) (c s).engine (raw s) (p s).backend = .ok (preflight s)) ∧
    ((((calls 0).run j.run.plan).inPlace = true → j.kind = .sameType) →
      (∀ s, (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace) →
      (∀ s, ¬ (raw s).unknown) →
      (specDescriptor calls = .agreed → validate r = none) →
      invokeViaKernel sem env p c h validate preflight j' x ws sc hfit r single =
        .ok (j'.invoke x ws)) ∧
    (specDescriptor calls = .agreed → validate r = none →
      (∀ s, localCheck ((calls s).run j.run.plan) (x s) (owners s) (scratch s) (fields s) = .ok none) →
      (∃ s, (raw s).unknown) →
      entryRes = some ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight) ∧
      (Reply.rejected (fun _ => (engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight) :
          Reply n α).postStates x ws = (x, fun s => (ws s).abs)) := by
  obtain ⟨h, preflight, hbuilds, -, hresEq, hpreMatch, hF18, -⟩ :=
    withEntry_final sem p c dim grid hn hm raw j x owners scratch fields r single
  refine ⟨h, preflight, hbuilds, ?_, ?_⟩
  · intro hkind hmode hknown hvalOk
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    have hstatic : j'.static = false := by
      unfold Job.static j' job Job.withEntry
      cases hip : ((calls 0).run j.run.plan).inPlace with
      | false => rfl
      | true => simp [hkind hip]
    have hj'with : j'.withEntry calls = j' := by
      cases j; rfl
    dsimp only [invokeViaKernel]
    change (match runResultViaFused sem p c h validate preflight r single with
      | some _ =>
        if (j'.withEntry calls).static = false ∧ (j'.withEntry calls).descriptorAgreed = false then
          Result.ok (Reply.rejected fun _ => .otherPreflight)
        else Result.ok (Reply.rejected fun s => (preflight s).getD .otherPreflight)
      | none =>
        match (j'.withEntry calls).ipPanic with
        | some o => Result.ok (Reply.unwound o)
        | none => do
          let halt ← haltViaKernel sem env (j'.withEntry calls) sc hfit
          publishViaKernel sem (j'.withEntry calls) x ws halt) = .ok (j'.invoke x ws)
    rw [hj'with]
    rw [hresEq]
    by_cases hdesc : specDescriptor (fun s => attach (p s) (c s)) = .mismatch
    · have hag : j'.descriptorAgreed = false := by
        have hne : standaloneEntryAt calls ≠ none := by
          intro hnone
          have hagr : specDescriptor calls = .agreed := by
            unfold standaloneEntryAt at hnone
            split_ifs at hnone with h1 h2 h3
            · simp [specDescriptor, h2, h3]
          rw [hagr] at hdesc; cases hdesc
        simp [j', job, Job.withEntry, hne]
      simp [hdesc, hstatic, hag, Job.invoke]
    · have hagrSpec : specDescriptor (fun s => attach (p s) (c s)) = .agreed := by
        unfold specDescriptor at hdesc ⊢
        split_ifs at hdesc ⊢ <;> simp_all
      have hval : (attach (p r) (c r)).validateErr = none := hvalOk hagrSpec
      have hpreEq : ∀ s, preflight s = j'.pre x ws s := fun s =>
        hpreMatch hagrSpec hval s hkind (hmode s) (hknown s)
      have hag : j'.descriptorAgreed = true := by
        have hplan : Agreed fun s => (attach (p s) (c s)).planWords := by
          by_contra bad; rw [specDescriptor, ite_eq_left bad] at hagrSpec; cases hagrSpec
        have hda : DescriptorAgrees (fun s => attach (p s) (c s)) := by
          by_contra bad; simp [specDescriptor, hplan, bad] at hagrSpec
        have hsing0 := RunEntrySingle.planAgrees_single (show (calls r).collection = false from single) hplan 0
        have hentry : standaloneEntryAt calls = none := by
          simp [standaloneEntryAt, calls, hsing0, hplan, hda]
        simp [j', job, Job.withEntry, hentry]
      simp only [hdesc, ↓reduceIte, hval]
      by_cases hall : ∀ s, preflight s = none
      · have hallPre : ∀ s, j'.pre x ws s = none := fun s => (hpreEq s).symm.trans (hall s)
        simp only [hall, forall_const, ↓reduceIte]
        unfold Job.invoke
        simp only [hag, Bool.true_eq_false, and_false, ↓reduceIte, hallPre, forall_const]
        cases hip : j'.ipPanic with
        | some o => rfl
        | none =>
          rw [haltViaKernel_eq sem env j' sc (by simpa [j', job, Job.withEntry] using hlen) hfit, bind_ok]
          cases hhalt : j'.halt with
          | success =>
            unfold publishViaKernel
            rw [collectiveMin sem _ 0 _ (minReply_wire sem _ 0)]
            simp
          | failed | desync | overlapPanic => rfl
      · have hnotPre : ¬ ∀ s, j'.pre x ws s = none := fun hAll =>
          hall (fun s => (hpreEq s).trans (hAll s))
        simp only [hall, ↓reduceIte, hag]
        unfold Job.invoke
        simp only [hag, Bool.true_eq_false, and_false, ↓reduceIte, hnotPre, hpreEq]
  · intro hdesc hval hloc hunk
    have heq := hF18 hdesc hval hloc hunk
    exact ⟨heq, rfl⟩

/-- **`RouteWalk.Job.invoke`** (`unified.rs::execute_out_of_place`): full out-of-place single
invocation (`execute_into` / `execute_real`) composing `begin_run` (`plan_header_words`,
`paired_word_agrees`), `StageOutcome::new` (`start_stage_error`), `run_action`,
`StageOutcome::stage` (`stage_pending`), `write_stage_and_commit_layout` (`commit_layout`),
and `StageOutcome::agree` (`plan_gate_passed`, `MpiSemantics`), including F15 and F18. -/
theorem invoke_out_of_place_final (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (fields : Fin n → Local) (sc : Std.Usize) (hlen : sc.val = j.transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false)
    (oop : (c 0).inPlace = false) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan ∧
      paired_word_agrees 0#u64 (~~~0#u64) = .ok true ∧
      start_stage_error Nat = .ok ((Acc.start (n := n)).firstError s) ∧
      stage_pending ((Acc.start (n := n)).firstError s) = .ok true ∧
      commit_layout (env.target s 0) (env.registered s 0) = .ok (.Ok (.Valid (env.target s 0)))) ∧
    (∃ act, run_action sc (decide (j'.run.dir = .inverse)) (mkStep 0 (by omega)) = .ok (.Ok act)) ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true ∧
    ((∀ s, (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace) →
      (∀ s, ¬ (raw s).unknown) →
      (specDescriptor calls = .agreed → validate r = none) →
      invokeViaKernel sem env p c h validate preflight j' x ws sc hfit r single =
        .ok (j'.invoke x ws) ∧ ∀ o, j'.invoke x ws ≠ .unwound o) ∧
    (specDescriptor calls = .agreed → validate r = none →
      (∀ s, localCheck ((calls s).run j.run.plan) (x s) (owners s) (scratch s) (fields s) = .ok none) →
      (∃ s, (raw s).unknown) →
      runResultViaFused sem p c h validate preflight r single =
        some ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight)) := by
  obtain ⟨h, preflight, hbuilds, hinv, hF18⟩ :=
    invokeViaKernel_core sem env p c dim grid hn hm raw j x owners scratch fields sc hlen hfit r single
  have hact : ∃ act, run_action sc (decide ((job (j.withEntry (fun s => attach (p s) (c s))) fields).run.dir = .inverse))
      (mkStep 0 (by omega)) = .ok (.Ok act) := by
    cases (job (j.withEntry (fun s => attach (p s) (c s))) fields).run.dir with
    | forward =>
      obtain ⟨t, ht, _⟩ := run_action_move_fwd sc 0 (by omega) (by omega)
      exact ⟨.Move t false, ht⟩
    | inverse =>
      obtain ⟨s, hs, _⟩ := run_action_stage_inv sc 0 (by omega) (by omega)
      exact ⟨.Stage s, hs⟩
  have hgate : plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]; simp [Acc.start]
  have hpair : paired_word_agrees 0#u64 (~~~0#u64) = .ok true := by
    unfold paired_word_agrees; simp [lift, bind_ok]; decide
  refine ⟨h, preflight, fun s => ?_, hact, hgate, ?_, fun h1 h2 h3 h4 => (hF18 h1 h2 h3 h4).1⟩
  · have hc := (stage_final sem Acc.start j.faults s (env.target s 0) (env.registered s 0)
      (env.valid s 0) (env.key s 0) 0 (env.label s 0) true false).2.1
    exact ⟨(hbuilds s).1, (hbuilds s).2.1, hpair, rfl, rfl, hc⟩
  · intro hmode hknown hval
    have hipFalse : ((attach (p 0) (c 0)).run j.run.plan).inPlace = false := oop
    have hmain := hinv (fun h => by rw [hipFalse] at h; cases h) hmode hknown hval
    refine ⟨hmain, fun o => ?_⟩
    unfold Job.invoke
    have hnip : (job (j.withEntry (fun s => attach (p s) (c s))) fields).ipPanic = none := by
      simp [Job.ipPanic, job, Job.withEntry, hipFalse]
    split_ifs <;> simp [hnip]
    cases (job (j.withEntry (fun s => attach (p s) (c s))) fields).halt <;> simp [Job.publish]

/-- **`RouteWalk.Job.invoke`** (`same_type.rs::MpiFftPlan::execute_in_place`): full in-place
single invocation composing `begin_run`, carrier poison transaction (including `ipPanic`
unwinding to `.unwound o`), `run_in_place`, and closing `StageOutcome::agree`, including F15/F18. -/
theorem invoke_in_place_final (sem : MpiSemantics n) (env : CommitEnv n)
    (p : (s : Fin n) → StoredPlan (N := N) (M := M) s) (c : Fin n → Invocation)
    (dim grid : Std.Usize) (hn : dim.val = N) (hm : grid.val = M)
    (raw : (s : Fin n) → EngineInput (c s).engine)
    (j : Job n α) (x : Fin n → Member α) (owners scratch : Fin n → Nat)
    (fields : Fin n → Local) (sc : Std.Usize) (hlen : sc.val = j.transitions + 1)
    (hfit : 2 * sc.val ≤ Usize.max) (r : Fin n) (single : (c r).collection = false)
    (_ip : (c 0).inPlace = true) (sameKind : j.kind = .sameType) :
    ∃ h : HeaderInputs p c, ∃ preflight : Fin n → Option FftError,
    let calls := fun s => attach (p s) (c s)
    let validate := fun s => (calls s).validateErr
    let j' := job (j.withEntry calls) fields
    let ws := fun s => (fields s).workspace (owners s) (scratch s)
    (∀ s, Header.build (calls s) (c s) dim grid (p s).length = .ok (h.output s) ∧
      plan_header_words (h.output s).operation dim grid (some (p s).length) = .ok (h.output s).plan ∧
      paired_word_agrees 0#u64 (~~~0#u64) = .ok true ∧
      start_stage_error Nat = .ok ((Acc.start (n := n)).firstError s) ∧
      stage_pending ((Acc.start (n := n)).firstError s) = .ok true) ∧
    (∃ act, run_action sc (decide (j'.run.dir = .inverse)) (mkStep 0 (by omega)) = .ok (.Ok act)) ∧
    plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true ∧
    ((∀ s, (fields s).inPlaceFlag = ((calls s).run j.run.plan).inPlace) →
      (∀ s, ¬ (raw s).unknown) →
      (specDescriptor calls = .agreed → validate r = none) →
      invokeViaKernel sem env p c h validate preflight j' x ws sc hfit r single =
        .ok (j'.invoke x ws)) ∧
    (specDescriptor calls = .agreed → validate r = none →
      (∀ s, localCheck ((calls s).run j.run.plan) (x s) (owners s) (scratch s) (fields s) = .ok none) →
      (∃ s, (raw s).unknown) →
      runResultViaFused sem p c h validate preflight r single =
        some ((engineError (c r).engine (raw r) (p r).provider).getD .otherPreflight)) := by
  obtain ⟨h, preflight, hbuilds, hinv, hF18⟩ :=
    invokeViaKernel_core sem env p c dim grid hn hm raw j x owners scratch fields sc hlen hfit r single
  have hact : ∃ act, run_action sc (decide ((job (j.withEntry (fun s => attach (p s) (c s))) fields).run.dir = .inverse))
      (mkStep 0 (by omega)) = .ok (.Ok act) := by
    cases (job (j.withEntry (fun s => attach (p s) (c s))) fields).run.dir with
    | forward =>
      obtain ⟨t, ht, _⟩ := run_action_move_fwd sc 0 (by omega) (by omega)
      exact ⟨.Move t false, ht⟩
    | inverse =>
      obtain ⟨s, hs, _⟩ := run_action_stage_inv sc 0 (by omega) (by omega)
      exact ⟨.Stage s, hs⟩
  have hgate : plan_gate_passed (minReply sem (fun s => ((Acc.start (n := n)).firstError s).isNone) r) = .ok true := by
    rw [collectiveMin sem _ r _ (minReply_wire sem _ r)]; simp [Acc.start]
  have hpair : paired_word_agrees 0#u64 (~~~0#u64) = .ok true := by
    unfold paired_word_agrees; simp [lift, bind_ok]; decide
  refine ⟨h, preflight, fun s => ⟨(hbuilds s).1, (hbuilds s).2.1, hpair, rfl, rfl⟩,
    hact, hgate, fun hmode hknown hval => hinv (fun _ => sameKind) hmode hknown hval,
    fun h1 h2 h3 h4 => (hF18 h1 h2 h3 h4).1⟩

end PencilSpec.Impl.RunRouteWalk
