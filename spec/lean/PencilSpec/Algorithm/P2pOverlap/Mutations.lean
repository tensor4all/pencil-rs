import PencilSpec.Algorithm.P2pOverlap.Witnesses

/-! Counterexample prefixes for the six P2P edits in `verify_tla.sh` at 1e8f11b.
The raw rows keep control, requests, and status separate on faulty transitions. -/
namespace PencilSpec.Algorithm.P2pOverlap.Mutations

open PencilSpec.Spec.Protocol PencilSpec.Spec.P2pTransposeContract
open PencilSpec.Algorithm.P2pOverlap.Model PencilSpec.Algorithm.P2pOverlap.Observation
open PencilSpec.Algorithm.P2pOverlap.Safety PencilSpec.Algorithm.P2pOverlap.Witnesses

inductive Fault where
  | m5 | m6 | m7 | m7b | m8 | m9
  deriving DecidableEq

private def failed : Plan 3 := { full with preflight := fun _ => false, reserved := fun _ => false }

def plan : Fault → Plan 3
  | .m5 | .m8 | .m9 => failed
  | _ => full

def onFailure (m : Fault) : Snapshot 3 := fun i =>
  let x := snapshot failed .rejected i
  match m with
  | .m5 => { x with pc := .postRecv }
  | .m8 => { x with req := { x.req with completedRecv := incoming failed i } }
  | .m9 => { x with out := .pending }
  | _ => x

private def jump (x : Snapshot 3) (i : Fin 3) (target : Pc) : Snapshot 3 :=
  Function.update x i { x i with pc := target }

private def run (x : Snapshot 3) (i : Fin 3) (o : Callback) (m : Fault) : Snapshot 3 :=
  Function.update x i { x i with
    pc := if m = .m7 then .barrier else .waitSend
    cb := some o
    code := status o }

/-- Restrict the unchanged prefix to posts, plus real receive completions for
M7 and M7b. M6 can never take a normal receive completion. -/
inductive Edge (m : Fault) : Snapshot 3 → Snapshot 3 → Prop where
  | abort (h : m = .m5 ∨ m = .m8 ∨ m = .m9) :
      Edge m (snapshot failed .enter) (onFailure m)
  | unchanged {s t : Machine 3} (h : m = .m6 ∨ m = .m7 ∨ m = .m7b)
      (event : Action 3) (allowed : early (m != .m6) event = true)
      (move : (event, t) ∈ successors full s) : Edge m (snapshot full s) (snapshot full t)
  | skip {x : Snapshot 3} (i : Fin 3) (h : m = .m6) (atWait : (x i).pc = .waitRecv) :
      Edge m x (jump x i .run)
  | earlyWait {x : Snapshot 3} (i : Fin 3) (h : m = .m7 ∨ m = .m7b)
      (atWait : (x i).pc = .waitRecv) (all : (x i).req.completedRecv = incoming full i) :
      Edge m x (jump x i .waitSend)
  | drain {x : Snapshot 3} (i : Fin 3) (h : m = .m7 ∨ (m = .m7b ∧ (x i).cb ≠ none))
      (atWait : (x i).pc = .waitSend)
      (left : Finset (Fin 3)) (rem : left = outgoing full i \ (x i).req.completedSend)
      (ne : left.Nonempty) (ready : i ∈ (x (sendPeer i left ne)).req.completedRecv) :
      Edge m x (Function.update x i { x i with req := { (x i).req with
        completedSend := insert (sendPeer i left ne) (x i).req.completedSend } })
  | toCallback {x : Snapshot 3} (i : Fin 3) (atWait : (x i).pc = .waitSend)
      (h : (m = .m7 ∧ (x i).req.completedSend = outgoing full i) ∨
        (m = .m7b ∧ (x i).cb = none)) : Edge m x (jump x i .run)
  | toBarrier {x : Snapshot 3} (i : Fin 3) (h : m = .m7b) (atWait : (x i).pc = .waitSend)
      (ran : (x i).cb ≠ none) (all : (x i).req.completedSend = outgoing full i) :
      Edge m x (jump x i .barrier)
  | callback {x : Snapshot 3} (i : Fin 3) (o : Callback) (atRun : (x i).pc = .run) :
      Edge m x (run x i o m)

def Violated (m : Fault) : Prop :=
  ∃ x y, Relation.ReflTransGen (Edge m) (snapshot (plan m) .enter) x ∧ Edge m x y ∧
    ¬ (contract (input (plan m))).Allowed (project (plan m) x) (project (plan m) y)

private theorem reject_only {x y : State 3}
    (h : (contract (input failed)).Allowed x y) :
    x = y ∨ y = finish x (abortOutcome failed) := by
  have bad : ¬ Admitted (input failed) := fun ok => by have := (ok 0).1; contradiction
  rcases h with step | same
  · change Step _ _ _ at step
    cases step with
    | abort => right; rw [funext (preflight_precedence failed)]
    | _ => contradiction
  · exact Or.inl same

private theorem failure_bug (m : Fault) (h : m = .m5 ∨ m = .m8 ∨ m = .m9)
    (bad : let s := project failed (snapshot failed .enter)
           let t := project failed (onFailure m)
           s.rank 0 ≠ t.rank 0 ∧ t.rank 0 ≠ (finish s (abortOutcome failed)).rank 0) : Violated m := by
  have hp : plan m = failed := by rcases h with rfl | rfl | rfl <;> rfl
  unfold Violated
  rw [hp]
  refine ⟨_, _, .refl, .abort h, fun step => ?_⟩
  rcases reject_only step with same | abort
  · exact bad.1 (congrArg (fun s => s.rank 0) same)
  · exact bad.2 (congrArg (fun s => s.rank 0) abort)

theorem m5 : Violated .m5 := failure_bug _ (by decide) (by decide)
theorem m8 : Violated .m8 := failure_bug _ (by decide) (by decide)
theorem m9 : Violated .m9 := failure_bug _ (by decide) (by decide)

private theorem before {m : Fault} (h : m = .m6 ∨ m = .m7 ∨ m = .m7b)
    {s : Machine 3} (path : PrefixPath (m != .m6) s) :
    Relation.ReflTransGen (Edge m) (snapshot full .enter) (snapshot full s) := by
  unfold PrefixPath at path
  induction path with
  | refl => exact .refl
  | tail _ step ih =>
    obtain ⟨event, allowed, move⟩ := step
    exact ih.tail (.unchanged h event allowed move)

private theorem order {x y : State 3} (h : (contract (input full)).Allowed x y)
    (fresh : (x.rank 0).cbDone = false) (idle : (x.rank 0).waiting = false) :
    ((y.rank 0).cbDone = true → (x.rank 0).recvDone = true) ∧
    ((y.rank 0).waiting = true → (y.rank 0).cbDone = true) := by
  rcases h with step | rfl
  · change Step _ _ _ at step
    cases step <;> simp [finish, change, Function.update_apply, fresh, idle] <;>
      split <;> simp_all
  · simp [fresh, idle]

theorem m6_first_stutters :
    let a := snapshot full (.active (allAt (.waitRecv Finset.univ)))
    project full a = project full (jump a 0 .run) := by
  intro a
  unfold project
  congr 1
  apply funext
  decide +revert

/-- M6 first skips the wait (an abstract stutter). Only the next callback
violates the contract. Its starting state is unreachable in the correct model. -/
theorem m6 : Violated .m6 := by
  let a := snapshot full (.active (allAt (.waitRecv Finset.univ)))
  have pre : Relation.ReflTransGen (Edge .m6) (snapshot full .enter) a :=
    before (by decide) (posts false)
  have first : Edge .m6 a (jump a 0 .run) := .skip 0 rfl rfl
  refine ⟨_, _, pre.tail first, .callback 0 .ok (by decide), fun step => ?_⟩
  have ready := (order step (by decide) (by decide)).1 (by decide)
  exact (by decide : ((project full (jump a 0 .run)).rank 0).recvDone ≠ true) ready

private theorem early_wait (m : Fault) (h : m = .m7 ∨ m = .m7b) : Violated m := by
  have hp : plan m = full := by rcases h with rfl | rfl <;> rfl
  have recv : (m != .m6) = true := by rcases h with rfl | rfl <;> rfl
  let a := snapshot full (.active (allAt (.waitRecv ∅)))
  have pre : Relation.ReflTransGen (Edge m) (snapshot full .enter) a :=
    before (Or.inr h) (by rw [recv]; exact receives)
  unfold Violated
  rw [hp]
  refine ⟨_, _, pre, .earlyWait 0 h rfl (by decide), fun step => ?_⟩
  have ran := (order step (by decide) (by decide)).2 (by decide)
  exact (by decide : ((project full (jump a 0 .waitSend)).rank 0).cbDone ≠ true) ran

theorem callback_routes (x : Snapshot 3) (i : Fin 3) (o : Callback) :
    (run x i o .m7 i).pc = .barrier ∧ (run x i o .m7b i).pc = .waitSend ∧
    (run x i o .m7b i).req = (x i).req := by
  simp [run]

theorem m7 : Violated .m7 := early_wait _ (Or.inl rfl)
theorem m7b : Violated .m7b := early_wait _ (Or.inr rfl)

end PencilSpec.Algorithm.P2pOverlap.Mutations
