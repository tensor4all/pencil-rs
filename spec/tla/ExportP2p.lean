import PencilSpec.Algorithm.P2pOverlap.Witnesses
import Lean.Data.Json

/-! Finite exploration for comparison with the pinned TLC graphs. The proof
model supplies both transitions and concrete observations. IDs are file-local. -/
open Lean PencilSpec.Algorithm.P2pOverlap.Model PencilSpec.Algorithm.P2pOverlap.Observation
open PencilSpec.Algorithm.P2pOverlap.Witnesses PencilSpec.Spec.P2pTransposeContract

variable {n : ℕ}

def vec (f : Fin n → Json) := Json.arr ((List.finRange n).map f).toArray

def bits (s : Finset (Fin n)) := vec fun i => toJson (decide (i ∈ s))

def actionName : Action n → String
  | .preflight => "CompletePreflightAllReduce"
  | .postRecv .. => "PostNextRecv"
  | .postSend .. => "PostNextSend"
  | .waitRecv .. => "WaitNextRecv"
  | .run .. => "RunCallback"
  | .waitSend .. => "WaitNextSend"
  | .status => "CompleteStatusAllReduce"
  | .terminated => "Terminated"

def phaseName : Pc → String
  | .enter => "EnterPreflightBarrier"
  | .postRecv => "PostRecvs"
  | .postSend => "PostSends"
  | .waitRecv => "WaitRecvs"
  | .run => "RunCallback"
  | .waitSend => "WaitSends"
  | .barrier => "EnterStatusBarrier"
  | .done => "Done"

def outcomeName : Outcome → String
  | .pending => "Pending"
  | .ok => "Ok"
  | .localPreflightErr => "LocalPreflightErr"
  | .peerPreflightErr => "PeerPreflightErr"
  | .localReserveErr => "LocalReserveErr"
  | .peerReserveErr => "PeerReserveErr"
  | .callbackErr => "CallbackErr"
  | .peerCallbackFailed => "PeerCallbackFailed"
  | .panic => "Panic"
  | .peerPanicked => "PeerPanicked"

def cbName : Option Callback → String
  | none => "None"
  | some .ok => "Ok"
  | some .err => "Err"
  | some .panic => "Panic"

def encode (p : Plan n) (m : Machine n) : Json :=
  let x := snapshot p m
  Json.arr #[toJson (match m with | .enter => true | _ => false), toJson (allDone m),
    vec (toJson ∘ p.preflight), vec (toJson ∘ (input p).reserve),
    vec (fun i => toJson (phaseName (x i).pc)),
    vec (fun i => bits (x i).req.postedRecv), vec (fun i => bits (x i).req.postedSend),
    vec (fun i => bits (x i).req.completedRecv), vec (fun i => bits (x i).req.completedSend),
    vec (fun i => toJson (cbName (x i).cb)), vec (fun i => toJson (x i).code),
    vec (fun i => toJson (outcomeName (x i).out))]

def emit (p : Plan n) (offset : Nat) : IO Nat := do
  let mut seen := (∅ : Std.HashMap String Nat).insert (encode p .enter).compress offset
  let mut queue := #[Machine.enter (n := n)]
  let mut i := 0
  while h : i < queue.size do
    let s := queue[i]
    IO.println (Json.arr #[toJson (offset + i), encode p s]).compress
    for (event, t) in successors p s do
      let key := (encode p t).compress
      let id := seen.getD key (offset + queue.size)
      unless seen.contains key do
        seen := seen.insert key id
        queue := queue.push t
      IO.println (Json.arr #[toJson (offset+i), toJson (actionName event), toJson id]).compress
    i := i + 1
  return offset + queue.size

def main (args : List String) : IO Unit := do
  let layout : Layout ← match args with
    | ["P2pOverlap3Ranks"] => pure .allPeers
    | ["P2pOverlap3RanksSkipSelf"] => pure .skipSelf
    | ["P2pOverlap3RanksIdleRank"] => pure .idleRank
    | ["P2pOverlap3RanksSparse"] => pure .sparse
    | _ => throw (IO.userError "expected a P2P configuration name")
  let mut offset := 0
  for mask in List.finRange 27 do
    offset ← emit (scenario layout mask) offset
