import PencilSpec.Algorithm.CollectiveProtocol.Witnesses
import Lean.Data.Json

open Lean PencilSpec.Algorithm.CollectiveProtocol.Plan PencilSpec.Algorithm.CollectiveProtocol.Model
open PencilSpec.Algorithm.CollectiveProtocol.Observation PencilSpec.Algorithm.CollectiveProtocol.Witnesses

variable {n : ℕ} [NeZero n]

def vec (f : Fin n → Json) := Json.arr ((List.finRange n).map f).toArray

def bits (s : Finset (Fin n)) := vec fun i => toJson (decide (i ∈ s))

def actionName : Action n → String
  | .join => "Join"
  | .retry => "Retry"
  | .pack _ => "Pack"
  | .seed => "Seed"
  | .block => "Block"
  | .terminated => "Next"

def apiName : Api → String
  | .prepare => "prepare"
  | .apply => "apply"
  | .gather => "gather"
  | .sum => "sum"

def resultName : Result → String
  | .pending => "pending"
  | .ok => "ok"
  | .err => "err"
  | .allocErr => "allocErr"

def callJson : Option Call → Json
  | none => .arr #[]
  | some c =>
    let w := c.wire
    let count := w.count.map toJson |>.getD (toJson "per-peer")
    .arr #[toJson c.phase, .arr #[toJson w.kind, toJson w.op, toJson w.dtype, count, toJson w.context]]

def messageJson : Message n → Json
  | .seed s d => .arr #[.str "dup", toJson s.val, toJson d.val, .str "seed", toJson 1]
  | .payload s d k => .arr #[.str "dup", toJson s.val, toJson d.val, .str "payload", toJson k]

def encode (p : Inputs n) (s : Stage n) : Json :=
  let x := snapshot p s
  let counts := match observe p s 0 with
    | some c => if c.phase == "indices" || c.phase == "values" then
        vec fun i : Fin n => vec fun j : Fin n => toJson (transfer p x c.phase i j)
      else Json.arr #[]
    | none => Json.arr #[]
  let messages := match rendezvous p x with
    | none => Json.arr #[]
    | some (a,b) => Json.arr #[messageJson a, messageJson b]
  .arr #[toJson (scenario p && s == .check 0), toJson (finished p s), vec (toJson ∘ apiName ∘ p.api),
    .arr #[toJson p.fault, bits p.bad], toJson p.root.val, bits p.nonempty, toJson p.batches,
    vec (fun _ : Fin n => toJson x.pc), vec (toJson ∘ resultName ∘ x.outcome), toJson x.round,
    toJson x.rejected, bits x.packed, toJson x.wrote, toJson x.writes, toJson x.duplicated,
    toJson x.seedSent, bits x.payloads, toJson x.cursor,
    vec fun i => vec fun j => toJson (incoming x i j), vec (callJson ∘ observe p s), counts, messages]

def emit (cases : List (Inputs n)) : IO Unit := do
  let mut offset := 0
  for p in cases do
    unless scenario p do throw (IO.userError "invalid scenario")
    let mut queue := #[Stage.check (n := n) 0]
    let mut i := 0
    while h : i < queue.size do
      let s := queue[i]
      IO.println (Json.arr #[toJson (offset+i), encode p s]).compress
      for (action,t) in successors p s do
        let j := queue.idxOf t
        if j == queue.size then queue := queue.push t
        IO.println (Json.arr #[toJson (offset+i), toJson (actionName action), toJson (offset+j)]).compress
      i := i + 1
    offset := offset + queue.size

def main : List String → IO Unit
  | ["CollectiveGather1Rank"] => emit (gatherCases 1)
  | ["CollectiveGather3Ranks"] => emit (gatherCases 3)
  | ["CollectiveRemap3Ranks"] => emit remapCases
  | ["CollectiveCrossApi3Ranks"] => emit crossCases
  | _ => throw (IO.userError "expected a collective configuration name")
