import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Lattice.Fold

/-! MPI behaviour as hypotheses (#445 section 6). `verify_lean.sh` admits no axiom beyond
`propext`, `Classical.choice` and `Quot.sound`, so every MPI fact a protocol refinement uses is a
field of `MpiSemantics`, and each composed `final` theorem takes it as an argument. -/
namespace PencilSpec.Algorithm.MpiSemantics

open Finset

/-- **MPI semantics** of one intracommunicator of `k` ranks, as hypotheses.

Collectives match in program order (MPI 4.1 §6.1): the `j`-th collective call of every rank on one
communicator is one instance. Each field below is what one matched instance delivers to rank `r`,
given the buffer `send s` that every rank `s` passed to it; the lane hypotheses state the result
when every rank passes the same count `n` (a call with unequal counts is erroneous, and the
protocols agree on counts before they depend on a result). A lane value is the integer that a
typed word denotes (`u32` and `u64` words as naturals, `i32` and `i64` words as integers), and MPI
compares lanes in that type's order, which is the order of `ℤ` on these values. Which ranks run
which call, the element type, the operator and the communicator are wrapper obligations recorded
per ledger row (`program-order`).

No rank fails and error codes are not modelled. Delivery and progress (every enabled completion
eventually happens, every rank eventually runs its next local step) are not fields: they are the
fairness of the Rust trace, used only by progress theorems. Later protocol PRs add the operations
they need (`Allgather`, `Bcast`, `Alltoall(v)`, typed floating-point `SUM`, point-to-point
matching, `Comm_dup`, `Cart_sub` coordinates). -/
structure _root_.PencilSpec.Algorithm.MpiSemantics (k : ℕ) [NeZero k] where
  /-- `MPI_Allreduce` with `MPI_MAX`: the words rank `r` receives. -/
  allreduceMax : (Fin k → List ℤ) → Fin k → List ℤ
  /-- `MPI_Allreduce` with `MPI_MIN`: the words rank `r` receives. -/
  allreduceMin : (Fin k → List ℤ) → Fin k → List ℤ
  /-- `MPI_Allgather`: the elements rank `r` receives when each rank sends a buffer of `α`. -/
  allgather : ∀ {α : Type}, (Fin k → List α) → Fin k → List α
  /-- Nonblocking point-to-point exchange of one tagged round on an intracommunicator of `k`
  ranks: given the payload `send s r` that rank `s` posts to rank `r` (`s ≠ r`), `p2pRecv send r s`
  is the payload rank `r` receives from rank `s` after its matching `MPI_Irecv` and `MPI_Wait`. -/
  p2pRecv : ∀ {α : Type}, (Fin k → Fin k → List α) → Fin k → Fin k → List α :=
    fun send r s => send s r
  /-- `MPI_Bcast` from `root`: the elements rank `r` receives when `root` broadcasts `buf root`. -/
  bcast : ∀ {α : Type}, Fin k → (Fin k → List α) → Fin k → List α :=
    fun root buf _ => buf root
  /-- Every rank receives `n` lanes, lane `i` being the maximum over the ranks of lane `i`. -/
  allreduceMax_lanes : ∀ (n : ℕ) (send : Fin k → List ℤ), (∀ s, (send s).length = n) →
    ∀ r, allreduceMax send r =
      List.ofFn fun i : Fin n => univ.sup' univ_nonempty fun s => (send s).getD i 0
  /-- Every rank receives `n` lanes, lane `i` being the minimum over the ranks of lane `i`. -/
  allreduceMin_lanes : ∀ (n : ℕ) (send : Fin k → List ℤ), (∀ s, (send s).length = n) →
    ∀ r, allreduceMin send r =
      List.ofFn fun i : Fin n => univ.inf' univ_nonempty fun s => (send s).getD i 0
  /-- When every rank sends `n` elements, every rank receives all ranks' buffers in rank order. -/
  allgather_concat : ∀ {α : Type} (n : ℕ) (send : Fin k → List α), (∀ s, (send s).length = n) →
    ∀ r, allgather send r = (List.ofFn send).flatten
  /-- When rank `s ≠ r` posts `MPI_Isend` of `send s r` to `r` and `r` posts a matching
  `MPI_Irecv` of equal length from `s` on the same tag and waits for completion, the received
  buffer equals `send s r` (MPI 4.1 §3.2, §3.4, §3.7). -/
  p2pRecv_match : ∀ {α : Type} (send : Fin k → Fin k → List α) (s r : Fin k),
    s ≠ r → p2pRecv send r s = send s r :=
    by intro _ _ _ _ _; rfl
  /-- When every rank supplies a buffer of length `n`, every rank receives `buf root`. -/
  bcast_root : ∀ {α : Type} (n : ℕ) (root : Fin k) (buf : Fin k → List α),
    (∀ s, (buf s).length = n) → ∀ r, bcast root buf r = buf root :=
    by intro _ _ _ _ _ _; rfl

/-- Single-element specialization of `allgather_concat`: when each rank sends one value, every
rank receives `List.ofFn send` in rank order. -/
lemma allgather_single {k : ℕ} [NeZero k] (sem : PencilSpec.Algorithm.MpiSemantics k)
    {α : Type} (send : Fin k → α) (r : Fin k) :
    sem.allgather (fun s => [send s]) r = List.ofFn send := by
  rw [sem.allgather_concat 1 (fun s => [send s]) (fun _ => rfl) r]
  have hmap : (List.ofFn fun s => [send s]) = (List.ofFn send).map (fun x => [x]) := by
    simp [List.map_ofFn, Function.comp_def]
  rw [hmap]
  induction List.ofFn send with
  | nil => rfl
  | cons x xs ih => simp [ih]

/-- The hypotheses are consistent: the lane-wise reductions and concatenation satisfy them. -/
example (k : ℕ) [NeZero k] : PencilSpec.Algorithm.MpiSemantics k where
  allreduceMax send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.sup' univ_nonempty fun s => (send s).getD i 0
  allreduceMin send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.inf' univ_nonempty fun s => (send s).getD i 0
  allgather send _ := (List.ofFn send).flatten
  p2pRecv send r s := send s r
  bcast root buf _ := buf root
  allreduceMax_lanes n send h _ := by obtain rfl := h 0; rfl
  allreduceMin_lanes n send h _ := by obtain rfl := h 0; rfl
  allgather_concat _ _ _ _ := rfl
  p2pRecv_match _ _ _ _ := rfl
  bcast_root _ _ _ _ _ := rfl

end PencilSpec.Algorithm.MpiSemantics
