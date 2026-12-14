import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Pi

/-! Blocking wire plans from `Impl/CollectiveProtocol.tla` at 1e8f11b.
The phase is an observation, not an MPI matching key. Descriptor lengths,
request counts and injected failures are the representative TLC scenarios. -/
namespace PencilSpec.Algorithm.CollectiveProtocol.Plan

inductive Api where
  | gather | prepare | apply | sum
  deriving DecidableEq, Repr

structure Wire where
  kind : String
  op : String
  dtype : String
  count : Option ℕ
  context : String := "cart"
  deriving DecidableEq, Repr

structure Call where
  phase : String
  wire : Wire
  deriving DecidableEq, Repr

def reduce (phase op dtype : String) (count : ℕ) : Call :=
  ⟨phase, ⟨"Allreduce", op, dtype, some count, "cart"⟩⟩

def gate (phase : String) := reduce phase "MIN" "i32" 1

def compareWords (phase dtype : String) (count : ℕ) :=
  [reduce phase "MIN" dtype count, reduce phase "MAX" dtype count]

def header := reduce "header" "MAX" "u64" 10

def descriptor := compareWords "chunk" "u64" 64 ++ compareWords "tail" "u64" 1

def layout := [gate "descriptorReady"] ++ compareWords "layout" "u32" 96 ++ [gate "globalCount"]

def values : Call := ⟨"values", ⟨"Alltoallv", "-", "T", none, "cart"⟩⟩

def trace (a : Api) (fault : String) : List Call := header :: match a with
  | .gather => layout ++ [gate "root"] ++
      if fault = "zst" then [gate "zst"] else
      [gate "metadata", gate "count", reduce "maximum" "MAX" "u64" 1,
       reduce "first" "MIN" "u64" 1, gate "allocation",
       ⟨"duplicate", ⟨"Comm_dup", "-", "-", some 0, "cart"⟩⟩]
  | .sum => layout ++ [gate "localSum", gate "partials",
      ⟨"partialsExchange", ⟨"Allgather", "-", "i32", some 1, "cart"⟩⟩]
  | .prepare => compareWords "signWords" "u64" 3 ++
      [gate "signs", gate "topology", gate "shape", gate "gridWidth"] ++
      compareWords "grid" "u64" 2 ++ compareWords "size" "u64" 1 ++ [gate "shapeWidth"] ++
      compareWords "extents" "u64" 3 ++ [gate "descriptorLength", gate "lengthWord"] ++
      compareWords "length" "u64" 1 ++ [gate "buildDescriptor"] ++ descriptor ++
      [gate "routes", gate "peerCounts", ⟨"counts", ⟨"Alltoall", "-", "Count", some 1, "cart"⟩⟩,
       gate "receiveLayout", gate "requests", ⟨"indices", ⟨"Alltoallv", "-", "u64", none, "cart"⟩⟩,
       gate "offsets", gate "payloadLayout", gate "buffers", gate "datatype"]
  | .apply => descriptor ++ [gate "views", values]

def key : Api → ℕ × ℕ
  | .gather => (4, 0x4152000b)
  | .sum => (4, 0x41520001)
  | .prepare => (2, 0x3601)
  | .apply => (2, 0x3602)

theorem key_injective : Function.Injective key := by
  intro a b
  cases a <;> cases b <;> decide

/-- Faults are observed at the final agreement for the failed stage. In
particular, a mismatch in the first descriptor chunk does not shorten the plan. -/
def fails (a : Api) (fault : String) (c : Call) : Bool :=
  if fault = "chunk" || (fault = "zst" && a != .gather) then
    c.phase == "tail" && c.wire.op == "MAX"
  else if fault = "divergence" || fault = "mixedFailure" then c.phase == "allocation"
  else c.phase == fault && (c.wire.op == "MAX" || c.wire.dtype == "i32")

def faultNames (a : Api) : List String :=
  let excluded := ["counts", "indices", "values", "maximum", "first", "duplicate",
                   "partialsExchange", "header"]
  let checks := ((trace a "none").map Call.phase).filter (fun f => !excluded.contains f)
  checks.eraseDups ++ match a with
    | .gather => ["divergence", "mixedFailure", "zst"]
    | .prepare => ["zst"]
    | _ => []

def firstFailure (a : Api) (fault : String) :=
  (trace a fault).findIdx (fails a fault)

theorem detects (a : Api) (f : String) (hf : f ∈ faultNames a) :
    firstFailure a f < (trace a f).length := by
  have check : (faultNames a).all (fun name =>
      decide (firstFailure a name < (trace a name).length)) = true := by
    cases a <;> decide +kernel
  exact of_decide_eq_true (List.all_eq_true.mp check f hf)

theorem no_fault (a : Api) : firstFailure a "none" = (trace a "none").length := by
  cases a <;> decide

structure Inputs (n : ℕ) where
  api : Fin n → Api
  fault : String
  bad : Finset (Fin n)
  root : Fin n
  nonempty : Finset (Fin n)
  batches : ℕ

variable {n : ℕ} [NeZero n] (p : Inputs n)

def mixed : Bool := decide (∃ i, p.api i ≠ p.api 0)

def mismatch : Bool := decide (∃ i, key (p.api i) ≠ key (p.api 0))

theorem mismatch_eq : mismatch p = mixed p := by
  simp [mismatch, mixed, key_injective.eq_iff]

def properOnly := ["signWords", "grid", "size", "extents", "length", "chunk", "tail", "layout"]

def allowedFault : Bool :=
  if p.fault = "none" then p.bad == ∅ else
    (faultNames (p.api 0)).contains p.fault && p.bad != ∅ &&
    (p.fault != "zst" || p.bad == Finset.univ) &&
    (!properOnly.contains p.fault || p.bad != Finset.univ)

def scenario : Bool :=
  if mixed p then p.fault == "none" && p.bad == ∅ && p.root == 0 && p.nonempty == ∅ && p.batches == 1
  else allowedFault p && match p.api 0 with
    | .gather => p.batches == 1 && (p.fault != "allocation" || p.bad == {p.root}) &&
        (p.fault != "mixedFailure" || decide (p.root ∉ p.bad))
    | .prepare | .apply => (p.batches == 0 || p.batches == 2) && p.root == 0 && p.nonempty == ∅
    | .sum => false

def failed : Bool := decide (firstFailure (p.api 0) p.fault < (trace (p.api 0) p.fault).length)

theorem failure_iff (valid : scenario p = true) : failed p = true ↔ p.fault ≠ "none" := by
  by_cases h : p.fault = "none"
  · simp [failed, h, no_fault]
  have hf : p.fault ∈ faultNames (p.api 0) := by
    unfold scenario at valid
    split at valid
    · simp [h] at valid
    · have he := (Bool.and_eq_true_iff.mp valid).1
      simp [allowedFault, h] at he
      grind
  simp [failed, detects _ _ hf, h]

theorem cross_clean (valid : scenario p = true) (mix : mixed p = true) : p.fault = "none" := by
  simp [scenario, mix] at valid
  exact valid.1.1.1.1

end PencilSpec.Algorithm.CollectiveProtocol.Plan
