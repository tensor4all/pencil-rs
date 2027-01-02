import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Pi

/-! Blocking wire plans from `Impl/CollectiveProtocol.tla` at 1e8f11b, parameterized by the actual
word counts, chunk size and scalar path of one run. -/
namespace PencilSpec.Algorithm.Array.CollectiveProtocol.Plan

inductive Api where
  | gather | prepare | apply | sum
  deriving DecidableEq, Repr

/-- The scalar path of a sum: checked integer partials gathered by `Allgather`, or a typed
floating-point/complex `SUM` followed by the six-word flag `MAX`. -/
inductive Scalar where
  | int (dtype : String)
  | float (dtype : String)
  | complex (dtype : String)
  deriving DecidableEq, Repr

/-- Actual descriptor word counts, chunk size and scalar path. The defaults are the representative
run used by the witness modules. -/
structure WireShape where
  chunk : ℕ := 64
  /-- Words in a `prepare_layout` descriptor; its `u32` payload has `2 * layoutWords` halves. -/
  layoutWords : ℕ := 48
  /-- Words in a spatial-remap descriptor (`RemapCall.words`). -/
  descriptorWords : ℕ := 65
  /-- `N`: the sign words and the global-shape words of a spatial remap. -/
  n : ℕ := 3
  /-- `M`: the process-grid words of a spatial remap. -/
  m : ℕ := 2
  scalar : Scalar := .int "i32"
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

/-- `preflight::agree_words` over `len` words of `dtype`: one MIN and one MAX per
`chunk` words. Every chunk but the last has `chunk` words; the final `tail` chunk has the remaining
`1..=chunk` words, including exactly `chunk` when `len` is a positive multiple of `chunk`. -/
def chunked (chunk : ℕ) (dtype headPhase tailPhase : String) (len : ℕ) : List Call :=
  if 0 < chunk ∧ 0 < len then
    let full := (len - 1) / chunk
    (List.range full).flatMap (fun _ => compareWords headPhase dtype chunk) ++
      compareWords tailPhase dtype (len - full * chunk)
  else []

def header := reduce "header" "MAX" "u64" 10

/-- `collective_descriptor` over the `u32` halves of a layout descriptor: one MIN and one MAX over
all `halves` lanes (`collectives::collective_descriptor`). -/
def layout (halves : ℕ) : List Call :=
  [gate "descriptorReady"] ++ compareWords "layout" "u32" halves ++ [gate "globalCount"]

/-- The spatial-remap descriptor agreement (`agree_or::<WORD_CHUNK>`), chunked over the actual
`len` descriptor words. Any mismatch in an earlier chunk is observed at the final `tail`. -/
def descriptor (chunk : ℕ) (len : ℕ) : List Call :=
  chunked chunk "u64" "chunk" "tail" len

def values : Call := ⟨"values", ⟨"Alltoallv", "-", "T", none, "cart"⟩⟩

/-- `global_sum` after `prepare_layout`: the `agree_sum_result` gate, then the integer failure-path
MAX or the successful integer/float/complex continuation. The rank-order fold of the gathered
integer partials issues no call; its value, like the typed sums', is not part of the plan. -/
def sumTrace (shape : WireShape) (fault : String) : List Call :=
  layout (2 * shape.layoutWords) ++ [gate "localSum"] ++
    if fault = "localSum" then
      [reduce "sumOverflow" "MAX" "i32" 1]
    else match shape.scalar with
      | .int dtype =>
        [gate "partials",
         ⟨"partialsExchange", ⟨"Allgather", "-", dtype, some 1, "cart"⟩⟩]
      | .float dtype | .complex dtype =>
        [reduce "sumValues" "SUM" dtype 1, reduce "sumFlags" "MAX" "u32" 6]

def trace (shape : WireShape) (a : Api) (fault : String) : List Call :=
  header :: match a with
  | .gather => layout (2 * shape.layoutWords) ++ [gate "root"] ++
      if fault = "zst" then [gate "zst"] else
      [gate "metadata", gate "count", reduce "maximum" "MAX" "u64" 1,
       reduce "first" "MIN" "u64" 1, gate "allocation",
       ⟨"duplicate", ⟨"Comm_dup", "-", "-", some 0, "cart"⟩⟩]
  | .sum => sumTrace shape fault
  | .prepare =>
      chunked shape.chunk "u64" "signChunk" "signWords" shape.n ++
      [gate "signs", gate "topology", gate "shape", gate "gridWidth"] ++
      (if shape.m = 0 then [] else compareWords "grid" "u64" shape.m) ++
      compareWords "size" "u64" 1 ++ [gate "shapeWidth"] ++
      (if shape.n = 0 then [] else compareWords "extents" "u64" shape.n) ++
      [gate "descriptorLength", gate "lengthWord"] ++
      compareWords "length" "u64" 1 ++ [gate "buildDescriptor"] ++
      descriptor shape.chunk shape.descriptorWords ++
      [gate "routes", gate "peerCounts",
       ⟨"counts", ⟨"Alltoall", "-", "Count", some 1, "cart"⟩⟩,
       gate "receiveLayout", gate "requests",
       ⟨"indices", ⟨"Alltoallv", "-", "u64", none, "cart"⟩⟩,
       gate "offsets", gate "payloadLayout", gate "buffers", gate "datatype"]
  | .apply => descriptor shape.chunk shape.descriptorWords ++ [gate "views", values]

def key : Api → ℕ × ℕ
  | .gather => (4, 0x4152000b)
  | .sum => (4, 0x41520001)
  | .prepare => (2, 0x3601)
  | .apply => (2, 0x3602)

theorem key_injective : Function.Injective key := by
  intro a b
  cases a <;> cases b <;> decide

/-- Faults are observed at the final agreement for the failed stage. In particular, a mismatch in
the first descriptor chunk does not shorten the plan; it is detected at the tail agreement. -/
def fails (a : Api) (fault : String) (c : Call) : Bool :=
  if fault = "none" then false
  else if fault = "chunk" then c.phase == "tail" && c.wire.op == "MAX"
  else if fault = "signChunk" then c.phase == "signWords" && c.wire.op == "MAX"
  else if fault = "divergence" || fault = "mixedFailure" then c.phase == "allocation"
  else if fault = "zst" && a != .gather then c.phase == "tail" && c.wire.op == "MAX"
  else if a = .sum && fault = "localSum" then c.phase == "sumOverflow" && c.wire.op == "MAX"
  else c.phase == fault && (c.wire.op == "MAX" || c.wire.dtype == "i32")

def faultNames (shape : WireShape) (a : Api) : List String :=
  let excluded := ["counts", "indices", "values", "maximum", "first", "duplicate",
                   "partialsExchange", "sumValues", "sumFlags"]
  let checks := ((trace shape a "none").map Call.phase).filter (fun f => !excluded.contains f)
  checks.eraseDups ++ match a with
    | .gather => ["divergence", "mixedFailure", "zst"]
    | .prepare => ["zst"]
    | _ => []

def firstFailure (shape : WireShape) (a : Api) (fault : String) :=
  (trace shape a fault).findIdx (fails a fault)

/-- Every run has a positive chunk size and a nonempty spatial-remap descriptor
(`descriptor_length` counts at least 11 words). -/
def WireShape.valid (shape : WireShape) : Bool := 0 < shape.chunk && 0 < shape.descriptorWords

theorem any_chunked (chunk len : ℕ) (dtype head tail : String) (p : Call → Bool) :
    (chunked chunk dtype head tail len).any p = (decide (0 < chunk ∧ 0 < len) &&
      (decide (chunk < len) &&
          (p (reduce head "MIN" dtype chunk) || p (reduce head "MAX" dtype chunk)) ||
        p (reduce tail "MIN" dtype (len - (len - 1) / chunk * chunk)) ||
        p (reduce tail "MAX" dtype (len - (len - 1) / chunk * chunk)))) := by
  unfold chunked
  split_ifs with h
  · have pos : 0 < (len - 1) / chunk ↔ chunk < len := by rw [Nat.div_pos_iff]; omega
    have range (n : ℕ) (b : Bool) : (List.range n).any (fun _ => b) = (decide (0 < n) && b) := by
      cases n <;> simp [List.range_succ]
    simp only [List.any_append, List.any_flatMap, compareWords, List.any_cons, List.any_nil,
      Bool.or_false, range, pos, h]
    simp [Bool.or_assoc]
  · simp [h]

/-- Every check of a valid shape's plan can fail observably, and so can the extra faults. -/
theorem detects (shape : WireShape) (valid : shape.valid = true) (a : Api) (f : String)
    (hf : f ∈ faultNames shape a) : firstFailure shape a f < (trace shape a f).length := by
  simp only [WireShape.valid, Bool.and_eq_true, decide_eq_true_eq] at valid
  obtain ⟨h1, h2⟩ := valid
  rw [firstFailure, List.findIdx_lt_length, ← List.any_eq_true]
  simp only [faultNames, List.mem_append, List.mem_eraseDups, List.mem_filter, List.mem_map] at hf
  rcases hf with ⟨⟨c, hc, rfl⟩, hx⟩ | hx
  · have all : (trace shape a "none").any (fun c => !(["counts", "indices", "values", "maximum",
        "first", "duplicate", "partialsExchange", "sumValues", "sumFlags"].contains
        c.phase) && !(trace shape a c.phase).any (fails a c.phase)) = false := by
      cases a
      case sum =>
        cases h : shape.scalar <;>
          simp only [trace, sumTrace, layout, compareWords, gate, reduce, header, h, List.any_cons,
            List.cons_append, List.nil_append] <;>
          simp [fails]
      all_goals
        by_cases hg : shape.m = 0 <;> by_cases he : shape.n = 0 <;>
        simp only [trace, layout, descriptor, values, compareWords, gate, reduce, header,
          any_chunked, hg, he, ite_true, ite_false, List.any_cons, List.any_append, List.any_nil,
          List.cons_append, List.nil_append, List.append_nil] <;>
        simp [fails, h1, h2] <;> omega
    have := List.any_eq_false.mp all c hc
    simp_all
  · cases a <;> simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
    · rcases hx with rfl | rfl | rfl <;>
        simp [trace, layout, compareWords, gate, reduce, header, fails]
    · subst hx
      by_cases hg : shape.m = 0 <;> by_cases he : shape.n = 0 <;>
      simp only [trace, descriptor, compareWords, gate, reduce, header, any_chunked, hg, he,
        ite_true, ite_false, List.any_cons, List.any_append, List.any_nil, List.append_nil] <;>
      simp [fails, h1, h2]

theorem no_fault (shape : WireShape) (a : Api) :
    firstFailure shape a "none" = (trace shape a "none").length :=
  List.findIdx_eq_length.mpr fun _ _ => by simp [fails]

structure Inputs (n : ℕ) where
  api : Fin n → Api
  fault : String
  bad : Finset (Fin n)
  root : Fin n
  nonempty : Finset (Fin n)
  batches : ℕ
  shape : WireShape := {}
  /-- Rank-local gather block counts when provided; `none` uses the default `i + 1` witness weights. -/
  counts : Option (Fin n → ℕ) := none

variable {n : ℕ} [NeZero n] (p : Inputs n)

def mixed : Bool := decide (∃ i, p.api i ≠ p.api 0)

def mismatch : Bool := decide (∃ i, key (p.api i) ≠ key (p.api 0))

theorem mismatch_eq : mismatch p = mixed p := by
  simp [mismatch, mixed, key_injective.eq_iff]

def properOnly := ["header", "signWords", "signChunk", "grid", "size", "extents", "length", "chunk",
  "tail", "layout"]

def allowedFault : Bool :=
  if p.fault = "none" then p.bad == ∅ else
    (faultNames p.shape (p.api 0)).contains p.fault && p.bad != ∅ &&
    (p.fault != "zst" || p.bad == Finset.univ) &&
    (!properOnly.contains p.fault || p.bad != Finset.univ)

def scenario : Bool :=
  p.shape.valid &&
  (match p.counts with
   | none => true
   | some c => decide (∀ i, i ∈ p.nonempty ↔ c i ≠ 0)) &&
  if mixed p then
    p.fault == "none" && p.bad == ∅ && p.root == 0 && p.nonempty == ∅ && p.batches == 1
  else allowedFault p && match p.api 0 with
    | .gather => p.batches == 1 && (p.fault != "allocation" || p.bad == {p.root}) &&
        (p.fault != "mixedFailure" || decide (p.root ∉ p.bad))
    | .prepare | .apply => (p.batches == 0 || p.batches == 2) && p.root == 0 && p.nonempty == ∅
    | .sum => match p.shape.scalar with
        | .int _ => true
        | .float _ | .complex _ => p.fault != "localSum"

def failed : Bool :=
  decide (firstFailure p.shape (p.api 0) p.fault <
    (trace p.shape (p.api 0) p.fault).length)

theorem failure_iff (valid : scenario p = true) : failed p = true ↔ p.fault ≠ "none" := by
  by_cases h : p.fault = "none"
  · simp [failed, h, no_fault]
  unfold scenario at valid
  obtain ⟨sc, valid⟩ := Bool.and_eq_true_iff.mp valid
  obtain ⟨shape, _⟩ := Bool.and_eq_true_iff.mp sc
  have hf : p.fault ∈ faultNames p.shape (p.api 0) := by
    split at valid
    · simp [h] at valid
    · have he := (Bool.and_eq_true_iff.mp valid).1
      simp [allowedFault, h] at he
      grind
  simp [failed, detects _ shape _ _ hf, h]

theorem cross_clean (valid : scenario p = true) (mix : mixed p = true) : p.fault = "none" := by
  simp [scenario, mix] at valid
  exact valid.2.1.1.1.1

end PencilSpec.Algorithm.Array.CollectiveProtocol.Plan
