import PencilSpec.Algorithm.Array.LayoutPreflight
import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Algorithm.Io.IoSession.NamedScan
import PencilSpec.Spec.Io.IoPersistence

/-! The agreements that every collective I/O call runs before it touches a file (`mpi_io.rs`,
`options.rs`, `catalog.rs`, `named_mpi.rs`, `hdf5_io.rs`). -/
namespace PencilSpec.Algorithm.Io.Agreement

open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm.Array.Preflight
open PencilSpec.Algorithm.Io.IoControls
open PencilSpec.Algorithm.Io.IoSession.NamedScan (validName)

variable {n : ℕ}

abbrev Bytes := List UInt8

/-! ## Reductions and gathers -/

section Reductions
variable [NeZero n]

/-- `agree_values`: one MIN and one MAX over `K` words. -/
def valuesEqual {K : ℕ} (values : Fin n → Fin K → ℕ) : Prop :=
  ∀ i, univ.inf' univ_nonempty (fun s => values s i) =
    univ.sup' univ_nonempty fun s => values s i

instance {K : ℕ} (values : Fin n → Fin K → ℕ) : Decidable (valuesEqual values) := by
  unfold valuesEqual; infer_instance

lemma valuesEqual_iff {K : ℕ} (values : Fin n → Fin K → ℕ) :
    valuesEqual values ↔ ∀ r s, values r = values s := by
  unfold valuesEqual
  simp only [inf'_eq_sup'_iff, mem_univ, true_implies]
  exact ⟨fun h r s => funext fun i => h i r s, fun h i r s => by rw [h r s]⟩

/-- `agree_phase`: one MIN over the success flags. -/
def phase (ok : Fin n → Bool) : Bool := collectiveValid (univ_nonempty (α := Fin n)) ok

lemma phase_iff (ok : Fin n → Bool) : phase ok = true ↔ ∀ s, ok s = true := by
  unfold phase; rw [collectiveValid_iff]; simp

/-- `check_allgather_limit`: at most 64 MiB in total. -/
def withinLimit (n len : ℕ) : Bool := decide (len * n ≤ 64 * 1024 * 1024)

/-- `chunks_exact(len)` of the gathered buffer. -/
def chunksExact (len : ℕ) (gathered : Bytes) : List Bytes :=
  (List.range (gathered.length / len)).map fun i => (gathered.drop (i * len)).take len

/-- `gather_agreed` on rank `r`: the limit, the agreed reservation, then every gathered chunk
against the rank's own bytes. -/
def gatherAgreed (bytes : Fin n → Bytes) (allocates : Fin n → Bool) (r : Fin n) :
    Except PreAgreementError Unit :=
  if ¬ withinLimit n (bytes r).length then .error .sizeLimit
  else if ¬ phase allocates then
    if allocates r then .error .collectivePrecondition else .error .allocationFailed
  else if (chunksExact (bytes r).length (List.ofFn bytes).flatten).all (· == bytes r) then .ok ()
  else .error .collectiveDescriptorMismatch

lemma chunk_eq (parts : List Bytes) (len : ℕ) (same : ∀ part ∈ parts, part.length = len) (i : ℕ)
    (hi : i < parts.length) : (parts.flatten.drop (i * len)).take len = parts[i] := by
  induction parts generalizing i with
  | nil => simp at hi
  | cons part rest ih =>
    have first : part.length = len := same part (by simp)
    cases i with
    | zero => simp [← first]
    | succ i =>
      rw [List.flatten_cons, Nat.succ_mul, Nat.add_comm, ← first, List.drop_append,
        List.drop_eq_nil_of_le (by omega), Nat.add_sub_cancel_left, List.nil_append, first]
      exact ih (fun p hp => same p (by simp [hp])) i (by simpa using hi)

lemma flatten_len (parts : List Bytes) (len : ℕ) (same : ∀ part ∈ parts, part.length = len) :
    parts.flatten.length = parts.length * len := by
  induction parts with
  | nil => simp
  | cons part rest ih =>
    rw [List.flatten_cons, List.length_append, same part (by simp),
      ih fun p hp => same p (by simp [hp]), List.length_cons, Nat.succ_mul, Nat.add_comm]

omit [NeZero n] in
/-- With one nonzero length on all ranks, the comparison is agreement of the bytes. -/
lemma chunks_agree (bytes : Fin n → Bytes) (r : Fin n) (positive : 0 < (bytes r).length)
    (same : ∀ s, (bytes s).length = (bytes r).length) :
    (chunksExact (bytes r).length (List.ofFn bytes).flatten).all (· == bytes r) = true ↔
      Agrees bytes := by
  have lengths : ∀ part ∈ List.ofFn bytes, part.length = (bytes r).length := by
    simpa [List.mem_ofFn] using same
  have count : (List.ofFn bytes).flatten.length / (bytes r).length = n := by
    rw [flatten_len _ _ lengths, List.length_ofFn, Nat.mul_div_cancel _ positive]
  unfold chunksExact
  rw [count, agrees_iff_pairwise]
  simp only [List.all_eq_true, List.mem_map, List.mem_range, beq_iff_eq]
  have chunk (s : ℕ) (hs : s < n) :
      ((List.ofFn bytes).flatten.drop (s * (bytes r).length)).take (bytes r).length =
        bytes ⟨s, hs⟩ := by
    rw [chunk_eq _ _ lengths s (by simpa using hs)]; simp
  constructor
  · intro h s t
    have own (s : Fin n) : bytes s = bytes r := by
      rw [← chunk s.val s.isLt]; exact h _ ⟨s.val, s.isLt, rfl⟩
    rw [own s, own t]
  · rintro h _ ⟨s, hs, rfl⟩
    rw [chunk s hs]; exact h _ _

/-- The gate of a rank: an error stops the call before the operation that `boundary` names. -/
def gate (boundary : Boundary) : Except PreAgreementError Unit → PreAgreementGate
  | .ok _ => .proceed
  | .error e => .rejectBefore boundary e

/-- `gather_agreed` meets the size, allocation and payload checks of the specification. -/
theorem gatherAgreed_gate (boundary : Boundary) (bytes : Fin n → Bytes) (allocates : Fin n → Bool)
    (r : Fin n) (positive : 0 < (bytes r).length)
    (same : ∀ s, (bytes s).length = (bytes r).length) :
    gate boundary (gatherAgreed bytes allocates r) =
      payloadGate boundary (bytes r).length allocates bytes r := by
  classical
  unfold gatherAgreed payloadGate withinLimit PublicTotalDescriptorMax
  by_cases big : 64 * 1024 * 1024 < n * (bytes r).length
  · rw [ite_eq_left big, ite_eq_left (by simpa [Nat.mul_comm] using big)]; rfl
  rw [ite_eq_right big, ite_eq_right (by simpa [Nat.mul_comm] using big)]
  by_cases all : ∀ s, allocates s = true
  · rw [ite_eq_right (not_not.mpr ((phase_iff _).mpr all)), 
      ite_eq_right (show ¬ allocates r = false by simp [all r]), ite_eq_left all]
    have agree := chunks_agree bytes r positive same
    by_cases eq : Agrees bytes
    · rw [ite_eq_left (agree.mpr eq), ite_eq_left eq]; rfl
    · rw [ite_eq_right (mt agree.mp eq), ite_eq_right eq]; rfl
  · rw [ite_eq_left (mt (phase_iff _).mp all), ite_eq_right all]
    cases allocates r <;> rfl

end Reductions

/-! ## The primary descriptor -/

/-- `u64::to_le_bytes`. -/
def le64 (value : ℕ) : Bytes := (List.range 8).map fun i => UInt8.ofNat (value / 256 ^ i % 256)

lemma le64_length (value : ℕ) : (le64 value).length = 8 := by simp [le64]

/-- What `descriptor_agreement` reads on one rank. `path` is `None` when the platform cannot give
the path as bytes. -/
structure Primary where
  operation : ℕ
  path : Option Bytes
  shape : List ℕ
  extra : List ℕ
  grid : List ℕ
  decomp : List ℕ
  perm : List ℕ
  typeCode : ℕ
  width : ℕ
  /-- Whether the gather buffer can be allocated. -/
  allocates : Bool

namespace Primary

/-- The fields in the order of `build_descriptor`, each in little-endian words; the path is last. -/
def fields (c : Primary) (path : Bytes) : List Bytes :=
  [0x494f0000, c.operation, 4, c.shape.length, c.grid.length, c.typeCode, c.width,
    c.extra.length].map le64 ++ (c.shape ++ c.extra ++ c.grid ++ c.decomp ++ c.perm).map le64 ++
      [le64 path.length, path]

/-- `Descriptor::push_bytes`: the buffer has a fixed size. -/
def push (buffer : Bytes) (bytes : Bytes) : Option Bytes :=
  if buffer.length + bytes.length ≤ 64 * 1024 then some (buffer ++ bytes) else none

/-- `build_descriptor`: the path first, then every field. -/
def build (c : Primary) : Except PreAgreementError Bytes :=
  match c.path with
  | none => .error .invalidPath
  | some path =>
    if path.contains 0 then .error .invalidPath
    else match (c.fields path).foldlM push [] with
      | none => .error .sizeLimit
      | some bytes => .ok bytes

lemma push_all (fields : List Bytes) (buffer : Bytes) (small : buffer.length ≤ 64 * 1024) :
    (buffer.length + fields.flatten.length ≤ 64 * 1024 →
      fields.foldlM push buffer = some (buffer ++ fields.flatten)) ∧
    (64 * 1024 < buffer.length + fields.flatten.length → fields.foldlM push buffer = none) := by
  induction fields generalizing buffer with
  | nil => exact ⟨fun _ => by simp, fun h => by simp at h; omega⟩
  | cons field rest ih =>
    rw [List.foldlM_cons, List.flatten_cons, List.length_append]
    by_cases fits : buffer.length + field.length ≤ 64 * 1024
    · have step : push buffer field = some (buffer ++ field) := ite_eq_left fits
      rw [step]
      simp only [Option.bind_eq_bind, Option.bind_some]
      obtain ⟨h1, h2⟩ := ih (buffer ++ field) (by rw [List.length_append]; exact fits)
      rw [List.length_append] at h1 h2
      exact ⟨fun h => by rw [h1 (by omega), List.append_assoc], fun h => h2 (by omega)⟩
    · have step : push buffer field = none := ite_eq_right fits
      rw [step]
      exact ⟨fun h => absurd h (by omega), fun _ => rfl⟩

/-- The specification's view of this rank: the length and the payload come from the serialized
descriptor. -/
def input (c : Primary) : PrimaryDescriptorInput Bytes where
  operation := c.operation
  osBytesOk := c.path.isSome
  hasNoNul := c.path.all fun path => !path.contains 0
  byteLen := (c.fields (c.path.getD [])).flatten.length
  payload := (c.fields (c.path.getD [])).flatten
  gatherAllocOk := c.allocates

/-- A local failure is the specified one, and a success holds the serialized payload. -/
lemma build_eq (c : Primary) : c.build = match c.input.localError with
    | some e => .error e
    | none => .ok c.input.payload := by
  cases hp : c.path with
  | none =>
    have bad : c.input.localError = some .invalidPath := by
      simp [PrimaryDescriptorInput.localError, input, hp]
    rw [bad]; simp only [build, hp]
  | some path =>
    have bytes : c.input.payload = (c.fields path).flatten := by
      simp only [input, hp, Option.getD_some]
    have length : c.input.byteLen = (c.fields path).flatten.length := by
      simp only [input, hp, Option.getD_some]
    have os : c.input.osBytesOk = true := by simp only [input, hp, Option.isSome_some]
    by_cases nul : path.contains 0 = true
    · have noNul : c.input.hasNoNul = false := by simp only [input, hp, Option.all_some, nul]; rfl
      have bad : c.input.localError = some .invalidPath := by
        simp only [PrimaryDescriptorInput.localError, os, noNul]; rfl
      rw [bad]; simp only [build, hp, nul, ite_true]
    · have noNul : c.input.hasNoNul = true := by
        simp only [input, hp, Option.all_some, Bool.eq_false_iff.mpr nul]; rfl
      obtain ⟨whole, large⟩ := push_all (c.fields path) [] (Nat.zero_le _)
      rw [List.length_nil, Nat.zero_add] at whole large
      rw [List.nil_append] at whole
      have run : c.build = match (c.fields path).foldlM push [] with
          | none => .error .sizeLimit
          | some bytes => .ok bytes := by
        simp only [build, hp, nul, ite_false, Bool.false_eq_true]
      have checked : c.input.localError =
          if PublicPerRankDescriptorMax < (c.fields path).flatten.length then some .sizeLimit
          else none := by
        simp only [PrimaryDescriptorInput.localError, os, noNul, length, Bool.not_true,
          Bool.or_self, Bool.false_eq_true, ite_false]
      rw [show PublicPerRankDescriptorMax = 64 * 1024 from rfl] at checked
      rw [run, checked, bytes]
      by_cases fits : (c.fields path).flatten.length ≤ 64 * 1024
      · rw [whole fits, ite_eq_right (not_lt.mpr fits)]
      · rw [large (not_le.mp fits), ite_eq_left (not_le.mp fits)]

/-- The descriptor is never empty. -/
lemma payload_pos (c : Primary) : 0 < c.input.payload.length := by
  simp [input, fields, le64_length]

end Primary

section Descriptor
variable [NeZero n]

/-- `descriptor_agreement` on rank `r`: five fixed words with the length and validity, the local
error, then the gathered bytes. -/
def descriptorAgreement (calls : Fin n → Primary) (r : Fin n) : Except PreAgreementError Unit :=
  let length := fun s => match (calls s).build with | .ok bytes => bytes.length | .error _ => 0
  let fixed : Fin n → Fin 5 → ℕ := fun s =>
    ![0x494f0000, (calls s).operation, 4, length s, if (calls s).build.isOk then 1 else 0]
  if ¬ valuesEqual fixed then
    match (calls r).build with
    | .ok _ => .error .collectiveDescriptorMismatch
    | .error e => .error e
  else match (calls r).build with
    | .error e => .error e
    | .ok _ => gatherAgreed
        (fun s => match (calls s).build with | .ok bytes => bytes | .error _ => [])
        (fun s => (calls s).allocates) r

/-- **`FullDescriptorAgreementContract`**, with `fullDescriptorGate` and `Access.boundary`. -/
theorem descriptorAgreement_contract (access : Access) (calls : Fin n → Primary) :
    FullDescriptorAgreementContract access (fun s => (calls s).input)
      fun r => gate access.boundary (descriptorAgreement calls r) := by
  classical
  intro r
  have length (s : Fin n) : (match (calls s).build with
      | .ok bytes => bytes.length | .error _ => 0) =
      if (calls s).input.localError.isSome then 0 else (calls s).input.byteLen := by
    rw [(calls s).build_eq]; cases (calls s).input.localError <;> rfl
  have valid (s : Fin n) : (calls s).build.isOk = (calls s).input.localError.isNone := by
    rw [(calls s).build_eq]; cases (calls s).input.localError <;> rfl
  have headers : valuesEqual (fun s => (![0x494f0000, (calls s).operation, 4,
      (match (calls s).build with | .ok bytes => bytes.length | .error _ => 0),
      if (calls s).build.isOk then 1 else 0] : Fin 5 → ℕ)) ↔
      Agrees fun s => (calls s).input.header := by
    rw [valuesEqual_iff, agrees_iff_pairwise]
    refine forall_congr' fun s => forall_congr' fun t => ?_
    simp only [length, valid, PrimaryDescriptorInput.header, Prod.mk.injEq]
    constructor
    · intro h
      refine ⟨congrFun h 1, congrFun h 3, ?_⟩
      have flag := congrFun h 4
      change (if (calls s).input.localError.isNone then 1 else 0) =
        if (calls t).input.localError.isNone then 1 else 0 at flag
      cases hs : (calls s).input.localError <;> cases ht : (calls t).input.localError <;>
        rw [hs, ht] at flag <;> first | rfl | exact absurd flag (by simp)
    · rintro ⟨h1, h2, h3⟩
      rw [show (calls s).input.operation = (calls s).operation from rfl,
        show (calls t).input.operation = (calls t).operation from rfl] at h1
      rw [h1, h2, h3]
  unfold descriptorAgreement fullDescriptorGate
  dsimp only
  by_cases same : Agrees fun s => (calls s).input.header
  swap
  · rw [ite_eq_left (mt headers.mp same), ite_eq_right same, (calls r).build_eq]
    cases (calls r).input.localError <;> rfl
  rw [ite_eq_right (not_not.mpr (headers.mpr same)), ite_eq_left same]
  cases mine : (calls r).input.localError with
  | some e => rw [(calls r).build_eq, mine]; rfl
  | none =>
    have pair := (agrees_iff_pairwise _).mp same
    have none (s : Fin n) : (calls s).input.localError = none := by
      have h := congrArg (fun h => h.2.2) (pair s r)
      simp only [PrimaryDescriptorInput.header, mine, Option.isNone_none] at h
      exact Option.isNone_iff_eq_none.mp h
    have bytes : (fun s => match (calls s).build with | .ok bytes => bytes | .error _ => []) =
        fun s => (calls s).input.payload := by
      funext s; rw [(calls s).build_eq, none s]
    have lengths (s : Fin n) : (calls s).input.payload.length = (calls r).input.payload.length := by
      have h := congrArg (fun h => h.2.1) (pair s r)
      simp only [PrimaryDescriptorInput.header, none] at h
      exact h
    rw [bytes, (calls r).build_eq, mine]
    exact gatherAgreed_gate access.boundary (fun s => (calls s).input.payload)
      (fun s => (calls s).allocates) r (calls r).payload_pos lengths

end Descriptor

/-! ## Options -/

/-- What `agree_controls` reads on one rank. `maxKey` and `maxVal` are the native hint limits. -/
structure Controls where
  mode : ℕ
  hints : List (Bytes × Bytes)
  extra : List ℕ
  maxKey : ℕ
  maxVal : ℕ
  /-- Whether the descriptor and the gather buffer can be allocated. -/
  builds : Bool
  allocates : Bool

namespace Controls

/-- `options_descriptor_add_hint` with the limit `most`. -/
def addHint (most size : ℕ) (hint : Bytes × Bytes) : Option ℕ :=
  if size + 16 + hint.1.length + hint.2.length ≤ most then
    some (size + 16 + hint.1.length + hint.2.length) else none

/-- Hand-written model (F10) of the `options.rs::agree_controls` descriptor-size loop:
`options_descriptor_base_size`, then `options_descriptor_add_hint` for each hint. A second model
beside the kernel-level mirror `descriptorSize`; the ledger row stays pending for 8f. -/
def size (c : Controls) : Option ℕ :=
  (if 8 * c.extra.length + 16 ≤ maxOptionsDescriptorBytes then some (8 * c.extra.length + 16)
    else none).bind (c.hints.foldlM (addHint maxOptionsDescriptorBytes))

/-- The hint loop: each hint against the key before it. -/
def hintsOk (maxKey maxVal : ℕ) : Option Bytes → List (Bytes × Bytes) → Bool
  | _, [] => true
  | prev, (key, value) :: rest =>
    mpiHintValid maxKey maxVal prev key value && hintsOk maxKey maxVal (some key) rest

/-- The bytes of the descriptor. -/
def bytes (c : Controls) : Bytes :=
  le64 c.mode ++ le64 c.hints.length ++ (c.extra.map le64).flatten ++
    (c.hints.map fun hint => le64 hint.1.length ++ hint.1 ++ le64 hint.2.length ++ hint.2).flatten

/-- The local preparation: the size, the allocation, then the hints. -/
def build (c : Controls) : Except PreAgreementError Bytes :=
  match c.size with
  | none => .error .sizeLimit
  | some _ =>
    if !c.builds then .error .allocationFailed
    else if !hintsOk c.maxKey c.maxVal none c.hints then .error .invalidInput
    else .ok c.bytes

/-- The specification's view of this rank. -/
def input (c : Controls) : OptionsControlInput Bytes :=
  optionsControlInput c.extra.length (c.hints.map fun hint => (hint.1.length, hint.2.length))
    c.builds (hintsOk c.maxKey c.maxVal none c.hints) c.bytes c.allocates

lemma hints_size (most : ℕ) (hints : List (Bytes × Bytes)) (start : ℕ) (small : start ≤ most) :
    (start + (hints.map fun hint => 16 + hint.1.length + hint.2.length).sum ≤ most →
      hints.foldlM (addHint most) start =
        some (start + (hints.map fun hint => 16 + hint.1.length + hint.2.length).sum)) ∧
    (most < start + (hints.map fun hint => 16 + hint.1.length + hint.2.length).sum →
      hints.foldlM (addHint most) start = none) := by
  induction hints generalizing start with
  | nil => exact ⟨fun _ => by simp, fun h => by simp at h; omega⟩
  | cons hint rest ih =>
    rw [List.foldlM_cons, List.map_cons, List.sum_cons]
    by_cases fits : start + 16 + hint.1.length + hint.2.length ≤ most
    · have step : addHint most start hint = some _ := ite_eq_left fits
      rw [step]
      simp only [Option.bind_eq_bind, Option.bind_some]
      obtain ⟨h1, h2⟩ := ih _ fits
      exact ⟨fun h => by rw [h1 (by omega)]; congr 1; omega, fun h => h2 (by omega)⟩
    · have step : addHint most start hint = none := ite_eq_right fits
      rw [step]
      exact ⟨fun h => absurd h (by omega), fun _ => rfl⟩

/-- The incremental size is the size of the specification's model. -/
lemma size_eq (c : Controls) : c.size = c.input.sizeBytes := by
  have total : optionsDescriptorSize c.extra.length
      (c.hints.map fun hint => (hint.1.length, hint.2.length)) = 8 * c.extra.length + 16 +
        (c.hints.map fun hint => 16 + hint.1.length + hint.2.length).sum := by
    unfold optionsDescriptorSize
    rw [List.map_map]
    have : ((fun kv : ℕ × ℕ => 16 + kv.1 + kv.2) ∘ fun hint : Bytes × Bytes =>
        (hint.1.length, hint.2.length)) = fun hint => 16 + hint.1.length + hint.2.length := rfl
    rw [this]; omega
  show c.size = optionsControlSize _ _
  unfold size optionsControlSize
  dsimp only
  rw [total]
  by_cases base : 8 * c.extra.length + 16 ≤ maxOptionsDescriptorBytes
  · obtain ⟨h1, h2⟩ := hints_size _ c.hints _ base
    rw [ite_eq_left base]
    simp only [Option.bind_some]
    by_cases fits : 8 * c.extra.length + 16 +
        (c.hints.map fun hint => 16 + hint.1.length + hint.2.length).sum ≤ maxOptionsDescriptorBytes
    · rw [h1 fits, ite_eq_left fits]
    · rw [h2 (not_le.mp fits), ite_eq_right fits]
  · rw [ite_eq_right base, ite_eq_right (by omega)]; rfl

lemma bytes_length (c : Controls) : c.bytes.length = 8 * c.extra.length + 16 +
    (c.hints.map fun hint => 16 + hint.1.length + hint.2.length).sum := by
  have words : ((c.extra.map le64).flatten).length = 8 * c.extra.length := by
    induction c.extra with
    | nil => rfl
    | cons e es ih =>
      simp only [List.map_cons, List.flatten_cons, List.length_append, le64_length, ih,
        List.length_cons]
      omega
  have pairs : ((c.hints.map fun hint => le64 hint.1.length ++ hint.1 ++ le64 hint.2.length ++
      hint.2).flatten).length =
      (c.hints.map fun hint => 16 + hint.1.length + hint.2.length).sum := by
    induction c.hints with
    | nil => rfl
    | cons h hs ih =>
      simp only [List.map_cons, List.flatten_cons, List.length_append, le64_length, ih,
        List.sum_cons]
      omega
  unfold bytes
  simp only [List.length_append, le64_length, words, pairs]; omega

/-- A successful preparation has the agreed size. -/
lemma size_length (c : Controls) (size : ℕ) (h : c.size = some size) : c.bytes.length = size := by
  rw [c.bytes_length]
  unfold Controls.size at h
  by_cases base : 8 * c.extra.length + 16 ≤ maxOptionsDescriptorBytes
  · rw [ite_eq_left base] at h
    simp only [Option.bind_some] at h
    obtain ⟨h1, h2⟩ := hints_size _ c.hints _ base
    by_cases fits : 8 * c.extra.length + 16 +
        (c.hints.map fun hint => 16 + hint.1.length + hint.2.length).sum ≤ maxOptionsDescriptorBytes
    · exact Option.some.inj ((h1 fits).symm.trans h)
    · rw [h2 (not_le.mp fits)] at h; cases h
  · rw [ite_eq_right base] at h; cases h

/-- The local failure is the specified one. -/
lemma build_eq (c : Controls) : c.build = match c.input.localError with
    | some e => .error e
    | none => .ok c.bytes := by
  unfold build
  cases h : c.size with
  | none =>
    have bad : c.input.localError = some .sizeLimit := by
      unfold OptionsControlInput.localError; rw [← c.size_eq, h]; rfl
    rw [bad]
  | some size =>
    have small : ¬ PublicPerRankDescriptorMax < size := by
      have := c.size_eq.symm.trans h
      change optionsControlSize _ _ = some size at this
      unfold optionsControlSize at this
      dsimp only at this
      split at this
      · rename_i fits; rw [← Option.some.inj this]; exact not_lt.mpr fits
      · cases this
    have check : c.input.localError = if c.builds = false then some .allocationFailed
        else if hintsOk c.maxKey c.maxVal none c.hints = false then some .invalidInput
        else none := by
      unfold OptionsControlInput.localError
      rw [← c.size_eq, h]
      simp only [Option.isNone_some, Option.getD_some, small, decide_false, Bool.or_self,
        Bool.false_eq_true, ite_false]
      rfl
    rw [check]
    cases c.builds <;> cases hintsOk c.maxKey c.maxVal none c.hints <;> rfl

/-- The hint loop accepts what `hintsValid` states. -/
theorem hintsOk_iff (maxKey maxVal : ℕ) (hints : List (Bytes × Bytes)) :
    hintsOk maxKey maxVal none hints = true ↔ hintsValid maxKey maxVal hints := by
  suffices h : ∀ prev, hintsOk maxKey maxVal prev hints = true ↔ ∀ i (hi : i < hints.length),
      mpiHintValid maxKey maxVal (if i = 0 then prev else some (hints[i - 1]'(by omega)).1)
        (hints[i]'hi).1 (hints[i]'hi).2 = true from h none
  induction hints with
  | nil => intro prev; simp [hintsOk]
  | cons hint rest ih =>
    intro prev
    obtain ⟨key, value⟩ := hint
    rw [hintsOk, Bool.and_eq_true, ih (some key)]
    constructor
    · rintro ⟨first, more⟩ i hi
      cases i with
      | zero => exact first
      | succ i =>
        have := more i (by simpa using hi)
        cases i with
        | zero => exact this
        | succ i => exact this
    · intro all
      refine ⟨all 0 (by simp), fun i hi => ?_⟩
      have := all (i + 1) (by simpa using hi)
      cases i with
      | zero => exact this
      | succ i => exact this

end Controls

section Options
variable [NeZero n]

/-- `agree_controls` on rank `r`. -/
def agreeControls (calls : Fin n → Controls) (r : Fin n) : Except PreAgreementError Unit :=
  if ¬ phase fun s => (calls s).build.isOk then
    match (calls r).build with
    | .error e => .error e
    | .ok _ => .error .collectivePrecondition
  else if ¬ valuesEqual (fun s (_ : Fin 1) => match (calls s).build with
      | .ok bytes => bytes.length | .error _ => 0) then .error .collectiveDescriptorMismatch
  else gatherAgreed (fun s => match (calls s).build with | .ok bytes => bytes | .error _ => [])
    (fun s => (calls s).allocates) r

/-- **`OptionsControlAgreementContract`**, with `optionsControlGate`. -/
theorem agreeControls_contract (calls : Fin n → Controls) :
    OptionsControlAgreementContract (fun s => (calls s).input)
      fun r => gate .fileOpen (agreeControls calls r) := by
  classical
  intro r
  have valid (s : Fin n) : (calls s).build.isOk = (calls s).input.localError.isNone := by
    rw [(calls s).build_eq]; cases (calls s).input.localError <;> rfl
  unfold agreeControls optionsControlGate
  dsimp only
  by_cases all : ∀ s, (calls s).input.localError.isNone = true
  swap
  · rw [ite_eq_left (fun h => all fun s => (valid s).symm.trans ((phase_iff _).mp h s)),
      ite_eq_right all, (calls r).build_eq]
    cases (calls r).input.localError <;> rfl
  rw [ite_eq_right (not_not.mpr ((phase_iff _).mpr fun s => (valid s).trans (all s))),
    ite_eq_left all]
  have bytes (s : Fin n) : (calls s).build = .ok (calls s).bytes := by
    rw [(calls s).build_eq, Option.isNone_iff_eq_none.mp (all s)]
  have sized (s : Fin n) : (calls s).input.sizeBytes = some (calls s).bytes.length := by
    rw [← (calls s).size_eq]
    cases h : (calls s).size with
    | none => have := bytes s; unfold Controls.build at this; rw [h] at this; cases this
    | some size => rw [(calls s).size_length size h]
  simp only [bytes]
  have lengths : valuesEqual (fun s (_ : Fin 1) => (calls s).bytes.length) ↔
      Agrees fun s => (calls s).input.sizeBytes := by
    rw [valuesEqual_iff, agrees_iff_pairwise]
    refine forall_congr' fun s => forall_congr' fun t => ?_
    rw [sized, sized, Option.some.injEq]
    exact ⟨fun h => congrFun h 0, fun h => funext fun _ => h⟩
  by_cases same : Agrees fun s => (calls s).input.sizeBytes
  · rw [ite_eq_right (not_not.mpr (lengths.mpr same)), ite_eq_left same, sized r]
    exact gatherAgreed_gate .fileOpen (fun s => (calls s).bytes) (fun s => (calls s).allocates) r
      (by rw [(calls r).bytes_length]; omega)
      (fun s => congrFun ((valuesEqual_iff _).mp (lengths.mpr same) s r) 0)
  · rw [ite_eq_left (mt lengths.mp same), ite_eq_right same]; rfl

end Options

/-! ## Paths, names and session descriptors -/

section Keys
variable [NeZero n]

/-- `agree_byte_content` on a rank with `len` bytes: MIN and MAX over chunks of 512 bytes. -/
def contentEqual (bytes : Fin n → Bytes) (len : ℕ) : Prop :=
  ∀ chunk < (len + 511) / 512, ∀ i < min 512 (len - chunk * 512),
    univ.inf' univ_nonempty (fun s => ((bytes s).getD (chunk * 512 + i) 0).toNat) =
      univ.sup' univ_nonempty fun s => ((bytes s).getD (chunk * 512 + i) 0).toNat

instance (bytes : Fin n → Bytes) (len : ℕ) : Decidable (contentEqual bytes len) := by
  unfold contentEqual; infer_instance

lemma contentEqual_iff (bytes : Fin n → Bytes) (r : Fin n)
    (same : ∀ s, (bytes s).length = (bytes r).length) :
    contentEqual bytes (bytes r).length ↔ Agrees bytes := by
  rw [agrees_iff_pairwise]
  unfold contentEqual
  simp only [inf'_eq_sup'_iff, mem_univ, true_implies]
  constructor
  · intro h s t
    refine List.ext_getElem ((same s).trans (same t).symm) fun i hs ht => ?_
    have hi : i < (bytes r).length := same s ▸ hs
    have := h (i / 512) (by omega) (i % 512) (by omega) s t
    rw [show i / 512 * 512 + i % 512 = i by omega] at this
    simp only [List.getD, List.getElem?_eq_getElem hs, List.getElem?_eq_getElem ht,
      Option.getD_some] at this
    exact UInt8.toNat_inj.mp this
  · intro h _ _ _ _ s t
    rw [h s t]

/-- `agree_bytes`: the length, then the content. -/
def agreeBytes (bytes : Fin n → Bytes) (r : Fin n) : Except PreAgreementError Unit :=
  if ¬ valuesEqual (fun s (_ : Fin 1) => (bytes s).length) then .error .collectiveDescriptorMismatch
  else if ¬ contentEqual bytes (bytes r).length then .error .collectiveDescriptorMismatch
  else .ok ()

lemma lengths_iff (bytes : Fin n → Bytes) :
    valuesEqual (fun s (_ : Fin 1) => (bytes s).length) ↔ Agrees fun s => (bytes s).length := by
  rw [valuesEqual_iff, agrees_iff_pairwise]
  exact forall_congr' fun s => forall_congr' fun t =>
    ⟨fun h => congrFun h 0, fun h => funext fun _ => h⟩

/-- `agree_bytes` succeeds exactly on equal bytes, which is **`ChunkedByteAgreement`**. -/
theorem agreeBytes_eq (bytes : Fin n → Bytes) (r : Fin n) [Decidable (ChunkedByteAgreement bytes)] :
    agreeBytes bytes r = if ChunkedByteAgreement bytes then .ok ()
      else .error .collectiveDescriptorMismatch := by
  unfold agreeBytes
  by_cases lengths : Agrees fun s => (bytes s).length
  · have content := contentEqual_iff bytes r fun s => (agrees_iff_pairwise _).mp lengths s r
    rw [ite_eq_right (not_not.mpr ((lengths_iff bytes).mpr lengths))]
    by_cases eq : ChunkedByteAgreement bytes
    · rw [ite_eq_left eq,
        ite_eq_right (not_not.mpr (content.mpr ((chunkedByteAgrees_iff_agrees bytes).mp eq)))]
    · rw [ite_eq_right eq,
        ite_eq_left (mt content.mp (mt (chunkedByteAgrees_iff_agrees bytes).mpr eq))]
  · rw [ite_eq_left (mt (lengths_iff bytes).mp lengths), ite_eq_right fun eq => lengths eq.1]

/-- `catalog_header` and `agree_path` on rank `r`: the operation, one flag for all paths, the
length, then `agree_bytes`. -/
def agreePath (calls : Fin n → CatalogPathInput) (r : Fin n) : Except PreAgreementError Unit :=
  let valid := fun s => match (calls s).pathBytes with
    | none => false
    | some path => !path.isEmpty && decide (path.length ≤ 64 * 1024) && !path.contains 0
  if ¬ valuesEqual (fun s => ![0x494f00000003, (calls s).operation, 4, 0, 0]) then
    .error .collectiveDescriptorMismatch
  else if ¬ phase valid then
    if valid r then .error .collectiveDescriptorMismatch else .error .invalidPath
  else if ¬ valuesEqual (fun s (_ : Fin 1) => ((calls s).pathBytes.getD []).length) then
    .error .collectiveDescriptorMismatch
  else agreeBytes (fun s => (calls s).pathBytes.getD []) r

/-- **`CatalogPathAgreementContract`**, with `catalogPathGate`, `CatalogPathInput.valid` and
`catalogPathValues`. -/
theorem agreePath_contract (calls : Fin n → CatalogPathInput) :
    CatalogPathAgreementContract calls fun r => gate .fileOpen (agreePath calls r) := by
  classical
  intro r
  have valid (s : Fin n) : (match (calls s).pathBytes with
      | none => false
      | some path => !path.isEmpty && decide (path.length ≤ 64 * 1024) && !path.contains 0) =
      (calls s).valid := by
    unfold CatalogPathInput.valid; cases (calls s).pathBytes <;> rfl
  have header : valuesEqual
      (fun s => (![0x494f00000003, (calls s).operation, 4, 0, 0] : Fin 5 → ℕ)) ↔
      Agrees fun s => (calls s).operation := by
    rw [valuesEqual_iff, agrees_iff_pairwise]
    exact forall_congr' fun s => forall_congr' fun t =>
      ⟨fun h => congrFun h 1, fun h => by rw [h]⟩
  unfold agreePath catalogPathGate
  dsimp only
  simp only [valid]
  by_cases op : Agrees fun s => (calls s).operation
  swap
  · rw [ite_eq_left (mt header.mp op), dite_eq_right op]; rfl
  rw [ite_eq_right (not_not.mpr (header.mpr op)), dite_eq_left op]
  by_cases all : ∀ s, (calls s).valid = true
  swap
  · rw [ite_eq_left (mt (phase_iff _).mp all), dite_eq_right all]
    cases (calls r).valid <;> rfl
  rw [ite_eq_right (not_not.mpr ((phase_iff _).mpr all)), dite_eq_left all]
  have lengths := lengths_iff (catalogPathValues calls)
  by_cases same : Agrees fun s => (catalogPathValues calls s).length
  swap
  · rw [dite_eq_right same]
    exact congrArg (gate .fileOpen) (ite_eq_left (mt lengths.mp same))
  rw [dite_eq_left same]
  refine (congrArg (gate .fileOpen) (ite_eq_right (not_not.mpr (lengths.mpr same)))).trans ?_
  refine (congrArg (gate .fileOpen) (agreeBytes_eq (catalogPathValues calls) r)).trans ?_
  by_cases eq : ChunkedByteAgreement (catalogPathValues calls)
  · rw [ite_eq_left eq, dite_eq_left eq]; rfl
  · rw [ite_eq_right eq, dite_eq_right eq]; rfl

inductive KeyError where
  | invalidName
  | io (error : Failure)
  deriving DecidableEq

/-- The gate of a key; an invalid name has none, because `Gate` has no such error. -/
def keyGate (boundary : Boundary) : Except KeyError Unit → Option Gate
  | .ok _ => some .proceed
  | .error (.io e) => some (.rejectBefore boundary e)
  | .error .invalidName => none

/-- `named_mpi::agree_name` on rank `r`, for flat MPI and HDF5 names. -/
def agreeName (names : Fin n → Bytes) (r : Fin n) : Except KeyError Unit :=
  if ¬ phase fun s => validName (names s) then .error .invalidName
  else if ¬ valuesEqual (fun s (_ : Fin 1) => (names s).length) then
    .error (.io .collectiveDescriptorMismatch)
  else if ¬ withinLimit n (names r).length then .error (.io .sizeLimit)
  else if ¬ contentEqual names (names r).length then .error (.io .collectivePrecondition)
  else .ok ()

/-- `agree_session_descriptor` on rank `r`: the bound, then `agree_bytes`. Both failures have the
same error class. -/
def agreeSessionKey (keys : Fin n → Bytes) (r : Fin n) : Except KeyError Unit :=
  if ¬ phase fun s => decide ((keys s).length ≤ 64 * 1024) then .error (.io .collectivePrecondition)
  else match agreeBytes keys r with
    | .ok _ => .ok ()
    | .error _ => .error (.io .collectivePrecondition)

/-- **`KeyAgreement`** for valid flat names on at most 65536 ranks. A valid name has at most 1024
bytes, so the gathered size then stays within 64 MiB. -/
theorem agreeName_contract (access : Access) (names : Fin n → Bytes)
    (valid : ∀ s, validName (names s) = true) (ranks : n ≤ 65536) :
    ∃ result, KeyAgreement (.flatName access) names result ∧
      ∀ r, keyGate access.boundary (agreeName names r) = some (result r) := by
  classical
  refine ⟨fun r => if ¬ Agrees (fun s => (names s).length) then
      .rejectBefore access.boundary .collectiveDescriptorMismatch
    else if Agrees names then .proceed
    else .rejectBefore access.boundary .collectivePrecondition, ⟨?_, ?_, ?_⟩, fun r => ?_⟩
  · intro h r; exact ite_eq_left h
  · intro h eq r; rw [ite_eq_right h, ite_eq_left eq]
  · intro h eq r; rw [ite_eq_right h, ite_eq_right eq]
  · unfold agreeName
    rw [ite_eq_right (not_not.mpr ((phase_iff _).mpr valid))]
    by_cases same : Agrees fun s => (names s).length
    swap
    · rw [ite_eq_left (mt (lengths_iff names).mp same), ite_eq_left same]; rfl
    have limit : withinLimit n (names r).length := by
      have short := valid r
      simp only [validName, Bool.and_eq_true, decide_eq_true_eq] at short
      have total := Nat.mul_le_mul short.1.1.2 ranks
      rw [show Spec.Io.IoSession.PublicNamedKeyMax * 65536 = 64 * 1024 * 1024 from rfl] at total
      exact decide_eq_true total
    rw [ite_eq_right (not_not.mpr ((lengths_iff names).mpr same)), ite_eq_right (not_not.mpr same),
      ite_eq_right (not_not.mpr limit)]
    have content := contentEqual_iff names r fun s => (agrees_iff_pairwise _).mp same s r
    by_cases eq : Agrees names
    · rw [ite_eq_right (not_not.mpr (content.mpr eq)), ite_eq_left eq]; rfl
    · rw [ite_eq_left (mt content.mp eq), ite_eq_right eq]; rfl

/-- **`KeyAgreement`** for the descriptor of an HDF5 session, of at most 64 KiB. -/
theorem agreeSessionKey_contract (keys : Fin n → Bytes)
    (limit : ∀ s, (keys s).length ≤ 64 * 1024) : ∃ result, KeyAgreement .hdf5Group keys result ∧
      ∀ r, keyGate .memberAccess (agreeSessionKey keys r) = some (result r) := by
  classical
  refine ⟨fun _ => if Agrees keys then .proceed
    else .rejectBefore .memberAccess .collectivePrecondition, ⟨?_, ?_, ?_⟩, fun r => ?_⟩
  · intro h; exact h.elim
  · intro _ eq _; exact ite_eq_left eq
  · intro _ eq _; exact ite_eq_right eq
  · unfold agreeSessionKey
    rw [ite_eq_right (by rw [not_not, phase_iff]; simpa using limit), agreeBytes_eq]
    by_cases eq : Agrees keys
    · rw [ite_eq_left ((chunkedByteAgrees_iff_agrees keys).mpr eq), ite_eq_left eq]; rfl
    · rw [ite_eq_right (mt (chunkedByteAgrees_iff_agrees keys).mp eq), ite_eq_right eq]; rfl

end Keys

end PencilSpec.Algorithm.Io.Agreement
