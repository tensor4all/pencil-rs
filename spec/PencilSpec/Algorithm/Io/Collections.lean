import PencilSpec.Algorithm.Io.AgreementEntry
import PencilSpec.Spec.Io.IoSession

/-! Collections: the compatibility scan and the combined shape of `prepare_metadata`, and a read
from the native payload to the member slices (`collections.rs`, `format.rs`). -/
namespace PencilSpec.Algorithm.Io.Collections

open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io.IoFormat (PhysicalDecodePlan CodecValid packView collectionPack
  firstIncompatible firstIncompatible_spec decodeIntoMembers_inverts_collectionPack)
open PencilSpec.Algorithm.Io.Agreement PencilSpec.Algorithm.Io.AgreementEntry

variable {N M n count : ℕ}

/-! ## The descriptor determines the extra shape -/

/-- `u64::to_le_bytes` loses nothing. -/
lemma le64_injective {a b : ℕ} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) (h : le64 a = le64 b) :
    a = b := by
  have digit (i : ℕ) (hi : i < 8) : a / 256 ^ i % 256 = b / 256 ^ i % 256 := by
    have := congrArg (fun l => (l[i]?.getD 0).toNat) h
    simpa [le64, hi, UInt8.toNat_ofNat'] using this
  have d0 := digit 0 (by decide)
  have d1 := digit 1 (by decide)
  have d2 := digit 2 (by decide)
  have d3 := digit 3 (by decide)
  have d4 := digit 4 (by decide)
  have d5 := digit 5 (by decide)
  have d6 := digit 6 (by decide)
  have d7 := digit 7 (by decide)
  norm_num at d0 d1 d2 d3 d4 d5 d6 d7 ha hb
  omega

/-- Equal streams that start with the same number of words start with the same words. -/
lemma words_injective {as bs : List ℕ} {x y : Bytes} (len : as.length = bs.length)
    (ha : ∀ a ∈ as, a < 2 ^ 64) (hb : ∀ b ∈ bs, b < 2 ^ 64)
    (h : (as.map le64).flatten ++ x = (bs.map le64).flatten ++ y) : as = bs ∧ x = y := by
  induction as generalizing bs with
  | nil =>
    obtain rfl := List.length_eq_zero_iff.mp len.symm
    exact ⟨rfl, by simpa using h⟩
  | cons a as ih =>
    cases bs with
    | nil => cases len
    | cons b bs =>
      simp only [List.map_cons, List.flatten_cons, List.append_assoc] at h
      obtain ⟨first, rest⟩ := List.append_inj h (by rw [le64_length, le64_length])
      obtain ⟨tail, eq⟩ := ih (Nat.succ.inj len) (fun a h => ha a (List.mem_cons_of_mem _ h))
        (fun b h => hb b (List.mem_cons_of_mem _ h)) rest
      rw [le64_injective (ha a List.mem_cons_self) (hb b List.mem_cons_self) first, tail]
      exact ⟨rfl, eq⟩

/-- Every word of a descriptor is a `u64`. -/
def Words (p : Primary) : Prop :=
  ∀ w ∈ [0x494f0000, p.operation, 4, p.shape.length, p.grid.length, p.typeCode, p.width,
    p.extra.length] ++ (p.shape ++ p.extra ++ p.grid ++ p.decomp ++ p.perm), w < 2 ^ 64

/-- Two descriptors of the same spatial rank with equal bytes have the same extra shape. -/
lemma extra_of_payload {p q : Primary} (rank : p.shape.length = q.shape.length) (hp : Words p)
    (hq : Words q) (same : p.input.payload = q.input.payload) : p.extra = q.extra := by
  have split (c : Primary) (path : Bytes) : (c.fields path).flatten =
      (([0x494f0000, c.operation, 4, c.shape.length, c.grid.length, c.typeCode, c.width,
        c.extra.length] : List ℕ).map le64).flatten ++ ((c.shape.map le64).flatten ++
          ((c.extra.map le64).flatten ++ ((c.grid ++ c.decomp ++ c.perm).map le64).flatten ++
            (le64 path.length ++ path))) := by
    unfold Primary.fields
    simp only [List.map_append, List.flatten_append, List.append_assoc, List.flatten_cons,
      List.flatten_nil, List.append_nil]
  have eq : (p.fields (p.path.getD [])).flatten = (q.fields (q.path.getD [])).flatten := same
  rw [split, split] at eq
  obtain ⟨header, rest⟩ := words_injective (by simp only [List.length_cons])
    (fun a h => hp a (List.mem_append_left _ h)) (fun b h => hq b (List.mem_append_left _ h)) eq
  have extras : p.extra.length = q.extra.length := by
    simp only [List.cons.injEq] at header
    exact header.2.2.2.2.2.2.2.1
  obtain ⟨_, rest⟩ := words_injective rank
    (fun a h => hp a (List.mem_append_right _ (by simp [h])))
    (fun b h => hq b (List.mem_append_right _ (by simp [h]))) rest
  simp only [List.append_assoc] at rest
  exact (words_injective extras (fun a h => hp a (List.mem_append_right _ (by simp [h])))
    (fun b h => hq b (List.mem_append_right _ (by simp [h]))) rest).1

/-! ## `prepare_metadata` -/

/-- The arguments of one rank, and which of its local steps fail. -/
structure Call (N M count : ℕ) where
  operation : ℕ
  path : Option Bytes
  typeCode : ℕ
  width : ℕ
  communicator : ℕ
  members : Fin count → Member N M
  /-- The size checks and the allocation of the combined shape. -/
  shape : Option LocalError
  gather : Bool
  axesBuild : Bool
  axesGather : Bool

inductive CollectionError where
  | empty
  | incompatible (index : ℕ)
  | io (error : PreAgreementError)
  deriving DecidableEq

namespace Call

/-- `dims`: the extra shape of the first member, then the member count. -/
def dims [NeZero count] (c : Call N M count) : List ℕ := (c.members 0).extra ++ [count]

/-- What `descriptor_agreement` receives: the layout of the first member and the combined shape. -/
def primary [NeZero count] (c : Call N M count) : Primary where
  operation := c.operation
  path := c.path
  shape := List.ofFn (c.members 0).layout.dist.globalShape
  extra := c.dims
  grid := List.ofFn (c.members 0).layout.dist.grid
  decomp := List.ofFn fun t => ((c.members 0).layout.dist.decomp t).val
  perm := List.ofFn fun i => ((c.members 0).layout.perm i).val
  typeCode := c.typeCode
  width := c.width
  allocates := c.gather

/-- What `agree_decomposition` receives. -/
def axes [NeZero count] (c : Call N M count) : Controls :=
  ⟨0, [], c.primary.decomp, 0, 0, c.axesBuild, c.axesGather⟩

/-- The comparison of member `i` with the communicator and the first member. -/
noncomputable def compatible [NeZero count] (c : Call N M count) (i : Fin count) : Bool := by
  classical
  exact (c.members i).communicator == c.communicator &&
    decide (PencilSpec.Spec.Array.ArrayOps.SameLayout (c.members 0).layout (c.members i).layout) &&
    decide ((c.members 0).extra = (c.members i).extra) &&
    decide ((c.members 0).localLen = (c.members i).localLen)

end Call

section Prepare
variable [NeZero n]

/-- The descriptor steps of `prepare_metadata` on rank `r`, for at least one member: the least
incompatible index over all ranks (`u64::MAX` when every member fits), the combined shape, the
descriptor, then the decomposition. A call with a payload preflight (`preflight = true`) uses
`agree_prepared`; the HDF5 paths (`preflight = false`, `preflight = None` in Rust) use
`agree_local`, which returns a failing rank's own error and `collectivePrecondition` elsewhere. -/
noncomputable def prepareMembers [NeZero count] (preflight : Bool)
    (calls : Fin n → Call N M count) (r : Fin n) :
    Except CollectionError (List ℕ) := do
  let bad := firstIncompatible fun s => (calls s).compatible
  if bad ≠ 2 ^ 64 - 1 then throw (.incompatible bad)
  (if preflight then agreePrepared (fun s => (calls s).shape) r
    else agreeLocal (fun s => (calls s).shape.map fun
      | .byteLimit => .sizeLimit
      | .other e => e) r).mapError .io
  (descriptorAgreement (fun s => (calls s).primary) r).mapError .io
  (agreeControls (fun s => (calls s).axes) r).mapError .io
  return (calls r).dims

/-- `header`, then `prepare_metadata`. The five header words, with the count, already agree. -/
noncomputable def prepare (preflight : Bool) (calls : Fin n → Call N M count) (r : Fin n) :
    Except CollectionError (List ℕ) :=
  if h : count = 0 then .error .empty
  else haveI : NeZero count := ⟨h⟩; prepareMembers preflight calls r

/-- The result that `CollectionCheck` speaks about. An I/O error is not one. -/
def checkResult : Except CollectionError (List ℕ) → Option CollectionResult
  | .ok dims => some (.combined dims)
  | .error .empty => some .empty
  | .error (.incompatible i) => some (.incompatible i)
  | .error (.io _) => none

omit [NeZero n] in
lemma compatible_iff [NeZero count] (c : Call N M count) (i : Fin count) :
    c.compatible i = true ↔ Compatible c.communicator (c.members 0) (c.members i) := by
  classical
  unfold Call.compatible Compatible
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  tauto

/-- **`CollectionCheck`** and `Compatible`. `.combined` is claimed only past the descriptor
agreement, which makes the combined shape equal on all ranks. -/
theorem prepare_collectionCheck (calls : Fin n → Call N M count)
    (words : ∀ [NeZero count] s, Words (calls s).primary) (r : Fin n) (result : CollectionResult)
    (preflight : Bool) (countBound : count < 2 ^ 64)
    (returned : checkResult (prepare preflight calls r) = some result) :
    CollectionCheck (fun s => (calls s).communicator) (fun s => (calls s).members) result := by
  unfold prepare at returned
  unfold CollectionCheck
  by_cases hzero : count = 0
  · rw [dite_eq_left hzero] at returned
    rw [dite_eq_right (by omega)]
    exact (Option.some.inj returned).symm
  have : NeZero count := ⟨hzero⟩
  rw [dite_eq_right hzero] at returned
  rw [dite_eq_left (Nat.pos_of_ne_zero hzero)]
  dsimp only
  have first (s : Fin n) : (calls s).members ⟨0, Nat.pos_of_ne_zero hzero⟩ = (calls s).members 0 :=
    rfl
  simp only [first]
  unfold prepareMembers at returned
  dsimp only at returned
  rcases firstIncompatible_spec (fun s => (calls s).compatible) countBound with
    ⟨all, good⟩ | ⟨i, hi, bad, prior⟩
  · rw [ite_eq_right (not_not.mpr all)] at returned
    have allShape : ∀ s, (calls s).shape = none := by
      cases hpre : preflight with
      | true =>
        simp only [hpre, ite_true] at returned
        cases shape : agreePrepared (fun s => (calls s).shape) r with
        | error _ => rw [shape] at returned; cases returned
        | ok _ =>
          rw [shape] at returned
          exact fun s => (agreePrepared_ok _ r).mp shape s
      | false =>
        simp only [hpre, Bool.false_eq_true, ite_false] at returned
        cases shape : agreeLocal (fun s => (calls s).shape.map fun
            | .byteLimit => .sizeLimit
            | .other e => e) r with
        | error _ => rw [shape] at returned; cases returned
        | ok _ =>
          rw [shape] at returned
          have hnone := (agreeLocal_ok _ r).mp shape
          intro s
          cases hs : (calls s).shape with
          | none => rfl
          | some e =>
            have hss := hnone s
            rw [hs] at hss
            simp at hss
    have hprep : agreePrepared (fun s => (calls s).shape) r = .ok () :=
      (agreePrepared_ok _ r).mpr allShape
    have hlocal : agreeLocal (fun s => (calls s).shape.map fun
        | .byteLimit => .sizeLimit
        | .other e => e) r = .ok () := by
      refine (agreeLocal_ok _ r).mpr fun s => ?_
      rw [allShape s]
      rfl
    have hshape : (if preflight then agreePrepared (fun s => (calls s).shape) r
        else agreeLocal (fun s => (calls s).shape.map fun
          | .byteLimit => .sizeLimit
          | .other e => e) r) = .ok () := by
      cases preflight <;> simp [hprep, hlocal]
    rw [hshape] at returned
    cases agreed : descriptorAgreement (fun s => (calls s).primary) r with
    | error _ => rw [agreed] at returned; cases returned
    | ok _ =>
    cases axes : agreeControls (fun s => (calls s).axes) r with
    | error _ => rw [agreed, axes] at returned; cases returned
    | ok _ =>
    rw [agreed, axes] at returned
    obtain rfl := (Option.some.inj returned).symm
    have bytes := (agrees_iff_pairwise _).mp ((descriptorAgreement_ok _ r).mp agreed).2.2.2.2
    refine ⟨fun i s => (compatible_iff _ i).mp (good s i), fun s => ?_⟩
    exact extra_of_payload (by simp [Call.primary]) (words r) (words s) (bytes r s)
  · have stop : firstIncompatible (fun s => (calls s).compatible) ≠ 2 ^ 64 - 1 := by
      rw [← hi]
      have := i.isLt
      omega
    rw [ite_eq_left stop] at returned
    obtain rfl := (Option.some.inj returned).symm
    refine ⟨i, hi, fun all => ?_, fun k hk s => (compatible_iff _ k).mp (prior k hk s)⟩
    obtain ⟨s, no⟩ := bad
    rw [(compatible_iff _ i).mpr (all s)] at no; cases no

end Prepare

/-! ## Reading a collection -/

section Read
variable {α E : Type}

/-- `decode_into_members`: every slot of every member, in order. -/
def commitMembers (plan : PhysicalDecodePlan N) (decode : Bytes → α) (packed : Bytes)
    (width perMember : ℕ) : StateM (Fin count → List α) Unit :=
  (List.finRange count).forM fun i => modify fun members => Function.update members i
    ((members i).mapIdx fun slot _ => plan.decodeIntoMembers decode packed width perMember i slot)

/-- What the commit writes into member `i`. -/
def decodedMember (plan : PhysicalDecodePlan N) (decode : Bytes → α) (packed : Bytes)
    (width perMember : ℕ) (before : Fin count → List α) (i : Fin count) : List α :=
  (before i).mapIdx fun slot _ => plan.decodeIntoMembers decode packed width perMember i slot

lemma commitMembers_run (plan : PhysicalDecodePlan N) (decode : Bytes → α) (packed : Bytes)
    (width perMember : ℕ) (before : Fin count → List α) :
    ((commitMembers plan decode packed width perMember).run before).2 =
      decodedMember plan decode packed width perMember before := by
  suffices h : ∀ (todo : List (Fin count)) (state : Fin count → List α), todo.Nodup →
      ((todo.forM fun i => (modify fun members => Function.update members i
        ((members i).mapIdx fun slot _ =>
          plan.decodeIntoMembers decode packed width perMember i slot) :
        StateM (Fin count → List α) PUnit)).run state).2 =
      fun i => if i ∈ todo then decodedMember plan decode packed width perMember state i
        else state i by
    have := h (List.finRange count) before (List.nodup_finRange count)
    simpa [commitMembers] using this
  intro todo
  induction todo with
  | nil => intro state _; rfl
  | cons a rest ih =>
    intro state unique
    obtain ⟨fresh, unique⟩ := List.nodup_cons.mp unique
    have step := ih (Function.update state a
      (decodedMember plan decode packed width perMember state a)) unique
    refine Eq.trans ?_ (step.trans ?_)
    · rfl
    · funext i
      by_cases ia : i = a
      · subst ia; simp [fresh]
      · by_cases mem : i ∈ rest <;> simp [ia, mem, decodedMember]

/-- `read_mpi_collection` and the other collection reads on one rank, over the member slices: the
agreements before the open, the native read into the staging bytes, `target.prepare`, the cleanup
gate, and only then the commit. -/
def readCollection (plan : PhysicalDecodePlan N) (decode : Bytes → α) (width perMember : ℕ)
    (agreed : Except E Unit) (payload : Except E Bytes) (checked cleanup : Except E Unit) :
    ExceptT E (StateM (Fin count → List α)) Unit := do
  ExceptT.mk (pure agreed)
  let packed ← ExceptT.mk (pure payload)
  ExceptT.mk (pure checked)
  ExceptT.mk (pure cleanup)
  ExceptT.lift (commitMembers plan decode packed width perMember)

/-- **`CollectionRead`**: an error leaves every member as it was, and a success publishes the
decoded payload in all of them. -/
theorem readCollection_contract (plan : PhysicalDecodePlan N) (decode : Bytes → α)
    (width perMember : ℕ) (agreed : Except E Unit) (payload : Except E Bytes)
    (checked cleanup : Except E Unit) (before : Fin count → List α) :
    let run :=
      (readCollection plan decode width perMember agreed payload checked cleanup).run before
    CollectionRead before run.2 (run.1.bind fun _ => payload.map fun packed =>
      decodedMember plan decode packed width perMember before) := by
  intro run
  unfold run readCollection
  cases agreed with
  | error e => exact fun _ _ => rfl
  | ok _ => cases payload with
    | error e => exact fun _ _ => rfl
    | ok packed => cases checked with
      | error e => exact fun _ _ => rfl
      | ok _ => cases cleanup with
        | error e => exact fun _ _ => rfl
        | ok _ => exact commitMembers_run plan decode packed width perMember before

/-- The published values are the ones that were written. Each logical element of member `i` returns
to the reader's own memory order. -/
theorem readCollection_values [NeZero count] (writer reader : PhysicalDecodePlan N)
    (shape : writer.spatial = reader.spatial) (extra : writer.extra = reader.extra)
    (members : ℕ → ℕ → α) {perMember len width cap : ℕ} {encode : α → Bytes} {decode : Bytes → α}
    {packed : Bytes} (size : perMember = writer.logical.prod) (total : perMember * count = len)
    (codec : CodecValid width encode decode) (positive : 0 < cap)
    (written : packView (writer.combined count) encode (collectionPack members perMember) len width
      cap = some packed) (before : Fin count → List α)
    (lengths : ∀ i, (before i).length = perMember) (i : Fin count) {x : Fin N → ℕ} {e : List ℕ}
    (hx : ∀ j, x j < writer.spatial j)
    (he : PencilSpec.Spec.Array.ArrayOps.ValidExtra writer.extra e) :
    (decodedMember reader decode packed width perMember before i)[reader.slot x e]? =
      some (members i.val (writer.slot x e)) := by
  have value := decodeIntoMembers_inverts_collectionPack (fun _ : Fin count => writer)
    (fun _ => reader) (fun _ => rfl) (fun _ => rfl) shape extra members size total codec positive
    written i hx he
  have bound : reader.slot x e < (before i).length := by
    rw [lengths i, size, show writer.logical = reader.logical by
      simp [PhysicalDecodePlan.logical, shape, extra]]
    exact PhysicalDecodePlan.slot_lt reader (fun j => shape ▸ hx j) (extra ▸ he)
  unfold decodedMember
  rw [List.getElem?_mapIdx, List.getElem?_eq_getElem bound, Option.map_some, value]

end Read

end PencilSpec.Algorithm.Io.Collections
