import PencilSpec.Algorithm.Io.Collections
import PencilSpec.Algorithm.Io.NamedCollections
import PencilSpec.Algorithm.Io.SerialPersistence

/-! Collections, opens and serial payloads: one call that succeeds and one for each way to be
rejected. -/
namespace PencilSpec.Algorithm.Io.CollectionWitness

open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession

/-! ## The compatibility scan -/

section Prepare
open Collections AgreementEntry

/-- A member of shape `4`, on a topology with one process per rank axis of extent 1. -/
def member (extra : List ℕ) : Member 1 0 :=
  ⟨⟨0, serialDist fun _ => 4, Equiv.refl _⟩, 7, extra, 8⟩

/-- Two members with the extra shape `[2]`, in a collection written to `/a`. -/
def call : Call 1 0 2 := ⟨81, some [47, 97], 10, 8, 7, fun _ => member [2], none, true, true, true⟩

lemma flags_eq (calls : Fin 2 → Call 1 0 2) (flags : Fin 2 → Fin 2 → Bool)
    (h : ∀ s i, flags s i = true ↔ Compatible (calls s).communicator ((calls s).members 0)
      ((calls s).members i)) : (fun s => (calls s).compatible) = flags := by
  funext s i
  rw [Bool.eq_iff_iff, compatible_iff, h]

lemma compatible_self : Compatible 7 (member [2]) (member [2]) :=
  ⟨rfl, ⟨rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl⟩

lemma incompatible_extra (extra : List ℕ) (h : extra ≠ [2]) :
    ¬ Compatible 7 (member [2]) (member extra) := fun c => h c.2.2.1.symm

theorem prepare_accepted (r : Fin 2) : prepare true (fun _ => call) r = .ok [2, 2] := by
  have flags := flags_eq (fun _ => call) (fun _ _ => true)
    fun _ _ => ⟨fun _ => compatible_self, fun _ => rfl⟩
  change prepareMembers true (fun _ => call) r = _
  unfold prepareMembers
  rw [flags]
  revert r; decide +kernel

/-- An empty collection. Member 1 of rank 1 with another extra shape: both ranks report index 1. A
size limit on rank 1. Another path on rank 1. -/
theorem prepare_rejected :
    (∀ r : Fin 2, prepare true (fun _ => (⟨81, some [47, 97], 10, 8, 7, Fin.elim0, none, true, true,
      true⟩ : Call 1 0 0)) r = .error .empty) ∧
    (∀ r, prepare true ![call, { call with members := ![member [2], member [3]] }] r =
      .error (.incompatible 1)) ∧
    (∀ r, prepare true ![call, { call with shape := some .byteLimit }] r = .error (.io .sizeLimit)) ∧
    ∀ r, prepare true ![call, { call with path := some [47, 98] }] r =
      .error (.io .collectiveDescriptorMismatch) := by
  refine ⟨fun _ => rfl, ?_, ?_, ?_⟩
  · have flags := flags_eq ![call, { call with members := ![member [2], member [3]] }]
      (fun s i => !(s == 1 && i == 1)) (by
        intro s i
        fin_cases s <;> fin_cases i <;>
          first
          | exact ⟨fun _ => compatible_self, fun _ => rfl⟩
          | exact ⟨fun h => (by cases h), fun h => (incompatible_extra [3] (by decide) h).elim⟩)
    intro r
    change prepareMembers true _ r = _
    unfold prepareMembers
    rw [flags]
    revert r; decide +kernel
  · have flags := flags_eq ![call, { call with shape := some .byteLimit }] (fun _ _ => true)
      (by intro s i; fin_cases s <;> exact ⟨fun _ => compatible_self, fun _ => rfl⟩)
    intro r
    change prepareMembers true _ r = _
    unfold prepareMembers
    rw [flags]
    revert r; decide +kernel
  · have flags := flags_eq ![call, { call with path := some [47, 98] }] (fun _ _ => true)
      (by intro s i; fin_cases s <;> exact ⟨fun _ => compatible_self, fun _ => rfl⟩)
    intro r
    change prepareMembers true _ r = _
    unfold prepareMembers
    rw [flags]
    revert r; decide +kernel

/-- A payload preflight (`preflight = true`) uses `agree_prepared`, so a byte-limit failure on one
rank is `sizeLimit` on every rank. The HDF5 branch (`preflight = false`) uses `agree_local`: the
failing rank keeps its own `sizeLimit`, while a rank without a local failure gets
`collectivePrecondition`. -/
theorem prepare_hdf5_local_agreement :
    prepare false ![call, { call with shape := some .byteLimit }] (0 : Fin 2) =
      .error (.io .collectivePrecondition) ∧
    prepare false ![call, { call with shape := some .byteLimit }] (1 : Fin 2) =
      .error (.io .sizeLimit) ∧
    prepare true ![call, { call with shape := some .byteLimit }] (0 : Fin 2) =
      .error (.io .sizeLimit) ∧
    prepare false (fun _ : Fin 2 => call) (0 : Fin 2) = .ok [2, 2] := by
  have flags := flags_eq ![call, { call with shape := some .byteLimit }] (fun _ _ => true)
    (by intro s i; fin_cases s <;> exact ⟨fun _ => compatible_self, fun _ => rfl⟩)
  have flagsCall := flags_eq (fun _ : Fin 2 => call) (fun _ _ => true)
    (by intro s i; exact ⟨fun _ => compatible_self, fun _ => rfl⟩)
  refine ⟨?_, ?_, ?_, ?_⟩
  · change prepareMembers false ![call, { call with shape := some .byteLimit }] (0 : Fin 2) = _
    unfold prepareMembers
    rw [flags]
    decide +kernel
  · change prepareMembers false ![call, { call with shape := some .byteLimit }] (1 : Fin 2) = _
    unfold prepareMembers
    rw [flags]
    decide +kernel
  · change prepareMembers true ![call, { call with shape := some .byteLimit }] (0 : Fin 2) = _
    unfold prepareMembers
    rw [flags]
    decide +kernel
  · change prepareMembers false (fun _ : Fin 2 => call) (0 : Fin 2) = _
    unfold prepareMembers
    rw [flagsCall]
    decide +kernel

end Prepare

/-! ## Reads -/

section Read
open Collections

/-- Two bytes per member, two members. -/
def plan : IoFormat.PhysicalDecodePlan 1 := ⟨fun _ => 2, Equiv.refl _, []⟩

/-- The members after a read of the payload `1 2 3 4`, from members that hold zeros. -/
def readAll (agreed checked cleanup : Except ℕ Unit) (payload : Except ℕ (List UInt8)) :
    Except ℕ Unit × List (List UInt8) :=
  let run := (readCollection (plan.combined 2) (fun bytes => bytes.headD 0) 1 2 agreed payload
    checked cleanup).run fun _ : Fin 2 => [0, 0]
  (run.1, List.ofFn run.2)

/-- Only a read that passes the cleanup gate changes the members. -/
theorem read_witness :
    readAll (.ok ()) (.ok ()) (.ok ()) (.ok [1, 2, 3, 4]) = (.ok (), [[1, 2], [3, 4]]) ∧
    readAll (.error 1) (.ok ()) (.ok ()) (.ok [1, 2, 3, 4]) = (.error 1, [[0, 0], [0, 0]]) ∧
    readAll (.ok ()) (.ok ()) (.ok ()) (.error 2) = (.error 2, [[0, 0], [0, 0]]) ∧
    readAll (.ok ()) (.error 3) (.ok ()) (.ok [1, 2, 3, 4]) = (.error 3, [[0, 0], [0, 0]]) ∧
    readAll (.ok ()) (.ok ()) (.error 4) (.ok [1, 2, 3, 4]) = (.error 4, [[0, 0], [0, 0]]) := by
  decide +kernel

end Read

/-! ## Named collections -/

section Named
open NamedCollections

/-- A creating open makes a new file and refuses an existing one. An open for update or read needs a
file and leaves it alone. Another native failure changes nothing. -/
theorem open_witness :
    nativeOpen (mpiFlags .write) 0 true none = (some 0, true) ∧
    nativeOpen (mpiFlags .create) 0 true (some 1) = (some 1, false) ∧
    nativeOpen hdf5CreateFlags 0 true (some 1) = (some 1, false) ∧
    nativeOpen (mpiFlags .write) 0 false none = (none, false) ∧
    nativeOpen (mpiFlags .update) 0 true (some 1) = (some 1, true) ∧
    nativeOpen (mpiFlags .read) 0 true none = (none, false) ∧
    nativeOpen (mpiFlags .read) 0 false (some 1) = (some 1, false) := by
  decide

/-- The result and the committed entries after a call on an MPI container. -/
def onMpi {β : Type} (program : Program (MpiFile ℕ) β) (before : Option (MpiFile ℕ)) :
    Except NamedError β × Option (List (String × ℕ)) :=
  let run := program.run before
  (run.1, run.2.map MpiFile.entries)

def one : Option (MpiFile ℕ) := some ⟨[("a", 1)], false⟩

theorem mpi_accepted :
    onMpi (mpiWrite 2 false "a" 1 {}) none = (.ok (), some [("a", 1)]) ∧
    onMpi (mpiWrite 2 true "b" 2 {}) one = (.ok (), some [("a", 1), ("b", 2)]) ∧
    onMpi (mpiRead 2 "a" {}) one = (.ok 1, some [("a", 1)]) := by
  decide +kernel

/-- An empty name, a create over a file, an append without a file, to a damaged tail and under a
used name, a failed transfer that leaves a tail, a failure after the commit, and a missing name. -/
theorem mpi_rejected :
    onMpi (mpiWrite 2 false "" 1 {}) none = (.error .invalidName, none) ∧
    onMpi (mpiWrite 2 false "a" 2 {}) one =
      (.error (.io .collectivePrecondition), some [("a", 1)]) ∧
    onMpi (mpiWrite 2 true "a" 2 {}) none = (.error (.io .collectivePrecondition), none) ∧
    onMpi (mpiWrite 2 true "b" 2 {}) (some ⟨[("a", 1)], true⟩) =
      (.error .invalidTail, some [("a", 1)]) ∧
    onMpi (mpiWrite 2 true "a" 2 {}) one = (.error .duplicateName, some [("a", 1)]) ∧
    onMpi (mpiWrite 2 true "b" 2 { transfer := .error .collectivePrecondition, image := .incomplete })
      one = (.error (.io .collectivePrecondition), some [("a", 1)]) ∧
    onMpi (mpiWrite 2 true "b" 2 { cleanup := .error .collectivePrecondition }) one =
      (.error (.io .collectivePrecondition), some [("a", 1), ("b", 2)]) ∧
    onMpi (mpiRead 2 "b" {}) one = (.error .notFound, some [("a", 1)]) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- The five-word header agreement comes first, then a zero count is `Empty`, then `checkName`;
each error leaves the file unchanged. -/
theorem named_order :
    onMpi (mpiWrite 0 false "" 1 { headerOk := false }) none =
      (.error (.io .collectiveDescriptorMismatch), none) ∧
    onMpi (mpiWrite 0 false "" 1 {}) none = (.error .empty, none) ∧
    onMpi (mpiWrite 1 false "" 1 {}) none = (.error .invalidName, none) ∧
    onMpi (mpiRead 0 "" {}) one = (.error .empty, some [("a", 1)]) ∧
    onMpi (mpiRead 1 "a" { headerOk := false }) one =
      (.error (.io .collectiveDescriptorMismatch), some [("a", 1)]) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- A read with an empty name, a read of a present record that fails before the open, at the open,
in the transfer or in the cleanup, and a read without a file. -/
theorem mpiRead_rejected :
    onMpi (mpiRead 2 "" {}) one = (.error .invalidName, some [("a", 1)]) ∧
    onMpi (mpiRead 2 "a" { prepared := .error .sizeLimit }) one =
      (.error (.io .sizeLimit), some [("a", 1)]) ∧
    onMpi (mpiRead 2 "a" { opens := false }) one =
      (.error (.io .collectivePrecondition), some [("a", 1)]) ∧
    onMpi (mpiRead 2 "a" { transfer := .error .metadataMismatch }) one =
      (.error (.io .metadataMismatch), some [("a", 1)]) ∧
    onMpi (mpiRead 2 "a" { cleanup := .error .collectivePrecondition }) one =
      (.error (.io .collectivePrecondition), some [("a", 1)]) ∧
    onMpi (mpiRead 2 "a" {}) none = (.error (.io .collectivePrecondition), none) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- The result and the committed datasets after a call on an HDF5 file. -/
def onHdf5 {β : Type} (program : Program (Hdf5File ℕ) β) (before : Option (Hdf5File ℕ)) :
    Except NamedError β × Option (List (String × ℕ)) :=
  let run := program.run before
  (run.1, run.2.map entries)

def dataset : Dataset ℕ := ⟨hexLink "a", "a", true, 1⟩

theorem hdf5_accepted :
    hexLink "a/" = [54, 49, 50, 102] ∧
    onHdf5 (hdf5Write 2 false "a" 1 {}) none = (.ok (), some [("a", 1)]) ∧
    onHdf5 (hdf5Write 2 true "b" 2 {}) (some [dataset]) = (.ok (), some [("a", 1), ("b", 2)]) ∧
    onHdf5 (hdf5Read 2 "a" {}) (some [dataset]) = (.ok 1, some [("a", 1)]) := by
  decide +kernel

/-- A create over a file, an append under a used name (also of an uncommitted dataset), a missing
name, another original name under the link, and an uncommitted dataset. -/
theorem hdf5_rejected :
    onHdf5 (hdf5Write 2 false "a" 2 {}) (some [dataset]) =
      (.error (.io .collectivePrecondition), some [("a", 1)]) ∧
    onHdf5 (hdf5Write 2 true "a" 2 {}) (some [dataset]) = (.error .duplicateName, some [("a", 1)]) ∧
    onHdf5 (hdf5Write 2 true "a" 2 {}) (some [{ dataset with committed := false }]) =
      (.error .duplicateName, some []) ∧
    onHdf5 (hdf5Read 2 "b" {}) (some [dataset]) = (.error .notFound, some [("a", 1)]) ∧
    onHdf5 (hdf5Read 2 "a" {}) (some [{ dataset with name := "b" }]) =
      (.error (.io .metadataMismatch), some [("b", 1)]) ∧
    onHdf5 (hdf5Read 2 "a" {}) (some [{ dataset with committed := false }]) =
      (.error (.io .incompleteFile), some []) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- The steps that `hdf5_rejected` leaves out: an empty name, an append without a file, a failed
transfer that leaves an uncommitted dataset, a failure after the commit, and a failed read. -/
theorem hdf5_steps_rejected :
    onHdf5 (hdf5Write 2 false "" 1 {}) none = (.error .invalidName, none) ∧
    onHdf5 (hdf5Write 2 true "b" 2 {}) none = (.error (.io .collectivePrecondition), none) ∧
    onHdf5 (hdf5Write 2 true "b" 2
      { transfer := .error .collectivePrecondition, image := .incomplete }) (some [dataset]) =
      (.error (.io .collectivePrecondition), some [("a", 1)]) ∧
    onHdf5 (hdf5Write 2 true "b" 2 { cleanup := .error .collectivePrecondition }) (some [dataset]) =
      (.error (.io .collectivePrecondition), some [("a", 1), ("b", 2)]) ∧
    onHdf5 (hdf5Read 2 "a" { transfer := .error .metadataMismatch }) (some [dataset]) =
      (.error (.io .metadataMismatch), some [("a", 1)]) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- The HDF5 named programs use the same header, count, name order. -/
theorem named_order_hdf5 :
    onHdf5 (hdf5Write 0 false "" 1 {}) none = (.error .empty, none) ∧
    onHdf5 (hdf5Write 1 false "a" 1 { headerOk := false }) none =
      (.error (.io .collectiveDescriptorMismatch), none) ∧
    onHdf5 (hdf5Read 0 "" {}) (some [dataset]) =
      (.error .empty, some [("a", 1)]) := by
  refine ⟨?_, ?_, ?_⟩ <;> decide +kernel

end Named

/-! ## Serial payloads -/

section Serial
open SerialPersistence PencilSpec.Algorithm.Array.ArrayLayout

/-- Two bytes per value. -/
def twoBytes (value : ℕ) : List UInt8 := [UInt8.ofNat value, 0]

/-- A `2 × 3` slice with the first axis fastest. Slot `k` holds `10 + k`: index `(1, 0)` is slot 1,
and `(0, 1)` is slot 2. Reading with the wrong width gives another value. The model has no
rejection: `layout` checks shape and length before it. -/
theorem serial_witness :
    let packed := serialPack twoBytes (fun k => 10 + k) (dims ![2, 3] []).prod
    let decode := fun bytes : List UInt8 => (bytes.headD 0).toNat
    packed = [10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0] ∧
    serialRead decode packed 2 (colMajorOffset (dims ![2, 3] []) [1, 0]) = 11 ∧
    serialRead decode packed 2 (colMajorOffset (dims ![2, 3] []) [0, 1]) = 12 ∧
    serialRead decode packed 1 (colMajorOffset (dims ![2, 3] []) [1, 0]) = 0 := by
  decide +kernel

end Serial

end PencilSpec.Algorithm.Io.CollectionWitness
