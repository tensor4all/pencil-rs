import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Algorithm.Io.IoSession.Protocol

/-! One-shot named collections on both backends, as programs over the state of the file
(`collections.rs`, `named_mpi.rs`, `hdf5_io.rs`), and the exclusive creation that they rely on. -/
namespace PencilSpec.Algorithm.Io.NamedCollections

open PencilSpec.Spec.Io.IoPersistence PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm.Io.IoFormat (Bytes)
open PencilSpec.Algorithm.Io.IoControls (validName_utf8)
open PencilSpec.Algorithm.Io.IoSession.NamedScan (validName)
open PencilSpec.Algorithm.Io.IoSession.Protocol (WriteImage)

variable {α : Type}

/-! ## Opening a file -/

/-- The flags of `MPI_File_open` and `H5Fcreate` that matter for an existing file. -/
structure OpenFlags where
  create : Bool
  exclusive : Bool
  truncate : Bool := false

/-- `mpi_io::FileOpenMode`. -/
inductive FileMode where
  | create | write | read | update

/-- `ffi::file_open`: `MPI_MODE_CREATE | MPI_MODE_EXCL` for `Write` and `Create`. -/
def mpiFlags : FileMode → OpenFlags
  | .create | .write => ⟨true, true, false⟩
  | .read | .update => ⟨false, false, false⟩

/-- `H5Fcreate` with `H5F_ACC_EXCL`, in `ffi.rs` and `serial_hdf5.rs`. -/
def hdf5CreateFlags : OpenFlags := ⟨true, true, false⟩

/-- The assumption about the native open. With `exclusive`, an existing file is refused and not
changed. `works` is any other condition for success. -/
def nativeOpen (flags : OpenFlags) (blank : α) (works : Bool) : Option α → Option α × Bool
  | none => if flags.create && works then (some blank, true) else (none, false)
  | some file =>
    if (flags.create && flags.exclusive) || !works then (some file, false)
    else (some (if flags.truncate then blank else file), true)

/-- **`ExclusiveCreateContract`** for the flags that every creating open of the crate passes. -/
theorem exclusiveCreate_contract (flags : OpenFlags)
    (creating : flags = mpiFlags .create ∨ flags = mpiFlags .write ∨ flags = hdf5CreateFlags)
    (blank : α) (works : Bool) (before : Option α) :
    ExclusiveCreateContract before (nativeOpen flags blank works before).1
      (nativeOpen flags blank works before).2 := by
  have exclusive : flags = ⟨true, true, false⟩ := by rcases creating with h | h | h <;> exact h
  subst exclusive
  cases before with
  | none =>
    refine ⟨fun _ h => (by cases h), ?_⟩
    cases works <;> simp [nativeOpen]
  | some file =>
    refine ⟨fun _ _ => ⟨rfl, rfl⟩, fun h => ?_⟩
    cases h

/-- Without the exclusive flag the contract fails: `H5F_ACC_TRUNC` empties an existing file. -/
theorem truncate_violates : ¬ ExclusiveCreateContract (some 1)
    (nativeOpen ⟨true, false, true⟩ 0 true (some 1)).1
    (nativeOpen ⟨true, false, true⟩ 0 true (some 1)).2 :=
  fun h => absurd (h.1 1 rfl).1 (by decide)

/-! ## Common parts -/

inductive NamedError where
  | empty | invalidName | duplicateName | invalidTail | notFound
  | io (error : Failure)
  deriving DecidableEq

/-- The agreed results of the steps that this model does not compute. `headerOk` is the agreement
on the five fixed header words (with the member count), which Rust checks before the count and the
name; `prepared` covers all steps from the name to the open: options, compatibility, descriptor,
staging, path. `transfer` covers the steps past the target checks: for a read the comparison of
type and shape and the payload, for a write the record. `opens` decides every open of the call.
`image` is what a failed write leaves behind, and `cleanup` is the gate at the end. -/
structure Steps where
  headerOk : Bool := true
  prepared : Except Failure Unit := .ok ()
  opens : Bool := true
  transfer : Except Failure Unit := .ok ()
  image : WriteImage := .committed
  cleanup : Except Failure Unit := .ok ()

/-- The result past the target checks: the transfer, then the cleanup. -/
def Steps.finish (s : Steps) : Except NamedError Unit :=
  (s.transfer.bind fun _ => s.cleanup).mapError .io

abbrev Program (F : Type) := ExceptT NamedError (StateM (Option F))

lemma run_ok {F β γ : Type} {x : Program F β} {f : β → Program F γ} {before after : Option F}
    {b : β} (h : x.run before = (.ok b, after)) : (x >>= f).run before = (f b).run after := by
  change StateT.run (ExceptT.run (x >>= f)) before = _
  rw [ExceptT.run_bind, StateT.run_bind, show StateT.run (ExceptT.run x) before = _ from h]
  rfl

lemma run_error {F β γ : Type} {x : Program F β} {f : β → Program F γ} {before after : Option F}
    {e : NamedError} (h : x.run before = (.error e, after)) :
    (x >>= f).run before = (.error e, after) := by
  change StateT.run (ExceptT.run (x >>= f)) before = _
  rw [ExceptT.run_bind, StateT.run_bind, show StateT.run (ExceptT.run x) before = _ from h]
  rfl

/-- A check without an effect, inside a program. -/
def check {F β : Type} (result : Except NamedError β) : Program F β := ExceptT.mk (pure result)

lemma check_ok {F β γ : Type} (b : β) (f : β → Program F γ) (before : Option F) :
    (check (.ok b) >>= f).run before = (f b).run before := run_ok rfl

lemma check_error {F β γ : Type} (e : NamedError) (f : β → Program F γ) (before : Option F) :
    (check (.error e) >>= f).run before = (.error e, before) := run_error rfl

/-- `agree_name`: a nonempty UTF-8 name of at most 1024 bytes without a NUL. -/
def checkName (key : String) : Except NamedError Unit :=
  if validName key.toUTF8.data.toList then .ok () else .error .invalidName

lemma checkName_ok {key : String} (h : checkName key = .ok ()) :
    ValidKey PublicNamedKeyMax key := by
  unfold checkName at h
  split at h
  · rename_i valid; exact (validName_utf8 key).mp valid
  · cases h

/-- A collective open of the file. -/
def openFile {F : Type} (flags : OpenFlags) (blank : F) (works : Bool) : Program F F :=
  ExceptT.mk fun before => match nativeOpen flags blank works before with
    | (some file, true) => (.ok file, some file)
    | (file, _) => (.error (.io .collectivePrecondition), file)

lemma openFile_ok {F : Type} {flags : OpenFlags} {blank : F} {works : Bool} {before : Option F}
    {file : F} (h : nativeOpen flags blank works before = (some file, true)) :
    (openFile flags blank works).run before = (.ok file, some file) := by
  change (match nativeOpen flags blank works before with
    | (some file, true) => (Except.ok file, some file)
    | (file, _) => (Except.error (NamedError.io .collectivePrecondition), file)) = _
  rw [h]

lemma openFile_error {F : Type} {flags : OpenFlags} {blank : F} {works : Bool} {before : Option F}
    {file : Option F} {success : Bool} (h : nativeOpen flags blank works before = (file, success))
    (failed : file = none ∨ success = false) :
    (openFile flags blank works).run before = (.error (.io .collectivePrecondition), file) := by
  change (match nativeOpen flags blank works before with
    | (some file, true) => (Except.ok file, some file)
    | (file, _) => (Except.error (NamedError.io .collectivePrecondition), file)) = _
  rw [h]
  cases file <;> cases success <;> simp_all

/-- What an open of an existing file for update or read gives. -/
lemma open_existing {F : Type} (blank : F) (works : Bool) (before : Option F) (file : F)
    (h : nativeOpen (mpiFlags .update) blank works before = (some file, true)) :
    before = some file := by
  cases before with
  | none => cases h
  | some old => cases works <;> cases h; rfl

/-- What a creating open gives. -/
lemma open_new {F : Type} (blank : F) (works : Bool) (before : Option F) (file : F)
    (h : nativeOpen (mpiFlags .write) blank works before = (some file, true)) :
    before = none ∧ file = blank := by
  cases before with
  | none => cases works <;> cases h; exact ⟨rfl, rfl⟩
  | some old => cases h

/-! ## MPI -/

/-- A named MPI container: the committed records, and whether bytes follow the last one. -/
structure MpiFile (α : Type) where
  entries : List (String × α)
  tail : Bool

/-- `append_record`: a failed write leaves the prefix alone, and at most a tail or the record. -/
def MpiFile.write (file : MpiFile α) (key : String) (value : α) : WriteImage → MpiFile α
  | .unchanged => file
  | .incomplete => { file with tail := true }
  | .committed => { file with entries := file.entries ++ [(key, value)] }

/-- `check_append_target` without a record limit. A new file has no target to check. -/
def MpiFile.checkTarget (file : MpiFile α) (append : Bool) (key : String) :
    Except NamedError Unit :=
  if !append then .ok ()
  else if file.tail then .error .invalidTail
  else if file.entries.any fun e => e.1 == key then .error .duplicateName
  else .ok ()

/-- `named_write_collection`, for `write_mpi_named_collection` and `append_mpi_named_collection`. The
five header words (including `count`) agree first; a zero count is `Empty`, then `checkName`, then
the prepared steps. A transfer that succeeds has committed its record. -/
def mpiWrite (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps) :
    Program (MpiFile α) Unit := do
  check (if !s.headerOk then .error (.io .collectiveDescriptorMismatch)
    else if count = 0 then .error .empty else checkName key)
  check (s.prepared.mapError .io)
  let file ← openFile (mpiFlags (if append then .update else .write)) ⟨[], false⟩ s.opens
  check (file.checkTarget append key)
  set (some (file.write key value (if s.transfer.isOk then .committed else s.image)))
  check s.finish

/-- `find_matching_record`, by name. -/
def MpiFile.find (file : MpiFile α) (key : String) : Except NamedError α :=
  match file.entries.find? fun e => e.1 == key with
  | none => .error .notFound
  | some e => .ok e.2

/-- `named_read_collection`. The payload is the value of the record. -/
def mpiRead (count : ℕ) (key : String) (s : Steps) : Program (MpiFile α) α := do
  check (if !s.headerOk then .error (.io .collectiveDescriptorMismatch)
    else if count = 0 then .error .empty else checkName key)
  check (s.prepared.mapError .io)
  let file ← openFile (mpiFlags .read) ⟨[], false⟩ s.opens
  let value ← check (file.find key)
  check s.finish
  return value

lemma mpiWrite_run (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before : Option (MpiFile α)) : (mpiWrite count append key value s).run before =
      if !s.headerOk then (.error (.io .collectiveDescriptorMismatch), before)
      else if count = 0 then (.error .empty, before)
      else match checkName key, s.prepared with
      | .error e, _ => (.error e, before)
      | .ok _, .error e => (.error (.io e), before)
      | .ok _, .ok _ =>
        match nativeOpen (mpiFlags (if append then .update else .write)) ⟨[], false⟩ s.opens
          before with
        | (some file, true) => match file.checkTarget append key with
          | .error e => (.error e, some file)
          | .ok _ => (s.finish, some (file.write key value
              (if s.transfer.isOk then .committed else s.image)))
        | (file, _) => (.error (.io .collectivePrecondition), file) := by
  unfold mpiWrite
  cases hh : s.headerOk with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    exact run_error rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte]
      exact run_error rfl
    · simp only [hz, ↓reduceIte]
      cases checkName key with
      | error _ => exact run_error rfl
      | ok _ =>
      refine (run_ok rfl).trans ?_
      cases s.prepared with
      | error _ => exact run_error rfl
      | ok _ =>
      refine (run_ok rfl).trans ?_
      dsimp only
      cases opened : nativeOpen (mpiFlags (if append then .update else .write))
          (⟨[], false⟩ : MpiFile α) s.opens before with
      | mk file success =>
      cases file with
      | none => exact run_error (openFile_error opened (.inl rfl))
      | some file => cases success with
        | false => exact run_error (openFile_error opened (.inr rfl))
        | true =>
          refine (run_ok (openFile_ok opened)).trans ?_
          dsimp only
          cases file.checkTarget append key with
          | error _ => exact run_error rfl
          | ok _ => rfl

/-- **`NamedCollection`** for both MPI writes. -/
theorem mpiWrite_contract (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before after : Option (MpiFile α))
    (ok : (mpiWrite count append key value s).run before = (.ok (), after)) :
    NamedCollection (if append then .append else .create) key value (before.map MpiFile.entries)
      (after.map MpiFile.entries) := by
  rw [mpiWrite_run] at ok
  cases hh : s.headerOk with
  | false =>
    simp only [hh, Bool.not_false, ↓reduceIte] at ok
    cases congrArg Prod.fst ok
  | true =>
    simp only [hh, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at ok
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte] at ok
      cases congrArg Prod.fst ok
    · simp only [hz, ↓reduceIte] at ok
      cases name : checkName key with
      | error _ => rw [name] at ok; cases congrArg Prod.fst ok
      | ok _ =>
        cases prepared : s.prepared with
        | error _ => rw [name, prepared] at ok; cases congrArg Prod.fst ok
        | ok _ =>
          rw [name, prepared] at ok
          dsimp only at ok
          cases opened : nativeOpen (mpiFlags (if append then .update else .write))
              (⟨[], false⟩ : MpiFile α) s.opens before with
          | mk file success =>
          rw [opened] at ok
          cases file with
          | none => cases congrArg Prod.fst ok
          | some file => cases success with
            | false => cases congrArg Prod.fst ok
            | true =>
            dsimp only at ok
            cases target : file.checkTarget append key with
            | error _ => rw [target] at ok; cases congrArg Prod.fst ok
            | ok _ =>
            rw [target] at ok
            obtain ⟨finished, stored⟩ := Prod.mk.inj ok
            have transfer : s.transfer.isOk = true := by
              unfold Steps.finish at finished
              cases h : s.transfer with
              | ok _ => rfl
              | error _ => rw [h] at finished; cases finished
            rw [transfer] at stored
            subst stored
            refine ⟨checkName_ok name, ?_⟩
            cases append with
            | false =>
              obtain ⟨rfl, rfl⟩ := open_new _ _ _ _ opened
              exact ⟨rfl, rfl⟩
            | true =>
              obtain rfl := open_existing _ _ _ _ opened
              refine ⟨file.entries, rfl, fun mem => ?_, rfl⟩
              obtain ⟨e, he, eq⟩ := List.mem_map.mp mem
              unfold MpiFile.checkTarget at target
              simp only [Bool.not_true, Bool.false_eq_true, ite_false] at target
              split_ifs at target with _ fresh
              exact fresh (List.any_eq_true.mpr ⟨e, he, beq_iff_eq.mpr eq⟩)

/-- A refused target leaves the container as it was. -/
theorem mpiWrite_refused (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before after : Option (MpiFile α)) (e : NamedError)
    (refused : e = .empty ∨ e = .invalidName ∨ e = .invalidTail ∨ e = .duplicateName)
    (failed : (mpiWrite count append key value s).run before = (.error e, after)) :
    after = before := by
  rw [mpiWrite_run] at failed
  cases hh : s.headerOk with
  | false =>
    simp only [hh, Bool.not_false, ↓reduceIte] at failed
    exact (congrArg Prod.snd failed).symm
  | true =>
    simp only [hh, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at failed
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte] at failed
      exact (congrArg Prod.snd failed).symm
    · simp only [hz, ↓reduceIte] at failed
      cases name : checkName key with
      | error _ => rw [name] at failed; exact (congrArg Prod.snd failed).symm
      | ok _ =>
        cases prepared : s.prepared with
        | error _ => rw [name, prepared] at failed; exact (congrArg Prod.snd failed).symm
        | ok _ =>
          rw [name, prepared] at failed
          dsimp only at failed
          cases opened : nativeOpen (mpiFlags (if append then .update else .write))
              (⟨[], false⟩ : MpiFile α) s.opens before with
          | mk file success =>
          rw [opened] at failed
          have io (f : Failure) (h : (Except.error (.io f) : Except NamedError Unit) = .error e) :
              False := by
            cases h; rcases refused with h | h | h | h <;> cases h
          cases file with
          | none => exact (io _ (congrArg Prod.fst failed)).elim
          | some file => cases success with
            | false => exact (io _ (congrArg Prod.fst failed)).elim
            | true =>
            dsimp only at failed
            cases target : file.checkTarget append key with
            | ok _ =>
              rw [target] at failed
              have h := congrArg Prod.fst failed
              dsimp only [Steps.finish] at h
              cases t : s.transfer with
              | error f => rw [t] at h; exact (io _ h).elim
              | ok _ =>
                cases c : s.cleanup with
                | error f => rw [t, c] at h; exact (io _ h).elim
                | ok _ => rw [t, c] at h; cases h
            | error _ =>
              rw [target] at failed
              cases append with
              | false => cases target
              | true =>
                obtain rfl := open_existing _ _ _ _ opened
                exact (congrArg Prod.snd failed).symm

/-- **`NamedCollection`** for `read_mpi_named_collection`. A damaged tail does not hide a record. -/
theorem mpiRead_contract (count : ℕ) (key : String) (value : α) (s : Steps)
    (before after : Option (MpiFile α)) (ok : (mpiRead count key s).run before = (.ok value, after)) :
    NamedCollection .read key value (before.map MpiFile.entries) (after.map MpiFile.entries) := by
  unfold mpiRead at ok
  cases hh : s.headerOk with
  | false =>
    simp only [hh, Bool.not_false, ↓reduceIte] at ok
    cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
  | true =>
    simp only [hh, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at ok
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte] at ok
      cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
    · simp only [hz, ↓reduceIte] at ok
      cases name : checkName key with
      | error _ => rw [name] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
      | ok _ =>
        rw [name] at ok
        replace ok := (check_ok _ _ _).symm.trans ok
        cases prepared : s.prepared with
        | error _ =>
          rw [prepared] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
        | ok _ =>
          rw [prepared] at ok
          replace ok := (check_ok _ _ _).symm.trans ok
          cases opened : nativeOpen (mpiFlags .read) (⟨[], false⟩ : MpiFile α) s.opens before with
          | mk file success =>
          cases file with
          | none =>
            cases congrArg Prod.fst ((run_error (openFile_error opened (.inl rfl))).symm.trans ok)
          | some file => cases success with
            | false =>
              cases congrArg Prod.fst ((run_error (openFile_error opened (.inr rfl))).symm.trans ok)
            | true =>
            replace ok := (run_ok (openFile_ok opened)).symm.trans ok
            obtain rfl := open_existing _ _ _ _ opened
            cases found : file.find key with
            | error _ =>
              rw [found] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
            | ok v =>
            rw [found] at ok
            replace ok := (check_ok _ _ _).symm.trans ok
            cases finished : s.finish with
            | error _ =>
              rw [finished] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
            | ok _ =>
            rw [finished] at ok
            replace ok := (check_ok _ _ _).symm.trans ok
            obtain ⟨h, stored⟩ := Prod.mk.inj ok
            cases h
            subst stored
            refine ⟨checkName_ok name, rfl, file.entries, rfl, ?_⟩
            unfold MpiFile.find at found
            split at found
            · cases found
            · rename_i e hit
              cases found
              have key_eq := beq_iff_eq.mp
                (List.find?_some (p := fun e : String × α => e.1 == key) hit)
              rw [← key_eq]
              exact List.mem_of_find?_eq_some hit

/-! ## HDF5 -/

/-- One digit of `0123456789abcdef`. -/
def hexDigit (nibble : ℕ) : UInt8 := UInt8.ofNat (if nibble < 10 then 48 + nibble else 87 + nibble)

/-- `named_link_component`: two hexadecimal digits for each byte of the name. -/
def hexLink (key : String) : Bytes :=
  key.toUTF8.data.toList.flatMap fun byte =>
    [hexDigit (byte.toNat / 16), hexDigit (byte.toNat % 16)]

lemma hexDigit_injective {a b : ℕ} (ha : a < 16) (hb : b < 16) (h : hexDigit a = hexDigit b) :
    a = b := by
  revert h; interval_cases a <;> interval_cases b <;> decide

/-- Different names have different links, so a present link means a present name. -/
theorem hexLink_injective : Function.Injective hexLink := by
  intro a b h
  have bytes : ∀ xs ys : Bytes, (xs.flatMap fun byte =>
      [hexDigit (byte.toNat / 16), hexDigit (byte.toNat % 16)]) = (ys.flatMap fun byte =>
      [hexDigit (byte.toNat / 16), hexDigit (byte.toNat % 16)]) → xs = ys := by
    intro xs
    induction xs with
    | nil => intro ys h; cases ys with
      | nil => rfl
      | cons => cases h
    | cons x xs ih => intro ys h; cases ys with
      | nil => cases h
      | cons y ys =>
        simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.cons.injEq] at h
        have hx := x.toNat_lt
        have hy := y.toNat_lt
        have high := hexDigit_injective (by omega) (by omega) h.1
        have low := hexDigit_injective (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) h.2.1
        rw [ih ys h.2.2, UInt8.toNat_inj.mp (show x.toNat = y.toNat by omega)]
  exact String.toByteArray_inj.mp (ByteArray.ext (Array.toList_inj.mp (bytes _ _ h)))

/-- One dataset of `/pencil_io_named_v4`: its link, the original-name attribute, and whether its
commit attribute holds the marker. -/
structure Dataset (α : Type) where
  link : Bytes
  name : String
  committed : Bool
  value : α

abbrev Hdf5File (α : Type) := List (Dataset α)

/-- The committed datasets by name. -/
def entries (file : Hdf5File α) : List (String × α) :=
  file.filterMap fun d => if d.committed then some (d.name, d.value) else none

/-- Every dataset is under the link of its name, as the writer leaves it. -/
def Linked (file : Hdf5File α) : Prop := ∀ d ∈ file, d.link = hexLink d.name

/-- A write adds nothing, a dataset without the marker, or the committed dataset. -/
def writeDataset (file : Hdf5File α) (key : String) (value : α) : WriteImage → Hdf5File α
  | .unchanged => file
  | .incomplete => file ++ [⟨hexLink key, key, false, value⟩]
  | .committed => file ++ [⟨hexLink key, key, true, value⟩]

/-- `check_named_absent`, which opens and closes the file on its own. -/
def checkAbsent (append : Bool) (key : String) (works : Bool) : Program (Hdf5File α) Unit :=
  if append then do
    let file ← openFile (mpiFlags .update) [] works
    check (if file.any fun d => d.link == hexLink key then .error .duplicateName else .ok ())
  else check (.ok ())

/-- `hdf5_named_write`. The five header words with `count` agree first, then a zero count is
`Empty` and `checkName`; an append opens the file for update, as `H5F_ACC_RDWR` does. -/
def hdf5Write (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps) :
    Program (Hdf5File α) Unit := do
  check (if !s.headerOk then .error (.io .collectiveDescriptorMismatch)
    else if count = 0 then .error .empty else checkName key)
  check (s.prepared.mapError .io)
  checkAbsent append key s.opens
  let file ← openFile (if append then mpiFlags .update else hdf5CreateFlags) [] s.opens
  set (some (writeDataset file key value (if s.transfer.isOk then .committed else s.image)))
  check s.finish

/-- The lookup of `read_hdf5_inner`: the link, the original name, then the marker. Rust compares the
scalar attributes (version, ranks, type and width) between the last two; here they belong to
`Steps.transfer`, so a dataset that fails there and at the marker has another error class. Both
compare the shapes after the marker. -/
def findDataset (file : Hdf5File α) (key : String) : Except NamedError α :=
  match file.find? fun d => d.link == hexLink key with
  | none => .error .notFound
  | some d =>
    if d.name ≠ key then .error (.io .metadataMismatch)
    else if !d.committed then .error (.io .incompleteFile)
    else .ok d.value

/-- `hdf5_named_read`. The header agreement, count and name come before the prepared steps. -/
def hdf5Read (count : ℕ) (key : String) (s : Steps) : Program (Hdf5File α) α := do
  check (if !s.headerOk then .error (.io .collectiveDescriptorMismatch)
    else if count = 0 then .error .empty else checkName key)
  check (s.prepared.mapError .io)
  let file ← openFile (mpiFlags .read) [] s.opens
  let value ← check (findDataset file key)
  check s.finish
  return value

/-- The absence check of an append passes exactly on a file without the link, and changes
nothing. -/
lemma checkAbsent_run (key : String) (works : Bool) (before : Option (Hdf5File α)) :
    ((checkAbsent true key works).run before = (.ok (), before) ∧ works = true ∧
      ∃ file, before = some file ∧ (file.any fun d => d.link == hexLink key) = false) ∨
    ∃ e, (checkAbsent true key works).run before = (.error e, before) := by
  cases before with
  | none =>
    exact .inr ⟨_, run_error (openFile_error (file := none) (success := false) rfl (.inl rfl))⟩
  | some file => cases works with
    | false =>
      exact .inr ⟨_, run_error
        (openFile_error (file := some file) (success := false) rfl (.inr rfl))⟩
    | true =>
      have run : (checkAbsent true key true).run (some file) = (check (if file.any fun d =>
          d.link == hexLink key then .error .duplicateName else .ok ())).run (some file) :=
        run_ok (openFile_ok rfl)
      rw [run]
      cases found : file.any fun d => d.link == hexLink key with
      | true => exact .inr ⟨_, rfl⟩
      | false => exact .inl ⟨rfl, rfl, file, rfl, found⟩

/-- **`NamedCollection`** for both HDF5 writes, on a file whose links follow from the names. A new
file and every write keep that property. -/
theorem hdf5Write_contract (count : ℕ) (append : Bool) (key : String) (value : α) (s : Steps)
    (before after : Option (Hdf5File α)) (linked : ∀ file ∈ before, Linked file)
    (ok : (hdf5Write count append key value s).run before = (.ok (), after)) :
    NamedCollection (if append then .append else .create) key value (before.map entries)
      (after.map entries) ∧ ∀ file ∈ after, Linked file := by
  unfold hdf5Write at ok
  cases hh : s.headerOk with
  | false =>
    simp only [hh, Bool.not_false, ↓reduceIte] at ok
    cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
  | true =>
    simp only [hh, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at ok
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte] at ok
      cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
    · simp only [hz, ↓reduceIte] at ok
      cases name : checkName key with
      | error _ => rw [name] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
      | ok _ =>
  rw [name] at ok
  replace ok := (check_ok _ _ _).symm.trans ok
  cases prepared : s.prepared with
  | error _ => rw [prepared] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
  | ok _ =>
  rw [prepared] at ok
  replace ok := (check_ok _ _ _).symm.trans ok
  have write (file : Hdf5File α) (h : ((set (some (writeDataset file key value
      (if s.transfer.isOk then .committed else s.image))) >>= fun _ => check s.finish :
        Program (Hdf5File α) Unit)).run (some file) = (.ok (), after)) :
      after = some (writeDataset file key value .committed) := by
    obtain ⟨finished, stored⟩ := Prod.mk.inj h
    have transfer : s.transfer.isOk = true := by
      change s.finish = _ at finished
      unfold Steps.finish at finished
      cases h : s.transfer with
      | ok _ => rfl
      | error _ => rw [h] at finished; cases finished
    rw [transfer] at stored
    exact stored.symm
  have extended (file : Hdf5File α) (old : Linked file) :
      Linked (writeDataset file key value .committed) := by
    intro d hd
    rcases List.mem_append.mp hd with h | h
    · exact old d h
    · rw [List.mem_singleton.mp h]
  have added (file : Hdf5File α) : entries (writeDataset file key value .committed) =
      entries file ++ [(key, value)] := by
    unfold entries writeDataset; rw [List.filterMap_append]; rfl
  cases append with
  | false =>
    replace ok := (check_ok _ _ _).symm.trans ok
    cases before with
    | some file =>
      cases congrArg Prod.fst ((run_error (openFile_error (file := some file) (success := false) rfl
        (.inr rfl))).symm.trans ok)
    | none => cases opens : s.opens with
      | false =>
        rw [opens] at ok
        cases congrArg Prod.fst ((run_error (openFile_error (file := none) (success := false) rfl
          (.inl rfl))).symm.trans ok)
      | true =>
        rw [opens] at ok
        replace ok := (run_ok (openFile_ok (file := []) rfl)).symm.trans ok
        obtain rfl := write [] ok
        refine ⟨⟨checkName_ok name, rfl, congrArg some (added [])⟩, ?_⟩
        rintro _ ⟨⟩
        exact extended [] fun _ h => (by cases h)
  | true =>
    rcases checkAbsent_run key s.opens before with ⟨passed, opens, file, rfl, absent⟩ | ⟨e, failed⟩
    swap
    · cases congrArg Prod.fst ((run_error failed).symm.trans ok)
    replace ok := (run_ok passed).symm.trans ok
    rw [opens] at ok
    replace ok := (run_ok (openFile_ok (file := file) rfl)).symm.trans ok
    obtain rfl := write file ok
    have old := linked file rfl
    refine ⟨⟨checkName_ok name, entries file, rfl, fun mem => ?_, congrArg some (added file)⟩, ?_⟩
    · obtain ⟨e, he, eq⟩ := List.mem_map.mp mem
      obtain ⟨d, hd, found⟩ := List.mem_filterMap.mp he
      split at found
      · cases found
        rw [List.any_eq_false] at absent
        exact absent d hd (beq_iff_eq.mpr (by rw [old d hd, ← eq]))
      · cases found
    · rintro _ ⟨⟩
      exact extended file old

/-- **`NamedCollection`** for `read_hdf5_named_collection`. -/
theorem hdf5Read_contract (count : ℕ) (key : String) (value : α) (s : Steps)
    (before after : Option (Hdf5File α))
    (ok : (hdf5Read count key s).run before = (.ok value, after)) :
    NamedCollection .read key value (before.map entries) (after.map entries) := by
  unfold hdf5Read at ok
  cases hh : s.headerOk with
  | false =>
    simp only [hh, Bool.not_false, ↓reduceIte] at ok
    cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
  | true =>
    simp only [hh, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at ok
    by_cases hz : count = 0
    · simp only [hz, ↓reduceIte] at ok
      cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
    · simp only [hz, ↓reduceIte] at ok
      cases name : checkName key with
      | error _ => rw [name] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
      | ok _ =>
  rw [name] at ok
  replace ok := (check_ok _ _ _).symm.trans ok
  cases prepared : s.prepared with
  | error _ => rw [prepared] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
  | ok _ =>
  rw [prepared] at ok
  replace ok := (check_ok _ _ _).symm.trans ok
  cases opened : nativeOpen (mpiFlags .read) ([] : Hdf5File α) s.opens before with
  | mk file success =>
  cases file with
  | none => cases congrArg Prod.fst ((run_error (openFile_error opened (.inl rfl))).symm.trans ok)
  | some file => cases success with
    | false =>
      cases congrArg Prod.fst ((run_error (openFile_error opened (.inr rfl))).symm.trans ok)
    | true =>
    replace ok := (run_ok (openFile_ok opened)).symm.trans ok
    obtain rfl := open_existing _ _ _ _ opened
    cases found : findDataset file key with
    | error _ => rw [found] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
    | ok v =>
    rw [found] at ok
    replace ok := (check_ok _ _ _).symm.trans ok
    cases finished : s.finish with
    | error _ => rw [finished] at ok; cases congrArg Prod.fst ((check_error _ _ _).symm.trans ok)
    | ok _ =>
    rw [finished] at ok
    replace ok := (check_ok _ _ _).symm.trans ok
    obtain ⟨h, stored⟩ := Prod.mk.inj ok
    cases h
    subst stored
    refine ⟨checkName_ok name, rfl, entries file, rfl, ?_⟩
    unfold findDataset at found
    split at found
    · cases found
    · rename_i d hit
      split_ifs at found with other uncommitted
      cases found
      refine List.mem_filterMap.mpr ⟨d, List.mem_of_find?_eq_some hit, ?_⟩
      rw [ite_eq_left (by simpa using uncommitted), not_not.mp other]

end PencilSpec.Algorithm.Io.NamedCollections
