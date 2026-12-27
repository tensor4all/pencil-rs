import PencilSpec.Algorithm.Io.AgreementEntry

/-! Named calls of the I/O agreements on two ranks: one that succeeds and one for each way to be
rejected. `![a, b]` gives the values of ranks 0 and 1. -/
namespace PencilSpec.Algorithm.Io.AgreementWitness

open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm.Io.Agreement PencilSpec.Algorithm.Io.AgreementEntry

/-! ## The primary descriptor -/

/-- A `4 × 3` array of `f64`, cut along axis 1 over two ranks, written to `/a`. -/
def primary : Primary := ⟨1, some [47, 97], [4, 3], [], [2], [1], [0, 1], 10, 8, true⟩

theorem descriptor_accepted (r : Fin 2) : descriptorAgreement (fun _ => primary) r = .ok () := by
  revert r; decide +kernel

/-- Two operations; a path that rank 1 cannot give as bytes; a NUL; another path of the same length;
a gather buffer that rank 1 cannot allocate. -/
theorem descriptor_rejected :
    (∀ r : Fin 2, descriptorAgreement ![primary, { primary with operation := 2 }] r =
      .error .collectiveDescriptorMismatch) ∧
    descriptorAgreement ![primary, { primary with path := none }] 0 =
      .error .collectiveDescriptorMismatch ∧
    descriptorAgreement ![primary, { primary with path := none }] 1 = .error .invalidPath ∧
    (∀ r : Fin 2, descriptorAgreement (fun _ => { primary with path := some [47, 0] }) r =
      .error .invalidPath) ∧
    (∀ r : Fin 2, descriptorAgreement ![primary, { primary with path := some [47, 98] }] r =
      .error .collectiveDescriptorMismatch) ∧
    descriptorAgreement ![primary, { primary with allocates := false }] 0 =
      .error .collectivePrecondition ∧
    descriptorAgreement ![primary, { primary with allocates := false }] 1 =
      .error .allocationFailed := by
  decide +kernel

/-- A path of 64 KiB or more leaves no room for the other fields. -/
theorem descriptor_too_long (k : ℕ) (long : 64 * 1024 ≤ k) :
    ({ primary with path := some (List.replicate k 97) } : Primary).build = .error .sizeLimit := by
  rw [Primary.build_eq]
  have size : ({ primary with path := some (List.replicate k 97) } : Primary).input.byteLen =
      k + 120 := by
    simp [Primary.input, Primary.fields, le64_length, primary]; omega
  have error : ({ primary with path := some (List.replicate k 97) } :
      Primary).input.localError = some .sizeLimit := by
    unfold PrimaryDescriptorInput.localError
    rw [size, ite_eq_right (by simp [Primary.input]),
      ite_eq_left (show PublicPerRankDescriptorMax < k + 120 from
        Nat.lt_of_le_of_lt long (Nat.lt_add_of_pos_right (by decide)))]
  rw [error]

/-- A descriptor that only rank 1 cannot build: rank 1 returns its own error, and rank 0 a
mismatch. -/
lemma one_bad_descriptor (calls : Fin 2 → Primary) (e : PreAgreementError)
    (good : (calls 0).build.isOk = true) (bad : (calls 1).build = .error e) :
    descriptorAgreement calls 1 = .error e ∧
    descriptorAgreement calls 0 = .error .collectiveDescriptorMismatch := by
  have mixed : ¬ valuesEqual (fun s => (![0x494f0000, (calls s).operation, 4,
      (match (calls s).build with | .ok bytes => bytes.length | .error _ => 0),
      if (calls s).build.isOk then 1 else 0] : Fin 5 → ℕ)) := fun h => by
    have flag := congrFun ((valuesEqual_iff _).mp h 0 1) 4
    change (if (calls 0).build.isOk then 1 else 0) = if (calls 1).build.isOk then 1 else 0 at flag
    rw [good, bad] at flag; cases flag
  unfold descriptorAgreement
  dsimp only
  refine ⟨(ite_eq_left mixed).trans (by rw [bad]), (ite_eq_left mixed).trans ?_⟩
  cases h : (calls 0).build with
  | ok _ => rfl
  | error _ => rw [h] at good; cases good

theorem descriptor_size_limit (k : ℕ) (long : 64 * 1024 ≤ k) :
    let calls := ![primary, { primary with path := some (List.replicate k 97) }]
    descriptorAgreement calls 1 = .error .sizeLimit ∧
    descriptorAgreement calls 0 = .error .collectiveDescriptorMismatch :=
  one_bad_descriptor _ _ (show primary.build.isOk = true by decide +kernel)
    (descriptor_too_long k long)

/-- 1025 ranks with 64 KiB each exceed 64 MiB. -/
theorem gather_too_long (r : Fin 1025) :
    gatherAgreed (fun _ => List.replicate (64 * 1024) 0) (fun _ => true) r = .error .sizeLimit := by
  unfold gatherAgreed withinLimit
  exact ite_eq_left (by rw [List.length_replicate]; decide)

/-! ## Options -/

/-- The hints `a = 1` and `b = 2`, in this order. -/
def options : Controls := ⟨1, [([97], [49]), ([98], [50])], [], 256, 1024, true, true⟩

theorem options_accepted (r : Fin 2) : agreeControls (fun _ => options) r = .ok () := by
  revert r; decide +kernel

/-- A descriptor that rank 1 cannot allocate; hints out of order; another number of hints; another
mode; a gather buffer that rank 1 cannot allocate. -/
theorem options_rejected :
    agreeControls ![options, { options with builds := false }] 0 =
      .error .collectivePrecondition ∧
    agreeControls ![options, { options with builds := false }] 1 = .error .allocationFailed ∧
    (∀ r : Fin 2, agreeControls
      (fun _ => { options with hints := [([98], [50]), ([97], [49])] }) r =
      .error .invalidInput) ∧
    (∀ r : Fin 2, agreeControls ![options, { options with hints := [([97], [49])] }] r =
      .error .collectiveDescriptorMismatch) ∧
    (∀ r : Fin 2, agreeControls ![options, { options with mode := 0 }] r =
      .error .collectiveDescriptorMismatch) ∧
    agreeControls ![options, { options with allocates := false }] 0 =
      .error .collectivePrecondition ∧
    agreeControls ![options, { options with allocates := false }] 1 =
      .error .allocationFailed := by
  decide +kernel

/-- 8192 extra words and the two fixed ones take 16 bytes more than 64 KiB. -/
theorem options_too_long :
    ({ options with hints := [], extra := List.replicate 8192 0 } : Controls).build =
      .error .sizeLimit := by
  have size : ({ options with hints := [], extra := List.replicate 8192 0 } : Controls).size =
      none := by
    unfold Controls.size
    rw [ite_eq_right (by rw [List.length_replicate]; decide)]; rfl
  unfold Controls.build
  rw [size]

/-- Options that only rank 1 cannot serialize. -/
lemma one_bad_options (calls : Fin 2 → Controls) (e : PreAgreementError)
    (good : (calls 0).build.isOk = true) (bad : (calls 1).build = .error e) :
    agreeControls calls 1 = .error e ∧
    agreeControls calls 0 = .error .collectivePrecondition := by
  have mixed : ¬ phase (fun s => (calls s).build.isOk) = true := fun h => by
    have flag := (phase_iff _).mp h 1
    rw [bad] at flag; cases flag
  unfold agreeControls
  refine ⟨(ite_eq_left mixed).trans (by rw [bad]), (ite_eq_left mixed).trans ?_⟩
  cases h : (calls 0).build with
  | ok _ => rfl
  | error _ => rw [h] at good; cases good

theorem options_size_limit :
    let calls := ![options, { options with hints := [], extra := List.replicate 8192 0 }]
    agreeControls calls 1 = .error .sizeLimit ∧
    agreeControls calls 0 = .error .collectivePrecondition :=
  one_bad_options _ _ (show options.build.isOk = true by decide +kernel) options_too_long

/-! ## Paths, names and session descriptors -/

theorem path_accepted (r : Fin 2) : agreePath (fun _ => ⟨21, some [47, 97]⟩) r = .ok () := by
  revert r; decide +kernel

/-- Two operations; a path that is not bytes, empty, or has a NUL; another length; another byte. -/
theorem path_rejected :
    (∀ r : Fin 2, agreePath ![⟨21, some [47, 97]⟩, ⟨22, some [47, 97]⟩] r =
      .error .collectiveDescriptorMismatch) ∧
    agreePath (n := 2) ![⟨21, some [47, 97]⟩, ⟨21, none⟩] 0 =
      .error .collectiveDescriptorMismatch ∧
    agreePath (n := 2) ![⟨21, some [47, 97]⟩, ⟨21, none⟩] 1 = .error .invalidPath ∧
    (∀ r : Fin 2, agreePath (fun _ => ⟨21, some []⟩) r = .error .invalidPath) ∧
    (∀ r : Fin 2, agreePath (fun _ => ⟨21, some [47, 0]⟩) r = .error .invalidPath) ∧
    (∀ r : Fin 2, agreePath ![⟨21, some [47, 97]⟩, ⟨21, some [47]⟩] r =
      .error .collectiveDescriptorMismatch) ∧
    (∀ r : Fin 2, agreePath ![⟨21, some [47, 97]⟩, ⟨21, some [47, 98]⟩] r =
      .error .collectiveDescriptorMismatch) := by
  decide +kernel

/-- The same mismatches give other errors for a name and for a session descriptor. -/
theorem keys_witness :
    (∀ r : Fin 2, agreeName (fun _ => [97]) r = .ok ()) ∧
    (∀ r : Fin 2, agreeName ![[97], []] r = .error .invalidName) ∧
    (∀ r : Fin 2, agreeName ![[97], [97, 98]] r =
      .error (.io .collectiveDescriptorMismatch)) ∧
    (∀ r : Fin 2, agreeName ![[97], [98]] r = .error (.io .collectivePrecondition)) ∧
    (∀ r : Fin 2, agreeSessionKey (fun _ => [97]) r = .ok ()) ∧
    (∀ r : Fin 2, agreeSessionKey ![[97], [97, 98]] r =
      .error (.io .collectivePrecondition)) ∧
    (∀ r : Fin 2, agreeSessionKey ![[97], [98]] r = .error (.io .collectivePrecondition)) := by
  decide +kernel

/-! ## The whole call -/

/-- A write with options. -/
def call : Call := ⟨true, primary, none, some options, true, true, none, none⟩

/-- Both ranks run a call whose later part adds 1 to the state; the result and state of `r`. -/
def run (calls : Fin 2 → Call) (r : Fin 2) : Except PreAgreementError Unit × ℕ :=
  (entry calls (fun _ => ExceptT.mk (modify (· + 1) *> pure (.ok ()))) r).run (0 : ℕ)

theorem entry_accepted (r : Fin 2) :
    run (fun _ => call) r = (.ok (), 1) ∧
    run (fun _ => { call with options := none }) r = (.ok (), 1) := by
  revert r; decide +kernel

/-- One call for each agreement that can fail. The state is untouched. A byte limit on rank 1 also
reaches rank 0. -/
theorem entry_rejects :
    (∀ r, run ![call, { call with options := none }] r =
      (.error .collectiveDescriptorMismatch, 0)) ∧
    run ![call, { call with primary := { primary with path := none } }] 1 =
      (.error .invalidPath, 0) ∧
    (∀ r, run ![call, { call with prepared := some .byteLimit }] r = (.error .sizeLimit, 0)) ∧
    run ![call, { call with prepared := some (.other .allocationFailed) }] 0 =
      (.error .collectivePrecondition, 0) ∧
    run ![call, { call with prepared := some (.other .allocationFailed) }] 1 =
      (.error .allocationFailed, 0) ∧
    (∀ r, run ![call, { call with options := some { options with mode := 0 } }] r =
      (.error .collectiveDescriptorMismatch, 0)) ∧
    run ![call, { call with axesBuild := false }] 1 = (.error .allocationFailed, 0) ∧
    run ![call, { call with info := some .invalidInput }] 0 =
      (.error .collectivePrecondition, 0) ∧
    run ![call, { call with info := some .invalidInput }] 1 = (.error .invalidInput, 0) ∧
    run ![call, { call with staging := some .allocationFailed }] 1 =
      (.error .allocationFailed, 0) := by
  decide +kernel

end PencilSpec.Algorithm.Io.AgreementWitness
