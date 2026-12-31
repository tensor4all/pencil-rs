import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.AgreementEntry
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.Hdf5ControlsRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.AgreementLocalRefinement
import PencilSpec.Impl.Io.NamedRecordRefinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement

/-!
# Collective I/O agreement entry protocols composed under `MpiSemantics` (#445, PR 11e)

Finals for the seven agreement-entry protocol declarations:
- `agreeName_final` (`named_mpi.rs::agree_name`)
- `agreeSessionKey_final` (`hdf5_io.rs::agree_session_descriptor`)
- `agreeLocal_final` (`mpi_io.rs::agree_local`)
- `agreePrepared_final` (`mpi_io.rs::agree_prepared`)
- `prepareOptions_final` (`mpi_io.rs::prepare_mpi_options`)
- `gates_final` (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner`)
- `entry_final` (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner`)

Every final stages its kernel checks and MPI collectives strictly in Rust execution order: late
buffers, slices, allocations and collective outputs are bound only inside the branch that reaches
them.
-/

namespace PencilSpec.Impl.Io.AgreementEntryRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.Hdf5ControlKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.Hdf5ControlsRefinement
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Impl.Io.AgreementLocalRefinement
open PencilSpec.Impl.Io.NamedRecordRefinement
open PencilSpec.Impl.Io.AgreementProtocolRefinement

variable {k : ℕ} [NeZero k]

/-! ## Local helpers and kernel specifications -/

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

private lemma sup'_cast (f : Fin k → ℕ) :
    univ.sup' univ_nonempty (fun s => (f s : ℤ)) = ((univ.sup' univ_nonempty f : ℕ) : ℤ) :=
  (apply_sup'_eq_sup'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_max a b)).symm

private theorem max_session_descriptor_bytes_eq :
    ∃ m : Std.Usize, MAX_SESSION_DESCRIPTOR_BYTES = ok m ∧ m.val = 64 * 1024 := by
  unfold MAX_SESSION_DESCRIPTOR_BYTES
  apply wp_spec_to_exists
  have := usize_max_ge
  apply WP.spec_mono (Usize.mul_spec (x := 64#usize) (y := 1024#usize) (by simp; omega))
  intro z hz; simpa using hz

theorem session_descriptor_within_bound_spec (len : Std.Usize) :
    session_descriptor_within_bound len = ok (decide (len.val ≤ 64 * 1024)) := by
  obtain ⟨m, hm, hmv⟩ := max_session_descriptor_bytes_eq
  unfold session_descriptor_within_bound
  rw [hm, bind_ok]
  congr 1
  rw [decide_eq_decide, UScalar.le_equiv, hmv]

/-- Maps the model's `Option AgreementEntry.LocalError` to the kernel's `PreparationLocal`. -/
def preparationLocalOf : Option AgreementEntry.LocalError → PreparationLocal
  | none => .Ok
  | some .byteLimit => .PriorityLimit
  | some (.other _) => .OtherError

/-- The model's numeric state word (`0`, `1`, `2`) for `agreePrepared`. -/
def preparationStateNat : Option AgreementEntry.LocalError → ℕ
  | none => 0
  | some .byteLimit => 2
  | some (.other _) => 1

theorem preparation_state_word_spec (e : Option AgreementEntry.LocalError) :
    ∃ w : Std.I32, preparation_state_word (preparationLocalOf e) = ok w ∧
      w.val = (preparationStateNat e : ℤ) := by
  cases e with
  | none => exact ⟨0#i32, rfl, rfl⟩
  | some e' => cases e' with
    | byteLimit => exact ⟨2#i32, rfl, rfl⟩
    | other _ => exact ⟨1#i32, rfl, rfl⟩

theorem preparation_outcome_spec (reduced : Std.I32) :
    preparation_outcome reduced =
      ok (if reduced.val = 0 then .Ok
          else if reduced.val = 2 then .PriorityLimit
          else .Precondition) := by
  unfold preparation_outcome
  by_cases h0 : reduced = 0#i32
  · subst h0; rfl
  · have h0v : reduced.val ≠ 0 := fun h => h0 (IScalar.eq_of_val_eq h)
    by_cases h2 : reduced = 2#i32
    · subst h2; rfl
    · have h2v : reduced.val ≠ 2 := fun h => h2 (IScalar.eq_of_val_eq h)
      simp only [h0v, h2v, ↓reduceIte]
      split
      · exact absurd rfl h0
      · exact absurd rfl h2
      · rfl

/-- When no hints are present, `Agreement.agreeControls` is independent of `maxKey` and `maxVal`.
Used for `agree_decomposition`, whose Rust call passes `MPI_MAX_INFO_KEY`/`MPI_MAX_INFO_VAL` while
the model's `Call.axes` stores `0, 0`. -/
theorem agreeControls_no_hints_max_irrel (calls : Fin k → Agreement.Controls)
    (hempty : ∀ s, (calls s).hints = []) (mk mv : Fin k → ℕ) (r : Fin k) :
    Agreement.agreeControls (fun s => { calls s with maxKey := mk s, maxVal := mv s }) r =
      Agreement.agreeControls calls r := by
  have hbuild : ∀ s,
      ({ calls s with maxKey := mk s, maxVal := mv s } : Agreement.Controls).build =
        (calls s).build := by
    intro s
    unfold Agreement.Controls.build Agreement.Controls.size Agreement.Controls.bytes
    simp only [hempty s, Agreement.Controls.hintsOk]
  unfold Agreement.agreeControls
  simp only [hbuild]

/-! ## 1. `agreeName` (`named_mpi.rs::agree_name`) -/

/-- **`Agreement.agreeName`** (`named_mpi.rs::agree_name`): staged in execution order across:
1. `valid_name_bytes` (`valid_named_key_structure`, then `valid_utf8` only when valid) +
   `agree_phase` (`phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`);
2. single-word length `agree_values` (`values_equal_u64`);
3. `check_allgather_limit` (`allgather_total`);
4. `agree_byte_content` (`agreement_chunk_count`, `agreement_chunk_bounds`, `bytes_equal_u8`). -/
theorem agreeName_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (names : Fin k → Slice Std.U8) (r : Fin k) :
    ∃ (valid : Fin k → Bool) (wValid : Fin k → Std.I32),
      (∀ s,
        (∃ b, valid_named_key_structure (names s) = ok b ∧
          if b then valid_utf8 (names s) = ok (valid s) else valid s = false) ∧
        phase_word (valid s) = ok (wValid s)) ∧
      ∀ redValid : Std.I32,
        [redValid.val] = sem.allreduceMin (fun s => [(wValid s).val]) r →
        ∃ allValid, phase_passed redValid = ok allValid ∧
          if !allValid then
            Agreement.agreeName (fun s => toBytes (names s)) r = .error .invalidName
          else
            ∀ lenSlice : Fin k → Slice Std.U64,
              (∀ s, wireU64 (lenSlice s) = [((names s).length : ℤ)]) →
              ∀ minLen maxLen : Slice Std.U64,
                wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                  if !lenEq then
                    Agreement.agreeName (fun s => toBytes (names s)) r =
                      .error (.io .collectiveDescriptorMismatch)
                  else
                    (∀ s, (names s).length = (names r).length) ∧
                    ∃ lim, allgather_total (names r).len ranks = ok lim ∧
                      match lim with
                      | .Err _ =>
                          Agreement.agreeName (fun s => toBytes (names s)) r =
                            .error (.io .sizeLimit)
                      | .Ok total =>
                          total.val = (names r).length * k ∧
                          ∃ count, agreement_chunk_count (names r).len = ok count ∧
                            count.val = ((names r).length + 511) / 512 ∧
                            (∀ c : Std.Usize, c.val < count.val →
                              (∀ j < c.val,
                                chunkAgrees (fun s => toBytes (names s)) (names r).length j) →
                              ∃ start stop, agreement_chunk_bounds (names r).len c = ok (start, stop) ∧
                                start.val = c.val * 512 ∧
                                stop.val = start.val + min 512 ((names r).length - start.val) ∧
                                stop.val ≤ (names r).length ∧
                                ∀ chunk : Fin k → Slice Std.U8,
                                  (∀ s, toBytes (chunk s) =
                                    ((toBytes (names s)).drop start.val).take
                                      (stop.val - start.val)) →
                                  ∀ minBuf maxBuf : Slice Std.U8,
                                    wireU8 minBuf = sem.allreduceMin (fun s => wireU8 (chunk s)) r →
                                    wireU8 maxBuf = sem.allreduceMax (fun s => wireU8 (chunk s)) r →
                                    ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                      (eq = true ↔
                                        chunkAgrees (fun s => toBytes (names s)) (names r).length c.val) ∧
                                      (eq = false →
                                        Agreement.agreeName (fun s => toBytes (names s)) r =
                                          .error (.io .collectivePrecondition))) ∧
                            ((∀ c < count.val,
                                chunkAgrees (fun s => toBytes (names s)) (names r).length c) →
                              Agreement.agreeName (fun s => toBytes (names s)) r = .ok ()) := by
  let modelValid : Fin k → Bool := fun s => IoSession.NamedScan.validName (toBytes (names s))
  obtain ⟨wValid, hwValid, hphase⟩ := phase_final sem modelValid r
  refine ⟨modelValid, wValid, fun s => ⟨?_, hwValid s⟩, fun redValid hredValid => ?_⟩
  · obtain ⟨b, hb, hv⟩ := validName_final (names s)
    cases b with
    | false => exact ⟨false, hb, by simpa [modelValid] using hv.symm⟩
    | true =>
      obtain ⟨u, hu, rfl⟩ := hv
      exact ⟨true, hb, by simpa [modelValid] using hu⟩
  · refine ⟨Agreement.phase modelValid, hphase redValid hredValid, ?_⟩
    cases hp : Agreement.phase modelValid with
    | false =>
      simp only [Bool.not_false, ↓reduceIte]
      unfold Agreement.agreeName
      rw [ite_eq_left (by simp [modelValid, hp])]
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      intro lenSlice hlenSlice minLen maxLen hminLen hmaxLen
      have hlen1 : ∀ s, (lenSlice s).length = 1 := fun s => by
        have := congrArg List.length (hlenSlice s)
        simpa [wireU64, Slice.length] using this
      have hveq := valuesEqual_final sem lenSlice hlen1 r minLen maxLen hminLen hmaxLen
      have hval1 : (fun s (i : Fin 1) => ((lenSlice s).val[i.val]!).val) =
          fun s (_ : Fin 1) => (toBytes (names s)).length := by
        funext s i; fin_cases i
        have hi := congrArg (fun l => l.getD 0 0) (hlenSlice s)
        have hget : (wireU64 (lenSlice s)).getD 0 0 = (((lenSlice s).val[0]!).val : ℤ) := by
          unfold wireU64
          rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
          cases (lenSlice s).val[0]? <;> rfl
        rw [hget] at hi
        rw [toBytes_length]; exact Int.ofNat.inj hi
      rw [hval1] at hveq
      refine ⟨_, hveq, ?_⟩
      by_cases hle : Agreement.valuesEqual (fun s (_ : Fin 1) => (toBytes (names s)).length)
      · simp only [hle, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        have hsame : ∀ s, (names s).length = (names r).length := by
          intro s
          have hsr := congrFun ((Agreement.valuesEqual_iff _).mp hle s r) 0
          simpa only [toBytes_length] using hsr
        obtain ⟨lim, hlim, hlimVal⟩ := allgather_total_withinLimit_final (names r).len ranks
        rw [hranks, Slice.len_val] at hlimVal
        refine ⟨hsame, lim, hlim, ?_⟩
        cases lim with
        | Err e =>
          have hw : Agreement.withinLimit k (names r).length = false := by
            cases h : Agreement.withinLimit k (names r).length
            · rfl
            · rw [h] at hlimVal; simp [resultVal] at hlimVal
          unfold Agreement.agreeName
          rw [ite_eq_right (by simp [modelValid, hp]), ite_eq_right (not_not.mpr hle),
            toBytes_length, ite_eq_left (by rw [hw]; decide)]
        | Ok total =>
          have hw : Agreement.withinLimit k (names r).length = true := by
            cases h : Agreement.withinLimit k (names r).length
            · rw [h] at hlimVal; simp only [Bool.false_eq_true, ↓reduceIte, resultVal] at hlimVal
              split_ifs at hlimVal
            · rfl
          have htot : total.val = (names r).length * k := by
            rw [hw] at hlimVal
            simp only [↓reduceIte, resultVal, core.result.Result.Ok.injEq] at hlimVal
            exact hlimVal
          obtain ⟨count, hcount, hcv, hchunks, hiff⟩ :=
            contentEqual_final sem (names r).len names
              (fun s => by rw [Slice.len_val]; exact hsame s) r
          rw [Slice.len_val] at hcv hchunks hiff
          refine ⟨htot, count, hcount, hcv, fun c hc hprev => ?_, fun hall => ?_⟩
          · obtain ⟨start, stop, hb, hst, hsp, hle', hstep⟩ := hchunks c hc hprev
            refine ⟨start, stop, hb, hst, hsp, hle', fun chunk hchunk minBuf maxBuf hmin hmax => ?_⟩
            obtain ⟨eq, heq, hcb⟩ := hstep chunk hchunk minBuf maxBuf hmin hmax
            refine ⟨eq, heq, hcb, fun hf => ?_⟩
            have hnc : ¬ Agreement.contentEqual (fun s => toBytes (names s))
                (toBytes (names r)).length := by
              rw [toBytes_length, ← hiff]
              intro hall
              have := hcb.mpr (hall c.val hc)
              rw [hf] at this; cases this
            unfold Agreement.agreeName
            rw [ite_eq_right (by simp [modelValid, hp]), ite_eq_right (not_not.mpr hle),
              toBytes_length, ite_eq_right (by rw [hw]; decide),
              ite_eq_left (by rw [← toBytes_length (names r)]; exact hnc)]
          · have hc : Agreement.contentEqual (fun s => toBytes (names s))
                (toBytes (names r)).length := by
              rw [toBytes_length]; exact hiff.mp hall
            unfold Agreement.agreeName
            rw [ite_eq_right (by simp [modelValid, hp]), ite_eq_right (not_not.mpr hle),
              toBytes_length, ite_eq_right (by rw [hw]; decide),
              ite_eq_right (by rw [← toBytes_length (names r)]; exact not_not.mpr hc)]
      · simp only [hle, decide_false, Bool.not_false, ↓reduceIte]
        unfold Agreement.agreeName
        rw [ite_eq_right (by simp [modelValid, hp]), ite_eq_left hle]

/-! ## 2. `agreeSessionKey` (`hdf5_io.rs::agree_session_descriptor`) -/

/-- **`Agreement.agreeSessionKey`** (`hdf5_io.rs::agree_session_descriptor`): staged in execution
order across:
1. `session_descriptor_within_bound` (64 KiB) + `agree_phase` (`phase_word`, `MPI_Allreduce(MIN)`,
   `phase_passed`);
2. `agree_bytes` (`values_equal_u64` on length, then `agreement_chunk_count`,
   `agreement_chunk_bounds`, `bytes_equal_u8`), mapping any failure to `collectivePrecondition`. -/
theorem agreeSessionKey_final (sem : MpiSemantics k) (keys : Fin k → Slice Std.U8) (r : Fin k) :
    ∃ (within : Fin k → Bool) (wWithin : Fin k → Std.I32),
      (∀ s, session_descriptor_within_bound (keys s).len = ok (within s) ∧
        phase_word (within s) = ok (wWithin s)) ∧
      ∀ redWithin : Std.I32,
        [redWithin.val] = sem.allreduceMin (fun s => [(wWithin s).val]) r →
        ∃ allWithin, phase_passed redWithin = ok allWithin ∧
          if !allWithin then
            Agreement.agreeSessionKey (fun s => toBytes (keys s)) r =
              .error (.io .collectivePrecondition)
          else
            ∀ lenSlice : Fin k → Slice Std.U64,
              (∀ s, wireU64 (lenSlice s) = [((keys s).length : ℤ)]) →
              ∀ minLen maxLen : Slice Std.U64,
                wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                  if !lenEq then
                    Agreement.agreeSessionKey (fun s => toBytes (keys s)) r =
                      .error (.io .collectivePrecondition)
                  else
                    (∀ s, (keys s).length = (keys r).length) ∧
                    ∃ count, agreement_chunk_count (keys r).len = ok count ∧
                      count.val = ((keys r).length + 511) / 512 ∧
                      (∀ c : Std.Usize, c.val < count.val →
                        (∀ j < c.val,
                          chunkAgrees (fun s => toBytes (keys s)) (keys r).length j) →
                        ∃ start stop, agreement_chunk_bounds (keys r).len c = ok (start, stop) ∧
                          start.val = c.val * 512 ∧
                          stop.val = start.val + min 512 ((keys r).length - start.val) ∧
                          stop.val ≤ (keys r).length ∧
                          ∀ chunk : Fin k → Slice Std.U8,
                            (∀ s, toBytes (chunk s) =
                              ((toBytes (keys s)).drop start.val).take (stop.val - start.val)) →
                            ∀ minBuf maxBuf : Slice Std.U8,
                              wireU8 minBuf = sem.allreduceMin (fun s => wireU8 (chunk s)) r →
                              wireU8 maxBuf = sem.allreduceMax (fun s => wireU8 (chunk s)) r →
                              ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                (eq = true ↔
                                  chunkAgrees (fun s => toBytes (keys s)) (keys r).length c.val) ∧
                                (eq = false →
                                  Agreement.agreeSessionKey (fun s => toBytes (keys s)) r =
                                    .error (.io .collectivePrecondition))) ∧
                      ((∀ c < count.val,
                          chunkAgrees (fun s => toBytes (keys s)) (keys r).length c) →
                        Agreement.agreeSessionKey (fun s => toBytes (keys s)) r = .ok ()) := by
  let modelWithin : Fin k → Bool := fun s => decide ((toBytes (keys s)).length ≤ 64 * 1024)
  obtain ⟨wWithin, hwWithin, hphase⟩ := phase_final sem modelWithin r
  refine ⟨modelWithin, wWithin, fun s => ⟨?_, hwWithin s⟩, fun redWithin hredWithin => ?_⟩
  · rw [session_descriptor_within_bound_spec]
    simp only [modelWithin, toBytes_length, Slice.len_val]
  · refine ⟨Agreement.phase modelWithin, hphase redWithin hredWithin, ?_⟩
    cases hp : Agreement.phase modelWithin with
    | false =>
      simp only [Bool.not_false, ↓reduceIte]
      unfold Agreement.agreeSessionKey
      rw [ite_eq_left (by simp [modelWithin, hp])]
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      intro lenSlice hlenSlice minLen maxLen hminLen hmaxLen
      obtain ⟨lenEq, hveq, hrest⟩ :=
        agreeBytes_final sem keys r lenSlice hlenSlice minLen maxLen hminLen hmaxLen
      refine ⟨lenEq, hveq, ?_⟩
      cases lenEq with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hrest ⊢
        unfold Agreement.agreeSessionKey
        rw [ite_eq_right (by simp [modelWithin, hp]), hrest]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hrest ⊢
        obtain ⟨hsame, count, hcount, hcv, hchunks, hall⟩ := hrest
        refine ⟨hsame, count, hcount, hcv, fun c hc hprev => ?_, fun hgood => ?_⟩
        · obtain ⟨start, stop, hb, hst, hsp, hle', hstep⟩ := hchunks c hc hprev
          refine ⟨start, stop, hb, hst, hsp, hle', fun chunk hchunk minBuf maxBuf hmin hmax => ?_⟩
          obtain ⟨eq, heq, hcb, hfail⟩ := hstep chunk hchunk minBuf maxBuf hmin hmax
          refine ⟨eq, heq, hcb, fun hf => ?_⟩
          unfold Agreement.agreeSessionKey
          rw [ite_eq_right (by simp [modelWithin, hp]), hfail hf]
        · unfold Agreement.agreeSessionKey
          rw [ite_eq_right (by simp [modelWithin, hp]), hall hgood]

/-! ## 3. `agreeLocal` (`mpi_io.rs::agree_local`) -/

/-- **`AgreementEntry.agreeLocal`** (`mpi_io.rs::agree_local`): every rank passes `result.is_ok()`
to `agree_phase` (`phase_word` + `MPI_Allreduce(MIN, i32, 1)` + `phase_passed`); on failure, a
failing rank keeps its own local error and a succeeding rank returns `collectivePrecondition`. -/
theorem agreeLocal_final (sem : MpiSemantics k)
    (errors : Fin k → Option PreAgreementError) (r : Fin k) :
    ∃ word : Fin k → Std.I32,
      (∀ s, phase_word (errors s).isNone = ok (word s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        ∃ passed, phase_passed reduced = ok passed ∧
          AgreementEntry.agreeLocal errors r =
            if passed then .ok () else .error ((errors r).getD .collectivePrecondition) := by
  obtain ⟨word, hword, hphase⟩ := phase_final sem (fun s => (errors s).isNone) r
  refine ⟨word, hword, fun reduced hred => ?_⟩
  refine ⟨Agreement.phase (fun s => (errors s).isNone), hphase reduced hred, ?_⟩
  unfold AgreementEntry.agreeLocal
  cases Agreement.phase (fun s => (errors s).isNone) <;> rfl

/-! ## 4. `agreePrepared` (`mpi_io.rs::agree_prepared`) -/

/-- **`AgreementEntry.agreePrepared`** (`mpi_io.rs::agree_prepared`): every rank classifies its
local `Option<&IoError>` into `PreparationLocal` (`error-mapping`), sends `preparation_state_word`
to `MPI_Allreduce(MAX, i32, 1)`, and decodes via `preparation_outcome`: `0` succeeds, `2` returns
`SizeLimit` on every rank, and `1` preserves the local error on failing ranks or returns
`CollectivePrecondition`. -/
theorem agreePrepared_final (sem : MpiSemantics k)
    (errors : Fin k → Option AgreementEntry.LocalError) (r : Fin k) :
    ∃ word : Fin k → Std.I32,
      (∀ s, preparation_state_word (preparationLocalOf (errors s)) = ok (word s)) ∧
      ∀ reduced : Std.I32,
        [reduced.val] = sem.allreduceMax (fun s => [(word s).val]) r →
        ∃ outcome, preparation_outcome reduced = ok outcome ∧
          AgreementEntry.agreePrepared errors r =
            match outcome with
            | .Ok => .ok ()
            | .PriorityLimit => .error .sizeLimit
            | .Precondition => match errors r with
                | some (.other e) => .error e
                | _ => .error .collectivePrecondition := by
  choose word hword hval using fun s => preparation_state_word_spec (errors s)
  refine ⟨word, hword, fun reduced hred => ?_⟩
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hred
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hred
  have hmax : reduced.val = ((univ.sup' univ_nonempty fun s => preparationStateNat (errors s) : ℕ) : ℤ) := by
    rw [hred, ← sup'_cast]; simp [hval]
  rw [preparation_outcome_spec]
  refine ⟨_, rfl, ?_⟩
  let m := univ.sup' univ_nonempty fun s => preparationStateNat (errors s)
  unfold AgreementEntry.agreePrepared
  dsimp only
  change (match m with
    | 0 => Except.ok ()
    | 2 => Except.error PreAgreementError.sizeLimit
    | _ => match errors r with
        | some (.other e) => Except.error e
        | _ => Except.error PreAgreementError.collectivePrecondition) = _
  have hm_eq : reduced.val = (m : ℤ) := hmax
  rcases m with _ | _ | _ | m'
  · simp [hm_eq]
  · simp [hm_eq]
  · simp [hm_eq]
  · have h0' : ¬ reduced.val = 0 := by omega
    have h2' : ¬ reduced.val = 2 := by omega
    simp [h0', h2']

/-! ## 5. `prepareOptions` (`mpi_io.rs::prepare_mpi_options`) -/

/-- **`AgreementEntry.prepareOptions`** (`mpi_io.rs::prepare_mpi_options` under
`AgreedInputs::default()`): returns `.ok ()` immediately when `options = none`; otherwise runs
`agree_options` (`agreeControls` on `controls`), then `agree_decomposition` (`agreeControls` on
`axes` with `mode = 0`, `count = 0`, and native `max_key_a`/`max_val_a`), then `InfoGuard::new`
(`agreeLocal` on `info`). Every stage binds its inputs and collective outputs only when all earlier
stages succeed. -/
theorem prepareOptions_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (calls : Fin k → AgreementEntry.Call) (r : Fin k) :
    match (calls r).options with
    | none => AgreementEntry.prepareOptions calls r = .ok ()
    | some _ =>
      ∀ {H : Type} (inst : OptionHints H) (h : Fin k → H)
        (mode : Fin k → Std.U64) (extra : Fin k → Slice Std.U64)
        (count max_key max_val : Fin k → Std.Usize),
        (∀ s, (calls s).controls.mode = (mode s).val) →
        (∀ s, (calls s).controls.extra = (extra s).val.map (·.val)) →
        (∀ s, (count s).val = (calls s).controls.hints.length) →
        (∀ s, (calls s).controls.maxKey = (max_key s).val) →
        (∀ s, (calls s).controls.maxVal = (max_val s).val) →
        (∀ s, HintBytes inst (h s) (calls s).controls.hints) →
        ∀ (out : ∀ (s : Fin k) (sz : Std.Usize),
            (calls s).controls.size = some sz.val → (calls s).controls.builds = true → Slice Std.U8),
          (∀ s sz hs hb, (out s sz hs hb).length = sz.val) →
          ∃ (localRes : Fin k → Except PreAgreementError Agreement.Bytes)
            (wBuild : Fin k → Std.I32),
            (∀ s,
              (∃ sr, options_descriptor_size inst (extra s).len (h s) (count s) = ok sr ∧
                match sr with
                | .Err _ => localRes s = .error .sizeLimit
                | .Ok sz =>
                    ∃ hs : (calls s).controls.size = some sz.val,
                      if hb : (calls s).controls.builds then
                        ∃ valid out',
                          write_options_descriptor inst (out s sz hs hb)
                            (mode s) (extra s) (h s) (count s) (max_key s) (max_val s) =
                              ok (valid, out') ∧
                          localRes s = if valid then .ok (toBytes out') else .error .invalidInput
                      else
                        localRes s = .error .allocationFailed) ∧
              phase_word (localRes s).isOk = ok (wBuild s)) ∧
            ∀ redBuild : Std.I32,
              [redBuild.val] = sem.allreduceMin (fun s => [(wBuild s).val]) r →
              ∃ allBuilt, phase_passed redBuild = ok allBuilt ∧
                if !allBuilt then
                  AgreementEntry.prepareOptions calls r =
                    match localRes r with
                    | .error e => .error e
                    | .ok _ => .error .collectivePrecondition
                else
                  ∀ desc : Fin k → Slice Std.U8,
                    (∀ s, localRes s = .ok (toBytes (desc s))) →
                    ∀ lenSlice : Fin k → Slice Std.U64,
                      (∀ s, wireU64 (lenSlice s) = [((desc s).length : ℤ)]) →
                      ∀ minLen maxLen : Slice Std.U64,
                        wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                        wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                        ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                          if !lenEq then
                            AgreementEntry.prepareOptions calls r =
                              .error .collectiveDescriptorMismatch
                          else
                            ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                              match lim with
                              | .Err _ =>
                                  AgreementEntry.prepareOptions calls r = .error .sizeLimit
                              | .Ok total =>
                                  total.val = (desc r).length * k ∧
                                  ∃ wAlloc : Fin k → Std.I32,
                                    (∀ s, phase_word (calls s).controls.allocates = ok (wAlloc s)) ∧
                                    ∀ redAlloc : Std.I32,
                                      [redAlloc.val] = sem.allreduceMin (fun s => [(wAlloc s).val]) r →
                                      ∃ allocOk, phase_passed redAlloc = ok allocOk ∧
                                        if !allocOk then
                                          AgreementEntry.prepareOptions calls r =
                                            if (calls r).controls.allocates then
                                              .error .collectivePrecondition
                                            else .error .allocationFailed
                                        else
                                          ∀ gathered : Slice Std.U8,
                                            wireU8 gathered =
                                              sem.allgather (fun s => wireU8 (desc s)) r →
                                            ∃ eq, gathered_chunks_equal gathered (desc r) = ok eq ∧
                                              if !eq then
                                                AgreementEntry.prepareOptions calls r =
                                                  .error .collectiveDescriptorMismatch
                                              else
                                                -- Stage 2: `agree_decomposition` (`axes`)
                                                ∀ {HA : Type} (instA : OptionHints HA) (hA : Fin k → HA)
                                                  (axesExtra : Fin k → Slice Std.U64)
                                                  (max_key_a max_val_a : Fin k → Std.Usize),
                                                  (∀ s, (calls s).axes.extra = (axesExtra s).val.map (·.val)) →
                                                  (∀ s, HintBytes instA (hA s) []) →
                                                  ∀ (outA : ∀ (s : Fin k) (sz : Std.Usize),
                                                      (calls s).axes.size = some sz.val →
                                                      (calls s).axes.builds = true → Slice Std.U8),
                                                    (∀ s sz hs hb, (outA s sz hs hb).length = sz.val) →
                                                    ∃ (localResA : Fin k → Except PreAgreementError Agreement.Bytes)
                                                      (wBuildA : Fin k → Std.I32),
                                                      (∀ s,
                                                        (∃ srA, options_descriptor_size instA
                                                            (axesExtra s).len (hA s) 0#usize = ok srA ∧
                                                          match srA with
                                                          | .Err _ => localResA s = .error .sizeLimit
                                                          | .Ok szA =>
                                                              ∃ hsA : (calls s).axes.size = some szA.val,
                                                                if hbA : (calls s).axes.builds then
                                                                  ∃ validA outA',
                                                                    write_options_descriptor instA
                                                                      (outA s szA hsA hbA) 0#u64
                                                                      (axesExtra s) (hA s) 0#usize
                                                                      (max_key_a s) (max_val_a s) =
                                                                        ok (validA, outA') ∧
                                                                    localResA s =
                                                                      if validA then .ok (toBytes outA')
                                                                      else .error .invalidInput
                                                                else
                                                                  localResA s = .error .allocationFailed) ∧
                                                        phase_word (localResA s).isOk = ok (wBuildA s)) ∧
                                                      ∀ redBuildA : Std.I32,
                                                        [redBuildA.val] =
                                                          sem.allreduceMin (fun s => [(wBuildA s).val]) r →
                                                        ∃ allBuiltA, phase_passed redBuildA = ok allBuiltA ∧
                                                          if !allBuiltA then
                                                            AgreementEntry.prepareOptions calls r =
                                                              match localResA r with
                                                              | .error e => .error e
                                                              | .ok _ => .error .collectivePrecondition
                                                          else
                                                            ∀ descA : Fin k → Slice Std.U8,
                                                              (∀ s, localResA s = .ok (toBytes (descA s))) →
                                                              ∀ lenSliceA : Fin k → Slice Std.U64,
                                                                (∀ s, wireU64 (lenSliceA s) =
                                                                  [((descA s).length : ℤ)]) →
                                                                ∀ minLenA maxLenA : Slice Std.U64,
                                                                  wireU64 minLenA =
                                                                    sem.allreduceMin (fun s => wireU64 (lenSliceA s)) r →
                                                                  wireU64 maxLenA =
                                                                    sem.allreduceMax (fun s => wireU64 (lenSliceA s)) r →
                                                                  ∃ lenEqA, values_equal_u64 minLenA maxLenA = ok lenEqA ∧
                                                                    if !lenEqA then
                                                                      AgreementEntry.prepareOptions calls r =
                                                                        .error .collectiveDescriptorMismatch
                                                                    else
                                                                      ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                                                                        match limA with
                                                                        | .Err _ =>
                                                                            AgreementEntry.prepareOptions calls r =
                                                                              .error .sizeLimit
                                                                        | .Ok totalA =>
                                                                            totalA.val = (descA r).length * k ∧
                                                                            ∃ wAllocA : Fin k → Std.I32,
                                                                              (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                                                              ∀ redAllocA : Std.I32,
                                                                                [redAllocA.val] =
                                                                                  sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                                                                ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                                                                  if !allocOkA then
                                                                                    AgreementEntry.prepareOptions calls r =
                                                                                      if (calls r).axes.allocates then
                                                                                        .error .collectivePrecondition
                                                                                      else .error .allocationFailed
                                                                                  else
                                                                                    ∀ gatheredA : Slice Std.U8,
                                                                                      wireU8 gatheredA =
                                                                                        sem.allgather (fun s => wireU8 (descA s)) r →
                                                                                      ∃ eqA, gathered_chunks_equal gatheredA (descA r) = ok eqA ∧
                                                                                        if !eqA then
                                                                                          AgreementEntry.prepareOptions calls r =
                                                                                            .error .collectiveDescriptorMismatch
                                                                                        else
                                                                                          -- Stage 3: `InfoGuard::new` (`agreeLocal` on `info`)
                                                                                          ∃ wInfo : Fin k → Std.I32,
                                                                                            (∀ s, phase_word ((calls s).info).isNone = ok (wInfo s)) ∧
                                                                                            ∀ redInfo : Std.I32,
                                                                                              [redInfo.val] =
                                                                                                sem.allreduceMin (fun s => [(wInfo s).val]) r →
                                                                                              ∃ infoOk, phase_passed redInfo = ok infoOk ∧
                                                                                                AgreementEntry.prepareOptions calls r =
                                                                                                  if infoOk then .ok ()
                                                                                                  else .error (((calls r).info).getD .collectivePrecondition) := by
  cases hopt : (calls r).options with
  | none =>
    unfold AgreementEntry.prepareOptions
    rw [hopt]
  | some c0 =>
    intro H inst h mode extra count max_key max_val hmode hextra hcount hkey hval hans out hout
    have hpo : AgreementEntry.prepareOptions calls r = (do
        Agreement.agreeControls (fun s => (calls s).controls) r
        Agreement.agreeControls (fun s => (calls s).axes) r
        AgreementEntry.agreeLocal (fun s => (calls s).info) r) := by
      unfold AgreementEntry.prepareOptions; rw [hopt]
    obtain ⟨localRes, wBuild, hstage1, hrest1⟩ :=
      agreeControls_final sem ranks hranks inst h (fun s => (calls s).controls)
        mode extra count max_key max_val hmode hextra hcount hkey hval hans out hout r
    refine ⟨localRes, wBuild, hstage1, fun redBuild hredBuild => ?_⟩
    obtain ⟨allBuilt, hallBuilt, hbranch1⟩ := hrest1 redBuild hredBuild
    refine ⟨allBuilt, hallBuilt, ?_⟩
    cases allBuilt with
    | false =>
      simp only [Bool.not_false, ↓reduceIte] at hbranch1 ⊢
      rw [hpo, hbranch1]
      cases localRes r <;> rfl
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch1 ⊢
      intro desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
      obtain ⟨lenEq, hlenEq, hbranch2⟩ :=
        hbranch1 desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
      refine ⟨lenEq, hlenEq, ?_⟩
      cases lenEq with
      | false =>
        simp only [Bool.not_false, ↓reduceIte] at hbranch2 ⊢
        rw [hpo, hbranch2]; rfl
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch2 ⊢
        obtain ⟨lim, hlim, hbranch3⟩ := hbranch2
        refine ⟨lim, hlim, ?_⟩
        cases lim with
        | Err e => rw [hpo, hbranch3]; rfl
        | Ok total =>
          obtain ⟨htot, wAlloc, hwAlloc, hbranch4⟩ := hbranch3
          refine ⟨htot, wAlloc, hwAlloc, fun redAlloc hredAlloc => ?_⟩
          obtain ⟨allocOk, hallocOk, hbranch5⟩ := hbranch4 redAlloc hredAlloc
          refine ⟨allocOk, hallocOk, ?_⟩
          cases allocOk with
          | false =>
            simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbranch5 ⊢
            rw [hpo, hbranch5]; cases (calls r).controls.allocates <;> rfl
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch5 ⊢
            intro gathered hgathered
            obtain ⟨eq, heq, hbranch6⟩ := hbranch5 gathered hgathered
            refine ⟨eq, heq, ?_⟩
            cases eq with
            | false =>
              simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbranch6 ⊢
              rw [hpo, hbranch6]; rfl
            | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch6 ⊢
              -- Stage 2: `agree_decomposition` (`axes`)
              intro HA instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
              let axesCalls : Fin k → Agreement.Controls :=
                fun s => { (calls s).axes with
                  maxKey := (max_key_a s).val, maxVal := (max_val_a s).val }
              have haxes_irrel : Agreement.agreeControls axesCalls r =
                  Agreement.agreeControls (fun s => (calls s).axes) r :=
                agreeControls_no_hints_max_irrel (fun s => (calls s).axes)
                  (fun _ => rfl) (fun s => (max_key_a s).val) (fun s => (max_val_a s).val) r
              obtain ⟨localResA, wBuildA, hstageA, hrestA⟩ :=
                agreeControls_final sem ranks hranks instA hA axesCalls
                  (fun _ => 0#u64) axesExtra (fun _ => 0#usize) max_key_a max_val_a
                  (fun _ => rfl) hextraA (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
                  hansA outA houtA r
              refine ⟨localResA, wBuildA, hstageA, fun redBuildA hredBuildA => ?_⟩
              obtain ⟨allBuiltA, hallBuiltA, hbranchA1⟩ := hrestA redBuildA hredBuildA
              refine ⟨allBuiltA, hallBuiltA, ?_⟩
              cases allBuiltA with
              | false =>
                simp only [Bool.not_false, ↓reduceIte] at hbranchA1 ⊢
                rw [hpo, hbranch6]
                simp only [Bind.bind, Except.bind, ← haxes_irrel, hbranchA1]
                cases localResA r <;> rfl
              | true =>
                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranchA1 ⊢
                intro descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                obtain ⟨lenEqA, hlenEqA, hbranchA2⟩ :=
                  hbranchA1 descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                refine ⟨lenEqA, hlenEqA, ?_⟩
                cases lenEqA with
                | false =>
                  simp only [Bool.not_false, ↓reduceIte] at hbranchA2 ⊢
                  rw [hpo, hbranch6]
                  simp only [Bind.bind, Except.bind, ← haxes_irrel, hbranchA2]
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranchA2 ⊢
                  obtain ⟨limA, hlimA, hbranchA3⟩ := hbranchA2
                  refine ⟨limA, hlimA, ?_⟩
                  cases limA with
                  | Err e =>
                    rw [hpo, hbranch6]
                    simp only [Bind.bind, Except.bind, ← haxes_irrel, hbranchA3]
                  | Ok totalA =>
                    obtain ⟨htotA, wAllocA, hwAllocA, hbranchA4⟩ := hbranchA3
                    refine ⟨htotA, wAllocA, hwAllocA, fun redAllocA hredAllocA => ?_⟩
                    obtain ⟨allocOkA, hallocOkA, hbranchA5⟩ := hbranchA4 redAllocA hredAllocA
                    refine ⟨allocOkA, hallocOkA, ?_⟩
                    cases allocOkA with
                    | false =>
                      simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbranchA5 ⊢
                      rw [hpo, hbranch6]
                      simp only [Bind.bind, Except.bind, ← haxes_irrel, hbranchA5]
                      cases (calls r).axes.allocates <;> rfl
                    | true =>
                      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranchA5 ⊢
                      intro gatheredA hgatheredA
                      obtain ⟨eqA, heqA, hbranchA6⟩ := hbranchA5 gatheredA hgatheredA
                      refine ⟨eqA, heqA, ?_⟩
                      cases eqA with
                      | false =>
                        simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbranchA6 ⊢
                        rw [hpo, hbranch6]
                        simp only [Bind.bind, Except.bind, ← haxes_irrel, hbranchA6]
                      | true =>
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranchA6 ⊢
                        -- Stage 3: `InfoGuard::new` (`agreeLocal` on `info`)
                        obtain ⟨wInfo, hwInfo, hinfo⟩ :=
                          agreeLocal_final sem (fun s => (calls s).info) r
                        refine ⟨wInfo, hwInfo, fun redInfo hredInfo => ?_⟩
                        obtain ⟨infoOk, hinfoOk, hinfoRes⟩ := hinfo redInfo hredInfo
                        refine ⟨infoOk, hinfoOk, ?_⟩
                        rw [hpo, hbranch6]
                        simp only [Bind.bind, Except.bind, ← haxes_irrel, hbranchA6]
                        exact hinfoRes

/-! ## 6. `gates` (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner`) -/

/-- **`AgreementEntry.gates`** (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner` under
`AgreedInputs::default()`): staged in execution order across all four pre-open gates:
1. `mpi_call_operation` + `descriptor_agreement` (`primary_path_has_nul`,
   `write_primary_descriptor`, `primary_fixed_header`, `values_equal_u64`, `allgather_total`,
   `phase_word`, `phase_passed`, `gathered_chunks_equal`);
2. `agree_prepared` (`preparation_state_word`, `MPI_Allreduce(MAX)`, `preparation_outcome`);
3. `prepare_mpi_options` (skipped when `options = none`; otherwise `agree_controls` on `controls`,
   `agree_controls` on `axes`, and `InfoGuard::new` via `agree_phase`);
4. staging agreement (`agree_local` on `pack_view` for writes, `reserve_agreed` for reads:
   `phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`). -/
theorem gates_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (calls : Fin k → AgreementEntry.Call)
    (path : Fin k → Option (Slice Std.U8))
    (shape extra grid decomposition permutation : Fin k → Slice Std.Usize)
    (type_code : Fin k → Std.U64) (width : Fin k → Std.Usize)
    (hpath : ∀ s, (calls s).primary.path = (path s).map toBytes)
    (hshape : ∀ s, (calls s).primary.shape = vals (shape s))
    (hextra : ∀ s, (calls s).primary.extra = vals (extra s))
    (hgrid : ∀ s, (calls s).primary.grid = vals (grid s))
    (hdecomp : ∀ s, (calls s).primary.decomp = vals (decomposition s))
    (hperm : ∀ s, (calls s).primary.perm = vals (permutation s))
    (htype : ∀ s, (calls s).primary.typeCode = (type_code s).val)
    (hwidth : ∀ s, (calls s).primary.width = (width s).val)
    (out : ∀ (s : Fin k) (ps : Slice Std.U8),
      path s = some ps → (toBytes ps).contains 0 = false → Slice Std.U8)
    (hout : ∀ s ps hp hn, (out s ps hp hn).length = 64 * 1024)
    (r : Fin k) :
    ∃ (op : Fin k → Std.U64)
      (built : Fin k → Except PreAgreementError Agreement.Bytes)
      (localLen : Fin k → Std.Usize) (fixed : Fin k → Array Std.U64 5#usize),
      (∀ s,
        mpi_call_operation (calls s).write (calls s).options.isSome = ok (op s) ∧
        (match path s with
        | none => built s = .error .invalidPath ∧ localLen s = 0#usize
        | some _ => ∀ (ps : Slice Std.U8) (hps : path s = some ps),
            ∃ hasNul, ∃ hnul : primary_path_has_nul ps = ok hasNul,
              if hn : hasNul then
                built s = .error .invalidPath ∧ localLen s = 0#usize
              else
                ∃ wr out',
                  write_primary_descriptor (out s ps hps (by
                    rw [primary_path_has_nul_spec] at hnul
                    have heq := ok_inj hnul
                    rw [heq]; exact Bool.eq_false_iff.mpr hn))
                    ps (op s) (shape s) (extra s) (grid s) (decomposition s) (permutation s)
                    (type_code s) (width s) = ok (wr, out') ∧
                  match wr with
                  | .Err .SizeLimit => built s = .error .sizeLimit ∧ localLen s = 0#usize
                  | .Ok l => localLen s = l ∧ l.val ≤ out'.length ∧
                      built s = .ok ((toBytes out').take l.val)) ∧
        primary_fixed_header (op s) (localLen s) (built s).isOk = ok (fixed s)) ∧
      ∀ minFixed maxFixed : Slice Std.U64,
        wireU64 minFixed = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxFixed = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ fixedEq, values_equal_u64 minFixed maxFixed = ok fixedEq ∧
          if !fixedEq then
            AgreementEntry.gates calls r =
              match built r with
              | .error e => .error e
              | .ok _ => .error .collectiveDescriptorMismatch
          else
            match built r with
            | .error e => AgreementEntry.gates calls r = .error e
            | .ok _ =>
              ∀ desc : Fin k → Slice Std.U8,
                (∀ s, built s = .ok (toBytes (desc s))) →
                ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                  match lim with
                  | .Err _ => AgreementEntry.gates calls r = .error .sizeLimit
                  | .Ok total =>
                      total.val = (desc r).length * k ∧
                      ∃ wDesc : Fin k → Std.I32,
                        (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                        ∀ redDesc : Std.I32,
                          [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                          ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                            if !descAllocOk then
                              AgreementEntry.gates calls r =
                                if (calls r).primary.allocates then
                                  .error .collectivePrecondition
                                else .error .allocationFailed
                            else
                              ∀ gathered : Slice Std.U8,
                                wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                  if !descEq then
                                    AgreementEntry.gates calls r =
                                      .error .collectiveDescriptorMismatch
                                  else
                                    -- Stage 2: `agree_prepared`
                                    ∃ wPrep : Fin k → Std.I32,
                                      (∀ s, preparation_state_word (preparationLocalOf (calls s).prepared) = ok (wPrep s)) ∧
                                      ∀ redPrep : Std.I32,
                                        [redPrep.val] = sem.allreduceMax (fun s => [(wPrep s).val]) r →
                                        ∃ prepOut, preparation_outcome redPrep = ok prepOut ∧
                                          match prepOut with
                                          | .PriorityLimit =>
                                              AgreementEntry.gates calls r = .error .sizeLimit
                                          | .Precondition =>
                                              AgreementEntry.gates calls r =
                                                match (calls r).prepared with
                                                | some (.other e) => .error e
                                                | _ => .error .collectivePrecondition
                                          | .Ok =>
                                            -- Stage 3: `prepare_mpi_options`
                                            match (calls r).options with
                                            | none =>
                                              -- Stage 4: staging (`agree_local` / `reserve_agreed`)
                                              ∃ wStg : Fin k → Std.I32,
                                                (∀ s, phase_word ((calls s).staging).isNone = ok (wStg s)) ∧
                                                ∀ redStg : Std.I32,
                                                  [redStg.val] = sem.allreduceMin (fun s => [(wStg s).val]) r →
                                                  ∃ stgOk, phase_passed redStg = ok stgOk ∧
                                                    AgreementEntry.gates calls r =
                                                      if stgOk then .ok ()
                                                      else .error (((calls r).staging).getD .collectivePrecondition)
                                            | some _ =>
                                              ∀ {H : Type} (inst : OptionHints H) (h : Fin k → H)
                                                (mode : Fin k → Std.U64) (optExtra : Fin k → Slice Std.U64)
                                                (count max_key max_val : Fin k → Std.Usize),
                                                (∀ s, (calls s).controls.mode = (mode s).val) →
                                                (∀ s, (calls s).controls.extra = (optExtra s).val.map (·.val)) →
                                                (∀ s, (count s).val = (calls s).controls.hints.length) →
                                                (∀ s, (calls s).controls.maxKey = (max_key s).val) →
                                                (∀ s, (calls s).controls.maxVal = (max_val s).val) →
                                                (∀ s, HintBytes inst (h s) (calls s).controls.hints) →
                                                ∀ (outO : ∀ (s : Fin k) (sz : Std.Usize),
                                                    (calls s).controls.size = some sz.val →
                                                    (calls s).controls.builds = true → Slice Std.U8),
                                                  (∀ s sz hs hb, (outO s sz hs hb).length = sz.val) →
                                                  ∃ (localResO : Fin k → Except PreAgreementError Agreement.Bytes)
                                                    (wBuildO : Fin k → Std.I32),
                                                    (∀ s,
                                                      (∃ srO, options_descriptor_size inst (optExtra s).len (h s) (count s) = ok srO ∧
                                                        match srO with
                                                        | .Err _ => localResO s = .error .sizeLimit
                                                        | .Ok szO =>
                                                            ∃ hsO : (calls s).controls.size = some szO.val,
                                                              if hbO : (calls s).controls.builds then
                                                                ∃ validO outO',
                                                                  write_options_descriptor inst (outO s szO hsO hbO)
                                                                    (mode s) (optExtra s) (h s) (count s) (max_key s) (max_val s) =
                                                                      ok (validO, outO') ∧
                                                                  localResO s = if validO then .ok (toBytes outO') else .error .invalidInput
                                                              else
                                                                localResO s = .error .allocationFailed) ∧
                                                      phase_word (localResO s).isOk = ok (wBuildO s)) ∧
                                                    ∀ redBuildO : Std.I32,
                                                      [redBuildO.val] = sem.allreduceMin (fun s => [(wBuildO s).val]) r →
                                                      ∃ allBuiltO, phase_passed redBuildO = ok allBuiltO ∧
                                                        if !allBuiltO then
                                                          AgreementEntry.gates calls r =
                                                            match localResO r with
                                                            | .error e => .error e
                                                            | .ok _ => .error .collectivePrecondition
                                                        else
                                                          ∀ descO : Fin k → Slice Std.U8,
                                                            (∀ s, localResO s = .ok (toBytes (descO s))) →
                                                            ∀ lenSliceO : Fin k → Slice Std.U64,
                                                              (∀ s, wireU64 (lenSliceO s) = [((descO s).length : ℤ)]) →
                                                              ∀ minLenO maxLenO : Slice Std.U64,
                                                                wireU64 minLenO = sem.allreduceMin (fun s => wireU64 (lenSliceO s)) r →
                                                                wireU64 maxLenO = sem.allreduceMax (fun s => wireU64 (lenSliceO s)) r →
                                                                ∃ lenEqO, values_equal_u64 minLenO maxLenO = ok lenEqO ∧
                                                                  if !lenEqO then
                                                                    AgreementEntry.gates calls r = .error .collectiveDescriptorMismatch
                                                                  else
                                                                    ∃ limO, allgather_total (descO r).len ranks = ok limO ∧
                                                                      match limO with
                                                                      | .Err _ => AgreementEntry.gates calls r = .error .sizeLimit
                                                                      | .Ok totalO =>
                                                                          totalO.val = (descO r).length * k ∧
                                                                          ∃ wAllocO : Fin k → Std.I32,
                                                                            (∀ s, phase_word (calls s).controls.allocates = ok (wAllocO s)) ∧
                                                                            ∀ redAllocO : Std.I32,
                                                                              [redAllocO.val] = sem.allreduceMin (fun s => [(wAllocO s).val]) r →
                                                                              ∃ allocOkO, phase_passed redAllocO = ok allocOkO ∧
                                                                                if !allocOkO then
                                                                                  AgreementEntry.gates calls r =
                                                                                    if (calls r).controls.allocates then
                                                                                      .error .collectivePrecondition
                                                                                    else .error .allocationFailed
                                                                                else
                                                                                  ∀ gatheredO : Slice Std.U8,
                                                                                    wireU8 gatheredO = sem.allgather (fun s => wireU8 (descO s)) r →
                                                                                    ∃ eqO, gathered_chunks_equal gatheredO (descO r) = ok eqO ∧
                                                                                      if !eqO then
                                                                                        AgreementEntry.gates calls r = .error .collectiveDescriptorMismatch
                                                                                      else
                                                                                        ∀ {HA : Type} (instA : OptionHints HA) (hA : Fin k → HA)
                                                                                          (axesExtra : Fin k → Slice Std.U64)
                                                                                          (max_key_a max_val_a : Fin k → Std.Usize),
                                                                                          (∀ s, (calls s).axes.extra = (axesExtra s).val.map (·.val)) →
                                                                                          (∀ s, HintBytes instA (hA s) []) →
                                                                                          ∀ (outA : ∀ (s : Fin k) (sz : Std.Usize),
                                                                                              (calls s).axes.size = some sz.val →
                                                                                              (calls s).axes.builds = true → Slice Std.U8),
                                                                                            (∀ s sz hs hb, (outA s sz hs hb).length = sz.val) →
                                                                                            ∃ (localResA : Fin k → Except PreAgreementError Agreement.Bytes)
                                                                                              (wBuildA : Fin k → Std.I32),
                                                                                              (∀ s,
                                                                                                (∃ srA, options_descriptor_size instA (axesExtra s).len (hA s) 0#usize = ok srA ∧
                                                                                                  match srA with
                                                                                                  | .Err _ => localResA s = .error .sizeLimit
                                                                                                  | .Ok szA =>
                                                                                                      ∃ hsA : (calls s).axes.size = some szA.val,
                                                                                                        if hbA : (calls s).axes.builds then
                                                                                                          ∃ validA outA',
                                                                                                            write_options_descriptor instA
                                                                                                              (outA s szA hsA hbA) 0#u64
                                                                                                              (axesExtra s) (hA s) 0#usize
                                                                                                              (max_key_a s) (max_val_a s) =
                                                                                                                ok (validA, outA') ∧
                                                                                                            localResA s =
                                                                                                              if validA then .ok (toBytes outA')
                                                                                                              else .error .invalidInput
                                                                                                        else
                                                                                                          localResA s = .error .allocationFailed) ∧
                                                                                                phase_word (localResA s).isOk = ok (wBuildA s)) ∧
                                                                                              ∀ redBuildA : Std.I32,
                                                                                                [redBuildA.val] = sem.allreduceMin (fun s => [(wBuildA s).val]) r →
                                                                                                ∃ allBuiltA, phase_passed redBuildA = ok allBuiltA ∧
                                                                                                  if !allBuiltA then
                                                                                                    AgreementEntry.gates calls r =
                                                                                                      match localResA r with
                                                                                                      | .error e => .error e
                                                                                                      | .ok _ => .error .collectivePrecondition
                                                                                                  else
                                                                                                    ∀ descA : Fin k → Slice Std.U8,
                                                                                                      (∀ s, localResA s = .ok (toBytes (descA s))) →
                                                                                                      ∀ lenSliceA : Fin k → Slice Std.U64,
                                                                                                        (∀ s, wireU64 (lenSliceA s) = [((descA s).length : ℤ)]) →
                                                                                                        ∀ minLenA maxLenA : Slice Std.U64,
                                                                                                          wireU64 minLenA = sem.allreduceMin (fun s => wireU64 (lenSliceA s)) r →
                                                                                                          wireU64 maxLenA = sem.allreduceMax (fun s => wireU64 (lenSliceA s)) r →
                                                                                                          ∃ lenEqA, values_equal_u64 minLenA maxLenA = ok lenEqA ∧
                                                                                                            if !lenEqA then
                                                                                                              AgreementEntry.gates calls r = .error .collectiveDescriptorMismatch
                                                                                                            else
                                                                                                              ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                                                                                                                match limA with
                                                                                                                | .Err _ => AgreementEntry.gates calls r = .error .sizeLimit
                                                                                                                | .Ok totalA =>
                                                                                                                    totalA.val = (descA r).length * k ∧
                                                                                                                    ∃ wAllocA : Fin k → Std.I32,
                                                                                                                      (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                                                                                                      ∀ redAllocA : Std.I32,
                                                                                                                        [redAllocA.val] = sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                                                                                                        ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                                                                                                          if !allocOkA then
                                                                                                                            AgreementEntry.gates calls r =
                                                                                                                              if (calls r).axes.allocates then
                                                                                                                                .error .collectivePrecondition
                                                                                                                              else .error .allocationFailed
                                                                                                                          else
                                                                                                                            ∀ gatheredA : Slice Std.U8,
                                                                                                                              wireU8 gatheredA = sem.allgather (fun s => wireU8 (descA s)) r →
                                                                                                                              ∃ eqA, gathered_chunks_equal gatheredA (descA r) = ok eqA ∧
                                                                                                                                if !eqA then
                                                                                                                                  AgreementEntry.gates calls r = .error .collectiveDescriptorMismatch
                                                                                                                                else
                                                                                                                                  ∃ wInfo : Fin k → Std.I32,
                                                                                                                                    (∀ s, phase_word ((calls s).info).isNone = ok (wInfo s)) ∧
                                                                                                                                    ∀ redInfo : Std.I32,
                                                                                                                                      [redInfo.val] = sem.allreduceMin (fun s => [(wInfo s).val]) r →
                                                                                                                                      ∃ infoOk, phase_passed redInfo = ok infoOk ∧
                                                                                                                                        if !infoOk then
                                                                                                                                          AgreementEntry.gates calls r =
                                                                                                                                            .error (((calls r).info).getD .collectivePrecondition)
                                                                                                                                        else
                                                                                                                                          -- Stage 4: staging
                                                                                                                                          ∃ wStg : Fin k → Std.I32,
                                                                                                                                            (∀ s, phase_word ((calls s).staging).isNone = ok (wStg s)) ∧
                                                                                                                                            ∀ redStg : Std.I32,
                                                                                                                                              [redStg.val] = sem.allreduceMin (fun s => [(wStg s).val]) r →
                                                                                                                                              ∃ stgOk, phase_passed redStg = ok stgOk ∧
                                                                                                                                                AgreementEntry.gates calls r =
                                                                                                                                                  if stgOk then .ok ()
                                                                                                                                                  else .error (((calls r).staging).getD .collectivePrecondition) := by
  have hop_each : ∀ s, ∃ op : Std.U64,
      mpi_call_operation (calls s).write (calls s).options.isSome = ok op ∧
      (calls s).descriptor.operation = op.val := by
    intro s
    obtain ⟨op, hop, hval⟩ := mpi_call_operation_final (calls s)
    exact ⟨op, hop, by simpa [AgreementEntry.Call.descriptor] using hval.symm⟩
  choose op hop_ok hop_val using hop_each
  obtain ⟨built, localLen, fixed, hstage1, hrest1⟩ :=
    descriptorAgreement_final sem ranks hranks (fun s => (calls s).descriptor) op
      shape extra grid decomposition permutation type_code width path
      hop_val hshape hextra hgrid hdecomp hperm htype hwidth hpath out hout r
  refine ⟨op, built, localLen, fixed, fun s => ⟨hop_ok s, (hstage1 s).1, (hstage1 s).2⟩,
    fun minFixed maxFixed hminF hmaxF => ?_⟩
  obtain ⟨fixedEq, hfixedEq, hbranch1⟩ := hrest1 minFixed maxFixed hminF hmaxF
  refine ⟨fixedEq, hfixedEq, ?_⟩
  cases fixedEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte] at hbranch1 ⊢
    unfold AgreementEntry.gates; rw [hbranch1]; cases built r <;> rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch1 ⊢
    cases hbr : built r with
    | error e =>
      rw [hbr] at hbranch1
      unfold AgreementEntry.gates; rw [hbranch1]; rfl
    | ok bytes_r =>
      rw [hbr] at hbranch1
      intro desc hdesc
      obtain ⟨lim, hlim, hbranch2⟩ := hbranch1 desc hdesc
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err e => unfold AgreementEntry.gates; rw [hbranch2]; rfl
      | Ok total =>
        obtain ⟨htot, wDesc, hwDesc, hbranch3⟩ := hbranch2
        refine ⟨htot, wDesc, hwDesc, fun redDesc hredDesc => ?_⟩
        obtain ⟨descAllocOk, hdescAllocOk, hbranch4⟩ := hbranch3 redDesc hredDesc
        refine ⟨descAllocOk, hdescAllocOk, ?_⟩
        cases descAllocOk with
        | false =>
          simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbranch4 ⊢
          unfold AgreementEntry.gates
          rw [hbranch4]
          change (if (calls r).primary.allocates = true then Except.error PreAgreementError.collectivePrecondition
              else Except.error PreAgreementError.allocationFailed) >>= _ = _
          cases (calls r).primary.allocates <;> rfl
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch4 ⊢
          intro gathered hgathered
          obtain ⟨descEq, hdescEq, hbranch5⟩ := hbranch4 gathered hgathered
          refine ⟨descEq, hdescEq, ?_⟩
          cases descEq with
          | false =>
            simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbranch5 ⊢
            unfold AgreementEntry.gates; rw [hbranch5]; rfl
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch5 ⊢
            -- Stage 2: `agree_prepared`
            obtain ⟨wPrep, hwPrep, hprep⟩ := agreePrepared_final sem (fun s => (calls s).prepared) r
            refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
            obtain ⟨prepOut, hprepOut, hprepRes⟩ := hprep redPrep hredPrep
            refine ⟨prepOut, hprepOut, ?_⟩
            cases prepOut with
            | PriorityLimit =>
              unfold AgreementEntry.gates
              simp only [Bind.bind, Except.bind, hbranch5, hprepRes]
            | Precondition =>
              unfold AgreementEntry.gates
              simp only [Bind.bind, Except.bind, hbranch5, hprepRes]
              cases (calls r).prepared with
              | none => rfl
              | some e => cases e <;> rfl
            | Ok =>
              -- Stage 3: `prepare_mpi_options`
              have hpo := prepareOptions_final sem ranks hranks calls r
              cases hopt : (calls r).options with
              | none =>
                rw [hopt] at hpo
                -- Stage 4: staging
                obtain ⟨wStg, hwStg, hstg⟩ := agreeLocal_final sem (fun s => (calls s).staging) r
                refine ⟨wStg, hwStg, fun redStg hredStg => ?_⟩
                obtain ⟨stgOk, hstgOk, hstgRes⟩ := hstg redStg hredStg
                refine ⟨stgOk, hstgOk, ?_⟩
                unfold AgreementEntry.gates
                simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hpo]
                exact hstgRes
              | some c0 =>
                rw [hopt] at hpo
                intro H inst h mode optExtra count max_key max_val hmode hextra hcount hkey hval
                  hans outO houtO
                obtain ⟨localResO, wBuildO, hstageO, hrestO⟩ :=
                  hpo inst h mode optExtra count max_key max_val hmode hextra hcount hkey hval
                    hans outO houtO
                refine ⟨localResO, wBuildO, hstageO, fun redBuildO hredBuildO => ?_⟩
                obtain ⟨allBuiltO, hallBuiltO, hbrO1⟩ := hrestO redBuildO hredBuildO
                refine ⟨allBuiltO, hallBuiltO, ?_⟩
                cases allBuiltO with
                | false =>
                  simp only [Bool.not_false, ↓reduceIte] at hbrO1 ⊢
                  unfold AgreementEntry.gates
                  simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrO1]
                  cases localResO r <;> rfl
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO1 ⊢
                  intro descO hdescO lenSliceO hlenSliceO minLenO maxLenO hminLenO hmaxLenO
                  obtain ⟨lenEqO, hlenEqO, hbrO2⟩ :=
                    hbrO1 descO hdescO lenSliceO hlenSliceO minLenO maxLenO hminLenO hmaxLenO
                  refine ⟨lenEqO, hlenEqO, ?_⟩
                  cases lenEqO with
                  | false =>
                    simp only [Bool.not_false, ↓reduceIte] at hbrO2 ⊢
                    unfold AgreementEntry.gates
                    simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrO2]
                  | true =>
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO2 ⊢
                    obtain ⟨limO, hlimO, hbrO3⟩ := hbrO2
                    refine ⟨limO, hlimO, ?_⟩
                    cases limO with
                    | Err e =>
                      unfold AgreementEntry.gates
                      simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrO3]
                    | Ok totalO =>
                      obtain ⟨htotO, wAllocO, hwAllocO, hbrO4⟩ := hbrO3
                      refine ⟨htotO, wAllocO, hwAllocO, fun redAllocO hredAllocO => ?_⟩
                      obtain ⟨allocOkO, hallocOkO, hbrO5⟩ := hbrO4 redAllocO hredAllocO
                      refine ⟨allocOkO, hallocOkO, ?_⟩
                      cases allocOkO with
                      | false =>
                        simp only [Bool.not_false, ↓reduceIte] at hbrO5 ⊢
                        unfold AgreementEntry.gates
                        simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrO5]
                        cases (calls r).controls.allocates <;> rfl
                      | true =>
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO5 ⊢
                        intro gatheredO hgatheredO
                        obtain ⟨eqO, heqO, hbrO6⟩ := hbrO5 gatheredO hgatheredO
                        refine ⟨eqO, heqO, ?_⟩
                        cases eqO with
                        | false =>
                          simp only [Bool.not_false, ↓reduceIte] at hbrO6 ⊢
                          unfold AgreementEntry.gates
                          simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrO6]
                        | true =>
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO6 ⊢
                          intro HA instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
                          obtain ⟨localResA, wBuildA, hstageA, hrestA⟩ :=
                            hbrO6 instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
                          refine ⟨localResA, wBuildA, hstageA, fun redBuildA hredBuildA => ?_⟩
                          obtain ⟨allBuiltA, hallBuiltA, hbrA1⟩ := hrestA redBuildA hredBuildA
                          refine ⟨allBuiltA, hallBuiltA, ?_⟩
                          cases allBuiltA with
                          | false =>
                            simp only [Bool.not_false, ↓reduceIte] at hbrA1 ⊢
                            unfold AgreementEntry.gates
                            simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrA1]
                            cases localResA r <;> rfl
                          | true =>
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA1 ⊢
                            intro descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                            obtain ⟨lenEqA, hlenEqA, hbrA2⟩ :=
                              hbrA1 descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                            refine ⟨lenEqA, hlenEqA, ?_⟩
                            cases lenEqA with
                            | false =>
                              simp only [Bool.not_false, ↓reduceIte] at hbrA2 ⊢
                              unfold AgreementEntry.gates
                              simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrA2]
                            | true =>
                              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA2 ⊢
                              obtain ⟨limA, hlimA, hbrA3⟩ := hbrA2
                              refine ⟨limA, hlimA, ?_⟩
                              cases limA with
                              | Err e =>
                                unfold AgreementEntry.gates
                                simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrA3]
                              | Ok totalA =>
                                obtain ⟨htotA, wAllocA, hwAllocA, hbrA4⟩ := hbrA3
                                refine ⟨htotA, wAllocA, hwAllocA, fun redAllocA hredAllocA => ?_⟩
                                obtain ⟨allocOkA, hallocOkA, hbrA5⟩ := hbrA4 redAllocA hredAllocA
                                refine ⟨allocOkA, hallocOkA, ?_⟩
                                cases allocOkA with
                                | false =>
                                  simp only [Bool.not_false, ↓reduceIte] at hbrA5 ⊢
                                  unfold AgreementEntry.gates
                                  simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrA5]
                                  cases (calls r).axes.allocates <;> rfl
                                | true =>
                                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA5 ⊢
                                  intro gatheredA hgatheredA
                                  obtain ⟨eqA, heqA, hbrA6⟩ := hbrA5 gatheredA hgatheredA
                                  refine ⟨eqA, heqA, ?_⟩
                                  cases eqA with
                                  | false =>
                                    simp only [Bool.not_false, ↓reduceIte] at hbrA6 ⊢
                                    unfold AgreementEntry.gates
                                    simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hbrA6]
                                  | true =>
                                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA6 ⊢
                                    obtain ⟨wInfo, hwInfo, hinfo⟩ := hbrA6
                                    refine ⟨wInfo, hwInfo, fun redInfo hredInfo => ?_⟩
                                    obtain ⟨infoOk, hinfoOk, hinfoRes⟩ := hinfo redInfo hredInfo
                                    refine ⟨infoOk, hinfoOk, ?_⟩
                                    cases infoOk with
                                    | false =>
                                      simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hinfoRes ⊢
                                      unfold AgreementEntry.gates
                                      simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hinfoRes]
                                    | true =>
                                      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hinfoRes ⊢
                                      -- Stage 4: staging
                                      obtain ⟨wStg, hwStg, hstg⟩ :=
                                        agreeLocal_final sem (fun s => (calls s).staging) r
                                      refine ⟨wStg, hwStg, fun redStg hredStg => ?_⟩
                                      obtain ⟨stgOk, hstgOk, hstgRes⟩ := hstg redStg hredStg
                                      refine ⟨stgOk, hstgOk, ?_⟩
                                      unfold AgreementEntry.gates
                                      simp only [Bind.bind, Except.bind, hbranch5, hprepRes, hinfoRes]
                                      exact hstgRes

/-! ## 7. `entry` (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner`) -/

/-- **`AgreementEntry.entry`** (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner` under
`AgreedInputs::default()`): runs the exact four staged pre-open gates of `gates_final`; any
rejection returns its error while leaving `before` untouched (no open or array write), and only
when all four gates pass does it enter `later r`. -/
theorem entry_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {σ : Type} (calls : Fin k → AgreementEntry.Call)
    (later : Fin k → ExceptT PreAgreementError (StateM σ) Unit) (before : σ)
    (path : Fin k → Option (Slice Std.U8))
    (shape extra grid decomposition permutation : Fin k → Slice Std.Usize)
    (type_code : Fin k → Std.U64) (width : Fin k → Std.Usize)
    (hpath : ∀ s, (calls s).primary.path = (path s).map toBytes)
    (hshape : ∀ s, (calls s).primary.shape = vals (shape s))
    (hextra : ∀ s, (calls s).primary.extra = vals (extra s))
    (hgrid : ∀ s, (calls s).primary.grid = vals (grid s))
    (hdecomp : ∀ s, (calls s).primary.decomp = vals (decomposition s))
    (hperm : ∀ s, (calls s).primary.perm = vals (permutation s))
    (htype : ∀ s, (calls s).primary.typeCode = (type_code s).val)
    (hwidth : ∀ s, (calls s).primary.width = (width s).val)
    (out : ∀ (s : Fin k) (ps : Slice Std.U8),
      path s = some ps → (toBytes ps).contains 0 = false → Slice Std.U8)
    (hout : ∀ s ps hp hn, (out s ps hp hn).length = 64 * 1024)
    (r : Fin k) :
    ∃ (op : Fin k → Std.U64)
      (built : Fin k → Except PreAgreementError Agreement.Bytes)
      (localLen : Fin k → Std.Usize) (fixed : Fin k → Array Std.U64 5#usize),
      (∀ s,
        mpi_call_operation (calls s).write (calls s).options.isSome = ok (op s) ∧
        (match path s with
        | none => built s = .error .invalidPath ∧ localLen s = 0#usize
        | some _ => ∀ (ps : Slice Std.U8) (hps : path s = some ps),
            ∃ hasNul, ∃ hnul : primary_path_has_nul ps = ok hasNul,
              if hn : hasNul then
                built s = .error .invalidPath ∧ localLen s = 0#usize
              else
                ∃ wr out',
                  write_primary_descriptor (out s ps hps (by
                    rw [primary_path_has_nul_spec] at hnul
                    have heq := ok_inj hnul
                    rw [heq]; exact Bool.eq_false_iff.mpr hn))
                    ps (op s) (shape s) (extra s) (grid s) (decomposition s) (permutation s)
                    (type_code s) (width s) = ok (wr, out') ∧
                  match wr with
                  | .Err .SizeLimit => built s = .error .sizeLimit ∧ localLen s = 0#usize
                  | .Ok l => localLen s = l ∧ l.val ≤ out'.length ∧
                      built s = .ok ((toBytes out').take l.val)) ∧
        primary_fixed_header (op s) (localLen s) (built s).isOk = ok (fixed s)) ∧
      ∀ minFixed maxFixed : Slice Std.U64,
        wireU64 minFixed = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxFixed = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ fixedEq, values_equal_u64 minFixed maxFixed = ok fixedEq ∧
          if !fixedEq then
            (AgreementEntry.entry calls later r).run before =
              (match built r with
               | .error e => .error e
               | .ok _ => .error .collectiveDescriptorMismatch, before)
          else
            match built r with
            | .error e => (AgreementEntry.entry calls later r).run before = (.error e, before)
            | .ok _ =>
              ∀ desc : Fin k → Slice Std.U8,
                (∀ s, built s = .ok (toBytes (desc s))) →
                ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                  match lim with
                  | .Err _ => (AgreementEntry.entry calls later r).run before = (.error .sizeLimit, before)
                  | .Ok total =>
                      total.val = (desc r).length * k ∧
                      ∃ wDesc : Fin k → Std.I32,
                        (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                        ∀ redDesc : Std.I32,
                          [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                          ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                            if !descAllocOk then
                              (AgreementEntry.entry calls later r).run before =
                                (if (calls r).primary.allocates then
                                   .error .collectivePrecondition
                                 else .error .allocationFailed, before)
                            else
                              ∀ gathered : Slice Std.U8,
                                wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                  if !descEq then
                                    (AgreementEntry.entry calls later r).run before =
                                      (.error .collectiveDescriptorMismatch, before)
                                  else
                                    ∃ wPrep : Fin k → Std.I32,
                                      (∀ s, preparation_state_word (preparationLocalOf (calls s).prepared) = ok (wPrep s)) ∧
                                      ∀ redPrep : Std.I32,
                                        [redPrep.val] = sem.allreduceMax (fun s => [(wPrep s).val]) r →
                                        ∃ prepOut, preparation_outcome redPrep = ok prepOut ∧
                                          match prepOut with
                                          | .PriorityLimit =>
                                              (AgreementEntry.entry calls later r).run before =
                                                (.error .sizeLimit, before)
                                          | .Precondition =>
                                              (AgreementEntry.entry calls later r).run before =
                                                (match (calls r).prepared with
                                                 | some (.other e) => .error e
                                                 | _ => .error .collectivePrecondition, before)
                                          | .Ok =>
                                            match (calls r).options with
                                            | none =>
                                              ∃ wStg : Fin k → Std.I32,
                                                (∀ s, phase_word ((calls s).staging).isNone = ok (wStg s)) ∧
                                                ∀ redStg : Std.I32,
                                                  [redStg.val] = sem.allreduceMin (fun s => [(wStg s).val]) r →
                                                  ∃ stgOk, phase_passed redStg = ok stgOk ∧
                                                    (AgreementEntry.entry calls later r).run before =
                                                      if stgOk then (later r).run before
                                                      else (.error (((calls r).staging).getD .collectivePrecondition), before)
                                            | some _ =>
                                              ∀ {H : Type} (inst : OptionHints H) (h : Fin k → H)
                                                (mode : Fin k → Std.U64) (optExtra : Fin k → Slice Std.U64)
                                                (count max_key max_val : Fin k → Std.Usize),
                                                (∀ s, (calls s).controls.mode = (mode s).val) →
                                                (∀ s, (calls s).controls.extra = (optExtra s).val.map (·.val)) →
                                                (∀ s, (count s).val = (calls s).controls.hints.length) →
                                                (∀ s, (calls s).controls.maxKey = (max_key s).val) →
                                                (∀ s, (calls s).controls.maxVal = (max_val s).val) →
                                                (∀ s, HintBytes inst (h s) (calls s).controls.hints) →
                                                ∀ (outO : ∀ (s : Fin k) (sz : Std.Usize),
                                                    (calls s).controls.size = some sz.val →
                                                    (calls s).controls.builds = true → Slice Std.U8),
                                                  (∀ s sz hs hb, (outO s sz hs hb).length = sz.val) →
                                                  ∃ (localResO : Fin k → Except PreAgreementError Agreement.Bytes)
                                                    (wBuildO : Fin k → Std.I32),
                                                    (∀ s,
                                                      (∃ srO, options_descriptor_size inst (optExtra s).len (h s) (count s) = ok srO ∧
                                                        match srO with
                                                        | .Err _ => localResO s = .error .sizeLimit
                                                        | .Ok szO =>
                                                            ∃ hsO : (calls s).controls.size = some szO.val,
                                                              if hbO : (calls s).controls.builds then
                                                                ∃ validO outO',
                                                                  write_options_descriptor inst (outO s szO hsO hbO)
                                                                    (mode s) (optExtra s) (h s) (count s) (max_key s) (max_val s) =
                                                                      ok (validO, outO') ∧
                                                                  localResO s = if validO then .ok (toBytes outO') else .error .invalidInput
                                                              else
                                                                localResO s = .error .allocationFailed) ∧
                                                      phase_word (localResO s).isOk = ok (wBuildO s)) ∧
                                                    ∀ redBuildO : Std.I32,
                                                      [redBuildO.val] = sem.allreduceMin (fun s => [(wBuildO s).val]) r →
                                                      ∃ allBuiltO, phase_passed redBuildO = ok allBuiltO ∧
                                                        if !allBuiltO then
                                                          (AgreementEntry.entry calls later r).run before =
                                                            (match localResO r with
                                                             | .error e => .error e
                                                             | .ok _ => .error .collectivePrecondition, before)
                                                        else
                                                          ∀ descO : Fin k → Slice Std.U8,
                                                            (∀ s, localResO s = .ok (toBytes (descO s))) →
                                                            ∀ lenSliceO : Fin k → Slice Std.U64,
                                                              (∀ s, wireU64 (lenSliceO s) = [((descO s).length : ℤ)]) →
                                                              ∀ minLenO maxLenO : Slice Std.U64,
                                                                wireU64 minLenO = sem.allreduceMin (fun s => wireU64 (lenSliceO s)) r →
                                                                wireU64 maxLenO = sem.allreduceMax (fun s => wireU64 (lenSliceO s)) r →
                                                                ∃ lenEqO, values_equal_u64 minLenO maxLenO = ok lenEqO ∧
                                                                  if !lenEqO then
                                                                    (AgreementEntry.entry calls later r).run before =
                                                                      (.error .collectiveDescriptorMismatch, before)
                                                                  else
                                                                    ∃ limO, allgather_total (descO r).len ranks = ok limO ∧
                                                                      match limO with
                                                                      | .Err _ => (AgreementEntry.entry calls later r).run before = (.error .sizeLimit, before)
                                                                      | .Ok totalO =>
                                                                          totalO.val = (descO r).length * k ∧
                                                                          ∃ wAllocO : Fin k → Std.I32,
                                                                            (∀ s, phase_word (calls s).controls.allocates = ok (wAllocO s)) ∧
                                                                            ∀ redAllocO : Std.I32,
                                                                              [redAllocO.val] = sem.allreduceMin (fun s => [(wAllocO s).val]) r →
                                                                              ∃ allocOkO, phase_passed redAllocO = ok allocOkO ∧
                                                                                if !allocOkO then
                                                                                  (AgreementEntry.entry calls later r).run before =
                                                                                    (if (calls r).controls.allocates then
                                                                                       .error .collectivePrecondition
                                                                                     else .error .allocationFailed, before)
                                                                                else
                                                                                  ∀ gatheredO : Slice Std.U8,
                                                                                    wireU8 gatheredO = sem.allgather (fun s => wireU8 (descO s)) r →
                                                                                    ∃ eqO, gathered_chunks_equal gatheredO (descO r) = ok eqO ∧
                                                                                      if !eqO then
                                                                                        (AgreementEntry.entry calls later r).run before =
                                                                                          (.error .collectiveDescriptorMismatch, before)
                                                                                      else
                                                                                        ∀ {HA : Type} (instA : OptionHints HA) (hA : Fin k → HA)
                                                                                          (axesExtra : Fin k → Slice Std.U64)
                                                                                          (max_key_a max_val_a : Fin k → Std.Usize),
                                                                                          (∀ s, (calls s).axes.extra = (axesExtra s).val.map (·.val)) →
                                                                                          (∀ s, HintBytes instA (hA s) []) →
                                                                                          ∀ (outA : ∀ (s : Fin k) (sz : Std.Usize),
                                                                                              (calls s).axes.size = some sz.val →
                                                                                              (calls s).axes.builds = true → Slice Std.U8),
                                                                                            (∀ s sz hs hb, (outA s sz hs hb).length = sz.val) →
                                                                                            ∃ (localResA : Fin k → Except PreAgreementError Agreement.Bytes)
                                                                                              (wBuildA : Fin k → Std.I32),
                                                                                              (∀ s,
                                                                                                (∃ srA, options_descriptor_size instA (axesExtra s).len (hA s) 0#usize = ok srA ∧
                                                                                                  match srA with
                                                                                                  | .Err _ => localResA s = .error .sizeLimit
                                                                                                  | .Ok szA =>
                                                                                                      ∃ hsA : (calls s).axes.size = some szA.val,
                                                                                                        if hbA : (calls s).axes.builds then
                                                                                                          ∃ validA outA',
                                                                                                            write_options_descriptor instA
                                                                                                              (outA s szA hsA hbA) 0#u64
                                                                                                              (axesExtra s) (hA s) 0#usize
                                                                                                              (max_key_a s) (max_val_a s) =
                                                                                                                ok (validA, outA') ∧
                                                                                                            localResA s =
                                                                                                              if validA then .ok (toBytes outA')
                                                                                                              else .error .invalidInput
                                                                                                        else
                                                                                                          localResA s = .error .allocationFailed) ∧
                                                                                                phase_word (localResA s).isOk = ok (wBuildA s)) ∧
                                                                                              ∀ redBuildA : Std.I32,
                                                                                                [redBuildA.val] = sem.allreduceMin (fun s => [(wBuildA s).val]) r →
                                                                                                ∃ allBuiltA, phase_passed redBuildA = ok allBuiltA ∧
                                                                                                  if !allBuiltA then
                                                                                                    (AgreementEntry.entry calls later r).run before =
                                                                                                      (match localResA r with
                                                                                                       | .error e => .error e
                                                                                                       | .ok _ => .error .collectivePrecondition, before)
                                                                                                  else
                                                                                                    ∀ descA : Fin k → Slice Std.U8,
                                                                                                      (∀ s, localResA s = .ok (toBytes (descA s))) →
                                                                                                      ∀ lenSliceA : Fin k → Slice Std.U64,
                                                                                                        (∀ s, wireU64 (lenSliceA s) = [((descA s).length : ℤ)]) →
                                                                                                        ∀ minLenA maxLenA : Slice Std.U64,
                                                                                                          wireU64 minLenA = sem.allreduceMin (fun s => wireU64 (lenSliceA s)) r →
                                                                                                          wireU64 maxLenA = sem.allreduceMax (fun s => wireU64 (lenSliceA s)) r →
                                                                                                          ∃ lenEqA, values_equal_u64 minLenA maxLenA = ok lenEqA ∧
                                                                                                            if !lenEqA then
                                                                                                              (AgreementEntry.entry calls later r).run before =
                                                                                                                (.error .collectiveDescriptorMismatch, before)
                                                                                                            else
                                                                                                              ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                                                                                                                match limA with
                                                                                                                | .Err _ => (AgreementEntry.entry calls later r).run before = (.error .sizeLimit, before)
                                                                                                                | .Ok totalA =>
                                                                                                                    totalA.val = (descA r).length * k ∧
                                                                                                                    ∃ wAllocA : Fin k → Std.I32,
                                                                                                                      (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                                                                                                      ∀ redAllocA : Std.I32,
                                                                                                                        [redAllocA.val] = sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                                                                                                        ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                                                                                                          if !allocOkA then
                                                                                                                            (AgreementEntry.entry calls later r).run before =
                                                                                                                              (if (calls r).axes.allocates then
                                                                                                                                 .error .collectivePrecondition
                                                                                                                               else .error .allocationFailed, before)
                                                                                                                          else
                                                                                                                            ∀ gatheredA : Slice Std.U8,
                                                                                                                              wireU8 gatheredA = sem.allgather (fun s => wireU8 (descA s)) r →
                                                                                                                              ∃ eqA, gathered_chunks_equal gatheredA (descA r) = ok eqA ∧
                                                                                                                                if !eqA then
                                                                                                                                  (AgreementEntry.entry calls later r).run before =
                                                                                                                                    (.error .collectiveDescriptorMismatch, before)
                                                                                                                                else
                                                                                                                                  ∃ wInfo : Fin k → Std.I32,
                                                                                                                                    (∀ s, phase_word ((calls s).info).isNone = ok (wInfo s)) ∧
                                                                                                                                    ∀ redInfo : Std.I32,
                                                                                                                                      [redInfo.val] = sem.allreduceMin (fun s => [(wInfo s).val]) r →
                                                                                                                                      ∃ infoOk, phase_passed redInfo = ok infoOk ∧
                                                                                                                                        if !infoOk then
                                                                                                                                          (AgreementEntry.entry calls later r).run before =
                                                                                                                                            (.error (((calls r).info).getD .collectivePrecondition), before)
                                                                                                                                        else
                                                                                                                                          ∃ wStg : Fin k → Std.I32,
                                                                                                                                            (∀ s, phase_word ((calls s).staging).isNone = ok (wStg s)) ∧
                                                                                                                                            ∀ redStg : Std.I32,
                                                                                                                                              [redStg.val] = sem.allreduceMin (fun s => [(wStg s).val]) r →
                                                                                                                                              ∃ stgOk, phase_passed redStg = ok stgOk ∧
                                                                                                                                                (AgreementEntry.entry calls later r).run before =
                                                                                                                                                  if stgOk then (later r).run before
                                                                                                                                                  else (.error (((calls r).staging).getD .collectivePrecondition), before) := by
  have hrun := AgreementEntry.entry_run calls later r before
  obtain ⟨op, built, localLen, fixed, hstage1, hrest1⟩ :=
    gates_final sem ranks hranks calls path shape extra grid decomposition permutation type_code
      width hpath hshape hextra hgrid hdecomp hperm htype hwidth out hout r
  refine ⟨op, built, localLen, fixed, hstage1, fun minFixed maxFixed hminF hmaxF => ?_⟩
  obtain ⟨fixedEq, hfixedEq, hbranch1⟩ := hrest1 minFixed maxFixed hminF hmaxF
  refine ⟨fixedEq, hfixedEq, ?_⟩
  cases fixedEq with
  | false =>
    simp only [Bool.not_false, ↓reduceIte] at hbranch1 ⊢
    rw [hrun, hbranch1]; cases built r <;> rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch1 ⊢
    cases hbr : built r with
    | error e => rw [hbr] at hbranch1; rw [hrun, hbranch1]
    | ok bytes_r =>
      rw [hbr] at hbranch1
      intro desc hdesc
      obtain ⟨lim, hlim, hbranch2⟩ := hbranch1 desc hdesc
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err e => rw [hrun, hbranch2]
      | Ok total =>
        obtain ⟨htot, wDesc, hwDesc, hbranch3⟩ := hbranch2
        refine ⟨htot, wDesc, hwDesc, fun redDesc hredDesc => ?_⟩
        obtain ⟨descAllocOk, hdescAllocOk, hbranch4⟩ := hbranch3 redDesc hredDesc
        refine ⟨descAllocOk, hdescAllocOk, ?_⟩
        cases descAllocOk with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hbranch4 ⊢
          rw [hrun, hbranch4]; cases (calls r).primary.allocates <;> rfl
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch4 ⊢
          intro gathered hgathered
          obtain ⟨descEq, hdescEq, hbranch5⟩ := hbranch4 gathered hgathered
          refine ⟨descEq, hdescEq, ?_⟩
          cases descEq with
          | false =>
            simp only [Bool.not_false, ↓reduceIte] at hbranch5 ⊢
            rw [hrun, hbranch5]
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbranch5 ⊢
            obtain ⟨wPrep, hwPrep, hprep⟩ := hbranch5
            refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
            obtain ⟨prepOut, hprepOut, hprepRes⟩ := hprep redPrep hredPrep
            refine ⟨prepOut, hprepOut, ?_⟩
            cases prepOut with
            | PriorityLimit => rw [hrun, hprepRes]
            | Precondition =>
              rw [hrun, hprepRes]
              cases (calls r).prepared with
              | none => rfl
              | some e => cases e <;> rfl
            | Ok =>
              cases hopt : (calls r).options with
              | none =>
                rw [hopt] at hprepRes
                obtain ⟨wStg, hwStg, hstg⟩ := hprepRes
                refine ⟨wStg, hwStg, fun redStg hredStg => ?_⟩
                obtain ⟨stgOk, hstgOk, hstgRes⟩ := hstg redStg hredStg
                refine ⟨stgOk, hstgOk, ?_⟩
                rw [hrun, hstgRes]; cases stgOk <;> rfl
              | some c0 =>
                rw [hopt] at hprepRes
                intro H inst h mode optExtra count max_key max_val hmode hextra hcount hkey hval
                  hans outO houtO
                obtain ⟨localResO, wBuildO, hstageO, hrestO⟩ :=
                  hprepRes inst h mode optExtra count max_key max_val hmode hextra hcount hkey hval
                    hans outO houtO
                refine ⟨localResO, wBuildO, hstageO, fun redBuildO hredBuildO => ?_⟩
                obtain ⟨allBuiltO, hallBuiltO, hbrO1⟩ := hrestO redBuildO hredBuildO
                refine ⟨allBuiltO, hallBuiltO, ?_⟩
                cases allBuiltO with
                | false =>
                  simp only [Bool.not_false, ↓reduceIte] at hbrO1 ⊢
                  rw [hrun, hbrO1]; cases localResO r <;> rfl
                | true =>
                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO1 ⊢
                  intro descO hdescO lenSliceO hlenSliceO minLenO maxLenO hminLenO hmaxLenO
                  obtain ⟨lenEqO, hlenEqO, hbrO2⟩ :=
                    hbrO1 descO hdescO lenSliceO hlenSliceO minLenO maxLenO hminLenO hmaxLenO
                  refine ⟨lenEqO, hlenEqO, ?_⟩
                  cases lenEqO with
                  | false =>
                    simp only [Bool.not_false, ↓reduceIte] at hbrO2 ⊢
                    rw [hrun, hbrO2]
                  | true =>
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO2 ⊢
                    obtain ⟨limO, hlimO, hbrO3⟩ := hbrO2
                    refine ⟨limO, hlimO, ?_⟩
                    cases limO with
                    | Err e => rw [hrun, hbrO3]
                    | Ok totalO =>
                      obtain ⟨htotO, wAllocO, hwAllocO, hbrO4⟩ := hbrO3
                      refine ⟨htotO, wAllocO, hwAllocO, fun redAllocO hredAllocO => ?_⟩
                      obtain ⟨allocOkO, hallocOkO, hbrO5⟩ := hbrO4 redAllocO hredAllocO
                      refine ⟨allocOkO, hallocOkO, ?_⟩
                      cases allocOkO with
                      | false =>
                        simp only [Bool.not_false, ↓reduceIte] at hbrO5 ⊢
                        rw [hrun, hbrO5]; cases (calls r).controls.allocates <;> rfl
                      | true =>
                        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO5 ⊢
                        intro gatheredO hgatheredO
                        obtain ⟨eqO, heqO, hbrO6⟩ := hbrO5 gatheredO hgatheredO
                        refine ⟨eqO, heqO, ?_⟩
                        cases eqO with
                        | false =>
                          simp only [Bool.not_false, ↓reduceIte] at hbrO6 ⊢
                          rw [hrun, hbrO6]
                        | true =>
                          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrO6 ⊢
                          intro HA instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
                          obtain ⟨localResA, wBuildA, hstageA, hrestA⟩ :=
                            hbrO6 instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
                          refine ⟨localResA, wBuildA, hstageA, fun redBuildA hredBuildA => ?_⟩
                          obtain ⟨allBuiltA, hallBuiltA, hbrA1⟩ := hrestA redBuildA hredBuildA
                          refine ⟨allBuiltA, hallBuiltA, ?_⟩
                          cases allBuiltA with
                          | false =>
                            simp only [Bool.not_false, ↓reduceIte] at hbrA1 ⊢
                            rw [hrun, hbrA1]; cases localResA r <;> rfl
                          | true =>
                            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA1 ⊢
                            intro descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                            obtain ⟨lenEqA, hlenEqA, hbrA2⟩ :=
                              hbrA1 descA hdescA lenSliceA hlenSliceA minLenA maxLenA hminLenA hmaxLenA
                            refine ⟨lenEqA, hlenEqA, ?_⟩
                            cases lenEqA with
                            | false =>
                              simp only [Bool.not_false, ↓reduceIte] at hbrA2 ⊢
                              rw [hrun, hbrA2]
                            | true =>
                              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA2 ⊢
                              obtain ⟨limA, hlimA, hbrA3⟩ := hbrA2
                              refine ⟨limA, hlimA, ?_⟩
                              cases limA with
                              | Err e => rw [hrun, hbrA3]
                              | Ok totalA =>
                                obtain ⟨htotA, wAllocA, hwAllocA, hbrA4⟩ := hbrA3
                                refine ⟨htotA, wAllocA, hwAllocA, fun redAllocA hredAllocA => ?_⟩
                                obtain ⟨allocOkA, hallocOkA, hbrA5⟩ := hbrA4 redAllocA hredAllocA
                                refine ⟨allocOkA, hallocOkA, ?_⟩
                                cases allocOkA with
                                | false =>
                                  simp only [Bool.not_false, ↓reduceIte] at hbrA5 ⊢
                                  rw [hrun, hbrA5]; cases (calls r).axes.allocates <;> rfl
                                | true =>
                                  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA5 ⊢
                                  intro gatheredA hgatheredA
                                  obtain ⟨eqA, heqA, hbrA6⟩ := hbrA5 gatheredA hgatheredA
                                  refine ⟨eqA, heqA, ?_⟩
                                  cases eqA with
                                  | false =>
                                    simp only [Bool.not_false, ↓reduceIte] at hbrA6 ⊢
                                    rw [hrun, hbrA6]
                                  | true =>
                                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbrA6 ⊢
                                    obtain ⟨wInfo, hwInfo, hinfo⟩ := hbrA6
                                    refine ⟨wInfo, hwInfo, fun redInfo hredInfo => ?_⟩
                                    obtain ⟨infoOk, hinfoOk, hinfoRes⟩ := hinfo redInfo hredInfo
                                    refine ⟨infoOk, hinfoOk, ?_⟩
                                    cases infoOk with
                                    | false =>
                                      simp only [Bool.not_false, ↓reduceIte] at hinfoRes ⊢
                                      rw [hrun, hinfoRes]
                                    | true =>
                                      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hinfoRes ⊢
                                      obtain ⟨wStg, hwStg, hstg⟩ := hinfoRes
                                      refine ⟨wStg, hwStg, fun redStg hredStg => ?_⟩
                                      obtain ⟨stgOk, hstgOk, hstgRes⟩ := hstg redStg hredStg
                                      refine ⟨stgOk, hstgOk, ?_⟩
                                      rw [hrun, hstgRes]; cases stgOk <;> rfl

end PencilSpec.Impl.Io.AgreementEntryRefinement
