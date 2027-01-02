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

/-! ## Runtime error class and pre-agreed hand-off model (`AgreedInputs`, `MPI_Info`) -/

/-- Runtime error class of `prepare_mpi_options`, `write_mpi_inner`, and `read_mpi_inner`:
every `PreAgreementError` plus `mpiInfo` for `IoError::Mpi { operation: "MPI_Info", code }`
(keeping the numeric native MPI error code opaque). -/
inductive EntryError where
  | pre (error : PreAgreementError)
  | mpiInfo
  deriving DecidableEq

/-- Explicit projection from a runtime `EntryError` to `PreAgreementError` for the Algorithm model:
every pre-agreement error is preserved identically, and `mpiInfo` maps to the caller's chosen
representative `PreAgreementError` `mpiRep` (since `PreAgreementError` has no native-MPI variant). -/
def EntryError.project (mpiRep : PreAgreementError) : EntryError → PreAgreementError
  | .pre e => e
  | .mpiInfo => mpiRep

/-- Result-level projection from `Except EntryError α` to `Except PreAgreementError α`. -/
def EntryError.projectResult {α : Type} (mpiRep : PreAgreementError) :
    Except EntryError α → Except PreAgreementError α
  | .ok a => .ok a
  | .error e => .error (e.project mpiRep)

/-- Exact runtime `InfoGuard::from_hints` (`options.rs:197-212`): returns `.ok ()` when every
rank's `MPI_Info` creation succeeds; otherwise returns `.error .mpiInfo` (`IoError::Mpi`) on
failing ranks and `.error (.pre .collectivePrecondition)` on peers. -/
def runtimeInfoGuard (infoOk : Fin k → Bool) (r : Fin k) : Except EntryError Unit :=
  if Agreement.phase infoOk then .ok ()
  else if infoOk r then .error (.pre .collectivePrecondition)
  else .error .mpiInfo

/-- Exact runtime `prepare_mpi_options` (`mpi_io.rs:309-325`) over `agreedDescriptor` and
`agreedOptions` (`AgreedInputs`), and per-rank `MPI_Info` creation success `infoOk`.
When `agreedDescriptor = true` (collection hand-offs `write_mpi_target`/`read_mpi_target`),
`agree_decomposition` is skipped (6 option wire calls instead of 11). -/
def runtimePrepareOptions (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool) (r : Fin k) :
    Except EntryError Unit :=
  match (calls r).options with
  | none => .ok ()
  | some _ =>
    let step1 : Except EntryError Unit :=
      if agreedOptions then .ok ()
      else (Agreement.agreeControls (fun s => (calls s).controls) r).mapError .pre
    match step1 with
    | .error e => .error e
    | .ok () =>
      let step2 : Except EntryError Unit :=
        if agreedDescriptor then .ok ()
        else (Agreement.agreeControls (fun s => (calls s).axes) r).mapError .pre
      match step2 with
      | .error e => .error e
      | .ok () => runtimeInfoGuard infoOk r

/-- Exact runtime pre-open gates of `write_mpi_inner` and `read_mpi_inner`
(`mpi_io.rs:327-374, 514-566`) over `agreedDescriptor` and `agreedOptions` (`AgreedInputs`):
when `agreedDescriptor = true` (collection hand-offs `write_mpi_target`/`read_mpi_target`),
both `descriptor_agreement` and `agree_decomposition` are skipped. -/
def runtimeGates (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool) (r : Fin k) :
    Except EntryError Unit :=
  let step1 : Except EntryError Unit :=
    if agreedDescriptor then .ok ()
    else (Agreement.descriptorAgreement (fun s => (calls s).descriptor) r).mapError .pre
  match step1 with
  | .error e => .error e
  | .ok () =>
    match (AgreementEntry.agreePrepared (fun s => (calls s).prepared) r).mapError .pre with
    | .error e => .error e
    | .ok () =>
      match runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r with
      | .error e => .error e
      | .ok () => (AgreementEntry.agreeLocal (fun s => (calls s).staging) r).mapError .pre

/-- Lifts a post-open `PreAgreementError` continuation into `EntryError`. -/
def liftLater {σ : Type} (later : Fin k → ExceptT PreAgreementError (StateM σ) Unit) (s : Fin k) :
    ExceptT EntryError (StateM σ) Unit :=
  ExceptT.mk fun st =>
    let res := (later s).run st
    (res.1.mapError EntryError.pre, res.2)

/-- Exact runtime `write_mpi_inner` / `read_mpi_inner` entry up to `later r`. -/
def runtimeEntry {σ : Type} (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool)
    (later : Fin k → ExceptT EntryError (StateM σ) Unit) (r : Fin k) :
    ExceptT EntryError (StateM σ) Unit := do
  ExceptT.mk (pure (runtimeGates agreedDescriptor agreedOptions calls infoOk r))
  later r

lemma runtimeInfoGuard_project (infoOk : Fin k → Bool)
    (errors : Fin k → Option PreAgreementError)
    (hinfo : ∀ s, infoOk s = (errors s).isNone) (r : Fin k) :
    EntryError.projectResult ((errors r).getD .collectivePrecondition)
      (runtimeInfoGuard infoOk r) = AgreementEntry.agreeLocal errors r := by
  unfold runtimeInfoGuard AgreementEntry.agreeLocal
  have hph : Agreement.phase infoOk = Agreement.phase (fun s => (errors s).isNone) := by
    congr 1; funext s; exact hinfo s
  rw [hph]
  cases Agreement.phase (fun s => (errors s).isNone) with
  | true => rfl
  | false =>
    rw [hinfo r]
    cases errors r <;> rfl

lemma runtimePrepareOptions_project (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool) (r : Fin k)
    (hinfo : ∀ s, infoOk s = (calls s).info.isNone)
    (hpreOpts : agreedOptions = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).controls) r = .ok ())
    (hpreAxes : agreedDescriptor = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).axes) r = .ok ()) :
    EntryError.projectResult ((calls r).info.getD .collectivePrecondition)
      (runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r) =
      AgreementEntry.prepareOptions calls r := by
  unfold runtimePrepareOptions AgreementEntry.prepareOptions
  cases hopt : (calls r).options with
  | none => rfl
  | some c =>
    have hsome : (calls r).options.isSome = true := by rw [hopt]; rfl
    have hc : (if agreedOptions then .ok ()
        else (Agreement.agreeControls (fun s => (calls s).controls) r).mapError EntryError.pre) =
        (Agreement.agreeControls (fun s => (calls s).controls) r).mapError EntryError.pre := by
      cases agreedOptions with
      | false => rfl
      | true => rw [hpreOpts rfl hsome]; rfl
    have ha : (if agreedDescriptor then .ok ()
        else (Agreement.agreeControls (fun s => (calls s).axes) r).mapError EntryError.pre) =
        (Agreement.agreeControls (fun s => (calls s).axes) r).mapError EntryError.pre := by
      cases agreedDescriptor with
      | false => rfl
      | true => rw [hpreAxes rfl hsome]; rfl
    dsimp only
    rw [hc]
    cases Agreement.agreeControls (fun s => (calls s).controls) r with
    | error e => rfl
    | ok _ =>
      rw [ha]
      dsimp only [Except.mapError]
      cases Agreement.agreeControls (fun s => (calls s).axes) r with
      | error e => rfl
      | ok _ =>
        exact runtimeInfoGuard_project infoOk (fun s => (calls s).info) hinfo r

lemma runtimeGates_project (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool) (r : Fin k)
    (hinfo : ∀ s, infoOk s = (calls s).info.isNone)
    (hpreDesc : agreedDescriptor = true →
      Agreement.descriptorAgreement (fun s => (calls s).descriptor) r = .ok ())
    (hpreOpts : agreedOptions = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).controls) r = .ok ())
    (hpreAxes : agreedDescriptor = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).axes) r = .ok ()) :
    EntryError.projectResult ((calls r).info.getD .collectivePrecondition)
      (runtimeGates agreedDescriptor agreedOptions calls infoOk r) =
      AgreementEntry.gates calls r := by
  unfold runtimeGates AgreementEntry.gates
  have hd : (if agreedDescriptor then .ok ()
      else (Agreement.descriptorAgreement (fun s => (calls s).descriptor) r).mapError EntryError.pre) =
      (Agreement.descriptorAgreement (fun s => (calls s).descriptor) r).mapError EntryError.pre := by
    cases agreedDescriptor with
    | false => rfl
    | true => rw [hpreDesc rfl]; rfl
  dsimp only
  rw [hd]
  cases Agreement.descriptorAgreement (fun s => (calls s).descriptor) r with
  | error e => rfl
  | ok _ =>
    dsimp only [Except.mapError, Bind.bind, Except.bind]
    cases AgreementEntry.agreePrepared (fun s => (calls s).prepared) r with
    | error e => rfl
    | ok _ =>
      dsimp only [Except.mapError, Bind.bind, Except.bind]
      have hpo := runtimePrepareOptions_project agreedDescriptor agreedOptions calls infoOk r
        hinfo hpreOpts hpreAxes
      cases hrt : runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r with
      | error e =>
        rw [hrt] at hpo
        rw [← hpo]; rfl
      | ok _ =>
        rw [hrt] at hpo
        rw [← hpo]
        cases AgreementEntry.agreeLocal (fun s => (calls s).staging) r <;> rfl

lemma runtimeEntry_run {σ : Type} (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool)
    (later : Fin k → ExceptT EntryError (StateM σ) Unit) (r : Fin k) (before : σ) :
    (runtimeEntry agreedDescriptor agreedOptions calls infoOk later r).run before =
      match runtimeGates agreedDescriptor agreedOptions calls infoOk r with
      | .error e => (.error e, before)
      | .ok () => (later r).run before := by
  unfold runtimeEntry
  cases runtimeGates agreedDescriptor agreedOptions calls infoOk r <;> rfl

/-! ## Composable staged protocol predicates -/

/-- Staged `InfoGuard::from_hints` (`options.rs:197-212`): `phase_word` + `MPI_Allreduce(MIN, i32, 1)`
+ `phase_passed`, returning `.error .mpiInfo` on failing ranks and
`.error (.pre .collectivePrecondition)` on peers. -/
def InfoStage (sem : MpiSemantics k) (infoOk : Fin k → Bool) (r : Fin k)
    (onFail : EntryError → Prop) (onOk : Prop) : Prop :=
  ∃ wInfo : Fin k → Std.I32,
    (∀ s, phase_word (infoOk s) = ok (wInfo s)) ∧
    ∀ redInfo : Std.I32,
      [redInfo.val] = sem.allreduceMin (fun s => [(wInfo s).val]) r →
      ∃ infoAllOk, phase_passed redInfo = ok infoAllOk ∧
        if !infoAllOk then
          onFail (if infoOk r then .pre .collectivePrecondition else .mpiInfo)
        else onOk

/-- Staged `agree_local` / `reserve_agreed` staging gate: `phase_word` + `MPI_Allreduce(MIN, i32, 1)`
+ `phase_passed`. -/
def StagingStage (sem : MpiSemantics k) (staging : Fin k → Option PreAgreementError) (r : Fin k)
    (onFail : PreAgreementError → Prop) (onOk : Prop) : Prop :=
  ∃ wStg : Fin k → Std.I32,
    (∀ s, phase_word (staging s).isNone = ok (wStg s)) ∧
    ∀ redStg : Std.I32,
      [redStg.val] = sem.allreduceMin (fun s => [(wStg s).val]) r →
      ∃ stgOk, phase_passed redStg = ok stgOk ∧
        if !stgOk then onFail ((staging r).getD .collectivePrecondition)
        else onOk

/-- Staged `agree_prepared`: `preparation_state_word` + `MPI_Allreduce(MAX, i32, 1)` +
`preparation_outcome`. -/
def PreparedStage (sem : MpiSemantics k) (prepared : Fin k → Option AgreementEntry.LocalError)
    (r : Fin k) (onFail : PreAgreementError → Prop) (onOk : Prop) : Prop :=
  ∃ wPrep : Fin k → Std.I32,
    (∀ s, preparation_state_word (preparationLocalOf (prepared s)) = ok (wPrep s)) ∧
    ∀ redPrep : Std.I32,
      [redPrep.val] = sem.allreduceMax (fun s => [(wPrep s).val]) r →
      ∃ prepOut, preparation_outcome redPrep = ok prepOut ∧
        match prepOut with
        | .PriorityLimit => onFail .sizeLimit
        | .Precondition =>
            onFail (match prepared r with
              | some (.other e) => e
              | _ => .collectivePrecondition)
        | .Ok => onOk

/-- Staged `agree_controls` (`options.rs::agree_controls`) for arbitrary controls. -/
def ControlsStage (sem : MpiSemantics k) (ranks : Std.U64) (ctrl : Fin k → Agreement.Controls)
    (r : Fin k) (onFail : PreAgreementError → Prop) (onOk : Prop) : Prop :=
  ∀ (H : Type) (inst : OptionHints H) (h : Fin k → H)
    (mode : Fin k → Std.U64) (extra : Fin k → Slice Std.U64)
    (count max_key max_val : Fin k → Std.Usize),
    (∀ s, (ctrl s).mode = (mode s).val) →
    (∀ s, (ctrl s).extra = (extra s).val.map (·.val)) →
    (∀ s, (count s).val = (ctrl s).hints.length) →
    (∀ s, (ctrl s).maxKey = (max_key s).val) →
    (∀ s, (ctrl s).maxVal = (max_val s).val) →
    (∀ s, HintBytes inst (h s) (ctrl s).hints) →
    ∀ (out : ∀ (s : Fin k) (sz : Std.Usize),
        (ctrl s).size = some sz.val → (ctrl s).builds = true → Slice Std.U8),
      (∀ s sz hs hb, (out s sz hs hb).length = sz.val) →
      ∃ (localRes : Fin k → Except PreAgreementError Agreement.Bytes)
        (wBuild : Fin k → Std.I32),
        (∀ s,
          (∃ sr, options_descriptor_size inst (extra s).len (h s) (count s) = ok sr ∧
            match sr with
            | .Err _ => localRes s = .error .sizeLimit
            | .Ok sz =>
                ∃ hs : (ctrl s).size = some sz.val,
                  if hb : (ctrl s).builds then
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
              onFail (match localRes r with | .error e => e | .ok _ => .collectivePrecondition)
            else
              ∀ desc : Fin k → Slice Std.U8,
                (∀ s, localRes s = .ok (toBytes (desc s))) →
                ∀ lenSlice : Fin k → Slice Std.U64,
                  (∀ s, wireU64 (lenSlice s) = [((desc s).length : ℤ)]) →
                  ∀ minLen maxLen : Slice Std.U64,
                    wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                    wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                    ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                      if !lenEq then onFail .collectiveDescriptorMismatch
                      else
                        ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                          match lim with
                          | .Err _ => onFail .sizeLimit
                          | .Ok total =>
                              total.val = (desc r).length * k ∧
                              ∃ wAlloc : Fin k → Std.I32,
                                (∀ s, phase_word (ctrl s).allocates = ok (wAlloc s)) ∧
                                ∀ redAlloc : Std.I32,
                                  [redAlloc.val] = sem.allreduceMin (fun s => [(wAlloc s).val]) r →
                                  ∃ allocOk, phase_passed redAlloc = ok allocOk ∧
                                    if !allocOk then
                                      onFail (if (ctrl r).allocates then .collectivePrecondition
                                        else .allocationFailed)
                                    else
                                      ∀ gathered : Slice Std.U8,
                                        wireU8 gathered =
                                          sem.allgather (fun s => wireU8 (desc s)) r →
                                        ∃ eq, gathered_chunks_equal gathered (desc r) = ok eq ∧
                                          if !eq then onFail .collectiveDescriptorMismatch
                                          else onOk

/-- Staged `agree_decomposition` (`options.rs::agree_decomposition`): `agree_controls` with
`mode = 0`, no hints, `axes` extra words, and native `MPI_MAX_INFO_KEY`/`MPI_MAX_INFO_VAL`. -/
def AxesStage (sem : MpiSemantics k) (ranks : Std.U64) (calls : Fin k → AgreementEntry.Call)
    (r : Fin k) (onFail : PreAgreementError → Prop) (onOk : Prop) : Prop :=
  ∀ (HA : Type) (instA : OptionHints HA) (hA : Fin k → HA)
    (axesExtra : Fin k → Slice Std.U64) (max_key_a max_val_a : Fin k → Std.Usize),
    (∀ s, (calls s).axes.extra = (axesExtra s).val.map (·.val)) →
    (∀ s, HintBytes instA (hA s) []) →
    ∀ (outA : ∀ (s : Fin k) (sz : Std.Usize),
        (calls s).axes.size = some sz.val → (calls s).axes.builds = true → Slice Std.U8),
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
                      write_options_descriptor instA (outA s szA hsA hbA) 0#u64
                        (axesExtra s) (hA s) 0#usize (max_key_a s) (max_val_a s) =
                          ok (validA, outA') ∧
                      localResA s = if validA then .ok (toBytes outA') else .error .invalidInput
                  else
                    localResA s = .error .allocationFailed) ∧
          phase_word (localResA s).isOk = ok (wBuildA s)) ∧
        ∀ redBuildA : Std.I32,
          [redBuildA.val] = sem.allreduceMin (fun s => [(wBuildA s).val]) r →
          ∃ allBuiltA, phase_passed redBuildA = ok allBuiltA ∧
            if !allBuiltA then
              onFail (match localResA r with | .error e => e | .ok _ => .collectivePrecondition)
            else
              ∀ descA : Fin k → Slice Std.U8,
                (∀ s, localResA s = .ok (toBytes (descA s))) →
                ∀ lenSliceA : Fin k → Slice Std.U64,
                  (∀ s, wireU64 (lenSliceA s) = [((descA s).length : ℤ)]) →
                  ∀ minLenA maxLenA : Slice Std.U64,
                    wireU64 minLenA = sem.allreduceMin (fun s => wireU64 (lenSliceA s)) r →
                    wireU64 maxLenA = sem.allreduceMax (fun s => wireU64 (lenSliceA s)) r →
                    ∃ lenEqA, values_equal_u64 minLenA maxLenA = ok lenEqA ∧
                      if !lenEqA then onFail .collectiveDescriptorMismatch
                      else
                        ∃ limA, allgather_total (descA r).len ranks = ok limA ∧
                          match limA with
                          | .Err _ => onFail .sizeLimit
                          | .Ok totalA =>
                              totalA.val = (descA r).length * k ∧
                              ∃ wAllocA : Fin k → Std.I32,
                                (∀ s, phase_word (calls s).axes.allocates = ok (wAllocA s)) ∧
                                ∀ redAllocA : Std.I32,
                                  [redAllocA.val] = sem.allreduceMin (fun s => [(wAllocA s).val]) r →
                                  ∃ allocOkA, phase_passed redAllocA = ok allocOkA ∧
                                    if !allocOkA then
                                      onFail (if (calls r).axes.allocates then .collectivePrecondition
                                        else .allocationFailed)
                                    else
                                      ∀ gatheredA : Slice Std.U8,
                                        wireU8 gatheredA =
                                          sem.allgather (fun s => wireU8 (descA s)) r →
                                        ∃ eqA, gathered_chunks_equal gatheredA (descA r) = ok eqA ∧
                                          if !eqA then onFail .collectiveDescriptorMismatch
                                          else onOk

private lemma infoStage_of_phase (sem : MpiSemantics k) (infoOk : Fin k → Bool) (r : Fin k)
    {onFail : EntryError → Prop} {onOk : Prop}
    (hfail : ∀ e, runtimeInfoGuard infoOk r = .error e → onFail e)
    (hok : runtimeInfoGuard infoOk r = .ok () → onOk) :
    InfoStage sem infoOk r onFail onOk := by
  obtain ⟨wInfo, hwInfo, hphase⟩ := phase_final sem infoOk r
  refine ⟨wInfo, hwInfo, fun redInfo hredInfo => ⟨Agreement.phase infoOk, hphase redInfo hredInfo, ?_⟩⟩
  cases hph : Agreement.phase infoOk with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    apply hfail
    unfold runtimeInfoGuard; rw [hph]
    cases infoOk r <;> rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    apply hok
    unfold runtimeInfoGuard; rw [hph]; rfl

private lemma stagingStage_of_agreeLocal (sem : MpiSemantics k)
    (staging : Fin k → Option PreAgreementError) (r : Fin k)
    {onFail : PreAgreementError → Prop} {onOk : Prop}
    (hfail : ∀ e, AgreementEntry.agreeLocal staging r = .error e → onFail e)
    (hok : AgreementEntry.agreeLocal staging r = .ok () → onOk) :
    StagingStage sem staging r onFail onOk := by
  obtain ⟨wStg, hwStg, hstg⟩ := agreeLocal_final sem staging r
  refine ⟨wStg, hwStg, fun redStg hredStg => ?_⟩
  obtain ⟨stgOk, hstgOk, hstgRes⟩ := hstg redStg hredStg
  refine ⟨stgOk, hstgOk, ?_⟩
  cases stgOk with
  | false =>
    simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hstgRes ⊢
    exact hfail _ hstgRes
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hstgRes ⊢
    exact hok hstgRes

private lemma preparedStage_of_agreePrepared (sem : MpiSemantics k)
    (prepared : Fin k → Option AgreementEntry.LocalError) (r : Fin k)
    {onFail : PreAgreementError → Prop} {onOk : Prop}
    (hfail : ∀ e, AgreementEntry.agreePrepared prepared r = .error e → onFail e)
    (hok : AgreementEntry.agreePrepared prepared r = .ok () → onOk) :
    PreparedStage sem prepared r onFail onOk := by
  obtain ⟨wPrep, hwPrep, hprep⟩ := agreePrepared_final sem prepared r
  refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
  obtain ⟨prepOut, hprepOut, hprepRes⟩ := hprep redPrep hredPrep
  refine ⟨prepOut, hprepOut, ?_⟩
  cases prepOut with
  | Ok => exact hok hprepRes
  | PriorityLimit => exact hfail _ hprepRes
  | Precondition =>
    cases hpr : prepared r with
    | none => rw [hpr] at hprepRes; exact hfail _ hprepRes
    | some le => cases le with
      | byteLimit => rw [hpr] at hprepRes; exact hfail _ hprepRes
      | other e => rw [hpr] at hprepRes; exact hfail _ hprepRes

private lemma controlsStage_of_agreeControls (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (ctrl : Fin k → Agreement.Controls) (r : Fin k)
    {onFail : PreAgreementError → Prop} {onOk : Prop}
    (hfail : ∀ e, Agreement.agreeControls ctrl r = .error e → onFail e)
    (hok : Agreement.agreeControls ctrl r = .ok () → onOk) :
    ControlsStage sem ranks ctrl r onFail onOk := by
  intro H inst h mode extra count max_key max_val hmode hextra hcount hmaxk hmaxv hans out hout
  obtain ⟨localRes, wBuild, hstage, hrest⟩ :=
    agreeControls_final sem ranks hranks inst h ctrl mode extra count max_key max_val
      hmode hextra hcount hmaxk hmaxv hans out hout r
  refine ⟨localRes, wBuild, hstage, fun redBuild hredBuild => ?_⟩
  obtain ⟨allBuilt, hallBuilt, hbr1⟩ := hrest redBuild hredBuild
  refine ⟨allBuilt, hallBuilt, ?_⟩
  cases allBuilt with
  | false =>
    simp only [Bool.not_false, ↓reduceIte] at hbr1 ⊢
    cases hlr : localRes r <;> rw [hlr] at hbr1 <;> exact hfail _ hbr1
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr1 ⊢
    intro desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    obtain ⟨lenEq, hlenEq, hbr2⟩ := hbr1 desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    refine ⟨lenEq, hlenEq, ?_⟩
    cases lenEq with
    | false => simp only [Bool.not_false, ↓reduceIte] at hbr2 ⊢; exact hfail _ hbr2
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr2 ⊢
      obtain ⟨lim, hlim, hbr3⟩ := hbr2
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err _ => exact hfail _ hbr3
      | Ok total =>
        obtain ⟨htot, wAlloc, hwAlloc, hbr4⟩ := hbr3
        refine ⟨htot, wAlloc, hwAlloc, fun redAlloc hredAlloc => ?_⟩
        obtain ⟨allocOk, hallocOk, hbr5⟩ := hbr4 redAlloc hredAlloc
        refine ⟨allocOk, hallocOk, ?_⟩
        cases allocOk with
        | false =>
          simp only [Bool.not_false, ↓reduceIte] at hbr5 ⊢
          cases ha : (ctrl r).allocates <;> rw [ha] at hbr5 <;> exact hfail _ hbr5
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr5 ⊢
          intro gathered hgathered
          obtain ⟨eq, heq, hbr6⟩ := hbr5 gathered hgathered
          refine ⟨eq, heq, ?_⟩
          cases eq with
          | false => simp only [Bool.not_false, ↓reduceIte] at hbr6 ⊢; exact hfail _ hbr6
          | true => simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr6 ⊢; exact hok hbr6

private lemma axesStage_of_agreeControls (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (calls : Fin k → AgreementEntry.Call) (r : Fin k)
    {onFail : PreAgreementError → Prop} {onOk : Prop}
    (hfail : ∀ e, Agreement.agreeControls (fun s => (calls s).axes) r = .error e → onFail e)
    (hok : Agreement.agreeControls (fun s => (calls s).axes) r = .ok () → onOk) :
    AxesStage sem ranks calls r onFail onOk := by
  intro HA instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
  let axesCalls : Fin k → Agreement.Controls :=
    fun s => { (calls s).axes with maxKey := (max_key_a s).val, maxVal := (max_val_a s).val }
  have haxes_irrel : Agreement.agreeControls axesCalls r =
      Agreement.agreeControls (fun s => (calls s).axes) r :=
    agreeControls_no_hints_max_irrel (fun s => (calls s).axes)
      (fun _ => rfl) (fun s => (max_key_a s).val) (fun s => (max_val_a s).val) r
  have hc := controlsStage_of_agreeControls sem ranks hranks axesCalls r
    (fun e he => hfail e (haxes_irrel ▸ he)) (fun he => hok (haxes_irrel ▸ he))
  exact hc HA instA hA (fun _ => 0#u64) axesExtra (fun _ => 0#usize) max_key_a max_val_a
    (fun _ => rfl) hextraA (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hansA outA houtA

private lemma infoStage_mono {sem : MpiSemantics k} {infoOk : Fin k → Bool} {r : Fin k}
    {f1 f2 : EntryError → Prop} {o1 o2 : Prop}
    (hf : ∀ e, f1 e → f2 e) (ho : o1 → o2) :
    InfoStage sem infoOk r f1 o1 → InfoStage sem infoOk r f2 o2 := by
  rintro ⟨w, hw, hrest⟩
  refine ⟨w, hw, fun red hred => ?_⟩
  obtain ⟨okB, hokB, hbr⟩ := hrest red hred
  refine ⟨okB, hokB, ?_⟩
  cases okB <;> simpa using (by first | exact hf _ hbr | exact ho hbr)

private lemma stagingStage_mono {sem : MpiSemantics k}
    {staging : Fin k → Option PreAgreementError} {r : Fin k}
    {f1 f2 : PreAgreementError → Prop} {o1 o2 : Prop}
    (hf : ∀ e, f1 e → f2 e) (ho : o1 → o2) :
    StagingStage sem staging r f1 o1 → StagingStage sem staging r f2 o2 := by
  rintro ⟨w, hw, hrest⟩
  refine ⟨w, hw, fun red hred => ?_⟩
  obtain ⟨okB, hokB, hbr⟩ := hrest red hred
  refine ⟨okB, hokB, ?_⟩
  cases okB <;> simpa using (by first | exact hf _ hbr | exact ho hbr)

private lemma preparedStage_mono {sem : MpiSemantics k}
    {prepared : Fin k → Option AgreementEntry.LocalError} {r : Fin k}
    {f1 f2 : PreAgreementError → Prop} {o1 o2 : Prop}
    (hf : ∀ e, f1 e → f2 e) (ho : o1 → o2) :
    PreparedStage sem prepared r f1 o1 → PreparedStage sem prepared r f2 o2 := by
  rintro ⟨w, hw, hrest⟩
  refine ⟨w, hw, fun red hred => ?_⟩
  obtain ⟨out, hout, hbr⟩ := hrest red hred
  refine ⟨out, hout, ?_⟩
  cases out with
  | Ok => exact ho hbr
  | PriorityLimit => exact hf _ hbr
  | Precondition => exact hf _ hbr

private lemma controlsStage_mono {sem : MpiSemantics k} {ranks : Std.U64}
    {ctrl : Fin k → Agreement.Controls} {r : Fin k}
    {f1 f2 : PreAgreementError → Prop} {o1 o2 : Prop}
    (hf : ∀ e, f1 e → f2 e) (ho : o1 → o2) :
    ControlsStage sem ranks ctrl r f1 o1 → ControlsStage sem ranks ctrl r f2 o2 := by
  intro hc H inst h mode extra count max_key max_val hmode hextra hcount hmaxk hmaxv hans out hout
  obtain ⟨lr, wb, hst, hrest⟩ :=
    hc H inst h mode extra count max_key max_val hmode hextra hcount hmaxk hmaxv hans out hout
  refine ⟨lr, wb, hst, fun redB hredB => ?_⟩
  obtain ⟨ab, hab, hbr1⟩ := hrest redB hredB
  refine ⟨ab, hab, ?_⟩
  cases ab with
  | false => simp only [Bool.not_false, ↓reduceIte] at hbr1 ⊢; exact hf _ hbr1
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr1 ⊢
    intro desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    obtain ⟨le, hle, hbr2⟩ := hbr1 desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    refine ⟨le, hle, ?_⟩
    cases le with
    | false => simp only [Bool.not_false, ↓reduceIte] at hbr2 ⊢; exact hf _ hbr2
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr2 ⊢
      obtain ⟨lim, hlim, hbr3⟩ := hbr2
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err _ => exact hf _ hbr3
      | Ok total =>
        obtain ⟨htot, wa, hwa, hbr4⟩ := hbr3
        refine ⟨htot, wa, hwa, fun redA hredA => ?_⟩
        obtain ⟨ao, hao, hbr5⟩ := hbr4 redA hredA
        refine ⟨ao, hao, ?_⟩
        cases ao with
        | false => simp only [Bool.not_false, ↓reduceIte] at hbr5 ⊢; exact hf _ hbr5
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr5 ⊢
          intro g hg
          obtain ⟨eq, heq, hbr6⟩ := hbr5 g hg
          refine ⟨eq, heq, ?_⟩
          cases eq with
          | false => simp only [Bool.not_false, ↓reduceIte] at hbr6 ⊢; exact hf _ hbr6
          | true => simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr6 ⊢; exact ho hbr6

private lemma axesStage_mono {sem : MpiSemantics k} {ranks : Std.U64}
    {calls : Fin k → AgreementEntry.Call} {r : Fin k}
    {f1 f2 : PreAgreementError → Prop} {o1 o2 : Prop}
    (hf : ∀ e, f1 e → f2 e) (ho : o1 → o2) :
    AxesStage sem ranks calls r f1 o1 → AxesStage sem ranks calls r f2 o2 := by
  intro ha HA instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
  obtain ⟨lr, wb, hst, hrest⟩ :=
    ha HA instA hA axesExtra max_key_a max_val_a hextraA hansA outA houtA
  refine ⟨lr, wb, hst, fun redB hredB => ?_⟩
  obtain ⟨ab, hab, hbr1⟩ := hrest redB hredB
  refine ⟨ab, hab, ?_⟩
  cases ab with
  | false => simp only [Bool.not_false, ↓reduceIte] at hbr1 ⊢; exact hf _ hbr1
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr1 ⊢
    intro desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    obtain ⟨le, hle, hbr2⟩ := hbr1 desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    refine ⟨le, hle, ?_⟩
    cases le with
    | false => simp only [Bool.not_false, ↓reduceIte] at hbr2 ⊢; exact hf _ hbr2
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr2 ⊢
      obtain ⟨lim, hlim, hbr3⟩ := hbr2
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err _ => exact hf _ hbr3
      | Ok total =>
        obtain ⟨htot, wa, hwa, hbr4⟩ := hbr3
        refine ⟨htot, wa, hwa, fun redA hredA => ?_⟩
        obtain ⟨ao, hao, hbr5⟩ := hbr4 redA hredA
        refine ⟨ao, hao, ?_⟩
        cases ao with
        | false => simp only [Bool.not_false, ↓reduceIte] at hbr5 ⊢; exact hf _ hbr5
        | true =>
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr5 ⊢
          intro g hg
          obtain ⟨eq, heq, hbr6⟩ := hbr5 g hg
          refine ⟨eq, heq, ?_⟩
          cases eq with
          | false => simp only [Bool.not_false, ↓reduceIte] at hbr6 ⊢; exact hf _ hbr6
          | true => simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr6 ⊢; exact ho hbr6

/-! ## 5. `prepareOptions` (`mpi_io.rs::prepare_mpi_options`) -/

/-- **`AgreementEntry.prepareOptions`** (`mpi_io.rs::prepare_mpi_options` over ALL `AgreedInputs`):
- returns `.ok ()` immediately when `options = none`;
- on the default path (`agreedDescriptor = false, agreedOptions = false`), runs `agree_options`
  (5 wire calls), `agree_decomposition` (`AxesStage`, 5 wire calls), and `InfoGuard::new`
  (`InfoStage`, 1 wire call) — 11 wire calls total;
- on the pre-agreed collection hand-off path (`agreedDescriptor = true, agreedOptions = false`,
  after `collections::prepare_metadata` agreed decomposition), omits `agree_decomposition` and runs
  only `agree_options` + `InfoGuard::new` — 6 wire calls total;
- on `MPI_Info` failure (`infoOk r = false`), `runtimePrepareOptions` returns `.error .mpiInfo`
  (`IoError::Mpi { operation: "MPI_Info", code }`, numeric code opaque) on failing ranks and
  `.error (.pre .collectivePrecondition)` on peers, projecting via `EntryError.projectResult` to
  `AgreementEntry.prepareOptions`. -/
theorem prepareOptions_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool) (r : Fin k)
    (hinfo : ∀ s, infoOk s = (calls s).info.isNone)
    (hpreOpts : agreedOptions = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).controls) r = .ok ())
    (hpreAxes : agreedDescriptor = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).axes) r = .ok ()) :
    let failPre (e : PreAgreementError) : Prop :=
      runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r = .error (.pre e) ∧
      AgreementEntry.prepareOptions calls r = .error e
    let failEntry (e : EntryError) : Prop :=
      runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r = .error e ∧
      AgreementEntry.prepareOptions calls r =
        .error (e.project ((calls r).info.getD .collectivePrecondition))
    let succeed : Prop :=
      runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r = .ok () ∧
      AgreementEntry.prepareOptions calls r = .ok ()
    let postControls : Prop :=
      if agreedDescriptor then InfoStage sem infoOk r failEntry succeed
      else AxesStage sem ranks calls r failPre (InfoStage sem infoOk r failEntry succeed)
    match (calls r).options with
    | none => succeed
    | some _ =>
      if agreedOptions then postControls
      else
        ∀ (H : Type) (inst : OptionHints H) (h : Fin k → H)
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
                    failPre (match localRes r with | .error e => e | .ok _ => .collectivePrecondition)
                  else
                    ∀ desc : Fin k → Slice Std.U8,
                      (∀ s, localRes s = .ok (toBytes (desc s))) →
                      ∀ lenSlice : Fin k → Slice Std.U64,
                        (∀ s, wireU64 (lenSlice s) = [((desc s).length : ℤ)]) →
                        ∀ minLen maxLen : Slice Std.U64,
                          wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                          wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                          ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                            if !lenEq then failPre .collectiveDescriptorMismatch
                            else
                              ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                                match lim with
                                | .Err _ => failPre .sizeLimit
                                | .Ok total =>
                                    total.val = (desc r).length * k ∧
                                    ∃ wAlloc : Fin k → Std.I32,
                                      (∀ s, phase_word (calls s).controls.allocates = ok (wAlloc s)) ∧
                                      ∀ redAlloc : Std.I32,
                                        [redAlloc.val] = sem.allreduceMin (fun s => [(wAlloc s).val]) r →
                                        ∃ allocOk, phase_passed redAlloc = ok allocOk ∧
                                          if !allocOk then
                                            failPre (if (calls r).controls.allocates then
                                              .collectivePrecondition else .allocationFailed)
                                          else
                                            ∀ gathered : Slice Std.U8,
                                              wireU8 gathered =
                                                sem.allgather (fun s => wireU8 (desc s)) r →
                                              ∃ eq, gathered_chunks_equal gathered (desc r) = ok eq ∧
                                                if !eq then failPre .collectiveDescriptorMismatch
                                                else postControls := by
  intro failPre failEntry succeed postControls
  have hproj := runtimePrepareOptions_project agreedDescriptor agreedOptions calls infoOk r
    hinfo hpreOpts hpreAxes
  have mkFailPre : ∀ e, runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r =
      .error (.pre e) → failPre e := fun e h => ⟨h, by rw [← hproj, h]; rfl⟩
  have mkFailEntry : ∀ e, runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r =
      .error e → failEntry e := fun e h => ⟨h, by rw [← hproj, h]; rfl⟩
  have mkSucceed : runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r = .ok () →
      succeed := fun h => ⟨h, by rw [← hproj, h]; rfl⟩
  cases hopt : (calls r).options with
  | none =>
    exact mkSucceed (by unfold runtimePrepareOptions; rw [hopt])
  | some c =>
    have mkPost : (if agreedOptions then .ok ()
        else (Agreement.agreeControls (fun s => (calls s).controls) r).mapError EntryError.pre) =
        .ok () → postControls := fun hctrlOk => by
      have hrt : runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r =
          match (if agreedDescriptor then .ok ()
                 else (Agreement.agreeControls (fun s => (calls s).axes) r).mapError EntryError.pre) with
          | .error e => .error e
          | .ok () => runtimeInfoGuard infoOk r := by
        unfold runtimePrepareOptions; rw [hopt]; dsimp only; rw [hctrlOk]
      cases hdesc : agreedDescriptor with
      | true =>
        simp only [postControls, hdesc, ↓reduceIte]
        have hrt' : runtimePrepareOptions true agreedOptions calls infoOk r =
            runtimeInfoGuard infoOk r := by
          simpa [hdesc] using hrt
        exact infoStage_of_phase sem infoOk r
          (fun e he => mkFailEntry e (by rw [hdesc]; exact hrt'.trans he))
          (fun hok => mkSucceed (by rw [hdesc]; exact hrt'.trans hok))
      | false =>
        simp only [postControls, hdesc, Bool.false_eq_true, ↓reduceIte]
        have hrt' : runtimePrepareOptions false agreedOptions calls infoOk r =
            match (Agreement.agreeControls (fun s => (calls s).axes) r).mapError EntryError.pre with
            | .error e => .error e
            | .ok () => runtimeInfoGuard infoOk r := by
          simpa [hdesc] using hrt
        exact axesStage_of_agreeControls sem ranks hranks calls r
          (fun e he => mkFailPre e (by rw [hdesc, hrt', he]; rfl))
          (fun haxOk => infoStage_of_phase sem infoOk r
            (fun e he => mkFailEntry e (by rw [hdesc, hrt', haxOk]; exact he))
            (fun hok => mkSucceed (by rw [hdesc, hrt', haxOk]; exact hok)))
    cases hao : agreedOptions with
    | true =>
      simp only [↓reduceIte]
      exact mkPost (by simp [hao])
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact controlsStage_of_agreeControls sem ranks hranks (fun s => (calls s).controls) r
        (fun e he => mkFailPre e (by unfold runtimePrepareOptions; rw [hopt, hao]; simp [he]; rfl))
        (fun hok => mkPost (by simp [hao, hok]; rfl))

/-! ## 6. `gates` (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner`) -/

/-- **`AgreementEntry.gates`** (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner` over
ALL `AgreedInputs`):
- on the default path (`agreedDescriptor = false`), runs all four staged pre-open gates in exact
  order: (1) `mpi_call_operation` + `descriptor_agreement`, (2) `agree_prepared`,
  (3) `prepare_mpi_options` (skipped when `options = none`; otherwise controls, axes, and
  `InfoGuard`), and (4) staging agreement (`agree_local` / `reserve_agreed`);
- on the pre-agreed collection hand-off path (`agreedDescriptor = true`, `write_mpi_target` /
  `read_mpi_target` after `collections::prepare_metadata`), omits `descriptor_agreement` and
  `agree_decomposition` and binds no descriptor inputs, running only `agree_prepared`, optional
  controls + `InfoGuard` (6 wire calls when `options = some`, 0 when `none`), and staging;
- on `MPI_Info` failure, `runtimeGates` returns `.error .mpiInfo` (`IoError::Mpi`) on failing ranks
  and `.error (.pre .collectivePrecondition)` on peers, projecting via `EntryError.projectResult`
  to `AgreementEntry.gates`. -/
theorem gates_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool) (r : Fin k)
    (hinfo : ∀ s, infoOk s = (calls s).info.isNone)
    (hpreDesc : agreedDescriptor = true →
      Agreement.descriptorAgreement (fun s => (calls s).descriptor) r = .ok ())
    (hpreOpts : agreedOptions = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).controls) r = .ok ())
    (hpreAxes : agreedDescriptor = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).axes) r = .ok ()) :
    let failPre (e : PreAgreementError) : Prop :=
      runtimeGates agreedDescriptor agreedOptions calls infoOk r = .error (.pre e) ∧
      AgreementEntry.gates calls r = .error e
    let failEntry (e : EntryError) : Prop :=
      runtimeGates agreedDescriptor agreedOptions calls infoOk r = .error e ∧
      AgreementEntry.gates calls r =
        .error (e.project ((calls r).info.getD .collectivePrecondition))
    let succeed : Prop :=
      runtimeGates agreedDescriptor agreedOptions calls infoOk r = .ok () ∧
      AgreementEntry.gates calls r = .ok ()
    let staging : Prop := StagingStage sem (fun s => (calls s).staging) r failPre succeed
    if agreedDescriptor then
      PreparedStage sem (fun s => (calls s).prepared) r failPre
        (match (calls r).options with
         | none => staging
         | some _ =>
           if agreedOptions then InfoStage sem infoOk r failEntry staging
           else ControlsStage sem ranks (fun s => (calls s).controls) r failPre
                  (InfoStage sem infoOk r failEntry staging))
    else
      ∀ (path : Fin k → Option (Slice Std.U8))
        (shape extra grid decomposition permutation : Fin k → Slice Std.Usize)
        (type_code : Fin k → Std.U64) (width : Fin k → Std.Usize),
        (∀ s, (calls s).primary.path = (path s).map toBytes) →
        (∀ s, (calls s).primary.shape = vals (shape s)) →
        (∀ s, (calls s).primary.extra = vals (extra s)) →
        (∀ s, (calls s).primary.grid = vals (grid s)) →
        (∀ s, (calls s).primary.decomp = vals (decomposition s)) →
        (∀ s, (calls s).primary.perm = vals (permutation s)) →
        (∀ s, (calls s).primary.typeCode = (type_code s).val) →
        (∀ s, (calls s).primary.width = (width s).val) →
        ∀ (out : ∀ (s : Fin k) (ps : Slice Std.U8),
            path s = some ps → (toBytes ps).contains 0 = false → Slice Std.U8),
          (∀ s ps hp hn, (out s ps hp hn).length = 64 * 1024) →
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
                  failPre (match built r with
                    | .error e => e | .ok _ => .collectiveDescriptorMismatch)
                else
                  match built r with
                  | .error e => failPre e
                  | .ok _ =>
                    ∀ desc : Fin k → Slice Std.U8,
                      (∀ s, built s = .ok (toBytes (desc s))) →
                      ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                        match lim with
                        | .Err _ => failPre .sizeLimit
                        | .Ok total =>
                            total.val = (desc r).length * k ∧
                            ∃ wDesc : Fin k → Std.I32,
                              (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                              ∀ redDesc : Std.I32,
                                [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                                ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                                  if !descAllocOk then
                                    failPre (if (calls r).primary.allocates then
                                      .collectivePrecondition else .allocationFailed)
                                  else
                                    ∀ gathered : Slice Std.U8,
                                      wireU8 gathered =
                                        sem.allgather (fun s => wireU8 (desc s)) r →
                                      ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                        if !descEq then failPre .collectiveDescriptorMismatch
                                        else
                                          ∃ wPrep : Fin k → Std.I32,
                                            (∀ s, preparation_state_word
                                              (preparationLocalOf (calls s).prepared) = ok (wPrep s)) ∧
                                            ∀ redPrep : Std.I32,
                                              [redPrep.val] =
                                                sem.allreduceMax (fun s => [(wPrep s).val]) r →
                                              ∃ prepOut, preparation_outcome redPrep = ok prepOut ∧
                                                match prepOut with
                                                | .PriorityLimit => failPre .sizeLimit
                                                | .Precondition =>
                                                    failPre (match (calls r).prepared with
                                                      | some (.other e) => e
                                                      | _ => .collectivePrecondition)
                                                | .Ok =>
                                                    match (calls r).options with
                                                    | none => staging
                                                    | some _ =>
                                                      let afterControls : Prop :=
                                                        AxesStage sem ranks calls r failPre
                                                          (InfoStage sem infoOk r failEntry staging)
                                                      if agreedOptions then afterControls
                                                      else
                                                        ∀ (H : Type) (inst : OptionHints H) (h : Fin k → H)
                                                          (mode : Fin k → Std.U64) (extraO : Fin k → Slice Std.U64)
                                                          (count max_key max_val : Fin k → Std.Usize),
                                                          (∀ s, (calls s).controls.mode = (mode s).val) →
                                                          (∀ s, (calls s).controls.extra = (extraO s).val.map (·.val)) →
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
                                                                (∃ srO, options_descriptor_size inst
                                                                    (extraO s).len (h s) (count s) = ok srO ∧
                                                                  match srO with
                                                                  | .Err _ => localResO s = .error .sizeLimit
                                                                  | .Ok szO =>
                                                                      ∃ hsO : (calls s).controls.size = some szO.val,
                                                                        if hbO : (calls s).controls.builds then
                                                                          ∃ validO outO',
                                                                            write_options_descriptor inst
                                                                              (outO s szO hsO hbO) (mode s)
                                                                              (extraO s) (h s) (count s)
                                                                              (max_key s) (max_val s) =
                                                                                ok (validO, outO') ∧
                                                                            localResO s =
                                                                              if validO then .ok (toBytes outO')
                                                                              else .error .invalidInput
                                                                        else
                                                                          localResO s = .error .allocationFailed) ∧
                                                                phase_word (localResO s).isOk = ok (wBuildO s)) ∧
                                                              ∀ redBuildO : Std.I32,
                                                                [redBuildO.val] =
                                                                  sem.allreduceMin (fun s => [(wBuildO s).val]) r →
                                                                ∃ allBuiltO, phase_passed redBuildO = ok allBuiltO ∧
                                                                  if !allBuiltO then
                                                                    failPre (match localResO r with
                                                                      | .error e => e | .ok _ => .collectivePrecondition)
                                                                  else
                                                                    ∀ descO : Fin k → Slice Std.U8,
                                                                      (∀ s, localResO s = .ok (toBytes (descO s))) →
                                                                      ∀ lenSliceO : Fin k → Slice Std.U64,
                                                                        (∀ s, wireU64 (lenSliceO s) = [((descO s).length : ℤ)]) →
                                                                        ∀ minLenO maxLenO : Slice Std.U64,
                                                                          wireU64 minLenO = sem.allreduceMin (fun s => wireU64 (lenSliceO s)) r →
                                                                          wireU64 maxLenO = sem.allreduceMax (fun s => wireU64 (lenSliceO s)) r →
                                                                          ∃ lenEqO, values_equal_u64 minLenO maxLenO = ok lenEqO ∧
                                                                            if !lenEqO then failPre .collectiveDescriptorMismatch
                                                                            else
                                                                              ∃ limO, allgather_total (descO r).len ranks = ok limO ∧
                                                                                match limO with
                                                                                | .Err _ => failPre .sizeLimit
                                                                                | .Ok totalO =>
                                                                                    totalO.val = (descO r).length * k ∧
                                                                                    ∃ wAllocO : Fin k → Std.I32,
                                                                                      (∀ s, phase_word (calls s).controls.allocates = ok (wAllocO s)) ∧
                                                                                      ∀ redAllocO : Std.I32,
                                                                                        [redAllocO.val] = sem.allreduceMin (fun s => [(wAllocO s).val]) r →
                                                                                        ∃ allocOkO, phase_passed redAllocO = ok allocOkO ∧
                                                                                          if !allocOkO then
                                                                                            failPre (if (calls r).controls.allocates then
                                                                                              .collectivePrecondition else .allocationFailed)
                                                                                          else
                                                                                            ∀ gatheredO : Slice Std.U8,
                                                                                              wireU8 gatheredO = sem.allgather (fun s => wireU8 (descO s)) r →
                                                                                              ∃ eqO, gathered_chunks_equal gatheredO (descO r) = ok eqO ∧
                                                                                                if !eqO then failPre .collectiveDescriptorMismatch
                                                                                                else afterControls := by
  intro failPre failEntry succeed staging
  have hproj := runtimeGates_project agreedDescriptor agreedOptions calls infoOk r
    hinfo hpreDesc hpreOpts hpreAxes
  have mkFailPre : ∀ e, runtimeGates agreedDescriptor agreedOptions calls infoOk r =
      .error (.pre e) → failPre e := fun e h => ⟨h, by rw [← hproj, h]; rfl⟩
  have mkFailEntry : ∀ e, runtimeGates agreedDescriptor agreedOptions calls infoOk r =
      .error e → failEntry e := fun e h => ⟨h, by rw [← hproj, h]; rfl⟩
  have mkSucceed : runtimeGates agreedDescriptor agreedOptions calls infoOk r = .ok () →
      succeed := fun h => ⟨h, by rw [← hproj, h]; rfl⟩
  have mkStaging :
      (if agreedDescriptor then .ok ()
       else (Agreement.descriptorAgreement (fun s => (calls s).descriptor) r).mapError EntryError.pre) =
        .ok () →
      AgreementEntry.agreePrepared (fun s => (calls s).prepared) r = .ok () →
      runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r = .ok () →
      staging := fun h1 h2 h3 =>
    stagingStage_of_agreeLocal sem (fun s => (calls s).staging) r
      (fun e he => mkFailPre e (by
        unfold runtimeGates; dsimp only; rw [h1, h2]; dsimp only [Except.mapError]; rw [h3, he]))
      (fun hok => mkSucceed (by
        unfold runtimeGates; dsimp only; rw [h1, h2]; dsimp only [Except.mapError]; rw [h3, hok]))
  cases had : agreedDescriptor with
  | true =>
    simp only [↓reduceIte]
    have h1 : (if agreedDescriptor then .ok ()
        else (Agreement.descriptorAgreement (fun s => (calls s).descriptor) r).mapError EntryError.pre) =
        .ok () := by simp [had]
    refine preparedStage_of_agreePrepared sem (fun s => (calls s).prepared) r
      (fun e he => mkFailPre e (by
        unfold runtimeGates; dsimp only; rw [h1, he]; rfl))
      (fun h2 => ?_)
    cases hopt : (calls r).options with
    | none =>
      exact mkStaging h1 h2 (by unfold runtimePrepareOptions; rw [hopt])
    | some c =>
      have mkInfo : (if agreedOptions then .ok ()
          else (Agreement.agreeControls (fun s => (calls s).controls) r).mapError EntryError.pre) =
          .ok () →
          InfoStage sem infoOk r failEntry staging := fun hctrlOk => by
        have hpoEq : runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r =
            runtimeInfoGuard infoOk r := by
          unfold runtimePrepareOptions; rw [hopt]; dsimp only; rw [hctrlOk]; simp [had]
        exact infoStage_of_phase sem infoOk r
          (fun e he => mkFailEntry e (by
            unfold runtimeGates; dsimp only; rw [h1, h2]; dsimp only [Except.mapError]; rw [hpoEq, he]))
          (fun hok => mkStaging h1 h2 (hpoEq.trans hok))
      cases hao : agreedOptions with
      | true =>
        simp only [↓reduceIte]
        exact mkInfo (by simp [hao])
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact controlsStage_of_agreeControls sem ranks hranks (fun s => (calls s).controls) r
          (fun e he => mkFailPre e (by
            have hpo : runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r =
                .error (.pre e) := by
              unfold runtimePrepareOptions; rw [hopt, hao]; simp [he]; rfl
            unfold runtimeGates; dsimp only; rw [h1, h2]; dsimp only [Except.mapError]; rw [hpo]))
          (fun hok => mkInfo (by simp [hao, hok]; rfl))
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    intro path shape extra grid decomposition permutation type_code width
      hpath hshape hextra hgrid hdecomp hperm htype hwidth out hout
    choose op hop_eq hdesc_op using fun s => mpi_call_operation_final (calls s)
    obtain ⟨built, localLen, fixed, hstage1, hrest1⟩ :=
      descriptorAgreement_final sem ranks hranks (fun s => (calls s).descriptor)
        op shape extra grid decomposition permutation type_code width path
        (fun s => (hdesc_op s).symm) hshape hextra hgrid hdecomp hperm htype hwidth hpath out hout r
    refine ⟨op, built, localLen, fixed, fun s => ⟨hop_eq s, hstage1 s⟩,
      fun minFixed maxFixed hminF hmaxF => ?_⟩
    obtain ⟨fixedEq, hfixedEq, hbr1⟩ := hrest1 minFixed maxFixed hminF hmaxF
    refine ⟨fixedEq, hfixedEq, ?_⟩
    cases fixedEq with
    | false =>
      simp only [Bool.not_false, ↓reduceIte] at hbr1 ⊢
      cases hbr : built r <;> rw [hbr] at hbr1 <;>
        exact mkFailPre _ (by unfold runtimeGates; simp [had, hbr1]; rfl)
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr1 ⊢
      cases hbr : built r with
      | error e =>
        rw [hbr] at hbr1
        exact mkFailPre e (by unfold runtimeGates; simp [had, hbr1]; rfl)
      | ok bytes_r =>
        rw [hbr] at hbr1
        intro desc hdesc
        obtain ⟨lim, hlim, hbr2⟩ := hbr1 desc hdesc
        refine ⟨lim, hlim, ?_⟩
        cases lim with
        | Err _ => exact mkFailPre .sizeLimit (by unfold runtimeGates; simp [had, hbr2]; rfl)
        | Ok total =>
          obtain ⟨htot, wDesc, hwDesc, hbr3⟩ := hbr2
          refine ⟨htot, wDesc, hwDesc, fun redDesc hredDesc => ?_⟩
          obtain ⟨descAllocOk, hdescAllocOk, hbr4⟩ := hbr3 redDesc hredDesc
          refine ⟨descAllocOk, hdescAllocOk, ?_⟩
          cases descAllocOk with
          | false =>
            simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte] at hbr4 ⊢
            have hda : (calls r).descriptor.allocates = (calls r).primary.allocates := rfl
            rw [hda] at hbr4
            cases ha : (calls r).primary.allocates <;>
              (rw [ha] at hbr4; exact mkFailPre _ (by unfold runtimeGates; simp [had, hbr4]; rfl))
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr4 ⊢
            intro gathered hgathered
            obtain ⟨descEq, hdescEq, hbr5⟩ := hbr4 gathered hgathered
            refine ⟨descEq, hdescEq, ?_⟩
            cases descEq with
            | false =>
              simp only [Bool.not_false, ↓reduceIte] at hbr5 ⊢
              exact mkFailPre .collectiveDescriptorMismatch
                (by unfold runtimeGates; simp [had, hbr5]; rfl)
            | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr5 ⊢
              have h1 : (if agreedDescriptor then .ok ()
                  else (Agreement.descriptorAgreement (fun s => (calls s).descriptor) r).mapError
                    EntryError.pre) = .ok () := by simp [had, hbr5]; rfl
              obtain ⟨wPrep, hwPrep, hprep⟩ :=
                agreePrepared_final sem (fun s => (calls s).prepared) r
              refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
              obtain ⟨prepOut, hprepOut, hprepRes⟩ := hprep redPrep hredPrep
              refine ⟨prepOut, hprepOut, ?_⟩
              cases prepOut with
              | PriorityLimit =>
                exact mkFailPre .sizeLimit (by
                  unfold runtimeGates; dsimp only; rw [h1, hprepRes]; rfl)
              | Precondition =>
                cases hpr : (calls r).prepared with
                | none =>
                  rw [hpr] at hprepRes
                  exact mkFailPre .collectivePrecondition (by
                    unfold runtimeGates; dsimp only; rw [h1, hprepRes]; rfl)
                | some le => cases le with
                  | byteLimit =>
                    rw [hpr] at hprepRes
                    exact mkFailPre .collectivePrecondition (by
                      unfold runtimeGates; dsimp only; rw [h1, hprepRes]; rfl)
                  | other e =>
                    rw [hpr] at hprepRes
                    exact mkFailPre e (by
                      unfold runtimeGates; dsimp only; rw [h1, hprepRes]; rfl)
              | Ok =>
                dsimp only at hprepRes ⊢
                cases hopt : (calls r).options with
                | none =>
                  exact mkStaging h1 hprepRes (by unfold runtimePrepareOptions; rw [hopt])
                | some c =>
                  dsimp only
                  have mkAfter : (if agreedOptions then .ok ()
                      else (Agreement.agreeControls (fun s => (calls s).controls) r).mapError
                        EntryError.pre) = .ok () →
                      AxesStage sem ranks calls r failPre
                        (InfoStage sem infoOk r failEntry staging) := fun hctrlOk => by
                    have hpoEq : runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r =
                        match (Agreement.agreeControls (fun s => (calls s).axes) r).mapError
                            EntryError.pre with
                        | .error e => .error e
                        | .ok () => runtimeInfoGuard infoOk r := by
                      unfold runtimePrepareOptions; rw [hopt]; dsimp only; rw [hctrlOk]; simp [had]
                    exact @axesStage_of_agreeControls k _ sem ranks hranks calls r _ _
                      (fun e he => mkFailPre e (by
                        unfold runtimeGates; dsimp only; rw [h1, hprepRes]
                        dsimp only [Except.mapError]; rw [hpoEq, he]; rfl))
                      (fun haxOk => infoStage_of_phase sem infoOk r
                        (fun e he => mkFailEntry e (by
                          unfold runtimeGates; dsimp only; rw [h1, hprepRes]
                          dsimp only [Except.mapError]; rw [hpoEq, haxOk]
                          dsimp only [Except.mapError]; rw [he]))
                        (fun hok => mkStaging h1 hprepRes (by
                          rw [hpoEq, haxOk]; dsimp only [Except.mapError]; exact hok)))
                  cases hao : agreedOptions with
                  | true =>
                    simp only [↓reduceIte]
                    exact mkAfter (by simp [hao])
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    exact controlsStage_of_agreeControls sem ranks hranks
                      (fun s => (calls s).controls) r
                      (fun e he => mkFailPre e (by
                        have hpo : runtimePrepareOptions agreedDescriptor agreedOptions calls infoOk r =
                            .error (.pre e) := by
                          unfold runtimePrepareOptions; rw [hopt, hao]; simp [he]; rfl
                        unfold runtimeGates; dsimp only; rw [h1, hprepRes]
                        dsimp only [Except.mapError]; rw [hpo]))
                      (fun hok => mkAfter (by simp [hao, hok]; rfl))

/-! ## 7. `entry` (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner`) -/

/-- **`AgreementEntry.entry`** (`mpi_io.rs::write_mpi_inner` and `mpi_io.rs::read_mpi_inner` over
ALL `AgreedInputs`): runs the exact staged pre-open gates of `gates_final` on both the default path
(`agreedDescriptor = false`) and the pre-agreed collection hand-off path (`agreedDescriptor = true`);
any rejection (including `MPI_Info` failure returning `.error .mpiInfo` on failing ranks and
`.error (.pre .collectivePrecondition)` on peers) returns its error while leaving `before`
untouched, and only when all active gates pass does it enter `later r`. -/
theorem entry_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {σ : Type} (agreedDescriptor agreedOptions : Bool)
    (calls : Fin k → AgreementEntry.Call) (infoOk : Fin k → Bool) (r : Fin k)
    (hinfo : ∀ s, infoOk s = (calls s).info.isNone)
    (hpreDesc : agreedDescriptor = true →
      Agreement.descriptorAgreement (fun s => (calls s).descriptor) r = .ok ())
    (hpreOpts : agreedOptions = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).controls) r = .ok ())
    (hpreAxes : agreedDescriptor = true → (calls r).options.isSome = true →
      Agreement.agreeControls (fun s => (calls s).axes) r = .ok ())
    (later : Fin k → ExceptT PreAgreementError (StateM σ) Unit) (before : σ) :
    let failPre (e : PreAgreementError) : Prop :=
      (runtimeEntry agreedDescriptor agreedOptions calls infoOk (liftLater later) r).run before =
        (.error (.pre e), before) ∧
      (AgreementEntry.entry calls later r).run before = (.error e, before)
    let failEntry (e : EntryError) : Prop :=
      (runtimeEntry agreedDescriptor agreedOptions calls infoOk (liftLater later) r).run before =
        (.error e, before) ∧
      (AgreementEntry.entry calls later r).run before =
        (.error (e.project ((calls r).info.getD .collectivePrecondition)), before)
    let succeed : Prop :=
      (runtimeEntry agreedDescriptor agreedOptions calls infoOk (liftLater later) r).run before =
        (liftLater later r).run before ∧
      (AgreementEntry.entry calls later r).run before = (later r).run before
    let staging : Prop := StagingStage sem (fun s => (calls s).staging) r failPre succeed
    if agreedDescriptor then
      PreparedStage sem (fun s => (calls s).prepared) r failPre
        (match (calls r).options with
         | none => staging
         | some _ =>
           if agreedOptions then InfoStage sem infoOk r failEntry staging
           else ControlsStage sem ranks (fun s => (calls s).controls) r failPre
                  (InfoStage sem infoOk r failEntry staging))
    else
      ∀ (path : Fin k → Option (Slice Std.U8))
        (shape extra grid decomposition permutation : Fin k → Slice Std.Usize)
        (type_code : Fin k → Std.U64) (width : Fin k → Std.Usize),
        (∀ s, (calls s).primary.path = (path s).map toBytes) →
        (∀ s, (calls s).primary.shape = vals (shape s)) →
        (∀ s, (calls s).primary.extra = vals (extra s)) →
        (∀ s, (calls s).primary.grid = vals (grid s)) →
        (∀ s, (calls s).primary.decomp = vals (decomposition s)) →
        (∀ s, (calls s).primary.perm = vals (permutation s)) →
        (∀ s, (calls s).primary.typeCode = (type_code s).val) →
        (∀ s, (calls s).primary.width = (width s).val) →
        ∀ (out : ∀ (s : Fin k) (ps : Slice Std.U8),
            path s = some ps → (toBytes ps).contains 0 = false → Slice Std.U8),
          (∀ s ps hp hn, (out s ps hp hn).length = 64 * 1024) →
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
                  failPre (match built r with
                    | .error e => e | .ok _ => .collectiveDescriptorMismatch)
                else
                  match built r with
                  | .error e => failPre e
                  | .ok _ =>
                    ∀ desc : Fin k → Slice Std.U8,
                      (∀ s, built s = .ok (toBytes (desc s))) →
                      ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                        match lim with
                        | .Err _ => failPre .sizeLimit
                        | .Ok total =>
                            total.val = (desc r).length * k ∧
                            ∃ wDesc : Fin k → Std.I32,
                              (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                              ∀ redDesc : Std.I32,
                                [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                                ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                                  if !descAllocOk then
                                    failPre (if (calls r).primary.allocates then
                                      .collectivePrecondition else .allocationFailed)
                                  else
                                    ∀ gathered : Slice Std.U8,
                                      wireU8 gathered =
                                        sem.allgather (fun s => wireU8 (desc s)) r →
                                      ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                        if !descEq then failPre .collectiveDescriptorMismatch
                                        else
                                          ∃ wPrep : Fin k → Std.I32,
                                            (∀ s, preparation_state_word
                                              (preparationLocalOf (calls s).prepared) = ok (wPrep s)) ∧
                                            ∀ redPrep : Std.I32,
                                              [redPrep.val] =
                                                sem.allreduceMax (fun s => [(wPrep s).val]) r →
                                              ∃ prepOut, preparation_outcome redPrep = ok prepOut ∧
                                                match prepOut with
                                                | .PriorityLimit => failPre .sizeLimit
                                                | .Precondition =>
                                                    failPre (match (calls r).prepared with
                                                      | some (.other e) => e
                                                      | _ => .collectivePrecondition)
                                                | .Ok =>
                                                    match (calls r).options with
                                                    | none => staging
                                                    | some _ =>
                                                      let afterControls : Prop :=
                                                        AxesStage sem ranks calls r failPre
                                                          (InfoStage sem infoOk r failEntry staging)
                                                      if agreedOptions then afterControls
                                                      else
                                                        ∀ (H : Type) (inst : OptionHints H) (h : Fin k → H)
                                                          (mode : Fin k → Std.U64) (extraO : Fin k → Slice Std.U64)
                                                          (count max_key max_val : Fin k → Std.Usize),
                                                          (∀ s, (calls s).controls.mode = (mode s).val) →
                                                          (∀ s, (calls s).controls.extra = (extraO s).val.map (·.val)) →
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
                                                                (∃ srO, options_descriptor_size inst
                                                                    (extraO s).len (h s) (count s) = ok srO ∧
                                                                  match srO with
                                                                  | .Err _ => localResO s = .error .sizeLimit
                                                                  | .Ok szO =>
                                                                      ∃ hsO : (calls s).controls.size = some szO.val,
                                                                        if hbO : (calls s).controls.builds then
                                                                          ∃ validO outO',
                                                                            write_options_descriptor inst
                                                                              (outO s szO hsO hbO) (mode s)
                                                                              (extraO s) (h s) (count s)
                                                                              (max_key s) (max_val s) =
                                                                                ok (validO, outO') ∧
                                                                            localResO s =
                                                                              if validO then .ok (toBytes outO')
                                                                              else .error .invalidInput
                                                                        else
                                                                          localResO s = .error .allocationFailed) ∧
                                                                phase_word (localResO s).isOk = ok (wBuildO s)) ∧
                                                              ∀ redBuildO : Std.I32,
                                                                [redBuildO.val] =
                                                                  sem.allreduceMin (fun s => [(wBuildO s).val]) r →
                                                                ∃ allBuiltO, phase_passed redBuildO = ok allBuiltO ∧
                                                                  if !allBuiltO then
                                                                    failPre (match localResO r with
                                                                      | .error e => e | .ok _ => .collectivePrecondition)
                                                                  else
                                                                    ∀ descO : Fin k → Slice Std.U8,
                                                                      (∀ s, localResO s = .ok (toBytes (descO s))) →
                                                                      ∀ lenSliceO : Fin k → Slice Std.U64,
                                                                        (∀ s, wireU64 (lenSliceO s) = [((descO s).length : ℤ)]) →
                                                                        ∀ minLenO maxLenO : Slice Std.U64,
                                                                          wireU64 minLenO = sem.allreduceMin (fun s => wireU64 (lenSliceO s)) r →
                                                                          wireU64 maxLenO = sem.allreduceMax (fun s => wireU64 (lenSliceO s)) r →
                                                                          ∃ lenEqO, values_equal_u64 minLenO maxLenO = ok lenEqO ∧
                                                                            if !lenEqO then failPre .collectiveDescriptorMismatch
                                                                            else
                                                                              ∃ limO, allgather_total (descO r).len ranks = ok limO ∧
                                                                                match limO with
                                                                                | .Err _ => failPre .sizeLimit
                                                                                | .Ok totalO =>
                                                                                    totalO.val = (descO r).length * k ∧
                                                                                    ∃ wAllocO : Fin k → Std.I32,
                                                                                      (∀ s, phase_word (calls s).controls.allocates = ok (wAllocO s)) ∧
                                                                                      ∀ redAllocO : Std.I32,
                                                                                        [redAllocO.val] = sem.allreduceMin (fun s => [(wAllocO s).val]) r →
                                                                                        ∃ allocOkO, phase_passed redAllocO = ok allocOkO ∧
                                                                                          if !allocOkO then
                                                                                            failPre (if (calls r).controls.allocates then
                                                                                              .collectivePrecondition else .allocationFailed)
                                                                                          else
                                                                                            ∀ gatheredO : Slice Std.U8,
                                                                                              wireU8 gatheredO = sem.allgather (fun s => wireU8 (descO s)) r →
                                                                                              ∃ eqO, gathered_chunks_equal gatheredO (descO r) = ok eqO ∧
                                                                                                if !eqO then failPre .collectiveDescriptorMismatch
                                                                                                else afterControls := by
  intro failPre failEntry succeed staging
  have hg := gates_final sem ranks hranks agreedDescriptor agreedOptions calls infoOk r
    hinfo hpreDesc hpreOpts hpreAxes
  have hrunRt := runtimeEntry_run agreedDescriptor agreedOptions calls infoOk (liftLater later) r before
  have hrunAlg := AgreementEntry.entry_run calls later r before
  have liftPre : ∀ e,
      (runtimeGates agreedDescriptor agreedOptions calls infoOk r = .error (.pre e) ∧
        AgreementEntry.gates calls r = .error e) → failPre e := fun e ⟨h1, h2⟩ =>
    ⟨by rw [hrunRt, h1], by rw [hrunAlg, h2]⟩
  have liftEntry : ∀ e,
      (runtimeGates agreedDescriptor agreedOptions calls infoOk r = .error e ∧
        AgreementEntry.gates calls r =
          .error (e.project ((calls r).info.getD .collectivePrecondition))) → failEntry e :=
    fun e ⟨h1, h2⟩ => ⟨by rw [hrunRt, h1], by rw [hrunAlg, h2]⟩
  have liftOk :
      (runtimeGates agreedDescriptor agreedOptions calls infoOk r = .ok () ∧
        AgreementEntry.gates calls r = .ok ()) → succeed := fun ⟨h1, h2⟩ =>
    ⟨by rw [hrunRt, h1], by rw [hrunAlg, h2]⟩
  have liftStg : StagingStage sem (fun s => (calls s).staging) r _ _ → staging :=
    stagingStage_mono liftPre liftOk
  cases agreedDescriptor with
  | true =>
    simp only [↓reduceIte] at hg ⊢
    refine preparedStage_mono liftPre ?_ hg
    cases hopt : (calls r).options with
    | none => exact liftStg
    | some c =>
      cases agreedOptions with
      | true =>
        simp only [↓reduceIte]
        exact infoStage_mono liftEntry liftStg
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact controlsStage_mono liftPre (infoStage_mono liftEntry liftStg)
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hg ⊢
    intro path shape extra grid decomposition permutation type_code width
      hpath hshape hextra hgrid hdecomp hperm htype hwidth out hout
    obtain ⟨op, built, localLen, fixed, hstage1, hrest1⟩ :=
      hg path shape extra grid decomposition permutation type_code width
        hpath hshape hextra hgrid hdecomp hperm htype hwidth out hout
    refine ⟨op, built, localLen, fixed, hstage1, fun minFixed maxFixed hminF hmaxF => ?_⟩
    obtain ⟨fixedEq, hfixedEq, hbr1⟩ := hrest1 minFixed maxFixed hminF hmaxF
    refine ⟨fixedEq, hfixedEq, ?_⟩
    cases fixedEq with
    | false =>
      simp only [Bool.not_false, ↓reduceIte] at hbr1 ⊢
      cases hbr : built r <;> rw [hbr] at hbr1 <;> exact liftPre _ hbr1
    | true =>
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr1 ⊢
      cases hbr : built r with
      | error e => rw [hbr] at hbr1; exact liftPre e hbr1
      | ok bytes_r =>
        rw [hbr] at hbr1
        intro desc hdesc
        obtain ⟨lim, hlim, hbr2⟩ := hbr1 desc hdesc
        refine ⟨lim, hlim, ?_⟩
        cases lim with
        | Err _ => exact liftPre .sizeLimit hbr2
        | Ok total =>
          obtain ⟨htot, wDesc, hwDesc, hbr3⟩ := hbr2
          refine ⟨htot, wDesc, hwDesc, fun redDesc hredDesc => ?_⟩
          obtain ⟨descAllocOk, hdescAllocOk, hbr4⟩ := hbr3 redDesc hredDesc
          refine ⟨descAllocOk, hdescAllocOk, ?_⟩
          cases descAllocOk with
          | false =>
            simp only [Bool.not_false, ↓reduceIte] at hbr4 ⊢
            cases ha : (calls r).primary.allocates <;> rw [ha] at hbr4 <;> exact liftPre _ hbr4
          | true =>
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr4 ⊢
            intro gathered hgathered
            obtain ⟨descEq, hdescEq, hbr5⟩ := hbr4 gathered hgathered
            refine ⟨descEq, hdescEq, ?_⟩
            cases descEq with
            | false => simp only [Bool.not_false, ↓reduceIte] at hbr5 ⊢; exact liftPre _ hbr5
            | true =>
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr5 ⊢
              obtain ⟨wPrep, hwPrep, hprep⟩ := hbr5
              refine ⟨wPrep, hwPrep, fun redPrep hredPrep => ?_⟩
              obtain ⟨prepOut, hprepOut, hprepRes⟩ := hprep redPrep hredPrep
              refine ⟨prepOut, hprepOut, ?_⟩
              cases prepOut with
              | PriorityLimit => exact liftPre .sizeLimit hprepRes
              | Precondition =>
                cases hpr : (calls r).prepared with
                | none => rw [hpr] at hprepRes; exact liftPre _ hprepRes
                | some le => cases le with
                  | byteLimit => rw [hpr] at hprepRes; exact liftPre _ hprepRes
                  | other e => rw [hpr] at hprepRes; exact liftPre _ hprepRes
              | Ok =>
                dsimp only at hprepRes ⊢
                cases hopt : (calls r).options with
                | none => rw [hopt] at hprepRes; exact liftStg hprepRes
                | some c =>
                  rw [hopt] at hprepRes
                  dsimp only at hprepRes ⊢
                  have liftAfter := @axesStage_mono k _ sem ranks calls r _ _ _ _
                    liftPre (@infoStage_mono k _ sem infoOk r _ _ _ _ liftEntry liftStg)
                  cases agreedOptions with
                  | true =>
                    simp only [↓reduceIte] at hprepRes ⊢
                    exact liftAfter hprepRes
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte] at hprepRes ⊢
                    exact controlsStage_mono liftPre liftAfter hprepRes

/-! ## 8. Concrete finite-list satisfiability witnesses (both `AgreedInputs` branches & `MPI_Info`) -/

private def listMpiSem2 : MpiSemantics 2 where
  allreduceMax send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.sup' univ_nonempty fun s => (send s).getD i 0
  allreduceMin send _ := List.ofFn fun i : Fin (send 0).length =>
    univ.inf' univ_nonempty fun s => (send s).getD i 0
  allgather send _ := (List.ofFn send).flatten
  bcast root buf _ := buf root
  allreduceMax_lanes n send h _ := by obtain rfl := h 0; rfl
  allreduceMin_lanes n send h _ := by obtain rfl := h 0; rfl
  allgather_concat _ _ _ _ := rfl
  bcast_root _ _ _ _ _ := rfl

private def listToListN {α : Type} : (l : List α) → Aeneas.Data.ListN.ListN α l.length
  | [] => .nil
  | x :: xs => .cons x (listToListN xs)

private lemma listToListN_toList {α : Type} (l : List α) : (listToListN l).toList = l := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [listToListN, Aeneas.Data.ListN.ListN.toList, ih]

private def mkSlice {α : Type} (l : List α) (h : l.length ≤ Usize.max) : Slice α :=
  Slice.mk l.length (listToListN l) h

private lemma mkSlice_val {α : Type} (l : List α) (h : l.length ≤ Usize.max) :
    (mkSlice l h).val = l := listToListN_toList l

private lemma mkSlice_length {α : Type} (l : List α) (h : l.length ≤ Usize.max) :
    (mkSlice l h).length = l.length := by
  simp [Slice.length, mkSlice_val]

private def emptyHintsInst : OptionHints Unit where
  key _ _ := ok (mkSlice [] (Nat.zero_le _))
  value _ _ := ok (mkSlice [] (Nat.zero_le _))

private lemma emptyHintsBytes : HintBytes emptyHintsInst () [] := by
  intro i h; simp at h

private def witnessControls : Agreement.Controls := ⟨0, [], [], 256, 1024, true, true⟩

private def witnessPrimary : Agreement.Primary :=
  ⟨1, some [47, 97], [4, 3], [], [2], [1], [0, 1], 10, 8, true⟩

private def witnessCall (infoErr : Option PreAgreementError) : AgreementEntry.Call :=
  ⟨true, witnessPrimary, none, some witnessControls, true, true, infoErr, none⟩

private lemma witnessPrimary_agreed (r : Fin 2) (calls : Fin 2 → AgreementEntry.Call)
    (hd : ∀ s, (calls s).descriptor = (witnessCall none).descriptor) :
    Agreement.descriptorAgreement (fun s => (calls s).descriptor) r = .ok () := by
  have hfun : (fun s => (calls s).descriptor) = fun _ : Fin 2 => (witnessCall none).descriptor := by
    funext s; exact hd s
  rw [hfun]; revert r; decide +kernel

private lemma witnessAxes_agreed (r : Fin 2) (calls : Fin 2 → AgreementEntry.Call)
    (ha : ∀ s, (calls s).axes = (witnessCall none).axes) :
    Agreement.agreeControls (fun s => (calls s).axes) r = .ok () := by
  have hfun : (fun s => (calls s).axes) = fun _ : Fin 2 => (witnessCall none).axes := by
    funext s; exact ha s
  rw [hfun]; revert r; decide +kernel

private lemma ok_phase_word_true : phase_word true = ok 1#i32 := rfl
private lemma ok_phase_word_false : phase_word false = ok 0#i32 := rfl
private lemma ok_phase_passed_1 : phase_passed 1#i32 = ok true := by
  have h := phase_passed_spec 1#i32; simpa using h
private lemma ok_phase_passed_0 : phase_passed 0#i32 = ok false := by
  have h := phase_passed_spec 0#i32; simpa using h

/-- Concrete 2-rank witness for `prepareOptions_final` on BOTH:
1. Pre-agreed collection hand-off (`agreedDescriptor = true`, 6 wire calls: controls + info, no axes);
2. `MPI_Info` rank-local failure (`infoOk = ![false, true]`): rank 0 returns `.error .mpiInfo`
   (`IoError::Mpi`), rank 1 returns `.error (.pre .collectivePrecondition)`, and both project to
   `AgreementEntry.prepareOptions`. -/
theorem prepareOptions_final_witness_preagreed_and_mpiInfo :
    (∀ r : Fin 2,
      runtimePrepareOptions true false (fun _ => witnessCall none) (fun _ => true) r = .ok () ∧
      AgreementEntry.prepareOptions (fun _ => witnessCall none) r = .ok ()) ∧
    (let calls : Fin 2 → AgreementEntry.Call := ![witnessCall (some .invalidInput), witnessCall none]
     let infoOk : Fin 2 → Bool := ![false, true]
     runtimePrepareOptions true false calls infoOk 0 = .error .mpiInfo ∧
     AgreementEntry.prepareOptions calls 0 = .error .invalidInput ∧
     runtimePrepareOptions true false calls infoOk 1 = .error (.pre .collectivePrecondition) ∧
     AgreementEntry.prepareOptions calls 1 = .error .collectivePrecondition) := by
  have runControls : ∀ (calls : Fin 2 → AgreementEntry.Call) (infoOk : Fin 2 → Bool)
      (hinfo : ∀ s, infoOk s = (calls s).info.isNone)
      (hctrl : ∀ s, (calls s).controls = witnessControls)
      (hopt : ∀ s, (calls s).options = some witnessControls)
      (hax : ∀ s, (calls s).axes = (witnessCall none).axes) (r : Fin 2),
      InfoStage listMpiSem2 infoOk r
        (fun e =>
          runtimePrepareOptions true false calls infoOk r = .error e ∧
          AgreementEntry.prepareOptions calls r =
            .error (e.project ((calls r).info.getD .collectivePrecondition)))
        (runtimePrepareOptions true false calls infoOk r = .ok () ∧
          AgreementEntry.prepareOptions calls r = .ok ()) := by
    intro calls infoOk hinfo hctrl hopt hax r
    have hpo := prepareOptions_final listMpiSem2 2#u64 rfl true false calls infoOk r hinfo
      (by intro h; cases h) (fun _ _ => witnessAxes_agreed r calls hax)
    simp only [hopt r, Bool.false_eq_true, ↓reduceIte] at hpo
    let extra0 : Slice Std.U64 := mkSlice [] (Nat.zero_le _)
    let out16 : Slice Std.U8 := mkSlice (List.replicate 16 0#u8) (by have := usize_max_ge; simp; omega)
    have hc := hpo Unit emptyHintsInst (fun _ => ()) (fun _ => 0#u64) (fun _ => extra0)
      (fun _ => 0#usize) (fun _ => 256#usize) (fun _ => 1024#usize)
      (fun s => by simp [hctrl s, witnessControls])
      (fun s => by simp [hctrl s, witnessControls, extra0, mkSlice_val])
      (fun s => by simp [hctrl s, witnessControls])
      (fun s => by simp [hctrl s, witnessControls])
      (fun s => by simp [hctrl s, witnessControls])
      (fun s => by rw [hctrl s]; exact emptyHintsBytes)
      (fun _ _ _ _ => out16)
      (fun s sz hs _ => by
        have hsz : sz.val = 16 := by
          rw [hctrl s] at hs; simp [witnessControls, Agreement.Controls.size] at hs; omega
        simp [out16, mkSlice_length, hsz])
    obtain ⟨localRes, wBuild, hst, hrest⟩ := hc
    have hlr_ok : ∀ s, ∃ d : Slice Std.U8, localRes s = .ok (toBytes d) ∧ d.length = 16 ∧
        toBytes d = List.replicate 16 0 := fun s => by
      obtain ⟨⟨sr, hsr, hsr_m⟩, _⟩ := hst s
      obtain ⟨sr1, hsr1, hm1⟩ := write_options_descriptor_hintsOk_final emptyHintsInst ()
        witnessControls 0#u64 extra0 0#usize 256#usize 1024#usize
        rfl (by simp [extra0, mkSlice_val, witnessControls]) rfl rfl rfl emptyHintsBytes
      obtain ⟨sr2, hsr2, hm2⟩ := write_options_descriptor_bytes_final emptyHintsInst ()
        witnessControls 0#u64 extra0 0#usize 256#usize 1024#usize
        rfl (by simp [extra0, mkSlice_val, witnessControls]) rfl emptyHintsBytes
      have hsr_eq1 := ok_inj (hsr.symm.trans hsr1)
      have hsr_eq2 := ok_inj (hsr.symm.trans hsr2)
      rw [← hsr_eq1] at hm1
      rw [← hsr_eq2] at hm2
      cases sr with
      | Err _ =>
        have : witnessControls.size = some 16 := by decide
        rw [this] at hm1; cases hm1
      | Ok sz =>
        obtain ⟨hs, hbu⟩ := hsr_m
        have hsz16 : sz.val = 16 := by
          have : witnessControls.size = some 16 := by decide
          rw [this] at hm1; exact (Option.some.inj hm1.1).symm
        have hb : (calls s).controls.builds = true := by simp [hctrl s, witnessControls]
        rw [dite_eq_left hb] at hbu
        obtain ⟨valid, out', hwr, hlr⟩ := hbu
        obtain ⟨v1, o1, hwr1, hv1⟩ := hm1.2.2 rfl out16 (by simp [out16, mkSlice_length, hsz16])
        obtain ⟨v2, o2, hwr2, ho2⟩ := hm2.2.2 rfl out16 (by simp [out16, mkSlice_length, hsz16])
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_inj (hwr.symm.trans hwr1))
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_inj (hwr.symm.trans hwr2))
        have hvT : valid = true := hv1.trans (by decide)
        subst hvT
        have hbytes16 : toBytes out' = List.replicate 16 0 :=
          (ho2 rfl).trans (by decide)
        exact ⟨out', by simpa using hlr, by rw [← toBytes_length, hbytes16]; rfl, hbytes16⟩
    have hwBuild1 : ∀ s, wBuild s = 1#i32 := fun s => by
      obtain ⟨d, hd, _, _⟩ := hlr_ok s
      have hw := (hst s).2
      rw [hd] at hw; exact ok_inj (hw.symm.trans ok_phase_word_true)
    obtain ⟨allBuilt, hab, hbr1⟩ := hrest 1#i32 (by
      rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]
      simp [hwBuild1])
    have habT : allBuilt = true := ok_inj (hab.symm.trans ok_phase_passed_1)
    subst habT
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr1
    choose desc hdesc hdlen hdb using hlr_ok
    let len16 : Slice Std.U64 := mkSlice [16#u64] (by have := usize_max_ge; simp; omega)
    have hlen16_wire : wireU64 len16 = [16] := by simp [len16, wireU64, mkSlice_val]
    obtain ⟨lenEq, hlenEq, hbr2⟩ := hbr1 desc hdesc (fun _ => len16)
      (fun s => by rw [hlen16_wire, hdlen s]; rfl) len16 len16
      (by rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => by rw [hlen16_wire]; rfl) r]
          simp [hlen16_wire])
      (by rw [listMpiSem2.allreduceMax_lanes 1 _ (fun _ => by rw [hlen16_wire]; rfl) r]
          simp [hlen16_wire])
    have hveq := valuesEqual_final (K := 1) listMpiSem2 (fun _ => len16)
      (fun _ => by simp [len16, mkSlice_length]) r len16 len16
      (by rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => by rw [hlen16_wire]; rfl) r]
          simp [hlen16_wire])
      (by rw [listMpiSem2.allreduceMax_lanes 1 _ (fun _ => by rw [hlen16_wire]; rfl) r]
          simp [hlen16_wire])
    have hleT : lenEq = true := by
      have h1 := ok_inj (hlenEq.symm.trans hveq)
      rw [h1]; exact decide_eq_true ((Agreement.valuesEqual_iff _).mpr fun _ _ => rfl)
    subst hleT
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr2
    obtain ⟨lim, hlim, hbr3⟩ := hbr2
    have hlimSpec := allgather_total_withinLimit_final (desc r).len 2#u64
    obtain ⟨lim', hlim', hlimVal⟩ := hlimSpec
    have hlimEq := ok_inj (hlim.symm.trans hlim')
    subst hlimEq
    cases lim with
    | Err _ =>
      have hw : Agreement.withinLimit 2 (desc r).len.val = true := by
        rw [Slice.len_val, hdlen r]; decide
      have h2v : (2#u64 : Std.U64).val = 2 := rfl
      rw [h2v, hw] at hlimVal; simp [resultVal] at hlimVal
    | Ok total =>
      obtain ⟨_, wAlloc, hwAlloc, hbr4⟩ := hbr3
      have hwA1 : ∀ s, wAlloc s = 1#i32 := fun s => by
        have h := hwAlloc s
        rw [show (calls s).controls.allocates = true by simp [hctrl s, witnessControls]] at h
        exact ok_inj (h.symm.trans ok_phase_word_true)
      obtain ⟨allocOk, hao, hbr5⟩ := hbr4 1#i32 (by
        rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]; simp [hwA1])
      have haoT : allocOk = true := ok_inj (hao.symm.trans ok_phase_passed_1)
      subst haoT
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr5
      let gath32 : Slice Std.U8 := mkSlice (List.replicate 32 0#u8) (by have := usize_max_ge; simp; omega)
      have hwireDesc : ∀ s, wireU8 (desc s) = List.replicate 16 0 := fun s => by
        have h1 : wireU8 (desc s) = (toBytes (desc s)).map (fun b : UInt8 => (b.toNat : ℤ)) := by
          unfold wireU8 toBytes; rw [List.map_map]
          congr 1; funext x
          have hx : (UInt8.ofNat x.val).toNat = x.val := by
            rw [UInt8.toNat_ofNat']; exact Nat.mod_eq_of_lt x.hBounds
          simp [hx]
        rw [h1, hdb s]; rfl
      obtain ⟨eqC, heqC, hbr6⟩ := hbr5 gath32 (by
        rw [listMpiSem2.allgather_concat 16 _ (fun s => by rw [hwireDesc s]; rfl) r]
        have hfl : (List.ofFn fun s : Fin 2 => wireU8 (desc s)).flatten =
            wireU8 (desc 0) ++ wireU8 (desc 1) := by simp [List.ofFn_succ]
        rw [hfl, hwireDesc 0, hwireDesc 1]
        simp [gath32, wireU8, mkSlice_val])
      have hceq := gathered_chunks_equal_final gath32 (desc r) (by rw [hdlen r]; omega)
      have heqT : eqC = true := by
        have h1 := ok_inj (heqC.symm.trans hceq)
        rw [h1, hdb r, hdlen r]
        have hg32 : toBytes gath32 = List.replicate 32 0 := by simp [gath32, toBytes, mkSlice_val]
        rw [hg32]
        decide
      subst heqT
      simpa only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] using hbr6
  constructor
  · intro r
    have hinf := runControls (fun _ => witnessCall none) (fun _ => true)
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) r
    obtain ⟨wInfo, hwInfo, hrest⟩ := hinf
    have hw1 : ∀ s, wInfo s = 1#i32 := fun s => ok_inj ((hwInfo s).symm.trans ok_phase_word_true)
    obtain ⟨okI, hokI, hres⟩ := hrest 1#i32 (by
      rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]; simp [hw1])
    have hokT : okI = true := ok_inj (hokI.symm.trans ok_phase_passed_1)
    subst hokT
    simpa only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] using hres
  · intro calls infoOk
    have runRank : ∀ r : Fin 2,
        runtimePrepareOptions true false calls infoOk r =
          .error (if infoOk r then .pre .collectivePrecondition else .mpiInfo) ∧
        AgreementEntry.prepareOptions calls r =
          .error ((if infoOk r then EntryError.pre .collectivePrecondition else .mpiInfo).project
            ((calls r).info.getD .collectivePrecondition)) := fun r => by
      have hinf := runControls calls infoOk
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl) r
      obtain ⟨wInfo, hwInfo, hrest⟩ := hinf
      have hw0 : wInfo 0 = 0#i32 := ok_inj ((hwInfo 0).symm.trans ok_phase_word_false)
      have hw1 : wInfo 1 = 1#i32 := ok_inj ((hwInfo 1).symm.trans ok_phase_word_true)
      have hmin0 : [((0#i32 : Std.I32).val)] =
          listMpiSem2.allreduceMin (fun s => [(wInfo s).val]) r := by
        rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]
        have hinf0 : (univ.inf' univ_nonempty fun s : Fin 2 => (wInfo s).val) = 0 := by
          have : (fun s : Fin 2 => (wInfo s).val) = ![0, 1] := by
            funext s; fin_cases s <;> simp [hw0, hw1]
          rw [this]; decide
        simpa [List.ofFn_succ, List.ofFn_zero] using hinf0.symm
      obtain ⟨okI, hokI, hres⟩ := hrest 0#i32 hmin0
      have hokF : okI = false := ok_inj (hokI.symm.trans ok_phase_passed_0)
      subst hokF
      simpa only [Bool.not_false, ↓reduceIte] using hres
    have h0 := runRank 0
    have h1 := runRank 1
    exact ⟨by simpa [infoOk] using h0.1,
      by simpa [calls, infoOk, witnessCall, EntryError.project] using h0.2,
      by simpa [infoOk] using h1.1,
      by simpa [calls, infoOk, witnessCall, EntryError.project] using h1.2⟩

/-- Concrete 2-rank witness for `gates_final` and `entry_final` on BOTH `agreedDescriptor = true`
(collection hand-off skipping descriptor & axes: passing to `later` modifying state `0 -> 1`, AND
rejecting on `MPI_Info` failure leaving state `0` unchanged with `.error .mpiInfo` on rank 0 and
`.error (.pre .collectivePrecondition)` on rank 1) AND `agreedDescriptor = false` (default path
running `mpi_call_operation` + `descriptor_agreement`). -/
theorem gates_and_entry_final_witness_both_branches :
    let later : Fin 2 → ExceptT PreAgreementError (StateM ℕ) Unit :=
      fun _ => ExceptT.mk (modify (· + 1) *> pure (.ok ()))
    -- (1) Pre-agreed path (`agreedDescriptor = true`, `options = none`) enters `later` (`0 -> 1`):
    (let calls := fun _ : Fin 2 => { witnessCall none with options := none }
     ∀ r : Fin 2,
       runtimeGates true false calls (fun _ => true) r = .ok () ∧
       (runtimeEntry true false calls (fun _ => true) (liftLater later) r).run 0 = (.ok (), 1) ∧
       (AgreementEntry.entry calls later r).run 0 = (.ok (), 1)) ∧
    -- (2) Pre-agreed path (`agreedDescriptor = true`, `options = some`, `MPI_Info` failure)
    --     returns `.error .mpiInfo` on rank 0 and `.error (.pre .collectivePrecondition)` on rank 1
    --     while leaving state `0` untouched:
    (let calls : Fin 2 → AgreementEntry.Call := ![witnessCall (some .invalidInput), witnessCall none]
     let infoOk : Fin 2 → Bool := ![false, true]
     (runtimeEntry true false calls infoOk (liftLater later) 0).run 0 = (.error .mpiInfo, 0) ∧
     (AgreementEntry.entry calls later 0).run 0 = (.error .invalidInput, 0) ∧
     (runtimeEntry true false calls infoOk (liftLater later) 1).run 0 =
       (.error (.pre .collectivePrecondition), 0) ∧
     (AgreementEntry.entry calls later 1).run 0 = (.error .collectivePrecondition, 0)) ∧
    -- (3) Default path (`agreedDescriptor = false`) instantiates `gates_final` and `entry_final`
    --     through `mpi_call_operation`, `primary_path_has_nul`, `write_primary_descriptor`,
    --     `primary_fixed_header`, and `values_equal_u64` (operation mismatch `write` vs `read`
    --     stops at Stage 1 leaving state `0` untouched):
    (let calls : Fin 2 → AgreementEntry.Call :=
       ![{ witnessCall none with options := none },
         { witnessCall none with write := false, options := none }]
     ∀ r : Fin 2,
       runtimeGates false false calls (fun _ => true) r = .error (.pre .collectiveDescriptorMismatch) ∧
       (runtimeEntry false false calls (fun _ => true) (liftLater later) r).run 0 =
         (.error (.pre .collectiveDescriptorMismatch), 0) ∧
       (AgreementEntry.entry calls later r).run 0 = (.error .collectiveDescriptorMismatch, 0)) := by
  intro later
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Pre-agreed path (`agreedDescriptor = true`, `options = none`)
    intro calls r
    have hdesc : Agreement.descriptorAgreement (fun s => (calls s).descriptor) r = .ok () := by
      revert r; decide +kernel
    have hg := gates_final listMpiSem2 2#u64 rfl true false calls (fun _ => true) r
      (fun _ => rfl) (fun _ => hdesc) (by intro h; cases h) (by intro _ h; cases h)
    have he := entry_final listMpiSem2 2#u64 rfl true false calls (fun _ => true) r
      (fun _ => rfl) (fun _ => hdesc) (by intro h; cases h) (by intro _ h; cases h) later 0
    simp only [↓reduceIte, calls] at hg he
    obtain ⟨wP, hwP, hrP⟩ := he
    have hwP0 : ∀ s, wP s = 0#i32 := fun s => ok_inj ((hwP s).symm.trans rfl)
    obtain ⟨po, hpo, hstg⟩ := hrP 0#i32 (by
      rw [listMpiSem2.allreduceMax_lanes 1 _ (fun _ => rfl) r]; simp [hwP0])
    have hpoOk : po = .Ok := ok_inj (hpo.symm.trans (by simpa using preparation_outcome_spec 0#i32))
    subst hpoOk
    obtain ⟨wS, hwS, hrS⟩ := hstg
    have hwS1 : ∀ s, wS s = 1#i32 := fun s => ok_inj ((hwS s).symm.trans ok_phase_word_true)
    obtain ⟨so, hso, hres⟩ := hrS 1#i32 (by
      rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]; simp [hwS1])
    have hsoT : so = true := ok_inj (hso.symm.trans ok_phase_passed_1)
    subst hsoT
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hres
    obtain ⟨wPg, hwPg, hrPg⟩ := hg
    have hwPg0 : ∀ s, wPg s = 0#i32 := fun s => ok_inj ((hwPg s).symm.trans rfl)
    obtain ⟨pog, hpog, hstgg⟩ := hrPg 0#i32 (by
      rw [listMpiSem2.allreduceMax_lanes 1 _ (fun _ => rfl) r]; simp [hwPg0])
    have hpogOk : pog = .Ok := ok_inj (hpog.symm.trans (by simpa using preparation_outcome_spec 0#i32))
    subst hpogOk
    obtain ⟨wSg, hwSg, hrSg⟩ := hstgg
    have hwSg1 : ∀ s, wSg s = 1#i32 := fun s => ok_inj ((hwSg s).symm.trans ok_phase_word_true)
    obtain ⟨sog, hsog, hresg⟩ := hrSg 1#i32 (by
      rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]; simp [hwSg1])
    have hsogT : sog = true := ok_inj (hsog.symm.trans ok_phase_passed_1)
    subst hsogT
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hresg
    exact ⟨hresg.1, hres.1, hres.2⟩
  · -- (2) Pre-agreed path with `MPI_Info` failure
    intro calls infoOk
    obtain ⟨hp0, ha0, hp1, ha1⟩ := prepareOptions_final_witness_preagreed_and_mpiInfo.2
    have hrun0 := runtimeEntry_run true false calls infoOk (liftLater later) 0 0
    have hrun1 := runtimeEntry_run true false calls infoOk (liftLater later) 1 0
    have halg0 := AgreementEntry.entry_run calls later 0 0
    have halg1 := AgreementEntry.entry_run calls later 1 0
    have hprep0 : AgreementEntry.agreePrepared (fun s => (calls s).prepared) 0 = .ok () := by decide +kernel
    have hprep1 : AgreementEntry.agreePrepared (fun s => (calls s).prepared) 1 = .ok () := by decide +kernel
    have hdesc0 : Agreement.descriptorAgreement (fun s => (calls s).descriptor) 0 = .ok () :=
      witnessPrimary_agreed 0 calls (fun s => by fin_cases s <;> rfl)
    have hdesc1 : Agreement.descriptorAgreement (fun s => (calls s).descriptor) 1 = .ok () :=
      witnessPrimary_agreed 1 calls (fun s => by fin_cases s <;> rfl)
    have hrg0 : runtimeGates true false calls infoOk 0 = .error .mpiInfo := by
      unfold runtimeGates; simp only [↓reduceIte, hprep0, Except.mapError]
      rw [show runtimePrepareOptions true false calls infoOk 0 = .error .mpiInfo from hp0]
    have hrg1 : runtimeGates true false calls infoOk 1 = .error (.pre .collectivePrecondition) := by
      unfold runtimeGates; simp only [↓reduceIte, hprep1, Except.mapError]
      rw [show runtimePrepareOptions true false calls infoOk 1 = .error (.pre .collectivePrecondition) from hp1]
    have hag0 : AgreementEntry.gates calls 0 = .error .invalidInput := by
      unfold AgreementEntry.gates; simp only [Bind.bind, Except.bind, hdesc0, hprep0]
      rw [show AgreementEntry.prepareOptions calls 0 = .error .invalidInput from ha0]
    have hag1 : AgreementEntry.gates calls 1 = .error .collectivePrecondition := by
      unfold AgreementEntry.gates; simp only [Bind.bind, Except.bind, hdesc1, hprep1]
      rw [show AgreementEntry.prepareOptions calls 1 = .error .collectivePrecondition from ha1]
    exact ⟨by rw [hrun0, hrg0], by rw [halg0, hag0], by rw [hrun1, hrg1], by rw [halg1, hag1]⟩
  · -- (3) Default path (`agreedDescriptor = false`) instantiating `gates_final` and `entry_final`
    intro calls r
    have he := entry_final listMpiSem2 2#u64 rfl false false calls (fun _ => true) r
      (fun s => by fin_cases s <;> rfl)
      (by intro h; cases h) (by intro h; cases h) (by intro h; cases h) later 0
    simp only [Bool.false_eq_true, ↓reduceIte] at he
    let pathS : Slice Std.U8 := mkSlice [47#u8, 97#u8] (by have := usize_max_ge; simp; omega)
    let shapeS : Slice Std.Usize := mkSlice [4#usize, 3#usize] (by have := usize_max_ge; simp; omega)
    let extraS : Slice Std.Usize := mkSlice [] (Nat.zero_le _)
    let gridS : Slice Std.Usize := mkSlice [2#usize] (by have := usize_max_ge; simp; omega)
    let decompS : Slice Std.Usize := mkSlice [1#usize] (by have := usize_max_ge; simp; omega)
    let permS : Slice Std.Usize := mkSlice [0#usize, 1#usize] (by have := usize_max_ge; simp; omega)
    let buf : Slice Std.U8 :=
      mkSlice (List.replicate (64 * 1024) 0#u8) (by rw [List.length_replicate]; have := usize_max_ge; omega)
    have hbufLen : buf.length = 64 * 1024 := (mkSlice_length _ _).trans (List.length_replicate)
    obtain ⟨op, built, localLen, fixed, hst, hrest⟩ :=
      he (fun _ => some pathS) (fun _ => shapeS) (fun _ => extraS) (fun _ => gridS)
        (fun _ => decompS) (fun _ => permS) (fun _ => 10#u64) (fun _ => 8#usize)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun s => by fin_cases s <;> rfl)
        (fun _ _ _ _ => buf) (fun _ _ _ _ => hbufLen)
    have hop0 : op 0 = 1#u64 := by
      obtain ⟨v, hv, hvv⟩ := mpi_call_operation_final (calls 0)
      have heq := ok_inj ((hst 0).1.symm.trans hv)
      exact heq.trans (UScalar.eq_of_val_eq (by simpa [calls, witnessCall, AgreementEntry.Call.operation] using hvv))
    have hop1 : op 1 = 2#u64 := by
      obtain ⟨v, hv, hvv⟩ := mpi_call_operation_final (calls 1)
      have heq := ok_inj ((hst 1).1.symm.trans hv)
      exact heq.trans (UScalar.eq_of_val_eq (by simpa [calls, witnessCall, AgreementEntry.Call.operation] using hvv))
    have hbuilt_ok : ∀ s, (built s).isOk = true ∧ (localLen s).val = 122 := fun s => by
      obtain ⟨hasNul, hnul, hresN⟩ := (hst s).2.1 pathS rfl
      have hnf : hasNul = false := by
        rw [primary_path_has_nul_spec] at hnul
        exact ok_inj hnul.symm
      subst hnf
      simp only [Bool.false_eq_true, ↓reduceDIte] at hresN
      obtain ⟨wr, out', hwr, hmatch⟩ := hresN
      have hprim := write_primary_descriptor_fields_final (calls s).descriptor (op s)
        shapeS extraS gridS decompS permS 10#u64 8#usize
        (by fin_cases s <;> simp [calls, witnessCall, AgreementEntry.Call.descriptor,
          AgreementEntry.Call.operation, hop0, hop1])
        (by fin_cases s <;> rfl) (by fin_cases s <;> rfl) (by fin_cases s <;> rfl)
        (by fin_cases s <;> rfl) (by fin_cases s <;> rfl) (by fin_cases s <;> rfl)
        (by fin_cases s <;> rfl)
      have hps : (calls s).descriptor.path = some [47, 97] := by fin_cases s <;> rfl
      rw [hps] at hprim
      obtain ⟨_, hwf⟩ := hprim pathS (by rfl)
      obtain ⟨wr', out'', hwr', _, hfit⟩ := hwf (by decide) buf hbufLen
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_inj (hwr.symm.trans hwr'))
      have hlen122 : ((calls s).descriptor.fields [47, 97]).flatten.length = 122 := by
        fin_cases s <;> simp [calls, witnessCall, witnessPrimary, AgreementEntry.Call.descriptor,
          AgreementEntry.Call.operation, Agreement.Primary.fields, Agreement.le64_length]
      rw [hlen122] at hfit
      have hle : 122 ≤ 64 * 1024 := by decide
      simp only [hle, ↓reduceIte] at hfit
      obtain ⟨l, rfl, hlv, _⟩ := hfit
      obtain ⟨rfl, _, hblt⟩ := hmatch
      exact ⟨by rw [hblt]; rfl, hlv⟩
    have hfix0 : wireU64 (fixed 0).to_slice = [0x494f0000, 1, 4, 122, 1] := by
      have hf := (hst 0).2.2
      rw [hop0, (hbuilt_ok 0).1,
        show localLen 0 = 122#usize from UScalar.eq_of_val_eq (hbuilt_ok 0).2] at hf
      obtain ⟨a, ha, hw⟩ := primary_fixed_header_spec 1#u64 122#usize true
      rw [ok_inj (hf.symm.trans ha)]; exact hw
    have hfix1 : wireU64 (fixed 1).to_slice = [0x494f0000, 2, 4, 122, 1] := by
      have hf := (hst 1).2.2
      rw [hop1, (hbuilt_ok 1).1,
        show localLen 1 = 122#usize from UScalar.eq_of_val_eq (hbuilt_ok 1).2] at hf
      obtain ⟨a, ha, hw⟩ := primary_fixed_header_spec 2#u64 122#usize true
      rw [ok_inj (hf.symm.trans ha)]; exact hw
    let minF : Slice Std.U64 := (Array.make 5#usize [0x494f0000#u64, 1#u64, 4#u64, 122#u64, 1#u64]).to_slice
    let maxF : Slice Std.U64 := (Array.make 5#usize [0x494f0000#u64, 2#u64, 4#u64, 122#u64, 1#u64]).to_slice
    have hfn : ∀ s : Fin 2, wireU64 (fixed s).to_slice =
        ![[0x494f0000, 1, 4, 122, 1], [0x494f0000, 2, 4, 122, 1]] s := fun s => by
      fin_cases s <;> simp [hfix0, hfix1]
    have hminF : wireU64 minF = listMpiSem2.allreduceMin (fun s => wireU64 (fixed s).to_slice) r := by
      rw [listMpiSem2.allreduceMin_lanes 5 _ (fun s => by fin_cases s <;> simp [hfix0, hfix1]) r]
      simp_rw [hfn]; simp [minF, wireU64, Array.to_slice, Array.make]; decide
    have hmaxF : wireU64 maxF = listMpiSem2.allreduceMax (fun s => wireU64 (fixed s).to_slice) r := by
      rw [listMpiSem2.allreduceMax_lanes 5 _ (fun s => by fin_cases s <;> simp [hfix0, hfix1]) r]
      simp_rw [hfn]; simp [maxF, wireU64, Array.to_slice, Array.make]; decide
    obtain ⟨fixedEq, hfeq, hbr1⟩ := hrest minF maxF hminF hmaxF
    have hfeqF : fixedEq = false := by
      have hv := valuesEqual_final (K := 5) listMpiSem2 (fun s => (fixed s).to_slice)
        (fun s => by simp [Array.to_slice, Slice.length]) r minF maxF hminF hmaxF
      have h1 := ok_inj (hfeq.symm.trans hv)
      rw [h1]
      apply decide_eq_false
      intro heq
      have h01 := congrFun ((Agreement.valuesEqual_iff _).mp heq 0 1) 1
      have hget : ∀ f : Slice Std.U64, (wireU64 f).getD 1 0 = ((f.val[1]!).val : ℤ) := fun f => by
        unfold wireU64
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
        cases f.val[1]? <;> rfl
      have g0 := (hget (fixed 0).to_slice).symm.trans (congrArg (fun l => l.getD 1 0) hfix0)
      have g1 := (hget (fixed 1).to_slice).symm.trans (congrArg (fun l => l.getD 1 0) hfix1)
      have hc0 : ((((fixed 0).to_slice).val[1]!).val : ℤ) = 1 := g0
      have hc1 : ((((fixed 1).to_slice).val[1]!).val : ℤ) = 2 := g1
      have h01' : (((fixed 0).to_slice).val[1]!).val = (((fixed 1).to_slice).val[1]!).val := h01
      omega
    subst hfeqF
    simp only [Bool.not_false, ↓reduceIte] at hbr1
    cases hbr : built r with
    | error e => have := (hbuilt_ok r).1; rw [hbr] at this; cases this
    | ok _ =>
      rw [hbr] at hbr1
      have hrg : runtimeGates false false calls (fun _ => true) r =
          .error (.pre .collectiveDescriptorMismatch) := by
        have hrun := runtimeEntry_run false false calls (fun _ => true) (liftLater later) r 0
        rw [hbr1.1] at hrun
        cases h : runtimeGates false false calls (fun _ => true) r with
        | error e =>
          rw [h] at hrun
          exact congrArg Except.error (Except.error.inj (Prod.mk.inj hrun).1).symm
        | ok _ =>
          rw [h] at hrun
          have hlat : (liftLater later r).run 0 = (.ok (), 1) := rfl
          rw [hlat] at hrun
          cases (Prod.mk.inj hrun).1
      exact ⟨hrg, hbr1.1, hbr1.2⟩

end PencilSpec.Impl.Io.AgreementEntryRefinement
