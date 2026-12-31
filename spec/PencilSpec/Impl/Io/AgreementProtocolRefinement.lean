import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.Hdf5ControlsRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.AgreementLocalRefinement

/-!
# Collective I/O agreement protocols composed under `MpiSemantics` (#445, PR 11d)

Finals for the eight collective agreement protocols of `PencilSpec.Algorithm.Io.Agreement`:
- `valuesEqual_final` (`options.rs::agree_values`)
- `phase_final` (`mpi_io.rs::agree_phase`)
- `gatherAgreed_final` (`mpi_io.rs::gather_agreed`)
- `descriptorAgreement_final` (`mpi_io.rs::descriptor_agreement`)
- `agreeControls_final` (`options.rs::agree_controls`)
- `contentEqual_final` (`mpi_io.rs::agree_byte_content`)
- `agreeBytes_final` (`mpi_io.rs::agree_bytes`)
- `agreePath_final` (`catalog.rs::agree_path`)

Every final stages its kernel checks and MPI collectives strictly in Rust execution order: late
buffers, slices, allocations and collective outputs are bound only inside the branch that reaches
them.
-/

namespace PencilSpec.Impl.Io.AgreementProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Array.Preflight (indicator collectiveValid collectiveValid_iff)
open PencilSpec.Algorithm.Io
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.Hdf5ControlsRefinement
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Impl.Io.AgreementLocalRefinement

variable {k : ℕ} [NeZero k]

/-! ## Wire encodings and reduction helpers -/

/-- The integers an `MPI_UINT64_T` buffer carries. -/
def wireU64 (s : Slice Std.U64) : List ℤ := s.val.map fun x => (x.val : ℤ)

/-- The integers an `MPI_UINT8_T` buffer carries. -/
def wireU8 (s : Slice Std.U8) : List ℤ := s.val.map fun x => (x.val : ℤ)

private lemma wireU64_length (s : Slice Std.U64) : (wireU64 s).length = s.length := by
  simp [wireU64, Slice.length]

private lemma wireU64_getD (s : Slice Std.U64) (i : ℕ) :
    (wireU64 s).getD i 0 = ((s.val[i]!).val : ℤ) := by
  unfold wireU64
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
  cases s.val[i]? <;> rfl

private lemma wireU8_length (s : Slice Std.U8) : (wireU8 s).length = s.length := by
  simp [wireU8, Slice.length]

private lemma wireU8_getD (s : Slice Std.U8) (i : ℕ) :
    (wireU8 s).getD i 0 = ((s.val[i]!).val : ℤ) := by
  unfold wireU8
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
  cases s.val[i]? <;> rfl

private lemma wireU8_eq_map_toBytes (s : Slice Std.U8) :
    wireU8 s = (toBytes s).map fun b => (b.toNat : ℤ) := by
  unfold wireU8 toBytes
  rw [List.map_map]
  congr 1; funext x
  simp

private lemma u64_val_int_inj : Function.Injective fun x : Std.U64 => (x.val : ℤ) := by
  intro a b h
  exact UScalar.eq_of_val_eq (Int.ofNat.inj h)

private lemma u8_val_int_inj : Function.Injective fun x : Std.U8 => (x.val : ℤ) := by
  intro a b h
  exact UScalar.eq_of_val_eq (Int.ofNat.inj h)

private lemma wireU64_eq_iff (a b : Slice Std.U64) : wireU64 a = wireU64 b ↔ a.val = b.val :=
  List.map_injective_iff.mpr u64_val_int_inj |>.eq_iff

private lemma wireU8_eq_iff (a b : Slice Std.U8) : wireU8 a = wireU8 b ↔ a.val = b.val :=
  List.map_injective_iff.mpr u8_val_int_inj |>.eq_iff

private lemma sup'_cast (f : Fin k → ℕ) :
    univ.sup' univ_nonempty (fun s => (f s : ℤ)) = ((univ.sup' univ_nonempty f : ℕ) : ℤ) :=
  (apply_sup'_eq_sup'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_max a b)).symm

private lemma inf'_cast (f : Fin k → ℕ) :
    univ.inf' univ_nonempty (fun s => (f s : ℤ)) = ((univ.inf' univ_nonempty f : ℕ) : ℤ) :=
  (apply_inf'_eq_inf'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_min a b)).symm

private lemma allgather_toBytes (sem : MpiSemantics k) {n : ℕ}
    (bytes : Fin k → Slice Std.U8) (hsame : ∀ s, (bytes s).length = n)
    (r : Fin k) (gathered : Slice Std.U8)
    (hg : wireU8 gathered = sem.allgather (fun s => wireU8 (bytes s)) r) :
    toBytes gathered = (List.ofFn fun s => toBytes (bytes s)).flatten := by
  rw [sem.allgather_concat n _ (fun s => by rw [wireU8_length, hsame s]) r] at hg
  rw [wireU8_eq_map_toBytes] at hg
  have hfn : (fun s => wireU8 (bytes s)) = fun s => (toBytes (bytes s)).map fun b => (b.toNat : ℤ) := by
    funext s; exact wireU8_eq_map_toBytes (bytes s)
  rw [hfn,
    show (fun s => List.map (fun b : UInt8 => (b.toNat : ℤ)) (toBytes (bytes s))) =
      List.map (fun b : UInt8 => (b.toNat : ℤ)) ∘ (fun s => toBytes (bytes s)) from rfl,
    ← List.map_ofFn, ← List.map_flatten] at hg
  exact (List.map_injective_iff.mpr fun a b h => UInt8.toNat_inj.mp (Int.ofNat.inj h)) hg

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

/-! ## Local kernel specifications -/

private theorem u64_ne_spec (x y : Std.U64) :
    core.cmp.PartialEqU64.ne x y ⦃ b => b ↔ ¬ x = y ⦄ := by
  simp [liftFun2, core.cmp.impls.PartialEqU64.ne]

theorem values_equal_u64_spec (minimum maximum : Slice Std.U64) :
    values_equal_u64 minimum maximum = ok (decide (minimum.val = maximum.val)) :=
  slice_eq_ok core.cmp.PartialEqU64 u64_ne_spec minimum maximum

theorem bytes_equal_u8_spec (minimum maximum : Slice Std.U8) :
    bytes_equal_u8 minimum maximum = ok (decide (minimum.val = maximum.val)) :=
  slice_eq_ok core.cmp.PartialEqU8 u8_ne_spec minimum maximum

theorem phase_word_spec (b : Bool) :
    ∃ w : Std.I32, phase_word b = ok w ∧ w.val = (indicator b : ℤ) := by
  refine ⟨IScalar.cast_fromBool .I32 b, rfl, ?_⟩
  cases b <;> rfl

theorem phase_passed_spec (m : Std.I32) :
    phase_passed m = ok (decide (m.val = 1)) := by
  unfold phase_passed
  congr 1
  rw [decide_eq_decide]
  exact ⟨fun h => by rw [h]; rfl, fun h => IScalar.eq_of_val_eq (by simpa using h)⟩

theorem agreement_chunk_count_spec (len : Std.Usize) :
    ∃ count : Std.Usize, agreement_chunk_count len = ok count ∧
      count.val = (len.val + 511) / 512 := by
  have hu := usize_max_ge
  have hlen_le : len.val ≤ Usize.max := by scalar_tac
  have h0v : (0#usize).val = 0 := rfl
  have h1v : (1#usize).val = 1 := rfl
  have h512v : (512#usize).val = 512 := rfl
  apply wp_spec_to_exists
  unfold agreement_chunk_count AGREEMENT_CHUNK_BYTES
  by_cases h0 : len = 0#usize
  · subst h0
    simp only [↓reduceIte, WP.spec_ok]
    rfl
  · have hpos : 0 < len.val := by
      by_contra h
      exact h0 (UScalar.eq_of_val_eq (by omega))
    rw [ite_eq_right h0]
    refine WP.spec_bind (Usize.sub_spec (x := len) (y := 1#usize) (by rw [h1v]; omega)) ?_
    rintro i hi
    rw [h1v] at hi
    refine WP.spec_bind (Usize.div_spec (x := i) (y := 512#usize) (by rw [h512v]; omega)) ?_
    rintro i1 hi1
    rw [h512v] at hi1
    refine WP.spec_mono (Usize.add_spec (x := i1) (y := 1#usize) (by rw [h1v]; omega)) ?_
    intro c hc
    rw [h1v] at hc
    omega

theorem agreement_chunk_bounds_spec (len c : Std.Usize)
    (hc : c.val < (len.val + 511) / 512) :
    ∃ start stop : Std.Usize, agreement_chunk_bounds len c = ok (start, stop) ∧
      start.val = c.val * 512 ∧
      stop.val = start.val + min 512 (len.val - start.val) ∧
      stop.val ≤ len.val := by
  have hu := usize_max_ge
  have hlen_le : len.val ≤ Usize.max := by scalar_tac
  have h512v : (512#usize).val = 512 := rfl
  have hle : c.val * 512 < len.val := by omega
  suffices h : agreement_chunk_bounds len c ⦃ p =>
      p.1.val = c.val * 512 ∧ p.2.val = p.1.val + min 512 (len.val - p.1.val) ∧
      p.2.val ≤ len.val ⦄ by
    obtain ⟨⟨start, stop⟩, hok, h1, h2, h3⟩ := wp_spec_to_exists h
    exact ⟨start, stop, hok, h1, h2, h3⟩
  unfold agreement_chunk_bounds AGREEMENT_CHUNK_BYTES
  refine WP.spec_bind (Usize.mul_spec (x := c) (y := 512#usize) (by rw [h512v]; omega)) ?_
  rintro start hstart
  rw [h512v] at hstart
  refine WP.spec_bind (Usize.sub_spec (x := len) (y := start) (by omega)) ?_
  rintro rem hrem
  by_cases hlt : rem.val < 512
  · rw [ite_eq_left (by rw [UScalar.lt_equiv, h512v]; exact hlt), bind_ok]
    refine WP.spec_bind (Usize.add_spec (x := start) (y := rem) (by omega)) ?_
    rintro stop hstop
    simp only [WP.spec_ok]
    exact ⟨hstart, by omega, by omega⟩
  · rw [ite_eq_right (by rw [UScalar.lt_equiv, h512v]; exact hlt), bind_ok]
    refine WP.spec_bind (Usize.add_spec (x := start) (y := 512#usize) (by rw [h512v]; omega)) ?_
    rintro stop hstop
    rw [h512v] at hstop
    simp only [WP.spec_ok]
    exact ⟨hstart, by omega, by omega⟩

theorem primary_fixed_header_spec (operation : Std.U64) (local_len : Std.Usize)
    (local_valid : Bool) :
    ∃ arr : Array Std.U64 5#usize, primary_fixed_header operation local_len local_valid = ok arr ∧
      wireU64 arr.to_slice =
        [0x494f0000, (operation.val : ℤ), 4, (local_len.val : ℤ), if local_valid then 1 else 0] := by
  have hc := cast_u64_val local_len
  unfold primary_fixed_header IO_NAMESPACE FORMAT_VERSION
  simp only [lift, bind_ok]
  cases local_valid <;>
    exact ⟨_, rfl, by simp [wireU64, Array.to_slice, Array.make, hc]⟩

theorem catalog_fixed_header_spec (operation : Std.U64) :
    ∃ arr : Array Std.U64 5#usize, catalog_fixed_header operation = ok arr ∧
      wireU64 arr.to_slice = [0x494f00000003, (operation.val : ℤ), 4, 0, 0] := by
  unfold catalog_fixed_header CATALOG_NAMESPACE FORMAT_VERSION
  exact ⟨_, rfl, by simp [wireU64, Array.to_slice, Array.make]⟩

private theorem max_catalog_path_bytes_eq :
    ∃ m : Std.Usize, MAX_CATALOG_PATH_BYTES = ok m ∧ m.val = 64 * 1024 := by
  unfold MAX_CATALOG_PATH_BYTES
  apply wp_spec_to_exists
  have := usize_max_ge
  apply WP.spec_mono (Usize.mul_spec (x := 64#usize) (y := 1024#usize) (by simp; omega))
  intro z hz; simpa using hz

private theorem protocol_contains_nul_spec (bytes : Slice Std.U8) :
    MpiProtocolKernel.contains_nul_u8 bytes = ok ((toBytes bytes).contains 0) := by
  have h : MpiProtocolKernel.contains_nul_u8 bytes = Hdf5ControlKernel.contains_nul_u8 bytes := by
    unfold MpiProtocolKernel.contains_nul_u8 MpiProtocolKernel.contains_nul_u8_loop
      MpiProtocolKernel.contains_nul_u8_loop.body Hdf5ControlKernel.contains_nul_u8
      Hdf5ControlKernel.contains_nul_u8_loop Hdf5ControlKernel.contains_nul_u8_loop.body; rfl
  rw [h, pathk_contains_nul_spec]

theorem valid_catalog_path_spec (path : Slice Std.U8) :
    valid_catalog_path path =
      ok (!(toBytes path).isEmpty && decide ((toBytes path).length ≤ 64 * 1024) &&
        !(toBytes path).contains 0) := by
  obtain ⟨m, hm, hmv⟩ := max_catalog_path_bytes_eq
  have hlen : (toBytes path).length = path.len.val := by rw [toBytes_length, Slice.len_val]
  unfold valid_catalog_path
  simp only [core.slice.Slice.is_empty, bind_ok]
  by_cases he : path.val = []
  · rw [ite_eq_left (by simp [he])]
    simp [toBytes, he]
  · rw [ite_eq_right (by simp [he]), hm, bind_ok]
    have hne : (toBytes path).isEmpty = false := by
      cases h : path.val with
      | nil => exact absurd h he
      | cons _ _ => simp [toBytes, h]
    rw [hne, Bool.not_false, Bool.true_and, hlen]
    by_cases hle : path.len.val ≤ 64 * 1024
    · rw [ite_eq_left (by rw [UScalar.le_equiv, hmv]; exact hle), protocol_contains_nul_spec,
        bind_ok, decide_eq_true hle, Bool.true_and]
      cases (toBytes path).contains 0 <;> rfl
    · rw [ite_eq_right (by rw [UScalar.le_equiv, hmv]; exact hle), decide_eq_false hle,
        Bool.false_and]

/-! ## 1. `valuesEqual` (`options.rs::agree_values`) -/

/-- **`Agreement.valuesEqual`** (`options.rs::agree_values`): every rank reduces its `K`-word
`u64` array under `MPI_Allreduce(MIN)` and `MPI_Allreduce(MAX)`; `values_equal_u64` compares the
reduced buffers and decides `Agreement.valuesEqual`. -/
theorem valuesEqual_final (sem : MpiSemantics k) {K : ℕ}
    (values : Fin k → Slice Std.U64) (hlen : ∀ s, (values s).length = K) (r : Fin k) :
    ∀ minBuf maxBuf : Slice Std.U64,
      wireU64 minBuf = sem.allreduceMin (fun s => wireU64 (values s)) r →
      wireU64 maxBuf = sem.allreduceMax (fun s => wireU64 (values s)) r →
      values_equal_u64 minBuf maxBuf =
        ok (decide (Agreement.valuesEqual fun s (i : Fin K) => ((values s).val[i.val]!).val)) := by
  intro minBuf maxBuf hmin hmax
  rw [sem.allreduceMin_lanes K _ (fun s => by rw [wireU64_length, hlen s]) r] at hmin
  rw [sem.allreduceMax_lanes K _ (fun s => by rw [wireU64_length, hlen s]) r] at hmax
  rw [values_equal_u64_spec]
  congr 1
  rw [decide_eq_decide, ← wireU64_eq_iff, hmin, hmax]
  constructor
  · intro heq i
    have hi := congrArg (fun l => l.getD i.val 0) heq
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
      List.getElem?_ofFn, List.getElem?_ofFn, dite_eq_left i.isLt, dite_eq_left i.isLt,
      Option.getD_some, Option.getD_some] at hi
    simp only [wireU64_getD] at hi
    rw [inf'_cast, sup'_cast] at hi
    exact Int.ofNat.inj hi
  · intro h
    congr 1; funext i
    simp only [wireU64_getD]
    rw [inf'_cast, sup'_cast]
    exact congrArg (Nat.cast (R := ℤ)) (h i)

/-! ## 2. `phase` (`mpi_io.rs::agree_phase`) -/

/-- **`Agreement.phase`** (`mpi_io.rs::agree_phase`): every rank sends `phase_word (flags s)` to
`MPI_Allreduce(MIN, i32, 1)`, and `phase_passed` on the reduced word equals `Agreement.phase`. -/
theorem phase_final (sem : MpiSemantics k) (flags : Fin k → Bool) (r : Fin k) :
    ∃ word : Fin k → Std.I32, (∀ s, phase_word (flags s) = ok (word s)) ∧
      ∀ reduced : Std.I32, [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        phase_passed reduced = ok (Agreement.phase flags) := by
  choose word hword hval using fun s => phase_word_spec (flags s)
  refine ⟨word, hword, fun reduced hred => ?_⟩
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r] at hred
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hred
  have hmin : reduced.val = ((univ.inf' univ_nonempty fun s => indicator (flags s) : ℕ) : ℤ) := by
    rw [hred, ← inf'_cast]; simp [hval]
  rw [phase_passed_spec]
  congr 1
  have hle1 : univ.inf' univ_nonempty (fun s => indicator (flags s)) ≤ 1 := by
    refine le_trans (Finset.inf'_le (f := fun s => indicator (flags s)) (mem_univ (0 : Fin k))) ?_
    cases flags 0 <;> decide
  have hiff : reduced.val = 1 ↔ Agreement.phase flags = true := by
    rw [hmin, Agreement.phase, collectiveValid, decide_eq_true_eq]
    omega
  cases hp : Agreement.phase flags <;> simp [hp] at hiff ⊢ <;> omega

/-! ## 3. `gatherAgreed` (`mpi_io.rs::gather_agreed`) -/

/-- **`Agreement.gatherAgreed`** (`mpi_io.rs::gather_agreed`): staged in execution order:
1. `allgather_total` checks the 64 MiB gathered bound before any reservation or collective;
2. `reserve_agreed` agrees `allocates` via `phase_word`, `MPI_Allreduce(MIN)` and `phase_passed`;
3. only when that gate passes, `MPI_Allgather` fills `gathered` and `gathered_chunks_equal`
   decides agreement against rank `r`'s own bytes. -/
theorem gatherAgreed_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (bytes : Fin k → Slice Std.U8) (allocates : Fin k → Bool) (r : Fin k)
    (hpos : 0 < (bytes r).length) (hsame : ∀ s, (bytes s).length = (bytes r).length) :
    ∃ lim, allgather_total (bytes r).len ranks = ok lim ∧
      match lim with
      | .Err _ =>
          Agreement.gatherAgreed (fun s => toBytes (bytes s)) allocates r = .error .sizeLimit
      | .Ok total =>
          total.val = (bytes r).length * k ∧
          ∃ word : Fin k → Std.I32, (∀ s, phase_word (allocates s) = ok (word s)) ∧
            ∀ reduced : Std.I32, [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
              ∃ passed, phase_passed reduced = ok passed ∧
                if passed then
                  ∀ gathered : Slice Std.U8,
                    wireU8 gathered = sem.allgather (fun s => wireU8 (bytes s)) r →
                    ∃ eq, gathered_chunks_equal gathered (bytes r) = ok eq ∧
                      Agreement.gatherAgreed (fun s => toBytes (bytes s)) allocates r =
                        if eq then .ok () else .error .collectiveDescriptorMismatch
                else
                  Agreement.gatherAgreed (fun s => toBytes (bytes s)) allocates r =
                    if allocates r then .error .collectivePrecondition
                    else .error .allocationFailed := by
  obtain ⟨lim, hlim, hval⟩ := allgather_total_withinLimit_final (bytes r).len ranks
  rw [hranks, Slice.len_val] at hval
  refine ⟨lim, hlim, ?_⟩
  have hlenr : (toBytes (bytes r)).length = (bytes r).length := toBytes_length (bytes r)
  cases lim with
  | Err e =>
    have hw : Agreement.withinLimit k (bytes r).length = false := by
      cases h : Agreement.withinLimit k (bytes r).length
      · rfl
      · rw [h] at hval; simp [resultVal] at hval
    unfold Agreement.gatherAgreed
    rw [hlenr, hw]; rfl
  | Ok total =>
    have hw : Agreement.withinLimit k (bytes r).length = true := by
      cases h : Agreement.withinLimit k (bytes r).length
      · rw [h] at hval; simp only [Bool.false_eq_true, ↓reduceIte, resultVal] at hval
        split_ifs at hval
      · rfl
    have htot : total.val = (bytes r).length * k := by
      rw [hw] at hval; simp only [↓reduceIte, resultVal, core.result.Result.Ok.injEq] at hval
      exact hval
    obtain ⟨word, hword, hphase⟩ := phase_final sem allocates r
    refine ⟨htot, word, hword, fun reduced hred => ?_⟩
    refine ⟨Agreement.phase allocates, hphase reduced hred, ?_⟩
    cases hp : Agreement.phase allocates with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      unfold Agreement.gatherAgreed
      rw [hlenr, hw, hp]; rfl
    | true =>
      simp only [↓reduceIte]
      intro gathered hgat
      have htb := allgather_toBytes sem bytes hsame r gathered hgat
      refine ⟨_, gathered_chunks_equal_final gathered (bytes r) hpos, ?_⟩
      unfold Agreement.gatherAgreed
      rw [hlenr, hw, hp, ← htb]
      simp

/-! ## 4. `descriptorAgreement` (`mpi_io.rs::descriptor_agreement`) -/

/-- **`Agreement.descriptorAgreement`** (`mpi_io.rs::descriptor_agreement`): staged in execution
order across the per-rank `build_descriptor`, `primary_fixed_header` + `agree_values`, and
(only when fixed headers match and rank `r` built a valid descriptor) `gather_agreed`. -/
theorem descriptorAgreement_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    (calls : Fin k → Agreement.Primary)
    (op : Fin k → Std.U64) (shape extra grid decomp perm : Fin k → Slice Std.Usize)
    (typeCode : Fin k → Std.U64) (width : Fin k → Std.Usize)
    (path : Fin k → Option (Slice Std.U8))
    (hop : ∀ s, (calls s).operation = (op s).val)
    (hshape : ∀ s, (calls s).shape = vals (shape s))
    (hextra : ∀ s, (calls s).extra = vals (extra s))
    (hgrid : ∀ s, (calls s).grid = vals (grid s))
    (hdecomp : ∀ s, (calls s).decomp = vals (decomp s))
    (hperm : ∀ s, (calls s).perm = vals (perm s))
    (htype : ∀ s, (calls s).typeCode = (typeCode s).val)
    (hwidth : ∀ s, (calls s).width = (width s).val)
    (hpath : ∀ s, (calls s).path = (path s).map toBytes)
    (out : ∀ (s : Fin k) (ps : Slice Std.U8),
      path s = some ps → (toBytes ps).contains 0 = false → Slice Std.U8)
    (hout : ∀ s ps hp hn, (out s ps hp hn).length = 64 * 1024)
    (r : Fin k) :
    ∃ (localRes : Fin k → Except PreAgreementError Agreement.Bytes)
      (localLen : Fin k → Std.Usize)
      (fixed : Fin k → Array Std.U64 5#usize),
      (∀ s,
        (match path s with
          | none => localRes s = .error .invalidPath ∧ localLen s = 0#usize
          | some _ => ∀ (ps : Slice Std.U8) (hp : path s = some ps),
              ∃ hasNul, ∃ hnul : primary_path_has_nul ps = ok hasNul,
                if hn : hasNul then
                  localRes s = .error .invalidPath ∧ localLen s = 0#usize
                else
                  ∃ wr out',
                    write_primary_descriptor (out s ps hp (by
                      rw [primary_path_has_nul_spec] at hnul
                      have heq := ok_inj hnul
                      rw [heq]; exact Bool.eq_false_iff.mpr hn))
                      ps (op s) (shape s) (extra s) (grid s) (decomp s) (perm s)
                      (typeCode s) (width s) = ok (wr, out') ∧
                    match wr with
                    | .Err .SizeLimit => localRes s = .error .sizeLimit ∧ localLen s = 0#usize
                    | .Ok len => localLen s = len ∧ len.val ≤ out'.length ∧
                        localRes s = .ok ((toBytes out').take len.val)) ∧
        primary_fixed_header (op s) (localLen s) (localRes s).isOk = ok (fixed s)) ∧
      ∀ minFixed maxFixed : Slice Std.U64,
        wireU64 minFixed = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxFixed = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ fixedEq, values_equal_u64 minFixed maxFixed = ok fixedEq ∧
          if !fixedEq then
            Agreement.descriptorAgreement calls r =
              match localRes r with
              | .ok _ => .error .collectiveDescriptorMismatch
              | .error e => .error e
          else
            match localRes r with
            | .error e => Agreement.descriptorAgreement calls r = .error e
            | .ok _ =>
                ∀ desc : Fin k → Slice Std.U8,
                  (∀ s, localRes s = .ok (toBytes (desc s))) →
                  ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                    match lim with
                    | .Err _ => Agreement.descriptorAgreement calls r = .error .sizeLimit
                    | .Ok total =>
                        total.val = (desc r).length * k ∧
                        ∃ word : Fin k → Std.I32,
                          (∀ s, phase_word (calls s).allocates = ok (word s)) ∧
                          ∀ reduced : Std.I32,
                            [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
                            ∃ passed, phase_passed reduced = ok passed ∧
                              if passed then
                                ∀ gathered : Slice Std.U8,
                                  wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                  ∃ eq, gathered_chunks_equal gathered (desc r) = ok eq ∧
                                    Agreement.descriptorAgreement calls r =
                                      if eq then .ok ()
                                      else .error .collectiveDescriptorMismatch
                              else
                                Agreement.descriptorAgreement calls r =
                                  if (calls r).allocates then .error .collectivePrecondition
                                  else .error .allocationFailed := by
  -- Stage 1: build each rank's local primary descriptor and fixed 5-word header.
  have hbuild_each : ∀ s : Fin k, ∃ (len : Std.Usize) (fixed : Array Std.U64 5#usize),
      (match path s with
        | none => (calls s).build = .error .invalidPath ∧ len = 0#usize
        | some _ => ∀ (ps : Slice Std.U8) (hp : path s = some ps),
            ∃ hasNul, ∃ hnul : primary_path_has_nul ps = ok hasNul,
              if hn : hasNul then
                (calls s).build = .error .invalidPath ∧ len = 0#usize
              else
                ∃ wr out',
                  write_primary_descriptor (out s ps hp (by
                    rw [primary_path_has_nul_spec] at hnul
                    have heq := ok_inj hnul
                    rw [heq]; exact Bool.eq_false_iff.mpr hn))
                    ps (op s) (shape s) (extra s) (grid s) (decomp s) (perm s)
                    (typeCode s) (width s) = ok (wr, out') ∧
                  match wr with
                  | .Err .SizeLimit => (calls s).build = .error .sizeLimit ∧ len = 0#usize
                  | .Ok l => len = l ∧ l.val ≤ out'.length ∧
                      (calls s).build = .ok ((toBytes out').take l.val)) ∧
      len.val = (match (calls s).build with | .ok b => b.length | .error _ => 0) ∧
      primary_fixed_header (op s) len (calls s).build.isOk = ok fixed ∧
      wireU64 fixed.to_slice =
        [0x494f0000, ((calls s).operation : ℤ), 4,
          ((match (calls s).build with | .ok b => b.length | .error _ => 0 : ℕ) : ℤ),
          if (calls s).build.isOk then 1 else 0] := by
    intro s
    have hb := build_descriptor_build_final (calls s) (op s) (shape s) (extra s) (grid s)
      (decomp s) (perm s) (typeCode s) (width s) (hop s) (hshape s) (hextra s) (hgrid s)
      (hdecomp s) (hperm s) (htype s) (hwidth s)
    rcases Option.eq_none_or_eq_some (path s) with hps | ⟨ps0, hps⟩
    · have hcp : (calls s).path = none := by rw [hpath s, hps]; rfl
      rw [hcp] at hb
      obtain ⟨fixed, hfix, hwire⟩ := primary_fixed_header_spec (op s) 0#usize (calls s).build.isOk
      refine ⟨0#usize, fixed, ?_, by rw [hb]; rfl, hfix, ?_⟩
      · rw (occs := [1]) [hps]; exact ⟨hb, rfl⟩
      · rw [hwire, hop s, hb]; rfl
    · have hcp : (calls s).path = some (toBytes ps0) := by rw [hpath s, hps]; rfl
      rw [hcp] at hb
      obtain ⟨hnul_eq, hnul_true, hnul_false⟩ := hb ps0 rfl
      cases hn : (toBytes ps0).contains 0 with
      | true =>
        have hbuild : (calls s).build = .error .invalidPath := hnul_true hn
        obtain ⟨fixed, hfix, hwire⟩ := primary_fixed_header_spec (op s) 0#usize (calls s).build.isOk
        refine ⟨0#usize, fixed, ?_, by rw [hbuild]; rfl, hfix, ?_⟩
        · rw (occs := [1]) [hps]; intro ps hp
          have hEq : ps = ps0 := Option.some.inj (hp.symm.trans hps)
          subst hEq
          exact ⟨true, by rw [hnul_eq, hn], by simp [hbuild]⟩
        · rw [hwire, hop s, hbuild]; rfl
      | false =>
        obtain ⟨wr, out', hwr, -, hbound, hbuild⟩ :=
          hnul_false hn (out s ps0 hps hn) (hout s ps0 hps hn)
        cases wr with
        | Err e =>
          cases e
          dsimp only at hbuild
          obtain ⟨fixed, hfix, hwire⟩ := primary_fixed_header_spec (op s) 0#usize (calls s).build.isOk
          refine ⟨0#usize, fixed, ?_, by rw [hbuild]; rfl, hfix, ?_⟩
          · rw (occs := [1]) [hps]; intro ps hp
            have hEq : ps = ps0 := Option.some.inj (hp.symm.trans hps)
            subst hEq
            refine ⟨false, by rw [hnul_eq, hn], ?_⟩
            rw [dite_eq_right (by decide)]
            exact ⟨.Err .SizeLimit, out', hwr, hbuild, rfl⟩
          · rw [hwire, hop s, hbuild]; rfl
        | Ok l =>
          dsimp only at hbuild
          have hlb : l.val ≤ out'.length := hbound l rfl
          have hlen_eq : ((toBytes out').take l.val).length = l.val := by
            rw [List.length_take, toBytes_length]; omega
          obtain ⟨fixed, hfix, hwire⟩ := primary_fixed_header_spec (op s) l (calls s).build.isOk
          refine ⟨l, fixed, ?_, by rw [hbuild]; exact hlen_eq.symm, hfix, ?_⟩
          · rw (occs := [1]) [hps]; intro ps hp
            have hEq : ps = ps0 := Option.some.inj (hp.symm.trans hps)
            subst hEq
            refine ⟨false, by rw [hnul_eq, hn], ?_⟩
            rw [dite_eq_right (by decide)]
            exact ⟨.Ok l, out', hwr, rfl, hlb, hbuild⟩
          · rw [hwire, hop s, hbuild]; dsimp only; rw [hlen_eq]
  choose localLen fixed hstage1 hlen_val hfix_ok hfix_wire using hbuild_each
  refine ⟨fun s => (calls s).build, localLen, fixed, fun s => ⟨hstage1 s, hfix_ok s⟩, ?_⟩
  -- Stage 2: 5-word fixed header agreement.
  intro minFixed maxFixed hmin hmax
  have hfixed_len : ∀ s, (fixed s).to_slice.length = 5 := fun s => by
    simp [Array.to_slice, Slice.length]
  have hveq := valuesEqual_final sem (fun s => (fixed s).to_slice) hfixed_len r minFixed maxFixed
    hmin hmax
  let modelFixed : Fin k → Fin 5 → ℕ := fun s =>
    ![0x494f0000, (calls s).operation, 4,
      (match (calls s).build with | .ok bytes => bytes.length | .error _ => 0),
      if (calls s).build.isOk then 1 else 0]
  have hfn_eq : (fun s (i : Fin 5) => (((fixed s).to_slice).val[i.val]!).val) = modelFixed := by
    funext s i
    have hi := congrArg (fun l => l.getD i.val 0) (hfix_wire s)
    rw [wireU64_getD] at hi
    fin_cases i
    · exact Int.ofNat.inj hi
    · exact Int.ofNat.inj hi
    · exact Int.ofNat.inj hi
    · exact Int.ofNat.inj hi
    · cases hok : (calls s).build.isOk <;>
        simp only [hok, modelFixed, List.getD_cons_succ, List.getD_cons_zero] at hi ⊢ <;>
        exact Int.ofNat.inj hi
  rw [hfn_eq] at hveq
  refine ⟨decide (Agreement.valuesEqual modelFixed), hveq, ?_⟩
  by_cases hve : Agreement.valuesEqual modelFixed
  · simp only [hve, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    cases hbr : (calls r).build with
    | error e =>
      unfold Agreement.descriptorAgreement
      dsimp only
      change (if ¬ Agreement.valuesEqual modelFixed then _ else _) = _
      rw [ite_eq_right (not_not.mpr hve), hbr]
    | ok bytes_r =>
      intro desc hdesc
      have hall_eq := (Agreement.valuesEqual_iff modelFixed).mp hve
      have hpos : 0 < (desc r).length := by
        have h1 : toBytes (desc r) = bytes_r := by
          have := hdesc r; rw [hbr] at this; cases this; rfl
        have h2 : bytes_r.length = (calls r).input.payload.length := by
          have hb := (calls r).build_eq
          rw [hbr] at hb
          cases hle : (calls r).input.localError with
          | some _ => rw [hle] at hb; cases hb
          | none => rw [hle] at hb; cases hb; rfl
        rw [← toBytes_length (desc r), h1, h2]
        exact (calls r).payload_pos
      have hsame : ∀ s, (desc s).length = (desc r).length := by
        intro s
        have h3 := congrFun (hall_eq s r) 3
        simp only [modelFixed, Matrix.cons_val, hdesc s, hdesc r] at h3
        rwa [toBytes_length, toBytes_length] at h3
      have hbytes_eq : (fun s => match (calls s).build with | .ok b => b | .error _ => []) =
          fun s => toBytes (desc s) := by
        funext s; rw [hdesc s]
      have hda : Agreement.descriptorAgreement calls r =
          Agreement.gatherAgreed (fun s => toBytes (desc s)) (fun s => (calls s).allocates) r := by
        unfold Agreement.descriptorAgreement
        dsimp only
        change (if ¬ Agreement.valuesEqual modelFixed then _ else _) = _
        rw [ite_eq_right (not_not.mpr hve), hbr]
        dsimp only
        congr 1
      rw [hda]
      exact gatherAgreed_final sem ranks hranks desc (fun s => (calls s).allocates) r hpos hsame
  · simp only [hve, decide_false, Bool.not_false, ↓reduceIte]
    unfold Agreement.descriptorAgreement
    dsimp only
    change (if ¬ Agreement.valuesEqual modelFixed then _ else _) = _
    rw [ite_eq_left hve]
    rfl

/-! ## 5. `agreeControls` (`options.rs::agree_controls`) -/

/-- **`Agreement.agreeControls`** (`options.rs::agree_controls`): staged in execution order across
`options_descriptor_size`, `try_vec_zeroed` (`allocation`), `write_options_descriptor`, the
`agree_phase` gate (`phase_word` + `MPI_Allreduce(MIN)` + `phase_passed`), the single-word
length `agree_values` (`values_equal_u64`), and `gather_agreed`. -/
theorem agreeControls_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {H : Type} (inst : OptionHints H) (h : Fin k → H)
    (calls : Fin k → Agreement.Controls)
    (mode : Fin k → Std.U64) (extra : Fin k → Slice Std.U64)
    (count max_key max_val : Fin k → Std.Usize)
    (hmode : ∀ s, (calls s).mode = (mode s).val)
    (hextra : ∀ s, (calls s).extra = (extra s).val.map (·.val))
    (hcount : ∀ s, (count s).val = (calls s).hints.length)
    (hkey : ∀ s, (calls s).maxKey = (max_key s).val)
    (hval : ∀ s, (calls s).maxVal = (max_val s).val)
    (hans : ∀ s, HintBytes inst (h s) (calls s).hints)
    (out : ∀ (s : Fin k) (sz : Std.Usize),
      (calls s).size = some sz.val → (calls s).builds = true → Slice Std.U8)
    (hout : ∀ s sz hs hb, (out s sz hs hb).length = sz.val)
    (r : Fin k) :
    ∃ (localRes : Fin k → Except PreAgreementError Agreement.Bytes)
      (wBuild : Fin k → Std.I32),
      (∀ s,
        (∃ sr, options_descriptor_size inst (extra s).len (h s) (count s) = ok sr ∧
          match sr with
          | .Err _ => localRes s = .error .sizeLimit
          | .Ok sz =>
              ∃ hs : (calls s).size = some sz.val,
                if hb : (calls s).builds then
                  ∃ valid out',
                    write_options_descriptor inst (out s sz hs hb)
                      (mode s) (extra s) (h s) (count s) (max_key s) (max_val s) = ok (valid, out') ∧
                    localRes s = if valid then .ok (toBytes out') else .error .invalidInput
                else
                  localRes s = .error .allocationFailed) ∧
        phase_word (localRes s).isOk = ok (wBuild s)) ∧
      ∀ redBuild : Std.I32,
        [redBuild.val] = sem.allreduceMin (fun s => [(wBuild s).val]) r →
        ∃ allBuilt, phase_passed redBuild = ok allBuilt ∧
          if !allBuilt then
            Agreement.agreeControls calls r =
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
                      Agreement.agreeControls calls r = .error .collectiveDescriptorMismatch
                    else
                      ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                        match lim with
                        | .Err _ => Agreement.agreeControls calls r = .error .sizeLimit
                        | .Ok total =>
                            total.val = (desc r).length * k ∧
                            ∃ word : Fin k → Std.I32,
                              (∀ s, phase_word (calls s).allocates = ok (word s)) ∧
                              ∀ reduced : Std.I32,
                                [reduced.val] = sem.allreduceMin (fun s => [(word s).val]) r →
                                ∃ passed, phase_passed reduced = ok passed ∧
                                  if passed then
                                    ∀ gathered : Slice Std.U8,
                                      wireU8 gathered =
                                        sem.allgather (fun s => wireU8 (desc s)) r →
                                      ∃ eq, gathered_chunks_equal gathered (desc r) = ok eq ∧
                                        Agreement.agreeControls calls r =
                                          if eq then .ok ()
                                          else .error .collectiveDescriptorMismatch
                                  else
                                    Agreement.agreeControls calls r =
                                      if (calls r).allocates then .error .collectivePrecondition
                                      else .error .allocationFailed := by
  -- Stage 1: per-rank options descriptor build.
  have hbuild_each : ∀ s : Fin k,
      ∃ sr, options_descriptor_size inst (extra s).len (h s) (count s) = ok sr ∧
        match sr with
        | .Err _ => (calls s).build = .error .sizeLimit
        | .Ok sz =>
            ∃ hs : (calls s).size = some sz.val,
              if hb : (calls s).builds then
                ∃ valid out',
                  write_options_descriptor inst (out s sz hs hb)
                    (mode s) (extra s) (h s) (count s) (max_key s) (max_val s) = ok (valid, out') ∧
                  (calls s).build = if valid then .ok (toBytes out') else .error .invalidInput
              else
                (calls s).build = .error .allocationFailed := by
    intro s
    obtain ⟨sr, hsr, hrest⟩ := agree_controls_build_final inst (h s) (calls s) (mode s) (extra s)
      (count s) (max_key s) (max_val s) (hmode s) (hextra s) (hcount s) (hkey s) (hval s) (hans s)
    obtain ⟨sr', hsr', hsz⟩ := options_descriptor_size_controls_final inst (h s) (calls s)
      (extra s).len (count s) (by rw [Slice.len_val, hextra s, List.length_map]) (hcount s) (hans s)
    rw [hsr] at hsr'
    have hsr_eq : sr = sr' := ok_inj hsr'
    subst hsr_eq
    refine ⟨sr, hsr, ?_⟩
    cases sr with
    | Err _ => exact hrest
    | Ok sz =>
      have hsz' : (calls s).size = some sz.val := by
        cases hcs : (calls s).size <;> rw [hcs] at hsz <;> simp [resultVal] at hsz
        exact congrArg some hsz.symm
      refine ⟨hsz', ?_⟩
      by_cases hb : (calls s).builds = true
      · rw [dite_eq_left hb]
        exact hrest.2 hb (out s sz hsz' hb) (hout s sz hsz' hb)
      · rw [dite_eq_right hb]
        exact hrest.1 (Bool.eq_false_iff.mpr hb)
  obtain ⟨wBuild, hwBuild, hphaseBuild⟩ := phase_final sem (fun s => (calls s).build.isOk) r
  refine ⟨fun s => (calls s).build, wBuild, fun s => ⟨hbuild_each s, hwBuild s⟩, ?_⟩
  -- Stage 2: agree_phase on build success.
  intro redBuild hredBuild
  refine ⟨Agreement.phase (fun s => (calls s).build.isOk), hphaseBuild redBuild hredBuild, ?_⟩
  cases hp : Agreement.phase (fun s => (calls s).build.isOk) with
  | false =>
    simp only [Bool.not_false, ↓reduceIte]
    unfold Agreement.agreeControls
    rw [hp]; rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    intro desc hdesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    have hlen1 : ∀ s, (lenSlice s).length = 1 := fun s => by
      have := congrArg List.length (hlenSlice s)
      rwa [wireU64_length] at this
    have hveq := valuesEqual_final sem lenSlice hlen1 r minLen maxLen hminLen hmaxLen
    have hval1 : (fun s (_ : Fin 1) => ((lenSlice s).val[0]!).val) =
        fun s (_ : Fin 1) => match (calls s).build with | .ok b => b.length | .error _ => 0 := by
      funext s _
      have hi := congrArg (fun l => l.getD 0 0) (hlenSlice s)
      rw [wireU64_getD] at hi
      have h0 : ((lenSlice s).val[0]!).val = (desc s).length := Int.ofNat.inj hi
      simp only [h0, hdesc s, toBytes_length]
    have hval1' : (fun s (i : Fin 1) => ((lenSlice s).val[i.val]!).val) =
        fun s (_ : Fin 1) => match (calls s).build with | .ok b => b.length | .error _ => 0 := by
      funext s i; fin_cases i; exact congrFun (congrFun hval1 s) 0
    rw [hval1'] at hveq
    refine ⟨_, hveq, ?_⟩
    by_cases hle : Agreement.valuesEqual
        (fun s (_ : Fin 1) => match (calls s).build with | .ok b => b.length | .error _ => 0)
    · simp only [hle, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      have hpos : 0 < (desc r).length := by
        have hbr : (calls r).build = .ok (calls r).bytes := by
          have := hdesc r
          unfold Agreement.Controls.build at this ⊢
          cases hcs : (calls r).size <;> rw [hcs] at this <;> simp at this ⊢
          split_ifs at this ⊢; simp_all
        have heq : toBytes (desc r) = (calls r).bytes := by
          have := hdesc r; rw [hbr] at this; exact (Except.ok.inj this).symm
        rw [← toBytes_length (desc r), heq, (calls r).bytes_length]
        omega
      have hsame : ∀ s, (desc s).length = (desc r).length := by
        intro s
        have hsr := congrFun ((Agreement.valuesEqual_iff _).mp hle s r) 0
        simp only [hdesc s, hdesc r, toBytes_length] at hsr
        exact hsr
      have hbytes_eq : (fun s => match (calls s).build with | .ok b => b | .error _ => []) =
          fun s => toBytes (desc s) := by
        funext s; rw [hdesc s]
      have hac : Agreement.agreeControls calls r =
          Agreement.gatherAgreed (fun s => toBytes (desc s)) (fun s => (calls s).allocates) r := by
        unfold Agreement.agreeControls
        rw [hp, ite_eq_right (by simp)]
        split_ifs with hbad
        · congr 1
        · exact absurd hle hbad
      rw [hac]
      exact gatherAgreed_final sem ranks hranks desc (fun s => (calls s).allocates) r hpos hsame
    · simp only [hle, decide_false, Bool.not_false, ↓reduceIte]
      unfold Agreement.agreeControls
      rw [hp, ite_eq_right (by simp)]
      split_ifs with hbad
      · exact absurd hbad hle
      · rfl

/-! ## 6. `contentEqual` (`mpi_io.rs::agree_byte_content`) -/

/-- The `c`-th 512-byte chunk of `bytes` (of length `len`) agrees across all ranks. -/
def chunkAgrees (bytes : Fin k → Agreement.Bytes) (len c : ℕ) : Prop :=
  ∀ i < min 512 (len - c * 512),
    univ.inf' univ_nonempty (fun s => ((bytes s).getD (c * 512 + i) 0).toNat) =
      univ.sup' univ_nonempty fun s => ((bytes s).getD (c * 512 + i) 0).toNat

private lemma chunk_step_eq (sem : MpiSemantics k) (len : Std.Usize)
    (bytes : Fin k → Slice Std.U8) (hlen : ∀ s, (bytes s).length = len.val) (r : Fin k)
    (c start stop : Std.Usize)
    (hstart : start.val = c.val * 512)
    (hstop : stop.val = start.val + min 512 (len.val - start.val))
    (hstop_le : stop.val ≤ len.val)
    (chunk : Fin k → Slice Std.U8)
    (hchunk : ∀ s, toBytes (chunk s) =
      ((toBytes (bytes s)).drop start.val).take (stop.val - start.val))
    (minBuf maxBuf : Slice Std.U8)
    (hmin : wireU8 minBuf = sem.allreduceMin (fun s => wireU8 (chunk s)) r)
    (hmax : wireU8 maxBuf = sem.allreduceMax (fun s => wireU8 (chunk s)) r) :
    ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
      (eq = true ↔ chunkAgrees (fun s => toBytes (bytes s)) len.val c.val) := by
  let clen := min 512 (len.val - start.val)
  have hclen : stop.val - start.val = clen := by omega
  have hchunk_len : ∀ s, (chunk s).length = clen := by
    intro s
    rw [← toBytes_length (chunk s), hchunk s, List.length_take, List.length_drop,
      toBytes_length, hlen s, hclen]
    omega
  rw [sem.allreduceMin_lanes clen _ (fun s => by rw [wireU8_length, hchunk_len s]) r] at hmin
  rw [sem.allreduceMax_lanes clen _ (fun s => by rw [wireU8_length, hchunk_len s]) r] at hmax
  refine ⟨_, bytes_equal_u8_spec minBuf maxBuf, ?_⟩
  rw [decide_eq_true_eq, ← wireU8_eq_iff, hmin, hmax]
  have hlane : ∀ (s : Fin k) (i : ℕ), i < clen →
      ((chunk s).val[i]!).val = ((toBytes (bytes s)).getD (c.val * 512 + i) 0).toNat := by
    intro s i hi
    have hci : i < (toBytes (chunk s)).length := by rw [toBytes_length, hchunk_len s]; exact hi
    have hget : (toBytes (chunk s)).getD i 0 =
        (toBytes (bytes s)).getD (c.val * 512 + i) 0 := by
      rw [hchunk s, hclen, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
        List.getElem?_take, ite_eq_left hi, List.getElem?_drop, hstart]
    rw [← hget]
    simp only [toBytes, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem!_eq_getElem?_getD]
    have hi' : i < (chunk s).val.length := by rw [← Slice.length, hchunk_len s]; exact hi
    rw [List.getElem?_eq_getElem hi']
    simp
  constructor
  · intro heq i hi
    have hi' : i < clen := by simpa [clen, hstart] using hi
    have h := congrArg (fun l => l.getD i 0) heq
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
      List.getElem?_ofFn, List.getElem?_ofFn, dite_eq_left hi', dite_eq_left hi',
      Option.getD_some, Option.getD_some] at h
    simp only [wireU8_getD] at h
    rw [inf'_cast, sup'_cast] at h
    have hn := Int.ofNat.inj h
    simpa only [hlane _ i hi'] using hn
  · intro h
    congr 1; funext i
    simp only [wireU8_getD]
    rw [inf'_cast, sup'_cast]
    have hi' : i.val < min 512 (len.val - c.val * 512) := by simpa [clen, hstart] using i.isLt
    have heq := h i.val hi'
    exact congrArg (Nat.cast (R := ℤ)) (by simpa only [hlane _ i.val i.isLt] using heq)

/-- **`Agreement.contentEqual`** (`mpi_io.rs::agree_byte_content`): staged chunk by chunk:
`agreement_chunk_count` computes the chunk count, and for each chunk `c` reached after all prior
chunks agreed, `agreement_chunk_bounds` slices `[start, stop)` and `bytes_equal_u8` on the
`MPI_Allreduce(MIN)` / `MPI_Allreduce(MAX)` buffers decides `chunkAgrees` for chunk `c`. -/
theorem contentEqual_final (sem : MpiSemantics k) (len : Std.Usize)
    (bytes : Fin k → Slice Std.U8) (hlen : ∀ s, (bytes s).length = len.val) (r : Fin k) :
    ∃ count, agreement_chunk_count len = ok count ∧
      count.val = (len.val + 511) / 512 ∧
      (∀ c : Std.Usize, c.val < count.val →
        (∀ j < c.val, chunkAgrees (fun s => toBytes (bytes s)) len.val j) →
        ∃ start stop, agreement_chunk_bounds len c = ok (start, stop) ∧
          start.val = c.val * 512 ∧ stop.val = start.val + min 512 (len.val - start.val) ∧
          stop.val ≤ len.val ∧
          ∀ chunk : Fin k → Slice Std.U8,
            (∀ s, toBytes (chunk s) =
              ((toBytes (bytes s)).drop start.val).take (stop.val - start.val)) →
            ∀ minBuf maxBuf : Slice Std.U8,
              wireU8 minBuf = sem.allreduceMin (fun s => wireU8 (chunk s)) r →
              wireU8 maxBuf = sem.allreduceMax (fun s => wireU8 (chunk s)) r →
              ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
                (eq = true ↔ chunkAgrees (fun s => toBytes (bytes s)) len.val c.val)) ∧
      ((∀ c < count.val, chunkAgrees (fun s => toBytes (bytes s)) len.val c) ↔
        Agreement.contentEqual (fun s => toBytes (bytes s)) len.val) := by
  obtain ⟨count, hcount, hcv⟩ := agreement_chunk_count_spec len
  refine ⟨count, hcount, hcv, fun c hc _ => ?_, ?_⟩
  · obtain ⟨start, stop, hbounds, hst, hsp, hle⟩ :=
      agreement_chunk_bounds_spec len c (hcv ▸ hc)
    refine ⟨start, stop, hbounds, hst, hsp, hle, fun chunk hchunk minBuf maxBuf hmin hmax => ?_⟩
    exact chunk_step_eq sem len bytes hlen r c start stop hst hsp hle chunk hchunk
      minBuf maxBuf hmin hmax
  · rw [hcv]; rfl

/-! ## 7. `agreeBytes` (`mpi_io.rs::agree_bytes`) -/

/-- **`Agreement.agreeBytes`** (`mpi_io.rs::agree_bytes`): first agrees the single length word via
`agree_values` (`values_equal_u64`), and only when lengths match runs `agree_byte_content` chunk
by chunk (`agreement_chunk_count`, `agreement_chunk_bounds`, `bytes_equal_u8`). -/
theorem agreeBytes_final (sem : MpiSemantics k) (bytes : Fin k → Slice Std.U8) (r : Fin k) :
    ∀ lenSlice : Fin k → Slice Std.U64,
      (∀ s, wireU64 (lenSlice s) = [((bytes s).length : ℤ)]) →
      ∀ minLen maxLen : Slice Std.U64,
        wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
        wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
        ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
          if !lenEq then
            Agreement.agreeBytes (fun s => toBytes (bytes s)) r =
              .error .collectiveDescriptorMismatch
          else
            (∀ s, (bytes s).length = (bytes r).length) ∧
            ∃ count, agreement_chunk_count (bytes r).len = ok count ∧
              count.val = ((bytes r).length + 511) / 512 ∧
              (∀ c : Std.Usize, c.val < count.val →
                (∀ j < c.val, chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length j) →
                ∃ start stop, agreement_chunk_bounds (bytes r).len c = ok (start, stop) ∧
                  start.val = c.val * 512 ∧
                  stop.val = start.val + min 512 ((bytes r).length - start.val) ∧
                  stop.val ≤ (bytes r).length ∧
                  ∀ chunk : Fin k → Slice Std.U8,
                    (∀ s, toBytes (chunk s) =
                      ((toBytes (bytes s)).drop start.val).take (stop.val - start.val)) →
                    ∀ minBuf maxBuf : Slice Std.U8,
                      wireU8 minBuf = sem.allreduceMin (fun s => wireU8 (chunk s)) r →
                      wireU8 maxBuf = sem.allreduceMax (fun s => wireU8 (chunk s)) r →
                      ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
                        (eq = true ↔ chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length c.val) ∧
                        (eq = false →
                          Agreement.agreeBytes (fun s => toBytes (bytes s)) r =
                            .error .collectiveDescriptorMismatch)) ∧
              ((∀ c < count.val, chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length c) →
                Agreement.agreeBytes (fun s => toBytes (bytes s)) r = .ok ()) := by
  intro lenSlice hlenSlice minLen maxLen hminLen hmaxLen
  have hlen1 : ∀ s, (lenSlice s).length = 1 := fun s => by
    have := congrArg List.length (hlenSlice s)
    rwa [wireU64_length] at this
  have hveq := valuesEqual_final sem lenSlice hlen1 r minLen maxLen hminLen hmaxLen
  have hval1 : (fun s (i : Fin 1) => ((lenSlice s).val[i.val]!).val) =
      fun s (_ : Fin 1) => (toBytes (bytes s)).length := by
    funext s i; fin_cases i
    have hi := congrArg (fun l => l.getD 0 0) (hlenSlice s)
    rw [wireU64_getD] at hi
    rw [toBytes_length]; exact Int.ofNat.inj hi
  rw [hval1] at hveq
  refine ⟨_, hveq, ?_⟩
  by_cases hle : Agreement.valuesEqual (fun s (_ : Fin 1) => (toBytes (bytes s)).length)
  · simp only [hle, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hsame : ∀ s, (bytes s).length = (bytes r).length := by
      intro s
      have hsr := congrFun ((Agreement.valuesEqual_iff _).mp hle s r) 0
      simpa only [toBytes_length] using hsr
    obtain ⟨count, hcount, hcv, hchunks, hiff⟩ :=
      contentEqual_final sem (bytes r).len bytes (fun s => by rw [Slice.len_val]; exact hsame s) r
    rw [Slice.len_val] at hcv hchunks hiff
    refine ⟨hsame, count, hcount, hcv, fun c hc hprev => ?_, fun hall => ?_⟩
    · obtain ⟨start, stop, hb, hst, hsp, hle', hstep⟩ := hchunks c hc hprev
      refine ⟨start, stop, hb, hst, hsp, hle', fun chunk hchunk minBuf maxBuf hmin hmax => ?_⟩
      obtain ⟨eq, heq, hcb⟩ := hstep chunk hchunk minBuf maxBuf hmin hmax
      refine ⟨eq, heq, hcb, fun hf => ?_⟩
      have hnc : ¬ Agreement.contentEqual (fun s => toBytes (bytes s)) (toBytes (bytes r)).length := by
        rw [toBytes_length, ← hiff]
        intro hall
        have := hcb.mpr (hall c.val hc)
        rw [hf] at this; cases this
      unfold Agreement.agreeBytes
      rw [ite_eq_right (not_not.mpr hle), ite_eq_left hnc]
    · have hc : Agreement.contentEqual (fun s => toBytes (bytes s)) (toBytes (bytes r)).length := by
        rw [toBytes_length]; exact hiff.mp hall
      unfold Agreement.agreeBytes
      rw [ite_eq_right (not_not.mpr hle), ite_eq_right (not_not.mpr hc)]
  · simp only [hle, decide_false, Bool.not_false, ↓reduceIte]
    unfold Agreement.agreeBytes
    rw [ite_eq_left hle]

/-! ## 8. `agreePath` (`catalog.rs::agree_path`) -/

/-- **`Agreement.agreePath`** (`catalog.rs::agree_path`): staged in execution order across:
1. `catalog_header`: `catalog_fixed_header` + `agree_values` (`values_equal_u64`);
2. local `valid_catalog_path` (only when `path_bytes` succeeded) + validity `MPI_Allreduce(MIN)`
   (`phase_word`, `phase_passed`);
3. path-length `agree_values` (`values_equal_u64`);
4. `agree_bytes` (its length `agree_values` + `agree_byte_content` chunk loop). -/
theorem agreePath_final (sem : MpiSemantics k) (calls : Fin k → CatalogPathInput)
    (op : Fin k → Std.U64) (path : Fin k → Option (Slice Std.U8))
    (hop : ∀ s, (calls s).operation = (op s).val)
    (hpath : ∀ s, (calls s).pathBytes = (path s).map toBytes)
    (r : Fin k) :
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ s, catalog_fixed_header (op s) = ok (fixed s)) ∧
      ∀ minHdr maxHdr : Slice Std.U64,
        wireU64 minHdr = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxHdr = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ hdrEq, values_equal_u64 minHdr maxHdr = ok hdrEq ∧
          if !hdrEq then
            Agreement.agreePath calls r = .error .collectiveDescriptorMismatch
          else
            ∃ (localValid : Fin k → Bool) (word : Fin k → Std.I32),
              (∀ s,
                (match path s with
                  | none => localValid s = false
                  | some ps => valid_catalog_path ps = ok (localValid s)) ∧
                phase_word (localValid s) = ok (word s)) ∧
              ∀ redValid : Std.I32,
                [redValid.val] = sem.allreduceMin (fun s => [(word s).val]) r →
                ∃ allValid, phase_passed redValid = ok allValid ∧
                  if !allValid then
                    Agreement.agreePath calls r =
                      if localValid r then .error .collectiveDescriptorMismatch
                      else .error .invalidPath
                  else
                    ∀ ps : Fin k → Slice Std.U8, (∀ s, path s = some (ps s)) →
                      ∀ lenSlice : Fin k → Slice Std.U64,
                        (∀ s, wireU64 (lenSlice s) = [((ps s).length : ℤ)]) →
                        ∀ minLen maxLen : Slice Std.U64,
                          wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                          wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                          ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                            if !lenEq then
                              Agreement.agreePath calls r = .error .collectiveDescriptorMismatch
                            else
                              ∀ minLen2 maxLen2 : Slice Std.U64,
                                wireU64 minLen2 =
                                  sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                                wireU64 maxLen2 =
                                  sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                                values_equal_u64 minLen2 maxLen2 = ok true ∧
                                ∃ count, agreement_chunk_count (ps r).len = ok count ∧
                                  count.val = ((ps r).length + 511) / 512 ∧
                                  (∀ c : Std.Usize, c.val < count.val →
                                    (∀ j < c.val,
                                      chunkAgrees (fun s => toBytes (ps s)) (ps r).length j) →
                                    ∃ start stop,
                                      agreement_chunk_bounds (ps r).len c = ok (start, stop) ∧
                                      start.val = c.val * 512 ∧
                                      stop.val = start.val + min 512 ((ps r).length - start.val) ∧
                                      stop.val ≤ (ps r).length ∧
                                      ∀ chunk : Fin k → Slice Std.U8,
                                        (∀ s, toBytes (chunk s) =
                                          ((toBytes (ps s)).drop start.val).take
                                            (stop.val - start.val)) →
                                        ∀ minBuf maxBuf : Slice Std.U8,
                                          wireU8 minBuf =
                                            sem.allreduceMin (fun s => wireU8 (chunk s)) r →
                                          wireU8 maxBuf =
                                            sem.allreduceMax (fun s => wireU8 (chunk s)) r →
                                          ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
                                            (eq = true ↔
                                              chunkAgrees (fun s => toBytes (ps s))
                                                (ps r).length c.val) ∧
                                            (eq = false →
                                              Agreement.agreePath calls r =
                                                .error .collectiveDescriptorMismatch)) ∧
                                  ((∀ c < count.val,
                                    chunkAgrees (fun s => toBytes (ps s)) (ps r).length c) →
                                    Agreement.agreePath calls r = .ok ()) := by
  choose fixed hfix_ok hfix_wire using fun s => catalog_fixed_header_spec (op s)
  refine ⟨fixed, hfix_ok, fun minHdr maxHdr hminHdr hmaxHdr => ?_⟩
  have hfixed_len : ∀ s, (fixed s).to_slice.length = 5 := fun s => by
    simp [Array.to_slice, Slice.length]
  have hveq := valuesEqual_final sem (fun s => (fixed s).to_slice) hfixed_len r minHdr maxHdr
    hminHdr hmaxHdr
  let modelHdr : Fin k → Fin 5 → ℕ := fun s => ![0x494f00000003, (calls s).operation, 4, 0, 0]
  have hhdr_fn : (fun s (i : Fin 5) => (((fixed s).to_slice).val[i.val]!).val) = modelHdr := by
    funext s i
    have hi := congrArg (fun l => l.getD i.val 0) (hfix_wire s)
    rw [wireU64_getD] at hi
    fin_cases i <;> exact Int.ofNat.inj (by simpa [modelHdr, hop s] using hi)
  rw [hhdr_fn] at hveq
  refine ⟨_, hveq, ?_⟩
  by_cases hhdr : Agreement.valuesEqual modelHdr
  · simp only [hhdr, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    let modelValid : Fin k → Bool := fun s => match (calls s).pathBytes with
      | none => false
      | some p => !p.isEmpty && decide (p.length ≤ 64 * 1024) && !p.contains 0
    obtain ⟨word, hword, hphase⟩ := phase_final sem modelValid r
    refine ⟨modelValid, word, fun s => ⟨?_, hword s⟩, fun redValid hredValid => ?_⟩
    · cases hp : path s with
      | none => simp [modelValid, hpath s, hp]
      | some ps =>
        simp only [modelValid, hpath s, hp, Option.map_some]
        exact valid_catalog_path_spec ps
    · refine ⟨Agreement.phase modelValid, hphase redValid hredValid, ?_⟩
      cases hval : Agreement.phase modelValid with
      | false =>
        simp only [Bool.not_false, ↓reduceIte]
        unfold Agreement.agreePath
        dsimp only
        change (if ¬ Agreement.valuesEqual modelHdr then _ else
          if ¬ Agreement.phase modelValid then
            if modelValid r then _ else _
          else _) = _
        rw [ite_eq_right (not_not.mpr hhdr), ite_eq_left (by rw [hval]; decide)]
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        intro ps hps lenSlice hlenSlice minLen maxLen hminLen hmaxLen
        have hgetD : ∀ s, (calls s).pathBytes.getD [] = toBytes (ps s) := fun s => by
          rw [hpath s, hps s]; rfl
        have hlen1 : ∀ s, (lenSlice s).length = 1 := fun s => by
          have := congrArg List.length (hlenSlice s)
          rwa [wireU64_length] at this
        have hveqL := valuesEqual_final sem lenSlice hlen1 r minLen maxLen hminLen hmaxLen
        have hvalL : (fun s (i : Fin 1) => ((lenSlice s).val[i.val]!).val) =
            fun s (_ : Fin 1) => ((calls s).pathBytes.getD []).length := by
          funext s i; fin_cases i
          have hi := congrArg (fun l => l.getD 0 0) (hlenSlice s)
          rw [wireU64_getD] at hi
          rw [hgetD s, toBytes_length]; exact Int.ofNat.inj hi
        rw [hvalL] at hveqL
        refine ⟨_, hveqL, ?_⟩
        by_cases hle : Agreement.valuesEqual
            (fun s (_ : Fin 1) => ((calls s).pathBytes.getD []).length)
        · simp only [hle, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          intro minLen2 maxLen2 hminLen2 hmaxLen2
          have hap : Agreement.agreePath calls r =
              Agreement.agreeBytes (fun s => toBytes (ps s)) r := by
            unfold Agreement.agreePath
            dsimp only
            change (if ¬ Agreement.valuesEqual modelHdr then _ else
              if ¬ Agreement.phase modelValid then _ else _) = _
            rw [ite_eq_right (not_not.mpr hhdr), ite_eq_right (by rw [hval]; decide),
              ite_eq_right (not_not.mpr hle)]
            congr 1; funext s; exact hgetD s
          obtain ⟨lenEq2, hveq2, hrest⟩ :=
            agreeBytes_final sem ps r lenSlice hlenSlice minLen2 maxLen2 hminLen2 hmaxLen2
          have hveq2' := valuesEqual_final sem lenSlice hlen1 r minLen2 maxLen2 hminLen2 hmaxLen2
          rw [hvalL] at hveq2'
          have hlenEq2_true : lenEq2 = true := by
            rw [hveq2'] at hveq2
            have hdec := ok_inj hveq2
            rw [← hdec, decide_eq_true hle]
          subst hlenEq2_true
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hrest
          rw [hap]
          exact ⟨hveq2, hrest.2⟩
        · simp only [hle, decide_false, Bool.not_false, ↓reduceIte]
          unfold Agreement.agreePath
          dsimp only
          change (if ¬ Agreement.valuesEqual modelHdr then _ else
            if ¬ Agreement.phase modelValid then _ else _) = _
          rw [ite_eq_right (not_not.mpr hhdr), ite_eq_right (by rw [hval]; decide), ite_eq_left hle]
  · simp only [hhdr, decide_false, Bool.not_false, ↓reduceIte]
    unfold Agreement.agreePath
    dsimp only
    change (if ¬ Agreement.valuesEqual modelHdr then _ else _) = _
    rw [ite_eq_left hhdr]

end PencilSpec.Impl.Io.AgreementProtocolRefinement
