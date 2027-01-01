import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.Agreement
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.ScalarCodeKernel
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.ScalarStatusRefinement
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.V1HeaderRefinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement

/-!
# Composed MPI v1 catalog and dataset-read header protocols under `MpiSemantics` (#445, PR 11g)

Finals for the four MPI v1 header protocol rows:
- `catalog_lengthOk_final` (`catalog.rs::read_mpi_catalog`, `V1File.lengthOk`, `domain=all`)
- `catalog_composed_final` (`catalog.rs::read_mpi_catalog`, `V1File.catalog`, `domain=reads-and-alloc-ok`)
- `catalog_alloc_failure_final` (`catalog.rs::read_mpi_catalog`, `V1File.catalog`, `domain=alloc-failure`)
- `read_composed_final` (`mpi_io.rs::read_mpi_inner`, `V1File.read`, `domain=all`)

Every final stages its kernel checks, allocation gates, native reads and MPI collectives strictly
in Rust execution order: late buffers, slices, broadcast bytes and downstream kernel results are
bound only inside the continuation branch that reaches them.
-/

namespace PencilSpec.Impl.Io.V1ProtocolRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoPersistence PencilSpec.Algorithm.Io.IoFormat
open PencilSpec.Algorithm PencilSpec.Algorithm.Io PencilSpec.Algorithm.Io.HeaderDecisions
open PencilSpec.Algorithm.Io.Agreement (le64 le64_length)
open PencilSpec.Impl PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement (v1FileOf read_v1_prefix_fields_spec
  v1_ranks_valid_spec v1_expected_header_len_spec v1_declared_header_len_spec v1DeclaredSpec
  check_v1_magic_and_version_spec check_v1_reserved_spec check_payload_tail_spec)
open PencilSpec.Impl.Io.ScalarStatusRefinement (widthU64)
open PencilSpec.Impl.Io.V1HeaderRefinement (checkOf identityOf catalogIdentityOf catalogCheckOf
  declaredOf viewOf viewHead isOk isOverflow wordsAt lengthOk_final read_local_final
  catalog_local_final v1_catalog_size_eq)
open PencilSpec.Impl.Io.AgreementProtocolRefinement (wireU64 wireU8 chunkAgrees
  valuesEqual_final phase_final agreeBytes_final)

variable {k : ℕ} [NeZero k]

/-! ## Helper lemmas for byte-wire equality and broadcast -/

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

private lemma wireU8_eq_map_toBytes (s : Slice Std.U8) :
    wireU8 s = (toBytes s).map fun b => (b.toNat : ℤ) := by
  unfold wireU8 toBytes
  rw [List.map_map]
  congr 1; funext x; simp

private lemma u8_toNat_int_inj : Function.Injective fun b : UInt8 => (b.toNat : ℤ) := by
  intro a b h
  exact UInt8.toNat_inj.mp (Int.ofNat.inj h)

private lemma wireU8_eq_iff_toBytes (a b : Slice Std.U8) :
    wireU8 a = wireU8 b ↔ toBytes a = toBytes b := by
  rw [wireU8_eq_map_toBytes, wireU8_eq_map_toBytes]
  exact (List.map_injective_iff.mpr u8_toNat_int_inj).eq_iff

private lemma toBytes_eq_iff_val (a b : Slice Std.U8) :
    toBytes a = toBytes b ↔ a.val = b.val := by
  unfold toBytes
  refine ⟨fun h => ?_, fun h => by rw [h]⟩
  have hlen : a.val.length = b.val.length := by
    have := congrArg List.length h
    simpa using this
  apply List.ext_getElem hlen
  intro i hi1 hi2
  have hi := congrArg (fun l => l[i]?) h
  simp only [List.getElem?_map, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2,
    Option.map_some, Option.some.injEq] at hi
  apply UScalar.eq_of_val_eq
  have := congrArg UInt8.toNat hi
  simpa using this

private lemma u8_ofNat_mod (n : ℕ) : (UInt8.ofNat (n % 256)).toNat = n % 256 := by
  change (n % 256) % 256 = n % 256
  exact Nat.mod_eq_of_lt (Nat.mod_lt n (by decide))

private lemma le64_inj {a b : ℕ} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) (h : le64 a = le64 b) :
    a = b := by
  have hval := congrArg (fun l : List UInt8 => leValue (l.map UInt8.toNat)) h
  have h1 : leValue ((le64 a).map UInt8.toNat) = a := by
    simp only [le64, List.range_succ, List.range_zero, List.nil_append,
      List.map_cons, List.map_nil, List.cons_append, leValue, u8_ofNat_mod]
    omega
  have h2 : leValue ((le64 b).map UInt8.toNat) = b := by
    simp only [le64, List.range_succ, List.range_zero, List.nil_append,
      List.map_cons, List.map_nil, List.cons_append, leValue, u8_ofNat_mod]
    omega
  omega

private lemma listN_eq_of_toList_eq {α : Type} :
    ∀ {n : ℕ} {a b : Aeneas.Data.ListN.ListN α n}, a.toList = b.toList → a = b
  | 0, .nil, .nil, _ => rfl
  | _ + 1, .cons x xs, .cons y ys, h => by
    simp only [Aeneas.Data.ListN.ListN.toList, List.cons.injEq] at h
    rw [h.1, listN_eq_of_toList_eq h.2]

private lemma bcast_array96_eq (sem : MpiSemantics k) (root : Fin k)
    (src dst : Fin k → Array Std.U8 96#usize)
    (hb : ∀ s, wireU8 (dst s).to_slice = sem.bcast root (fun t => wireU8 (src t).to_slice) s) :
    ∀ s, dst s = src root := by
  intro s
  have hlen : ∀ t, (wireU8 (src t).to_slice).length = 96 := fun t => by
    simp [wireU8, Array.to_slice]
  have h1 := hb s
  rw [sem.bcast_root 96 root _ hlen s] at h1
  have h2 : (dst s).to_slice.val = (src root).to_slice.val :=
    (toBytes_eq_iff_val _ _).mp ((wireU8_eq_iff_toBytes _ _).mp h1)
  have h3 : (dst s).val = (src root).val := by
    simpa [Array.to_slice] using h2
  cases hs : dst s
  cases hr : src root
  simp only [hs, hr] at h3
  exact congrArg Std.Array.mk (listN_eq_of_toList_eq h3)

private lemma phase_step (sem : MpiSemantics k) (flags : Fin k → Bool) (r : Fin k) :
    ∃ w : Fin k → Std.I32, (∀ s, phase_word (flags s) = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ (okB = true ↔ ∀ s, flags s = true) := by
  obtain ⟨w, hw, hrest⟩ := phase_final sem flags r
  exact ⟨w, hw, fun red hred => ⟨Agreement.phase flags, hrest red hred, Agreement.phase_iff flags⟩⟩

private lemma bcast_slice_val_eq (sem : MpiSemantics k) (root : Fin k) (len : ℕ)
    (src dst : Fin k → Slice Std.U8) (hlen : ∀ t, (src t).length = len)
    (hb : ∀ s, wireU8 (dst s) = sem.bcast root (fun t => wireU8 (src t)) s) :
    ∀ s, (dst s).val = (src root).val := by
  intro s
  have hl : ∀ t, (wireU8 (src t)).length = len := fun t => by
    rw [wireU8, List.length_map]; exact hlen t
  have h1 := hb s
  rw [sem.bcast_root len root _ hl s] at h1
  exact (toBytes_eq_iff_val _ _).mp ((wireU8_eq_iff_toBytes _ _).mp h1)

/-! ## 1. `V1File.lengthOk` at `catalog::read_mpi_catalog` (Row 5) -/

/-- **`HeaderDecisions.V1File.lengthOk`** at `catalog::read_mpi_catalog` (`domain=all`):
`read_mpi_catalog` validates the declared header length in two stages:
1. `v1_header_len` calls `read_v1_prefix_fields` and `v1_declared_header_len(header_len, file_size)`.
   - If `header_len > usize::MAX` (`InvalidHeader`, mapped by `declaredOf` to `Malformed("header")`)
     or `header_len < 96 ∨ header_len > 1024 * 1024` (`InvalidHeaderLength`, `Malformed("header bounds")`),
     then `V1File.lengthOk = false` (since every valid `usize` target has `Usize.max ≥ 2^32 - 1 > 1024 * 1024`,
     and `96 + 8 * (...) ≥ 96`).
   - If `96 ≤ header_len ≤ 1024 * 1024` and `file_size < header_len`, `v1_declared_header_len`
     rejects early as a truncated header (`InvalidHeaderLength`, `Malformed("header bounds")`)
     before `decode_v1_catalog` is reached.
2. Once `v1_declared_header_len` accepts (`Ok hl`), `decode_v1_catalog -> Header::decode_inner ->
   Header::parse_prefix(prefix, true)` runs `combined_rank_in_range`, `v1_ranks_valid(..., true)`
   and `v1_prefix_check(..., true)`: when ranks fail, `d = .Err .RankBound`; when ranks pass,
   `v1_expected_header_len` returns `Ok len`, `d = .Err .HeaderLength ↔ V1File.lengthOk = false`,
   and `HeaderLength` maps via `catalogCheckOf` to `Malformed("header bounds")`. -/
theorem catalog_lengthOk_final (pfx : Array Std.U8 96#usize) (file_size : Std.U64)
    (global extra grid perm : List ℕ) (sup ret : Std.U64) :
    ∃ fields decl,
      read_v1_prefix_fields pfx = ok fields ∧
      v1_declared_header_len fields.header_len file_size = ok decl ∧
      (∀ e, decl = .Err e →
        (e = .InvalidHeader ∧ Usize.max < fields.header_len.val ∧
          declaredOf decl = .error (.malformed .header) ∧
          (v1FileOf pfx file_size.val global extra grid perm).lengthOk = false) ∨
        (e = .InvalidHeaderLength ∧ fields.header_len.val ≤ Usize.max ∧
          declaredOf decl = .error (.malformed .headerBounds) ∧
          ((fields.header_len.val < 96 ∨ 1024 * 1024 < fields.header_len.val) ∧
            (v1FileOf pfx file_size.val global extra grid perm).lengthOk = false ∨
           96 ≤ fields.header_len.val ∧ fields.header_len.val ≤ 1024 * 1024 ∧
            file_size.val < fields.header_len.val))) ∧
      (∀ hl, decl = .Ok hl →
        hl.val = fields.header_len.val ∧ 96 ≤ hl.val ∧ hl.val ≤ 1024 * 1024 ∧
        hl.val ≤ file_size.val ∧
        ∃ a b d,
          SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
          v1_ranks_valid fields.n fields.extra_rank fields.grid_rank true = ok b ∧
          v1_prefix_check fields a sup ret true = ok d ∧
          ((a && b) = false → d = .Err .RankBound ∧
            catalogCheckOf fields.type_code.val d = .error (.malformed .headerBounds)) ∧
          ((a && b) = true → ∃ len,
            v1_expected_header_len fields.n fields.extra_rank fields.grid_rank = ok (.Ok len) ∧
            (d = .Err .HeaderLength ↔
              (v1FileOf pfx file_size.val global extra grid perm).lengthOk = false) ∧
            (d = .Err .HeaderLength →
              catalogCheckOf fields.type_code.val d = .error (.malformed .headerBounds)))) := by
  obtain ⟨fields, hread, hlen, hn, _, _, he, _, _, hg⟩ := read_v1_prefix_fields_spec pfx
  obtain ⟨decl, hdecl, hdv⟩ := v1_declared_header_len_spec fields.header_len file_size
  have humax := usize_max_ge
  refine ⟨fields, decl, hread, hdecl, ?_, ?_⟩
  · intro e hde
    subst hde
    simp only [resultVal, v1DeclaredSpec] at hdv
    by_cases h1 : Usize.max < fields.header_len.val
    · rw [ite_eq_left h1] at hdv
      cases hdv
      left
      refine ⟨rfl, h1, rfl, ?_⟩
      rw [V1File.lengthOk, decide_eq_false_iff_not]
      simp only [v1FileOf]
      omega
    · rw [ite_eq_right h1] at hdv
      by_cases h2 : fields.header_len.val < 96 ∨ 1024 * 1024 < fields.header_len.val ∨
          file_size.val < fields.header_len.val
      · rw [ite_eq_left h2] at hdv
        cases hdv
        right
        refine ⟨rfl, not_lt.mp h1, rfl, ?_⟩
        by_cases hb : fields.header_len.val < 96 ∨ 1024 * 1024 < fields.header_len.val
        · left
          refine ⟨hb, ?_⟩
          rw [V1File.lengthOk, decide_eq_false_iff_not]
          simp only [v1FileOf]
          omega
        · right
          omega
      · rw [ite_eq_right h2] at hdv
        cases hdv
  · intro hl hok
    subst hok
    simp only [resultVal, v1DeclaredSpec] at hdv
    by_cases h1 : Usize.max < fields.header_len.val
    · rw [ite_eq_left h1] at hdv; cases hdv
    · rw [ite_eq_right h1] at hdv
      by_cases h2 : fields.header_len.val < 96 ∨ 1024 * 1024 < fields.header_len.val ∨
          file_size.val < fields.header_len.val
      · rw [ite_eq_left h2] at hdv; cases hdv
      · rw [ite_eq_right h2] at hdv
        have hval : hl.val = fields.header_len.val := by
          simpa [core.result.Result.Ok.injEq] using hdv
        obtain ⟨fields', a, b, d, hread', ha, hb, hd, hfail, hpass⟩ :=
          lengthOk_final pfx file_size.val global extra grid perm sup ret true
        rw [hread, ok.injEq] at hread'; subst hread'
        refine ⟨hval, by omega, by omega, by omega, a, b, d, ha, hb, hd, ?_, ?_⟩
        · intro hne
          have hrb := hfail hne
          exact ⟨hrb, by rw [hrb]; rfl⟩
        · intro hok'
          obtain ⟨len, hlen', hiff⟩ := hpass hok'
          exact ⟨len, hlen', hiff, fun hhl => by rw [hhl]; rfl⟩

/-! ## 2. Exact runtime outcome types for `read_mpi_catalog` (composed & alloc-failure) -/

/-- Runtime error/result of `catalog.rs::read_mpi_catalog` inside `with_catalog_file` when all
native file reads succeed (`file_get_size` and `root_read_broadcast`), modeling every catalog
header check (`V1File.catalog`), cross-rank file-size agreement (`agree_bytes`), all four
heap-allocation failure gates (`read_at` prefix, `read_at` header, `decode_inner::read_vec` × 4,
`decode_v1_catalog::provenance`), and `with_catalog_file`'s closing result validation agreement. -/
inductive CatalogAllocOutcome where
  | ok
  | checkErr (err : HeaderError)
  | sizeMismatch
  | allocMetaPrecondition
  | allocFailed (requested : ℕ)
  | resultValidationPrecondition
  deriving DecidableEq

/-- Lift a `Check` (`V1File.catalog`) directly into `CatalogAllocOutcome`. -/
def CatalogAllocOutcome.ofCheck : Check → CatalogAllocOutcome
  | .ok () => .ok
  | .error e => .checkErr e

/-- Local result of `decode_v1_catalog` after `v1_prefix_check`, `check_v1_reserved` and
`check_payload_tail` have passed: four `read_vec` reservations (`global`, `extra`, `grid`, `perm`),
then `validate_catalog_arrays` (`arraysRes`), then `provenance.try_reserve_exact((gr + n) * 8)`. -/
def decodeAllocLocal (n er gr : ℕ) (allocG allocE allocGr allocP allocProv : Bool)
    (arraysRes : Check) : CatalogAllocOutcome :=
  if !allocG then .allocFailed (n * 8)
  else if !allocE then .allocFailed (er * 8)
  else if !allocGr then .allocFailed (gr * 8)
  else if !allocP then .allocFailed (n * 8)
  else match arraysRes with
    | .error e => .checkErr e
    | .ok () => if !allocProv then .allocFailed ((gr + n) * 8) else .ok

/-- `with_catalog_file`'s closing `agree(c, r.is_ok(), "catalog result validation")`:
a rank whose body returned `Err` keeps its own error; a rank whose body returned `Ok` fails with
`CollectivePrecondition("catalog result validation")` if any rank failed. -/
def finishCatalogResult (localRes : Fin k → CatalogAllocOutcome) (allOk : Bool) (r : Fin k) :
    CatalogAllocOutcome :=
  match localRes r with
  | .ok => if allOk then .ok else .resultValidationPrecondition
  | e => e

private lemma decodeAllocLocal_eq_ok_iff (n er gr : ℕ) (aG aE aGr aP aProv : Bool) (c : Check) :
    decodeAllocLocal n er gr aG aE aGr aP aProv c = .ok ↔
      aG = true ∧ aE = true ∧ aGr = true ∧ aP = true ∧ aProv = true ∧ c = .ok () := by
  unfold decodeAllocLocal
  cases aG <;> cases aE <;> cases aGr <;> cases aP <;> cases c <;> cases aProv <;> simp

omit [NeZero k] in
private lemma finishCatalogResult_uniform (c : Check) (r : Fin k) :
    finishCatalogResult (fun _ => CatalogAllocOutcome.ofCheck c) (decide (c = .ok ())) r =
      CatalogAllocOutcome.ofCheck c := by
  cases c with
  | ok u => cases u; rfl
  | error e => rfl

/-! ## 3. `V1File.catalog` composed (`reads-and-alloc-ok`, Row 2) -/

/-- **`HeaderDecisions.V1File.catalog`** (`proto`, `composed`, `reads-and-alloc-ok`):
Composes `catalog::read_mpi_catalog` inside `with_catalog_file` under `MpiSemantics`:
1. `agree(c, native_size.is_ok(), "MPI_File_get_size")` (`phase_word`, `allreduceMin`, `phase_passed`)
   passes on the reads-ok domain.
2. `v1_catalog_size (native s)` converts each rank's nonnegative native size to `usize`; if all
   ranks fail conversion, every rank returns `Malformed("size") = V1File.catalog` and runs the
   closing result agreement.
3. When all ranks convert to `sz s`, `agree_bytes` (`values_equal_u64`, `agreement_chunk_count`,
   `agreement_chunk_bounds`, `bytes_equal_u8` over `allreduceMin`/`allreduceMax`) checks equality
   of `(sz s as u64).to_le_bytes()` across all ranks; any disagreement returns
   `CollectiveDescriptorMismatch` on every rank before reading the file.
4. Once `sz` agrees (`∀ s, sz s = sz r`), `v1_prefix_in_file` rejects short `<96B` files with
   `Malformed("header") = V1File.catalog`.
5. `read_at(0, 96)` runs `reserve_agreed_with` (`agree_phase`) and `root_read_broadcast`
   (`agree_phase` + `MpiSemantics.bcast 0`), delivering identical `pfx` to every rank.
6. `v1_header_len` (`read_v1_prefix_fields`, `check_v1_magic_and_version`, `read_v1_commit_word`,
   `commit_state`, `v1_declared_header_len`) decides identically on every rank; rejection returns
   `V1File.catalog`.
7. `read_at(0, hl)` runs `reserve_agreed_with` (`agree_phase`) and `root_read_broadcast`
   (`agree_phase` + `MpiSemantics.bcast 0`), delivering identical `hdr` (`hdr.length = hl`,
   `hdr.take 96 = pfx`) to every rank.
8. `decode_v1_catalog` (`combined_rank_in_range`, `scalar_width`, `retired_scalar_width`,
   `v1_prefix_check`, `check_v1_reserved`, `check_payload_tail`, `valid_shape`,
   `check_writer_grid`, `is_permutation`, `element_count_u64_two`, `v1_catalog_arrays_check`)
   decides identically on every rank, equal to `V1File.catalog`.
9. `with_catalog_file`'s closing `agree(c, r.is_ok(), "catalog result validation")` passes iff
   `V1File.catalog = .ok ()`, preserving `V1File.catalog` on every rank. -/
theorem catalog_composed_final (sem : MpiSemantics k) (native : Fin k → Std.I64)
    (hnat : ∀ s, 0 ≤ (native s).val) (r : Fin k) :
    -- Stage 1: MPI_File_get_size agreement (reads-ok domain)
    ∃ wGetSz : Fin k → Std.I32,
      (∀ s, phase_word true = ok (wGetSz s)) ∧
      ∀ redGetSz : Std.I32,
        [redGetSz.val] = sem.allreduceMin (fun s => [(wGetSz s).val]) r →
        ∃ getSzOk, phase_passed redGetSz = ok getSzOk ∧ getSzOk = true ∧
        -- Stage 2: v1_catalog_size per rank
        ∃ szOpt : Fin k → Option Std.Usize,
          (∀ s, v1_catalog_size (native s) = ok (szOpt s)) ∧
          -- Branch 2a: all ranks overflow usize (e.g. > 4 GiB on 32-bit target)
          ((∀ s, szOpt s = none) →
            (∀ (pfx : Array Std.U8 96#usize) G E GR P,
              (v1FileOf pfx (native r).val.toNat G E GR P).catalog = .error (.malformed .size)) ∧
            ∃ wEnd : Fin k → Std.I32,
              (∀ s, phase_word false = ok (wEnd s)) ∧
              ∀ redEnd : Std.I32,
                [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false) ∧
          -- Branch 2b: all ranks fit usize -> agree_bytes on file_size.to_le_bytes()
          (∀ sz : Fin k → Std.Usize, (∀ s, szOpt s = some (sz s)) →
            (∀ s, (sz s).val = (native s).val.toNat) ∧
            ∀ sizeBytes : Fin k → Slice Std.U8,
              (∀ s, toBytes (sizeBytes s) = le64 (sz s).val) →
              ∀ lenSlice : Fin k → Slice Std.U64,
                (∀ s, wireU64 (lenSlice s) = [((sizeBytes s).length : ℤ)]) →
                ∀ minLen maxLen : Slice Std.U64,
                  wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                  wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                  ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧ lenEq = true ∧
                    ∃ cnt, agreement_chunk_count (sizeBytes r).len = ok cnt ∧ cnt.val = 1 ∧
                      ∃ start stop, agreement_chunk_bounds (sizeBytes r).len 0#usize = ok (start, stop) ∧
                        start.val = 0 ∧ stop.val = 8 ∧
                        ∀ minB maxB : Slice Std.U8,
                          wireU8 minB = sem.allreduceMin (fun s => wireU8 (sizeBytes s)) r →
                          wireU8 maxB = sem.allreduceMax (fun s => wireU8 (sizeBytes s)) r →
                          ∃ szEq, bytes_equal_u8 minB maxB = ok szEq ∧
                            -- Branch 3a: ranks disagree on file_size -> CollectiveDescriptorMismatch
                            (szEq = false →
                              Agreement.agreeBytes (fun s => toBytes (sizeBytes s)) r =
                                .error .collectiveDescriptorMismatch ∧
                              ∃ wEnd : Fin k → Std.I32,
                                (∀ s, phase_word false = ok (wEnd s)) ∧
                                ∀ redEnd : Std.I32,
                                  [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                  ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false) ∧
                            -- Branch 3b: ranks agree on file_size
                            (szEq = true →
                              (∀ s, sz s = sz r) ∧
                              -- Stage 4: v1_prefix_in_file
                              ∃ pin, v1_prefix_in_file (UScalar.cast .U64 (sz r)) = ok pin ∧
                                (pin = false →
                                  (∀ (pfx : Array Std.U8 96#usize) G E GR P,
                                    (v1FileOf pfx (native r).val.toNat G E GR P).catalog =
                                      .error (.malformed .header)) ∧
                                  ∃ wEnd : Fin k → Std.I32,
                                    (∀ s, phase_word false = ok (wEnd s)) ∧
                                    ∀ redEnd : Std.I32,
                                      [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                      ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false) ∧
                                (pin = true →
                                  -- Stage 5: read_at(0, 96): alloc + root_read_broadcast (alloc & read ok)
                                  ∃ wAllocPfx : Fin k → Std.I32,
                                    (∀ s, phase_word true = ok (wAllocPfx s)) ∧
                                    ∀ redAllocPfx : Std.I32,
                                      [redAllocPfx.val] = sem.allreduceMin (fun s => [(wAllocPfx s).val]) r →
                                      ∃ allocPfxOk, phase_passed redAllocPfx = ok allocPfxOk ∧ allocPfxOk = true ∧
                                      ∃ wReadPfx : Fin k → Std.I32,
                                        (∀ s, phase_word true = ok (wReadPfx s)) ∧
                                        ∀ redReadPfx : Std.I32,
                                          [redReadPfx.val] = sem.allreduceMin (fun s => [(wReadPfx s).val]) r →
                                          ∃ readPfxOk, phase_passed redReadPfx = ok readPfxOk ∧ readPfxOk = true ∧
                                          ∀ (pfxIn pfxOut : Fin k → Array Std.U8 96#usize),
                                            (∀ s, wireU8 (pfxOut s).to_slice =
                                              sem.bcast 0 (fun t => wireU8 (pfxIn t).to_slice) s) →
                                            -- Every rank now holds pfx = pfxIn 0
                                            (∀ s, pfxOut s = pfxIn 0) ∧
                                            -- Stage 6: v1_header_len on broadcast prefix
                                            ∃ fields m w s_com decl,
                                              read_v1_prefix_fields (pfxOut r) = ok fields ∧
                                              check_v1_magic_and_version (pfxOut r) = ok m ∧
                                              read_v1_commit_word (pfxOut r) = ok w ∧
                                              SchemaKernel.commit_state w = ok s_com ∧
                                              v1_declared_header_len fields.header_len
                                                (UScalar.cast .U64 (sz r)) = ok decl ∧
                                              ((catalogIdentityOf m s_com).bind (fun _ => declaredOf decl) ≠ .ok () →
                                                (∀ G E GR P,
                                                  (v1FileOf (pfxIn 0) (native r).val.toNat G E GR P).catalog =
                                                    (catalogIdentityOf m s_com).bind (fun _ => declaredOf decl)) ∧
                                                ∃ wEnd : Fin k → Std.I32,
                                                  (∀ s, phase_word false = ok (wEnd s)) ∧
                                                  ∀ redEnd : Std.I32,
                                                    [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                    ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false) ∧
                                              ((catalogIdentityOf m s_com).bind (fun _ => declaredOf decl) = .ok () →
                                                ∃ hl, decl = .Ok hl ∧ hl.val = fields.header_len.val ∧
                                                  96 ≤ hl.val ∧ hl.val ≤ 1024 * 1024 ∧ hl.val ≤ (sz r).val ∧
                                                  -- Stage 7: read_at(0, hl): alloc + root_read_broadcast
                                                  ∃ wAllocHdr : Fin k → Std.I32,
                                                    (∀ s, phase_word true = ok (wAllocHdr s)) ∧
                                                    ∀ redAllocHdr : Std.I32,
                                                      [redAllocHdr.val] = sem.allreduceMin (fun s => [(wAllocHdr s).val]) r →
                                                      ∃ allocHdrOk, phase_passed redAllocHdr = ok allocHdrOk ∧ allocHdrOk = true ∧
                                                      ∃ wReadHdr : Fin k → Std.I32,
                                                        (∀ s, phase_word true = ok (wReadHdr s)) ∧
                                                        ∀ redReadHdr : Std.I32,
                                                          [redReadHdr.val] = sem.allreduceMin (fun s => [(wReadHdr s).val]) r →
                                                          ∃ readHdrOk, phase_passed redReadHdr = ok readHdrOk ∧ readHdrOk = true ∧
                                                          ∀ (hdrIn hdrOut : Fin k → Slice Std.U8),
                                                            (∀ s, (hdrIn s).length = hl.val) →
                                                            (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                                            (∀ s, wireU8 (hdrOut s) =
                                                              sem.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                                            (∀ s, (hdrOut s).val = (hdrIn 0).val) ∧
                                                            -- Stage 8: decode_v1_catalog
                                                            ∃ a sw rw d,
                                                              SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
                                                              ScalarCodeKernel.scalar_width fields.type_code = ok sw ∧
                                                              FormatKernel.retired_scalar_width fields.type_code = ok rw ∧
                                                              v1_prefix_check fields a (widthU64 sw) (widthU64 rw) true = ok d ∧
                                                              (catalogCheckOf fields.type_code.val d ≠ .ok () →
                                                                (∀ G E GR P,
                                                                  (v1FileOf (pfxIn 0) (native r).val.toNat G E GR P).catalog =
                                                                    catalogCheckOf fields.type_code.val d) ∧
                                                                ∃ wEnd : Fin k → Std.I32,
                                                                  (∀ s, phase_word false = ok (wEnd s)) ∧
                                                                  ∀ redEnd : Std.I32,
                                                                    [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                                    ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false) ∧
                                                              (catalogCheckOf fields.type_code.val d = .ok () →
                                                                ∃ rs tl,
                                                                  check_v1_reserved (pfxOut r) = ok rs ∧
                                                                  check_payload_tail fields.payload_offset fields.payload_bytes
                                                                    (UScalar.cast .U64 (sz r)) = ok tl ∧
                                                                  ((rs && tl) = false →
                                                                    (∀ G E GR P,
                                                                      (v1FileOf (pfxIn 0) (native r).val.toNat G E GR P).catalog =
                                                                        .error (.malformed .tail)) ∧
                                                                    ∃ wEnd : Fin k → Std.I32,
                                                                      (∀ s, phase_word false = ok (wEnd s)) ∧
                                                                      ∀ redEnd : Std.I32,
                                                                        [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                                        ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false) ∧
                                                                  ((rs && tl) = true →
                                                                    ∀ (global extra grid perm : Slice Std.U64) (width : Std.Usize),
                                                                      global.val.map (·.val) = wordsAt (hdrOut r).val 96 fields.n.val →
                                                                      extra.val.map (·.val) = wordsAt (hdrOut r).val
                                                                        (96 + 8 * fields.n.val) fields.extra_rank.val →
                                                                      grid.val.map (·.val) = wordsAt (hdrOut r).val
                                                                        (96 + 8 * (fields.n.val + fields.extra_rank.val))
                                                                        fields.grid_rank.val →
                                                                      perm.val.map (·.val) = wordsAt (hdrOut r).val
                                                                        (96 + 8 * (fields.n.val + fields.extra_rank.val + fields.grid_rank.val))
                                                                        fields.n.val →
                                                                      width.val = fields.width.val →
                                                                      ∃ sh g p e ac,
                                                                        FormatKernel.valid_shape global = ok sh ∧
                                                                        SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
                                                                        FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
                                                                        FormatKernel.element_count_u64_two global extra = ok e ∧
                                                                        v1_catalog_arrays_check (Slice.len global) sh (isOverflow g)
                                                                          (isOk g) (sh && isOk g && p) e (UScalar.cast .U64 width)
                                                                          fields.payload_bytes = ok ac ∧
                                                                        catalogCheckOf fields.type_code.val ac =
                                                                          (v1FileOf (pfxIn 0) (native r).val.toNat
                                                                            (global.val.map (·.val)) (extra.val.map (·.val))
                                                                            (grid.val.map (·.val)) (perm.val.map (·.val))).catalog ∧
                                                                        -- Stage 9: with_catalog_file closing agreement
                                                                        ∃ wEnd : Fin k → Std.I32,
                                                                          (∀ s, phase_word (decide (catalogCheckOf fields.type_code.val ac = .ok ())) = ok (wEnd s)) ∧
                                                                          ∀ redEnd : Std.I32,
                                                                            [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                                            ∃ endOk, phase_passed redEnd = ok endOk ∧
                                                                              endOk = decide (catalogCheckOf fields.type_code.val ac = .ok ()) ∧
                                                                              finishCatalogResult
                                                                                (fun _ => CatalogAllocOutcome.ofCheck (catalogCheckOf fields.type_code.val ac))
                                                                                endOk r =
                                                                                CatalogAllocOutcome.ofCheck
                                                                                  (v1FileOf (pfxIn 0) (native r).val.toNat
                                                                                    (global.val.map (·.val)) (extra.val.map (·.val))
                                                                                    (grid.val.map (·.val)) (perm.val.map (·.val))).catalog)))))) := by
  have phaseConst : ∀ b : Bool, ∃ w : Fin k → Std.I32, (∀ s, phase_word b = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ okB = b := by
    intro b
    obtain ⟨w, hw, hrest⟩ := phase_step sem (fun _ : Fin k => b) r
    refine ⟨w, hw, fun red hred => ?_⟩
    obtain ⟨okB, hokB, hiff⟩ := hrest red hred
    have heq : okB = b := by
      cases b
      · rw [Bool.eq_false_iff]; intro ht; exact absurd (hiff.mp ht r) (by simp)
      · exact hiff.mpr (fun _ => rfl)
    exact ⟨okB, hokB, heq⟩
  obtain ⟨wGetSz, hwGetSz, hGetSz⟩ := phaseConst true
  refine ⟨wGetSz, hwGetSz, fun redGetSz hredGetSz => ?_⟩
  obtain ⟨getSzOk, hgetSzOk, hgetSzT⟩ := hGetSz redGetSz hredGetSz
  choose szOpt hszOpt hszMap using fun s => v1_catalog_size_eq (native s) (hnat s)
  refine ⟨getSzOk, hgetSzOk, hgetSzT, szOpt, hszOpt, ?_, ?_⟩
  · intro hallNone
    obtain ⟨o, ho, hnone, -⟩ := catalog_local_final (native r) (hnat r)
    rw [hszOpt r, ok.injEq] at ho; subst ho
    exact ⟨hnone (hallNone r), phaseConst false⟩
  · intro sz hszSome
    have hszVal : ∀ s, (sz s).val = (native s).val.toNat := fun s => by
      have hm := hszMap s
      rw [hszSome s] at hm
      simp only [Option.map_some] at hm
      by_cases hle : (native s).val.toNat ≤ Usize.max
      · rw [ite_eq_left hle] at hm; exact Option.some.inj hm
      · rw [ite_eq_right hle] at hm; cases hm
    refine ⟨hszVal, fun sizeBytes hsizeBytes lenSlice hlenSlice minLen maxLen hminLen hmaxLen => ?_⟩
    have hsbLen : ∀ s, (sizeBytes s).length = 8 := fun s => by
      have := congrArg List.length (hsizeBytes s)
      rw [toBytes_length] at this
      simpa [le64] using this
    obtain ⟨lenEq, hlenEq, hagree⟩ := agreeBytes_final sem sizeBytes r lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    have hlenEqT : lenEq = true := by
      cases hle : lenEq
      · exfalso
        have hveq := valuesEqual_final (K := 1) sem lenSlice (fun s => by
          have := congrArg List.length (hlenSlice s); rwa [AgreementProtocolRefinement.wireU64, List.length_map] at this)
          r minLen maxLen hminLen hmaxLen
        rw [hlenEq, ok.injEq] at hveq
        have hfalse : ¬ Agreement.valuesEqual (fun s (i : Fin 1) => ((lenSlice s).val[i.val]!).val) := by
          intro h; rw [decide_eq_true h, hle] at hveq; cases hveq
        apply hfalse
        rw [Agreement.valuesEqual_iff]
        intro s t; funext i; fin_cases i
        have hs := congrArg (fun l => l.getD 0 0) (hlenSlice s)
        have ht := congrArg (fun l => l.getD 0 0) (hlenSlice t)
        have hget : ∀ u : Fin k, (wireU64 (lenSlice u)).getD 0 0 = (((lenSlice u).val[0]!).val : ℤ) := fun u => by
          unfold wireU64
          rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
          cases (lenSlice u).val[0]? <;> rfl
        rw [hget s, hsbLen s] at hs
        rw [hget t, hsbLen t] at ht
        exact Int.ofNat.inj (hs.trans ht.symm)
      · rfl
    rw [hlenEqT] at hagree
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hagree
    obtain ⟨hsameLen, cnt, hcnt, hcntVal, hchunks, hallChunks⟩ := hagree
    have hcnt1 : cnt.val = 1 := by rw [hcntVal, hsbLen r]
    have h0lt : (0#usize).val < cnt.val := by rw [hcnt1]; decide
    obtain ⟨start, stop, hbnd, hstart, hstop, -, hchunk0⟩ := hchunks 0#usize h0lt (fun _ hj => by simp at hj)
    have hstart0 : start.val = 0 := by rw [hstart]; rfl
    have hstop8 : stop.val = 8 := by rw [hstop, hstart0, hsbLen r]; decide
    have htake : ∀ s, toBytes (sizeBytes s) = ((toBytes (sizeBytes s)).drop start.val).take (stop.val - start.val) := fun s => by
      rw [hstart0, hstop8, Nat.sub_zero, List.drop_zero, List.take_of_length_le (by rw [toBytes_length, hsbLen s])]
    refine ⟨lenEq, hlenEq, hlenEqT, cnt, hcnt, hcnt1, start, stop, hbnd, hstart0, hstop8,
      fun minB maxB hminB hmaxB => ?_⟩
    obtain ⟨szEq, hszEq, hszIff, hszFalse⟩ := hchunk0 sizeBytes htake minB maxB hminB hmaxB
    refine ⟨szEq, hszEq, ?_, ?_⟩
    · intro hf
      exact ⟨hszFalse hf, phaseConst false⟩
    · intro ht
      have hagreeAll : Agreement.agreeBytes (fun s => toBytes (sizeBytes s)) r = .ok () := by
        apply hallChunks
        intro c hc
        have hc0 : c = 0 := by omega
        subst hc0
        exact hszIff.mp ht
      have hszEqAll : ∀ s, sz s = sz r := fun s => by
        have hbyte : ∀ i : Fin 8, (toBytes (sizeBytes s))[i.val]! = (toBytes (sizeBytes r))[i.val]! := by
          intro i
          have hilt : i.val < min 512 ((sizeBytes r).length - (0#usize).val * 512) := by
            rw [hsbLen r]; change i.val < min 512 (8 - 0 * 512); omega
          have hci := hszIff.mp ht i.val hilt
          have h0 : (0#usize).val * 512 + i.val = i.val := by simp
          simp only [h0] at hci
          have hle_s : (univ.inf' univ_nonempty fun x => (List.getD (toBytes (sizeBytes x)) i.val 0).toNat) ≤
              ((toBytes (sizeBytes s)).getD i.val 0).toNat := Finset.inf'_le _ (Finset.mem_univ s)
          have hge_s : ((toBytes (sizeBytes s)).getD i.val 0).toNat ≤
              univ.sup' univ_nonempty fun x => (List.getD (toBytes (sizeBytes x)) i.val 0).toNat :=
            Finset.le_sup' (fun x => (List.getD (toBytes (sizeBytes x)) i.val 0).toNat) (Finset.mem_univ s)
          have hle_r : (univ.inf' univ_nonempty fun x => (List.getD (toBytes (sizeBytes x)) i.val 0).toNat) ≤
              ((toBytes (sizeBytes r)).getD i.val 0).toNat := Finset.inf'_le _ (Finset.mem_univ r)
          have hge_r : ((toBytes (sizeBytes r)).getD i.val 0).toNat ≤
              univ.sup' univ_nonempty fun x => (List.getD (toBytes (sizeBytes x)) i.val 0).toNat :=
            Finset.le_sup' (fun x => (List.getD (toBytes (sizeBytes x)) i.val 0).toNat) (Finset.mem_univ r)
          have heqNat : ((toBytes (sizeBytes s)).getD i.val 0).toNat =
              ((toBytes (sizeBytes r)).getD i.val 0).toNat := by omega
          have heqU8 := UInt8.toNat_inj.mp heqNat
          rw [List.getElem!_eq_getElem?_getD, List.getElem!_eq_getElem?_getD]
          rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD] at heqU8
          exact heqU8
        have hlist : toBytes (sizeBytes s) = toBytes (sizeBytes r) := by
          apply List.ext_getElem (by rw [toBytes_length, toBytes_length, hsbLen s, hsbLen r])
          intro i hi1 hi2
          have := hbyte ⟨i, by rw [toBytes_length, hsbLen s] at hi1; exact hi1⟩
          simpa [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using this
        rw [hsizeBytes s, hsizeBytes r] at hlist
        have hlt : ∀ u : Fin k, (sz u).val < 2 ^ 64 := fun u => by
          have := usize_val_le_max (sz u); have := usize_max_le; omega
        exact UScalar.eq_of_val_eq (le64_inj (hlt s) (hlt r) hlist)
      obtain ⟨o, ho, -, hsome⟩ := catalog_local_final (native r) (hnat r)
      rw [hszOpt r, ok.injEq] at ho; subst ho
      obtain ⟨-, pin, hpin, hpinF, hpinT⟩ := hsome (sz r) (hszSome r)
      refine ⟨hszEqAll, pin, hpin, fun hpf => ⟨hpinF hpf, phaseConst false⟩, fun hpt => ?_⟩
      obtain ⟨wAP, hwAP, hAP⟩ := phaseConst true
      refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
      obtain ⟨apOk, hapOk, hapT⟩ := hAP redAP hredAP
      obtain ⟨wRP, hwRP, hRP⟩ := phaseConst true
      refine ⟨apOk, hapOk, hapT, wRP, hwRP, fun redRP hredRP => ?_⟩
      obtain ⟨rpOk, hrpOk, hrpT⟩ := hRP redRP hredRP
      refine ⟨rpOk, hrpOk, hrpT, fun pfxIn pfxOut hbpfx => ?_⟩
      have hpfxEq := bcast_array96_eq sem 0 pfxIn pfxOut hbpfx
      obtain ⟨fields, m, w, s_com, decl, hrf, hm, hw, hs_com, hdecl, -, hdeclErr, hdeclOk⟩ :=
        hpinT hpt (pfxIn 0)
      refine ⟨hpfxEq, fields, m, w, s_com, decl, by rw [hpfxEq r]; exact hrf,
        by rw [hpfxEq r]; exact hm, by rw [hpfxEq r]; exact hw, hs_com, hdecl,
        fun hne => ⟨hdeclErr hne, phaseConst false⟩, fun hok => ?_⟩
      obtain ⟨hl, hhlEq, hhlVal, hhl96, hhlMax, hhlSz, hrestHdr⟩ := hdeclOk hok
      obtain ⟨wAH, hwAH, hAH⟩ := phaseConst true
      refine ⟨hl, hhlEq, hhlVal, hhl96, hhlMax, hhlSz, wAH, hwAH, fun redAH hredAH => ?_⟩
      obtain ⟨ahOk, hahOk, hahT⟩ := hAH redAH hredAH
      obtain ⟨wRH, hwRH, hRH⟩ := phaseConst true
      refine ⟨ahOk, hahOk, hahT, wRH, hwRH, fun redRH hredRH => ?_⟩
      obtain ⟨rhOk, hrhOk, hrhT⟩ := hRH redRH hredRH
      refine ⟨rhOk, hrhOk, hrhT, fun hdrIn hdrOut hhdrLen hhdrTake hbhdr => ?_⟩
      have hhdrEq := bcast_slice_val_eq sem 0 hl.val hdrIn hdrOut hhdrLen hbhdr
      obtain ⟨a, sw, rw_, d, ha, hsw, hrw, hd, hdErr, hdOk⟩ :=
        hrestHdr (hdrIn 0).val (hhdrLen 0) hhdrTake
      refine ⟨hhdrEq, a, sw, rw_, d, ha, hsw, hrw, hd,
        fun hne => ⟨hdErr hne, phaseConst false⟩, fun hok2 => ?_⟩
      obtain ⟨-, -, -, -, rs, tl, hrs, htl, hrtF, hrtT⟩ := hdOk hok2
      refine ⟨rs, tl, by rw [hpfxEq r]; exact hrs, htl,
        fun hrf' => ⟨hrtF hrf', phaseConst false⟩, fun hrt' => ?_⟩
      intro global extra grid perm width hgl hex hgr hpm hwd
      rw [hhdrEq r] at hgl hex hgr hpm
      obtain ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq⟩ :=
        hrtT hrt' global extra grid perm width hgl hex hgr hpm hwd
      refine ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq, ?_⟩
      obtain ⟨wEnd, hwEnd, hEnd⟩ := phaseConst (decide (catalogCheckOf fields.type_code.val ac = .ok ()))
      refine ⟨wEnd, hwEnd, fun redEnd hredEnd => ?_⟩
      obtain ⟨endOk, hendOk, hendEq⟩ := hEnd redEnd hredEnd
      refine ⟨endOk, hendOk, hendEq, ?_⟩
      rw [hendEq, finishCatalogResult_uniform, hceq]

/-! ## 4. `V1File.catalog` allocation-failure refinement (Row 3, F19) -/

/-- **`HeaderDecisions.V1File.catalog`** (`rust`, `result`, `alloc-failure`):
Refines all four heap-allocation failure gates of `catalog::read_mpi_catalog` inside
`with_catalog_file` under `MpiSemantics` (with native file reads succeeding):
1. Prefix buffer reservation in `read_at(0, 96)` (`reserve_agreed_with` -> `agree_phase`):
   if any rank fails `try_reserve_exact(96)`, EVERY rank returns
   `CatalogError::Io(CollectivePrecondition("catalog metadata allocation"))`.
2. Full-header buffer reservation in `read_at(0, hl)` (`reserve_agreed_with` -> `agree_phase`),
   reached only after `v1_header_len` accepts: if any rank fails `try_reserve_exact(hl)`, EVERY
   rank returns `CatalogError::Io(CollectivePrecondition("catalog metadata allocation"))`.
3. `Header::decode_inner`'s four `read_vec` reservations (`global`: `n*8`, `extra`: `er*8`,
   `writer_grid`: `gr*8`, `writer_permutation`: `n*8`), reached only after `v1_prefix_check`,
   `check_v1_reserved` and `check_payload_tail` accept: a failing rank returns
   `CatalogError::Io(AllocationFailed { requested })` for its first failing vector.
4. `decode_v1_catalog`'s `provenance` reservation (`(gr + n) * 8` bytes), reached only after
   `validate_catalog_arrays` (`v1_catalog_arrays_check`, matching `V1File.catalog`) accepts:
   a failing rank returns `CatalogError::Io(AllocationFailed { requested: (gr + n) * 8 })`.
5. `with_catalog_file`'s closing `agree(c, r.is_ok(), "catalog result validation")` converts any
   rank whose local body returned `Ok` into `CollectivePrecondition("catalog result validation")`
   when any peer failed a `read_vec` or `provenance` reservation, while preserving every failing
   rank's own error (`AllocationFailed` or `V1File.catalog` error). -/
theorem catalog_alloc_failure_final (sem : MpiSemantics k) (native : Fin k → Std.I64)
    (hnat : ∀ s, 0 ≤ (native s).val) (r : Fin k) :
    ∃ szOpt : Fin k → Option Std.Usize,
      (∀ s, v1_catalog_size (native s) = ok (szOpt s)) ∧
      ∀ sz : Fin k → Std.Usize, (∀ s, szOpt s = some (sz s)) →
      (∀ s, sz s = sz r) →
      ∃ pin, v1_prefix_in_file (UScalar.cast .U64 (sz r)) = ok pin ∧
        (pin = true →
          -- Allocation gate 1: read_at(0, 96) reserve_agreed_with
          ∀ allocPrefix : Fin k → Bool,
            ∃ wAP : Fin k → Std.I32,
              (∀ s, phase_word (allocPrefix s) = ok (wAP s)) ∧
              ∀ redAP : Std.I32,
                [redAP.val] = sem.allreduceMin (fun s => [(wAP s).val]) r →
                ∃ apOk, phase_passed redAP = ok apOk ∧
                  (apOk = true ↔ ∀ s, allocPrefix s = true) ∧
                  -- Gate 1 failure: every rank returns CollectivePrecondition("catalog metadata allocation")
                  (apOk = false →
                    (∃ s, allocPrefix s = false) ∧
                    ∃ wEnd : Fin k → Std.I32,
                      (∀ s, phase_word false = ok (wEnd s)) ∧
                      ∀ redEnd : Std.I32,
                        [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                        ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                        finishCatalogResult (fun _ => .allocMetaPrecondition) endOk r =
                          .allocMetaPrecondition) ∧
                  -- Gate 1 passed -> prefix read/broadcast and v1_header_len
                  (apOk = true →
                    ∀ (pfxIn pfxOut : Fin k → Array Std.U8 96#usize),
                      (∀ s, wireU8 (pfxOut s).to_slice =
                        sem.bcast 0 (fun t => wireU8 (pfxIn t).to_slice) s) →
                      ∃ fields m w s_com decl,
                        read_v1_prefix_fields (pfxOut r) = ok fields ∧
                        check_v1_magic_and_version (pfxOut r) = ok m ∧
                        read_v1_commit_word (pfxOut r) = ok w ∧
                        SchemaKernel.commit_state w = ok s_com ∧
                        v1_declared_header_len fields.header_len
                          (UScalar.cast .U64 (sz r)) = ok decl ∧
                        ((catalogIdentityOf m s_com).bind (fun _ => declaredOf decl) = .ok () →
                          ∃ hl, decl = .Ok hl ∧ hl.val = fields.header_len.val ∧
                            96 ≤ hl.val ∧ hl.val ≤ 1024 * 1024 ∧ hl.val ≤ (sz r).val ∧
                            -- Allocation gate 2: read_at(0, hl) reserve_agreed_with
                            ∀ allocHeader : Fin k → Bool,
                              ∃ wAH : Fin k → Std.I32,
                                (∀ s, phase_word (allocHeader s) = ok (wAH s)) ∧
                                ∀ redAH : Std.I32,
                                  [redAH.val] = sem.allreduceMin (fun s => [(wAH s).val]) r →
                                  ∃ ahOk, phase_passed redAH = ok ahOk ∧
                                    (ahOk = true ↔ ∀ s, allocHeader s = true) ∧
                                    -- Gate 2 failure: every rank returns CollectivePrecondition("catalog metadata allocation")
                                    (ahOk = false →
                                      (∃ s, allocHeader s = false) ∧
                                      ∃ wEnd : Fin k → Std.I32,
                                        (∀ s, phase_word false = ok (wEnd s)) ∧
                                        ∀ redEnd : Std.I32,
                                          [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                          ∃ endOk, phase_passed redEnd = ok endOk ∧ endOk = false ∧
                                          finishCatalogResult (fun _ => .allocMetaPrecondition) endOk r =
                                            .allocMetaPrecondition) ∧
                                    -- Gate 2 passed -> full header read/broadcast and decode_v1_catalog
                                    (ahOk = true →
                                      ∀ (hdrIn hdrOut : Fin k → Slice Std.U8),
                                        (∀ s, (hdrIn s).length = hl.val) →
                                        (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                        (∀ s, wireU8 (hdrOut s) =
                                          sem.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                        ∃ a sw rw d,
                                          SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
                                          ScalarCodeKernel.scalar_width fields.type_code = ok sw ∧
                                          FormatKernel.retired_scalar_width fields.type_code = ok rw ∧
                                          v1_prefix_check fields a (widthU64 sw) (widthU64 rw) true = ok d ∧
                                          (catalogCheckOf fields.type_code.val d = .ok () →
                                            ∃ rs tl,
                                              check_v1_reserved (pfxOut r) = ok rs ∧
                                              check_payload_tail fields.payload_offset fields.payload_bytes
                                                (UScalar.cast .U64 (sz r)) = ok tl ∧
                                              ((rs && tl) = true →
                                                ∀ (global extra grid perm : Slice Std.U64) (width : Std.Usize),
                                                  global.val.map (·.val) = wordsAt (hdrOut r).val 96 fields.n.val →
                                                  extra.val.map (·.val) = wordsAt (hdrOut r).val
                                                    (96 + 8 * fields.n.val) fields.extra_rank.val →
                                                  grid.val.map (·.val) = wordsAt (hdrOut r).val
                                                    (96 + 8 * (fields.n.val + fields.extra_rank.val))
                                                    fields.grid_rank.val →
                                                  perm.val.map (·.val) = wordsAt (hdrOut r).val
                                                    (96 + 8 * (fields.n.val + fields.extra_rank.val + fields.grid_rank.val))
                                                    fields.n.val →
                                                  width.val = fields.width.val →
                                                  ∃ sh g p e ac,
                                                    FormatKernel.valid_shape global = ok sh ∧
                                                    SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
                                                    FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
                                                    FormatKernel.element_count_u64_two global extra = ok e ∧
                                                    v1_catalog_arrays_check (Slice.len global) sh (isOverflow g)
                                                      (isOk g) (sh && isOk g && p) e (UScalar.cast .U64 width)
                                                      fields.payload_bytes = ok ac ∧
                                                    catalogCheckOf fields.type_code.val ac =
                                                      (v1FileOf (pfxIn 0) (native r).val.toNat
                                                        (global.val.map (·.val)) (extra.val.map (·.val))
                                                        (grid.val.map (·.val)) (perm.val.map (·.val))).catalog ∧
                                                    -- Allocation gates 3 & 4: read_vec × 4 and provenance, then closing agreement
                                                    ∀ allocG allocE allocGr allocP allocProv : Fin k → Bool,
                                                      let catRes := (v1FileOf (pfxIn 0) (native r).val.toNat
                                                        (global.val.map (·.val)) (extra.val.map (·.val))
                                                        (grid.val.map (·.val)) (perm.val.map (·.val))).catalog
                                                      let localOut : Fin k → CatalogAllocOutcome := fun s =>
                                                        decodeAllocLocal fields.n.val fields.extra_rank.val
                                                          fields.grid_rank.val (allocG s) (allocE s)
                                                          (allocGr s) (allocP s) (allocProv s)
                                                          (catalogCheckOf fields.type_code.val ac)
                                                      ∃ wEnd : Fin k → Std.I32,
                                                        (∀ s, phase_word (decide (localOut s = .ok)) = ok (wEnd s)) ∧
                                                        ∀ redEnd : Std.I32,
                                                          [redEnd.val] = sem.allreduceMin (fun s => [(wEnd s).val]) r →
                                                          ∃ endOk, phase_passed redEnd = ok endOk ∧
                                                            (endOk = true ↔
                                                              catRes = .ok () ∧
                                                              ∀ s, allocG s = true ∧ allocE s = true ∧
                                                                allocGr s = true ∧ allocP s = true ∧
                                                                allocProv s = true) ∧
                                                            (finishCatalogResult localOut endOk r =
                                                              if !allocG r then .allocFailed (fields.n.val * 8)
                                                              else if !allocE r then .allocFailed (fields.extra_rank.val * 8)
                                                              else if !allocGr r then .allocFailed (fields.grid_rank.val * 8)
                                                              else if !allocP r then .allocFailed (fields.n.val * 8)
                                                              else match catRes with
                                                                | .error err => .checkErr err
                                                                | .ok () =>
                                                                  if !allocProv r then
                                                                    .allocFailed ((fields.grid_rank.val + fields.n.val) * 8)
                                                                  else if endOk then .ok
                                                                  else .resultValidationPrecondition))))))) := by
  have phaseFalse : ∃ w : Fin k → Std.I32, (∀ s, phase_word false = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ okB = false ∧
          finishCatalogResult (fun _ => .allocMetaPrecondition) okB r = .allocMetaPrecondition := by
    obtain ⟨w, hw, hrest⟩ := phase_step sem (fun _ : Fin k => false) r
    refine ⟨w, hw, fun red hred => ?_⟩
    obtain ⟨okB, hokB, hiff⟩ := hrest red hred
    have hf : okB = false := Bool.eq_false_iff.mpr fun ht => absurd (hiff.mp ht r) (by simp)
    exact ⟨okB, hokB, hf, rfl⟩
  choose szOpt hszOpt _ using fun s => v1_catalog_size_eq (native s) (hnat s)
  refine ⟨szOpt, hszOpt, fun sz hszSome _ => ?_⟩
  obtain ⟨o, ho, -, hsome⟩ := catalog_local_final (native r) (hnat r)
  rw [hszOpt r, ok.injEq] at ho; subst ho
  obtain ⟨-, pin, hpin, -, hpinT⟩ := hsome (sz r) (hszSome r)
  refine ⟨pin, hpin, fun hpt allocPrefix => ?_⟩
  obtain ⟨wAP, hwAP, hAP⟩ := phase_step sem allocPrefix r
  refine ⟨wAP, hwAP, fun redAP hredAP => ?_⟩
  obtain ⟨apOk, hapOk, hapIff⟩ := hAP redAP hredAP
  refine ⟨apOk, hapOk, hapIff, fun hapF => ?_, fun hapT => ?_⟩
  · refine ⟨?_, phaseFalse⟩
    by_contra hno
    have hall : ∀ s, allocPrefix s = true := fun s =>
      Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
    have := hapIff.mpr hall
    rw [hapF] at this; cases this
  · intro pfxIn pfxOut hbpfx
    have hpfxEq := bcast_array96_eq sem 0 pfxIn pfxOut hbpfx
    obtain ⟨fields, m, w, s_com, decl, hrf, hm, hw, hs_com, hdecl, -, -, hdeclOk⟩ :=
      hpinT hpt (pfxIn 0)
    refine ⟨fields, m, w, s_com, decl, by rw [hpfxEq r]; exact hrf,
      by rw [hpfxEq r]; exact hm, by rw [hpfxEq r]; exact hw, hs_com, hdecl, fun hok => ?_⟩
    obtain ⟨hl, hhlEq, hhlVal, hhl96, hhlMax, hhlSz, hrestHdr⟩ := hdeclOk hok
    refine ⟨hl, hhlEq, hhlVal, hhl96, hhlMax, hhlSz, fun allocHeader => ?_⟩
    obtain ⟨wAH, hwAH, hAH⟩ := phase_step sem allocHeader r
    refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
    obtain ⟨ahOk, hahOk, hahIff⟩ := hAH redAH hredAH
    refine ⟨ahOk, hahOk, hahIff, fun hahF => ?_, fun hahT => ?_⟩
    · refine ⟨?_, phaseFalse⟩
      by_contra hno
      have hall : ∀ s, allocHeader s = true := fun s =>
        Bool.eq_true_of_not_eq_false fun hf => hno ⟨s, hf⟩
      have := hahIff.mpr hall
      rw [hahF] at this; cases this
    · intro hdrIn hdrOut hhdrLen hhdrTake hbhdr
      have hhdrEq := bcast_slice_val_eq sem 0 hl.val hdrIn hdrOut hhdrLen hbhdr
      obtain ⟨a, sw, rw_, d, ha, hsw, hrw, hd, -, hdOk⟩ :=
        hrestHdr (hdrIn 0).val (hhdrLen 0) hhdrTake
      refine ⟨a, sw, rw_, d, ha, hsw, hrw, hd, fun hok2 => ?_⟩
      obtain ⟨-, -, -, -, rs, tl, hrs, htl, -, hrtT⟩ := hdOk hok2
      refine ⟨rs, tl, by rw [hpfxEq r]; exact hrs, htl, fun hrt' => ?_⟩
      intro global extra grid perm width hgl hex hgr hpm hwd
      rw [hhdrEq r] at hgl hex hgr hpm
      obtain ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq⟩ :=
        hrtT hrt' global extra grid perm width hgl hex hgr hpm hwd
      refine ⟨sh, g, p, e, ac, hsh, hgr', hp, he', hac, hceq,
        fun allocG allocE allocGr allocP allocProv => ?_⟩
      dsimp only
      set localOut : Fin k → CatalogAllocOutcome := fun s =>
        decodeAllocLocal fields.n.val fields.extra_rank.val fields.grid_rank.val
          (allocG s) (allocE s) (allocGr s) (allocP s) (allocProv s)
          (catalogCheckOf fields.type_code.val ac)
      obtain ⟨wEnd, hwEnd, hEnd⟩ := phase_step sem (fun s => decide (localOut s = .ok)) r
      refine ⟨wEnd, hwEnd, fun redEnd hredEnd => ?_⟩
      obtain ⟨endOk, hendOk, hendIff⟩ := hEnd redEnd hredEnd
      refine ⟨endOk, hendOk, ?_, ?_⟩
      · rw [hendIff]
        constructor
        · intro hall
          have hr' := (decodeAllocLocal_eq_ok_iff _ _ _ _ _ _ _ _ _).mp (of_decide_eq_true (hall r))
          refine ⟨hceq ▸ hr'.2.2.2.2.2, fun s => ?_⟩
          have hs' := (decodeAllocLocal_eq_ok_iff _ _ _ _ _ _ _ _ _).mp (of_decide_eq_true (hall s))
          exact ⟨hs'.1, hs'.2.1, hs'.2.2.1, hs'.2.2.2.1, hs'.2.2.2.2.1⟩
        · rintro ⟨hcat, hall⟩ s
          obtain ⟨h1, h2, h3, h4, h5⟩ := hall s
          exact decide_eq_true ((decodeAllocLocal_eq_ok_iff _ _ _ _ _ _ _ _ _).mpr
            ⟨h1, h2, h3, h4, h5, hceq.symm ▸ hcat⟩)
      · unfold finishCatalogResult
        dsimp only [localOut]
        rw [hceq]
        generalize (v1FileOf (pfxIn 0) (native r).val.toNat (global.val.map (·.val))
          (extra.val.map (·.val)) (grid.val.map (·.val)) (perm.val.map (·.val))).catalog = catRes
        unfold decodeAllocLocal
        cases allocG r <;> cases allocE r <;> cases allocGr r <;> cases allocP r <;>
          cases catRes <;> cases allocProv r <;> cases endOk <;> rfl

/-! ## 5. `V1File.read` composed (`mpi_io::read_mpi_inner`, Row 6) -/

/-- Native/collective phase identifiers of `mpi_io::read_mpi_inner`'s header stages. -/
inductive V1ReadPhase where
  | fileSize
  | prefixRead
  | prefixBcast
  | headerAlloc
  | headerRead
  | headerBcast
  | headerMeta
  deriving DecidableEq

/-- Exact runtime outcome of `mpi_io::read_mpi_inner` from `agreed_u64_file_size` through the
`header metadata validation` agreement, modeling every `V1File.read` decision, native file-size /
read / broadcast failure, and heap-allocation failure (`reserve_agreed` header buffer and
`decode_inner::read_vec` × 4). -/
inductive V1ReadMetaOutcome where
  | ok
  | checkErr (err : HeaderError)
  | fileSizeInvalid
  | bcastMpiError (completeHeader : Bool)
  | allocFailed (requested : ℕ)
  | precondition (phase : V1ReadPhase)
  deriving DecidableEq

/-- Lift a `Check` (`V1File.read`) directly into `V1ReadMetaOutcome`. -/
def V1ReadMetaOutcome.ofCheck : Check → V1ReadMetaOutcome
  | .ok () => .ok
  | .error e => .checkErr e

/-- Local result of `Header::decode_inner(&full_header, None).and_then(validate_arrays,
matches_view, check_payload_extent)` after `check_v1_reserved` has accepted: four `read_vec`
reservations, then the array/view/tail checks (`checkRes`). -/
def readMetaLocal (n er gr : ℕ) (allocG allocE allocGr allocP : Bool) (checkRes : Check) :
    V1ReadMetaOutcome :=
  if !allocG then .allocFailed (n * 8)
  else if !allocE then .allocFailed (er * 8)
  else if !allocGr then .allocFailed (gr * 8)
  else if !allocP then .allocFailed (n * 8)
  else V1ReadMetaOutcome.ofCheck checkRes

private lemma readMetaLocal_eq_ok_iff (n er gr : ℕ) (aG aE aGr aP : Bool) (c : Check) :
    readMetaLocal n er gr aG aE aGr aP c = .ok ↔
      aG = true ∧ aE = true ∧ aGr = true ∧ aP = true ∧ c = .ok () := by
  unfold readMetaLocal V1ReadMetaOutcome.ofCheck
  cases aG <;> cases aE <;> cases aGr <;> cases aP <;> cases c <;> simp

/-- `agree_local` around the metadata validation closure: on failure, each rank returns its own
local error if it failed, else `CollectivePrecondition("header metadata validation")`. -/
def agreeMetaResult (localRes : Fin k → V1ReadMetaOutcome) (allOk : Bool) (r : Fin k) :
    V1ReadMetaOutcome :=
  match localRes r with
  | .ok => if allOk then .ok else .precondition .headerMeta
  | e => e

/-- **`HeaderDecisions.V1File.read`** (`proto`, `composed`, `domain=all`):
Composes `mpi_io::read_mpi_inner` from `agreed_u64_file_size` through `header metadata validation`
under `MpiSemantics`:
1. `agreed_u64_file_size`: `agree_phase` on `(nativeSize s).isSome` (`phase_word`, `allreduceMin`,
   `phase_passed`), then `agree_file_size_value` (`agree_values` -> `values_equal_u64` over
   `allreduceMin`/`allreduceMax`). Failing ranks get `InvalidFile("file size")` while peers get
   `CollectivePrecondition("MPI-IO file size")`; unequal sizes yield `InvalidFile` on every rank.
2. `v1_prefix_in_file fs`: rejects `<96B` files with `InvalidFile` = `V1File.read`.
3. `root_read_broadcast` (96B prefix): `agree_phase` on `prefixReadOk`, then checked broadcast
   `agree_phase` on `prefixBcastOk` + `MpiSemantics.bcast 0` delivering identical `pfx` to every rank.
4. `agree_local` around `Header::parse_prefix(&prefix, false)`: every rank runs
   `read_v1_prefix_fields`, `check_v1_magic_and_version`, `read_v1_commit_word`, `commit_state`,
   `combined_rank_in_range`, `scalar_width`, `retired_scalar_width`, `v1_prefix_check(..., false)`
   on identical `pfx`, followed by `agree_phase`; rejection returns `V1File.read` on every rank.
5. `v1_header_in_file fields.header_len fs`: rejects truncated headers with `InvalidFile` = `V1File.read`.
6. `reserve_agreed` (`header allocation`): `agree_phase` on `allocHdrOk`; failing ranks return
   `AllocationFailed { requested: header_len }`, peers return `CollectivePrecondition("header allocation")`.
7. `root_read_broadcast` (`header_len` bytes): `agree_phase` on `hdrReadOk`, then checked broadcast
   `agree_phase` on `hdrBcastOk` + `MpiSemantics.bcast 0` delivering identical `hdr` to every rank.
8. `agree_local` around `decode_inner -> validate_arrays -> matches_view -> check_payload_extent`:
   `check_v1_reserved` runs before any `read_vec` allocation; after it passes, each rank runs the
   four `read_vec` reservations and `valid_shape`, `check_writer_grid`, `is_permutation`,
   `element_count_u64_two`, `v1_arrays_check`, `same_extents`, `v1_view_check`, `check_payload_tail`,
   then `agree_phase`. When all four `read_vec` reservations succeed on all ranks, every rank
   returns exact `V1File.read`; when any rank fails a reservation, failing ranks return
   `AllocationFailed { requested }` and peers whose local checks succeeded return
   `CollectivePrecondition("header metadata validation")`. -/
theorem read_composed_final (sem : MpiSemantics k) (nativeSize : Fin k → Option Std.U64)
    (vglobal vextra : Slice Std.Usize) (vcode : Std.U64) (vwidth : Std.Usize) (r : Fin k) :
    -- Stage 1a: agreed_u64_file_size -> agree_phase on nativeSize.isSome
    ∃ wSz : Fin k → Std.I32,
      (∀ s, phase_word (nativeSize s).isSome = ok (wSz s)) ∧
      ∀ redSz : Std.I32,
        [redSz.val] = sem.allreduceMin (fun s => [(wSz s).val]) r →
        ∃ szOk, phase_passed redSz = ok szOk ∧
          (szOk = true ↔ ∀ s, (nativeSize s).isSome = true) ∧
          (szOk = false →
            (if (nativeSize r).isSome then V1ReadMetaOutcome.precondition .fileSize
             else .fileSizeInvalid) =
              match nativeSize r with
              | some _ => .precondition .fileSize
              | none => .fileSizeInvalid) ∧
          (szOk = true →
            ∀ fs : Fin k → Std.U64, (∀ s, nativeSize s = some (fs s)) →
            -- Stage 1b: agree_file_size_value (agree_values on 1 u64)
            ∀ fsSlice : Fin k → Slice Std.U64,
              (∀ s, wireU64 (fsSlice s) = [((fs s).val : ℤ)]) →
              ∀ minFs maxFs : Slice Std.U64,
                wireU64 minFs = sem.allreduceMin (fun s => wireU64 (fsSlice s)) r →
                wireU64 maxFs = sem.allreduceMax (fun s => wireU64 (fsSlice s)) r →
                ∃ fsEq, values_equal_u64 minFs maxFs = ok fsEq ∧
                  (fsEq = true ↔ ∀ s, fs s = fs r) ∧
                  -- Stage 2: v1_prefix_in_file
                  (fsEq = true →
                    ∃ pin, v1_prefix_in_file (fs r) = ok pin ∧
                      (pin = false → ∀ (pfx : Array Std.U8 96#usize) G E GR P,
                        (v1FileOf pfx (fs r).val G E GR P).read
                          ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩ =
                            .error (.failed .invalidFile)) ∧
                      (pin = true →
                        -- Stage 3: root_read_broadcast (96B prefix, checked bcast)
                        ∀ pfxReadOk : Fin k → Bool,
                          ∃ wPR : Fin k → Std.I32,
                            (∀ s, phase_word (pfxReadOk s) = ok (wPR s)) ∧
                            ∀ redPR : Std.I32,
                              [redPR.val] = sem.allreduceMin (fun s => [(wPR s).val]) r →
                              ∃ prOk, phase_passed redPR = ok prOk ∧
                                (prOk = true ↔ ∀ s, pfxReadOk s = true) ∧
                                (prOk = true →
                                  ∀ pfxBcastOk : Fin k → Bool,
                                    ∃ wPB : Fin k → Std.I32,
                                      (∀ s, phase_word (pfxBcastOk s) = ok (wPB s)) ∧
                                      ∀ redPB : Std.I32,
                                        [redPB.val] = sem.allreduceMin (fun s => [(wPB s).val]) r →
                                        ∃ pbOk, phase_passed redPB = ok pbOk ∧
                                          (pbOk = true ↔ ∀ s, pfxBcastOk s = true) ∧
                                          (pbOk = false →
                                            (if pfxBcastOk r then V1ReadMetaOutcome.precondition .prefixBcast
                                             else .bcastMpiError false) =
                                              if pfxBcastOk r then .precondition .prefixBcast
                                              else .bcastMpiError false) ∧
                                          (pbOk = true →
                                            ∀ (pfxIn pfxOut : Fin k → Array Std.U8 96#usize),
                                              (∀ s, wireU8 (pfxOut s).to_slice =
                                                sem.bcast 0 (fun t => wireU8 (pfxIn t).to_slice) s) →
                                              (∀ s, pfxOut s = pfxIn 0) ∧
                                              -- Stage 4: agree_local(Header::parse_prefix(&prefix, false))
                                              ∃ fields m w s_com a sw rw d,
                                                read_v1_prefix_fields (pfxOut r) = ok fields ∧
                                                check_v1_magic_and_version (pfxOut r) = ok m ∧
                                                read_v1_commit_word (pfxOut r) = ok w ∧
                                                SchemaKernel.commit_state w = ok s_com ∧
                                                SchemaKernel.combined_rank_in_range fields.n fields.extra_rank = ok a ∧
                                                ScalarCodeKernel.scalar_width fields.type_code = ok sw ∧
                                                FormatKernel.retired_scalar_width fields.type_code = ok rw ∧
                                                v1_prefix_check fields a (widthU64 sw) (widthU64 rw) false = ok d ∧
                                                let parseRes := (identityOf m s_com).bind
                                                  (fun _ => checkOf fields.type_code.val d)
                                                ∃ wPP : Fin k → Std.I32,
                                                  (∀ s, phase_word (decide (parseRes = .ok ())) = ok (wPP s)) ∧
                                                  ∀ redPP : Std.I32,
                                                    [redPP.val] = sem.allreduceMin (fun s => [(wPP s).val]) r →
                                                    ∃ ppOk, phase_passed redPP = ok ppOk ∧
                                                      ppOk = decide (parseRes = .ok ()) ∧
                                                      (ppOk = false → ∀ G E GR P,
                                                        (v1FileOf (pfxIn 0) (fs r).val G E GR P).read
                                                          ⟨vglobal.val.map (·.val), vextra.val.map (·.val),
                                                            vcode.val, vwidth.val⟩ = parseRes) ∧
                                                      (ppOk = true →
                                                        96 ≤ fields.header_len.val ∧
                                                        fields.header_len.val ≤ 1024 * 1024 ∧
                                                        fields.header_len.val ≤ Usize.max ∧
                                                        -- Stage 5: v1_header_in_file
                                                        ∃ hi, v1_header_in_file fields.header_len (fs r) = ok hi ∧
                                                          (hi = false → ∀ G E GR P,
                                                            (v1FileOf (pfxIn 0) (fs r).val G E GR P).read
                                                              ⟨vglobal.val.map (·.val), vextra.val.map (·.val),
                                                                vcode.val, vwidth.val⟩ = .error (.failed .invalidFile)) ∧
                                                          (hi = true →
                                                            -- Stage 6: reserve_agreed(header_len, "header allocation")
                                                            ∀ allocHdrOk : Fin k → Bool,
                                                              ∃ wAH : Fin k → Std.I32,
                                                                (∀ s, phase_word (allocHdrOk s) = ok (wAH s)) ∧
                                                                ∀ redAH : Std.I32,
                                                                  [redAH.val] = sem.allreduceMin (fun s => [(wAH s).val]) r →
                                                                  ∃ ahOk, phase_passed redAH = ok ahOk ∧
                                                                    (ahOk = true ↔ ∀ s, allocHdrOk s = true) ∧
                                                                    (ahOk = false →
                                                                      (if allocHdrOk r then V1ReadMetaOutcome.precondition .headerAlloc
                                                                       else .allocFailed fields.header_len.val) =
                                                                        if allocHdrOk r then .precondition .headerAlloc
                                                                        else .allocFailed fields.header_len.val) ∧
                                                                    (ahOk = true →
                                                                      -- Stage 7: root_read_broadcast (header_len bytes, checked bcast)
                                                                      ∀ hdrReadOk : Fin k → Bool,
                                                                        ∃ wHR : Fin k → Std.I32,
                                                                          (∀ s, phase_word (hdrReadOk s) = ok (wHR s)) ∧
                                                                          ∀ redHR : Std.I32,
                                                                            [redHR.val] = sem.allreduceMin (fun s => [(wHR s).val]) r →
                                                                            ∃ hrOk, phase_passed redHR = ok hrOk ∧
                                                                              (hrOk = true ↔ ∀ s, hdrReadOk s = true) ∧
                                                                              (hrOk = true →
                                                                                ∀ hdrBcastOk : Fin k → Bool,
                                                                                  ∃ wHB : Fin k → Std.I32,
                                                                                    (∀ s, phase_word (hdrBcastOk s) = ok (wHB s)) ∧
                                                                                    ∀ redHB : Std.I32,
                                                                                      [redHB.val] = sem.allreduceMin (fun s => [(wHB s).val]) r →
                                                                                      ∃ hbOk, phase_passed redHB = ok hbOk ∧
                                                                                        (hbOk = true ↔ ∀ s, hdrBcastOk s = true) ∧
                                                                                        (hbOk = true →
                                                                                          ∀ (hdrIn hdrOut : Fin k → Slice Std.U8),
                                                                                            (∀ s, (hdrIn s).length = fields.header_len.val) →
                                                                                            (hdrIn 0).val.take 96 = (pfxIn 0).val →
                                                                                            (∀ s, wireU8 (hdrOut s) =
                                                                                              sem.bcast 0 (fun t => wireU8 (hdrIn t)) s) →
                                                                                            (∀ s, (hdrOut s).val = (hdrIn 0).val) ∧
                                                                                            -- Stage 8: check_v1_reserved, read_vec × 4, validate_arrays, matches_view, check_payload_tail, agree_local
                                                                                            ∃ res, check_v1_reserved (pfxOut r) = ok res ∧
                                                                                              (res = false →
                                                                                                (∀ G E GR P,
                                                                                                  (v1FileOf (pfxIn 0) (fs r).val G E GR P).read
                                                                                                    ⟨vglobal.val.map (·.val), vextra.val.map (·.val),
                                                                                                      vcode.val, vwidth.val⟩ = .error (.failed .invalidFile)) ∧
                                                                                                ∃ wM : Fin k → Std.I32,
                                                                                                  (∀ s, phase_word false = ok (wM s)) ∧
                                                                                                  ∀ redM : Std.I32,
                                                                                                    [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
                                                                                                    ∃ mOk, phase_passed redM = ok mOk ∧ mOk = false) ∧
                                                                                              (res = true →
                                                                                                ∀ (global extra grid perm : Slice Std.U64) (width : Std.Usize),
                                                                                                  global.val.map (·.val) = wordsAt (hdrOut r).val 96 fields.n.val →
                                                                                                  extra.val.map (·.val) = wordsAt (hdrOut r).val
                                                                                                    (96 + 8 * fields.n.val) fields.extra_rank.val →
                                                                                                  grid.val.map (·.val) = wordsAt (hdrOut r).val
                                                                                                    (96 + 8 * (fields.n.val + fields.extra_rank.val))
                                                                                                    fields.grid_rank.val →
                                                                                                  perm.val.map (·.val) = wordsAt (hdrOut r).val
                                                                                                    (96 + 8 * (fields.n.val + fields.extra_rank.val + fields.grid_rank.val))
                                                                                                    fields.n.val →
                                                                                                  width.val = fields.width.val →
                                                                                                  ∃ sh g p e ar,
                                                                                                    FormatKernel.valid_shape global = ok sh ∧
                                                                                                    SchemaKernel.check_writer_grid grid (Slice.len global) = ok g ∧
                                                                                                    FormatKernel.is_permutation perm (Slice.len global) = ok p ∧
                                                                                                    FormatKernel.element_count_u64_two global extra = ok e ∧
                                                                                                    v1_arrays_check sh (sh && isOk g) (sh && isOk g && p)
                                                                                                      (if sh && isOk g && p then e else none)
                                                                                                      (UScalar.cast .U64 width) fields.payload_bytes = ok ar ∧
                                                                                                    let f := v1FileOf (pfxIn 0) (fs r).val
                                                                                                      (global.val.map (·.val)) (extra.val.map (·.val))
                                                                                                      (grid.val.map (·.val)) (perm.val.map (·.val))
                                                                                                    let v := (⟨vglobal.val.map (·.val), vextra.val.map (·.val),
                                                                                                      vcode.val, vwidth.val⟩ : Requested)
                                                                                                    (ar ≠ .Ok () → f.read v = checkOf fields.type_code.val ar) ∧
                                                                                                    (ar = .Ok () →
                                                                                                      ∃ es gs vw,
                                                                                                        SchemaKernel.same_extents extra vextra = ok es ∧
                                                                                                        SchemaKernel.same_extents global vglobal = ok gs ∧
                                                                                                        v1_view_check (Slice.len global) (Slice.len vglobal)
                                                                                                          fields.type_code vcode width vwidth
                                                                                                          (viewHead (Slice.len global) (Slice.len vglobal) fields.type_code vcode width vwidth && es)
                                                                                                          (viewHead (Slice.len global) (Slice.len vglobal) fields.type_code vcode width vwidth && es && gs)
                                                                                                          (if viewHead (Slice.len global) (Slice.len vglobal) fields.type_code vcode width vwidth && es && gs then e else none)
                                                                                                          fields.payload_bytes = ok vw ∧
                                                                                                        (vw ≠ .Ok () → f.read v = viewOf vw) ∧
                                                                                                        (vw = .Ok () →
                                                                                                          ∃ tl, check_payload_tail fields.payload_offset fields.payload_bytes (fs r) = ok tl ∧
                                                                                                            f.read v = require tl (.failed .invalidFile))) ∧
                                                                                                    -- agree_local over read_vec allocations + f.read v
                                                                                                    ∀ allocG allocE allocGr allocP : Fin k → Bool,
                                                                                                      let localRes : Fin k → V1ReadMetaOutcome := fun s =>
                                                                                                        readMetaLocal fields.n.val fields.extra_rank.val fields.grid_rank.val
                                                                                                          (allocG s) (allocE s) (allocGr s) (allocP s) (f.read v)
                                                                                                      ∃ wM : Fin k → Std.I32,
                                                                                                        (∀ s, phase_word (decide (localRes s = .ok)) = ok (wM s)) ∧
                                                                                                        ∀ redM : Std.I32,
                                                                                                          [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
                                                                                                          ∃ mOk, phase_passed redM = ok mOk ∧
                                                                                                            (mOk = true ↔
                                                                                                              f.read v = .ok () ∧
                                                                                                              ∀ s, allocG s = true ∧ allocE s = true ∧
                                                                                                                allocGr s = true ∧ allocP s = true) ∧
                                                                                                            ((∀ s, allocG s = true ∧ allocE s = true ∧
                                                                                                                allocGr s = true ∧ allocP s = true) →
                                                                                                              agreeMetaResult localRes mOk r =
                                                                                                                V1ReadMetaOutcome.ofCheck (f.read v))))))))))))) := by
  have phaseConst : ∀ b : Bool, ∃ w : Fin k → Std.I32, (∀ s, phase_word b = ok (w s)) ∧
      ∀ red : Std.I32, [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
        ∃ okB, phase_passed red = ok okB ∧ okB = b := by
    intro b
    obtain ⟨w, hw, hrest⟩ := phase_step sem (fun _ : Fin k => b) r
    refine ⟨w, hw, fun red hred => ?_⟩
    obtain ⟨okB, hokB, hiff⟩ := hrest red hred
    have heq : okB = b := by
      cases b
      · rw [Bool.eq_false_iff]; intro ht; exact absurd (hiff.mp ht r) (by simp)
      · exact hiff.mpr (fun _ => rfl)
    exact ⟨okB, hokB, heq⟩
  obtain ⟨wSz, hwSz, hSz⟩ := phase_step sem (fun s => (nativeSize s).isSome) r
  refine ⟨wSz, hwSz, fun redSz hredSz => ?_⟩
  obtain ⟨szOk, hszOk, hszIff⟩ := hSz redSz hredSz
  refine ⟨szOk, hszOk, hszIff, ?_, ?_⟩
  · intro _; cases nativeSize r <;> rfl
  · intro _ fs hfs fsSlice hfsSlice minFs maxFs hminFs hmaxFs
    have hfsLen : ∀ s, (fsSlice s).length = 1 := fun s => by
      have := congrArg List.length (hfsSlice s)
      rwa [AgreementProtocolRefinement.wireU64, List.length_map] at this
    have hveq := valuesEqual_final (K := 1) sem fsSlice hfsLen r minFs maxFs hminFs hmaxFs
    have hval1 : (fun s (i : Fin 1) => ((fsSlice s).val[i.val]!).val) = fun s _ => (fs s).val := by
      funext s i; fin_cases i
      have hi := congrArg (fun l => l.getD 0 0) (hfsSlice s)
      have hget : (wireU64 (fsSlice s)).getD 0 0 = (((fsSlice s).val[0]!).val : ℤ) := by
        unfold wireU64
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
        cases (fsSlice s).val[0]? <;> rfl
      rw [hget] at hi
      exact Int.ofNat.inj hi
    rw [hval1] at hveq
    refine ⟨_, hveq, ?_, ?_⟩
    · rw [decide_eq_true_eq, Agreement.valuesEqual_iff]
      constructor
      · intro h s
        exact UScalar.eq_of_val_eq (congrFun (h s r) 0)
      · intro h s t; funext _; rw [h s, h t]
    · intro hfsEq
      obtain ⟨pin, hpin, hpinF, hpinT⟩ := read_local_final (fs r) vglobal vextra vcode vwidth
      refine ⟨pin, hpin, hpinF, fun hpt pfxReadOk => ?_⟩
      obtain ⟨wPR, hwPR, hPR⟩ := phase_step sem pfxReadOk r
      refine ⟨wPR, hwPR, fun redPR hredPR => ?_⟩
      obtain ⟨prOk, hprOk, hprIff⟩ := hPR redPR hredPR
      refine ⟨prOk, hprOk, hprIff, fun _ pfxBcastOk => ?_⟩
      obtain ⟨wPB, hwPB, hPB⟩ := phase_step sem pfxBcastOk r
      refine ⟨wPB, hwPB, fun redPB hredPB => ?_⟩
      obtain ⟨pbOk, hpbOk, hpbIff⟩ := hPB redPB hredPB
      refine ⟨pbOk, hpbOk, hpbIff, fun _ => rfl, fun _ pfxIn pfxOut hbpfx => ?_⟩
      have hpfxEq := bcast_array96_eq sem 0 pfxIn pfxOut hbpfx
      obtain ⟨fields, m, w, s_com, a, sw, rw_, d, hrf, hm, hw, hs_com, ha, hsw, hrw, hd,
        hparseErr, hparseOk⟩ := hpinT hpt (pfxIn 0)
      set parseRes := (identityOf m s_com).bind (fun _ => checkOf fields.type_code.val d)
      obtain ⟨wPP, hwPP, hPP⟩ := phaseConst (decide (parseRes = .ok ()))
      refine ⟨hpfxEq, fields, m, w, s_com, a, sw, rw_, d, by rw [hpfxEq r]; exact hrf,
        by rw [hpfxEq r]; exact hm, by rw [hpfxEq r]; exact hw, hs_com, ha, hsw, hrw, hd,
        wPP, hwPP, fun redPP hredPP => ?_⟩
      obtain ⟨ppOk, hppOk, hppEq⟩ := hPP redPP hredPP
      refine ⟨ppOk, hppOk, hppEq, fun hppF => ?_, fun hppT => ?_⟩
      · exact hparseErr (by rw [hppF] at hppEq; exact of_decide_eq_false hppEq.symm)
      · have hpok : parseRes = .ok () := by
          rw [hppT] at hppEq; exact of_decide_eq_true hppEq.symm
        obtain ⟨h96, hmax, -, -, -, -, -, hi, hhi, hhiF, hhiT⟩ := hparseOk hpok
        have hlenUsize : fields.header_len.val ≤ Usize.max := by
          have := usize_max_ge; omega
        refine ⟨h96, hmax, hlenUsize, hi, hhi, hhiF, fun hhiOk allocHdrOk => ?_⟩
        obtain ⟨wAH, hwAH, hAH⟩ := phase_step sem allocHdrOk r
        refine ⟨wAH, hwAH, fun redAH hredAH => ?_⟩
        obtain ⟨ahOk, hahOk, hahIff⟩ := hAH redAH hredAH
        refine ⟨ahOk, hahOk, hahIff, fun _ => rfl, fun _ hdrReadOk => ?_⟩
        obtain ⟨wHR, hwHR, hHR⟩ := phase_step sem hdrReadOk r
        refine ⟨wHR, hwHR, fun redHR hredHR => ?_⟩
        obtain ⟨hrOk, hhrOk, hhrIff⟩ := hHR redHR hredHR
        refine ⟨hrOk, hhrOk, hhrIff, fun _ hdrBcastOk => ?_⟩
        obtain ⟨wHB, hwHB, hHB⟩ := phase_step sem hdrBcastOk r
        refine ⟨wHB, hwHB, fun redHB hredHB => ?_⟩
        obtain ⟨hbOk, hhbOk, hhbIff⟩ := hHB redHB hredHB
        refine ⟨hbOk, hhbOk, hhbIff, fun _ hdrIn hdrOut hhdrLen hhdrTake hbhdr => ?_⟩
        have hhdrEq := bcast_slice_val_eq sem 0 fields.header_len.val hdrIn hdrOut hhdrLen hbhdr
        obtain ⟨res, hres, hresF, hresT⟩ := hhiT hhiOk (hdrIn 0).val (hhdrLen 0) hhdrTake
        refine ⟨hhdrEq, res, by rw [hpfxEq r]; exact hres,
          fun hrf' => ⟨hresF hrf', phaseConst false⟩, fun hrt' => ?_⟩
        intro global extra grid perm width hgl hex hgr hpm hwd
        rw [hhdrEq r] at hgl hex hgr hpm
        obtain ⟨sh, g, p, e, ar, hsh, hgr', hp, he', har, harF, harT⟩ :=
          hresT hrt' global extra grid perm width hgl hex hgr hpm hwd
        refine ⟨sh, g, p, e, ar, hsh, hgr', hp, he', har, harF, fun harOk => ?_,
          fun allocG allocE allocGr allocP => ?_⟩
        · obtain ⟨es, gs, vw, hes, hgs, hvw, -, hvwF, hvwT⟩ := harT harOk
          exact ⟨es, gs, vw, hes, hgs, hvw, hvwF, hvwT⟩
        · dsimp only
          set f := v1FileOf (pfxIn 0) (fs r).val (global.val.map (·.val)) (extra.val.map (·.val))
            (grid.val.map (·.val)) (perm.val.map (·.val))
          set v : Requested := ⟨vglobal.val.map (·.val), vextra.val.map (·.val), vcode.val, vwidth.val⟩
          set localRes : Fin k → V1ReadMetaOutcome := fun s =>
            readMetaLocal fields.n.val fields.extra_rank.val fields.grid_rank.val
              (allocG s) (allocE s) (allocGr s) (allocP s) (f.read v) with hlrDef
          obtain ⟨wM, hwM, hM⟩ := phase_step sem (fun s => decide (localRes s = .ok)) r
          refine ⟨wM, hwM, fun redM hredM => ?_⟩
          obtain ⟨mOk, hmOk, hmIff⟩ := hM redM hredM
          refine ⟨mOk, hmOk, ?_, ?_⟩
          · rw [hmIff]
            constructor
            · intro hall
              have hr' := (readMetaLocal_eq_ok_iff _ _ _ _ _ _ _ _).mp (of_decide_eq_true (hall r))
              refine ⟨hr'.2.2.2.2, fun s => ?_⟩
              have hs' := (readMetaLocal_eq_ok_iff _ _ _ _ _ _ _ _).mp (of_decide_eq_true (hall s))
              exact ⟨hs'.1, hs'.2.1, hs'.2.2.1, hs'.2.2.2.1⟩
            · rintro ⟨hfr, hall⟩ s
              obtain ⟨h1, h2, h3, h4⟩ := hall s
              exact decide_eq_true ((readMetaLocal_eq_ok_iff _ _ _ _ _ _ _ _).mpr ⟨h1, h2, h3, h4, hfr⟩)
          · intro hall
            have hloc : ∀ s, localRes s = V1ReadMetaOutcome.ofCheck (f.read v) := fun s => by
              obtain ⟨h1, h2, h3, h4⟩ := hall s
              simp [localRes, readMetaLocal, h1, h2, h3, h4]
            unfold agreeMetaResult
            change (match localRes r with | .ok => if mOk = true then .ok else .precondition .headerMeta | e => e) =
              V1ReadMetaOutcome.ofCheck (f.read v)
            rw [hloc r]
            cases hfr : f.read v with
            | error err => rfl
            | ok u =>
              cases u
              have hmT : mOk = true := hmIff.mpr fun s => by simp [hloc s, hfr, V1ReadMetaOutcome.ofCheck]
              simp [hmT, V1ReadMetaOutcome.ofCheck]

/-! ## 6. Concrete finite-list satisfiability witnesses (happy path, alloc failure, short/bad file) -/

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

private def zeroPrefix96 : Array Std.U8 96#usize :=
  Std.Array.mk (by rw [show (96#usize).val = 96 from rfl]; exact listToListN (List.replicate 96 0#u8))

private lemma zeroPrefix96_val : zeroPrefix96.val = List.replicate 96 0#u8 := by
  change (listToListN (List.replicate 96 0#u8)).toList = _
  exact listToListN_toList _

/-- Concrete witness for `catalog_lengthOk_final`: a zero prefix (declared length `0 < 96`) is
rejected by `v1_declared_header_len` with `InvalidHeaderLength`, `Malformed("header bounds")`,
and `V1File.lengthOk = false`. -/
theorem catalog_lengthOk_witness_short_declared :
    ∃ fields decl,
      read_v1_prefix_fields zeroPrefix96 = ok fields ∧
      v1_declared_header_len fields.header_len 128#u64 = ok decl ∧
      decl = .Err .InvalidHeaderLength ∧
      declaredOf decl = .error (.malformed .headerBounds) ∧
      (v1FileOf zeroPrefix96 128 [] [] [] []).lengthOk = false := by
  obtain ⟨fields, decl, hrf, hdecl, herr, hok⟩ :=
    catalog_lengthOk_final zeroPrefix96 128#u64 [] [] [] [] 0#u64 0#u64
  obtain ⟨fields', hrf', hlen, -, -, -, -, -, -, -⟩ := read_v1_prefix_fields_spec zeroPrefix96
  rw [hrf, ok.injEq] at hrf'; subst hrf'
  have hlen0 : fields.header_len.val = 0 := by
    rw [hlen, zeroPrefix96_val]; decide
  cases h : decl with
  | Ok hl =>
    obtain ⟨hval, h96, -⟩ := hok hl h
    omega
  | Err e =>
    rcases herr e h with ⟨rfl, hgt, -⟩ | ⟨rfl, _, hdo, hcases⟩
    · have := usize_max_ge; omega
    · rcases hcases with ⟨_, hlo⟩ | ⟨h96, -⟩
      · exact ⟨fields, .Err .InvalidHeaderLength, hrf, h ▸ hdecl, rfl, h ▸ hdo, hlo⟩
      · omega

/-- Concrete 2-rank witness for `catalog_alloc_failure_final`: when rank 0 fails the 96-byte
prefix reservation (`allocPrefix = ![false, true]`), BOTH ranks exit at Gate 1 with
`CatalogAllocOutcome.allocMetaPrecondition` (`CollectivePrecondition("catalog metadata allocation")`). -/
theorem catalog_alloc_failure_witness_prefix_rank0 (r : Fin 2) :
    let allocPrefix : Fin 2 → Bool := ![false, true]
    ∃ (wAP : Fin 2 → Std.I32) (apOk : Bool) (wEnd : Fin 2 → Std.I32) (endOk : Bool),
      (∀ s, phase_word (allocPrefix s) = ok (wAP s)) ∧
      [(0#i32).val] = listMpiSem2.allreduceMin (fun s => [(wAP s).val]) r ∧
      phase_passed 0#i32 = ok apOk ∧ apOk = false ∧
      (∀ s, phase_word false = ok (wEnd s)) ∧
      [(0#i32).val] = listMpiSem2.allreduceMin (fun s => [(wEnd s).val]) r ∧
      phase_passed 0#i32 = ok endOk ∧ endOk = false ∧
      finishCatalogResult (fun _ => .allocMetaPrecondition) endOk r = .allocMetaPrecondition := by
  intro allocPrefix
  obtain ⟨szOpt, hszOpt, hrest⟩ :=
    catalog_alloc_failure_final listMpiSem2 (fun _ => 128#i64) (fun _ => by decide) r
  have h128 : ∀ s : Fin 2, szOpt s = some 128#usize := fun s => by
    obtain ⟨o, ho, hmap⟩ := v1_catalog_size_eq 128#i64 (by decide)
    rw [hszOpt s, ok.injEq] at ho; subst ho
    have hle : (128#i64).val.toNat ≤ Usize.max := by have := usize_max_ge; simp; omega
    simp only [hle, ↓reduceIte] at hmap
    cases hsz : szOpt s with
    | none => rw [hsz] at hmap; cases hmap
    | some v =>
      rw [hsz] at hmap
      simp only [Option.map_some, Option.some.injEq] at hmap
      congr 1; exact UScalar.eq_of_val_eq (by simpa using hmap)
  obtain ⟨pin, hpin, hpinT⟩ := hrest (fun _ => 128#usize) h128 (fun _ => rfl)
  have hpinTrue : pin = true := by
    have hspec := V1HeaderRefinement.v1_prefix_in_file_eq (UScalar.cast .U64 128#usize)
    rw [hpin, ok.injEq] at hspec
    rw [hspec]
    have hc : (UScalar.cast .U64 128#usize).val = 128 := by rw [cast_u64_val]; rfl
    rw [hc]; decide
  obtain ⟨wAP, hwAP, hAP⟩ := hpinT hpinTrue allocPrefix
  have hw0 : wAP 0 = 0#i32 := ok_inj ((hwAP 0).symm.trans rfl)
  have hw1 : wAP 1 = 1#i32 := ok_inj ((hwAP 1).symm.trans rfl)
  have hmin0 : [(0#i32).val] = listMpiSem2.allreduceMin (fun s => [(wAP s).val]) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]
    simp [Fin.univ_succ, hw0, hw1]
  obtain ⟨apOk, hapOk, hapIff, hapF, -⟩ := hAP 0#i32 hmin0
  have hapFalse : apOk = false := Bool.eq_false_iff.mpr fun ht => by
    have := hapIff.mp ht 0; simp [allocPrefix] at this
  obtain ⟨-, wEnd, hwEnd, hEnd⟩ := hapF hapFalse
  have hwe : ∀ s, wEnd s = 0#i32 := fun s => ok_inj ((hwEnd s).symm.trans rfl)
  have hminE : [(0#i32).val] = listMpiSem2.allreduceMin (fun s => [(wEnd s).val]) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]
    simp [Fin.univ_succ, hwe]
  obtain ⟨endOk, hendOk, hendF, hfin⟩ := hEnd 0#i32 hminE
  exact ⟨wAP, apOk, wEnd, endOk, hwAP, hmin0, hapOk, hapFalse, hwEnd, hminE, hendOk, hendF, hfin⟩

/-- Concrete 2-rank witness for `read_composed_final`: when ranks disagree on file size
(`128` vs `256`), `values_equal_u64` returns `false` on both ranks before any file read. -/
theorem read_composed_witness_size_mismatch (r : Fin 2) :
    let fs : Fin 2 → Std.U64 := ![128#u64, 256#u64]
    let fsSlice : Fin 2 → Slice Std.U64 := fun s => mkSlice [fs s] (by have := usize_max_ge; simp; omega)
    let minFs : Slice Std.U64 := mkSlice [128#u64] (by have := usize_max_ge; simp; omega)
    let maxFs : Slice Std.U64 := mkSlice [256#u64] (by have := usize_max_ge; simp; omega)
    wireU64 minFs = listMpiSem2.allreduceMin (fun s => wireU64 (fsSlice s)) r ∧
    wireU64 maxFs = listMpiSem2.allreduceMax (fun s => wireU64 (fsSlice s)) r ∧
    values_equal_u64 minFs maxFs = ok false := by
  intro fs fsSlice minFs maxFs
  have hwire : ∀ s, wireU64 (fsSlice s) = [((fs s).val : ℤ)] := fun s => by
    simp [fsSlice, wireU64, mkSlice_val]
  have hmin : wireU64 minFs = listMpiSem2.allreduceMin (fun s => wireU64 (fsSlice s)) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun s => by rw [hwire s]; rfl) r]
    simp only [hwire]
    simp [minFs, wireU64, mkSlice_val, Fin.univ_succ, fs]
  have hmax : wireU64 maxFs = listMpiSem2.allreduceMax (fun s => wireU64 (fsSlice s)) r := by
    rw [listMpiSem2.allreduceMax_lanes 1 _ (fun s => by rw [hwire s]; rfl) r]
    simp only [hwire]
    simp [maxFs, wireU64, mkSlice_val, Fin.univ_succ, fs]
  have emptySlice : Slice Std.Usize := mkSlice [] (Nat.zero_le _)
  obtain ⟨wSz, hwSz, hSz⟩ :=
    read_composed_final listMpiSem2 (fun s => some (fs s)) emptySlice emptySlice 10#u64 8#usize r
  have hw1 : ∀ s, wSz s = 1#i32 := fun s => ok_inj ((hwSz s).symm.trans rfl)
  have hred1 : [(1#i32).val] = listMpiSem2.allreduceMin (fun s => [(wSz s).val]) r := by
    rw [listMpiSem2.allreduceMin_lanes 1 _ (fun _ => rfl) r]
    simp [Fin.univ_succ, hw1]
  obtain ⟨szOk, hszOk, hszIff, -, hszT⟩ := hSz 1#i32 hred1
  have hszTrue : szOk = true := hszIff.mpr (fun _ => rfl)
  obtain ⟨fsEq, hfsEq, hfsIff, -⟩ := hszT hszTrue fs (fun _ => rfl) fsSlice hwire minFs maxFs hmin hmax
  have hfsFalse : fsEq = false := Bool.eq_false_iff.mpr fun ht => by
    have h01 := congrArg (·.val) ((hfsIff.mp ht 0).trans (hfsIff.mp ht 1).symm)
    simp [fs] at h01
  exact ⟨hmin, hmax, hfsFalse ▸ hfsEq⟩

end PencilSpec.Impl.Io.V1ProtocolRefinement
